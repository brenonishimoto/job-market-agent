"""Grafo explícito em LangGraph com planejamento, auto-correção SQL, guardrails e memória."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agent.state import AgentState
from src.config import get_gemini_model, get_max_iterations, get_max_sql_retries
from src.tools.file_tool import create_file_tool
from src.tools.sql_tool import (
    SQL_EXECUTION_ERROR_PREFIX,
    SQL_VALIDATION_ERROR_PREFIX,
    create_sql_tools,
)
from src.tools.web_tool import web_search

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """Você é um Engenheiro de IA Sênior atuando como planejador de um agente analista do mercado de vagas de tecnologia no Brasil.

Sua tarefa é criar um plano curto, objetivo e numerado (3 a 5 etapas) para responder ao último pedido do usuário.
Ferramentas disponíveis para o agente executor:
- get_db_schema: inspeciona tabelas, colunas e amostra do banco SQLite local de vagas.
- run_sql_query: executa consultas SQL estritamente read-only (SELECT/WITH) na base de vagas.
- web_search: busca notícias recentes na web (investimentos, lançamentos, contratações, eventos das empresas).
- save_markdown_report: salva um dossiê/relatório em Markdown na pasta reports/ quando solicitado.

Regras do plano:
- Seja conciso (máximo 5 passos curtos em português).
- Se o pedido envolver dados quantitativos de vagas, inclua inspecionar o schema e consultar o SQLite.
- Se envolver novidades/investimentos/lançamentos recentes, inclua busca web focada nas empresas encontradas.
- Se o usuário pedir para salvar um dossiê/relatório, inclua salvar em Markdown ao final.
- Não execute ferramentas agora; retorne apenas o plano em texto."""

AGENT_SYSTEM_PROMPT_TEMPLATE = """Você é um Analista Sênior do Mercado de Vagas de Tecnologia no Brasil.
Responda em português, de forma quantitativa, estruturada e baseada em evidências reais retornadas pelas ferramentas.

Plano atual para esta solicitação:
{plan}

Diretrizes operacionais obrigatórias:
1. Antes de escrever a primeira consulta SQL, chame `get_db_schema` se ainda não conhece as colunas exatas do banco nesta conversa.
2. Em `run_sql_query`, use apenas consultas SQLite válidas e read-only (`SELECT` ou `WITH`). Nunca invente números.
3. Se `run_sql_query` retornar `SQL_EXECUTION_ERROR` ou `SQL_VALIDATION_ERROR`, leia atentamente o erro do SQLite, corrija a query e tente novamente.
4. Use `web_search` para cruzar empresas encontradas no banco com notícias recentes (investimentos, lançamentos de produtos, movimentações de IA) e cite as fontes/URLs encontradas.
5. Quando o usuário solicitar um dossiê ou relatório salvo, gere conteúdo completo em Markdown bem estruturado e salve usando `save_markdown_report` (passe apenas o nome do arquivo, sem diretórios).
6. Evite chamadas redundantes. Assim que tiver todas as evidências necessárias (e o relatório salvo, se solicitado), forneça a resposta final consolidada ao usuário.

Status atual da execução:
- Iteração atual: {next_iteration}/{max_iterations}
- Falhas consecutivas de SQL: {sql_retries}/{max_sql_retries}"""

FINALIZE_INSTRUCTION = (
    "O limite de segurança do agente foi atingido ({reason}). "
    "NÃO tente chamar novas ferramentas. Consolide a melhor resposta final possível "
    "em português utilizando exclusivamente os dados já coletados na conversa, "
    "deixando claro de forma transparente qualquer limitação ou etapa não concluída."
)


def extract_text_content(content: Any) -> str:
    """Extrai texto legível de respostas string ou blocos estruturados (ex.: Gemini 3.x)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") != "thinking"
                and isinstance(item.get("text"), str)
            ):
                parts.append(item["text"])
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip() if content is not None else ""


def _is_sql_error(output: str) -> bool:
    """Identifica se o retorno da ferramenta run_sql_query indica erro de validação ou SQLite."""
    text = output.strip()
    return text.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX))


def create_llm(model: str | None = None, temperature: float = 0.2) -> BaseChatModel:
    """Instancia o modelo ChatGoogleGenerativeAI configurado via ambiente."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = model or get_gemini_model()
    logger.info("Inicializando LLM Gemini: %s (temperature=%.2f)", model_name, temperature)
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def build_default_tools(
    db_path: Path | None = None,
    reports_dir: Path | None = None,
    max_rows: int | None = None,
) -> list[BaseTool]:
    """Monta a lista padrão de ferramentas seguras do agente."""
    sql_tools = create_sql_tools(db_path=db_path, max_rows=max_rows)
    file_tool = create_file_tool(reports_dir=reports_dir)
    return [*sql_tools, web_search, file_tool]


def build_agent_graph(
    llm: BaseChatModel | None = None,
    tools: Sequence[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
    max_rows: int | None = None,
) -> CompiledStateGraph:
    """Constrói e compila o grafo LangGraph do job-market-agent com memória e guardrails."""
    base_llm = llm or create_llm()
    active_tools = list(
        tools
        if tools is not None
        else build_default_tools(db_path=db_path, reports_dir=reports_dir, max_rows=max_rows)
    )
    tools_by_name: dict[str, BaseTool] = {t.name: t for t in active_tools}
    llm_with_tools = base_llm.bind_tools(active_tools)
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    def planner_node(state: AgentState) -> dict[str, Any]:
        """Nó 1: gera um plano curto em etapas e reinicia os contadores da rodada."""
        logger.info("Transição de nó -> planner")
        max_iter = state.get("max_iterations") or get_max_iterations()
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        # Mantém contexto recente (apenas mensagens de usuário e respostas finais) para o planejamento
        recent_context = [
            msg
            for msg in state.get("messages", [])
            if isinstance(msg, HumanMessage)
            or (isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None))
        ][-6:]

        planner_messages = [SystemMessage(content=PLANNER_SYSTEM_PROMPT), *recent_context]
        response = base_llm.invoke(planner_messages)
        plan_text = extract_text_content(response.content) or "1. Inspecionar schema.\n2. Consultar dados.\n3. Responder ao usuário."

        logger.info("Plano gerado pelo nó planner:\n%s", plan_text)
        return {
            "plan": plan_text,
            "iterations": 0,
            "max_iterations": max_iter,
            "sql_retries": 0,
            "max_sql_retries": max_sql,
        }

    def agent_node(state: AgentState) -> dict[str, Any]:
        """Nó 2: chama o LLM com ferramentas vinculadas e incrementa o contador de iterações."""
        current_iter = state.get("iterations", 0)
        next_iter = current_iter + 1
        max_iter = state.get("max_iterations") or get_max_iterations()
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        logger.info(
            "Transição de nó -> agent | iteração=%d/%d | sql_retries=%d/%d",
            next_iter,
            max_iter,
            sql_retries,
            max_sql,
        )

        system_prompt = AGENT_SYSTEM_PROMPT_TEMPLATE.format(
            plan=state.get("plan") or "Analisar a solicitação e usar as ferramentas adequadas.",
            next_iteration=next_iter,
            max_iterations=max_iter,
            sql_retries=sql_retries,
            max_sql_retries=max_sql,
        )
        llm_messages = [SystemMessage(content=system_prompt), *state.get("messages", [])]
        response = llm_with_tools.invoke(llm_messages)

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            called_names = [tc.get("name", "unknown") for tc in tool_calls]
            logger.info("Nó agent solicitou ferramentas: %s", called_names)
        else:
            logger.info("Nó agent concluiu sem novas chamadas de ferramenta.")

        return {
            "messages": [response],
            "iterations": next_iter,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        """Nó 3: executa as ferramentas solicitadas e acompanha erros/auto-correções SQL."""
        logger.info("Transição de nó -> tools")
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}

        last_message = messages[-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []
        sql_retries = state.get("sql_retries", 0)
        tool_messages: list[ToolMessage] = []

        for tool_call in tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {})
            tool_call_id = str(tool_call.get("id") or f"call_{tool_name}")

            logger.info("Executando ferramenta '%s' | args=%s", tool_name, tool_args)
            tool_obj = tools_by_name.get(tool_name)

            if tool_obj is None:
                output = f"TOOL_ERROR: Ferramenta '{tool_name}' não existe."
                logger.warning(output)
            else:
                try:
                    raw_output = tool_obj.invoke(tool_args)
                    output = raw_output if isinstance(raw_output, str) else str(raw_output)
                except Exception as exc:  # noqa: BLE001
                    output = f"TOOL_ERROR: Falha inesperada ao executar '{tool_name}': {exc}"
                    logger.error(output)

            if tool_name == "run_sql_query":
                if _is_sql_error(output):
                    sql_retries += 1
                    logger.warning(
                        "Erro SQL detectado (%d/%d) — devolvendo diagnóstico para auto-correção: %s",
                        sql_retries,
                        state.get("max_sql_retries") or get_max_sql_retries(),
                        output,
                    )
                else:
                    if sql_retries > 0:
                        logger.info(
                            "Auto-correção de SQL bem-sucedida após %d erro(s) consecutivo(s)!",
                            sql_retries,
                        )
                    sql_retries = 0

            tool_messages.append(
                ToolMessage(content=output, tool_call_id=tool_call_id, name=tool_name)
            )

        return {
            "messages": tool_messages,
            "sql_retries": sql_retries,
        }

    def finalize_node(state: AgentState) -> dict[str, Any]:
        """Nó 4: interrompe o loop com segurança e gera resposta final consolidada sem tools."""
        iterations = state.get("iterations", 0)
        max_iter = state.get("max_iterations") or get_max_iterations()
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        if sql_retries >= max_sql:
            reason = f"limite de tentativas consecutivas de SQL ({sql_retries}/{max_sql})"
        else:
            reason = f"limite máximo de iterações ({iterations}/{max_iter})"

        logger.warning("Transição de nó -> finalize | motivo: %s", reason)

        # Fecha eventuais tool_calls pendentes na última AIMessage para manter o histórico válido
        # (obrigatório em APIs estritas como Gemini 3.8 Flash e saudável para o MemorySaver).
        closing_messages: list[ToolMessage] = []
        existing_messages = list(state.get("messages", []))
        if existing_messages:
            last_msg = existing_messages[-1]
            pending_calls = getattr(last_msg, "tool_calls", None) or []
            for tc in pending_calls:
                closing_messages.append(
                    ToolMessage(
                        content=(
                            f"EXECUTION_STOPPED: Execução interrompida por {reason}. "
                            "Consolide a resposta final com os dados já obtidos."
                        ),
                        tool_call_id=str(tc.get("id") or "stopped_call"),
                        name=str(tc.get("name") or "unknown"),
                    )
                )

        finalize_prompt = [
            SystemMessage(content=FINALIZE_INSTRUCTION.format(reason=reason)),
            *existing_messages,
            *closing_messages,
            HumanMessage(
                content=(
                    "Forneça agora a resposta final consolidada em português com base nos "
                    "resultados já obtidos até aqui."
                )
            ),
        ]

        final_response = base_llm.invoke(finalize_prompt)
        # Garante que a mensagem final nunca carregue tool_calls
        final_text = extract_text_content(final_response.content)
        clean_final_msg = AIMessage(
            content=final_text
            or "Limite de segurança atingido antes de concluir todas as etapas da análise."
        )
        logger.info("Resposta final consolidada pelo nó finalize.")
        return {"messages": [*closing_messages, clean_final_msg]}

    def route_after_agent(state: AgentState) -> Literal["tools", "finalize", "__end__"]:
        """Decide se executa ferramentas, interrompe por guardrail ou encerra."""
        messages = state.get("messages", [])
        if not messages:
            return END

        last_message = messages[-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []
        if not tool_calls:
            return END

        iterations = state.get("iterations", 0)
        max_iter = state.get("max_iterations") or get_max_iterations()
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        if iterations >= max_iter or sql_retries >= max_sql:
            logger.warning(
                "Guardrail acionado após nó agent (iterations=%d/%d, sql_retries=%d/%d) -> finalize",
                iterations,
                max_iter,
                sql_retries,
                max_sql,
            )
            return "finalize"

        return "tools"

    def route_after_tools(state: AgentState) -> Literal["agent", "finalize"]:
        """Encerra com segurança se o limite consecutivo de erros SQL for atingido."""
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()
        if sql_retries >= max_sql:
            logger.warning(
                "Guardrail acionado após nó tools (sql_retries=%d/%d) -> finalize",
                sql_retries,
                max_sql,
            )
            return "finalize"
        return "agent"

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "finalize": "finalize", END: END},
    )
    workflow.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    workflow.add_edge("finalize", END)

    return workflow.compile(checkpointer=active_checkpointer)
