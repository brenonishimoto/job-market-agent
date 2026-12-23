"""Explicit LangGraph workflow with planning, SQL self-correction, guardrails, and memory."""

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
from src.config import (
    get_gemini_model,
    get_gemini_thinking_level,
    get_llm_max_retries,
    get_llm_timeout,
    get_max_iterations,
    get_max_sql_retries,
)
from src.tools.file_tool import create_file_tool
from src.tools.sql_tool import (
    SQL_EXECUTION_ERROR_PREFIX,
    SQL_VALIDATION_ERROR_PREFIX,
    create_sql_tools,
)
from src.tools.web_tool import web_search

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are a Senior AI Engineer acting as the planner for a Tech Job Market Analyst agent.

Your task is to create a short, clear, numbered plan (3 to 5 steps) to fulfill the user's latest request.
Available tools for the executor agent:
- get_db_schema: inspects tables, columns, row counts, and sample rows of the local SQLite jobs database.
- run_sql_query: runs strictly read-only SQL queries (SELECT/WITH) on the jobs database.
- web_search: searches the web for recent company news, funding rounds, and product launches.
- save_markdown_report: saves a structured Markdown dossier/report into reports/ when requested.

Planning rules:
- Be concise (at most 5 short steps in English).
- If the request involves quantitative job market data, include inspecting the schema and querying SQLite.
- If it involves recent company news, launches, or funding, include targeted web searches for the top companies found.
- If the user asks to save a dossier or report, include saving the Markdown report as the final step.
- Do not call any tools now; return only the text plan."""

AGENT_SYSTEM_PROMPT_TEMPLATE = """You are a Senior Tech Job Market Analyst.
Provide quantitative, well-structured, evidence-based answers grounded strictly in tool outputs.
Respond in English by default, or match the user's language if they explicitly request another language.

Current execution plan:
{plan}

Mandatory operational guidelines:
1. Call `get_db_schema` before writing your first SQL query if you have not inspected the exact columns in this conversation yet.
2. When calling `run_sql_query`, write only valid read-only SQLite queries (`SELECT` or `WITH`). Never fabricate metrics.
3. If `run_sql_query` returns `SQL_EXECUTION_ERROR` or `SQL_VALIDATION_ERROR`, carefully read the SQLite diagnostic message, fix the query, and retry.
4. Use `web_search` to cross-reference companies found in the database with recent news (funding, product launches, AI initiatives) and cite the source URLs.
5. When the user asks for a saved dossier or report, write complete, well-formatted Markdown content and save it with `save_markdown_report` (pass only the filename without folder paths).
6. Seniority levels are strictly distinct: `Intern` (internships/estágio/trainee), `Junior`, `Mid-level`, `Senior`, `Staff/Lead`, and `Unspecified` (jobs without explicit seniority in the posting). Never include `Intern`/`Estágio`/`Trainee` roles when the user asks for `Junior` roles unless they explicitly request internships.
7. Job titles in Brazil appear in both English and Portuguese (e.g., `AI Engineer` and `Engenheiro de IA`, `Fullstack Developer` and `Desenvolvedor Fullstack`, `Data Scientist` and `Cientista de Dados` represent the same roles). Always match both English and Portuguese variants in SQL filters.
8. Whenever listing specific job postings to the user, include the `job_url` column from the database so the user always gets clickable links to apply.
9. Avoid redundant tool calls. Once you have all required evidence (and saved the report if requested), deliver the consolidated final answer.

Current execution status:
- Current iteration: {next_iteration}/{max_iterations}
- Consecutive SQL failures: {sql_retries}/{max_sql_retries}"""

FINALIZE_INSTRUCTION = (
    "An agent safety guardrail was triggered ({reason}). "
    "Do NOT attempt to call any further tools. Consolidate the best possible final answer "
    "using only the evidence already gathered in the conversation, clearly noting any "
    "unfinished step or limitation."
)


def extract_text_content(content: Any) -> str:
    """Extract clean readable text from string or structured content blocks (e.g. Gemini 3.x)."""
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
    """Determine whether a run_sql_query output represents a validation or SQLite error."""
    text = output.strip()
    return text.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX))


def create_llm(
    model: str | None = None,
    temperature: float | None = None,
    thinking_level: str | None = None,
    timeout: int | None = None,
    max_retries: int | None = None,
) -> BaseChatModel:
    """Instantiate the configured ChatGoogleGenerativeAI model with safe timeouts and defaults."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = model or get_gemini_model()
    effective_thinking = thinking_level or get_gemini_thinking_level()
    effective_timeout = timeout if timeout is not None else get_llm_timeout()
    effective_retries = max_retries if max_retries is not None else get_llm_max_retries()

    kwargs: dict[str, Any] = {
        "model": model_name,
        "timeout": effective_timeout,
        "max_retries": effective_retries,
    }

    # Gemini 3+ models use thinking_level and fixed sampling defaults (avoiding temperature warnings)
    if "gemini-3" in model_name.lower() or "gemini-4" in model_name.lower():
        kwargs["thinking_level"] = effective_thinking
    elif temperature is not None:
        kwargs["temperature"] = temperature

    logger.info(
        "Initializing Gemini LLM: %s (thinking_level=%s, timeout=%ds, max_retries=%d)",
        model_name,
        kwargs.get("thinking_level", "default"),
        effective_timeout,
        effective_retries,
    )
    return ChatGoogleGenerativeAI(**kwargs)


def build_default_tools(
    db_path: Path | None = None,
    reports_dir: Path | None = None,
    max_rows: int | None = None,
) -> list[BaseTool]:
    """Build the default list of secure agent tools."""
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
    """Build and compile the LangGraph workflow with memory and safety guardrails."""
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
        """Node 1: generate a concise step-by-step plan and reset per-turn counters."""
        logger.info("Node transition -> planner")
        max_iter = state.get("max_iterations") or get_max_iterations()
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        recent_context = [
            msg
            for msg in state.get("messages", [])
            if isinstance(msg, HumanMessage)
            or (isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None))
        ][-6:]

        planner_messages = [SystemMessage(content=PLANNER_SYSTEM_PROMPT), *recent_context]
        response = base_llm.invoke(planner_messages)
        plan_text = (
            extract_text_content(response.content)
            or "1. Inspect database schema.\n2. Query jobs data.\n3. Deliver consolidated answer."
        )

        logger.info("Plan generated by planner node:\n%s", plan_text)
        return {
            "plan": plan_text,
            "iterations": 0,
            "max_iterations": max_iter,
            "sql_retries": 0,
            "max_sql_retries": max_sql,
        }

    def agent_node(state: AgentState) -> dict[str, Any]:
        """Node 2: invoke the LLM with bound tools and increment the iteration counter."""
        current_iter = state.get("iterations", 0)
        next_iter = current_iter + 1
        max_iter = state.get("max_iterations") or get_max_iterations()
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        logger.info(
            "Node transition -> agent | iteration=%d/%d | sql_retries=%d/%d",
            next_iter,
            max_iter,
            sql_retries,
            max_sql,
        )

        system_prompt = AGENT_SYSTEM_PROMPT_TEMPLATE.format(
            plan=state.get("plan") or "Analyze the user's request using the available tools.",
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
            logger.info("Agent node requested tools: %s", called_names)
        else:
            logger.info("Agent node finished without requesting further tools.")

        return {
            "messages": [response],
            "iterations": next_iter,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        """Node 3: execute requested tools and track SQL errors/self-corrections."""
        logger.info("Node transition -> tools")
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

            logger.info("Executing tool '%s' | args=%s", tool_name, tool_args)
            tool_obj = tools_by_name.get(tool_name)

            if tool_obj is None:
                output = f"TOOL_ERROR: Tool '{tool_name}' does not exist."
                logger.warning(output)
            else:
                try:
                    raw_output = tool_obj.invoke(tool_args)
                    output = raw_output if isinstance(raw_output, str) else str(raw_output)
                except Exception as exc:  # noqa: BLE001
                    output = f"TOOL_ERROR: Unexpected error while executing '{tool_name}': {exc}"
                    logger.error(output)

            if tool_name == "run_sql_query":
                if _is_sql_error(output):
                    sql_retries += 1
                    logger.warning(
                        "SQL error detected (%d/%d) — returning diagnostic for self-correction: %s",
                        sql_retries,
                        state.get("max_sql_retries") or get_max_sql_retries(),
                        output,
                    )
                else:
                    if sql_retries > 0:
                        logger.info(
                            "SQL self-correction succeeded after %d consecutive error(s)!",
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
        """Node 4: safely halt the loop and generate a consolidated final answer without tools."""
        iterations = state.get("iterations", 0)
        max_iter = state.get("max_iterations") or get_max_iterations()
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()

        if sql_retries >= max_sql:
            reason = f"consecutive SQL retry limit ({sql_retries}/{max_sql})"
        else:
            reason = f"maximum iteration limit ({iterations}/{max_iter})"

        logger.warning("Node transition -> finalize | reason: %s", reason)

        # Close any pending tool_calls on the last AIMessage to keep conversation history valid
        # (required by strict function-calling APIs like Gemini 3.8 Flash and MemorySaver).
        closing_messages: list[ToolMessage] = []
        existing_messages = list(state.get("messages", []))
        if existing_messages:
            last_msg = existing_messages[-1]
            pending_calls = getattr(last_msg, "tool_calls", None) or []
            for tc in pending_calls:
                closing_messages.append(
                    ToolMessage(
                        content=(
                            f"EXECUTION_STOPPED: Execution halted due to {reason}. "
                            "Consolidate the final answer using the data already collected."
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
                    "Please provide the consolidated final answer now based on the "
                    "results gathered so far."
                )
            ),
        ]

        final_response = base_llm.invoke(finalize_prompt)
        final_text = extract_text_content(final_response.content)
        clean_final_msg = AIMessage(
            content=final_text
            or "Safety limit reached before all analysis steps could be completed."
        )
        logger.info("Final answer consolidated by finalize node.")
        return {"messages": [*closing_messages, clean_final_msg]}

    def route_after_agent(state: AgentState) -> Literal["tools", "finalize", "__end__"]:
        """Route to tools, finalize on safety guardrail, or end when done."""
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
                "Guardrail triggered after agent node (iterations=%d/%d, sql_retries=%d/%d) -> finalize",
                iterations,
                max_iter,
                sql_retries,
                max_sql,
            )
            return "finalize"

        return "tools"

    def route_after_tools(state: AgentState) -> Literal["agent", "finalize"]:
        """Safely halt if consecutive SQL failures reached max_sql_retries."""
        sql_retries = state.get("sql_retries", 0)
        max_sql = state.get("max_sql_retries") or get_max_sql_retries()
        if sql_retries >= max_sql:
            logger.warning(
                "Guardrail triggered after tools node (sql_retries=%d/%d) -> finalize",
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
