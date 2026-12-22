"""Interface de terminal interativa do job-market-agent com memória de sessão."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from src.agent.graph import build_agent_graph, extract_text_content
from src.config import (
    configure_logging,
    get_db_path,
    get_gemini_model,
    get_max_iterations,
    get_max_sql_retries,
)
from src.tools.sql_tool import SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX

SEPARATOR = "=" * 72
SUB_SEPARATOR = "-" * 72


def _truncate(text: str, limit: int = 260) -> str:
    """Encurta strings longas para exibição limpa no terminal."""
    single_line = " ".join(text.split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 3] + "..."


def _summarize_tool_output(tool_name: str, content: str) -> str:
    """Formata um resumo conciso do resultado de uma ferramenta para o usuário."""
    if content.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX)):
        return f"[AUTO-CORREÇÃO SQL NECESSÁRIA] {_truncate(content, 240)}"

    if tool_name == "run_sql_query":
        try:
            payload = json.loads(content)
            return (
                f"OK | {payload.get('row_count', 0)} linha(s) retornada(s)"
                f"{' (truncado)' if payload.get('truncated') else ''}"
            )
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "get_db_schema":
        try:
            payload = json.loads(content)
            tables = [
                f"{t['table']} ({t['row_count']} linhas)" for t in payload.get("tables", [])
            ]
            return f"Schema carregado: {', '.join(tables)}"
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "web_search":
        try:
            payload = json.loads(content)
            if payload.get("error"):
                return f"Aviso na busca web: {payload['error']}"
            return f"OK | {payload.get('count', 0)} resultado(s) para '{payload.get('query', '')}'"
        except json.JSONDecodeError:
            return _truncate(content)

    return _truncate(content, 220)


def run_turn(
    graph: CompiledStateGraph,
    question: str,
    thread_id: str,
    max_iterations: int,
    max_sql_retries: int,
) -> str:
    """Executa uma pergunta no grafo exibindo plano, ferramentas, auto-correções e resposta."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs: dict[str, Any] = {
        "messages": [HumanMessage(content=question)],
        "max_iterations": max_iterations,
        "max_sql_retries": max_sql_retries,
    }

    final_answer = ""
    had_sql_error_in_turn = False

    print(f"\n{SEPARATOR}")
    print(f"Sessão: {thread_id} | Pergunta: {question}")
    print(SEPARATOR)

    for update in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, node_output in update.items():
            if node_name == "planner":
                print("\n[PLANO]")
                print(node_output.get("plan", ""))

            elif node_name == "agent":
                iteration = node_output.get("iterations", 0)
                messages = node_output.get("messages", [])
                if not messages:
                    continue
                last_msg = messages[-1]
                tool_calls = getattr(last_msg, "tool_calls", None) or []

                if tool_calls:
                    print(f"\n[AGENTE | Iteração {iteration}/{max_iterations}] Chamando ferramentas:")
                    for tc in tool_calls:
                        name = tc.get("name", "unknown")
                        args = tc.get("args", {})
                        args_preview = _truncate(json.dumps(args, ensure_ascii=False), 200)
                        print(f"  -> {name}({args_preview})")
                elif isinstance(last_msg, AIMessage):
                    final_answer = extract_text_content(last_msg.content)

            elif node_name == "tools":
                sql_retries = node_output.get("sql_retries", 0)
                for msg in node_output.get("messages", []):
                    if not isinstance(msg, ToolMessage):
                        continue
                    tool_name = msg.name or "tool"
                    content = extract_text_content(msg.content)
                    summary = _summarize_tool_output(tool_name, content)
                    print(f"  <- [{tool_name}] {summary}")

                    if tool_name == "run_sql_query":
                        if content.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX)):
                            had_sql_error_in_turn = True
                            print(
                                f"     Tentativa de auto-correção SQL: {sql_retries}/{max_sql_retries}"
                            )
                        elif had_sql_error_in_turn:
                            print("     [OK] Auto-correção de SQL bem-sucedida!")
                            had_sql_error_in_turn = False

            elif node_name == "finalize":
                print(
                    "\n[GUARDRAIL] Limite de segurança atingido — consolidando resposta final..."
                )
                for msg in node_output.get("messages", []):
                    if isinstance(msg, AIMessage):
                        final_answer = extract_text_content(msg.content)

    print(f"\n{SUB_SEPARATOR}")
    print("[RESPOSTA FINAL]")
    print(SUB_SEPARATOR)
    print(final_answer or "(Sem resposta textual gerada.)")
    print(f"{SEPARATOR}\n")
    return final_answer


def _print_banner(thread_id: str, max_iterations: int, max_sql_retries: int) -> None:
    """Exibe cabeçalho inicial e instruções de uso no terminal."""
    print(SEPARATOR)
    print("  job-market-agent — Agente Analista do Mercado de Vagas de Tecnologia")
    print(SEPARATOR)
    print(f"  Modelo Gemini  : {get_gemini_model()}")
    print(f"  Banco SQLite   : {get_db_path()}")
    print(f"  Sessão (thread): {thread_id}")
    print(f"  Guardrails     : max_iterations={max_iterations} | max_sql_retries={max_sql_retries}")
    print(SUB_SEPARATOR)
    print("  Comandos: /new (nova sessão) | /help (exemplos) | /exit (sair)")
    print(SEPARATOR)


def _print_help() -> None:
    """Exibe exemplos práticos de perguntas para o usuário."""
    print("\nExemplos de perguntas:")
    print(
        '  1. "Quais stacks mais aparecem para vagas de AI Engineer no Brasil, '
        'quais dessas empresas lançaram produtos ou receberam investimento recentemente '
        'e salve um dossiê de preparação?"'
    )
    print('  2. "Qual a faixa salarial média de vagas remotas vs híbridas para Sênior?"')
    print('  3. "Compare as exigências da Nubank e da CloudWalk com base na resposta anterior."')
    print()


def _preflight_checks() -> bool:
    """Valida pré-requisitos essenciais antes de iniciar a sessão interativa."""
    db_path = get_db_path()
    if not db_path.exists():
        print(
            f"[AVISO] Banco SQLite não encontrado em: {db_path}\n"
            "Execute primeiro:\n"
            "  python -m src.data.ingest --source sample\n"
        )

    if not os.getenv("GOOGLE_API_KEY"):
        print(
            "[ERRO] Variável GOOGLE_API_KEY não configurada.\n"
            "Copie .env.example para .env e informe sua chave do Google AI Studio.",
            file=sys.stderr,
        )
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    """Cria o parser de argumentos da CLI interativa."""
    parser = argparse.ArgumentParser(
        description="CLI interativa do job-market-agent com LangGraph e memória conversacional."
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Executa uma pergunta única e encerra (modo não interativo).",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Identificador de sessão (thread_id) para manter memória no MemorySaver.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=get_max_iterations(),
        help="Limite máximo de iterações do nó agent por pergunta.",
    )
    parser.add_argument(
        "--max-sql-retries",
        type=int,
        default=get_max_sql_retries(),
        help="Limite máximo de falhas consecutivas de SQL por pergunta.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Nível de log (DEBUG, INFO, WARNING, ERROR). Padrão: LOG_LEVEL do .env.",
    )
    return parser


def main() -> None:
    """Ponto de entrada da CLI interativa."""
    args = build_parser().parse_args()
    configure_logging(level=args.log_level)

    if not _preflight_checks():
        sys.exit(1)

    thread_id = args.thread_id or f"session-{uuid.uuid4().hex[:8]}"
    graph = build_agent_graph()

    if args.question:
        run_turn(
            graph=graph,
            question=args.question,
            thread_id=thread_id,
            max_iterations=args.max_iterations,
            max_sql_retries=args.max_sql_retries,
        )
        return

    _print_banner(
        thread_id=thread_id,
        max_iterations=args.max_iterations,
        max_sql_retries=args.max_sql_retries,
    )

    while True:
        try:
            user_input = input("Você > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando sessão.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "sair", "exit", "quit"}:
            print("Encerrando sessão.")
            break
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/new":
            thread_id = f"session-{uuid.uuid4().hex[:8]}"
            print(f"\nNova sessão iniciada (memória limpa): {thread_id}\n")
            continue

        try:
            run_turn(
                graph=graph,
                question=user_input,
                thread_id=thread_id,
                max_iterations=args.max_iterations,
                max_sql_retries=args.max_sql_retries,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"\n[ERRO] Falha durante a execução do agente: {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
