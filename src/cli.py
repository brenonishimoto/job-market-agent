"""Interactive terminal CLI for job-market-agent with session memory."""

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
    """Shorten long strings for clean terminal output."""
    single_line = " ".join(text.split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 3] + "..."


def _summarize_tool_output(tool_name: str, content: str) -> str:
    """Format a concise summary of a tool's output for display."""
    if content.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX)):
        return f"[SQL SELF-CORRECTION REQUIRED] {_truncate(content, 240)}"

    if tool_name == "run_sql_query":
        try:
            payload = json.loads(content)
            return (
                f"OK | {payload.get('row_count', 0)} row(s) returned"
                f"{' (truncated)' if payload.get('truncated') else ''}"
            )
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "get_db_schema":
        try:
            payload = json.loads(content)
            tables = [
                f"{t['table']} ({t['row_count']} rows)" for t in payload.get("tables", [])
            ]
            return f"Schema loaded: {', '.join(tables)}"
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "web_search":
        try:
            payload = json.loads(content)
            if payload.get("error"):
                return f"Web search warning: {payload['error']}"
            return f"OK | {payload.get('count', 0)} result(s) for '{payload.get('query', '')}'"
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
    """Execute one user turn in the graph while streaming plan, tool calls, and self-corrections."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs: dict[str, Any] = {
        "messages": [HumanMessage(content=question)],
        "max_iterations": max_iterations,
        "max_sql_retries": max_sql_retries,
    }

    final_answer = ""
    had_sql_error_in_turn = False

    print(f"\n{SEPARATOR}")
    print(f"Session: {thread_id} | Question: {question}")
    print(SEPARATOR)

    for update in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, node_output in update.items():
            if node_name == "planner":
                print("\n[PLAN]")
                print(node_output.get("plan", ""))

            elif node_name == "agent":
                iteration = node_output.get("iterations", 0)
                messages = node_output.get("messages", [])
                if not messages:
                    continue
                last_msg = messages[-1]
                tool_calls = getattr(last_msg, "tool_calls", None) or []

                if tool_calls:
                    print(f"\n[AGENT | Iteration {iteration}/{max_iterations}] Calling tools:")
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
                                f"     SQL self-correction attempt: {sql_retries}/{max_sql_retries}"
                            )
                        elif had_sql_error_in_turn:
                            print("     [OK] SQL self-correction succeeded!")
                            had_sql_error_in_turn = False

            elif node_name == "finalize":
                print(
                    "\n[GUARDRAIL] Safety limit reached — consolidating final answer..."
                )
                for msg in node_output.get("messages", []):
                    if isinstance(msg, AIMessage):
                        final_answer = extract_text_content(msg.content)

    print(f"\n{SUB_SEPARATOR}")
    print("[FINAL ANSWER]")
    print(SUB_SEPARATOR)
    print(final_answer or "(No text response generated.)")
    print(f"{SEPARATOR}\n")
    return final_answer


def _print_banner(thread_id: str, max_iterations: int, max_sql_retries: int) -> None:
    """Print startup banner and available CLI commands."""
    print(SEPARATOR)
    print("  job-market-agent — Tech Job Market Analyst Agent")
    print(SEPARATOR)
    print(f"  Gemini Model   : {get_gemini_model()}")
    print(f"  SQLite DB      : {get_db_path()}")
    print(f"  Session Thread : {thread_id}")
    print(f"  Guardrails     : max_iterations={max_iterations} | max_sql_retries={max_sql_retries}")
    print(SUB_SEPARATOR)
    print("  Commands: /new (new session) | /help (examples) | /exit (quit)")
    print(SEPARATOR)


def _print_help() -> None:
    """Display sample prompts for interactive usage."""
    print("\nExample prompts:")
    print(
        '  1. "Which tech stacks appear most frequently in AI Engineer roles in Brazil, '
        'which of those companies recently launched products or raised funding, '
        'and save a preparation dossier?"'
    )
    print('  2. "What is the average salary range for Remote vs Hybrid Senior roles?"')
    print('  3. "Compare Nubank and CloudWalk requirements based on the previous answer."')
    print()


def _preflight_checks() -> bool:
    """Validate essential prerequisites before starting the interactive session."""
    db_path = get_db_path()
    if not db_path.exists():
        print(
            f"[WARNING] SQLite database not found at: {db_path}\n"
            "Run this first:\n"
            "  python -m src.data.ingest --source sample\n"
        )

    if not os.getenv("GOOGLE_API_KEY"):
        print(
            "[ERROR] GOOGLE_API_KEY environment variable is not set.\n"
            "Copy .env.example to .env and add your Google AI Studio API key.",
            file=sys.stderr,
        )
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI for job-market-agent powered by LangGraph and session memory."
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Run a single question and exit (non-interactive mode).",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Session identifier (thread_id) used by MemorySaver for conversation persistence.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=get_max_iterations(),
        help="Maximum number of agent node iterations per question.",
    )
    parser.add_argument(
        "--max-sql-retries",
        type=int,
        default=get_max_sql_retries(),
        help="Maximum consecutive SQL failure retries per question.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: LOG_LEVEL from .env.",
    )
    return parser


def main() -> None:
    """Entry point for the interactive CLI."""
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
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding session.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            print("Ending session.")
            break
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/new":
            thread_id = f"session-{uuid.uuid4().hex[:8]}"
            print(f"\nNew session started (memory cleared): {thread_id}\n")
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
            print(f"\n[ERROR] Agent execution failed: {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
