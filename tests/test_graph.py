"""LangGraph workflow tests with a mocked LLM (SQL self-correction, guardrails, and memory)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.graph import build_agent_graph, extract_text_content
from src.data.ingest import ingest_from_sample


class ScriptedFakeLLM:
    """Deterministic fake LLM for testing the LangGraph workflow without live API calls."""

    def __init__(self, responses: Sequence[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[list[Any]] = []
        self._cursor = 0

    def bind_tools(self, tools: Sequence[Any]) -> ScriptedFakeLLM:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        if self._cursor < len(self._responses):
            resp = self._responses[self._cursor]
            self._cursor += 1
            return resp
        return self._responses[-1]


@pytest.fixture
def temp_env(tmp_path: Path) -> tuple[Path, Path]:
    """Set up an isolated SQLite database and reports directory for each test."""
    db_path = tmp_path / "jobs.db"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    ingest_from_sample(db_path=db_path, reset=True)
    return db_path, reports_dir


def test_sql_self_correction_flow_and_report_saving(
    temp_env: tuple[Path, Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify SQL error -> self-correction -> sql_retries reset -> Markdown report persistence."""
    db_path, reports_dir = temp_env

    fake_llm = ScriptedFakeLLM(
        [
            # 1. Planner node
            AIMessage(content="1. Query jobs\n2. Fix any SQL error\n3. Save dossier"),
            # 2. Agent iteration 1: invalid column name
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_sql_bad",
                        "name": "run_sql_query",
                        "args": {"query": "SELECT invalid_salary FROM jobs LIMIT 5"},
                    }
                ],
            ),
            # 3. Agent iteration 2: self-corrected SQL query after SQLite error feedback
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_sql_good",
                        "name": "run_sql_query",
                        "args": {
                            "query": "SELECT company, COUNT(*) AS total FROM jobs GROUP BY company ORDER BY total DESC LIMIT 3"
                        },
                    }
                ],
            ),
            # 4. Agent iteration 3: save Markdown dossier
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_save",
                        "name": "save_markdown_report",
                        "args": {
                            "filename": "AI Test Dossier.md",
                            "content": "# Test Dossier\n\nTop hiring companies identified.",
                        },
                    }
                ],
            ),
            # 5. Agent iteration 4: consolidated final answer
            AIMessage(content="Analysis completed after SQL self-correction and dossier saved."),
        ]
    )

    graph = build_agent_graph(llm=fake_llm, db_path=db_path, reports_dir=reports_dir)
    config = {"configurable": {"thread_id": "test-self-correction"}}

    with caplog.at_level(logging.INFO):
        final_state = graph.invoke(
            {
                "messages": [HumanMessage(content="Analyze top companies and save a dossier.")],
                "max_iterations": 8,
                "max_sql_retries": 3,
            },
            config=config,
        )

    assert final_state["iterations"] == 4
    assert final_state["sql_retries"] == 0
    assert "SQL self-correction" in extract_text_content(final_state["messages"][-1].content)

    tool_msgs = [m for m in final_state["messages"] if isinstance(m, ToolMessage)]
    assert any("no such column: invalid_salary" in str(m.content) for m in tool_msgs)
    assert any("Nubank" in str(m.content) or "iFood" in str(m.content) for m in tool_msgs)

    saved_report = reports_dir / "ai_test_dossier.md"
    assert saved_report.exists()
    assert "Test Dossier" in saved_report.read_text(encoding="utf-8")

    assert any("SQL self-correction succeeded" in rec.message for rec in caplog.records)


def test_graph_enforces_max_iterations_guardrail(temp_env: tuple[Path, Path]) -> None:
    """Verify the graph stops infinite tool loops at max_iterations and routes to finalize."""
    db_path, reports_dir = temp_env

    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="1. Inspect database"),
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_1", "name": "get_db_schema", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_2", "name": "get_db_schema", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_3", "name": "get_db_schema", "args": {}}],
            ),
            # Finalize node invocation (without tools)
            AIMessage(content="Safely consolidated answer after reaching the iteration limit."),
        ]
    )

    graph = build_agent_graph(llm=fake_llm, db_path=db_path, reports_dir=reports_dir)
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content="Keep calling tools forever.")],
            "max_iterations": 3,
            "max_sql_retries": 3,
        },
        config={"configurable": {"thread_id": "test-max-iter"}},
    )

    assert final_state["iterations"] == 3
    last_msg = final_state["messages"][-1]
    assert isinstance(last_msg, AIMessage)
    assert not getattr(last_msg, "tool_calls", None)
    assert "iteration limit" in extract_text_content(last_msg.content)

    closing_tool_msgs = [
        m
        for m in final_state["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "loop_3"
    ]
    assert len(closing_tool_msgs) == 1
    assert "EXECUTION_STOPPED" in str(closing_tool_msgs[0].content)


def test_graph_enforces_max_sql_retries_guardrail(temp_env: tuple[Path, Path]) -> None:
    """Verify safe termination when consecutive SQL errors reach max_sql_retries."""
    db_path, reports_dir = temp_env

    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="1. Run SQL query"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "bad_1", "name": "run_sql_query", "args": {"query": "SELECT nope1 FROM jobs"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "bad_2", "name": "run_sql_query", "args": {"query": "SELECT nope2 FROM jobs"}}
                ],
            ),
            # Finalize node invocation upon hitting sql_retries == max_sql_retries (2)
            AIMessage(content="Safely halted after 2 consecutive SQL failures."),
        ]
    )

    graph = build_agent_graph(llm=fake_llm, db_path=db_path, reports_dir=reports_dir)
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content="Query a nonexistent column.")],
            "max_iterations": 8,
            "max_sql_retries": 2,
        },
        config={"configurable": {"thread_id": "test-max-sql"}},
    )

    assert final_state["sql_retries"] == 2
    assert final_state["iterations"] == 2
    assert "2 consecutive SQL failures" in extract_text_content(final_state["messages"][-1].content)


def test_graph_memory_persists_within_thread_and_isolates_threads(
    temp_env: tuple[Path, Path],
) -> None:
    """Verify multi-turn memory persistence within a thread_id and isolation across threads."""
    db_path, reports_dir = temp_env

    fake_llm = ScriptedFakeLLM(
        [
            # Turn 1 (thread-A): planner + agent
            AIMessage(content="1. Answer turn 1"),
            AIMessage(content="Turn 1 response about Nubank."),
            # Turn 2 (thread-A): planner + agent
            AIMessage(content="1. Continue from turn 1"),
            AIMessage(content="Turn 2 response remembering Nubank."),
            # Turn 1 (thread-B): planner + agent
            AIMessage(content="1. Isolated session"),
            AIMessage(content="Isolated response for thread B."),
        ]
    )

    graph = build_agent_graph(llm=fake_llm, db_path=db_path, reports_dir=reports_dir)

    state_a1 = graph.invoke(
        {"messages": [HumanMessage(content="Tell me about Nubank")], "max_iterations": 5, "max_sql_retries": 3},
        config={"configurable": {"thread_id": "thread-A"}},
    )
    assert state_a1["iterations"] == 1

    state_a2 = graph.invoke(
        {"messages": [HumanMessage(content="What about their salaries?")], "max_iterations": 5, "max_sql_retries": 3},
        config={"configurable": {"thread_id": "thread-A"}},
    )
    assert state_a2["iterations"] == 1
    assert len(state_a2["messages"]) == 4
    assert any("Tell me about Nubank" in str(m.content) for m in state_a2["messages"])

    state_b1 = graph.invoke(
        {"messages": [HumanMessage(content="Fresh session")], "max_iterations": 5, "max_sql_retries": 3},
        config={"configurable": {"thread_id": "thread-B"}},
    )
    assert len(state_b1["messages"]) == 2
    assert not any("Nubank" in str(m.content) for m in state_b1["messages"])
