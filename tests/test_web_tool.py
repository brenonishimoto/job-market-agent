"""Unit tests for the web_search tool using a mocked DDGS client."""

from __future__ import annotations

import json
from typing import Any, Self

from src.tools import web_tool


def test_web_search_formats_results_correctly(monkeypatch: Any) -> None:
    """Validate standardized title, snippet, and url formatting."""

    class FakeDDGS:
        def __init__(self, timeout: int = 15) -> None:
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
            return [
                {
                    "title": "Nubank launches new AI banking agents",
                    "body": "The company announced expanded LLM adoption across customer support.",
                    "href": "https://example.com/nubank-ai",
                }
            ][:max_results]

    monkeypatch.setattr(web_tool, "_get_ddgs_class", lambda: FakeDDGS)

    raw = web_tool.execute_web_search("Nubank AI", max_results=3)
    payload = json.loads(raw)

    assert payload["query"] == "Nubank AI"
    assert payload["count"] == 1
    assert payload["results"][0] == {
        "title": "Nubank launches new AI banking agents",
        "snippet": "The company announced expanded LLM adoption across customer support.",
        "url": "https://example.com/nubank-ai",
    }


def test_web_search_handles_timeout_gracefully(monkeypatch: Any) -> None:
    """Ensure TimeoutError returns structured JSON without crashing the agent."""

    class TimeoutDDGS:
        def __init__(self, timeout: int = 15) -> None:
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
            raise TimeoutError("request timed out")

    monkeypatch.setattr(web_tool, "_get_ddgs_class", lambda: TimeoutDDGS)

    raw = web_tool.execute_web_search("iFood funding", timeout=5)
    payload = json.loads(raw)

    assert payload["results"] == []
    assert "timeout" in payload["error"].lower()
