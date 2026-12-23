"""Free web search tool powered by ddgs with timeout and error handling."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import get_web_search_timeout

logger = logging.getLogger(__name__)


def _get_ddgs_class() -> Any:
    """Import DDGS from ddgs (falling back to legacy duckduckgo_search if needed)."""
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        return DDGS


class WebSearchInput(BaseModel):
    """Input schema for the web_search tool."""

    query: str = Field(
        min_length=2,
        description="Web search query (e.g. 'Nubank AI product launch funding 2026').",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1 to 10).",
    )


def execute_web_search(
    query: str,
    max_results: int = 5,
    timeout: int | None = None,
) -> str:
    """Run a web search and return normalized title, snippet, and URL entries as JSON."""
    clean_query = query.strip()
    if not clean_query:
        return json.dumps({"error": "Web search query cannot be empty.", "results": []})

    effective_timeout = timeout if timeout is not None else get_web_search_timeout()
    safe_max_results = max(1, min(max_results, 10))
    logger.info(
        "Tool web_search invoked | query=%r | max_results=%d",
        clean_query,
        safe_max_results,
    )

    try:
        ddgs_cls = _get_ddgs_class()
        with ddgs_cls(timeout=effective_timeout) as ddgs:
            raw_results = list(ddgs.text(clean_query, max_results=safe_max_results) or [])

        formatted: list[dict[str, str]] = []
        for item in raw_results:
            formatted.append(
                {
                    "title": str(item.get("title") or "").strip(),
                    "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
                    "url": str(item.get("href") or item.get("url") or "").strip(),
                }
            )

        logger.info("Web search completed | query=%r | results=%d", clean_query, len(formatted))
        return json.dumps(
            {"query": clean_query, "count": len(formatted), "results": formatted},
            ensure_ascii=False,
            indent=2,
        )
    except TimeoutError as exc:
        logger.warning("Web search timed out for %r: %s", clean_query, exc)
        return json.dumps(
            {
                "query": clean_query,
                "error": f"Web search timeout ({effective_timeout}s): {exc}",
                "results": [],
            },
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Web search failed for %r: %s", clean_query, exc)
        return json.dumps(
            {
                "query": clean_query,
                "error": f"Web search error: {exc}",
                "results": [],
            },
            ensure_ascii=False,
        )


@tool("web_search", args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for recent company news, product launches, and funding, returning title, snippet, and URL."""
    return execute_web_search(query=query, max_results=max_results)
