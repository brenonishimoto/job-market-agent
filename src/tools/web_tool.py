"""Ferramenta de busca web gratuita via ddgs com tratamento de timeout e erros."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import get_web_search_timeout

logger = logging.getLogger(__name__)


def _get_ddgs_class() -> Any:
    """Importa DDGS do pacote ddgs (ou fallback legado duckduckgo_search)."""
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        return DDGS


class WebSearchInput(BaseModel):
    """Schema de entrada da ferramenta web_search."""

    query: str = Field(
        min_length=2,
        description="Consulta de busca na web (ex.: 'Nubank AI investimento 2026').",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Número máximo de resultados desejados (entre 1 e 10).",
    )


def execute_web_search(
    query: str,
    max_results: int = 5,
    timeout: int | None = None,
) -> str:
    """Executa busca web retornando título, snippet e URL em JSON padronizado."""
    clean_query = query.strip()
    if not clean_query:
        return json.dumps({"error": "A consulta de busca web não pode ser vazia.", "results": []})

    effective_timeout = timeout if timeout is not None else get_web_search_timeout()
    safe_max_results = max(1, min(max_results, 10))
    logger.info(
        "Ferramenta web_search chamada | query=%r | max_results=%d",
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

        logger.info("Busca web concluída | query=%r | results=%d", clean_query, len(formatted))
        return json.dumps(
            {"query": clean_query, "count": len(formatted), "results": formatted},
            ensure_ascii=False,
            indent=2,
        )
    except TimeoutError as exc:
        logger.warning("Timeout na busca web para %r: %s", clean_query, exc)
        return json.dumps(
            {
                "query": clean_query,
                "error": f"Timeout ao buscar na web ({effective_timeout}s): {exc}",
                "results": [],
            },
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Erro na busca web para %r: %s", clean_query, exc)
        return json.dumps(
            {
                "query": clean_query,
                "error": f"Falha na busca web: {exc}",
                "results": [],
            },
            ensure_ascii=False,
        )


@tool("web_search", args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 5) -> str:
    """Busca informações atualizadas na web (lançamentos, investimentos, notícias) retornando título, snippet e URL."""
    return execute_web_search(query=query, max_results=max_results)
