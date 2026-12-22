"""Ferramenta segura de salvamento de relatórios Markdown com proteção contra path traversal."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from src.config import get_reports_dir

logger = logging.getLogger(__name__)

WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def sanitize_report_filename(filename: str) -> str:
    """Valida e sanitiza o nome do relatório Markdown, bloqueando path traversal.

    Regras de segurança:
    - Bloqueia bytes nulos, '..' e separadores de caminho ('/', '\\') ou prefixos de drive (':').
    - Normaliza acentos e converte caracteres fora de [a-z0-9_-] para '_'.
    - Garante extensão '.md' e bloqueia nomes reservados do sistema operacional.
    """
    if not filename or not filename.strip():
        raise ValueError("O nome do arquivo não pode ser vazio.")

    raw = filename.strip()

    if "\x00" in raw:
        raise ValueError("Nome de arquivo inválido: contém byte nulo.")

    if ".." in raw or "/" in raw or "\\" in raw or ":" in raw:
        raise ValueError(
            "Nome de arquivo inválido: separadores de diretório e tentativas de path traversal não são permitidos."
        )

    # Remove extensão .md temporariamente para sanitizar o stem
    stem = raw[:-3] if raw.lower().endswith(".md") else raw

    # Remove acentos (NFKD -> ASCII) e converte para slug seguro
    normalized = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", normalized).strip("_-").lower()
    slug = re.sub(r"_+", "_", slug)[:100]

    if not slug or slug in WINDOWS_RESERVED_NAMES:
        raise ValueError(
            f"Nome de arquivo inválido após sanitização: '{filename}'."
        )

    return f"{slug}.md"


def write_markdown_report(
    filename: str,
    content: str,
    reports_dir: Path | None = None,
) -> str:
    """Salva um relatório Markdown de forma segura dentro do diretório reports/."""
    if not content or not content.strip():
        return "FILE_ERROR: O conteúdo do relatório Markdown não pode ser vazio."

    base_dir = (reports_dir or get_reports_dir()).resolve()
    logger.info("Ferramenta save_markdown_report chamada | filename=%r", filename)

    try:
        safe_name = sanitize_report_filename(filename)
    except ValueError as exc:
        logger.warning("Nome de arquivo rejeitado em save_markdown_report: %s", exc)
        return f"FILE_SECURITY_ERROR: {exc}"

    base_dir.mkdir(parents=True, exist_ok=True)
    target_path = (base_dir / safe_name).resolve()

    # Defesa em profundidade: garante que o caminho final permanece dentro de reports/
    if target_path.parent != base_dir or not target_path.is_relative_to(base_dir):
        logger.error("Bloqueio de segurança: tentativa de escrita fora de %s", base_dir)
        return "FILE_SECURITY_ERROR: Tentativa de escrita fora do diretório permitido."

    target_path.write_text(content.strip() + "\n", encoding="utf-8")
    logger.info("Relatório Markdown salvo com sucesso em %s", target_path)
    return f"Relatório salvo com sucesso em: {target_path}"


class SaveMarkdownReportInput(BaseModel):
    """Schema de entrada da ferramenta save_markdown_report."""

    filename: str = Field(
        description=(
            "Nome do arquivo Markdown sem caminho de pasta (ex.: 'dossie_ai_engineer_brasil.md'). "
            "Caracteres especiais são sanitizados automaticamente."
        )
    )
    content: str = Field(
        description="Conteúdo completo do dossiê/relatório em formato Markdown."
    )


def create_file_tool(reports_dir: Path | None = None) -> BaseTool:
    """Cria a ferramenta save_markdown_report vinculada a um diretório específico."""

    @tool("save_markdown_report", args_schema=SaveMarkdownReportInput)
    def _save_markdown_report(filename: str, content: str) -> str:
        """Salva um dossiê ou relatório estruturado em Markdown no diretório seguro reports/."""
        return write_markdown_report(filename=filename, content=content, reports_dir=reports_dir)

    return _save_markdown_report


save_markdown_report = create_file_tool()
