"""Safe Markdown report persistence tool with path traversal protection."""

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
    """Validate and sanitize a Markdown report filename, blocking path traversal.

    Security rules:
    - Reject null bytes, '..', directory separators ('/', '\\'), and drive prefixes (':').
    - Normalize Unicode accents and replace characters outside [a-z0-9_-] with '_'.
    - Enforce the '.md' extension and block OS-reserved filenames.
    """
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    raw = filename.strip()

    if "\x00" in raw:
        raise ValueError("Invalid filename: null byte detected.")

    if ".." in raw or "/" in raw or "\\" in raw or ":" in raw:
        raise ValueError(
            "Invalid filename: directory separators and path traversal attempts are not allowed."
        )

    stem = raw[:-3] if raw.lower().endswith(".md") else raw

    normalized = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", normalized).strip("_-").lower()
    slug = re.sub(r"_+", "_", slug)[:100]

    if not slug or slug in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid filename after sanitization: '{filename}'.")

    return f"{slug}.md"


def write_markdown_report(
    filename: str,
    content: str,
    reports_dir: Path | None = None,
) -> str:
    """Safely save a Markdown report inside the reports/ directory."""
    if not content or not content.strip():
        return "FILE_ERROR: Markdown report content cannot be empty."

    base_dir = (reports_dir or get_reports_dir()).resolve()
    logger.info("Tool save_markdown_report invoked | filename=%r", filename)

    try:
        safe_name = sanitize_report_filename(filename)
    except ValueError as exc:
        logger.warning("Filename rejected in save_markdown_report: %s", exc)
        return f"FILE_SECURITY_ERROR: {exc}"

    base_dir.mkdir(parents=True, exist_ok=True)
    target_path = (base_dir / safe_name).resolve()

    if target_path.parent != base_dir or not target_path.is_relative_to(base_dir):
        logger.error("Security block: attempted write outside %s", base_dir)
        return "FILE_SECURITY_ERROR: Attempted write outside the allowed reports directory."

    target_path.write_text(content.strip() + "\n", encoding="utf-8")
    logger.info("Markdown report saved successfully to %s", target_path)
    return f"Report saved successfully to: {target_path}"


class SaveMarkdownReportInput(BaseModel):
    """Input schema for the save_markdown_report tool."""

    filename: str = Field(
        description=(
            "Markdown filename without directory paths (e.g. 'ai_engineer_brazil_dossier.md'). "
            "Special characters are sanitized automatically."
        )
    )
    content: str = Field(
        description="Complete dossier/report content formatted in Markdown."
    )


def create_file_tool(reports_dir: Path | None = None) -> BaseTool:
    """Create the save_markdown_report tool bound to a specific directory."""

    @tool("save_markdown_report", args_schema=SaveMarkdownReportInput)
    def _save_markdown_report(filename: str, content: str) -> str:
        """Save a structured Markdown dossier or report into the safe reports/ directory."""
        return write_markdown_report(filename=filename, content=content, reports_dir=reports_dir)

    return _save_markdown_report


save_markdown_report = create_file_tool()
