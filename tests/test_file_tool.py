"""Unit tests for filename sanitization and path traversal defense in file_tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.file_tool import (
    create_file_tool,
    sanitize_report_filename,
    write_markdown_report,
)


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("ai_engineer_dossier.md", "ai_engineer_dossier.md"),
        ("AI Engineer Dossier (Brazil) 2026!", "ai_engineer_dossier_brazil_2026.md"),
        ("Market   Report -- Tech.MD", "market_report_--_tech.md"),
        ("my-report", "my-report.md"),
    ],
)
def test_sanitize_report_filename_normalizes_valid_names(raw_name: str, expected: str) -> None:
    """Normalize accents, spaces, and punctuation while enforcing the .md extension."""
    assert sanitize_report_filename(raw_name) == expected


@pytest.mark.parametrize(
    "unsafe_name",
    [
        "../secret.md",
        "../../etc/passwd",
        "..\\..\\Windows\\system.ini",
        "/etc/passwd",
        "C:\\temp\\evil.md",
        "subdir/nested.md",
        "subdir\\nested.md",
        "report\x00.md",
        "CON",
        "NUL.md",
        "   ",
        "!!!???",
    ],
)
def test_sanitize_report_filename_blocks_path_traversal_and_unsafe_names(unsafe_name: str) -> None:
    """Block any path traversal attempt, absolute path, or OS-reserved filename."""
    with pytest.raises(ValueError):
        sanitize_report_filename(unsafe_name)


def test_write_markdown_report_saves_inside_reports_dir(tmp_path: Path) -> None:
    """Save the sanitized report strictly inside the configured reports/ directory."""
    reports_dir = tmp_path / "reports"
    result = write_markdown_report(
        filename="AI Prep Dossier 2026",
        content="# Dossier\n\nTest content.",
        reports_dir=reports_dir,
    )

    expected_file = reports_dir / "ai_prep_dossier_2026.md"
    assert "successfully" in result.lower()
    assert expected_file.exists()
    assert expected_file.read_text(encoding="utf-8") == "# Dossier\n\nTest content.\n"


def test_write_markdown_report_rejects_traversal_and_writes_nothing(tmp_path: Path) -> None:
    """Ensure path traversal attempts return a security error and write no files."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    tool = create_file_tool(reports_dir=reports_dir)
    result = tool.invoke({"filename": "../outside.md", "content": "# Malicious"})

    assert result.startswith("FILE_SECURITY_ERROR:")
    assert not (tmp_path / "outside.md").exists()
    assert list(reports_dir.iterdir()) == []


def test_write_markdown_report_rejects_empty_content(tmp_path: Path) -> None:
    """Reject saving a report with empty content."""
    result = write_markdown_report(filename="empty.md", content="   ", reports_dir=tmp_path)
    assert result.startswith("FILE_ERROR:")
    assert not (tmp_path / "empty.md").exists()
