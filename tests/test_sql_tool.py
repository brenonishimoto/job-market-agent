"""Unit tests for secure read-only SQL tools, row limits, and SQLite error feedback."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.data.ingest import ingest_from_sample
from src.tools.sql_tool import (
    SQL_EXECUTION_ERROR_PREFIX,
    SQL_VALIDATION_ERROR_PREFIX,
    create_sql_tools,
    execute_readonly_sql,
    fetch_db_schema,
    validate_readonly_sql,
)


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite database populated from the sample CSV."""
    db_path = tmp_path / "test_jobs.db"
    inserted = ingest_from_sample(db_path=db_path, reset=True)
    assert inserted >= 30
    return db_path


@pytest.mark.parametrize(
    "malicious_query",
    [
        "DROP TABLE jobs",
        "DELETE FROM jobs WHERE id = 1",
        "UPDATE jobs SET company = 'Hacked'",
        "INSERT INTO jobs (title, company, source) VALUES ('x', 'y', 'z')",
        "ALTER TABLE jobs ADD COLUMN hacked TEXT",
        "ATTACH DATABASE ':memory:' AS mem",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(jobs)",
        "VACUUM",
        "SELECT * FROM jobs; DROP TABLE jobs",
        "WITH cte AS (SELECT 1) DELETE FROM jobs",
        "/* comment */ DROP TABLE jobs",
        "-- comment\nDELETE FROM jobs",
        "   ",
        ";",
    ],
)
def test_validate_readonly_sql_blocks_destructive_and_invalid_queries(malicious_query: str) -> None:
    """Ensure strict blocking of destructive, multi-statement, and invalid queries."""
    with pytest.raises(ValueError):
        validate_readonly_sql(malicious_query)


@pytest.mark.parametrize(
    "valid_query",
    [
        "SELECT COUNT(*) FROM jobs",
        "SELECT title, company FROM jobs WHERE skills LIKE '%Python%';",
        "WITH ai AS (SELECT * FROM jobs WHERE title LIKE '%AI%') SELECT company, COUNT(*) FROM ai GROUP BY company",
        "SELECT * FROM jobs WHERE description LIKE '%DROP%'",  # string literal must not false-positive
    ],
)
def test_validate_readonly_sql_allows_select_and_with(valid_query: str) -> None:
    """Allow legitimate queries starting with SELECT or WITH."""
    cleaned = validate_readonly_sql(valid_query)
    assert cleaned
    assert not cleaned.endswith(";")


def test_execute_readonly_sql_blocks_drop_and_preserves_table(sample_db: Path) -> None:
    """Verify a DROP attempt returns a validation error without modifying the database."""
    response = execute_readonly_sql("DROP TABLE jobs;", db_path=sample_db)
    assert response.startswith(SQL_VALIDATION_ERROR_PREFIX)

    with sqlite3.connect(sample_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    assert count >= 30


def test_execute_readonly_sql_enforces_max_rows_limit(sample_db: Path) -> None:
    """Ensure safe truncation when query results exceed max_rows."""
    raw = execute_readonly_sql("SELECT title, company FROM jobs", db_path=sample_db, max_rows=5)
    payload = json.loads(raw)

    assert payload["row_count"] == 5
    assert payload["truncated"] is True
    assert payload["max_rows"] == 5
    assert len(payload["rows"]) == 5


def test_execute_readonly_sql_returns_exact_sqlite_error_for_self_correction(
    sample_db: Path,
) -> None:
    """Ensure invalid columns/syntax return the exact SQLite error for agent self-correction."""
    response = execute_readonly_sql("SELECT nonexistent_column FROM jobs", db_path=sample_db)

    assert response.startswith(SQL_EXECUTION_ERROR_PREFIX)
    assert "no such column: nonexistent_column" in response


def test_fetch_db_schema_and_tool_factory(sample_db: Path) -> None:
    """Validate schema inspection and tool factory binding."""
    schema_raw = fetch_db_schema(db_path=sample_db)
    schema = json.loads(schema_raw)
    assert len(schema["tables"]) == 1
    assert schema["tables"][0]["table"] == "jobs"
    assert schema["tables"][0]["row_count"] >= 30

    schema_tool, query_tool = create_sql_tools(db_path=sample_db, max_rows=3)
    assert schema_tool.name == "get_db_schema"
    assert query_tool.name == "run_sql_query"

    query_res = json.loads(query_tool.invoke({"query": "SELECT title FROM jobs"}))
    assert query_res["row_count"] == 3
    assert query_res["truncated"] is True
