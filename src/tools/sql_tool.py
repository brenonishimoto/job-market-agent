"""Secure read-only SQL tools with explicit SQLite error feedback for self-correction."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from src.config import get_db_path, get_sql_max_rows

logger = logging.getLogger(__name__)

SQL_VALIDATION_ERROR_PREFIX = "SQL_VALIDATION_ERROR:"
SQL_EXECUTION_ERROR_PREFIX = "SQL_EXECUTION_ERROR:"

FORBIDDEN_SQL_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "ATTACH",
    "DETACH",
    "CREATE",
    "REPLACE",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "TRIGGER",
    "LOAD_EXTENSION",
    "SAVEPOINT",
    "RELEASE",
    "ROLLBACK",
    "BEGIN",
    "COMMIT",
    "EXPLAIN",
)

_FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(FORBIDDEN_SQL_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


def _strip_sql_comments_and_literals(query: str) -> str:
    """Strip SQL comments and replace string literals for safe keyword inspection."""
    without_comments = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    without_comments = re.sub(r"--[^\n]*", " ", without_comments)
    sanitized = re.sub(r"'(?:''|[^'])*'", "''", without_comments)
    return sanitized.strip()


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL query is strictly read-only (single SELECT or WITH statement).

    Raises:
        ValueError: If the query is empty, contains multiple statements, does not start with
            SELECT/WITH, or contains forbidden/destructive keywords.
    """
    if not query or not query.strip():
        raise ValueError("SQL query cannot be empty.")

    cleaned = query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise ValueError("SQL query cannot contain only ';'.")

    inspectable = _strip_sql_comments_and_literals(cleaned)
    if not inspectable:
        raise ValueError("SQL query does not contain executable statements.")

    if ";" in inspectable:
        raise ValueError("Multiple SQL statements are not allowed.")

    first_token_match = re.match(r"^([A-Za-z_]+)\b", inspectable)
    first_token = first_token_match.group(1).upper() if first_token_match else ""
    if first_token not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Only SELECT or WITH queries are allowed (found: '{first_token or 'unknown'}')."
        )

    forbidden_match = _FORBIDDEN_PATTERN.search(inspectable)
    if forbidden_match:
        keyword = forbidden_match.group(1).upper()
        raise ValueError(f"Forbidden SQL keyword detected in read-only mode: {keyword}.")

    return cleaned


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection in strict read-only mode with defense in depth."""
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"SQLite database not found at '{resolved}'. "
            "Run 'python -m src.data.ingest --source sample' first."
        )
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def fetch_db_schema(db_path: Path | None = None) -> str:
    """Inspect table DDL, columns, row counts, and sample rows from the SQLite database."""
    target_db = db_path or get_db_path()
    logger.info("Tool get_db_schema invoked for %s", target_db)

    try:
        with _open_readonly_connection(target_db) as conn:
            tables = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()

            schema_info: list[dict] = []
            for table in tables:
                table_name = table["name"]
                columns = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
                row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
                sample_rows = [
                    dict(r)
                    for r in conn.execute(f'SELECT * FROM "{table_name}" LIMIT 3').fetchall()
                ]
                schema_info.append(
                    {
                        "table": table_name,
                        "row_count": row_count,
                        "ddl": table["sql"],
                        "columns": [
                            {"name": col["name"], "type": col["type"], "notnull": bool(col["notnull"])}
                            for col in columns
                        ],
                        "sample_rows": sample_rows,
                    }
                )

            return json.dumps(
                {"database": str(target_db), "tables": schema_info},
                ensure_ascii=False,
                indent=2,
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to inspect SQLite schema: %s", exc)
        return f"{SQL_EXECUTION_ERROR_PREFIX} {exc}"


def execute_readonly_sql(
    query: str,
    db_path: Path | None = None,
    max_rows: int | None = None,
) -> str:
    """Execute a validated read-only SELECT/WITH query with row-count capping."""
    target_db = db_path or get_db_path()
    row_limit = max_rows if max_rows is not None else get_sql_max_rows()
    logger.info("Tool run_sql_query invoked | query=%s", " ".join(query.split()))

    try:
        validated_query = validate_readonly_sql(query)
    except ValueError as exc:
        logger.warning("SQL query blocked by read-only validation: %s", exc)
        return f"{SQL_VALIDATION_ERROR_PREFIX} {exc}"

    try:
        with _open_readonly_connection(target_db) as conn:
            cursor = conn.execute(validated_query)
            col_names = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(row_limit + 1)
            truncated = len(fetched) > row_limit
            rows = [dict(zip(col_names, row, strict=False)) for row in fetched[:row_limit]]

        logger.info(
            "SQL query executed successfully | rows=%d | truncated=%s",
            len(rows),
            truncated,
        )
        return json.dumps(
            {
                "columns": col_names,
                "row_count": len(rows),
                "truncated": truncated,
                "max_rows": row_limit,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    except sqlite3.Error as exc:
        logger.warning("SQLite error returned for agent self-correction: %s", exc)
        return (
            f"{SQL_EXECUTION_ERROR_PREFIX} {exc}. "
            "Check table and column names with get_db_schema and fix the query."
        )
    except FileNotFoundError as exc:
        logger.error("SQLite database missing: %s", exc)
        return f"{SQL_EXECUTION_ERROR_PREFIX} {exc}"


class RunSqlInput(BaseModel):
    """Input schema for the run_sql_query tool."""

    query: str = Field(
        description=(
            "Strictly read-only SQLite query (SELECT or WITH only) "
            "to analyze the local jobs table."
        )
    )


def create_sql_tools(
    db_path: Path | None = None,
    max_rows: int | None = None,
) -> list[BaseTool]:
    """Create LangChain SQL tools bound to a specific database path and row limit."""

    @tool("get_db_schema")
    def _get_db_schema() -> str:
        """Return the SQLite database schema (tables, columns, row count, and 3 sample rows)."""
        return fetch_db_schema(db_path=db_path)

    @tool("run_sql_query", args_schema=RunSqlInput)
    def _run_sql_query(query: str) -> str:
        """Execute a strictly read-only SQL query (SELECT/WITH) against the jobs SQLite database."""
        return execute_readonly_sql(query=query, db_path=db_path, max_rows=max_rows)

    return [_get_db_schema, _run_sql_query]


get_db_schema, run_sql_query = create_sql_tools()
