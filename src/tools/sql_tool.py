"""Ferramentas SQL seguras (estritamente read-only) com suporte a auto-correção."""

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
    """Remove comentários SQL e substitui literais de string para inspeção segura de tokens."""
    # Remove blocos /* ... */ e comentários de linha -- ...
    without_comments = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    without_comments = re.sub(r"--[^\n]*", " ", without_comments)
    # Substitui literais entre aspas simples ('...') para evitar falsos positivos em valores de filtro
    sanitized = re.sub(r"'(?:''|[^'])*'", "''", without_comments)
    return sanitized.strip()


def validate_readonly_sql(query: str) -> str:
    """Valida que a query SQL é estritamente read-only (apenas um único SELECT ou WITH).

    Raises:
        ValueError: Se a query for vazia, contiver múltiplas instruções, não iniciar com
            SELECT/WITH ou contiver comandos destrutivos/não permitidos.
    """
    if not query or not query.strip():
        raise ValueError("A query SQL não pode ser vazia.")

    cleaned = query.strip()
    # Permite um único ponto e vírgula opcional no final
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise ValueError("A query SQL não pode conter apenas ';'.")

    inspectable = _strip_sql_comments_and_literals(cleaned)
    if not inspectable:
        raise ValueError("A query SQL não contém instruções executáveis.")

    # Bloqueia múltiplas instruções (stacked queries)
    if ";" in inspectable:
        raise ValueError("Múltiplas instruções SQL não são permitidas.")

    first_token_match = re.match(r"^([A-Za-z_]+)\b", inspectable)
    first_token = first_token_match.group(1).upper() if first_token_match else ""
    if first_token not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Apenas consultas SELECT ou WITH são permitidas (encontrado: '{first_token or 'desconhecido'}')."
        )

    forbidden_match = _FORBIDDEN_PATTERN.search(inspectable)
    if forbidden_match:
        keyword = forbidden_match.group(1).upper()
        raise ValueError(f"Comando SQL proibido detectado em modo read-only: {keyword}.")

    return cleaned


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Abre conexão SQLite em modo estritamente read-only com defesa em profundidade."""
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Banco de dados não encontrado em '{resolved}'. "
            "Execute 'python -m src.data.ingest --source sample' primeiro."
        )
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def fetch_db_schema(db_path: Path | None = None) -> str:
    """Inspeciona schema, colunas, contagem total e amostra das tabelas do banco SQLite."""
    target_db = db_path or get_db_path()
    logger.info("Ferramenta get_db_schema chamada para %s", target_db)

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
        logger.error("Erro ao inspecionar schema SQLite: %s", exc)
        return f"{SQL_EXECUTION_ERROR_PREFIX} {exc}"


def execute_readonly_sql(
    query: str,
    db_path: Path | None = None,
    max_rows: int | None = None,
) -> str:
    """Executa uma consulta SELECT/WITH validada em modo read-only com limite de linhas."""
    target_db = db_path or get_db_path()
    row_limit = max_rows if max_rows is not None else get_sql_max_rows()
    logger.info("Ferramenta run_sql_query chamada | query=%s", " ".join(query.split()))

    try:
        validated_query = validate_readonly_sql(query)
    except ValueError as exc:
        logger.warning("Query SQL bloqueada pela validação read-only: %s", exc)
        return f"{SQL_VALIDATION_ERROR_PREFIX} {exc}"

    try:
        with _open_readonly_connection(target_db) as conn:
            cursor = conn.execute(validated_query)
            col_names = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(row_limit + 1)
            truncated = len(fetched) > row_limit
            rows = [dict(zip(col_names, row, strict=False)) for row in fetched[:row_limit]]

        logger.info(
            "Query SQL executada com sucesso | rows=%d | truncated=%s",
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
        logger.warning("Erro SQLite retornado para auto-correção do agente: %s", exc)
        return (
            f"{SQL_EXECUTION_ERROR_PREFIX} {exc}. "
            "Verifique os nomes de tabelas e colunas com get_db_schema e corrija a query."
        )
    except FileNotFoundError as exc:
        logger.error("Banco SQLite ausente: %s", exc)
        return f"{SQL_EXECUTION_ERROR_PREFIX} {exc}"


class RunSqlInput(BaseModel):
    """Schema de entrada da ferramenta run_sql_query."""

    query: str = Field(
        description=(
            "Consulta SQL read-only (apenas SELECT ou WITH) compatível com SQLite "
            "para consultar a tabela de vagas."
        )
    )


def create_sql_tools(
    db_path: Path | None = None,
    max_rows: int | None = None,
) -> list[BaseTool]:
    """Cria as ferramentas LangChain de SQL vinculadas a um banco e limite específicos."""

    @tool("get_db_schema")
    def _get_db_schema() -> str:
        """Retorna o schema completo do banco SQLite (tabelas, colunas, contagem e amostra de 3 linhas)."""
        return fetch_db_schema(db_path=db_path)

    @tool("run_sql_query", args_schema=RunSqlInput)
    def _run_sql_query(query: str) -> str:
        """Executa uma consulta SQL estritamente read-only (SELECT/WITH) no banco de vagas SQLite."""
        return execute_readonly_sql(query=query, db_path=db_path, max_rows=max_rows)

    return [_get_db_schema, _run_sql_query]


get_db_schema, run_sql_query = create_sql_tools()
