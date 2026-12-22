"""Configurações centralizadas e setup de logging do job-market-agent."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def get_project_root() -> Path:
    """Retorna o diretório raiz do projeto."""
    return PROJECT_ROOT


def get_db_path() -> Path:
    """Retorna o caminho resolvido do banco SQLite configurado."""
    raw = os.getenv("JOBS_DB_PATH", "data/jobs.db")
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_reports_dir() -> Path:
    """Retorna o diretório resolvido onde relatórios Markdown são salvos."""
    raw = os.getenv("REPORTS_DIR", "reports")
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_gemini_model() -> str:
    """Retorna o nome do modelo Gemini configurado."""
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Lê uma variável de ambiente inteira com fallback seguro."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        return default


def get_max_iterations() -> int:
    """Retorna o limite máximo de iterações do grafo."""
    return get_int_env("MAX_ITERATIONS", default=8, minimum=1)


def get_max_sql_retries() -> int:
    """Retorna o limite máximo de tentativas consecutivas de SQL com erro."""
    return get_int_env("MAX_SQL_RETRIES", default=3, minimum=1)


def get_sql_max_rows() -> int:
    """Retorna o número máximo de linhas retornadas por query SQL."""
    return get_int_env("SQL_MAX_ROWS", default=50, minimum=1)


def get_web_search_timeout() -> int:
    """Retorna o timeout (segundos) para chamadas de busca web."""
    return get_int_env("WEB_SEARCH_TIMEOUT", default=15, minimum=3)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configura o logging padrão da aplicação."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=resolved_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(resolved_level)

    return logging.getLogger("job_market_agent")
