"""Centralized configuration and logging setup for job-market-agent."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def get_project_root() -> Path:
    """Return the project root directory."""
    return PROJECT_ROOT


def get_db_path() -> Path:
    """Return the resolved path for the configured SQLite database."""
    raw = os.getenv("JOBS_DB_PATH", "data/jobs.db")
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_reports_dir() -> Path:
    """Return the resolved directory where Markdown reports are saved."""
    raw = os.getenv("REPORTS_DIR", "reports")
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Read an integer environment variable with a safe fallback."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        return default


def get_max_iterations() -> int:
    """Return the maximum number of agent iterations allowed per turn."""
    return get_int_env("MAX_ITERATIONS", default=8, minimum=1)


def get_max_sql_retries() -> int:
    """Return the maximum number of consecutive SQL error retries allowed."""
    return get_int_env("MAX_SQL_RETRIES", default=3, minimum=1)


def get_sql_max_rows() -> int:
    """Return the maximum number of rows returned per SQL query."""
    return get_int_env("SQL_MAX_ROWS", default=50, minimum=1)


def get_web_search_timeout() -> int:
    """Return the timeout (in seconds) for web search requests."""
    return get_int_env("WEB_SEARCH_TIMEOUT", default=15, minimum=3)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure standard Python logging for the application."""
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
