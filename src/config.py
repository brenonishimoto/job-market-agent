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


def get_gemini_thinking_level() -> str:
    """Return the configured Gemini 3+ thinking level (low, medium, high)."""
    level = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
    if level in {"low", "medium", "high"}:
        return level
    return "low"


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


def get_llm_timeout() -> int:
    """Return the HTTP timeout (in seconds) for Gemini LLM requests."""
    return get_int_env("LLM_TIMEOUT", default=60, minimum=10)


def get_llm_max_retries() -> int:
    """Return the maximum number of retry attempts for Gemini LLM requests."""
    return get_int_env("LLM_MAX_RETRIES", default=2, minimum=1)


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


def get_logs_dir() -> Path:
    """Return the directory where runtime log files are stored."""
    return (PROJECT_ROOT / "logs").resolve()


def configure_logging(
    level: str | None = None,
    console_output: bool = True,
    log_to_file: bool = True,
) -> logging.Logger:
    """Configure standard Python logging with optional file logging and clean console control."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    # Remove previously attached handlers from our own configuration to allow clean reconfiguration
    for handler in list(root_logger.handlers):
        if getattr(handler, "_job_market_agent_handler", False):
            root_logger.removeHandler(handler)
            handler.close()

    if log_to_file:
        logs_dir = get_logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(logs_dir / "agent.log", encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        file_handler._job_market_agent_handler = True  # type: ignore[attr-defined]
        root_logger.addHandler(file_handler)

    if console_output:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        stream_handler._job_market_agent_handler = True  # type: ignore[attr-defined]
        root_logger.addHandler(stream_handler)

    # Keep verbose third-party SDK/HTTP loggers quiet unless DEBUG is explicitly enabled
    if resolved_level > logging.DEBUG:
        for noisy_logger in (
            "google_genai",
            "httpx",
            "httpx2",
            "httpcore",
            "httpcore2",
            "jobspy",
            "markdown_it",
        ):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logging.getLogger("job_market_agent")
