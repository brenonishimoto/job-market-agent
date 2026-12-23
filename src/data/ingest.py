"""CLI script to populate data/jobs.db from the sample CSV or live scraping."""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import configure_logging, get_db_path, get_project_root

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_CSV = get_project_root() / "data" / "sample_jobs.csv"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT,
    is_remote INTEGER NOT NULL DEFAULT 0,
    work_model TEXT,
    seniority TEXT,
    salary_min_brl REAL,
    salary_max_brl REAL,
    skills TEXT,
    description TEXT,
    source TEXT NOT NULL,
    posted_date TEXT,
    job_url TEXT,
    UNIQUE(title, company, location)
);

CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company);
CREATE INDEX IF NOT EXISTS idx_jobs_title ON jobs(title);
CREATE INDEX IF NOT EXISTS idx_jobs_seniority ON jobs(seniority);
CREATE INDEX IF NOT EXISTS idx_jobs_posted_date ON jobs(posted_date);
"""

KNOWN_SKILLS: list[tuple[str, str]] = [
    ("Python", r"\bpython\b"),
    ("SQL", r"\bsql\b"),
    ("LangGraph", r"\blanggraph\b"),
    ("LangChain", r"\blangchain\b"),
    ("OpenAI API", r"\bopenai\b"),
    ("Gemini", r"\bgemini\b"),
    ("PyTorch", r"\bpytorch\b"),
    ("TensorFlow", r"\btensorflow\b"),
    ("Scikit-learn", r"\bscikit-learn\b|\bsklearn\b"),
    ("XGBoost", r"\bxgboost\b"),
    ("RAG", r"\brag\b|retrieval[- ]augmented"),
    ("FastAPI", r"\bfastapi\b"),
    ("Docker", r"\bdocker\b"),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("AWS", r"\baws\b|amazon web services"),
    ("GCP", r"\bgcp\b|google cloud"),
    ("Azure", r"\bazure\b"),
    ("Bedrock", r"\bbedrock\b"),
    ("Vertex AI", r"\bvertex\s*ai\b"),
    ("SageMaker", r"\bsagemaker\b"),
    ("BigQuery", r"\bbigquery\b"),
    ("PostgreSQL", r"\bpostgres(?:ql)?\b"),
    ("pgvector", r"\bpgvector\b"),
    ("Vector DB", r"\bvector\s*db\b|\bpinecone\b|\bqdrant\b|\bweaviate\b|\bchromadb\b"),
    ("Spark", r"\b(?:py)?spark\b"),
    ("Airflow", r"\bairflow\b"),
    ("dbt", r"\bdbt\b"),
    ("Databricks", r"\bdatabricks\b"),
    ("Kafka", r"\bkafka\b"),
    ("MLflow", r"\bmlflow\b"),
    ("Terraform", r"\bterraform\b"),
    ("vLLM", r"\bvllm\b"),
    ("Fine-tuning", r"\bfine[- ]tuning\b|\blora\b|\bqlora\b"),
    ("Pydantic", r"\bpydantic\b"),
    ("Pytest", r"\bpytest\b"),
    ("TypeScript", r"\btypescript\b"),
    ("Git", r"\bgit\b"),
]


def extract_skills_from_text(text: str) -> str:
    """Extract known tech stack keywords from job titles and descriptions."""
    if not text:
        return ""
    found = [
        label
        for label, pattern in KNOWN_SKILLS
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]
    return ", ".join(found)


def infer_seniority(title: str, description: str = "") -> str:
    """Infer seniority level from English or Portuguese job titles and descriptions.

    Internships/trainees are classified as 'Intern', explicit mid-level/pleno roles as
    'Mid-level', and roles with no explicit seniority marker as 'Unspecified'.
    """
    title_lower = title.lower()
    combined = f"{title} {description}".lower()
    if any(
        k in title_lower
        for k in (
            "estágio",
            "estagio",
            "estagiário",
            "estagiario",
            "intern",
            "internship",
            "trainee",
            "aprendiz",
        )
    ):
        return "Intern"
    if any(
        k in title_lower
        for k in (
            "staff",
            "principal",
            "lead",
            "head",
            "especialista",
            "gerente",
            "superintendente",
            "director",
            "diretor",
            "chief",
        )
    ):
        return "Staff/Lead"
    if re.search(r"\b(senior|sênior|sr)\b", title_lower):
        return "Senior"
    if re.search(r"\b(junior|júnior|jr|entry[- ]level|associate)\b", title_lower):
        return "Junior"
    if re.search(r"\b(pleno|mid[- ]level|pl)\b", title_lower) or re.search(
        r"\b(pleno|mid[- ]level)\b", combined
    ):
        return "Mid-level"
    return "Unspecified"


def infer_work_model(
    is_remote: bool,
    location: str = "",
    description: str = "",
    title: str = "",
) -> str:
    """Infer work model (Remote, Hybrid, or On-site), prioritizing explicit title/location markers."""
    header_text = f"{title} {location}".lower()
    desc_lower = description.lower()

    if any(k in header_text for k in ("presencial", "on-site", "onsite")):
        return "On-site"
    if any(k in header_text for k in ("híbrido", "hibrido", "hybrid")):
        return "Hybrid"
    if is_remote or any(k in header_text for k in ("remoto", "remote", "home office")):
        return "Remote"
    if any(k in desc_lower for k in ("híbrido", "hibrido", "hybrid")):
        return "Hybrid"
    if any(k in desc_lower for k in ("100% remoto", "totalmente remoto", "fully remote", "home office")):
        return "Remote"
    return "On-site"


def _normalize_monthly_brl(amount: object, currency: object, interval: object) -> float | None:
    """Normalize BRL salaries to a monthly basis when available."""
    if pd.isna(amount):
        return None
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None

    curr = str(currency or "BRL").upper().strip()
    if curr not in ("BRL", "R$", ""):
        return None

    interval_str = str(interval or "monthly").lower().strip()
    if "year" in interval_str or "annual" in interval_str:
        return round(value / 12.0, 2)
    if "hour" in interval_str:
        return round(value * 160.0, 2)
    return round(value, 2)


def init_db(db_path: Path, reset: bool = False) -> sqlite3.Connection:
    """Initialize the SQLite database and ensure the jobs table schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    if reset:
        conn.execute("DROP TABLE IF EXISTS jobs")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def insert_jobs_dataframe(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insert or update normalized job rows into the jobs table."""
    if df.empty:
        return 0

    rows_to_insert: list[tuple] = []
    for _, row in df.iterrows():
        title = str(row.get("title") or "").strip()
        company = str(row.get("company") or "").strip()
        if not title or not company:
            continue

        location = str(row.get("location") or "Brazil").strip()
        is_remote = int(bool(row.get("is_remote", False)))
        work_model = str(row.get("work_model") or infer_work_model(bool(is_remote), location)).strip()
        seniority = str(row.get("seniority") or infer_seniority(title)).strip()

        salary_min = None if pd.isna(row.get("salary_min_brl")) else float(row["salary_min_brl"])
        salary_max = None if pd.isna(row.get("salary_max_brl")) else float(row["salary_max_brl"])

        description = str(row.get("description") or "").strip()
        skills = str(row.get("skills") or "").strip()
        if not skills:
            skills = extract_skills_from_text(f"{title}\n{description}")

        source = str(row.get("source") or "unknown").strip()
        posted_date = str(row.get("posted_date") or date.today().isoformat()).strip()
        job_url = str(row.get("job_url") or "").strip()

        rows_to_insert.append(
            (
                title,
                company,
                location,
                is_remote,
                work_model,
                seniority,
                salary_min,
                salary_max,
                skills,
                description,
                source,
                posted_date,
                job_url,
            )
        )

    conn.executemany(
        """
        INSERT OR REPLACE INTO jobs (
            title, company, location, is_remote, work_model, seniority,
            salary_min_brl, salary_max_brl, skills, description,
            source, posted_date, job_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    return len(rows_to_insert)


def ingest_from_sample(
    csv_path: Path = DEFAULT_SAMPLE_CSV,
    db_path: Path | None = None,
    reset: bool = True,
) -> int:
    """Populate data/jobs.db from the versioned sample CSV dataset."""
    target_db = db_path or get_db_path()
    if not csv_path.exists():
        raise FileNotFoundError(f"Sample CSV file not found: {csv_path}")

    logger.info("Loading sample jobs from %s", csv_path)
    df = pd.read_csv(csv_path)

    with init_db(target_db, reset=reset) as conn:
        inserted = insert_jobs_dataframe(conn, df)
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    logger.info("Sample ingestion completed: %d inserted (%d total in %s)", inserted, total, target_db)
    return inserted


def _normalize_jobspy_df(raw_df: pd.DataFrame, default_source: str) -> pd.DataFrame:
    """Convert raw python-jobspy DataFrame output into the jobs table schema."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    records: list[dict] = []
    for _, row in raw_df.iterrows():
        title = str(row.get("title") or "").strip()
        company = str(row.get("company") or "").strip()
        if not title or not company or title.lower() == "nan" or company.lower() == "nan":
            continue

        location = str(row.get("location") or "Brazil").strip()
        if location.lower() == "nan":
            location = "Brazil"

        is_remote = bool(row.get("is_remote")) if not pd.isna(row.get("is_remote")) else False
        description = str(row.get("description") or "").strip()
        if description.lower() == "nan":
            description = ""
        description_summary = description[:1500]

        posted_raw = row.get("date_posted")
        if pd.isna(posted_raw) or not str(posted_raw).strip():
            posted_date = date.today().isoformat()
        else:
            posted_date = str(posted_raw)[:10]

        job_url = str(row.get("job_url") or row.get("job_url_direct") or "").strip()
        if job_url.lower() == "nan":
            job_url = ""

        work_model = infer_work_model(is_remote, location, description_summary, title=title)
        effective_remote = 1 if work_model == "Remote" else 0

        records.append(
            {
                "title": title,
                "company": company,
                "location": location,
                "is_remote": effective_remote,
                "work_model": work_model,
                "seniority": infer_seniority(title, description_summary),
                "salary_min_brl": _normalize_monthly_brl(
                    row.get("min_amount"), row.get("currency"), row.get("interval")
                ),
                "salary_max_brl": _normalize_monthly_brl(
                    row.get("max_amount"), row.get("currency"), row.get("interval")
                ),
                "skills": extract_skills_from_text(f"{title}\n{description}"),
                "description": description_summary,
                "source": str(row.get("site") or default_source).strip(),
                "posted_date": posted_date,
                "job_url": job_url,
            }
        )

    return pd.DataFrame(records)


def _scrape_indeed_paginated(
    scrape_jobs_fn: Any,
    search_term: str,
    location: str,
    results_wanted: int,
    hours_old: int,
    fetch_all: bool,
    max_results_per_term: int,
    is_remote: bool = False,
) -> list[pd.DataFrame]:
    """Scrape Indeed jobs with optional offset pagination to load all available listings."""
    remote_kwargs: dict[str, Any] = {"is_remote": True} if is_remote else {}
    if not fetch_all:
        indeed_df = scrape_jobs_fn(
            site_name=["indeed"],
            search_term=search_term,
            location=location,
            results_wanted=results_wanted,
            hours_old=hours_old,
            country_indeed="Brazil",
            **remote_kwargs,
        )
        normalized = _normalize_jobspy_df(indeed_df, default_source="indeed")
        logger.info("Indeed returned %d valid jobs for '%s'", len(normalized), search_term)
        return [normalized] if not normalized.empty else []

    frames: list[pd.DataFrame] = []
    seen_keys: set[tuple[str, str, str]] = set()
    page_size = min(max(results_wanted, 50), 100)
    offset = 0

    while len(seen_keys) < max_results_per_term:
        remaining = max_results_per_term - len(seen_keys)
        batch_target = min(page_size, remaining)
        logger.info(
            "Scraping Indeed page for '%s' (offset=%d, batch=%d, is_remote=%s)...",
            search_term,
            offset,
            batch_target,
            is_remote,
        )
        raw_df = scrape_jobs_fn(
            site_name=["indeed"],
            search_term=search_term,
            location=location,
            results_wanted=batch_target,
            offset=offset,
            hours_old=hours_old,
            country_indeed="Brazil",
            **remote_kwargs,
        )
        normalized = _normalize_jobspy_df(raw_df, default_source="indeed")
        if normalized.empty:
            break

        new_rows_mask = []
        for _, row in normalized.iterrows():
            key = (row["title"], row["company"], row["location"])
            is_new = key not in seen_keys
            if is_new:
                seen_keys.add(key)
            new_rows_mask.append(is_new)

        unique_page = normalized[new_rows_mask]
        if unique_page.empty:
            logger.info("No new unique Indeed jobs at offset=%d for '%s'; stopping pagination.", offset, search_term)
            break

        frames.append(unique_page)
        logger.info(
            "Indeed page collected %d new jobs for '%s' (cumulative=%d)",
            len(unique_page),
            search_term,
            len(seen_keys),
        )

        if len(normalized) < batch_target:
            break

        offset += len(normalized)
        time.sleep(1.5)

    return frames


def ingest_from_live(
    search_terms: list[str],
    location: str = "Brazil",
    results_indeed: int = 25,
    include_linkedin: bool = False,
    results_linkedin: int = 10,
    fetch_linkedin_descriptions: bool = False,
    hours_old: int = 336,
    db_path: Path | None = None,
    reset: bool = False,
    fetch_all: bool = False,
    max_results_per_term: int = 200,
    is_remote: bool = False,
) -> int:
    """Collect live job postings in Brazil via python-jobspy (Indeed primary + optional LinkedIn)."""
    try:
        from jobspy import scrape_jobs
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'python-jobspy'. Install it with: pip install python-jobspy"
        ) from exc

    target_db = db_path or get_db_path()
    collected_frames: list[pd.DataFrame] = []
    effective_hours = max(hours_old, 720) if fetch_all else hours_old

    for term in search_terms:
        clean_term = term.strip()
        if not clean_term:
            continue

        # 1. Primary source: Indeed Brazil (natively supports is_remote=True)
        logger.info(
            "Scraping Indeed jobs for '%s' (%s, fetch_all=%s, is_remote=%s)...",
            clean_term,
            location,
            fetch_all,
            is_remote,
        )
        try:
            indeed_frames = _scrape_indeed_paginated(
                scrape_jobs_fn=scrape_jobs,
                search_term=clean_term,
                location=location,
                results_wanted=results_indeed,
                hours_old=effective_hours,
                fetch_all=fetch_all,
                max_results_per_term=max_results_per_term,
                is_remote=is_remote,
            )
            collected_frames.extend(indeed_frames)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to scrape Indeed for '%s': %s", clean_term, exc)

        # 2. Optional LinkedIn batch
        # Note: python-jobspy ignores `is_remote` on LinkedIn, so we never pass it nor
        # blindly relabel LinkedIn results as Remote; instead we qualify the search term
        # with 'Remote' and keep only genuinely Remote listings when is_remote=True.
        if include_linkedin:
            safe_batch = min(results_linkedin, 50 if fetch_all and not fetch_linkedin_descriptions else 15)
            linkedin_term = clean_term
            if is_remote and "remote" not in clean_term.lower() and "remoto" not in clean_term.lower():
                linkedin_term = f"{clean_term} Remote"

            logger.info(
                "Scraping LinkedIn batch (%d jobs, fetch_description=%s) for '%s'...",
                safe_batch,
                fetch_linkedin_descriptions,
                linkedin_term,
            )
            try:
                linkedin_df = scrape_jobs(
                    site_name=["linkedin"],
                    search_term=linkedin_term,
                    location=location,
                    results_wanted=safe_batch,
                    hours_old=effective_hours,
                    fetch_description=fetch_linkedin_descriptions,
                )
                normalized = _normalize_jobspy_df(linkedin_df, default_source="linkedin")
                if is_remote and not normalized.empty:
                    normalized = normalized[normalized["work_model"] == "Remote"]
                logger.info(
                    "LinkedIn returned %d valid jobs for '%s'", len(normalized), linkedin_term
                )
                if not normalized.empty:
                    collected_frames.append(normalized)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to scrape LinkedIn for '%s': %s", linkedin_term, exc)

            # Polite delay to reduce HTTP 429 rate-limiting risk
            time.sleep(3)

    if not collected_frames:
        logger.warning("No jobs were collected in live mode.")
        return 0

    merged_df = pd.concat(collected_frames, ignore_index=True)
    with init_db(target_db, reset=reset) as conn:
        inserted = insert_jobs_dataframe(conn, merged_df)
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    logger.info("Live ingestion completed: %d processed (%d total in %s)", inserted, total, target_db)
    return inserted


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="Populate the local SQLite database (data/jobs.db) with tech job postings in Brazil."
    )
    parser.add_argument(
        "--source",
        choices=["sample", "live"],
        default="sample",
        help="Data source: 'sample' (local CSV) or 'live' (scrape via python-jobspy).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_SAMPLE_CSV,
        help="Path to the sample CSV file (used with --source sample).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Target SQLite database path (default: JOBS_DB_PATH or data/jobs.db).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Recreate the jobs table from scratch before inserting (enabled by default in sample mode).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Preserve existing records when running --source sample (upserts by job key).",
    )
    parser.add_argument(
        "--search-terms",
        type=str,
        default="AI Engineer,Machine Learning Engineer,Data Scientist",
        help="Comma-separated search terms for --source live.",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="Brazil",
        help="Target location for --source live.",
    )
    parser.add_argument(
        "--results-indeed",
        type=int,
        default=25,
        help="Number of jobs requested per search term on Indeed (primary source).",
    )
    parser.add_argument(
        "--include-linkedin",
        action="store_true",
        help="Also scrape conservative LinkedIn batches (small size with delay).",
    )
    parser.add_argument(
        "--results-linkedin",
        type=int,
        default=10,
        help="Maximum jobs per search term on LinkedIn (internally capped to reduce HTTP 429).",
    )
    parser.add_argument(
        "--fetch-linkedin-descriptions",
        action="store_true",
        help="Fetch full LinkedIn descriptions per job (higher HTTP 429 rate-limit risk).",
    )
    parser.add_argument(
        "--fetch-all",
        action="store_true",
        help="Paginate live scraping to load all available jobs up to --max-results-per-term.",
    )
    parser.add_argument(
        "--max-results-per-term",
        type=int,
        default=200,
        help="Maximum jobs collected per search term when --fetch-all is enabled.",
    )
    parser.add_argument(
        "--remote-only",
        action="store_true",
        help="Filter live job-board scraping to remote positions only (is_remote=True).",
    )
    parser.add_argument(
        "--hours-old",
        type=int,
        default=336,
        help="Maximum age of job postings in hours (default: 336 = 14 days).",
    )
    return parser


def main() -> None:
    """Entry point for the ingestion CLI."""
    configure_logging()
    args = build_parser().parse_args()

    if args.source == "sample":
        count = ingest_from_sample(
            csv_path=args.csv_path,
            db_path=args.db_path,
            reset=not args.append,
        )
    else:
        terms = [t.strip() for t in args.search_terms.split(",") if t.strip()]
        count = ingest_from_live(
            search_terms=terms,
            location=args.location,
            results_indeed=args.results_indeed,
            include_linkedin=args.include_linkedin,
            results_linkedin=args.results_linkedin,
            fetch_linkedin_descriptions=args.fetch_linkedin_descriptions,
            hours_old=args.hours_old,
            db_path=args.db_path,
            reset=args.reset,
            fetch_all=args.fetch_all,
            max_results_per_term=args.max_results_per_term,
            is_remote=args.remote_only,
        )

    print(f"Ingestion ({args.source}) completed with {count} record(s) processed.")


if __name__ == "__main__":
    main()
