"""Read-only parameterized job filtering and pagination against data/jobs.db."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import get_db_path
from src.data.synonyms import expand_keyword_for_sql, expand_role_terms_for_api

INTERN_TITLE_EXCLUSIONS: tuple[str, ...] = (
    "%estág%",
    "%estag%",
    "%intern%",
    "%trainee%",
    "%aprendiz%",
)


class JobSearchFilters(BaseModel):
    """Structured user requirements for filtering jobs before browsing or AI analysis."""

    keyword: str = ""
    seniority: str | None = None
    work_model: str | None = None
    skills: list[str] = Field(default_factory=list)
    location: str = ""
    min_salary_brl: float | None = None

    def summary(self) -> str:
        """Return a concise human-readable summary of active filters."""
        parts: list[str] = []
        if self.keyword.strip():
            parts.append(f"Keyword: {self.keyword.strip()}")
        if self.seniority:
            parts.append(f"Seniority: {self.seniority}")
        if self.work_model:
            parts.append(f"Work Model: {self.work_model}")
        if self.skills:
            parts.append(f"Skills: {', '.join(self.skills)}")
        if self.location.strip():
            parts.append(f"Location: {self.location.strip()}")
        if self.min_salary_brl is not None:
            parts.append(f"Min Salary: R$ {self.min_salary_brl:,.0f}/mo")
        return " | ".join(parts) if parts else "All jobs (no filters)"

    def derive_live_search_terms(self, default_terms: list[str] | None = None) -> list[str]:
        """Derive deduplicated bilingual EN/PT-BR job-board search terms from user requirements.

        When a specific seniority (such as Junior or Intern) is selected, includes
        seniority-qualified search terms so Indeed/LinkedIn return targeted postings instead
        of mostly Senior/Mid-level listings.
        """
        raw_terms: list[str] = []
        if self.keyword.strip():
            raw_terms.append(self.keyword.strip())
        elif self.skills:
            raw_terms.append(" ".join(self.skills[:2]))
        elif default_terms:
            raw_terms.extend(default_terms)
        else:
            raw_terms.append("AI Engineer")

        base_expanded = expand_role_terms_for_api(raw_terms)

        if self.seniority == "Junior" and base_expanded:
            targeted: list[str] = []
            for term in base_expanded[:4]:
                if "junior" not in term.lower() and "júnior" not in term.lower():
                    targeted.append(f"{term} Junior")
            return [*targeted, *base_expanded]

        if self.seniority == "Intern" and base_expanded:
            base = base_expanded[0]
            if "estágio" not in base.lower() and "intern" not in base.lower():
                return [f"Estágio {base}", f"{base} Intern", *base_expanded]

        if self.seniority == "Senior" and base_expanded:
            targeted = [
                f"Senior {term}"
                for term in base_expanded[:2]
                if "senior" not in term.lower() and "sênior" not in term.lower()
            ]
            return [*targeted, *base_expanded]

        return base_expanded

    def to_agent_prompt(self) -> str:
        """Convert active requirements into a clear prompt for the LangGraph AI Analyst."""
        return (
            f"Analyze the jobs matching these exact requirements: {self.summary()}. "
            "Highlight the most frequent tech stacks, top hiring companies, salary ranges (when available), "
            "and recommend what to focus on to stand out for these roles."
        )


class PaginatedJobsResult(BaseModel):
    """One page of matching job rows plus pagination metadata."""

    items: list[dict[str, Any]]
    total: int
    page: int
    page_size: int
    total_pages: int


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite database not found at '{resolved}'.")
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _build_where_clause(filters: JobSearchFilters) -> tuple[str, list[Any]]:
    """Build a parameterized SQL WHERE clause enforcing strict Junior vs Intern separation."""
    clauses: list[str] = []
    params: list[Any] = []

    if filters.keyword.strip():
        expanded_terms = expand_keyword_for_sql(filters.keyword)
        term_clauses: list[str] = []
        for term in expanded_terms:
            kw = f"%{term}%"
            term_clauses.append(
                "(LOWER(title) LIKE ? OR LOWER(company) LIKE ? OR LOWER(description) LIKE ?)"
            )
            params.extend([kw, kw, kw])
        if term_clauses:
            clauses.append("(" + " OR ".join(term_clauses) + ")")

    if filters.seniority:
        level = filters.seniority.strip()
        if level == "Junior":
            # Match Junior rows AND legacy rows whose title ends with JR / contains Associate (non-Senior)
            clauses.append(
                "("
                "LOWER(seniority) = 'junior' "
                "OR LOWER(title) LIKE '%junior%' "
                "OR LOWER(title) LIKE '%júnior%' "
                "OR LOWER(title) LIKE '% jr' "
                "OR LOWER(title) LIKE '% jr.%' "
                "OR LOWER(title) LIKE '% jr %' "
                "OR (LOWER(title) LIKE '%associate%' AND LOWER(seniority) NOT IN ('senior', 'staff/lead'))"
                ")"
            )
            # Defensively exclude internships/trainees and senior roles
            clauses.append("LOWER(seniority) NOT IN ('intern', 'senior', 'staff/lead')")
            for pattern in INTERN_TITLE_EXCLUSIONS:
                clauses.append("LOWER(title) NOT LIKE ?")
                params.append(pattern)
        elif level == "Intern":
            intern_checks = ["LOWER(seniority) = 'intern'"]
            for pattern in INTERN_TITLE_EXCLUSIONS:
                intern_checks.append("LOWER(title) LIKE ?")
                params.append(pattern)
            clauses.append("(" + " OR ".join(intern_checks) + ")")
        elif level == "Unspecified":
            clauses.append(
                "(seniority IS NULL OR TRIM(seniority) = '' OR LOWER(seniority) = 'unspecified')"
            )
            for pattern in INTERN_TITLE_EXCLUSIONS:
                clauses.append("LOWER(title) NOT LIKE ?")
                params.append(pattern)
        else:
            clauses.append("LOWER(seniority) = ?")
            params.append(level.lower())

    if filters.work_model:
        wm = filters.work_model.strip().lower()
        if wm == "remote":
            clauses.append("(is_remote = 1 OR LOWER(work_model) = 'remote')")
        else:
            clauses.append("LOWER(work_model) = ?")
            params.append(wm)

    for skill in filters.skills:
        clean_skill = skill.strip().lower()
        if not clean_skill:
            continue
        pat = f"%{clean_skill}%"
        clauses.append("(LOWER(skills) LIKE ? OR LOWER(title) LIKE ? OR LOWER(description) LIKE ?)")
        params.extend([pat, pat, pat])

    if filters.location.strip():
        loc = f"%{filters.location.strip().lower()}%"
        clauses.append("LOWER(location) LIKE ?")
        params.append(loc)

    if filters.min_salary_brl is not None:
        clauses.append("(COALESCE(salary_max_brl, salary_min_brl, 0) >= ?)")
        params.append(float(filters.min_salary_brl))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def search_jobs_page(
    filters: JobSearchFilters,
    page: int = 1,
    page_size: int = 10,
    db_path: Path | None = None,
) -> PaginatedJobsResult:
    """Query a single page of jobs matching structured requirements."""
    target_db = db_path or get_db_path()
    safe_page_size = max(1, min(page_size, 50))
    where_sql, params = _build_where_clause(filters)

    with _open_readonly(target_db) as conn:
        # Deduplicate same (title, company) posted across multiple cities or job boards,
        # preferring the listing with the richest description and most recent date.
        dedup_cte = f"""
            WITH filtered AS (
                SELECT id, title, company, location, is_remote, work_model, seniority,
                       salary_min_brl, salary_max_brl, skills, posted_date, source, job_url,
                       ROW_NUMBER() OVER (
                           PARTITION BY LOWER(TRIM(title)), LOWER(TRIM(company))
                           ORDER BY LENGTH(COALESCE(description, '')) DESC, posted_date DESC, id DESC
                       ) AS rn
                FROM jobs
                {where_sql}
            ),
            dedup AS (
                SELECT id, title, company, location, is_remote, work_model, seniority,
                       salary_min_brl, salary_max_brl, skills, posted_date, source, job_url
                FROM filtered
                WHERE rn = 1
            )
        """
        total = int(conn.execute(f"{dedup_cte} SELECT COUNT(*) FROM dedup", params).fetchone()[0])
        total_pages = max(1, math.ceil(total / safe_page_size))
        safe_page = max(1, min(page, total_pages))
        offset = (safe_page - 1) * safe_page_size

        rows = conn.execute(
            f"""
            {dedup_cte}
            SELECT id, title, company, location, is_remote, work_model, seniority,
                   salary_min_brl, salary_max_brl, skills, posted_date, source, job_url
            FROM dedup
            ORDER BY posted_date DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_page_size, offset],
        ).fetchall()

    return PaginatedJobsResult(
        items=[dict(row) for row in rows],
        total=total,
        page=safe_page,
        page_size=safe_page_size,
        total_pages=total_pages,
    )


def get_job_by_id(job_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch full details for a single job posting by ID."""
    target_db = db_path or get_db_path()
    with _open_readonly(target_db) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None
