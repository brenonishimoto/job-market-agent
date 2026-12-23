"""Unit tests for live paginated ingestion and interactive CLI data-mode selection."""

from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd

from src.cli import prompt_job_filters, run_guided_job_browser, setup_data_source
from src.data import ingest
from src.data.search import JobSearchFilters, get_job_by_id, search_jobs_page
from src.data.synonyms import expand_keyword_for_sql, expand_role_terms_for_api


def test_setup_data_source_selects_sample_mode() -> None:
    """Selecting option 1 loads the curated sample dataset."""
    called: dict[str, Any] = {}

    def fake_sample(*, reset: bool = True) -> int:
        called["reset"] = reset
        return 40

    def fake_live(**kwargs: Any) -> int:
        raise AssertionError("Live loader should not be called in sample mode")

    answers = iter(["1"])
    mode, count, collected = setup_data_source(
        mode=None,
        input_fn=lambda _: next(answers),
        sample_loader=fake_sample,
        live_loader=fake_live,
    )

    assert mode == "sample"
    assert count == 40
    assert collected is None
    assert called["reset"] is True


def test_setup_data_source_selects_live_mode_requirements_first_with_bilingual_expansion() -> None:
    """Selecting option 2 collects requirements first and auto-expands bilingual API terms."""
    captured: dict[str, Any] = {}

    def fake_sample(*, reset: bool = True) -> int:
        raise AssertionError("Sample loader should not be called when live returns jobs")

    def fake_live(**kwargs: Any) -> int:
        captured.update(kwargs)
        return 112

    # [2] Live -> keyword, seniority(3=Junior), work_model(2=Remote), skills, location, min_salary, include_linkedin(y)
    answers = iter(["2", "AI Engineer", "3", "2", "Python", "Brazil", "", "y"])
    mode, count, collected = setup_data_source(
        mode=None,
        input_fn=lambda _: next(answers),
        sample_loader=fake_sample,
        live_loader=fake_live,
    )

    assert mode == "live"
    assert count == 112
    assert collected is not None
    assert collected.keyword == "AI Engineer"
    assert collected.seniority == "Junior"
    assert collected.work_model == "Remote"
    assert captured["search_terms"] == [
        "AI Engineer Junior",
        "Engenheiro de IA Junior",
        "AI Engineer",
        "Engenheiro de IA",
    ]
    assert captured["location"] == "Brazil"
    assert captured["include_linkedin"] is True
    assert captured["fetch_all"] is True
    assert captured["reset"] is True
    assert captured["fetch_linkedin_descriptions"] is False
    assert captured["is_remote"] is True


def test_setup_data_source_live_falls_back_to_sample_when_zero_jobs() -> None:
    """If live API returns 0 jobs, CLI safely falls back to the sample dataset."""
    answers = iter(["2", "AI Engineer", "1", "1", "", "Brazil", "", "n"])
    mode, count, collected = setup_data_source(
        mode=None,
        input_fn=lambda _: next(answers),
        sample_loader=lambda *, reset=True: 40,
        live_loader=lambda **kwargs: 0,
    )

    assert mode == "sample"
    assert count == 40
    assert collected is not None


def test_setup_data_source_only_accepts_sample_or_live() -> None:
    """Startup menu strictly offers options 1 (sample) and 2 (live), rejecting invalid inputs."""
    answers = iter(["3", "1"])
    mode, count, collected = setup_data_source(
        mode=None,
        input_fn=lambda _: next(answers),
        sample_loader=lambda *, reset=True: 40,
    )

    assert mode == "sample"
    assert count == 40
    assert collected is None


def test_ingest_from_live_paginates_and_uses_fetch_description(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify fetch_all paginates Indeed until exhausted and uses non-deprecated fetch_description."""
    calls: list[dict[str, Any]] = []

    def fake_scrape_jobs(**kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        site = kwargs["site_name"][0]
        if site == "indeed":
            offset = kwargs.get("offset", 0)
            if offset == 0:
                return pd.DataFrame(
                    [
                        {
                            "title": f"AI Engineer {i}",
                            "company": f"Company {i}",
                            "location": "São Paulo, SP",
                            "is_remote": False,
                            "description": "Python LangGraph FastAPI RAG",
                            "site": "indeed",
                            "date_posted": "2026-12-20",
                            "job_url": f"https://example.com/indeed/{i}",
                        }
                        for i in range(50)
                    ]
                )
            return pd.DataFrame(
                [
                    {
                        "title": "Staff AI Engineer 51",
                        "company": "Company 51",
                        "location": "Remote - Brazil",
                        "is_remote": True,
                        "description": "Python PyTorch AWS",
                        "site": "indeed",
                        "date_posted": "2026-12-21",
                        "job_url": "https://example.com/indeed/51",
                    }
                ]
            )
        return pd.DataFrame(
            [
                {
                    "title": "Senior LLM Engineer",
                    "company": "CloudWalk",
                    "location": "Remote - Brazil",
                    "is_remote": True,
                    "description": "",
                    "site": "linkedin",
                    "date_posted": "2026-12-21",
                    "job_url": "https://example.com/linkedin/1",
                }
            ]
        )

    fake_module = types.ModuleType("jobspy")
    fake_module.scrape_jobs = fake_scrape_jobs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jobspy", fake_module)
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)

    db_path = tmp_path / "live_jobs.db"
    inserted = ingest.ingest_from_live(
        search_terms=["AI Engineer"],
        results_indeed=50,
        include_linkedin=True,
        results_linkedin=20,
        fetch_linkedin_descriptions=False,
        db_path=db_path,
        reset=True,
        fetch_all=True,
        max_results_per_term=100,
    )

    assert inserted == 52
    with sqlite3.connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    assert total == 52

    indeed_calls = [c for c in calls if c["site_name"] == ["indeed"]]
    assert [c["offset"] for c in indeed_calls] == [0, 50]

    linkedin_calls = [c for c in calls if c["site_name"] == ["linkedin"]]
    assert len(linkedin_calls) == 1
    assert "linkedin_fetch_description" not in linkedin_calls[0]
    assert linkedin_calls[0]["fetch_description"] is False


def test_infer_seniority_separates_intern_from_junior() -> None:
    """Ensure internships/estágio/trainee are classified as Intern, never Junior."""
    assert ingest.infer_seniority("Estágio em Engenharia (Samsung)") == "Intern"
    assert ingest.infer_seniority("AI Engineering Intern") == "Intern"
    assert ingest.infer_seniority("Programa Trainee de Dados") == "Intern"
    assert ingest.infer_seniority("Junior AI Engineer") == "Junior"
    assert ingest.infer_seniority("Desenvolvedor Python Júnior") == "Junior"
    assert ingest.infer_seniority("Analista de Sistemas e IA JR") == "Junior"
    assert ingest.infer_seniority("AI Engineer Associate") == "Junior"
    assert ingest.infer_seniority("Senior Associate, InfoSec Solutions") == "Senior"
    assert ingest.infer_seniority("Senior AI Engineer") == "Senior"
    assert ingest.infer_seniority("Staff Applied AI Engineer") == "Staff/Lead"
    assert ingest.infer_seniority("AI Engineer | PL (Remote)") == "Mid-level"
    assert ingest.infer_seniority("Mid-Level AI Engineer") == "Mid-level"
    assert ingest.infer_seniority("AI Engineer") == "Unspecified"
    assert ingest.infer_seniority("Applied AI Engineer") == "Unspecified"


def test_infer_work_model_prioritizes_explicit_hybrid_in_title() -> None:
    """Explicit Hybrid markers in title must override loose is_remote=True flags."""
    assert (
        ingest.infer_work_model(
            is_remote=True,
            location="Belo Horizonte, MG, Brazil",
            title="Analista de MarTech & AI Builder Jr I Híbrido - BH",
        )
        == "Hybrid"
    )
    assert (
        ingest.infer_work_model(
            is_remote=False,
            location="São Paulo, SP, Brazil",
            title="Octadesk | Analista de Suporte Técnico Junior | Híbrido",
        )
        == "Hybrid"
    )
    assert (
        ingest.infer_work_model(
            is_remote=True,
            location="Brazil",
            title="Junior AI Engineer",
        )
        == "Remote"
    )
    assert (
        ingest.infer_work_model(
            is_remote=True,
            location="São Paulo, SP",
            title="AI Engineer (Presencial)",
        )
        == "On-site"
    )


def test_ingest_from_live_never_relabels_onsite_linkedin_jobs_as_remote(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """LinkedIn ignores is_remote in jobspy; ensure on-site LinkedIn results are filtered out, not relabeled."""
    captured_linkedin_call: dict[str, Any] = {}

    def fake_scrape_jobs(**kwargs: Any) -> pd.DataFrame:
        if kwargs["site_name"] == ["indeed"]:
            return pd.DataFrame()
        captured_linkedin_call.update(kwargs)
        return pd.DataFrame(
            [
                {
                    "title": "Engenheiro de IA Júnior (Presencial)",
                    "company": "Empresa Presencial",
                    "location": "São Paulo, SP, Brazil",
                    "is_remote": False,
                    "description": "",
                    "site": "linkedin",
                    "date_posted": "2026-12-22",
                    "job_url": "https://www.linkedin.com/jobs/view/1",
                },
                {
                    "title": "Junior AI Engineer - Remote",
                    "company": "RemoteCo",
                    "location": "Remote, Brazil",
                    "is_remote": True,
                    "description": "",
                    "site": "linkedin",
                    "date_posted": "2026-12-22",
                    "job_url": "https://www.linkedin.com/jobs/view/2",
                },
            ]
        )

    fake_module = types.ModuleType("jobspy")
    fake_module.scrape_jobs = fake_scrape_jobs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jobspy", fake_module)
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)

    db_path = tmp_path / "remote_linkedin.db"
    inserted = ingest.ingest_from_live(
        search_terms=["AI Engineer"],
        include_linkedin=True,
        db_path=db_path,
        reset=True,
        is_remote=True,
    )

    assert "is_remote" not in captured_linkedin_call
    assert captured_linkedin_call["search_term"] == "AI Engineer Remote"
    assert inserted == 1
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT company, work_model FROM jobs").fetchall()
    assert rows == [("RemoteCo", "Remote")]


def test_unspecified_seniority_search_and_tab_switching(tmp_path: Path) -> None:
    """Jobs without explicit seniority are browsable in a separate Unspecified Seniority tab."""
    db_path = tmp_path / "tabs.db"
    rows = pd.DataFrame(
        [
            {
                "title": "Junior AI Engineer",
                "company": "JuniorCo",
                "location": "Remote - Brazil",
                "is_remote": 1,
                "work_model": "Remote",
                "seniority": "Junior",
                "skills": "Python, LangGraph",
                "description": "Entry role",
                "source": "indeed",
                "posted_date": "2026-12-22",
                "job_url": "https://example.com/jr",
            },
            {
                "title": "AI Engineer",
                "company": "OpenLevelCo",
                "location": "Remote - Brazil",
                "is_remote": 1,
                "work_model": "Remote",
                "seniority": "Unspecified",
                "skills": "Python, RAG",
                "description": "Build LLM apps",
                "source": "indeed",
                "posted_date": "2026-12-22",
                "job_url": "https://example.com/unspec",
            },
        ]
    )
    with ingest.init_db(db_path, reset=True) as conn:
        ingest.insert_jobs_dataframe(conn, rows)

    unspec_res = search_jobs_page(
        JobSearchFilters(keyword="AI Engineer", seniority="Unspecified", work_model="Remote"),
        db_path=db_path,
    )
    assert unspec_res.total == 1
    assert unspec_res.items[0]["company"] == "OpenLevelCo"

    # Simulate switching to Unspecified tab ('t'), back ('t'), and quitting ('q')
    commands = iter(["t", "t", "q"])
    outcome = run_guided_job_browser(
        db_path=db_path,
        initial_filters=JobSearchFilters(keyword="AI Engineer", seniority="Junior", work_model="Remote"),
        input_fn=lambda _: next(commands),
    )
    assert outcome == "exit"


def test_search_jobs_page_excludes_internships_from_junior_and_paginates(tmp_path: Path) -> None:
    """Validate strict Junior vs Intern filtering, skill filters, and page navigation."""
    db_path = tmp_path / "search_jobs.db"
    rows = pd.DataFrame(
        [
            {
                "title": "Estágio em Engenharia de IA",
                "company": "Samsung",
                "location": "Manaus, AM",
                "is_remote": 0,
                "work_model": "On-site",
                "seniority": "Junior",  # Intentionally dirty legacy row to verify defensive exclusion
                "salary_min_brl": 2900,
                "salary_max_brl": 2900,
                "skills": "Python",
                "description": "Internship role",
                "source": "indeed",
                "posted_date": "2026-12-21",
                "job_url": "https://example.com/intern",
            },
            *[
                {
                    "title": f"Junior AI Engineer #{i}",
                    "company": f"TechCo {i}",
                    "location": "Remote - Brazil",
                    "is_remote": 1,
                    "work_model": "Remote",
                    "seniority": "Junior",
                    "salary_min_brl": 8000,
                    "salary_max_brl": 10000,
                    "skills": "Python, LangGraph, RAG",
                    "description": "Build LLM agents in production",
                    "source": "indeed",
                    "posted_date": f"2026-12-{10 + i:02d}",
                    "job_url": f"https://example.com/jr/{i}",
                }
                for i in range(1, 6)
            ],
        ]
    )
    with ingest.init_db(db_path, reset=True) as conn:
        ingest.insert_jobs_dataframe(conn, rows)

    # Junior filter must exclude the Estágio row and paginate 5 junior roles across 3 pages of size 2
    jr_filters = JobSearchFilters(seniority="Junior", work_model="Remote", skills=["Python", "RAG"])
    page_1 = search_jobs_page(jr_filters, page=1, page_size=2, db_path=db_path)
    page_2 = search_jobs_page(jr_filters, page=2, page_size=2, db_path=db_path)
    page_3 = search_jobs_page(jr_filters, page=3, page_size=2, db_path=db_path)

    assert page_1.total == 5
    assert page_1.total_pages == 3
    assert len(page_1.items) == 2
    assert len(page_2.items) == 2
    assert len(page_3.items) == 1
    assert all("Estágio" not in item["title"] for item in page_1.items + page_2.items + page_3.items)

    # Intern filter finds the Estágio row
    intern_page = search_jobs_page(JobSearchFilters(seniority="Intern"), page=1, page_size=10, db_path=db_path)
    assert intern_page.total == 1
    assert "Estágio" in intern_page.items[0]["title"]

    # Detail lookup by ID works
    detail = get_job_by_id(page_1.items[0]["id"], db_path=db_path)
    assert detail is not None
    assert detail["company"] == page_1.items[0]["company"]


def test_prompt_job_filters_parses_user_requirements() -> None:
    """Verify guided filter prompts map choices cleanly into JobSearchFilters."""
    answers = iter(["AI Engineer", "3", "2", "Python, LangGraph", "Brazil", "8000"])
    filters = prompt_job_filters(input_fn=lambda _: next(answers))

    assert filters.keyword == "AI Engineer"
    assert filters.seniority == "Junior"
    assert filters.work_model == "Remote"
    assert filters.skills == ["Python", "LangGraph"]
    assert filters.location == "Brazil"
    assert filters.min_salary_brl == 8000.0


def test_bilingual_role_synonym_expansion_and_sql_matching(tmp_path: Path) -> None:
    """Ensure EN/PT-BR variants, gender-inclusive '(a)', typos, and dedup all work together."""
    assert expand_role_terms_for_api(["AI Engineer"]) == ["AI Engineer", "Engenheiro de IA"]
    assert expand_role_terms_for_api(["AI Enginner"]) == ["AI Engineer", "Engenheiro de IA"]
    assert expand_role_terms_for_api(["AI Engineer", "engenheiro de IA"]) == [
        "AI Engineer",
        "Engenheiro de IA",
    ]
    assert expand_role_terms_for_api(["desenvolvedor fullstack"]) == [
        "Fullstack Developer",
        "Desenvolvedor Fullstack",
    ]
    assert "engenheiro de ia" in expand_keyword_for_sql("AI Engineer")
    assert "engenheiro(a) de ia" in expand_keyword_for_sql("AI Enginner")
    assert "ai engineer" in expand_keyword_for_sql("Engenheiro de IA")

    db_path = tmp_path / "bilingual.db"
    rows = pd.DataFrame(
        [
            {
                "title": "Engenheiro(a) de IA Generativa (Agentic AI) Júnior - Recife",
                "company": "Deloitte",
                "location": "Recife, PE, Brazil",
                "is_remote": 0,
                "work_model": "Hybrid",
                "seniority": "Junior",
                "skills": "Python, LangGraph",
                "description": "Agentes de IA generativa em produção",
                "source": "indeed",
                "posted_date": "2026-12-21",
                "job_url": "https://example.com/1",
            },
            {
                # Duplicate of Deloitte posting on LinkedIn with slightly different location string
                "title": "Engenheiro(a) de IA Generativa (Agentic AI) Júnior - Recife",
                "company": "Deloitte",
                "location": "Recife, Pernambuco, Brazil",
                "is_remote": 0,
                "work_model": "Hybrid",
                "seniority": "Junior",
                "skills": "",
                "description": "",
                "source": "linkedin",
                "posted_date": "2026-12-21",
                "job_url": "https://example.com/1-dup",
            },
            {
                "title": "Senior AI Engineer",
                "company": "Nubank",
                "location": "São Paulo, SP",
                "is_remote": 0,
                "work_model": "Hybrid",
                "seniority": "Senior",
                "skills": "Python, RAG",
                "description": "Production LLMs",
                "source": "indeed",
                "posted_date": "2026-12-21",
                "job_url": "https://example.com/2",
            },
        ]
    )
    with ingest.init_db(db_path, reset=True) as conn:
        ingest.insert_jobs_dataframe(conn, rows)

    # Typo 'AI Enginner' matches both Deloitte (deduplicated) and Nubank
    res_typo = search_jobs_page(JobSearchFilters(keyword="AI Enginner"), db_path=db_path)
    res_pt = search_jobs_page(JobSearchFilters(keyword="Engenheiro de IA"), db_path=db_path)
    assert res_typo.total == 2
    assert res_pt.total == 2
    # Deduplication keeps the Indeed listing with richer description
    deloitte_row = next(r for r in res_typo.items if r["company"] == "Deloitte")
    assert deloitte_row["source"] == "indeed"
