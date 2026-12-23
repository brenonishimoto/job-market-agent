"""Interactive Rich terminal CLI for job-market-agent with guided search, pagination, and AI chat."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.agent.graph import build_agent_graph, extract_text_content
from src.config import (
    configure_logging,
    get_db_path,
    get_gemini_model,
    get_gemini_thinking_level,
    get_llm_timeout,
    get_logs_dir,
    get_max_iterations,
    get_max_sql_retries,
)
from src.data.ingest import ingest_from_live, ingest_from_sample
from src.data.search import JobSearchFilters, get_job_by_id, search_jobs_page
from src.tools.sql_tool import SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX

DEFAULT_LIVE_SEARCH_TERMS = "AI Engineer, Machine Learning Engineer, Data Scientist"
DEFAULT_LIVE_LOCATION = "Brazil"
DEFAULT_PAGE_SIZE = 10

SENIORITY_MENU: dict[str, str | None] = {
    "": None,
    "1": None,
    "all": None,
    "2": "Intern",
    "intern": "Intern",
    "estagio": "Intern",
    "estágio": "Intern",
    "3": "Junior",
    "junior": "Junior",
    "júnior": "Junior",
    "4": "Mid-level",
    "mid": "Mid-level",
    "mid-level": "Mid-level",
    "pleno": "Mid-level",
    "5": "Senior",
    "senior": "Senior",
    "sênior": "Senior",
    "6": "Staff/Lead",
    "staff": "Staff/Lead",
    "lead": "Staff/Lead",
    "7": "Unspecified",
    "unspecified": "Unspecified",
    "sem": "Unspecified",
}

WORK_MODEL_MENU: dict[str, str | None] = {
    "": None,
    "1": None,
    "all": None,
    "2": "Remote",
    "remote": "Remote",
    "remoto": "Remote",
    "3": "Hybrid",
    "hybrid": "Hybrid",
    "hibrido": "Hybrid",
    "híbrido": "Hybrid",
    "4": "On-site",
    "on-site": "On-site",
    "onsite": "On-site",
    "presencial": "On-site",
}

console = Console()


def _enable_line_buffering() -> None:
    """Ensure stdout/stderr flush line-by-line on Windows terminals (including Git Bash/UCRT64)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            with contextlib.suppress(OSError, ValueError):
                stream.reconfigure(line_buffering=True)


def _truncate(text: str, limit: int = 160) -> str:
    """Shorten long strings for clean terminal output."""
    single_line = " ".join(text.split())
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 3] + "..."


def _format_salary(min_val: Any, max_val: Any) -> str:
    """Format monthly BRL salary range concisely for tables."""
    if min_val and max_val:
        return f"R$ {float(min_val) / 1000:.1f}k–{float(max_val) / 1000:.1f}k"
    if min_val:
        return f"R$ {float(min_val):,.0f}+"
    if max_val:
        return f"Up to R$ {float(max_val):,.0f}"
    return "-"


def _style_work_model(model: str) -> Text:
    val = (model or "-").strip()
    color = {"Remote": "green", "Hybrid": "yellow", "On-site": "dim"}.get(val, "white")
    return Text(val, style=color)


def _style_seniority(level: str) -> Text:
    val = (level or "-").strip()
    color = {
        "Intern": "magenta",
        "Junior": "cyan",
        "Mid-level": "white",
        "Senior": "blue",
        "Staff/Lead": "bold bright_blue",
        "Unspecified": "dim yellow",
    }.get(val, "white")
    return Text(val, style=color)


def _summarize_tool_output(tool_name: str, content: str) -> str:
    """Format a concise summary of a tool's output for display."""
    if content.startswith((SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX)):
        return f"[bold red]SQL self-correction needed:[/bold red] {_truncate(content, 180)}"

    if tool_name == "run_sql_query":
        try:
            payload = json.loads(content)
            return (
                f"[green]OK[/green] ({payload.get('row_count', 0)} row(s)"
                f"{', truncated' if payload.get('truncated') else ''})"
            )
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "get_db_schema":
        try:
            payload = json.loads(content)
            tables = [
                f"{t['table']} ({t['row_count']} rows)" for t in payload.get("tables", [])
            ]
            return f"[green]Schema loaded:[/green] {', '.join(tables)}"
        except json.JSONDecodeError:
            return _truncate(content)

    if tool_name == "web_search":
        try:
            payload = json.loads(content)
            if payload.get("error"):
                return f"[yellow]Warning:[/yellow] {payload['error']}"
            return f"[green]OK[/green] ({payload.get('count', 0)} web result(s))"
        except json.JSONDecodeError:
            return _truncate(content)

    return _truncate(content, 180)


def setup_data_source(
    mode: str | None = None,
    input_fn: Callable[[str], str] = input,
    sample_loader: Callable[..., int] = ingest_from_sample,
    live_loader: Callable[..., int] = ingest_from_live,
    default_search_terms: str = DEFAULT_LIVE_SEARCH_TERMS,
    default_location: str = DEFAULT_LIVE_LOCATION,
    max_results_per_term: int = 200,
    initial_filters: JobSearchFilters | None = None,
) -> tuple[str, int, JobSearchFilters | None]:
    """Select data mode (Sample or Live), collect requirements first for Live, and populate SQLite.

    Returns:
        A tuple of `(selected_mode, loaded_job_count, collected_filters_or_none)`.
    """
    selected = mode
    if selected is None:
        console.print(
            Panel(
                "[bold cyan]\\[1] Sample mode[/bold cyan] — Curated local sample dataset (40 jobs, instant)\n"
                "[bold green]\\[2] Live mode[/bold green]   — Define your requirements first, then fetch all matching real jobs via JobSpy",
                title="[bold]job-market-agent — Select Data Mode[/bold]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )

        while True:
            raw_choice = input_fn("Choose an option [1/2] (default: 1): ").strip().lower()
            if raw_choice in {"", "1", "sample"}:
                selected = "sample"
                break
            if raw_choice in {"2", "live"}:
                selected = "live"
                break
            console.print("[yellow]Invalid option. Please enter 1 (sample) or 2 (live).[/yellow]")

    if selected == "sample":
        with console.status("[cyan]Loading curated sample dataset into SQLite...[/cyan]"):
            count = sample_loader(reset=True)
        console.print(f"[green]Ready:[/green] Loaded [bold]{count}[/bold] sample job(s).\n")
        return ("sample", count, initial_filters)

    # Live mode: ask user requirements FIRST, then automatically derive bilingual API search terms
    filters = initial_filters or prompt_job_filters(input_fn=input_fn)
    default_terms_list = [t.strip() for t in default_search_terms.split(",") if t.strip()]
    search_terms = filters.derive_live_search_terms(default_terms=default_terms_list)
    scrape_location = filters.location.strip() or default_location
    remote_only = filters.work_model == "Remote"

    console.print(
        Panel(
            f"[bold]Your requirements:[/bold] {filters.summary()}\n"
            f"[bold]Auto-expanded bilingual API terms:[/bold] {', '.join(search_terms)}\n"
            f"[bold]Target location:[/bold] {scrape_location}  |  "
            f"[bold]Remote-only API filter:[/bold] {'Yes' if remote_only else 'No'}",
            title="[bold green]Live Job Collection Plan[/bold green]",
            border_style="green",
            box=box.ROUNDED,
        )
    )

    linkedin_choice = (
        input_fn("Include LinkedIn in addition to Indeed? [y/N] (default: N): ").strip().lower()
    )
    include_linkedin = linkedin_choice in {"y", "yes", "s", "sim"}

    sources_label = "Indeed + LinkedIn" if include_linkedin else "Indeed"
    with console.status(
        f"[green]Fetching all available live jobs for {search_terms} in '{scrape_location}' ({sources_label})...[/green]"
    ):
        count = live_loader(
            search_terms=search_terms,
            location=scrape_location,
            results_indeed=100,
            include_linkedin=include_linkedin,
            results_linkedin=50,
            fetch_linkedin_descriptions=False,
            hours_old=720,
            reset=True,
            fetch_all=True,
            max_results_per_term=max_results_per_term,
            is_remote=remote_only,
        )

    if count == 0:
        console.print(
            "[yellow]Live API returned 0 jobs (network/rate-limit issue). "
            "Falling back to the curated sample dataset.[/yellow]"
        )
        fallback_count = sample_loader(reset=True)
        console.print(f"[green]Ready:[/green] Loaded [bold]{fallback_count}[/bold] sample job(s).\n")
        return ("sample", fallback_count, filters)

    console.print(f"[green]Ready:[/green] Loaded [bold]{count}[/bold] real job(s) into SQLite.\n")
    return ("live", count, filters)


def prompt_job_filters(input_fn: Callable[[str], str] = input) -> JobSearchFilters:
    """Interactively collect structured job search requirements before querying SQLite."""
    console.print(
        Panel(
            "Define your job requirements below (press [bold]Enter[/bold] to skip any filter).\n"
            "[dim]Tip: Bilingual role synonyms are matched automatically (e.g. 'AI Engineer' = 'Engenheiro de IA').\n"
            "Note: 'Junior' strictly excludes Internships / Estágio / Trainee roles.[/dim]",
            title="[bold cyan]Guided Job Search — Set Your Requirements[/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )

    keyword = input_fn(
        "Role / keywords (comma-separated, e.g. AI Engineer, Fullstack Developer): "
    ).strip()

    console.print(
        "  Seniority: [dim]\\[1] All[/dim] | [magenta]\\[2] Intern[/magenta] | "
        "[cyan]\\[3] Junior[/cyan] | [white]\\[4] Mid-level[/white] | "
        "[blue]\\[5] Senior[/blue] | [bold bright_blue]\\[6] Staff/Lead[/bold bright_blue] | "
        "[dim yellow]\\[7] Unspecified[/dim yellow]"
    )
    while True:
        sen_raw = input_fn("Seniority [1-7] (default: 1): ").strip().lower()
        if sen_raw in SENIORITY_MENU:
            seniority = SENIORITY_MENU[sen_raw]
            break
        console.print("[yellow]Invalid seniority choice. Choose 1 to 7.[/yellow]")

    console.print(
        "  Work model: [dim]\\[1] All[/dim] | [green]\\[2] Remote[/green] | "
        "[yellow]\\[3] Hybrid[/yellow] | [dim]\\[4] On-site[/dim]"
    )
    while True:
        wm_raw = input_fn("Work model [1-4] (default: 1): ").strip().lower()
        if wm_raw in WORK_MODEL_MENU:
            work_model = WORK_MODEL_MENU[wm_raw]
            break
        console.print("[yellow]Invalid work model choice. Choose 1 to 4.[/yellow]")

    skills_raw = input_fn("Required skills (comma-separated, e.g. Python, LangGraph, AWS): ").strip()
    skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

    location = input_fn("Location (e.g. São Paulo, Remote, Brazil): ").strip()

    min_salary_brl: float | None = None
    while True:
        sal_raw = input_fn("Minimum monthly salary in BRL (optional, e.g. 10000): ").strip()
        if not sal_raw:
            break
        cleaned = sal_raw.replace("R$", "").replace(".", "").replace(",", ".").strip()
        try:
            parsed = float(cleaned)
            if parsed < 0:
                raise ValueError
            min_salary_brl = parsed
            break
        except ValueError:
            console.print("[yellow]Please enter a valid number (or press Enter to skip).[/yellow]")

    return JobSearchFilters(
        keyword=keyword,
        seniority=seniority,
        work_model=work_model,
        skills=skills,
        location=location,
        min_salary_brl=min_salary_brl,
    )


def _render_jobs_page(filters: JobSearchFilters, result_page: Any) -> None:
    """Render a clean, readable Rich table for the current page of filtered jobs."""
    console.print()
    table = Table(
        title=(
            f"[bold cyan]Matching Jobs ({result_page.total} found)[/bold cyan] — "
            f"[bold]Page {result_page.page}/{result_page.total_pages}[/bold]"
        ),
        caption=f"[dim]Filters: {filters.summary()}[/dim]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold white on grey19",
        expand=True,
    )
    table.add_column("ID", style="bold cyan", justify="right", no_wrap=True, width=5)
    table.add_column("Role / Company", ratio=4)
    table.add_column("Location / Model", ratio=2)
    table.add_column("Salary", justify="right", no_wrap=True, width=14)
    table.add_column("Skills", style="dim", ratio=2)
    table.add_column("Link", ratio=4, overflow="fold")

    for job in result_page.items:
        role_cell = Text()
        role_cell.append(_truncate(str(job.get("title") or "-"), 65), style="bold white")
        role_cell.append("\n")
        role_cell.append(_truncate(str(job.get("company") or "-"), 45), style="green")

        meta_cell = Text()
        meta_cell.append(_truncate(str(job.get("location") or "-"), 28), style="dim")
        meta_cell.append("\n")
        meta_cell.append_text(_style_work_model(str(job.get("work_model") or "-")))
        meta_cell.append(" · ", style="dim")
        meta_cell.append_text(_style_seniority(str(job.get("seniority") or "-")))

        job_url = str(job.get("job_url") or "").strip()
        link_cell = (
            Text(job_url, style=f"underline bright_cyan link {job_url}")
            if job_url
            else Text("-", style="dim")
        )

        table.add_row(
            str(job["id"]),
            role_cell,
            meta_cell,
            _format_salary(job.get("salary_min_brl"), job.get("salary_max_brl")),
            _truncate(str(job.get("skills") or "-"), 45),
            link_cell,
        )

    console.print(table)


def _render_job_detail(job: dict[str, Any]) -> None:
    """Render full details of a single job posting in a styled Rich panel."""
    salary = _format_salary(job.get("salary_min_brl"), job.get("salary_max_brl"))
    body = (
        f"[bold white]{job.get('title')}[/bold white] at [bold green]{job.get('company')}[/bold green]\n"
        f"[dim]Location:[/dim] {job.get('location') or '-'}  |  "
        f"[dim]Model:[/dim] {job.get('work_model') or '-'}  |  "
        f"[dim]Seniority:[/dim] {job.get('seniority') or '-'}  |  "
        f"[dim]Salary:[/dim] {salary}\n"
        f"[dim]Posted:[/dim] {job.get('posted_date') or '-'}  |  "
        f"[dim]Source:[/dim] {job.get('source') or '-'}\n"
        f"[dim]Skills:[/dim] {job.get('skills') or 'Not extracted'}\n"
        f"[dim]URL:[/dim] {job.get('job_url') or 'N/A'}\n\n"
        f"[bold]Description:[/bold]\n{(job.get('description') or 'No description available.').strip()}"
    )
    console.print(
        Panel(
            body,
            title=f"[bold cyan]Job Details — ID #{job['id']}[/bold cyan]",
            border_style="bright_blue",
            box=box.ROUNDED,
        )
    )


def _render_tab_bar(
    active_tab: str,
    exact_label: str,
    exact_total: int,
    unspecified_total: int,
) -> None:
    """Render a clean tab header switching between Exact Seniority and Unspecified Seniority."""
    if active_tab == "exact":
        tab_exact = f"[bold black on cyan] {exact_label} ({exact_total}) [/bold black on cyan]"
        tab_unspec = f"[dim] Unspecified Seniority ({unspecified_total}) [/dim]"
    else:
        tab_exact = f"[dim] {exact_label} ({exact_total}) [/dim]"
        tab_unspec = (
            f"[bold black on yellow] Unspecified Seniority ({unspecified_total}) [/bold black on yellow]"
        )
    console.print(f"\n  {tab_exact}   {tab_unspec}   [dim](press \\[t] to switch tab)[/dim]")


def run_guided_job_browser(
    graph: CompiledStateGraph | None = None,
    thread_id: str | None = None,
    max_iterations: int = 8,
    max_sql_retries: int = 3,
    page_size: int = DEFAULT_PAGE_SIZE,
    db_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    initial_filters: JobSearchFilters | None = None,
) -> str:
    """Interactive filter-first workflow with pagination, Unspecified Seniority tab, and AI handoff.

    Returns:
        `'chat'` to continue in free-form AI chat or `'exit'` to quit the CLI.
    """
    base_filters = initial_filters or prompt_job_filters(input_fn=input_fn)
    active_tab = "exact"
    tab_pages: dict[str, int] = {"exact": 1, "unspecified": 1}
    needs_render = True
    result = None

    while True:
        has_unspecified_tab = (
            base_filters.seniority is not None and base_filters.seniority != "Unspecified"
        )
        if not has_unspecified_tab:
            active_tab = "exact"

        unspecified_filters = (
            base_filters.model_copy(update={"seniority": "Unspecified"})
            if has_unspecified_tab
            else None
        )
        active_filters = (
            unspecified_filters
            if (active_tab == "unspecified" and unspecified_filters is not None)
            else base_filters
        )

        if needs_render or result is None:
            result = search_jobs_page(
                filters=active_filters,
                page=tab_pages[active_tab],
                page_size=page_size,
                db_path=db_path,
            )

            exact_total = result.total
            unspecified_total = 0
            if has_unspecified_tab and unspecified_filters is not None:
                if active_tab == "exact":
                    unspecified_total = search_jobs_page(
                        filters=unspecified_filters, page=1, page_size=1, db_path=db_path
                    ).total
                else:
                    unspecified_total = result.total
                    exact_total = search_jobs_page(
                        filters=base_filters, page=1, page_size=1, db_path=db_path
                    ).total
                _render_tab_bar(
                    active_tab=active_tab,
                    exact_label=f"Seniority: {base_filters.seniority}",
                    exact_total=exact_total,
                    unspecified_total=unspecified_total,
                )

            if result.total == 0:
                extra_hint = (
                    f"\n[cyan]Tip:[/cyan] {unspecified_total} job(s) match your other requirements "
                    "without explicit seniority — press [bold]\\[t][/bold] to view them."
                    if (has_unspecified_tab and active_tab == "exact" and unspecified_total > 0)
                    else ""
                )
                console.print(
                    Panel(
                        f"[yellow]No jobs matched this tab.[/yellow]\n"
                        f"[dim]Filters: {active_filters.summary()}[/dim]{extra_hint}",
                        border_style="yellow",
                        box=box.ROUNDED,
                    )
                )
                tab_opt = "[t] Switch tab | " if has_unspecified_tab else ""
                action = input_fn(f"{tab_opt}[f] New filters | [c] AI Chat | [q] Exit > ").strip().lower()
                if has_unspecified_tab and action in {"t", "tab", "u"}:
                    active_tab = "unspecified" if active_tab == "exact" else "exact"
                    needs_render = True
                    continue
                if action in {"f", ""}:
                    base_filters = prompt_job_filters(input_fn=input_fn)
                    active_tab = "exact"
                    tab_pages = {"exact": 1, "unspecified": 1}
                    needs_render = True
                    continue
                if action == "c":
                    return "chat"
                return "exit"

            tab_pages[active_tab] = result.page
            _render_jobs_page(active_filters, result)
            tab_shortcut = "[bold yellow]\\[t][/bold yellow] Switch tab  " if has_unspecified_tab else ""
            console.print(
                "[bold cyan]\\[n][/bold cyan] Next  "
                "[bold cyan]\\[p][/bold cyan] Prev  "
                f"{tab_shortcut}"
                "[bold cyan]\\[<ID>][/bold cyan] Details  "
                "[bold green]\\[a][/bold green] Analyze with AI  "
                "[bold yellow]\\[f][/bold yellow] Filters  "
                "[bold magenta]\\[c][/bold magenta] AI Chat  "
                "[dim]\\[q] Quit[/dim]"
            )
            needs_render = False

        cmd = input_fn("Browse > ").strip().lower()
        if cmd in {"n", "next", ">", ""}:
            if tab_pages[active_tab] < result.total_pages:
                tab_pages[active_tab] += 1
                needs_render = True
            else:
                console.print("[dim]Already on the last page.[/dim]")
        elif cmd in {"p", "prev", "<"}:
            if tab_pages[active_tab] > 1:
                tab_pages[active_tab] -= 1
                needs_render = True
            else:
                console.print("[dim]Already on the first page.[/dim]")
        elif cmd in {"t", "tab", "u"}:
            if has_unspecified_tab:
                active_tab = "unspecified" if active_tab == "exact" else "exact"
                needs_render = True
            else:
                console.print("[dim]Tab switching is available when a specific seniority is selected.[/dim]")
        elif cmd.startswith("g "):
            with contextlib.suppress(ValueError):
                target_page = int(cmd.split(maxsplit=1)[1])
                clamped = max(1, min(target_page, result.total_pages))
                if clamped != tab_pages[active_tab]:
                    tab_pages[active_tab] = clamped
                    needs_render = True
        elif cmd in {"f", "filter", "filters"}:
            base_filters = prompt_job_filters(input_fn=input_fn)
            active_tab = "exact"
            tab_pages = {"exact": 1, "unspecified": 1}
            needs_render = True
        elif cmd in {"c", "chat"}:
            return "chat"
        elif cmd in {"q", "quit", "exit"}:
            return "exit"
        elif cmd == "a":
            if graph is not None and thread_id is not None:
                run_turn(
                    graph=graph,
                    question=active_filters.to_agent_prompt(),
                    thread_id=thread_id,
                    max_iterations=max_iterations,
                    max_sql_retries=max_sql_retries,
                )
                needs_render = True
            else:
                console.print("[yellow]AI agent is not initialized in this context.[/yellow]")
        elif cmd.isdigit() or (cmd.startswith("d ") and cmd.split(maxsplit=1)[1].isdigit()):
            job_id = int(cmd.split(maxsplit=1)[1]) if cmd.startswith("d ") else int(cmd)
            job = get_job_by_id(job_id, db_path=db_path)
            if job is None:
                console.print(f"[yellow]No job found with ID {job_id}.[/yellow]")
            else:
                _render_job_detail(job)
                input_fn("Press Enter to return to the job list...")
                needs_render = True
        else:
            console.print(
                "[yellow]Unknown command. Use n (next), p (prev), t (switch tab), <ID>, a (AI), f (filters), c (chat), or q (quit).[/yellow]"
            )


def run_turn(
    graph: CompiledStateGraph,
    question: str,
    thread_id: str,
    max_iterations: int,
    max_sql_retries: int,
) -> str:
    """Execute one user turn in the graph with clean Rich progress output and rendered Markdown."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs: dict[str, Any] = {
        "messages": [HumanMessage(content=question)],
        "max_iterations": max_iterations,
        "max_sql_retries": max_sql_retries,
    }

    final_answer = ""
    had_sql_error_in_turn = False

    console.print()
    console.rule(f"[bold cyan]Session {thread_id}[/bold cyan]")

    with console.status("[cyan]Planning approach with Gemini...[/cyan]") as status:
        for update in graph.stream(inputs, config=config, stream_mode="updates"):
            for node_name, node_output in update.items():
                if node_name == "planner":
                    plan_text = node_output.get("plan", "")
                    console.print(
                        Panel(
                            plan_text,
                            title="[bold blue]Plan[/bold blue]",
                            border_style="blue",
                            box=box.ROUNDED,
                        )
                    )
                    status.update("[cyan]Running agent step 1...[/cyan]")

                elif node_name == "agent":
                    iteration = node_output.get("iterations", 0)
                    messages = node_output.get("messages", [])
                    if not messages:
                        continue
                    last_msg = messages[-1]
                    tool_calls = getattr(last_msg, "tool_calls", None) or []

                    if tool_calls:
                        console.print(
                            f"[bold cyan]Step {iteration}/{max_iterations}[/bold cyan] — calling tools:"
                        )
                        for tc in tool_calls:
                            name = tc.get("name", "unknown")
                            args = tc.get("args", {})
                            args_preview = _truncate(json.dumps(args, ensure_ascii=False), 120)
                            console.print(f"  [dim]->[/dim] [bold]{name}[/bold]([dim]{args_preview}[/dim])")
                        status.update(f"[cyan]Executing {tool_calls[0].get('name', 'tool')}...[/cyan]")
                    elif isinstance(last_msg, AIMessage):
                        final_answer = extract_text_content(last_msg.content)

                elif node_name == "tools":
                    sql_retries = node_output.get("sql_retries", 0)
                    for msg in node_output.get("messages", []):
                        if not isinstance(msg, ToolMessage):
                            continue
                        tool_name = msg.name or "tool"
                        content = extract_text_content(msg.content)
                        summary = _summarize_tool_output(tool_name, content)
                        console.print(f"  [dim]<-[/dim] [{tool_name}] {summary}")

                        if tool_name == "run_sql_query":
                            if content.startswith(
                                (SQL_EXECUTION_ERROR_PREFIX, SQL_VALIDATION_ERROR_PREFIX)
                            ):
                                had_sql_error_in_turn = True
                                console.print(
                                    f"     [yellow]SQL self-correction attempt {sql_retries}/{max_sql_retries}[/yellow]"
                                )
                            elif had_sql_error_in_turn:
                                console.print("     [bold green]SQL self-correction succeeded![/bold green]")
                                had_sql_error_in_turn = False
                    status.update("[cyan]Analyzing results with Gemini...[/cyan]")

                elif node_name == "finalize":
                    console.print(
                        "[bold yellow]Safety limit reached — consolidating final answer...[/bold yellow]"
                    )
                    for msg in node_output.get("messages", []):
                        if isinstance(msg, AIMessage):
                            final_answer = extract_text_content(msg.content)

    console.print(
        Panel(
            Markdown(final_answer or "*No text response generated.*"),
            title="[bold green]Final Answer[/bold green]",
            border_style="green",
            box=box.ROUNDED,
        )
    )
    return final_answer


def _print_banner(
    thread_id: str,
    active_mode: str,
    max_iterations: int,
    max_sql_retries: int,
) -> None:
    """Render a clean Rich startup summary banner."""
    info = (
        f"[bold]Model:[/bold] {get_gemini_model()} "
        f"(thinking={get_gemini_thinking_level()}, timeout={get_llm_timeout()}s)\n"
        f"[bold]Data Mode:[/bold] {active_mode}  |  "
        f"[bold]Session:[/bold] {thread_id}\n"
        f"[bold]Guardrails:[/bold] max_iterations={max_iterations}, max_sql_retries={max_sql_retries}  |  "
        f"[bold]Logs:[/bold] {get_logs_dir() / 'agent.log'}\n"
        "[dim]Commands: /search (guided filters & pages) | /mode (sample/live) | /new | /help | /exit[/dim]"
    )
    console.print(
        Panel(
            info,
            title="[bold cyan]job-market-agent — Tech Job Market Analyst[/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )


def _print_help() -> None:
    """Display interactive commands and sample questions."""
    console.print(
        Panel(
            "[bold]Commands:[/bold]\n"
            "  [cyan]/search[/cyan] — Guided filter form + clean paginated job table (n/p/<ID>)\n"
            "  [cyan]/mode[/cyan]   — Switch between Sample and Live JobSpy datasets\n"
            "  [cyan]/new[/cyan]    — Start a fresh session thread (clears memory)\n"
            "  [cyan]/exit[/cyan]   — Quit the application\n\n"
            "[bold]Example AI Analyst questions:[/bold]\n"
            '  1. "Which tech stacks appear most frequently for AI Engineer roles in Brazil, '
            'which companies recently raised funding or launched products, and save a prep dossier?"\n'
            '  2. "Compare remote vs hybrid salaries for Senior roles."\n'
            '  3. "Show Junior roles only (excluding internships) that require Python and RAG."',
            title="[bold]Help[/bold]",
            border_style="blue",
            box=box.ROUNDED,
        )
    )


def _check_api_key() -> bool:
    """Ensure GOOGLE_API_KEY is configured before starting the LLM agent."""
    if not os.getenv("GOOGLE_API_KEY"):
        console.print(
            "[bold red]\\[ERROR][/bold red] GOOGLE_API_KEY environment variable is not set.\n"
            "Copy [bold].env.example[/bold] to [bold].env[/bold] and add your Google AI Studio API key."
        )
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Interactive Rich CLI for job-market-agent with guided search, pagination, and LangGraph AI."
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "live"],
        default=None,
        help="Data mode: 'sample' (curated CSV) or 'live' (fetch all matching jobs via JobSpy).",
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Run a single AI Analyst question and exit (non-interactive mode).",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Session identifier (thread_id) used by MemorySaver.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=get_max_iterations(),
        help="Maximum agent node iterations per question.",
    )
    parser.add_argument(
        "--max-sql-retries",
        type=int,
        default=get_max_sql_retries(),
        help="Maximum consecutive SQL failure retries per question.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help="Number of jobs displayed per page in guided search mode (default: 10).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print raw Python logs to the console in addition to logs/agent.log.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: LOG_LEVEL from .env.",
    )
    return parser


def main() -> None:
    """Entry point for the interactive CLI."""
    _enable_line_buffering()
    args = build_parser().parse_args()
    # Keep console clean by default (logs are always persisted in logs/agent.log)
    configure_logging(level=args.log_level, console_output=args.verbose, log_to_file=True)

    if not _check_api_key():
        sys.exit(1)

    thread_id = args.thread_id or f"session-{uuid.uuid4().hex[:8]}"

    if args.question:
        if args.mode is not None:
            setup_data_source(mode=args.mode)
        elif not get_db_path().exists():
            setup_data_source(mode="sample")
        graph = build_agent_graph()
        run_turn(
            graph=graph,
            question=args.question,
            thread_id=thread_id,
            max_iterations=args.max_iterations,
            max_sql_retries=args.max_sql_retries,
        )
        return

    try:
        active_mode, _, collected_filters = setup_data_source(mode=args.mode)
    except (EOFError, KeyboardInterrupt):
        console.print("\n[dim]Ending session.[/dim]")
        return

    graph = build_agent_graph()
    _print_banner(
        thread_id=thread_id,
        active_mode=active_mode,
        max_iterations=args.max_iterations,
        max_sql_retries=args.max_sql_retries,
    )

    # In Live mode, requirements were already defined upfront -> go straight to paginated results!
    if collected_filters is not None:
        next_view = run_guided_job_browser(
            graph=graph,
            thread_id=thread_id,
            max_iterations=args.max_iterations,
            max_sql_retries=args.max_sql_retries,
            page_size=args.page_size,
            initial_filters=collected_filters,
        )
        if next_view == "exit":
            console.print("[dim]Ending session.[/dim]")
            return
    else:
        console.print(
            "[bold cyan]\\[1] Guided Job Search[/bold cyan] — Set your requirements first, then browse pages (n/p/<ID>)\n"
            "[bold green]\\[2] AI Analyst Chat[/bold green]   — Ask open-ended questions (SQL + Web Search + Dossier)\n"
        )
        try:
            start_flow = input("Choose workflow [1/2] (default: 1): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Ending session.[/dim]")
            return

        if start_flow in {"", "1", "search"}:
            next_view = run_guided_job_browser(
                graph=graph,
                thread_id=thread_id,
                max_iterations=args.max_iterations,
                max_sql_retries=args.max_sql_retries,
                page_size=args.page_size,
            )
            if next_view == "exit":
                console.print("[dim]Ending session.[/dim]")
                return

    console.print(
        "\n[bold green]AI Analyst Chat Mode[/bold green] "
        "[dim](type /search anytime for guided filters & pagination, or /exit to quit)[/dim]\n"
    )

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Ending session.[/dim]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Ending session.[/dim]")
            break
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/search":
            next_view = run_guided_job_browser(
                graph=graph,
                thread_id=thread_id,
                max_iterations=args.max_iterations,
                max_sql_retries=args.max_sql_retries,
                page_size=args.page_size,
            )
            if next_view == "exit":
                console.print("[dim]Ending session.[/dim]")
                break
            continue
        if cmd == "/new":
            thread_id = f"session-{uuid.uuid4().hex[:8]}"
            console.print(f"[cyan]New session started (memory cleared):[/cyan] {thread_id}\n")
            continue
        if cmd == "/mode":
            try:
                active_mode, _, new_filters = setup_data_source(mode=None)
                thread_id = f"session-{uuid.uuid4().hex[:8]}"
                console.print(
                    f"[green]Switched to '{active_mode}' mode[/green] (new session: {thread_id}).\n"
                )
                if new_filters is not None:
                    next_view = run_guided_job_browser(
                        graph=graph,
                        thread_id=thread_id,
                        max_iterations=args.max_iterations,
                        max_sql_retries=args.max_sql_retries,
                        page_size=args.page_size,
                        initial_filters=new_filters,
                    )
                    if next_view == "exit":
                        console.print("[dim]Ending session.[/dim]")
                        break
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Mode switch cancelled.[/dim]\n")
            continue

        try:
            run_turn(
                graph=graph,
                question=user_input,
                thread_id=thread_id,
                max_iterations=args.max_iterations,
                max_sql_retries=args.max_sql_retries,
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"\n[bold red]\\[ERROR][/bold red] Agent execution failed: {exc}\n")


if __name__ == "__main__":
    main()
