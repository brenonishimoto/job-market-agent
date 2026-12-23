# `job-market-agent` — Tech Job Market Analyst Agent

[![CI](https://github.com/brenonishimoto/job-market-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/brenonishimoto/job-market-agent/actions/workflows/ci.yml)

> **Languages:** **English** | [Português (Brasil)](README.pt-BR.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1f2937.svg)](https://github.com/langchain-ai/langgraph)
[![Gemini 3.8 Flash](https://img.shields.io/badge/LLM-Gemini%203.8%20Flash-4285F4.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen.svg)](tests/)
[![Linter](https://img.shields.io/badge/linter-ruff-D7FF64.svg)](https://docs.astral.sh/ruff/)

A production-grade AI agent built with **LangGraph**, **Gemini 3.8 Flash**, **self-correcting read-only SQL (SQLite)**, **free web search (`ddgs`)**, and **conversational memory (`MemorySaver`)**.

It takes broad, open-ended career or market research goals — such as *"Which tech stacks appear most frequently for AI Engineer roles in Brazil, which of those companies recently launched products or raised funding, and save a preparation dossier?"* — queries a local SQLite job database quantitatively, cross-references the top companies against live web news, and writes a clean Markdown dossier into `reports/`.

---

## Table of Contents

1. [Why This Project Exists](#why-this-project-exists)
2. [How the Agent Works (LangGraph Architecture)](#how-the-agent-works-langgraph-architecture)
3. [Project Structure](#project-structure)
4. [Security & Reliability Design Decisions](#security--reliability-design-decisions)
5. [Database Schema](#database-schema)
6. [Step-by-Step Quickstart](#step-by-step-quickstart)
7. [Real Execution Walkthrough & Example Dossier](#real-execution-walkthrough--example-dossier)
8. [Testing, Linting & GitHub Actions CI](#testing-linting--github-actions-ci)
9. [Environment Variables Reference](#environment-variables-reference)
10. [Troubleshooting](#troubleshooting)

---

## Why This Project Exists

Many LLM demos wrap an API call in a naive `while True` loop with unsafe tools. **`job-market-agent`** demonstrates how to engineer a **reliable, auditable, and bounded agent** suitable for real-world production systems:

- **Explicit state machine (`LangGraph`)** instead of hidden agent loops — every transition (`planner -> agent -> tools -> finalize`) is deterministic and logged.
- **Self-correcting SQL loop** — if the LLM writes invalid SQL or guesses a wrong column name, SQLite's exact diagnostic error is fed back to the agent so it inspects the schema and fixes the query automatically.
- **Defense-in-depth tool security** — strict read-only SQL enforcement plus path traversal blocking on file writes.
- **Hard loop guardrails** — bounded iterations (`MAX_ITERATIONS`) and consecutive SQL retries (`MAX_SQL_RETRIES`) prevent runaway token spend.
- **Zero paid third-party data APIs** — works offline with a curated 40-job sample dataset (`--source sample`), supports live job collection via `python-jobspy` (`--source live`), and searches the web via `ddgs`. Only `GOOGLE_API_KEY` is required.

---

## How the Agent Works (LangGraph Architecture)

The workflow is compiled as a `StateGraph(AgentState)` backed by `MemorySaver`:

```mermaid
flowchart TD
    START([Start / User Question]) --> planner["Node: planner\nCreates a short 3-5 step plan\nResets iterations & sql_retries"]
    planner --> agent["Node: agent\nCalls Gemini 3.8 Flash + Bound Tools\nIncrements iterations"]
    agent --> routeAgent{"Conditional Routing"}

    routeAgent -->|"No tool_calls"| END([End / Final Answer])
    routeAgent -->|"iterations >= max_iterations\nor sql_retries >= max_sql_retries"| finalize["Node: finalize\nCloses pending tool_calls\nConsolidates answer without tools"]
    routeAgent -->|"Has tool_calls\nwithin safety limits"| tools["Node: tools\nRuns SQL / Web / File tools\nUpdates or resets sql_retries"]

    tools --> routeTools{"sql_retries >= max_sql_retries?"}
    routeTools -->|"No"| agent
    routeTools -->|"Yes"| finalize
    finalize --> END

    memory[("MemorySaver Checkpointer\nSession memory by thread_id")] -.-> planner
    memory -.-> agent
```

### Node-by-Node Breakdown

| Node | Responsibility | State Updates |
|---|---|---|
| **`planner`** | Reads the latest user request (plus recent conversational turns) and generates a concise 3–5 step execution plan without calling tools. | Sets `plan`, resets `iterations = 0` and `sql_retries = 0` for the new turn. |
| **`agent`** | Invokes `gemini-3.8-flash` with the current plan, execution counters, conversation history, and all 4 bound tools. | Appends `AIMessage`, increments `iterations`. |
| **`tools`** | Executes each requested tool (`get_db_schema`, `run_sql_query`, `web_search`, `save_markdown_report`). Tracks consecutive SQL errors and resets `sql_retries = 0` on recovery. | Appends `ToolMessage`(s), updates `sql_retries`. |
| **`finalize`** | Safety fallback invoked only when `max_iterations` or `max_sql_retries` is hit. Synthesizes closing `ToolMessage`s for any unanswered `tool_calls` and asks the plain LLM (no tools) to summarize gathered evidence cleanly. | Appends closing `ToolMessage`(s) + final `AIMessage`. |

---

## Project Structure

```text
job-market-agent/
├── .github/
│   └── workflows/
│       └── ci.yml                          # GitHub Actions CI (Ruff + Ingest + Pytest on Python 3.11 & 3.12)
├── data/
│   ├── sample_jobs.csv                     # Versioned 40-job realistic AI/Data dataset in Brazil
│   └── jobs.db                             # Generated SQLite DB (git-ignored)
├── reports/
│   └── example_ai_engineer_brazil.md       # Versioned example dossier generated from the sample DB
├── src/
│   ├── config.py                           # Centralized .env configuration & Python logging setup
│   ├── cli.py                              # Interactive terminal CLI with live step streaming & memory
│   ├── data/
│   │   ├── ingest.py                       # CLI ingestion (--source sample | --source live via JobSpy)
│   │   ├── search.py                       # Parameterized read-only job filtering & pagination service
│   │   └── synonyms.py                     # Bilingual EN/PT-BR role synonym expansion (AI Engineer <-> Engenheiro de IA)
│   ├── tools/
│   │   ├── sql_tool.py                     # get_db_schema & run_sql_query (strict read-only + self-correction)
│   │   ├── web_tool.py                     # Free web_search via ddgs with timeout & error handling
│   │   └── file_tool.py                    # save_markdown_report with filename sanitization & traversal block
│   └── agent/
│       ├── state.py                        # AgentState TypedDict definition
│       └── graph.py                        # StateGraph builder, conditional routing, MemorySaver
├── tests/
│   ├── test_sql_tool.py                    # Destructive SQL blocking, row caps, and SQLite error feedback tests
│   ├── test_file_tool.py                   # Filename sanitization & path traversal protection tests
│   ├── test_web_tool.py                    # Mocked DDGS formatting & timeout handling tests
│   └── test_graph.py                       # Mocked LLM tests for SQL self-correction, guardrails, and memory
├── .env.example                            # Safe environment template (no secrets)
├── .gitignore
├── README.md                               # Main documentation (English)
├── README.pt-BR.md                         # Complete documentation (Portuguese)
└── requirements.txt
```

---

## Security & Reliability Design Decisions

### 1. Two-Layer Read-Only SQL Enforcement (`src/tools/sql_tool.py`)
- **Layer 1 — Static Validation (`validate_readonly_sql`):** Strips SQL comments (`--`, `/* */`) and string literals before token inspection; rejects empty or stacked (`;`) multi-statement queries; enforces a strict `SELECT`/`WITH` allowlist; blocks destructive or privileged keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `DETACH`, `CREATE`, `REPLACE`, `PRAGMA`, `VACUUM`, `TRIGGER`, etc.).
- **Layer 2 — SQLite Engine Lock:** Opens the database via read-only URI (`file:<path>?mode=ro`, `uri=True`) and executes `PRAGMA query_only = ON;`.
- **Context Protection:** Caps rows returned per query using `cursor.fetchmany(SQL_MAX_ROWS + 1)` with an explicit `truncated` flag.
- **Self-Correction Feedback:** Returns SQLite's exact error message (`SQL_EXECUTION_ERROR: ...`) so the agent can inspect the schema and fix the query on the next step.

### 2. Path Traversal Defense (`src/tools/file_tool.py`)
- `sanitize_report_filename` rejects `..`, directory separators (`/` and `\`), drive prefixes (`:`), null bytes (`\x00`), and Windows reserved device names (`CON`, `NUL`, etc.).
- Normalizes Unicode accents and punctuation into a clean lowercase slug with a forced `.md` extension.
- Performs a post-resolution containment assertion (`target_path.resolve().is_relative_to(reports_dir.resolve())`) before writing to disk.

### 3. Infinite-Loop Guardrails & Gemini 3.8 Flash Compatibility (`src/agent/graph.py`)
- `MAX_ITERATIONS` (default `8`) caps total agent reasoning cycles per turn.
- `MAX_SQL_RETRIES` (default `3`) caps consecutive SQL errors and automatically resets to `0` once a self-corrected query succeeds.
- When `finalize` interrupts a turn, any pending `tool_calls` on the last `AIMessage` are explicitly closed with matching `ToolMessage`s (`EXECUTION_STOPPED`). This prevents malformed tool-call turns under strict function-calling APIs like **Gemini 3.8 Flash** and keeps `MemorySaver` healthy for follow-up questions.

### 4. Structured Observability (`logging`)
- Standard Python `logging` records every node transition, tool invocation, blocked query, SQL error, and successful SQL self-correction at configurable verbosity (`LOG_LEVEL`).

---

## Database Schema

The `jobs` table in `data/jobs.db` is created and indexed automatically by `src/data/ingest.py`:

| Column | Type | Description |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY` | Auto-incremented identifier |
| `title` | `TEXT NOT NULL` | Job title (e.g. `Senior AI Engineer`) |
| `company` | `TEXT NOT NULL` | Employer name (e.g. `Nubank`, `iFood`, `CloudWalk`) |
| `location` | `TEXT` | City/State or `Remote - Brazil` |
| `is_remote` | `INTEGER` | `1` for remote, `0` otherwise |
| `work_model` | `TEXT` | `Remote`, `Hybrid`, or `On-site` |
| `seniority` | `TEXT` | `Junior`, `Mid-level`, `Senior`, or `Staff/Lead` |
| `salary_min_brl` | `REAL` | Estimated monthly minimum salary in BRL (nullable) |
| `salary_max_brl` | `REAL` | Estimated monthly maximum salary in BRL (nullable) |
| `skills` | `TEXT` | Comma-separated stack keywords (auto-extracted in `--source live`) |
| `description` | `TEXT` | Summary of role responsibilities and requirements |
| `source` | `TEXT NOT NULL` | Origin (`sample`, `indeed`, `linkedin`) |
| `posted_date` | `TEXT` | ISO date `YYYY-MM-DD` |
| `job_url` | `TEXT` | Job posting URL |

---

## Step-by-Step Quickstart

### 1. Clone the repository & create a virtual environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/brenonishimoto/job-market-agent.git
cd job-market-agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/brenonishimoto/job-market-agent.git
cd job-market-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your API key from [Google AI Studio](https://aistudio.google.com/apikey):

```bash
cp .env.example .env
```

Edit `.env`:
```dotenv
GOOGLE_API_KEY=your_actual_google_api_key
GEMINI_MODEL=gemini-3.8-flash
```

### 3. Populate the local SQLite database (`data/jobs.db`)

#### Option A — Sample dataset (instant, deterministic, no scraping required)
```bash
python -m src.data.ingest --source sample
```
Loads 40 curated Brazilian AI/ML/Data postings from `data/sample_jobs.csv`.

#### Option B — Live job collection in Brazil (`python-jobspy`)
Uses **Indeed Brazil** as the primary source (no paid job-board API keys needed):
```bash
python -m src.data.ingest --source live --search-terms "AI Engineer,Machine Learning Engineer" --results-indeed 25
```

Optionally include **conservative LinkedIn batches** (internally capped at 15 results per term with polite delays to avoid HTTP 429 rate limits):
```bash
python -m src.data.ingest --source live --search-terms "AI Engineer" --results-indeed 25 --include-linkedin --results-linkedin 10
```

### 4. Run the Interactive Rich CLI (Guided Search + AI Analyst Chat)

```bash
python -m src.cli
```

At startup, the CLI provides a clean, distraction-free Rich terminal UI (detailed Python logs are saved to `logs/agent.log`; pass `--verbose` to also mirror logs to the console):

1. **Select Data Mode:**
   - **`[1] Sample mode`** — instantly loads the 40 curated local sample jobs into `data/jobs.db`.
   - **`[2] Live mode`** — **requirements-first flow**: define your role, seniority (`Junior` strictly excludes `Intern`), work model, skills, and location first; the CLI automatically expands bilingual EN/PT-BR role synonyms (e.g. `AI Engineer` <-> `Engenheiro de IA`), fetches all matching live jobs via JobSpy (`fetch_all=True`), and opens your filtered paginated table immediately.
2. **Choose Workflow:**
   - **`[1] Guided Job Search`** — set your requirements first (keyword, seniority with **`Junior` strictly separated from `Intern`** and jobs without explicit seniority separated as **`Unspecified`**, work model, skills, location, minimum salary) and browse matching jobs in a clean Rich table with instant keyboard pagination (`n` next page, `p` previous page, `t` switch to the dedicated **Unspecified Seniority** tab, `<ID>` job details, `a` hand off to AI Analyst, `f` new filters, `c` switch to AI Chat).
   - **`[2] AI Analyst Chat`** — open-ended multi-turn conversation with the LangGraph agent (`SQL + Web Search + Markdown Dossier`) and rendered Markdown output.

You can also bypass the startup menu with `--mode sample` or `--mode live`.

Interactive commands in Chat mode:
- `/search` — open the guided requirements filter & paginated job browser
- `/mode` — switch between Sample and Live datasets mid-session
- `/new` — start a new session (`thread_id`) with fresh memory
- `/help` — display sample prompts
- `/exit` — quit the CLI

Single-question (non-interactive) mode:
```bash
python -m src.cli --mode sample -q "Which tech stacks appear most often in AI Engineer roles in Brazil and what is the average salary range?"
```

---

## Real Execution Walkthrough & Example Dossier

```text
========================================================================
Session: session-9a4f2c10 | Question: Which tech stacks appear most frequently for AI Engineer roles in Brazil, which of those companies recently launched products or raised funding, and save a preparation dossier?
========================================================================

[PLAN]
1. Inspect the SQLite database schema using get_db_schema.
2. Query AI/GenAI/LLM Engineer postings to compute top stacks, hiring companies, and salary ranges.
3. Run targeted web searches for recent launches and funding across the leading companies.
4. Save a structured Markdown preparation dossier in reports/ and summarize the findings.

[AGENT | Iteration 1/8] Calling tools:
  -> get_db_schema({})
  <- [get_db_schema] Schema loaded: jobs (40 rows)

[AGENT | Iteration 2/8] Calling tools:
  -> run_sql_query({"query": "SELECT title, company, work_model, salary_min_brl, salary_max_brl, skills FROM jobs WHERE lower(title) LIKE '%ai engineer%' OR lower(title) LIKE '%genai%' OR lower(title) LIKE '%llm%'"})
  <- [run_sql_query] OK | 22 row(s) returned

[AGENT | Iteration 3/8] Calling tools:
  -> web_search({"query": "iFood CloudWalk Wellhub Nubank AI product launch funding Brazil 2026", "max_results": 5})
  <- [web_search] OK | 5 result(s) for 'iFood CloudWalk Wellhub Nubank AI product launch funding Brazil 2026'

[AGENT | Iteration 4/8] Calling tools:
  -> save_markdown_report({"filename": "ai_engineer_brazil_dossier.md", "content": "# Preparation Dossier..."})
  <- [save_markdown_report] Report saved successfully to: .../reports/ai_engineer_brazil_dossier.md
```

Read a full versioned example dossier generated from the sample dataset here:
- [reports/example_ai_engineer_brazil.md](reports/example_ai_engineer_brazil.md)

---

## Testing, Linting & GitHub Actions CI

### Run locally
```bash
ruff check src tests
pytest -v
```

### Automated CI Pipeline (`.github/workflows/ci.yml`)
Every push and pull request targeting `main` automatically runs on **Python 3.11 and 3.12** (`ubuntu-latest`):
1. **Ruff lint check** (`ruff check src tests`) — enforces code style, import hygiene, and static bug checks.
2. **Sample ingestion verification** (`python -m src.data.ingest --source sample`) — ensures the CSV-to-SQLite pipeline runs cleanly.
3. **Full test suite** (`pytest -v`) — validates destructive SQL blocking, path traversal defense, mocked web search error handling, SQL self-correction loop, `max_iterations` / `max_sql_retries` guardrails, and `MemorySaver` multi-turn persistence (48 tests, zero external API calls needed).

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key from Google AI Studio |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model ID used for planning, tool calling, and synthesis |
| `GEMINI_THINKING_LEVEL` | `low` | Reasoning depth for Gemini 3+ (`low`, `medium`, `high`) |
| `LLM_TIMEOUT` | `60` | HTTP timeout in seconds per Gemini API request |
| `LLM_MAX_RETRIES` | `2` | Maximum automatic retry attempts per Gemini API request |
| `JOBS_DB_PATH` | `data/jobs.db` | Local SQLite database path |
| `REPORTS_DIR` | `reports` | Directory where Markdown dossiers are saved |
| `MAX_ITERATIONS` | `8` | Maximum agent reasoning iterations per user turn |
| `MAX_SQL_RETRIES` | `3` | Maximum consecutive SQL errors before safe termination |
| `SQL_MAX_ROWS` | `50` | Maximum rows returned per SQL query |
| `WEB_SEARCH_TIMEOUT` | `15` | Timeout in seconds for `ddgs` web searches |
| `LOG_LEVEL` | `INFO` | Python logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Troubleshooting

- **`GOOGLE_API_KEY environment variable is not set`**: Ensure you copied `.env.example` to `.env` in the repository root and set a valid key.
- **`SQLite database not found at data/jobs.db`**: Run `python -m src.data.ingest --source sample` before starting the CLI.
- **LinkedIn HTTP 429 rate limits in `--source live`**: Run live ingestion with Indeed only (omit `--include-linkedin`) or reduce `--results-linkedin` to `5`.
- **Web search returns timeout or empty results**: Check your network/firewall; the agent handles `web_search` errors gracefully without crashing and continues with database findings.
