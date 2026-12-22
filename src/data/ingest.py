"""Script CLI para popular data/jobs.db a partir de CSV de amostra ou coleta ao vivo."""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import time
from datetime import date
from pathlib import Path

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
    """Extrai stacks técnicas conhecidas de títulos e descrições de vagas."""
    if not text:
        return ""
    found = [
        label
        for label, pattern in KNOWN_SKILLS
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]
    return ", ".join(found)


def infer_seniority(title: str, description: str = "") -> str:
    """Infere o nível de senioridade a partir do título e descrição."""
    combined = f"{title} {description}".lower()
    if any(k in title.lower() for k in ("staff", "principal", "lead", "head", "especialista")):
        return "Staff/Lead"
    if any(k in title.lower() for k in ("senior", "sênior", "sr.", "sr ")):
        return "Sênior"
    if any(k in title.lower() for k in ("junior", "júnior", "jr.", "jr ", "estágio", "intern")):
        return "Júnior"
    if any(k in combined for k in ("pleno", "mid-level", "mid level")):
        return "Pleno"
    return "Pleno"


def infer_work_model(is_remote: bool, location: str = "", description: str = "") -> str:
    """Infere o modelo de trabalho (Remoto, Híbrido ou Presencial)."""
    text = f"{location} {description}".lower()
    if is_remote or "remoto" in text or "remote" in text or "home office" in text:
        return "Remoto"
    if "híbrido" in text or "hibrido" in text or "hybrid" in text:
        return "Híbrido"
    return "Presencial"


def _normalize_monthly_brl(amount: object, currency: object, interval: object) -> float | None:
    """Normaliza salários em BRL para base mensal quando possível."""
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
    """Inicializa o banco SQLite e garante o schema da tabela jobs."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    if reset:
        conn.execute("DROP TABLE IF EXISTS jobs")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def insert_jobs_dataframe(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insere ou atualiza vagas normalizadas na tabela jobs."""
    if df.empty:
        return 0

    rows_to_insert: list[tuple] = []
    for _, row in df.iterrows():
        title = str(row.get("title") or "").strip()
        company = str(row.get("company") or "").strip()
        if not title or not company:
            continue

        location = str(row.get("location") or "Brasil").strip()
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
    """Popula data/jobs.db a partir do CSV de amostra versionado."""
    target_db = db_path or get_db_path()
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo de amostra não encontrado: {csv_path}")

    logger.info("Carregando vagas de amostra de %s", csv_path)
    df = pd.read_csv(csv_path)

    with init_db(target_db, reset=reset) as conn:
        inserted = insert_jobs_dataframe(conn, df)
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    logger.info("Ingestão de amostra concluída: %d inseridas (%d total em %s)", inserted, total, target_db)
    return inserted


def _normalize_jobspy_df(raw_df: pd.DataFrame, default_source: str) -> pd.DataFrame:
    """Converte o DataFrame bruto do python-jobspy para o schema da tabela jobs."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    records: list[dict] = []
    for _, row in raw_df.iterrows():
        title = str(row.get("title") or "").strip()
        company = str(row.get("company") or "").strip()
        if not title or not company or title.lower() == "nan" or company.lower() == "nan":
            continue

        location = str(row.get("location") or "Brasil").strip()
        if location.lower() == "nan":
            location = "Brasil"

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

        records.append(
            {
                "title": title,
                "company": company,
                "location": location,
                "is_remote": int(is_remote),
                "work_model": infer_work_model(is_remote, location, description_summary),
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


def ingest_from_live(
    search_terms: list[str],
    location: str = "Brazil",
    results_indeed: int = 25,
    include_linkedin: bool = False,
    results_linkedin: int = 10,
    hours_old: int = 336,
    db_path: Path | None = None,
    reset: bool = False,
) -> int:
    """Coleta vagas reais no Brasil via python-jobspy (Indeed principal + LinkedIn conservador)."""
    try:
        from jobspy import scrape_jobs
    except ImportError as exc:
        raise RuntimeError(
            "Dependência 'python-jobspy' não instalada. Instale com: pip install python-jobspy"
        ) from exc

    target_db = db_path or get_db_path()
    collected_frames: list[pd.DataFrame] = []

    for term in search_terms:
        clean_term = term.strip()
        if not clean_term:
            continue

        # 1. Fonte principal: Indeed Brasil
        logger.info("Coletando vagas no Indeed para '%s' (%s)...", clean_term, location)
        try:
            indeed_df = scrape_jobs(
                site_name=["indeed"],
                search_term=clean_term,
                location=location,
                results_wanted=results_indeed,
                hours_old=hours_old,
                country_indeed="Brazil",
            )
            normalized = _normalize_jobspy_df(indeed_df, default_source="indeed")
            logger.info("Indeed retornou %d vagas válidas para '%s'", len(normalized), clean_term)
            if not normalized.empty:
                collected_frames.append(normalized)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falha ao coletar no Indeed para '%s': %s", clean_term, exc)

        # 2. Fonte complementar conservadora: LinkedIn (lotes pequenos + pausa anti rate-limit)
        if include_linkedin:
            safe_batch = min(results_linkedin, 15)
            logger.info(
                "Coletando lote conservador no LinkedIn (%d vagas) para '%s'...",
                safe_batch,
                clean_term,
            )
            try:
                linkedin_df = scrape_jobs(
                    site_name=["linkedin"],
                    search_term=clean_term,
                    location=location,
                    results_wanted=safe_batch,
                    hours_old=hours_old,
                    linkedin_fetch_description=True,
                )
                normalized = _normalize_jobspy_df(linkedin_df, default_source="linkedin")
                logger.info(
                    "LinkedIn retornou %d vagas válidas para '%s'", len(normalized), clean_term
                )
                if not normalized.empty:
                    collected_frames.append(normalized)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha ao coletar no LinkedIn para '%s': %s", clean_term, exc)

            # Pausa educada para reduzir risco de rate limit (HTTP 429)
            time.sleep(3)

    if not collected_frames:
        logger.warning("Nenhuma vaga coletada no modo live.")
        return 0

    merged_df = pd.concat(collected_frames, ignore_index=True)
    with init_db(target_db, reset=reset) as conn:
        inserted = insert_jobs_dataframe(conn, merged_df)
        total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    logger.info("Ingestão live concluída: %d processadas (%d total em %s)", inserted, total, target_db)
    return inserted


def build_parser() -> argparse.ArgumentParser:
    """Cria o parser de argumentos CLI do script de ingestão."""
    parser = argparse.ArgumentParser(
        description="Popula o banco SQLite local (data/jobs.db) com vagas de tecnologia no Brasil."
    )
    parser.add_argument(
        "--source",
        choices=["sample", "live"],
        default="sample",
        help="Fonte de dados: 'sample' (CSV local) ou 'live' (coleta via python-jobspy).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_SAMPLE_CSV,
        help="Caminho do CSV de amostra (usado com --source sample).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Caminho do banco SQLite de destino (padrão: JOBS_DB_PATH ou data/jobs.db).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Recria a tabela jobs do zero antes de inserir (no modo sample é ativo por padrão).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Mantém registros existentes ao rodar --source sample (faz upsert por vaga).",
    )
    parser.add_argument(
        "--search-terms",
        type=str,
        default="AI Engineer,Machine Learning Engineer,Data Scientist",
        help="Termos de busca separados por vírgula para --source live.",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="Brazil",
        help="Localização da busca para --source live.",
    )
    parser.add_argument(
        "--results-indeed",
        type=int,
        default=25,
        help="Quantidade de vagas por termo no Indeed (fonte principal).",
    )
    parser.add_argument(
        "--include-linkedin",
        action="store_true",
        help="Inclui coleta conservadora no LinkedIn (lotes pequenos com pausa).",
    )
    parser.add_argument(
        "--results-linkedin",
        type=int,
        default=10,
        help="Quantidade máxima por termo no LinkedIn (limitado internamente a 15).",
    )
    parser.add_argument(
        "--hours-old",
        type=int,
        default=336,
        help="Janela máxima de publicação das vagas em horas (padrão: 336 = 14 dias).",
    )
    return parser


def main() -> None:
    """Ponto de entrada da CLI de ingestão."""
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
            hours_old=args.hours_old,
            db_path=args.db_path,
            reset=args.reset,
        )

    print(f"Ingestão ({args.source}) finalizada com {count} registro(s) processado(s).")


if __name__ == "__main__":
    main()
