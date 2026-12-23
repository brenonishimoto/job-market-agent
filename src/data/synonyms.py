"""Bilingual (English / Portuguese) tech role synonym and typo-tolerant resolution."""

from __future__ import annotations

import difflib
import re
import unicodedata

# Each entry maps:
# - triggers: normalized phrases identifying the role family
# - api_terms: concise bilingual terms (EN + PT-BR) for live job-board scraping
# - sql_terms: broader substrings matched in local SQLite title/description filtering
ROLE_SYNONYM_GROUPS: tuple[dict[str, tuple[str, ...]], ...] = (
    {
        "triggers": (
            "ai engineer",
            "engenheiro de ia",
            "engenheira de ia",
            "engenheiro(a) de ia",
            "engenheiro ia",
            "engenheiro de inteligencia artificial",
            "artificial intelligence engineer",
            "genai engineer",
            "llm engineer",
            "applied ai engineer",
            "ai builder",
            "desenvolvedor ia",
            "desenvolvedor de ia",
            "desenvolvedor de inteligencia artificial",
            "analista de ia",
            "analista de inteligencia artificial",
        ),
        "api_terms": ("AI Engineer", "Engenheiro de IA"),
        "sql_terms": (
            "ai engineer",
            "engenheiro de ia",
            "engenheira de ia",
            "engenheiro(a) de ia",
            "engenheiro ia",
            "inteligência artificial",
            "inteligencia artificial",
            "ia generativa",
            "agentic ai",
            "genai",
            "llm engineer",
            "applied ai",
            "ai application",
            "ai builder",
            "ai automation",
            "sistemas e ia",
            "robótica e ia",
            "robotica e ia",
            "desenvolvedor ia",
            "desenvolvedor de ia",
            "analista de ia",
            "ia/automação",
            "ia/automacao",
        ),
    },
    {
        "triggers": (
            "machine learning engineer",
            "ml engineer",
            "engenheiro de machine learning",
            "engenheira de machine learning",
            "engenheiro(a) de machine learning",
            "engenheiro de ml",
        ),
        "api_terms": ("Machine Learning Engineer", "Engenheiro de Machine Learning"),
        "sql_terms": (
            "machine learning engineer",
            "ml engineer",
            "engenheiro de machine learning",
            "engenheira de machine learning",
            "engenheiro(a) de machine learning",
            "engenheiro de ml",
            "engenheiro ml",
        ),
    },
    {
        "triggers": ("data scientist", "cientista de dados"),
        "api_terms": ("Data Scientist", "Cientista de Dados"),
        "sql_terms": ("data scientist", "cientista de dados", "data science", "ciência de dados"),
    },
    {
        "triggers": (
            "data engineer",
            "engenheiro de dados",
            "engenheira de dados",
            "engenheiro(a) de dados",
        ),
        "api_terms": ("Data Engineer", "Engenheiro de Dados"),
        "sql_terms": (
            "data engineer",
            "engenheiro de dados",
            "engenheira de dados",
            "engenheiro(a) de dados",
        ),
    },
    {
        "triggers": ("data analyst", "analista de dados"),
        "api_terms": ("Data Analyst", "Analista de Dados"),
        "sql_terms": ("data analyst", "analista de dados"),
    },
    {
        "triggers": ("analytics engineer", "engenheiro de analytics"),
        "api_terms": ("Analytics Engineer", "Engenheiro de Analytics"),
        "sql_terms": ("analytics engineer", "engenheiro de analytics"),
    },
    {
        "triggers": ("mlops", "mlops engineer", "ai platform engineer", "engenheiro de mlops"),
        "api_terms": ("MLOps Engineer", "AI Platform Engineer"),
        "sql_terms": ("mlops", "ai platform", "ml platform"),
    },
    {
        "triggers": (
            "fullstack",
            "full stack",
            "fullstack developer",
            "full stack developer",
            "fullstack engineer",
            "desenvolvedor fullstack",
            "desenvolvedor full stack",
            "desenvolvedor(a) fullstack",
            "dev fullstack",
        ),
        "api_terms": ("Fullstack Developer", "Desenvolvedor Fullstack"),
        "sql_terms": (
            "fullstack",
            "full stack",
            "full-stack",
            "desenvolvedor fullstack",
            "desenvolvedor full stack",
            "desenvolvedor(a) fullstack",
        ),
    },
    {
        "triggers": (
            "frontend",
            "front-end",
            "front end",
            "frontend developer",
            "front-end developer",
            "desenvolvedor frontend",
            "desenvolvedor front-end",
            "desenvolvedor front end",
            "desenvolvedor(a) front-end",
        ),
        "api_terms": ("Frontend Developer", "Desenvolvedor Front-end"),
        "sql_terms": ("frontend", "front-end", "front end"),
    },
    {
        "triggers": (
            "backend",
            "back-end",
            "back end",
            "backend developer",
            "back-end developer",
            "desenvolvedor backend",
            "desenvolvedor back-end",
            "desenvolvedor back end",
            "desenvolvedor(a) back-end",
        ),
        "api_terms": ("Backend Developer", "Desenvolvedor Back-end"),
        "sql_terms": ("backend", "back-end", "back end"),
    },
    {
        "triggers": (
            "software engineer",
            "engenheiro de software",
            "engenheira de software",
            "engenheiro(a) de software",
            "desenvolvedor de software",
            "desenvolvedor(a) de software",
        ),
        "api_terms": ("Software Engineer", "Engenheiro de Software"),
        "sql_terms": (
            "software engineer",
            "engenheiro de software",
            "engenheira de software",
            "engenheiro(a) de software",
            "desenvolvedor de software",
            "desenvolvedor(a) de software",
        ),
    },
)

_ALL_TRIGGERS_TO_GROUP: dict[str, dict[str, tuple[str, ...]]] = {
    trigger: group
    for group in ROLE_SYNONYM_GROUPS
    for trigger in group["triggers"]
}


def normalize_text(text: str) -> str:
    """Lowercase, strip diacritics, and normalize gender-inclusive '(a)'/'(o)' markers."""
    cleaned = re.sub(r"\([ao]\)", "", text.strip().lower())
    nfkd = unicodedata.normalize("NFKD", cleaned)
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return " ".join(no_accents.split())


def _split_terms(raw_keyword: str) -> list[str]:
    """Split comma-separated user keywords into clean non-empty tokens."""
    return [part.strip() for part in raw_keyword.split(",") if part.strip()]


def _match_synonym_group(norm_token: str) -> dict[str, tuple[str, ...]] | None:
    """Match a normalized keyword to a role group using exact, substring, or typo-tolerant lookup."""
    if norm_token in _ALL_TRIGGERS_TO_GROUP:
        return _ALL_TRIGGERS_TO_GROUP[norm_token]

    for group in ROLE_SYNONYM_GROUPS:
        if any(trigger in norm_token for trigger in group["triggers"]):
            return group

    # Typo tolerance (e.g. 'ai enginner' -> 'ai engineer', 'engenherio de ia' -> 'engenheiro de ia')
    close = difflib.get_close_matches(norm_token, _ALL_TRIGGERS_TO_GROUP.keys(), n=1, cutoff=0.8)
    if close:
        return _ALL_TRIGGERS_TO_GROUP[close[0]]

    return None


def expand_role_terms_for_api(raw_terms: list[str]) -> list[str]:
    """Expand user role keywords into deduplicated bilingual EN + PT-BR job board queries.

    Example:
        ["AI Engineer"] -> ["AI Engineer", "Engenheiro de IA"]
        ["AI Enginner"] -> ["AI Engineer", "Engenheiro de IA"]
    """
    expanded: list[str] = []
    seen_norm: set[str] = set()

    def _add(term: str) -> None:
        norm = normalize_text(term)
        if norm and norm not in seen_norm:
            seen_norm.add(norm)
            expanded.append(term.strip())

    for raw in raw_terms:
        for token in _split_terms(raw):
            norm_token = normalize_text(token)
            matched_group = _match_synonym_group(norm_token)
            if matched_group:
                for api_term in matched_group["api_terms"]:
                    _add(api_term)
            else:
                _add(token)

    return expanded


def expand_keyword_for_sql(raw_keyword: str) -> list[str]:
    """Expand a user keyword (with bilingual synonyms and typo tolerance) into SQL LIKE terms."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        low = term.strip().lower()
        if low and low not in seen:
            seen.add(low)
            terms.append(low)

    for token in _split_terms(raw_keyword):
        _add(token)
        norm_token = normalize_text(token)
        if norm_token != token.lower():
            _add(norm_token)

        matched_group = _match_synonym_group(norm_token)
        if matched_group:
            for sql_term in matched_group["sql_terms"]:
                _add(sql_term)

    return terms
