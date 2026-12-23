# `job-market-agent` — Agente Analista do Mercado de Vagas de Tecnologia

[![CI](https://github.com/brenonishimoto/job-market-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/brenonishimoto/job-market-agent/actions/workflows/ci.yml)

> **Idiomas:** [English](README.md) | **Português (Brasil)**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1f2937.svg)](https://github.com/langchain-ai/langgraph)
[![Gemini 3.8 Flash](https://img.shields.io/badge/LLM-Gemini%203.8%20Flash-4285F4.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen.svg)](tests/)
[![Linter](https://img.shields.io/badge/linter-ruff-D7FF64.svg)](https://docs.astral.sh/ruff/)

Agente de IA de nível de produção construído com **LangGraph**, **Gemini 3.8 Flash**, **SQL auto-corrigível em modo somente leitura (SQLite)**, **busca web gratuita (`ddgs`)** e **memória conversacional (`MemorySaver`)**.

Ele recebe perguntas analíticas amplas sobre o mercado de tecnologia — como *"Quais stacks mais aparecem para vagas de AI Engineer no Brasil, quais dessas empresas lançaram produtos ou receberam investimento recentemente e salve um dossiê de preparação?"* — consulta quantitativamente uma base local em SQLite, cruza os achados com notícias atuais da web e salva um dossiê estruturado em Markdown na pasta `reports/`.

---

## Sumário

1. [Por que este projeto existe](#por-que-este-projeto-existe)
2. [Como o Agente Funciona (Arquitetura LangGraph)](#como-o-agente-funciona-arquitetura-langgraph)
3. [Estrutura do Projeto](#estrutura-do-projeto)
4. [Decisões de Segurança e Confiabilidade](#decisões-de-segurança-e-confiabilidade)
5. [Schema do Banco de Dados](#schema-do-banco-de-dados)
6. [Passo a Passo para Rodar](#passo-a-passo-para-rodar)
7. [Exemplo Real de Execução e Dossiê](#exemplo-real-de-execução-e-dossiê)
8. [Testes, Lint e Pipeline CI (GitHub Actions)](#testes-lint-e-pipeline-ci-github-actions)
9. [Referência de Variáveis de Ambiente](#referência-de-variáveis-de-ambiente)
10. [Solução de Problemas (Troubleshooting)](#solução-de-problemas-troubleshooting)

---

## Por que este projeto existe

Muitas demos de LLMs colocam chamadas de API em um loop `while True` sem controle nem proteção nas ferramentas. O **`job-market-agent`** demonstra como construir um **agente confiável, auditável e seguro** para cenários reais de produção:

- **Máquina de estados explícita (`LangGraph`)** — cada transição (`planner -> agent -> tools -> finalize`) é previsível, testável e registrada em log.
- **Ciclo de auto-correção SQL** — se o LLM escrever uma consulta com erro de sintaxe ou coluna inexistente, o erro exato do SQLite volta ao agente para que ele consulte o schema e corrija a query automaticamente.
- **Segurança em camadas nas ferramentas** — validação estrita *read-only* para SQL e proteção contra *path traversal* ao gravar arquivos.
- **Guardrails contra loop infinito** — limites explícitos de iterações (`MAX_ITERATIONS`) e tentativas consecutivas de SQL (`MAX_SQL_RETRIES`) evitam loops descontrolados e desperdício de tokens.
- **Zero APIs pagas de dados de terceiros** — funciona offline com um dataset realista de 40 vagas (`--source sample`), permite coleta ao vivo via `python-jobspy` (`--source live`) e busca web via `ddgs`. Apenas a `GOOGLE_API_KEY` é necessária.

---

## Como o Agente Funciona (Arquitetura LangGraph)

O fluxo é compilado como um `StateGraph(AgentState)` persistido em memória com `MemorySaver`:

```mermaid
flowchart TD
    START([Início / Pergunta do Usuário]) --> planner["Nó: planner\nCria plano curto de 3-5 etapas\nReinicia iterations e sql_retries"]
    planner --> agent["Nó: agent\nChama Gemini 3.8 Flash + Ferramentas\nIncrementa iterations"]
    agent --> routeAgent{"Roteamento Condicional"}

    routeAgent -->|"Sem tool_calls"| END([Fim / Resposta Final])
    routeAgent -->|"iterations >= max_iterations\nou sql_retries >= max_sql_retries"| finalize["Nó: finalize\nFecha tool_calls pendentes\nConsolida resposta sem ferramentas"]
    routeAgent -->|"Possui tool_calls\ndentro dos limites"| tools["Nó: tools\nExecuta SQL / Web / File\nAtualiza ou zera sql_retries"]

    tools --> routeTools{"sql_retries >= max_sql_retries?"}
    routeTools -->|"Não"| agent
    routeTools -->|"Sim"| finalize
    finalize --> END

    memory[("MemorySaver Checkpointer\nMemória por thread_id")] -.-> planner
    memory -.-> agent
```

### Explicação Didática de Cada Nó

| Nó | Responsabilidade | Atualizações de Estado |
|---|---|---|
| **`planner`** | Lê a pergunta mais recente (com o contexto recente da conversa) e cria um plano numerado de 3 a 5 etapas sem chamar ferramentas. | Define `plan`, reinicia `iterations = 0` e `sql_retries = 0` para o novo turno. |
| **`agent`** | Invoca o `gemini-3.8-flash` com o plano atual, contadores de segurança, histórico de mensagens e as 4 ferramentas vinculadas. | Adiciona `AIMessage` e incrementa `iterations`. |
| **`tools`** | Executa as ferramentas solicitadas (`get_db_schema`, `run_sql_query`, `web_search`, `save_markdown_report`). Conta erros consecutivos de SQL e zera `sql_retries = 0` após uma auto-correção bem-sucedida. | Adiciona `ToolMessage`(s) e atualiza `sql_retries`. |
| **`finalize`** | Nó de contingência acionado apenas quando `max_iterations` ou `max_sql_retries` é atingido. Fecha eventuais `tool_calls` pendentes com `ToolMessage` e pede ao LLM (sem ferramentas) para consolidar a melhor resposta com os dados já coletados. | Adiciona `ToolMessage`(s) de encerramento + `AIMessage` final. |

---

## Estrutura do Projeto

```text
job-market-agent/
├── .github/
│   └── workflows/
│       └── ci.yml                          # Pipeline CI GitHub Actions (Ruff + Ingest + Pytest em Python 3.11 e 3.12)
├── data/
│   ├── sample_jobs.csv                     # Dataset versionado com 40 vagas realistas de IA/Dados no Brasil
│   └── jobs.db                             # Banco SQLite gerado localmente (ignorado no Git)
├── reports/
│   └── example_ai_engineer_brazil.md       # Exemplo versionado de dossiê gerado a partir da amostra
├── src/
│   ├── config.py                           # Configurações via .env e setup padrão de logging
│   ├── cli.py                              # CLI interativa com streaming passo a passo e memória por sessão
│   ├── data/
│   │   ├── ingest.py                       # Script CLI de ingestão (--source sample | --source live via JobSpy)
│   │   ├── search.py                       # Serviço parametrizado read-only de filtros e paginação de vagas
│   │   └── synonyms.py                     # Expansão bilíngue EN/PT-BR de cargos (AI Engineer <-> Engenheiro de IA)
│   ├── tools/
│   │   ├── sql_tool.py                     # get_db_schema e run_sql_query (read-only estrito + auto-correção)
│   │   ├── web_tool.py                     # web_search gratuita via ddgs com timeout e tratamento de erros
│   │   └── file_tool.py                    # save_markdown_report com sanitização e bloqueio de path traversal
│   └── agent/
│       ├── state.py                        # Definição do AgentState (TypedDict)
│       └── graph.py                        # Construção do StateGraph, roteamento condicional e MemorySaver
├── tests/
│   ├── test_sql_tool.py                    # Testes de bloqueio SQL destrutivo, limite de linhas e erro SQLite
│   ├── test_file_tool.py                   # Testes de sanitização de arquivo e bloqueio de path traversal
│   ├── test_web_tool.py                    # Testes de formatação e timeout da busca web (mockado)
│   └── test_graph.py                       # Testes do grafo com LLM mockado (auto-correção, limites e memória)
├── .env.example                            # Modelo seguro de variáveis de ambiente (sem chaves)
├── .gitignore
├── README.md                               # Documentação principal (Inglês)
├── README.pt-BR.md                         # Documentação completa (Português)
└── requirements.txt
```

---

## Decisões de Segurança e Confiabilidade

### 1. SQL Estritamente Read-Only em Duas Camadas (`src/tools/sql_tool.py`)
- **Camada 1 — Validação estática (`validate_readonly_sql`):** remove comentários SQL (`--`, `/* */`) e literais de string antes de inspecionar tokens; bloqueia queries vazias ou múltiplas instruções (`;`); permite apenas instruções iniciando com `SELECT` ou `WITH`; bloqueia explicitamente `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `DETACH`, `CREATE`, `REPLACE`, `PRAGMA`, `VACUUM`, `TRIGGER`, entre outros.
- **Camada 2 — Trava no motor SQLite:** abre a conexão em URI somente leitura (`file:<caminho>?mode=ro`, `uri=True`) e aplica `PRAGMA query_only = ON;`.
- **Proteção de contexto:** limita a quantidade de linhas por query usando `cursor.fetchmany(SQL_MAX_ROWS + 1)` e sinaliza `truncated: true`.
- **Feedback para auto-correção:** erros do SQLite devolvem a mensagem exata (`SQL_EXECUTION_ERROR: ...`) para o agente ajustar a query na iteração seguinte.

### 2. Proteção contra Path Traversal (`src/tools/file_tool.py`)
- `sanitize_report_filename` rejeita `..`, separadores de diretório (`/` e `\`), prefixos de drive (`:`), bytes nulos (`\x00`) e nomes reservados do Windows (`CON`, `NUL`, etc.).
- Normaliza acentos e pontuação para um slug seguro em minúsculas com extensão `.md` obrigatória.
- Verifica contenção após resolver o caminho (`target_path.resolve().is_relative_to(reports_dir.resolve())`) antes de gravar em disco.

### 3. Guardrails Contra Loop Infinito e Compatibilidade com Gemini 3.8 Flash (`src/agent/graph.py`)
- `MAX_ITERATIONS` (padrão `8`) limita o número de ciclos de raciocínio do agente por pergunta.
- `MAX_SQL_RETRIES` (padrão `3`) interrompe falhas consecutivas de SQL e é zerado automaticamente após uma query bem-sucedida.
- Quando `finalize` interrompe a execução, qualquer `tool_call` pendente na última `AIMessage` recebe um `ToolMessage` correspondente (`EXECUTION_STOPPED`), garantindo compatibilidade estrita com o *function calling* do **Gemini 3.8 Flash** e preservando a integridade do histórico no `MemorySaver`.

### 4. Observabilidade com `logging` Padrão
- O módulo `logging` registra todas as transições de nós, ferramentas executadas, bloqueios de segurança, erros SQL e auto-correções bem-sucedidas (nível configurável via `LOG_LEVEL`).

---

## Schema do Banco de Dados

A tabela `jobs` em `data/jobs.db` é criada e indexada automaticamente pelo `src/data/ingest.py`:

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY` | Identificador autoincremental |
| `title` | `TEXT NOT NULL` | Título da vaga (ex.: `Senior AI Engineer`) |
| `company` | `TEXT NOT NULL` | Empresa contratante (ex.: `Nubank`, `iFood`, `CloudWalk`) |
| `location` | `TEXT` | Cidade/Estado ou `Remote - Brazil` |
| `is_remote` | `INTEGER` | `1` para remoto, `0` caso contrário |
| `work_model` | `TEXT` | `Remote`, `Hybrid` ou `On-site` |
| `seniority` | `TEXT` | `Junior`, `Mid-level`, `Senior` ou `Staff/Lead` |
| `salary_min_brl` | `REAL` | Salário mínimo mensal estimado em BRL (opcional) |
| `salary_max_brl` | `REAL` | Salário máximo mensal estimado em BRL (opcional) |
| `skills` | `TEXT` | Lista separada por vírgula de tecnologias (extraída automaticamente no modo `--source live`) |
| `description` | `TEXT` | Resumo das responsabilidades e requisitos da vaga |
| `source` | `TEXT NOT NULL` | Origem (`sample`, `indeed`, `linkedin`) |
| `posted_date` | `TEXT` | Data ISO `YYYY-MM-DD` |
| `job_url` | `TEXT` | Link da vaga |

---

## Passo a Passo para Rodar

### 1. Clonar o repositório e criar o ambiente virtual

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

### 2. Configurar variáveis de ambiente

Copie `.env.example` para `.env` e informe sua chave do [Google AI Studio](https://aistudio.google.com/apikey):

```bash
cp .env.example .env
```

Edite o `.env`:
```dotenv
GOOGLE_API_KEY=sua_chave_google_api_aqui
GEMINI_MODEL=gemini-3.8-flash
```

### 3. Popular o banco SQLite local (`data/jobs.db`)

#### Opção A — Dados de amostra (imediato, determinístico, sem scraping)
```bash
python -m src.data.ingest --source sample
```
Carrega as 40 vagas realistas de IA/ML/Dados no Brasil a partir de `data/sample_jobs.csv`.

#### Opção B — Coleta ao vivo no Brasil (`python-jobspy`)
Usa o **Indeed Brasil** como fonte principal (sem precisar de chaves extras):
```bash
python -m src.data.ingest --source live --search-terms "AI Engineer,Machine Learning Engineer" --results-indeed 25
```

Para incluir também **lotes conservadores no LinkedIn** (limitados internamente a 15 vagas por termo e com pausa entre chamadas para evitar HTTP 429):
```bash
python -m src.data.ingest --source live --search-terms "AI Engineer" --results-indeed 25 --include-linkedin --results-linkedin 10
```

### 4. Executar a CLI Interativa com Rich (Busca Guiada + Chat com Agente de IA)

```bash
python -m src.cli
```

Ao iniciar, a CLI abre uma interface limpa com `Rich` (os logs detalhados de `logging` ficam salvos em `logs/agent.log` sem poluir o terminal; passe `--verbose` se quiser exibi-los no console):

1. **Escolha a Base de Dados:**
   - **`[1] Sample mode`** — carrega instantaneamente as 40 vagas de amostra no `data/jobs.db`.
   - **`[2] Live mode`** — **fluxo orientado a requisitos**: você define primeiro o cargo, senioridade (`Junior` exclui estritamente `Intern`/Estágio), modelo de trabalho, skills e localização; a CLI expande automaticamente sinônimos bilíngues EN/PT-BR (ex.: `AI Engineer` <-> `Engenheiro de IA`), coleta todas as vagas reais disponíveis via JobSpy (`fetch_all=True`) e já abre a tabela paginada filtrada.
2. **Escolha o Fluxo:**
   - **`[1] Guided Job Search`** — informe primeiro os requisitos desejados (cargo/palavra-chave, senioridade com **`Junior` estritamente separado de `Intern`/Estágio** e vagas sem senioridade explícita em **`Unspecified`**, modelo de trabalho, skills, localização, salário mínimo) e navegue pelas vagas em uma tabela estilizada com paginação simples (`n` próxima página, `p` página anterior, `t` alternar para a aba **Unspecified Seniority**, `<ID>` detalhes da vaga, `a` analisar esse recorte com o Agente de IA, `f` novos filtros, `c` ir para o Chat IA).
   - **`[2] AI Analyst Chat`** — conversa livre multi-turno com o agente LangGraph (`SQL + Busca Web + Dossiê Markdown`) com respostas renderizadas em Markdown.

Você também pode pular o menu inicial usando `--mode sample` ou `--mode live`.

Comandos disponíveis no modo Chat:
- `/search` — abre o formulário guiado de filtros e paginação de vagas
- `/mode` — alterna entre base Sample e coleta Live durante a sessão
- `/new` — inicia uma nova sessão (`thread_id`) com memória limpa
- `/help` — exibe exemplos de perguntas
- `/exit` — encerra o terminal

Modo de pergunta única (não interativo):
```bash
python -m src.cli --mode sample -q "Quais stacks mais aparecem para AI Engineer no Brasil e qual a faixa salarial média?"
```

---

## Exemplo Real de Execução e Dossiê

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

Veja o exemplo completo de dossiê versionado no repositório:
- [reports/example_ai_engineer_brazil.md](reports/example_ai_engineer_brazil.md)

---

## Testes, Lint e Pipeline CI (GitHub Actions)

### Rodando localmente
```bash
ruff check src tests
pytest -v
```

### Pipeline Automatizada (`.github/workflows/ci.yml`)
A cada `push` ou `pull_request` na branch `main`, o GitHub Actions executa automaticamente em **Python 3.11 e 3.12** (`ubuntu-latest`):
1. **Lint com Ruff** (`ruff check src tests`) — valida estilo, organização de imports e análise estática.
2. **Validação da ingestão de amostra** (`python -m src.data.ingest --source sample`) — garante que o pipeline CSV -> SQLite funciona sem erros.
3. **Suíte completa de testes** (`pytest -v`) — valida bloqueio de SQL destrutivo, defesa contra *path traversal*, tratamento de erros na busca web, auto-correção SQL, guardrails de iteração/retries e memória multi-turno no `MemorySaver` (48 testes sem chamadas reais à API).

---

## Referência de Variáveis de Ambiente

| Variável | Padrão | Descrição |
|---|---|---|
| `GOOGLE_API_KEY` | *(obrigatória)* | Chave da API Gemini obtida no Google AI Studio |
| `GEMINI_MODEL` | `gemini-3.8-flash` | ID do modelo Gemini utilizado pelo agente |
| `GEMINI_THINKING_LEVEL` | `low` | Nível de raciocínio para Gemini 3+ (`low`, `medium`, `high`) |
| `LLM_TIMEOUT` | `60` | Timeout HTTP em segundos por requisição à API Gemini |
| `LLM_MAX_RETRIES` | `2` | Máximo de retentativas automáticas por chamada ao Gemini |
| `JOBS_DB_PATH` | `data/jobs.db` | Caminho do banco SQLite local |
| `REPORTS_DIR` | `reports` | Pasta onde os dossiês Markdown são salvos |
| `MAX_ITERATIONS` | `8` | Limite máximo de iterações do agente por pergunta |
| `MAX_SQL_RETRIES` | `3` | Limite de erros consecutivos de SQL antes de encerrar |
| `SQL_MAX_ROWS` | `50` | Máximo de linhas retornadas por consulta SQL |
| `WEB_SEARCH_TIMEOUT` | `15` | Timeout em segundos para buscas web (`ddgs`) |
| `LOG_LEVEL` | `INFO` | Nível de log (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Solução de Problemas (Troubleshooting)

- **`GOOGLE_API_KEY environment variable is not set`**: confirme que você copiou `.env.example` para `.env` na raiz do projeto e preencheu uma chave válida.
- **`SQLite database not found at data/jobs.db`**: execute `python -m src.data.ingest --source sample` antes de iniciar a CLI.
- **Erro HTTP 429 no LinkedIn com `--source live`**: rode a coleta usando apenas o Indeed (sem `--include-linkedin`) ou reduza `--results-linkedin` para `5`.
- **Timeout ou lista vazia em `web_search`**: verifique sua conexão/firewall; o agente trata erros de busca web sem quebrar a execução e segue com os dados do banco local.
