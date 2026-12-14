# Talent Market Scout Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20HITL-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-TypeScript%20UI-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20%2F%203.8-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Adzuna API](https://img.shields.io/badge/Jobs%20Data-Adzuna%20API-0A66C2)](https://developer.adzuna.com/)

A **human-in-the-loop (HITL) AI agent** built with **LangGraph**, **LangChain**, **Google Gemini**, **FastAPI**, and **Next.js (TypeScript)** that turns a hiring request into an evidence-backed, client-ready **Talent Market Brief** (JSON + Markdown) for Customer Success Managers (CSMs).

> **The Problem:** Every recruitment campaign starts with the same client questions—*How competitive is this role? What should we pay? Which skills should the job description lead with?* Answering them manually takes hours per role and rarely traces back to live job postings.
>
> **The Solution:** Talent Market Scout automates the entire workflow inside an explicit, checkpointed `StateGraph`: clarifying ambiguous requests via `interrupt()`, gathering and deduplicating live postings via a `@tool`-bound jobs API, fanning out large posting sets in parallel with `Send()`, computing compensation and demand deterministically in Python, and grounding every insight in verifiable posting counts.

---

## Architecture (`LangGraph StateGraph`)

```mermaid
flowchart TD
    S(["START"]) --> INTAKE["intake_node<br/>Load Store prefs & assess clarity"]
    INTAKE --> C1{"Request clear?"}
    C1 -- "No (ambiguous)" --> CLARIFY["clarify_node<br/>HITL interrupt() -> Command(resume)"]
    CLARIFY --> PLAN["plan_search_node<br/>Draft SearchPlan (titles, geo, window)"]
    C1 -- "Yes (clear)" --> PLAN
    PLAN --> APPROVE["approve_plan_node<br/>Optional 2nd HITL interrupt()"]
    APPROVE --> C_APP{"Approved?"}
    C_APP -- "Rejected" --> END_NODE(["END (cancelled)"])
    C_APP -- "Approved" --> FETCH["fetch_postings_node<br/>@tool search_adzuna_jobs + variant/page fill + dedupe"]
    FETCH --> C2{"Enough relevant<br/>postings?"}
    C2 -- "Too few & retry < 2" --> BROADEN["broaden_search_node<br/>Widen titles, geo, or date window"]
    BROADEN --> FETCH
    C2 -- "Enough, or max 2 retries" --> SEND["Send('analyse_batch', ...)<br/>Parallel 40-posting workers"]
    SEND --> MERGE["merge_analysis_node<br/>Deterministic demand, pay IQR & skill consensus"]
    MERGE --> BRIEF["write_brief_node<br/>Grounded MarketBrief (JSON + Markdown)"]
    BRIEF --> END_NODE
```

---

## Key Engineering Highlights

| Area | Design Decision | Implementation |
| :--- | :--- | :--- |
| **Typed Graph State** | Explicit `ScoutState` & `BatchWorkerState` with a custom resettable reducer (`merge_batch_results`) so parallel `Send()` workers never leak stale batches if a `thread_id` is reused. | [`backend/scout/state.py`](backend/scout/state.py) |
| **Human-in-the-Loop** | Checkpointed via `MemorySaver` (`allowed_msgpack_modules`). Step 2 pauses via `interrupt()` with 1–3 targeted questions when ambiguous and resumes on the same thread via `Command(resume=...)`. Optional 2nd pause allows editing/cancelling the `SearchPlan`. | [`backend/scout/graph.py`](backend/scout/graph.py) |
| **Long-Term Memory** | LangGraph `InMemoryStore` persists **explicit** user preferences (`currency`, `work_mode`) across runs without polluting future searches with location-inferred defaults. | [`backend/scout/memory.py`](backend/scout/memory.py) |
| **Real Tool Calling + Pagination** | `@tool search_adzuna_jobs` is bound to Gemini (`bind_tools`), then post-checked to guarantee every planned `title_variant` is queried and paginated up to `target_postings`. | [`backend/scout/tools.py`](backend/scout/tools.py) |
| **Cost Optimization (Model Tiering)** | Fast/low-cost `gemini-3.5-flash-lite` runs clarity checks and parallel `Send()` batch extractions; `gemini-3.8-flash` handles search planning and brief synthesis, with cross-model fallback and backoff. | [`backend/scout/llm.py`](backend/scout/llm.py) |
| **Deterministic Grounding** | Python computes all counts, recency, P25/median/P75 compensation, and the `HiringOutlook` rating. `enforce_grounding_on_brief` overwrites `evidence_count`, `confidence`, `salary_band`, and `hiring_outlook.rating`, and verifies every number in LLM prose traces back to `MergedAnalysis`. | [`backend/scout/analytics.py`](backend/scout/analytics.py) |
| **Tech & Non-Tech Skills** | Extracts tools **and** domain licences/certifications (`RN`, `BLS`, `ACLS`, `CDL`, `Forklift`, `OSHA`, `PE`, `SQL`), merges variants (`Postgres` → `PostgreSQL`), filters vague/role-echo terms (`SKILL_STOPLIST`), and counts each skill once per posting. | [`backend/scout/analytics.py`](backend/scout/analytics.py) |
| **Security & Hygiene** | URL query-parameter sanitization (`redact_secrets`) ensures `app_id` / `app_key` never leak into logs, `api_warnings`, or briefs on HTTP 4xx/5xx responses; untrusted posting text is wrapped in `<UNTRUSTED_POSTINGS>` boundaries. | [`backend/scout/tools.py`](backend/scout/tools.py) |

---

## Confidence & Hiring Outlook Rubrics

### Per-Insight Confidence Thresholds
Every insight's confidence is computed in code strictly from its own `evidence_count`:

| Dimension | `High` | `Medium` | `Low` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Demand & Market Dynamics** | `>= 25` postings | `10–24` postings | `< 10` postings | Separates sampled count from Adzuna `market_total_available`. |
| **Compensation** | `>= 20` disclosed | `8–19` disclosed | `< 8` disclosed | Excludes Adzuna ML-predicted estimates & extreme outliers; disclosed pay often skews toward transparent employers. |
| **Skills (lower bound)** | — | `>= 10` postings | `< 10` postings | Capped at `Medium` because Adzuna descriptions are truncated snippets (~500 chars). |

### Hiring Outlook (Demand-Side Proxy)
- `Favourable`: `< 25` sampled postings and `< 150` live openings (balanced/manageable demand).
- `Competitive`: `>= 25` sampled postings or `>= 150` live openings across competing employers.
- `Hard to fill`: `0` matching postings, `< 5` postings remaining after 2 broaden retries, or very high fragmented demand (`>= 500` market openings across `>= 4` employers with `< 35%` single-employer share).

---

## Project Structure

```text
talent-market-scout/
├── backend/
│   ├── main.py                  # FastAPI API (/api/health, /api/preferences, /api/runs, /resume)
│   ├── cli.py                   # Interactive CLI runner & sample artifact generator
│   └── scout/
│       ├── analytics.py         # Deterministic stats, skill canonicalization, outlook & prose grounding
│       ├── config.py            # Pydantic Settings & Gemini tier configuration
│       ├── graph.py             # LangGraph StateGraph nodes, conditional edges & Send() fan-out
│       ├── llm.py               # Gemini chat factory, structured-output retries & cross-model fallback
│       ├── memory.py            # LangGraph Store read/write helpers
│       ├── prompts.py           # System prompts for clarity, planning, tool calling, batch & synthesis
│       ├── renderer.py          # MarketBrief -> client-ready Markdown formatter
│       ├── schemas.py           # Pydantic v2 models for inputs, postings, metrics & MarketBrief
│       ├── state.py             # Typed ScoutState & resettable batch reducer
│       └── tools.py             # @tool search_adzuna_jobs, salary normalization, FX & secret redaction
├── frontend/                    # Next.js 15 + React 19 + TypeScript + Tailwind CSS UI
├── tests/                       # Unit, API (422/409), Adzuna error/leak, & 500-posting Send tests
├── evals/                       # Systematic routing & anti-hallucination grounding eval suite
├── samples/                     # Committed clear ("Data Analyst, Bangalore") & ambiguous ("Engineer, Texas") runs
├── WRITEUP.md                   # 1-page architecture, HITL, failure modes & roadmap write-up
├── .env.example                 # Required environment variable template (no secrets)
└── pyproject.toml               # Build & dependency configuration
```

---

## Quickstart

### 1. Configure Environment Variables
```bash
cp .env.example .env
```
Add your keys to `.env` (already gitignored):
- `GEMINI_API_KEY` — Google AI Studio key (`gemini-3.5-flash-lite` & `gemini-3.8-flash`)
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` — free developer credentials from [developer.adzuna.com](https://developer.adzuna.com/)

### 2. Start the FastAPI Backend

**macOS / Linux:**
```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
.venv/bin/python -m uvicorn backend.main:app --port 8000
```

**Windows (PowerShell):**
```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```
> **Tip for live demos:** Omit `--reload` so file-watcher restarts don't wipe the in-memory `MemorySaver` checkpointer mid-pause.

### 3. Start the Next.js Web UI
```bash
cd frontend
npm install
npm run build && npm run start   # production UI (or `npm run dev` during development)
```
Open **`http://localhost:3000`** to submit requests, respond to HITL clarification/plan-approval pauses, inspect confidence badges and run notes, and export briefs as `.md` or `.json`.

---

## Sample Runs & CLI

Reproduce both assessment sample runs directly from the CLI:

```bash
# Clear request -> skips Step 2 clarification pause
python -m backend.cli --role "Data Analyst" --location "Bangalore" --no-plan-approval --out-dir samples/clear_data_analyst_bangalore

# Ambiguous request -> triggers Step 2 interrupt() and resumes via Command(resume=...)
python -m backend.cli --role "Engineer" --location "Texas" --no-plan-approval --out-dir samples/ambiguous_engineer_texas
```

Each folder under [`samples/`](samples/) includes `brief.json`, `brief.md`, and `run_log.json`.

---

## Tests & Evaluations

```bash
# Lint, unit tests, FastAPI 422/409 tests, Adzuna error/leak tests & 500-posting Send tests
python -m ruff check backend tests evals
python -m pytest -v

# Deterministic grounding & heuristic checks
python evals/run_evals.py

# Live Gemini clarity-routing evaluation against evals/golden_cases.json
python evals/run_evals.py --live
```

---

## Known Limitations & Production Notes

- **In-memory checkpointer & store:** Uses `MemorySaver` and `InMemoryStore` for zero-setup evaluation; swap to `PostgresSaver` and `PostgresStore` for multi-worker persistence across restarts.
- **Demand-side proxy:** Adzuna reflects open job demand without candidate-supply data, so `HiringOutlook` is a demand-side market proxy.
- **Truncated descriptions & pay disclosure:** Adzuna provides ~500-character excerpts (under-counting secondary skills) and excludes ML-predicted estimates (`salary_is_predicted="1"`) from employer-disclosed median/IQR stats.
- **Static FX rates & deduplication trade-off:** Cross-currency normalization uses static reference rates (as of `2026-12-13` in `backend/scout/tools.py`); deduplicating by `(title, company, location)` removes cross-board duplicates but can collapse repeat openings at the same employer.
- **Demo API access:** `/api/runs` and `/api/preferences` are unauthenticated for local assessment; add auth and per-user rate limiting before public deployment.

See [`WRITEUP.md`](WRITEUP.md) for the full 1-page architectural write-up.
