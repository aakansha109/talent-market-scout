# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, **FastAPI**, and **Next.js (TypeScript)** that turns a hiring request into an evidence-backed talent market brief for Customer Success Managers (CSMs).

## What It Does

1. **Intake & Clarity Gate (`intake` → conditional edge):** Loads cross-run user preferences (such as preferred currency) from LangGraph's `InMemoryStore` and assesses whether the role and location are specific enough to search.
2. **Human-in-the-Loop Clarification (`clarify`):** If ambiguous (e.g., `"Engineer, Texas"`), pauses via LangGraph `interrupt()` with 1–3 targeted questions, then resumes on the same thread via `Command(resume=...)` and persists any updated preferences in the `Store`.
3. **Search Planning & Optional Plan Approval (`plan_search` → `approve_plan`):** Drafts a structured `SearchPlan` (title variants, geography, Adzuna country code, lookback window, target count) and optionally pauses a second time so the CSM can approve or edit the search parameters before calling external APIs.
4. **Tool-Called Gathering & Retry Loop (`fetch_postings` ↔ `broaden_search`):** Binds the `@tool search_adzuna_jobs` to Gemini so the model decides tool arguments, normalizes hourly/monthly/annual salaries into one currency and annual period, deduplicates postings, and broadens the search **at most twice** if too few relevant postings return.
5. **Parallel Batch Analysis (`Send` API → `analyse_batch` → `merge_analysis`):** Splits large posting sets (including >200 postings) into batches via LangGraph's `Send` API using a fast/cost-efficient Gemini tier (`gemini-3.5-flash-lite`), canonicalizes skill variants (e.g., `Postgres` / `PostgreSQL` → `PostgreSQL`), counts each skill once per posting, and computes deterministic demand, recency, and compensation (median + middle 50% IQR).
6. **Grounded Structured Brief (`write_brief`):** Produces a Pydantic-validated `MarketBrief` (JSON + client-ready Markdown) using Gemini (`gemini-3.8-flash` with automatic retries & fallback model `gemini-3.5-flash-lite`), clamping confidence tags (`High` / `Medium` / `Low`) and evidence counts to deterministic posting metrics.

## Confidence Tag Thresholds

- **Demand & Market Dynamics:** `High` `>= 25` postings · `Medium` `10–24` · `Low` `< 10`
- **Compensation:** `High` `>= 20` non-predicted disclosed salaries · `Medium` `8–19` · `Low` `< 8` (note: disclosed pay often skews toward transparent employers)
- **Skills (lower bound from snippets):** Capped at `Medium` (`>= 10` postings mentioning the top skill) and `Low` (`< 10`), because Adzuna returns truncated description excerpts.

## Setup & Running Locally

### 1. Environment Variables
Copy `.env.example` to `.env` and add your keys (never commit `.env`):
```bash
cp .env.example .env
```
Required keys:
- `GEMINI_API_KEY` (Google AI Studio)
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (free developer tier at `https://developer.adzuna.com/`)

### 2. Backend (FastAPI + LangGraph)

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
*(Note: Omit `--reload` during demos or live runs because a hot-reload restarts the process and clears the in-memory `MemorySaver` checkpointer mid-pause.)*

### 3. Frontend (Next.js + TypeScript)
```bash
cd frontend
npm install
npm run build && npm run start   # production UI (or `npm run dev` for development)
```
Open `http://localhost:3000`.

### 4. Interactive CLI & Generating Sample Runs
```bash
# Clear request (skips clarification pause)
python -m backend.cli --role "Data Analyst" --location "Bangalore" --no-plan-approval --out-dir samples/clear_data_analyst_bangalore

# Ambiguous request (triggers clarification interrupt)
python -m backend.cli --role "Engineer" --location "Texas" --no-plan-approval --out-dir samples/ambiguous_engineer_texas
```

### 5. Tests & Evals
```bash
python -m pytest -v
python evals/run_evals.py
# Optional live Gemini routing eval (uses GEMINI_API_KEY):
python evals/run_evals.py --live
```

## Known Limitations

- **Checkpointer & Store persistence:** Uses in-process `MemorySaver` and `InMemoryStore`; restarting the FastAPI server clears active thread checkpoints and stored preferences (swap to `PostgresSaver` / `PostgresStore` for multi-worker production).
- **Adzuna pay transparency & snippets:** Adzuna descriptions are truncated snippets (~500–1,000 chars) and many employers omit salary or provide ML-predicted estimates (`salary_is_predicted="1"`), which are excluded from employer-disclosed median/IQR stats.
- **Static FX rates:** Cross-currency normalization relies on documented reference rates in `backend/scout/tools.py` rather than a live FX feed.
- **Adzuna geography coverage:** Works best in Adzuna-supported countries (`us`, `in`, `gb`, `ca`, `au`, `sg`, `de`, etc.); unsupported countries fall back to thin/zero results and trigger Low-confidence reporting.
- **Demo API authentication & rate limiting:** `/api/runs` and `/api/preferences` are unauthenticated for local evaluation. Before deploying publicly, place them behind authentication and per-user rate limiting to protect LLM/Adzuna quota.
