# Talent Market Scout — Technical Write-Up

## 1. Architecture: Graph & State Design

The agent is implemented as an explicit LangGraph `StateGraph` (`backend/scout/graph.py`) backed by a typed `ScoutState` (`TypedDict` in `backend/scout/state.py`):

```
START → intake ─(ambiguous?)─▶ clarify [interrupt()] ──▶ plan_search → approve_plan [interrupt()]
                   │                                           ▲
                   └──────────(clear)──────────────────────────┘
                                                               │
                                                               ▼
broaden_search ◀──(too few & retry < 2)── fetch_postings (@tool Adzuna)
      │                                        │
      └────────────(fetch again)───────────────┘
                                               │ (enough, or retries used)
                                               ▼
                                   [Send()] analyse_batch (parallel workers)
                                               │
                                               ▼
                                         merge_analysis
                                               │
                                               ▼
                                          write_brief → END
```

**Why this structure:**
- **Explicit separation of deterministic math vs. LLM reasoning:** LLMs excel at judging query ambiguity, generating title variants, canonicalizing messy skill names across descriptions, and writing executive summaries — but they hallucinate numbers. Therefore, `merge_analysis` computes demand counts, recency buckets, pay disclosure %, median, and middle 50% (P25–P75) deterministically in Python (`backend/scout/analytics.py`), and `enforce_grounding_on_brief` clamps every LLM insight's `evidence_count` and `confidence` tag to those exact numbers.
- **Cost & latency optimization via Gemini model tiering:** `gemini-3.5-flash-lite` handles high-volume parallel `Send` batch extractions and clarity checks, while `gemini-3.8-flash` handles search planning and brief synthesis, with automatic retries and fallback to `gemini-3.5-flash-lite` (`backend/scout/llm.py`).
- **Scalability (>200 postings):** `route_after_fetch` fans out chunks of 40 postings across parallel `Send("analyse_batch", ...)` workers, merging results safely via the `Annotated[list[BatchAnalysisResult], operator.add]` reducer.

## 2. Human-in-the-Loop (HITL)

The graph implements two `interrupt()` gates persisted via `MemorySaver` on `thread_id` and exposed in both the CLI and the Next.js UI via FastAPI (`/api/runs` and `/api/runs/{thread_id}/resume`):
1. **Clarification Pause (`clarify_node`):** Fires only when `intake` detects an ambiguous role or geography (e.g., `"Engineer, Texas"`). Surfaces 1–3 targeted questions, pauses cleanly, resumes via `Command(resume={"answers": ...})`, and saves any clarified currency/work-mode preferences into LangGraph's `InMemoryStore` for future runs. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip this pause.
2. **Search Plan Approval Pause (`approve_plan_node`):** Lets a CSM review and edit `title_variants`, `location`, `country_code`, `date_days`, or `target_postings` before making external Adzuna API calls (can be toggled off for automated runs).

## 3. Failure Modes (Honest Assessment)

- **Truncated Adzuna job descriptions:** Adzuna's search endpoint returns ~500-character description excerpts rather than full job descriptions, which under-counts secondary skills mentioned further down a full posting.
- **Pre-filter vs. deep LLM relevance:** The pre-broadening gate uses fast title/snippet keyword matching (`_mark_candidate_relevance`) before calling the deeper LLM batch filter (`analyse_batch`), so subtle semantic off-target postings could still be counted before batch filtering removes them.
- **Unchecked free-text narrative prose:** While `enforce_grounding_on_brief` clamps `evidence_count`, `confidence`, and deterministically builds `recommendations.salary_band`, numbers inside LLM-generated narrative sentences (`summary`, `finding`, `hiring_outlook.reason`) are prompt-constrained rather than regex-rewritten.
- **Fixed-sampling Gemini non-determinism:** Current Gemini 3.5/3.8 endpoints ignore custom `temperature` values (using fixed sampling defaults), so edge-case clarity decisions can occasionally vary across runs.
- **Hourly vs. monthly salary ambiguity:** Without explicit `/hr` or `/month` text, salary period classification relies on currency-specific numerical heuristics (`normalize_salary_to_annual` in `backend/scout/tools.py`).
- **In-memory persistence:** `MemorySaver` and `InMemoryStore` lose state on server restart (and hot-reload `--reload` wipes active paused threads).

## 4. What's Next (With More Time)

1. **Postgres persistence (`PostgresSaver` + `PostgresStore`)** and job-posting caching (Redis/Postgres) to avoid redundant Adzuna calls across similar CSM queries.
2. **Full-description enrichment, live FX rates, and post-batch broadening** (allowing a second-stage broaden if LLM batch filtering rejects too many postings) plus regex/numeric verification on all narrative brief prose.
3. **LLM-as-a-judge + historical regression CI** expanding `evals/run_evals.py` across 30+ role/geography pairs with automated tracking of skill-normalization drift and latency/token budgets.
