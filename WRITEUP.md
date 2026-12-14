# Talent Market Scout — Technical Write-Up

## 1. Architecture: Graph & State Design

The agent is an explicit LangGraph `StateGraph` (`backend/scout/graph.py`) with a typed `ScoutState` (`backend/scout/state.py`):

```
START → intake ─(ambiguous?)─▶ clarify [interrupt()] ──▶ plan_search → approve_plan [interrupt()]
                   │                                           ▲                 │
                   └──────────(clear)──────────────────────────┘                 ▼
                                                                           fetch_postings (@tool Adzuna)
                                                                                 │
broaden_search ◀────(too few relevant & retry < 2)───────────────────────────────┤
      │                                                                          │
      └──────────────(fetch again)───────────────────────────────────────────────┘
                                                                                 ▼
                                                                     [Send()] analyse_batch → merge_analysis → write_brief → END
```

**Design choices:**
- **Deterministic math & rubric vs. LLM reasoning:** LLMs judge ambiguity, generate title variants, extract/canonicalize skills and licences (`RN`, `BLS`, `Forklift`, `SQL`), and write prose, while Python (`backend/scout/analytics.py`) computes demand, recency, pay disclosure %, median, and P25–P75 IQR. `enforce_grounding_on_brief` overwrites `evidence_count`, `confidence` (per insight's own count; stricter 20+/8+ thresholds for pay; snippet-capped at `Medium` for skills), `salary_band`, and `hiring_outlook.rating`, and verifies every prose number against `MergedAnalysis`.
- **Scaling & state safety:** `fetch_postings_node` ensures all `title_variants` run and paginates until `target_postings`. `route_after_fetch` fans out 40-posting chunks via `Send("analyse_batch", ...)` into a resettable reducer (`merge_batch_results`, avoiding stale accumulation if a `thread_id` is ever reused). `gemini-3.5-flash-lite` runs clarity/batch workers and `gemini-3.8-flash` runs planning/synthesis, with cross-model fallback and URL secret redaction.

## 2. Human-in-the-Loop (HITL)

Persisted via `MemorySaver` on `thread_id` and exposed in CLI and FastAPI/Next.js:
1. **Clarification (`clarify_node`):** Fires on ambiguous requests (e.g., `"Engineer, Texas"`), pauses via `interrupt()`, and resumes via `Command(resume=...)`. Only explicit user-chosen preferences (currency/work mode) persist in LangGraph `InMemoryStore`.
2. **Plan Approval (`approve_plan_node`):** Optional 2nd pause (off by default in UI so clear requests run straight through) to approve, edit, or cancel the `SearchPlan`.

## 3. Failure Modes

- **Demand-proxy outlook (no supply data):** Adzuna shows open demand, not candidate supply; `HiringOutlook` is explicitly a demand-side proxy.
- **Truncated Adzuna excerpts:** ~500-char snippets under-count secondary skills, so skill shares are reported as lower bounds and capped at `Medium` confidence.
- **Dedupe trade-off:** Deduplicating by `(title, company, location)` removes cross-board duplicates but can collapse legitimate repeat openings at the same employer/location.
- **Salary heuristics & in-memory state:** Period detection (hourly/monthly/annual) and static FX rates (as of `2026-12-13`) are approximate; `MemorySaver`/`InMemoryStore` clear on server restart (omit `--reload` in demos).

## 4. What's Next

1. **Postgres persistence (`PostgresSaver` + `PostgresStore`)**, API auth + per-user rate limiting, and query caching.
2. **Post-batch retry loop**, full-description enrichment, live FX rates, and candidate-supply benchmarks.
3. **Expanded live LLM-as-a-judge CI** across 30+ tech and non-tech roles (e.g. `Registered Nurse`, warehouse, trades).
