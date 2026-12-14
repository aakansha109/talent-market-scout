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
- **Deterministic math vs. LLM reasoning:** LLMs judge ambiguity, generate title variants, canonicalize messy skill names, and synthesize prose, while Python (`backend/scout/analytics.py`) deterministically computes demand, recency, pay disclosure %, median, and P25–P75 IQR. `enforce_grounding_on_brief` clamps `evidence_count` and `confidence` and builds `recommendations.salary_band` deterministically.
- **Model tiering & resilience:** `gemini-3.5-flash-lite` handles clarity checks and parallel `Send` batch extraction (40 postings/worker for >200-posting runs), while `gemini-3.8-flash` handles planning and synthesis, with cross-model fallback (`backend/scout/llm.py`) and explicit secret redaction (`backend/scout/tools.py`).

## 2. Human-in-the-Loop (HITL)

Persisted via `MemorySaver` on `thread_id` and exposed in both CLI and FastAPI/Next.js:
1. **Clarification (`clarify_node`):** Fires on ambiguous requests (e.g., `"Engineer, Texas"`), asks 1–3 targeted questions via `interrupt()`, and resumes via `Command(resume=...)`. Only explicit user-provided preferences (currency/work mode) are saved to LangGraph `InMemoryStore`.
2. **Plan Approval (`approve_plan_node`):** Lets a CSM approve, edit (with safe bounds clamping), or reject the `SearchPlan` before calling Adzuna.

## 3. Failure Modes

- **Truncated Adzuna excerpts:** Adzuna returns ~500-character snippets, under-counting skills mentioned later in full job descriptions.
- **Pre-filter vs. deep LLM filter:** `route_after_fetch` uses lightweight keyword matching before branching; subtle semantic mismatches are caught later in `analyse_batch` without triggering another retry.
- **Unchecked narrative numbers & non-determinism:** Numbers inside LLM narrative prose (`summary`, `finding`) are prompt-constrained rather than regex-rewritten, and we omit custom `temperature` overrides (using Gemini's default sampling) so clarity routing can vary slightly across runs.
- **Salary heuristics & in-memory state:** Period inference (hourly/monthly/annual) and static FX rates are approximate; `MemorySaver`/`InMemoryStore` clear on server restart (so demos run `uvicorn` without `--reload`).

## 4. What's Next

1. **Postgres persistence (`PostgresSaver` + `PostgresStore`)**, API auth + per-user rate limiting, and query caching.
2. **Post-batch retry loop**, full-description enrichment, live FX rates, and regex verification on narrative numbers.
3. **Expanded live LLM-as-a-judge CI** across 30+ role/geography pairs tracking routing, grounding, and token cost.
