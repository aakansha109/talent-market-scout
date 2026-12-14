"""Explicit typed LangGraph State schema for the Talent Market Scout Agent."""

from __future__ import annotations

from typing import Annotated, Any

from typing_extensions import TypedDict

from backend.scout.schemas import (
    BatchAnalysisResult,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MergedAnalysis,
    SearchPlan,
)


RESET_BATCHES_SENTINEL = "__reset_batches__"


def merge_batch_results(
    left: list[BatchAnalysisResult] | None,
    right: list[BatchAnalysisResult] | list[str] | None,
) -> list[BatchAnalysisResult]:
    """Resettable reducer for parallel Send batch outputs (prevents stale accumulation if a thread_id is reused)."""
    if right is None:
        return list(left or [])
    if any(isinstance(x, str) and x == RESET_BATCHES_SENTINEL for x in right):
        return [x for x in right if not isinstance(x, str)]  # type: ignore[misc]
    return list(left or []) + list(right)  # type: ignore[arg-type]


class ScoutState(TypedDict, total=False):
    """Typed graph state shared across all LangGraph nodes.

    Every field has a single clear responsibility so state transitions are
    auditable at any checkpoint or interrupt boundary.
    """

    # Identity & preferences (used with LangGraph Store for cross-run memory)
    user_id: str
    user_preferences: dict[str, Any]

    # Step 1 & 2: Request intake + HITL clarification
    raw_request: HiringRequest
    resolved_request: HiringRequest
    clarification_needed: bool
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    clarity_reasoning: str

    # Step 3: Search planning, optional HITL plan approval, and tool-called fetching
    require_plan_approval: bool
    search_plan: SearchPlan
    plan_approved: bool
    retry_count: int
    broadening_notes: list[str]

    # Fetched postings & API telemetry
    postings: list[JobPosting]
    raw_postings_fetched: int
    duplicates_removed: int
    market_total_available: int | None
    tool_calls_log: list[dict[str, Any]]
    fetch_errors: list[str]

    # Step 4: Parallel batch analysis via LangGraph Send API
    # Uses resettable reducer so parallel Send workers safely append without stale thread leakage
    batch_analyses: Annotated[list[BatchAnalysisResult], merge_batch_results]
    merged_analysis: MergedAnalysis | None

    # Step 5: Structured brief & audit notes
    assumptions: list[str]
    brief: MarketBrief | None
    brief_markdown: str


class BatchWorkerState(TypedDict):
    """Payload sent to each parallel analyse_batch worker via LangGraph Send."""

    batch_index: int
    target_role: str
    target_location: str
    postings: list[JobPosting]
