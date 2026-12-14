"""Explicit typed LangGraph State schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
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
    tool_calls_log: list[dict[str, Any]]
    fetch_errors: list[str]

    # Step 4: Parallel batch analysis via LangGraph Send API
    # Annotated with operator.add so parallel Send workers safely append results
    batch_analyses: Annotated[list[BatchAnalysisResult], operator.add]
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
