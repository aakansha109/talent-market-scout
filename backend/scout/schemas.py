"""Pydantic schemas for inputs, intermediate outputs, and the final Market Brief."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    """Initial or resolved hiring request submitted by a CSM / user."""

    role: str = Field(..., min_length=1, description="Target job title or role, e.g. 'Data Analyst'")
    location: str = Field(..., min_length=1, description="Target city, state, or country")
    seniority: str | None = Field(default=None, description="Optional seniority, e.g. 'Mid-level', 'Senior'")
    work_mode: WorkMode | None = Field(default=None, description="Optional remote/hybrid/onsite preference")
    currency: str | None = Field(default=None, description="Preferred output currency code, e.g. 'INR', 'USD', 'GBP'")
    notes: str | None = Field(default=None, description="Any extra context from the client")


class ClarityAssessment(BaseModel):
    """Structured LLM assessment of whether the hiring request is clear enough to search."""

    is_clear: bool = Field(
        description="True if role and location are specific enough to fetch targeted job postings without guessing."
    )
    reasoning: str = Field(description="Brief explanation of why the request is clear or ambiguous.")
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions when is_clear is False; empty if True.",
    )
    inferred_country_code: str = Field(
        default="us",
        description="Two-letter Adzuna country code inferred from location (e.g. 'in', 'us', 'gb', 'ca', 'au', 'de').",
    )
    inferred_currency: str = Field(
        default="USD",
        description="Three-letter ISO currency code for the location (e.g. 'INR', 'USD', 'GBP').",
    )


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the jobs API."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="2-4 job title search queries ordered from closest match to adjacent variants.",
    )
    location: str = Field(..., description="Location string to pass to the jobs API.")
    country_code: str = Field(
        default="us",
        description="Two-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', 'sg', etc.).",
    )
    date_days: int = Field(default=30, ge=1, le=90, description="Lookback window in days.")
    target_postings: int = Field(default=40, ge=10, le=250, description="Target number of postings to gather.")
    rationale: str = Field(default="", description="Short explanation of the search strategy.")


class JobPosting(BaseModel):
    """Canonical normalized job posting fetched from the jobs API."""

    posting_id: str
    title: str
    company: str
    location: str
    description: str
    created_at: str | None = None
    days_old: int | None = None
    salary_min_raw: float | None = None
    salary_max_raw: float | None = None
    salary_is_predicted: bool = False
    salary_currency: str = "USD"
    # Normalized annual salary in target currency
    salary_min_annual: float | None = None
    salary_max_annual: float | None = None
    salary_mid_annual: float | None = None
    salary_period_detected: Literal["annual", "monthly", "hourly", "unknown"] = "unknown"
    redirect_url: str | None = None
    category: str | None = None
    contract_time: str | None = None
    source_query: str | None = None
    fx_converted: bool = False
    is_relevant_candidate: bool = True


class BatchPostingExtraction(BaseModel):
    """Per-posting skill and relevance extraction returned by a batch worker."""

    posting_id: str
    is_relevant: bool = Field(
        description="True if this posting genuinely matches the requested role/discipline."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct canonical skills/tools mentioned in this posting (deduplicated within the posting).",
    )


class BatchAnalysisResult(BaseModel):
    """Structured output from a single parallel Send batch worker."""

    batch_index: int = 0
    postings_evaluated: int = 0
    extractions: list[BatchPostingExtraction] = Field(default_factory=list)
    notable_themes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    """Aggregated skill count across unique postings."""

    skill: str
    posting_count: int
    share_pct: float


class EmployerCount(BaseModel):
    """Top hiring employer count."""

    company: str
    posting_count: int


class CompensationStats(BaseModel):
    """Deterministic compensation statistics in a single currency & annual period."""

    currency: str
    period: Literal["annual"] = "annual"
    disclosed_count: int
    total_relevant: int
    disclosure_rate_pct: float
    min_salary: float | None = None
    p25_salary: float | None = None
    median_salary: float | None = None
    p75_salary: float | None = None
    max_salary: float | None = None
    predicted_excluded_count: int = 0
    outliers_excluded_count: int = 0


class DemandStats(BaseModel):
    """Deterministic demand and recency metrics."""

    relevant_postings: int
    total_fetched_unique: int
    market_total_available: int | None = None
    irrelevant_removed_count: int = 0
    irrelevant_examples: list[str] = Field(default_factory=list)
    posted_last_7_days: int
    posted_last_14_days: int
    posted_last_30_days: int
    unknown_date_count: int
    top_employers: list[EmployerCount] = Field(default_factory=list)


class MergedAnalysis(BaseModel):
    """Combined deterministic metrics + LLM-extracted skill consensus across all batches."""

    demand: DemandStats
    compensation: CompensationStats
    top_skills: list[SkillCount] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    relevant_posting_ids: list[str] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """Individual evidence-backed insight with confidence tag and posting count."""

    dimension: Literal["demand", "compensation", "skills", "market_dynamics"]
    finding: str = Field(..., description="Specific, concrete insight grounded in the computed metrics.")
    confidence: ConfidenceLevel
    evidence_count: int = Field(..., ge=0, description="Exact number of postings supporting this finding.")
    caveat: str | None = Field(default=None, description="Caveat when confidence is Medium or Low.")


class BriefRecommendations(BaseModel):
    """Actionable client recommendations."""

    suggested_job_title: str
    salary_band: str = Field(..., description="Recommended band in single currency and annual period.")
    top_skills_to_lead_with: list[str] = Field(..., min_length=1, max_length=8)
    positioning_tip: str = Field(..., description="One concise tip on how to make the job ad stand out.")


class HiringOutlook(BaseModel):
    """Exactly one outlook per brief with a one-line reason."""

    rating: HiringOutlookRating
    reason: str = Field(..., description="One-line justification grounded in demand, pay disclosure, and competition.")


class RunNotes(BaseModel):
    """Full audit trail for transparency and debugging."""

    run_timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    raw_postings_fetched: int = 0
    duplicates_removed: int = 0
    irrelevant_removed: int = 0
    irrelevant_examples: list[str] = Field(default_factory=list)
    market_total_available: int | None = None
    postings_analysed: int = 0
    retries_performed: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    confidence_thresholds_used: str = (
        "Demand/Market: High >=25, Medium 10-24, Low <10; "
        "Compensation: High >=20 disclosed, Medium 8-19 disclosed, Low <8 disclosed; "
        "Skills (snippet lower bound): capped at Medium (>=10), Low <10."
    )
    assumptions: list[str] = Field(default_factory=list)
    api_warnings: list[str] = Field(default_factory=list)


class MarketBriefOutput(BaseModel):
    """Structured LLM-synthesized section of the brief."""

    summary: str = Field(..., description="2-3 crisp sentences summarizing the market for this role and location.")
    insights: list[MarketInsight] = Field(..., min_length=3, max_length=7)
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    """Complete Market Brief deliverable (JSON + Markdown source)."""

    role: str
    location: str
    currency: str
    summary: str
    insights: list[MarketInsight]
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    metrics: MergedAnalysis
    run_notes: RunNotes
