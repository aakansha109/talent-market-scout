"""Unit tests for salary normalization, deduplication, skill merging, and grounding."""

from backend.scout.analytics import (
    canonicalize_skill,
    compute_confidence,
    enforce_grounding_on_brief,
    merge_batch_analyses,
)
from backend.scout.schemas import (
    BatchAnalysisResult,
    BatchPostingExtraction,
    BriefRecommendations,
    HiringOutlook,
    JobPosting,
    MarketBriefOutput,
    MarketInsight,
    RunNotes,
)
from backend.scout.tools import deduplicate_postings, normalize_salary_to_annual


def test_salary_normalization_hourly_monthly_annual() -> None:
    smin, smax, mid, period, fx = normalize_salary_to_annual(50, 60, "USD", "USD", title="Data Analyst ($50-$60/hr)")
    assert period == "hourly"
    assert not fx
    assert smin == 50 * 2080
    assert smax == 60 * 2080
    assert mid == 55 * 2080

    _, _, mid_mo, period_mo, _ = normalize_salary_to_annual(5000, 7000, "USD", "USD", description="Paid per month")
    assert period_mo == "monthly"
    assert mid_mo == 6000 * 12

    _, _, mid_inr, period_inr, fx_inr = normalize_salary_to_annual(1200000, 1600000, "INR", "INR")
    assert period_inr == "annual"
    assert not fx_inr
    assert mid_inr == 1400000.0


def test_deduplicate_postings_removes_id_and_fingerprint_duplicates() -> None:
    p1 = JobPosting(posting_id="1", title="Data Analyst", company="Acme Corp", location="Bangalore", description="SQL")
    p2 = JobPosting(posting_id="1", title="Data Analyst", company="Acme Corp", location="Bangalore", description="SQL")
    p3 = JobPosting(posting_id="2", title="data  analyst", company="acme corp", location="bangalore", description="Dup")
    p4 = JobPosting(posting_id="3", title="Senior Data Analyst", company="Acme Corp", location="Bangalore", description="Unique")

    unique, removed = deduplicate_postings([p1, p2, p3, p4])
    assert len(unique) == 2
    assert removed == 2


def test_merge_batch_analyses_counts_skill_once_per_posting_and_computes_iqr() -> None:
    postings = [
        JobPosting(
            posting_id=f"p{i}",
            title="Data Analyst",
            company=f"Company {i % 3}",
            location="Bangalore",
            description="SQL Postgres",
            days_old=i,
            salary_mid_annual=float((i + 1) * 100000),
            salary_is_predicted=False,
        )
        for i in range(1, 11)
    ]
    # Add one ML-predicted salary that should be excluded from employer-disclosed median/IQR
    postings.append(
        JobPosting(
            posting_id="p_pred",
            title="Data Analyst",
            company="Company 0",
            location="Bangalore",
            description="SQL",
            days_old=2,
            salary_mid_annual=9999999.0,
            salary_is_predicted=True,
        )
    )

    b1 = BatchAnalysisResult(
        batch_index=0,
        postings_evaluated=6,
        extractions=[
            BatchPostingExtraction(posting_id="p1", is_relevant=True, skills=["Postgres", "PostgreSQL", "SQL"]),
            BatchPostingExtraction(posting_id="p2", is_relevant=True, skills=["PowerBI", "SQL"]),
            BatchPostingExtraction(posting_id="p3", is_relevant=True, skills=["Power BI", "Py"]),
            BatchPostingExtraction(posting_id="p4", is_relevant=False, skills=["Java"]),
        ],
    )
    b2 = BatchAnalysisResult(
        batch_index=1,
        postings_evaluated=5,
        extractions=[
            BatchPostingExtraction(posting_id="p_pred", is_relevant=True, skills=["PostgreSQL"]),
        ],
    )

    merged = merge_batch_analyses(postings, [b1, b2], target_currency="INR")
    assert merged.demand.relevant_postings == 10  # p4 excluded
    assert merged.compensation.disclosed_count == 9  # p4 irrelevant, p_pred predicted
    assert merged.compensation.predicted_excluded_count == 1
    assert merged.compensation.median_salary == 700000.0  # sorted [200k,300k,400k,600k,700k,800k,900k,1000k,1100k] -> 700k

    skill_counts = {s.skill: s.posting_count for s in merged.top_skills}
    # p1 had both Postgres and PostgreSQL -> counted ONCE for p1 + ONCE for p_pred = 2
    assert skill_counts["PostgreSQL"] == 2
    assert skill_counts["Power BI"] == 2
    assert skill_counts["Python"] == 1
    assert canonicalize_skill("postgres") == "PostgreSQL"


def test_confidence_and_grounding_clamp() -> None:
    assert compute_confidence(30) == "High"
    assert compute_confidence(15) == "Medium"
    assert compute_confidence(5) == "Low"
    assert compute_confidence(20, is_compensation=True) == "High"
    assert compute_confidence(10, is_compensation=True) == "Medium"
    assert compute_confidence(5, is_compensation=True) == "Low"
    assert compute_confidence(30, is_skills=True) == "Medium"  # skills capped at Medium due to snippet truncation
    assert compute_confidence(4, is_skills=True) == "Low"

    postings = [
        JobPosting(posting_id="1", title="Analyst", company="Co", location="BLR", description="SQL", salary_mid_annual=800000.0)
    ]
    batch = BatchAnalysisResult(
        batch_index=0,
        postings_evaluated=1,
        extractions=[
            BatchPostingExtraction(
                posting_id="1",
                is_relevant=True,
                skills=["SQL", "Data Analytics", "Data Analyst", "AI"],
            )
        ],
    )
    merged = merge_batch_analyses(postings, [batch], target_currency="INR", target_role="Data Analyst")
    # Stoplist & role-echo skills removed
    assert [s.skill for s in merged.top_skills] == ["SQL"]

    llm_out = MarketBriefOutput(
        summary="There are 999 openings in the city.",  # Ungrounded number 999
        insights=[
            MarketInsight(dimension="demand", finding="Only 1 posting.", confidence="High", evidence_count=999),
            MarketInsight(dimension="compensation", finding="1 salary.", confidence="High", evidence_count=50),
            MarketInsight(dimension="skills", finding="SQL.", confidence="High", evidence_count=1),
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000/yr",
            top_skills_to_lead_with=["SQL", "Data Analytics"],
            positioning_tip="Keep it clear.",
        ),
        hiring_outlook=HiringOutlook(rating="Hard to fill", reason="Thin evidence."),
    )
    grounded = enforce_grounding_on_brief(llm_out, "Data Analyst", "Bangalore", merged, RunNotes())
    for ins in grounded.insights:
        assert ins.confidence == compute_confidence(
            ins.evidence_count,
            is_compensation=(ins.dimension == "compensation"),
            is_skills=(ins.dimension == "skills"),
        )
    assert grounded.insights[0].evidence_count == 1
    assert grounded.insights[1].evidence_count == 1
    assert grounded.insights[2].confidence == "Low"
    assert grounded.recommendations.top_skills_to_lead_with == ["SQL"]
    assert "999" not in grounded.summary
    assert "single disclosed posting" in grounded.recommendations.salary_band


def test_canonicalize_skill_case_insensitivity_and_non_tech_certifications() -> None:
    assert canonicalize_skill("pandas") == "Pandas"
    assert canonicalize_skill("Pandas") == "Pandas"
    assert canonicalize_skill("PyTorch") == "PyTorch"
    assert canonicalize_skill("bls") == "BLS"
    assert canonicalize_skill("rn") == "RN"
    assert canonicalize_skill("Data Analytics") == ""

    postings = [JobPosting(posting_id="1", title="Analyst", company="Co", location="BLR", description="SQL")]
    merged = merge_batch_analyses(postings, [], target_currency="INR", target_role="Analyst")
    llm_out = MarketBriefOutput(
        summary="Test.",
        insights=[
            MarketInsight(dimension="demand", finding="Zero evidence insight.", confidence="High", evidence_count=0),
            MarketInsight(dimension="compensation", finding="None.", confidence="High", evidence_count=0),
            MarketInsight(dimension="skills", finding="SQL.", confidence="High", evidence_count=1),
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Analyst",
            salary_band="ignored",
            top_skills_to_lead_with=["SQL"],
            positioning_tip="Clear.",
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="Thin."),
    )
    grounded = enforce_grounding_on_brief(llm_out, "Analyst", "BLR", merged, RunNotes())
    assert grounded.insights[2].evidence_count == 0
