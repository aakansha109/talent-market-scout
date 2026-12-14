"""Deterministic market analytics, skill canonicalization, confidence tags, and grounding checks."""

from __future__ import annotations

import statistics
from collections import Counter

from backend.scout.schemas import (
    BatchAnalysisResult,
    BriefRecommendations,
    CompensationStats,
    ConfidenceLevel,
    DemandStats,
    EmployerCount,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketBriefOutput,
    MarketInsight,
    MergedAnalysis,
    RunNotes,
    SkillCount,
)
from backend.scout.tools import convert_currency

# Canonical skill alias map to guarantee variant merging even across batches
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "SQL Server",
    "t-sql": "SQL Server",
    "sql": "SQL",
    "nosql": "NoSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python 3": "Python",
    "python3": "Python",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "tableau": "Tableau",
    "looker": "Looker",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "genai": "Generative AI / LLMs",
    "generative ai": "Generative AI / LLMs",
    "llm": "Generative AI / LLMs",
    "llms": "Generative AI / LLMs",
    "large language models": "Generative AI / LLMs",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "etl": "ETL / Data Pipelines",
    "elt": "ETL / Data Pipelines",
}


UPPERCASE_ACRONYMS: set[str] = {
    "SQL", "AWS", "GCP", "ETL", "ELT", "API", "BI", "ML", "AI", "NLP",
    "UI", "UX", "SAS", "PE", "EPC", "GIS", "CAD", "BIM", "QA", "IT", "HR", "R",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize common skill spelling variants and casing into a canonical label."""
    cleaned = " ".join(raw_skill.strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    if cleaned.upper() in UPPERCASE_ACRONYMS:
        return cleaned.upper()
    # Normalize all-lowercase tokens (e.g. "pandas" -> "Pandas") while preserving mixed-case brands (e.g. "AutoCAD", "PyTorch")
    words = [w if any(c.isupper() for c in w) else w.capitalize() for w in cleaned.split()]
    return " ".join(words)


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * pct
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


def compute_confidence(
    posting_count: int,
    is_compensation: bool = False,
    disclosed_count: int = 0,
) -> ConfidenceLevel:
    """Explicit, justified confidence thresholds for every brief insight."""
    if is_compensation:
        if posting_count >= 25 and disclosed_count >= 5:
            return "High"
        if posting_count >= 10 and disclosed_count >= 3:
            return "Medium"
        return "Low"
    if posting_count >= 25:
        return "High"
    if posting_count >= 10:
        return "Medium"
    return "Low"


def _is_sane_annual_salary(amount: float, currency: str) -> bool:
    """Reject obvious period-misclassification outliers (<$1.5k/yr or >$2.5M/yr USD equivalent)."""
    usd_val, _ = convert_currency(amount, currency, "USD")
    return 1500.0 <= usd_val <= 2_500_000.0


def merge_batch_analyses(
    postings: list[JobPosting],
    batch_analyses: list[BatchAnalysisResult],
    target_currency: str,
) -> MergedAnalysis:
    """Merge parallel Send batch extractions with deterministic compensation & demand calculations."""
    posting_map: dict[str, JobPosting] = {p.posting_id: p for p in postings}

    # Determine relevant posting IDs from LLM batch extraction.
    # If batch extraction missed a posting ID, default to including it so nothing silently vanishes.
    relevance_map: dict[str, bool] = {}
    skill_counter: Counter[str] = Counter()
    themes: list[str] = []

    for batch in batch_analyses:
        themes.extend(batch.notable_themes)
        for ext in batch.extractions:
            if ext.posting_id not in posting_map:
                continue
            relevance_map[ext.posting_id] = ext.is_relevant
            if ext.is_relevant:
                # Count each canonical skill AT MOST ONCE per posting
                unique_skills = {
                    canonicalize_skill(s)
                    for s in ext.skills
                    if canonicalize_skill(s)
                }
                for sk in unique_skills:
                    skill_counter[sk] += 1

    relevant_postings = [
        p for p in postings if relevance_map.get(p.posting_id, True)
    ]
    # Fallback: if LLM marked everything irrelevant on a tiny sample, keep all fetched postings
    if not relevant_postings and postings:
        relevant_postings = list(postings)

    relevant_ids = [p.posting_id for p in relevant_postings]
    total_rel = len(relevant_postings)

    # Demand & recency
    last_7 = sum(1 for p in relevant_postings if p.days_old is not None and p.days_old <= 7)
    last_14 = sum(1 for p in relevant_postings if p.days_old is not None and p.days_old <= 14)
    last_30 = sum(1 for p in relevant_postings if p.days_old is not None and p.days_old <= 30)
    unknown_date = sum(1 for p in relevant_postings if p.days_old is None)

    employer_counter = Counter(
        p.company for p in relevant_postings
        if p.company and p.company.lower() != "undisclosed employer"
    )
    top_employers = [
        EmployerCount(company=comp, posting_count=cnt)
        for comp, cnt in employer_counter.most_common(5)
    ]

    demand = DemandStats(
        relevant_postings=total_rel,
        total_fetched_unique=len(postings),
        posted_last_7_days=last_7,
        posted_last_14_days=last_14,
        posted_last_30_days=last_30,
        unknown_date_count=unknown_date,
        top_employers=top_employers,
    )

    # Deterministic compensation (prefer actual disclosed salaries over Adzuna ML-predicted ones)
    non_predicted = [
        p for p in relevant_postings
        if p.salary_mid_annual is not None and not p.salary_is_predicted
    ]
    actual_mids = [
        p.salary_mid_annual
        for p in non_predicted
        if p.salary_mid_annual is not None and _is_sane_annual_salary(p.salary_mid_annual, target_currency)
    ]
    outliers_excluded = len(non_predicted) - len(actual_mids)
    predicted_count = sum(
        1 for p in relevant_postings if p.salary_mid_annual is not None and p.salary_is_predicted
    )

    sorted_mids = sorted(actual_mids)
    disclosed_count = len(sorted_mids)
    disclosure_rate = round((disclosed_count / total_rel) * 100.0, 1) if total_rel > 0 else 0.0

    if sorted_mids:
        comp = CompensationStats(
            currency=target_currency.upper(),
            disclosed_count=disclosed_count,
            total_relevant=total_rel,
            disclosure_rate_pct=disclosure_rate,
            min_salary=round(sorted_mids[0], 2),
            p25_salary=round(percentile(sorted_mids, 0.25), 2),
            median_salary=round(statistics.median(sorted_mids), 2),
            p75_salary=round(percentile(sorted_mids, 0.75), 2),
            max_salary=round(sorted_mids[-1], 2),
            predicted_excluded_count=predicted_count,
            outliers_excluded_count=outliers_excluded,
        )
    else:
        comp = CompensationStats(
            currency=target_currency.upper(),
            disclosed_count=0,
            total_relevant=total_rel,
            disclosure_rate_pct=0.0,
            predicted_excluded_count=predicted_count,
            outliers_excluded_count=outliers_excluded,
        )

    top_skills = [
        SkillCount(
            skill=sk,
            posting_count=cnt,
            share_pct=round((cnt / total_rel) * 100.0, 1) if total_rel > 0 else 0.0,
        )
        for sk, cnt in skill_counter.most_common(12)
    ]

    dedup_themes: list[str] = []
    seen_themes: set[str] = set()
    for t in themes:
        clean_t = t.strip()
        if clean_t and clean_t.lower() not in seen_themes:
            seen_themes.add(clean_t.lower())
            dedup_themes.append(clean_t)

    return MergedAnalysis(
        demand=demand,
        compensation=comp,
        top_skills=top_skills,
        themes=dedup_themes[:6],
        relevant_posting_ids=relevant_ids,
    )


def format_currency(amount: float | None, currency: str) -> str:
    """Format annual salary cleanly for human reading."""
    if amount is None:
        return "N/A"
    cur = currency.upper()
    if cur == "INR":
        lakhs = amount / 100000.0
        return f"INR {amount:,.0f}/yr ({lakhs:.1f} LPA)"
    symbol_map = {"USD": "$", "GBP": "£", "EUR": "€", "CAD": "CA$", "AUD": "A$", "SGD": "S$"}
    sym = symbol_map.get(cur, f"{cur} ")
    return f"{sym}{amount:,.0f}/yr"


def build_deterministic_salary_band(comp: CompensationStats) -> str:
    """Build target salary band strictly from deterministic compensation stats."""
    if comp.disclosed_count >= 4 and comp.p25_salary and comp.p75_salary:
        return f"{format_currency(comp.p25_salary, comp.currency)} - {format_currency(comp.p75_salary, comp.currency)} (middle 50%)"
    if comp.disclosed_count >= 2 and comp.min_salary and comp.max_salary:
        return (
            f"{format_currency(comp.min_salary, comp.currency)} - {format_currency(comp.max_salary, comp.currency)} "
            f"(range across {comp.disclosed_count} disclosed postings)"
        )
    if comp.disclosed_count == 1 and comp.median_salary:
        return f"{format_currency(comp.median_salary, comp.currency)} (single disclosed posting)"
    return f"Insufficient disclosed pay data in {comp.currency} ({comp.disclosed_count} disclosed)"


def build_deterministic_fallback_brief(
    role: str,
    location: str,
    merged: MergedAnalysis,
    run_notes: RunNotes,
) -> MarketBrief:
    """Deterministic fallback brief when LLM synthesis fails or 0 postings are returned."""
    d = merged.demand
    c = merged.compensation
    skills_list = [s.skill for s in merged.top_skills[:5]] or [role]
    overall_conf = compute_confidence(d.relevant_postings)
    pay_conf = compute_confidence(d.relevant_postings, is_compensation=True, disclosed_count=c.disclosed_count)
    salary_band = build_deterministic_salary_band(c)

    if d.relevant_postings == 0:
        summary = (
            f"No active postings matched '{role}' in {location} across the search attempts. "
            "Market metrics could not be verified from live listings, so findings are directional only."
        )
        outlook = HiringOutlook(
            rating="Hard to fill",
            reason="Zero matching live postings found after broadening; niche role/location or API constraint.",
        )
    else:
        pay_summary = (
            f"Pay transparency is {c.disclosure_rate_pct}% ({c.disclosed_count} of {d.relevant_postings} postings), "
            f"with a median annual compensation of {format_currency(c.median_salary, c.currency)}."
            if c.disclosed_count > 0
            else f"None of the {d.relevant_postings} postings disclosed non-predicted pay."
        )
        summary = (
            f"Found {d.relevant_postings} relevant active postings for {role} in {location}, "
            f"with {d.posted_last_14_days} posted in the last 14 days. {pay_summary}"
        )
        if d.relevant_postings >= 25 and c.disclosure_rate_pct < 35:
            outlook = HiringOutlook(
                rating="Competitive",
                reason=f"{d.relevant_postings} active openings with low ({c.disclosure_rate_pct}%) pay disclosure means strong competition for proven talent.",
            )
        elif d.relevant_postings < 10:
            outlook = HiringOutlook(
                rating="Competitive",
                reason=f"Low posting volume ({d.relevant_postings} postings) indicates a narrow or low-volume sample; treat competitiveness as directional.",
            )
        else:
            outlook = HiringOutlook(
                rating="Favourable",
                reason=f"Steady demand ({d.relevant_postings} postings) with balanced employer competition.",
            )

    comp_finding = (
        f"{c.disclosed_count} of {d.relevant_postings} postings ({c.disclosure_rate_pct}%) disclose salary; "
        f"median is {format_currency(c.median_salary, c.currency)}."
        if c.disclosed_count > 0
        else f"Pay was not disclosed in the {d.relevant_postings} fetched postings."
    )

    insights = [
        MarketInsight(
            dimension="demand",
            finding=f"{d.relevant_postings} relevant postings found ({d.posted_last_7_days} posted within 7 days, {d.posted_last_30_days} within 30 days).",
            confidence=overall_conf,
            evidence_count=d.relevant_postings,
            caveat=None if overall_conf == "High" else f"Based on {d.relevant_postings} postings; treat volume as directional.",
        ),
        MarketInsight(
            dimension="compensation",
            finding=comp_finding,
            confidence=pay_conf,
            evidence_count=c.disclosed_count,
            caveat=None if pay_conf == "High" else f"Only {c.disclosed_count} postings disclosed non-predicted pay.",
        ),
        MarketInsight(
            dimension="skills",
            finding=(
                f"Top requested skills: {', '.join(f'{s.skill} ({s.posting_count})' for s in merged.top_skills[:5])}."
                if merged.top_skills
                else "Insufficient posting text to rank specific skills."
            ),
            confidence=overall_conf,
            evidence_count=d.relevant_postings,
            caveat=None if overall_conf == "High" else "Small posting sample for skill ranking.",
        ),
    ]

    return MarketBrief(
        role=role,
        location=location,
        currency=c.currency,
        summary=summary,
        insights=insights,
        recommendations=BriefRecommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            top_skills_to_lead_with=skills_list,
            positioning_tip="Include transparent compensation and lead with the top 3 core technical skills in the opening paragraph.",
        ),
        hiring_outlook=outlook,
        metrics=merged,
        run_notes=run_notes,
    )


def enforce_grounding_on_brief(
    llm_output: MarketBriefOutput,
    role: str,
    location: str,
    merged: MergedAnalysis,
    run_notes: RunNotes,
) -> MarketBrief:
    """Validate and clamp LLM insight counts, confidence, and salary band against `MergedAnalysis`."""
    max_relevant = merged.demand.relevant_postings
    disclosed = merged.compensation.disclosed_count
    validated_insights: list[MarketInsight] = []

    for ins in llm_output.insights:
        if ins.dimension == "compensation":
            expected_conf = compute_confidence(max_relevant, is_compensation=True, disclosed_count=disclosed)
            evidence = min(ins.evidence_count, disclosed) if disclosed > 0 else 0
        else:
            expected_conf = compute_confidence(max_relevant)
            evidence = min(ins.evidence_count, max_relevant) if max_relevant > 0 else 0

        caveat = ins.caveat
        if expected_conf != "High" and not caveat:
            caveat = f"Confidence is {expected_conf} based on {evidence} supporting postings."

        validated_insights.append(
            MarketInsight(
                dimension=ins.dimension,
                finding=ins.finding,
                confidence=expected_conf,
                evidence_count=evidence,
                caveat=caveat,
            )
        )

    grounded_recs = llm_output.recommendations.model_copy(
        update={"salary_band": build_deterministic_salary_band(merged.compensation)}
    )

    return MarketBrief(
        role=role,
        location=location,
        currency=merged.compensation.currency,
        summary=llm_output.summary,
        insights=validated_insights,
        recommendations=grounded_recs,
        hiring_outlook=llm_output.hiring_outlook,
        metrics=merged,
        run_notes=run_notes,
    )
