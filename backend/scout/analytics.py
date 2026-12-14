"""Deterministic market analytics, skill canonicalization, confidence tags, and grounding checks."""

from __future__ import annotations

import re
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
    HiringOutlookRating,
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
    "RN", "BSN", "BLS", "ACLS", "CNA", "LPN", "CPR", "CDL", "OSHA", "CPA", "PMP",
    "HIPAA", "EHR", "PLC", "CNC", "HVAC", "EPA", "EIT",
}

# Stoplist of vague buzzwords / non-actionable categories that should never appear as lead skills
SKILL_STOPLIST: set[str] = {
    "ai",
    "data analytics",
    "analytics",
    "full-stack",
    "full stack",
    "cloud-native",
    "cloud native",
    "backend",
    "frontend",
    "software engineering",
    "software development",
    "engineering",
    "communication",
    "communications",
    "teamwork",
    "team player",
    "problem solving",
    "leadership",
    "management",
    "data",
    "technology",
    "it",
}


def is_role_echo_skill(skill: str, target_role: str) -> bool:
    """Return True if a skill merely echoes the requested role title or is a vague buzzword."""
    sk = " ".join(skill.strip().lower().split())
    if not sk or sk in SKILL_STOPLIST:
        return True
    role_norm = " ".join(target_role.strip().lower().split())
    if not role_norm:
        return False
    return sk == role_norm or sk in role_norm and len(sk.split()) >= 2


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize common skill spelling variants and casing into a canonical label."""
    cleaned = " ".join(raw_skill.strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        canonical = SKILL_ALIASES[lowered]
    elif cleaned.upper() in UPPERCASE_ACRONYMS:
        canonical = cleaned.upper()
    else:
        words = [w if any(c.isupper() for c in w) else w.capitalize() for w in cleaned.split()]
        canonical = " ".join(words)
    if canonical.lower() in SKILL_STOPLIST:
        return ""
    return canonical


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
    evidence_count: int,
    is_compensation: bool = False,
    is_skills: bool = False,
) -> ConfidenceLevel:
    """Compute confidence strictly from each insight's own evidence_count."""
    if is_compensation:
        if evidence_count >= 20:
            return "High"
        if evidence_count >= 8:
            return "Medium"
        return "Low"
    if is_skills:
        # Adzuna descriptions are truncated snippets, so cap skills confidence at Medium
        if evidence_count >= 10:
            return "Medium"
        return "Low"
    if evidence_count >= 25:
        return "High"
    if evidence_count >= 10:
        return "Medium"
    return "Low"


def compute_hiring_outlook_rating(
    merged: MergedAnalysis,
    retries_performed: int = 0,
) -> HiringOutlookRating:
    """Deterministic demand-proxy rubric for Hiring Outlook (no candidate-supply data available)."""
    d = merged.demand
    market_total = d.market_total_available or d.relevant_postings
    if d.relevant_postings == 0 or (retries_performed >= 2 and d.relevant_postings < 5):
        return "Hard to fill"
    if (d.relevant_postings >= 40 or market_total >= 250) and len(d.top_employers) >= 4:
        # High active demand split across multiple competing employers
        top_share = d.top_employers[0].posting_count / max(1, d.relevant_postings)
        if top_share < 0.35 and market_total >= 500:
            return "Hard to fill"
        return "Competitive"
    if d.relevant_postings >= 25 or market_total >= 150:
        return "Competitive"
    return "Favourable"


def _is_sane_annual_salary(amount: float, currency: str) -> bool:
    """Reject obvious period-misclassification outliers (<$1.5k/yr or >$2.5M/yr USD equivalent)."""
    usd_val, _ = convert_currency(amount, currency, "USD")
    return 1500.0 <= usd_val <= 2_500_000.0


def merge_batch_analyses(
    postings: list[JobPosting],
    batch_analyses: list[BatchAnalysisResult],
    target_currency: str,
    target_role: str = "",
    market_total_available: int | None = None,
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
                # Count each non-echo canonical skill AT MOST ONCE per posting
                unique_skills = {
                    canonicalize_skill(s)
                    for s in ext.skills
                    if canonicalize_skill(s) and not is_role_echo_skill(canonicalize_skill(s), target_role)
                }
                for sk in unique_skills:
                    skill_counter[sk] += 1

    relevant_postings = [
        p for p in postings if relevance_map.get(p.posting_id, True)
    ]
    irrelevant_postings = [
        p for p in postings if not relevance_map.get(p.posting_id, True)
    ]
    # Fallback: if LLM marked everything irrelevant on a tiny sample, keep all fetched postings
    if not relevant_postings and postings:
        relevant_postings = list(postings)
        irrelevant_postings = []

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
        market_total_available=market_total_available,
        irrelevant_removed_count=len(irrelevant_postings),
        irrelevant_examples=[p.title for p in irrelevant_postings[:5]],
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
    demand_conf = compute_confidence(d.relevant_postings)
    pay_conf = compute_confidence(c.disclosed_count, is_compensation=True)
    top_skill_count = merged.top_skills[0].posting_count if merged.top_skills else 0
    skills_conf = compute_confidence(top_skill_count, is_skills=True)
    salary_band = build_deterministic_salary_band(c)
    outlook_rating = compute_hiring_outlook_rating(merged, retries_performed=run_notes.retries_performed)

    market_ctx = (
        f" out of {d.market_total_available:,} live openings reported by Adzuna"
        if d.market_total_available and d.market_total_available > d.relevant_postings
        else ""
    )

    if d.relevant_postings == 0:
        summary = (
            f"No active postings matched '{role}' in {location} across the search attempts. "
            "Market metrics could not be verified from live listings, so findings are directional only."
        )
        outlook = HiringOutlook(
            rating=outlook_rating,
            reason="Zero matching live postings found after broadening; niche role/location or API constraint.",
        )
    else:
        pay_summary = (
            f"Pay transparency is {c.disclosure_rate_pct}% ({c.disclosed_count} of {d.relevant_postings} sampled postings), "
            f"with a median annual compensation of {format_currency(c.median_salary, c.currency)}."
            if c.disclosed_count > 0
            else f"None of the {d.relevant_postings} sampled postings disclosed non-predicted pay."
        )
        summary = (
            f"Analysed a sample of {d.relevant_postings} relevant postings for {role} in {location}"
            f"{market_ctx}, with {d.posted_last_14_days} posted in the last 14 days. {pay_summary}"
        )
        if outlook_rating == "Hard to fill":
            reason = f"High overall market volume ({d.market_total_available or d.relevant_postings} openings) split across competing employers."
        elif outlook_rating == "Competitive":
            reason = f"Active hiring across {len(d.top_employers)} top employers with {d.posted_last_14_days} recent postings in the last 14 days."
        else:
            reason = f"Moderate demand ({d.relevant_postings} sampled postings) with balanced employer competition."
        outlook = HiringOutlook(rating=outlook_rating, reason=reason)

    comp_finding = (
        f"{c.disclosed_count} of {d.relevant_postings} sampled postings ({c.disclosure_rate_pct}%) disclose salary; "
        f"median is {format_currency(c.median_salary, c.currency)}."
        if c.disclosed_count > 0
        else f"Pay was not disclosed in the {d.relevant_postings} sampled postings."
    )

    skills_finding = (
        f"Top requested skills/certifications (lower bound from snippets): "
        f"{', '.join(f'{s.skill} (at least {s.posting_count}/{d.relevant_postings}, {s.share_pct}%)' for s in merged.top_skills[:5])}."
        if merged.top_skills
        else "Insufficient posting text in snippets to rank specific skills."
    )

    insights = [
        MarketInsight(
            dimension="demand",
            finding=f"Sampled {d.relevant_postings} relevant postings{market_ctx} ({d.posted_last_7_days} within 7 days, {d.posted_last_30_days} within 30 days).",
            confidence=demand_conf,
            evidence_count=d.relevant_postings,
            caveat=None if demand_conf == "High" else f"Based on {d.relevant_postings} postings; treat volume as directional.",
        ),
        MarketInsight(
            dimension="compensation",
            finding=comp_finding,
            confidence=pay_conf,
            evidence_count=c.disclosed_count,
            caveat=None if pay_conf == "High" else f"Based on {c.disclosed_count} disclosed non-predicted salaries (may skew toward transparent employers).",
        ),
        MarketInsight(
            dimension="skills",
            finding=skills_finding,
            confidence=skills_conf,
            evidence_count=top_skill_count,
            caveat="Extracted from truncated Adzuna snippets; treat skill shares as a lower bound.",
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
            positioning_tip="Include transparent compensation and lead with the top concrete skills or certifications in the opening paragraph.",
        ),
        hiring_outlook=outlook,
        metrics=merged,
        run_notes=run_notes,
    )


def _allowed_metric_numbers(merged: MergedAnalysis) -> set[float]:
    """Collect every exact and naturally rounded number present in `MergedAnalysis`."""
    d = merged.demand
    c = merged.compensation
    nums: set[float] = {
        # Standard calendar windows, percentile references & rubric constants
        0.0, 1.0, 2.0, 3.0, 7.0, 14.0, 25.0, 30.0, 45.0, 50.0, 60.0, 75.0, 90.0, 100.0,
        float(d.relevant_postings),
        float(d.total_fetched_unique),
        float(d.irrelevant_removed_count),
        float(d.posted_last_7_days),
        float(d.posted_last_14_days),
        float(d.posted_last_30_days),
        float(d.unknown_date_count),
        float(len(d.top_employers)),
        float(c.disclosed_count),
        float(c.total_relevant),
        float(c.disclosure_rate_pct),
        float(round(c.disclosure_rate_pct)),
        float(c.predicted_excluded_count),
        float(c.outliers_excluded_count),
    }
    if d.market_total_available is not None:
        nums.add(float(d.market_total_available))
    for emp in d.top_employers:
        nums.add(float(emp.posting_count))
    for sk in merged.top_skills:
        nums.add(float(sk.posting_count))
        nums.add(float(sk.share_pct))
        nums.add(float(round(sk.share_pct)))
    for sal in (c.min_salary, c.p25_salary, c.median_salary, c.p75_salary, c.max_salary):
        if sal is not None:
            nums.add(float(sal))
            nums.add(float(round(sal)))
            nums.add(round(sal / 1000.0, 1))
            nums.add(float(round(sal / 1000.0)))
            nums.add(round(sal / 100000.0, 1))
            nums.add(round(sal / 100000.0, 2))
    return nums


PROSE_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])\d[\d,]*(?:\.\d+)?(?![A-Za-z])")


def find_ungrounded_numbers(text: str, allowed_numbers: set[float]) -> list[str]:
    """Return any numbers in free-text prose that do not trace back to `MergedAnalysis`."""
    bad: list[str] = []
    for raw in PROSE_NUMBER_RE.findall(text):
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if val not in allowed_numbers:
            bad.append(raw)
    return bad


def verify_prose_numbers_grounded(brief: MarketBrief) -> list[str]:
    """Verify every numeric literal in summary, insight findings, and outlook reason traces to metrics."""
    allowed = _allowed_metric_numbers(brief.metrics)
    issues: list[str] = []
    for label, txt in [
        ("summary", brief.summary),
        ("hiring_outlook.reason", brief.hiring_outlook.reason),
        *[(f"insights[{i}].finding", ins.finding) for i, ins in enumerate(brief.insights)],
    ]:
        bad = find_ungrounded_numbers(txt, allowed)
        if bad:
            issues.append(f"{label} contained ungrounded number(s): {', '.join(bad)}")
    return issues


def enforce_grounding_on_brief(
    llm_output: MarketBriefOutput,
    role: str,
    location: str,
    merged: MergedAnalysis,
    run_notes: RunNotes,
) -> MarketBrief:
    """Enforce deterministic evidence_count, confidence, outlook rating, salary_band, and prose number grounding."""
    fallback_brief = build_deterministic_fallback_brief(role, location, merged, run_notes)
    fallback_by_dim = {ins.dimension: ins for ins in fallback_brief.insights}
    allowed = _allowed_metric_numbers(merged)

    max_relevant = merged.demand.relevant_postings
    disclosed = merged.compensation.disclosed_count
    top_skill_count = merged.top_skills[0].posting_count if merged.top_skills else 0
    validated_insights: list[MarketInsight] = []

    for ins in llm_output.insights:
        if ins.dimension == "compensation":
            evidence = disclosed
            expected_conf = compute_confidence(evidence, is_compensation=True)
        elif ins.dimension == "skills":
            evidence = top_skill_count
            expected_conf = compute_confidence(evidence, is_skills=True)
        else:
            evidence = max_relevant
            expected_conf = compute_confidence(evidence)

        finding = ins.finding
        if find_ungrounded_numbers(finding, allowed):
            finding = fallback_by_dim.get(ins.dimension, fallback_brief.insights[0]).finding
            run_notes.api_warnings.append(
                f"Replaced ungrounded numeric claim in {ins.dimension} insight with deterministic text."
            )

        caveat = ins.caveat
        if ins.dimension == "skills" and not caveat:
            caveat = "Extracted from truncated Adzuna snippets; treat skill counts as a lower bound."
        elif expected_conf != "High" and not caveat:
            caveat = f"Confidence is {expected_conf} based on {evidence} supporting postings."

        validated_insights.append(
            MarketInsight(
                dimension=ins.dimension,
                finding=finding,
                confidence=expected_conf,
                evidence_count=evidence,
                caveat=caveat,
            )
        )

    # Filter vague/role-echo lead skills
    cleaned_lead_skills = [
        canonicalize_skill(sk)
        for sk in llm_output.recommendations.top_skills_to_lead_with
        if canonicalize_skill(sk) and not is_role_echo_skill(canonicalize_skill(sk), role)
    ]
    if not cleaned_lead_skills:
        cleaned_lead_skills = fallback_brief.recommendations.top_skills_to_lead_with

    grounded_recs = llm_output.recommendations.model_copy(
        update={
            "salary_band": build_deterministic_salary_band(merged.compensation),
            "top_skills_to_lead_with": cleaned_lead_skills[:6],
        }
    )

    summary = llm_output.summary
    if find_ungrounded_numbers(summary, allowed):
        summary = fallback_brief.summary
        run_notes.api_warnings.append("Replaced ungrounded numeric claim in summary with deterministic text.")

    outlook_rating = compute_hiring_outlook_rating(merged, retries_performed=run_notes.retries_performed)
    outlook_reason = llm_output.hiring_outlook.reason
    if find_ungrounded_numbers(outlook_reason, allowed):
        outlook_reason = fallback_brief.hiring_outlook.reason
        run_notes.api_warnings.append("Replaced ungrounded numeric claim in hiring outlook reason with deterministic text.")

    return MarketBrief(
        role=role,
        location=location,
        currency=merged.compensation.currency,
        summary=summary,
        insights=validated_insights,
        recommendations=grounded_recs,
        hiring_outlook=HiringOutlook(rating=outlook_rating, reason=outlook_reason),
        metrics=merged,
        run_notes=run_notes,
    )
