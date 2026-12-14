"""Render a MarketBrief Pydantic model into clean, client-ready Markdown."""

from __future__ import annotations

from backend.scout.analytics import format_currency
from backend.scout.schemas import MarketBrief


def _format_comp_snapshot(brief: MarketBrief) -> str:
    c = brief.metrics.compensation
    if c.disclosed_count >= 4:
        return (
            f"Median {format_currency(c.median_salary, c.currency)} | "
            f"Middle 50%: {format_currency(c.p25_salary, c.currency)} – {format_currency(c.p75_salary, c.currency)}"
        )
    if c.disclosed_count >= 2:
        return (
            f"Median {format_currency(c.median_salary, c.currency)} | "
            f"Range ({c.disclosed_count} disclosed): {format_currency(c.min_salary, c.currency)} – {format_currency(c.max_salary, c.currency)}"
        )
    if c.disclosed_count == 1:
        return f"Single disclosed salary: {format_currency(c.median_salary, c.currency)}"
    return "Not disclosed in fetched postings"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Format a structured MarketBrief into readable client-ready Markdown."""
    d = brief.metrics.demand
    c = brief.metrics.compensation
    r = brief.recommendations
    n = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} ({brief.location})",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.reason}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Key Market Insights",
    ]

    for ins in brief.insights:
        badge = f"**[{ins.confidence} Confidence | {ins.evidence_count} postings]**"
        caveat_txt = f" *(Caveat: {ins.caveat})*" if ins.caveat else ""
        lines.append(f"- **{ins.dimension.replace('_', ' ').title()}** {badge}: {ins.finding}{caveat_txt}")

    market_line = (
        f" (out of ~{d.market_total_available:,} total live openings on Adzuna)"
        if d.market_total_available
        else ""
    )

    lines.extend([
        "",
        "## Evidence Snapshot",
        f"- **Relevant sample analysed:** {d.relevant_postings} of {d.total_fetched_unique} unique fetched{market_line}",
        f"- **Recency:** {d.posted_last_7_days} in last 7 days · {d.posted_last_14_days} in last 14 days · {d.posted_last_30_days} in last 30 days",
        f"- **Pay disclosure:** {c.disclosed_count}/{c.total_relevant} postings ({c.disclosure_rate_pct}%)",
        f"- **Compensation ({c.currency}, annual):** {_format_comp_snapshot(brief)}",
    ])

    if d.top_employers:
        emp_str = ", ".join(f"{e.company} ({e.posting_count})" for e in d.top_employers)
        lines.append(f"- **Top hiring employers (in sample):** {emp_str}")

    if brief.metrics.top_skills:
        skill_str = ", ".join(
            f"{s.skill} (≥{s.posting_count}/{d.relevant_postings}, ≥{s.share_pct}%)"
            for s in brief.metrics.top_skills[:8]
        )
        lines.append(f"- **Top requested skills/certifications (lower bound from snippets):** {skill_str}")

    lines.extend([
        "",
        "## Recommendations for Job Description & Campaign",
        f"- **Suggested Job Title:** {r.suggested_job_title}",
        f"- **Target Salary Band:** {r.salary_band}",
        f"- **Lead Skills:** {', '.join(r.top_skills_to_lead_with)}",
        f"- **Positioning Tip:** {r.positioning_tip}",
        "",
        "## Run Notes & Audit Trail",
        f"- **Run timestamp (UTC):** {n.run_timestamp_utc}",
        f"- **Postings fetched / duplicates / irrelevant filtered / analysed:** {n.raw_postings_fetched} fetched / {n.duplicates_removed} duplicates / {n.irrelevant_removed} irrelevant / {n.postings_analysed} analysed",
        f"- **Search retries performed:** {n.retries_performed}",
        f"- **Confidence thresholds:** {n.confidence_thresholds_used}",
    ])

    if n.irrelevant_examples:
        lines.append(f"- **Filtered off-target examples:** {', '.join(n.irrelevant_examples)}")

    if n.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for idx, q in enumerate(n.questions_asked):
            ans = n.answers_given[idx] if idx < len(n.answers_given) else "(no answer provided)"
            lines.append(f"  - Q: {q} → A: {ans}")
    else:
        lines.append("- **Clarifying Q&A:** None (request was already specific)")

    if n.broadening_steps:
        lines.append(f"- **Broadening steps:** {'; '.join(n.broadening_steps)}")

    if n.assumptions:
        lines.append("- **Assumptions:**")
        for a in n.assumptions:
            lines.append(f"  - {a}")

    if n.api_warnings:
        lines.append(
            f"- **Technical notes:** {len(n.api_warnings)} transient API/LLM warning(s) occurred during collection (details preserved in JSON run_notes)."
        )

    lines.append("")
    return "\n".join(lines)
