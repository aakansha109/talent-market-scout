"""Systematic evaluation suite for routing accuracy, grounding, and anti-hallucination invariants.

Supports two modes:
- Offline deterministic evals (default): tests grounding invariants, skill canonicalization,
  and heuristic routing without consuming LLM quota.
- Live Gemini evals (`--live`): tests real Gemini clarity routing against `evals/golden_cases.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage

from backend.scout.analytics import (
    build_deterministic_fallback_brief,
    enforce_grounding_on_brief,
    merge_batch_analyses,
)
from backend.scout.graph import _heuristic_clarity_fallback
from backend.scout.llm import invoke_structured_with_fallback
from backend.scout.prompts import CLARITY_SYSTEM_PROMPT
from backend.scout.schemas import (
    BatchAnalysisResult,
    BatchPostingExtraction,
    BriefRecommendations,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketBriefOutput,
    MarketInsight,
    RunNotes,
)

GOLDEN_PATH = Path(__file__).parent / "golden_cases.json"


def check_brief_grounding_invariants(brief: MarketBrief) -> list[str]:
    """Verify every number and confidence tag in MarketBrief traces back to MergedAnalysis."""
    failures: list[str] = []
    rel = brief.metrics.demand.relevant_postings
    disclosed = brief.metrics.compensation.disclosed_count

    for idx, ins in enumerate(brief.insights):
        if ins.dimension == "compensation":
            if ins.evidence_count > disclosed:
                failures.append(f"Insight[{idx}] compensation evidence_count ({ins.evidence_count}) > disclosed ({disclosed}).")
        else:
            if ins.evidence_count > rel:
                failures.append(f"Insight[{idx}] evidence_count ({ins.evidence_count}) > relevant_postings ({rel}).")
        if ins.confidence in {"Medium", "Low"} and not ins.caveat:
            failures.append(f"Insight[{idx}] has {ins.confidence} confidence without a caveat.")

    if brief.run_notes.postings_analysed != rel:
        failures.append(f"run_notes.postings_analysed ({brief.run_notes.postings_analysed}) != relevant ({rel}).")

    # Verify deterministic salary_band reflects disclosed_count
    if disclosed == 0 and "Insufficient disclosed pay data" not in brief.recommendations.salary_band:
        failures.append("salary_band must state insufficient pay data when disclosed_count == 0.")

    return failures


def run_offline_evals() -> tuple[int, int]:
    """Run deterministic routing + anti-hallucination grounding evals."""
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    passed = 0
    total = 0

    for case in cases:
        total += 1
        req = HiringRequest(role=case["role"], location=case["location"])
        res = _heuristic_clarity_fallback(req)
        if res.is_clear == (not case["expected_clarify"]):
            passed += 1
        else:
            print(f"[FAIL routing] {case['id']}: got is_clear={res.is_clear}, expected {not case['expected_clarify']}")

    # Grounding & anti-hallucination stress test: LLM attempts to exaggerate counts & confidence
    total += 1
    postings = [
        JobPosting(
            posting_id=f"p{i}",
            title="Data Analyst",
            company=f"Co{i}",
            location="Bangalore",
            description="SQL Python",
            salary_mid_annual=900000.0 if i < 2 else None,
        )
        for i in range(6)
    ]
    batch = BatchAnalysisResult(
        batch_index=0,
        postings_evaluated=6,
        extractions=[BatchPostingExtraction(posting_id=f"p{i}", is_relevant=True, skills=["SQL", "Postgres"]) for i in range(6)],
    )
    merged = merge_batch_analyses(postings, [batch], target_currency="INR")
    exaggerated = MarketBriefOutput(
        summary="Test brief.",
        insights=[
            MarketInsight(dimension="demand", finding="Demand.", confidence="High", evidence_count=500),
            MarketInsight(dimension="compensation", finding="Pay.", confidence="High", evidence_count=200),
            MarketInsight(dimension="skills", finding="Skills.", confidence="High", evidence_count=6),
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 900,000/yr",
            top_skills_to_lead_with=["SQL"],
            positioning_tip="Clear title.",
        ),
        hiring_outlook=HiringOutlook(rating="Hard to fill", reason="Small sample."),
    )
    grounded = enforce_grounding_on_brief(
        exaggerated, "Data Analyst", "Bangalore", merged, RunNotes(postings_analysed=6)
    )
    errs = check_brief_grounding_invariants(grounded)
    if not errs:
        passed += 1
    else:
        print(f"[FAIL grounding] {errs}")

    # Zero-posting resilience eval
    total += 1
    empty_merged = merge_batch_analyses([], [], target_currency="USD")
    empty_brief = build_deterministic_fallback_brief("Quantum Poet", "Smallville", empty_merged, RunNotes())
    errs_empty = check_brief_grounding_invariants(empty_brief)
    if not errs_empty and empty_brief.insights[0].confidence == "Low":
        passed += 1
    else:
        print(f"[FAIL zero-postings] {errs_empty}")

    return passed, total


def run_live_gemini_evals() -> tuple[int, int]:
    """Run live Gemini clarity-routing evaluation against golden_cases.json."""
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        req = HiringRequest(role=case["role"], location=case["location"])
        msgs = [
            SystemMessage(content=CLARITY_SYSTEM_PROMPT),
            HumanMessage(content=f"Evaluate this hiring request:\n{req.model_dump_json(indent=2)}"),
        ]
        res, _ = invoke_structured_with_fallback(ClarityAssessment, msgs, primary_tier="fast")
        ok = (
            res.is_clear == (not case["expected_clarify"])
            and res.inferred_country_code.lower() == case["expected_country"]
        )
        if ok:
            passed += 1
        else:
            print(f"[FAIL live] {case['id']}: got {res.model_dump()}")
    return passed, len(cases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Talent Market Scout evals.")
    parser.add_argument("--live", action="store_true", help="Also run live Gemini API routing evals.")
    args = parser.parse_args()

    off_pass, off_tot = run_offline_evals()
    print(f"Offline Evals: {off_pass}/{off_tot} passed")

    live_fail = 0
    if args.live:
        live_pass, live_tot = run_live_gemini_evals()
        print(f"Live Gemini Routing Evals: {live_pass}/{live_tot} passed")
        live_fail = live_tot - live_pass

    if off_pass != off_tot or live_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
