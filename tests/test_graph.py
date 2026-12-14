"""End-to-end LangGraph StateGraph tests covering HITL interrupts, Send batching, retries, and Store memory."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from backend.scout.graph import ClarifiedRequestPatch, build_scout_graph
from backend.scout.schemas import (
    BatchAnalysisResult,
    BatchPostingExtraction,
    BriefRecommendations,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    MarketBriefOutput,
    MarketInsight,
    SearchPlan,
)


def _make_fake_adzuna_postings(n: int, country: str = "in") -> dict:
    cur = "INR" if country == "in" else "USD"
    items = []
    for i in range(n):
        items.append(
            {
                "posting_id": f"{country}-{i}",
                "title": f"Data Analyst {i}",
                "company": f"Employer {i % 5}",
                "location": "Bangalore" if country == "in" else "Austin, TX",
                "description": "Requires SQL, PostgreSQL, Python, and Tableau.",
                "created_at": "2026-12-10T00:00:00Z",
                "days_old": i % 20,
                "salary_min_raw": 1000000.0 if cur == "INR" else 90000.0,
                "salary_max_raw": 1400000.0 if cur == "INR" else 110000.0,
                "salary_is_predicted": False,
                "salary_currency": cur,
                "salary_min_annual": 1000000.0 if cur == "INR" else 90000.0,
                "salary_max_annual": 1400000.0 if cur == "INR" else 110000.0,
                "salary_mid_annual": 1200000.0 if cur == "INR" else 100000.0,
                "salary_period_detected": "annual",
            }
        )
    return {"ok": True, "error": None, "count": len(items), "results": items}


def _patch_llm_and_tools(monkeypatch, postings_count: int = 15, ambiguous: bool = False):
    """Patch structured LLM calls and Adzuna HTTP fetch for deterministic graph testing."""

    def fake_structured(schema, messages, primary_tier="synth", temperature=0.1, settings=None):
        if schema is ClarityAssessment:
            if ambiguous:
                return (
                    ClarityAssessment(
                        is_clear=False,
                        reasoning="Role 'Engineer' and location 'Texas' are both broad.",
                        questions=[
                            "Which engineering discipline (Software, Civil, Mechanical)?",
                            "Which Texas city or statewide/remote?",
                        ],
                        inferred_country_code="us",
                        inferred_currency="USD",
                    ),
                    [],
                )
            return (
                ClarityAssessment(
                    is_clear=True,
                    reasoning="Specific role and city.",
                    questions=[],
                    inferred_country_code="in",
                    inferred_currency="INR",
                ),
                [],
            )

        if schema is ClarifiedRequestPatch:
            return (
                ClarifiedRequestPatch(
                    role="Software Engineer",
                    location="Austin, Texas",
                    seniority="Mid-level",
                    currency="USD",
                    assumptions_made=[],
                ),
                [],
            )

        if schema is SearchPlan:
            return (
                SearchPlan(
                    title_variants=["Data Analyst", "BI Analyst"] if not ambiguous else ["Software Engineer"],
                    location="Bangalore" if not ambiguous else "Austin, Texas",
                    country_code="in" if not ambiguous else "us",
                    date_days=30,
                    target_postings=max(20, postings_count),
                    rationale="Targeted primary + adjacent role search.",
                ),
                [],
            )

        if schema is BatchAnalysisResult:
            # Extract posting_ids dynamically from human message JSON
            import json
            text = messages[1].content
            json_part = text[text.find("[") :]
            items = json.loads(json_part)
            return (
                BatchAnalysisResult(
                    batch_index=0,
                    postings_evaluated=len(items),
                    extractions=[
                        BatchPostingExtraction(
                            posting_id=it["posting_id"],
                            is_relevant=True,
                            skills=["SQL", "PostgreSQL", "Python"],
                        )
                        for it in items
                    ],
                    notable_themes=["Strong SQL & cloud BI demand"],
                ),
                [],
            )

        if schema is MarketBriefOutput:
            return (
                MarketBriefOutput(
                    summary="Healthy active hiring demand with consistent SQL and Python requirements.",
                    insights=[
                        MarketInsight(dimension="demand", finding="Active hiring across employers.", confidence="High", evidence_count=postings_count),
                        MarketInsight(dimension="compensation", finding="Consistent disclosed pay.", confidence="High", evidence_count=postings_count),
                        MarketInsight(dimension="skills", finding="SQL and PostgreSQL lead.", confidence="High", evidence_count=postings_count),
                    ],
                    recommendations=BriefRecommendations(
                        suggested_job_title="Data Analyst",
                        salary_band="1,000,000 - 1,400,000/yr",
                        top_skills_to_lead_with=["SQL", "PostgreSQL", "Python"],
                        positioning_tip="Lead with SQL and analytics impact.",
                    ),
                    hiring_outlook=HiringOutlook(rating="Competitive", reason="Steady demand across top employers."),
                ),
                [],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    monkeypatch.setattr("backend.scout.graph.invoke_structured_with_fallback", fake_structured)

    fake_bound = MagicMock()
    fake_bound.invoke.return_value = SimpleNamespace(
        tool_calls=[
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "what": "Data Analyst",
                    "where": "Bangalore",
                    "country": "in" if not ambiguous else "us",
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            }
        ]
    )
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_bound
    monkeypatch.setattr("backend.scout.graph.build_chat_model", lambda **kwargs: fake_model)

    monkeypatch.setattr(
        "backend.scout.tools.fetch_adzuna_page",
        lambda **kwargs: _make_fake_adzuna_postings(postings_count, country=kwargs.get("country", "in")),
    )


def test_clear_request_skips_clarify_and_completes(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=15, ambiguous=False)
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "t-clear"}}

    graph.invoke(
        {
            "user_id": "csm_1",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config=config,
    )

    snap = graph.get_state(config)
    assert not snap.tasks  # No interrupts fired
    brief = snap.values["brief"]
    assert brief.role == "Data Analyst"
    assert brief.metrics.demand.relevant_postings == 15
    assert brief.run_notes.questions_asked == []
    assert "Talent Market Brief: Data Analyst" in snap.values["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_both_hitl_gates(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=12, ambiguous=True)
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=store)
    config = {"configurable": {"thread_id": "t-ambig"}}

    # 1. Start -> hits Step 2 clarification interrupt
    graph.invoke(
        {
            "user_id": "csm_2",
            "raw_request": HiringRequest(role="Engineer", location="Texas"),
            "require_plan_approval": True,
        },
        config=config,
    )
    snap1 = graph.get_state(config)
    intr1 = snap1.tasks[0].interrupts[0].value
    assert intr1["type"] == "clarification"
    assert len(intr1["questions"]) == 2

    # 2. Resume clarification -> hits Step 3 plan_approval interrupt
    graph.invoke(
        Command(resume={"answers": {intr1["questions"][0]: "Software", intr1["questions"][1]: "Austin"}}),
        config=config,
    )
    snap2 = graph.get_state(config)
    intr2 = snap2.tasks[0].interrupts[0].value
    assert intr2["type"] == "plan_approval"

    # 3. Resume plan_approval with user edit -> completes
    graph.invoke(
        Command(resume={"search_plan": {"target_postings": 60}}),
        config=config,
    )
    snap3 = graph.get_state(config)
    assert not snap3.tasks
    brief = snap3.values["brief"]
    assert brief.role == "Software Engineer"
    assert brief.location == "Austin, Texas"
    assert len(brief.run_notes.questions_asked) == 2

    # Inferred currency from Texas ('USD') must NOT be saved as a user preference in Store
    stored = store.get(("user_preferences", "csm_2"), "defaults")
    assert stored is None


def test_large_postings_fanout_500_with_send(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=500, ambiguous=False)
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "t-500"}}

    graph.invoke(
        {
            "user_id": "csm_scale",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config=config,
    )
    snap = graph.get_state(config)
    # 500 postings / batch_size 40 = 13 parallel Send batches
    assert len(snap.values["batch_analyses"]) == 13
    assert snap.values["brief"].metrics.demand.relevant_postings == 500
    assert snap.values["brief"].insights[0].confidence == "High"


def test_fetch_covers_all_title_variants_and_paginates(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=50, ambiguous=False)
    calls_seen: list[tuple[str, int]] = []

    def fake_fetch(**kwargs):
        what = kwargs["what"]
        page = kwargs["page"]
        calls_seen.append((what, page))
        # Each page returns 25 unique items across 2 variants to test both variant coverage & pagination
        cur = "INR"
        items = [
            {
                "posting_id": f"{what}-p{page}-{i}",
                "title": f"Data Analyst {i}",
                "company": f"Co {i}",
                "location": "Bangalore",
                "description": "SQL Python",
                "days_old": 5,
                "salary_mid_annual": 1200000.0,
                "salary_is_predicted": False,
                "salary_currency": cur,
            }
            for i in range(50)
        ]
        return {"ok": True, "error": None, "total_available": 420, "count": 50, "results": items}

    monkeypatch.setattr("backend.scout.tools.fetch_adzuna_page", fake_fetch)
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    cfg = {"configurable": {"thread_id": "t-variants-pages"}}
    graph.invoke(
        {
            "user_id": "csm_pages",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config=cfg,
    )
    snap = graph.get_state(cfg)
    called_titles = {w for w, _ in calls_seen}
    # Both title variants from SearchPlan must be queried even though mocked LLM emitted only 1 call
    assert "Data Analyst" in called_titles
    assert "BI Analyst" in called_titles
    assert snap.values["brief"].metrics.demand.market_total_available == 420


def test_broaden_retries_max_twice_on_thin_results(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=3, ambiguous=False)
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "t-thin"}}

    graph.invoke(
        {
            "user_id": "csm_thin",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config=config,
    )
    snap = graph.get_state(config)
    assert snap.values["retry_count"] == 2
    assert len(snap.values["broadening_notes"]) == 2
    assert snap.values["brief"].insights[0].confidence == "Low"


def test_store_remembers_currency_across_runs(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=12, ambiguous=False)
    store = InMemoryStore()
    store.put(("user_preferences", "csm_pref"), "defaults", {"currency": "GBP"})
    graph = build_scout_graph(checkpointer=MemorySaver(), store=store)
    config = {"configurable": {"thread_id": "t-pref"}}

    graph.invoke(
        {
            "user_id": "csm_pref",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config=config,
    )
    snap = graph.get_state(config)
    assert snap.values["brief"].currency == "GBP"
    assert any("GBP" in a for a in snap.values["brief"].run_notes.assumptions)


def test_explicit_currency_on_clear_request_persists_without_inferred_pollution(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=12, ambiguous=False)
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=store)

    # Run 1: clear request with NO explicit currency -> INR is inferred, NOT saved to Store
    graph.invoke(
        {
            "user_id": "csm_clear_pref",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": False,
        },
        config={"configurable": {"thread_id": "t-inferred-only"}},
    )
    assert store.get(("user_preferences", "csm_clear_pref"), "defaults") is None

    # Run 2: explicit currency on clear request -> SHOULD persist to Store
    graph.invoke(
        {
            "user_id": "csm_clear_pref",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore", currency="EUR"),
            "require_plan_approval": False,
        },
        config={"configurable": {"thread_id": "t-explicit-save"}},
    )
    saved = store.get(("user_preferences", "csm_clear_pref"), "defaults")
    assert saved is not None
    assert saved.value["currency"] == "EUR"


def test_plan_approval_clamps_out_of_range_edits_and_supports_reject(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=12, ambiguous=False)
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())

    # Non-numeric date_days='thirty' and out-of-range target_postings=999 clamp safely without crashing
    cfg1 = {"configurable": {"thread_id": "t-clamp"}}
    graph.invoke(
        {
            "user_id": "csm_clamp",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": True,
        },
        config=cfg1,
    )
    graph.invoke(Command(resume={"search_plan": {"date_days": "thirty", "target_postings": 999}}), config=cfg1)
    snap1 = graph.get_state(cfg1)
    assert snap1.values["search_plan"].date_days == 30
    assert snap1.values["search_plan"].target_postings == 250
    assert snap1.values["brief"] is not None

    # Rejecting plan cancels cleanly without generating a misleading fallback brief
    cfg2 = {"configurable": {"thread_id": "t-reject"}}
    graph.invoke(
        {
            "user_id": "csm_reject",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "require_plan_approval": True,
        },
        config=cfg2,
    )
    graph.invoke(Command(resume={"approved": False}), config=cfg2)
    snap2 = graph.get_state(cfg2)
    assert snap2.values["plan_approved"] is False
    assert snap2.values.get("brief") is None


def test_relevance_prefilter_and_unknown_currency_fallback(monkeypatch) -> None:
    from backend.scout.graph import _mark_candidate_relevance
    from backend.scout.schemas import JobPosting

    postings = [
        JobPosting(posting_id="1", title="Civil Engineer", company="A", location="TX", description="Road design"),
        JobPosting(posting_id="2", title="Software Engineer", company="B", location="TX", description="Python APIs"),
    ]
    tagged = _mark_candidate_relevance(postings, "Software Engineer")
    assert tagged[0].is_relevant_candidate is False
    assert tagged[1].is_relevant_candidate is True

    _patch_llm_and_tools(monkeypatch, postings_count=12, ambiguous=False)
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=store)
    cfg = {"configurable": {"thread_id": "t-bad-cur"}}
    graph.invoke(
        {
            "user_id": "csm_bad_cur",
            "raw_request": HiringRequest(role="Data Analyst", location="Bangalore", currency="XYZ"),
            "require_plan_approval": False,
        },
        config=cfg,
    )
    snap = graph.get_state(cfg)
    assert snap.values["brief"].currency == "INR"
    assert store.get(("user_preferences", "csm_bad_cur"), "defaults") is None
