"""FastAPI endpoint tests covering health, LangGraph Store preferences, and HITL run/resume."""

from fastapi.testclient import TestClient

import backend.main as main_mod
from tests.test_graph import _patch_llm_and_tools


def test_health_and_preferences_endpoints() -> None:
    client = TestClient(main_mod.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    put_resp = client.put("/api/preferences/test_csm", json={"currency": "INR"})
    assert put_resp.status_code == 200
    assert put_resp.json()["preferences"]["currency"] == "INR"

    get_resp = client.get("/api/preferences/test_csm")
    assert get_resp.status_code == 200
    assert get_resp.json()["preferences"]["currency"] == "INR"

    bad_mode = client.put("/api/preferences/test_csm", json={"work_mode": "foo"})
    assert bad_mode.status_code == 422

    bad_cur = client.put("/api/preferences/test_csm", json={"currency": "rupees"})
    assert bad_cur.status_code == 422

    unsupported_cur = client.put("/api/preferences/test_csm", json={"currency": "XYZ"})
    assert unsupported_cur.status_code == 422


def test_api_hitl_pause_and_resume_flow(monkeypatch) -> None:
    _patch_llm_and_tools(monkeypatch, postings_count=14, ambiguous=True)
    client = TestClient(main_mod.app)

    start = client.post(
        "/api/runs",
        json={
            "request": {"role": "Engineer", "location": "Texas"},
            "user_id": "api_csm",
            "require_plan_approval": True,
        },
    )
    assert start.status_code == 200
    body1 = start.json()
    assert body1["status"] == "interrupted"
    assert body1["interrupt_payload"]["type"] == "clarification"
    thread_id = body1["thread_id"]

    # Resume clarification -> hits plan_approval pause
    res1 = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"resume_data": {"answers": {body1["interrupt_payload"]["questions"][0]: "Software"}}},
    )
    assert res1.status_code == 200
    body2 = res1.json()
    assert body2["status"] == "interrupted"
    assert body2["interrupt_payload"]["type"] == "plan_approval"

    # Resume plan_approval -> completes with brief & markdown
    res2 = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"resume_data": {"approved": True}},
    )
    assert res2.status_code == 200
    body3 = res2.json()
    assert body3["status"] == "completed"
    assert body3["brief"]["role"] == "Software Engineer"
    assert "Talent Market Brief" in body3["brief_markdown"]

    # Double-clicking / resuming an already-completed thread must return 409 Conflict
    duplicate_resume = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"resume_data": {"approved": True}},
    )
    assert duplicate_resume.status_code == 409
