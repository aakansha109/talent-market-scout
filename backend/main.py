"""FastAPI server exposing the LangGraph Talent Market Scout agent."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from backend.scout.config import get_settings
from backend.scout.graph import build_checkpointer, build_scout_graph
from backend.scout.memory import load_user_preferences, save_user_preferences
from backend.scout.schemas import HiringRequest, WorkMode
from backend.scout.tools import SUPPORTED_CURRENCIES, redact_secrets
from pydantic import BaseModel, Field, field_validator

settings = get_settings()

app = FastAPI(
    title="Talent Market Scout API",
    description="Human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared in-process checkpointer and cross-run store
checkpointer = build_checkpointer()
store = InMemoryStore()
scout_graph = build_scout_graph(checkpointer=checkpointer, store=store)


class StartRunRequest(BaseModel):
    """Payload to start a new Talent Market Scout graph execution."""

    request: HiringRequest
    user_id: str = Field(default="default_csm", min_length=1)
    require_plan_approval: bool = Field(
        default=True,
        description="If True, pauses a second time so the user can approve or edit the SearchPlan before API calls.",
    )


class ResumeRunRequest(BaseModel):
    """Payload to resume an interrupted LangGraph thread via Command(resume=...)."""

    resume_data: Any


class PreferencesPatch(BaseModel):
    """User preferences stored across runs in LangGraph Store."""

    currency: str | None = Field(default=None, description="3-letter ISO currency code, e.g. 'INR', 'USD'")
    work_mode: WorkMode | None = Field(default=None, description="Preferred work mode: remote, hybrid, onsite, or any")

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str | None) -> str | None:
        if v is None or v.strip() == "":
            return None
        cleaned = v.strip().upper()
        if cleaned not in SUPPORTED_CURRENCIES:
            supported = ", ".join(sorted(SUPPORTED_CURRENCIES))
            raise ValueError(f"Unsupported currency '{cleaned}'. Supported: {supported}.")
        return cleaned


class RunTraceSummary(BaseModel):
    """Lightweight execution trace for UI observability."""

    resolved_request: dict[str, Any] | None = None
    search_plan: dict[str, Any] | None = None
    postings_count: int = 0
    raw_postings_fetched: int = 0
    duplicates_removed: int = 0
    retry_count: int = 0
    tool_calls_log: list[dict[str, Any]] = Field(default_factory=list)
    fetch_errors: list[str] = Field(default_factory=list)


class RunStatusResponse(BaseModel):
    """Unified response for start, resume, and status queries."""

    thread_id: str
    status: Literal["interrupted", "completed", "cancelled"]
    interrupt_payload: dict[str, Any] | None = None
    brief: dict[str, Any] | None = None
    brief_markdown: str | None = None
    trace: RunTraceSummary


def _extract_interrupt_payload(state_snapshot: Any) -> dict[str, Any] | None:
    """Read pending LangGraph interrupt payload from a StateSnapshot if paused."""
    tasks = getattr(state_snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"value": val}
    return None


def _serialize_model(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return None


def _build_run_response(thread_id: str) -> RunStatusResponse:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = scout_graph.get_state(config)
    values = snapshot.values or {}

    interrupt_payload = _extract_interrupt_payload(snapshot)
    brief_dict = _serialize_model(values.get("brief"))
    brief_md = values.get("brief_markdown")

    trace = RunTraceSummary(
        resolved_request=_serialize_model(values.get("resolved_request")),
        search_plan=_serialize_model(values.get("search_plan")),
        postings_count=len(values.get("postings") or []),
        raw_postings_fetched=values.get("raw_postings_fetched") or 0,
        duplicates_removed=values.get("duplicates_removed") or 0,
        retry_count=values.get("retry_count") or 0,
        tool_calls_log=values.get("tool_calls_log") or [],
        fetch_errors=values.get("fetch_errors") or [],
    )

    if interrupt_payload is not None:
        return RunStatusResponse(
            thread_id=thread_id,
            status="interrupted",
            interrupt_payload=interrupt_payload,
            trace=trace,
        )

    if values.get("plan_approved") is False:
        return RunStatusResponse(
            thread_id=thread_id,
            status="cancelled",
            trace=trace,
        )

    return RunStatusResponse(
        thread_id=thread_id,
        status="completed",
        brief=brief_dict,
        brief_markdown=brief_md,
        trace=trace,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service health and non-secret configuration status."""
    return {
        "status": "ok",
        "gemini_configured": bool(settings.gemini_api_key),
        "adzuna_configured": bool(settings.adzuna_app_id and settings.adzuna_app_key),
        "models": {
            "fast": settings.gemini_fast_model,
            "synth": settings.gemini_synth_model,
            "fallback": settings.gemini_fallback_model,
        },
    }


@app.get("/api/preferences/{user_id}")
def get_preferences(user_id: str) -> dict[str, Any]:
    """Fetch cross-run user preferences from LangGraph Store."""
    return {"user_id": user_id, "preferences": load_user_preferences(store, user_id)}


@app.put("/api/preferences/{user_id}")
def update_preferences(user_id: str, patch: PreferencesPatch) -> dict[str, Any]:
    """Persist cross-run user preferences in LangGraph Store."""
    saved = save_user_preferences(store, user_id, patch.model_dump(exclude_none=True))
    return {"user_id": user_id, "preferences": saved}


@app.post("/api/runs", response_model=RunStatusResponse)
def start_run(payload: StartRunRequest) -> RunStatusResponse:
    """Start a new Talent Market Scout thread until completion or HITL interrupt."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "user_id": payload.user_id,
        "raw_request": payload.request,
        "require_plan_approval": payload.require_plan_approval,
    }
    try:
        scout_graph.invoke(initial_state, config=config)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=redact_secrets(f"Agent execution failed ({type(exc).__name__})."),
        ) from exc
    return _build_run_response(thread_id)


@app.post("/api/runs/{thread_id}/resume", response_model=RunStatusResponse)
def resume_run(thread_id: str, payload: ResumeRunRequest) -> RunStatusResponse:
    """Resume a paused LangGraph thread with Command(resume=...)."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = scout_graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    if _extract_interrupt_payload(snapshot) is None:
        raise HTTPException(
            status_code=409,
            detail=f"Thread '{thread_id}' is not paused at an interrupt.",
        )

    try:
        scout_graph.invoke(Command(resume=payload.resume_data), config=config)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=redact_secrets(f"Failed to resume thread ({type(exc).__name__})."),
        ) from exc
    return _build_run_response(thread_id)


@app.get("/api/runs/{thread_id}", response_model=RunStatusResponse)
def get_run(thread_id: str) -> RunStatusResponse:
    """Fetch current state of an existing run thread."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = scout_graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return _build_run_response(thread_id)
