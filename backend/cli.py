"""Interactive CLI for running Talent Market Scout locally and saving sample outputs."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from backend.scout.graph import build_checkpointer, build_scout_graph
from backend.scout.schemas import HiringRequest


def _get_interrupt(graph: Any, thread_id: str) -> dict[str, Any] | None:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in getattr(snap, "tasks", None) or ():
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"value": val}
    return None


def run_interactive(
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    user_id: str = "cli_user",
    require_plan_approval: bool = True,
    out_dir: Path | None = None,
) -> None:
    """Run the graph interactively in terminal, prompting on any interrupt()."""
    graph = build_scout_graph(checkpointer=build_checkpointer(), store=InMemoryStore())
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    req = HiringRequest(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,  # type: ignore[arg-type]
        currency=currency,
    )
    print(f"\n[Talent Market Scout] Starting run for '{role}' in '{location}' (thread={thread_id})")
    graph.invoke(
        {"user_id": user_id, "raw_request": req, "require_plan_approval": require_plan_approval},
        config=config,
    )

    asked_questions: list[str] = []
    given_answers: dict[str, str] = {}

    while True:
        intr = _get_interrupt(graph, thread_id)
        if intr is None:
            break

        itype = intr.get("type")
        if itype == "clarification":
            print("\n--- AGENT PAUSED: Clarification Needed ---")
            if intr.get("reasoning"):
                print(f"Reason: {intr['reasoning']}")
            questions = intr.get("questions") or []
            answers: dict[str, str] = {}
            for idx, q in enumerate(questions, 1):
                asked_questions.append(q)
                ans = input(f"Q{idx}. {q}\n> ").strip()
                answers[q] = ans
                given_answers[q] = ans
            graph.invoke(Command(resume={"answers": answers}), config=config)

        elif itype == "plan_approval":
            print("\n--- AGENT PAUSED: Review Search Plan ---")
            plan = intr.get("search_plan") or {}
            print(json.dumps(plan, indent=2))
            choice = input("Approve search plan? [Y/n] (or type comma-separated title overrides): ").strip()
            if choice == "" or choice.lower() in {"y", "yes"}:
                graph.invoke(Command(resume={"approved": True}), config=config)
            elif choice.lower() in {"n", "no"}:
                titles_raw = input("Enter title variants (comma-separated): ").strip()
                loc_raw = input(f"Enter location [{plan.get('location', '')}]: ").strip()
                patch: dict[str, Any] = {}
                if titles_raw:
                    patch["title_variants"] = [t.strip() for t in titles_raw.split(",") if t.strip()]
                if loc_raw:
                    patch["location"] = loc_raw
                graph.invoke(Command(resume={"search_plan": patch}), config=config)
            else:
                titles = [t.strip() for t in choice.split(",") if t.strip()]
                graph.invoke(Command(resume={"search_plan": {"title_variants": titles}}), config=config)
        else:
            val = input(f"\n[Interrupt: {intr}] Enter resume value: ").strip()
            graph.invoke(Command(resume=val), config=config)

    snap = graph.get_state(config)
    values = snap.values or {}
    brief = values.get("brief")
    brief_md = values.get("brief_markdown", "")

    print("\n" + "=" * 72)
    print(brief_md)

    if out_dir and brief is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        brief_json = brief.model_dump() if hasattr(brief, "model_dump") else brief
        (out_dir / "brief.json").write_text(json.dumps(brief_json, indent=2), encoding="utf-8")
        (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")
        (out_dir / "run_log.json").write_text(
            json.dumps(
                {
                    "thread_id": thread_id,
                    "input_request": req.model_dump(),
                    "clarification_questions": asked_questions,
                    "clarification_answers": given_answers,
                    "search_plan": values.get("search_plan").model_dump()
                    if hasattr(values.get("search_plan"), "model_dump")
                    else values.get("search_plan"),
                    "tool_calls_log": values.get("tool_calls_log") or [],
                    "fetch_errors": values.get("fetch_errors") or [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved run artifacts to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout CLI.")
    parser.add_argument("--role", required=True, help="Target role (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority")
    parser.add_argument("--work-mode", default=None, choices=["remote", "hybrid", "onsite", "any"])
    parser.add_argument("--currency", default=None, help="Output currency code (e.g. INR, USD)")
    parser.add_argument("--no-plan-approval", action="store_true", help="Skip the 2nd HITL search-plan pause")
    parser.add_argument("--out-dir", default=None, help="Optional directory to save brief.json, brief.md, run_log.json")
    args = parser.parse_args()

    run_interactive(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        require_plan_approval=not args.no_plan_approval,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )


if __name__ == "__main__":
    main()
