"""Long-term memory helpers using LangGraph Store (cross-run user preferences)."""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

PREFERENCES_NAMESPACE = "user_preferences"


def load_user_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    """Retrieve persisted user preferences (e.g., preferred currency, work_mode) from LangGraph Store."""
    if store is None or not user_id:
        return {}
    item = store.get((PREFERENCES_NAMESPACE, user_id), "defaults")
    if item is None:
        return {}
    return dict(item.value)


def save_user_preferences(
    store: BaseStore | None,
    user_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Merge and persist non-empty user preferences into LangGraph Store."""
    if store is None or not user_id:
        return {}
    existing = load_user_preferences(store, user_id)
    cleaned = {k: v for k, v in updates.items() if v is not None and v != ""}
    merged = {**existing, **cleaned}
    store.put((PREFERENCES_NAMESPACE, user_id), "defaults", merged)
    return merged
