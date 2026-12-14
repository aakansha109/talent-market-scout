"""Gemini LLM factory with model tiering, structured output retries, and fallback."""

from __future__ import annotations

import logging
import time
from typing import Literal, TypeVar

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from backend.scout.config import Settings, get_settings
from backend.scout.tools import redact_secrets

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
ModelTier = Literal["fast", "synth", "fallback"]


def build_chat_model(
    tier: ModelTier = "fast",
    temperature: float | None = None,
    settings: Settings | None = None,
) -> ChatGoogleGenerativeAI:
    """Instantiate a Gemini chat model for the requested cost/quality tier."""
    cfg = settings or get_settings()
    model_map = {
        "fast": cfg.gemini_fast_model,
        "synth": cfg.gemini_synth_model,
        "fallback": cfg.gemini_fallback_model,
    }
    model_name = model_map[tier]
    kwargs: dict[str, object] = {
        "model": model_name,
        "google_api_key": cfg.gemini_api_key or None,
        "max_retries": 1,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def invoke_structured_with_fallback(
    schema: type[T],
    messages: list[BaseMessage],
    primary_tier: ModelTier = "synth",
    temperature: float | None = None,
    settings: Settings | None = None,
) -> tuple[T, list[str]]:
    """Invoke Gemini structured output with retries and automatic fallback model.

    Returns (parsed_model, warnings). Raises the final exception only if both
    the primary model (with retries) and fallback model fail.
    """
    cfg = settings or get_settings()
    model_map: dict[ModelTier, str] = {
        "fast": cfg.gemini_fast_model,
        "synth": cfg.gemini_synth_model,
        "fallback": cfg.gemini_fallback_model,
    }

    # Build deduplicated tier fallback order so we never retry the exact same model as fallback
    candidate_tiers: list[ModelTier] = [primary_tier]
    if primary_tier == "fast":
        candidate_tiers.extend(["fallback", "synth"])
    elif primary_tier == "synth":
        candidate_tiers.extend(["fallback", "fast"])
    else:
        candidate_tiers.extend(["fast", "synth"])

    tiers_to_try: list[ModelTier] = []
    seen_models: set[str] = set()
    for t in candidate_tiers:
        m = model_map[t]
        if m not in seen_models:
            seen_models.add(m)
            tiers_to_try.append(t)

    warnings: list[str] = []
    last_error: Exception | None = None
    for tier_idx, tier in enumerate(tiers_to_try):
        for attempt in range(1, 3):
            try:
                llm = build_chat_model(tier=tier, temperature=temperature, settings=cfg)
                structured_llm = llm.with_structured_output(schema)
                result = structured_llm.invoke(messages)
                if isinstance(result, schema):
                    return result, warnings
                parsed = schema.model_validate(result)
                return parsed, warnings
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    redact_secrets(
                        f"Structured output attempt {attempt} failed on tier={tier} ({model_map[tier]}): {type(exc).__name__}: {exc}"
                    )
                )
                # Surface warning only when falling back to another model/tier or after both attempts on a tier fail
                if attempt == 2 or tier_idx > 0:
                    warnings.append(
                        f"LLM fallback triggered after {model_map[tier]} failed ({type(exc).__name__})."
                    )
                elif attempt == 1:
                    time.sleep(0.8)

    assert last_error is not None
    raise last_error
