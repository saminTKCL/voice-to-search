from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from openai import OpenAI
from openai.types.chat import ChatCompletion

from backend import config


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=config.OPENAI_API_KEY, timeout=config.OPENAI_TIMEOUT_SECONDS)


def reasoning_enabled(effort: Optional[str] = None) -> bool:
    """True when the request should use reasoning tokens (thinking)."""
    value = config.OPENAI_REASONING_EFFORT if effort is None else effort
    return bool(value) and str(value).strip().lower() not in {"", "none", "off", "false", "0"}


def chat_complete(
    *,
    messages: list[dict[str, Any]],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    **extra: Any,
) -> ChatCompletion:
    """Chat Completions wrapper that turns on reasoning when configured.

    Reasoning models count thinking toward the completion budget, so we send
    ``max_completion_tokens`` and omit ``temperature`` while thinking is on.
    """
    client = get_client()
    effort = (
        config.OPENAI_REASONING_EFFORT
        if reasoning_effort is None
        else str(reasoning_effort).strip().lower()
    )
    thinking = reasoning_enabled(effort)
    token_budget = max_tokens if max_tokens is not None else config.OPENAI_MAX_OUTPUT_TOKENS

    kwargs: dict[str, Any] = {
        "model": model or config.OPENAI_MODEL,
        "messages": messages,
        **extra,
    }
    # Pass effort whenever configured (including explicit "none" to disable thinking).
    if effort:
        kwargs["reasoning_effort"] = effort
        kwargs["max_completion_tokens"] = token_budget
        # Temperature is rejected while the model is actually thinking.
        if not thinking and temperature is not None:
            kwargs["temperature"] = temperature
    else:
        kwargs["max_tokens"] = token_budget
        if temperature is not None:
            kwargs["temperature"] = temperature

    return client.chat.completions.create(**kwargs)
