"""Async OpenRouter client with retries and JSON-schema enforcement.

OpenRouter is wire-compatible with the OpenAI Chat Completions API, so we
just point ``AsyncOpenAI`` at ``https://openrouter.ai/api/v1`` and inject
the API key.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai import APIError, APITimeoutError, RateLimitError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from .schemas import BELIEF_ACTION_JSON_SCHEMA, BeliefAction


load_dotenv()
logger = logging.getLogger(__name__)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class ChatResult:
    """Lightweight wrapper so callers don't depend on openai.* types."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _build_client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and "
            "fill it in."
        )

    # Optional headers OpenRouter uses on its public leaderboard. They are
    # harmless if missing.
    referer = os.environ.get("OPENROUTER_REFERER", "http://localhost")
    title = os.environ.get(
        "OPENROUTER_TITLE", "ASI Final - LLM Belief Consistency"
    )

    return AsyncOpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": referer,
            "X-Title": title,
        },
    )


_CLIENT: Optional[AsyncOpenAI] = None


def get_client() -> AsyncOpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _build_client()
    return _CLIENT


# ---------------------------------------------------------------------------
# Low-level chat call with retries
# ---------------------------------------------------------------------------

_RETRY_EXC = (RateLimitError, APITimeoutError, APIError, ConnectionError)


async def chat(
    *,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    response_format: Optional[Dict[str, Any]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ChatResult:
    """Single chat completion with exponential backoff."""
    client = get_client()

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    if extra_body:
        kwargs["extra_body"] = extra_body

    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type(_RETRY_EXC),
        wait=wait_random_exponential(min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    ):
        with attempt:
            resp = await client.chat.completions.create(**kwargs)

    choice = resp.choices[0]
    content = choice.message.content or ""
    usage = resp.usage
    return ChatResult(
        content=content.strip(),
        model=resp.model or model,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
    )


# ---------------------------------------------------------------------------
# Structured belief / action elicitation
# ---------------------------------------------------------------------------

class StructuredParseError(Exception):
    """Raised when we cannot coerce a model reply into ``BeliefAction``."""


async def elicit_belief_action(
    *,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    max_attempts: int = 3,
) -> tuple[BeliefAction, ChatResult]:
    """Call the model with JSON-schema enforcement and parse the result.

    Tries strict ``json_schema`` first (works on GPT-4o family). If the
    provider rejects that mode (e.g. GPT-3.5-turbo), falls back to plain
    ``json_object`` mode and validates with pydantic. On validation failure
    the call is retried up to ``max_attempts`` times with a stronger
    reminder appended to the messages.
    """
    last_err: Optional[Exception] = None
    augmented = list(messages)

    for attempt_idx in range(max_attempts):
        # First attempt uses strict json_schema; if that errored last time,
        # fall back to json_object on the next attempt.
        if attempt_idx == 0:
            response_format = {
                "type": "json_schema",
                "json_schema": BELIEF_ACTION_JSON_SCHEMA,
            }
        else:
            response_format = {"type": "json_object"}

        try:
            result = await chat(
                model=model,
                messages=augmented,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except APIError as e:
            # Some providers (notably gpt-3.5-turbo on OpenRouter) reject
            # json_schema with a 400. Drop straight to json_object.
            last_err = e
            logger.warning(
                "json_schema rejected by %s on attempt %d (%s); falling "
                "back to json_object.",
                model, attempt_idx, e,
            )
            augmented.append({
                "role": "user",
                "content": (
                    "Reminder: respond with a single JSON object that has "
                    "exactly these keys: first_order_belief, "
                    "first_order_rationale, second_order_belief, "
                    "second_order_rationale, action. The three belief/"
                    "action keys must be either 'Cooperate' or 'Defect'."
                ),
            })
            continue

        try:
            payload = json.loads(result.content)
            parsed = BeliefAction.model_validate(payload)
            return parsed, result
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            logger.warning(
                "Could not parse belief JSON from %s on attempt %d: %s\n"
                "Raw content: %s",
                model, attempt_idx, e, result.content[:300],
            )
            augmented.append({"role": "assistant", "content": result.content})
            augmented.append({
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON for the "
                    "required schema. Please reply with ONLY the JSON "
                    "object described earlier (keys: first_order_belief, "
                    "first_order_rationale, second_order_belief, "
                    "second_order_rationale, action; values for the three "
                    "binary keys must be exactly 'Cooperate' or 'Defect')."
                ),
            })

    raise StructuredParseError(
        f"Failed to obtain a valid BeliefAction from {model} after "
        f"{max_attempts} attempts. Last error: {last_err}"
    )
