"""Token usage per model call, normalised across Groq, Gemini and OpenRouter.

Tokens only: nothing here computes a price (D1). OpenRouter's own `cost`
field is passed through per call, as reported, and never summed. Pure
functions, no I/O; recorder.py feeds them every model attempt.

Field sources (installed SDKs):

* Gemini, GenerateContentResponseUsageMetadata (google/genai/types.py:8342):
  every field Optional. total_token_count is documented as prompt +
  candidates + tool_use_prompt + thoughts, so thinking is separate and
  billable output = candidates + thoughts. Cached content is already inside
  prompt_token_count. A missing count is read as 0: the API's proto3 JSON
  omits zero-valued fields, and total_matches re-checks that reading on
  every call.
* Groq and OpenRouter, CompletionUsage (groq/types/completion_usage.py,
  openai/types/completion_usage.py): prompt/completion/total are required
  ints, and reasoning_tokens is INSIDE completion_tokens, so billable output
  = completion_tokens and reasoning is never added again. A missing core
  field makes the whole call "without usage" (a partial record would
  understate cost); missing reasoning details mean thinking and visible
  output are None (not reported).

A call whose response carries no usage, or that raised, is counted in
calls_without_usage. Sums are None, never 0, when no call reported usage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence, TypedDict

TRACE_PREFIX = "  usage: "


@dataclass(frozen=True)
class CallUsage:
    """One model call's usage, normalised. Goes to the trace, not the results file."""

    provider: str
    input_tokens: int
    visible_output_tokens: int | None
    thinking_tokens: int | None
    billable_output_tokens: int
    provider_total_tokens: int | None
    total_matches: bool | None
    provider_reported_cost_usd: float | None
    raw: dict[str, Any]


class TaskUsage(TypedDict):
    """Usage summed over a task, trial or run. Sums are None when nothing was reported."""

    calls_with_usage: int
    calls_without_usage: int
    input_tokens: int | None
    visible_output_tokens: int | None
    thinking_tokens: int | None
    billable_output_tokens: int | None
    provider_total_tokens: int | None
    total_mismatch_calls: int


def _count(value: object) -> int | None:
    """value if it is a token count (an int, not a bool), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _raw(model: Any) -> dict[str, Any]:
    """The SDK object as JSON-safe data (Gemini's enums become strings), extras kept."""
    dumped = model.model_dump(mode="json", exclude_none=True)
    return dumped if isinstance(dumped, dict) else {}


def _matches(input_tokens: int, billable: int, total: int | None) -> bool | None:
    return None if total is None else input_tokens + billable == total


def from_gemini(meta: Any) -> CallUsage | None:
    """Normalise a GenerateContentResponseUsageMetadata; None if there is none."""
    if meta is None:
        return None

    def read(name: str) -> int:
        return _count(getattr(meta, name, None)) or 0

    input_tokens = read("prompt_token_count") + read("tool_use_prompt_token_count")
    visible = read("candidates_token_count")
    thinking = read("thoughts_token_count")
    billable = visible + thinking
    total = _count(getattr(meta, "total_token_count", None))
    return CallUsage(
        provider="gemini",
        input_tokens=input_tokens,
        visible_output_tokens=visible,
        thinking_tokens=thinking,
        billable_output_tokens=billable,
        provider_total_tokens=total,
        total_matches=_matches(input_tokens, billable, total),
        provider_reported_cost_usd=None,
        raw=_raw(meta),
    )


def _openrouter_cost(usage: Any) -> float | None:
    """OpenRouter's reported cost, an extra field the openai SDK keeps in model_extra."""
    extra = getattr(usage, "model_extra", None)
    value = extra.get("cost") if isinstance(extra, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def from_openai_compat(provider: str, usage: Any) -> CallUsage | None:
    """Normalise a groq or openai CompletionUsage; None if absent or incomplete."""
    if usage is None:
        return None
    input_tokens = _count(getattr(usage, "prompt_tokens", None))
    completion = _count(getattr(usage, "completion_tokens", None))
    if input_tokens is None or completion is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = _count(getattr(details, "reasoning_tokens", None))
    total = _count(getattr(usage, "total_tokens", None))
    return CallUsage(
        provider=provider,
        input_tokens=input_tokens,
        visible_output_tokens=None if reasoning is None else completion - reasoning,
        thinking_tokens=reasoning,
        billable_output_tokens=completion,
        provider_total_tokens=total,
        total_matches=_matches(input_tokens, completion, total),
        provider_reported_cost_usd=_openrouter_cost(usage) if provider == "openrouter" else None,
        raw=_raw(usage),
    )


def from_response(provider: str, response: Any) -> CallUsage | None:
    """The usage of one provider response, or None if it carries none."""
    if provider == "gemini":
        return from_gemini(getattr(response, "usage_metadata", None))
    return from_openai_compat(provider, getattr(response, "usage", None))


def _sum(values: Iterable[int | None]) -> int | None:
    """Sum of the reported values; None if none was reported."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def summarise(calls: Sequence[CallUsage], calls_without_usage: int) -> TaskUsage:
    """Sum one task's calls."""
    return {
        "calls_with_usage": len(calls),
        "calls_without_usage": calls_without_usage,
        "input_tokens": _sum(call.input_tokens for call in calls),
        "visible_output_tokens": _sum(call.visible_output_tokens for call in calls),
        "thinking_tokens": _sum(call.thinking_tokens for call in calls),
        "billable_output_tokens": _sum(call.billable_output_tokens for call in calls),
        "provider_total_tokens": _sum(call.provider_total_tokens for call in calls),
        "total_mismatch_calls": sum(1 for call in calls if call.total_matches is False),
    }


def combine(parts: Iterable[TaskUsage]) -> TaskUsage:
    """Sum task (or trial) totals into a trial (or run) total."""
    rows = list(parts)
    return {
        "calls_with_usage": sum(row["calls_with_usage"] for row in rows),
        "calls_without_usage": sum(row["calls_without_usage"] for row in rows),
        "input_tokens": _sum(row["input_tokens"] for row in rows),
        "visible_output_tokens": _sum(row["visible_output_tokens"] for row in rows),
        "thinking_tokens": _sum(row["thinking_tokens"] for row in rows),
        "billable_output_tokens": _sum(row["billable_output_tokens"] for row in rows),
        "provider_total_tokens": _sum(row["provider_total_tokens"] for row in rows),
        "total_mismatch_calls": sum(row["total_mismatch_calls"] for row in rows),
    }


def trace_line(call: CallUsage) -> str:
    """One trace line for a call with usage: the normalised record and the raw usage, as JSON."""
    return TRACE_PREFIX + json.dumps(asdict(call))


def trace_none_line(reason: str) -> str:
    """One trace line for a call that ended without usage."""
    return f"{TRACE_PREFIX}none ({reason})"


def _render(value: int | None) -> str:
    return "not reported" if value is None else f"{value} tokens"


def format_totals(scope: str, totals: TaskUsage) -> str:
    """The printed summary line for a trial or run total."""
    return (
        f"v2 usage, {scope}: input {_render(totals['input_tokens'])}, "
        f"thinking {_render(totals['thinking_tokens'])}, "
        f"billable output {_render(totals['billable_output_tokens'])}; "
        f"calls with usage {totals['calls_with_usage']}, "
        f"without {totals['calls_without_usage']}"
    )
