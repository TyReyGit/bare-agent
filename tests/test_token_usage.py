"""eval/token_usage.py: per-call token usage, normalised across providers.

The three probe bodies are verbatim from live calls on 10 Dec 2026
(gemini-3.6-flash, groq openai/gpt-oss-120b, openrouter
anthropic/claude-haiku-5.5). The one exception is Gemini's
MediaModality.TEXT, written here as the "TEXT" the API sends. Usage objects
are built the way each SDK builds them: genai validates, groq and openai
`construct` (openai/_models.py:251).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types as genai_types
from groq.types.completion_usage import CompletionUsage as GroqUsage
from openai.types.completion_usage import CompletionUsage as OpenAIUsage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import token_usage  # noqa: E402

GEMINI_PROBE: dict[str, Any] = {
    "candidates_token_count": 3,
    "prompt_token_count": 31,
    "prompt_tokens_details": [{"modality": "TEXT", "token_count": 31}],
    "thoughts_token_count": 272,
    "total_token_count": 306,
}
GROQ_PROBE: dict[str, Any] = {
    "completion_tokens": 163,
    "prompt_tokens": 97,
    "total_tokens": 260,
    "completion_time": 0.34340104,
    "completion_tokens_details": {"reasoning_tokens": 153},
    "prompt_time": 0.028751482,
    "queue_time": 0.151350496,
    "total_time": 0.372152522,
}
OPENROUTER_PROBE: dict[str, Any] = {
    "completion_tokens": 46,
    "prompt_tokens": 43,
    "total_tokens": 89,
    "completion_tokens_details": {"audio_tokens": 0, "reasoning_tokens": 43, "image_tokens": 0},
    "prompt_tokens_details": {
        "audio_tokens": 0,
        "cache_write_tokens": 0,
        "cached_tokens": 0,
        "video_tokens": 0,
    },
    "cost": 2.73e-05,
    "is_byok": False,
    "cost_details": {
        "upstream_inference_cost": 2.73e-05,
        "upstream_inference_prompt_cost": 4.3e-06,
        "upstream_inference_completions_cost": 2.3e-05,
    },
}


def _gemini(meta: dict[str, Any]) -> Any:
    usage = genai_types.GenerateContentResponseUsageMetadata.model_validate(meta)
    return SimpleNamespace(usage_metadata=usage)


def _groq(body: dict[str, Any]) -> Any:
    return SimpleNamespace(usage=GroqUsage.construct(**body))


def _openrouter(body: dict[str, Any]) -> Any:
    return SimpleNamespace(usage=OpenAIUsage.construct(**body))


def _response(provider: str, body: dict[str, Any]) -> Any:
    return {"gemini": _gemini, "groq": _groq, "openrouter": _openrouter}[provider](body)


def _norm(provider: str, body: dict[str, Any]) -> token_usage.CallUsage:
    call = token_usage.from_response(provider, _response(provider, body))
    assert call is not None
    return call


def _fields(call: token_usage.CallUsage) -> tuple[Any, ...]:
    """(input, visible, thinking, billable, provider total, matches, cost)."""
    return (
        call.input_tokens,
        call.visible_output_tokens,
        call.thinking_tokens,
        call.billable_output_tokens,
        call.provider_total_tokens,
        call.total_matches,
        call.provider_reported_cost_usd,
    )


def _without(body: dict[str, Any], key: str) -> dict[str, Any]:
    return {k: v for k, v in copy.deepcopy(body).items() if k != key}


# --- the three live probes -------------------------------------------------------


def test_gemini_probe() -> None:
    # Thinking is separate in Gemini: billable output = candidates + thoughts.
    assert _fields(_norm("gemini", GEMINI_PROBE)) == (31, 3, 272, 275, 306, True, None)


def test_groq_probe() -> None:
    assert _fields(_norm("groq", GROQ_PROBE)) == (97, 10, 153, 163, 260, True, None)


def test_openrouter_probe_keeps_reported_cost() -> None:
    assert _fields(_norm("openrouter", OPENROUTER_PROBE)) == (43, 3, 43, 46, 89, True, 2.73e-05)


@pytest.mark.parametrize("provider", ["groq", "openrouter"])
def test_reasoning_inside_completion_is_not_added_again(provider: str) -> None:
    body = GROQ_PROBE if provider == "groq" else OPENROUTER_PROBE
    call = _norm(provider, body)
    assert call.billable_output_tokens == body["completion_tokens"]
    assert call.visible_output_tokens is not None and call.thinking_tokens is not None
    assert call.visible_output_tokens + call.thinking_tokens == body["completion_tokens"]


# --- missing and extra sub-fields -----------------------------------------------


def test_gemini_missing_thoughts_count_is_zero() -> None:
    # proto3 JSON omits zero-valued fields; total_matches re-checks the reading.
    body = _without(GEMINI_PROBE, "thoughts_token_count")
    body["total_token_count"] = 34
    assert _fields(_norm("gemini", body)) == (31, 3, 0, 3, 34, True, None)


def test_gemini_tool_use_prompt_counts_as_input() -> None:
    body = copy.deepcopy(GEMINI_PROBE)
    body["tool_use_prompt_token_count"] = 5
    body["total_token_count"] = 311
    call = _norm("gemini", body)
    assert call.input_tokens == 36
    assert call.total_matches is True


def test_total_mismatch_is_recorded_not_raised() -> None:
    body = copy.deepcopy(GEMINI_PROBE)
    body["total_token_count"] = 999
    assert _fields(_norm("gemini", body)) == (31, 3, 272, 275, 999, False, None)


def test_gemini_missing_total_is_unknown() -> None:
    call = _norm("gemini", _without(GEMINI_PROBE, "total_token_count"))
    assert call.provider_total_tokens is None
    assert call.total_matches is None


def test_openai_compat_without_details_has_unknown_thinking() -> None:
    call = _norm("groq", _without(GROQ_PROBE, "completion_tokens_details"))
    assert _fields(call) == (97, None, None, 163, 260, True, None)


@pytest.mark.parametrize("provider", ["groq", "openrouter"])
def test_openai_compat_missing_core_field_is_no_usage(provider: str) -> None:
    body = GROQ_PROBE if provider == "groq" else OPENROUTER_PROBE
    response = _response(provider, _without(body, "completion_tokens"))
    assert token_usage.from_response(provider, response) is None


@pytest.mark.parametrize("provider", ["groq", "openrouter", "gemini"])
def test_response_without_usage_is_none(provider: str) -> None:
    attr = "usage_metadata" if provider == "gemini" else "usage"
    response = SimpleNamespace(**{attr: None})
    assert token_usage.from_response(provider, response) is None


@pytest.mark.parametrize(
    ("provider", "cost"),
    [
        ("groq", 1.0),  # only OpenRouter's cost is read
        ("openrouter", None),  # absent
        ("openrouter", "2.73e-05"),  # not a number
        ("openrouter", True),  # bool is not a cost
    ],
    ids=["groq-has-cost", "openrouter-missing", "openrouter-string", "openrouter-bool"],
)
def test_cost_is_only_a_numeric_openrouter_cost(provider: str, cost: object) -> None:
    base = GROQ_PROBE if provider == "groq" else OPENROUTER_PROBE
    body = _without(base, "cost")
    if cost is not None:
        body["cost"] = cost
    assert _norm(provider, body).provider_reported_cost_usd is None


def test_gemini_raw_is_json_mode() -> None:
    raw = _norm("gemini", GEMINI_PROBE).raw
    modality = raw["prompt_tokens_details"][0]["modality"]
    assert type(modality) is str and modality == "TEXT"
    json.dumps(raw)


def test_openrouter_raw_keeps_extra_fields() -> None:
    raw = _norm("openrouter", OPENROUTER_PROBE).raw
    assert raw["cost"] == 2.73e-05
    assert raw["cost_details"]["upstream_inference_prompt_cost"] == 4.3e-06
    assert raw["prompt_tokens_details"]["video_tokens"] == 0


# --- sums -------------------------------------------------------------------------


def _call(
    input_tokens: int,
    visible: int | None,
    thinking: int | None,
    billable: int,
    total: int | None,
    matches: bool | None,
) -> token_usage.CallUsage:
    return token_usage.CallUsage(
        provider="test",
        input_tokens=input_tokens,
        visible_output_tokens=visible,
        thinking_tokens=thinking,
        billable_output_tokens=billable,
        provider_total_tokens=total,
        total_matches=matches,
        provider_reported_cost_usd=None,
        raw={"x": 1},
    )


def _totals(
    with_usage: int,
    without_usage: int,
    input_tokens: int | None = None,
    visible: int | None = None,
    thinking: int | None = None,
    billable: int | None = None,
    total: int | None = None,
    mismatches: int = 0,
) -> token_usage.TaskUsage:
    return {
        "calls_with_usage": with_usage,
        "calls_without_usage": without_usage,
        "input_tokens": input_tokens,
        "visible_output_tokens": visible,
        "thinking_tokens": thinking,
        "billable_output_tokens": billable,
        "provider_total_tokens": total,
        "total_mismatch_calls": mismatches,
    }


MIXED = _totals(2, 1, 41, 3, 272, 280, 326, 1)


def test_summarise_nothing_is_unknown() -> None:
    assert token_usage.summarise([], 0) == _totals(0, 0)


def test_summarise_only_failed_calls_is_unknown_not_zero() -> None:
    assert token_usage.summarise([], 2) == _totals(0, 2)


def test_summarise_sums_usage_calls_and_counts_both() -> None:
    calls = [_call(31, 3, 272, 275, 306, True), _call(10, None, None, 5, 20, False)]
    assert token_usage.summarise(calls, 1) == MIXED


def test_combine_is_none_aware() -> None:
    assert token_usage.combine([MIXED, _totals(0, 2)]) == _totals(2, 3, 41, 3, 272, 280, 326, 1)
    assert token_usage.combine([_totals(0, 2)]) == _totals(0, 2)
    assert token_usage.combine([]) == _totals(0, 0)


def test_trace_line_is_one_json_line() -> None:
    line = token_usage.trace_line(_call(31, 3, 272, 275, 306, True))
    assert line.startswith("  usage: ")
    assert "\n" not in line
    record = json.loads(line.removeprefix("  usage: "))
    assert record["raw"] == {"x": 1}
    assert record["billable_output_tokens"] == 275


def test_format_totals() -> None:
    assert token_usage.format_totals("run total", _totals(1, 0, 97, 10, 153, 163, 260)) == (
        "v2 usage, run total: input 97 tokens, thinking 153 tokens, "
        "billable output 163 tokens; calls with usage 1, without 0"
    )
    assert token_usage.format_totals("run total", _totals(0, 2)) == (
        "v2 usage, run total: input not reported, thinking not reported, "
        "billable output not reported; calls with usage 0, without 2"
    )
