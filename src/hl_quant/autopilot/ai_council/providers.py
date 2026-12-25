"""LLM provider clients with multi-turn tool calling, token/cost accounting, and strict JSON parsing.

Uses ``hl_quant.common.http.make_client`` (explicit timeout, zero retries) and
``hl_quant.common.env.env_str`` (never direct ``os.environ`` reads). API keys are never logged.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import re
import time
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.http import make_client

MAX_TOOL_ROUNDS = 12
# Thinking counts toward ``max_tokens``: a small limit cuts the decision JSON off.
ANTHROPIC_MAX_TOKENS = 16_000
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-neon",
    "claude": "claude-sonnet-4-6",
    "gpt": "gpt-5.4",
}
_COST_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini": (1.25, 10.0),
    "claude": (3.0, 15.0),
    "gpt": (2.5, 10.0),
}
_MODEL_COST_TIERS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("nano", (0.10, 0.40)),
    ("flash-lite", (0.10, 0.40)),
    ("flash", (0.30, 2.50)),
    ("mini", (0.40, 1.60)),
    ("haiku", (0.80, 4.00)),
    ("opus-5", (4.0, 20.0)),
    ("opus", (15.0, 75.0)),
    ("gpt-6.3", (8.0, 40.0)),
    ("gpt-6", (8.0, 40.0)),
)
_ANTHROPIC_V5_RE = re.compile(r"-(?:5(?:$|-))")
_TEMPERATURE_UNSUPPORTED_OPENAI_PREFIXES: tuple[str, ...] = ("gpt-5.5", "gpt-5.6", "gpt-6", "o1", "o3", "o4")

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", re.IGNORECASE)


_SAFE_ERROR_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe_error_token(raw: Any) -> str:
    """Keep only a short identifier-like token (never free-form provider messages)."""
    return _SAFE_ERROR_TOKEN_RE.sub("", str(raw or ""))[:48]


class AnswerTruncated(RuntimeError):
    """The model ran into ``max_tokens`` before it finished its answer."""


class AnswerRefused(RuntimeError):
    """The model declined to answer (``stop_reason=refusal``)."""


def describe_provider_error(exc: BaseException) -> str:
    """Return a log-safe provider error label such as ``HTTPStatusError:429:RESOURCE_EXHAUSTED``.

    Only the exception class, the HTTP status code and the provider's machine-readable error code
    (Google ``error.status``, OpenAI ``error.code``/``error.type``, Anthropic ``error.type``) are kept.
    Human-readable messages, URLs and request bodies are dropped so API keys can never leak.
    """
    name = type(exc).__name__
    if not isinstance(exc, httpx.HTTPStatusError):
        return name
    status = getattr(exc.response, "status_code", 0)
    label = f"{name}:{int(status)}" if status else name
    code = ""
    try:
        body = exc.response.json()
    except Exception:  # noqa: BLE001 - non-JSON error bodies only lose the optional code
        body = None
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        code = _safe_error_token(err.get("status") or err.get("code") or err.get("type"))
    return f"{label}:{code}" if code and not code.isdigit() else label



class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    # Computed by the client and put into the prompt: the model did not call the tool.
    precomputed: bool = False


class LLMCallResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str
    model: str
    content: str
    parsed_json: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


class LLMClient(Protocol):
    provider: str
    model: str

    def generate_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult: ...


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the final JSON object from raw or fenced LLM output."""
    raw = (text or "").strip()
    if not raw:
        return {}
    candidates = [raw]
    match = _JSON_BLOCK_RE.search(raw)
    if match:
        candidates.append(match.group(1))
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_exc = exc
    if last_exc is not None:
        note_degraded(__name__, "extract_json_object", last_exc)
    return {}


def _estimate_cost_usd(
    provider: str,
    input_tokens: int,
    output_tokens: int,
    *,
    model: str = "",
    cached_input_tokens: int = 0,
) -> float:
    low = model.lower()
    in_rate, out_rate = _COST_PER_1M_TOKENS.get(provider, (2.0, 10.0))
    for marker, rates in _MODEL_COST_TIERS:
        if marker in low:
            in_rate, out_rate = rates
            break
    total_in = max(0, int(input_tokens))
    cached = max(0, min(int(cached_input_tokens), total_in))
    uncached = total_in - cached
    in_cost = uncached * in_rate + cached * (in_rate * 0.05)
    out_cost = max(0, int(output_tokens)) * out_rate
    return round((in_cost + out_cost) / 1_000_000.0, 6)


def supports_temperature(provider: str, model: str) -> bool:
    """Return False for model families that reject explicit ``temperature`` with HTTP 400."""
    prov = provider.strip().lower()
    low = model.strip().lower()
    if prov in ("gpt", "openai"):
        return not low.startswith(_TEMPERATURE_UNSUPPORTED_OPENAI_PREFIXES)
    if prov in ("claude", "anthropic"):
        return _ANTHROPIC_V5_RE.search(low) is None
    return True


def parse_model_spec_with_effort(spec: str) -> tuple[str, str | None, str | None]:
    """Parse ``provider[:model][@effort]`` into ``(canonical_provider, explicit_model, effort)``."""
    raw = spec.strip()
    effort: str | None = None
    if "@" in raw:
        raw, effort_raw = raw.rsplit("@", 1)
        effort = effort_raw.strip().lower() or None
    if ":" in raw:
        prov_raw, model_raw = raw.split(":", 1)
        prov = prov_raw.strip().lower()
        model = model_raw.strip() or None
    else:
        prov = raw.lower()
        model = None
    alias_map = {"openai": "gpt", "anthropic": "claude", "google": "gemini"}
    return alias_map.get(prov, prov), model, effort


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``provider`` or ``provider:model`` (stripping optional ``@effort``)."""
    prov, model, _effort = parse_model_spec_with_effort(spec)
    return prov, model


def _is_temperature_rejection(resp: Any) -> bool:
    return getattr(resp, "status_code", 0) == 400 and "temperature" in str(getattr(resp, "text", "") or "").lower()


def uses_openai_responses_api(model: str) -> bool:
    """Return True for OpenAI model families that require ``/v1/responses`` for function tools."""
    low = model.strip().lower()
    return low.startswith("gpt-6") or "-codex" in low or low.endswith("-pro") or "-pro-" in low


def _is_responses_api_redirect(resp: Any) -> bool:
    status = getattr(resp, "status_code", 0)
    return status in (400, 404) and "v1/responses" in str(getattr(resp, "text", "") or "").lower()


def _openai_responses_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "parameters": t["function"]["parameters"],
        }
        for t in _openai_tool_schemas()
    ]


def _tool_map(toolset: QuantToolset) -> dict[str, Callable[..., dict[str, Any]]]:
    return {fn.__name__: fn for fn in toolset.as_tool_functions()}


def _openai_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_sleeve_history",
                "description": "Inspect historical performance, drawdown, fee drag, and H1/H2 stability of one sleeve.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sleeve_id": {"type": "string"},
                        "window_days": {"type": "integer", "default": 30},
                    },
                    "required": ["sleeve_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compute_correlation_matrix",
                "description": "Compute pairwise correlation matrix and effective independent bets N_eff.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sleeve_ids": {"type": "array", "items": {"type": "string"}},
                        "window_days": {"type": "integer", "default": 30},
                    },
                    "required": ["sleeve_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "simulate_allocation",
                "description": "Simulate expected APR, Sharpe, rebalance cost, payback, 2x cost stress, and risk validation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_weights": {"type": "object", "additionalProperties": {"type": "number"}},
                    },
                    "required": ["candidate_weights"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stress_test_portfolio",
                "description": "Stress-test candidate weights under funding_flip_negative, vol_spike_3x, top_sleeve_dd_5pct, or cost_2x.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_weights": {"type": "object", "additionalProperties": {"type": "number"}},
                        "scenario": {"type": "string", "default": "funding_flip_negative"},
                    },
                    "required": ["candidate_weights"],
                },
            },
        },
    ]


class _BaseHttpLLMClient:
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        *,
        timeout_s: float = 90.0,
        reasoning_effort: str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._reasoning_effort = reasoning_effort

    def _run_tool(self, fn_map: dict[str, Callable[..., dict[str, Any]]], name: str, args: dict[str, Any]) -> tuple[dict[str, Any], ToolCallRecord]:
        fn = fn_map.get(name)
        if fn is None:
            res: dict[str, Any] = {"error": f"unknown_tool:{name}"}
        else:
            try:
                res = fn(**args)
            except Exception as exc:  # noqa: BLE001 - tool error returned to LLM safely
                res = {"error": f"tool_error:{type(exc).__name__}"}
        summary = {k: v for k, v in res.items() if k != "validation"}
        return res, ToolCallRecord(name=name, arguments=args, result_summary=summary)


class OpenAIClient(_BaseHttpLLMClient):
    """OpenAI Chat Completions and Responses API client with multi-turn tool calling."""

    def _generate_via_responses(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult:
        t0 = time.monotonic()
        fn_map = _tool_map(toolset)
        tools = _openai_responses_tool_schemas()
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        cached_in_tok = 0
        out_tok = 0
        content = ""
        prev_id: str | None = None
        next_input: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        try:
            send_temp = supports_temperature(self.provider, self.model)
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    payload: dict[str, Any] = {
                        "model": self.model,
                        "instructions": system_prompt,
                        "input": next_input,
                        "tools": tools,
                    }
                    if prev_id:
                        payload["previous_response_id"] = prev_id
                    if self._reasoning_effort:
                        payload["reasoning"] = {"effort": self._reasoning_effort}
                    if send_temp:
                        payload["temperature"] = 0.1
                    resp = client.post(
                        "https://api.openai.com/v1/responses",
                        headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                        json=payload,
                    )
                    if send_temp and _is_temperature_rejection(resp):
                        send_temp = False
                        payload.pop("temperature", None)
                        resp = client.post(
                            "https://api.openai.com/v1/responses",
                            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                            json=payload,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    in_tok += int(usage.get("input_tokens") or 0)
                    in_details = usage.get("input_tokens_details") or {}
                    if isinstance(in_details, dict):
                        cached_in_tok += int(in_details.get("cached_tokens") or 0)
                    out_tok += int(usage.get("output_tokens") or 0)
                    output_items = data.get("output") or []
                    fcs = [item for item in output_items if isinstance(item, dict) and item.get("type") == "function_call"]
                    if not fcs:
                        texts = [
                            str(part.get("text") or "")
                            for item in output_items
                            if isinstance(item, dict) and item.get("type") == "message"
                            for part in (item.get("content") or [])
                            if isinstance(part, dict) and part.get("type") == "output_text"
                        ]
                        content = "\n".join(texts).strip() or str(data.get("output_text") or "")
                        break
                    prev_id = str(data.get("id") or "")
                    next_input = []
                    for fc in fcs:
                        name = str(fc.get("name") or "")
                        args = extract_json_object(str(fc.get("arguments") or "{}"))
                        res, rec = self._run_tool(fn_map, name, args)
                        tool_records.append(rec)
                        next_input.append(
                            {
                                "type": "function_call_output",
                                "call_id": str(fc.get("call_id") or ""),
                                "output": json.dumps(res),
                            }
                        )
        except Exception as exc:  # noqa: BLE001 - provider errors are captured for fail-safe hold
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                input_tokens=in_tok,
                cached_input_tokens=cached_in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(
                    self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
                ),
                error=describe_provider_error(exc),
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            cached_input_tokens=cached_in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(
                self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
            ),
        )

    def generate_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult:
        if uses_openai_responses_api(self.model):
            return self._generate_via_responses(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                toolset=toolset,
                max_rounds=max_rounds,
            )
        t0 = time.monotonic()
        fn_map = _tool_map(toolset)
        tools = _openai_tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        cached_in_tok = 0
        out_tok = 0
        content = ""
        try:
            send_temp = supports_temperature(self.provider, self.model)
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for round_idx in range(max_rounds):
                    payload: dict[str, Any] = {"model": self.model, "messages": messages, "tools": tools}
                    if send_temp:
                        payload["temperature"] = 0.1
                    resp = client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                        json=payload,
                    )
                    if round_idx == 0 and _is_responses_api_redirect(resp):
                        return self._generate_via_responses(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            toolset=toolset,
                            max_rounds=max_rounds,
                        )
                    if send_temp and _is_temperature_rejection(resp):
                        send_temp = False
                        payload.pop("temperature", None)
                        resp = client.post(
                            "https://api.openai.com/v1/chat/completions",
                            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                            json=payload,
                        )
                        if round_idx == 0 and _is_responses_api_redirect(resp):
                            return self._generate_via_responses(
                                system_prompt=system_prompt,
                                user_prompt=user_prompt,
                                toolset=toolset,
                                max_rounds=max_rounds,
                            )
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    in_tok += int(usage.get("prompt_tokens") or 0)
                    prompt_details = usage.get("prompt_tokens_details") or {}
                    if isinstance(prompt_details, dict):
                        cached_in_tok += int(prompt_details.get("cached_tokens") or 0)
                    out_tok += int(usage.get("completion_tokens") or 0)
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    messages.append(msg)
                    calls = msg.get("tool_calls") or []
                    if not calls:
                        content = str(msg.get("content") or "")
                        break
                    for call in calls:
                        fn_info = call.get("function") or {}
                        name = str(fn_info.get("name") or "")
                        args = extract_json_object(str(fn_info.get("arguments") or "{}"))
                        res, rec = self._run_tool(fn_map, name, args)
                        tool_records.append(rec)
                        messages.append(
                            {"role": "tool", "tool_call_id": str(call.get("id") or ""), "content": json.dumps(res)}
                        )
        except Exception as exc:  # noqa: BLE001 - provider errors are captured for fail-safe hold
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                input_tokens=in_tok,
                cached_input_tokens=cached_in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(
                    self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
                ),
                error=describe_provider_error(exc),
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            cached_input_tokens=cached_in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(
                self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
            ),
        )


class AnthropicClient(_BaseHttpLLMClient):
    """Anthropic Messages API client with tool calling."""

    def generate_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult:
        t0 = time.monotonic()
        fn_map = _tool_map(toolset)
        tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in _openai_tool_schemas()
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        cached_in_tok = 0
        out_tok = 0
        content = ""
        try:
            send_temp = supports_temperature(self.provider, self.model)
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    payload: dict[str, Any] = {
                        "model": self.model,
                        "max_tokens": ANTHROPIC_MAX_TOKENS,
                        "system": system_prompt,
                        "messages": messages,
                        "tools": tools,
                    }
                    if send_temp:
                        payload["temperature"] = 0.1
                    resp = client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={
                            "x-api-key": self._api_key,
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json",
                        },
                        json=payload,
                    )
                    if send_temp and _is_temperature_rejection(resp):
                        send_temp = False
                        payload.pop("temperature", None)
                        resp = client.post(
                            "https://api.anthropic.com/v1/messages",
                            headers={
                                "x-api-key": self._api_key,
                                "anthropic-version": "2023-06-01",
                                "content-type": "application/json",
                            },
                            json=payload,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    uncached_in = int(usage.get("input_tokens") or 0)
                    cache_read = int(usage.get("cache_read_input_tokens") or 0)
                    in_tok += uncached_in + cache_read
                    cached_in_tok += cache_read
                    out_tok += int(usage.get("output_tokens") or 0)
                    # A cut or refused answer is a provider failure, not a model that wrote bad JSON.
                    if data.get("stop_reason") == "max_tokens":
                        raise AnswerTruncated
                    if data.get("stop_reason") == "refusal":
                        raise AnswerRefused
                    blocks = data.get("content") or []
                    messages.append({"role": "assistant", "content": blocks})
                    tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
                    if not tool_uses:
                        content = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
                        break
                    results_content: list[dict[str, Any]] = []
                    for tu in tool_uses:
                        name = str(tu.get("name") or "")
                        raw_args = tu.get("input")
                        args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
                        res, rec = self._run_tool(fn_map, name, args)
                        tool_records.append(rec)
                        results_content.append(
                            {"type": "tool_result", "tool_use_id": str(tu.get("id") or ""), "content": json.dumps(res)}
                        )
                    messages.append({"role": "user", "content": results_content})
        except Exception as exc:  # noqa: BLE001 - provider errors are captured for fail-safe hold
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                input_tokens=in_tok,
                cached_input_tokens=cached_in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(
                    self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
                ),
                error=describe_provider_error(exc),
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            cached_input_tokens=cached_in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(
                self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
            ),
        )


class GeminiClient(_BaseHttpLLMClient):
    """Google Gemini generateContent client with native JSON Schema function calling & thinkingLevel."""

    def generate_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        toolset: QuantToolset,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> LLMCallResult:
        t0 = time.monotonic()
        fn_map = _tool_map(toolset)
        decls = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parametersJsonSchema": t["function"]["parameters"],
            }
            for t in _openai_tool_schemas()
        ]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        cached_in_tok = 0
        out_tok = 0
        content = ""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: dict[str, Any] = {}
        if self._reasoning_effort:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self._reasoning_effort.upper()}
        elif not self.model.lower().startswith("gemini-4"):
            gen_cfg["temperature"] = 0.1
        try:
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    req_body: dict[str, Any] = {
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": contents,
                        "tools": [{"function_declarations": decls}],
                    }
                    if gen_cfg:
                        req_body["generationConfig"] = gen_cfg
                    resp = client.post(
                        url,
                        headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                        json=req_body,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    meta = data.get("usageMetadata") or {}
                    in_tok += int(meta.get("promptTokenCount") or 0)
                    out_tok += int(meta.get("candidatesTokenCount") or 0) + int(meta.get("thoughtsTokenCount") or 0)
                    cand = (data.get("candidates") or [{}])[0]
                    model_content = cand.get("content") or {}
                    parts = model_content.get("parts") or []
                    contents.append({"role": "model", "parts": parts})
                    calls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
                    if not calls:
                        content = "\n".join(
                            str(p.get("text") or "")
                            for p in parts
                            if isinstance(p, dict) and "text" in p and not p.get("thought")
                        )
                        break
                    resp_parts: list[dict[str, Any]] = []
                    for fc in calls:
                        name = str(fc.get("name") or "")
                        args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                        res, rec = self._run_tool(fn_map, name, args)
                        tool_records.append(rec)
                        fr: dict[str, Any] = {"name": name, "response": {"result": res}}
                        if fc.get("id"):
                            fr["id"] = fc["id"]
                        resp_parts.append({"functionResponse": fr})
                    contents.append({"role": "user", "parts": resp_parts})
        except Exception as exc:  # noqa: BLE001 - provider errors are captured for fail-safe hold
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                input_tokens=in_tok,
                cached_input_tokens=cached_in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(
                    self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
                ),
                error=describe_provider_error(exc),
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            cached_input_tokens=cached_in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(
                self.provider, in_tok, out_tok, model=self.model, cached_input_tokens=cached_in_tok
            ),
        )


def _make_client_for_provider(
    provider: str,
    model_override: str | None = None,
    *,
    reasoning_effort: str | None = None,
) -> LLMClient | None:
    if provider == "gemini":
        backend = env_str("HL_AI_COUNCIL_GEMINI_BACKEND", "auto").strip().lower()
        cli_model_override = env_str("HL_AI_COUNCIL_GEMINI_CLI_MODEL", "").strip() or None
        if backend in ("cli", "auto"):
            from hl_quant.autopilot.ai_council.gemini_cli import (
                GeminiCliClient,
                has_gemini_cli_oauth_creds,
                resolve_gemini_cli_bin,
            )

            cli_bin = resolve_gemini_cli_bin()
            if cli_bin and (backend == "cli" or has_gemini_cli_oauth_creds()):
                cli_model = (
                    cli_model_override
                    or model_override
                    or env_str("HL_AI_COUNCIL_GEMINI_MODEL", DEFAULT_MODELS["gemini"])
                )
                return GeminiCliClient(
                    model=cli_model,
                    cli_bin=cli_bin,
                    reasoning_effort=reasoning_effort,
                    allow_default_model_fallback=(cli_model_override is None),
                )
            if backend == "cli":
                return None
        key = env_str("HL_AI_COUNCIL_GEMINI_API_KEY")
        if not key:
            return None
        model = model_override or env_str("HL_AI_COUNCIL_GEMINI_MODEL", DEFAULT_MODELS["gemini"])
        return GeminiClient("gemini", model, key, reasoning_effort=reasoning_effort)
    if provider == "claude":
        key = env_str("HL_AI_COUNCIL_ANTHROPIC_API_KEY")
        if not key:
            return None
        model = model_override or env_str("HL_AI_COUNCIL_CLAUDE_MODEL", DEFAULT_MODELS["claude"])
        return AnthropicClient("claude", model, key, reasoning_effort=reasoning_effort)
    if provider == "gpt":
        key = env_str("HL_AI_COUNCIL_OPENAI_API_KEY")
        if not key:
            return None
        model = model_override or env_str("HL_AI_COUNCIL_GPT_MODEL", DEFAULT_MODELS["gpt"])
        return OpenAIClient("gpt", model, key, reasoning_effort=reasoning_effort)
    return None


def build_client_for_spec(spec: str) -> LLMClient | None:
    """Build an LLM client for ``provider[:model][@effort]`` using env keys (never logged)."""
    provider, model_override, effort = parse_model_spec_with_effort(spec)
    return _make_client_for_provider(provider, model_override=model_override, reasoning_effort=effort)


def build_configured_clients() -> dict[str, LLMClient]:
    """Build LLM clients for providers that have API keys configured in env (never logged)."""
    clients: dict[str, LLMClient] = {}
    for prov in ("gemini", "claude", "gpt"):
        cli = _make_client_for_provider(prov)
        if cli is not None:
            clients[prov] = cli
    return clients
