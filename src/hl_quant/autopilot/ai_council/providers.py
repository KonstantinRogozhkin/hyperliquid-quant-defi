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

from pydantic import BaseModel, ConfigDict, Field

from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.http import make_client

MAX_TOOL_ROUNDS = 6
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-pro",
    "claude": "claude-sonnet-4-20250514",
    "gpt": "gpt-4.1",
}
_COST_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini": (1.25, 10.0),
    "claude": (3.0, 15.0),
    "gpt": (2.0, 8.0),
}

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", re.IGNORECASE)


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)


class LLMCallResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str
    model: str
    content: str
    parsed_json: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: int = 0
    input_tokens: int = 0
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


def _estimate_cost_usd(provider: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = _COST_PER_1M_TOKENS.get(provider, (2.0, 10.0))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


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
    def __init__(self, provider: str, model: str, api_key: str, *, timeout_s: float = 60.0) -> None:
        self.provider = provider
        self.model = model
        self._api_key = api_key
        self._timeout_s = timeout_s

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
    """OpenAI Chat Completions client with tool calling."""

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
        tools = _openai_tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        out_tok = 0
        content = ""
        try:
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    resp = client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                        json={"model": self.model, "messages": messages, "tools": tools, "temperature": 0.1},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    in_tok += int(usage.get("prompt_tokens") or 0)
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
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
                error=type(exc).__name__,
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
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
        out_tok = 0
        content = ""
        try:
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    resp = client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={
                            "x-api-key": self._api_key,
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json",
                        },
                        json={
                            "model": self.model,
                            "max_tokens": 2048,
                            "system": system_prompt,
                            "messages": messages,
                            "tools": tools,
                            "temperature": 0.1,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage") or {}
                    in_tok += int(usage.get("input_tokens") or 0)
                    out_tok += int(usage.get("output_tokens") or 0)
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
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
                error=type(exc).__name__,
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
        )


class GeminiClient(_BaseHttpLLMClient):
    """Google Gemini generateContent client with function calling."""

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
                "parameters": t["function"]["parameters"],
            }
            for t in _openai_tool_schemas()
        ]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        tool_records: list[ToolCallRecord] = []
        in_tok = 0
        out_tok = 0
        content = ""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        try:
            with make_client(timeout=self._timeout_s, retries=0) as client:
                for _ in range(max_rounds):
                    resp = client.post(
                        url,
                        headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                        json={
                            "system_instruction": {"parts": [{"text": system_prompt}]},
                            "contents": contents,
                            "tools": [{"function_declarations": decls}],
                            "generationConfig": {"temperature": 0.1},
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    meta = data.get("usageMetadata") or {}
                    in_tok += int(meta.get("promptTokenCount") or 0)
                    out_tok += int(meta.get("candidatesTokenCount") or 0)
                    cand = (data.get("candidates") or [{}])[0]
                    model_content = cand.get("content") or {}
                    parts = model_content.get("parts") or []
                    contents.append({"role": "model", "parts": parts})
                    calls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
                    if not calls:
                        content = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and "text" in p)
                        break
                    resp_parts: list[dict[str, Any]] = []
                    for fc in calls:
                        name = str(fc.get("name") or "")
                        args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                        res, rec = self._run_tool(fn_map, name, args)
                        tool_records.append(rec)
                        resp_parts.append({"functionResponse": {"name": name, "response": {"result": res}}})
                    contents.append({"role": "user", "parts": resp_parts})
        except Exception as exc:  # noqa: BLE001 - provider errors are captured for fail-safe hold
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content="",
                tool_calls=tool_records,
                latency_ms=int((time.monotonic() - t0) * 1000),
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
                error=type(exc).__name__,
            )
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=content,
            parsed_json=extract_json_object(content),
            tool_calls=tool_records,
            latency_ms=int((time.monotonic() - t0) * 1000),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=_estimate_cost_usd(self.provider, in_tok, out_tok),
        )


def build_configured_clients() -> dict[str, LLMClient]:
    """Build LLM clients for providers that have API keys configured in env (never logged)."""
    clients: dict[str, LLMClient] = {}
    gemini_key = env_str("HL_AI_COUNCIL_GEMINI_API_KEY")
    if gemini_key:
        model = env_str("HL_AI_COUNCIL_GEMINI_MODEL", DEFAULT_MODELS["gemini"])
        clients["gemini"] = GeminiClient("gemini", model, gemini_key)
    claude_key = env_str("HL_AI_COUNCIL_ANTHROPIC_API_KEY")
    if claude_key:
        model = env_str("HL_AI_COUNCIL_CLAUDE_MODEL", DEFAULT_MODELS["claude"])
        clients["claude"] = AnthropicClient("claude", model, claude_key)
    gpt_key = env_str("HL_AI_COUNCIL_OPENAI_API_KEY")
    if gpt_key:
        model = env_str("HL_AI_COUNCIL_GPT_MODEL", DEFAULT_MODELS["gpt"])
        clients["gpt"] = OpenAIClient("gpt", model, gpt_key)
    return clients
