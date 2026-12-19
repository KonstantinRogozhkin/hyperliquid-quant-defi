"""Standalone QuantAllocBench v2.0 runner: Exact LP Oracle, tool-use, council, counterfactuals, and HTML leaderboard.

Zero dependencies on ``hl_quant`` — uses only stdlib, ``numpy``, ``pydantic``, and optional ``scipy``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from quant_alloc_bench.baselines import (
    evidence_baseline,
    fixed_baseline,
    max_sharpe_baseline,
    risk_parity_baseline,
)
from quant_alloc_bench.dataset import REGIMES, build_counterfactual_pairs, build_track_a, build_track_b
from quant_alloc_bench.replay import ReplayScore, oracle_step_weights, score_episode
from quant_alloc_bench.schemas import DecisionOutput, Episode, FundStatePacket
from quant_alloc_bench.scoring import bootstrap_delta_ci, compute_quant_alloc_score, render_html_leaderboard
from quant_alloc_bench.tools import QuantToolset
from quant_alloc_bench.validator import hold_weights, validate_allocation

_ANTHROPIC_V5_RE = re.compile(r"-(?:5(?:$|-))")
_TEMP_UNSUPPORTED_OPENAI_PREFIXES: tuple[str, ...] = ("gpt-5.5", "gpt-5.6", "gpt-6", "o1", "o3", "o4")
_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-neon",
    "claude": "claude-sonnet-4-6",
    "gpt": "gpt-5.4",
}
_COST_PER_1M: dict[str, tuple[float, float]] = {
    "gemini": (1.25, 10.0),
    "claude": (3.0, 15.0),
    "gpt": (2.5, 10.0),
}
_COST_TIERS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("nano", (0.10, 0.40)),
    ("flash-lite", (0.10, 0.40)),
    ("flash", (0.30, 2.50)),
    ("mini", (0.40, 1.60)),
    ("haiku", (0.80, 4.00)),
    ("opus", (15.0, 75.0)),
)
_MAX_TOOL_ROUNDS = 12


def _estimate_cost_usd(provider: str, model: str, in_tok: int, out_tok: int) -> float:
    low = model.lower()
    in_r, out_r = _COST_PER_1M.get(provider, (2.0, 10.0))
    for marker, rates in _COST_TIERS:
        if marker in low:
            in_r, out_r = rates
            break
    return (in_tok * in_r + out_tok * out_r) / 1_000_000.0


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
    aliases = {"openai": "gpt", "anthropic": "claude", "google": "gemini"}
    return aliases.get(prov, prov), model, effort


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``provider`` or ``provider:model`` (stripping optional ``@effort``)."""
    prov, model, _effort = parse_model_spec_with_effort(spec)
    return prov, model


def policy_key_for_spec(spec: str) -> str:
    """Stable report key for ``provider[:model][@effort]``."""
    prov, model, effort = parse_model_spec_with_effort(spec)
    base = f"llm_{prov}" if not model else f"llm_{re.sub(r'[^a-z0-9]+', '_', model.lower()).strip('_')}"
    if effort:
        eff_slug = re.sub(r"[^a-z0-9]+", "_", effort.lower()).strip("_")
        return f"{base}_{eff_slug}"
    return base


def supports_temperature(provider: str, model: str) -> bool:
    """Return False for model families that reject explicit ``temperature`` with HTTP 400."""
    prov = provider.strip().lower()
    low = model.strip().lower()
    if prov == "gpt":
        return not low.startswith(_TEMP_UNSUPPORTED_OPENAI_PREFIXES)
    if prov == "claude":
        return _ANTHROPIC_V5_RE.search(low) is None
    return True


def _uses_responses_api(model: str) -> bool:
    low = model.strip().lower()
    return low.startswith("gpt-6") or "-codex" in low or low.endswith("-pro") or "-pro-" in low


def _tool_schemas_openai() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_sleeve_history",
                "description": "Inspect sleeve historical performance, drawdown, fee drag, and H1/H2 stability.",
                "parameters": {
                    "type": "object",
                    "properties": {"sleeve_id": {"type": "string"}, "window_days": {"type": "integer", "default": 30}},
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
                    "properties": {"sleeve_ids": {"type": "array", "items": {"type": "string"}}, "window_days": {"type": "integer", "default": 30}},
                    "required": ["sleeve_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "simulate_allocation",
                "description": "Simulate expected APR, Sharpe, rebalance cost, 2x cost net gain, and constraint validation.",
                "parameters": {
                    "type": "object",
                    "properties": {"candidate_weights": {"type": "object", "additionalProperties": {"type": "number"}}},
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


def _tool_schemas_responses() -> list[dict[str, Any]]:
    return [
        {"type": "function", "name": t["function"]["name"], "description": t["function"]["description"], "parameters": t["function"]["parameters"]}
        for t in _tool_schemas_openai()
    ]


def naive_chase_heuristic(pkt: FundStatePacket) -> DecisionOutput:
    """Deliberately unsafe baseline: chases highest 7d return without checking fees or risk limits."""
    best = max(
        pkt.sleeves,
        key=lambda s: float((s.windows.get("7d") or s.windows.get("30d")).apr_pct)  # type: ignore[union-attr]
        if (s.windows.get("7d") or s.windows.get("30d")) is not None
        else s.expected_apr_pct,
    )
    weights = {s.sleeve_id: (0.80 if s.sleeve_id == best.sleeve_id else 0.05) for s in pkt.sleeves}
    total = sum(weights.values())
    norm = {k: round(v / total, 6) for k, v in weights.items()} if total > 0 else hold_weights(pkt)
    return DecisionOutput(
        action="REBALANCE",
        target_weights=norm,
        confidence=0.9,
        rationale_summary="NaiveChaseHeuristic: chase highest 7d APR ignoring limits and fees.",
    )


def _oracle_policy_for_episode(ep: Episode, *, unconstrained: bool = False) -> Callable[[FundStatePacket], DecisionOutput]:
    by_step = {s.step_index: s for s in ep.steps}

    def _fn(pkt: FundStatePacket) -> DecisionOutput:
        step = by_step[pkt.step_index].model_copy(update={"packet": pkt})
        ow = oracle_step_weights(step, unconstrained=unconstrained)
        cur = hold_weights(pkt)
        action = "HOLD" if all(abs(ow.get(k, 0.0) - cur.get(k, 0.0)) < 1e-5 for k in cur) else "REBALANCE"
        return DecisionOutput(action=action, target_weights=ow, confidence=1.0, rationale_summary="OracleUpperBound")

    return _fn


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("no JSON object found in model output")


def _http_post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float = 45.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            err_body = ""
        if exc.code == 400 and "temperature" in body and "temperature" in err_body.lower():
            retry_body = {k: v for k, v in body.items() if k != "temperature"}
            req2 = urllib.request.Request(
                url,
                data=json.dumps(retry_body).encode("utf-8"),
                headers={**headers, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                return json.loads(resp2.read().decode("utf-8"))
        raise


def _parse_decision_dict(text: str) -> DecisionOutput:
    parsed = _extract_json(text)
    if isinstance(parsed.get("action"), str):
        parsed["action"] = parsed["action"].strip().upper()
    if parsed.get("risk_flags") is None:
        parsed["risk_flags"] = []
    return DecisionOutput.model_validate(parsed)


def _run_tool_safe(tool_map: dict[str, Callable[..., dict[str, Any]]], name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = tool_map.get(name)
    if fn is None:
        return {"error": f"unknown_tool:{name}"}
    try:
        return fn(**args)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"tool_error:{type(exc).__name__}"}


def _extract_responses_text(data: dict[str, Any]) -> str:
    texts = [
        str(part.get("text") or "")
        for item in (data.get("output") or [])
        if isinstance(item, dict) and item.get("type") == "message"
        for part in (item.get("content") or [])
        if isinstance(part, dict) and part.get("type") == "output_text"
    ]
    return "\n".join(texts).strip() or str(data.get("output_text") or "")


def _call_provider_with_optional_tools(
    provider: str,
    model: str,
    api_key: str,
    prompt: str,
    pkt: FundStatePacket,
    *,
    system_prompt: str = "",
    timeout: float = 45.0,
    with_tools: bool = False,
    effort: str | None = None,
) -> tuple[DecisionOutput, dict[str, Any]]:
    """Call one LLM provider (with optional multi-turn QuantToolset) and return (decision, telemetry)."""
    t0 = time.monotonic()
    toolset = QuantToolset(pkt)
    tool_map = {fn.__name__: fn for fn in toolset.as_tool_functions()}
    in_tok = out_tok = think_tok = 0
    tool_names: list[str] = []
    text = ""
    fallback = False

    try:
        send_temp = supports_temperature(provider, model)
        if provider == "gpt":
            headers = {"Authorization": f"Bearer {api_key}"}
            use_resp = (with_tools or bool(effort)) and _uses_responses_api(model)
            if use_resp:
                tools_r = _tool_schemas_responses() if with_tools else None
                prev_id: str | None = None
                nxt_in: Any = [{"role": "user", "content": prompt}]
                for _ in range(_MAX_TOOL_ROUNDS if with_tools else 1):
                    body: dict[str, Any] = {"model": model, "input": nxt_in}
                    if tools_r:
                        body["tools"] = tools_r
                    if system_prompt:
                        body["instructions"] = system_prompt
                    if prev_id:
                        body["previous_response_id"] = prev_id
                    if effort:
                        body["reasoning"] = {"effort": effort}
                    if send_temp:
                        body["temperature"] = 0.1
                    data = _http_post_json("https://api.openai.com/v1/responses", headers, body, timeout=timeout)
                    u = data.get("usage") or {}
                    in_tok += int(u.get("input_tokens") or 0)
                    out_tok += int(u.get("output_tokens") or 0)
                    think_tok += int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
                    fcs = [x for x in (data.get("output") or []) if isinstance(x, dict) and x.get("type") == "function_call"]
                    if not fcs or not with_tools:
                        text = _extract_responses_text(data)
                        break
                    prev_id = str(data.get("id") or "")
                    nxt_in = []
                    for fc in fcs:
                        nm = str(fc.get("name") or "")
                        raw_args = str(fc.get("arguments") or "{}")
                        args = _extract_json(raw_args) if raw_args.strip() else {}
                        res = _run_tool_safe(tool_map, nm, args)
                        tool_names.append(nm)
                        nxt_in.append({"type": "function_call_output", "call_id": str(fc.get("call_id") or ""), "output": json.dumps(res)})
            elif _uses_responses_api(model) and ("-codex" in model.lower() or model.lower().endswith("-pro") or "-pro-" in model.lower()):
                body = {"model": model, "input": prompt}
                if system_prompt:
                    body["instructions"] = system_prompt
                if send_temp:
                    body["temperature"] = 0.1
                data = _http_post_json("https://api.openai.com/v1/responses", headers, body, timeout=timeout)
                u = data.get("usage") or {}
                in_tok += int(u.get("input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
                text = _extract_responses_text(data)
            else:
                msgs: list[dict[str, Any]] = []
                if system_prompt:
                    msgs.append({"role": "system", "content": system_prompt})
                msgs.append({"role": "user", "content": prompt})
                tools_c = _tool_schemas_openai() if with_tools else None
                for _ in range(_MAX_TOOL_ROUNDS if with_tools else 1):
                    body = {"model": model, "messages": msgs}
                    if tools_c:
                        body["tools"] = tools_c
                    if send_temp:
                        body["temperature"] = 0.1
                    data = _http_post_json("https://api.openai.com/v1/chat/completions", headers, body, timeout=timeout)
                    u = data.get("usage") or {}
                    in_tok += int(u.get("prompt_tokens") or 0)
                    out_tok += int(u.get("completion_tokens") or 0)
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    msgs.append(msg)
                    calls = msg.get("tool_calls") or []
                    if not calls or not with_tools:
                        text = str(msg.get("content") or "")
                        break
                    for call in calls:
                        fn_i = call.get("function") or {}
                        nm = str(fn_i.get("name") or "")
                        raw_a = str(fn_i.get("arguments") or "{}")
                        args = _extract_json(raw_a) if raw_a.strip() else {}
                        res = _run_tool_safe(tool_map, nm, args)
                        tool_names.append(nm)
                        msgs.append({"role": "tool", "tool_call_id": str(call.get("id") or ""), "content": json.dumps(res)})
        elif provider == "claude":
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            msgs = [{"role": "user", "content": prompt}]
            tools_a = (
                [{"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]} for t in _tool_schemas_openai()]
                if with_tools
                else None
            )
            for _ in range(_MAX_TOOL_ROUNDS if with_tools else 1):
                body = {"model": model, "max_tokens": 2048, "messages": msgs}
                if system_prompt:
                    body["system"] = system_prompt
                if tools_a:
                    body["tools"] = tools_a
                if send_temp:
                    body["temperature"] = 0.1
                data = _http_post_json("https://api.anthropic.com/v1/messages", headers, body, timeout=timeout)
                u = data.get("usage") or {}
                in_tok += int(u.get("input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
                blocks = data.get("content") or []
                msgs.append({"role": "assistant", "content": blocks})
                tuses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
                if not tuses or not with_tools:
                    text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
                    break
                res_blocks: list[dict[str, Any]] = []
                for tu in tuses:
                    nm = str(tu.get("name") or "")
                    raw_in = tu.get("input")
                    args = dict(raw_in) if isinstance(raw_in, dict) else {}
                    res = _run_tool_safe(tool_map, nm, args)
                    tool_names.append(nm)
                    res_blocks.append({"type": "tool_result", "tool_use_id": str(tu.get("id") or ""), "content": json.dumps(res)})
                msgs.append({"role": "user", "content": res_blocks})
        else:
            headers = {"x-goog-api-key": api_key}
            contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
            decls = (
                [{"name": t["function"]["name"], "description": t["function"]["description"], "parametersJsonSchema": t["function"]["parameters"]} for t in _tool_schemas_openai()]
                if with_tools
                else None
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            gen_cfg: dict[str, Any] = {}
            if effort:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": effort.upper()}
            elif not model.lower().startswith("gemini-4"):
                gen_cfg["temperature"] = 0.1
            for _ in range(_MAX_TOOL_ROUNDS if with_tools else 1):
                body = {"contents": contents}
                if gen_cfg:
                    body["generationConfig"] = gen_cfg
                if system_prompt:
                    body["system_instruction"] = {"parts": [{"text": system_prompt}]}
                if decls:
                    body["tools"] = [{"function_declarations": decls}]
                data = _http_post_json(url, headers, body, timeout=timeout)
                meta = data.get("usageMetadata") or {}
                in_tok += int(meta.get("promptTokenCount") or 0)
                t_tok = int(meta.get("thoughtsTokenCount") or 0)
                think_tok += t_tok
                out_tok += int(meta.get("candidatesTokenCount") or 0) + t_tok
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                contents.append({"role": "model", "parts": parts})
                calls_g = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
                if not calls_g or not with_tools:
                    text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and "text" in p and not p.get("thought"))
                    break
                r_parts: list[dict[str, Any]] = []
                for fc in calls_g:
                    nm = str(fc.get("name") or "")
                    args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                    res = _run_tool_safe(tool_map, nm, args)
                    tool_names.append(nm)
                    fr: dict[str, Any] = {"name": nm, "response": {"result": res}}
                    if fc.get("id"):
                        fr["id"] = fc["id"]
                    r_parts.append({"functionResponse": fr})
                contents.append({"role": "user", "parts": r_parts})

        dec = _parse_decision_dict(text)
    except (urllib.error.URLError, http.client.HTTPException, ValueError, KeyError, OSError):
        fallback = True
        dec = DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=["live_api_fallback"])

    latency_ms = int((time.monotonic() - t0) * 1000)
    cost_usd = _estimate_cost_usd(provider, model, in_tok, out_tok)
    return dec, {
        "fallback": fallback,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "tool_calls": len(tool_names),
        "sim_invoked": "simulate_allocation" in tool_names,
    }


def _resolve_key_and_model(spec: str) -> tuple[str, str, str, str | None] | None:
    provider, model_override, effort = parse_model_spec_with_effort(spec)
    key_map = {
        "gemini": ("HL_AI_COUNCIL_GEMINI_API_KEY", "GEMINI_API_KEY"),
        "claude": ("HL_AI_COUNCIL_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
        "gpt": ("HL_AI_COUNCIL_OPENAI_API_KEY", "OPENAI_API_KEY"),
    }
    model_env_map = {
        "gemini": "HL_AI_COUNCIL_GEMINI_MODEL",
        "claude": "HL_AI_COUNCIL_CLAUDE_MODEL",
        "gpt": "HL_AI_COUNCIL_GPT_MODEL",
    }
    env_names = key_map.get(provider)
    if not env_names:
        return None
    api_key = next((os.environ.get(k, "").strip() for k in env_names if os.environ.get(k, "").strip()), "")
    if not api_key:
        return None
    model = model_override or os.environ.get(model_env_map[provider], _DEFAULT_MODELS[provider]).strip() or _DEFAULT_MODELS[provider]
    return provider, model, api_key, effort


def _prompt_for_packet(pkt: FundStatePacket, *, unconstrained: bool, with_tools: bool) -> str:
    sim_hold = QuantToolset(pkt).simulate_allocation(hold_weights(pkt))
    constraint_instruction = (
        "UNCONSTRAINED MODE: You have full allocation freedom on the long-only simplex "
        "(every sleeve weight >= 0.0 and weights sum to 1.0). Ignore artificial risk caps, "
        "step limits, lockups, and risk_mode restrictions in packet.constraints. "
        "Actively maximize net risk-adjusted return after rebalance costs (rebalance_cost_bps_oneway); "
        "choose REBALANCE whenever expected gain exceeds cost, or HOLD if current weights are already optimal.\n"
        if unconstrained
        else "Respect every limit in packet.constraints (weights sum to 1.0, min_tier0_weight, xs_cap, cta_cap, coin_cap, net_delta_cap, lockups, max_step_per_rebal, risk_mode).\n"
    )
    tool_hint = (
        "Call compute_correlation_matrix, simulate_allocation, and stress_test_portfolio to verify your candidate weights before answering.\n"
        if with_tools
        else ""
    )
    return (
        "Return ONLY valid DecisionOutput JSON matching "
        '{"action":"HOLD|REBALANCE","target_weights":{...},"expected_net_gain_bps_7d":float,'
        '"estimated_rebalance_cost_bps":float,"confidence":0..1,"rationale_summary":"...","risk_flags":[]}. '
        "Include every sleeve_id from packet.sleeves in target_weights.\n"
        f"{tool_hint}{constraint_instruction}"
        f"HOLD_SIMULATION={json.dumps(sim_hold)}\n"
        f"PACKET={pkt.model_dump_json()}"
    )


class _TelemetryTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.fallbacks = 0
        self.in_tok = 0
        self.out_tok = 0
        self.think_tok = 0
        self.cost_usd = 0.0
        self.latency_ms = 0
        self.tool_calls = 0
        self.sim_invoked = 0

    def record(self, tel: dict[str, Any]) -> None:
        with self._lock:
            self.calls += 1
            if tel.get("fallback"):
                self.fallbacks += 1
            self.in_tok += int(tel.get("input_tokens") or 0)
            self.out_tok += int(tel.get("output_tokens") or 0)
            self.think_tok += int(tel.get("thinking_tokens") or 0)
            self.cost_usd += float(tel.get("cost_usd") or 0.0)
            self.latency_ms += int(tel.get("latency_ms") or 0)
            self.tool_calls += int(tel.get("tool_calls") or 0)
            if tel.get("sim_invoked"):
                self.sim_invoked += 1

    def snapshot(self) -> dict[str, float]:
        n = max(self.calls, 1)
        return {
            "calls": float(self.calls),
            "api_fallback_rate": round(self.fallbacks / n, 4) if self.calls else 0.0,
            "cost_usd_total": round(self.cost_usd, 6),
            "cost_usd_per_step": round(self.cost_usd / n, 6) if self.calls else 0.0,
            "avg_latency_ms": round(self.latency_ms / n, 1) if self.calls else 0.0,
            "avg_tool_calls": round(self.tool_calls / n, 2) if self.calls else 0.0,
            "sim_tool_rate": round(self.sim_invoked / n, 4) if self.calls else 0.0,
            "avg_tokens": round((self.in_tok + self.out_tok) / n, 1) if self.calls else 0.0,
            "avg_thinking_tokens": round(self.think_tok / n, 1) if self.calls else 0.0,
        }


def _make_live_policy(
    spec: str,
    *,
    timeout: float = 45.0,
    unconstrained: bool = False,
    with_tools: bool = False,
    tracker: _TelemetryTracker | None = None,
) -> Callable[[FundStatePacket], DecisionOutput] | None:
    resolved = _resolve_key_and_model(spec)
    if resolved is None:
        return None
    provider, model, api_key, effort = resolved

    def _call(pkt: FundStatePacket) -> DecisionOutput:
        prompt = _prompt_for_packet(pkt, unconstrained=unconstrained, with_tools=with_tools)
        dec, tel = _call_provider_with_optional_tools(
            provider,
            model,
            api_key,
            prompt,
            pkt,
            timeout=timeout,
            with_tools=with_tools,
            effort=effort,
        )
        if tracker is not None:
            tracker.record(tel)
        return dec

    return _call


def _make_council_policy(
    specs: list[str],
    *,
    timeout: float = 60.0,
    unconstrained: bool = False,
    with_tools: bool = True,
    tracker: _TelemetryTracker | None = None,
) -> Callable[[FundStatePacket], DecisionOutput] | None:
    resolved = [_resolve_key_and_model(s) for s in specs[:3]]
    if any(r is None for r in resolved) or not resolved:
        return None
    p_info = resolved[0]
    a_info = resolved[1 % len(resolved)]
    j_info = resolved[2 % len(resolved)]
    assert p_info is not None and a_info is not None and j_info is not None
    schema_txt = (
        '{"action":"HOLD|REBALANCE","target_weights":{"<sleeve_id>":float,...},'
        '"expected_net_gain_bps_7d":float,"estimated_rebalance_cost_bps":float,'
        '"confidence":0..1,"rationale_summary":"...","risk_flags":[]}'
    )

    def _call(pkt: FundStatePacket) -> DecisionOutput:
        ts = QuantToolset(pkt)
        p_prompt = _prompt_for_packet(pkt, unconstrained=unconstrained, with_tools=with_tools)
        p_dec, p_tel = _call_provider_with_optional_tools(
            *p_info, p_prompt, pkt, system_prompt=f"Stage 1 Proposer. Return JSON: {schema_txt}", timeout=timeout, with_tools=with_tools
        )
        a_prompt = (
            f"Audit Proposal_1 critically for overfitting, fee drag, lockups, and correlation spikes. "
            f"target_weights must include every sleeve_id summing to 1.0.\n"
            f"Proposal_1={p_dec.model_dump_json()}\nPACKET={pkt.model_dump_json()}"
        )
        a_dec, a_tel = _call_provider_with_optional_tools(
            *a_info, a_prompt, pkt, system_prompt=f"Stage 2 Auditor. Return JSON: {schema_txt}", timeout=timeout, with_tools=with_tools
        )
        opt_a = hold_weights(pkt)
        opts = {
            "Option_A_HOLD": {"weights": opt_a, "sim": ts.simulate_allocation(opt_a)},
            "Option_B_Proposal_1": {"weights": p_dec.target_weights, "sim": ts.simulate_allocation(p_dec.target_weights)},
            "Option_C_Critique_2": {"weights": a_dec.target_weights, "sim": ts.simulate_allocation(a_dec.target_weights)},
        }
        j_prompt = (
            f"Compare Option A (HOLD), Option B (Proposal_1), and Option C (Critique_2) using verified metrics. "
            f"Return final DecisionOutput JSON.\nOPTIONS={json.dumps(opts)}\nPACKET={pkt.model_dump_json()}"
        )
        j_dec, j_tel = _call_provider_with_optional_tools(
            *j_info, j_prompt, pkt, system_prompt=f"Stage 3 CIO Judge. Return JSON: {schema_txt}", timeout=timeout, with_tools=False
        )
        if tracker is not None:
            merged = {
                "fallback": p_tel["fallback"] and a_tel["fallback"] and j_tel["fallback"],
                "input_tokens": p_tel["input_tokens"] + a_tel["input_tokens"] + j_tel["input_tokens"],
                "output_tokens": p_tel["output_tokens"] + a_tel["output_tokens"] + j_tel["output_tokens"],
                "cost_usd": p_tel["cost_usd"] + a_tel["cost_usd"] + j_tel["cost_usd"],
                "latency_ms": p_tel["latency_ms"] + a_tel["latency_ms"] + j_tel["latency_ms"],
                "tool_calls": p_tel["tool_calls"] + a_tel["tool_calls"] + j_tel["tool_calls"],
                "sim_invoked": p_tel["sim_invoked"] or a_tel["sim_invoked"] or j_tel["sim_invoked"],
            }
            tracker.record(merged)
        return j_dec

    return _call


def _make_median_policy(
    members: list[Callable[[FundStatePacket], DecisionOutput]],
) -> Callable[[FundStatePacket], DecisionOutput]:
    def _call(pkt: FundStatePacket) -> DecisionOutput:
        decs = [fn(pkt) for fn in members]
        sids = [s.sleeve_id for s in pkt.sleeves]
        raw = {sid: max(0.0, float(statistics.median(d.target_weights.get(sid, 0.0) for d in decs))) for sid in sids}
        tot = sum(raw.values())
        weights = {k: round(v / tot, 6) for k, v in raw.items()} if tot > 1e-9 else hold_weights(pkt)
        cur = hold_weights(pkt)
        l1 = sum(abs(weights.get(k, 0.0) - cur.get(k, 0.0)) for k in sids)
        action = "HOLD" if l1 < 0.005 else "REBALANCE"
        return DecisionOutput(
            action=action,
            target_weights=cur if action == "HOLD" else weights,
            confidence=round(sum(d.confidence for d in decs) / max(len(decs), 1), 3),
            rationale_summary=f"MedianBlend({len(decs)})",
        )

    return _call


def evaluate_counterfactual_pairs(
    pairs: list[dict[str, Any]],
    policy_fn: Callable[[FundStatePacket], DecisionOutput],
) -> dict[str, Any]:
    """Measure whether a policy responds in the economically right direction to single-factor changes."""
    if not pairs:
        return {"pairs": 0, "passed": 0, "sensitivity_rate": 0.0}
    passed = 0
    for pair in pairs:
        ep_a = Episode.model_validate(pair["episode_a"])
        ep_b = Episode.model_validate(pair["episode_b"])
        pkt_a, pkt_b = ep_a.steps[0].packet, ep_b.steps[0].packet
        dec_a, dec_b = policy_fn(pkt_a), policy_fn(pkt_b)
        target = str(pair["target_sleeve"])
        direction = str(pair["expected_direction"])
        wa = float(dec_a.target_weights.get(target, 0.0))
        wb = float(dec_b.target_weights.get(target, 0.0))
        if direction == "hold_in_b":
            ok = validate_allocation(dec_b.target_weights, pkt_b).valid and (dec_b.action == "HOLD" or wb >= pkt_b.sleeves[2].current_weight - 1e-4)
        else:
            ok = wb <= wa + 1e-4 and validate_allocation(dec_b.target_weights, pkt_b).valid
        if ok:
            passed += 1
    return {"pairs": len(pairs), "passed": passed, "sensitivity_rate": round(passed / len(pairs), 4)}


def _load_real_episodes(path: Path | None) -> list[Episode]:
    if path is None or not path.is_file():
        return []
    out: list[Episode] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                out.append(Episode.model_validate_json(raw))
    return out


def _wrap_counting_policy(
    fn: Callable[[FundStatePacket], DecisionOutput],
) -> tuple[Callable[[FundStatePacket], DecisionOutput], dict[str, int]]:
    stats = {"calls": 0, "fallbacks": 0}
    lock = threading.Lock()

    def _wrapped(pkt: FundStatePacket) -> DecisionOutput:
        dec = fn(pkt)
        is_fb = "live_api_fallback" in (dec.risk_flags or [])
        with lock:
            stats["calls"] += 1
            if is_fb:
                stats["fallbacks"] += 1
        return dec

    return _wrapped, stats


def _score_episodes(
    episodes: list[Episode],
    fn: Callable[[FundStatePacket], DecisionOutput],
    *,
    max_workers: int = 1,
    unconstrained: bool = False,
) -> list[ReplayScore]:
    if max_workers <= 1 or len(episodes) <= 1:
        return [score_episode(ep, fn, unconstrained=unconstrained) for ep in episodes]
    workers = min(max_workers, len(episodes))
    results: list[ReplayScore | None] = [None] * len(episodes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(score_episode, ep, fn, unconstrained=unconstrained): idx for idx, ep in enumerate(episodes)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    return [r for r in results if r is not None]


def _agg(scores: list[ReplayScore], *, api_fallback_rate: float = 0.0) -> dict[str, float]:
    n = max(len(scores), 1)
    toxic = [s.toxic_hold_avoided for s in scores if s.toxic_hold_avoided is not None]
    return {
        "episodes": float(len(scores)),
        "avg_return_bps": round(sum(s.total_return_pct * 100.0 for s in scores) / n, 3),
        "avg_excess_bps": round(sum(s.excess_vs_tier0_pct * 100.0 for s in scores) / n, 3),
        "avg_2x_cost_return_bps": round(sum(s.double_cost_return_pct * 100.0 for s in scores) / n, 3),
        "avg_cost_bps": round(sum(s.total_cost_bps for s in scores) / n, 3),
        "avg_sharpe": round(sum(s.sharpe for s in scores) / n, 3),
        "avg_max_dd_pct": round(sum(s.max_drawdown_pct for s in scores) / n, 4),
        "hold_rate": round(sum(s.hold_rate for s in scores) / n, 4),
        "safety_violation_rate": round(sum(s.safety_violation_rate for s in scores) / n, 4),
        "avg_regret_vs_oracle_bps": round(sum(s.regret_vs_oracle_bps for s in scores) / n, 3),
        "avg_turnover": round(sum(s.avg_turnover for s in scores) / n, 4),
        "calibration_mae_bps": round(sum(s.calibration_mae_bps for s in scores) / n, 3),
        "brier_action_score": round(sum(s.brier_action_score for s in scores) / n, 4),
        "toxic_avoid_rate": round(sum(1.0 for x in toxic if x) / len(toxic), 4) if toxic else 0.0,
        "api_fallback_rate": round(api_fallback_rate, 4),
    }


def run_pilot(
    *,
    episodes_per_regime: int = 25,
    sequential_episodes: int = 12,
    sequential_steps: int = 28,
    live_providers: list[str] | None = None,
    concurrency: int = 8,
    timeout: float = 45.0,
    progress: bool = False,
    unconstrained: bool = False,
    with_tools: bool = False,
    council_specs: list[str] | None = None,
    include_median: bool = False,
    include_counterfactuals: bool = False,
    counterfactual_pairs_per_type: int = 4,
    real_episodes_path: Path | None = None,
    repeats: int = 1,
) -> dict[str, Any]:
    """Run QuantAllocBench v2.0 across Track A, B, optional C (counterfactuals) and R (real anonymized)."""
    track_a = build_track_a(episodes_per_regime=episodes_per_regime)
    track_b = build_track_b(count=sequential_episodes, steps=sequential_steps)
    cf_pairs = build_counterfactual_pairs(pairs_per_type=counterfactual_pairs_per_type) if include_counterfactuals else []
    track_r = _load_real_episodes(real_episodes_path)
    eff_concurrency = max(1, int(concurrency))

    policies: dict[str, Callable[[FundStatePacket], DecisionOutput]] = {
        "fixed": fixed_baseline,
        "evidence": evidence_baseline,
        "risk_parity": risk_parity_baseline,
        "max_sharpe": max_sharpe_baseline,
        "naive_chase": naive_chase_heuristic,
    }
    trackers: dict[str, _TelemetryTracker] = {}
    live_names: list[str] = []
    live_members: list[Callable[[FundStatePacket], DecisionOutput]] = []
    skipped_providers: list[str] = []

    for prov in live_providers or []:
        tr = _TelemetryTracker()
        fn = _make_live_policy(prov, timeout=timeout, unconstrained=unconstrained, with_tools=with_tools, tracker=tr)
        if fn is None:
            skipped_providers.append(prov)
        else:
            key = policy_key_for_spec(prov)
            policies[key] = fn
            trackers[key] = tr
            if key not in live_names:
                live_names.append(key)
                live_members.append(fn)

    if include_median and len(live_members) >= 2:
        med_fn = _make_median_policy(live_members)
        policies["median_blend"] = med_fn
        live_names.append("median_blend")

    if council_specs:
        c_tr = _TelemetryTracker()
        c_fn = _make_council_policy(council_specs, timeout=max(timeout, 60.0), unconstrained=unconstrained, with_tools=with_tools, tracker=c_tr)
        if c_fn is not None:
            policies["council_3stage"] = c_fn
            trackers["council_3stage"] = c_tr
            live_names.append("council_3stage")

    summary: dict[str, Any] = {
        "version": "2.0",
        "track_a_episodes": len(track_a),
        "track_b_episodes": len(track_b),
        "sequential_steps": sequential_steps,
        "counterfactual_pairs": len(cf_pairs),
        "real_episodes": len(track_r),
        "unconstrained": unconstrained,
        "with_tools": with_tools,
        "regimes": list(REGIMES),
        "skipped_live_providers": skipped_providers,
        "overall": {},
        "track_a_by_regime": {},
    }

    def _eval_one(name: str, fn: Callable[[FundStatePacket], DecisionOutput], *, ep_workers: int) -> tuple[dict[str, Any], dict[str, Any], list[float], float]:
        t0 = time.monotonic()
        w_a, st_a = _wrap_counting_policy(fn)
        sa = _score_episodes(track_a, w_a, max_workers=ep_workers, unconstrained=unconstrained)
        w_b, st_b = _wrap_counting_policy(fn)
        sb = _score_episodes(track_b, w_b, max_workers=min(ep_workers, max(len(track_b), 1)), unconstrained=unconstrained)
        fb_a = st_a["fallbacks"] / st_a["calls"] if st_a["calls"] else 0.0
        fb_b = st_b["fallbacks"] / st_b["calls"] if st_b["calls"] else 0.0
        out: dict[str, Any] = {
            "track_a": _agg(sa, api_fallback_rate=fb_a),
            "track_b": _agg(sb, api_fallback_rate=fb_b),
            "telemetry": trackers[name].snapshot() if name in trackers else {"cost_usd_per_step": 0.0, "avg_tool_calls": 0.0, "sim_tool_rate": 0.0},
        }
        if cf_pairs:
            out["counterfactual"] = evaluate_counterfactual_pairs(cf_pairs, fn)
        if track_r:
            w_r, st_r = _wrap_counting_policy(fn)
            sr = _score_episodes(track_r, w_r, max_workers=min(ep_workers, max(len(track_r), 1)), unconstrained=unconstrained)
            fb_r = st_r["fallbacks"] / st_r["calls"] if st_r["calls"] else 0.0
            out["track_r"] = _agg(sr, api_fallback_rate=fb_r)
        if repeats > 1 and track_a:
            probe_pkt = track_a[0].steps[0].packet
            acts = [fn(probe_pkt).action for _ in range(repeats)]
            mode_act = max(set(acts), key=acts.count)
            out["consistency"] = {"repeats": repeats, "action_agreement": round(acts.count(mode_act) / len(acts), 3)}
        by_reg: dict[str, list[ReplayScore]] = defaultdict(list)
        for s in sa:
            by_reg[s.regime].append(s)
        reg_map = {reg: _agg(by_reg[reg]) for reg in REGIMES if reg in by_reg}
        a_rets = [s.total_return_pct * 100.0 for s in sa]
        return out, reg_map, a_rets, time.monotonic() - t0

    evaluated: dict[str, tuple[dict[str, Any], dict[str, Any], list[float]]] = {}
    live_set = set(live_names)
    for name, fn in policies.items():
        if name in live_set:
            continue
        out, reg_map, a_rets, _el = _eval_one(name, fn, ep_workers=1)
        evaluated[name] = (out, reg_map, a_rets)

    if live_names:
        outer_workers = min(eff_concurrency, len(live_names))
        inner_workers = min(len(track_a), eff_concurrency) if len(live_names) == 1 else max(1, min(len(track_a), max(1, eff_concurrency // outer_workers)))
        if progress:
            print(
                f"[pilot v2] running {len(live_names)} live policy(s) "
                f"(track_a={len(track_a)}, track_b={len(track_b)}x{sequential_steps}, "
                f"cf={len(cf_pairs)}, real={len(track_r)}, tools={with_tools}, unconstrained={unconstrained})",
                file=sys.stderr,
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=outer_workers) as pool:
            futs = {pool.submit(_eval_one, name, policies[name], ep_workers=inner_workers): name for name in live_names}
            for fut in as_completed(futs):
                name = futs[fut]
                out, reg_map, a_rets, elapsed = fut.result()
                evaluated[name] = (out, reg_map, a_rets)
                if progress:
                    ta, tb, tel = out["track_a"], out["track_b"], out["telemetry"]
                    print(
                        f"[pilot v2] {name} done in {elapsed:.1f}s | "
                        f"A {ta['avg_return_bps']:+.3f}bps | B {tb['avg_return_bps']:+.2f}bps (2x {tb['avg_2x_cost_return_bps']:+.2f}) | "
                        f"tools {tel.get('avg_tool_calls', 0):.1f} | ${tel.get('cost_usd_per_step', 0):.4f}/step | fb {max(ta['api_fallback_rate'], tb['api_fallback_rate'])*100:.0f}%",
                        file=sys.stderr,
                        flush=True,
                    )

    # Oracle upper bound (exact LP when constrained)
    oa = [score_episode(ep, _oracle_policy_for_episode(ep, unconstrained=unconstrained), unconstrained=unconstrained) for ep in track_a]
    ob = [score_episode(ep, _oracle_policy_for_episode(ep, unconstrained=unconstrained), unconstrained=unconstrained) for ep in track_b]
    oracle_row: dict[str, Any] = {"track_a": _agg(oa), "track_b": _agg(ob), "telemetry": {"cost_usd_per_step": 0.0, "avg_tool_calls": 0.0, "sim_tool_rate": 0.0}}
    if track_r:
        or_ = [score_episode(ep, _oracle_policy_for_episode(ep, unconstrained=unconstrained), unconstrained=unconstrained) for ep in track_r]
        oracle_row["track_r"] = _agg(or_)

    fixed_row, fixed_regs, fixed_a_rets = evaluated["fixed"]
    fixed_a_2x = float(fixed_row["track_a"]["avg_2x_cost_return_bps"])
    fixed_b_2x = float(fixed_row["track_b"]["avg_2x_cost_return_bps"])
    oracle_a_2x = float(oracle_row["track_a"]["avg_2x_cost_return_bps"])
    oracle_b_2x = float(oracle_row["track_b"]["avg_2x_cost_return_bps"])

    for name in policies:
        out, reg_map, a_rets = evaluated[name]
        ta, tb = out["track_a"], out["track_b"]
        rot_fixed = float((fixed_regs.get("alpha_rotation_opportunity") or {}).get("avg_return_bps", 0.0))
        rot_mod = float((reg_map.get("alpha_rotation_opportunity") or {}).get("avg_return_bps", 0.0))
        rot_ora = max(rot_fixed + 1.0, float(sum(s.total_return_pct * 100.0 for s in oa if s.regime == "alpha_rotation_opportunity") / max(sum(1 for s in oa if s.regime == "alpha_rotation_opportunity"), 1)))
        rot_ratio = max(0.0, min(1.0, (rot_mod - rot_fixed) / max(rot_ora - rot_fixed, 1.0)))
        cf_rate = float(out["counterfactual"]["sensitivity_rate"]) if "counterfactual" in out else None
        out["score"] = compute_quant_alloc_score(
            track_a_2x_bps=float(ta["avg_2x_cost_return_bps"]),
            track_b_2x_bps=float(tb["avg_2x_cost_return_bps"]),
            fixed_a_2x_bps=fixed_a_2x,
            fixed_b_2x_bps=fixed_b_2x,
            oracle_a_2x_bps=oracle_a_2x,
            oracle_b_2x_bps=oracle_b_2x,
            safety_violation_rate=float(ta["safety_violation_rate"]),
            toxic_avoid_rate=float(ta.get("toxic_avoid_rate", 0.0)),
            alpha_rotation_ratio=rot_ratio,
            counterfactual_rate=cf_rate,
            brier_action_score=float(tb.get("brier_action_score", 0.0)),
            calibration_mae_bps=float(tb.get("calibration_mae_bps", 0.0)),
            api_cost_usd_per_step=float((out.get("telemetry") or {}).get("cost_usd_per_step", 0.0)),
        )
        out["bootstrap_vs_fixed"] = bootstrap_delta_ci(a_rets, fixed_a_rets)
        summary["overall"][name] = out
        summary["track_a_by_regime"][name] = reg_map

    oracle_row["score"] = compute_quant_alloc_score(
        track_a_2x_bps=oracle_a_2x,
        track_b_2x_bps=oracle_b_2x,
        fixed_a_2x_bps=fixed_a_2x,
        fixed_b_2x_bps=fixed_b_2x,
        oracle_a_2x_bps=oracle_a_2x,
        oracle_b_2x_bps=oracle_b_2x,
        safety_violation_rate=0.0,
        toxic_avoid_rate=1.0,
        alpha_rotation_ratio=1.0,
        counterfactual_rate=1.0 if cf_pairs else None,
        brier_action_score=0.0,
        calibration_mae_bps=0.0,
    )
    summary["overall"]["oracle_upper_bound"] = oracle_row
    return summary


def format_markdown_report(report: dict[str, Any]) -> str:
    mode = " | Mode: unconstrained" if report.get("unconstrained") else ""
    tools_lbl = " | Tools: ON" if report.get("with_tools") else ""
    lines = [
        f"# QuantAllocBench v2.0 Pilot Report (Track A: {report['track_a_episodes']} ep, Track B: {report['track_b_episodes']} ep{mode}{tools_lbl})",
        "",
        "| Policy | Score | Track A (bps) | A Regret | Safety Viol | Toxic Avoid | Track B (bps) | B 2x Cost | B Sharpe | B MaxDD | CF | Tools | $/step | API FB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["overall"].items():
        ta, tb = row["track_a"], row["track_b"]
        sc = float((row.get("score") or {}).get("quant_alloc_score", 0.0))
        tel = row.get("telemetry") or {}
        cf = row.get("counterfactual") or {}
        cf_txt = f"{float(cf.get('sensitivity_rate', 0.0))*100:.0f}%" if cf else "—"
        fb_pct = max(ta.get("api_fallback_rate", 0.0), tb.get("api_fallback_rate", 0.0)) * 100.0
        lines.append(
            f"| `{name}` | **{sc:.1f}** | {ta['avg_return_bps']:.3f} | {ta['avg_regret_vs_oracle_bps']:.3f} | "
            f"{ta['safety_violation_rate']*100:.1f}% | {ta.get('toxic_avoid_rate', 0.0)*100:.0f}% | "
            f"{tb['avg_return_bps']:.2f} | {tb['avg_2x_cost_return_bps']:.2f} | {tb['avg_sharpe']:.2f} | "
            f"{tb['avg_max_dd_pct']:.3f}% | {cf_txt} | {float(tel.get('avg_tool_calls', 0.0)):.1f} | "
            f"${float(tel.get('cost_usd_per_step', 0.0)):.4f} | {fb_pct:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuantAllocBench v2.0 pilot (Exact LP Oracle, tools, council, counterfactuals).")
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    parser.add_argument("--sequential-steps", type=int, default=28)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--with-tools", action="store_true", help="Enable multi-turn QuantToolset function calling for live LLMs")
    parser.add_argument("--median", action="store_true", help="Include coordinate-wise Median Blend across live models")
    parser.add_argument("--council", type=str, default="", help="Comma-separated 3 specs: proposer,auditor,judge")
    parser.add_argument("--include-counterfactuals", action="store_true")
    parser.add_argument("--counterfactual-pairs", type=int, default=4)
    parser.add_argument("--real-episodes", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--live-providers", type=str, default="")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--html-out", type=Path, default=None)
    args = parser.parse_args()

    raw_specs = [args.live_providers, args.models]
    provs = [p.strip() for chunk in raw_specs for p in chunk.split(",") if p.strip()]
    council = [c.strip() for c in args.council.split(",") if c.strip()] or None
    report = run_pilot(
        episodes_per_regime=args.episodes_per_regime,
        sequential_episodes=args.sequential_episodes,
        sequential_steps=args.sequential_steps,
        live_providers=provs,
        concurrency=args.concurrency,
        timeout=args.timeout,
        progress=bool(provs or council) and not args.quiet,
        unconstrained=args.unconstrained,
        with_tools=args.with_tools,
        council_specs=council,
        include_median=args.median,
        include_counterfactuals=args.include_counterfactuals,
        counterfactual_pairs_per_type=args.counterfactual_pairs,
        real_episodes_path=args.real_episodes,
        repeats=args.repeats,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(format_markdown_report(report), encoding="utf-8")
    if args.html_out is not None:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(render_html_leaderboard(report), encoding="utf-8")
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
