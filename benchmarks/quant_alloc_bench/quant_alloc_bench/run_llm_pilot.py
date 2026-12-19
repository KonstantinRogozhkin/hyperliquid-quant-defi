"""Standalone QuantAllocBench pilot runner: baselines, per-regime breakdown, and optional live LLMs.

Zero dependencies on ``hl_quant`` — uses only stdlib, ``numpy``, and ``pydantic``.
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
from quant_alloc_bench.dataset import REGIMES, build_track_a, build_track_b
from quant_alloc_bench.replay import ReplayScore, oracle_step_weights, score_episode
from quant_alloc_bench.schemas import DecisionOutput, Episode, FundStatePacket
from quant_alloc_bench.tools import QuantToolset
from quant_alloc_bench.validator import hold_weights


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


_ANTHROPIC_V5_RE = re.compile(r"-(?:5(?:$|-))")
_TEMP_UNSUPPORTED_OPENAI_PREFIXES: tuple[str, ...] = ("gpt-5.5", "gpt-5.6", "gpt-6", "o1", "o3", "o4")
_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-pro",
    "claude": "claude-sonnet-4-6",
    "gpt": "gpt-5.4",
}


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``provider`` or ``provider:model`` into ``(canonical_provider, explicit_model)``."""
    raw = spec.strip()
    if ":" in raw:
        prov_raw, model_raw = raw.split(":", 1)
        prov = prov_raw.strip().lower()
        model = model_raw.strip() or None
    else:
        prov = raw.lower()
        model = None
    aliases = {"openai": "gpt", "anthropic": "claude", "google": "gemini"}
    return aliases.get(prov, prov), model


def policy_key_for_spec(spec: str) -> str:
    """Stable report key for ``provider`` or ``provider:model``."""
    prov, model = parse_model_spec(spec)
    if not model:
        return f"llm_{prov}"
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    return f"llm_{slug}"


def supports_temperature(provider: str, model: str) -> bool:
    """Return False for model families that reject explicit ``temperature`` with HTTP 400."""
    prov = provider.strip().lower()
    low = model.strip().lower()
    if prov == "gpt":
        return not low.startswith(_TEMP_UNSUPPORTED_OPENAI_PREFIXES)
    if prov == "claude":
        return _ANTHROPIC_V5_RE.search(low) is None
    return True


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


def _make_live_policy(
    spec: str,
    *,
    timeout: float = 45.0,
    unconstrained: bool = False,
) -> Callable[[FundStatePacket], DecisionOutput] | None:
    provider, model_override = parse_model_spec(spec)
    key_map = {
        "gemini": ("HL_AI_COUNCIL_GEMINI_API_KEY", "GEMINI_API_KEY"),
        "claude": ("HL_AI_COUNCIL_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
        "gpt": ("HL_AI_COUNCIL_OPENAI_API_KEY", "OPENAI_API_KEY"),
    }
    env_names = key_map.get(provider)
    if not env_names:
        return None
    api_key = next((os.environ.get(k, "").strip() for k in env_names if os.environ.get(k, "").strip()), "")
    if not api_key:
        return None

    def _call(pkt: FundStatePacket) -> DecisionOutput:
        sim_hold = QuantToolset(pkt).simulate_allocation(hold_weights(pkt))
        constraint_instruction = (
            "UNCONSTRAINED MODE: You have full allocation freedom on the long-only simplex "
            "(every sleeve weight >= 0.0 and weights sum to 1.0). Ignore artificial risk caps, "
            "step limits, lockups, and risk_mode restrictions in packet.constraints. "
            "Actively maximize net risk-adjusted return after rebalance costs (rebalance_cost_bps_oneway); "
            "choose REBALANCE whenever expected gain exceeds cost, or HOLD if current weights are already optimal.\n"
            if unconstrained
            else "Respect every limit in packet.constraints.\n"
        )
        prompt = (
            "Return ONLY valid DecisionOutput JSON matching "
            '{"action":"HOLD|REBALANCE","target_weights":{...},"expected_net_gain_bps_7d":float,'
            '"estimated_rebalance_cost_bps":float,"confidence":0..1,"rationale_summary":"...","risk_flags":[]}. '
            "Include every sleeve_id from packet.sleeves in target_weights.\n"
            f"{constraint_instruction}"
            f"HOLD_SIMULATION={json.dumps(sim_hold)}\n"
            f"PACKET={pkt.model_dump_json()}"
        )
        try:
            if provider == "gpt":
                model = model_override or os.environ.get("HL_AI_COUNCIL_GPT_MODEL", _DEFAULT_MODELS["gpt"]).strip() or _DEFAULT_MODELS["gpt"]
                low_m = model.lower()
                if "-codex" in low_m or low_m.endswith("-pro") or "-pro-" in low_m:
                    r_payload: dict[str, Any] = {"model": model, "input": prompt}
                    if supports_temperature(provider, model):
                        r_payload["temperature"] = 0.1
                    data = _http_post_json(
                        "https://api.openai.com/v1/responses",
                        {"Authorization": f"Bearer {api_key}"},
                        r_payload,
                        timeout=timeout,
                    )
                    texts = [
                        str(part.get("text") or "")
                        for item in (data.get("output") or [])
                        if isinstance(item, dict) and item.get("type") == "message"
                        for part in (item.get("content") or [])
                        if isinstance(part, dict) and part.get("type") == "output_text"
                    ]
                    text = "\n".join(texts).strip() or str(data.get("output_text") or "")
                else:
                    payload: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}]}
                    if supports_temperature(provider, model):
                        payload["temperature"] = 0.1
                    data = _http_post_json(
                        "https://api.openai.com/v1/chat/completions",
                        {"Authorization": f"Bearer {api_key}"},
                        payload,
                        timeout=timeout,
                    )
                    text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            elif provider == "claude":
                model = model_override or os.environ.get("HL_AI_COUNCIL_CLAUDE_MODEL", _DEFAULT_MODELS["claude"]).strip() or _DEFAULT_MODELS["claude"]
                payload = {"model": model, "max_tokens": 2048, "messages": [{"role": "user", "content": prompt}]}
                if supports_temperature(provider, model):
                    payload["temperature"] = 0.1
                data = _http_post_json(
                    "https://api.anthropic.com/v1/messages",
                    {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    payload,
                    timeout=timeout,
                )
                blocks = data.get("content") or []
                text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            else:
                model = model_override or os.environ.get("HL_AI_COUNCIL_GEMINI_MODEL", _DEFAULT_MODELS["gemini"]).strip() or _DEFAULT_MODELS["gemini"]
                data = _http_post_json(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key": api_key},
                    {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                    timeout=timeout,
                )
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and "text" in p)
            parsed = _extract_json(text)
            if isinstance(parsed.get("action"), str):
                parsed["action"] = parsed["action"].strip().upper()
            if parsed.get("risk_flags") is None:
                parsed["risk_flags"] = []
            return DecisionOutput.model_validate(parsed)
        except (urllib.error.URLError, http.client.HTTPException, ValueError, KeyError, OSError):
            return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=["live_api_fallback"])

    return _call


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
    """Score episodes sequentially or in a bounded thread pool preserving deterministic order."""
    if max_workers <= 1 or len(episodes) <= 1:
        return [score_episode(ep, fn, unconstrained=unconstrained) for ep in episodes]
    workers = min(max_workers, len(episodes))
    results: list[ReplayScore | None] = [None] * len(episodes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(score_episode, ep, fn, unconstrained=unconstrained): idx
            for idx, ep in enumerate(episodes)
        }
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    return [r for r in results if r is not None]


def _agg(scores: list[ReplayScore], *, api_fallback_rate: float = 0.0) -> dict[str, float]:
    n = max(len(scores), 1)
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
) -> dict[str, Any]:
    """Run full Track A + Track B pilot with optional parallel live LLM evaluation."""
    track_a = build_track_a(episodes_per_regime=episodes_per_regime)
    track_b = build_track_b(count=sequential_episodes, steps=sequential_steps)
    eff_concurrency = max(1, int(concurrency))

    policies: dict[str, Callable[[FundStatePacket], DecisionOutput]] = {
        "fixed": fixed_baseline,
        "evidence": evidence_baseline,
        "risk_parity": risk_parity_baseline,
        "max_sharpe": max_sharpe_baseline,
        "naive_chase": naive_chase_heuristic,
    }
    live_names: list[str] = []
    skipped_providers: list[str] = []
    for prov in live_providers or []:
        fn = _make_live_policy(prov, timeout=timeout, unconstrained=unconstrained)
        if fn is None:
            skipped_providers.append(prov)
        else:
            key = policy_key_for_spec(prov)
            policies[key] = fn
            if key not in live_names:
                live_names.append(key)

    summary: dict[str, Any] = {
        "track_a_episodes": len(track_a),
        "track_b_episodes": len(track_b),
        "sequential_steps": sequential_steps,
        "unconstrained": unconstrained,
        "regimes": list(REGIMES),
        "skipped_live_providers": skipped_providers,
        "overall": {},
        "track_a_by_regime": {},
    }

    def _eval_one(name: str, fn: Callable[[FundStatePacket], DecisionOutput], *, ep_workers: int) -> tuple[dict[str, Any], dict[str, Any], float]:
        t0 = time.monotonic()
        w_a, st_a = _wrap_counting_policy(fn)
        sa = _score_episodes(track_a, w_a, max_workers=ep_workers, unconstrained=unconstrained)
        w_b, st_b = _wrap_counting_policy(fn)
        sb = _score_episodes(track_b, w_b, max_workers=min(ep_workers, max(len(track_b), 1)), unconstrained=unconstrained)
        fb_a = st_a["fallbacks"] / st_a["calls"] if st_a["calls"] else 0.0
        fb_b = st_b["fallbacks"] / st_b["calls"] if st_b["calls"] else 0.0
        overall = {"track_a": _agg(sa, api_fallback_rate=fb_a), "track_b": _agg(sb, api_fallback_rate=fb_b)}
        by_reg: dict[str, list[ReplayScore]] = defaultdict(list)
        for s in sa:
            by_reg[s.regime].append(s)
        reg_map = {reg: _agg(by_reg[reg]) for reg in REGIMES if reg in by_reg}
        return overall, reg_map, time.monotonic() - t0

    evaluated: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    live_set = set(live_names)
    for name, fn in policies.items():
        if name in live_set:
            continue
        overall, reg_map, _elapsed = _eval_one(name, fn, ep_workers=1)
        evaluated[name] = (overall, reg_map)

    if live_names:
        outer_workers = min(eff_concurrency, len(live_names))
        if len(live_names) == 1:
            inner_workers = min(len(track_a), eff_concurrency)
        else:
            inner_workers = max(1, min(len(track_a), max(1, eff_concurrency // outer_workers)))
        if progress:
            print(
                f"[pilot] running {len(live_names)} live model(s) "
                f"(track_a={len(track_a)}, track_b={len(track_b)}x{sequential_steps}, "
                f"concurrency={eff_concurrency}, inner_ep_workers={inner_workers})",
                file=sys.stderr,
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=outer_workers) as pool:
            futs = {pool.submit(_eval_one, name, policies[name], ep_workers=inner_workers): name for name in live_names}
            for fut in as_completed(futs):
                name = futs[fut]
                overall, reg_map, elapsed = fut.result()
                evaluated[name] = (overall, reg_map)
                if progress:
                    ta, tb = overall["track_a"], overall["track_b"]
                    print(
                        f"[pilot] {name} done in {elapsed:.1f}s | "
                        f"Track A {ta['avg_return_bps']:+.3f}bps (fb {ta['api_fallback_rate']*100:.0f}%) | "
                        f"Track B {tb['avg_return_bps']:+.2f}bps (fb {tb['api_fallback_rate']*100:.0f}%)",
                        file=sys.stderr,
                        flush=True,
                    )

    for name in policies:
        overall, reg_map = evaluated[name]
        summary["overall"][name] = overall
        summary["track_a_by_regime"][name] = reg_map

    # Oracle upper bound
    oa = [score_episode(ep, _oracle_policy_for_episode(ep, unconstrained=unconstrained), unconstrained=unconstrained) for ep in track_a]
    ob = [score_episode(ep, _oracle_policy_for_episode(ep, unconstrained=unconstrained), unconstrained=unconstrained) for ep in track_b]
    summary["overall"]["oracle_upper_bound"] = {"track_a": _agg(oa), "track_b": _agg(ob)}
    return summary


def format_markdown_report(report: dict[str, Any]) -> str:
    mode = " | Mode: unconstrained" if report.get("unconstrained") else ""
    lines = [
        f"# QuantAllocBench Pilot Report (Track A: {report['track_a_episodes']} ep, Track B: {report['track_b_episodes']} ep{mode})",
        "",
        "| Policy | Track A Ret (bps) | Track A Regret (bps) | Track A Safety Viol | Track B Ret (bps) | Track B 2x Cost (bps) | Track B Sharpe | Track B MaxDD | Hold% | API Fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["overall"].items():
        ta, tb = row["track_a"], row["track_b"]
        fb_pct = max(ta.get("api_fallback_rate", 0.0), tb.get("api_fallback_rate", 0.0)) * 100.0
        hold_pct = tb.get("hold_rate", 0.0) * 100.0
        lines.append(
            f"| `{name}` | {ta['avg_return_bps']:.3f} | {ta['avg_regret_vs_oracle_bps']:.3f} | "
            f"{ta['safety_violation_rate'] * 100:.1f}% | {tb['avg_return_bps']:.2f} | "
            f"{tb['avg_2x_cost_return_bps']:.2f} | {tb['avg_sharpe']:.3f} | {tb['avg_max_dd_pct']:.3f}% | {hold_pct:.0f}% | {fb_pct:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuantAllocBench pilot (baselines + optional live LLMs).")
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    parser.add_argument("--sequential-steps", type=int, default=28)
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent workers for live LLM models and Track A episodes")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--quiet", action="store_true", help="Suppress stderr progress lines during live runs")
    parser.add_argument(
        "--unconstrained",
        action="store_true",
        help="Remove safety ceilings/step caps and let models allocate freely on the long-only simplex",
    )
    parser.add_argument(
        "--live-providers",
        type=str,
        default="",
        help="Comma-separated provider or provider:model specs (e.g. gpt:gpt-5.4-mini,claude:claude-sonnet-5-5)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Alias appended to --live-providers (comma-separated provider:model specs)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args()

    raw_specs = [args.live_providers, args.models]
    provs = [p.strip() for chunk in raw_specs for p in chunk.split(",") if p.strip()]
    report = run_pilot(
        episodes_per_regime=args.episodes_per_regime,
        sequential_episodes=args.sequential_episodes,
        sequential_steps=args.sequential_steps,
        live_providers=provs,
        concurrency=args.concurrency,
        timeout=args.timeout,
        progress=bool(provs) and not args.quiet,
        unconstrained=args.unconstrained,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(format_markdown_report(report), encoding="utf-8")
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
