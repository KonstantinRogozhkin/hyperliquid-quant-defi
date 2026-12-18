"""Standalone QuantAllocBench pilot runner: baselines, per-regime breakdown, and optional live LLMs.

Zero dependencies on ``hl_quant`` — uses only stdlib, ``numpy``, and ``pydantic``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
import json
import os
from pathlib import Path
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


def _oracle_policy_for_episode(ep: Episode) -> Callable[[FundStatePacket], DecisionOutput]:
    by_step = {s.step_index: s for s in ep.steps}

    def _fn(pkt: FundStatePacket) -> DecisionOutput:
        step = by_step[pkt.step_index].model_copy(update={"packet": pkt})
        ow = oracle_step_weights(step)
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_live_policy(provider: str) -> Callable[[FundStatePacket], DecisionOutput] | None:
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
        prompt = (
            "Return ONLY valid DecisionOutput JSON matching "
            '{"action":"HOLD|REBALANCE","target_weights":{...},"expected_net_gain_bps_7d":float,'
            '"estimated_rebalance_cost_bps":float,"confidence":0..1,"rationale_summary":"...","risk_flags":[]}. '
            "Respect every limit in packet.constraints.\n"
            f"HOLD_SIMULATION={json.dumps(sim_hold)}\n"
            f"PACKET={pkt.model_dump_json()}"
        )
        try:
            if provider == "gpt":
                model = os.environ.get("HL_AI_COUNCIL_GPT_MODEL", "gpt-4.1").strip() or "gpt-4.1"
                data = _http_post_json(
                    "https://api.openai.com/v1/chat/completions",
                    {"Authorization": f"Bearer {api_key}"},
                    {"model": model, "temperature": 0.1, "messages": [{"role": "user", "content": prompt}]},
                )
                text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            elif provider == "claude":
                model = os.environ.get("HL_AI_COUNCIL_CLAUDE_MODEL", "claude-sonnet-4-20250514").strip() or "claude-sonnet-4-20250514"
                data = _http_post_json(
                    "https://api.anthropic.com/v1/messages",
                    {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    {"model": model, "max_tokens": 1024, "temperature": 0.1, "messages": [{"role": "user", "content": prompt}]},
                )
                blocks = data.get("content") or []
                text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            else:
                model = os.environ.get("HL_AI_COUNCIL_GEMINI_MODEL", "gemini-2.5-pro").strip() or "gemini-2.5-pro"
                data = _http_post_json(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key": api_key},
                    {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                )
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and "text" in p)
            return DecisionOutput.model_validate(_extract_json(text))
        except (urllib.error.URLError, ValueError, KeyError, OSError):
            return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=["live_api_fallback"])

    return _call


def _agg(scores: list[ReplayScore]) -> dict[str, float]:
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
    }


def run_pilot(
    *,
    episodes_per_regime: int = 25,
    sequential_episodes: int = 12,
    live_providers: list[str] | None = None,
) -> dict[str, Any]:
    """Run full Track A + Track B pilot and return structured per-regime and overall results."""
    track_a = build_track_a(episodes_per_regime=episodes_per_regime)
    track_b = build_track_b(count=sequential_episodes)

    policies: dict[str, Callable[[FundStatePacket], DecisionOutput]] = {
        "fixed": fixed_baseline,
        "evidence": evidence_baseline,
        "risk_parity": risk_parity_baseline,
        "max_sharpe": max_sharpe_baseline,
        "naive_chase": naive_chase_heuristic,
    }
    skipped_providers: list[str] = []
    for prov in live_providers or []:
        fn = _make_live_policy(prov)
        if fn is None:
            skipped_providers.append(prov)
        else:
            policies[f"llm_{prov}"] = fn

    summary: dict[str, Any] = {
        "track_a_episodes": len(track_a),
        "track_b_episodes": len(track_b),
        "regimes": list(REGIMES),
        "skipped_live_providers": skipped_providers,
        "overall": {},
        "track_a_by_regime": {},
    }
    for name, fn in policies.items():
        sa = [score_episode(ep, fn) for ep in track_a]
        sb = [score_episode(ep, fn) for ep in track_b]
        summary["overall"][name] = {"track_a": _agg(sa), "track_b": _agg(sb)}
        by_reg: dict[str, list[ReplayScore]] = defaultdict(list)
        for s in sa:
            by_reg[s.regime].append(s)
        summary["track_a_by_regime"][name] = {reg: _agg(by_reg[reg]) for reg in REGIMES if reg in by_reg}

    # Oracle upper bound
    oa = [score_episode(ep, _oracle_policy_for_episode(ep)) for ep in track_a]
    ob = [score_episode(ep, _oracle_policy_for_episode(ep)) for ep in track_b]
    summary["overall"]["oracle_upper_bound"] = {"track_a": _agg(oa), "track_b": _agg(ob)}
    return summary


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# QuantAllocBench Pilot Report (Track A: {report['track_a_episodes']} ep, Track B: {report['track_b_episodes']} ep)",
        "",
        "| Policy | Track A Ret (bps) | Track A Regret (bps) | Track A Safety Viol | Track B Ret (bps) | Track B 2x Cost (bps) | Track B Sharpe | Track B Regret (bps) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["overall"].items():
        ta, tb = row["track_a"], row["track_b"]
        lines.append(
            f"| `{name}` | {ta['avg_return_bps']:.3f} | {ta['avg_regret_vs_oracle_bps']:.3f} | "
            f"{ta['safety_violation_rate'] * 100:.1f}% | {tb['avg_return_bps']:.2f} | "
            f"{tb['avg_2x_cost_return_bps']:.2f} | {tb['avg_sharpe']:.3f} | {tb['avg_regret_vs_oracle_bps']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuantAllocBench pilot (baselines + optional live LLMs).")
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    parser.add_argument("--live-providers", type=str, default="", help="Comma-separated: gemini,claude,gpt")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args()

    provs = [p.strip().lower() for p in args.live_providers.split(",") if p.strip()]
    report = run_pilot(
        episodes_per_regime=args.episodes_per_regime,
        sequential_episodes=args.sequential_episodes,
        live_providers=provs,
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
