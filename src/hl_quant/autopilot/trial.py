"""Isolated forward comparison on one market snapshot, with no execution or promotion."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import DAY_MS, PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.diagnostics.standards import compute_config_hash
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders
from hl_quant.hl_gate_counterfactual import _stationary_bootstrap_cluster_indices

PROFILES = {
    "A": None,
    "B": PaperRiskPolicy(),
    "C": PaperRiskPolicy(xs_cap=0.10, cta_cap=0.025, coin_cap=0.0075),
}


def score_trial(excess: list[float], *, max_drawdown_pct: float, stressed_excess: float) -> dict[str, Any]:
    """Estimate uncertainty on consecutive completed UTC days, not correlated intraday ticks."""
    stats: dict[str, Any] = {"days": len(excess), "evidence_sufficient": False}
    if len(excess) < 30:
        return stats
    idx = _stationary_bootstrap_cluster_indices(len(excess), n_bootstrap=2000, rng=np.random.default_rng(73))
    means = np.asarray(excess)[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    ex_best = sum(excess) - max(excess)
    stats.update(
        mean_daily_excess_ci95_usd=[round(float(low), 4), round(float(high), 4)],
        excess_without_best_day_usd=round(ex_best, 4),
        evidence_sufficient=bool(low > 0 and ex_best > 0 and max_drawdown_pct <= 0.5 and stressed_excess > 0),
    )
    return stats


def _observe_profile(
    previous: dict[str, Any],
    state: dict[str, Any],
    capital: float,
    child_costs: dict[str, float],
) -> dict[str, Any]:
    ts = state["last_tick_ms"]
    if ts <= previous.get("last_ms", 0):
        return previous
    elapsed = ts - previous.get("last_ms", ts)
    equity = as_float(state.get("net_equity_usd"))
    peak = max(previous.get("peak_usd", capital), equity)
    drawdown = max(previous.get("max_drawdown_pct", 0.0), 100 * (1 - equity / peak))
    rate = as_float(state["risk_telemetry"].get("tier0_lending_apr_pct"))
    reserve = previous.get("reserve_usd", capital) * (1 + rate / 100 * elapsed / (365 * DAY_MS))
    excess = equity - reserve
    costs = sum(
        as_float(state.get(key))
        for key in (
            "cum_rebalance_cost_usd",
            "cum_mgmt_fee_usd",
            "cum_perf_fee_usd",
            "accrued_perf_fee_usd",
        )
    ) + as_float(state["cta_state"].get("cum_turnover_cost_usd"))
    # Fund returns already contain child costs. Charge one more copy at pre-move
    # allocations for the 2x stress test, never the full standalone ledger.
    prior_costs = previous.get("child_costs", {})
    rotation = previous.get("rotation_usd", 0.0)
    coverage = previous.get("coverage", True) and elapsed <= 6 * 3_600_000
    for key, ratio in previous.get("child_units", {}).items():
        if key not in child_costs or key not in prior_costs or child_costs[key] < prior_costs[key]:
            coverage = False
        else:
            rotation += ratio * (child_costs[key] - prior_costs[key])
    units = {}
    for key in telemetry_sleeve_folders():
        size = as_float(state["sleeve_allocations_usd"].get(key)) + as_float(
            state["portable_alpha_overlay_usd"].get(key)
        )
        if size > 0:
            units[key] = size / max(1.0, as_float(state["last_sleeve_equities"].get(key)))
    daily = previous.get("daily_excess_usd", [])
    anchor = previous.get("day_open_excess_usd")
    if previous.get("last_ms", ts) // DAY_MS != ts // DAY_MS:
        if anchor is not None:
            daily.append(previous["excess_usd"] - anchor)
        anchor = previous["excess_usd"]
    stressed = excess - costs - rotation
    stats = score_trial(daily, max_drawdown_pct=drawdown, stressed_excess=stressed)
    stats["evidence_sufficient"] &= coverage
    return {
        "last_ms": ts,
        "net_pnl_usd": round(equity - capital, 4),
        "peak_usd": peak,
        "max_drawdown_pct": drawdown,
        "reserve_usd": reserve,
        "excess_usd": excess,
        "day_open_excess_usd": anchor,
        "daily_excess_usd": daily,
        "rotation_usd": rotation,
        "child_units": units,
        "child_costs": child_costs,
        "coverage": coverage,
        "double_cost_excess_usd": round(stressed, 4),
        "statistics": stats,
    }


def record_trial(
    root: Path,
    out_dir: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    now_ms: int,
) -> None:
    directory = out_dir / "forward_trial"
    summary_path = directory / "summary.json"
    trial = read_json_safe(summary_path) or {}
    fingerprint = compute_config_hash(
        {
            "allocator": compute_config_hash(cfg),
            "profiles": {k: asdict(v) if v else None for k, v in PROFILES.items()},
        }
    )
    costs = {}
    closed_pairs = 0
    for name, folder in telemetry_sleeve_folders().items():
        child = read_json_safe(root / folder / "state.json") or {}
        if name == "stat_arb_paper":
            closed_pairs = as_int(child.get("closed_pairs_count"))
        raw = child.get("cum_costs_usd", child.get("cum_cost_usd"))
        if raw is not None:
            costs[name] = abs(as_float(raw))
    if not trial:
        trial = {"start_ms": now_ms, "config_hash": fingerprint, "initial_pairs": closed_pairs, "profiles": {}}
    if trial["config_hash"] != fingerprint:
        trial["status"] = "configuration_changed"
        write_json_atomic(summary_path, trial)
        return
    trial["new_pairs"] = max(0, closed_pairs - trial["initial_pairs"])
    trial["stat_arb_sample_ready"] = trial["new_pairs"] >= 100
    # The same timestamp and prices apply to all profiles. A is the pre-budget allocation policy.
    for key, policy in PROFILES.items():
        result = run_autopilot_tick(
            data_root=root,
            state_dir=directory / key,
            cfg=cfg,
            now_ms=now_ms,
            market_snapshot=market,
            risk_policy=policy,
        )
        if result.get("status") == "duplicate_tick_skipped" or result["state"].get("nav_guard_pending_ms"):
            continue
        trial["profiles"][key] = _observe_profile(
            trial["profiles"].get(key, {}),
            result["state"],
            cfg.starting_capital_usd,
            costs,
        )
    trial["complete"] = len(trial["profiles"]) == len(PROFILES) and all(
        p["statistics"]["days"] >= 30 for p in trial["profiles"].values()
    )
    trial["status"] = "review" if trial["complete"] else "collecting"
    write_json_atomic(summary_path, trial)
