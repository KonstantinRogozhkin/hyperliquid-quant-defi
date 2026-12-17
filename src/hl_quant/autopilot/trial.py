"""Isolated forward comparison on one market snapshot, with no execution or promotion."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from tempfile import TemporaryDirectory
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.evidence_allocation import EvidencePolicy
from hl_quant.autopilot.risk_budget import DAY_MS, DOUBLE_RISK, NEUTRAL, PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.trial_inputs import child_revisions, digest, economic_revision, freeze_inputs
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.autopilot.trial_view import COMPARISONS
from hl_quant.common.state_io import exclusive_directory
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.diagnostics.standards import compute_config_hash, current_build_sha
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders
from hl_quant.hl_portfolio_netting import frozen_exposure_cache
from hl_quant.hl_gate_counterfactual import _stationary_bootstrap_cluster_indices

PROFILES = {
    "A": None,
    "B": PaperRiskPolicy(),
    "C": PaperRiskPolicy(xs_cap=0.10, cta_cap=0.025, coin_cap=0.0075),
    # B's risk limits, model targets replaced by live evidence of excess over Tier-0.
    "D": EvidencePolicy(),
    # B with a 1.5% NAV coin limit (the binding constraint on the XS baskets in production).
    "E": PaperRiskPolicy(coin_cap=0.015),
    # Twice B's risk budget, loss budget and drawdown brake included. The live fund ran F on
    # 2026-12-16..17; B stays here as the control for the decision to double the risk.
    "F": DOUBLE_RISK,
    # F's neutral book without its directional risk: Crisis-CTA <= 2% NAV (1% while it trails Tier-0)
    # and a 2% NAV limit on the book's net delta. The live fund runs N; F is its control.
    "N": NEUTRAL,
}
BENCHMARK = "tier0_compounded_365"
# Environment revisions kept in the summary; older ones only count.
MAX_LOGGED_REVISIONS = 200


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
    daily = list(previous.get("daily_excess_usd", []))
    intervals = list(previous.get("daily_intervals", []))
    anchor_ms = previous.get("day_open_ms")
    anchor = previous.get("day_open_excess_usd")
    if previous.get("last_ms", ts) // DAY_MS != ts // DAY_MS:
        if anchor is not None:
            daily.append(previous["excess_usd"] - anchor)
            intervals.append([anchor_ms, previous["last_ms"]])
        anchor = previous["excess_usd"]
        anchor_ms = previous["last_ms"]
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
        "daily_intervals": intervals,
        "day_open_ms": anchor_ms,
        "rotation_usd": rotation,
        "child_units": units,
        "child_costs": child_costs,
        "coverage": coverage,
        "double_cost_excess_usd": round(stressed, 4),
        "statistics": stats,
    }


def paired_comparison(profiles: dict[str, Any]) -> dict[str, Any]:
    """Simultaneous 95% family coverage (Bonferroni) for the pre-registered ``COMPARISONS``."""
    base = profiles["A"]
    dates = base["daily_intervals"]
    n = len(dates)
    aligned = all(
        p["coverage"]
        and p["last_ms"] == base["last_ms"]
        and p["daily_intervals"] == dates
        and len(p["daily_excess_usd"]) == n
        for p in profiles.values()
    ) and all(
        0 < end - start and start // DAY_MS + 1 == end // DAY_MS and (not i or dates[i - 1][1] == start)
        for i, (start, end) in enumerate(dates)
    )
    stats: dict[str, Any] = {"aligned": aligned, "days": n, "method": "stationary_bootstrap_bonferroni"}
    if n < 30 or not aligned:
        return stats
    indices = _stationary_bootstrap_cluster_indices(n, n_bootstrap=4000, rng=np.random.default_rng(73))
    tail = 0.025 / len(COMPARISONS)
    for key, ref in COMPARISONS:
        candidate = profiles[key]
        delta = np.subtract(candidate["daily_excess_usd"], profiles[ref]["daily_excess_usd"])
        if not np.all(np.isfinite(delta)):
            return {"aligned": False, "days": n}
        low, high = np.quantile(delta[indices].mean(axis=1), [tail, 1.0 - tail])
        stats[f"{key}-{ref}"] = {
            "mean_daily_delta_usd": float(delta.mean()),
            "simultaneous_ci95_usd": [float(low), float(high)],
            "evidence_sufficient": bool(
                candidate["statistics"]["evidence_sufficient"] and low > 0 and delta.sum() > delta.max()
            ),
        }
    return stats


def _publish_trial(directory: Path, trial: dict[str, Any], work: Path, ledger: Path) -> None:
    # A crash during publication makes this cohort ineligible on restart. Never resume a split tick.
    marker = directory / "publishing.json"
    write_json_atomic(marker, {"cohort_id": trial["cohort_id"], "ts_ms": trial["last_ms"]})
    for key in PROFILES:
        dest = ledger / key
        dest.mkdir(parents=True, exist_ok=True)
        for file in (work / key).iterdir():
            if file.is_file():
                os.replace(file, dest / file.name)
    write_json_atomic(ledger / "receipts" / f"{trial['last_ms']}.json", trial["receipt"])
    write_json_atomic(directory / "summary.json", trial)
    marker.unlink()


def _log_environment_revision(
    trial: dict[str, Any], environment: dict[str, Any], environment_hash: str, now_ms: int
) -> dict[str, Any]:
    """Keep the cohort; record which shared parts of the environment changed and when."""
    before = trial.get("environment") or {}
    changed = sorted(k for k in environment if digest(environment[k]) != digest(before.get(k)))
    if "children" in changed and isinstance(before.get("children"), dict):
        old_children, new_children = before["children"], environment["children"]
        changed.extend(
            f"children:{name}"
            for name in sorted(set(old_children) | set(new_children))
            if digest(old_children.get(name)) != digest(new_children.get(name))
        )
    log = list(trial.get("environment_revisions") or [])
    log.append({"ts_ms": now_ms, "environment_hash": environment_hash, "changed": changed})
    return {
        **trial,
        "environment": environment,
        "environment_hash": environment_hash,
        "environment_revisions": log[-MAX_LOGGED_REVISIONS:],
        "environment_revision_count": as_int(trial.get("environment_revision_count"), 0) + 1,
    }


def record_trial(
    root: Path,
    out_dir: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    now_ms: int,
) -> None:
    if not market or not market.get("closes"):
        raise ValueError("Trial requires a frozen market snapshot")
    directory = out_dir / "forward_trial"
    with exclusive_directory(directory), TemporaryDirectory(dir=directory) as tmp:
        previous = read_json_safe(directory / "summary.json") or {}
        if now_ms <= as_int(previous.get("last_ms")):
            return
        frozen = Path(tmp) / "inputs"
        frozen.mkdir()
        market = deepcopy(market)
        input_hash = freeze_inputs(root, frozen, market)
        # Includes live model readiness, reserve data and measured execution costs.
        sleeves = _read_tick_sleeves(frozen, cfg)
        # Map only builds observed by this worker. An unknown child build has its own identity.
        versions_file = directory / "economic_revisions.json"
        versions = read_json_safe(versions_file) or {}
        build = current_build_sha()
        if build != "dev" and build not in versions:
            versions[build] = economic_revision()
            write_json_atomic(versions_file, versions)
        # The experiment is the pre-registered set of profiles against one benchmark. The allocator,
        # child sleeves and code are shared by every profile on the same frozen inputs, so a change
        # there moves all arms together and the paired deltas stay valid: it is logged as an
        # environment revision instead of restarting the 30-day cohort (11 cohorts were thrown away
        # by routine PRs before any reached day 30).
        manifest = {
            "profiles": {k: asdict(v) if v else None for k, v in PROFILES.items()},
            "benchmark": BENCHMARK,
            # Profile ledgers keep the capital they started with; P&L is observed against it.
            "starting_capital_usd": float(cfg.starting_capital_usd),
        }
        environment = {
            "allocator": compute_config_hash(cfg),
            "children": child_revisions(frozen, versions),
            "economics": economic_revision(),
        }
        fingerprint = digest(manifest)
        environment_hash = digest(environment)
        costs = {}
        closed_pairs = 0
        for name, folder in telemetry_sleeve_folders().items():
            child = read_json_safe(frozen / folder / "state.json") or {}
            if name == "stat_arb_paper":
                closed_pairs = as_int(child.get("closed_pairs_count"))
            raw = child.get("cum_costs_usd", child.get("cum_cost_usd"))
            if raw is not None:
                costs[name] = abs(as_float(raw))
        interrupted = (directory / "publishing.json").exists()
        trial = previous
        if interrupted or previous.get("config_hash") != fingerprint or previous.get("status") == "invalid_coverage":
            if previous:
                archive = directory / "archive" / f"{as_int(previous.get('start_ms'))}-{digest(previous)[:16]}"
                write_json_atomic(archive / "summary.json", previous)
            # Never reuse a directory from an interrupted first publication of a new version.
            if interrupted and (directory / "cohorts" / f"{now_ms}-{fingerprint[:16]}").exists():
                return
            first = not previous and not interrupted and not any((directory / k).exists() for k in PROFILES)
            trial = {
                "start_ms": now_ms,
                "config_hash": fingerprint,
                "manifest": manifest,
                "cohort_id": f"{now_ms}-{fingerprint[:16]}",
                "initial_pairs": closed_pairs,
                "profiles": {},
                "root_ledger": first,
                "environment": environment,
                "environment_hash": environment_hash,
                "environment_revisions": [],
                "environment_revision_count": 0,
            }
        elif previous.get("environment_hash") != environment_hash:
            trial = _log_environment_revision(previous, environment, environment_hash, now_ms)
        # The stat-arb sample counts closed pairs of one stat-arb version only.
        stat_arb_revision = digest(environment["children"].get("hl_stat_arb_paper"))
        if trial.get("stat_arb_revision") != stat_arb_revision:
            trial["stat_arb_revision"] = stat_arb_revision
            trial["initial_pairs"] = closed_pairs
        ledger = (
            directory
            if trial["root_ledger"]
            else directory / "cohorts" / (f"{as_int(trial['start_ms'])}-{fingerprint[:16]}")
        )
        trial["new_pairs"] = max(0, closed_pairs - trial["initial_pairs"])
        trial["stat_arb_sample_ready"] = trial["new_pairs"] >= 100
        trial["receipt"] = {
            "as_of_ms": now_ms,
            "snapshot_hash": input_hash,
            "sleeves_hash": digest(sleeves),
            "config_hash": fingerprint,
            "environment_hash": environment_hash,
            "build_sha": current_build_sha(),
        }
        work = Path(tmp) / "ledgers"
        # Every profile reads the same frozen child checkpoints. The work ledgers are scratch:
        # any failure discards them, and _publish_trial installs them without fsync either.
        with frozen_exposure_cache(frozen):
            for key, policy in PROFILES.items():
                if key in trial["profiles"]:
                    checkpoint = read_json_safe(ledger / key / "state.json") or {}
                    if checkpoint.get("last_tick_ms") != trial["profiles"][key]["last_ms"]:
                        previous["status"] = "invalid_coverage"
                        previous["complete"] = False
                        write_json_atomic(directory / "summary.json", previous)
                        return
                if (ledger / key).is_dir():
                    shutil.copytree(ledger / key, work / key)
                result = run_autopilot_tick(
                    data_root=frozen,
                    state_dir=work / key,
                    cfg=cfg,
                    now_ms=now_ms,
                    market_snapshot=deepcopy(market),
                    sleeve_snapshot=deepcopy(sleeves),
                    risk_policy=policy,
                    durable=False,
                )
                state = result["state"]
                if result.get("status") == "duplicate_tick_skipped" or state["last_tick_ms"] != now_ms:
                    return
                observed = _observe_profile(trial["profiles"].get(key, {}), state, cfg.starting_capital_usd, costs)
                if state.get("nav_guard_pending_ms"):
                    observed["coverage"] = False
                    observed["statistics"]["evidence_sufficient"] = False
                trial["profiles"][key] = observed
        trial["last_ms"] = now_ms
        paired = paired_comparison(trial["profiles"])
        trial["paired"] = paired
        trial["complete"] = paired["aligned"] and paired["days"] >= 30
        trial["status"] = "review" if trial["complete"] else "collecting" if paired["aligned"] else "invalid_coverage"
        _publish_trial(directory, trial, work, ledger)
