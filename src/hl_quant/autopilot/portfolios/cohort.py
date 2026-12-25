"""The forward trial of Autopilot risk profiles, as a cohort of the fund's virtual portfolios.

Each risk profile is a portfolio file with ``cohort: {id: forward_trial, arm: <letter>}``
(``config/portfolios/trial_*.yaml``). The arms tick in :func:`.runner.run_portfolio_ticks` like every other
virtual portfolio: a durable ledger in ``hl_portfolios/<id>/``, the frozen inputs and the market snapshot of the
fund's tick. After the run this module scores them together from their ledgers and writes
``hl_portfolios/forward_trial.json``, the summary ``trial_view.trial_scoreboard`` reduces for the desk.

Scoring (:mod:`.excess`, shared with the Promotion Gate):

* each arm's daily excess over Tier-0 on its completed, covered UTC days (valued on the arm's NAV at the day's
  open) goes through the evidence rule; the 2x cost stress charges the arm's fund-level costs (rebalance costs,
  fees including the accrued performance fee, CTA turnover) and its share of the child books' costs
  (``cost_stress.json``, :func:`update_cost_stress`) a second time;
* the pre-registered comparisons (``trial_view.COMPARISONS``) are scored on the days every arm covers, with
  simultaneous (Bonferroni) bootstrap intervals.

The summary is rebuilt from the ledgers after every run, so a missed tick only leaves a day uncovered and never
restarts the cohort. A change shared by every arm (the allocator's config, the economic code revision) moves all
arms together and keeps the paired deltas valid: it is counted as an environment revision, not a restart. Only
the log of code revisions carries over from the previous summary.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.autopilot.portfolios.excess import (
    COST_COLUMNS,
    LEDGER_COLUMNS,
    clean_ledger,
    common_ticks,
    daily_excess,
    paired_delta_usd,
    paired_test,
    score_excess,
    track_totals,
)
from hl_quant.autopilot.portfolios.spec import PortfolioSpec
from hl_quant.autopilot.trial_inputs import economic_revision
from hl_quant.autopilot.trial_view import COMPARISONS, REVIEW_DAYS
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import PortfolioStore, cohort_summary_path, portfolio_store
from hl_quant.domain.sleeve_pnl import SLEEVE_COSTS_KEY
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders

TRIAL_COHORT = "forward_trial"
AI_ARENA_COHORT = "ai_arena"
# Starts of the AI Arena's comparison periods, oldest first. A start takes effect with the first tick after it;
# until then the period before it goes on, so a reset can be merged ahead of time.
AI_ARENA_COHORT_RESETS_MS = (
    1_797_962_400_000,  # 2026-12-22T18:00:00Z: one set of rebalance execution rules for all 12 arms
    1_798_178_400_000,  # 2026-12-25T06:00:00Z: models decide on their own book (PR #448), the 12 h arm included
)
BENCHMARK = "tier0_compounded_365"
SUMMARY_VERSION = 2
# Code revisions kept in the summary's log; older ones only count.
MAX_LOGGED_REVISIONS = 200


def arena_period_start_ms(last_ms: int) -> int | None:
    """Start of the Arena's comparison period a tick at ``last_ms`` belongs to."""
    return max((ms for ms in AI_ARENA_COHORT_RESETS_MS if ms <= last_ms), default=None)


def cohort_arms(specs: Iterable[PortfolioSpec], cohort: str = TRIAL_COHORT) -> dict[str, PortfolioSpec]:
    """Enabled virtual portfolios of one cohort, by arm letter."""
    arms = {s.arm: s for s in specs if s.cohort == cohort and s.arm and s.enabled and not s.is_primary}
    return {arm: arms[arm] for arm in sorted(arms)}


def child_costs(data_root: Path) -> dict[str, float]:
    """Cumulative execution costs of every child book that reports them, by sleeve."""
    costs: dict[str, float] = {}
    for name, folder in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}.items():
        child = read_json_safe(Path(data_root) / folder / "state.json") or {}
        raw = child.get(SLEEVE_COSTS_KEY, child.get("cum_cost_usd")) if isinstance(child, dict) else None
        if raw is not None:
            costs[name] = abs(as_float(raw))
    return costs


def update_cost_stress(previous: Mapping[str, Any], state: Mapping[str, Any], costs: Mapping[str, float]) -> dict[str, Any]:
    """Add one tick's child-book costs at the portfolio's holdings before the move (the 2x cost stress).

    A portfolio's returns already contain the child books' costs. The stress charges one more copy at the
    share of each book the portfolio held over the interval, never the book's whole standalone ledger. A held
    book without a cost reading, or whose costs went down (a reset ledger), leaves the interval unpriced.
    """
    ts = as_int(state.get("last_tick_ms"))
    if ts <= as_int(previous.get("last_ms")):
        return dict(previous)
    prior = previous.get("child_costs") or {}
    rotation = as_float(previous.get("rotation_usd"))
    unpriced = False
    for key, ratio in (previous.get("child_units") or {}).items():
        if key not in costs or key not in prior or costs[key] < as_float(prior[key]):
            unpriced = True
        else:
            rotation += as_float(ratio) * (costs[key] - as_float(prior[key]))
    allocations = state.get("sleeve_allocations_usd") or {}
    overlay = state.get("portable_alpha_overlay_usd") or {}
    equities = state.get("last_sleeve_equities") or {}
    units = {}
    for key in (*telemetry_sleeve_folders(), *SHADOW_ORTHOGONAL_SLEEVE_FOLDERS):
        size = as_float(allocations.get(key)) + as_float(overlay.get(key))
        if size > 0:
            units[key] = size / max(1.0, as_float(equities.get(key)))
    return {
        "last_ms": ts,
        "rotation_usd": rotation,
        "unpriced_ticks": as_int(previous.get("unpriced_ticks")) + int(unpriced),
        "child_units": units,
        "child_costs": dict(costs),
    }


def record_cost_stress(store: PortfolioStore, costs: Mapping[str, float]) -> None:
    """Worker side, after a committed tick of the portfolio in ``store``."""
    state = store.read_state()
    if state is None:
        return
    previous = read_json_safe(store.cost_stress)
    updated = update_cost_stress(previous if isinstance(previous, dict) else {}, state, costs)
    if updated != previous:
        write_json_atomic(store.cost_stress, updated)


def _read_ticks(path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - an arm without a readable ledger is left out of the summary
        return None
    return frame[[c for c in (*LEDGER_COLUMNS, "config_hash", "reserve_accrual_paused") if c in frame.columns]]


def _config_epochs(ticks: pd.DataFrame) -> int:
    """Changes of the allocator's config hash along the ledger (shared settings, code-free)."""
    if "config_hash" not in ticks.columns:
        return 0
    hashes = [h for h in ticks.sort_values("tick_ms", kind="stable")["config_hash"].tolist() if h]
    return sum(1 for a, b in zip(hashes, hashes[1:], strict=False) if a != b)


def _arm_row(
    spec: PortfolioSpec,
    state: dict[str, Any],
    ticks: pd.DataFrame,
    stress: dict[str, Any],
    *,
    rotation_baseline_usd: float = 0.0,
    rebaseline_capital: bool = False,
    accrued_perf_fee_baseline_usd: float | None = None,
    unpriced_ticks_baseline: int = 0,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[str, float]] | None:
    if rebaseline_capital and not ticks.empty and "net_equity_usd" in ticks.columns:
        ordered = ticks.sort_values("tick_ms", kind="stable")
        capital = as_float(ordered["net_equity_usd"].iloc[0], as_float(state.get("starting_capital_usd")))
    else:
        capital = as_float(state.get("starting_capital_usd"))
    totals = track_totals(ticks, capital) if capital > 0 else None
    if totals is None:
        return None
    if rebaseline_capital:
        cleaned = clean_ledger(ticks)
        totals["fund_costs_usd"] = (
            float(cleaned[list(COST_COLUMNS)].iloc[1:].to_numpy(dtype=float).sum())
            if len(cleaned) >= 2
            else 0.0
        )
    days = daily_excess(ticks)
    covered = [d for d in sorted(days) if days[d]["covered"]]
    daily = [days[d]["excess"] * days[d]["open_usd"] for d in covered]
    rotation = max(0.0, as_float(stress.get("rotation_usd")) - max(0.0, rotation_baseline_usd))
    # The ledger books fees as they crystallize; the performance fee accrued since is a cost of the arm too.
    accrued_perf_fee = abs(as_float(state.get("accrued_perf_fee_usd")))
    if accrued_perf_fee_baseline_usd is not None:
        # At a quarter's end the accrual, the part from before the reset included, moves into the ledger. Take the
        # baseline off both, or that part would come back as a cost of this period.
        paid = float(clean_ledger(ticks)["fund_crystallized_fee_usd"].iloc[1:].sum()) if rebaseline_capital else 0.0
        accrued_perf_fee = max(0.0, paid + accrued_perf_fee - max(0.0, accrued_perf_fee_baseline_usd)) - paid
    fund_costs = totals["fund_costs_usd"] + accrued_perf_fee
    stressed = totals["excess_usd"] - fund_costs - rotation
    row = {
        "portfolio_id": spec.id,
        "last_ms": totals["last_ms"],
        "net_pnl_usd": round(totals["net_pnl_usd"], 4),
        "excess_usd": totals["excess_usd"],
        "max_drawdown_pct": totals["max_drawdown_pct"],
        "fund_costs_usd": round(fund_costs, 4),
        "rotation_usd": rotation,
        "unpriced_cost_ticks": max(0, as_int(stress.get("unpriced_ticks")) - max(0, unpriced_ticks_baseline)),
        "double_cost_excess_usd": round(stressed, 4),
        "daily_excess_usd": daily,
        "daily_intervals": [[days[d]["open_ms"], days[d]["close_ms"]] for d in covered],
        "uncovered_days": len(days) - len(covered),
        "statistics": score_excess(daily, max_drawdown_pct=totals["max_drawdown_pct"], stressed_excess=stressed),
    }
    if rebaseline_capital:
        # The desk shows percentages of the same period as the dollars above, not of the portfolio's whole life.
        row["capital_usd"] = round(capital, 4)
        row["first_ms"] = int(totals["first_ms"])
    return row, days, totals


def _log_code_revision(previous: Mapping[str, Any] | None, revision: str, now_ms: int) -> dict[str, Any]:
    log = dict((previous or {}).get("code_revisions") or {})
    entries = [e for e in log.get("log") or [] if isinstance(e, dict)]
    count = as_int(log.get("changes"))
    if entries and entries[-1].get("revision") != revision:
        count += 1
    if not entries or entries[-1].get("revision") != revision:
        entries.append({"ts_ms": now_ms, "revision": revision})
    return {"changes": count, "log": entries[-MAX_LOGGED_REVISIONS:]}


def trial_summary(
    data_root: Path,
    arms: Mapping[str, PortfolioSpec],
    *,
    previous: Mapping[str, Any] | None = None,
    revision: str | None = None,
    cohort_id: str = TRIAL_COHORT,
    comparisons: Iterable[tuple[str, str]] | None = None,
    min_ts_ms: int | None = None,
) -> dict[str, Any] | None:
    """Score the cohort's arms from their ledgers. ``None`` until at least one arm has ticked.

    ``revision`` (the economic code revision of this run) extends the code-revision log of ``previous``.
    When ``min_ts_ms`` is provided and at least one arm has ticks at/after it, the cohort is sliced
    from ``min_ts_ms`` onward with re-baselined capital and post-reset stress cost baselines.
    """
    loaded: dict[str, tuple[PortfolioSpec, dict[str, Any], pd.DataFrame, dict[str, Any]]] = {}
    has_post_reset_tick = False
    for arm, spec in arms.items():
        store = portfolio_store(data_root, spec.id)
        state = store.read_state()
        ticks = _read_ticks(store.ticks) if state is not None else None
        if state is None or ticks is None:
            continue
        stress = read_json_safe(store.cost_stress)
        stress_dict = stress if isinstance(stress, dict) else {}
        if min_ts_ms is not None and not ticks.empty and "tick_ms" in ticks.columns:
            if bool((ticks["tick_ms"] >= min_ts_ms).any()):
                has_post_reset_tick = True
        loaded[arm] = (spec, state, ticks, stress_dict)
    active_reset_ms = min_ts_ms if (min_ts_ms is not None and has_post_reset_tick) else None
    prev_baselines = (
        dict((previous or {}).get("reset_stress_baselines") or {})
        if (active_reset_ms is not None and previous and previous.get("cohort_reset_ms") == active_reset_ms)
        else {}
    )
    prev_perf_baselines = (
        dict((previous or {}).get("reset_accrued_perf_fee_baselines") or {})
        if (active_reset_ms is not None and previous and previous.get("cohort_reset_ms") == active_reset_ms)
        else {}
    )
    same_period = bool(active_reset_ms is not None and (previous or {}).get("cohort_reset_ms") == active_reset_ms)
    prev_unpriced_baselines = dict((previous or {}).get("reset_unpriced_tick_baselines") or {}) if same_period else {}
    prev_arms = set((previous or {}).get("profiles") or {}) if same_period else set()
    baselines: dict[str, float] = {}
    perf_baselines: dict[str, float] = {}
    unpriced_baselines: dict[str, int] = {}
    rows: dict[str, dict[str, Any]] = {}
    days: dict[str, dict[int, dict[str, Any]]] = {}
    tracks: dict[str, pd.DataFrame] = {}
    capitals: set[float] = set()
    epochs = 0
    first_ms: list[int] = []
    for arm, (spec, state, ticks, stress_dict) in loaded.items():
        eff_ticks = ticks
        baseline_rot = 0.0
        baseline_perf: float | None = None
        if active_reset_ms is not None and "tick_ms" in ticks.columns:
            eff_ticks = ticks[ticks["tick_ms"] >= active_reset_ms]
            if eff_ticks.empty:
                continue
            baseline_rot = (
                as_float(prev_baselines.get(arm))
                if arm in prev_baselines
                else as_float(stress_dict.get("rotation_usd"))
            )
            baselines[arm] = round(baseline_rot, 4)
            if arm in prev_perf_baselines:
                baseline_perf = as_float(prev_perf_baselines.get(arm))
                perf_baselines[arm] = round(baseline_perf, 4)
            elif arm not in prev_arms:
                # First summary of this arm after a reset: what has accrued so far was earned before it.
                baseline_perf = abs(as_float(state.get("accrued_perf_fee_usd")))
                perf_baselines[arm] = round(baseline_perf, 4)
            if arm in prev_unpriced_baselines:
                unpriced_baselines[arm] = as_int(prev_unpriced_baselines.get(arm))
            elif arm not in prev_arms:
                unpriced_baselines[arm] = as_int(stress_dict.get("unpriced_ticks"))
        scored = _arm_row(
            spec,
            state,
            eff_ticks,
            stress_dict,
            rotation_baseline_usd=baseline_rot,
            rebaseline_capital=active_reset_ms is not None,
            accrued_perf_fee_baseline_usd=baseline_perf,
            unpriced_ticks_baseline=unpriced_baselines.get(arm, 0),
        )
        if scored is None:
            continue
        rows[arm], days[arm], totals = scored
        tracks[arm] = eff_ticks
        capitals.add(as_float(state.get("starting_capital_usd")))
        first_ms.append(int(totals["first_ms"]))
        epochs = max(epochs, _config_epochs(eff_ticks))
    if not rows:
        return None
    last_ms = max(r["last_ms"] for r in rows.values())
    day_sets = [set(d) for d in days.values()]
    # Every arm ran every tick of the cohort and every completed day is covered.
    aligned = (
        len(rows) == len(arms)
        and len(set(first_ms)) == 1
        and all(r["last_ms"] == last_ms for r in rows.values())
        and all(s == day_sets[0] for s in day_sets)
        and all(r["uncovered_days"] == 0 for r in rows.values())
    )
    for row in rows.values():
        row["coverage"] = bool(
            row["uncovered_days"] == 0 and row["unpriced_cost_ticks"] == 0 and row["last_ms"] == last_ms
        )
        row["statistics"]["evidence_sufficient"] &= row["coverage"]
    # The paired sample: days every arm covers.
    common = sorted(d for d in set.intersection(*day_sets) if all(days[a][d]["covered"] for a in days))
    paired: dict[str, Any] = {"aligned": aligned, "days": len(common), "method": "stationary_bootstrap_bonferroni"}
    # Compared arms are valued at the ticks they share: an urgent tick of one arm would shift its close.
    marks = common_ticks(tracks.values())
    marked = {arm: daily_excess(frame, marks=marks) for arm, frame in tracks.items()}
    if all(d in marked[a] and marked[a][d]["covered"] for a in marked for d in common):
        days = marked
    pair_defs = tuple(comparisons) if comparisons is not None else COMPARISONS
    pairs = [(k, r) for k, r in pair_defs if k in days and r in days]
    if len(common) >= REVIEW_DAYS and pairs:
        tests = paired_test(
            {f"{k}-{r}": paired_delta_usd(days[k], days[r], common) for k, r in pairs},
            candidate_sufficient={f"{k}-{r}": bool(rows[k]["statistics"]["evidence_sufficient"]) for k, r in pairs},
        )
        if tests is None:
            paired["aligned"] = False
        else:
            paired.update(tests)
    complete = len(common) >= REVIEW_DAYS
    code = _log_code_revision(previous, revision, last_ms) if revision else dict((previous or {}).get("code_revisions") or {})
    return {
        "version": SUMMARY_VERSION,
        "cohort": cohort_id,
        "start_ms": min(first_ms),
        "last_ms": last_ms,
        "status": "review" if complete else "collecting",
        "complete": complete,
        "manifest": {
            "profiles": {k: None if s.policy is None else asdict(s.policy) for k, s in arms.items()},
            "portfolios": {k: s.id for k, s in arms.items()},
            "benchmark": BENCHMARK,
            "starting_capital_usd": next(iter(capitals)) if len(capitals) == 1 else None,
        },
        # Config epochs of the allocator plus changes of the economic code revision during the cohort.
        "environment_revision_count": epochs + as_int(code.get("changes")),
        "code_revisions": code,
        **(
            {
                "cohort_reset_ms": active_reset_ms,
                "reset_stress_baselines": baselines,
                **({"reset_accrued_perf_fee_baselines": perf_baselines} if perf_baselines else {}),
                **({"reset_unpriced_tick_baselines": unpriced_baselines} if any(unpriced_baselines.values()) else {}),
            }
            if active_reset_ms is not None
            else {}
        ),
        "profiles": rows,
        "paired": paired,
    }


def write_trial_summary(data_root: Path, specs: Iterable[PortfolioSpec]) -> dict[str, Any] | None:
    """Rebuild ``hl_portfolios/forward_trial.json`` from the arms' ledgers (worker side, after a run)."""
    arms = cohort_arms(specs)
    if not arms:
        return None
    path = cohort_summary_path(data_root, TRIAL_COHORT)
    previous = read_json_safe(path)
    summary = trial_summary(
        data_root, arms, previous=previous if isinstance(previous, dict) else None, revision=economic_revision()
    )
    if summary is not None:
        write_json_atomic(path, summary)
    return summary


def write_ai_arena_summary(data_root: Path, specs: Iterable[PortfolioSpec]) -> dict[str, Any] | None:
    """Rebuild ``hl_portfolios/ai_arena.json`` comparing every AI Arena arm against baseline arm ``A``."""
    arms = cohort_arms(specs, AI_ARENA_COHORT)
    if not arms:
        return None
    path = cohort_summary_path(data_root, AI_ARENA_COHORT)
    previous = read_json_safe(path)
    states = [portfolio_store(data_root, spec.id).read_state() or {} for spec in arms.values()]
    last_ms = max(as_int(state.get("last_tick_ms")) for state in states)
    arena_comparisons = tuple((arm, "A") for arm in arms if arm != "A" and "A" in arms)
    summary = trial_summary(
        data_root,
        arms,
        previous=previous if isinstance(previous, dict) else None,
        revision=economic_revision(),
        cohort_id=AI_ARENA_COHORT,
        comparisons=arena_comparisons,
        min_ts_ms=arena_period_start_ms(last_ms),
    )
    if summary is not None:
        write_json_atomic(path, summary)
    return summary


__all__ = [
    "AI_ARENA_COHORT",
    "AI_ARENA_COHORT_RESETS_MS",
    "BENCHMARK",
    "MAX_LOGGED_REVISIONS",
    "TRIAL_COHORT",
    "arena_period_start_ms",
    "child_costs",
    "cohort_arms",
    "record_cost_stress",
    "trial_summary",
    "update_cost_stress",
    "write_ai_arena_summary",
    "write_trial_summary",
]
