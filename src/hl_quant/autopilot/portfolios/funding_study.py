"""Independent, read-only comparisons of same-start virtual allocations. No policy writes.

The first arm of a study is its control, the last one its reserve reference except for V6 and the Dec 30 V5 study.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import pandas as pd

from hl_quant.autopilot.portfolios.excess import MIN_DAYS, common_ticks, daily_excess, paired_delta_usd
from hl_quant.autopilot.portfolios.v3_lab import compare_lab
from hl_quant.common.v6_books import BASIS, PRIVATE, TARGET_APR, V6_ARMS
from hl_quant.autopilot.risk_budget import DAY_MS, V1_TARGETS, XS
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_int, opt_finite_float
from hl_quant.common.portfolio_store import PORTFOLIOS_DIR, portfolio_store

FUNDING_ARMS = ("funding_control", "funding_vr25", "funding_vr5", "funding_vr7", "funding_mix", "funding_reserve")
# How much of the live V5 fund's result comes from its XS baskets, and from funding shock alone.
V5_ARMS = ("v5_study_control", "v5_study_half_xs", "v5_study_no_shock", "v5_study_no_xs")
# What the DVOL-VRP and Cboe SKEW filters add to the same V5 control. The arm without XS shows whether a filter beats
# simply not holding what it scales down.
V5_FILTER_ARMS = ("v5_study_control", "lab_v5_dvol_vrp", "lab_v5_cboe_skew", "v5_study_no_xs")
V5_FINZDATA_ARMS = ("v5_study_control", "lab_v5_finzdata_macro", "v5_study_no_xs")
V5_DEC30_ARMS = ("v5_dec30_control", "v5_dec30_no_shock", "v5_dec30_xs10", "v5_dec30_no_clv")
STUDIES = {
    "v5_dec30_study": V5_DEC30_ARMS,
    "funding_study": FUNDING_ARMS,
    "v5_study": V5_ARMS,
    "v5_filter_study": V5_FILTER_ARMS,
    "v5_finzdata_study": V5_FINZDATA_ARMS,
    "v6_study": V6_ARMS,
}
SLEEVES = tuple(dict.fromkeys([*(k for k, _ in V1_TARGETS), *XS]))


def _snapshot(root: Path, pid: str, now_ms: int) -> dict[str, Any]:
    store = portfolio_store(root, pid)
    state = store.read_state() or {}
    netting = dict_or_empty(read_json_safe(store.netting_snapshot))
    nav = opt_finite_float(state.get("net_equity_usd"))
    # An urgent tick after the shared snapshot is fine: the row then shows the arm's newer book.
    tick_ms = as_int(state.get("last_tick_ms"))
    if tick_ms < now_ms or nav is None or nav <= 0:
        raise ValueError("Incomplete funding study tick")
    alloc = dict_or_empty(state.get("sleeve_allocations_usd"))
    overlay = dict_or_empty(state.get("portable_alpha_overlay_usd"))
    # Snapshot already includes the overlay. Never apply the leverage a second time.
    coins = dict_or_empty(netting.get("net_delta_vector")) if netting.get("observed_at_ms") == tick_ms else {}
    return {
        **({"depeg_5pct_usd": -0.05 * float(alloc.get("hyperevm_yield_stack", 0))} if pid in V6_ARMS else {}),
        "net_equity_usd": nav,
        "cum_turnover_usd": opt_finite_float(state.get("cum_turnover_usd")),
        "effective_pct": {s: 100 * (float(alloc.get(s, 0)) + float(overlay.get(s, 0))) / nav for s in (SLEEVES + (BASIS,) if pid in V6_ARMS else SLEEVES)},
        "coin_net_pct": {c: 100 * float(v) / nav for c, v in coins.items()} if coins else None,
    }


def funding_report(root: Path, now_ms: int, arms: tuple[str, ...] = FUNDING_ARMS) -> dict[str, Any]:
    ledgers = {pid: pd.read_parquet(portfolio_store(root, pid).ticks) for pid in arms}
    if any(df.empty for df in ledgers.values()):
        return {"as_of_ms": now_ms, "complete": False, "days": 0}
    report = compare_lab(ledgers, now_ms, arms=arms)
    # Completed days stay valid when an arm missed this run; only the current books are then left out.
    report["complete"] = all(df.tick_ms.max() >= now_ms for df in ledgers.values())
    if arms == V6_ARMS:
        report["target_net_apr_pct"] = TARGET_APR
    if report["complete"]:
        report["current"] = {pid: _snapshot(root, pid, now_ms) for pid in arms}
    if not report["days"]:
        return report
    marks = common_ticks(ledgers.values())
    daily = {
        pid: daily_excess(df.sort_values("tick_ms").drop_duplicates("tick_ms", keep="last"), marks=marks)
        for pid, df in ledgers.items()
    }
    end = now_ms // DAY_MS
    for n, window in report["windows"].items():
        days = list(range(end - int(n), end))
        for pid, row in window.items():
            own = daily[pid]
            delta = paired_delta_usd(own, daily[arms[0]], days)
            excess = sum(own[d]["excess"] * own[d]["open_usd"] for d in days)
            costs = row["costs_usd"]
            row.update(
                excess_vs_tier0_usd=excess,
                excess_after_double_costs_usd=None if costs is None else excess - costs,
                delta_vs_control_usd=float(sum(delta)),
                delta_without_best_day_usd=float(sum(delta) - max(delta)) if len(days) > 1 else None,
                delta_after_double_costs_usd=None if costs is None else float(sum(delta) - costs),
            )
            if arms not in (V6_ARMS, V5_DEC30_ARMS):
                row["delta_vs_reserve_usd"] = float(sum(paired_delta_usd(own, daily[arms[-1]], days)))
            if arms == V6_ARMS:
                annual = 36500 * row["net_pnl_usd"] / own[days[0]]["open_usd"] / len(days)
                row["net_apr_pct"] = annual if len(days) >= MIN_DAYS else None
                row["target_gap_pp"] = TARGET_APR - annual if len(days) >= MIN_DAYS else None
    return report


def public_study(root: Path, study: str = "funding_study") -> dict[str, Any] | None:
    """Project only scalar study statistics, with no raw state, config, paths or worker errors."""
    doc = dict_or_empty(read_json_safe(root / PORTFOLIOS_DIR / f"{study}.json"))
    if not doc:
        return None
    keys = {
        "as_of_ms",
        "complete",
        "days",
        "windows",
        "current",
        "comparisons",
        "net_equity_usd",
        "cum_turnover_usd",
        "effective_pct",
        "coin_net_pct",
        "net_pnl_usd",
        "max_abs_delta_pct",
        "max_dd_pct",
        "worst_day_pct",
        "daily_vol_pct",
        "physical_rebalance_usd",
        "overlay_usd",
        "sleeve_fees_usd",
        "costs_usd",
        "excess_vs_tier0_usd",
        "excess_after_double_costs_usd",
        "delta_vs_control_usd",
        "delta_without_best_day_usd",
        "delta_after_double_costs_usd",
        "delta_vs_reserve_usd",
        "risk_no_worse",
        "mean_daily_delta_usd",
        "simultaneous_ci95_usd",
        "evidence_sufficient",
        *STUDIES[study],
        *SLEEVES,
    }

    if study == "v6_study":
        keys.update({BASIS, "target_net_apr_pct", "net_apr_pct", "target_gap_pp", "depeg_5pct_usd"})
        status = dict_or_empty(read_json_safe(root / PRIVATE / "status.json"))
        if status:
            doc["research"] = status
            keys.update({"research", "ts_ms", "ward", "wick", "basis", "nfrc", "breakout", "hysteresis",
                         "cycles", "required", "targets", "admitted", "without_funding_usd", "without_best_coin_usd",
                         "ok", "closed", "pairs", "after_double_costs_usd", "eligible", "gate_ready",
                         "sharpe_lower", "gain_vs_blend_pp"})

    def project(value: Any, parent: str = "") -> Any:
        if isinstance(value, dict):
            return {
                k: project(v, k)
                for k, v in value.items()
                if k in keys
                or (parent == "windows" and k.isdigit())
                or (parent == "coin_net_pct" and re.fullmatch(r"[A-Za-z0-9:._-]{1,32}", k))
            }
        if parent == "simultaneous_ci95_usd" and isinstance(value, list):
            return [project(x) for x in value[:2]]
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    return {**project(doc), "min_days": MIN_DAYS}
