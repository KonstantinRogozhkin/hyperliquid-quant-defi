"""Same-start V3 virtual experiments. Read the shared ledgers, never change a policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.portfolios.excess import (
    COST_COLUMNS,
    MIN_DAYS,
    common_ticks,
    daily_excess,
    day_iso,
    max_drawdown_pct,
    paired_delta_usd,
    paired_test,
    score_excess,
)
from hl_quant.autopilot.risk_budget import DAY_MS
from hl_quant.common.portfolio_store import PRIMARY_ID, portfolio_store

CONTROL = "lab_v3_control"
ARMS = (CONTROL, "lab_v3_half_overlay", "lab_v3_funding_vr")


def _latest_epoch(ticks: pd.DataFrame) -> pd.DataFrame:
    frame = ticks.sort_values("tick_ms", kind="stable").drop_duplicates("tick_ms", keep="last")
    if frame.empty or pd.isna(frame.config_hash.iloc[-1]) or not frame.config_hash.iloc[-1]:
        return frame.iloc[:0]
    changed = frame.config_hash.ne(frame.config_hash.shift()).fillna(True)
    return frame[changed.cumsum() == changed.sum()]


def _window(ticks: pd.DataFrame, start: int, end: int, marks: frozenset[int]) -> dict[str, Any]:
    frame = ticks[ticks.tick_ms.between(start, end)]
    marked = frame[frame.tick_ms.isin(marks)]
    close = marked.groupby(marked.tick_ms // DAY_MS).net_equity_usd.last()
    returns = close.pct_change(fill_method=None).dropna().to_numpy(dtype=float)
    charged = frame.iloc[1:]
    costs = charged[[*COST_COLUMNS, "fund_sleeve_fees_usd", "overlay_rebal_cost_usd"]].to_numpy(dtype=float)
    complete = bool(
        charged.fund_fee_coverage_complete.eq(True).fillna(False).all()
        and np.isfinite(
            frame[["net_equity_usd", "tier0_lending_apr_pct", "net_directional_exposure_pct"]].to_numpy(dtype=float)
        ).all()
        and (frame.net_equity_usd > 0).all()
        and np.isfinite(costs).all()
        and (costs >= 0).all()
        and (charged.rebalance_cost_usd >= charged.overlay_rebal_cost_usd).all()
    )
    # Embedded in net NAV. Only deduct these amounts again in the stress scenario.
    fees = charged[list(COST_COLUMNS)].sum().sum() + charged.fund_sleeve_fees_usd.sum()
    return {
        "net_pnl_usd": float(close.iloc[-1] - close.iloc[0]),
        "max_abs_delta_pct": float(frame.net_directional_exposure_pct.abs().max()),
        "max_dd_pct": max_drawdown_pct(frame, start, end),
        "worst_day_pct": float(returns.min() * 100),
        "daily_vol_pct": float(returns.std() * 100),
        "physical_rebalance_usd": float((charged.rebalance_cost_usd - charged.overlay_rebal_cost_usd).sum()),
        "overlay_usd": float(charged.overlay_rebal_cost_usd.sum()),
        "sleeve_fees_usd": float(charged.fund_sleeve_fees_usd.sum()),
        "costs_usd": float(fees) if complete else None,
    }


def compare_lab(
    ledgers: dict[str, pd.DataFrame], now_ms: int, *, arms: tuple[str, ...] = ARMS
) -> dict[str, Any]:
    """Only compare the most recent consecutive, fully observed days with identical endpoint marks.

    A day closes at the last tick all arms share, so one arm's urgent tick near midnight does not end the series.
    """
    report: dict[str, Any] = {"as_of_ms": now_ms, "days": 0, "windows": {}, "comparisons": {}}
    frames = {k: _latest_epoch(ledgers[k][ledgers[k].tick_ms <= now_ms]) for k in arms}
    marks = common_ticks(frames.values())
    daily = {k: daily_excess(df, marks=marks) for k, df in frames.items()}
    days: list[int] = []
    day = now_ms // DAY_MS - 1
    while all(day in d and d[day]["covered"] for d in daily.values()):
        if len({(d[day]["open_ms"], d[day]["close_ms"]) for d in daily.values()}) != 1:
            break
        days.append(day)
        day -= 1
    if not days:
        return report
    days.reverse()
    control = daily[arms[0]]
    report.update(days=len(days), first_day=day_iso(days[0]), last_day=day_iso(days[-1]))
    for n in sorted({1, 7, MIN_DAYS, len(days)}):
        if n <= len(days):
            start, end = control[days[-n]]["open_ms"], control[days[-1]]["close_ms"]
            report["windows"][str(n)] = {k: _window(df, start, end, marks) for k, df in frames.items()}
    if len(days) < MIN_DAYS:
        return report
    metrics = report["windows"][str(len(days))]
    baseline = metrics[arms[0]]
    deltas, passed = {}, {}
    for k in arms[1:]:
        row = metrics[k]
        delta = paired_delta_usd(daily[k], control, days)
        deltas[k] = delta
        risk_ok = (
            row["max_dd_pct"] <= baseline["max_dd_pct"]
            and row["daily_vol_pct"] <= baseline["daily_vol_pct"]
            and row["worst_day_pct"] >= baseline["worst_day_pct"]
            and row["max_abs_delta_pct"] <= baseline["max_abs_delta_pct"]
        )
        excess = sum(daily[k][d]["excess"] * daily[k][d]["open_usd"] for d in days)
        stress = sum(delta) - row["costs_usd"] if row["costs_usd"] is not None else None
        passed[k] = bool(
            risk_ok
            and stress is not None
            and excess > row["costs_usd"]
            and baseline["costs_usd"] is not None
            and score_excess(delta, max_drawdown_pct=row["max_dd_pct"], stressed_excess=stress)["evidence_sufficient"]
        )
        report["comparisons"][k] = {
            "risk_no_worse": risk_ok,
            "excess_vs_tier0_usd": excess,
            "delta_after_double_costs_usd": stress,
        }
    for k, test in (paired_test(deltas, candidate_sufficient=passed) or {}).items():
        report["comparisons"][k].update(test)
    return report


def transfer_costs(ticks: pd.DataFrame, transfers: pd.DataFrame, now_ms: int) -> dict[str, Any]:
    """Trailing costs across epochs. Attribute the ledger charge once, even if transfer rows repeat."""
    frame = ticks[ticks.tick_ms <= now_ms].sort_values("tick_ms", kind="stable").drop_duplicates("tick_ms", keep="last")
    frame = frame.reindex(columns=["tick_ms", "config_hash", "rebalance_cost_usd", "overlay_rebal_cost_usd"])
    previous = frame.config_hash.shift()
    changed = previous.notna() & frame.config_hash.notna() & previous.ne(frame.config_hash)
    labels: dict[int, str] = {}
    if {"tick_ms", "reason", "trigger_reason"} <= set(transfers):
        for row in transfers.dropna(subset=["tick_ms"]).drop_duplicates("tick_ms", keep="last").to_dict("records"):
            trigger = str(row["trigger_reason"])
            if trigger == "hard_limit_breach" or str(row["reason"]) in {"paper_risk_budget", "hard_limit_breach"}:
                labels[int(row["tick_ms"])] = "protective"
            elif trigger == "regime_shift":
                labels[int(row["tick_ms"])] = "regime_shift"
            elif trigger == "drift_band_breach":
                labels[int(row["tick_ms"])] = "drift"
    # A config transition is an observed coincidence, not proof of the cause of a transfer.
    reason = frame.tick_ms.map(labels).astype("string").fillna("unclassified")
    reason = reason.mask(changed & reason.ne("protective"), "config_transition")
    physical = frame.rebalance_cost_usd - frame.overlay_rebal_cost_usd
    out = {}
    for days in (1, 7, 30):
        take = frame.tick_ms > now_ms - days * DAY_MS
        values = physical[take]
        overlay = frame.overlay_rebal_cost_usd[take]
        valid = bool(
            len(values)
            and np.isfinite(values).all()
            and (values >= 0).all()
            and np.isfinite(overlay).all()
            and (overlay >= 0).all()
        )
        out[str(days)] = {
            "ticks": int(take.sum()),
            "first_ms": int(frame.tick_ms[take].iloc[0]) if take.any() else None,
            "last_ms": int(frame.tick_ms[take].iloc[-1]) if take.any() else None,
            "overlay_usd": float(overlay.sum()) if valid else None,
            "physical_by_reason_usd": {
                k: float(values[reason[take] == k].sum())
                for k in ("config_transition", "protective", "regime_shift", "drift", "unclassified")
            }
            if valid
            else None,
        }
    return out


def lab_report(data_root: Path, now_ms: int) -> dict[str, Any]:
    ledgers = {pid: pd.read_parquet(portfolio_store(data_root, pid).ticks) for pid in ARMS}
    report = compare_lab(ledgers, now_ms)
    primary = portfolio_store(data_root).ticks
    if primary.exists():
        ledgers[PRIMARY_ID] = pd.read_parquet(primary)
    report["trailing_transfers"] = {}
    for pid, ticks in ledgers.items():
        path = portfolio_store(data_root, pid).rebalances
        transfers = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        report["trailing_transfers"][pid] = transfer_costs(ticks, transfers, now_ms)
    return report
