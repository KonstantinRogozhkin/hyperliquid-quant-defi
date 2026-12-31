"""The rebalance journal: reasons, costs, churn and the HLP lockup at every rebalance."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.telemetry._shared import (
    _clean_str,
    _f,
    _fmt_utc,
    _opt_f,
    _row_ts_ms,
    normalize_rebalance_reason,
)
from hl_quant.portfolio.sleeve_trades import TAIL_SWEEP_TRIGGER

_PROTECTIVE_TRIGGERS = {"paper_risk_budget", "hard_limit_breach"}
# Where the money of a risk cut goes: growth here is not a purchase.
_CUT_PROCEEDS_KEYS = {"tier0_lending_reserve", "hlp_savings_reserve", "uninvested_cash"}


@dataclass
class RebalanceJournal:
    """Rows, reasons, cost and turnover of the window; ``cost_all_usd`` and the 24h jump ignore the window."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    cost_all_usd: float = 0.0
    turnover_usd: float = 0.0
    target_jump_24h_pct: float | None = None


def _hlp_deposit_times(ap: dict[str, Any] | None, ap_ticks_df: pd.DataFrame | None) -> tuple[int, int]:
    """``(first known deposit, last deposit of the state)``."""
    running_hlp_deposit_ms = 0
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        t0_col = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
        if t0_col:
            t0_ms = int(_f(ap_ticks_df.iloc[0].get(t0_col)))
            w0_hlp = (
                _f(ap_ticks_df.iloc[0].get("w_hlp_savings_reserve"))
                if "w_hlp_savings_reserve" in ap_ticks_df.columns
                else 0.0
            )
            if t0_ms > 0 and w0_hlp > 0.005:
                running_hlp_deposit_ms = t0_ms
    ap_hlp_dep_st = int(_f((ap or {}).get("hlp_last_deposit_ts_ms"))) if isinstance(ap, dict) else 0
    if running_hlp_deposit_ms <= 0 and ap_hlp_dep_st > 0:
        running_hlp_deposit_ms = ap_hlp_dep_st
    return running_hlp_deposit_ms, ap_hlp_dep_st


def _hlp_lockup_remaining_hours(
    rec: dict[str, Any],
    *,
    ts_ms: int,
    before_weights: dict[str, Any] | None,
    running_deposit_ms: int,
    state_deposit_ms: int,
) -> float:
    eff_hlp_dep_ms = running_deposit_ms
    if state_deposit_ms > 0 and ts_ms >= state_deposit_ms:
        eff_hlp_dep_ms = max(eff_hlp_dep_ms, state_deposit_ms)
    hlp_lockup_rem_h = _opt_f(rec.get("hlp_lockup_remaining_hours"))
    if hlp_lockup_rem_h is None:
        if eff_hlp_dep_ms > 0 and ts_ms >= eff_hlp_dep_ms:
            rem_h = max(0.0, 96.0 - (ts_ms - eff_hlp_dep_ms) / 3_600_000.0)
            bw_hlp = _f((before_weights or {}).get("hlp_savings_reserve"))
            hlp_lockup_rem_h = round(rem_h, 2) if (bw_hlp > 0.001 or rem_h > 0.0) else 0.0
        else:
            hlp_lockup_rem_h = 0.0
    return hlp_lockup_rem_h


def _trigger_reason(
    rec: dict[str, Any], *, raw_r: str, norm_r: str, opt_jump: float | None, market_nav_drift: float | None
) -> str:
    trig_raw = _clean_str(rec.get("trigger_reason"), default="")
    if norm_r == "risk_budget":
        # A cut by the risk budget is journalled with the drift that came with it ("regime_shift").
        trigger_reason = raw_r
    elif trig_raw:
        trigger_reason = trig_raw
    else:
        rl = raw_r.lower()
        if "hard" in rl or "cap" in rl or "breach" in rl:
            trigger_reason = "hard_limit_breach"
        elif "initial" in rl or "restart" in rl or "manual" in rl or "deploy" in rl:
            trigger_reason = "manual_or_deploy_restart"
        elif "regime" in rl or (
            opt_jump is not None
            and opt_jump >= 5.0
            and (market_nav_drift is None or opt_jump > market_nav_drift * 1.25)
        ):
            trigger_reason = "regime_shift"
        else:
            trigger_reason = "drift_band_breach"
    return trigger_reason


def _reverses_within_6h(
    ts_ms: int,
    cur_deltas: dict[str, float],
    prior_rebal_deltas: list[tuple[int, dict[str, float]]],
    trigger_reason: str,
) -> bool:
    reversal_legs = cur_deltas
    if trigger_reason.strip().lower() in _PROTECTIVE_TRIGGERS:
        # A cut by a risk limit is not churn, but such a rebalance may also buy: a buyback still counts.
        reversal_legs = {k: d for k, d in cur_deltas.items() if d > 0.0 and k not in _CUT_PROCEEDS_KEYS}
    for prev_ts, prev_d in prior_rebal_deltas:
        if 0 < (ts_ms - prev_ts) <= 6 * 3_600_000:
            for dk, dv in reversal_legs.items():
                pdv = prev_d.get(dk, 0.0)
                if dv * pdv < 0.0 and abs(dv) >= 0.02 and abs(pdv) >= 0.02:
                    return True
    return False


def _journal_row(
    rec: dict[str, Any],
    *,
    ts_ms: int,
    raw_r: str,
    norm_r: str,
    trigger_reason: str,
    bw_obj: dict[str, Any] | None,
    aw_obj: dict[str, Any] | None,
    turn_u: float,
    cost_u: float,
    opt_jump: float | None,
    market_nav_drift: float | None,
    reverses_prev_6h: bool,
    hlp_lockup_rem_h: float,
    residual_dust_sleeves: list[dict[str, Any]],
) -> dict[str, Any]:
    exp_uplift_7d = _opt_f(rec.get("expected_7d_yield_uplift_usd"))
    exp_daily_uplift = _opt_f(rec.get("delta_expected_daily_net_carry_usd"))
    if exp_daily_uplift is None and exp_uplift_7d is not None:
        exp_daily_uplift = round(exp_uplift_7d / 7.0, 4)
    payback_days = _opt_f(rec.get("rebalance_payback_days_est"))
    if payback_days is None:
        if exp_uplift_7d is not None and exp_uplift_7d > 0.0:
            payback_days = round((cost_u / exp_uplift_7d) * 7.0, 2)
        elif exp_daily_uplift is not None and exp_daily_uplift > 0.0:
            payback_days = round(cost_u / exp_daily_uplift, 2)

    return {
        "ts_ms": ts_ms,
        "date": _clean_str(rec.get("observed_at_utc"), _fmt_utc(ts_ms), default=""),
        "reason": norm_r,
        "reason_raw": raw_r,
        "trigger_reason": trigger_reason,
        "before_weights": bw_obj,
        "after_weights": aw_obj,
        "turnover_usd": round(turn_u, 2),
        "cost_usd": round(cost_u, 4),
        "expected_daily_carry_uplift_usd": round(exp_daily_uplift, 4) if exp_daily_uplift is not None else None,
        "estimated_rebalance_payback_days": round(payback_days, 2) if payback_days is not None else None,
        "reverses_previous_rebalance_within_6h": reverses_prev_6h,
        "hlp_lockup_remaining_hours": round(hlp_lockup_rem_h, 2),
        **(
            {"hlp_locked_weight_before": round(locked_before, 6)}
            if (locked_before := _opt_f(rec.get("hlp_locked_weight_before"))) is not None
            else {}
        ),
        "counterfactual_no_rebal_delta_usd": round(cost_u, 4),
        "drift_breakdown": {
            "market_nav_drift_pct": market_nav_drift,
            "optimizer_target_jump_pct": opt_jump,
            "expected_7d_yield_uplift_usd": exp_uplift_7d,
            "rebalance_cost_usd": round(cost_u, 4),
            "rebalance_payback_days": payback_days,
            "residual_dust_sleeves": [d["sleeve"] for d in residual_dust_sleeves],
        },
    }


def read_rebalance_journal(
    ap: dict[str, Any] | None,
    ap_ticks_df: pd.DataFrame | None,
    rebal_df: pd.DataFrame | None,
    *,
    now_ms: int | None,
    cutoff_ms: int,
    residual_dust_sleeves: list[dict[str, Any]],
) -> RebalanceJournal:
    """Walk the whole journal in time order; only rows inside the window are listed and counted."""
    journal = RebalanceJournal()
    eff_now_ms = (
        int(now_ms) if (now_ms is not None and now_ms > 0) else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    )
    ap_last_ts_24h = (
        int(_f((ap or {}).get("last_tick_ms") or (ap or {}).get("observed_at_ms"))) if isinstance(ap, dict) else 0
    )
    cutoff_24h_ms = (ap_last_ts_24h if ap_last_ts_24h > 0 else eff_now_ms) - 86_400_000
    prior_rebal_deltas: list[tuple[int, dict[str, float]]] = []
    running_hlp_deposit_ms, ap_hlp_dep_st = _hlp_deposit_times(ap, ap_ticks_df)
    if rebal_df is None or rebal_df.empty:
        return journal

    rebal_recs_sorted = sorted(string_records(rebal_df), key=_row_ts_ms)
    for rec in rebal_recs_sorted:
        ts_ms = _row_ts_ms(rec)
        bw = rec.get("before_weights_json")
        aw = rec.get("after_weights_json")
        bw_obj = (
            json.loads(bw) if isinstance(bw, str) and bw.startswith("{") else (bw if isinstance(bw, dict) else None)
        )
        aw_obj = (
            json.loads(aw) if isinstance(aw, str) and aw.startswith("{") else (aw if isinstance(aw, dict) else None)
        )

        # Track chronological HLP lockup remaining hours and weight-delta reversals even across window boundaries
        hlp_lockup_rem_h = _hlp_lockup_remaining_hours(
            rec,
            ts_ms=ts_ms,
            before_weights=bw_obj,
            running_deposit_ms=running_hlp_deposit_ms,
            state_deposit_ms=ap_hlp_dep_st,
        )

        cur_deltas: dict[str, float] = {}
        if isinstance(bw_obj, dict) and isinstance(aw_obj, dict):
            for dk in set(bw_obj) | set(aw_obj):
                cur_deltas[str(dk)] = _f(aw_obj.get(dk)) - _f(bw_obj.get(dk))
            if cur_deltas.get("hlp_savings_reserve", 0.0) > 0.005 and ts_ms > 0:
                running_hlp_deposit_ms = ts_ms

        raw_r = _clean_str(rec.get("reason"), default="weight_drift")
        norm_r = normalize_rebalance_reason(raw_r)
        opt_jump = _opt_f(rec.get("optimizer_target_jump_pct"))
        market_nav_drift = _opt_f(rec.get("market_nav_drift_pct"))
        if market_nav_drift is None:
            market_nav_drift = _opt_f(rec.get("nav_drift_pct"))

        trigger_reason = _trigger_reason(
            rec, raw_r=raw_r, norm_r=norm_r, opt_jump=opt_jump, market_nav_drift=market_nav_drift
        )
        reverses_prev_6h = False
        if cur_deltas and ts_ms > 0:
            reverses_prev_6h = _reverses_within_6h(ts_ms, cur_deltas, prior_rebal_deltas, trigger_reason)
            prior_rebal_deltas.append((ts_ms, cur_deltas))

        cost_u_all = _f(rec.get("cost_usd"), _f(rec.get("rebalance_cost_usd")))
        journal.cost_all_usd += cost_u_all

        # Compute 24h target-jump turnover BEFORE applying requested window cutoff so short windows never erase 24h churn telemetry
        if ts_ms >= cutoff_24h_ms and opt_jump is not None:
            journal.target_jump_24h_pct = round((journal.target_jump_24h_pct or 0.0) + max(0.0, opt_jump), 2)

        if cutoff_ms > 0 and ts_ms > 0 and ts_ms < cutoff_ms:
            continue
        if rec.get("trigger_reason") != TAIL_SWEEP_TRIGGER:
            journal.reasons[norm_r] = journal.reasons.get(norm_r, 0) + 1
        cost_u = cost_u_all
        journal.cost_usd += cost_u
        turn_u = _opt_f(rec.get("turnover_usd"))
        gross_eq_r = max(_f(rec.get("gross_equity_usd"), _f((ap or {}).get("gross_equity_usd"))), 1.0)
        if turn_u is None:
            turn_u = round((_f(rec.get("turnover_pct")) / 100.0) * gross_eq_r, 2)
        journal.turnover_usd += max(0.0, turn_u)
        journal.rows.append(
            _journal_row(
                rec,
                ts_ms=ts_ms,
                raw_r=raw_r,
                norm_r=norm_r,
                trigger_reason=trigger_reason,
                bw_obj=bw_obj,
                aw_obj=aw_obj,
                turn_u=turn_u,
                cost_u=cost_u,
                opt_jump=opt_jump,
                market_nav_drift=market_nav_drift,
                reverses_prev_6h=reverses_prev_6h,
                hlp_lockup_rem_h=hlp_lockup_rem_h,
                residual_dust_sleeves=residual_dust_sleeves,
            )
        )
    return journal


def merge_state_reasons(rebalance_reasons: dict[str, int], ap: dict[str, Any] | None, *, cutoff_ms: int) -> None:
    """Over the whole history the state may have counted more rebalances than the journal still holds."""
    # The fund state files risk-budget cuts under ``cap_breach``: the journal has already counted those.
    state_reasons = dict_or_empty((ap or {}).get("rebalance_reasons"))
    if cutoff_ms <= 0 and sum(int(_f(v)) for v in state_reasons.values()) > sum(rebalance_reasons.values()):
        for rk, rv in state_reasons.items():
            nr = normalize_rebalance_reason(str(rk))
            named = rebalance_reasons.get("risk_budget", 0) if nr == "cap_breach" else 0
            rebalance_reasons[nr] = max(rebalance_reasons.get(nr, 0), int(_f(rv)) - named)
