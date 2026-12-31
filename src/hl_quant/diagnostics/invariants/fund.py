"""The fund's own books: attribution drift, rebalance churn and the HLP lockup (INV-01, INV-02, INV-03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import round_shown, signed_shown
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.health_sla import _f, _opt_f
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant
from hl_quant.portfolio.sleeve_trades import TAIL_SWEEP_TRIGGER


def check_inv01(ctx: InvariantContext) -> dict[str, Any]:
    """|autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5"""
    ap_attr = ctx.attribution
    unattr_pnl = _f(ap_attr.get("unattributed_pnl_usd"))
    recon = dict_or_empty(ap_attr.get("reconciliation"))
    sum_sleeve_pnl = _f(
        recon.get("sum_sleeve_pnl_usd"),
        sum(_f(s.get("pnl_itd_usd")) for s in (ap_attr.get("sleeves") or []) if isinstance(s, dict)),
    )
    inv01_thresh = round(0.02 * abs(sum_sleeve_pnl) + 5.0, 2)
    inv01_fail = bool(ctx.fund_state) and abs(unattr_pnl) >= inv01_thresh
    return make_invariant(
        "INV-01",
        code="AUTOPILOT_UNATTRIBUTED_PNL_DRIFT",
        status="FAIL" if inv01_fail else "PASS",
        severity="critical" if inv01_fail else "ok",
        component="autopilot",
        formula="|autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5",
        message=(
            f"Autopilot unattributed PnL ${signed_shown(unattr_pnl, 2)} exceeds tolerance ±${inv01_thresh:.2f} (gross sleeve PnL ${signed_shown(sum_sleeve_pnl, 2)})"
            if inv01_fail
            else f"Autopilot accounting reconciled within ±${inv01_thresh:.2f} (unattributed ${signed_shown(unattr_pnl, 2)})"
        ),
        metric_value=round_shown(unattr_pnl, 2),
        threshold=inv01_thresh,
        evidence={
            "unattributed_pnl_usd": round_shown(unattr_pnl, 2),
            "sum_sleeve_pnl_usd": round_shown(sum_sleeve_pnl, 2),
        },
    )


def _tick_ledger_costs(
    data_root: Path, ap_state: dict[str, Any], eff_inv02_cutoff_ms: int
) -> tuple[float, float, float | None]:
    """Overlay cost, rebalance cost and fund P&L of the tick ledger since the cutoff.

    A ledger that fails half-way returns what was read before the failure.
    """
    overlay_cost_24h = 0.0
    ticks_rebal_cost_24h = 0.0
    window_pnl_24h_usd: float | None = None
    ap_ticks_path = portfolio_store(data_root).ticks
    if ap_ticks_path.is_file():
        try:
            from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
            from hl_quant.domain.share_history import fund_ledger

            ap_tdf = _read_parquet_cached(ap_ticks_path)
            if ap_tdf is not None and not ap_tdf.empty:
                ts_c = "tick_ms" if "tick_ms" in ap_tdf.columns else ("ts_ms" if "ts_ms" in ap_tdf.columns else None)
                if ts_c is not None:
                    df_w = ap_tdf[ap_tdf[ts_c].astype(float) >= float(eff_inv02_cutoff_ms)]
                    if not df_w.empty:
                        ov_col = next(
                            (c for c in ("overlay_rebal_cost_usd", "tick_overlay_rebal_cost_usd") if c in df_w.columns),
                            None,
                        )
                        explicit_ov = float(df_w[ov_col].fillna(0.0).abs().sum()) if ov_col is not None else 0.0
                        non_rebal_cost = 0.0
                        if "rebalance_cost_usd" in df_w.columns:
                            ticks_rebal_cost_24h = float(df_w["rebalance_cost_usd"].fillna(0.0).abs().sum())
                            if "rebalanced" in df_w.columns:
                                non_reb_mask = ~df_w["rebalanced"].fillna(False).astype(bool)
                                non_rebal_cost = float(
                                    df_w.loc[non_reb_mask, "rebalance_cost_usd"].fillna(0.0).abs().sum()
                                )
                        overlay_cost_24h = max(explicit_ov, non_rebal_cost)
                ledger = fund_ledger(ap_tdf, ap_state)
                bounds = ledger.bounds(eff_inv02_cutoff_ms) if ledger else None
                if bounds is not None:
                    window_pnl_24h_usd = round_shown(bounds[1] - bounds[0], 2)
        except Exception as exc:
            note_degraded(__name__, "inv02_fund_ticks", exc)
    return overlay_cost_24h, ticks_rebal_cost_24h, window_pnl_24h_usd


def check_inv02(ctx: InvariantContext) -> dict[str, Any]:
    """rebalance_turnover_24h < 0.5 * NAV and no weight reversal within <6h"""
    ap_attr, ap_state = ctx.attribution, ctx.fund_state
    has_ap = bool(ap_state)
    norm_window, cutoff_ms = ctx.window, ctx.cutoff_ms
    cutoff_24h_ms = ctx.now_ms - 86_400_000
    rebalances = [r for r in (ap_attr.get("rebalances") or []) if isinstance(r, dict)]
    ap_last_tick_ms = int(_f(ap_state.get("last_tick_ms"), 0.0))
    ap_cutoff_24h_ms = (ap_last_tick_ms - 86_400_000) if ap_last_tick_ms > 0 else cutoff_24h_ms
    eff_inv02_cutoff_ms = (
        max(ap_cutoff_24h_ms, cutoff_ms) if (norm_window == "since_deploy" and cutoff_ms > 0) else ap_cutoff_24h_ms
    )
    # Tail sweeps are not rotations, and their cost is already in ``overlay_cost_24h`` below.
    rebal_24h = [
        r
        for r in rebalances
        if int(_f(r.get("ts_ms"))) >= eff_inv02_cutoff_ms and r.get("trigger_reason") != TAIL_SWEEP_TRIGGER
    ]
    ap_nav = max(_f(ap_state.get("gross_equity_usd"), _f(ap_state.get("starting_capital_usd"), 250_000.0)), 1.0)
    turnover_24h_usd = round(sum(max(0.0, _f(r.get("turnover_usd"))) for r in rebal_24h), 2)
    rebal_cost_from_log = sum(abs(_f(r.get("cost_usd"))) for r in rebal_24h)
    overlay_cost_24h, ticks_rebal_cost_24h, window_pnl_24h_usd = _tick_ledger_costs(
        ctx.data_root, ap_state, eff_inv02_cutoff_ms
    )
    rebal_cost_24h = round(max(rebal_cost_from_log + overlay_cost_24h, ticks_rebal_cost_24h), 2)
    ping_pong_events = [r for r in rebal_24h if r.get("reverses_previous_rebalance_within_6h") is True]
    inv02_thresh = round(0.5 * ap_nav, 2)
    # One-way low-cost policy/onboarding rebalances with 0 reversals and <=5 bps total fee impact
    # are structural allocation shifts rather than ping-pong churn (warn when >1 shift, fail on reversals or high burn).
    single_low_cost_deploy = (
        len(rebal_24h) == 1 and not ping_pong_events and rebal_cost_24h <= max(25.0, 0.0005 * ap_nav)
    )
    multi_low_cost_policy_shift = (
        len(rebal_24h) >= 2 and not ping_pong_events and rebal_cost_24h <= max(25.0, 0.0005 * ap_nav)
    )
    inv02_fail = has_ap and (
        bool(ping_pong_events)
        or (turnover_24h_usd >= inv02_thresh and not single_low_cost_deploy and not multi_low_cost_policy_shift)
    )
    inv02_warn = has_ap and (not inv02_fail) and (turnover_24h_usd >= inv02_thresh and multi_low_cost_policy_shift)
    span_min = 0.0
    if len(rebal_24h) >= 2:
        ts_sorted = sorted(int(_f(r.get("ts_ms"))) for r in rebal_24h if int(_f(r.get("ts_ms"))) > 0)
        if len(ts_sorted) >= 2:
            span_min = round((ts_sorted[-1] - ts_sorted[0]) / 60_000.0, 0)
    pnl_24h_label = f"${window_pnl_24h_usd:.2f}" if window_pnl_24h_usd is not None else "n/a"
    return make_invariant(
        "INV-02",
        code="AUTOPILOT_PING_PONG_CHURN",
        status="FAIL" if inv02_fail else ("WARN" if inv02_warn else "PASS"),
        severity="critical" if inv02_fail else ("warning" if inv02_warn else "ok"),
        component="autopilot",
        formula="rebalance_turnover_24h < 0.5 * NAV and no reversal within 6h",
        message=(
            f"{len(rebal_24h)} rebalances in {span_min:.0f}m (${turnover_24h_usd / 1000.0:.1f}k turnover); "
            f"rebalance cost (${rebal_cost_24h:.2f}) vs 24h net PnL ({pnl_24h_label}); "
            f"{len(ping_pong_events)} ping-pong reversal(s) <6h"
            if (inv02_fail or inv02_warn)
            else f"Autopilot 24h rebalance turnover ${turnover_24h_usd:,.2f} < ${inv02_thresh:,.2f} with zero <6h reversals"
        ),
        metric_value=turnover_24h_usd,
        threshold=inv02_thresh,
        evidence={
            "rebalances_24h_count": len(rebal_24h),
            "turnover_24h_usd": turnover_24h_usd,
            "rebalance_cost_24h_usd": rebal_cost_24h,
            "overlay_rebal_cost_24h_usd": round(overlay_cost_24h, 2),
            "window_pnl_24h_usd": window_pnl_24h_usd,
            "ping_pong_reversals_count": len(ping_pong_events),
        },
    )


def _hlp_tranches(ap_state: dict[str, Any]) -> list[tuple[int, float]]:
    ap_hlp_tranches: list[tuple[int, float]] = []
    raw_ap_tranches = ap_state.get("hlp_tranches")
    if isinstance(raw_ap_tranches, list):
        for tr_item in raw_ap_tranches:
            if not isinstance(tr_item, dict):
                continue
            tr_ts = int(_f(tr_item.get("ts_ms"), 0.0))
            tr_amt = _f(tr_item.get("amount_usd"), 0.0)
            if tr_ts > 0 and tr_amt > 1e-6:
                ap_hlp_tranches.append((tr_ts, tr_amt))
    return ap_hlp_tranches


def _material_hlp_deposits(data_root: Path) -> tuple[int | None, list[int]]:
    """Earliest rebalance and every material (>0.5%) HLP deposit of the full ``rebalances.parquet``.

    The unbounded journal is read, so window-filtered attribution (e.g. 24h) can never hide a deposit that
    occurred 24h-96h before a withdrawal.
    """
    full_rebal_earliest_ms: int | None = None
    full_material_hlp_inc_ms: list[int] = []
    ap_rebal_path = portfolio_store(data_root).rebalances
    if ap_rebal_path.is_file():
        try:
            from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

            full_rdf = _read_parquet_cached(ap_rebal_path)
            if full_rdf is not None and not full_rdf.empty:
                for rec in full_rdf.to_dict(orient="records"):
                    rec_ts = int(_f(rec.get("tick_ms"), _f(rec.get("ts_ms"))))
                    if rec_ts <= 0:
                        continue
                    if full_rebal_earliest_ms is None or rec_ts < full_rebal_earliest_ms:
                        full_rebal_earliest_ms = rec_ts
                    raw_bw = rec.get("before_weights_json")
                    raw_aw = rec.get("after_weights_json")
                    bw_rec = (
                        json.loads(raw_bw)
                        if isinstance(raw_bw, str) and raw_bw.startswith("{")
                        else (raw_bw if isinstance(raw_bw, dict) else None)
                    )
                    aw_rec = (
                        json.loads(raw_aw)
                        if isinstance(raw_aw, str) and raw_aw.startswith("{")
                        else (raw_aw if isinstance(raw_aw, dict) else None)
                    )
                    if isinstance(bw_rec, dict) and isinstance(aw_rec, dict):
                        if _f(aw_rec.get("hlp_savings_reserve")) > _f(bw_rec.get("hlp_savings_reserve")) + 0.005:
                            full_material_hlp_inc_ms.append(rec_ts)
        except Exception:
            full_rebal_earliest_ms = None
            full_material_hlp_inc_ms = []
    return full_rebal_earliest_ms, full_material_hlp_inc_ms


def _only_dust_was_locked(
    *,
    r_ts: int,
    a_hlp: float,
    lock_rem: float,
    ap_hlp_tranches: list[tuple[int, float]],
    ap_gross_eq_inv03: float,
    full_rebal_earliest_ms: int | None,
    full_material_hlp_inc_ms: list[int],
) -> bool:
    """Legacy rebalance rows without ``hlp_locked_weight_before``: was the withdrawal above the locked dust?

    Only exempt when the unbounded ``rebalances.parquet`` covers >=96h before ``r_ts`` with ZERO material (>0.5%)
    HLP deposits in (r_ts - 96h, r_ts] AND state still holds the untouched dust tranche matching ``lock_rem``.
    """
    hlp_dust_usd = max(10.0, 0.0005 * ap_gross_eq_inv03) if ap_gross_eq_inv03 > 0.0 else 10.0
    if not (
        ap_hlp_tranches
        and ap_gross_eq_inv03 > 0.0
        and r_ts > 0
        and full_rebal_earliest_ms is not None
        and full_rebal_earliest_ms <= r_ts - 96 * 3_600_000
        and not any((r_ts - 96 * 3_600_000) < inc_ts <= r_ts for inc_ts in full_material_hlp_inc_ms)
    ):
        return False
    locked_at_r = [
        (t_ts, t_amt)
        for t_ts, t_amt in ap_hlp_tranches
        if t_ts <= r_ts and 0.0 < (96.0 - (r_ts - t_ts) / 3_600_000.0) <= 96.0
    ]
    if not locked_at_r:
        return False
    newest_rem_h = max(0.0, 96.0 - (r_ts - max(t_ts for t_ts, _ in locked_at_r)) / 3_600_000.0)
    locked_usd_at_r = sum(t_amt for _, t_amt in locked_at_r)
    locked_w_at_r = locked_usd_at_r / ap_gross_eq_inv03
    return abs(newest_rem_h - lock_rem) <= 0.25 and locked_usd_at_r <= hlp_dust_usd and a_hlp >= locked_w_at_r - 0.005


def check_inv03(ctx: InvariantContext) -> dict[str, Any]:
    """hlp_savings_reserve locked principal does not decrease before 96h lockup expires"""
    ap_state, cutoff_ms = ctx.fund_state, ctx.cutoff_ms
    rebalances = [r for r in (ctx.attribution.get("rebalances") or []) if isinstance(r, dict)]
    hlp_violations: list[dict[str, Any]] = []
    last_hlp_inc_ms = int(_f(ap_state.get("hlp_last_deposit_ts_ms"), 0.0))
    ap_gross_eq_inv03 = max(
        _f(ap_state.get("gross_equity_usd"), 0.0),
        _f(ap_state.get("net_equity_usd"), 0.0),
        _f(ap_state.get("starting_capital_usd"), 0.0),
    )
    ap_hlp_tranches = _hlp_tranches(ap_state)
    full_rebal_earliest_ms, full_material_hlp_inc_ms = _material_hlp_deposits(ctx.data_root)
    # Sort all rebalances chronologically to detect early redemptions of locked principal
    rebal_chrono = sorted(rebalances, key=lambda r: int(_f(r.get("ts_ms"))))
    for r in rebal_chrono:
        r_ts = int(_f(r.get("ts_ms")))
        bw = dict_or_empty(r.get("before_weights"))
        aw = dict_or_empty(r.get("after_weights"))
        if not bw or not aw:
            continue
        b_hlp = _f(bw.get("hlp_savings_reserve"))
        a_hlp = _f(aw.get("hlp_savings_reserve"))
        rem_h = _opt_f(r.get("hlp_lockup_remaining_hours"))
        locked_w_before = _opt_f(r.get("hlp_locked_weight_before"))
        if a_hlp > b_hlp + 0.005 and r_ts > 0:
            last_hlp_inc_ms = r_ts
            full_material_hlp_inc_ms.append(r_ts)
        elif a_hlp < b_hlp - 0.005:
            # Metrics reuse ITD attribution. Keep earlier deposits for the 96h
            # lock calculation, but only count withdrawals in the requested window.
            if 0 < r_ts < cutoff_ms:
                continue
            lock_rem = rem_h
            if lock_rem is None and last_hlp_inc_ms > 0 and r_ts > last_hlp_inc_ms:
                lock_rem = max(0.0, 96.0 - (r_ts - last_hlp_inc_ms) / 3_600_000.0)
            if lock_rem is not None and lock_rem > 0.0:
                # 1. Explicit FIFO locked-weight telemetry: only fail if withdrawal dipped below locked tranches.
                if locked_w_before is not None:
                    if a_hlp >= locked_w_before - 0.005:
                        continue
                elif _only_dust_was_locked(
                    r_ts=r_ts,
                    a_hlp=a_hlp,
                    lock_rem=lock_rem,
                    ap_hlp_tranches=ap_hlp_tranches,
                    ap_gross_eq_inv03=ap_gross_eq_inv03,
                    full_rebal_earliest_ms=full_rebal_earliest_ms,
                    full_material_hlp_inc_ms=full_material_hlp_inc_ms,
                ):
                    continue
                hlp_violations.append(
                    {
                        "date": r.get("date"),
                        "before_weight": round(b_hlp, 4),
                        "after_weight": round(a_hlp, 4),
                        "hlp_lockup_remaining_hours": round(lock_rem, 2),
                        **(
                            {"hlp_locked_weight_before": round(locked_w_before, 4)}
                            if locked_w_before is not None
                            else {}
                        ),
                    }
                )
    inv03_fail = bool(hlp_violations)
    return make_invariant(
        "INV-03",
        code="HLP_LOCKUP_EARLY_REDEMPTION",
        status="FAIL" if inv03_fail else "PASS",
        severity="critical" if inv03_fail else "ok",
        component="autopilot",
        formula="hlp_savings_reserve weight does not decrease before 96h lockup expires",
        message=(
            f"HLP weight reduced prematurely ({hlp_violations[-1]['before_weight']:.4f} -> {hlp_violations[-1]['after_weight']:.4f}) "
            f"with {hlp_violations[-1]['hlp_lockup_remaining_hours']:.1f}h lockup remaining"
            if inv03_fail
            else "No early HLP 96h lockup redemptions detected"
        ),
        metric_value=len(hlp_violations),
        threshold=0,
        evidence={"violations": hlp_violations[-5:]},
    )
