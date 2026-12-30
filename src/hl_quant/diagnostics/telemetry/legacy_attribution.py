"""P&L of the fund's sleeves rebuilt from rebalance weights and sleeve tick curves, for states written without it.

The names are part of the ``hl_quant.hl_telemetry_diagnostics`` facade; ``attribution`` re-exports them.
"""

from __future__ import annotations

from bisect import bisect_right
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _read_json, _row_ts_ms


LEGACY_PRE_SCHEMA_SLEEVE_KEY = "legacy_pre_schema_sleeves"
LEGACY_PRE_SCHEMA_SLEEVE_LABEL = "Legacy pre-schema sleeves (unlogged weights)"


def _parse_weight_json(raw_json: Any) -> dict[str, float]:
    if isinstance(raw_json, dict):
        return {str(k): _f(v) for k, v in raw_json.items()}
    if isinstance(raw_json, str) and raw_json.strip().startswith("{"):
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                return {str(k): _f(v) for k, v in obj.items()}
        except Exception:
            return {}
    return {}


def _reconstruct_historical_sleeve_pnl(
    data_root: Path,
    ap: dict[str, Any],
    rebal_df: pd.DataFrame | None,
    *,
    skip_pre_weight_extrapolation: bool = False,
) -> dict[str, float]:
    """Reconstruct ITD per-sleeve USD PnL from rebalance weight intervals and sleeve tick curves."""
    ap_ticks = _read_parquet_cached(portfolio_store(data_root).ticks)
    start_ms = 0
    end_ms = int(_f(ap.get("last_tick_ms") or ap.get("observed_at_ms")))
    if ap_ticks is not None and not ap_ticks.empty:
        ts_col = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks.columns), None)
        if ts_col:
            valid_ts = ap_ticks[ts_col].dropna().astype("int64")
            if not valid_ts.empty:
                start_ms = int(valid_ts.iloc[0])
                if end_ms <= 0:
                    end_ms = int(valid_ts.iloc[-1])
    if start_ms <= 0:
        start_ms = int(_f(ap.get("started_at_ms")))

    start_cap = _f(ap.get("starting_capital_usd"), 250_000.0)
    # Each interval is (t_a, t_b, eq_ref, w_map, is_closing_weights).
    # `before_weights_json` and current `actual_weight_pct` snapshot closing weights (after interval return),
    # so opening allocation is recovered via alloc_end / (1 + r) -> pnl = alloc_end * (r / (1 + r)).
    intervals: list[tuple[int, int, float, dict[str, float], bool]] = []

    rebal_recs: list[tuple[int, dict[str, Any]]] = []
    if rebal_df is not None and not rebal_df.empty:
        for rec in string_records(rebal_df):
            rts = _row_ts_ms(rec)
            if rts > 0:
                rebal_recs.append((rts, rec))
        rebal_recs.sort(key=lambda x: x[0])

    if rebal_recs:
        first_ts, _first_rec = rebal_recs[0]
        if start_ms <= 0 or first_ts < start_ms:
            start_ms = first_ts
        if end_ms < rebal_recs[-1][0]:
            end_ms = rebal_recs[-1][0]
        # Find the earliest rebalance carrying valid before_weights_json.
        first_w_idx: int | None = None
        first_bw: dict[str, float] = {}
        for idx, (rts, rec) in enumerate(rebal_recs):
            bw_cand = _parse_weight_json(rec.get("before_weights_json"))
            if bw_cand:
                first_w_idx = idx
                first_bw = bw_cand
                if rts > start_ms and not (skip_pre_weight_extrapolation and idx > 0):
                    eq_first_w = _f(rec.get("gross_equity_usd"), start_cap)
                    intervals.append((start_ms, rts, eq_first_w, first_bw, True))
                break
        start_loop_idx = first_w_idx if first_w_idx is not None else 0
        for idx in range(start_loop_idx, len(rebal_recs)):
            rts, rec = rebal_recs[idx]
            nxt_ts = rebal_recs[idx + 1][0] if idx + 1 < len(rebal_recs) else end_ms
            if nxt_ts <= rts:
                continue
            aw = _parse_weight_json(rec.get("after_weights_json"))
            if aw:
                eq_a = _f(rec.get("gross_equity_usd"), start_cap)
                intervals.append((rts, nxt_ts, eq_a, aw, False))
            elif idx + 1 < len(rebal_recs):
                nxt_bw = _parse_weight_json(rebal_recs[idx + 1][1].get("before_weights_json"))
                if nxt_bw:
                    eq_b = _f(rebal_recs[idx + 1][1].get("gross_equity_usd"), start_cap)
                    intervals.append((rts, nxt_ts, eq_b, nxt_bw, True))
        if not intervals and not skip_pre_weight_extrapolation and start_ms > 0 and end_ms > start_ms:
            cur_w = {
                str(s["name"]): _f(s.get("actual_weight_pct")) / 100.0
                for s in (ap.get("sleeves") or [])
                if isinstance(s, dict) and s.get("name")
            }
            if cur_w:
                eq_end = _f(ap.get("gross_equity_usd"), start_cap)
                intervals.append((start_ms, end_ms, eq_end, cur_w, True))
    elif not skip_pre_weight_extrapolation and start_ms > 0 and end_ms > start_ms:
        cur_w = {
            str(s["name"]): _f(s.get("actual_weight_pct")) / 100.0
            for s in (ap.get("sleeves") or [])
            if isinstance(s, dict) and s.get("name")
        }
        eq_end = _f(ap.get("gross_equity_usd"), start_cap)
        intervals.append((start_ms, end_ms, eq_end, cur_w, True))

    if not intervals and not skip_pre_weight_extrapolation:
        return {}

    reconstructed: dict[str, float] = {}
    for sname, folder in _STRATEGY_FOLDERS.items():
        sdf = _read_parquet_cached(data_root / folder / "ticks.parquet")
        if sdf is None or sdf.empty:
            continue
        ts_col = next((c for c in ("tick_ms", "ts_ms") if c in sdf.columns), None)
        eq_col = next((c for c in ("equity_usd", "gross_equity_usd", "share_price") if c in sdf.columns), None)
        if not ts_col or not eq_col:
            continue
        work = sdf[[ts_col, eq_col]].dropna().sort_values(ts_col)
        if len(work) < 2:
            continue
        ts_vals = [int(v) for v in work[ts_col].tolist()]
        eq_vals = [float(v) for v in work[eq_col].tolist()]
        pnl_sum = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get(sname))
            if w <= 0.0 or t_b <= t_a or eq_ref <= 0.0:
                continue
            idx_a = max(0, min(len(ts_vals) - 1, bisect_right(ts_vals, t_a) - 1))
            idx_b = max(0, min(len(ts_vals) - 1, bisect_right(ts_vals, t_b) - 1))
            eq_s_a = eq_vals[idx_a]
            eq_s_b = eq_vals[idx_b]
            if eq_s_a > 0.0 and eq_s_b > 0.0:
                r_int = (eq_s_b / eq_s_a) - 1.0
                if is_closing:
                    if 1.0 + r_int > 1e-6:
                        pnl_sum += (eq_ref * w) * (r_int / (1.0 + r_int))
                else:
                    pnl_sum += (eq_ref * w) * r_int
        reconstructed[sname] = round(pnl_sum, 2)

    ys_apr = _f((ap.get("risk_telemetry") or {}).get("yield_stack_apr_pct"))
    if ys_apr <= 0.0:
        ys_snap = _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if isinstance(ys_snap, dict):
            from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

            ys_apr = max(
                (
                    _f(r.get("net_deposit_apr_pct"), _f(r.get("net_apr_pct")))
                    for r in (ys_snap.get("strategies") or [])
                    if isinstance(r, dict) and is_allocatable_yield_stack_strategy(r)
                ),
                default=0.0,
            )
    if ys_apr > 0.0:
        ys_pnl = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get("hyperevm_yield_stack"))
            if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                r_int = (ys_apr / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                if is_closing:
                    ys_pnl += (eq_ref * w) * (r_int / (1.0 + r_int))
                else:
                    ys_pnl += (eq_ref * w) * r_int
        reconstructed["hyperevm_yield_stack"] = round(ys_pnl, 2)

    t0_cum_auth = _f(ap.get("cum_tier0_lending_yield_usd"))
    if t0_cum_auth > 0.0:
        reconstructed["tier0_lending_reserve"] = round(t0_cum_auth, 2)
    else:
        t0_apr_rec = _f((ap.get("risk_telemetry") or {}).get("tier0_lending_apr_pct"), 5.0)
        if t0_apr_rec > 0.0:
            t0_pnl_rec = 0.0
            for t_a, t_b, eq_ref, w_map, is_closing in intervals:
                w = _f(w_map.get("tier0_lending_reserve"))
                if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                    r_int = (t0_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                    t0_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
            reconstructed["tier0_lending_reserve"] = round(t0_pnl_rec, 2)

    hlp_cum_auth = _f(ap.get("cum_hlp_savings_yield_usd"))
    if hlp_cum_auth > 0.0:
        reconstructed["hlp_savings_reserve"] = round(hlp_cum_auth, 2)
    else:
        hlp_apr_rec = _f((ap.get("risk_telemetry") or {}).get("hlp_reserve_apr_pct"), 10.0)
        if hlp_apr_rec > 0.0:
            hlp_pnl_rec = 0.0
            for t_a, t_b, eq_ref, w_map, is_closing in intervals:
                w = _f(w_map.get("hlp_savings_reserve"))
                if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                    r_int = (hlp_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                    hlp_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
            reconstructed["hlp_savings_reserve"] = round(hlp_pnl_rec, 2)

    cta_st_rec = ap["cta_state"] if isinstance(ap.get("cta_state"), dict) else None
    if isinstance(cta_st_rec, dict):
        cta_raw_pnl = _f(cta_st_rec.get("cum_pnl_usd"))
        cta_raw_cost = _f(cta_st_rec.get("cum_cost_usd"))
        cta_raw_yield = _f(cta_st_rec.get("cum_collateral_yield_usd"))
        if abs(cta_raw_pnl) > 1e-6 or abs(cta_raw_cost) > 1e-6 or abs(cta_raw_yield) > 1e-6:
            reconstructed["crisis_cta"] = round(cta_raw_pnl - cta_raw_cost + cta_raw_yield, 2)

    return reconstructed


def _reconstruct_legacy_null_weight_attribution(
    data_root: Path,
    ap: dict[str, Any],
    rebal_df: pd.DataFrame | None,
    *,
    target_gross_sleeve_usd: float,
) -> dict[str, float] | None:
    """Reconcile legacy states whose early rebalances lacked logged ``before_weights_json``.

    Avoids fabricating pre-schema per-sleeve PnL by extrapolating later weights backwards
    across unlogged rebalances. Instead:
    - Authoritative internal accumulators (Tier-0, HLP, CTA) keep exact ITD values.
    - External trading sleeves are reconstructed strictly over intervals with logged weights.
    - The exact unlogged pre-schema epoch residual is frozen once into
      ``legacy_pre_schema_sleeves`` so future accounting bugs are never masked.

    Returns ``None`` when no legacy null-weight rebalances precede logged-weight rebalances.
    """
    if rebal_df is None or rebal_df.empty or not math.isfinite(target_gross_sleeve_usd):
        return None
    rebal_recs: list[tuple[int, dict[str, Any]]] = []
    for rec in string_records(rebal_df):
        rts = _row_ts_ms(rec)
        if rts > 0:
            rebal_recs.append((rts, rec))
    if not rebal_recs:
        return None
    rebal_recs.sort(key=lambda x: x[0])

    first_w_idx: int | None = None
    for idx, (_rts, rec) in enumerate(rebal_recs):
        if _parse_weight_json(rec.get("before_weights_json")):
            first_w_idx = idx
            break
    if first_w_idx is None or first_w_idx == 0:
        return None

    rec_logged = _reconstruct_historical_sleeve_pnl(
        data_root,
        ap,
        rebal_df,
        skip_pre_weight_extrapolation=True,
    )
    if not rec_logged:
        return None
    known_sum = sum(_f(v) for v in rec_logged.values())
    legacy_residual = round(float(target_gross_sleeve_usd) - known_sum, 2)
    out = {k: round(_f(v), 2) for k, v in rec_logged.items()}
    if abs(legacy_residual) >= 0.01:
        out[LEGACY_PRE_SCHEMA_SLEEVE_KEY] = legacy_residual
    return out
