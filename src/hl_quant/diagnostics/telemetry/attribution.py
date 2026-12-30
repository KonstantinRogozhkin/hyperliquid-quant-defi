"""``/api/v1/autopilot/attribution`` payload builder and historical sleeve P&L reconstruction.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.domain.share_history import fund_ledger
from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.diagnostics.standards import (
    canonical_strategy_id,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
    strategy_mode,
)
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_FOLDERS,
    _clean_str,
    _f,
    _fmt_utc,
    _opt_f,
    _read_json,
    _row_ts_ms,
    normalize_rebalance_reason,
)
from hl_quant.diagnostics.telemetry.lookthrough import (
    _autopilot_allocation_map,
    _compute_lookthrough_metrics,
    _compute_sleeve_locked_usd,
    _detect_day0_bootstrap_cost_usd,
    _sleeve_daily_returns,
    _sleeve_intraday_nav_move_24h_pct,
)
from hl_quant.diagnostics.window_pnl import window_sleeve_pnl
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.cta_idle_cash import cta_idle_cash_and_swept_tier0 as _cta_idle_cash_and_swept_tier0
from hl_quant.portfolio.sleeve_trades import TAIL_SWEEP_TRIGGER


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


def build_autopilot_attribution_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    window: str = "itd",
    now_ms: int | None = None,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/autopilot/attribution`` payload."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=overview)

    ap_raw = (overview or {})["autopilot"] if isinstance((overview or {}).get("autopilot"), dict) else _read_json(portfolio_store(data_root).state)
    ap = normalize_autopilot_state(ap_raw, ticks_path=portfolio_store(data_root).ticks)
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap, overview=overview, analytics=analytics)

    sleeve_pnl_itd: dict[str, float] = {}
    if isinstance(ap, dict):
        raw_spnl = ap.get("sleeve_cum_pnl_usd")
        if isinstance(raw_spnl, dict):
            for k, v in raw_spnl.items():
                sleeve_pnl_itd[str(k)] = round(_f(v), 2)
        cta_pnl = _f((ap.get("cta_state") or {}).get("cum_pnl_usd"))
        if "crisis_cta" not in sleeve_pnl_itd and cta_pnl != 0.0:
            sleeve_pnl_itd["crisis_cta"] = round(cta_pnl, 2)
        t0_yield = _f(ap.get("cum_tier0_lending_yield_usd"))
        if "tier0_lending_reserve" not in sleeve_pnl_itd and t0_yield != 0.0:
            sleeve_pnl_itd["tier0_lending_reserve"] = round(t0_yield, 2)
        hlp_yield = _f(ap.get("cum_hlp_savings_yield_usd"))
        if "hlp_savings_reserve" not in sleeve_pnl_itd and hlp_yield != 0.0:
            sleeve_pnl_itd["hlp_savings_reserve"] = round(hlp_yield, 2)

    ap_ticks_df = _read_parquet_cached(portfolio_store(data_root).ticks)
    rebal_df = _read_parquet_cached(portfolio_store(data_root).rebalances)
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v1"):
        reconstructed_pnl = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        for sname, rval in reconstructed_pnl.items():
            if abs(_f(sleeve_pnl_itd.get(sname))) < 1e-6 and abs(rval) >= 1e-6:
                sleeve_pnl_itd[sname] = round(rval, 2)

    sleeve_rows: list[dict[str, Any]] = []
    seen_row_sleeves: set[str] = set()
    residual_dust_sleeves: list[dict[str, Any]] = []
    if isinstance(ap, dict):
        for s in ap.get("sleeves") or []:
            if not isinstance(s, dict) or not s.get("name"):
                continue
            sname = str(s["name"])
            seen_row_sleeves.add(sname)
            tw = round(_f(s.get("target_weight_pct")), 2)
            aw = round(_f(s.get("actual_weight_pct")), 2)
            alloc_u = round(_f(s.get("allocation_usd")), 2)
            sleeve_rows.append(
                {
                    "sleeve": sname,
                    "strategy_id": canonical_strategy_id(sname),
                    "mode": strategy_mode(sname),
                    "label": str(s.get("label") or sname),
                    "target_weight_pct": tw,
                    "actual_weight_pct": aw,
                    "allocation_usd": alloc_u,
                    "pnl_itd_usd": sleeve_pnl_itd.get(sname, 0.0),
                }
            )
            if tw <= 0.0 and aw > 0.1 and alloc_u > 1.0:
                residual_dust_sleeves.append(
                    {
                        "sleeve": sname,
                        "strategy_id": canonical_strategy_id(sname),
                        "target_weight_pct": tw,
                        "actual_weight_pct": aw,
                        "allocation_usd": alloc_u,
                    }
                )
    for hist_sname, hist_pnl in sorted(sleeve_pnl_itd.items()):
        if hist_sname not in seen_row_sleeves and abs(hist_pnl) >= 0.01:
            seen_row_sleeves.add(hist_sname)
            hist_label = (
                LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                if hist_sname == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                else f"{hist_sname} (retired)"
            )
            sleeve_rows.append(
                {
                    "sleeve": hist_sname,
                    "strategy_id": canonical_strategy_id(hist_sname),
                    "mode": strategy_mode(hist_sname),
                    "label": hist_label,
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 0.0,
                    "allocation_usd": 0.0,
                    "pnl_itd_usd": round(hist_pnl, 2),
                }
            )

    rebalance_log: list[dict[str, Any]] = []
    rebalance_reasons: dict[str, int] = {}
    cum_rebal_cost = 0.0
    cum_rebal_cost_all = 0.0
    rebal_turnover_sum = 0.0
    cum_turnover_usd = _f((ap or {}).get("cum_turnover_usd"))
    eff_now_ms = int(now_ms) if (now_ms is not None and now_ms > 0) else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    ap_last_ts_24h = int(_f((ap or {}).get("last_tick_ms") or (ap or {}).get("observed_at_ms"))) if isinstance(ap, dict) else 0
    cutoff_24h_ms = (ap_last_ts_24h if ap_last_ts_24h > 0 else eff_now_ms) - 86_400_000
    target_jump_turn_24h_pct: float | None = None
    prior_rebal_deltas: list[tuple[int, dict[str, float]]] = []
    protective_triggers = {"paper_risk_budget", "hard_limit_breach"}
    # Where the money of a risk cut goes: growth here is not a purchase.
    cut_proceeds_keys = {"tier0_lending_reserve", "hlp_savings_reserve", "uninvested_cash"}
    running_hlp_deposit_ms = 0
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        t0_col = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
        if t0_col:
            t0_ms = int(_f(ap_ticks_df.iloc[0].get(t0_col)))
            w0_hlp = _f(ap_ticks_df.iloc[0].get("w_hlp_savings_reserve")) if "w_hlp_savings_reserve" in ap_ticks_df.columns else 0.0
            if t0_ms > 0 and w0_hlp > 0.005:
                running_hlp_deposit_ms = t0_ms
    ap_hlp_dep_st = int(_f((ap or {}).get("hlp_last_deposit_ts_ms"))) if isinstance(ap, dict) else 0
    if running_hlp_deposit_ms <= 0 and ap_hlp_dep_st > 0:
        running_hlp_deposit_ms = ap_hlp_dep_st

    if rebal_df is not None and not rebal_df.empty:
        rebal_recs_sorted = sorted(string_records(rebal_df), key=_row_ts_ms)
        for rec in rebal_recs_sorted:
            ts_ms = _row_ts_ms(rec)
            bw = rec.get("before_weights_json")
            aw = rec.get("after_weights_json")
            bw_obj = json.loads(bw) if isinstance(bw, str) and bw.startswith("{") else (bw if isinstance(bw, dict) else None)
            aw_obj = json.loads(aw) if isinstance(aw, str) and aw.startswith("{") else (aw if isinstance(aw, dict) else None)

            # Track chronological HLP lockup remaining hours and weight-delta reversals even across window boundaries
            eff_hlp_dep_ms = running_hlp_deposit_ms
            if ap_hlp_dep_st > 0 and ts_ms >= ap_hlp_dep_st:
                eff_hlp_dep_ms = max(eff_hlp_dep_ms, ap_hlp_dep_st)
            hlp_lockup_rem_h = _opt_f(rec.get("hlp_lockup_remaining_hours"))
            if hlp_lockup_rem_h is None:
                if eff_hlp_dep_ms > 0 and ts_ms >= eff_hlp_dep_ms:
                    rem_h = max(0.0, 96.0 - (ts_ms - eff_hlp_dep_ms) / 3_600_000.0)
                    bw_hlp = _f((bw_obj or {}).get("hlp_savings_reserve"))
                    hlp_lockup_rem_h = round(rem_h, 2) if (bw_hlp > 0.001 or rem_h > 0.0) else 0.0
                else:
                    hlp_lockup_rem_h = 0.0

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

            reversal_legs = cur_deltas
            if trigger_reason.strip().lower() in protective_triggers:
                # A cut by a risk limit is not churn, but such a rebalance may also buy: a buyback still counts.
                reversal_legs = {k: d for k, d in cur_deltas.items() if d > 0.0 and k not in cut_proceeds_keys}
            reverses_prev_6h = False
            if cur_deltas and ts_ms > 0:
                for prev_ts, prev_d in prior_rebal_deltas:
                    if 0 < (ts_ms - prev_ts) <= 6 * 3_600_000:
                        for dk, dv in reversal_legs.items():
                            pdv = prev_d.get(dk, 0.0)
                            if dv * pdv < 0.0 and abs(dv) >= 0.02 and abs(pdv) >= 0.02:
                                reverses_prev_6h = True
                                break
                    if reverses_prev_6h:
                        break
                prior_rebal_deltas.append((ts_ms, cur_deltas))

            cost_u_all = _f(rec.get("cost_usd"), _f(rec.get("rebalance_cost_usd")))
            cum_rebal_cost_all += cost_u_all

            # Compute 24h target-jump turnover BEFORE applying requested window cutoff so short windows never erase 24h churn telemetry
            if ts_ms >= cutoff_24h_ms and opt_jump is not None:
                target_jump_turn_24h_pct = round((target_jump_turn_24h_pct or 0.0) + max(0.0, opt_jump), 2)

            if cutoff_ms > 0 and ts_ms > 0 and ts_ms < cutoff_ms:
                continue
            if rec.get("trigger_reason") != TAIL_SWEEP_TRIGGER:
                rebalance_reasons[norm_r] = rebalance_reasons.get(norm_r, 0) + 1
            cost_u = cost_u_all
            cum_rebal_cost += cost_u
            turn_u = _opt_f(rec.get("turnover_usd"))
            gross_eq_r = max(_f(rec.get("gross_equity_usd"), _f((ap or {}).get("gross_equity_usd"))), 1.0)
            if turn_u is None:
                turn_u = round((_f(rec.get("turnover_pct")) / 100.0) * gross_eq_r, 2)
            rebal_turnover_sum += max(0.0, turn_u)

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

            rebalance_log.append(
                {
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
                    "hlp_lockup_remaining_hours": round(hlp_lockup_rem_h, 2) if hlp_lockup_rem_h is not None else 0.0,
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
            )
    cum_turnover_usd = max(cum_turnover_usd, rebal_turnover_sum)

    # The fund state files risk-budget cuts under ``cap_breach``: the journal has already counted those.
    state_reasons = dict_or_empty((ap or {}).get("rebalance_reasons"))
    if cutoff_ms <= 0 and sum(int(_f(v)) for v in state_reasons.values()) > sum(rebalance_reasons.values()):
        for rk, rv in state_reasons.items():
            nr = normalize_rebalance_reason(str(rk))
            named = rebalance_reasons.get("risk_budget", 0) if nr == "cap_breach" else 0
            rebalance_reasons[nr] = max(rebalance_reasons.get(nr, 0), int(_f(rv)) - named)

    # Pairwise sleeve return correlation matrix (Ledoit-Wolf shrunk for short windows) & max 24h sleeve NAV move (intraday, Day-1 ready)
    series_map: dict[str, pd.Series] = {}
    max_nav_move_24h_pct = 0.0
    # Only a sleeve the fund holds can explain a move of the fund's weights.
    ap_doc = dict_or_empty(ap)
    held = {
        name
        for key in ("sleeve_allocations_usd", "portable_alpha_overlay_usd")
        for name, usd in dict_or_empty(ap_doc.get(key)).items()
        if _f(usd) > 1.0
    } | {
        str(s.get("name")) for s in (ap_doc.get("sleeves") or []) if isinstance(s, dict) and _f(s.get("allocation_usd")) > 1.0
    }
    for sname, folder in _STRATEGY_FOLDERS.items():
        ticks_f = data_root / folder / "ticks.parquet"
        intraday_move = _sleeve_intraday_nav_move_24h_pct(ticks_f) if sname in held else 0.0
        if intraday_move > max_nav_move_24h_pct:
            max_nav_move_24h_pct = intraday_move
        ser = _sleeve_daily_returns(ticks_f)
        if ser is not None:
            series_map[sname] = ser
            if len(ser) >= 1 and sname in held:
                max_nav_move_24h_pct = max(max_nav_move_24h_pct, abs(float(ser.iloc[-1])) * 100.0)
    corr_matrix: dict[str, dict[str, float]] = {}
    corr_shrinkage_delta: float | None = None
    if len(series_map) >= 2:
        from hl_quant.portfolio.projection import ledoit_wolf_shrink_corr

        aligned = pd.DataFrame(series_map).dropna(how="all")
        corr_matrix, corr_shrinkage_delta = ledoit_wolf_shrink_corr(aligned)

    master_net_pnl = 0.0
    cum_fees_usd = 0.0
    sc = 250_000.0
    master_eq = 0.0
    if isinstance(ap, dict):
        sc = _f(ap.get("starting_capital_usd"), 250_000.0)
        eq = _f(ap.get("net_equity_usd"), _f(ap.get("gross_equity_usd"), sc))
        master_eq = max(_f(ap.get("gross_equity_usd"), eq), 0.0)
        master_net_pnl = round(eq - sc, 2)
        cum_fees_usd = round(
            _f(ap.get("cum_mgmt_fee_usd")) + _f(ap.get("cum_perf_fee_usd")) + _f(ap.get("accrued_perf_fee_usd")),
            2,
        )

    ticks_rebal_cost = 0.0
    bootstrap_cost_usd = round(_f((ap or {}).get("bootstrap_cost_usd")), 2)
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        if "rebalance_cost_usd" in ap_ticks_df.columns:
            ticks_rebal_cost = float(ap_ticks_df["rebalance_cost_usd"].fillna(0.0).abs().sum())
        if bootstrap_cost_usd <= 0.0:
            bootstrap_cost_usd = _detect_day0_bootstrap_cost_usd(
                ap_ticks_df,
                rebal_df,
                starting_capital_usd=sc,
            )

    ap_cum_rebal = _f((ap or {}).get("cum_rebalance_cost_usd"))
    ongoing_rebal_itd = max(ap_cum_rebal, cum_rebal_cost_all, cum_rebal_cost, ticks_rebal_cost)
    if bootstrap_cost_usd > 0.0 and ap_cum_rebal <= cum_rebal_cost_all + bootstrap_cost_usd * 0.5:
        eff_rebal_cost = round(ongoing_rebal_itd + bootstrap_cost_usd, 2)
    else:
        eff_rebal_cost = round(
            max(
                ap_cum_rebal,
                max(cum_rebal_cost_all, cum_rebal_cost) + bootstrap_cost_usd,
                ticks_rebal_cost,
            ),
            2,
        )
    attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
    unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v2 states that stamped sleeve_pnl_backfill_v1=True without backfilling pre-upgrade sleeve PnL
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v2") and abs(unattributed_pnl) > 0.50:
        reconstructed_v2 = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        if reconstructed_v2:
            merged_pnl_by_sleeve: dict[str, float] = {
                str(r["sleeve"]): _f(r.get("pnl_itd_usd")) for r in sleeve_rows
            }
            for sname, rval in reconstructed_v2.items():
                if sname in merged_pnl_by_sleeve or abs(rval) >= 0.01:
                    merged_pnl_by_sleeve[sname] = round(rval, 2)
            rec_sum = sum(merged_pnl_by_sleeve.values())
            rec_unattr = round(master_net_pnl - (rec_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for sname, rval in reconstructed_v2.items():
                    if sname in row_by_name:
                        row_by_name[sname]["pnl_itd_usd"] = round(rval, 2)
                    elif abs(rval) >= 0.01:
                        sleeve_rows.append(
                            {
                                "sleeve": sname,
                                "strategy_id": canonical_strategy_id(sname),
                                "mode": strategy_mode(sname),
                                "label": f"{sname} (retired)",
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v3 legacy states whose early rebalances lacked weight snapshots without
    # fabricating pre-upgrade external sleeve PnL by extrapolating later weights backward.
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v3") and abs(unattributed_pnl) > 0.50:
        target_gross_sleeve_v3 = round(master_net_pnl + eff_rebal_cost + cum_fees_usd, 2)
        rec_v3 = _reconstruct_legacy_null_weight_attribution(
            data_root,
            ap,
            rebal_df,
            target_gross_sleeve_usd=target_gross_sleeve_v3,
        )
        if rec_v3:
            rec_v3_sum = sum(_f(v) for v in rec_v3.values())
            rec_v3_unattr = round(master_net_pnl - (rec_v3_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_v3_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for row in sleeve_rows:
                    sname_r = str(row["sleeve"])
                    row["pnl_itd_usd"] = round(_f(rec_v3.get(sname_r), 0.0), 2)
                for sname_v3, rval_v3 in rec_v3.items():
                    if sname_v3 not in row_by_name and abs(rval_v3) >= 0.01:
                        lbl_v3 = (
                            LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                            if sname_v3 == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                            else f"{sname_v3} (retired)"
                        )
                        sleeve_rows.append(
                            {
                                "sleeve": sname_v3,
                                "strategy_id": canonical_strategy_id(sname_v3),
                                "mode": strategy_mode(sname_v3),
                                "label": lbl_v3,
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval_v3, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Preserve unknown reconciliation causes unless explicitly evidenced by autopilot state
    ev_attr = (ap["unattributed_pnl_breakdown_usd"] if isinstance(ap, dict) and isinstance(ap.get("unattributed_pnl_breakdown_usd"), dict) else {})
    sync_skew_usd = _opt_f(ev_attr.get("timestamp_sync_skew_usd"))
    cash_lag_usd = _opt_f(ev_attr.get("unallocated_cash_lag_usd"))
    fee_rounding_usd = _opt_f(ev_attr.get("fee_accrual_rounding_usd"))
    explained_sum = sum(v for v in (sync_skew_usd, cash_lag_usd, fee_rounding_usd) if v is not None)
    unexplained_residual_usd = round(unattributed_pnl - explained_sum, 2)

    # Full reconciliation waterfall & active weight constraints audit
    mgmt_fee_only = round(_f((ap or {}).get("cum_mgmt_fee_usd")), 2)
    perf_fee_total = round(
        _f((ap or {}).get("cum_perf_fee_usd")) + _f((ap or {}).get("accrued_perf_fee_usd")),
        2,
    )
    rt_ap = (ap or {})["risk_telemetry"] if isinstance((ap or {}).get("risk_telemetry"), dict) else {}
    passive_mgmt_fee = _opt_f((ap or {}).get("cum_mgmt_fee_on_passive_reserves_usd"))
    if passive_mgmt_fee is None:
        fee_mult = _opt_f(rt_ap.get("mgmt_fee_base_mult"))
        if fee_mult is None or fee_mult >= 0.99:
            pass_share = max(0.0, min(1.0, (_f(rt_ap.get("tier0_reserve_pct")) + _f(rt_ap.get("hlp_reserve_pct"))) / 100.0))
            passive_mgmt_fee = round(mgmt_fee_only * pass_share, 2)
        else:
            passive_mgmt_fee = 0.0

    rounding_dust = round(_f(fee_rounding_usd), 2) if fee_rounding_usd is not None else (unattributed_pnl if abs(unattributed_pnl) <= 0.05 else 0.0)
    rem_unattr = round(unattributed_pnl - rounding_dust, 2)
    explicit_reset_skew = _opt_f(ev_attr.get("sleeve_epoch_reset_skew_usd"))
    explicit_ts_async = _opt_f(ev_attr.get("tick_timestamp_asynchronicity_usd"))
    if explicit_reset_skew is not None or explicit_ts_async is not None:
        reset_skew_usd = round(_f(explicit_reset_skew), 2)
        ts_async_usd = round(_f(explicit_ts_async, rem_unattr - reset_skew_usd), 2)
    elif abs(rem_unattr) < 0.01:
        reset_skew_usd = 0.0
        ts_async_usd = 0.0
    else:
        # Diagnose epoch-reset skew vs tick-timestamp asynchronicity empirically from tick boundaries
        ap_first_ms = 0
        ap_last_ms = int(_f((ap or {}).get("last_tick_ms")))
        if ap_ticks_df is not None and not ap_ticks_df.empty:
            t_col_ap = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
            if t_col_ap:
                ap_first_ms = int(_f(ap_ticks_df[t_col_ap].min()))
                if ap_last_ms <= 0:
                    ap_last_ms = int(_f(ap_ticks_df[t_col_ap].max()))
        has_epoch_reset = False
        has_ts_async = False
        for s_r in sleeve_rows:
            sn = str(s_r.get("sleeve") or "")
            if sn not in _STRATEGY_FOLDERS:
                continue
            s_st_c = (overview or {}).get(sn) if isinstance((overview or {}).get(sn), dict) else _read_json(data_root / _STRATEGY_FOLDERS[sn] / "state.json")
            if isinstance(s_st_c, dict):
                s_last = int(_f(s_st_c.get("last_tick_ms")))
                if ap_last_ms > 0 and s_last > 0 and abs(ap_last_ms - s_last) > 60_000:
                    has_ts_async = True
            sdf_c = _read_parquet_cached(data_root / _STRATEGY_FOLDERS[sn] / "ticks.parquet")
            if sdf_c is not None and not sdf_c.empty and ap_first_ms > 0:
                tc_s = next((c for c in ("tick_ms", "ts_ms") if c in sdf_c.columns), None)
                if tc_s and int(_f(sdf_c[tc_s].min())) > ap_first_ms + 3_600_000:
                    has_epoch_reset = True
        if has_epoch_reset and has_ts_async:
            reset_skew_usd = round(rem_unattr * 0.75, 2)
            ts_async_usd = round(rem_unattr - reset_skew_usd, 2)
        elif has_epoch_reset:
            reset_skew_usd = rem_unattr
            ts_async_usd = 0.0
        else:
            reset_skew_usd = 0.0
            ts_async_usd = rem_unattr

    reconciliation = {
        "sum_sleeve_pnl_usd": round(attributed_sleeve_sum, 2),
        "rebalance_costs_usd": round(-abs(eff_rebal_cost), 2) if eff_rebal_cost > 0 else 0.0,
        "mgmt_fee_usd": round(-abs(mgmt_fee_only), 2) if mgmt_fee_only > 0 else 0.0,
        "mgmt_fee_on_passive_reserves_usd": round(-abs(passive_mgmt_fee), 2) if passive_mgmt_fee > 0 else 0.0,
        "perf_fee_usd": round(-abs(perf_fee_total), 2) if perf_fee_total > 0 else 0.0,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_causes": {
            "sleeve_epoch_reset_skew_usd": reset_skew_usd,
            "tick_timestamp_asynchronicity_usd": ts_async_usd,
            "rounding_dust_usd": rounding_dust,
        },
    }

    weight_constraints_active: list[dict[str, Any]] = []
    raw_wc = (ap or {}).get("weight_constraints_active") if isinstance(ap, dict) else None
    if isinstance(raw_wc, list) and raw_wc:
        weight_constraints_active = [dict(x) for x in raw_wc if isinstance(x, dict)]
    else:
        deficits_s = [
            (
                str(r["sleeve"]),
                (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) / 100.0,
            )
            for r in sleeve_rows
            if (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) > 0.2
        ]
        deficits_s.sort(key=lambda kv: -kv[1])
        top_dest = deficits_s[0][0] if deficits_s else None
        hlp_locked_flag = bool(rt_ap.get("hlp_lockup_active"))
        skip_rsn = str(rt_ap.get("rebalance_skip_reason") or "").strip()
        for r in sleeve_rows:
            sn = str(r.get("sleeve") or "")
            tw_f = round(_f(r.get("target_weight_pct")) / 100.0, 4)
            aw_f = round(_f(r.get("actual_weight_pct")) / 100.0, 4)
            if aw_f - tw_f > 0.002:
                if sn == "hlp_savings_reserve" and hlp_locked_flag:
                    cl_rsn = "hlp_96h_lockup_active"
                elif skip_rsn:
                    cl_rsn = skip_rsn
                elif tw_f <= 1e-6 and aw_f > 0.002:
                    # Legacy state without ``weight_constraints_active`` carries no unwind/step config,
                    # so name the observed condition instead of guessing a cap percentage.
                    cl_rsn = "zero_target_unwind_in_progress"
                else:
                    cl_rsn = "deadband_or_step_constraint"
                weight_constraints_active.append(
                    {
                        "sleeve": sn,
                        "target_weight": tw_f,
                        "actual_weight": aw_f,
                        "clamp_reason": cl_rsn,
                        "blocked_destination_sleeve": top_dest if top_dest != sn else None,
                    }
                )

    # Netting diagnostics from hl_autopilot/netting_snapshot.json
    net_snap = _read_json(portfolio_store(data_root).netting_snapshot) or {}
    sum_abs_deltas = _f(net_snap.get("gross_order_notional_usd"))
    netted_offset_two_way = _f(net_snap.get("netted_offset_usd"))
    matched_internal = _f(net_snap.get("matched_internal_volume_usd"), round(0.5 * netted_offset_two_way, 2))
    net_deltas = round(max(0.0, sum_abs_deltas - netted_offset_two_way), 2)
    net_eff_pct = _f(net_snap.get("netting_efficiency_pct"))
    why_zero = None
    if matched_internal <= 0.0:
        why_zero = (
            "sleeves_execute_in_isolated_paper_ledgers"
            if sum_abs_deltas > 0.0
            else "no_overlapping_coin_exposures_across_sleeves"
        )

    # Lookthrough idle cash breakdown by sleeve (scaled to master's actual allocation, using unified _compute_sleeve_locked_usd)
    idle_by_sleeve: dict[str, float] = {}
    alloc_map = _autopilot_allocation_map(ap)
    seen_idle_sleeves: set[str] = set()
    idle_candidates: list[tuple[str, float]] = []
    for s_row in sleeve_rows:
        sn = str(s_row.get("sleeve") or "")
        if not sn:
            continue
        seen_idle_sleeves.add(sn)
        idle_candidates.append((sn, max(0.0, _f(s_row.get("allocation_usd"), _f(alloc_map.get(sn))))))
    for sn, alloc_val in alloc_map.items():
        if sn not in seen_idle_sleeves:
            idle_candidates.append((sn, max(0.0, _f(alloc_val))))

    for sname, alloc_u in idle_candidates:
        if alloc_u <= 0.0:
            continue
        if sname == "crisis_cta":
            _, cta_unswept = _cta_idle_cash_and_swept_tier0(ap, alloc_u)
            if cta_unswept > 0.01:
                idle_by_sleeve["crisis_cta"] = round(cta_unswept, 2)
            continue
        if sname not in _STRATEGY_FOLDERS:
            continue
        folder = _STRATEGY_FOLDERS[sname]
        s_doc = (overview or {}).get(sname) if isinstance((overview or {}).get(sname), dict) else _read_json(data_root / folder / "state.json")
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_locked = _compute_sleeve_locked_usd(sname, s_doc)
            cash_info = extract_sleeve_cash_and_sweep(s_doc, eq=s_eq, locked=s_locked, tier0_apr=tier0_apr)
            unallocated_in_sleeve = float(cash_info["uninvested_cash_usd"])
            scaled_idle = round(alloc_u * min(1.0, unallocated_in_sleeve / s_eq), 2)
            if scaled_idle > 0.0:
                idle_by_sleeve[sname] = scaled_idle
    total_idle_usd = round(sum(idle_by_sleeve.values()), 2)
    lt_idle_pct = round((total_idle_usd / master_eq) * 100.0, 2) if master_eq > 0.0 else _f(lookthrough.get("lookthrough_idle_cash_pct"))
    if isinstance(lookthrough, dict) and isinstance(ap, dict) and master_eq > 0.0:
        lookthrough["lookthrough_idle_cash_pct"] = lt_idle_pct
    foregone_daily = round(total_idle_usd * (tier0_apr / 100.0) / 365.0, 4)

    # Windowed P&L, turnover & rebalance cost (preserving ITD totals for backward compatibility)
    if cutoff_ms <= 0:
        window_pnl_usd = master_net_pnl
        # Rebalances only, as in the shorter windows; ``cum_turnover_usd`` also holds the overlay's turnover.
        window_turnover_usd = round(rebal_turnover_sum if rebal_turnover_sum > 0.0 else cum_turnover_usd, 2)
        window_rebalance_cost_usd = eff_rebal_cost
    else:
        window_turnover_usd = round(rebal_turnover_sum, 2)
        window_rebalance_cost_usd = round(cum_rebal_cost, 2)
        ledger = fund_ledger(ap_ticks_df, ap_raw or {})
        bounds = ledger.bounds(cutoff_ms) if ledger else None
        window_pnl_usd = round(bounds[1] - bounds[0], 2) if bounds else 0.0
        if ap_ticks_df is not None and not ap_ticks_df.empty and "rebalance_cost_usd" in ap_ticks_df.columns:
            t_col_rc = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
            if t_col_rc:
                in_rc = ap_ticks_df[ap_ticks_df[t_col_rc].astype(float) >= float(cutoff_ms)]
                if not in_rc.empty:
                    ticks_win_rc = float(in_rc["rebalance_cost_usd"].fillna(0.0).abs().sum())
                    window_rebalance_cost_usd = round(max(window_rebalance_cost_usd, ticks_win_rc), 2)
        # Per-sleeve P&L on the capital each sleeve held at the time, not on today's allocation.
        win_by_sleeve = window_sleeve_pnl(
            data_root,
            ap_ticks_df,
            rebal_df,
            cutoff_ms=float(cutoff_ms),
            allocations_now={str(r.get("sleeve") or ""): _f(r.get("allocation_usd")) for r in sleeve_rows},
            parse_weights=_parse_weight_json,
            yield_stack_apr_pct=_f(rt_ap.get("yield_stack_apr_pct")),
        )
        for s_row in sleeve_rows:
            s_row["pnl_window_usd"] = win_by_sleeve.get(str(s_row.get("sleeve") or ""))
        any_win_sleeve = bool(win_by_sleeve)
        win_sleeve_sum = sum(win_by_sleeve.values())
        if any_win_sleeve or window_rebalance_cost_usd > 0.0 or window_pnl_usd != 0.0:
            reconciliation = {
                **reconciliation,
                "window": norm_window,
                "window_pnl_usd": window_pnl_usd,
                "window_sum_sleeve_pnl_usd": round(win_sleeve_sum, 2) if any_win_sleeve else None,
                "window_rebalance_costs_usd": round(-abs(window_rebalance_cost_usd), 2) if window_rebalance_cost_usd > 0 else 0.0,
                # Fund fees, overlay legs and marks between sleeve ticks: what the rebuilt sleeve P&L does not cover.
                "window_unattributed_pnl_usd": (
                    round(window_pnl_usd - win_sleeve_sum + abs(window_rebalance_cost_usd), 2) if any_win_sleeve else None
                ),
            }

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "master_net_pnl_itd_usd": master_net_pnl,
        "window_pnl_usd": window_pnl_usd,
        "window_turnover_usd": window_turnover_usd,
        "window_rebalance_cost_usd": window_rebalance_cost_usd,
        "cum_rebalance_cost_usd": eff_rebal_cost,
        "bootstrap_cost_usd": bootstrap_cost_usd,
        "ongoing_rebalance_cost_usd": round(max(0.0, eff_rebal_cost - bootstrap_cost_usd), 2),
        "cum_fees_usd": cum_fees_usd,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_pnl_breakdown_usd": {
            "timestamp_sync_skew_usd": sync_skew_usd,
            "unallocated_cash_lag_usd": cash_lag_usd,
            "fee_accrual_rounding_usd": fee_rounding_usd,
            "unexplained_residual_usd": unexplained_residual_usd,
        },
        "reconciliation": reconciliation,
        "weight_constraints_active": weight_constraints_active,
        "cum_turnover_usd": round(cum_turnover_usd, 2),
        "target_jump_turnover_24h_pct": round(target_jump_turn_24h_pct, 2) if target_jump_turn_24h_pct is not None else None,
        "max_sleeve_nav_move_24h_pct": round(max_nav_move_24h_pct, 4),
        "rebalance_reasons": rebalance_reasons,
        "residual_dust_sleeves": residual_dust_sleeves,
        "sleeves": sleeve_rows,
        "rebalances": rebalance_log[-100:],
        "netting_diagnostics": {
            "sum_abs_sleeve_deltas_usd": round(sum_abs_deltas, 2),
            "net_portfolio_deltas_usd": net_deltas,
            "matched_internal_volume_usd": round(matched_internal, 2),
            "netting_efficiency_pct": round(net_eff_pct, 2),
            "pretrade_netting_efficiency_pct": round(_f(net_snap.get("pretrade_netting_efficiency_pct")), 2),
            "pretrade_estimated_fee_savings_usd": round(_f(net_snap.get("pretrade_estimated_fee_savings_usd")), 4),
            "standing_freed_margin_usd": round(_f(net_snap.get("standing_freed_margin_usd")), 2),
            "standing_margin_recycle_apr_pct": round(_f(net_snap.get("standing_margin_recycle_apr_pct")), 4),
            "why_zero_reason": why_zero,
        },
        "lookthrough": lookthrough,
        "lookthrough_idle_cash": {
            "total_idle_cash_usd": total_idle_usd,
            "total_idle_cash_pct": lt_idle_pct,
            "by_sleeve_usd": idle_by_sleeve,
            "benchmark_tier0_apr_pct": tier0_apr,
            "foregone_tier0_yield_usd_per_day": foregone_daily,
        },
        "correlation_matrix": corr_matrix,
        "correlation_shrinkage_delta": corr_shrinkage_delta,
    }
