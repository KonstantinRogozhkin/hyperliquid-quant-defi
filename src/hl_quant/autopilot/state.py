"""Autopilot state load/init and legacy perf-fee healing.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.tick_history import _numeric_column
from hl_quant.log_safety import safe_exc_summary
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.storage.fund_ledger import FUND_FORMAT, read_fund_state
from hl_quant.autopilot.config import AutopilotConfig, logger


def _fee_period_key(ts_ms: int, mode: str) -> str:
    d = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if mode == "month":
        return f"{d.year}-{d.month:02d}"
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def _load_or_init_autopilot_state(
    state_path: Path, cfg: AutopilotConfig, *, offline: bool = False,
) -> dict[str, Any]:
    st = read_fund_state(state_path)
    # Optional analytics may fall back to defaults. A funded account must never
    # be rebased to its starting capital when the ledger cannot be recovered.
    ticks = state_path.parent / "ticks.parquet"
    rebalances = state_path.parent / "rebalances.parquet"
    history = rebalances.exists() or ticks.exists()
    if offline and st is None and ticks.exists() and not rebalances.exists():
        # Offline simulations can seed volatility from a return series without a fund ledger.
        import pyarrow.parquet as pq

        history = not set(pq.read_schema(ticks).names) <= {"tick_ms", "equity_usd", "nav_guard_triggered"}
    active = st and (as_int(st.get("last_tick_ms")) > 0 or st.get("sleeve_allocations_usd"))
    if history or active or (st and not offline):
        if st is None or as_int(st.get("last_tick_ms")) <= 0:
            raise ValueError("Missing Autopilot checkpoint for existing ledger")
        allocations = st.get("sleeve_allocations_usd")
        if offline and "sleeve_allocations_usd" not in st and isinstance(st.get("sleeves"), list):
            # Historical backfills can predate the allocation map.
            allocations = {item["name"]: item["allocation_usd"] for item in st["sleeves"]}
            st["sleeve_allocations_usd"] = allocations
        if not isinstance(allocations, dict) or not allocations or any(
            as_float(value, -1.0) < 0 for value in allocations.values()
        ):
            raise ValueError("Invalid Autopilot allocations")
        if any(as_float(st.get(field)) <= 0 for field in ("gross_equity_usd", "net_equity_usd")):
            raise ValueError("Invalid Autopilot equity")
    if st is not None:
        st["starting_capital_usd"] = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if st["starting_capital_usd"] <= 0.0:
            st["starting_capital_usd"] = cfg.starting_capital_usd
        st["gross_equity_usd"] = as_float(st.get("gross_equity_usd"), st["starting_capital_usd"])
        st["net_equity_usd"] = as_float(st.get("net_equity_usd"), st["gross_equity_usd"])
        st["gross_share_price"] = as_float(st.get("gross_share_price"), 1.0)
        st["net_share_price"] = as_float(st.get("net_share_price"), 1.0)
        st["hwm_net_share_price"] = as_float(st.get("hwm_net_share_price"), 1.0)
        st["gross_return_pct"] = as_float(st.get("gross_return_pct"), 0.0)
        st["net_return_pct"] = as_float(st.get("net_return_pct"), 0.0)
        st["accrued_perf_fee_usd"] = as_float(st.get("accrued_perf_fee_usd"), 0.0)
        st["pre_perf_net_equity_usd"] = as_float(
            st.get("pre_perf_net_equity_usd"),
            st["net_equity_usd"] + st["accrued_perf_fee_usd"],
        )
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        lrm = max(as_int(st.get("last_rebalance_ms"), 0), as_int(st.get("last_rebalance_ts_ms"), 0))
        st["last_rebalance_ms"] = lrm
        st["last_rebalance_ts_ms"] = lrm
        st["hlp_last_deposit_ts_ms"] = as_int(st.get("hlp_last_deposit_ts_ms"), 0)
        raw_tranches = st.get("hlp_tranches")
        st["hlp_tranches"] = (
            [
                {"ts_ms": as_int(t.get("ts_ms"), 0), "amount_usd": round(as_float(t.get("amount_usd")), 4)}
                for t in raw_tranches
                if isinstance(t, dict) and as_int(t.get("ts_ms"), 0) > 0 and as_float(t.get("amount_usd")) > 1e-6
            ]
            if isinstance(raw_tranches, list)
            else []
        )
        st["cta_marks_ts_ms"] = as_int(st.get("cta_marks_ts_ms"), 0)
        st["cum_mgmt_fee_usd"] = as_float(st.get("cum_mgmt_fee_usd"), 0.0)
        st["cum_perf_fee_usd"] = as_float(st.get("cum_perf_fee_usd"), 0.0)
        st["cum_rebalance_cost_usd"] = as_float(st.get("cum_rebalance_cost_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), 0.0)
        st["cum_hlp_savings_yield_usd"] = as_float(st.get("cum_hlp_savings_yield_usd"), 0.0)
        st["cum_fee_accrual_rounding_usd"] = as_float(st.get("cum_fee_accrual_rounding_usd"), 0.0)
        st["tier0_lending_first_ts_ms"] = as_int(st.get("tier0_lending_first_ts_ms"), 0)
        st["rebalances_count"] = as_int(st.get("rebalances_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["nav_guard_deferred_hours"] = max(0.0, as_float(st.get("nav_guard_deferred_hours"), 0.0))
        st["cum_turnover_usd"] = as_float(st.get("cum_turnover_usd"), 0.0)
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        raw_alloc = st.get("sleeve_allocations_usd")
        st["sleeve_allocations_usd"] = (
            {str(k): max(0.0, as_float(v, 0.0)) for k, v in raw_alloc.items()} if isinstance(raw_alloc, dict) else {}
        )
        raw_last_eq = st.get("last_sleeve_equities")
        st["last_sleeve_equities"] = (
            {str(k): as_float(v, 0.0) for k, v in raw_last_eq.items()} if isinstance(raw_last_eq, dict) else {}
        )
        def _clean_finite_float_map(raw_m: object, *, positive_only: bool = False) -> dict[str, float]:
            if not isinstance(raw_m, dict):
                return {}
            out_m: dict[str, float] = {}
            for k, v in raw_m.items():
                fv = as_float(v, float("nan"))
                if math.isfinite(fv) and (not positive_only or fv > 0.0):
                    out_m[str(k)] = fv
            return out_m

        raw_cta = st.get("cta_state")
        if isinstance(raw_cta, dict):
            raw_cta["weights"] = _clean_finite_float_map(raw_cta.get("weights"))
            raw_cta["last_closes"] = _clean_finite_float_map(raw_cta.get("last_closes"), positive_only=True)
            if "short_troughs" in raw_cta:
                raw_cta["short_troughs"] = _clean_finite_float_map(raw_cta.get("short_troughs"), positive_only=True)
            if "long_peaks" in raw_cta:
                raw_cta["long_peaks"] = _clean_finite_float_map(raw_cta.get("long_peaks"), positive_only=True)
            if "positions_qty" in raw_cta:
                raw_cta["positions_qty"] = _clean_finite_float_map(raw_cta.get("positions_qty"))
            if "leg_opened_ms" in raw_cta:
                raw_lo = raw_cta.get("leg_opened_ms")
                raw_cta["leg_opened_ms"] = (
                    {str(k): as_int(v, 0) for k, v in raw_lo.items() if as_int(v, 0) > 0}
                    if isinstance(raw_lo, dict)
                    else {}
                )
            if "assets" in raw_cta:
                raw_assets = raw_cta.get("assets")
                if isinstance(raw_assets, dict):
                    clean_assets: dict[str, dict[str, Any]] = {}
                    for ak, av in raw_assets.items():
                        if not isinstance(av, dict):
                            continue
                        ad = dict(av)
                        for nf_k in ("last_close", "mark_px", "tsmom_signal", "tsmom_zscore", "ann_vol_pct", "weight", "target_weight"):
                            if nf_k in ad:
                                ad[nf_k] = as_float(ad.get(nf_k), 0.0)
                        for kk, vv in list(ad.items()):
                            if isinstance(vv, float) and not math.isfinite(vv):
                                ad[kk] = 0.0
                        clean_assets[str(ak)] = ad
                    raw_cta["assets"] = clean_assets
                else:
                    raw_cta["assets"] = {}
            raw_cta["cum_pnl_usd"] = as_float(raw_cta.get("cum_pnl_usd"), 0.0)
            raw_cta["cum_cost_usd"] = as_float(raw_cta.get("cum_cost_usd"), 0.0)
            if "gross_leverage" in raw_cta:
                raw_cta["gross_leverage"] = max(0.0, as_float(raw_cta.get("gross_leverage"), 0.0))
            if "net_exposure" in raw_cta:
                raw_cta["net_exposure"] = as_float(raw_cta.get("net_exposure"), 0.0)
        else:
            st["cta_state"] = {"weights": {}, "last_closes": {}, "cum_pnl_usd": 0.0, "cum_cost_usd": 0.0}
        if "target_weights" in st:
            st["target_weights"] = _clean_finite_float_map(st.get("target_weights"))
        if "actual_weights" in st:
            st["actual_weights"] = _clean_finite_float_map(st.get("actual_weights"))
        raw_scp = st.get("sleeve_cum_pnl_usd")
        st["sleeve_cum_pnl_usd"] = (
            {str(k): as_float(v, 0.0) for k, v in raw_scp.items()} if isinstance(raw_scp, dict) else {}
        )
        raw_rr = st.get("rebalance_reasons")
        st["rebalance_reasons"] = (
            {str(k): as_int(v, 0) for k, v in raw_rr.items()} if isinstance(raw_rr, dict) else {}
        )
        raw_skips = st.get("rebalance_skip_counts")
        st["rebalance_skip_counts"] = (
            {str(k): as_int(v, 0) for k, v in raw_skips.items()} if isinstance(raw_skips, dict) else {}
        )
        alloc = st.get("sleeve_allocations_usd")
        if (
            isinstance(alloc, dict)
            and "hlp_savings_reserve" in alloc
            and "tier0_lending_reserve" not in alloc
        ):
            old_hlp = max(0.0, as_float(alloc.get("hlp_savings_reserve")))
            tot = sum(max(0.0, as_float(v)) for v in alloc.values())
            if tot <= 0.0:
                tot = max(1.0, as_float(st.get("gross_equity_usd"), cfg.starting_capital_usd))
            hlp_cap_usd = round(tot * cfg.max_hlp_reserve_weight, 2)
            new_hlp = round(min(old_hlp, hlp_cap_usd), 2)
            new_tier0 = round(max(0.0, old_hlp - new_hlp), 2)
            alloc["hlp_savings_reserve"] = new_hlp
            alloc["tier0_lending_reserve"] = new_tier0
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "gross_equity_usd": cfg.starting_capital_usd,
        "net_equity_usd": cfg.starting_capital_usd,
        "gross_share_price": 1.0,
        "net_share_price": 1.0,
        "hwm_net_share_price": 1.0,
        "gross_return_pct": 0.0,
        "net_return_pct": 0.0,
        "cum_mgmt_fee_usd": 0.0,
        "cum_perf_fee_usd": 0.0,
        "cum_rebalance_cost_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "cum_hlp_savings_yield_usd": 0.0,
        "cum_fee_accrual_rounding_usd": 0.0,
        "tier0_lending_first_ts_ms": 0,
        "last_tick_ms": 0,
        "last_rebalance_ms": 0,
        "last_rebalance_ts_ms": 0,
        "hlp_last_deposit_ts_ms": 0,
        "hlp_tranches": [],
        "sleeve_allocations_usd": {},
        "last_sleeve_equities": {},
        "cta_state": {
            "weights": {},
            "last_closes": {},
            "cum_pnl_usd": 0.0,
            "cum_cost_usd": 0.0,
        },
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "sleeve_cum_pnl_usd": {},
        "rebalance_reasons": {},
        "rebalance_skip_counts": {},
        "cum_turnover_usd": 0.0,
    }


def _heal_legacy_single_period_perf_fee(
    state: dict[str, Any],
    *,
    ticks_path: Path,
    state_path: Path,
    cfg: AutopilotConfig,
) -> None:
    """One-time self-heal for persistent ``hl-data`` ledgers that accrued pre-PR37 intra-tick perf fees.

    If Autopilot uses quarterly/monthly crystallization, has not yet run this migration, and zero
    period boundaries have ever been crossed (all recorded ticks lie in one period, e.g. ``2026-Q4``,
    or no ticks exist yet while ``gross_share_price < 1.0`` and ``hwm_net_share_price <= 1.005``),
    any persisted ``cum_perf_fee_usd > 0`` / ratcheted ``hwm_net_share_price > 1.0`` came from legacy
    per-tick crystallization and is refunded into ``pre_perf_net_equity_usd`` / ``net_equity_usd``.
    """
    if state.get("perf_fee_migrated_v2"):
        return
    cryst_mode = str(cfg.perf_fee_crystallization or state.get("perf_fee_crystallization") or "quarter").lower()
    if cryst_mode not in ("quarter", "month"):
        state["perf_fee_migrated_v2"] = True
        return
    legacy_fee = max(0.0, as_float(state.get("cum_perf_fee_usd")))
    cur_hwm = as_float(state.get("hwm_net_share_price"), 1.0)
    if legacy_fee <= 0.0 and cur_hwm <= 1.0:
        state["perf_fee_migrated_v2"] = True
        return

    distinct_periods: set[str] = set()
    last_ms = as_int(state.get("last_tick_ms"), 0)
    if last_ms > 0:
        distinct_periods.add(_fee_period_key(last_ms, cryst_mode))
    ticks_df: pd.DataFrame | None = None
    if ticks_path.is_file():
        try:
            ticks_df = pd.read_parquet(ticks_path)
            ts_col = next((c for c in ("tick_ms", "ts_ms") if c in ticks_df.columns), None)
            if ts_col is not None:
                for raw_t in _numeric_column(ticks_df, ts_col).dropna().tolist():
                    if int(raw_t) > 0:
                        distinct_periods.add(_fee_period_key(int(raw_t), cryst_mode))
        except Exception:
            ticks_df = None

    single_period_verified = (ticks_df is not None and len(distinct_periods) <= 1) or (
        ticks_df is None
        and len(distinct_periods) <= 1
        and as_float(state.get("gross_share_price"), 1.0) < 1.0
        and cur_hwm <= 1.005
    )
    if not single_period_verified:
        state["perf_fee_migrated_v2"] = True
        return

    start_cap_m = max(1.0, as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd))
    cur_accrued = max(0.0, as_float(state.get("accrued_perf_fee_usd")))
    cur_net = as_float(state.get("net_equity_usd"), start_cap_m)
    raw_pre_perf = as_float(state.get("pre_perf_net_equity_usd"), cur_net + cur_accrued)
    healed_pre_perf = round(raw_pre_perf + legacy_fee, 4)
    hurdle_px_heal = (
        max(1.0, as_float(state.get("hwm_hurdle_share_price"), 1.0))
        if cfg.perf_fee_hurdle_tier0
        else 1.0
    )
    healed_accrued = (
        round(max(0.0, (healed_pre_perf / start_cap_m - hurdle_px_heal) * start_cap_m * (cfg.perf_fee_pct / 100.0)), 4)
        if cfg.perf_fee_pct > 0
        else 0.0
    )
    healed_net = round(healed_pre_perf - healed_accrued, 2)
    healed_net_share = round(healed_net / start_cap_m, 6)

    state.update(
        {
            "cum_perf_fee_usd": 0.0,
            "hwm_net_share_price": 1.0,
            "hwm_hurdle_share_price": round(hurdle_px_heal, 6),
            "pre_perf_net_equity_usd": healed_pre_perf,
            "accrued_perf_fee_usd": healed_accrued,
            "net_equity_usd": healed_net,
            "net_share_price": healed_net_share,
            "net_return_pct": round((healed_net_share - 1.0) * 100.0, 4),
            "perf_fee_migrated_v2": True,
        }
    )
    if ticks_df is not None and not ticks_df.empty and legacy_fee > 0.0 and "net_equity_usd" in ticks_df.columns:
        try:
            fixed_df = ticks_df.copy()
            net_series = _numeric_column(fixed_df, "net_equity_usd")
            eq_col_name = "equity_usd" if "equity_usd" in fixed_df.columns else ("gross_equity_usd" if "gross_equity_usd" in fixed_df.columns else None)
            eq_series = _numeric_column(fixed_df, eq_col_name) if eq_col_name else net_series
            perf_rate = max(0.0, float(cfg.perf_fee_pct) / 100.0)
            if "perf_fee_usd" in fixed_df.columns:
                cum_deducted = _numeric_column(fixed_df, "perf_fee_usd").fillna(0.0).clip(lower=0.0).cumsum()
                fixed_df["perf_fee_usd"] = 0.0
            else:
                fee_gap = (eq_series - net_series).clip(lower=0.0).fillna(0.0)
                run_max_eq = eq_series.cummax().fillna(start_cap_m)
                est_peak_fee = ((run_max_eq - start_cap_m + 0.01).clip(lower=0.0) * perf_rate).where(
                    run_max_eq > start_cap_m, 0.0
                )
                raw_ded = np.minimum(legacy_fee, np.minimum(fee_gap, est_peak_fee))
                cum_deducted = np.minimum(fee_gap, pd.Series(raw_ded, index=fixed_df.index, dtype=float).cummax())
            pre_perf_col = net_series + cum_deducted
            accrued_col = ((pre_perf_col - start_cap_m).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
            healed_col = (pre_perf_col - accrued_col).round(2)
            fixed_df["net_equity_usd"] = healed_col
            if "net_share_price" in fixed_df.columns:
                fixed_df["net_share_price"] = (healed_col / start_cap_m).round(6)
            if "net_return_pct" in fixed_df.columns:
                fixed_df["net_return_pct"] = ((healed_col / start_cap_m - 1.0) * 100.0).round(4)
            tmp_tp = ticks_path.with_name(f".{ticks_path.name}.{os.getpid()}.{time.time_ns()}.tmp.parquet")
            fixed_df.to_parquet(tmp_tp, index=False)
            tmp_tp.replace(ticks_path)
        except Exception as exc:
            # Intentional broad catch: best-effort legacy ticks migration (pandas/pyarrow errors) must not abort the tick.
            logger.warning("autopilot_ticks_perf_fee_heal_failed path=%s: %s", ticks_path, safe_exc_summary(exc))
    if state_path.is_file():
        write_json_atomic(state_path, FUND_FORMAT.dump(state))
