"""Per-sleeve desk metrics (``collect_desk_sleeve_metrics``), tick/daily return readers and liquidity ladder.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.tick_history import _accepted_ticks, _numeric_column, _ordered_ticks
from hl_quant.log_safety import safe_exc_summary
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.config import logger
from hl_quant.portfolio.carry_forecast import projected_spread_apr
from hl_quant.portfolio.yield_stack_mix import mark_only_quotes, parse_instrument_quote, pt_marks
from hl_quant.autopilot.sleeve_quality import _read_sleeve_epoch_start_equity_usd, _slice_current_config_epoch
from hl_quant.autopilot.treasury import extract_ticks_parquet_z_returns
from hl_quant.autopilot.market_data import _metamodel_position_gross


# --------------------------------------------------------------------------- Sleeve Readers & Weight Optimizer


# A HIP-3 pair whose smoothed spread exceeds 10x the 20% entry hurdle is a dislocation, not carry
# (EWY 2026-12-14: EWMA 1 724-2 490% while its basis ran 220 -> 590 bps); one such pair pinned the
# whole sleeve quote at the 100% cap.
HIP3_MAX_POSITION_QUOTE_APR_PCT = 200.0


def _weighted_positions_carry_apr_pct(
    positions: dict[str, Any],
    *,
    equity_usd: float,
    swept_usd: float,
    reserve_apr_pct: float,
    notional_keys: tuple[str, ...],
    apr_keys: tuple[str, ...],
    project_cex_spread: bool = False,
    max_position_apr_pct: float | None = None,
) -> float | None:
    """Estimate honest capital-weighted live portfolio APR (%) from open carry positions + swept Tier-0.

    ``max_position_apr_pct`` clips each position's APR to ``[-cap, cap]`` before weighting.
    """
    if not positions or equity_usd <= 0.0:
        return None
    annual_carry_usd = 0.0
    found_apr = False
    for p in positions.values():
        if not isinstance(p, dict):
            continue
        apr_val: float | None = None
        for ak in apr_keys:
            raw_v = p.get(ak)
            if raw_v is not None:
                fv = as_float(raw_v, float("nan"))
                if math.isfinite(fv):
                    apr_val = fv
                    break
        if apr_val is None:
            continue
        ntl_val = 0.0
        for nk in notional_keys:
            nv = abs(as_float(p.get(nk), 0.0))
            if nv > 0.0:
                ntl_val = nv
                break
        if ntl_val <= 0.0:
            continue
        if project_cex_spread:
            apr_val = projected_spread_apr(p, apr_val)
        if max_position_apr_pct is not None:
            apr_val = max(-max_position_apr_pct, min(max_position_apr_pct, apr_val))
        found_apr = True
        annual_carry_usd += ntl_val * (apr_val / 100.0)
    if not found_apr:
        return None
    idle_yield_usd = max(0.0, swept_usd) * (max(0.0, reserve_apr_pct) / 100.0)
    total_apr = ((annual_carry_usd + idle_yield_usd) / max(equity_usd, 1.0)) * 100.0
    return round(max(-25.0, min(100.0, total_apr)), 2)


def _read_sleeve_tick_returns(ticks_path: Path, eq_col: str = "equity_usd") -> list[float]:
    """Raw per-tick sleeve returns (see :func:`_read_sleeve_tick_returns_with_dt` for intervals)."""
    return _read_sleeve_tick_returns_with_dt(ticks_path, eq_col)[0]


def _read_sleeve_tick_returns_with_dt(
    ticks_path: Path,
    eq_col: str = "equity_usd",
    *,
    slice_epoch: bool = True,
) -> tuple[list[float], list[float]]:
    """``(returns, interval_hours)``; see :func:`_read_sleeve_tick_track`."""
    rets, dts, _ends = _read_sleeve_tick_track(ticks_path, eq_col, slice_epoch=slice_epoch)
    return rets, dts


# Shorter intervals say nothing about volatility; ticks this close are read as one.
_MIN_TICK_SPACING_H = 0.15


def _spaced_ticks(ts_ms: np.ndarray) -> list[int]:
    """Positions of ticks at least ``_MIN_TICK_SPACING_H`` apart, from the first tick to the last one.

    Micro-Alpha ticks 4-5 minutes apart and CEX x DEX 7. Stretching such an interval to the minimum made the track
    longer than the time it covers (16% and 7%) and its APR as much lower; skipping the tick in between keeps both.
    """
    gap = _MIN_TICK_SPACING_H * 3_600_000.0
    if len(ts_ms) < 3 or float(np.diff(ts_ms).min()) >= gap:
        return list(range(len(ts_ms)))
    kept, kept_ms = [0], float(ts_ms[0])
    for i, ts in enumerate(ts_ms.tolist()):
        if ts - kept_ms >= gap:
            kept.append(i)
            kept_ms = ts
    last = len(ts_ms) - 1
    if kept[-1] != last:
        if len(kept) > 1:
            kept[-1] = last
        else:
            kept.append(last)
    return kept


def _read_sleeve_tick_track(
    ticks_path: Path,
    eq_col: str = "equity_usd",
    *,
    slice_epoch: bool = True,
) -> tuple[list[float], list[float], list[float]]:
    """``(returns, interval_hours, end_ms)`` per tick; intervals and ends are ``[]`` without timestamps.

    ``end_ms`` is the timestamp of the tick that closes each return interval.

    Raw returns are kept together with their interval so the optimizer can normalize drift by
    elapsed time (sum r / sum dt) and volatility by sqrt(dt) separately — a single transformed
    series makes the annualized mean (and Sharpe) depend on tick cadence or downtime.
    """
    if not ticks_path.is_file():
        return [], [], []
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty or eq_col not in df.columns:
            return [], [], []
        work = _ordered_ticks(df).copy()
        if slice_epoch:
            work = _slice_current_config_epoch(work, ticks_path.parent, min_epoch_ticks=4)
        work = _accepted_ticks(work)
        ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in work.columns), None)
        if ts_col is not None:
            work["_ts"] = _numeric_column(work, ts_col)
            work = work.dropna(subset=["_ts"]).sort_values("_ts", kind="stable")
            work = work.drop_duplicates(subset=["_ts"], keep="last")
        work["_eq"] = _numeric_column(work, eq_col)
        work = work.dropna(subset=["_eq"])
        work = work.loc[work["_eq"] > 0]
        if len(work) < 2:
            return [], [], []
        if ts_col is not None:
            work = work.iloc[_spaced_ticks(work["_ts"].to_numpy(dtype=float))]
        eq = work["_eq"].to_numpy(dtype=float)
        rets = np.diff(eq) / eq[:-1]
        if ts_col is None:
            return [float(r) for r in rets if math.isfinite(r)], [], []
        ts_arr = work["_ts"].to_numpy(dtype=float)
        dt_h = np.clip(np.diff(ts_arr) / 3_600_000.0, 1e-3, 48.0)
        rows = [
            (float(r), float(d), float(t))
            for r, d, t in zip(rets, dt_h, ts_arr[1:], strict=False)
            if math.isfinite(r) and math.isfinite(d)
        ]
        return [r for r, _, _ in rows], [d for _, d, _ in rows], [t for _, _, t in rows]
    except Exception:
        return [], [], []


def _read_sleeve_trailing_dd_pct(ticks_path: Path) -> float:
    """Compute trailing drawdown (%) from peak equity in a sleeve's ``ticks.parquet``."""
    if not ticks_path.is_file():
        return 0.0
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty:
            return 0.0
        eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in df.columns), None)
        if eq_col is None:
            return 0.0
        work = _ordered_ticks(df).copy()
        work_full = work
        work = _slice_current_config_epoch(work_full, ticks_path.parent, min_epoch_ticks=4)

        def _clean_eq_series(frame: pd.DataFrame) -> pd.Series:
            sub = _accepted_ticks(frame)
            s_eq = _numeric_column(sub, eq_col).dropna()
            return s_eq.loc[s_eq > 0]

        eq = _clean_eq_series(work)
        if len(eq) < 4 and len(work) < len(work_full):
            eq = _clean_eq_series(work_full)
        if len(eq) < 2:
            return 0.0
        peak = float(eq.max())
        cur = float(eq.iloc[-1])
        return round(max(0.0, (peak - cur) / peak * 100.0), 3) if peak > 0 else 0.0
    except Exception:
        return 0.0


def _read_sleeve_daily_returns_and_days(
    ticks_path: Path,
    eq_col: str = "equity_usd",
) -> tuple[dict[str, float], int, float]:
    """Extract consecutive 1-day simple returns ``{YYYY-MM-DD: ret}``, ``days_tracked``, and ``elapsed_days``."""
    if not ticks_path.is_file():
        return {}, 0, 0.0
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty:
            return {}, 0, 0.0
        eff_eq_col = eq_col if eq_col in df.columns else next(
            (c for c in ("equity_usd", "net_equity_usd", "gross_equity_usd") if c in df.columns), None
        )
        ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in df.columns), None)
        if eff_eq_col is None or ts_col is None:
            return {}, 0, 0.0
        work = _ordered_ticks(df).copy()
        work = _slice_current_config_epoch(work, ticks_path.parent, min_epoch_ticks=4)
        work = _accepted_ticks(work)
        work["_ts"] = _numeric_column(work, ts_col)
        work["_eq"] = _numeric_column(work, eff_eq_col)
        work = work.dropna(subset=["_ts", "_eq"])
        work = work.loc[work["_eq"] > 0].sort_values("_ts", kind="stable")
        if work.empty:
            return {}, 0, 0.0
        work = work.drop_duplicates(subset=["_ts"], keep="last")
        ts_arr = work["_ts"].to_numpy(dtype=float)
        eq_arr = work["_eq"].to_numpy(dtype=float)
        elapsed_days = max(0.0, (float(ts_arr[-1]) - float(ts_arr[0])) / 86_400_000.0) if len(ts_arr) >= 2 else 0.0

        by_day: dict[str, float] = {}
        for t_ms, eq_v in zip(ts_arr, eq_arr, strict=False):
            d_str = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            by_day[d_str] = float(eq_v)

        days_tracked = len(by_day)
        sorted_days = sorted(by_day.keys())
        daily_returns: dict[str, float] = {}
        for i in range(1, len(sorted_days)):
            d_prev = datetime.strptime(sorted_days[i - 1], "%Y-%m-%d").date()
            d_cur = datetime.strptime(sorted_days[i], "%Y-%m-%d").date()
            if (d_cur - d_prev).days != 1:
                continue
            eq_prev = by_day[sorted_days[i - 1]]
            eq_cur = by_day[sorted_days[i]]
            if eq_prev > 0.0:
                ret = (eq_cur / eq_prev) - 1.0
                if math.isfinite(ret):
                    daily_returns[sorted_days[i]] = float(ret)
        return daily_returns, days_tracked, elapsed_days
    except Exception:
        return {}, 0, 0.0


def _mm_as_dir(data_root: Path) -> Path:
    """The Avellaneda-Stoikov MM sleeve's directory: the paper queue when present, else the testnet bot."""
    queue = data_root / "hl_mm_paper_queue"
    return queue if (queue / "summary.json").is_file() else data_root / "hl_mm_testnet"


def sleeve_ticks_paths(data_root: Path) -> dict[str, Path]:
    """Each tracked sleeve's ``ticks.parquet`` (the source of its ``full_returns`` track)."""
    return {
        "spot_perp_paper": data_root / "hl_spot_perp_paper" / "ticks.parquet",
        "cross_dex_paper": data_root / "hl_cross_dex_paper" / "ticks.parquet",
        "cex_dex_paper": data_root / "hl_cex_dex_paper" / "ticks.parquet",
        "stat_arb_paper": data_root / "hl_stat_arb_paper" / "ticks.parquet",
        "hip3_paper": data_root / "hl_hip3_paper" / "ticks.parquet",
        "boros_paper": data_root / "hl_boros_paper" / "ticks.parquet",
        "micro_alpha_paper": data_root / "hl_micro_alpha_paper" / "ticks.parquet",
        "xsec_alpha_paper": data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
        "xs_funding_shock_paper": data_root / "hl_xs_funding_shock_paper" / "ticks.parquet",
        "xs_session_vol_paper": data_root / "hl_xs_session_vol_paper" / "ticks.parquet",
        "xs_clv_pressure_paper": data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet",
        "xs_funding_vr_paper": data_root / "hl_xs_funding_vr_paper" / "ticks.parquet",
        "promoted_alpha_pool_paper": data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet",
        "metamodel_paper": data_root / "hl_metamodel" / "ticks.parquet",
        "mm_as_sleeve": _mm_as_dir(data_root) / "ticks.parquet",
        "options_vrp_paper": data_root / "hl_options_vrp_paper" / "ticks.parquet",
        "hip3_tradfi_mm_paper": data_root / "hl_hip3_tradfi_mm_paper" / "ticks.parquet",
        "hip3_equity_rv_paper": data_root / "hl_hip3_equity_rv_paper" / "ticks.parquet",
        "cex_dex_basis_paper": data_root / "hl_cex_dex_basis_paper" / "ticks.parquet",
        "crowding_fade_paper": data_root / "hl_crowding_fade_paper" / "ticks.parquet",
        "hlp_flow_liq_paper": data_root / "hl_hlp_flow_liq_paper" / "ticks.parquet",
    }


def compute_liquidity_ladder(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    boros_locked_usd: float = 0.0,
    cta_gross_leverage: float = 1.0,
) -> dict[str, Any]:
    """Classify Autopilot NAV into T+0 instant, T+1h liquid, and T+4d locked liquidity buckets."""
    total_usd = sum(max(0.0, as_float(v)) for v in alloc_usd.values())
    if total_usd <= 0.0:
        return {
            "t0_instant_usd": 0.0,
            "t0_instant_pct": 0.0,
            "t1h_liquid_usd": 0.0,
            "t1h_liquid_pct": 0.0,
            "t4d_locked_usd": 0.0,
            "t4d_locked_pct": 0.0,
            "total_usd": 0.0,
        }
    t0_usd = max(0.0, as_float(alloc_usd.get("tier0_lending_reserve")))
    for k, amt in alloc_usd.items():
        val = max(0.0, as_float(amt))
        if val <= 0.0 or k in ("tier0_lending_reserve", "hlp_savings_reserve"):
            continue
        if k == "crisis_cta":
            dep = min(1.0, max(0.0, float(cta_gross_leverage)))
        else:
            dep = min(1.0, max(0.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
        t0_usd += val * (1.0 - dep)
    hlp_usd = max(0.0, as_float(alloc_usd.get("hlp_savings_reserve")))
    sp_usd = max(0.0, as_float(alloc_usd.get("spot_perp_paper")))
    sp_internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    t4d_usd = hlp_usd + sp_usd * sp_internal_hlp_share + min(max(0.0, float(boros_locked_usd)), sp_usd * (1.0 - sp_internal_hlp_share))
    t4d_usd = min(t4d_usd, max(0.0, total_usd - t0_usd))
    t1h_usd = max(0.0, total_usd - t0_usd - t4d_usd)
    return {
        "t0_instant_usd": round(t0_usd, 2),
        "t0_instant_pct": round(t0_usd / total_usd * 100.0, 2),
        "t1h_liquid_usd": round(t1h_usd, 2),
        "t1h_liquid_pct": round(t1h_usd / total_usd * 100.0, 2),
        "t4d_locked_usd": round(t4d_usd, 2),
        "t4d_locked_pct": round(t4d_usd / total_usd * 100.0, 2),
        "total_usd": round(total_usd, 2),
    }


def collect_desk_sleeve_metrics(
    data_root: Path,
    *,
    default_hlp_apr_pct: float = 12.0,
    default_tier0_lending_apr_pct: float = 5.0,
    tier0_lending_min_tvl_usd: float = 1_000_000.0,
) -> dict[str, dict[str, Any]]:
    """Read live state, equity, leverage, and return history for every desk sleeve under ``data_root``."""
    out: dict[str, dict[str, Any]] = {}

    def _swept_usd(st_doc: dict[str, Any]) -> float:
        return max(
            0.0,
            as_float(st_doc.get("swept_treasury_usd"), 0.0),
            as_float(st_doc.get("swept_to_treasury_usd"), 0.0),
            as_float(st_doc.get("pooled_treasury_usd"), 0.0),
            as_float(st_doc.get("tier0_reserve_usd"), 0.0),
        )

    # 1. Spot + Perp (+ 10% HLP)
    sp_st = read_json_safe(data_root / "hl_spot_perp_paper" / "state.json")
    sp_rets, sp_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    if sp_st:
        rt = dict_or_empty(sp_st.get("risk_telemetry"))
        sp_pos = dict_or_empty(sp_st.get("positions"))
        sp_eq = max(as_float(sp_st.get("equity_usd"), 100_000.0), 1.0)
        sp_swept = _swept_usd(sp_st)
        sp_free = max(0.0, as_float(sp_st.get("free_cash_usd"), sp_eq if (not sp_pos and sp_swept <= 0.0) else 0.0))
        sp_hlp_usd = max(0.0, as_float(sp_st.get("hlp_reserve_usd"), 0.0))
        sp_unalloc = min(sp_eq, sp_free + sp_swept)
        sp_dep = 0.0 if (not sp_pos and sp_hlp_usd <= 0.0) else round(min(1.0, max(0.0, 1.0 - sp_unalloc / sp_eq)), 6)
        raw_sp_vb = rt.get("venue_breakdown_usd")
        out["spot_perp_paper"] = {
            "active": True,
            "equity_usd": sp_eq,
            "starting_capital_usd": as_float(sp_st.get("starting_capital_usd"), 100_000.0),
            "apr_pct": as_float(sp_st.get("blended_portfolio_apr_pct"), 0.0),
            "leverage": as_float(rt.get("gross_leverage"), 1.25),
            "net_exposure_frac": as_float(rt.get("net_delta_pct")) / 100.0,
            "positions_count": len(sp_pos),
            "closed_pairs_count": as_int(
                sp_st.get(
                    "closed_pairs_count",
                    sp_st.get("closed_positions_count", sp_st.get("closed_trades_count")),
                ),
                0,
            ),
            "cum_funding_usd": as_float(sp_st.get("cum_funding_usd"), 0.0),
            "cum_basis_mtm_usd": as_float(sp_st.get("cum_basis_mtm_usd", sp_st.get("cum_basis_usd")), 0.0),
            "cum_costs_usd": as_float(sp_st.get("cum_costs_usd", sp_st.get("cum_fees_usd")), 0.0),
            "deployed_frac": sp_dep,
            "free_cash_usd": round(sp_free, 2),
            "swept_treasury_usd": round(sp_swept, 2),
            "in_centralized_treasury": bool(sp_st.get("in_centralized_treasury", len(sp_pos) == 0 and sp_swept > 0.0)),
            "capital_pullback_on_signal": bool(sp_st.get("capital_pullback_on_signal", False)),
            "internal_hlp_share": round(min(1.0, max(0.0, sp_hlp_usd / sp_eq)), 6),
            "venue_breakdown_usd": (
                {str(k): as_float(v, 0.0) for k, v in raw_sp_vb.items()} if isinstance(raw_sp_vb, dict) else {}
            ),
            "returns": sp_rets,
            "returns_dt_hours": sp_rets_dt,
            "venue": "HyperCore",
        }

    # 2. Cross-DEX Paper v2 (HL x Lighter x Extended)
    cd_st = read_json_safe(data_root / "hl_cross_dex_paper" / "state.json")
    cd_rets, cd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cross_dex_paper" / "ticks.parquet")
    if cd_st:
        cd_pos = dict_or_empty(cd_st.get("positions"))
        cd_eq = max(as_float(cd_st.get("equity_usd"), 50_000.0), 1.0)
        cd_gross = sum(
            (
                max(0.0, as_float(p.get("hl_notional_usd"))) + max(0.0, as_float(p.get("other_notional_usd")))
                if p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
                else 2.0 * max(0.0, as_float(p.get("leg_notional_usd")))
            )
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_locked = sum(
            as_float(p.get("margin_locked_usd"))
            if p.get("margin_locked_usd") is not None
            else (2.0 * as_float(p.get("leg_notional_usd"))) / max(as_float(p.get("per_leg_leverage"), 2.0), 1.0)
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_net_usd = sum(
            (1.0 if as_float(p.get("hl_sign"), -1.0 if "short hl" in str(p.get("direction") or "").lower() else 1.0) > 0 else -1.0)
            * (as_float(p.get("hl_notional_usd")) - as_float(p.get("other_notional_usd")))
            for p in cd_pos.values()
            if isinstance(p, dict) and p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
        )
        cd_swept = _swept_usd(cd_st)
        cd_free = max(0.0, as_float(cd_st.get("free_cash_usd"), max(0.0, cd_eq - cd_locked - cd_swept)))
        cd_res_apr = max(0.0, as_float(cd_st.get("reserve_apr_pct"), as_float(cd_st.get("treasury_lending_apr_pct"), 0.0)))
        cd_live_apr = _weighted_positions_carry_apr_pct(
            cd_pos,
            equity_usd=cd_eq,
            swept_usd=cd_swept,
            reserve_apr_pct=cd_res_apr,
            notional_keys=("hl_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["cross_dex_paper"] = {
            "active": True,
            "equity_usd": cd_eq,
            "starting_capital_usd": as_float(cd_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(cd_gross / cd_eq, 3),
            "net_exposure_frac": round(cd_net_usd / cd_eq, 6),
            "positions_count": len(cd_pos),
            "deployed_frac": 0.0 if len(cd_pos) == 0 else round(min(1.0, max(0.0, cd_locked / cd_eq)), 6),
            "free_cash_usd": round(cd_free, 2),
            "swept_treasury_usd": round(cd_swept, 2),
            "in_centralized_treasury": bool(cd_st.get("in_centralized_treasury", len(cd_pos) == 0 and cd_swept > 0.0)),
            "capital_pullback_on_signal": bool(cd_st.get("capital_pullback_on_signal", False)),
            "returns": cd_rets,
            "returns_dt_hours": cd_rets_dt,
            "venue": "HL x Lighter/Extended",
        }
        if cd_live_apr is not None:
            out["cross_dex_paper"]["apr_pct"] = cd_live_apr

    # 2b. CEX x DEX Multi-Venue Paper (HL x OKX/Bybit/Binance)
    cxd_st = read_json_safe(data_root / "hl_cex_dex_paper" / "state.json")
    cxd_rets, cxd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cex_dex_paper" / "ticks.parquet")
    if cxd_st:
        cxd_rt = dict_or_empty(cxd_st.get("risk_telemetry"))
        cxd_pos = dict_or_empty(cxd_st.get("positions"))
        cxd_eq = max(as_float(cxd_st.get("equity_usd"), 100_000.0), 1.0)
        cxd_swept = _swept_usd(cxd_st)
        cxd_free = max(0.0, as_float(cxd_st.get("free_cash_usd"), cxd_eq if (not cxd_pos and cxd_swept <= 0.0) else 0.0))
        cxd_unalloc = min(cxd_eq, cxd_free + cxd_swept)
        cxd_dep = 0.0 if len(cxd_pos) == 0 else round(min(1.0, max(0.0, 1.0 - cxd_unalloc / cxd_eq)), 6)
        raw_cxd_vb = cxd_rt.get("venue_breakdown_usd")
        cxd_res_apr = max(0.0, as_float(cxd_st.get("reserve_apr_pct"), as_float(cxd_st.get("treasury_lending_apr_pct"), 0.0)))
        cxd_live_apr = _weighted_positions_carry_apr_pct(
            cxd_pos,
            equity_usd=cxd_eq,
            swept_usd=cxd_swept,
            reserve_apr_pct=cxd_res_apr,
            project_cex_spread=True,
            notional_keys=("hl_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["cex_dex_paper"] = {
            "active": True,
            "equity_usd": cxd_eq,
            "starting_capital_usd": as_float(cxd_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(cxd_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(cxd_pos),
            "deployed_frac": cxd_dep,
            "free_cash_usd": round(cxd_free, 2),
            "swept_treasury_usd": round(cxd_swept, 2),
            "in_centralized_treasury": bool(cxd_st.get("in_centralized_treasury", len(cxd_pos) == 0 and cxd_swept > 0.0)),
            "capital_pullback_on_signal": bool(cxd_st.get("capital_pullback_on_signal", False)),
            "venue_breakdown_usd": (
                {str(k): as_float(v, 0.0) for k, v in raw_cxd_vb.items()} if isinstance(raw_cxd_vb, dict) else {}
            ),
            "returns": cxd_rets,
            "returns_dt_hours": cxd_rets_dt,
            "venue": "HL x OKX/Bybit/Binance",
        }
        if cxd_live_apr is not None:
            out["cex_dex_paper"]["apr_pct"] = cxd_live_apr

    # 2c. Zero-Beta Stat-Arb Pairs Paper (HyperCore mean-reversion)
    sa_st = read_json_safe(data_root / "hl_stat_arb_paper" / "state.json")
    sa_rets, sa_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_stat_arb_paper" / "ticks.parquet")
    if sa_st:
        sa_rt = dict_or_empty(sa_st.get("risk_telemetry"))
        sa_pos = dict_or_empty(sa_st.get("positions"))
        sa_eq = max(as_float(sa_st.get("equity_usd"), 100_000.0), 1.0)
        sa_swept = _swept_usd(sa_st)
        sa_free = max(0.0, as_float(sa_st.get("free_cash_usd"), sa_eq if (not sa_pos and sa_swept <= 0.0) else 0.0))
        sa_unalloc = min(sa_eq, sa_free + sa_swept)
        sa_dep = 0.0 if len(sa_pos) == 0 else round(min(1.0, max(0.0, 1.0 - sa_unalloc / sa_eq)), 6)
        out["stat_arb_paper"] = {
            "active": True,
            "equity_usd": sa_eq,
            "starting_capital_usd": as_float(sa_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(sa_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(sa_pos),
            "deployed_frac": sa_dep,
            "free_cash_usd": round(sa_free, 2),
            "swept_treasury_usd": round(sa_swept, 2),
            "in_centralized_treasury": bool(sa_st.get("in_centralized_treasury", len(sa_pos) == 0 and sa_swept > 0.0)),
            "capital_pullback_on_signal": bool(sa_st.get("capital_pullback_on_signal", False)),
            "returns": sa_rets,
            "returns_dt_hours": sa_rets_dt,
            "venue": "HyperCore Stat-Arb",
        }

    # 3. HIP-3 Cross-Builder Split-Margin Paper
    h3_st = read_json_safe(data_root / "hl_hip3_paper" / "state.json")
    h3_rets, h3_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_hip3_paper" / "ticks.parquet")
    if h3_st:
        h3_pos = dict_or_empty(h3_st.get("positions"))
        h3_eq = max(as_float(h3_st.get("equity_usd"), 50_000.0), 1.0)
        h3_gross = sum(
            (
                max(0.0, as_float(p.get("short_notional_usd"))) + max(0.0, as_float(p.get("long_notional_usd")))
                if p.get("short_notional_usd") is not None and p.get("long_notional_usd") is not None
                else 2.0 * max(0.0, as_float(p.get("leg_notional_usd")))
            )
            for p in h3_pos.values()
            if isinstance(p, dict)
        )
        h3_locked = sum(as_float(p.get("margin_locked_usd")) for p in h3_pos.values() if isinstance(p, dict))
        h3_net_usd = sum(
            as_float(p.get("long_notional_usd")) - as_float(p.get("short_notional_usd"))
            for p in h3_pos.values()
            if isinstance(p, dict) and (p.get("long_notional_usd") is not None or p.get("short_notional_usd") is not None)
        )
        h3_swept = _swept_usd(h3_st)
        h3_free = max(0.0, as_float(h3_st.get("free_cash_usd"), max(0.0, h3_eq - h3_locked - h3_swept)))
        h3_res_apr = max(0.0, as_float(h3_st.get("reserve_apr_pct"), as_float(h3_st.get("treasury_lending_apr_pct"), 0.0)))
        h3_live_apr = _weighted_positions_carry_apr_pct(
            h3_pos,
            equity_usd=h3_eq,
            swept_usd=h3_swept,
            reserve_apr_pct=h3_res_apr,
            max_position_apr_pct=HIP3_MAX_POSITION_QUOTE_APR_PCT,
            notional_keys=("short_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["hip3_paper"] = {
            "active": True,
            "equity_usd": h3_eq,
            "starting_capital_usd": as_float(h3_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(h3_gross / h3_eq, 3),
            "net_exposure_frac": round(h3_net_usd / h3_eq, 6),
            "positions_count": len(h3_pos),
            "deployed_frac": 0.0 if len(h3_pos) == 0 else round(min(1.0, max(0.0, h3_locked / h3_eq)), 6),
            "free_cash_usd": round(h3_free, 2),
            "swept_treasury_usd": round(h3_swept, 2),
            "in_centralized_treasury": bool(h3_st.get("in_centralized_treasury", len(h3_pos) == 0 and h3_swept > 0.0)),
            "capital_pullback_on_signal": bool(h3_st.get("capital_pullback_on_signal", False)),
            "returns": h3_rets,
            "returns_dt_hours": h3_rets_dt,
            "venue": "HIP-3 Builders",
        }
        if h3_live_apr is not None:
            out["hip3_paper"]["apr_pct"] = h3_live_apr

    # 4. Metamodel Paper (Observation-only unless positive live OOS Sharpe)
    mm_st = read_json_safe(data_root / "hl_metamodel" / "state.json")
    mm_rets, mm_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_metamodel" / "ticks.parquet")
    if mm_st:
        mm_pos = dict_or_empty(mm_st.get("positions"))
        mm_lev = sum(_metamodel_position_gross(p) for p in mm_pos.values() if isinstance(p, dict))
        out["metamodel_paper"] = {
            "active": True,
            "equity_usd": as_float(mm_st.get("equity_usd"), 100_000.0),
            "starting_capital_usd": as_float(mm_st.get("starting_capital_usd"), 100_000.0),
            "leverage": round(mm_lev, 3),
            "net_exposure_frac": round(
                sum(as_float(p.get("hl_weight")) + as_float(p.get("cex_weight")) for p in mm_pos.values() if isinstance(p, dict)), 6
            ),
            "positions_count": len(mm_pos),
            "deployed_frac": round(min(1.0, max(0.0, mm_lev / 2.0)), 6),
            "returns": mm_rets,
            "returns_dt_hours": mm_rets_dt,
            "venue": "HL x CEX",
        }

    # 4b. Orthogonal Avellaneda-Stoikov Market Making sleeve (prefer hl_mm_paper_queue, fallback hl_mm_testnet)
    mm_as_dir = _mm_as_dir(data_root)
    mm_as_doc = read_json_safe(mm_as_dir / "summary.json")
    mm_as_rets, mm_as_rets_dt = _read_sleeve_tick_returns_with_dt(mm_as_dir / "ticks.parquet")
    if isinstance(mm_as_doc, dict) and isinstance(mm_as_doc.get("summaries"), dict):
        summaries = mm_as_doc["summaries"]
        raw_active_univ = mm_as_doc.get("active_universe")
        active_univ_set = (
            {str(c).strip() for c in raw_active_univ if str(c).strip()}
            if isinstance(raw_active_univ, list) and raw_active_univ
            else None
        )
        scoped_summaries = {
            k: v
            for k, v in summaries.items()
            if isinstance(v, dict)
            and (
                active_univ_set is None
                or str(v.get("coin") or k) in active_univ_set
                or abs(as_float(v.get("inventory_usd"), 0.0)) > 1e-6
            )
        }
        tot_fills = 0
        w_markout = 0.0
        w_markout_60s = 0.0
        fills_60s = 0
        tot_pnl = 0.0
        for s_val in scoped_summaries.values():
            f_cnt = int(as_float(s_val.get("fills_count")))
            tot_fills += f_cnt
            markout_val = as_float(
                s_val.get("vw_markout_5s_bps", s_val.get("avg_markout_5s_bps", s_val.get("avg_markout_bps")))
            )
            w_markout += f_cnt * markout_val
            if s_val.get("vw_markout_60s_bps") is not None or s_val.get("avg_markout_60s_bps") is not None:
                m60 = as_float(s_val.get("vw_markout_60s_bps", s_val.get("avg_markout_60s_bps")), float("nan"))
                if math.isfinite(m60) and f_cnt > 0:
                    w_markout_60s += f_cnt * m60
                    fills_60s += f_cnt
            tot_pnl += as_float(s_val.get("net_pnl_usd"))
        avg_markout = (w_markout / tot_fills) if tot_fills > 0 else 0.0
        avg_markout_60s = (w_markout_60s / fills_60s) if fills_60s > 0 else None
        mm_base_cap = max(as_float(mm_as_doc.get("starting_capital_usd"), 10_000.0), 1.0)
        mm_eq = as_float(mm_as_doc.get("equity_usd"), mm_base_cap + tot_pnl)
        out["mm_as_sleeve"] = {
            "active": True,
            "equity_usd": max(mm_eq, 1.0),
            "starting_capital_usd": mm_base_cap,
            "leverage": 1.0,
            "net_exposure_frac": 0.0,
            "positions_count": len(scoped_summaries),
            "fills_count": tot_fills,
            "avg_markout_bps": round(avg_markout, 3),
            "avg_markout_60s_bps": round(avg_markout_60s, 3) if avg_markout_60s is not None else None,
            "ledger_source": mm_as_dir.name,
            "deployed_frac": 1.0,
            "returns": mm_as_rets,
            "returns_dt_hours": mm_as_rets_dt,
            "venue": "HyperCore MM (Avellaneda-Stoikov)",
        }

    # 4c. Pendle Boros YU Paper
    boros_st = read_json_safe(data_root / "hl_boros_paper" / "state.json")
    boros_rets, boros_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_boros_paper" / "ticks.parquet")
    if boros_st:
        b_pos = dict_or_empty(boros_st.get("positions"))
        b_eq = max(as_float(boros_st.get("equity_usd"), 100_000.0), 1.0)
        b_collat = as_float(boros_st.get("collateral_used_usd"), 0.0)
        b_dep = round(min(1.0, max(0.0, b_collat / b_eq)), 6) if "collateral_used_usd" in boros_st else (1.0 if b_pos else 0.0)
        b_swept = _swept_usd(boros_st)
        b_res_apr = max(0.0, as_float(boros_st.get("reserve_apr_pct"), as_float(boros_st.get("treasury_lending_apr_pct"), 0.0)))
        b_live_apr = _weighted_positions_carry_apr_pct(
            b_pos,
            equity_usd=b_eq,
            swept_usd=b_swept,
            reserve_apr_pct=b_res_apr,
            notional_keys=("notional_usd", "yu_notional_usd"),
            apr_keys=("live_spread_apr_pct", "expected_carry_apr_pct", "entry_spread_apr_pct"),
        )
        b_locked_roe_cnt = 0
        b_roe_num = 0.0
        b_roe_den = 0.0
        for _bp in b_pos.values():
            if not isinstance(_bp, dict):
                continue
            _roe_p = as_float(
                _bp.get("gross_locked_roe_apr_pct"),
                as_float(_bp.get("live_spread_apr_pct"), as_float(_bp.get("spread_apr_pct"), 0.0)),
            )
            if _roe_p > 0.0:
                b_locked_roe_cnt += 1
                _w_p = max(
                    1.0,
                    as_float(
                        _bp.get("margin_locked_usd"),
                        as_float(_bp.get("collateral_posted_usd"), as_float(_bp.get("notional_usd"), 1.0)),
                    ),
                )
                b_roe_num += _w_p * _roe_p
                b_roe_den += _w_p
        b_expected_roe = round(b_roe_num / b_roe_den, 4) if b_roe_den > 0.0 else (b_live_apr or 0.0)
        out["boros_paper"] = {
            "active": True,
            "equity_usd": b_eq,
            "starting_capital_usd": as_float(boros_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(boros_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(b_pos),
            "locked_roe_positions_count": b_locked_roe_cnt,
            "expected_roe_pct": b_expected_roe,
            "ticks": int(as_float(boros_st.get("ticks_count", boros_st.get("ticks")), len(boros_rets))),
            "deployed_frac": b_dep,
            "returns": boros_rets,
            "returns_dt_hours": boros_rets_dt,
            "venue": "Pendle Boros",
        }
        if b_live_apr is not None:
            out["boros_paper"]["apr_pct"] = b_live_apr

    # 4d. Micro-Alpha (:00 + H2) Paper
    ma_st = read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json")
    ma_rets, ma_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_micro_alpha_paper" / "ticks.parquet")
    if ma_st:
        ma_pos = dict_or_empty(ma_st.get("positions"))
        ma_spos = dict_or_empty(ma_st.get("settlement_positions"))
        ma_eq = max(as_float(ma_st.get("equity_usd"), 100_000.0), 1.0)
        ma_ntl = as_float(ma_st.get("gross_notional_usd"), 0.0)
        if ma_ntl <= 0.0 and (ma_pos or ma_spos):
            ma_ntl = sum(
                max(0.0, as_float(p.get("notional_usd")))
                for p in ma_pos.values()
                if isinstance(p, dict) and p.get("status") == "open"
            ) + sum(
                max(0.0, as_float(p.get("notional_usd")))
                for p in ma_spos.values()
                if isinstance(p, dict)
            )
        ma_dep = round(min(1.0, max(0.0, ma_ntl / ma_eq)), 6) if (ma_ntl > 0.0 or "gross_notional_usd" in ma_st) else (1.0 if (ma_pos or ma_spos) else 0.0)
        ma_signed_ntl = sum(
            (1.0 if str(p.get("side") or "long").lower() == "long" else -1.0) * max(0.0, as_float(p.get("notional_usd")))
            for p in ma_pos.values()
            if isinstance(p, dict) and p.get("status") == "open"
        ) + sum(
            (1.0 if str(p.get("side") or "short").lower() == "long" else -1.0) * max(0.0, as_float(p.get("notional_usd")))
            for p in ma_spos.values()
            if isinstance(p, dict)
        )
        out["micro_alpha_paper"] = {
            "active": True,
            "equity_usd": ma_eq,
            "starting_capital_usd": as_float(ma_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(ma_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": round(ma_signed_ntl / ma_eq, 6),
            "positions_count": len(ma_pos) + len(ma_spos),
            "ticks": int(as_float(ma_st.get("ticks_count", ma_st.get("ticks")), len(ma_rets))),
            "last_tick_ms": as_int(ma_st.get("last_tick_ms", ma_st.get("observed_at_ms")), 0),
            "deployed_frac": ma_dep,
            "closed_trades_count": as_int(ma_st.get("closed_trades_count", ma_st.get("closed_trades")), 0),
            "sharpe_ex_outliers": ma_st.get("sharpe_ex_outliers", ma_st.get("ex_outlier_sharpe")),
            "returns": ma_rets,
            "returns_dt_hours": ma_rets_dt,
            "venue": "HyperCore Micro-Alpha",
        }
        if "last_trade_ms" in ma_st:
            out["micro_alpha_paper"]["last_trade_ms"] = as_int(ma_st.get("last_trade_ms"), 0)
        # Resting H2 ALO orders sit in ``positions`` too; only fills hold capital.
        out["micro_alpha_paper"]["filled_positions_count"] = sum(
            1 for p in ma_pos.values() if isinstance(p, dict) and p.get("status") == "open"
        ) + len(ma_spos)

    # 4e. Ultra-Liquid Cross-Sectional Alpha, Funding-Shock, US-Session/Vol-Surge, CLV-14 & Funding-VR Paper Sleeves
    xs_st = read_json_safe(data_root / "hl_xsec_alpha_paper" / "state.json")
    xs_rets, xs_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xsec_alpha_paper" / "ticks.parquet")
    xsfs_st = read_json_safe(data_root / "hl_xs_funding_shock_paper" / "state.json")
    xsfs_rets, xsfs_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_funding_shock_paper" / "ticks.parquet")
    xssv_st = read_json_safe(data_root / "hl_xs_session_vol_paper" / "state.json")
    xssv_rets, xssv_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_session_vol_paper" / "ticks.parquet")
    xsclv_st = read_json_safe(data_root / "hl_xs_clv_pressure_paper" / "state.json")
    xsclv_rets, xsclv_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet")
    xsfvr_st = read_json_safe(data_root / "hl_xs_funding_vr_paper" / "state.json")
    xsfvr_rets, xsfvr_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_funding_vr_paper" / "ticks.parquet")
    pap_st = read_json_safe(data_root / "hl_promoted_alpha_pool_paper" / "state.json")
    pap_ticks_path = data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet"
    pap_rets, pap_rets_dt = _read_sleeve_tick_returns_with_dt(pap_ticks_path)
    for xs_name, s_doc, s_rets, s_dts, venue_lbl in (
        ("xsec_alpha_paper", xs_st, xs_rets, xs_rets_dt, "HyperCore Cross-Sectional Alpha"),
        ("xs_funding_shock_paper", xsfs_st, xsfs_rets, xsfs_rets_dt, "HyperCore XS Funding-Shock"),
        ("xs_session_vol_paper", xssv_st, xssv_rets, xssv_rets_dt, "HyperCore XS Session/Vol"),
        ("xs_clv_pressure_paper", xsclv_st, xsclv_rets, xsclv_rets_dt, "HyperCore XS CLV-14"),
        ("xs_funding_vr_paper", xsfvr_st, xsfvr_rets, xsfvr_rets_dt, "HyperCore XS Funding-VR"),
        ("promoted_alpha_pool_paper", pap_st, pap_rets, pap_rets_dt, "HyperCore Promoted Neutral Alpha Pool"),
    ):
        if s_doc:
            xs_pos = dict_or_empty(s_doc.get("positions"))
            xs_eq = max(as_float(s_doc.get("equity_usd"), 50_000.0), 1.0)
            xs_locked = as_float(s_doc.get("margin_locked_usd"), 0.0)
            xs_ntl = as_float(s_doc.get("gross_notional_usd"), 0.0)
            xs_dep = (
                round(min(1.0, max(0.0, xs_locked / xs_eq)), 6)
                if xs_locked > 0.0
                else (round(min(1.0, max(0.0, (xs_ntl / 3.0) / xs_eq)), 6) if xs_ntl > 0.0 else 0.0)
            )
            xs_swept = max(0.0, as_float(s_doc.get("swept_treasury_usd"), 0.0))
            out[xs_name] = {
                "active": True,
                "equity_usd": xs_eq,
                "starting_capital_usd": as_float(s_doc.get("starting_capital_usd"), 50_000.0),
                "leverage": as_float(s_doc.get("gross_leverage"), 0.0),
                "net_exposure_frac": round(as_float(s_doc.get("net_dollar_exposure_usd"), 0.0) / xs_eq, 6),
                "net_btc_beta": round(as_float(s_doc.get("net_btc_beta"), 0.0), 4),
                "positions_count": len(xs_pos),
                "ticks": len(s_rets),
                "deployed_frac": xs_dep,
                "swept_share": round(min(1.0, max(0.0, xs_swept / xs_eq)), 6),
                "reserve_apr_pct": round(as_float(s_doc.get("reserve_apr_pct"), 0.0), 4),
                "closed_trades_count": as_int(s_doc.get("closed_trades_count"), 0),
                "returns": s_rets,
                "returns_dt_hours": s_dts,
                "venue": venue_lbl,
            }
            if xs_name == "promoted_alpha_pool_paper":
                from hl_quant.hl_promoted_alpha_pool import (
                    _read_sleeve_tick_metrics,
                    build_promoted_alphas_view,
                )

                pap_tm = _read_sleeve_tick_metrics(pap_ticks_path)
                pool_view = build_promoted_alphas_view(data_root, tick_metrics=pap_tm)
                out[xs_name]["pool_state_evidence"] = {
                    key: s_doc.get(key) for key in ("net_btc_beta", "starting_capital_usd", "equity_usd")
                }
                out[xs_name]["pool_summary"] = pool_view
                out[xs_name]["pool_tick_metrics"] = pap_tm
                out[xs_name]["sleeve_live_hours"] = pap_tm.get("clean_live_hours", 0.0)
                out[xs_name]["pool_integrity_errors"] = list(pool_view.get("integrity_errors") or [])

    # 5. Live HLP & Tier-0 Stable Lending Reserve benchmark APRs
    ys = read_json_safe(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    ys_inputs = (ys.get("inputs") or {}) if isinstance(ys, dict) else {}

    hlp_apr = default_hlp_apr_pct
    if sp_st and as_float(sp_st.get("hlp_apr_pct")) != 0.0:
        hlp_apr = as_float(sp_st.get("hlp_apr_pct"))
    elif as_float(ys_inputs.get("hlp_apr_pct")) != 0.0:
        hlp_apr = as_float(ys_inputs.get("hlp_apr_pct"))
    else:
        fh = read_json_safe(data_root / "hl_frontier_history" / "latest_summary.json")
        if fh and as_float(fh.get("hlp_apr_pct")) != 0.0:
            hlp_apr = as_float(fh.get("hlp_apr_pct"))
        else:
            oc = read_json_safe(data_root / "hl_onchain_events" / "latest_snapshot.json")
            if oc and as_float(oc.get("hlp_apr_pct")) != 0.0:
                hlp_apr = as_float(oc.get("hlp_apr_pct"))

    from hl_quant.hl_hyperevm_yield_stack import (
        is_allocatable_yield_stack_strategy,
        is_tier0_lending_pool_eligible,
    )

    tier0_candidates: list[float] = []
    cross_chain_tier0: list[float] = []
    morpho_apy = as_float(ys_inputs.get("morpho_feusd_apy_pct"))
    morpho_tvl = ys_inputs.get("morpho_feusd_tvl_usd")
    if morpho_apy > 0.0 and (morpho_tvl is None or as_float(morpho_tvl) >= tier0_lending_min_tvl_usd):
        tier0_candidates.append(min(25.0, morpho_apy))
    for apy_key, tvl_key in (
        ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
        ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
        ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
        ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
        ("felix_feusd_stability_apy_pct", "felix_feusd_stability_tvl_usd"),
        ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
    ):
        if not is_tier0_lending_pool_eligible(ys_inputs, apy_key):
            continue
        cand_apy = as_float(ys_inputs.get(apy_key))
        cand_tvl = ys_inputs.get(tvl_key)
        if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= tier0_lending_min_tvl_usd):
            tier0_candidates.append(min(25.0, cand_apy))
    for apy_key, tvl_key in (("arb_morpho_gtusdgp_apy_pct", "arb_morpho_gtusdgp_tvl_usd"),):
        cand_apy = as_float(ys_inputs.get(apy_key))
        cand_tvl = ys_inputs.get(tvl_key)
        if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= max(tier0_lending_min_tvl_usd, 5_000_000.0)):
            cross_chain_tier0.append(min(25.0, cand_apy))

    # HyperEVM Yield Stack health & net APR (gated by the hl_hyperevm_defi peg)
    evm_snap = read_json_safe(data_root / "hl_hyperevm_defi" / "snapshot.json") or {}
    if not tier0_candidates and evm_snap:
        # Fallback to hl_hyperevm_defi/snapshot.json (matching hl_payback.resolve_live_reserve_benchmark_apr)
        for key in ("tier0_lending_apr_pct", "tier0_apr_pct", "best_stable_lending_apr_pct", "stable_lending_apr_pct"):
            val = as_float(evm_snap.get(key))
            if val > 0.0:
                tier0_candidates.append(min(25.0, val))
        evm_inputs = evm_snap["inputs"] if isinstance(evm_snap.get("inputs"), dict) else evm_snap
        for apy_key, tvl_key in (
            ("morpho_feusd_apy_pct", "morpho_feusd_tvl_usd"),
            ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
            ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
            ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
            ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
            ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
        ):
            if not is_tier0_lending_pool_eligible(evm_inputs, apy_key):
                continue
            cand_apy = as_float(evm_inputs.get(apy_key))
            cand_tvl = evm_inputs.get(tvl_key)
            if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= tier0_lending_min_tvl_usd):
                tier0_candidates.append(min(25.0, cand_apy))
    if cross_chain_tier0:
        # Diversified top-3 average across HyperEVM + vetted L2/Mainnet T+0 pools (50% HyperEVM / 50% cross-chain mix)
        hevm_best = max(tier0_candidates) if tier0_candidates else default_tier0_lending_apr_pct
        top_pools = sorted([hevm_best, *cross_chain_tier0], reverse=True)[:3]
        tier0_apr = sum(top_pools) / len(top_pools)
    else:
        tier0_apr = max(tier0_candidates) if tier0_candidates else default_tier0_lending_apr_pct
    evm_chain = (evm_snap.get("chain") or {}) if isinstance(evm_snap.get("chain"), dict) else evm_snap
    peg_disc_bps = abs(as_float(evm_chain.get("usdt0_peg_discount_bps"), 0.0))
    peg_healthy = peg_disc_bps <= 50.0
    ys_strategies = [
        s for s in ((ys.get("strategies") or []) if isinstance(ys, dict) else [])
        if isinstance(s, dict)
        and is_allocatable_yield_stack_strategy(s)
        and as_float(s.get("net_deposit_apr_pct"), 0.0) > 0.0
        and (s.get("liq_buffer_pct") is None or as_float(s.get("liq_buffer_pct"), 0.0) >= 20.0)
    ]
    ys_apr = max((as_float(s.get("net_deposit_apr_pct")) for s in ys_strategies), default=0.0)
    ys_protocol_aprs: dict[str, float] = {}
    ys_instrument_quotes: dict[str, dict[str, Any]] = {}
    for _ys_row in ys_strategies:
        _ys_name = str(_ys_row.get("name") or "").strip().lower()
        _ys_row_apr = as_float(_ys_row.get("net_deposit_apr_pct"), 0.0)
        _explicit_group = str(_ys_row.get("issuer_group") or "").strip().lower()
        if _explicit_group:
            _proto_key = _explicit_group
        elif any(k in _ys_name for k in ("liminal", "limusd", "xhype", "roxlim")):
            _proto_key = "liminal"
        elif any(k in _ys_name for k in ("usdai", "susdai")):
            _proto_key = "usdai"
        elif any(k in _ys_name for k in ("axis", "susdx")):
            _proto_key = "axis"
        elif any(k in _ys_name for k in ("tori", "strusd")):
            _proto_key = "tori"
        elif any(k in _ys_name for k in ("infinifi", "siusd")):
            _proto_key = "infinifi"
        elif any(k in _ys_name for k in ("midas", "mhyper", "mfone")):
            _proto_key = "midas"
        elif any(k in _ys_name for k in ("ethena", "susde")):
            _proto_key = "ethena"
        elif "valantis" in _ys_name:
            _proto_key = "valantis"
        elif "kinetiq" in _ys_name or "khype" in _ys_name:
            _proto_key = "kinetiq"
        elif "sthype" in _ys_name:
            _proto_key = "sthype"
        elif "morpho" in _ys_name or "felix" in _ys_name:
            _proto_key = "morpho_felix"
        elif _ys_name:
            _proto_key = _ys_name.split()[0]
        else:
            continue
        if _ys_row_apr > ys_protocol_aprs.get(_proto_key, 0.0):
            ys_protocol_aprs[_proto_key] = _ys_row_apr
        _ys_q = parse_instrument_quote(_ys_row, _proto_key)
        ys_instrument_quotes[_ys_q.instrument_id] = asdict(_ys_q)
    for _ys_q in mark_only_quotes((ys.get("strategies") or []) if isinstance(ys, dict) else []):
        ys_instrument_quotes.setdefault(_ys_q.instrument_id, asdict(_ys_q))
    ys_healthy = bool(peg_healthy and ys_strategies and ys_apr > 0.0)

    # What decides whether a held lot without a quote is gone or only unquoted for now. Absent in old snapshots,
    # which are read as before (feed up, nothing but the rows).
    ys_feed: dict[str, Any] = {}
    if "pendle_feed_ok" in ys_inputs:
        ys_feed["yield_stack_pt_feed_ok"] = bool(ys_inputs["pendle_feed_ok"])
        ys_feed["yield_stack_quotes_ms"] = as_int(ys_inputs.get("observed_at_ms"))
    if ys_inputs.get("pendle_pt_marks"):
        ys_feed["yield_stack_pt_marks"] = [asdict(m) for m in pt_marks(ys_inputs["pendle_pt_marks"])]

    out["tier0_lending_reserve"] = {
        "active": True,
        "apr_pct": round(tier0_apr, 2),
        "yield_stack_apr_pct": round(ys_apr, 2),
        "yield_stack_healthy": ys_healthy,
        "yield_stack_protocol_count": len(ys_protocol_aprs),
        "yield_stack_protocol_aprs": {k: round(v, 4) for k, v in ys_protocol_aprs.items()},
        # Every allocatable instrument by id, plus blocked loops for their borrow rate, so a held lot is marked at its own quote (portfolio.yield_stack_mix).
        "yield_stack_instrument_quotes": ys_instrument_quotes,
        **ys_feed,
        "live_hyperliquid_earn_usdc_apy_pct": round(as_float(ys_inputs.get("hyperliquid_earn_usdc_apy_pct"), 0.0), 4),
        "live_susde_apr_pct": round(as_float(ys_inputs.get("susde_live_apr_pct"), 0.0), 4),
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperEVM + Multi-Chain Lending (Morpho/Fluid)",
    }
    out["hlp_savings_reserve"] = {
        "active": True,
        "apr_pct": round(hlp_apr, 2),
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperCore HLP Vault",
    }
    _ticks_by_sleeve = sleeve_ticks_paths(data_root)
    _state_docs_by_sleeve = {
        "spot_perp_paper": sp_st,
        "cross_dex_paper": cd_st,
        "cex_dex_paper": cxd_st,
        "stat_arb_paper": sa_st,
        "hip3_paper": h3_st,
        "boros_paper": boros_st,
        "micro_alpha_paper": ma_st,
        "xsec_alpha_paper": xs_st,
        "xs_funding_shock_paper": xsfs_st,
        "xs_session_vol_paper": xssv_st,
        "xs_clv_pressure_paper": xsclv_st,
        "xs_funding_vr_paper": xsfvr_st,
        "promoted_alpha_pool_paper": pap_st,
        "metamodel_paper": mm_st,
        "mm_as_sleeve": mm_as_doc,
    }
    for _sid, _folder, _venue in (
        ("options_vrp_paper", "hl_options_vrp_paper", "Deribit + HL Perp"),
        ("hip3_tradfi_mm_paper", "hl_hip3_tradfi_mm_paper", "HIP-3 TradFi MM"),
        ("hip3_equity_rv_paper", "hl_hip3_equity_rv_paper", "HIP-3 Equity RV"),
        ("cex_dex_basis_paper", "hl_cex_dex_basis_paper", "HL + 9 CEX"),
        ("crowding_fade_paper", "hl_crowding_fade_paper", "HyperCore Perps"),
        ("hlp_flow_liq_paper", "hl_hlp_flow_liq_paper", "HyperCore HLP/Liq"),
    ):
        _st_doc = read_json_safe(data_root / _folder / "state.json")
        if not isinstance(_st_doc, dict) or not _st_doc.get("equity_usd"):
            continue
        _eq = as_float(_st_doc.get("equity_usd"))
        _st_cap = as_float(_st_doc.get("starting_capital_usd"), 50_000.0)
        _pos_obj = _st_doc.get("positions")
        _pos_list = list(_pos_obj.values()) if isinstance(_pos_obj, dict) else (list(_pos_obj) if isinstance(_pos_obj, list) else [])
        _gross_ntl = sum(
            abs(as_float(p.get("signed_notional_usd"), as_float(p.get("notional_usd"))))
            for p in _pos_list
            if isinstance(p, dict)
        )
        _lev = round(_gross_ntl / max(_eq, 1.0), 4) if _eq > 0.0 else 0.0
        _halted = bool(_st_doc.get("dd_stop_halted"))
        _sh_rets, _sh_dts = _read_sleeve_tick_returns_with_dt(data_root / _folder / "ticks.parquet")
        _state_docs_by_sleeve[_sid] = _st_doc
        out[_sid] = {
            "active": not _halted,
            "equity_usd": _eq,
            "starting_capital_usd": _st_cap,
            "leverage": _lev,
            "deployed_frac": 0.0 if _halted else min(1.0, max(0.0, _lev)),
            "positions_count": len(_pos_list),
            "cum_costs_usd": as_float(_st_doc.get("cum_costs_usd")),
            "cum_idle_yield_usd": as_float(_st_doc.get("cum_idle_yield_usd")),
            "returns": _sh_rets,
            "returns_dt_hours": _sh_dts,
            "venue": _venue,
        }
    for s_name, t_path in _ticks_by_sleeve.items():
        if s_name not in out:
            continue
        tick_dd = _read_sleeve_trailing_dd_pct(t_path)
        s_doc = _state_docs_by_sleeve.get(s_name)
        state_dd = as_float(s_doc.get("trailing_dd_pct"), 0.0) if isinstance(s_doc, dict) else 0.0
        out[s_name]["trailing_dd_pct"] = max(as_float(out[s_name].get("trailing_dd_pct"), 0.0), tick_dd, state_dd)
        epoch_eq = (
            out[s_name]["pool_tick_metrics"].get("epoch_start_equity_usd")
            if s_name == "promoted_alpha_pool_paper" and "pool_tick_metrics" in out[s_name]
            else _read_sleeve_epoch_start_equity_usd(t_path)
        )
        if epoch_eq is not None and epoch_eq > 0.0:
            out[s_name]["epoch_start_equity_usd"] = round(epoch_eq, 4)
        if isinstance(s_doc, dict):
            cumulative_cost = as_float(s_doc.get("cum_costs_usd"), math.nan)
            if math.isfinite(cumulative_cost) and cumulative_cost >= 0:
                out[s_name]["reported_costs_usd"] = cumulative_cost
            s_eq_cur = max(as_float(out[s_name].get("equity_usd"), as_float(s_doc.get("equity_usd"), 0.0)), 0.0)
            s_swept_cur = _swept_usd(s_doc)
            if "swept_treasury_usd" not in out[s_name]:
                out[s_name]["swept_treasury_usd"] = round(s_swept_cur, 2)
            out[s_name]["swept_share"] = (
                round(min(1.0, max(0.0, s_swept_cur / s_eq_cur)), 6) if s_eq_cur > 0.0 else 0.0
            )
            res_apr_s = max(
                0.0,
                as_float(s_doc.get("reserve_apr_pct"), 0.0),
                as_float(s_doc.get("treasury_lending_apr_pct"), 0.0),
                as_float(s_doc.get("idle_cash_lending_apr_pct"), 0.0),
            )
            out[s_name]["reserve_apr_pct"] = round(res_apr_s, 4)
            out[s_name]["cum_idle_yield_usd"] = round(
                max(
                    0.0,
                    as_float(s_doc.get("cum_idle_yield_usd"), 0.0),
                    as_float(s_doc.get("cum_tier0_lending_yield_usd"), 0.0),
                    as_float(s_doc.get("idle_cash_yield_usd"), 0.0),
                ),
                6,
            )
            out[s_name]["closed_pairs_count"] = as_int(
                s_doc.get(
                    "closed_pairs_count",
                    s_doc.get("closed_trades_count", s_doc.get("closed_positions_count")),
                ),
                0,
            )
            raw_paid_cnt = s_doc.get("payback_achieved_count", s_doc.get("paid_back_count"))
            out[s_name]["payback_achieved_count"] = (
                as_int(raw_paid_cnt, 0) if raw_paid_cnt is not None else None
            )
        daily_rets, days_tracked, elapsed_days = _read_sleeve_daily_returns_and_days(t_path)
        out[s_name].setdefault("daily_returns", daily_rets)
        out[s_name].setdefault("days_tracked", days_tracked)
        out[s_name].setdefault("elapsed_days", round(elapsed_days, 3))
        full_rets, full_dts, full_ends = _read_sleeve_tick_track(t_path, slice_epoch=False)
        if full_rets:
            out[s_name].setdefault("full_returns", full_rets)
            out[s_name].setdefault("full_returns_dt_hours", full_dts)
            out[s_name].setdefault("full_returns_end_ms", full_ends)
        if (
            s_name in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper")
            and isinstance(s_doc, dict)
            and t_path.is_file()
        ):
            try:
                _cdf = pd.read_parquet(t_path)
                _cts_col = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in _cdf.columns), None)
                if _cts_col is not None and "tick_costs_usd" in _cdf.columns and len(_cdf) >= 6:
                    _cord = _cdf.copy()
                    _cord["_cts"] = _numeric_column(_cord, _cts_col)
                    _cord = _cord.dropna(subset=["_cts"]).sort_values("_cts").drop_duplicates(subset=["_cts"], keep="last")
                    if len(_cord) >= 6:
                        _t0_ms = float(_cord["_cts"].iloc[0])
                        _t1_ms = float(_cord["_cts"].iloc[-1])
                        _el_d = (_t1_ms - _t0_ms) / 86_400_000.0
                        if _el_d >= 2.0:
                            _post_costs = float(
                                _numeric_column(_cord, "tick_costs_usd").iloc[1:].fillna(0.0).abs().sum()
                            )
                            _pos_map = dict_or_empty(s_doc.get("positions"))
                            _open_post_t0 = 0.0
                            for _pv in _pos_map.values():
                                if isinstance(_pv, dict) and as_float(_pv.get("opened_ms"), 0.0) > _t0_ms:
                                    _open_post_t0 += abs(as_float(_pv.get("cum_cost_usd"), as_float(_pv.get("entry_cost_usd"), 0.0)))
                            _churn_costs = max(0.0, _post_costs - _open_post_t0)
                            _daily_fee_burn = _churn_costs / _el_d
                            _earned_carry = (
                                max(0.0, as_float(s_doc.get("cum_funding_usd"), 0.0))
                                + max(
                                    0.0,
                                    as_float(s_doc.get("cum_idle_yield_usd"), 0.0),
                                    as_float(s_doc.get("cum_tier0_lending_yield_usd"), 0.0),
                                    as_float(s_doc.get("idle_cash_yield_usd"), 0.0),
                                )
                                + max(0.0, as_float(s_doc.get("cum_hlp_yield_usd"), 0.0))
                                + max(0.0, as_float(s_doc.get("cum_collateral_yield_usd"), 0.0))
                            )
                            _eq_basis = max(as_float(out[s_name].get("equity_usd"), as_float(s_doc.get("equity_usd"), 100_000.0)), 1.0)
                            if out[s_name].get("apr_pct") is not None:
                                _daily_carry = (max(0.0, as_float(out[s_name].get("apr_pct"), 0.0)) / 100.0) * _eq_basis / 365.0
                            else:
                                _daily_carry = _earned_carry / _el_d
                            _churn_warn = _daily_fee_burn > max(0.05, _daily_carry)
                            out[s_name].setdefault("daily_carry_usd", round(_daily_carry, 4))
                            out[s_name].setdefault("daily_fee_burn_usd", round(_daily_fee_burn, 4))
                            out[s_name].setdefault(
                                "fee_to_carry_ratio",
                                round(_daily_fee_burn / max(_daily_carry, 0.01), 4) if _daily_carry > 0.01 else None,
                            )
                            out[s_name].setdefault("fee_churn_warning", bool(_churn_warn))
                            out[s_name].setdefault(
                                "churn_fee_drag_apr_pct",
                                round((_daily_fee_burn * 365.0 / _eq_basis) * 100.0, 4),
                            )
            except Exception as exc:
                # Intentional broad catch: best-effort diagnostics over arbitrary parquet content must not abort the tick.
                logger.warning("autopilot_fee_churn_metrics_failed strategy=%s: %s", s_name, safe_exc_summary(exc))
        if "cusum_z_returns" not in out[s_name]:
            out[s_name]["cusum_z_returns"] = extract_ticks_parquet_z_returns(t_path)
            out[s_name]["cusum_z_from_ticks"] = True
    return out
