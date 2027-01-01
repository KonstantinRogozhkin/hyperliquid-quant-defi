"""Audited per-venue 4h backtester for the Counter-NMR Hedge System (zero lookahead)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.apps.nmr_hedge.config import (
    BYBIT_RISK_SPECS,
    HL_RISK_SPECS,
    MAJOR_ASSETS,
    NmrHedgeConfig,
)
from hl_quant.apps.nmr_hedge.data import MarketPanel
from hl_quant.apps.nmr_hedge.margin import (
    VenueAccountState,
    mark_venue_bar_4h,
    rebalance_venue_bar_4h,
    step_venue_bar_4h,
)
from hl_quant.apps.nmr_hedge.price_grid import PriceGrid
from hl_quant.apps.nmr_hedge.signals import (
    SignalDecision,
    compute_target_positions_from_row,
    prepare_indicators_4h,
)


def compute_window_pnl(series: pd.Series, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> float:
    """Exact PnL earned strictly between ``start_ts`` (close) and ``end_ts`` (close).

    Algebraically equals ``series.diff().loc[(series.index > start_ts) & (series.index <= end_ts)].sum()``
    and NEVER includes the pre-crash return earned on ``start_ts`` itself.
    """
    if start_ts not in series.index or end_ts not in series.index:
        sub = series.loc[(series.index >= start_ts) & (series.index <= end_ts)]
        if len(sub) < 2:
            return 0.0
        return float(sub.iloc[-1] - sub.iloc[0])
    return float(series.loc[end_ts] - series.loc[start_ts])


def compute_live_target_positions(
    panel: MarketPanel,
    cfg: NmrHedgeConfig,
    *,
    bybit_equity_usd: float,
    hl_equity_usd: float,
    current_nmr_short_qty: float = 0.0,
) -> SignalDecision:
    """Compute live target positions using the exact same indicator & sizing functions as backtest."""
    ind = prepare_indicators_4h(
        panel.close_4h,
        panel.funding_4h,
        cfg,
        high_4h=panel.high_4h,
        low_4h=panel.low_4h,
        hl_funding_4h=panel.hl_funding_4h,
    )
    last_ts = ind.index[-1]
    last_ind = {str(k): float(v) for k, v in ind.iloc[-1].to_dict().items()}
    mark_px = {str(c): float(panel.close_4h[c].iloc[-1]) for c in panel.close_4h.columns}
    return compute_target_positions_from_row(
        last_ind,
        mark_px,
        cfg,
        bybit_equity_usd=bybit_equity_usd,
        hl_equity_usd=hl_equity_usd,
        current_nmr_short_qty=current_nmr_short_qty,
        as_of_ms=int(last_ts.timestamp() * 1000),
        as_of_utc=last_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _sharpe_from_returns(ret: pd.Series) -> float:
    clean = ret.dropna()
    if len(clean) < 5:
        return 0.0
    sd = float(clean.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(clean.mean() / sd * math.sqrt(365.0))


def _daily_sharpe(eq_d: pd.Series) -> float:
    return _sharpe_from_returns(eq_d.pct_change())


def _max_dd(eq: pd.Series) -> tuple[float, float]:
    peak = eq.cummax()
    dd_usd = float((eq - peak).min())
    dd_pct = float((eq / peak - 1.0).min()) * 100.0 if float(peak.max()) > 0 else 0.0
    return dd_usd, dd_pct


def _crash_episode_stats(
    nmr_d: pd.Series,
    maj_eq_d: pd.Series,
    nmr_eq_d: pd.Series,
    tot_eq_d: pd.Series,
) -> dict[str, Any]:
    r7_nmr = nmr_d / nmr_d.shift(7) - 1.0
    r7_maj = maj_eq_d / maj_eq_d.shift(7) - 1.0
    unhedged_pnl7 = nmr_eq_d - nmr_eq_d.shift(7)
    hedged_pnl7 = tot_eq_d - tot_eq_d.shift(7)

    def _summarize(mask: pd.Series) -> dict[str, Any]:
        idxs = list(mask[mask.fillna(False)].index)
        if not idxs:
            return {"rolling_count": 0, "episodes": 0, "loss_count": 0, "mean_unhedged_usd": 0.0, "mean_hedged_usd": 0.0}
        # Non-overlapping greedy episodes (at least 7 days apart)
        ep_idxs: list[pd.Timestamp] = []
        for ts in idxs:
            if not ep_idxs or (ts - ep_idxs[-1]).days >= 7:
                ep_idxs.append(ts)
        ep_un = unhedged_pnl7.loc[ep_idxs]
        ep_hd = hedged_pnl7.loc[ep_idxs]
        return {
            "rolling_count": len(idxs),
            "episodes": len(ep_idxs),
            "loss_count": int((ep_hd < 0.0).sum()),
            "mean_unhedged_usd": round(float(ep_un.mean()), 1),
            "mean_hedged_usd": round(float(ep_hd.mean()), 1),
            "loss_reduction_pct": (
                round((1.0 - float(ep_hd.mean()) / float(ep_un.mean())) * 100.0, 1)
                if float(ep_un.mean()) < -1.0
                else 0.0
            ),
        }

    all_crash = r7_nmr < -0.10
    decoupled = all_crash & (r7_maj >= -0.02)
    broad = all_crash & (r7_maj < -0.02)
    return {
        "all_nmr_7d_lt_m10": _summarize(all_crash),
        "broad_market_7d_maj_lt_m2": _summarize(broad),
        "decoupled_nmr_only_7d_maj_ge_m2": _summarize(decoupled),
    }


def _year_table(
    nmr_eq_d: pd.Series,
    hedge_eq_d: pd.Series,
    tot_eq_d: pd.Series,
    *,
    start_nmr_usd: float | None = None,
    start_hedge_usd: float | None = None,
    start_tot_usd: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if start_nmr_usd is not None and start_hedge_usd is not None and start_tot_usd is not None and len(tot_eq_d) > 0:
        t_base = tot_eq_d.index[0] - pd.Timedelta(days=1)
        nmr_base = pd.concat([pd.Series([start_nmr_usd], index=[t_base]), nmr_eq_d])
        hedge_base = pd.concat([pd.Series([start_hedge_usd], index=[t_base]), hedge_eq_d])
        tot_base = pd.concat([pd.Series([start_tot_usd], index=[t_base]), tot_eq_d])
    else:
        nmr_base, hedge_base, tot_base = nmr_eq_d, hedge_eq_d, tot_eq_d
    dt_idx = pd.DatetimeIndex(tot_eq_d.index)
    years = sorted(set(dt_idx.year.tolist()))
    for y in years:
        sub_t = tot_eq_d[dt_idx.year == y]
        if len(sub_t) < 2:
            continue
        first_ts = sub_t.index[0]
        base_pos = tot_base.index.get_loc(first_ts)
        t0 = tot_base.index[base_pos - 1] if isinstance(base_pos, int) and base_pos > 0 else first_ts
        t1 = sub_t.index[-1]
        sub_with_base = tot_base.loc[t0:t1]
        dd_usd, _ = _max_dd(sub_with_base)
        rows.append(
            {
                "year": int(y),
                "days": int(len(sub_t)),
                "nmr_pnl_usd": round(compute_window_pnl(nmr_base, t0, t1), 1),
                "hedge_pnl_usd": round(compute_window_pnl(hedge_base, t0, t1), 1),
                "total_pnl_usd": round(compute_window_pnl(tot_base, t0, t1), 1),
                "sharpe": round(_daily_sharpe(sub_with_base), 2),
                "max_dd_usd": round(dd_usd, 1),
            }
        )
    return rows


def _worst_window_report(
    nmr_d: pd.Series,
    nmr_eq_d: pd.Series,
    hedge_eq_d: pd.Series,
    tot_eq_d: pd.Series,
    days: int,
) -> dict[str, Any]:
    if len(nmr_d) <= days:
        return {"start": "", "end": "", "nmr_ret_pct": 0.0, "nmr_pnl_usd": 0.0, "hedge_pnl_usd": 0.0, "total_pnl_usd": 0.0}
    roll = nmr_d / nmr_d.shift(days) - 1.0
    end_ts = roll.idxmin()
    end_pos = int(nmr_d.index.get_loc(end_ts))  # type: ignore[arg-type]
    start_ts = nmr_d.index[end_pos - days]
    return {
        "start": str(start_ts.date()),
        "end": str(end_ts.date()),
        "nmr_ret_pct": round(float(roll.loc[end_ts]) * 100.0, 2),
        "nmr_pnl_usd": round(compute_window_pnl(nmr_eq_d, start_ts, end_ts), 1),
        "hedge_pnl_usd": round(compute_window_pnl(hedge_eq_d, start_ts, end_ts), 1),
        "total_pnl_usd": round(compute_window_pnl(tot_eq_d, start_ts, end_ts), 1),
    }


def _numerai_stake_sensitivity(cfg: NmrHedgeConfig, nmr_end_px: float) -> list[dict[str, Any]]:
    """Separate active-stake yield/burn sensitivity (NEVER added to hedge backtest PnL)."""
    out: list[dict[str, Any]] = []
    for annual_pct in (-20.0, 0.0, 15.0, 25.0):
        delta_nmr = cfg.nmr_staked_tokens * (annual_pct / 100.0)
        out.append(
            {
                "annual_stake_return_pct": annual_pct,
                "staked_tokens_basis": cfg.nmr_staked_tokens,
                "annual_nmr_delta": round(delta_nmr, 2),
                "annual_usd_at_end_px": round(delta_nmr * nmr_end_px, 1),
            }
        )
    return out


@dataclass
class _HedgeContinuityTracker:
    """Tracks Bybit hedge continuity and floor-disablement bars across a backtest."""

    active_hedge_bars: int = 0
    direct_nmr_bars: int = 0
    disabled_floor_bars: int = 0

    def record(self, bybit: VenueAccountState, cfg: NmrHedgeConfig) -> None:
        if abs(bybit.positions_qty.get("NMR", 0.0)) > 1e-12:
            self.direct_nmr_bars += 1
            self.active_hedge_bars += 1
        elif any(abs(bybit.positions_qty.get(c, 0.0)) > 1e-12 for c in MAJOR_ASSETS):
            self.active_hedge_bars += 1
        if cfg.bybit_min_equity_floor_usd > 0.0 and bybit.equity_usd <= cfg.bybit_min_equity_floor_usd:
            self.disabled_floor_bars += 1

    def to_summary(self, total_bars: int) -> dict[str, Any]:
        denom = float(max(1, total_bars))
        return {
            "active_hedge_pct": round((self.active_hedge_bars / denom) * 100.0, 2),
            "direct_nmr_hedge_pct": round((self.direct_nmr_bars / denom) * 100.0, 2),
            "disabled_floor_bars": int(self.disabled_floor_bars),
            "disabled_floor_pct": round((self.disabled_floor_bars / denom) * 100.0, 2),
        }


def _build_hl_summary_with_notes(
    hl: VenueAccountState,
    panel: MarketPanel,
    cfg: NmrHedgeConfig,
    hl_actual_coverage_pct: float,
) -> tuple[dict[str, Any], list[str]]:
    hl_summary: dict[str, Any] = dict(hl.to_summary())
    extra_notes: list[str] = []
    if cfg.bear_cta_venue != "hyperliquid":
        hl_summary["funding_source"] = "unused"
    elif panel.hl_funding_4h is None or hl_actual_coverage_pct <= 0.0:
        hl_summary["funding_source"] = f"{panel.dataset_name}_perp_funding_proxy"
        extra_notes.append(f"Hyperliquid sleeve uses {panel.dataset_name} perp funding as a cross-venue proxy.")
    elif hl_actual_coverage_pct >= 99.9:
        hl_summary["funding_source"] = "hyperliquid_actual"
        hl_summary["hl_funding_coverage_pct"] = round(hl_actual_coverage_pct, 1)
    else:
        hl_summary["funding_source"] = "hyperliquid_actual_plus_proxy"
        hl_summary["hl_funding_coverage_pct"] = round(hl_actual_coverage_pct, 1)
        extra_notes.append(
            f"Hyperliquid sleeve uses actual funding ({hl_actual_coverage_pct:.1f}% covered) with {panel.dataset_name} proxy pre-listing."
        )
    return hl_summary, extra_notes


@dataclass(frozen=True)
class BacktestResult:
    """Complete audited backtest output with daily return series and exact last-bar decision."""

    name: str
    summary: dict[str, Any]
    daily_returns: pd.DataFrame
    last_decision: SignalDecision


def _decide_bar(
    row: dict[Any, Any],
    ts: pd.Timestamp,
    close: dict[str, float],
    cfg: NmrHedgeConfig,
    bybit: VenueAccountState,
    hl: VenueAccountState,
    grid: PriceGrid,
    *,
    new_bar: bool = False,
) -> SignalDecision:
    """Targets at one bar close for the accounts as they stand. ``new_bar``: the grid has not seen this close yet."""
    decision = compute_target_positions_from_row(
        {str(k): float(v) for k, v in row.items()},
        close,
        cfg,
        bybit_equity_usd=bybit.equity_usd,
        hl_equity_usd=hl.equity_usd,
        current_nmr_short_qty=abs(bybit.positions_qty.get("NMR", 0.0)),
        as_of_ms=int(ts.timestamp() * 1000),
        as_of_utc=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return grid.step(close, decision, bybit.equity_usd) if new_bar else grid.apply(decision, bybit.equity_usd)


def run_backtest(
    panel: MarketPanel,
    cfg: NmrHedgeConfig,
    *,
    name: str = "nmr_hedge",
) -> BacktestResult:
    """Run strictly causal 4h bar-by-bar simulation with 3 isolated accounts."""
    ind = prepare_indicators_4h(
        panel.close_4h,
        panel.funding_4h,
        cfg,
        high_4h=panel.high_4h,
        low_4h=panel.low_4h,
        hl_funding_4h=panel.hl_funding_4h,
    )
    idx = panel.close_4h.index
    n = len(idx)
    if n < 10:
        raise ValueError(f"Insufficient 4h bars for backtest: {n}")

    bybit = VenueAccountState(venue="bybit", equity_usd=cfg.bybit_usdt_capital)
    hl = VenueAccountState(venue="hyperliquid", equity_usd=cfg.hl_usdt_capital)
    bybit_bands = {"NMR": cfg.nmr_rebalance_band_tokens}
    bybit_usd_bands = (
        {c: cfg.nmr_proxy_rebalance_band_usd for c in MAJOR_ASSETS}
        if cfg.nmr_hedge_mode in ("funding_gated_proxy", "funding_gated_reserve")
        else None
    )

    nmr_eq_arr = np.zeros(n, dtype=np.float64)
    bybit_eq_arr = np.zeros(n, dtype=np.float64)
    hl_eq_arr = np.zeros(n, dtype=np.float64)
    nmr_short_arr = np.zeros(n, dtype=np.float64)
    continuity = _HedgeContinuityTracker()

    close_np = {c: panel.close_4h[c].to_numpy(dtype=np.float64) for c in panel.close_4h.columns}
    high_np = {c: panel.high_4h[c].to_numpy(dtype=np.float64) for c in panel.high_4h.columns}
    low_np = {c: panel.low_4h[c].to_numpy(dtype=np.float64) for c in panel.low_4h.columns}
    fund_np = {c: panel.funding_4h[c].to_numpy(dtype=np.float64) for c in panel.funding_4h.columns}
    hl_actual_coverage_pct = 0.0
    if panel.hl_funding_4h is not None:
        hl_aligned = panel.hl_funding_4h.reindex(idx).reindex(columns=list(MAJOR_ASSETS)).astype(float)
        hl_actual_coverage_pct = float(hl_aligned.notna().mean().mean()) * 100.0
        hl_fund_np = {
            c: hl_aligned[c].combine_first(panel.funding_4h[c].reindex(idx)).fillna(0.0).to_numpy(dtype=np.float64)
            for c in MAJOR_ASSETS
        }
    else:
        hl_fund_np = {c: fund_np[c] for c in MAJOR_ASSETS}
    ind_records = ind.to_dict(orient="records")

    # Bar 0: capture pre-entry capital baseline BEFORE bar-0 entry fees so all PnL/return metrics include them.
    px0 = {c: float(close_np[c][0]) for c in close_np}
    start_nmr_usd = cfg.nmr_total_tokens * px0["NMR"]
    start_hedge_usd = cfg.bybit_usdt_capital + cfg.hl_usdt_capital
    start_tot = start_nmr_usd + start_hedge_usd

    grid = PriceGrid(cfg)
    decision = _decide_bar(ind_records[0], idx[0], px0, cfg, bybit, hl, grid, new_bar=True)
    step_venue_bar_4h(
        bybit, px0, px0, px0, px0, {c: 0.0 for c in close_np},
        decision.bybit_target_signed_qty(cfg.bear_cta_venue),
        BYBIT_RISK_SPECS,
        fee_rt_bps=cfg.fee_rt_bps,
        max_mmr_util=cfg.bybit_max_mmr_utilization,
        free_cash_earn_apr=0.0,
        rebalance_band_qty=bybit_bands,
        rebalance_band_notional_usd=bybit_usd_bands,
        min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
    )
    step_venue_bar_4h(
        hl, px0, px0, px0, px0, {c: 0.0 for c in MAJOR_ASSETS},
        decision.hl_target_signed_qty(cfg.bear_cta_venue),
        HL_RISK_SPECS,
        fee_rt_bps=cfg.fee_rt_bps,
        max_mmr_util=cfg.hl_max_mmr_utilization,
        free_cash_earn_apr=0.0,
    )
    nmr_eq_arr[0] = start_nmr_usd
    bybit_eq_arr[0] = bybit.equity_usd
    hl_eq_arr[0] = hl.equity_usd
    nmr_short_arr[0] = abs(bybit.positions_qty.get("NMR", 0.0))
    continuity.record(bybit, cfg)

    last_decision = decision
    for t in range(1, n):
        prev_c = {c: float(close_np[c][t - 1]) for c in close_np}
        b_hi = {c: float(high_np[c][t]) for c in close_np}
        b_lo = {c: float(low_np[c][t]) for c in close_np}
        b_cl = {c: float(close_np[c][t]) for c in close_np}
        b_fn = {c: float(fund_np[c][t]) for c in close_np}
        b_hl_fn = {c: float(hl_fund_np[c][t]) for c in MAJOR_ASSETS}

        # 1. Apply boundary funding, intrabar risk checks, and close MTM BEFORE sizing new targets.
        mark_bb = mark_venue_bar_4h(
            bybit, prev_c, b_hi, b_lo, b_cl, b_fn,
            BYBIT_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.bybit_max_mmr_utilization,
            free_cash_earn_apr=cfg.free_cash_earn_apr,
            min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
        )
        mark_hl = mark_venue_bar_4h(
            hl, prev_c, b_hi, b_lo, b_cl, b_hl_fn,
            HL_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.hl_max_mmr_utilization,
            free_cash_earn_apr=cfg.free_cash_earn_apr,
            conservative_intrabar_funding=True,
        )
        # 2. Size close-of-bar targets using UPDATED post-mark equities and held quantities.
        cur_decision = _decide_bar(ind_records[t], idx[t], b_cl, cfg, bybit, hl, grid, new_bar=True)
        # 3. Execute rebalance unless an intrabar stop/liquidation/deleverage already fired on this bar.
        rebalance_venue_bar_4h(
            bybit, b_cl,
            cur_decision.bybit_target_signed_qty(cfg.bear_cta_venue),
            BYBIT_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            rebalance_band_qty=bybit_bands,
            rebalance_band_notional_usd=bybit_usd_bands,
            skip_rebalance=(mark_bb.liquidated or mark_bb.deleveraged),
        )
        rebalance_venue_bar_4h(
            hl, b_cl,
            cur_decision.hl_target_signed_qty(cfg.bear_cta_venue),
            HL_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            skip_rebalance=(mark_hl.liquidated or mark_hl.deleveraged),
        )
        nmr_eq_arr[t] = cfg.nmr_total_tokens * b_cl["NMR"]
        bybit_eq_arr[t] = bybit.equity_usd
        hl_eq_arr[t] = hl.equity_usd
        nmr_short_arr[t] = abs(bybit.positions_qty.get("NMR", 0.0))
        continuity.record(bybit, cfg)
        last_decision = cur_decision

    # Compute exact last-bar decision with FINAL venue equities (matches compute_live_target_positions).
    final_px = {c: float(close_np[c][-1]) for c in close_np}
    last_decision = _decide_bar(ind_records[-1], idx[-1], final_px, cfg, bybit, hl, grid)

    nmr_eq = pd.Series(nmr_eq_arr, index=idx)
    bybit_eq = pd.Series(bybit_eq_arr, index=idx)
    hl_eq = pd.Series(hl_eq_arr, index=idx)
    hedge_eq = bybit_eq + hl_eq
    tot_eq = nmr_eq + hedge_eq

    # Daily-resampled series for honest Sharpe, year table, W30/W60, and trial_ledger CSV.
    nmr_d = panel.close_4h["NMR"].resample("1D").last().dropna()
    maj_eq_d = panel.close_4h[list(MAJOR_ASSETS)].resample("1D").last().dropna().pct_change().fillna(0.0).mean(axis=1)
    maj_eq_d = (1.0 + maj_eq_d).cumprod()
    nmr_eq_d = nmr_eq.resample("1D").last().dropna()
    hedge_eq_d = hedge_eq.resample("1D").last().dropna()
    tot_eq_d = tot_eq.resample("1D").last().dropna()
    tot_ret_d = tot_eq_d.pct_change().fillna(0.0).copy()
    hedge_ret_d = hedge_eq_d.pct_change().fillna(0.0).copy()
    if start_tot > 0.0:
        tot_ret_d.iloc[0] = (float(tot_eq_d.iloc[0]) / start_tot) - 1.0
    if start_hedge_usd > 0.0:
        hedge_ret_d.iloc[0] = (float(hedge_eq_d.iloc[0]) / start_hedge_usd) - 1.0

    end_tot = float(tot_eq.iloc[-1])
    end_hedge = float(hedge_eq.iloc[-1])
    t_base = tot_eq_d.index[0] - pd.Timedelta(days=1)
    dd_usd, dd_pct = _max_dd(pd.concat([pd.Series([start_tot], index=[t_base]), tot_eq_d]))
    hedge_dd_usd, hedge_dd_pct = _max_dd(pd.concat([pd.Series([start_hedge_usd], index=[t_base]), hedge_eq_d]))
    max_nmr_ratio = float(panel.high_4h["NMR"].max() / panel.close_4h["NMR"].iloc[0])

    daily_df = pd.DataFrame(
        {
            "day": pd.DatetimeIndex(tot_eq_d.index).strftime("%Y-%m-%d"),
            "ret": tot_ret_d.values,
            "hedge_ret": hedge_ret_d.values,
            "nmr_eq_usd": nmr_eq_d.values,
            "hedge_eq_usd": hedge_eq_d.values,
            "total_eq_usd": tot_eq_d.values,
        }
    )

    hl_summary, extra_notes = _build_hl_summary_with_notes(hl, panel, cfg, hl_actual_coverage_pct)

    summary: dict[str, Any] = {
        "name": name,
        "dataset": panel.dataset_name,
        "start_utc": panel.start_utc,
        "end_utc": panel.end_utc,
        "days": int(len(tot_eq_d)),
        "bars_4h": int(n),
        "notes": list(panel.notes) + extra_notes,
        "start_total_usd": round(start_tot, 2),
        "end_total_usd": round(end_tot, 2),
        "total_pnl_usd": round(end_tot - start_tot, 2),
        "nmr_pnl_usd": round(float(nmr_eq.iloc[-1] - start_nmr_usd), 2),
        "hedge_pnl_usd": round(end_hedge - start_hedge_usd, 2),
        "bybit_pnl_usd": round(bybit.equity_usd - cfg.bybit_usdt_capital, 2),
        "hl_pnl_usd": round(hl.equity_usd - cfg.hl_usdt_capital, 2),
        "total_sharpe": round(_sharpe_from_returns(tot_ret_d), 3),
        "hedge_sharpe": round(_sharpe_from_returns(hedge_ret_d), 3),
        "total_max_dd_usd": round(dd_usd, 2),
        "total_max_dd_pct": round(dd_pct, 2),
        "hedge_max_dd_usd": round(hedge_dd_usd, 2),
        "hedge_max_dd_pct": round(hedge_dd_pct, 2),
        "avg_nmr_short_tokens": round(float(nmr_short_arr.mean()), 2),
        **continuity.to_summary(n),
        "max_nmr_high_to_start_ratio": round(max_nmr_ratio, 2),
        "bybit": bybit.to_summary(),
        "hyperliquid": hl_summary,
        "worst_30d_nmr_crash": _worst_window_report(nmr_d, nmr_eq_d, hedge_eq_d, tot_eq_d, 30),
        "worst_60d_nmr_crash": _worst_window_report(nmr_d, nmr_eq_d, hedge_eq_d, tot_eq_d, 60),
        "nmr_7d_crash_analysis": _crash_episode_stats(nmr_d, maj_eq_d, nmr_eq_d, tot_eq_d),
        "by_year": _year_table(
            nmr_eq_d,
            hedge_eq_d,
            tot_eq_d,
            start_nmr_usd=start_nmr_usd,
            start_hedge_usd=start_hedge_usd,
            start_tot_usd=start_tot,
        ),
        "numerai_stake_sensitivity_separate": _numerai_stake_sensitivity(cfg, float(final_px["NMR"])),
        "last_decision": last_decision.to_dict(),
    }
    return BacktestResult(name=name, summary=summary, daily_returns=daily_df, last_decision=last_decision)
