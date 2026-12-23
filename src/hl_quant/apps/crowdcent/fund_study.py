"""Stage 0 fund-fit backtest evaluating CrowdCent ``meta_model.parquet`` for V5 Graduated.

Follows ``hl-alpha-research-protocol``:
- Dollar-neutral top-K / bottom-K long-short simulation with strict 1-day execution lag.
- Realistic Hyperliquid fee tiers: maker ALO (1.5 bps), taker (5.0 bps), stress (10.0 / 20.0 bps).
- Evaluates both liquid top-22 universe (15m overlap with Binance 1d cache) and expanded
  HyperCore ~165-coin universe (with realized hourly funding settlement when cached).
- Measures correlation against BTC and reconstructed live XS factor proxies
  (``NFRC_30d+VR_14d``, ``CLV_14d``, ``US_Session_14d``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.features import build_hypercore_feature_panel
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import write_json_atomic

__all__ = [
    "run_meta_model_fund_study",
    "simulate_rebalanced_ls_portfolio",
]

DEFAULT_TOP22_PATH = Path(".neira/research-cache/market/binance_usdm_1d_top22.parquet")
DEFAULT_FEE_TIERS_BPS: tuple[float, ...] = (1.5, 5.0, 10.0, 20.0)


def _series_stats(daily_ret: pd.Series, turnover_daily: float) -> dict[str, float | None]:
    r = daily_ret.dropna().to_numpy(dtype=np.float64)
    if len(r) < 5:
        return {
            "n_days": float(len(r)),
            "net_apr_pct": None,
            "sharpe": None,
            "max_dd_pct": None,
            "turnover_daily": round(float(turnover_daily), 4),
        }
    ann_ret = float(np.mean(r)) * 365.0
    sd = float(np.std(r, ddof=1))
    sharpe = (float(np.mean(r)) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    equity = np.cumprod(1.0 + np.clip(r, -0.95, 5.0))
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    max_dd = float(np.min(dd))
    return {
        "n_days": float(len(r)),
        "net_apr_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "turnover_daily": round(float(turnover_daily), 4),
    }


def _safe_corr(a: pd.Series, b: pd.Series) -> float | None:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(joined) < 10:
        return None
    val = float(joined["a"].corr(joined["b"]))
    return round(val, 4) if math.isfinite(val) else None


def simulate_rebalanced_ls_portfolio(
    scores_wide: pd.DataFrame,
    daily_returns_wide: pd.DataFrame,
    *,
    funding_daily_wide: pd.DataFrame | None = None,
    rebalance_days: int = 10,
    top_k: int = 5,
    fee_bps_one_way: float = 1.5,
    execution_lag_days: int = 1,
) -> tuple[pd.Series, float]:
    """Simulate a dollar-neutral equal-weight top-K / bottom-K portfolio with exact fees & funding.

    ``scores_wide`` and ``daily_returns_wide`` are indexed by normalized UTC date with coin columns.
    For score observed at date ``d``, weights take effect starting at ``d + execution_lag_days``.
    """
    common_coins = sorted(set(scores_wide.columns) & set(daily_returns_wide.columns))
    if not common_coins or scores_wide.empty or daily_returns_wide.empty:
        return pd.Series(dtype=np.float64), 0.0

    rets = daily_returns_wide[common_coins].sort_index()
    scores = scores_wide[common_coins].sort_index()
    fund = (
        funding_daily_wide.reindex(index=rets.index, columns=common_coins).fillna(0.0)
        if funding_daily_wide is not None
        else None
    )

    dates = list(rets.index)
    if len(dates) < execution_lag_days + 3:
        return pd.Series(dtype=np.float64), 0.0

    prev_w = pd.Series(0.0, index=common_coins)
    port_rets: list[float] = []
    port_dates: list[pd.Timestamp] = []
    total_turnover = 0.0
    days_since_rebal = rebalance_days

    for idx in range(execution_lag_days, len(dates)):
        dt = pd.Timestamp(dates[idx])
        sig_dt = pd.Timestamp(dates[idx - execution_lag_days])
        day_r = rets.iloc[idx].fillna(0.0)

        target_w = prev_w.copy()
        if days_since_rebal >= rebalance_days and sig_dt in scores.index:
            s_raw = scores.loc[sig_dt]
            s_row = (s_raw.iloc[-1] if isinstance(s_raw, pd.DataFrame) else s_raw).dropna()
            # Only allocate to coins with a finite score on sig_dt
            if len(s_row) >= 2 * top_k:
                eff_k = min(int(top_k), len(s_row) // 2)
                pairs: list[tuple[str, float]] = [
                    (str(k), float(v)) for k, v in zip(s_row.index, s_row.to_numpy(dtype=np.float64), strict=True)
                ]
                pairs.sort(key=lambda kv: (kv[1], kv[0]))
                shorts = [k for k, _ in pairs[:eff_k]]
                longs = [k for k, _ in pairs[-eff_k:]]
                target_w = pd.Series(0.0, index=common_coins)
                target_w.loc[longs] = 0.5 / float(eff_k)
                target_w.loc[shorts] = -0.5 / float(eff_k)
                days_since_rebal = 0

        turnover = float((target_w - prev_w).abs().sum())
        cost = turnover * (float(fee_bps_one_way) * 1e-4)
        pnl = float((target_w * day_r).sum())
        if fund is not None:
            # Longs pay positive funding, shorts receive positive funding
            pnl -= float((target_w * fund.iloc[idx]).sum())
        net_r = pnl - cost

        port_rets.append(net_r)
        port_dates.append(dt)
        total_turnover += turnover
        prev_w = target_w
        days_since_rebal += 1

    avg_turnover = total_turnover / max(1, len(port_rets))
    return pd.Series(port_rets, index=pd.DatetimeIndex(port_dates), name="mm_ls_ret"), avg_turnover


def _load_top22_daily(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    close_wide = df.pivot_table(index="date", columns="coin", values="close", aggfunc="last").sort_index()
    rets_wide = close_wide.pct_change(fill_method=None)
    btc_ret = rets_wide["BTC"] if "BTC" in rets_wide.columns else pd.Series(dtype=np.float64)
    return rets_wide, btc_ret


def _load_cached_hypercore_panel(
    hc_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.Series]:
    candles_by_coin: dict[str, pd.DataFrame] = {}
    funding_by_coin: dict[str, pd.DataFrame] = {}

    c_dir = hc_dir / "candles"
    f_dir = hc_dir / "funding"
    if c_dir.is_dir():
        for p in sorted(c_dir.glob("*.parquet")):
            try:
                candles_by_coin[p.stem] = pd.read_parquet(p)
            except Exception as exc:
                note_degraded(__name__, f"read_candle_cache_{p.stem}", exc)
    if f_dir.is_dir():
        for p in sorted(f_dir.glob("*.parquet")):
            try:
                funding_by_coin[p.stem] = pd.read_parquet(p)
            except Exception as exc:
                note_degraded(__name__, f"read_funding_cache_{p.stem}", exc)

    close_cols: dict[str, pd.Series] = {}
    for coin, c_df in candles_by_coin.items():
        if c_df.empty:
            continue
        tmp = c_df[["open_ms", "close"]].copy()
        tmp["date"] = pd.to_datetime(tmp["open_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        close_cols[coin] = tmp.sort_values("open_ms").groupby("date")["close"].last()

    fund_cols: dict[str, pd.Series] = {}
    for coin, f_df in funding_by_coin.items():
        if f_df.empty:
            continue
        tmp = f_df[["ts_ms", "funding_rate"]].copy()
        tmp["date"] = pd.to_datetime(tmp["ts_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        fund_cols[coin] = tmp.groupby("date")["funding_rate"].sum()

    rets_wide = pd.DataFrame(close_cols).sort_index().pct_change(fill_method=None) if close_cols else pd.DataFrame()
    fund_wide = pd.DataFrame(fund_cols).sort_index() if fund_cols else pd.DataFrame()
    btc_ret = rets_wide["BTC"] if "BTC" in rets_wide.columns else pd.Series(dtype=np.float64)
    return candles_by_coin, funding_by_coin, rets_wide, fund_wide, btc_ret


def _verdict(net_apr_taker: float | None, sharpe_taker: float | None, max_corr_xs: float | None) -> str:
    if net_apr_taker is None or sharpe_taker is None:
        return "Drop (insufficient data)"
    corr_ok = max_corr_xs is None or abs(max_corr_xs) < 0.25
    if sharpe_taker >= 1.2 and net_apr_taker >= 15.0 and corr_ok:
        return "Keep (Challenger sleeve candidate)"
    if sharpe_taker >= 0.5 and corr_ok:
        return "Refine (monitor post-Challenger)"
    return "Drop"


def run_meta_model_fund_study(
    cfg: CrowdCentConfig,
    *,
    top22_path: Path = DEFAULT_TOP22_PATH,
    fee_tiers_bps: tuple[float, ...] = DEFAULT_FEE_TIERS_BPS,
) -> dict[str, Any]:
    """Run Stage 0 fund-fit study of CrowdCent ``meta_model.parquet`` vs live XS proxies."""
    meta_path = cfg.cache_dir / "meta_model.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; run benchmark first.")

    mm = pd.read_parquet(meta_path)
    mm["date"] = pd.to_datetime(mm["release_date"]).dt.tz_localize(None).dt.normalize()
    scores_10d = mm.pivot_table(index="date", columns="id", values="pred_10d", aggfunc="last").sort_index()
    scores_30d = mm.pivot_table(index="date", columns="id", values="pred_30d", aggfunc="last").sort_index()

    decision_matrix: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "meta_date_min": str(mm["date"].min().date()),
        "meta_date_max": str(mm["date"].max().date()),
        "meta_n_coins": int(mm["id"].nunique()),
        "universe_a_top22": {},
        "universe_b_hypercore": {},
        "live_xs_correlations": {},
        "decision_matrix": decision_matrix,
    }

    # Universe A: Liquid Top-22 (15m overlap with Binance 1d cache)
    if top22_path.is_file():
        rets_22, btc_22 = _load_top22_daily(top22_path)
        for label, sc, reb_d in (("pred_10d_10d", scores_10d, 10), ("pred_30d_30d", scores_30d, 30)):
            tiers: dict[str, Any] = {}
            corr_btc: float | None = None
            for fee in fee_tiers_bps:
                r_ser, to = simulate_rebalanced_ls_portfolio(
                    sc,
                    rets_22,
                    rebalance_days=reb_d,
                    top_k=5,
                    fee_bps_one_way=fee,
                )
                tiers[f"{fee:.1f}bps"] = _series_stats(r_ser, to)
                if corr_btc is None and not r_ser.empty:
                    corr_btc = _safe_corr(r_ser, btc_22)
            report["universe_a_top22"][label] = {"corr_btc": corr_btc, "fee_tiers": tiers}
            taker_st = tiers.get("5.0bps", {})
            decision_matrix.append(
                {
                    "class": "CrowdCent Meta-Model (Top-22)",
                    "hypothesis": f"{label} K=5 L/S",
                    "fee_horizon": f"5 bps / {reb_d}d",
                    "net_apr_pct": taker_st.get("net_apr_pct"),
                    "sharpe": taker_st.get("sharpe"),
                    "max_dd_pct": taker_st.get("max_dd_pct"),
                    "turnover_daily": taker_st.get("turnover_daily"),
                    "corr_btc": corr_btc,
                    "corr_live_xs": None,
                    "verdict": _verdict(taker_st.get("net_apr_pct"), taker_st.get("sharpe"), None),
                }
            )

    # Universe B: Expanded HyperCore ~165 coins with realized funding + live XS factor correlations
    candles_hc, funding_hc, rets_hc, fund_hc, btc_hc = _load_cached_hypercore_panel(cfg.hypercore_cache_dir)
    if not rets_hc.empty:
        common_dates = sorted(set(scores_10d.index) & set(rets_hc.index))
        xs_ret_series: dict[str, pd.Series] = {}
        if len(common_dates) >= 45:
            # Reconstruct live XS factor proxies (NFRC+VR, CLV, US_Session) on the exact same HyperCore panel
            coins_hc = sorted(rets_hc.columns)
            eval_dates = [d for d in common_dates if d >= pd.Timestamp(common_dates[0]) + pd.Timedelta(days=31)]
            if len(eval_dates) >= 20:
                feat_panel = build_hypercore_feature_panel(
                    coins_hc,
                    eval_dates,
                    cfg=cfg,
                    candles_by_coin=candles_hc,
                    funding_by_coin=funding_hc,
                    normalize=True,
                )
                if not feat_panel.empty:
                    feat_panel["xs_fvr"] = 0.5 * feat_panel["hl_nfrc_30d"] + 0.5 * feat_panel["hl_vr_14d"]
                    for xs_name, col in (
                        ("xs_funding_vr_proxy", "xs_fvr"),
                        ("xs_clv_proxy", "hl_clv_14d"),
                        ("xs_us_session_proxy", "hl_us_session_14d"),
                    ):
                        sc_xs = feat_panel.pivot_table(index="date", columns="id", values=col, aggfunc="last")
                        r_xs, _ = simulate_rebalanced_ls_portfolio(
                            sc_xs,
                            rets_hc,
                            funding_daily_wide=fund_hc,
                            rebalance_days=1,
                            top_k=10,
                            fee_bps_one_way=1.5,
                        )
                        xs_ret_series[xs_name] = r_xs

        for label, sc, reb_d, k_val in (
            ("pred_10d_10d_k10", scores_10d, 10, 10),
            ("pred_10d_10d_k20", scores_10d, 10, 20),
            ("pred_30d_30d_k10", scores_30d, 30, 10),
            ("pred_30d_30d_k20", scores_30d, 30, 20),
        ):
            tiers_hc: dict[str, Any] = {}
            corr_btc_hc: float | None = None
            corrs_xs: dict[str, float | None] = {}
            for fee in fee_tiers_bps:
                r_ser, to = simulate_rebalanced_ls_portfolio(
                    sc,
                    rets_hc,
                    funding_daily_wide=fund_hc,
                    rebalance_days=reb_d,
                    top_k=k_val,
                    fee_bps_one_way=fee,
                )
                tiers_hc[f"{fee:.1f}bps"] = _series_stats(r_ser, to)
                if corr_btc_hc is None and not r_ser.empty:
                    corr_btc_hc = _safe_corr(r_ser, btc_hc)
                    for xs_name, xs_r in xs_ret_series.items():
                        corrs_xs[xs_name] = _safe_corr(r_ser, xs_r)
            report["universe_b_hypercore"][label] = {"corr_btc": corr_btc_hc, "fee_tiers": tiers_hc}
            report["live_xs_correlations"][label] = corrs_xs
            max_abs_xs = max((abs(v) for v in corrs_xs.values() if v is not None), default=None)
            taker_st = tiers_hc.get("5.0bps", {})
            decision_matrix.append(
                {
                    "class": "CrowdCent Meta-Model (HL~165)",
                    "hypothesis": f"{label} L/S",
                    "fee_horizon": f"5 bps / {reb_d}d",
                    "net_apr_pct": taker_st.get("net_apr_pct"),
                    "sharpe": taker_st.get("sharpe"),
                    "max_dd_pct": taker_st.get("max_dd_pct"),
                    "turnover_daily": taker_st.get("turnover_daily"),
                    "corr_btc": corr_btc_hc,
                    "corr_live_xs": max_abs_xs,
                    "verdict": _verdict(taker_st.get("net_apr_pct"), taker_st.get("sharpe"), max_abs_xs),
                }
            )

    write_json_atomic(cfg.cache_dir / "fund_study_report.json", report)
    return report
