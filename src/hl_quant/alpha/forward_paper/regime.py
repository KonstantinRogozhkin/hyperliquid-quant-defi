"""Strictly causal 4-phase multi-market regime classifier for live forward-paper tracking.

Every feature used on UTC day ``t`` is computed strictly from completed data up to ``t - 1``
via explicit ``shift(1)``:
- ``P1_CALM_TREND``: low volatility / positive VRP / calm trend
- ``P2_HIGHVOL_CHOP``: elevated vol / inverted VIX term structure / range-bound chop
- ``P3_MACRO_CRISIS``: equity drawdown / VIX spike / risk-off shock
- ``P4_SPEC_ROTATION``: crypto breadth expansion & BTC uptrend
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

PHASE_LABELS: tuple[str, ...] = (
    "P1_CALM_TREND",
    "P2_HIGHVOL_CHOP",
    "P3_MACRO_CRISIS",
    "P4_SPEC_ROTATION",
)


def hysteresis_phase(phase_series: pd.Series, confirm_days: int = 3) -> pd.Series:
    """Strictly causal N-day confirmation filter that suppresses noisy 1-day phase flips."""
    if phase_series.empty or confirm_days <= 1:
        return phase_series.copy()
    vals = phase_series.to_numpy(dtype=object)
    out = vals.copy()
    cur = vals[0]
    pending: object = None
    streak = 0
    for i in range(len(vals)):
        v = vals[i]
        if v == cur:
            pending = None
            streak = 0
        else:
            if v == pending:
                streak += 1
            else:
                pending = v
                streak = 1
            if streak >= confirm_days:
                cur = pending
                pending = None
                streak = 0
        out[i] = cur
    return pd.Series(out, index=phase_series.index, dtype=object)


def _extract_yf_series(yf_daily: pd.DataFrame, ticker: str) -> pd.Series:
    if yf_daily.empty or not {"day", "ticker", "close"}.issubset(yf_daily.columns):
        return pd.Series(dtype=float)
    sub = yf_daily[yf_daily["ticker"] == ticker]
    if sub.empty:
        return pd.Series(dtype=float)
    days = pd.to_datetime(sub["day"], utc=True, errors="coerce").dt.floor("D")
    vals = pd.to_numeric(sub["close"], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=float), index=days, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def build_live_regime_panel(
    yf_daily: pd.DataFrame,
    perp_daily: pd.DataFrame,
    dvol_daily: pd.DataFrame | None,
    *,
    as_of_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Build strictly causal daily UTC regime features plus ``phase`` and ``phase_hyst3``."""
    as_of = pd.Timestamp(as_of_utc)
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    else:
        as_of = as_of.tz_convert("UTC")
    cutoff_day = as_of.floor("D")

    vix = _extract_yf_series(yf_daily, "^VIX")
    vix3m = _extract_yf_series(yf_daily, "^VIX3M")
    vix9d = _extract_yf_series(yf_daily, "^VIX9D")
    spy = _extract_yf_series(yf_daily, "SPY")

    crypto_close = pd.DataFrame()
    if not perp_daily.empty and {"day", "coin", "close"}.issubset(perp_daily.columns):
        pc = perp_daily.copy()
        pc["day"] = pd.to_datetime(pc["day"], utc=True, errors="coerce").dt.floor("D")
        pc = pc.dropna(subset=["day"])
        pc = pc[pc["day"] < cutoff_day]
        if not pc.empty:
            crypto_close = (
                pc.pivot_table(index="day", columns="coin", values="close", aggfunc="last")
                .sort_index()
                .astype(float)
            )

    dvol = pd.Series(dtype=float)
    if dvol_daily is not None and not dvol_daily.empty and {"day", "close"}.issubset(dvol_daily.columns):
        dv = dvol_daily.copy()
        if "currency" in dv.columns:
            dv = dv[dv["currency"].astype(str).str.upper() == "BTC"]
        if not dv.empty:
            days = pd.to_datetime(dv["day"], utc=True, errors="coerce").dt.floor("D")
            vals = pd.to_numeric(dv["close"], errors="coerce")
            dvol = pd.Series(vals.to_numpy(dtype=float), index=days, dtype=float).dropna()
            dvol = dvol[~dvol.index.duplicated(keep="last")].sort_index()
            dvol = dvol[dvol.index < cutoff_day]

    # Restrict Yahoo series to completed UTC days strictly before cutoff_day.
    vix = vix[vix.index < cutoff_day] if not vix.empty else vix
    vix3m = vix3m[vix3m.index < cutoff_day] if not vix3m.empty else vix3m
    vix9d = vix9d[vix9d.index < cutoff_day] if not vix9d.empty else vix9d
    spy = spy[spy.index < cutoff_day] if not spy.empty else spy

    starts: list[pd.Timestamp] = [s.index.min() for s in (vix, spy, dvol) if not s.empty]
    if not crypto_close.empty:
        starts.append(pd.Timestamp(crypto_close.index.min()))
    if not starts:
        return pd.DataFrame(columns=["phase", "phase_hyst3"])

    start_day = max(min(starts), cutoff_day - pd.Timedelta(days=400))
    idx = pd.date_range(start_day, cutoff_day, freq="D", tz="UTC")
    df = pd.DataFrame(index=idx)

    vix_r = vix.reindex(idx).ffill(limit=5)
    vix3m_r = vix3m.reindex(idx).ffill(limit=5)
    vix9d_r = vix9d.reindex(idx).ffill(limit=5)
    dvol_r = dvol.reindex(idx).ffill(limit=5)
    spy_r = spy.reindex(idx).ffill(limit=5)

    # Strictly causal shift(1): values at index day t use completed data <= t-1.
    df["vix"] = vix_r.shift(1)
    df["vix_ts"] = (vix_r / vix3m_r.replace(0.0, np.nan)).shift(1)
    df["vix_short_ts"] = (vix9d_r / vix_r.replace(0.0, np.nan)).shift(1)

    if not spy_r.dropna().empty:
        spy_peak60 = spy_r.rolling(60, min_periods=10).max()
        df["spy_dd_60d"] = (spy_r / spy_peak60 - 1.0).shift(1)
        df["spy_ret_20d"] = spy_r.pct_change(20, fill_method=None).shift(1)
    else:
        df["spy_dd_60d"] = np.nan
        df["spy_ret_20d"] = np.nan

    if not crypto_close.empty and "BTC" in crypto_close.columns:
        btc = crypto_close["BTC"].reindex(idx).ffill(limit=3)
        btc_log_r = pd.Series(np.log(btc.where(btc > 0.0)), index=idx, dtype=float).diff()
        rv21 = btc_log_r.rolling(21, min_periods=10).std(ddof=1) * math.sqrt(365.0) * 100.0
        df["btc_rv21"] = rv21.shift(1)
        df["dvol"] = dvol_r.shift(1)
        df["dvol_vrp"] = (dvol_r - rv21).shift(1)
        df["btc_trend_60d"] = (btc / btc.rolling(60, min_periods=20).mean() - 1.0).shift(1)
        cc_aligned = crypto_close.reindex(idx).ffill(limit=2)
        ret20 = cc_aligned.pct_change(20, fill_method=None)
        # Share of coins that have a 20d return: dropped coins stay in the cache as NaN and are not "falling".
        with_ret = ret20.notna().sum(axis=1).replace(0, np.nan)
        df["crypto_breadth_20d"] = ((ret20 > 0.0).sum(axis=1) / with_ret).shift(1)
    else:
        for col in ("btc_rv21", "dvol", "dvol_vrp", "btc_trend_60d", "crypto_breadth_20d"):
            df[col] = np.nan

    phase = pd.Series("P1_CALM_TREND", index=idx, dtype=object)

    is_spec = (df["crypto_breadth_20d"].fillna(0.0) >= 0.62) & (df["btc_trend_60d"].fillna(0.0) > 0.03)
    phase = phase.where(~is_spec, "P4_SPEC_ROTATION")

    is_chop = (
        (df["vix_ts"].fillna(0.9) >= 0.98)
        | (df["dvol_vrp"].fillna(5.0) < -5.0)
        | (df["btc_rv21"].fillna(40.0) > 75.0)
        | (df["vix"].fillna(16.0) >= 22.0)
    )
    phase = phase.where(~is_chop, "P2_HIGHVOL_CHOP")

    is_crisis = (
        (df["vix"].fillna(16.0) >= 28.0)
        | (df["vix_ts"].fillna(0.9) >= 1.05)
        | (df["spy_dd_60d"].fillna(0.0) <= -0.08)
    )
    phase = phase.where(~is_crisis, "P3_MACRO_CRISIS")

    df["phase"] = phase
    df["phase_hyst3"] = hysteresis_phase(phase, confirm_days=3)
    return df


def current_phase_summary(regime_df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Return ``(phase_hyst3, phase_raw)`` at the latest row of ``regime_df``."""
    if regime_df.empty:
        return None, None
    last = regime_df.iloc[-1]
    ph_h = str(last.get("phase_hyst3")) if pd.notna(last.get("phase_hyst3")) else None
    ph_r = str(last.get("phase")) if pd.notna(last.get("phase")) else None
    return ph_h, ph_r
