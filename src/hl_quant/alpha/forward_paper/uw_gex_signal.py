"""Causal target-weight generator for ``UW_gex_beta_tilt_24h`` (0% capital forward paper).

Replicates the validated Track 1 signal (``1B_top22_beta_tilt_gex_g50``):
- Strictly lagged (``lag=1``) cross-ticker median dealer gamma z-score (``cp_gex_z``)
  across the 10 crypto-proxy US equities, smoothed with 3d EMA and clipped to ``[-1, 1]``.
- Strictly lagged (``shift(1)``) rolling 60-day BTC beta (min 30 obs) across liquid
  non-BTC/non-ETH alts in ``perp_daily``.
- Dollar-neutral long top-``k_leg`` high-beta vs short bottom-``k_leg`` low-beta scaled
  by ``cp_gex_ema3`` at ``gross_target=0.50``, capped at ``max_weight=0.10``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hl_quant.common.num import as_float
from hl_quant.data.uw_feed import compute_cp_gex_series


def compute_uw_gex_beta_tilt_weights(
    perp_daily: pd.DataFrame,
    greek_df: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    min_coins: int = 10,
    gross_target: float = 0.50,
    max_weight: float = 0.10,
    beta_window: int = 60,
    beta_min_periods: int = 30,
    k_leg: int = 5,
    lag_days: int = 1,
    ffill_limit: int = 4,
) -> dict[str, float]:
    """Compute strictly causal dollar-neutral beta-tilt weights as of ``as_of_utc``."""
    if perp_daily.empty or greek_df.empty:
        return {}
    as_of = pd.Timestamp(as_of_utc)
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    else:
        as_of = as_of.tz_convert("UTC")
    as_of_day = as_of.floor("D")

    # 1. Causal cp_gex_ema3 as of as_of_day (no future rows, max 4d weekend ffill).
    gex_panel = compute_cp_gex_series(
        greek_df,
        as_of_utc=as_of_day,
        lag_days=lag_days,
        ffill_limit=ffill_limit,
    )
    if gex_panel.empty or as_of_day not in gex_panel.index:
        return {}
    s_val = as_float(gex_panel.loc[as_of_day, "cp_gex_ema3"], float("nan"))
    if not math.isfinite(s_val):
        return {}
    s_val_f = max(-1.0, min(1.0, s_val))

    # 2. Causal completed-day close matrix (< as_of_day strictly excludes in-progress bar).
    pdf = perp_daily.copy()
    if "day" not in pdf.columns or "coin" not in pdf.columns or "close" not in pdf.columns:
        return {}
    pdf["day"] = pd.to_datetime(pdf["day"], utc=True).dt.floor("D")
    pdf = pdf[pdf["day"] < as_of_day]
    if pdf.empty:
        return {}
    close = pdf.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    if "BTC" not in close.columns:
        return {}
    ret_df = close.pct_change()
    btc_ret = ret_df["BTC"]
    btc_var = btc_ret.rolling(beta_window, min_periods=beta_min_periods).var().replace(0.0, np.nan)
    alt_cols = [c for c in ret_df.columns if c not in ("BTC", "ETH")]
    if len(alt_cols) < max(int(min_coins), 2 * int(k_leg)):
        return {}

    betas: dict[str, float] = {}
    for coin in alt_cols:
        cov = ret_df[coin].rolling(beta_window, min_periods=beta_min_periods).cov(btc_ret)
        b_last = (cov / btc_var).iloc[-1]
        if np.isfinite(b_last):
            betas[str(coin)] = float(b_last)

    if len(betas) < max(int(min_coins), 2 * int(k_leg)):
        return {}

    beta_s = pd.Series(betas).sort_values(ascending=False)
    k = max(1, int(k_leg))
    hi = list(beta_s.index[:k])
    lo = list(beta_s.index[-k:])
    raw_leg_w = (float(gross_target) / 2.0) / k
    leg_w = min(abs(raw_leg_w * s_val_f), float(max_weight))
    sign = 1.0 if s_val_f >= 0.0 else -1.0
    if leg_w < 1e-9:
        return {}

    weights: dict[str, float] = {}
    for coin in hi:
        weights[coin] = round(sign * leg_w, 6)
    for coin in lo:
        weights[coin] = round(-sign * leg_w, 6)
    return weights
