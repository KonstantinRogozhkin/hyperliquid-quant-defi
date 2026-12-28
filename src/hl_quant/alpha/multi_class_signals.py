"""Pure, strictly causal signal kernels for the 4 orthogonal Multi-Class Alpha Hunt survivors.

All signals are designed for 0% live-capital forward-paper observation until they accumulate
out-of-sample live track records that pass the Autopilot Promotion Gate:

  1. ``c3_btc_resid_mr`` (Class C — HyperCore 1h >= $1M/d, 24h hold):
     Rolling 72h BTC-beta residualized 24h mean-reversion (Stage 1: +72.9% APR, Sh +2.43,
     10bps Sh +1.49, |r vs V5| = 0.104, LOCO_min +2.04, top=ACE 21%, DSR=0.815).
  2. ``c2_inst_vs_upbit`` (Class C — 5-year multi-venue spot flow, 48h hold):
     Institutional fiat spot volume z-score (Coinbase + Kraken) minus retail spot z-score
     (Upbit) (Stage 1: 1,816d, +16.6% APR, Sh +1.08, 10bps Sh +0.59, |r vs V5| = 0.013).
  3. ``d2_uw_callimb_fade_alts_btc`` (Class D/C — Options spillover, 48h hold):
     Fade extreme Unusual Whales crypto-equity (MSTR/COIN/MARA/RIOT/HOOD/CLSK/IREN)
     call-minus-put volume imbalance z-score into Alts-vs-BTC (Stage 1: 812d, +19.0% APR,
     Sh +1.60, 10bps Sh +1.42, |r vs V5| = 0.006).
  4. ``e2_hip3_opt_cp_imbalance`` (Class E — HIP-3 XYZ tokenized equity perps, 5d hold):
     Cross-sectional options call-put volume imbalance z-score lagged +1d on HIP-3 XYZ
     equity perps (Stage 1: 401d, +13.8% APR, Sh +1.46, 10bps Sh +1.18, |r vs V5| = 0.034).

Zero external network I/O, zero lookahead (every transform uses only past/current bars).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "CRYPTO_EQUITY_PROXIES",
    "compute_c2_inst_vs_upbit_scores",
    "compute_c3_btc_resid_mr_scores",
    "compute_d2_uw_callimb_fade_position",
    "compute_e2_hip3_opt_cp_scores",
    "compute_regime_short_scale",
    "compute_short_only_weak_alts_weights",
    "normalize_dollar_neutral_weights",
]

CRYPTO_EQUITY_PROXIES: tuple[str, ...] = ("MSTR", "COIN", "MARA", "RIOT", "HOOD", "CLSK", "IREN")


def _rolling_zscore(df: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    mu = df.rolling(window, min_periods=min_periods).mean()
    sd = df.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return (df - mu) / sd


def compute_c3_btc_resid_mr_scores(
    close_1h: pd.DataFrame,
    dollar_vol_1h: pd.DataFrame,
    *,
    beta_window_hours: int = 72,
    rev_window_hours: int = 24,
    min_daily_vol_usd: float = 1_000_000.0,
    week_bars: int = 168,
) -> pd.DataFrame:
    """Compute strictly causal BTC-beta residualized short-horizon mean-reversion scores.

    Higher score means stronger long preference (negative residual return over ``rev_window_hours``).
    Coins below ``min_daily_vol_usd`` trailing 7d average daily volume are masked to ``NaN``;
    ``week_bars`` is the number of bars in these 7 days (168 for 1h bars, 42 for 4h bars).
    """
    if close_1h.empty or "BTC" not in close_1h.columns:
        return pd.DataFrame(np.nan, index=close_1h.index, columns=close_1h.columns)

    ret = close_1h.pct_change().replace([np.inf, -np.inf], np.nan)
    btc_ret = ret["BTC"].fillna(0.0)
    min_p = max(12, beta_window_hours // 3)
    b_var = btc_ret.rolling(beta_window_hours, min_periods=min_p).var().replace(0.0, np.nan)
    cov = (
        ret.mul(btc_ret, axis=0).rolling(beta_window_hours, min_periods=min_p).mean()
        - ret.rolling(beta_window_hours, min_periods=min_p).mean().mul(
            btc_ret.rolling(beta_window_hours, min_periods=min_p).mean(), axis=0
        )
    )
    beta = cov.div(b_var, axis=0).clip(-2.0, 4.0).fillna(1.0)
    btc_move = close_1h["BTC"].pct_change(rev_window_hours)
    resid = close_1h.pct_change(rev_window_hours) - beta.mul(btc_move, axis=0)

    dvol_7d = dollar_vol_1h.reindex_like(close_1h).rolling(week_bars, min_periods=week_bars // 7).sum() / 7.0
    liq_mask = dvol_7d >= float(min_daily_vol_usd)
    return (-resid).where(liq_mask)


def compute_c2_inst_vs_upbit_scores(
    coinbase_qvol: pd.DataFrame,
    kraken_qvol: pd.DataFrame,
    upbit_qvol: pd.DataFrame,
    *,
    z_window_days: int = 30,
) -> pd.DataFrame:
    """Compute institutional fiat (Coinbase+Kraken) minus retail (Upbit) volume-surge divergence."""
    inst = coinbase_qvol.fillna(0.0) + kraken_qvol.reindex_like(coinbase_qvol).fillna(0.0)
    upbit = upbit_qvol.reindex_like(coinbase_qvol).fillna(0.0)
    min_p = max(5, z_window_days // 3)
    inst_z = _rolling_zscore(inst, z_window_days, min_p)
    upbit_z = _rolling_zscore(upbit, z_window_days, min_p)
    return inst_z - upbit_z


def compute_d2_uw_callimb_fade_position(
    call_volume: pd.Series,
    put_volume: pd.Series,
    *,
    z_window_days: int = 30,
    target_gross: float = 0.50,
    scale_slope: float = 0.70,
    rebalance_days: int = 2,
    lag_days: int = 1,
) -> pd.Series:
    """Compute lagged position in Alts-vs-BTC fading extreme crypto-equity call euphoria.

    The returned series is shifted by ``lag_days`` (by default strictly causal: uses only prior-close options volume).
    A caller that already passes closed days only takes the last one with ``lag_days=0``.
    """
    denom = (call_volume + put_volume).replace(0.0, np.nan)
    imb = ((call_volume - put_volume) / denom).fillna(0.0)
    min_p = max(5, z_window_days // 3)
    mu = imb.rolling(z_window_days, min_periods=min_p).mean()
    sd = imb.rolling(z_window_days, min_periods=min_p).std().replace(0.0, np.nan)
    z = ((imb - mu) / sd).fillna(0.0)

    raw_pos = np.tanh(-z * float(scale_slope)) * float(target_gross)
    pos = pd.Series(raw_pos, index=call_volume.index, dtype="float64")
    if rebalance_days > 1 and len(pos) > 0:
        keep = (np.arange(len(pos)) % int(rebalance_days)) == 0
        pos = pos.where(keep).ffill().fillna(0.0)
    return pos.shift(lag_days).fillna(0.0)


def compute_e2_hip3_opt_cp_scores(
    call_volume_panel: pd.DataFrame,
    put_volume_panel: pd.DataFrame,
    *,
    z_window_days: int = 30,
) -> pd.DataFrame:
    """Compute +1d lagged cross-sectional options call/put imbalance z-scores for HIP-3 equity perps."""
    denom = (call_volume_panel + put_volume_panel.reindex_like(call_volume_panel)).replace(0.0, np.nan)
    cp_imb = ((call_volume_panel - put_volume_panel.reindex_like(call_volume_panel)) / denom).shift(1)
    min_p = max(5, z_window_days // 3)
    return _rolling_zscore(cp_imb, z_window_days, min_p)


def normalize_dollar_neutral_weights(
    score_row: pd.Series,
    *,
    top_k: int | None = None,
    max_weight: float = 0.15,
    target_gross: float = 1.0,
) -> pd.Series:
    """Convert one cross-sectional score row into dollar-neutral capped portfolio weights."""
    out = pd.Series(0.0, index=score_row.index, dtype="float64")
    vals = pd.to_numeric(score_row, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n_v = len(vals)
    if n_v < 4 or target_gross <= 0.0:
        return out

    arr = vals.to_numpy(dtype=np.float64)
    w_arr = np.zeros(n_v, dtype=np.float64)
    if top_k is not None and top_k > 0:
        k = min(int(top_k), n_v // 2)
        if k < 1:
            return out
        order = np.argsort(arr)
        w_arr[order[-k:]] = (target_gross * 0.5) / k
        w_arr[order[:k]] = -(target_gross * 0.5) / k
    else:
        order = np.argsort(np.argsort(arr)).astype(np.float64)
        rk = (order + 0.5) / n_v - 0.5
        gross = float(np.sum(np.abs(rk)))
        if gross <= 1e-12:
            return out
        w_arr = rk * (target_gross / gross)

    if max_weight > 0.0 and max_weight < target_gross * 0.5:
        for _ in range(5):
            w_arr = np.clip(w_arr, -max_weight, max_weight)
            pos = w_arr > 0
            neg = w_arr < 0
            ps = float(w_arr[pos].sum())
            ns = float(-w_arr[neg].sum())
            if ps > 1e-12 and ns > 1e-12:
                half = min(ps, ns, target_gross * 0.5)
                w_arr[pos] *= half / ps
                w_arr[neg] *= half / ns

    out.loc[vals.index] = w_arr
    return out


def compute_regime_short_scale(
    regime_df: pd.DataFrame | None,
    as_of_day: pd.Timestamp,
    *,
    base_gross: float = 0.80,
    min_gross: float = 0.50,
    max_gross: float = 1.00,
) -> float:
    """Strictly causal gross-short exposure scaler derived from live or indexed regime data.

    Accepts either:
    - a DataFrame indexed by UTC ``DatetimeIndex`` (the schema returned by
      ``build_live_regime_panel``, whose row at day ``t`` already uses ``shift(1)``
      completed data up to ``t - 1``), or
    - a DataFrame with an explicit ``day`` column (filtered strictly to ``day < as_of_day``).
    """
    if regime_df is None or regime_df.empty:
        return float(base_gross)
    cutoff = pd.Timestamp(as_of_day)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    else:
        cutoff = cutoff.tz_convert("UTC")
    cutoff = cutoff.floor("D")

    if "day" in regime_df.columns:
        sub = regime_df.copy()
        sub["day"] = pd.to_datetime(sub["day"], utc=True, errors="coerce").dt.floor("D")
        sub = sub.dropna(subset=["day"])
        sub = sub[sub["day"] < cutoff].sort_values("day")
    elif isinstance(regime_df.index, pd.DatetimeIndex):
        idx = pd.to_datetime(regime_df.index, utc=True, errors="coerce").floor("D")
        sub = regime_df.copy()
        sub.index = idx
        sub = sub.loc[sub.index.notna() & (sub.index <= cutoff)].sort_index()
    else:
        return float(base_gross)

    if sub.empty:
        return float(base_gross)
    last = sub.iloc[-1]
    phase = str(last.get("phase_hyst3") or last.get("phase") or "").upper()
    if any(tok in phase for tok in ("CRISIS", "STRESS", "RISK_OFF", "CRASH", "BEAR", "PANIC")):
        return float(max_gross)
    if "CHOP" in phase:
        return float(base_gross)
    if any(tok in phase for tok in ("CALM", "RISK_ON", "BULL", "GOLDILOCKS", "ROTATION")):
        return float(min_gross)
    for z_col in ("dvol_z", "btc_dvol_z60", "skew_z60"):
        val = last.get(z_col)
        if val is not None and np.isfinite(float(val)):
            z = float(np.clip(float(val), -2.0, 2.0))
            frac = (z + 2.0) / 4.0
            return float(min_gross + frac * (max_gross - min_gross))
    return float(base_gross)


def compute_short_only_weak_alts_weights(
    close_4h: pd.DataFrame,
    qvol_4h: pd.DataFrame,
    funding_hourly: pd.Series,
    *,
    min_daily_vol_usd: float = 1_000_000.0,
    min_funding_hourly: float = -3e-5,
    max_24h_pump: float = 0.20,
    max_vol_quantile: float = 0.90,
    top_k: int = 15,
    min_k: int = 5,
    max_weight: float = 0.08,
    target_gross_short: float = 0.80,
    exclude_coins: tuple[str, ...] = ("BTC", "ETH", "USDC", "USDT"),
) -> pd.Series:
    """Compute strictly negative inverse-vol weights for an anti-squeeze short-only weak-alts basket.

    Expects ``close_4h`` and ``qvol_4h`` to contain ONLY closed 4h bars prior to the rebalance cutoff.
    """
    if close_4h.empty or len(close_4h) < 43 or "BTC" not in close_4h.columns or target_gross_short <= 0.0:
        return pd.Series(dtype="float64")

    ret_1bar = close_4h.pct_change().replace([np.inf, -np.inf], np.nan)
    rv_7d = ret_1bar.iloc[-42:].std().replace(0.0, np.nan)
    ret_7d = close_4h.iloc[-1] / close_4h.iloc[-43] - 1.0
    ret_24h = close_4h.iloc[-1] / close_4h.iloc[-7] - 1.0
    btc_24h_raw = ret_24h.get("BTC", 0.0)
    btc_24h = float(btc_24h_raw) if np.isfinite(btc_24h_raw) else 0.0
    resid_24h = ret_24h - btc_24h
    daily_vol = qvol_4h.reindex_like(close_4h).fillna(0.0).iloc[-42:].sum() / 7.0
    mom7 = ret_7d / rv_7d

    f_aligned = funding_hourly.reindex(close_4h.columns).astype("float64").fillna(0.0)
    excl = set(exclude_coins)
    df = pd.DataFrame(
        {
            "daily_vol": daily_vol,
            "rv_7d": rv_7d,
            "ret_24h": ret_24h,
            "resid_24h": resid_24h,
            "mom7": mom7,
            "f_h": f_aligned,
        }
    )
    keep_cols = [c for c in df.index if str(c) not in excl]
    if not keep_cols:
        return pd.Series(dtype="float64")
    df = df.loc[keep_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=["daily_vol", "rv_7d", "ret_24h", "mom7"])
    df = df[
        (df["daily_vol"] >= float(min_daily_vol_usd))
        & (df["f_h"] >= float(min_funding_hourly))
        & (df["ret_24h"] <= float(max_24h_pump))
    ]
    if len(df) < int(min_k):
        return pd.Series(dtype="float64")
    vol_cap = float(df["rv_7d"].quantile(float(max_vol_quantile)))
    df = df[df["rv_7d"] <= vol_cap]
    if len(df) < int(min_k):
        return pd.Series(dtype="float64")

    score = (
        0.40 * (-df["mom7"]).rank(pct=True)
        + 0.30 * df["resid_24h"].rank(pct=True)
        + 0.30 * df["f_h"].rank(pct=True)
    )
    chosen = score.nlargest(min(int(top_k), len(df))).index
    inv_vol = 1.0 / df.loc[chosen, "rv_7d"].clip(lower=1e-4, upper=0.25)
    gross = min(float(target_gross_short), len(chosen) * float(max_weight))
    capped = np.zeros(len(chosen), dtype=np.float64)
    raw = inv_vol.to_numpy(dtype=np.float64)
    rem = gross
    free = np.ones(len(chosen), dtype=bool)
    while free.any() and rem > 1e-12:
        share = (raw[free] / float(raw[free].sum())) * rem
        over = share > float(max_weight)
        if not over.any():
            capped[free] = share
            break
        free_idx = np.flatnonzero(free)
        hit = free_idx[over]
        capped[hit] = float(max_weight)
        rem -= float(len(hit)) * float(max_weight)
        free[hit] = False
    w = pd.Series(capped, index=chosen, dtype="float64")
    return (-w).astype("float64")
