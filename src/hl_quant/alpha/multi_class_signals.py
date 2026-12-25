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
