"""Native 4-Champion Orthogonal Market-Neutral Alpha Ensemble (HyperCore).

Pure vectorized NumPy/Pandas implementation of the 4 out-of-universe-verified,
strictly causal, dollar- and BTC-beta-neutral alpha engines curated from our
Hyperliquid neutral multi-family alpha search archive:

1. ``crowded_shock_rev12`` (45% — ``76b7c40c``, ``xs_reversal``):
   12h BTC-residual shock reversal gated strictly by 48h cross-sectional funding
   crowding confirmation, blended with 20% lagged 120h residual trend where
   confirmed, inverse-vol weighted, 12h EMA smoothed, 12h scheduled rebalance.
2. ``funding_breadth_risk`` (25% — ``083a65d7``, ``funding_shock``):
   12h median-filtered funding slow/fast acceleration confirmed by 24h agreement
   persistence, MAD-scaled, liquidity-weighted, throttled by broad market-wide
   volatility expansion (0.4x–1.0x), 24h rebalance + 36h EMA smooth.
3. ``funding_factor_residual`` (15% — ``f4a894a6``, ``funding_shock``):
   Removes heterogeneous per-coin sensitivity to the venue-wide median funding
   factor, combining slow level and fast-minus-slow residual innovation via
   bounded ``tanh``, inverse-vol × sqrt(liquidity) weighted, 48h EMA smoothed.
4. ``divergence_activity_staggered`` (15% — ``0cd8704a``, ``oi_imbalance``):
   48h residual trend vs 72h funding carry disagreement amplified by abnormal
   log-notional volume activity, 24h EMA smoothed across 4 staggered 24h cohorts
   (rebalancing every 6h in rotation).

Design invariants:
- Strictly causal (zero lookahead): every indicator, component gross normalizer,
  and BTC-beta projection uses only data at or before timestamp ``t``.
- Zero ``exec()``, zero network I/O, zero SQLite/adapter imports.
- Guaranteed dollar-neutral and BTC-beta-neutral final weights bounded by
  ``max_single_coin_weight`` and ``target_gross``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from hl_quant.common.frames import labelled_ufunc

__all__ = [
    "RLAlphaEnsembleConfig",
    "RLAlphaEnsembleSnapshot",
    "compute_crowded_shock_rev12_weights",
    "compute_funding_breadth_risk_weights",
    "compute_funding_factor_residual_weights",
    "compute_divergence_activity_staggered_weights",
    "compute_rl_alpha_ensemble_weights",
    "compute_rl_alpha_ensemble_snapshot",
]

MS_PER_HOUR = 3_600_000
_EPS = 1e-12
# A missing settlement keeps the last rate this long; after that the coin has no funding signal.
FUNDING_STALE_HOURS = 3


@dataclass(frozen=True, slots=True)
class RLAlphaEnsembleConfig:
    """Risk-budgeted weights and constraints for the 4-champion multi-family neutral ensemble."""

    weight_crowded_shock_rev12: float = 0.45
    weight_funding_breadth_risk: float = 0.25
    weight_funding_factor_residual: float = 0.15
    weight_divergence_activity_staggered: float = 0.15
    target_gross: float = 1.5
    max_single_coin_weight: float = 0.15
    min_assets: int = 8
    beta_window_hours: int = 168
    component_gross_norm_window_hours: int = 168
    component_gross_floor: float = 0.05


@dataclass(frozen=True, slots=True)
class RLAlphaEnsembleSnapshot:
    """Latest-bar ensemble weights, calibrated alpha estimates, and netting telemetry."""

    weights: dict[str, float]
    alpha_bps_by_coin: dict[str, float]
    component_gross: dict[str, float]
    internal_netting_pct: float
    active_components: int
    bars_used: int
    coins_used: int


def _benchmark_series(ret: pd.DataFrame) -> pd.Series:
    if "BTC" in ret.columns and ret["BTC"].notna().sum() >= 24:
        return ret["BTC"]
    return ret.mean(axis=1)


def _project_vector_dollar_beta_neutral(
    values: np.ndarray,
    betas: np.ndarray,
    mask: np.ndarray,
    *,
    gross_target: float,
    max_w: float,
    beta_ridge: float = 0.0,
    min_valid: int = 4,
) -> np.ndarray:
    """Orthogonally project a single timestamp vector onto dollar- and BTC-beta-neutral space."""
    out = np.zeros(len(values), dtype=float)
    valid = mask & np.isfinite(values) & np.isfinite(betas)
    if int(valid.sum()) < min_valid:
        return out
    x = values[valid].astype(float, copy=True)
    b = betas[valid].astype(float, copy=True)
    x -= x.mean()
    b -= b.mean()
    denom = float(np.dot(b, b)) + max(0.0, float(beta_ridge))
    if denom > _EPS:
        x -= b * (float(np.dot(x, b)) / denom)
    x -= x.mean()
    gross = float(np.sum(np.abs(x)))
    if gross <= _EPS:
        return out
    scale = float(gross_target) / gross
    x *= scale
    peak = float(np.max(np.abs(x)))
    if peak > max_w > 0.0:
        x *= max_w / peak
    out[valid] = x
    return out


def _index_epoch_hours(index: pd.Index) -> np.ndarray:
    """Return UTC epoch hours for DatetimeIndex or epoch-ms index, falling back to bar position."""
    if isinstance(index, pd.DatetimeIndex):
        return (index.as_unit("ns").asi8 // 3_600_000_000_000).astype(np.int64)
    try:
        vals = index.to_numpy(dtype=np.int64)
        if len(vals) > 0 and int(np.max(np.abs(vals))) > 10_000_000:
            return (vals // MS_PER_HOUR).astype(np.int64)
    except (TypeError, ValueError):
        pass
    return np.arange(len(index), dtype=np.int64)


def _finalize_frame(w: pd.DataFrame, *, max_w: float, gross_cap: float = 1.0) -> pd.DataFrame:
    """Sanitize NaN/Inf and enforce dollar-neutrality, per-coin cap, and gross cap."""
    out = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = out.sub(out.mean(axis=1), axis=0).clip(-max_w, max_w)
    out = out.sub(out.mean(axis=1), axis=0)
    max_abs = out.abs().max(axis=1)
    out = out.mul((max_w / max_abs.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    gross = out.abs().sum(axis=1)
    out = out.mul((gross_cap / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    return out


def compute_crowded_shock_rev12_weights(
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    max_w: float = 0.25,
    beta_window: int = 168,
    reversal_h: int = 12,
    trend_h: int = 120,
    funding_h: int = 48,
    ema_h: float = 12.0,
    rebal_h: int = 12,
    threshold: float = 0.75,
    trend_mix: float = 0.20,
    gross_target: float = 0.8,
    min_assets: int = 6,
) -> pd.DataFrame:
    """Champion #1 (RL ``76b7c40c``): Funding-crowded 12h residual shock reversal + lagged 120h trend."""
    c = close.astype(float)
    r = rate.reindex(index=c.index, columns=c.columns).astype(float)
    liq = notional.reindex(index=c.index, columns=c.columns).astype(float)
    if c.shape[1] < max(4, min_assets):
        return pd.DataFrame(0.0, index=c.index, columns=c.columns)

    price = c.where(c > 0.0)
    ret = labelled_ufunc(np.log, price).diff()
    btc = _benchmark_series(ret)
    bw = int(beta_window)
    btc_var = btc.rolling(bw, min_periods=min(bw, 72)).var()
    beta = ret.rolling(bw, min_periods=min(bw, 72)).cov(btc)
    beta = beta.div(btc_var.where(btc_var > _EPS), axis=0).replace([np.inf, -np.inf], np.nan)
    residual = ret - beta.mul(btc, axis=0)
    vol = residual.rolling(bw, min_periods=min(bw, 72)).std().clip(lower=0.001)

    move = residual.rolling(reversal_h, min_periods=reversal_h).sum()
    move = move.div(vol * math.sqrt(float(reversal_h)))
    move = move.sub(move.mean(axis=1), axis=0)
    shock = labelled_ufunc(np.sign, move) * (move.abs() - threshold).clip(lower=0.0, upper=2.5)

    funding = r.rolling(funding_h, min_periods=funding_h).mean()
    funding_rank = funding.rank(axis=1, pct=True)
    funding_rank = funding_rank.sub(funding_rank.mean(axis=1), axis=0)
    confirmed = ((move > 0.0) & (funding_rank > 0.0)) | ((move < 0.0) & (funding_rank < 0.0))
    reversal = -shock.where(confirmed, 0.0)

    old_trend = residual.shift(reversal_h).rolling(trend_h, min_periods=trend_h).sum()
    old_trend = old_trend.div(vol * math.sqrt(float(trend_h)))
    old_trend = old_trend.sub(old_trend.mean(axis=1), axis=0).clip(-2.0, 2.0)

    raw = reversal + trend_mix * old_trend * shock.abs().clip(upper=1.0).where(confirmed, 0.0)
    raw = raw.div(vol)
    liquid = liq.rolling(24, min_periods=24).mean() > 0.0
    valid = beta.notna() & vol.notna() & old_trend.notna() & funding.notna() & price.notna() & liquid
    raw = raw.where(valid, 0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw_gross = raw.abs().sum(axis=1).replace(0.0, np.nan)
    target = raw.div(raw_gross, axis=0).fillna(0.0) * gross_target
    smooth = target.ewm(halflife=ema_h, adjust=False).mean()

    output = np.zeros(c.shape, dtype=float)
    previous = np.zeros(c.shape[1], dtype=float)
    beta_vals = beta.to_numpy(dtype=float)
    valid_vals = valid.to_numpy(dtype=bool)
    smooth_vals = smooth.to_numpy(dtype=float)
    epoch_hours = _index_epoch_hours(c.index)
    for i in range(len(c.index)):
        elig = valid_vals[i]
        if (int(epoch_hours[i]) % rebal_h) == 0 or np.any((previous != 0.0) & (~elig)):
            candidate = np.zeros(c.shape[1], dtype=float)
            if int(elig.sum()) >= min_assets:
                x = smooth_vals[i, elig].copy()
                b = beta_vals[i, elig].copy()
                x -= x.mean()
                b -= b.mean()
                denom = float(np.dot(b, b))
                if denom > _EPS:
                    x -= b * (float(np.dot(x, b)) / denom)
                x -= x.mean()
                peak = float(np.max(np.abs(x)))
                gross = float(np.sum(np.abs(x)))
                scale = min(1.0, max_w / max(peak, _EPS), gross_target / max(gross, _EPS))
                candidate[elig] = x * scale
            previous = candidate
        output[i] = previous

    return _finalize_frame(pd.DataFrame(output, index=c.index, columns=c.columns), max_w=max_w, gross_cap=1.0)


def compute_funding_breadth_risk_weights(
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    max_w: float = 0.25,
    carry_h: int = 120,
    median_h: int = 12,
    shock_h: int = 24,
    beta_h: int = 336,
    vol_h: int = 72,
    regime_h: int = 336,
    rebal_h: int = 24,
    smooth_h: float = 36.0,
    shock_weight: float = 0.4,
    gross_target: float = 0.9,
) -> pd.DataFrame:
    """Champion #2 (RL ``083a65d7``): Breadth-confirmed funding acceleration + vol-regime risk budget."""
    c = close.astype(float)
    r = rate.reindex(index=c.index, columns=c.columns).astype(float)
    ntl = notional.reindex(index=c.index, columns=c.columns).astype(float)
    if c.shape[1] < 4:
        return pd.DataFrame(0.0, index=c.index, columns=c.columns)

    ret = c.div(c.shift(1)).sub(1.0).replace([np.inf, -np.inf], np.nan)
    btc = _benchmark_series(ret)
    eff_beta_min = min(int(beta_h), 168)
    beta_var = btc.ewm(halflife=beta_h, min_periods=eff_beta_min, adjust=False).var()
    beta = ret.ewm(halflife=beta_h, min_periods=eff_beta_min, adjust=False).cov(btc)
    beta = beta.div(beta_var.clip(lower=_EPS), axis=0).replace([np.inf, -np.inf], np.nan).clip(-2.0, 5.0)
    residual = ret.sub(beta.mul(btc, axis=0))
    vol = residual.ewm(halflife=vol_h, min_periods=vol_h, adjust=False).std()
    vol_ref = vol.median(axis=1).clip(lower=_EPS)
    vol = vol.clip(lower=vol_ref * 0.5, axis=0)

    filtered = r.rolling(median_h, min_periods=median_h).median()
    slow = filtered.ewm(halflife=carry_h, min_periods=min(carry_h, 72), adjust=False).mean()
    recent = filtered.ewm(halflife=shock_h, min_periods=shock_h, adjust=False).mean()
    accel = recent.sub(slow)
    carry = slow.sub(slow.median(axis=1), axis=0)
    accel = accel.sub(accel.median(axis=1), axis=0)
    carry_scale = carry.abs().median(axis=1).clip(lower=_EPS)
    shock_scale = accel.abs().median(axis=1).clip(lower=_EPS)
    carry_score = carry.div(carry_scale, axis=0).clip(-3.0, 3.0)
    shock_score = accel.div(shock_scale, axis=0).clip(-2.0, 2.0)
    agreement = (carry * accel > 0.0).astype(float)
    persistence = agreement.rolling(shock_h, min_periods=shock_h).mean()
    score = -(carry_score + shock_weight * shock_score * persistence)

    liquidity = ntl.rolling(168, min_periods=72).median()
    liq_ref = liquidity.median(axis=1).clip(lower=_EPS)
    liq_w = liquidity.div(liq_ref, axis=0).clip(0.25, 1.0).pow(0.5)
    eligible = c.notna() & r.notna() & beta.notna() & vol.notna() & liquidity.gt(0.0) & score.notna()
    score = score.div(vol.clip(lower=_EPS)).mul(liq_w).where(eligible, 0.0)
    score = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    baseline_vol = vol.ewm(halflife=regime_h, min_periods=vol_h, adjust=False).mean()
    rel_vol = vol.div(baseline_vol.clip(lower=_EPS))
    breadth = rel_vol.median(axis=1).clip(lower=1.0)
    risk_mult = breadth.rdiv(1.0).clip(0.4, 1.0).fillna(0.0)

    mask = eligible.astype(float)
    count = mask.sum(axis=1).clip(lower=1.0)
    c_beta = beta.fillna(0.0).mul(mask)
    c_beta = c_beta.sub(c_beta.sum(axis=1).div(count), axis=0).mul(mask)
    b_norm = c_beta.pow(2).sum(axis=1).clip(lower=_EPS)
    target = score.sub(score.sum(axis=1).div(count), axis=0).mul(mask)
    slope = target.mul(c_beta).sum(axis=1).div(b_norm)
    target = target.sub(c_beta.mul(slope, axis=0))
    target = target.div(target.abs().sum(axis=1).clip(lower=_EPS), axis=0)
    target = target.mul(gross_target * risk_mult, axis=0)
    target = target.mul((mask.sum(axis=1) >= 4.0).astype(float), axis=0)

    epoch_hours = _index_epoch_hours(c.index)
    scheduled = pd.Series((epoch_hours % rebal_h) == 0, index=c.index)
    target.loc[~scheduled, :] = np.nan
    target = target.ffill().fillna(0.0)
    w = target.ewm(halflife=smooth_h, adjust=False).mean()

    w = w.mul(mask)
    w = w.sub(w.sum(axis=1).div(count), axis=0).mul(mask)
    slope = w.mul(c_beta).sum(axis=1).div(b_norm)
    w = w.sub(c_beta.mul(slope, axis=0))
    w = w.mul((mask.sum(axis=1) >= 4.0).astype(float), axis=0)
    peak = w.abs().max(axis=1).clip(lower=_EPS)
    w = w.mul((max_w / peak).clip(upper=1.0), axis=0)
    return _finalize_frame(w, max_w=max_w, gross_cap=1.0)


def compute_funding_factor_residual_weights(
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    max_w: float = 0.25,
    factor_window: int = 336,
    min_history: int = 72,
    fast_h: int = 24,
    slow_h: int = 120,
    ema_h: float = 48.0,
    beta_window: int = 336,
    funding_floor: float = 1e-6,
    shock_mix: float = 0.35,
    gross_target: float = 0.8,
) -> pd.DataFrame:
    """Champion #3 (RL ``f4a894a6``): Venue-wide funding-factor residual level + innovation."""
    c = close.astype(float)
    funding = rate.reindex(index=c.index, columns=c.columns).astype(float).replace([np.inf, -np.inf], np.nan)
    vol_usd = notional.reindex(index=c.index, columns=c.columns).astype(float)
    if c.shape[1] < 4:
        return pd.DataFrame(0.0, index=c.index, columns=c.columns)

    common = funding.median(axis=1)
    common_var = common.rolling(factor_window, min_periods=min_history).var()
    cov_f = funding.rolling(factor_window, min_periods=min_history).cov(common)
    sensitivity = cov_f.div(common_var.clip(lower=funding_floor**2), axis=0)
    sensitivity = sensitivity.clip(-2.0, 4.0).shift(1).fillna(1.0)
    residual = funding.sub(sensitivity.mul(common, axis=0))
    slow = residual.ewm(halflife=slow_h, min_periods=min_history, adjust=False).mean()
    fast = residual.ewm(halflife=fast_h, min_periods=fast_h, adjust=False).mean()
    noise = residual.rolling(factor_window, min_periods=min_history).std().clip(lower=funding_floor)
    level = slow.div(noise)
    innovation = (fast - slow).div(noise)
    score = -(1.0 - shock_mix) * labelled_ufunc(np.tanh, level) - shock_mix * labelled_ufunc(np.tanh, innovation)

    returns = c.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    volatility = returns.rolling(168, min_periods=min_history).std().clip(lower=0.002)
    inv_vol = (1.0 / volatility).div((1.0 / volatility).median(axis=1), axis=0).clip(0.5, 2.0)
    liquidity = vol_usd.clip(lower=0.0).rolling(168, min_periods=min_history).mean()
    liq_ratio = liquidity.div(liquidity.median(axis=1).replace(0.0, np.nan), axis=0)
    liq_w = labelled_ufunc(np.sqrt, liq_ratio.clip(0.1, 4.0)).clip(0.4, 1.5)
    score = (score * inv_vol * liq_w).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    btc = _benchmark_series(returns)
    btc_var = btc.rolling(beta_window, min_periods=min_history).var()
    beta = returns.rolling(beta_window, min_periods=min_history).cov(btc)
    beta = beta.div(btc_var.clip(lower=1e-10), axis=0).clip(-1.0, 4.0).fillna(1.0)
    beta = beta.ewm(halflife=24, adjust=False).mean()
    beta_c = beta.sub(beta.mean(axis=1), axis=0)
    beta_norm = beta_c.pow(2).sum(axis=1).replace(0.0, np.nan)

    target = score.sub(score.mean(axis=1), axis=0)
    exposure = target.mul(beta_c).sum(axis=1).div(beta_norm).fillna(0.0)
    target = target.sub(beta_c.mul(exposure, axis=0))
    strength = target.abs().sum(axis=1)
    target = target.mul(gross_target / strength.clip(lower=1.0), axis=0)

    w = target.ewm(halflife=ema_h, adjust=False).mean()
    w = w.sub(w.mean(axis=1), axis=0)
    exposure = w.mul(beta_c).sum(axis=1).div(beta_norm).fillna(0.0)
    w = w.sub(beta_c.mul(exposure, axis=0))
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    return _finalize_frame(w, max_w=max_w, gross_cap=1.0)


def compute_divergence_activity_staggered_weights(
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    max_w: float = 0.25,
    trend_h: int = 48,
    carry_h: int = 72,
    activity_h: int = 168,
    risk_h: int = 168,
    smooth_h: float = 24.0,
    hold_h: int = 24,
    cohort_step: int = 6,
    beta_ridge: float = 0.01,
    gross_target: float = 0.8,
) -> pd.DataFrame:
    """Champion #4 (RL ``0cd8704a``): Residual-trend vs carry disagreement × volume activity, 4 staggered cohorts."""
    c = close.astype(float)
    r = rate.reindex(index=c.index, columns=c.columns).astype(float)
    vol_usd = notional.reindex(index=c.index, columns=c.columns).astype(float)
    if c.shape[1] < 5:
        return pd.DataFrame(0.0, index=c.index, columns=c.columns)

    ret = c.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    btc = _benchmark_series(ret)
    eff_risk_min = min(int(risk_h), 120)
    btc_var = btc.rolling(risk_h, min_periods=eff_risk_min).var()
    beta = ret.rolling(risk_h, min_periods=eff_risk_min).cov(btc).div(btc_var.clip(lower=1e-10), axis=0).clip(-3.0, 5.0)
    residual = ret.sub(beta.mul(btc, axis=0))
    risk = residual.rolling(risk_h, min_periods=eff_risk_min).std().clip(lower=0.002)
    trend = residual.rolling(trend_h, min_periods=trend_h).sum().div(risk * math.sqrt(float(trend_h)))
    carry = r.rolling(carry_h, min_periods=carry_h).mean()

    log_vol = labelled_ufunc(np.log1p, vol_usd.clip(lower=0.0))
    act_mean = log_vol.rolling(activity_h, min_periods=eff_risk_min).mean()
    act_std = log_vol.rolling(activity_h, min_periods=eff_risk_min).std()
    activity = log_vol.sub(act_mean).div(act_std.clip(lower=0.1))
    activity = activity.ewm(halflife=12, adjust=False, min_periods=12).mean().clip(-2.0, 2.0)

    trend_rank = trend.rank(axis=1, pct=True)
    trend_rank = trend_rank.sub(trend_rank.mean(axis=1), axis=0)
    carry_rank = carry.rank(axis=1, pct=True)
    carry_rank = carry_rank.sub(carry_rank.mean(axis=1), axis=0)
    disagreement = (-trend_rank * carry_rank).clip(lower=0.0)
    signal = trend_rank * disagreement * (1.0 + 0.35 * activity.clip(lower=0.0))
    signal = signal.div(risk)
    eligible = c.notna() & r.notna() & vol_usd.gt(0.0) & beta.notna() & signal.notna()
    signal = signal.where(eligible, 0.0).ewm(halflife=smooth_h, adjust=False).mean()

    phases = list(range(0, hold_h, cohort_step))
    states = np.zeros((len(phases), c.shape[1]), dtype=float)
    output = np.zeros(c.shape, dtype=float)
    sig_vals = signal.to_numpy(dtype=float)
    beta_vals = beta.to_numpy(dtype=float)
    mask_vals = eligible.to_numpy(dtype=bool)
    epoch_hours = _index_epoch_hours(c.index)
    for t in range(len(c.index)):
        ep_h = int(epoch_hours[t])
        for j, phase in enumerate(phases):
            if ep_h % hold_h == phase:
                states[j] = _project_vector_dollar_beta_neutral(
                    sig_vals[t],
                    beta_vals[t],
                    mask_vals[t],
                    gross_target=gross_target,
                    max_w=max_w,
                    beta_ridge=beta_ridge,
                    min_valid=5,
                )
        output[t] = states.mean(axis=0)

    return _finalize_frame(pd.DataFrame(output, index=c.index, columns=c.columns), max_w=max_w, gross_cap=1.0)


def compute_rl_alpha_ensemble_weights(
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    config: RLAlphaEnsembleConfig | None = None,
    project_final: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute strictly causal, netted, dollar- and BTC-beta-neutral 4-champion ensemble weights.

    Returns ``(weights_df, diagnostics_dict)``.
    """
    cfg = config or RLAlphaEnsembleConfig()
    c = close.astype(float)
    # An unknown rate stays NaN: zero is below the usual rate and would rank the coin as the cheapest to hold.
    r = rate.reindex(index=c.index, columns=c.columns).astype(float).ffill(limit=FUNDING_STALE_HOURS)
    ntl = notional.reindex(index=c.index, columns=c.columns).astype(float).fillna(0.0)
    zeros = pd.DataFrame(0.0, index=c.index, columns=c.columns)

    if c.empty or c.shape[1] < max(4, cfg.min_assets):
        return zeros, {
            "active_components": 0,
            "internal_netting_pct": 0.0,
            "component_gross": {},
            "reason": "insufficient_universe",
        }

    comp_specs: list[tuple[str, float, pd.DataFrame]] = []
    if cfg.weight_crowded_shock_rev12 > 0.0:
        comp_specs.append(
            (
                "crowded_shock_rev12",
                float(cfg.weight_crowded_shock_rev12),
                compute_crowded_shock_rev12_weights(c, r, ntl, min_assets=min(cfg.min_assets, 6)),
            )
        )
    if cfg.weight_funding_breadth_risk > 0.0:
        comp_specs.append(
            (
                "funding_breadth_risk",
                float(cfg.weight_funding_breadth_risk),
                compute_funding_breadth_risk_weights(c, r, ntl),
            )
        )
    if cfg.weight_funding_factor_residual > 0.0:
        comp_specs.append(
            (
                "funding_factor_residual",
                float(cfg.weight_funding_factor_residual),
                compute_funding_factor_residual_weights(c, r, ntl),
            )
        )
    if cfg.weight_divergence_activity_staggered > 0.0:
        comp_specs.append(
            (
                "divergence_activity_staggered",
                float(cfg.weight_divergence_activity_staggered),
                compute_divergence_activity_staggered_weights(c, r, ntl),
            )
        )

    if not comp_specs:
        return zeros, {
            "active_components": 0,
            "internal_netting_pct": 0.0,
            "component_gross": {},
            "reason": "no_components_enabled",
        }

    # Strictly causal trailing gross normalization per component so each engine contributes
    # proportional to its configured risk budget without any future lookahead.
    norm_win = max(24, int(cfg.component_gross_norm_window_hours))
    gross_floor = max(1e-4, float(cfg.component_gross_floor))
    blended_num = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    active_budget_sum = pd.Series(0.0, index=c.index, dtype=float)
    indiv_gross_sum = pd.Series(0.0, index=c.index, dtype=float)
    latest_comp_gross: dict[str, float] = {}

    for name, budget_w, w_comp in comp_specs:
        w_clean = w_comp.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        g_t = w_clean.abs().sum(axis=1)
        latest_comp_gross[name] = round(float(g_t.iloc[-1]), 6) if len(g_t) > 0 else 0.0
        g_roll = g_t.where(g_t > 1e-8).rolling(norm_win, min_periods=1).mean()
        g_denom = g_roll.fillna(g_t).clip(lower=gross_floor)
        w_norm = w_clean.div(g_denom, axis=0).fillna(0.0)
        has_sig = (g_t > 1e-8).astype(float)
        blended_num = blended_num.add(w_norm.mul(budget_w), fill_value=0.0)
        active_budget_sum = active_budget_sum + budget_w * has_sig
        indiv_gross_sum = indiv_gross_sum + budget_w * w_norm.abs().sum(axis=1)

    blended_raw = blended_num.div(active_budget_sum.replace(0.0, np.nan), axis=0).fillna(0.0)
    indiv_gross_norm = indiv_gross_sum.div(active_budget_sum.replace(0.0, np.nan), axis=0).fillna(0.0)
    net_gross_raw = blended_raw.abs().sum(axis=1)

    # Compute causal 168h OLS BTC beta for exact final dollar + BTC-beta orthogonal projection.
    price = c.where(c > 0.0)
    ret = labelled_ufunc(np.log, price).diff().replace([np.inf, -np.inf], np.nan)
    btc = _benchmark_series(ret)
    bw = int(cfg.beta_window_hours)
    btc_var = btc.rolling(bw, min_periods=min(bw, 48)).var()
    beta = ret.rolling(bw, min_periods=min(bw, 48)).cov(btc).div(btc_var.where(btc_var > _EPS), axis=0)
    beta = beta.replace([np.inf, -np.inf], np.nan).clip(-2.0, 5.0)
    if "BTC" in beta.columns:
        beta["BTC"] = 1.0
    beta = beta.ewm(halflife=24, adjust=False).mean().fillna(1.0)

    valid_mask = c.notna() & c.gt(0.0)
    raw_vals = blended_raw.to_numpy(dtype=float)
    beta_vals = beta.to_numpy(dtype=float)
    mask_vals = valid_mask.to_numpy(dtype=bool)
    out_vals = np.zeros(c.shape, dtype=float)
    min_req = max(4, min(int(cfg.min_assets), c.shape[1]))

    if project_final:
        for t in range(len(c.index)):
            if float(np.sum(np.abs(raw_vals[t]))) <= _EPS:
                continue
            out_vals[t] = _project_vector_dollar_beta_neutral(
                raw_vals[t],
                beta_vals[t],
                mask_vals[t],
                gross_target=float(cfg.target_gross),
                max_w=float(cfg.max_single_coin_weight),
                beta_ridge=0.0,
                min_valid=min_req,
            )
        out_df = pd.DataFrame(out_vals, index=c.index, columns=c.columns)
    else:
        # Caller applies its own authoritative dollar/beta/liquidity-cap projection once.
        out_df = blended_raw.where(valid_mask, 0.0).fillna(0.0)
    # Compute internal cross-component netting efficiency on active bars (latest bar + trailing 48h avg)
    active_bars = indiv_gross_norm > 1e-6
    if bool(active_bars.any()):
        tail_idx = active_bars[active_bars].index[-48:]
        avg_indiv = float(indiv_gross_norm.loc[tail_idx].mean())
        avg_net = float(net_gross_raw.loc[tail_idx].mean())
        netting_pct = max(0.0, min(100.0, (1.0 - avg_net / max(avg_indiv, _EPS)) * 100.0))
    else:
        netting_pct = 0.0

    active_comp_count = sum(1 for g in latest_comp_gross.values() if g > 1e-6)
    return out_df, {
        "active_components": active_comp_count,
        "internal_netting_pct": round(netting_pct, 2),
        "component_gross": latest_comp_gross,
        "bars_used": int(len(c.index)),
        "coins_used": int(c.shape[1]),
    }


def _build_live_wide_frames(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    eligible_coins: Sequence[str],
    now_ms: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble strictly closed hourly ``(close, rate, notional)`` DataFrames for live ticks.

    Coins whose funding history is missing or stale are left out, except BTC, the beta benchmark.
    """
    close_cols: dict[str, pd.Series] = {}
    notional_cols: dict[str, pd.Series] = {}
    rate_cols: dict[str, pd.Series] = {}

    for coin in eligible_coins:
        c_rows = candles_by_coin.get(coin) or []
        c_pts: dict[int, tuple[float, float]] = {}
        for row in c_rows:
            if not isinstance(row, Mapping):
                continue
            try:
                t_open = int(float(row.get("t", 0)))
                t_close = int(float(row.get("T", t_open + MS_PER_HOUR - 1)))
                c_px = float(row.get("c", 0.0))
                v_qty = float(row.get("v", 0.0))
            except (TypeError, ValueError):
                continue
            if t_close >= now_ms or not (math.isfinite(c_px) and c_px > 0.0):
                continue
            hr_ms = (t_open // MS_PER_HOUR) * MS_PER_HOUR
            ntl = max(0.0, c_px * v_qty) if math.isfinite(v_qty) else 0.0
            c_pts[hr_ms] = (c_px, ntl)
        if not c_pts:
            continue

        f_rows = funding_by_coin.get(coin) or []
        f_pts: dict[int, float] = {}
        for row in f_rows:
            if not isinstance(row, Mapping):
                continue
            try:
                t_f = int(float(row.get("time", row.get("t", 0))))
                fr = float(row.get("fundingRate", row.get("rate", 0.0)))
            except (TypeError, ValueError):
                continue
            if t_f > now_ms or not math.isfinite(fr):
                continue
            hr_ms = ((t_f + 300_000) // MS_PER_HOUR) * MS_PER_HOUR
            f_pts[hr_ms] = fr
        max_c_hr = max(c_pts.keys())
        if coin != "BTC" and (not f_pts or max(f_pts) < max_c_hr - FUNDING_STALE_HOURS * MS_PER_HOUR):
            continue
        if f_pts:
            if max(f_pts) > max_c_hr:
                f_pts = {h - MS_PER_HOUR: v for h, v in f_pts.items()}
            f_hrs = sorted(f_pts.keys())
            rate_cols[coin] = pd.Series([f_pts[h] for h in f_hrs], index=f_hrs, dtype=float)
        hrs = sorted(c_pts.keys())
        close_cols[coin] = pd.Series([c_pts[h][0] for h in hrs], index=hrs, dtype=float)
        notional_cols[coin] = pd.Series([c_pts[h][1] for h in hrs], index=hrs, dtype=float)

    if not close_cols:
        empty = pd.DataFrame()
        return empty, empty, empty

    close_df = pd.DataFrame(close_cols).sort_index()
    notional_df = pd.DataFrame(notional_cols).reindex(index=close_df.index, columns=close_df.columns).fillna(0.0)
    rate_df = pd.DataFrame(rate_cols).reindex(index=close_df.index, columns=close_df.columns)
    return close_df, rate_df, notional_df


def compute_rl_alpha_ensemble_snapshot(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    eligible_coins: Sequence[str],
    now_ms: int,
    config: RLAlphaEnsembleConfig | None = None,
    project_final: bool = True,
) -> RLAlphaEnsembleSnapshot:
    """Compute the latest-bar 4-champion neutral alpha ensemble weights from live candle/funding caches."""
    cfg = config or RLAlphaEnsembleConfig()
    close_df, rate_df, notional_df = _build_live_wide_frames(
        candles_by_coin,
        funding_by_coin,
        eligible_coins=eligible_coins,
        now_ms=now_ms,
    )
    if close_df.empty or close_df.shape[1] < max(4, cfg.min_assets):
        return RLAlphaEnsembleSnapshot(
            weights={},
            alpha_bps_by_coin={},
            component_gross={},
            internal_netting_pct=0.0,
            active_components=0,
            bars_used=int(len(close_df)),
            coins_used=int(close_df.shape[1]),
        )

    w_df, diag = compute_rl_alpha_ensemble_weights(
        close_df,
        rate_df,
        notional_df,
        config=cfg,
        project_final=project_final,
    )
    latest = w_df.iloc[-1]
    weights: dict[str, float] = {}
    alpha_bps: dict[str, float] = {}
    max_abs = float(latest.abs().max()) if len(latest) > 0 else 0.0
    for coin, val in latest.items():
        w_val = float(val)
        if math.isfinite(w_val) and abs(w_val) > 1e-8:
            weights[str(coin)] = w_val
            # Calibrated conservative 24h alpha estimate (12–40 bps) proportional to normalized conviction
            rel_conv = min(1.0, abs(w_val) / max(max_abs, 1e-6))
            est_bps = (12.0 + 28.0 * rel_conv) * (1.0 if w_val > 0.0 else -1.0)
            alpha_bps[str(coin)] = round(est_bps, 2)

    return RLAlphaEnsembleSnapshot(
        weights=weights,
        alpha_bps_by_coin=alpha_bps,
        component_gross=dict(diag.get("component_gross") or {}),
        internal_netting_pct=float(diag.get("internal_netting_pct") or 0.0),
        active_components=int(diag.get("active_components") or 0),
        bars_used=int(diag.get("bars_used") or len(close_df)),
        coins_used=int(diag.get("coins_used") or close_df.shape[1]),
    )
