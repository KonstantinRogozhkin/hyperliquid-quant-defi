"""Pair statistics: Kalman hedge ratio, ADF, Hurst, z-scores, OU half-life, vol scaling, reversion probability."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from hl_quant.apps.stat_arb.config import StatArbPaperConfig
from hl_quant.common.num import as_float


@dataclass(frozen=True, slots=True)
class MeanReversionProbabilityModel:
    """Strictly causal pure-NumPy L2-regularized Logistic Regression (B2 11-feature overlay).

    Calibrated on purged 101d in-sample events (balanced class weights, lambda=400.0) and verified
    out-of-sample as a bottom-30% trap filter (``P >= q30``) + confidence-proportional notional
    multiplier (``0.65x`` at ``q30`` -> ``1.35x`` at ``q85``) on top of existing static safety gates.
    """

    feature_names: tuple[str, ...] = (
        "z_score",
        "ou_half_life",
        "half_life_change_24h",
        "adf_tstat",
        "hurst",
        "spread_vol_ratio",
        "net_funding_apr",
        "btc_vol_regime",
        "leg_breakout_z",
        "z_accel",
        "drift_z",
    )
    means: tuple[float, ...] = (
        2.4086,
        30.0319,
        0.4300,
        -1.1674,
        0.2985,
        1.2357,
        3.8889,
        0.9351,
        1.5293,
        0.6446,
        0.6820,
    )
    stds: tuple[float, ...] = (
        0.3380,
        53.1202,
        1.1861,
        1.0537,
        0.1561,
        0.6763,
        17.2845,
        0.4975,
        1.0587,
        0.6680,
        0.4889,
    )
    weights: tuple[float, ...] = (
        -0.0817,
        -0.0032,
        0.0406,
        -0.0545,
        0.0100,
        -0.0199,
        -0.0024,
        -0.1968,
        -0.0516,
        0.0364,
        0.0761,
    )
    bias: float = -0.0080

    def predict_probability(self, features: dict[str, float]) -> float:
        """Return calibrated mean-reversion probability ``P(revert | x)`` in ``(0, 1)``."""
        logit = float(self.bias)
        for name, mu, sd, w in zip(self.feature_names, self.means, self.stds, self.weights, strict=False):
            raw = as_float(features.get(name), mu)
            std_val = (raw - mu) / max(sd, 1e-8)
            logit += w * std_val
        logit = max(-20.0, min(20.0, logit))
        return round(1.0 / (1.0 + math.exp(-logit)), 6)

    @staticmethod
    def confidence_size_multiplier(
        prob: float,
        *,
        q_lo: float = 0.4784,
        q_hi: float = 0.5588,
        min_scale: float = 0.65,
        max_scale: float = 1.35,
    ) -> float:
        """Linearly map probability ``[q_lo, q_hi]`` onto ``[min_scale, max_scale]``."""
        lo = min(float(min_scale), float(max_scale))
        hi = max(float(min_scale), float(max_scale))
        span = max(float(q_hi) - float(q_lo), 1e-6)
        frac = max(0.0, min(1.0, (float(prob) - float(q_lo)) / span))
        return round(lo + frac * (hi - lo), 4)


DEFAULT_REVERSION_PROB_MODEL = MeanReversionProbabilityModel()


def compute_btc_vol_regime(btc_closes: list[float] | np.ndarray) -> float:
    """Compute strictly causal BTC 24h realized vol / 14d realized vol ratio clamped to ``[0.25, 4.0]``."""
    arr = np.asarray([c for c in btc_closes if math.isfinite(c) and c > 0.0], dtype=float)
    if len(arr) < 49:
        return 1.0
    lr = np.diff(np.log(arr))
    if len(lr) < 48:
        return 1.0
    rv24 = float(np.std(lr[-24:], ddof=1))
    rv336 = float(np.std(lr[-min(336, len(lr)) :], ddof=1))
    if not (math.isfinite(rv24) and math.isfinite(rv336)) or rv336 <= 1e-8:
        return 1.0
    return round(max(0.25, min(4.0, rv24 / rv336)), 4)


def compute_kalman_hedge_ratio(
    series_a: list[float] | np.ndarray,
    series_b: list[float] | np.ndarray,
    *,
    lookback: int = 60,
    process_noise: float = 1e-4,
    obs_noise: float = 1e-3,
    min_beta: float = 0.5,
    max_beta: float = 2.0,
) -> float:
    """Estimate rolling OLS + 2D Kalman filter hedge ratio ``beta`` in ``log(A) ~ alpha + beta * log(B)``."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return 1.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or np.any(a <= 0.0) or np.any(b <= 0.0):
        return 1.0
    la = np.log(a)
    lb = np.log(b)

    w0 = min(20, max(10, n // 2))
    lb0 = lb[:w0]
    la0 = la[:w0]
    lb_dev = lb0 - float(np.mean(lb0))
    denom = float(np.dot(lb_dev, lb_dev))
    beta0 = float(np.dot(lb_dev, la0 - float(np.mean(la0))) / denom) if denom > 1e-12 else 1.0
    if not math.isfinite(beta0):
        beta0 = 1.0
    beta0 = max(min_beta, min(max_beta, beta0))
    alpha0 = float(np.mean(la0)) - beta0 * float(np.mean(lb0))

    theta = np.array([alpha0, beta0], dtype=float)
    cov_p = np.eye(2, dtype=float) * 1e-2
    q_mat = np.diag([process_noise, process_noise])
    eye2 = np.eye(2, dtype=float)

    for t in range(w0, n):
        h_vec = np.array([1.0, lb[t]], dtype=float)
        p_pred = cov_p + q_mat
        err = float(la[t] - (theta[0] + theta[1] * lb[t]))
        s_val = float(h_vec @ p_pred @ h_vec) + obs_noise
        if s_val <= 1e-15 or not math.isfinite(s_val):
            continue
        kalman_g = (p_pred @ h_vec) / s_val
        theta = theta + kalman_g * err
        cov_p = (eye2 - np.outer(kalman_g, h_vec)) @ p_pred

    beta = float(theta[1])
    if not math.isfinite(beta):
        return 1.0
    return round(max(min_beta, min(max_beta, beta)), 6)


def compute_adf_tstat(spread: list[float] | np.ndarray) -> float | None:
    """Compute pure-NumPy Augmented Dickey-Fuller t-statistic (with intercept, 1 lag) on ``spread``."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 15:
        return None
    dy = np.diff(arr)
    y_lag = arr[:-1]
    if len(arr) >= 20:
        dep = dy[1:]
        x_mat = np.column_stack([np.ones(len(dep)), y_lag[1:], dy[:-1]])
    else:
        dep = dy
        x_mat = np.column_stack([np.ones(len(dep)), y_lag])
    if len(dep) <= x_mat.shape[1] + 1:
        return None
    try:
        coeff, _, _, _ = np.linalg.lstsq(x_mat, dep, rcond=None)
        resid = dep - x_mat @ coeff
        dof = max(len(dep) - x_mat.shape[1], 1)
        s2 = float(np.dot(resid, resid)) / float(dof)
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        se_gamma = math.sqrt(max(s2 * float(xtx_inv[1, 1]), 1e-18))
        t_stat = float(coeff[1]) / se_gamma
        return t_stat if math.isfinite(t_stat) else None
    except Exception:
        return None


def compute_hurst_exponent(spread: list[float] | np.ndarray, *, max_lag: int = 16) -> float | None:
    """Compute pure-NumPy lagged-volatility Hurst exponent ``H`` on ``spread`` (< 0.5 implies mean reversion)."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        return None
    hi = min(max_lag, n // 2)
    if hi < 4:
        return None
    lags = list(range(2, hi + 1))
    taus: list[float] = []
    valid_lags: list[int] = []
    for lag in lags:
        diffs = arr[lag:] - arr[:-lag]
        sd = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
        if sd > 1e-12 and math.isfinite(sd):
            taus.append(sd)
            valid_lags.append(lag)
    if len(valid_lags) < 3:
        return None
    try:
        slope = float(np.polyfit(np.log(valid_lags), np.log(taus), 1)[0])
        if not math.isfinite(slope):
            return None
        return max(0.0, min(1.0, slope))
    except Exception:
        return None


def compute_pair_zscore(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> tuple[float | None, float, float]:
    """Compute rolling spread z-score ``(log(A) - beta * log(B) - mean) / std`` across aligned trailing bars."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None, 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None, 0.0, 0.0
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None, mu, 0.0
    z = float((ratio[-1] - mu) / sd)
    return (z if math.isfinite(z) else None), mu, sd


def compute_pair_prev_zscore(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> float | None:
    """Compute previous bar's spread z-score on the exact same rolling ``(mu, sd)`` as ``compute_pair_zscore``.

    Allows apples-to-apples z-hook confirmation (``prev_z * z > 0`` and ``|z| <= |prev_z| + max_accel``)
    without conflating window-shift variance changes with spread reversal.
    """
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None
    prev_z = float((ratio[-2] - mu) / sd)
    return prev_z if math.isfinite(prev_z) else None


def compute_pair_half_life_hours(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> float | None:
    """Estimate discrete OU AR(1) mean-reversion half-life in hours; returns None if trending (beta >= 0)."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    hist = ratio[:-1] if len(ratio) > 20 else ratio
    y_lag = hist[:-1] - float(np.mean(hist[:-1]))
    dy = np.diff(hist)
    denom = float(np.dot(y_lag, y_lag))
    if denom <= 1e-12:
        return None
    beta = float(np.dot(y_lag, dy) / denom)
    if not math.isfinite(beta) or beta >= -1e-6:
        return None
    phi = 1.0 + beta
    if phi <= 1e-6:
        return 1.0
    hl_h = -math.log(2.0) / math.log(phi)
    return hl_h if (math.isfinite(hl_h) and hl_h > 0.0) else None


def compute_spread_vol_jump_ratio(
    spread: list[float] | np.ndarray,
    *,
    short_window: int = 6,
    baseline_diff_vol: float | None = None,
) -> tuple[float, float, float]:
    """Compare recent rolling spread-diff volatility against baseline/historical volatility.

    Returns ``(recent_diff_vol, base_diff_vol, ratio)``. Returns ``ratio = 1.0`` when
    the series is too short or baseline volatility is degenerate.
    """
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    w = max(3, int(short_window))
    if len(arr) < 2:
        base = max(0.0, as_float(baseline_diff_vol))
        return 0.0, base, 1.0
    d_ratio = np.diff(arr)
    if len(d_ratio) < max(16, 2 * w):
        base = max(0.0, as_float(baseline_diff_vol))
        return 0.0, base, 1.0
    recent_vol = float(np.std(d_ratio[-w:], ddof=1))
    hist_vol = float(np.std(d_ratio[:-w], ddof=1))
    base_vol = max(hist_vol, max(0.0, as_float(baseline_diff_vol)))
    if not math.isfinite(recent_vol) or not math.isfinite(base_vol) or base_vol <= 1e-8:
        return 0.0, max(0.0, base_vol if math.isfinite(base_vol) else 0.0), 1.0
    ratio = recent_vol / base_vol
    return recent_vol, base_vol, (ratio if math.isfinite(ratio) else 1.0)


def compute_vol_scaled_slot_scale(
    spread_vol: float,
    cfg: StatArbPaperConfig,
    *,
    median_universe_vol: float | None = None,
) -> float:
    """Scale slot notional inversely to spread volatility, clamped to ``[min_vol_scale, max_vol_scale]``."""
    if not cfg.enable_vol_scaled_sizing or not math.isfinite(spread_vol) or spread_vol <= 1e-8:
        return 1.0
    ref_vol = float(cfg.target_spread_vol)
    if (
        cfg.enable_vol_parity_sizing
        and median_universe_vol is not None
        and math.isfinite(median_universe_vol)
        and median_universe_vol > 1e-8
    ):
        ref_vol = float(median_universe_vol)
    if ref_vol <= 0.0:
        return 1.0
    raw = ref_vol / float(spread_vol)
    lo = max(0.05, float(cfg.min_vol_scale))
    eff_max_vs = (
        min(float(cfg.max_vol_scale), float(cfg.max_effective_vol_scale))
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(cfg.max_vol_scale)
    )
    hi = max(lo, eff_max_vs)
    return round(max(lo, min(hi, raw)), 4)


def compute_vol_parity_notional_usd(
    sigma_spread_24h: float,
    cfg: StatArbPaperConfig,
    *,
    base_slot_ntl: float,
    fallback_vol_scale: float = 1.0,
    equity_usd: float | None = None,
) -> tuple[float, float]:
    """Size pair leg notional as ``target_risk_usd / sigma_spread_24h`` clamped to safe clip & equity bounds."""
    eff_max_vs = (
        min(float(cfg.max_vol_scale), float(cfg.max_effective_vol_scale))
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(cfg.max_vol_scale)
    )
    eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
    eff_leg_cap_frac = cfg.effective_max_leg_equity_share
    eq_leg_cap = 0.0
    if equity_usd is not None and math.isfinite(float(equity_usd)) and float(equity_usd) > 0.0:
        eq_caps: list[float] = []
        if eff_gross_cap_frac > 0.0:
            eq_caps.append(0.5 * eff_gross_cap_frac * float(equity_usd))
        if eff_leg_cap_frac > 0.0:
            eq_caps.append(eff_leg_cap_frac * float(equity_usd))
        if eq_caps:
            eq_leg_cap = min(eq_caps)
    if cfg.target_risk_usd > 0.0 and math.isfinite(sigma_spread_24h) and sigma_spread_24h > 1e-8:
        raw_ntl = float(cfg.target_risk_usd) / float(sigma_spread_24h)
        lo_clip = (
            float(cfg.min_slot_notional_usd)
            if cfg.min_slot_notional_usd > 0.0
            else base_slot_ntl * max(0.05, float(cfg.min_vol_scale))
        )
        hi_clip = (
            float(cfg.max_slot_notional_usd)
            if cfg.max_slot_notional_usd > 0.0
            else base_slot_ntl * max(float(cfg.min_vol_scale), eff_max_vs)
        )
        if eq_leg_cap > 0.0:
            hi_clip = min(hi_clip, eq_leg_cap)
            lo_clip = min(lo_clip, hi_clip)
        hi_clip = max(lo_clip, hi_clip)
        eff_ntl = round(max(lo_clip, min(hi_clip, raw_ntl)), 4)
        scale = round(eff_ntl / max(base_slot_ntl, 1.0), 4)
        return eff_ntl, scale
    capped_scale = (
        min(float(fallback_vol_scale), eff_max_vs)
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(fallback_vol_scale)
    )
    eff_ntl = round(base_slot_ntl * capped_scale, 4)
    if eq_leg_cap > 0.0 and eff_ntl > eq_leg_cap:
        eff_ntl = round(eq_leg_cap, 4)
        capped_scale = round(eff_ntl / max(base_slot_ntl, 1.0), 4)
    return eff_ntl, capped_scale


def compute_single_leg_breakout_divergence(
    series_a: list[float],
    series_b: list[float],
    *,
    window_bars: int = 6,
    lookback_bars: int = 60,
) -> tuple[float, float]:
    """Return ``(breakout_z_a, breakout_z_b)`` of recent ``window_bars`` log-returns vs rolling baseline vol."""
    w = max(2, int(window_bars))
    n = min(len(series_a), len(series_b), max(w * 4, int(lookback_bars)))
    if n < w + 12:
        return 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return 0.0, 0.0

    def _leg_z(arr: np.ndarray) -> float:
        lr = np.diff(np.log(arr))
        hist = lr[:-w]
        if len(hist) < 8:
            return 0.0
        bar_sd = float(np.std(hist, ddof=1))
        if not math.isfinite(bar_sd) or bar_sd <= 1e-8:
            return 0.0
        recent_ret = float(np.sum(lr[-w:]))
        denom = bar_sd * math.sqrt(float(w))
        val = recent_ret / denom
        return val if math.isfinite(val) else 0.0

    return _leg_z(a), _leg_z(b)
