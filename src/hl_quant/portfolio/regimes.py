"""Probabilistic 4-regime soft classifier and regime-blended covariance/alpha helpers.

Implements an interpretable, strictly deterministic soft market-regime model for
the Smart Autopilot allocator using pure NumPy + stdlib (zero I/O or black-box ML):

- :data:`REGIME_NAMES`: canonical 4-state market-regime tuple;
- :class:`RegimeFeatures`: observable market stress & funding cross-section inputs;
- :class:`RegimePosterior`: normalized posterior probabilities, dominant regime,
  covariance stress multiplier, and smooth per-family alpha multipliers;
- :func:`classify_market_regime`: temperature-controlled softmax over interpretable
  z-score logits;
- :func:`blend_regime_covariance`: convex mixture :math:`\\Sigma = \\sum_r p_r \\Sigma_r`
  with stressed correlation inflation, guaranteed symmetric positive semidefinite;
- :func:`blend_regime_alpha`: smooth family-level alpha scaling by posterior weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

__all__ = [
    "REGIME_NAMES",
    "SLEEVE_FAMILIES",
    "RegimeFeatures",
    "RegimePosterior",
    "classify_market_regime",
    "blend_regime_covariance",
    "blend_regime_alpha",
]

REGIME_NAMES: tuple[str, ...] = (
    "calm_positive_carry",
    "negative_funding_squeeze",
    "vol_shock_deleveraging",
    "low_vol_chop",
)

SLEEVE_FAMILIES: tuple[str, ...] = (
    "carry",
    "xs",
    "mm",
    "crisis_cta",
    "yield_reserve",
)

# Regime-conditional covariance variance multiplier (~1.0 calm up to ~2.2 vol shock).
_REGIME_COV_STRESS: dict[str, float] = {
    "calm_positive_carry": 1.00,
    "negative_funding_squeeze": 1.55,
    "vol_shock_deleveraging": 2.20,
    "low_vol_chop": 1.10,
}

# Regime-conditional off-diagonal correlation inflation toward 1.0 (convex PSD mix).
_REGIME_CORR_INFLATION: dict[str, float] = {
    "calm_positive_carry": 0.00,
    "negative_funding_squeeze": 0.25,
    "vol_shock_deleveraging": 0.45,
    "low_vol_chop": 0.05,
}

# Regime-conditional alpha multipliers by sleeve family.
_REGIME_FAMILY_MULTIPLIERS: dict[str, dict[str, float]] = {
    "calm_positive_carry": {
        "carry": 1.15,
        "xs": 1.05,
        "mm": 0.95,
        "crisis_cta": 0.70,
        "yield_reserve": 0.90,
    },
    "negative_funding_squeeze": {
        "carry": 0.45,
        "xs": 0.95,
        "mm": 1.05,
        "crisis_cta": 1.25,
        "yield_reserve": 1.15,
    },
    "vol_shock_deleveraging": {
        "carry": 0.35,
        "xs": 0.50,
        "mm": 1.30,
        "crisis_cta": 1.45,
        "yield_reserve": 1.35,
    },
    "low_vol_chop": {
        "carry": 0.75,
        "xs": 0.65,
        "mm": 1.10,
        "crisis_cta": 0.65,
        "yield_reserve": 1.25,
    },
}


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


@dataclass(frozen=True, slots=True)
class RegimeFeatures:
    """Observable market volatility, funding, and liquidation features."""

    btc_dvol: float = 55.0
    median_funding_apr_pct: float = 8.0
    funding_dispersion_apr_pct: float = 12.0
    cross_sectional_vol_pct: float = 45.0
    liquidation_impulse_z: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "btc_dvol": float(self.btc_dvol),
            "median_funding_apr_pct": float(self.median_funding_apr_pct),
            "funding_dispersion_apr_pct": float(self.funding_dispersion_apr_pct),
            "cross_sectional_vol_pct": float(self.cross_sectional_vol_pct),
            "liquidation_impulse_z": float(self.liquidation_impulse_z),
        }


@dataclass(frozen=True, slots=True)
class RegimePosterior:
    """Normalized 4-regime posterior and smooth risk/alpha blend parameters."""

    probabilities: dict[str, float]
    dominant_regime: str
    cov_stress_multiplier: float
    sleeve_alpha_multipliers: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "probabilities": {k: float(v) for k, v in self.probabilities.items()},
            "dominant_regime": str(self.dominant_regime),
            "cov_stress_multiplier": float(self.cov_stress_multiplier),
            "sleeve_alpha_multipliers": {
                k: float(v) for k, v in self.sleeve_alpha_multipliers.items()
            },
        }


def _compute_regime_logits(features: RegimeFeatures) -> np.ndarray:
    """Compute interpretable z-score logits ordered by :data:`REGIME_NAMES`."""
    dvol = max(0.0, _finite(features.btc_dvol, 55.0))
    funding = _finite(features.median_funding_apr_pct, 8.0)
    disp = max(0.0, _finite(features.funding_dispersion_apr_pct, 12.0))
    xvol = max(0.0, _finite(features.cross_sectional_vol_pct, 45.0))
    liq_z = max(-4.0, min(8.0, _finite(features.liquidation_impulse_z, 0.0)))

    dvol_z = (dvol - 55.0) / 15.0
    fund_z = (funding - 6.0) / 10.0
    disp_z = (disp - 10.0) / 8.0
    # Crypto cross-sectional vol baseline (~60% +/- 20%) clipped to [-3.0, 2.0] so normal altcoin
    # volatility in a calm market (liq_z=0, calm BTC DVOL) never forces vol_shock_deleveraging.
    xvol_z = min(max((xvol - 60.0) / 20.0, -3.0), 2.0)
    # Separate low-vol-chop anchor (~45% +/- 15%) so healthy 45%-60% crypto vol stays calm_positive_carry.
    xvol_low_z = min(max((xvol - 45.0) / 15.0, -3.0), 2.0)

    logit_calm_carry = (
        0.90 * min(fund_z, 3.0)
        + 0.45 * min(disp_z, 2.5)
        - 0.85 * max(0.0, dvol_z)
        - 0.35 * max(0.0, xvol_z)
        - 1.10 * max(0.0, liq_z)
        + 0.60
    )
    logit_neg_squeeze = (
        -1.35 * ((funding + 4.0) / 10.0)
        + 0.40 * min(max(0.0, disp_z), 3.0)
        + 0.35 * max(0.0, liq_z)
        - 0.35 * max(0.0, liq_z - 2.0)
        - 0.25 * max(0.0, dvol_z - 1.5)
    )
    logit_vol_shock = (
        1.25 * max(0.0, dvol_z)
        + 1.35 * max(0.0, liq_z)
        + 0.45 * max(0.0, xvol_z)
        - 0.90
    )
    logit_low_vol_chop = (
        -1.10 * dvol_z
        - 0.75 * xvol_low_z
        - 0.60 * disp_z
        - 0.55 * (abs(funding) / 8.0)
        - 0.90 * max(0.0, liq_z)
        + 0.40
    )
    return np.array(
        [logit_calm_carry, logit_neg_squeeze, logit_vol_shock, logit_low_vol_chop],
        dtype=float,
    )


def classify_market_regime(
    features: RegimeFeatures,
    *,
    temperature: float = 1.0,
) -> RegimePosterior:
    """Classify market state into a smooth 4-regime probability posterior."""
    temp = max(1e-6, _finite(temperature, 1.0))
    logits = _compute_regime_logits(features) / temp
    shifted = logits - float(np.max(logits))
    exp_vals = np.exp(shifted)
    probs_arr = exp_vals / float(np.sum(exp_vals))

    # Enforce strict finite [0, 1] bounds and exact unit sum.
    probs_arr = np.clip(probs_arr, 0.0, 1.0)
    total = float(np.sum(probs_arr))
    probs_arr = probs_arr / total if total > 0.0 else np.full(len(REGIME_NAMES), 1.0 / len(REGIME_NAMES))

    probabilities = {name: float(probs_arr[i]) for i, name in enumerate(REGIME_NAMES)}
    dominant_idx = int(np.argmax(probs_arr))
    dominant_regime = REGIME_NAMES[dominant_idx]

    # Absorb tiny float residual on the dominant entry so sum(probabilities.values()) == 1.0.
    residual = 1.0 - sum(probabilities.values())
    if residual != 0.0:
        probabilities[dominant_regime] = max(0.0, min(1.0, probabilities[dominant_regime] + residual))

    cov_stress = sum(
        probabilities[r] * _REGIME_COV_STRESS[r] for r in REGIME_NAMES
    )
    sleeve_multipliers = {
        fam: float(
            sum(probabilities[r] * _REGIME_FAMILY_MULTIPLIERS[r][fam] for r in REGIME_NAMES)
        )
        for fam in SLEEVE_FAMILIES
    }

    return RegimePosterior(
        probabilities=probabilities,
        dominant_regime=dominant_regime,
        cov_stress_multiplier=float(cov_stress),
        sleeve_alpha_multipliers=sleeve_multipliers,
    )


def _normalized_posterior_weights(posterior: RegimePosterior) -> dict[str, float]:
    raw = {r: max(0.0, _finite(posterior.probabilities.get(r, 0.0), 0.0)) for r in REGIME_NAMES}
    total = sum(raw.values())
    if total <= 0.0:
        u = 1.0 / len(REGIME_NAMES)
        return {r: u for r in REGIME_NAMES}
    return {r: v / total for r, v in raw.items()}


def _project_psd(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 0.0)
    psd = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


def blend_regime_covariance(
    base_cov: np.ndarray,
    posterior: RegimePosterior,
) -> np.ndarray:
    """Blend base covariance with regime-stressed correlation-inflated matrices.

    Computes :math:`\\Sigma = \\sum_r p_r \\Sigma_r` where each regime matrix
    :math:`\\Sigma_r` scales variance by :math:`s_r` and inflates correlations via a
    convex combination with the all-ones rank-1 matrix :math:`\\mathbf{1}\\mathbf{1}^\\top`,
    preserving symmetry and positive semidefiniteness.
    """
    arr = np.asarray(base_cov, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"base_cov must be a square 2D array, got shape {arr.shape}")
    n = arr.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)

    clean = np.where(np.isfinite(arr), arr, 0.0)
    base_psd = _project_psd(clean)

    diag = np.maximum(np.diag(base_psd), 0.0)
    std = np.sqrt(diag)
    outer_std = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_corr = np.where(outer_std > 0.0, base_psd / outer_std, 0.0)
    np.fill_diagonal(base_corr, np.where(std > 0.0, 1.0, 0.0))
    base_corr = np.clip(0.5 * (base_corr + base_corr.T), -1.0, 1.0)

    ones = np.ones((n, n), dtype=float)
    weights = _normalized_posterior_weights(posterior)

    blended = np.zeros((n, n), dtype=float)
    for regime in REGIME_NAMES:
        p_r = weights[regime]
        if p_r <= 0.0:
            continue
        stress_r = _REGIME_COV_STRESS[regime]
        rho_r = _REGIME_CORR_INFLATION[regime]
        corr_r = (1.0 - rho_r) * base_corr + rho_r * ones
        np.fill_diagonal(corr_r, np.where(std > 0.0, 1.0, 0.0))
        sigma_r = stress_r * (outer_std * corr_r)
        blended += p_r * sigma_r

    return _project_psd(blended)


def blend_regime_alpha(
    base_alpha_by_family: Mapping[str, float],
    posterior: RegimePosterior,
) -> dict[str, float]:
    """Scale base family alphas smoothly by regime posterior multipliers."""
    mults = posterior.sleeve_alpha_multipliers
    blended: dict[str, float] = {}
    for family, alpha in base_alpha_by_family.items():
        key = str(family)
        a_val = _finite(alpha, 0.0)
        mult = _finite(mults.get(key, mults.get(key.lower(), 1.0)), 1.0)
        blended[key] = float(a_val * mult)
    return blended
