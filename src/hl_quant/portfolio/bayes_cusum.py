"""Hierarchical Empirical Bayes Sharpe shrinkage and one-sided Page CUSUM alpha-decay brake.

Pure stdlib math module (zero I/O, zero network, zero storage/SDK dependencies):

- :class:`EmpiricalBayesConfig` / :class:`EmpiricalBayesEstimate` /
  :func:`compute_empirical_bayes_sharpe`: shrinks noisy small-sample sleeve Sharpe
  estimates toward a hierarchical prior using effective sample size
  :math:`w = N_{\\text{eff}} / (N_{\\text{eff}} + N_0)` and emits a bounded
  allocator confidence scale in ``[0.25, 1.25]``.
- :class:`CusumDecayConfig` / :class:`CusumDecayState` /
  :func:`evaluate_cusum_alpha_decay`: runs a one-sided downward Page CUSUM
  :math:`S_t = \\max(0, S_{t-1} + (\\mu_z - z_t) - k)` on standardized returns
  with a continuous, cliff-free budget scale ramping from ``1.0`` through
  ``warn_cap_scale`` down to ``quarantine_cap_scale``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

__all__ = [
    "EmpiricalBayesConfig",
    "EmpiricalBayesEstimate",
    "compute_empirical_bayes_sharpe",
    "CusumDecayConfig",
    "CusumDecayState",
    "evaluate_cusum_alpha_decay",
]


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


@dataclass(frozen=True, slots=True)
class EmpiricalBayesConfig:
    """Prior and clipping parameters for Empirical Bayes Sharpe shrinkage."""

    prior_sharpe: float = 0.6
    prior_strength_n_eff: float = 20.0
    min_shrunk_sharpe: float = -2.0
    max_shrunk_sharpe: float = 4.0


@dataclass(frozen=True, slots=True)
class EmpiricalBayesEstimate:
    """Empirical Bayes posterior Sharpe and allocator confidence multiplier."""

    sleeve_id: str
    raw_sharpe: float
    n_eff_trades: float
    shrinkage_weight: float
    posterior_sharpe: float
    confidence_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sleeve_id": str(self.sleeve_id),
            "raw_sharpe": float(self.raw_sharpe),
            "n_eff_trades": float(self.n_eff_trades),
            "shrinkage_weight": float(self.shrinkage_weight),
            "posterior_sharpe": float(self.posterior_sharpe),
            "confidence_scale": float(self.confidence_scale),
        }


def compute_empirical_bayes_sharpe(
    sleeve_id: str,
    raw_sharpe: float,
    n_eff_trades: float,
    *,
    config: EmpiricalBayesConfig | None = None,
) -> EmpiricalBayesEstimate:
    """Shrink raw sleeve Sharpe toward the prior by effective sample size."""
    cfg = config or EmpiricalBayesConfig()
    prior = _finite(cfg.prior_sharpe, 0.6)
    n0 = max(1e-9, _finite(cfg.prior_strength_n_eff, 20.0))
    lo = _finite(cfg.min_shrunk_sharpe, -2.0)
    hi = max(lo, _finite(cfg.max_shrunk_sharpe, 4.0))

    raw = _finite(raw_sharpe, prior)
    n_eff = max(0.0, _finite(n_eff_trades, 0.0))

    weight = n_eff / (n_eff + n0)
    posterior_raw = weight * raw + (1.0 - weight) * prior
    posterior = max(lo, min(hi, posterior_raw))

    # Monotonic bounded multiplier centered at 1.0 when posterior == prior.
    confidence_scale = max(0.25, min(1.25, 1.0 + 0.35 * (posterior - prior)))

    return EmpiricalBayesEstimate(
        sleeve_id=str(sleeve_id),
        raw_sharpe=float(raw),
        n_eff_trades=float(n_eff),
        shrinkage_weight=float(weight),
        posterior_sharpe=float(posterior),
        confidence_scale=float(confidence_scale),
    )


@dataclass(frozen=True, slots=True)
class CusumDecayConfig:
    """Parameters for the one-sided downward Page CUSUM alpha-decay brake."""

    reference_drift_k: float = 0.25
    warn_threshold_h: float = 2.5
    quarantine_threshold_h: float = 4.5
    warn_cap_scale: float = 0.50
    quarantine_cap_scale: float = 0.10
    min_observations: int = 8


@dataclass(frozen=True, slots=True)
class CusumDecayState:
    """Diagnostic state and continuous budget brake from Page CUSUM."""

    sleeve_id: str
    cusum_stat: float
    observations: int
    status: str
    budget_scale: float
    quarantine_required: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sleeve_id": str(self.sleeve_id),
            "cusum_stat": float(self.cusum_stat),
            "observations": int(self.observations),
            "status": str(self.status),
            "budget_scale": float(self.budget_scale),
            "quarantine_required": bool(self.quarantine_required),
        }


def evaluate_cusum_alpha_decay(
    sleeve_id: str,
    standardized_returns: Sequence[float],
    *,
    expected_z: float = 0.0,
    config: CusumDecayConfig | None = None,
) -> CusumDecayState:
    """Evaluate one-sided downward Page CUSUM on standardized sleeve returns.

    Computes :math:`S_t = \\max(0, S_{t-1} + (\\text{expected\\_z} - z_t) - k)`
    and maps :math:`S_T` continuously to ``budget_scale``:

    - ``observations < min_observations``: ``"healthy"``, ``budget_scale = 1.0``;
    - ``S_T <= 0.5 * warn_threshold_h``: ``"healthy"``, ``budget_scale = 1.0``;
    - ``0.5 * h_warn < S_T < h_warn``: ``"healthy"``, smooth ramp ``1.0 -> warn_cap_scale``;
    - ``h_warn <= S_T < h_quar``: ``"warn"``, smooth ramp ``warn_cap_scale -> quarantine_cap_scale``;
    - ``S_T >= h_quar``: ``"quarantine"``, ``budget_scale = quarantine_cap_scale``,
      ``quarantine_required = True`` (requires ``ShadowRunner`` clearance).
    """
    cfg = config or CusumDecayConfig()
    k_drift = max(0.0, _finite(cfg.reference_drift_k, 0.25))
    h_warn = max(1e-6, _finite(cfg.warn_threshold_h, 2.5))
    h_quar = max(h_warn + 1e-6, _finite(cfg.quarantine_threshold_h, 4.5))
    warn_scale = max(0.0, min(1.0, _finite(cfg.warn_cap_scale, 0.50)))
    quar_scale = max(0.0, min(warn_scale, _finite(cfg.quarantine_cap_scale, 0.10)))
    min_obs = max(1, int(cfg.min_observations))
    mu_z = _finite(expected_z, 0.0)

    clean_z = [float(v) for v in standardized_returns if _is_finite_number(v)]
    observations = len(clean_z)

    cusum_stat = 0.0
    for z_val in clean_z:
        cusum_stat = max(0.0, cusum_stat + (mu_z - z_val) - k_drift)

    if observations < min_obs:
        return CusumDecayState(
            sleeve_id=str(sleeve_id),
            cusum_stat=float(cusum_stat),
            observations=observations,
            status="healthy",
            budget_scale=1.0,
            quarantine_required=False,
        )

    ramp_start = 0.5 * h_warn
    if cusum_stat >= h_quar:
        status = "quarantine"
        budget_scale = quar_scale
        quarantine_required = True
    elif cusum_stat >= h_warn:
        status = "warn"
        frac = (cusum_stat - h_warn) / (h_quar - h_warn)
        budget_scale = warn_scale + frac * (quar_scale - warn_scale)
        quarantine_required = False
    elif cusum_stat > ramp_start:
        status = "healthy"
        frac = (cusum_stat - ramp_start) / (h_warn - ramp_start)
        budget_scale = 1.0 + frac * (warn_scale - 1.0)
        quarantine_required = False
    else:
        status = "healthy"
        budget_scale = 1.0
        quarantine_required = False

    budget_scale = max(quar_scale, min(1.0, float(budget_scale)))

    return CusumDecayState(
        sleeve_id=str(sleeve_id),
        cusum_stat=float(cusum_stat),
        observations=observations,
        status=status,
        budget_scale=budget_scale,
        quarantine_required=quarantine_required,
    )
