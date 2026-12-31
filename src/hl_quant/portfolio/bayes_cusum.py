"""One-sided Page CUSUM alpha-decay brake.

Pure stdlib math module (zero I/O, zero network, zero storage/SDK dependencies):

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

from hl_quant.common.num import as_float

__all__ = [
    "CusumDecayConfig",
    "CusumDecayState",
    "evaluate_cusum_alpha_decay",
]


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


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
      ``quarantine_required = True`` (requires a fresh paper track record).
    """
    cfg = config or CusumDecayConfig()
    k_drift = max(0.0, as_float(cfg.reference_drift_k, 0.25))
    h_warn = max(1e-6, as_float(cfg.warn_threshold_h, 2.5))
    h_quar = max(h_warn + 1e-6, as_float(cfg.quarantine_threshold_h, 4.5))
    warn_scale = max(0.0, min(1.0, as_float(cfg.warn_cap_scale, 0.50)))
    quar_scale = max(0.0, min(warn_scale, as_float(cfg.quarantine_cap_scale, 0.10)))
    min_obs = max(1, int(cfg.min_observations))
    mu_z = as_float(expected_z, 0.0)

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
