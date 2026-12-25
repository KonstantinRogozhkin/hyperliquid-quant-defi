"""Promoted-alpha-pool capital graduation policy (Shadow -> Sandbox -> Core).

Lives apart from :mod:`hl_quant.hl_promoted_alpha_pool` so that ``AutopilotConfig`` defaults can be
resolved without importing pandas, the strategy sandbox and the promoted-alpha registry machinery.
:mod:`hl_quant.hl_promoted_alpha_pool` re-exports both names for backward compatibility.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

__all__ = ["MODEL_UNIVERSE_FILE", "PromotedPoolGraduationPolicy", "load_promoted_pool_graduation_policy"]

# The day's coins of the pool's models, next to model_tracker.json; the market fetch loads their history.
MODEL_UNIVERSE_FILE = "model_universe.json"


def _f(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


@dataclass(frozen=True, slots=True)
class PromotedPoolGraduationPolicy:
    """Fail-closed 3-stage Autopilot capital graduation policy: Shadow (0%) -> Sandbox (7d+) -> Core (14d+).

    Each stage also needs the pool's live mean return to stand ``*_min_tstat`` standard errors above
    zero: a Sharpe over two days cleared the old 48h gate by chance."""

    sandbox_weight_cap: float = 0.06
    core_weight_cap: float = 0.15
    min_active_models: int = 3
    sandbox_min_models: int = 2
    sandbox_min_hours: float = 168.0
    sandbox_min_sharpe: float = 0.50
    sandbox_min_tstat: float = 1.5
    sandbox_max_dd_pct: float = 4.0
    sandbox_max_abs_btc_beta: float = 0.20
    core_min_models: int = 3
    core_min_hours: float = 336.0
    core_min_sharpe: float = 1.00
    core_min_tstat: float = 2.0
    core_max_dd_pct: float = 3.5
    core_max_abs_btc_beta: float = 0.15

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> PromotedPoolGraduationPolicy:
        if not isinstance(raw, Mapping):
            return cls()
        defaults = cls()
        sb_cap = min(0.25, max(0.0, _f(raw.get("sandbox_weight_cap"), defaults.sandbox_weight_cap)))
        core_cap = min(0.35, max(sb_cap, _f(raw.get("core_weight_cap"), defaults.core_weight_cap)))
        sb_h = max(24.0, _f(raw.get("sandbox_min_hours"), defaults.sandbox_min_hours))
        core_h = max(sb_h, _f(raw.get("core_min_hours"), defaults.core_min_hours))
        return cls(
            sandbox_weight_cap=sb_cap,
            core_weight_cap=core_cap,
            min_active_models=max(1, int(_f(raw.get("min_active_models"), defaults.min_active_models))),
            sandbox_min_models=max(1, int(_f(raw.get("sandbox_min_models"), defaults.sandbox_min_models))),
            sandbox_min_hours=sb_h,
            sandbox_min_sharpe=_f(raw.get("sandbox_min_sharpe"), defaults.sandbox_min_sharpe),
            sandbox_min_tstat=max(0.0, _f(raw.get("sandbox_min_tstat"), defaults.sandbox_min_tstat)),
            sandbox_max_dd_pct=max(0.5, min(20.0, _f(raw.get("sandbox_max_dd_pct"), defaults.sandbox_max_dd_pct))),
            sandbox_max_abs_btc_beta=max(
                0.05, min(0.50, _f(raw.get("sandbox_max_abs_btc_beta"), defaults.sandbox_max_abs_btc_beta))
            ),
            core_min_models=max(1, int(_f(raw.get("core_min_models"), defaults.core_min_models))),
            core_min_hours=core_h,
            core_min_sharpe=_f(raw.get("core_min_sharpe"), defaults.core_min_sharpe),
            core_min_tstat=max(0.0, _f(raw.get("core_min_tstat"), defaults.core_min_tstat)),
            core_max_dd_pct=max(0.5, min(20.0, _f(raw.get("core_max_dd_pct"), defaults.core_max_dd_pct))),
            core_max_abs_btc_beta=max(
                0.05, min(0.50, _f(raw.get("core_max_abs_btc_beta"), defaults.core_max_abs_btc_beta))
            ),
        )


def load_promoted_pool_graduation_policy(config_root: Path | None = None) -> PromotedPoolGraduationPolicy:
    """Load declarative ``promoted_alpha_pool_graduation`` policy from ``config/strategies/autopilot.yaml``."""
    try:
        from hl_quant.common.config_loader import load_strategy_config

        doc = load_strategy_config("autopilot", config_root=config_root)
        sec = doc.get("promoted_alpha_pool_graduation") if isinstance(doc, dict) else None
        if isinstance(sec, Mapping):
            return PromotedPoolGraduationPolicy.from_mapping(sec)
    except Exception:
        pass
    return PromotedPoolGraduationPolicy()
