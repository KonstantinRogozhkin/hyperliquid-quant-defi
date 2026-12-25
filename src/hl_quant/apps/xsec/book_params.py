"""Scheduler parameters of the XS paper books: one set of values for every tick that builds their configs.

The standalone jobs get these parameters as CLI flags. The meta-combiner, its exit-only stop tick and the
live stop watch build the configs in code and read the same names here: an env var, else the default of
``config/strategies/scheduler_defaults.yaml``.
"""

from __future__ import annotations

from dataclasses import replace
import math

from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.common.config_loader import load_scheduler_param_defaults
from hl_quant.common.env import env_str


def _dispersion_params(prefix: str) -> dict[str, str]:
    return {
        "target_gross_leverage": f"{prefix}_GROSS_LEV",
        "per_leg_margin_leverage": f"{prefix}_MARGIN_LEV",
        "min_oi_usd": f"{prefix}_MIN_OI_USD",
        "min_day_vol_usd": f"{prefix}_MIN_VOL_USD",
        "max_impact_spread_bps": f"{prefix}_MAX_IMPACT_BPS",
        "rebalance_interval_hours": f"{prefix}_REBAL_HOURS",
        "weight_ema_alpha": f"{prefix}_EMA_ALPHA",
        "rebalance_deadband_frac": f"{prefix}_DEADBAND_FRAC",
        "margin_buffer_share": "HL_XS_MARGIN_BUFFER_SHARE",
    }


# strategy id -> config field -> parameter name. The three liquidity gates of xsec_alpha_paper have no YAML
# default (it depends on HL_XSEC_USE_RL_ENSEMBLE): without an env var they keep the value of the code config.
BOOK_PARAMS: dict[str, dict[str, str]] = {
    "xsec_alpha_paper": {
        "target_gross_leverage": "HL_XSEC_ALPHA_GROSS_LEV",
        "per_leg_margin_leverage": "HL_XSEC_ALPHA_MARGIN_LEV",
        "min_oi_usd": "HL_XSEC_ALPHA_MIN_OI_USD",
        "min_day_vol_usd": "HL_XSEC_ALPHA_MIN_VOL_USD",
        "max_impact_spread_bps": "HL_XSEC_ALPHA_MAX_IMPACT_BPS",
        "rebalance_interval_hours": "HL_XSEC_ALPHA_REBAL_HOURS",
        "funding_shock_weight": "HL_XSEC_ALPHA_FSHOCK_WEIGHT",
        "premium_disloc_weight": "HL_XSEC_ALPHA_PDISLOC_WEIGHT",
        "margin_buffer_share": "HL_XSEC_ALPHA_MARGIN_BUFFER_SHARE",
    },
    "xs_funding_shock_paper": _dispersion_params("HL_XS_FSHOCK"),
    "xs_session_vol_paper": _dispersion_params("HL_XS_SVOL"),
    "xs_clv_pressure_paper": _dispersion_params("HL_XS_CLV"),
    "xs_funding_vr_paper": _dispersion_params("HL_XS_FVR"),
    "promoted_alpha_pool_paper": {
        "target_gross_leverage": "HL_PROMOTED_POOL_GROSS_LEV",
        "rebalance_interval_hours": "HL_PROMOTED_POOL_REBAL_HOURS",
    },
}


def with_book_params(cfg: XSecAlphaConfig) -> XSecAlphaConfig:
    """``cfg`` with the scheduler parameters of its book on top. A value that is not a number stops the tick."""
    defaults = load_scheduler_param_defaults()
    values: dict[str, float] = {}
    for field, name in BOOK_PARAMS.get(cfg.strategy_id, {}).items():
        raw = env_str(name, defaults.get(name, ""))
        if not raw:
            continue
        try:
            values[field] = float(raw)
        except ValueError:
            values[field] = math.nan
        if not math.isfinite(values[field]):
            raise ValueError(f"xs_book_param_not_a_number:{name}={raw!r}")
    return replace(cfg, **values)
