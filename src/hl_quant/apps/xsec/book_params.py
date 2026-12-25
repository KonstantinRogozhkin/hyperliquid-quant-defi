"""Scheduler parameters of the XS paper books: one set of values for every tick that builds their configs.

The standalone jobs get these parameters as CLI flags. The meta-combiner, its exit-only stop tick and the
live stop watch build the configs in code and read the same names here: an env var, else the default in the
book's own section of ``config/strategies/scheduler_defaults.yaml``.
"""

from __future__ import annotations

from dataclasses import replace
import math

from hl_quant.alpha.xsec.config import XSecAlphaConfig, default_rl_alpha_ensemble_config
from hl_quant.common.config_loader import load_scheduler_param_defaults, load_strategy_config
from hl_quant.common.env import env_str, xsec_use_rl_ensemble

# Last words of a parameter name -> config field.
_FIELDS: dict[str, str] = {
    "GROSS_LEV": "target_gross_leverage",
    "MARGIN_LEV": "per_leg_margin_leverage",
    "MIN_OI_USD": "min_oi_usd",
    "MIN_VOL_USD": "min_day_vol_usd",
    "MAX_IMPACT_BPS": "max_impact_spread_bps",
    "REBAL_HOURS": "rebalance_interval_hours",
    "EMA_ALPHA": "weight_ema_alpha",
    "DEADBAND_FRAC": "rebalance_deadband_frac",
    "FSHOCK_WEIGHT": "funding_shock_weight",
    "PDISLOC_WEIGHT": "premium_disloc_weight",
    "MARGIN_BUFFER_SHARE": "margin_buffer_share",
}
# Parameters outside the book's own section, by the prefix of its names: the four dispersion books share one
# margin buffer; the liquidity gates of xsec_alpha_paper have no YAML default (it depends on
# HL_XSEC_USE_RL_ENSEMBLE), so without an env var they keep the value of the code config.
_EXTRA: dict[str, tuple[str, ...]] = {
    "HL_XS_": ("HL_XS_MARGIN_BUFFER_SHARE",),
    "HL_XSEC_ALPHA_": ("HL_XSEC_ALPHA_MIN_OI_USD", "HL_XSEC_ALPHA_MIN_VOL_USD", "HL_XSEC_ALPHA_MAX_IMPACT_BPS"),
}


def book_params(strategy_id: str) -> dict[str, str]:
    """Config field -> parameter name of one book."""
    names: list[str] = list(load_strategy_config("scheduler_defaults")["jobs"].get(strategy_id) or [])
    for prefix, extra in _EXTRA.items():
        if any(name.startswith(prefix) for name in names):
            names += extra
    return {field: name for name in names for last, field in _FIELDS.items() if name.endswith(f"_{last}")}


def with_book_params(cfg: XSecAlphaConfig) -> XSecAlphaConfig:
    """``cfg`` with the scheduler parameters of its book on top. A value that is not a number stops the tick."""
    defaults = load_scheduler_param_defaults()
    values: dict[str, float] = {}
    for field, name in book_params(cfg.strategy_id).items():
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


def xsec_alpha_config() -> XSecAlphaConfig:
    return default_rl_alpha_ensemble_config() if xsec_use_rl_ensemble() else XSecAlphaConfig()
