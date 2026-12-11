"""Shared cross-layer utilities for Hyperliquid Quant DeFi (ADR-003).

``num`` and ``io`` are stdlib-only and imported eagerly. The ``config_loader``
re-exports are resolved lazily (PEP 562) because ``config_loader`` imports
``portfolio``/``shadow``/``central_treasury``: an eager import here would create
an import cycle as soon as one of those packages depends on
``hl_quant.common.num`` / ``hl_quant.common.io``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float

if TYPE_CHECKING:
    from hl_quant.common.config_loader import (
        ALLOWED_ENV_CONFIGS,
        ALLOWED_STRATEGY_CONFIGS,
        EXECUTION_TOGGLE_KEYS,
        SECURITY_PROTECTED_CONFIG_KEYS,
        ConfigSecurityError,
        build_autopilot_cli_args_from_config,
        build_eligibility_policy_from_config,
        build_optimizer_config_from_config,
        build_promotion_policy_from_config,
        build_treasury_config_from_config,
        build_unified_portfolio_promotion_policy_from_config,
        build_yield_target_config_from_config,
        default_config_root,
        load_env_config,
        load_instruments_config,
        load_strategy_config,
        load_yaml_config,
    )

_CONFIG_LOADER_EXPORTS: frozenset[str] = frozenset(
    {
        "ALLOWED_ENV_CONFIGS",
        "ALLOWED_STRATEGY_CONFIGS",
        "EXECUTION_TOGGLE_KEYS",
        "SECURITY_PROTECTED_CONFIG_KEYS",
        "ConfigSecurityError",
        "default_config_root",
        "load_yaml_config",
        "load_instruments_config",
        "load_strategy_config",
        "load_env_config",
        "build_eligibility_policy_from_config",
        "build_optimizer_config_from_config",
        "build_treasury_config_from_config",
        "build_yield_target_config_from_config",
        "build_promotion_policy_from_config",
        "build_unified_portfolio_promotion_policy_from_config",
        "build_autopilot_cli_args_from_config",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve ``config_loader`` re-exports (PEP 562)."""
    if name in _CONFIG_LOADER_EXPORTS:
        from hl_quant.common import config_loader

        value = getattr(config_loader, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOWED_ENV_CONFIGS",
    "ALLOWED_STRATEGY_CONFIGS",
    "EXECUTION_TOGGLE_KEYS",
    "SECURITY_PROTECTED_CONFIG_KEYS",
    "ConfigSecurityError",
    "default_config_root",
    "load_yaml_config",
    "load_instruments_config",
    "load_strategy_config",
    "load_env_config",
    "build_eligibility_policy_from_config",
    "build_optimizer_config_from_config",
    "build_treasury_config_from_config",
    "build_yield_target_config_from_config",
    "build_promotion_policy_from_config",
    "build_unified_portfolio_promotion_policy_from_config",
    "build_autopilot_cli_args_from_config",
    "as_float",
    "as_int",
    "opt_finite_float",
    "read_json_safe",
    "write_json_atomic",
]
