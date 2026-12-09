"""Shared cross-layer utilities for Hyperliquid Quant DeFi (ADR-003)."""

from __future__ import annotations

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
]
