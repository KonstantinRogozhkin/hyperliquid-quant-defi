"""Safe, typed declarative YAML configuration loader (ADR-003).

Loads versioned YAML profiles from ``config/`` using strictly ``yaml.safe_load``
and enforces immutable security guards:
- Rejects protected keys overriding endpoints, signing/auth secrets, risk hard-stops,
  or runtime execution opt-in env flags (:data:`SECURITY_PROTECTED_CONFIG_KEYS`).
- Rejects any non-``False`` value for ``enable_testnet_execution`` or
  ``enable_mainnet_execution`` (:data:`EXECUTION_TOGGLE_KEYS`).
- Enforces strict allowlists and canonical path containment on profile names.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

import yaml

from hl_quant.central_treasury import CentralTreasuryConfig
from hl_quant.instrument_registry import EligibilityPolicy, canonicalize_coin
from hl_quant.portfolio.yield_target import YieldTargetConfig
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from hl_quant.shadow.promotion_gate import UnifiedPortfolioPromotionPolicy
from hl_quant.shadow_runner import PromotionPolicy

__all__ = [
    "ALLOWED_ENV_CONFIGS",
    "ALLOWED_STRATEGY_CONFIGS",
    "EXECUTION_TOGGLE_KEYS",
    "SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS",
    "SECURITY_PROTECTED_CONFIG_KEYS",
    "ConfigSecurityError",
    "default_config_root",
    "load_yaml_config",
    "load_instruments_config",
    "load_strategy_config",
    "load_env_config",
    "load_scheduler_param_defaults",
    "build_eligibility_policy_from_config",
    "build_optimizer_config_from_config",
    "build_treasury_config_from_config",
    "build_yield_target_config_from_config",
    "build_promotion_policy_from_config",
    "build_unified_portfolio_promotion_policy_from_config",
    "build_autopilot_cli_args_from_config",
]


class ConfigSecurityError(ValueError):
    """Raised when a declarative YAML config violates an immutable security guard."""


SECURITY_PROTECTED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "testnet_api_url",
        "api_url",
        "base_url",
        "hl_enable_testnet_execution",
        "hl_allow_mainnet_micro_execution",
        "require_agent_wallet",
        "manual_ack_required",
        "max_capital_loss_pct",
        "private_key",
        "hl_auth_secret",
        "hl_admin_wallets",
        "hl_metrics_bearer_token",
        "account_address",
        "bot_token",
    }
)
EXECUTION_TOGGLE_KEYS: frozenset[str] = frozenset(
    {"enable_testnet_execution", "enable_mainnet_execution"}
)
# Env-var name fragments (matched case-insensitively as substrings) that may NEVER receive a
# default from ``config/strategies/scheduler_defaults.yaml``: execution opt-in and job gates,
# testnet/mainnet routing, kill-switch / circuit-breaker / capital-loss stops, credentials and
# worker infrastructure. Applied on top of :data:`SECURITY_PROTECTED_CONFIG_KEYS`.
SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS: frozenset[str] = frozenset(
    {
        "hl_enable_",
        "hl_use_",
        "hl_allow_",
        "testnet",
        "mainnet",
        "execution",
        "kill",
        "circuit",
        "breaker",
        "capital_loss",
        "drawdown",
        "private",
        "secret",
        "token",
        "password",
        "mnemonic",
        "api_key",
        "auth",
        "wallet",
        "address",
        "url",
        "endpoint",
        "admin",
        "telegram",
        "hl_data_dir",
        "hl_worker_",
        "hl_env_profile",
    }
)
ALLOWED_STRATEGY_CONFIGS: frozenset[str] = frozenset(
    {"autopilot", "mm_hip3", "unified_portfolio", "shadow_promotion", "scheduler_defaults"}
)
ALLOWED_ENV_CONFIGS: frozenset[str] = frozenset({"paper", "testnet", "mainnet"})

_VALID_WORKER_PLANES: frozenset[str] = frozenset({"all", "execution", "batch"})
_SAFE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SCHEDULER_ENV_NAME_RE = re.compile(r"^HL_[A-Z0-9_]+$")
_SCHEDULER_DEFAULTS_TOP_KEYS: frozenset[str] = frozenset({"version", "strategy_id", "jobs"})
_HEX_SECRET_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_BOT_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")


def default_config_root() -> Path:
    """Return the canonical repository ``config/`` directory."""
    return Path(__file__).resolve().parents[3] / "config"


def _resolve_root(config_root: Path | None) -> Path:
    return Path(config_root) if config_root is not None else default_config_root()


def _matches_any(norm_key: str, tokens: frozenset[str]) -> bool:
    return norm_key in tokens or any(tok in norm_key for tok in tokens)


def _validate_yaml_tree(val: Any, path: str = "") -> Any:
    """Recursively enforce security keys, execution-toggle false invariants, and finiteness."""
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"non_finite_config_value:{path}")
        return val
    if isinstance(val, str):
        if _HEX_SECRET_RE.search(val) or _BOT_TOKEN_RE.search(val):
            raise ConfigSecurityError(f"secret_like_config_value:{path}")
        return val
    if isinstance(val, Mapping):
        clean: dict[str, Any] = {}
        for raw_key, child in val.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(f"invalid_config_key:{path}:{raw_key!r}")
            norm_key = raw_key.strip().lower()
            child_path = f"{path}.{raw_key}" if path else raw_key
            if _matches_any(norm_key, SECURITY_PROTECTED_CONFIG_KEYS):
                raise ConfigSecurityError(f"security_protected_config_key:{child_path}")
            if _matches_any(norm_key, EXECUTION_TOGGLE_KEYS) and child is not False:
                raise ConfigSecurityError(f"execution_toggle_must_be_false:{child_path}={child!r}")
            clean[raw_key] = _validate_yaml_tree(child, child_path)
        return clean
    if isinstance(val, list):
        return [_validate_yaml_tree(item, f"{path}[{idx}]") for idx, item in enumerate(val)]
    raise ValueError(f"unsupported_config_type:{path}:{type(val).__name__}")


def _validate_safe_name(name: str, *, allowlist: frozenset[str], kind: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"invalid_{kind}_name:{name!r}")
    if ".." in name or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"path_traversal_rejected:{kind}:{name!r}")
    if not _SAFE_NAME_RE.match(name) or name not in allowlist:
        raise ValueError(f"disallowed_{kind}_name:{name!r} (allowed: {sorted(allowlist)})")
    return name


def _resolve_contained_yaml(base_dir: Path, stem: str) -> Path:
    resolved_dir = base_dir.resolve()
    candidate = (resolved_dir / f"{stem}.yaml").resolve()
    if candidate.parent != resolved_dir:
        raise ValueError(f"path_escape_rejected:{candidate}")
    return candidate


def _req_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    raw = parent.get(key)
    if not isinstance(raw, Mapping):
        raise ValueError(f"missing_or_invalid_section:{key}")
    return raw


def _req_float(section: Mapping[str, Any], key: str, default: float) -> float:
    raw = section.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"invalid_float_field:{key}={raw!r}")
    fval = float(raw)
    if not math.isfinite(fval):
        raise ValueError(f"non_finite_float_field:{key}={raw!r}")
    return fval


def _req_int(section: Mapping[str, Any], key: str, default: int) -> int:
    raw = section.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"invalid_int_field:{key}={raw!r}")
    return int(raw)


def _req_bool(section: Mapping[str, Any], key: str, default: bool) -> bool:
    raw = section.get(key, default)
    if not isinstance(raw, bool):
        raise ValueError(f"invalid_bool_field:{key}={raw!r}")
    return raw


# --------------------------------------------------------------------------- Public Loaders


_YAML_CACHE_LOCK = threading.Lock()
_YAML_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_YAML_CACHE_MAX = 128


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Safely load and security-validate a single YAML mapping file (mtime-cached)."""
    file_path = Path(path)
    try:
        st = file_path.stat()
    except OSError as exc:
        raise FileNotFoundError(f"config file not found: {file_path}") from exc
    if not file_path.is_file():
        raise FileNotFoundError(f"config file not found: {file_path}")
    cache_key = (str(file_path.resolve()), st.st_mtime_ns, st.st_size)
    with _YAML_CACHE_LOCK:
        cached = _YAML_CACHE.get(cache_key)
    if cached is not None:
        return copy.deepcopy(cached)
    parsed = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"YAML root must be a mapping: {file_path}")
    validated = _validate_yaml_tree(parsed)
    assert isinstance(validated, dict)
    with _YAML_CACHE_LOCK:
        if len(_YAML_CACHE) >= _YAML_CACHE_MAX:
            _YAML_CACHE.clear()
        _YAML_CACHE[cache_key] = copy.deepcopy(validated)
    return validated


def load_instruments_config(config_root: Path | None = None) -> dict[str, Any]:
    """Load ``config/instruments.yaml``."""
    return load_yaml_config(_resolve_contained_yaml(_resolve_root(config_root), "instruments"))


def load_strategy_config(name: str, config_root: Path | None = None) -> dict[str, Any]:
    """Load an allowlisted strategy YAML from ``config/strategies/<name>.yaml``."""
    safe_name = _validate_safe_name(name, allowlist=ALLOWED_STRATEGY_CONFIGS, kind="strategy")
    return load_yaml_config(_resolve_contained_yaml(_resolve_root(config_root) / "strategies", safe_name))


def load_env_config(env_name: str, config_root: Path | None = None) -> dict[str, Any]:
    """Load an allowlisted environment profile from ``config/envs/<env_name>.yaml``."""
    safe_env = _validate_safe_name(env_name, allowlist=ALLOWED_ENV_CONFIGS, kind="env")
    doc = load_yaml_config(_resolve_contained_yaml(_resolve_root(config_root) / "envs", safe_env))
    mode = str(doc.get("mode") or "").strip().lower()
    if mode != safe_env:
        raise ValueError(f"env_mode_mismatch: expected {safe_env!r}, got {mode!r}")
    plane = str(doc.get("worker_plane") or "all").strip().lower()
    if plane not in _VALID_WORKER_PLANES:
        raise ValueError(f"invalid_worker_plane:{plane!r}")
    if doc.get("enable_testnet_execution") is not False:
        raise ConfigSecurityError("env_config_requires_enable_testnet_execution_false")
    if doc.get("enable_mainnet_execution") is not False:
        raise ConfigSecurityError("env_config_requires_enable_mainnet_execution_false")
    if safe_env == "mainnet" and doc.get("read_only") is not True:
        raise ConfigSecurityError("mainnet_env_config_requires_read_only_true")
    return doc


def load_scheduler_param_defaults(config_root: Path | None = None) -> dict[str, str]:
    """Load the flat ``{ENV_NAME: default}`` map from ``config/strategies/scheduler_defaults.yaml``.

    The scheduler resolves each parameter as ``os.environ.get(ENV_NAME, default)``, so an
    explicitly set env var (even an empty one) always wins over this file. Guards on top of
    :func:`load_yaml_config` (which already rejects :data:`SECURITY_PROTECTED_CONFIG_KEYS`,
    non-``False`` execution toggles and secret-like values):

    - only the ``version`` / ``strategy_id`` / ``jobs`` top-level keys are accepted;
    - keys must be ``HL_*`` env names and must not contain any
      :data:`SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS` fragment (``ConfigSecurityError``);
    - values must be strings (passed verbatim to the CLI; no YAML float coercion);
    - each env name may be defined only once across all sections.
    """
    doc = load_strategy_config("scheduler_defaults", config_root=config_root)
    unknown_top = sorted(set(doc) - _SCHEDULER_DEFAULTS_TOP_KEYS)
    if unknown_top:
        raise ValueError(f"unknown_scheduler_defaults_keys:{unknown_top}")
    if doc.get("strategy_id") != "scheduler_defaults":
        raise ValueError(f"scheduler_defaults_strategy_id_mismatch:{doc.get('strategy_id')!r}")
    sections = _req_mapping(doc, "jobs")
    out: dict[str, str] = {}
    for section_name, params in sections.items():
        if not _SAFE_NAME_RE.match(str(section_name)):
            raise ValueError(f"invalid_scheduler_defaults_section:{section_name!r}")
        if not isinstance(params, Mapping):
            raise ValueError(f"invalid_scheduler_defaults_section_body:{section_name}")
        for env_name, default in params.items():
            where = f"jobs.{section_name}.{env_name}"
            if not isinstance(env_name, str) or not _SCHEDULER_ENV_NAME_RE.match(env_name):
                raise ValueError(f"invalid_scheduler_env_name:{where}")
            norm = env_name.lower()
            if _matches_any(norm, SECURITY_PROTECTED_CONFIG_KEYS) or _matches_any(
                norm, SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS
            ):
                raise ConfigSecurityError(f"scheduler_default_for_protected_env:{where}")
            if not isinstance(default, str):
                raise ValueError(f"scheduler_default_must_be_string:{where}={default!r}")
            if env_name in out:
                raise ValueError(f"duplicate_scheduler_default:{where}")
            out[env_name] = default
    return out


# --------------------------------------------------------------------------- Typed Builders


def build_eligibility_policy_from_config(config_root: Path | None = None) -> EligibilityPolicy:
    """Build a canonical :class:`EligibilityPolicy` from ``config/instruments.yaml``."""
    doc = load_instruments_config(config_root=config_root)
    sec = _req_mapping(doc, "default_eligibility_policy")
    raw_bl = list(doc.get("toxic_blacklist") or [])
    if isinstance(sec.get("blacklist"), list):
        raw_bl.extend(sec["blacklist"])
    blacklist = frozenset(canon for sym in raw_bl if (canon := canonicalize_coin(str(sym))))
    d = EligibilityPolicy()
    return EligibilityPolicy(
        min_oi_usd=_req_float(sec, "min_oi_usd", d.min_oi_usd),
        min_day_vol_usd=_req_float(sec, "min_day_vol_usd", d.min_day_vol_usd),
        max_impact_spread_bps=_req_float(sec, "max_impact_spread_bps", d.max_impact_spread_bps),
        require_impact_spread=_req_bool(sec, "require_impact_spread", d.require_impact_spread),
        allow_hip3=_req_bool(sec, "allow_hip3", d.allow_hip3),
        hip3_growth_only=_req_bool(sec, "hip3_growth_only", d.hip3_growth_only),
        block_off_hours_tradfi=_req_bool(sec, "block_off_hours_tradfi", d.block_off_hours_tradfi),
        blacklist=blacklist,
    )


def build_optimizer_config_from_config(config_root: Path | None = None) -> PortfolioOptimizerConfig:
    """Build :class:`PortfolioOptimizerConfig` from ``config/strategies/unified_portfolio.yaml``."""
    sec = _req_mapping(load_strategy_config("unified_portfolio", config_root=config_root), "optimizer")
    d = PortfolioOptimizerConfig()
    return PortfolioOptimizerConfig(
        risk_aversion_lambda=_req_float(sec, "risk_aversion_lambda", d.risk_aversion_lambda),
        tc_aversion_gamma=_req_float(sec, "tc_aversion_gamma", d.tc_aversion_gamma),
        default_one_way_cost_bps=_req_float(sec, "default_one_way_cost_bps", d.default_one_way_cost_bps),
        max_coin_weight=_req_float(sec, "max_coin_weight", d.max_coin_weight),
        max_gross_leverage=_req_float(sec, "max_gross_leverage", d.max_gross_leverage),
        max_net_dollar_frac=_req_float(sec, "max_net_dollar_frac", d.max_net_dollar_frac),
        max_net_beta=_req_float(sec, "max_net_beta", d.max_net_beta),
        max_directional_sleeve_weight=_req_float(
            sec, "max_directional_sleeve_weight", d.max_directional_sleeve_weight
        ),
        min_trade_notional_usd=_req_float(sec, "min_trade_notional_usd", d.min_trade_notional_usd),
        max_iterations=_req_int(sec, "max_iterations", d.max_iterations),
        tol=_req_float(sec, "tol", d.tol),
        cov_ridge=_req_float(sec, "cov_ridge", d.cov_ridge),
        cap_to_intent_notional=_req_bool(sec, "cap_to_intent_notional", d.cap_to_intent_notional),
    )


def build_treasury_config_from_config(config_root: Path | None = None) -> CentralTreasuryConfig:
    """Build :class:`CentralTreasuryConfig` from ``config/strategies/unified_portfolio.yaml``."""
    sec = _req_mapping(load_strategy_config("unified_portfolio", config_root=config_root), "treasury")
    d = CentralTreasuryConfig()
    return CentralTreasuryConfig(
        default_cross_leverage=_req_float(sec, "default_cross_leverage", d.default_cross_leverage),
        hip3_isolated_leverage=_req_float(sec, "hip3_isolated_leverage", d.hip3_isolated_leverage),
        margin_safety_buffer_frac=_req_float(sec, "margin_safety_buffer_frac", d.margin_safety_buffer_frac),
        max_hlp_weight=_req_float(sec, "max_hlp_weight", d.max_hlp_weight),
        target_hlp_weight=_req_float(sec, "target_hlp_weight", d.target_hlp_weight),
        max_daily_hlp_inflow_weight=_req_float(
            sec, "max_daily_hlp_inflow_weight", d.max_daily_hlp_inflow_weight
        ),
        hlp_lockup_hours=_req_float(sec, "hlp_lockup_hours", d.hlp_lockup_hours),
        max_yield_stack_weight=_req_float(sec, "max_yield_stack_weight", d.max_yield_stack_weight),
        min_yield_stack_liq_buffer_pct=_req_float(
            sec, "min_yield_stack_liq_buffer_pct", d.min_yield_stack_liq_buffer_pct
        ),
        default_tier0_apr_pct=_req_float(sec, "default_tier0_apr_pct", d.default_tier0_apr_pct),
        default_hlp_apr_pct=_req_float(sec, "default_hlp_apr_pct", d.default_hlp_apr_pct),
    )


def build_promotion_policy_from_config(config_root: Path | None = None) -> PromotionPolicy:
    """Build :class:`PromotionPolicy` from ``config/strategies/shadow_promotion.yaml``."""
    sec = _req_mapping(
        load_strategy_config("shadow_promotion", config_root=config_root), "promotion_policy"
    )
    d = PromotionPolicy()
    raw_lags = sec.get("hac_max_lags")
    hac_lags = None if raw_lags is None else _req_int(sec, "hac_max_lags", 0)
    return PromotionPolicy(
        min_clean_hours=_req_float(sec, "min_clean_hours", d.min_clean_hours),
        min_closed_trades=_req_int(sec, "min_closed_trades", d.min_closed_trades),
        min_sharpe_delta=_req_float(sec, "min_sharpe_delta", d.min_sharpe_delta),
        min_paired_tstat=_req_float(sec, "min_paired_tstat", d.min_paired_tstat),
        max_dd_degradation_pct=_req_float(sec, "max_dd_degradation_pct", d.max_dd_degradation_pct),
        require_zero_critical_breaches=_req_bool(
            sec, "require_zero_critical_breaches", d.require_zero_critical_breaches
        ),
        use_hac_tstat=_req_bool(sec, "use_hac_tstat", d.use_hac_tstat),
        hac_max_lags=hac_lags,
        apply_multiple_testing_correction=_req_bool(
            sec, "apply_multiple_testing_correction", d.apply_multiple_testing_correction
        ),
        n_interim_looks=_req_int(sec, "n_interim_looks", d.n_interim_looks),
    )


def build_yield_target_config_from_config(config_root: Path | None = None) -> YieldTargetConfig:
    """Build :class:`YieldTargetConfig` from ``config/strategies/unified_portfolio.yaml``."""
    doc = load_strategy_config("unified_portfolio", config_root=config_root)
    opt_sec = opt_raw if isinstance(opt_raw := doc.get("optimizer"), Mapping) else {}
    yt_sec = yt_raw if isinstance(yt_raw := doc.get("yield_target"), Mapping) else {}
    d = YieldTargetConfig()
    return YieldTargetConfig(
        target_net_apy_pct=_req_float(yt_sec, "target_net_apy_pct", d.target_net_apy_pct),
        max_gross_leverage=max(2.0, _req_float(opt_sec, "max_gross_leverage", d.max_gross_leverage)),
        assumed_rebalances_per_year=_req_float(
            yt_sec, "assumed_rebalances_per_year", d.assumed_rebalances_per_year
        ),
        one_way_cost_bps=_req_float(opt_sec, "default_one_way_cost_bps", d.one_way_cost_bps),
    )


def build_unified_portfolio_promotion_policy_from_config(
    config_root: Path | None = None,
) -> UnifiedPortfolioPromotionPolicy:
    """Build :class:`UnifiedPortfolioPromotionPolicy` from ``config/strategies/unified_portfolio.yaml``."""
    sec = _req_mapping(
        load_strategy_config("unified_portfolio", config_root=config_root), "promotion_gate"
    )
    d = UnifiedPortfolioPromotionPolicy()
    return UnifiedPortfolioPromotionPolicy(
        min_clean_shadow_ticks=_req_int(sec, "min_clean_shadow_ticks", d.min_clean_shadow_ticks),
        min_clean_hours=_req_float(sec, "min_clean_hours", d.min_clean_hours),
        max_clean_step_gap_hours=_req_float(
            sec, "max_clean_step_gap_hours", d.max_clean_step_gap_hours
        ),
        min_pretrade_netting_efficiency_pct=_req_float(
            sec, "min_pretrade_netting_efficiency_pct", d.min_pretrade_netting_efficiency_pct
        ),
        min_cumulative_fee_savings_usd=_req_float(
            sec, "min_cumulative_fee_savings_usd", d.min_cumulative_fee_savings_usd
        ),
        max_optimizer_latency_p99_ms=_req_float(
            sec, "max_optimizer_latency_p99_ms", d.max_optimizer_latency_p99_ms
        ),
        max_weight_l1_drift_vs_autopilot=_req_float(
            sec, "max_weight_l1_drift_vs_autopilot", d.max_weight_l1_drift_vs_autopilot
        ),
        require_zero_hard_violations=_req_bool(
            sec, "require_zero_hard_violations", d.require_zero_hard_violations
        ),
        require_reconciliation_parity=_req_bool(
            sec, "require_reconciliation_parity", d.require_reconciliation_parity
        ),
    )


def _normalize_cli_flag(raw_flag: str) -> str:
    flag = raw_flag.strip()
    if not flag:
        raise ValueError("empty_cli_flag")
    return flag if flag.startswith("--") else f"--{flag}"


def _resolve_env_bool(env: Mapping[str, str], env_key: str | None, default: bool) -> bool:
    if not env_key:
        return default
    raw = env.get(env_key)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def build_autopilot_cli_args_from_config(
    environ: Mapping[str, str] | None = None,
    config_root: Path | None = None,
) -> list[str]:
    """Build Autopilot Typer CLI flag/value tokens from ``config/strategies/autopilot.yaml``.

    Preserves exact env-var override precedence:
    - ``value_flags``: ``environ.get(spec['env'], str(spec['default']))``
    - ``bool_flags``: ``_resolve_env_bool(environ, spec.get('env'), bool(spec['default']))``
    """
    doc = load_strategy_config("autopilot", config_root=config_root)
    value_flags = _req_mapping(doc, "value_flags")
    bool_flags = _req_mapping(doc, "bool_flags")
    env: Mapping[str, str] = os.environ if environ is None else environ

    args: list[str] = []

    for flag_name, raw_spec in value_flags.items():
        if not isinstance(raw_spec, Mapping) or "default" not in raw_spec:
            raise ValueError(f"invalid_autopilot_value_flag:{flag_name}")
        default_val = raw_spec["default"]
        if default_val is None or isinstance(default_val, (Mapping, list)):
            raise ValueError(f"invalid_autopilot_value_default:{flag_name}={default_val!r}")
        default_str = str(default_val)
        env_key_raw = raw_spec.get("env")
        env_key = str(env_key_raw).strip() if env_key_raw is not None else ""
        raw_env_val = env.get(env_key) if env_key else None
        resolved = str(raw_env_val).strip() if (raw_env_val is not None and str(raw_env_val).strip() != "") else default_str
        args.extend([_normalize_cli_flag(str(flag_name)), resolved])

    for flag_name, raw_spec in bool_flags.items():
        if not isinstance(raw_spec, Mapping):
            raise ValueError(f"invalid_autopilot_bool_flag:{flag_name}")
        default_bool = _req_bool(raw_spec, "default", False)
        env_key_raw = raw_spec.get("env")
        env_key = str(env_key_raw).strip() if env_key_raw is not None else None
        enabled = _resolve_env_bool(env, env_key, default_bool)
        chosen_flag = raw_spec.get("true_flag") if enabled else raw_spec.get("false_flag")
        if chosen_flag is not None:
            if not isinstance(chosen_flag, str) or not chosen_flag.strip():
                raise ValueError(f"invalid_autopilot_bool_flag_token:{flag_name}={chosen_flag!r}")
            args.append(_normalize_cli_flag(chosen_flag))

    return args
