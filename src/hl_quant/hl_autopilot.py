"""Multi-Strategy "Autopilot" Master Portfolio Allocator with Deadband Rebalancing & <=5% Crisis-CTA Sleeve.

Inspired by Neutral Trade's *Neutral Autopilot* master vault:
- **Market-Neutral Core (80–85%):** aggregates live/paper desk sleeves (``spot_perp_paper``,
  ``cross_dex_paper``, ``hip3_paper``, plus Sharpe-gated ``metamodel_paper``) with shrinkage
  inverse-volatility risk-parity weighting and per-sleeve concentration caps (<= 40%).
- **Liquidity Reserve Floor (>= 10%):** HLP / USDC Savings buffer so margin swings never force
  emergency unwinds.
- **Directional Crisis-Alpha CTA Sleeve (hard cap <= 5.0%):** low-turnover multi-horizon
  time-series momentum (10d/20d/40d TSMOM) over HyperCore majors + Gold RWA (``BTC, ETH, SOL,
  HYPE, PAXG``) with volatility targeting and signal deadband — designed to deliver negative
  correlation during bear drawdowns when funding compresses.
- **Deadband Rebalancing:** avoids burning 5 bps execution drag on tiny weight drifts; only
  rebalances when ``max(|actual_w - target_w|) >= rebalance_deadband_pct`` or a hard risk limit
  is breached.
- **Institutional NAV Hygiene:** Gross vs Net-of-Fee High-Water Mark (HWM) share-price tracking
  plus a **Bounded NAV Sanity Guard** (circuit breaker against anomalous upstream ticks).

100% read-only against Hyperliquid public APIs; zero live orders placed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import html
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml

from hl_quant.log_safety import safe_exc_summary
from hl_quant.alpha.cta.crisis_cta import (
    CTA_ALT_COINS as CTA_ALT_COINS,
    CTA_HIP3_GROWTH_MACRO_UNIVERSE as CTA_HIP3_GROWTH_MACRO_UNIVERSE,
    CTA_HIP3_STANDARD_FEE_COINS as CTA_HIP3_STANDARD_FEE_COINS,
    CTA_UNIVERSE as CTA_UNIVERSE,
    CTA_UNIVERSE_V2 as CTA_UNIVERSE_V2,
    CTA_UNIVERSE_V3 as CTA_UNIVERSE_V3,
    _compute_donchian_signal as _compute_donchian_signal,
    _is_cta_regime_active as _is_cta_regime_active,
    compute_crisis_cta_weights as compute_crisis_cta_weights,
    compute_donchian_signal as compute_donchian_signal,
    compute_tsmom_signal as compute_tsmom_signal,
    compute_tsmom_signal_with_zscore as compute_tsmom_signal_with_zscore,
    is_cta_regime_active as is_cta_regime_active,
)
from hl_quant.portfolio.bayes_cusum import (
    CusumDecayConfig as CusumDecayConfig,
    CusumDecayState as CusumDecayState,
    evaluate_cusum_alpha_decay as evaluate_cusum_alpha_decay,
)
from hl_quant.portfolio.capacity_shortfall import (
    compute_dynamic_idle_floor_release as compute_dynamic_idle_floor_release,
)
from hl_quant.portfolio.regimes import (
    RegimeFeatures as RegimeFeatures,
    classify_market_regime as classify_market_regime,
    extract_canonical_regime_features as extract_canonical_regime_features,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS as SLEEVE_RISK_CLUSTERS,
    XS_MOMENTUM_CLUSTER_SLEEVES as XS_MOMENTUM_CLUSTER_SLEEVES,
    _allocate_exact_usd as _allocate_exact_usd,
    _apply_hlp_lockup_constraint as _apply_hlp_lockup_constraint,
    _apply_single_step_unwind_cap as _apply_single_step_unwind_cap,
    _enforce_xs_cluster_cap_on_weights as _enforce_xs_cluster_cap_on_weights,
    _project_capped_simplex_weights as _project_capped_simplex_weights,
    _project_nearest_psd_corr as _project_nearest_psd_corr,
    _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol,
    _solve_erc_tilt_scores as _solve_erc_tilt_scores,
    _trim_rounded_xs_cluster_overflow as _trim_rounded_xs_cluster_overflow,
    ledoit_wolf_shrink_corr as ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov as ledoit_wolf_shrink_cov,
    project_capped_simplex_weights as project_capped_simplex_weights,
    solve_erc_tilt_scores as solve_erc_tilt_scores,
)
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

logger = logging.getLogger(__name__)

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 3_600_000
HOURS_PER_YEAR = 8760.0
SLEEVE_REBALANCE_COST_BPS: dict[str, float] = {
    "spot_perp_paper": 2.0,
    "stat_arb_paper": 2.0,
    "xsec_alpha_paper": 2.5,
    "xs_funding_shock_paper": 2.5,
    "xs_session_vol_paper": 2.5,
    "xs_clv_pressure_paper": 2.5,
    "xs_funding_vr_paper": 2.5,
    "promoted_alpha_pool_paper": 2.5,
    "hip3_paper": 0.5,
    "cex_dex_paper": 2.5,
    "cross_dex_paper": 2.0,
    "micro_alpha_paper": 2.0,
    "boros_paper": 3.0,
    "mm_as_sleeve": 1.5,
}

DEFAULT_BASE_WEIGHTS: dict[str, float] = {
    "spot_perp_paper": 0.30,
    "cross_dex_paper": 0.20,
    "cex_dex_paper": 0.15,
    "stat_arb_paper": 0.22,
    "hip3_paper": 0.20,
    "boros_paper": 0.08,
    "micro_alpha_paper": 0.04,
    "xsec_alpha_paper": 0.25,
    "xs_funding_shock_paper": 0.20,
    "xs_session_vol_paper": 0.20,
    "xs_clv_pressure_paper": 0.16,
    "xs_funding_vr_paper": 0.16,
    "promoted_alpha_pool_paper": 0.12,
    "tier0_lending_reserve": 0.10,
    "hlp_savings_reserve": 0.09,
    "crisis_cta": 0.05,
    "metamodel_paper": 0.00,
}

SLEEVE_CATEGORY: dict[str, str] = {
    "spot_perp_paper": "Market Neutral",
    "cross_dex_paper": "Market Neutral",
    "cex_dex_paper": "Market Neutral (CEXxDEX)",
    "stat_arb_paper": "Market Neutral (Stat-Arb)",
    "hip3_paper": "Market Neutral",
    "boros_paper": "MN",
    "micro_alpha_paper": "ED",
    "xsec_alpha_paper": "Market Neutral (XSec)",
    "xs_funding_shock_paper": "Market Neutral (XS-FS)",
    "xs_session_vol_paper": "Market Neutral (XS-SV)",
    "xs_clv_pressure_paper": "Market Neutral (XS-CLV)",
    "xs_funding_vr_paper": "Market Neutral (XS-FVR)",
    "promoted_alpha_pool_paper": "Market Neutral (Promoted Pool)",
    "mm_as_sleeve": "Market Making (AS)",
    "metamodel_paper": "Market Neutral (Obs)",
    "tier0_lending_reserve": "Savings / Tier-0 Lending",
    "hlp_savings_reserve": "HLP Reserve (<=20%)",
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "Directional CTA",
}


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _load_boros_sandbox_yaml_defaults(config_root: Path | None = None) -> tuple[float, int]:
    """Read optional ``boros_sandbox`` defaults from ``config/strategies/autopilot.yaml``."""
    try:
        from hl_quant.common.config_loader import load_strategy_config

        doc = load_strategy_config("autopilot", config_root=config_root)
        sec = doc.get("boros_sandbox") if isinstance(doc, dict) else None
        if isinstance(sec, dict):
            cap = min(0.15, max(0.0, as_float(sec.get("boros_sandbox_weight_cap"), 0.05)))
            min_pos = max(0, int(as_float(sec.get("boros_sandbox_min_open_positions"), 2)))
            return cap, min_pos
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        logger.warning(
            "autopilot_boros_sandbox_config_load_failed; using defaults cap=0.05 min_open=2: %s",
            safe_exc_summary(exc),
        )
    return 0.05, 2


def _default_boros_sandbox_weight_cap() -> float:
    return _load_boros_sandbox_yaml_defaults()[0]


def _default_boros_sandbox_min_open_positions() -> int:
    return _load_boros_sandbox_yaml_defaults()[1]


def _load_promoted_pool_graduation_yaml_defaults(config_root: Path | None = None) -> dict[str, Any]:
    """Read declarative ``promoted_alpha_pool_graduation`` policy from ``config/strategies/autopilot.yaml``."""
    from hl_quant.hl_promoted_alpha_pool import load_promoted_pool_graduation_policy

    pol = load_promoted_pool_graduation_policy(config_root=config_root)
    return asdict(pol)


def _default_promoted_pool_grad_field(field_name: str) -> Any:
    return _load_promoted_pool_graduation_yaml_defaults()[field_name]


@dataclass(frozen=True, slots=True)
class AutopilotConfig:
    starting_capital_usd: float = 250_000.0
    max_single_sleeve_weight: float = 0.40
    min_reserve_weight: float = 0.10
    target_reserve_weight: float = 0.19
    min_tier0_reserve_weight: float = 0.10
    max_hlp_reserve_weight: float = 0.10
    target_hlp_reserve_weight: float = 0.09
    max_directional_weight: float = 0.05  # Neutral Autopilot hard cap: <= 5% Directional CTA
    rebalance_deadband_pct: float = 3.0  # Active<->active deadband (8-10% in prod) to suppress churn
    rebalance_l1_deadband_pct: float = 8.0  # Or total L1 drift sum(|actual - target|) >= N%
    reserve_to_alpha_deadband_pct: float = 0.0  # > 0 enables responsive deadband for passive reserve -> alpha transfers
    min_rebalance_interval_hours: float = 72.0  # Cooldown (48-72h) between active<->active rebalances
    reserve_to_alpha_cooldown_hours: float = 0.0  # > 0 enables short asymmetric cooldown (4-6h) for Tier-0 reserve -> alpha
    rebalance_cooldown_jitter_minutes: float = 5.0  # Cron-jitter allowance (min) so e.g. 23.998h satisfies a 24h cooldown
    max_rebalance_payback_days: float = 0.0  # > 0 skips fee-charging non-breach rebalances if carry uplift payback > N days
    min_rebalance_gain_to_cost_ratio: float = 0.0  # > 0 requires expected carry gain >= N * rebalance cost
    enable_uncertainty_adjusted_payback: bool = False  # True in CLI: discounts young/noisy sleeve APR in payback gate
    payback_uncertainty_z: float = 1.0  # Z-score multiplier on conservative APR standard error for increased sleeves
    payback_min_eff_days: float = 14.0  # Effective observation-days denominator for reliability shrinkage
    target_weight_ewma_alpha: float = 0.2  # < 1.0 applies EWMA smoothing to non-initial, non-breach target weights
    enable_alpha_ewma_accelerator: bool = True  # False in prod prevents 75% 1-tick alpha target chasing
    enable_scoped_cap_remediation: bool = False  # True in prod scopes cta_cap/hlp_cap breaches strictly to breaching sleeve(s)
    max_rebalance_step_weight: float = 0.0  # > 0 (e.g. 0.06 in prod) caps non-breach single-rebalance sleeve step size
    min_rebalance_cost_deployed_frac: float = 0.0  # > 0 (e.g. 0.25 in prod) prevents flat trading sleeves from spoofing $0 payback cost
    rebalance_cost_bps: float = 5.0  # Realistic HL reallocation cost
    min_metamodel_sharpe: float = 0.50  # Keep observation-only metamodel at 0% unless live Sharpe >= 0.50
    min_history_ticks_for_opt: int = 6
    cta_target_ann_vol: float = 0.15
    cta_max_leverage: float = 1.5
    cta_max_asset_weight: float = 0.45
    cta_weight_deadband: float = 0.04
    # A flat asset opens once its vol-scaled target reaches this size even if it is inside the
    # deadband (otherwise targets of 4-8% never trade from 0 and 3/5 assets stay dead forever);
    # a sign flip always trades.
    cta_min_open_weight: float = 0.02
    cta_funding_cost_apr_pct: float = 10.0  # conservative perp carry charged on |CTA gross| exposure
    cta_turnover_cost_bps: float = 5.0
    mgmt_fee_annual_pct: float = 1.0  # Model Neutral Autopilot 1% annual management fee
    perf_fee_pct: float = 10.0  # Model performance fee above HWM
    # Performance fee ACCRUES every tick (reversible liability in net NAV) and is CRYSTALLIZED
    # (paid, HWM reset) only once per period: "quarter" or "month".
    perf_fee_crystallization: str = "quarter"
    perf_fee_hurdle_tier0: bool = False  # When True, compound HWM hurdle at live Tier-0 lending APR (alpha-only perf fee)
    max_tick_nav_jump_pct: float = 4.0  # Bounded NAV sanity guard
    # A second invocation within this window (scheduler retry, manual re-run) is a no-op instead of
    # booking another tick with dt ~ 0 on top of an already persisted state.
    min_tick_spacing_min: float = 10.0
    # Longest interval time-based accruals (mgmt fee, HLP yield, CTA carry) cover after an outage.
    max_accrual_hours: float = 168.0
    default_hlp_apr_pct: float = 12.0
    default_tier0_lending_apr_pct: float = 5.0
    tier0_lending_min_tvl_usd: float = 1_000_000.0
    # Optional idle-sleeve sweep (parks part of undeployed flat-sleeve cash in HLP <=10% + Tier-0 Lending)
    enable_idle_sleeve_hlp_sweep: bool = False
    enable_idle_sleeve_lending_sweep: bool = False
    idle_sleeve_sweep_fraction: float = 0.50
    idle_sleeve_max_deployed_frac: float = 0.50  # Sweep undeployed cash from sleeves with deployed_frac < threshold
    sweep_all_idle_cash: bool = False  # When True, sweeps all (1 - deployed_frac) child-sleeve idle cash
    max_idle_reserve_weight: float = 0.65
    enforce_readiness_caps: bool = False
    max_mm_sleeve_weight: float = 0.10
    min_mm_fills_for_alloc: int = 10
    enable_cta_hip3_equities: bool = True
    cta_hip3_equity_symbols: tuple[str, ...] = ("NVDA", "MU")
    enable_sleeve_dd_brake: bool = True
    # Citadel-style crowded-short squeeze guard (haircuts short CTA leg when z <= -3.0 and funding <= -25% APR)
    enable_cta_squeeze_guard: bool = True
    cta_squeeze_z_threshold: float = -3.0
    cta_squeeze_funding_apr_threshold: float = -25.0
    cta_squeeze_short_haircut: float = 0.50
    cta_oversold_30d_ret_threshold: float = -0.20
    cta_oversold_short_scale: float = 0.50
    cta_rebound_vol_mult: float = 1.5
    cta_short_min_ann_vol: float = 0.0  # > 0 requires ann_vol >= threshold to open/hold CTA shorts
    cta_short_confirm_z: float = 0.0  # < 0 requires tsmom_zscore <= threshold to open/hold CTA shorts
    cta_short_trailing_stop_pct: float = 0.0  # > 0 exits CTA shorts if price rebounds >= N% from trough
    min_risk_parity_days: float = 0.0  # > 0 requires >= N calendar days of tick history before risk-parity
    max_yield_stack_weight: float = 0.0  # > 0 sweeps idle treasury cash into healthy HyperEVM Yield Stack
    yield_stack_min_apr_pct: float = 5.8
    yield_stack_max_peg_discount_bps: float = 50.0
    yield_stack_min_liq_buffer_pct: float = 20.0
    sleeve_dd_warn_pct: float = 2.0
    sleeve_dd_stop_pct: float = 4.0
    # 14-day Mainnet Go-Live Gate scaling for stat_arb_paper (12-18%) & micro_alpha_paper (3-5%)
    enable_go_live_gate_scaling: bool = True
    go_live_gate_min_days: int = 14
    stat_arb_pre_gate_cap_weight: float = 0.08
    stat_arb_post_gate_target_weight: float = 0.16
    stat_arb_post_gate_cap_weight: float = 0.18
    micro_alpha_pre_gate_cap_weight: float = 0.02
    micro_alpha_post_gate_target_weight: float = 0.04
    micro_alpha_post_gate_cap_weight: float = 0.05
    use_ledoit_wolf_shrinkage: bool = False
    min_stat_arb_weight: float = 0.0
    min_micro_alpha_weight: float = 0.0
    min_healthy_cex_dex_weight: float = 0.0
    min_healthy_cross_dex_weight: float = 0.0
    min_xsec_alpha_weight: float = 0.0
    min_xs_funding_shock_weight: float = 0.0
    min_xs_session_vol_weight: float = 0.0
    min_xs_clv_pressure_weight: float = 0.0
    min_xs_funding_vr_weight: float = 0.0
    max_single_protocol_yield_stack_weight: float = 1.0  # <= 0.15 caps single-protocol Yield Stack (e.g. Liminal)
    enable_yield_stack_priority_sweep: bool = False  # Route reserves/swept cash to Yield Stack before HLP when ys_apr > hlp_apr
    enable_policy_floor_fast_path: bool = False  # Safe >=6h non-reversing high-payback fast-path for under-floor CTA / newly launched sleeves
    max_tier0_reserve_weight: float = 1.0
    rebalance_gain_horizon_days: float = 7.0
    reserve_to_alpha_gain_horizon_days: float = 0.0  # > 0 widens payback horizon for Tier-0 -> alpha deployments only
    enable_dynamic_reserve_yield_floor: bool = True
    charge_mgmt_fee_on_passive_reserves: bool = False  # Exclude passive Tier-0/HLP reserves from 1% mgmt fee
    enable_cta_collateral_yield: bool = False
    cta_margin_requirement_ratio: float = 0.20
    cta_max_idle_collateral_share: float = 0.90
    unhedged_hlp_reserve_cap: float = 0.10
    # 96h HLP vault lockup protection + <5% residual dust single-step full unwind
    hlp_lockup_hours: float = 96.0
    hlp_deposit_min_delta_weight: float = 0.005
    hlp_yield_floor_exit_hysteresis_pct: float = 1.0
    max_daily_hlp_inflow_weight: float = 0.0  # > 0 caps new HLP deposits in any 24h rolling window (0 = disabled)
    max_single_step_unwind_frac: float = 1.0  # < 1.0 (e.g. 0.70) limits large unwinds per rebalance
    dust_unwind_full_threshold_weight: float = 0.05  # Zero-target sleeves < 5% NAV unwind 100% in 1 step
    carry_tilt_strength: float = 0.0  # > 0 tilts Ledoit-Wolf / ERC weights by shrunk excess APR over Tier-0
    event_sleeve_shrinkage_half_life_days: float = 7.0  # Bayesian shrinkage prior half-life for stat_arb / micro_alpha APR
    zero_cost_rebalance_min_interval_hours: float = 0.0  # > 0 allows faster zero-cost reserve/floor rebalances
    zero_cost_rebalance_deadband_pct: float = 0.0  # > 0 lowers drift deadband for zero-cost carry-improving transfers
    exclude_zero_payback_underwater_sleeves: bool = False  # Exclude carry sleeves with >=5 closed, 0 payback, equity<start
    min_crisis_cta_floor_weight: float = 0.0  # > 0 preserves Crisis-CTA convexity floor when TSMOM is active
    micro_alpha_min_closed_trades: int = 100
    micro_alpha_min_ex_outlier_sharpe: float = 0.50
    micro_alpha_unproven_cap_weight: float = 1.0  # <= 0.05 caps unproven micro_alpha_paper in prod
    boros_min_closed_trades: int = 0  # > 0 keeps full-scale boros_paper gated until >= N closed trades AND equity > starting capital
    boros_sandbox_weight_cap: float = field(default_factory=_default_boros_sandbox_weight_cap)  # intermediate 3-5% sandbox cap for active locked-ROE Boros positions while closed < boros_min_closed_trades
    boros_sandbox_min_open_positions: int = field(default_factory=_default_boros_sandbox_min_open_positions)  # minimum active locked-ROE spread positions for Boros intermediate sandbox allocation
    hip3_min_closed_trades: int = 0  # > 0 keeps hip3_paper at 0% until >= N closed trades AND equity > starting capital
    max_hip3_weight: float = 1.0  # <= 0.02 caps low-capacity io cross-builder carry sleeve to <= $5k on $250k NAV
    max_xsec_alpha_weight: float = 0.25  # Ultra-liquid HyperCore cross-sectional 24h reversal cap
    max_xs_funding_shock_weight: float = 0.25  # HyperCore LIQ30 cross-sectional funding-shock dispersion cap
    max_xs_session_vol_weight: float = 0.25  # HyperCore LIQ30 US-Session + Vol-Surge dispersion cap
    max_xs_clv_pressure_weight: float = 0.25  # HyperCore LIQ30 14d CLV Bar-Pressure dispersion cap
    max_xs_funding_vr_weight: float = 0.25  # HyperCore LIQ30 30d Funding-Vol + 14d Variance-Ratio cap
    max_xs_cluster_weight: float = 0.0  # > 0 (e.g. 0.25) caps combined weight across all xs_momentum_cluster sleeves
    # Fail-closed 3-stage Autopilot graduation for promoted_alpha_pool_paper: Shadow (0%) -> Sandbox (48h+) -> Core (168h+)
    promoted_pool_sandbox_weight_cap: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_weight_cap")))
    promoted_pool_core_weight_cap: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_weight_cap")))
    promoted_pool_min_active_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("min_active_models")))
    promoted_pool_sandbox_min_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("sandbox_min_models")))
    promoted_pool_sandbox_min_hours: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_min_hours")))
    promoted_pool_sandbox_min_sharpe: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_min_sharpe")))
    promoted_pool_sandbox_max_dd_pct: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_max_dd_pct")))
    promoted_pool_sandbox_max_abs_btc_beta: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_max_abs_btc_beta")))
    promoted_pool_core_min_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("core_min_models")))
    promoted_pool_core_min_hours: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_min_hours")))
    promoted_pool_core_min_sharpe: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_min_sharpe")))
    promoted_pool_core_max_dd_pct: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_max_dd_pct")))
    promoted_pool_core_max_abs_btc_beta: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_max_abs_btc_beta")))
    # Crisis-CTA v2/v3 (expanded liquid crypto + PAXG + HIP-3 GrowthMacro9, cov vol-targeting, Donchian blend, ATR Chandelier)
    cta_universe: tuple[str, ...] = CTA_UNIVERSE
    cta_tsmom_horizons: tuple[int, ...] = (10, 20, 40)
    cta_hip3_tsmom_horizons: tuple[int, ...] = (10, 20, 40, 60)
    cta_hip3_macro_bucket_share: float = 0.0  # > 0 (e.g. 0.30) enforces Crypto/HIP-3 Macro bucket risk split
    cta_bucket_split_mode: str = "notional"  # "notional" (legacy default) | "risk_budget" (vol-weighted 70/30 split)
    enable_cta_funding_carry_tilt: bool = False  # Causal carry tilt: short *1.25 (f>15%), long *0.50 (f>40%)
    cta_carry_tilt_mode: str = "asymmetric"  # "asymmetric" (legacy) | "symmetric" (+long *1.25 if f<-15%, short *0.60 if f<-30%)
    cta_hip3_growth_turnover_cost_bps: float = 0.3  # HIP-3 Growth Mode maker ALO bps (0.30 bps vs HyperCore 1.5 bps)
    enable_cta_cov_vol_target: bool = False
    enable_cta_donchian_blend: bool = False
    cta_donchian_entry_days: int = 7
    cta_donchian_exit_days: int = 3
    cta_chandelier_atr_mult: float = 0.0  # > 0 enables symmetric N * ATR Chandelier stop on CTA longs & shorts
    cta_low_vol_short_exempt_coins: tuple[str, ...] = ("PAXG",)
    # Fee & turnover hygiene (opt-in defaults for backward test compatibility; enabled in prod scheduler)
    scale_bootstrap_by_deployed_frac: bool = False
    use_sleeve_maker_rebalance_costs: bool = False
    # Look-through Tier-0 reserve floor & HLP lockup Tier-0 protection (0.0 preserves legacy behavior)
    min_lookthrough_tier0_weight: float = 0.0  # > 0 (e.g. 0.25) credits child-swept Tier-0 toward master min_tier0_reserve_weight
    min_tier0_lockup_floor_weight: float = 0.0  # > 0 (e.g. 0.05) protects liquid Tier-0 floor during HLP 96h lockup
    # Capital efficiency: yield-bearing perp margin collateral + standing cross-sleeve margin netting recycle
    enable_yield_bearing_margin_collateral: bool = False
    yield_collateral_usdh_apr_pct: float = 2.55  # Live HyperCore native USDC earn benchmark
    yield_collateral_susde_apr_pct: float = 5.14  # Live Ethena sUSDe benchmark (hard-capped <= 15% NAV)
    yield_collateral_cex_margin_apr_pct: float = 7.0
    yield_collateral_max_susde_nav_share: float = 0.15
    enable_standing_margin_netting_recycle: bool = False
    # Gated Vol-Targeted Portable Alpha Overlay on unified HyperCore cross-margin sleeves (off by default)
    enable_portable_alpha_overlay: bool = False
    max_portable_alpha_overlay_weight: float = 0.22
    portable_alpha_target_port_vol_pct: float = 4.5
    portable_alpha_dd_brake_start_pct: float = 1.5
    portable_alpha_dd_brake_zero_pct: float = 2.5
    portable_alpha_min_stressed_mmr_x: float = 8.0
    portable_alpha_zero_netting_margin_cap: float = 0.45
    portable_alpha_rebal_deadband_pct: float = 0.0  # > 0 (e.g. 1.5 in prod) skips sub-threshold 4h overlay micro-resizes
    portable_alpha_max_single_sleeve_weight: float = 0.06
    portable_alpha_max_phys_ratio: float = 0.50
    # Opt-in CTA regime gate, alt-long disable, and negative-alpha spot_perp gating (Wave 13)
    enable_cta_regime_gate: bool = False
    cta_regime_min_btc_dvol: float = 75.0
    cta_regime_ema_days: int = 20
    cta_disable_alt_longs: bool = False
    exclude_negative_active_alpha_spot_perp: bool = False
    enable_dynamic_idle_floor_release: bool = False
    enable_cusum_alpha_brake: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_autopilot_smart_regime_summary(
    data_root: Path,
    *,
    btc_dvol: float | None,
    cta_snap: dict[str, Any] | None = None,
    closes_map: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Compute canonical Smart Autopilot 4-regime posterior summary shared with UnifiedPortfolio."""
    features = extract_canonical_regime_features(
        data_root,
        btc_dvol_override=btc_dvol,
        cta_snap=cta_snap,
        closes_map=closes_map,
    )
    posterior = classify_market_regime(features)
    return {
        "features": features.to_dict(),
        "regime": posterior.to_dict(),
    }


def _resolve_dynamic_idle_floor_release(
    cfg: AutopilotConfig,
    override: bool | None = None,
) -> bool:
    """Resolve opt-in dynamic idle-floor release (explicit override > config > env > False)."""
    if override is not None:
        return bool(override)
    if bool(cfg.enable_dynamic_idle_floor_release):
        return True
    raw_env = os.environ.get("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", "").strip().lower()
    return raw_env in {"1", "true", "yes", "on"}


def _resolve_cusum_alpha_brake(
    cfg: AutopilotConfig,
    override: bool | None = None,
) -> bool:
    """Resolve opt-in CUSUM alpha-decay brake (explicit override > config > env > False)."""
    if override is not None:
        return bool(override)
    if bool(cfg.enable_cusum_alpha_brake):
        return True
    raw_env = os.environ.get("HL_AP_ENABLE_CUSUM_BRAKE", "").strip().lower()
    return raw_env in {"1", "true", "yes", "on"}


def _aggregate_subblock_returns(
    returns: list[float] | tuple[float, ...] | np.ndarray,
    dt_hours: list[float] | tuple[float, ...] | None = None,
    *,
    target_block_hours: float = 4.0,
) -> list[float]:
    """Aggregate sub-4h/hourly tick returns into ~4h blocks so Page CUSUM ARL0 stays cadence-invariant."""
    clean_r = [float(v) for v in returns if not isinstance(v, bool) and math.isfinite(float(v))]
    if not clean_r or not dt_hours or len(dt_hours) != len(returns) or len(clean_r) < 24:
        return clean_r
    clean_dt: list[float] = []
    for v, dt_v in zip(returns, dt_hours, strict=True):
        if isinstance(v, bool) or not math.isfinite(float(v)):
            continue
        d_f = as_float(dt_v, 0.0)
        clean_dt.append(d_f if d_f > 0.0 else 1.0)
    if len(clean_dt) != len(clean_r):
        return clean_r
    sorted_dt = sorted(clean_dt)
    med_dt = sorted_dt[len(sorted_dt) // 2]
    tgt_h = max(1.0, float(target_block_hours))
    if med_dt >= 0.65 * tgt_h:
        return clean_r
    blocks: list[float] = []
    acc_r = 0.0
    acc_h = 0.0
    for r_v, d_v in zip(clean_r, clean_dt, strict=True):
        acc_r += r_v
        acc_h += d_v
        if acc_h >= tgt_h - 1e-6:
            blocks.append(acc_r)
            acc_r = 0.0
            acc_h = 0.0
    if acc_h >= 0.5 * tgt_h:
        blocks.append(acc_r)
    return blocks if len(blocks) >= 8 else clean_r


def standardize_returns_for_cusum(
    returns: list[float] | tuple[float, ...] | np.ndarray,
    *,
    max_obs: int = 168,
    vol_floor: float = 0.001,
    dt_hours: list[float] | tuple[float, ...] | None = None,
    target_block_hours: float = 4.0,
) -> list[float]:
    """Standardize raw tick/hourly returns around 0.0 using robust MAD/std scale with floor.

    Centering at 0.0 (rather than sample mean) preserves persistent downward drift so one-sided
    Page CUSUM detects steady alpha bleed, while ``vol_floor`` (default 10 bps = 0.001) prevents
    flat carry sleeves from dividing by zero or false-triggering on dust ticks. When ``dt_hours``
    indicates hourly/sub-4h cadence, aggregates into ~4h blocks first so hourly sleeves do not
    suffer 4x faster false quarantine alarms.
    """
    eff_returns = (
        _aggregate_subblock_returns(returns, dt_hours, target_block_hours=target_block_hours)
        if dt_hours is not None
        else returns
    )
    arr = np.asarray(
        [float(v) for v in eff_returns if not isinstance(v, bool) and math.isfinite(float(v))],
        dtype=np.float64,
    )
    if arr.size == 0:
        return []
    limit = max(1, int(max_obs))
    if arr.size > limit:
        arr = arr[-limit:]
    med = float(np.median(arr))
    mad_sigma = 1.4826 * float(np.median(np.abs(arr - med)))
    std_r = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    robust_vol = max(
        mad_sigma if math.isfinite(mad_sigma) else 0.0,
        std_r if math.isfinite(std_r) else 0.0,
    )
    scale = max(robust_vol, float(vol_floor), 1e-4)
    return [float(r / scale) for r in arr.tolist()]


def _evaluate_sleeve_cusum_for_autopilot(
    sleeve_id: str,
    s_inf: Mapping[str, Any] | None,
    *,
    returns: list[float] | None = None,
    dt_hours: list[float] | None = None,
    cfg: AutopilotConfig | None = None,
) -> CusumDecayState:
    """Evaluate Page CUSUM with hourly-to-4h cadence normalization and positive-epoch quarantine guard.

    Prevents a net-profitable low-drawdown hourly sleeve (e.g. ``xs_funding_vr`` +$554 ITD) from being
    falsely slashed by 90% (``quarantine_cap_scale = 0.10``) on routine 4-6h intraday noise, while
    preserving full ``0.10x`` quarantine for underwater/bleeding sleeves and explicit synthetic z-series.
    """
    info = s_inf or {}
    z_src = info.get("standardized_returns") or (
        None if bool(info.get("cusum_z_from_ticks", False)) else info.get("cusum_z_returns")
    )
    explicit_z = isinstance(z_src, (list, tuple)) and len(z_src) > 0
    if explicit_z:
        z_rets = [float(v) for v in z_src if not isinstance(v, bool) and math.isfinite(float(v))]  # type: ignore[union-attr]
    else:
        raw_r = returns if returns is not None else (info.get("returns") or [])
        raw_dt = dt_hours if dt_hours is not None else (info.get("dt_hours") or info.get("returns_dt_hours"))
        eff_dt = list(raw_dt) if isinstance(raw_dt, (list, tuple)) else None
        z_rets = standardize_returns_for_cusum(raw_r, dt_hours=eff_dt)
    cs = evaluate_cusum_alpha_decay(sleeve_id, z_rets)
    if not explicit_z and cs.status == "quarantine":
        base_eq = _sleeve_health_baseline_equity_usd(dict(info), as_float(info.get("starting_capital_usd"), 0.0))
        cur_eq = as_float(info.get("equity_usd"), base_eq)
        dd_warn = float(cfg.sleeve_dd_warn_pct) if cfg is not None else 2.0
        dd_cur = max(0.0, as_float(info.get("trailing_dd_pct"), 0.0))
        if base_eq > 0.0 and cur_eq >= base_eq * 1.001 and dd_cur < dd_warn:
            return CusumDecayState(
                sleeve_id=cs.sleeve_id,
                cusum_stat=cs.cusum_stat,
                observations=cs.observations,
                status="warn",
                budget_scale=max(0.65, float(cs.budget_scale)),
                quarantine_required=False,
            )
    return cs


def _compute_shrunk_sleeve_quality_scores(
    sleeves: Mapping[str, Mapping[str, Any]],
    *,
    prior_days: float = 21.0,
) -> dict[str, float]:
    """Compute small-sample Empirical-Bayes shrunk quality scores in ``[0.25, 1.85]``.

    At ~13 days of live history, ``w_rel = 13 / (13 + 21) = 0.38`` shrinks 62% toward ``1.0``
    so short-window luck (e.g. ``xs_funding_shock``) tilts allocation prudently without
    corner-concentrating 100% of the XS cluster before Sharpe becomes statistically reliable.
    """
    scores: dict[str, float] = {}
    tau_d = max(1.0, float(prior_days))
    for name, raw_info in sleeves.items():
        if not isinstance(raw_info, Mapping) or name.startswith("_"):
            continue
        info = dict(raw_info)
        base_eq = _sleeve_health_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
        cur_eq = as_float(info.get("equity_usd"), base_eq)
        rets = [float(v) for v in (info.get("returns") or []) if not isinstance(v, bool) and math.isfinite(float(v))]
        raw_dts = info.get("dt_hours")
        dts = (
            [max(0.0, as_float(d, 0.0)) for d in raw_dts]
            if isinstance(raw_dts, (list, tuple)) and len(raw_dts) == len(rets)
            else []
        )
        hist_days = (sum(dts) / 24.0) if dts else max(0.0, as_float(info.get("days_tracked"), 0.0))
        cum_ret = ((cur_eq / base_eq) - 1.0) if (base_eq > 0.0 and cur_eq > 0.0) else 0.0
        if hist_days <= 0.0 and abs(cum_ret) > 1e-6 and rets:
            hist_days = max(1.0, len(rets) / 6.0)
        if hist_days <= 0.0 or (abs(cum_ret) <= 1e-6 and not dts):
            scores[name] = 1.0
            continue
        w_rel = hist_days / (hist_days + tau_d)
        ann_ret = cum_ret * (365.0 / max(7.0, hist_days))
        raw_sh = _sleeve_sharpe_and_vol(rets, dt_hours=dts if dts else None)[0] if len(rets) >= 6 else 0.0
        dd_pct = max(0.0, as_float(info.get("trailing_dd_pct"), 0.0))
        q_obs = (
            1.0
            + 1.8 * max(-0.40, min(0.50, ann_ret))
            + 0.15 * max(-2.0, min(2.5, raw_sh))
            - 0.12 * dd_pct
        )
        blended_q = (1.0 - w_rel) * 1.0 + w_rel * q_obs
        if bool(info.get("fee_churn_warning", False)):
            blended_q *= 0.50
        scores[name] = round(max(0.25, min(1.85, blended_q)), 6)
    return scores


def _slice_current_config_epoch(
    df: pd.DataFrame,
    sleeve_dir: Path,
    *,
    min_epoch_ticks: int = 1,
) -> pd.DataFrame:
    """When ``ticks.parquet`` spans multiple ``config_hash`` epochs, return the trailing block matching ``state.json``.

    Falls back to the full unsliced ``df`` when the trailing block has fewer than ``min_epoch_ticks`` rows
    so a brand-new 1-tick cosmetic config change never zeroes CUSUM or trailing DD history.
    """
    if df is None or df.empty or "config_hash" not in df.columns:
        return df
    state_p = Path(sleeve_dir) / "state.json"
    if not state_p.is_file():
        return df
    try:
        st = json.loads(state_p.read_text(encoding="utf-8"))
    except Exception:
        return df
    if not isinstance(st, dict):
        return df
    cur_hash = str(st.get("config_hash") or "").strip()
    if not cur_hash:
        return df
    hashes = df["config_hash"].fillna("").astype(str).str.strip().tolist()
    distinct = {h for h in hashes if h}
    if len(distinct) <= 1 or cur_hash not in distinct:
        return df
    # Distinguish discrete config epoch upgrades from per-tick dynamic-parameter hash churn
    # (e.g., carry sleeves whose config_hash embeds live borrow/FX rates and flips nearly every tick).
    if len(hashes) >= 6:
        tail_h = hashes[-min(len(hashes), 20) :]
        tail_transitions = sum(1 for i in range(1, len(tail_h)) if tail_h[i] != tail_h[i - 1])
        if tail_transitions / max(1, len(tail_h) - 1) >= 0.45:
            return df
    # Find contiguous trailing block matching cur_hash
    start_idx = len(hashes)
    while start_idx > 0 and hashes[start_idx - 1] == cur_hash:
        start_idx -= 1
    if start_idx >= len(hashes):
        return df
    sliced = df.iloc[start_idx:].copy()
    if len(sliced) < max(1, int(min_epoch_ticks)):
        return df
    return sliced


def _read_sleeve_epoch_start_equity_usd(ticks_path: Path) -> float | None:
    """Return the starting equity of the active ``config_hash`` epoch when an epoch transition occurred."""
    path = Path(ticks_path)
    if not path.is_file():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    if df is None or df.empty or "config_hash" not in df.columns:
        return None
    work = df
    ts_col = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
    if ts_col is not None:
        try:
            ts_series = pd.to_numeric(work[ts_col], errors="coerce")
            valid_ts = ts_series.notna()
            if valid_ts.any():
                work = work.loc[valid_ts].copy()
                work["_ep_ts"] = ts_series.loc[valid_ts].astype("int64")
                work = work.sort_values("_ep_ts").drop_duplicates(subset=["_ep_ts"], keep="last")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("autopilot_epoch_ts_normalize_failed path=%s: %s", path, safe_exc_summary(exc))
    sliced = _slice_current_config_epoch(work, path.parent, min_epoch_ticks=4)
    if sliced is None or sliced.empty or len(sliced) >= len(work):
        return None
    for cand in ("equity_usd", "net_equity_usd"):
        if cand not in sliced.columns:
            continue
        series = pd.to_numeric(sliced[cand], errors="coerce").dropna().to_numpy(dtype=np.float64)
        series = series[np.isfinite(series) & (series > 0.0)]
        if series.size >= 1:
            return float(series[0])
    return None


def _sleeve_health_baseline_equity_usd(s_info: dict[str, Any] | None, default: float = 1.0) -> float:
    """Return epoch-aware baseline equity for sleeve health checks (epoch start if upgraded, else starting_capital)."""
    if not isinstance(s_info, dict):
        return float(default)
    ep_eq = as_float(s_info.get("epoch_start_equity_usd"), 0.0)
    if ep_eq > 0.0:
        return ep_eq
    return as_float(s_info.get("starting_capital_usd"), default)


def _sleeve_graduation_baseline_equity_usd(s_info: dict[str, Any] | None, default: float = 1.0) -> float:
    """Baseline equity for closed-trade graduation gates (``hip3_min_closed_trades`` / ``boros_min_closed_trades``).

    When a sleeve had legacy pre-upgrade losses (``ep_eq <= start_cap``), uses ``ep_eq`` so the upgraded
    epoch is judged fairly from its upgrade baseline. When the sleeve was ALREADY profitable before a
    minor config deploy (``ep_eq > start_cap``), keeps ``start_cap`` as long as the new epoch has not
    drawn down >=1%, preventing a 1-bp post-deploy MTM wiggle from revoking graduation.
    """
    if not isinstance(s_info, dict):
        return float(default)
    start_cap = as_float(s_info.get("starting_capital_usd"), default)
    ep_eq = as_float(s_info.get("epoch_start_equity_usd"), 0.0)
    if ep_eq > 0.0:
        cur_eq = as_float(s_info.get("equity_usd"), ep_eq)
        if start_cap > 0.0 and ep_eq > start_cap and cur_eq >= ep_eq * 0.99:
            return start_cap
        return ep_eq
    return start_cap


def _is_flat_underwater_stat_arb(s_info: dict[str, Any] | None, *, cfg: AutopilotConfig) -> bool:
    """Return True when stat_arb_paper is completely flat (0 positions, 0% deployed), underwater, and has 0% floor."""
    if not cfg.enable_yield_stack_priority_sweep or cfg.min_stat_arb_weight > 0.0:
        return False
    if not isinstance(s_info, dict):
        return False
    pos_cnt = as_int(s_info.get("positions_count"), 0)
    dep_f = max(0.0, min(1.0, as_float(s_info.get("deployed_frac"), 0.0)))
    eq_v = as_float(s_info.get("equity_usd"), 0.0)
    start_v = as_float(s_info.get("starting_capital_usd"), 0.0)
    return pos_cnt == 0 and dep_f <= 1e-6 and start_v > 0.0 and 0.0 < eq_v < start_v


def _clamp_bleeding_sleeve_increases(
    target_weights: dict[str, float],
    actual_weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    cusum_budget_scales: dict[str, float] | None = None,
    tier0_apr_pct: float = 4.0,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Block upward target allocations into sleeves currently in CUSUM decay or underwater DD warning.

    Preserves downward trims (allowing bleeding sleeves to unwind cleanly) and routes prevented
    increases into healthy HyperEVM Yield Stack (up to its effective cap) and Tier-0 Lending Reserve
    so total portfolio weights stay conserved at 1.0.
    """
    non_alpha = {"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta"}
    out = dict(target_weights)
    blocked: dict[str, dict[str, Any]] = {}
    freed_w = 0.0
    cusum_map = cusum_budget_scales or {}

    for k, tgt_v in list(out.items()):
        if k in non_alpha:
            continue
        act_v = max(0.0, as_float(actual_weights.get(k), 0.0))
        tgt_f = max(0.0, as_float(tgt_v, 0.0))
        if tgt_f <= act_v + 1e-6:
            continue
        reasons: list[str] = []
        c_scale = as_float(cusum_map.get(k), 1.0)
        if k in cusum_map and c_scale < 1.0 - 1e-9:
            reasons.append(f"cusum(scale={c_scale:.2f})")
        if cfg.enable_sleeve_dd_brake:
            s_inf = sleeves.get(k) or {}
            dd_v = as_float(s_inf.get("trailing_dd_pct"), 0.0)
            eq_v = as_float(s_inf.get("equity_usd"), 0.0)
            base_v = _sleeve_health_baseline_equity_usd(s_inf, 0.0)
            if dd_v >= cfg.sleeve_dd_warn_pct and base_v > 0.0 and 0.0 < eq_v < base_v * 0.98:
                reasons.append(f"underwater_dd(dd={dd_v:.2f}%,eq={eq_v:.0f}<{base_v * 0.98:.0f})")
        if reasons:
            cut = tgt_f - act_v
            out[k] = round(act_v, 4)
            freed_w += cut
            blocked[k] = {
                "from_target_w": round(tgt_f, 4),
                "clamped_to_w": round(act_v, 4),
                "blocked_delta_w": round(cut, 4),
                "reasons": reasons,
            }

    if freed_w <= 1e-6:
        return out, blocked

    cur_t0 = max(0.0, as_float(out.get("tier0_lending_reserve"), 0.0))
    if cur_t0 < cfg.min_tier0_reserve_weight - 1e-6:
        t0_topup = min(freed_w, cfg.min_tier0_reserve_weight - cur_t0)
        out["tier0_lending_reserve"] = round(cur_t0 + t0_topup, 4)
        freed_w -= t0_topup

    t0_info = sleeves.get("tier0_lending_reserve") or {}
    eff_ys_cap = _effective_yield_stack_cap(cfg, t0_info)
    ys_cur = max(0.0, as_float(out.get("hyperevm_yield_stack"), 0.0))
    ys_blended, _ = _compute_yield_stack_blended_apr(cfg, t0_info, max(eff_ys_cap, ys_cur, 0.05))
    if (
        freed_w > 1e-6
        and cfg.max_yield_stack_weight > 0.0
        and eff_ys_cap > ys_cur + 1e-6
        and bool(t0_info.get("yield_stack_healthy", False))
        and ys_blended > max(cfg.yield_stack_min_apr_pct, tier0_apr_pct)
    ):
        ys_add = min(freed_w, eff_ys_cap - ys_cur)
        if ys_add > 0.005 or (ys_cur > 0.0 and ys_add > 1e-6):
            out["hyperevm_yield_stack"] = round(ys_cur + ys_add, 4)
            freed_w -= ys_add
    if freed_w > 1e-6:
        out["tier0_lending_reserve"] = round(max(0.0, as_float(out.get("tier0_lending_reserve"), 0.0)) + freed_w, 4)

    diff = round(1.0 - sum(out.values()), 4)
    if abs(diff) > 0.0:
        t0_adj = round(as_float(out.get("tier0_lending_reserve"), 0.0) + diff, 4)
        if t0_adj >= 0.0:
            out["tier0_lending_reserve"] = t0_adj
        elif "hyperevm_yield_stack" in out and as_float(out.get("hyperevm_yield_stack"), 0.0) + diff >= 0.0:
            out["hyperevm_yield_stack"] = round(as_float(out.get("hyperevm_yield_stack"), 0.0) + diff, 4)
    return out, blocked


def extract_ticks_parquet_z_returns(
    ticks_path: Path,
    *,
    max_obs: int = 168,
    vol_floor: float = 0.001,
) -> list[float]:
    """Safely read ``<sleeve>/ticks.parquet`` and return standardized tick/hourly returns (<= ``max_obs``)."""
    path = Path(ticks_path)
    if not path.is_file():
        return []
    try:
        df = pd.read_parquet(path)
    except Exception:
        return []
    if df is None or df.empty:
        return []

    work = df
    ts_col = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
    if ts_col is not None:
        try:
            ts_series = pd.to_numeric(work[ts_col], errors="coerce")
            valid_ts = ts_series.notna()
            if valid_ts.any():
                work = work.loc[valid_ts].copy()
                work["_cusum_ts"] = ts_series.loc[valid_ts].astype("int64")
                work = work.sort_values("_cusum_ts").drop_duplicates(subset=["_cusum_ts"], keep="last")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("autopilot_cusum_ts_normalize_failed path=%s: %s", path, safe_exc_summary(exc))
    work_full = work
    work = _slice_current_config_epoch(work_full, path.parent, min_epoch_ticks=4)

    def _extract_valid_series(frame: pd.DataFrame) -> tuple[str | None, np.ndarray | None]:
        for cand in ("share_price_net", "net_share_price", "share_price", "equity_usd", "net_equity_usd"):
            if cand not in frame.columns:
                continue
            series = pd.to_numeric(frame[cand], errors="coerce").dropna().to_numpy(dtype=np.float64)
            series = series[np.isfinite(series) & (series > 0.0)]
            if series.size >= 2:
                return cand, series
        return None, None

    val_col, vals = _extract_valid_series(work)
    if (val_col is None or vals is None or vals.size < 4) and len(work) < len(work_full):
        val_col, vals = _extract_valid_series(work_full)
    if val_col is None or vals is None or vals.size < 2:
        return []

    rets = np.diff(vals) / vals[:-1]
    rets = rets[np.isfinite(rets)]
    if rets.size == 0:
        return []
    return standardize_returns_for_cusum(rets, max_obs=max_obs, vol_floor=vol_floor)


@dataclass(frozen=True, slots=True)
class TreasurySweepResult:
    """Centralized Tier-0 Lending / Treasury auto-sweep snapshot for a trading sleeve."""

    equity_usd: float
    locked_capital_usd: float
    margin_buffer_usd: float
    free_cash_usd: float
    swept_treasury_usd: float
    pooled_treasury_usd: float
    in_centralized_treasury: bool
    capital_pullback_on_signal: bool
    capital_pulled_back_usd: float
    tick_idle_yield_usd: float
    lending_apr_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def accrue_treasury_yield(
    capital_usd: float,
    lending_apr_pct: float,
    dt_hours: float,
    *,
    hours_per_year: float = HOURS_PER_YEAR,
) -> float:
    """Compute simple Tier-0 lending yield USD over ``dt_hours`` for ``capital_usd``."""
    cap = max(0.0, as_float(capital_usd))
    apr = max(0.0, as_float(lending_apr_pct))
    dt = max(0.0, as_float(dt_hours))
    hpy = max(1.0, as_float(hours_per_year, HOURS_PER_YEAR))
    if cap <= 0.0 or apr <= 0.0 or dt <= 0.0:
        return 0.0
    return cap * (apr / 100.0 / hpy) * dt


def compute_treasury_auto_sweep(
    equity_usd: float,
    locked_capital_usd: float,
    open_positions_count: int,
    *,
    margin_buffer_share: float = 0.10,
    prev_swept_treasury_usd: float = 0.0,
    hlp_reserve_usd: float = 0.0,
    lending_apr_pct: float = 5.5,
    dt_hours: float = 0.0,
    accrue_yield: bool = True,
    signal_triggered: bool = False,
    hours_per_year: float = HOURS_PER_YEAR,
) -> TreasurySweepResult:
    """Split sleeve free cash into <=10% margin buffer + Tier-0 Treasury sweep.

    - When ``open_positions_count <= 0``: retains 0% margin buffer (``free_cash_usd = 0.0``) and
      moves all unencumbered cash into the centralized Treasury/Tier-0 pool
      (``in_centralized_treasury = swept_treasury_usd > 0``).
    - When ``open_positions_count > 0``: retains at most ``min(0.10, margin_buffer_share) * equity_usd``
      as operational margin buffer and sweeps any excess to ``swept_treasury_usd``.
    - Tracks ``capital_pulled_back_usd`` and ``capital_pullback_on_signal`` when capital returns
      from the centralized Treasury pool to fund an actionable entry signal / open position.
    """
    eq = max(0.0, as_float(equity_usd))
    locked = max(0.0, as_float(locked_capital_usd))
    hlp = max(0.0, as_float(hlp_reserve_usd))
    prev_swept = max(0.0, as_float(prev_swept_treasury_usd))
    pos_cnt = max(0, int(open_positions_count))
    avail_cash = max(0.0, eq - locked - hlp)
    eff_buf_share = min(0.10, max(0.0, as_float(margin_buffer_share, 0.10)))

    if pos_cnt <= 0:
        margin_buffer_usd = 0.0
        free_cash_usd = 0.0
        swept_treasury_usd = avail_cash
        in_centralized_treasury = swept_treasury_usd > 0.0
    else:
        margin_buffer_usd = eq * eff_buf_share
        free_cash_usd = min(avail_cash, margin_buffer_usd)
        swept_treasury_usd = max(0.0, avail_cash - free_cash_usd)
        in_centralized_treasury = False

    capital_pulled_back_usd = max(0.0, prev_swept - swept_treasury_usd)
    capital_pullback_on_signal = bool(
        signal_triggered or (pos_cnt > 0 and capital_pulled_back_usd > 1e-4)
    )
    tick_idle_yield_usd = (
        accrue_treasury_yield(
            swept_treasury_usd,
            lending_apr_pct,
            dt_hours,
            hours_per_year=hours_per_year,
        )
        if accrue_yield
        else 0.0
    )
    return TreasurySweepResult(
        equity_usd=round(eq, 4),
        locked_capital_usd=round(locked, 4),
        margin_buffer_usd=round(margin_buffer_usd, 4),
        free_cash_usd=round(free_cash_usd, 4),
        swept_treasury_usd=round(swept_treasury_usd, 4),
        pooled_treasury_usd=round(swept_treasury_usd, 4),
        in_centralized_treasury=in_centralized_treasury,
        capital_pullback_on_signal=capital_pullback_on_signal,
        capital_pulled_back_usd=round(capital_pulled_back_usd, 4),
        tick_idle_yield_usd=round(tick_idle_yield_usd, 6),
        lending_apr_pct=round(max(0.0, as_float(lending_apr_pct)), 4),
    )


def apply_treasury_auto_sweep_to_state(
    state: dict[str, Any],
    sweep: TreasurySweepResult,
    *,
    tick_idle_yield_usd: float | None = None,
) -> dict[str, Any]:
    """Persist centralized Treasury/Tier-0 auto-sweep keys onto a sleeve state dict."""
    yield_add = max(
        0.0,
        as_float(tick_idle_yield_usd if tick_idle_yield_usd is not None else sweep.tick_idle_yield_usd),
    )
    prev_idle_yield = max(0.0, as_float(state.get("cum_idle_yield_usd")))
    new_idle_yield = round(prev_idle_yield + yield_add, 4)
    state["free_cash_usd"] = round(sweep.free_cash_usd, 2)
    state["margin_buffer_usd"] = round(sweep.margin_buffer_usd, 2)
    state["swept_treasury_usd"] = round(sweep.swept_treasury_usd, 2)
    state["swept_to_treasury_usd"] = round(sweep.swept_treasury_usd, 2)
    state["pooled_treasury_usd"] = round(sweep.pooled_treasury_usd, 2)
    state["in_centralized_treasury"] = bool(sweep.in_centralized_treasury)
    state["capital_pullback_on_signal"] = bool(sweep.capital_pullback_on_signal)
    state["capital_pulled_back_usd"] = round(sweep.capital_pulled_back_usd, 2)
    state["treasury_lending_apr_pct"] = round(sweep.lending_apr_pct, 2)
    state["cum_idle_yield_usd"] = new_idle_yield
    state["cum_tier0_lending_yield_usd"] = round(
        max(new_idle_yield, as_float(state.get("cum_tier0_lending_yield_usd"))), 4
    )
    return state


def _metamodel_position_gross(pos: dict[str, Any]) -> float:
    """|HL| + sum |per-venue CEX legs| (``cex_weight`` is a signed net; legacy fallback only)."""
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_gross = sum(abs(as_float(w)) for w in legs.values())
    else:
        cex_gross = abs(as_float(pos.get("cex_weight")))
    return abs(as_float(pos.get("hl_weight"))) + cex_gross


# --------------------------------------------------------------------------- Crisis-Alpha CTA Sleeve


def _post_info_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.5,
) -> httpx.Response | None:
    """POST to Hyperliquid Info API with bounded retries on HTTP 429/5xx or transport errors."""
    last_resp: httpx.Response | None = None
    for attempt in range(max_attempts):
        try:
            resp = client.post(url, json=payload)
            last_resp = resp
            if resp.status_code not in (429, 500, 502, 503, 504):
                return resp
        except httpx.HTTPError:
            pass
        if attempt + 1 < max_attempts:
            time.sleep(base_delay_s * (attempt + 1))
    return last_resp


def fetch_hypercore_daily_closes_with_dates(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 90,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch daily ``[{date, close}]`` bars from HyperCore ``candleSnapshot`` for CTA & benchmarks."""
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - (lookback_days + 5) * 86_400_000
    out: dict[str, list[dict[str, Any]]] = {}
    for coin in coins:
        try:
            r = _post_info_with_retry(
                client,
                info_url,
                {
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1d", "startTime": start_ms, "endTime": end_ms},
                },
            )
            if r is None or r.status_code != 200:
                continue
            bars = r.json() or []
            if not isinstance(bars, list):
                continue
            pts: list[dict[str, Any]] = []
            for b in bars:
                if not isinstance(b, dict):
                    continue
                c_px = as_float(b.get("c"))
                close_ms = int(as_float(b.get("T"))) if b.get("T") is not None else 0
                open_ms = int(as_float(b.get("t")))
                # Drop today's still-forming 1d candle (`T > end_ms`) so 20d vol & TSMOM use completed UTC days.
                if close_ms > end_ms:
                    continue
                t_ms = close_ms or open_ms
                if c_px > 0 and t_ms > 0:
                    d_str = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                    pts.append({"date": d_str, "close": c_px})
            if pts:
                out[coin] = pts[-lookback_days:]
        except Exception as exc:
            # Intentional broad catch: best-effort paper-tick enrichment; an injected httpx client/transport may raise anything.
            logger.warning("autopilot_daily_candles_fetch_failed coin=%s: %s", coin, safe_exc_summary(exc))
            continue
    return out


def fetch_hypercore_daily_closes(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 60,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[float]]:
    """Fetch strictly completed daily closes (up to ``lookback_days``) from HyperCore ``candleSnapshot``."""
    dated = fetch_hypercore_daily_closes_with_dates(
        client, coins, lookback_days=lookback_days, now_ms=now_ms, info_url=info_url
    )
    return {c: [float(p["close"]) for p in pts] for c, pts in dated.items() if pts}


def _load_local_funding_apr_map(data_root: Path | None) -> dict[str, float]:
    """Load latest per-coin funding APR (%) from local desk snapshots without network calls."""
    if data_root is None:
        return {}
    out: dict[str, float] = {}
    sp_snap = read_json_safe(data_root / "hl_spot_perp_paper" / "snapshot.json") or {}
    for row in (sp_snap.get("opportunities") or []):
        if isinstance(row, dict) and row.get("base_symbol") and "funding_apr_pct" in row:
            out[str(row["base_symbol"]).upper()] = as_float(row.get("funding_apr_pct"))
    hip3_snap = (
        read_json_safe(data_root / "hl_hip3_arb" / "snapshot.json")
        or read_json_safe(data_root / "hl_hip3" / "snapshot.json")
        or {}
    )
    for m in (hip3_snap.get("top_tradfi_markets") or []):
        if isinstance(m, dict):
            fs = str(m.get("full_symbol") or "")
            bs = str(m.get("base_symbol") or "").upper()
            f_apr = as_float(m.get("funding_apr_pct"))
            if fs:
                out[fs] = f_apr
            if bs and bs not in out:
                out[bs] = f_apr
    oc_snap = read_json_safe(data_root / "hl_onchain_events" / "latest_snapshot.json") or {}
    if isinstance(oc_snap.get("funding_rates_apr_pct"), dict):
        for c_k, v_apr in oc_snap["funding_rates_apr_pct"].items():
            ck_str = str(c_k)
            if ck_str and ck_str not in out:
                out[ck_str] = as_float(v_apr)
    return out


# --------------------------------------------------------------------------- Sleeve Readers & Weight Optimizer


def _weighted_positions_carry_apr_pct(
    positions: dict[str, Any],
    *,
    equity_usd: float,
    swept_usd: float,
    reserve_apr_pct: float,
    notional_keys: tuple[str, ...],
    apr_keys: tuple[str, ...],
) -> float | None:
    """Estimate honest capital-weighted live portfolio APR (%) from open carry positions + swept Tier-0."""
    if not positions or equity_usd <= 0.0:
        return None
    annual_carry_usd = 0.0
    found_apr = False
    for p in positions.values():
        if not isinstance(p, dict):
            continue
        apr_val: float | None = None
        for ak in apr_keys:
            raw_v = p.get(ak)
            if raw_v is not None:
                fv = as_float(raw_v, float("nan"))
                if math.isfinite(fv):
                    apr_val = fv
                    break
        if apr_val is None:
            continue
        ntl_val = 0.0
        for nk in notional_keys:
            nv = abs(as_float(p.get(nk), 0.0))
            if nv > 0.0:
                ntl_val = nv
                break
        if ntl_val <= 0.0:
            continue
        found_apr = True
        annual_carry_usd += ntl_val * (apr_val / 100.0)
    if not found_apr:
        return None
    idle_yield_usd = max(0.0, swept_usd) * (max(0.0, reserve_apr_pct) / 100.0)
    total_apr = ((annual_carry_usd + idle_yield_usd) / max(equity_usd, 1.0)) * 100.0
    return round(max(-25.0, min(100.0, total_apr)), 2)


def _read_sleeve_tick_returns(ticks_path: Path, eq_col: str = "equity_usd") -> list[float]:
    """Raw per-tick sleeve returns (see :func:`_read_sleeve_tick_returns_with_dt` for intervals)."""
    return _read_sleeve_tick_returns_with_dt(ticks_path, eq_col)[0]


def _read_sleeve_tick_returns_with_dt(
    ticks_path: Path,
    eq_col: str = "equity_usd",
    *,
    slice_epoch: bool = True,
) -> tuple[list[float], list[float]]:
    """``(returns, interval_hours)`` per tick; intervals are ``[]`` when the ticks carry no timestamp.

    Raw returns are kept together with their interval so the optimizer can normalize drift by
    elapsed time (sum r / sum dt) and volatility by sqrt(dt) separately — a single transformed
    series makes the annualized mean (and Sharpe) depend on tick cadence or downtime.
    """
    if not ticks_path.is_file():
        return [], []
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty or eq_col not in df.columns:
            return [], []
        work = df.copy()
        ts_col_dd = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
        if ts_col_dd is not None:
            ts_num_dd = pd.to_numeric(work[ts_col_dd], errors="coerce")
            if ts_num_dd.notna().any():
                work = work.loc[ts_num_dd.notna()].copy()
                work["_dd_ts"] = ts_num_dd.loc[ts_num_dd.notna()].astype("int64")
                work = work.sort_values("_dd_ts").drop_duplicates(subset=["_dd_ts"], keep="last")
        if slice_epoch:
            work = _slice_current_config_epoch(work, ticks_path.parent, min_epoch_ticks=4)
        if "nav_guard_triggered" in work.columns:
            clamped = work["nav_guard_triggered"].fillna(False).astype(bool)
            work = work[~clamped]
        ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in work.columns), None)
        if ts_col is not None:
            work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
            work = work.dropna(subset=["_ts"]).sort_values("_ts", kind="stable")
            work = work.drop_duplicates(subset=["_ts"], keep="last")
        work["_eq"] = pd.to_numeric(work[eq_col], errors="coerce")
        work = work.dropna(subset=["_eq"])
        work = work[work["_eq"] > 0]
        if len(work) < 2:
            return [], []
        eq = work["_eq"].to_numpy(dtype=float)
        rets = np.diff(eq) / eq[:-1]
        if ts_col is None:
            return [float(r) for r in rets if math.isfinite(r)], []
        ts_arr = work["_ts"].to_numpy(dtype=float)
        dt_h = np.clip(np.diff(ts_arr) / 3_600_000.0, 0.15, 48.0)
        pairs = [(float(r), float(d)) for r, d in zip(rets, dt_h, strict=False) if math.isfinite(r) and math.isfinite(d)]
        return [r for r, _ in pairs], [d for _, d in pairs]
    except Exception:
        return [], []


def _read_sleeve_trailing_dd_pct(ticks_path: Path) -> float:
    """Compute trailing drawdown (%) from peak equity in a sleeve's ``ticks.parquet``."""
    if not ticks_path.is_file():
        return 0.0
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty:
            return 0.0
        eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in df.columns), None)
        if eq_col is None:
            return 0.0
        work = df.copy()
        ts_col_dd = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
        if ts_col_dd is not None:
            ts_num_dd = pd.to_numeric(work[ts_col_dd], errors="coerce")
            if ts_num_dd.notna().any():
                work = work.loc[ts_num_dd.notna()].copy()
                work["_dd_ts"] = ts_num_dd.loc[ts_num_dd.notna()].astype("int64")
                work = work.sort_values("_dd_ts").drop_duplicates(subset=["_dd_ts"], keep="last")
        work_full = work
        work = _slice_current_config_epoch(work_full, ticks_path.parent, min_epoch_ticks=4)

        def _clean_eq_series(frame: pd.DataFrame) -> pd.Series:
            sub = frame[~frame["nav_guard_triggered"].fillna(False).astype(bool)] if "nav_guard_triggered" in frame.columns else frame
            s_eq = pd.to_numeric(sub[eq_col], errors="coerce").dropna()
            return s_eq[s_eq > 0]

        eq = _clean_eq_series(work)
        if len(eq) < 4 and len(work) < len(work_full):
            eq = _clean_eq_series(work_full)
        if len(eq) < 2:
            return 0.0
        peak = float(eq.max())
        cur = float(eq.iloc[-1])
        return round(max(0.0, (peak - cur) / peak * 100.0), 3) if peak > 0 else 0.0
    except Exception:
        return 0.0


def _read_sleeve_daily_returns_and_days(
    ticks_path: Path,
    eq_col: str = "equity_usd",
) -> tuple[dict[str, float], int, float]:
    """Extract consecutive 1-day simple returns ``{YYYY-MM-DD: ret}``, ``days_tracked``, and ``elapsed_days``."""
    if not ticks_path.is_file():
        return {}, 0, 0.0
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty:
            return {}, 0, 0.0
        eff_eq_col = eq_col if eq_col in df.columns else next(
            (c for c in ("equity_usd", "net_equity_usd", "gross_equity_usd") if c in df.columns), None
        )
        ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in df.columns), None)
        if eff_eq_col is None or ts_col is None:
            return {}, 0, 0.0
        work = df.copy()
        ts_col_dd = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
        if ts_col_dd is not None:
            ts_num_dd = pd.to_numeric(work[ts_col_dd], errors="coerce")
            if ts_num_dd.notna().any():
                work = work.loc[ts_num_dd.notna()].copy()
                work["_dd_ts"] = ts_num_dd.loc[ts_num_dd.notna()].astype("int64")
                work = work.sort_values("_dd_ts").drop_duplicates(subset=["_dd_ts"], keep="last")
        work = _slice_current_config_epoch(work, ticks_path.parent, min_epoch_ticks=4)
        if "nav_guard_triggered" in work.columns:
            work = work[~work["nav_guard_triggered"].fillna(False).astype(bool)]
        work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
        work["_eq"] = pd.to_numeric(work[eff_eq_col], errors="coerce")
        work = work.dropna(subset=["_ts", "_eq"])
        work = work[work["_eq"] > 0].sort_values("_ts", kind="stable")
        if work.empty:
            return {}, 0, 0.0
        work = work.drop_duplicates(subset=["_ts"], keep="last")
        ts_arr = work["_ts"].to_numpy(dtype=float)
        eq_arr = work["_eq"].to_numpy(dtype=float)
        elapsed_days = max(0.0, (float(ts_arr[-1]) - float(ts_arr[0])) / 86_400_000.0) if len(ts_arr) >= 2 else 0.0

        by_day: dict[str, float] = {}
        for t_ms, eq_v in zip(ts_arr, eq_arr, strict=False):
            d_str = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            by_day[d_str] = float(eq_v)

        days_tracked = len(by_day)
        sorted_days = sorted(by_day.keys())
        daily_returns: dict[str, float] = {}
        for i in range(1, len(sorted_days)):
            d_prev = datetime.strptime(sorted_days[i - 1], "%Y-%m-%d").date()
            d_cur = datetime.strptime(sorted_days[i], "%Y-%m-%d").date()
            if (d_cur - d_prev).days != 1:
                continue
            eq_prev = by_day[sorted_days[i - 1]]
            eq_cur = by_day[sorted_days[i]]
            if eq_prev > 0.0:
                ret = (eq_cur / eq_prev) - 1.0
                if math.isfinite(ret):
                    daily_returns[sorted_days[i]] = float(ret)
        return daily_returns, days_tracked, elapsed_days
    except Exception:
        return {}, 0, 0.0


def compute_liquidity_ladder(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    boros_locked_usd: float = 0.0,
    cta_gross_leverage: float = 1.0,
) -> dict[str, Any]:
    """Classify Autopilot NAV into T+0 instant, T+1h liquid, and T+4d locked liquidity buckets."""
    total_usd = sum(max(0.0, as_float(v)) for v in alloc_usd.values())
    if total_usd <= 0.0:
        return {
            "t0_instant_usd": 0.0,
            "t0_instant_pct": 0.0,
            "t1h_liquid_usd": 0.0,
            "t1h_liquid_pct": 0.0,
            "t4d_locked_usd": 0.0,
            "t4d_locked_pct": 0.0,
            "total_usd": 0.0,
        }
    t0_usd = max(0.0, as_float(alloc_usd.get("tier0_lending_reserve")))
    for k, amt in alloc_usd.items():
        val = max(0.0, as_float(amt))
        if val <= 0.0 or k in ("tier0_lending_reserve", "hlp_savings_reserve"):
            continue
        if k == "crisis_cta":
            dep = min(1.0, max(0.0, float(cta_gross_leverage)))
        else:
            dep = min(1.0, max(0.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
        t0_usd += val * (1.0 - dep)
    hlp_usd = max(0.0, as_float(alloc_usd.get("hlp_savings_reserve")))
    sp_usd = max(0.0, as_float(alloc_usd.get("spot_perp_paper")))
    sp_internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    t4d_usd = hlp_usd + sp_usd * sp_internal_hlp_share + min(max(0.0, float(boros_locked_usd)), sp_usd * (1.0 - sp_internal_hlp_share))
    t4d_usd = min(t4d_usd, max(0.0, total_usd - t0_usd))
    t1h_usd = max(0.0, total_usd - t0_usd - t4d_usd)
    return {
        "t0_instant_usd": round(t0_usd, 2),
        "t0_instant_pct": round(t0_usd / total_usd * 100.0, 2),
        "t1h_liquid_usd": round(t1h_usd, 2),
        "t1h_liquid_pct": round(t1h_usd / total_usd * 100.0, 2),
        "t4d_locked_usd": round(t4d_usd, 2),
        "t4d_locked_pct": round(t4d_usd / total_usd * 100.0, 2),
        "total_usd": round(total_usd, 2),
    }


def collect_desk_sleeve_metrics(
    data_root: Path,
    *,
    default_hlp_apr_pct: float = 12.0,
    default_tier0_lending_apr_pct: float = 5.0,
    tier0_lending_min_tvl_usd: float = 1_000_000.0,
) -> dict[str, dict[str, Any]]:
    """Read live state, equity, leverage, and return history for every desk sleeve under ``data_root``."""
    out: dict[str, dict[str, Any]] = {}

    def _swept_usd(st_doc: dict[str, Any]) -> float:
        return max(
            0.0,
            as_float(st_doc.get("swept_treasury_usd"), 0.0),
            as_float(st_doc.get("swept_to_treasury_usd"), 0.0),
            as_float(st_doc.get("pooled_treasury_usd"), 0.0),
            as_float(st_doc.get("tier0_reserve_usd"), 0.0),
        )

    # 1. Spot + Perp (+ 10% HLP)
    sp_st = read_json_safe(data_root / "hl_spot_perp_paper" / "state.json")
    sp_rets, sp_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    if sp_st:
        rt = sp_st.get("risk_telemetry") if isinstance(sp_st.get("risk_telemetry"), dict) else {}
        sp_pos = sp_st.get("positions") if isinstance(sp_st.get("positions"), dict) else {}
        sp_eq = max(as_float(sp_st.get("equity_usd"), 100_000.0), 1.0)
        sp_swept = _swept_usd(sp_st)
        sp_free = max(0.0, as_float(sp_st.get("free_cash_usd"), sp_eq if (not sp_pos and sp_swept <= 0.0) else 0.0))
        sp_hlp_usd = max(0.0, as_float(sp_st.get("hlp_reserve_usd"), 0.0))
        sp_unalloc = min(sp_eq, sp_free + sp_swept)
        sp_dep = 0.0 if (not sp_pos and sp_hlp_usd <= 0.0) else round(min(1.0, max(0.0, 1.0 - sp_unalloc / sp_eq)), 6)
        raw_sp_vb = rt.get("venue_breakdown_usd")
        out["spot_perp_paper"] = {
            "active": True,
            "equity_usd": sp_eq,
            "starting_capital_usd": as_float(sp_st.get("starting_capital_usd"), 100_000.0),
            "apr_pct": as_float(sp_st.get("blended_portfolio_apr_pct"), 0.0),
            "leverage": as_float(rt.get("gross_leverage"), 1.25),
            "net_exposure_frac": as_float(rt.get("net_delta_pct")) / 100.0,
            "positions_count": len(sp_pos),
            "closed_pairs_count": as_int(
                sp_st.get(
                    "closed_pairs_count",
                    sp_st.get("closed_positions_count", sp_st.get("closed_trades_count")),
                ),
                0,
            ),
            "cum_funding_usd": as_float(sp_st.get("cum_funding_usd"), 0.0),
            "cum_basis_mtm_usd": as_float(sp_st.get("cum_basis_mtm_usd", sp_st.get("cum_basis_usd")), 0.0),
            "cum_costs_usd": as_float(sp_st.get("cum_costs_usd", sp_st.get("cum_fees_usd")), 0.0),
            "deployed_frac": sp_dep,
            "free_cash_usd": round(sp_free, 2),
            "swept_treasury_usd": round(sp_swept, 2),
            "in_centralized_treasury": bool(sp_st.get("in_centralized_treasury", len(sp_pos) == 0 and sp_swept > 0.0)),
            "capital_pullback_on_signal": bool(sp_st.get("capital_pullback_on_signal", False)),
            "internal_hlp_share": round(min(1.0, max(0.0, sp_hlp_usd / sp_eq)), 6),
            "venue_breakdown_usd": (
                {str(k): as_float(v, 0.0) for k, v in raw_sp_vb.items()} if isinstance(raw_sp_vb, dict) else {}
            ),
            "returns": sp_rets,
            "returns_dt_hours": sp_rets_dt,
            "venue": "HyperCore",
        }

    # 2. Cross-DEX Paper v2 (HL x Lighter x Extended)
    cd_st = read_json_safe(data_root / "hl_cross_dex_paper" / "state.json")
    cd_rets, cd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cross_dex_paper" / "ticks.parquet")
    if cd_st:
        cd_pos = cd_st.get("positions") if isinstance(cd_st.get("positions"), dict) else {}
        cd_eq = max(as_float(cd_st.get("equity_usd"), 50_000.0), 1.0)
        cd_gross = sum(
            (
                max(0.0, as_float(p.get("hl_notional_usd"))) + max(0.0, as_float(p.get("other_notional_usd")))
                if p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
                else 2.0 * max(0.0, as_float(p.get("leg_notional_usd")))
            )
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_locked = sum(
            as_float(p.get("margin_locked_usd"))
            if p.get("margin_locked_usd") is not None
            else (2.0 * as_float(p.get("leg_notional_usd"))) / max(as_float(p.get("per_leg_leverage"), 2.0), 1.0)
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_net_usd = sum(
            (1.0 if as_float(p.get("hl_sign"), -1.0 if "short hl" in str(p.get("direction") or "").lower() else 1.0) > 0 else -1.0)
            * (as_float(p.get("hl_notional_usd")) - as_float(p.get("other_notional_usd")))
            for p in cd_pos.values()
            if isinstance(p, dict) and p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
        )
        cd_swept = _swept_usd(cd_st)
        cd_free = max(0.0, as_float(cd_st.get("free_cash_usd"), max(0.0, cd_eq - cd_locked - cd_swept)))
        cd_res_apr = max(0.0, as_float(cd_st.get("reserve_apr_pct"), as_float(cd_st.get("treasury_lending_apr_pct"), 0.0)))
        cd_live_apr = _weighted_positions_carry_apr_pct(
            cd_pos,
            equity_usd=cd_eq,
            swept_usd=cd_swept,
            reserve_apr_pct=cd_res_apr,
            notional_keys=("hl_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["cross_dex_paper"] = {
            "active": True,
            "equity_usd": cd_eq,
            "starting_capital_usd": as_float(cd_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(cd_gross / cd_eq, 3),
            "net_exposure_frac": round(cd_net_usd / cd_eq, 6),
            "positions_count": len(cd_pos),
            "deployed_frac": 0.0 if len(cd_pos) == 0 else round(min(1.0, max(0.0, cd_locked / cd_eq)), 6),
            "free_cash_usd": round(cd_free, 2),
            "swept_treasury_usd": round(cd_swept, 2),
            "in_centralized_treasury": bool(cd_st.get("in_centralized_treasury", len(cd_pos) == 0 and cd_swept > 0.0)),
            "capital_pullback_on_signal": bool(cd_st.get("capital_pullback_on_signal", False)),
            "returns": cd_rets,
            "returns_dt_hours": cd_rets_dt,
            "venue": "HL x Lighter/Extended",
        }
        if cd_live_apr is not None:
            out["cross_dex_paper"]["apr_pct"] = cd_live_apr

    # 2b. CEX x DEX Multi-Venue Paper (HL x OKX/Bybit/Binance)
    cxd_st = read_json_safe(data_root / "hl_cex_dex_paper" / "state.json")
    cxd_rets, cxd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cex_dex_paper" / "ticks.parquet")
    if cxd_st:
        cxd_rt = cxd_st.get("risk_telemetry") if isinstance(cxd_st.get("risk_telemetry"), dict) else {}
        cxd_pos = cxd_st.get("positions") if isinstance(cxd_st.get("positions"), dict) else {}
        cxd_eq = max(as_float(cxd_st.get("equity_usd"), 100_000.0), 1.0)
        cxd_swept = _swept_usd(cxd_st)
        cxd_free = max(0.0, as_float(cxd_st.get("free_cash_usd"), cxd_eq if (not cxd_pos and cxd_swept <= 0.0) else 0.0))
        cxd_unalloc = min(cxd_eq, cxd_free + cxd_swept)
        cxd_dep = 0.0 if len(cxd_pos) == 0 else round(min(1.0, max(0.0, 1.0 - cxd_unalloc / cxd_eq)), 6)
        raw_cxd_vb = cxd_rt.get("venue_breakdown_usd")
        cxd_res_apr = max(0.0, as_float(cxd_st.get("reserve_apr_pct"), as_float(cxd_st.get("treasury_lending_apr_pct"), 0.0)))
        cxd_live_apr = _weighted_positions_carry_apr_pct(
            cxd_pos,
            equity_usd=cxd_eq,
            swept_usd=cxd_swept,
            reserve_apr_pct=cxd_res_apr,
            notional_keys=("hl_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["cex_dex_paper"] = {
            "active": True,
            "equity_usd": cxd_eq,
            "starting_capital_usd": as_float(cxd_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(cxd_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(cxd_pos),
            "deployed_frac": cxd_dep,
            "free_cash_usd": round(cxd_free, 2),
            "swept_treasury_usd": round(cxd_swept, 2),
            "in_centralized_treasury": bool(cxd_st.get("in_centralized_treasury", len(cxd_pos) == 0 and cxd_swept > 0.0)),
            "capital_pullback_on_signal": bool(cxd_st.get("capital_pullback_on_signal", False)),
            "venue_breakdown_usd": (
                {str(k): as_float(v, 0.0) for k, v in raw_cxd_vb.items()} if isinstance(raw_cxd_vb, dict) else {}
            ),
            "returns": cxd_rets,
            "returns_dt_hours": cxd_rets_dt,
            "venue": "HL x OKX/Bybit/Binance",
        }
        if cxd_live_apr is not None:
            out["cex_dex_paper"]["apr_pct"] = cxd_live_apr

    # 2c. Zero-Beta Stat-Arb Pairs Paper (HyperCore mean-reversion)
    sa_st = read_json_safe(data_root / "hl_stat_arb_paper" / "state.json")
    sa_rets, sa_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_stat_arb_paper" / "ticks.parquet")
    if sa_st:
        sa_rt = sa_st.get("risk_telemetry") if isinstance(sa_st.get("risk_telemetry"), dict) else {}
        sa_pos = sa_st.get("positions") if isinstance(sa_st.get("positions"), dict) else {}
        sa_eq = max(as_float(sa_st.get("equity_usd"), 100_000.0), 1.0)
        sa_swept = _swept_usd(sa_st)
        sa_free = max(0.0, as_float(sa_st.get("free_cash_usd"), sa_eq if (not sa_pos and sa_swept <= 0.0) else 0.0))
        sa_unalloc = min(sa_eq, sa_free + sa_swept)
        sa_dep = 0.0 if len(sa_pos) == 0 else round(min(1.0, max(0.0, 1.0 - sa_unalloc / sa_eq)), 6)
        out["stat_arb_paper"] = {
            "active": True,
            "equity_usd": sa_eq,
            "starting_capital_usd": as_float(sa_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(sa_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(sa_pos),
            "deployed_frac": sa_dep,
            "free_cash_usd": round(sa_free, 2),
            "swept_treasury_usd": round(sa_swept, 2),
            "in_centralized_treasury": bool(sa_st.get("in_centralized_treasury", len(sa_pos) == 0 and sa_swept > 0.0)),
            "capital_pullback_on_signal": bool(sa_st.get("capital_pullback_on_signal", False)),
            "returns": sa_rets,
            "returns_dt_hours": sa_rets_dt,
            "venue": "HyperCore Stat-Arb",
        }

    # 3. HIP-3 Cross-Builder Split-Margin Paper
    h3_st = read_json_safe(data_root / "hl_hip3_paper" / "state.json")
    h3_rets, h3_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_hip3_paper" / "ticks.parquet")
    if h3_st:
        h3_pos = h3_st.get("positions") if isinstance(h3_st.get("positions"), dict) else {}
        h3_eq = max(as_float(h3_st.get("equity_usd"), 50_000.0), 1.0)
        h3_gross = sum(
            (
                max(0.0, as_float(p.get("short_notional_usd"))) + max(0.0, as_float(p.get("long_notional_usd")))
                if p.get("short_notional_usd") is not None and p.get("long_notional_usd") is not None
                else 2.0 * max(0.0, as_float(p.get("leg_notional_usd")))
            )
            for p in h3_pos.values()
            if isinstance(p, dict)
        )
        h3_locked = sum(as_float(p.get("margin_locked_usd")) for p in h3_pos.values() if isinstance(p, dict))
        h3_net_usd = sum(
            as_float(p.get("long_notional_usd")) - as_float(p.get("short_notional_usd"))
            for p in h3_pos.values()
            if isinstance(p, dict) and (p.get("long_notional_usd") is not None or p.get("short_notional_usd") is not None)
        )
        h3_swept = _swept_usd(h3_st)
        h3_free = max(0.0, as_float(h3_st.get("free_cash_usd"), max(0.0, h3_eq - h3_locked - h3_swept)))
        h3_res_apr = max(0.0, as_float(h3_st.get("reserve_apr_pct"), as_float(h3_st.get("treasury_lending_apr_pct"), 0.0)))
        h3_live_apr = _weighted_positions_carry_apr_pct(
            h3_pos,
            equity_usd=h3_eq,
            swept_usd=h3_swept,
            reserve_apr_pct=h3_res_apr,
            notional_keys=("short_notional_usd", "leg_notional_usd", "notional_usd"),
            apr_keys=(
                "ewma_24h_apr_pct",
                "ewma_spread_apr_pct",
                "live_net_spread_apr_pct",
                "live_spread_apr_pct",
                "spread_apr_pct",
                "entry_spread_apr_pct",
            ),
        )
        out["hip3_paper"] = {
            "active": True,
            "equity_usd": h3_eq,
            "starting_capital_usd": as_float(h3_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(h3_gross / h3_eq, 3),
            "net_exposure_frac": round(h3_net_usd / h3_eq, 6),
            "positions_count": len(h3_pos),
            "deployed_frac": 0.0 if len(h3_pos) == 0 else round(min(1.0, max(0.0, h3_locked / h3_eq)), 6),
            "free_cash_usd": round(h3_free, 2),
            "swept_treasury_usd": round(h3_swept, 2),
            "in_centralized_treasury": bool(h3_st.get("in_centralized_treasury", len(h3_pos) == 0 and h3_swept > 0.0)),
            "capital_pullback_on_signal": bool(h3_st.get("capital_pullback_on_signal", False)),
            "returns": h3_rets,
            "returns_dt_hours": h3_rets_dt,
            "venue": "HIP-3 Builders",
        }
        if h3_live_apr is not None:
            out["hip3_paper"]["apr_pct"] = h3_live_apr

    # 4. Metamodel Paper (Observation-only unless positive live OOS Sharpe)
    mm_st = read_json_safe(data_root / "hl_metamodel" / "state.json")
    mm_rets, mm_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_metamodel" / "ticks.parquet")
    if mm_st:
        mm_pos = mm_st.get("positions") if isinstance(mm_st.get("positions"), dict) else {}
        mm_lev = sum(_metamodel_position_gross(p) for p in mm_pos.values() if isinstance(p, dict))
        out["metamodel_paper"] = {
            "active": True,
            "equity_usd": as_float(mm_st.get("equity_usd"), 100_000.0),
            "starting_capital_usd": as_float(mm_st.get("starting_capital_usd"), 100_000.0),
            "leverage": round(mm_lev, 3),
            "net_exposure_frac": round(
                sum(as_float(p.get("hl_weight")) + as_float(p.get("cex_weight")) for p in mm_pos.values() if isinstance(p, dict)), 6
            ),
            "positions_count": len(mm_pos),
            "deployed_frac": round(min(1.0, max(0.0, mm_lev / 2.0)), 6),
            "returns": mm_rets,
            "returns_dt_hours": mm_rets_dt,
            "venue": "HL x CEX",
        }

    # 4b. Orthogonal Avellaneda-Stoikov Market Making sleeve (prefer hl_mm_paper_queue, fallback hl_mm_testnet)
    mm_as_dir = (
        data_root / "hl_mm_paper_queue"
        if (data_root / "hl_mm_paper_queue" / "summary.json").is_file()
        else data_root / "hl_mm_testnet"
    )
    mm_as_doc = read_json_safe(mm_as_dir / "summary.json")
    mm_as_rets, mm_as_rets_dt = _read_sleeve_tick_returns_with_dt(mm_as_dir / "ticks.parquet")
    if isinstance(mm_as_doc, dict) and isinstance(mm_as_doc.get("summaries"), dict):
        summaries = mm_as_doc["summaries"]
        raw_active_univ = mm_as_doc.get("active_universe")
        active_univ_set = (
            {str(c).strip() for c in raw_active_univ if str(c).strip()}
            if isinstance(raw_active_univ, list) and raw_active_univ
            else None
        )
        scoped_summaries = {
            k: v
            for k, v in summaries.items()
            if isinstance(v, dict)
            and (
                active_univ_set is None
                or str(v.get("coin") or k) in active_univ_set
                or abs(as_float(v.get("inventory_usd"), 0.0)) > 1e-6
            )
        }
        tot_fills = 0
        w_markout = 0.0
        w_markout_60s = 0.0
        fills_60s = 0
        tot_pnl = 0.0
        for s_val in scoped_summaries.values():
            f_cnt = int(as_float(s_val.get("fills_count")))
            tot_fills += f_cnt
            markout_val = as_float(
                s_val.get("vw_markout_5s_bps", s_val.get("avg_markout_5s_bps", s_val.get("avg_markout_bps")))
            )
            w_markout += f_cnt * markout_val
            if s_val.get("vw_markout_60s_bps") is not None or s_val.get("avg_markout_60s_bps") is not None:
                m60 = as_float(s_val.get("vw_markout_60s_bps", s_val.get("avg_markout_60s_bps")), float("nan"))
                if math.isfinite(m60) and f_cnt > 0:
                    w_markout_60s += f_cnt * m60
                    fills_60s += f_cnt
            tot_pnl += as_float(s_val.get("net_pnl_usd"))
        avg_markout = (w_markout / tot_fills) if tot_fills > 0 else 0.0
        avg_markout_60s = (w_markout_60s / fills_60s) if fills_60s > 0 else None
        mm_base_cap = max(as_float(mm_as_doc.get("starting_capital_usd"), 10_000.0), 1.0)
        mm_eq = as_float(mm_as_doc.get("equity_usd"), mm_base_cap + tot_pnl)
        out["mm_as_sleeve"] = {
            "active": True,
            "equity_usd": max(mm_eq, 1.0),
            "starting_capital_usd": mm_base_cap,
            "leverage": 1.0,
            "net_exposure_frac": 0.0,
            "positions_count": len(scoped_summaries),
            "fills_count": tot_fills,
            "avg_markout_bps": round(avg_markout, 3),
            "avg_markout_60s_bps": round(avg_markout_60s, 3) if avg_markout_60s is not None else None,
            "ledger_source": mm_as_dir.name,
            "deployed_frac": 1.0,
            "returns": mm_as_rets,
            "returns_dt_hours": mm_as_rets_dt,
            "venue": "HyperCore MM (Avellaneda-Stoikov)",
        }

    # 4c. Pendle Boros YU Paper
    boros_st = read_json_safe(data_root / "hl_boros_paper" / "state.json")
    boros_rets, boros_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_boros_paper" / "ticks.parquet")
    if boros_st:
        b_pos = boros_st.get("positions") if isinstance(boros_st.get("positions"), dict) else {}
        b_eq = max(as_float(boros_st.get("equity_usd"), 100_000.0), 1.0)
        b_collat = as_float(boros_st.get("collateral_used_usd"), 0.0)
        b_dep = round(min(1.0, max(0.0, b_collat / b_eq)), 6) if "collateral_used_usd" in boros_st else (1.0 if b_pos else 0.0)
        b_swept = _swept_usd(boros_st)
        b_res_apr = max(0.0, as_float(boros_st.get("reserve_apr_pct"), as_float(boros_st.get("treasury_lending_apr_pct"), 0.0)))
        b_live_apr = _weighted_positions_carry_apr_pct(
            b_pos,
            equity_usd=b_eq,
            swept_usd=b_swept,
            reserve_apr_pct=b_res_apr,
            notional_keys=("notional_usd", "yu_notional_usd"),
            apr_keys=("live_spread_apr_pct", "expected_carry_apr_pct", "entry_spread_apr_pct"),
        )
        b_locked_roe_cnt = 0
        b_roe_num = 0.0
        b_roe_den = 0.0
        for _bp in b_pos.values():
            if not isinstance(_bp, dict):
                continue
            _roe_p = as_float(
                _bp.get("gross_locked_roe_apr_pct"),
                as_float(_bp.get("live_spread_apr_pct"), as_float(_bp.get("spread_apr_pct"), 0.0)),
            )
            if _roe_p > 0.0:
                b_locked_roe_cnt += 1
                _w_p = max(
                    1.0,
                    as_float(
                        _bp.get("margin_locked_usd"),
                        as_float(_bp.get("collateral_posted_usd"), as_float(_bp.get("notional_usd"), 1.0)),
                    ),
                )
                b_roe_num += _w_p * _roe_p
                b_roe_den += _w_p
        b_expected_roe = round(b_roe_num / b_roe_den, 4) if b_roe_den > 0.0 else (b_live_apr or 0.0)
        out["boros_paper"] = {
            "active": True,
            "equity_usd": b_eq,
            "starting_capital_usd": as_float(boros_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(boros_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(b_pos),
            "locked_roe_positions_count": b_locked_roe_cnt,
            "expected_roe_pct": b_expected_roe,
            "ticks": int(as_float(boros_st.get("ticks_count", boros_st.get("ticks")), len(boros_rets))),
            "deployed_frac": b_dep,
            "returns": boros_rets,
            "returns_dt_hours": boros_rets_dt,
            "venue": "Pendle Boros",
        }
        if b_live_apr is not None:
            out["boros_paper"]["apr_pct"] = b_live_apr

    # 4d. Micro-Alpha (:00 + H2) Paper
    ma_st = read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json")
    ma_rets, ma_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_micro_alpha_paper" / "ticks.parquet")
    if ma_st:
        ma_pos = ma_st.get("positions") if isinstance(ma_st.get("positions"), dict) else {}
        ma_spos = ma_st.get("settlement_positions") if isinstance(ma_st.get("settlement_positions"), dict) else {}
        ma_eq = max(as_float(ma_st.get("equity_usd"), 100_000.0), 1.0)
        ma_ntl = as_float(ma_st.get("gross_notional_usd"), 0.0)
        if ma_ntl <= 0.0 and (ma_pos or ma_spos):
            ma_ntl = sum(
                max(0.0, as_float(p.get("notional_usd")))
                for p in ma_pos.values()
                if isinstance(p, dict) and p.get("status") == "open"
            ) + sum(
                max(0.0, as_float(p.get("notional_usd")))
                for p in ma_spos.values()
                if isinstance(p, dict)
            )
        ma_dep = round(min(1.0, max(0.0, ma_ntl / ma_eq)), 6) if (ma_ntl > 0.0 or "gross_notional_usd" in ma_st) else (1.0 if (ma_pos or ma_spos) else 0.0)
        ma_signed_ntl = sum(
            (1.0 if str(p.get("side") or "long").lower() == "long" else -1.0) * max(0.0, as_float(p.get("notional_usd")))
            for p in ma_pos.values()
            if isinstance(p, dict) and p.get("status") == "open"
        ) + sum(
            (1.0 if str(p.get("side") or "short").lower() == "long" else -1.0) * max(0.0, as_float(p.get("notional_usd")))
            for p in ma_spos.values()
            if isinstance(p, dict)
        )
        out["micro_alpha_paper"] = {
            "active": True,
            "equity_usd": ma_eq,
            "starting_capital_usd": as_float(ma_st.get("starting_capital_usd"), 100_000.0),
            "leverage": as_float(ma_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": round(ma_signed_ntl / ma_eq, 6),
            "positions_count": len(ma_pos) + len(ma_spos),
            "ticks": int(as_float(ma_st.get("ticks_count", ma_st.get("ticks")), len(ma_rets))),
            "last_tick_ms": as_int(ma_st.get("last_tick_ms", ma_st.get("observed_at_ms")), 0),
            "deployed_frac": ma_dep,
            "closed_trades_count": as_int(ma_st.get("closed_trades_count", ma_st.get("closed_trades")), 0),
            "sharpe_ex_outliers": ma_st.get("sharpe_ex_outliers", ma_st.get("ex_outlier_sharpe")),
            "returns": ma_rets,
            "returns_dt_hours": ma_rets_dt,
            "venue": "HyperCore Micro-Alpha",
        }

    # 4e. Ultra-Liquid Cross-Sectional Alpha, Funding-Shock, US-Session/Vol-Surge, CLV-14 & Funding-VR Paper Sleeves
    xs_st = read_json_safe(data_root / "hl_xsec_alpha_paper" / "state.json")
    xs_rets, xs_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xsec_alpha_paper" / "ticks.parquet")
    xsfs_st = read_json_safe(data_root / "hl_xs_funding_shock_paper" / "state.json")
    xsfs_rets, xsfs_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_funding_shock_paper" / "ticks.parquet")
    xssv_st = read_json_safe(data_root / "hl_xs_session_vol_paper" / "state.json")
    xssv_rets, xssv_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_session_vol_paper" / "ticks.parquet")
    xsclv_st = read_json_safe(data_root / "hl_xs_clv_pressure_paper" / "state.json")
    xsclv_rets, xsclv_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet")
    xsfvr_st = read_json_safe(data_root / "hl_xs_funding_vr_paper" / "state.json")
    xsfvr_rets, xsfvr_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_xs_funding_vr_paper" / "ticks.parquet")
    pap_st = read_json_safe(data_root / "hl_promoted_alpha_pool_paper" / "state.json")
    pap_ticks_path = data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet"
    pap_rets, pap_rets_dt = _read_sleeve_tick_returns_with_dt(pap_ticks_path)
    for xs_name, s_doc, s_rets, s_dts, venue_lbl in (
        ("xsec_alpha_paper", xs_st, xs_rets, xs_rets_dt, "HyperCore Cross-Sectional Alpha"),
        ("xs_funding_shock_paper", xsfs_st, xsfs_rets, xsfs_rets_dt, "HyperCore XS Funding-Shock"),
        ("xs_session_vol_paper", xssv_st, xssv_rets, xssv_rets_dt, "HyperCore XS Session/Vol"),
        ("xs_clv_pressure_paper", xsclv_st, xsclv_rets, xsclv_rets_dt, "HyperCore XS CLV-14"),
        ("xs_funding_vr_paper", xsfvr_st, xsfvr_rets, xsfvr_rets_dt, "HyperCore XS Funding-VR"),
        ("promoted_alpha_pool_paper", pap_st, pap_rets, pap_rets_dt, "HyperCore Promoted Neutral Alpha Pool"),
    ):
        if s_doc:
            xs_pos = s_doc.get("positions") if isinstance(s_doc.get("positions"), dict) else {}
            xs_eq = max(as_float(s_doc.get("equity_usd"), 50_000.0), 1.0)
            xs_locked = as_float(s_doc.get("margin_locked_usd"), 0.0)
            xs_ntl = as_float(s_doc.get("gross_notional_usd"), 0.0)
            xs_dep = (
                round(min(1.0, max(0.0, xs_locked / xs_eq)), 6)
                if xs_locked > 0.0
                else (round(min(1.0, max(0.0, (xs_ntl / 3.0) / xs_eq)), 6) if xs_ntl > 0.0 else 0.0)
            )
            xs_swept = max(0.0, as_float(s_doc.get("swept_treasury_usd"), 0.0))
            out[xs_name] = {
                "active": True,
                "equity_usd": xs_eq,
                "starting_capital_usd": as_float(s_doc.get("starting_capital_usd"), 50_000.0),
                "leverage": as_float(s_doc.get("gross_leverage"), 0.0),
                "net_exposure_frac": round(as_float(s_doc.get("net_dollar_exposure_usd"), 0.0) / xs_eq, 6),
                "net_btc_beta": round(as_float(s_doc.get("net_btc_beta"), 0.0), 4),
                "positions_count": len(xs_pos),
                "ticks": len(s_rets),
                "deployed_frac": xs_dep,
                "swept_share": round(min(1.0, max(0.0, xs_swept / xs_eq)), 6),
                "reserve_apr_pct": round(as_float(s_doc.get("reserve_apr_pct"), 0.0), 4),
                "closed_trades_count": as_int(s_doc.get("closed_trades_count"), 0),
                "returns": s_rets,
                "returns_dt_hours": s_dts,
                "venue": venue_lbl,
            }
            if xs_name == "promoted_alpha_pool_paper":
                from hl_quant.hl_promoted_alpha_pool import (
                    _read_sleeve_tick_metrics,
                    build_promoted_alphas_view,
                )

                pool_view = build_promoted_alphas_view(data_root)
                pap_tm = _read_sleeve_tick_metrics(pap_ticks_path)
                out[xs_name]["pool_summary"] = pool_view
                out[xs_name]["pool_tick_metrics"] = pap_tm
                out[xs_name]["sleeve_live_hours"] = pap_tm.get("clean_live_hours", 0.0)
                out[xs_name]["pool_integrity_errors"] = list(pool_view.get("integrity_errors") or [])

    # 5. Live HLP & Tier-0 Stable Lending Reserve benchmark APRs
    ys = read_json_safe(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    ys_inputs = (ys.get("inputs") or {}) if isinstance(ys, dict) else {}

    hlp_apr = default_hlp_apr_pct
    if sp_st and as_float(sp_st.get("hlp_apr_pct")) != 0.0:
        hlp_apr = as_float(sp_st.get("hlp_apr_pct"))
    elif as_float(ys_inputs.get("hlp_apr_pct")) != 0.0:
        hlp_apr = as_float(ys_inputs.get("hlp_apr_pct"))
    else:
        fh = read_json_safe(data_root / "hl_frontier_history" / "latest_summary.json")
        if fh and as_float(fh.get("hlp_apr_pct")) != 0.0:
            hlp_apr = as_float(fh.get("hlp_apr_pct"))
        else:
            oc = read_json_safe(data_root / "hl_onchain_events" / "latest_snapshot.json")
            if oc and as_float(oc.get("hlp_apr_pct")) != 0.0:
                hlp_apr = as_float(oc.get("hlp_apr_pct"))

    from hl_quant.hl_hyperevm_yield_stack import (
        is_allocatable_yield_stack_strategy,
        is_tier0_lending_pool_eligible,
    )

    tier0_candidates: list[float] = []
    cross_chain_tier0: list[float] = []
    morpho_apy = as_float(ys_inputs.get("morpho_feusd_apy_pct"))
    morpho_tvl = ys_inputs.get("morpho_feusd_tvl_usd")
    if morpho_apy > 0.0 and (morpho_tvl is None or as_float(morpho_tvl) >= tier0_lending_min_tvl_usd):
        tier0_candidates.append(min(25.0, morpho_apy))
    for apy_key, tvl_key in (
        ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
        ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
        ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
        ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
        ("felix_feusd_stability_apy_pct", "felix_feusd_stability_tvl_usd"),
        ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
    ):
        if not is_tier0_lending_pool_eligible(ys_inputs, apy_key):
            continue
        cand_apy = as_float(ys_inputs.get(apy_key))
        cand_tvl = ys_inputs.get(tvl_key)
        if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= tier0_lending_min_tvl_usd):
            tier0_candidates.append(min(25.0, cand_apy))
    for apy_key, tvl_key in (
        ("arb_morpho_gtusdgp_apy_pct", "arb_morpho_gtusdgp_tvl_usd"),
        ("eth_fluid_lite_usdc_apy_pct", "eth_fluid_lite_usdc_tvl_usd"),
    ):
        cand_apy = as_float(ys_inputs.get(apy_key))
        cand_tvl = ys_inputs.get(tvl_key)
        if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= max(tier0_lending_min_tvl_usd, 5_000_000.0)):
            cross_chain_tier0.append(min(25.0, cand_apy))

    # HyperEVM Yield Stack health & net APR (gated by hl_hyperevm_defi peg & frontier_persistence LTV/health)
    evm_snap = read_json_safe(data_root / "hl_hyperevm_defi" / "snapshot.json") or {}
    if not tier0_candidates and evm_snap:
        # Fallback to hl_hyperevm_defi/snapshot.json (matching hl_payback.resolve_live_reserve_benchmark_apr)
        for key in ("tier0_lending_apr_pct", "tier0_apr_pct", "best_stable_lending_apr_pct", "stable_lending_apr_pct"):
            val = as_float(evm_snap.get(key))
            if val > 0.0:
                tier0_candidates.append(min(25.0, val))
        evm_inputs = evm_snap.get("inputs") if isinstance(evm_snap.get("inputs"), dict) else evm_snap
        for apy_key, tvl_key in (
            ("morpho_feusd_apy_pct", "morpho_feusd_tvl_usd"),
            ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
            ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
            ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
            ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
            ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
        ):
            if not is_tier0_lending_pool_eligible(evm_inputs, apy_key):
                continue
            cand_apy = as_float(evm_inputs.get(apy_key))
            cand_tvl = evm_inputs.get(tvl_key)
            if cand_apy > 0.0 and (cand_tvl is None or as_float(cand_tvl) >= tier0_lending_min_tvl_usd):
                tier0_candidates.append(min(25.0, cand_apy))
    if cross_chain_tier0:
        # Diversified top-3 average across HyperEVM + vetted L2/Mainnet T+0 pools (50% HyperEVM / 50% cross-chain mix)
        hevm_best = max(tier0_candidates) if tier0_candidates else default_tier0_lending_apr_pct
        top_pools = sorted([hevm_best, *cross_chain_tier0], reverse=True)[:3]
        tier0_apr = sum(top_pools) / len(top_pools)
    else:
        tier0_apr = max(tier0_candidates) if tier0_candidates else default_tier0_lending_apr_pct
    fh_snap = read_json_safe(data_root / "hl_frontier_history" / "latest_summary.json") or {}
    evm_chain = (evm_snap.get("chain") or {}) if isinstance(evm_snap.get("chain"), dict) else evm_snap
    peg_disc_bps = abs(as_float(evm_chain.get("usdt0_peg_discount_bps"), 0.0))
    peg_healthy = peg_disc_bps <= 50.0
    if evm_snap.get("peg_healthy") is False or fh_snap.get("peg_healthy") is False or fh_snap.get("evm_healthy") is False or fh_snap.get("ltv_breach") is True:
        peg_healthy = False
    ys_strategies = [
        s for s in ((ys.get("strategies") or []) if isinstance(ys, dict) else [])
        if isinstance(s, dict)
        and is_allocatable_yield_stack_strategy(s)
        and as_float(s.get("net_deposit_apr_pct"), 0.0) > 0.0
        and (s.get("liq_buffer_pct") is None or as_float(s.get("liq_buffer_pct"), 0.0) >= 20.0)
    ]
    ys_apr = max((as_float(s.get("net_deposit_apr_pct")) for s in ys_strategies), default=0.0)
    ys_protocol_aprs: dict[str, float] = {}
    for _ys_row in ys_strategies:
        _ys_name = str(_ys_row.get("name") or "").strip().lower()
        _ys_row_apr = as_float(_ys_row.get("net_deposit_apr_pct"), 0.0)
        _explicit_group = str(_ys_row.get("issuer_group") or "").strip().lower()
        if _explicit_group:
            _proto_key = _explicit_group
        elif any(k in _ys_name for k in ("liminal", "limusd", "xhype", "roxlim")):
            _proto_key = "liminal"
        elif any(k in _ys_name for k in ("usdai", "susdai")):
            _proto_key = "usdai"
        elif any(k in _ys_name for k in ("axis", "susdx")):
            _proto_key = "axis"
        elif any(k in _ys_name for k in ("tori", "strusd")):
            _proto_key = "tori"
        elif any(k in _ys_name for k in ("infinifi", "siusd")):
            _proto_key = "infinifi"
        elif any(k in _ys_name for k in ("midas", "mhyper", "mfone")):
            _proto_key = "midas"
        elif any(k in _ys_name for k in ("ethena", "susde")):
            _proto_key = "ethena"
        elif "valantis" in _ys_name:
            _proto_key = "valantis"
        elif "kinetiq" in _ys_name or "khype" in _ys_name:
            _proto_key = "kinetiq"
        elif "sthype" in _ys_name:
            _proto_key = "sthype"
        elif "morpho" in _ys_name or "felix" in _ys_name:
            _proto_key = "morpho_felix"
        elif _ys_name:
            _proto_key = _ys_name.split()[0]
        else:
            continue
        if _ys_row_apr > ys_protocol_aprs.get(_proto_key, 0.0):
            ys_protocol_aprs[_proto_key] = _ys_row_apr
    ys_healthy = bool(peg_healthy and ys_strategies and ys_apr > 0.0)

    out["tier0_lending_reserve"] = {
        "active": True,
        "apr_pct": round(tier0_apr, 2),
        "yield_stack_apr_pct": round(ys_apr, 2),
        "yield_stack_healthy": ys_healthy,
        "yield_stack_protocol_count": len(ys_protocol_aprs),
        "yield_stack_protocol_aprs": {k: round(v, 4) for k, v in ys_protocol_aprs.items()},
        "live_hyperliquid_earn_usdc_apy_pct": round(as_float(ys_inputs.get("hyperliquid_earn_usdc_apy_pct"), 0.0), 4),
        "live_susde_apr_pct": round(as_float(ys_inputs.get("susde_live_apr_pct"), 0.0), 4),
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperEVM + Multi-Chain Lending (Morpho/Fluid)",
    }
    out["hlp_savings_reserve"] = {
        "active": True,
        "apr_pct": round(hlp_apr, 2),
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperCore HLP Vault",
    }
    _ticks_by_sleeve = {
        "spot_perp_paper": data_root / "hl_spot_perp_paper" / "ticks.parquet",
        "cross_dex_paper": data_root / "hl_cross_dex_paper" / "ticks.parquet",
        "cex_dex_paper": data_root / "hl_cex_dex_paper" / "ticks.parquet",
        "stat_arb_paper": data_root / "hl_stat_arb_paper" / "ticks.parquet",
        "hip3_paper": data_root / "hl_hip3_paper" / "ticks.parquet",
        "boros_paper": data_root / "hl_boros_paper" / "ticks.parquet",
        "micro_alpha_paper": data_root / "hl_micro_alpha_paper" / "ticks.parquet",
        "xsec_alpha_paper": data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
        "xs_funding_shock_paper": data_root / "hl_xs_funding_shock_paper" / "ticks.parquet",
        "xs_session_vol_paper": data_root / "hl_xs_session_vol_paper" / "ticks.parquet",
        "xs_clv_pressure_paper": data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet",
        "xs_funding_vr_paper": data_root / "hl_xs_funding_vr_paper" / "ticks.parquet",
        "promoted_alpha_pool_paper": pap_ticks_path,
        "metamodel_paper": data_root / "hl_metamodel" / "ticks.parquet",
        "mm_as_sleeve": mm_as_dir / "ticks.parquet",
    }
    _state_docs_by_sleeve = {
        "spot_perp_paper": sp_st,
        "cross_dex_paper": cd_st,
        "cex_dex_paper": cxd_st,
        "stat_arb_paper": sa_st,
        "hip3_paper": h3_st,
        "boros_paper": boros_st,
        "micro_alpha_paper": ma_st,
        "xsec_alpha_paper": xs_st,
        "xs_funding_shock_paper": xsfs_st,
        "xs_session_vol_paper": xssv_st,
        "xs_clv_pressure_paper": xsclv_st,
        "xs_funding_vr_paper": xsfvr_st,
        "promoted_alpha_pool_paper": pap_st,
        "metamodel_paper": mm_st,
        "mm_as_sleeve": mm_as_doc,
    }
    for s_name, t_path in _ticks_by_sleeve.items():
        if s_name not in out:
            continue
        tick_dd = _read_sleeve_trailing_dd_pct(t_path)
        s_doc = _state_docs_by_sleeve.get(s_name)
        state_dd = as_float(s_doc.get("trailing_dd_pct"), 0.0) if isinstance(s_doc, dict) else 0.0
        out[s_name]["trailing_dd_pct"] = max(as_float(out[s_name].get("trailing_dd_pct"), 0.0), tick_dd, state_dd)
        epoch_eq = _read_sleeve_epoch_start_equity_usd(t_path)
        if epoch_eq is not None and epoch_eq > 0.0:
            out[s_name]["epoch_start_equity_usd"] = round(epoch_eq, 4)
        if isinstance(s_doc, dict):
            s_eq_cur = max(as_float(out[s_name].get("equity_usd"), as_float(s_doc.get("equity_usd"), 0.0)), 0.0)
            s_swept_cur = _swept_usd(s_doc)
            if "swept_treasury_usd" not in out[s_name]:
                out[s_name]["swept_treasury_usd"] = round(s_swept_cur, 2)
            out[s_name]["swept_share"] = (
                round(min(1.0, max(0.0, s_swept_cur / s_eq_cur)), 6) if s_eq_cur > 0.0 else 0.0
            )
            res_apr_s = max(
                0.0,
                as_float(s_doc.get("reserve_apr_pct"), 0.0),
                as_float(s_doc.get("treasury_lending_apr_pct"), 0.0),
                as_float(s_doc.get("idle_cash_lending_apr_pct"), 0.0),
            )
            out[s_name]["reserve_apr_pct"] = round(res_apr_s, 4)
            out[s_name]["cum_idle_yield_usd"] = round(
                max(
                    0.0,
                    as_float(s_doc.get("cum_idle_yield_usd"), 0.0),
                    as_float(s_doc.get("cum_tier0_lending_yield_usd"), 0.0),
                    as_float(s_doc.get("idle_cash_yield_usd"), 0.0),
                ),
                6,
            )
            out[s_name]["closed_pairs_count"] = as_int(
                s_doc.get(
                    "closed_pairs_count",
                    s_doc.get("closed_trades_count", s_doc.get("closed_positions_count")),
                ),
                0,
            )
            raw_paid_cnt = s_doc.get("payback_achieved_count", s_doc.get("paid_back_count"))
            out[s_name]["payback_achieved_count"] = (
                as_int(raw_paid_cnt, 0) if raw_paid_cnt is not None else None
            )
        daily_rets, days_tracked, elapsed_days = _read_sleeve_daily_returns_and_days(t_path)
        out[s_name].setdefault("daily_returns", daily_rets)
        out[s_name].setdefault("days_tracked", days_tracked)
        out[s_name].setdefault("elapsed_days", round(elapsed_days, 3))
        full_rets, full_dts = _read_sleeve_tick_returns_with_dt(t_path, slice_epoch=False)
        if full_rets:
            out[s_name].setdefault("full_returns", full_rets)
            out[s_name].setdefault("full_returns_dt_hours", full_dts)
        if (
            s_name in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper")
            and isinstance(s_doc, dict)
            and t_path.is_file()
        ):
            try:
                _cdf = pd.read_parquet(t_path)
                _cts_col = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in _cdf.columns), None)
                if _cts_col is not None and "tick_costs_usd" in _cdf.columns and len(_cdf) >= 6:
                    _cord = _cdf.copy()
                    _cord["_cts"] = pd.to_numeric(_cord[_cts_col], errors="coerce")
                    _cord = _cord.dropna(subset=["_cts"]).sort_values("_cts").drop_duplicates(subset=["_cts"], keep="last")
                    if len(_cord) >= 6:
                        _t0_ms = float(_cord["_cts"].iloc[0])
                        _t1_ms = float(_cord["_cts"].iloc[-1])
                        _el_d = (_t1_ms - _t0_ms) / 86_400_000.0
                        if _el_d >= 2.0:
                            _post_costs = float(
                                pd.to_numeric(_cord["tick_costs_usd"].iloc[1:], errors="coerce").fillna(0.0).abs().sum()
                            )
                            _pos_map = s_doc.get("positions") if isinstance(s_doc.get("positions"), dict) else {}
                            _open_post_t0 = 0.0
                            for _pv in _pos_map.values():
                                if isinstance(_pv, dict) and as_float(_pv.get("opened_ms"), 0.0) > _t0_ms:
                                    _open_post_t0 += abs(as_float(_pv.get("cum_cost_usd"), as_float(_pv.get("entry_cost_usd"), 0.0)))
                            _churn_costs = max(0.0, _post_costs - _open_post_t0)
                            _daily_fee_burn = _churn_costs / _el_d
                            _earned_carry = (
                                max(0.0, as_float(s_doc.get("cum_funding_usd"), 0.0))
                                + max(
                                    0.0,
                                    as_float(s_doc.get("cum_idle_yield_usd"), 0.0),
                                    as_float(s_doc.get("cum_tier0_lending_yield_usd"), 0.0),
                                    as_float(s_doc.get("idle_cash_yield_usd"), 0.0),
                                )
                                + max(0.0, as_float(s_doc.get("cum_hlp_yield_usd"), 0.0))
                                + max(0.0, as_float(s_doc.get("cum_collateral_yield_usd"), 0.0))
                            )
                            _eq_basis = max(as_float(out[s_name].get("equity_usd"), as_float(s_doc.get("equity_usd"), 100_000.0)), 1.0)
                            if out[s_name].get("apr_pct") is not None:
                                _daily_carry = (max(0.0, as_float(out[s_name].get("apr_pct"), 0.0)) / 100.0) * _eq_basis / 365.0
                            else:
                                _daily_carry = _earned_carry / _el_d
                            _churn_warn = _daily_fee_burn > max(0.05, _daily_carry)
                            out[s_name].setdefault("daily_carry_usd", round(_daily_carry, 4))
                            out[s_name].setdefault("daily_fee_burn_usd", round(_daily_fee_burn, 4))
                            out[s_name].setdefault(
                                "fee_to_carry_ratio",
                                round(_daily_fee_burn / max(_daily_carry, 0.01), 4) if _daily_carry > 0.01 else None,
                            )
                            out[s_name].setdefault("fee_churn_warning", bool(_churn_warn))
                            out[s_name].setdefault(
                                "churn_fee_drag_apr_pct",
                                round((_daily_fee_burn * 365.0 / _eq_basis) * 100.0, 4),
                            )
            except Exception as exc:
                # Intentional broad catch: best-effort diagnostics over arbitrary parquet content must not abort the tick.
                logger.warning("autopilot_fee_churn_metrics_failed strategy=%s: %s", s_name, safe_exc_summary(exc))
        if "cusum_z_returns" not in out[s_name]:
            out[s_name]["cusum_z_returns"] = extract_ticks_parquet_z_returns(t_path)
            out[s_name]["cusum_z_from_ticks"] = True
    return out


def _is_14d_track_confirmed(
    name: str,
    info: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    go_live_gate: dict[str, Any] | None = None,
) -> bool:
    """Return True if ``name`` has confirmed the 14-day track record / Mainnet Go-Live Gate."""
    if cfg.enforce_readiness_caps and str(info.get("readiness_tier") or "").strip().lower() == "observation":
        return False
    if cfg.enable_sleeve_dd_brake and as_float(info.get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct:
        return False
    if info.get("go_live_gate_passed") is not None:
        return bool(info["go_live_gate_passed"])
    has_explicit_days = info.get("days_tracked") is not None or info.get("confirmed_track_days") is not None
    days = as_float(info.get("days_tracked"), as_float(info.get("confirmed_track_days"), 0.0))
    gate = go_live_gate if isinstance(go_live_gate, dict) else info.get("go_live_gate")
    if isinstance(gate, dict):
        if gate.get("ready_for_mainnet") is False:
            return False
        if gate.get("ready_for_mainnet") is True:
            if has_explicit_days:
                return days >= float(cfg.go_live_gate_min_days)
            return True
    return days >= float(cfg.go_live_gate_min_days)


def _is_micro_alpha_statistically_proven(
    info: dict[str, Any],
    *,
    cfg: AutopilotConfig,
) -> bool:
    """Return True only when Micro-Alpha has >=100 closed trades and statistically positive ex-outlier Sharpe."""
    if not isinstance(info, dict) or not info:
        return False
    closed_trades = max(
        as_int(info.get("closed_trades"), 0),
        as_int(info.get("closed_trades_count"), 0),
        as_int(info.get("closed_pairs_count"), 0),
    )
    if closed_trades < int(cfg.micro_alpha_min_closed_trades):
        return False
    raw_ex_sh = info.get("sharpe_ex_outliers")
    if raw_ex_sh is None:
        raw_ex_sh = info.get("ex_outlier_sharpe")
    if raw_ex_sh is not None:
        ex_sh = as_float(raw_ex_sh, float("nan"))
        return math.isfinite(ex_sh) and ex_sh >= float(cfg.micro_alpha_min_ex_outlier_sharpe)
    rets = [
        as_float(r, 0.0)
        for r in (info.get("returns") or [])
        if isinstance(r, (int, float)) and math.isfinite(float(r))
    ]
    if len(rets) < 5:
        return False
    dts_raw = info.get("returns_dt_hours")
    dts = list(dts_raw) if isinstance(dts_raw, list) and len(dts_raw) == len(rets) else None
    max_idx = max(range(len(rets)), key=lambda i: rets[i])
    trimmed_rets = [r for i, r in enumerate(rets) if i != max_idx]
    trimmed_dts = [d for i, d in enumerate(dts) if i != max_idx] if dts is not None else None
    sh_ex, _ = _sleeve_sharpe_and_vol(trimmed_rets, dt_hours=trimmed_dts)
    return math.isfinite(sh_ex) and sh_ex >= float(cfg.micro_alpha_min_ex_outlier_sharpe)


def _extract_readiness_meta(s_info: dict[str, Any]) -> tuple[float | None, str, bool]:
    """Extract (readiness_cap_weight, readiness_tier_lc, has_metadata) from sleeve snapshot."""
    if not isinstance(s_info, dict) or not s_info:
        return None, "", False
    rd = s_info.get("readiness") if isinstance(s_info.get("readiness"), dict) else {}
    rc: float | None = None
    if rd.get("recommended_cap_weight_pct") is not None:
        rc = max(0.0, as_float(rd.get("recommended_cap_weight_pct"), 0.0) / 100.0)
    elif s_info.get("readiness_cap_weight") is not None:
        rc = max(0.0, as_float(s_info.get("readiness_cap_weight"), 0.0))
    elif s_info.get("recommended_cap_weight_pct") is not None:
        rc = max(0.0, as_float(s_info.get("recommended_cap_weight_pct"), 0.0) / 100.0)
    tier_lc = str(rd.get("tier") or s_info.get("readiness_tier") or "").strip().lower()
    has_meta = (rc is not None) or bool(tier_lc)
    return rc, tier_lc, has_meta


def _is_negative_itd_observation_sleeve(s_info: dict[str, Any] | None) -> bool:
    """Return True when a sleeve is in Observation tier (or <=0 readiness cap) AND has negative ITD/epoch equity."""
    if not isinstance(s_info, dict) or not s_info:
        return False
    rc_v, tier_lc, _has_rd = _extract_readiness_meta(s_info)
    if tier_lc != "observation" and not (rc_v is not None and float(rc_v) <= 0.0):
        return False
    st_v = _sleeve_health_baseline_equity_usd(s_info, as_float(s_info.get("starting_capital_usd"), 0.0))
    eq_v = as_float(s_info.get("equity_usd"), st_v)
    return st_v > 0.0 and eq_v < st_v


def _is_boros_sandbox_eligible(info: dict[str, Any] | None, cfg: AutopilotConfig) -> bool:
    """Return True when ``boros_paper`` qualifies for intermediate 3%-5% sandbox allocation.

    Unlocks bounded sandbox capital when Boros holds active locked-ROE spread positions with
    positive expected ROE and non-negative active-epoch equity, while keeping full-scale 10% cap
    gated by ``boros_min_closed_trades``.
    """
    if not isinstance(info, dict) or not info:
        return False
    if cfg.boros_sandbox_weight_cap <= 0.0 or cfg.boros_sandbox_min_open_positions <= 0:
        return False
    b_start = _sleeve_health_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
    b_eq = as_float(info.get("equity_usd"), 0.0)
    if b_start > 0.0 and b_eq < b_start:
        return False
    if as_float(info.get("trailing_dd_pct"), 0.0) >= cfg.sleeve_dd_stop_pct:
        return False
    pos_cnt = as_int(info.get("positions_count"), as_int(info.get("positions"), 0))
    locked_cnt = as_int(info.get("locked_roe_positions_count"), pos_cnt)
    if min(pos_cnt, locked_cnt) < cfg.boros_sandbox_min_open_positions:
        return False
    exp_roe = as_float(info.get("expected_roe_pct"), as_float(info.get("apr_pct"), 0.0))
    return exp_roe > 0.0


def _promoted_pool_graduation_policy(cfg: AutopilotConfig) -> Any:
    """Build :class:`PromotedPoolGraduationPolicy` from ``AutopilotConfig`` fields."""
    from hl_quant.hl_promoted_alpha_pool import PromotedPoolGraduationPolicy

    sb_cap = min(0.25, max(0.0, float(cfg.promoted_pool_sandbox_weight_cap)))
    core_cap = min(0.35, max(sb_cap, float(cfg.promoted_pool_core_weight_cap)))
    return PromotedPoolGraduationPolicy(
        sandbox_weight_cap=sb_cap,
        core_weight_cap=core_cap,
        min_active_models=max(1, int(cfg.promoted_pool_min_active_models)),
        sandbox_min_models=max(1, int(cfg.promoted_pool_sandbox_min_models)),
        sandbox_min_hours=max(24.0, float(cfg.promoted_pool_sandbox_min_hours)),
        sandbox_min_sharpe=float(cfg.promoted_pool_sandbox_min_sharpe),
        sandbox_max_dd_pct=max(0.5, float(cfg.promoted_pool_sandbox_max_dd_pct)),
        sandbox_max_abs_btc_beta=max(0.05, float(cfg.promoted_pool_sandbox_max_abs_btc_beta)),
        core_min_models=max(1, int(cfg.promoted_pool_core_min_models)),
        core_min_hours=max(float(cfg.promoted_pool_sandbox_min_hours), float(cfg.promoted_pool_core_min_hours)),
        core_min_sharpe=float(cfg.promoted_pool_core_min_sharpe),
        core_max_dd_pct=max(0.5, float(cfg.promoted_pool_core_max_dd_pct)),
        core_max_abs_btc_beta=max(0.05, float(cfg.promoted_pool_core_max_abs_btc_beta)),
    )


def _evaluate_promoted_pool_for_autopilot(
    info: dict[str, Any] | None,
    cfg: AutopilotConfig,
) -> dict[str, Any]:
    """Evaluate strict fail-closed Shadow (0%) -> Sandbox (48h+) -> Core (168h+) graduation for Autopilot."""
    from hl_quant.hl_promoted_alpha_pool import evaluate_promoted_pool_graduation

    s_info = info if isinstance(info, dict) else {}
    p_summary = s_info.get("pool_summary") if isinstance(s_info.get("pool_summary"), dict) else None
    t_metrics = s_info.get("pool_tick_metrics") if isinstance(s_info.get("pool_tick_metrics"), dict) else None
    return evaluate_promoted_pool_graduation(
        p_summary,
        s_info,
        policy=_promoted_pool_graduation_policy(cfg),
        tick_metrics=t_metrics,
    )


def _compute_sleeve_hard_cap(
    name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    sa_confirmed: bool,
    ma_confirmed: bool,
) -> float:
    base_cap = cfg.max_single_sleeve_weight
    if name == "mm_as_sleeve":
        base_cap = min(base_cap, cfg.max_mm_sleeve_weight)
    elif name == "boros_paper":
        b_info_cap = sleeves.get("boros_paper") or {}
        b_closed_cap = as_int(b_info_cap.get("closed_pairs_count", b_info_cap.get("closed_trades_count")), 0)
        b_eq_cap = as_float(b_info_cap.get("equity_usd"), 0.0)
        b_start_cap = _sleeve_graduation_baseline_equity_usd(
            b_info_cap, as_float(b_info_cap.get("starting_capital_usd"), 0.0)
        )
        b_full_proven_cap = (
            cfg.boros_min_closed_trades <= 0
            or (b_closed_cap >= cfg.boros_min_closed_trades and (b_start_cap <= 0.0 or b_eq_cap > b_start_cap))
        )
        if b_full_proven_cap:
            base_cap = min(base_cap, 0.10)
        elif _is_boros_sandbox_eligible(b_info_cap, cfg):
            base_cap = min(base_cap, cfg.boros_sandbox_weight_cap)
        else:
            base_cap = 0.0
    elif name == "micro_alpha_paper":
        if cfg.enable_go_live_gate_scaling:
            ma_cap = cfg.micro_alpha_post_gate_cap_weight if ma_confirmed else cfg.micro_alpha_pre_gate_cap_weight
            base_cap = min(base_cap, ma_cap)
        else:
            base_cap = min(base_cap, 0.05)
    elif name == "stat_arb_paper" and cfg.enable_go_live_gate_scaling:
        sa_cap = cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight
        base_cap = min(base_cap, sa_cap)
    elif name == "xsec_alpha_paper":
        base_cap = min(base_cap, cfg.max_xsec_alpha_weight)
    elif name == "xs_funding_shock_paper":
        base_cap = min(base_cap, cfg.max_xs_funding_shock_weight)
    elif name == "xs_session_vol_paper":
        base_cap = min(base_cap, cfg.max_xs_session_vol_weight)
    elif name == "xs_clv_pressure_paper":
        base_cap = min(base_cap, cfg.max_xs_clv_pressure_weight)
    elif name == "xs_funding_vr_paper":
        base_cap = min(base_cap, cfg.max_xs_funding_vr_weight)
    elif name == "promoted_alpha_pool_paper":
        pap_grad_cap = _evaluate_promoted_pool_for_autopilot(sleeves.get("promoted_alpha_pool_paper"), cfg)
        base_cap = min(base_cap, float(pap_grad_cap["cap_weight"]))
    elif name == "hip3_paper":
        base_cap = min(base_cap, cfg.max_hip3_weight)
    if name == "spot_perp_paper" and internal_hlp_share > 1e-6:
        # Reserve direct HLP room so spot_perp internal HLP never squeezes direct hlp_savings_reserve to 0%
        reserved_direct_hlp = min(cfg.target_hlp_reserve_weight, 0.80 * cfg.max_hlp_reserve_weight)
        sp_hlp_budget = max(0.0, cfg.max_hlp_reserve_weight - reserved_direct_hlp)
        base_cap = min(base_cap, sp_hlp_budget / max(internal_hlp_share, 1e-6))
    readiness_cap_applied: float | None = None
    s_info = sleeves.get(name) or {}
    rc, tier_lc, has_rd_meta = _extract_readiness_meta(s_info)
    if cfg.enforce_readiness_caps or has_rd_meta:
        if rc is None and tier_lc == "observation":
            rc = 0.0
        elif rc is None and tier_lc == "sandbox":
            rc = 0.10
        if rc is not None:
            eff_rc = max(0.0, float(rc))
            if (
                name == "stat_arb_paper"
                and cfg.enforce_readiness_caps
                and cfg.enable_go_live_gate_scaling
                and not _is_negative_itd_observation_sleeve(s_info)
                and (int(as_float(s_info.get("positions_count"))) > 0 or as_float(s_info.get("equity_usd")) > as_float(s_info.get("starting_capital_usd"), 1e18))
            ):
                if eff_rc <= 0.0:
                    # Do not zero out an active profitable Stat-Arb sleeve solely due to <7d age ("observation");
                    # cap it cleanly at max(min_stat_arb_weight, stat_arb_pre_gate_cap_weight) until readiness promotes.
                    eff_rc = (
                        max(cfg.min_stat_arb_weight, cfg.stat_arb_pre_gate_cap_weight)
                        if cfg.min_stat_arb_weight > 0.0
                        else (cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight)
                    )
                elif (
                    cfg.stat_arb_pre_gate_cap_weight > eff_rc
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                ):
                    # When production explicitly configures stat_arb_pre_gate_cap_weight above the generic 10%
                    # Sandbox cap (e.g. 20%), do not downgrade a profitable active Stat-Arb sleeve upon promotion
                    # from Observation -> Sandbox.
                    eff_rc = min(
                        cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight,
                        cfg.max_single_sleeve_weight,
                    )
            elif name == "boros_paper" and eff_rc <= 0.0 and _is_boros_sandbox_eligible(s_info, cfg):
                eff_rc = min(cfg.boros_sandbox_weight_cap, base_cap)
            elif name == "promoted_alpha_pool_paper":
                pap_grad_rd = _evaluate_promoted_pool_for_autopilot(s_info, cfg)
                pap_cap_rd = float(pap_grad_rd["cap_weight"])
                if pap_cap_rd <= 0.0:
                    eff_rc = 0.0
                elif eff_rc <= 0.0 or pap_grad_rd.get("stage") == "core":
                    # Graduated 48h+ Sandbox or 168h+ Core pool is governed by its strict graduation cap,
                    # not zeroed out by generic <7d analytics age ("observation").
                    eff_rc = min(pap_cap_rd, base_cap)
                else:
                    eff_rc = min(eff_rc, pap_cap_rd, base_cap)
            elif eff_rc > 0.0 and tier_lc != "observation":
                if (
                    name == "micro_alpha_paper"
                    and cfg.min_micro_alpha_weight > 0.0
                    and cfg.enable_go_live_gate_scaling
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_ma_cap = cfg.micro_alpha_post_gate_cap_weight if ma_confirmed else max(
                        cfg.min_micro_alpha_weight, cfg.micro_alpha_pre_gate_cap_weight
                    )
                    if eff_rc < target_ma_cap:
                        eff_rc = min(target_ma_cap, cfg.max_single_sleeve_weight)
                elif (
                    name == "cex_dex_paper"
                    and cfg.min_healthy_cex_dex_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.99
                ):
                    target_cx_cap = min(cfg.min_healthy_cex_dex_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_cx_cap:
                        eff_rc = target_cx_cap
                elif (
                    name == "cross_dex_paper"
                    and cfg.min_healthy_cross_dex_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.99
                ):
                    target_cd_cap = min(cfg.min_healthy_cross_dex_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_cd_cap:
                        eff_rc = target_cd_cap
                elif (
                    name == "xsec_alpha_paper"
                    and cfg.min_xsec_alpha_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_xs_cap = min(cfg.min_xsec_alpha_weight, cfg.max_xsec_alpha_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_xs_cap:
                        eff_rc = target_xs_cap
                elif (
                    name == "xs_funding_shock_paper"
                    and cfg.min_xs_funding_shock_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_fs_cap = min(
                        cfg.min_xs_funding_shock_weight, cfg.max_xs_funding_shock_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_fs_cap:
                        eff_rc = target_fs_cap
                elif (
                    name == "xs_session_vol_paper"
                    and cfg.min_xs_session_vol_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_sv_cap = min(
                        cfg.min_xs_session_vol_weight, cfg.max_xs_session_vol_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_sv_cap:
                        eff_rc = target_sv_cap
                elif (
                    name == "xs_clv_pressure_paper"
                    and cfg.min_xs_clv_pressure_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_clv_cap = min(
                        cfg.min_xs_clv_pressure_weight, cfg.max_xs_clv_pressure_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_clv_cap:
                        eff_rc = target_clv_cap
                elif (
                    name == "xs_funding_vr_paper"
                    and cfg.min_xs_funding_vr_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_fvr_cap = min(
                        cfg.min_xs_funding_vr_weight, cfg.max_xs_funding_vr_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_fvr_cap:
                        eff_rc = target_fvr_cap
            readiness_cap_applied = eff_rc
            base_cap = min(base_cap, eff_rc)
    if name == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0:
        eff_sa_floor = (
            max(cfg.min_stat_arb_weight, cfg.stat_arb_post_gate_target_weight)
            if sa_confirmed
            else cfg.min_stat_arb_weight
        )
        floor_ceiling = cfg.max_single_sleeve_weight
        if cfg.enable_go_live_gate_scaling:
            floor_ceiling = min(
                floor_ceiling,
                cfg.stat_arb_post_gate_cap_weight
                if sa_confirmed
                else max(cfg.min_stat_arb_weight, cfg.stat_arb_pre_gate_cap_weight),
            )
        if readiness_cap_applied is not None:
            floor_ceiling = min(floor_ceiling, readiness_cap_applied)
        base_cap = max(base_cap, min(eff_sa_floor, floor_ceiling))
    elif name == "micro_alpha_paper" and cfg.min_micro_alpha_weight > 0.0:
        eff_ma_floor = (
            max(cfg.min_micro_alpha_weight, cfg.micro_alpha_post_gate_target_weight)
            if ma_confirmed
            else cfg.min_micro_alpha_weight
        )
        ma_floor_ceiling = cfg.max_single_sleeve_weight
        if cfg.enable_go_live_gate_scaling:
            ma_floor_ceiling = min(
                ma_floor_ceiling,
                cfg.micro_alpha_post_gate_cap_weight
                if ma_confirmed
                else max(cfg.min_micro_alpha_weight, cfg.micro_alpha_pre_gate_cap_weight),
            )
        if readiness_cap_applied is not None:
            ma_floor_ceiling = min(ma_floor_ceiling, readiness_cap_applied)
        base_cap = max(base_cap, min(eff_ma_floor, ma_floor_ceiling))
    if cfg.enable_sleeve_dd_brake:
        dd = as_float((sleeves.get(name) or {}).get("trailing_dd_pct"))
        if dd >= cfg.sleeve_dd_stop_pct:
            base_cap = 0.0
        elif dd >= cfg.sleeve_dd_warn_pct:
            base_cap = base_cap * 0.5
    if name == "micro_alpha_paper":
        ma_info = sleeves.get("micro_alpha_paper") or {}
        has_trade_telemetry = any(
            k in ma_info
            for k in (
                "closed_trades",
                "closed_trades_count",
                "closed_pairs_count",
                "sharpe_ex_outliers",
                "ex_outlier_sharpe",
            )
        )
        if has_trade_telemetry or cfg.min_micro_alpha_weight <= cfg.micro_alpha_unproven_cap_weight:
            if not _is_micro_alpha_statistically_proven(ma_info, cfg=cfg):
                base_cap = min(base_cap, cfg.micro_alpha_unproven_cap_weight)
    return max(0.0, base_cap)


def _yield_stack_qualifying_protocols(cfg: AutopilotConfig, t0_info: dict[str, Any]) -> list[tuple[str, float]]:
    """Return distinct Yield Stack protocols beating ``max(yield_stack_min_apr_pct, tier0_apr)``."""
    proto_aprs = t0_info.get("yield_stack_protocol_aprs")
    if not isinstance(proto_aprs, dict) or not proto_aprs:
        return []
    t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    min_apr = max(float(cfg.yield_stack_min_apr_pct), t0_apr)
    qual = [
        (str(proto), as_float(apr_v, 0.0))
        for proto, apr_v in proto_aprs.items()
        if str(proto).strip() and as_float(apr_v, 0.0) > min_apr
    ]
    qual.sort(key=lambda kv: (-kv[1], kv[0]))
    return qual


def _effective_yield_stack_cap(cfg: AutopilotConfig, t0_info: dict[str, Any]) -> float:
    """Resolve effective Yield Stack weight cap honoring single-protocol issuer limits.

    Retains the single-protocol cap unless distinct qualifying protocols (each beating Tier-0
    and ``yield_stack_min_apr_pct``) have explicit per-protocol APRs so issuer-capped blended
    allocations and returns can be modeled accurately.
    """
    base_cap = max(0.0, float(cfg.max_yield_stack_weight))
    single_cap = max(0.0, float(cfg.max_single_protocol_yield_stack_weight))
    if single_cap >= base_cap:
        return base_cap
    qual_protos = _yield_stack_qualifying_protocols(cfg, t0_info)
    if not qual_protos:
        return min(base_cap, single_cap)
    return min(base_cap, len(qual_protos) * single_cap)


def _compute_yield_stack_blended_apr(
    cfg: AutopilotConfig,
    t0_info: dict[str, Any],
    alloc_weight: float,
) -> tuple[float, dict[str, float]]:
    """Compute issuer-capped excess-APR-weighted Yield Stack weights and blended APR (%).

    Allocates strictly to protocols beating ``max(yield_stack_min_apr_pct, tier0_apr)`` using
    iterative excess-APR weighting capped at ``max_single_protocol_yield_stack_weight`` (and
    ``<= 0.05`` for credit-backed buckets like ``usdai``), preventing 100% single-protocol
    concentration even when total Yield Stack weight is partially ramped.
    """
    fallback_apr = as_float(t0_info.get("yield_stack_apr_pct"), 0.0)
    proto_aprs = t0_info.get("yield_stack_protocol_aprs")
    w_tot = max(0.0, float(alloc_weight))
    if not isinstance(proto_aprs, dict) or not proto_aprs or w_tot <= 1e-9:
        return round(fallback_apr, 4), {}
    single_cap = max(0.0, min(float(cfg.max_yield_stack_weight), float(cfg.max_single_protocol_yield_stack_weight)))
    if single_cap <= 1e-9:
        return 0.0, {}
    t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    qual = _yield_stack_qualifying_protocols(cfg, t0_info)
    if not qual:
        return round(t0_apr, 4), {}
    caps: dict[str, float] = {
        proto: (min(single_cap, 0.05) if proto == "usdai" else single_cap)
        for proto, _ in qual
    }
    scores: dict[str, float] = {proto: max(0.25, apr_v - t0_apr) for proto, apr_v in qual}
    apr_map: dict[str, float] = dict(qual)
    allocs: dict[str, float] = {proto: 0.0 for proto, _ in qual}
    rem = w_tot
    for _ in range(len(qual) + 1):
        if rem <= 1e-9:
            break
        open_protos = [p for p, _ in qual if caps[p] - allocs[p] > 1e-9]
        if not open_protos:
            break
        tot_score = sum(scores[p] for p in open_protos)
        if tot_score <= 1e-9:
            break
        distributed = 0.0
        for p in open_protos:
            room_p = caps[p] - allocs[p]
            add_p = min(room_p, rem * (scores[p] / tot_score))
            if add_p > 1e-12:
                allocs[p] += add_p
                distributed += add_p
        if distributed <= 1e-12:
            break
        rem = max(0.0, rem - distributed)
    proto_weights = {p: round(w_p, 6) for p, w_p in allocs.items() if w_p > 1e-9}
    weighted_sum = sum(allocs[p] * apr_map[p] for p in allocs)
    if rem > 1e-9:
        weighted_sum += rem * t0_apr
    return round(weighted_sum / w_tot, 4), proto_weights


def _enforce_post_ewma_hard_caps(
    weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    go_live_gate: dict[str, Any] | None = None,
    floors: dict[str, float] | None = None,
    cusum_budget_scales: dict[str, float] | None = None,
) -> dict[str, float]:
    """Re-enforce hard weight caps after EWMA blending, redirecting excess into ``tier0_lending_reserve``."""
    eff_gate = go_live_gate if isinstance(go_live_gate, dict) else (
        sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    )
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    out = {k: max(0.0, as_float(v, 0.0)) for k, v in weights.items()}
    reserve_excess = 0.0
    non_sleeve_keys = {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
        "crisis_cta",
    }

    eff_cusum: dict[str, float] = {}
    if cusum_budget_scales is not None:
        eff_cusum = {
            str(k): max(0.0, min(1.0, as_float(v, 1.0)))
            for k, v in cusum_budget_scales.items()
            if as_float(v, 1.0) < 1.0 - 1e-9
        }
    elif _resolve_cusum_alpha_brake(cfg, None):
        for k in out:
            if k in non_sleeve_keys:
                continue
            s_inf = sleeves.get(k) or {}
            cs = _evaluate_sleeve_cusum_for_autopilot(k, s_inf, cfg=cfg)
            if cs.status in {"warn", "quarantine"} and cs.budget_scale < 1.0 - 1e-9:
                eff_cusum[k] = max(0.0, min(1.0, float(cs.budget_scale)))

    def _eff_cap(k: str) -> float:
        base_cap = _compute_sleeve_hard_cap(
            k,
            sleeves,
            cfg=cfg,
            internal_hlp_share=internal_hlp_share,
            sa_confirmed=sa_confirmed,
            ma_confirmed=ma_confirmed,
        )
        if k in eff_cusum:
            base_cap *= eff_cusum[k]
        return max(0.0, base_cap)

    eff_floors: dict[str, float] = {}
    if floors:
        for fk, fv in floors.items():
            if fk in non_sleeve_keys:
                continue
            fl_val = min(max(0.0, as_float(fv, 0.0)), _eff_cap(fk))
            if fl_val > 1e-9:
                eff_floors[fk] = fl_val

    def _floor4(x: float) -> float:
        return math.floor(max(0.0, x) * 10_000.0 + 1e-12) / 10_000.0

    def _clamp_key(k: str, cap: float) -> None:
        nonlocal reserve_excess
        cap_val = max(0.0, cap)
        cur = out.get(k, 0.0)
        if cur > cap_val:
            reserve_excess += cur - cap_val
            out[k] = cap_val

    for k in list(out.keys()):
        if k in non_sleeve_keys:
            continue
        _clamp_key(k, _eff_cap(k))
    xs_q_post = _compute_shrunk_sleeve_quality_scores(sleeves)
    if cfg.max_xs_cluster_weight > 0.0:
        reserve_excess += _enforce_xs_cluster_cap_on_weights(
            out,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=xs_q_post,
        )
    if "crisis_cta" in out:
        _clamp_key("crisis_cta", cfg.max_directional_weight)
    if "hyperevm_yield_stack" in out:
        t0_info_ew = sleeves.get("tier0_lending_reserve") or {}
        ys_healthy_ew = bool(t0_info_ew.get("yield_stack_healthy", False))
        ys_apr_ew = as_float(t0_info_ew.get("yield_stack_apr_pct"), 0.0)
        t0_apr_ew = as_float(t0_info_ew.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        eff_ys_cap = (
            _effective_yield_stack_cap(cfg, t0_info_ew)
            if (not cfg.enable_dynamic_reserve_yield_floor or (ys_healthy_ew and ys_apr_ew > max(cfg.yield_stack_min_apr_pct, t0_apr_ew)))
            else 0.0
        )
        _clamp_key("hyperevm_yield_stack", eff_ys_cap)

    if internal_hlp_share > 1e-6 and "spot_perp_paper" in out:
        _clamp_key("spot_perp_paper", cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6))
    if "hlp_savings_reserve" in out:
        direct_hlp_cap = max(0.0, cfg.max_hlp_reserve_weight - out.get("spot_perp_paper", 0.0) * internal_hlp_share)
        _clamp_key("hlp_savings_reserve", direct_hlp_cap)

    if "tier0_lending_reserve" in out:
        out["tier0_lending_reserve"] = max(0.0, out["tier0_lending_reserve"] + reserve_excess)
    elif reserve_excess > 0.0:
        out["tier0_lending_reserve"] = reserve_excess

    # Preserve healthy minimum floors after EWMA/normalization without breaching caps or XS cluster limits
    if eff_floors:
        t0_min_ew = max(0.0, float(cfg.min_tier0_reserve_weight))
        if cfg.min_lookthrough_tier0_weight > 0.0:
            child_sw = sum(
                max(0.0, out.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
                for sk in out
                if sk not in non_sleeve_keys
            )
            t0_min_ew = max(0.0, min(t0_min_ew, cfg.min_lookthrough_tier0_weight - child_sw))
        for fk, fl_v in eff_floors.items():
            cur_f = out.get(fk, 0.0)
            if cur_f >= fl_v - 1e-9:
                continue
            need_f = fl_v - cur_f
            if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(fk) == "xs_momentum_cluster":
                xs_sum_now = sum(out.get(xk, 0.0) for xk in out if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster")
                need_f = min(need_f, max(0.0, cfg.max_xs_cluster_weight - xs_sum_now))
            if need_f <= 1e-9:
                continue
            t0_avail = max(0.0, out.get("tier0_lending_reserve", 0.0) - t0_min_ew)
            take_t0 = min(need_f, t0_avail)
            if take_t0 > 1e-9:
                out["tier0_lending_reserve"] -= take_t0
                out[fk] = out.get(fk, 0.0) + take_t0
                need_f -= take_t0
            if need_f > 1e-9:
                donor_keys = [
                    dk
                    for dk in out
                    if dk not in ("tier0_lending_reserve",)
                    and dk != fk
                    and out.get(dk, 0.0) > eff_floors.get(dk, 0.0) + 1e-9
                ]
                donor_tot = sum(out[dk] - eff_floors.get(dk, 0.0) for dk in donor_keys)
                if donor_tot > 1e-9:
                    take_d = min(need_f, donor_tot)
                    for dk in donor_keys:
                        hr = out[dk] - eff_floors.get(dk, 0.0)
                        out[dk] -= take_d * (hr / donor_tot)
                    out[fk] = out.get(fk, 0.0) + take_d

    rounded: dict[str, float] = {}
    for k, v in out.items():
        if k in ("tier0_lending_reserve", "hlp_savings_reserve"):
            continue
        rv = round(v, 4)
        if k not in non_sleeve_keys:
            cap_k = _eff_cap(k)
            if rv > cap_k + 1e-12:
                rv = _floor4(cap_k)
            fl_k = eff_floors.get(k, 0.0)
            if fl_k > 0.0 and rv < round(fl_k, 4) - 1e-12:
                rv = min(round(fl_k, 4), _floor4(cap_k))
        elif k == "crisis_cta" and rv > cfg.max_directional_weight + 1e-12:
            rv = _floor4(cfg.max_directional_weight)
        elif k == "hyperevm_yield_stack":
            eff_ys_hard = _effective_yield_stack_cap(cfg, sleeves.get("tier0_lending_reserve") or {})
            if rv > eff_ys_hard + 1e-12:
                rv = _floor4(eff_ys_hard)
        rounded[k] = rv

    if cfg.max_xs_cluster_weight > 0.0:
        _trim_rounded_xs_cluster_overflow(
            rounded,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=xs_q_post,
        )

    if "hlp_savings_reserve" in out:
        sp_rounded = rounded.get("spot_perp_paper", 0.0)
        direct_cap_r = max(0.0, cfg.max_hlp_reserve_weight - sp_rounded * internal_hlp_share)
        rv_hlp = round(out["hlp_savings_reserve"], 4)
        if rv_hlp > direct_cap_r + 1e-12:
            rv_hlp = _floor4(direct_cap_r)
        rounded["hlp_savings_reserve"] = rv_hlp

    other_sum = sum(rounded.values())
    tier0_val = round(1.0 - other_sum, 4)
    if tier0_val < 0.0:
        rounded["tier0_lending_reserve"] = 0.0
        excess_tot = round(sum(rounded.values()) - 1.0, 4)
        if excess_tot > 0.0:
            rem_ex = excess_tot
            # Deduct excess strictly from headroom above healthy floors before ever cutting below a floor
            inferred_floors = dict(eff_floors)
            if not inferred_floors:
                cfg_fl_map = {
                    "cex_dex_paper": cfg.min_healthy_cex_dex_weight,
                    "cross_dex_paper": cfg.min_healthy_cross_dex_weight,
                    "stat_arb_paper": cfg.min_stat_arb_weight,
                    "micro_alpha_paper": cfg.min_micro_alpha_weight,
                    "xsec_alpha_paper": cfg.min_xsec_alpha_weight,
                    "xs_funding_shock_paper": cfg.min_xs_funding_shock_weight,
                    "xs_session_vol_paper": cfg.min_xs_session_vol_weight,
                    "xs_clv_pressure_paper": cfg.min_xs_clv_pressure_weight,
                    "xs_funding_vr_paper": cfg.min_xs_funding_vr_weight,
                }
                for fk_i, fv_i in cfg_fl_map.items():
                    if fv_i > 0.0 and fk_i in rounded:
                        inferred_floors[fk_i] = min(rounded[fk_i], fv_i, _eff_cap(fk_i))
            for dk in sorted(
                (k for k in rounded if k != "tier0_lending_reserve"),
                key=lambda x: rounded[x] - inferred_floors.get(x, 0.0),
                reverse=True,
            ):
                if rem_ex <= 1e-9:
                    break
                hr = max(0.0, round(rounded[dk] - inferred_floors.get(dk, 0.0), 4))
                if hr > 0.0:
                    cut = min(rem_ex, hr)
                    rounded[dk] = round(rounded[dk] - cut, 4)
                    rem_ex = round(rem_ex - cut, 4)
            if rem_ex > 1e-9:
                largest_k = max(rounded, key=lambda x: rounded[x])
                rounded[largest_k] = round(max(0.0, rounded[largest_k] - rem_ex), 4)
    else:
        rounded["tier0_lending_reserve"] = tier0_val

    ordered = {k: rounded[k] for k in out if k in rounded}
    for k, v in rounded.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


_EVENT_ALPHA_SLEEVES: frozenset[str] = frozenset(
    {
        "stat_arb_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
    }
)

_XSEC_ALPHA_SLEEVES: frozenset[str] = frozenset(
    {
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
    }
)

PORTABLE_ALPHA_ELIGIBLE_SLEEVES: tuple[str, ...] = (
    "stat_arb_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xsec_alpha_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
)

_PORTABLE_ALPHA_VOL_FLOOR_PCT: dict[str, float] = {
    "stat_arb_paper": 8.5,
    "xs_funding_shock_paper": 12.0,
    "xs_session_vol_paper": 11.0,
    "xsec_alpha_paper": 12.5,
    "xs_clv_pressure_paper": 11.5,
    "xs_funding_vr_paper": 10.5,
    "promoted_alpha_pool_paper": 11.0,
    "crisis_cta": 12.0,
    "cex_dex_paper": 1.8,
    "hyperevm_yield_stack": 1.2,
    "hlp_savings_reserve": 2.5,
}


def _compute_realized_portfolio_ann_vol_pct(
    ticks_path: Path,
    cur_equity_usd: float,
    now_ms: int,
    *,
    lookback_days: int = 30,
) -> float | None:
    """Compute causal annualized realized portfolio volatility (%) from ``ticks.parquet`` + current tick.

    Prefers daily close-to-close returns once >= 5 UTC calendar days are present (preventing
    intraday noise bias), and falls back to cadence-normalized tick returns once >= 12 ticks span
    at least 12 hours. Returns ``None`` during cold start so callers rely on ex-ante estimates.
    """
    if not ticks_path.is_file() or not math.isfinite(cur_equity_usd) or cur_equity_usd <= 0.0:
        return None
    try:
        df = pd.read_parquet(ticks_path)
    except Exception:
        return None
    if df.empty or "tick_ms" not in df.columns or "equity_usd" not in df.columns:
        return None
    cutoff_ms = int(now_ms) - max(7, int(lookback_days)) * 86_400_000
    rows: list[tuple[int, float]] = []
    has_ng = "nav_guard_triggered" in df.columns
    for rec in df.to_dict(orient="records"):
        if has_ng:
            ng_v = rec.get("nav_guard_triggered")
            if pd.notna(ng_v) and bool(ng_v):
                continue
        t_ms = as_int(rec.get("tick_ms"), 0)
        eq_v = as_float(rec.get("equity_usd"), 0.0)
        if cutoff_ms <= t_ms < int(now_ms) and eq_v > 0.0 and math.isfinite(eq_v):
            rows.append((t_ms, eq_v))
    rows.append((int(now_ms), float(cur_equity_usd)))
    rows.sort(key=lambda kv: kv[0])
    if len(rows) < 5:
        return None

    # Deduplicate identical timestamps keeping latest equity
    dedup: list[tuple[int, float]] = []
    for t_ms, eq_v in rows:
        if dedup and dedup[-1][0] == t_ms:
            dedup[-1] = (t_ms, eq_v)
        else:
            dedup.append((t_ms, eq_v))

    # 1. Daily UTC close-to-close volatility once >= 5 distinct calendar days exist
    daily_closes: dict[int, float] = {}
    for t_ms, eq_v in dedup:
        daily_closes[int(t_ms // 86_400_000)] = eq_v
    if len(daily_closes) >= 5:
        day_keys = sorted(daily_closes.keys())
        day_rets: list[float] = []
        for idx in range(1, len(day_keys)):
            prev_eq = daily_closes[day_keys[idx - 1]]
            cur_eq = daily_closes[day_keys[idx]]
            gap_d = max(1, day_keys[idx] - day_keys[idx - 1])
            if prev_eq > 0.0:
                r = (cur_eq / prev_eq) - 1.0
                if math.isfinite(r):
                    day_rets.append(r / math.sqrt(float(gap_d)))
        if len(day_rets) >= 4:
            mean_r = sum(day_rets) / len(day_rets)
            var_r = sum((r - mean_r) ** 2 for r in day_rets) / (len(day_rets) - 1)
            vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(365.0) * 100.0
            if math.isfinite(vol_pct):
                return round(min(200.0, max(0.0, vol_pct)), 3)

    # 2. Sub-daily fallback once >= 12 ticks span >= 12 hours
    span_h = (dedup[-1][0] - dedup[0][0]) / 3_600_000.0
    if len(dedup) >= 12 and span_h >= 12.0:
        norm_rets: list[float] = []
        for idx in range(1, len(dedup)):
            dt_h = (dedup[idx][0] - dedup[idx - 1][0]) / 3_600_000.0
            prev_eq = dedup[idx - 1][1]
            cur_eq = dedup[idx][1]
            if dt_h >= 0.25 and prev_eq > 0.0:
                r = (cur_eq / prev_eq) - 1.0
                if math.isfinite(r):
                    norm_rets.append(r / math.sqrt(dt_h))
        if len(norm_rets) >= 8:
            mean_r = sum(norm_rets) / len(norm_rets)
            var_r = sum((r - mean_r) ** 2 for r in norm_rets) / (len(norm_rets) - 1)
            vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(HOURS_PER_YEAR) * 100.0
            if math.isfinite(vol_pct):
                return round(min(200.0, max(0.0, vol_pct)), 3)
    return None


def _evaluate_portable_alpha_overlay_metrics(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    overlay_usd: dict[str, float],
    portfolio_nav_usd: float,
    cfg: AutopilotConfig = AutopilotConfig(),
    yield_collat_cfg: Any | None = None,
    cta_idle_collateral_share: float = 0.0,
    cta_gross_leverage: float = 0.0,
    freed_hc_margin_usd: float = 0.0,
) -> dict[str, Any]:
    """Evaluate Portable Alpha telemetry metrics for an exact realized ``overlay_usd`` map.

    Shared by ``compute_portable_alpha_overlay`` and the ``deadband_held=True`` branch so
    ``per_sleeve_overlay_margin_usd``, ``ex_ante_port_vol_pct``, ``zero_netting_margin_util_pct``,
    ``zero_netting_stressed_mmr_x``, and ``liquid_tier0_share_pct`` always stay consistent with
    the persisted ``overlay_usd`` (guaranteeing ``set(per_sleeve_overlay_margin_usd) == set(overlay_usd)``).
    """
    from hl_quant.hl_capital_efficiency import (
        CEX_MARGIN_SLEEVES,
        HARD_MAX_SUSDE_NAV_SHARE,
        HYPERCORE_MARGIN_SLEEVES,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    nav = max(as_float(portfolio_nav_usd, 0.0), 1.0)
    yc_cfg = (
        yield_collat_cfg
        if isinstance(yield_collat_cfg, YieldCollateralConfig)
        else YieldCollateralConfig(
            usdh_tbill_apr_pct=cfg.yield_collateral_usdh_apr_pct,
            susde_apr_pct=cfg.yield_collateral_susde_apr_pct,
            cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
            max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
        )
    )
    phys_w: dict[str, float] = {
        str(k): max(0.0, as_float(v)) / nav for k, v in alloc_usd.items() if as_float(v) > 0.0
    }
    ov_u: dict[str, float] = {
        str(k): round(max(0.0, as_float(v)), 2)
        for k, v in (overlay_usd or {}).items()
        if round(max(0.0, as_float(v)), 2) > 0.0
    }
    ov_w: dict[str, float] = {k: u / nav for k, u in ov_u.items()}

    def _sleeve_margin_frac(s_name: str, *, conservative_for_overlay: bool = False) -> float:
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            return max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))))
        dep_live = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
        if conservative_for_overlay and s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
            floor_m = 0.45 if s_name == "stat_arb_paper" else 0.50
            return max(dep_live, floor_m)
        return dep_live

    def _sleeve_ann_vol_pct(s_name: str) -> float:
        floor_v = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(s_name, 0.0)
        info = sleeves.get(s_name) or {}
        rets = [float(r) for r in (info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
        dts = info.get("returns_dt_hours")
        if len(rets) >= 6:
            _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts if isinstance(dts, list) and len(dts) == len(rets) else None)
            return max(floor_v, min(40.0, vol_dec * 100.0))
        return floor_v

    def _port_ex_ante_vol_pct(eff_w: dict[str, float]) -> float:
        risk_keys = [k for k, w in eff_w.items() if w > 1e-6 and k != "tier0_lending_reserve"]
        if not risk_keys:
            return 0.0
        var_sum = 0.0
        vols = {k: _sleeve_ann_vol_pct(k) / 100.0 for k in risk_keys}
        for i, ki in enumerate(risk_keys):
            wi = eff_w[ki] * vols[ki]
            var_sum += wi * wi
            for kj in risk_keys[i + 1 :]:
                wj = eff_w[kj] * vols[kj]
                if ki in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and kj in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
                    corr = 0.15
                elif "crisis_cta" in (ki, kj):
                    corr = -0.10
                else:
                    corr = 0.05
                var_sum += 2.0 * corr * wi * wj
        return math.sqrt(max(0.0, var_sum)) * 100.0

    ov_tot_w = sum(ov_w.values())
    ov_tot_u = round(sum(ov_u.values()), 2)
    eff_w = dict(phys_w)
    for k, w in ov_w.items():
        eff_w[k] = eff_w.get(k, 0.0) + w
    ex_ante_vol = round(_port_ex_ante_vol_pct(eff_w), 3)
    per_sl_ov_margin_u = {
        k: round(ov_u[k] * _sleeve_margin_frac(k, conservative_for_overlay=False), 2)
        for k in ov_u
    }
    w_hlp = phys_w.get("hlp_savings_reserve", 0.0)
    w_ys = phys_w.get("hyperevm_yield_stack", 0.0)
    w_t0_master = phys_w.get("tier0_lending_reserve", 0.0)
    m_hc_phys = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in HYPERCORE_MARGIN_SLEEVES
    )
    m_hc_ov = sum(
        ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in ov_w
    )
    m_cex = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in CEX_MARGIN_SLEEVES
    )
    m_other_locked = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in HYPERCORE_MARGIN_SLEEVES
        and k not in CEX_MARGIN_SLEEVES
        and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    child_swept_t0 = 0.0
    c_dead = 0.0
    for k, wk in phys_w.items():
        if k in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            continue
        dep_k = _sleeve_margin_frac(k, conservative_for_overlay=False)
        if k == "crisis_cta":
            sw_k = max(0.0, min(1.0 - dep_k, as_float(cta_idle_collateral_share, 0.0)))
        else:
            sw_k = max(0.0, min(1.0 - dep_k, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
        child_swept_t0 += wk * sw_k
        c_dead += wk * max(0.0, 1.0 - dep_k - sw_k)
    m_hc_raw = m_hc_phys + m_hc_ov
    m_hc_freed = min(0.50 * m_hc_raw, max(0.0, as_float(freed_hc_margin_usd, 0.0)) / nav)
    m_hc_net = max(0.0, m_hc_raw - m_hc_freed)
    t0_liq = w_t0_master + child_swept_t0 + m_hc_freed - m_hc_ov
    part_sum_pct = round((w_hlp + w_ys + m_hc_net + m_cex + m_other_locked + c_dead + t0_liq) * 100.0, 4)

    zero_net_m_phys = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    zero_net_m_ov = sum(
        ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=True)
        for k in ov_w
    )
    eff_alloc_check = {k: max(0.0, as_float(alloc_usd.get(k))) + ov_u.get(k, 0.0) for k in set(alloc_usd) | set(ov_u)}
    ce_zero_net = compute_yield_collateral_layer(
        eff_alloc_check,
        sleeves,
        portfolio_nav_usd=nav,
        cta_idle_collateral_share=cta_idle_collateral_share,
        cta_gross_leverage=cta_gross_leverage,
        freed_hc_margin_usd=0.0,
        cfg=yc_cfg,
    )
    return {
        "active": ov_tot_w > 1e-4,
        "overlay_total_weight_pct": round(ov_tot_w * 100.0, 2),
        "overlay_total_usd": ov_tot_u,
        "overlay_weights": {k: round(ov_w[k], 6) for k in ov_u},
        "overlay_usd": ov_u,
        "per_sleeve_overlay_margin_usd": per_sl_ov_margin_u,
        "ex_ante_port_vol_pct": ex_ante_vol,
        "zero_netting_margin_util_pct": round((zero_net_m_phys + zero_net_m_ov) * 100.0, 2),
        "zero_netting_stressed_mmr_x": round(ce_zero_net.stressed_mmr_coverage_x, 2),
        "partition_check_sum_pct": part_sum_pct,
        "liquid_tier0_share_pct": round(t0_liq * 100.0, 2),
    }


def compute_portable_alpha_overlay(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    portfolio_nav_usd: float,
    portfolio_dd_pct: float = 0.0,
    cfg: AutopilotConfig = AutopilotConfig(),
    yield_collat_cfg: Any | None = None,
    cta_idle_collateral_share: float = 0.0,
    cta_gross_leverage: float = 0.0,
    freed_hc_margin_usd: float = 0.0,
    cb_halted: bool = False,
    portfolio_ann_vol_pct: float | None = None,
    cusum_budget_scales: dict[str, float] | None = None,
    tier0_apr_pct: float | None = None,
) -> dict[str, Any]:
    """Compute gated vol-targeted Portable Alpha Overlay on unified HyperCore cross-margin sleeves.

    Enforces four hard invariants:
      1. Physical Collateral Partition conservation (``sum == 100.00%`` NAV), keeping ``>= 5%``
         liquid T+0 cash buffer even at ``0%`` cross-sleeve netting.
      2. Unfunded overlay increments accrue ONLY excess trading alpha minus Tier-0 opportunity
         cost of incremental margin (zero double-counting of Tier-0 / collateral yields).
      3. Multi-governor auto-throttle: Vol Cap (``<= portable_alpha_target_port_vol_pct``),
         DD Brake (ramps ``1 -> 0`` across ``dd_brake_start..dd_brake_zero``), 0%-Netting Margin
         Cap (``<= portable_alpha_zero_netting_margin_cap``), and Stressed MMR Floor
         (``>= portable_alpha_min_stressed_mmr_x`` at ``0%`` netting).
      4. Management fee remains strictly bounded on physical NAV (never inflated by overlay).
    """
    from hl_quant.hl_capital_efficiency import (
        CEX_MARGIN_SLEEVES,
        HARD_MAX_SUSDE_NAV_SHARE,
        HYPERCORE_MARGIN_SLEEVES,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    nav = max(as_float(portfolio_nav_usd, 0.0), 1.0)
    yc_cfg = (
        yield_collat_cfg
        if isinstance(yield_collat_cfg, YieldCollateralConfig)
        else YieldCollateralConfig(
            usdh_tbill_apr_pct=cfg.yield_collateral_usdh_apr_pct,
            susde_apr_pct=cfg.yield_collateral_susde_apr_pct,
            cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
            max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
        )
    )
    phys_w: dict[str, float] = {
        str(k): max(0.0, as_float(v)) / nav for k, v in alloc_usd.items() if as_float(v) > 0.0
    }

    def _sleeve_margin_frac(s_name: str, *, conservative_for_overlay: bool = False) -> float:
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            return max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))))
        dep_live = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
        if conservative_for_overlay and s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
            floor_m = 0.45 if s_name == "stat_arb_paper" else 0.50
            return max(dep_live, floor_m)
        return dep_live

    def _sleeve_ann_vol_pct(s_name: str) -> float:
        floor_v = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(s_name, 0.0)
        info = sleeves.get(s_name) or {}
        rets = [float(r) for r in (info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
        dts = info.get("returns_dt_hours")
        if len(rets) >= 6:
            _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts if isinstance(dts, list) and len(dts) == len(rets) else None)
            return max(floor_v, min(40.0, vol_dec * 100.0))
        return floor_v

    def _port_ex_ante_vol_pct(eff_w: dict[str, float]) -> float:
        risk_keys = [k for k, w in eff_w.items() if w > 1e-6 and k != "tier0_lending_reserve"]
        if not risk_keys:
            return 0.0
        var_sum = 0.0
        vols = {k: _sleeve_ann_vol_pct(k) / 100.0 for k in risk_keys}
        for i, ki in enumerate(risk_keys):
            wi = eff_w[ki] * vols[ki]
            var_sum += wi * wi
            for kj in risk_keys[i + 1 :]:
                wj = eff_w[kj] * vols[kj]
                if ki in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and kj in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
                    corr = 0.15
                elif "crisis_cta" in (ki, kj):
                    corr = -0.10
                else:
                    corr = 0.05
                var_sum += 2.0 * corr * wi * wj
        return math.sqrt(max(0.0, var_sum)) * 100.0

    def _build_result(
        ov_w: dict[str, float],
        *,
        dd_mult: float,
        vol_mult: float,
        margin_mult: float,
        mmr_mult: float,
        gov_mult: float,
        reason: str,
    ) -> dict[str, Any]:
        ov_u = {k: round(w * nav, 2) for k, w in ov_w.items() if w > 1e-5}
        ov_tot_w = sum(ov_w.values())
        ov_tot_u = round(sum(ov_u.values()), 2)
        eff_w = dict(phys_w)
        for k, w in ov_w.items():
            eff_w[k] = eff_w.get(k, 0.0) + w
        ex_ante_vol = round(_port_ex_ante_vol_pct(eff_w), 3)
        per_sl_ov_margin_u = {
            k: round(ov_u[k] * _sleeve_margin_frac(k, conservative_for_overlay=False), 2)
            for k in ov_u
        }
        # Exact Invariant 1 physical collateral partition (at live deployed_frac)
        w_hlp = phys_w.get("hlp_savings_reserve", 0.0)
        w_ys = phys_w.get("hyperevm_yield_stack", 0.0)
        w_t0_master = phys_w.get("tier0_lending_reserve", 0.0)
        m_hc_phys = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in HYPERCORE_MARGIN_SLEEVES
        )
        m_hc_ov = sum(
            ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in ov_w
        )
        m_cex = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in CEX_MARGIN_SLEEVES
        )
        m_other_locked = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in phys_w
            if k not in HYPERCORE_MARGIN_SLEEVES
            and k not in CEX_MARGIN_SLEEVES
            and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
        child_swept_t0 = 0.0
        c_dead = 0.0
        for k, wk in phys_w.items():
            if k in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                continue
            dep_k = _sleeve_margin_frac(k, conservative_for_overlay=False)
            if k == "crisis_cta":
                sw_k = max(0.0, min(1.0 - dep_k, as_float(cta_idle_collateral_share, 0.0)))
            else:
                sw_k = max(0.0, min(1.0 - dep_k, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
            child_swept_t0 += wk * sw_k
            c_dead += wk * max(0.0, 1.0 - dep_k - sw_k)
        m_hc_raw = m_hc_phys + m_hc_ov
        m_hc_freed = min(0.50 * m_hc_raw, max(0.0, as_float(freed_hc_margin_usd, 0.0)) / nav)
        m_hc_net = max(0.0, m_hc_raw - m_hc_freed)
        t0_liq = w_t0_master + child_swept_t0 + m_hc_freed - m_hc_ov
        part_sum_pct = round((w_hlp + w_ys + m_hc_net + m_cex + m_other_locked + c_dead + t0_liq) * 100.0, 4)

        # Conservative 0%-netting margin utilization (live physical deployed_frac + conservative margin floors for overlay)
        zero_net_m_phys = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in phys_w
            if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
        zero_net_m_ov = sum(
            ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=True)
            for k in ov_w
        )
        eff_alloc_check = {k: max(0.0, as_float(alloc_usd.get(k))) + ov_u.get(k, 0.0) for k in set(alloc_usd) | set(ov_u)}
        ce_zero_net = compute_yield_collateral_layer(
            eff_alloc_check,
            sleeves,
            portfolio_nav_usd=nav,
            cta_idle_collateral_share=cta_idle_collateral_share,
            cta_gross_leverage=cta_gross_leverage,
            freed_hc_margin_usd=0.0,
            cfg=yc_cfg,
        )
        return {
            "enabled": bool(cfg.enable_portable_alpha_overlay),
            "active": ov_tot_w > 1e-4,
            "reason": reason,
            "overlay_total_weight_pct": round(ov_tot_w * 100.0, 2),
            "overlay_total_usd": ov_tot_u,
            "overlay_weights": {k: round(v, 6) for k, v in ov_w.items() if v > 1e-5},
            "overlay_usd": ov_u,
            "per_sleeve_overlay_margin_usd": per_sl_ov_margin_u,
            "governor_mult": round(gov_mult, 4),
            "vol_governor_mult": round(vol_mult, 4),
            "dd_brake_mult": round(dd_mult, 4),
            "zero_netting_margin_mult": round(margin_mult, 4),
            "mmr_guard_mult": round(mmr_mult, 4),
            "portfolio_dd_pct": round(max(0.0, as_float(portfolio_dd_pct, 0.0)), 3),
            "ex_ante_port_vol_pct": ex_ante_vol,
            "target_port_vol_pct": round(float(cfg.portable_alpha_target_port_vol_pct), 2),
            "zero_netting_margin_util_pct": round((zero_net_m_phys + zero_net_m_ov) * 100.0, 2),
            "zero_netting_stressed_mmr_x": round(ce_zero_net.stressed_mmr_coverage_x, 2),
            "partition_check_sum_pct": part_sum_pct,
            "liquid_tier0_share_pct": round(t0_liq * 100.0, 2),
        }

    if (
        not cfg.enable_portable_alpha_overlay
        or cb_halted
        or cfg.max_portable_alpha_overlay_weight <= 1e-6
        or portfolio_nav_usd <= 1.0
    ):
        r_off = "circuit_breaker_halted" if cb_halted else ("disabled" if not cfg.enable_portable_alpha_overlay else "zero_cap")
        return _build_result({}, dd_mult=0.0, vol_mult=0.0, margin_mult=0.0, mmr_mult=0.0, gov_mult=0.0, reason=r_off)

    # Identify healthy eligible HyperCore sleeves
    eligible_phys: dict[str, float] = {}
    for s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
        w_p = phys_w.get(s_name, 0.0)
        if w_p <= 0.005:
            continue
        s_info = sleeves.get(s_name) or {}
        if not s_info.get("active", True):
            continue
        dd_s = as_float(s_info.get("trailing_dd_pct"), 0.0)
        eq_s = as_float(s_info.get("equity_usd"), 1.0)
        st_s = as_float(s_info.get("starting_capital_usd"), 1.0)
        _rc_s, tier_lc_s, _has_rd_s = _extract_readiness_meta(s_info)
        if dd_s >= cfg.sleeve_dd_warn_pct or (st_s > 0.0 and eq_s < st_s) or tier_lc_s == "observation":
            continue
        if cusum_budget_scales is not None and as_float(cusum_budget_scales.get(s_name), 1.0) < 0.75:
            continue
        closed_cnt_s = max(
            as_int(s_info.get("closed_pairs_count"), 0),
            as_int(s_info.get("closed_trades_count"), 0),
        )
        est_obs_days_s = estimate_sleeve_obs_days_and_vol_pct(s_name, sleeves)[0]
        obs_days_s = est_obs_days_s if est_obs_days_s > 0.0 else as_float(s_info.get("obs_days"), 0.0)
        if (
            obs_days_s < 1.0
            and (closed_cnt_s < 5 or as_float(s_info.get("epoch_start_equity_usd"), 0.0) > 0.0)
            and st_s > 0.0
            and eq_s < st_s * 0.99
        ):
            continue
        if tier0_apr_pct is not None and (
            closed_cnt_s >= 5
            or obs_days_s >= 1.0
            or dd_s >= 0.5
        ):
            est_s_apr = estimate_sleeve_expected_apr_pct(
                s_name,
                sleeves,
                cfg=cfg,
                tier0_apr_pct=float(tier0_apr_pct),
            )
            if est_s_apr < float(tier0_apr_pct) - 1e-6:
                continue
        eligible_phys[s_name] = w_p

    if not eligible_phys:
        return _build_result({}, dd_mult=1.0, vol_mult=1.0, margin_mult=1.0, mmr_mult=1.0, gov_mult=0.0, reason="no_eligible_sleeves")

    tot_elig_w = sum(eligible_phys.values())
    max_ov_cap = max(0.0, min(0.35, float(cfg.max_portable_alpha_overlay_weight)))
    max_single_ov = max(0.01, min(0.20, float(cfg.portable_alpha_max_single_sleeve_weight)))
    max_phys_ratio = max(0.10, min(1.0, float(cfg.portable_alpha_max_phys_ratio)))
    raw_ov_w: dict[str, float] = {}
    for s_name, w_p in eligible_phys.items():
        # Per-sleeve overlay strictly bounded at <= max_phys_ratio * physical weight and <= max_single_ov NAV
        raw_ov_w[s_name] = min(max_ov_cap * (w_p / tot_elig_w), max_phys_ratio * w_p, max_single_ov)
    raw_sum = sum(raw_ov_w.values())
    if raw_sum <= 1e-6:
        return _build_result({}, dd_mult=1.0, vol_mult=1.0, margin_mult=1.0, mmr_mult=1.0, gov_mult=0.0, reason="zero_raw_overlay")
    # If per-sleeve caps left budget unused and other sleeves have room, water-fill once
    if raw_sum < max_ov_cap - 1e-6:
        room_map = {
            s_name: max(0.0, min(max_phys_ratio * eligible_phys[s_name], max_single_ov) - raw_ov_w[s_name])
            for s_name in raw_ov_w
        }
        tot_room = sum(room_map.values())
        if tot_room > 1e-6:
            add_tot = min(max_ov_cap - raw_sum, tot_room)
            for s_name, rm in room_map.items():
                raw_ov_w[s_name] += add_tot * (rm / tot_room)

    # Governor 1: Portfolio Drawdown Brake (linear 1 -> 0 over [dd_start, dd_zero])
    dd_cur = max(0.0, as_float(portfolio_dd_pct, 0.0))
    dd_start = max(0.0, float(cfg.portable_alpha_dd_brake_start_pct))
    dd_zero = max(dd_start + 0.05, float(cfg.portable_alpha_dd_brake_zero_pct))
    if dd_cur <= dd_start:
        dd_mult = 1.0
    elif dd_cur >= dd_zero:
        dd_mult = 0.0
    else:
        dd_mult = max(0.0, min(1.0, (dd_zero - dd_cur) / (dd_zero - dd_start)))

    # Governor 2: Ex-ante / Realized Portfolio Volatility Cap
    ex_base_vol = _port_ex_ante_vol_pct(phys_w)
    full_w_cand = dict(phys_w)
    for k, w in raw_ov_w.items():
        full_w_cand[k] = full_w_cand.get(k, 0.0) + w
    ex_full_vol = _port_ex_ante_vol_pct(full_w_cand)
    vol_scale_obs = (
        max(1.0, as_float(portfolio_ann_vol_pct, 0.0) / max(ex_base_vol, 1e-4))
        if (portfolio_ann_vol_pct is not None and as_float(portfolio_ann_vol_pct, 0.0) > ex_base_vol)
        else 1.0
    )
    eff_base_vol = ex_base_vol * vol_scale_obs
    eff_full_vol = ex_full_vol * vol_scale_obs
    vol_target = max(0.5, float(cfg.portable_alpha_target_port_vol_pct))
    if eff_full_vol <= vol_target:
        vol_mult = 1.0
    elif eff_base_vol >= vol_target:
        vol_mult = 0.0
    else:
        vol_mult = max(0.0, min(1.0, (vol_target - eff_base_vol) / max(eff_full_vol - eff_base_vol, 1e-4)))

    # Governor 3: Zero-Netting Hard Margin Cap (<= 45% NAV) + >= 5% Liquid T+0 Buffer
    m_phys_zero_net = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    m_ov_zero_net = sum(
        raw_ov_w[k] * _sleeve_margin_frac(k, conservative_for_overlay=True)
        for k in raw_ov_w
    )
    avail_t0_zero_net = phys_w.get("tier0_lending_reserve", 0.0) + sum(
        phys_w.get(k, 0.0)
        * (
            max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))
            if k == "crisis_cta"
            else max(0.0, min(1.0, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
        )
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    margin_cap = max(0.05, min(0.65, float(cfg.portable_alpha_zero_netting_margin_cap)))
    max_ov_margin_room = max(0.0, min(margin_cap - m_phys_zero_net, avail_t0_zero_net - 0.05))
    margin_mult = min(1.0, max_ov_margin_room / max(m_ov_zero_net, 1e-6)) if m_ov_zero_net > 1e-6 else 0.0

    # Governor 4: Stressed MMR Coverage Floor (>= 8.0x at 0% netting)
    pre_mmr_mult = max(0.0, min(1.0, dd_mult, vol_mult, margin_mult))
    min_mmr_x = max(4.0, float(cfg.portable_alpha_min_stressed_mmr_x))

    def _mmr_ok(scale: float) -> bool:
        test_alloc = dict(alloc_usd)
        for k, w in raw_ov_w.items():
            test_alloc[k] = max(0.0, as_float(test_alloc.get(k))) + w * scale * nav
        ce_t = compute_yield_collateral_layer(
            test_alloc,
            sleeves,
            portfolio_nav_usd=nav,
            cta_idle_collateral_share=cta_idle_collateral_share,
            cta_gross_leverage=cta_gross_leverage,
            freed_hc_margin_usd=0.0,
            cfg=yc_cfg,
        )
        return (
            not ce_t.liquidation_guard_active
            and not ce_t.hard_margin_cap_breached
            and ce_t.stressed_mmr_coverage_x >= min_mmr_x
        )

    if pre_mmr_mult <= 1e-6:
        mmr_mult = 1.0 if _mmr_ok(0.0) else 0.0
    elif _mmr_ok(pre_mmr_mult):
        mmr_mult = 1.0
    elif not _mmr_ok(0.0):
        mmr_mult = 0.0
    else:
        lo, hi = 0.0, pre_mmr_mult
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if _mmr_ok(mid):
                lo = mid
            else:
                hi = mid
        mmr_mult = max(0.0, min(1.0, lo / max(pre_mmr_mult, 1e-6)))

    gov_mult = max(0.0, min(1.0, dd_mult, vol_mult, margin_mult, pre_mmr_mult * mmr_mult))
    final_ov_w = {k: w * gov_mult for k, w in raw_ov_w.items() if w * gov_mult > 1e-5}
    if gov_mult >= 0.999:
        reason = "full_target"
    elif dd_mult <= gov_mult + 1e-6 and dd_mult < 1.0:
        reason = "dd_brake_throttled" if gov_mult > 0.0 else "dd_brake_halted"
    elif vol_mult <= gov_mult + 1e-6 and vol_mult < 1.0:
        reason = "vol_cap_throttled" if gov_mult > 0.0 else "vol_cap_halted"
    elif margin_mult <= gov_mult + 1e-6 and margin_mult < 1.0:
        reason = "zero_netting_margin_cap"
    else:
        reason = "mmr_guard_throttled" if gov_mult > 0.0 else "mmr_guard_halted"
    return _build_result(
        final_ov_w,
        dd_mult=dd_mult,
        vol_mult=vol_mult,
        margin_mult=margin_mult,
        mmr_mult=mmr_mult,
        gov_mult=gov_mult,
        reason=reason,
    )


def estimate_sleeve_expected_apr_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> float:
    """Estimate expected net APR (%) for rebalance payback & carry-tilted optimization.

    For reserve sleeves and sleeves publishing an explicit ``apr_pct``, preserves the exact
    reported yield. For event/mean-reversion sleeves (``stat_arb_paper``, ``micro_alpha_paper``)
    that frequently sit flat in Tier-0 between trades, blends Bayesian-shrunk realized tick
    return with the Tier-0 reserve floor instead of treating a temporarily flat timestamp as
    zero alpha (which previously blocked Autopilot from allocating capital into profitable
    mean-reversion sleeves).
    """
    if k_name == "crisis_cta":
        cta_info = sleeves.get("crisis_cta") or {}
        if cta_info.get("apr_pct") is not None:
            return round(max(-25.0, as_float(cta_info.get("apr_pct"))), 2)
        idle_share_est = (
            max(0.0, min(cfg.cta_max_idle_collateral_share, as_float(cta_info.get("idle_collateral_swept_share"), cfg.cta_max_idle_collateral_share)))
            if cfg.enable_cta_collateral_yield
            else 0.0
        )
        idle_base_apr = idle_share_est * max(0.0, tier0_apr_pct)
        # Positive trend-convexity prior when upgraded Crisis-CTA v2 (cov-VT or Donchian blend) is enabled
        prior_alpha_apr = 6.0 if (cfg.enable_cta_cov_vol_target or cfg.enable_cta_donchian_blend) else 0.0
        prior_cta_apr = (idle_base_apr + prior_alpha_apr) if cfg.enable_cta_collateral_yield else (-2.0 + prior_alpha_apr)
        cta_rets = [
            float(r)
            for r in (cta_info.get("returns") or [])
            if isinstance(r, (int, float)) and math.isfinite(float(r))
        ]
        cta_dts = cta_info.get("returns_dt_hours")
        if len(cta_rets) >= 3:
            if isinstance(cta_dts, list) and len(cta_dts) == len(cta_rets):
                tot_h = sum(max(0.05, as_float(d, 1.0)) for d in cta_dts)
            else:
                tot_h = max(1.0, float(len(cta_rets)) * 4.0)
            if tot_h >= 6.0:
                ann_realized = max(-15.0, min(35.0, sum(cta_rets) * (HOURS_PER_YEAR / tot_h) * 100.0))
                w_obs = min(0.80, tot_h / (tot_h + 14.0 * 24.0))
                return round(w_obs * ann_realized + (1.0 - w_obs) * prior_cta_apr, 2)
        return round(prior_cta_apr, 2)
    if k_name == "hyperevm_yield_stack":
        t0_info_exp = sleeves.get("tier0_lending_reserve") or {}
        ys_cap_exp = _effective_yield_stack_cap(cfg, t0_info_exp)
        blended_ys, _ = _compute_yield_stack_blended_apr(cfg, t0_info_exp, ys_cap_exp)
        return blended_ys
    s_info = sleeves.get(k_name) or {}
    if s_info.get("apr_pct") is not None:
        raw_s_apr = as_float(s_info.get("apr_pct"))
        if bool(s_info.get("fee_churn_warning", False)):
            raw_s_apr -= max(0.0, as_float(s_info.get("churn_fee_drag_apr_pct"), 0.0))
        return round(max(-25.0, raw_s_apr), 3)

    dep = max(0.0, min(1.0, as_float(s_info.get("deployed_frac"), 0.0)))
    pos_c = int(as_float(s_info.get("positions_count"), 0.0))
    swept_sh = max(0.0, min(1.0, as_float(s_info.get("swept_share"), 0.0)))
    raw_res_apr = as_float(s_info.get("reserve_apr_pct"), 0.0)
    res_apr = raw_res_apr if raw_res_apr > 0.0 else tier0_apr_pct
    idle_apr = swept_sh * res_apr if (swept_sh > 0.0 and res_apr > 0.0) else 0.0

    # Bayesian-shrunk realized APR from tick history (XSec sleeves with >=24h positive alpha
    # use a 3-day shrinkage half-life and +75% cap so proven high-Sharpe sleeves outrank passive reserves)
    shrunk_realized_apr: float | None = None
    rets, dts_raw = _select_payback_return_series(s_info)
    half_life_h = max(24.0, float(cfg.event_sleeve_shrinkage_half_life_days) * 24.0)
    is_xsec_s = k_name in _XSEC_ALPHA_SLEEVES
    if len(rets) >= 3:
        if isinstance(dts_raw, list) and len(dts_raw) == len(rets):
            tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts_raw)
        else:
            tot_h = max(1.0, float(len(rets)) * 4.0)
        if tot_h >= 6.0:
            cum_ret = sum(rets)
            ann_cap_hi = 75.0 if (is_xsec_s and cum_ret > 0.0 and tot_h >= 24.0) else 45.0
            eff_hl_h = min(half_life_h, 72.0) if (is_xsec_s and tot_h >= 24.0) else half_life_h
            ann_realized = max(-25.0, min(ann_cap_hi, cum_ret * (HOURS_PER_YEAR / tot_h) * 100.0))
            w_obs = min(0.85, tot_h / (tot_h + eff_hl_h))
            shrunk_realized_apr = w_obs * ann_realized + (1.0 - w_obs) * res_apr
    elif k_name in _EVENT_ALPHA_SLEEVES:
        eq_v = as_float(s_info.get("equity_usd"), 0.0)
        st_v = as_float(s_info.get("starting_capital_usd"), 0.0)
        obs_ticks = max(0, int(as_float(s_info.get("ticks"), 0.0)))
        if eq_v > 0.0 and st_v > 0.0 and obs_ticks >= 3:
            est_h = max(24.0, float(obs_ticks) * 1.0)
            cum_ret_eq = (eq_v / st_v) - 1.0
            ann_cap_hi = 75.0 if (is_xsec_s and cum_ret_eq > 0.0 and est_h >= 24.0) else 45.0
            eff_hl_h = min(half_life_h, 72.0) if (is_xsec_s and est_h >= 24.0) else half_life_h
            ann_realized = max(-25.0, min(ann_cap_hi, cum_ret_eq * (HOURS_PER_YEAR / est_h) * 100.0))
            w_obs = min(0.85, est_h / (est_h + eff_hl_h))
            shrunk_realized_apr = w_obs * ann_realized + (1.0 - w_obs) * res_apr

    if k_name in _EVENT_ALPHA_SLEEVES:
        if shrunk_realized_apr is not None:
            return round(max(idle_apr, shrunk_realized_apr) if shrunk_realized_apr >= res_apr else shrunk_realized_apr, 3)
        if pos_c > 0:
            active_est = max(16.0, res_apr + 4.0)
            return round(dep * active_est + (1.0 - dep) * res_apr, 3)
        return round(idle_apr, 3)

    if pos_c > 0:
        deployed_est = max(12.0, res_apr + 2.0)
        if shrunk_realized_apr is not None:
            deployed_est = max(0.0, 0.5 * deployed_est + 0.5 * shrunk_realized_apr)
        active_apr = dep * deployed_est
    else:
        active_apr = 0.0
    return round(active_apr + idle_apr, 3)


_PAYBACK_EXEMPT_RESERVE_SLEEVES: frozenset[str] = frozenset(
    {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
    }
)


def _select_payback_return_series(s_info: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    """Select return series for payback APR & maturity estimation without post-deploy amnesia on profitable sleeves.

    Epoch slicing protects upgraded sleeves from legacy pre-upgrade losses, but when an ALREADY-profitable
    sleeve (``equity_usd >= starting_capital_usd * 1.001``) gets a minor config deploy, its brand-new
    epoch (<72h) would otherwise collapse ``obs_days`` to <1d and discount its LCB APR down to Tier-0.
    """
    rets = [float(r) for r in (s_info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
    raw_dts = s_info.get("returns_dt_hours")
    dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    full_raw = s_info.get("full_returns")
    if isinstance(full_raw, list) and len(full_raw) > len(rets):
        full_rets = [float(r) for r in full_raw if isinstance(r, (int, float)) and math.isfinite(float(r))]
        full_dts_raw = s_info.get("full_returns_dt_hours")
        full_dts = (
            [float(d) for d in full_dts_raw]
            if isinstance(full_dts_raw, list) and len(full_dts_raw) == len(full_rets)
            else None
        )
        ep_h = sum(max(0.05, as_float(d, 1.0)) for d in dts) if dts is not None else float(len(rets)) * 4.0
        full_h = sum(max(0.05, as_float(d, 1.0)) for d in full_dts) if full_dts is not None else float(len(full_rets)) * 4.0
        st_cap = as_float(s_info.get("starting_capital_usd"), 0.0)
        cur_eq = as_float(s_info.get("equity_usd"), 0.0)
        if (
            ep_h < 72.0
            and full_h >= ep_h + 12.0
            and st_cap > 0.0
            and cur_eq >= st_cap * 1.001
            and sum(rets) >= -0.005
        ):
            return full_rets, full_dts
    return rets, dts


def estimate_sleeve_obs_days_and_vol_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
) -> tuple[float, float]:
    """Estimate effective observation days and annualized volatility (%) for uncertainty-aware payback."""
    s_info = sleeves.get(k_name) or {}
    obs_candidates: list[float] = []
    for key in ("elapsed_days", "days_tracked", "confirmed_track_days"):
        v = as_float(s_info.get(key), -1.0)
        if v > 0.0:
            obs_candidates.append(v)
    dr = s_info.get("daily_returns")
    if isinstance(dr, (dict, list, tuple)) and len(dr) > 0:
        obs_candidates.append(float(len(dr)))
    rets, dts = _select_payback_return_series(s_info)
    if rets:
        if dts is not None:
            tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts)
            if tot_h > 0.0:
                obs_candidates.append(tot_h / 24.0)
        else:
            obs_candidates.append(float(len(rets)) / 6.0)
    obs_days = max(obs_candidates) if obs_candidates else 0.0

    explicit_vol = s_info.get("ann_vol_pct")
    if explicit_vol is not None:
        v_exp = as_float(explicit_vol, -1.0)
        if v_exp >= 0.0:
            return obs_days, min(200.0, v_exp)

    vol_pct = 0.0
    if len(rets) >= 3:
        _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
        vol_pct = max(0.0, vol_dec * 100.0)
    elif isinstance(dr, dict) and len(dr) >= 2:
        vals = np.asarray([as_float(v) for v in dr.values()], dtype=float)
        if len(vals) >= 2:
            vol_pct = float(np.std(vals, ddof=1)) * math.sqrt(365.0) * 100.0
    elif isinstance(dr, (list, tuple)) and len(dr) >= 2:
        vals = np.asarray([as_float(v) for v in dr], dtype=float)
        if len(vals) >= 2:
            vol_pct = float(np.std(vals, ddof=1)) * math.sqrt(365.0) * 100.0

    vol_floor = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(
        k_name,
        5.0 if k_name in _EVENT_ALPHA_SLEEVES else 2.0,
    )
    if vol_pct < 0.5:
        vol_pct = vol_floor
    else:
        vol_pct = max(vol_pct, 0.5 * vol_floor)
    return obs_days, min(200.0, vol_pct)


def compute_uncertainty_adjusted_apr_pct(
    k_name: str,
    point_apr_pct: float,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> tuple[float, dict[str, float]]:
    """Compute conservative lower-confidence-bound APR (%) for a sleeve receiving increased capital.

    Shrinks positive excess APR over Tier-0 by ``min(1, sqrt(obs_days / payback_min_eff_days))``
    and subtracts ``payback_uncertainty_z * eff_se_apr`` where ``se_apr = ann_vol_pct / sqrt(max(obs_days, 1) / 365)``
    is capped smoothly by maturity so mature sleeves barely move while young noisy sleeves cannot
    justify expensive turnover. Reserve sleeves and sleeves at/below Tier-0 are never penalized.
    """
    if k_name in _PAYBACK_EXEMPT_RESERVE_SLEEVES or not cfg.enable_uncertainty_adjusted_payback:
        return round(point_apr_pct, 4), {
            "point_apr_pct": round(point_apr_pct, 4),
            "lcb_apr_pct": round(point_apr_pct, 4),
            "obs_days": 0.0,
            "ann_vol_pct": 0.0,
            "reliability": 1.0,
            "raw_se_apr_pct": 0.0,
            "eff_se_apr_pct": 0.0,
            "penalty_apr_pct": 0.0,
        }
    obs_days, ann_vol_pct = estimate_sleeve_obs_days_and_vol_pct(k_name, sleeves)
    if point_apr_pct <= tier0_apr_pct:
        return round(point_apr_pct, 4), {
            "point_apr_pct": round(point_apr_pct, 4),
            "lcb_apr_pct": round(point_apr_pct, 4),
            "obs_days": round(obs_days, 3),
            "ann_vol_pct": round(ann_vol_pct, 3),
            "reliability": 1.0,
            "raw_se_apr_pct": 0.0,
            "eff_se_apr_pct": 0.0,
            "penalty_apr_pct": 0.0,
        }
    min_eff_days = max(1.0, float(cfg.payback_min_eff_days))
    z_mult = max(0.0, float(cfg.payback_uncertainty_z))
    reliability = min(1.0, math.sqrt(max(obs_days, 0.0) / min_eff_days))
    excess_apr = point_apr_pct - tier0_apr_pct
    shrunk_excess = excess_apr * reliability
    eff_days_denom = max(obs_days, 1.0)
    raw_se_apr = ann_vol_pct / math.sqrt(eff_days_denom / 365.0)
    # Cap SE smoothly with sample maturity so mature sleeves barely move while 1-3d noisy sleeves
    # lose their speculative APR excess over Tier-0.
    se_cap_apr = ann_vol_pct * 0.25 * (min_eff_days / eff_days_denom)
    eff_se_apr = min(raw_se_apr, se_cap_apr)
    lcb_excess = max(0.0, shrunk_excess - z_mult * eff_se_apr)
    lcb_apr = tier0_apr_pct + lcb_excess
    return round(lcb_apr, 4), {
        "point_apr_pct": round(point_apr_pct, 4),
        "lcb_apr_pct": round(lcb_apr, 4),
        "obs_days": round(obs_days, 3),
        "ann_vol_pct": round(ann_vol_pct, 3),
        "reliability": round(reliability, 4),
        "raw_se_apr_pct": round(raw_se_apr, 4),
        "eff_se_apr_pct": round(eff_se_apr, 4),
        "penalty_apr_pct": round(max(0.0, point_apr_pct - lcb_apr), 4),
    }


def compute_rebalance_expected_daily_carry_usd(
    actual_weights: dict[str, float],
    planned_weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    gross_equity_usd: float,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> tuple[float, dict[str, Any]]:
    """Compute expected daily net carry uplift (USD/day) for a planned rebalance.

    Uses marginal weight flows ``dw_k = planned_w_k - actual_w_k``. When
    ``cfg.enable_uncertainty_adjusted_payback`` is enabled, only non-reserve sleeves being
    INCREASED (``dw_k > 0``) are evaluated at their conservative lower-confidence-bound APR;
    decreasing/risk-reducing flows and Tier-0/reserve parking are never penalized.
    """
    if gross_equity_usd <= 0.0:
        return 0.0, {
            "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
            "point_delta_daily_usd": 0.0,
            "adjusted_delta_daily_usd": 0.0,
            "increased_sleeve_adjustments": {},
        }
    all_keys = sorted(set(planned_weights) | set(actual_weights))
    point_delta_daily = 0.0
    adjusted_delta_daily = 0.0
    adjustments: dict[str, dict[str, float]] = {}
    for k in all_keys:
        dw = as_float(planned_weights.get(k), 0.0) - as_float(actual_weights.get(k), 0.0)
        if abs(dw) <= 1e-12:
            continue
        point_apr = estimate_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct)
        point_delta_daily += gross_equity_usd * dw * (point_apr / 100.0) / 365.0
        if cfg.enable_uncertainty_adjusted_payback and dw > 1e-9 and k not in _PAYBACK_EXEMPT_RESERVE_SLEEVES:
            eff_apr, diag = compute_uncertainty_adjusted_apr_pct(
                k, point_apr, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct
            )
            adjustments[k] = diag
        else:
            eff_apr = point_apr
        adjusted_delta_daily += gross_equity_usd * dw * (eff_apr / 100.0) / 365.0
    eff_delta = adjusted_delta_daily if cfg.enable_uncertainty_adjusted_payback else point_delta_daily
    return eff_delta, {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": round(point_delta_daily, 4),
        "adjusted_delta_daily_usd": round(adjusted_delta_daily, 4),
        "increased_sleeve_adjustments": adjustments,
    }


def compute_autopilot_target_weights(
    sleeves: dict[str, dict[str, Any]],
    *,
    cta_active: bool = True,
    cfg: AutopilotConfig = AutopilotConfig(),
    daily_returns: dict[str, Any] | None = None,
    go_live_gate: dict[str, Any] | None = None,
    prev_hlp_weight: float = 0.0,
    hlp_lockup_active: bool = False,
    locked_hlp_weight: float = 0.0,
    btc_dvol: float | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    enable_dynamic_idle_floor_release: bool | None = None,
    idle_floor_release_telemetry_out: dict[str, Any] | None = None,
    enable_cusum_alpha_brake: bool | None = None,
    cusum_decay_telemetry_out: dict[str, Any] | None = None,
    now_ms: int | None = None,
    protected_floors_out: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute Neutral-Autopilot-style target weights honoring hard risk & diversification bounds."""
    if cfg.enable_cta_regime_gate and not _is_cta_regime_active(daily_closes, cfg=cfg, btc_dvol=btc_dvol):
        cta_active = False
    cta_w = cfg.max_directional_weight if cta_active else 0.0
    mn_candidates = [
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    ]

    eligible_mn: list[str] = []
    sharpe_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}
    rets_map: dict[str, list[float]] = {}
    dts_map: dict[str, list[float] | None] = {}

    for name in mn_candidates:
        info = sleeves.get(name)
        if not info or not info.get("active"):
            continue
        rets = list(info.get("returns") or [])
        dts = list(info.get("returns_dt_hours") or []) or None
        if not rets:
            dr_in = (
                daily_returns.get(name)
                if isinstance(daily_returns, dict) and name in daily_returns
                else info.get("daily_returns")
            )
            if isinstance(dr_in, dict) and dr_in:
                rets = [as_float(v) for _, v in sorted(dr_in.items())]
                dts = [24.0] * len(rets)
            elif isinstance(dr_in, pd.Series) and not dr_in.empty:
                rets = [as_float(v) for v in dr_in.dropna().tolist()]
                dts = [24.0] * len(rets)
            elif isinstance(dr_in, (list, tuple)) and dr_in:
                rets = [as_float(v) for v in dr_in]
                dts = [24.0] * len(rets)
        rets_map[name] = rets
        dts_map[name] = dts
        sh, vol = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
        sharpe_map[name] = sh
        vol_map[name] = vol
        if name == "metamodel_paper":
            # Observation-only safeguard: allocate only if proven live positive Sharpe over >= 2x opt window
            if len(rets) < max(12, cfg.min_history_ticks_for_opt) or sh < cfg.min_metamodel_sharpe:
                continue
        if name == "mm_as_sleeve":
            m60_raw = info.get("avg_markout_60s_bps")
            m60_bad = m60_raw is not None and as_float(m60_raw, 0.0) <= 0.0
            mm_eq_v = as_float(info.get("equity_usd"), 0.0)
            mm_st_v = as_float(info.get("starting_capital_usd"), 0.0)
            mm_unprofitable = mm_st_v > 0.0 and mm_eq_v < mm_st_v
            if (
                int(as_float(info.get("fills_count"))) < cfg.min_mm_fills_for_alloc
                or as_float(info.get("avg_markout_bps")) <= 0.0
                or m60_bad
                or mm_unprofitable
            ):
                continue
        if cfg.exclude_zero_payback_underwater_sleeves and name in (
            "spot_perp_paper",
            "cross_dex_paper",
            "cex_dex_paper",
            "hip3_paper",
            "boros_paper",
        ):
            closed_cnt = as_int(info.get("closed_pairs_count"), 0)
            raw_paid = info.get("payback_achieved_count")
            paid_cnt = as_int(raw_paid, 0) if raw_paid is not None else None
            s_eq_v = as_float(info.get("equity_usd"), 0.0)
            s_start_v = as_float(info.get("starting_capital_usd"), 0.0)
            if closed_cnt >= 5 and paid_cnt is not None and paid_cnt == 0 and s_start_v > 0.0 and s_eq_v < s_start_v:
                continue
        if cfg.exclude_negative_active_alpha_spot_perp and name == "spot_perp_paper":
            sp_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            if info.get("active_net_pnl_usd") is not None:
                sp_active_pnl = as_float(info.get("active_net_pnl_usd"), 0.0)
            else:
                sp_active_pnl = (
                    as_float(info.get("cum_funding_usd"), 0.0)
                    + as_float(info.get("cum_basis_mtm_usd", info.get("cum_basis_usd")), 0.0)
                    - as_float(info.get("cum_costs_usd", info.get("cum_fees_usd")), 0.0)
                )
            if sp_closed >= 5 and sp_active_pnl < 0.0:
                continue
        if name == "boros_paper" and cfg.boros_min_closed_trades > 0:
            b_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            b_eq_v = as_float(info.get("equity_usd"), 0.0)
            b_start_v = _sleeve_graduation_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
            b_full_proven = b_closed >= cfg.boros_min_closed_trades and (b_start_v <= 0.0 or b_eq_v > b_start_v)
            if not b_full_proven and not _is_boros_sandbox_eligible(info, cfg):
                continue
        if name == "hip3_paper" and cfg.hip3_min_closed_trades > 0:
            h3_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            h3_eq_v = as_float(info.get("equity_usd"), 0.0)
            h3_start_v = _sleeve_graduation_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
            if h3_closed < cfg.hip3_min_closed_trades or (h3_start_v > 0.0 and h3_eq_v <= h3_start_v):
                continue
        if name == "promoted_alpha_pool_paper":
            pap_grad = _evaluate_promoted_pool_for_autopilot(info, cfg)
            if float(pap_grad["cap_weight"]) <= 0.0:
                continue
        rc_val, tier, has_rd_meta = _extract_readiness_meta(info)
        if cfg.enforce_readiness_caps or has_rd_meta:
            pos_cnt = int(as_float(info.get("positions_count"), 0.0))
            if cfg.enforce_readiness_caps and name in ("boros_paper", "micro_alpha_paper"):
                ticks_cnt = int(as_float(info.get("ticks"), len(rets)))
                if pos_cnt == 0 and ticks_cnt == 0:
                    continue
            is_obs = (
                tier == "observation"
                or (rc_val is not None and float(rc_val) <= 0.0)
                or (cfg.enforce_readiness_caps and "obs" in SLEEVE_CATEGORY.get(name, "").lower())
            )
            if is_obs:
                boros_sandbox_obs = name == "boros_paper" and _is_boros_sandbox_eligible(info, cfg)
                pap_grad_obs = (
                    name == "promoted_alpha_pool_paper"
                    and float(_evaluate_promoted_pool_for_autopilot(info, cfg)["cap_weight"]) > 0.0
                )
                ma_healthy_obs = (
                    name == "micro_alpha_paper"
                    and cfg.min_micro_alpha_weight > 0.0
                    and not _is_negative_itd_observation_sleeve(info)
                    and as_float(info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(info.get("equity_usd"), 0.0) >= as_float(info.get("starting_capital_usd"), 1e18) * 0.98
                )
                sa_healthy_obs = (
                    name == "stat_arb_paper"
                    and cfg.enforce_readiness_caps
                    and not _is_negative_itd_observation_sleeve(info)
                    and (cfg.min_stat_arb_weight > 0.0 or cfg.enable_go_live_gate_scaling)
                    and (pos_cnt > 0 or as_float(info.get("equity_usd")) > as_float(info.get("starting_capital_usd"), 1e18))
                    and as_float(info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                )
                if not sa_healthy_obs and not ma_healthy_obs and not boros_sandbox_obs and not pap_grad_obs:
                    if pos_cnt == 0 or tier == "observation" or (rc_val is not None and float(rc_val) <= 0.0):
                        continue
        eligible_mn.append(name)

    hlp_yield_floor_margin = (
        max(0.25, cfg.hlp_yield_floor_exit_hysteresis_pct)
        if prev_hlp_weight >= cfg.hlp_deposit_min_delta_weight
        else 0.25
    )

    def _split_reserve(total_res_w: float, *, sp_w: float = 0.0, sp_hlp_share: float = 0.0) -> tuple[float, float, float]:
        res = max(0.0, total_res_w)
        t0_info_s = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_s = as_float(t0_info_s.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        hlp_apr_s = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
        ys_healthy_s = bool(t0_info_s.get("yield_stack_healthy", False))
        ys_apr_s = as_float(t0_info_s.get("yield_stack_apr_pct"), 0.0)
        ys_eligible = (
            cfg.max_yield_stack_weight > 0.0
            and ys_healthy_s
            and ys_apr_s > max(cfg.yield_stack_min_apr_pct, t0_apr_s)
        )
        hlp_eligible = not (cfg.enable_dynamic_reserve_yield_floor and t0_apr_s > hlp_apr_s + hlp_yield_floor_margin)
        direct_cap = (
            min(cfg.target_hlp_reserve_weight, max(0.0, cfg.max_hlp_reserve_weight - sp_w * sp_hlp_share))
            if hlp_eligible
            else 0.0
        )
        avail = max(0.0, res - cfg.min_tier0_reserve_weight)
        if ys_eligible:
            ys_cap = _effective_yield_stack_cap(cfg, t0_info_s)
            ys_blended_s, _ = _compute_yield_stack_blended_apr(cfg, t0_info_s, ys_cap)
            if cfg.enable_yield_stack_priority_sweep and ys_blended_s > hlp_apr_s:
                ys_w = min(ys_cap, avail)
                rem_after_ys = max(0.0, avail - ys_w)
                hlp_w = min(direct_cap, rem_after_ys)
            else:
                tot_cap = direct_cap + ys_cap
                if avail > 0.0 and tot_cap > 1e-9:
                    hlp_w = min(direct_cap, avail * (direct_cap / tot_cap))
                    ys_w = min(ys_cap, avail * (ys_cap / tot_cap))
                    leftover = max(0.0, avail - hlp_w - ys_w)
                    if leftover > 1e-9:
                        if hlp_w < direct_cap:
                            add_h = min(leftover, direct_cap - hlp_w)
                            hlp_w += add_h
                            leftover -= add_h
                        if leftover > 1e-9 and ys_w < ys_cap:
                            add_y = min(leftover, ys_cap - ys_w)
                            ys_w += add_y
                else:
                    hlp_w = 0.0
                    ys_w = 0.0
            tier0_w = max(0.0, res - hlp_w - ys_w)
            return tier0_w, hlp_w, ys_w
        if not hlp_eligible:
            return res, 0.0, 0.0
        hlp_w = min(direct_cap, avail)
        tier0_w = max(0.0, res - hlp_w)
        return tier0_w, hlp_w, 0.0

    if not eligible_mn:
        tier0_w, hlp_w, ys_w = _split_reserve(1.0 - cta_w)
        res_empty = {
            "spot_perp_paper": 0.0,
            "cross_dex_paper": 0.0,
            "cex_dex_paper": 0.0,
            "stat_arb_paper": 0.0,
            "hip3_paper": 0.0,
            "boros_paper": 0.0,
            "micro_alpha_paper": 0.0,
            "xsec_alpha_paper": 0.0,
            "xs_funding_shock_paper": 0.0,
            "xs_session_vol_paper": 0.0,
            "xs_clv_pressure_paper": 0.0,
            "xs_funding_vr_paper": 0.0,
            "promoted_alpha_pool_paper": 0.0,
            "mm_as_sleeve": 0.0,
            "metamodel_paper": 0.0,
            "tier0_lending_reserve": round(tier0_w, 4),
            "hlp_savings_reserve": round(hlp_w, 4),
            "crisis_cta": round(cta_w, 4),
        }
        if ys_w > 0.005:
            res_empty["hyperevm_yield_stack"] = round(ys_w, 4)
        elif ys_w > 0.0:
            res_empty["tier0_lending_reserve"] = round(tier0_w + ys_w, 4)
        return res_empty

    # Reserve share: at least target_reserve_weight (and never below min_reserve_weight or min_tier0_reserve_weight),
    # growing automatically if few market-neutral sleeves are active so single-sleeve cap holds.
    eff_reserve_floor = max(cfg.target_reserve_weight, cfg.min_reserve_weight, cfg.min_tier0_reserve_weight)
    max_mn_total = min(1.0 - cta_w - eff_reserve_floor, len(eligible_mn) * cfg.max_single_sleeve_weight)
    mn_budget = max(0.0, max_mn_total)
    reserve_w = max(cfg.min_reserve_weight, cfg.min_tier0_reserve_weight, 1.0 - cta_w - mn_budget)

    eff_gate = go_live_gate if isinstance(go_live_gate, dict) else (
        sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    )
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )

    shrunk_quality_scores = _compute_shrunk_sleeve_quality_scores(sleeves)

    def _sleeve_prior(name: str) -> float:
        if name == "stat_arb_paper":
            sa_info = sleeves.get("stat_arb_paper") or {}
            sa_pos = as_int(sa_info.get("positions_count"), 0)
            sa_dep = max(0.0, as_float(sa_info.get("deployed_frac"), 0.0))
            sa_eq = as_float(sa_info.get("equity_usd"), 0.0)
            sa_start = as_float(sa_info.get("starting_capital_usd"), 0.0)
            sa_rets = rets_map.get("stat_arb_paper") or []
            sa_neg_perf = (sa_start > 0.0 and sa_eq < sa_start) or (
                len(sa_rets) >= 3 and sharpe_map.get("stat_arb_paper", 0.0) < 0.0
            )
            if sa_pos == 0 and sa_dep <= 0.05 and sa_neg_perf:
                if _is_flat_underwater_stat_arb(sa_info, cfg=cfg):
                    return 0.0
                return max(cfg.min_stat_arb_weight, 0.01)
        if cfg.enable_go_live_gate_scaling:
            if name == "stat_arb_paper":
                base_p = cfg.stat_arb_post_gate_target_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight
                return base_p * shrunk_quality_scores.get(name, 1.0)
            if name == "micro_alpha_paper":
                base_p = cfg.micro_alpha_post_gate_target_weight if ma_confirmed else cfg.micro_alpha_pre_gate_cap_weight
                return base_p * shrunk_quality_scores.get(name, 1.0)
        base_prior = max(DEFAULT_BASE_WEIGHTS.get(name, 0.15), 0.05)
        if SLEEVE_RISK_CLUSTERS.get(name) == "xs_momentum_cluster":
            return base_prior * shrunk_quality_scores.get(name, 1.0)
        return base_prior

    # Check if >= 2 sleeves have enough live tick history (and calendar days) for shrinkage risk-parity optimization
    with_hist: list[str] = []
    for n in eligible_mn:
        rets_n = rets_map.get(n) or []
        dts_n = dts_map.get(n) or []
        hist_days = (sum(float(d) for d in dts_n) / 24.0) if dts_n else (len(rets_n) / 6.0)
        if len(rets_n) >= cfg.min_history_ticks_for_opt and (cfg.min_risk_parity_days <= 0.0 or hist_days >= cfg.min_risk_parity_days):
            with_hist.append(n)
    raw: dict[str, float] = {}
    if len(with_hist) >= 2:
        shrunk_vol_map: dict[str, float] = {}
        if cfg.use_ledoit_wolf_shrinkage:
            # Prefer UTC-aligned daily returns so sleeves running on 1h/4h/15m cadences are never
            # stacked row-by-row on mismatched timestamps; fall back to raw tick returns only when
            # daily_returns are unavailable (e.g. minimal unit-test fixtures).
            lw_dr_map: dict[str, Any] = {}
            for n in with_hist:
                dr_v = (
                    daily_returns.get(n)
                    if isinstance(daily_returns, dict) and n in daily_returns
                    else sleeves[n].get("daily_returns")
                )
                if dr_v is not None and len(dr_v) >= 2:
                    lw_dr_map[n] = dr_v
            shrunk_cov: np.ndarray | None = None
            if len(lw_dr_map) >= 2:
                dr_df = pd.DataFrame(lw_dr_map).dropna(how="all")
                if len(dr_df) >= 2:
                    # Include all with_hist columns so newly launched sleeves with <2 daily return rows
                    # receive cluster-prior correlations instead of collapsing to 0.0 false diversification.
                    dr_full = dr_df.reindex(columns=with_hist)
                    corr_dict, _ = ledoit_wolf_shrink_corr(
                        dr_full,
                        sleeve_names=list(with_hist),
                    )
                    r_lw = np.eye(len(with_hist), dtype=float)
                    for ii, ni in enumerate(with_hist):
                        for jj, nj in enumerate(with_hist):
                            if ni in corr_dict and nj in corr_dict.get(ni, {}):
                                r_lw[ii, jj] = float(corr_dict[ni][nj])
                    vols_vec = np.asarray([max(0.01, float(vol_map.get(n, 0.05))) for n in with_hist], dtype=float)
                    shrunk_cov = r_lw * np.outer(vols_vec, vols_vec)
            if shrunk_cov is None:
                min_len = min(len(sleeves[n].get("returns") or []) for n in with_hist)
                if min_len >= 2:
                    mat = np.column_stack([np.asarray((sleeves[n].get("returns") or [])[-min_len:], dtype=float) for n in with_hist])
                    shrunk_cov, _ = ledoit_wolf_shrink_cov(mat)
            if shrunk_cov is not None:
                inv_cov = np.linalg.pinv(shrunk_cov + np.eye(len(with_hist)) * 1e-8)
                ones = np.ones(len(with_hist), dtype=float)
                raw_mv = np.maximum(inv_cov @ ones, 0.0)
                if float(np.sum(raw_mv)) > 1e-12:
                    raw_mv = raw_mv / float(np.sum(raw_mv))
                    for idx_w, n_w in enumerate(with_hist):
                        shrunk_vol_map[n_w] = float(raw_mv[idx_w])
        opt_sleeves = [n for n in eligible_mn if n in with_hist and int(sleeves[n].get("positions_count", 0) or 0) > 0]
        tier0_ref_apr = max(0.0, as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 10.0))
        tilts_map = {}
        for n in opt_sleeves:
            base_tilt = max(0.25, min(2.5, 1.0 + 0.25 * sharpe_map[n]))
            if cfg.carry_tilt_strength > 0.0:
                est_apr_n = estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=tier0_ref_apr)
                excess_apr_n = est_apr_n - tier0_ref_apr
                carry_mult = max(0.35, min(2.25, 1.0 + float(cfg.carry_tilt_strength) * (excess_apr_n / 10.0)))
                base_tilt = max(0.25, min(3.0, base_tilt * carry_mult))
            tilts_map[n] = base_tilt
        erc_scores = dict(tilts_map)
        if not cfg.use_ledoit_wolf_shrinkage and len(opt_sleeves) >= 2:
            dr_map: dict[str, Any] = {}
            for n in opt_sleeves:
                dr_val = (
                    daily_returns.get(n)
                    if isinstance(daily_returns, dict) and n in daily_returns
                    else sleeves[n].get("daily_returns")
                )
                if dr_val is not None and len(dr_val) > 0:
                    dr_map[n] = dr_val
            if len(dr_map) >= 2:
                from hl_quant import hl_analytics_risk as _ar

                corr_res = _ar.compute_shrunk_correlation_matrix(dr_map)
                corr_ids = corr_res.get("ids") or []
                corr_mat = corr_res.get("corr_matrix") or []
                r_full = np.eye(len(opt_sleeves), dtype=float)
                idx_by_name = {n: idx for idx, n in enumerate(opt_sleeves)}
                for ci, ni in enumerate(corr_ids):
                    for cj, nj in enumerate(corr_ids):
                        if ni in idx_by_name and nj in idx_by_name:
                            r_full[idx_by_name[ni], idx_by_name[nj]] = float(corr_mat[ci][cj])
                tilts_vec = np.asarray([tilts_map[n] for n in opt_sleeves], dtype=float)
                x_vec = _solve_erc_tilt_scores(r_full, tilts_vec)
                erc_scores = {n: float(x_vec[idx]) for idx, n in enumerate(opt_sleeves)}

        for n in eligible_mn:
            prior = _sleeve_prior(n)
            if n in opt_sleeves:
                if n in shrunk_vol_map:
                    raw[n] = 0.5 * prior + 0.5 * (shrunk_vol_map[n] * tilts_map[n])
                else:
                    inv_vol = min(1.0 / max(vol_map[n], 0.02), 25.0)
                    score = min(inv_vol * erc_scores[n], 25.0 * tilts_map[n])
                    raw[n] = 0.5 * prior + 0.5 * (score / 20.0)
            else:
                raw[n] = prior
    else:
        for n in eligible_mn:
            raw[n] = _sleeve_prior(n)

    internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))

    # Opt-in CUSUM alpha-decay brake (default False): evaluates one-sided Page CUSUM per active sleeve
    # and smoothly scales down raw weight, cap, and floor by ``budget_scale`` on ``warn`` / ``quarantine``.
    eff_cusum_alpha_brake = _resolve_cusum_alpha_brake(cfg, enable_cusum_alpha_brake)
    cusum_states: dict[str, CusumDecayState] = {}
    cusum_scale_by_sleeve: dict[str, float] = {}
    if eff_cusum_alpha_brake:
        for n in eligible_mn:
            s_inf = sleeves.get(n) or {}
            cs = _evaluate_sleeve_cusum_for_autopilot(
                n,
                s_inf,
                returns=rets_map.get(n) or [],
                dt_hours=dts_map.get(n) or [],
                cfg=cfg,
            )
            cusum_states[n] = cs
            if cs.status in {"warn", "quarantine"} and cs.budget_scale < 1.0 - 1e-9:
                cusum_scale_by_sleeve[n] = max(0.0, min(1.0, float(cs.budget_scale)))
        for n, b_scale in cusum_scale_by_sleeve.items():
            if n in raw:
                raw[n] = max(0.0, float(raw[n]) * b_scale)

    # Normalize & iteratively water-fill clip to per-sleeve cap (preserving already-capped sleeves)
    def _sleeve_cap(name: str) -> float:
        base_cap = _compute_sleeve_hard_cap(
            name,
            sleeves,
            cfg=cfg,
            internal_hlp_share=internal_hlp_share,
            sa_confirmed=sa_confirmed,
            ma_confirmed=ma_confirmed,
        )
        if name in cusum_scale_by_sleeve:
            return base_cap * cusum_scale_by_sleeve[name]
        return base_cap

    tot = sum(raw.values()) or 1.0
    mn_weights = {n: raw[n] / tot * mn_budget for n in eligible_mn}
    capped: set[str] = set()
    for _ in range(12):
        # 1) Clip sleeves breaching their individual hard cap first (monotonic decrease only).
        over = [n for n, w in mn_weights.items() if n not in capped and w > _sleeve_cap(n) + 1e-9]
        ind_excess = 0.0
        for n in over:
            cap_n = _sleeve_cap(n)
            if mn_weights[n] > cap_n:
                ind_excess += mn_weights[n] - cap_n
                mn_weights[n] = cap_n
                capped.add(n)
        # 2) Then trim the combined XS risk cluster if needed; scaling XS weights down preserves
        # individual caps while locking XS sleeves from absorbing redistributed excess.
        xs_excess = (
            _enforce_xs_cluster_cap_on_weights(
                mn_weights,
                max_xs_cluster_weight=cfg.max_xs_cluster_weight,
                quality_scores=shrunk_quality_scores,
            )
            if cfg.max_xs_cluster_weight > 0.0
            else 0.0
        )
        if xs_excess > 1e-9:
            capped.update(n for n in mn_weights if SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster")
        excess = ind_excess + xs_excess
        if excess <= 1e-9:
            break
        under = [
            n
            for n in mn_weights
            if n not in capped and n not in cusum_scale_by_sleeve and raw.get(n, 0.0) > 0.0
        ]
        if not under:
            reserve_w += excess
            break
        u_sum = sum(mn_weights[n] for n in under)
        for n in under:
            share = (mn_weights[n] / u_sum) if u_sum > 0 else (1.0 / len(under))
            mn_weights[n] += excess * share

    tier0_w, hlp_w, ys_w_init = _split_reserve(
        reserve_w, sp_w=mn_weights.get("spot_perp_paper", 0.0), sp_hlp_share=internal_hlp_share
    )
    final = {
        "spot_perp_paper": 0.0,
        "cross_dex_paper": 0.0,
        "cex_dex_paper": 0.0,
        "stat_arb_paper": 0.0,
        "hip3_paper": 0.0,
        "boros_paper": 0.0,
        "micro_alpha_paper": 0.0,
        "xsec_alpha_paper": 0.0,
        "xs_funding_shock_paper": 0.0,
        "xs_session_vol_paper": 0.0,
        "xs_clv_pressure_paper": 0.0,
        "xs_funding_vr_paper": 0.0,
        "promoted_alpha_pool_paper": 0.0,
        "mm_as_sleeve": 0.0,
        "metamodel_paper": 0.0,
        "tier0_lending_reserve": tier0_w,
        "hlp_savings_reserve": hlp_w,
        "crisis_cta": cta_w,
    }
    if ys_w_init > 0.005:
        final["hyperevm_yield_stack"] = ys_w_init
    elif ys_w_init > 0.0:
        final["tier0_lending_reserve"] += ys_w_init
    for n, w in mn_weights.items():
        final[n] = w

    def _is_healthy_sleeve(s_name: str, eq_mult: float = 0.98) -> bool:
        s_inf = sleeves.get(s_name) or {}
        if _is_negative_itd_observation_sleeve(s_inf):
            return False
        return as_float(s_inf.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
            as_float(s_inf.get("equity_usd"), 1.0) >= _sleeve_health_baseline_equity_usd(s_inf, 1.0) * eq_mult
        )

    eff_dynamic_idle_floor_release = _resolve_dynamic_idle_floor_release(
        cfg, enable_dynamic_idle_floor_release
    )
    dynamic_floor_specs_base: list[tuple[str, float, float]] = []
    if cfg.min_stat_arb_weight > 0.0 and "stat_arb_paper" in eligible_mn:
        req_sa_dyn = (
            max(cfg.min_stat_arb_weight, cfg.stat_arb_post_gate_target_weight)
            if sa_confirmed
            else cfg.min_stat_arb_weight
        )
        dynamic_floor_specs_base.append(
            ("stat_arb_paper", min(req_sa_dyn, _sleeve_cap("stat_arb_paper")), 0.98)
        )
    if cfg.min_micro_alpha_weight > 0.0 and "micro_alpha_paper" in eligible_mn:
        req_ma_dyn = (
            max(cfg.min_micro_alpha_weight, cfg.micro_alpha_post_gate_target_weight)
            if ma_confirmed
            else cfg.min_micro_alpha_weight
        )
        dynamic_floor_specs_base.append(
            ("micro_alpha_paper", min(req_ma_dyn, _sleeve_cap("micro_alpha_paper")), 0.98)
        )
    if cfg.min_healthy_cex_dex_weight > 0.0 and "cex_dex_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("cex_dex_paper", min(cfg.min_healthy_cex_dex_weight, _sleeve_cap("cex_dex_paper")), 0.99)
        )
    if cfg.min_healthy_cross_dex_weight > 0.0 and "cross_dex_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("cross_dex_paper", min(cfg.min_healthy_cross_dex_weight, _sleeve_cap("cross_dex_paper")), 0.99)
        )
    if cfg.min_xs_funding_shock_weight > 0.0 and "xs_funding_shock_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_funding_shock_paper",
                min(cfg.min_xs_funding_shock_weight, _sleeve_cap("xs_funding_shock_paper")),
                0.98,
            )
        )
    if cfg.min_xs_session_vol_weight > 0.0 and "xs_session_vol_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_session_vol_paper",
                min(cfg.min_xs_session_vol_weight, _sleeve_cap("xs_session_vol_paper")),
                0.98,
            )
        )
    if cfg.min_xs_clv_pressure_weight > 0.0 and "xs_clv_pressure_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_clv_pressure_paper",
                min(cfg.min_xs_clv_pressure_weight, _sleeve_cap("xs_clv_pressure_paper")),
                0.98,
            )
        )
    if cfg.min_xs_funding_vr_weight > 0.0 and "xs_funding_vr_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_funding_vr_paper",
                min(cfg.min_xs_funding_vr_weight, _sleeve_cap("xs_funding_vr_paper")),
                0.98,
            )
        )
    if cfg.min_xsec_alpha_weight > 0.0 and "xsec_alpha_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("xsec_alpha_paper", min(cfg.min_xsec_alpha_weight, _sleeve_cap("xsec_alpha_paper")), 0.98)
        )
    if cusum_scale_by_sleeve:
        dynamic_floor_specs_base = [
            (
                s_name,
                min(s_fl * cusum_scale_by_sleeve[s_name], _sleeve_cap(s_name))
                if s_name in cusum_scale_by_sleeve
                else s_fl,
                eq_m,
            )
            for s_name, s_fl, eq_m in dynamic_floor_specs_base
        ]

    dynamic_adjusted_floors: dict[str, float] = {}
    dynamic_released_by_sleeve: dict[str, float] = {}
    dynamic_released_total_w = 0.0
    idle_released_sleeves: set[str] = set()
    idle_floor_reallocated_w = 0.0
    event_driven_grace_sleeves: tuple[str, ...] = ("micro_alpha_paper",)
    grace_window_ms = 2 * 3_600_000
    eff_now_ms_idle = int(now_ms) if now_ms is not None else int(time.time() * 1000)

    def _is_event_driven_grace_exempt(s_name: str, eq_m: float) -> bool:
        if s_name not in event_driven_grace_sleeves or not _is_healthy_sleeve(s_name, eq_m):
            return False
        s_inf = sleeves.get(s_name) or {}
        if "last_tick_ms" in s_inf or "observed_at_ms" in s_inf:
            lt_ms = as_int(s_inf.get("last_tick_ms", s_inf.get("observed_at_ms")), 0)
            return lt_ms > 0 and (eff_now_ms_idle - lt_ms) <= grace_window_ms
        return True

    if eff_dynamic_idle_floor_release and dynamic_floor_specs_base:
        raw_base_floors = {
            s_name: s_fl
            for s_name, s_fl, eq_m in dynamic_floor_specs_base
            if s_fl > 0.0 and _is_healthy_sleeve(s_name, eq_m) and not _is_event_driven_grace_exempt(s_name, eq_m)
        }
        dep_by_floor_sleeve = {
            k: max(0.0, min(1.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 0.0)))
            for k in raw_base_floors
        }
        pos_by_floor_sleeve = {
            k: max(0, as_int((sleeves.get(k) or {}).get("positions_count"), 0))
            for k in raw_base_floors
        }
        idle_rel = compute_dynamic_idle_floor_release(
            raw_base_floors,
            dep_by_floor_sleeve,
            pos_by_floor_sleeve,
        )
        dynamic_adjusted_floors = dict(idle_rel.get("adjusted_floors") or {})
        dynamic_released_by_sleeve = dict(idle_rel.get("released_by_sleeve") or {})
        dynamic_released_total_w = float(idle_rel.get("released_total_weight") or 0.0)
        idle_released_sleeves = {
            k for k, v in dynamic_released_by_sleeve.items() if float(v) > 1e-9
        }

    idle_sweep_on = cfg.enable_idle_sleeve_hlp_sweep or cfg.enable_idle_sleeve_lending_sweep
    total_res_now = final["tier0_lending_reserve"] + final["hlp_savings_reserve"] + final.get("hyperevm_yield_stack", 0.0)
    if idle_sweep_on and total_res_now < cfg.max_idle_reserve_weight:
        t0_info_sweep = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_sweep = as_float(
            t0_info_sweep.get("apr_pct"),
            cfg.default_tier0_lending_apr_pct,
        )
        hlp_apr_sweep = as_float(
            (sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"),
            cfg.default_hlp_apr_pct,
        )
        ys_cap_sweep = _effective_yield_stack_cap(cfg, t0_info_sweep)
        ys_blended_sweep, _ = _compute_yield_stack_blended_apr(cfg, t0_info_sweep, ys_cap_sweep)
        ys_sweep_eligible = (
            cfg.enable_yield_stack_priority_sweep
            and ys_cap_sweep > 0.0
            and bool(t0_info_sweep.get("yield_stack_healthy", False))
            and ys_blended_sweep > max(cfg.yield_stack_min_apr_pct, t0_apr_sweep)
            and ys_blended_sweep > hlp_apr_sweep
        )
        hlp_sweep_eligible = cfg.enable_idle_sleeve_hlp_sweep and not (
            cfg.enable_dynamic_reserve_yield_floor and t0_apr_sweep > hlp_apr_sweep + hlp_yield_floor_margin
        )
        room = max(0.0, cfg.max_idle_reserve_weight - total_res_now)
        for n in sorted(
            mn_weights.keys(),
            key=lambda k: max(0.0, min(1.0, as_float(sleeves.get(k, {}).get("deployed_frac"), 1.0))),
        ):
            if room <= 1e-6:
                break
            dep_f = max(0.0, min(1.0, as_float(sleeves.get(n, {}).get("deployed_frac"), 1.0)))
            s_pos_cnt = int(as_float(sleeves.get(n, {}).get("positions_count"), 0.0))
            flat_carry_zero_ok = (
                cfg.enable_yield_stack_priority_sweep
                and s_pos_cnt == 0
                and (dep_f <= 1e-6 or n == "spot_perp_paper")
                and n in ("spot_perp_paper", "hip3_paper", "cross_dex_paper", "boros_paper")
            ) or (n == "stat_arb_paper" and _is_flat_underwater_stat_arb(sleeves.get(n), cfg=cfg))
            min_retained = 0.0 if flat_carry_zero_ok else max(0.01, final[n] * dep_f)
            if n == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0:
                if _is_healthy_sleeve("stat_arb_paper", 0.98):
                    sa_fl_sw = dynamic_adjusted_floors.get(
                        "stat_arb_paper", min(cfg.min_stat_arb_weight, _sleeve_cap("stat_arb_paper"))
                    )
                    min_retained = max(min_retained, sa_fl_sw)
            elif n == "micro_alpha_paper" and cfg.min_micro_alpha_weight > 0.0:
                if _is_healthy_sleeve("micro_alpha_paper", 0.98):
                    # Micro-Alpha holds only :56:30..:15:00 UTC and is flat at :40 UTC when Autopilot runs,
                    # while sweeping its own idle cash internally into Tier-0. Retain its healthy floor.
                    ma_fl_sw = dynamic_adjusted_floors.get(
                        "micro_alpha_paper", min(cfg.min_micro_alpha_weight, _sleeve_cap("micro_alpha_paper"))
                    )
                    min_retained = max(min_retained, ma_fl_sw)
            elif n == "cex_dex_paper" and cfg.min_healthy_cex_dex_weight > 0.0:
                if _is_healthy_sleeve("cex_dex_paper", 0.99):
                    cx_fl_sw = dynamic_adjusted_floors.get(
                        "cex_dex_paper", min(cfg.min_healthy_cex_dex_weight, _sleeve_cap("cex_dex_paper"))
                    )
                    if cfg.sweep_all_idle_cash and dep_f < 0.35:
                        margin_budget_frac = min(1.0, max(0.15, dep_f * 1.35))
                        cx_fl_sw = min(cx_fl_sw, max(0.01, cfg.min_healthy_cex_dex_weight * margin_budget_frac))
                    elif cfg.sweep_all_idle_cash and dep_f < 0.65:
                        cx_est_apr = estimate_sleeve_expected_apr_pct(
                            "cex_dex_paper", sleeves, cfg=cfg, tier0_apr_pct=t0_apr_sweep
                        )
                        passive_bench_apr = max(t0_apr_sweep, ys_blended_sweep if ys_sweep_eligible else 0.0)
                        if cx_est_apr < passive_bench_apr:
                            cx_fl_sw = min(cx_fl_sw, max(0.01, final[n] * min(1.0, dep_f * 1.25)))
                    min_retained = max(min_retained, cx_fl_sw)
            elif n == "cross_dex_paper" and cfg.min_healthy_cross_dex_weight > 0.0:
                if _is_healthy_sleeve("cross_dex_paper", 0.99):
                    cd_fl_sw = dynamic_adjusted_floors.get(
                        "cross_dex_paper", min(cfg.min_healthy_cross_dex_weight, _sleeve_cap("cross_dex_paper"))
                    )
                    if cfg.sweep_all_idle_cash and dep_f < 0.35:
                        margin_budget_frac = min(1.0, max(0.15, dep_f * 1.35))
                        cd_fl_sw = min(cd_fl_sw, max(0.01, cfg.min_healthy_cross_dex_weight * margin_budget_frac))
                    min_retained = max(min_retained, cd_fl_sw)
            elif n in (
                "xsec_alpha_paper",
                "xs_funding_shock_paper",
                "xs_session_vol_paper",
                "xs_clv_pressure_paper",
                "xs_funding_vr_paper",
                "promoted_alpha_pool_paper",
            ):
                xs_info = sleeves.get(n) or {}
                xs_healthy = _is_healthy_sleeve(n, 0.98)
                xs_floor_cfg = {
                    "xsec_alpha_paper": cfg.min_xsec_alpha_weight,
                    "xs_funding_shock_paper": cfg.min_xs_funding_shock_weight,
                    "xs_session_vol_paper": cfg.min_xs_session_vol_weight,
                    "xs_clv_pressure_paper": cfg.min_xs_clv_pressure_weight,
                    "xs_funding_vr_paper": cfg.min_xs_funding_vr_weight,
                    "promoted_alpha_pool_paper": 0.0,
                }[n]
                if xs_healthy:
                    if xs_floor_cfg > 0.0:
                        xs_fl_sw = dynamic_adjusted_floors.get(n, min(xs_floor_cfg, _sleeve_cap(n)))
                        min_retained = max(min_retained, xs_fl_sw)
                    # Margin-leveraged XS baskets (1.5x gross at 3x per-leg) structurally hold ~50% equity
                    # as perp margin and ~50% as maintenance/Tier-0 collateral buffer; do not strip active XS sleeves.
                    if int(as_float(xs_info.get("positions_count"), 0.0)) > 0 and dep_f >= 0.35:
                        min_retained = max(min_retained, final[n])
            if (cfg.sweep_all_idle_cash or dep_f < cfg.idle_sleeve_max_deployed_frac or flat_carry_zero_ok) and final[n] > min_retained:
                sweep_frac = 1.0 if (cfg.sweep_all_idle_cash or flat_carry_zero_ok) else cfg.idle_sleeve_sweep_fraction
                eff_idle_frac = 1.0 if flat_carry_zero_ok else (1.0 - dep_f)
                sweep_w = min(room, final[n] * eff_idle_frac * sweep_frac, final[n] - min_retained)
                if sweep_w > 0.005:
                    final[n] -= sweep_w
                    rem_sweep = sweep_w
                    if ys_sweep_eligible:
                        cur_ys_sw = final.get("hyperevm_yield_stack", 0.0)
                        ys_add_sw = min(rem_sweep, max(0.0, ys_cap_sweep - cur_ys_sw))
                        if ys_add_sw > 1e-6:
                            final["hyperevm_yield_stack"] = cur_ys_sw + ys_add_sw
                            rem_sweep -= ys_add_sw
                    sp_after = final["spot_perp_paper"]
                    direct_hlp_cap_now = (
                        0.0
                        if cfg.target_hlp_reserve_weight <= 0.0
                        else max(0.0, cfg.max_hlp_reserve_weight - sp_after * internal_hlp_share)
                    )
                    if rem_sweep > 1e-6 and hlp_sweep_eligible and final["hlp_savings_reserve"] < direct_hlp_cap_now:
                        hlp_add = min(rem_sweep, max(0.0, direct_hlp_cap_now - final["hlp_savings_reserve"]))
                        final["hlp_savings_reserve"] += hlp_add
                        rem_sweep -= hlp_add
                    if rem_sweep > 1e-6:
                        final["tier0_lending_reserve"] += rem_sweep
                    room -= sweep_w

    # Look-through HLP cap: cap spot_perp_paper if w_sp * internal_hlp_share > max_hlp_reserve_weight,
    # then cap direct HLP so direct HLP + spot_perp_w * internal_hlp_share <= max_hlp_reserve_weight.
    if internal_hlp_share > 1e-6 and final["spot_perp_paper"] * internal_hlp_share > cfg.max_hlp_reserve_weight:
        sp_cap = cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6)
        excess_sp = final["spot_perp_paper"] - sp_cap
        final["spot_perp_paper"] = sp_cap
        final["tier0_lending_reserve"] += excess_sp
    direct_hlp_cap = max(0.0, cfg.max_hlp_reserve_weight - final["spot_perp_paper"] * internal_hlp_share)
    if final["hlp_savings_reserve"] > direct_hlp_cap:
        excess_hlp = final["hlp_savings_reserve"] - direct_hlp_cap
        final["hlp_savings_reserve"] = direct_hlp_cap
        final["tier0_lending_reserve"] += excess_hlp

    # Optional look-through master Tier-0 floor (when child sleeves already sweep >= 25% NAV to T+0 Tier-0)
    eff_min_master_tier0 = float(cfg.min_tier0_reserve_weight)
    if cfg.min_lookthrough_tier0_weight > 0.0:
        child_swept_t0_est = sum(
            max(0.0, final.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
            for sk in eligible_mn
        )
        eff_min_master_tier0 = max(
            0.0,
            min(cfg.min_tier0_reserve_weight, cfg.min_lookthrough_tier0_weight - child_swept_t0_est),
        )

    # Controlled HyperEVM Yield Stack (<= effective single-protocol/total cap) from idle treasury cash above eff_min_master_tier0
    if cfg.max_yield_stack_weight > 0.0:
        t0_info = sleeves.get("tier0_lending_reserve") or {}
        ys_healthy = bool(t0_info.get("yield_stack_healthy", False))
        ys_apr = as_float(t0_info.get("yield_stack_apr_pct"), 0.0)
        t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        eff_ys_cap_tr = _effective_yield_stack_cap(cfg, t0_info)
        if ys_healthy and ys_apr > max(cfg.yield_stack_min_apr_pct, t0_apr) and eff_ys_cap_tr > 0.0:
            idle_treasury = max(0.0, final["tier0_lending_reserve"] - eff_min_master_tier0)
            cur_ys_w = final.get("hyperevm_yield_stack", 0.0)
            ys_add = min(max(0.0, eff_ys_cap_tr - cur_ys_w), idle_treasury)
            if ys_add > 0.005 or (cur_ys_w > 0.0 and ys_add > 1e-6):
                final["tier0_lending_reserve"] -= ys_add
                final["hyperevm_yield_stack"] = cur_ys_w + ys_add

    # Pre-compute healthy protected floors across all active MN sleeves so floor enforcement never cannibalizes
    # another healthy floor-configured sleeve (fixes xsec_alpha & xs_funding_shock starvation to 1.0%).
    floor_specs: list[tuple[str, float, float]] = [
        (s_name, dynamic_adjusted_floors.get(s_name, s_fl), eq_m)
        for s_name, s_fl, eq_m in dynamic_floor_specs_base
    ]

    protected_floors: dict[str, float] = {
        s_name: s_fl for s_name, s_fl, eq_m in floor_specs if s_fl > 0.0 and _is_healthy_sleeve(s_name, eq_m)
    }
    if cfg.max_xs_cluster_weight > 0.0:
        xs_floor_keys = [k for k in protected_floors if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster"]
        xs_floor_sum = sum(protected_floors[k] for k in xs_floor_keys)
        if xs_floor_sum > cfg.max_xs_cluster_weight + 1e-9:
            xs_fl_scale = cfg.max_xs_cluster_weight / xs_floor_sum
            for k in xs_floor_keys:
                protected_floors[k] *= xs_fl_scale
            floor_specs = [
                (sn, protected_floors[sn] if sn in xs_floor_keys else sfl, eqm)
                for sn, sfl, eqm in floor_specs
            ]
    allow_hlp_floor_fallback = bool(
        cfg.enable_yield_stack_priority_sweep
        or cfg.min_xs_funding_shock_weight > 0.0
        or cfg.min_xs_session_vol_weight > 0.0
        or cfg.min_xs_clv_pressure_weight > 0.0
        or cfg.min_xs_funding_vr_weight > 0.0
        or cfg.min_xsec_alpha_weight > 0.0
    )
    for s_name, s_floor, _eq_m in floor_specs:
        if s_name not in protected_floors:
            continue
        if final.get(s_name, 0.0) < s_floor - 1e-6:
            need_s = s_floor - final.get(s_name, 0.0)
            take_t0 = min(need_s, max(0.0, final["tier0_lending_reserve"] - eff_min_master_tier0))
            final["tier0_lending_reserve"] -= take_t0
            final[s_name] = final.get(s_name, 0.0) + take_t0
            need_s -= take_t0
            if need_s > 1e-6:
                donors_mn = [
                    (
                        n,
                        max(
                            0.0,
                            final.get(n, 0.0)
                            - max(
                                0.0
                                if (
                                    cfg.enable_yield_stack_priority_sweep
                                    and (
                                        (
                                            int(as_float((sleeves.get(n) or {}).get("positions_count"), 0.0)) == 0
                                            and n in ("spot_perp_paper", "hip3_paper", "cross_dex_paper", "boros_paper")
                                        )
                                        or (
                                            n == "stat_arb_paper"
                                            and _is_flat_underwater_stat_arb(sleeves.get(n), cfg=cfg)
                                        )
                                    )
                                )
                                else 0.01,
                                protected_floors.get(n, 0.0),
                            ),
                        ),
                    )
                    for n in eligible_mn
                    if n != s_name
                ]
                donors_mn = [(n, avail_n) for n, avail_n in donors_mn if avail_n > 1e-6]
                donor_tot = sum(avail_n for _, avail_n in donors_mn)
                if donor_tot > 1e-6:
                    take_mn = min(need_s, donor_tot)
                    for n, avail_n in donors_mn:
                        cut = min(avail_n, take_mn * (avail_n / donor_tot))
                        final[n] -= cut
                        final[s_name] = final.get(s_name, 0.0) + cut
                        need_s -= cut
            locked_hlp_floor = max(0.0, float(locked_hlp_weight)) if hlp_lockup_active else 0.0
            if need_s > 1e-6 and allow_hlp_floor_fallback and final.get("hlp_savings_reserve", 0.0) > locked_hlp_floor + 1e-6:
                take_hlp = min(need_s, final["hlp_savings_reserve"] - locked_hlp_floor)
                final["hlp_savings_reserve"] -= take_hlp
                final[s_name] = final.get(s_name, 0.0) + take_hlp
                need_s -= take_hlp
            if need_s > 1e-6 and allow_hlp_floor_fallback and final.get("hyperevm_yield_stack", 0.0) > 1e-6:
                take_ys = min(need_s, final["hyperevm_yield_stack"])
                final["hyperevm_yield_stack"] -= take_ys
                final[s_name] = final.get(s_name, 0.0) + take_ys
                need_s -= take_ys

    # Dynamic idle-floor release reallocation: route unused weight from empty (<5% deployed, 0 positions)
    # floor-configured sleeves into active deployed carry/MN sleeves and yield-collateral reserves.
    if eff_dynamic_idle_floor_release and idle_released_sleeves:
        freed_total = 0.0
        for s_name in sorted(idle_released_sleeves):
            adj_fl = dynamic_adjusted_floors.get(s_name, 0.0)
            if final.get(s_name, 0.0) > adj_fl + 1e-6:
                freed_s = final[s_name] - adj_fl
                final[s_name] = adj_fl
                freed_total += freed_s
        if freed_total > 1e-6:
            idle_floor_reallocated_w = freed_total
            rem_freed = freed_total
            _carry_pref = {"spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper"}
            t0_info_rel = sleeves.get("tier0_lending_reserve") or {}
            t0_apr_rel = as_float(t0_info_rel.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
            active_recipients = [
                n
                for n in eligible_mn
                if n not in idle_released_sleeves
                and n not in cusum_scale_by_sleeve
                and (
                    as_int((sleeves.get(n) or {}).get("positions_count"), 0) > 0
                    or as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0) >= 0.05
                )
            ]
            active_recipients.sort(
                key=lambda n: (
                    min(1.0, max(0.20, as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0) * 1.35))
                    * max(0.0, estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_rel) - t0_apr_rel),
                    1 if n in _carry_pref else 0,
                    final.get(n, 0.0),
                ),
                reverse=True,
            )
            for n in active_recipients:
                if rem_freed <= 1e-6:
                    break
                cap_n = _sleeve_cap(n)
                dep_n = max(0.0, min(1.0, as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0)))
                if cfg.sweep_all_idle_cash and n in _carry_pref and dep_n < 0.35:
                    cap_n = min(cap_n, max(final.get(n, 0.0), cap_n * min(1.0, max(0.15, dep_n * 1.35))))
                room_n = max(0.0, cap_n - final.get(n, 0.0))
                if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster":
                    xs_tot = sum(
                        final.get(xk, 0.0)
                        for xk in eligible_mn
                        if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster"
                    )
                    room_n = min(room_n, max(0.0, cfg.max_xs_cluster_weight - xs_tot))
                if room_n > 1e-6:
                    add_n = min(rem_freed, room_n)
                    final[n] = final.get(n, 0.0) + add_n
                    rem_freed -= add_n
            if rem_freed > 1e-6 and cfg.max_yield_stack_weight > 0.0:
                eff_ys_cap_rel = _effective_yield_stack_cap(cfg, t0_info_rel)
                ys_apr_rel = as_float(t0_info_rel.get("yield_stack_apr_pct"), 0.0)
                if (
                    bool(t0_info_rel.get("yield_stack_healthy", False))
                    and ys_apr_rel > max(cfg.yield_stack_min_apr_pct, t0_apr_rel)
                    and eff_ys_cap_rel > 0.0
                ):
                    cur_ys_rel = final.get("hyperevm_yield_stack", 0.0)
                    ys_add_rel = min(rem_freed, max(0.0, eff_ys_cap_rel - cur_ys_rel))
                    if ys_add_rel > 1e-6:
                        final["hyperevm_yield_stack"] = cur_ys_rel + ys_add_rel
                        rem_freed -= ys_add_rel
            if rem_freed > 1e-6:
                final["tier0_lending_reserve"] += rem_freed

    # Recompute look-through master Tier-0 floor AFTER donor reallocations so trimming a child
    # sleeve that held swept Tier-0 cash cannot leave look-through Tier-0 below the floor.
    if cfg.min_lookthrough_tier0_weight > 0.0:
        for _ in range(3):
            child_swept_t0_post = sum(
                max(0.0, final.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
                for sk in eligible_mn
            )
            eff_min_master_tier0 = max(
                0.0,
                min(cfg.min_tier0_reserve_weight, cfg.min_lookthrough_tier0_weight - child_swept_t0_post),
            )
            shortfall_t0 = eff_min_master_tier0 - final.get("tier0_lending_reserve", 0.0)
            if shortfall_t0 <= 1e-6:
                break
            pulled_t0 = 0.0
            for passive_k in ("hyperevm_yield_stack", "hlp_savings_reserve"):
                if shortfall_t0 <= 1e-6:
                    break
                p_floor = max(0.0, float(locked_hlp_weight)) if (passive_k == "hlp_savings_reserve" and hlp_lockup_active) else 0.0
                avail_p = max(0.0, final.get(passive_k, 0.0) - p_floor)
                if avail_p > 1e-6:
                    take_p = min(shortfall_t0, avail_p)
                    final[passive_k] = final.get(passive_k, 0.0) - take_p
                    final["tier0_lending_reserve"] += take_p
                    shortfall_t0 -= take_p
                    pulled_t0 += take_p
            if shortfall_t0 > 1e-6 and eligible_mn:
                # Prefer trimming excess unprotected MN sleeves (lowest swept_share first so each unit maximizes look-through lift)
                mn_excess = [
                    (
                        n,
                        max(0.0, final.get(n, 0.0) - protected_floors.get(n, 0.0)),
                        max(0.0, min(1.0, as_float((sleeves.get(n) or {}).get("swept_share"), 0.0))),
                    )
                    for n in eligible_mn
                ]
                for n, avail_n, _sw in sorted(mn_excess, key=lambda x: x[2]):
                    if shortfall_t0 <= 1e-6:
                        break
                    if avail_n > 1e-6:
                        take_n = min(shortfall_t0, avail_n)
                        final[n] -= take_n
                        final["tier0_lending_reserve"] += take_n
                        shortfall_t0 -= take_n
                        pulled_t0 += take_n
            if shortfall_t0 > 1e-6 and protected_floors:
                prot_tot = sum(max(0.0, final.get(n, 0.0)) for n in protected_floors)
                if prot_tot > 1e-6:
                    take_pr = min(shortfall_t0, prot_tot)
                    for n in protected_floors:
                        cur_n = max(0.0, final.get(n, 0.0))
                        cut_n = min(cur_n, take_pr * (cur_n / prot_tot))
                        final[n] = cur_n - cut_n
                        final["tier0_lending_reserve"] += cut_n
                        shortfall_t0 -= cut_n
                        pulled_t0 += cut_n
            if pulled_t0 <= 1e-9:
                break

    # Enforce Tier-0 reserve ceiling (JIT Margin Sweep) when max_tier0_reserve_weight < 1.0
    eff_tier0_cap = max(eff_min_master_tier0, cfg.max_tier0_reserve_weight)
    if cfg.max_tier0_reserve_weight < 1.0 and final["tier0_lending_reserve"] > eff_tier0_cap + 1e-6:
        excess_t0 = final["tier0_lending_reserve"] - eff_tier0_cap
        final["tier0_lending_reserve"] = eff_tier0_cap
        t0_info_cap = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_cap = as_float(t0_info_cap.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        hlp_apr_cap = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
        hlp_inflow_cap = min(cfg.target_hlp_reserve_weight, direct_hlp_cap)
        hlp_room = max(0.0, hlp_inflow_cap - final["hlp_savings_reserve"])
        hlp_eligible_cap = (
            (not cfg.enable_dynamic_reserve_yield_floor or hlp_apr_cap >= t0_apr_cap - hlp_yield_floor_margin)
            and hlp_room > 1e-6
        )
        cur_ys = final.get("hyperevm_yield_stack", 0.0)
        eff_ys_cap_t0 = _effective_yield_stack_cap(cfg, t0_info_cap)
        ys_apr_cap, _ = _compute_yield_stack_blended_apr(cfg, t0_info_cap, max(eff_ys_cap_t0, cur_ys, 0.05))
        ys_beats_t0 = (not cfg.enable_dynamic_reserve_yield_floor) or (
            ys_apr_cap > max(cfg.yield_stack_min_apr_pct, t0_apr_cap)
        )
        ys_room = max(0.0, eff_ys_cap_t0 - cur_ys)
        ys_eligible_cap = (
            eff_ys_cap_t0 > 0.0
            and bool(t0_info_cap.get("yield_stack_healthy", False))
            and ys_beats_t0
            and ys_room > 1e-6
        )
        if cfg.enable_yield_stack_priority_sweep and ys_eligible_cap and ys_apr_cap > hlp_apr_cap and excess_t0 > 1e-6:
            add_ys = min(excess_t0, ys_room)
            final["hyperevm_yield_stack"] = cur_ys + add_ys
            excess_t0 -= add_ys
            if hlp_eligible_cap and excess_t0 > 1e-6:
                add_hlp = min(excess_t0, hlp_room)
                final["hlp_savings_reserve"] += add_hlp
                excess_t0 -= add_hlp
        elif hlp_eligible_cap and ys_eligible_cap and excess_t0 > 1e-6:
            hlp_tgt_w = max(1e-9, cfg.target_hlp_reserve_weight)
            ys_tgt_w = max(1e-9, eff_ys_cap_t0)
            tot_tgt_w = hlp_tgt_w + ys_tgt_w
            add_hlp = min(hlp_room, excess_t0 * (hlp_tgt_w / tot_tgt_w))
            add_ys = min(ys_room, excess_t0 * (ys_tgt_w / tot_tgt_w))
            rem_ex = max(0.0, excess_t0 - add_hlp - add_ys)
            if rem_ex > 1e-6:
                if add_hlp < hlp_room:
                    more_h = min(rem_ex, hlp_room - add_hlp)
                    add_hlp += more_h
                    rem_ex -= more_h
                if rem_ex > 1e-6 and add_ys < ys_room:
                    more_y = min(rem_ex, ys_room - add_ys)
                    add_ys += more_y
                    rem_ex -= more_y
            final["hlp_savings_reserve"] += add_hlp
            final["hyperevm_yield_stack"] = cur_ys + add_ys
            excess_t0 = rem_ex
        else:
            if hlp_eligible_cap and excess_t0 > 1e-6:
                add_hlp = min(excess_t0, hlp_room)
                final["hlp_savings_reserve"] += add_hlp
                excess_t0 -= add_hlp
            if ys_eligible_cap and excess_t0 > 1e-6:
                add_ys = min(excess_t0, ys_room)
                final["hyperevm_yield_stack"] = cur_ys + add_ys
                excess_t0 -= add_ys
        if excess_t0 > 1e-6 and eligible_mn:
            est_apr_by_mn = {
                k: estimate_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_cap)
                for k in eligible_mn
            }
            for n in sorted(eligible_mn, key=lambda k: (est_apr_by_mn[k], final.get(k, 0.0)), reverse=True):
                if excess_t0 <= 1e-6:
                    break
                if n in idle_released_sleeves or n in cusum_scale_by_sleeve:
                    continue
                if n not in _EVENT_ALPHA_SLEEVES and est_apr_by_mn[n] < t0_apr_cap:
                    continue
                cap_n = _sleeve_cap(n)
                room_n = max(0.0, cap_n - final[n])
                if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster":
                    xs_cur_tot = sum(
                        final.get(xk, 0.0)
                        for xk in eligible_mn
                        if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster"
                    )
                    room_n = min(room_n, max(0.0, cfg.max_xs_cluster_weight - xs_cur_tot))
                if room_n > 1e-6:
                    add_n = min(excess_t0, room_n)
                    final[n] += add_n
                    excess_t0 -= add_n
        if excess_t0 > 1e-6:
            final["tier0_lending_reserve"] += excess_t0

    if cfg.max_xs_cluster_weight > 0.0:
        xs_post_excess = _enforce_xs_cluster_cap_on_weights(
            final,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=shrunk_quality_scores,
        )
        if xs_post_excess > 1e-9:
            final["tier0_lending_reserve"] += xs_post_excess

    # Preserve HLP target cap under all paths; active 96h lockup is enforced on actual/planned execution weights.

    # Clean final sum == 1.0 (absorb rounding residual in tier0_lending_reserve unless that breaches min_tier0_reserve_weight)
    s_tot = sum(final.values()) or 1.0
    final = {k: round(v / s_tot, 4) for k, v in final.items()}
    if cfg.max_xs_cluster_weight > 0.0:
        xs_round_trim = _trim_rounded_xs_cluster_overflow(
            final,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=shrunk_quality_scores,
        )
        if xs_round_trim > 0.0:
            final["tier0_lending_reserve"] = round(final["tier0_lending_reserve"] + xs_round_trim, 4)
    diff = round(1.0 - sum(final.values()), 4)
    if diff != 0.0:
        cand_tier0 = round(final["tier0_lending_reserve"] + diff, 4)
        if cand_tier0 >= eff_min_master_tier0 - 1e-9 or not eligible_mn:
            final["tier0_lending_reserve"] = cand_tier0
        else:
            non_xs_mn = [
                n for n in eligible_mn if cfg.max_xs_cluster_weight <= 0.0 or SLEEVE_RISK_CLUSTERS.get(n) != "xs_momentum_cluster"
            ]
            fallback_pool = non_xs_mn if non_xs_mn else eligible_mn
            if diff < 0.0:
                rem_diff = -diff
                for pool in (fallback_pool, eligible_mn):
                    for cand_n in sorted(
                        pool,
                        key=lambda n: final.get(n, 0.0) - protected_floors.get(n, 0.0),
                        reverse=True,
                    ):
                        if rem_diff <= 1e-9:
                            break
                        hr_n = max(0.0, round(final.get(cand_n, 0.0) - protected_floors.get(cand_n, 0.0), 4))
                        if hr_n > 0.0:
                            cut_n = min(rem_diff, hr_n)
                            final[cand_n] = round(final.get(cand_n, 0.0) - cut_n, 4)
                            rem_diff = round(rem_diff - cut_n, 4)
                    if rem_diff <= 1e-9:
                        break
                if rem_diff > 1e-9:
                    largest_mn = max(fallback_pool, key=lambda n: final.get(n, 0.0))
                    final[largest_mn] = round(max(0.0, final[largest_mn] - rem_diff), 4)
            else:
                cap_pool = [n for n in fallback_pool if final.get(n, 0.0) + diff <= _sleeve_cap(n) + 1e-9]
                target_pool = cap_pool if cap_pool else fallback_pool
                largest_mn = max(target_pool, key=lambda n: final.get(n, 0.0))
                final[largest_mn] = round(max(0.0, final[largest_mn] + diff), 4)
    if protected_floors_out is not None:
        protected_floors_out.clear()
        protected_floors_out.update(
            {k: round(float(v), 6) for k, v in protected_floors.items() if float(v) > 0.0}
        )
    if idle_floor_release_telemetry_out is not None:
        idle_floor_release_telemetry_out.clear()
        idle_floor_release_telemetry_out.update(
            {
                "enabled": bool(eff_dynamic_idle_floor_release),
                "adjusted_floors": {
                    k: round(float(v), 6) for k, v in sorted(dynamic_adjusted_floors.items())
                },
                "released_total_weight": round(float(dynamic_released_total_w), 6),
                "released_by_sleeve": {
                    k: round(float(v), 6) for k, v in sorted(dynamic_released_by_sleeve.items())
                },
                "reallocated_weight": round(float(idle_floor_reallocated_w), 6),
            }
        )
    if cusum_decay_telemetry_out is not None:
        cusum_decay_telemetry_out.clear()
        cusum_decay_telemetry_out.update(
            {
                "enabled": bool(eff_cusum_alpha_brake),
                "braked_sleeves": sorted(cusum_scale_by_sleeve.keys()),
                "quarantined_sleeves": sorted(
                    k for k, st in cusum_states.items() if st.status == "quarantine"
                ),
                "warn_sleeves": sorted(
                    k for k, st in cusum_states.items() if st.status == "warn"
                ),
                "budget_scales": {
                    k: round(float(v), 6) for k, v in sorted(cusum_scale_by_sleeve.items())
                },
                "sleeves": {k: st.to_dict() for k, st in sorted(cusum_states.items())},
            }
        )
    return final


# --------------------------------------------------------------------------- Master Tick Engine


def _build_projection_caps(
    weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    cusum_budget_scales: dict[str, float] | None = None,
) -> dict[str, float]:
    """Build per-key upper weight caps for capped-simplex projection."""
    eff_gate = sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    non_sleeve_keys = {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
        "crisis_cta",
    }
    caps: dict[str, float] = {
        "crisis_cta": max(0.0, float(cfg.max_directional_weight)),
        "hyperevm_yield_stack": _effective_yield_stack_cap(cfg, sleeves.get("tier0_lending_reserve") or {}),
    }
    for k in weights:
        if k not in non_sleeve_keys:
            cap_k = _compute_sleeve_hard_cap(
                k,
                sleeves,
                cfg=cfg,
                internal_hlp_share=internal_hlp_share,
                sa_confirmed=sa_confirmed,
                ma_confirmed=ma_confirmed,
            )
            if cusum_budget_scales and k in cusum_budget_scales:
                cap_k *= max(0.0, min(1.0, as_float(cusum_budget_scales[k], 1.0)))
            caps[k] = cap_k
    if internal_hlp_share > 1e-6 and "spot_perp_paper" in weights:
        sp_hlp_cap = cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6)
        caps["spot_perp_paper"] = min(caps.get("spot_perp_paper", sp_hlp_cap), sp_hlp_cap)
    return caps


def _fee_period_key(ts_ms: int, mode: str) -> str:
    d = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if mode == "month":
        return f"{d.year}-{d.month:02d}"
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def _load_or_init_autopilot_state(state_path: Path, cfg: AutopilotConfig) -> dict[str, Any]:
    st = read_json_safe(state_path)
    if st is not None:
        st["starting_capital_usd"] = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if st["starting_capital_usd"] <= 0.0:
            st["starting_capital_usd"] = cfg.starting_capital_usd
        st["gross_equity_usd"] = as_float(st.get("gross_equity_usd"), st["starting_capital_usd"])
        st["net_equity_usd"] = as_float(st.get("net_equity_usd"), st["gross_equity_usd"])
        st["gross_share_price"] = as_float(st.get("gross_share_price"), 1.0)
        st["net_share_price"] = as_float(st.get("net_share_price"), 1.0)
        st["hwm_net_share_price"] = as_float(st.get("hwm_net_share_price"), 1.0)
        st["gross_return_pct"] = as_float(st.get("gross_return_pct"), 0.0)
        st["net_return_pct"] = as_float(st.get("net_return_pct"), 0.0)
        st["accrued_perf_fee_usd"] = as_float(st.get("accrued_perf_fee_usd"), 0.0)
        st["pre_perf_net_equity_usd"] = as_float(
            st.get("pre_perf_net_equity_usd"),
            st["net_equity_usd"] + st["accrued_perf_fee_usd"],
        )
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        lrm = max(as_int(st.get("last_rebalance_ms"), 0), as_int(st.get("last_rebalance_ts_ms"), 0))
        st["last_rebalance_ms"] = lrm
        st["last_rebalance_ts_ms"] = lrm
        st["hlp_last_deposit_ts_ms"] = as_int(st.get("hlp_last_deposit_ts_ms"), 0)
        raw_tranches = st.get("hlp_tranches")
        st["hlp_tranches"] = (
            [
                {"ts_ms": as_int(t.get("ts_ms"), 0), "amount_usd": round(as_float(t.get("amount_usd")), 4)}
                for t in raw_tranches
                if isinstance(t, dict) and as_int(t.get("ts_ms"), 0) > 0 and as_float(t.get("amount_usd")) > 1e-6
            ]
            if isinstance(raw_tranches, list)
            else []
        )
        st["cta_marks_ts_ms"] = as_int(st.get("cta_marks_ts_ms"), 0)
        st["cum_mgmt_fee_usd"] = as_float(st.get("cum_mgmt_fee_usd"), 0.0)
        st["cum_perf_fee_usd"] = as_float(st.get("cum_perf_fee_usd"), 0.0)
        st["cum_rebalance_cost_usd"] = as_float(st.get("cum_rebalance_cost_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), 0.0)
        st["cum_hlp_savings_yield_usd"] = as_float(st.get("cum_hlp_savings_yield_usd"), 0.0)
        st["cum_fee_accrual_rounding_usd"] = as_float(st.get("cum_fee_accrual_rounding_usd"), 0.0)
        st["tier0_lending_first_ts_ms"] = as_int(st.get("tier0_lending_first_ts_ms"), 0)
        st["rebalances_count"] = as_int(st.get("rebalances_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["nav_guard_deferred_hours"] = max(0.0, as_float(st.get("nav_guard_deferred_hours"), 0.0))
        st["cum_turnover_usd"] = as_float(st.get("cum_turnover_usd"), 0.0)
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        raw_alloc = st.get("sleeve_allocations_usd")
        st["sleeve_allocations_usd"] = (
            {str(k): max(0.0, as_float(v, 0.0)) for k, v in raw_alloc.items()} if isinstance(raw_alloc, dict) else {}
        )
        raw_last_eq = st.get("last_sleeve_equities")
        st["last_sleeve_equities"] = (
            {str(k): as_float(v, 0.0) for k, v in raw_last_eq.items()} if isinstance(raw_last_eq, dict) else {}
        )
        def _clean_finite_float_map(raw_m: object, *, positive_only: bool = False) -> dict[str, float]:
            if not isinstance(raw_m, dict):
                return {}
            out_m: dict[str, float] = {}
            for k, v in raw_m.items():
                fv = as_float(v, float("nan"))
                if math.isfinite(fv) and (not positive_only or fv > 0.0):
                    out_m[str(k)] = fv
            return out_m

        raw_cta = st.get("cta_state")
        if isinstance(raw_cta, dict):
            raw_cta["weights"] = _clean_finite_float_map(raw_cta.get("weights"))
            raw_cta["last_closes"] = _clean_finite_float_map(raw_cta.get("last_closes"), positive_only=True)
            if "short_troughs" in raw_cta:
                raw_cta["short_troughs"] = _clean_finite_float_map(raw_cta.get("short_troughs"), positive_only=True)
            if "long_peaks" in raw_cta:
                raw_cta["long_peaks"] = _clean_finite_float_map(raw_cta.get("long_peaks"), positive_only=True)
            if "positions_qty" in raw_cta:
                raw_cta["positions_qty"] = _clean_finite_float_map(raw_cta.get("positions_qty"))
            if "leg_opened_ms" in raw_cta:
                raw_lo = raw_cta.get("leg_opened_ms")
                raw_cta["leg_opened_ms"] = (
                    {str(k): as_int(v, 0) for k, v in raw_lo.items() if as_int(v, 0) > 0}
                    if isinstance(raw_lo, dict)
                    else {}
                )
            if "assets" in raw_cta:
                raw_assets = raw_cta.get("assets")
                if isinstance(raw_assets, dict):
                    clean_assets: dict[str, dict[str, Any]] = {}
                    for ak, av in raw_assets.items():
                        if not isinstance(av, dict):
                            continue
                        ad = dict(av)
                        for nf_k in ("last_close", "mark_px", "tsmom_signal", "tsmom_zscore", "ann_vol_pct", "weight", "target_weight"):
                            if nf_k in ad:
                                ad[nf_k] = as_float(ad.get(nf_k), 0.0)
                        for kk, vv in list(ad.items()):
                            if isinstance(vv, float) and not math.isfinite(vv):
                                ad[kk] = 0.0
                        clean_assets[str(ak)] = ad
                    raw_cta["assets"] = clean_assets
                else:
                    raw_cta["assets"] = {}
            raw_cta["cum_pnl_usd"] = as_float(raw_cta.get("cum_pnl_usd"), 0.0)
            raw_cta["cum_cost_usd"] = as_float(raw_cta.get("cum_cost_usd"), 0.0)
            if "gross_leverage" in raw_cta:
                raw_cta["gross_leverage"] = max(0.0, as_float(raw_cta.get("gross_leverage"), 0.0))
            if "net_exposure" in raw_cta:
                raw_cta["net_exposure"] = as_float(raw_cta.get("net_exposure"), 0.0)
        else:
            st["cta_state"] = {"weights": {}, "last_closes": {}, "cum_pnl_usd": 0.0, "cum_cost_usd": 0.0}
        if "target_weights" in st:
            st["target_weights"] = _clean_finite_float_map(st.get("target_weights"))
        if "actual_weights" in st:
            st["actual_weights"] = _clean_finite_float_map(st.get("actual_weights"))
        raw_scp = st.get("sleeve_cum_pnl_usd")
        st["sleeve_cum_pnl_usd"] = (
            {str(k): as_float(v, 0.0) for k, v in raw_scp.items()} if isinstance(raw_scp, dict) else {}
        )
        raw_rr = st.get("rebalance_reasons")
        st["rebalance_reasons"] = (
            {str(k): as_int(v, 0) for k, v in raw_rr.items()} if isinstance(raw_rr, dict) else {}
        )
        raw_skips = st.get("rebalance_skip_counts")
        st["rebalance_skip_counts"] = (
            {str(k): as_int(v, 0) for k, v in raw_skips.items()} if isinstance(raw_skips, dict) else {}
        )
        alloc = st.get("sleeve_allocations_usd")
        if (
            isinstance(alloc, dict)
            and "hlp_savings_reserve" in alloc
            and "tier0_lending_reserve" not in alloc
        ):
            old_hlp = max(0.0, as_float(alloc.get("hlp_savings_reserve")))
            tot = sum(max(0.0, as_float(v)) for v in alloc.values())
            if tot <= 0.0:
                tot = max(1.0, as_float(st.get("gross_equity_usd"), cfg.starting_capital_usd))
            hlp_cap_usd = round(tot * cfg.max_hlp_reserve_weight, 2)
            new_hlp = round(min(old_hlp, hlp_cap_usd), 2)
            new_tier0 = round(max(0.0, old_hlp - new_hlp), 2)
            alloc["hlp_savings_reserve"] = new_hlp
            alloc["tier0_lending_reserve"] = new_tier0
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "gross_equity_usd": cfg.starting_capital_usd,
        "net_equity_usd": cfg.starting_capital_usd,
        "gross_share_price": 1.0,
        "net_share_price": 1.0,
        "hwm_net_share_price": 1.0,
        "gross_return_pct": 0.0,
        "net_return_pct": 0.0,
        "cum_mgmt_fee_usd": 0.0,
        "cum_perf_fee_usd": 0.0,
        "cum_rebalance_cost_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "cum_hlp_savings_yield_usd": 0.0,
        "cum_fee_accrual_rounding_usd": 0.0,
        "tier0_lending_first_ts_ms": 0,
        "last_tick_ms": 0,
        "last_rebalance_ms": 0,
        "last_rebalance_ts_ms": 0,
        "hlp_last_deposit_ts_ms": 0,
        "hlp_tranches": [],
        "sleeve_allocations_usd": {},
        "last_sleeve_equities": {},
        "cta_state": {
            "weights": {},
            "last_closes": {},
            "cum_pnl_usd": 0.0,
            "cum_cost_usd": 0.0,
        },
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "sleeve_cum_pnl_usd": {},
        "rebalance_reasons": {},
        "rebalance_skip_counts": {},
        "cum_turnover_usd": 0.0,
    }


def _heal_legacy_single_period_perf_fee(
    state: dict[str, Any],
    *,
    ticks_path: Path,
    state_path: Path,
    cfg: AutopilotConfig,
) -> None:
    """One-time self-heal for persistent ``hl-data`` ledgers that accrued pre-PR37 intra-tick perf fees.

    If Autopilot uses quarterly/monthly crystallization, has not yet run this migration, and zero
    period boundaries have ever been crossed (all recorded ticks lie in one period, e.g. ``2026-Q4``,
    or no ticks exist yet while ``gross_share_price < 1.0`` and ``hwm_net_share_price <= 1.005``),
    any persisted ``cum_perf_fee_usd > 0`` / ratcheted ``hwm_net_share_price > 1.0`` came from legacy
    per-tick crystallization and is refunded into ``pre_perf_net_equity_usd`` / ``net_equity_usd``.
    """
    if state.get("perf_fee_migrated_v2"):
        return
    cryst_mode = str(cfg.perf_fee_crystallization or state.get("perf_fee_crystallization") or "quarter").lower()
    if cryst_mode not in ("quarter", "month"):
        state["perf_fee_migrated_v2"] = True
        return
    legacy_fee = max(0.0, as_float(state.get("cum_perf_fee_usd")))
    cur_hwm = as_float(state.get("hwm_net_share_price"), 1.0)
    if legacy_fee <= 0.0 and cur_hwm <= 1.0:
        state["perf_fee_migrated_v2"] = True
        return

    distinct_periods: set[str] = set()
    last_ms = as_int(state.get("last_tick_ms"), 0)
    if last_ms > 0:
        distinct_periods.add(_fee_period_key(last_ms, cryst_mode))
    ticks_df: pd.DataFrame | None = None
    if ticks_path.is_file():
        try:
            ticks_df = pd.read_parquet(ticks_path)
            ts_col = next((c for c in ("tick_ms", "ts_ms") if c in ticks_df.columns), None)
            if ts_col is not None:
                for raw_t in pd.to_numeric(ticks_df[ts_col], errors="coerce").dropna().tolist():
                    if int(raw_t) > 0:
                        distinct_periods.add(_fee_period_key(int(raw_t), cryst_mode))
        except Exception:
            ticks_df = None

    single_period_verified = (ticks_df is not None and len(distinct_periods) <= 1) or (
        ticks_df is None
        and len(distinct_periods) <= 1
        and as_float(state.get("gross_share_price"), 1.0) < 1.0
        and cur_hwm <= 1.005
    )
    if not single_period_verified:
        state["perf_fee_migrated_v2"] = True
        return

    start_cap_m = max(1.0, as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd))
    cur_accrued = max(0.0, as_float(state.get("accrued_perf_fee_usd")))
    cur_net = as_float(state.get("net_equity_usd"), start_cap_m)
    raw_pre_perf = as_float(state.get("pre_perf_net_equity_usd"), cur_net + cur_accrued)
    healed_pre_perf = round(raw_pre_perf + legacy_fee, 4)
    hurdle_px_heal = (
        max(1.0, as_float(state.get("hwm_hurdle_share_price"), 1.0))
        if cfg.perf_fee_hurdle_tier0
        else 1.0
    )
    healed_accrued = (
        round(max(0.0, (healed_pre_perf / start_cap_m - hurdle_px_heal) * start_cap_m * (cfg.perf_fee_pct / 100.0)), 4)
        if cfg.perf_fee_pct > 0
        else 0.0
    )
    healed_net = round(healed_pre_perf - healed_accrued, 2)
    healed_net_share = round(healed_net / start_cap_m, 6)

    state.update(
        {
            "cum_perf_fee_usd": 0.0,
            "hwm_net_share_price": 1.0,
            "hwm_hurdle_share_price": round(hurdle_px_heal, 6),
            "pre_perf_net_equity_usd": healed_pre_perf,
            "accrued_perf_fee_usd": healed_accrued,
            "net_equity_usd": healed_net,
            "net_share_price": healed_net_share,
            "net_return_pct": round((healed_net_share - 1.0) * 100.0, 4),
            "perf_fee_migrated_v2": True,
        }
    )
    if ticks_df is not None and not ticks_df.empty and legacy_fee > 0.0 and "net_equity_usd" in ticks_df.columns:
        try:
            fixed_df = ticks_df.copy()
            net_series = pd.to_numeric(fixed_df["net_equity_usd"], errors="coerce")
            eq_col_name = "equity_usd" if "equity_usd" in fixed_df.columns else ("gross_equity_usd" if "gross_equity_usd" in fixed_df.columns else None)
            eq_series = pd.to_numeric(fixed_df[eq_col_name], errors="coerce") if eq_col_name else net_series
            perf_rate = max(0.0, float(cfg.perf_fee_pct) / 100.0)
            if "perf_fee_usd" in fixed_df.columns:
                cum_deducted = pd.to_numeric(fixed_df["perf_fee_usd"], errors="coerce").fillna(0.0).clip(lower=0.0).cumsum()
                fixed_df["perf_fee_usd"] = 0.0
            else:
                fee_gap = (eq_series - net_series).clip(lower=0.0).fillna(0.0)
                run_max_eq = eq_series.cummax().fillna(start_cap_m)
                est_peak_fee = ((run_max_eq - start_cap_m + 0.01).clip(lower=0.0) * perf_rate).where(
                    run_max_eq > start_cap_m, 0.0
                )
                raw_ded = np.minimum(legacy_fee, np.minimum(fee_gap, est_peak_fee))
                cum_deducted = np.minimum(fee_gap, pd.Series(raw_ded, index=fixed_df.index, dtype=float).cummax())
            pre_perf_col = net_series + cum_deducted
            accrued_col = ((pre_perf_col - start_cap_m).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
            healed_col = (pre_perf_col - accrued_col).round(2)
            fixed_df["net_equity_usd"] = healed_col
            if "net_share_price" in fixed_df.columns:
                fixed_df["net_share_price"] = (healed_col / start_cap_m).round(6)
            if "net_return_pct" in fixed_df.columns:
                fixed_df["net_return_pct"] = ((healed_col / start_cap_m - 1.0) * 100.0).round(4)
            tmp_tp = ticks_path.with_name(f".{ticks_path.name}.{os.getpid()}.{time.time_ns()}.tmp.parquet")
            fixed_df.to_parquet(tmp_tp, index=False)
            tmp_tp.replace(ticks_path)
        except Exception as exc:
            # Intentional broad catch: best-effort legacy ticks migration (pandas/pyarrow errors) must not abort the tick.
            logger.warning("autopilot_ticks_perf_fee_heal_failed path=%s: %s", ticks_path, safe_exc_summary(exc))
    if state_path.is_file():
        write_json_atomic(state_path, state)


def run_autopilot_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    state_dir: Path | None = None,
    cfg: AutopilotConfig = AutopilotConfig(),
    now_ms: int | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    info_url: str = HL_INFO_URL,
    btc_dvol: float | None = None,
    enable_dynamic_idle_floor_release: bool | None = None,
    enable_cusum_alpha_brake: bool | None = None,
) -> dict[str, Any]:
    """Run one idempotent Neutral-Autopilot multi-strategy portfolio tick with deadband rebalancing."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_dir = state_dir or (data_root / "hl_autopilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    ticks_path = out_dir / "ticks.parquet"
    rebal_path = out_dir / "rebalances.parquet"

    state = _load_or_init_autopilot_state(state_path, cfg)
    _heal_legacy_single_period_perf_fee(state, ticks_path=ticks_path, state_path=state_path, cfg=cfg)
    if rebal_path.is_file() and (
        as_float(state.get("cum_turnover_usd")) <= 0.0
        or as_int(state.get("last_rebalance_ms"), 0) <= 0
        or (
            as_int(state.get("hlp_last_deposit_ts_ms"), 0) <= 0
            and as_float((state.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve")) > 1.0
        )
    ):
        try:
            _rdf = pd.read_parquet(rebal_path)
            if not _rdf.empty:
                _recs = _rdf.to_dict(orient="records")
                if as_float(state.get("cum_turnover_usd")) <= 0.0:
                    _t_sum = 0.0
                    for _rec in _recs:
                        _tu = _rec.get("turnover_usd")
                        if _tu is not None and math.isfinite(as_float(_tu, float("nan"))):
                            _t_sum += max(0.0, as_float(_tu))
                        else:
                            _t_sum += max(0.0, (as_float(_rec.get("turnover_pct")) / 100.0) * as_float(_rec.get("gross_equity_usd")))
                    if _t_sum > 0.0:
                        state["cum_turnover_usd"] = round(_t_sum, 2)
                if as_int(state.get("last_rebalance_ms"), 0) <= 0:
                    _ts_col = next((c for c in ("tick_ms", "ts_ms") if c in _rdf.columns), None)
                    if _ts_col is not None:
                        _max_reb_ts = as_int(pd.to_numeric(_rdf[_ts_col], errors="coerce").dropna().max(), 0)
                        if _max_reb_ts > 0:
                            state["last_rebalance_ms"] = _max_reb_ts
                            state["last_rebalance_ts_ms"] = _max_reb_ts
                if (
                    as_int(state.get("hlp_last_deposit_ts_ms"), 0) <= 0
                    and as_float((state.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve")) > 1.0
                ):
                    for _rec in reversed(_recs):
                        _rts = as_int(_rec.get("tick_ms", _rec.get("ts_ms")), 0)
                        _bw_raw = _rec.get("before_weights_json")
                        _aw_raw = _rec.get("after_weights_json")
                        if _rts <= 0 or not isinstance(_bw_raw, str) or not isinstance(_aw_raw, str):
                            continue
                        try:
                            _bw_obj = json.loads(_bw_raw)
                            _aw_obj = json.loads(_aw_raw)
                        except (TypeError, ValueError) as exc:
                            logger.warning(
                                "autopilot_rebalance_weights_json_invalid tick_ms=%d: %s",
                                _rts,
                                safe_exc_summary(exc),
                            )
                            continue
                        if isinstance(_bw_obj, dict) and isinstance(_aw_obj, dict):
                            _hlp_delta = as_float(_aw_obj.get("hlp_savings_reserve")) - as_float(_bw_obj.get("hlp_savings_reserve"))
                            if _hlp_delta >= cfg.hlp_deposit_min_delta_weight:
                                state["hlp_last_deposit_ts_ms"] = _rts
                                break
        except Exception as exc:
            # Intentional broad catch: best-effort legacy state backfill (pandas/pyarrow errors) must not abort the tick.
            logger.warning("autopilot_rebalance_state_backfill_failed path=%s: %s", rebal_path, safe_exc_summary(exc))
    last_ms = as_int(state.get("last_tick_ms"), 0)
    if last_ms <= 0:
        state["sleeve_pnl_backfill_v1"] = True
        state["sleeve_pnl_backfill_v2"] = True
        state["sleeve_pnl_backfill_v3"] = True
    elif not state.get("sleeve_pnl_backfill_v3"):
        try:
            from hl_quant.hl_telemetry_diagnostics import (
                _detect_day0_bootstrap_cost_usd,
                _reconstruct_historical_sleeve_pnl,
                _reconstruct_legacy_null_weight_attribution,
            )

            _reb_df = pd.read_parquet(rebal_path) if rebal_path.is_file() else None
            _ap_ticks_df = pd.read_parquet(ticks_path) if ticks_path.is_file() else None
            _sc_bf = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)
            if as_float(state.get("bootstrap_cost_usd")) <= 0.0 and _ap_ticks_df is not None and not _ap_ticks_df.empty:
                _det_boot = _detect_day0_bootstrap_cost_usd(_ap_ticks_df, _reb_df, starting_capital_usd=_sc_bf)
                if _det_boot > 0.0:
                    state["bootstrap_cost_usd"] = round(_det_boot, 4)

            _gross_eq_bf = as_float(state.get("gross_equity_usd"), as_float(state.get("equity_usd"), _sc_bf))
            _reb_cost_col = (
                "cost_usd"
                if (_reb_df is not None and not _reb_df.empty and "cost_usd" in _reb_df.columns)
                else (
                    "rebalance_cost_usd"
                    if (_reb_df is not None and not _reb_df.empty and "rebalance_cost_usd" in _reb_df.columns)
                    else None
                )
            )
            _rebal_sum_bf = (
                float(_reb_df[_reb_cost_col].fillna(0.0).abs().sum())
                if (_reb_df is not None and _reb_cost_col is not None)
                else 0.0
            )
            _ap_cum_reb_bf = as_float(state.get("cum_rebalance_cost_usd"))
            _boot_bf = as_float(state.get("bootstrap_cost_usd"))
            if _boot_bf > 0.0 and _ap_cum_reb_bf <= _rebal_sum_bf + _boot_bf * 0.5:
                _eff_reb_bf = max(_ap_cum_reb_bf, _rebal_sum_bf) + _boot_bf
            else:
                _eff_reb_bf = max(_ap_cum_reb_bf, _rebal_sum_bf + _boot_bf)
            _target_gross_sleeve = (_gross_eq_bf - _sc_bf) + _eff_reb_bf

            _cur_spnl = dict(state.get("sleeve_cum_pnl_usd") or {})
            if not state.get("sleeve_pnl_backfill_v2"):
                _hist_pnl = _reconstruct_historical_sleeve_pnl(data_root, state, _reb_df)
                if not state.get("sleeve_pnl_backfill_v1"):
                    for _sk, _sv in _hist_pnl.items():
                        if abs(as_float(_cur_spnl.get(_sk))) < 1e-6 and abs(_sv) >= 1e-6:
                            _cur_spnl[_sk] = round(_sv, 4)
                if _hist_pnl:
                    _merged_spnl = dict(_cur_spnl)
                    for _sk, _sv in _hist_pnl.items():
                        if _sk in _merged_spnl or abs(_sv) >= 0.01:
                            _merged_spnl[_sk] = round(_sv, 4)
                    _cur_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _cur_spnl.values()))
                    _rec_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _merged_spnl.values()))
                    if _rec_gap + 1e-6 < _cur_gap:
                        _cur_spnl = _merged_spnl

            # One-time honest migration for legacy states with early null-weight rebalances:
            # freeze the unlogged pre-schema external-sleeve remainder once instead of extrapolating
            # post-upgrade weights backward across 8+ unlogged rebalances.
            _cur_gap_v3 = abs(_target_gross_sleeve - sum(as_float(v) for v in _cur_spnl.values()))
            if _cur_gap_v3 > 0.50:
                _legacy_v3 = _reconstruct_legacy_null_weight_attribution(
                    data_root,
                    state,
                    _reb_df,
                    target_gross_sleeve_usd=_target_gross_sleeve,
                )
                if _legacy_v3:
                    _v3_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _legacy_v3.values()))
                    if _v3_gap + 1e-6 < _cur_gap_v3:
                        _cur_spnl = {
                            _sk: round(as_float(_legacy_v3.get(_sk), 0.0), 4)
                            for _sk in (set(_cur_spnl) | set(_legacy_v3))
                        }

            state["sleeve_cum_pnl_usd"] = _cur_spnl
            state["sleeve_pnl_backfill_v1"] = True
            state["sleeve_pnl_backfill_v2"] = True
            state["sleeve_pnl_backfill_v3"] = True
        except Exception as exc:
            # Intentional broad catch: best-effort sleeve PnL backfill across telemetry helpers must not abort the tick.
            logger.warning("autopilot_sleeve_pnl_backfill_failed: %s", safe_exc_summary(exc))
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if last_ms > 0 and (
        ts_ms < last_ms
        or (cfg.min_tick_spacing_min > 0 and (ts_ms - last_ms) < cfg.min_tick_spacing_min * 60_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    if (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    if cfg.default_tier0_lending_apr_pct == 5.0 and cfg.tier0_lending_min_tvl_usd == 1_000_000.0:
        sleeves = collect_desk_sleeve_metrics(data_root, default_hlp_apr_pct=cfg.default_hlp_apr_pct)
        if cfg.default_hlp_apr_pct == 0.0 and not (data_root / "hl_hyperevm_yield_stack" / "snapshot.json").is_file():
            if "tier0_lending_reserve" in sleeves:
                sleeves["tier0_lending_reserve"]["apr_pct"] = 0.0
    else:
        sleeves = collect_desk_sleeve_metrics(
            data_root,
            default_hlp_apr_pct=cfg.default_hlp_apr_pct,
            default_tier0_lending_apr_pct=cfg.default_tier0_lending_apr_pct,
            tier0_lending_min_tvl_usd=cfg.tier0_lending_min_tvl_usd,
        )

    if cfg.enforce_readiness_caps:
        try:
            from hl_quant import hl_analytics_risk as _ar

            analytics_payload = _ar.build_desk_analytics_payload(data_root)
            _id_to_sleeve = {
                "spot_perp": "spot_perp_paper",
                "cross_dex": "cross_dex_paper",
                "cex_dex_paper": "cex_dex_paper",
                "stat_arb_paper": "stat_arb_paper",
                "hip3_paper": "hip3_paper",
                "boros_paper": "boros_paper",
                "micro_alpha_paper": "micro_alpha_paper",
                "xsec_alpha_paper": "xsec_alpha_paper",
                "xs_funding_shock_paper": "xs_funding_shock_paper",
                "xs_session_vol_paper": "xs_session_vol_paper",
                "xs_clv_pressure_paper": "xs_clv_pressure_paper",
                "xs_funding_vr_paper": "xs_funding_vr_paper",
                "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
                "metamodel": "metamodel_paper",
            }
            for s_row in (
                analytics_payload.get("leaderboard")
                or analytics_payload.get("strategy_readiness")
                or analytics_payload.get("strategies")
                or []
            ):
                if not isinstance(s_row, dict):
                    continue
                sl_name = _id_to_sleeve.get(str(s_row.get("id") or ""))
                rd = s_row.get("readiness") if isinstance(s_row.get("readiness"), dict) else s_row
                if sl_name and sl_name in sleeves and isinstance(rd, dict):
                    if rd.get("recommended_cap_weight_pct") is not None:
                        sleeves[sl_name]["readiness_cap_weight"] = max(
                            0.0, as_float(rd["recommended_cap_weight_pct"], 0.0) / 100.0
                        )
                    if rd.get("tier") is not None:
                        sleeves[sl_name]["readiness_tier"] = str(rd["tier"])
                    if s_row.get("days_tracked") is not None:
                        sleeves[sl_name]["days_tracked"] = max(
                            int(as_float(sleeves[sl_name].get("days_tracked"), 0.0)),
                            int(as_float(s_row.get("days_tracked"), 0.0)),
                        )
        except Exception as exc:
            # Intentional broad catch: best-effort readiness overlay from the analytics builder must not abort the tick.
            logger.warning("autopilot_readiness_overlay_failed: %s", safe_exc_summary(exc))

    own_client = client is None and daily_closes is None
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    live_marks: dict[str, float] = {}
    try:
        if daily_closes is None:
            assert http_client is not None
            # Fetch >=370 completed UTC days so `hl_benchmarks/daily_closes.json` covers full YTD & 1Y,
            # while CTA TSMOM slices the trailing 60 completed daily closes below.
            cta_coins: list[str] = list(cfg.cta_universe or CTA_UNIVERSE)
            if cfg.enable_cta_hip3_equities and cfg.cta_hip3_equity_symbols:
                h3_snap = (
                    read_json_safe(data_root / "hl_hip3_arb" / "snapshot.json")
                    or read_json_safe(data_root / "hl_hip3" / "snapshot.json")
                    or {}
                )
                h3_opps = (
                    (h3_snap.get("cross_builder_opps") or h3_snap.get("opportunities"))
                    if isinstance(h3_snap, dict)
                    else None
                )
                want_eq = {s.upper() for s in cfg.cta_hip3_equity_symbols}
                found_eq: set[str] = set()
                if isinstance(h3_opps, list):
                    for o in h3_opps:
                        if not isinstance(o, dict):
                            continue
                        bs = str(o.get("base_symbol") or "").upper()
                        ss = str(o.get("short_symbol") or "")
                        if bs in want_eq and ss and ss not in cta_coins:
                            cta_coins.append(ss)
                            found_eq.add(bs)
                missing_eq = want_eq - found_eq
                if missing_eq and isinstance(h3_snap, dict):
                    top_tradfi = h3_snap.get("top_tradfi_markets")
                    if isinstance(top_tradfi, list):
                        for m in top_tradfi:
                            if not isinstance(m, dict):
                                continue
                            bs = str(m.get("base_symbol") or "").upper()
                            fs = str(m.get("full_symbol") or "")
                            if bs in missing_eq and fs and fs not in cta_coins:
                                cta_coins.append(fs)
                                missing_eq.discard(bs)
            dated_bars = fetch_hypercore_daily_closes_with_dates(
                http_client, tuple(cta_coins), lookback_days=370, now_ms=ts_ms, info_url=info_url
            )
            if dated_bars:
                bench_path = data_root / "hl_benchmarks" / "daily_closes.json"
                existing_bench_doc = read_json_safe(bench_path) or {}
                existing_benchmarks = (
                    existing_bench_doc.get("benchmarks")
                    if isinstance(existing_bench_doc.get("benchmarks"), dict)
                    else {}
                )
                merged_benchmarks = {**existing_benchmarks, **dated_bars}
                write_json_atomic(
                    bench_path,
                    {"updated_at_utc": obs_utc, "benchmarks": merged_benchmarks},
                )
            closes_map = {c: [float(p["close"]) for p in pts[-75:]] for c, pts in dated_bars.items() if pts}
            builder_dexes = sorted({c.split(":", 1)[0] for c in cta_coins if ":" in c})
            try:
                m_resp = _post_info_with_retry(http_client, info_url, {"type": "allMids"})
                if m_resp is not None and m_resp.status_code == 200 and isinstance(m_resp.json(), dict):
                    for k, v in m_resp.json().items():
                        px = as_float(v)
                        if px > 0:
                            live_marks[str(k)] = px
                for bdex in builder_dexes:
                    b_resp = _post_info_with_retry(http_client, info_url, {"type": "allMids", "dex": bdex})
                    if b_resp is not None and b_resp.status_code == 200 and isinstance(b_resp.json(), dict):
                        for k, v in b_resp.json().items():
                            px = as_float(v)
                            if px > 0:
                                live_marks[str(k)] = px
            except Exception as exc:
                # Intentional broad catch: best-effort paper-tick enrichment; an injected httpx client/transport may raise anything.
                logger.warning("autopilot_live_marks_fetch_failed: %s", safe_exc_summary(exc))
            # Fetch live HyperCore + HIP-3 builder perp funding rates so CTA shorts/longs accrue exact signed funding
            live_funding_map: dict[str, float] = {}
            try:
                mc_resp = _post_info_with_retry(http_client, info_url, {"type": "metaAndAssetCtxs"})
                if mc_resp is not None and mc_resp.status_code == 200:
                    mc_body = mc_resp.json()
                    if isinstance(mc_body, list) and len(mc_body) >= 2 and isinstance(mc_body[0], dict) and isinstance(mc_body[1], list):
                        for u_item, ctx_item in zip(mc_body[0].get("universe") or [], mc_body[1], strict=False):
                            if isinstance(u_item, dict) and isinstance(ctx_item, dict):
                                cname = str(u_item.get("name") or "").strip().upper()
                                f_hr = as_float(ctx_item.get("funding"), float("nan"))
                                if cname and math.isfinite(f_hr):
                                    live_funding_map[cname] = f_hr * HOURS_PER_YEAR * 100.0
                for bdex in builder_dexes:
                    bmc_resp = _post_info_with_retry(http_client, info_url, {"type": "metaAndAssetCtxs", "dex": bdex})
                    if bmc_resp is not None and bmc_resp.status_code == 200:
                        bmc_body = bmc_resp.json()
                        if isinstance(bmc_body, list) and len(bmc_body) >= 2 and isinstance(bmc_body[0], dict) and isinstance(bmc_body[1], list):
                            for u_item, ctx_item in zip(bmc_body[0].get("universe") or [], bmc_body[1], strict=False):
                                if isinstance(u_item, dict) and isinstance(ctx_item, dict):
                                    raw_cname = str(u_item.get("name") or "").strip()
                                    f_hr = as_float(ctx_item.get("funding"), float("nan"))
                                    if raw_cname and math.isfinite(f_hr):
                                        f_apr = f_hr * HOURS_PER_YEAR * 100.0
                                        full_cname = raw_cname if ":" in raw_cname else f"{bdex}:{raw_cname}"
                                        live_funding_map[full_cname] = f_apr
                                        base_part = full_cname.split(":", 1)[-1].upper()
                                        live_funding_map[f"{bdex.lower()}:{base_part}"] = f_apr
            except Exception as exc:
                # Intentional broad catch: best-effort paper-tick enrichment; an injected httpx client/transport may raise anything.
                logger.warning("autopilot_live_funding_fetch_failed: %s", safe_exc_summary(exc))
        else:
            closes_map = dict(daily_closes)
            live_funding_map = {}
    finally:
        if own_client and http_client is not None:
            http_client.close()

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prior_deferred_hours = max(0.0, as_float(state.get("nav_guard_deferred_hours")))
    dt_hours = max(0.0, min(cfg.max_accrual_hours, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    # Time-based accruals (HLP reserve yield, CTA perp carry, mgmt fee) skipped by a NAV-guard clamp
    # are carried forward and applied on the next accepted tick instead of being lost.
    accrual_hours = min(cfg.max_accrual_hours, dt_hours + prior_deferred_hours)
    prev_gross = as_float(state.get("gross_equity_usd"), cfg.starting_capital_usd)
    prev_net = as_float(state.get("net_equity_usd"), cfg.starting_capital_usd)
    start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)

    from hl_quant.hl_circuit_breaker import is_entries_halted
    from hl_quant.hl_portfolio_netting import (
        build_autopilot_netting_snapshot,
        compute_rebalance_flow_netting,
    )

    cb_halted, cb_halt_reason = is_entries_halted(data_root, now_ms=ts_ms)

    # 1. Update Crisis-Alpha CTA sleeve MTM & target weights
    raw_cta_st = state.get("cta_state")
    cta_state = dict(raw_cta_st) if isinstance(raw_cta_st, dict) else {}
    raw_cta_w = cta_state.get("weights")
    prev_cta_w: dict[str, float] = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_cta_w.items()
            if math.isfinite(as_float(v, float("nan")))
        }
        if isinstance(raw_cta_w, dict)
        else {}
    )
    raw_cta_px = cta_state.get("last_closes")
    prev_cta_px: dict[str, float] = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_cta_px.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_cta_px, dict)
        else {}
    )
    cta_state["weights"] = prev_cta_w
    cta_state["last_closes"] = prev_cta_px
    raw_prev_qty = cta_state.get("positions_qty")
    prev_cta_qty: dict[str, float] = (
        {str(k): as_float(v) for k, v in raw_prev_qty.items()} if isinstance(raw_prev_qty, dict) else {}
    )
    alloc_map_prev = state.get("sleeve_allocations_usd")
    cta_alloc_prev = max(0.0, as_float((alloc_map_prev if isinstance(alloc_map_prev, dict) else {}).get("crisis_cta")))

    # Mark with the live mid; if it is unavailable this tick, hold the previous mark (zero return)
    # instead of falling back to a daily close that differs from the live mark the last tick used
    # (which booked a phantom PnL that reversed on the next tick).
    offline_closes = daily_closes is not None
    cta_mark_map: dict[str, float] = {}
    for c, vals in closes_map.items():
        if not vals:
            continue
        raw_last = as_float(vals[-1], 0.0)
        cand_px = (
            raw_last
            if offline_closes  # explicit closes supplied (simulation / backfill): mark with them
            else (as_float(live_marks.get(c)) or (as_float(prev_cta_px.get(c)) if as_float(prev_cta_px.get(c)) > 0 else raw_last))
        )
        if math.isfinite(cand_px) and cand_px > 0.0:
            cta_mark_map[c] = cand_px
    for coin in set(prev_cta_w) | set(prev_cta_qty):
        if coin not in cta_mark_map:
            px_live = as_float(live_marks.get(coin)) or as_float(prev_cta_px.get(coin))
            if px_live > 0:
                cta_mark_map[coin] = float(px_live)

    cta_tick_ret = 0.0
    cta_px_pnl_usd = 0.0
    eff_prev_cta_qty: dict[str, float] = {}
    drifted_cta_w: dict[str, float] = {}
    if prev_ms > 0 and (prev_cta_w or prev_cta_qty):
        for coin in sorted(set(prev_cta_w) | set(prev_cta_qty)):
            p0 = as_float(prev_cta_px.get(coin))
            p1 = as_float(cta_mark_map.get(coin)) or p0
            if coin in prev_cta_qty:
                q_c = prev_cta_qty[coin]
            elif cta_alloc_prev > 0 and p0 > 0:
                q_c = (cta_alloc_prev * as_float(prev_cta_w.get(coin))) / p0
            else:
                q_c = 0.0
            eff_prev_cta_qty[coin] = q_c
            if cta_alloc_prev > 0 and p1 > 0 and p0 > 0:
                cta_px_pnl_usd += q_c * (p1 - p0)
        if cta_alloc_prev > 0:
            cta_tick_ret = cta_px_pnl_usd / cta_alloc_prev
            cta_mtm_val = max(cta_alloc_prev + cta_px_pnl_usd, 1e-9)
            for coin, q_c in eff_prev_cta_qty.items():
                p1 = as_float(cta_mark_map.get(coin)) or as_float(prev_cta_px.get(coin))
                if abs(q_c) > 1e-12 and p1 > 0:
                    drifted_cta_w[coin] = (q_c * p1) / cta_mtm_val
        else:
            for coin, w in prev_cta_w.items():
                p1 = as_float(cta_mark_map.get(coin), 0.0)
                p0 = as_float(prev_cta_px.get(coin))
                if p1 > 0 and p0 > 0:
                    cta_tick_ret += as_float(w, 0.0) * ((p1 - p0) / p0)

    cta_prev_ref = drifted_cta_w if (prev_ms > 0 and drifted_cta_w) else prev_cta_w
    cta_funding_map = {**_load_local_funding_apr_map(data_root), **live_funding_map}
    raw_short_troughs = cta_state.get("short_troughs")
    prev_short_troughs = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_short_troughs.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_short_troughs, dict)
        else {}
    )
    raw_long_peaks = cta_state.get("long_peaks")
    prev_long_peaks = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_long_peaks.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_long_peaks, dict)
        else {}
    )
    cta_snap = compute_crisis_cta_weights(
        closes_map,
        prev_weights=cta_prev_ref,
        cfg=cfg,
        funding_apr_by_coin=cta_funding_map,
        live_marks=live_marks,
        short_troughs=prev_short_troughs,
        long_peaks=prev_long_peaks,
    )
    if cb_halted:
        clamped_w: dict[str, float] = {}
        unchanged_cb = set(cta_snap.get("unchanged_coins") or [])
        for coin in sorted(set(cta_snap["weights"]) | set(cta_prev_ref)):
            pw = as_float(cta_prev_ref.get(coin), 0.0)
            tw = as_float(cta_snap["weights"].get(coin), 0.0)
            if abs(pw) <= 1e-12:
                nw = 0.0
            elif pw * tw < 0.0:
                nw = 0.0
            elif abs(tw) > abs(pw):
                nw = pw
                unchanged_cb.add(coin)
            else:
                nw = tw
            if abs(nw) > 1e-12:
                clamped_w[coin] = round(nw, 6)
        cta_snap["weights"] = clamped_w
        cb_per_coin_turn = {
            c: round(abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)), 6)
            for c in set(clamped_w) | set(cta_prev_ref)
            if abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)) > 1e-9
        }
        cta_snap["per_coin_turnover"] = cb_per_coin_turn
        cta_snap["turnover"] = round(sum(cb_per_coin_turn.values()), 6)
        cta_snap["gross_leverage"] = round(sum(abs(v) for v in clamped_w.values()), 6)
        cta_snap["net_exposure"] = round(sum(clamped_w.values()), 6)
        cta_snap["unchanged_coins"] = sorted(unchanged_cb)
    per_coin_turn_map = cta_snap.get("per_coin_turnover")
    if cfg.use_sleeve_maker_rebalance_costs and isinstance(per_coin_turn_map, dict) and per_coin_turn_map:
        cta_turnover_cost_ret = 0.0
        for c_turn, dw_turn in per_coin_turn_map.items():
            is_gm = ":" in str(c_turn) and str(c_turn) not in CTA_HIP3_STANDARD_FEE_COINS
            bps_c = float(cfg.cta_hip3_growth_turnover_cost_bps) if is_gm else float(cfg.cta_turnover_cost_bps)
            cta_turnover_cost_ret += max(0.0, as_float(dw_turn)) * (bps_c / 1e4)
    else:
        cta_turnover_cost_ret = cta_snap["turnover"] * (cfg.cta_turnover_cost_bps / 1e4)
    # Signed perp carry on the exposure held over the elapsed interval:
    # on Hyperliquid, a long (w > 0) pays positive funding (+w * apr), while a short (w < 0) receives
    # positive funding (+w * apr < 0 cost = positive carry). Fall back to conservative gross cost only
    # when live funding is unavailable for that coin.
    signed_prev_w: dict[str, float] = {}
    if eff_prev_cta_qty and cta_alloc_prev > 0:
        for c, q in eff_prev_cta_qty.items():
            signed_prev_w[c] = (q * as_float(prev_cta_px.get(c))) / cta_alloc_prev
    else:
        for c, w in prev_cta_w.items():
            signed_prev_w[c] = as_float(w, 0.0)
    cta_funding_ret = 0.0
    for c, sw in signed_prev_w.items():
        if abs(sw) <= 1e-12:
            continue
        base_c = c.split(":", 1)[-1].upper()
        if ":" in c:
            dex_pref = c.split(":", 1)[0].lower()
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(f"{dex_pref}:{base_c}"))
        else:
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(base_c))
        if f_apr_found is not None:
            cta_funding_ret += sw * (as_float(f_apr_found, 0.0) / 100.0 / HOURS_PER_YEAR) * accrual_hours
        else:
            cta_funding_ret += abs(sw) * (cfg.cta_funding_cost_apr_pct / 100.0 / HOURS_PER_YEAR) * accrual_hours
    cta_cost_ret = cta_turnover_cost_ret + cta_funding_ret
    tier0_apr_cta = as_float(
        (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
        cfg.default_tier0_lending_apr_pct,
    )
    cta_collateral_yield_ret = 0.0
    cta_idle_share_live = 0.0
    if cfg.enable_cta_collateral_yield:
        cta_gross_lev_prev = sum(abs(sw) for sw in signed_prev_w.values())
        cta_margin_used = cta_gross_lev_prev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_idle_share_live = max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used))
        if accrual_hours > 0.0 and tier0_apr_cta > 0.0:
            cta_collateral_yield_ret = cta_idle_share_live * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
    cta_hist_raw = cta_state.get("return_history")
    cta_hist_rets: list[float] = []
    cta_hist_dts: list[float] = []
    if isinstance(cta_hist_raw, list):
        for rec in cta_hist_raw:
            if not isinstance(rec, dict):
                continue
            r_v = as_float(rec.get("ret"), float("nan"))
            dt_v = as_float(rec.get("dt_h"), float("nan"))
            if math.isfinite(r_v) and math.isfinite(dt_v) and dt_v > 0.0:
                cta_hist_rets.append(r_v)
                cta_hist_dts.append(dt_v)
    eff_btc_dvol = btc_dvol
    if cfg.enable_cta_regime_gate and eff_btc_dvol is None:
        mm_sum = read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json") or {}
        raw_dvol = mm_sum.get("btc_dvol")
        if raw_dvol is None:
            xs_sv_st = read_json_safe(data_root / "hl_xs_session_vol_paper" / "state.json") or {}
            raw_dvol = xs_sv_st.get("btc_dvol") or xs_sv_st.get("last_btc_dvol")
        if raw_dvol is None and daily_closes is None:
            try:
                from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

                raw_dvol = fetch_deribit_btc_dvol(timeout_s=3.0)
            except Exception:
                raw_dvol = None
        if raw_dvol is not None:
            cand_dv = as_float(raw_dvol, float("nan"))
            if math.isfinite(cand_dv) and cand_dv > 0.0:
                eff_btc_dvol = cand_dv
    cta_regime_active = _is_cta_regime_active(closes_map, cfg=cfg, btc_dvol=eff_btc_dvol)
    cta_active_tick = any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values()) and cta_regime_active
    sleeves["crisis_cta"] = {
        "active": cta_active_tick,
        "idle_collateral_swept_share": round(cta_idle_share_live, 4),
        "returns": cta_hist_rets,
        "returns_dt_hours": cta_hist_dts,
    }
    cta_net_ret = cta_tick_ret - cta_cost_ret + cta_collateral_yield_ret
    new_last_closes = dict(cta_mark_map)
    for coin, w in prev_cta_w.items():
        if abs(as_float(w, 0.0)) > 1e-9 and coin not in new_last_closes:
            preserved_px = as_float(live_marks.get(coin)) or as_float(prev_cta_px.get(coin))
            if preserved_px > 0:
                new_last_closes[coin] = preserved_px
    for coin, a_det in cta_snap["assets"].items():
        sig_close = as_float(a_det.get("last_close")) or as_float(prev_cta_px.get(coin)) or as_float(new_last_closes.get(coin))
        if as_float(a_det.get("last_close")) <= 0 and sig_close > 0:
            a_det["last_close"] = round(sig_close, 6)
        mark_val = as_float(cta_mark_map.get(coin)) or as_float(new_last_closes.get(coin)) or sig_close
        a_det["mark_px"] = round(mark_val, 6)

    # 2. Compute target master weights (hedge-gate HLP cap > unhedged_hlp_reserve_cap via hl_hlp_hedge/snapshot.json)
    eff_max_hlp_weight = cfg.max_hlp_reserve_weight
    if eff_max_hlp_weight > cfg.unhedged_hlp_reserve_cap:
        hlp_hedge_snap = read_json_safe(data_root / "hl_hlp_hedge" / "snapshot.json")
        nd_raw = (
            hlp_hedge_snap.get("hlp_net_directional_pct", hlp_hedge_snap.get("net_delta_pct"))
            if isinstance(hlp_hedge_snap, dict)
            else None
        )
        if nd_raw is None or abs(as_float(nd_raw, 999.0)) > 5.0:
            eff_max_hlp_weight = cfg.unhedged_hlp_reserve_cap
    eff_cfg = (
        cfg
        if eff_max_hlp_weight == cfg.max_hlp_reserve_weight
        else replace(cfg, max_hlp_reserve_weight=eff_max_hlp_weight)
    )
    prev_alloc_for_hlp = alloc_map_prev if isinstance(alloc_map_prev, dict) else {}
    prev_alloc_tot_hlp = sum(max(0.0, as_float(v)) for v in prev_alloc_for_hlp.values())
    prev_hlp_w = (
        max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve"))) / prev_alloc_tot_hlp
        if prev_alloc_tot_hlp > 0.0
        else max(0.0, as_float((state.get("actual_weights") or {}).get("hlp_savings_reserve")))
    )
    _pre_hlp_lockup_ms = int(round(max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0))
    _pre_raw_tranches = state.get("hlp_tranches")
    _pre_locked_hlp_usd = 0.0
    _pre_is_initial = not (isinstance(alloc_map_prev, dict) and bool(alloc_map_prev))
    if not _pre_is_initial and _pre_hlp_lockup_ms > 0 and prev_hlp_w > 1e-6:
        if isinstance(_pre_raw_tranches, list) and _pre_raw_tranches:
            _pre_locked_hlp_usd = sum(
                max(0.0, as_float(t.get("amount_usd")))
                for t in _pre_raw_tranches
                if isinstance(t, dict)
                and as_int(t.get("ts_ms"), 0) > 0
                and (ts_ms - as_int(t.get("ts_ms"), 0)) < _pre_hlp_lockup_ms
            )
        elif as_int(state.get("hlp_last_deposit_ts_ms"), 0) > 0 and (
            ts_ms - as_int(state.get("hlp_last_deposit_ts_ms"), 0)
        ) < _pre_hlp_lockup_ms:
            _pre_locked_hlp_usd = max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve")))
    _pre_locked_hlp_w = (
        round(min(prev_hlp_w, _pre_locked_hlp_usd / max(prev_alloc_tot_hlp, 1.0)), 4)
        if prev_alloc_tot_hlp > 0.0 and _pre_locked_hlp_usd > 1e-2
        else 0.0
    )
    _pre_hlp_lockup_active = bool((not _pre_is_initial) and _pre_locked_hlp_w > 1e-6)
    smart_autopilot_regime_summary = _build_autopilot_smart_regime_summary(
        data_root,
        btc_dvol=eff_btc_dvol,
        cta_snap=cta_snap,
        closes_map=closes_map,
    )
    dynamic_idle_floor_telemetry: dict[str, Any] = {}
    cusum_decay_telemetry: dict[str, Any] = {}
    post_ewma_floors: dict[str, float] = {}
    target_weights = compute_autopilot_target_weights(
        sleeves,
        cta_active=cta_active_tick,
        cfg=eff_cfg,
        prev_hlp_weight=prev_hlp_w,
        hlp_lockup_active=_pre_hlp_lockup_active,
        locked_hlp_weight=_pre_locked_hlp_w,
        btc_dvol=eff_btc_dvol,
        daily_closes=closes_map,
        enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
        idle_floor_release_telemetry_out=dynamic_idle_floor_telemetry,
        enable_cusum_alpha_brake=enable_cusum_alpha_brake,
        cusum_decay_telemetry_out=cusum_decay_telemetry,
        now_ms=ts_ms,
        protected_floors_out=post_ewma_floors,
    )

    alloc_usd: dict[str, float] = dict(state.get("sleeve_allocations_usd") or {})
    last_eq_map: dict[str, float] = dict(state.get("last_sleeve_equities") or {})
    raw_last_sources = state.get("last_sleeve_sources")
    last_sleeve_sources: dict[str, str] = (
        {str(k): str(v) for k, v in raw_last_sources.items() if str(v).strip()}
        if isinstance(raw_last_sources, dict)
        else {}
    )
    raw_last_dep = state.get("last_sleeve_deployed_fracs")
    last_sleeve_deployed_fracs: dict[str, float] = (
        {str(k): max(0.0, min(1.0, as_float(v))) for k, v in raw_last_dep.items()}
        if isinstance(raw_last_dep, dict)
        else {}
    )
    raw_last_idle_yield = state.get("last_sleeve_idle_yield_usd")
    last_sleeve_idle_yield_usd: dict[str, float] = (
        {str(k): max(0.0, as_float(v)) for k, v in raw_last_idle_yield.items()}
        if isinstance(raw_last_idle_yield, dict)
        else {}
    )
    raw_prev_overlay = state.get("portable_alpha_overlay_usd")
    prev_overlay_usd: dict[str, float] = (
        {
            str(k): max(0.0, as_float(v))
            for k, v in raw_prev_overlay.items()
            if str(k) in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and as_float(v) > 1e-2
        }
        if isinstance(raw_prev_overlay, dict)
        else {}
    )
    is_initial = prev_ms == 0 or not alloc_usd

    sleeve_tick_pnl: dict[str, float] = {}
    nav_guard_triggered = False
    nav_guard_reason = ""
    tick_yield_collateral_usd = 0.0
    tick_margin_netting_recycle_usd = 0.0
    tick_portable_alpha_net_pnl_usd = 0.0
    tick_portable_alpha_opp_cost_usd = 0.0

    from hl_quant.hl_capital_efficiency import (
        HARD_MAX_SUSDE_NAV_SHARE,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    cta_gross_lev_for_collat = sum(abs(sw) for sw in signed_prev_w.values())
    cta_locked_share_for_collat = min(1.0, cta_gross_lev_for_collat * max(0.05, cfg.cta_margin_requirement_ratio))
    eff_cta_idle_for_collat = max(cta_idle_share_live, 1.0 - cta_locked_share_for_collat)
    t0_info_collat = sleeves.get("tier0_lending_reserve") or {}
    live_usdh_collat_apr = as_float(t0_info_collat.get("live_hyperliquid_earn_usdc_apy_pct"), 0.0)
    live_susde_collat_apr = as_float(t0_info_collat.get("live_susde_apr_pct"), 0.0)
    yield_collat_cfg = YieldCollateralConfig(
        usdh_tbill_apr_pct=live_usdh_collat_apr if live_usdh_collat_apr > 0.0 else cfg.yield_collateral_usdh_apr_pct,
        susde_apr_pct=live_susde_collat_apr if live_susde_collat_apr > 0.0 else cfg.yield_collateral_susde_apr_pct,
        cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
        max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
    )
    # Use strictly causal prior-interval deployed_frac (persisted at tick t-1) for elapsed interval accrual
    # so mid-interval opens/closes never retroactively earn or erase collateral yield over accrual_hours.
    prior_sleeves_for_collat: dict[str, dict[str, Any]] = {}
    for s_k, s_info in sleeves.items():
        if not isinstance(s_info, dict):
            continue
        prior_dep = last_sleeve_deployed_fracs.get(s_k, 0.0)
        prior_sleeves_for_collat[s_k] = {**s_info, "deployed_frac": prior_dep}
    prev_rt_net = state.get("risk_telemetry") if isinstance(state.get("risk_telemetry"), dict) else {}
    prev_freed_margin_causal = (
        max(0.0, as_float(prev_rt_net.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_prev_alloc_usd: dict[str, float] = {
        k: max(0.0, as_float(alloc_usd.get(k))) + prev_overlay_usd.get(k, 0.0)
        for k in (set(alloc_usd) | set(prev_overlay_usd))
    }
    cap_eff_pre = compute_yield_collateral_layer(
        effective_prev_alloc_usd,
        prior_sleeves_for_collat,
        portfolio_nav_usd=prev_gross,
        cta_idle_collateral_share=eff_cta_idle_for_collat,
        cta_gross_leverage=cta_gross_lev_for_collat,
        freed_hc_margin_usd=prev_freed_margin_causal,
        cfg=yield_collat_cfg,
    )

    cta_entry_cost = 0.0
    if is_initial:
        if cb_halted:
            alloc_usd = {
                k: (round(prev_gross, 2) if k == "tier0_lending_reserve" else 0.0)
                for k in target_weights
            }
        else:
            alloc_usd = {k: round(prev_gross * w, 2) for k, w in target_weights.items()}
            # Opening the CTA book is not free: charge its entry turnover cost on the bootstrap tick.
            cta_entry_cost = round(alloc_usd.get("crisis_cta", 0.0) * cta_turnover_cost_ret, 4)
            if cta_entry_cost > 0:
                alloc_usd["crisis_cta"] = round(alloc_usd["crisis_cta"] - cta_entry_cost, 4)
                cta_state["cum_cost_usd"] = round(as_float(cta_state.get("cum_cost_usd"), 0.0) + cta_entry_cost, 4)
                sleeve_tick_pnl["crisis_cta"] = round(-cta_entry_cost, 4)
        for name, info_s in sleeves.items():
            if name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta") and "equity_usd" in info_s:
                last_eq_map[name] = as_float(info_s.get("equity_usd"), 0.0)
                if info_s.get("ledger_source"):
                    last_sleeve_sources[name] = str(info_s["ledger_source"])
            if isinstance(info_s, dict) and "deployed_frac" in info_s:
                last_sleeve_deployed_fracs[name] = max(0.0, min(1.0, as_float(info_s.get("deployed_frac"), 0.0)))
            if isinstance(info_s, dict) and "cum_idle_yield_usd" in info_s:
                last_sleeve_idle_yield_usd[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
    else:
        # Accrue sleeve-level returns onto existing allocations
        raw_pnl_total = 0.0
        provisional_alloc = dict(alloc_usd)
        provisional_last_eq_map = dict(last_eq_map)
        provisional_last_sources = dict(last_sleeve_sources)
        provisional_last_idle_yield = dict(last_sleeve_idle_yield_usd)
        for name, cur_alloc in alloc_usd.items():
            ov_prev_u = prev_overlay_usd.get(name, 0.0)
            if cur_alloc <= 0 and ov_prev_u <= 0.0:
                sleeve_tick_pnl[name] = 0.0
                continue
            r = 0.0
            r_idle_sleeve = 0.0
            ov_eligible_step = False
            if name == "tier0_lending_reserve":
                tier0_apr = as_float(
                    (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
                    cfg.default_tier0_lending_apr_pct,
                )
                r = (tier0_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hlp_savings_reserve":
                hlp_apr = as_float(sleeves["hlp_savings_reserve"].get("apr_pct"), cfg.default_hlp_apr_pct)
                r = (hlp_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hyperevm_yield_stack":
                ys_alloc_w = cur_alloc / max(prev_gross, 1.0)
                ys_apr, _ = _compute_yield_stack_blended_apr(
                    eff_cfg,
                    sleeves.get("tier0_lending_reserve") or {},
                    ys_alloc_w,
                )
                r = (ys_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "crisis_cta":
                r = cta_net_ret
            elif name in sleeves:
                prev_s_eq = as_float(last_eq_map.get(name), 0.0)
                cur_eq = as_float(sleeves[name].get("equity_usd"), prev_s_eq)
                cur_src = str(sleeves[name].get("ledger_source") or "").strip()
                prev_src = str(last_sleeve_sources.get(name) or "").strip()
                cur_idle_y = max(0.0, as_float(sleeves[name].get("cum_idle_yield_usd"), 0.0))
                prev_idle_y = last_sleeve_idle_yield_usd.get(name)
                source_changed = bool(
                    cur_src
                    and (
                        (prev_src and cur_src != prev_src)
                        or (not prev_src and name == "mm_as_sleeve" and cur_src == "hl_mm_paper_queue" and name in last_eq_map)
                    )
                )
                if source_changed or prev_s_eq <= 0.0:
                    # Rebase equity baseline on ledger source migration (e.g. hl_mm_testnet -> hl_mm_paper_queue)
                    # so cross-portfolio equity differences are never booked as phantom returns.
                    prev_s_eq = cur_eq
                    r = 0.0
                else:
                    r = (cur_eq - prev_s_eq) / prev_s_eq
                    ov_eligible_step = bool(ov_prev_u > 0.0 and name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES)
                    if ov_eligible_step:
                        if prev_idle_y is not None and cur_idle_y >= prev_idle_y - 1e-9:
                            r_idle_sleeve = max(0.0, cur_idle_y - prev_idle_y) / prev_s_eq
                        else:
                            # Conservative fallback when upgrading from state without last_sleeve_idle_yield_usd
                            prior_dep_fb = last_sleeve_deployed_fracs.get(name, 0.0)
                            sw_fb = max(0.0, min(1.0, as_float(sleeves[name].get("swept_share"), max(0.0, 1.0 - prior_dep_fb - 0.02))))
                            r_idle_sleeve = sw_fb * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                provisional_last_eq_map[name] = cur_eq
                provisional_last_idle_yield[name] = cur_idle_y
                if cur_src:
                    provisional_last_sources[name] = cur_src
            pnl = cur_alloc * r
            if ov_eligible_step and ov_prev_u > 0.0:
                # Invariant 2: Unfunded overlay earns PURE excess trading alpha (r - r_idle) ONLY,
                # minus the exact Tier-0 opportunity cost of the incremental margin pulled into HyperCore.
                r_excess_alpha = r - r_idle_sleeve
                ov_margin_prev = ov_prev_u * last_sleeve_deployed_fracs.get(name, 0.0)
                ov_opp_cost_u = ov_margin_prev * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                ov_net_step_u = ov_prev_u * r_excess_alpha - ov_opp_cost_u
                if math.isfinite(ov_net_step_u):
                    pnl += ov_net_step_u
                    tick_portable_alpha_net_pnl_usd += ov_net_step_u
                    tick_portable_alpha_opp_cost_usd += ov_opp_cost_u
            if cfg.enable_yield_bearing_margin_collateral and accrual_hours > 0.0:
                inc_collat_apr = as_float(cap_eff_pre.per_sleeve_incremental_apr_pct.get(name), 0.0)
                if inc_collat_apr > 0.0:
                    eff_collat_base = cur_alloc + (ov_prev_u if ov_eligible_step else 0.0)
                    collat_step_usd = eff_collat_base * (inc_collat_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
                    if math.isfinite(collat_step_usd) and collat_step_usd > 0.0:
                        pnl += collat_step_usd
                        tick_yield_collateral_usd += collat_step_usd
            sleeve_tick_pnl[name] = round(pnl, 4) if math.isfinite(pnl) else 0.0
            provisional_alloc[name] = max(0.0, cur_alloc + pnl) if math.isfinite(pnl) else cur_alloc
            raw_pnl_total += pnl

        # Causal standing cross-sleeve margin netting recycle: accrue Tier-0 yield ONLY on the exact
        # recycled_hc_margin_usd already deducted from cap_eff_pre so no dollar earns both yields.
        if cfg.enable_standing_margin_netting_recycle and accrual_hours > 0.0 and tier0_apr_cta > 0.0:
            recycled_principal = max(0.0, as_float(cap_eff_pre.recycled_hc_margin_usd, 0.0))
            if recycled_principal > 1e-2:
                netting_recycle_usd = recycled_principal * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                if math.isfinite(netting_recycle_usd) and netting_recycle_usd > 0.0:
                    tick_margin_netting_recycle_usd = netting_recycle_usd
                    sleeve_tick_pnl["tier0_lending_reserve"] = round(
                        as_float(sleeve_tick_pnl.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd, 4
                    )
                    provisional_alloc["tier0_lending_reserve"] = (
                        as_float(provisional_alloc.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd
                    )
                    raw_pnl_total += netting_recycle_usd

        # Keep equity baselines fresh for zero-allocated sleeves too, so a later allocation
        # into them does not credit Autopilot with returns earned before it held the sleeve.
        for name, info_s in sleeves.items():
            if (
                name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
                and "equity_usd" in info_s
                and as_float(alloc_usd.get(name)) <= 0
            ):
                eq_s_val = as_float(info_s.get("equity_usd"), as_float(provisional_last_eq_map.get(name), 0.0))
                if eq_s_val > 0.0:
                    provisional_last_eq_map[name] = eq_s_val
                if "cum_idle_yield_usd" in info_s:
                    provisional_last_idle_yield[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
                if info_s.get("ledger_source"):
                    provisional_last_sources[name] = str(info_s["ledger_source"])
        # Bounded NAV Sanity Guard: clamp a jump once; if it persists on a tick >= 1h later, accept it.
        # Baselines (sleeve equities, CTA closes) are not advanced on a clamp, so the accepting tick
        # credits the full move; without confirmation a genuine jump froze NAV and rebalancing forever.
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        raw_ret_pct = (raw_pnl_total / prev_gross * 100.0) if prev_gross > 0 else 0.0
        jump_exceeded = (
            prev_gross > 0
            and (
                (not math.isfinite(raw_ret_pct))
                or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
            )
        )
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = math.isfinite(raw_ret_pct) and (
                nav_guard_pending_ret is None
                or (
                    (raw_ret_pct * nav_guard_pending_ret) > 0.0
                    and abs(raw_ret_pct - nav_guard_pending_ret)
                    <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
                )
            )
            if confirmed:
                nav_guard_reason = (
                    f"Master NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                    "accepted as genuine"
                )
                jump_exceeded = False
                nav_guard_pending = None
                nav_guard_pending_ret = None
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        state["nav_guard_pending_ms"] = nav_guard_pending if jump_exceeded else None
        state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret if jump_exceeded else None
        state["last_clamped_ms"] = ts_ms if jump_exceeded else 0
        state["nav_guard_deferred_hours"] = round(accrual_hours, 6) if jump_exceeded else 0.0
        if jump_exceeded:
            nav_guard_triggered = True
            nav_guard_reason = (
                "Master NAV jump non-finite; skipping MTM & rebalance"
                if not math.isfinite(raw_ret_pct)
                else (
                    f"Master NAV jump {raw_ret_pct:+.2f}% exceeded "
                    f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; skipping MTM & rebalance"
                )
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            sleeve_tick_pnl = {k: 0.0 for k in alloc_usd}
        else:
            alloc_usd = provisional_alloc
            last_eq_map = provisional_last_eq_map
            last_sleeve_sources = provisional_last_sources
            last_sleeve_idle_yield_usd = provisional_last_idle_yield
            last_sleeve_deployed_fracs = {
                str(sn): max(0.0, min(1.0, as_float(si.get("deployed_frac"), 0.0)))
                for sn, si in sleeves.items()
                if isinstance(si, dict) and "deployed_frac" in si
            }
            cta_state["cum_pnl_usd"] = round(as_float(cta_state.get("cum_pnl_usd"), 0.0) + cta_alloc_prev * cta_tick_ret, 4)
            cta_state["cum_cost_usd"] = round(as_float(cta_state.get("cum_cost_usd"), 0.0) + cta_alloc_prev * cta_cost_ret, 4)
            if accrual_hours > 0.0 and math.isfinite(cta_net_ret):
                hist_list = list(cta_state.get("return_history") or []) if isinstance(cta_state.get("return_history"), list) else []
                hist_list.append({"dt_h": round(accrual_hours, 4), "ret": round(cta_net_ret, 8)})
                cta_state["return_history"] = hist_list[-500:]
                cta_hist_rets.append(round(cta_net_ret, 8))
                cta_hist_dts.append(round(accrual_hours, 4))
                sleeves["crisis_cta"]["returns"] = cta_hist_rets[-500:]
                sleeves["crisis_cta"]["returns_dt_hours"] = cta_hist_dts[-500:]

    # 3. Deadband Rebalance check
    gross_before_rebal = sum(alloc_usd.values())
    # Preserve any currently held non-zero sleeve in target_weights (with target 0.0) so actual_weights,
    # drift checks, turnover math, and <5% dust unwinds never silently drop retired sleeves.
    for held_k, held_v in alloc_usd.items():
        if as_float(held_v) > 1.0 and held_k not in target_weights:
            target_weights[held_k] = 0.0

    actual_weights = {
        k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
    }
    pre_rebal_actual_weights = dict(actual_weights)
    prev_actual_w_snap = state.get("actual_weights") if isinstance(state.get("actual_weights"), dict) else {}
    market_nav_drift_pct = (
        round(
            0.5
            * sum(
                abs(actual_weights.get(k, 0.0) - as_float(prev_actual_w_snap.get(k), 0.0))
                for k in (set(actual_weights) | set(prev_actual_w_snap))
            )
            * 100.0,
            2,
        )
        if not is_initial and prev_actual_w_snap
        else 0.0
    )

    internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    total_res_w = (
        actual_weights.get("tier0_lending_reserve", 0.0)
        + actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("hyperevm_yield_stack", 0.0)
    )
    actual_look_through_hlp = (
        actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
    )

    cta_active_now = any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values())
    hlp_last_deposit_ts_ms = as_int(state.get("hlp_last_deposit_ts_ms"), 0)
    pre_rebal_hlp_deposit_ts_ms = hlp_last_deposit_ts_ms
    hlp_lockup_ms = int(round(max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0))
    cur_hlp_usd_pre = max(0.0, as_float(alloc_usd.get("hlp_savings_reserve"), 0.0))
    raw_tranches = state.get("hlp_tranches")
    hlp_tranches: list[dict[str, Any]] = (
        [
            {"ts_ms": as_int(t.get("ts_ms"), 0), "amount_usd": round(as_float(t.get("amount_usd")), 4)}
            for t in raw_tranches
            if isinstance(t, dict) and as_int(t.get("ts_ms"), 0) > 0 and as_float(t.get("amount_usd")) > 1e-6
        ]
        if isinstance(raw_tranches, list)
        else []
    )
    if cur_hlp_usd_pre <= 1e-6:
        hlp_tranches = []
    elif not hlp_tranches and hlp_last_deposit_ts_ms > 0:
        hlp_tranches = [{"ts_ms": hlp_last_deposit_ts_ms, "amount_usd": round(cur_hlp_usd_pre, 4)}]
    elif hlp_tranches:
        tr_sum = sum(t["amount_usd"] for t in hlp_tranches)
        if tr_sum > 1e-6 and abs(cur_hlp_usd_pre - tr_sum) > 1e-4:
            scale_tr = cur_hlp_usd_pre / tr_sum
            hlp_tranches = [
                {"ts_ms": t["ts_ms"], "amount_usd": round(t["amount_usd"] * scale_tr, 4)}
                for t in hlp_tranches
                if t["amount_usd"] * scale_tr > 1e-6
            ]
    hlp_dust_usd = max(10.0, 0.0005 * gross_before_rebal)
    locked_tranches_pre = [
        t for t in hlp_tranches if hlp_lockup_ms > 0 and (ts_ms - t["ts_ms"]) < hlp_lockup_ms and t["amount_usd"] > 1e-6
    ]
    locked_hlp_usd = sum(t["amount_usd"] for t in locked_tranches_pre)
    locked_hlp_weight = round(
        min(actual_weights.get("hlp_savings_reserve", 0.0), locked_hlp_usd / max(gross_before_rebal, 1.0)),
        6,
    )
    hlp_lockup_active = bool(
        (not is_initial)
        and hlp_lockup_ms > 0
        and locked_hlp_usd >= hlp_dust_usd
        and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6
    )
    newest_locked_ts_ms = max((t["ts_ms"] for t in locked_tranches_pre), default=pre_rebal_hlp_deposit_ts_ms)
    pre_rebal_hlp_lockup_remaining_h = (
        round(max(0.0, (hlp_lockup_ms - max(0, ts_ms - newest_locked_ts_ms)) / 3_600_000.0), 2)
        if hlp_lockup_active
        else 0.0
    )

    _trading_sleeve_keys = (
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
        "crisis_cta",
    )
    # Build expected-APR map & 0-position set for lockup priority waterfall and feasibility check
    t0_info_lock = sleeves.get("tier0_lending_reserve") or {}
    t0_apr_lock = as_float(t0_info_lock.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    lockup_expected_apr: dict[str, float] = {}
    lockup_zero_pos: set[str] = set()
    for sk in set(target_weights) | set(actual_weights):
        if sk == "hyperevm_yield_stack":
            ys_b_apr, _ = _compute_yield_stack_blended_apr(
                eff_cfg, t0_info_lock, max(target_weights.get(sk, 0.0), actual_weights.get(sk, 0.0), 0.05)
            )
            lockup_expected_apr[sk] = ys_b_apr
        elif sk in ("tier0_lending_reserve", "hlp_savings_reserve"):
            lockup_expected_apr[sk] = as_float((sleeves.get(sk) or {}).get("apr_pct"), t0_apr_lock)
        else:
            lockup_expected_apr[sk] = estimate_sleeve_expected_apr_pct(
                sk, sleeves, cfg=eff_cfg, tier0_apr_pct=t0_apr_lock
            )
            if sk != "crisis_cta" and int(as_float((sleeves.get(sk) or {}).get("positions_count"), 0.0)) == 0:
                lockup_zero_pos.add(sk)
    eff_min_master_t0_breach = float(eff_cfg.min_tier0_reserve_weight)
    if eff_cfg.min_lookthrough_tier0_weight > 0.0:
        child_swept_t0_act = sum(
            max(0.0, actual_weights.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
            for sk in actual_weights
            if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        eff_min_master_t0_breach = max(
            0.0,
            min(eff_cfg.min_tier0_reserve_weight, eff_cfg.min_lookthrough_tier0_weight - child_swept_t0_act),
        )
    lockup_t0_floor = (
        min(eff_cfg.min_tier0_lockup_floor_weight, eff_min_master_t0_breach)
        if eff_cfg.min_tier0_lockup_floor_weight > 0.0
        else 0.0
    )
    preview_locked_w, _ = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=hlp_lockup_active,
        max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=internal_hlp_share,
        locked_hlp_weight=locked_hlp_weight,
        min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
        cta_active=cta_active_now,
        sleeve_expected_apr=lockup_expected_apr,
        zero_position_sleeves=lockup_zero_pos,
        min_tier0_floor_under_lockup=lockup_t0_floor,
    )
    cta_cap_breach = actual_weights.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight + 0.005
    tier0_floor_shortfall = actual_weights.get("tier0_lending_reserve", 0.0) < eff_min_master_t0_breach - 0.02
    # Prevent perpetual 4h hard_breach churn loop while HLP 96h lockup makes raising tier0 infeasible
    tier0_floor_reducible = (not hlp_lockup_active) or (
        preview_locked_w.get("tier0_lending_reserve", 0.0) >= actual_weights.get("tier0_lending_reserve", 0.0) + 0.01
    )
    reserve_floor_breach = (
        total_res_w < eff_cfg.min_reserve_weight - 0.02
        or (tier0_floor_shortfall and tier0_floor_reducible)
    )
    hlp_cap_excess = actual_look_through_hlp - (eff_cfg.max_hlp_reserve_weight + 0.005)
    unlocked_hlp_excess = max(0.0, actual_weights.get("hlp_savings_reserve", 0.0) - locked_hlp_weight)
    hlp_cap_reducible = (
        (not hlp_lockup_active)
        or (unlocked_hlp_excess > 0.005)
        or (actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share > 0.005)
    )
    hlp_cap_breach = (hlp_cap_excess > 0.0) and hlp_cap_reducible
    actual_xs_cluster_w = sum(
        max(0.0, as_float(actual_weights.get(k), 0.0))
        for k in actual_weights
        if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster"
    )
    xs_cluster_cap_breach = bool(
        eff_cfg.max_xs_cluster_weight > 0.0
        and actual_xs_cluster_w > eff_cfg.max_xs_cluster_weight + 0.005
    )
    pap_grad_tick = _evaluate_promoted_pool_for_autopilot(sleeves.get("promoted_alpha_pool_paper"), eff_cfg)
    pap_grad_cap_tick = float(pap_grad_tick["cap_weight"])
    promoted_pool_cap_breach = bool(
        actual_weights.get("promoted_alpha_pool_paper", 0.0) > pap_grad_cap_tick + 0.005
    )
    dd_stop_breach = bool(
        cfg.enable_sleeve_dd_brake
        and any(
            actual_weights.get(s_name, 0.0) > 0.005
            and as_float((sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
            for s_name in sleeves
            if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
    )
    quarantined_sleeves_set = (
        set(cusum_decay_telemetry.get("quarantined_sleeves") or [])
        if cusum_decay_telemetry.get("enabled")
        else set()
    )
    cusum_budget_scales_tick = (
        dict(cusum_decay_telemetry.get("budget_scales") or {})
        if cusum_decay_telemetry.get("enabled")
        else {}
    )
    cusum_quarantine_breach = bool(
        quarantined_sleeves_set
        and any(
            actual_weights.get(sk, 0.0) > 0.005
            and actual_weights.get(sk, 0.0) > max(0.0, as_float(target_weights.get(sk), 0.0)) + 0.005
            for sk in quarantined_sleeves_set
        )
    )
    _tick_hard_caps = _build_projection_caps(
        {**target_weights, **actual_weights},
        sleeves,
        cfg=eff_cfg,
        internal_hlp_share=internal_hlp_share,
        cusum_budget_scales=cusum_budget_scales_tick,
    )
    zero_cap_breach_sleeves = {
        sk
        for sk in actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        and sk in sleeves
        and actual_weights.get(sk, 0.0) > 0.005
        and as_float(_tick_hard_caps.get(sk), 1.0) <= 1e-6
    }
    readiness_zero_cap_breach = bool(zero_cap_breach_sleeves)
    cb_derisk_breach = bool(
        cb_halted
        and not is_initial
        and any(
            actual_weights.get(tk, 0.0) - target_weights.get(tk, 0.0) > 0.005
            for tk in _trading_sleeve_keys
        )
    )
    emergency_breach_triggers: list[str] = []
    if cta_cap_breach:
        emergency_breach_triggers.append("cta_cap")
    if reserve_floor_breach:
        emergency_breach_triggers.append("reserve_floor")
    if hlp_cap_breach:
        emergency_breach_triggers.append("hlp_cap")
    if xs_cluster_cap_breach:
        emergency_breach_triggers.append("xs_cluster_cap")
    if promoted_pool_cap_breach:
        emergency_breach_triggers.append("promoted_pool_cap")
    if dd_stop_breach:
        emergency_breach_triggers.append("sleeve_dd_stop")
    if cusum_quarantine_breach:
        emergency_breach_triggers.append("cusum_quarantine")
    if readiness_zero_cap_breach:
        emergency_breach_triggers.append("readiness_zero_cap")
    if cb_derisk_breach:
        emergency_breach_triggers.append("circuit_breaker_derisk")
    hard_breach = bool(emergency_breach_triggers)
    risk_emergency_breach = (
        bool(cb_derisk_breach or reserve_floor_breach)
        if cfg.enable_scoped_cap_remediation
        else hard_breach
    )
    soft_cap_breach = bool(
        cfg.enable_scoped_cap_remediation
        and (
            cta_cap_breach
            or hlp_cap_breach
            or xs_cluster_cap_breach
            or promoted_pool_cap_breach
            or dd_stop_breach
            or cusum_quarantine_breach
            or readiness_zero_cap_breach
        )
        and not risk_emergency_breach
    )

    prev_targets = state.get("target_weights")
    if (
        isinstance(prev_targets, dict)
        and prev_targets
        and 0.0 < cfg.target_weight_ewma_alpha < 1.0
        and not is_initial
        and not risk_emergency_breach
    ):
        alpha = cfg.target_weight_ewma_alpha
        all_keys = list(dict.fromkeys([*target_weights.keys(), *prev_targets.keys()]))
        hlp_apr_ewma = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), 0.0)
        tier0_apr_ewma = as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 0.0)
        base_blended: dict[str, float] = {}
        accel_want: dict[str, float] = {}
        for k in all_keys:
            tgt_v = as_float(target_weights.get(k), 0.0)
            prev_v = as_float(prev_targets.get(k), 0.0)
            if tgt_v <= 0.0:
                base_blended[k] = 0.0
                continue
            base_v = alpha * tgt_v + (1.0 - alpha) * prev_v
            if k in cusum_budget_scales_tick and prev_v > tgt_v:
                # Never pull CUSUM-quarantined/warned sleeves back above their CUSUM-capped target via prev_targets
                base_v = tgt_v
            base_blended[k] = base_v
            if k in cusum_budget_scales_tick:
                continue
            if k == "crisis_cta" and tgt_v > prev_v + 1e-6:
                # Reactivating or scaling Crisis-CTA upward in a confirmed bear regime must not
                # be choked down by EWMA (e.g. 1.25% -> 2.19% instead of 5.0%).
                accel_want[k] = max(0.0, tgt_v - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hlp_savings_reserve"
                and tgt_v > prev_v
                and hlp_apr_ewma > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hyperevm_yield_stack"
                and tgt_v > prev_v + 1e-6
                and as_float((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0) > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and (
                    k
                    in (
                        "stat_arb_paper",
                        "micro_alpha_paper",
                        "xsec_alpha_paper",
                        "xs_funding_shock_paper",
                        "xs_session_vol_paper",
                        "xs_clv_pressure_paper",
                        "xs_funding_vr_paper",
                        "promoted_alpha_pool_paper",
                        "cross_dex_paper",
                    )
                    or (k == "cex_dex_paper" and cfg.min_healthy_cex_dex_weight > 0.0)
                )
                and tgt_v > prev_v + 1e-6
            ):
                s_info_ew = sleeves.get(k) or {}
                s_healthy_ew = as_float(s_info_ew.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
                    as_float(s_info_ew.get("equity_usd"), 1.0) >= as_float(s_info_ew.get("starting_capital_usd"), 1.0) * 0.98
                )
                if s_healthy_ew:
                    eff_alpha = max(alpha, 0.75)
                    accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)

        blended = dict(base_blended)
        if accel_want:
            # Fund accelerated EWMA increases strictly from Tier-0 headroom above min_tier0_reserve_weight
            # plus downward-moving sleeves (never pushing any sleeve past its target), keeping sum(blended)
            # invariant so normalization never dilutes Tier-0 below its floor.
            t0_room = (
                max(0.0, blended["tier0_lending_reserve"] - cfg.min_tier0_reserve_weight)
                if "tier0_lending_reserve" in blended
                else 0.0
            )
            down_rooms: dict[str, float] = {}
            for dk, dv in blended.items():
                if dk == "tier0_lending_reserve" or dk in accel_want:
                    continue
                tgt_d = as_float(target_weights.get(dk), 0.0)
                if dv > tgt_d + 1e-9:
                    down_rooms[dk] = dv - tgt_d
            tot_down_room = sum(down_rooms.values())
            tot_want = sum(accel_want.values())
            funded_total = min(tot_want, t0_room + tot_down_room)
            if funded_total > 1e-9 and tot_want > 1e-9:
                scale = funded_total / tot_want
                for ak, aw in accel_want.items():
                    blended[ak] = blended.get(ak, 0.0) + aw * scale
                t0_take = min(funded_total, t0_room)
                if t0_take > 1e-9 and "tier0_lending_reserve" in blended:
                    blended["tier0_lending_reserve"] -= t0_take
                rem_draw = funded_total - t0_take
                if rem_draw > 1e-9 and tot_down_room > 1e-9:
                    for dk, droom in down_rooms.items():
                        blended[dk] -= rem_draw * (droom / tot_down_room)
        b_tot = sum(blended.values())
        if b_tot > 0.0:
            normed_blended = {k: v / b_tot for k, v in blended.items()}
            cta_floor_target = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
            if (
                cta_floor_target > 0.0
                and target_weights.get("crisis_cta", 0.0) >= cta_floor_target - 1e-6
                and normed_blended.get("crisis_cta", 0.0) < cta_floor_target - 1e-6
            ):
                cta_need = cta_floor_target - normed_blended.get("crisis_cta", 0.0)
                t0_avail = max(
                    0.0,
                    normed_blended.get("tier0_lending_reserve", 0.0) - cfg.min_tier0_reserve_weight,
                )
                take_t0 = min(cta_need, t0_avail)
                if take_t0 > 1e-9:
                    normed_blended["tier0_lending_reserve"] -= take_t0
                    normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_t0
                    cta_need -= take_t0
                if cta_need > 1e-9:
                    donors = [
                        dk
                        for dk in normed_blended
                        if dk not in ("crisis_cta", "tier0_lending_reserve") and normed_blended[dk] > 0.01
                    ]
                    donor_tot = sum(normed_blended[dk] - 0.01 for dk in donors)
                    if donor_tot > 1e-9:
                        take_d = min(cta_need, donor_tot)
                        for dk in donors:
                            normed_blended[dk] -= take_d * ((normed_blended[dk] - 0.01) / donor_tot)
                        normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_d
            target_weights = _enforce_post_ewma_hard_caps(
                normed_blended,
                sleeves,
                cfg=eff_cfg,
                internal_hlp_share=internal_hlp_share,
                floors=post_ewma_floors,
                cusum_budget_scales=cusum_budget_scales_tick,
            )
            for held_k, held_v in alloc_usd.items():
                if as_float(held_v) > 1.0 and held_k not in target_weights:
                    target_weights[held_k] = 0.0
            actual_weights = {
                k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
            }
            pre_rebal_actual_weights = dict(actual_weights)

    bleeding_scaleup_blocks: dict[str, dict[str, Any]] = {}
    if not is_initial and cusum_decay_telemetry.get("enabled"):
        target_weights, bleeding_scaleup_blocks = _clamp_bleeding_sleeve_increases(
            target_weights,
            actual_weights,
            sleeves,
            cfg=eff_cfg,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        if bleeding_scaleup_blocks:
            for k_bl in target_weights:
                if k_bl not in actual_weights:
                    actual_weights[k_bl] = round(alloc_usd.get(k_bl, 0.0) / max(gross_before_rebal, 1.0), 4)
            pre_rebal_actual_weights = dict(actual_weights)

    optimizer_target_jump_pct = (
        round(
            0.5
            * sum(
                abs(target_weights.get(k, 0.0) - as_float(prev_targets.get(k), 0.0))
                for k in (set(target_weights) | set(prev_targets))
            )
            * 100.0,
            2,
        )
        if isinstance(prev_targets, dict) and prev_targets and not is_initial
        else 0.0
    )

    # Apply 96h HLP vault lockup on executable rebalance target (preserving unconstrained model target_weights)
    exec_target_weights, hlp_lockup_blocked_w = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=hlp_lockup_active,
        max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=internal_hlp_share,
        locked_hlp_weight=locked_hlp_weight,
        min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
        cta_active=cta_active_now,
        sleeve_expected_apr=lockup_expected_apr,
        zero_position_sleeves=lockup_zero_pos,
        min_tier0_floor_under_lockup=lockup_t0_floor,
    )

    model_max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - target_weights[k]) * 100.0 for k in target_weights), default=0.0), 3
    )
    model_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - target_weights[k]) for k in target_weights) * 100.0, 3
    )
    max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) * 100.0 for k in exec_target_weights), default=0.0),
        3,
    )
    l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) for k in exec_target_weights) * 100.0, 3
    )
    _alpha_sleeve_keys = (
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    )
    _deploy_target_keys = (
        _alpha_sleeve_keys
        + ("hlp_savings_reserve", "hyperevm_yield_stack")
        + (("crisis_cta",) if cta_active_now else ())
    )
    t0_outflow = max(0.0, actual_weights.get("tier0_lending_reserve", 0.0) - exec_target_weights.get("tier0_lending_reserve", 0.0))
    deploy_increases = sum(max(0.0, exec_target_weights.get(k, 0.0) - actual_weights.get(k, 0.0)) for k in _deploy_target_keys)
    alpha_decreases = sum(
        max(0.0, actual_weights.get(k, 0.0) - exec_target_weights.get(k, 0.0))
        for k in _alpha_sleeve_keys
        if SLEEVE_CATEGORY.get(k) != "ED"
        and not (
            exec_target_weights.get(k, 0.0) <= 1e-6
            and int(as_float((sleeves.get(k) or {}).get("positions_count"), 0.0)) == 0
        )
    )
    _t0_deadband_w = (
        max(0.005, float(cfg.reserve_to_alpha_deadband_pct) / 100.0)
        if cfg.reserve_to_alpha_deadband_pct > 0.0
        else 0.005
    )
    t0_over_cap = (
        cfg.max_tier0_reserve_weight < 0.999
        and actual_weights.get("tier0_lending_reserve", 0.0) > (cfg.max_tier0_reserve_weight + _t0_deadband_w)
    )
    is_reserve_to_alpha = (
        (not is_initial)
        and (t0_outflow >= _t0_deadband_w)
        and (deploy_increases > 0.005)
        and (
            alpha_decreases <= 0.005
            or (
                t0_over_cap
                and t0_outflow >= max(0.10, 3.0 * alpha_decreases)
                and deploy_increases >= 2.0 * alpha_decreases
            )
        )
    )
    eff_deadband_pct = (
        cfg.reserve_to_alpha_deadband_pct
        if is_reserve_to_alpha and cfg.reserve_to_alpha_deadband_pct > 0.0
        else cfg.rebalance_deadband_pct
    )
    eff_l1_deadband_pct = (
        max(cfg.rebalance_l1_deadband_pct, eff_deadband_pct)
        if cfg.rebalance_l1_deadband_pct > 0.0
        else 0.0
    )
    model_deadband_triggered = (model_max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and model_l1_drift_pct >= eff_l1_deadband_pct
    )
    deadband_triggered = (max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and l1_drift_pct >= eff_l1_deadband_pct
    )
    last_rebal_ms = max(as_int(state.get("last_rebalance_ms"), 0), as_int(state.get("last_rebalance_ts_ms"), 0))
    hours_since_last_rebal = (
        round(max(0.0, (ts_ms - last_rebal_ms) / 3_600_000.0), 2) if last_rebal_ms > 0 else None
    )
    eff_interval_h = (
        min(float(cfg.min_rebalance_interval_hours), float(cfg.reserve_to_alpha_cooldown_hours))
        if is_reserve_to_alpha and cfg.min_rebalance_interval_hours > 0.0 and cfg.reserve_to_alpha_cooldown_hours > 0.0
        else float(cfg.min_rebalance_interval_hours)
    )
    eff_jitter_h = (
        min(
            max(0.0, float(cfg.rebalance_cooldown_jitter_minutes)) / 60.0,
            0.25 * eff_interval_h,
        )
        if eff_interval_h > 0.0
        else 0.0
    )
    eff_cooldown_h = max(0.0, eff_interval_h - eff_jitter_h)
    rebal_cooldown_ok = (
        eff_interval_h <= 0.0
        or last_rebal_ms <= 0
        or ((ts_ms - last_rebal_ms) / 3_600_000.0) >= eff_cooldown_h
    )

    # Finalize the non-breach executable target (including single-step unwind & symmetric step clamp)
    # BEFORE flow-netting, cost estimation, and carry/payback gating so a step-clamped rotation with
    # negative carry uplift is rejected before execution instead of slipping past the payback check.
    def _apply_symmetric_step_clamp(
        cand_weights: dict[str, float],
        *,
        exempt_decrease_keys: set[str] | frozenset[str] = frozenset(),
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, float]:
        if cfg.max_rebalance_step_weight <= 0.0:
            return dict(cand_weights)
        step_cap = max(0.005, float(cfg.max_rebalance_step_weight))
        clamped = dict(cand_weights)
        step_delta_sum = 0.0
        any_step_clamped = False
        for k_st in list(clamped.keys()):
            if k_st in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                continue
            if k_st in skip_keys:
                continue
            act_st = max(0.0, as_float(actual_weights.get(k_st), 0.0))
            tgt_st = max(0.0, as_float(clamped.get(k_st), 0.0))
            if k_st in exempt_decrease_keys and tgt_st < act_st:
                continue
            if abs(tgt_st - act_st) > step_cap + 1e-9:
                new_st = act_st + (step_cap if tgt_st > act_st else -step_cap)
                step_delta_sum += tgt_st - new_st
                clamped[k_st] = max(0.0, new_st)
                any_step_clamped = True
        if not any_step_clamped:
            return clamped
        if abs(step_delta_sum) > 1e-9:
            t0_new = clamped.get("tier0_lending_reserve", 0.0) + step_delta_sum
            if t0_new >= 0.0:
                clamped["tier0_lending_reserve"] = t0_new
            else:
                clamped["tier0_lending_reserve"] = 0.0
                rem_def = -t0_new
                ys_avail_st = clamped.get("hyperevm_yield_stack", 0.0)
                take_ys_st = min(rem_def, ys_avail_st)
                clamped["hyperevm_yield_stack"] = max(0.0, ys_avail_st - take_ys_st)
                rem_def -= take_ys_st
                if rem_def > 1e-9:
                    inc_st = {
                        k_i: max(0.0, clamped[k_i] - as_float(actual_weights.get(k_i), 0.0))
                        for k_i in clamped
                        if k_i not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                    }
                    inc_st_tot = sum(inc_st.values())
                    if inc_st_tot > 1e-9:
                        sc_i = min(1.0, rem_def / inc_st_tot)
                        for k_i, d_i in inc_st.items():
                            clamped[k_i] = max(0.0, clamped[k_i] - d_i * sc_i)
        s_cl = sum(clamped.values()) or 1.0
        out_cl = {k_c: round(v_c / s_cl, 4) for k_c, v_c in clamped.items()}
        diff_cl = round(1.0 - sum(out_cl.values()), 4)
        if abs(diff_cl) > 0.0:
            out_cl["tier0_lending_reserve"] = round(
                max(0.0, out_cl.get("tier0_lending_reserve", 0.0) + diff_cl), 4
            )
        if hlp_lockup_active:
            out_cl, _ = _apply_hlp_lockup_constraint(
                out_cl,
                actual_weights,
                hlp_lockup_active=hlp_lockup_active,
                max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
                internal_hlp_share=internal_hlp_share,
                locked_hlp_weight=locked_hlp_weight,
                min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
                cta_active=cta_active_now,
                sleeve_expected_apr=lockup_expected_apr,
                zero_position_sleeves=lockup_zero_pos,
                min_tier0_floor_under_lockup=lockup_t0_floor,
            )
        return out_cl

    eff_dust_unwind_threshold = max(
        0.005,
        float(cfg.dust_unwind_full_threshold_weight),
        (float(cfg.max_rebalance_step_weight) + 0.015) if float(cfg.max_rebalance_step_weight) > 0.0 else 0.0,
    )
    planned_exec_weights = dict(exec_target_weights)
    planned_dust_unwinds: list[str] = []
    if not is_initial and not risk_emergency_breach:
        xs_exempt_keys = (
            {k_xs for k_xs, cl_name in SLEEVE_RISK_CLUSTERS.items() if cl_name == "xs_momentum_cluster"}
            if xs_cluster_cap_breach
            else set()
        )
        dd_exempt_keys = (
            {
                s_name
                for s_name in sleeves
                if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(s_name, 0.0) > 0.005
                and as_float((sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
            }
            if dd_stop_breach
            else set()
        )
        cusum_exempt_keys = (
            {
                sk
                for sk in quarantined_sleeves_set
                if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(sk, 0.0) > 0.005
                and actual_weights.get(sk, 0.0) > max(0.0, as_float(target_weights.get(sk), 0.0)) + 0.005
            }
            if cusum_quarantine_breach
            else set()
        )
        cap_exempt_keys = frozenset(
            {
                k_ex
                for k_ex, breached in (
                    ("crisis_cta", cta_cap_breach),
                    ("hlp_savings_reserve", hlp_cap_breach),
                    ("spot_perp_paper", hlp_cap_breach),
                    ("promoted_alpha_pool_paper", promoted_pool_cap_breach),
                )
                if breached
            }
            | xs_exempt_keys
            | dd_exempt_keys
            | cusum_exempt_keys
            | zero_cap_breach_sleeves
        )
        planned_exec_weights, planned_dust_unwinds = _apply_single_step_unwind_cap(
            planned_exec_weights,
            actual_weights,
            max_single_step_unwind_frac=cfg.max_single_step_unwind_frac,
            dust_unwind_full_threshold_weight=eff_dust_unwind_threshold,
            hlp_lockup_active=hlp_lockup_active,
            locked_floor_weights={"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None,
            exempt_keys=cap_exempt_keys,
        )
        if cfg.max_rebalance_step_weight > 0.0:
            planned_exec_weights = _apply_symmetric_step_clamp(
                planned_exec_weights,
                exempt_decrease_keys=cap_exempt_keys,
                skip_keys=set(planned_dust_unwinds),
            )

    # Compute genuine current-rebalance cross-sleeve coin flow netting (never from stale prior-holdings overlap)
    flow_netting: dict[str, Any] = {
        "gross_flow_notional_usd": 0.0,
        "net_flow_notional_usd": 0.0,
        "matched_one_way_notional_usd": 0.0,
        "netted_offset_usd": 0.0,
        "netted_notional_usd": 0.0,
        "netting_efficiency_pct": 0.0,
        "estimated_fee_savings_usd": 0.0,
        "per_coin": [],
    }
    if not is_initial and gross_before_rebal > 0.0:
        try:
            cand_target_alloc = {k: gross_before_rebal * w for k, w in planned_exec_weights.items()}
            flow_netting = compute_rebalance_flow_netting(
                data_root,
                prev_alloc_usd=alloc_usd,
                target_alloc_usd=cand_target_alloc,
                cta_state={"weights": cta_snap["weights"]},
                prev_cta_state=cta_state,
                est_fee_bps=cfg.rebalance_cost_bps,
            )
        except Exception as exc:
            # Intentional broad catch: flow netting is an optional cost optimization; the un-netted plan stays in force.
            logger.warning("autopilot_rebalance_flow_netting_failed: %s", safe_exc_summary(exc))

    def _sleeve_rebal_bps(k_name: str) -> float:
        if cfg.use_sleeve_maker_rebalance_costs:
            return min(cfg.rebalance_cost_bps, SLEEVE_REBALANCE_COST_BPS.get(k_name, cfg.rebalance_cost_bps))
        return cfg.rebalance_cost_bps

    _reserve_leg_keys = ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
    _min_cost_dep = max(0.0, min(1.0, float(cfg.min_rebalance_cost_deployed_frac)))

    def _eff_traded_dep_frac(k_name: str, tgt_v: float, act_v: float) -> float:
        dep_raw = max(0.0, min(1.0, as_float((sleeves.get(k_name) or {}).get("deployed_frac"), 1.0)))
        if cfg.sweep_all_idle_cash and tgt_v < act_v - 1e-9:
            return dep_raw
        return max(_min_cost_dep, dep_raw)

    def _compute_netting_savings_on_cost_basis(
        *,
        naive_cost_usd: float,
        tgt_w: dict[str, float],
        act_w: dict[str, float],
        netting_doc: dict[str, Any],
    ) -> float:
        """Normalize exposure-based netting savings onto the allocation-based cost basis.

        When sleeves hold >1 HyperCore leg per $1 of allocation (e.g. Stat-Arb 2 legs vs CEXxDEX 1 leg),
        subtracting raw flow savings from allocation-based naive cost could zero out fees even while
        residual unnetted orders remain. Scaling the cap by ``part_cost_usd * (netted_offset / gross_flow)``
        guarantees partial netting leaves proportional fees on residual trades.
        """
        raw_savings = max(0.0, as_float(netting_doc.get("estimated_fee_savings_usd")))
        if naive_cost_usd <= 0.0 or raw_savings <= 0.0:
            return 0.0
        gross_flow = max(0.0, as_float(netting_doc.get("gross_flow_notional_usd")))
        netted_offset = max(0.0, as_float(netting_doc.get("netted_offset_usd")))
        if gross_flow <= 1e-6 or netted_offset <= 1e-6:
            return 0.0
        eff_frac = max(0.0, min(1.0, netted_offset / gross_flow))
        part_raw = netting_doc.get("participating_sleeves")
        if isinstance(part_raw, list) and part_raw:
            part_set = {str(s) for s in part_raw}
            part_cost_raw = 0.5 * sum(
                gross_before_rebal
                * abs(tgt_w.get(k, 0.0) - act_w.get(k, 0.0))
                * _eff_traded_dep_frac(k, tgt_w.get(k, 0.0), act_w.get(k, 0.0))
                * (_sleeve_rebal_bps(k) / 1e4)
                for k in set(tgt_w) | set(act_w)
                if k in part_set
                and k not in _reserve_leg_keys
            )
            part_cost_usd = min(naive_cost_usd, part_cost_raw)
        else:
            part_cost_usd = naive_cost_usd
        return round(min(raw_savings, part_cost_usd * eff_frac), 4)

    est_naive_cost_usd = (
        0.5
        * sum(
            gross_before_rebal
            * abs(planned_exec_weights[k] - actual_weights.get(k, 0.0))
            * _eff_traded_dep_frac(k, planned_exec_weights[k], actual_weights.get(k, 0.0))
            * (_sleeve_rebal_bps(k) / 1e4)
            for k in planned_exec_weights
            if k not in _reserve_leg_keys
        )
        if not is_initial
        else 0.0
    )
    est_flow_netting_savings_usd = _compute_netting_savings_on_cost_basis(
        naive_cost_usd=est_naive_cost_usd,
        tgt_w=planned_exec_weights,
        act_w=actual_weights,
        netting_doc=flow_netting,
    )
    est_rebal_cost_usd = max(0.0, est_naive_cost_usd - est_flow_netting_savings_usd)

    delta_expected_daily_net_carry_usd = 0.0
    payback_uncertainty_diag: dict[str, Any] = {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": 0.0,
        "adjusted_delta_daily_usd": 0.0,
        "increased_sleeve_adjustments": {},
    }
    if not is_initial and gross_before_rebal > 0.0:
        delta_expected_daily_net_carry_usd, payback_uncertainty_diag = compute_rebalance_expected_daily_carry_usd(
            actual_weights,
            planned_exec_weights,
            sleeves,
            gross_equity_usd=gross_before_rebal,
            cfg=cfg,
            tier0_apr_pct=tier0_apr_cta,
        )
    expected_7d_yield_uplift_usd = round(delta_expected_daily_net_carry_usd * 7.0, 4)
    rebalance_payback_days_est = (
        round(est_rebal_cost_usd / delta_expected_daily_net_carry_usd, 2)
        if (est_rebal_cost_usd > 0.01 and delta_expected_daily_net_carry_usd > 1e-9)
        else None
    )

    rebal_payback_ok = True
    policy_floor_cold_start_payback_override = False
    point_delta_expected_daily_net_carry_usd = as_float(
        payback_uncertainty_diag.get("point_delta_daily_usd"),
        delta_expected_daily_net_carry_usd,
    )
    if (
        not is_initial
        and not risk_emergency_breach
        and (cfg.max_rebalance_payback_days > 0.0 or cfg.min_rebalance_gain_to_cost_ratio > 0.0)
        and deadband_triggered
    ):
        if est_rebal_cost_usd > 0.01:
            uplift_d = delta_expected_daily_net_carry_usd
            gain_horizon_d = (
                max(1.0, float(cfg.rebalance_gain_horizon_days), float(cfg.reserve_to_alpha_gain_horizon_days))
                if (is_reserve_to_alpha and cfg.reserve_to_alpha_gain_horizon_days > 0.0)
                else max(1.0, float(cfg.rebalance_gain_horizon_days))
            )
            eff_max_payback_d = (
                max(
                    float(cfg.max_rebalance_payback_days),
                    gain_horizon_d / max(float(cfg.min_rebalance_gain_to_cost_ratio), 1.0),
                )
                if (
                    is_reserve_to_alpha
                    and cfg.reserve_to_alpha_gain_horizon_days > 0.0
                    and cfg.max_rebalance_payback_days > 0.0
                )
                else float(cfg.max_rebalance_payback_days)
            )
            payback_ok = (
                (uplift_d > 0.0 and (est_rebal_cost_usd / uplift_d) < eff_max_payback_d)
                if eff_max_payback_d > 0.0
                else True
            )
            gain_ratio_ok = (
                (gain_horizon_d * uplift_d >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd)
                if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                else True
            )
            min_7d_uplift_ok = (7.0 * uplift_d >= 2.0 * est_rebal_cost_usd)
            rebal_payback_ok = payback_ok and gain_ratio_ok and min_7d_uplift_ok
            # Break the brand-new-epoch / cold-start policy-floor deadlock: when an explicit
            # policy-floor alpha sleeve sits at ~0% actual weight (e.g. freshly upgraded RL ensemble
            # with obs_days <= 1 whose uncertainty LCB collapses to Tier-0 < Yield Stack APR), allow
            # controlled step-clamped entry if the honest point-estimate carry uplift strictly
            # clears BOTH the payback-days and gain-to-cost hurdles and the sleeve is healthy.
            if (
                not rebal_payback_ok
                and cfg.enable_policy_floor_fast_path
                and cfg.enable_uncertainty_adjusted_payback
                and point_delta_expected_daily_net_carry_usd > 1e-9
            ):
                has_cold_start_policy_floor_sleeve = any(
                    post_ewma_floors.get(k, 0.0) >= 0.03
                    and (post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                    and actual_weights.get(k, 0.0) < 0.5 * post_ewma_floors.get(k, 0.0)
                    and planned_exec_weights.get(k, 0.0) >= 0.03
                    and k not in quarantined_sleeves_set
                    and as_float(cusum_budget_scales_tick.get(k), 1.0) >= 0.75
                    and int(as_float((sleeves.get(k) or {}).get("positions_count"), 0.0)) > 0
                    and as_float((sleeves.get(k) or {}).get("trailing_dd_pct"), 0.0) < cfg.sleeve_dd_stop_pct
                    and as_float((sleeves.get(k) or {}).get("equity_usd"), 0.0)
                    >= _sleeve_health_baseline_equity_usd(sleeves.get(k) or {}, 0.0) * 0.995
                    for k in _alpha_sleeve_keys
                )
                if has_cold_start_policy_floor_sleeve:
                    pt_payback_ok = (
                        (est_rebal_cost_usd / point_delta_expected_daily_net_carry_usd) < eff_max_payback_d
                        if eff_max_payback_d > 0.0
                        else True
                    )
                    pt_gain_ratio_ok = (
                        (gain_horizon_d * point_delta_expected_daily_net_carry_usd >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd)
                        if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                        else True
                    )
                    if pt_payback_ok and pt_gain_ratio_ok:
                        rebal_payback_ok = True
                        policy_floor_cold_start_payback_override = True
        else:
            # Close the zero-cost negative-carry loophole: even a 0-fee transfer must not
            # degrade expected daily carry (except activating an under-floor Crisis-CTA hedge).
            cta_floor_eff_pb = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
            cta_floor_funding = bool(
                cta_active_now
                and cta_floor_eff_pb > 0.0
                and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff_pb - 0.005
                and exec_target_weights.get("crisis_cta", 0.0) > actual_weights.get("crisis_cta", 0.0) + 0.005
            )
            rebal_payback_ok = (delta_expected_daily_net_carry_usd > 1e-9) or cta_floor_funding

    is_zero_cost_carry_uplift = (
        (not is_initial)
        and est_rebal_cost_usd <= 0.01
        and delta_expected_daily_net_carry_usd > 0.0
        and cfg.zero_cost_rebalance_min_interval_hours > 0.0
    )
    eff_rebal_cooldown_ok = rebal_cooldown_ok
    eff_deadband_triggered = deadband_triggered
    if is_zero_cost_carry_uplift:
        zc_eff_h = max(0.0, float(cfg.zero_cost_rebalance_min_interval_hours) - min(eff_jitter_h, 0.25 * float(cfg.zero_cost_rebalance_min_interval_hours)))
        eff_rebal_cooldown_ok = last_rebal_ms <= 0 or ((ts_ms - last_rebal_ms) / 3_600_000.0) >= zc_eff_h
        if cfg.zero_cost_rebalance_deadband_pct > 0.0:
            eff_deadband_triggered = deadband_triggered or (max_drift_pct >= cfg.zero_cost_rebalance_deadband_pct)

    # Safe asymmetric policy-floor / newly activated sleeve fast-path (>=6h, non-reversing within 12h, <=1d payback, >=5x 7d gain/cost)
    eff_fp_uplift_d = (
        point_delta_expected_daily_net_carry_usd
        if policy_floor_cold_start_payback_override
        else delta_expected_daily_net_carry_usd
    )
    eff_fp_payback_d = (
        round(est_rebal_cost_usd / eff_fp_uplift_d, 2)
        if (est_rebal_cost_usd > 0.01 and eff_fp_uplift_d > 1e-9)
        else rebalance_payback_days_est
    )
    if (
        cfg.enable_policy_floor_fast_path
        and not is_initial
        and not hard_breach
        and not eff_rebal_cooldown_ok
        and eff_deadband_triggered
        and rebal_payback_ok
        and (hours_since_last_rebal is None or hours_since_last_rebal >= 6.0)
        and eff_fp_uplift_d > 0.0
    ):
        fp_cost_ok = est_rebal_cost_usd <= 0.01 or (
            eff_fp_payback_d is not None
            and eff_fp_payback_d <= 1.0
            and (7.0 * eff_fp_uplift_d) >= (5.0 * est_rebal_cost_usd)
        )
        prev_deltas = state.get("last_rebalance_deltas") if isinstance(state.get("last_rebalance_deltas"), dict) else {}
        if not prev_deltas and hours_since_last_rebal is not None and hours_since_last_rebal < 12.0:
            rebal_pq_fp = rebal_path
            if rebal_pq_fp.is_file():
                try:
                    _rb_df = pd.read_parquet(rebal_pq_fp)
                    if not _rb_df.empty:
                        _last_rb = _rb_df.iloc[-1]
                        _bw = json.loads(str(_last_rb.get("before_weights_json") or "{}"))
                        _aw = json.loads(str(_last_rb.get("after_weights_json") or "{}"))
                        if isinstance(_bw, dict) and isinstance(_aw, dict):
                            prev_deltas = {
                                k: as_float(_aw.get(k), 0.0) - as_float(_bw.get(k), 0.0)
                                for k in (set(_bw) | set(_aw))
                            }
                except Exception:
                    prev_deltas = {}
        reverses_recent = False
        if hours_since_last_rebal is not None and hours_since_last_rebal < 12.0 and prev_deltas:
            for dk in set(exec_target_weights) | set(actual_weights):
                cur_d = exec_target_weights.get(dk, 0.0) - actual_weights.get(dk, 0.0)
                prev_d = as_float(prev_deltas.get(dk), 0.0)
                if abs(cur_d) >= 0.005 and abs(prev_d) >= 0.005 and (cur_d * prev_d) < 0.0:
                    reverses_recent = True
                    break
        cta_floor_eff = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
        cta_under_floor = (
            cta_active_now
            and cta_floor_eff > 0.0
            and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff - 0.01
            and exec_target_weights.get("crisis_cta", 0.0) >= actual_weights.get("crisis_cta", 0.0) + 0.01
        )
        new_alpha_deploy = any(
            (
                actual_weights.get(k, 0.0) <= 0.005
                and exec_target_weights.get(k, 0.0) >= 0.03
            )
            or (
                policy_floor_cold_start_payback_override
                and (post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                and actual_weights.get(k, 0.0) < 0.5 * post_ewma_floors.get(k, 0.0)
                and exec_target_weights.get(k, 0.0) >= actual_weights.get(k, 0.0) + 0.03
            )
            for k in _alpha_sleeve_keys
        )
        if fp_cost_ok and (not reverses_recent) and (cta_under_floor or new_alpha_deploy):
            eff_rebal_cooldown_ok = True

    # Universal <6h anti-ping-pong reversal guard: never reverse a prior rebalance delta within 6h on weight_drift
    _prev_deltas_guard = state.get("last_rebalance_deltas") if isinstance(state.get("last_rebalance_deltas"), dict) else {}
    if not _prev_deltas_guard and not is_initial and hours_since_last_rebal is not None and hours_since_last_rebal < 12.0:
        _rebal_pq_fp_g = rebal_path
        if _rebal_pq_fp_g.is_file():
            try:
                _rb_df_g = pd.read_parquet(_rebal_pq_fp_g)
                if not _rb_df_g.empty:
                    _last_rb_g = _rb_df_g.iloc[-1]
                    _bw_g = json.loads(str(_last_rb_g.get("before_weights_json") or "{}"))
                    _aw_g = json.loads(str(_last_rb_g.get("after_weights_json") or "{}"))
                    if isinstance(_bw_g, dict) and isinstance(_aw_g, dict):
                        _prev_deltas_guard = {
                            k: as_float(_aw_g.get(k), 0.0) - as_float(_bw_g.get(k), 0.0)
                            for k in (set(_bw_g) | set(_aw_g))
                        }
            except Exception:
                _prev_deltas_guard = {}
    reverses_within_6h = False
    if not is_initial and hours_since_last_rebal is not None and hours_since_last_rebal < 6.0 and _prev_deltas_guard:
        for dk in set(planned_exec_weights) | set(actual_weights):
            cur_d = planned_exec_weights.get(dk, 0.0) - actual_weights.get(dk, 0.0)
            prev_d = as_float(_prev_deltas_guard.get(dk), 0.0)
            if abs(cur_d) >= 0.005 and abs(prev_d) >= 0.005 and (cur_d * prev_d) < 0.0:
                reverses_within_6h = True
                break
    if reverses_within_6h and not hard_breach:
        eff_rebal_cooldown_ok = False

    normal_rebal_due = (not cb_halted) and eff_rebal_cooldown_ok and rebal_payback_ok and eff_deadband_triggered

    # Priority 1: Decouple de-risking from blocked re-investment ("clamp deadlock" fix).
    # When an active destination sleeve fails payback_hurdle_failed, unconditionally de-risk
    # over-target underwater / bleeding / zero-capped donor sleeves into Central Treasury reserves.
    derisk_blocked_payback_donors: set[str] = set()
    if (
        not is_initial
        and not nav_guard_triggered
        and not cb_halted
        and not hard_breach
        and not normal_rebal_due
        and eff_deadband_triggered
        and eff_rebal_cooldown_ok
        and not rebal_payback_ok
    ):
        has_blocked_alpha_dest = any(
            planned_exec_weights.get(dk, 0.0) > actual_weights.get(dk, 0.0) + 0.005
            for dk in _alpha_sleeve_keys
        )
        has_fee_churn_donor = any(
            bool((sleeves.get(sk) or {}).get("fee_churn_warning", False))
            and max(0.0, as_float(actual_weights.get(sk), 0.0)) > max(0.0, as_float(planned_exec_weights.get(sk), 0.0)) + 0.005
            for sk in _alpha_sleeve_keys
        )
        if has_blocked_alpha_dest or has_fee_churn_donor:
            for sk in _alpha_sleeve_keys:
                act_sk = max(0.0, as_float(actual_weights.get(sk), 0.0))
                tgt_sk = max(0.0, as_float(planned_exec_weights.get(sk), 0.0))
                if act_sk <= tgt_sk + 0.005 or sk not in sleeves:
                    continue
                s_inf_dr = sleeves.get(sk) or {}
                base_eq_dr = _sleeve_health_baseline_equity_usd(
                    s_inf_dr, as_float(s_inf_dr.get("starting_capital_usd"), 0.0)
                )
                eq_dr = as_float(s_inf_dr.get("equity_usd"), base_eq_dr)
                underwater_dr = base_eq_dr > 0.0 and eq_dr < base_eq_dr * 0.999
                flat_idle_dr = (
                    as_int(s_inf_dr.get("positions_count"), 0) == 0
                    and as_float(s_inf_dr.get("deployed_frac"), 0.0) <= 1e-6
                )
                fee_churn_dr = bool(s_inf_dr.get("fee_churn_warning", False))
                is_degraded_donor = (
                    tgt_sk <= 1e-6
                    or as_float(_tick_hard_caps.get(sk), 1.0) <= 1e-6
                    or sk in quarantined_sleeves_set
                    or as_float(cusum_budget_scales_tick.get(sk), 1.0) < 1.0 - 1e-6
                    or sk in bleeding_scaleup_blocks
                    or underwater_dr
                    or flat_idle_dr
                    or fee_churn_dr
                )
                if is_degraded_donor:
                    derisk_blocked_payback_donors.add(sk)
    derisk_blocked_payback_only = bool(derisk_blocked_payback_donors)

    should_rebalance = (not nav_guard_triggered) and (
        (is_initial and not cb_halted)
        or normal_rebal_due
        or hard_breach
        or derisk_blocked_payback_only
    )

    rebalance_skip_reason = ""
    if not should_rebalance and not is_initial:
        if nav_guard_triggered:
            rebalance_skip_reason = "nav_guard_triggered"
        elif hlp_lockup_blocked_w > 1e-6 and model_deadband_triggered and not eff_deadband_triggered:
            rebalance_skip_reason = "hlp_lockup_active"
        elif eff_deadband_triggered and cb_halted and not hard_breach:
            rebalance_skip_reason = "circuit_breaker_halted"
        elif eff_deadband_triggered and not eff_rebal_cooldown_ok and not hard_breach:
            rebalance_skip_reason = "cooldown_active"
        elif eff_deadband_triggered and eff_rebal_cooldown_ok and not rebal_payback_ok and not hard_breach:
            rebalance_skip_reason = "payback_hurdle_failed"
    if rebalance_skip_reason:
        skip_counts_map = dict(state.get("rebalance_skip_counts") or {})
        skip_counts_map[rebalance_skip_reason] = as_int(skip_counts_map.get(rebalance_skip_reason), 0) + 1
        state["rebalance_skip_counts"] = skip_counts_map

    rebal_cost_usd = 0.0
    rebal_turnover = 0.0
    rebal_reason = ""
    tail_sweep_usd = 0.0
    dust_unwound_sleeves: list[str] = []
    actual_flow_netting: dict[str, Any] = flow_netting
    rebal_flow_netting_savings_usd = est_flow_netting_savings_usd
    scoped_cap_remediation_only = False
    if should_rebalance:
        eff_target_weights = dict(exec_target_weights)
        if (soft_cap_breach or derisk_blocked_payback_only) and not normal_rebal_due and not is_initial:
            scoped_cap_remediation_only = True
            # Scope non-emergency single-sleeve cap excesses or decoupled de-risking trims strictly
            # to the breaching/degraded sleeve(s) instead of snapping unrelated alpha sleeves.
            scoped = {k: max(0.0, as_float(actual_weights.get(k), 0.0)) for k in set(exec_target_weights) | set(actual_weights)}
            freed_w = 0.0
            if cta_cap_breach and scoped.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight:
                cta_cut = scoped["crisis_cta"] - eff_cfg.max_directional_weight
                scoped["crisis_cta"] = eff_cfg.max_directional_weight
                freed_w += cta_cut
            if hlp_cap_breach:
                cur_lt_hlp = scoped.get("hlp_savings_reserve", 0.0) + scoped.get("spot_perp_paper", 0.0) * internal_hlp_share
                excess_hlp = max(0.0, cur_lt_hlp - eff_cfg.max_hlp_reserve_weight)
                if excess_hlp > 1e-6:
                    hlp_floor_sc = locked_hlp_weight if hlp_lockup_active else 0.0
                    hlp_avail_sc = max(0.0, scoped.get("hlp_savings_reserve", 0.0) - hlp_floor_sc)
                    take_hlp_sc = min(excess_hlp, hlp_avail_sc)
                    if take_hlp_sc > 1e-6:
                        scoped["hlp_savings_reserve"] -= take_hlp_sc
                        freed_w += take_hlp_sc
                        excess_hlp -= take_hlp_sc
                if excess_hlp > 1e-6 and internal_hlp_share > 1e-6 and scoped.get("spot_perp_paper", 0.0) > 1e-6:
                    sp_cut = min(scoped["spot_perp_paper"], excess_hlp / internal_hlp_share)
                    scoped["spot_perp_paper"] -= sp_cut
                    freed_w += sp_cut
            if xs_cluster_cap_breach and eff_cfg.max_xs_cluster_weight > 0.0:
                xs_cut = _enforce_xs_cluster_cap_on_weights(
                    scoped,
                    max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight,
                    quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves),
                )
                freed_w += xs_cut
            if promoted_pool_cap_breach:
                cur_pap = max(0.0, as_float(scoped.get("promoted_alpha_pool_paper"), 0.0))
                if cur_pap > pap_grad_cap_tick + 1e-6:
                    scoped["promoted_alpha_pool_paper"] = pap_grad_cap_tick
                    freed_w += cur_pap - pap_grad_cap_tick
            if dd_stop_breach:
                for sk in list(scoped.keys()):
                    if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        continue
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    if cur_sk > 0.005 and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct:
                        tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                        if cur_sk > tgt_sk + 1e-6:
                            scoped[sk] = tgt_sk
                            freed_w += cur_sk - tgt_sk
            if cusum_quarantine_breach:
                for sk in sorted(quarantined_sleeves_set):
                    if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        continue
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                    if cur_sk > 0.005 and cur_sk > tgt_sk + 0.005:
                        scoped[sk] = tgt_sk
                        freed_w += cur_sk - tgt_sk
            if readiness_zero_cap_breach:
                for sk in sorted(zero_cap_breach_sleeves):
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    if cur_sk > 1e-6:
                        scoped[sk] = 0.0
                        freed_w += cur_sk
            if derisk_blocked_payback_only:
                for sk in sorted(derisk_blocked_payback_donors):
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    tgt_sk = min(cur_sk, max(0.0, as_float(planned_exec_weights.get(sk), 0.0)))
                    if cur_sk > tgt_sk + 1e-6:
                        scoped[sk] = tgt_sk
                        freed_w += cur_sk - tgt_sk
            if freed_w > 1e-6:
                t0_info_sc = sleeves.get("tier0_lending_reserve") or {}
                eff_ys_cap_sc = _effective_yield_stack_cap(eff_cfg, t0_info_sc)
                ys_cur_sc = scoped.get("hyperevm_yield_stack", 0.0)
                ys_apr_sc, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_sc, max(eff_ys_cap_sc, ys_cur_sc, 0.05))
                if (
                    eff_ys_cap_sc > ys_cur_sc + 1e-6
                    and bool(t0_info_sc.get("yield_stack_healthy", False))
                    and ys_apr_sc > max(eff_cfg.yield_stack_min_apr_pct, tier0_apr_cta)
                ):
                    add_ys_sc = min(freed_w, eff_ys_cap_sc - ys_cur_sc)
                    scoped["hyperevm_yield_stack"] = ys_cur_sc + add_ys_sc
                    freed_w -= add_ys_sc
                if freed_w > 1e-6:
                    scoped["tier0_lending_reserve"] = scoped.get("tier0_lending_reserve", 0.0) + freed_w
            t0_info_sc_p = sleeves.get("tier0_lending_reserve") or {}
            sc_caps = {
                "crisis_cta": max(0.0, float(eff_cfg.max_directional_weight)),
                "hyperevm_yield_stack": _effective_yield_stack_cap(eff_cfg, t0_info_sc_p),
            }
            if promoted_pool_cap_breach:
                sc_caps["promoted_alpha_pool_paper"] = pap_grad_cap_tick
            if cusum_quarantine_breach:
                for qk in quarantined_sleeves_set:
                    if qk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        sc_caps[qk] = min(
                            max(0.0, as_float(scoped.get(qk), 0.0)),
                            max(0.0, as_float(exec_target_weights.get(qk), 0.0)),
                        )
            if readiness_zero_cap_breach:
                for zk in zero_cap_breach_sleeves:
                    sc_caps[zk] = 0.0
            if derisk_blocked_payback_only:
                for dk in derisk_blocked_payback_donors:
                    sc_caps[dk] = min(
                        max(0.0, as_float(scoped.get(dk), 0.0)),
                        max(0.0, as_float(planned_exec_weights.get(dk), 0.0)),
                    )
            sc_floors = {"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None
            eff_target_weights = _project_capped_simplex_weights(
                scoped,
                caps=sc_caps,
                floors=sc_floors,
                max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight if xs_cluster_cap_breach else 0.0,
                xs_quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves) if xs_cluster_cap_breach else None,
            )
        if cb_halted and hard_breach and not is_initial:
            # Never increase trading-sleeve allocations while circuit breaker is halted
            for tk in _trading_sleeve_keys:
                eff_target_weights[tk] = min(eff_target_weights.get(tk, 0.0), actual_weights.get(tk, 0.0))
            hlp_cap_cb = max(
                0.0, eff_cfg.max_hlp_reserve_weight - eff_target_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
            )
            hlp_min_cb = actual_weights.get("hlp_savings_reserve", 0.0) if hlp_lockup_active else 0.0
            eff_target_weights["hlp_savings_reserve"] = max(
                hlp_min_cb, min(eff_target_weights.get("hlp_savings_reserve", 0.0), hlp_cap_cb)
            )
            other_sum = sum(v for k, v in eff_target_weights.items() if k != "tier0_lending_reserve")
            eff_target_weights["tier0_lending_reserve"] = round(max(0.0, 1.0 - other_sum), 4)
            eff_target_weights, _ = _apply_hlp_lockup_constraint(
                eff_target_weights,
                actual_weights,
                hlp_lockup_active=hlp_lockup_active,
                max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
                internal_hlp_share=internal_hlp_share,
                locked_hlp_weight=locked_hlp_weight,
                min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
                cta_active=cta_active_now,
            )
        if not is_initial:
            if (not hard_breach and not derisk_blocked_payback_only) or (soft_cap_breach and normal_rebal_due):
                eff_target_weights = dict(planned_exec_weights)
                dust_unwound_sleeves = list(planned_dust_unwinds)
            else:
                eff_target_weights, dust_unwound_sleeves = _apply_single_step_unwind_cap(
                    eff_target_weights,
                    actual_weights,
                    max_single_step_unwind_frac=1.0,
                    dust_unwind_full_threshold_weight=eff_dust_unwind_threshold,
                    hlp_lockup_active=hlp_lockup_active,
                    locked_floor_weights={"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None,
                )
                if cfg.max_rebalance_step_weight > 0.0 and not (cb_halted or reserve_floor_breach):
                    breach_exempt_dec = {
                        sk
                        for sk in eff_target_weights
                        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                        and (
                            (sk == "crisis_cta" and cta_cap_breach)
                            or (sk == "spot_perp_paper" and hlp_cap_breach)
                            or (SLEEVE_RISK_CLUSTERS.get(sk) == "xs_momentum_cluster" and xs_cluster_cap_breach)
                            or (
                                cfg.enable_sleeve_dd_brake
                                and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
                            )
                            or (cusum_quarantine_breach and sk in quarantined_sleeves_set)
                            or (readiness_zero_cap_breach and sk in zero_cap_breach_sleeves)
                        )
                    }
                    eff_target_weights = _apply_symmetric_step_clamp(
                        eff_target_weights,
                        exempt_decrease_keys=breach_exempt_dec,
                        skip_keys=set(dust_unwound_sleeves),
                    )
            # Cap any single-step HLP inflow strictly to <= target_hlp_reserve_weight and 24h rolling inflow cap
            cur_hlp_w_rebal = max(0.0, as_float(actual_weights.get("hlp_savings_reserve"), 0.0))
            tgt_hlp_w_rebal = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
            if tgt_hlp_w_rebal > cur_hlp_w_rebal + 1e-9:
                sp_hlp_used = max(0.0, as_float(eff_target_weights.get("spot_perp_paper"), 0.0)) * internal_hlp_share
                max_hlp_target_inflow = max(
                    cur_hlp_w_rebal,
                    min(
                        eff_cfg.target_hlp_reserve_weight,
                        max(0.0, eff_cfg.max_hlp_reserve_weight - sp_hlp_used),
                    ),
                )
                daily_capped_hlp_w = tgt_hlp_w_rebal
                if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                    recent_24h_hlp_usd = sum(
                        max(0.0, as_float(t.get("amount_usd")))
                        for t in hlp_tranches
                        if isinstance(t, dict)
                        and as_int(t.get("ts_ms"), 0) > 0
                        and (ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                    )
                    rem_daily_hlp_usd = max(
                        0.0,
                        eff_cfg.max_daily_hlp_inflow_weight * max(gross_before_rebal, 1.0) - recent_24h_hlp_usd,
                    )
                    daily_capped_hlp_w = cur_hlp_w_rebal + rem_daily_hlp_usd / max(gross_before_rebal, 1.0)
                capped_hlp_w = min(
                    tgt_hlp_w_rebal,
                    cur_hlp_w_rebal + max(0.0, eff_cfg.target_hlp_reserve_weight),
                    max_hlp_target_inflow,
                    daily_capped_hlp_w,
                )
                if tgt_hlp_w_rebal > capped_hlp_w + 1e-9:
                    hlp_overflow_w = round(tgt_hlp_w_rebal - capped_hlp_w, 4)
                    eff_target_weights["hlp_savings_reserve"] = round(capped_hlp_w, 4)
                    eff_target_weights["tier0_lending_reserve"] = round(
                        eff_target_weights.get("tier0_lending_reserve", 0.0) + hlp_overflow_w, 4
                    )
        elif eff_cfg.max_daily_hlp_inflow_weight > 0.0:
            init_hlp_w = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
            if init_hlp_w > eff_cfg.max_daily_hlp_inflow_weight + 1e-9:
                init_cap_w = round(eff_cfg.max_daily_hlp_inflow_weight, 4)
                eff_target_weights["hlp_savings_reserve"] = init_cap_w
                eff_target_weights["tier0_lending_reserve"] = round(
                    eff_target_weights.get("tier0_lending_reserve", 0.0) + (init_hlp_w - init_cap_w), 4
                )
        rebal_turnover = 0.5 * sum(abs(eff_target_weights[k] - actual_weights.get(k, 0.0)) for k in eff_target_weights)
        if is_initial:
            # Bootstrap turnover into trading sleeves (sized off full initial gross capital; optionally
            # scaled by deployed_frac in prod so flat sleeves do not pay phantom entry fees).
            # HLP, Yield Stack & Tier-0 lending are vault/lending deposits; CTA entry cost was charged above.
            boot_cost = sum(
                prev_gross
                * w
                * (
                    max(_min_cost_dep, min(1.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
                    if cfg.scale_bootstrap_by_deployed_frac
                    else 1.0
                )
                * (_sleeve_rebal_bps(k) / 1e4)
                for k, w in eff_target_weights.items()
                if k not in _reserve_leg_keys
            )
            rebal_cost_usd = round(boot_cost, 4)
            rebal_flow_netting_savings_usd = 0.0
        else:
            # HLP/lending transfers and undeployed flat-sleeve cash carry 0 bps trading fee;
            # CTA turnover is already charged separately via cta_cost_ret.
            raw_rebal_cost = 0.5 * sum(
                gross_before_rebal
                * abs(eff_target_weights[k] - actual_weights.get(k, 0.0))
                * _eff_traded_dep_frac(k, eff_target_weights[k], actual_weights.get(k, 0.0))
                * (_sleeve_rebal_bps(k) / 1e4)
                for k in eff_target_weights
                if k not in _reserve_leg_keys
            )
            try:
                eff_target_alloc = {k: gross_before_rebal * w for k, w in eff_target_weights.items()}
                actual_flow_netting = compute_rebalance_flow_netting(
                    data_root,
                    prev_alloc_usd=alloc_usd,
                    target_alloc_usd=eff_target_alloc,
                    cta_state={"weights": cta_snap["weights"]},
                    prev_cta_state=cta_state,
                    est_fee_bps=cfg.rebalance_cost_bps,
                )
            except Exception:
                actual_flow_netting = flow_netting
            rebal_flow_netting_savings_usd = _compute_netting_savings_on_cost_basis(
                naive_cost_usd=raw_rebal_cost,
                tgt_w=eff_target_weights,
                act_w=actual_weights,
                netting_doc=actual_flow_netting,
            )
            rebal_cost_usd = round(max(0.0, raw_rebal_cost - rebal_flow_netting_savings_usd), 4)
        prev_hlp_usd_before_rebal = as_float(alloc_usd.get("hlp_savings_reserve"))
        if is_initial:
            base_eq = max(prev_gross - rebal_cost_usd, 1.0)
            alloc_usd = _allocate_exact_usd(base_eq, eff_target_weights)
            if cta_entry_cost > 0 and "crisis_cta" in alloc_usd:
                alloc_usd["crisis_cta"] = round(max(0.0, alloc_usd["crisis_cta"] - cta_entry_cost), 4)
            post_eq = sum(alloc_usd.values())
            hlp_dep_init = as_float(alloc_usd.get("hlp_savings_reserve"))
            if hlp_dep_init > 1e-6:
                hlp_last_deposit_ts_ms = ts_ms
                hlp_tranches = [{"ts_ms": ts_ms, "amount_usd": round(hlp_dep_init, 4)}]
        else:
            post_eq = max(gross_before_rebal - rebal_cost_usd, 1.0)
            def _allocate_with_pinned_hlp(pinned_usd: float) -> tuple[dict[str, float], dict[str, float]]:
                pinned_w = min(1.0, max(0.0, pinned_usd / max(post_eq, 1.0)))
                rem_eq = max(0.0, post_eq - pinned_usd)
                proj_caps = _build_projection_caps(
                    eff_target_weights,
                    sleeves,
                    cfg=eff_cfg,
                    internal_hlp_share=internal_hlp_share,
                    cusum_budget_scales=cusum_budget_scales_tick,
                )
                proj_w = _project_capped_simplex_weights(
                    {**eff_target_weights, "hlp_savings_reserve": pinned_w},
                    caps=proj_caps,
                    floors={"hlp_savings_reserve": pinned_w},
                    fixed_keys={"hlp_savings_reserve"},
                    max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight,
                )
                other_w = {k: max(0.0, float(v)) for k, v in proj_w.items() if k != "hlp_savings_reserve"}
                other_sum = sum(other_w.values())
                if rem_eq > 0.0 and other_sum > 0.0:
                    norm_other = {k: v / other_sum for k, v in other_w.items()}
                    out_usd = _allocate_exact_usd(rem_eq, norm_other)
                else:
                    out_usd = {k: 0.0 for k in other_w}
                out_usd["hlp_savings_reserve"] = pinned_usd
                return out_usd, proj_w

            if (
                hlp_lockup_active
                and as_float(target_weights.get("hlp_savings_reserve")) < actual_weights.get("hlp_savings_reserve", 0.0)
                and locked_hlp_usd >= prev_hlp_usd_before_rebal - 1e-2
            ):
                # Hold locked HLP at its exact pre-rebalance USD balance so 4dp weight rounding
                # never synthesizes a tiny deposit that would falsely restart the 96h vault lockup.
                pinned_hlp_usd = round(min(post_eq, max(0.0, prev_hlp_usd_before_rebal)), 2)
                alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
            else:
                alloc_usd = _allocate_exact_usd(post_eq, eff_target_weights)
                if hlp_lockup_active and locked_hlp_usd > 0.0:
                    locked_floor_usd = min(post_eq, locked_hlp_usd)
                    if as_float(alloc_usd.get("hlp_savings_reserve")) < locked_floor_usd - 1e-4:
                        pinned_hlp_usd = round(min(post_eq, max(locked_floor_usd, 0.0)), 2)
                        alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
        before_weights_snap = dict(actual_weights)
        actual_weights = dict(eff_target_weights)
        prev_target_snap = state.get("last_target_weights") if isinstance(state.get("last_target_weights"), dict) else None
        prev_post_rebal_snap = (
            state.get("last_post_rebal_weights") if isinstance(state.get("last_post_rebal_weights"), dict) else None
        )
        state["last_target_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
        state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
        if not is_initial:
            new_hlp_usd = as_float(alloc_usd.get("hlp_savings_reserve"))
            if new_hlp_usd > prev_hlp_usd_before_rebal + hlp_dust_usd:
                added_hlp_usd = round(new_hlp_usd - prev_hlp_usd_before_rebal, 4)
                hlp_tranches.append({"ts_ms": ts_ms, "amount_usd": added_hlp_usd})
                hlp_last_deposit_ts_ms = ts_ms
            elif new_hlp_usd > prev_hlp_usd_before_rebal + 1e-2 and hlp_tranches:
                # Absorb sub-0.05% NAV rounding dust into the oldest tranche without starting a false 96h lockup
                oldest_tr_idx = min(range(len(hlp_tranches)), key=lambda i: hlp_tranches[i]["ts_ms"])
                hlp_tranches[oldest_tr_idx]["amount_usd"] = round(
                    hlp_tranches[oldest_tr_idx]["amount_usd"] + (new_hlp_usd - prev_hlp_usd_before_rebal),
                    4,
                )
            elif new_hlp_usd < prev_hlp_usd_before_rebal - 1e-2:
                withdraw_rem = prev_hlp_usd_before_rebal - new_hlp_usd
                # FIFO withdrawal: unlocked tranches first (oldest-first), then oldest locked if forced
                unlocked_idx = [
                    i for i, t in enumerate(hlp_tranches)
                    if hlp_lockup_ms <= 0 or (ts_ms - t["ts_ms"]) >= hlp_lockup_ms
                ]
                locked_idx = [i for i in range(len(hlp_tranches)) if i not in unlocked_idx]
                for idx in unlocked_idx + locked_idx:
                    if withdraw_rem <= 1e-6:
                        break
                    take_tr = min(withdraw_rem, hlp_tranches[idx]["amount_usd"])
                    hlp_tranches[idx]["amount_usd"] = round(hlp_tranches[idx]["amount_usd"] - take_tr, 4)
                    withdraw_rem -= take_tr
                hlp_tranches = [t for t in hlp_tranches if t["amount_usd"] > 1e-4]
                if not hlp_tranches:
                    hlp_last_deposit_ts_ms = 0
            state["rebalances_count"] = as_int(state.get("rebalances_count"), 0) + 1
            # A scoped single-sleeve cap cut (e.g. CUSUM quarantine) leaves all unrelated sleeves
            # untouched, so preserve the existing portfolio-wide cooldown clock instead of locking
            # out normal portfolio rebalances for another cooldown window.
            if not (scoped_cap_remediation_only and last_rebal_ms > 0):
                state["last_rebalance_ms"] = ts_ms
                state["last_rebalance_ts_ms"] = ts_ms
            state["last_rebalance_deltas"] = {
                k: round(eff_target_weights.get(k, 0.0) - before_weights_snap.get(k, 0.0), 6)
                for k in (set(eff_target_weights) | set(before_weights_snap))
            }
            if hard_breach:
                rebal_reason = "hard_limit_breach"
            elif max_drift_pct >= cfg.rebalance_deadband_pct:
                rebal_reason = f"deadband_drift({max_drift_pct:.2f}%)"
            else:
                rebal_reason = f"deadband_l1_drift({l1_drift_pct:.2f}%)"
            canon_rebal_reason = "cap_breach" if hard_breach else "weight_drift"
            rebal_reasons_map = dict(state.get("rebalance_reasons") or {})
            rebal_reasons_map[canon_rebal_reason] = as_int(rebal_reasons_map.get(canon_rebal_reason), 0) + 1
            state["rebalance_reasons"] = rebal_reasons_map
            turnover_usd = round(gross_before_rebal * rebal_turnover, 2)
            state["cum_turnover_usd"] = round(as_float(state.get("cum_turnover_usd")) + turnover_usd, 2)

            all_w_keys = set(before_weights_snap) | set(eff_target_weights)
            rebal_market_nav_drift_pct: float | None = market_nav_drift_pct
            if prev_post_rebal_snap:
                mk_keys = all_w_keys | set(prev_post_rebal_snap)
                rebal_market_nav_drift_pct = round(
                    0.5 * sum(abs(before_weights_snap.get(k, 0.0) - as_float(prev_post_rebal_snap.get(k))) for k in mk_keys) * 100.0,
                    2,
                )
            rebal_optimizer_target_jump_pct: float | None = optimizer_target_jump_pct
            if prev_target_snap:
                tj_keys = all_w_keys | set(prev_target_snap)
                rebal_optimizer_target_jump_pct = round(
                    0.5 * sum(abs(eff_target_weights.get(k, 0.0) - as_float(prev_target_snap.get(k))) for k in tj_keys) * 100.0,
                    2,
                )
            rebal_delta_daily_exp, _ = compute_rebalance_expected_daily_carry_usd(
                before_weights_snap,
                eff_target_weights,
                sleeves,
                gross_equity_usd=gross_before_rebal,
                cfg=cfg,
                tier0_apr_pct=tier0_apr_cta,
            )
            rebal_expected_7d_uplift_usd = round(rebal_delta_daily_exp * 7.0, 4)

            from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

            ap_sha = current_build_sha()
            ap_cfg_hash = compute_config_hash(cfg)
            if hard_breach:
                rebal_trigger_reason = "hard_limit_breach"
            elif (
                rebal_optimizer_target_jump_pct is not None
                and rebal_optimizer_target_jump_pct >= cfg.rebalance_deadband_pct
                and (
                    rebal_market_nav_drift_pct is None
                    or rebal_optimizer_target_jump_pct > rebal_market_nav_drift_pct * 1.25
                )
            ):
                rebal_trigger_reason = "regime_shift"
            else:
                rebal_trigger_reason = "drift_band_breach"
            _append_parquet(
                rebal_path,
                [
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "reason": rebal_reason,
                        "trigger_reason": rebal_trigger_reason,
                        "max_drift_pct": max_drift_pct,
                        "market_nav_drift_pct": rebal_market_nav_drift_pct,
                        "optimizer_target_jump_pct": rebal_optimizer_target_jump_pct,
                        "expected_7d_yield_uplift_usd": rebal_expected_7d_uplift_usd,
                        "delta_expected_daily_net_carry_usd": round(delta_expected_daily_net_carry_usd, 4),
                        "rebalance_payback_days_est": rebalance_payback_days_est,
                        "policy_floor_cold_start_payback_override": bool(policy_floor_cold_start_payback_override),
                        "hlp_lockup_remaining_hours": pre_rebal_hlp_lockup_remaining_h,
                        "hlp_locked_weight_before": round(locked_hlp_weight, 6),
                        "netting_fee_savings_usd": round(rebal_flow_netting_savings_usd, 4),
                        "turnover_pct": round(rebal_turnover * 100.0, 2),
                        "turnover_usd": turnover_usd,
                        "cost_usd": rebal_cost_usd,
                        "gross_equity_usd": round(post_eq, 2),
                        "build_sha": ap_sha,
                        "config_hash": ap_cfg_hash,
                        "before_weights_json": json.dumps(before_weights_snap, sort_keys=True),
                        "after_weights_json": json.dumps(actual_weights, sort_keys=True),
                    }
                ],
            )
    elif not nav_guard_triggered and not is_initial:
        # Unwind genuine zero-target residual dust sleeves (including <=8% zero-capped/underwater/flat residuals)
        # in a single step while NEVER ping-pong liquidating a healthy active sleeve with open positions (e.g. hip3)
        # that was recently bought or sits at >2.5% weight during a skipped/cooldown tick.
        dust_keys: list[tuple[str, float]] = []
        for dk, dv in list(alloc_usd.items()):
            dv_f = max(0.0, as_float(dv))
            if dv_f <= 1.0 or dk == "tier0_lending_reserve":
                continue
            if dk == "hlp_savings_reserve" and hlp_lockup_active:
                continue
            tgt_d = as_float(target_weights.get(dk), 0.0)
            act_d = dv_f / max(gross_before_rebal, 1.0)
            if tgt_d > 1e-6 or act_d <= 0.001:
                continue
            s_inf_dk = sleeves.get(dk) or {}
            is_zero_capped_dk = (
                as_float(_tick_hard_caps.get(dk), 1.0) <= 1e-6
                or dk in quarantined_sleeves_set
                or dk in zero_cap_breach_sleeves
            )
            if (
                not is_zero_capped_dk
                and hours_since_last_rebal is not None
                and hours_since_last_rebal < 12.0
                and as_float(_prev_deltas_guard.get(dk), 0.0) >= 0.005
            ):
                continue
            base_eq_dk = _sleeve_health_baseline_equity_usd(
                s_inf_dk, as_float(s_inf_dk.get("starting_capital_usd"), 0.0)
            )
            underwater_dk = base_eq_dk > 0.0 and as_float(s_inf_dk.get("equity_usd"), base_eq_dk) < base_eq_dk * 0.999
            flat_dk = as_int(s_inf_dk.get("positions_count"), 0) == 0
            eff_offcycle_dust_thresh = (
                eff_dust_unwind_threshold
                if (is_zero_capped_dk or underwater_dk or flat_dk)
                else min(eff_dust_unwind_threshold, 0.025)
            )
            if act_d < eff_offcycle_dust_thresh:
                dust_keys.append((dk, dv_f))
        if dust_keys:
            hlp_apr_t = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
            direct_hlp_cap_t = min(
                eff_cfg.target_hlp_reserve_weight,
                max(
                    0.0,
                    eff_cfg.max_hlp_reserve_weight - actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share,
                ),
            )
            hlp_room_usd = max(
                0.0,
                (direct_hlp_cap_t - actual_weights.get("hlp_savings_reserve", 0.0)) * gross_before_rebal,
            )
            swept_total_usd = 0.0
            dust_exit_cost_usd = 0.0
            for dk, dv_f in dust_keys:
                if dk not in _reserve_leg_keys:
                    dep_d = max(_min_cost_dep, min(1.0, as_float((sleeves.get(dk) or {}).get("deployed_frac"), 1.0)))
                    exit_cost_d = round(dv_f * dep_d * (_sleeve_rebal_bps(dk) / 1e4), 4)
                else:
                    exit_cost_d = 0.0
                dust_exit_cost_usd += exit_cost_d
                net_proceeds = max(0.0, dv_f - exit_cost_d)
                alloc_usd[dk] = 0.0
                swept_total_usd += net_proceeds
                dust_unwound_sleeves.append(dk)
            rebal_cost_usd = round(dust_exit_cost_usd, 4)
            rem_sweep_usd = swept_total_usd
            to_ys_tail = 0.0
            to_hlp = 0.0
            t0_info_tail = sleeves.get("tier0_lending_reserve") or {}
            eff_ys_cap_tail = _effective_yield_stack_cap(eff_cfg, t0_info_tail)
            ys_apr_tail, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_tail, max(eff_ys_cap_tail, 0.05))
            ys_room_usd = max(
                0.0,
                (eff_ys_cap_tail - actual_weights.get("hyperevm_yield_stack", 0.0)) * gross_before_rebal,
            )
            ys_can_receive_tail = (
                cfg.enable_yield_stack_priority_sweep
                and (not cb_halted)
                and ("hyperevm_yield_stack" not in dust_unwound_sleeves)
                and bool(t0_info_tail.get("yield_stack_healthy", False))
                and ys_apr_tail > max(eff_cfg.yield_stack_min_apr_pct, tier0_apr_cta)
                and ys_room_usd > 1e-2
            )
            if ys_can_receive_tail and rem_sweep_usd > 1e-6:
                to_ys_tail = min(rem_sweep_usd, ys_room_usd)
                rem_sweep_usd -= to_ys_tail
            # Never deposit tail dust into HLP while 96h lockup is active (would restart lockup)
            # or when Yield Stack priority sweep is enabled with Yield Stack out-yielding HLP.
            if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                recent_24h_tail_usd = sum(
                    max(0.0, as_float(t.get("amount_usd")))
                    for t in hlp_tranches
                    if isinstance(t, dict)
                    and as_int(t.get("ts_ms"), 0) > 0
                    and (ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                )
                rem_daily_tail_usd = max(
                    0.0,
                    eff_cfg.max_daily_hlp_inflow_weight * max(gross_before_rebal, 1.0) - recent_24h_tail_usd,
                )
                hlp_room_usd = min(hlp_room_usd, rem_daily_tail_usd)
            hlp_can_receive = (
                (not cb_halted)
                and (not hlp_lockup_active)
                and ("hlp_savings_reserve" not in dust_unwound_sleeves)
                and hlp_apr_t > tier0_apr_cta
                and hlp_room_usd > 1e-2
                and (not (cfg.enable_yield_stack_priority_sweep and ys_can_receive_tail and ys_apr_tail >= hlp_apr_t))
            )
            if hlp_can_receive and rem_sweep_usd > 1e-6:
                cand_to_hlp = min(rem_sweep_usd, hlp_room_usd)
                if (cand_to_hlp / max(gross_before_rebal, 1.0)) >= cfg.hlp_deposit_min_delta_weight:
                    to_hlp = cand_to_hlp
                    rem_sweep_usd -= to_hlp
            to_tier0 = max(0.0, rem_sweep_usd)
            if to_ys_tail > 1e-6:
                alloc_usd["hyperevm_yield_stack"] = round(as_float(alloc_usd.get("hyperevm_yield_stack")) + to_ys_tail, 2)
            if to_hlp > 1e-6:
                alloc_usd["hlp_savings_reserve"] = round(as_float(alloc_usd.get("hlp_savings_reserve")) + to_hlp, 2)
                hlp_tranches.append({"ts_ms": ts_ms, "amount_usd": round(to_hlp, 4)})
                hlp_last_deposit_ts_ms = ts_ms
            if to_tier0 > 0.0:
                alloc_usd["tier0_lending_reserve"] = round(as_float(alloc_usd.get("tier0_lending_reserve")) + to_tier0, 2)
            tot_after_tail = sum(max(0.0, as_float(v)) for v in alloc_usd.values())
            if tot_after_tail > 0.0:
                actual_weights = {
                    k: round(max(0.0, as_float(v)) / tot_after_tail, 4) for k, v in alloc_usd.items()
                }
            tail_sweep_usd = round(swept_total_usd, 2)
            rebal_reason = "zero_target_tail_sweep"

    # Compute post-tick Portable Alpha Overlay BEFORE finalizing NAV & fee accounting so
    # entry, governor-driven resizing, and exit costs are priced and deducted from NAV and churn.
    pre_ov_gross = max(sum(alloc_usd.values()), 1.0)
    pa_cta_gross_lev = float(cta_snap["gross_leverage"])
    pa_cta_idle_share = max(
        as_float(cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, pa_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    pre_ov_gross_share = (pre_ov_gross / start_cap) if start_cap > 0 else 1.0
    hwm_gross_share_pa = max(as_float(state.get("hwm_gross_share_price"), 1.0), pre_ov_gross_share)
    hwm_net_share_pa = as_float(state.get("hwm_net_share_price"), 1.0)
    est_net_share_pa = (
        (prev_net * (pre_ov_gross / prev_gross) / start_cap)
        if (prev_gross > 0 and start_cap > 0)
        else pre_ov_gross_share
    )
    port_dd_for_pa = max(
        0.0,
        (hwm_net_share_pa - est_net_share_pa) / max(hwm_net_share_pa, 1e-6) * 100.0,
        (hwm_gross_share_pa - pre_ov_gross_share) / max(hwm_gross_share_pa, 1e-6) * 100.0,
    )
    realized_port_vol_pct = _compute_realized_portfolio_ann_vol_pct(ticks_path, pre_ov_gross, ts_ms)
    if nav_guard_triggered:
        pa_post_overlay_usd = dict(prev_overlay_usd)
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=prev_freed_margin_causal,
            cb_halted=cb_halted,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        pa_telemetry["overlay_usd"] = pa_post_overlay_usd
        pa_telemetry["overlay_total_usd"] = round(sum(pa_post_overlay_usd.values()), 2)
        pa_telemetry["overlay_total_weight_pct"] = round(
            sum(pa_post_overlay_usd.values()) / max(pre_ov_gross, 1.0) * 100.0, 2
        )
        pa_telemetry["reason"] = "nav_guard_preserved"
    else:
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=0.0,
            cb_halted=cb_halted,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        pa_post_overlay_usd = dict(pa_telemetry.get("overlay_usd") or {})
        # Suppress 4h Portable Alpha Overlay micro-churn when L1 overlay drift stays inside deadband,
        # while NEVER suppressing any safety-driven reduction (CB halt, forced exit, or tightening of
        # vol / DD / zero-netting margin / stressed-MMR governors).
        _any_gov_tight = min(
            as_float(pa_telemetry.get("vol_governor_mult"), 1.0),
            as_float(pa_telemetry.get("dd_brake_mult"), 1.0),
            as_float(pa_telemetry.get("zero_netting_margin_mult"), 1.0),
            as_float(pa_telemetry.get("mmr_guard_mult"), 1.0),
        ) < (1.0 - 1e-9)
        _has_safety_reduction = _any_gov_tight and (
            sum(pa_post_overlay_usd.values()) < sum(prev_overlay_usd.values()) - 1e-2
            or any(
                as_float(pa_post_overlay_usd.get(k_p)) < as_float(prev_overlay_usd.get(k_p)) - 1e-2
                for k_p in prev_overlay_usd
            )
        )
        _prev_ov_tot = sum(as_float(v) for v in prev_overlay_usd.values())
        _max_ov_cap_eff = min(0.35, max(0.0, float(eff_cfg.max_portable_alpha_overlay_weight)))
        _max_single_ov_eff = max(0.01, min(0.20, float(eff_cfg.portable_alpha_max_single_sleeve_weight)))
        _max_phys_ratio_eff = max(0.10, min(1.0, float(eff_cfg.portable_alpha_max_phys_ratio)))
        _prev_exceeds_cap = _prev_ov_tot > (_max_ov_cap_eff * max(pre_ov_gross, 1.0) + 1e-2)
        _prev_exceeds_per_sleeve_cap = any(
            as_float(prev_overlay_usd.get(k_p))
            > min(_max_phys_ratio_eff * max(0.0, as_float(alloc_usd.get(k_p))), _max_single_ov_eff * max(pre_ov_gross, 1.0)) + 1e-2
            for k_p in prev_overlay_usd
            if as_float(prev_overlay_usd.get(k_p)) > 1.0
        )
        if (
            cfg.portable_alpha_rebal_deadband_pct > 0.0
            and prev_overlay_usd
            and not cb_halted
            and port_dd_for_pa < cfg.portable_alpha_dd_brake_start_pct
            and not _has_safety_reduction
            and not _prev_exceeds_cap
            and not _prev_exceeds_per_sleeve_cap
            and not any(
                as_float(prev_overlay_usd.get(k_p)) > 1.0 and as_float(pa_post_overlay_usd.get(k_p)) <= 1.0
                for k_p in prev_overlay_usd
            )
        ):
            ov_l1_usd = sum(
                abs(as_float(pa_post_overlay_usd.get(k_d)) - as_float(prev_overlay_usd.get(k_d)))
                for k_d in (set(pa_post_overlay_usd) | set(prev_overlay_usd))
            )
            ov_l1_pct = (ov_l1_usd / max(pre_ov_gross, 1.0)) * 100.0
            if ov_l1_pct < float(cfg.portable_alpha_rebal_deadband_pct):
                held_metrics = _evaluate_portable_alpha_overlay_metrics(
                    alloc_usd,
                    sleeves,
                    overlay_usd=prev_overlay_usd,
                    portfolio_nav_usd=pre_ov_gross,
                    cfg=eff_cfg,
                    yield_collat_cfg=yield_collat_cfg,
                    cta_idle_collateral_share=pa_cta_idle_share,
                    cta_gross_leverage=pa_cta_gross_lev,
                    freed_hc_margin_usd=0.0,
                )
                pa_post_overlay_usd = dict(held_metrics["overlay_usd"])
                pa_telemetry.update(held_metrics)
                pa_telemetry["deadband_held"] = True
    pa_telemetry["realized_port_vol_pct"] = realized_port_vol_pct

    overlay_rebal_cost_usd = 0.0
    overlay_turnover_usd = 0.0
    overlay_exec_notional_usd = 0.0
    if not nav_guard_triggered and (pa_post_overlay_usd or prev_overlay_usd):
        ov_keys = sorted(set(pa_post_overlay_usd) | set(prev_overlay_usd))
        ov_deltas = {k: pa_post_overlay_usd.get(k, 0.0) - prev_overlay_usd.get(k, 0.0) for k in ov_keys}
        overlay_turnover_usd = round(sum(abs(d) for d in ov_deltas.values()), 2)
        if overlay_turnover_usd > 1e-2:
            naive_ov_notional = 0.0
            naive_ov_cost = 0.0
            for k_ov, d_ov in ov_deltas.items():
                if abs(d_ov) <= 1e-2:
                    continue
                s_info_ov = sleeves.get(k_ov) if isinstance(sleeves.get(k_ov), dict) else {}
                dep_ov = max(0.0, min(1.0, as_float(s_info_ov.get("deployed_frac"), 0.0)))
                lev_ov = max(dep_ov, as_float(s_info_ov.get("leverage"), dep_ov)) if dep_ov > 0.0 else 0.0
                exec_n_ov = abs(d_ov) * lev_ov
                naive_ov_notional += exec_n_ov
                naive_ov_cost += exec_n_ov * (_sleeve_rebal_bps(k_ov) / 1e4)
            ov_flow_net: dict[str, Any] = {}
            try:
                ov_flow_net = compute_rebalance_flow_netting(
                    data_root,
                    prev_alloc_usd=prev_overlay_usd,
                    target_alloc_usd=pa_post_overlay_usd,
                    est_fee_bps=cfg.rebalance_cost_bps,
                )
            except Exception:
                ov_flow_net = {}
            gross_ov_flow = max(0.0, as_float(ov_flow_net.get("gross_flow_notional_usd"), 0.0))
            net_ov_flow = max(0.0, as_float(ov_flow_net.get("net_flow_notional_usd"), 0.0))
            if gross_ov_flow > 1e-2:
                part_ov = [k_ov for k_ov, d_ov in ov_deltas.items() if abs(d_ov) > 1e-2]
                wt_bps_num = sum(abs(ov_deltas[k_ov]) * _sleeve_rebal_bps(k_ov) for k_ov in part_ov)
                wt_bps_den = sum(abs(ov_deltas[k_ov]) for k_ov in part_ov)
                eff_ov_bps = (wt_bps_num / wt_bps_den) if wt_bps_den > 1e-9 else cfg.rebalance_cost_bps
                overlay_exec_notional_usd = round(net_ov_flow, 2)
                overlay_rebal_cost_usd = round(net_ov_flow * (eff_ov_bps / 1e4), 4)
            else:
                overlay_exec_notional_usd = round(naive_ov_notional, 2)
                overlay_rebal_cost_usd = round(naive_ov_cost, 4)

    physical_rebal_cost_usd = rebal_cost_usd
    if overlay_rebal_cost_usd > 0.0:
        rebal_cost_usd = round(rebal_cost_usd + overlay_rebal_cost_usd, 4)
        state["cum_turnover_usd"] = round(as_float(state.get("cum_turnover_usd")) + overlay_turnover_usd, 2)
        lock_hlp_floor = locked_hlp_usd if hlp_lockup_active else 0.0
        headroom_map = {
            k_a: (
                max(0.0, as_float(v_a) - lock_hlp_floor)
                if k_a == "hlp_savings_reserve"
                else max(0.0, as_float(v_a))
            )
            for k_a, v_a in alloc_usd.items()
        }
        tot_headroom = sum(headroom_map.values())
        if tot_headroom > overlay_rebal_cost_usd + 1.0:
            ded_rem = overlay_rebal_cost_usd
            top_k = max(headroom_map, key=lambda k_h: headroom_map[k_h])
            for k_a, hr_a in headroom_map.items():
                if hr_a <= 0.0 or k_a == top_k:
                    continue
                cut_a = round(overlay_rebal_cost_usd * (hr_a / tot_headroom), 4)
                alloc_usd[k_a] = round(max(0.0, as_float(alloc_usd.get(k_a)) - cut_a), 4)
                ded_rem -= cut_a
            alloc_usd[top_k] = round(max(0.0, as_float(alloc_usd.get(top_k)) - ded_rem), 4)
        else:
            tot_pos = sum(max(0.0, as_float(v_a)) for v_a in alloc_usd.values())
            if tot_pos > 1.0:
                scale_ov = max(1.0, tot_pos - overlay_rebal_cost_usd) / tot_pos
                alloc_usd = {k_a: round(max(0.0, as_float(v_a)) * scale_ov, 4) for k_a, v_a in alloc_usd.items()}
        tot_after_ov = sum(max(0.0, as_float(v_a)) for v_a in alloc_usd.values())
        if tot_after_ov > 0.0:
            actual_weights = {k_a: round(max(0.0, as_float(v_a)) / tot_after_ov, 4) for k_a, v_a in alloc_usd.items()}

    gross_equity = round(sum(alloc_usd.values()), 2)
    gross_share = round(gross_equity / start_cap, 6) if start_cap > 0 else 1.0
    gross_ret_pct = round((gross_share - 1.0) * 100.0, 4)
    if pa_post_overlay_usd:
        pa_telemetry["overlay_total_weight_pct"] = round(
            sum(pa_post_overlay_usd.values()) / max(gross_equity, 1.0) * 100.0, 2
        )
    # ``max_drift_pct`` above is the PRE-rebalance drift that drove the decision; telemetry and the
    # HLAutopilotRiskLimitBreach alert must see the drift that remains AFTER this tick's rebalance.
    pre_rebalance_drift_pct = max_drift_pct
    pre_rebalance_l1_drift_pct = l1_drift_pct
    post_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) * 100.0 for k in exec_target_weights), default=0.0),
        3,
    )
    post_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) for k in exec_target_weights) * 100.0, 3
    )

    # 4. Gross vs Net-of-Fee HWM Share Price Accounting
    # ``pre_perf_net`` = net NAV after management fees but before the (accrued) performance fee.
    # The perf fee accrues as a reversible liability each tick and is crystallized (paid, HWM reset)
    # only at the first tick of a new fee period. If the prior tick was NAV-guard clamped
    # (``prior_deferred_hours > 0``), apply the confirmed ``tick_gross_ret`` BEFORE crystallizing!
    tick_gross_ret = (gross_equity / prev_gross - 1.0) if prev_gross > 0 else 0.0
    hwm_share = as_float(state.get("hwm_net_share_price"), 1.0)
    hwm_hurdle_share = max(hwm_share, as_float(state.get("hwm_hurdle_share_price"), hwm_share))
    prev_accrued = as_float(state.get("accrued_perf_fee_usd"), 0.0)
    prev_pre_perf = as_float(state.get("pre_perf_net_equity_usd"), prev_net + prev_accrued)
    period_key = _fee_period_key(ts_ms, cfg.perf_fee_crystallization)
    prev_period = str(state.get("perf_fee_period") or period_key)
    eff_period_key = prev_period if nav_guard_triggered else period_key
    perf_fee_usd = 0.0  # crystallized this tick
    mgmt_hours = 0.0 if nav_guard_triggered else accrual_hours
    tier0_hurdle_growth = (
        1.0 + (max(0.0, float(tier0_apr_cta)) / 100.0) * (mgmt_hours / HOURS_PER_YEAR)
        if (cfg.perf_fee_hurdle_tier0 and mgmt_hours > 0.0)
        else 1.0
    )
    def _child_idle_reserve_frac(s_info: dict[str, Any]) -> float:
        s_eq_f = as_float(s_info.get("equity_usd"), 0.0)
        # Operational margin buffer (free_cash_usd) on an active sleeve with open positions is active risk capital;
        # unswept free_cash_usd on a completely flat sleeve (positions_count == 0) is idle passive cash.
        is_flat_sleeve = int(as_float(s_info.get("positions_count"), 0.0)) == 0
        free_f = (
            (max(0.0, as_float(s_info.get("free_cash_usd"), 0.0)) / s_eq_f)
            if (is_flat_sleeve and s_eq_f > 0.0 and s_info.get("free_cash_usd") is not None)
            else 0.0
        )
        return min(
            1.0,
            max(0.0, as_float(s_info.get("swept_share"), 0.0))
            + max(0.0, as_float(s_info.get("internal_hlp_share"), 0.0))
            + free_f,
        )

    child_passive_reserve_share = sum(
        max(0.0, pre_rebal_actual_weights.get(sk, 0.0)) * _child_idle_reserve_frac(sleeves.get(sk) or {})
        for sk in pre_rebal_actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
    )
    cta_gross_lev_fee = sum(abs(sw) for sw in signed_prev_w.values())
    cta_idle_fee_share = (
        max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_gross_lev_fee * max(0.0, cfg.cta_margin_requirement_ratio)))
        if cfg.enable_cta_collateral_yield
        else 0.0
    )
    passive_reserve_share = max(
        0.0,
        min(
            1.0,
            pre_rebal_actual_weights.get("tier0_lending_reserve", 0.0)
            + pre_rebal_actual_weights.get("hlp_savings_reserve", 0.0)
            + pre_rebal_actual_weights.get("hyperevm_yield_stack", 0.0)
            + pre_rebal_actual_weights.get("crisis_cta", 0.0) * cta_idle_fee_share
            + child_passive_reserve_share,
        ),
    )
    mgmt_fee_base_mult = 1.0 if cfg.charge_mgmt_fee_on_passive_reserves else max(0.0, 1.0 - passive_reserve_share)

    if nav_guard_triggered:
        mgmt_fee_usd = 0.0
        pre_perf_net = max(prev_pre_perf, 1.0)
        accrued_perf_fee_usd = round(prev_accrued, 4)
    elif prev_period != period_key and prior_deferred_hours > 0.0:
        # Prior tick in the old period was NAV-guard clamped: apply confirmed return BEFORE crystallizing!
        if cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
        eff_hwm_cryst = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
        mgmt_fee_usd = (
            round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
            if mgmt_hours > 0
            else 0.0
        )
        pre_perf_after_move = max(pre_fee - mgmt_fee_usd, 1.0)
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share_cryst = pre_perf_after_move / start_cap
            if cand_share_cryst > eff_hwm_cryst:
                perf_fee_usd = round((cand_share_cryst - eff_hwm_cryst) * start_cap * (cfg.perf_fee_pct / 100.0), 4)
        pre_perf_net = max(pre_perf_after_move - perf_fee_usd, 1.0)
        if perf_fee_usd > 0 and start_cap > 0:
            hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
            hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        accrued_perf_fee_usd = 0.0
    else:
        cryst_clamped_by_loss = False
        if prev_period != period_key and prev_accrued > 0 and start_cap > 0:
            # Cap crystallized prior-period fee by post-boundary-move HWM excess so a boundary loss
            # never locks in a phantom performance fee, while new-period gains accrue in the new period.
            # Because ``post_move_net`` already includes ``mgmt_hours`` of benchmark growth, advance
            # the Tier-0 hurdle by ``tier0_hurdle_growth`` on this boundary check too.
            hurdle_at_tick_end = (
                max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
                if cfg.perf_fee_hurdle_tier0
                else hwm_share
            )
            post_move_fee_base = prev_pre_perf * (1.0 + tick_gross_ret)
            est_mgmt = (
                round(
                    post_move_fee_base
                    * mgmt_fee_base_mult
                    * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR)
                    * mgmt_hours,
                    4,
                )
                if mgmt_hours > 0
                else 0.0
            )
            post_move_net = max(post_move_fee_base - est_mgmt, 1.0)
            max_cryst = max(
                0.0,
                round((post_move_net / start_cap - hurdle_at_tick_end) * start_cap * (cfg.perf_fee_pct / 100.0), 4),
            )
            accrued_r = round(prev_accrued, 4)
            perf_fee_usd = min(accrued_r, max_cryst)
            if perf_fee_usd > 0:
                if max_cryst < accrued_r:
                    # Boundary tick eroded part of prior-period gain: deduct capped fee from post-move net
                    # and ratchet HWM strictly to the post-loss net share (never the pre-loss peak!).
                    # Persist the elapsed Tier-0 benchmark growth consistently on this boundary path too.
                    cryst_clamped_by_loss = True
                    mgmt_fee_usd = est_mgmt
                    pre_perf_net = max(post_move_net - perf_fee_usd, 1.0)
                    hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
                    hwm_hurdle_share = max(hurdle_at_tick_end, hwm_share)
                else:
                    prev_pre_perf = prev_pre_perf - perf_fee_usd
                    hwm_share = max(hwm_share, round(prev_pre_perf / start_cap, 6))
                    hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        if not cryst_clamped_by_loss:
            pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
            mgmt_fee_usd = (
                round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
                if mgmt_hours > 0
                else 0.0
            )
            pre_perf_net = max(pre_fee - mgmt_fee_usd, 1.0)
            if cfg.perf_fee_hurdle_tier0:
                hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
            else:
                hwm_hurdle_share = hwm_share
        elif not cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = hwm_share
        eff_hwm_accrue = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        accrued_perf_fee_usd = 0.0
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share = pre_perf_net / start_cap
            if cand_share > eff_hwm_accrue:
                accrued_perf_fee_usd = round((cand_share - eff_hwm_accrue) * start_cap * (cfg.perf_fee_pct / 100.0), 4)

    net_equity = round(pre_perf_net - accrued_perf_fee_usd, 2)
    net_share = round(net_equity / start_cap, 6) if start_cap > 0 else 1.0
    net_ret_pct = round((net_share - 1.0) * 100.0, 4)
    tick_net_delta_actual = net_equity - prev_net
    tick_net_delta_additive = (
        sum(sleeve_tick_pnl.values())
        - rebal_cost_usd
        - mgmt_fee_usd
        - perf_fee_usd
        - (accrued_perf_fee_usd - prev_accrued)
    )
    tick_fee_accrual_rounding = (tick_net_delta_actual - tick_net_delta_additive) if not nav_guard_triggered else 0.0
    cum_fee_accrual_rounding = round(
        as_float(state.get("cum_fee_accrual_rounding_usd")) + tick_fee_accrual_rounding,
        4,
    )

    # Update live CTA coin quantities & drifted MTM weights when not clamped
    unchanged_cta_set = set(cta_snap.get("unchanged_coins") or [])
    final_cta_usd = max(0.0, as_float(alloc_usd.get("crisis_cta")))
    live_cta_gross_lev = float(cta_snap["gross_leverage"])
    live_cta_net_exp = float(cta_snap["net_exposure"])
    if not nav_guard_triggered:
        new_cta_qty: dict[str, float] = {}
        new_cta_weights: dict[str, float] = {}
        for coin, fw in cta_snap["weights"].items():
            px_c = as_float(new_last_closes.get(coin)) or as_float(prev_cta_px.get(coin))
            if abs(float(fw)) <= 1e-12 or px_c <= 0 or final_cta_usd <= 0:
                continue
            if not is_initial and not should_rebalance and coin in unchanged_cta_set and coin in eff_prev_cta_qty:
                q_c = eff_prev_cta_qty[coin]
            else:
                q_c = (final_cta_usd * float(fw)) / px_c
            new_cta_qty[coin] = q_c
            new_cta_weights[coin] = round((q_c * px_c) / final_cta_usd, 6)
        if final_cta_usd > 0 and new_cta_qty:
            live_cta_gross_lev = round(
                sum(abs(q * (as_float(new_last_closes.get(c)) or as_float(prev_cta_px.get(c)))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
            live_cta_net_exp = round(
                sum(q * (as_float(new_last_closes.get(c)) or as_float(prev_cta_px.get(c))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
        elif final_cta_usd <= 0.0:
            live_cta_gross_lev = 0.0
            live_cta_net_exp = 0.0
        prev_leg_opened = cta_state.get("leg_opened_ms") if isinstance(cta_state.get("leg_opened_ms"), dict) else {}
        new_leg_opened: dict[str, int] = {}
        for coin, new_w in new_cta_weights.items():
            if abs(new_w) < 1e-4:
                continue
            old_w = as_float(prev_cta_w.get(coin), 0.0)
            if abs(old_w) < 1e-4 or (old_w * new_w < 0):
                new_leg_opened[coin] = ts_ms
            elif coin in prev_leg_opened and as_int(prev_leg_opened[coin], 0) > 0:
                new_leg_opened[coin] = as_int(prev_leg_opened[coin], ts_ms)
            else:
                new_leg_opened[coin] = ts_ms
        cta_state["positions_qty"] = {c: round(q, 10) for c, q in new_cta_qty.items()}
        cta_state["weights"] = new_cta_weights
        cta_state["leg_opened_ms"] = new_leg_opened
        cta_state["last_closes"] = new_last_closes
        cta_state["gross_leverage"] = live_cta_gross_lev
        cta_state["net_exposure"] = live_cta_net_exp
        cta_state["short_troughs"] = cta_snap.get("short_troughs") or {}
        cta_state["long_peaks"] = cta_snap.get("long_peaks") or {}
        cta_state["cov_vol_target_applied"] = bool(cta_snap.get("cov_vol_target_applied", False))
        cta_state["ex_ante_port_ann_vol_pct"] = cta_snap.get("ex_ante_port_ann_vol_pct")
        cta_state["funding_apr_by_coin"] = {
            c: round(as_float(f_val), 4)
            for c in sorted(set(new_cta_weights.keys()) | set((cta_snap.get("assets") or {}).keys()))
            for f_val in [cta_funding_map.get(c, cta_funding_map.get(c.split(":", 1)[-1].upper()))]
            if f_val is not None and math.isfinite(as_float(f_val, float("nan")))
        }
        cta_state["funding_cost_fallback_apr_pct"] = round(float(cfg.cta_funding_cost_apr_pct), 4)
        cta_state["assets"] = cta_snap["assets"]
        cta_margin_used_live = live_cta_gross_lev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_state["collateral_yield_enabled"] = bool(cfg.enable_cta_collateral_yield)
        cta_state["idle_collateral_swept_share"] = (
            round(max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used_live)), 4)
            if cfg.enable_cta_collateral_yield
            else 0.0
        )
        if not is_initial and cta_alloc_prev > 0.0 and cta_collateral_yield_ret > 0.0:
            cta_state["cum_collateral_yield_usd"] = round(
                as_float(cta_state.get("cum_collateral_yield_usd"), 0.0) + cta_alloc_prev * cta_collateral_yield_ret,
                4,
            )

    # 5. Consolidated Risk Telemetry (weighted leverage, 30D avg/max, look-through venue breakdown)
    from hl_quant import hl_spot_perp_arb as spa

    prev_rt = state.get("risk_telemetry") if isinstance(state.get("risk_telemetry"), dict) else None
    if nav_guard_triggered and prev_rt:
        weighted_lev = round(as_float(prev_rt.get("gross_leverage")), 3)
        raw_prev_vb = prev_rt.get("venue_breakdown_usd")
        venue_breakdown = {
            str(k): round(as_float(v), 2)
            for k, v in (raw_prev_vb.items() if isinstance(raw_prev_vb, dict) else ())
            if as_float(v) > 0
        }
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_dir_pct = round(as_float(prev_rt.get("cta_directional_exposure_pct")), 3)
        net_dir_pct = round(as_float(prev_rt.get("net_directional_exposure_pct")), 3)
    else:
        weighted_lev = 0.0
        venue_breakdown = {}

        tier0_lending_venue = str(
            (sleeves.get("tier0_lending_reserve") or {}).get("venue")
            or "HyperEVM + Multi-Chain Lending (Morpho/Fluid)"
        )

        def _add_venue(label: str, amount_usd: float) -> None:
            if amount_usd <= 0:
                return
            if label in ("Free USDC Reserve", "Free USDC Buffer", "Idle USDC Buffer"):
                canon = "Cash / USDC"
            elif label == "HyperEVM Lending (Morpho/Felix)":
                canon = tier0_lending_venue
            else:
                canon = label
            venue_breakdown[canon] = round(venue_breakdown.get(canon, 0.0) + amount_usd, 2)

        for k, usd in alloc_usd.items():
            if usd <= 0:
                continue
            w = usd / max(gross_equity, 1.0)
            if k == "crisis_cta":
                lev_k = as_float(cta_state.get("gross_leverage"), live_cta_gross_lev)
                dep_frac = min(1.0, max(0.0, lev_k))
                _add_venue("HyperCore Perp (CTA)", usd * dep_frac)
                rem_frac_cta = max(0.0, 1.0 - dep_frac)
                cta_swept_sh = min(rem_frac_cta, max(0.0, as_float(cta_state.get("idle_collateral_swept_share"), 0.0)))
                _add_venue(tier0_lending_venue, usd * cta_swept_sh)
                _add_venue("Cash / USDC", usd * max(0.0, rem_frac_cta - cta_swept_sh))
            elif k == "hyperevm_yield_stack":
                lev_k = 1.0
                _add_venue("HyperEVM Yield Stack", usd)
            elif k in sleeves:
                s_info = sleeves[k] if isinstance(sleeves[k], dict) else {}
                lev_k = as_float(s_info.get("leverage"), 1.0)
                venue_k = str(s_info.get("venue", "HyperCore"))
                sub_venues = s_info.get("venue_breakdown_usd")
                s_eq = as_float(s_info.get("equity_usd"))
                if k in ("spot_perp_paper", "cex_dex_paper") and isinstance(sub_venues, dict) and sub_venues and s_eq > 0:
                    pos_items = [
                        (str(sv_lbl), max(0.0, as_float(sv_amt)))
                        for sv_lbl, sv_amt in sub_venues.items()
                        if as_float(sv_amt) > 0.0
                    ]
                    pos_sum = sum(amt for _, amt in pos_items)
                    scale = usd / max(s_eq, pos_sum)
                    used = 0.0
                    sub_has_lending = False
                    for sv_lbl, sv_amt in pos_items:
                        part = sv_amt * scale
                        used += part
                        if "lending" in sv_lbl.lower():
                            sub_has_lending = True
                        _add_venue(sv_lbl, part)
                    rem_sub = max(0.0, usd - used)
                    if rem_sub > 0.0:
                        if not sub_has_lending:
                            sw_sub = min(rem_sub, usd * max(0.0, min(1.0, as_float(s_info.get("swept_share"), 0.0))))
                            _add_venue(tier0_lending_venue, sw_sub)
                            _add_venue("Cash / USDC", max(0.0, rem_sub - sw_sub))
                        else:
                            _add_venue("Cash / USDC", rem_sub)
                else:
                    dep_frac = min(1.0, max(0.0, as_float(s_info.get("deployed_frac"), 1.0)))
                    _add_venue(venue_k, usd * dep_frac)
                    rem_frac = max(0.0, 1.0 - dep_frac)
                    if rem_frac > 0.0:
                        sw_sh = min(rem_frac, max(0.0, as_float(s_info.get("swept_share"), 0.0)))
                        _add_venue(tier0_lending_venue, usd * sw_sh)
                        _add_venue("Cash / USDC", usd * max(0.0, rem_frac - sw_sh))
            else:
                lev_k = 1.0
                _add_venue("HyperCore", usd)
            weighted_lev += w * lev_k

        weighted_lev = round(weighted_lev, 3)
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_net_for_dir = as_float(cta_state.get("net_exposure"), live_cta_net_exp)
        cta_dir_pct = round(actual_weights.get("crisis_cta", 0.0) * cta_net_for_dir * 100.0, 3)
        # Residual delta of the "neutral" sleeves (e.g. spot_perp spot-vs-perp drift) is directional too.
        sleeve_dir_pct = sum(
            actual_weights.get(k, 0.0) * as_float(sleeves[k].get("net_exposure_frac"))
            for k in sleeves
            if k not in ("crisis_cta", "tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        ) * 100.0
        net_dir_pct = round(cta_dir_pct + sleeve_dir_pct, 3)

    _ys_t0_info_lbl = sleeves.get("tier0_lending_reserve") or {}
    _ys_cap_lbl = _effective_yield_stack_cap(eff_cfg, _ys_t0_info_lbl)
    sleeve_summary = []
    for k in target_weights:
        cat_k = SLEEVE_CATEGORY.get(k, "Other")
        if k == "hyperevm_yield_stack" and _ys_cap_lbl > 0.0:
            cat_k = f"HyperEVM Yield Stack (<={int(round(_ys_cap_lbl * 100.0))}%)"
        sleeve_summary.append(
            {
                "name": k,
                "category": cat_k,
                "target_weight_pct": round(target_weights[k] * 100.0, 2),
                "actual_weight_pct": round(actual_weights.get(k, 0.0) * 100.0, 2),
                "drift_pct": round((actual_weights.get(k, 0.0) - target_weights[k]) * 100.0, 2),
                "allocation_usd": round(alloc_usd.get(k, 0.0), 2),
                "tick_pnl_usd": round(sleeve_tick_pnl.get(k, 0.0), 4),
            }
        )

    cum_tier0_yield = as_float(state.get("cum_tier0_lending_yield_usd"))
    cum_hlp_yield = as_float(state.get("cum_hlp_savings_yield_usd"))
    if (not is_initial) and (not nav_guard_triggered):
        cum_tier0_yield = round(cum_tier0_yield + max(0.0, as_float(sleeve_tick_pnl.get("tier0_lending_reserve"))), 4)
        cum_hlp_yield = round(cum_hlp_yield + max(0.0, as_float(sleeve_tick_pnl.get("hlp_savings_reserve"))), 4)
    tier0_first_ms = as_int(state.get("tier0_lending_first_ts_ms"), 0)
    if tier0_first_ms <= 0 and as_float(alloc_usd.get("tier0_lending_reserve")) > 0.0:
        tier0_first_ms = ts_ms

    sp_state_for_ll = read_json_safe(data_root / "hl_spot_perp_paper" / "state.json") or {}
    sp_eq_for_ll = max(as_float(sp_state_for_ll.get("equity_usd"), 100_000.0), 1.0)
    sp_alloc_scale = max(0.0, as_float(alloc_usd.get("spot_perp_paper"))) / sp_eq_for_ll
    sp_positions_ll = sp_state_for_ll.get("positions")
    boros_locked_usd = (
        sum(
            max(0.0, as_float(p.get("boros_margin_usd")))
            for p in (sp_positions_ll.values() if isinstance(sp_positions_ll, dict) else ())
            if isinstance(p, dict) and (p.get("rate_mode") == "boros_fixed" or p.get("boros_locked"))
        )
        * sp_alloc_scale
    )
    liquidity_ladder = compute_liquidity_ladder(
        alloc_usd,
        sleeves,
        boros_locked_usd=boros_locked_usd,
        cta_gross_leverage=as_float(cta_state.get("gross_leverage"), live_cta_gross_lev),
    )
    dd_brake_actions: dict[str, str] = {}
    if cfg.enable_sleeve_dd_brake:
        for s_name, s_info in sleeves.items():
            if s_name in ("tier0_lending_reserve", "hlp_savings_reserve"):
                continue
            dd_val = as_float(s_info.get("trailing_dd_pct"))
            if dd_val >= cfg.sleeve_dd_stop_pct:
                dd_brake_actions[s_name] = f"stop({dd_val:.2f}%>={cfg.sleeve_dd_stop_pct:.1f}%)"
            elif dd_val >= cfg.sleeve_dd_warn_pct:
                dd_brake_actions[s_name] = f"halve({dd_val:.2f}%>={cfg.sleeve_dd_warn_pct:.1f}%)"

    look_through_hlp_weight_pct = round(
        (actual_weights.get("hlp_savings_reserve", 0.0) + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share)
        * 100.0,
        2,
    )
    yield_stack_weight = round(actual_weights.get("hyperevm_yield_stack", 0.0), 4)
    _ys_t0_info = sleeves.get("tier0_lending_reserve") or {}
    _ys_ref_w = yield_stack_weight if yield_stack_weight > 0.0 else _effective_yield_stack_cap(eff_cfg, _ys_t0_info)
    _ys_blended_apr, _ys_proto_weights = _compute_yield_stack_blended_apr(eff_cfg, _ys_t0_info, _ys_ref_w)
    yield_stack_apr_pct = round(_ys_blended_apr, 2)
    cta_alloc_swept_usd = 0.0
    cta_alloc_cur = max(0.0, as_float(alloc_usd.get("crisis_cta")))
    if cta_alloc_cur > 0.0:
        cta_lev_cur = as_float(cta_state.get("gross_leverage"), live_cta_gross_lev)
        cta_rem_frac = max(0.0, 1.0 - min(1.0, max(0.0, cta_lev_cur)))
        cta_swept_sh_cur = min(cta_rem_frac, max(0.0, as_float(cta_state.get("idle_collateral_swept_share"), 0.0)))
        cta_alloc_swept_usd = cta_alloc_cur * cta_swept_sh_cur
    scaled_sleeve_swept_usd = (
        sum(
            max(0.0, as_float(alloc_usd.get(k))) * max(0.0, min(1.0, as_float(s.get("swept_share"), 0.0)))
            for k, s in sleeves.items()
            if isinstance(s, dict)
            and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        + cta_alloc_swept_usd
    )
    standalone_sleeves_swept_usd = sum(
        max(0.0, as_float(s.get("swept_treasury_usd"), 0.0))
        for s in sleeves.values()
        if isinstance(s, dict)
    )
    treasury_pool_summary = {
        "master_tier0_reserve_usd": round(as_float(alloc_usd.get("tier0_lending_reserve")), 2),
        "sleeve_swept_treasury_usd": round(scaled_sleeve_swept_usd, 2),
        "standalone_sleeves_swept_usd": round(standalone_sleeves_swept_usd, 2),
        "sleeve_in_centralized_treasury": sorted(
            k for k, s in sleeves.items() if bool(s.get("in_centralized_treasury"))
        ),
        "pullback_active_sleeves": sorted(
            k for k, s in sleeves.items() if bool(s.get("capital_pullback_on_signal"))
        ),
    }

    hist_rebal_sum = 0.0
    if rebal_path.is_file():
        try:
            _rdf = pd.read_parquet(rebal_path)
            if not _rdf.empty and "cost_usd" in _rdf.columns:
                hist_rebal_sum = float(_rdf["cost_usd"].fillna(0.0).abs().sum())
        except Exception:
            hist_rebal_sum = 0.0
    tick_overlay_rebal_cost = 0.0 if nav_guard_triggered else overlay_rebal_cost_usd
    eff_cum_pa_rebal_cost = round(
        as_float(state.get("cum_portable_alpha_rebal_cost_usd"), 0.0) + tick_overlay_rebal_cost,
        4,
    )
    hist_bootstrap_cost = as_float(state.get("bootstrap_cost_usd"), 0.0)
    if is_initial:
        hist_bootstrap_cost = round(physical_rebal_cost_usd, 4)
    elif hist_bootstrap_cost <= 0.0 and ticks_path.is_file():
        try:
            _tdf = pd.read_parquet(ticks_path)
            if not _tdf.empty:
                r0 = _tdf.iloc[0]
                r0_reb = abs(as_float(r0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in _tdf.columns else 0.0
                r0_ov = abs(as_float(r0.get("overlay_rebal_cost_usd"), 0.0)) if "overlay_rebal_cost_usd" in _tdf.columns else 0.0
                r0_phys = max(0.0, r0_reb - r0_ov)
                if r0_phys > 0.0 and not bool(r0.get("rebalanced", False)):
                    hist_bootstrap_cost = round(r0_phys, 4)
                elif "equity_usd" in _tdf.columns and not bool(r0.get("rebalanced", False)):
                    gap0 = start_cap - as_float(r0.get("equity_usd"), start_cap) - r0_ov
                    if 0.0 < gap0 <= start_cap * 0.002:
                        hist_bootstrap_cost = round(gap0, 4)
        except Exception as exc:
            # Intentional broad catch: best-effort historical bootstrap-cost detection (pandas/pyarrow errors).
            logger.warning("autopilot_bootstrap_cost_detect_failed path=%s: %s", ticks_path, safe_exc_summary(exc))
    tick_nav_rebal_cost = 0.0 if nav_guard_triggered else rebal_cost_usd
    nav_deducted_cum_rebal_cost = round(
        as_float(state.get("cum_rebalance_cost_usd"), 0.0) + tick_nav_rebal_cost,
        4,
    )
    hist_tail_sweep_cost = 0.0
    if ticks_path.is_file():
        try:
            _tdf_ts = pd.read_parquet(ticks_path)
            if len(_tdf_ts) >= 2 and "rebalance_cost_usd" in _tdf_ts.columns and "rebalanced" in _tdf_ts.columns:
                _sub_ts = _tdf_ts.iloc[1:]
                _reb_mask = _sub_ts["rebalanced"].fillna(False).astype(bool)
                _non_reb = _sub_ts[~_reb_mask]
                if not _non_reb.empty:
                    _nr_reb = pd.to_numeric(_non_reb["rebalance_cost_usd"], errors="coerce").fillna(0.0).abs()
                    _nr_ov = (
                        pd.to_numeric(_non_reb["overlay_rebal_cost_usd"], errors="coerce").fillna(0.0).abs()
                        if "overlay_rebal_cost_usd" in _non_reb.columns
                        else 0.0
                    )
                    hist_tail_sweep_cost = float(np.maximum(0.0, _nr_reb - _nr_ov).sum())
        except Exception:
            hist_tail_sweep_cost = 0.0
    cur_tail_sweep_cost = tick_nav_rebal_cost if (not is_initial and not should_rebalance) else 0.0
    reconstructed_cum_rebal_cost = round(
        hist_bootstrap_cost + hist_rebal_sum + eff_cum_pa_rebal_cost + hist_tail_sweep_cost + cur_tail_sweep_cost,
        4,
    )
    rebal_cost_reconciliation_adj_usd = round(
        reconstructed_cum_rebal_cost - nav_deducted_cum_rebal_cost,
        4,
    )
    eff_cum_rebal_cost = nav_deducted_cum_rebal_cost

    eff_last_rebal_ms = max(as_int(state.get("last_rebalance_ms"), 0), as_int(state.get("last_rebalance_ts_ms"), 0))
    post_locked_tranches = [
        t for t in hlp_tranches if hlp_lockup_ms > 0 and (ts_ms - t["ts_ms"]) < hlp_lockup_ms and t["amount_usd"] > 1e-4
    ]
    post_hlp_lockup_active = bool(post_locked_tranches and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6)
    if post_hlp_lockup_active:
        post_newest_ts = max(t["ts_ms"] for t in post_locked_tranches)
        if ts_ms < post_newest_ts:
            post_hlp_lockup_remaining_h = round(max(0.0, cfg.hlp_lockup_hours), 2)
        else:
            post_hlp_lockup_remaining_h = round(
                max(0.0, (hlp_lockup_ms - (ts_ms - post_newest_ts)) / 3_600_000.0), 2
            )
    else:
        post_hlp_lockup_remaining_h = 0.0
    active_flow_netting = actual_flow_netting if (should_rebalance and not is_initial) else flow_netting

    tick_mgmt_fee_passive_usd = (
        round(mgmt_fee_usd * passive_reserve_share, 4)
        if (cfg.charge_mgmt_fee_on_passive_reserves and mgmt_fee_usd > 0.0)
        else 0.0
    )
    weight_constraints_active: list[dict[str, Any]] = []
    all_wc_keys = sorted(set(target_weights) | set(actual_weights))
    deficits = [
        (k_d, as_float(target_weights.get(k_d)) - as_float(actual_weights.get(k_d)))
        for k_d in all_wc_keys
        if as_float(target_weights.get(k_d)) - as_float(actual_weights.get(k_d)) > 0.002
    ]
    deficits.sort(key=lambda kv: -kv[1])
    top_blocked_dest = deficits[0][0] if deficits else None
    for k_wc in all_wc_keys:
        tw_wc = round(as_float(target_weights.get(k_wc)), 4)
        aw_wc = round(as_float(actual_weights.get(k_wc)), 4)
        if abs(aw_wc - tw_wc) <= 0.002:
            continue
        if aw_wc > tw_wc:
            if k_wc == "hlp_savings_reserve" and post_hlp_lockup_active:
                c_reason = "hlp_96h_lockup_active"
            elif should_rebalance and not is_initial and cfg.max_single_step_unwind_frac < 1.0:
                c_reason = f"max_single_step_unwind_{int(round(cfg.max_single_step_unwind_frac * 100))}pct"
            elif rebalance_skip_reason:
                c_reason = rebalance_skip_reason
            elif cb_halted:
                c_reason = "circuit_breaker_halted"
            else:
                c_reason = "deadband_or_step_constraint"
            weight_constraints_active.append(
                {
                    "sleeve": k_wc,
                    "target_weight": tw_wc,
                    "actual_weight": aw_wc,
                    "clamp_reason": c_reason,
                    "blocked_destination_sleeve": top_blocked_dest if top_blocked_dest != k_wc else None,
                }
            )

    state.update(
        {
            "gross_equity_usd": gross_equity,
            "equity_usd": gross_equity,  # Standard key for downstream analytics readers
            "net_equity_usd": net_equity,
            "gross_share_price": gross_share,
            "net_share_price": net_share,
            "hwm_net_share_price": hwm_share,
            "hwm_hurdle_share_price": round(hwm_hurdle_share, 8),
            "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
            "pre_perf_net_equity_usd": round(pre_perf_net, 4),
            "accrued_perf_fee_usd": accrued_perf_fee_usd,
            "perf_fee_period": eff_period_key,
            "perf_fee_crystallization": cfg.perf_fee_crystallization,
            "gross_return_pct": gross_ret_pct,
            "net_return_pct": net_ret_pct,
            "cum_mgmt_fee_usd": round(as_float(state.get("cum_mgmt_fee_usd"), 0.0) + mgmt_fee_usd, 4),
            "cum_mgmt_fee_on_passive_reserves_usd": round(
                as_float(state.get("cum_mgmt_fee_on_passive_reserves_usd"), 0.0) + tick_mgmt_fee_passive_usd, 4
            ),
            "cum_perf_fee_usd": round(as_float(state.get("cum_perf_fee_usd"), 0.0) + perf_fee_usd, 4),
            "weight_constraints_active": weight_constraints_active,
            "cum_rebalance_cost_usd": eff_cum_rebal_cost,
            "reconstructed_cum_rebalance_cost_usd": reconstructed_cum_rebal_cost,
            "rebalance_cost_reconciliation_adj_usd": rebal_cost_reconciliation_adj_usd,
            "bootstrap_cost_usd": round(hist_bootstrap_cost, 4),
            "cum_tier0_lending_yield_usd": cum_tier0_yield,
            "cum_hlp_savings_yield_usd": cum_hlp_yield,
            "cum_yield_collateral_usd": round(
                as_float(state.get("cum_yield_collateral_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_yield_collateral_usd),
                4,
            ),
            "cum_margin_netting_recycle_usd": round(
                as_float(state.get("cum_margin_netting_recycle_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_margin_netting_recycle_usd),
                4,
            ),
            "cum_portable_alpha_net_pnl_usd": round(
                as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_portable_alpha_net_pnl_usd),
                4,
            ),
            "cum_portable_alpha_opp_cost_usd": round(
                as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_portable_alpha_opp_cost_usd),
                4,
            ),
            "cum_portable_alpha_rebal_cost_usd": eff_cum_pa_rebal_cost,
            "cum_fee_accrual_rounding_usd": cum_fee_accrual_rounding,
            "unattributed_pnl_breakdown_usd": {
                "fee_accrual_rounding_usd": round(cum_fee_accrual_rounding, 2),
            },
            "tier0_lending_first_ts_ms": tier0_first_ms,
            "last_tick_ms": ts_ms,
            "last_rebalance_ms": eff_last_rebal_ms,
            "last_rebalance_ts_ms": eff_last_rebal_ms,
            "hlp_last_deposit_ts_ms": hlp_last_deposit_ts_ms,
            "hlp_tranches": hlp_tranches,
            "cta_marks_ts_ms": (as_int(state.get("cta_marks_ts_ms"), 0) or prev_ms) if nav_guard_triggered else ts_ms,
            "observed_at_utc": obs_utc,
            "target_weights": target_weights,
            "actual_weights": actual_weights,
            "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
            "yield_stack_weight": yield_stack_weight,
            "yield_stack_apr_pct": yield_stack_apr_pct,
            "yield_stack_protocol_weights": _ys_proto_weights,
            "treasury_pool": treasury_pool_summary,
            "sleeve_allocations_usd": alloc_usd,
            "last_sleeve_equities": last_eq_map,
            "last_sleeve_sources": last_sleeve_sources,
            "last_sleeve_deployed_fracs": last_sleeve_deployed_fracs,
            "last_sleeve_idle_yield_usd": last_sleeve_idle_yield_usd,
            "sleeve_cum_pnl_usd": {
                k: round(as_float((state.get("sleeve_cum_pnl_usd") or {}).get(k)) + as_float(sleeve_tick_pnl.get(k)), 4)
                for k in (set(state.get("sleeve_cum_pnl_usd") or {}) | set(sleeve_tick_pnl) | set(alloc_usd))
            },
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_pnl_backfill_v3": True,
            "rebalance_reasons": dict(state.get("rebalance_reasons") or {}),
            "rebalance_skip_counts": dict(state.get("rebalance_skip_counts") or {}),
            "cum_turnover_usd": round(as_float(state.get("cum_turnover_usd")), 2),
            "sleeves": sleeve_summary,
            "cta_state": cta_state,
            "risk_telemetry": {
                "gross_leverage": weighted_lev,
                "leverage_30d_avg": lev_30d_avg,
                "leverage_30d_max": lev_30d_max,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "cta_net_ret_pct": round(cta_net_ret * 100.0, 4) if (not nav_guard_triggered and math.isfinite(cta_net_ret)) else 0.0,
                "directional_sleeve_pct": round(actual_weights.get("crisis_cta", 0.0) * 100.0, 2),
                "tier0_reserve_pct": round(actual_weights.get("tier0_lending_reserve", 0.0) * 100.0, 2),
                "hlp_reserve_pct": round(actual_weights.get("hlp_savings_reserve", 0.0) * 100.0, 2),
                "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
                "yield_stack_weight": yield_stack_weight,
                "yield_stack_apr_pct": yield_stack_apr_pct,
                "reserve_sleeve_pct": round(
                    (
                        actual_weights.get("tier0_lending_reserve", 0.0)
                        + actual_weights.get("hlp_savings_reserve", 0.0)
                        + actual_weights.get("hyperevm_yield_stack", 0.0)
                    )
                    * 100.0,
                    2,
                ),
                "tier0_lending_apr_pct": round(
                    as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), cfg.default_tier0_lending_apr_pct),
                    2,
                ),
                "hlp_reserve_apr_pct": round(
                    as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct),
                    2,
                ),
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "l1_weight_drift_pct": post_l1_drift_pct,
                "pre_rebalance_l1_drift_pct": pre_rebalance_l1_drift_pct,
                "rebalanced_this_tick": bool(should_rebalance and not is_initial),
                "rebalance_reason": rebal_reason,
                "rebalance_skip_reason": rebalance_skip_reason,
                "emergency_breach_triggers": emergency_breach_triggers,
                "hours_since_last_rebalance": hours_since_last_rebal,
                "min_rebalance_interval_hours": cfg.min_rebalance_interval_hours,
                "est_rebalance_cost_usd": round(est_rebal_cost_usd, 4),
                "est_rebalance_cost_before_netting_usd": round(est_naive_cost_usd, 4),
                "delta_expected_daily_net_carry_usd": round(delta_expected_daily_net_carry_usd, 4),
                "point_delta_expected_daily_net_carry_usd": round(
                    as_float(payback_uncertainty_diag.get("point_delta_daily_usd"), delta_expected_daily_net_carry_usd), 4
                ),
                "uncertainty_adjusted_payback_active": bool(cfg.enable_uncertainty_adjusted_payback),
                "expected_7d_yield_uplift_usd": expected_7d_yield_uplift_usd,
                "rebalance_payback_days_est": rebalance_payback_days_est,
                "rebalance_payback_ok": bool(rebal_payback_ok),
                "policy_floor_cold_start_payback_override": bool(policy_floor_cold_start_payback_override),
                "hlp_lockup_active": post_hlp_lockup_active,
                "hlp_lockup_remaining_hours": post_hlp_lockup_remaining_h,
                "hlp_lockup_blocked_weight_pct": round(hlp_lockup_blocked_w * 100.0, 2),
                "dust_unwound_sleeves": dust_unwound_sleeves,
                "tail_sweep_usd": tail_sweep_usd,
                "mgmt_fee_base_mult": round(mgmt_fee_base_mult, 4),
                "hwm_hurdle_share_price": round(hwm_hurdle_share, 8),
                "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
                "venue_breakdown_usd": venue_breakdown,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
                "circuit_breaker_halted": cb_halted,
                "circuit_breaker_reason": cb_halt_reason,
                "liquidity_ladder": liquidity_ladder,
                "dd_brake_actions": dd_brake_actions,
                "bleeding_scaleup_blocks": bleeding_scaleup_blocks,
                "dynamic_idle_floor_release": dynamic_idle_floor_telemetry,
                "cusum_decay_brake": cusum_decay_telemetry,
                "smart_autopilot": smart_autopilot_regime_summary,
            },
        }
    )

    # Persist post-tick Portable Alpha Overlay (computed & cost-deducted above before NAV/fees)
    cta_idle_post_for_pa = max(
        as_float(cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, live_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    hwm_gross_share_pa = max(as_float(state.get("hwm_gross_share_price"), 1.0), gross_share)
    state["hwm_gross_share_price"] = round(hwm_gross_share_pa, 6)
    state["portable_alpha_overlay_usd"] = pa_post_overlay_usd
    if pa_post_overlay_usd and not nav_guard_triggered:
        ov_extra_lev = sum(
            (ov_u / max(gross_equity, 1.0)) * as_float((sleeves.get(ov_k) or {}).get("leverage"), 1.5)
            for ov_k, ov_u in pa_post_overlay_usd.items()
        )
        weighted_lev = round(weighted_lev + ov_extra_lev, 3)
        state["risk_telemetry"]["gross_leverage"] = weighted_lev

    try:
        netting_report = build_autopilot_netting_snapshot(
            data_root,
            state,
            now_ms=ts_ms,
            est_fee_bps=cfg.rebalance_cost_bps,
            rebalance_flow_netting=active_flow_netting,
            tier0_apr_pct=tier0_apr_cta,
            overlay_alloc_usd=pa_post_overlay_usd or None,
        )
    except AttributeError:
        # Defense-in-depth when a sleeve state.json on disk has malformed non-dict positions
        netting_report = {}
    post_freed_margin = (
        max(0.0, as_float(netting_report.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_post_alloc_usd = {
        k: max(0.0, as_float(alloc_usd.get(k))) + pa_post_overlay_usd.get(k, 0.0)
        for k in (set(alloc_usd) | set(pa_post_overlay_usd))
    }
    cap_eff_post = compute_yield_collateral_layer(
        effective_post_alloc_usd,
        sleeves,
        portfolio_nav_usd=gross_equity,
        cta_idle_collateral_share=cta_idle_post_for_pa,
        cta_gross_leverage=live_cta_gross_lev,
        freed_hc_margin_usd=post_freed_margin,
        cfg=yield_collat_cfg,
    )
    if cfg.enable_portable_alpha_overlay:
        # Refresh partition check with live post_freed_margin while keeping overlay weights fixed
        pa_telemetry["recycled_hc_margin_usd"] = round(cap_eff_post.recycled_hc_margin_usd, 2)
        pa_telemetry["net_margin_util_pct"] = round(cap_eff_post.margin_utilization_pct, 2)
        pa_telemetry["net_stressed_mmr_x"] = round(cap_eff_post.stressed_mmr_coverage_x, 2)
    pa_telemetry["tick_overlay_net_pnl_usd"] = round(0.0 if nav_guard_triggered else tick_portable_alpha_net_pnl_usd, 4)
    pa_telemetry["tick_overlay_opp_cost_usd"] = round(0.0 if nav_guard_triggered else tick_portable_alpha_opp_cost_usd, 4)
    pa_telemetry["tick_overlay_rebal_cost_usd"] = round(0.0 if nav_guard_triggered else overlay_rebal_cost_usd, 4)
    pa_telemetry["tick_overlay_turnover_usd"] = round(0.0 if nav_guard_triggered else overlay_turnover_usd, 2)
    pa_telemetry["tick_overlay_exec_notional_usd"] = round(0.0 if nav_guard_triggered else overlay_exec_notional_usd, 2)
    pa_telemetry["cum_overlay_net_pnl_usd"] = round(as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_opp_cost_usd"] = round(as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_rebal_cost_usd"] = round(as_float(state.get("cum_portable_alpha_rebal_cost_usd"), 0.0), 4)
    state["risk_telemetry"]["portable_alpha"] = pa_telemetry
    state["risk_telemetry"]["promoted_alpha_pool_graduation"] = {
        **pap_grad_tick,
        "autopilot_actual_weight_pct": round(actual_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
        "autopilot_target_weight_pct": round(target_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
    }
    state["risk_telemetry"]["capital_efficiency"] = {
        **cap_eff_post.to_dict(),
        "yield_bearing_margin_enabled": bool(cfg.enable_yield_bearing_margin_collateral),
        "standing_margin_netting_recycle_enabled": bool(cfg.enable_standing_margin_netting_recycle),
        "tick_yield_collateral_usd": round(0.0 if nav_guard_triggered else tick_yield_collateral_usd, 4),
        "tick_margin_netting_recycle_usd": round(0.0 if nav_guard_triggered else tick_margin_netting_recycle_usd, 4),
    }
    state["risk_telemetry"]["netting_efficiency_pct"] = netting_report.get("netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["netted_notional_usd"] = netting_report.get("netted_notional_usd", 0.0)
    state["risk_telemetry"]["matched_internal_volume_usd"] = netting_report.get("matched_internal_volume_usd", 0.0)
    state["risk_telemetry"]["net_delta_vector"] = netting_report.get("net_delta_vector", {})
    state["risk_telemetry"]["netting_fee_savings_usd"] = netting_report.get("estimated_fee_savings_usd", 0.0)
    state["risk_telemetry"]["pretrade_netting_efficiency_pct"] = netting_report.get("pretrade_netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["pretrade_estimated_fee_savings_usd"] = netting_report.get("pretrade_estimated_fee_savings_usd", 0.0)
    state["risk_telemetry"]["standing_freed_margin_usd"] = netting_report.get("standing_freed_margin_usd", 0.0)
    state["risk_telemetry"]["standing_margin_recycle_apr_pct"] = netting_report.get("standing_margin_recycle_apr_pct", 0.0)
    state["risk_telemetry"]["rebalance_flow_netting_efficiency_pct"] = round(
        as_float(active_flow_netting.get("netting_efficiency_pct")), 2
    )
    state["risk_telemetry"]["rebalance_flow_netted_notional_usd"] = round(
        as_float(active_flow_netting.get("netted_notional_usd")), 2
    )
    state["risk_telemetry"]["rebalance_flow_matched_internal_volume_usd"] = round(
        as_float(
            active_flow_netting.get("matched_internal_volume_usd"),
            as_float(active_flow_netting.get("matched_one_way_notional_usd")),
        ),
        2,
    )
    state["risk_telemetry"]["rebalance_flow_netting_fee_savings_usd"] = round(rebal_flow_netting_savings_usd, 4)

    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    state["build_sha"] = current_build_sha()
    state["config_hash"] = compute_config_hash(cfg)
    # Retain last_target_weights baseline across deferred ticks until a rebalance executes;
    # only initialize once for legacy states that lack the baseline.
    if not isinstance(state.get("last_target_weights"), dict):
        state["last_target_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
    if not isinstance(state.get("last_post_rebal_weights"), dict):
        state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}

    # Append the tick row BEFORE persisting state: if anything fails in between, the retry re-runs
    # the same interval from the old state instead of leaving state ahead of ticks.parquet.
    _append_parquet(
        ticks_path,
        [
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": gross_equity,
                "net_equity_usd": net_equity,
                "gross_share_price": gross_share,
                "net_share_price": net_share,
                "gross_return_pct": gross_ret_pct,
                "net_return_pct": net_ret_pct,
                "gross_leverage": weighted_lev,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "cta_net_ret_pct": round(cta_net_ret * 100.0, 4) if (not nav_guard_triggered and math.isfinite(cta_net_ret)) else 0.0,
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "rebalanced": bool(should_rebalance and not is_initial),
                "rebalance_cost_usd": rebal_cost_usd,
                "overlay_rebal_cost_usd": round(tick_overlay_rebal_cost, 4),
                "tier0_lending_apr_pct": round(tier0_apr_cta, 4),
                "nav_guard_triggered": nav_guard_triggered,
                "build_sha": state["build_sha"],
                "config_hash": state["config_hash"],
            }
        ],
    )
    write_json_atomic(state_path, state)
    return {"state": state}


def format_autopilot_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    lines = [
        f"# Hyperliquid Neutral Autopilot — Master Portfolio ({st.get('observed_at_utc', '')})",
        "",
        f"- **Gross Equity:** `${st['gross_equity_usd']:,.2f}` (`{st['gross_return_pct']:+.4f}%` · Share `${st['gross_share_price']:.4f}`)",
        f"- **Net Equity (1% mgmt / 10% HWM perf):** `${st['net_equity_usd']:,.2f}` (`{st['net_return_pct']:+.4f}%` · Share `${st['net_share_price']:.4f}`)",
        f"- **Risk:** Leverage `{rt.get('gross_leverage', 0):.2f}x` (30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"CTA Cap `{rt.get('directional_sleeve_pct', 0):.2f}%` (Net Dir `{rt.get('net_directional_exposure_pct', 0):+.2f}%`) · "
        f"Reserve `{rt.get('reserve_sleeve_pct', 0):.2f}%` · Max Drift `{rt.get('max_weight_drift_pct', 0):.2f}%`",
        "",
        "| Sleeve | Category | Target % | Actual % | Drift % | Allocation | Tick PnL |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in st.get("sleeves") or []:
        lines.append(
            f"| **{s['name']}** | {s['category']} | {s['target_weight_pct']:.2f}% | {s['actual_weight_pct']:.2f}% | "
            f"{s['drift_pct']:+.2f}% | ${s['allocation_usd']:,.2f} | ${s['tick_pnl_usd']:+.2f} |"
        )
    cta_assets = (st.get("cta_state") or {}).get("assets") or {}
    if cta_assets:
        lines += [
            "",
            "## Crisis-Alpha Directional CTA Sleeve (TSMOM 10d/20d/40d, <= 5% Cap)",
            "",
            "| Asset | Close | TSMOM Signal | Ann Vol | Weight |",
            "|---|---:|---:|---:|---:|",
        ]
        for c, a in sorted(cta_assets.items()):
            px_s = f"${a['last_close']:,.2f}" if a["last_close"] >= 10.0 else f"${a['last_close']:.4f}"
            lines.append(
                f"| **{c}** | {px_s} | {a['tsmom_signal']:+.3f} | "
                f"{a['ann_vol_pct']:.1f}% | {a['weight']:+.2f} |"
            )
    return "\n".join(lines) + "\n"


def format_autopilot_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    return (
        f"<h1>🧭 Neutral Autopilot Master · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Gross: <b>${st['gross_equity_usd']:,.2f}</b> ({st['gross_return_pct']:+.3f}%) · "
        f"Net HWM: <b>${st['net_equity_usd']:,.2f}</b> ({st['net_return_pct']:+.3f}%)</p>"
        f"<p>Lev: <b>{rt.get('gross_leverage', 0):.2f}x</b> · CTA: <b>{rt.get('directional_sleeve_pct', 0):.1f}%</b> "
        f"(dir {rt.get('net_directional_exposure_pct', 0):+.2f}%) · Reserve: <b>{rt.get('reserve_sleeve_pct', 0):.1f}%</b> · "
        f"Drift: {rt.get('max_weight_drift_pct', 0):.2f}%</p>"
    )
