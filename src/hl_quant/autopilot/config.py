"""Autopilot constants, logger, YAML-backed defaults and ``AutopilotConfig``.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
import logging
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any
import yaml

import pandas as pd

from hl_quant.storage.tick_commit import append_frame
from hl_quant.log_safety import safe_exc_summary
from hl_quant.alpha.cta.crisis_cta import CTA_UNIVERSE as CTA_UNIVERSE
from hl_quant.common.num import as_float
from hl_quant.domain.strategy_registry import event_alpha_sleeve_ids, xsec_engine_ids


# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

# Keep the historical logger name so log routing / caplog filters on ``hl_quant.hl_autopilot`` still match.
logger = logging.getLogger("hl_quant.hl_autopilot")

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
    "options_vrp_paper": 3.0,
    "hip3_tradfi_mm_paper": 0.5,
    "hip3_equity_rv_paper": 1.5,
    "cex_dex_basis_paper": 2.5,
    "crowding_fade_paper": 2.0,
    "hlp_flow_liq_paper": 2.0,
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
    "uninvested_cash": "Uninvested cash (no yield)",
    "tier0_lending_reserve": "Savings / Tier-0 Lending",
    "hlp_savings_reserve": "HLP Reserve (<=20%)",
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "Directional CTA",
    "options_vrp_paper": "Options VRP (Vol Surface)",
    "hip3_tradfi_mm_paper": "HIP-3 TradFi MM",
    "hip3_equity_rv_paper": "HIP-3 Equity RV",
    "cex_dex_basis_paper": "CEXxDEX Basis MR",
    "crowding_fade_paper": "Crowding Fade",
    "hlp_flow_liq_paper": "HLP Flow & Liq Magnet",
}


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        append_frame(path, pd.DataFrame(rows))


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


def _load_promoted_pool_graduation_yaml_defaults(config_root: Path | None = None) -> dict[str, Any]:
    """Read declarative ``promoted_alpha_pool_graduation`` policy from ``config/strategies/autopilot.yaml``."""
    from hl_quant.promoted_pool_policy import load_promoted_pool_graduation_policy

    pol = load_promoted_pool_graduation_policy(config_root=config_root)
    return asdict(pol)


# ``AutopilotConfig()`` resolves 15 field defaults from ``autopilot.yaml``; loading the document once per
# field deep-copies the whole YAML tree 15 times per construction (and four constructions run at import
# time as default arguments). Memoize the parsed defaults per file version instead: the key carries the
# file's mtime and size, so an edited ``autopilot.yaml`` is still picked up on the next construction.
_YAML_DEFAULTS_MEMO_LOCK = threading.Lock()
_YAML_DEFAULTS_MEMO: dict[tuple[str, str, int, int], Any] = {}
_YAML_DEFAULTS_MEMO_MAX = 32


def _autopilot_yaml_version() -> tuple[str, int, int] | None:
    from hl_quant.common.config_loader import default_config_root

    path = default_config_root() / "strategies" / "autopilot.yaml"
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def _memoized_yaml_defaults(kind: str, compute: Callable[[], Any]) -> Any:
    version = _autopilot_yaml_version()
    if version is None:
        return compute()
    key = (kind, *version)
    with _YAML_DEFAULTS_MEMO_LOCK:
        if key in _YAML_DEFAULTS_MEMO:
            return _YAML_DEFAULTS_MEMO[key]
    value = compute()
    with _YAML_DEFAULTS_MEMO_LOCK:
        if len(_YAML_DEFAULTS_MEMO) >= _YAML_DEFAULTS_MEMO_MAX:
            _YAML_DEFAULTS_MEMO.clear()
        _YAML_DEFAULTS_MEMO[key] = value
    return value


def _boros_sandbox_yaml_defaults() -> tuple[float, int]:
    return _memoized_yaml_defaults("boros_sandbox", _load_boros_sandbox_yaml_defaults)


def _promoted_pool_graduation_yaml_defaults() -> Mapping[str, Any]:
    return _memoized_yaml_defaults(
        "promoted_alpha_pool_graduation",
        lambda: MappingProxyType(_load_promoted_pool_graduation_yaml_defaults()),
    )


def _default_boros_sandbox_weight_cap() -> float:
    return _boros_sandbox_yaml_defaults()[0]


def _default_boros_sandbox_min_open_positions() -> int:
    return _boros_sandbox_yaml_defaults()[1]


def _default_promoted_pool_grad_field(field_name: str) -> Any:
    return _promoted_pool_graduation_yaml_defaults()[field_name]


@dataclass(frozen=True, slots=True)
class AutopilotConfig:
    starting_capital_usd: float = 250_000.0
    max_single_sleeve_weight: float = 0.40
    min_reserve_weight: float = 0.10
    target_reserve_weight: float = 0.19
    min_tier0_reserve_weight: float = 0.10
    max_hlp_reserve_weight: float = 0.10
    target_hlp_reserve_weight: float = 0.09
    max_directional_weight: float = 0.05  # Capital Autopilot hard cap: <= 5% Directional CTA
    rebalance_deadband_pct: float = 3.0  # Active<->active deadband (8-10% in prod) to suppress churn
    rebalance_l1_deadband_pct: float = 8.0  # Or total L1 drift sum(|actual - target|) >= N%
    reserve_to_alpha_deadband_pct: float = 0.0  # > 0 enables responsive deadband for passive reserve -> alpha transfers
    min_rebalance_interval_hours: float = 72.0  # Cooldown (48-72h) between active<->active rebalances
    reserve_to_alpha_cooldown_hours: float = 0.0  # > 0 enables short asymmetric cooldown (4-6h) for Tier-0 reserve -> alpha
    rebalance_cooldown_jitter_minutes: float = 5.0  # Cron-jitter allowance (min) so e.g. 23.998h satisfies a 24h cooldown
    max_rebalance_payback_days: float = 0.0  # > 0 skips fee-charging non-breach rebalances if carry uplift payback > N days
    min_rebalance_gain_to_cost_ratio: float = 0.0  # > 0 requires expected carry gain >= N * rebalance cost
    # > 0: payback gate values XS sleeves at the allocator's shrunk winsorized mean (days / (days + N))
    # instead of the z-score lower bound, which pins volatile tracks to Tier-0 for months.
    payback_mean_shrink_days: float = 0.0
    # > 0: payback gate reads the same full_returns[-N:] daily track as VolTargetSharpePolicy.
    payback_xs_lookback_days: int = 0
    enable_regime_shift_guard: bool = False  # Opt-in non-protective regime_shift payback & cooldown guard
    regime_shift_guard_max_payback_days: float = 14.0
    regime_shift_guard_cooldown_hours: float = 24.0
    regime_shift_guard_min_cost_bps: float = 8.0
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
    mgmt_fee_annual_pct: float = 1.0  # Model Capital Autopilot 1% annual management fee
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
    # Moving capital into or out of the Yield Stack is not free: bridges off HyperEVM, Pendle PT AMM swaps
    # and synthetic-dollar mint/redeem fees. One-way cost charged on |delta weight| of the stack at rebalance
    # (0 = legacy: the stack counted as a free reserve).
    yield_stack_rebalance_cost_bps: float = 15.0
    # Hold the protocol mix inside the stack between ticks instead of re-optimizing it every hour at zero
    # cost. The mix moves to the excess-APR target only when the APR uplift repays the switch cost within
    # ``yield_stack_switch_payback_days``, or when a held protocol drops out of several snapshots in a row or
    # breaches its issuer cap by more than ``yield_stack_cap_tolerance`` (relative).
    hold_yield_stack_mix: bool = True
    yield_stack_switch_cost_bps: float = 15.0  # One-way cost of a protocol leg whose instrument is unknown
    # Per-instrument leg cost for mix switches: mint/redeem, + bridge off HyperEVM/HyperCore, + Pendle PT AMM
    # swap. Floating on HyperEVM 5 bps, floating elsewhere or PT on HyperEVM 15, PT on another chain 25.
    yield_stack_floating_cost_bps: float = 5.0
    yield_stack_cross_chain_cost_bps: float = 10.0
    yield_stack_pt_cost_bps: float = 10.0
    yield_stack_switch_payback_days: float = 14.0
    yield_stack_cap_tolerance: float = 0.05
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
    # Keep the healthy CEXxDEX floor whatever the momentary slot usage. Opportunities last hours, the
    # allocator moves in 6% steps behind a 5% deadband, and idle sleeve cash already earns Tier-0, so
    # scaling the floor by deployed_frac kept the sleeve underweight exactly when spreads opened.
    cex_dex_floor_ignores_deployment: bool = True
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
    # Quoted carry sleeves (spot/perp, cross-DEX, CEXxDEX, HIP-3, Boros): blend the quoted book APR toward the
    # realized sleeve track (net of basis MTM and fees) with this half-life; 0 trusts the quote alone.
    carry_quote_realized_half_life_days: float = 3.0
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
    # Outlier-robust expected APR for cross-sectional (xs_momentum_cluster) sleeves: daily buckets,
    # MAD winsorization, best-day trimming and a t-stat lower bound instead of annualizing cum return.
    enable_robust_xs_expected_apr: bool = False
    xs_expected_apr_z: float = 1.0  # lower-bound z on the daily mean excess over the reserve APR
    xs_expected_apr_half_life_days: float = 14.0  # >= 14d shrinkage toward the reserve APR
    xs_young_sleeve_min_days: float = 0.0  # > 0 (e.g. 14) caps xs sleeves younger than N days at xs_young_sleeve_weight_cap
    xs_young_sleeve_weight_cap: float = 0.10  # sandbox cap for young xs sleeves
    # Carry sleeves (spot/perp, cross-DEX, CEXxDEX, HIP-3, Boros) whose compounded live track over >= N days
    # AND forward estimate are both below Tier-0 keep at most below_reserve_weight_cap (0 = disabled).
    below_reserve_min_track_days: float = 0.0
    below_reserve_weight_cap: float = 0.01
    # When a full rotation fails the payback hurdle, also unwind over-target alpha/carry donors whose expected
    # APR is below Tier-0 into the reserve (moving capital to a higher-yield reserve always pays back).
    derisk_below_reserve_donors: bool = False
    # Fail-closed 3-stage Autopilot graduation for promoted_alpha_pool_paper: Shadow (0%) -> Sandbox (7d+) -> Core (14d+)
    promoted_pool_sandbox_weight_cap: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_weight_cap")))
    promoted_pool_core_weight_cap: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_weight_cap")))
    promoted_pool_min_active_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("min_active_models")))
    promoted_pool_sandbox_min_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("sandbox_min_models")))
    promoted_pool_sandbox_min_hours: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_min_hours")))
    promoted_pool_sandbox_min_sharpe: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_min_sharpe")))
    promoted_pool_sandbox_min_tstat: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_min_tstat")))
    promoted_pool_sandbox_max_dd_pct: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_max_dd_pct")))
    promoted_pool_sandbox_max_abs_btc_beta: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("sandbox_max_abs_btc_beta")))
    promoted_pool_core_min_models: int = field(default_factory=lambda: int(_default_promoted_pool_grad_field("core_min_models")))
    promoted_pool_core_min_hours: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_min_hours")))
    promoted_pool_core_min_sharpe: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_min_sharpe")))
    promoted_pool_core_min_tstat: float = field(default_factory=lambda: float(_default_promoted_pool_grad_field("core_min_tstat")))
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
    # Fixed per-sleeve weight caps set by a fixed-target risk profile (``FixedTargetPolicy``). A sleeve
    # listed here is capped at exactly this weight: readiness, young-sleeve, below-reserve, go-live,
    # unproven Micro-Alpha and CUSUM caps no longer apply to it. The sleeve drawdown brake still does.
    fixed_sleeve_caps: tuple[tuple[str, float], ...] = ()
    # Opt-in policy-level unproven Micro-Alpha cap (used by V5 live profile while keeping fixed_sleeve_caps intact).
    policy_micro_alpha_unproven_cap_weight: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.enable_regime_shift_guard:
            for key in (
                "enable_regime_shift_guard",
                "regime_shift_guard_max_payback_days",
                "regime_shift_guard_cooldown_hours",
                "regime_shift_guard_min_cost_bps",
            ):
                out.pop(key, None)
        if self.payback_mean_shrink_days <= 0.0:
            out.pop("payback_mean_shrink_days", None)
        if self.payback_xs_lookback_days <= 0:
            out.pop("payback_xs_lookback_days", None)
        if self.policy_micro_alpha_unproven_cap_weight is None:
            out.pop("policy_micro_alpha_unproven_cap_weight", None)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AutopilotConfig:
        """Inverse of :meth:`to_dict` after a JSON round trip (lists back to the tuples the fields hold).

        Unknown keys are ignored, so a snapshot written by an older build still loads.
        """

        def _tuples(value: Any) -> Any:
            return tuple(_tuples(v) for v in value) if isinstance(value, list) else value

        kinds = {f.name: str(f.type) for f in fields(cls)}
        return cls(**{k: _tuples(v) if kinds[k].startswith("tuple") else v for k, v in raw.items() if k in kinds})


# Derived from the strategy registry ``engine`` (pairs / event / xsec sleeves sit flat between trades).
_EVENT_ALPHA_SLEEVES: frozenset[str] = frozenset(event_alpha_sleeve_ids())


_XSEC_ALPHA_SLEEVES: frozenset[str] = frozenset(xsec_engine_ids())


PORTABLE_ALPHA_ELIGIBLE_SLEEVES: tuple[str, ...] = (
    "stat_arb_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xsec_alpha_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "promoted_alpha_pool_paper",
    "cex_dex_paper",
    "micro_alpha_paper",
    "options_vrp_paper",
    "hip3_equity_rv_paper",
    "hip3_tradfi_mm_paper",
    "cex_dex_basis_paper",
    "crowding_fade_paper",
    "hlp_flow_liq_paper",
)


_PORTABLE_ALPHA_VOL_FLOOR_PCT: dict[str, float] = {
    "stat_arb_paper": 8.5,
    "xs_funding_shock_paper": 12.0,
    "xs_session_vol_paper": 11.0,
    "xsec_alpha_paper": 12.5,
    "xs_clv_pressure_paper": 11.5,
    "xs_funding_vr_paper": 10.5,
    "promoted_alpha_pool_paper": 11.0,
    "micro_alpha_paper": 4.0,
    "crisis_cta": 12.0,
    "cex_dex_paper": 1.8,
    "options_vrp_paper": 5.5,
    "hip3_equity_rv_paper": 6.5,
    "hip3_tradfi_mm_paper": 5.5,
    "cex_dex_basis_paper": 3.5,
    "crowding_fade_paper": 7.5,
    "hlp_flow_liq_paper": 6.0,
    "hyperevm_yield_stack": 1.2,
    "hlp_savings_reserve": 2.5,
}
