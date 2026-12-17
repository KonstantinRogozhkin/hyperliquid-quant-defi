#!/usr/bin/env python3
"""Run one read-only Capital Autopilot Multi-Strategy Allocator + Crisis-CTA tick."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_autopilot as ap  # noqa: E402
from hl_quant import hl_payback as pb  # noqa: E402
from hl_quant import hl_portfolio_dashboard as dash  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402
from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks  # noqa: E402
from hl_quant.autopilot.portfolios.spec import primary_policy  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    state_dir: Path | None = typer.Option(None, help="Override autopilot output directory (defaults to <data_root>/hl_autopilot)"),
    rebalance_deadband_pct: float = typer.Option(10.0, help="Weight drift deadband (%) required before rebalancing"),
    rebalance_l1_deadband_pct: float = typer.Option(8.0, help="Total L1 weight drift deadband (%) across sleeves required before rebalancing"),
    min_rebalance_interval_hours: float = typer.Option(24.0, help="Minimum hours (24-48h) between non-breach deadband rebalances"),
    rebalance_cooldown_jitter_minutes: float = typer.Option(5.0, help="Cron-jitter tolerance (minutes) subtracted from min_rebalance_interval_hours"),
    zero_cost_rebalance_min_interval_hours: float = typer.Option(4.0, help="Minimum hours between zero-cost reserve/floor rebalances with positive carry uplift"),
    zero_cost_rebalance_deadband_pct: float = typer.Option(2.5, help="Weight drift deadband (%) for zero-cost reserve/floor rebalances"),
    max_rebalance_payback_days: float = typer.Option(2.8, help="Max days for expected carry uplift to recover fee-charging rebalance cost (7d / 2.5)"),
    min_rebalance_gain_to_cost_ratio: float = typer.Option(2.0, help="Require 7d expected carry gain > N * rebalance cost (paired with 2.8d payback = 2.5x)"),
    enable_uncertainty_adjusted_payback: bool = typer.Option(
        True,
        "--uncertainty-adjusted-payback/--no-uncertainty-adjusted-payback",
        help="Apply lower-confidence-bound APR discounting to young/noisy sleeves being increased in the rebalance payback gate",
    ),
    payback_uncertainty_z: float = typer.Option(1.0, help="Z-score multiplier on conservative APR standard error in uncertainty-adjusted payback"),
    payback_min_eff_days: float = typer.Option(14.0, help="Effective observation-days denominator for reliability shrinkage in uncertainty-adjusted payback"),
    rebalance_gain_horizon_days: float = typer.Option(7.0, help="Forward yield horizon (days) compared against N * rebalance cost"),
    reserve_to_alpha_gain_horizon_days: float = typer.Option(0.0, help="Wider payback horizon (days) for Tier-0 reserve -> alpha deployments only (0 = use rebalance_gain_horizon_days)"),
    target_weight_ewma_alpha: float = typer.Option(0.25, help="EWMA smoothing alpha for autopilot target weights (1.0 = no smoothing)"),
    enable_alpha_ewma_accelerator: bool = typer.Option(
        True,
        "--enable-alpha-ewma-accelerator/--no-alpha-ewma-accelerator",
        help="Apply 0.75 upward EWMA accelerator on alpha sleeves (disable in prod to suppress chasing churn)",
    ),
    enable_scoped_cap_remediation: bool = typer.Option(
        False,
        "--enable-scoped-cap-remediation/--no-scoped-cap-remediation",
        help="Scope non-emergency cta_cap/hlp_cap breaches strictly to breaching sleeve(s) without snapping unrelated sleeves",
    ),
    max_rebalance_step_weight: float = typer.Option(0.0, help="Max single-rebalance non-breach step per non-reserve sleeve (0.06 in prod; 0 = unlimited)"),
    min_rebalance_cost_deployed_frac: float = typer.Option(0.0, help="Minimum deployed_frac floor used in payback gate cost estimate (0.25 in prod; 0 = legacy)"),
    min_risk_parity_days: float = typer.Option(30.0, help="Minimum calendar days of sleeve history before switching from prior to risk-parity"),
    target_reserve_weight: float = typer.Option(0.19, help="Target total reserve weight (Tier-0 + HLP)"),
    target_hlp_reserve_weight: float = typer.Option(0.19, help="Target HLP reserve weight (within 4d lockup stress limits)"),
    max_hlp_reserve_weight: float = typer.Option(0.20, help="Max HLP reserve weight (auto-clamped to unhedged_hlp_reserve_cap if delta hedge snapshot missing or |net_delta_pct| > 5%)"),
    unhedged_hlp_reserve_cap: float = typer.Option(0.20, help="Unhedged HLP reserve cap when delta hedge snapshot is missing or |net_delta_pct| > 5%"),
    hlp_lockup_hours: float = typer.Option(96.0, help="HLP 4-day (96h) vault lockup blocking HLP weight reduction after deposits"),
    max_daily_hlp_inflow_weight: float = typer.Option(0.0, help="Max new HLP deposit weight in any 24h rolling window (0 = disabled)"),
    max_single_step_unwind_frac: float = typer.Option(1.0, help="Max single-step unwind fraction for large exits (<=5.5% zero-target dust always unwinds 100%)"),
    dust_unwind_full_threshold_weight: float = typer.Option(0.055, help="Zero-target sleeves at or below this NAV fraction bypass partial unwind caps and unwind 100%"),
    max_tier0_reserve_weight: float = typer.Option(0.60, help="Max Tier-0 lending reserve weight (allows holding Tier-0 when Yield Stack < Tier-0)"),
    max_yield_stack_weight: float = typer.Option(0.0, help="Max controlled HyperEVM Yield Stack weight from idle treasury cash"),
    max_single_protocol_yield_stack_weight: float = typer.Option(1.0, help="Max single-protocol HyperEVM Yield Stack cap (e.g. 0.15 for Liminal single-issuer cap)"),
    enable_yield_stack_priority_sweep: bool = typer.Option(
        False,
        "--enable-yield-stack-priority-sweep/--no-yield-stack-priority-sweep",
        help="Prioritize healthy HyperEVM Yield Stack over HLP in reserve & idle sweeps whenever ys_apr > hlp_apr",
    ),
    enable_policy_floor_fast_path: bool = typer.Option(
        False,
        "--enable-policy-floor-fast-path/--no-policy-floor-fast-path",
        help="Allow safe >=6h non-reversing high-payback fast-path for under-floor Crisis-CTA or newly activated sleeves",
    ),
    min_stat_arb_weight: float = typer.Option(0.18, help="Minimum allocation floor for healthy stat_arb_paper sleeve (scales 18-25%)"),
    min_micro_alpha_weight: float = typer.Option(0.04, help="Minimum allocation floor for healthy micro_alpha_paper sleeve (protects flat :40 UTC snapshots)"),
    min_healthy_cex_dex_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy cex_dex_paper sleeve (0 = disabled)"),
    min_healthy_cross_dex_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy cross_dex_paper sleeve (0 = disabled)"),
    min_xsec_alpha_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy xsec_alpha_paper sleeve (0 = disabled)"),
    min_xs_funding_shock_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy xs_funding_shock_paper sleeve (0 = disabled)"),
    min_xs_session_vol_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy xs_session_vol_paper sleeve (0 = disabled)"),
    min_xs_clv_pressure_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy xs_clv_pressure_paper sleeve (0 = disabled)"),
    min_xs_funding_vr_weight: float = typer.Option(0.0, help="Minimum allocation floor for healthy xs_funding_vr_paper sleeve (0 = disabled)"),
    max_xsec_alpha_weight: float = typer.Option(0.25, help="Hard allocation cap for xsec_alpha_paper sleeve"),
    max_xs_funding_shock_weight: float = typer.Option(0.25, help="Hard allocation cap for xs_funding_shock_paper sleeve"),
    max_xs_session_vol_weight: float = typer.Option(0.25, help="Hard allocation cap for xs_session_vol_paper sleeve"),
    max_xs_clv_pressure_weight: float = typer.Option(0.25, help="Hard allocation cap for xs_clv_pressure_paper sleeve"),
    max_xs_funding_vr_weight: float = typer.Option(0.25, help="Hard allocation cap for xs_funding_vr_paper sleeve"),
    max_xs_cluster_weight: float = typer.Option(0.0, help="Hard combined weight cap across all xs_momentum_cluster sleeves (e.g. 0.25; 0 = disabled)"),
    enable_robust_xs_expected_apr: bool = typer.Option(
        False,
        "--enable-robust-xs-expected-apr/--no-robust-xs-expected-apr",
        help="Outlier-robust xs sleeve expected APR (daily winsorized, best-day trimmed t-stat lower bound)",
    ),
    xs_expected_apr_z: float = typer.Option(1.0, help="Lower-bound z for robust xs sleeve expected APR"),
    xs_expected_apr_half_life_days: float = typer.Option(14.0, help="Shrinkage half-life (days, >= 14) for robust xs sleeve expected APR"),
    xs_young_sleeve_min_days: float = typer.Option(0.0, help="xs sleeves with fewer observed days are capped at --xs-young-sleeve-weight-cap (0 = disabled)"),
    xs_young_sleeve_weight_cap: float = typer.Option(0.10, help="Sandbox weight cap for young xs sleeves"),
    below_reserve_min_track_days: float = typer.Option(
        0.0,
        help="Carry sleeves whose compounded track over >= N days and forward estimate are both below Tier-0 are capped at --below-reserve-weight-cap (0 = disabled)",
    ),
    below_reserve_weight_cap: float = typer.Option(0.01, help="Incubation weight cap for carry sleeves earning below Tier-0"),
    derisk_below_reserve_donors: bool = typer.Option(
        False,
        "--derisk-below-reserve-donors/--no-derisk-below-reserve-donors",
        help="When a full rotation fails payback, also unwind over-target sleeves whose expected APR is below Tier-0 into the reserve",
    ),
    use_ledoit_wolf_shrinkage: bool = typer.Option(True, help="Apply Ledoit-Wolf shrinkage to short-sample sleeve covariance"),
    carry_tilt_strength: float = typer.Option(0.60, help="Carry-tilted MVO multiplier strength on excess APR over Tier-0 (0 = pure risk-parity)"),
    enable_idle_sleeve_hlp_sweep: bool = typer.Option(True, help="Sweep undeployed sleeve cash into HLP (up to 20% cap) + Tier-0 Lending"),
    enable_idle_sleeve_lending_sweep: bool = typer.Option(True, help="Sweep undeployed flat-sleeve cash into Tier-0 Lending (Morpho/Felix)"),
    idle_sleeve_sweep_fraction: float = typer.Option(0.95, help="Fraction of undeployed sleeve cash swept into reserves"),
    idle_sleeve_max_deployed_frac: float = typer.Option(1.0, help="Sweep undeployed cash from sleeves with deployed_frac < threshold"),
    sweep_all_idle_cash: bool = typer.Option(True, help="Sweep all undeployed (1 - deployed_frac) child-sleeve cash into instant reserves"),
    max_idle_reserve_weight: float = typer.Option(0.80, help="Max total reserve weight when sweeping idle sleeve cash"),
    enforce_readiness_caps: bool = typer.Option(True, help="Enforce 6-axis Readiness Score tier caps (Observation 0%, Sandbox 10%, Curated Core 35%)"),
    exclude_zero_payback_underwater_sleeves: bool = typer.Option(True, help="Exclude carry sleeves with >=5 closed deals, 0% payback, and equity < starting capital"),
    enable_go_live_gate_scaling: bool = typer.Option(True, help="Gate stat_arb_paper (18-25%) & micro_alpha_paper (4-5%) scaling on 14-day confirmed track"),
    go_live_gate_min_days: int = typer.Option(14, help="Minimum days tracked required by the 14-day Mainnet Go-Live Gate"),
    stat_arb_pre_gate_cap_weight: float = typer.Option(0.20, help="Pre-gate stat_arb_paper allocation cap for healthy production sleeve"),
    stat_arb_post_gate_target_weight: float = typer.Option(0.22, help="Target stat_arb_paper weight after 14-day Go-Live Gate confirmation"),
    stat_arb_post_gate_cap_weight: float = typer.Option(0.25, help="Max stat_arb_paper weight after 14-day Go-Live Gate confirmation"),
    micro_alpha_pre_gate_cap_weight: float = typer.Option(0.04, help="Pre-gate micro_alpha_paper allocation cap for healthy production sleeve"),
    micro_alpha_post_gate_target_weight: float = typer.Option(0.045, help="Target micro_alpha_paper weight after 14-day Go-Live Gate confirmation"),
    micro_alpha_post_gate_cap_weight: float = typer.Option(0.05, help="Max micro_alpha_paper weight after 14-day Go-Live Gate confirmation"),
    charge_mgmt_fee_on_passive_reserves: bool = typer.Option(False, help="Charge 1% mgmt fee on passive Tier-0/HLP reserves (False = active risk capital only)"),
    perf_fee_hurdle_tier0: bool = typer.Option(True, "--perf-fee-hurdle-tier0/--no-perf-fee-hurdle-tier0", help="Compound HWM hurdle at live Tier-0 lending APR so performance fee is charged only on excess alpha"),
    enable_cta_collateral_yield: bool = typer.Option(True, help="Credit Tier-0 lending yield on Crisis-CTA idle USDC collateral"),
    max_directional_weight: float = typer.Option(0.05, help="Hard directional allocation cap for Crisis-CTA sleeve (0.05 default; 0.10 in prod CTA v3)"),
    cta_universe: str = typer.Option(",".join(ap.CTA_UNIVERSE), help="Comma-separated HyperCore + HIP-3 perp universe for Crisis-CTA"),
    cta_tsmom_horizons: str = typer.Option("10,20,40", help="Comma-separated TSMOM lookback days for Crypto CTA legs"),
    cta_hip3_tsmom_horizons: str = typer.Option("10,20,40,60", help="Comma-separated TSMOM lookback days for HIP-3 Macro CTA legs"),
    cta_hip3_macro_bucket_share: float = typer.Option(0.0, help="Target risk-budget share for HIP-3 Macro bucket when both Crypto & HIP-3 CTA legs are active (0.30 in CTA v3)"),
    cta_bucket_split_mode: str = typer.Option("notional", help="Crypto/HIP-3 bucket split mode: notional (legacy) or risk_budget (vol-weighted 70/30)"),
    enable_cta_funding_carry_tilt: bool = typer.Option(False, "--enable-cta-funding-carry-tilt/--no-cta-funding-carry-tilt", help="Apply causal funding carry tilt to Crisis-CTA (short *1.25 when funding>15%, long *0.50 when funding>40%)"),
    cta_carry_tilt_mode: str = typer.Option("asymmetric", help="CTA carry tilt mode: asymmetric (legacy) or symmetric (+long boost f<-15%, short trim f<-30%)"),
    enable_cta_squeeze_guard: bool = typer.Option(True, "--enable-cta-squeeze-guard/--no-cta-squeeze-guard", help="Apply crowded-short -3.0 sigma / <= -25% funding squeeze haircut on CTA shorts"),
    cta_min_open_weight: float = typer.Option(0.02, help="Minimum vol-scaled target weight to open a flat CTA coin (0.004 in 22-coin CTA v4)"),
    cta_weight_deadband: float = typer.Option(0.04, help="Per-coin CTA weight deadband suppressing micro-churn (0.015 in 22-coin CTA v4)"),
    min_lookthrough_tier0_weight: float = typer.Option(0.0, help="Look-through Tier-0 reserve floor crediting child-swept Tier-0 cash (0.25 in Wave-4; 0 = legacy)"),
    min_tier0_lockup_floor_weight: float = typer.Option(0.0, help="Minimum liquid Tier-0 floor preserved during HLP 96h lockup (0.05 in Wave-4; 0 = legacy)"),
    enable_cta_hip3_equities: bool = typer.Option(True, "--enable-cta-hip3-equities/--no-cta-hip3-equities", help="Auto-append single-name HIP-3 equity tickers (NVDA/MU) into CTA universe"),
    cta_turnover_cost_bps: float = typer.Option(5.0, help="One-way CTA turnover cost bps for HyperCore legs (1.5 bps ALO maker in prod)"),
    enable_cta_cov_vol_target: bool = typer.Option(False, "--enable-cta-cov-vol-target/--no-cta-cov-vol-target", help="Use shrinkage covariance-adjusted portfolio volatility targeting for Crisis-CTA"),
    enable_cta_donchian_blend: bool = typer.Option(False, "--enable-cta-donchian-blend/--no-cta-donchian-blend", help="Blend 50/50 causal Donchian(7d,3d) breakout overlay into Crisis-CTA TSMOM"),
    cta_chandelier_atr_mult: float = typer.Option(0.0, help="Symmetric N*ATR Chandelier stop multiplier for Crisis-CTA longs & shorts (0 = disabled)"),
    scale_bootstrap_by_deployed_frac: bool = typer.Option(False, "--scale-bootstrap-by-deployed-frac/--no-scale-bootstrap-by-deployed-frac", help="Scale initial bootstrap rebalance cost by sleeve deployed_frac"),
    use_sleeve_maker_rebalance_costs: bool = typer.Option(False, "--use-sleeve-maker-rebalance-costs/--no-use-sleeve-maker-rebalance-costs", help="Use per-sleeve ALO maker / HIP-3 Growth rebalance costs instead of flat taker bps"),
    cta_target_ann_vol: float = typer.Option(0.25, help="Target annualized vol for Crisis-CTA sleeve"),
    cta_oversold_30d_ret_threshold: float = typer.Option(-0.30, help="30d return threshold triggering mild oversold short haircut in Crisis-CTA"),
    cta_oversold_short_scale: float = typer.Option(0.70, help="Short size multiplier when 30d return breaches oversold threshold"),
    cta_short_min_ann_vol: float = typer.Option(0.35, help="Minimum annualized vol required to confirm Crisis-CTA short entries"),
    cta_short_confirm_z: float = typer.Option(-0.5, help="Max TSMOM z-score required to confirm Crisis-CTA short entries"),
    cta_short_trailing_stop_pct: float = typer.Option(4.0, help="Per-leg trailing stop (%) from trough to exit Crisis-CTA shorts"),
    reserve_to_alpha_deadband_pct: float = typer.Option(0.0, help="Responsive deadband (%) for passive Tier-0 reserve -> alpha transfers"),
    reserve_to_alpha_cooldown_hours: float = typer.Option(0.0, help="Short asymmetric cooldown (h) for Tier-0 reserve -> alpha"),
    min_crisis_cta_floor_weight: float = typer.Option(0.0, help="Minimum Crisis-CTA floor weight when TSMOM convexity is active"),
    micro_alpha_unproven_cap_weight: float = typer.Option(1.0, help="Cap for micro_alpha_paper while closed_trades < 100 or ex-outlier Sharpe < 0.5"),
    boros_min_closed_trades: int = typer.Option(0, help="Minimum closed trades (with equity > starting capital) required before Autopilot allocates to boros_paper (0 = disabled)"),
    hip3_min_closed_trades: int = typer.Option(0, help="Minimum closed trades (with equity > starting capital) required before Autopilot allocates to hip3_paper (0 = disabled)"),
    max_hip3_weight: float = typer.Option(1.0, help="Hard weight cap for hip3_paper cross-builder carry sleeve (e.g. 0.02 = $5k cap on $250k NAV)"),
    enable_yield_bearing_margin_collateral: bool = typer.Option(
        False,
        "--enable-yield-bearing-margin-collateral/--no-yield-bearing-margin-collateral",
        help="Accrue haircutted yield-bearing margin collateral (USDH/USTB, capped sUSDe<=15%, CEX BFUSD/USDe) on actively locked perp margin",
    ),
    yield_collateral_usdh_apr_pct: float = typer.Option(2.55, help="Live HyperCore native USDC earn / T-Bill collateral APR (%)"),
    yield_collateral_susde_apr_pct: float = typer.Option(5.14, help="Live sUSDe yield-bearing collateral APR (%)"),
    yield_collateral_max_susde_nav_share: float = typer.Option(0.15, help="Hard portfolio NAV cap for sUSDe yield-bearing margin collateral (<=0.15)"),
    enable_standing_margin_netting_recycle: bool = typer.Option(
        False,
        "--enable-standing-margin-netting-recycle/--no-standing-margin-netting-recycle",
        help="Recycle HyperCore standing cross-sleeve netted margin into Tier-0 reserve yield",
    ),
    enable_portable_alpha_overlay: bool = typer.Option(
        False,
        "--enable-portable-alpha-overlay/--no-portable-alpha-overlay",
        help="Enable gated vol-targeted Portable Alpha Overlay on unified HyperCore cross-margin sleeves",
    ),
    max_portable_alpha_overlay_weight: float = typer.Option(0.22, help="Maximum total Portable Alpha Overlay weight fraction of NAV (<=0.35)"),
    portable_alpha_target_port_vol_pct: float = typer.Option(4.5, help="Ex-ante / realized annualized portfolio volatility cap (%) governing Portable Alpha Overlay"),
    portable_alpha_dd_brake_start_pct: float = typer.Option(1.5, help="Trailing portfolio DD (%) where Portable Alpha Overlay starts ramping down"),
    portable_alpha_dd_brake_zero_pct: float = typer.Option(2.5, help="Trailing portfolio DD (%) where Portable Alpha Overlay hits 0.0"),
    portable_alpha_min_stressed_mmr_x: float = typer.Option(8.0, help="Minimum stressed MMR coverage (x) at 0% netting required for Portable Alpha Overlay"),
    portable_alpha_zero_netting_margin_cap: float = typer.Option(0.45, help="Hard margin utilization ceiling at 0% cross-sleeve netting for Portable Alpha Overlay"),
    portable_alpha_rebal_deadband_pct: float = typer.Option(0.0, help="L1 NAV drift deadband (%) before resizing Portable Alpha Overlay (1.5 in prod; 0 = disabled)"),
    portable_alpha_max_single_sleeve_weight: float = typer.Option(0.06, help="Maximum Portable Alpha Overlay weight fraction of NAV for any single sleeve (<=0.20)"),
    portable_alpha_max_phys_ratio: float = typer.Option(0.50, help="Maximum ratio of Portable Alpha Overlay to physical weight for any single sleeve (<=1.0)"),
    enable_cta_regime_gate: bool = typer.Option(
        False,
        "--enable-cta-regime-gate/--no-cta-regime-gate",
        help="Gate Crisis-CTA activation to BTC DVOL > threshold OR BTC close < 20d EMA",
    ),
    cta_regime_min_btc_dvol: float = typer.Option(75.0, help="Minimum BTC DVOL required by Crisis-CTA regime gate"),
    cta_regime_ema_days: int = typer.Option(20, help="BTC EMA lookback days for Crisis-CTA regime gate"),
    cta_disable_alt_longs: bool = typer.Option(
        False,
        "--cta-disable-alt-longs/--no-cta-disable-alt-longs",
        help="Clamp Crisis-CTA long weights on non-major alts (DOGE,LINK,AAVE,SUI,AVAX,TAO,BNB,XRP) to <= 0.0",
    ),
    exclude_negative_active_alpha_spot_perp: bool = typer.Option(
        False,
        "--exclude-negative-active-alpha-spot-perp/--no-exclude-negative-active-alpha-spot-perp",
        help="Gate spot_perp_paper to 0% when >=5 closed pairs and active net PnL (funding + basis - fees) < 0",
    ),
    enable_dynamic_idle_floor_release: bool = typer.Option(
        False,
        "--enable-dynamic-idle-floor-release/--no-dynamic-idle-floor-release",
        help="Smoothly release unused floor weight from empty/under-deployed sleeves into active carry and reserves",
    ),
    enable_cusum_alpha_brake: bool = typer.Option(
        False,
        "--enable-cusum-alpha-brake/--no-cusum-alpha-brake",
        help="Enable one-sided Page CUSUM alpha-decay brake scaling down/quarantining bleeding sleeves",
    ),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
    dump_config_json: Path | None = typer.Option(
        None,
        help="Write the resolved AutopilotConfig as JSON and exit without running a tick (scenario research)",
    ),
) -> None:
    parsed_cta_universe = tuple(
        c.strip() for c in str(cta_universe or "").split(",") if c.strip()
    ) or ap.CTA_UNIVERSE
    parsed_cta_horizons = tuple(
        int(x.strip()) for x in str(cta_tsmom_horizons or "").split(",") if x.strip().isdigit() and int(x.strip()) >= 2
    ) or (10, 20, 40)
    parsed_hip3_horizons = tuple(
        int(x.strip()) for x in str(cta_hip3_tsmom_horizons or "").split(",") if x.strip().isdigit() and int(x.strip()) >= 2
    ) or (10, 20, 40, 60)
    cfg = ap.AutopilotConfig(
        max_directional_weight=max_directional_weight,
        cta_universe=parsed_cta_universe,
        cta_tsmom_horizons=parsed_cta_horizons,
        cta_hip3_tsmom_horizons=parsed_hip3_horizons,
        cta_hip3_macro_bucket_share=max(0.0, min(0.80, float(cta_hip3_macro_bucket_share))),
        cta_bucket_split_mode=str(cta_bucket_split_mode or "notional").strip().lower(),
        enable_cta_funding_carry_tilt=enable_cta_funding_carry_tilt,
        cta_carry_tilt_mode=str(cta_carry_tilt_mode or "asymmetric").strip().lower(),
        enable_cta_squeeze_guard=enable_cta_squeeze_guard,
        cta_min_open_weight=max(0.0, float(cta_min_open_weight)),
        cta_weight_deadband=max(0.0, float(cta_weight_deadband)),
        min_lookthrough_tier0_weight=max(0.0, min(1.0, float(min_lookthrough_tier0_weight))),
        min_tier0_lockup_floor_weight=max(0.0, min(1.0, float(min_tier0_lockup_floor_weight))),
        enable_cta_hip3_equities=enable_cta_hip3_equities,
        cta_turnover_cost_bps=max(0.0, float(cta_turnover_cost_bps)),
        enable_cta_cov_vol_target=enable_cta_cov_vol_target,
        enable_cta_donchian_blend=enable_cta_donchian_blend,
        cta_chandelier_atr_mult=cta_chandelier_atr_mult,
        scale_bootstrap_by_deployed_frac=scale_bootstrap_by_deployed_frac,
        use_sleeve_maker_rebalance_costs=use_sleeve_maker_rebalance_costs,
        rebalance_deadband_pct=rebalance_deadband_pct,
        rebalance_l1_deadband_pct=rebalance_l1_deadband_pct,
        min_rebalance_interval_hours=min_rebalance_interval_hours,
        rebalance_cooldown_jitter_minutes=rebalance_cooldown_jitter_minutes,
        zero_cost_rebalance_min_interval_hours=zero_cost_rebalance_min_interval_hours,
        zero_cost_rebalance_deadband_pct=zero_cost_rebalance_deadband_pct,
        max_rebalance_payback_days=max_rebalance_payback_days,
        min_rebalance_gain_to_cost_ratio=min_rebalance_gain_to_cost_ratio,
        enable_uncertainty_adjusted_payback=enable_uncertainty_adjusted_payback,
        payback_uncertainty_z=max(0.0, float(payback_uncertainty_z)),
        payback_min_eff_days=max(1.0, float(payback_min_eff_days)),
        rebalance_gain_horizon_days=rebalance_gain_horizon_days,
        reserve_to_alpha_gain_horizon_days=reserve_to_alpha_gain_horizon_days,
        target_weight_ewma_alpha=target_weight_ewma_alpha,
        enable_alpha_ewma_accelerator=enable_alpha_ewma_accelerator,
        enable_scoped_cap_remediation=enable_scoped_cap_remediation,
        max_rebalance_step_weight=max(0.0, min(1.0, float(max_rebalance_step_weight))),
        min_rebalance_cost_deployed_frac=max(0.0, min(1.0, float(min_rebalance_cost_deployed_frac))),
        min_risk_parity_days=min_risk_parity_days,
        target_reserve_weight=target_reserve_weight,
        target_hlp_reserve_weight=target_hlp_reserve_weight,
        max_hlp_reserve_weight=max_hlp_reserve_weight,
        unhedged_hlp_reserve_cap=unhedged_hlp_reserve_cap,
        hlp_lockup_hours=hlp_lockup_hours,
        max_daily_hlp_inflow_weight=max(0.0, min(1.0, float(max_daily_hlp_inflow_weight))),
        max_single_step_unwind_frac=max_single_step_unwind_frac,
        dust_unwind_full_threshold_weight=dust_unwind_full_threshold_weight,
        max_tier0_reserve_weight=max_tier0_reserve_weight,
        max_yield_stack_weight=max_yield_stack_weight,
        max_single_protocol_yield_stack_weight=max(0.0, min(1.0, float(max_single_protocol_yield_stack_weight))),
        enable_yield_stack_priority_sweep=enable_yield_stack_priority_sweep,
        enable_policy_floor_fast_path=enable_policy_floor_fast_path,
        min_stat_arb_weight=min_stat_arb_weight,
        min_micro_alpha_weight=min_micro_alpha_weight,
        min_healthy_cex_dex_weight=min_healthy_cex_dex_weight,
        min_healthy_cross_dex_weight=max(0.0, min(1.0, float(min_healthy_cross_dex_weight))),
        min_xsec_alpha_weight=max(0.0, min(1.0, float(min_xsec_alpha_weight))),
        min_xs_funding_shock_weight=max(0.0, min(1.0, float(min_xs_funding_shock_weight))),
        min_xs_session_vol_weight=max(0.0, min(1.0, float(min_xs_session_vol_weight))),
        min_xs_clv_pressure_weight=max(0.0, min(1.0, float(min_xs_clv_pressure_weight))),
        min_xs_funding_vr_weight=max(0.0, min(1.0, float(min_xs_funding_vr_weight))),
        max_xsec_alpha_weight=max(0.0, min(1.0, float(max_xsec_alpha_weight))),
        max_xs_funding_shock_weight=max(0.0, min(1.0, float(max_xs_funding_shock_weight))),
        max_xs_session_vol_weight=max(0.0, min(1.0, float(max_xs_session_vol_weight))),
        max_xs_clv_pressure_weight=max(0.0, min(1.0, float(max_xs_clv_pressure_weight))),
        max_xs_funding_vr_weight=max(0.0, min(1.0, float(max_xs_funding_vr_weight))),
        max_xs_cluster_weight=max(0.0, min(1.0, float(max_xs_cluster_weight))),
        enable_robust_xs_expected_apr=enable_robust_xs_expected_apr,
        xs_expected_apr_z=max(0.0, min(5.0, float(xs_expected_apr_z))),
        xs_expected_apr_half_life_days=max(14.0, float(xs_expected_apr_half_life_days)),
        xs_young_sleeve_min_days=max(0.0, float(xs_young_sleeve_min_days)),
        xs_young_sleeve_weight_cap=max(0.0, min(1.0, float(xs_young_sleeve_weight_cap))),
        below_reserve_min_track_days=max(0.0, float(below_reserve_min_track_days)),
        below_reserve_weight_cap=max(0.0, min(1.0, float(below_reserve_weight_cap))),
        derisk_below_reserve_donors=derisk_below_reserve_donors,
        use_ledoit_wolf_shrinkage=use_ledoit_wolf_shrinkage,
        carry_tilt_strength=carry_tilt_strength,
        enable_idle_sleeve_hlp_sweep=enable_idle_sleeve_hlp_sweep,
        enable_idle_sleeve_lending_sweep=enable_idle_sleeve_lending_sweep,
        idle_sleeve_sweep_fraction=idle_sleeve_sweep_fraction,
        idle_sleeve_max_deployed_frac=idle_sleeve_max_deployed_frac,
        sweep_all_idle_cash=sweep_all_idle_cash,
        max_idle_reserve_weight=max_idle_reserve_weight,
        enforce_readiness_caps=enforce_readiness_caps,
        exclude_zero_payback_underwater_sleeves=exclude_zero_payback_underwater_sleeves,
        enable_go_live_gate_scaling=enable_go_live_gate_scaling,
        go_live_gate_min_days=go_live_gate_min_days,
        stat_arb_pre_gate_cap_weight=stat_arb_pre_gate_cap_weight,
        stat_arb_post_gate_target_weight=stat_arb_post_gate_target_weight,
        stat_arb_post_gate_cap_weight=stat_arb_post_gate_cap_weight,
        micro_alpha_pre_gate_cap_weight=micro_alpha_pre_gate_cap_weight,
        micro_alpha_post_gate_target_weight=micro_alpha_post_gate_target_weight,
        micro_alpha_post_gate_cap_weight=micro_alpha_post_gate_cap_weight,
        charge_mgmt_fee_on_passive_reserves=charge_mgmt_fee_on_passive_reserves,
        perf_fee_hurdle_tier0=perf_fee_hurdle_tier0,
        enable_cta_collateral_yield=enable_cta_collateral_yield,
        cta_target_ann_vol=cta_target_ann_vol,
        cta_oversold_30d_ret_threshold=cta_oversold_30d_ret_threshold,
        cta_oversold_short_scale=cta_oversold_short_scale,
        cta_short_min_ann_vol=cta_short_min_ann_vol,
        cta_short_confirm_z=cta_short_confirm_z,
        cta_short_trailing_stop_pct=cta_short_trailing_stop_pct,
        reserve_to_alpha_deadband_pct=reserve_to_alpha_deadband_pct,
        reserve_to_alpha_cooldown_hours=reserve_to_alpha_cooldown_hours,
        min_crisis_cta_floor_weight=min_crisis_cta_floor_weight,
        micro_alpha_unproven_cap_weight=micro_alpha_unproven_cap_weight,
        boros_min_closed_trades=boros_min_closed_trades,
        hip3_min_closed_trades=max(0, int(hip3_min_closed_trades)),
        max_hip3_weight=min(1.0, max(0.0, float(max_hip3_weight))),
        enable_yield_bearing_margin_collateral=enable_yield_bearing_margin_collateral,
        yield_collateral_usdh_apr_pct=max(0.0, float(yield_collateral_usdh_apr_pct)),
        yield_collateral_susde_apr_pct=max(0.0, float(yield_collateral_susde_apr_pct)),
        yield_collateral_max_susde_nav_share=min(0.15, max(0.0, float(yield_collateral_max_susde_nav_share))),
        enable_standing_margin_netting_recycle=enable_standing_margin_netting_recycle,
        enable_portable_alpha_overlay=enable_portable_alpha_overlay,
        max_portable_alpha_overlay_weight=max(0.0, min(0.35, float(max_portable_alpha_overlay_weight))),
        portable_alpha_target_port_vol_pct=max(0.5, float(portable_alpha_target_port_vol_pct)),
        portable_alpha_dd_brake_start_pct=max(0.0, float(portable_alpha_dd_brake_start_pct)),
        portable_alpha_dd_brake_zero_pct=max(0.1, float(portable_alpha_dd_brake_zero_pct)),
        portable_alpha_min_stressed_mmr_x=max(4.0, float(portable_alpha_min_stressed_mmr_x)),
        portable_alpha_zero_netting_margin_cap=max(0.05, min(0.65, float(portable_alpha_zero_netting_margin_cap))),
        portable_alpha_rebal_deadband_pct=max(0.0, float(portable_alpha_rebal_deadband_pct)),
        portable_alpha_max_single_sleeve_weight=max(0.01, min(0.20, float(portable_alpha_max_single_sleeve_weight))),
        portable_alpha_max_phys_ratio=max(0.10, min(1.0, float(portable_alpha_max_phys_ratio))),
        enable_cta_regime_gate=enable_cta_regime_gate,
        cta_regime_min_btc_dvol=max(0.0, float(cta_regime_min_btc_dvol)),
        cta_regime_ema_days=max(2, int(cta_regime_ema_days)),
        cta_disable_alt_longs=cta_disable_alt_longs,
        exclude_negative_active_alpha_spot_perp=exclude_negative_active_alpha_spot_perp,
        enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
        enable_cusum_alpha_brake=enable_cusum_alpha_brake,
    )
    if dump_config_json is not None:
        dump_config_json.write_text(json.dumps(cfg.to_dict(), sort_keys=True), encoding="utf-8")
        return
    out_dir = state_dir or (data_root / "hl_autopilot")
    # The live fund's allocator and limits: config/portfolios/autopilot.yaml, held to the safety ceilings
    # in code; the same file the minute risk watch reads. An invalid file stops the tick here, before
    # anything is read or written.
    policy = primary_policy()
    market = {}
    with httpx.Client(timeout=25.0) as client:
        res = ap.run_autopilot_tick(
            client, data_root=data_root, state_dir=out_dir, cfg=cfg, risk_policy=policy, market_snapshot=market,
        )
    if market and not res["state"].get("nav_guard_pending_ms"):
        try:
            ap.record_trial(data_root, out_dir, cfg, market, res["state"]["last_tick_ms"])
        except Exception as exc:
            # A failed research run cannot invalidate a committed fund tick.
            typer.echo(f"forward_trial_failed ({type(exc).__name__})", err=True)
    if market and state_dir is None:
        # The fund's other portfolios (config/portfolios) tick on the same market snapshot, after the fund.
        try:
            specs = load_portfolio_specs(ROOT / "config")
            run_portfolio_ticks(data_root, cfg, market, specs, now_ms=res["state"]["last_tick_ms"])
        except Exception as exc:
            # A failed research portfolio cannot invalidate a committed fund tick.
            typer.echo(f"portfolio_ticks_failed ({type(exc).__name__})", err=True)
    if res.get("status") == "duplicate_tick_skipped":
        # A retry / manual re-run inside the spacing window: nothing new to report or alert.
        typer.echo(json.dumps({"status": "duplicate_tick_skipped", "last_tick_ms": res["state"].get("last_tick_ms")}))
        return

    md = ap.format_autopilot_markdown(res)
    tmp_md = out_dir / "report.tmp.md"
    tmp_md.write_text(md, encoding="utf-8")
    tmp_md.replace(out_dir / "report.md")

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = ap.format_autopilot_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
                # Send once-per-UTC-day morning Capital & Payback digest (>= 08:00 UTC)
                now_utc = datetime.now(tz=timezone.utc)
                today_key = now_utc.strftime("%Y-%m-%d")
                digest_marker = out_dir / "last_payback_digest.json"
                last_sent = ""
                if digest_marker.is_file():
                    try:
                        last_sent = str((json.loads(digest_marker.read_text(encoding="utf-8")) or {}).get("date") or "")
                    except Exception:
                        last_sent = ""
                if now_utc.hour >= 8 and last_sent != today_key:
                    ov = dash.collect_dashboard_payload(data_root)
                    pb_payload = pb.build_payback_payload(data_root, overview=ov, now_utc=now_utc)
                    digest_html = pb.format_payback_telegram_digest(pb_payload, overview=ov)
                    pt.send_telegram_rich_message(digest_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                    digest_marker.write_text(json.dumps({"date": today_key}), encoding="utf-8")
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
