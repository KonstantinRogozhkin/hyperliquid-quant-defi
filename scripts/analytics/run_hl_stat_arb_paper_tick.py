#!/usr/bin/env python3
"""Run one read-only HyperCore Stat-Arb Pairs Mean-Reversion paper tick."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_payback as pb  # noqa: E402
from hl_quant import hl_stat_arb_paper as sa  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _resolve_live_tier0_apr_pct(data_root: Path, fallback: float = 11.24) -> float:
    """Resolve live Tier-0 lending APR (%) via ``hl_payback.resolve_live_reserve_benchmark_apr``."""
    tier0_apr, _hlp_apr, _bench = pb.resolve_live_reserve_benchmark_apr(
        data_root,
        default_tier0_apr_pct=fallback,
    )
    return round(float(tier0_apr), 4)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_stat_arb_paper", help="Stat-Arb paper state directory"),
    entry_z: float = typer.Option(2.0, help="Minimum |z| entry threshold"),
    max_entry_z: float = typer.Option(2.75, help="Upper |z| entry cap (0 disables) to skip runaway trends near stop_z"),
    exit_z: float = typer.Option(0.10, help="Take-profit |z| threshold"),
    stop_z: float = typer.Option(3.1, envvar="HL_STAT_ARB_STOP_Z", help="Stop-loss |z| threshold (scheduler passes 4.0 + min_stop_z_distance=1.8)"),
    min_stop_z_distance: float = typer.Option(
        1.8,
        envvar="HL_STAT_ARB_MIN_STOP_Z_DISTANCE",
        help="Minimum |z| stop breathing room above |entry_z| before stop_z triggers",
    ),
    stop_cooldown_hours: float = typer.Option(48.0, help="Cooldown hours blocking same-pair re-entry after protective exits"),
    min_half_life_hours: float = typer.Option(3.5, help="Minimum OU AR(1) mean-reversion half-life (hours)"),
    max_half_life_hours: float = typer.Option(72.0, help="Maximum OU AR(1) mean-reversion half-life (hours)"),
    use_beta_neutral_sizing: bool = typer.Option(True, help="Use Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing"),
    enable_stationarity_filter: bool = typer.Option(
        True,
        help="Require simultaneous ADF <= max_adf_tstat and reversion_prob >= stationarity_min_reversion_prob (0.58) before entry",
    ),
    max_adf_tstat: float = typer.Option(-2.86, help="Max ADF t-statistic for stationary spread entry"),
    max_hurst: float = typer.Option(0.45, help="Max Hurst exponent for mean-reverting spread entry"),
    stationarity_min_reversion_prob: float = typer.Option(
        0.58,
        envvar="HL_STAT_ARB_STATIONARITY_MIN_REV_PROB",
        help="Minimum MeanReversionProbabilityModel score required by stationarity filter",
    ),
    max_funding_drag_share: float = typer.Option(0.25, help="Max fraction of expected convergence PnL eaten by negative funding"),
    max_adverse_funding_apr_pct: float = typer.Option(10.0, help="Max annualized net adverse funding drag (% APR)"),
    require_non_negative_funding: bool = typer.Option(
        False,
        "--require-non-negative-funding/--allow-negative-funding",
        help="Reject Stat-Arb entries with negative expected net perp funding APR",
    ),
    time_stop_half_life_mult: float = typer.Option(2.5, help="Exit if hours_held > mult * entry_half_life_hours"),
    enable_adaptive_hl_exit: bool = typer.Option(
        False,
        "--enable-adaptive-hl-exit/--no-enable-adaptive-hl-exit",
        help="Linearly relax exit_z toward adaptive_hl_max_exit_z once held past adaptive_hl_decay_start_mult * entry_hl",
    ),
    adaptive_hl_decay_start_mult: float = typer.Option(1.5, help="Entry half-life multiple where adaptive exit_z decay starts"),
    adaptive_hl_max_exit_z: float = typer.Option(0.40, help="Max relaxed exit_z under adaptive half-life exit"),
    one_way_cost_bps: float = typer.Option(1.5, help="One-way execution cost bps fallback (passive HyperCore ALO 1.5 bps)"),
    use_alo_maker: bool = typer.Option(True, help="Route Stat-Arb entry/exit legs through Post-Only ALO Maker quotes"),
    maker_fee_bps: float = typer.Option(1.5, help="HyperCore ALO maker fee bps"),
    enable_cointegration_break_exit: bool = typer.Option(True, help="Exit open pairs if stationarity breaks (ADF & Hurst break)"),
    enable_vol_jump_exit: bool = typer.Option(True, help="Exit open pairs on sharp rolling spread volatility jump"),
    vol_jump_exit_mult: float = typer.Option(2.5, help="Rolling spread-diff volatility jump multiplier triggering exit"),
    enable_vol_scaled_sizing: bool = typer.Option(True, help="Scale pair slot notional inversely by spread volatility"),
    target_spread_vol: float = typer.Option(0.015, help="Target spread log-ratio std for 1.0x slot sizing"),
    min_tp_cost_mult: float = typer.Option(2.0, help="Require gross edge/PnL > N x round-trip cost for entry & TP band exits"),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Tier-0 USDC lending sweep APR (%) on swept idle cash (None = resolve live from hl_hyperevm_defi/snapshot.json, fallback 11.24)"),
    treasury_margin_buffer_share: float = typer.Option(0.10, help="Max hot-cash margin buffer share retained when positions are open"),
    min_cash_buffer_share: float = typer.Option(0.10, help="Minimum free-cash buffer share retained when opening new Stat-Arb pairs"),
    max_slots: int = typer.Option(6, help="Maximum concurrent Stat-Arb pair slots"),
    per_leg_leverage: float = typer.Option(2.0, help="Per-leg margin leverage for Stat-Arb slots (default 2.0x; prod 3.0x)"),
    max_pairs_per_cluster: int = typer.Option(2, help="Maximum concurrent pairs per sector cluster (0 disables)"),
    max_pairs_per_coin: int = typer.Option(2, help="Maximum concurrent pairs sharing one underlying coin (0 disables)"),
    slot_equity_frac: float = typer.Option(0.12, help="Per-slot equity fraction (> 0 overrides fixed slot_notional_usd)"),
    blacklisted_pairs: str = typer.Option("HYPE/SOL,PENDLE/ENA", help="Comma-separated blacklisted pairs"),
    extra_pairs: str = typer.Option("", help="Comma-separated extra pairs (e.g. AVAX/NEAR,AAVE/CRV,LTC/BCH)"),
    max_loss_bps: float = typer.Option(150.0, envvar="HL_STAT_ARB_MAX_LOSS_BPS", help="Hard MAE stop-loss on open pair (bps of avg leg notional)"),
    max_loss_spread_vol_mult: float = typer.Option(0.0, envvar="HL_STAT_ARB_MAX_LOSS_VOL_MULT", help="Vol-adaptive hard stop multiplier on entry_spread_vol_bps (0 = fixed max_loss_bps)"),
    max_loss_vol_cap_bps: float = typer.Option(350.0, envvar="HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS", help="Upper safety cap (bps) for vol-adaptive stop-loss"),
    min_take_profit_roe_bps: float = typer.Option(18.0, help="Minimum ROE hurdle (bps) before mean_reverted exit / entry"),
    enable_vol_parity_sizing: bool = typer.Option(True, help="Normalize pair slot notional inversely to 14d realized spread vol across universe"),
    enable_breakout_divergence_filter: bool = typer.Option(True, help="Skip entries fading a violent directional leg breakout"),
    max_leg_breakout_z: float = typer.Option(2.3, help="Max adverse 6h leg breakout z-score (< stop_z) allowed at entry"),
    require_z_hook_confirmation: bool = typer.Option(
        True,
        "--require-z-hook-confirmation/--no-require-z-hook-confirmation",
        help="Require spread z-hook deceleration/reversal (|z_t| - |z_{t-1}| <= max_entry_z_accel, same sign) before opening",
    ),
    max_entry_z_accel: float = typer.Option(0.0, help="Max allowed |z_t| - |z_{t-1}| acceleration under z-hook confirmation (0.0 = strict hook)"),
    hook_confirmed_max_entry_z: float = typer.Option(3.25, help="Upper |z| entry cap when z-hook reversal is confirmed (scaled 0.65x above max_entry_z)"),
    partial_entry_on_unconfirmed_z_hook_fraction: float = typer.Option(
        0.40,
        help="Controlled partial probe size fraction (0 disables; e.g. 0.40) when |z| >= partial_entry_min_abs_z is blocked solely by z_hook_unconfirmed",
    ),
    partial_entry_min_abs_z: float = typer.Option(
        2.5,
        help="Minimum |z| required for partial probe entry when z-hook confirmation is unconfirmed",
    ),
    max_drift_divergence_ann_pct: float = typer.Option(35.0, help="Max annualized log-return drift divergence (%) between pair legs"),
    enable_vol_normalized_drift_filter: bool = typer.Option(
        False,
        "--enable-vol-normalized-drift-filter/--no-enable-vol-normalized-drift-filter",
        help="Use vol-normalized drift t-stat (|cum_diff| / (bar_sd * sqrt(T))) instead of flat annualized %",
    ),
    max_drift_divergence_z: float = typer.Option(1.5, help="Max vol-normalized drift t-stat when vol-normalized drift filter is enabled"),
    max_vol_scale: float | None = typer.Option(None, help="Upper vol-parity slot scale cap (None = 1.05 when vol-parity enabled else 1.0)"),
    mfe_partial_retrace_min_pnl_bps: float = typer.Option(25.0, help="Minimum net_pnl_bps required before z-retrace partial TP fires"),
    enable_mfe_partial_tp: bool = typer.Option(
        True,
        "--enable-mfe-partial-tp/--no-enable-mfe-partial-tp",
        help="Enable MFE partial take-profit + breakeven trailing stop (disabled in Stat-Arb v3 to avoid premature winner clipping)",
    ),
    mfe_trailing_stop_vol_mult: float = typer.Option(0.0, help="Dynamic post-partial-TP trailing stop width in multiples of 24h spread vol (0 = static breakeven)"),
    enable_hip3_growth_pairs: bool = typer.Option(False, "--enable-hip3-growth-pairs/--no-enable-hip3-growth-pairs", help="Include HIP-3 Growth Mode pairs (0.30 bps maker)"),
    use_v3_ultra_liq_universe: bool = typer.Option(
        False,
        "--use-v3-ultra-liq-universe/--no-use-v3-ultra-liq-universe",
        help="Use Wave-2 Stat-Arb V3 29-pair ultra-liquid sector universe instead of legacy DEFAULT_PAIRS",
    ),
    enable_reversion_prob_model: bool = typer.Option(
        False,
        "--enable-reversion-prob-model/--no-enable-reversion-prob-model",
        help="Enable pure-NumPy B2 MeanReversionProbabilityModel overlay trap filter + 0.65x-1.35x confidence sizer",
    ),
    pos_funding_apr_thresh: float = typer.Option(0.0, help="Positive net funding APR threshold (%) enabling asymmetric exit overshoot (15.0 in v3)"),
    pos_funding_exit_z: float = typer.Option(-0.15, help="Asymmetric exit_z when open pair earns >= pos_funding_apr_thresh"),
    min_pair_oi_usd: float = typer.Option(0.0, help="Live pre-trade minimum per-leg OI floor USD (3500000 in v3)"),
    max_pair_impact_spread_bps: float = typer.Option(0.0, help="Live pre-trade maximum per-leg impact spread bps (15.0 in v3)"),
    stationarity_lookback_bars: int = typer.Option(0, help="Hourly lookback window for ADF & Hurst stationarity tests (0 = lookback_bars; 168 = 7d in prod)"),
    enable_vol_adaptive_entry_z: bool = typer.Option(
        False,
        "--enable-vol-adaptive-entry-z/--no-enable-vol-adaptive-entry-z",
        help="Scale entry_z by sqrt(btc_vol_regime) clamped to [vol_adaptive_entry_z_min, vol_adaptive_entry_z_max]",
    ),
    vol_adaptive_entry_z_min: float = typer.Option(1.9, help="Lower clamp for vol-adaptive entry_z"),
    vol_adaptive_entry_z_max: float = typer.Option(2.5, help="Upper clamp for vol-adaptive entry_z"),
    target_risk_usd: float = typer.Option(0.0, help="Target 24h risk USD for vol-parity sizing (0 = legacy slot_equity_frac)"),
    max_single_pair_equity_share: float | None = typer.Option(
        None,
        help="Optional explicit per-leg equity share cap (None derives from max_pair_gross_equity_frac=0.25)",
    ),
    enable_realistic_alo_slippage: bool = typer.Option(
        False,
        "--enable-realistic-alo-slippage/--no-enable-realistic-alo-slippage",
        help="Enforce realistic 4.0 bps RT HL ALO floor (1.0 bps/leg/side; keeps 0.30 bps/leg/side for HIP-3 Growth) and L2 book slippage estimation",
    ),
    realistic_hl_min_alo_cost_bps: float = typer.Option(
        1.0,
        help="Minimum one-way ALO cost bps per leg for standard HL pairs when realistic ALO slippage is enabled",
    ),
    exit_only: bool = typer.Option(
        False,
        "--exit-only/--no-exit-only",
        help="Intrahour risk/TP monitor mode: run MTM + exits/partial-TP on open pairs only without opening new slots",
    ),
) -> None:
    bl_tuple = tuple(p.strip().upper() for p in blacklisted_pairs.split(",") if p.strip())
    ex_tuple = tuple(
        (parts[0].strip(), parts[1].strip())
        for p in extra_pairs.split(",")
        if "/" in p and len(parts := p.split("/", 1)) == 2 and parts[0].strip() and parts[1].strip()
    )
    eff_tier0_apr = (
        float(idle_cash_lending_apr_pct)
        if idle_cash_lending_apr_pct is not None
        else _resolve_live_tier0_apr_pct(state_dir.parent, fallback=11.24)
    )
    cfg = sa.StatArbPaperConfig(
        entry_z=entry_z,
        max_entry_z=max_entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        min_stop_z_distance=max(0.0, float(min_stop_z_distance)),
        stop_cooldown_hours=stop_cooldown_hours,
        min_half_life_hours=min_half_life_hours,
        max_half_life_hours=max_half_life_hours,
        use_beta_neutral_sizing=use_beta_neutral_sizing,
        enable_stationarity_filter=enable_stationarity_filter,
        max_adf_tstat=max_adf_tstat,
        max_hurst=max_hurst,
        stationarity_min_reversion_prob=stationarity_min_reversion_prob,
        max_funding_drag_share=max_funding_drag_share,
        max_adverse_funding_apr_pct=max_adverse_funding_apr_pct,
        require_non_negative_funding=require_non_negative_funding,
        time_stop_half_life_mult=time_stop_half_life_mult,
        enable_adaptive_hl_exit=enable_adaptive_hl_exit,
        adaptive_hl_decay_start_mult=adaptive_hl_decay_start_mult,
        adaptive_hl_max_exit_z=adaptive_hl_max_exit_z,
        one_way_cost_bps=one_way_cost_bps,
        use_alo_maker=use_alo_maker,
        maker_fee_bps=maker_fee_bps,
        enable_cointegration_break_exit=enable_cointegration_break_exit,
        enable_vol_jump_exit=enable_vol_jump_exit,
        vol_jump_exit_mult=vol_jump_exit_mult,
        enable_vol_scaled_sizing=enable_vol_scaled_sizing,
        target_spread_vol=target_spread_vol,
        max_vol_scale=float(max_vol_scale) if max_vol_scale is not None else (1.05 if enable_vol_parity_sizing else 1.0),
        enable_vol_parity_sizing=enable_vol_parity_sizing,
        enable_breakout_divergence_filter=enable_breakout_divergence_filter,
        max_leg_breakout_z=max_leg_breakout_z,
        require_z_hook_confirmation=require_z_hook_confirmation,
        max_entry_z_accel=max_entry_z_accel,
        hook_confirmed_max_entry_z=hook_confirmed_max_entry_z,
        partial_entry_on_unconfirmed_z_hook_fraction=max(0.0, min(0.90, float(partial_entry_on_unconfirmed_z_hook_fraction))),
        partial_entry_min_abs_z=max(0.5, float(partial_entry_min_abs_z)),
        min_tp_cost_mult=min_tp_cost_mult,
        idle_cash_lending_apr_pct=eff_tier0_apr,
        treasury_margin_buffer_share=treasury_margin_buffer_share,
        min_cash_buffer_share=max(0.0, float(min_cash_buffer_share)),
        max_slots=max_slots,
        per_leg_leverage=per_leg_leverage,
        max_pairs_per_cluster=max_pairs_per_cluster,
        max_pairs_per_coin=max_pairs_per_coin,
        slot_equity_frac=slot_equity_frac,
        blacklisted_pairs=bl_tuple,
        extra_pairs=ex_tuple,
        max_loss_bps=max_loss_bps,
        max_loss_spread_vol_mult=max_loss_spread_vol_mult,
        max_loss_vol_cap_bps=max_loss_vol_cap_bps,
        min_take_profit_roe_bps=min_take_profit_roe_bps,
        max_drift_divergence_ann_pct=max_drift_divergence_ann_pct,
        enable_vol_normalized_drift_filter=enable_vol_normalized_drift_filter,
        max_drift_divergence_z=max_drift_divergence_z,
        enable_mfe_partial_tp=enable_mfe_partial_tp,
        mfe_partial_retrace_min_pnl_bps=mfe_partial_retrace_min_pnl_bps,
        mfe_trailing_stop_vol_mult=mfe_trailing_stop_vol_mult,
        enable_hip3_growth_pairs=enable_hip3_growth_pairs,
        use_v3_ultra_liq_universe=use_v3_ultra_liq_universe,
        enable_reversion_prob_model=enable_reversion_prob_model,
        pos_funding_apr_thresh=pos_funding_apr_thresh,
        pos_funding_exit_z=pos_funding_exit_z,
        min_pair_oi_usd=min_pair_oi_usd,
        max_pair_impact_spread_bps=max_pair_impact_spread_bps,
        stationarity_lookback_bars=max(0, int(stationarity_lookback_bars)),
        enable_vol_adaptive_entry_z=bool(enable_vol_adaptive_entry_z),
        vol_adaptive_entry_z_min=max(0.5, float(vol_adaptive_entry_z_min)),
        vol_adaptive_entry_z_max=max(0.5, float(vol_adaptive_entry_z_max)),
        target_risk_usd=target_risk_usd,
        max_single_pair_equity_share=max_single_pair_equity_share,
        enable_realistic_alo_slippage=enable_realistic_alo_slippage,
        realistic_hl_min_alo_cost_bps=realistic_hl_min_alo_cost_bps,
    )
    with make_client(timeout=20.0, retries=2) as client:
        res = sa.run_stat_arb_paper_tick(
            client,
            state_dir=state_dir,
            data_root=state_dir.parent,
            cfg=cfg,
            exit_only=exit_only,
        )
    st = res.get("state") or {}
    typer.echo(
        json.dumps(
            {
                "status": res.get("status"),
                "equity_usd": st.get("equity_usd"),
                "open_pairs": len(st.get("positions") or {}),
                "trades_this_tick": len(res.get("trades_this_tick") or []),
            }
        )
    )


if __name__ == "__main__":
    app()
