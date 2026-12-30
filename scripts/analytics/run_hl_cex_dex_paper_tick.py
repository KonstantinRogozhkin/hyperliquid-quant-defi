#!/usr/bin/env python3
"""Run one read-only CEX x DEX Multi-Venue Paper tick (Hyperliquid x OKX/Bybit/Binance)."""

from __future__ import annotations

from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_cex_dex_paper as cdp  # noqa: E402
from hl_quant.autopilot.reserve_yield import resolve_live_reserve_benchmark_apr  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_cex_dex_paper", help="CEXxDEX paper ledger directory"),
    max_slots: int = typer.Option(12, help="Max concurrent CEXxDEX pairs"),
    slot_notional_usd: float = typer.Option(12_000.0, help="Notional per leg USD"),
    per_leg_leverage: float = typer.Option(3.0, help="Conservative per-leg leverage for ROE & margin accounting"),
    max_single_cex_venue_share: float = typer.Option(0.25, help="Max equity share on a single CEX venue"),
    entry_apr_pct: float = typer.Option(22.0, help="Minimum persistent CEXxDEX spread APR (%)"),
    exit_apr_pct: float = typer.Option(-12.0, help="Exit pair when live directional APR drops below this (%)"),
    hard_flip_apr_pct: float = typer.Option(-25.0, help="Moderate negative funding flip threshold (%)"),
    emergency_flip_apr_pct: float = typer.Option(-50.0, help="Immediate 1-tick emergency negative funding flip (%)"),
    hard_flip_confirm_ticks: int = typer.Option(3, help="Spaced ticks required for moderate negative funding exit"),
    ewma_exit_apr_pct: float = typer.Option(-3.0, help="EWMA(24h) sustained inversion exit threshold (%)"),
    exit_ewma_half_life_hours: float = typer.Option(24.0, help="EWMA half-life (hours) for exit hysteresis"),
    exit_review_window_hours: float = typer.Option(24.0, help="Forward holding-loss horizon (hours) vs exit cost"),
    exit_cost_bleed_ratio: float = typer.Option(1.0, help="Minimum holding-loss / exit-cost ratio before soft/hysteresis exit"),
    min_half_life_to_breakeven_ratio: float = typer.Option(2.5, help="Minimum Expected_Half_Life / Breakeven_Hours ratio on entry"),
    exit_confirm_ticks: int = typer.Option(3, help="Consecutive low-APR ticks required before soft exit"),
    min_negative_exit_ticks: int = typer.Option(3, help="Consecutive negative-APR ticks required before exit"),
    min_hold_hours_before_soft_exit: float = typer.Option(24.0, help="Minimum hours held before soft carry-decay exit"),
    max_payback_hours: float | None = typer.Option(36.0, help="Max round-trip fee payback horizon (hours); half-life/BE ratio still caps fresh spreads"),
    max_adverse_exec_basis_bps: float = typer.Option(-80.0, help="Hard safety floor for adverse executable entry basis (bps)"),
    payback_bleed_exit_cost_ratio: float = typer.Option(1.0, help="Min 8h funding bleed vs exit cost before pre-payback exit"),
    enable_two_tier_exit_hysteresis: bool = typer.Option(True, help="Suppress single-tick near-zero/mild negative funding exits"),
    enable_positive_basis_fast_track: bool = typer.Option(True, help="Bypass ewma_gate when favorable basis >= +8 bps & OI >= $5M"),
    require_7d_hl_funding_stability: bool = typer.Option(True, help="Require trailing 7d same-sign HL funding stability"),
    use_hl_maker_fee: bool = typer.Option(True, "--use-hl-maker-fee/--no-use-hl-maker-fee", help="Price HL leg at passive ALO 1.5 bps + CEX taker hedge"),
    use_maker_fees: bool = typer.Option(True, "--use-maker-fees/--no-use-maker-fees", help="Price both HL and CEX legs at passive ALO maker fees"),
    use_passive_alo: bool = typer.Option(True, "--use-passive-alo/--no-use-passive-alo", help="Route entry and normal exit via Post-Only Maker (ALO)"),
    maker_subslot_lvr_bps: float = typer.Option(0.5, help="Sub-second adverse selection / LVR drag (bps) on passive maker leg"),
    cex_maker_fee_bps: float = typer.Option(2.0, help="Base-tier maker fee (bps) of Binance/Bybit/OKX/Gate/Bitget; other venues use their own tariff"),
    rebalance_drag_bps: float = typer.Option(0.0, help="Rebalance drag (bps) on post-only ALO pair"),
    child_clip_usd: float = typer.Option(1_750.0, help="Child ALO slice size (USD) for L2 slippage evaluation"),
    min_adaptive_clip_usd: float = typer.Option(1_500.0, help="Minimum adaptive child clip size (USD)"),
    ewma_entry_gate_ratio: float = typer.Option(0.78, help="Allow persistent EWMA >= ratio * entry_apr_pct during ramp"),
    require_ewma_6h_spot_ratio: float = typer.Option(0.0, "--require-ewma-6h-spot-ratio", help="Opt-in (>0, e.g. 0.70): block raw 1h spikes when ewma < ratio * spot_apr"),
    enable_maker_first_legging: bool = typer.Option(
        False,
        "--enable-maker-first-legging/--no-enable-maker-first-legging",
        help="Post passive Maker ALO first leg on HL + immediate CEX market hedge (False uses dual post-only ALO ~8.9 bps RT at base-tier fees)",
    ),
    min_roe_excess_over_reserve_apr_pct: float = typer.Option(4.0, help="Required Net ROE excess (%) over max(Tier-0, HLP)"),
    enforce_cex_settlement_clock: bool = typer.Option(True, help="Prefer opens <= 4.0h before 8h CEX settlement and defer soft exits <= 1.5h before"),
    min_other_oi_usd: float = typer.Option(2_000_000.0, help="Minimum OI floor on CEX leg (USD)"),
    enable_adaptive_clip_sizing: bool = typer.Option(True, help="Step down L2 clip size (0.75/0.50/0.35/0.25x) when full slot exceeds slippage cap"),
    enable_dynamic_slip_payback_gate: bool = typer.Option(True, help="Allow higher L2 slip (<=16 bps) on adaptive $2.5k-$5k clips when EWMA APR pays back RT cost in <=18h"),
    enable_concave_child_slicing: bool = typer.Option(True, help="Plan concave-impact TWAP child slices spaced by 2*tau_replenish (<=180s)"),
    enable_settlement_timing_overlay: bool = typer.Option(True, help="Free :00 UTC entry/soft-exit timing overlay when |HL funding| >= 40% APR"),
    enable_adaptive_book_mark_div: bool = typer.Option(True, "--adaptive-book-mark-div/--static-book-mark-div", help="Scale book_mark_div ceiling up to 15 bps by 25% of expected 24h carry (deducting excess into payback cost)"),
    allow_persistent_4h_squeeze: bool = typer.Option(True, "--allow-persistent-4h-squeeze/--block-all-4h-squeeze", help="Allow persistent (>=3 streak) 1h<->4h squeezes with favorable basis >=5 bps or <=2.5h to CEX settlement"),
    allow_persistent_8h_squeeze: bool = typer.Option(True, "--allow-persistent-8h-squeeze/--block-8h-squeeze", help="Allow persistent (>=4 streak) >=100% APR 1h<->8h squeezes at 0.5x clip <=2.5h to CEX settlement"),
    allow_calendar_normalized_squeeze: bool = typer.Option(False, "--allow-calendar-normalized-squeeze/--no-allow-calendar-normalized-squeeze", help="Permit post-CEX-settlement aligned 4h/8h squeezes with net positive carry & $2k clip"),
    entry_mode: str = typer.Option("maker_alo", help="Entry execution mode: maker_alo | taker"),
    enable_underwater_roe_exit: bool = typer.Option(True, "--underwater-roe-exit/--no-underwater-roe-exit", help="Exit positions held >=12h whose locked ROE trails Tier-0 by >= gap and 14d shortfall > 1.5x exit cost"),
    underwater_roe_exit_gap_apr_pct: float = typer.Option(0.5, help="ROE shortfall gap below reserve benchmark (%) triggering underwater ROE exit"),
    use_discrete_settlement_accrual: bool = typer.Option(False, "--use-discrete-settlement-accrual/--no-use-discrete-settlement-accrual", help="Accrue HL 1h (:00) and CEX 4h/8h funding only on discrete settlement crossings"),
    enabled_cex_venues: str = typer.Option("okx,bybit,binance", help="Comma-separated enabled CEX venues (e.g. okx,bybit,binance,gate,bitget)"),
    cex_entry_blackout_min: float = typer.Option(0.0, help="Block new CEXxDEX entries within N minutes before CEX settlement (e.g. 15.0)"),
    cex_soft_exit_blackout_min: float = typer.Option(0.0, help="Defer non-protective soft exits within N minutes after CEX settlement (e.g. 25.0)"),
    kraken_entry_apr_pct: float | None = typer.Option(None, help="Raise the entry hurdle (%) for Kraken Futures above --entry-apr-pct; a lower value has no effect"),
    kraken_min_persistence_ticks: int = typer.Option(2, help="Min persistence ticks for Kraken Futures 1h funding"),
    kraken_min_oi_usd: float = typer.Option(1_000_000.0, help="Min OI floor (USD) for Kraken Futures"),
    min_streak_spacing_hours: float = typer.Option(1.5, help="Minimum hours between persistence streak increments"),
    use_streak_decay_hysteresis: bool = typer.Option(
        True,
        "--streak-decay-hysteresis/--no-streak-decay-hysteresis",
        help="Decay persistence streak by 1 instead of hard-resetting to 0 on a single-tick dip",
    ),
    idle_cash_lending_apr_pct: float = typer.Option(10.42, help="Tier-0 USDC lending sweep APR (%) on idle free cash"),
    margin_buffer_share: float = typer.Option(0.04, help="Max operational free-cash margin buffer share when positions open"),
    enable_realistic_alo_execution: bool = typer.Option(
        True,
        "--realistic-alo-execution/--no-realistic-alo-execution",
        help="Charge non-zero two-venue legging/pickoff slippage and <100% passive ALO fill probability in CEXxDEX paper",
    ),
    enable_24h_regime_shift_persistence_starter: bool = typer.Option(
        True,
        "--regime-shift-persistence-starter/--no-regime-shift-persistence-starter",
        help="Allow 0.5x starter slot when 24h EWMA and streak >=2 confirm regime shift ahead of 7d stability share",
    ),
    exit_only: bool = typer.Option(False, "--exit-only", help="Run MTM, funding accrual, and exits without opening new pairs"),
    dry_run: bool = typer.Option(False, help="Run against temp directory without modifying live ledger"),
) -> None:
    target_dir = state_dir
    if dry_run:
        target_dir = ROOT / "data/paper/.dry_run_cex_dex"
    live_tier0_apr, _, _live_reserve_bench = resolve_live_reserve_benchmark_apr(
        target_dir.parent,
        default_tier0_apr_pct=idle_cash_lending_apr_pct,
    )
    cfg = cdp.CexDexPaperConfig(
        max_slots=max_slots,
        slot_notional_usd=slot_notional_usd,
        per_leg_leverage=max(1.0, min(3.0, float(per_leg_leverage))),
        max_single_cex_venue_share=max_single_cex_venue_share,
        max_venue_notional_to_equity=0.65,
        stress_round_trip_mult=1.25,
        min_cash_buffer_share=margin_buffer_share,
        entry_apr_pct=entry_apr_pct,
        exit_apr_pct=exit_apr_pct,
        hard_flip_apr_pct=hard_flip_apr_pct,
        emergency_flip_apr_pct=emergency_flip_apr_pct,
        hard_flip_confirm_ticks=hard_flip_confirm_ticks,
        ewma_exit_apr_pct=ewma_exit_apr_pct,
        min_half_life_to_breakeven_ratio=min_half_life_to_breakeven_ratio,
        exit_confirm_ticks=exit_confirm_ticks,
        min_negative_exit_ticks=min_negative_exit_ticks,
        min_hold_hours_before_soft_exit=min_hold_hours_before_soft_exit,
        max_payback_hours=max_payback_hours,
        max_adverse_exec_basis_bps=max_adverse_exec_basis_bps,
        payback_bleed_exit_cost_ratio=payback_bleed_exit_cost_ratio,
        enable_two_tier_exit_hysteresis=enable_two_tier_exit_hysteresis,
        enable_positive_basis_fast_track=enable_positive_basis_fast_track,
        require_7d_hl_funding_stability=require_7d_hl_funding_stability,
        use_hl_maker_fee=use_hl_maker_fee,
        use_maker_fees=use_maker_fees,
        use_passive_alo=use_passive_alo,
        cex_maker_fee_bps=max(0.0, float(cex_maker_fee_bps)),
        rebalance_drag_bps=max(0.0, float(rebalance_drag_bps)),
        maker_subslot_lvr_bps=maker_subslot_lvr_bps,
        child_clip_usd=child_clip_usd,
        enable_maker_first_legging=enable_maker_first_legging,
        enforce_cex_settlement_clock=enforce_cex_settlement_clock,
        min_other_oi_usd=min_other_oi_usd,
        enable_adaptive_clip_sizing=enable_adaptive_clip_sizing,
        min_adaptive_clip_usd=min_adaptive_clip_usd,
        enable_dynamic_slip_payback_gate=enable_dynamic_slip_payback_gate,
        enable_concave_child_slicing=enable_concave_child_slicing,
        enable_settlement_timing_overlay=enable_settlement_timing_overlay,
        enable_adaptive_book_mark_div=enable_adaptive_book_mark_div,
        max_adaptive_book_mark_div_bps=22.0,
        allow_persistent_4h_squeeze=allow_persistent_4h_squeeze,
        allow_persistent_8h_squeeze=allow_persistent_8h_squeeze,
        allow_calendar_normalized_squeeze=allow_calendar_normalized_squeeze,
        entry_mode=entry_mode,
        enable_underwater_roe_exit=enable_underwater_roe_exit,
        underwater_roe_exit_gap_apr_pct=max(0.0, float(underwater_roe_exit_gap_apr_pct)),
        use_discrete_settlement_accrual=use_discrete_settlement_accrual,
        enabled_cex_venues=tuple(
            v.strip().lower() for v in enabled_cex_venues.split(",") if v.strip()
        )
        or cdp.CEX_VENUES,
        cex_entry_blackout_min=cex_entry_blackout_min,
        cex_soft_exit_blackout_min=cex_soft_exit_blackout_min,
        kraken_futures_entry_apr_pct=min(14.0, entry_apr_pct) if kraken_entry_apr_pct is None else kraken_entry_apr_pct,  # 14 never binds, it only keeps config_hash
        kraken_futures_min_persistence_ticks=kraken_min_persistence_ticks,
        kraken_futures_min_oi_usd=kraken_min_oi_usd,
        max_dynamic_l2_slip_bps=24.0,
        max_dynamic_slip_payback_hours=24.0,
        ewma_alpha=0.45,
        ewma_entry_gate_ratio=ewma_entry_gate_ratio,
        require_ewma_6h_spot_ratio=max(0.0, float(require_ewma_6h_spot_ratio)),
        hysteresis_min_neg_hours=5,
        exit_ewma_apr_threshold=ewma_exit_apr_pct,
        exit_ewma_half_life_hours=exit_ewma_half_life_hours,
        exit_review_window_hours=exit_review_window_hours,
        exit_cost_bleed_ratio=exit_cost_bleed_ratio,
        hysteresis_bleed_exit_cost_ratio=exit_cost_bleed_ratio,
        min_roe_excess_over_reserve_apr_pct=min_roe_excess_over_reserve_apr_pct,
        reserve_benchmark_apr_pct=live_tier0_apr,
        idle_cash_lending_apr_pct=live_tier0_apr,
        min_streak_spacing_hours=min_streak_spacing_hours,
        use_streak_decay_hysteresis=use_streak_decay_hysteresis,
        min_tick_interval_ms=1_200_000,
        enable_realistic_alo_execution=enable_realistic_alo_execution,
        enable_24h_regime_shift_persistence_starter=enable_24h_regime_shift_persistence_starter,
    )
    with make_client(timeout=20.0, retries=2) as client:
        res = cdp.run_cex_dex_paper_tick(client, state_dir=target_dir, cfg=cfg, exit_only=exit_only)
    st = res.get("state") or {}
    typer.echo(
        f"status={res.get('status')} equity=${st.get('equity_usd', 0):,.2f} "
        f"pairs={len(st.get('positions') or {})}"
    )


if __name__ == "__main__":
    app()
