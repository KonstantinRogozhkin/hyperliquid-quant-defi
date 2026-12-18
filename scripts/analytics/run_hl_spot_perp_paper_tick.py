#!/usr/bin/env python3
"""Run one read-only HyperCore Spot + Perp Funding Arb (+ 10% HLP Reserve) paper tick."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant import hl_payback as pb  # noqa: E402
from hl_quant import hl_spot_perp_arb as spa  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _load_boros_rates(root: Path) -> dict[str, dict] | None:
    merged: dict[str, dict] = {}
    local = spa.load_local_boros_fixed_rates(root / "data")
    if isinstance(local, dict):
        merged.update(local)
    fp = _load_json_safe(root / "data/paper/hl_frontier_persistence/latest.json")
    if fp:
        bm = fp.get("boros_markets")
        if isinstance(bm, dict):
            for k, v in bm.items():
                if isinstance(v, dict):
                    merged.setdefault(str(k).upper(), v)
        elif isinstance(bm, list):
            for row in bm:
                if not isinstance(row, dict):
                    continue
                base = str(row.get("underlying") or row.get("base_symbol") or row.get("coin") or "").upper()
                bid = row.get("fixed_bid_apr_pct") or row.get("fixed_apr_pct") or row.get("best_bid_apr_pct")
                if base and bid is not None:
                    merged.setdefault(
                        base,
                        {
                            "fixed_bid_apr_pct": float(bid),
                            "maturity_ms": int(row.get("maturity_ms") or 0),
                            "days_to_maturity": float(row.get("days_to_maturity") or 28.0),
                        },
                    )
    return merged or None


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_spot_perp_paper", help="Spot+Perp paper ledger directory"),
    min_clean_streak: int = typer.Option(2, help="Consecutive eligible ticks required to open a slot"),
    hlp_reserve_share: float = typer.Option(0.15, help="Base USDC equity share in HLP reserve (0.0-0.25)"),
    max_hlp_reserve_share: float = typer.Option(0.25, help="Hard risk cap on internal HLP reserve share"),
    min_cash_buffer_share: float = typer.Option(0.04, help="Operational hot USDC margin buffer share"),
    enable_idle_hlp_sweep: bool = typer.Option(True, help="Sweep idle USDC above hot buffer into HLP up to cap"),
    idle_sweep_max_hlp_share: float = typer.Option(0.25, help="Max HLP share when sweeping idle USDC"),
    idle_sweep_hot_cash_share: float = typer.Option(0.04, help="Hot USDC margin buffer share kept liquid before sweeping"),
    require_7d_funding_stability: bool = typer.Option(True, help="Require trailing 7d positive funding persistence before entry"),
    slow_payback_slot_scale: float = typer.Option(0.60, help="Slot scale when payback > 36h (1.0 = unscaled)"),
    high_conviction_slot_scale: float = typer.Option(1.35, help="Slot scale for Tier-1 >=20% APR & <=2 bps slip opportunities"),
    use_tier_based_leverage: bool = typer.Option(True, help="Use conservative tier-based perp leverage"),
    large_cap_perp_leverage: float = typer.Option(2.5, help="Perp leverage for Large Cap tier"),
    gold_rwa_perp_leverage: float = typer.Option(2.5, help="Perp leverage for Gold/RWA tier"),
    enable_yield_bearing_collateral: bool = typer.Option(True, help="Accrue LST/stable collateral yield on HYPE/FEUSD/UETH/UBTC spot legs"),
    use_dynamic_boros_ttm_hurdle: bool = typer.Option(True, help="Use TTM-aware dynamic hurdle for Pendle Boros fixed locks"),
    allow_proxy_hedges: bool = typer.Option(False, help="Allow cross-issuer gold proxy hedges (XAUT0/PAXG)"),
    min_liq_distance_pct: float = typer.Option(30.0, help="Dynamic perp liquidation-distance floor (%)"),
    enable_reverse_carry: bool = typer.Option(
        False,
        help=(
            "Enable reverse carry (short spot borrow + long perp). Off by default: HyperCore portfolio margin lends "
            "only stablecoins (USDC/USDT0), so a borrowed spot short is not executable on-venue and the flat "
            "--default-spot-borrow-apr-pct would book unrealizable paper P&L."
        ),
    ),
    default_spot_borrow_apr_pct: float = typer.Option(5.0, help="Default annual spot borrow APR (%) for reverse carry"),
    enforce_settlement_window: bool = typer.Option(True, help="Defer new receiver opens during :00..:10 post-settlement"),
    min_hold_hours_before_soft_exit: float = typer.Option(24.0, help="Minimum hours held before soft APR-decay exit"),
    min_payback_hold_mult: float = typer.Option(1.5, help="Floor soft/underwater hold duration at min(72h, mult * entry_payback_hours)"),
    exit_apr_pct: float = typer.Option(-5.0, help="Asymmetric cost-aware negative APR threshold (%)"),
    ewma_exit_apr_pct: float = typer.Option(-3.0, help="Sustained EWMA(24h) negative APR exit threshold (%)"),
    ewma_exit_tau_hours: float = typer.Option(24.0, help="EWMA decay time constant (hours) for exit hysteresis"),
    exit_review_window_hours: float = typer.Option(24.0, help="Forward holding-loss horizon (hours) vs exit cost"),
    hard_flip_apr_pct: float = typer.Option(-25.0, help="Moderate negative funding flip threshold (%)"),
    emergency_flip_apr_pct: float = typer.Option(-50.0, help="Immediate 1-tick deep negative funding flip (%)"),
    hard_flip_confirm_ticks: int = typer.Option(3, help="Spaced ticks required for moderate negative funding exit"),
    exit_cost_bleed_ratio: float = typer.Option(1.0, help="Minimum bleed / exit-cost ratio before hysteresis/soft exit"),
    payback_bleed_exit_cost_ratio: float = typer.Option(1.0, help="Min 8h funding bleed vs exit cost before pre-payback exit"),
    enable_two_tier_exit_hysteresis: bool = typer.Option(True, help="Suppress single-tick near-zero/mild negative funding exits"),
    hysteresis_min_neg_hours: int = typer.Option(5, help="Consecutive negative funding hours (4-6h) required before flip exit"),
    hysteresis_min_cum_bleed_bps: float = typer.Option(3.0, help="Cumulative negative funding bleed (bps) triggering flip exit"),
    max_l2_slip_bps: float = typer.Option(4.0, help="Maximum one-way L2 slippage (bps)"),
    max_payback_hours: float = typer.Option(
        360.0,
        envvar="HL_SPOT_PERP_MAX_PAYBACK_HOURS",
        help="Maximum round-trip fee payback horizon (hours; 360h = 15d aligned with 21d amortization)",
    ),
    max_spot_leg_rt_slip_bps: float = typer.Option(8.0, help="Maximum round-trip L2 slippage on spot leg (bps)"),
    positive_basis_fast_track_cover_ratio: float = typer.Option(0.0, help="Entry positive basis / RT cost ratio for basis fast-track (0 = disabled under strict Locked ROE hurdle)"),
    blacklisted_coins: str = typer.Option("PAXG", help="Comma-separated blacklisted spot+perp coins"),
    exit_confirm_ticks: int = typer.Option(3, help="Consecutive low-APR ticks before soft exit"),
    min_roe_excess_over_reserve_apr_pct: float = typer.Option(
        4.0, help="Required expected ROE excess (%) over max(HLP, Tier-0 lending) for standard entries"
    ),
    tier0_lending_apr_pct: float | None = typer.Option(None, help="Hyperliquid Tier-0 USDC lending benchmark APR (%; None = resolve live from hl_hyperevm_defi/snapshot.json)"),
    enable_treasury_auto_sweep: bool = typer.Option(True, help="Sweep idle USDC beyond margin buffer into Tier-0 Treasury pool"),
    treasury_margin_buffer_share: float = typer.Option(0.04, help="Operational margin buffer share retained when positions are open (<= 0.10)"),
    min_half_life_breakeven_ratio: float = typer.Option(2.5, help="Minimum Expected_Half_Life / Breakeven_Hours ratio for entry"),
    enforce_half_life_gate: bool = typer.Option(True, help="Enforce funding half-life / breakeven ratio gate"),
    enforce_pre_settlement_ewma_filter: bool = typer.Option(True, help="Block <45m pre-settlement opens without 4-6h EWMA confirmation"),
    pre_settlement_block_minutes: int = typer.Option(45, help="Minutes before :00 requiring 4-6h EWMA confirmation"),
    use_alo_maker_execution: bool = typer.Option(True, help="Route Spot+Perp entry and exit legs via Post-Only Maker (ALO)"),
    enforce_alo_maker_fee_floor: bool = typer.Option(
        True,
        "--enforce-alo-maker-fee-floor/--no-enforce-alo-maker-fee-floor",
        help="Floor ALO effective cost bps at configured spot+perp exchange maker fees (never 0.0 bps)",
    ),
    require_alo_post_only_safe: bool = typer.Option(True, help="Skip entries when ALO quote cannot post safely without crossing"),
    alo_urgency: float = typer.Option(1.0, help="Passive ALO urgency [0.0 patient .. 1.0 join BBO]"),
    require_capital_adjusted_hurdle: bool = typer.Option(True, help="Enforce capital-adjusted hurdle vs max(Tier-0, HLP, Yield Stack) + amortized RT cost"),
    use_24h_ewma_roe_hurdle: bool = typer.Option(True, "--use-24h-ewma-roe-hurdle/--no-use-24h-ewma-roe-hurdle", help="Enforce exact 24h EWMA Locked Capital ROE hurdle: (max(Tier0,HLP) + RT_cost*365/7 + 2%) * cap_lock_mult"),
    locked_roe_buffer_apr_pct: float = typer.Option(
        0.75,
        envvar="HL_SPOT_PERP_LOCKED_ROE_BUFFER_APR",
        help="Required Locked ROE excess buffer (%) above max(Tier0, HLP) + amortized RT cost",
    ),
    enable_passive_underwater_roe_exit: bool = typer.Option(True, help="Unwind underwater-ROE positions (locked ROE < Tier-0) via passive Maker ALO exit only"),
    enable_khype_collateral_loop: bool = typer.Option(True, "--khype-collateral-loop/--no-khype-collateral-loop", help="Enable P1 #7 kHYPE/HyperLend composite collateral loop (~1.10x cap lock instead of 1.43x)"),
    khype_loop_max_ltv: float = typer.Option(0.60, help="Safe HyperLend/Felix LTV ceiling (0.55-0.65) for kHYPE composite collateral"),
    khype_loop_own_margin_floor: float = typer.Option(0.10, help="Minimum own-cash perp margin floor as share of notional for kHYPE loop"),
    default_yield_stack_apr_pct: float = typer.Option(0.0, help="Fallback HyperEVM Yield Stack benchmark APR (%)"),
    hurdle_amortization_days: float = typer.Option(
        30.0,
        envvar="HL_SPOT_PERP_HURDLE_AMORT_DAYS",
        help="Round-trip cost amortization horizon (days; 14-30d) for Locked Capital ROE hurdle",
    ),
    liquid_pair_perp_leverage: float = typer.Option(3.75, help="Target perp leverage (3.5x-4.0x) on liquid majors (BTC, ETH, SOL, HYPE)"),
    liquid_pair_max_perp_leverage: float = typer.Option(5.0, help="Max perp leverage ceiling before auto-top-up on liquid pairs"),
    liquid_pair_min_liq_distance_pct: float = typer.Option(18.0, help="Safe liquidation-distance floor (%) for 3.5x-4.0x liquid pairs"),
    auto_top_up_margin: bool = typer.Option(True, help="Automatically top up perp margin from free/Treasury cash before deleveraging"),
    enable_portfolio_margin: bool = typer.Option(False, "--enable-portfolio-margin/--no-enable-portfolio-margin", help="Enable Portfolio Margin cross-collateral accounting"),
    default_ueth_collateral_apr_pct: float = typer.Option(0.0, help="Fallback UETH spot collateral APR (%) when no live yield exists (0.0 for Unit-bridged UETH)"),
    default_ubtc_collateral_apr_pct: float = typer.Option(0.0, help="Fallback UBTC spot collateral APR (%) when no live yield exists (0.0 for Unit-bridged UBTC)"),
    min_hold_hours_before_passive_uw_exit: float = typer.Option(24.0, help="Minimum hours held before passive underwater ROE exit triggers"),
    min_streak_spacing_hours: float = typer.Option(3.0, help="Minimum spacing (hours) between clean-streak increments"),
    enable_carry_amortized_basis_gate: bool = typer.Option(
        True,
        "--carry-amortized-basis-gate/--no-carry-amortized-basis-gate",
        help="Allow modest adverse basis down to -20 bps when carry amortizes RT fees + basis within <=0.75x max_payback",
    ),
    enable_24h_regime_shift_persistence_starter: bool = typer.Option(
        True,
        "--regime-shift-persistence-starter/--no-regime-shift-persistence-starter",
        help="Allow 0.5x starter slot when 24h positive funding share >=75% and streak >=2 even if trailing 7d lags",
    ),
    enable_realistic_alo_fill_model: bool = typer.Option(
        True,
        "--realistic-alo-fill/--no-realistic-alo-fill",
        help="Model <100% passive ALO fill rate and missed-quote pickoff slippage on Spot+Perp entries",
    ),
    allow_baseline_floor_carry: bool = typer.Option(
        True,
        "--allow-baseline-floor-carry/--no-allow-baseline-floor-carry",
        envvar="HL_SPOT_PERP_ALLOW_BASELINE_CARRY",
        help="Enable structural baseline floor carry override for liquid majors at HyperCore's 10.95% floor",
    ),
    exit_only: bool = typer.Option(False, "--exit-only", help="Run MTM, funding accrual, liq protection, and exits without opening new pairs"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    if tier0_lending_apr_pct is not None:
        eff_tier0_apr = float(tier0_lending_apr_pct)
    else:
        live_t0, _live_hlp, _live_bench = pb.resolve_live_reserve_benchmark_apr(state_dir.parent)
        eff_tier0_apr = round(float(live_t0), 4)
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=min_clean_streak,
        hlp_reserve_share=hlp_reserve_share,
        max_hlp_reserve_share=max_hlp_reserve_share,
        min_cash_buffer_share=min_cash_buffer_share,
        enable_idle_hlp_sweep=enable_idle_hlp_sweep,
        idle_sweep_max_hlp_share=idle_sweep_max_hlp_share,
        idle_sweep_hot_cash_share=idle_sweep_hot_cash_share,
        require_7d_funding_stability=require_7d_funding_stability,
        slow_payback_slot_scale=slow_payback_slot_scale,
        high_conviction_slot_scale=high_conviction_slot_scale,
        use_tier_based_leverage=use_tier_based_leverage,
        large_cap_perp_leverage=large_cap_perp_leverage,
        gold_rwa_perp_leverage=gold_rwa_perp_leverage,
        enable_yield_bearing_collateral=enable_yield_bearing_collateral,
        use_dynamic_boros_ttm_hurdle=use_dynamic_boros_ttm_hurdle,
        allow_proxy_hedges=allow_proxy_hedges,
        min_liq_distance_pct=min_liq_distance_pct,
        enable_reverse_carry=enable_reverse_carry,
        default_spot_borrow_apr_pct=default_spot_borrow_apr_pct,
        min_streak_spacing_hours=min_streak_spacing_hours,
        min_tick_interval_ms=1_200_000,
        enforce_settlement_window=enforce_settlement_window,
        min_hold_hours_before_soft_exit=min_hold_hours_before_soft_exit,
        min_payback_hold_mult=max(0.0, float(min_payback_hold_mult)),
        exit_apr_pct=exit_apr_pct,
        ewma_exit_apr_pct=ewma_exit_apr_pct,
        ewma_exit_tau_hours=ewma_exit_tau_hours,
        exit_ewma_apr_threshold=ewma_exit_apr_pct,
        exit_ewma_half_life_hours=ewma_exit_tau_hours,
        exit_review_window_hours=exit_review_window_hours,
        enable_two_tier_exit_hysteresis=enable_two_tier_exit_hysteresis,
        hysteresis_min_neg_hours=hysteresis_min_neg_hours,
        hysteresis_min_cum_bleed_bps=hysteresis_min_cum_bleed_bps,
        hysteresis_bleed_exit_cost_ratio=exit_cost_bleed_ratio,
        max_l2_slip_bps=max_l2_slip_bps,
        max_payback_hours=max(24.0, float(max_payback_hours)),
        max_spot_leg_rt_slip_bps=max_spot_leg_rt_slip_bps,
        positive_basis_fast_track_cover_ratio=positive_basis_fast_track_cover_ratio,
        blacklisted_coins=tuple(c.strip().upper() for c in blacklisted_coins.split(",") if c.strip()),
        hard_flip_apr_pct=hard_flip_apr_pct,
        emergency_flip_apr_pct=emergency_flip_apr_pct,
        hard_flip_confirm_ticks=hard_flip_confirm_ticks,
        payback_bleed_exit_cost_ratio=payback_bleed_exit_cost_ratio,
        exit_confirm_ticks=exit_confirm_ticks,
        min_roe_excess_over_reserve_apr_pct=min_roe_excess_over_reserve_apr_pct,
        tier0_lending_apr_pct=eff_tier0_apr,
        enable_treasury_auto_sweep=enable_treasury_auto_sweep,
        treasury_margin_buffer_share=treasury_margin_buffer_share,
        min_half_life_breakeven_ratio=min_half_life_breakeven_ratio,
        enforce_half_life_gate=enforce_half_life_gate,
        enforce_pre_settlement_ewma_filter=enforce_pre_settlement_ewma_filter,
        pre_settlement_block_minutes=pre_settlement_block_minutes,
        use_alo_maker_execution=use_alo_maker_execution,
        enforce_alo_maker_fee_floor=enforce_alo_maker_fee_floor,
        require_alo_post_only_safe=require_alo_post_only_safe,
        alo_urgency=alo_urgency,
        require_capital_adjusted_hurdle=require_capital_adjusted_hurdle,
        use_24h_ewma_roe_hurdle=use_24h_ewma_roe_hurdle,
        locked_roe_buffer_apr_pct=locked_roe_buffer_apr_pct,
        enable_passive_underwater_roe_exit=enable_passive_underwater_roe_exit,
        enable_khype_collateral_loop=enable_khype_collateral_loop,
        khype_loop_max_ltv=khype_loop_max_ltv,
        khype_loop_own_margin_floor=khype_loop_own_margin_floor,
        include_hlp_in_capital_hurdle=True,
        default_yield_stack_apr_pct=default_yield_stack_apr_pct,
        hurdle_amortization_days=hurdle_amortization_days,
        liquid_pair_perp_leverage=liquid_pair_perp_leverage,
        liquid_pair_max_perp_leverage=liquid_pair_max_perp_leverage,
        liquid_pair_min_liq_distance_pct=liquid_pair_min_liq_distance_pct,
        auto_top_up_margin=auto_top_up_margin,
        enable_portfolio_margin=enable_portfolio_margin,
        default_ueth_collateral_apr_pct=max(0.0, float(default_ueth_collateral_apr_pct)),
        default_ubtc_collateral_apr_pct=max(0.0, float(default_ubtc_collateral_apr_pct)),
        min_hold_hours_before_passive_uw_exit=max(0.0, float(min_hold_hours_before_passive_uw_exit)),
        enable_carry_amortized_basis_gate=enable_carry_amortized_basis_gate,
        enable_24h_regime_shift_persistence_starter=enable_24h_regime_shift_persistence_starter,
        enable_realistic_alo_fill_model=enable_realistic_alo_fill_model,
        allow_baseline_floor_carry=allow_baseline_floor_carry,
    )
    liq_signals = _load_json_safe(ROOT / "data/paper/hl_liq_funding/latest.json")
    boros_rates = _load_boros_rates(ROOT)
    with make_client(timeout=25.0, retries=2) as client:
        res = spa.run_spot_perp_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            boros_rates=boros_rates,
            liq_signals=liq_signals,
            exit_only=exit_only,
            data_root=ROOT / "data",
        )

    if res.get("status") == "duplicate_hour_skipped":
        typer.echo("duplicate_hour_skipped", err=True)
        return

    md = spa.format_spot_perp_paper_markdown(res)
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp_md = state_dir / f".report.md.{os.getpid()}.tmp"
    tmp_md.write_text(md, encoding="utf-8")
    tmp_md.replace(state_dir / "report.md")

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = spa.format_spot_perp_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
