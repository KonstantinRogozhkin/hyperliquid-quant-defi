#!/usr/bin/env python3
"""Run one read-only HIP-3 Cross-Builder Split-Margin Paper tick (xyz × io × para)."""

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
from hl_quant import hl_hip3_paper as hp  # noqa: E402
from hl_quant.autopilot.reserve_yield import resolve_live_reserve_benchmark_apr  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_hip3_paper", help="HIP-3 paper ledger directory"),
    frontier_summary: Path = typer.Option(
        ROOT / "data/paper/hl_frontier_history/latest_summary.json",
        help="Optional frontier persistence summary for clean_streak continuity",
    ),
    allow_only_isolated: bool = typer.Option(True, help="Allow half-sized entries on onlyIsolated builder legs"),
    max_slots: int = typer.Option(5, help="Max concurrent HIP-3 cross-builder pairs"),
    slot_notional_usd: float = typer.Option(5_000.0, help="Notional per builder leg USD (halved on onlyIsolated)"),
    entry_apr_pct: float = typer.Option(20.0, help="Minimum persistent spread APR (%) on entry"),
    max_oracle_div_bps: float = typer.Option(8.5, help="Reject pairs with builder oracle divergence > N bps"),
    exit_apr_pct: float = typer.Option(-12.0, help="Exit pair when directional carry decays below this APR (%)"),
    hard_flip_apr_pct: float = typer.Option(-25.0, help="Moderate negative funding flip threshold (%)"),
    emergency_flip_apr_pct: float = typer.Option(-50.0, help="Immediate 1-tick deep negative funding flip (%)"),
    hard_flip_confirm_ticks: int = typer.Option(3, help="Spaced ticks required for moderate negative funding exit"),
    ewma_exit_apr_pct: float = typer.Option(-3.0, help="EWMA(24h) sustained inversion exit threshold (%)"),
    exit_ewma_half_life_hours: float = typer.Option(24.0, help="EWMA half-life (hours) for exit hysteresis"),
    exit_review_window_hours: float = typer.Option(24.0, help="Forward holding-loss horizon (hours) vs exit cost"),
    exit_cost_bleed_ratio: float = typer.Option(1.0, help="Minimum holding-loss / exit-cost ratio before soft/hysteresis exit"),
    max_median_oracle_div_bps: float = typer.Option(8.5, help="Reject pairs with rolling median oracle divergence above N bps"),
    oracle_div_allowlist: str = typer.Option("", help="Comma-separated base symbols exempt from median oracle divergence block"),
    allowed_dexes: str = typer.Option("xyz,io,para,flx,km,vntl,hyna,mkts", help="Comma-separated allowed HIP-3 builder DEXes (empty = all)"),
    min_clean_streak: int = typer.Option(3, help="Consecutive spaced clean ticks required before opening"),
    min_streak_spacing_hours: float = typer.Option(1.0, help="Minimum hours between clean-streak increments"),
    default_expected_half_life_hours: float = typer.Option(36.0, help="Cold-start AR(1) funding-spread half-life prior (hours)"),
    min_exec_basis_bps: float = typer.Option(0.0, help="Minimum favorable entry basis (bps) required to open"),
    min_half_life_to_breakeven_ratio: float = typer.Option(2.5, help="Minimum Expected_Half_Life / Breakeven_Hours ratio on entry"),
    half_life_min_samples: int = typer.Option(16, help="Minimum APR history samples before AR(1) overrides cold-start half-life prior"),
    shrink_short_half_life: bool = typer.Option(True, "--shrink-short-half-life/--no-shrink-short-half-life", help="Shrink short-sample (<24) AR(1) half-life estimates toward prior to curb Kendall negative bias"),
    payback_bleed_exit_cost_ratio: float = typer.Option(1.0, help="Min 8h funding bleed vs exit cost before pre-payback exit"),
    min_roe_excess_over_reserve_apr_pct: float = typer.Option(4.0, help="Required Net ROE excess (%) over max(Tier-0, HLP)"),
    child_clip_usd: float = typer.Option(1_750.0, help="Child ALO slice size (USD) for L2 slippage evaluation (0 = full slot clip)"),
    enable_concave_child_slicing: bool = typer.Option(False, "--concave-child-slicing/--cap-to-child-clip", help="Deploy full slot across concave-impact child slices instead of hard-capping notional to child_clip_usd"),
    oracle_div_confirm_ticks: int = typer.Option(2, help="Spaced ticks required for moderate oracle divergence exit"),
    defer_off_hours_soft_exits: bool = typer.Option(True, help="Defer non-emergency exits while underlying cash exchange is closed"),
    exit_confirm_ticks: int = typer.Option(3, help="Consecutive low-APR ticks required before soft exit"),
    min_negative_exit_ticks: int = typer.Option(3, help="Consecutive negative-APR ticks required before exit"),
    max_payback_hours: float = typer.Option(24.0, help="Reject slow-payback pairs (> N hours)"),
    min_hold_hours_before_soft_exit: float = typer.Option(24.0, help="Minimum hours held before soft APR-decay exit"),
    min_leg_oi_usd: float = typer.Option(500_000.0, help="Minimum OI floor per builder leg (USD)"),
    max_leg_oi_share: float = typer.Option(0.02, help="Cap leg notional at this share of min(short_oi, long_oi)"),
    enable_underwater_roe_exit: bool = typer.Option(False, "--underwater-roe-exit/--no-underwater-roe-exit", help="Exit held positions whose 12h EWMA ROE trails Tier-0 by >=3%"),
    allow_liquid_us_overnight_entries: bool = typer.Option(
        False,
        "--allow-liquid-us-overnight-entries/--no-allow-liquid-us-overnight-entries",
        help="Allow liquid US equity HIP-3 entries during Mon-Fri US_OVERNIGHT when oracle_div <= 10 bps & spread >= 50% APR (US_WEEKEND/US_MAINTENANCE/KRX stay hard-blocked)",
    ),
    liquid_us_overnight_max_oracle_div_bps: float = typer.Option(10.0, help="Max oracle divergence (bps) for US_OVERNIGHT liquid equity entries"),
    liquid_us_overnight_min_spread_apr_pct: float = typer.Option(50.0, help="Min spread APR (%) for US_OVERNIGHT liquid equity entries"),
    allow_weekend_extreme_carry_entries: bool = typer.Option(
        False,
        "--allow-weekend-extreme-carry-entries/--no-allow-weekend-extreme-carry-entries",
        help="Allow 0.35x US_WEEKEND entries on extreme persistent carry (>120% APR, >=6h persistence, oracle_div <8 bps)",
    ),
    weekend_slot_scale: float = typer.Option(0.35, help="Slot notional scale factor for qualified US_WEEKEND entries"),
    weekend_max_oracle_div_bps: float = typer.Option(8.0, help="Strict max oracle divergence (bps) for US_WEEKEND entries"),
    weekend_min_persistent_spread_apr_pct: float = typer.Option(120.0, help="Strict min spread APR (%) for US_WEEKEND entries"),
    weekend_min_persistence_hours: float = typer.Option(6.0, help="Min persistence duration (hours) for US_WEEKEND entries"),
    require_growth_mode: bool = typer.Option(True, help="Only enter pairs where both legs are in Growth Mode"),
    enable_lighter_rwa: bool = typer.Option(False, "--lighter-rwa/--no-lighter-rwa", help="Include Lighter RWA perps (0.00 bps fee) paired against HIP-3 Growth Mode"),
    enable_variational_rwa: bool = typer.Option(False, "--variational-rwa/--no-variational-rwa", help="Include Variational Omni RWA perps (0.00 bps RFQ) paired against HIP-3 Growth Mode"),
    use_taker_fees: bool = typer.Option(False, help="Use taker fees instead of 0.30 bps Growth Mode maker fees"),
    use_passive_alo: bool = typer.Option(True, "--use-passive-alo/--no-use-passive-alo", help="Route entry and normal exit via Post-Only Maker (ALO)"),
    alo_adverse_selection_half_spread_mult: float = typer.Option(0.5, help="Charge mult * (short_half_spread + long_half_spread) adverse-selection floor on ALO entries/exits"),
    payback_funding_only: bool = typer.Option(True, "--payback-funding-only/--payback-include-basis", help="Compute payback_achieved strictly from cum_funding_usd (excluding noisy basis MTM)"),
    basis_mean_reversion_weight: float = typer.Option(0.25, help="Weight on favorable mark-capped basis in ranking"),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Tier-0 USDC lending sweep APR (%) on idle free cash (None = resolve live)"),
    margin_buffer_share: float = typer.Option(0.04, help="Max operational free-cash margin buffer share when positions open"),
    exit_only: bool = typer.Option(False, "--exit-only", help="Run MTM, funding accrual, and exits without opening new pairs"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    allowlist_tuple = tuple(s.strip().upper() for s in oracle_div_allowlist.split(",") if s.strip())
    allowed_dexes_tuple = tuple(d.strip().lower() for d in allowed_dexes.split(",") if d.strip())
    live_tier0_apr, _, live_reserve_bench = resolve_live_reserve_benchmark_apr(
        state_dir.parent,
        default_tier0_apr_pct=float(idle_cash_lending_apr_pct) if idle_cash_lending_apr_pct is not None else 5.79,
    )
    cfg = hp.Hip3PaperConfig(
        max_slots=max(1, int(max_slots)),
        slot_notional_usd=max(500.0, float(slot_notional_usd)),
        allow_only_isolated=allow_only_isolated,
        entry_apr_pct=entry_apr_pct,
        max_oracle_div_bps=max_oracle_div_bps,
        exit_apr_pct=exit_apr_pct,
        hard_flip_apr_pct=hard_flip_apr_pct,
        emergency_flip_apr_pct=emergency_flip_apr_pct,
        hard_flip_confirm_ticks=hard_flip_confirm_ticks,
        ewma_exit_apr_pct=ewma_exit_apr_pct,
        max_median_oracle_div_bps=max_median_oracle_div_bps,
        oracle_div_allowlist=allowlist_tuple,
        allowed_dexes=allowed_dexes_tuple,
        min_clean_streak=max(1, int(min_clean_streak)),
        default_expected_half_life_hours=max(0.5, float(default_expected_half_life_hours)),
        min_exec_basis_bps=float(min_exec_basis_bps),
        min_half_life_to_breakeven_ratio=min_half_life_to_breakeven_ratio,
        half_life_min_samples=half_life_min_samples,
        shrink_short_half_life=shrink_short_half_life,
        payback_bleed_exit_cost_ratio=payback_bleed_exit_cost_ratio,
        oracle_div_confirm_ticks=oracle_div_confirm_ticks,
        defer_off_hours_soft_exits=defer_off_hours_soft_exits,
        exit_confirm_ticks=exit_confirm_ticks,
        min_negative_exit_ticks=min_negative_exit_ticks,
        max_payback_hours=max_payback_hours,
        min_hold_hours_before_soft_exit=min_hold_hours_before_soft_exit,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        exit_ewma_apr_threshold=ewma_exit_apr_pct,
        exit_ewma_half_life_hours=exit_ewma_half_life_hours,
        exit_review_window_hours=exit_review_window_hours,
        exit_cost_bleed_ratio=exit_cost_bleed_ratio,
        hysteresis_bleed_exit_cost_ratio=exit_cost_bleed_ratio,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.35,
        min_leg_oi_usd=min_leg_oi_usd,
        max_leg_oi_share=max_leg_oi_share,
        enable_underwater_roe_exit=enable_underwater_roe_exit,
        allow_liquid_us_overnight_entries=allow_liquid_us_overnight_entries,
        liquid_us_overnight_max_oracle_div_bps=max(0.0, float(liquid_us_overnight_max_oracle_div_bps)),
        liquid_us_overnight_min_spread_apr_pct=max(0.0, float(liquid_us_overnight_min_spread_apr_pct)),
        allow_weekend_extreme_carry_entries=allow_weekend_extreme_carry_entries,
        weekend_slot_scale=max(0.05, min(1.0, float(weekend_slot_scale))),
        weekend_max_oracle_div_bps=max(0.0, float(weekend_max_oracle_div_bps)),
        weekend_min_persistent_spread_apr_pct=max(0.0, float(weekend_min_persistent_spread_apr_pct)),
        weekend_min_persistence_hours=max(0.0, float(weekend_min_persistence_hours)),
        require_growth_mode=require_growth_mode,
        enable_lighter_rwa=enable_lighter_rwa,
        enable_variational_rwa=enable_variational_rwa,
        use_taker_fees=use_taker_fees,
        use_passive_alo=use_passive_alo,
        alo_adverse_selection_half_spread_mult=max(0.0, float(alo_adverse_selection_half_spread_mult)),
        payback_funding_only=bool(payback_funding_only),
        basis_mean_reversion_weight=basis_mean_reversion_weight,
        idle_cash_lending_apr_pct=live_tier0_apr,
        min_roe_excess_over_reserve_apr_pct=min_roe_excess_over_reserve_apr_pct,
        reserve_benchmark_apr_pct=live_reserve_bench,
        child_clip_usd=child_clip_usd,
        enable_concave_child_slicing=enable_concave_child_slicing,
        margin_buffer_share=margin_buffer_share,
        min_streak_spacing_hours=max(0.0, float(min_streak_spacing_hours)),
        min_tick_interval_ms=1_200_000, enable_uw_earnings_blackout=True, enable_uw_borrow_filter=True,
    )
    with make_client(timeout=25.0, retries=2) as client:
        res = hp.run_hip3_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            net_entry_guard=True,
            frontier_summary_path=frontier_summary,
            exit_only=exit_only,
        )

    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = hp.format_hip3_paper_markdown(res)
    tmp_md = state_dir / "report.tmp.md"
    tmp_md.write_text(md, encoding="utf-8")
    tmp_md.replace(state_dir / "report.md")

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = hp.format_hip3_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
