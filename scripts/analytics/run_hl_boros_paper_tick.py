#!/usr/bin/env python3
"""Run one read-only Pendle Boros YU Paper Sleeve tick."""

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

from hl_quant import hl_boros_paper as bp  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = v.strip().strip('"').strip("'")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_boros_paper", help="Append-only paper ledger directory"),
    snapshot_path: Path | None = typer.Option(None, help="Optional hl_boros/snapshot.json path"),
    max_slots: int = typer.Option(4, help="Max concurrent Boros YU positions"),
    slot_notional_usd: float = typer.Option(5_000.0, help="Notional YU face value per slot"),
    min_days_to_maturity: float = typer.Option(7.0, help="Minimum days to maturity for entry"),
    max_days_to_maturity: float = typer.Option(0.0, help="Maximum days to maturity for entry (0 = unlimited)"),
    min_spread_apr_pct: float = typer.Option(6.0, help="Minimum |fixed - floating| APR spread (percentage points)"),
    max_breakeven_ttm_ratio: float = typer.Option(0.40, help="Max breakeven_days / days_to_maturity ratio on entry"),
    hold_to_maturity: bool = typer.Option(True, "--hold-to-maturity/--no-hold-to-maturity", help="Hold locked YU until maturity settlement"),
    exit_edge_apr_pct: float = typer.Option(-2.0, help="Edge exit threshold (%) when not holding to maturity"),
    exit_confirm_ticks: int = typer.Option(3, help="Consecutive ticks below exit_edge_apr_pct when not holding to maturity"),
    exit_inversion_hysteresis_hours: float = typer.Option(12.0, help="Consecutive hours EWMA edge must stay below exit_edge_apr_pct before exit"),
    min_entry_edge_apr_pct: float = typer.Option(8.0, help="Minimum entry edge APR (%) for Boros YU lock"),
    cex_min_entry_edge_apr_pct: float | None = typer.Option(None, help="Optional minimum entry edge APR (%) override for solo CEX Short-YU markets"),
    max_payback_ttm_share: float = typer.Option(0.40, help="Max fee payback horizon as fraction of hours_to_maturity (0.40 => 2.5x RT cost)"),
    min_locked_roe_excess_over_tier0_pct: float = typer.Option(3.0, help="Minimum gross locked ROE excess (%) over live Tier-0 APR"),
    min_abs_fixed_apr_pct: float = typer.Option(1.0, help="Minimum |entry_fixed_apr| (%) for YU entry"),
    use_term_ewma_exit_reference: bool = typer.Option(True, "--use-term-ewma/--no-use-term-ewma", help="Use 72h-7d EWMA floating funding for entry/exit reference"),
    allow_spot_fallback_when_ewma_cold: bool = typer.Option(False, "--allow-spot-fallback-when-ewma-cold/--require-ewma-warmup", help="Block cold-start entries until 72h-7d EWMA funding is populated"),
    floating_ewma_tau_hours: float = typer.Option(72.0, help="EWMA decay constant (hours) for term-expected floating funding (72h = 3d)"),
    min_hold_hours_before_exit: float = typer.Option(48.0, help="Minimum hold duration (hours) before non-maturity edge inversion exit"),
    min_payback_hold_mult: float = typer.Option(1.5, help="Floor early non-maturity hold duration at min(72h, mult * min_payback_hours_at_entry)"),
    min_cum_neg_bleed_bps_for_exit: float = typer.Option(9.5, help="Minimum cumulative negative carry bleed (bps) required before inversion exit"),
    require_exit_beats_cost: bool = typer.Option(True, "--require-exit-beats-cost/--no-require-exit-beats-cost", help="Require remaining-term expected negative carry to exceed exit cost before early exit"),
    use_maker_entry_order: bool = typer.Option(True, "--use-maker-entry-order/--no-use-maker-entry-order", help="Use passive Maker limit order on Pendle Boros entry (0 bps opening fee)"),
    use_limit_exit_order: bool = typer.Option(True, "--limit-exit/--market-exit", help="Use passive limit exit on Boros book (halves Boros exit fee)"),
    enable_idle_cash_sweep: bool = typer.Option(True, "--idle-cash-sweep/--no-idle-cash-sweep", help="Accrue live Tier-0 reserve yield on unallocated Boros cash"),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Optional Tier-0 sweep APR override (%); None auto-resolves live Tier-0 APR"),
    enable_roll_down_exit: bool = typer.Option(False, "--roll-down-exit/--no-roll-down-exit", help="Harvest implied-APR mean-reversion MTM early when realized IRR is high or remaining ROE < Tier-0"),
    enable_underwater_legacy_exit: bool = typer.Option(False, "--underwater-legacy-exit/--no-underwater-legacy-exit", help="Exit underwater locked positions whose remaining ROE trails Tier-0 by more than exit cost"),
    underwater_require_nonpositive_edge: bool = typer.Option(True, "--underwater-require-nonpositive-edge/--underwater-allow-positive-sub-tier0", help="Require non-positive forward edge before early underwater exit (prevents churning positive-carry HTM locks)"),
    scale_boros_fee_by_ttm: bool = typer.Option(True, "--scale-boros-fee-by-ttm/--flat-boros-fee", help="Scale Boros YU protocol fee by TTM/365 per Pendle Boros specification"),
    include_perp_hedge_cost: bool = typer.Option(False, "--include-perp-hedge-cost/--standalone-yu-fees", help="Exclude simulated perp-hedge RT cost when running standalone Boros YU sleeve"),
    enable_ttm_margin_recycling: bool = typer.Option(True, "--ttm-margin-recycling/--no-ttm-margin-recycling", help="Scale down collateral lock as TTM decays and sweep freed margin into Tier-0"),
    use_market_margin_ratio: bool = typer.Option(True, "--use-market-margin-ratio/--fixed-margin-ratio", help="Price Boros collateral & ROE from true on-chain Boros IM formula"),
    allow_spread_markets: bool = typer.Option(False, "--allow-spread-markets/--no-allow-spread-markets", help="Allow trading cross-venue HL-Gate spread markets standalone"),
    block_cex_long_yu: bool = typer.Option(True, "--block-cex-long-yu/--allow-cex-long-yu", help="Block Long YU entries on solo CEX markets (A2-Asym: CEX Short-YU only)"),
    max_hl_slots: int = typer.Option(2, help="Max concurrent Hyperliquid Boros YU slots (0 = unlimited)"),
    max_cex_slots: int = typer.Option(2, help="Max concurrent solo CEX Short-YU slots (0 = unlimited)"),
    hype_max_slot_notional_usd: float = typer.Option(10_000.0, help="Per-slot notional cap for thin HYPE Boros markets (0 = unlimited)"),
    prefer_ewma_14d: bool = typer.Option(True, "--prefer-ewma-14d/--prefer-ewma-72h", help="Prefer 14d EWMA floating funding reference over 72h"),
    use_market_cost_model: bool = typer.Option(True, "--use-market-cost-model/--legacy-cost-model", help="Price market-specific Boros takerFee, L2 half-spread, and coin-margin hedge costs"),
    enable_settle_fee_accrual: bool = typer.Option(True, "--enable-settle-fee-accrual/--no-settle-fee-accrual", help="Deduct continuous Boros settleFeeRate (0.10%/yr single-venue, 0.20%/yr spread) in hourly accrual"),
    htm_catastrophic_stop_nav_pct: float = typer.Option(2.5, help="Catastrophic HTM loss stop as % of sleeve starting NAV (0 = disabled)"),
    child_clip_usd: float = typer.Option(0.0, "--child-clip-usd", help="Opt-in child clip size (USD) for concave impact + inter-clip decay modeling"),
    exit_only: bool = typer.Option(False, "--exit-only", help="Run MTM, funding accrual, and exits without new entries"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    cfg = bp.BorosPaperConfig(
        max_slots=max_slots,
        slot_notional_usd=slot_notional_usd,
        min_days_to_maturity=min_days_to_maturity,
        max_days_to_maturity=max_days_to_maturity,
        min_spread_apr_pct=min_spread_apr_pct,
        max_breakeven_ttm_ratio=max_breakeven_ttm_ratio,
        hold_to_maturity=hold_to_maturity,
        exit_edge_apr_pct=exit_edge_apr_pct,
        exit_confirm_ticks=exit_confirm_ticks,
        exit_inversion_hysteresis_hours=exit_inversion_hysteresis_hours,
        min_entry_edge_apr_pct=min_entry_edge_apr_pct,
        cex_min_entry_edge_apr_pct=cex_min_entry_edge_apr_pct,
        max_payback_ttm_share=max_payback_ttm_share,
        min_locked_roe_excess_over_tier0_pct=min_locked_roe_excess_over_tier0_pct,
        min_abs_fixed_apr_pct=min_abs_fixed_apr_pct,
        use_term_ewma_exit_reference=use_term_ewma_exit_reference,
        allow_spot_fallback_when_ewma_cold=allow_spot_fallback_when_ewma_cold,
        floating_ewma_tau_hours=floating_ewma_tau_hours,
        min_hold_hours_before_exit=min_hold_hours_before_exit,
        min_payback_hold_mult=max(0.0, float(min_payback_hold_mult)),
        min_cum_neg_bleed_bps_for_exit=min_cum_neg_bleed_bps_for_exit,
        require_exit_beats_cost=require_exit_beats_cost,
        use_maker_entry_order=use_maker_entry_order,
        use_limit_exit_order=use_limit_exit_order,
        enable_idle_cash_sweep=enable_idle_cash_sweep,
        idle_cash_lending_apr_pct=idle_cash_lending_apr_pct,
        enable_roll_down_exit=enable_roll_down_exit,
        enable_underwater_legacy_exit=enable_underwater_legacy_exit,
        underwater_require_nonpositive_edge=underwater_require_nonpositive_edge,
        scale_boros_fee_by_ttm=scale_boros_fee_by_ttm,
        include_perp_hedge_cost=include_perp_hedge_cost,
        enable_ttm_margin_recycling=enable_ttm_margin_recycling,
        use_market_margin_ratio=use_market_margin_ratio,
        allow_spread_markets=allow_spread_markets,
        block_cex_long_yu=block_cex_long_yu,
        max_hl_slots=max_hl_slots,
        max_cex_slots=max_cex_slots,
        hype_max_slot_notional_usd=hype_max_slot_notional_usd,
        prefer_ewma_14d=prefer_ewma_14d,
        use_market_cost_model=use_market_cost_model,
        enable_settle_fee_accrual=enable_settle_fee_accrual,
        htm_catastrophic_stop_nav_pct=htm_catastrophic_stop_nav_pct,
        child_clip_usd=max(0.0, float(child_clip_usd)),
    )
    res = bp.run_boros_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        snapshot_path=snapshot_path,
        exit_only=exit_only,
    )
    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = bp.format_boros_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials((ROOT / ".env",))
        if token and chat_id:
            try:
                rich = bp.format_boros_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
