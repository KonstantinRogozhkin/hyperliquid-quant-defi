#!/usr/bin/env python3
"""Run one read-only Cross-DEX Paper v2 tick (Hyperliquid × Lighter × Extended with L2 & Persistence Gates)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_cross_dex_paper as cdp  # noqa: E402
from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr  # noqa: E402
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
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_cross_dex_paper", help="Append-only paper ledger directory"),
    max_slots: int = typer.Option(5, help="Max concurrent delta-neutral pairs"),
    slot_notional_usd: float = typer.Option(5_000.0, help="Notional per leg (2x = gross per pair)"),
    child_clip_usd: float = typer.Option(1_750.0, help="TWAP/Iceberg child clip (USD) for L2 slippage evaluation"),
    min_adaptive_clip_usd: float = typer.Option(1_500.0, help="Minimum adaptive child clip (USD)"),
    enable_adaptive_clip_sizing: bool = typer.Option(True, help="Step down L2 child clip when full slice exceeds slippage cap"),
    per_leg_leverage: float = typer.Option(2.0, help="Conservative per-leg leverage for ROE & margin accounting"),
    entry_apr_pct: float = typer.Option(35.0, help="Minimum persistent funding spread APR (%)"),
    exit_apr_pct: float = typer.Option(-12.0, help="Exit pair when live directional APR drops below this"),
    hard_flip_apr_pct: float = typer.Option(-25.0, help="Moderate negative funding flip threshold (%)"),
    emergency_flip_apr_pct: float = typer.Option(-50.0, help="Immediate 1-tick deep negative funding flip (%)"),
    hard_flip_confirm_ticks: int = typer.Option(3, help="Spaced ticks required for moderate negative funding exit"),
    ewma_exit_apr_pct: float = typer.Option(-3.0, help="EWMA(24h) sustained inversion exit threshold (%)"),
    exit_ewma_half_life_hours: float = typer.Option(24.0, help="EWMA half-life (hours) for exit hysteresis"),
    exit_review_window_hours: float = typer.Option(24.0, help="Forward holding-loss horizon (hours) vs exit cost"),
    exit_cost_bleed_ratio: float = typer.Option(1.0, help="Minimum holding-loss / exit-cost ratio before soft/hysteresis exit"),
    min_half_life_to_breakeven_ratio: float = typer.Option(2.5, help="Minimum Expected_Half_Life / Breakeven_Hours ratio on entry"),
    payback_bleed_exit_cost_ratio: float = typer.Option(1.0, help="Min 8h funding bleed vs exit cost before pre-payback exit"),
    min_roe_excess_over_reserve_apr_pct: float = typer.Option(4.0, help="Required Net ROE excess (%) over max(Tier-0, HLP)"),
    enable_two_tier_exit_hysteresis: bool = typer.Option(True, help="Suppress single-tick near-zero/mild negative funding exits"),
    blacklisted_pairs: str = typer.Option("XMR@lighter", help="Comma-separated blacklisted pairs or coins"),
    enforce_canonical_blacklist: bool = typer.Option(
        True,
        "--enforce-canonical-blacklist/--no-enforce-canonical-blacklist",
        help="Enforce canonical toxic/illiquid blacklist from config/instruments.yaml on entries and open exits",
    ),
    enable_maker_first_legging: bool = typer.Option(True, help="Post passive maker first leg on Lighter/Extended when taker L2 slip exceeds cap"),
    extended_maker_fee_bps: float = typer.Option(0.0, help="Extended passive maker fee (bps; 0.0 on Standard maker)"),
    paradex_fee_bps: float = typer.Option(0.0, help="Paradex taker fee (bps; 0.0 on Standard)"),
    paradex_maker_fee_bps: float = typer.Option(0.0, help="Paradex passive maker fee (bps)"),
    dydx_fee_bps: float = typer.Option(1.0, help="dYdX v4 taker fee (bps)"),
    dydx_maker_fee_bps: float = typer.Option(0.0, help="dYdX v4 passive maker fee (bps)"),
    aster_fee_bps: float = typer.Option(4.0, help="Aster DEX taker fee (bps)"),
    aster_maker_fee_bps: float = typer.Option(0.0, help="Aster DEX passive maker fee (0.0 bps)"),
    enable_dynamic_slip_payback_gate: bool = typer.Option(True, help="Allow higher L2 slip (<=16 bps) when shrunk EWMA APR recovers RT cost <=24h"),
    enable_concave_child_slicing: bool = typer.Option(True, help="Plan concave-impact TWAP child slices spaced by 2*tau_replenish (<=180s)"),
    enable_settlement_timing_overlay: bool = typer.Option(True, help="Free :00 UTC entry/soft-exit timing overlay when |HL funding| >= 40% APR"),
    exit_confirm_ticks: int = typer.Option(3, help="Consecutive low-APR ticks required before soft exit"),
    min_negative_exit_ticks: int = typer.Option(3, help="Consecutive negative-APR ticks required before exit"),
    max_breakeven_hours: float | None = typer.Option(None, help="Max round-trip payback horizon (hours); defaults to 24h maker / 36h taker"),
    min_hold_hours_before_soft_exit: float = typer.Option(24.0, help="Minimum hours held before soft APR-decay exit"),
    min_payback_hold_mult: float = typer.Option(1.5, help="Floor soft/underwater hold duration at min(72h, mult * entry_breakeven_hours)"),
    max_l2_slip_bps: float = typer.Option(5.0, help="Tight L2 combined entry slippage cap (bps)"),
    min_exec_basis_bps: float = typer.Option(-3.0, help="Minimum acceptable L2 execution basis on entry (bps)"),
    min_persistence_ticks: int = typer.Option(2, help="Consecutive ticks >= entry_apr_pct before opening pure carry"),
    enable_extended: bool = typer.Option(True, help="Include Extended perp DEX alongside Lighter"),
    enable_paradex: bool = typer.Option(True, "--enable-paradex/--no-enable-paradex", help="Include Paradex perp DEX (0 bps fee) alongside Lighter/Extended"),
    enable_dydx: bool = typer.Option(True, "--enable-dydx/--no-enable-dydx", help="Include dYdX v4 perp DEX alongside Lighter/Extended"),
    enable_aster: bool = typer.Option(True, "--enable-aster/--no-enable-aster", help="Include Aster perp DEX (0.0 bps maker) alongside Lighter/Extended"),
    enable_variational: bool = typer.Option(True, "--enable-variational/--no-enable-variational", help="Include Variational Omni OLP RFQ perp DEX (0.0 bps explicit fee)"),
    enable_grvt: bool = typer.Option(True, "--enable-grvt/--no-enable-grvt", help="Include GRVT CLOB perp DEX (-0.1 bps maker / 4.5 bps taker)"),
    max_leg_oi_share: float = typer.Option(0.025, help="Cap per-leg notional at this share of min(hl_oi, other_oi) (0 disables)"),
    enable_basis_carry_combo: bool = typer.Option(True, help="Enable H1 Basis+Carry immediate entry mode"),
    combo_min_apr_pct: float | None = typer.Option(None, help="Minimum spread APR (%) for H1 Basis+Carry combo entries (defaults to entry_apr_pct)"),
    combo_require_ewma_gate: bool = typer.Option(True, "--combo-require-ewma-gate/--no-combo-require-ewma-gate", help="Require EWMA spread >= combo_min_apr_pct on H1 combo entries"),
    min_streak_spacing_hours: float = typer.Option(2.0, help="Minimum spacing (hours) between persistence streak increments"),
    enable_underwater_roe_exit: bool = typer.Option(True, "--enable-underwater-roe-exit/--no-enable-underwater-roe-exit", help="Unwind pairs held >=12h whose locked ROE trails Tier-0 benchmark"),
    require_7d_hl_funding_stability: bool = typer.Option(
        True,
        "--require-7d-hl-funding-stability/--no-require-7d-hl-funding-stability",
        help="Require trailing 7d HL funding stability (disabled in prod scheduler when spread-level persistence + EWMA is active)",
    ),
    max_book_mark_divergence_bps: float = typer.Option(6.0, help="Base L2 book-mid vs mark-basis divergence cap (bps)"),
    enable_adaptive_book_mark_div: bool = typer.Option(
        True,
        "--adaptive-book-mark-div/--static-book-mark-div",
        help="Scale book_mark_div cap up to 22 bps by 25% of expected 24h carry (deducting excess into payback cost)",
    ),
    max_adaptive_book_mark_div_bps: float = typer.Option(22.0, help="Upper ceiling (bps) for adaptive book_mark_div gate"),
    min_other_oi_usd: float = typer.Option(2_000_000.0, help="Minimum OI floor on other DEX leg (USD)"),
    use_hl_maker_fee: bool = typer.Option(True, help="Price HL leg at passive ALO 1.5 bps maker fee"),
    use_passive_alo: bool = typer.Option(True, "--use-passive-alo/--no-use-passive-alo", help="Route entry and normal exit via Post-Only Maker (ALO)"),
    maker_subslot_lvr_bps: float = typer.Option(0.5, help="Sub-second adverse selection / LVR drag (bps) on passive HL maker leg"),
    idle_cash_lending_apr_pct: float = typer.Option(10.42, help="Tier-0 USDC lending sweep APR (%) on idle free cash"),
    margin_buffer_share: float = typer.Option(0.04, help="Max operational free-cash margin buffer share when positions open"),
    exit_only: bool = typer.Option(False, "--exit-only", help="Run MTM, funding accrual, and exits without opening new pairs"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    live_tier0_apr, _, live_reserve_bench = resolve_live_reserve_benchmark_apr(
        state_dir.parent,
        default_tier0_apr_pct=idle_cash_lending_apr_pct,
    )
    cfg = cdp.CrossDexPaperConfig(
        max_slots=max_slots,
        slot_notional_usd=slot_notional_usd,
        child_clip_usd=child_clip_usd,
        min_adaptive_clip_usd=min_adaptive_clip_usd,
        enable_adaptive_clip_sizing=enable_adaptive_clip_sizing,
        per_leg_leverage=per_leg_leverage,
        entry_apr_pct=entry_apr_pct,
        exit_apr_pct=exit_apr_pct,
        hard_flip_apr_pct=hard_flip_apr_pct,
        emergency_flip_apr_pct=emergency_flip_apr_pct,
        hard_flip_confirm_ticks=hard_flip_confirm_ticks,
        ewma_exit_apr_pct=ewma_exit_apr_pct,
        min_half_life_to_breakeven_ratio=min_half_life_to_breakeven_ratio,
        payback_bleed_exit_cost_ratio=payback_bleed_exit_cost_ratio,
        exit_confirm_ticks=exit_confirm_ticks,
        min_negative_exit_ticks=min_negative_exit_ticks,
        max_breakeven_hours=max_breakeven_hours,
        min_hold_hours_before_soft_exit=min_hold_hours_before_soft_exit,
        min_payback_hold_mult=max(0.0, float(min_payback_hold_mult)),
        enable_two_tier_exit_hysteresis=enable_two_tier_exit_hysteresis,
        hysteresis_min_neg_hours=5,
        exit_ewma_apr_threshold=ewma_exit_apr_pct,
        exit_ewma_half_life_hours=exit_ewma_half_life_hours,
        exit_review_window_hours=exit_review_window_hours,
        exit_cost_bleed_ratio=exit_cost_bleed_ratio,
        hysteresis_bleed_exit_cost_ratio=exit_cost_bleed_ratio,
        min_roe_excess_over_reserve_apr_pct=min_roe_excess_over_reserve_apr_pct,
        reserve_benchmark_apr_pct=live_reserve_bench,
        blacklisted_pairs=tuple(p.strip() for p in blacklisted_pairs.split(",") if p.strip()),
        enforce_canonical_blacklist=enforce_canonical_blacklist,
        enable_maker_first_legging=enable_maker_first_legging,
        extended_maker_fee_bps=extended_maker_fee_bps,
        paradex_fee_bps=paradex_fee_bps,
        paradex_maker_fee_bps=paradex_maker_fee_bps,
        dydx_fee_bps=dydx_fee_bps,
        dydx_maker_fee_bps=dydx_maker_fee_bps,
        aster_fee_bps=aster_fee_bps,
        aster_maker_fee_bps=aster_maker_fee_bps,
        enable_dynamic_slip_payback_gate=enable_dynamic_slip_payback_gate,
        enable_concave_child_slicing=enable_concave_child_slicing,
        enable_settlement_timing_overlay=enable_settlement_timing_overlay,
        max_l2_slip_bps=max_l2_slip_bps,
        min_exec_basis_bps=min_exec_basis_bps,
        min_persistence_ticks=min_persistence_ticks,
        enable_extended=enable_extended,
        enable_paradex=enable_paradex,
        enable_dydx=enable_dydx,
        enable_aster=enable_aster,
        enable_variational=enable_variational,
        enable_grvt=enable_grvt,
        max_leg_oi_share=max(0.0, float(max_leg_oi_share)),
        enable_basis_carry_combo=enable_basis_carry_combo,
        combo_min_apr_pct=float(combo_min_apr_pct) if combo_min_apr_pct is not None else float(entry_apr_pct),
        combo_require_ewma_gate=combo_require_ewma_gate,
        enable_underwater_roe_exit=enable_underwater_roe_exit,
        require_7d_hl_funding_stability=require_7d_hl_funding_stability,
        max_book_mark_divergence_bps=max_book_mark_divergence_bps,
        enable_adaptive_book_mark_div=enable_adaptive_book_mark_div,
        max_adaptive_book_mark_div_bps=max_adaptive_book_mark_div_bps,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.35,
        min_other_oi_usd=min_other_oi_usd,
        use_hl_maker_fee=use_hl_maker_fee,
        use_passive_alo=use_passive_alo,
        maker_subslot_lvr_bps=maker_subslot_lvr_bps,
        idle_cash_lending_apr_pct=live_tier0_apr,
        margin_buffer_share=margin_buffer_share,
        min_streak_spacing_hours=min_streak_spacing_hours,
        min_tick_interval_ms=1_200_000,
    )
    with httpx.Client(timeout=20.0) as client:
        res = cdp.run_cross_dex_paper_tick(client, state_dir=state_dir, cfg=cfg, exit_only=exit_only)

    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = cdp.format_cross_dex_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich = cdp.format_cross_dex_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
