#!/usr/bin/env python3
"""Run one read-only Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce) tick."""

from __future__ import annotations

from pathlib import Path
import sys

import httpx  # noqa: F401 - re-exported: tests swap ``<cli>.httpx.Client``
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The tick, its live inputs and the report live in ``hl_quant.apps.micro_alpha``; this script is their CLI. The
# former helpers are re-exported; to stub one use ``tests.micro_alpha_patching.patch_micro_alpha``.
from hl_quant import hl_micro_alpha_paper as mapaper  # noqa: E402
from hl_quant import hl_spot_perp_arb as sparb  # noqa: E402, F401
from hl_quant.apps.micro_alpha.cli_tick import run_cli_tick  # noqa: E402
from hl_quant.apps.micro_alpha.live_inputs import (  # noqa: E402, F401
    _API_NAMES,
    _extract_l1_bbo_spread_bps_from_l2_book,
    _extract_snapshot_coins,
    _fetch_candle_returns,
    _fetch_live_betas,
    _fetch_live_hl_market_context,
    _fetch_live_hl_marks_and_funding,
    _fetch_live_settlement_micro_rows,
    _fetch_resting_bounce_candle_ranges,
    _fetch_settled_funding_bps_for_open_positions,
    _load_bus_l1_bbo_spreads,
    _resolve_live_l1_bbo_spreads,
)
from hl_quant.common.dotenv import load_dotenv as _load_dotenv  # noqa: E402
from hl_quant.common.http import make_client  # noqa: E402, F401

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_micro_alpha_paper", help="Append-only paper ledger directory"),
    snapshot_path: Path | None = typer.Option(None, help="Optional hl_liq_funding/latest.json or snapshot.json path"),
    max_slots: int = typer.Option(6, help="Max concurrent H2 bounce orders / settlement slots"),
    settlement_slot_notional_usd: float = typer.Option(4_000.0, help="Per-slot notional USD for :00 settlement capture"),
    settlement_min_oi_usd: float = typer.Option(10_000_000.0, help="Min OI ($) for :00 settlement capture"),
    settlement_min_capture_1m_bps: float = typer.Option(0.0, help="Min 1m net capture (bps) for :00 settlement"),
    settlement_min_capture_5m_bps: float = typer.Option(1.0, help="Min 5m net capture (bps) for :00 settlement"),
    settlement_min_abs_apr_pct: float = typer.Option(50.0, help="Min |funding APR| (%) for Maker ALO pre-settlement capture"),
    settlement_min_pos_apr_pct: float = typer.Option(0.0, help="Asymmetric lower min positive funding APR (%) for short-perp :00 capture (0 = use settlement_min_abs_apr_pct)"),
    settlement_use_maker_alo: bool = typer.Option(True, "--maker-alo/--taker", help="Use Maker ALO limit entry assumption for :00 settlement"),
    h2_min_wall_usd: float = typer.Option(25_000_000.0, help="Min liquidation wall ($) within max distance of mark"),
    h2_max_wall_dist_pct: float = typer.Option(5.0, help="Max liquidation wall distance (% of mark) for H2 bounce"),
    onchain_snapshot_path: Path | None = typer.Option(None, help="Optional hl_onchain_events/latest_snapshot.json path for fresh 15m H2 walls"),
    settlement_max_hold_minutes: float = typer.Option(25.0, help="Hard timeout (<=30m) for :00 settlement holds (:56:30 -> :15:00)"),
    settlement_post_hour_max_minutes: float = typer.Option(20.0, help="Max post-:00 minutes (10-20m) allowed before mandatory settlement exit"),
    settlement_min_post_hour_close_minutes: float = typer.Option(10.0, help="Min post-:00 minutes before auto-closing :00 settlement position"),
    min_tick_interval_ms: int = typer.Option(120_000, help="Minimum sub-hourly spacing (ms) between :56:30 entry and :15:00 exit ticks"),
    enforce_settlement_entry_window: bool = typer.Option(True, "--enforce-entry-window/--no-enforce-entry-window", help="Restrict :00 settlement opens strictly to pre-settlement UTC :54:00..:59:45"),
    settlement_beta_hedge: bool = typer.Option(True, "--beta-hedge/--no-beta-hedge", help="Hedge :00 settlement directional beta via BTC/ETH perp (fail-closed)"),
    settlement_enable_residual_vol_sizing: bool = typer.Option(
        True,
        "--residual-vol-sizing/--no-residual-vol-sizing",
        help="Scale :00 settlement notional inversely to 18m hedged residual volatility vs BTC/ETH",
    ),
    settlement_target_residual_vol_18m_bps: float = typer.Option(
        35.0,
        help="Target 18m hedged residual volatility (bps) receiving 1.0x settlement slot size",
    ),
    settlement_min_vol_scale: float = typer.Option(0.25, help="Lower clamp for inverse residual-vol settlement sizing"),
    settlement_max_vol_scale: float = typer.Option(1.0, help="Upper clamp for inverse residual-vol settlement sizing"),
    settlement_min_snr: float = typer.Option(
        0.15,
        help="Minimum SNR (expected_net_capture_bps / residual_vol_18m_bps) required to open :00 settlement",
    ),
    settlement_fail_closed_missing_residual_vol: bool = typer.Option(
        True,
        "--fail-closed-missing-rvol/--allow-missing-rvol",
        help="Reject :00 settlement entries lacking 24h empirical residual volatility when SNR gate is active",
    ),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Override Tier-0 USDC reserve sweep APR (%) on idle cash (None = resolve live benchmark)"),
    reserve_sweep_enabled: bool = typer.Option(True, "--reserve-sweep/--no-reserve-sweep", help="Sweep unallocated cash into Tier-0 reserve yield every tick"),
    margin_buffer_share: float = typer.Option(0.04, help="Operational hot-cash margin buffer share retained before Tier-0 sweep"),
    settlement_tier2_min_oi_usd: float = typer.Option(5_000_000.0, help="Tier-2 mid-cap OI floor ($) sized at reduced slot scale & stricter SNR"),
    settlement_tier2_slot_scale: float = typer.Option(0.45, help="Slot notional scale for Tier-2 ($5M-$10M OI) settlement trades"),
    settlement_tier2_min_snr: float = typer.Option(0.18, help="Minimum SNR required for Tier-2 mid-cap settlement trades"),
    settlement_tier2_max_spread_bps: float = typer.Option(10.0, help="Max impact/BBO spread (bps) for Tier-2 mid-cap settlement trades"),
    enable_oi_scaled_clip_gate: bool = typer.Option(
        False,
        "--oi-scaled-clip-gate/--no-oi-scaled-clip-gate",
        help="Opt-in: lower :00 settlement OI floor to $1.5M, cap clip <= 0.25% OI, and enforce BBO/L2 slip <= 5 bps",
    ),
    enable_adaptive_l2_clip: bool = typer.Option(
        True,
        "--adaptive-l2-clip/--no-adaptive-l2-clip",
        help="Dynamically scale :00 settlement clip to max notional under 5.0 bps L2 VWAP slippage",
    ),
    min_adaptive_clip_usd: float = typer.Option(
        500.0,
        help="Minimum USD notional floor ($500) for adaptive L2 clip downsizing",
    ),
    min_adaptive_clip_scale: float = typer.Option(
        0.08,
        help="Minimum fraction of full slot clip for adaptive L2 downsizing",
    ),
    settlement_oi_scaled_min_oi_usd: float = typer.Option(1_500_000.0, help="Min OI ($) when clip-scaled OI gate is enabled"),
    settlement_max_clip_oi_share: float = typer.Option(0.0025, help="Max clip notional as share of coin OI when clip-scaled OI gate is enabled"),
    settlement_oi_scaled_max_slippage_bps: float = typer.Option(5.0, help="Max BBO/L2 slippage (bps) when clip-scaled OI gate is enabled"),
    enable_economic_spread_gate: bool = typer.Option(
        True,
        "--economic-spread-gate/--no-economic-spread-gate",
        help="Enforce universal BBO/impact spread cap & EV hurdle (|funding| >= mult*(spread + RT cost)) on both Tier-1 and Tier-2",
    ),
    settlement_max_spread_bps: float = typer.Option(25.0, help="Hard upper BBO/impact spread cap (bps) under universal economic spread gate"),
    settlement_spread_ev_mult: float = typer.Option(2.0, help="Required |hourly funding| / (spread + RT cost) EV multiple under economic spread gate"),
    settlement_wide_spread_scale_bps: float = typer.Option(10.0, help="Scale slot size when live spread exceeds N bps"),
    settlement_wide_spread_slot_scale: float = typer.Option(0.50, help="Slot scale factor for wide-spread (10..25 bps) entries"),
    enable_live_settlement_scan: bool = typer.Option(True, "--live-settlement-scan/--no-live-settlement-scan", help="Run causal live hourly :00 settlement microstructure scan on top HyperCore coins during pre-settlement window"),
    settlement_alo_rt_cost_bps: float = typer.Option(0.0, help="Maker ALO round-trip cost bps (e.g. 1.75)"),
    settlement_min_net_funding_bps: float = typer.Option(0.0, help="Min net funding bps above RT cost for :00 settlement"),
    settlement_stop_loss_rvol_mult: float = typer.Option(0.0, help="Dynamic stop-loss multiplier on 18m residual vol"),
    losing_coin_cooldown_hours: float = typer.Option(
        4.0,
        "--losing-coin-cooldown-hours",
        help="Per-coin cooldown (hours) after a losing :00 settlement close",
    ),
    settlement_short_positive_funding_only: bool = typer.Option(
        False,
        "--settlement-short-positive-funding-only/--allow-negative-funding-settlement",
        help="Restrict :00 settlement entries strictly to SHORT on positive funding (eliminates negative-expectancy LONG drag)",
    ),
    h2_bounce_enabled: bool = typer.Option(
        True,
        "--h2-bounce-enabled/--no-h2-bounce-enabled",
        help="Enable placing new H2 liquidation-wall passive bounce limit orders (disable to keep H2 strictly as MM shield)",
    ),
    exit_only: bool = typer.Option(False, "--exit-only", help="Manage open orders/positions without new entries"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    cfg = mapaper.MicroAlphaPaperConfig(
        max_slots=max_slots,
        settlement_slot_notional_usd=settlement_slot_notional_usd,
        settlement_min_oi_usd=settlement_min_oi_usd,
        settlement_min_capture_1m_bps=settlement_min_capture_1m_bps,
        settlement_min_capture_5m_bps=settlement_min_capture_5m_bps,
        settlement_min_abs_apr_pct=settlement_min_abs_apr_pct,
        settlement_min_pos_apr_pct=settlement_min_pos_apr_pct,
        settlement_use_maker_alo=settlement_use_maker_alo,
        settlement_max_hold_minutes=settlement_max_hold_minutes,
        settlement_post_hour_max_minutes=settlement_post_hour_max_minutes,
        settlement_min_post_hour_close_minutes=settlement_min_post_hour_close_minutes,
        min_tick_interval_ms=min_tick_interval_ms,
        enforce_settlement_entry_window=enforce_settlement_entry_window,
        settlement_beta_hedge=settlement_beta_hedge,
        settlement_enable_residual_vol_sizing=settlement_enable_residual_vol_sizing,
        settlement_target_residual_vol_18m_bps=settlement_target_residual_vol_18m_bps,
        settlement_min_vol_scale=settlement_min_vol_scale,
        settlement_max_vol_scale=settlement_max_vol_scale,
        settlement_min_snr=settlement_min_snr,
        settlement_fail_closed_missing_residual_vol=settlement_fail_closed_missing_residual_vol,
        h2_min_wall_usd=h2_min_wall_usd,
        h2_max_wall_dist_pct=h2_max_wall_dist_pct,
        reserve_sweep_enabled=reserve_sweep_enabled,
        margin_buffer_share=margin_buffer_share,
        settlement_tier2_min_oi_usd=settlement_tier2_min_oi_usd,
        settlement_tier2_slot_scale=settlement_tier2_slot_scale,
        settlement_tier2_min_snr=settlement_tier2_min_snr,
        settlement_tier2_max_spread_bps=settlement_tier2_max_spread_bps,
        enable_oi_scaled_clip_gate=enable_oi_scaled_clip_gate,
        enable_adaptive_l2_clip=enable_adaptive_l2_clip,
        min_adaptive_clip_usd=min_adaptive_clip_usd,
        min_adaptive_clip_scale=min_adaptive_clip_scale,
        settlement_oi_scaled_min_oi_usd=settlement_oi_scaled_min_oi_usd,
        settlement_max_clip_oi_share=settlement_max_clip_oi_share,
        settlement_oi_scaled_max_slippage_bps=settlement_oi_scaled_max_slippage_bps,
        enable_economic_spread_gate=enable_economic_spread_gate,
        settlement_max_spread_bps=settlement_max_spread_bps,
        settlement_spread_ev_mult=settlement_spread_ev_mult,
        settlement_wide_spread_scale_bps=settlement_wide_spread_scale_bps,
        settlement_wide_spread_slot_scale=settlement_wide_spread_slot_scale,
        settlement_alo_rt_cost_bps=settlement_alo_rt_cost_bps,
        settlement_min_net_funding_bps=settlement_min_net_funding_bps,
        settlement_stop_loss_rvol_mult=settlement_stop_loss_rvol_mult,
        losing_coin_cooldown_hours=losing_coin_cooldown_hours,
        settlement_short_positive_funding_only=settlement_short_positive_funding_only,
        h2_bounce_enabled=h2_bounce_enabled,
    )
    run_cli_tick(
        cfg,
        state_dir=state_dir,
        idle_cash_lending_apr_pct=idle_cash_lending_apr_pct,
        snapshot_path=snapshot_path,
        onchain_snapshot_path=onchain_snapshot_path,
        enable_live_settlement_scan=enable_live_settlement_scan,
        exit_only=exit_only,
        report_path=report_path,
        telegram=telegram,
        env_file=ROOT / ".env",
    )


if __name__ == "__main__":
    app()
