"""State handed between the phases of one micro-alpha paper tick (formerly locals of one function)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.hl_liquidation_and_funding_alpha import LiquidationAndFundingAlphaSnapshot


class Flow(Enum):
    """Outcome of one loop step: go on, skip the item (``continue``) or end the loop (``break``)."""

    NEXT = "next"
    SKIP = "skip"
    STOP = "stop"


@dataclass(slots=True)
class MicroAlphaTick:
    """Variables shared by the phases of one tick (formerly locals of ``run_micro_alpha_paper_tick``).

    The first group is set before the phases run; the rest is bound by the phase that
    computes it (``None`` until then)."""

    cfg: MicroAlphaPaperConfig
    eff_adaptive_l2_enabled: bool
    eff_min_adaptive_scale: float
    eff_min_adaptive_usd: float
    entries_halted: bool
    exit_only: bool
    live_bbo_source_by_coin: dict[str, str] | None
    live_bbo_spread_bps: dict[str, float] | None
    live_betas: dict[str, float] | None
    live_candle_ranges: dict[str, tuple[float, float]] | None
    live_funding_hourly_bps: dict[str, float] | None
    live_funding_micro_rows: list[dict[str, Any]] | None
    live_impact_spread_bps: dict[str, float] | None
    live_l2_books_u: dict[str, Any]
    live_marks: dict[str, float] | None
    live_oi_usd: dict[str, float] | None
    live_residual_vol_18m_bps: dict[str, float] | None
    onchain_snapshot_path: Path | None
    prev_ms: int
    settled_funding_hourly_bps: dict[str, float] | None
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None
    snapshot_path: Path | None
    state: dict[str, Any]
    state_dir: Path
    ts_ms: int

    blocked_coins: Any = None
    bounce_closed: Any = None
    bounce_opened: Any = None
    can_open_settlement: Any = None
    candle_range_by_coin: Any = None
    closed_returns_backup: Any = None
    closed_returns_bps: Any = None
    closed_this_tick: Any = None
    # ``:00`` trades closed by this tick, as arguments of ``finalize_closed_position_timeline``.
    closed_timelines: list[dict[str, Any]] = field(default_factory=list)
    closed_unhedged_betas: Any = None
    cluster_by_coin: Any = None
    clusters: Any = None
    coin_loss_cooldowns: Any = None
    coin_loss_cooldowns_backup: Any = None
    dt_hours: Any = None
    eff_max_hold_min: Any = None
    eff_min_free_cash_share: Any = None
    eff_post_hour_max_min: Any = None
    eff_settlement_maker_one_way_bps: Any = None
    entry_funding_bps_by_coin: Any = None
    entry_window_ok: Any = None
    fresh_snapshot: Any = None
    funding_micro: Any = None
    has_live_funding: Any = None
    has_live_marks: Any = None
    has_live_micro_rows: Any = None
    has_open: Any = None
    last_idle_ms: Any = None
    liquid_1m_coins: Any = None
    live_bbo_map: Any = None
    live_bbo_source_map: Any = None
    live_betas_u: Any = None
    live_funding_map: Any = None
    live_impact_map: Any = None
    live_mark_coins: Any = None
    live_micro_coins: Any = None
    live_oi_map: Any = None
    live_rvol_u: Any = None
    mark_by_coin: Any = None
    micro_by_coin: Any = None
    min_post_close_min: Any = None
    nav_guard_pending: int | None = None
    nav_guard_pending_ret: float | None = None
    nav_guard_reason: Any = None
    nav_guard_triggered: Any = None
    opened_lag_open: Any = None
    positions: Any = None
    positions_backup: Any = None
    prev_equity_start: Any = None
    prev_snap_obs_ms: Any = None
    prev_swept: Any = None
    qual_micro: list[tuple[Any, ...]] = field(default_factory=list)
    reserve_apr_pct: Any = None
    reserve_sweep_enabled: Any = None
    sec_in_hour: Any = None
    seen_settlement_set: Any = None
    seen_settlements: Any = None
    seen_settlements_backup: Any = None
    settle_hour_ms: Any = None
    settled_funding_map: Any = None
    settlement_backup: Any = None
    settlement_opened: Any = None
    settlement_positions: Any = None
    settlement_trades: Any = None
    snap_funding_bps_by_coin: Any = None
    snap_obs_ms: Any = None
    snapshot_obs_fresh: Any = None
    target_ev_open_str: Any = None
    tick_bounce_pnl_usd: Any = None
    tick_costs_usd: Any = None
    tick_funding_usd: Any = None
    tick_hedge_pnl_usd: Any = None
    tick_reserve_yield_usd: Any = None
    tick_settlement_capture_usd: Any = None
    tick_settlement_price_pnl_usd: Any = None
    trade_rows: Any = None
    win_start_sec: Any = None


@dataclass(slots=True)
class SettlementExit:
    """One open ``:00`` settlement trade on its way out: values its steps share (formerly loop-body locals)."""

    avg_unhedged_beta_usd: Any = None
    beta_val: Any = None
    close_net_pnl: Any = None
    crossed_settlement: Any = None
    elapsed_min: Any = None
    exit_fee: Any = None
    exit_horizon_min: Any = None
    exit_px: Any = None
    final_rt_net_pnl: Any = None
    funding_usd: Any = None
    h_coin: Any = None
    h_ntl: Any = None
    hedge_funding_usd: Any = None
    hedge_pnl: Any = None
    is_hedged: Any = None
    live_exit_px: Any = None
    min_after_hour: Any = None
    notional: Any = None
    opened_lag: Any = None
    opened_ms: Any = None
    opened_snap: Any = None
    post_hour_expired: Any = None
    price_pnl: Any = None
    primary_funding_usd: Any = None
    rt_cost_usd: Any = None
    settlement_capture_usd: Any = None
    side: Any = None
    stop_loss_detail: Any = None
    stop_loss_triggered: Any = None
    target_ev_str: Any = None
    timed_out: Any = None


@dataclass(slots=True)
class SettlementCandidate:
    """One funding row checked for a ``:00`` entry: values its gates share (formerly loop-body locals)."""

    coin: Any = None
    eff_fund_apr_pct: Any = None
    eff_fund_bps: Any = None
    eff_oi_usd: Any = None
    eff_rt_cost_bps: Any = None
    eff_side: Any = None
    exit_horizon_min: Any = None
    is_tier2_oi: Any = None
    l2_levels: Any = None
    l2_slip_gate_active: Any = None
    live_fund_delta_bps: Any = None
    selected_cap: Any = None
    tier_slot_scale: Any = None
    total_rt_fee_chk: Any = None


@dataclass(slots=True)
class SettlementEntry:
    """One screened coin on its way into the book: values its steps share (formerly loop-body locals)."""

    adaptive_clip_override: float | None = None
    adaptive_clip_scale: Any = None
    adaptive_l2_resized: Any = None
    beta_hedged: Any = None
    beta_val_open: Any = None
    coin: Any = None
    dedup_key: Any = None
    eff_fund_apr_pct: Any = None
    eff_fund_bps: Any = None
    entry_fee: Any = None
    entry_l2_slip_bps: float | None = None
    entry_px: Any = None
    exit_horizon_min: Any = None
    hedge_coin: Any = None
    hedge_entry_px: Any = None
    hedge_fund_bps_open: Any = None
    hedge_notional: Any = None
    notional: Any = None
    pos_margin_locked: Any = None
    r: Any = None
    rvol_18m: Any = None
    selected_cap: Any = None
    side: Any = None
    snr_val: Any = None
    tier_slot_scale: Any = None
    unhedged_beta_open: Any = None
    use_maker: Any = None
    vol_scale: Any = None
