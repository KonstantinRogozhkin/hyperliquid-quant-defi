"""Micro-alpha paper sleeve configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.common.env import micro_alpha_adaptive_l2_clip


NAV_GUARD_CONFIRM_MS = 3_600_000


# Executions (not resting ALO orders or cancels) that mark the sleeve as recently active for Autopilot.
FILL_ACTIONS = frozenset({"FILL", "CLOSE", "SETTLEMENT_OPEN", "SETTLEMENT_CLOSE"})


HOURS_PER_YEAR = 8_760.0


@dataclass(frozen=True, slots=True)
class MicroAlphaPaperConfig:
    starting_capital_usd: float = 25_000.0
    max_slots: int = 6
    settlement_slot_notional_usd: float = 4_000.0
    bounce_slot_notional_usd: float = 3_500.0
    settlement_min_oi_usd: float = 10_000_000.0
    settlement_min_capture_5m_bps: float = 5.0
    settlement_liquid_1m_coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "kPEPE", "HYPE")
    settlement_entry_lead_sec: int = 45
    settlement_max_hold_minutes: float = 0.0
    min_tick_interval_ms: int = 0
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = 4.5
    h2_min_wall_usd: float = 25_000_000.0
    h2_max_wall_dist_pct: float = 3.0
    h2_min_asymmetry_ratio: float = 1.5
    h2_bounce_offset_min_pct: float = 1.5
    h2_bounce_offset_max_pct: float = 3.5
    h2_default_offset_pct: float = 2.0
    h2_take_profit_bps: float = 45.0
    h2_stop_loss_bps: float = 35.0
    h2_max_hold_hours: float = 12.0
    max_tick_nav_jump_pct: float = 8.0
    settlement_min_capture_1m_bps: float = 0.0
    settlement_post_hour_max_minutes: float = 0.0
    settlement_min_post_hour_close_minutes: float = 0.0
    enforce_settlement_entry_window: bool = False
    settlement_entry_window_start_sec: int = 54 * 60
    settlement_entry_window_end_sec: int = 59 * 60 + 45
    allow_long_negative_funding: bool = False
    settlement_min_abs_apr_pct: float = 0.0
    settlement_min_pos_apr_pct: float = 0.0  # > 0 sets an asymmetric lower floor for positive funding (short-perp) entries
    settlement_short_positive_funding_only: bool = False  # True blocks negative-expectancy LONG-negative-funding :00 trades
    h2_bounce_enabled: bool = True  # False disables placing new H2 bounce resting orders while still managing legacy orders
    settlement_use_maker_alo: bool = True
    settlement_beta_hedge: bool = False
    settlement_hedge_coin: str = "BTC"
    settlement_default_beta: float = 1.0
    settlement_blocked_coins: tuple[str, ...] = ()
    settlement_margin_ratio: float = 0.25
    bounce_margin_ratio: float | None = None
    min_free_cash_share: float = 0.05
    settlement_enable_residual_vol_sizing: bool = False
    settlement_target_residual_vol_18m_bps: float = 35.0
    settlement_min_vol_scale: float = 0.25
    settlement_max_vol_scale: float = 1.0
    settlement_min_snr: float = 0.0  # > 0 requires selected_cap_bps / residual_vol_18m_bps >= threshold
    settlement_fail_closed_missing_residual_vol: bool = False
    max_funding_age_minutes: float = 75.0
    max_snapshot_age_hours: float = 6.0
    idle_cash_lending_apr_pct: float = 0.0
    reserve_sweep_enabled: bool | None = None
    use_live_reserve_benchmark: bool = True
    margin_buffer_share: float = 0.10
    settlement_tier2_min_oi_usd: float = 0.0  # > 0 enables Tier-2 mid-cap OI band (e.g. $5M..$10M) at reduced size & stricter SNR
    settlement_tier2_slot_scale: float = 0.45
    settlement_tier2_min_snr: float = 0.18
    settlement_tier2_max_spread_bps: float = 10.0
    # Universal economic EV spread gate across BOTH Tier-1 & Tier-2 (enabled in prod CLI/scheduler)
    enable_economic_spread_gate: bool = False
    settlement_max_spread_bps: float = 25.0
    settlement_spread_ev_mult: float = 2.0
    settlement_wide_spread_scale_bps: float = 10.0
    settlement_wide_spread_slot_scale: float = 0.50
    fail_closed_missing_bbo_spread: bool = True
    settlement_maker_l1_queue_slip_fraction: float = 0.50  # Passive ALO queue/adverse-selection slip share of verified L1 BBO spread
    settlement_maker_impact_fallback_scale: float = 0.25  # Scale $50k-$100k impactPxs fallback down for <=$6k ALO clips when L1 BBO unavailable
    # Lever 8: Maker ALO 1.5-2.0 bps RT cost model, net-positive funding hurdle, dynamic SL, ex-outlier Sharpe
    settlement_alo_rt_cost_bps: float = 0.0  # > 0 overrides 2*maker_fee_bps for :00 settlement ALO (e.g. 1.75 bps RT)
    settlement_min_net_funding_bps: float = 0.0  # > 0 requires |funding_hourly_bps| >= total_rt_cost_bps + hurdle
    settlement_stop_loss_bps: float = 0.0
    settlement_stop_loss_rvol_mult: float = 2.0
    losing_coin_cooldown_hours: float = 4.0  # Per-coin cooldown (hours) after a losing :00 settlement close
    # Wave-13 opt-in clip-scaled OI gate: lower floor to $1.5M, cap notional <= 0.25% OI, enforce <= 5 bps BBO/L2 slip
    enable_oi_scaled_clip_gate: bool = False
    settlement_oi_scaled_min_oi_usd: float = 1_500_000.0
    settlement_max_clip_oi_share: float = 0.0025
    settlement_oi_scaled_max_slippage_bps: float = 5.0
    # Hypothesis #4: Opt-in adaptive L2 clip sizing when full clip exceeds L2 slippage cap
    enable_adaptive_l2_clip: bool | None = None
    min_adaptive_clip_scale: float = 0.25
    min_adaptive_clip_usd: float = 100.0

    @property
    def effective_settlement_rt_cost_bps(self) -> float:
        """Return effective round-trip maker cost (bps) for :00 settlement measurement and accounting."""
        if self.settlement_alo_rt_cost_bps > 0.0:
            return float(self.settlement_alo_rt_cost_bps)
        return 2.0 * float(self.maker_fee_bps)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _adaptive_l2_clip_env_enabled() -> bool:
    return micro_alpha_adaptive_l2_clip()
