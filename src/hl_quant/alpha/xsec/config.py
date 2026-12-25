from __future__ import annotations

import math
from dataclasses import dataclass, fields
from datetime import datetime, timezone

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 300_000
MS_PER_HOUR = 3_600_000
# How long a held leg keeps its size and its place in the EMA while its live row or its price or funding
# history does not arrive. A constant, not a config field: a new field would change every config hash and restart the books.
DATA_GAP_HOLD_HOURS = 12.0
DEFAULT_XSEC_CACHE_FRESH_TTL_MS = 600_000
DEFAULT_XS_BLACKLISTED_COINS: tuple[str, ...] = (
    "WLFI",
    "TRUMP",
    "FARTCOIN",
    "PUMP",
    "MELANIA",
    "LIT",
)


def _fmt_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _fmt_iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _int_safe(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(f) if math.isfinite(f) else default


@dataclass(frozen=True, slots=True)
class XSecAlphaConfig:
    """Configuration for the HyperCore Ultra-Liquid Cross-Sectional Alpha Paper Sleeve."""

    starting_capital_usd: float = 50_000.0
    target_gross_leverage: float = 1.5  # 0.75x long + 0.75x short on unified HyperCore cross-margin
    max_gross_leverage: float = 2.0
    per_leg_margin_leverage: float = 3.0  # locks gross_notional / 3.0 margin; rest swept to Tier-0
    min_oi_usd: float = 10_000_000.0
    min_day_vol_usd: float = 10_000_000.0
    max_impact_spread_bps: float = 12.0
    min_active_coins: int = 8
    max_single_coin_weight: float = 0.15  # max |notional| / equity per coin (before gross cap)
    max_effective_coin_weight: float = 0.12  # hardened NAV cap on >=15-coin live baskets & liquidity-scaled tier
    max_coin_daily_vol_risk_pct: float = 0.015  # max 24h daily 1-sigma vol risk per coin (|w| * vol_24h <= 1.5% NAV)
    max_coin_oi_share: float = 0.01  # never exceed 1% of coin OI
    max_coin_adv_share: float = 0.002  # never exceed 0.2% of 24h ADV
    liquidity_cap_oi_usd: float = 20_000_000.0  # full-weight OI floor ($20M) for liquidity-scaled cap
    liquidity_cap_day_vol_usd: float = 20_000_000.0  # full-weight 24h ADV floor ($20M) for liquidity-scaled cap
    rebalance_interval_hours: float = 12.0  # 12h sweet spot: Sh 4.19 Tr / 3.08 OOS / 3.85 1h-lag
    signal_lookback_hours: int = 24
    beta_lookback_hours: int = 168
    vol_lookback_hours: int = 72
    rev_weight: float = 0.80
    funding_shock_weight: float = 0.10
    premium_disloc_weight: float = 0.10
    us_session_weight: float = 0.0  # > 0 adds 14d US-session (13-21 UTC) BTC-residual momentum
    vol_surge_weight: float = 0.0  # > 0 adds log(MA_short(vol_usd) / MA_long(vol_usd)) high-volume premium
    us_session_lookback_hours: int = 336
    us_session_start_utc: int = 13
    us_session_end_utc: int = 21
    vol_surge_short_hours: int = 12
    vol_surge_long_hours: int = 168
    clv_pressure_weight: float = 0.0  # > 0 adds 14d unweighted mean Close Location Value ((2C-H-L)/(H-L))
    clv_lookback_hours: int = 336
    nfrc_weight: float = 0.0  # > 0 adds 30d Spot-vs-Perp Funding Decoupling -corr(r_resid_8h, fund_8h)
    nfrc_horizon_hours: int = 8
    nfrc_lookback_hours: int = 720
    var_ratio_weight: float = 0.0  # > 0 adds 14d multi-horizon Lo-MacKinlay variance ratio on BTC-residual returns
    var_ratio_lookback_hours: int = 336
    var_ratio_horizons: tuple[int, ...] = (4, 8)
    use_rank_normalization: bool = False  # Optional [-1, +1] cross-sectional rank normalization for outlier resilience
    weight_ema_alpha: float = 0.45
    rebalance_deadband_frac: float = 0.025  # skip coin delta < 2.5% of equity unless exiting
    relative_no_trade_buffer_frac: float = 0.25  # skip same-side resize < 25% of leg size
    max_post_deadband_net_delta_frac: float = 0.0075  # re-center skipped/overweight legs if |net_delta|/eq > 0.75%
    max_post_deadband_net_beta: float = 0.05  # re-center BTC-beta residual if |net_beta| > 0.05
    drift_recenter_net_delta_frac: float = 0.025  # inter-rebalance MTM drift trigger (well below 5% INV-08 limit)
    exit_impact_spread_mult: float = (
        1.75  # entry/exit spread hysteresis so transient widening doesn't force-close open legs
    )
    min_position_notional_usd: float = 250.0
    min_rebalance_notional_usd: float = (
        50.0  # suppress dust same-side resize deltas < $50 unless closing/flipping or required for neutrality
    )
    per_coin_stop_loss_bps: float = 1200.0  # hard ceiling: close a coin once BTC-residual MTM loss breaches -1200 bps; the vol-scaled stop can only tighten it
    per_coin_stop_cooldown_hours: float = 6.0  # cooldown before re-entering a coin closed by per-coin stop-loss
    # Stale-loser time stop: once a leg has been held >= stale_loser_hours, its hard stop tightens to
    # stale_loser_stop_bps (it can only tighten per_coin_stop_loss_bps, never loosen it). Legs that keep
    # bleeding for days (ZEC -1318 USD after 144h on 2026-12-11) are cut near -600 bps instead of -1200 bps.
    # stale_loser_hours <= 0 or stale_loser_stop_bps <= 0 disables it.
    stale_loser_hours: float = 48.0
    stale_loser_stop_bps: float = 600.0
    use_vol_scaled_soft_trim: bool = (
        True  # Vol-scaled 50% soft trim at -soft_trim_sigma*sigma and full stop at -hard_stop_sigma*sigma
    )
    soft_trim_sigma: float = (
        3.0  # Horizon volatility multiple triggering 50% soft trim (PARTIAL_CLOSE / per_coin_soft_trim)
    )
    hard_stop_sigma: float = 4.5  # Horizon volatility multiple triggering 100% hard stop-loss (per_coin_stop_loss)
    soft_trim_fraction: float = 0.50  # Fraction of leg trimmed on soft-trim breach
    soft_trim_min_bps: float = 350.0  # Sensible lower floor (bps) for vol-scaled soft trim
    soft_trim_max_bps: float = 1600.0  # Sensible upper cap (bps) for vol-scaled soft trim
    hard_stop_min_bps: float = 500.0  # Sensible lower floor (bps) for vol-scaled hard stop
    hard_stop_max_bps: float = (
        2400.0  # Upper cap (bps) for vol-scaled hard stop (per_coin_stop_loss_bps still binds first)
    )
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = 4.5
    min_slippage_bps: float = 1.5
    use_maker_alo: bool = True
    btc_beta_neutralize: bool = True
    # Short-leg asymmetry controls (all opt-in, default off -> byte-identical legacy sizing):
    alt_index_neutralize: bool = False  # add sum(w * gamma_alt) = 0: neutral to the BTC-residual equal-weight alt index
    vol_parity_legs: bool = False  # add sum(w * sigma) = 0: long and short legs carry equal sum(|w| * sigma)
    max_short_coin_vol_24h_daily: float = 0.0  # > 0 forbids new short weight on coins whose 24h daily sigma exceeds it
    enable_dvol_spike_guard: bool = False  # Opt-in defensive Deribit BTC DVOL spike cut (validated for xs_session_vol)
    dvol_spike_level: float = 65.0  # Static DVOL fallback cap when 24h baseline is missing
    dvol_spike_24h_ratio: float = 1.15  # Relative 24h spike trigger (dvol_24h_ratio > 1.15) when 24h baseline available
    dvol_spike_ratio_min_level: float = (
        48.0  # Absolute DVOL floor for 24h ratio trigger (avoids calm 30->34 false cuts)
    )
    dvol_extreme_panic_level: float = (
        95.0  # Extreme panic absolute ceiling that always fires even with stable 24h ratio
    )
    use_relative_dvol_guard: bool = True  # Use relative 24h ratio when baseline present; fallback to static cap if missing or > dvol_extreme_panic_level
    dvol_spike_gross_scale: float = 0.40
    min_tick_interval_ms: int = 600_000  # 10m idempotency guard
    max_tick_nav_jump_pct: float = 8.0
    dd_half_leverage_pct: float = 8.0
    dd_halt_entries_pct: float = 12.0
    idle_cash_lending_apr_pct: float | None = None
    margin_buffer_share: float = 0.05
    blacklisted_coins: tuple[str, ...] = DEFAULT_XS_BLACKLISTED_COINS
    min_expected_edge_to_cost_ratio: float = 0.0
    use_rl_alpha_ensemble: bool = False  # Opt-in verified 4-champion multi-family orthogonal neutral alpha ensemble
    use_promoted_alpha_pool: bool = False  # Opt-in daily-replenished sandboxed promoted neutral alpha pool
    promoted_alpha_registry_dir: str | None = None
    rl_ensemble_lookback_hours: int = 408  # 17d lookback so 336h funding-factor & beta windows warm up cleanly
    enable_realistic_alo_fill_model: bool = (
        False  # Model <100% passive ALO fill rate + adverse-selection / missed-fill penalty
    )
    strategy_id: str = "xsec_alpha_paper"

    def __post_init__(self) -> None:
        if self.blacklisted_coins is None:
            object.__setattr__(self, "blacklisted_coins", DEFAULT_XS_BLACKLISTED_COINS)

    @property
    def base_fee_bps(self) -> float:
        return self.maker_fee_bps if self.use_maker_alo else self.taker_fee_bps


@dataclass(frozen=True, slots=True)
class SelectivePAPConfig(XSecAlphaConfig):
    """Isolate the paper experiment without changing existing config hashes."""

    minor_rotation_edge_cost_ratio: float = 1.0


@dataclass(frozen=True, slots=True)
class LinearEmaXSecConfig(XSecAlphaConfig):
    """Carry the target EMA as a plain linear average of the fresh books, outside the projection.

    The default EMA feeds its own projected output back in. When most coins sit at their caps, the
    rescale to full gross undoes nearly the whole EMA step, so old signs stay for weeks and the book
    depends on its start date. A separate type keeps existing config hashes unchanged.
    """

    linear_target_ema: bool = True


def with_linear_ema(cfg: XSecAlphaConfig) -> LinearEmaXSecConfig:
    if type(cfg) not in (XSecAlphaConfig, LinearEmaXSecConfig):
        raise TypeError(f"with_linear_ema would drop the extra fields of {type(cfg).__name__}")
    return LinearEmaXSecConfig(**{f.name: getattr(cfg, f.name) for f in fields(XSecAlphaConfig)})


def default_rl_alpha_ensemble_config() -> XSecAlphaConfig:
    """Live-calibrated config upgrading ``xsec_alpha_paper`` to the 4-champion neutral alpha ensemble."""
    return XSecAlphaConfig(
        target_gross_leverage=1.8,
        min_oi_usd=5_000_000.0,
        min_day_vol_usd=5_000_000.0,
        max_impact_spread_bps=15.0,
        rebalance_interval_hours=6.0,
        weight_ema_alpha=0.55,
        margin_buffer_share=0.02,
        per_coin_stop_loss_bps=1200.0,
        per_coin_stop_cooldown_hours=4.0,
        use_rl_alpha_ensemble=True,
        rl_ensemble_lookback_hours=408,
        strategy_id="xsec_alpha_paper",
    )
