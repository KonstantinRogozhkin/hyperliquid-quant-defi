"""Configuration, venue margin specs, and constants for the Counter-NMR Hedge System."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hl_quant.common.env import data_dir, data_root

ALL_ASSETS: tuple[str, ...] = ("NMR", "BTC", "ETH", "SOL")
MAJOR_ASSETS: tuple[str, ...] = ("BTC", "ETH", "SOL")
HEDGE_MODES: tuple[str, ...] = (
    "none",
    "static",
    "squeeze_graduated",
    "funding_gated_proxy",
    "funding_gated_reserve",
)
BEAR_CTA_MODES: tuple[str, ...] = ("none", "structural_crisis", "legacy_v4_audit")
BEAR_CTA_VENUES: tuple[str, ...] = ("hyperliquid", "bybit")


@dataclass(frozen=True)
class VenueRiskSpec:
    """Verified public Tier-1 risk/lot parameters for a perpetual contract."""

    venue: str
    symbol: str
    mmr: float
    imr: float
    qty_step: float
    min_qty: float
    funding_interval_hours: int
    fee_one_way_bps: float


# Verified live against Bybit /v5/market/risk-limit & /v5/market/instruments-info on 2026-12-30.
BYBIT_RISK_SPECS: dict[str, VenueRiskSpec] = {
    "NMR": VenueRiskSpec(
        venue="bybit",
        symbol="NMRUSDT",
        mmr=0.015,
        imr=0.02,
        qty_step=0.1,
        min_qty=0.1,
        funding_interval_hours=4,
        fee_one_way_bps=5.0,
    ),
    "BTC": VenueRiskSpec(
        venue="bybit",
        symbol="BTCUSDT",
        mmr=0.0033,
        imr=0.0066,
        qty_step=0.001,
        min_qty=0.001,
        funding_interval_hours=8,
        fee_one_way_bps=5.0,
    ),
    "ETH": VenueRiskSpec(
        venue="bybit",
        symbol="ETHUSDT",
        mmr=0.0033,
        imr=0.0066,
        qty_step=0.01,
        min_qty=0.01,
        funding_interval_hours=8,
        fee_one_way_bps=5.0,
    ),
    "SOL": VenueRiskSpec(
        venue="bybit",
        symbol="SOLUSDT",
        mmr=0.005,
        imr=0.01,
        qty_step=0.1,
        min_qty=0.1,
        funding_interval_hours=8,
        fee_one_way_bps=5.0,
    ),
}

# Verified against Hyperliquid /info meta maxLeverage (MMR = 1 / (2 * maxLeverage)).
HL_RISK_SPECS: dict[str, VenueRiskSpec] = {
    "BTC": VenueRiskSpec(
        venue="hyperliquid",
        symbol="BTC",
        mmr=0.0125,
        imr=0.025,
        qty_step=0.00001,
        min_qty=0.00001,
        funding_interval_hours=1,
        fee_one_way_bps=4.5,
    ),
    "ETH": VenueRiskSpec(
        venue="hyperliquid",
        symbol="ETH",
        mmr=0.020,
        imr=0.040,
        qty_step=0.0001,
        min_qty=0.0001,
        funding_interval_hours=1,
        fee_one_way_bps=4.5,
    ),
    "SOL": VenueRiskSpec(
        venue="hyperliquid",
        symbol="SOL",
        mmr=0.025,
        imr=0.050,
        qty_step=0.01,
        min_qty=0.01,
        funding_interval_hours=1,
        fee_one_way_bps=4.5,
    ),
}


def default_nmr_hedge_cache_dir() -> Path:
    resolved_root = data_root()
    if resolved_root:
        return Path(resolved_root) / "hl_nmr_hedge"
    return Path(data_dir() or "data") / "paper" / "hl_nmr_hedge"


def risk_specs_for_venue(venue: str) -> dict[str, VenueRiskSpec]:
    if venue == "bybit":
        return BYBIT_RISK_SPECS
    if venue == "hyperliquid":
        return HL_RISK_SPECS
    raise ValueError(f"Unsupported venue: {venue!r}; expected 'bybit' or 'hyperliquid'")


@dataclass(frozen=True)
class NmrHedgeConfig:
    """Single-source-of-truth configuration shared by backtest, live advisor, and paper ledger."""

    nmr_total_tokens: float = 112.16
    nmr_staked_tokens: float = 31.20
    bybit_usdt_capital: float = 1_500.0
    hl_usdt_capital: float = 709.0
    free_cash_earn_apr: float = 0.0
    fee_rt_bps: float = 10.0

    # Layer 1: Direct NMRUSDT token-matched hedge on Bybit UTA (with optional funding-gated major proxy / reserve)
    nmr_hedge_mode: Literal[
        "none",
        "static",
        "squeeze_graduated",
        "funding_gated_proxy",
        "funding_gated_reserve",
    ] = "funding_gated_proxy"
    nmr_base_hedge_ratio: float = 0.75
    nmr_squeeze_min_ratio: float = 0.50
    nmr_squeeze_funding_apr_trigger: float = -80.0
    nmr_squeeze_ema_days: int = 20
    nmr_funding_gate_min_apr_pct: float = 0.0
    nmr_proxy_max_equity_mult: float = 0.75
    nmr_proxy_rebalance_band_usd: float = 15.0
    nmr_rebalance_band_tokens: float = 5.0
    bybit_min_squeeze_headroom_mult: float = 3.0
    bybit_min_equity_floor_usd: float = 450.0
    bybit_floor_headroom_mult: float = 2.0
    bybit_reserve_proxy_surplus_mult: float = 1.25
    bybit_max_mmr_utilization: float = 0.50
    hl_max_mmr_utilization: float = 0.50

    # Layer 2: Separate macro Bear CTA on isolated venue margin
    bear_cta_mode: Literal["none", "structural_crisis", "legacy_v4_audit"] = "structural_crisis"
    bear_cta_venue: Literal["hyperliquid", "bybit"] = "hyperliquid"
    bear_cta_max_notional_usd: float = 700.0
    bear_cta_target_vol_usd: float = 350.0
    bear_cta_ema_fast: int = 50
    bear_cta_ema_slow: int = 100
    bear_cta_ret30_thresh: float = -0.10
    bear_cta_min_breadth: int = 2
    bear_cta_atr_days: int = 14
    bear_cta_atr_trail_mult: float = 3.0

    # Layer 3: price grid on both shorts (``price_grid``). 0 steps = off.
    grid_steps: int = 0
    grid_step_log: float = 0.05
    grid_nmr_cut: float = 0.50
    grid_bear_cut: float = 1.0

    forward_gate_days: int = 30
    cache_dir: Path = Path("data/paper/hl_nmr_hedge")

    def __post_init__(self) -> None:
        if self.nmr_total_tokens < 0.0:
            raise ValueError(f"nmr_total_tokens must be >= 0, got {self.nmr_total_tokens}")
        if not (0.0 <= self.nmr_staked_tokens <= self.nmr_total_tokens):
            raise ValueError(
                f"nmr_staked_tokens ({self.nmr_staked_tokens}) must be in [0, {self.nmr_total_tokens}]"
            )
        if self.bybit_usdt_capital < 0.0 or self.hl_usdt_capital < 0.0:
            raise ValueError("Venue USDT capitals must be >= 0")
        if self.free_cash_earn_apr < 0.0:
            raise ValueError(f"free_cash_earn_apr must be >= 0, got {self.free_cash_earn_apr}")
        if self.fee_rt_bps < 0.0:
            raise ValueError(f"fee_rt_bps must be >= 0, got {self.fee_rt_bps}")
        if self.nmr_hedge_mode not in HEDGE_MODES:
            raise ValueError(f"Invalid nmr_hedge_mode: {self.nmr_hedge_mode!r}")
        if not (0.0 <= self.nmr_base_hedge_ratio <= 1.0):
            raise ValueError(f"nmr_base_hedge_ratio must be in [0, 1], got {self.nmr_base_hedge_ratio}")
        if not (0.0 <= self.nmr_squeeze_min_ratio <= self.nmr_base_hedge_ratio):
            raise ValueError("nmr_squeeze_min_ratio must be in [0, nmr_base_hedge_ratio]")
        if not (0.0 < self.nmr_proxy_max_equity_mult <= 2.0):
            raise ValueError(
                f"nmr_proxy_max_equity_mult must be in (0, 2.0], got {self.nmr_proxy_max_equity_mult}"
            )
        if self.nmr_proxy_rebalance_band_usd < 0.0:
            raise ValueError("nmr_proxy_rebalance_band_usd must be >= 0")
        if self.nmr_rebalance_band_tokens < 0.0:
            raise ValueError("nmr_rebalance_band_tokens must be >= 0")
        if self.nmr_squeeze_ema_days < 2:
            raise ValueError("nmr_squeeze_ema_days must be >= 2")
        if self.bybit_min_squeeze_headroom_mult <= 1.0:
            raise ValueError(
                f"bybit_min_squeeze_headroom_mult must be > 1.0, got {self.bybit_min_squeeze_headroom_mult}"
            )
        if self.bybit_min_equity_floor_usd < 0.0:
            raise ValueError(
                f"bybit_min_equity_floor_usd must be >= 0, got {self.bybit_min_equity_floor_usd}"
            )
        if self.bybit_floor_headroom_mult <= 1.0:
            raise ValueError(
                f"bybit_floor_headroom_mult must be > 1.0, got {self.bybit_floor_headroom_mult}"
            )
        if not (0.0 < self.bybit_reserve_proxy_surplus_mult <= 2.0):
            raise ValueError(
                f"bybit_reserve_proxy_surplus_mult must be in (0, 2.0], got {self.bybit_reserve_proxy_surplus_mult}"
            )
        if not (0.05 <= self.bybit_max_mmr_utilization < 1.0):
            raise ValueError("bybit_max_mmr_utilization must be in [0.05, 1.0)")
        if not (0.05 <= self.hl_max_mmr_utilization < 1.0):
            raise ValueError("hl_max_mmr_utilization must be in [0.05, 1.0)")
        if self.bear_cta_mode not in BEAR_CTA_MODES:
            raise ValueError(f"Invalid bear_cta_mode: {self.bear_cta_mode!r}")
        if self.bear_cta_venue not in BEAR_CTA_VENUES:
            raise ValueError(f"Invalid bear_cta_venue: {self.bear_cta_venue!r}")
        if self.bear_cta_max_notional_usd < 0.0 or self.bear_cta_target_vol_usd < 0.0:
            raise ValueError("Bear CTA notionals must be >= 0")
        if self.bear_cta_ema_fast < 5 or self.bear_cta_ema_slow <= self.bear_cta_ema_fast:
            raise ValueError("Require 5 <= bear_cta_ema_fast < bear_cta_ema_slow")
        if not (1 <= self.bear_cta_min_breadth <= len(MAJOR_ASSETS)):
            raise ValueError(
                f"bear_cta_min_breadth must be in [1, {len(MAJOR_ASSETS)}], got {self.bear_cta_min_breadth}"
            )
        if self.bear_cta_atr_days < 2:
            raise ValueError(f"bear_cta_atr_days must be >= 2, got {self.bear_cta_atr_days}")
        if self.bear_cta_atr_trail_mult < 0.0:
            raise ValueError(
                f"bear_cta_atr_trail_mult must be >= 0, got {self.bear_cta_atr_trail_mult}"
            )
        if self.grid_steps < 0 or self.grid_step_log <= 0.0:
            raise ValueError("grid_steps must be >= 0 and grid_step_log > 0")
        if not (0.0 <= self.grid_nmr_cut <= 1.0 and 0.0 <= self.grid_bear_cut <= 1.0):
            raise ValueError("grid_nmr_cut and grid_bear_cut must be in [0, 1]")
        if self.forward_gate_days < 1:
            raise ValueError("forward_gate_days must be >= 1")
