"""Read-only Multi-Venue CEX x DEX Paper Tracker: Hyperliquid x {OKX, Bybit, Binance}.

Zero API keys, zero live orders. Modeled on Neutral Trade's Velox *Delta Neutral Arbitrage*
book: low-leverage dual-leg funding & basis arbitrage across Hyperliquid and major CEX linear
perps with a strict <= 25% single-CEX-venue concentration cap, L2 depth VWAP entry checks,
persistence gating, and Bounded NAV Sanity Guard.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from hl_quant import cex_perp_public
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.alpha.carry.cex_dex.models import ALL_CEX_VENUES as ALL_CEX_VENUES
from hl_quant.alpha.carry.cex_dex.models import CEX_VENUES as CEX_VENUES
from hl_quant.alpha.carry.cex_dex.models import DEFAULT_TOXIC_BLACKLIST as DEFAULT_TOXIC_BLACKLIST
from hl_quant.alpha.carry.cex_dex.models import EXIT_PROFILE as EXIT_PROFILE
from hl_quant.alpha.carry.cex_dex.models import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.alpha.carry.cex_dex.models import VENUE_DISPLAY as VENUE_DISPLAY
from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig as CexDexPaperConfig
from hl_quant.alpha.carry.cex_dex.models import _f as _f
from hl_quant.alpha.carry.cex_dex.spreads import _count_discrete_settlements as _count_discrete_settlements
from hl_quant.alpha.carry.cex_dex.spreads import _hours_to_upcoming_cex_settlement as _hours_to_upcoming_cex_settlement
from hl_quant.alpha.carry.cex_dex.spreads import _rotation_excess_carry_usd as _rotation_excess_carry_usd
from hl_quant.alpha.carry.cex_dex.spreads import estimate_carry_half_life_hours as estimate_carry_half_life_hours
from hl_quant.alpha.carry.cex_dex.spreads import hours_to_next_cex_settlement as hours_to_next_cex_settlement
from hl_quant.apps.cex_dex.closing import enforce_venue_limits
from hl_quant.apps.cex_dex.context import PairTick
from hl_quant.apps.cex_dex.entries import allocate_pairs
from hl_quant.apps.cex_dex.exits import evaluate_exits
from hl_quant.apps.cex_dex.funding import _fetch_cex_settled_funding_events as _fetch_cex_settled_funding_events
from hl_quant.apps.cex_dex.funding import _fetch_hl_settled_funding_events as _fetch_hl_settled_funding_events
from hl_quant.apps.cex_dex.funding import _HttpxVenueGetAdapter as _HttpxVenueGetAdapter
from hl_quant.apps.cex_dex.funding import _resolve_discrete_coupon_sum as _resolve_discrete_coupon_sum
from hl_quant.apps.cex_dex.history import update_spreads
from hl_quant.apps.cex_dex.market import _bus_enabled as _bus_enabled
from hl_quant.apps.cex_dex.market import _fetch_live_fx_env_enabled as _fetch_live_fx_env_enabled
from hl_quant.apps.cex_dex.market import fetch_hyperliquid_quotes_with_bus as fetch_hyperliquid_quotes_with_bus
from hl_quant.apps.cex_dex.market import load_hyperliquid_quotes_from_bus as load_hyperliquid_quotes_from_bus
from hl_quant.apps.cex_dex.market import load_pair_market, rank_candidates
from hl_quant.apps.cex_dex.settlement import settle_tick
from hl_quant.apps.cex_dex.state import _compute_30d_leverage_stats as _compute_30d_leverage_stats
from hl_quant.apps.cex_dex.state import _expired_ttl_blacklist_symbols as _expired_ttl_blacklist_symbols
from hl_quant.apps.cex_dex.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.cex_dex.state import _resolve_canonical_blacklist as _resolve_canonical_blacklist
from hl_quant.apps.cex_dex.state import (
    _resolve_soft_persistence_tier0_roe_floor_pct as _resolve_soft_persistence_tier0_roe_floor_pct,
)
from hl_quant.apps.cex_dex.state import _sanitize_cex_dex_position as _sanitize_cex_dex_position
from hl_quant.apps.cex_dex.state import _sanitize_streak_val as _sanitize_streak_val
from hl_quant.apps.cex_dex.state import _soft_persistence_env_enabled as _soft_persistence_env_enabled
from hl_quant.apps.cex_dex.valuation import mark_pairs
from hl_quant.common import as_int, make_client
from hl_quant.data.fx_usdt_usdc import UsdtUsdcFxQuote, fetch_usdt_usdc_fx_rate
from hl_quant.storage.paper_ledger import serialized_tick

# Keep the venue adapter available to existing callers of the public module.
cex = cex_perp_public
_DEFAULT_CONFIG = CexDexPaperConfig()


@serialized_tick
def run_cex_dex_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: CexDexPaperConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    cex_quotes_by_venue: dict[str, dict[str, cds.DexMarketQuote]] | None = None,
    book_fetcher: Any = None,
    settled_funding_fetcher: Any = None,
    exit_only: bool = False,
    usdt_usdc_fx: UsdtUsdcFxQuote | float | None = None,
    fetch_live_fx: bool = False,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    """Run one idempotent CEX x DEX paper tick across Hyperliquid x {OKX, Bybit, Binance}."""
    eff_soft_persist_enabled = (
        bool(enable_soft_persistence_entry)
        if enable_soft_persistence_entry is not None
        else (
            bool(cfg.enable_soft_persistence_entry)
            if cfg.enable_soft_persistence_entry is not None
            else _soft_persistence_env_enabled()
        )
    )
    eff_soft_persist_scale = max(
        0.05,
        min(
            1.0,
            float(
                soft_persistence_starter_scale
                if soft_persistence_starter_scale is not None
                else cfg.soft_persistence_starter_scale
            ),
        ),
    )
    eff_soft_persist_hurdle_mult = max(
        1.0,
        float(
            soft_persistence_hurdle_mult
            if soft_persistence_hurdle_mult is not None
            else cfg.soft_persistence_hurdle_mult
        ),
    )
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    snap_path = state_dir / "snapshot.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if exit_only:
        same_prev_hour = prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
    elif int(cfg.min_tick_interval_ms) > 0:
        min_iv = int(cfg.min_tick_interval_ms)
        same_prev_hour = prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms - prev_ms) < min_iv)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < min_iv)
        )
    else:
        same_prev_hour = prev_ms > 0 and (
            ts_ms <= prev_ms or (ts_ms // 3_600_000) == (prev_ms // 3_600_000) or (ts_ms - prev_ms) < 60_000
        )
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (
                ts_ms <= last_clamped_ms
                or (ts_ms // 3_600_000) == (last_clamped_ms // 3_600_000)
                or (ts_ms - last_clamped_ms) < 60_000
            )
        )
    if same_prev_hour or same_clamped_hour:
        return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}

    bus_hl_map: dict[str, cds.DexMarketQuote] | None = None
    if hl_quotes is None:
        bus_hl_map = load_hyperliquid_quotes_from_bus(
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (state_dir.parent if _bus_enabled() else None),
            now_ms=ts_ms,
        )

    own_client = client is None and (
        (hl_quotes is None and bus_hl_map is None) or cex_quotes_by_venue is None or book_fetcher is None
    )
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    try:
        tick = PairTick(
            state_dir=state_dir,
            state=state,
            ts_ms=ts_ms,
            prev_ms=prev_ms,
            prev_risk_ms=prev_risk_ms,
            obs_utc=obs_utc,
            cfg=cfg,
            ticks_path=ticks_path,
            snap_path=snap_path,
            exit_only=exit_only,
            eff_soft_persist_enabled=eff_soft_persist_enabled,
            eff_soft_persist_hurdle_mult=eff_soft_persist_hurdle_mult,
            eff_soft_persist_scale=eff_soft_persist_scale,
        )
        market = load_pair_market(
            http_client=http_client,
            hl_quotes=hl_quotes,
            cex_quotes_by_venue=cex_quotes_by_venue,
            book_fetcher=book_fetcher,
            usdt_usdc_fx=usdt_usdc_fx,
            fetch_live_fx=fetch_live_fx,
            compute_passive_execution_quote=mm.compute_passive_execution_quote,
            tick=tick,
            bus_hl_map=bus_hl_map,
            fx_fetch=fetch_usdt_usdc_fx_rate,
        )
        candidates = rank_candidates(tick=tick, market=market)
        book = mark_pairs(settled_funding_fetcher=settled_funding_fetcher, tick=tick, market=market)
        evaluate_exits(tick=tick, market=market, book=book)
        enforce_venue_limits(tick=tick, market=market, book=book)
        history = update_spreads(candidates=candidates, tick=tick, book=book)
        allocate_pairs(candidates=candidates, tick=tick, market=market, book=book, history=history)
        return settle_tick(candidates=candidates, tick=tick, market=market, book=book, history=history)
    finally:
        if own_client and http_client is not None:
            http_client.close()
