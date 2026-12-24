from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.common.env import env_bool, market_data_bus_enabled
from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.cex_dex.models import CEX_VENUES
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.margin_tiers import CexMarginTiers
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float
from hl_quant.data.fx_usdt_usdc import (
    USDT_QUOTED_CEX_VENUES,
    UsdtUsdcFxQuote,
    normalize_cex_l2_book_to_usdc,
    normalize_usdt_price_to_usdc,
    resolve_usdt_per_usdc,
)
from hl_quant.data.market_data_bus import extract_mids_and_ctxs_from_bus, load_fresh_bus_snapshot
from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote


def _bus_enabled() -> bool:
    return market_data_bus_enabled()


def _fetch_live_fx_env_enabled() -> bool:
    return env_bool("HL_FETCH_LIVE_USDT_USDC_FX")


def load_hyperliquid_quotes_from_bus(
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote] | None:
    """Try building Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot (or ``None``)."""
    if bus_snapshot is None and bus_data_root is None and not _bus_enabled():
        return None
    snap = bus_snapshot
    if snap is None:
        snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
        if snap is None and bus_data_root is not None and _bus_enabled():
            snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
    if snap is None:
        return None
    mids, ctxs = extract_mids_and_ctxs_from_bus(snap)
    ref_sec = int((now_ms / 1000.0) if now_ms is not None else time.time())
    next_funding_ms = ((ref_sec // 3600) + 1) * 3_600_000
    out: dict[str, cds.DexMarketQuote] = {}
    for raw_coin, ctx in ctxs.items():
        mark = as_float(ctx.get("mark_px"), as_float(mids.get(raw_coin)))
        funding_raw = ctx.get("funding_rate_h", ctx.get("funding"))
        oi_raw = ctx.get("oi_usd")
        vol_raw = ctx.get("day_vol_usd")
        if mark <= 0 or funding_raw is None or oi_raw is None or vol_raw is None:
            continue
        oi_usd = as_float(oi_raw)
        day_vol_usd = as_float(vol_raw)
        if oi_usd <= 0 or day_vol_usd <= 0:
            continue
        rate_h = as_float(funding_raw)
        coin = cds._normalize_coin(raw_coin)
        oracle_px = as_float(ctx.get("oracle_px"))
        spread_raw = ctx.get("spread_bps")
        out[coin] = cds.DexMarketQuote(
            dex="hyperliquid",
            coin=coin,
            raw_symbol=raw_coin,
            mark_px=mark,
            funding_rate_h=rate_h,
            funding_apr_pct=rate_h * cds.HOURS_PER_YEAR * 100.0,
            day_vol_usd=day_vol_usd,
            oi_usd=oi_usd,
            spread_bps=as_float(spread_raw) if spread_raw is not None else None,
            oracle_px=oracle_px if oracle_px > 0 else None,
            funding_interval_h=1.0,
            next_funding_ms=next_funding_ms,
            max_leverage=int(as_float(ctx.get("max_leverage"))) or None,
        )
    return out or None


def fetch_hyperliquid_quotes_with_bus(
    client: httpx.Client | None,
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Read Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot, falling back to REST."""
    from_bus = load_hyperliquid_quotes_from_bus(
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
        max_age_s=max_age_s,
        now_ms=now_ms,
    )
    if from_bus is not None:
        return from_bus
    assert client is not None
    return cds.fetch_hyperliquid_quotes(client)


def fetch_binance_open_interest_usd(client: httpx.Client, quote: cds.DexMarketQuote) -> float:
    """USD open interest of one Binance perp; ``0.0`` when it could not be read."""
    try:
        resp = client.get(f"{cex.BINANCE_FAPI}/fapi/v1/openInterest", params={"symbol": quote.raw_symbol}, timeout=1.5)
        resp.raise_for_status()
        return round(max(0.0, as_float(resp.json().get("openInterest"))) * quote.mark_px, 2)
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        note_degraded(__name__, "binance.open_interest", exc)
        return 0.0


def rank_candidates(*, tick: PairTick, market: PairMarket) -> list[dict[str, Any]]:
    # Build candidate pairs per coin across all CEX venues
    candidates: list[dict[str, Any]] = []
    for coin, hl_q in market.hl_map.items():
        if hl_q.day_vol_usd < tick.cfg.min_day_vol_usd:
            continue
        for v in market.active_cex_venues:
            cq = (market.cex_maps.get(v) or {}).get(coin)
            if cq is None or cq.day_vol_usd < tick.cfg.min_day_vol_usd:
                continue
            if not (
                math.isfinite(hl_q.mark_px)
                and hl_q.mark_px > 0.0
                and math.isfinite(cq.mark_px)
                and cq.mark_px > 0.0
                and math.isfinite(hl_q.funding_apr_pct)
                and math.isfinite(cq.funding_apr_pct)
            ):
                continue
            cex_mark_usdc = market.normalize_price(v, cq.mark_px)
            # Global cross-venue mark-price parity guard (kills 120x ticker collisions like Bybit PURRUSDT)
            if not cds.is_mark_price_parity_ok(hl_q.mark_px, cex_mark_usdc):
                continue
            # Reject unverified funding interval symbols (e.g. MEXC unverified collectCycle)
            if getattr(cq, "interval_verified", True) is False:
                continue
            # Long CEX, Short HL when HL funding > CEX funding; else Short CEX, Long HL
            diff_apr = hl_q.funding_apr_pct - cq.funding_apr_pct
            short_hl = diff_apr >= 0.0
            hl_sign = -1.0 if short_hl else 1.0
            spread_apr = abs(diff_apr)
            row = {
                "coin": coin,
                "cex_venue": v,
                "cex_raw_symbol": cq.raw_symbol,
                "hl_sign": hl_sign,
                "short_hl": short_hl,
                "direction": f"Long {v.upper()} / Short HL" if short_hl else f"Short {v.upper()} / Long HL",
                "hl_apr_pct": round(hl_q.funding_apr_pct, 2),
                "cex_apr_pct": round(cq.funding_apr_pct, 2),
                "spread_apr_pct": round(spread_apr, 2),
                "hl_mark_px": hl_q.mark_px,
                "cex_mark_px": cex_mark_usdc,
                "usdt_usdc_fx_rate": round(market.fx_quote.usdt_per_usdc, 6),
                "fx_peg_deviation_bps": round(market.fx_quote.peg_deviation_bps, 4),
                "hl_vol_usd": hl_q.day_vol_usd,
                "cex_vol_usd": cq.day_vol_usd,
                "other_oi_usd": float(getattr(cq, "oi_usd", 0.0) or 0.0),
                "cex_funding_interval_hours": float(
                    getattr(cq, "funding_interval_h", None) or getattr(cq, "funding_interval_hours", None) or 8.0
                ),
                "cex_next_funding_ms": int(getattr(cq, "next_funding_ms", 0) or 0),
            }
            candidates.append(row)

    candidates.sort(key=lambda r: -r["spread_apr_pct"])
    return candidates


def load_pair_market(
    *,
    http_client: httpx.Client | None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None,
    cex_quotes_by_venue: dict[str, dict[str, cds.DexMarketQuote]] | None,
    book_fetcher: Callable[..., object] | None,
    usdt_usdc_fx: UsdtUsdcFxQuote | float | None,
    fetch_live_fx: bool,
    compute_passive_execution_quote: Callable[..., PassiveLegExecutionQuote],
    tick: PairTick,
    bus_hl_map: dict[str, cds.DexMarketQuote] | None,
    fx_fetch: Callable[..., UsdtUsdcFxQuote],
) -> PairMarket:
    if hl_quotes is not None:
        hl_map = dict(hl_quotes)
    elif bus_hl_map is not None:
        hl_map = bus_hl_map
    else:
        assert http_client is not None
        hl_map = cds.fetch_hyperliquid_quotes(http_client)

    active_cex_venues: tuple[str, ...] = (
        tuple(dict.fromkeys(str(v).strip().lower() for v in tick.cfg.enabled_cex_venues if str(v).strip()))
        or CEX_VENUES
    )
    held_venues: set[str] = {
        str(p.get("cex_venue") or "").strip().lower()
        for p in (tick.state.get("positions") or {}).values()
        if isinstance(p, dict) and str(p.get("cex_venue") or "").strip()
    }
    fetch_venues = tuple(dict.fromkeys((*active_cex_venues, *sorted(held_venues))))

    if cex_quotes_by_venue is None:
        assert http_client is not None
        held_okx_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "okx"
        ]
        held_gate_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "gate"
        ]
        held_bitget_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "bitget"
        ]
        held_mexc_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "mexc"
        ]
        held_kraken_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "kraken_futures"
        ]
        held_deribit_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "deribit_usdc"
        ]
        held_phemex_coins = [
            c
            for c, p in (tick.state.get("positions") or {}).items()
            if isinstance(p, dict) and str(p.get("cex_venue") or "") == "phemex"
        ]
        hl_prio_oi_coins = [
            c
            for c, hq in sorted(
                hl_map.items(),
                key=lambda kv: -abs(float(getattr(kv[1], "funding_apr_pct", 0.0) or 0.0)),
            )[:15]
            if abs(float(getattr(hq, "funding_apr_pct", 0.0) or 0.0)) >= 18.0
        ]

        def _fetch_binance_quotes(c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
            try:
                return cex.fetch_binance_live_quotes(c, oi_priority_coins=hl_prio_oi_coins)
            except TypeError:
                return cex.fetch_binance_live_quotes(c)

        def _fetch_mexc_quotes(c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
            try:
                return cex.fetch_mexc_live_quotes(
                    c,
                    coins=hl_map.keys(),
                    held_coins=held_mexc_coins,
                    hl_coins=hl_map.keys(),
                    cache_path=tick.state_dir.parent / "mexc_funding_cycle_cache.json",
                    require_verified_interval=True,
                )
            except TypeError:
                return cex.fetch_mexc_live_quotes(c, coins=hl_map.keys(), held_coins=held_mexc_coins)

        venue_fetchers: dict[str, Any] = {
            "binance": _fetch_binance_quotes,
            "bybit": cex.fetch_bybit_live_quotes,
            "okx": lambda c: cex.fetch_okx_live_quotes(c, coins=hl_map.keys(), held_coins=held_okx_coins),
            "gate": lambda c: cex.fetch_gate_live_quotes(c, coins=hl_map.keys(), held_coins=held_gate_coins),
            "bitget": lambda c: cex.fetch_bitget_live_quotes(c, coins=hl_map.keys(), held_coins=held_bitget_coins),
            "mexc": _fetch_mexc_quotes,
            "kraken_futures": lambda c: cex.fetch_kraken_futures_live_quotes(
                c, coins=hl_map.keys(), held_coins=held_kraken_coins
            ),
            "deribit_usdc": lambda c: cex.fetch_deribit_usdc_live_quotes(
                c, coins=hl_map.keys(), held_coins=held_deribit_coins
            ),
            "phemex": lambda c: cex.fetch_phemex_live_quotes(c, coins=hl_map.keys(), held_coins=held_phemex_coins),
        }
        cex_maps: dict[str, dict[str, cds.DexMarketQuote]] = {}
        valid_fetch_venues = list(dict.fromkeys(v for v in fetch_venues if v in venue_fetchers))
        use_parallel_fetch = len(valid_fetch_venues) > 1 and isinstance(
            getattr(http_client, "_transport", None), httpx.HTTPTransport
        )
        if use_parallel_fetch:

            def _fetch_one_venue(venue_name: str) -> tuple[str, dict[str, cds.DexMarketQuote]]:
                fn_v = venue_fetchers[venue_name]
                try:
                    with make_client(timeout=httpx.Timeout(12.0, connect=5.0), retries=2) as thread_client:
                        return venue_name, fn_v(thread_client)
                except Exception:
                    return venue_name, {}

            with ThreadPoolExecutor(max_workers=min(6, len(valid_fetch_venues))) as pool:
                fut_map = {v: pool.submit(_fetch_one_venue, v) for v in valid_fetch_venues}
                for v in valid_fetch_venues:
                    try:
                        # Per-request socket timeouts (12s read / 5s connect) bound stalled venues
                        # without prematurely discarding valid multi-request fallbacks (e.g. OKX).
                        _, v_quotes = fut_map[v].result()
                        cex_maps[v] = v_quotes
                    except Exception:
                        cex_maps[v] = {}
        else:
            for v in valid_fetch_venues:
                fn = venue_fetchers[v]
                try:
                    cex_maps[v] = fn(http_client)
                except Exception:
                    cex_maps[v] = {}
    else:
        cex_maps = {str(k).lower(): dict(v) for k, v in cex_quotes_by_venue.items()}

    okx_ct_vals: dict[str, float] | None = None

    def _default_book(
        venue: str, coin_or_sym: str, coin: str = ""
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        nonlocal okx_ct_vals
        assert http_client is not None
        if venue == "hyperliquid":
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_or_sym)
        ct_val: float | None = None
        if venue == "okx":
            if okx_ct_vals is None:
                okx_ct_vals = cex.fetch_okx_swap_ct_vals(http_client)
            ct_val = okx_ct_vals.get(coin_or_sym)
        return cex.fetch_cex_l2_book(http_client, venue, coin_or_sym, hl_coin=coin or None, ct_val=ct_val)

    get_book = book_fetcher or _default_book

    def split_book(raw_book: Any) -> tuple[Any, Any]:
        if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
            return raw_book[0], raw_book[1]
        return [], []

    if isinstance(usdt_usdc_fx, UsdtUsdcFxQuote):
        fx_quote = usdt_usdc_fx
    elif usdt_usdc_fx is not None:
        fx_rate_val = resolve_usdt_per_usdc(usdt_usdc_fx)
        fx_quote = UsdtUsdcFxQuote(
            usdt_per_usdc=round(fx_rate_val, 8),
            usdc_per_usdt=round(1.0 / fx_rate_val, 8),
            peg_deviation_bps=round((fx_rate_val - 1.0) * 1e4, 4),
            sources={"override": round(fx_rate_val, 8)},
            is_fallback=False,
            ts_ms=tick.ts_ms,
        )
    elif fetch_live_fx or _fetch_live_fx_env_enabled() or (hl_quotes is None and cex_quotes_by_venue is None):
        try:
            fx_quote = fx_fetch(client=http_client, now_ms=tick.ts_ms)
        except Exception:
            fx_quote = UsdtUsdcFxQuote(
                usdt_per_usdc=1.0,
                usdc_per_usdt=1.0,
                peg_deviation_bps=0.0,
                sources={},
                is_fallback=True,
                ts_ms=tick.ts_ms,
            )
    else:
        fx_quote = UsdtUsdcFxQuote(
            usdt_per_usdc=1.0,
            usdc_per_usdt=1.0,
            peg_deviation_bps=0.0,
            sources={},
            is_fallback=True,
            ts_ms=tick.ts_ms,
        )

    def normalize_price(venue: str, raw_px: float) -> float:
        if str(venue or "").strip().lower() in USDT_QUOTED_CEX_VENUES and abs(fx_quote.usdt_per_usdc - 1.0) > 1e-12:
            return normalize_usdt_price_to_usdc(raw_px, fx_quote)
        return raw_px

    def normalize_book(venue: str, bids_l: Any, asks_l: Any) -> tuple[Any, Any]:
        if str(venue or "").strip().lower() in USDT_QUOTED_CEX_VENUES and abs(fx_quote.usdt_per_usdc - 1.0) > 1e-12:
            return normalize_cex_l2_book_to_usdc(bids_l, asks_l, fx_quote)
        return bids_l, asks_l

    return PairMarket(
        http_client=http_client,
        hl_quotes=hl_quotes,
        active_cex_venues=active_cex_venues,
        hl_map=hl_map,
        cex_maps=cex_maps,
        get_book=get_book,
        normalize_price=normalize_price,
        normalize_book=normalize_book,
        split_book=split_book,
        compute_passive_execution_quote=compute_passive_execution_quote,
        fx_quote=fx_quote,
        # Injected quotes mean a replay: it reads the cached tiers but asks no venue.
        margin_tiers=CexMarginTiers(
            http_client if cex_quotes_by_venue is None else None,
            tick.state_dir / "margin_tiers.json",
            now_ms=tick.ts_ms,
        ),
    )
