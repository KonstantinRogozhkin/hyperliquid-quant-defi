"""Cross-DEX market data: venue quotes (bus-first Hyperliquid), settled HL funding per position."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.common.env import market_data_bus_enabled
from hl_quant import cross_dex_scanner as cds
from hl_quant import persistence_clock as pc
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.apps.cross_dex.context import VenueQuotes
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float
from hl_quant.data.market_data_bus import (
    extract_mids_and_ctxs_from_bus,
    load_fresh_bus_snapshot,
)
from hl_quant.data.ticker_order import hl_priority_coins, ticker_order


def settled_funding_by_position(
    client: Any,
    positions: dict[str, dict[str, Any]],
    symbols_of: Any,
    prev_ms: int,
    ts_ms: int,
    *,
    cap_hours: float | None = None,
    info_url: str = cds.HL_INFO_URL,
) -> dict[Any, float]:
    """Realized ``fundingHistory`` rate sums per ``(start, symbol)`` and ``symbol``.

    ``symbols_of(pos)`` yields the HL symbols to fetch for a position. Symbols missing from the
    result (no history / unsupported) fall back to the snapshot rate in the caller.
    """
    if client is None or prev_ms <= 0 or not positions:
        return {}
    from hl_quant.hl_spot_perp_arb import fetch_settled_funding_sum

    by_start: dict[int, set[str]] = {}
    for pos in positions.values():
        start = pc.position_accrual_start_ms(pos, prev_ms)
        if cap_hours is not None and cap_hours > 0:
            # Same window as the snapshot-rate fallback used for the other leg (dt_cap_h), so equal
            # legs keep cancelling after a long gap.
            start = max(start, ts_ms - int(cap_hours * 3_600_000))
        if start > 0 and (ts_ms // 3_600_000) - (start // 3_600_000) > 0:
            by_start.setdefault(start, set()).update(str(s) for s in symbols_of(pos) if s)
    out: dict[Any, float] = {}
    for start, syms in by_start.items():
        try:
            fetched = fetch_settled_funding_sum(
                client, sorted(syms), start + 1, ts_ms, info_url=info_url, max_window_hours=cap_hours
            )
            for sym, val in fetched.items():
                out[sym] = val
                out[(start, sym)] = val
        except Exception:  # noqa: BLE001 - fall back to snapshot-rate accrual
            continue
    return out


def _bus_enabled() -> bool:
    return market_data_bus_enabled()


def fetch_hyperliquid_quotes_with_bus(
    client: httpx.Client | None,
    *,
    info_url: str = cds.HL_INFO_URL,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, cds.DexMarketQuote]:
    """Read Hyperliquid perp quotes from a fresh shared MarketDataBus snapshot, falling back to REST."""
    if bus_snapshot is not None or bus_data_root is not None or _bus_enabled():
        snap = bus_snapshot
        if snap is None:
            snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
            if snap is None and bus_data_root is not None and _bus_enabled():
                snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
        if snap is not None:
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
            if out:
                return out
    assert client is not None
    return cds.fetch_hyperliquid_quotes(client, info_url=info_url)


def fetch_aster_open_interest_usd(client: httpx.Client, quote: cds.DexMarketQuote) -> float:
    """USD open interest of one Aster market; ``0.0`` when it could not be read."""
    try:
        resp = client.get(f"{cds.ASTER_FAPI}/fapi/v1/openInterest", params={"symbol": quote.raw_symbol}, timeout=1.5)
        resp.raise_for_status()
        return round(max(0.0, as_float(resp.json().get("openInterest"))) * quote.mark_px, 2)
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        note_degraded(__name__, "aster.open_interest", exc)
        return 0.0


def with_held_intervals(
    quotes: dict[str, cds.DexMarketQuote], positions: dict[str, dict[str, Any]], dex: str
) -> dict[str, cds.DexMarketQuote]:
    """``quotes`` of ``dex`` where a held pair keeps its own funding interval while the venue's is unknown.

    The settlement rate is live, but it was spread over an assumed 8h because the interval endpoint failed.
    """
    out = dict(quotes)
    for coin, pos in positions.items():
        q = out.get(coin)
        if q is None or q.interval_verified or not isinstance(pos, dict) or str(pos.get("other_dex") or "").lower() != dex:
            continue
        held_h = as_float(pos.get("other_funding_interval_hours"), 0.0)
        if held_h > 0.0 and q.funding_interval_h:
            scale = q.funding_interval_h / held_h
            out[coin] = replace(
                q,
                funding_interval_h=held_h,
                funding_rate_h=q.funding_rate_h * scale,
                funding_apr_pct=q.funding_apr_pct * scale,
            )
    return out


def load_venue_quotes(
    client: httpx.Client,
    *,
    cfg: CrossDexPaperConfig,
    state: dict[str, Any],
    state_dir: Path,
    ts_ms: int,
    hl_quotes: dict[str, cds.DexMarketQuote] | None,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None,
    extended_quotes: dict[str, cds.DexMarketQuote] | None,
    paradex_quotes: dict[str, cds.DexMarketQuote] | None,
    dydx_quotes: dict[str, cds.DexMarketQuote] | None,
    aster_quotes: dict[str, cds.DexMarketQuote] | None,
    variational_quotes: dict[str, cds.DexMarketQuote] | None,
    grvt_quotes: dict[str, cds.DexMarketQuote] | None,
    info_url: str,
    bus_snapshot: dict[str, Any] | None,
    bus_data_root: Path | None,
) -> VenueQuotes:
    """Hyperliquid quotes (bus first) plus every enabled counterparty venue; injected quotes win."""
    hl_q = (
        hl_quotes
        if hl_quotes is not None
        else fetch_hyperliquid_quotes_with_bus(
            client,
            info_url=info_url,
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (state_dir.parent if _bus_enabled() else None),
            now_ms=ts_ms,
        )
    )
    if lighter_quotes is not None:
        lt_q = lighter_quotes
    else:
        try:
            lt_q = cds.fetch_lighter_quotes(client)
        except Exception as exc:
            # Pairs with the other venues still need their marks and exits; a Lighter pair just has no quote.
            note_degraded(__name__, "lighter.quotes", exc)
            lt_q = {}
    if extended_quotes is not None:
        ext_q = extended_quotes
    elif cfg.enable_extended and lighter_quotes is None:
        try:
            ext_q = cds.fetch_extended_quotes(client)
        except Exception:
            ext_q = {}
    else:
        ext_q = {}
    if paradex_quotes is not None:
        pdx_q = paradex_quotes
    elif cfg.enable_paradex and lighter_quotes is None:
        try:
            pdx_q = cds.fetch_paradex_quotes(client)
        except Exception:
            pdx_q = {}
    else:
        pdx_q = {}
    if dydx_quotes is not None:
        dydx_q = dydx_quotes
    elif cfg.enable_dydx and lighter_quotes is None:
        try:
            dydx_q = cds.fetch_dydx_quotes(client)
        except Exception:
            dydx_q = {}
    else:
        dydx_q = {}
    if aster_quotes is not None:
        aster_q = aster_quotes
    elif cfg.enable_aster and lighter_quotes is None:
        try:
            hl_prio = hl_priority_coins(hl_q)
            try:
                aster_q = cds.fetch_aster_quotes(
                    client,
                    fetch_oi_limit=35,
                    oi_budget_sec=6.0,
                    oi_priority_coins=hl_prio,
                    hl_coins=hl_q.keys(),
                    hl_quotes=hl_q,
                )
            except TypeError:
                aster_q = cds.fetch_aster_quotes(client, oi_priority_coins=hl_prio)
        except Exception:
            aster_q = {}
    else:
        aster_q = {}
    aster_q = with_held_intervals(aster_q, state.get("positions") or {}, "aster")
    if variational_quotes is not None:
        var_q = variational_quotes
    elif cfg.enable_variational and lighter_quotes is None:
        try:
            var_q = cds.fetch_variational_quotes(client)
        except Exception:
            var_q = {}
    else:
        var_q = {}
    if grvt_quotes is not None:
        grvt_q = grvt_quotes
    elif cfg.enable_grvt and lighter_quotes is None:
        try:
            held = [
                c
                for c, p in (state.get("positions") or {}).items()
                if isinstance(p, dict) and str(p.get("other_dex") or "").lower() == "grvt"
            ]
            grvt_q = cds.fetch_grvt_quotes(client, hl_coins=ticker_order(hl_q, held))
        except Exception:
            grvt_q = {}
    else:
        grvt_q = {}

    venue_quotes: dict[str, dict[str, cds.DexMarketQuote]] = {"lighter": lt_q}
    if ext_q:
        venue_quotes["extended"] = ext_q
    if pdx_q:
        venue_quotes["paradex"] = pdx_q
    if dydx_q:
        venue_quotes["dydx"] = dydx_q
    if aster_q:
        venue_quotes["aster"] = aster_q
    if var_q:
        venue_quotes["variational"] = var_q
    if grvt_q:
        venue_quotes["grvt"] = grvt_q
    return VenueQuotes(
        hl_q=hl_q,
        lt_q=lt_q,
        ext_q=ext_q,
        pdx_q=pdx_q,
        dydx_q=dydx_q,
        aster_q=aster_q,
        var_q=var_q,
        grvt_q=grvt_q,
        venue_quotes=venue_quotes,
    )
