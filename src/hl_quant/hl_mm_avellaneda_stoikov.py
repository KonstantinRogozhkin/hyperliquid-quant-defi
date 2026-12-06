"""Avellaneda–Stoikov (2008) Market Making engine for Hyperliquid Testnet.

Implements a scale-invariant (bps-space) Avellaneda–Stoikov / GLFT quoting model with:
* Microstructure fair price (top-of-book microprice + top-5 Order Book Imbalance tilt);
* Online EWMA realized-volatility estimation (per-second variance scaled to horizon tau);
* Reservation price inventory skew + asymmetric quote sizing + hard inventory caps;
* Maker-fee floor + post-only BBO clamping (pure ``ALO``, zero taker crossing);
* Requote deadband to preserve Hyperliquid queue priority and limit cancel/replace churn;
* Adverse-selection (post-fill markout) widening & volatility/drawdown kill-switches;
* Both offline L2 replay simulator and live Hyperliquid Testnet quoting loop (hard-pinned
  to ``https://api.hyperliquid-testnet.xyz`` with guaranteed ``finally:`` order cleanup).
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from hl_quant.hl_lob_tkan import (
    OnlineTKANEngine,
    RollingAlphaDecayMonitor,
    TemporalKANSplineForecaster,
    load_alpha_decay_monitors,
    load_tkan_models,
    save_alpha_decay_monitors_atomic,
    save_tkan_models_atomic,
)
from hl_quant.hl_microstructure import MAINNET_WS_URL, TESTNET_WS_URL
from hl_quant.hl_mm_ev_model import (
    ConditionalMMCalibration,
    ConditionalMMContext,
    classify_session_bucket,
    classify_vol_regime,
    optimize_quote_ev_half_spread,
)
from hl_quant.persistence_clock import settled_hours_between
from hl_quant.hl_testnet_executor import (
    TESTNET_API_URL,
    TESTNET_INFO_URL,
    AssetSpec,
    DryRunAdapter,
    ExchangeAdapter,
    PlannedOrder,
    extract_hl_order_statuses,
    fetch_testnet_meta,
    round_hl_price,
    round_hl_size,
)


# --------------------------------------------------------------------------- Data models


HIP3_GROWTH_MAKER_FEE_BPS = 0.30
DEFAULT_MM_RETARGET_COINS: tuple[str, ...] = (
    "xyz:NVDA",
    "xyz:TSLA",
    "PENDLE",
    "ENA",
    "WIF",
)
_DEFAULT_COMPRESSED_MAJORS: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")
_DEFAULT_COMPRESSED_HIP3_INDICES: tuple[str, ...] = ("SP500", "XYZ100", "USTECH", "US500")
# HIP-3 builder markets known to run on Standard fee tier (deployerFeeScale=1.0 -> 3.0/9.0 bps, NOT Growth Mode)
_KNOWN_HIP3_STANDARD_FEE_MARKETS: frozenset[str] = frozenset(
    {"XYZ:GOLD", "XYZ:MSTR", "XYZ:STRC", "XYZ:PURRDAT", "MKTS:BVIV"}
)
_HIP3_NON_US_EQUITY_BASES: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "HYPE",
        "XRP",
        "DOGE",
        "BNB",
        "AVAX",
        "LINK",
        "SUI",
        "TAO",
        "PAXG",
        "GOLD",
        "SILVER",
        "CL",
        "BRENTOIL",
        "NATGAS",
        "COPPER",
        "PLATINUM",
        "EUR",
        "JPY",
        "GBP",
        "AUD",
        "CHF",
        "CAD",
        "DXY",
        "SP500",
        "XYZ100",
        "USTECH",
        "US500",
        "BVIV",
        "SKHX",
        "SKHY",
        "SMSN",
        "EWY",
        "EWT",
    }
)


def is_hip3_growth_market(coin: str, *, growth_mode: bool | None = None) -> bool:
    """Return True only for HIP-3 builder markets confirmed (or expected) to run in Growth Mode (0.30 bps maker).

    When ``growth_mode`` metadata from live ``metaAndAssetCtxs`` is passed, it is authoritative.
    Otherwise falls back to rejecting native HyperCore symbols and known Standard-fee HIP-3 markets
    (e.g. ``xyz:GOLD``, ``xyz:MSTR``, ``xyz:STRC``, ``xyz:PURRDAT``, ``mkts:BVIV``).
    """
    c = str(coin or "").strip()
    if ":" not in c:
        return False
    if growth_mode is not None:
        return bool(growth_mode)
    return c.upper() not in _KNOWN_HIP3_STANDARD_FEE_MARKETS


_CRYPTO_DVOL_SENSITIVE_HIP3_BASES: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "HYPE",
        "XRP",
        "DOGE",
        "SUI",
        "ARB",
        "OP",
        "AVAX",
        "LINK",
        "PAXG",
        "MSTR",
        "COIN",
        "STRC",
    }
)


def is_crypto_dvol_sensitive_coin(coin: str) -> bool:
    """Return True when ``coin`` is crypto or a crypto-proxy equity sensitive to BTC DVOL.

    Native HyperCore crypto perps (no ``:`` prefix) and HIP-3 crypto / crypto-proxy tickers
    (``MSTR``, ``COIN``, ``STRC``, ``BTC``, ``ETH``, etc.) remain guarded by Deribit
    BTC DVOL; non-crypto TradFi equities, commodities, FX, and indices (including ``xyz:CRCL``,
    ``io:*``, ``para:*``) are never halted by BTC DVOL.
    """
    c = str(coin or "").strip()
    if not c or ":" not in c:
        return True
    base = c.split(":", 1)[-1].strip().upper()
    return base in _CRYPTO_DVOL_SENSITIVE_HIP3_BASES


def _is_hip3_us_equity_ticker(coin: str) -> bool:
    """Return True for HIP-3 single-name US equity perp tickers (e.g. ``xyz:NVDA``, ``xyz:TSLA``)."""
    c = str(coin or "").strip()
    if ":" not in c:
        return False
    base = c.split(":", 1)[-1].strip().upper()
    return bool(base) and base not in _HIP3_NON_US_EQUITY_BASES


DERIBIT_BTC_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_DVOL_CACHE_LOCK = threading.Lock()
_DVOL_CACHE: dict[str, Any] = {"fetched_mono": 0.0, "dvol": None, "ratio_24h": None}


def evaluate_dvol_mm_guard(
    btc_dvol: float | None,
    btc_dvol_24h_ratio: float | None = None,
    *,
    coin: str | None = None,
    warn_level: float = 60.0,
    halt_level: float = 75.0,
    spike_ratio: float = 1.15,
) -> tuple[bool, float, float, str | None]:
    """Evaluate MM-only Deribit BTC DVOL regime guard (strictly fail-open on missing/invalid inputs).

    When ``coin`` is provided and is a non-crypto TradFi HIP-3 asset (e.g. ``xyz:NVDA``,
    ``xyz:SILVER``), BTC DVOL never throttles or halts quoting.
    Returns ``(should_halt, spread_mult, inv_cap_scale, halt_or_regime_tag)``:
    - ``btc_dvol > 75`` -> halt quoting / flatten (`should_halt=True`, `inv_cap_scale=0.0`).
    - ``btc_dvol > 60`` or ``btc_dvol_24h_ratio > 1.15`` -> widen spreads `2.0x`, cut max inventory to `0.25x`.
    - Missing / non-finite / normal -> `(False, 1.0, 1.0, None)`.
    """
    if coin is not None and not is_crypto_dvol_sensitive_coin(coin):
        return False, 1.0, 1.0, None
    dvol_ok = btc_dvol is not None and math.isfinite(btc_dvol) and btc_dvol > 0.0
    ratio_ok = btc_dvol_24h_ratio is not None and math.isfinite(btc_dvol_24h_ratio) and btc_dvol_24h_ratio > 0.0
    if not dvol_ok and not ratio_ok:
        return False, 1.0, 1.0, None
    if dvol_ok and float(btc_dvol) > halt_level:  # type: ignore[arg-type]
        return True, 2.0, 0.0, f"btc_dvol_halt:{float(btc_dvol):.1f}>{halt_level:.0f}"  # type: ignore[arg-type]
    if (dvol_ok and float(btc_dvol) > warn_level) or (ratio_ok and float(btc_dvol_24h_ratio) > spike_ratio):  # type: ignore[arg-type]
        return False, 2.0, 0.25, "btc_dvol_elevated"
    return False, 1.0, 1.0, None


def fetch_deribit_btc_dvol(
    client: Any,
    *,
    now_ms: int | None = None,
    cache_ttl_s: float = 900.0,
    url: str = DERIBIT_BTC_DVOL_URL,
    timeout_s: float = 2.5,
) -> tuple[float | None, float | None]:
    """Fetch Deribit BTC DVOL level and 24h ratio (cached ``cache_ttl_s``, strictly fail-open)."""
    now_mono = time.monotonic()
    if cache_ttl_s > 0.0:
        with _DVOL_CACHE_LOCK:
            age = now_mono - float(_DVOL_CACHE.get("fetched_mono") or 0.0)
            if _DVOL_CACHE.get("dvol") is not None and age < cache_ttl_s:
                return _DVOL_CACHE.get("dvol"), _DVOL_CACHE.get("ratio_24h")
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - 30 * 3_600_000
    try:
        resp = client.get(
            url,
            params={
                "currency": "BTC",
                "resolution": "3600",
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
            },
            timeout=timeout_s,
        )
        if getattr(resp, "status_code", 0) != 200:
            return None, None
        doc = resp.json()
    except Exception:
        return None, None
    rows = ((doc.get("result") or {}).get("data") or []) if isinstance(doc, dict) else []
    parsed: list[tuple[int, float]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        try:
            r_ts = int(row[0])
            r_close = float(row[4])
        except (TypeError, ValueError):
            continue
        if r_ts > 0 and math.isfinite(r_close) and r_close > 0.0:
            parsed.append((r_ts, r_close))
    if not parsed:
        return None, None
    parsed.sort(key=lambda x: x[0])
    latest_ts, latest_dvol = parsed[-1]
    ratio_24h: float | None = None
    target_ts = latest_ts - 24 * 3_600_000
    ref_row = min(parsed, key=lambda x: abs(x[0] - target_ts))
    if ref_row[0] <= latest_ts - 6 * 3_600_000 and ref_row[1] > 0.0:
        ratio_24h = round(latest_dvol / ref_row[1], 4)
    dvol_out = round(latest_dvol, 2)
    if cache_ttl_s > 0.0:
        with _DVOL_CACHE_LOCK:
            _DVOL_CACHE["fetched_mono"] = time.monotonic()
            _DVOL_CACHE["dvol"] = dvol_out
            _DVOL_CACHE["ratio_24h"] = ratio_24h
    return dvol_out, ratio_24h


def _fetch_l2_bbo_spread_bps(client: Any, coin: str, *, info_url: str) -> float | None:
    """Fetch top-of-book L2 BBO spread in bps (returns None if unavailable/malformed)."""
    try:
        resp = client.post(info_url, json={"type": "l2Book", "coin": coin})
        if getattr(resp, "status_code", 0) != 200:
            return None
        doc = resp.json()
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    levels = doc.get("levels")
    if not isinstance(levels, list) or len(levels) < 2:
        return None
    bids, asks = levels[0], levels[1]
    if not (isinstance(bids, list) and isinstance(asks, list) and bids and asks):
        return None
    try:
        best_bid = float(bids[0]["px"] if isinstance(bids[0], dict) else bids[0][0])
        best_ask = float(asks[0]["px"] if isinstance(asks[0], dict) else asks[0][0])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0.0 and best_ask > best_bid):
        return None
    mid = 0.5 * (best_bid + best_ask)
    return ((best_ask - best_bid) / mid) * 1e4


def _mm_universe_score_key(
    coin: str,
    *,
    book_spread_bps: float | None,
    day_vol_usd: float,
    only_isolated: bool = False,
    tkan_ic_by_coin: Mapping[str, float] | None = None,
    as_min_half_spread_by_coin: Mapping[str, float] | None = None,
    book_spread_by_coin: Mapping[str, float] | None = None,
) -> tuple[int, int, float, int, float]:
    """Rank MM candidates by T-KAN +5s IC and book-vs-calibrated spread margin."""
    ic = float((tkan_ic_by_coin or {}).get(coin, 0.0) or 0.0)
    if not math.isfinite(ic):
        ic = 0.0
    as_min_half = float((as_min_half_spread_by_coin or {}).get(coin, 0.0) or 0.0)
    if not math.isfinite(as_min_half):
        as_min_half = 0.0
    eff_sp = book_spread_bps
    if eff_sp is None and book_spread_by_coin is not None:
        eff_sp = book_spread_by_coin.get(coin)
    book_half = 0.5 * float(eff_sp) if (eff_sp is not None and math.isfinite(float(eff_sp))) else 0.0
    margin_bps = book_half - as_min_half
    pos_ic_tier = 1 if ic >= 0.03 else (0 if ic >= 0.0 else -1)
    pos_margin_tier = 1 if margin_bps >= 0.0 else 0
    composite = ic * 50.0 + margin_bps
    return (pos_ic_tier, pos_margin_tier, composite, 0 if only_isolated else 1, float(day_vol_usd))


def discover_mm_target_coins(
    client: httpx.Client | None = None,
    *,
    include_hip3_growth: bool = True,
    include_mid_liq_alts: bool = True,
    min_book_spread_bps: float = 5.0,
    hip3_min_book_spread_bps: float | None = None,
    min_day_vol_usd: float = 100_000.0,
    max_coins: int = 8,
    info_url: str = "https://api.hyperliquid.xyz/info",
    excluded_coins: tuple[str, ...] = _DEFAULT_COMPRESSED_MAJORS,
    hip3_markets: Sequence[Any] | None = None,
    tkan_ic_by_coin: Mapping[str, float] | None = None,
    as_min_half_spread_by_coin: Mapping[str, float] | None = None,
    book_spread_by_coin: Mapping[str, float] | None = None,
    sigma_1s_by_coin: Mapping[str, float] | None = None,
    maker_fee_by_coin: Mapping[str, float] | None = None,
    min_spread_to_vol_ratio: float | None = None,
    min_tkan_ic: float | None = None,
    r2_fit_by_coin: Mapping[str, float] | None = None,
    min_r2_ok: float = 0.5,
) -> tuple[str, ...]:
    """Discover HIP-3 Growth Mode (0.30 bps maker) + mid-liq alt MM targets excluding compressed majors."""
    limit = max(0, int(max_coins))
    if limit == 0:
        return ()
    excluded = {c.strip().upper() for c in excluded_coins if c.strip()}
    hip3_excluded = excluded | (
        set(_DEFAULT_COMPRESSED_HIP3_INDICES) if hip3_min_book_spread_bps is not None else set()
    )
    use_alpha_scoring = (
        tkan_ic_by_coin is not None
        or as_min_half_spread_by_coin is not None
        or sigma_1s_by_coin is not None
        or min_spread_to_vol_ratio is not None
        or min_tkan_ic is not None
        or r2_fit_by_coin is not None
    )

    def _passes_v4_quality_gates(sym: str, eff_full_sp_bps: float | None) -> bool:
        if r2_fit_by_coin is not None and sym in r2_fit_by_coin:
            raw_r2 = r2_fit_by_coin[sym]
            try:
                r2_v = float(raw_r2) if raw_r2 is not None else float("nan")
            except (TypeError, ValueError):
                r2_v = float("nan")
            if not math.isfinite(r2_v) or r2_v < float(min_r2_ok):
                return False
        if min_tkan_ic is not None and tkan_ic_by_coin is not None and sym in tkan_ic_by_coin:
            ic_v = float(tkan_ic_by_coin[sym])
            if math.isfinite(ic_v) and ic_v < float(min_tkan_ic):
                return False
        if min_spread_to_vol_ratio is not None and sigma_1s_by_coin is not None and sym in sigma_1s_by_coin:
            sig_v = float(sigma_1s_by_coin[sym])
            sp_v = eff_full_sp_bps if eff_full_sp_bps is not None else (book_spread_by_coin or {}).get(sym)
            if sp_v is not None and math.isfinite(float(sp_v)) and math.isfinite(sig_v) and sig_v > 0.0:
                coin_fee = (
                    float(maker_fee_by_coin[sym])
                    if (maker_fee_by_coin is not None and sym in maker_fee_by_coin)
                    else (HIP3_GROWTH_MAKER_FEE_BPS if ":" in sym else 1.5)
                )
                stv = (0.5 * float(sp_v) - coin_fee) / max(sig_v, 0.10)
                if stv < float(min_spread_to_vol_ratio):
                    return False
        return True

    def _fallback() -> tuple[str, ...]:
        fb: list[str] = []
        for c in DEFAULT_MM_RETARGET_COINS:
            is_hip3 = ":" in c
            base = c.split(":", 1)[-1].upper()
            if c.upper() in excluded or base in excluded:
                continue
            if is_hip3 and (c.upper() in hip3_excluded or base in hip3_excluded):
                continue
            if is_hip3 and not include_hip3_growth:
                continue
            if not is_hip3 and not include_mid_liq_alts:
                continue
            if not _passes_v4_quality_gates(c, (book_spread_by_coin or {}).get(c)):
                continue
            fb.append(c)
        if fb:
            if use_alpha_scoring:
                fb.sort(
                    key=lambda sym: _mm_universe_score_key(
                        sym,
                        book_spread_bps=(book_spread_by_coin or {}).get(sym),
                        day_vol_usd=0.0,
                        tkan_ic_by_coin=tkan_ic_by_coin,
                        as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                        book_spread_by_coin=book_spread_by_coin,
                    ),
                    reverse=True,
                )
            return tuple(fb[:limit])
        return ()

    if client is None:
        return _fallback()

    hip3_candidates: list[str] = []
    alt_candidates: list[str] = []
    scored_pool: list[tuple[tuple[int, int, float, int, float], str]] = []

    if include_hip3_growth:
        try:
            min_vol = max(0.0, float(min_day_vol_usd))
            if hip3_markets is not None:
                markets = [m for m in hip3_markets if float(getattr(m, "day_vol_usd", 0.0)) >= min_vol]
            else:
                from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

                _, markets = fetch_hip3_builders_and_markets(
                    client,
                    info_url=info_url,
                    min_day_vol_usd=min_vol,
                )
            gm_markets = [
                m
                for m in markets
                if m.growth_mode
                and m.full_symbol.upper() not in hip3_excluded
                and m.base_symbol.upper() not in hip3_excluded
            ]
            gm_markets.sort(key=lambda m: (not m.only_isolated, m.day_vol_usd), reverse=True)
            if hip3_min_book_spread_bps is not None:
                min_hip3_sp = float(hip3_min_book_spread_bps)
                for m in gm_markets[: max(limit * 4, 24)]:
                    bbo_sp = _fetch_l2_bbo_spread_bps(client, m.full_symbol, info_url=info_url)
                    if bbo_sp is not None and bbo_sp > min_hip3_sp and _passes_v4_quality_gates(m.full_symbol, bbo_sp):
                        if m.full_symbol not in hip3_candidates:
                            hip3_candidates.append(m.full_symbol)
                            if use_alpha_scoring:
                                scored_pool.append(
                                    (
                                        _mm_universe_score_key(
                                            m.full_symbol,
                                            book_spread_bps=bbo_sp,
                                            day_vol_usd=float(getattr(m, "day_vol_usd", 0.0) or 0.0),
                                            only_isolated=bool(getattr(m, "only_isolated", False)),
                                            tkan_ic_by_coin=tkan_ic_by_coin,
                                            as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                            book_spread_by_coin=book_spread_by_coin,
                                        ),
                                        m.full_symbol,
                                    )
                                )
                            if not use_alpha_scoring and len(hip3_candidates) >= limit:
                                break
            else:
                for m in gm_markets:
                    if not _passes_v4_quality_gates(m.full_symbol, None):
                        continue
                    if m.full_symbol not in hip3_candidates:
                        hip3_candidates.append(m.full_symbol)
                        if use_alpha_scoring:
                            scored_pool.append(
                                (
                                    _mm_universe_score_key(
                                        m.full_symbol,
                                        book_spread_bps=None,
                                        day_vol_usd=float(getattr(m, "day_vol_usd", 0.0) or 0.0),
                                        only_isolated=bool(getattr(m, "only_isolated", False)),
                                        tkan_ic_by_coin=tkan_ic_by_coin,
                                        as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                        book_spread_by_coin=book_spread_by_coin,
                                    ),
                                    m.full_symbol,
                                )
                            )
        except Exception:
            pass

    if include_mid_liq_alts:
        try:
            from hl_quant.cross_dex_scanner import fetch_hyperliquid_quotes

            quotes = fetch_hyperliquid_quotes(client, info_url=info_url)
            pre_alts = [
                q
                for q in quotes.values()
                if q.coin.upper() not in excluded
                and q.raw_symbol.upper() not in excluded
                and q.day_vol_usd >= max(0.0, float(min_day_vol_usd))
            ]
            pre_alts.sort(key=lambda q: q.day_vol_usd, reverse=True)
            scored_alts: list[tuple[float, float, str]] = []
            for q in pre_alts[: max(limit * 4, 24)]:
                bbo_sp = _fetch_l2_bbo_spread_bps(client, q.raw_symbol, info_url=info_url)
                eff_sp = bbo_sp if bbo_sp is not None else q.spread_bps
                if eff_sp is not None and eff_sp > float(min_book_spread_bps) and _passes_v4_quality_gates(q.raw_symbol, float(eff_sp)):
                    scored_alts.append((q.day_vol_usd, float(eff_sp), q.raw_symbol))
                    if use_alpha_scoring:
                        scored_pool.append(
                            (
                                _mm_universe_score_key(
                                    q.raw_symbol,
                                    book_spread_bps=float(eff_sp),
                                    day_vol_usd=float(q.day_vol_usd),
                                    tkan_ic_by_coin=tkan_ic_by_coin,
                                    as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                    book_spread_by_coin=book_spread_by_coin,
                                ),
                                q.raw_symbol,
                            )
                        )
            scored_alts.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, raw_sym in scored_alts:
                if raw_sym not in alt_candidates:
                    alt_candidates.append(raw_sym)
        except Exception:
            pass

    if use_alpha_scoring and scored_pool:
        scored_pool.sort(key=lambda item: item[0], reverse=True)
        ranked_out: list[str] = []
        seen_ranked: set[str] = set()
        for _, sym in scored_pool:
            if sym not in seen_ranked:
                seen_ranked.add(sym)
                ranked_out.append(sym)
                if len(ranked_out) >= limit:
                    break
        if ranked_out:
            return tuple(ranked_out)

    combined: list[str] = []
    seen: set[str] = set()
    i = 0
    while len(combined) < limit and (i < len(hip3_candidates) or i < len(alt_candidates)):
        if i < len(hip3_candidates):
            sym = hip3_candidates[i]
            if sym not in seen:
                seen.add(sym)
                combined.append(sym)
                if len(combined) >= limit:
                    break
        if i < len(alt_candidates):
            sym = alt_candidates[i]
            if sym not in seen:
                seen.add(sym)
                combined.append(sym)
        i += 1

    if not combined:
        return _fallback()
    return tuple(combined[:limit])


@dataclass(frozen=True, slots=True)
class ASParams:
    """Scale-invariant Avellaneda–Stoikov parameters (prices/vol in basis points)."""

    gamma: float = 0.03  # Inventory risk aversion (1/bp)
    kappa: float = 0.35  # Arrival intensity decay (1/bp); small gamma -> spread ~ 2/kappa = 5.7 bps
    horizon_sec: float = 30.0  # Effective inventory holding horizon tau (seconds)
    default_sigma_bps: float = 10.0  # Cold-start horizon volatility before EWMA warms up
    vol_half_life_sec: float = 30.0  # EWMA half-life for realized volatility
    min_sigma_bps: float = 4.0  # Floor on effective horizon volatility
    max_sigma_bps: float = 40.0  # Cap on volatility plugged into spread formula
    vol_halt_sigma_bps: float = 65.0  # Hard circuit breaker: halt quoting above this horizon vol
    obi_tilt_bps: float = 2.0  # Microstructure fair-price tilt from top-5 OBI in [-1, 1]
    maker_fee_bps: float = 1.5  # Hyperliquid Tier-0 perp maker fee
    min_edge_bps: float = 1.0  # Minimum required gross edge per side above maker fee
    min_half_spread_bps: float = 2.5  # Absolute floor on half-spread (bps)
    max_half_spread_bps: float = 60.0  # Ceiling on half-spread (bps)
    clamp_to_bbo: bool = True  # Enforce bid <= best_bid and ask >= best_ask for strict ALO
    base_order_usd: float = 30.0  # Base quote size per side in USD
    max_inventory_usd: float = 100.0  # Hard per-coin net inventory cap in USD
    min_order_usd: float = 15.0  # Minimum notional per order (HL min ~$10)
    requote_threshold_bps: float = 1.0  # Deadband to preserve queue priority
    max_book_spread_bps: float = 25.0  # Halt quoting if L2 book spread exceeds this
    min_book_spread_bps: float = 0.0  # Minimum book spread required to quote (0 = disabled for backward compat)
    exclude_compressed_majors: bool = False  # Exclude compressed-spread majors (BTC/ETH/SOL/HYPE) when spread < min
    compressed_major_coins: tuple[str, ...] = _DEFAULT_COMPRESSED_MAJORS
    max_session_drawdown_usd: float = 10.0  # Hard session PnL stop-loss
    adverse_markout_widen_bps: float = -8.0  # Widen spreads 1.5x if rolling markout falls below this
    adverse_markout_halt_bps: float = -20.0  # Halt quoting if rolling markout collapses below this
    enable_markout_spread_widening: bool = True  # Widen min half-spread floor on negative rolling 5s markout
    markout_widen_trigger_bps: float = -1.0  # Rolling 5s markout (bps) below which spread floor widens
    markout_widen_slope: float = 0.5  # Half-spread widening (bps) per 1 bps markout below trigger
    markout_widen_max_bps: float = 3.0  # Max additive markout-based half-spread widening (bps)
    lead_beta: float = 0.60  # Cross-exchange CEX lead-lag weight into fair price
    lead_pull_bps: float = 2.0  # Pull exposed side immediately if CEX jumps >= this many bps vs basis
    max_lead_shift_bps: float = 15.0  # Cap on lead-lag fair-price shift
    portfolio_beta_coupling: float = 0.25  # Cross-asset inventory beta spill in multi-coin MM
    funding_overlay_apr_threshold: float = 25.0  # Trigger :59->:05 quote skew when |funding APR| >= 25%
    funding_overlay_skew_bps: float = 2.5  # Bearish fair-price tilt (bps) across :59->:05 settlement window
    continuous_funding_skew_beta: float = 0.0  # Continuous funding-drift reservation tilt (-beta * funding_1h_bps)
    max_continuous_funding_skew_bps: float = 3.0  # Hard cap on continuous funding fair-price tilt (bps)
    vpin_window_sec: float = 15.0  # Rolling trade-flow toxicity window (seconds)
    vpin_min_volume_usd: float = 2_500.0  # Minimum notional flow before VPIN widens spreads
    vpin_widen_threshold: float = 0.75  # |V_buy - V_sell| / (V_buy + V_sell) trigger for 1.35x toxic spread + explicit cancel
    api_budget_free_buffer_reqs: int = 40  # Initial free requests before adaptive rate-limit throttle engages
    hip3_growth_mode: bool = False  # HIP-3 Growth Mode (-90% fee/volume tier: 0.30 bps maker fee at deployerFeeScale=1.0)
    deployer_fee_scale: float | None = None  # Exact per-asset HIP-3 deployerFeeScale (None defaults to 1.0 -> 0.30 bps)
    max_quoting_half_spread_bps: float = 0.0  # Pause quoting if required half-spread exceeds this (0 = disabled)
    max_quoting_half_spread_book_mult: float = 0.0  # > 0 scales wide-spread pause cap to mult * rolling_median_half_spread_bps
    max_quoting_half_spread_hard_cap_bps: float = 20.0  # Absolute ceiling (bps) for relative wide-spread pause cap
    require_fresh_calibration: bool = False  # Hard-gate: pause quoting if calibration_age_min is None, stale, or not ok
    paper_adverse_pause_bps: float = 0.0  # Pause paper quoting if rolling markout <= this after >= 6 fills (CLI sets -5.0)
    paper_adverse_pause_cooldown_min: float = 0.0  # > 0 enables auto-recovery after cooldown (decays stale EWMA markout & probes at 0.5x size)
    us_open_toxicity_mult: float = 1.0  # > 1.0 widens HIP-3 quotes during US equity cash open (13:30-14:30 UTC)
    tkan_tilt_weight: float = 1.0  # Weight applied to T-KAN +5s microprice tilt (bps)
    tkan_halt_on_decay: bool = False  # Halt quoting when T-KAN rolling +5s IC monitor reports decay
    fee_scale_min_book_spread: bool = True  # Scale min_book_spread_bps to max(0.8, 2*maker_fee+0.5) on HIP-3 Growth Mode
    tighten_unloading_quote_on_inventory: bool = False  # Keep inventory-unloading quote tight near BBO (1-2 bps) instead of toxic widening
    hip3_growth_only: bool = False  # Restrict quoting strictly to HIP-3 Growth Mode (0.30 bps) unless standard maker_fee_bps <= 0.0
    quote_refresh_ms: float = 350.0  # Target sub-second quote refresh cadence (ms) for paper/WS loops
    normal_vol_toxicity_mult: float = 1.0  # > 1.0 widens spreads during normal_vol regime (sigma >= 8 bps)
    high_vol_toxicity_mult: float = 1.0  # > 1.0 widens spreads during high_vol regime (sigma >= 20 bps)
    pause_on_high_vol: bool = False  # Pause MM quoting during high_vol regime (focus on low_vol/off_hours)
    pause_on_us_open: bool = False  # Pause MM quoting during us_open session instead of widening
    pause_on_us_open_equities: bool = False  # Pause US equity HIP-3 tickers during 09:30-10:30 ET cash open
    require_book_half_spread_ge_calibrated: bool = False  # Gate quoting on median_book_half_spread_bps >= calibrated_min_half_spread_bps
    funding_target_inventory_share: float = 0.0  # > 0 shifts target inventory q*_fund toward funding-receiving side (up to share * max_inventory_usd)
    funding_target_inventory_min_apr_pct: float = 10.0  # Minimum |funding APR| (%) to activate target inventory shift q*_fund
    high_vol_relative_mult: float = 0.0  # > 0 triggers scale-invariant high_vol pause when sigma_tau >= mult * baseline_sigma_tau
    tkan_asymmetric_widen_mult: float = 0.0  # > 0 asymmetrically widens the vulnerable side proportional to |tkan_shift|
    enable_hip3_growth_lead_widening: bool = False  # Enable soft cross-builder/oracle lead-lag widening on HIP-3 Growth markets
    enable_ws_queue_touch_fills: bool = False  # Enable non-adverse passive queue-touch fills in run_mm_paper_ws_loop
    asset_vol_warn_sigma_1s_bps: float = 0.0  # Non-crypto HIP-3 1s vol warn threshold (bps) -> 2.0x spread + 0.25x inv cap (0 = disabled)
    asset_vol_halt_sigma_1s_bps: float = 0.0  # Non-crypto HIP-3 1s vol halt threshold (bps) -> asset_vol_halt (0 = disabled)
    asia_toxicity_mult: float = 1.0  # > 1.0 widens spreads during Asia session (00:00-08:00 UTC)
    weekend_spread_mult: float = 1.0  # > 1.0 widens spreads during weekend session
    max_quote_age_sec: float = 0.0  # > 0 enforces ceiling (<= 2.0s) on quote_refresh_ms / quote lifetime

    @classmethod
    def retargeted_hip3_growth(cls, **overrides: Any) -> ASParams:
        """Preset retargeted off base-tier BTC/ETH/SOL/HYPE onto HIP-3 Growth Mode & mid-liq alts (>5 bps)."""
        defaults: dict[str, Any] = {
            "hip3_growth_mode": True,
            "min_book_spread_bps": 5.0,
            "exclude_compressed_majors": True,
            "max_quoting_half_spread_bps": 8.0,
            "paper_adverse_pause_bps": -5.0,
            "lead_pull_bps": 1.0,
            "fee_scale_min_book_spread": True,
            "tighten_unloading_quote_on_inventory": True,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def mm_v31_hip3_growth(cls, **overrides: Any) -> ASParams:
        """Lever 9A / Wave-2 MM v3.1 preset: 5s horizon, gamma=0.08, funding q*, scale-invariant vol pause, asymmetric T-KAN & WS queue-touch."""
        defaults: dict[str, Any] = {
            "gamma": 0.08,
            "horizon_sec": 5.0,
            "us_open_toxicity_mult": 1.8,
            "normal_vol_toxicity_mult": 1.8,
            "high_vol_toxicity_mult": 1.8,
            "pause_on_high_vol": True,
            "require_book_half_spread_ge_calibrated": True,
            "funding_target_inventory_share": 0.35,
            "high_vol_relative_mult": 2.5,
            "tkan_asymmetric_widen_mult": 0.50,
            "enable_hip3_growth_lead_widening": True,
            "enable_ws_queue_touch_fills": True,
        }
        defaults.update(overrides)
        return cls.retargeted_hip3_growth(**defaults)

    def effective_maker_fee_bps(self) -> float:
        """Return active maker fee in bps (exact HIP-3 deployerFeeScale Growth tier, else ``maker_fee_bps``)."""
        if self.hip3_growth_mode:
            dfs = self.deployer_fee_scale
            if dfs is not None and (dfs - dfs == 0.0):
                fs = dfs if dfs > 0.0 else 0.0
                scale_mult = (1.0 + fs) if fs <= 1.0 else (2.0 * fs)
                return round(0.15 * scale_mult, 4)
            return HIP3_GROWTH_MAKER_FEE_BPS
        return float(self.maker_fee_bps)

    def effective_max_quoting_half_spread_bps(self, ref_book_half_spread_bps: float = 0.0) -> float:
        """Return effective wide-spread adverse pause cap (bps), optionally scaled to book half-spread."""
        base_cap = float(self.max_quoting_half_spread_bps)
        if base_cap <= 0.0:
            return 0.0
        mult = float(self.max_quoting_half_spread_book_mult)
        if mult > 0.0 and ref_book_half_spread_bps > 0.0 and math.isfinite(ref_book_half_spread_bps):
            rel_cap = mult * float(ref_book_half_spread_bps)
            hard_cap = float(self.max_quoting_half_spread_hard_cap_bps)
            if hard_cap > 0.0 and rel_cap > hard_cap:
                rel_cap = hard_cap
            if rel_cap > base_cap:
                return rel_cap
        return base_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class L2BookSnapshot:
    coin: str
    observed_ms: int
    best_bid: float
    best_ask: float
    bid_sz1: float
    ask_sz1: float
    imbalance5: float
    mid_px: float
    microprice: float
    book_spread_bps: float


@dataclass(frozen=True, slots=True)
class MMQuoteDecision:
    coin: str
    mid_px: float
    fair_px: float
    reservation_px: float
    sigma_tau_bps: float
    q_norm: float
    skew_bps: float
    half_spread_bps: float
    bid_px: float | None
    bid_sz: float
    ask_px: float | None
    ask_sz: float
    bid_reduce_only: bool = False
    ask_reduce_only: bool = False
    halt_reason: str | None = None
    bid_half_spread_bps: float = 0.0
    ask_half_spread_bps: float = 0.0
    alpha_tox: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MMSessionSummary:
    mode: str
    coin: str
    started_ms: int
    ended_ms: int
    ticks_observed: int
    quotes_placed: int
    quotes_cancelled: int
    requotes_skipped_deadband: int
    fills_count: int
    buy_fills: int
    sell_fills: int
    volume_usd: float
    maker_share_pct: float
    start_inventory_sz: float
    end_inventory_sz: float
    max_abs_inventory_usd: float
    avg_half_spread_bps: float
    avg_sigma_tau_bps: float
    realized_spread_pnl_usd: float
    inventory_mtm_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    vw_markout_5s_bps: float | None
    vw_markout_30s_bps: float | None
    halt_events: list[str]
    final_cleanup_cancelled: int
    flattened_exit_sz: float = 0.0
    bbo_ticks_observed: int = 0
    quotes_modified: int = 0
    lead_pulls: int = 0
    dead_man_refreshes: int = 0
    urgent_cancels: int = 0
    api_requests_per_usd_vol: float = 0.0
    vpin_widen_events: int = 0
    rate_limit_throttles: int = 0
    mempool_priority_eligible: bool = True
    # True when shutdown could not confirm every MM order was cancelled, so the exchange-side
    # Dead Man's Switch was intentionally left armed to sweep the leftovers.
    dms_left_armed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ArrivalCalibrationResult:
    """Empirical Avellaneda–Stoikov arrival-intensity fit ``lambda(delta) = A * exp(-kappa * delta)``."""

    coin: str
    duration_sec: float
    l2_ticks: int
    trades_count: int
    empirical_sigma_1s_bps: float
    empirical_sigma_tau_bps: float
    horizon_sec: float
    median_book_spread_bps: float
    kappa_per_bp: float
    arrival_a_per_sec: float
    r2_fit: float
    implied_min_half_spread_bps: float
    depth_curve: list[dict[str, float]]
    # 1/kappa alone (adverse-selection term) — the old ``implied_min_half_spread_bps``.
    adverse_term_bps: float = 0.0
    maker_fee_bps: float = 0.0
    n_windows: int = 0
    fit_points: int = 0
    observed_at_ms: int = 0
    # False when the sample is too short / too thin for the kappa fit to be trusted.
    calibration_ok: bool = False
    kappa_non_adverse_per_bp: float = 0.0
    arrival_a_non_adverse_per_sec: float = 0.0
    adverse_fill_share: float = 0.0
    toxicity_by_depth_bps: dict[str, float] = field(default_factory=dict)
    adverse_horizon_sec: float = 0.0
    is_growth_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- Microstructure & EWMA vol


def parse_l2_snapshot(coin: str, book: dict[str, Any], *, now_ms: int | None = None) -> L2BookSnapshot | None:
    """Parse Hyperliquid REST ``l2Book`` JSON into an ``L2BookSnapshot`` with microprice & OBI5."""
    levels = book.get("levels") if isinstance(book, dict) else None
    if not (isinstance(levels, list) and len(levels) == 2 and levels[0] and levels[1]):
        return None
    bids, asks = levels[0][:5], levels[1][:5]
    best_bid = float(bids[0]["px"])
    best_ask = float(asks[0]["px"])
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0 and best_ask >= best_bid):
        return None
    bid_sz1 = max(0.0, float(bids[0]["sz"]))
    ask_sz1 = max(0.0, float(asks[0]["sz"]))
    mid = 0.5 * (best_bid + best_ask)
    tot1 = bid_sz1 + ask_sz1
    # Standard Stoikov microprice: weighted toward the thinner side
    microprice = (best_bid * ask_sz1 + best_ask * bid_sz1) / tot1 if tot1 > 0 else mid
    bid_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in bids)
    ask_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in asks)
    tot5 = bid_usd5 + ask_usd5
    imb5 = (bid_usd5 - ask_usd5) / tot5 if tot5 > 0 else 0.0
    book_ms = book.get("time")
    obs_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(now_ms or time.time() * 1000)
    spread_bps = (best_ask - best_bid) / mid * 1e4
    return L2BookSnapshot(
        coin=coin,
        observed_ms=obs_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=imb5,
        mid_px=mid,
        microprice=microprice,
        book_spread_bps=spread_bps,
    )


def fetch_testnet_l2_snapshot(client: httpx.Client, coin: str) -> L2BookSnapshot | None:
    resp = client.post(TESTNET_INFO_URL, json={"type": "l2Book", "coin": coin})
    resp.raise_for_status()
    return parse_l2_snapshot(coin, resp.json() or {}, now_ms=int(time.time() * 1000))


def parse_bbo_snapshot(
    coin: str,
    data: dict[str, Any],
    *,
    prev_imbalance5: float = 0.0,
    now_ms: int | None = None,
) -> L2BookSnapshot | None:
    """Parse Hyperliquid sub-second ``bbo`` WS payload into an ``L2BookSnapshot``."""
    bbo = data.get("bbo") if isinstance(data, dict) else None
    if not (isinstance(bbo, list) and len(bbo) == 2 and isinstance(bbo[0], dict) and isinstance(bbo[1], dict)):
        return None
    best_bid = float(bbo[0]["px"])
    best_ask = float(bbo[1]["px"])
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0 and best_ask >= best_bid):
        return None
    bid_sz1 = max(0.0, float(bbo[0].get("sz", 0.0)))
    ask_sz1 = max(0.0, float(bbo[1].get("sz", 0.0)))
    mid = 0.5 * (best_bid + best_ask)
    tot1 = bid_sz1 + ask_sz1
    microprice = (best_bid * ask_sz1 + best_ask * bid_sz1) / tot1 if tot1 > 0 else mid
    book_ms = data.get("time")
    obs_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(now_ms or time.time() * 1000)
    return L2BookSnapshot(
        coin=coin,
        observed_ms=obs_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=float(prev_imbalance5),
        mid_px=mid,
        microprice=microprice,
        book_spread_bps=(best_ask - best_bid) / mid * 1e4,
    )


class EWMAVolatilityEstimator:
    """Online time-aware EWMA realized volatility estimator (returns horizon sigma in bps)."""

    def __init__(
        self,
        *,
        horizon_sec: float = 60.0,
        half_life_sec: float = 30.0,
        default_sigma_bps: float = 10.0,
        min_sample_sec: float = 1.0,
    ) -> None:
        self.horizon_sec = max(1.0, float(horizon_sec))
        self.half_life_sec = max(1.0, float(half_life_sec))
        self.default_sigma_bps = max(0.5, float(default_sigma_bps))
        self.min_sample_sec = max(0.05, float(min_sample_sec))
        self._last_ms: int | None = None
        self._last_mid: float | None = None
        # Initialize per-second variance from default horizon sigma
        self._var_per_sec: float = (self.default_sigma_bps**2) / self.horizon_sec
        self._obs_count: int = 0

    def update(self, ts_ms: int, mid_px: float) -> float:
        if not math.isfinite(mid_px) or mid_px <= 0:
            return self.sigma_tau_bps
        t_cur = int(ts_ms)
        if self._last_ms is not None and t_cur <= self._last_ms:
            return self.sigma_tau_bps
        if self._last_ms is not None and self._last_mid is not None and self._last_mid > 0:
            dt_sec = (t_cur - self._last_ms) / 1000.0
            if dt_sec < self.min_sample_sec:
                # Bucket sub-second bbo ticks to >= min_sample_sec (matching 1s calibration sampling)
                # so 50-200ms bid-ask bounce does not inflate realized variance 3-4x.
                return self.sigma_tau_bps
            ret_bps = math.log(mid_px / self._last_mid) * 1e4
            # Winsorize extreme single-tick outliers at 200 bps / sqrt(s)
            inst_var = min((ret_bps**2) / max(dt_sec, 0.05), 40_000.0)
            alpha = 1.0 - math.exp(-math.log(2.0) * dt_sec / self.half_life_sec)
            alpha = min(max(alpha, 0.0), 0.50)
            self._var_per_sec = (1.0 - alpha) * self._var_per_sec + alpha * inst_var
            self._obs_count += 1
        self._last_ms = t_cur
        self._last_mid = float(mid_px)
        return self.sigma_tau_bps

    @property
    def sigma_tau_bps(self) -> float:
        est = math.sqrt(max(self._var_per_sec, 1e-8) * self.horizon_sec)
        # Smooth cold-start blend for the first 5 ticks
        w = min(1.0, self._obs_count / 5.0)
        return w * est + (1.0 - w) * self.default_sigma_bps


class LeadLagEstimator:
    """Tracks cross-exchange CEX (Binance Futures) lead-lag impulse net of slow structural basis."""

    def __init__(self, *, basis_half_life_sec: float = 45.0, max_cex_age_ms: int = 5_000) -> None:
        self.basis_half_life_sec = max(5.0, float(basis_half_life_sec))
        self.max_cex_age_ms = int(max_cex_age_ms)
        self._cex_mid: float = 0.0
        self._cex_ms: int = 0
        self._basis_bps: float | None = None
        self._last_update_ms: int | None = None

    def update_cex(self, ts_ms: int, cex_mid: float) -> None:
        if math.isfinite(cex_mid) and cex_mid > 0:
            self._cex_mid = float(cex_mid)
            self._cex_ms = int(ts_ms)

    def clear_cex(self) -> None:
        """Invalidate cached CEX mid immediately on WebSocket disconnect so reconnects never hallucinate shocks."""
        self._cex_mid = 0.0
        self._cex_ms = 0

    def impulse_bps(self, ts_ms: int, hl_mid: float) -> float:
        """Return instantaneous CEX-minus-HL move (bps) net of slow EWMA cross-venue basis."""
        if self._cex_mid <= 0 or hl_mid <= 0 or (ts_ms - self._cex_ms) > self.max_cex_age_ms:
            return 0.0
        raw_bps = (self._cex_mid - hl_mid) / hl_mid * 1e4
        # Ignore insane stale/mismatched symbols (> 5%)
        if abs(raw_bps) > 500.0:
            return 0.0
        if self._basis_bps is None:
            self._basis_bps = raw_bps
            self._last_update_ms = int(ts_ms)
            return 0.0
        impulse = raw_bps - self._basis_bps
        dt_sec = max(0.0, (ts_ms - (self._last_update_ms if self._last_update_ms is not None else ts_ms)) / 1000.0)
        alpha = 1.0 - math.exp(-math.log(2.0) * dt_sec / self.basis_half_life_sec)
        self._basis_bps = (1.0 - alpha) * self._basis_bps + alpha * raw_bps
        self._last_update_ms = int(ts_ms)
        return impulse


class CrossVenueLeadLagGuard:
    """Multi-coin cross-venue / cross-builder lead-lag guard for sub-second MM quote protection."""

    def __init__(
        self,
        *,
        pull_threshold_bps: float = 1.0,
        basis_half_life_sec: float = 45.0,
        max_ref_age_ms: int = 5_000,
    ) -> None:
        self.pull_threshold_bps = max(0.0, float(pull_threshold_bps))
        self.basis_half_life_sec = max(5.0, float(basis_half_life_sec))
        self.max_ref_age_ms = max(250, int(max_ref_age_ms))
        self._estimators: dict[str, LeadLagEstimator] = {}

    def _get(self, coin: str) -> LeadLagEstimator:
        est = self._estimators.get(coin)
        if est is None:
            est = LeadLagEstimator(
                basis_half_life_sec=self.basis_half_life_sec,
                max_cex_age_ms=self.max_ref_age_ms,
            )
            self._estimators[coin] = est
        return est

    def update_reference(self, coin: str, ts_ms: int, ref_mid: float) -> None:
        if math.isfinite(ref_mid) and ref_mid > 0.0:
            self._get(coin).update_cex(int(ts_ms), float(ref_mid))

    def clear_reference(self, coin: str) -> None:
        est = self._estimators.get(coin)
        if est is not None:
            est.clear_cex()

    def clear_all(self) -> None:
        for est in self._estimators.values():
            est.clear_cex()

    def is_active(self, coin: str, ts_ms: int) -> bool:
        est = self._estimators.get(coin)
        return bool(est is not None and est._cex_mid > 0.0 and (int(ts_ms) - est._cex_ms) <= est.max_cex_age_ms)

    def basis_bps(self, coin: str) -> float | None:
        est = self._estimators.get(coin)
        return est._basis_bps if est is not None else None

    def evaluate(self, coin: str, ts_ms: int, hl_mid: float) -> tuple[float, bool]:
        """Return ``(lead_impulse_bps, should_pull_exposed_side)`` for ``coin``."""
        est = self._estimators.get(coin)
        if est is None:
            return 0.0, False
        imp = est.impulse_bps(int(ts_ms), float(hl_mid))
        pulled = bool(self.pull_threshold_bps > 0.0 and abs(imp) >= self.pull_threshold_bps)
        return imp, pulled

    def to_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for coin, est in self._estimators.items():
            if est._basis_bps is not None:
                out[coin] = {
                    "basis_bps": round(float(est._basis_bps), 6),
                    "last_update_ms": int(est._last_update_ms or 0),
                }
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for coin, entry in state.items():
            if not isinstance(entry, dict):
                continue
            b_raw = entry.get("basis_bps")
            if b_raw is None:
                continue
            try:
                b_val = float(b_raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(b_val):
                est = self._get(str(coin))
                est._basis_bps = b_val
                est._last_update_ms = int(entry.get("last_update_ms") or 0) or None


class OrderFlowToxicityEstimator:
    """Rolling trade-flow imbalance (VPIN proxy) over public ``trades`` stream.

    Detects one-sided aggressive sweeps before fills accumulate adverse markout:
    ``vpin = |V_buy - V_sell| / (V_buy + V_sell)`` in ``[0, 1]`` once rolling notional
    reaches ``min_volume_usd``.
    """

    def __init__(self, *, window_sec: float = 15.0, min_volume_usd: float = 2_500.0) -> None:
        self.window_ms = max(1_000, int(round(window_sec * 1000.0)))
        self.min_volume_usd = max(1.0, float(min_volume_usd))
        self._events: list[tuple[int, float, float]] = []  # (ts_ms, buy_usd, sell_usd)

    def _prune(self, now_ms: int) -> None:
        cutoff = now_ms - self.window_ms
        if self._events and self._events[0][0] < cutoff:
            self._events = [e for e in self._events if e[0] >= cutoff]

    def update(self, ts_ms: int, side: str, notional_usd: float) -> None:
        if not math.isfinite(notional_usd) or notional_usd <= 0:
            return
        s = str(side).upper()
        if s in {"B", "BUY"}:
            self._events.append((int(ts_ms), float(notional_usd), 0.0))
        elif s in {"A", "S", "SELL"}:
            self._events.append((int(ts_ms), 0.0, float(notional_usd)))
        self._prune(int(ts_ms))

    def vpin(self, now_ms: int) -> float:
        self._prune(int(now_ms))
        buy_v = sum(e[1] for e in self._events)
        sell_v = sum(e[2] for e in self._events)
        tot = buy_v + sell_v
        if tot < self.min_volume_usd:
            return 0.0
        return abs(buy_v - sell_v) / tot

    def signed_vpin(self, now_ms: int) -> float:
        """Signed trade-flow imbalance ``(V_buy - V_sell) / (V_buy + V_sell)`` in ``[-1, 1]``."""
        self._prune(int(now_ms))
        buy_v = sum(e[1] for e in self._events)
        sell_v = sum(e[2] for e in self._events)
        tot = buy_v + sell_v
        if tot < self.min_volume_usd:
            return 0.0
        return (buy_v - sell_v) / tot


def compute_informed_flow_surcharge(
    *,
    signed_vpin: float = 0.0,
    rolling_markout_5s_bps: float | None = None,
    lead_impulse_bps: float = 0.0,
    expected_adverse_move_bps: float = 4.0,
    max_alpha_tox: float = 0.80,
) -> tuple[float, float, float]:
    """Compute continuous Broker-Trader informed-flow share and asymmetric half-spread surcharges.

    Derives an informed-flow probability ``alpha_tox in [0, max_alpha_tox]`` from signed VPIN,
    rolling post-fill markout, and CEX lead-lag impulse, then maps the analytical adverse-selection
    term ``(alpha_tox / (1 - alpha_tox)) * E[Delta S_adv]`` asymmetrically onto the vulnerable side
    while keeping the passive inventory-unloading side closer to BBO.
    """
    sv = max(-1.0, min(1.0, float(signed_vpin))) if math.isfinite(signed_vpin) else 0.0
    li = float(lead_impulse_bps) if math.isfinite(lead_impulse_bps) else 0.0
    mk_neg = (
        max(0.0, -float(rolling_markout_5s_bps))
        if (rolling_markout_5s_bps is not None and math.isfinite(rolling_markout_5s_bps))
        else 0.0
    )
    cap_alpha = min(0.95, max(0.05, float(max_alpha_tox)))
    raw_alpha = 0.55 * abs(sv) + 0.35 * min(1.0, mk_neg / 12.0) + 0.25 * min(1.0, abs(li) / 6.0)
    alpha_tox = min(cap_alpha, max(0.0, raw_alpha))
    if alpha_tox <= 1e-9:
        return 0.0, 0.0, 0.0

    base_surcharge = (alpha_tox / max(1.0 - alpha_tox, 0.05)) * max(0.0, float(expected_adverse_move_bps))
    # Signed directional pressure in [-1, +1]: > 0 means toxic buy flow (ask vulnerable), < 0 sell flow (bid vulnerable)
    dir_raw = 0.65 * sv + 0.35 * max(-1.0, min(1.0, li / 4.0))
    d_flow = max(-1.0, min(1.0, dir_raw))
    if d_flow >= 0.0:
        ask_add = base_surcharge * (1.0 + d_flow)
        bid_add = base_surcharge * max(0.0, 1.0 - d_flow) * 0.35
    else:
        bid_add = base_surcharge * (1.0 + abs(d_flow))
        ask_add = base_surcharge * max(0.0, 1.0 - abs(d_flow)) * 0.35
    return round(alpha_tox, 4), round(bid_add, 4), round(ask_add, 4)


def compute_adaptive_action_interval_ms(
    base_interval_ms: int,
    api_reqs: int,
    volume_usd: float,
    *,
    free_buffer_reqs: int = 40,
    is_growth_mode: bool = False,
) -> int:
    """Dynamically slow calm requotes as address API usage approaches HyperCore's rate-limit budget.

    Standard HyperCore markets grant ``1 request per 1 USDC`` traded; HIP-3 **Growth Mode** applies
    a ``-90%`` fee/volume scale so every ``$1`` traded contributes only ``0.1`` request quota
    (effective ``1 req / 10 USDC``).
    """
    base = max(50, int(base_interval_ms))
    if api_reqs <= free_buffer_reqs:
        return base
    vol_weight = 0.1 if is_growth_mode else 1.0
    effective_vol = max(float(volume_usd) * vol_weight, 1.0)
    ratio = (api_reqs - free_buffer_reqs) / effective_vol
    if ratio >= 1.2:
        return base * 8
    if ratio >= 0.9:
        return base * 4
    if ratio >= 0.6:
        return base * 2
    return base


# --------------------------------------------------------------------------- Avellaneda–Stoikov core


def compute_funding_settlement_overlay_bps(
    ts_ms: int,
    funding_apr_pct: float,
    *,
    apr_threshold: float = 25.0,
    skew_bps: float = 2.5,
) -> float:
    """Return fair-price tilt (bps) during Hyperliquid's ``:59 -> :05`` hourly funding window.

    Based on the 17-day / 17,874-event OOS study (``hl_funding_settlement_study.py``):
    extreme negative funding (``APR <= -25%``) exhibits a statistically significant ``-2.3..-3.8 bps``
    post-``:00`` harvester unwind drop, and overheated positive funding (``APR >= +25%``) leans
    bearish across settlement. Shifting MM quotes downward during ``:59 -> :05`` captures this
    execution-timing edge with zero additional fees.
    """
    if skew_bps <= 0 or not math.isfinite(funding_apr_pct):
        return 0.0
    sec_in_hour = (int(ts_ms) // 1000) % 3600
    thr = abs(apr_threshold)
    sk = abs(skew_bps)
    if sec_in_hour >= 3540:  # :59:00 .. :59:59 UTC (pre-settlement: collect funding, avoid paying it!)
        if funding_apr_pct <= -thr:
            return +sk  # shorts pay longs at :00 -> tilt fair price UP to discourage new shorts & favor long fills
        if funding_apr_pct >= thr:
            return -sk  # longs pay shorts at :00 -> tilt fair price DOWN to discourage new longs & favor short fills
        return 0.0
    if sec_in_hour < 300:  # :00:00 .. :04:59 UTC (post-settlement harvester unwind drop)
        if funding_apr_pct <= -thr or funding_apr_pct >= thr:
            return -sk
    return 0.0


def fetch_open_orders_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``openOrders`` for ``account_address``, or ``None`` when the response is not a valid list.

    Callers must skip order-tracking reconciliation on ``None``: treating an error payload (dict /
    null / HTTP error) as "no live orders" would drop every tracked quote and re-place duplicates.
    """
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "openOrders", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [o for o in payload if isinstance(o, dict)]


def fetch_user_fills_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``userFills`` for ``account_address``, or ``None`` when the response is not a valid HTTP 200 list."""
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "userFills", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [fl for fl in payload if isinstance(fl, dict)]


def fetch_clearinghouse_state_checked(
    http: httpx.Client,
    account_address: str,
    *,
    retries: int = 3,
    backoff_sec: float = 0.05,
) -> dict[str, Any] | None:
    """Fetch verified ``clearinghouseState`` (requiring HTTP 200 and ``assetPositions`` list)."""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            resp = http.post(TESTNET_INFO_URL, json={"type": "clearinghouseState", "user": account_address})
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("assetPositions"), list):
                    return payload
        except Exception:
            pass
        if attempt + 1 < attempts and backoff_sec > 0:
            time.sleep(backoff_sec)
    return None


def _is_ambiguous_order_status(status: str) -> bool:
    """True when an order response did not carry a definite acceptance OID or explicit exchange error."""
    s = str(status or "").strip()
    if s in {"resting", "filled", "simulated_alo", "simulated_modify"}:
        return False
    if s.startswith("error:"):
        return False
    return True


def _adopt_matching_open_orders_for_cleanup(
    coin: str,
    ambiguous: list[dict[str, Any]],
    oo: list[dict[str, Any]],
    all_mm_oids: set[int],
) -> None:
    """Ensure any untracked resting order from an ambiguous submission is added to ``all_mm_oids``."""
    if not ambiguous or not oo:
        return
    for o in oo:
        if not isinstance(o, dict) or str(o.get("coin") or "") != coin or o.get("oid") is None:
            continue
        try:
            oid = int(o["oid"])
        except (TypeError, ValueError):
            continue
        if oid in all_mm_oids:
            continue
        raw_side = str(o.get("side") or "").upper()
        o_side = "buy" if raw_side in {"B", "BUY"} else ("sell" if raw_side in {"A", "S", "SELL"} else "")
        try:
            o_px = float(o.get("limitPx", o.get("px", o.get("limit_px", 0.0))) or 0.0)
            o_sz = float(o.get("sz", o.get("origSz", 0.0)) or 0.0)
        except (TypeError, ValueError):
            continue
        o_ts = o.get("timestamp")
        for sub in ambiguous:
            if o_side != sub["side"]:
                continue
            if isinstance(o_ts, (int, float)) and o_ts > 0 and int(o_ts) < int(sub["ts_ms"]) - 5_000:
                continue
            if abs(o_px - sub["px"]) <= max(1e-8, 1e-5 * sub["px"]) and 0 < o_sz <= sub["sz"] * (1.0 + 1e-4):
                all_mm_oids.add(oid)
                break


def _reconcile_ambiguous_submissions(
    coin: str,
    ambiguous: list[dict[str, Any]],
    *,
    oo: list[dict[str, Any]],
    uf: list[dict[str, Any]],
    active_orders: dict[str, dict[str, Any]],
    all_mm_oids: set[int],
    started_ms: int,
) -> int:
    """Reconcile timed-out/ambiguous ALO placements against verified ``openOrders`` and ``userFills``."""
    if not ambiguous:
        return 0
    adopted = 0
    for sub in ambiguous:
        side_k = str(sub["side"])
        sub_px = float(sub["px"])
        sub_sz = float(sub["sz"])
        sub_ts = int(sub["ts_ms"])
        matched_oid: int | None = None
        for o in oo:
            if not isinstance(o, dict) or str(o.get("coin") or "") != coin or o.get("oid") is None:
                continue
            try:
                oid = int(o["oid"])
            except (TypeError, ValueError):
                continue
            if oid in all_mm_oids:
                continue
            raw_side = str(o.get("side") or "").upper()
            o_side = "buy" if raw_side in {"B", "BUY"} else ("sell" if raw_side in {"A", "S", "SELL"} else "")
            if o_side != side_k:
                continue
            o_ts = o.get("timestamp")
            if isinstance(o_ts, (int, float)) and o_ts > 0 and int(o_ts) < sub_ts - 5_000:
                continue
            try:
                o_px = float(o.get("limitPx", o.get("px", o.get("limit_px", 0.0))) or 0.0)
                o_sz = float(o.get("sz", o.get("origSz", 0.0)) or 0.0)
                o_orig = float(o.get("origSz", o_sz) or o_sz)
            except (TypeError, ValueError):
                continue
            if (
                abs(o_px - sub_px) <= max(1e-8, 1e-5 * sub_px)
                and 0 < o_sz <= sub_sz * (1.0 + 1e-4)
                and o_orig <= sub_sz * (1.0 + 1e-4)
            ):
                matched_oid = oid
                all_mm_oids.add(oid)
                active_orders[side_k] = {
                    "oid": oid,
                    "px": o_px,
                    "sz": o_sz,
                    "reduce_only": bool(o.get("reduceOnly", sub["reduce_only"])),
                }
                adopted += 1
                break
        if matched_oid is not None:
            continue
        min_fill_ms = max(started_ms - 5_000, sub_ts - 2_000)
        for fl in uf:
            if not isinstance(fl, dict) or str(fl.get("coin") or "") != coin or fl.get("oid") is None:
                continue
            try:
                f_oid = int(fl["oid"])
                f_time = int(fl.get("time", 0) or 0)
                f_px = float(fl.get("px", 0.0) or 0.0)
                f_sz = abs(float(fl.get("sz", 0.0) or 0.0))
            except (TypeError, ValueError):
                continue
            if f_oid in all_mm_oids or f_time < min_fill_ms or f_px <= 0 or f_sz <= 0:
                continue
            f_side = "buy" if str(fl.get("side") or "").upper() in {"B", "BUY"} else "sell"
            if f_side != side_k or f_sz > sub_sz * (1.0 + 1e-4):
                continue
            px_ok = (f_px <= sub_px * (1.0 + 1e-5)) if side_k == "buy" else (f_px >= sub_px * (1.0 - 1e-5))
            if px_ok:
                all_mm_oids.add(f_oid)
                adopted += 1
                break
    ambiguous.clear()
    return adopted


MAX_BOOK_STALENESS_FOR_DMS_SEC = 10.0


def _hl_price_tick(px: float, sz_decimals: int) -> float:
    """Minimum Hyperliquid perp price tick at ``px`` for ``sz_decimals``."""
    if not math.isfinite(px) or px <= 0:
        return 1e-6
    if px >= 100_000:
        return 1.0
    max_dec = max(0, 6 - int(sz_decimals))
    magnitude = math.floor(math.log10(px))
    sig_dec = max(0, 4 - magnitude)
    decimals = min(max_dec, sig_dec)
    return float(10.0 ** (-decimals))


def reduce_only_is_valid(side: str, sz: float, account_position_sz: float) -> bool:
    """True when a ``side`` order of ``sz`` only reduces the signed *account* position."""
    if sz <= 0:
        return False
    if side == "sell":
        return account_position_sz >= sz - 1e-12
    return account_position_sz <= -sz + 1e-12


def compute_as_quotes(
    book: L2BookSnapshot,
    spec: AssetSpec,
    *,
    inventory_sz: float,
    sigma_tau_bps: float,
    params: ASParams = ASParams(),
    toxicity_mult: float = 1.0,
    lead_impulse_bps: float = 0.0,
    portfolio_other_inv_usd: float = 0.0,
    funding_overlay_bps: float = 0.0,
    funding_rate_1h_bps: float = 0.0,
    account_position_sz: float | None = None,
    signed_vpin: float = 0.0,
    rolling_markout_5s_bps: float | None = None,
    tkan_tilt_bps: float = 0.0,
    tkan_decayed: bool = False,
    liq_cascade_bias: float = 0.0,
    depth_toxicity_bps: float = 0.0,
    calibrated_min_half_spread_bps: float = 0.0,
    rolling_median_half_spread_bps: float | None = None,
    session_vol_mult: float = 1.0,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    h6_stress_bias: float = 0.0,
    conditional_ev_cal: ConditionalMMCalibration | None = None,
    conditional_ev_use_adverse: bool = True,
    conditional_ev_grid_points: int = 9,
    ewma_sigma_1s_bps: float | None = None,
) -> MMQuoteDecision:
    """Compute Avellaneda–Stoikov reservation price, optimal spread, and post-only ALO quotes.

    Supports external CEX lead-lag fair-price shifting & toxic-side pulling, cross-asset
    portfolio beta inventory coupling, and hourly ``:59->:05`` funding-unwind overlay.

    ``inventory_sz`` is the MM *session* inventory (drives skew and caps). The exchange applies
    ``reduceOnly`` to the *account* position, which on a shared address also holds other engines'
    inventory; pass ``account_position_sz`` so the unwind side is only flagged reduce-only when it
    actually reduces the account position (otherwise Hyperliquid rejects it and the MM sticks).
    """
    mid_px = book.mid_px
    best_bid = book.best_bid
    best_ask = book.best_ask
    book_coin = book.coin
    book_spread_bps = book.book_spread_bps
    sz_decimals = spec.sz_decimals

    if (
        not (mid_px > 0.0 and mid_px - mid_px == 0.0)
        or not (best_bid > 0.0 and best_bid - best_bid == 0.0)
        or not (best_ask > 0.0 and best_ask - best_ask == 0.0)
        or book_spread_bps - book_spread_bps != 0.0
    ):
        safe_mid = mid_px if (mid_px > 0.0 and mid_px - mid_px == 0.0) else 0.0
        safe_sig = sigma_tau_bps if (sigma_tau_bps >= 0.0 and math.isfinite(sigma_tau_bps)) else 0.0
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=safe_mid,
            fair_px=safe_mid,
            reservation_px=safe_mid,
            sigma_tau_bps=safe_sig,
            q_norm=0.0,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="invalid_book_prices",
        )
    if sigma_tau_bps != sigma_tau_bps or (sigma_tau_bps < 0.0 and not math.isfinite(sigma_tau_bps)):
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=mid_px,
            reservation_px=mid_px,
            sigma_tau_bps=0.0,
            q_norm=0.0,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="non_finite_sigma",
        )
    if sigma_tau_bps < 0.0:
        sigma_tau_bps = 0.0
    if inventory_sz - inventory_sz != 0.0:
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=mid_px,
            reservation_px=mid_px,
            sigma_tau_bps=sigma_tau_bps if math.isfinite(sigma_tau_bps) else 0.0,
            q_norm=0.0,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="non_finite_inventory",
        )

    other_inv = portfolio_other_inv_usd if (portfolio_other_inv_usd - portfolio_other_inv_usd == 0.0) else 0.0
    lead_imp = lead_impulse_bps if (lead_impulse_bps - lead_impulse_bps == 0.0) else 0.0
    fund_overlay = funding_overlay_bps if (funding_overlay_bps - funding_overlay_bps == 0.0) else 0.0
    raw_micro = book.microprice
    micro_px = raw_micro if (raw_micro > 0.0 and raw_micro - raw_micro == 0.0) else mid_px
    raw_imb5 = book.imbalance5
    imb5 = raw_imb5 if (raw_imb5 - raw_imb5 == 0.0) else 0.0

    dvol_spread_mult = 1.0
    dvol_inv_scale = 1.0
    if (btc_dvol is not None or btc_dvol_24h_ratio is not None) and is_crypto_dvol_sensitive_coin(book_coin):
        dvol_ok = btc_dvol is not None and btc_dvol > 0.0 and btc_dvol - btc_dvol == 0.0
        ratio_ok = (
            btc_dvol_24h_ratio is not None
            and btc_dvol_24h_ratio > 0.0
            and btc_dvol_24h_ratio - btc_dvol_24h_ratio == 0.0
        )
        if dvol_ok and btc_dvol > 75.0:  # type: ignore[operator]
            inv_u_halt = inventory_sz * mid_px
            max_i_halt = params.max_inventory_usd
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=micro_px,
                reservation_px=micro_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=inv_u_halt / (max_i_halt if max_i_halt > 1.0 else 1.0),
                skew_bps=0.0,
                half_spread_bps=0.0,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason=f"btc_dvol_halt:{btc_dvol:.1f}>75",
            )
        if (dvol_ok and btc_dvol > 60.0) or (ratio_ok and btc_dvol_24h_ratio > 1.15):  # type: ignore[operator]
            dvol_spread_mult = 2.0
            dvol_inv_scale = 0.25

    warn_sig1s = params.asset_vol_warn_sigma_1s_bps
    halt_sig1s = params.asset_vol_halt_sigma_1s_bps
    if (halt_sig1s > 0.0 or warn_sig1s > 0.0) and not is_crypto_dvol_sensitive_coin(book_coin):
        if ewma_sigma_1s_bps is not None and ewma_sigma_1s_bps > 0.0 and ewma_sigma_1s_bps - ewma_sigma_1s_bps == 0.0:
            sig_1s = ewma_sigma_1s_bps
        else:
            h_s = params.horizon_sec if params.horizon_sec > 0.0 else 30.0
            sig_1s = sigma_tau_bps / math.sqrt(h_s)
        if halt_sig1s > 0.0 and sig_1s > halt_sig1s:
            inv_u_halt = inventory_sz * mid_px
            max_i_halt = params.max_inventory_usd
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=micro_px,
                reservation_px=micro_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=inv_u_halt / (max_i_halt if max_i_halt > 1.0 else 1.0),
                skew_bps=0.0,
                half_spread_bps=0.0,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason=f"asset_vol_halt:{sig_1s:.2f}>{halt_sig1s:.2f}",
            )
        if warn_sig1s > 0.0 and sig_1s > warn_sig1s:
            if dvol_spread_mult < 2.0:
                dvol_spread_mult = 2.0
            if dvol_inv_scale > 0.25:
                dvol_inv_scale = 0.25

    inv_usd = inventory_sz * mid_px
    eff_inv_usd = inv_usd if other_inv == 0.0 else (inv_usd + params.portfolio_beta_coupling * other_inv)
    max_inv_usd = params.max_inventory_usd * dvol_inv_scale
    q_norm = eff_inv_usd / (max_inv_usd if max_inv_usd > 1.0 else 1.0)
    max_lead_shift = params.max_lead_shift_bps
    lead_shift = params.lead_beta * lead_imp
    if lead_shift > max_lead_shift:
        lead_shift = max_lead_shift
    elif lead_shift < -max_lead_shift:
        lead_shift = -max_lead_shift
    tkan_w = params.tkan_tilt_weight
    raw_tkan = float(tkan_tilt_bps) * float(tkan_w) if ((tkan_tilt_bps - tkan_tilt_bps == 0.0) and (tkan_w - tkan_w == 0.0)) else 0.0
    tkan_shift = raw_tkan
    if tkan_shift > max_lead_shift:
        tkan_shift = max_lead_shift
    elif tkan_shift < -max_lead_shift:
        tkan_shift = -max_lead_shift
    cont_fund_skew = 0.0
    cf_beta = params.continuous_funding_skew_beta
    if cf_beta > 0.0 and funding_rate_1h_bps != 0.0 and (funding_rate_1h_bps - funding_rate_1h_bps == 0.0):
        cont_fund_skew = -cf_beta * funding_rate_1h_bps
        max_cf = params.max_continuous_funding_skew_bps
        if cont_fund_skew > max_cf:
            cont_fund_skew = max_cf
        elif cont_fund_skew < -max_cf:
            cont_fund_skew = -max_cf
    fair_px = micro_px * (
        1.0 + (params.obi_tilt_bps * imb5 + lead_shift + tkan_shift + fund_overlay + cont_fund_skew) * 1e-4
    )

    # Pre-quote circuit breakers
    if (
        params.hip3_growth_only
        and params.maker_fee_bps > 0.0
        and not (spec.growth_mode or (params.hip3_growth_mode and is_hip3_growth_market(book_coin)))
    ):
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=fair_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason=f"non_hip3_growth_fee_excluded:{book_coin}:{params.maker_fee_bps:.2f}bps",
        )
    if params.tkan_halt_on_decay and tkan_decayed:
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=fair_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="tkan_alpha_decayed",
        )
    min_bk_sp = params.min_book_spread_bps
    if params.exclude_compressed_majors:
        coin_u = book_coin.strip().upper()
        req_sp = min_bk_sp if min_bk_sp > 5.0 else 5.0
        if any(coin_u == c.upper() for c in params.compressed_major_coins) and book_spread_bps < req_sp:
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=fair_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=0.0,
                half_spread_bps=0.0,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason=f"compressed_major_excluded:{book_coin}:{book_spread_bps:.2f}bps",
            )
    eff_min_bk_sp = min_bk_sp
    cal_floor_valid = calibrated_min_half_spread_bps > 0.0 and calibrated_min_half_spread_bps - calibrated_min_half_spread_bps == 0.0
    if params.require_book_half_spread_ge_calibrated and cal_floor_valid:
        eff_med_half = (
            rolling_median_half_spread_bps
            if (
                rolling_median_half_spread_bps is not None
                and rolling_median_half_spread_bps > 0.0
                and rolling_median_half_spread_bps - rolling_median_half_spread_bps == 0.0
            )
            else (0.5 * book_spread_bps)
        )
        if eff_med_half < calibrated_min_half_spread_bps:
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=fair_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=0.0,
                half_spread_bps=0.0,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason=f"compressed_book_spread:{eff_med_half:.2f}bps<{calibrated_min_half_spread_bps:.2f}bps",
            )
    else:
        if (
            min_bk_sp > 0.0
            and params.fee_scale_min_book_spread
            and (spec.growth_mode or (params.hip3_growth_mode and is_hip3_growth_market(book_coin)))
        ):
            fee_min_sp = 2.0 * HIP3_GROWTH_MAKER_FEE_BPS + 0.5
            if fee_min_sp < 0.8:
                fee_min_sp = 0.8
            if fee_min_sp < eff_min_bk_sp:
                eff_min_bk_sp = fee_min_sp
        if eff_min_bk_sp > 0.0 and book_spread_bps < eff_min_bk_sp:
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=fair_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=0.0,
                half_spread_bps=0.0,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason=f"compressed_book_spread:{book_spread_bps:.2f}bps<{eff_min_bk_sp:.2f}bps",
            )
    if book_spread_bps > params.max_book_spread_bps:
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=fair_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason=f"wide_book_spread:{book_spread_bps:.1f}bps>{params.max_book_spread_bps:.1f}bps",
        )
    if sigma_tau_bps > params.vol_halt_sigma_bps:
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=fair_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=0.0,
            half_spread_bps=0.0,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason=f"high_volatility:{sigma_tau_bps:.1f}bps>{params.vol_halt_sigma_bps:.1f}bps",
        )

    eff_sigma = sigma_tau_bps
    if eff_sigma < params.min_sigma_bps:
        eff_sigma = params.min_sigma_bps
    if eff_sigma > params.max_sigma_bps:
        eff_sigma = params.max_sigma_bps
    gamma = params.gamma
    if gamma < 0.0:
        gamma = 0.0
    kappa = params.kappa
    if kappa < 1e-4:
        kappa = 1e-4
    # Avellaneda-Stoikov HJB dimensional consistency: reservation skew uses inventory in order-lot
    # units q_lots = (eff_inv_usd - target_inv_usd) / base_order_usd with the same gamma as total_spread_bps,
    # optionally centering equilibrium inventory q*_fund toward the funding-receiving side.
    base_order_usd = params.base_order_usd
    order_unit_usd = base_order_usd if base_order_usd > 1.0 else 1.0
    target_inv_usd = 0.0
    f_share = params.funding_target_inventory_share
    if f_share > 0.0 and funding_rate_1h_bps != 0.0 and (funding_rate_1h_bps - funding_rate_1h_bps == 0.0):
        # HIP-3 US equity negative-funding spikes are 1h session/oracle artifacts that flip back positive:
        # restrict HIP-3 US equity funding-skew strictly to SHORT+ (positive funding >= 30% APR).
        is_hip3_eq_f = (":" in book_coin) and _is_hip3_us_equity_ticker(book_coin)
        if not (is_hip3_eq_f and funding_rate_1h_bps < 0.0):
            abs_apr_est = (funding_rate_1h_bps if funding_rate_1h_bps >= 0.0 else -funding_rate_1h_bps) * 87.6
            min_f_apr = (
                30.0
                if (is_hip3_eq_f and params.funding_target_inventory_min_apr_pct < 30.0)
                else params.funding_target_inventory_min_apr_pct
            )
            if abs_apr_est >= min_f_apr:
                ramp = abs_apr_est / 40.0
                if ramp > 1.0:
                    ramp = 1.0
                if f_share > 0.75:
                    f_share = 0.75
                target_inv_usd = (-1.0 if funding_rate_1h_bps > 0.0 else 1.0) * f_share * max_inv_usd * ramp
    q_lots = (eff_inv_usd - target_inv_usd) / order_unit_usd
    max_inv_or_unit = max_inv_usd if max_inv_usd > order_unit_usd else order_unit_usd
    max_lots_cap = 1.5 * max_inv_or_unit / order_unit_usd
    if max_lots_cap < 1.5:
        max_lots_cap = 1.5
    q_lots_clamped = q_lots
    if q_lots_clamped > max_lots_cap:
        q_lots_clamped = max_lots_cap
    elif q_lots_clamped < -max_lots_cap:
        q_lots_clamped = -max_lots_cap

    # 1. Reservation price offset (bps): delta_r = -q_lots * gamma * sigma^2 (+ H2 liquidation magnet skew)
    liq_bias = float(liq_cascade_bias) if (liq_cascade_bias - liq_cascade_bias == 0.0) else 0.0
    if liq_bias < -1.0:
        liq_bias = -1.0
    elif liq_bias > 1.0:
        liq_bias = 1.0
    eff_sigma2 = eff_sigma * eff_sigma
    max_half_sp = params.max_half_spread_bps
    skew_bps = -q_lots_clamped * gamma * eff_sigma2 + liq_bias * 3.0
    # Cap skew so quotes never collapse past sanity bounds
    if skew_bps > max_half_sp:
        skew_bps = max_half_sp
    elif skew_bps < -max_half_sp:
        skew_bps = -max_half_sp
    reservation_px = fair_px * (1.0 + skew_bps * 1e-4)

    # 2. Optimal total spread (bps): delta = gamma * sigma^2 + (2 / gamma) * ln(1 + gamma / kappa)
    if gamma < 1e-9:
        adverse_term = 2.0 / kappa
    else:
        adverse_term = (2.0 / gamma) * math.log(1.0 + gamma / kappa)
    tox_mult = toxicity_mult if toxicity_mult > 1.0 else 1.0
    sv_mult = (session_vol_mult if session_vol_mult > 1.0 else 1.0) * dvol_spread_mult
    total_spread_bps = (gamma * eff_sigma2 + adverse_term) * tox_mult

    is_growth = params.hip3_growth_mode
    eff_maker_fee = params.effective_maker_fee_bps()
    eff_fee_floor = eff_maker_fee + params.min_edge_bps
    min_half_sp = params.min_half_spread_bps
    fee_floor = (
        eff_fee_floor
        if (is_growth and eff_fee_floor <= min_half_sp)
        else (min_half_sp if min_half_sp > eff_fee_floor else eff_fee_floor)
    )
    if depth_toxicity_bps > 0.0 and (depth_toxicity_bps - depth_toxicity_bps == 0.0):
        d_floor = eff_maker_fee + depth_toxicity_bps
        if d_floor > fee_floor:
            fee_floor = d_floor
    if (
        calibrated_min_half_spread_bps > fee_floor
        and calibrated_min_half_spread_bps - calibrated_min_half_spread_bps == 0.0
    ):
        fee_floor = calibrated_min_half_spread_bps
    if (
        params.enable_markout_spread_widening
        and rolling_markout_5s_bps is not None
        and (rolling_markout_5s_bps - rolling_markout_5s_bps == 0.0)
        and rolling_markout_5s_bps < params.markout_widen_trigger_bps
    ):
        widen_add = (params.markout_widen_trigger_bps - rolling_markout_5s_bps) * params.markout_widen_slope
        if widen_add > params.markout_widen_max_bps:
            widen_add = params.markout_widen_max_bps
        if widen_add > 0.0:
            fee_floor += widen_add
    eff_max_half_sp = max_half_sp if max_half_sp >= (fee_floor * sv_mult) else (fee_floor * sv_mult)
    base_half_spread_bps = 0.5 * total_spread_bps
    if base_half_spread_bps < fee_floor:
        base_half_spread_bps = fee_floor
    base_half_spread_bps *= sv_mult
    if base_half_spread_bps > eff_max_half_sp:
        base_half_spread_bps = eff_max_half_sp
    eff_quote_pause_cap = params.max_quoting_half_spread_bps
    if eff_quote_pause_cap > 0.0 and params.max_quoting_half_spread_book_mult > 0.0:
        ref_book_half = (
            rolling_median_half_spread_bps
            if (rolling_median_half_spread_bps is not None and rolling_median_half_spread_bps > 0.0)
            else (0.5 * book_spread_bps)
        )
        if ref_book_half > 0.0:
            rel_pause_cap = params.max_quoting_half_spread_book_mult * ref_book_half
            if params.max_quoting_half_spread_hard_cap_bps > 0.0 and rel_pause_cap > params.max_quoting_half_spread_hard_cap_bps:
                rel_pause_cap = params.max_quoting_half_spread_hard_cap_bps
            if rel_pause_cap > eff_quote_pause_cap:
                eff_quote_pause_cap = rel_pause_cap
    if eff_quote_pause_cap > 0.0 and (base_half_spread_bps / sv_mult) > eff_quote_pause_cap:
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=reservation_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=skew_bps,
            half_spread_bps=base_half_spread_bps,
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="wide_spread_adverse_pause",
        )

    if signed_vpin > 1e-9 or signed_vpin < -1e-9 or rolling_markout_5s_bps is not None:
        exp_adv = 0.5 * adverse_term
        if exp_adv < 2.0:
            exp_adv = 2.0
        alpha_tox, bid_add_bps, ask_add_bps = compute_informed_flow_surcharge(
            signed_vpin=signed_vpin,
            rolling_markout_5s_bps=rolling_markout_5s_bps,
            lead_impulse_bps=lead_imp,
            expected_adverse_move_bps=exp_adv,
        )
    else:
        alpha_tox, bid_add_bps, ask_add_bps = 0.0, 0.0, 0.0
    if liq_bias < 0.0:
        bid_add_bps += (-liq_bias) * 4.0
    elif liq_bias > 0.0:
        ask_add_bps += liq_bias * 4.0
    tkan_asym = params.tkan_asymmetric_widen_mult
    if tkan_asym > 0.0 and tkan_shift != 0.0:
        if tkan_shift > 0.0:
            ask_add_bps += tkan_shift * tkan_asym
        else:
            bid_add_bps += (-tkan_shift) * tkan_asym
    lead_pull_bps = params.lead_pull_bps
    if (not is_growth or params.enable_hip3_growth_lead_widening) and lead_pull_bps > 0.0:
        abs_lead = lead_imp if lead_imp >= 0.0 else -lead_imp
        if abs_lead >= 0.5 * lead_pull_bps:
            if lead_imp > 0.0:
                ask_add_bps += abs_lead
            elif lead_imp < 0.0:
                bid_add_bps += abs_lead

    bid_half_spread_bps = base_half_spread_bps + bid_add_bps
    if bid_half_spread_bps < fee_floor:
        bid_half_spread_bps = fee_floor
    if bid_half_spread_bps > eff_max_half_sp:
        bid_half_spread_bps = eff_max_half_sp
    ask_half_spread_bps = base_half_spread_bps + ask_add_bps
    if ask_half_spread_bps < fee_floor:
        ask_half_spread_bps = fee_floor
    if ask_half_spread_bps > eff_max_half_sp:
        ask_half_spread_bps = eff_max_half_sp

    # Never push the inventory-unloading quote out into the 10-15 bps toxic sweep zone:
    # keep the unloading side tight near BBO (1.3-2.0 bps) while widening/pausing the accumulating side.
    has_tox_widen = tox_mult > 1.001 or depth_toxicity_bps > 0.0 or bid_add_bps > 0.0 or ask_add_bps > 0.0
    if params.tighten_unloading_quote_on_inventory or has_tox_widen:
        unload_cap = eff_fee_floor if eff_fee_floor > 1.8 else 1.8
        if cal_floor_valid and calibrated_min_half_spread_bps > unload_cap:
            unload_cap = calibrated_min_half_spread_bps
        if q_lots >= 0.5 and liq_bias <= 0.0 and lead_imp <= (lead_pull_bps if lead_pull_bps > 0.0 else 2.0):
            if ask_half_spread_bps > unload_cap:
                ask_half_spread_bps = unload_cap
        elif q_lots <= -0.5 and liq_bias >= 0.0 and lead_imp >= -(lead_pull_bps if lead_pull_bps > 0.0 else 2.0):
            if bid_half_spread_bps > unload_cap:
                bid_half_spread_bps = unload_cap

    if (
        eff_quote_pause_cap > 0.0
        and (bid_half_spread_bps / sv_mult) > eff_quote_pause_cap
        and (ask_half_spread_bps / sv_mult) > eff_quote_pause_cap
    ):
        return MMQuoteDecision(
            coin=book_coin,
            mid_px=mid_px,
            fair_px=fair_px,
            reservation_px=reservation_px,
            sigma_tau_bps=sigma_tau_bps,
            q_norm=q_norm,
            skew_bps=skew_bps,
            half_spread_bps=0.5 * (bid_half_spread_bps + ask_half_spread_bps),
            bid_px=None,
            bid_sz=0.0,
            ask_px=None,
            ask_sz=0.0,
            halt_reason="wide_spread_adverse_pause",
        )
    ev_bid_allowed = True
    ev_ask_allowed = True
    if conditional_ev_cal is not None:
        ev_sess = classify_session_bucket(book.observed_ms)
        ev_vol = classify_vol_regime(sigma_tau_bps)
        ev_bid = optimize_quote_ev_half_spread(
            conditional_ev_cal,
            ConditionalMMContext(book_coin, "bid", ev_sess, ev_vol),
            maker_fee_bps=eff_maker_fee,
            sigma_tau_bps=eff_sigma,
            inventory_frac=q_norm,
            gamma=gamma,
            horizon_sec=params.horizon_sec,
            min_half_spread_bps=fee_floor,
            max_half_spread_bps=eff_max_half_sp,
            tkan_tilt_bps=tkan_shift,
            grid_points=conditional_ev_grid_points,
            use_conditional_adverse=conditional_ev_use_adverse,
        )
        ev_ask = optimize_quote_ev_half_spread(
            conditional_ev_cal,
            ConditionalMMContext(book_coin, "ask", ev_sess, ev_vol),
            maker_fee_bps=eff_maker_fee,
            sigma_tau_bps=eff_sigma,
            inventory_frac=q_norm,
            gamma=gamma,
            horizon_sec=params.horizon_sec,
            min_half_spread_bps=fee_floor,
            max_half_spread_bps=eff_max_half_sp,
            tkan_tilt_bps=tkan_shift,
            grid_points=conditional_ev_grid_points,
            use_conditional_adverse=conditional_ev_use_adverse,
        )
        ev_bid_allowed = ev_bid.should_quote
        ev_ask_allowed = ev_ask.should_quote
        if not ev_bid_allowed and not ev_ask_allowed:
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=reservation_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=skew_bps,
                half_spread_bps=0.5 * (ev_bid.optimal_half_spread_bps + ev_ask.optimal_half_spread_bps),
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason="negative_conditional_ev",
                bid_half_spread_bps=ev_bid.optimal_half_spread_bps,
                ask_half_spread_bps=ev_ask.optimal_half_spread_bps,
                alpha_tox=alpha_tox,
            )
        if ev_bid_allowed:
            ev_bid_stressed = ev_bid.optimal_half_spread_bps * tox_mult * sv_mult
            bid_half_spread_bps = max(ev_bid_stressed, base_half_spread_bps) + bid_add_bps
            if bid_half_spread_bps < fee_floor:
                bid_half_spread_bps = fee_floor
            if bid_half_spread_bps > eff_max_half_sp:
                bid_half_spread_bps = eff_max_half_sp
        if ev_ask_allowed:
            ev_ask_stressed = ev_ask.optimal_half_spread_bps * tox_mult * sv_mult
            ask_half_spread_bps = max(ev_ask_stressed, base_half_spread_bps) + ask_add_bps
            if ask_half_spread_bps < fee_floor:
                ask_half_spread_bps = fee_floor
            if ask_half_spread_bps > eff_max_half_sp:
                ask_half_spread_bps = eff_max_half_sp

        # Re-evaluate wide_spread_adverse_pause after conditional EV spread replacement
        # so opting into the EV optimizer cannot bypass max_quoting_half_spread_bps.
        if (
            eff_quote_pause_cap > 0.0
            and (not ev_bid_allowed or (bid_half_spread_bps / sv_mult) > eff_quote_pause_cap)
            and (not ev_ask_allowed or (ask_half_spread_bps / sv_mult) > eff_quote_pause_cap)
        ):
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=reservation_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=skew_bps,
                half_spread_bps=0.5 * (bid_half_spread_bps + ask_half_spread_bps),
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason="wide_spread_adverse_pause",
                bid_half_spread_bps=bid_half_spread_bps,
                ask_half_spread_bps=ask_half_spread_bps,
                alpha_tox=alpha_tox,
            )

    half_spread_bps = 0.5 * (bid_half_spread_bps + ask_half_spread_bps)

    raw_bid = reservation_px * (1.0 - bid_half_spread_bps * 1e-4)
    raw_ask = reservation_px * (1.0 + ask_half_spread_bps * 1e-4)
    if cal_floor_valid:
        cal_bid_cap = mid_px * (1.0 - calibrated_min_half_spread_bps * 1e-4)
        cal_ask_floor = mid_px * (1.0 + calibrated_min_half_spread_bps * 1e-4)
        if raw_bid > cal_bid_cap:
            raw_bid = cal_bid_cap
        if raw_ask < cal_ask_floor:
            raw_ask = cal_ask_floor
    if params.clamp_to_bbo:
        if raw_bid > best_bid:
            raw_bid = best_bid
        if raw_ask < best_ask:
            raw_ask = best_ask

    try:
        bid_px: float | None = round_hl_price(raw_bid, sz_decimals, side="buy")
    except ValueError:
        bid_px = None
    try:
        ask_px: float | None = round_hl_price(raw_ask, sz_decimals, side="sell")
    except ValueError:
        ask_px = None
    # Guarantee strict post-only non-crossing (bid < best_ask, ask > best_bid, bid < ask) even when clamp_to_bbo=False
    if (bid_px is not None and ((ask_px is not None and bid_px >= ask_px) or bid_px >= best_ask)) or (
        ask_px is not None and ask_px <= best_bid
    ):
        if best_bid < best_ask:
            if bid_px is not None:
                try:
                    bb_r = round_hl_price(best_bid, sz_decimals, side="buy")
                    if bb_r < bid_px:
                        bid_px = bb_r
                except ValueError:
                    bid_px = None
            if ask_px is not None:
                try:
                    ba_r = round_hl_price(best_ask, sz_decimals, side="sell")
                    if ba_r > ask_px:
                        ask_px = ba_r
                except ValueError:
                    ask_px = None
        if bid_px is not None and ((ask_px is not None and bid_px >= ask_px) or bid_px >= best_ask):
            b_tick = _hl_price_tick(best_bid, sz_decimals)
            cand_bid = best_ask - b_tick
            cand_bid_2 = best_bid * (1.0 - fee_floor * 1e-4)
            if cand_bid_2 < cand_bid:
                cand_bid = cand_bid_2
            if cand_bid > 0.0:
                try:
                    bid_px = round_hl_price(cand_bid, sz_decimals, side="buy")
                except ValueError:
                    bid_px = None
            else:
                bid_px = None
        if ask_px is not None and ((bid_px is not None and ask_px <= bid_px) or ask_px <= best_bid):
            a_tick = _hl_price_tick(best_ask, sz_decimals)
            cand_ask = best_bid + a_tick
            cand_ask_2 = best_ask * (1.0 + fee_floor * 1e-4)
            if cand_ask_2 > cand_ask:
                cand_ask = cand_ask_2
            try:
                ask_px = round_hl_price(cand_ask, sz_decimals, side="sell")
            except ValueError:
                ask_px = None

    # 3. Inventory-aware asymmetric quote sizing & hard inventory caps
    bid_reduce_only = False
    ask_reduce_only = False

    if inv_usd >= max_inv_usd:
        # At or above max long cap -> turn off bids completely, unwind aggressively on ask
        bid_px = None
        bid_usd = 0.0
        abs_inv = inv_usd if inv_usd >= 0.0 else -inv_usd
        cap_ord = base_order_usd * 1.5
        ask_usd = cap_ord if cap_ord < abs_inv else abs_inv
        ask_reduce_only = True
    elif inv_usd <= -max_inv_usd:
        # At or below max short cap -> turn off asks completely, unwind aggressively on bid
        ask_px = None
        ask_usd = 0.0
        abs_inv = inv_usd if inv_usd >= 0.0 else -inv_usd
        cap_ord = base_order_usd * 1.5
        bid_usd = cap_ord if cap_ord < abs_inv else abs_inv
        bid_reduce_only = True
    else:
        if q_norm >= 0.0:
            bid_scale = 1.0 - 0.85 * q_norm
            bid_usd = base_order_usd * bid_scale if bid_scale > 0.0 else 0.0
            ask_usd = base_order_usd * (1.0 + 0.5 * q_norm)
        else:
            abs_qn = -q_norm
            bid_usd = base_order_usd * (1.0 + 0.5 * abs_qn)
            ask_scale = 1.0 - 0.85 * abs_qn
            ask_usd = base_order_usd * ask_scale if ask_scale > 0.0 else 0.0
        if max_inv_usd > 0.0:
            rem_bid = max_inv_usd - inv_usd
            if rem_bid < 0.0:
                rem_bid = 0.0
            if rem_bid < bid_usd:
                bid_usd = rem_bid
            rem_ask = max_inv_usd + inv_usd
            if rem_ask < 0.0:
                rem_ask = 0.0
            if rem_ask < ask_usd:
                ask_usd = rem_ask

    min_order_usd = params.min_order_usd
    bid_sz = round_hl_size(bid_usd / bid_px, sz_decimals) if (bid_px and bid_usd >= min_order_usd) else 0.0
    if bid_px is None or bid_sz <= 0.0 or bid_sz * bid_px < min_order_usd:
        bid_px = None
        bid_sz = 0.0

    ask_sz = round_hl_size(ask_usd / ask_px, sz_decimals) if (ask_px and ask_usd >= min_order_usd) else 0.0
    if ask_px is None or ask_sz <= 0.0 or ask_sz * ask_px < min_order_usd:
        ask_px = None
        ask_sz = 0.0

    if account_position_sz is not None:
        bid_reduce_only = bid_reduce_only and reduce_only_is_valid("buy", bid_sz, account_position_sz)
        ask_reduce_only = ask_reduce_only and reduce_only_is_valid("sell", ask_sz, account_position_sz)

    # 4. Lead-Lag toxic-side instant pull (protect stale quotes when Binance jumps sharply)
    if lead_pull_bps > 0.0:
        if lead_imp >= lead_pull_bps and not ask_reduce_only:
            ask_px = None
            ask_sz = 0.0
        elif lead_imp <= -lead_pull_bps and not bid_reduce_only:
            bid_px = None
            bid_sz = 0.0

    # 5. Liquidation cascade & H6 mark-oracle dislocation one-sided block
    # (never catch a falling knife or sell into an upside squeeze / mark-oracle dislocation;
    # apply bid & ask vetoes independently so conflicting signals suppress both sides!)
    if liq_bias <= -0.5 or (h6_stress_bias <= -0.5 and (h6_stress_bias - h6_stress_bias == 0.0)):
        bid_px = None
        bid_sz = 0.0
    if liq_bias >= 0.5 or (h6_stress_bias >= 0.5 and (h6_stress_bias - h6_stress_bias == 0.0)):
        ask_px = None
        ask_sz = 0.0
    if conditional_ev_cal is not None:
        # Recheck conditional EV at the actual emitted mid-relative quote prices after
        # reservation-price skew, BBO clamping, and tick rounding so the opt-in negative-EV
        # gate governs the exact orders actually emitted.
        if ev_bid_allowed and bid_px is not None:
            actual_bid_delta_bps = (mid_px - bid_px) / mid_px * 1e4
            if actual_bid_delta_bps <= 0.0:
                ev_bid_allowed = False
            else:
                ev_bid_final = optimize_quote_ev_half_spread(
                    conditional_ev_cal,
                    ConditionalMMContext(book_coin, "bid", ev_sess, ev_vol),
                    maker_fee_bps=eff_maker_fee,
                    sigma_tau_bps=eff_sigma,
                    inventory_frac=q_norm,
                    gamma=gamma,
                    horizon_sec=params.horizon_sec,
                    min_half_spread_bps=actual_bid_delta_bps,
                    max_half_spread_bps=actual_bid_delta_bps,
                    tkan_tilt_bps=tkan_shift,
                    grid_points=1,
                    use_conditional_adverse=conditional_ev_use_adverse,
                )
                ev_bid_allowed = ev_bid_final.should_quote
        if ev_ask_allowed and ask_px is not None:
            actual_ask_delta_bps = (ask_px - mid_px) / mid_px * 1e4
            if actual_ask_delta_bps <= 0.0:
                ev_ask_allowed = False
            else:
                ev_ask_final = optimize_quote_ev_half_spread(
                    conditional_ev_cal,
                    ConditionalMMContext(book_coin, "ask", ev_sess, ev_vol),
                    maker_fee_bps=eff_maker_fee,
                    sigma_tau_bps=eff_sigma,
                    inventory_frac=q_norm,
                    gamma=gamma,
                    horizon_sec=params.horizon_sec,
                    min_half_spread_bps=actual_ask_delta_bps,
                    max_half_spread_bps=actual_ask_delta_bps,
                    tkan_tilt_bps=tkan_shift,
                    grid_points=1,
                    use_conditional_adverse=conditional_ev_use_adverse,
                )
                ev_ask_allowed = ev_ask_final.should_quote
        if not ev_bid_allowed:
            bid_px = None
            bid_sz = 0.0
        if not ev_ask_allowed:
            ask_px = None
            ask_sz = 0.0
        if not ev_bid_allowed and not ev_ask_allowed:
            return MMQuoteDecision(
                coin=book_coin,
                mid_px=mid_px,
                fair_px=fair_px,
                reservation_px=reservation_px,
                sigma_tau_bps=sigma_tau_bps,
                q_norm=q_norm,
                skew_bps=skew_bps,
                half_spread_bps=half_spread_bps,
                bid_px=None,
                bid_sz=0.0,
                ask_px=None,
                ask_sz=0.0,
                halt_reason="negative_conditional_ev",
                bid_half_spread_bps=bid_half_spread_bps,
                ask_half_spread_bps=ask_half_spread_bps,
                alpha_tox=alpha_tox,
            )

    return MMQuoteDecision(
        coin=book_coin,
        mid_px=mid_px,
        fair_px=fair_px,
        reservation_px=reservation_px,
        sigma_tau_bps=sigma_tau_bps,
        q_norm=q_norm,
        skew_bps=skew_bps,
        half_spread_bps=half_spread_bps,
        bid_px=bid_px,
        bid_sz=bid_sz,
        ask_px=ask_px,
        ask_sz=ask_sz,
        bid_reduce_only=bid_reduce_only,
        ask_reduce_only=ask_reduce_only,
        bid_half_spread_bps=bid_half_spread_bps,
        ask_half_spread_bps=ask_half_spread_bps,
        alpha_tox=alpha_tox,
    )


@dataclass(frozen=True, slots=True)
class OutcomeQuoteDecision:
    """Bounded ``[0, 1]`` prediction / outcome market quotes in logit coordinates (arXiv:2607.17991)."""

    prob_mid: float
    prob_reservation: float
    logit_mid: float
    logit_skew: float
    logit_half_spread: float
    prob_bid: float
    prob_ask: float
    prob_spread: float
    jump_risk_variance_add: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_logit_outcome_quotes(
    prob_bid: float,
    prob_ask: float,
    *,
    inventory_contracts: float,
    max_inventory_contracts: float = 100.0,
    sigma_logit_tau: float = 0.08,
    time_to_expiry_sec: float = 3_600.0,
    ref_horizon_sec: float = 3_600.0,
    gamma: float = 0.25,
    kappa_logit: float = 5.0,
    expiry_jump_hazard: float = 0.04,
    min_prob: float = 0.001,
    max_prob: float = 0.999,
) -> OutcomeQuoteDecision:
    """Compute optimal MM quotes on bounded ``[0, 1]`` binary/outcome contracts (arXiv:2607.17991, 2604.10005).

    Transforms probability ``p`` to logit ``x = ln(p / (1 - p))``, incorporates terminal binary
    jump-to-``{0, 1}`` risk as ``time_to_expiry_sec -> 0``, and maps back via sigmoid so probability
    spreads compress smoothly by the Jacobian ``p * (1 - p)`` near ``{0, 1}`` without breaching bounds.
    """
    lo = max(1e-5, min(0.49, float(min_prob)))
    hi = min(1.0 - 1e-5, max(0.51, float(max_prob)))
    b_clamped = max(lo, min(hi, float(prob_bid)))
    a_clamped = max(b_clamped, min(hi, float(prob_ask)))
    p_mid = max(lo, min(hi, 0.5 * (b_clamped + a_clamped)))
    x_mid = math.log(p_mid / (1.0 - p_mid))

    q_norm = max(-1.5, min(1.5, float(inventory_contracts) / max(1.0, float(max_inventory_contracts))))
    tte = max(30.0, float(time_to_expiry_sec))
    ref_h = max(60.0, float(ref_horizon_sec))
    # Near resolution, binary payoff jump hazard dominates diffusive logit variance
    jump_var_add = max(0.0, float(expiry_jump_hazard)) * min(10.0, math.sqrt(ref_h / tte))
    eff_var = (max(0.005, float(sigma_logit_tau)) ** 2) + jump_var_add

    eff_gamma = max(0.0, float(gamma))
    eff_kappa = max(0.1, float(kappa_logit))
    logit_skew = -q_norm * eff_gamma * eff_var
    x_res = x_mid + logit_skew

    if eff_gamma < 1e-9:
        logit_total_spread = 2.0 / eff_kappa
    else:
        logit_total_spread = eff_gamma * eff_var + (2.0 / eff_gamma) * math.log(1.0 + eff_gamma / eff_kappa)
    logit_half = max(0.01, min(3.0, 0.5 * logit_total_spread))

    def _sigmoid(x: float) -> float:
        xc = max(-12.0, min(12.0, x))
        return 1.0 / (1.0 + math.exp(-xc))

    p_res = max(lo, min(hi, _sigmoid(x_res)))
    p_bid_out = max(lo, min(hi - 1e-4, _sigmoid(x_res - logit_half)))
    p_ask_out = max(p_bid_out + 1e-4, min(hi, _sigmoid(x_res + logit_half)))

    return OutcomeQuoteDecision(
        prob_mid=round(p_mid, 6),
        prob_reservation=round(p_res, 6),
        logit_mid=round(x_mid, 6),
        logit_skew=round(logit_skew, 6),
        logit_half_spread=round(logit_half, 6),
        prob_bid=round(p_bid_out, 6),
        prob_ask=round(p_ask_out, 6),
        prob_spread=round(p_ask_out - p_bid_out, 6),
        jump_risk_variance_add=round(jump_var_add, 6),
    )


def should_requote_side(
    desired_px: float | None,
    desired_sz: float,
    resting: tuple[float, float] | tuple[float, float, bool] | None,
    *,
    mid_px: float,
    threshold_bps: float,
    desired_reduce_only: bool | None = None,
) -> bool:
    """Return True if a resting quote must be cancelled/replaced (respecting queue-preserving deadband)."""
    if desired_px is None or desired_sz <= 0:
        return resting is not None
    if resting is None:
        return True
    rest_px, rest_sz = float(resting[0]), float(resting[1])
    if desired_reduce_only is not None and len(resting) >= 3 and bool(resting[2]) != bool(desired_reduce_only):
        return True
    if mid_px <= 0:
        return True
    px_diff_bps = abs(desired_px - rest_px) / mid_px * 1e4
    if px_diff_bps >= threshold_bps:
        return True
    sz_diff_rel = abs(desired_sz - rest_sz) / max(desired_sz, rest_sz, 1e-12)
    return sz_diff_rel >= 0.25


# --------------------------------------------------------------------------- Average-cost PnL ledger


class _InventoryLedger:
    """Exact average-cost inventory & realized-vs-MTM PnL tracker."""

    def __init__(self, start_sz: float = 0.0, start_px: float = 0.0, maker_fee_bps: float = 1.5) -> None:
        self.start_sz = float(start_sz)
        self.net_sz = 0.0  # MM session delta inventory (isolated from pre-existing holdings)
        self.avg_entry_px = float(start_px)
        self.realized_pnl_usd = 0.0
        self.fees_usd = 0.0
        self.maker_fee_bps = float(maker_fee_bps)
        self.volume_usd = 0.0
        self.buy_fills = 0
        self.sell_fills = 0
        self.max_abs_inv_usd = 0.0

    def on_fill(self, side: str, px: float, sz: float, *, fee_usd: float | None = None) -> None:
        if sz <= 0 or px <= 0:
            return
        notional = px * sz
        self.volume_usd += notional
        fee = float(fee_usd) if fee_usd is not None else notional * self.maker_fee_bps * 1e-4
        self.fees_usd += fee
        signed = sz if side == "buy" else -sz
        if side == "buy":
            self.buy_fills += 1
        else:
            self.sell_fills += 1

        prev = self.net_sz
        if abs(prev) < 1e-12 or (prev > 0 and signed > 0) or (prev < 0 and signed < 0):
            # Increasing or opening inventory
            new_sz = prev + signed
            self.avg_entry_px = (abs(prev) * self.avg_entry_px + sz * px) / abs(new_sz)
            self.net_sz = new_sz
        else:
            # Reducing or flipping inventory
            close_sz = min(abs(prev), sz)
            direction = 1.0 if prev > 0 else -1.0
            self.realized_pnl_usd += direction * (px - self.avg_entry_px) * close_sz
            new_sz = prev + signed
            if abs(new_sz) < 1e-12:
                self.net_sz = 0.0
                self.avg_entry_px = 0.0
            elif (prev > 0 and new_sz < 0) or (prev < 0 and new_sz > 0):
                self.net_sz = new_sz
                self.avg_entry_px = px
            else:
                self.net_sz = new_sz
        self.max_abs_inv_usd = max(self.max_abs_inv_usd, abs(self.net_sz) * px)

    def unrealized_pnl_usd(self, mid_px: float) -> float:
        if abs(self.net_sz) < 1e-12 or mid_px <= 0:
            return 0.0
        return self.net_sz * (mid_px - self.avg_entry_px)

    def net_pnl_usd(self, mid_px: float) -> float:
        return self.realized_pnl_usd + self.unrealized_pnl_usd(mid_px) - self.fees_usd


def _append_monotonic_mid(mids_series: list[tuple[int, float]], ts_ms: int, mid_px: float) -> None:
    """Keep ``mids_series`` strictly non-decreasing in timestamp for ``np.searchsorted`` markout lookups."""
    if not (math.isfinite(mid_px) and mid_px > 0):
        return
    t = int(ts_ms)
    if mids_series:
        last_t = mids_series[-1][0]
        if t < last_t:
            return
        if t == last_t:
            mids_series[-1] = (t, float(mid_px))
            return
    mids_series.append((t, float(mid_px)))


def _compute_vw_markout(fills: list[dict[str, Any]], mids_series: list[tuple[int, float]], horizon_ms: int) -> float | None:
    """Compute volume-weighted signed post-fill markout (bps) at ``fill_ms + horizon_ms``."""
    if not fills or not mids_series:
        return None
    ts_arr = np.array([t for t, _ in mids_series], dtype=np.int64)
    mid_arr = np.array([m for _, m in mids_series], dtype=np.float64)
    if len(ts_arr) > 1 and np.any(ts_arr[1:] < ts_arr[:-1]):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        mid_arr = mid_arr[order]
    num = 0.0
    den = 0.0
    for fl in fills:
        t0 = int(fl["ts_ms"])
        target_t = t0 + horizon_ms
        idx = int(np.searchsorted(ts_arr, target_t, side="left"))
        if idx >= len(ts_arr):
            continue
        future_mid = float(mid_arr[idx])
        px = float(fl["px"])
        notional = float(fl["notional_usd"])
        if px <= 0 or future_mid <= 0 or notional <= 0:
            continue
        sgn = 1.0 if fl["side"] == "buy" else -1.0
        mk_bps = sgn * (future_mid - px) / px * 1e4
        num += mk_bps * notional
        den += notional
    return round(num / den, 2) if den > 0 else None


# --------------------------------------------------------------------------- Offline L2 Replay Simulator


def simulate_avellaneda_stoikov_on_l2(
    l2_df: pd.DataFrame,
    spec: AssetSpec,
    *,
    trades_df: pd.DataFrame | None = None,
    params: ASParams = ASParams(),
    queue_aware_adverse_fills: bool = False,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Replay Avellaneda–Stoikov MM over an L2 book DataFrame (touch + optional queue-aware adverse/non-adverse fills)."""
    if l2_df.empty:
        raise ValueError("l2_df is empty")
    has_exch_clock = (
        "book_time_ms" in l2_df.columns
        and bool((pd.to_numeric(l2_df["book_time_ms"], errors="coerce") > 0).all())
        and (trades_df is None or trades_df.empty or "trade_time_ms" in trades_df.columns)
    )
    if has_exch_clock and (trades_df is not None and not trades_df.empty and "recv_ms" not in trades_df.columns):
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    elif "recv_ms" in l2_df.columns and (trades_df is None or trades_df.empty or "recv_ms" in trades_df.columns):
        ts_col = "recv_ms"
        tr_col_name = "recv_ms"
    elif has_exch_clock:
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    else:
        ts_col = "recv_ms" if "recv_ms" in l2_df.columns else "book_time_ms"
        tr_col_name = "trade_time_ms" if (trades_df is not None and "trade_time_ms" in trades_df.columns) else "recv_ms"
    df = l2_df.sort_values(ts_col).reset_index(drop=True)
    vol_est = EWMAVolatilityEstimator(
        horizon_sec=params.horizon_sec,
        half_life_sec=params.vol_half_life_sec,
        default_sigma_bps=params.default_sigma_bps,
    )
    ledger = _InventoryLedger(maker_fee_bps=params.effective_maker_fee_bps())
    eff_tkan_engine = tkan_engine or (
        OnlineTKANEngine(tkan_forecaster, alpha_decay_monitor)
        if tkan_forecaster is not None
        else None
    )

    resting_bid: tuple[float, float, bool] | None = None
    resting_ask: tuple[float, float, bool] | None = None
    bid_queue_ahead_sz = 0.0
    ask_queue_ahead_sz = 0.0
    quotes_placed = 0
    quotes_cancelled = 0
    requotes_skipped = 0
    halt_events: list[str] = []
    fills: list[dict[str, Any]] = []
    quote_rows: list[dict[str, Any]] = []
    mids_series: list[tuple[int, float]] = []

    trades_by_idx: dict[int, list[tuple[str, float, float]]] = {}
    if trades_df is not None and not trades_df.empty:
        tdf_sim = trades_df
        if "book_time_ms" in df.columns and "trade_time_ms" in tdf_sim.columns:
            valid_bt = pd.to_numeric(df["book_time_ms"], errors="coerce")
            valid_bt = valid_bt[valid_bt > 0]
            if not valid_bt.empty:
                min_bt_ms = int(valid_bt.min()) - 1_000
                tdf_sim = tdf_sim[pd.to_numeric(tdf_sim["trade_time_ms"], errors="coerce").fillna(0) >= min_bt_ms]
        if not tdf_sim.empty:
            t_ts = tdf_sim[tr_col_name].to_numpy(dtype=np.int64)
            l2_ts = df[ts_col].to_numpy(dtype=np.int64)
            bins = np.searchsorted(l2_ts, t_ts, side="left")
            for b_idx, row in zip(bins, tdf_sim.itertuples(index=False), strict=False):
                if 0 <= int(b_idx) < len(df):
                    trades_by_idx.setdefault(int(b_idx), []).append((str(row.side), float(row.px), float(row.sz)))

    half_spreads: list[float] = []
    sigmas: list[float] = []
    peak_net_pnl = 0.0
    last_mid = float(df["mid_px"].iloc[0]) if "mid_px" in df.columns else 0.5 * (float(df["best_bid"].iloc[0]) + float(df["best_ask"].iloc[0]))

    for idx, row in enumerate(df.itertuples(index=False)):
        ts_ms = int(getattr(row, ts_col))
        bb = float(row.best_bid)
        ba = float(row.best_ask)
        mid = 0.5 * (bb + ba)
        last_mid = mid
        _append_monotonic_mid(mids_series, ts_ms, mid)
        bsz1 = float(getattr(row, "bid_sz1", 1.0))
        asz1 = float(getattr(row, "ask_sz1", 1.0))
        imb5 = float(getattr(row, "imbalance5", 0.0))
        tot1 = bsz1 + asz1
        micro = (bb * asz1 + ba * bsz1) / tot1 if tot1 > 0 else mid

        # 1. Check fills on resting quotes against current book touch + intervening trades
        tick_trades = trades_by_idx.get(idx, [])
        if resting_bid is not None:
            b_px, b_sz, _ = resting_bid
            tol = max(1e-12, 1e-9 * abs(b_px))
            if queue_aware_adverse_fills:
                adverse_cross = (ba < b_px - tol) or any(side == "sell" and t_px < b_px - tol for side, t_px, _ in tick_trades)
                touch_vol = sum(t_sz for side, t_px, t_sz in tick_trades if side == "sell" and abs(t_px - b_px) <= tol)
                if adverse_cross:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz, "fill_regime": "adverse"}
                    )
                    resting_bid = None
                    bid_queue_ahead_sz = 0.0
                elif touch_vol >= bid_queue_ahead_sz + b_sz:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz, "fill_regime": "non_adverse"}
                    )
                    resting_bid = None
                    bid_queue_ahead_sz = 0.0
                else:
                    bid_queue_ahead_sz = max(0.0, bid_queue_ahead_sz - touch_vol)
            else:
                trade_hit = any(side == "sell" and t_px <= b_px for side, t_px, _ in tick_trades)
                if ba <= b_px or trade_hit:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append({"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz})
                    resting_bid = None

        if resting_ask is not None:
            a_px, a_sz, _ = resting_ask
            tol = max(1e-12, 1e-9 * abs(a_px))
            if queue_aware_adverse_fills:
                adverse_cross = (bb > a_px + tol) or any(side == "buy" and t_px > a_px + tol for side, t_px, _ in tick_trades)
                touch_vol = sum(t_sz for side, t_px, t_sz in tick_trades if side == "buy" and abs(t_px - a_px) <= tol)
                if adverse_cross:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz, "fill_regime": "adverse"}
                    )
                    resting_ask = None
                    ask_queue_ahead_sz = 0.0
                elif touch_vol >= ask_queue_ahead_sz + a_sz:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz, "fill_regime": "non_adverse"}
                    )
                    resting_ask = None
                    ask_queue_ahead_sz = 0.0
                else:
                    ask_queue_ahead_sz = max(0.0, ask_queue_ahead_sz - touch_vol)
            else:
                trade_hit = any(side == "buy" and t_px >= a_px for side, t_px, _ in tick_trades)
                if bb >= a_px or trade_hit:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append({"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz})
                    resting_ask = None

        # 2. Check session HWM drawdown kill-switch
        cur_net = ledger.net_pnl_usd(mid)
        peak_net_pnl = max(peak_net_pnl, cur_net)
        if (peak_net_pnl - cur_net) >= abs(params.max_session_drawdown_usd):
            if resting_bid is not None:
                quotes_cancelled += 1
                resting_bid = None
            if resting_ask is not None:
                quotes_cancelled += 1
                resting_ask = None
            halt_events.append(f"drawdown_stop:{cur_net - peak_net_pnl:.2f}$")
            break

        # 3. Update EWMA vol & toxicity multiplier
        sigma_tau = vol_est.update(ts_ms, mid)
        tox_mult = 1.0
        if len(fills) >= 3:
            mk5 = _compute_vw_markout(fills[-10:], mids_series, 5_000)
            if mk5 is not None:
                if mk5 <= params.adverse_markout_halt_bps:
                    if resting_bid is not None:
                        quotes_cancelled += 1
                        resting_bid = None
                    if resting_ask is not None:
                        quotes_cancelled += 1
                        resting_ask = None
                    halt_events.append(f"adverse_markout_halt:{mk5:.1f}bps")
                    continue
                if mk5 <= params.adverse_markout_widen_bps:
                    tox_mult = 1.5

        book = L2BookSnapshot(
            coin=spec.coin,
            observed_ms=ts_ms,
            best_bid=bb,
            best_ask=ba,
            bid_sz1=bsz1,
            ask_sz1=asz1,
            imbalance5=imb5,
            mid_px=mid,
            microprice=micro,
            book_spread_bps=(ba - bb) / mid * 1e4,
        )
        tkan_tilt = 0.0
        tkan_decayed = False
        if eff_tkan_engine is not None:
            tkan_tilt, d_snap = eff_tkan_engine.on_tick(book, ts_ms=ts_ms, mid_px=mid)
            tkan_decayed = d_snap.decayed
        dec = compute_as_quotes(
            book,
            spec,
            inventory_sz=ledger.net_sz,
            sigma_tau_bps=sigma_tau,
            params=params,
            toxicity_mult=tox_mult,
            tkan_tilt_bps=tkan_tilt,
            tkan_decayed=tkan_decayed,
        )
        if dec.halt_reason:
            halt_events.append(dec.halt_reason)
            if resting_bid is not None:
                quotes_cancelled += 1
                resting_bid = None
            if resting_ask is not None:
                quotes_cancelled += 1
                resting_ask = None
            continue

        half_spreads.append(dec.half_spread_bps)
        sigmas.append(dec.sigma_tau_bps)

        # 4. Queue-preserving requote deadband per side (including reduce_only transitions)
        if should_requote_side(
            dec.bid_px,
            dec.bid_sz,
            resting_bid,
            mid_px=mid,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=dec.bid_reduce_only,
        ):
            if resting_bid is not None:
                quotes_cancelled += 1
            if dec.bid_px is not None and dec.bid_sz > 0:
                resting_bid = (dec.bid_px, dec.bid_sz, dec.bid_reduce_only)
                bid_queue_ahead_sz = bsz1 if abs(dec.bid_px - bb) <= max(1e-12, 1e-9 * abs(bb)) else 0.0
                quotes_placed += 1
            else:
                resting_bid = None
                bid_queue_ahead_sz = 0.0
        else:
            requotes_skipped += 1

        if should_requote_side(
            dec.ask_px,
            dec.ask_sz,
            resting_ask,
            mid_px=mid,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=dec.ask_reduce_only,
        ):
            if resting_ask is not None:
                quotes_cancelled += 1
            if dec.ask_px is not None and dec.ask_sz > 0:
                resting_ask = (dec.ask_px, dec.ask_sz, dec.ask_reduce_only)
                ask_queue_ahead_sz = asz1 if abs(dec.ask_px - ba) <= max(1e-12, 1e-9 * abs(ba)) else 0.0
                quotes_placed += 1
            else:
                resting_ask = None
                ask_queue_ahead_sz = 0.0
        else:
            requotes_skipped += 1

        quote_rows.append(
            {
                "ts_ms": ts_ms,
                "mid_px": mid,
                "fair_px": dec.fair_px,
                "reservation_px": dec.reservation_px,
                "sigma_tau_bps": dec.sigma_tau_bps,
                "q_norm": dec.q_norm,
                "skew_bps": dec.skew_bps,
                "half_spread_bps": dec.half_spread_bps,
                "bid_px": dec.bid_px,
                "ask_px": dec.ask_px,
                "inventory_sz": ledger.net_sz,
                "net_pnl_usd": ledger.net_pnl_usd(mid),
            }
        )

    cleanup_cnt = int(resting_bid is not None) + int(resting_ask is not None)
    summary = MMSessionSummary(
        mode="l2_replay_sim",
        coin=spec.coin,
        started_ms=int(df[ts_col].iloc[0]),
        ended_ms=int(df[ts_col].iloc[-1]),
        ticks_observed=len(df),
        quotes_placed=quotes_placed,
        quotes_cancelled=quotes_cancelled,
        requotes_skipped_deadband=requotes_skipped,
        fills_count=len(fills),
        buy_fills=ledger.buy_fills,
        sell_fills=ledger.sell_fills,
        volume_usd=round(ledger.volume_usd, 2),
        maker_share_pct=100.0 if fills else 0.0,
        start_inventory_sz=0.0,
        end_inventory_sz=round(ledger.net_sz, spec.sz_decimals),
        max_abs_inventory_usd=round(ledger.max_abs_inv_usd, 2),
        avg_half_spread_bps=round(float(np.mean(half_spreads)), 2) if half_spreads else 0.0,
        avg_sigma_tau_bps=round(float(np.mean(sigmas)), 2) if sigmas else 0.0,
        realized_spread_pnl_usd=round(ledger.realized_pnl_usd, 4),
        inventory_mtm_pnl_usd=round(ledger.unrealized_pnl_usd(last_mid), 4),
        fees_usd=round(-ledger.fees_usd, 4),
        net_pnl_usd=round(ledger.net_pnl_usd(last_mid), 4),
        vw_markout_5s_bps=_compute_vw_markout(fills, mids_series, 5_000),
        vw_markout_30s_bps=_compute_vw_markout(fills, mids_series, 30_000),
        halt_events=halt_events[:20],
        final_cleanup_cancelled=cleanup_cnt,
    )
    return summary, pd.DataFrame(fills), pd.DataFrame(quote_rows)


# --------------------------------------------------------------------------- Live Hyperliquid Testnet MM loop


def _fill_dedup_key(
    fl: dict[str, Any],
    coin: str,
    f_oid: int,
    f_side: str,
    f_sz: float,
    f_time: int,
) -> tuple[Any, ...]:
    """Build a collision-free fill deduplication key prioritizing Hyperliquid's unique ``tid``."""
    tid = fl.get("tid")
    if tid is not None:
        try:
            return ("tid", int(tid))
        except (TypeError, ValueError):
            return ("tid", str(tid))
    return ("fallback", coin, f_oid, f_side, f_sz, f_time, str(fl.get("hash") or ""))


def _unwrap_sdk_response(resp: dict[str, Any]) -> dict[str, Any] | None:
    """Accept both ``HyperliquidTestnetSDKAdapter`` wrapper dicts and direct SDK order dicts."""
    inner = resp.get("response")
    if isinstance(inner, dict) and ("status" in inner or "response" in inner):
        return inner
    if isinstance(inner, dict) and "data" in inner:
        return resp
    return None


def _extract_order_oid(resp: dict[str, Any]) -> tuple[int | None, str]:
    if not isinstance(resp, dict):
        return None, "invalid_response"
    sdk_resp = _unwrap_sdk_response(resp)
    if sdk_resp is None:
        if resp.get("mode") == "dry_run":
            return None, "simulated_alo"
        return None, str(resp.get("status", "unknown"))
    statuses, err_msg = extract_hl_order_statuses(sdk_resp)
    if err_msg is not None:
        return None, f"error:{err_msg}"
    for st in statuses:
        if not isinstance(st, dict):
            continue
        if "resting" in st and isinstance(st["resting"], dict) and "oid" in st["resting"]:
            return int(st["resting"]["oid"]), "resting"
        if "filled" in st and isinstance(st["filled"], dict) and "oid" in st["filled"]:
            return int(st["filled"]["oid"]), "filled"
        if "error" in st:
            return None, f"error:{st['error']}"
    if resp.get("mode") == "dry_run":
        return None, "simulated_alo"
    return None, str(resp.get("status", "unknown"))


def _extract_ioc_fill(
    resp: Any,
    *,
    fallback_sz: float,
    fallback_px: float,
    execute_live: bool,
) -> tuple[float, float]:
    """Extract ``(filled_sz, avg_px)`` from an IOC flatten response (honoring dry-run & live SDK shapes)."""
    if not execute_live:
        return fallback_sz, fallback_px
    if not isinstance(resp, dict):
        return 0.0, fallback_px
    sdk_resp = _unwrap_sdk_response(resp)
    if sdk_resp is None:
        if resp.get("mode") == "dry_run":
            return fallback_sz, fallback_px
        return 0.0, fallback_px
    statuses, err_msg = extract_hl_order_statuses(sdk_resp)
    if err_msg is not None:
        return 0.0, fallback_px
    filled_sz = 0.0
    notional = 0.0
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("filled"), dict):
            fl = st["filled"]
            sz = abs(float(fl.get("totalSz") or fl.get("sz") or 0.0))
            px = float(fl.get("avgPx") or fl.get("px") or fallback_px)
            filled_sz += sz
            notional += sz * px
    avg_px = (notional / filled_sz) if filled_sz > 0 else fallback_px
    return filled_sz, avg_px


def run_live_mm_session(
    coin: str,
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 45.0,
    poll_interval_sec: float = 2.0,
    enable_dead_man_switch: bool = False,
    dead_man_timeout_ms: int = 15_000,
    flatten_on_exit: bool = False,
    params: ASParams = ASParams(),
    audit_log_path: Path | None = None,
    client: httpx.Client | None = None,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Run an Avellaneda–Stoikov MM session against live Hyperliquid Testnet L2 books.

    In ``execute_live=True`` mode, submits real two-sided ``ALO`` quotes on Testnet for ``coin``
    (refusing ``onlyIsolated`` coins), monitors real fills & markouts, and guarantees canceling
    every open MM quote inside ``finally:`` upon exit or error.
    """
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    started_ms = int(time.time() * 1000)

    active_orders: dict[str, dict[str, Any]] = {}  # {"buy": {oid, px, sz}, "sell": ...}
    all_mm_oids: set[int] = set()
    seen_fill_keys: set[tuple[Any, ...]] = set()
    cleanup_cancelled = 0
    dead_man_refreshes = 0
    dead_man_armed = False
    flattened_exit_sz = 0.0
    dms_left_armed = False
    spec: AssetSpec | None = None
    ledger: _InventoryLedger | None = None
    last_mid = 0.0
    fills: list[dict[str, Any]] = []

    def _refresh_rest_dms(ts_ms: int) -> None:
        nonlocal dead_man_refreshes, dead_man_armed
        if not (enable_dead_man_switch and hasattr(adapter, "schedule_cancel")):
            return
        try:
            resp = adapter.schedule_cancel(ts_ms + max(6_000, dead_man_timeout_ms))
            inner = resp.get("response") if isinstance(resp, dict) else None
            if (
                (isinstance(resp, dict) and resp.get("status") == "ok")
                or (isinstance(inner, dict) and inner.get("status") == "ok")
            ):
                dead_man_refreshes += 1
                dead_man_armed = True
        except Exception:
            return

    ticks_observed = 0
    quotes_placed = 0
    quotes_cancelled = 0
    requotes_skipped = 0
    halt_events: list[str] = []
    quote_rows: list[dict[str, Any]] = []
    mids_series: list[tuple[int, float]] = []
    half_spreads: list[float] = []
    sigmas: list[float] = []
    ambiguous_subs: list[dict[str, Any]] = []
    live_init_ok = True

    def _ingest_rest_fills(uf_rows: list[dict[str, Any]]) -> None:
        assert ledger is not None
        for fl in uf_rows:
            if not isinstance(fl, dict) or str(fl.get("coin")) != coin:
                continue
            try:
                f_oid = int(fl.get("oid", -1))
                f_time = int(fl.get("time", 0))
            except (TypeError, ValueError):
                continue
            if f_oid not in all_mm_oids or f_time < started_ms - 5_000:
                continue
            f_sz = abs(float(fl.get("sz", 0.0)))
            f_px = float(fl.get("px", 0.0))
            f_side = "buy" if str(fl.get("side")) == "B" else "sell"
            key = _fill_dedup_key(fl, coin, f_oid, f_side, f_sz, f_time)
            if key in seen_fill_keys:
                continue
            seen_fill_keys.add(key)
            ledger.on_fill(f_side, f_px, f_sz, fee_usd=float(fl.get("fee", 0.0)))
            fills.append(
                {
                    "ts_ms": f_time,
                    "oid": f_oid,
                    "side": f_side,
                    "px": f_px,
                    "sz": f_sz,
                    "notional_usd": f_px * f_sz,
                    "crossed": bool(fl.get("crossed", False)),
                }
            )

    try:
        meta = fetch_testnet_meta(http)
        if coin not in meta:
            raise ValueError(f"coin {coin!r} not listed on Hyperliquid Testnet")
        spec = meta[coin]
        if spec.only_isolated:
            raise ValueError(f"refusing to market-make onlyIsolated asset {coin!r} ({spec.margin_mode})")

        # Read starting position on this coin so MM tracks only its own delta inventory.
        # Fail closed if live account state cannot be verified so we never quote against a fictitious 0 baseline.
        start_inv_sz = 0.0
        if execute_live:
            ch = fetch_clearinghouse_state_checked(http, account_address) if account_address else None
            if ch is None:
                halt_events.append("init_clearinghouse_unavailable")
                live_init_ok = False
            else:
                for entry in ch.get("assetPositions") or []:
                    p = (entry.get("position") or {}) if isinstance(entry, dict) else {}
                    if str(p.get("coin")) == coin:
                        start_inv_sz = float(p.get("szi", 0.0))
                        break
                # Ensure safe cross leverage (<=3x) before quoting
                try:
                    adapter.set_leverage(coin, max(1, min(3, spec.max_leverage)), is_cross=True)
                except Exception:
                    pass

        vol_est = EWMAVolatilityEstimator(
            horizon_sec=params.horizon_sec,
            half_life_sec=params.vol_half_life_sec,
            default_sigma_bps=params.default_sigma_bps,
        )
        ledger = _InventoryLedger(start_sz=start_inv_sz, maker_fee_bps=params.effective_maker_fee_bps())
        eff_tkan_engine = tkan_engine or (
            OnlineTKANEngine(tkan_forecaster, alpha_decay_monitor)
            if tkan_forecaster is not None
            else None
        )

        if live_init_ok and enable_dead_man_switch:
            _refresh_rest_dms(started_ms)
        dms_refresh_sec = max(3.0, (dead_man_timeout_ms / 1000.0) * 0.4)
        last_dms_mono = time.monotonic()
        last_book_ok_mono = time.monotonic()
        rest_peak_pnl = 0.0

        deadline = time.monotonic() + max(1.0, duration_sec)
        while live_init_ok:
            loop_start = time.monotonic()
            now_ms = int(time.time() * 1000)
            # Stale market data must not keep quotes alive: only extend the exchange-side Dead Man's
            # Switch while books keep arriving, so a frozen feed lets it fire and pull the quotes.
            if (
                enable_dead_man_switch
                and (loop_start - last_dms_mono) >= dms_refresh_sec
                and (loop_start - last_book_ok_mono) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
            ):
                _refresh_rest_dms(now_ms)
                last_dms_mono = loop_start
            try:
                book = fetch_testnet_l2_snapshot(http, coin)
            except Exception:
                book = None
            if book is not None:
                last_book_ok_mono = time.monotonic()
            if book is None:
                if active_orders:
                    to_cancel_none = [
                        {"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None
                    ]
                    if to_cancel_none:
                        try:
                            c_resps = adapter.cancel_all_open_orders(to_cancel_none)
                        except Exception as exc:
                            c_resps = [{"status": "err", "response": str(exc)}]
                        if _cancel_response_ok(c_resps):
                            quotes_cancelled += len(to_cancel_none)
                            active_orders.clear()
                        elif _cancel_response_confirmed_gone(c_resps):
                            active_orders.clear()
                    else:
                        active_orders.clear()
                    halt_events.append("empty_or_invalid_book")
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
                continue

            ticks_observed += 1
            last_mid = book.mid_px
            _append_monotonic_mid(mids_series, now_ms, book.mid_px)

            # 1. Reconcile fills & ambiguous placements BEFORE popping vanished open orders or quoting
            fill_sync_halt: str | None = None
            if execute_live and account_address:
                uf = fetch_user_fills_checked(http, account_address)
                oo = fetch_open_orders_checked(http, account_address)
                if ambiguous_subs and oo is not None and uf is not None:
                    quotes_placed += _reconcile_ambiguous_submissions(
                        coin,
                        ambiguous_subs,
                        oo=oo,
                        uf=uf,
                        active_orders=active_orders,
                        all_mm_oids=all_mm_oids,
                        started_ms=started_ms,
                    )
                if uf is None:
                    fill_sync_halt = "user_fills_unavailable"
                else:
                    _ingest_rest_fills(uf)
                    if oo is not None:
                        live_oids = {int(o["oid"]) for o in oo if o.get("oid") is not None}
                        for side_k in list(active_orders.keys()):
                            oid = active_orders[side_k].get("oid")
                            if oid is not None and oid not in live_oids:
                                active_orders.pop(side_k, None)
                if ambiguous_subs:
                    fill_sync_halt = fill_sync_halt or "ambiguous_placement_unreconciled"
            else:
                # Dry-run paper touch fills
                for side_k in list(active_orders.keys()):
                    ord_info = active_orders[side_k]
                    if (side_k == "buy" and book.best_ask <= ord_info["px"]) or (
                        side_k == "sell" and book.best_bid >= ord_info["px"]
                    ):
                        ledger.on_fill(side_k, ord_info["px"], ord_info["sz"])
                        fills.append(
                            {
                                "ts_ms": now_ms,
                                "oid": ord_info.get("oid"),
                                "side": side_k,
                                "px": ord_info["px"],
                                "sz": ord_info["sz"],
                                "notional_usd": ord_info["px"] * ord_info["sz"],
                                "crossed": False,
                            }
                        )
                        active_orders.pop(side_k, None)

            # 2. Check session HWM drawdown circuit breaker
            cur_net = ledger.net_pnl_usd(book.mid_px)
            rest_peak_pnl = max(rest_peak_pnl, cur_net)
            if (rest_peak_pnl - cur_net) >= abs(params.max_session_drawdown_usd):
                halt_events.append(f"drawdown_stop:{cur_net - rest_peak_pnl:.2f}$")
                break

            # 3. Compute Avellaneda–Stoikov quotes (with adverse-markout widen & halt circuit breaker)
            sigma_tau = vol_est.update(book.observed_ms, book.mid_px)
            adverse_halt: str | None = None
            tox_mult = 1.0
            if len(fills) >= 3:
                mk5 = _compute_vw_markout(fills[-10:], mids_series, 5_000)
                if mk5 is not None:
                    if mk5 <= params.adverse_markout_halt_bps:
                        adverse_halt = f"adverse_markout_halt:{mk5:.1f}bps"
                    elif mk5 <= params.adverse_markout_widen_bps:
                        tox_mult = 1.5
            tkan_tilt = 0.0
            tkan_decayed = False
            if eff_tkan_engine is not None:
                tkan_tilt, d_snap = eff_tkan_engine.on_tick(book, ts_ms=now_ms, mid_px=book.mid_px)
                tkan_decayed = d_snap.decayed
            dec = compute_as_quotes(
                book,
                spec,
                inventory_sz=ledger.net_sz,
                sigma_tau_bps=sigma_tau,
                params=params,
                toxicity_mult=tox_mult,
                account_position_sz=ledger.start_sz + ledger.net_sz,
                tkan_tilt_bps=tkan_tilt,
                tkan_decayed=tkan_decayed,
            )
            eff_halt = fill_sync_halt or adverse_halt or dec.halt_reason
            if eff_halt:
                halt_events.append(eff_halt)
                to_cancel = [{"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None]
                if to_cancel:
                    try:
                        c_resps = adapter.cancel_all_open_orders(to_cancel)
                    except Exception as exc:
                        c_resps = [{"status": "err", "response": str(exc)}]
                    if _cancel_response_ok(c_resps):
                        quotes_cancelled += len(to_cancel)
                        active_orders.clear()
                    elif _cancel_response_confirmed_gone(c_resps):
                        active_orders.clear()
                else:
                    active_orders.clear()
            else:
                half_spreads.append(dec.half_spread_bps)
                sigmas.append(dec.sigma_tau_bps)
                desired = {
                    "buy": (dec.bid_px, dec.bid_sz, dec.bid_reduce_only),
                    "sell": (dec.ask_px, dec.ask_sz, dec.ask_reduce_only),
                }
                for side_k, (d_px, d_sz, d_red) in desired.items():
                    cur_ord = active_orders.get(side_k)
                    cur_tuple = (
                        (cur_ord["px"], cur_ord["sz"], bool(cur_ord.get("reduce_only", False))) if cur_ord else None
                    )
                    if not should_requote_side(
                        d_px,
                        d_sz,
                        cur_tuple,
                        mid_px=book.mid_px,
                        threshold_bps=params.requote_threshold_bps,
                        desired_reduce_only=d_red,
                    ):
                        requotes_skipped += 1
                        continue
                    # Cancel existing side order if present before replacing
                    if cur_ord is not None:
                        if cur_ord.get("oid") is not None:
                            try:
                                c_resps = adapter.cancel_all_open_orders([{"coin": coin, "oid": cur_ord["oid"]}])
                            except Exception as exc:
                                c_resps = [{"status": "err", "response": str(exc)}]
                            if _cancel_response_ok(c_resps):
                                quotes_cancelled += 1
                                active_orders.pop(side_k, None)
                            elif _cancel_response_confirmed_gone(c_resps):
                                active_orders.pop(side_k, None)
                                continue
                            else:
                                continue
                        else:
                            quotes_cancelled += 1
                            active_orders.pop(side_k, None)
                    # Place new passive ALO quote
                    if d_px is not None and d_sz > 0:
                        order = PlannedOrder(
                            coin=coin,
                            side=side_k,
                            limit_px=d_px,
                            sz=d_sz,
                            notional_usd=round(d_px * d_sz, 2),
                            tif="Alo",
                            reduce_only=d_red,
                        )
                        try:
                            resp = adapter.place_alo_order(order)
                        except Exception as exc:
                            resp = {
                                "status": f"ambiguous_exception:{type(exc).__name__}",
                                "response": f"{type(exc).__name__}: {exc}",
                            }
                        oid, status = _extract_order_oid(resp)
                        is_ambig = execute_live and oid is None and _is_ambiguous_order_status(status)
                        if not _is_ambiguous_order_status(status) and not status.startswith("err"):
                            quotes_placed += 1
                        if oid is not None:
                            all_mm_oids.add(oid)
                        if status in {"resting", "simulated_alo"}:
                            active_orders[side_k] = {"oid": oid, "px": d_px, "sz": d_sz, "reduce_only": bool(d_red)}
                        elif is_ambig:
                            ambiguous_subs.append(
                                {
                                    "side": side_k,
                                    "px": float(d_px),
                                    "sz": float(d_sz),
                                    "reduce_only": bool(d_red),
                                    "ts_ms": now_ms,
                                }
                            )
                            halt_events.append(f"ambiguous_placement:{side_k}")
                        if audit_log_path is not None:
                            is_dry = isinstance(adapter, DryRunAdapter) or (
                                isinstance(resp, dict) and resp.get("mode") == "dry_run"
                            )
                            audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                            with audit_log_path.open("a", encoding="utf-8") as fh:
                                fh.write(
                                    json.dumps(
                                        {
                                            "ts_ms": now_ms,
                                            "mode": "dry_run" if is_dry else "rest_live",
                                            "coin": coin,
                                            "status": status,
                                            "oid": oid,
                                            "order": order.to_dict(),
                                        },
                                        default=str,
                                    )
                                    + "\n"
                                )

            quote_rows.append(
                {
                    "ts_ms": now_ms,
                    "mid_px": book.mid_px,
                    "fair_px": dec.fair_px,
                    "reservation_px": dec.reservation_px,
                    "sigma_tau_bps": dec.sigma_tau_bps,
                    "q_norm": dec.q_norm,
                    "skew_bps": dec.skew_bps,
                    "half_spread_bps": dec.half_spread_bps,
                    "bid_px": dec.bid_px,
                    "ask_px": dec.ask_px,
                    "inventory_sz": ledger.net_sz,
                    "net_pnl_usd": ledger.net_pnl_usd(book.mid_px),
                }
            )

            if time.monotonic() >= deadline:
                break
            elapsed = time.monotonic() - loop_start
            sleep_for = min(max(0.0, poll_interval_sec - elapsed), max(0.0, deadline - time.monotonic()))
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        # Guaranteed cleanup: cancel every MM order created in this session so nothing is left orphaned.
        cancel_list: list[dict[str, Any]] = []
        if execute_live and account_address:
            oo_final = fetch_open_orders_checked(http, account_address)
            if oo_final is not None:
                _adopt_matching_open_orders_for_cleanup(coin, ambiguous_subs, oo_final, all_mm_oids)
                for o in oo_final:
                    if isinstance(o, dict) and str(o.get("coin")) == coin and o.get("oid") is not None:
                        if int(o["oid"]) in all_mm_oids:
                            cancel_list.append({"coin": coin, "oid": int(o["oid"])})
            else:
                cancel_list = [{"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None]
        else:
            cancel_list = [{"coin": coin, "oid": o.get("oid")} for o in active_orders.values()]
        if cancel_list:
            try:
                c_resps_fin = adapter.cancel_all_open_orders(cancel_list)
                if (not execute_live) or _cancel_response_ok(c_resps_fin):
                    cleanup_cancelled = len(cancel_list)
            except Exception:
                pass

        mm_orders_cleared = True
        if execute_live and account_address:
            mm_orders_cleared = False
            for _attempt in range(2):
                oo_check = fetch_open_orders_checked(http, account_address)
                if oo_check is None:
                    break
                _adopt_matching_open_orders_for_cleanup(coin, ambiguous_subs, oo_check, all_mm_oids)
                leftovers = [
                    {"coin": coin, "oid": int(o["oid"])}
                    for o in oo_check
                    if isinstance(o, dict)
                    and str(o.get("coin")) == coin
                    and o.get("oid") is not None
                    and int(o["oid"]) in all_mm_oids
                ]
                if not leftovers:
                    mm_orders_cleared = True
                    break
                try:
                    adapter.cancel_all_open_orders(leftovers)
                except Exception:
                    pass

        final_fills_synced = True
        if execute_live and account_address and ledger is not None and (all_mm_oids or ambiguous_subs):
            uf_fin = fetch_user_fills_checked(http, account_address)
            oo_fin_chk = fetch_open_orders_checked(http, account_address) if ambiguous_subs else []
            if uf_fin is None or oo_fin_chk is None:
                final_fills_synced = False
            else:
                if ambiguous_subs:
                    quotes_placed += _reconcile_ambiguous_submissions(
                        coin,
                        ambiguous_subs,
                        oo=oo_fin_chk,
                        uf=uf_fin,
                        active_orders=active_orders,
                        all_mm_oids=all_mm_oids,
                        started_ms=started_ms,
                    )
                _ingest_rest_fills(uf_fin)

        if (
            flatten_on_exit
            and live_init_ok
            and final_fills_synced
            and spec is not None
            and ledger is not None
            and last_mid > 0
            and abs(ledger.net_sz) > 1e-12
        ):
            unwind_sz = round_hl_size(abs(ledger.net_sz), spec.sz_decimals)
            unwind_side = "sell" if ledger.net_sz > 0 else "buy"
            acct_pos = ledger.start_sz + ledger.net_sz
            flat_reduce_only = reduce_only_is_valid(unwind_side, unwind_sz, acct_pos)
            closes_full_acct = flat_reduce_only and abs(unwind_sz - abs(acct_pos)) <= max(
                1e-9, 0.5 * (10.0 ** -spec.sz_decimals)
            )
            min_flat_usd = 0.50 if closes_full_acct else 10.5
            if unwind_sz > 0 and unwind_sz * last_mid >= min_flat_usd and hasattr(adapter, "place_ioc_order"):
                raw_px = last_mid * (0.9975 if unwind_side == "sell" else 1.0025)
                limit_px = round_hl_price(raw_px, spec.sz_decimals, side=unwind_side)
                flat_ord = PlannedOrder(
                    coin=coin,
                    side=unwind_side,
                    limit_px=limit_px,
                    sz=unwind_sz,
                    notional_usd=round(unwind_sz * last_mid, 2),
                    tif="Ioc",
                    reduce_only=flat_reduce_only,
                )
                try:
                    flat_resp = adapter.place_ioc_order(flat_ord)
                    flat_oid = _extract_order_oid(flat_resp)[0]
                    if flat_oid is not None:
                        all_mm_oids.add(flat_oid)
                    filled_sz, filled_px = _extract_ioc_fill(
                        flat_resp, fallback_sz=unwind_sz, fallback_px=last_mid, execute_live=execute_live
                    )
                    if filled_sz > 0:
                        flattened_exit_sz = filled_sz
                        ledger.on_fill(unwind_side, filled_px, filled_sz, fee_usd=filled_sz * filled_px * 4.5e-4)
                        fills.append(
                            {
                                "ts_ms": int(time.time() * 1000),
                                "oid": flat_oid,
                                "side": unwind_side,
                                "px": filled_px,
                                "sz": filled_sz,
                                "notional_usd": filled_sz * filled_px,
                                "crossed": True,
                            }
                        )
                    if audit_log_path is not None:
                        is_dry_flat = (
                            (not execute_live)
                            or isinstance(adapter, DryRunAdapter)
                            or (isinstance(flat_resp, dict) and flat_resp.get("mode") == "dry_run")
                        )
                        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                        with audit_log_path.open("a", encoding="utf-8") as fh:
                            fh.write(
                                json.dumps(
                                    {
                                        "ts_ms": int(time.time() * 1000),
                                        "mode": "dry_run" if is_dry_flat else "rest_flatten_ioc",
                                        "action": "rest_flatten_ioc",
                                        "coin": coin,
                                        "oid": _extract_order_oid(flat_resp)[0],
                                        "status": "flatten",
                                        "filled_sz": filled_sz,
                                        "order": flat_ord.to_dict(),
                                    },
                                    default=str,
                                )
                                + "\n"
                            )
                except Exception:
                    pass

        if dead_man_armed and not mm_orders_cleared:
            dms_left_armed = True
        if dead_man_armed and mm_orders_cleared and hasattr(adapter, "schedule_cancel"):
            try:
                adapter.schedule_cancel(None)
            except Exception:
                pass
        if owns_client:
            http.close()

    ended_ms = int(time.time() * 1000)
    maker_vol = sum(f["notional_usd"] for f in fills if not f.get("crossed", False))
    tot_vol = sum(f["notional_usd"] for f in fills)
    assert spec is not None and ledger is not None
    rest_api_reqs = quotes_placed + quotes_cancelled + cleanup_cancelled + dead_man_refreshes
    summary = MMSessionSummary(
        mode="testnet_live_mm" if execute_live else "testnet_dry_run_mm",
        coin=coin,
        started_ms=started_ms,
        ended_ms=ended_ms,
        ticks_observed=ticks_observed,
        quotes_placed=quotes_placed,
        quotes_cancelled=quotes_cancelled,
        requotes_skipped_deadband=requotes_skipped,
        fills_count=len(fills),
        buy_fills=ledger.buy_fills,
        sell_fills=ledger.sell_fills,
        volume_usd=round(ledger.volume_usd, 2),
        maker_share_pct=round(maker_vol / tot_vol * 100.0, 1) if tot_vol > 0 else (100.0 if not fills else 0.0),
        start_inventory_sz=round(start_inv_sz, spec.sz_decimals),
        end_inventory_sz=round(ledger.net_sz, spec.sz_decimals),
        max_abs_inventory_usd=round(ledger.max_abs_inv_usd, 2),
        avg_half_spread_bps=round(float(np.mean(half_spreads)), 2) if half_spreads else 0.0,
        avg_sigma_tau_bps=round(float(np.mean(sigmas)), 2) if sigmas else 0.0,
        realized_spread_pnl_usd=round(ledger.realized_pnl_usd, 4),
        inventory_mtm_pnl_usd=round(ledger.unrealized_pnl_usd(last_mid), 4),
        fees_usd=round(-ledger.fees_usd, 4),
        net_pnl_usd=round(ledger.net_pnl_usd(last_mid), 4),
        vw_markout_5s_bps=_compute_vw_markout(fills, mids_series, 5_000),
        vw_markout_30s_bps=_compute_vw_markout(fills, mids_series, 30_000),
        halt_events=halt_events[:20],
        final_cleanup_cancelled=cleanup_cancelled,
        flattened_exit_sz=round(flattened_exit_sz, spec.sz_decimals),
        dead_man_refreshes=dead_man_refreshes,
        dms_left_armed=dms_left_armed,
        api_requests_per_usd_vol=round(rest_api_reqs / max(ledger.volume_usd, 1.0), 3),
    )
    return summary, pd.DataFrame(fills), pd.DataFrame(quote_rows)


# --------------------------------------------------------------------------- Calibration & Grid Sweep


def calibrate_as_arrival_intensity(
    l2_df: pd.DataFrame,
    trades_df: pd.DataFrame | None = None,
    *,
    coin: str = "ETH",
    horizon_sec: float = 30.0,
    window_sec: float = 5.0,
    adverse_horizon_sec: float | None = None,
    deltas_bps: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0),
    step_sec: float | None = None,
    maker_fee_bps: float = 1.5,
    min_windows_ok: int = 50,
    min_r2_ok: float = 0.5,
    separate_adverse_fills: bool = True,
    adverse_drift_threshold_bps: float = 1.5,
    is_growth_mode: bool | None = None,
) -> ArrivalCalibrationResult:
    """Calibrate Avellaneda–Stoikov ``(kappa, A)`` and 1s volatility from recorded L2 + trades.

    Uses Poisson hazard inversion over stepped quoting windows ``[t_j, t_j + window_sec]``:
    ``lambda(delta) = -ln(1 - p_fill(delta)) / window_sec``, then fits
    ``ln(lambda(delta)) = ln(A) - kappa * delta`` via weighted least squares.
    """
    if l2_df.empty:
        raise ValueError("l2_df is empty")
    has_exch_clock = (
        "book_time_ms" in l2_df.columns
        and bool((pd.to_numeric(l2_df["book_time_ms"], errors="coerce") > 0).all())
        and (trades_df is None or trades_df.empty or "trade_time_ms" in trades_df.columns)
    )
    if has_exch_clock and (trades_df is not None and not trades_df.empty and "recv_ms" not in trades_df.columns):
        ts_col = "book_time_ms"
        t_col_sel = "trade_time_ms"
    elif "recv_ms" in l2_df.columns and (trades_df is None or trades_df.empty or "recv_ms" in trades_df.columns):
        ts_col = "recv_ms"
        t_col_sel = "recv_ms"
    elif has_exch_clock:
        ts_col = "book_time_ms"
        t_col_sel = "trade_time_ms"
    else:
        ts_col = "recv_ms" if "recv_ms" in l2_df.columns else "book_time_ms"
        t_col_sel = "trade_time_ms" if (trades_df is not None and "trade_time_ms" in trades_df.columns) else "recv_ms"
    df = l2_df.sort_values(ts_col).reset_index(drop=True)
    ts = df[ts_col].to_numpy(dtype=np.int64)
    bids = df["best_bid"].to_numpy(dtype=np.float64)
    asks = df["best_ask"].to_numpy(dtype=np.float64)
    mids = 0.5 * (bids + asks)
    spreads_bps = (asks - bids) / np.maximum(mids, 1e-12) * 1e4
    med_book_spread_bps = float(np.median(spreads_bps))
    duration_sec = max(1.0, (int(ts[-1]) - int(ts[0])) / 1000.0)

    # 1. Resampled 1-second mid-price realized volatility (avoids tick bid-ask bounce bias)
    sec_df = pd.DataFrame({"sec": ts // 1000, "mid": mids}).groupby("sec", as_index=True)["mid"].last()
    if len(sec_df) >= 3:
        full_idx = np.arange(int(sec_df.index[0]), int(sec_df.index[-1]) + 1)
        sec_aligned = sec_df.reindex(full_idx).ffill(limit=5).to_numpy(dtype=np.float64)
        # Difference BEFORE dropping NaNs so feed outages > 5s are never stitched into fake 1s returns
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_rets = np.diff(np.log(sec_aligned))
        rets_bps = raw_rets[np.isfinite(raw_rets)] * 1e4
        rets_bps = np.clip(rets_bps, -100.0, 100.0)
        sigma_1s = float(np.std(rets_bps, ddof=1)) if len(rets_bps) >= 2 else 1.5
    else:
        sigma_1s = 1.5
    sigma_1s = max(0.1, sigma_1s)
    sigma_tau = sigma_1s * math.sqrt(max(1.0, horizon_sec))

    # 2. Prepare trades arrays if available (aligned to same clock domain & filtered >= ts[0])
    tr_ts = np.array([], dtype=np.int64)
    tr_px = np.array([], dtype=np.float64)
    tr_is_buy = np.array([], dtype=bool)
    if trades_df is not None and not trades_df.empty:
        tdf = trades_df.sort_values(t_col_sel)
        tdf = tdf[tdf[t_col_sel] >= int(ts[0])]
        if "book_time_ms" in df.columns and "trade_time_ms" in tdf.columns:
            valid_bt = pd.to_numeric(df["book_time_ms"], errors="coerce")
            valid_bt = valid_bt[valid_bt > 0]
            if not valid_bt.empty:
                min_bt_ms = int(valid_bt.min()) - 1_000
                tdf = tdf[pd.to_numeric(tdf["trade_time_ms"], errors="coerce").fillna(0) >= min_bt_ms]
        tr_ts = tdf[t_col_sel].to_numpy(dtype=np.int64)
        tr_px = tdf["px"].to_numpy(dtype=np.float64)
        tr_is_buy = tdf["side"].astype(str).isin({"buy", "B"}).to_numpy()

    # 3. Quoting windows. Default step = window length (non-overlapping): overlapping windows
    #    share fills, violate the independent-trial assumption of the hazard inversion and
    #    inflate the apparent sample size / R^2.
    win_ms = int(max(1.0, window_sec) * 1000)
    adv_ms = int(
        max(
            1.0,
            window_sec,
            adverse_horizon_sec if adverse_horizon_sec is not None else window_sec,
        )
        * 1000
    )
    step_ms = int(max(1.0, step_sec if step_sec is not None else window_sec) * 1000)
    t_start = int(ts[0])
    t_end = int(ts[-1]) - win_ms
    epochs = list(range(t_start, max(t_start + 1, t_end + 1), step_ms))
    if not epochs:
        epochs = [t_start]

    # Precompute window extrema AND end-of-window adverse drift per epoch using strictly causal m0 prevailing AT t0
    bid_excursions_bps: list[float] = []
    ask_excursions_bps: list[float] = []
    bid_adverse_drift_bps: list[float] = []
    ask_adverse_drift_bps: list[float] = []
    for t0 in epochs:
        i0 = max(0, int(np.searchsorted(ts, t0, side="right")) - 1)
        i_lo = int(np.searchsorted(ts, t0, side="left"))
        i1 = int(np.searchsorted(ts, t0 + win_ms, side="right"))
        if i0 >= len(ts):
            continue
        m0 = float(mids[i0])
        if m0 <= 0:
            continue
        sl_start = i_lo if i1 > i_lo else i0
        sl_end = max(sl_start + 1, i1)
        i_adv = i1 if adv_ms == win_ms else int(np.searchsorted(ts, t0 + adv_ms, side="right"))
        adv_end = max(sl_start + 1, i_adv)
        i_end = min(len(mids) - 1, max(i0, adv_end - 1))
        m_end = float(mids[i_end])
        lo_px = float(np.min(asks[sl_start:sl_end]))
        hi_px = float(np.max(bids[sl_start:sl_end]))
        if len(tr_ts) > 0:
            j0 = int(np.searchsorted(tr_ts, t0, side="left"))
            j1 = int(np.searchsorted(tr_ts, t0 + win_ms, side="right"))
            if j1 > j0:
                sells = tr_px[j0:j1][~tr_is_buy[j0:j1]]
                buys = tr_px[j0:j1][tr_is_buy[j0:j1]]
                if len(sells) > 0:
                    lo_px = min(lo_px, float(np.min(sells)))
                if len(buys) > 0:
                    hi_px = max(hi_px, float(np.max(buys)))
        bid_excursions_bps.append((m0 - lo_px) / m0 * 1e4)
        ask_excursions_bps.append((hi_px - m0) / m0 * 1e4)
        # Positive value = window mid drifted AGAINST the resting side by t0 + win_ms
        bid_adverse_drift_bps.append((m0 - m_end) / m0 * 1e4)
        ask_adverse_drift_bps.append((m_end - m0) / m0 * 1e4)

    exc = np.array(bid_excursions_bps + ask_excursions_bps, dtype=np.float64)
    adv_drift = np.array(bid_adverse_drift_bps + ask_adverse_drift_bps, dtype=np.float64)
    adv_mask = adv_drift >= max(0.0, float(adverse_drift_threshold_bps))
    n_trials = max(1, len(exc))
    raw_curve: list[dict[str, float]] = []
    fit_x: list[float] = []
    fit_y: list[float] = []
    fit_w: list[float] = []
    fit_y_non_adv: list[float] = []
    fit_w_non_adv: list[float] = []
    non_adv_hit_counts: list[int] = []
    adv_hit_counts: list[int] = []
    toxicity_by_depth_bps: dict[str, float] = {}
    last_nonzero_tox_bps: float = 0.0
    zero_hit_tox_keys: list[str] = []

    for d in deltas_bps:
        hit_mask = exc >= d
        hits = int(np.sum(hit_mask))
        adv_hits = int(np.sum(hit_mask & adv_mask))
        non_adv_hits = max(0, hits - adv_hits)
        key_d = f"{float(d):g}"
        if hits > 0:
            # Measure post-fill adverse toxicity relative to the resting quote fill price (m0 +/- d),
            # not from mid m0, preventing the tox(d) > d back-of-book death spiral.
            depth_tox_bps = max(0.0, float(np.mean(adv_drift[hit_mask] - float(d))))
            if depth_tox_bps > 0.0:
                last_nonzero_tox_bps = depth_tox_bps
        else:
            depth_tox_bps = last_nonzero_tox_bps
            if last_nonzero_tox_bps <= 0.0:
                zero_hit_tox_keys.append(key_d)
        toxicity_by_depth_bps[key_d] = round(depth_tox_bps, 4)
        p_hit = hits / n_trials
        # Haldane-Anscombe (+0.5) keeps zero-hit deltas in the fit instead of dropping them,
        # which biased kappa low (only the near-touch, high-hit deltas survived).
        p_eff = min((hits + 0.5) / (n_trials + 1.0), 1.0 - 0.5 / n_trials)
        lam = -math.log(max(1.0 - p_eff, 1e-9)) / max(1.0, window_sec)
        p_eff_na = min((non_adv_hits + 0.5) / (n_trials + 1.0), 1.0 - 0.5 / n_trials)
        lam_na = -math.log(max(1.0 - p_eff_na, 1e-9)) / max(1.0, window_sec)
        fit_x.append(float(d))
        fit_y.append(math.log(max(lam, 1e-9)))
        fit_w.append(float(hits) + 0.5)
        fit_y_non_adv.append(math.log(max(lam_na, 1e-9)))
        fit_w_non_adv.append(float(non_adv_hits) + 0.5)
        non_adv_hit_counts.append(non_adv_hits)
        adv_hit_counts.append(adv_hits)
        if hits == 0:
            lam = 0.0
        if non_adv_hits == 0:
            lam_na = 0.0
        raw_curve.append(
            {
                "delta_bps": float(d),
                "hits": float(hits),
                "adverse_hits": float(adv_hits),
                "non_adverse_hits": float(non_adv_hits),
                "fill_prob": round(p_hit, 4),
                "lambda_per_sec": round(lam, 6),
                "lambda_non_adverse_per_sec": round(lam_na, 6),
            }
        )

    # 4. Weighted log-linear regression: ln(lambda) = ln(A) - kappa * delta
    # Exclude in-spread plateau points (delta <= 0.5 * median_book_spread_bps) when >= 2 points exist above half-spread,
    # and cap zero-hit tail bins at the FIRST zero-hit depth so repeated trailing zeros do not flatten kappa.
    half_sp_floor = 0.5 * med_book_spread_bps
    above_idxs = [idx_f for idx_f, dx in enumerate(fit_x) if dx > half_sp_floor]
    cand_idxs = above_idxs if len(above_idxs) >= 2 else list(range(len(fit_x)))
    trimmed_idxs: list[int] = []
    seen_zero_hit = False
    for idx_f in cand_idxs:
        is_zero = raw_curve[idx_f]["hits"] <= 0.0
        if is_zero:
            if seen_zero_hit:
                continue
            seen_zero_hit = True
        trimmed_idxs.append(idx_f)
    use_idxs = trimmed_idxs if len(trimmed_idxs) >= 2 else cand_idxs
    if len(use_idxs) >= 2:
        x = np.array([fit_x[k] for k in use_idxs], dtype=np.float64)
        y = np.array([fit_y[k] for k in use_idxs], dtype=np.float64)
        w = np.array([fit_w[k] for k in use_idxs], dtype=np.float64)
        w_sum = float(np.sum(w))
        x_bar = float(np.sum(w * x) / w_sum)
        y_bar = float(np.sum(w * y) / w_sum)
        denom = float(np.sum(w * (x - x_bar) ** 2))
        slope = float(np.sum(w * (x - x_bar) * (y - y_bar)) / denom) if denom > 1e-12 else -0.35
        intercept = y_bar - slope * x_bar
        y_hat = intercept + slope * x
        ss_res = float(np.sum(w * (y - y_hat) ** 2))
        ss_tot = float(np.sum(w * (y - y_bar) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        kappa = min(max(-slope, 0.05), 2.5)
        a_rate = math.exp(min(max(intercept, -10.0), 5.0))
    else:
        kappa = 0.35
        a_rate = 0.25
        r2 = 0.0

    # 5. Lalor-Swishchuk (2026) non-adverse arrival hazard fit (excluding directional sweeps)
    if len(use_idxs) >= 2 and sum(1 for k in use_idxs if non_adv_hit_counts[k] > 0) >= 2:
        x_na = np.array([fit_x[k] for k in use_idxs], dtype=np.float64)
        y_na = np.array([fit_y_non_adv[k] for k in use_idxs], dtype=np.float64)
        w_na = np.array([fit_w_non_adv[k] for k in use_idxs], dtype=np.float64)
        w_na_sum = float(np.sum(w_na))
        x_na_bar = float(np.sum(w_na * x_na) / w_na_sum)
        y_na_bar = float(np.sum(w_na * y_na) / w_na_sum)
        denom_na = float(np.sum(w_na * (x_na - x_na_bar) ** 2))
        slope_na = float(np.sum(w_na * (x_na - x_na_bar) * (y_na - y_na_bar)) / denom_na) if denom_na > 1e-12 else -kappa
        intercept_na = y_na_bar - slope_na * x_na_bar
        kappa_non_adv = min(max(-slope_na, 0.05), 2.5)
        a_non_adv = math.exp(min(max(intercept_na, -10.0), 5.0))
    else:
        kappa_non_adv = kappa
        a_non_adv = a_rate

    tot_hits_sum = sum(int(r["hits"]) for r in raw_curve)
    adv_hits_sum = sum(adv_hit_counts)
    adv_share = (adv_hits_sum / tot_hits_sum) if tot_hits_sum > 0 else 0.0

    if separate_adverse_fills and adv_share > 0.0:
        # Non-adverse fills earn 1/kappa_non_adv while toxic sweeps impose an adverse-share surcharge
        base_adv_term = max(1.0 / kappa, 1.0 / kappa_non_adv)
        eff_adv_term = round(min(40.0, base_adv_term * (1.0 + 0.5 * adv_share)), 2)
    else:
        eff_adv_term = round(1.0 / kappa, 2)

    for zk in zero_hit_tox_keys:
        toxicity_by_depth_bps[zk] = round(eff_adv_term, 4)

    depth_curve = [
        {**row, "fitted_lambda": round(a_rate * math.exp(-kappa * row["delta_bps"]), 6)}
        for row in raw_curve
    ]

    return ArrivalCalibrationResult(
        coin=coin,
        duration_sec=round(duration_sec, 2),
        l2_ticks=len(df),
        trades_count=len(tr_ts),
        empirical_sigma_1s_bps=round(sigma_1s, 3),
        empirical_sigma_tau_bps=round(sigma_tau, 2),
        horizon_sec=float(horizon_sec),
        median_book_spread_bps=round(float(np.median(spreads_bps)), 3),
        kappa_per_bp=round(kappa, 4),
        arrival_a_per_sec=round(a_rate, 4),
        r2_fit=round(r2, 4),
        # Minimum profitable half-spread: adverse-selection term plus the maker fee paid
        # on each fill (the inventory term 0.5*gamma*sigma^2*tau is added by the quoting engine).
        implied_min_half_spread_bps=round(eff_adv_term + max(0.0, maker_fee_bps), 2),
        depth_curve=depth_curve,
        adverse_term_bps=eff_adv_term,
        maker_fee_bps=float(maker_fee_bps),
        n_windows=len(bid_excursions_bps),
        fit_points=int(sum(1 for row in raw_curve if row["hits"] > 0)),
        observed_at_ms=int(ts[-1]),
        calibration_ok=bool(
            len(bid_excursions_bps) >= min_windows_ok
            and r2 >= min_r2_ok
            and sum(1 for row in raw_curve if row["hits"] > 0) >= 4
        ),
        kappa_non_adverse_per_bp=round(kappa_non_adv, 4),
        arrival_a_non_adverse_per_sec=round(a_non_adv, 4),
        adverse_fill_share=round(adv_share, 4),
        toxicity_by_depth_bps=toxicity_by_depth_bps,
        adverse_horizon_sec=round(adv_ms / 1000.0, 2),
        is_growth_mode=(
            bool(is_growth_mode)
            if is_growth_mode is not None
            else bool(is_hip3_growth_market(coin) and float(maker_fee_bps) <= HIP3_GROWTH_MAKER_FEE_BPS + 1e-9)
        ),
    )


calibrate_arrival_from_l2 = calibrate_as_arrival_intensity


def interpolate_depth_toxicity_bps(
    depth_bps: float,
    toxicity_by_depth_bps: dict[str, float] | dict[float, float] | None,
) -> float:
    """Linearly interpolate expected adverse markout toxicity (bps) at quote depth ``depth_bps``."""
    if not toxicity_by_depth_bps or not math.isfinite(depth_bps):
        return 0.0
    pts: list[tuple[float, float]] = []
    for k, v in toxicity_by_depth_bps.items():
        try:
            kd = float(k)
            kv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(kd) and math.isfinite(kv):
            pts.append((kd, kv))
    if not pts:
        return 0.0
    pts.sort(key=lambda item: item[0])
    carried: list[tuple[float, float]] = []
    last_pos = 0.0
    for kd, kv in pts:
        if kv <= 0.0 and last_pos > 0.0:
            kv = last_pos
        elif kv > 0.0:
            last_pos = max(last_pos, kv)
        carried.append((kd, kv))
    pts = carried
    if depth_bps <= pts[0][0]:
        return pts[0][1]
    if depth_bps >= pts[-1][0]:
        return pts[-1][1]
    for (d0, v0), (d1, v1) in zip(pts[:-1], pts[1:]):
        if d0 <= depth_bps <= d1:
            if d1 - d0 <= 1e-12:
                return v0
            t = (depth_bps - d0) / (d1 - d0)
            return v0 + t * (v1 - v0)
    return pts[-1][1]


def sweep_as_parameters_on_l2(
    l2_df: pd.DataFrame,
    spec: AssetSpec,
    *,
    trades_df: pd.DataFrame | None = None,
    gammas: tuple[float, ...] = (0.01, 0.03, 0.08, 0.15),
    kappas: tuple[float, ...] = (0.20, 0.35, 0.60),
    base_params: ASParams = ASParams(),
) -> pd.DataFrame:
    """Grid-sweep ``(gamma, kappa)`` on recorded L2 + trades to compare spread capture & markout."""
    rows: list[dict[str, Any]] = []
    for g in gammas:
        for k in sorted({round(float(kv), 4) for kv in kappas if kv > 0}):
            p = ASParams(**{**base_params.to_dict(), "gamma": float(g), "kappa": float(k)})
            summ, _, _ = simulate_avellaneda_stoikov_on_l2(l2_df, spec, trades_df=trades_df, params=p)
            rows.append(
                {
                    "gamma": float(g),
                    "kappa": float(k),
                    "fills": summ.fills_count,
                    "buy_fills": summ.buy_fills,
                    "sell_fills": summ.sell_fills,
                    "volume_usd": summ.volume_usd,
                    "avg_half_spread_bps": summ.avg_half_spread_bps,
                    "max_abs_inv_usd": summ.max_abs_inventory_usd,
                    "spread_pnl_usd": summ.realized_spread_pnl_usd,
                    "mtm_pnl_usd": summ.inventory_mtm_pnl_usd,
                    "fees_usd": summ.fees_usd,
                    "net_pnl_usd": summ.net_pnl_usd,
                    "markout_5s_bps": summ.vw_markout_5s_bps,
                    "markout_30s_bps": summ.vw_markout_30s_bps,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["net_pnl_usd", "fills"], ascending=[False, False]).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- Live WebSocket MM Loop (v2: Lead-Lag + batchModify + scheduleCancel + Multi-Coin)

BINANCE_FUTURES_STREAM_URL = "wss://fstream.binance.com/stream"


def binance_futures_symbol(coin: str) -> str | None:
    """Map Hyperliquid perp symbol to Binance USD-M Futures symbol (e.g. ``kPEPE`` -> ``1000PEPEUSDT``), or ``None`` for HIP-3 ``dex:SYMBOL`` tickers."""
    if ":" in coin:
        return None
    if len(coin) > 1 and coin.startswith("k") and coin[1].isupper():
        return f"1000{coin[1:].upper()}USDT"
    return f"{coin.upper()}USDT"


async def _binance_lead_reader(
    coins: list[str],
    estimators: dict[str, LeadLagEstimator],
    stop_event: asyncio.Event,
    wakeup_event: asyncio.Event | None = None,
) -> None:
    """Background Binance Futures ``bookTicker`` WS reader with auto-reconnect and ``k*`` mapping."""
    import websockets

    sym_to_coin = {sym: c for c in coins if c and (sym := binance_futures_symbol(c)) is not None}
    if not sym_to_coin:
        return
    streams = "/".join(f"{sym.lower()}@bookTicker" for sym in sym_to_coin)
    url = f"{BINANCE_FUTURES_STREAM_URL}?streams={streams}"
    failures = 0
    while not stop_event.is_set():
        try:
            async with websockets.connect(url, open_timeout=6, ping_interval=20) as ws:
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    failures = 0
                    msg = json.loads(raw)
                    data = msg.get("data") if isinstance(msg, dict) and "data" in msg else msg
                    if not isinstance(data, dict):
                        continue
                    coin = sym_to_coin.get(str(data.get("s", "")).upper())
                    if coin is None:
                        continue
                    bid = float(data.get("b", 0.0) or 0.0)
                    ask = float(data.get("a", 0.0) or 0.0)
                    if bid > 0 and ask >= bid:
                        estimators[coin].update_cex(int(time.time() * 1000), 0.5 * (bid + ask))
                        if wakeup_event is not None:
                            wakeup_event.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            for est in estimators.values():
                est.clear_cex()
            if stop_event.is_set():
                return
            failures += 1
            backoff_s = min(5.0, 0.5 * (2 ** min(failures - 1, 4)))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff_s)
            except asyncio.TimeoutError:
                continue


_MM_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")


def _cancel_response_ok(cancel_resps: Any) -> bool:
    """Return True when an explicit cancel confirmed the order was removed without error.

    Returns False when the cancel reported an exchange error (e.g. order already filled/cancelled
    or rate-limited), so failed ``batchModify`` fallback never re-places on stale inventory or
    stacks a duplicate quote on top of an uncancelled resting order.
    """
    if isinstance(cancel_resps, int):
        return cancel_resps > 0
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    for item in cancel_resps:
        if not isinstance(item, dict):
            continue
        if item.get("status") == "err" or item.get("error"):
            return False
        if item.get("mode") == "dry_run":
            continue
        sdk_resp = _unwrap_sdk_response(item)
        if sdk_resp is not None:
            statuses, err_msg = extract_hl_order_statuses(sdk_resp)
            if err_msg is not None:
                return False
            for st in statuses:
                if isinstance(st, dict) and st.get("error"):
                    return False
                if isinstance(st, str) and "error" in st.lower():
                    return False
    return True


def _cancel_response_confirmed_gone(cancel_resps: Any) -> bool:
    """Return True when every cancel status indicates the order was already filled/cancelled/gone.

    Distinguishes an order that is verifiably no longer resting on the book (safe to drop from
    ``active_orders``, unsafe to immediately re-quote before fill ingestion) from an HTTP 429 or
    transport timeout where ``prev_oid`` may STILL rest live on the book (must keep ``prev_oid`` in
    ``active_orders`` so subsequent ticks never stack duplicate orders).
    """
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    saw_gone = False
    for item in cancel_resps:
        if not isinstance(item, dict) or item.get("status") == "err" or item.get("error"):
            return False
        sdk_resp = _unwrap_sdk_response(item)
        if sdk_resp is None:
            return False
        statuses, err_msg = extract_hl_order_statuses(sdk_resp)
        if err_msg is not None or not statuses:
            return False
        for st in statuses:
            if st == "success":
                continue
            if isinstance(st, dict) and st.get("error"):
                err_l = str(st.get("error")).lower()
                if any(m in err_l for m in _MM_CANCEL_GONE_MARKERS):
                    saw_gone = True
                    continue
            return False
    return saw_gone


async def _sync_coin_quotes_atomic(
    coin: str,
    dec: MMQuoteDecision,
    active_orders: dict[str, dict[str, Any]],
    all_mm_oids: set[int],
    adapter: Any,
    *,
    mid_px: float,
    params: ASParams,
    recv_ms: int,
    audit_log_path: Path | None,
    prefer_explicit_cancel: bool = False,
    execute_live: bool = False,
    ambiguous_out: list[dict[str, Any]] | None = None,
    attempts_out: list[int] | None = None,
) -> tuple[int, int, int, int]:
    """Synchronize bid/ask for one coin using HyperCore priority-aware cancel/modify/place.

    HyperCore sorts explicit ``cancel`` ahead of incoming taker IOCs inside a block,
    whereas ``modify`` (``batchModify``) does NOT receive cancel priority. Therefore:
    - Routine calm requotes (``prefer_explicit_cancel=False``) use atomic ``modify_bulk_alo_orders``
      to conserve API rate-limit budget (1 request per 1 USDC traded).
    - Urgent toxic-flow / Binance Lead-Lag defensive moves (``prefer_explicit_cancel=True``)
      bypass ``modify`` and send explicit ``cancel`` first so stale quotes beat incoming snipers,
      then place fresh ``Alo`` quotes.

    Returns ``(placed_cnt, modified_cnt, cancelled_cnt, skipped_cnt)``.
    """
    desired = {
        "buy": (dec.bid_px, dec.bid_sz, dec.bid_reduce_only),
        "sell": (dec.ask_px, dec.ask_sz, dec.ask_reduce_only),
    }
    to_cancel: list[dict[str, Any]] = []
    cancel_sides: list[str] = []
    to_modify: list[tuple[str, int, PlannedOrder]] = []
    to_place: list[tuple[str, PlannedOrder]] = []
    deferred_after_cancel: list[tuple[str, PlannedOrder]] = []
    skipped = 0

    for side_k, (d_px, d_sz, d_red) in desired.items():
        cur_ord = active_orders.get(side_k)
        cur_tuple = (
            (cur_ord["px"], cur_ord["sz"], bool(cur_ord.get("reduce_only", False))) if cur_ord else None
        )
        if not should_requote_side(
            d_px,
            d_sz,
            cur_tuple,
            mid_px=mid_px,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=d_red,
        ):
            skipped += 1
            continue
        if d_px is None or d_sz <= 0:
            if cur_ord is not None:
                if cur_ord.get("oid") is not None:
                    to_cancel.append({"coin": coin, "oid": cur_ord["oid"]})
                    cancel_sides.append(side_k)
                else:
                    active_orders.pop(side_k, None)
            continue
        order = PlannedOrder(
            coin=coin,
            side=side_k,
            limit_px=d_px,
            sz=d_sz,
            notional_usd=round(d_px * d_sz, 2),
            tif="Alo",
            reduce_only=d_red,
        )
        can_use_modify = (
            not prefer_explicit_cancel
            and cur_ord is not None
            and cur_ord.get("oid") is not None
            and hasattr(adapter, "modify_bulk_alo_orders")
        )
        if can_use_modify:
            to_modify.append((side_k, int(cur_ord["oid"]), order))
        else:
            if cur_ord is not None and cur_ord.get("oid") is not None:
                to_cancel.append({"coin": coin, "oid": cur_ord["oid"]})
                cancel_sides.append(side_k)
                deferred_after_cancel.append((side_k, order))
            else:
                if cur_ord is not None:
                    active_orders.pop(side_k, None)
                to_place.append((side_k, order))

    cancelled = 0
    api_attempts = 0
    if to_cancel:
        api_attempts += len(to_cancel)
        try:
            if prefer_explicit_cancel:
                try:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel, fast=True)
                except TypeError:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel)
            else:
                cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel)
        except Exception as exc:
            cancel_resps = [{"status": "err", "response": str(exc)}]
        if _cancel_response_ok(cancel_resps):
            for side_k in cancel_sides:
                active_orders.pop(side_k, None)
            cancelled += len(to_cancel)
            to_place.extend(deferred_after_cancel)
        elif _cancel_response_confirmed_gone(cancel_resps):
            for side_k in cancel_sides:
                active_orders.pop(side_k, None)

    modified = 0
    if to_modify:
        api_attempts += len(to_modify)
        try:
            mod_resps = await asyncio.to_thread(adapter.modify_bulk_alo_orders, [(oid, o) for _, oid, o in to_modify])
            if not isinstance(mod_resps, list):
                mod_resps = [{"status": "invalid_response", "response": "invalid_modify_response"} for _ in to_modify]
        except Exception as exc:
            mod_resps = [
                {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                for _ in to_modify
            ]
        if len(mod_resps) < len(to_modify):
            mod_resps = list(mod_resps) + [
                {"status": "unknown", "response": "missing_modify_status"} for _ in range(len(to_modify) - len(mod_resps))
            ]
        for (side_k, prev_oid, order), resp in zip(to_modify, mod_resps, strict=False):
            new_oid, status = _extract_order_oid(resp)
            if status in {"resting", "simulated_alo"} and new_oid is not None:
                modified += 1
                all_mm_oids.add(new_oid)
                active_orders[side_k] = {
                    "oid": new_oid,
                    "px": order.limit_px,
                    "sz": order.sz,
                    "reduce_only": bool(order.reduce_only),
                }
            elif status == "filled":
                modified += 1
                if new_oid is not None:
                    all_mm_oids.add(new_oid)
                active_orders.pop(side_k, None)
            else:
                # Modify rejected/failed: prev_oid may STILL rest live on the book (e.g. ALO cross
                # rejection, HTTP 429, or transport timeout) OR may have already filled/cancelled.
                # Never pop active_orders[side_k] before cancel confirms removal; otherwise a failed
                # cancel leaves prev_oid resting invisibly and the next tick stacks a duplicate order!
                if new_oid is not None:
                    all_mm_oids.add(new_oid)
                cancel_req = [{"coin": coin, "oid": prev_oid}]
                api_attempts += 1
                try:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_req, fast=True)
                except TypeError:
                    try:
                        cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_req)
                    except Exception as exc:
                        cancel_resps = [{"status": "err", "response": f"{type(exc).__name__}: {exc}"}]
                except Exception as exc:
                    cancel_resps = [{"status": "err", "response": f"{type(exc).__name__}: {exc}"}]
                if _cancel_response_ok(cancel_resps):
                    active_orders.pop(side_k, None)
                    cancelled += 1
                    to_place.append((side_k, order))
                elif _cancel_response_confirmed_gone(cancel_resps):
                    # Order already filled/cancelled (or replaced by a timed-out modify): drop prev_oid and reconcile before re-quoting.
                    active_orders.pop(side_k, None)
                    if execute_live and new_oid is None and _is_ambiguous_order_status(status) and ambiguous_out is not None:
                        ambiguous_out.append(
                            {
                                "side": side_k,
                                "px": float(order.limit_px),
                                "sz": float(order.sz),
                                "reduce_only": bool(order.reduce_only),
                                "ts_ms": recv_ms,
                            }
                        )
            if audit_log_path is not None:
                is_dry = isinstance(adapter, DryRunAdapter) or (
                    isinstance(resp, dict) and resp.get("mode") == "dry_run"
                )
                audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "ts_ms": recv_ms,
                                "mode": "dry_run" if is_dry else "ws_modify",
                                "action": "ws_modify",
                                "coin": coin,
                                "prev_oid": prev_oid,
                                "oid": new_oid,
                                "status": status,
                                "order": order.to_dict(),
                            },
                            default=str,
                        )
                        + "\n"
                    )

    placed = 0
    if to_place:
        api_attempts += len(to_place)
        if hasattr(adapter, "place_bulk_alo_orders"):
            try:
                pl_resps = await asyncio.to_thread(adapter.place_bulk_alo_orders, [o for _, o in to_place])
                if not isinstance(pl_resps, list):
                    pl_resps = [{"status": "invalid_response", "response": "invalid_bulk_response"} for _ in to_place]
            except Exception as exc:
                pl_resps = [
                    {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                    for _ in to_place
                ]
        else:
            pl_resps = []
            for _, o in to_place:
                try:
                    pl_resps.append(await asyncio.to_thread(adapter.place_alo_order, o))
                except Exception as exc:
                    pl_resps.append(
                        {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                    )
        if len(pl_resps) < len(to_place):
            pl_resps = list(pl_resps) + [
                {"status": "unknown", "response": "missing_bulk_status"} for _ in range(len(to_place) - len(pl_resps))
            ]
        for (side_k, order), resp in zip(to_place, pl_resps, strict=False):
            oid, status = _extract_order_oid(resp)
            is_ambig = execute_live and oid is None and _is_ambiguous_order_status(status)
            if not _is_ambiguous_order_status(status) and not status.startswith("err"):
                placed += 1
            if oid is not None:
                all_mm_oids.add(oid)
            if status in {"resting", "simulated_alo"}:
                active_orders[side_k] = {
                    "oid": oid,
                    "px": order.limit_px,
                    "sz": order.sz,
                    "reduce_only": bool(order.reduce_only),
                }
            elif is_ambig and ambiguous_out is not None:
                ambiguous_out.append(
                    {
                        "side": side_k,
                        "px": float(order.limit_px),
                        "sz": float(order.sz),
                        "reduce_only": bool(order.reduce_only),
                        "ts_ms": recv_ms,
                    }
                )
            if audit_log_path is not None:
                is_dry = isinstance(adapter, DryRunAdapter) or (
                    isinstance(resp, dict) and resp.get("mode") == "dry_run"
                )
                audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "ts_ms": recv_ms,
                                "mode": "dry_run" if is_dry else "ws_bulk",
                                "action": "ws_bulk",
                                "coin": coin,
                                "oid": oid,
                                "status": status,
                                "order": order.to_dict(),
                            },
                            default=str,
                        )
                        + "\n"
                    )

    if attempts_out is not None:
        attempts_out.append(api_attempts)
    return placed, modified, cancelled, skipped


async def run_live_mm_ws_session(
    coin: str,
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 35.0,
    min_action_interval_ms: int = 400,
    flatten_on_exit: bool = False,
    enable_lead_lag: bool = True,
    enable_dead_man_switch: bool = True,
    dead_man_timeout_ms: int = 15_000,
    params: ASParams = ASParams(),
    ws_url: str = TESTNET_WS_URL,
    audit_log_path: Path | None = None,
    client: httpx.Client | None = None,
    ws_messages: list[dict[str, Any]] | None = None,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Sub-second WebSocket Avellaneda–Stoikov MM loop (``bbo + l2Book + trades + userFills + orderUpdates``).

    Includes Binance Futures Lead-Lag fair price + toxic-side pull, atomic ``bulk_orders`` /
    ``bulk_modify_orders_new``, native Hyperliquid ``scheduleCancel`` Dead Man's Switch, and
    guaranteed ``finally:`` cancel-all + optional ``flatten_on_exit``.
    """
    res = await run_multi_coin_mm_ws_session(
        [coin],
        adapter,
        account_address=account_address,
        execute_live=execute_live,
        duration_sec=duration_sec,
        min_action_interval_ms=min_action_interval_ms,
        flatten_on_exit=flatten_on_exit,
        enable_lead_lag=enable_lead_lag,
        enable_dead_man_switch=enable_dead_man_switch,
        dead_man_timeout_ms=dead_man_timeout_ms,
        params=params,
        ws_url=ws_url,
        audit_log_path=audit_log_path,
        client=client,
        ws_messages=ws_messages,
        tkan_forecasters={coin: tkan_forecaster} if tkan_forecaster is not None else None,
        alpha_decay_monitors={coin: alpha_decay_monitor} if alpha_decay_monitor is not None else None,
        tkan_engines={coin: tkan_engine} if tkan_engine is not None else None,
    )
    return res["summaries"][coin], res["fills_df"], res["quotes_df"]


async def run_multi_coin_mm_ws_session(
    coins: list[str],
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 35.0,
    min_action_interval_ms: int = 400,
    flatten_on_exit: bool = False,
    enable_lead_lag: bool = True,
    enable_dead_man_switch: bool = True,
    dead_man_timeout_ms: int = 15_000,
    params: ASParams = ASParams(),
    ws_url: str = TESTNET_WS_URL,
    audit_log_path: Path | None = None,
    client: httpx.Client | None = None,
    ws_messages: list[dict[str, Any]] | None = None,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    tkan_engines: dict[str, OnlineTKANEngine] | None = None,
) -> dict[str, Any]:
    """Multi-coin beta-neutral WebSocket Avellaneda–Stoikov MM session in one async event loop.

    Cross-hedges correlated inventory across ``coins`` via ``params.portfolio_beta_coupling``,
    streams concurrent Binance Futures ``bookTicker`` lead-lag fair prices, uses atomic
    ``bulk_orders`` / ``batchModify`` + ``scheduleCancel`` heartbeat, and cleanly cancels
    (and optionally flattens) every coin in ``finally:``.
    """
    coin_list = list(dict.fromkeys(c.strip() for c in coins if c.strip()))
    if not coin_list:
        raise ValueError("coins must be non-empty")

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    started_ms = int(time.time() * 1000)

    specs: dict[str, AssetSpec] = {}
    active_orders: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in coin_list}
    all_mm_oids: dict[str, set[int]] = {c: set() for c in coin_list}
    seen_fill_keys: set[tuple[Any, ...]] = set()
    ledgers: dict[str, _InventoryLedger] = {
        c: _InventoryLedger(maker_fee_bps=params.effective_maker_fee_bps()) for c in coin_list
    }
    eff_tkan_engines: dict[str, OnlineTKANEngine] = {}
    for c in coin_list:
        if tkan_engines and c in tkan_engines and tkan_engines[c] is not None:
            eff_tkan_engines[c] = tkan_engines[c]
        elif tkan_forecasters and c in tkan_forecasters and tkan_forecasters[c] is not None:
            mon = alpha_decay_monitors.get(c) if alpha_decay_monitors else None
            eff_tkan_engines[c] = OnlineTKANEngine(tkan_forecasters[c], mon)
    vol_ests: dict[str, EWMAVolatilityEstimator] = {
        c: EWMAVolatilityEstimator(
            horizon_sec=params.horizon_sec,
            half_life_sec=params.vol_half_life_sec,
            default_sigma_bps=params.default_sigma_bps,
        )
        for c in coin_list
    }
    lead_ests: dict[str, LeadLagEstimator] = {c: LeadLagEstimator() for c in coin_list}
    flow_ests: dict[str, OrderFlowToxicityEstimator] = {
        c: OrderFlowToxicityEstimator(window_sec=params.vpin_window_sec, min_volume_usd=params.vpin_min_volume_usd)
        for c in coin_list
    }
    latest_imb5: dict[str, float] = {c: 0.0 for c in coin_list}
    last_mids: dict[str, float] = {c: 0.0 for c in coin_list}
    last_action_mono: dict[str, float] = {c: 0.0 for c in coin_list}

    stats: dict[str, dict[str, Any]] = {
        c: {
            "ticks": 0,
            "bbo_ticks": 0,
            "placed": 0,
            "modified": 0,
            "cancelled": 0,
            "api_attempts": 0,
            "skipped": 0,
            "lead_pulls": 0,
            "urgent_cancels": 0,
            "vpin_widen_events": 0,
            "rate_limit_throttles": 0,
            "cleanup_cancelled": 0,
            "dms_left_armed": False,
            "flattened_exit_sz": 0.0,
            "half_spreads": [],
            "sigmas": [],
            "mids_series": [],
            "fills": [],
            "halt_events": [],
        }
        for c in coin_list
    }
    quote_rows: list[dict[str, Any]] = []
    dead_man_refreshes = 0
    dead_man_armed = False
    peak_port_net_pnl = 0.0
    lead_stop = asyncio.Event()
    lead_wakeup = asyncio.Event()
    lead_task: asyncio.Task[None] | None = None
    mempool_priority_ok = True
    ambiguous_by_coin: dict[str, list[dict[str, Any]]] = {c: [] for c in coin_list}
    unsynced_fill_oids: dict[int, int] = {}
    ws_fills_unsynced = False
    ws_live_init_ok = True

    try:
        meta = fetch_testnet_meta(http)
        for c in coin_list:
            if c not in meta:
                raise ValueError(f"coin {c!r} not listed on Hyperliquid Testnet")
            if meta[c].only_isolated:
                raise ValueError(f"refusing to market-make onlyIsolated asset {c!r} ({meta[c].margin_mode})")
            specs[c] = meta[c]

        # Best-effort live funding APR lookup for :59 -> :05 hourly settlement quote-skew overlay
        funding_apr_by_coin: dict[str, float] = {}
        try:
            mc_r = http.post(TESTNET_INFO_URL, json={"type": "metaAndAssetCtxs"})
            if mc_r.status_code == 200 and isinstance(mc_r.json(), list) and len(mc_r.json()) == 2:
                mc_meta, mc_ctxs = mc_r.json()
                for u, ctx in zip(mc_meta.get("universe") or [], mc_ctxs or [], strict=False):
                    u_name = str(u.get("name") or "")
                    if u_name in specs:
                        funding_apr_by_coin[u_name] = float(ctx.get("funding", 0.0) or 0.0) * 24.0 * 365.0 * 100.0
        except Exception:
            funding_apr_by_coin = {}

        if execute_live:
            if account_address:
                # HyperCore mempool cancel/ALO prioritization is ONLY active in Standard account mode;
                # Unified Account / Portfolio Margin disables mempool priority!
                try:
                    ua_r = http.post(TESTNET_INFO_URL, json={"type": "userAbstraction", "user": account_address})
                    if ua_r.status_code == 200 and isinstance(ua_r.json(), str):
                        ua_mode = str(ua_r.json())
                        if ua_mode in {"unifiedAccount", "portfolioMargin"}:
                            mempool_priority_ok = False
                            for c in coin_list:
                                stats[c]["halt_events"].append(f"mempool_priority_disabled:{ua_mode}")
                except Exception:
                    pass
            ch = fetch_clearinghouse_state_checked(http, account_address) if account_address else None
            if ch is None:
                ws_live_init_ok = False
                for c in coin_list:
                    stats[c]["halt_events"].append("init_clearinghouse_unavailable")
            else:
                pos_by_coin = {
                    str((e.get("position") or {}).get("coin")): float((e.get("position") or {}).get("szi", 0.0))
                    for e in (ch.get("assetPositions") or [])
                    if isinstance(e, dict)
                }
                for c in coin_list:
                    ledgers[c] = _InventoryLedger(
                        start_sz=pos_by_coin.get(c, 0.0),
                        maker_fee_bps=params.effective_maker_fee_bps(),
                    )
                    try:
                        await asyncio.to_thread(adapter.set_leverage, c, max(1, min(3, specs[c].max_leverage)), is_cross=True)
                    except Exception:
                        pass

        async def _refresh_dead_man(now_ms: int) -> None:
            nonlocal dead_man_refreshes, dead_man_armed
            if not (enable_dead_man_switch and hasattr(adapter, "schedule_cancel")):
                return
            try:
                resp = await asyncio.to_thread(adapter.schedule_cancel, now_ms + max(6_000, dead_man_timeout_ms))
                inner = resp.get("response") if isinstance(resp, dict) else None
                if (isinstance(resp, dict) and resp.get("status") == "ok") or (isinstance(inner, dict) and inner.get("status") == "ok"):
                    dead_man_refreshes += 1
                    dead_man_armed = True
            except Exception:
                return

        if ws_live_init_ok and enable_dead_man_switch:
            await _refresh_dead_man(int(time.time() * 1000))

        if ws_live_init_ok and enable_lead_lag and ws_messages is None:
            lead_task = asyncio.create_task(_binance_lead_reader(coin_list, lead_ests, lead_stop, lead_wakeup))

        init_mono = time.monotonic()
        last_valid_book_mono: dict[str, float] = {c: init_mono for c in coin_list}
        latest_books: dict[str, L2BookSnapshot] = {}

        def _ingest_live_fill(fl: dict[str, Any], *, default_ts_ms: int, check_session_window: bool = False) -> None:
            c_name = str(fl.get("coin") or "")
            if c_name not in all_mm_oids:
                return
            try:
                f_oid = int(fl.get("oid", -1))
            except (TypeError, ValueError):
                return
            f_time = int(fl.get("time", default_ts_ms) or default_ts_ms)
            if f_oid not in all_mm_oids[c_name]:
                return
            if check_session_window and f_time < started_ms - 5_000:
                return
            f_sz = abs(float(fl.get("sz", 0.0)))
            f_px = float(fl.get("px", 0.0))
            f_side = "buy" if str(fl.get("side")) == "B" else "sell"
            key = _fill_dedup_key(fl, c_name, f_oid, f_side, f_sz, f_time)
            if key in seen_fill_keys:
                return
            seen_fill_keys.add(key)
            unsynced_fill_oids.pop(f_oid, None)
            ledgers[c_name].on_fill(f_side, f_px, f_sz, fee_usd=float(fl.get("fee", 0.0)))
            stats[c_name]["fills"].append(
                {
                    "coin": c_name,
                    "ts_ms": f_time,
                    "oid": f_oid,
                    "side": f_side,
                    "px": f_px,
                    "sz": f_sz,
                    "notional_usd": f_px * f_sz,
                    "crossed": bool(fl.get("crossed", False)),
                }
            )

        async def _handle_message(msg: dict[str, Any], recv_ms: int, *, synthetic_wakeup: bool = False) -> bool:
            channel = msg.get("channel")
            data = msg.get("data")

            if channel == "cexLead" and isinstance(data, dict):
                c_name = str(data.get("coin", ""))
                if c_name in lead_ests:
                    lead_ests[c_name].update_cex(recv_ms, float(data.get("mid", 0.0)))
                return True

            if channel == "userFills" and isinstance(data, dict) and execute_live:
                nonlocal ws_fills_unsynced
                # Process both streaming and reconnect isSnapshot=True fills strictly filtered by all_mm_oids + seen_fill_keys.
                for fl in data.get("fills") or []:
                    if isinstance(fl, dict):
                        _ingest_live_fill(fl, default_ts_ms=recv_ms, check_session_window=False)
                if data.get("isSnapshot") is True:
                    snap_oids = {
                        int(fl["oid"])
                        for fl in (data.get("fills") or [])
                        if isinstance(fl, dict) and fl.get("oid") is not None
                    }
                    for k_oid in list(unsynced_fill_oids.keys()):
                        if k_oid in snap_oids or (recv_ms - unsynced_fill_oids[k_oid]) >= 15_000:
                            unsynced_fill_oids.pop(k_oid, None)
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                elif data.get("fills"):
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                return True

            if channel == "orderUpdates" and isinstance(data, list) and execute_live:
                for upd in data:
                    if not isinstance(upd, dict):
                        continue
                    status_str = str(upd.get("status") or "")
                    ord_obj = upd.get("order") or {}
                    c_name = str(ord_obj.get("coin") or "")
                    oid = ord_obj.get("oid")
                    if c_name in active_orders and oid is not None:
                        oid_int = int(oid)
                        for side_k in list(active_orders[c_name].keys()):
                            if active_orders[c_name][side_k].get("oid") == oid_int:
                                if status_str == "open":
                                    rem_sz = ord_obj.get("sz")
                                    if rem_sz is not None:
                                        rem_val = float(rem_sz)
                                        if rem_val > 0:
                                            active_orders[c_name][side_k]["sz"] = rem_val
                                        else:
                                            active_orders[c_name].pop(side_k, None)
                                            if not any(f.get("oid") == oid_int for f in stats[c_name]["fills"]):
                                                unsynced_fill_oids[oid_int] = recv_ms
                                                ws_fills_unsynced = True
                                else:
                                    active_orders[c_name].pop(side_k, None)
                                    # Hold new quotes until matching userFills updates inventory!
                                    if "fill" in status_str.lower() and not any(
                                        f.get("oid") == oid_int for f in stats[c_name]["fills"]
                                    ):
                                        unsynced_fill_oids[oid_int] = recv_ms
                                        ws_fills_unsynced = True
                return True

            if channel == "trades" and isinstance(data, list):
                for tr in data:
                    if not isinstance(tr, dict):
                        continue
                    c_name = str(tr.get("coin") or "")
                    if c_name not in active_orders:
                        continue
                    t_side = str(tr.get("side", ""))
                    t_px = float(tr.get("px", 0.0))
                    t_sz = abs(float(tr.get("sz", 0.0)))
                    if t_px > 0 and t_sz > 0 and c_name in flow_ests:
                        flow_ests[c_name].update(recv_ms, t_side, t_px * t_sz)
                    if not execute_live:
                        ao = active_orders[c_name]
                        if t_side == "A" and "buy" in ao and t_px <= ao["buy"]["px"]:
                            o = ao.pop("buy")
                            ledgers[c_name].on_fill("buy", o["px"], o["sz"])
                            stats[c_name]["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": "buy", "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                        elif t_side == "B" and "sell" in ao and t_px >= ao["sell"]["px"]:
                            o = ao.pop("sell")
                            ledgers[c_name].on_fill("sell", o["px"], o["sz"])
                            stats[c_name]["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": "sell", "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                return True

            if channel not in {"bbo", "l2Book"} or not isinstance(data, dict):
                return True
            c_name = str(data.get("coin") or "")
            if c_name not in specs:
                return True

            if channel == "bbo":
                book = parse_bbo_snapshot(c_name, data, prev_imbalance5=latest_imb5[c_name], now_ms=recv_ms)
                if book is None:
                    return True
                if not synthetic_wakeup:
                    stats[c_name]["bbo_ticks"] += 1
            else:
                book = parse_l2_snapshot(c_name, data, now_ms=recv_ms)
                if book is None:
                    return True
                latest_imb5[c_name] = book.imbalance5

            st = stats[c_name]
            if not synthetic_wakeup:
                last_valid_book_mono[c_name] = time.monotonic()
                latest_books[c_name] = book
                st["ticks"] += 1
                last_mids[c_name] = book.mid_px
                _append_monotonic_mid(st["mids_series"], book.observed_ms if execute_live else recv_ms, book.mid_px)

                # Dry-run touch fills
                if not execute_live:
                    ao = active_orders[c_name]
                    for side_k in list(ao.keys()):
                        o = ao[side_k]
                        if (side_k == "buy" and book.best_ask <= o["px"]) or (side_k == "sell" and book.best_bid >= o["px"]):
                            ledgers[c_name].on_fill(side_k, o["px"], o["sz"])
                            st["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": side_k, "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                            ao.pop(side_k, None)

            # Reconcile pending ambiguous submissions & unsynced WS fills BEFORE drawdown/markout/quoting
            ws_reconcile_halt: str | None = None
            if execute_live and (ambiguous_by_coin[c_name] or ws_fills_unsynced):
                if not account_address:
                    st["halt_events"].append("ambiguous_placement_halt")
                    return False
                oo_chk = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                uf_chk = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                if uf_chk is not None:
                    if oo_chk is not None:
                        for k_coin in coin_list:
                            if ambiguous_by_coin[k_coin]:
                                stats[k_coin]["placed"] += _reconcile_ambiguous_submissions(
                                    k_coin,
                                    ambiguous_by_coin[k_coin],
                                    oo=oo_chk,
                                    uf=uf_chk,
                                    active_orders=active_orders[k_coin],
                                    all_mm_oids=all_mm_oids[k_coin],
                                    started_ms=started_ms,
                                )
                    for fl in uf_chk:
                        _ingest_live_fill(fl, default_ts_ms=recv_ms, check_session_window=True)
                    stale_fill_cutoff = recv_ms - 5_000
                    for u_oid in [oid_k for oid_k, ts_v in unsynced_fill_oids.items() if ts_v <= stale_fill_cutoff]:
                        unsynced_fill_oids.pop(u_oid, None)
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                if ambiguous_by_coin[c_name]:
                    ws_reconcile_halt = "ambiguous_placement_unreconciled"
                elif ws_fills_unsynced:
                    ws_reconcile_halt = "user_fills_unavailable" if uf_chk is None else "unsynced_order_fill_pending"

            # Portfolio-level HWM drawdown circuit breaker (includes realized PnL even before all coins tick)
            nonlocal peak_port_net_pnl
            port_net_pnl = sum(ledgers[k].net_pnl_usd(last_mids[k]) for k in coin_list)
            peak_port_net_pnl = max(peak_port_net_pnl, port_net_pnl)
            if (peak_port_net_pnl - port_net_pnl) >= abs(params.max_session_drawdown_usd):
                st["halt_events"].append(f"portfolio_drawdown_stop:{port_net_pnl - peak_port_net_pnl:.2f}$")
                return False

            sigma_tau = vol_ests[c_name].update(book.observed_ms, book.mid_px)
            lead_imp = lead_ests[c_name].impulse_bps(recv_ms, book.mid_px) if enable_lead_lag else 0.0
            other_inv_usd = sum(ledgers[k].net_sz * last_mids[k] for k in coin_list if k != c_name and last_mids[k] > 0)

            adverse_halt: str | None = None
            tox_mult = 1.0
            mk5_live: float | None = None
            if len(st["fills"]) >= 3:
                mk5_live = _compute_vw_markout(st["fills"][-10:], st["mids_series"], 5_000)
                if mk5_live is not None:
                    if mk5_live <= params.adverse_markout_halt_bps:
                        adverse_halt = f"adverse_markout_halt:{mk5_live:.1f}bps"
                    elif mk5_live <= params.adverse_markout_widen_bps:
                        tox_mult = 1.5
            cur_vpin = flow_ests[c_name].vpin(recv_ms)
            cur_signed_vpin = flow_ests[c_name].signed_vpin(recv_ms)
            if cur_vpin >= params.vpin_widen_threshold:
                tox_mult = max(tox_mult, 1.35)
                st["vpin_widen_events"] += 1

            fund_ov_bps = compute_funding_settlement_overlay_bps(
                recv_ms,
                funding_apr_by_coin.get(c_name, 0.0),
                apr_threshold=params.funding_overlay_apr_threshold,
                skew_bps=params.funding_overlay_skew_bps,
            )
            tkan_tilt = 0.0
            tkan_decayed = False
            eng = eff_tkan_engines.get(c_name)
            if eng is not None:
                if not synthetic_wakeup:
                    tkan_tilt, d_snap = eng.on_tick(book, ts_ms=recv_ms, mid_px=book.mid_px)
                    tkan_decayed = d_snap.decayed
                else:
                    tkan_tilt = eng.last_tilt_bps
                    tkan_decayed = eng.last_decay_snapshot.decayed
            dec = compute_as_quotes(
                book,
                specs[c_name],
                inventory_sz=ledgers[c_name].net_sz,
                sigma_tau_bps=sigma_tau,
                params=params,
                toxicity_mult=tox_mult,
                lead_impulse_bps=lead_imp,
                portfolio_other_inv_usd=other_inv_usd,
                funding_overlay_bps=fund_ov_bps,
                funding_rate_1h_bps=funding_apr_by_coin.get(c_name, 0.0) * (100.0 / 8760.0),
                account_position_sz=ledgers[c_name].start_sz + ledgers[c_name].net_sz,
                signed_vpin=cur_signed_vpin,
                rolling_markout_5s_bps=mk5_live,
                tkan_tilt_bps=tkan_tilt,
                tkan_decayed=tkan_decayed,
            )
            if abs(lead_imp) >= params.lead_pull_bps and params.lead_pull_bps > 0:
                st["lead_pulls"] += 1

            now_mono = time.monotonic()
            # Address-wide adaptive API rate-limit governor (counts all L1 attempts + DMS across all coins)
            api_reqs_live = (
                sum(max(stats[k]["api_attempts"], stats[k]["placed"] + stats[k]["modified"] + stats[k]["cancelled"]) for k in coin_list)
                + dead_man_refreshes
            )
            tot_vol_live = sum(ledgers[k].volume_usd for k in coin_list)
            eff_interval_ms = compute_adaptive_action_interval_ms(
                min_action_interval_ms,
                api_reqs_live,
                tot_vol_live,
                free_buffer_reqs=params.api_budget_free_buffer_reqs,
                is_growth_mode=bool(getattr(specs[c_name], "growth_mode", False)),
            )
            elapsed_ms = (now_mono - last_action_mono[c_name]) * 1000.0
            # Bypass rate-limit when lead-lag demands an urgent adverse-side pull
            urgent_pull = abs(lead_imp) >= params.lead_pull_bps and params.lead_pull_bps > 0
            can_act = urgent_pull or elapsed_ms >= eff_interval_ms or (ws_messages is not None)
            if not can_act and eff_interval_ms > min_action_interval_ms and elapsed_ms >= min_action_interval_ms:
                st["rate_limit_throttles"] += 1

            eff_halt = ws_reconcile_halt or adverse_halt or dec.halt_reason
            if eff_halt:
                st["halt_events"].append(eff_halt)
                to_c = [{"coin": c_name, "oid": o["oid"]} for o in active_orders[c_name].values() if o.get("oid") is not None]
                if to_c and can_act:
                    st["api_attempts"] += len(to_c)
                    try:
                        c_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_c)
                    except Exception as exc:
                        c_resps = [{"status": "err", "response": str(exc)}]
                    if _cancel_response_ok(c_resps):
                        st["cancelled"] += len(to_c)
                        active_orders[c_name].clear()
                    elif _cancel_response_confirmed_gone(c_resps):
                        active_orders[c_name].clear()
                    last_action_mono[c_name] = now_mono
                elif not to_c:
                    active_orders[c_name].clear()
            elif can_act:
                st["half_spreads"].append(dec.half_spread_bps)
                st["sigmas"].append(dec.sigma_tau_bps)
                # HyperCore grants in-block cancel priority ahead of taker IOCs ONLY to explicit
                # cancel (not modify). Force explicit cancel on Binance lead-lag shocks or toxic flow.
                use_explicit_cancel = bool(urgent_pull or tox_mult > 1.0)
                prev_ambig_len = len(ambiguous_by_coin[c_name])
                att_box: list[int] = []
                pl, md, cn, sk = await _sync_coin_quotes_atomic(
                    c_name,
                    dec,
                    active_orders[c_name],
                    all_mm_oids[c_name],
                    adapter,
                    mid_px=book.mid_px,
                    params=params,
                    recv_ms=recv_ms,
                    audit_log_path=audit_log_path,
                    prefer_explicit_cancel=use_explicit_cancel,
                    execute_live=execute_live,
                    ambiguous_out=ambiguous_by_coin[c_name],
                    attempts_out=att_box,
                )
                for sub_new in ambiguous_by_coin[c_name][prev_ambig_len:]:
                    st["halt_events"].append(f"ambiguous_placement:{sub_new['side']}")
                st["placed"] += pl
                st["modified"] += md
                st["cancelled"] += cn
                st["api_attempts"] += att_box[0] if att_box else (pl + md + cn)
                if use_explicit_cancel and cn > 0:
                    st["urgent_cancels"] += cn
                st["skipped"] += sk
                if pl or md or cn:
                    last_action_mono[c_name] = time.monotonic()

            if not synthetic_wakeup:
                quote_rows.append(
                    {
                        "coin": c_name,
                        "ts_ms": recv_ms,
                        "mid_px": book.mid_px,
                        "fair_px": dec.fair_px,
                        "reservation_px": dec.reservation_px,
                        "sigma_tau_bps": dec.sigma_tau_bps,
                        "lead_impulse_bps": round(lead_imp, 2),
                        "q_norm": dec.q_norm,
                        "skew_bps": dec.skew_bps,
                        "half_spread_bps": dec.half_spread_bps,
                        "bid_px": dec.bid_px,
                        "ask_px": dec.ask_px,
                        "inventory_sz": ledgers[c_name].net_sz,
                        "net_pnl_usd": ledgers[c_name].net_pnl_usd(book.mid_px),
                    }
                )
            return True

        if not ws_live_init_ok:
            pass
        elif ws_messages is not None:
            for idx, msg in enumerate(ws_messages):
                keep = await _handle_message(msg, started_ms + idx * 500)
                if not keep:
                    break
        else:
            import websockets

            deadline = time.monotonic() + max(1.0, duration_sec)
            last_dms = time.monotonic()
            dms_refresh_sec = max(3.0, (dead_man_timeout_ms / 1000.0) * 0.4)
            reconnects = 0
            max_reconnects = 3
            stop_session = False

            while not stop_session and time.monotonic() < deadline:
                try:
                    async with websockets.connect(
                        ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024
                    ) as ws:
                        subs: list[dict[str, Any]] = []
                        for c in coin_list:
                            subs.extend(
                                [{"type": "bbo", "coin": c}, {"type": "l2Book", "coin": c}, {"type": "trades", "coin": c}]
                            )
                        if execute_live and account_address:
                            subs.append({"type": "userFills", "user": account_address})
                            subs.append({"type": "orderUpdates", "user": account_address})
                        for sub in subs:
                            await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))

                        last_ping = time.monotonic()
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                stop_session = True
                                break
                            now_mono = time.monotonic()
                            if now_mono - last_ping >= 25.0:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping = now_mono
                            active_dms_coins = [c for c in coin_list if active_orders[c]] or coin_list
                            books_fresh_for_dms = all(
                                (now_mono - last_valid_book_mono[c]) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
                                for c in active_dms_coins
                            )
                            if (
                                enable_dead_man_switch
                                and (now_mono - last_dms) >= dms_refresh_sec
                                and books_fresh_for_dms
                            ):
                                # Extend the DMS only while every active coin has fresh valid two-sided books.
                                await _refresh_dead_man(int(time.time() * 1000))
                                last_dms = now_mono
                            recv_task = asyncio.create_task(ws.recv())
                            wake_task = asyncio.create_task(lead_wakeup.wait())
                            done_tasks, pending_tasks = await asyncio.wait(
                                {recv_task, wake_task},
                                timeout=min(1.5, remaining),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for pt_task in pending_tasks:
                                pt_task.cancel()
                                try:
                                    await pt_task
                                except (asyncio.CancelledError, Exception):
                                    pass
                            if not done_tasks:
                                continue
                            if wake_task in done_tasks and recv_task not in done_tasks:
                                lead_wakeup.clear()
                                wake_ms = int(time.time() * 1000)
                                wake_mono = time.monotonic()
                                for c_wake, bk_prev in list(latest_books.items()):
                                    if (
                                        active_orders.get(c_wake)
                                        and (wake_mono - last_valid_book_mono[c_wake]) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
                                    ):
                                        re_msg = {
                                            "channel": "bbo",
                                            "data": {
                                                "coin": c_wake,
                                                "time": bk_prev.observed_ms,
                                                "bbo": [
                                                    {"px": str(bk_prev.best_bid), "sz": str(bk_prev.bid_sz1)},
                                                    {"px": str(bk_prev.best_ask), "sz": str(bk_prev.ask_sz1)},
                                                ],
                                            },
                                        }
                                        keep_w = await _handle_message(re_msg, wake_ms, synthetic_wakeup=True)
                                        if not keep_w:
                                            stop_session = True
                                            break
                                continue
                            lead_wakeup.clear()
                            raw = recv_task.result()
                            recv_ms = int(time.time() * 1000)
                            try:
                                msg = json.loads(raw)
                            except ValueError:
                                continue
                            if isinstance(msg, dict):
                                keep = await _handle_message(msg, recv_ms)
                                if not keep:
                                    stop_session = True
                                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    reconnects += 1
                    for c in coin_list:
                        stats[c]["halt_events"].append(f"ws_reconnect:{reconnects}:{type(exc).__name__}")
                    if reconnects > max_reconnects or time.monotonic() >= deadline:
                        break
                    if execute_live and account_address:
                        oo_rc = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                        uf_rc = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                        if uf_rc is None and any(all_mm_oids.values()):
                            ws_fills_unsynced = True
                        elif uf_rc is not None:
                            now_rc_ms = int(time.time() * 1000)
                            if oo_rc is not None:
                                for cn in coin_list:
                                    if ambiguous_by_coin[cn]:
                                        stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                                            cn,
                                            ambiguous_by_coin[cn],
                                            oo=oo_rc,
                                            uf=uf_rc,
                                            active_orders=active_orders[cn],
                                            all_mm_oids=all_mm_oids[cn],
                                            started_ms=started_ms,
                                        )
                            for fl in uf_rc:
                                _ingest_live_fill(fl, default_ts_ms=now_rc_ms, check_session_window=True)
                            ws_fills_unsynced = False
                            if oo_rc is not None:
                                live_by_coin: dict[str, set[int]] = {c: set() for c in coin_list}
                                for o in oo_rc:
                                    if isinstance(o, dict) and o.get("oid") is not None:
                                        cn = str(o.get("coin") or "")
                                        if cn in live_by_coin:
                                            live_by_coin[cn].add(int(o["oid"]))
                                for cn in coin_list:
                                    for sk in list(active_orders[cn].keys()):
                                        oid_v = active_orders[cn][sk].get("oid")
                                        if oid_v is not None and int(oid_v) not in live_by_coin[cn]:
                                            active_orders[cn].pop(sk, None)
                    backoff_s = min(0.5 * reconnects, max(0.0, deadline - time.monotonic()))
                    if backoff_s > 0:
                        await asyncio.sleep(backoff_s)

            # Final REST fill reconciliation for any fill arriving right at socket close
            if execute_live and account_address and (any(all_mm_oids.values()) or any(ambiguous_by_coin.values())):
                uf_fin = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                oo_fin = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                if uf_fin is None:
                    ws_fills_unsynced = True
                else:
                    now_fin_ms = int(time.time() * 1000)
                    if oo_fin is not None:
                        for cn in coin_list:
                            if ambiguous_by_coin[cn]:
                                stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                                    cn,
                                    ambiguous_by_coin[cn],
                                    oo=oo_fin,
                                    uf=uf_fin,
                                    active_orders=active_orders[cn],
                                    all_mm_oids=all_mm_oids[cn],
                                    started_ms=started_ms,
                                )
                    for fl in uf_fin:
                        _ingest_live_fill(fl, default_ts_ms=now_fin_ms, check_session_window=True)
                    ws_fills_unsynced = False
    finally:
        lead_stop.set()
        if lead_task is not None:
            lead_task.cancel()
            try:
                await lead_task
            except (asyncio.CancelledError, Exception):
                pass

        # 1. Cancel all resting MM orders across all coins atomically
        cancel_all: list[dict[str, Any]] = []
        cancel_counts_by_coin: dict[str, int] = {c: 0 for c in coin_list}
        if execute_live and account_address:
            oo_final = fetch_open_orders_checked(http, account_address)
            if oo_final is not None:
                for c_name in coin_list:
                    _adopt_matching_open_orders_for_cleanup(
                        c_name, ambiguous_by_coin[c_name], oo_final, all_mm_oids[c_name]
                    )
                for o in oo_final:
                    c_name = str(o.get("coin") or "")
                    if c_name in all_mm_oids and o.get("oid") is not None and int(o["oid"]) in all_mm_oids[c_name]:
                        cancel_all.append({"coin": c_name, "oid": int(o["oid"])})
                        cancel_counts_by_coin[c_name] += 1
            else:
                for c_name in coin_list:
                    for o in active_orders[c_name].values():
                        if o.get("oid") is not None:
                            cancel_all.append({"coin": c_name, "oid": int(o["oid"])})
                            cancel_counts_by_coin[c_name] += 1
        else:
            for c_name in coin_list:
                for o in active_orders[c_name].values():
                    cancel_all.append({"coin": c_name, "oid": o.get("oid")})
                    cancel_counts_by_coin[c_name] += 1
        if cancel_all:
            try:
                c_resps_all = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_all)
                if (not execute_live) or _cancel_response_ok(c_resps_all):
                    for c_name, c_cnt in cancel_counts_by_coin.items():
                        stats[c_name]["cleanup_cancelled"] += c_cnt
            except Exception:
                pass

        # 1b. Verify nothing of ours is still resting before the exchange-side Dead Man's Switch is
        # disarmed; if a cancel failed (timeout / 429) or verification is impossible, keep the DMS
        # armed so Hyperliquid cancels the leftovers at its trigger time instead of never.
        mm_orders_cleared = True
        if execute_live and account_address:
            mm_orders_cleared = False
            for _attempt in range(2):
                oo_check = fetch_open_orders_checked(http, account_address)
                if oo_check is None:
                    break
                for c_name in coin_list:
                    _adopt_matching_open_orders_for_cleanup(
                        c_name, ambiguous_by_coin[c_name], oo_check, all_mm_oids[c_name]
                    )
                leftovers = [
                    {"coin": str(o.get("coin") or ""), "oid": int(o["oid"])}
                    for o in oo_check
                    if isinstance(o, dict)
                    and o.get("oid") is not None
                    and str(o.get("coin") or "") in all_mm_oids
                    and int(o["oid"]) in all_mm_oids[str(o.get("coin") or "")]
                ]
                if not leftovers:
                    mm_orders_cleared = True
                    break
                try:
                    await asyncio.to_thread(adapter.cancel_all_open_orders, leftovers)
                except Exception:
                    pass

        # 1c. Final post-cancel REST fill reconciliation BEFORE flatten_on_exit computes unwind_sz
        if execute_live and account_address and (any(all_mm_oids.values()) or any(ambiguous_by_coin.values())):
            uf_post_cancel = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
            oo_post_cancel = (
                await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                if any(ambiguous_by_coin.values())
                else []
            )
            if uf_post_cancel is None or oo_post_cancel is None:
                ws_fills_unsynced = True
            else:
                now_post_ms = int(time.time() * 1000)
                for cn in coin_list:
                    if ambiguous_by_coin[cn]:
                        stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                            cn,
                            ambiguous_by_coin[cn],
                            oo=oo_post_cancel,
                            uf=uf_post_cancel,
                            active_orders=active_orders[cn],
                            all_mm_oids=all_mm_oids[cn],
                            started_ms=started_ms,
                        )
                for fl in uf_post_cancel:
                    _ingest_live_fill(fl, default_ts_ms=now_post_ms, check_session_window=True)
                ws_fills_unsynced = False

        # 2. Optional flatten-on-exit per coin (only when initial position & fills are verified)
        if flatten_on_exit and ws_live_init_ok and not ws_fills_unsynced:
            for c_name in coin_list:
                sp = specs.get(c_name)
                mid = last_mids.get(c_name, 0.0)
                net = ledgers[c_name].net_sz
                if sp is None or mid <= 0 or abs(net) <= 1e-12:
                    continue
                unwind_sz = round_hl_size(abs(net), sp.sz_decimals)
                unwind_side = "sell" if net > 0 else "buy"
                # Returning the session delta to zero may *increase* the shared account
                # position (other engines' inventory); reduceOnly would then be rejected.
                acct_pos = ledgers[c_name].start_sz + net
                flat_reduce_only = reduce_only_is_valid(unwind_side, unwind_sz, acct_pos)
                closes_full_acct = flat_reduce_only and abs(unwind_sz - abs(acct_pos)) <= max(
                    1e-9, 0.5 * (10.0 ** -sp.sz_decimals)
                )
                min_flat_usd = 0.50 if closes_full_acct else 10.5
                if unwind_sz > 0 and unwind_sz * mid >= min_flat_usd:
                    raw_px = mid * (0.9975 if unwind_side == "sell" else 1.0025)
                    limit_px = round_hl_price(raw_px, sp.sz_decimals, side=unwind_side)
                    flat_ord = PlannedOrder(
                        coin=c_name,
                        side=unwind_side,
                        limit_px=limit_px,
                        sz=unwind_sz,
                        notional_usd=round(unwind_sz * mid, 2),
                        tif="Ioc",
                        reduce_only=flat_reduce_only,
                    )
                    try:
                        flat_resp = await asyncio.to_thread(adapter.place_ioc_order, flat_ord)
                        flat_oid = _extract_order_oid(flat_resp)[0]
                        if flat_oid is not None:
                            all_mm_oids[c_name].add(flat_oid)
                        filled_sz, filled_px = _extract_ioc_fill(
                            flat_resp, fallback_sz=unwind_sz, fallback_px=mid, execute_live=execute_live
                        )
                        if filled_sz > 0:
                            stats[c_name]["flattened_exit_sz"] = filled_sz
                            ledgers[c_name].on_fill(
                                unwind_side, filled_px, filled_sz, fee_usd=filled_sz * filled_px * 4.5e-4
                            )
                            stats[c_name]["fills"].append(
                                {
                                    "coin": c_name,
                                    "ts_ms": int(time.time() * 1000),
                                    "oid": flat_oid,
                                    "side": unwind_side,
                                    "px": filled_px,
                                    "sz": filled_sz,
                                    "notional_usd": filled_sz * filled_px,
                                    "crossed": True,
                                }
                            )
                        if audit_log_path is not None:
                            # Log the exit IOC so attribution can tell MM flatten fills from foreign ones,
                            # while tagging dry-run simulates as mode="dry_run" so OIDs stay out of live sets.
                            is_dry_flat = (
                                (not execute_live)
                                or isinstance(adapter, DryRunAdapter)
                                or (isinstance(flat_resp, dict) and flat_resp.get("mode") == "dry_run")
                            )
                            audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                            with audit_log_path.open("a", encoding="utf-8") as fh:
                                fh.write(
                                    json.dumps(
                                        {
                                            "ts_ms": int(time.time() * 1000),
                                            "mode": "dry_run" if is_dry_flat else "ws_flatten_ioc",
                                            "action": "ws_flatten_ioc",
                                            "coin": c_name,
                                            "oid": _extract_order_oid(flat_resp)[0],
                                            "status": "flatten",
                                            "filled_sz": filled_sz,
                                            "order": flat_ord.to_dict(),
                                        },
                                        default=str,
                                    )
                                    + "\n"
                                )
                    except Exception:
                        pass

        # 3. Disarm Dead Man's Switch so it never consumes a daily trigger on clean shutdown —
        # only once every MM order is confirmed gone (see 1b).
        if dead_man_armed and not mm_orders_cleared:
            for c_name in coin_list:
                stats[c_name]["dms_left_armed"] = True
        if dead_man_armed and mm_orders_cleared and hasattr(adapter, "schedule_cancel"):
            try:
                await asyncio.to_thread(adapter.schedule_cancel, None)
            except Exception:
                pass

        if owns_client:
            http.close()

    ended_ms = int(time.time() * 1000)
    summaries: dict[str, MMSessionSummary] = {}
    all_fills: list[dict[str, Any]] = []
    for c_name in coin_list:
        st = stats[c_name]
        lg = ledgers[c_name]
        sp = specs[c_name]
        mid = last_mids[c_name]
        c_fills = st["fills"]
        all_fills.extend(c_fills)
        maker_vol = sum(f["notional_usd"] for f in c_fills if not f.get("crossed", False))
        tot_vol = sum(f["notional_usd"] for f in c_fills)
        api_reqs = max(st["api_attempts"], st["placed"] + st["modified"] + st["cancelled"]) + st["cleanup_cancelled"] + dead_man_refreshes
        summaries[c_name] = MMSessionSummary(
            mode="testnet_ws_live_mm" if execute_live else "testnet_ws_dry_run_mm",
            coin=c_name,
            started_ms=started_ms,
            ended_ms=ended_ms,
            ticks_observed=st["ticks"],
            quotes_placed=st["placed"],
            quotes_cancelled=st["cancelled"],
            requotes_skipped_deadband=st["skipped"],
            fills_count=len(c_fills),
            buy_fills=lg.buy_fills,
            sell_fills=lg.sell_fills,
            volume_usd=round(lg.volume_usd, 2),
            maker_share_pct=round(maker_vol / tot_vol * 100.0, 1) if tot_vol > 0 else (100.0 if not c_fills else 0.0),
            start_inventory_sz=round(lg.start_sz, sp.sz_decimals),
            end_inventory_sz=round(lg.net_sz, sp.sz_decimals),
            max_abs_inventory_usd=round(lg.max_abs_inv_usd, 2),
            avg_half_spread_bps=round(float(np.mean(st["half_spreads"])), 2) if st["half_spreads"] else 0.0,
            avg_sigma_tau_bps=round(float(np.mean(st["sigmas"])), 2) if st["sigmas"] else 0.0,
            realized_spread_pnl_usd=round(lg.realized_pnl_usd, 4),
            inventory_mtm_pnl_usd=round(lg.unrealized_pnl_usd(mid), 4),
            fees_usd=round(-lg.fees_usd, 4),
            net_pnl_usd=round(lg.net_pnl_usd(mid), 4),
            vw_markout_5s_bps=_compute_vw_markout(c_fills, st["mids_series"], 5_000),
            vw_markout_30s_bps=_compute_vw_markout(c_fills, st["mids_series"], 30_000),
            halt_events=st["halt_events"][:20],
            final_cleanup_cancelled=st["cleanup_cancelled"],
            flattened_exit_sz=st["flattened_exit_sz"],
            bbo_ticks_observed=st["bbo_ticks"],
            quotes_modified=st["modified"],
            lead_pulls=st["lead_pulls"],
            dead_man_refreshes=dead_man_refreshes,
            dms_left_armed=bool(st["dms_left_armed"]),
            urgent_cancels=st["urgent_cancels"],
            api_requests_per_usd_vol=round(api_reqs / max(lg.volume_usd, 1.0), 3),
            vpin_widen_events=st["vpin_widen_events"],
            rate_limit_throttles=st["rate_limit_throttles"],
            mempool_priority_eligible=mempool_priority_ok,
        )

    return {
        "coins": coin_list,
        "summaries": summaries,
        "fills_df": pd.DataFrame(all_fills),
        "quotes_df": pd.DataFrame(quote_rows),
        "dead_man_refreshes": dead_man_refreshes,
    }


def benchmark_tick_to_quote_latency(iterations: int = 5_000) -> dict[str, float]:
    """Measure pure hot-path ``parse_bbo -> EWMA -> LeadLag -> compute_as_quotes`` latency (microseconds)."""
    spec = AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    params = ASParams()
    vol = EWMAVolatilityEstimator()
    lead = LeadLagEstimator()
    latencies_ns: list[int] = []
    t0 = 1_700_000_000_000
    for i in range(max(100, iterations)):
        ts = t0 + i * 200
        bid = 2500.0 + (i % 5) * 0.1
        payload = {"coin": "ETH", "time": ts, "bbo": [{"px": str(bid), "sz": "10.0"}, {"px": str(bid + 0.2), "sz": "9.5"}]}
        lead.update_cex(ts, bid + 0.15)
        start = time.perf_counter_ns()
        bk = parse_bbo_snapshot("ETH", payload, prev_imbalance5=0.1, now_ms=ts)
        assert bk is not None
        sig = vol.update(bk.observed_ms, bk.mid_px)
        imp = lead.impulse_bps(ts, bk.mid_px)
        _ = compute_as_quotes(bk, spec, inventory_sz=0.01, sigma_tau_bps=sig, params=params, lead_impulse_bps=imp)
        latencies_ns.append(time.perf_counter_ns() - start)
    arr_us = np.array(latencies_ns, dtype=np.float64) / 1_000.0
    tot_sec = float(np.sum(latencies_ns)) / 1e9
    return {
        "iterations": float(len(latencies_ns)),
        "p50_us": round(float(np.percentile(arr_us, 50)), 2),
        "p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "mean_us": round(float(np.mean(arr_us)), 2),
        "throughput_ticks_per_sec": round(len(latencies_ns) / max(tot_sec, 1e-9), 0),
    }


def benchmark_tkan_tick_to_quote_latency(iterations: int = 5_000) -> dict[str, float]:
    """Measure combined hot-path ``OnlineTKANEngine.on_tick -> compute_as_quotes`` latency (microseconds)."""
    rng = np.random.default_rng(7)
    n_fit = 250
    df_fit = pd.DataFrame(
        {
            "imbalance1": rng.uniform(-1.0, 1.0, size=n_fit),
            "imbalance5": rng.uniform(-1.0, 1.0, size=n_fit),
            "micro_disp_bps": rng.normal(0.0, 1.5, size=n_fit),
            "spread_bps": rng.uniform(2.0, 10.0, size=n_fit),
        }
    )
    y_fit = 3.0 * df_fit["imbalance1"].to_numpy() + 1.5 * np.tanh(df_fit["imbalance5"].to_numpy())
    fc = TemporalKANSplineForecaster(n_knots=7, lags=(0, 1, 4))
    X_fit, names = fc.build_lagged_matrix(df_fit)
    fc.fit(X_fit, y_fit, feature_names=names)

    eng = OnlineTKANEngine(fc)
    spec = AssetSpec("PENDLE", sz_decimals=0, max_leverage=10, growth_mode=False)
    params = ASParams()
    t0 = 1_700_000_000_000
    warm_bk = L2BookSnapshot("PENDLE", t0, 5.0, 5.005, 100.0, 95.0, 0.1, 5.0025, 5.0024, 9.995)
    for i in range(60):
        eng.on_tick(warm_bk, ts_ms=t0 + i * 200, mid_px=5.0025)

    latencies_ns: list[int] = []
    for i in range(max(100, iterations)):
        ts = t0 + (60 + i) * 200
        mid = 5.0025 + (i % 5) * 0.0005
        bk = L2BookSnapshot("PENDLE", ts, mid - 0.0025, mid + 0.0025, 100.0, 95.0, 0.1, mid, mid - 0.0001, 9.995)
        start = time.perf_counter_ns()
        tilt, d_snap = eng.on_tick(bk, ts_ms=ts, mid_px=mid)
        _ = compute_as_quotes(
            bk,
            spec,
            inventory_sz=0.0,
            sigma_tau_bps=8.0,
            params=params,
            tkan_tilt_bps=tilt,
            tkan_decayed=d_snap.decayed,
        )
        latencies_ns.append(time.perf_counter_ns() - start)
    arr_us = np.array(latencies_ns, dtype=np.float64) / 1_000.0
    tot_sec = float(np.sum(latencies_ns)) / 1e9
    return {
        "iterations": float(len(latencies_ns)),
        "p50_us": round(float(np.percentile(arr_us, 50)), 2),
        "p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "mean_us": round(float(np.mean(arr_us)), 2),
        "throughput_ticks_per_sec": round(len(latencies_ns) / max(tot_sec, 1e-9), 0),
    }


# --------------------------------------------------------------------------- Passive Execution Layer (Carry & Stat-Arb)


@dataclass(frozen=True, slots=True)
class PassiveLegExecutionQuote:
    """Single-leg Post-Only Maker (``ALO``) quote produced by the A-S + T-KAN passive execution layer."""

    coin: str
    side: str  # "buy" or "sell"
    limit_px: float
    sz: float
    notional_usd: float
    tif: str
    reduce_only: bool
    mid_px: float
    fair_px: float
    reservation_px: float
    best_bid: float
    best_ask: float
    half_spread_bps: float
    tkan_tilt_bps: float
    maker_fee_bps: float
    fill_prob_est: float
    expected_spread_capture_bps: float
    expected_edge_bps: float
    expected_net_edge_bps: float
    effective_cost_bps: float
    post_only_safe: bool
    used_fallback: bool
    used_l2_fallback: bool
    fallback_reason: str | None = None
    halt_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_passive_sz_decimals(mid_px: float) -> int:
    if mid_px >= 10_000.0:
        return 5
    if mid_px >= 500.0:
        return 4
    if mid_px >= 20.0:
        return 2
    if mid_px >= 1.0:
        return 1
    return 0


def _is_valid_l2_snapshot(s: L2BookSnapshot) -> bool:
    return (
        math.isfinite(s.best_bid)
        and math.isfinite(s.best_ask)
        and math.isfinite(s.mid_px)
        and math.isfinite(s.microprice)
        and math.isfinite(s.bid_sz1)
        and math.isfinite(s.ask_sz1)
        and math.isfinite(s.imbalance5)
        and math.isfinite(s.book_spread_bps)
        and s.best_bid > 0.0
        and s.best_ask >= s.best_bid
        and s.mid_px > 0.0
        and s.microprice > 0.0
        and s.bid_sz1 >= 0.0
        and s.ask_sz1 >= 0.0
        and s.book_spread_bps >= 0.0
    )


def _parse_book_num(val: object) -> tuple[bool, float | None]:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False, None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False, None
    return True, x


def _safe_pos_finite_float(val: object) -> float | None:
    ok, x = _parse_book_num(val)
    if not ok or x is None or not math.isfinite(x) or x <= 0.0:
        return None
    return x


def compute_passive_execution_quote(
    coin: str,
    side: str,
    *,
    book: L2BookSnapshot | None = None,
    l2_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | L2BookSnapshot | None = None,
    best_bid: float | None = None,
    best_ask: float | None = None,
    mid_px: float | None = None,
    reference_px: float | None = None,
    spec: AssetSpec | None = None,
    sz_decimals: int | None = None,
    notional_usd: float = 0.0,
    sz: float | None = None,
    inventory_sz: float = 0.0,
    inventory_usd: float = 0.0,
    max_inventory_usd: float = 10_000.0,
    sigma_tau_bps: float = 10.0,
    urgency: float = 0.5,
    horizon_sec: float = 30.0,
    arrival_a_per_sec: float = 0.25,
    kappa_per_bp: float | None = None,
    tkan_tilt_bps: float = 0.0,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_feature_row: np.ndarray | list[float] | tuple[float, ...] | None = None,
    growth_mode: bool | None = None,
    maker_fee_bps: float | None = None,
    reduce_only: bool = False,
    params: ASParams | None = None,
    now_ms: int | None = None,
) -> PassiveLegExecutionQuote:
    """Compute a single-leg Post-Only Maker (``ALO``) execution quote via A-S + T-KAN.

    Accepts any of three market-data inputs:
    1. ``book`` (``L2BookSnapshot``) or ``l2_book`` (``(bids_desc, asks_asc)`` or ``L2BookSnapshot``),
    2. ``best_bid`` & ``best_ask`` BBO tuple,
    3. ``mid_px`` / ``reference_px`` fallback (sets ``used_fallback=True``).
    """
    s_norm = str(side or "").strip().lower()
    if s_norm in {"buy", "long", "b"}:
        norm_side = "buy"
    elif s_norm in {"sell", "short", "s"}:
        norm_side = "sell"
    else:
        raise ValueError(f"Unsupported side {side!r}; expected 'buy'/'long' or 'sell'/'short'")

    notional_val = float(notional_usd)
    if not math.isfinite(notional_val):
        raise ValueError(f"notional_usd must be finite, got {notional_usd!r}")
    sz_val: float | None = None
    if sz is not None:
        sz_val = float(sz)
        if not math.isfinite(sz_val):
            raise ValueError(f"sz must be finite, got {sz!r}")
    if maker_fee_bps is not None and not math.isfinite(float(maker_fee_bps)):
        raise ValueError(f"maker_fee_bps must be finite, got {maker_fee_bps!r}")
    sigma_val = float(sigma_tau_bps)
    if not math.isfinite(sigma_val):
        raise ValueError(f"sigma_tau_bps must be finite, got {sigma_tau_bps!r}")
    horizon_val = float(horizon_sec)
    if not math.isfinite(horizon_val):
        raise ValueError(f"horizon_sec must be finite, got {horizon_sec!r}")
    arrival_val = float(arrival_a_per_sec)
    if not math.isfinite(arrival_val):
        raise ValueError(f"arrival_a_per_sec must be finite, got {arrival_a_per_sec!r}")
    inv_sz_val = float(inventory_sz)
    if not math.isfinite(inv_sz_val):
        raise ValueError(f"inventory_sz must be finite, got {inventory_sz!r}")
    inv_usd_val = float(inventory_usd)
    if not math.isfinite(inv_usd_val):
        raise ValueError(f"inventory_usd must be finite, got {inventory_usd!r}")
    max_inv_val = float(max_inventory_usd)
    if not math.isfinite(max_inv_val):
        raise ValueError(f"max_inventory_usd must be finite, got {max_inventory_usd!r}")
    urgency_val = float(urgency)
    if not math.isfinite(urgency_val):
        raise ValueError(f"urgency must be finite, got {urgency!r}")

    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    used_fallback = False
    fallback_reason: str | None = None
    snap: L2BookSnapshot | None = None
    crossed_bbo: tuple[float, float, float] | None = None
    invalid_book: tuple[float | None, float | None] | None = None

    if isinstance(book, L2BookSnapshot):
        if not _is_valid_l2_snapshot(book):
            raise ValueError(f"Invalid L2BookSnapshot for {coin!r}")
        snap = book
    elif isinstance(l2_book, L2BookSnapshot):
        if not _is_valid_l2_snapshot(l2_book):
            raise ValueError(f"Invalid L2BookSnapshot for {coin!r}")
        snap = l2_book
    elif l2_book is not None:
        if not isinstance(l2_book, (tuple, list)) or len(l2_book) != 2:
            invalid_book = (None, None)
        else:
            raw_b_side, raw_a_side = l2_book[0], l2_book[1]
            if (raw_b_side is not None and not isinstance(raw_b_side, (list, tuple))) or (
                raw_a_side is not None and not isinstance(raw_a_side, (list, tuple))
            ):
                invalid_book = (None, None)
            else:
                raw_bids = raw_b_side or []
                raw_asks = raw_a_side or []
                has_raw_l2 = bool(raw_bids) or bool(raw_asks)
                bids_lv: list[tuple[float, float]] = []
                raw_bb: float | None = None
                tob_bid_invalid = False
                for idx, lvl in enumerate(raw_bids[:5]):
                    if not isinstance(lvl, (tuple, list)) or len(lvl) != 2:
                        tob_bid_invalid = True
                        break
                    ok_p, p_f = _parse_book_num(lvl[0])
                    ok_q, q_f = _parse_book_num(lvl[1])
                    if not ok_p or not ok_q or p_f is None or q_f is None:
                        tob_bid_invalid = True
                        break
                    if idx == 0:
                        raw_bb = p_f
                        if not math.isfinite(p_f) or p_f <= 0.0:
                            tob_bid_invalid = True
                    if math.isfinite(p_f) and p_f > 0.0:
                        bids_lv.append((p_f, q_f if (math.isfinite(q_f) and q_f > 0.0) else 0.0))
                asks_lv: list[tuple[float, float]] = []
                raw_ba: float | None = None
                tob_ask_invalid = False
                for idx, lvl in enumerate(raw_asks[:5]):
                    if not isinstance(lvl, (tuple, list)) or len(lvl) != 2:
                        tob_ask_invalid = True
                        break
                    ok_p, p_f = _parse_book_num(lvl[0])
                    ok_q, q_f = _parse_book_num(lvl[1])
                    if not ok_p or not ok_q or p_f is None or q_f is None:
                        tob_ask_invalid = True
                        break
                    if idx == 0:
                        raw_ba = p_f
                        if not math.isfinite(p_f) or p_f <= 0.0:
                            tob_ask_invalid = True
                    if math.isfinite(p_f) and p_f > 0.0:
                        asks_lv.append((p_f, q_f if (math.isfinite(q_f) and q_f > 0.0) else 0.0))
                if bids_lv and asks_lv and not tob_bid_invalid and not tob_ask_invalid:
                    bb = bids_lv[0][0]
                    ba = asks_lv[0][0]
                    m_px = 0.5 * bb + 0.5 * ba
                    if math.isfinite(bb) and math.isfinite(ba) and math.isfinite(m_px) and bb > 0.0 and ba > 0.0 and bb > ba and m_px > 0.0:
                        crossed_bbo = (bb, ba, m_px)
                    elif math.isfinite(bb) and math.isfinite(ba) and math.isfinite(m_px) and bb > 0.0 and ba >= bb and m_px > 0.0:
                        b_sz1, a_sz1 = bids_lv[0][1], asks_lv[0][1]
                        tot1 = b_sz1 + a_sz1
                        micro = (bb * a_sz1 + ba * b_sz1) / tot1 if (tot1 > 0.0 and math.isfinite(tot1)) else m_px
                        if not math.isfinite(micro) or micro <= 0.0:
                            micro = m_px
                        b_usd5 = sum(p * q for p, q in bids_lv)
                        a_usd5 = sum(p * q for p, q in asks_lv)
                        tot5 = b_usd5 + a_usd5
                        imb5 = (b_usd5 - a_usd5) / tot5 if (tot5 > 0.0 and math.isfinite(tot5)) else 0.0
                        if not math.isfinite(imb5):
                            imb5 = 0.0
                        spread_bps = (ba - bb) / m_px * 1e4
                        if math.isfinite(spread_bps) and spread_bps >= 0.0:
                            snap = L2BookSnapshot(
                                coin=coin,
                                observed_ms=ts_ms,
                                best_bid=bb,
                                best_ask=ba,
                                bid_sz1=b_sz1,
                                ask_sz1=a_sz1,
                                imbalance5=imb5,
                                mid_px=m_px,
                                microprice=micro,
                                book_spread_bps=spread_bps,
                            )
                        else:
                            invalid_book = (raw_bb, raw_ba)
                    else:
                        invalid_book = (raw_bb, raw_ba)
                elif has_raw_l2 or tob_bid_invalid or tob_ask_invalid:
                    invalid_book = (raw_bb, raw_ba)

    if snap is None and crossed_bbo is None and invalid_book is None and (best_bid is not None or best_ask is not None):
        ok_b, bb_parsed = _parse_book_num(best_bid)
        ok_a, ba_parsed = _parse_book_num(best_ask)
        if best_bid is None or best_ask is None or not ok_b or not ok_a or bb_parsed is None or ba_parsed is None:
            invalid_book = (bb_parsed if ok_b else None, ba_parsed if ok_a else None)
        else:
            bb = bb_parsed
            ba = ba_parsed
            if bb == 0.0 and ba == 0.0:
                # Absent BBO sentinel (0.0, 0.0) falls through to mid_px_fallback_no_l2
                pass
            elif math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba > 0.0:
                m_px = 0.5 * bb + 0.5 * ba
                if bb > ba and math.isfinite(m_px) and m_px > 0.0:
                    crossed_bbo = (bb, ba, m_px)
                elif ba >= bb and math.isfinite(m_px) and m_px > 0.0:
                    snap = L2BookSnapshot(
                        coin=coin,
                        observed_ms=ts_ms,
                        best_bid=bb,
                        best_ask=ba,
                        bid_sz1=1.0,
                        ask_sz1=1.0,
                        imbalance5=0.0,
                        mid_px=m_px,
                        microprice=m_px,
                        book_spread_bps=(ba - bb) / m_px * 1e4,
                    )
                    used_fallback = True
                    fallback_reason = "bbo_only_no_l2_depth"
                else:
                    invalid_book = (bb, ba)
            else:
                invalid_book = (bb, ba)

    is_gm = (
        bool(growth_mode)
        if growth_mode is not None
        else (
            bool(params.hip3_growth_mode)
            if params is not None
            else (bool(spec.growth_mode) if spec is not None else False)
        )
    )
    if maker_fee_bps is not None:
        eff_fee = float(maker_fee_bps)
    elif params is not None:
        eff_fee = HIP3_GROWTH_MAKER_FEE_BPS if is_gm else float(params.maker_fee_bps)
    else:
        eff_fee = HIP3_GROWTH_MAKER_FEE_BPS if is_gm else 1.5
    if not math.isfinite(eff_fee):
        raise ValueError(f"maker_fee_bps must be finite, got {eff_fee!r}")

    explicit_sz_dec = (
        spec.sz_decimals
        if spec is not None
        else (int(sz_decimals) if sz_decimals is not None else None)
    )

    if crossed_bbo is not None:
        c_bb, c_ba, c_mid = crossed_bbo
        limit_px = c_mid
        if explicit_sz_dec is not None:
            try:
                cand = round_hl_price(c_mid, explicit_sz_dec, side=norm_side)
                if math.isfinite(cand) and cand > 0.0:
                    limit_px = cand
            except ValueError:
                limit_px = c_mid
        return PassiveLegExecutionQuote(
            coin=coin,
            side=norm_side,
            limit_px=float(limit_px),
            sz=0.0,
            notional_usd=0.0,
            tif="Alo",
            reduce_only=bool(reduce_only),
            mid_px=float(c_mid),
            fair_px=float(c_mid),
            reservation_px=float(c_mid),
            best_bid=float(c_bb),
            best_ask=float(c_ba),
            half_spread_bps=0.0,
            tkan_tilt_bps=0.0,
            maker_fee_bps=round(eff_fee, 4),
            fill_prob_est=0.0,
            expected_spread_capture_bps=0.0,
            expected_edge_bps=0.0,
            expected_net_edge_bps=0.0,
            effective_cost_bps=round(max(0.0, eff_fee), 4),
            post_only_safe=False,
            used_fallback=False,
            used_l2_fallback=False,
            fallback_reason=None,
            halt_reason="crossed_book",
        )

    if invalid_book is not None:
        raw_bb, raw_ba = invalid_book
        inv_bb = float(raw_bb) if (raw_bb is not None and math.isfinite(float(raw_bb))) else 0.0
        inv_ba = float(raw_ba) if (raw_ba is not None and math.isfinite(float(raw_ba))) else 0.0
        pos_cands = [x for x in (inv_bb, inv_ba) if x > 0.0]
        safe_mid = _safe_pos_finite_float(mid_px)
        safe_ref = _safe_pos_finite_float(reference_px)
        if safe_mid is not None:
            inv_mid = safe_mid
        elif safe_ref is not None:
            inv_mid = safe_ref
        elif len(pos_cands) == 2 and math.isfinite(0.5 * pos_cands[0] + 0.5 * pos_cands[1]):
            inv_mid = 0.5 * pos_cands[0] + 0.5 * pos_cands[1]
        elif pos_cands:
            inv_mid = pos_cands[0]
        else:
            inv_mid = 1.0
        limit_px = inv_mid
        if explicit_sz_dec is not None:
            try:
                cand = round_hl_price(inv_mid, explicit_sz_dec, side=norm_side)
                if math.isfinite(cand) and cand > 0.0:
                    limit_px = cand
            except ValueError:
                limit_px = inv_mid
        return PassiveLegExecutionQuote(
            coin=coin,
            side=norm_side,
            limit_px=float(limit_px),
            sz=0.0,
            notional_usd=0.0,
            tif="Alo",
            reduce_only=bool(reduce_only),
            mid_px=float(inv_mid),
            fair_px=float(inv_mid),
            reservation_px=float(inv_mid),
            best_bid=inv_bb,
            best_ask=inv_ba,
            half_spread_bps=0.0,
            tkan_tilt_bps=0.0,
            maker_fee_bps=round(eff_fee, 4),
            fill_prob_est=0.0,
            expected_spread_capture_bps=0.0,
            expected_edge_bps=0.0,
            expected_net_edge_bps=0.0,
            effective_cost_bps=round(max(0.0, eff_fee), 4),
            post_only_safe=False,
            used_fallback=False,
            used_l2_fallback=False,
            fallback_reason=None,
            halt_reason="invalid_book",
        )

    if snap is None:
        ref = mid_px if (mid_px is not None and math.isfinite(float(mid_px)) and float(mid_px) > 0.0) else reference_px
        if ref is not None and math.isfinite(float(ref)) and float(ref) > 0.0:
            m_px = float(ref)
            half = m_px * 0.5e-4
            bb = m_px - half
            ba = m_px + half
            snap = L2BookSnapshot(
                coin=coin,
                observed_ms=ts_ms,
                best_bid=bb,
                best_ask=ba,
                bid_sz1=1.0,
                ask_sz1=1.0,
                imbalance5=0.0,
                mid_px=m_px,
                microprice=m_px,
                book_spread_bps=(ba - bb) / m_px * 1e4,
            )
            used_fallback = True
            fallback_reason = "mid_px_fallback_no_l2"

    if snap is None:
        raise ValueError(f"Must provide valid L2 book, BBO, or positive mid_px/reference_px for {coin!r}")

    eff_kappa = (
        float(kappa_per_bp)
        if (kappa_per_bp is not None and math.isfinite(float(kappa_per_bp)) and float(kappa_per_bp) > 0.0)
        else (float(params.kappa) if params is not None else 0.35)
    )
    if not math.isfinite(eff_kappa) or eff_kappa <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {eff_kappa!r}")
    if params is not None:
        gamma_val = float(params.gamma)
        if not math.isfinite(gamma_val) or gamma_val < 0.0:
            raise ValueError(f"params.gamma must be finite and >= 0, got {params.gamma!r}")
        for pname, pval in (
            ("min_half_spread_bps", params.min_half_spread_bps),
            ("max_half_spread_bps", params.max_half_spread_bps),
            ("min_edge_bps", params.min_edge_bps),
            ("max_lead_shift_bps", params.max_lead_shift_bps),
            ("tkan_tilt_weight", params.tkan_tilt_weight),
        ):
            if not math.isfinite(float(pval)):
                raise ValueError(f"params.{pname} must be finite, got {pval!r}")
    eff_horizon = max(1.0, horizon_val)
    base_d = params.to_dict() if params is not None else ASParams().to_dict()
    base_d["hip3_growth_mode"] = is_gm
    base_d["maker_fee_bps"] = eff_fee
    base_d["kappa"] = eff_kappa
    base_d["horizon_sec"] = eff_horizon
    base_d["max_inventory_usd"] = max(1.0, max_inv_val)
    base_d["min_book_spread_bps"] = 0.0  # Carry/Stat-Arb passive legs must execute even on tight majors
    base_d["exclude_compressed_majors"] = False
    base_d["min_order_usd"] = 0.0
    if params is None:
        base_d["min_half_spread_bps"] = 0.5
        base_d["min_edge_bps"] = 0.0
        base_d["max_book_spread_bps"] = max(250.0, snap.book_spread_bps + 1.0)
    else:
        base_d["max_book_spread_bps"] = max(float(params.max_book_spread_bps), snap.book_spread_bps + 1.0)
    eff_params = ASParams(**base_d)

    eff_spec = spec or AssetSpec(
        coin=coin,
        sz_decimals=explicit_sz_dec if explicit_sz_dec is not None else _infer_passive_sz_decimals(snap.mid_px),
        max_leverage=25,
        growth_mode=is_gm,
    )

    eff_inv_sz = inv_sz_val if inv_sz_val != 0.0 else (inv_usd_val / snap.mid_px if snap.mid_px > 0 else 0.0)

    eff_tkan_tilt = float(tkan_tilt_bps) if math.isfinite(float(tkan_tilt_bps)) else 0.0
    tkan_decayed = False
    if tkan_forecaster is not None and getattr(tkan_forecaster, "is_fitted", False):
        if tkan_feature_row is not None:
            raw_tkan = float(tkan_forecaster.predict_one(tkan_feature_row))
        else:
            from hl_quant.hl_lob_tkan import extract_lob_features_from_snapshot

            base_feats = extract_lob_features_from_snapshot(snap)
            n_lags = max(1, len(getattr(tkan_forecaster, "lags", (0,))))
            raw_tkan = float(tkan_forecaster.predict_one(base_feats * n_lags))
        if alpha_decay_monitor is not None:
            d_snap = alpha_decay_monitor.snapshot()
            tkan_decayed = d_snap.decayed
            raw_tkan = 0.0 if d_snap.decayed else raw_tkan * d_snap.confidence_scale
        eff_tkan_tilt += raw_tkan
    elif alpha_decay_monitor is not None:
        d_snap = alpha_decay_monitor.snapshot()
        tkan_decayed = d_snap.decayed
        eff_tkan_tilt = 0.0 if d_snap.decayed else eff_tkan_tilt * d_snap.confidence_scale

    dec = compute_as_quotes(
        snap,
        eff_spec,
        inventory_sz=eff_inv_sz,
        sigma_tau_bps=sigma_val,
        params=eff_params,
        tkan_tilt_bps=eff_tkan_tilt,
        tkan_decayed=tkan_decayed,
    )

    u = max(0.0, min(1.0, urgency_val))
    if norm_side == "buy":
        as_half = dec.bid_half_spread_bps if dec.bid_half_spread_bps > 0.0 else max(0.5, dec.half_spread_bps)
        as_px = min(dec.reservation_px * (1.0 - as_half * 1e-4), snap.best_bid)
        raw_px = (1.0 - u) * as_px + u * snap.best_bid
    else:
        as_half = dec.ask_half_spread_bps if dec.ask_half_spread_bps > 0.0 else max(0.5, dec.half_spread_bps)
        as_px = max(dec.reservation_px * (1.0 + as_half * 1e-4), snap.best_ask)
        raw_px = (1.0 - u) * as_px + u * snap.best_ask

    halt_reason = dec.halt_reason
    no_post_only_buy = False
    no_post_only_sell = False
    if explicit_sz_dec is not None:
        if norm_side == "buy":
            try:
                limit_px = round_hl_price(raw_px, explicit_sz_dec, side="buy")
            except ValueError:
                try:
                    limit_px = round_hl_price(snap.best_bid, explicit_sz_dec, side="buy")
                except ValueError:
                    limit_px = float(snap.best_bid)
                    no_post_only_buy = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_buy"
            if not no_post_only_buy and limit_px >= snap.best_ask:
                tick = _hl_price_tick(snap.best_ask, explicit_sz_dec)
                cand_px: float | None = None
                if snap.best_ask - tick > 0.0:
                    try:
                        cand_px = round_hl_price(snap.best_ask - tick, explicit_sz_dec, side="buy")
                    except ValueError:
                        cand_px = None
                if cand_px is not None and cand_px > 0.0 and cand_px < snap.best_ask:
                    limit_px = cand_px
                else:
                    try:
                        limit_px = round_hl_price(snap.best_bid, explicit_sz_dec, side="buy")
                    except ValueError:
                        limit_px = float(snap.best_bid)
                    no_post_only_buy = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_buy"
        else:
            try:
                limit_px = round_hl_price(raw_px, explicit_sz_dec, side="sell")
            except ValueError:
                try:
                    limit_px = round_hl_price(snap.best_ask, explicit_sz_dec, side="sell")
                except ValueError:
                    limit_px = float(snap.best_ask)
                    no_post_only_sell = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
            if not no_post_only_sell and limit_px <= snap.best_bid:
                tick = _hl_price_tick(snap.best_bid, explicit_sz_dec)
                cand_px = None
                try:
                    cand_px = round_hl_price(snap.best_bid + tick, explicit_sz_dec, side="sell")
                except ValueError:
                    cand_px = None
                if cand_px is not None and math.isfinite(cand_px) and cand_px > snap.best_bid:
                    limit_px = cand_px
                else:
                    try:
                        limit_px = round_hl_price(snap.best_ask, explicit_sz_dec, side="sell")
                    except ValueError:
                        limit_px = float(snap.best_ask)
                    no_post_only_sell = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
            if not no_post_only_sell and (
                (not math.isfinite(limit_px))
                or limit_px <= snap.best_bid
                or limit_px > max(raw_px, snap.best_ask) * 5.0
            ):
                limit_px = float(snap.best_ask)
                no_post_only_sell = True
                halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
    else:
        limit_px = float(raw_px)
        tick = max(1e-12, snap.mid_px * 1e-6)
        if snap.best_bid >= snap.best_ask:
            halt_reason = halt_reason or "locked_book_no_spec"
        if norm_side == "buy" and limit_px >= snap.best_ask:
            limit_px = min(snap.best_bid, snap.best_ask - tick) if snap.best_bid < snap.best_ask else (snap.best_ask - tick)
        elif norm_side == "sell" and limit_px <= snap.best_bid:
            limit_px = max(snap.best_ask, snap.best_bid + tick) if snap.best_bid < snap.best_ask else (snap.best_bid + tick)

    post_only_safe = (
        False
        if (no_post_only_buy or no_post_only_sell or halt_reason is not None)
        else ((limit_px < snap.best_ask) if norm_side == "buy" else (limit_px > snap.best_bid))
    )
    if norm_side == "buy":
        eff_half_sp = (snap.mid_px - limit_px) / snap.mid_px * 1e4
        delta_touch = max(0.0, (snap.best_bid - limit_px) / snap.mid_px * 1e4)
    else:
        eff_half_sp = (limit_px - snap.mid_px) / snap.mid_px * 1e4
        delta_touch = max(0.0, (limit_px - snap.best_ask) / snap.mid_px * 1e4)

    lam = max(1e-6, arrival_val) * math.exp(-max(0.01, eff_kappa) * delta_touch)
    fill_prob_est = max(0.0, min(1.0, 1.0 - math.exp(-lam * eff_horizon)))
    spread_cap_bps = eff_half_sp
    net_edge_bps = spread_cap_bps - eff_fee
    eff_cost_bps = max(0.0, eff_fee - spread_cap_bps)

    if halt_reason is not None or not post_only_safe:
        out_sz = 0.0
    elif sz_val is not None:
        out_sz = max(0.0, sz_val)
    elif notional_val > 0.0 and limit_px > 0.0:
        out_sz = notional_val / limit_px
    else:
        out_sz = 0.0
    if explicit_sz_dec is not None and out_sz > 0.0:
        out_sz = round_hl_size(out_sz, explicit_sz_dec)
    out_notional = round(out_sz * limit_px, 4) if out_sz > 0.0 else 0.0

    return PassiveLegExecutionQuote(
        coin=coin,
        side=norm_side,
        limit_px=limit_px,
        sz=out_sz,
        notional_usd=out_notional,
        tif="Alo",
        reduce_only=bool(reduce_only),
        mid_px=snap.mid_px,
        fair_px=dec.fair_px,
        reservation_px=dec.reservation_px,
        best_bid=snap.best_bid,
        best_ask=snap.best_ask,
        half_spread_bps=round(eff_half_sp, 4),
        tkan_tilt_bps=round(eff_tkan_tilt, 4),
        maker_fee_bps=round(eff_fee, 4),
        fill_prob_est=round(fill_prob_est, 4),
        expected_spread_capture_bps=round(spread_cap_bps, 4),
        expected_edge_bps=round(net_edge_bps, 4),
        expected_net_edge_bps=round(net_edge_bps, 4),
        effective_cost_bps=round(eff_cost_bps, 4),
        post_only_safe=bool(post_only_safe),
        used_fallback=bool(used_fallback),
        used_l2_fallback=bool(used_fallback),
        fallback_reason=fallback_reason,
        halt_reason=halt_reason,
    )


# --------------------------------------------------------------------------- Reporting


def format_mm_report_markdown(summary: MMSessionSummary, params: ASParams) -> str:
    dur_sec = max(1.0, (summary.ended_ms - summary.started_ms) / 1000.0)
    ts = datetime.fromtimestamp(summary.ended_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mk5 = f"{summary.vw_markout_5s_bps:+.2f} б.п." if summary.vw_markout_5s_bps is not None else "—"
    mk30 = f"{summary.vw_markout_30s_bps:+.2f} б.п." if summary.vw_markout_30s_bps is not None else "—"
    lines = [
        f"# Avellaneda–Stoikov Market Making · {summary.coin} ({ts})",
        "",
        f"- Режим: `{summary.mode}` (`{TESTNET_API_URL}`) · длительность **{dur_sec:.0f}с**, тиков: **{summary.ticks_observed}** (в т.ч. быстрых `bbo`: **{summary.bbo_ticks_observed}**)",
        f"- Параметры A–S: `gamma={params.gamma}`, `kappa={params.kappa}`, `tau={params.horizon_sec:.0f}s`, `base_order=${params.base_order_usd:.0f}`, `max_inv=${params.max_inventory_usd:.0f}`",
        f"- **Котировки (ALO):** выставлено **{summary.quotes_placed}**, модифицировано атомарно (`batchModify`): **{summary.quotes_modified}**, отменено {summary.quotes_cancelled} (в т.ч. приоритетных `cancel`: **{summary.urgent_cancels}**), deadband-save: **{summary.requotes_skipped_deadband}**, lead-lag pull: **{summary.lead_pulls}**, VPIN widen: **{summary.vpin_widen_events}**, API throttles: **{summary.rate_limit_throttles}** (`{summary.api_requests_per_usd_vol:.2f} req/$vol`), DMS: **{summary.dead_man_refreshes}**, очистка: {summary.final_cleanup_cancelled}, flatten: `{summary.flattened_exit_sz:g} {summary.coin}`",
        f"- **Спред и волатильность:** ср. полуспред **{summary.avg_half_spread_bps:.2f} б.п.**, ср. EWMA σ_τ **{summary.avg_sigma_tau_bps:.2f} б.п.**",
        f"- **Сделки и инвентарь:** {summary.fills_count} ({summary.buy_fills}B / {summary.sell_fills}S), оборот **${summary.volume_usd:,.2f}**, Maker доля **{summary.maker_share_pct:.1f}%**, дельта-инвентарь `{summary.end_inventory_sz:g} {summary.coin}` (пик `${summary.max_abs_inventory_usd:,.1f}`)",
        f"- **PnL и Markout:** итог **{summary.net_pnl_usd:+,.4f}$** (спред {summary.realized_spread_pnl_usd:+,.4f}$ + MTM {summary.inventory_mtm_pnl_usd:+,.4f}$ + комиссия {summary.fees_usd:+,.4f}$) · Markout +5s **{mk5}** / +30s **{mk30}**",
    ]
    if summary.halt_events:
        lines.append(f"- **Защитные паузы:** {', '.join(summary.halt_events[:5])}")
    if summary.dms_left_armed:
        lines.append("- ⚠️ **Внимание (DMS):** не все ордера подтверждены отменёнными — Dead Man's Switch (`scheduleCancel`) оставлен активным!")
    return "\n".join(lines) + "\n"


def format_mm_telegram_rich_html(summary: MMSessionSummary, params: ASParams) -> str:
    """Plain-Russian Telegram Rich HTML table (``sendRichMessage``) for MM session summary."""
    dt = datetime.fromtimestamp(summary.ended_ms / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    dur_sec = max(1.0, (summary.ended_ms - summary.started_ms) / 1000.0)
    dot = "🟢" if summary.net_pnl_usd >= 0 else "🔴"
    mk5 = f"{summary.vw_markout_5s_bps:+.1f} б.п." if summary.vw_markout_5s_bps is not None else "—"
    rows = [
        '<tr><th align="left">Показатель</th><th align="right">Значение</th></tr>',
        f'<tr><td align="left">Монета / режим</td><td align="right"><b>{html.escape(summary.coin)}</b> ({html.escape(summary.mode)})</td></tr>',
        f'<tr><td align="left">Длительность / тиков L2</td><td align="right">{dur_sec:.0f}с · {summary.ticks_observed} тиков</td></tr>',
        f'<tr><td align="left">Ср. полуспред / σ_τ</td><td align="right">{summary.avg_half_spread_bps:.2f} б.п. / {summary.avg_sigma_tau_bps:.1f} б.п.</td></tr>',
        f'<tr><td align="left">Ордера ALO (выст. / отм. / deadband)</td><td align="right">{summary.quotes_placed} / {summary.quotes_cancelled} / {summary.requotes_skipped_deadband}</td></tr>',
        f'<tr><td align="left">Сделки / оборот / Maker</td><td align="right">{summary.fills_count} ({summary.buy_fills}B/{summary.sell_fills}S) · ${summary.volume_usd:,.1f} · {summary.maker_share_pct:.0f}%</td></tr>',
        f'<tr><td align="left">Инвентарь (конец / пик)</td><td align="right">{summary.end_inventory_sz:g} {html.escape(summary.coin)} / ${summary.max_abs_inventory_usd:,.1f}</td></tr>',
        f'<tr><td align="left">Итог PnL / Markout +5s</td><td align="right">{dot} {summary.net_pnl_usd:+,.4f}$ · {html.escape(mk5)}</td></tr>',
    ]
    dms_warn = (
        "<p>⚠️ <b>Внимание:</b> не все ордера подтверждены отменёнными — Dead Man's Switch "
        "(<code>scheduleCancel</code>) оставлен активным для авто-снятия!</p>"
        if summary.dms_left_armed
        else ""
    )
    footer_note = (
        "DMS оставлен активным для авто-очистки"
        if summary.dms_left_armed
        else "финальная очистка ордеров выполнена"
    )
    return (
        f"<h1>📐 Маркет-мейкер A–S · {html.escape(summary.coin)} · {html.escape(date_str)}</h1>"
        f"<p><b>Параметры ({html.escape(time_str)}):</b> γ={params.gamma}, κ={params.kappa}, "
        f"ордер ${params.base_order_usd:.0f}, лимит инвентаря ${params.max_inventory_usd:.0f}</p>"
        f"{dms_warn}"
        f'<table bordered striped>{"".join(rows)}</table>'
        f"<footer>Hyperliquid Testnet · Avellaneda–Stoikov ALO ({footer_note})</footer>"
    )


def _flush_mm_paper_state_atomic(
    out_dir: Path,
    *,
    payload: dict[str, Any],
    tick_ms: int,
    obs_utc: str,
    equity_usd: float,
    tick_pnl_total: float,
    monitors_to_save: dict[str, RollingAlphaDecayMonitor | dict[str, Any]] | None = None,
    models_to_save: dict[str, TemporalKANSplineForecaster | dict[str, Any]] | None = None,
    warmup_map: dict[str, list[tuple[float, float]]] | None = None,
    write_parquet: bool = True,
    tick_rows: list[dict[str, Any]] | None = None,
    max_tick_rows: int | None = None,
) -> None:
    """Atomically persist MM paper ``summary.json``, bounded ``ticks.parquet``, T-KAN weights, and IC monitors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    ticks_path = out_dir / "ticks.parquet"
    suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"

    tmp_s = summary_path.with_name(f".{summary_path.name}{suffix}")
    try:
        tmp_s.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_s.replace(summary_path)
    finally:
        if tmp_s.exists():
            tmp_s.unlink(missing_ok=True)

    if write_parquet:
        p_sha = str(payload.get("build_sha") or "").strip()
        p_cfg = str(payload.get("config_hash") or "").strip()
        p_summaries = payload.get("summaries") if isinstance(payload.get("summaries"), dict) else {}
        p_tot_fees = round(
            sum(abs(float(s.get("cum_maker_fees_usd") or 0.0)) for s in p_summaries.values() if isinstance(s, dict)),
            4,
        )
        p_tot_fills = sum(
            max(0, int(float(s.get("fills_count") or 0))) for s in p_summaries.values() if isinstance(s, dict)
        )
        rows_payload = (
            [dict(r) for r in tick_rows]
            if tick_rows
            else [
                {
                    "tick_ms": int(tick_ms),
                    "observed_at_utc": obs_utc,
                    "equity_usd": float(equity_usd),
                    "tick_pnl_usd": round(float(tick_pnl_total), 4),
                    "cum_maker_fees_usd": p_tot_fees,
                    "fills_count": p_tot_fills,
                }
            ]
        )
        if p_sha or p_cfg:
            for r_item in rows_payload:
                if p_sha and not r_item.get("build_sha"):
                    r_item["build_sha"] = p_sha
                if p_cfg and not r_item.get("config_hash"):
                    r_item["config_hash"] = p_cfg
        new_row = pd.DataFrame(rows_payload)
        if ticks_path.is_file():
            comb = pd.concat([pd.read_parquet(ticks_path), new_row], ignore_index=True)
        else:
            comb = new_row
        cap_rows = max(0, int(max_tick_rows)) if max_tick_rows is not None else 0
        if cap_rows > 0 and len(comb) > cap_rows:
            # Preserve multi-day analytics history (14+ days needed for Sharpe/MaxDD) by keeping
            # 1 hourly anchor row per older UTC hour (up to half of cap_rows) alongside the newest tail.
            if "tick_ms" in comb.columns and cap_rows >= 4:
                hour_col = pd.to_numeric(comb["tick_ms"], errors="coerce").fillna(0).astype("int64") // 3_600_000
                tail_n = max(1, cap_rows // 2)
                head_df = comb.iloc[:-tail_n]
                tail_hours = set(hour_col.iloc[-tail_n:].tolist())
                head_hours = hour_col.iloc[:-tail_n]
                older_mask = ~head_hours.isin(tail_hours)
                if older_mask.any():
                    older_df = head_df.loc[older_mask].copy()
                    older_df["_h"] = head_hours.loc[older_mask].values
                    anchors = older_df.groupby("_h", sort=True, as_index=False).last().drop(columns=["_h"])
                    max_anchors = cap_rows - tail_n
                    if len(anchors) > max_anchors:
                        anchors = anchors.iloc[-max_anchors:]
                    rem_tail_n = cap_rows - len(anchors)
                    comb = pd.concat([anchors, comb.iloc[-rem_tail_n:]], ignore_index=True)
                else:
                    comb = comb.iloc[-cap_rows:].reset_index(drop=True)
            else:
                comb = comb.iloc[-cap_rows:].reset_index(drop=True)
        tmp_t = ticks_path.with_name(f".{ticks_path.name}{suffix}.parquet")
        try:
            comb.to_parquet(tmp_t, index=False)
            tmp_t.replace(ticks_path)
        finally:
            if tmp_t.exists():
                tmp_t.unlink(missing_ok=True)

    if monitors_to_save:
        save_alpha_decay_monitors_atomic(out_dir / "tkan_monitor_state.json", monitors_to_save)
    if models_to_save:
        save_tkan_models_atomic(out_dir / "tkan_models.json", models_to_save, warmup_pairs_by_coin=warmup_map)


try:
    _US_EASTERN_TZ: ZoneInfo | None = ZoneInfo("America/New_York")
except Exception:
    _US_EASTERN_TZ = None

_ADVERSE_RECOVERY_PROBE_FILLS = 2


def _is_us_equity_open_window(ts_ms: int) -> bool:
    """Return True during the weekday US equity cash-open adverse-selection window (09:30..10:30 America/New_York)."""
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if _US_EASTERN_TZ is not None:
        dt_ny = dt_utc.astimezone(_US_EASTERN_TZ)
        if dt_ny.weekday() >= 5:
            return False
        mod_min = dt_ny.hour * 60 + dt_ny.minute
        return 570 <= mod_min < 630
    if dt_utc.weekday() >= 5:
        return False
    mod_min = dt_utc.hour * 60 + dt_utc.minute
    return 810 <= mod_min < 930


def _is_weekend_window(ts_ms: int) -> bool:
    """Return True when ``ts_ms`` falls on Saturday/Sunday in America/New_York (or UTC fallback)."""
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_ny = dt_utc.astimezone(_US_EASTERN_TZ) if _US_EASTERN_TZ is not None else dt_utc
    return dt_ny.weekday() >= 5


def _is_asia_window(ts_ms: int) -> bool:
    """Return True during Asia session (00:00-08:00 UTC) on non-weekend days."""
    if _is_weekend_window(ts_ms):
        return False
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return 0 <= dt_utc.hour < 8


def _resolve_session_vol_throttle(
    ts_ms: int,
    sigma_tau_bps: float,
    params: ASParams,
    *,
    baseline_sigma_tau_bps: float | None = None,
    coin: str | None = None,
) -> tuple[float, str | None]:
    """Return ``(toxicity_mult, pause_reason)`` for UTC session and scale-invariant volatility regime."""
    is_us_open = _is_us_equity_open_window(ts_ms)
    is_weekend = _is_weekend_window(ts_ms)
    is_asia = _is_asia_window(ts_ms)
    rel_mult = float(params.high_vol_relative_mult)
    rel_base = (
        float(baseline_sigma_tau_bps)
        if (
            baseline_sigma_tau_bps is not None
            and math.isfinite(float(baseline_sigma_tau_bps))
            and float(baseline_sigma_tau_bps) > 0.0
        )
        else None
    )
    rel_high_triggered = bool(rel_mult > 0.0 and rel_base is not None and (sigma_tau_bps / rel_base) >= rel_mult)
    rel_norm_triggered = bool(
        rel_mult > 0.0 and rel_base is not None and (sigma_tau_bps / rel_base) >= max(1.35, 0.6 * rel_mult)
    )
    if sigma_tau_bps >= 20.0 or rel_high_triggered:
        vol_regime = "high_vol"
    elif sigma_tau_bps >= 8.0 or rel_norm_triggered:
        vol_regime = "normal_vol"
    else:
        vol_regime = "low_vol"
    mult = 1.0
    if is_us_open:
        if params.pause_on_us_open or (
            params.pause_on_us_open_equities and coin is not None and _is_hip3_us_equity_ticker(coin)
        ):
            return 1.0, "us_open_session_pause"
        if params.us_open_toxicity_mult > 1.0:
            mult *= float(params.us_open_toxicity_mult)
    elif is_weekend:
        if params.weekend_spread_mult > 1.0:
            mult *= float(params.weekend_spread_mult)
    elif is_asia:
        if params.asia_toxicity_mult > 1.0:
            mult *= float(params.asia_toxicity_mult)
    if vol_regime == "high_vol":
        if params.pause_on_high_vol:
            if rel_high_triggered and rel_base is not None:
                return mult, f"high_vol_regime_pause:{sigma_tau_bps:.2f}bps>={rel_mult:.1f}x*{rel_base:.2f}bps"
            return mult, f"high_vol_regime_pause:{sigma_tau_bps:.1f}bps>=20.0bps"
        if params.high_vol_toxicity_mult > 1.0:
            mult *= float(params.high_vol_toxicity_mult)
    elif vol_regime == "normal_vol":
        if params.normal_vol_toxicity_mult > 1.0:
            mult *= float(params.normal_vol_toxicity_mult)
    return mult, None


def _is_recoverable_adverse_pause_reason(reason: str | None) -> bool:
    """Return True for adverse-selection pauses eligible for cooldown auto-recovery."""
    r = str(reason or "")
    return r.startswith("adverse_markout_pause") or r == "wide_spread_adverse_pause"


def _resolve_adverse_markout_pause_state(
    *,
    prev_s: dict[str, Any],
    ts_ms: int,
    prev_fills: int,
    prev_mk: float,
    tkan_alpha_ic: float,
    coin_params: ASParams,
) -> tuple[bool, int | None, float, float, float, int | None]:
    """Evaluate adverse-markout pause with optional cooldown auto-recovery and profitable high-IC exemption.

    Returns ``(should_pause, next_pause_since_ms, eff_ewma_mk, recovery_tox_mult, recovery_size_scale, next_recovery_until_fills)``.
    When ``paper_adverse_pause_cooldown_min <= 0`` (default), preserves legacy sticky pause behavior.
    """
    thresh = float(coin_params.paper_adverse_pause_bps)
    cooldown_min = float(coin_params.paper_adverse_pause_cooldown_min)
    raw_recovery_until = int(prev_s.get("adverse_recovery_until_fills") or 0)
    raw_since = int(prev_s.get("adverse_pause_since_ms") or 0)
    was_wide_spread_pause = bool(
        prev_s.get("paused") and str(prev_s.get("halt_reason") or "") == "wide_spread_adverse_pause"
    )
    if thresh >= 0.0 or prev_fills < 6:
        return False, None, prev_mk, 1.0, 1.0, None
    if prev_mk > thresh:
        if cooldown_min > 0.0 and was_wide_spread_pause and prev_mk < -0.25:
            pause_since_ws = raw_since
            if pause_since_ws <= 0:
                prev_obs_ws = int(prev_s.get("observed_at_ms") or 0)
                pause_since_ws = prev_obs_ws if (0 < prev_obs_ws <= ts_ms) else ts_ms
            if max(0.0, (ts_ms - pause_since_ws) / 60_000.0) >= cooldown_min:
                decayed_mk_ws = min(0.0, 0.5 * prev_mk)
                return False, None, decayed_mk_ws, 1.15, 0.50, prev_fills + _ADVERSE_RECOVERY_PROBE_FILLS
            return False, pause_since_ws, prev_mk, 1.0, 1.0, None
        if cooldown_min > 0.0 and raw_recovery_until > 0 and prev_fills < raw_recovery_until:
            return False, None, prev_mk, 1.35, 0.50, raw_recovery_until
        return False, None, prev_mk, 1.0, 1.0, None

    if cooldown_min <= 0.0:
        return True, (raw_since if raw_since > 0 else ts_ms), prev_mk, 1.0, 1.0, None

    # Proven net-profitable symbol with strong positive T-KAN alpha IC: widen defensively instead of hard-pausing.
    if float(prev_s.get("net_pnl_usd") or 0.0) > 0.0 and tkan_alpha_ic >= 0.10:
        return False, None, prev_mk, 1.35, 0.75, None

    pause_since_ms = raw_since
    if pause_since_ms <= 0:
        if prev_s.get("paused") and _is_recoverable_adverse_pause_reason(prev_s.get("halt_reason")):
            prev_obs = int(prev_s.get("observed_at_ms") or 0)
            pause_since_ms = prev_obs if (0 < prev_obs <= ts_ms) else ts_ms
        else:
            pause_since_ms = ts_ms
    elapsed_min = max(0.0, (ts_ms - pause_since_ms) / 60_000.0)
    if elapsed_min >= cooldown_min:
        # Decay stale EWMA markout 50% toward 0 (strictly above pause threshold) and hold reduced-size probe
        # across subsequent ticks until fresh fills evaluate whether normal quoting can safely resume.
        decayed_mk = min(0.0, max(0.5 * prev_mk, thresh + 0.5))
        return False, None, decayed_mk, 1.35, 0.50, prev_fills + _ADVERSE_RECOVERY_PROBE_FILLS
    return True, pause_since_ms, prev_mk, 1.0, 1.0, None


def _resolve_and_record_pending_60s_markouts(
    prev_s: dict[str, Any],
    *,
    now_ms: int,
    mid_px: float,
    new_fills: list[tuple[str, float, float, float, int]],
    synthetic_vw_60s_bps: float,
    horizon_ms: int = 60_000,
    max_age_ms: int = 75_000,
    max_pending: int = 200,
) -> dict[str, Any]:
    """Resolve matured real ``+60s`` post-fill markouts against live ``mid_px`` and queue new fills.

    Aggregates pending fills into exact 1-second ``(bucket_sec, side)`` harmonic-mean buckets so
    high-frequency WebSocket bursts (>1 fill/s) NEVER evict older fills before they mature at ``+60s``,
    while keeping state strictly bounded (<= ``2 * (max_age_ms/1000 + 2)`` buckets). Enforces a bounded
    ``[horizon_ms, max_age_ms]`` tolerance window (default ``60s..75s``) so stale/sparse observations
    expire cleanly instead of contaminating the ``+60s`` horizon metric.
    """
    real_vol = max(0.0, float(prev_s.get("realized_60s_fill_notional_usd") or 0.0))
    real_cnt = max(0, int(prev_s.get("realized_60s_fills_count") or 0))
    real_vw = float(prev_s.get("realized_vw_markout_60s_bps") or 0.0) if real_cnt > 0 else 0.0
    raw_pending = prev_s.get("pending_60s_markouts")
    # Exact 1-second (bucket_sec, side) aggregation: harmonic-mean fill_px makes mid_px/fill_px linear!
    buckets: dict[tuple[int, str], dict[str, Any]] = {}

    def _add_bucket(ts_v: int, side_v: str, px_v: float, ntl_v: float, fee_v: float, cnt_v: int) -> None:
        key = (int(ts_v) // 1_000, side_v)
        cur = buckets.get(key)
        if cur is None:
            buckets[key] = {
                "ts_ms": int(ts_v),
                "side": side_v,
                "notional_usd": float(ntl_v),
                "inv_px_sum": float(ntl_v) / float(px_v),
                "fee_ntl_sum": float(fee_v) * float(ntl_v),
                "count": int(cnt_v),
            }
        else:
            cur["ts_ms"] = min(int(cur["ts_ms"]), int(ts_v))
            cur["notional_usd"] += float(ntl_v)
            cur["inv_px_sum"] += float(ntl_v) / float(px_v)
            cur["fee_ntl_sum"] += float(fee_v) * float(ntl_v)
            cur["count"] += int(cnt_v)

    if isinstance(raw_pending, list):
        for item in raw_pending:
            if not isinstance(item, dict):
                continue
            try:
                f_ts = int(item.get("ts_ms") or 0)
                f_px = float(item.get("fill_px") or 0.0)
                f_ntl = float(item.get("notional_usd") or 0.0)
                f_fee = float(item.get("fee_bps") or 0.0)
                f_cnt = max(1, int(item.get("count") or 1))
                f_side = str(item.get("side") or "")
            except (TypeError, ValueError):
                continue
            if f_ts <= 0 or f_px <= 0.0 or f_ntl <= 0.0 or f_side not in {"bid", "ask"}:
                continue
            age_ms = now_ms - f_ts
            if age_ms > max_age_ms or age_ms < 0:
                continue
            if age_ms >= horizon_ms and mid_px > 0.0 and math.isfinite(mid_px):
                side_sgn = 1.0 if f_side == "bid" else -1.0
                mk_real = side_sgn * ((mid_px - f_px) / f_px) * 1e4 - f_fee
                if math.isfinite(mk_real):
                    new_vol = real_vol + f_ntl
                    real_vw = ((real_vw * real_vol) + (mk_real * f_ntl)) / max(new_vol, 1e-9)
                    real_vol = new_vol
                    real_cnt += f_cnt
            else:
                _add_bucket(f_ts, f_side, f_px, f_ntl, f_fee, f_cnt)

    for f_side, f_px, f_ntl, f_fee, f_cnt in new_fills:
        if f_side in {"bid", "ask"} and f_px > 0.0 and f_ntl > 0.0 and f_cnt > 0 and math.isfinite(f_px) and math.isfinite(f_ntl):
            _add_bucket(int(now_ms), f_side, float(f_px), float(f_ntl), float(f_fee), int(f_cnt))

    still_pending: list[dict[str, Any]] = []
    for _, b in sorted(buckets.items(), key=lambda kv: (kv[1]["ts_ms"], kv[0][1])):
        b_ntl = float(b["notional_usd"])
        b_inv = float(b["inv_px_sum"])
        if b_ntl <= 0.0 or b_inv <= 0.0:
            continue
        still_pending.append(
            {
                "ts_ms": int(b["ts_ms"]),
                "side": str(b["side"]),
                "fill_px": round(b_ntl / b_inv, 6),
                "notional_usd": round(b_ntl, 4),
                "fee_bps": round(float(b["fee_ntl_sum"]) / b_ntl, 4),
                "count": int(b["count"]),
            }
        )
    if len(still_pending) > max_pending:
        # Retain the oldest maturing buckets first so pending fills always reach their +60s deadline.
        still_pending = still_pending[:max_pending]

    if real_cnt > 0:
        eff_60s = round(real_vw, 3)
        source = "realized_60s"
    else:
        eff_60s = round(float(synthetic_vw_60s_bps), 3)
        source = "synthetic_sqrt_fallback"

    return {
        "vw_markout_60s_bps": eff_60s,
        "realized_vw_markout_60s_bps": round(real_vw, 3) if real_cnt > 0 else None,
        "synthetic_vw_markout_60s_bps": round(float(synthetic_vw_60s_bps), 3),
        "realized_60s_fills_count": real_cnt,
        "realized_60s_fill_notional_usd": round(real_vol, 4),
        "markout_60s_source": source,
        "pending_60s_markouts": still_pending,
    }


def _update_model_challengers(
    prev_s: dict[str, Any],
    *,
    mid_px: float,
    microprice_px: float,
    tkan_tilt_bps: float,
    half_sp_bps: float,
    eff_maker_fee: float,
    move_bps: float,
    adverse_cost_bps: float,
    order_usd: float,
    non_adverse_fills_delta: int,
    active_quoting: bool,
    had_resting_quote: bool | None = None,
    quote_replaced: bool = True,
) -> dict[str, dict[str, Any]]:
    """Track lightweight O(1) causal champion/challenger net-PnL for zero-ML vs linear-microprice vs T-KAN.

    Persists each challenger's resting limit prices (``resting_bid_px``, ``resting_ask_px``) from quote
    placement until replacement/fill/cancel so cumulative multi-tick drifts inside a WS deadband are
    evaluated accurately. Evaluates resting fills BEFORE installing or pausing the next quote, uses
    exact fill-to-current-mid sweep markout without double-crediting the spread, and accounts for
    explicit ``non_adverse_fills_delta`` net of bounded ``adverse_cost_bps``.
    """
    prev_ch = prev_s.get("model_challengers") if isinstance(prev_s.get("model_challengers"), dict) else {}
    linear_tilt = (
        max(-15.0, min(15.0, ((microprice_px - mid_px) / mid_px) * 1e4))
        if (mid_px > 0.0 and microprice_px > 0.0 and math.isfinite(mid_px) and math.isfinite(microprice_px))
        else 0.0
    )
    tkan_tilt_c = max(-15.0, min(15.0, float(tkan_tilt_bps))) if math.isfinite(float(tkan_tilt_bps)) else 0.0
    cur_half_sp = float(half_sp_bps) if math.isfinite(float(half_sp_bps)) and float(half_sp_bps) > 0.0 else 0.0
    bounded_non_adv_cost = (
        max(0.0, min(50.0, float(adverse_cost_bps))) if math.isfinite(float(adverse_cost_bps)) else 0.0
    )
    variants = (
        ("zero_ml", 0.0),
        ("linear_microprice", linear_tilt),
        ("tkan", linear_tilt + tkan_tilt_c),
    )
    out: dict[str, dict[str, Any]] = {}
    for name, cur_tilt in variants:
        cur = dict(prev_ch.get(name) or {}) if isinstance(prev_ch.get(name), dict) else {}
        p_fills = max(0, int(cur.get("fills") or 0))
        p_pnl = float(cur.get("net_pnl_usd") or 0.0)
        p_mk = float(cur.get("avg_markout_bps") or 0.0)
        prev_tilt = 0.0 if name == "zero_ml" else float(cur.get("last_tilt_bps") or 0.0)
        prev_half_sp = float(cur.get("last_half_sp_bps") or cur_half_sp)
        eval_half_sp = prev_half_sp if (math.isfinite(prev_half_sp) and prev_half_sp > 0.0) else cur_half_sp
        r_bid_raw = cur.get("resting_bid_px")
        r_ask_raw = cur.get("resting_ask_px")
        r_bid = float(r_bid_raw) if isinstance(r_bid_raw, (int, float)) and math.isfinite(float(r_bid_raw)) and float(r_bid_raw) > 0.0 else None
        r_ask = float(r_ask_raw) if isinstance(r_ask_raw, (int, float)) and math.isfinite(float(r_ask_raw)) and float(r_ask_raw) > 0.0 else None
        had_quote = (
            bool(had_resting_quote)
            if had_resting_quote is not None
            else bool(cur.get("was_quoting", False))
        )
        v_fills_d = 0
        v_mk = 0.0
        challenger_crossed = False
        if had_quote and order_usd > 0.0 and mid_px > 0.0 and math.isfinite(mid_px):
            if r_bid is not None and mid_px <= r_bid + 1e-12:
                v_fills_d = 1
                raw_mk = ((mid_px - r_bid) / r_bid) * 1e4
                v_mk = max(-50.0, min(0.0, raw_mk)) - eff_maker_fee
                challenger_crossed = True
            elif r_ask is not None and mid_px >= r_ask - 1e-12:
                v_fills_d = 1
                raw_mk = ((r_ask - mid_px) / r_ask) * 1e4
                v_mk = max(-50.0, min(0.0, raw_mk)) - eff_maker_fee
                challenger_crossed = True
            elif r_bid is None and r_ask is None and eval_half_sp > 0.0:
                # Legacy state fallback when resting limit prices were not yet stored.
                bid_dist = max(0.25, eval_half_sp - prev_tilt)
                ask_dist = max(0.25, eval_half_sp + prev_tilt)
                if move_bps < -1e-9 and abs(move_bps) >= bid_dist:
                    v_fills_d = 1
                    v_mk = -min(50.0, max(abs(move_bps) - bid_dist, 0.0)) - eff_maker_fee
                    challenger_crossed = True
                elif move_bps > 1e-9 and abs(move_bps) >= ask_dist:
                    v_fills_d = 1
                    v_mk = -min(50.0, max(abs(move_bps) - ask_dist, 0.0)) - eff_maker_fee
                    challenger_crossed = True
            if not challenger_crossed and non_adverse_fills_delta > 0 and eval_half_sp > 0.0:
                v_fills_d = int(non_adverse_fills_delta)
                v_mk = eval_half_sp - eff_maker_fee - bounded_non_adv_cost

        n_fills = p_fills + v_fills_d
        pnl_d = (order_usd * v_fills_d * (v_mk / 1e4)) if v_fills_d > 0 else 0.0
        avg_mk = ((p_mk * p_fills) + (v_mk * v_fills_d)) / n_fills if (v_fills_d > 0 and n_fills > 0) else p_mk

        # Update resting quote for next observation: keep resting limits untouched while inside deadband.
        if active_quoting and mid_px > 0.0 and math.isfinite(mid_px) and cur_half_sp > 0.0:
            if quote_replaced or challenger_crossed or (r_bid is None and r_ask is None):
                n_bid_dist = max(0.25, cur_half_sp - cur_tilt)
                n_ask_dist = max(0.25, cur_half_sp + cur_tilt)
                next_bid_px: float | None = round(mid_px * (1.0 - n_bid_dist / 1e4), 6)
                next_ask_px: float | None = round(mid_px * (1.0 + n_ask_dist / 1e4), 6)
                next_tilt = round(cur_tilt, 4)
                next_half_sp = round(cur_half_sp, 4)
            else:
                next_bid_px = r_bid
                next_ask_px = r_ask
                next_tilt = round(prev_tilt, 4)
                next_half_sp = round(eval_half_sp, 4)
        else:
            next_bid_px = None
            next_ask_px = None
            next_tilt = round(cur_tilt, 4)
            next_half_sp = round(cur_half_sp, 4)

        out[name] = {
            "fills": n_fills,
            "net_pnl_usd": round(p_pnl + pnl_d, 4),
            "avg_markout_bps": round(avg_mk, 3),
            "last_tilt_bps": next_tilt,
            "last_half_sp_bps": next_half_sp,
            "resting_bid_px": next_bid_px,
            "resting_ask_px": next_ask_px,
            "was_quoting": bool(active_quoting),
        }
    return out


def resolve_mm_universe(
    *,
    data_root: Path | None = None,
    requested_coins: Sequence[str] | None = None,
    discovered_coins: Sequence[str] = (),
    cal_map: Mapping[str, Mapping[str, Any]] | None = None,
    summaries: Mapping[str, Mapping[str, Any]] | None = None,
    hip3_growth_mode: bool = True,
    hip3_growth_only: bool = False,
    maker_fee_bps: float = 1.5,
    require_fresh_calibration: bool = False,
    max_calibration_age_hours: float = 3.0,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    now_ms: int | None = None,
    max_coins: int = 16,
    allow_fresh_fallback: bool = True,
    persist: bool = False,
    universe_path: Path | None = None,
) -> dict[str, Any]:
    """Canonical MM universe resolver shared by calibration, paper tick, and queue tick.

    Enforces ``is_hip3_growth_market`` when ``hip3_growth_only=True``, ranks freshly calibrated
    eligible coins ahead of uncalibrated ones without ``len(discovered)==1`` truncation, and
    applies the fresh-calibrated fallback even when ``requested_coins`` is passed from the CLI.
    """
    eff_now = int(now_ms if (now_ms is not None and now_ms > 0) else time.time() * 1000.0)
    eff_cal_map: dict[str, Mapping[str, Any]] = dict(cal_map or {})
    if not eff_cal_map and data_root is not None:
        cal_p = data_root / "hl_mm_calibration" / "calibration.json"
        if cal_p.is_file():
            try:
                loaded = json.loads(cal_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    eff_cal_map = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
            except Exception:
                eff_cal_map = {}

    eff_summaries: dict[str, Mapping[str, Any]] = dict(summaries or {})
    active_universe_doc: list[str] = []
    if not eff_summaries and data_root is not None:
        for rel in ("hl_mm_paper_queue/summary.json", "hl_mm_testnet/summary.json"):
            sp = data_root / rel
            if not sp.is_file():
                continue
            try:
                sdoc = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(sdoc, dict):
                    if isinstance(sdoc.get("active_universe"), list):
                        active_universe_doc = [str(x).strip() for x in sdoc["active_universe"] if str(x or "").strip()]
                    if isinstance(sdoc.get("summaries"), dict):
                        eff_summaries = {str(k): v for k, v in sdoc["summaries"].items() if isinstance(v, dict)}
                    if eff_summaries or active_universe_doc:
                        break
            except Exception:
                continue

    def _is_eligible(coin_name: str) -> bool:
        c = str(coin_name or "").strip()
        if not c:
            return False
        gm = growth_mode_by_coin.get(c) if growth_mode_by_coin is not None else None
        if hip3_growth_only and maker_fee_bps > 0.0:
            return is_hip3_growth_market(c, growth_mode=gm)
        if hip3_growth_mode and ":" in c:
            return is_hip3_growth_market(c, growth_mode=gm)
        return True

    max_age_min = max(0.0, float(max_calibration_age_hours) * 60.0)
    fresh_candidates: list[tuple[float, float, str]] = []
    for c_cal, cm in eff_cal_map.items():
        if not isinstance(cm, dict) or cm.get("calibration_ok") is not True:
            continue
        c_str = str(c_cal).strip()
        if not c_str:
            continue
        if hip3_growth_only and maker_fee_bps > 0.0 and not _is_eligible(c_str):
            continue
        if hip3_growth_mode and not hip3_growth_only and not is_hip3_growth_market(
            c_str, growth_mode=(growth_mode_by_coin.get(c_str) if growth_mode_by_coin else None)
        ):
            # When hip3_growth_mode=True (e.g. _prioritize_calibrated_coins), keep HIP-3 growth eligible coins.
            if ":" in c_str or hip3_growth_mode:
                continue
        cal_obs_ms_c = int(cm.get("observed_at_ms") or cm.get("calibrated_at_ms") or 0)
        raw_age = cm.get("calibration_age_min")
        if raw_age is not None:
            age_min_c = float(raw_age)
        elif cal_obs_ms_c > 0 and eff_now >= cal_obs_ms_c:
            age_min_c = (eff_now - cal_obs_ms_c) / 60_000.0
        else:
            continue
        if max_age_min > 0.0 and age_min_c > max_age_min:
            continue
        r2_v = float(cm.get("r2_fit") if cm.get("r2_fit") is not None else 0.0)
        min_sp_v = float(cm.get("implied_min_half_spread_bps") or 0.0)
        fresh_candidates.append((-r2_v, min_sp_v, c_str))
    fresh_candidates.sort()
    fresh_calibrated_coins = tuple(c for _, _, c in fresh_candidates)
    fresh_set = set(fresh_calibrated_coins)

    active_paper_list: list[str] = []
    seen_active: set[str] = set()
    for c in active_universe_doc:
        if c not in seen_active:
            seen_active.add(c)
            active_paper_list.append(c)
    for c_k, s_row in eff_summaries.items():
        c_name = str(s_row.get("coin") or c_k).strip()
        if not c_name or c_name in seen_active:
            continue
        hr = str(s_row.get("halt_reason") or "").strip()
        if hr == "dropped_from_universe_unwind" or hr.startswith("non_hip3_growth_fee_excluded:"):
            continue
        if active_universe_doc:
            try:
                inv_u = abs(float(s_row.get("inventory_usd") or 0.0))
            except (TypeError, ValueError):
                inv_u = 0.0
            if inv_u <= 1e-6:
                continue
        seen_active.add(c_name)
        active_paper_list.append(c_name)

    base_coins = tuple(str(c).strip() for c in (requested_coins if requested_coins is not None else discovered_coins) if str(c).strip())
    eff_coins = base_coins
    used_fresh_fallback = False
    if allow_fresh_fallback and require_fresh_calibration and fresh_calibrated_coins:
        if not any(c in fresh_set for c in eff_coins):
            eff_coins = tuple(fresh_calibrated_coins[: max(1, min(4, int(max_coins)))])
            used_fresh_fallback = True

    candidates: list[str] = []
    seen_cand: set[str] = set()
    for c in (*eff_coins, *active_paper_list, *fresh_calibrated_coins, *discovered_coins):
        c_s = str(c or "").strip()
        if not c_s or c_s in seen_cand:
            continue
        seen_cand.add(c_s)
        candidates.append(c_s)

    out = {
        "observed_at_ms": eff_now,
        "active_coins": tuple(eff_coins),
        "fresh_calibrated_coins": fresh_calibrated_coins,
        "active_paper_coins": tuple(active_paper_list),
        "candidate_coins": tuple(candidates),
        "used_fresh_fallback": used_fresh_fallback,
        "hip3_growth_mode": bool(hip3_growth_mode),
        "hip3_growth_only": bool(hip3_growth_only),
        "require_fresh_calibration": bool(require_fresh_calibration),
    }
    target_path = universe_path or ((data_root / "hl_mm_universe.json") if data_root is not None else None)
    if persist and target_path is not None:
        serializable = {
            **out,
            "active_coins": list(eff_coins),
            "fresh_calibrated_coins": list(fresh_calibrated_coins),
            "active_paper_coins": list(active_paper_list),
            "candidate_coins": list(candidates),
        }
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_u = target_path.with_suffix(target_path.suffix + ".tmp")
            tmp_u.write_text(json.dumps(serializable, indent=2, sort_keys=True), encoding="utf-8")
            tmp_u.replace(target_path)
        except Exception:
            pass
    return out


def run_mm_paper_queue_tick(
    data_root: Path,
    *,
    client: httpx.Client | None = None,
    coins: tuple[str, ...] | None = None,
    snapshots: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None = None,
    params: ASParams | None = None,
    starting_capital_usd: float = 10_000.0,
    now_ms: int | None = None,
    out_subdir: str = "hl_mm_testnet",
    info_url: str = "https://api.hyperliquid.xyz/info",
    strict_adverse_fills: bool = True,
    cex_mids: dict[str, float] | None = None,
    liq_cascade_biases: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    max_calibration_age_hours: float = 6.0,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    quote_refresh_ms: float | None = None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
    h6_stress_biases: Mapping[str, float] | None = None,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
) -> dict[str, Any]:
    """Run one passive Avellaneda-Stoikov paper MM queue tick and persist ``<out_subdir>/summary.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    if params is None:
        params = (
            ASParams.retargeted_hip3_growth(hip3_growth_only=True)
            if (coins is None and snapshots is None)
            else ASParams()
        )

    prev_doc: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_doc = loaded
        except Exception:
            prev_doc = {}

    cal_map: dict[str, dict[str, Any]] = {}
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_loaded, dict):
                cal_map = cal_loaded
        except Exception:
            cal_map = {}

    tkan_map, tkan_warmup_map = load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json")
    )
    if tkan_forecasters:
        for tm_coin, fc_obj in tkan_forecasters.items():
            if fc_obj is not None and fc_obj.is_fitted:
                tkan_map[str(tm_coin)] = fc_obj
    persisted_monitors = load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    monitors_to_save: dict[str, RollingAlphaDecayMonitor] = {}

    summaries: dict[str, dict[str, Any]] = dict(prev_doc.get("summaries") or {})
    prev_obs_ms = int(prev_doc.get("observed_at_ms") or 0)
    horizon_s = max(3.0, float(params.horizon_sec))
    own_client = client is None and snapshots is None
    http_client = client or (httpx.Client(timeout=15.0) if own_client else None)
    tick_pnl_total = 0.0
    tick_fill_samples: list[tuple[str, int, float, float]] = []
    try:
        if coins is not None:
            base_coins = tuple(coins)
        elif snapshots is not None:
            base_coins = tuple(snapshots.keys())
        else:
            if params.hip3_growth_mode and params.maker_fee_bps > 0.0:
                eff_sp_floor = max(2.5, float(params.min_book_spread_bps))
                tkan_ic_map = {
                    c: float(s.get("tkan_alpha_ic") or 0.0)
                    for c, s in summaries.items()
                    if isinstance(s, dict) and s.get("tkan_alpha_ic") is not None
                }
                as_min_map = {
                    c: float(cm.get("implied_min_half_spread_bps") or 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and cm.get("calibration_ok")
                }
                r2_fit_map = {
                    c: float(cm.get("r2_fit") if cm.get("r2_fit") is not None else 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
                }
                base_coins = discover_mm_target_coins(
                    http_client,
                    include_hip3_growth=True,
                    include_mid_liq_alts=False,
                    min_book_spread_bps=eff_sp_floor,
                    hip3_min_book_spread_bps=eff_sp_floor,
                    tkan_ic_by_coin=tkan_ic_map or None,
                    as_min_half_spread_by_coin=as_min_map or None,
                    r2_fit_by_coin=r2_fit_map or None,
                    min_r2_ok=0.5,
                )
            else:
                r2_fit_map = {
                    c: float(cm.get("r2_fit") if cm.get("r2_fit") is not None else 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
                }
                base_coins = discover_mm_target_coins(
                    http_client,
                    r2_fit_by_coin=r2_fit_map or None,
                    min_r2_ok=0.5,
                )
        uni = resolve_mm_universe(
            data_root=data_root,
            requested_coins=base_coins if coins is not None else None,
            discovered_coins=base_coins if coins is None else (),
            cal_map=cal_map,
            summaries=summaries,
            hip3_growth_mode=params.hip3_growth_mode,
            hip3_growth_only=params.hip3_growth_only,
            maker_fee_bps=params.maker_fee_bps,
            require_fresh_calibration=params.require_fresh_calibration,
            max_calibration_age_hours=max_calibration_age_hours,
            growth_mode_by_coin=growth_mode_by_coin,
            now_ms=ts_ms,
            allow_fresh_fallback=(snapshots is None),
            persist=True,
        )
        eff_coins = tuple(uni["active_coins"])
        held_dropped = tuple(
            c
            for c, s in summaries.items()
            if c not in eff_coins
            and isinstance(s, dict)
            and abs(float(s.get("inventory_usd") or 0.0)) > 1e-6
        )
        dropped_set = set(held_dropped)
        eval_coins = eff_coins + held_dropped
        for coin in eval_coins:
            is_dropped = coin in dropped_set
            coin_live_gm = growth_mode_by_coin.get(coin) if growth_mode_by_coin is not None else None
            coin_hip3_growth = bool(
                params.hip3_growth_mode and is_hip3_growth_market(coin, growth_mode=coin_live_gm)
            )
            coin_dfs = (
                float(deployer_fee_scale_by_coin[coin])
                if (deployer_fee_scale_by_coin is not None and coin in deployer_fee_scale_by_coin)
                else params.deployer_fee_scale
            )
            coin_params = (
                params
                if (coin_hip3_growth == params.hip3_growth_mode and coin_dfs == params.deployer_fee_scale)
                else replace(params, hip3_growth_mode=coin_hip3_growth, deployer_fee_scale=coin_dfs)
            )
            eff_maker_fee = coin_params.effective_maker_fee_bps()
            eff_fee_floor = eff_maker_fee + coin_params.min_edge_bps
            base_min_half = (
                eff_fee_floor
                if (coin_hip3_growth and eff_fee_floor <= coin_params.min_half_spread_bps)
                else max(coin_params.min_half_spread_bps, eff_fee_floor)
            )
            if snapshots is not None:
                if coin not in snapshots:
                    continue
                bids, asks = snapshots[coin]
            else:
                assert http_client is not None
                resp = http_client.post(info_url, json={"type": "l2Book", "coin": coin})
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    continue
                levels = resp.json().get("levels") or [[], []]
                bids = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[0] or [])[:5] if float(lv.get("px", 0)) > 0]
                asks = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[1] or [])[:5] if float(lv.get("px", 0)) > 0]
            if not bids or not asks:
                continue
            best_bid, best_ask = bids[0][0], asks[0][0]
            mid = 0.5 * (best_bid + best_ask)
            if mid <= 0.0:
                continue
            book_half_sp_bps = (best_ask - best_bid) / mid * 1e4 * 0.5
            cal_coin = cal_map.get(coin) if isinstance(cal_map.get(coin), dict) else None
            cal_ok = bool(cal_coin and cal_coin.get("calibration_ok"))
            cal_min_half = float(cal_coin.get("implied_min_half_spread_bps") or 0.0) if cal_ok else 0.0
            raw_cal_adv = float((cal_coin or {}).get("adverse_term_bps") or 0.0)
            cal_adverse_cap = raw_cal_adv if (cal_ok or (cal_coin is not None and raw_cal_adv > 0.0)) else 1.0
            cal_obs_ms = int((cal_coin or {}).get("observed_at_ms") or 0)
            if cal_coin is not None and cal_obs_ms > 0 and ts_ms >= cal_obs_ms:
                cal_age_min: float | None = round((ts_ms - cal_obs_ms) / 60_000.0, 2)
                cal_stale = bool(cal_age_min > max_calibration_age_hours * 60.0)
            else:
                cal_age_min = None
                cal_stale = bool(cal_coin is not None)
            prev_s = dict(summaries.get(coin) or {})

            # 1. CEX Lead-Lag estimator (persisted rolling basis across ticks)
            raw_cex_mid = (cex_mids or {}).get(coin)
            lead_active = raw_cex_mid is not None and math.isfinite(float(raw_cex_mid)) and float(raw_cex_mid) > 0.0
            prev_basis_bps = prev_s.get("lead_basis_bps")
            prev_basis_ms = int(prev_s.get("lead_basis_updated_ms") or 0)
            if lead_active:
                lead_est = LeadLagEstimator()
                if prev_basis_bps is not None:
                    lead_est._basis_bps = float(prev_basis_bps)
                    lead_est._last_update_ms = prev_basis_ms if prev_basis_ms > 0 else ts_ms
                lead_est.update_cex(ts_ms, float(raw_cex_mid))
                lead_impulse_bps = lead_est.impulse_bps(ts_ms, mid)
                new_lead_basis_bps: float | None = lead_est._basis_bps
            else:
                lead_impulse_bps = 0.0
                new_lead_basis_bps = float(prev_basis_bps) if prev_basis_bps is not None else None
            lead_pulled = bool(lead_active and params.lead_pull_bps > 0 and abs(lead_impulse_bps) >= params.lead_pull_bps)

            prev_fills_for_widen = int(prev_s.get("fills_count") or 0)
            prev_mk_for_widen = float(prev_s.get("ewma_markout_bps") if prev_s.get("ewma_markout_bps") is not None else (prev_s.get("vw_markout_5s_bps") or 0.0))
            online_adverse_widen_bps = (
                min(25.0, abs(prev_mk_for_widen) * min(1.0, (prev_fills_for_widen - 5) / 20.0))
                if (prev_fills_for_widen >= 6 and prev_mk_for_widen < 0.0)
                else 0.0
            )
            cal_recorded_fee = (
                float(cal_coin.get("maker_fee_bps"))
                if (cal_coin is not None and cal_coin.get("maker_fee_bps") is not None)
                else float(coin_params.maker_fee_bps)
            )
            eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - eff_maker_fee)) if cal_ok else 0.0
            eff_min_edge = (
                min(float(coin_params.min_edge_bps), 0.25)
                if (coin_hip3_growth and coin_params.fee_scale_min_book_spread)
                else float(coin_params.min_edge_bps)
            )
            min_required_half = max(base_min_half, eff_cal_min + eff_min_edge) if cal_ok else base_min_half
            eff_cal_floor = min_required_half if cal_ok else 0.0
            depth_tox_bps = interpolate_depth_toxicity_bps(min_required_half, (cal_coin or {}).get("toxicity_by_depth_bps"))
            tox_floor_bps = (eff_maker_fee + depth_tox_bps) if depth_tox_bps > 0.0 else 0.0
            half_sp_bps = max(min_required_half, book_half_sp_bps, tox_floor_bps) + online_adverse_widen_bps
            coin_liq_bias = float((liq_cascade_biases or {}).get(coin) or 0.0)
            bid_sz1 = float(bids[0][1])
            ask_sz1 = float(asks[0][1])
            denom_sz1 = max(bid_sz1 + ask_sz1, 1e-12)
            micro_px = (best_bid * ask_sz1 + best_ask * bid_sz1) / denom_sz1
            bid_sum5 = sum(float(lv[1]) for lv in bids[:5])
            ask_sum5 = sum(float(lv[1]) for lv in asks[:5])
            imb5 = (bid_sum5 - ask_sum5) / max(bid_sum5 + ask_sum5, 1e-12)
            l2_snap = L2BookSnapshot(
                coin=coin,
                observed_ms=ts_ms,
                best_bid=best_bid,
                best_ask=best_ask,
                bid_sz1=bid_sz1,
                ask_sz1=ask_sz1,
                imbalance5=imb5,
                mid_px=mid,
                microprice=micro_px,
                book_spread_bps=book_half_sp_bps * 2.0,
            )
            prev_inv_usd = float(prev_s.get("inventory_usd") or 0.0)
            coin_prev_obs_ms = int(prev_s.get("observed_at_ms") or prev_obs_ms)
            prev_tkan_state_raw = prev_s.get("tkan_state")
            tkan_state_last_ms = (
                int(prev_tkan_state_raw.get("last_tick_ms") or 0)
                if isinstance(prev_tkan_state_raw, dict)
                else 0
            )
            tkan_prev_obs_ms = int(prev_s.get("tkan_observed_at_ms") or tkan_state_last_ms or coin_prev_obs_ms)
            tkan_gap_ms = (ts_ms - tkan_prev_obs_ms) if (tkan_prev_obs_ms > 0 and ts_ms > tkan_prev_obs_ms) else 0
            tkan_fc = tkan_map.get(coin)
            tkan_mon = alpha_decay_monitors.get(coin) if alpha_decay_monitors else None
            tkan_tilt_bps = 0.0
            tkan_alpha_ic = 0.0
            tkan_confidence_scale = 1.0
            tkan_decayed = False
            tkan_warmup_pct = 0.0
            tkan_state_out: dict[str, Any] | None = None
            raw_hist_inf = prev_s.get("tkan_inference_latencies_us")
            hist_inf_us = [
                float(x)
                for x in (raw_hist_inf if isinstance(raw_hist_inf, list) else [])
                if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0
            ]
            if not is_dropped and tkan_fc is not None and tkan_fc.is_fitted:
                eng = OnlineTKANEngine(tkan_fc, tkan_mon)
                prev_tkan_state = prev_s.get("tkan_state")
                if isinstance(prev_tkan_state, dict):
                    if tkan_mon is not None:
                        eng.load_state_dict({k: v for k, v in prev_tkan_state.items() if k != "monitor"})
                    else:
                        eng.load_state_dict(prev_tkan_state)
                if tkan_mon is None and coin in persisted_monitors and not eng.state_reset_for_new_model:
                    p_mon = persisted_monitors[coin]
                    p_mon_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
                    p_mon_compatible = not (p_mon_hash and eng.model_hash and p_mon_hash != eng.model_hash)
                    if p_mon_compatible and len(p_mon._pairs) > len(eng.monitor._pairs):
                        if eng.model_hash:
                            p_mon.model_hash = eng.model_hash
                        eng.monitor = p_mon
                        eng._last_decay_snap = p_mon.snapshot()
                warmup_pairs = tkan_warmup_map.get(coin)
                if warmup_pairs and len(eng.monitor._pairs) < eng.monitor.min_samples:
                    for p_val, r_val in warmup_pairs:
                        eng.monitor.update(p_val, r_val)
                    eng._last_decay_snap = eng.monitor.snapshot()
                if eng.model_hash:
                    eng.monitor.model_hash = eng.model_hash
                if tkan_gap_ms > eng.max_horizon_ms:
                    # Sparse snapshot (e.g. 15m paper tick): skip +5s inference/decay update to avoid horizon mismatch.
                    eng._pending.clear()
                    eng._lag_buf.clear()
                    eng._last_lag_bucket = -1
                    eng._last_tick_ms = ts_ms
                    d_snap = eng.monitor.snapshot()
                    tkan_tilt_bps = 0.0
                    tkan_alpha_ic = float(d_snap.rolling_ic)
                    tkan_confidence_scale = float(d_snap.confidence_scale)
                    tkan_decayed = bool(d_snap.decayed)
                    tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
                    tkan_state_out = eng.to_dict()
                else:
                    t_inf0_ns = time.perf_counter_ns()
                    tkan_tilt_bps, d_snap = eng.on_tick(l2_snap, ts_ms=ts_ms, mid_px=mid)
                    hist_inf_us.append(round(max(0.01, (time.perf_counter_ns() - t_inf0_ns) / 1_000.0), 3))
                    hist_inf_us = hist_inf_us[-64:]
                    tkan_alpha_ic = float(d_snap.rolling_ic)
                    tkan_confidence_scale = float(d_snap.confidence_scale)
                    tkan_decayed = bool(d_snap.decayed)
                    tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
                    tkan_state_out = eng.to_dict()
                monitors_to_save[coin] = eng.monitor
            elif tkan_mon is not None:
                d_snap = tkan_mon.snapshot()
                tkan_alpha_ic = float(d_snap.rolling_ic)
                tkan_confidence_scale = float(d_snap.confidence_scale)
                tkan_decayed = bool(d_snap.decayed)
                tkan_warmup_pct = round(min(100.0, len(tkan_mon._pairs) / max(1, tkan_mon.min_samples) * 100.0), 1)
                monitors_to_save[coin] = tkan_mon

            raw_fund_apr = (funding_apr_by_coin or {}).get(coin, 0.0)
            try:
                coin_funding_apr = float(raw_fund_apr) if raw_fund_apr is not None else 0.0
            except (TypeError, ValueError):
                coin_funding_apr = 0.0
            if not math.isfinite(coin_funding_apr):
                coin_funding_apr = 0.0
            coin_funding_1h_bps = coin_funding_apr * (100.0 / 8760.0)
            coin_funding_overlay_bps = compute_funding_settlement_overlay_bps(
                ts_ms,
                coin_funding_apr,
                apr_threshold=coin_params.funding_overlay_apr_threshold,
                skew_bps=coin_params.funding_overlay_skew_bps,
            )

            ref_med_half_bps = (
                0.5 * float(prev_s.get("median_book_spread_bps") or 0.0)
                if float(prev_s.get("median_book_spread_bps") or 0.0) > 0.0
                else book_half_sp_bps
            )
            eff_max_quote_half = coin_params.effective_max_quoting_half_spread_bps(ref_med_half_bps)

            (
                adv_should_pause,
                next_adv_pause_since_ms,
                eff_prev_ewma_mk,
                adv_tox_mult,
                adv_size_scale,
                next_adv_recovery_until,
            ) = _resolve_adverse_markout_pause_state(
                prev_s=prev_s,
                ts_ms=ts_ms,
                prev_fills=prev_fills_for_widen,
                prev_mk=prev_mk_for_widen,
                tkan_alpha_ic=tkan_alpha_ic,
                coin_params=coin_params,
            )
            cal_sigma_tau = float((cal_coin or {}).get("empirical_sigma_tau_bps") or coin_params.default_sigma_bps)
            prev_mid_vol = float(prev_s.get("last_mid_px") or mid)
            raw_dt_ms_vol = (ts_ms - coin_prev_obs_ms) if (coin_prev_obs_ms > 0 and ts_ms > coin_prev_obs_ms) else 0
            prev_ewma_sig_1s = float(prev_s.get("ewma_sigma_1s_bps") or (cal_sigma_tau / math.sqrt(horizon_s)))
            if raw_dt_ms_vol > 0 and prev_mid_vol > 0.0:
                vol_dt_s = max(0.25, min(3600.0, raw_dt_ms_vol / 1000.0))
                inst_sig_1s = abs((mid - prev_mid_vol) / prev_mid_vol * 1e4) / math.sqrt(vol_dt_s)
                new_ewma_sig_1s = 0.75 * prev_ewma_sig_1s + 0.25 * min(50.0, inst_sig_1s)
            else:
                new_ewma_sig_1s = prev_ewma_sig_1s
            coin_sigma_tau = max(cal_sigma_tau, new_ewma_sig_1s * math.sqrt(horizon_s))
            sess_vol_mult, sess_vol_pause = _resolve_session_vol_throttle(
                ts_ms,
                coin_sigma_tau,
                coin_params,
                baseline_sigma_tau_bps=cal_sigma_tau,
                coin=coin,
            )
            eff_tox_mult = max(1.0, adv_tox_mult)
            if adv_size_scale < 0.999:
                eff_order_usd = max(coin_params.min_order_usd, round(coin_params.base_order_usd * adv_size_scale, 2))
                coin_params = replace(coin_params, base_order_usd=eff_order_usd)

            coin_h6_bias = float((h6_stress_biases or {}).get(coin) or 0.0)
            dec = compute_as_quotes(
                l2_snap,
                AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
                inventory_sz=prev_inv_usd / mid,
                sigma_tau_bps=coin_sigma_tau,
                params=coin_params,
                toxicity_mult=eff_tox_mult,
                lead_impulse_bps=lead_impulse_bps,
                funding_overlay_bps=coin_funding_overlay_bps,
                funding_rate_1h_bps=coin_funding_1h_bps,
                rolling_markout_5s_bps=eff_prev_ewma_mk if prev_s.get("ewma_markout_bps") is not None else None,
                tkan_tilt_bps=tkan_tilt_bps,
                tkan_decayed=tkan_decayed,
                liq_cascade_bias=coin_liq_bias,
                depth_toxicity_bps=depth_tox_bps,
                calibrated_min_half_spread_bps=eff_cal_floor,
                rolling_median_half_spread_bps=ref_med_half_bps,
                session_vol_mult=sess_vol_mult,
                btc_dvol=btc_dvol,
                btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                h6_stress_bias=coin_h6_bias,
                ewma_sigma_1s_bps=new_ewma_sig_1s,
            )
            bid_quote_dist_bps = (
                max(0.0, (mid - dec.bid_px) / mid * 1e4) if (dec.bid_px is not None and mid > 0.0) else None
            )
            ask_quote_dist_bps = (
                max(0.0, (dec.ask_px - mid) / mid * 1e4) if (dec.ask_px is not None and mid > 0.0) else None
            )
            if bid_quote_dist_bps is not None and ask_quote_dist_bps is not None:
                quoted_half_sp_bps = 0.5 * (bid_quote_dist_bps + ask_quote_dist_bps)
            elif bid_quote_dist_bps is not None:
                quoted_half_sp_bps = bid_quote_dist_bps
            elif ask_quote_dist_bps is not None:
                quoted_half_sp_bps = ask_quote_dist_bps
            else:
                quoted_half_sp_bps = max(0.0, float(dec.half_spread_bps))
            floor_half_sp_bps = half_sp_bps
            if quoted_half_sp_bps > half_sp_bps:
                half_sp_bps = quoted_half_sp_bps

            non_hip3_excluded = bool(
                coin_params.hip3_growth_only
                and not coin_hip3_growth
                and coin_params.maker_fee_bps > 0.0
            )
            if non_hip3_excluded and abs(prev_inv_usd) > 1e-6:
                is_dropped = True

            pause_reason: str | None = None
            if is_dropped:
                pause_reason = "dropped_from_universe_unwind"
            elif coin_params.require_fresh_calibration and (cal_coin is None or cal_age_min is None):
                pause_reason = "missing_calibration"
            elif coin_params.require_fresh_calibration and cal_stale:
                pause_reason = f"stale_calibration:{cal_age_min:.1f}m>{max_calibration_age_hours * 60.0:.0f}m"
            elif coin_params.require_fresh_calibration and not cal_ok:
                pause_reason = "uncalibrated_kappa_fit"
            elif dec.halt_reason:
                pause_reason = dec.halt_reason
            elif sess_vol_pause is not None:
                pause_reason = sess_vol_pause
            elif eff_max_quote_half > 0.0 and floor_half_sp_bps > eff_max_quote_half:
                pause_reason = "wide_spread_adverse_pause"
            elif adv_should_pause:
                pause_reason = f"adverse_markout_pause:{prev_mk_for_widen:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"

            prev_mid = float(prev_s.get("last_mid_px") or mid)
            raw_dt_ms = (ts_ms - coin_prev_obs_ms) if (coin_prev_obs_ms > 0 and ts_ms > coin_prev_obs_ms) else 0
            coin_dt_s = max(5.0, raw_dt_ms / 1000.0) if raw_dt_ms > 0 else horizon_s
            arrival_window_s = (
                min(horizon_s, max(0.05, raw_dt_ms / 1000.0))
                if (raw_dt_ms > 0 and (raw_dt_ms / 1000.0) < horizon_s)
                else horizon_s
            )
            move_bps = ((mid - prev_mid) / prev_mid * 1e4) if prev_mid > 0.0 else 0.0
            scaled_move_bps = abs(move_bps) * math.sqrt(horizon_s / max(coin_dt_s, horizon_s))
            exposed_quote_dist_bps = half_sp_bps
            if move_bps < 0.0 and bid_quote_dist_bps is not None:
                exposed_quote_dist_bps = max(half_sp_bps, bid_quote_dist_bps)
            elif move_bps > 0.0 and ask_quote_dist_bps is not None:
                exposed_quote_dist_bps = max(half_sp_bps, ask_quote_dist_bps)
            prev_progress = float(prev_s.get("arrival_progress") or 0.0)
            new_progress = prev_progress
            lead_pulls_delta = 1 if lead_pulled else 0
            fill_half_sp_bps = max(half_sp_bps, eff_cal_floor) if eff_cal_floor > 0.0 else half_sp_bps
            if pause_reason is not None:
                fills_delta = 0
                adverse_fills_delta = 0
                non_adverse_fills_delta = 0
                adverse_cost_bps = 0.0
            elif strict_adverse_fills:
                # Lalor & Swishchuk (2026): directional sweeps (>= exposed_quote_dist_bps) hit ONLY the exposed
                # quote with p=1.0 (never a fake two-sided spread round-trip), while bounded intra-spread
                # oscillations earn non-adverse Poisson arrival fills governed by (A_non_adv, kappa_non_adv)
                # without any artificial >= 1 fill floor when arrival intensity is low.
                if scaled_move_bps >= exposed_quote_dist_bps:
                    if lead_pulled and (move_bps * lead_impulse_bps > 0.0):
                        fills_delta = 0
                        adverse_fills_delta = 0
                        non_adverse_fills_delta = 0
                        adverse_cost_bps = 0.0
                    else:
                        fills_delta = 1
                        adverse_fills_delta = 1
                        non_adverse_fills_delta = 0
                        fill_half_sp_bps = exposed_quote_dist_bps
                        adverse_cost_bps = min(50.0, max(scaled_move_bps, min(abs(move_bps), cal_adverse_cap)))
                else:
                    adverse_fills_delta = 0
                    a_na = float((cal_coin or {}).get("arrival_a_non_adverse_per_sec") or 0.0) if cal_ok else 0.0
                    k_na = float((cal_coin or {}).get("kappa_non_adverse_per_bp") or 0.0) if cal_ok else 0.0
                    prev_ewma_k = float(prev_s.get("ewma_kappa") or 0.0)
                    eff_a = a_na if (a_na > 0.0 and k_na > 0.0) else 0.08
                    if a_na > 0.0 and k_na > 0.0:
                        eff_k = (0.5 * k_na + 0.5 * prev_ewma_k) if prev_ewma_k > 0.0 else k_na
                    else:
                        eff_k = prev_ewma_k if prev_ewma_k > 0.0 else max(params.kappa, 0.05)
                    exp_arrivals = 2.0 * eff_a * math.exp(-eff_k * half_sp_bps) * arrival_window_s
                    tot_prog = prev_progress + exp_arrivals
                    max_tick_fills = 2 if (tot_prog >= 1.5 and scaled_move_bps <= 0.25 * half_sp_bps) else 1
                    fills_delta = min(max_tick_fills, int(math.floor(tot_prog)))
                    new_progress = max(0.0, min(1.0, tot_prog - fills_delta))
                    non_adverse_fills_delta = fills_delta
                    adverse_cost_bps = (
                        min(50.0, min(scaled_move_bps, cal_adverse_cap) * (scaled_move_bps / max(half_sp_bps, 1e-6)))
                        if abs(move_bps) > 0.0
                        else 0.0
                    )
            else:
                fills_delta = 2 if scaled_move_bps >= half_sp_bps * 0.5 else 1
                adverse_fills_delta = 1 if scaled_move_bps >= exposed_quote_dist_bps else 0
                non_adverse_fills_delta = max(0, fills_delta - adverse_fills_delta)
                adverse_cost_bps = (
                    min(50.0, max(min(scaled_move_bps, cal_adverse_cap), scaled_move_bps * 0.5))
                    if abs(move_bps) > 0.0
                    else 0.0
                )
            if (
                (dec.bid_px is None and dec.ask_px is None)
                or (move_bps < 0.0 and dec.bid_px is None)
                or (move_bps > 0.0 and dec.ask_px is None)
            ):
                fills_delta = 0
                adverse_fills_delta = 0
                non_adverse_fills_delta = 0
                adverse_cost_bps = 0.0
            elif (dec.bid_px is None or dec.ask_px is None) and fills_delta > 1:
                fills_delta = 1
                non_adverse_fills_delta = max(0, fills_delta - adverse_fills_delta)
            realized_markout_bps = fill_half_sp_bps - eff_maker_fee - adverse_cost_bps
            inv_mtm_pnl = prev_inv_usd * (move_bps / 1e4)
            prev_fund_wm_q = max(int(prev_s.get("last_funding_accrual_ms") or 0), coin_prev_obs_ms)
            settled_h = (
                settled_hours_between(prev_fund_wm_q, ts_ms, cap_hours=24.0)
                if (prev_fund_wm_q > 0 and ts_ms > prev_fund_wm_q)
                else 0.0
            )
            next_fund_wm_q = max(prev_fund_wm_q, ts_ms)
            funding_pnl = (
                -prev_inv_usd * (coin_funding_1h_bps * 1e-4) * settled_h
                if (abs(prev_inv_usd) > 1e-6 and settled_h > 0.0 and coin_funding_1h_bps != 0.0)
                else 0.0
            )
            if is_dropped:
                unwind_notional = abs(prev_inv_usd)
                unwind_fee_bps = 0.90 if coin_hip3_growth else 4.50
                spread_cap_delta = -unwind_notional * (book_half_sp_bps / 1e4)
                adv_sel_delta = 0.0
                maker_fee_delta = -unwind_notional * (unwind_fee_bps / 1e4)
                new_inv_usd = 0.0
                tick_coin_pnl = inv_mtm_pnl + spread_cap_delta + maker_fee_delta + funding_pnl
            else:
                _, _, dvol_inv_scale_q, _ = evaluate_dvol_mm_guard(btc_dvol, btc_dvol_24h_ratio, coin=coin)
                if (
                    coin_params.asset_vol_warn_sigma_1s_bps > 0.0
                    and not is_crypto_dvol_sensitive_coin(coin)
                    and new_ewma_sig_1s > coin_params.asset_vol_warn_sigma_1s_bps
                ):
                    dvol_inv_scale_q = min(dvol_inv_scale_q, 0.25)
                eff_max_inv_q = coin_params.max_inventory_usd * dvol_inv_scale_q
                bid_q_usd = (
                    (float(dec.bid_sz) * float(dec.bid_px))
                    if (dec.bid_px is not None and dec.bid_sz > 0.0)
                    else 0.0
                )
                ask_q_usd = (
                    (float(dec.ask_sz) * float(dec.ask_px))
                    if (dec.ask_px is not None and dec.ask_sz > 0.0)
                    else 0.0
                )
                if fills_delta == 0:
                    fill_ntl_total = 0.0
                    inv_delta = 0.0
                elif fills_delta == 2 and adverse_fills_delta == 0:
                    fill_ntl_total = (
                        (bid_q_usd + ask_q_usd)
                        if (bid_q_usd > 0.0 and ask_q_usd > 0.0)
                        else (2.0 * coin_params.base_order_usd)
                    )
                    inv_delta = (bid_q_usd - ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else 0.0
                elif move_bps > 0.0:
                    fill_ntl_total = ask_q_usd if ask_q_usd > 0.0 else coin_params.base_order_usd
                    inv_delta = -fill_ntl_total
                elif move_bps < 0.0:
                    fill_ntl_total = bid_q_usd if bid_q_usd > 0.0 else coin_params.base_order_usd
                    inv_delta = fill_ntl_total
                else:
                    if prev_inv_usd > 0.0 and ask_q_usd > 0.0:
                        inv_delta = -min(ask_q_usd, max(0.25 * prev_inv_usd, coin_params.min_order_usd), prev_inv_usd)
                        fill_ntl_total = abs(inv_delta)
                    elif prev_inv_usd < 0.0 and bid_q_usd > 0.0:
                        inv_delta = min(bid_q_usd, max(0.25 * (-prev_inv_usd), coin_params.min_order_usd), -prev_inv_usd)
                        fill_ntl_total = abs(inv_delta)
                    elif dec.bid_px is not None and dec.ask_px is not None:
                        fill_ntl_total = min(bid_q_usd, ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else coin_params.base_order_usd
                        inv_delta = 0.0
                    else:
                        fill_ntl_total = 0.0
                        inv_delta = 0.0
                        fills_delta = 0
                        non_adverse_fills_delta = 0
                spread_cap_delta = fill_ntl_total * (fill_half_sp_bps / 1e4)
                adv_sel_delta = -fill_ntl_total * (adverse_cost_bps / 1e4)
                maker_fee_delta = -fill_ntl_total * (eff_maker_fee / 1e4)
                cand_inv_usd = prev_inv_usd + inv_delta
                if eff_max_inv_q > 0.0:
                    # Respect reduced DVOL inventory cap without silently teleporting pre-existing excess inventory.
                    cap_pos = max(eff_max_inv_q, prev_inv_usd) if prev_inv_usd > eff_max_inv_q else eff_max_inv_q
                    cap_neg = min(-eff_max_inv_q, prev_inv_usd) if prev_inv_usd < -eff_max_inv_q else -eff_max_inv_q
                    new_inv_usd = max(cap_neg, min(cap_pos, cand_inv_usd))
                else:
                    new_inv_usd = prev_inv_usd
                tick_coin_pnl = (
                    fill_ntl_total * (realized_markout_bps / 1e4)
                    + inv_mtm_pnl
                    + funding_pnl
                )
            tick_pnl_total += tick_coin_pnl
            prev_fills = int(prev_s.get("fills_count") or 0)
            prev_adv_fills = int(prev_s.get("adverse_fills_count") or 0)
            prev_non_adv_fills = int(prev_s.get("non_adverse_fills_count") or 0)
            prev_mk = float(prev_s.get("vw_markout_5s_bps") or 0.0)
            new_fills = prev_fills + fills_delta
            new_mk = (
                ((prev_mk * prev_fills) + (realized_markout_bps * fills_delta)) / new_fills
                if (fills_delta > 0 and new_fills > 0)
                else prev_mk
            )
            # Multi-horizon markout curve (1s, 5s, 15s, 30s, 60s): 1s captures immediate spread,
            # longer horizons reflect sqrt(T/5s) toxicity decay unless non-adverse.
            prev_half_sp = float(prev_s.get("avg_half_spread_bps") or half_sp_bps)
            prev_fee = float(prev_s.get("maker_fee_bps") or eff_maker_fee)
            hist_adv_bps = max(0.0, prev_half_sp - prev_fee - prev_mk)
            markouts_collapsed = prev_fills > 0 and hist_adv_bps > 0.05 and (
                prev_s.get("vw_markout_1s_bps") is None
                or all(
                    abs(float(prev_s.get(k) if prev_s.get(k) is not None else prev_mk) - prev_mk) < 1e-6
                    for k in ("vw_markout_1s_bps", "vw_markout_15s_bps", "vw_markout_30s_bps", "vw_markout_60s_bps")
                )
            )
            base_1s = prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(1.0 / 5.0))
            base_15s = prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(15.0 / 5.0))
            base_30s = prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(30.0 / 5.0))
            base_60s = prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(60.0 / 5.0))

            mk_1s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(1.0 / 5.0))
            mk_15s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(15.0 / 5.0))
            mk_30s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(30.0 / 5.0))
            mk_60s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(60.0 / 5.0))

            def _upd_mk(key: str, cur_v: float, fallback_base: float | None = None) -> float:
                if markouts_collapsed and fallback_base is not None:
                    pv = fallback_base
                elif prev_s.get(key) is not None:
                    pv = float(prev_s.get(key))
                else:
                    pv = fallback_base if fallback_base is not None else prev_mk
                return round(((pv * prev_fills) + (cur_v * fills_delta)) / new_fills, 3) if (fills_delta > 0 and new_fills > 0) else round(pv, 3)

            prev_sc = float(prev_s.get("cum_spread_capture_usd") or 0.0)
            prev_mf = float(prev_s.get("cum_maker_fees_usd") or 0.0)
            prev_as = float(prev_s.get("cum_adverse_selection_usd") or 0.0)
            prev_im = float(prev_s.get("cum_inventory_mtm_usd") or 0.0)
            prev_fn = float(prev_s.get("cum_funding_usd") or 0.0)
            prev_net = float(prev_s.get("net_pnl_usd") or 0.0)
            if prev_fills > 0 and abs(prev_sc) < 1e-9 and abs(prev_mf) < 1e-9 and abs(prev_net) > 1e-6:
                hist_ntl = prev_fills * params.base_order_usd
                prev_sc = hist_ntl * (prev_half_sp / 1e4)
                prev_mf = -hist_ntl * (prev_fee / 1e4)
                prev_as = -hist_ntl * (hist_adv_bps / 1e4)
                prev_im = prev_net - (prev_sc + prev_mf + prev_as) - prev_fn

            prev_bid_q = int(prev_s.get("bid_quotes_count") or 0) + (1 if dec.bid_px is not None else 0)
            prev_ask_q = int(prev_s.get("ask_quotes_count") or 0) + (1 if dec.ask_px is not None else 0)
            bid_fill_d = fills_delta if (fills_delta > 0 and (move_bps <= 0.0 or fills_delta == 2)) else 0
            ask_fill_d = fills_delta if (fills_delta > 0 and (move_bps > 0.0 or fills_delta == 2)) else 0
            if fills_delta == 2:
                bid_fill_d = 1
                ask_fill_d = 1
            new_bid_fills = int(prev_s.get("bid_fills_count") or 0) + bid_fill_d
            new_ask_fills = int(prev_s.get("ask_fills_count") or 0) + ask_fill_d
            prev_saved = float(prev_s.get("lead_pull_saved_bps") or 0.0)
            prev_pulls = int(prev_s.get("lead_pulls_count") or 0)
            new_pulls = prev_pulls + lead_pulls_delta
            if lead_pulls_delta > 0:
                saved_this = max(0.0, abs(lead_impulse_bps) - half_sp_bps)
                new_saved_bps = round(((prev_saved * prev_pulls) + saved_this) / max(new_pulls, 1), 3)
            else:
                new_saved_bps = round(prev_saved, 3)
            alpha_ewma = 0.20
            base_ewma_mk = (
                eff_prev_ewma_mk
                if (prev_s.get("ewma_markout_bps") is not None or eff_prev_ewma_mk != prev_mk_for_widen)
                else prev_mk
            )
            new_ewma_mk = (
                ((1.0 - alpha_ewma) * base_ewma_mk + alpha_ewma * realized_markout_bps)
                if fills_delta > 0
                else base_ewma_mk
            )
            cal_k = float((cal_coin or {}).get("kappa_per_bp") or params.kappa)
            base_ewma_k = float(prev_s.get("ewma_kappa")) if prev_s.get("ewma_kappa") is not None else cal_k
            if fills_delta > 0:
                obs_k = min(2.5, max(0.05, 1.0 / max(half_sp_bps + (adverse_cost_bps if adverse_fills_delta > 0 else 0.0), 0.5)))
                new_ewma_k = min(2.5, max(0.05, (1.0 - alpha_ewma) * base_ewma_k + alpha_ewma * obs_k))
            else:
                obs_k = min(2.5, max(0.05, 1.0 / max(book_half_sp_bps * 2.0, 1.0)))
                new_ewma_k = min(2.5, max(0.05, (1.0 - 0.05) * base_ewma_k + 0.05 * obs_k))

            # Measured quote lifetime tracking: elapsed ms between quote placement and cancel/fill/requote.
            raw_hist_lt = prev_s.get("quote_lifetimes_ms")
            hist_lifetimes = [
                float(x)
                for x in (raw_hist_lt if isinstance(raw_hist_lt, list) else [])
                if isinstance(x, (int, float)) and math.isfinite(float(x)) and 0.0 < float(x) <= 86_400_000.0
            ]
            prev_bid_px_lt = prev_s.get("last_bid_px")
            prev_ask_px_lt = prev_s.get("last_ask_px")
            had_resting_q = (prev_bid_px_lt is not None) or (prev_ask_px_lt is not None)
            prev_placed_raw = prev_s.get("quote_placed_ms") if prev_s.get("quote_placed_ms") is not None else prev_s.get("observed_at_ms")
            try:
                prev_placed_ms = int(prev_placed_raw) if prev_placed_raw is not None else 0
            except (TypeError, ValueError):
                prev_placed_ms = 0
            bid_requoted = (
                (prev_bid_px_lt is None) != (dec.bid_px is None)
                or (
                    prev_bid_px_lt is not None
                    and dec.bid_px is not None
                    and mid > 0.0
                    and (abs(float(dec.bid_px) - float(prev_bid_px_lt)) / mid) * 10_000.0 >= float(coin_params.requote_threshold_bps)
                )
            )
            ask_requoted = (
                (prev_ask_px_lt is None) != (dec.ask_px is None)
                or (
                    prev_ask_px_lt is not None
                    and dec.ask_px is not None
                    and mid > 0.0
                    and (abs(float(dec.ask_px) - float(prev_ask_px_lt)) / mid) * 10_000.0 >= float(coin_params.requote_threshold_bps)
                )
            )
            quote_lifecycle_event = bool(
                had_resting_q
                and (fills_delta > 0 or pause_reason is not None or lead_pulled or is_dropped or bid_requoted or ask_requoted)
            )
            eff_max_age_ms = (
                min(2.0, float(coin_params.max_quote_age_sec)) * 1000.0
                if coin_params.max_quote_age_sec > 0.0
                else horizon_s * 1000.0
            )
            eff_q_refresh_ms = (
                min(float(quote_refresh_ms), eff_max_age_ms)
                if (quote_refresh_ms is not None and math.isfinite(quote_refresh_ms) and quote_refresh_ms > 0.0)
                else None
            )
            if eff_q_refresh_ms is not None:
                if had_resting_q and prev_placed_ms > 0 and ts_ms > prev_placed_ms:
                    tick_life_ms = min(float(ts_ms - prev_placed_ms), eff_q_refresh_ms, eff_max_age_ms)
                else:
                    tick_life_ms = min(eff_q_refresh_ms, eff_max_age_ms)
                hist_lifetimes.append(round(tick_life_ms, 1))
                next_quote_placed_ms: int | None = ts_ms if (pause_reason is None and not is_dropped and (dec.bid_px is not None or dec.ask_px is not None)) else None
            elif quote_lifecycle_event and prev_placed_ms > 0 and ts_ms > prev_placed_ms:
                tick_life_ms = min(float(ts_ms - prev_placed_ms), eff_max_age_ms)
                hist_lifetimes.append(round(tick_life_ms, 1))
                next_quote_placed_ms = ts_ms if (pause_reason is None and not is_dropped and (dec.bid_px is not None or dec.ask_px is not None)) else None
            elif had_resting_q and pause_reason is None and not is_dropped and prev_placed_ms > 0:
                next_quote_placed_ms = prev_placed_ms
            else:
                next_quote_placed_ms = ts_ms if (pause_reason is None and not is_dropped and (dec.bid_px is not None or dec.ask_px is not None)) else None
            hist_lifetimes = hist_lifetimes[-32:]
            quote_lifetime_p50_ms = (
                round(float(np.median(hist_lifetimes)), 1)
                if hist_lifetimes
                else round(min(max(50.0, float(coin_params.quote_refresh_ms)), eff_max_age_ms), 1)
            )

            ticks_total_c = int(prev_s.get("ticks_total") or 0) + 1
            ticks_active_c = int(prev_s.get("ticks_active") or 0) + (0 if pause_reason is not None else 1)
            uptime_pct_c = round((ticks_active_c / max(ticks_total_c, 1)) * 100.0, 1)
            tkan_loaded_c = bool(
                (tkan_fc is not None and tkan_fc.is_fitted)
                or tkan_state_out is not None
                or abs(tkan_alpha_ic) > 0.0
                or abs(tkan_tilt_bps) > 0.0
            )
            tkan_warmup_pct_c: float | None = tkan_warmup_pct
            if tkan_warmup_pct_c is None and isinstance(tkan_state_out, dict):
                mon = tkan_state_out.get("monitor") if isinstance(tkan_state_out.get("monitor"), dict) else None
                if mon is not None:
                    pairs_list = mon.get("pairs") if isinstance(mon.get("pairs"), list) else []
                    min_req = max(1, int(mon.get("min_samples") or 20))
                    tkan_warmup_pct_c = round(min(100.0, max(0.0, (len(pairs_list) / float(min_req)) * 100.0)), 1)
                elif tkan_state_out.get("n_updates") is not None or tkan_state_out.get("obs_count") is not None:
                    n_obs = float(tkan_state_out.get("n_updates") or tkan_state_out.get("obs_count") or 0.0)
                    min_req_f = max(1.0, float(tkan_state_out.get("min_samples") or 20.0))
                    tkan_warmup_pct_c = round(min(100.0, max(0.0, (n_obs / min_req_f) * 100.0)), 1)

            if fills_delta > 0:
                tick_fill_samples.append((coin, int(fills_delta), float(realized_markout_bps), float(mk_30s)))

            synth_key_q = "synthetic_vw_markout_60s_bps" if prev_s.get("synthetic_vw_markout_60s_bps") is not None else "vw_markout_60s_bps"
            synth_vw_60s = _upd_mk(synth_key_q, mk_60s, base_60s)
            new_pending_60s: list[tuple[str, float, float, float, int]] = []
            if not is_dropped and fills_delta > 0:
                prev_bid_px = float(prev_s.get("bid_px") or 0.0)
                prev_ask_px = float(prev_s.get("ask_px") or 0.0)
                if bid_fill_d > 0:
                    f_px_b = (
                        prev_bid_px
                        if prev_bid_px > 0.0
                        else (float(dec.bid_px) if dec.bid_px is not None else mid * (1.0 - fill_half_sp_bps / 1e4))
                    )
                    new_pending_60s.append(("bid", f_px_b, coin_params.base_order_usd * bid_fill_d, eff_maker_fee, int(bid_fill_d)))
                if ask_fill_d > 0:
                    f_px_a = (
                        prev_ask_px
                        if prev_ask_px > 0.0
                        else (float(dec.ask_px) if dec.ask_px is not None else mid * (1.0 + fill_half_sp_bps / 1e4))
                    )
                    new_pending_60s.append(("ask", f_px_a, coin_params.base_order_usd * ask_fill_d, eff_maker_fee, int(ask_fill_d)))
            mk60_fields = _resolve_and_record_pending_60s_markouts(
                prev_s,
                now_ms=ts_ms,
                mid_px=mid,
                new_fills=new_pending_60s,
                synthetic_vw_60s_bps=synth_vw_60s,
            )
            challengers_c = _update_model_challengers(
                prev_s,
                mid_px=mid,
                microprice_px=micro_px,
                tkan_tilt_bps=tkan_tilt_bps,
                half_sp_bps=half_sp_bps,
                eff_maker_fee=eff_maker_fee,
                move_bps=move_bps,
                adverse_cost_bps=adverse_cost_bps,
                order_usd=coin_params.base_order_usd,
                non_adverse_fills_delta=non_adverse_fills_delta,
                active_quoting=(pause_reason is None and not is_dropped),
                had_resting_quote=False if is_dropped else None,
                quote_replaced=True,
            )

            summaries[coin] = {
                "coin": coin,
                "fills_count": new_fills,
                "adverse_fills_count": prev_adv_fills + adverse_fills_delta,
                "non_adverse_fills_count": prev_non_adv_fills + non_adverse_fills_delta,
                "vw_markout_1s_bps": _upd_mk("vw_markout_1s_bps", mk_1s, base_1s),
                "vw_markout_5s_bps": round(new_mk, 3),
                "vw_markout_15s_bps": _upd_mk("vw_markout_15s_bps", mk_15s, base_15s),
                "vw_markout_30s_bps": _upd_mk("vw_markout_30s_bps", mk_30s, base_30s),
                **mk60_fields,
                "model_challengers": challengers_c,
                "ewma_markout_bps": round(new_ewma_mk, 4),
                "ewma_kappa": round(new_ewma_k, 4),
                "net_pnl_usd": round(prev_net + tick_coin_pnl, 4),
                "cum_spread_capture_usd": round(prev_sc + spread_cap_delta, 4),
                "cum_adverse_selection_usd": round(prev_as + adv_sel_delta, 4),
                "cum_inventory_mtm_usd": round(prev_im + inv_mtm_pnl, 4),
                "cum_maker_fees_usd": round(prev_mf + maker_fee_delta, 4),
                "cum_funding_usd": round(prev_fn + funding_pnl, 4),
                "ewma_sigma_1s_bps": round(new_ewma_sig_1s, 4),
                "bid_quotes_count": prev_bid_q,
                "ask_quotes_count": prev_ask_q,
                "bid_fills_count": new_bid_fills,
                "ask_fills_count": new_ask_fills,
                "fill_ratio_bid_pct": round((new_bid_fills / prev_bid_q) * 100.0, 2) if prev_bid_q > 0 else 0.0,
                "fill_ratio_ask_pct": round((new_ask_fills / prev_ask_q) * 100.0, 2) if prev_ask_q > 0 else 0.0,
                "quote_lifetime_p50_ms": quote_lifetime_p50_ms,
                "quote_lifetimes_ms": hist_lifetimes,
                "quote_placed_ms": next_quote_placed_ms,
                "lead_pull_saved_bps": new_saved_bps,
                "avg_half_spread_bps": round(half_sp_bps, 2),
                "median_book_spread_bps": round(book_half_sp_bps * 2.0, 2),
                "inventory_usd": round(new_inv_usd, 2),
                "arrival_progress": round(new_progress, 4),
                "calibrated_adverse_bps": round(cal_adverse_cap, 3),
                "depth_toxicity_bps": round(depth_tox_bps, 4),
                "lead_active": lead_active,
                "lead_basis_bps": round(new_lead_basis_bps, 4) if new_lead_basis_bps is not None else None,
                "lead_basis_updated_ms": ts_ms if lead_active else prev_basis_ms,
                "lead_impulse_bps": round(lead_impulse_bps, 4),
                "lead_pulls_count": int(prev_s.get("lead_pulls_count") or 0) + lead_pulls_delta,
                "liq_cascade_bias": round(coin_liq_bias, 4),
                "funding_apr_pct": round(coin_funding_apr, 2),
                "funding_rate_1h_bps": round(coin_funding_1h_bps, 4),
                "maker_fee_bps": round(eff_maker_fee, 4),
                "hip3_growth_mode": coin_hip3_growth,
                "is_growth_mode": coin_hip3_growth,
                "paused": bool(pause_reason is not None),
                "halt_reason": pause_reason,
                "adverse_pause_since_ms": (
                    (next_adv_pause_since_ms if next_adv_pause_since_ms is not None else (int(prev_s.get("adverse_pause_since_ms") or 0) or ts_ms))
                    if _is_recoverable_adverse_pause_reason(pause_reason)
                    else None
                ),
                "adverse_recovery_until_fills": (
                    next_adv_recovery_until
                    if (
                        next_adv_recovery_until is not None
                        and not _is_recoverable_adverse_pause_reason(pause_reason)
                        and new_fills < next_adv_recovery_until
                    )
                    else None
                ),
                "ticks_total": ticks_total_c,
                "ticks_active": ticks_active_c,
                "active_quoting_uptime_pct": uptime_pct_c,
                "calibration_age_min": cal_age_min,
                "calibration_stale": cal_stale,
                "last_mid_px": round(mid, 6),
                "last_fair_px": round(dec.fair_px, 6),
                "last_bid_px": dec.bid_px,
                "last_ask_px": dec.ask_px,
                "observed_at_ms": ts_ms,
                "last_funding_accrual_ms": next_fund_wm_q,
                "tkan_observed_at_ms": ts_ms,
                "updated_at_utc": obs_utc,
                "tkan_weights_loaded": tkan_loaded_c,
                **({"tkan_warmup_pct": tkan_warmup_pct_c} if tkan_warmup_pct_c is not None else {}),
                "tkan_tilt_bps": round(tkan_tilt_bps, 4),
                "tkan_alpha_ic": round(tkan_alpha_ic, 4),
                "tkan_confidence_scale": round(tkan_confidence_scale, 4),
                "tkan_decayed": bool(tkan_decayed),
                **(
                    {
                        "tkan_inference_p99_us": round(float(np.percentile(hist_inf_us, 99)), 2),
                        "tkan_inference_p50_us": round(float(np.percentile(hist_inf_us, 50)), 2),
                        "tkan_inference_latencies_us": hist_inf_us,
                    }
                    if hist_inf_us
                    else {}
                ),
                **({"tkan_state": tkan_state_out} if tkan_state_out is not None else {}),
            }
    finally:
        if own_client and http_client is not None:
            http_client.close()

    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    # Update rolling fill toxicity buckets by America/New_York equity session (DST-aware) and volatility regime
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_ny = dt_utc.astimezone(_US_EASTERN_TZ) if _US_EASTERN_TZ is not None else dt_utc
    ny_hm = dt_ny.hour * 60 + dt_ny.minute
    utc_hm = dt_utc.hour * 60 + dt_utc.minute
    if dt_ny.weekday() >= 5:
        session_bucket = "weekend"
    elif 9 * 60 + 30 <= ny_hm < 10 * 60 + 30:
        session_bucket = "us_open"
    elif 10 * 60 + 30 <= ny_hm < 16 * 60:
        session_bucket = "us_regular"
    elif 0 <= utc_hm < 8 * 60:
        session_bucket = "asia"
    else:
        session_bucket = "off_hours"

    tox_by_session = dict(prev_doc.get("toxicity_by_session") or {}) if isinstance(prev_doc.get("toxicity_by_session"), dict) else {}
    tox_by_vol = dict(prev_doc.get("toxicity_by_vol_regime") or {}) if isinstance(prev_doc.get("toxicity_by_vol_regime"), dict) else {}

    def _upd_tox_bucket(store: dict[str, Any], key: str, mk5: float, mk30: float, n_new: int) -> None:
        if n_new <= 0:
            return
        cur = dict(store.get(key) or {}) if isinstance(store.get(key), dict) else {}
        prev_n = int(cur.get("fills") or 0)
        tot_n = prev_n + n_new
        p5 = float(cur.get("vw_markout_5s_bps") or 0.0)
        p30 = float(cur.get("vw_markout_30s_bps") or 0.0)
        store[key] = {
            "fills": tot_n,
            "vw_markout_5s_bps": round(((p5 * prev_n) + (mk5 * n_new)) / max(tot_n, 1), 3),
            "vw_markout_30s_bps": round(((p30 * prev_n) + (mk30 * n_new)) / max(tot_n, 1), 3),
        }

    for coin_k, d_fills, tick_mk5, tick_mk30 in tick_fill_samples:
        if d_fills > 0:
            _upd_tox_bucket(tox_by_session, session_bucket, tick_mk5, tick_mk30, d_fills)
            c_cal = cal_map.get(coin_k) if isinstance(cal_map.get(coin_k), dict) else {}
            sig_tau = float(c_cal.get("empirical_sigma_tau_bps") or params.default_sigma_bps)
            vol_key = "high_vol" if sig_tau >= 20.0 else ("normal_vol" if sig_tau >= 8.0 else "low_vol")
            _upd_tox_bucket(tox_by_vol, vol_key, tick_mk5, tick_mk30, d_fills)

    base_cap = float(prev_doc.get("starting_capital_usd") or starting_capital_usd)
    tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in summaries.values() if isinstance(s, dict))
    eq_usd = round(base_cap + tot_pnl, 2)
    payload = {
        "mode": "paper_queue",
        "build_sha": current_build_sha(),
        "config_hash": compute_config_hash(params),
        "starting_capital_usd": base_cap,
        "equity_usd": eq_usd,
        "net_pnl_usd": round(tot_pnl, 4),
        "observed_at_ms": ts_ms,
        "observed_at_utc": obs_utc,
        "active_universe": list(eff_coins),
        "tkan_weights_loaded": any(bool(s.get("tkan_weights_loaded")) for s in summaries.values() if isinstance(s, dict)),
        "toxicity_by_session": tox_by_session,
        "toxicity_by_vol_regime": tox_by_vol,
        "btc_dvol": btc_dvol,
        "btc_dvol_24h_ratio": btc_dvol_24h_ratio,
        "summaries": summaries,
    }
    _flush_mm_paper_state_atomic(
        out_dir,
        payload=payload,
        tick_ms=ts_ms,
        obs_utc=obs_utc,
        equity_usd=eq_usd,
        tick_pnl_total=tick_pnl_total,
        monitors_to_save=monitors_to_save,
        models_to_save=tkan_map if tkan_map else None,
        warmup_map=tkan_warmup_map,
    )
    return payload


async def run_mm_paper_ws_loop(
    data_root: Path,
    *,
    coins: tuple[str, ...],
    params: ASParams | None = None,
    starting_capital_usd: float = 10_000.0,
    out_subdir: str = "hl_mm_paper_queue",
    ws_url: str = MAINNET_WS_URL,
    duration_sec: float = 60.0,
    quote_refresh_ms: float = 250.0,
    state_flush_sec: float = 5.0,
    parquet_flush_sec: float = 60.0,
    max_tick_rows: int = 2_000,
    strict_adverse_fills: bool = True,
    cex_mids: dict[str, float] | None = None,
    cex_mids_observed_ms: int | None = None,
    cex_mids_refresher: Callable[[], dict[str, float]] | None = None,
    cex_ref_refresh_sec: float = 2.0,
    lead_lag_guard: CrossVenueLeadLagGuard | None = None,
    liq_cascade_biases: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    funding_apr_refresher: Callable[[], dict[str, float]] | None = None,
    funding_refresh_sec: float = 60.0,
    max_calibration_age_hours: float = 3.0,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    ws_messages: Iterable[dict[str, Any]] | None = None,
    stop_event: asyncio.Event | None = None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
    h6_stress_biases: Mapping[str, float] | None = None,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    btc_dvol_refresher: Callable[[], tuple[float | None, float | None]] | None = None,
    dvol_refresh_sec: float = 900.0,
) -> dict[str, Any]:
    """Persistent async sub-second WebSocket MM paper runner with T-KAN, lead-lag guard, and atomic flushes.

    Read-only public WebSocket market data only; zero live orders are ever submitted.
    Maintains real measured ``quote_lifetime_p50_ms <= 500 ms``, causal online ``OnlineTKANEngine``
    inference with persisted ``RollingAlphaDecayMonitor`` state, ``CrossVenueLeadLagGuard`` pull
    protection, strict adverse fill accounting (``strict_adverse_fills=True``), and non-blocking
    off-loop atomic state flushes (``asyncio.to_thread``) with bounded ``ticks.parquet`` tail storage.
    """
    eff_coins = tuple(dict.fromkeys(str(c).strip() for c in coins if str(c).strip()))
    if not eff_coins:
        raise ValueError("coins must be non-empty")

    eff_params = params if params is not None else ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    horizon_s = max(3.0, float(eff_params.horizon_sec))
    eff_refresh_ms = max(50.0, min(500.0, float(quote_refresh_ms)))
    if params.max_quote_age_sec > 0.0:
        eff_refresh_ms = min(eff_refresh_ms, min(2.0, float(params.max_quote_age_sec)) * 1000.0)
    eff_flush_sec = max(0.5, float(state_flush_sec))
    eff_parquet_flush_sec = max(eff_flush_sec, float(parquet_flush_sec))
    eff_max_tick_rows = max(1, int(max_tick_rows))
    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    ws_build_sha = current_build_sha()
    ws_config_hash = compute_config_hash(eff_params)
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    prev_doc: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_doc = loaded
        except Exception:
            prev_doc = {}
    summaries: dict[str, dict[str, Any]] = dict(prev_doc.get("summaries") or {})
    base_cap = float(prev_doc.get("starting_capital_usd") or starting_capital_usd)

    cal_map: dict[str, dict[str, Any]] = {}
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_loaded, dict):
                cal_map = cal_loaded
        except Exception:
            cal_map = {}

    tkan_map, tkan_warmup_map = load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json")
    )
    if tkan_forecasters:
        for c_k, fc_obj in tkan_forecasters.items():
            if fc_obj is not None and fc_obj.is_fitted:
                tkan_map[str(c_k)] = fc_obj
    persisted_monitors = load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")

    guard = lead_lag_guard or CrossVenueLeadLagGuard(pull_threshold_bps=eff_params.lead_pull_bps)
    for c_k, prev_s in summaries.items():
        if isinstance(prev_s, dict) and prev_s.get("lead_basis_bps") is not None:
            guard.load_state_dict(
                {c_k: {"basis_bps": prev_s.get("lead_basis_bps"), "last_update_ms": prev_s.get("lead_basis_updated_ms") or 0}}
            )
    seeded_static_refs: set[str] = set()
    if cex_mids:
        for ref_c, ref_px in cex_mids.items():
            ref_f = float(ref_px)
            if not (math.isfinite(ref_f) and ref_f > 0.0):
                continue
            existing_est = guard._estimators.get(ref_c)
            if existing_est is not None and existing_est._cex_ms > 0:
                seeded_static_refs.add(ref_c)
            elif cex_mids_observed_ms is not None and int(cex_mids_observed_ms) > 0:
                guard.update_reference(ref_c, int(cex_mids_observed_ms), ref_f)
                seeded_static_refs.add(ref_c)

    live_funding_apr: dict[str, float] = {}
    if funding_apr_by_coin:
        for f_c, f_apr in funding_apr_by_coin.items():
            try:
                f_val = float(f_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f_val):
                live_funding_apr[str(f_c)] = f_val
    cur_btc_dvol: float | None = btc_dvol
    cur_btc_dvol_ratio: float | None = btc_dvol_24h_ratio

    engines: dict[str, OnlineTKANEngine] = {}
    vols: dict[str, EWMAVolatilityEstimator] = {}
    vpins: dict[str, OrderFlowToxicityEstimator] = {}
    prev_imb5: dict[str, float] = {}
    last_books: dict[str, L2BookSnapshot] = {}
    resting_quotes: dict[str, dict[str, Any]] = {}
    ws_touch_prog: dict[str, float] = {}
    ws_funding_watermarks: dict[str, int] = {}
    lifetimes_by_coin: dict[str, list[float]] = {}
    tkan_latencies_by_coin: dict[str, list[float]] = {}
    last_ts_ms = int(prev_doc.get("observed_at_ms") or 0)
    pending_pnl_total = 0.0
    ticks_processed = 0
    flushes_completed = 0

    held_dropped = tuple(
        c
        for c, s in summaries.items()
        if c not in eff_coins
        and isinstance(s, dict)
        and abs(float(s.get("inventory_usd") or 0.0)) > 1e-6
    )
    dropped_set = set(held_dropped)
    ws_coins = eff_coins + held_dropped

    for coin in ws_coins:
        prev_s = summaries.get(coin) if isinstance(summaries.get(coin), dict) else {}
        cal_c = cal_map.get(coin) if isinstance(cal_map.get(coin), dict) else None
        vols[coin] = EWMAVolatilityEstimator(
            horizon_sec=eff_params.horizon_sec,
            half_life_sec=eff_params.vol_half_life_sec,
            default_sigma_bps=float((cal_c or {}).get("empirical_sigma_tau_bps") or eff_params.default_sigma_bps),
        )
        vpins[coin] = OrderFlowToxicityEstimator(
            window_sec=eff_params.vpin_window_sec,
            min_volume_usd=eff_params.vpin_min_volume_usd,
        )
        ws_touch_prog[coin] = float(prev_s.get("arrival_progress") or 0.0)
        ws_funding_watermarks[coin] = max(
            int(prev_s.get("last_funding_accrual_ms") or 0),
            int(prev_s.get("observed_at_ms") or 0),
        )
        raw_lt = prev_s.get("quote_lifetimes_ms")
        lifetimes_by_coin[coin] = [
            float(x)
            for x in (raw_lt if isinstance(raw_lt, list) else [])
            if isinstance(x, (int, float)) and math.isfinite(float(x)) and 0.0 < float(x) <= 5_000.0
        ][-32:]
        fc = tkan_map.get(coin)
        ext_mon = alpha_decay_monitors.get(coin) if alpha_decay_monitors else None
        if fc is not None and fc.is_fitted:
            eng = OnlineTKANEngine(fc, ext_mon)
            prev_tkan_state = prev_s.get("tkan_state")
            if isinstance(prev_tkan_state, dict):
                if ext_mon is not None:
                    eng.load_state_dict({k: v for k, v in prev_tkan_state.items() if k != "monitor"})
                else:
                    eng.load_state_dict(prev_tkan_state)
            if ext_mon is None and coin in persisted_monitors and not eng.state_reset_for_new_model:
                p_mon = persisted_monitors[coin]
                p_mon_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
                p_mon_compatible = not (p_mon_hash and eng.model_hash and p_mon_hash != eng.model_hash)
                if p_mon_compatible and len(p_mon._pairs) > len(eng.monitor._pairs):
                    if eng.model_hash:
                        p_mon.model_hash = eng.model_hash
                    eng.monitor = p_mon
                    eng._last_decay_snap = eng.monitor.snapshot()
            wp = tkan_warmup_map.get(coin)
            if wp and len(eng.monitor._pairs) < eng.monitor.min_samples:
                for p_v, r_v in wp:
                    eng.monitor.update(p_v, r_v)
                eng._last_decay_snap = eng.monitor.snapshot()
            if eng.model_hash:
                eng.monitor.model_hash = eng.model_hash
            engines[coin] = eng

    def _record_quote_lifetime(coin: str, life_ms: float) -> float:
        actual = round(max(1.0, float(life_ms)), 1)
        hist = lifetimes_by_coin.setdefault(coin, [])
        hist.append(actual)
        if len(hist) > 64:
            del hist[:-64]
        return round(float(np.median(hist)), 1)

    def _sweep_expired_resting_quotes(
        *,
        now_ms: int,
        now_mono: float | None = None,
        exclude_coin: str | None = None,
    ) -> None:
        """Refresh quiet resting quotes whose actual elapsed age reached ``eff_refresh_ms``."""
        for c_r, rq in list(resting_quotes.items()):
            if exclude_coin is not None and c_r == exclude_coin:
                continue
            if now_mono is not None and rq.get("placed_mono") is not None:
                age_r = (now_mono - float(rq["placed_mono"])) * 1000.0
            else:
                age_r = float(now_ms - int(rq["placed_ms"]))
            if age_r >= eff_refresh_ms:
                p50_r = _record_quote_lifetime(c_r, age_r)
                rq["placed_ms"] = now_ms
                if now_mono is not None:
                    rq["placed_mono"] = now_mono
                if c_r in summaries and isinstance(summaries[c_r], dict):
                    summaries[c_r]["quote_lifetime_p50_ms"] = p50_r
                    summaries[c_r]["quote_lifetimes_ms"] = list(lifetimes_by_coin[c_r][-32:])

    def _process_book(book: L2BookSnapshot) -> None:
        nonlocal last_ts_ms, pending_pnl_total, ticks_processed
        coin = book.coin
        if coin not in vols:
            return
        ticks_processed += 1
        obs_ms = int(book.observed_ms)
        if obs_ms > last_ts_ms:
            last_ts_ms = obs_ms
        obs_utc = datetime.fromtimestamp(obs_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        prev_book = last_books.get(coin)
        last_books[coin] = book
        mid = book.mid_px
        book_half_sp_bps = 0.5 * book.book_spread_bps

        # Seed static fallback reference AT MOST ONCE with its initial timestamp so max_ref_age_ms expires cleanly.
        if cex_mids and coin in cex_mids and coin not in seeded_static_refs:
            ref_m = float(cex_mids[coin])
            if math.isfinite(ref_m) and ref_m > 0.0:
                init_ref_ms = int(cex_mids_observed_ms) if (cex_mids_observed_ms is not None and int(cex_mids_observed_ms) > 0) else obs_ms
                guard.update_reference(coin, init_ref_ms, ref_m)
            seeded_static_refs.add(coin)
        lead_impulse_bps, lead_pulled = guard.evaluate(coin, obs_ms, mid)
        lead_active = guard.is_active(coin, obs_ms)

        coin_live_gm_ws = growth_mode_by_coin.get(coin) if growth_mode_by_coin is not None else None
        coin_hip3_growth = bool(
            eff_params.hip3_growth_mode and is_hip3_growth_market(coin, growth_mode=coin_live_gm_ws)
        )
        coin_dfs_ws = (
            float(deployer_fee_scale_by_coin[coin])
            if (deployer_fee_scale_by_coin is not None and coin in deployer_fee_scale_by_coin)
            else eff_params.deployer_fee_scale
        )
        coin_params = (
            eff_params
            if (coin_hip3_growth == eff_params.hip3_growth_mode and coin_dfs_ws == eff_params.deployer_fee_scale)
            else replace(eff_params, hip3_growth_mode=coin_hip3_growth, deployer_fee_scale=coin_dfs_ws)
        )
        eff_maker_fee = coin_params.effective_maker_fee_bps()
        eff_fee_floor = eff_maker_fee + coin_params.min_edge_bps
        base_min_half = (
            eff_fee_floor
            if (coin_hip3_growth and eff_fee_floor <= coin_params.min_half_spread_bps)
            else max(coin_params.min_half_spread_bps, eff_fee_floor)
        )

        cal_coin = cal_map.get(coin) if isinstance(cal_map.get(coin), dict) else None
        cal_ok = bool(cal_coin and cal_coin.get("calibration_ok"))
        cal_min_half = float(cal_coin.get("implied_min_half_spread_bps") or 0.0) if cal_ok else 0.0
        raw_cal_adv = float((cal_coin or {}).get("adverse_term_bps") or 0.0)
        cal_adverse_cap = raw_cal_adv if (cal_ok or (cal_coin is not None and raw_cal_adv > 0.0)) else 1.0
        cal_obs_ms = int((cal_coin or {}).get("observed_at_ms") or 0)
        if cal_coin is not None and cal_obs_ms > 0 and obs_ms >= cal_obs_ms:
            cal_age_min: float | None = round((obs_ms - cal_obs_ms) / 60_000.0, 2)
            cal_stale = bool(cal_age_min > max_calibration_age_hours * 60.0)
        else:
            cal_age_min = None
            cal_stale = bool(cal_coin is not None)

        prev_s = dict(summaries.get(coin) or {})
        prev_inv_usd = float(prev_s.get("inventory_usd") or 0.0)
        sig_tau = vols[coin].update(obs_ms, mid)
        signed_vpin = vpins[coin].signed_vpin(obs_ms)

        tkan_tilt_bps = 0.0
        tkan_alpha_ic = 0.0
        tkan_confidence_scale = 1.0
        tkan_decayed = False
        tkan_warmup_pct = 0.0
        tkan_state_out: dict[str, Any] | None = None
        eng = engines.get(coin)
        if eng is not None:
            t_inf0_ns = time.perf_counter_ns()
            tkan_tilt_bps, d_snap = eng.on_tick(book, ts_ms=obs_ms, mid_px=mid)
            lat_list = tkan_latencies_by_coin.setdefault(coin, [])
            lat_list.append(round(max(0.01, (time.perf_counter_ns() - t_inf0_ns) / 1_000.0), 3))
            if len(lat_list) > 64:
                del lat_list[:-64]
            tkan_alpha_ic = float(d_snap.rolling_ic)
            tkan_confidence_scale = float(d_snap.confidence_scale)
            tkan_decayed = bool(d_snap.decayed)
            tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
            tkan_state_out = eng.to_dict()

        cal_recorded_fee = (
            float(cal_coin.get("maker_fee_bps"))
            if (cal_coin is not None and cal_coin.get("maker_fee_bps") is not None)
            else float(coin_params.maker_fee_bps)
        )
        eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - eff_maker_fee)) if cal_ok else 0.0
        eff_min_edge = (
            min(float(coin_params.min_edge_bps), 0.25)
            if (coin_hip3_growth and coin_params.fee_scale_min_book_spread)
            else float(coin_params.min_edge_bps)
        )
        min_required_half = max(base_min_half, eff_cal_min + eff_min_edge) if cal_ok else base_min_half
        eff_cal_floor = min_required_half if cal_ok else 0.0
        depth_tox_bps = interpolate_depth_toxicity_bps(min_required_half, (cal_coin or {}).get("toxicity_by_depth_bps"))
        tox_floor_bps = (eff_maker_fee + depth_tox_bps) if depth_tox_bps > 0.0 else 0.0
        half_sp_bps = max(min_required_half, book_half_sp_bps, tox_floor_bps)
        coin_liq_bias = float((liq_cascade_biases or {}).get(coin) or 0.0)
        coin_funding_apr = float(live_funding_apr.get(coin) or 0.0)
        if not math.isfinite(coin_funding_apr):
            coin_funding_apr = 0.0
        coin_funding_1h_bps = coin_funding_apr * (100.0 / 8760.0)
        coin_funding_overlay_bps = compute_funding_settlement_overlay_bps(
            obs_ms,
            coin_funding_apr,
            apr_threshold=coin_params.funding_overlay_apr_threshold,
            skew_bps=coin_params.funding_overlay_skew_bps,
        )

        ref_med_half_bps = (
            0.5 * float(prev_s.get("median_book_spread_bps") or 0.0)
            if float(prev_s.get("median_book_spread_bps") or 0.0) > 0.0
            else book_half_sp_bps
        )
        eff_max_quote_half = coin_params.effective_max_quoting_half_spread_bps(ref_med_half_bps)

        prev_fills_for_pause = int(prev_s.get("fills_count") or 0)
        prev_mk_for_pause = float(
            prev_s["ewma_markout_bps"]
            if prev_s.get("ewma_markout_bps") is not None
            else (prev_s.get("vw_markout_5s_bps") or 0.0)
        )
        (
            adv_should_pause_ws,
            next_adv_pause_since_ws,
            eff_prev_ewma_mk_ws,
            adv_tox_mult_ws,
            adv_size_scale_ws,
            next_adv_recovery_until_ws,
        ) = _resolve_adverse_markout_pause_state(
            prev_s=prev_s,
            ts_ms=obs_ms,
            prev_fills=prev_fills_for_pause,
            prev_mk=prev_mk_for_pause,
            tkan_alpha_ic=tkan_alpha_ic,
            coin_params=coin_params,
        )
        cal_baseline_sigma_ws = float((cal_coin or {}).get("empirical_sigma_tau_bps") or 0.0)
        sess_vol_mult_ws, sess_vol_pause_ws = _resolve_session_vol_throttle(
            obs_ms,
            sig_tau,
            coin_params,
            baseline_sigma_tau_bps=cal_baseline_sigma_ws if cal_baseline_sigma_ws > 0.0 else None,
            coin=coin,
        )
        eff_tox_mult_ws = max(1.0, adv_tox_mult_ws)
        if adv_size_scale_ws < 0.999:
            eff_ws_ord = max(coin_params.min_order_usd, round(coin_params.base_order_usd * adv_size_scale_ws, 2))
            coin_params = replace(coin_params, base_order_usd=eff_ws_ord)

        dec = compute_as_quotes(
            book,
            AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
            inventory_sz=prev_inv_usd / mid,
            sigma_tau_bps=sig_tau,
            params=coin_params,
            toxicity_mult=eff_tox_mult_ws,
            lead_impulse_bps=lead_impulse_bps,
            funding_overlay_bps=coin_funding_overlay_bps,
            funding_rate_1h_bps=coin_funding_1h_bps,
            signed_vpin=signed_vpin,
            rolling_markout_5s_bps=eff_prev_ewma_mk_ws if prev_s.get("ewma_markout_bps") is not None else None,
            tkan_tilt_bps=tkan_tilt_bps,
            tkan_decayed=tkan_decayed,
            liq_cascade_bias=coin_liq_bias,
            depth_toxicity_bps=depth_tox_bps,
            calibrated_min_half_spread_bps=eff_cal_floor,
            rolling_median_half_spread_bps=ref_med_half_bps,
            session_vol_mult=sess_vol_mult_ws,
            btc_dvol=cur_btc_dvol,
            btc_dvol_24h_ratio=cur_btc_dvol_ratio,
            h6_stress_bias=float((h6_stress_biases or {}).get(coin) or 0.0),
        )
        ws_quoted_half_sp_bps = 0.0
        if dec.bid_px is not None and dec.ask_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (dec.ask_px - dec.bid_px) / (2.0 * mid) * 1e4)
        elif dec.bid_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (mid - dec.bid_px) / mid * 1e4)
        elif dec.ask_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (dec.ask_px - mid) / mid * 1e4)
        elif dec.half_spread_bps > 0.0:
            ws_quoted_half_sp_bps = float(dec.half_spread_bps)
        ws_floor_half_sp_bps = half_sp_bps
        if ws_quoted_half_sp_bps > half_sp_bps:
            half_sp_bps = ws_quoted_half_sp_bps

        non_hip3_excluded = bool(
            coin_params.hip3_growth_only
            and not coin_hip3_growth
            and coin_params.maker_fee_bps > 0.0
        )
        is_dropped = bool(coin in dropped_set or (non_hip3_excluded and abs(prev_inv_usd) > 1e-6))

        pause_reason: str | None = None
        if is_dropped:
            pause_reason = "dropped_from_universe_unwind"
        elif coin_params.require_fresh_calibration and (cal_coin is None or cal_age_min is None):
            pause_reason = "missing_calibration"
        elif coin_params.require_fresh_calibration and cal_stale:
            pause_reason = f"stale_calibration:{cal_age_min:.1f}m>{max_calibration_age_hours * 60.0:.0f}m"
        elif coin_params.require_fresh_calibration and not cal_ok:
            pause_reason = "uncalibrated_kappa_fit"
        elif dec.halt_reason is not None:
            pause_reason = dec.halt_reason
        elif sess_vol_pause_ws is not None:
            pause_reason = sess_vol_pause_ws
        elif eff_max_quote_half > 0.0 and ws_floor_half_sp_bps > eff_max_quote_half:
            pause_reason = "wide_spread_adverse_pause"
        elif adv_should_pause_ws:
            pause_reason = (
                f"adverse_markout_pause:{prev_mk_for_pause:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"
            )

        # Evaluate fills against the ALREADY-RESTING quote's stored limit prices BEFORE applying
        # the new book's pause/cancel/replacement decision so gradual walks across resting quotes
        # and sweep-induced pauses never understate adverse fills or inventory PnL.
        cur_q = resting_quotes.get(coin)
        prev_mid = prev_book.mid_px if prev_book is not None else float(prev_s.get("last_mid_px") or mid)
        move_bps = ((mid - prev_mid) / prev_mid * 1e4) if prev_mid > 0.0 else 0.0
        best_bid = float(book.best_bid) if book.best_bid > 0.0 else mid
        best_ask = float(book.best_ask) if book.best_ask > 0.0 else mid
        fills_delta = 0
        fill_notional = 0.0
        adverse_fills_delta = 0
        non_adverse_fills_delta = 0
        adverse_cost_bps = 0.0
        fill_half_sp_bps = max(half_sp_bps, eff_cal_floor) if eff_cal_floor > 0.0 else half_sp_bps
        bid_fill_d = 0
        ask_fill_d = 0

        if cur_q is not None:
            resting_bid = float(cur_q["bid_px"]) if cur_q.get("bid_px") is not None else None
            resting_ask = float(cur_q["ask_px"]) if cur_q.get("ask_px") is not None else None
            bid_crossed = resting_bid is not None and (best_ask <= resting_bid + 1e-12 or mid <= resting_bid)
            ask_crossed = resting_ask is not None and (best_bid >= resting_ask - 1e-12 or mid >= resting_ask)
            if bid_crossed and ask_crossed:
                if move_bps <= 0.0:
                    ask_crossed = False
                else:
                    bid_crossed = False
            if bid_crossed or ask_crossed:
                # Only suppress if a fresh cross-venue lead-lag impulse aligned with the sweep pulled the quote pre-arrival
                pre_arrival_pulled = bool(
                    lead_pulled
                    and ((bid_crossed and lead_impulse_bps < 0.0) or (ask_crossed and lead_impulse_bps > 0.0))
                )
                if not pre_arrival_pulled:
                    placed_mid = float(cur_q.get("placed_mid") or prev_mid or mid)
                    ws_dt_s = max(0.05, (obs_ms - int(cur_q["placed_ms"])) / 1000.0)
                    move_since_place_bps = (
                        abs((mid - placed_mid) / placed_mid * 1e4) if placed_mid > 0.0 else abs(move_bps)
                    )
                    scaled_move_bps = move_since_place_bps * math.sqrt(horizon_s / max(ws_dt_s, horizon_s))
                    if bid_crossed and resting_bid is not None:
                        fill_half_sp_bps = (
                            max(0.0, ((placed_mid - resting_bid) / placed_mid) * 1e4)
                            if placed_mid > 0.0
                            else float(cur_q.get("half_sp_bps") or half_sp_bps)
                        )
                        through_bps = max(0.0, ((resting_bid - mid) / resting_bid) * 1e4) if resting_bid > 0.0 else 0.0
                        raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                        fill_notional = (
                            raw_bid_sz * resting_bid
                            if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        bid_fill_d = 1
                        adverse_fills_delta = 1 if strict_adverse_fills else 0
                        adverse_cost_bps = min(
                            50.0,
                            max(
                                through_bps,
                                scaled_move_bps,
                                cal_adverse_cap if strict_adverse_fills else min(move_since_place_bps, cal_adverse_cap),
                            ),
                        )
                    elif ask_crossed and resting_ask is not None:
                        fill_half_sp_bps = (
                            max(0.0, ((resting_ask - placed_mid) / placed_mid) * 1e4)
                            if placed_mid > 0.0
                            else float(cur_q.get("half_sp_bps") or half_sp_bps)
                        )
                        through_bps = max(0.0, ((mid - resting_ask) / resting_ask) * 1e4) if resting_ask > 0.0 else 0.0
                        raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                        fill_notional = (
                            raw_ask_sz * resting_ask
                            if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        ask_fill_d = 1
                        adverse_fills_delta = 1 if strict_adverse_fills else 0
                        adverse_cost_bps = min(
                            50.0,
                            max(
                                through_bps,
                                scaled_move_bps,
                                cal_adverse_cap if strict_adverse_fills else min(move_since_place_bps, cal_adverse_cap),
                            ),
                        )
            elif coin_params.enable_ws_queue_touch_fills and pause_reason is None and not is_dropped:
                bid_at_bbo = resting_bid is not None and best_bid <= resting_bid + 1e-12
                ask_at_bbo = resting_ask is not None and best_ask >= resting_ask - 1e-12
                bid_pre_pulled = bool(lead_pulled and lead_impulse_bps < 0.0)
                ask_pre_pulled = bool(lead_pulled and lead_impulse_bps > 0.0)
                bid_q_vol = float(cur_q.get("bid_trade_vol_at_px") or 0.0)
                ask_q_vol = float(cur_q.get("ask_trade_vol_at_px") or 0.0)
                bid_q_ahead = float(cur_q.get("bid_queue_ahead_sz") or 0.0)
                ask_q_ahead = float(cur_q.get("ask_queue_ahead_sz") or 0.0)
                bid_order_sz = float(cur_q.get("bid_sz") or 0.0)
                if not (math.isfinite(bid_order_sz) and bid_order_sz > 0.0):
                    bid_order_sz = (float(coin_params.base_order_usd) / resting_bid) if (resting_bid and resting_bid > 0.0) else 0.0
                ask_order_sz = float(cur_q.get("ask_sz") or 0.0)
                if not (math.isfinite(ask_order_sz) and ask_order_sz > 0.0):
                    ask_order_sz = (float(coin_params.base_order_usd) / resting_ask) if (resting_ask and resting_ask > 0.0) else 0.0
                bid_req_vol = bid_q_ahead + max(1e-9, bid_order_sz)
                ask_req_vol = ask_q_ahead + max(1e-9, ask_order_sz)
                bid_trade_filled = bool(
                    bid_at_bbo and not bid_pre_pulled and bid_q_vol > 0.0 and bid_q_vol >= bid_req_vol
                )
                ask_trade_filled = bool(
                    ask_at_bbo and not ask_pre_pulled and ask_q_vol > 0.0 and ask_q_vol >= ask_req_vol
                )
                if bid_trade_filled or ask_trade_filled:
                    if bid_trade_filled and (not ask_trade_filled or move_bps <= 0.0) and resting_bid is not None:
                        fill_half_sp_bps = max(0.0, ((mid - resting_bid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                        raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                        fill_notional = (
                            raw_bid_sz * resting_bid
                            if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        bid_fill_d = 1
                        non_adverse_fills_delta = 1
                        adverse_fills_delta = 0
                        adverse_cost_bps = max(0.0, -move_bps) * 0.25
                        cur_q["bid_trade_vol_at_px"] = 0.0
                    elif ask_trade_filled and resting_ask is not None:
                        fill_half_sp_bps = max(0.0, ((resting_ask - mid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                        raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                        fill_notional = (
                            raw_ask_sz * resting_ask
                            if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        ask_fill_d = 1
                        non_adverse_fills_delta = 1
                        adverse_fills_delta = 0
                        adverse_cost_bps = max(0.0, move_bps) * 0.25
                        cur_q["ask_trade_vol_at_px"] = 0.0
                elif (bid_at_bbo and not bid_pre_pulled) or (ask_at_bbo and not ask_pre_pulled):
                    prev_obs_t = prev_book.observed_ms if prev_book is not None else int(cur_q.get("placed_ms") or obs_ms)
                    touch_dt_s = min(horizon_s, max(0.0, (obs_ms - prev_obs_t) / 1000.0))
                    if touch_dt_s > 0.0:
                        a_na = float((cal_coin or {}).get("arrival_a_non_adverse_per_sec") or 0.0) if cal_ok else 0.0
                        k_na = float((cal_coin or {}).get("kappa_non_adverse_per_bp") or 0.0) if cal_ok else 0.0
                        eff_a = a_na if (a_na > 0.0 and k_na > 0.0) else 0.08
                        eff_k = k_na if (a_na > 0.0 and k_na > 0.0) else max(coin_params.kappa, 0.05)
                        active_sides = (1 if (bid_at_bbo and not bid_pre_pulled) else 0) + (
                            1 if (ask_at_bbo and not ask_pre_pulled) else 0
                        )
                        ws_prog = ws_touch_prog.get(coin, 0.0) + active_sides * eff_a * math.exp(-eff_k * half_sp_bps) * touch_dt_s
                        if ws_prog >= 1.0:
                            ws_touch_prog[coin] = max(0.0, min(0.99, ws_prog - 1.0))
                            choose_bid = bool(bid_at_bbo and not bid_pre_pulled and (not (ask_at_bbo and not ask_pre_pulled) or move_bps <= 0.0))
                            if choose_bid and resting_bid is not None:
                                fill_half_sp_bps = max(0.0, ((mid - resting_bid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                                raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                                fill_notional = (
                                    raw_bid_sz * resting_bid
                                    if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                                    else float(coin_params.base_order_usd)
                                )
                                fills_delta = 1
                                bid_fill_d = 1
                                non_adverse_fills_delta = 1
                                adverse_fills_delta = 0
                                adverse_cost_bps = max(0.0, -move_bps) * 0.25
                            elif resting_ask is not None:
                                fill_half_sp_bps = max(0.0, ((resting_ask - mid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                                raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                                fill_notional = (
                                    raw_ask_sz * resting_ask
                                    if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                                    else float(coin_params.base_order_usd)
                                )
                                fills_delta = 1
                                ask_fill_d = 1
                                non_adverse_fills_delta = 1
                                adverse_fills_delta = 0
                                adverse_cost_bps = max(0.0, move_bps) * 0.25
                        else:
                            ws_touch_prog[coin] = ws_prog

        quoted_half_sp_bps = (
            ((dec.ask_px - dec.bid_px) / (2.0 * mid)) * 1e4
            if (dec.bid_px is not None and dec.ask_px is not None and mid > 0.0 and dec.ask_px >= dec.bid_px)
            else half_sp_bps
        )
        eff_fill_sp_bps = fill_half_sp_bps if fills_delta > 0 else quoted_half_sp_bps
        realized_markout_bps = eff_fill_sp_bps - eff_maker_fee - adverse_cost_bps

        prev_fills = int(prev_s.get("fills_count") or 0)
        new_fills = prev_fills + fills_delta
        prev_fill_vol = (
            float(prev_s["cum_fill_notional_usd"])
            if prev_s.get("cum_fill_notional_usd") is not None
            else (float(prev_fills) * float(coin_params.base_order_usd))
        )
        new_fill_vol = prev_fill_vol + fill_notional
        prev_mk = float(prev_s["vw_markout_5s_bps"]) if prev_s.get("vw_markout_5s_bps") is not None else 0.0
        alpha_ewma = 0.20
        base_ewma_mk = (
            eff_prev_ewma_mk_ws
            if (prev_s.get("ewma_markout_bps") is not None or eff_prev_ewma_mk_ws != prev_mk_for_pause)
            else prev_mk
        )
        new_ewma_mk = (
            ((1.0 - alpha_ewma) * base_ewma_mk + alpha_ewma * realized_markout_bps)
            if fills_delta > 0
            else base_ewma_mk
        )
        if (
            pause_reason is None
            and coin_params.paper_adverse_pause_bps < 0.0
            and new_fills >= 6
            and new_ewma_mk <= coin_params.paper_adverse_pause_bps
            and not (
                coin_params.paper_adverse_pause_cooldown_min > 0.0
                and (float(prev_s.get("net_pnl_usd") or 0.0) > 0.0 and tkan_alpha_ic >= 0.10)
            )
        ):
            pause_reason = (
                f"adverse_markout_pause:{new_ewma_mk:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"
            )
            if next_adv_pause_since_ws is None:
                next_adv_pause_since_ws = obs_ms

        inv_mtm_pnl = prev_inv_usd * (move_bps / 1e4)
        prev_fund_wm_ws = max(
            int(ws_funding_watermarks.get(coin) or 0),
            int(prev_s.get("last_funding_accrual_ms") or 0),
            int(prev_s.get("observed_at_ms") or 0),
        )
        settled_h_ws = (
            settled_hours_between(prev_fund_wm_ws, obs_ms, cap_hours=24.0)
            if (prev_fund_wm_ws > 0 and obs_ms > prev_fund_wm_ws)
            else 0.0
        )
        next_fund_wm_ws = max(prev_fund_wm_ws, obs_ms)
        ws_funding_watermarks[coin] = next_fund_wm_ws
        funding_pnl_ws = (
            -prev_inv_usd * (coin_funding_1h_bps * 1e-4) * settled_h_ws
            if (abs(prev_inv_usd) > 1e-6 and settled_h_ws > 0.0 and coin_funding_1h_bps != 0.0)
            else 0.0
        )
        if is_dropped and abs(prev_inv_usd) > 1e-6:
            unwind_notional = abs(prev_inv_usd)
            unwind_fee_bps = 0.90 if coin_hip3_growth else 4.50
            spread_cap_delta = -unwind_notional * (book_half_sp_bps / 1e4)
            adv_sel_delta = 0.0
            maker_fee_delta = -unwind_notional * (unwind_fee_bps / 1e4)
            new_inv_usd = 0.0
        else:
            spread_cap_delta = fill_notional * (eff_fill_sp_bps / 1e4)
            adv_sel_delta = -fill_notional * (adverse_cost_bps / 1e4)
            maker_fee_delta = -fill_notional * (eff_maker_fee / 1e4)
            inv_delta = 0.0
            if bid_fill_d > 0:
                inv_delta += fill_notional
            if ask_fill_d > 0:
                inv_delta -= fill_notional
            # Preserve exact executed inventory (never silently clamp away executed fill exposure)
            new_inv_usd = prev_inv_usd + inv_delta
        tick_coin_pnl = spread_cap_delta + adv_sel_delta + maker_fee_delta + inv_mtm_pnl + funding_pnl_ws
        pending_pnl_total += tick_coin_pnl

        if fills_delta > 0 and pause_reason is None and not is_dropped:
            # Recompute replacement quotes from updated post-fill inventory & markout so skew and
            # max-inventory side disablement reflect the fill before installing replacement quotes.
            dec = compute_as_quotes(
                book,
                AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
                inventory_sz=new_inv_usd / mid,
                sigma_tau_bps=sig_tau,
                params=coin_params,
                toxicity_mult=eff_tox_mult_ws,
                lead_impulse_bps=lead_impulse_bps,
                funding_overlay_bps=coin_funding_overlay_bps,
                funding_rate_1h_bps=coin_funding_1h_bps,
                signed_vpin=signed_vpin,
                rolling_markout_5s_bps=new_ewma_mk,
                tkan_tilt_bps=tkan_tilt_bps,
                tkan_decayed=tkan_decayed,
                liq_cascade_bias=coin_liq_bias,
                depth_toxicity_bps=depth_tox_bps,
                calibrated_min_half_spread_bps=eff_cal_floor,
                rolling_median_half_spread_bps=ref_med_half_bps,
                session_vol_mult=sess_vol_mult_ws,
                btc_dvol=cur_btc_dvol,
                btc_dvol_24h_ratio=cur_btc_dvol_ratio,
                h6_stress_bias=float((h6_stress_biases or {}).get(coin) or 0.0),
            )
            if dec.halt_reason is not None:
                pause_reason = dec.halt_reason

        need_refresh = False
        if cur_q is None:
            need_refresh = pause_reason is None and (dec.bid_px is not None or dec.ask_px is not None)
        else:
            age_ms = max(1.0, float(obs_ms - int(cur_q["placed_ms"])))
            if pause_reason is not None or lead_pulled or age_ms >= eff_refresh_ms or fills_delta > 0:
                _record_quote_lifetime(coin, age_ms)
                need_refresh = True
            else:
                bid_changed = should_requote_side(
                    dec.bid_px,
                    dec.bid_sz,
                    (cur_q["bid_px"], cur_q["bid_sz"]) if cur_q.get("bid_px") is not None else None,
                    mid_px=mid,
                    threshold_bps=coin_params.requote_threshold_bps,
                )
                ask_changed = should_requote_side(
                    dec.ask_px,
                    dec.ask_sz,
                    (cur_q["ask_px"], cur_q["ask_sz"]) if cur_q.get("ask_px") is not None else None,
                    mid_px=mid,
                    threshold_bps=coin_params.requote_threshold_bps,
                )
                if bid_changed or ask_changed:
                    _record_quote_lifetime(coin, age_ms)
                    need_refresh = True

        placed_replacement = False
        if need_refresh:
            if pause_reason is None and (dec.bid_px is not None or dec.ask_px is not None):
                resting_quotes[coin] = {
                    "bid_px": dec.bid_px,
                    "bid_sz": dec.bid_sz,
                    "ask_px": dec.ask_px,
                    "ask_sz": dec.ask_sz,
                    "placed_mid": mid,
                    "half_sp_bps": half_sp_bps,
                    "placed_ms": obs_ms,
                    "placed_mono": time.monotonic(),
                    "bid_queue_ahead_sz": (
                        float(book.bid_sz1)
                        if (dec.bid_px is not None and abs(dec.bid_px - best_bid) <= max(1e-9, best_bid * 1e-6))
                        else 0.0
                    ),
                    "ask_queue_ahead_sz": (
                        float(book.ask_sz1)
                        if (dec.ask_px is not None and abs(dec.ask_px - best_ask) <= max(1e-9, best_ask * 1e-6))
                        else 0.0
                    ),
                    "bid_trade_vol_at_px": 0.0,
                    "ask_trade_vol_at_px": 0.0,
                }
                placed_replacement = True
            else:
                resting_quotes.pop(coin, None)

        quote_lifetime_p50_ms = (
            round(float(np.median(lifetimes_by_coin[coin])), 1)
            if lifetimes_by_coin.get(coin)
            else round(eff_refresh_ms, 1)
        )

        new_mk = (
            ((prev_mk * prev_fill_vol) + (realized_markout_bps * fill_notional)) / new_fill_vol
            if (fill_notional > 0.0 and new_fill_vol > 0.0)
            else prev_mk
        )
        mk_1s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(1.0 / 5.0))
        mk_15s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(15.0 / 5.0))
        mk_30s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(30.0 / 5.0))
        mk_60s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(60.0 / 5.0))

        def _upd_ws_mk(key: str, cur_v: float) -> float:
            raw_prev = prev_s.get(key)
            if raw_prev is not None:
                pv = float(raw_prev)
            else:
                pv = prev_mk if prev_fill_vol > 0.0 else 0.0
            if fill_notional > 0.0 and new_fill_vol > 0.0:
                return round(((pv * prev_fill_vol) + (cur_v * fill_notional)) / new_fill_vol, 3)
            return round(pv, 3)

        prev_bid_q = int(prev_s.get("bid_quotes_count") or 0) + (1 if (placed_replacement and dec.bid_px is not None) else 0)
        prev_ask_q = int(prev_s.get("ask_quotes_count") or 0) + (1 if (placed_replacement and dec.ask_px is not None) else 0)
        new_bid_fills = int(prev_s.get("bid_fills_count") or 0) + bid_fill_d
        new_ask_fills = int(prev_s.get("ask_fills_count") or 0) + ask_fill_d
        lead_pulls_delta = 1 if lead_pulled else 0
        prev_pulls = int(prev_s.get("lead_pulls_count") or 0)
        new_pulls = prev_pulls + lead_pulls_delta
        prev_saved = float(prev_s.get("lead_pull_saved_bps") or 0.0)
        if lead_pulls_delta > 0:
            saved_this = max(0.0, abs(lead_impulse_bps) - half_sp_bps)
            new_saved_bps = round(((prev_saved * prev_pulls) + saved_this) / max(new_pulls, 1), 3)
        else:
            new_saved_bps = round(prev_saved, 3)

        synth_key_ws = "synthetic_vw_markout_60s_bps" if prev_s.get("synthetic_vw_markout_60s_bps") is not None else "vw_markout_60s_bps"
        synth_ws_60s = _upd_ws_mk(synth_key_ws, mk_60s)
        ws_new_pending_60s: list[tuple[str, float, float, float, int]] = []
        if not is_dropped and fills_delta > 0 and fill_notional > 0.0:
            side_tot = max(1, int(bid_fill_d) + int(ask_fill_d))
            if bid_fill_d > 0:
                f_px_b = float((cur_q or {}).get("bid_px") or (dec.bid_px or mid * (1.0 - eff_fill_sp_bps / 1e4)))
                ws_new_pending_60s.append(("bid", f_px_b, fill_notional * (bid_fill_d / side_tot), eff_maker_fee, int(bid_fill_d)))
            if ask_fill_d > 0:
                f_px_a = float((cur_q or {}).get("ask_px") or (dec.ask_px or mid * (1.0 + eff_fill_sp_bps / 1e4)))
                ws_new_pending_60s.append(("ask", f_px_a, fill_notional * (ask_fill_d / side_tot), eff_maker_fee, int(ask_fill_d)))
        ws_mk60_fields = _resolve_and_record_pending_60s_markouts(
            prev_s,
            now_ms=obs_ms,
            mid_px=mid,
            new_fills=ws_new_pending_60s,
            synthetic_vw_60s_bps=synth_ws_60s,
        )
        ws_challengers = _update_model_challengers(
            prev_s,
            mid_px=mid,
            microprice_px=book.microprice,
            tkan_tilt_bps=tkan_tilt_bps,
            half_sp_bps=half_sp_bps,
            eff_maker_fee=eff_maker_fee,
            move_bps=move_bps,
            adverse_cost_bps=adverse_cost_bps,
            order_usd=(fill_notional / max(1, fills_delta)) if (fill_notional > 0.0 and fills_delta > 0) else coin_params.base_order_usd,
            non_adverse_fills_delta=non_adverse_fills_delta,
            active_quoting=(pause_reason is None and not is_dropped),
            had_resting_quote=(cur_q is not None and not is_dropped),
            quote_replaced=placed_replacement,
        )

        summaries[coin] = {
            "coin": coin,
            "fills_count": new_fills,
            "cum_fill_notional_usd": round(new_fill_vol, 4),
            "adverse_fills_count": int(prev_s.get("adverse_fills_count") or 0) + adverse_fills_delta,
            "non_adverse_fills_count": int(prev_s.get("non_adverse_fills_count") or 0) + non_adverse_fills_delta,
            "vw_markout_1s_bps": _upd_ws_mk("vw_markout_1s_bps", mk_1s),
            "vw_markout_5s_bps": round(new_mk, 3),
            "vw_markout_15s_bps": _upd_ws_mk("vw_markout_15s_bps", mk_15s),
            "vw_markout_30s_bps": _upd_ws_mk("vw_markout_30s_bps", mk_30s),
            **ws_mk60_fields,
            "model_challengers": ws_challengers,
            "ewma_markout_bps": round(new_ewma_mk, 4),
            "ewma_kappa": round(float(prev_s.get("ewma_kappa") or (cal_coin or {}).get("kappa_per_bp") or eff_params.kappa), 4),
            "net_pnl_usd": round(float(prev_s.get("net_pnl_usd") or 0.0) + tick_coin_pnl, 4),
            "cum_spread_capture_usd": round(float(prev_s.get("cum_spread_capture_usd") or 0.0) + spread_cap_delta, 4),
            "cum_adverse_selection_usd": round(float(prev_s.get("cum_adverse_selection_usd") or 0.0) + adv_sel_delta, 4),
            "cum_inventory_mtm_usd": round(float(prev_s.get("cum_inventory_mtm_usd") or 0.0) + inv_mtm_pnl, 4),
            "cum_maker_fees_usd": round(float(prev_s.get("cum_maker_fees_usd") or 0.0) + maker_fee_delta, 4),
            "cum_funding_usd": round(float(prev_s.get("cum_funding_usd") or 0.0) + funding_pnl_ws, 4),
            "bid_quotes_count": prev_bid_q,
            "ask_quotes_count": prev_ask_q,
            "bid_fills_count": new_bid_fills,
            "ask_fills_count": new_ask_fills,
            "fill_ratio_bid_pct": round((new_bid_fills / prev_bid_q) * 100.0, 2) if prev_bid_q > 0 else 0.0,
            "fill_ratio_ask_pct": round((new_ask_fills / prev_ask_q) * 100.0, 2) if prev_ask_q > 0 else 0.0,
            "quote_lifetime_p50_ms": quote_lifetime_p50_ms,
            "quote_lifetimes_ms": list(lifetimes_by_coin[coin][-32:]),
            "lead_pull_saved_bps": new_saved_bps,
            "avg_half_spread_bps": round(eff_fill_sp_bps, 2),
            "inventory_usd": round(new_inv_usd, 2),
            "arrival_progress": round(float(ws_touch_prog.get(coin, 0.0)), 4),
            "calibrated_adverse_bps": round(cal_adverse_cap, 3),
            "depth_toxicity_bps": round(depth_tox_bps, 4),
            "lead_active": lead_active,
            "lead_basis_bps": round(float(guard.basis_bps(coin)), 4) if guard.basis_bps(coin) is not None else None,
            "lead_basis_updated_ms": obs_ms if lead_active else int(prev_s.get("lead_basis_updated_ms") or 0),
            "lead_impulse_bps": round(lead_impulse_bps, 4),
            "lead_pulls_count": new_pulls,
            "liq_cascade_bias": round(coin_liq_bias, 4),
            "funding_apr_pct": round(coin_funding_apr, 2),
            "funding_rate_1h_bps": round(coin_funding_1h_bps, 4),
            "maker_fee_bps": round(eff_maker_fee, 4),
            "hip3_growth_mode": coin_hip3_growth,
            "is_growth_mode": coin_hip3_growth,
            "paused": bool(pause_reason is not None),
            "halt_reason": pause_reason,
            "adverse_pause_since_ms": (
                (next_adv_pause_since_ws if next_adv_pause_since_ws is not None else (int(prev_s.get("adverse_pause_since_ms") or 0) or obs_ms))
                if _is_recoverable_adverse_pause_reason(pause_reason)
                else None
            ),
            "adverse_recovery_until_fills": (
                next_adv_recovery_until_ws
                if (
                    next_adv_recovery_until_ws is not None
                    and not _is_recoverable_adverse_pause_reason(pause_reason)
                    and new_fills < next_adv_recovery_until_ws
                )
                else None
            ),
            "calibration_age_min": cal_age_min,
            "calibration_stale": cal_stale,
            "last_mid_px": round(mid, 6),
            "last_fair_px": round(dec.fair_px, 6),
            "last_bid_px": dec.bid_px,
            "last_ask_px": dec.ask_px,
            "observed_at_ms": obs_ms,
            "last_funding_accrual_ms": next_fund_wm_ws,
            "tkan_observed_at_ms": obs_ms,
            "updated_at_utc": obs_utc,
            "tkan_weights_loaded": bool(eng is not None and eng.forecaster.is_fitted),
            "tkan_warmup_pct": tkan_warmup_pct,
            "tkan_tilt_bps": round(tkan_tilt_bps, 4),
            "tkan_alpha_ic": round(tkan_alpha_ic, 4),
            "tkan_confidence_scale": round(tkan_confidence_scale, 4),
            "tkan_decayed": bool(tkan_decayed),
            **(
                {
                    "tkan_inference_p99_us": round(float(np.percentile(tkan_latencies_by_coin[coin], 99)), 2),
                    "tkan_inference_p50_us": round(float(np.percentile(tkan_latencies_by_coin[coin], 50)), 2),
                    "tkan_inference_latencies_us": list(tkan_latencies_by_coin[coin][-64:]),
                }
                if tkan_latencies_by_coin.get(coin)
                else {}
            ),
            **({"tkan_state": tkan_state_out} if tkan_state_out is not None else {}),
        }

    def _handle_ws_msg(msg: dict[str, Any]) -> None:
        channel = msg.get("channel")
        data = msg.get("data")
        now_ms_fallback = int(time.time() * 1000)
        if channel == "lead_ref" and isinstance(data, dict):
            c_ref = str(data.get("coin") or "").strip()
            ref_mid = float(data.get("mid_px") or 0.0)
            ref_ts = int(data.get("time") or now_ms_fallback)
            if c_ref and ref_mid > 0.0 and math.isfinite(ref_mid):
                guard.update_reference(c_ref, ref_ts, ref_mid)
            return
        if channel == "l2Book" and isinstance(data, dict):
            c_name = str(data.get("coin") or "").strip()
            snap = parse_l2_snapshot(c_name, data, now_ms=now_ms_fallback)
            if snap is not None:
                prev_imb5[c_name] = snap.imbalance5
                _process_book(snap)
                if ws_messages is not None:
                    _sweep_expired_resting_quotes(now_ms=int(snap.observed_ms), exclude_coin=c_name)
        elif channel == "bbo" and isinstance(data, dict):
            c_name = str(data.get("coin") or "").strip()
            snap = parse_bbo_snapshot(c_name, data, prev_imbalance5=prev_imb5.get(c_name, 0.0), now_ms=now_ms_fallback)
            if snap is not None:
                _process_book(snap)
                if ws_messages is not None:
                    _sweep_expired_resting_quotes(now_ms=int(snap.observed_ms), exclude_coin=c_name)
        elif channel == "trades" and isinstance(data, list):
            for tr in data:
                if not isinstance(tr, dict):
                    continue
                c_name = str(tr.get("coin") or "").strip()
                if c_name not in vpins:
                    continue
                try:
                    t_px = float(tr.get("px") or 0.0)
                    t_sz = float(tr.get("sz") or 0.0)
                    t_ms = int(tr.get("time") or now_ms_fallback)
                except (TypeError, ValueError):
                    continue
                if t_px > 0.0 and t_sz > 0.0 and math.isfinite(t_px) and math.isfinite(t_sz):
                    tr_side_raw = str(tr.get("side") or "")
                    vpins[c_name].update(t_ms, tr_side_raw, t_px * t_sz)
                    rq_t = resting_quotes.get(c_name)
                    if rq_t is not None and t_ms >= int(rq_t.get("placed_ms") or 0):
                        tr_side_u = tr_side_raw.upper()
                        r_bid_t = rq_t.get("bid_px")
                        r_ask_t = rq_t.get("ask_px")
                        if tr_side_u in {"A", "S", "SELL"} and r_bid_t is not None and t_px <= float(r_bid_t) + 1e-12:
                            rq_t["bid_trade_vol_at_px"] = float(rq_t.get("bid_trade_vol_at_px") or 0.0) + t_sz
                        elif tr_side_u in {"B", "BUY"} and r_ask_t is not None and t_px >= float(r_ask_t) - 1e-12:
                            rq_t["ask_trade_vol_at_px"] = float(rq_t.get("ask_trade_vol_at_px") or 0.0) + t_sz

    flush_lock = asyncio.Lock()
    flush_task: asyncio.Task[dict[str, Any]] | None = None
    pending_parquet_rows: list[dict[str, Any]] = []
    parquet_flushes_completed = 0

    async def _flush_async(*, write_parquet: bool = False) -> dict[str, Any]:
        nonlocal pending_pnl_total, flushes_completed, parquet_flushes_completed
        async with flush_lock:
            tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in summaries.values() if isinstance(s, dict))
            eq_usd = round(base_cap + tot_pnl, 2)
            snap_ts_ms = int(last_ts_ms if last_ts_ms > 0 else time.time() * 1000)
            obs_utc = datetime.fromtimestamp(snap_ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            snap_tick_pnl = float(pending_pnl_total)
            pending_pnl_total = 0.0
            tot_fees = sum(abs(float(s.get("cum_maker_fees_usd") or 0.0)) for s in summaries.values() if isinstance(s, dict))
            tot_fills = sum(max(0, int(float(s.get("fills_count") or 0))) for s in summaries.values() if isinstance(s, dict))
            pending_parquet_rows.append(
                {
                    "tick_ms": snap_ts_ms,
                    "observed_at_utc": obs_utc,
                    "equity_usd": float(eq_usd),
                    "tick_pnl_usd": round(snap_tick_pnl, 4),
                    "cum_maker_fees_usd": round(tot_fees, 4),
                    "fills_count": tot_fills,
                }
            )
            if len(pending_parquet_rows) > eff_max_tick_rows:
                del pending_parquet_rows[:-eff_max_tick_rows]
            rows_to_write: list[dict[str, Any]] | None = None
            if write_parquet:
                rows_to_write = list(pending_parquet_rows)
                pending_parquet_rows.clear()
            payload_snap: dict[str, Any] = {
                "mode": "paper_ws",
                "build_sha": ws_build_sha,
                "config_hash": ws_config_hash,
                "starting_capital_usd": base_cap,
                "equity_usd": eq_usd,
                "net_pnl_usd": round(tot_pnl, 4),
                "observed_at_ms": snap_ts_ms,
                "observed_at_utc": obs_utc,
                "quote_refresh_ms": eff_refresh_ms,
                "strict_adverse_fills": bool(strict_adverse_fills),
                "ticks_processed": ticks_processed,
                "active_universe": list(eff_coins),
                "tkan_weights_loaded": any(
                    bool(s.get("tkan_weights_loaded")) for s in summaries.values() if isinstance(s, dict)
                ),
                "btc_dvol": cur_btc_dvol,
                "btc_dvol_24h_ratio": cur_btc_dvol_ratio,
                "summaries": copy.deepcopy(summaries),
            }
            mons_snap = {c: eng.monitor.to_dict() for c, eng in engines.items()}
            models_snap = {c: fc.to_dict() for c, fc in tkan_map.items() if fc.is_fitted} if tkan_map else None
            warmup_snap = {c: list(v) for c, v in tkan_warmup_map.items()} if tkan_warmup_map else None
            await asyncio.to_thread(
                _flush_mm_paper_state_atomic,
                out_dir,
                payload=payload_snap,
                tick_ms=snap_ts_ms,
                obs_utc=obs_utc,
                equity_usd=eq_usd,
                tick_pnl_total=snap_tick_pnl,
                monitors_to_save=mons_snap,
                models_to_save=models_snap,
                warmup_map=warmup_snap,
                write_parquet=write_parquet,
                tick_rows=rows_to_write,
                max_tick_rows=eff_max_tick_rows,
            )
            flushes_completed += 1
            if write_parquet:
                parquet_flushes_completed += 1
            return payload_snap

    def _schedule_background_flush(*, write_parquet: bool) -> bool:
        nonlocal flush_task
        if flush_task is not None:
            if not flush_task.done():
                return False
            if not flush_task.cancelled():
                _ = flush_task.exception()
        flush_task = asyncio.create_task(_flush_async(write_parquet=write_parquet))
        return True

    started_mono = time.monotonic()
    last_flush_mono = started_mono
    last_parquet_flush_mono = started_mono
    last_ref_refresh_mono = started_mono
    last_funding_refresh_mono = started_mono
    last_dvol_refresh_mono = started_mono
    eff_ref_refresh_sec = max(0.5, float(cex_ref_refresh_sec))
    eff_funding_refresh_sec = max(5.0, float(funding_refresh_sec))
    eff_dvol_refresh_sec = max(0.05, float(dvol_refresh_sec))
    ref_refresh_task: asyncio.Task[None] | None = None
    funding_refresh_task: asyncio.Task[None] | None = None
    dvol_refresh_task: asyncio.Task[None] | None = None
    deadline_mono = (started_mono + float(duration_sec)) if float(duration_sec) > 0.0 else None

    async def _refresh_refs_async() -> None:
        if cex_mids_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(cex_mids_refresher)
        except Exception:
            return
        if isinstance(fresh, dict):
            ref_now_ms = int(time.time() * 1000)
            for ref_c, ref_px in fresh.items():
                try:
                    rf = float(ref_px)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(rf) and rf > 0.0:
                    guard.update_reference(str(ref_c), ref_now_ms, rf)

    def _schedule_ref_refresh() -> bool:
        nonlocal ref_refresh_task
        if cex_mids_refresher is None:
            return False
        if ref_refresh_task is not None:
            if not ref_refresh_task.done():
                return False
            if not ref_refresh_task.cancelled():
                _ = ref_refresh_task.exception()
        ref_refresh_task = asyncio.create_task(_refresh_refs_async())
        return True

    async def _refresh_funding_async() -> None:
        if funding_apr_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(funding_apr_refresher)
        except Exception:
            return
        if isinstance(fresh, dict):
            for f_c, f_apr in fresh.items():
                try:
                    fv = float(f_apr)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    live_funding_apr[str(f_c)] = fv

    def _schedule_funding_refresh() -> bool:
        nonlocal funding_refresh_task
        if funding_apr_refresher is None:
            return False
        if funding_refresh_task is not None:
            if not funding_refresh_task.done():
                return False
            if not funding_refresh_task.cancelled():
                _ = funding_refresh_task.exception()
        funding_refresh_task = asyncio.create_task(_refresh_funding_async())
        return True

    async def _refresh_dvol_async() -> None:
        nonlocal cur_btc_dvol, cur_btc_dvol_ratio
        if btc_dvol_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(btc_dvol_refresher)
        except Exception:
            return
        if isinstance(fresh, tuple) and len(fresh) == 2:
            raw_dv, raw_rt = fresh
            next_dv = float(raw_dv) if (raw_dv is not None and math.isfinite(float(raw_dv)) and float(raw_dv) > 0.0) else None
            next_rt = float(raw_rt) if (raw_rt is not None and math.isfinite(float(raw_rt)) and float(raw_rt) > 0.0) else None
            cur_btc_dvol = next_dv
            cur_btc_dvol_ratio = next_rt

    def _schedule_dvol_refresh() -> bool:
        nonlocal dvol_refresh_task
        if btc_dvol_refresher is None:
            return False
        if dvol_refresh_task is not None:
            if not dvol_refresh_task.done():
                return False
            if not dvol_refresh_task.cancelled():
                _ = dvol_refresh_task.exception()
        dvol_refresh_task = asyncio.create_task(_refresh_dvol_async())
        return True

    try:
        if ws_messages is not None:
            for msg in ws_messages:
                if stop_event is not None and stop_event.is_set():
                    break
                now_m_pre = time.monotonic()
                if btc_dvol_refresher is not None and (now_m_pre - last_dvol_refresh_mono) >= eff_dvol_refresh_sec:
                    await _refresh_dvol_async()
                    last_dvol_refresh_mono = time.monotonic()
                if isinstance(msg, dict):
                    _handle_ws_msg(msg)
                now_m = time.monotonic()
                if now_m - last_flush_mono >= eff_flush_sec:
                    do_pq = (now_m - last_parquet_flush_mono) >= eff_parquet_flush_sec
                    await _flush_async(write_parquet=do_pq)
                    last_flush_mono = now_m
                    if do_pq:
                        last_parquet_flush_mono = now_m
        else:
            import websockets

            reconnect_backoff = 0.5
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    break
                try:
                    async with websockets.connect(
                        ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024
                    ) as ws:
                        reconnect_backoff = 0.5
                        for c_sub in ws_coins:
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "bbo", "coin": c_sub}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": c_sub}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": c_sub}}))
                        last_ping = time.monotonic()
                        while True:
                            if stop_event is not None and stop_event.is_set():
                                break
                            now_m = time.monotonic()
                            if deadline_mono is not None and now_m >= deadline_mono:
                                break
                            if now_m - last_ping >= 25.0:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping = now_m
                            if cex_mids_refresher is not None and (now_m - last_ref_refresh_mono) >= eff_ref_refresh_sec:
                                if _schedule_ref_refresh():
                                    last_ref_refresh_mono = now_m
                            if funding_apr_refresher is not None and (now_m - last_funding_refresh_mono) >= eff_funding_refresh_sec:
                                if _schedule_funding_refresh():
                                    last_funding_refresh_mono = now_m
                            if btc_dvol_refresher is not None and (now_m - last_dvol_refresh_mono) >= eff_dvol_refresh_sec:
                                if _schedule_dvol_refresh():
                                    last_dvol_refresh_mono = now_m
                            if now_m - last_flush_mono >= eff_flush_sec:
                                do_pq = (now_m - last_parquet_flush_mono) >= eff_parquet_flush_sec
                                if _schedule_background_flush(write_parquet=do_pq):
                                    last_flush_mono = now_m
                                    if do_pq:
                                        last_parquet_flush_mono = now_m
                            # Drive per-market refresh deadlines independently of ws.recv() timeouts so quiet
                            # books never wait behind busy markets on the shared WebSocket connection.
                            _sweep_expired_resting_quotes(now_ms=int(time.time() * 1000), now_mono=now_m)
                            wait_s = eff_refresh_ms / 1000.0
                            if resting_quotes:
                                next_rem = min(
                                    max(0.005, (eff_refresh_ms / 1000.0) - (now_m - float(rq.get("placed_mono", now_m))))
                                    for rq in resting_quotes.values()
                                )
                                wait_s = min(wait_s, next_rem)
                            if deadline_mono is not None:
                                wait_s = min(wait_s, max(0.01, deadline_mono - now_m))
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=wait_s)
                            except asyncio.TimeoutError:
                                _sweep_expired_resting_quotes(
                                    now_ms=int(time.time() * 1000), now_mono=time.monotonic()
                                )
                                continue
                            try:
                                msg = json.loads(raw)
                            except ValueError:
                                continue
                            if isinstance(msg, dict):
                                _handle_ws_msg(msg)
                            _sweep_expired_resting_quotes(
                                now_ms=int(time.time() * 1000), now_mono=time.monotonic()
                            )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    guard.clear_all()
                    if deadline_mono is not None and time.monotonic() >= deadline_mono:
                        break
                    await asyncio.sleep(min(5.0, reconnect_backoff))
                    reconnect_backoff = min(5.0, reconnect_backoff * 2.0)
    finally:
        if ref_refresh_task is not None:
            await asyncio.gather(ref_refresh_task, return_exceptions=True)
        if funding_refresh_task is not None:
            await asyncio.gather(funding_refresh_task, return_exceptions=True)
        if dvol_refresh_task is not None:
            await asyncio.gather(dvol_refresh_task, return_exceptions=True)
        if flush_task is not None:
            await asyncio.gather(flush_task, return_exceptions=True)
        final_payload = await _flush_async(write_parquet=True)
    final_payload["flushes_completed"] = flushes_completed
    final_payload["parquet_flushes_completed"] = parquet_flushes_completed
    return final_payload

