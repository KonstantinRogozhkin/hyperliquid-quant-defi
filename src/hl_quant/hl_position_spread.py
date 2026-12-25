"""Per-position two-leg price + spread history for the Live Desk deal modal.

The paper engines persist only entry / last leg marks per open position, so the history is assembled
from three read-only sources, in priority order per hour bucket:

1. ``timeline_snapshots[*].px_long / px_short`` recorded by ``stamp_strategy_tick_artifacts`` (exact
   engine marks; available for positions opened after this field was introduced);
2. public hourly candles fetched on demand (Hyperliquid core + HIP-3 ``candleSnapshot``, Lighter
   ``/candles``, Binance / Bybit / OKX 1h klines), cached in-process for a few minutes;
3. the stored entry marks (at ``opened_ms``) and the latest engine marks (at its last tick).

Nothing here signs, trades or reads secrets; all network calls hit public market-data endpoints.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from hl_quant.common.hl_weight import spend_info_weight
from hl_quant.common.http import make_client
from hl_quant.common.io import dict_or_empty
from hl_quant.domain.instruments import cex_symbol
from hl_quant.domain.strategy_registry import position_spread_state_files

HOUR_MS = 3_600_000
MAX_LOOKBACK_MS = 14 * 24 * HOUR_MS
PRE_ENTRY_CONTEXT_MS = 6 * HOUR_MS
CACHE_TTL_S = 300.0
CACHE_MAX_ENTRIES = 256
HTTP_TIMEOUT_S = 6.0

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
LIGHTER_CANDLES_URL = "https://mainnet.zklighter.elliot.ai/api/v1/candles"
BINANCE_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
BYBIT_KLINES_URL = "https://api.bybit.com/v5/market/kline"
OKX_CANDLES_URL = "https://www.okx.com/api/v5/market/history-candles"
ASTER_KLINES_URL = "https://fapi.asterdex.com/fapi/v1/klines"
BITGET_CANDLES_URL = "https://api.bitget.com/api/v2/mix/market/candles"
GATE_CANDLES_URL = "https://api.gateio.ws/api/v4/futures/usdt/candlesticks"
MEXC_KLINES_URL = "https://contract.mexc.com/api/v1/contract/kline"
KRAKEN_CHARTS_URL = "https://futures.kraken.com/api/charts/v1/mark"
PHEMEX_KLINES_URL = "https://api.phemex.com/exchange/public/md/v2/kline/last"
DYDX_CANDLES_URL = "https://indexer.dydx.trade/v4/candles/perpetualMarkets"
DERIBIT_CHART_URL = "https://www.deribit.com/api/v2/public/get_tradingview_chart_data"

STRATEGY_STATE_FILES: dict[str, str] = position_spread_state_files()

_NON_FETCHABLE_DEX_PREFIXES = frozenset({"extended", "paradex", "variational", "grvt"})

_AUTOPILOT_RESERVE_KEY_ALIASES: dict[str, str] = {
    "tier0_lending_reserve": "tier0_lending_reserve",
    "hlp_savings_reserve": "hlp_savings_reserve",
    "hlp_vault": "hlp_savings_reserve",
    "hyperevm_yield_stack": "hyperevm_yield_stack",
}

_AUTOPILOT_RESERVE_PATTERNS: dict[str, re.Pattern[str]] = {
    "tier0_lending_reserve": re.compile(
        r"^(?:tier0_lending_reserve|(?:savings\s*/\s*)?tier-0 lending(?:\s*\(\d+(?:\.\d+)?%\))?)$",
        re.IGNORECASE,
    ),
    "hlp_savings_reserve": re.compile(
        r"^(?:hlp_savings_reserve|hlp_vault|hlp (?:savings|reserve)(?:\s*\((?:<=)?\d+(?:\.\d+)?%\))?)$",
        re.IGNORECASE,
    ),
    "hyperevm_yield_stack": re.compile(
        r"^(?:hyperevm_yield_stack|hyperevm yield(?:\s+stack)?(?:\s*\((?:<=)?\d+(?:\.\d+)?%\))?)$",
        re.IGNORECASE,
    ),
}

FetchCloses = Callable[[str, str, int, int], dict[int, float]]


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _pos_px(v: Any) -> float | None:
    out = _f(v)
    return out if out is not None and out > 0.0 else None


def _hour(ts_ms: int) -> int:
    return (int(ts_ms) // HOUR_MS) * HOUR_MS


# --------------------------------------------------------------------------- leg marks (also used by telemetry)


def extract_leg_marks(pos: dict[str, Any]) -> dict[str, float] | None:
    """Return ``{"px_long", "px_short"}`` from whatever leg-mark fields a paper position carries."""
    if not isinstance(pos, dict):
        return None
    long_px: float | None = None
    short_px: float | None = None
    if pos.get("last_long_px") is not None or pos.get("last_short_px") is not None:
        long_px, short_px = _pos_px(pos.get("last_long_px")), _pos_px(pos.get("last_short_px"))
    elif pos.get("last_hl_px") is not None and (
        pos.get("last_cex_px") is not None or pos.get("last_other_px") is not None or pos.get("last_lt_px") is not None
    ):
        hl_px = _pos_px(pos.get("last_hl_px"))
        other_px = _pos_px(pos.get("last_cex_px") or pos.get("last_other_px") or pos.get("last_lt_px"))
        short_hl = (_f(pos.get("hl_sign"), -1.0) or -1.0) < 0.0
        long_px, short_px = (other_px, hl_px) if short_hl else (hl_px, other_px)
    elif pos.get("last_px_a") is not None and pos.get("last_px_b") is not None:
        a_px, b_px = _pos_px(pos.get("last_px_a")), _pos_px(pos.get("last_px_b"))
        long_a = (_f(pos.get("sign_a"), 1.0) or 1.0) >= 0.0
        long_px, short_px = (a_px, b_px) if long_a else (b_px, a_px)
    elif pos.get("last_spot_px") is not None and pos.get("last_perp_px") is not None:
        spot_px, perp_px = _pos_px(pos.get("last_spot_px")), _pos_px(pos.get("last_perp_px"))
        # forward = long spot / short perp; reverse = short (borrowed) spot / long perp
        long_px, short_px = (perp_px, spot_px) if pos.get("direction") == "reverse" else (spot_px, perp_px)
    if long_px is None or short_px is None:
        return None
    return {"px_long": long_px, "px_short": short_px}


# --------------------------------------------------------------------------- leg resolution


def _leg(
    side: str,
    venue: str,
    symbol: str,
    *,
    fetch_venue: str | None,
    fetch_symbol: str | None,
    entry_px: Any,
    last_px: Any,
) -> dict[str, Any]:
    return {
        "side": side,
        "venue": venue,
        "symbol": symbol,
        "fetch_venue": fetch_venue if fetch_symbol else None,
        "fetch_symbol": fetch_symbol,
        "entry_px": _pos_px(entry_px),
        "last_px": _pos_px(last_px),
    }


def _hip3_leg_source(sym: str, dex: str) -> tuple[str, str | None, str | None]:
    """Map a HIP-3 / cross-builder leg (``lighter:158``, ``xyz:NATGAS``, ``BTC``) onto a candle source."""
    raw = str(sym or "").strip()
    prefix, _, rest = raw.partition(":")
    pfx = prefix.lower() if rest else ""
    venue = str(dex or pfx or "hl").strip() or "hl"
    if pfx == "lighter":
        return venue, "lighter", rest if rest.isdigit() else None
    if pfx == "dydx" or venue.lower() == "dydx":
        base = rest or raw
        return venue, "dydx", (base if base.endswith("-USD") else f"{base}-USD") if base else None
    if pfx in _NON_FETCHABLE_DEX_PREFIXES or venue.lower() in _NON_FETCHABLE_DEX_PREFIXES:
        return venue, None, None
    return venue, "hl", raw or None


def _active_autopilot_reserves(state: dict[str, Any]) -> set[str]:
    """Return canonical active reserve sleeve keys present with positive allocation in ``hl_autopilot/state.json``."""
    active: set[str] = set()
    alloc = state.get("sleeve_allocations_usd")
    if isinstance(alloc, dict):
        for key, val in alloc.items():
            canon = _AUTOPILOT_RESERVE_KEY_ALIASES.get(str(key).strip().lower())
            if canon and (_f(val, 0.0) or 0.0) > 0.01:
                active.add(canon)
    weights = state.get("actual_weights")
    if isinstance(weights, dict):
        for key, val in weights.items():
            canon = _AUTOPILOT_RESERVE_KEY_ALIASES.get(str(key).strip().lower())
            if canon and (_f(val, 0.0) or 0.0) > 1e-6:
                active.add(canon)
    sleeves = state.get("sleeves")
    if isinstance(sleeves, list):
        for sl in sleeves:
            if not isinstance(sl, dict):
                continue
            canon = _AUTOPILOT_RESERVE_KEY_ALIASES.get(str(sl.get("name") or "").strip().lower())
            if not canon:
                continue
            alloc_u = _f(sl.get("allocation_usd"), 0.0) or 0.0
            w_pct = _f(sl.get("actual_weight_pct"), 0.0) or 0.0
            if alloc_u > 0.01 or w_pct > 1e-4:
                active.add(canon)
    return active


def _is_active_autopilot_reserve(state: dict[str, Any], symbol: str) -> bool:
    sym_clean = str(symbol or "").strip()
    if not sym_clean:
        return False
    for canon in _active_autopilot_reserves(state):
        pat = _AUTOPILOT_RESERVE_PATTERNS.get(canon)
        if pat is not None and pat.match(sym_clean):
            return True
    return False


def _cross_dex_other_source(
    other_dex: str,
    symbol: str,
    pos: dict[str, Any],
    state: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve candle venue & fetch symbol for the non-HL leg of a ``cross_dex_paper`` position."""
    other_low = str(other_dex or "").strip().lower()
    raw_oth = str(pos.get("raw_other_symbol") or "").strip()
    base = str(pos.get("coin") or symbol).strip()
    if other_low == "aster":
        sym_aster = raw_oth or (cex_symbol(base) if base else "")
        return ("aster", sym_aster) if sym_aster else (None, None)
    if other_low == "dydx":
        sym_dydx = raw_oth or ((base if base.endswith("-USD") else f"{base}-USD") if base else "")
        return ("dydx", sym_dydx) if sym_dydx else (None, None)
    if other_low == "lighter":
        mid_raw: Any = pos.get("other_market_id")
        if mid_raw is None or str(mid_raw).strip() == "":
            mid_raw = raw_oth
        if (mid_raw is None or str(mid_raw).strip() == "") and isinstance(state.get("lighter_market_ids"), dict):
            mid_raw = state["lighter_market_ids"].get(symbol) or state["lighter_market_ids"].get(base)
        mid_str = str(mid_raw).strip() if mid_raw is not None else ""
        if mid_str.lower().startswith("lighter:"):
            mid_str = mid_str.split(":", 1)[1].strip()
        return ("lighter", mid_str) if mid_str.isdigit() else (None, None)
    return None, None


def _find_position(raw_positions: Any, symbol: str) -> dict[str, Any] | None:
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_positions, dict):
        items = [(str(v.get("base_symbol") or v.get("coin") or k), v) for k, v in raw_positions.items() if isinstance(v, dict)]
    elif isinstance(raw_positions, list):
        items = [(str(v.get("base_symbol") or v.get("coin") or ""), v) for v in raw_positions if isinstance(v, dict)]
    for key, pos in items:
        if key == symbol:
            return pos
    return None


def resolve_position(state: dict[str, Any], strategy_id: str, symbol: str, *, data_root: Path | None = None) -> dict[str, Any] | None:
    """Describe one open position's legs from a paper strategy ``state.json`` (``None`` if not found)."""
    if not isinstance(state, dict):
        return None

    if strategy_id == "autopilot":
        coin = symbol[: -len(" (CTA)")].strip() if symbol.endswith(" (CTA)") else ""
        cta = dict_or_empty(state.get("cta_state"))
        weights = dict_or_empty(cta.get("weights"))
        if not coin:
            if not _is_active_autopilot_reserve(state, symbol):
                return None
            return {"kind": "reserve", "symbol": symbol, "direction": "", "legs": [], "opened_ms": None, "pos": {}}
        w = _f(weights.get(coin), 0.0) or 0.0
        if abs(w) < 1e-4:
            return None
        opened_map = dict_or_empty(cta.get("leg_opened_ms"))
        last_closes = dict_or_empty(cta.get("last_closes"))
        side = "long" if w > 0 else "short"
        return {
            "kind": "single",
            "symbol": symbol,
            "direction": f"{'Long' if w > 0 else 'Short'} Perp TSMOM",
            "opened_ms": int(_f(opened_map.get(coin), 0.0) or 0) or None,
            "legs": [_leg(side, "hl", coin, fetch_venue="hl", fetch_symbol=coin, entry_px=None, last_px=last_closes.get(coin))],
            "pos": {},
        }

    pos = _find_position(state.get("positions"), symbol)
    if pos is None:
        return None
    opened_ms = int(_f(pos.get("opened_ms"), 0.0) or 0) or None
    base = {"symbol": symbol, "direction": str(pos.get("direction") or ""), "opened_ms": opened_ms, "pos": pos}

    if strategy_id == "hip3_paper":
        s_venue, s_fv, s_fs = _hip3_leg_source(str(pos.get("short_symbol") or ""), str(pos.get("short_dex") or ""))
        l_venue, l_fv, l_fs = _hip3_leg_source(str(pos.get("long_symbol") or ""), str(pos.get("long_dex") or ""))
        legs = [
            _leg("long", l_venue, str(pos.get("long_symbol") or ""), fetch_venue=l_fv, fetch_symbol=l_fs,
                 entry_px=pos.get("entry_long_px"), last_px=pos.get("last_long_px")),
            _leg("short", s_venue, str(pos.get("short_symbol") or ""), fetch_venue=s_fv, fetch_symbol=s_fs,
                 entry_px=pos.get("entry_short_px"), last_px=pos.get("last_short_px")),
        ]
        return {**base, "kind": "same_asset", "legs": legs}

    if strategy_id == "cex_dex_paper":
        venue = str(pos.get("cex_venue") or "").lower()
        hl_coin = str(pos.get("coin") or symbol)
        cex_sym = str(pos.get("cex_raw_symbol") or "") or None
        hl_leg_args = {"fetch_venue": "hl", "fetch_symbol": hl_coin, "entry_px": pos.get("entry_hl_mark_px"), "last_px": pos.get("last_hl_px")}
        cex_leg_args = {"fetch_venue": venue if (cex_sym and venue in SUPPORTED_CANDLE_VENUES) else None, "fetch_symbol": cex_sym,
            "entry_px": pos.get("entry_cex_mark_px"),
            "last_px": pos.get("last_cex_px"),
        }
        short_hl = (_f(pos.get("hl_sign"), -1.0) or -1.0) < 0.0
        legs = (
            [_leg("long", venue or "cex", cex_sym or hl_coin, **cex_leg_args), _leg("short", "hl", hl_coin, **hl_leg_args)]
            if short_hl
            else [_leg("long", "hl", hl_coin, **hl_leg_args), _leg("short", venue or "cex", cex_sym or hl_coin, **cex_leg_args)]
        )
        return {**base, "kind": "same_asset", "legs": legs}

    if strategy_id == "cross_dex_paper":
        other = str(pos.get("other_dex") or "lighter")
        hl_sym = str(pos.get("raw_hl_symbol") or pos.get("coin") or symbol)
        hl_args = {"fetch_venue": "hl", "fetch_symbol": hl_sym,
                   "entry_px": pos.get("entry_hl_px"), "last_px": pos.get("last_hl_px")}
        oth_fv, oth_fs = _cross_dex_other_source(other, symbol, pos, state)
        oth_args = {"fetch_venue": oth_fv, "fetch_symbol": oth_fs,
                    "entry_px": pos.get("entry_other_px") or pos.get("entry_lt_px"),
                    "last_px": pos.get("last_other_px") or pos.get("last_lt_px")}
        short_hl = (_f(pos.get("hl_sign"), -1.0) or -1.0) < 0.0
        legs = (
            [_leg("long", other, symbol, **oth_args), _leg("short", "hl", hl_sym, **hl_args)]
            if short_hl
            else [_leg("long", "hl", hl_sym, **hl_args), _leg("short", other, symbol, **oth_args)]
        )
        return {**base, "kind": "same_asset", "legs": legs}

    if strategy_id == "stat_arb_paper":
        coin_a, coin_b = str(pos.get("coin_a") or ""), str(pos.get("coin_b") or "")
        if not coin_a or not coin_b:
            parts = symbol.split("/")
            coin_a, coin_b = (parts[0], parts[1]) if len(parts) == 2 else (coin_a, coin_b)
        long_a = (_f(pos.get("sign_a"), 1.0) or 1.0) >= 0.0
        entry_a = _pos_px(pos.get("entry_px_a"))
        entry_b = _pos_px(pos.get("entry_px_b"))
        if entry_a is None or entry_b is None:
            snaps = pos.get("timeline_snapshots")
            if isinstance(snaps, list) and snaps and isinstance(snaps[0], dict):
                snap0 = snaps[0]
                snap_long = _pos_px(snap0.get("px_long"))
                snap_short = _pos_px(snap0.get("px_short"))
                if entry_a is None:
                    entry_a = snap_long if long_a else snap_short
                if entry_b is None:
                    entry_b = snap_short if long_a else snap_long
        leg_a = {"symbol": coin_a, "fetch_symbol": coin_a, "last_px": pos.get("last_px_a"), "entry_px": entry_a}
        leg_b = {"symbol": coin_b, "fetch_symbol": coin_b, "last_px": pos.get("last_px_b"), "entry_px": entry_b}
        lg, sh = (leg_a, leg_b) if long_a else (leg_b, leg_a)
        # Beta-neutral sizing: notional_b = beta * notional_a. Weights are relative to the average leg notional,
        # which is what the payback row reports as ``notional_usd``, so ``bps * notional_usd / 1e4`` is dollars.
        ntl_a, ntl_b = abs(_f(pos.get("notional_a_usd"), 0.0) or 0.0), abs(_f(pos.get("notional_b_usd"), 0.0) or 0.0)
        if ntl_a > 0.0 and ntl_b > 0.0:
            avg = 0.5 * (ntl_a + ntl_b)
            w_a, w_b = ntl_a / avg, ntl_b / avg
        else:
            w_a = w_b = 1.0
        weights = (w_a, w_b) if long_a else (w_b, w_a)
        legs = [_leg("long", "hl", lg["symbol"], fetch_venue="hl", fetch_symbol=lg["fetch_symbol"], entry_px=lg["entry_px"], last_px=lg["last_px"]),
                _leg("short", "hl", sh["symbol"], fetch_venue="hl", fetch_symbol=sh["fetch_symbol"], entry_px=sh["entry_px"], last_px=sh["last_px"])]
        return {**base, "kind": "pair", "legs": legs, "entry_z": _f(pos.get("entry_z")), "leg_weights": weights}

    if strategy_id == "spot_perp_paper":
        reverse = pos.get("direction") == "reverse"
        spot_side, perp_side = ("short", "long") if reverse else ("long", "short")
        spot_pair = str(pos.get("spot_pair") or "").strip()
        if not spot_pair and data_root is not None:
            from hl_quant.hl_scanner_pair_history import _spot_perp_opportunity
            spot_pair = str((_spot_perp_opportunity(Path(data_root), symbol) or {}).get("spot_pair") or "").strip()
        ok_s = bool(spot_pair and (spot_pair.startswith("@") or "/" in spot_pair))
        spot_leg = _leg(spot_side, "hl_spot", spot_pair or symbol, fetch_venue="hl" if ok_s else None, fetch_symbol=spot_pair if ok_s else None, entry_px=pos.get("entry_spot_px"), last_px=pos.get("last_spot_px"))
        perp_leg = _leg(perp_side, "hl", symbol, fetch_venue="hl", fetch_symbol=symbol, entry_px=pos.get("entry_perp_px"), last_px=pos.get("last_perp_px"))
        return {**base, "kind": "same_asset", "legs": [perp_leg, spot_leg] if reverse else [spot_leg, perp_leg]}

    return None


# --------------------------------------------------------------------------- candle fetchers


def _hl_closes(client: httpx.Client, coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
    spend_info_weight((end_ms - start_ms) // HOUR_MS, 60)
    r = client.post(HL_INFO_URL, json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": end_ms}})
    r.raise_for_status()
    rows = r.json()
    return {int(b["t"]): float(b["c"]) for b in rows if isinstance(b, dict) and "t" in b and "c" in b} if isinstance(rows, list) else {}


def _lighter_closes(client: httpx.Client, market_id: str, start_ms: int, end_ms: int) -> dict[int, float]:
    count = max(1, min(500, (end_ms - start_ms) // HOUR_MS + 2))
    r = client.get(LIGHTER_CANDLES_URL, params={"market_id": market_id, "resolution": "1h",
                                                "start_timestamp": start_ms, "end_timestamp": end_ms, "count_back": count})
    r.raise_for_status()
    rows = (r.json() or {}).get("c")
    return {int(b["t"]): float(b["c"]) for b in rows if isinstance(b, dict) and "t" in b and "c" in b} if isinstance(rows, list) else {}


def _binance_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(BINANCE_KLINES_URL, params={"symbol": symbol, "interval": "1h", "startTime": start_ms, "endTime": end_ms, "limit": 1000})
    r.raise_for_status()
    rows = r.json()
    return {int(b[0]): float(b[4]) for b in rows if isinstance(b, list) and len(b) > 4} if isinstance(rows, list) else {}


def _bybit_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(BYBIT_KLINES_URL, params={"category": "linear", "symbol": symbol, "interval": "60", "start": start_ms, "end": end_ms, "limit": 1000})
    r.raise_for_status()
    rows = ((r.json() or {}).get("result") or {}).get("list")
    return {int(b[0]): float(b[4]) for b in rows if isinstance(b, list) and len(b) > 4} if isinstance(rows, list) else {}


def _okx_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    out: dict[int, float] = {}
    after = end_ms + 1
    for _ in range(4):
        r = client.get(OKX_CANDLES_URL, params={"instId": symbol, "bar": "1H", "after": after, "limit": 100})
        r.raise_for_status()
        rows = (r.json() or {}).get("data")
        if not isinstance(rows, list) or not rows:
            break
        for b in rows:
            if isinstance(b, list) and len(b) > 4:
                out[int(b[0])] = float(b[4])
        oldest = min(int(b[0]) for b in rows if isinstance(b, list) and b)
        if oldest <= start_ms:
            break
        after = oldest
    return {t: c for t, c in out.items() if t >= start_ms}


def _aster_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(ASTER_KLINES_URL, params={"symbol": symbol, "interval": "1h", "startTime": start_ms, "endTime": end_ms, "limit": 500})
    r.raise_for_status()
    rows = r.json()
    return {_hour(int(b[0])): float(b[4]) for b in rows if isinstance(b, list) and len(b) > 4} if isinstance(rows, list) else {}


def _bitget_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(
        BITGET_CANDLES_URL,
        params={"productType": "USDT-FUTURES", "symbol": symbol, "granularity": "1H", "startTime": start_ms, "endTime": end_ms, "limit": 200},
    )
    r.raise_for_status()
    rows = (r.json() or {}).get("data")
    return {_hour(int(b[0])): float(b[4]) for b in rows if isinstance(b, list) and len(b) > 4} if isinstance(rows, list) else {}


def _gate_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(
        GATE_CANDLES_URL,
        params={"contract": symbol, "interval": "1h", "from": int(start_ms // 1000), "to": int(end_ms // 1000)},
    )
    r.raise_for_status()
    rows = r.json()
    return (
        {_hour(int(b["t"]) * 1000): float(b["c"]) for b in rows if isinstance(b, dict) and "t" in b and "c" in b}
        if isinstance(rows, list)
        else {}
    )


def _mexc_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(
        f"{MEXC_KLINES_URL}/{quote(symbol, safe='')}",
        params={"interval": "Min60", "start": int(start_ms // 1000), "end": int(end_ms // 1000)},
    )
    r.raise_for_status()
    data = (r.json() or {}).get("data")
    if not isinstance(data, dict):
        return {}
    times = data.get("time")
    closes = data.get("close")
    if not isinstance(times, list) or not isinstance(closes, list):
        return {}
    out: dict[int, float] = {}
    for t_s, c in zip(times, closes, strict=False):
        t_val = _f(t_s)
        c_val = _f(c)
        if t_val is not None and c_val is not None and c_val > 0.0:
            out[_hour(int(t_val) * 1000)] = c_val
    return out


def _kraken_futures_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(
        f"{KRAKEN_CHARTS_URL}/{quote(symbol, safe='')}/1h",
        params={"from": int(start_ms // 1000), "to": int(end_ms // 1000)},
    )
    r.raise_for_status()
    rows = (r.json() or {}).get("candles")
    out: dict[int, float] = {}
    if isinstance(rows, list):
        for b in rows:
            if not isinstance(b, dict):
                continue
            t_val = _f(b.get("time"))
            c_val = _f(b.get("close"))
            if t_val is not None and c_val is not None and c_val > 0.0:
                ts_ms = int(t_val) if t_val > 1e11 else int(t_val * 1000)
                out[_hour(ts_ms)] = c_val
    return out


def _phemex_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(PHEMEX_KLINES_URL, params={"symbol": symbol, "resolution": 3600, "limit": 500})
    r.raise_for_status()
    rows = ((r.json() or {}).get("data") or {}).get("rows")
    out: dict[int, float] = {}
    if isinstance(rows, list):
        for b in rows:
            if not isinstance(b, list) or len(b) < 7:
                continue
            t_val = _f(b[0])
            c_val = _f(b[6])
            if t_val is not None and c_val is not None and c_val > 0.0:
                ts_ms = int(t_val) if t_val > 1e11 else int(t_val * 1000)
                if start_ms <= ts_ms <= end_ms + HOUR_MS:
                    out[_hour(ts_ms)] = c_val
    return out


def _dydx_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(f"{DYDX_CANDLES_URL}/{quote(symbol, safe='')}", params={"resolution": "1HOUR", "limit": 200})
    r.raise_for_status()
    rows = (r.json() or {}).get("candles")
    out: dict[int, float] = {}
    if isinstance(rows, list):
        for b in rows:
            if not isinstance(b, dict):
                continue
            ts_raw = str(b.get("startedAt") or "").strip()
            c_val = _f(b.get("close"))
            if not ts_raw or c_val is None or c_val <= 0.0:
                continue
            try:
                ts_ms = int(datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp() * 1000)
            except ValueError:
                continue
            if start_ms <= ts_ms <= end_ms + HOUR_MS:
                out[_hour(ts_ms)] = c_val
    return out


def _deribit_usdc_closes(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    r = client.get(
        DERIBIT_CHART_URL,
        params={"instrument_name": symbol, "start_timestamp": start_ms, "end_timestamp": end_ms, "resolution": "60"},
    )
    r.raise_for_status()
    res = (r.json() or {}).get("result")
    if not isinstance(res, dict):
        return {}
    ticks = res.get("ticks")
    closes = res.get("close")
    if not isinstance(ticks, list) or not isinstance(closes, list):
        return {}
    out: dict[int, float] = {}
    for t_ms, c in zip(ticks, closes, strict=False):
        t_val = _f(t_ms)
        c_val = _f(c)
        if t_val is not None and c_val is not None and c_val > 0.0:
            out[_hour(int(t_val))] = c_val
    return out


_FETCHERS: dict[str, Callable[[httpx.Client, str, int, int], dict[int, float]]] = {
    "hl": _hl_closes,
    "hyperliquid": _hl_closes,
    "lighter": _lighter_closes,
    "binance": _binance_closes,
    "bybit": _bybit_closes,
    "okx": _okx_closes,
    "aster": _aster_closes,
    "bitget": _bitget_closes,
    "gate": _gate_closes,
    "mexc": _mexc_closes,
    "kraken_futures": _kraken_futures_closes,
    "phemex": _phemex_closes,
    "dydx": _dydx_closes,
    "deribit_usdc": _deribit_usdc_closes,
}

SUPPORTED_CANDLE_VENUES = frozenset(_FETCHERS.keys())

_cache_lock = threading.Lock()
_cache: dict[tuple[str, str, int], tuple[float, dict[int, float]]] = {}


def fetch_hourly_closes(venue: str, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    """Hourly closes by the time of the price (bar end, ``end_ms`` while it is open); cached for ``CACHE_TTL_S``."""
    fn = _FETCHERS.get(venue)
    if fn is None or not symbol:
        return {}
    key = (venue, symbol, _hour(start_ms))
    now_s = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] > now_s:
            return {min(t + HOUR_MS, int(end_ms)): c for t, c in hit[1].items()}
    with make_client(timeout=HTTP_TIMEOUT_S, retries=2) as client:
        raw = fn(client, symbol, start_ms, end_ms)
    closes = {t: c for t, c in raw.items() if t >= _hour(start_ms) and c > 0.0 and math.isfinite(c)}
    with _cache_lock:
        if len(_cache) >= CACHE_MAX_ENTRIES:
            for stale in sorted(_cache, key=lambda k: _cache[k][0])[: CACHE_MAX_ENTRIES // 4]:
                _cache.pop(stale, None)
        _cache[key] = (time.monotonic() + CACHE_TTL_S, closes)
    return {min(t + HOUR_MS, int(end_ms)): c for t, c in closes.items()}


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _rescale_to_reference(closes: dict[int, float], reference_px: float | None) -> dict[int, float]:
    """Fix venue unit mismatches (``1000PEPE`` vs ``kPEPE``) by a power-of-ten factor anchored on the engine mark."""
    if not closes or reference_px is None:
        return closes
    last_close = closes[max(closes)]
    ratio = reference_px / last_close if last_close > 0 else 1.0
    if 0.5 <= ratio <= 2.0:
        return closes
    factor = 10.0 ** round(math.log10(ratio))
    if not 0.5 <= ratio / factor <= 2.0:
        return closes
    return {t: c * factor for t, c in closes.items()}


# --------------------------------------------------------------------------- payload


def _spread_bps(
    kind: str,
    long_px: float,
    short_px: float,
    entry_long: float | None,
    entry_short: float | None,
    weights: tuple[float, float] = (1.0, 1.0),
) -> float | None:
    if kind == "pair":
        if not entry_long or not entry_short:
            return None
        w_long, w_short = weights
        return (w_long * (long_px / entry_long - 1.0) - w_short * (short_px / entry_short - 1.0)) * 1e4
    return (short_px - long_px) / long_px * 1e4


def build_position_spread_payload(
    data_root: Path,
    strategy_id: str,
    symbol: str,
    *,
    now_ms: int | None = None,
    fetch_closes: FetchCloses | None = None,
) -> dict[str, Any] | None:
    """Assemble the deal-modal payload; ``None`` when the strategy or open position is unknown."""
    rel = STRATEGY_STATE_FILES.get(strategy_id)
    if rel is None:
        return None
    path = Path(data_root) / rel
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    info = resolve_position(state, strategy_id, symbol, data_root=Path(data_root))
    if info is None:
        return None

    now = int(now_ms if now_ms is not None else time.time() * 1000)
    fetch = fetch_closes or fetch_hourly_closes
    kind = str(info["kind"])
    legs: list[dict[str, Any]] = info["legs"]
    opened_ms = info.get("opened_ms")
    pos: dict[str, Any] = info.get("pos") or {}
    weights: tuple[float, float] = info.get("leg_weights") or (1.0, 1.0)
    warnings: list[str] = []

    payload: dict[str, Any] = {
        "strategy_id": strategy_id,
        "symbol": symbol,
        "kind": kind,
        "direction": info.get("direction") or "",
        "opened_ms": opened_ms,
        "observed_at_ms": now,
        "interval": "1h",
        "legs": [],
        "points": [],
        "entry_spread_bps": None,
        "current_spread_bps": None,
        "spread_change_bps": None,
        "entry_z": info.get("entry_z"),
        "leg_weights": list(weights) if kind == "pair" else None,
        "entry_px_estimated": False,
        "sources": [],
        "warnings": warnings,
    }
    if kind == "reserve" or not legs:
        return payload

    start_ms = _hour(max(now - MAX_LOOKBACK_MS, (opened_ms or now) - PRE_ENTRY_CONTEXT_MS))
    leg_closes: list[dict[int, float]] = [{} for _ in legs]

    def _load(idx: int) -> tuple[int, dict[int, float], str | None]:
        leg = legs[idx]
        if not leg["fetch_venue"]:
            return idx, {}, None
        try:
            raw = fetch(leg["fetch_venue"], leg["fetch_symbol"], start_ms, now)
        except Exception as exc:  # noqa: BLE001 - degrade to recorded marks
            return idx, {}, f"{leg['fetch_venue']}:{leg['fetch_symbol']} candles unavailable ({type(exc).__name__})"
        return idx, _rescale_to_reference(raw, leg["last_px"] or leg["entry_px"]), None

    with ThreadPoolExecutor(max_workers=max(1, len(legs))) as pool:
        for idx, closes, warn in pool.map(_load, range(len(legs))):
            leg_closes[idx] = closes
            if warn:
                warnings.append(warn)
            elif legs[idx]["fetch_venue"] and closes:
                payload["sources"].append(f"candles:{legs[idx]['fetch_venue']}")
            elif not legs[idx]["fetch_venue"]:
                warnings.append(f"{legs[idx]['venue']}: no public candle history, engine marks only")

    # Entry marks: stored, else the price at the start of the opening hour (stat-arb / CTA store no entry mark).
    # Never borrow a later price: if the window does not cover that hour the entry stays unknown, not faked.
    for idx, leg in enumerate(legs):
        if leg["entry_px"] is None and opened_ms:
            open_px = leg_closes[idx].get(_hour(opened_ms))
            if open_px is not None:
                leg["entry_px"] = open_px
                payload["entry_px_estimated"] = True
            else:
                warnings.append(f"{leg['symbol']}: entry price unknown (opening hour outside candle history)")

    if kind == "single":
        long_i, short_i = 0, None
    else:
        long_i = next(i for i, lg in enumerate(legs) if lg["side"] == "long")
        short_i = next(i for i, lg in enumerate(legs) if lg["side"] == "short")
    entry_long = legs[long_i]["entry_px"]
    entry_short = legs[short_i]["entry_px"] if short_i is not None else None

    rows: dict[int, dict[str, float | None]] = {}
    if kind == "single":
        for t, c in leg_closes[long_i].items():
            rows[t] = {"long": c, "short": None}
    else:
        assert short_i is not None
        for t in set(leg_closes[long_i]) & set(leg_closes[short_i]):
            rows[t] = {"long": leg_closes[long_i][t], "short": leg_closes[short_i][t]}
        recorded = 0
        for snap in pos.get("timeline_snapshots") or []:
            if not isinstance(snap, dict):
                continue
            lp, sp, ts = _pos_px(snap.get("px_long")), _pos_px(snap.get("px_short")), int(_f(snap.get("ts_ms"), 0.0) or 0)
            if lp and sp and ts > 0:
                rows.pop(_hour(ts), None)
                rows[ts] = {"long": lp, "short": sp}
                recorded += 1
        if recorded:
            payload["sources"].append("engine_snapshots")

    if opened_ms and entry_long and (kind == "single" or entry_short):
        rows[int(opened_ms)] = {"long": entry_long, "short": entry_short}
    last_long = legs[long_i]["last_px"]
    last_short = legs[short_i]["last_px"] if short_i is not None else None
    if last_long and (kind == "single" or last_short):
        tick_ms = int(_f(state.get("last_tick_ms"), 0.0) or 0)  # the engine's marks are as old as its last tick
        rows[tick_ms if 0 < tick_ms < now else now] = {"long": last_long, "short": last_short}
        payload["sources"].append("engine_last_mark")

    single_side = legs[0]["side"] if kind == "single" else None
    points: list[dict[str, Any]] = []
    for t in sorted(rows):
        lp, sp = rows[t]["long"], rows[t]["short"]
        if lp is None:
            continue
        if single_side == "short":  # a lone short leg (CTA) is plotted on its own side
            lp, sp = None, lp
        pt: dict[str, Any] = {
            "ts_ms": int(t),
            "long_px": round(lp, 8) if lp else None,
            "short_px": round(sp, 8) if sp else None,
            "spread_bps": None,
        }
        if lp and sp:
            sb = _spread_bps(kind, lp, sp, entry_long, entry_short, weights)
            pt["spread_bps"] = round(sb, 3) if sb is not None else None
        points.append(pt)

    payload["points"] = points
    if kind != "single" and entry_long and entry_short:
        e_sb = _spread_bps(kind, entry_long, entry_short, entry_long, entry_short, weights)
        payload["entry_spread_bps"] = round(e_sb, 3) if e_sb is not None else None
    if kind != "single" and last_long and last_short:
        c_sb = _spread_bps(kind, last_long, last_short, entry_long, entry_short, weights)
        payload["current_spread_bps"] = round(c_sb, 3) if c_sb is not None else None
    if payload["entry_spread_bps"] is not None and payload["current_spread_bps"] is not None:
        payload["spread_change_bps"] = round(payload["current_spread_bps"] - payload["entry_spread_bps"], 3)

    payload["legs"] = [
        {k: lg[k] for k in ("side", "venue", "symbol", "entry_px", "last_px")} | {"has_history": bool(leg_closes[i])}
        for i, lg in enumerate(legs)
    ]
    payload["sources"] = sorted(set(payload["sources"]))
    return payload
