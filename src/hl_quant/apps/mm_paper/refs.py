"""Lead-reference mids (CEX BBO, HIP-3 cross-builder siblings) and funding APRs for the paper MM tick.

Moved verbatim from ``scripts/analytics/run_hl_mm_paper_tick.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import time
from typing import Any

import httpx
from hl_quant import hl_mm_avellaneda_stoikov as mm

BINANCE_BOOK_TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/bookTicker"
BINANCE_VISION_BOOK_TICKER_URL = "https://data-api.binance.vision/api/v3/ticker/bookTicker"
BYBIT_LINEAR_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
OKX_SWAP_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
CEX_REF_REFRESH_SEC = 2.0
HIP3_REF_REFRESH_SEC = 10.0
CEX_REF_MAX_AGE_SEC = 5.0
HIP3_REF_MAX_AGE_SEC = 15.0
POST_WARMUP_REF_BUDGET_SEC = 6.0


def _merge_and_prune_ref_mids(
    cached_mids: dict[str, float],
    cached_ts: dict[str, float],
    fresh_mids: dict[str, float] | None,
    *,
    now_mono: float,
    max_age_s: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Merge fresh lead-reference mids with per-coin timestamps and expire stale entries."""
    next_mids = dict(cached_mids)
    next_ts = dict(cached_ts)
    if fresh_mids:
        for coin, px in fresh_mids.items():
            next_mids[coin] = px
            next_ts[coin] = now_mono
    kept_mids: dict[str, float] = {}
    kept_ts: dict[str, float] = {}
    for coin, px in next_mids.items():
        ts = next_ts.get(coin)
        if ts is not None and (now_mono - ts) <= max_age_s:
            kept_mids[coin] = px
            kept_ts[coin] = ts
    return kept_mids, kept_ts


def _remaining_timeout(deadline_mono: float | None, default_s: float = 4.0) -> float | None:
    if deadline_mono is None:
        return default_s
    rem = deadline_mono - time.monotonic()
    if rem <= 0.05:
        return None
    return min(default_s, rem)


def fetch_cex_bbo_mids(
    client: httpx.Client,
    coins: tuple[str, ...] = mm.DEFAULT_MM_RETARGET_COINS,
    *,
    deadline_mono: float | None = None,
) -> dict[str, float]:
    """Fetch live CEX BBO mids via Binance Futures -> Binance Vision CDN -> Bybit Linear -> OKX Swap fallback chain."""
    sym_to_coin = {sym: c for c in coins if (sym := mm.binance_futures_symbol(c)) is not None}
    vision_to_coin = {f"{c.upper()}USDT": c for c in coins if ":" not in c}
    for url, mapping in (
        (BINANCE_BOOK_TICKER_URL, sym_to_coin),
        (BINANCE_VISION_BOOK_TICKER_URL, {**vision_to_coin, **sym_to_coin}),
    ):
        if not mapping:
            continue
        req_timeout = _remaining_timeout(deadline_mono, 4.0)
        if req_timeout is None:
            return {}
        try:
            resp = client.get(url, timeout=req_timeout)
            if resp.status_code == 200 and isinstance(resp.json(), list):
                out: dict[str, float] = {}
                for row in resp.json():
                    if not isinstance(row, dict):
                        continue
                    coin = mapping.get(str(row.get("symbol") or ""))
                    if not coin:
                        continue
                    bid = float(row.get("bidPrice") or 0.0)
                    ask = float(row.get("askPrice") or 0.0)
                    if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                        out[coin] = 0.5 * (bid + ask)
                if out:
                    return out
        except Exception:
            pass

    bybit_to_coin = {**vision_to_coin, **sym_to_coin}
    if bybit_to_coin:
        req_timeout = _remaining_timeout(deadline_mono, 4.0)
        if req_timeout is None:
            return {}
        try:
            resp = client.get(BYBIT_LINEAR_TICKERS_URL, timeout=req_timeout)
            if resp.status_code == 200 and isinstance(resp.json(), dict):
                rows = (resp.json().get("result") or {}).get("list") or []
                out = {}
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    coin = bybit_to_coin.get(str(row.get("symbol") or ""))
                    if not coin:
                        continue
                    bid = float(row.get("bid1Price") or 0.0)
                    ask = float(row.get("ask1Price") or 0.0)
                    if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                        out[coin] = 0.5 * (bid + ask)
                if out:
                    return out
        except Exception:
            pass

    okx_to_coin = {f"{c.upper()}-USDT-SWAP": c for c in coins if ":" not in c}
    if not okx_to_coin:
        return {}
    req_timeout = _remaining_timeout(deadline_mono, 4.0)
    if req_timeout is None:
        return {}
    try:
        resp = client.get(OKX_SWAP_TICKERS_URL, timeout=req_timeout)
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            rows = resp.json().get("data") or []
            out = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                coin = okx_to_coin.get(str(row.get("instId") or ""))
                if not coin:
                    continue
                bid = float(row.get("bidPx") or 0.0)
                ask = float(row.get("askPx") or 0.0)
                if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                    out[coin] = 0.5 * (bid + ask)
            return out
    except Exception:
        pass
    return {}


def _fetch_hip3_markets_safe(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    dex_names: Sequence[str] | None = None,
    deadline_mono: float | None = None,
) -> list[Any] | None:
    """Fetch HIP-3 builder markets once, returning ``None`` on network/API failure."""
    try:
        from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

        _, markets = fetch_hip3_builders_and_markets(
            client,
            info_url=info_url,
            min_day_vol_usd=0.0,
            dex_names=dex_names,
            deadline_mono=deadline_mono,
        )
        return markets
    except Exception:
        return None


def resolve_relevant_hip3_dexes(
    coins: tuple[str, ...],
    hip3_markets: Sequence[Any] | None,
) -> tuple[str, ...] | None:
    """Return the minimal sorted HIP-3 builder DEX set hosting ``coins`` and their cross-builder siblings."""
    hip3_coins = [c for c in coins if ":" in c]
    if not hip3_coins:
        return ()
    if not hip3_markets:
        return None
    hip3_bases = {c.split(":", 1)[-1].upper() for c in hip3_coins}
    dexes = {c.split(":", 1)[0].strip() for c in hip3_coins if c.split(":", 1)[0].strip()}
    for m in hip3_markets:
        base = str(getattr(m, "base_symbol", "") or "").upper()
        dex = str(getattr(m, "dex", "") or "").strip()
        if dex and base in hip3_bases:
            dexes.add(dex)
    return tuple(sorted(dexes)) if dexes else None


def fetch_hip3_lead_reference_mids(
    client: httpx.Client,
    coins: tuple[str, ...],
    *,
    info_url: str = HL_INFO_URL,
    hip3_markets: Sequence[Any] | None = None,
    dex_names: Sequence[str] | None = None,
    deadline_mono: float | None = None,
    min_sibling_day_vol_usd: float = 1_000_000.0,
) -> dict[str, float]:
    """Resolve live liquid cross-builder lead-lag reference mids for HIP-3 markets (``xyz:*``, ``km:*``).

    Never substitutes frozen ``oracle_px`` as a synthetic lead-lag reference (frozen cash-close
    oracles produce spurious basis drift inside ``LeadLagEstimator``).
    """
    hip3_coins = [c for c in coins if ":" in c]
    if not hip3_coins:
        return {}
    if hip3_markets is not None:
        markets = list(hip3_markets)
    else:
        fetched = _fetch_hip3_markets_safe(
            client,
            info_url=info_url,
            dex_names=dex_names,
            deadline_mono=deadline_mono,
        )
        if fetched is None:
            return {}
        markets = fetched
    by_base: dict[str, list] = {}
    for m in markets:
        by_base.setdefault(m.base_symbol.upper(), []).append(m)
    min_sib_vol = max(0.0, float(min_sibling_day_vol_usd))
    out: dict[str, float] = {}
    for coin in hip3_coins:
        base = coin.split(":", 1)[-1].upper()
        siblings = [
            s
            for s in by_base.get(base, [])
            if s.full_symbol != coin
            and s.mark_px > 0
            and math.isfinite(s.mark_px)
            and float(getattr(s, "day_vol_usd", 0.0) or 0.0) >= min_sib_vol
        ]
        if siblings:
            siblings.sort(key=lambda s: s.day_vol_usd, reverse=True)
            out[coin] = float(siblings[0].mark_px)
    return out


def fetch_mm_funding_apr_by_coin(
    client: httpx.Client,
    coins: tuple[str, ...],
    *,
    info_url: str = HL_INFO_URL,
    hip3_markets: Sequence[Any] | None = None,
    dex_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Fetch live annualized funding APR (%) for HyperCore and HIP-3 MM target coins."""
    if not coins:
        return {}
    out: dict[str, float] = {}
    need_native = any(":" not in c for c in coins)
    need_hip3 = any(":" in c for c in coins)

    if need_native:
        try:
            resp = client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=5.0)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, list) and len(body) >= 2 and isinstance(body[0], dict) and isinstance(body[1], list):
                    universe = body[0].get("universe") or []
                    ctxs = body[1]
                    for u_row, ctx in zip(universe, ctxs, strict=False):
                        if not isinstance(u_row, dict) or not isinstance(ctx, dict):
                            continue
                        name = str(u_row.get("name") or "").strip()
                        if not name:
                            continue
                        try:
                            f_h = float(ctx.get("funding") or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(f_h):
                            out[name] = round(f_h * 8760.0 * 100.0, 4)
        except Exception:
            pass

    if need_hip3:
        markets = (
            list(hip3_markets)
            if hip3_markets is not None
            else (_fetch_hip3_markets_safe(client, info_url=info_url, dex_names=dex_names) or [])
        )
        for m in markets:
            if math.isfinite(m.funding_apr_pct):
                out[m.full_symbol] = float(m.funding_apr_pct)

    return out
