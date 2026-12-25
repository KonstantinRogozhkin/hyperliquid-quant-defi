"""Public live spot-borrow reserve rates and fail-closed utilization gate.

Fetches read-only borrow/lend reserve states from HyperCore's public
``POST https://api.hyperliquid.xyz/info`` (``{"type": "allBorrowLendReserveStates"}``)
with an optional DeFiLlama public yields fallback and in-memory + disk TTL caching.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.common.num import opt_finite_float
from hl_quant.data.defillama import resolve_defillama_request

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFILLAMA_BORROW_POOLS_URL = "https://yields.llama.fi/poolsBorrow"
DEFILLAMA_POOLS_URL = "https://yields.llama.fi/pools"
BRIDGE_TOKEN_ALIASES: dict[str, str] = {
    "UBTC": "BTC", "UETH": "ETH", "USOL": "SOL", "UZEC": "ZEC",
    "UPUMP": "PUMP", "UFART": "FARTCOIN", "UXPL": "XPL", "UBONK": "KBONK",
    "UENA": "ENA", "USUI": "SUI", "UAAVE": "AAVE", "ULINK": "LINK",
    "FXRP": "XRP", "ONEAR": "NEAR", "HXMR": "XMR",
}

_MEMORY_CACHE: dict[str, tuple[int, dict[str, BorrowReserveState]]] = {}


@dataclass(frozen=True, slots=True)
class BorrowReserveState:
    """Normalized live borrow/lend reserve snapshot for a single asset."""

    coin: str
    borrow_apr_pct: float
    supply_apr_pct: float
    utilization_pct: float
    available_liquidity_usd: float
    total_borrowed_usd: float
    total_supplied_usd: float
    source: str
    ts_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BorrowReserveState | None:
        coin = str(raw.get("coin") or "").strip().upper()
        borrow_apr = opt_finite_float(raw.get("borrow_apr_pct"))
        util_pct = opt_finite_float(raw.get("utilization_pct"))
        avail_usd = opt_finite_float(raw.get("available_liquidity_usd"))
        ts_val = _opt_int(raw.get("ts_ms"))
        if not coin or borrow_apr is None or util_pct is None or avail_usd is None or ts_val is None:
            return None
        return cls(
            coin=coin, borrow_apr_pct=borrow_apr, supply_apr_pct=opt_finite_float(raw.get("supply_apr_pct")) or 0.0,
            utilization_pct=util_pct, available_liquidity_usd=avail_usd,
            total_borrowed_usd=opt_finite_float(raw.get("total_borrowed_usd")) or 0.0,
            total_supplied_usd=opt_finite_float(raw.get("total_supplied_usd")) or 0.0,
            source=str(raw.get("source") or "unknown"), ts_ms=ts_val,
        )


@dataclass(frozen=True, slots=True)
class LoanMarket:
    """One row of DefiLlama's ``lendBorrow``. ``utilization_pct`` is ``None`` when the row does not say."""

    pool: str
    borrow_apr_pct: float
    utilization_pct: float | None
    supplied_usd: float
    in_dollars: bool


def parse_loan_markets(payload: Any) -> list[LoanMarket]:
    """Loan markets of DefiLlama's ``lendBorrow`` with the rate net of rewards and the share of the cash lent out.

    An isolated market (Morpho, Felix) lends ``mintedCoin`` against another token: its supply is that collateral, and
    ``debtCeilingUsd`` is what is left to borrow. Debt over collateral is a loan-to-value and stops at the liquidation
    limit, so it never shows an empty market. A pooled market lends its own supply and names no minted coin.
    """
    rows = payload.get("data") if isinstance(payload, Mapping) else payload
    out: list[LoanMarket] = []
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, Mapping) or not row.get("pool"):
            continue
        base, reward, supplied, borrowed = (
            opt_finite_float(row.get(key)) or 0.0
            for key in ("apyBaseBorrow", "apyRewardBorrow", "totalSupplyUsd", "totalBorrowUsd")
        )
        minted = str(row.get("mintedCoin") or "").upper()
        free = opt_finite_float(row.get("debtCeilingUsd")) if minted else None
        cash = supplied if free is None else borrowed + free
        used = min(100.0, max(0.0, borrowed / cash * 100.0)) if cash > 0.0 and borrowed >= 0.0 else None
        rate = max(0.0, base - reward) if base > 0.0 else 0.0
        out.append(LoanMarket(str(row["pool"]), rate, used, supplied, not minted or "USD" in minted))
    return out


@dataclass(frozen=True, slots=True)
class BorrowGateDecision:
    """Fail-closed live borrow rate and utilization gate evaluation."""

    coin: str
    borrow_apr_pct: float
    utilization_pct: float
    available_liquidity_usd: float
    source: str
    blocked: bool
    block_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clear_borrow_cache() -> None:
    """Clear the process-level in-memory borrow reserve TTL cache."""
    _MEMORY_CACHE.clear()


def _opt_int(val: object) -> int | None:
    if (f := opt_finite_float(val)) is None:
        return None
    try:
        return int(f)
    except (TypeError, ValueError, OverflowError):
        return None


def _first_float(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    return next((v for k in keys if k in mapping and (v := opt_finite_float(mapping.get(k))) is not None), None)


def _extract_rate_pct(
    mapping: Mapping[str, Any],
    pct_keys: tuple[str, ...],
    decimal_keys: tuple[str, ...],
    ambiguous_keys: tuple[str, ...],
) -> float | None:
    if (pct_val := _first_float(mapping, pct_keys)) is not None:
        return pct_val
    if (dec_val := _first_float(mapping, decimal_keys)) is not None:
        return dec_val * 100.0
    if (amb_val := _first_float(mapping, ambiguous_keys)) is not None:
        return amb_val * 100.0 if 0.0 <= amb_val <= 1.5 else amb_val
    return None


def _normalize_coin_name(
    raw_key: object, entry: Mapping[str, Any], token_map: Mapping[int, str] | None
) -> str:
    for field in ("coin", "symbol", "tokenName", "asset", "name"):
        if isinstance(raw := entry.get(field), str) and raw.strip():
            return raw.strip().upper()
    if isinstance(raw_key, str) and raw_key.strip():
        s = raw_key.strip()
        if s.isdigit() and token_map and int(s) in token_map:
            return str(token_map[int(s)]).strip().upper()
        return s.upper()
    if isinstance(raw_key, int) and not isinstance(raw_key, bool):
        return str(token_map[raw_key]).strip().upper() if (token_map and raw_key in token_map) else f"TOKEN_{raw_key}"
    if (idx := _opt_int(entry.get("token"))) is not None:
        return str(token_map[idx]).strip().upper() if (token_map and idx in token_map) else f"TOKEN_{idx}"
    return ""


def _parse_single_reserve(
    raw_key: object,
    entry: Mapping[str, Any],
    *,
    ts_ms: int,
    source: str,
    token_prices: Mapping[str, float] | None,
    token_map: Mapping[int, str] | None,
) -> BorrowReserveState | None:
    coin = _normalize_coin_name(raw_key, entry, token_map)
    if not coin:
        return None
    borrow_apr = _extract_rate_pct(
        entry,
        ("borrow_apr_pct", "borrowAprPct", "borrowApyPct", "apyBaseBorrow"),
        ("borrowYearlyRate", "borrow_yearly_rate", "borrowRateYearly", "borrowRate"),
        ("borrowApr", "borrow_apr", "borrowApy"),
    )
    if borrow_apr is None or borrow_apr < 0.0:
        return None
    supply_apr = max(
        0.0,
        _extract_rate_pct(
            entry,
            ("supply_apr_pct", "supplyAprPct", "supplyApyPct", "apyBase"),
            ("supplyYearlyRate", "supply_yearly_rate", "supplyRateYearly", "supplyRate"),
            ("supplyApr", "supply_apr", "supplyApy"),
        )
        or 0.0,
    )

    px = _first_float(entry, ("oraclePx", "oracle_px", "markPx", "priceUsd", "price_usd", "price"))
    if (px is None or px <= 0.0) and token_prices:
        alias = BRIDGE_TOKEN_ALIASES.get(coin)
        px = opt_finite_float(token_prices.get(coin)) or (opt_finite_float(token_prices.get(alias)) if alias else None)
    px = px if (px is not None and px > 0.0) else 1.0

    def _usd_or_tok(usd_keys: tuple[str, ...], tok_keys: tuple[str, ...]) -> float | None:
        if (v := _first_float(entry, usd_keys)) is not None:
            return max(0.0, v)
        return max(0.0, t * px) if (t := _first_float(entry, tok_keys)) is not None else None

    supplied_usd = _usd_or_tok(
        ("total_supplied_usd", "totalSuppliedUsd", "suppliedUsd", "tvlUsd"),
        ("totalSupplied", "total_supplied", "supplied", "totalSupply"),
    )
    borrowed_usd = _usd_or_tok(
        ("total_borrowed_usd", "totalBorrowedUsd", "borrowedUsd", "totalBorrowUsd"),
        ("totalBorrowed", "total_borrowed", "borrowed", "totalBorrow"),
    )
    avail_usd = _usd_or_tok(
        ("available_liquidity_usd", "availableLiquidityUsd", "availableUsd", "availableLiquidity", "liquidityUsd"),
        ("balance", "available", "availableBalance", "availableTokens"),
    )
    if supplied_usd is None and borrowed_usd is not None and avail_usd is not None:
        supplied_usd = max(0.0, borrowed_usd + avail_usd)
    if avail_usd is None and supplied_usd is not None and borrowed_usd is not None:
        avail_usd = max(0.0, supplied_usd - borrowed_usd)
    if borrowed_usd is None and supplied_usd is not None and avail_usd is not None:
        borrowed_usd = max(0.0, supplied_usd - avail_usd)
    supplied_usd, borrowed_usd, avail_usd = max(0.0, supplied_usd or 0.0), max(0.0, borrowed_usd or 0.0), max(0.0, avail_usd or 0.0)

    util_pct = _first_float(entry, ("utilization_pct", "utilizationPct"))
    if util_pct is None and (raw_u := _first_float(entry, ("utilization", "utilizationRate", "utilization_rate"))) is not None:
        util_pct = raw_u * 100.0 if 0.0 <= raw_u <= 1.0 else raw_u
    if util_pct is None:
        util_pct = (borrowed_usd / supplied_usd) * 100.0 if supplied_usd > 1e-9 else 0.0

    item_ts = _opt_int(entry.get("ts_ms") or entry.get("timestampMs") or entry.get("time")) or ts_ms
    return BorrowReserveState(
        coin=coin, borrow_apr_pct=round(float(borrow_apr), 4), supply_apr_pct=round(float(supply_apr), 4),
        utilization_pct=round(max(0.0, min(100.0, float(util_pct))), 4),
        available_liquidity_usd=round(float(avail_usd), 2), total_borrowed_usd=round(float(borrowed_usd), 2),
        total_supplied_usd=round(float(supplied_usd), 2), source=source, ts_ms=int(item_ts),
    )


def parse_hypercore_borrow_reserve_states(
    raw_payload: Any,
    *,
    ts_ms: int | None = None,
    source: str = "hypercore",
    token_prices: Mapping[str, float] | None = None,
    token_map: Mapping[int, str] | None = None,
) -> dict[str, BorrowReserveState]:
    """Defensively parse HyperCore ``allBorrowLendReserveStates`` payloads (list or dict shapes)."""
    now_ts = int(ts_ms if ts_ms is not None else time.time() * 1000)
    if raw_payload is None:
        return {}
    payload = raw_payload
    if isinstance(payload, Mapping):
        for wk in ("reserves", "reserveStates", "states", "data"):
            if isinstance(nested := payload.get(wk), (list, dict)):
                payload = nested
                break

    pairs: list[tuple[object, Mapping[str, Any]]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], Mapping):
                pairs.append((item[0], item[1]))
            elif isinstance(item, Mapping):
                pairs.append((None, item))
    elif isinstance(payload, Mapping):
        pairs = [(k, v) for k, v in payload.items() if isinstance(v, Mapping)]

    results: dict[str, BorrowReserveState] = {}
    for raw_key, entry in pairs:
        if (parsed := _parse_single_reserve(raw_key, entry, ts_ms=now_ts, source=source, token_prices=token_prices, token_map=token_map)) is not None:
            results[parsed.coin] = parsed
    return results


def _resolve_reserve_for_coin(
    coin_u: str, reserves: Mapping[str, BorrowReserveState] | None
) -> BorrowReserveState | None:
    if not coin_u or not reserves:
        return None
    norm_map = {str(k).strip().upper(): v for k, v in reserves.items()}
    if coin_u in norm_map:
        return norm_map[coin_u]
    if (mapped := BRIDGE_TOKEN_ALIASES.get(coin_u)) and mapped in norm_map:
        return norm_map[mapped]
    return next((norm_map[b] for b, base in BRIDGE_TOKEN_ALIASES.items() if base == coin_u and b in norm_map), None)


def evaluate_borrow_gate(
    coin: str,
    notional_usd: float,
    reserves: Mapping[str, BorrowReserveState] | None,
    *,
    default_borrow_apr_pct: float = 5.0,
    max_utilization_pct: float = 85.0,
    min_available_usd: float = 50_000.0,
    max_age_s: float = 600.0,
    now_ms: int | None = None,
    fail_closed_on_missing: bool = True,
) -> BorrowGateDecision:
    """Pure fail-closed evaluator for live spot-borrow rate, freshness, utilization, and depth."""
    coin_u = str(coin or "").strip().upper()
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    req_notional = float(notional_usd) if math.isfinite(float(notional_usd)) else 0.0

    def _dec(apr: float, util: float, avail: float, src: str, blocked: bool, reason: str | None) -> BorrowGateDecision:
        return BorrowGateDecision(
            coin=coin_u, borrow_apr_pct=round(float(apr), 4), utilization_pct=round(float(util), 4),
            available_liquidity_usd=round(float(avail), 2), source=src, blocked=blocked, block_reason=reason,
        )

    if req_notional < 0.0:
        return _dec(default_borrow_apr_pct, 100.0, 0.0, "invalid_notional", True, "invalid_notional_usd")
    res = _resolve_reserve_for_coin(coin_u, reserves)
    if res is None:
        if fail_closed_on_missing:
            return _dec(default_borrow_apr_pct, 100.0, 0.0, "missing", True, "borrow_reserve_missing")
        return _dec(default_borrow_apr_pct, 0.0, 0.0, "default_fallback", False, None)

    age_ms = ts_now - int(res.ts_ms)
    if res.ts_ms <= 0 or age_ms > max(0.0, float(max_age_s)) * 1000.0 or age_ms < -60_000:
        if fail_closed_on_missing:
            return _dec(res.borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, res.source, True, "borrow_reserve_stale")
        return _dec(default_borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, "stale_fallback", False, None)
    if not math.isfinite(res.borrow_apr_pct) or res.borrow_apr_pct < 0.0:
        return _dec(default_borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, res.source, True, "invalid_borrow_rate")
    if not math.isfinite(res.utilization_pct) or res.utilization_pct >= float(max_utilization_pct):
        return _dec(res.borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, res.source, True, f"borrow_utilization_high:{res.utilization_pct:.1f}%>={float(max_utilization_pct):.1f}%")
    req_avail = max(float(min_available_usd), req_notional)
    if not math.isfinite(res.available_liquidity_usd) or res.available_liquidity_usd < req_avail:
        return _dec(res.borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, res.source, True, f"borrow_liquidity_low:${res.available_liquidity_usd:.0f}<${req_avail:.0f}")
    return _dec(res.borrow_apr_pct, res.utilization_pct, res.available_liquidity_usd, res.source, False, None)


def _read_disk_cache(cache_path: Path | None, *, max_age_s: float, now_ms: int) -> dict[str, BorrowReserveState] | None:
    if cache_path is None or not cache_path.is_file():
        return None
    try:
        doc = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    cached_ts = _opt_int(doc.get("cached_at_ms")) if isinstance(doc, Mapping) else None
    raw_items = doc.get("reserves") if isinstance(doc, Mapping) else None
    if cached_ts is None or (now_ms - cached_ts) > max(0.0, float(max_age_s)) * 1000.0 or not isinstance(raw_items, Mapping):
        return None
    return {
        str(k).upper(): st
        for k, v in raw_items.items()
        if isinstance(v, Mapping) and (st := BorrowReserveState.from_dict(v)) is not None
    } or None


def _write_disk_cache(cache_path: Path | None, reserves: Mapping[str, BorrowReserveState], *, now_ms: int) -> None:
    if cache_path is None or not reserves:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"cached_at_ms": int(now_ms), "reserves": {k: v.to_dict() for k, v in reserves.items()}}, indent=2), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        return


def _fetch_hypercore_token_map(client: httpx.Client, info_url: str) -> dict[int, str]:
    try:
        resp = client.post(info_url, json={"type": "spotMeta"})
        body = resp.json() if resp.status_code == 200 else None
    except Exception:
        return {}
    tokens = body.get("tokens") if isinstance(body, Mapping) else None
    if not isinstance(tokens, list):
        return {}
    return {
        idx: name.strip().upper()
        for item in tokens
        if isinstance(item, Mapping)
        and (idx := _opt_int(item.get("index"))) is not None
        and isinstance(name := item.get("name"), str)
        and name.strip()
    }


def fetch_hypercore_borrow_reserves(
    client: httpx.Client | None = None,
    *,
    info_url: str = HL_INFO_URL,
    timeout_s: float = 5.0,
    max_age_s: float = 300.0,
    cache_path: Path | None = None,
    now_ms: int | None = None,
    fetch_spot_meta: bool = True,
    use_cache: bool | None = None,
) -> dict[str, BorrowReserveState]:
    """Fetch live HyperCore borrow/lend reserves via public ``allBorrowLendReserveStates``."""
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    cache_enabled = (client is None) if use_cache is None else bool(use_cache)
    cache_key = f"hypercore:{info_url}"
    if cache_enabled and max_age_s > 0.0:
        if (mem := _MEMORY_CACHE.get(cache_key)) is not None and (ts_now - mem[0]) <= max_age_s * 1000.0:
            return dict(mem[1])
        if (disk := _read_disk_cache(cache_path, max_age_s=max_age_s, now_ms=ts_now)) is not None:
            _MEMORY_CACHE[cache_key] = (ts_now, dict(disk))
            return disk

    own_client = client is None
    http_client = client or make_client(timeout=timeout_s, retries=2)
    try:
        resp = http_client.post(info_url, json={"type": "allBorrowLendReserveStates"})
        if resp.status_code != 200:
            return {}
        raw_payload = resp.json()
        token_map: dict[int, str] = {}
        if fetch_spot_meta and isinstance(raw_payload, list) and any(
            isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], int) for item in raw_payload
        ):
            token_map = _fetch_hypercore_token_map(http_client, info_url)
        parsed = parse_hypercore_borrow_reserve_states(raw_payload, ts_ms=ts_now, source="hypercore", token_map=token_map or None)
        if parsed and cache_enabled:
            _MEMORY_CACHE[cache_key] = (ts_now, dict(parsed))
            _write_disk_cache(cache_path, parsed, now_ms=ts_now)
        return parsed
    except Exception:
        return {}
    finally:
        if own_client:
            http_client.close()


def fetch_defillama_borrow_rates(
    client: httpx.Client | None = None,
    *,
    projects: tuple[str, ...] = (
        "hyperlend-pooled",
        "hyperlend",
        "felix-cdp",
        "felix",
        "hypurrfi-pooled",
        "hypurrfi",
        "morpho-blue",
        "aave-v3",
    ),
    timeout_s: float = 6.0,
    now_ms: int | None = None,
    url: str = DEFILLAMA_BORROW_POOLS_URL,
    hyperliquid_only: bool = False,
) -> dict[str, BorrowReserveState]:
    """Optional DeFiLlama public yields fallback for live spot-borrow rates.

    ``hyperliquid_only`` drops pools of other chains: their coin cannot be borrowed on HyperCore, at any rate.
    """
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    proj_set = {p.strip().lower() for p in projects if p.strip()}
    own_client = client is None
    http_client = client or make_client(timeout=timeout_s, retries=2)
    try:
        req_url, req_headers = resolve_defillama_request(url)
        resp = http_client.get(req_url, headers=req_headers or None)
        if resp.status_code != 200:
            return {}
        body = resp.json()
        pools = body.get("data") if isinstance(body, Mapping) else body
        if not isinstance(pools, list):
            return {}
        def _chain_rank(chain_raw: str) -> int:
            c = chain_raw.strip().lower()
            if "hyperliquid" in c or "hyperevm" in c:
                return 2
            if not c:
                return 1
            return 0

        best_by_coin: dict[str, tuple[tuple[int, int, float], BorrowReserveState]] = {}
        for pool in pools:
            if not isinstance(pool, Mapping):
                continue
            proj = str(pool.get("project") or "").strip().lower()
            chain = str(pool.get("chain") or "")
            symbol = str(pool.get("symbol") or "").strip().upper()
            borrow_apr = opt_finite_float(pool.get("apyBaseBorrow"))
            if (proj_set and proj not in proj_set) or not symbol or "-" in symbol or "/" in symbol or borrow_apr is None or borrow_apr < 0.0:
                continue
            supplied_usd = max(0.0, opt_finite_float(pool.get("totalSupplyUsd")) or opt_finite_float(pool.get("tvlUsd")) or 0.0)
            borrowed_usd = max(0.0, opt_finite_float(pool.get("totalBorrowUsd")) or 0.0)
            if hyperliquid_only and _chain_rank(chain) == 0:
                continue
            avail_usd = max(0.0, supplied_usd - borrowed_usd)
            util_pct = (borrowed_usd / supplied_usd * 100.0) if supplied_usd > 1e-9 else 0.0
            cand = BorrowReserveState(
                coin=symbol, borrow_apr_pct=round(borrow_apr, 4),
                supply_apr_pct=round(max(0.0, opt_finite_float(pool.get("apyBase")) or 0.0), 4),
                utilization_pct=round(min(100.0, max(0.0, util_pct)), 4),
                available_liquidity_usd=round(avail_usd, 2), total_borrowed_usd=round(borrowed_usd, 2),
                total_supplied_usd=round(supplied_usd, 2), source=f"defillama:{proj}" if proj else "defillama",
                ts_ms=ts_now,
            )
            # Prefer HyperEVM/Hyperliquid pools over other chains, healthy (<90% util) over unhealthy, then liquidity.
            cand_key = (_chain_rank(chain), 1 if cand.utilization_pct < 90.0 else 0, cand.available_liquidity_usd)
            prev_entry = best_by_coin.get(symbol)
            if prev_entry is None or cand_key > prev_entry[0]:
                best_by_coin[symbol] = (cand_key, cand)
        return {sym: entry[1] for sym, entry in best_by_coin.items()}
    except Exception:
        return {}
    finally:
        if own_client:
            http_client.close()


def fetch_live_borrow_reserves(
    client: httpx.Client | None = None,
    *,
    info_url: str = HL_INFO_URL,
    allow_defillama_fallback: bool = True,
    max_age_s: float = 300.0,
    cache_path: Path | None = None,
    timeout_s: float = 5.0,
    now_ms: int | None = None,
    use_cache: bool | None = None,
) -> dict[str, BorrowReserveState]:
    """Fetch HyperCore borrow reserves, falling back to DeFiLlama's Hyperliquid pools if empty."""
    reserves = fetch_hypercore_borrow_reserves(
        client, info_url=info_url, timeout_s=timeout_s, max_age_s=max_age_s, cache_path=cache_path, now_ms=now_ms, use_cache=use_cache
    )
    if reserves or not allow_defillama_fallback:
        return reserves
    return fetch_defillama_borrow_rates(client, timeout_s=timeout_s, now_ms=now_ms, hyperliquid_only=True)


__all__ = [
    "HL_INFO_URL", "DEFILLAMA_BORROW_POOLS_URL", "DEFILLAMA_POOLS_URL", "BRIDGE_TOKEN_ALIASES",
    "BorrowReserveState", "BorrowGateDecision", "clear_borrow_cache",
    "parse_hypercore_borrow_reserve_states", "evaluate_borrow_gate",
    "fetch_hypercore_borrow_reserves", "fetch_defillama_borrow_rates", "fetch_live_borrow_reserves",
]
