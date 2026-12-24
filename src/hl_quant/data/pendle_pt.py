"""Pendle v2 principal tokens: which may be bought, and what every live series of them is worth.

One answer of ``/core/v1/markets/all`` gives two lists. ``parse_pendle_v2_pt_markets`` applies the entry filters of
the Yield Stack (audited allowlist, implied yield, liquidity, days to maturity). ``parse_pendle_v2_pt_marks`` does
not: it prices lots already held (``portfolio.yield_stack_mix``).
"""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any

import httpx

from hl_quant.common.degradation import warn_degraded
from hl_quant.common.num import as_float

PENDLE_V2_MARKETS_ALL_URL = "https://api-v2.pendle.finance/core/v1/markets/all"
EXCLUDED_ASSETS: frozenset[str] = frozenset(
    {"STUSDS", "SUSDFR", "USD3", "SUSD3", "APYUSD", "APXUSD", "USR", "RLP"}
)
MIN_PENDLE_PT_LIQUIDITY_USD = 2_000_000.0
MIN_HYPEREVM_PENDLE_PT_LIQUIDITY_USD = 500_000.0
MIN_PENDLE_PT_TTM_DAYS = 14.0
MAX_PENDLE_PT_TTM_DAYS = 180.0
# Implied yields a new PT lot may be bought at; outside the range the quote is a depeg or a broken pool.
MIN_PENDLE_PT_IMPLIED_PCT = 0.5
MAX_PENDLE_PT_IMPLIED_PCT = 45.0
_CHAIN_ID_NAMES: dict[int, str] = {
    1: "Ethereum",
    42161: "Arbitrum",
    8453: "Base",
    999: "HyperEVM",
    143: "Monad",
}
_PENDLE_PT_ALLOWLIST: tuple[tuple[str, str, float, bool], ...] = (
    # (symbol_substring_upper, issuer_group, bridge_roll_drag_pct, is_hype_lst)
    ("SUSDAI", "usdai", 0.50, False),
    ("STRUSD", "tori", 0.40, False),
    ("SUSDX", "axis", 0.40, False),
    ("SIUSD", "infinifi", 0.40, False),
    ("SUSDE", "ethena", 0.40, False),
    ("KHYPE", "kinetiq", 0.40, True),
)


def _live_pendle_pt_series(raw_markets: list[dict[str, Any]], *, ref_ms: int) -> list[dict[str, Any]]:
    """Every unexpired, quoted series of the allowlisted PTs, before any entry filter."""
    out: list[dict[str, Any]] = []
    for m in raw_markets:
        if not isinstance(m, dict):
            continue
        chain_id = int(as_float(m.get("chainId"), 0.0))
        if chain_id not in _CHAIN_ID_NAMES:
            continue
        name = str(m.get("name") or m.get("symbol") or "").strip()
        sym_up = name.upper()
        if not sym_up:
            continue
        # Reject any excluded trap protocol/asset before allowlist matching
        if any(ex in sym_up for ex in EXCLUDED_ASSETS):
            continue
        details = m["details"] if isinstance(m.get("details"), dict) else m
        # Always a fraction: a deep depeg quotes 15.6 (1 560% a year), which must not read as 15.6%.
        implied_pct = as_float(details.get("impliedApy"), as_float(m.get("impliedApy"), 0.0)) * 100.0
        if implied_pct <= 0.0:
            continue
        liq_raw = details.get("liquidity", m.get("liquidity"))
        liq_usd = as_float(liq_raw.get("usd") if isinstance(liq_raw, dict) else liq_raw, 0.0)
        tvl_raw = details.get("totalTvl", m.get("totalTvl"))
        tvl_usd = as_float(tvl_raw.get("usd") if isinstance(tvl_raw, dict) else tvl_raw, liq_usd)
        expiry_raw = m.get("expiry")
        ttm_days = 0.0
        if isinstance(expiry_raw, (int, float)) and expiry_raw > 0:
            exp_ms = int(expiry_raw * 1000) if expiry_raw < 10_000_000_000 else int(expiry_raw)
            ttm_days = (exp_ms - ref_ms) / 86_400_000.0
        elif isinstance(expiry_raw, str) and expiry_raw.strip():
            try:
                dt_exp = datetime.fromisoformat(expiry_raw.strip().replace("Z", "+00:00"))
                ttm_days = (dt_exp.timestamp() * 1000.0 - ref_ms) / 86_400_000.0
            except ValueError:
                ttm_days = 0.0
        if ttm_days <= 0.0:
            continue
        matched: tuple[str, float, bool] | None = None
        for token_sub, group, drag_pct, is_hype_lst in _PENDLE_PT_ALLOWLIST:
            if token_sub in sym_up:
                matched = (group, drag_pct, is_hype_lst)
                break
        if matched is None:
            continue
        issuer_group, drag_pct, is_hype_lst = matched
        if is_hype_lst and chain_id != 999:
            continue
        out.append(
            {
                "symbol": name if sym_up.startswith("PT-") else f"PT-{name}",
                "issuer_group": issuer_group,
                "chain": _CHAIN_ID_NAMES[chain_id],
                "chain_id": chain_id,
                "implied_pct": implied_pct,
                "drag_pct": drag_pct,
                "liq_usd": liq_usd,
                "tvl_usd": tvl_usd,
                "ttm_days": ttm_days,
                "is_hype_lst": is_hype_lst,
                "pt": str(m.get("pt") or ""),
                "asset": str(m.get("accountingAsset") or ""),
            }
        )
    return out


def parse_pendle_v2_pt_marks(raw_markets: list[dict[str, Any]], *, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Live net yield of every allowlisted stable PT series, whatever its yield, liquidity or days to maturity.

    The entry filters keep a depegged or drained PT from being bought. A lot already held must still be marked at
    its price, or its loss never reaches the NAV.
    """
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    return [
        {
            "symbol": s["symbol"],
            "issuer_group": s["issuer_group"],
            "chain": s["chain"],
            "net_apr_pct": round(s["implied_pct"] - s["drag_pct"], 2),
            "liquidity_usd": round(s["liq_usd"], 2),
            "maturity_ms": int(ref_ms + s["ttm_days"] * 86_400_000.0),
            # ``chain id-address`` of the PT and of the stablecoin it redeems to (``apps.issuer_watch``).
            "pt": s["pt"],
            "asset": s["asset"],
        }
        for s in _live_pendle_pt_series(raw_markets, ref_ms=ref_ms)
        if not s["is_hype_lst"] and s["liq_usd"] > 0.0
    ]


def parse_pendle_v2_pt_markets(
    raw_markets: list[dict[str, Any]],
    *,
    now_ms: int | None = None,
    min_liquidity_usd: float = MIN_PENDLE_PT_LIQUIDITY_USD,
    min_hyperevm_liquidity_usd: float = MIN_HYPEREVM_PENDLE_PT_LIQUIDITY_USD,
    min_ttm_days: float = MIN_PENDLE_PT_TTM_DAYS,
    max_ttm_days: float = MAX_PENDLE_PT_TTM_DAYS,
) -> list[dict[str, Any]]:
    """Filter Pendle v2 `/core/v1/markets/all` entries to audited, liquid, non-trap fixed-yield PTs."""
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    best_by_group: dict[str, dict[str, Any]] = {}
    for s in _live_pendle_pt_series(raw_markets, ref_ms=ref_ms):
        if not (MIN_PENDLE_PT_IMPLIED_PCT <= s["implied_pct"] <= MAX_PENDLE_PT_IMPLIED_PCT):
            continue
        if not (min_ttm_days <= s["ttm_days"] <= max_ttm_days):
            continue
        if s["liq_usd"] < (min_hyperevm_liquidity_usd if s["is_hype_lst"] else min_liquidity_usd):
            continue
        issuer_group = s["issuer_group"]
        row = {
            "symbol": s["symbol"],
            "issuer_group": issuer_group,
            "chain": s["chain"],
            "chain_id": s["chain_id"],
            "implied_apy_pct": round(s["implied_pct"], 2),
            "bridge_roll_drag_pct": s["drag_pct"],
            "net_deposit_apr_pct": round(max(0.0, s["implied_pct"] - s["drag_pct"]), 2),
            "liquidity_usd": round(s["liq_usd"], 2),
            "tvl_usd": round(s["tvl_usd"], 2),
            "days_to_maturity": round(s["ttm_days"], 1),
            "is_hype_lst": s["is_hype_lst"],
        }
        prev = best_by_group.get(issuer_group)
        if prev is None or (row["days_to_maturity"] >= 20.0 and row["liquidity_usd"] >= 2_000_000.0, row["implied_apy_pct"], row["liquidity_usd"]) > (prev["days_to_maturity"] >= 20.0 and prev["liquidity_usd"] >= 2_000_000.0, prev["implied_apy_pct"], prev["liquidity_usd"]):
            best_by_group[issuer_group] = row
    return sorted(best_by_group.values(), key=lambda r: (-r["net_deposit_apr_pct"], -r["liquidity_usd"]))


def fetch_pendle_v2_pt_markets(
    client: httpx.Client,
    *,
    pendle_url: str = PENDLE_V2_MARKETS_ALL_URL,
    now_ms: int | None = None,
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """``(feed ok, PTs open to new money, marks of every live series)`` from Pendle v2.

    An outage returns ``(False, [], [])``: the allocator then keeps held PTs at their last mark.
    """
    try:
        r = client.get(pendle_url, timeout=15.0)
        if r.status_code != 200:
            raise RuntimeError(f"Pendle markets HTTP {r.status_code}")
        payload = r.json()
        raw_list = payload.get("markets") if isinstance(payload, dict) else payload
        if not isinstance(raw_list, list) or not raw_list:
            raise RuntimeError("Pendle markets payload is empty or malformed")
        return True, parse_pendle_v2_pt_markets(raw_list, now_ms=now_ms), parse_pendle_v2_pt_marks(raw_list, now_ms=now_ms)
    except Exception as exc:
        warn_degraded(__name__, "pendle_pt_markets", exc)
        return False, [], []
