"""Read-only Testnet ``/info`` queries: markets, books, funding and one account."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import httpx

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import strict_float
from hl_quant.execution.contracts import TESTNET_INFO_URL
from hl_quant.execution.testnet.parse import opt_float
from hl_quant.execution.testnet_account import IncompleteAccountError, _held_size
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.precision import safe_int
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, BookTop

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def _post_testnet_info(
    client: httpx.Client,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    retry_delay_s: float = 0.05,
) -> httpx.Response:
    """POST to Hyperliquid Testnet ``/info`` with bounded retry on HTTP 429 / 5xx / transport errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(TESTNET_INFO_URL, json=payload)
            status_code = int(getattr(resp, "status_code", 200))
            if status_code == 429 or status_code >= 500:
                if attempt < max_attempts:
                    time.sleep(retry_delay_s * attempt)
                    continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code != 429
            ):
                raise
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(retry_delay_s * attempt)
    assert last_exc is not None
    raise last_exc


def fetch_testnet_meta(client: httpx.Client) -> dict[str, AssetSpec]:
    resp = _post_testnet_info(client, {"type": "meta"})
    universe = (resp.json() or {}).get("universe") or []
    out: dict[str, AssetSpec] = {}
    for item in universe:
        if item.get("isDelisted"):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            margin_mode = str(item.get("marginMode") or ("onlyIsolated" if item.get("onlyIsolated") else "normal"))
            only_isolated = bool(item.get("onlyIsolated", False) or margin_mode in {"strictIsolated", "noCross", "onlyIsolated"})
            raw_gm = item.get("growthMode")
            growth_mode = raw_gm is True or str(raw_gm or "").strip().lower() in {"enabled", "true", "1"}
            out[name] = AssetSpec(
                coin=name,
                sz_decimals=int(item.get("szDecimals", 2)),
                max_leverage=int(item.get("maxLeverage", 10)),
                only_isolated=only_isolated,
                margin_mode=margin_mode,
                growth_mode=growth_mode,
            )
    return out


def _top_n_depth_usd(side_levels: Any, n: int = 5) -> float:
    if not isinstance(side_levels, list):
        return 0.0
    total = 0.0
    for lv in side_levels[: max(1, int(n))]:
        if not isinstance(lv, dict):
            continue
        px = opt_float(lv.get("px", 0.0) or 0.0)
        sz = opt_float(lv.get("sz", 0.0) or 0.0)
        if px is None or sz is None:
            continue
        if math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0:
            total += px * sz
    return total


def _level_px(side: Any) -> float | None:
    if not (isinstance(side, list) and side and isinstance(side[0], dict)):
        return None
    try:
        px = strict_float(side[0].get("px"))
    except (TypeError, ValueError):
        return None
    return px if math.isfinite(px) and px > 0 else None


def strip_own_orders_from_l2_levels(
    levels: Any,
    open_orders: list[dict[str, Any]] | None,
    coin: str,
) -> list[list[dict[str, Any]]]:
    """Subtract our own resting orders on ``coin`` from Hyperliquid ``l2Book`` ``[bids, asks]``.

    Prevents a resting orphan-unwind ALO order we placed on an empty side from making a 1-sided
    book appear 2-sided on the next cycle (which would cancel the order and oscillate).
    """
    if not (isinstance(levels, list) and len(levels) == 2):
        return [[], []]
    raw_bids = [lv for lv in (levels[0] or []) if isinstance(lv, dict)]
    raw_asks = [lv for lv in (levels[1] or []) if isinstance(lv, dict)]
    if not open_orders:
        return [raw_bids, raw_asks]

    own_by_side: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for oo in open_orders:
        if not isinstance(oo, dict) or oo.get("isTrigger") is True or str(oo.get("coin") or "").strip() != coin:
            continue
        side_raw = str(oo.get("side") or "").strip().upper()
        if side_raw in {"B", "BUY"}:
            s_idx = 0
        elif side_raw in {"A", "S", "SELL"}:
            s_idx = 1
        else:
            continue
        raw_px = oo.get("limitPx", oo.get("px", oo.get("limit_px")))
        raw_sz = oo.get("sz", oo.get("origSz"))
        px_val = opt_float(raw_px)
        sz_val = opt_float(raw_sz)
        if px_val is None or sz_val is None:
            continue
        if math.isfinite(px_val) and px_val > 0 and math.isfinite(sz_val) and sz_val > 0:
            own_by_side[s_idx].append((px_val, sz_val))

    if not own_by_side[0] and not own_by_side[1]:
        return [raw_bids, raw_asks]

    cleaned: list[list[dict[str, Any]]] = [[], []]
    for s_idx, side_levels in enumerate((raw_bids, raw_asks)):
        own_list = own_by_side[s_idx]
        if not own_list:
            cleaned[s_idx] = side_levels
            continue
        for lv in side_levels:
            lv_px = opt_float(lv.get("px"))
            lv_sz = opt_float(lv.get("sz", 0.0) or 0.0)
            if lv_px is None or lv_sz is None:
                continue
            if not (math.isfinite(lv_px) and lv_px > 0 and math.isfinite(lv_sz) and lv_sz > 0):
                continue
            lv_n = safe_int(lv.get("n")) if "n" in lv else None
            tol = max(1e-9, 1e-6 * lv_px)
            matched_sz = 0.0
            matched_n = 0
            for oo_px, oo_sz in own_list:
                if abs(oo_px - lv_px) <= tol:
                    matched_sz += oo_sz
                    matched_n += 1
            if matched_n == 0:
                cleaned[s_idx].append(lv)
                continue
            rem_sz = lv_sz - matched_sz
            rem_n = (lv_n - matched_n) if lv_n is not None else None
            if rem_sz <= max(1e-9, 1e-6 * lv_sz) or (rem_n is not None and rem_n <= 0):
                continue
            upd = dict(lv)
            upd["sz"] = f"{rem_sz:.10g}"
            if rem_n is not None:
                upd["n"] = rem_n
            cleaned[s_idx].append(upd)
    return cleaned


def fetch_testnet_book_tops_and_depth(
    client: httpx.Client,
    coins: list[str],
    *,
    open_orders: list[dict[str, Any]] | None = None,
    depth_levels: int = 5,
) -> tuple[dict[str, BookTop], dict[str, BookDepthUSD]]:
    """Return ``(book_tops, book_depth_usd)`` from one ``l2Book`` call per coin.

    ``book_depth_usd[coin]`` holds ``(top_n_bid_usd, top_n_ask_usd)`` after stripping our own
    resting orders so thin-book entry filters see genuine Resting counterparty liquidity.
    """
    out: dict[str, BookTop] = {}
    depths: dict[str, BookDepthUSD] = {}
    for coin in sorted(set(coins)):
        resp = _post_testnet_info(client, {"type": "l2Book", "coin": coin})
        book = resp.json()
        levels = book.get("levels") if isinstance(book, dict) else None
        if not (isinstance(levels, list) and len(levels) == 2):
            out[coin] = (None, None, 0)
            depths[coin] = (0.0, 0.0)
            continue
        eff_levels = strip_own_orders_from_l2_levels(levels, open_orders, coin) if open_orders else levels
        # Exchange-side book time, so the stale-feed gate measures real quote age.
        book_ms = book.get("time")
        observed_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(time.time() * 1000)
        out[coin] = (_level_px(eff_levels[0]), _level_px(eff_levels[1]), observed_ms)
        depths[coin] = (_top_n_depth_usd(eff_levels[0], depth_levels), _top_n_depth_usd(eff_levels[1], depth_levels))
    return out, depths


def fetch_testnet_book_tops(
    client: httpx.Client,
    coins: list[str],
    *,
    open_orders: list[dict[str, Any]] | None = None,
) -> dict[str, BookTop]:
    """Return ``{coin: (best_bid | None, best_ask | None, observed_ms)}`` including one-sided books.

    A well-formed but empty/one-sided book (routine on thin Testnet alts) keeps a positive
    ``observed_ms``; a malformed response is marked ``observed_ms == 0`` so callers can tell a
    genuine feed failure apart from an illiquid market. When ``open_orders`` is supplied, our own
    resting liquidity is stripped first so a self-quote never fakes a two-sided book.
    """
    return fetch_testnet_book_tops_and_depth(client, coins, open_orders=open_orders)[0]


def two_sided_bbo(tops: dict[str, BookTop]) -> dict[str, tuple[float, float, int]]:
    """Keep only coins with a valid two-sided book: ``{coin: (bid, ask, observed_ms)}``."""
    out: dict[str, tuple[float, float, int]] = {}
    for coin, (bid, ask, ms) in tops.items():
        if bid is not None and ask is not None and ask >= bid > 0:
            out[coin] = (bid, ask, ms)
    return out


def fetch_testnet_bbo(client: httpx.Client, coins: list[str]) -> dict[str, tuple[float, float, int]]:
    """Return ``{coin: (best_bid, best_ask, observed_ms)}`` from Hyperliquid Testnet ``l2Book``."""
    return two_sided_bbo(fetch_testnet_book_tops(client, coins))


def fetch_testnet_account(client: httpx.Client, account_address: str) -> AccountSnapshot:
    """Read live Hyperliquid Testnet clearinghouse state & open orders (read-only).

    Raises :class:`IncompleteAccountError` when a reply lacks the positions or the open orders. Read as an empty
    account, it would let the planner buy what the account already holds.
    """
    st_resp = _post_testnet_info(client, {"type": "clearinghouseState", "user": account_address})
    st = st_resp.json()
    if not isinstance(st, dict) or not isinstance(st.get("marginSummary"), dict) or not isinstance(st.get("assetPositions"), list):
        raise IncompleteAccountError("clearinghouseState has no marginSummary or assetPositions")
    margin = st["marginSummary"]
    perps_eq = float(margin.get("accountValue", 0.0))
    used_margin = float(margin.get("totalMarginUsed", 0.0))
    withdrawable = float(st.get("withdrawable", 0.0))
    equity = perps_eq
    perps_equity = perps_eq
    free_margin = max(0.0, perps_eq - used_margin)

    positions_sz: dict[str, float] = {}
    position_leverage: dict[str, tuple[str, int]] = {}
    position_notional_usd: dict[str, float] = {}
    position_entry_px: dict[str, float] = {}
    position_unrealized_pnl_usd: dict[str, float] = {}
    for entry in st["assetPositions"]:
        pos, coin, szi = _held_size(entry)
        if abs(szi) > 1e-12:
            positions_sz[coin] = szi
            pos_val = abs(float(pos.get("positionValue", 0.0) or 0.0))
            if pos_val <= 0.0:
                pos_val = abs(szi) * abs(float(pos.get("entryPx", 0.0) or 0.0))
            if pos_val > 0.0:
                position_notional_usd[coin] = math.copysign(pos_val, szi)
            entry_px = float(pos.get("entryPx", 0.0) or 0.0)
            if math.isfinite(entry_px) and entry_px > 0.0:
                position_entry_px[coin] = entry_px
            upnl = float(pos.get("unrealizedPnl", 0.0) or 0.0)
            if math.isfinite(upnl):
                position_unrealized_pnl_usd[coin] = upnl
            lev = dict_or_empty(pos.get("leverage"))
            if lev:
                position_leverage[coin] = (str(lev.get("type", "cross")), int(float(lev.get("value", 1))))

    # Hyperliquid Unified Account keeps settled + live equity inside ``spot.USDC.total``
    # (verified 1:1 against ``portfolio.accountValueHistory``) with locked perp margin
    # and open-order holds inside ``spot.USDC.hold``; avoid double-counting perps_eq.
    abstraction = ""
    try:
        ua_resp = _post_testnet_info(client, {"type": "userAbstraction", "user": account_address})
        ua_val = ua_resp.json()
        if isinstance(ua_val, str):
            abstraction = ua_val
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in {400, 404, 422}:
            raise
    except ValueError:
        abstraction = ""

    spot_resp = _post_testnet_info(client, {"type": "spotClearinghouseState", "user": account_address})
    spot_payload = spot_resp.json()
    spot_balances = (spot_payload.get("balances") or []) if isinstance(spot_payload, dict) else []
    is_unified_acct = abstraction in {"unifiedAccount", "portfolioMargin"} if abstraction else False
    usd_spot_stables = {"USDH", "USDE", "USDT", "USDT0"}
    non_usdc_coins = [
        str(b.get("coin") or "").strip()
        for b in spot_balances
        if isinstance(b, dict)
        and str(b.get("coin") or "").strip() not in {"", "USDC"}
        and float(b.get("total", 0.0) or 0.0) > 1e-12
    ]
    spot_px_by_coin: dict[str, float] = {s: 1.0 for s in usd_spot_stables}
    if non_usdc_coins:
        try:
            sm_resp = _post_testnet_info(client, {"type": "spotMetaAndAssetCtxs"})
            sm_val = sm_resp.json()
            if isinstance(sm_val, list) and len(sm_val) == 2 and isinstance(sm_val[0], dict):
                tokens = sm_val[0].get("tokens") or []
                u_pairs = sm_val[0].get("universe") or []
                s_ctxs = sm_val[1] or []
                tok_idx_to_name = {
                    int(t["index"]): str(t.get("name") or "").strip()
                    for t in tokens
                    if isinstance(t, dict) and t.get("index") is not None
                }
                s_ctx_by_coin = {
                    str(c.get("coin") or "").strip(): c
                    for c in s_ctxs
                    if isinstance(c, dict) and str(c.get("coin") or "").strip()
                }
                for pair_u in u_pairs:
                    if not isinstance(pair_u, dict):
                        continue
                    s_ctx = s_ctx_by_coin.get(str(pair_u.get("name") or "").strip())
                    if not isinstance(s_ctx, dict):
                        continue
                    p_toks = pair_u.get("tokens") or []
                    if len(p_toks) == 2 and int(p_toks[1]) == 0:  # quoted in USDC (token 0)
                        b_name = tok_idx_to_name.get(int(p_toks[0]), "")
                        m_px = float(s_ctx.get("midPx") or s_ctx.get("markPx") or 0.0)
                        if b_name and math.isfinite(m_px) and m_px > 0:
                            spot_px_by_coin[b_name] = m_px
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            _logger.warning(
                "testnet_spot_meta_fetch_failed; non-USDC spot balances fall back to stable=1/other=0 pricing: %s",
                safe_exc_summary(exc),
            )
    non_usdc_spot_usd = 0.0
    for bal in spot_balances:
        if not isinstance(bal, dict):
            continue
        c_bal = str(bal.get("coin") or "").strip()
        if c_bal in {"", "USDC"}:
            continue
        tot_b = float(bal.get("total", 0.0) or 0.0)
        px_b = spot_px_by_coin.get(c_bal, 1.0 if c_bal.upper() in usd_spot_stables else 0.0)
        if tot_b > 0 and px_b > 0:
            non_usdc_spot_usd += tot_b * px_b

    usdc_found = False
    spot_usdc_total = 0.0
    spot_usdc_hold = 0.0
    for bal in spot_balances:
        if str(bal.get("coin")) == "USDC":
            usdc_found = True
            spot_total = float(bal.get("total", 0.0))
            spot_hold = float(bal.get("hold", 0.0))
            spot_usdc_total = max(0.0, spot_total) if math.isfinite(spot_total) else 0.0
            spot_usdc_hold = max(0.0, spot_hold) if math.isfinite(spot_hold) else 0.0
            if spot_total > 0 or is_unified_acct or non_usdc_spot_usd > 0:
                if abstraction:
                    is_unified = abstraction in {"unifiedAccount", "portfolioMargin"}
                else:
                    # Standard Accounts at 100% Perp margin have perps_eq > 0, withdrawable == 0, and spot_hold == 0;
                    # Unified Accounts mirror locked perp equity inside spot.USDC.hold (spot_hold >= 0.9 * perps_eq).
                    is_unified = withdrawable <= 0.0 and (
                        (perps_eq <= 0.0 and (spot_hold > 0.0 or bool(positions_sz)))
                        or (spot_hold > 0.0 and perps_eq > 0.0 and spot_hold >= 0.9 * perps_eq)
                    )
                is_unified_acct = is_unified
                if is_unified:
                    equity = max(0.0, spot_total) + non_usdc_spot_usd
                    perps_equity = equity
                    free_margin = max(0.0, spot_total - spot_hold)
                else:
                    # Standard Account: separate Perps and Spot wallets; Spot USDC cannot
                    # margin Perps without an explicit usdClassTransfer.
                    equity = perps_eq + max(0.0, spot_total) + non_usdc_spot_usd
                    perps_equity = perps_eq
                    free_margin = max(0.0, perps_eq - used_margin)
            break
    if not usdc_found and non_usdc_spot_usd > 0:
        if is_unified_acct:
            equity = non_usdc_spot_usd
            perps_equity = non_usdc_spot_usd
            free_margin = max(0.0, non_usdc_spot_usd - used_margin)
        else:
            equity = perps_eq + non_usdc_spot_usd
            perps_equity = perps_eq
            free_margin = max(0.0, perps_eq - used_margin)

    open_orders: list[dict[str, Any]] = []
    got_open_orders = False
    try:
        foo_resp = _post_testnet_info(client, {"type": "frontendOpenOrders", "user": account_address})
        foo_val = foo_resp.json()
        if isinstance(foo_val, list):
            open_orders = [o for o in foo_val if isinstance(o, dict)]
            got_open_orders = True
    except Exception:
        open_orders = []
    if not got_open_orders:
        oo_resp = _post_testnet_info(client, {"type": "openOrders", "user": account_address})
        oo_val = oo_resp.json()
        if not isinstance(oo_val, list):
            raise IncompleteAccountError("neither frontendOpenOrders nor openOrders returned a list")
        open_orders = [o for o in oo_val if isinstance(o, dict)]
    recent_fills: list[dict[str, Any]] | None = None
    try:
        fills_resp = _post_testnet_info(client, {"type": "userFills", "user": account_address})
        fills_val = fills_resp.json()
        if isinstance(fills_val, list):
            recent_fills = [f for f in fills_val if isinstance(f, dict)]
    except Exception:
        recent_fills = None
    return AccountSnapshot(
        equity_usd=equity,
        free_margin_usd=free_margin,
        positions_sz=positions_sz,
        open_orders=open_orders,
        observed_at_ms=int(time.time() * 1000),
        position_leverage=position_leverage,
        position_notional_usd=position_notional_usd,
        position_entry_px=position_entry_px,
        position_unrealized_pnl_usd=position_unrealized_pnl_usd,
        perps_equity_usd=perps_equity,
        is_unified=is_unified_acct,
        spot_usdc_usd=spot_usdc_total,
        spot_usdc_hold_usd=spot_usdc_hold,
        recent_fills=recent_fills,
    )


def fetch_testnet_funding_apr(client: httpx.Client) -> dict[str, float]:
    """Read current annualized funding APR (%) per coin from Hyperliquid Testnet ``metaAndAssetCtxs``."""
    try:
        resp = _post_testnet_info(client, {"type": "metaAndAssetCtxs"})
        payload = resp.json()
        if not (isinstance(payload, list) and len(payload) == 2):
            return {}
        meta, ctxs = payload
        out: dict[str, float] = {}
        for u, ctx in zip(meta.get("universe") or [], ctxs or [], strict=False):
            coin = str(u.get("name") or "").strip()
            if coin:
                out[coin] = float(ctx.get("funding", 0.0) or 0.0) * 24.0 * 365.0 * 100.0
        return out
    except Exception:
        return {}
