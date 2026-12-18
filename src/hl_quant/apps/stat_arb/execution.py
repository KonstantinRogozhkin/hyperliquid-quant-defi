"""Passive ALO quotes and L2 slippage for the two legs of a pair."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import httpx

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.stat_arb.config import StatArbPaperConfig
from hl_quant.common.num import as_float
from hl_quant.hl_mm_avellaneda_stoikov import is_hip3_growth_market


def _blocked_passive_quote(
    coin: str,
    side: str,
    *,
    px: float,
    cfg: StatArbPaperConfig,
    reduce_only: bool,
    reason: str,
) -> Any:
    from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote

    mid = max(0.0, float(px))
    fee = float(cfg.maker_fee_bps)
    return PassiveLegExecutionQuote(
        coin=coin,
        side=side,
        limit_px=0.0,
        sz=0.0,
        notional_usd=0.0,
        tif="Alo",
        reduce_only=bool(reduce_only),
        mid_px=mid,
        fair_px=mid,
        reservation_px=mid,
        best_bid=0.0,
        best_ask=0.0,
        half_spread_bps=0.0,
        tkan_tilt_bps=0.0,
        maker_fee_bps=fee,
        fill_prob_est=0.0,
        expected_spread_capture_bps=0.0,
        expected_edge_bps=0.0,
        expected_net_edge_bps=-fee,
        effective_cost_bps=float(cfg.one_way_cost_bps),
        post_only_safe=False,
        used_fallback=True,
        used_l2_fallback=True,
        fallback_reason=reason,
        halt_reason=reason,
    )


def _effective_leg_maker_fee_bps(
    coin: str,
    cfg: StatArbPaperConfig,
    maker_fee_bps_by_coin: dict[str, float] | None = None,
) -> float:
    """Return effective one-way maker fee (bps) using fetched HIP-3 metadata when available."""
    if maker_fee_bps_by_coin and coin in maker_fee_bps_by_coin:
        return float(maker_fee_bps_by_coin[coin])
    if is_hip3_growth_market(coin) and cfg.enable_hip3_growth_pairs:
        return float(cfg.hip3_growth_maker_fee_bps)
    return float(cfg.maker_fee_bps)


def _estimate_l2_book_slippage_bps(
    book: Any,
    side: str,
    notional_usd: float,
    mid_px: float,
) -> float:
    """Estimate extra L2 depth slippage (bps) beyond BBO for ``notional_usd``."""
    if book is None or notional_usd <= 0.0 or mid_px <= 0.0 or not math.isfinite(mid_px):
        return 0.0
    from hl_quant.hl_mm_avellaneda_stoikov import L2BookSnapshot

    s_norm = str(side or "").strip().lower()
    is_buy = s_norm in {"buy", "long", "b"}
    if isinstance(book, L2BookSnapshot):
        top_px = book.best_ask if is_buy else book.best_bid
        top_sz = book.ask_sz1 if is_buy else book.bid_sz1
        top_usd = max(0.0, float(top_px) * float(top_sz))
        if top_usd <= 0.0 or notional_usd <= top_usd:
            return 0.0
        half_sp = max(0.25, 0.5 * float(book.book_spread_bps))
        excess_ratio = (notional_usd - top_usd) / max(top_usd, 1.0)
        return round(min(25.0, half_sp * excess_ratio), 4)
    if isinstance(book, (tuple, list)) and len(book) == 2:
        levels = book[1] if is_buy else book[0]
        if not isinstance(levels, (list, tuple)) or not levels:
            return 0.0
        try:
            bbo_px = float(levels[0][0])
        except (TypeError, ValueError, IndexError):
            return 0.0
        if not math.isfinite(bbo_px) or bbo_px <= 0.0:
            return 0.0
        vwap_px, filled_usd = cds.compute_book_vwap(list(levels), notional_usd)
        if vwap_px is None or vwap_px <= 0.0:
            return 0.0
        depth_slip = (
            ((vwap_px - bbo_px) / mid_px * 1e4)
            if is_buy
            else ((bbo_px - vwap_px) / mid_px * 1e4)
        )
        depth_slip = max(0.0, depth_slip)
        if filled_usd < notional_usd * 0.99:
            shortfall_frac = (notional_usd - filled_usd) / max(notional_usd, 1.0)
            depth_slip += 5.0 * shortfall_frac
        return round(min(50.0, depth_slip), 4)
    return 0.0


def _quote_alo_pair_legs(
    coin_a: str,
    coin_b: str,
    side_a: str,
    side_b: str,
    notional_a: float,
    notional_b: float,
    *,
    marks: dict[str, float],
    hl_quotes: dict[str, Any],
    l2_books: dict[str, Any] | None,
    book_fetcher: Callable[[str], Any] | None,
    http_client: httpx.Client | None,
    live_marks_provided: bool,
    info_url: str,
    cfg: StatArbPaperConfig,
    ts_ms: int,
    reduce_only: bool,
    l2_cache: dict[str, Any],
    maker_fee_bps_by_coin: dict[str, float] | None = None,
    out_slippage_bps: list[float] | None = None,
) -> tuple[Any, Any, float, float]:
    """Quote both Stat-Arb legs via ``compute_passive_execution_quote`` (Post-Only ALO)."""
    from hl_quant.hl_mm_avellaneda_stoikov import L2BookSnapshot, compute_passive_execution_quote

    def _get_book(coin: str) -> Any:
        if coin in l2_cache:
            return l2_cache[coin]
        book = None
        if l2_books is not None and coin in l2_books:
            book = l2_books[coin]
        elif book_fetcher is not None:
            try:
                book = book_fetcher(coin)
            except Exception:
                book = None
        elif http_client is not None and not live_marks_provided:
            try:
                book = cds.fetch_dex_l2_book(http_client, "hyperliquid", coin, info_url=info_url)
            except Exception:
                book = None
        l2_cache[coin] = book
        return book

    quotes_out: list[Any] = []
    eff_bps_out: list[float] = []
    for coin, side, ntl in ((coin_a, side_a, notional_a), (coin_b, side_b, notional_b)):
        leg_maker_fee = _effective_leg_maker_fee_bps(coin, cfg, maker_fee_bps_by_coin)
        base_min_alo = (
            max(float(cfg.min_alo_cost_bps), float(cfg.realistic_hl_min_alo_cost_bps))
            if cfg.enable_realistic_alo_slippage
            else float(cfg.min_alo_cost_bps)
        )
        leg_min_alo = min(base_min_alo, leg_maker_fee) if is_hip3_growth_market(coin) else base_min_alo
        px = float(marks.get(coin, 0.0) or 0.0)
        book = _get_book(coin)
        q_hl = hl_quotes.get(coin)
        bb: float | None = None
        ba: float | None = None
        if book is None and q_hl is not None and as_float(getattr(q_hl, "spread_bps", 0.0)) > 0.0 and px > 0.0:
            half = px * (as_float(q_hl.spread_bps) * 0.5e-4)
            bb = px - half
            ba = px + half
        if book is not None:
            if isinstance(book, L2BookSnapshot):
                if (
                    not math.isfinite(book.best_bid)
                    or not math.isfinite(book.best_ask)
                    or book.best_bid <= 0.0
                    or book.best_bid >= book.best_ask
                ):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
            elif isinstance(book, (tuple, list)) and len(book) == 2:
                raw_b_side, raw_a_side = book[0], book[1]
                if (raw_b_side is not None and not isinstance(raw_b_side, (list, tuple))) or (
                    raw_a_side is not None and not isinstance(raw_a_side, (list, tuple))
                ):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
                raw_bids, raw_asks = raw_b_side or [], raw_a_side or []
                if bool(raw_bids) != bool(raw_asks):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
                if raw_bids and raw_asks:
                    lvl_b, lvl_a = raw_bids[0], raw_asks[0]
                    bad_lvl = (
                        not isinstance(lvl_b, (tuple, list))
                        or len(lvl_b) != 2
                        or not isinstance(lvl_a, (tuple, list))
                        or len(lvl_a) != 2
                        or isinstance(lvl_b[0], bool)
                        or isinstance(lvl_b[1], bool)
                        or isinstance(lvl_a[0], bool)
                        or isinstance(lvl_a[1], bool)
                    )
                    if not bad_lvl:
                        try:
                            b0 = float(lvl_b[0])
                            qb0 = float(lvl_b[1])
                            a0 = float(lvl_a[0])
                            qa0 = float(lvl_a[1])
                        except (TypeError, ValueError):
                            bad_lvl = True
                        else:
                            if (
                                not math.isfinite(b0)
                                or not math.isfinite(qb0)
                                or not math.isfinite(a0)
                                or not math.isfinite(qa0)
                                or b0 <= 0.0
                                or a0 <= 0.0
                                or b0 >= a0
                            ):
                                bad_lvl = True
                    if bad_lvl:
                        quotes_out.append(
                            _blocked_passive_quote(
                                coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                            )
                        )
                        eff_bps_out.append(float(cfg.one_way_cost_bps))
                        continue
            else:
                quotes_out.append(
                    _blocked_passive_quote(
                        coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                    )
                )
                eff_bps_out.append(float(cfg.one_way_cost_bps))
                continue
        if book is None and (bb is None or ba is None) and px <= 0.0:
            quotes_out.append(
                _blocked_passive_quote(
                    coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="missing_mark_or_book"
                )
            )
            eff_bps_out.append(float(cfg.one_way_cost_bps))
            continue
        try:
            q = compute_passive_execution_quote(
                coin,
                side,
                l2_book=(book[0], book[1]) if isinstance(book, list) else book,
                best_bid=bb,
                best_ask=ba,
                mid_px=px if px > 0.0 else None,
                notional_usd=max(0.0, float(ntl)),
                urgency=cfg.alo_urgency,
                maker_fee_bps=leg_maker_fee,
                reduce_only=reduce_only,
                now_ms=ts_ms,
            )
        except (ValueError, TypeError):
            quotes_out.append(
                _blocked_passive_quote(
                    coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                )
            )
            eff_bps_out.append(float(cfg.one_way_cost_bps))
            continue
        ref_mid = float(q.mid_px) if float(q.mid_px) > 0.0 else px
        raw_l2_slip_bps = (
            _estimate_l2_book_slippage_bps(book, side, max(0.0, float(ntl)), ref_mid)
            if cfg.enable_realistic_alo_slippage and not q.used_fallback
            else 0.0
        )
        if cfg.enable_realistic_alo_slippage and raw_l2_slip_bps > 0.0:
            maker_frac = max(0.0, min(1.0, float(cfg.alo_maker_slippage_fraction)))
            maker_cap = max(0.0, float(cfg.alo_maker_max_slippage_bps))
            l2_slip_bps = round(min(raw_l2_slip_bps * maker_frac, maker_cap), 4)
        else:
            l2_slip_bps = 0.0
        if cfg.enable_realistic_alo_slippage:
            base_eff = (
                max(leg_min_alo, float(q.maker_fee_bps))
                if q.used_fallback
                else max(leg_min_alo, float(q.effective_cost_bps))
            )
            eff_bps = base_eff + l2_slip_bps
        else:
            eff_bps = float(q.maker_fee_bps) if q.used_fallback else max(leg_min_alo, float(q.effective_cost_bps))
        if out_slippage_bps is not None:
            out_slippage_bps.append(l2_slip_bps)
        quotes_out.append(q)
        eff_bps_out.append(eff_bps)
    return quotes_out[0], quotes_out[1], eff_bps_out[0], eff_bps_out[1]
