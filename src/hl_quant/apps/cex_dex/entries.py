from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import size_from_books
from hl_quant.apps.cex_dex.eligibility import SpreadSignal, screen_spread
from hl_quant.apps.cex_dex.fills import open_pair
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.pricing import quote_entry
from hl_quant.apps.cex_dex.rotation import check_payback_and_rotate
from hl_quant.apps.cex_dex.state import _resolve_canonical_blacklist
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.common.num import as_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection

# A leg whose maintenance margin takes this share of its initial margin (1 / leverage) is opened next to its
# liquidation. On Hyperliquid that is a leg at the coin's own maximum leverage: 3x at maxLeverage 3.
MAX_MMR_SHARE_OF_INITIAL_MARGIN = 0.5
# 2x fits every maintenance rate below 25% (Hyperliquid's highest is 16.7%). Above that the venue itself allows about
# 2x, and at 1x a pair would lock twice its notional: such a coin is refused.
MIN_REDUCED_LEVERAGE = 2


def pair_leverage(*, r: dict[str, Any], tick: PairTick, market: PairMarket, signal: SpreadSignal) -> float | None:
    """The usual leverage, or the largest whole one below it that keeps both legs away from their liquidation.

    ``None`` (with a recorded rejection) when even ``MIN_REDUCED_LEVERAGE`` does not.
    """
    venue_mmr = market.margin_tiers.rate(
        signal.venue,
        r["cex_raw_symbol"],
        coin=signal.coin,
        mark_px=market.cex_maps[signal.venue][signal.coin].mark_px,
        notional_usd=tick.cfg.slot_notional_usd,
    )
    if venue_mmr is None and market.margin_tiers.should_know(signal.venue):
        detail = f"mmr_unknown:{signal.venue}"  # a failed source must not let a pair in
    else:
        hl_mmr = lc.leg_maintenance_margin_rate(signal.hl_cand_q.max_leverage if signal.hl_cand_q else None)
        mmr, venue = max((hl_mmr, "hyperliquid"), (venue_mmr or lc.FALLBACK_LEG_MMR, signal.venue))
        usual = max(tick.cfg.per_leg_leverage, 1.0)
        for leverage in (usual, *range(math.ceil(usual) - 1, MIN_REDUCED_LEVERAGE - 1, -1)):
            if mmr * leverage < MAX_MMR_SHARE_OF_INITIAL_MARGIN - 1e-9:
                return float(leverage)
        detail = f"mmr:{venue}:{mmr * 100:.1f}%"
    record_gate_rejection(
        tick.state,
        ts_ms=tick.ts_ms,
        symbol=signal.coin,
        venue=signal.venue,
        apr_pct=signal.apr_cand,
        reason="margin_cap",
        detail=detail,
        direction=signal.cand_dir,
        short_hl=signal.cand_short_hl,
    )
    return None


def allocate_pairs(
    *, candidates: list[dict[str, Any]], tick: PairTick, market: PairMarket, book: PairBook, history: SpreadHistory
) -> None:
    if stop_entries(tick.state, tick.state_dir, tick.ts_ms) or book.nav_guard_triggered:
        return
    cur_eq_pre = round(
        book.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in book.positions.values()),
        2,
    )
    min_free_cash = cur_eq_pre * tick.cfg.min_cash_buffer_share
    per_cex_locked: dict[str, float] = {v: 0.0 for v in market.active_cex_venues}
    for p in book.positions.values():
        pv = str(p.get("cex_venue") or "").strip().lower()
        if pv:
            per_cex_locked[pv] = per_cex_locked.get(pv, 0.0) + as_float(p.get("cex_margin_usd"))
    stability_cache: dict[str, tuple[float, float] | None] = {}
    tier0_bench_rot = (
        float(tick.cfg.reserve_benchmark_apr_pct)
        if tick.cfg.reserve_benchmark_apr_pct > 0.0
        else (book.eff_idle_apr_pct if book.eff_idle_apr_pct > 0.0 else 10.42)
    )

    def is_underwater(pos_d: dict[str, Any]) -> bool:
        if bool(pos_d.get("split_margin_leg_liquidated")):
            return False
        if as_float(pos_d.get("hours_held"), 0.0) < max(0.0, float(tick.cfg.underwater_rotate_min_hold_hours)):
            return False
        p_ntl = max(1.0, as_float(pos_d.get("leg_notional_usd"), tick.cfg.slot_notional_usd))
        p_lev = max(as_float(pos_d.get("per_leg_leverage"), tick.cfg.per_leg_leverage), 1.0)
        return lc.slot_underwater_vs_tier0(
            carry_apr_pct=as_float(pos_d.get("live_spread_apr_pct"), 0.0),
            notional_usd=p_ntl,
            locked_capital_usd=max(1.0, as_float(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev)),
            tier0_apr_pct=tier0_bench_rot,
        )

    def has_rotatable_slot() -> bool:
        if book.defer_soft_cex_exit:
            return False
        for p in book.positions.values():
            if p.get("split_margin_leg_liquidated"):
                continue
            if bool(p.get("payback_achieved")):
                return True
            if tick.cfg.enable_underwater_slot_rotation and is_underwater(p):
                return True
        return False

    # Evaluate every candidate inside the loop so 1h/continuous venues (Kraken, Deribit USDC)
    # and post-settlement calendar squeezes are never starved by the 8h CEX settlement clock.
    effective_blacklist = _resolve_canonical_blacklist(tick.cfg, now_ms=tick.ts_ms)
    budget = EntryBudget(
        min_free_cash=min_free_cash,
        per_cex_locked=per_cex_locked,
        stability_cache=stability_cache,
        tier0_bench_rot=tier0_bench_rot,
        is_underwater=is_underwater,
        effective_blacklist=effective_blacklist,
    )
    allow_loop = not tick.exit_only
    for r in candidates if allow_loop else []:
        if len(book.positions) >= tick.cfg.max_slots and not has_rotatable_slot():
            break
        signal = screen_spread(r=r, tick=tick, market=market, book=book, history=history, budget=budget)
        if signal is None:
            continue
        leverage = pair_leverage(r=r, tick=tick, market=market, signal=signal)
        if leverage is None:
            continue
        signal = replace(signal, per_leg_leverage=leverage)
        depth = size_from_books(r=r, tick=tick, market=market, book=book, signal=signal)
        if depth is None:
            continue
        quote = quote_entry(r=r, tick=tick, market=market, book=book, budget=budget, signal=signal, depth=depth)
        if quote is None:
            continue
        economics = check_payback_and_rotate(
            r=r,
            tick=tick,
            market=market,
            book=book,
            history=history,
            budget=budget,
            signal=signal,
            depth=depth,
            quote=quote,
        )
        if economics is None:
            continue
        open_pair(
            r=r,
            tick=tick,
            market=market,
            book=book,
            history=history,
            budget=budget,
            signal=signal,
            depth=depth,
            quote=quote,
            economics=economics,
        )
