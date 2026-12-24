from __future__ import annotations

from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import size_from_books
from hl_quant.apps.cex_dex.eligibility import screen_spread
from hl_quant.apps.cex_dex.fills import open_pair
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.pricing import quote_entry
from hl_quant.apps.cex_dex.rotation import check_payback_and_rotate
from hl_quant.apps.cex_dex.state import _resolve_canonical_blacklist
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.common.num import as_float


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
