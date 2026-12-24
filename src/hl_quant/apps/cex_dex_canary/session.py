"""What would have happened to the planned orders: watch both venues while they rest, then hedge or cancel.

A resting order counts as filled only when the market went strictly through its price (a print beyond the limit, or
the opposite side of the book reaching it). The place in the queue is unknown, so a touch proves nothing and the
measured maker share is a lower bound.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hl_quant.apps.cex_dex_canary.contract import CanaryContract
from hl_quant.apps.cex_dex_canary.market import HYPERLIQUID, MarketDataGap, PublicMarket
from hl_quant.apps.cex_dex_canary.orders import MAKER, TAKER, Leg, PairPlan
from hl_quant.common.degradation import note_degraded

FILLED_OUTCOMES = frozenset({"maker_maker", "maker_taker", "taker_taker"})
# Hyperliquid prints cost ten times the request weight of a book, and the worker shares one IP limit.
_HL_PRINTS_EVERY = 3
_CROSS_ATTEMPTS = 3


@dataclass(frozen=True, slots=True)
class PairResult:
    plan: PairPlan
    outcome: str  # maker_maker | maker_taker | taker_taker | missed | no_data | unhedged
    finished_ms: int
    slip_over_limit: bool

    @property
    def filled(self) -> bool:
        return self.outcome in FILLED_OUTCOMES

    def cost_bps(self) -> float:
        return sum(leg.cost_bps() for leg in self.plan.legs)


def _traded_through(leg: Leg, market: PublicMarket, since_ms: int, *, prints: bool) -> bool:
    if prints and any((t.price - leg.limit_px) * leg.side < 0.0 for t in market.trades(leg.venue, leg.symbol, since_ms=since_ms)):
        return True
    if leg.venue != HYPERLIQUID:
        return False
    book = market.book(leg.venue, leg.symbol)
    return book.ask <= leg.limit_px if leg.side > 0 else book.bid >= leg.limit_px


def _look(leg: Leg, market: PublicMarket, since_ms: int, *, prints: bool) -> None:
    try:
        hit = _traded_through(leg, market, since_ms, prints=prints)
    except MarketDataGap:
        return
    leg.looks += 1
    if hit:
        leg.how, leg.fill_px, leg.filled_ms = MAKER, leg.limit_px, market.now_ms()


def _cross(leg: Leg, market: PublicMarket, sleep: Callable[[float], None], poll_s: float) -> bool:
    """Take the other side of the book; ``False`` when there was no book or it was too thin for the quantity."""
    for attempt in range(_CROSS_ATTEMPTS):
        if attempt:
            sleep(poll_s)
        try:
            book = market.book(leg.venue, leg.symbol)
        except MarketDataGap as exc:
            note_degraded(__name__, f"cross.{leg.venue}", exc)
            continue
        price, enough = book.cross(leg.side, leg.qty)
        leg.how, leg.fill_px, leg.filled_ms = TAKER, price, market.now_ms()
        leg.cross_slip_bps = leg.side * (price / book.mid - 1.0) * 1e4
        return enough
    return False


def _settle(plan: PairPlan, market: PublicMarket, contract: CanaryContract, sleep: Callable[[float], None], *, expired: bool) -> PairResult | None:
    """Decide the pair now, or return ``None`` while its orders should keep resting."""
    filled = [leg for leg in plan.legs if leg.filled]
    if len(filled) == 1:
        waited_ms = market.now_ms() - (filled[0].filled_ms or 0)
        if not expired and waited_ms < contract.hedge_after_s * 1000:
            return None
    elif not filled and plan.urgency != "now":
        if not expired:
            return None
        if plan.urgency == "patient":
            blind = any(leg.looks == 0 for leg in plan.legs)
            return PairResult(plan, "no_data" if blind else "missed", market.now_ms(), False)
    thin = False
    for leg in plan.legs:
        if not leg.filled:
            thin |= not _cross(leg, market, sleep, contract.poll_s)
    if not any(leg.filled for leg in plan.legs):
        return PairResult(plan, "no_data", market.now_ms(), False)
    if not all(leg.filled for leg in plan.legs):
        return PairResult(plan, "unhedged", market.now_ms(), False)
    makers = sum(leg.how == MAKER for leg in plan.legs)
    slipped = thin or any((leg.cross_slip_bps or 0.0) > contract.max_cross_slip_bps for leg in plan.legs)
    return PairResult(plan, ("taker_taker", "maker_taker", "maker_maker")[makers], market.now_ms(), slipped)


def run_sessions(
    plans: Sequence[PairPlan], market: PublicMarket, contract: CanaryContract, *, sleep: Callable[[float], None]
) -> list[PairResult]:
    """Watch all plans in one loop, so several pairs still finish within one ``maker_ttl_s``."""
    waiting = list(plans)
    results: list[PairResult] = []
    look = 0
    while waiting:
        if any(plan.urgency != "now" for plan in waiting):
            sleep(contract.poll_s)
        look += 1
        still: list[PairPlan] = []
        for plan in waiting:
            expired = market.now_ms() - plan.placed_ms >= contract.maker_ttl_s * 1000
            if plan.urgency != "now":
                for leg in plan.legs:
                    if not leg.filled:
                        prints = leg.venue != HYPERLIQUID or expired or look % _HL_PRINTS_EVERY == 0
                        _look(leg, market, plan.placed_ms, prints=prints)
            result = _settle(plan, market, contract, sleep, expired=expired)
            if result is None:
                still.append(plan)
            else:
                results.append(result)
        waiting = still
    return results
