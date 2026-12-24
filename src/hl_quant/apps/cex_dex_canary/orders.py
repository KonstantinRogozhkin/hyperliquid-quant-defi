"""Pair orders of the canary: common lot size, post-only prices, execution cost against the arrival price."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
from typing import Any

from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig
from hl_quant.apps.cex_dex_canary.market import BYBIT, HYPERLIQUID, Book, LotRules

MAKER = "maker"
TAKER = "taker"
# How far the rounded quantity may leave the target notional.
_MAX_LOT_ERROR = 0.15
_TARIFFS = CexDexPaperConfig()


def fee_bps(venue: str, how: str) -> float:
    """Base-tier fee, from the same table the paper sleeve uses."""
    if venue == HYPERLIQUID:
        return _TARIFFS.hl_maker_fee_bps if how == MAKER else _TARIFFS.hl_taker_fee_bps
    return _TARIFFS.cex_maker_fee_bps_for(venue) if how == MAKER else _TARIFFS.cex_taker_fee_bps_for(venue)


def common_qty(notional_usd: float, price: float, rules: Mapping[str, LotRules]) -> Decimal | None:
    """Largest quantity both venues accept for ``notional_usd``; ``None`` when no lot comes close enough."""
    steps = [Fraction(r.step) for r in rules.values()]
    den = math.lcm(*(s.denominator for s in steps))
    step = Decimal(math.lcm(*(int(s * den) for s in steps))) / Decimal(den)
    qty = (Decimal(str(notional_usd / price)) / step).quantize(Decimal(1)) * step
    got = float(qty) * price
    if qty <= 0 or got < max(r.min_notional_usd for r in rules.values()):
        return None
    return qty if abs(got / notional_usd - 1.0) <= _MAX_LOT_ERROR else None


@dataclass(slots=True)
class Leg:
    venue: str
    symbol: str
    side: int  # +1 buys, -1 sells
    qty: float
    limit_px: float
    arrival_mid: float
    how: str | None = None
    fill_px: float | None = None
    filled_ms: int | None = None
    cross_slip_bps: float | None = None
    looks: int = 0  # successful market checks while the order rested

    @property
    def filled(self) -> bool:
        return self.fill_px is not None

    def cost_bps(self) -> float:
        """Fee plus the distance of the fill from the mid at the moment of the decision."""
        if self.fill_px is None or self.how is None:
            return 0.0
        return fee_bps(self.venue, self.how) + self.side * (self.fill_px / self.arrival_mid - 1.0) * 1e4

    def fee_usd(self) -> float:
        if self.fill_px is None or self.how is None:
            return 0.0
        return self.qty * self.fill_px * fee_bps(self.venue, self.how) / 1e4


@dataclass(slots=True)
class PairPlan:
    """Two orders that only make sense together. ``urgency``: ``patient`` may miss, ``must_fill`` crosses at the
    deadline, ``now`` crosses at once."""

    pair_id: str
    coin: str
    action: str  # open | close
    urgency: str
    reason: str
    short_hl: bool
    legs: tuple[Leg, Leg]
    placed_ms: int
    paper_cost_bps: float | None = None

    def order_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "order_id": f"{self.pair_id}:{self.action}:{leg.venue}:{self.placed_ms}",
                "venue": leg.venue,
                "symbol": leg.symbol,
                "side": "buy" if leg.side > 0 else "sell",
                "qty": leg.qty,
                "limit_px": leg.limit_px,
                "notional_usd": round(leg.qty * leg.limit_px, 4),
                "tif": "post_only" if self.urgency != "now" else "ioc",
                "reduce_only": self.action == "close",
            }
            for leg in self.legs
        ]


def plan_pair(
    *,
    pair_id: str,
    coin: str,
    bybit_symbol: str,
    action: str,
    urgency: str,
    reason: str,
    short_hl: bool,
    qty: Decimal | float,
    books: Mapping[str, Book],
    placed_ms: int,
    paper_cost_bps: float | None,
) -> PairPlan:
    """Join the best price on the passive side of each book."""
    hl_side = (-1 if short_hl else 1) * (1 if action == "open" else -1)

    def _leg(venue: str, symbol: str, side: int) -> Leg:
        book = books[venue]
        return Leg(venue, symbol, side, float(qty), book.bid if side > 0 else book.ask, book.mid)

    legs = (_leg(HYPERLIQUID, coin, hl_side), _leg(BYBIT, bybit_symbol, -hl_side))
    return PairPlan(pair_id, coin, action, urgency, reason, short_hl, legs, placed_ms, paper_cost_bps)
