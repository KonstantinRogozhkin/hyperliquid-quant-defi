"""Pure USD accounting shared by the carry and directional paper portfolios.

Keep full precision until a value is posted to a ledger. Venue-specific margin,
interest and fill assumptions belong to the strategy, never to the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


def cost_from_bps(notional_usd: float, rate_bps: float) -> float:
    """Apply an all-in rate to one leg's unsigned notional (rebates can be negative)."""
    return notional_usd * rate_bps / 10_000.0


@dataclass(frozen=True, slots=True)
class TickPnl:
    funding: float
    mark: float
    vault_yield: float = 0.0
    collateral_yield: float = 0.0
    reserve_yield: float = 0.0
    borrow_cost: float = 0.0

    @property
    def gross(self) -> float:
        """NAV change before this tick's fills, including idle cash and financing."""
        return self.funding + self.mark + self.vault_yield + self.collateral_yield + self.reserve_yield - self.borrow_cost

    def net(self, trading_costs: float) -> float:
        return self.gross - trading_costs


@dataclass(frozen=True, slots=True)
class PositionClose:
    """Realized part of a position. Idle cash yield stays at portfolio level."""

    gross: float
    round_trip_cost: float

    @classmethod
    def settle(
        cls,
        *,
        funding: float,
        mark: float,
        accrued_cost: float,
        exit_cost: float,
        collateral_yield: float = 0.0,
        fraction: float = 1.0,
    ) -> PositionClose:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("Position close fraction must be between zero and one")
        # Historical P&L is prorated. The exit cost already refers to the filled amount.
        return cls(
            funding * fraction + mark * fraction + collateral_yield * fraction,
            accrued_cost * fraction + exit_cost,
        )

    @property
    def paid_back(self) -> bool:
        return self.gross >= self.round_trip_cost

    @property
    def net(self) -> float:
        return self.gross - self.round_trip_cost


@dataclass(frozen=True, slots=True)
class FillCosts:
    fee: float
    slippage: float

    @property
    def total(self) -> float:
        return self.fee + self.slippage

    def split(self, close_fraction: float) -> tuple[FillCosts, FillCosts]:
        """Allocate each component once across the two sides of a direction change."""
        fraction = min(1.0, max(0.0, close_fraction))
        closed = FillCosts(self.fee * fraction, self.slippage * fraction)
        return closed, FillCosts(self.fee - closed.fee, self.slippage - closed.slippage)


def max_drawdown_pct(series: list[float]) -> float:
    peak, worst = -math.inf, 0.0
    for v in series:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak * 100.0)
    return worst
