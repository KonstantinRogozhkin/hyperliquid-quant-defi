"""Accounting identities independent of prices, market adapters and storage."""

import pytest

from hl_quant.portfolio.accounting import FillCosts, PositionClose, TickPnl, cost_from_bps


def test_nav_guard_precedes_trading_costs_and_counts_financing_once() -> None:
    pnl = TickPnl(funding=-2, mark=11, vault_yield=1, collateral_yield=3, reserve_yield=2, borrow_cost=4)
    assert pnl.gross == 11
    assert pnl.net(trading_costs=1.25) == 9.75


@pytest.mark.parametrize("fraction", [0.0, 0.25, 1 / 3, 0.99, 1.0])
def test_reversal_allocates_each_cost_once(fraction: float) -> None:
    charges = FillCosts(fee=cost_from_bps(2000, 1.5), slippage=cost_from_bps(2000, 0.2))
    close, opening = charges.split(fraction)
    assert close.fee == pytest.approx(0.3 * fraction)
    assert close.slippage == pytest.approx(0.04 * fraction)
    assert close.total + opening.total == pytest.approx(0.34)


def test_partial_close_prorates_accruals_but_keeps_actual_exit_cost() -> None:
    amounts = dict(funding=30.0, mark=-20.0, collateral_yield=5.0, accrued_cost=3.0)
    first = PositionClose.settle(**amounts, fraction=0.25, exit_cost=3.0)
    last = PositionClose.settle(**amounts, fraction=0.75, exit_cost=4.0)
    assert first.paid_back and first.net == 0.0
    assert first.round_trip_cost == 3.75
    assert first.net + last.net == PositionClose.settle(**amounts, exit_cost=7.0).net == 5.0


@pytest.mark.parametrize("fraction", [1.1, -0.1, float("nan")])
def test_partial_close_rejects_invalid_fractions(fraction: float) -> None:
    with pytest.raises(ValueError):
        PositionClose.settle(funding=0, mark=0, accrued_cost=0, exit_cost=0, fraction=fraction)
