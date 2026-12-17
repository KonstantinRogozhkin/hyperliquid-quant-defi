"""Promotion Gate of virtual portfolios against the live fund (``autopilot/portfolios/promotion.py``)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.portfolios.promotion import MIN_DAYS, daily_excess, promotion_gate
from hl_quant.autopilot.risk_budget import DAY_MS

HOUR = 3_600_000
D0 = 20_400  # first UTC day of the synthetic ledgers
APR = 5.0
TICKS_PER_DAY = 6  # one tick every 4 hours


def ledger(
    days: int,
    daily_excess_bps: Callable[[int], float] = lambda _d: 0.0,
    *,
    cost_bps: float = 0.0,
    capital: float = 250_000.0,
    skip: Callable[[int, int], bool] = lambda _d, _t: False,
) -> pd.DataFrame:
    """Ticks every 4 hours that earn Tier-0 plus ``daily_excess_bps(day)`` spread evenly over the day."""
    rows = []
    equity = capital
    prev_ms = None
    for d in range(days):
        for t in range(TICKS_PER_DAY):
            ms = (D0 + d) * DAY_MS + t * 4 * HOUR + 30 * 60_000
            if skip(d, t):
                continue
            if prev_ms is not None:
                dt = (ms - prev_ms) / (365 * DAY_MS)
                equity *= 1.0 + APR / 100.0 * dt + daily_excess_bps(d) / 1e4 * (ms - prev_ms) / DAY_MS
            rows.append(
                {
                    "tick_ms": ms,
                    "net_equity_usd": equity,
                    "tier0_lending_apr_pct": APR,
                    "rebalance_cost_usd": cost_bps / 1e4 * equity / TICKS_PER_DAY,
                    "fund_mgmt_fee_usd": 0.0,
                }
            )
            prev_ms = ms
    return pd.DataFrame(rows)


def noisy(mean_bps: float, sd_bps: float, seed: int = 7) -> Callable[[int], float]:
    draws = np.random.default_rng(seed).normal(mean_bps, sd_bps, 400)
    return lambda d: float(draws[d])


def test_a_track_at_tier0_has_no_excess_and_the_open_day_is_left_out() -> None:
    days = daily_excess(ledger(5))
    # Day 0 has no opening mark, day 4 holds the latest tick and is still open.
    assert sorted(days) == [D0 + 1, D0 + 2, D0 + 3]
    for row in days.values():
        assert row["covered"]
        assert abs(row["excess"]) < 1e-9
        assert row["open_ms"] // DAY_MS + 1 == row["close_ms"] // DAY_MS


def test_a_tick_gap_over_six_hours_uncovers_the_day() -> None:
    days = daily_excess(ledger(6, skip=lambda d, t: d == 2 and t in (2, 3)))
    assert not days[D0 + 2]["covered"]
    assert days[D0 + 1]["covered"] and days[D0 + 3]["covered"]


def test_a_better_portfolio_with_enough_days_is_ready() -> None:
    primary = ledger(42)
    candidate = ledger(42, noisy(2.0, 1.0))
    gate = promotion_gate(candidate, primary)
    assert gate["days"] == 40 and gate["days"] >= MIN_DAYS
    assert gate["ready"] is True and gate["blockers"] == []
    assert gate["ci95_usd"][0] > 0
    # About 2 bps a day on a $250k fund.
    assert gate["mean_daily_delta_usd"] == pytest.approx(50.0, rel=0.25)
    assert gate["delta_without_best_day_usd"] > 0 and gate["stressed_delta_usd"] > 0
    assert gate["first_day"] < gate["last_day"]
    assert gate["baseline"] == "autopilot"


def test_too_few_days_keep_the_gate_collecting() -> None:
    gate = promotion_gate(ledger(20, noisy(2.0, 1.0)), ledger(20))
    assert gate["days"] == 18
    assert gate["ready"] is False and gate["blockers"] == ["collecting"]
    assert gate["ci95_usd"] is None


def test_a_worse_portfolio_is_not_ready() -> None:
    gate = promotion_gate(ledger(42, noisy(-2.0, 1.0)), ledger(42))
    assert gate["ready"] is False
    assert "ci_not_above_zero" in gate["blockers"]
    assert gate["delta_excess_usd"] < 0


def test_a_lead_from_one_lucky_day_is_not_ready() -> None:
    gate = promotion_gate(ledger(42, lambda d: 30.0 if d == 10 else -0.2), ledger(42))
    assert gate["delta_excess_usd"] > 0
    assert gate["ready"] is False and "depends_on_best_day" in gate["blockers"]


def test_a_lead_smaller_than_its_costs_fails_the_double_cost_stress() -> None:
    # +2 bps a day after costs, but 3 bps a day of rebalance costs: charged once more, the lead is gone.
    gate = promotion_gate(ledger(42, noisy(2.0, 0.5), cost_bps=3.0), ledger(42))
    assert gate["ci95_usd"][0] > 0
    assert gate["stressed_delta_usd"] < 0
    assert gate["ready"] is False and gate["blockers"] == ["fails_double_costs"]


def test_a_deep_drawdown_is_not_ready() -> None:
    gate = promotion_gate(ledger(42, lambda d: -80.0 if d == 5 else 6.0), ledger(42))
    assert gate["max_drawdown_pct"] > 0.5
    assert gate["ready"] is False and "drawdown" in gate["blockers"]


def test_only_days_both_portfolios_cover_are_compared() -> None:
    primary = ledger(42, skip=lambda d, t: d == 20 and t in (1, 2, 3))
    gate = promotion_gate(ledger(42, noisy(2.0, 1.0)), primary)
    assert gate["days"] == 39


def test_missing_ledgers_leave_the_gate_collecting() -> None:
    for candidate, primary in ((None, ledger(42)), (ledger(42), None), (pd.DataFrame(), pd.DataFrame())):
        gate = promotion_gate(candidate, primary)
        assert gate["days"] == 0 and gate["ready"] is False and gate["blockers"] == ["collecting"]
        assert gate["first_day"] is None and gate["mean_daily_delta_usd"] is None


@pytest.mark.parametrize("seed", range(6))
def test_ready_means_no_blockers(seed: int) -> None:
    gate = promotion_gate(ledger(42, noisy(0.5, 2.0, seed)), ledger(42))
    assert gate["ready"] == (gate["blockers"] == [])


def test_the_gate_is_pure_and_reads_no_files() -> None:
    """The worker snapshot and the API both call it on ledgers they already hold; paths stay with the caller."""
    import ast
    import inspect

    from hl_quant.autopilot.portfolios import promotion

    tree = ast.parse(inspect.getsource(promotion))
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert not calls & {"read_parquet", "read_json_safe", "open", "read_text", "read_bytes", "glob", "state_dir"}
