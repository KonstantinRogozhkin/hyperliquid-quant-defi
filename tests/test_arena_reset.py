"""The AI Arena starts a new comparison period at a planned time, and not before it."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, AI_ARENA_COHORT_RESETS_MS, write_ai_arena_summary
from hl_quant.autopilot.portfolios.excess import COST_COLUMNS
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.common.io import write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store

CONFIG = Path(__file__).resolve().parents[1] / "config"
HOUR = 3_600_000
FIRST, SECOND = AI_ARENA_COHORT_RESETS_MS
ARMS = [s for s in load_portfolio_specs(CONFIG) if s.cohort == AI_ARENA_COHORT and s.arm in {"A", "E"}]


def _tick_until(root: Path, last_ms: int, *, fee: float) -> None:
    """Both arms lose $100 an hour before the second reset and earn $10 an hour after it."""
    ts = list(range(FIRST - 24 * HOUR, last_ms + 1, HOUR))
    equity = [250_000.0 - 100.0 * (min(t, SECOND) - ts[0]) / HOUR + 10.0 * max(0, t - SECOND) / HOUR for t in ts]
    frame = pd.DataFrame({"tick_ms": ts, "net_equity_usd": equity, "tier0_lending_apr_pct": 0.0, "config_hash": "v",
                          **dict.fromkeys(COST_COLUMNS, 0.0), "overlay_rebal_cost_usd": 0.0})
    for spec in ARMS:
        store = portfolio_store(root, spec.id)
        write_json_atomic(store.state, {"last_tick_ms": ts[-1], "starting_capital_usd": 250_000.0,
                                        "net_equity_usd": equity[-1], "accrued_perf_fee_usd": fee})
        write_json_atomic(store.cost_stress, {"rotation_usd": 40.0 if ts[-1] < SECOND + 2 * HOUR else 43.0})
        frame.to_parquet(store.ticks, index=False)


def test_reset_times_are_the_documented_ones() -> None:
    assert [datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat() for ms in AI_ARENA_COHORT_RESETS_MS] == [
        "2026-12-22T18:00:00+00:00", "2026-12-25T06:00:00+00:00",
    ]


def test_new_period_starts_with_the_first_tick_after_the_reset(tmp_path: Path) -> None:
    _tick_until(tmp_path, SECOND - HOUR, fee=12.0)
    before = write_ai_arena_summary(tmp_path, ARMS)
    assert before and before["cohort_reset_ms"] == FIRST  # merged early: the current table does not change
    assert before["profiles"]["E"]["net_pnl_usd"] == pytest.approx(-100.0 * ((SECOND - HOUR - FIRST) / HOUR))

    _tick_until(tmp_path, SECOND + HOUR, fee=12.0)
    started = write_ai_arena_summary(tmp_path, ARMS)
    assert started and started["cohort_reset_ms"] == SECOND

    _tick_until(tmp_path, SECOND + 5 * HOUR, fee=15.0)
    after = write_ai_arena_summary(tmp_path, ARMS)
    assert after
    arm = after["profiles"]["E"]
    assert arm["first_ms"] == SECOND and arm["net_pnl_usd"] == pytest.approx(50.0)
    # Fees and child-book costs from before the reset are not charged to the new period.
    assert arm["fund_costs_usd"] == pytest.approx(3.0)
    assert arm["rotation_usd"] == pytest.approx(3.0)


def test_an_arena_older_than_every_reset_counts_from_its_start(tmp_path: Path) -> None:
    _tick_until(tmp_path, FIRST - HOUR, fee=0.0)
    summary = write_ai_arena_summary(tmp_path, ARMS)
    assert summary and "cohort_reset_ms" not in summary
