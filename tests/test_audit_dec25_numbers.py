"""Regression tests for the 25 Dec audit: the P&L, payback and risk numbers the owner reads."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.hl_payback import build_payback_payload
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from hl_quant.portfolio.open_leg_pnl import IDLE_LEG, LEDGER_KEY, accrue_open_leg_pnl

H = 3_600_000
DAY = 24 * H
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)
CLV = "xs_clv_pressure_paper"


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


# --- the fund's own P&L on open positions (booking-1, prod-nav-1) -----------------------------------------------


def _leg(pnl: float, *, opened_ms: int, funding: float = 0.0, partial: float = 0.0, snapshots: Any = ()) -> dict[str, Any]:
    return {
        "coin": "NEAR", "side": "short", "qty": -100.0, "last_mark_px": 2.0, "notional_usd": 5_000.0,
        "signed_notional_usd": -5_000.0, "opened_ms": opened_ms, "net_pnl_usd": pnl, "cum_funding_usd": funding,
        "cum_cost_usd": 4.0, "partial_realized_pnl_usd": partial, "timeline_snapshots": list(snapshots),
    }  # fmt: skip


def _book(root: Path, leg: dict[str, Any], *, now_ms: int, equity: float = 50_000.0, idle: float = 0.0) -> None:
    _write(
        root / f"hl_{CLV}" / "state.json",
        {"equity_usd": equity, "starting_capital_usd": 50_000.0, "last_tick_ms": now_ms, "cum_idle_yield_usd": idle,
         "swept_treasury_usd": 30_000.0, "reserve_apr_pct": 6.0, "positions": {"NEAR": leg}},
    )  # fmt: skip


def _fund(alloc: float, *, ms: int, ledger: dict[str, Any] | None = None, idle: float = 0.0) -> dict[str, Any]:
    rest = 250_000.0 - alloc
    return {
        "starting_capital_usd": 250_000.0, "equity_usd": 250_000.0, "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0, "last_tick_ms": ms,
        "sleeves": [
            {"name": CLV, "allocation_usd": alloc, "actual_weight_pct": alloc / 2_500.0},
            {"name": "tier0_lending_reserve", "allocation_usd": rest, "actual_weight_pct": rest / 2_500.0},
        ],
        "sleeve_allocations_usd": {CLV: alloc, "tier0_lending_reserve": rest},
        "last_sleeve_equities": {CLV: 50_000.0}, "last_sleeve_idle_yield_usd": {CLV: idle},
        "risk_telemetry": {"tier0_lending_apr_pct": 6.0},
        **({LEDGER_KEY: ledger} if ledger else {}),
    }  # fmt: skip


def _accrue(root: Path, fund: dict[str, Any], *, prev_ms: int, now_ms: int, **kw: Any) -> dict[str, Any]:
    return accrue_open_leg_pnl(fund, data_root=root, fund_dir=root / "hl_autopilot", prev_ms=prev_ms, now_ms=now_ms, **kw)


def _shown(root: Path, fund: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The NEAR row of the fund page and the fund's row of the portfolio list."""
    _write(root / "hl_autopilot" / "state.json", fund)
    payback = build_payback_payload(root, overview={"autopilot": fund}, now_utc=NOW)
    row = next(r for r in payback["fund_positions"] if r["symbol"] == "NEAR")
    analytics = {"leaderboard": [{"id": "autopilot", "name": "Fund", "equity_usd": 250_000.0}]}
    compare = build_portfolio_compare_payload(root, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
    return row, compare["portfolios"][0]


def test_fund_open_pnl_counts_only_what_the_fund_earned_while_it_held_the_leg(tmp_path: Path) -> None:
    opened = NOW_MS - 20 * DAY
    # The book is up $900 on the leg when the fund buys a tenth of the book.
    _book(tmp_path, _leg(900.0, opened_ms=opened, funding=20.0), now_ms=NOW_MS - 3 * H, idle=100.0)
    ledger = _accrue(tmp_path, _fund(5_000.0, ms=0, idle=100.0), prev_ms=0, now_ms=NOW_MS - 3 * H)
    row, fund = _shown(tmp_path, _fund(5_000.0, ms=NOW_MS - 3 * H, ledger=ledger, idle=100.0))
    assert row["net_pnl_usd"] == 0.0 and fund["open_pnl_usd"] == 0.0

    # The leg loses $100 at a 10% share. The fund then doubles its share, and the leg loses another $50: $40 of the
    # remaining size and $10 booked by a partial close.
    _book(tmp_path, _leg(800.0, opened_ms=opened, funding=25.0), now_ms=NOW_MS - 2 * H, idle=102.0)
    ledger = _accrue(tmp_path, _fund(10_000.0, ms=0, ledger=ledger, idle=102.0), prev_ms=NOW_MS - 3 * H, now_ms=NOW_MS - 2 * H)
    _book(tmp_path, _leg(700.0, opened_ms=opened, funding=25.0, partial=50.0), now_ms=NOW_MS - H, idle=103.0)
    ledger = _accrue(tmp_path, _fund(10_000.0, ms=0, ledger=ledger, idle=103.0), prev_ms=NOW_MS - 2 * H, now_ms=NOW_MS - H)
    row, fund = _shown(tmp_path, _fund(10_000.0, ms=NOW_MS - H, ledger=ledger, idle=103.0))
    assert row["net_pnl_usd"] == pytest.approx(-100 * 0.1 - 50 * 0.2)
    assert row["earned_carry_usd"] == pytest.approx(5 * 0.1)
    assert row["basis_mtm_usd"] == pytest.approx(-20.5)
    assert fund["open_pnl_usd"] == pytest.approx(-20.0)
    # The size is still the fund's share of the book, and the sweep earned the fund its own part of the interest.
    assert row["notional_usd"] == 1_000.0
    assert ledger["sleeves"][CLV]["legs"][IDLE_LEG][2][0] == pytest.approx(2 * 0.1 + 1 * 0.2)


def test_fund_open_pnl_starts_again_after_the_fund_left_the_sleeve(tmp_path: Path) -> None:
    opened = NOW_MS - 20 * DAY
    _book(tmp_path, _leg(900.0, opened_ms=opened), now_ms=NOW_MS - 4 * H)
    ledger = _accrue(tmp_path, _fund(5_000.0, ms=0), prev_ms=0, now_ms=NOW_MS - 4 * H)
    _book(tmp_path, _leg(500.0, opened_ms=opened), now_ms=NOW_MS - 3 * H)
    ledger = _accrue(tmp_path, _fund(0.0, ms=0, ledger=ledger), prev_ms=NOW_MS - 4 * H, now_ms=NOW_MS - 3 * H)
    assert ledger["sleeves"] == {}
    ledger = _accrue(tmp_path, _fund(5_000.0, ms=0, ledger=ledger), prev_ms=NOW_MS - 3 * H, now_ms=NOW_MS - 2 * H)
    # A leg the book opens later belongs to the fund from its first dollar; a clamped tick is booked by the next one.
    _book(tmp_path, _leg(-30.0, opened_ms=NOW_MS - H - 60_000), now_ms=NOW_MS - H)
    fund = _fund(5_000.0, ms=0, ledger=ledger)
    clamped = _accrue(tmp_path, fund, prev_ms=NOW_MS - 2 * H, now_ms=NOW_MS - H, clamped=True)
    assert clamped == {**ledger, "as_of_ms": NOW_MS - H}
    ledger = _accrue(tmp_path, _fund(5_000.0, ms=0, ledger=clamped), prev_ms=NOW_MS - H, now_ms=NOW_MS)
    assert _shown(tmp_path, _fund(5_000.0, ms=NOW_MS, ledger=ledger))[0]["net_pnl_usd"] == pytest.approx(-3.0)


def _journals(root: Path, *, entered_ms: int) -> None:
    """The fund left the sleeve and bought 10% of it again at ``entered_ms``; the book ticked hourly."""
    weights = lambda w: json.dumps({CLV: w, "tier0_lending_reserve": 1.0 - w})  # noqa: E731
    base = root / "hl_autopilot"
    base.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tick_ms": [NOW_MS - 25 * DAY, NOW_MS], "equity_usd": [250_000.0] * 2}).to_parquet(base / "ticks.parquet")
    pd.DataFrame(
        {
            "tick_ms": [NOW_MS - 22 * DAY, entered_ms - 5 * DAY, entered_ms],
            "gross_equity_usd": [250_000.0] * 3,
            "before_weights_json": [weights(0.0), weights(0.08), weights(0.0)],
            "after_weights_json": [weights(0.08), weights(0.0), weights(0.02)],
        }
    ).to_parquet(base / "rebalances.parquet")
    hours = [NOW_MS - i * H for i in range(200, -1, -1)]
    pd.DataFrame({"ts_ms": hours, "equity_usd": 50_000.0, "tick_reserve_yield_usd": 0.5}).to_parquet(
        root / f"hl_{CLV}" / "ticks.parquet"
    )


@pytest.mark.parametrize(("entered_days_ago", "expected"), [(3, pytest.approx(-0.1 * 72.0, abs=0.2)), (9, None)])
def test_first_tick_rebuilds_the_ledger_or_leaves_old_legs_unknown(tmp_path: Path, entered_days_ago: int, expected: Any) -> None:
    # The book keeps 168 hourly snapshots of a leg: enough for an entry three days ago, not for one nine days ago.
    snaps = [{"ts_ms": NOW_MS - i * H, "net_pnl_usd": 900.0 - (168 - i), "cum_funding_usd": 0.0, "cum_fees_usd": -4.0} for i in range(168, -1, -1)]
    _book(tmp_path, _leg(732.0, opened_ms=NOW_MS - 20 * DAY, snapshots=snaps), now_ms=NOW_MS, idle=100.5)
    _journals(tmp_path, entered_ms=NOW_MS - entered_days_ago * DAY)
    fund = _fund(5_000.0, ms=NOW_MS, idle=100.5)
    ledger = _accrue(tmp_path, fund, prev_ms=NOW_MS - H, now_ms=NOW_MS)
    row, compare = _shown(tmp_path, {**fund, LEDGER_KEY: ledger})
    assert row["net_pnl_usd"] == expected and compare["open_pnl_usd"] == expected
    # Before that first tick nothing is known, and the lifetime P&L of the leg is not shown as the fund's.
    row, compare = _shown(tmp_path, fund)
    assert row["net_pnl_usd"] is None and row["earned_carry_usd"] is None and compare["open_pnl_usd"] is None
