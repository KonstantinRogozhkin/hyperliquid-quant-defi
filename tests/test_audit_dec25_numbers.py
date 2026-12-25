"""Regression tests for the 25 Dec audit: the P&L, payback and risk numbers the owner reads."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.analytics.desk_payload import build_desk_analytics_payload
from hl_quant.analytics.exposure import build_consolidated_risk_exposure
from hl_quant.analytics.performance import compute_ols_market_exposure
from hl_quant.analytics.sleeve_rows import _compute_row_neutrality_audit, _compute_row_pnl_bridge
from hl_quant.analytics.sources import _load_testnet_live_series
from hl_quant.diagnostics.telemetry.trades import build_trades_payload
from hl_quant.diagnostics.window_pnl import window_sleeve_pnl
from hl_quant.hl_payback import _build_forecast_fan, build_payback_payload
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from hl_quant.hl_strategy_updates import build_strategy_detail_payload
from hl_quant.hl_tear_sheet import format_tear_sheet_markdown

H = 3_600_000
DAY = 24 * H
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)
CLV = "xs_clv_pressure_paper"
LEDGER_KEY = "open_leg_pnl"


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
    from hl_quant.portfolio.open_leg_pnl import accrue_open_leg_pnl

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
    assert ledger["sleeves"][CLV]["legs"]["idle_cash"][2][0] == pytest.approx(2 * 0.1 + 1 * 0.2)


def test_funding_rate_of_a_leg_comes_from_the_funds_own_market_snapshot(tmp_path: Path) -> None:
    """The carry scans quote only their own coins: a leg on any other one had no rate and counted as zero."""
    _book(tmp_path, _leg(0.0, opened_ms=NOW_MS - DAY), now_ms=NOW_MS)
    fund = _fund(5_000.0, ms=NOW_MS)
    assert _shown(tmp_path, fund)[0]["carry_per_day_usd"] is None
    market = {"closes": {"NEAR": [2.0]}, "funding": {"NEAR": -36.5}}
    _write(tmp_path / "hl_autopilot" / "tick_snapshot.json", {"version": 1, "ts_ms": NOW_MS - H, "market": market, "cfg": {}})
    row = _shown(tmp_path, fund)[0]
    # A short of $500 pays 36.5% a year.
    assert row["live_apr_pct"] == -36.5 and row["carry_per_day_usd"] == pytest.approx(-0.5)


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


def test_a_broken_journal_never_stops_the_fund_tick(tmp_path: Path) -> None:
    from hl_quant.portfolio.open_leg_pnl import book_open_leg_pnl

    _book(tmp_path, _leg(1.0, opened_ms=NOW_MS - DAY), now_ms=NOW_MS)
    _journals(tmp_path, entered_ms=NOW_MS - 3 * DAY)
    pd.DataFrame({"tick_ms": [NOW_MS - H], "after_weights_json": ["{broken"]}).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet")
    state = _fund(5_000.0, ms=NOW_MS, ledger={"as_of_ms": 1, "sleeves": {}})
    book_open_leg_pnl(state, data_root=tmp_path, fund_dir=tmp_path / "hl_autopilot", prev_ms=NOW_MS - H, now_ms=NOW_MS)
    assert LEDGER_KEY not in state


# --- Testnet: records without a capital base (testnet-7, payback-4), P&L with flows (prod-api-1) --------------------


def _testnet(root: Path) -> None:
    """$1000 at the start, +$150 and -$501 later; the first audit records carry no ``capital_base_usd``."""
    t0 = NOW_MS - 5 * DAY
    rows = [
        {"ts_ms": t0, "equity_usd": 988.0},
        {"ts_ms": t0 + 12 * H, "equity_usd": 950.0},
        {"ts_ms": t0 + DAY, "equity_usd": 948.0, "capital_base_usd": 1000.0},
        {"ts_ms": t0 + 3 * DAY, "equity_usd": 1090.0, "capital_base_usd": 1150.0},
        {"ts_ms": t0 + 4 * DAY, "equity_usd": 587.0, "capital_base_usd": 649.0},
    ]
    (root / "hl_testnet_audit.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    flows = {"deposited_capital_usd": 1150.0, "net_external_flow_usd": 649.0, "equity_usd": 587.0}
    _write(root / "hl_testnet_attribution" / "attribution.json", {**flows, "observed_at_ms": NOW_MS})
    _write(root / "hl_testnet_risk" / "latest.json", {"observed_at_ms": NOW_MS, "equity_usd": 587.0, "capital_base_usd": 649.0})


def test_testnet_curves_do_not_invent_a_loss_where_the_capital_base_is_missing(tmp_path: Path) -> None:
    _testnet(tmp_path)
    _dates, daily, _ticks, shares, *_ = _load_testnet_live_series(tmp_path)
    # P&L of -$12, -$50, -$52, -$60, -$62 on $1150 of deposits; not $988 against today's $1150.
    assert shares[:5] == pytest.approx([1 + p / 1150 for p in (-12, -50, -52, -60, -62)], abs=1e-5)
    assert min(daily) > 0.94
    row = next(s for s in build_payback_payload(tmp_path, overview={}, now_utc=NOW)["strategies"] if s["strategy_id"] == "testnet_alo_live")
    assert [p["equity_usd"] for p in row["history"]] == [649.0, 637.0, 597.0, 589.0, 587.0, 587.0]


def test_testnet_pnl_counts_deposits_and_withdrawals(tmp_path: Path) -> None:
    _testnet(tmp_path)
    analytics = {"leaderboard": [{"id": "testnet_alo_live", "name": "Testnet", "equity_usd": 587.0, "net_returns": {"all_time": -5.39}}]}
    payload = build_portfolio_compare_payload(tmp_path, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
    assert payload["portfolios"][0]["pnl_usd"] == -62.0


# --- the fund's pace (payback-1, prod-nav-3, payback-3) ---------------------------------------------------------


def _pace(root: Path, *, rebalance_costs: list[float]) -> dict[str, dict[str, Any]]:
    """A flat CEX×DEX book that earned $30 a day and paid $20 a day, half of it the fund's."""
    days = len(rebalance_costs)
    stamps = [NOW_MS - (days - 1 - i) * DAY for i in range(days)]
    cex = {"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "cum_funding_usd": 25.0 * (days - 1),
           "cum_costs_usd": 20.0 * (days - 1), "positions": {}, "last_tick_ms": NOW_MS}  # fmt: skip
    _write(root / "hl_cex_dex_paper" / "state.json", cex)
    first = [0.0] + [1.0] * (days - 1)
    pd.DataFrame(
        {"tick_ms": stamps, "equity_usd": 100_000.0, "tick_funding_usd": [25.0 * f for f in first],
         "tick_idle_yield_usd": [5.0 * f for f in first], "tick_costs_usd": [20.0 * f for f in first]}
    ).to_parquet(root / "hl_cex_dex_paper" / "ticks.parquet")  # fmt: skip
    (root / "hl_autopilot").mkdir(exist_ok=True)
    pd.DataFrame({"tick_ms": stamps, "net_equity_usd": 99_000.0, "rebalance_cost_usd": rebalance_costs}).to_parquet(
        root / "hl_autopilot" / "ticks.parquet"
    )
    fund = {"starting_capital_usd": 100_000.0, "net_equity_usd": 99_000.0, "risk_telemetry": {"mgmt_fee_base_mult": 0.0},
            "sleeves": [{"name": "cex_dex_paper", "allocation_usd": 50_000.0}]}  # fmt: skip
    payload = build_payback_payload(root, overview={"autopilot": fund, "cex_dex_paper": cex}, now_utc=NOW)
    return {r["strategy_id"]: r for r in payload["strategies"]} | {
        "churn": {c["strategy_id"]: c for c in payload["churn_detectors"]},
        "gate": {c["id"]: c for c in payload["go_live_gate"]["criteria"]},
    }


def test_forecast_takes_cex_dex_income_over_the_days_of_its_costs(tmp_path: Path) -> None:
    rows = _pace(tmp_path, rebalance_costs=[0.0] * 15)
    assert rows["cex_dex_paper"]["net_carry_per_day_usd"] == pytest.approx(10.0)
    assert rows["churn"]["cex_dex_paper"]["verdict"] != "fee_churn_warning"
    # No pair is open this minute; the fund's half of the book still averages +$5 a day.
    assert rows["autopilot"]["net_carry_per_day_usd"] == pytest.approx(5.0)
    assert rows["autopilot"]["spot_net_carry_per_day_usd"] == pytest.approx(-10.0)


def test_forecast_leaves_out_a_finished_burst_of_rebalance_costs(tmp_path: Path) -> None:
    row = _pace(tmp_path, rebalance_costs=[2.0] * 6 + [175.0, 454.0] + [2.0] * 7)["autopilot"]
    assert row["rebalance_one_off_cost_14d_usd"] == 629.0
    assert row["net_carry_per_day_usd"] == pytest.approx(5.0 - 2.0, abs=0.35)
    # Costs that recur every few days are the pace, not an accident.
    row = _pace(tmp_path, rebalance_costs=[0.0, 0.0, 60.0] * 5)["autopilot"]
    assert row["rebalance_one_off_cost_14d_usd"] == 0.0
    assert row["net_carry_per_day_usd"] == pytest.approx(5.0 - 300.0 / 14.0, abs=0.1)
    # So is a lone rebalance when every other day is free: there is nothing to call it a burst against.
    row = _pace(tmp_path, rebalance_costs=[0.0] * 8 + [70.0] + [0.0] * 6)["autopilot"]
    assert row["rebalance_one_off_cost_14d_usd"] == 0.0
    assert row["net_carry_per_day_usd"] == pytest.approx(5.0 - 70.0 / 14.0, abs=0.1)


def test_go_live_criterion_still_counts_every_rebalance_cost(tmp_path: Path) -> None:
    """The one-off days are left out of the forecast only; the gate to real money keeps the rule it had."""
    rows = _pace(tmp_path, rebalance_costs=[0.1] * 6 + [175.0, 454.0] + [0.1] * 7)
    assert rows["autopilot"]["net_carry_per_day_usd"] == pytest.approx(5.0, abs=0.2)
    churn = rows["churn"]["autopilot"]
    assert churn["daily_fee_burn_all_costs_usd"] == pytest.approx(churn["daily_fee_burn_usd"] + 629.0 / 14.0, abs=0.2)
    criterion = rows["gate"]["fee_to_carry"]
    assert criterion["passed"] is False and criterion["progress_pct"] == 0.0
    assert criterion["actual_en"].startswith(f"{churn['daily_fee_burn_all_costs_usd'] / churn['daily_carry_usd']:.2f}x (-$")
    assert criterion["actual_ru"].endswith("с разовыми издержками")


@pytest.mark.parametrize("pace", [-25.0, 1.0, 100.0])
def test_cautious_forecast_never_beats_the_current_pace(pace: float) -> None:
    fan = _build_forecast_fan(
        now_utc=NOW, current_equity_usd=249_000.0, starting_capital_usd=250_000.0, net_carry_per_day_usd=pace,
        target_working_apr_pct=10.0, conservative_apr_pct=5.0, horizon_days=90, step_days=10,
    )  # fmt: skip
    assert all(p["conservative_usd"] <= p["current_pace_usd"] for p in fan)


def test_a_switched_off_metamodel_gets_no_forecast(tmp_path: Path) -> None:
    _write(tmp_path / "hl_metamodel" / "state.json", {"disabled": True, "equity_usd": 99_448.0})
    rows = {r["strategy_id"]: r for r in build_payback_payload(tmp_path, overview={}, now_utc=NOW)["strategies"]}
    assert rows["metamodel_paper"]["forecast_90d"] == [] and rows["autopilot"]["forecast_90d"]


# --- /analytics: one window, one benchmark, honest unknowns -------------------------------------------------------


def _book_ticks(root: Path, folder: str, equity: list[float], *, hours: int = 6, **columns: Any) -> list[int]:
    """Ticks every ``hours``, the last one a minute ago."""
    now = int(datetime.now(tz=timezone.utc).timestamp() * 1000) - 60_000
    stamps = [now - (len(equity) - 1 - i) * hours * H for i in range(len(equity))]
    (root / folder).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tick_ms": stamps, "equity_usd": equity, **columns}).to_parquet(root / folder / "ticks.parquet")
    return stamps


def test_window_curve_starts_where_its_return_starts(tmp_path: Path) -> None:
    equity = [100_000.0 + 100.0 * i for i in range(40)]
    _book_ticks(tmp_path, "hl_cex_dex_paper", equity, hours=3)
    _write(tmp_path / "hl_cex_dex_paper" / "state.json", {"starting_capital_usd": 100_000.0, "equity_usd": equity[-1]})
    payload = build_desk_analytics_payload(tmp_path, window="24h")
    row = next(r for r in payload["leaderboard"] if r["id"] == "cex_dex_paper")
    shares = payload["curves"]["cex_dex_paper"]["gross_shares"]
    # The last tick before the cutoff is eight ticks back: +$800, wherever midnight falls in between.
    assert (shares[0], shares[-1]) == (1.0, pytest.approx(equity[-1] / equity[-9], abs=1e-6))
    net = payload["curves"]["cex_dex_paper"]["net_shares"]
    assert row["window_return_pct"] == pytest.approx((net[-1] / net[0] - 1.0) * 100.0, abs=1e-4) and row["window_return_pct"] > 0.0
    dates = payload["curves"]["cex_dex_paper"]["dates"]
    assert dates == sorted(dates) and len({d[:10] for d in dates}) == len(dates)


@pytest.mark.parametrize("rate_now", [5.0, 9.0])
def test_tier0_benchmark_is_one_number_and_does_not_move_with_todays_rate(tmp_path: Path, rate_now: float) -> None:
    aprs = [None] * 20 + [6.0] * 21
    _book_ticks(tmp_path, "hl_autopilot", [250_000.0] * 41, hours=24, net_equity_usd=250_000.0, tier0_lending_apr_pct=aprs)
    fund = {"starting_capital_usd": 250_000.0, "equity_usd": 250_000.0, "gross_equity_usd": 250_010.0, "net_equity_usd": 250_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": rate_now}}  # fmt: skip
    _write(tmp_path / "hl_autopilot" / "state.json", fund)
    analytics = build_desk_analytics_payload(tmp_path)
    excess = analytics["tier0_benchmark"]["excess_return_vs_tier0_pct"]
    assert excess == pytest.approx(-((1 + 0.06 / 365) ** 40 - 1) * 100.0, abs=1e-3)
    compare = build_portfolio_compare_payload(tmp_path, analytics=analytics, portfolio_specs=[])
    assert next(p for p in compare["portfolios"] if p["id"] == "autopilot")["excess_vs_tier0_pct"] == excess
    # Both NAVs are named, the old field stays gross.
    row = next(r for r in analytics["leaderboard"] if r["id"] == "autopilot")
    assert row["net_equity_usd"] == 250_000.0 and row["gross_equity_usd"] == row["equity_usd"]


def test_alpha_needs_a_month_of_full_days() -> None:
    def alpha(days: int) -> float | None:
        dates = pd.date_range("2026-11-01", periods=days + 1).strftime("%Y-%m-%d")
        market = pd.Series([1.0 + 0.01 * (i % 3) for i in range(days + 1)], index=dates)
        book = pd.Series([1.0 + 0.001 * i for i in range(days + 1)], index=dates)
        return compute_ols_market_exposure({"x": ("X", book)}, market, factor_name="BTC")["rows"][0]["alpha_ann_pct"]

    assert alpha(28) is None and alpha(30) is not None


def test_fund_capacity_adds_up_the_books_the_fund_holds(tmp_path: Path) -> None:
    for folder in ("hl_autopilot", "hl_hip3_paper", "hl_stat_arb_paper"):
        _book_ticks(tmp_path, folder, [50_000.0] * 5)
        _write(tmp_path / folder / "state.json", {"starting_capital_usd": 50_000.0, "equity_usd": 50_000.0,
                                                  "sleeve_allocations_usd": {"stat_arb_paper": 10_000.0, "hip3_paper": 0.0}})  # fmt: skip
    rows = {r["id"]: r for r in build_desk_analytics_payload(tmp_path)["leaderboard"]}
    assert rows["autopilot"]["capacity"]["capacity_cap_usd"] == 2_000_000.0 + rows["stat_arb_paper"]["capacity"]["capacity_cap_usd"]


@pytest.mark.parametrize("trades", [0, 3])
def test_a_listing_book_that_never_traded_gets_no_strategy_score(tmp_path: Path, trades: int) -> None:
    _book_ticks(tmp_path, "hl_listing_short_paper", [50_000.0 + i for i in range(120)])
    _write(
        tmp_path / "hl_listing_short_paper" / "state.json",
        {"starting_capital_usd": 50_000.0, "equity_usd": 50_119.0, "closed_trades_count": trades, "positions": {}, "gross_notional_usd": 0},
    )
    row = next(r for r in build_desk_analytics_payload(tmp_path)["leaderboard"] if r["id"] == "listing_short_paper")
    rd = row["readiness"]
    assert (rd["tier"] == "Observation") is (trades == 0) and ("no_trading_activity" in rd["binding_constraints"]) is (trades == 0)
    assert rd["axes_explain"]["payback"]["fallback_reason"] == ("no_closed_trades" if trades == 0 else "not_scored")
    if not trades:
        assert rd["recommended_cap_weight_pct"] == 0.0 and rd["axes"]["sharpe"] == rd["axes"]["drawdown"] == 0.0


def test_yield_on_margin_is_not_taken_out_of_the_funding_twice(tmp_path: Path) -> None:
    _write(
        tmp_path / "hl_autopilot" / "state.json",
        {"starting_capital_usd": 250_000.0, "gross_equity_usd": 250_500.0, "net_equity_usd": 250_500.0,
         "cum_tier0_lending_yield_usd": 100.0, "cum_yield_collateral_usd": 30.0, "cum_margin_netting_recycle_usd": 20.0,
         "sleeve_cum_pnl_usd": {"tier0_lending_reserve": 100.0, "cex_dex_paper": 400.0}},
    )  # fmt: skip
    bridge = _compute_row_pnl_bridge(tmp_path, "autopilot", {}, tier0_apr=5.0)
    assert bridge["idle_reserve_yield_usd"] == 100.0 and bridge["gross_funding_usd"] == 400.0


def test_stat_arb_leverage_history_is_unknown_not_zero(tmp_path: Path) -> None:
    def shown() -> tuple[Any, Any]:
        rows = build_consolidated_risk_exposure(tmp_path)["leverage_by_strategy"]
        row = next(r for r in rows if r["id"] == "stat_arb_paper")
        return row["leverage_30d_avg"], row["leverage_30d_max"]

    _write(tmp_path / "hl_stat_arb_paper" / "state.json", {"equity_usd": 100_000.0, "positions": {}})
    _book_ticks(tmp_path, "hl_stat_arb_paper", [100_000.0] * 4, open_pairs=[0, 2, 1, 0])
    assert shown() == (None, None)
    _book_ticks(tmp_path, "hl_stat_arb_paper", [100_000.0] * 4, open_pairs=[0, 2, 1, 0], gross_leverage=[None, 2.0, 1.0, 0.0])
    assert shown() == (0.75, 2.0)


def test_metamodel_exposure_window_reads_its_own_clock(tmp_path: Path) -> None:
    _write(tmp_path / "hl_metamodel" / "state.json", {"equity_usd": 100_000.0})
    pd.DataFrame({"tick_hour_ms": [NOW_MS - 3 * DAY, NOW_MS], "net_delta_pct": [80.0, 2.0]}).to_parquet(tmp_path / "hl_metamodel" / "ticks.parquet")
    audit = _compute_row_neutrality_audit(tmp_path, "metamodel", {"equity_usd": 100_000.0})
    assert audit["max_net_directional_pct_nav"] == 2.0


# --- portfolio list, strategy page, journal of trades ---------------------------------------------------------------


def test_fund_exposure_is_its_market_positions_not_its_capital(tmp_path: Path) -> None:
    _write(tmp_path / "hl_autopilot" / "state.json", _fund(5_000.0, ms=NOW_MS))
    analytics = {"leaderboard": [{"id": "autopilot", "name": "Fund", "equity_usd": 250_000.0}]}

    def exposure() -> float | None:
        payload = build_portfolio_compare_payload(tmp_path, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
        return payload["portfolios"][0]["gross_exposure_usd"]

    assert exposure() is None
    _write(tmp_path / "hl_autopilot" / "netting_snapshot.json", {"gross_order_notional_usd": 6_100.0})
    assert exposure() == 6_100.0


def test_shadow_book_page_shows_its_capital_and_history(tmp_path: Path) -> None:
    _book_ticks(tmp_path, "hl_options_vrp_paper", [50_000.0 - 50.0 * i for i in range(12)], hours=24)
    _write(tmp_path / "hl_options_vrp_paper" / "state.json", {"starting_capital_usd": 50_000.0, "equity_usd": 49_450.0, "positions": []})
    page = build_strategy_detail_payload(tmp_path, "options_vrp_paper", analytics={"leaderboard": [], "curves": {}})
    assert page is not None and page["summary"]["equity_usd"] == 49_450.0 and page["summary"]["max_dd_net_pct"] > 0.0
    assert len(page["series"]) >= 12


def test_a_trade_closed_at_a_loss_is_not_paid_back(tmp_path: Path) -> None:
    leg = {"base_symbol": "EWY", "short_symbol": "xyz:EWY", "long_symbol": "flx:EWY", "notional_usd": 10_000.0}
    rows = []
    for i, (net, flag) in enumerate([(-45.2, True), (12.39, False)]):
        rows += [
            {"ts_ms": NOW_MS - (9 - i) * DAY, "action": "OPEN", "cost_usd": 5.0, **leg},
            {"ts_ms": NOW_MS - (9 - i) * DAY + 6 * H, "action": "CLOSE", "cost_usd": 5.0, "round_trip_cost_usd": 10.0,
             "hours_held": 6.0, "final_net_pnl_usd": net, "paid_back": flag, "exit_reason": "apr_decay", **leg},
        ]  # fmt: skip
    (tmp_path / "hl_hip3_paper").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "hl_hip3_paper" / "trades.parquet")
    _write(tmp_path / "hl_hip3_paper" / "state.json", {"equity_usd": 50_000.0, "closed_pairs_count": 2, "payback_achieved_count": 2, "positions": {}})
    closed = [t for t in build_trades_payload(tmp_path, status="closed")["trades"] if t["strategy_id"] == "hip3_paper"]
    assert {t["net_pnl_usd"]: t["payback_achieved"] for t in closed} == {-45.2: False, 12.39: True}
    summary = {c["strategy_id"]: c for c in build_payback_payload(tmp_path, overview={}, now_utc=NOW)["closed_summary"]}
    assert summary["hip3_paper"]["paid_back_count"] == 1


def test_a_zero_rate_of_an_open_trade_stays_zero(tmp_path: Path) -> None:
    pos = {"coin": "ENA", "opened_ms": NOW_MS - 5 * H, "leg_notional_usd": 1_000.0, "entry_spread_apr_pct": 12.0,
           "live_spread_apr_pct": 0.0, "live_funding_apr_pct": 9.0, "ewma_24h_apr_pct": 0.0, "ewma_spread_apr_pct": 7.5}  # fmt: skip
    _write(tmp_path / "hl_cex_dex_paper" / "state.json", {"equity_usd": 100_000.0, "positions": {"ENA": pos}})
    trade = next(t for t in build_trades_payload(tmp_path, status="open")["trades"] if t["strategy_id"] == "cex_dex_paper")
    assert trade["live_health"]["current_spread_ewma_24h_apr"] == 0.0 and trade["avg_realized_spread_apr"] == 0.0


def test_window_pnl_sums_what_the_fund_booked_per_tick(tmp_path: Path) -> None:
    ticks = pd.DataFrame(
        {
            "tick_ms": [NOW_MS - 3 * H, NOW_MS - 2 * H, NOW_MS - H, NOW_MS],
            "equity_usd": 250_000.0,
            "sleeve_pnl_json": [None, None, json.dumps({CLV: -147.0}), json.dumps({CLV: 7.0, "crisis_cta": -1.0})],
        }
    )
    (tmp_path / f"hl_{CLV}").mkdir()
    # The book's own ticks show nothing of the loss: the fund sold between them at live prices.
    pd.DataFrame({"ts_ms": [NOW_MS - 4 * H, NOW_MS - 2 * H - 1], "equity_usd": [50_000.0, 50_100.0]}).to_parquet(
        tmp_path / f"hl_{CLV}" / "ticks.parquet"
    )
    pnl = window_sleeve_pnl(
        tmp_path, ticks, None, cutoff_ms=NOW_MS - 2.5 * H, allocations_now={CLV: 5_000.0}, parse_weights=lambda raw: json.loads(raw)
    )
    # $10 rebuilt for the tick before the journal, then the booked figures.
    assert pnl == {CLV: pytest.approx(10.0 - 140.0, abs=0.1), "crisis_cta": -1.0}


def test_window_pnl_rebuilds_the_ticks_old_code_wrote_during_a_rollback(tmp_path: Path) -> None:
    stamps = [NOW_MS - i * H for i in range(4, -1, -1)]
    booked = json.dumps({CLV: -5.0})
    ticks = pd.DataFrame({"tick_ms": stamps, "equity_usd": 250_000.0, "sleeve_pnl_json": [None, booked, None, None, booked]})
    (tmp_path / f"hl_{CLV}").mkdir()
    # The book makes $100 an hour, a tenth of it the fund's: two hours are not in the journal.
    pd.DataFrame({"ts_ms": stamps, "equity_usd": [50_000.0 + 100.0 * i for i in range(5)]}).to_parquet(tmp_path / f"hl_{CLV}" / "ticks.parquet")
    pnl = window_sleeve_pnl(
        tmp_path, ticks, None, cutoff_ms=stamps[0], allocations_now={CLV: 5_000.0}, parse_weights=lambda raw: json.loads(raw)
    )
    assert pnl == {CLV: pytest.approx(-10.0 + 20.0, abs=0.2)}


def test_tear_sheet_names_its_source() -> None:
    sheet = {"generated_at_utc": "x", "mm_session": {"summaries": {"BTC": {"fills_count": 3}}}, "attribution": {"maker_volume_share_pct": 95.56}}
    text = format_tear_sheet_markdown(sheet)
    row = next(line for line in text.splitlines() if "Avellaneda" in line)
    assert "Live Testnet" not in row and "Paper" in row and "100% Maker" not in text and "100.0% Maker" not in text and "95.6%" in text
    assert "✅ Live Testnet" in format_tear_sheet_markdown({**sheet, "mm_session_live": True})


def test_a_book_without_ticks_in_the_window_has_no_window_result() -> None:
    from hl_quant.domain.share_history import last_tick_upto

    ticks = (["2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z"], [1.0, 1.1], None)
    cutoff = int(datetime(2026, 12, 2, 12, tzinfo=timezone.utc).timestamp() * 1000)
    assert last_tick_upto(ticks, cutoff) is None
    assert last_tick_upto(ticks, cutoff - DAY) == ("2026-12-01T00:00:00Z", 1.0, 1.0)
