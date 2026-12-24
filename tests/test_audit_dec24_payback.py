"""Regression tests for the 24 Dec audit: payback, portfolio math and P&L analytics."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.hl_payback import build_payback_payload, format_payback_telegram_digest
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload

H = 3_600_000
DAY = 86_400_000
NOW = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _sleeve(name: str, usd: float, nav: float = 250_100.0, tick_pnl: float = 0.0) -> dict[str, Any]:
    weight = usd / nav * 100.0
    return {"name": name, "allocation_usd": usd, "actual_weight_pct": weight, "target_weight_pct": weight, "tick_pnl_usd": tick_pnl}


def _fund(sleeves: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "starting_capital_usd": 250_000.0,
        "net_equity_usd": 250_100.0,
        "gross_equity_usd": 250_100.0,
        "equity_usd": 250_100.0,
        "last_tick_ms": NOW_MS,
        "sleeves": sleeves,
        "sleeve_allocations_usd": {s["name"]: s["allocation_usd"] for s in sleeves},
        "sleeve_cum_pnl_usd": {},
        "cum_tier0_lending_yield_usd": 300.0,
        "risk_telemetry": {"tier0_lending_apr_pct": 6.0},
        **extra,
    }


def _payback(root: Path, fund: dict[str, Any]) -> dict[str, Any]:
    _write(root / "hl_autopilot" / "state.json", fund)
    return build_payback_payload(root, overview={"autopilot": fund}, now_utc=NOW)


XS_BOOK = {
    "equity_usd": 50_000.0,
    "starting_capital_usd": 50_000.0,
    "swept_treasury_usd": 30_000.0,
    "reserve_apr_pct": 6.0,
    "cum_idle_yield_usd": 40.0,
    "positions": {
        "BTC": {"coin": "BTC", "side": "short", "qty": -0.1, "notional_usd": 5_000.0, "signed_notional_usd": -5_000.0,
                "net_pnl_usd": -100.0, "cum_funding_usd": 10.0, "cum_cost_usd": 4.0, "cum_price_pnl_usd": -106.0,
                "opened_ms": NOW_MS - 10 * H, "hours_held": 9.0},
        "ETH": {"coin": "ETH", "side": "long", "qty": 1.0, "notional_usd": 3_000.0, "signed_notional_usd": 3_000.0,
                "net_pnl_usd": 40.0, "cum_funding_usd": 0.0, "cum_cost_usd": 2.0, "cum_price_pnl_usd": 42.0},
    },
}
CEX_BOOK = {
    "equity_usd": 100_000.0,
    "starting_capital_usd": 100_000.0,
    "swept_treasury_usd": 80_000.0,
    "reserve_apr_pct": 6.0,
    "positions": {
        "ENA": {"coin": "ENA", "direction": "Long OKX / Short HL", "hl_notional_usd": 10_000.0, "cex_notional_usd": 10_000.0,
                "leg_notional_usd": 10_000.0, "live_spread_apr_pct": 36.5, "cum_cost_usd": 8.0, "est_exit_cost_usd": 7.0,
                "cum_funding_usd": 20.0, "cum_basis_mtm_usd": -2.0, "net_pnl_usd": 10.0},
    },
}
STACK = {
    "yield_stack_apr_pct": 11.0,
    "yield_stack_held_mix": {"axis": 0.6, "liminal": 0.3},
    "yield_stack_held_lots": {
        "axis": {"instrument": "Pendle PT-sUSDx (Ethereum)", "maturity_ms": NOW_MS + 90 * DAY, "mark_apr_pct": 12.0},
        "liminal": {"instrument": "Liminal Basis", "maturity_ms": None, "mark_apr_pct": 10.0},
    },
}


def test_fund_positions_are_the_funds_own_positions_in_fund_dollars(tmp_path: Path) -> None:
    _write(tmp_path / "hl_xs_clv_pressure_paper" / "state.json", XS_BOOK)
    _write(tmp_path / "hl_cex_dex_paper" / "state.json", CEX_BOOK)
    # A book the fund does not hold: in open_positions, never in fund_positions.
    _write(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {"PEPE": {"coin": "PEPE", "leg_notional_usd": 9_000.0, "net_pnl_usd": -5.0}}},
    )
    _write(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"opportunities": [{"base_symbol": "BTC", "funding_apr_pct": 10.0}]},
    )
    fund = _fund(
        [
            _sleeve("hyperevm_yield_stack", 100_000.0),
            _sleeve("cex_dex_paper", 50_000.0),
            _sleeve("xs_clv_pressure_paper", 25_000.0),
            _sleeve("tier0_lending_reserve", 75_100.0),
            _sleeve("cross_dex_paper", 0.0),
        ],
        **STACK,
    )
    payload = _payback(tmp_path, fund)
    assert {r["strategy_id"] for r in payload["open_positions"]} >= {"cross_dex_paper", "cex_dex_paper"}

    rows = payload["fund_positions"]
    by_key = {(r["strategy_id"], r["symbol"]): r for r in rows}
    assert {r["strategy_id"] for r in rows} == {
        "hyperevm_yield_stack", "cex_dex_paper", "xs_clv_pressure_paper", "tier0_lending_reserve",
    }
    btc = by_key[("xs_clv_pressure_paper", "BTC")]
    assert btc["category"] == "leg" and btc["side"] == "short" and btc["fund_scale"] == 0.5
    assert btc["notional_usd"] == 2_500.0 and btc["net_pnl_usd"] == -50.0
    assert btc["earned_carry_usd"] == 5.0 and btc["basis_mtm_usd"] == -53.0
    # A short receives positive funding; ETH has no local funding quote.
    assert btc["live_apr_pct"] == 10.0 and btc["carry_per_day_usd"] == pytest.approx(2_500 * 0.10 / 365, abs=0.01)
    assert btc["hours_held"] == 10.0
    assert by_key[("xs_clv_pressure_paper", "ETH")]["carry_per_day_usd"] is None

    ena = by_key[("cex_dex_paper", "ENA")]
    assert ena["category"] == "spread" and ena["notional_usd"] == 5_000.0 and ena["net_pnl_usd"] == 5.0
    assert ena["carry_per_day_usd"] == 5.0 and ena["live_apr_pct"] == 36.5

    # Yield Stack: one row per lot, plus the part of the sleeve no lot takes.
    lot = by_key[("hyperevm_yield_stack", "Pendle PT-sUSDx (Ethereum)")]
    assert lot["notional_usd"] == 60_000.0 and lot["maturity_ms"] == NOW_MS + 90 * DAY and lot["net_pnl_usd"] is None
    stack_rows = [r for r in rows if r["strategy_id"] == "hyperevm_yield_stack"]
    assert sum(r["notional_usd"] for r in stack_rows) == pytest.approx(100_000.0)

    # The reserve rows add up to the reserve the fund's own card reports.
    card = next(s for s in payload["strategies"] if s["strategy_id"] == "autopilot")
    reserves = sum(r["notional_usd"] for r in rows if r["category"] == "reserve")
    assert reserves == pytest.approx(card["reserve_notional_usd"], abs=0.05)
    assert [r["strategy_id"] for r in rows][0] == "hyperevm_yield_stack"


def test_fund_payback_counts_the_yield_stack_exit_cost(tmp_path: Path) -> None:
    fund = _fund([_sleeve("hyperevm_yield_stack", 112_000.0), _sleeve("tier0_lending_reserve", 138_100.0)], **STACK)
    card = next(s for s in _payback(tmp_path, fund)["strategies"] if s["strategy_id"] == "autopilot")
    # 15 bps of $112k; the $100 above the start is not a profit until the stack can be left.
    assert card["est_exit_cost_usd"] == pytest.approx(168.0)
    assert card["breakeven_required_usd"] == pytest.approx(68.0)
    assert card["status_code"] != "in_profit"


def test_resting_micro_alpha_orders_are_not_positions(tmp_path: Path) -> None:
    order = {"status": "resting_alo", "notional_usd": 2_000.0, "side": "long", "opened_ms": NOW_MS}
    _write(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 25_000.0,
            "starting_capital_usd": 25_000.0,
            "positions": {
                **{c: {**order, "coin": c} for c in ("BTC", "ETH", "SOL")},
                "HYPE": {**order, "coin": "HYPE", "status": "open", "net_pnl_usd": 3.0},
            },
        },
    )
    fund = _fund([_sleeve("micro_alpha_paper", 25_000.0), _sleeve("tier0_lending_reserve", 225_100.0)])
    payload = _payback(tmp_path, fund)
    card = next(s for s in payload["strategies"] if s["strategy_id"] == "autopilot")
    assert card["open_positions_count"] == 1 and card["active_notional_usd"] == 2_000.0
    assert [r["symbol"] for r in payload["fund_positions"] if r["category"] == "leg"] == ["HYPE"]
    # The reserve of the fund is Tier-0 and the Yield Stack, not HLP.
    assert "Резерв HLP" not in format_payback_telegram_digest(payload)
    assert "<b>Резервы:</b> $225,100" in format_payback_telegram_digest(payload)


def test_fund_open_pnl_is_the_open_positions_not_the_last_tick(tmp_path: Path) -> None:
    _write(tmp_path / "hl_xs_clv_pressure_paper" / "state.json", XS_BOOK)
    fund = _fund([_sleeve("xs_clv_pressure_paper", 25_000.0, tick_pnl=7.0), _sleeve("tier0_lending_reserve", 225_100.0, tick_pnl=1.5)])
    _write(tmp_path / "hl_autopilot" / "state.json", fund)
    analytics = {"leaderboard": [{"id": "autopilot", "name": "Fund", "equity_usd": 250_100.0}]}
    payload = build_portfolio_compare_payload(tmp_path, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
    row = payload["portfolios"][0]
    # -$60 of open book P&L, half of it the fund's: not the +$8.50 of the last hour.
    assert row["open_pnl_usd"] == -30.0
    assert {p["label"]: p["pnl_usd"] for p in row["positions"]} == {"xs_clv_pressure_paper": -30.0, "tier0_lending_reserve": None}
