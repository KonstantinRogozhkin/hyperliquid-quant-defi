"""Regression tests for the 24 Dec audit: payback, portfolio math and P&L analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from hl_quant.autopilot.expected_returns import _bucket_returns_by_day
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.hl_autopilot_scenarios import _roll_coin_closes
from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_payback import (
    _build_go_live_gate,
    accrue_idle_cash_reserve_yield,
    build_payback_payload,
    format_payback_telegram_digest,
)
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd
from hl_quant.portfolio.coin_risk import COIN_CLOSES, load_coin_risk
from hl_quant.portfolio.xs_payback import xs_aligned_shrunk_apr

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


def _reserve_inputs(root: Path, *, observed_ms: int, peg_bps: float, peg_ms: int = NOW_MS) -> None:
    inputs = {"observed_at_ms": observed_ms, "morpho_feusd_apy_pct": 5.91, "morpho_feusd_tvl_usd": 13e6}
    _write(root / "hl_hyperevm_yield_stack" / "snapshot.json", {"inputs": inputs, "strategies": []})
    _write(root / "hl_hyperevm_defi" / "snapshot.json", {"observed_at_ms": observed_ms, "peg_healthy": True})
    _write(root / "hl_autopilot" / "reserve_peg.json", {"observed_ms": peg_ms, "deviation_bps": peg_bps})


@pytest.mark.parametrize(
    ("observed_ms", "peg_bps", "expected_apr"),
    [
        (NOW_MS - H, 3.0, 5.91),
        (NOW_MS - 72 * H, 3.0, 0.0),  # protocol snapshot three days old
        (NOW_MS - H, -120.0, 0.0),  # USDT0 off peg
    ],
)
def test_books_stop_accruing_idle_cash_while_the_reserve_is_blocked(
    tmp_path: Path, observed_ms: int, peg_bps: float, expected_apr: float
) -> None:
    _reserve_inputs(tmp_path, observed_ms=observed_ms, peg_bps=peg_bps)
    accrued = accrue_idle_cash_reserve_yield(
        {"last_idle_accrual_ms": NOW_MS - H, "swept_treasury_usd": 40_000.0},
        now_ms=NOW_MS, locked_capital_usd=8_000.0, equity_usd=50_000.0, data_root=tmp_path, has_open_positions=True,
    )
    assert accrued["reserve_apr_pct"] == expected_apr
    assert (accrued["tick_reserve_yield_usd"] > 0.0) is (expected_apr > 0.0)


def _run_hip3_counterfactual(root: Path, spreads: list[float]) -> dict[str, Any]:
    """Half-hourly HIP-3 scans after a rejection and a close; the scan lists a pair only from 10% APR."""
    rejection = {"ts_ms": NOW_MS, "symbol": "NVDA", "short_symbol": "xyz:NVDA", "long_symbol": "flx:NVDA",
                 "apr_pct": 14.0, "reason": "min_apr", "reason_raw": "min_apr"}
    _write(root / "hl_hip3_paper" / "state.json", {"equity_usd": 50_000.0, "recent_gate_rejections": [rejection]})
    leg = {"base_symbol": "TSLA", "short_symbol": "xyz:TSLA", "long_symbol": "flx:TSLA", "notional_usd": 10_000.0, "cost_usd": 5.0}
    pd.DataFrame(
        [
            {"ts_ms": NOW_MS - 30 * H, "action": "OPEN", **leg},
            {"ts_ms": NOW_MS, "action": "CLOSE", **leg, "round_trip_cost_usd": 10.0, "hours_held": 30.0,
             "final_net_pnl_usd": 2.0, "exit_reason": "apr_decay"},
        ]
    ).to_parquet(root / "hl_hip3_paper" / "trades.parquet")
    result: dict[str, Any] = {}
    for i, spread in enumerate(spreads, start=1):
        ts = NOW_MS + i * H // 2
        opps = [
            {"base_symbol": b, "short_symbol": f"xyz:{b}", "long_symbol": f"flx:{b}", "spread_apr_pct": spread}
            for b in ("NVDA", "TSLA")
            if spread >= 10.0
        ]
        _write(root / "hl_hip3_arb" / "snapshot.json", {"observed_at_ms": ts, "cross_builder_opps": opps})
        result = evaluate_counterfactuals(root, now_ms=ts + 60_000)
    return result


def test_counterfactual_counts_the_scans_a_pair_dropped_out_of(tmp_path: Path) -> None:
    # 60% APR for 2 of 24 hours, below the scan's 10% cut-off otherwise.
    result = _run_hip3_counterfactual(tmp_path, [60.0 if i in (10, 11, 30, 31) else 3.0 for i in range(1, 50)])
    gate = next(iter(result["rejected_gates"].values()))
    # At most (4 x 60 + 44 x 10) / 48 = 14.2%, not the 60% of the four listed scans.
    assert gate["avg_apr_24h_pct"] == pytest.approx(14.17, abs=0.01)
    assert gate["verdict"] == "saved_from_funding_mirage" and gate["coverage_quality"] == "sparse"
    trade = next(iter(result["post_exit_trades"].values()))
    assert trade["would_have_earned_24h_usd"] == pytest.approx(3.88, abs=0.01)
    assert trade["coverage_pct_24h"] == pytest.approx(8.3, abs=0.1)


def test_counterfactual_gives_no_verdict_when_only_the_cutoff_bound_pays(tmp_path: Path) -> None:
    # Half of the scans listed at 90%: the bound (50%) pays, the unseen half could have gone either way.
    result = _run_hip3_counterfactual(tmp_path, [90.0 if i % 2 else 3.0 for i in range(1, 50)])
    assert result["rejected_gates"] == {} and result["pending_gates"] == {}


def test_counterfactual_keeps_the_verdict_of_a_pair_that_stayed_listed(tmp_path: Path) -> None:
    result = _run_hip3_counterfactual(tmp_path, [90.0] * 49)
    gate = next(iter(result["rejected_gates"].values()))
    assert gate["verdict"] == "true_missed_alpha" and gate["coverage_quality"] == "full" and gate["avg_apr_24h_pct"] == 90.0


def test_simulated_days_reach_the_coin_risk_history(tmp_path: Path) -> None:
    start = NOW.date()
    base_root, path_root = tmp_path / "frozen", tmp_path / "path"
    closes = {
        coin: [{"date": str(start - timedelta(days=n)), "close": 100.0 * (1.0 + 0.02 * (n % 2))} for n in range(95, 0, -1)]
        for coin in ("BTC", "ZEC")
    }
    _write(base_root / COIN_CLOSES, {"closes": closes})
    _write(path_root / COIN_CLOSES, {"closes": closes})
    base = SimpleNamespace(start_ms=NOW_MS, data_root=base_root)
    # BTC is simulated (a 10% crash on the last day), ZEC is not.
    world = SimpleNamespace(day_closes={"BTC": [100.0] * 9 + [90.0]})
    later = NOW_MS + 10 * DAY
    assert set(load_coin_risk(path_root, later).returns) == set()  # the audit's bug: every coin is unknown
    _roll_coin_closes(base, world, path_root, 10)  # type: ignore[arg-type]
    risk = load_coin_risk(path_root, later)
    assert set(risk.returns) == {"BTC", "ZEC"}
    assert risk.returns["BTC"][-1] == pytest.approx(-0.1)
    assert risk.daily_vol("ZEC") == pytest.approx(load_coin_risk(base_root, NOW_MS).daily_vol("ZEC"))


def test_scenario_cli_defaults_to_the_live_funds_policy() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_autopilot_scenarios.py"
    spec = importlib.util.spec_from_file_location("scen_cli_default", path)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    default = inspect.signature(cli.main).parameters["profile"].default.default
    live = next(s for s in load_portfolio_specs(Path(cli.ROOT) / "config") if s.is_primary)
    assert default == live.id and cli._portfolio_policy(default) == live.policy


def _payback_criterion(deals: list[dict[str, Any]]) -> dict[str, Any]:
    summary = [{"strategy_id": "cross_dex_paper", "closed_count": 99, "paid_back_count": 99}]
    gate = _build_go_live_gate([], summary, [], {}, rolling_paper_deals=deals, now_ms=NOW_MS)
    return next(c for c in gate["criteria"] if "window_closed" in c)


def test_go_live_window_of_closed_deals_ends_now() -> None:
    def deal(age_days: float, paid: bool) -> dict[str, Any]:
        return {"_ts_ms": NOW_MS - int(age_days * DAY), "strategy_id": "cross_dex_paper", "paid_back": paid}

    stale = _payback_criterion([deal(90 + i, True) for i in range(6)])
    assert stale["window_closed"] == 0 and stale["passed"] is False
    recent = _payback_criterion([deal(i, True) for i in range(6)])
    assert recent["window_closed"] == 6 and recent["passed"] is True
    # 20 paid and 20 unpaid deals closed together: the 20-deal cut keeps the unpaid ones.
    tied = _payback_criterion([deal(1, paid) for paid in (True, False) for _ in range(20)])
    assert tied["window_closed"] == 20 and tied["passed"] is False


def test_payback_gate_drops_the_open_day_of_an_xs_track() -> None:
    def expected(hours: int) -> tuple[float, dict[str, Any]]:
        info = {"full_returns": [0.0012 / 24] * hours, "full_returns_dt_hours": [1.0] * hours}
        aligned = xs_aligned_shrunk_apr(
            "xs_funding_shock_paper", info, res_apr=5.9, shrink_days=21, xs_lookback_days=45, vol_floor_pct=8,
            winsor_k=3, apr_floor_pct=-25, apr_cap_pct=45, bucket_daily=_bucket_returns_by_day,
            fallback_series=lambda _info: ([], None),
        )
        assert aligned is not None
        return aligned

    assert expected(22 * 24 + 1) == expected(22 * 24) == expected(22 * 24 + 23)
    assert expected(22 * 24 + 1)[1]["days"] == 22.0


def test_coin_cap_sees_shadow_and_xs_legs_of_one_underlying(tmp_path: Path) -> None:
    shadow_leg = {"coin": "xyz:NVDA", "signed_notional_usd": 5_000.0}
    _write(tmp_path / "hl_hip3_equity_rv_paper" / "state.json", {"equity_usd": 50_000.0, "positions": [shadow_leg]})
    xs_leg = {"coin": "cash:NVDA", "signed_notional_usd": 5_000.0}
    _write(tmp_path / "hl_xs_funding_shock_paper" / "state.json", {"equity_usd": 50_000.0, "positions": {"NVDA": xs_leg}})
    risk, _ = extract_sleeve_exposures_per_usd(tmp_path, include_hedges=True)
    assert risk["hip3_equity_rv_paper"] == risk["xs_funding_shock_paper"] == {"NVDA": 0.1}
    # Order netting still needs the exact contract.
    orders, _ = extract_sleeve_exposures_per_usd(tmp_path)
    assert orders["hip3_equity_rv_paper"] == {"xyz:NVDA": 0.1}
