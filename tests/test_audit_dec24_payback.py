"""Regression tests for the 24 Dec audit: payback, portfolio math and P&L analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import inspect
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from hl_quant.analytics.exposure import build_consolidated_risk_exposure
from hl_quant.analytics.performance import compute_series_performance
from hl_quant.analytics.sleeve_rows import _compute_row_pnl_bridge
from hl_quant.autopilot.expected_returns import _bucket_returns_by_day
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.domain.share_history import calculate_share_history
from hl_quant.domain.sleeve_pnl import read_cta_pnl
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_payback import (
    _build_go_live_gate,
    accrue_idle_cash_reserve_yield,
    build_payback_payload,
    format_payback_telegram_digest,
)
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd
from hl_quant.portfolio.capacity_shortfall import venue_capped_total
from hl_quant.portfolio.coin_risk import COIN_CLOSES, load_coin_risk, roll_coin_closes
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
# What the fund earned per leg (``portfolio.open_leg_pnl``): it held half of both books for as long as they had the legs.
LEDGER = {
    "as_of_ms": NOW_MS,
    "sleeves": {
        "xs_clv_pressure_paper": {
            "share": 0.5, "idle_share": 0.5,
            "legs": {
                "BTC": [NOW_MS - 10 * H, [-100.0, 10.0, 4.0], [-50.0, 5.0, 2.0]],
                "ETH": [0, [40.0, 0.0, 2.0], [20.0, 0.0, 1.0]],
            },
        },
        "cex_dex_paper": {"share": 0.5, "idle_share": 0.5, "legs": {"ENA": [0, [10.0, 20.0, 8.0], [5.0, 10.0, 4.0]]}},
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
        open_leg_pnl=LEDGER,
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
    fund = _fund(
        [_sleeve("xs_clv_pressure_paper", 25_000.0, tick_pnl=7.0), _sleeve("tier0_lending_reserve", 225_100.0, tick_pnl=1.5)],
        open_leg_pnl=LEDGER,
    )
    _write(tmp_path / "hl_autopilot" / "state.json", fund)
    analytics = {"leaderboard": [{"id": "autopilot", "name": "Fund", "equity_usd": 250_100.0}]}
    payload = build_portfolio_compare_payload(tmp_path, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
    row = payload["portfolios"][0]
    # What the fund earned on the two legs: not the +$8.50 of the last hour.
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
    # BTC is simulated (a 10% crash on the last day), ZEC is not.
    day_closes = {"BTC": [100.0] * 9 + [90.0]}
    later = NOW_MS + 10 * DAY
    assert set(load_coin_risk(path_root, later).returns) == set()  # the audit's bug: every coin is unknown
    roll_coin_closes(base_root, path_root, day_closes, NOW_MS, 10)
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


def _iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hourly_ledger(start_ms: int, hours: int, day_loss: str) -> pd.DataFrame:
    """Hourly equity that loses 2% over the UTC day ``day_loss`` and earns a little otherwise."""
    equity, rows = 250_000.0, []
    for i in range(hours + 1):
        ts = start_ms + i * H
        equity *= 1.0 + (-0.02 / 24 if _iso(ts)[:10] == day_loss else 0.00005)
        rows.append({"tick_ms": ts, "equity_usd": equity, "net_equity_usd": equity})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("hours_since_midnight", [1, 12])
def test_seven_days_are_full_for_sleeves_and_virtual_portfolios(hours_since_midnight: int) -> None:
    midnight = int(datetime(2026, 12, 24, tzinfo=timezone.utc).timestamp() * 1000)
    end = midnight + hours_since_midnight * H + 40 * 60_000
    ledger = _hourly_ledger(end - 600 * H, 600, "2026-12-17")
    history = calculate_share_history(
        ledger, {"starting_capital_usd": 250_000.0, "perf_fee_migrated_v2": True}, net_col="net_equity_usd",
        mgmt_fee_pct=1.0, perf_fee_pct=10.0, is_autopilot=True, today_utc="2026-12-24",
    )
    assert history is not None and history.fund is not None
    row = compute_series_performance(
        strategy_id="xs", name="xs", category="XS", dates=history.dates, gross_shares=history.gross, net_shares=history.net,
        inception_share=1.0, intraday_dates=history.tick_dates, intraday_gross_shares=history.tick_gross,
        intraday_net_shares=history.tick_net,
    )
    # The fund's own row is computed from FundLedger.bounds; 10 minutes after the last tick.
    bounds = history.fund.bounds(end + 600_000 - 7 * DAY, require_full=True)
    assert bounds is not None
    assert row["net_returns"]["7d"] == pytest.approx((bounds[1] / bounds[0] - 1.0) * 100.0, abs=0.006)
    assert row["net_returns"]["7d"] < 0.0  # the daily labels used to skip Dec 17 and show a gain


def test_sharpe_ignores_the_open_utc_day() -> None:
    midnight = int(datetime(2026, 12, 24, tzinfo=timezone.utc).timestamp() * 1000)
    moves = [0.002, -0.001, 0.0015, 0.003, -0.002] * 5

    def sharpe(open_hours: int, open_return: float) -> float:
        ticks, share = [(midnight - 25 * DAY + H, 1.0)], 1.0
        for day, move in enumerate(moves):
            share *= 1.0 + move
            ticks.append((midnight - (25 - day) * DAY + 23 * H, share))
        ticks.append((midnight + open_hours * H, share * (1.0 + open_return)))
        by_day = {_iso(ts)[:10]: value for ts, value in ticks}
        row = compute_series_performance(
            strategy_id="xs", name="xs", category="XS", dates=list(by_day), gross_shares=list(by_day.values()),
            net_shares=list(by_day.values()), inception_share=1.0, intraday_dates=[_iso(ts) for ts, _ in ticks],
            intraday_gross_shares=[v for _, v in ticks], intraday_net_shares=[v for _, v in ticks],
        )
        return row["sharpe_net"]

    assert sharpe(1, 0.0) == sharpe(9, -0.01) == sharpe(22, 0.02)


def test_crisis_cta_pnl_is_net_of_costs_and_credits_funding(tmp_path: Path) -> None:
    cta = {"cum_pnl_usd": 146.0, "cum_cost_usd": 43.0, "cum_collateral_yield_usd": 0.25}
    _write(tmp_path / "hl_autopilot" / "state.json", _fund([_sleeve("crisis_cta", 0.0)], cta_state=cta))
    bridge = _compute_row_pnl_bridge(tmp_path, "crisis_cta", {}, tier0_apr=5.0)
    assert bridge["net_total_pnl_usd"] == 103.25  # what the fund booked: 146 - 43 + 0.25
    assert bridge["gross_basis_or_pair_mtm_usd"] == 146.0 and bridge["total_execution_costs_usd"] == -43.0
    assert bridge["idle_reserve_yield_usd"] == 0.25
    analytics = {"leaderboard": [{"id": "crisis_cta", "name": "CTA", "equity_usd": 0.0}]}
    page = build_portfolio_compare_payload(tmp_path, analytics=analytics, now_ms=NOW_MS, portfolio_specs=[])
    assert page["portfolios"][0]["pnl_usd"] == 103.25

    # $50 of turnover fees and $70 of funding received: the net cost is -$20, which is income.
    split = read_cta_pnl({"cum_pnl_usd": 10.0, "cum_cost_usd": -20.0, "cum_turnover_cost_usd": 50.0, "legacy_net_cost_usd": 0.0})
    assert (split.fees_usd, split.funding_usd, split.net_usd) == (50.0, 70.0, 30.0)


@pytest.mark.parametrize("sleeve", ["micro_alpha_paper", "promoted_alpha_pool_paper", "xs_clv_pressure_paper"])
def test_price_losses_are_not_shown_as_collected_funding(tmp_path: Path, sleeve: str) -> None:
    fund = _fund(
        [_sleeve(sleeve, 25_000.0)], sleeve_cum_pnl_usd={sleeve: -500.0},
        gross_equity_usd=249_500.0, net_equity_usd=249_500.0, cum_tier0_lending_yield_usd=0.0,
    )
    _write(tmp_path / "hl_autopilot" / "state.json", fund)
    bridge = _compute_row_pnl_bridge(tmp_path, "autopilot", {}, tier0_apr=5.0)
    assert bridge["gross_basis_or_pair_mtm_usd"] == -500.0 and bridge["gross_funding_usd"] == 0.0


def test_promoted_pool_is_looked_through_like_any_xs_book(tmp_path: Path) -> None:
    book = {"equity_usd": 50_000.0, "margin_locked_usd": 25_000.0, "swept_treasury_usd": 22_500.0,
            "free_cash_usd": 2_500.0, "reserve_sweep_enabled": True, "positions": {}}
    shares: dict[str, list[float]] = {}
    for sleeve in ("xs_clv_pressure_paper", "promoted_alpha_pool_paper"):
        root = tmp_path / sleeve
        _write(root / f"hl_{sleeve}" / "state.json", book)
        _write(root / "hl_autopilot" / "state.json", _fund([_sleeve(sleeve, 60_000.0)]))
        risk = build_consolidated_risk_exposure(root)
        shares[sleeve] = [row["usd"] for row in risk["venue_concentration"]]
        assert sleeve not in {row["label"] for row in risk["venue_concentration"] + risk["asset_tier_concentration"]}
    assert shares["promoted_alpha_pool_paper"] == shares["xs_clv_pressure_paper"] == [30_000.0, 27_000.0, 3_000.0]


def test_a_small_extra_venue_does_not_shrink_cex_dex_capacity() -> None:
    assert venue_capped_total([100.0, 100.0, 100.0, 100.0]) == pytest.approx(400.0)
    # The deepest venue is held at a quarter of the book; the others are filled to their depth.
    assert venue_capped_total([1_000.0, 100.0, 100.0, 100.0]) == pytest.approx(400.0)
    assert venue_capped_total([1_000.0, 100.0, 100.0, 100.0, 20.0]) == pytest.approx(320.0 / 0.75)
    # Fewer than four venues cannot meet a 25% share at all: their depth is the capacity.
    assert venue_capped_total([1_000_000.0, 75_000.0, 25_000.0]) == 1_100_000.0


def test_fund_mandate_card_matches_the_policy_file() -> None:
    root = Path(__file__).resolve().parents[1]
    doc = yaml.safe_load((root / "config" / "portfolios" / "autopilot.yaml").read_text(encoding="utf-8"))
    limits, params = doc["limits"], doc["allocator"]["params"]
    mandate = STRATEGY_REGISTRY.get("autopilot").mandate
    assert mandate is not None and mandate.venue_caps == (
        f"Yield Stack {params['core']['hyperevm_yield_stack']:.0%} · Tier-0 floor {params['reserve_floor']:.0%}"
        f" · XS total <={limits['xs_cap']:.0%} · Crisis CTA <={limits['cta_cap']:.0%}"
        f" · Single Sleeve <={params['max_sleeve_weight']:.0%}"
    )
