from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.hl_boros_fixed_funding import BorosActiveMarket, BorosScannerSnapshot
from hl_quant.hl_boros_paper import (
    BorosPaperConfig,
    compute_implied_apr_mtm_usd,
    run_boros_paper_tick,
)

SUMMARY_KEYS = {
    "equity_usd",
    "starting_capital_usd",
    "return_pct",
    "net_pnl_usd",
    "funding_pnl_usd",
    "costs_usd",
    "open_positions",
    "leverage",
    "max_dd_pct",
    "current_dd_pct",
    "share_price",
    "nav_guard_active",
}


def _make_market(
    *,
    market_id: int,
    symbol: str,
    underlying: str,
    days_to_maturity: float = 30.0,
    best_bid: float | None = 12.0,
    best_ask: float | None = 14.0,
    floating: float = 13.0,
    mark: float = 13.0,
    is_actionable: bool = True,
) -> BorosActiveMarket:
    return BorosActiveMarket(
        market_id=market_id,
        name=f"Hyperliquid {underlying}",
        symbol=symbol,
        underlying=underlying,
        is_spread_market=False,
        is_hyperliquid=True,
        maturity_ts=1_800_000_000,
        days_to_maturity=days_to_maturity,
        mark_apr_pct=mark,
        mid_apr_pct=mark,
        best_bid_apr_pct=best_bid,
        best_ask_apr_pct=best_ask,
        floating_apr_pct=floating,
        boros_bid_ask_apr_pct=(best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None,
        maturity_spread_cost_bps=None,
        fixed_minus_float_bid_pct=(best_bid - floating) if best_bid is not None else None,
        float_minus_fixed_ask_pct=(floating - best_ask) if best_ask is not None else None,
        notional_oi=500_000.0,
        volume_24h=100_000.0,
        recommended_action="test",
        is_actionable=is_actionable,
        collateral_symbol="USDT0",
    )


def test_long_and_short_yu_entries_and_gating(tmp_path: Path) -> None:
    snap = BorosScannerSnapshot(
        observed_at_ms=1_700_000_000_000,
        total_markets_scanned=5,
        active_markets_count=5,
        hl_and_spread_count=5,
        markets=[
            # Long YU: HYPE discount (pay 7.9% fixed ask, receive 29.2% floating)
            _make_market(market_id=1, symbol="HL-HYPE", underlying="HYPE", best_bid=6.0, best_ask=7.9, floating=29.2, mark=7.9),
            # Long YU: BRENTOIL negative ask (-37.44% fixed ask vs -10.0% floating)
            _make_market(market_id=2, symbol="HL-BRENTOIL", underlying="BRENTOIL", best_bid=-40.0, best_ask=-37.44, floating=-10.0, mark=-37.44),
            # Short YU: BTC (receive 28.0% fixed bid, pay 10.0% floating)
            _make_market(market_id=3, symbol="HL-BTC", underlying="BTC", best_bid=28.0, best_ask=30.0, floating=10.0, mark=28.0),
            # Rejected: days_to_maturity < 7
            _make_market(market_id=4, symbol="HL-ETH-EXP", underlying="ETH", days_to_maturity=5.0, best_bid=35.0, best_ask=36.0, floating=10.0),
            # Rejected: is_actionable=False
            _make_market(market_id=5, symbol="HL-ILLIQ", underlying="SOL", is_actionable=False, best_bid=40.0, best_ask=41.0, floating=5.0),
        ],
    )
    state_dir = tmp_path / "hl_boros_paper"
    res = run_boros_paper_tick(state_dir=state_dir, now_ms=1_700_000_000_000, snapshot=snap)

    assert res["status"] == "ok"
    assert SUMMARY_KEYS.issubset(res["summary"].keys())
    positions = res["state"]["positions"]
    assert set(positions.keys()) == {"1", "2", "3"}
    assert positions["1"]["side"] == "long_yu"
    assert positions["2"]["side"] == "long_yu"
    assert positions["3"]["side"] == "short_yu"
    assert res["state"]["collateral_used_usd"] == pytest.approx(3 * 5_000.0 * 0.25)
    assert (state_dir / "state.json").is_file()
    assert (state_dir / "ticks.parquet").is_file()
    assert (state_dir / "trades.parquet").is_file()


def test_implied_apr_mtm_decays_to_zero_at_maturity(tmp_path: Path) -> None:
    assert compute_implied_apr_mtm_usd("long_yu", 10.0, 20.0, 36.5, 10_000.0) == pytest.approx(100.0)
    assert compute_implied_apr_mtm_usd("long_yu", 10.0, 20.0, 0.0, 10_000.0) == 0.0

    state_dir = tmp_path / "hl_boros_paper"
    t0 = 1_700_000_000_000
    snap0 = {
        "observed_at_ms": t0,
        "markets": [
            _make_market(market_id=10, symbol="HL-HYPE", underlying="HYPE", days_to_maturity=30.0, best_bid=6.0, best_ask=7.9, floating=29.2, mark=7.9).to_dict(),
        ],
    }
    res0 = run_boros_paper_tick(state_dir=state_dir, now_ms=t0, snapshot=snap0)
    assert res0["state"]["positions"]["10"]["mtm_value_usd"] == 0.0

    # At maturity (days_to_maturity=0.0), MTM is 0.0 and position settles cleanly
    t1 = t0 + 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "markets": [
            _make_market(market_id=10, symbol="HL-HYPE", underlying="HYPE", days_to_maturity=0.0, best_bid=6.0, best_ask=7.9, floating=29.2, mark=20.0).to_dict(),
        ],
    }
    res1 = run_boros_paper_tick(state_dir=state_dir, now_ms=t1, snapshot=snap1)
    assert res1["state"]["positions"] == {}
    assert res1["summary"]["funding_pnl_usd"] > 0.0
    assert res1["trades"][-1]["reason"] == "maturity_settlement"
    horizon = res0["trades"][0]["min_payback_hours_at_entry"]
    assert horizon > 0 and res1["trades"][-1]["min_payback_hours_at_entry"] == horizon


def test_idempotent_clock_and_disk_snapshot_loading(tmp_path: Path) -> None:
    boros_dir = tmp_path / "hl_boros"
    boros_dir.mkdir(parents=True)
    t0 = 1_700_000_000_000
    snap = {
        "observed_at_ms": t0,
        "markets": [
            _make_market(market_id=7, symbol="HL-BTC", underlying="BTC", best_bid=25.0, best_ask=26.0, floating=8.0, mark=25.0).to_dict(),
        ],
    }
    (boros_dir / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")

    state_dir = tmp_path / "hl_boros_paper"
    res0 = run_boros_paper_tick(state_dir=state_dir, now_ms=t0)
    assert res0["status"] == "ok"
    assert len(res0["state"]["positions"]) == 1

    # Same hour -> duplicate_hour_skipped, ticks.parquet stays 1 row
    res_dup = run_boros_paper_tick(state_dir=state_dir, now_ms=t0 + 60_000)
    assert res_dup["status"] == "duplicate_hour_skipped"
    assert len(pd.read_parquet(state_dir / "ticks.parquet")) == 1


def test_bounded_nav_sanity_guard(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_boros_paper"
    cfg = BorosPaperConfig(starting_capital_usd=10_000.0, slot_notional_usd=5_000.0, max_tick_nav_jump_pct=5.0)
    t0 = 1_700_000_000_000
    snap0 = {
        "observed_at_ms": t0,
        "markets": [
            _make_market(market_id=1, symbol="HL-HYPE", underlying="HYPE", days_to_maturity=365.0, best_bid=6.0, best_ask=8.0, floating=28.0, mark=8.0).to_dict(),
        ],
    }
    run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, snapshot=snap0)

    # Anomalous +300% mark APR spike -> +150% NAV jump -> clamped on first tick
    t1 = t0 + 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "markets": [
            _make_market(market_id=1, symbol="HL-HYPE", underlying="HYPE", days_to_maturity=364.9, best_bid=6.0, best_ask=8.0, floating=28.0, mark=308.0).to_dict(),
        ],
    }
    res1 = run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, snapshot=snap1)
    assert res1["tick"]["nav_guard_triggered"] is True
    assert res1["summary"]["nav_guard_active"] is True
    assert res1["tick"]["tick_mtm_usd"] == 0.0

    # Same jump persists >= 1h later -> accepted as genuine
    t2 = t1 + 3_600_000
    res2 = run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t2, snapshot=snap1)
    assert res2["tick"]["nav_guard_triggered"] is False
    assert res2["summary"]["nav_guard_active"] is False
    assert res2["tick"]["tick_mtm_usd"] > 0.0


def test_metrics_emits_boros_and_micro_alpha_from_persisted_state() -> None:
    from hl_quant.metrics import render_prometheus_metrics

    overview = {
        "boros_paper": {
            "equity_usd": 50_125.0,
            "starting_capital_usd": 50_000.0,
            "cum_funding_usd": 150.0,
            "cum_costs_usd": 25.0,
            "positions": {"1": {"notional_usd": 5_000.0}},
            "gross_leverage": 0.1,
        },
        "micro_alpha_paper": {
            "summary": {
                "equity_usd": 50_050.0,
                "starting_capital_usd": 50_000.0,
                "return_pct": 0.1,
                "net_pnl_usd": 50.0,
                "funding_pnl_usd": 60.0,
                "costs_usd": 10.0,
                "open_positions": 1,
                "leverage": 0.08,
                "max_dd_pct": 0.02,
                "current_dd_pct": 0.0,
                "share_price": 1.001,
            }
        },
    }
    txt = render_prometheus_metrics(overview)
    assert 'hl_strategy_equity_usd{strategy="boros_paper",category="Rates",mode="paper"} 50125' in txt
    assert 'hl_strategy_equity_usd{strategy="micro_alpha_paper",category="MicroAlpha",mode="paper"} 50050' in txt


def test_fetch_boros_collateral_assets_skips_retry_on_404_and_retries_503(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from hl_quant import hl_boros_fixed_funding as boros

    sleeps: list[float] = []
    monkeypatch.setattr(boros.time, "sleep", lambda s: sleeps.append(float(s)))

    calls_404 = 0

    def handler_404(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_404
        calls_404 += 1
        return httpx.Response(404, json={"error": "not found"})

    with httpx.Client(transport=httpx.MockTransport(handler_404)) as c404:
        assert boros.fetch_boros_collateral_assets(c404) == {}
    assert calls_404 == 1
    assert sleeps == []

    calls_503 = 0

    def handler_503(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_503
        calls_503 += 1
        if calls_503 == 1:
            return httpx.Response(503, text="retryable")
        return httpx.Response(200, json={"results": [{"tokenId": 3, "symbol": "USDT0", "usdPrice": 1.0}]})

    with httpx.Client(transport=httpx.MockTransport(handler_503)) as c503:
        assets = boros.fetch_boros_collateral_assets(c503)
    assert calls_503 == 2
    assert sleeps == [0.2]
    assert assets[3] == ("USDT0", 1.0)


def test_market_margin_recycling_requires_fresh_floor_before_releasing_cash(tmp_path: Path) -> None:
    cfg = BorosPaperConfig(
        use_market_margin_ratio=True, enable_ttm_margin_recycling=True,
        idle_cash_lending_apr_pct=7.34, slot_notional_usd=25_000,
    )
    start = 1_790_000_000_000
    market = _make_market(
        market_id=1, symbol="HL-ETH", underlying="ETH", best_bid=28, best_ask=30, floating=10, mark=28,
    ).to_dict()

    def tick(hour: int, ratio: float | None, *, observed_hour: int | None = None) -> dict:
        now = start + hour * 3_600_000
        row = dict(market, days_to_maturity=30 if not hour else 10, safe_margin_ratio=ratio)
        snap = {"observed_at_ms": now if observed_hour is None else start + observed_hour * 3_600_000, "markets": [row]}
        return run_boros_paper_tick(state_dir=tmp_path, now_ms=now, cfg=cfg, snapshot=snap)["state"]

    def check(state: dict, expected: float) -> None:
        position = state["positions"]["1"]
        assert position["margin_locked_usd"] == position["collateral_posted_usd"] == expected
        assert state["collateral_used_usd"] == expected
        available = state["equity_usd"] - expected - state["margin_buffer_usd"]
        assert state["swept_treasury_usd"] == pytest.approx(available, abs=0.0002)

    check(tick(0, 0.025), 625)
    check(tick(1, 0.025), 625)
    check(tick(2, 0.06), 1500)
    check(tick(3, 0.025, observed_hour=2), 1500)
    check(tick(4, None), 1500)
    check(tick(5, 0.04), 1000)
    check(tick(6, 0.012), 625)
