"""History replay of an XS book: runs the live engine, sees no future bars, stops at the requested hour."""

from __future__ import annotations

import math

import pytest

from hl_quant.apps.xsec.history_replay import HOUR_MS, WARMUP_HOURS, coin_history, replay_book, summarize
from hl_quant.hl_xs_clv_pressure_paper import default_xs_clv_pressure_config

T0 = 1_780_000_000_000 // (24 * HOUR_MS) * (24 * HOUR_MS)
COINS = ("BTC", "ETH", "SOL", "HYPE", "XRP", "NEAR", "ZEC", "ENA", "WLD", "UNI", "AAVE", "DOGE")
STEPS = 30


def _history(shock_from: int | None = None) -> dict:
    out = {}
    for k, coin in enumerate(COINS):
        bars, funding = [], []
        for i in range(WARMUP_HOURS + STEPS):
            px = 100.0 * (k + 1) * math.exp(0.02 * math.sin(i / (7 + k)) + 0.0001 * (k - 5) * i)
            if shock_from is not None and i >= shock_from:
                px *= 1.0 + 0.03 * (k % 3 - 1)
            t = T0 + i * HOUR_MS
            # Coins close at different places inside their bars, otherwise CLV has nothing to rank.
            up = 0.002 + 0.004 * ((k * 5) % 12) / 12
            bars.append([t, px * (1 + up), px * (0.992 + up), px, 3e6 / px])
            funding.append([t + HOUR_MS, 1e-5 * (k - 5)])
        out[coin] = coin_history(bars, funding, 50e6)
    return out


@pytest.fixture(scope="module")
def cfg():
    return default_xs_clv_pressure_config()


def test_replay_trades_and_stops_at_end(cfg) -> None:
    end_ms = T0 + (WARMUP_HOURS + STEPS) * HOUR_MS
    res = replay_book(cfg, _history(), end_ms=end_ms)
    assert res["return_pct"][0] == 0.0
    assert len(res["dates"]) == len(res["return_pct"]) >= 2
    assert res["costs_usd"] > 0.0, "the book never traded"
    assert replay_book(cfg, _history(), end_ms=T0 + WARMUP_HOURS * HOUR_MS)["dates"] == []


def test_replay_does_not_see_the_future(cfg) -> None:
    cut = WARMUP_HOURS + 10
    end_ms = T0 + cut * HOUR_MS
    seen = replay_book(cfg, _history(), end_ms=end_ms)
    assert seen["costs_usd"] > 0.0
    assert seen == replay_book(cfg, _history(shock_from=cut), end_ms=end_ms)


def test_summary_anchors_the_day_before_and_measures_drawdown() -> None:
    out = summarize({"2026-07-01": 50_500.0, "2026-07-02": 49_490.0}, 50_000.0, {"cum_costs_usd": 12.345})
    assert out["dates"] == ["2026-06-30", "2026-07-01", "2026-07-02"]
    assert 0.0 < out["return_pct"][1] < 1.0, "fees must lower the net return"
    assert out["max_drawdown_pct"] == pytest.approx(2.0, abs=0.05)
    assert out["costs_usd"] == pytest.approx(12.345, abs=0.01)


def test_summary_reports_when_the_drawdown_limit_stopped_the_book() -> None:
    moving = {f"2026-07-{d:02d}": 50_000.0 - 100.0 * d for d in range(1, 11)}
    assert summarize(moving, 50_000.0, {})["stopped_on"] is None
    flat = {f"2026-07-{d:02d}": 49_000.0 for d in range(11, 21)}
    assert summarize(moving | {k: 49_000.0 for k in flat}, 50_000.0, {})["stopped_on"] == "2026-07-11"
