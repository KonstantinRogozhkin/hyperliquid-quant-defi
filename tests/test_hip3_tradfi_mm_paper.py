"""Offline unit tests for the HIP-3 TradFi equity perps maker-only MM paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.apps.hip3_tradfi_mm import Hip3TradfiMmConfig, run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hip3_tradfi_mm.engine import classify_ny_session, compute_microprice_skew
from hl_quant.apps.hip3_tradfi_mm.quotes import fetch_traded_range


def _book(bid: float, ask: float, b_sz: float = 10.0, a_sz: float = 10.0) -> dict:
    return {
        "levels": [
            [{"px": str(bid), "sz": str(b_sz)}],
            [{"px": str(ask), "sz": str(a_sz)}],
        ]
    }


def test_ny_session_classification() -> None:
    # Wednesday 2026-12-16 15:00 UTC = 10:00 ET (US_REGULAR)
    reg_ms = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert classify_ny_session(reg_ms) == "US_REGULAR"
    # Saturday 2026-12-19 15:00 UTC (WEEKEND)
    wk_ms = int(datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert classify_ny_session(wk_ms) == "WEEKEND"


def test_microprice_skew_computation() -> None:
    mid, spread_bps, imb = compute_microprice_skew(_book(100.0, 100.2, 15.0, 5.0))
    assert mid == 100.1
    assert spread_bps > 19.0
    assert imb == 0.5


REG_MS = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Wednesday 10:00 ET
STEP_MS = 600_000
NVDA = {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 140.0, "day_ntl_vlm": 5e6, "book": _book(139.9, 140.1, 12.0, 8.0)}
MU = {"symbol": "xyz:MU", "dex": "xyz", "mark_px": 100.0, "day_ntl_vlm": 4e6, "book": _book(99.9, 100.1, 12.0, 8.0)}
SP500 = {"symbol": "xyz:SP500", "dex": "xyz", "mark_px": 6000.0, "day_ntl_vlm": 8e6, "book": _book(5999.0, 6001.0, 20.0, 1.0)}


def _swept(*snaps: dict) -> list[dict]:
    """The same markets after prices went 1% beyond the mark on both sides."""
    return [{**s, "traded_range": (s["mark_px"] * 0.99, s["mark_px"] * 1.01)} for s in snaps]


def _tick(state_dir: Path, snaps: list[dict], *, step: int = 0, cfg: Hip3TradfiMmConfig | None = None, **kwargs: Any) -> dict:
    return run_hip3_tradfi_mm_paper_tick(
        None, state_dir=state_dir, cfg=cfg or Hip3TradfiMmConfig(), now_ms=REG_MS + step * STEP_MS, market_snapshots=snaps, **kwargs
    )["state"]


def test_quote_is_placed_first_and_filled_only_when_traded_through(tmp_path: Path) -> None:
    placed = _tick(tmp_path, [NVDA, SP500])
    assert placed["ny_session"] == "US_REGULAR"
    assert placed["positions"] == {} and placed["cum_spread_pnl_usd"] == 0.0 and placed["cum_costs_usd"] == 0.0
    assert set(placed["resting_quotes"]) == {"xyz:NVDA"}  # SP500 is skipped: its book is one-sided
    quote = placed["resting_quotes"]["xyz:NVDA"]
    assert quote["qty"] > 0 and quote["limit_px"] < 140.0

    # Traded down exactly to the limit: the place in the queue is unknown, so there is no fill.
    touched = _tick(tmp_path, [{**NVDA, "traded_range": (quote["limit_px"], 141.0)}], step=1)
    assert touched["positions"] == {} and touched["quotes_filled_count"] == 0

    filled = _tick(tmp_path, _swept(NVDA), step=2)
    assert filled["positions"]["xyz:NVDA"]["qty"] == quote["qty"]
    assert filled["quotes_filled_count"] == 1 and filled["quotes_placed_count"] == 3
    assert filled["cum_spread_pnl_usd"] > 0.0 and filled["cum_costs_usd"] > 0.0
    assert (tmp_path / "state.json").is_file() and (tmp_path / "ticks.parquet").is_file()


def test_unknown_traded_range_cancels_the_quote(tmp_path: Path) -> None:
    _tick(tmp_path, [NVDA])
    state = _tick(tmp_path, [NVDA], step=1)
    assert state["positions"] == {} and state["quotes_unverified_count"] == 1


def test_a_fill_in_a_falling_market_books_the_adverse_move(tmp_path: Path) -> None:
    """The old model paid itself a fixed edge per quote; now a fill followed by a fall is a loss."""
    quote = _tick(tmp_path, [NVDA])["resting_quotes"]["xyz:NVDA"]
    fallen = {**NVDA, "mark_px": 138.0, "book": _book(137.9, 138.1, 8.0, 8.0), "traded_range": (137.5, 140.0)}
    state = _tick(tmp_path, [fallen], step=1)
    assert state["cum_spread_pnl_usd"] == pytest.approx(quote["qty"] * (quote["ref_px"] - quote["limit_px"]), abs=1e-3)
    assert state["cum_inventory_pnl_usd"] == pytest.approx(quote["qty"] * (138.0 - quote["ref_px"]), abs=1e-3)
    trading = state["cum_spread_pnl_usd"] + state["cum_inventory_pnl_usd"] - state["cum_costs_usd"]
    assert trading < 0.0
    assert state["equity_usd"] == pytest.approx(50_000.0 + trading + state["cum_idle_yield_usd"], abs=1e-3)


def test_weekend_fills_the_last_quote_then_flattens_as_a_taker(tmp_path: Path) -> None:
    _tick(tmp_path, [NVDA])
    wk_ms = int(datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = Hip3TradfiMmConfig()
    state = run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path, cfg=cfg, now_ms=wk_ms, market_snapshots=_swept(NVDA))["state"]
    assert state["ny_session"] == "WEEKEND"
    assert state["positions"] == {} and state["resting_quotes"] == {}
    notional = abs(state["cum_costs_usd"]) / ((cfg.maker_fee_bps + cfg.taker_fee_bps) / 1e4)
    assert notional == pytest.approx(100.0, rel=0.01)  # 0.2 imbalance * $500


def test_markets_without_growth_mode_pay_the_standard_fee() -> None:
    cfg = Hip3TradfiMmConfig()
    assert (cfg.fee_bps("xyz:NVDA", maker=True), cfg.fee_bps("xyz:NVDA", maker=False)) == pytest.approx((0.3, 0.9))
    assert (cfg.fee_bps("xyz:GOLD", maker=True), cfg.fee_bps("xyz:GOLD", maker=False)) == pytest.approx((3.0, 9.0))


def test_traded_range_ignores_candles_that_opened_before_the_quote() -> None:
    bars = [
        {"t": 60_000, "l": "90", "h": "110", "n": 5},  # before the quote
        {"t": 120_000, "l": "99", "h": "101", "n": 3},
        {"t": 180_000, "l": "50", "h": "150", "n": 0},  # no trades
    ]
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=bars)))
    assert fetch_traded_range(client, "https://hl.test/info", "xyz:MU", since_ms=61_000, now_ms=240_000) == (99.0, 101.0)
    broken = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429)))
    assert fetch_traded_range(broken, "https://hl.test/info", "xyz:MU", since_ms=0, now_ms=240_000) is None


def test_hip3_tradfi_mm_uw_earnings_blackout_skips_and_flattens(tmp_path: Path) -> None:
    d = tmp_path / "hl_hip3_tradfi_mm_paper"
    _tick(d, [NVDA, MU])
    held = _tick(d, _swept(NVDA, MU), step=1)
    assert set(held["positions"]) == {"xyz:NVDA", "xyz:MU"}

    # NVDA enters the [-2d, +1d] earnings blackout: flattened at once and not quoted.
    uw_snap = {"updated_at_ms": REG_MS + 2 * STEP_MS, "by_ticker": {"NVDA": {"earnings_dates": ["2026-12-17"]}}}
    out = _tick(d, [NVDA, MU], step=2, uw_snapshot=uw_snap)
    assert out["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert set(out["positions"]) == {"xyz:MU"} and set(out["resting_quotes"]) == {"xyz:MU"}
    assert out["cum_costs_usd"] > held["cum_costs_usd"]

    # Disk auto-discovery from state_dir.parent/hl_uw_feed/snapshot.json
    feed_dir = tmp_path / "hl_uw_feed"
    feed_dir.mkdir(parents=True, exist_ok=True)
    (feed_dir / "snapshot.json").write_text(json.dumps(uw_snap), encoding="utf-8")
    auto = _tick(tmp_path / "hl_hip3_tradfi_mm_paper_auto", [NVDA, MU])
    assert auto["uw_earnings_blackouts"] == ["xyz:NVDA"] and set(auto["resting_quotes"]) == {"xyz:MU"}

    # Feature flag off bypasses guard
    off = _tick(tmp_path / "off", [NVDA, MU], cfg=Hip3TradfiMmConfig(enable_uw_earnings_blackout=False), uw_snapshot=uw_snap)
    assert off["uw_earnings_blackouts"] == [] and "xyz:NVDA" in off["resting_quotes"]
