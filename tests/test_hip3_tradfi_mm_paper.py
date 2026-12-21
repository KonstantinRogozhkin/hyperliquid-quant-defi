"""Offline unit tests for the HIP-3 TradFi equity perps maker-only MM paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from hl_quant.apps.hip3_tradfi_mm import Hip3TradfiMmConfig, run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hip3_tradfi_mm.engine import classify_ny_session, compute_microprice_skew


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


def test_hip3_tradfi_mm_quotes_in_regular_session_and_skips_weekend(tmp_path: Path) -> None:
    reg_ms = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    snaps = [
        {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 140.0, "day_ntl_vlm": 5_000_000.0, "book": _book(139.9, 140.1, 12.0, 8.0)},
        {"symbol": "xyz:SP500", "dex": "xyz", "mark_px": 6000.0, "day_ntl_vlm": 8_000_000.0, "book": _book(5999.0, 6001.0, 20.0, 1.0)},  # toxic imb > 0.70
    ]
    cfg = Hip3TradfiMmConfig(starting_capital_usd=50_000.0)
    res = run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path / "mm", cfg=cfg, now_ms=reg_ms, market_snapshots=snaps)
    assert res["status"] == "ok"
    st = res["state"]
    assert st["ny_session"] == "US_REGULAR"
    assert "xyz:NVDA" in st["positions"]
    assert "xyz:SP500" not in st["positions"]  # skipped due to toxic imbalance
    assert st["cum_spread_pnl_usd"] > 0.0
    assert st["gross_leverage"] <= cfg.max_gross_leverage
    assert (tmp_path / "mm" / "state.json").is_file()
    assert (tmp_path / "mm" / "ticks.parquet").is_file()

    # Weekend tick skips new quoting
    wk_ms = int(datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    res_wk = run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path / "mm", cfg=cfg, now_ms=wk_ms, market_snapshots=snaps)
    assert res_wk["state"]["ny_session"] == "WEEKEND"
    assert res_wk["state"]["cum_spread_pnl_usd"] == st["cum_spread_pnl_usd"]


def test_hip3_tradfi_mm_uw_earnings_blackout_skips_and_flattens(tmp_path: Path) -> None:
    import json

    reg_ms = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    snaps = [
        {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 140.0, "day_ntl_vlm": 5_000_000.0, "book": _book(139.9, 140.1, 12.0, 8.0)},
        {"symbol": "xyz:MU", "dex": "xyz", "mark_px": 100.0, "day_ntl_vlm": 4_000_000.0, "book": _book(99.9, 100.1, 12.0, 8.0)},
    ]
    cfg = Hip3TradfiMmConfig(starting_capital_usd=50_000.0)
    d = tmp_path / "hl_hip3_tradfi_mm_paper"

    # Tick 1: opens NVDA and MU without blackout
    res1 = run_hip3_tradfi_mm_paper_tick(None, state_dir=d, cfg=cfg, now_ms=reg_ms, market_snapshots=snaps)
    assert "xyz:NVDA" in res1["state"]["positions"]
    assert "xyz:MU" in res1["state"]["positions"]
    costs_before = res1["state"]["cum_costs_usd"]

    # Tick 2: NVDA enters [-2d, +1d] earnings blackout -> flattened immediately & not quoted
    uw_snap = {
        "updated_at_ms": reg_ms + 600_000,
        "by_ticker": {"NVDA": {"earnings_dates": ["2026-12-17"]}},
    }
    res2 = run_hip3_tradfi_mm_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=reg_ms + 600_000,
        market_snapshots=snaps,
        uw_snapshot=uw_snap,
    )
    assert res2["state"]["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert "xyz:NVDA" not in res2["state"]["positions"]
    assert "xyz:MU" in res2["state"]["positions"]
    assert res2["state"]["cum_costs_usd"] > costs_before

    # Disk auto-discovery from state_dir.parent/hl_uw_feed/snapshot.json
    feed_dir = tmp_path / "hl_uw_feed"
    feed_dir.mkdir(parents=True, exist_ok=True)
    (feed_dir / "snapshot.json").write_text(json.dumps(uw_snap), encoding="utf-8")
    d_auto = tmp_path / "hl_hip3_tradfi_mm_paper_auto"
    res_auto = run_hip3_tradfi_mm_paper_tick(None, state_dir=d_auto, cfg=cfg, now_ms=reg_ms, market_snapshots=snaps)
    assert res_auto["state"]["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert "xyz:NVDA" not in res_auto["state"]["positions"]
    assert "xyz:MU" in res_auto["state"]["positions"]

    # Feature flag off bypasses guard
    cfg_off = Hip3TradfiMmConfig(starting_capital_usd=50_000.0, enable_uw_earnings_blackout=False)
    d_off = tmp_path / "hl_hip3_tradfi_mm_paper_off"
    res_off = run_hip3_tradfi_mm_paper_tick(
        None,
        state_dir=d_off,
        cfg=cfg_off,
        now_ms=reg_ms,
        market_snapshots=snaps,
        uw_snapshot=uw_snap,
    )
    assert res_off["state"]["uw_earnings_blackouts"] == []
    assert "xyz:NVDA" in res_off["state"]["positions"]
