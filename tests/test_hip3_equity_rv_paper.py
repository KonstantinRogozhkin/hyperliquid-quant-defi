"""Offline unit tests for the HIP-3 equity/RWA sector-neutral RV paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant.apps.hip3_equity_rv import (
    Hip3EquityRvConfig,
    compute_sector_neutral_targets,
    run_hip3_equity_rv_paper_tick,
)


def _make_sample_market() -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    ctx = {
        "xyz:NVDA": {"mark_px": 140.0, "oracle_px": 140.0, "funding_h": 0.00004, "funding_apr_pct": 35.0, "day_vol_usd": 100e6, "oi_usd": 200e6},
        "xyz:MU": {"mark_px": 800.0, "oracle_px": 800.0, "funding_h": -0.00003, "funding_apr_pct": -26.0, "day_vol_usd": 80e6, "oi_usd": 100e6},
        "xyz:SKHX": {"mark_px": 920.0, "oracle_px": 920.0, "funding_h": 0.000006, "funding_apr_pct": 5.5, "day_vol_usd": 90e6, "oi_usd": 120e6},
        "xyz:SOXL": {"mark_px": 45.0, "oracle_px": 45.0, "funding_h": 0.00002, "funding_apr_pct": 18.0, "day_vol_usd": 70e6, "oi_usd": 80e6},
        "xyz:AAPL": {"mark_px": 338.0, "oracle_px": 338.0, "funding_h": 0.00004, "funding_apr_pct": 36.0, "day_vol_usd": 50e6, "oi_usd": 80e6},
        "xyz:TSLA": {"mark_px": 393.0, "oracle_px": 393.0, "funding_h": -0.00002, "funding_apr_pct": -16.0, "day_vol_usd": 30e6, "oi_usd": 40e6},
        "xyz:GOOGL": {"mark_px": 283.0, "oracle_px": 283.0, "funding_h": 0.000006, "funding_apr_pct": 5.5, "day_vol_usd": 60e6, "oi_usd": 150e6},
        "xyz:META": {"mark_px": 712.0, "oracle_px": 712.0, "funding_h": 0.000007, "funding_apr_pct": 6.0, "day_vol_usd": 25e6, "oi_usd": 35e6},
    }
    closes: dict[str, list[float]] = {
        "xyz:NVDA": [130.0] * 50 + [130.0 + i * 0.4 for i in range(26)],  # strong rally -> short
        "xyz:MU": [840.0] * 50 + [840.0 - i * 1.6 for i in range(26)],    # sharp drop -> long
        "xyz:SKHX": [920.0] * 76,
        "xyz:SOXL": [45.0] * 76,
        "xyz:AAPL": [320.0] * 50 + [320.0 + i * 0.72 for i in range(26)],  # rally + high funding -> short
        "xyz:TSLA": [410.0] * 50 + [410.0 - i * 0.68 for i in range(26)],  # drop + neg funding -> long
        "xyz:GOOGL": [283.0] * 76,
        "xyz:META": [712.0] * 76,
    }
    return ctx, closes


def test_sector_neutral_targets_signal_direction_and_neutrality() -> None:
    ctx, closes = _make_sample_market()
    cfg = Hip3EquityRvConfig(target_gross_leverage=1.2, max_single_weight=0.25)
    weights, meta = compute_sector_neutral_targets(ctx, closes, cfg)
    assert meta["active_clusters"] == 2
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)
    assert max(abs(v) for v in weights.values()) <= 0.25 + 1e-6
    assert 0.9 <= sum(abs(v) for v in weights.values()) <= 1.2 + 1e-4
    # Rallied + high-funding names are shorted; sold-off + negative-funding names are bought
    assert weights["xyz:NVDA"] < 0.0
    assert weights["xyz:MU"] > 0.0
    assert weights["xyz:AAPL"] < 0.0
    assert weights["xyz:TSLA"] > 0.0


def test_hip3_equity_rv_tick_idempotency_and_persistence(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ctx, closes = _make_sample_market()
    cfg = Hip3EquityRvConfig(starting_capital_usd=50_000.0)
    d = tmp_path / "eqrv"
    res = run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, market_ctx=ctx, closes_by_sym=closes)
    assert res["status"] == "ok"
    st = res["state"]
    assert len(st["positions"]) >= 4
    assert all("coin" in p and "net_pnl_usd" in p for p in st["positions"])
    assert (d / "state.json").is_file()
    assert (d / "ticks.parquet").is_file()

    dup = run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 60_000, market_ctx=ctx, closes_by_sym=closes)
    assert dup["status"] == "duplicate_tick_skipped"


def test_hip3_equity_rv_accrues_pnl_and_triggers_dd_stop(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ctx, closes = _make_sample_market()
    cfg = Hip3EquityRvConfig(starting_capital_usd=50_000.0, max_dd_stop_pct=5.0)
    d = tmp_path / "eqrv_dd"
    run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, market_ctx=ctx, closes_by_sym=closes)

    # Adverse shock against our positions (short NVDA rallies +40%, long MU drops -40%)
    shock_ctx = {k: dict(v) for k, v in ctx.items()}
    shock_ctx["xyz:NVDA"]["mark_px"] = 196.0
    shock_ctx["xyz:MU"]["mark_px"] = 480.0
    shock_ctx["xyz:AAPL"]["mark_px"] = 470.0
    shock_ctx["xyz:TSLA"]["mark_px"] = 235.0
    res2 = run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, market_ctx=shock_ctx, closes_by_sym=closes)
    assert res2["state"]["dd_stop_halted"] is True
    assert res2["state"]["positions"] == []


def test_hip3_equity_rv_uw_earnings_blackout_targets_and_mid_rebalance_flatten(tmp_path: Path) -> None:
    import json

    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ctx, closes = _make_sample_market()
    cfg = Hip3EquityRvConfig(starting_capital_usd=50_000.0, rebalance_interval_hours=6.0, rebalance_deadband_weight=0.50)

    # 1. Target computation excludes blacked-out symbol and remains neutral
    weights, meta = compute_sector_neutral_targets(ctx, closes, cfg, blackout_symbols={"xyz:NVDA"})
    assert "xyz:NVDA" not in weights
    assert meta["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)

    # 2. Mid-rebalance tick (t0 + 1h < 6h) immediately flattens NVDA despite large deadband
    d = tmp_path / "hl_hip3_equity_rv_paper"
    res1 = run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, market_ctx=ctx, closes_by_sym=closes)
    assert any(p["coin"] == "xyz:NVDA" for p in res1["state"]["positions"])

    uw_snap = {
        "updated_at_ms": t0 + 3_600_000,
        "by_ticker": {"NVDA": {"earnings_dates": ["2026-12-19"]}},  # +1d, inside [-2d, +1d]
    }
    res2 = run_hip3_equity_rv_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        market_ctx=ctx,
        closes_by_sym=closes,
        uw_snapshot=uw_snap,
    )
    assert res2["state"]["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert all(p["coin"] != "xyz:NVDA" for p in res2["state"]["positions"])

    # 3. Disk auto-discovery from state_dir.parent/hl_uw_feed/snapshot.json
    feed_dir = tmp_path / "hl_uw_feed"
    feed_dir.mkdir(parents=True, exist_ok=True)
    (feed_dir / "snapshot.json").write_text(json.dumps(uw_snap), encoding="utf-8")
    d_auto = tmp_path / "hl_hip3_equity_rv_paper_auto"
    res_auto = run_hip3_equity_rv_paper_tick(None, state_dir=d_auto, cfg=cfg, now_ms=t0, market_ctx=ctx, closes_by_sym=closes)
    assert res_auto["state"]["uw_earnings_blackouts"] == ["xyz:NVDA"]
    assert all(p["coin"] != "xyz:NVDA" for p in res_auto["state"]["positions"])

    # 4. Feature flag off bypasses guard
    cfg_off = Hip3EquityRvConfig(starting_capital_usd=50_000.0, enable_uw_earnings_blackout=False)
    d_off = tmp_path / "hl_hip3_equity_rv_paper_off"
    res_off = run_hip3_equity_rv_paper_tick(
        None,
        state_dir=d_off,
        cfg=cfg_off,
        now_ms=t0,
        market_ctx=ctx,
        closes_by_sym=closes,
        uw_snapshot=uw_snap,
    )
    assert res_off["state"]["uw_earnings_blackouts"] == []
    assert any(p["coin"] == "xyz:NVDA" for p in res_off["state"]["positions"])
