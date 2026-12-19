"""Focused regression tests for PR-D orthogonal sleeve v2 upgrades."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from hl_quant.apps.hip3_equity_rv import Hip3EquityRvConfig, compute_sector_neutral_targets
from hl_quant.apps.hip3_equity_rv.config import DEFAULT_CLUSTERS
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp.pricing import OptionQuote


def test_hip3_equity_rv_drops_soxl_and_guards_earnings_gap() -> None:
    assert "xyz:SOXL" not in DEFAULT_CLUSTERS["semis"]
    assert "indices" in DEFAULT_CLUSTERS and "commodities" in DEFAULT_CLUSTERS
    ctx = {
        "xyz:NVDA": {"mark_px": 150.0, "oracle_px": 150.0, "funding_apr_pct": 10.0, "day_vol_usd": 10e6},
        "xyz:MU": {"mark_px": 100.0, "oracle_px": 100.0, "funding_apr_pct": 5.0, "day_vol_usd": 10e6},
        "xyz:AMD": {"mark_px": 160.0, "oracle_px": 160.0, "funding_apr_pct": 12.0, "day_vol_usd": 10e6},
        "xyz:INTC": {"mark_px": 30.0, "oracle_px": 30.0, "funding_apr_pct": 0.0, "day_vol_usd": 10e6},
    }
    closes = {
        "xyz:NVDA": [100.0] * 25 + [125.0],  # +25% 24h earnings gap -> MUST be skipped
        "xyz:MU": [100.0 + i * 0.1 for i in range(26)],
        "xyz:AMD": [160.0 - i * 0.1 for i in range(26)],
        "xyz:INTC": [30.0 + i * 0.02 for i in range(26)],
    }
    weights, _ = compute_sector_neutral_targets(ctx, closes, Hip3EquityRvConfig())
    assert "xyz:NVDA" not in weights
    assert set(weights).issubset({"xyz:MU", "xyz:AMD", "xyz:INTC"})


def test_options_vrp_skew_harvest_and_55pct_credit_tp(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    exp = t0 + 3 * 86_400_000
    spot = 50_000.0
    # Neutral VRP (IV 40 vs RV ~40), but extreme put skew RR25 = 50 - 38 = +12 vol pts
    chain = [
        OptionQuote("BTC-22DEC26-50000-C", "BTC", exp, 50_000.0, "C", spot, 40.0, 900.0, 880.0, 920.0, 50.0, 3.0, 0.50),
        OptionQuote("BTC-22DEC26-50000-P", "BTC", exp, 50_000.0, "P", spot, 40.0, 900.0, 880.0, 920.0, 50.0, 3.0, -0.50),
        OptionQuote("BTC-22DEC26-52000-C", "BTC", exp, 52_000.0, "C", spot, 38.0, 350.0, 340.0, 360.0, 50.0, 3.0, 0.25),
        OptionQuote("BTC-22DEC26-48000-P", "BTC", exp, 48_000.0, "P", spot, 50.0, 500.0, 490.0, 510.0, 50.0, 3.0, -0.25),
        OptionQuote("BTC-22DEC26-45000-P", "BTC", exp, 45_000.0, "P", spot, 52.0, 100.0, 90.0, 110.0, 50.0, 3.0, -0.05),
    ]
    closes = [spot * (1.0 + (0.0022 if i % 2 == 0 else -0.0022)) for i in range(40)]
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0)
    d = tmp_path / "vrp_skew"
    r1 = run_options_vrp_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, chains_by_coin={"BTC": chain}, closes_by_coin={"BTC": closes})
    snap = r1["state"]["vrp_snapshot"]["BTC"]
    assert snap["skew_gate_ok"] is True
    assert snap["active_regime"] == "skew_harvest"
    assert len(r1["state"]["positions"]) == 2

    # Decay short put to 100 vs entry 490 (credit drops well below 45% of initial 380) -> TP fires
    decayed = [
        OptionQuote("BTC-22DEC26-48000-P", "BTC", exp, 48_000.0, "P", spot, 30.0, 100.0, 95.0, 105.0, 50.0, 2.5, -0.10),
        OptionQuote("BTC-22DEC26-45000-P", "BTC", exp, 45_000.0, "P", spot, 30.0, 10.0, 5.0, 15.0, 50.0, 2.5, -0.01),
    ]
    r2 = run_options_vrp_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, chains_by_coin={"BTC": decayed}, closes_by_coin={"BTC": closes})
    assert r2["state"]["positions"] == []
    assert r2["state"]["closed_condors_count"] >= 1
