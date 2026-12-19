"""Offline unit tests for the Hyperliquid positioning crowding-fade paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant.apps.crowding_fade import (
    CrowdingFadeConfig,
    compute_crowding_fade_targets,
    run_crowding_fade_paper_tick,
)


def _sample_universe() -> dict[str, dict[str, float]]:
    return {
        "BTC": {"mark_px": 60_000.0, "oracle_px": 60_000.0, "prev_day_px": 60_000.0, "funding_h": 0.00001, "funding_apr_pct": 8.8, "day_vol_usd": 1_000e6, "oi_usd": 800e6},
        "ETH": {"mark_px": 3_000.0, "oracle_px": 3_000.0, "prev_day_px": 3_000.0, "funding_h": 0.00001, "funding_apr_pct": 8.8, "day_vol_usd": 600e6, "oi_usd": 400e6},
        "DOGE": {"mark_px": 0.28, "oracle_px": 0.275, "prev_day_px": 0.22, "funding_h": 0.00012, "funding_apr_pct": 105.0, "day_vol_usd": 300e6, "oi_usd": 900e6},
        "ARB": {"mark_px": 0.72, "oracle_px": 0.73, "prev_day_px": 0.85, "funding_h": -0.00008, "funding_apr_pct": -70.0, "day_vol_usd": 200e6, "oi_usd": 100e6},
    }


def test_crowding_fade_targets_fades_overcrowded_tails_dollar_neutral() -> None:
    cfg = CrowdingFadeConfig(target_gross_leverage=1.0, max_single_weight=0.40)
    weights, scores, meta = compute_crowding_fade_targets(_sample_universe(), {}, cfg)
    assert meta["universe_count"] == 4
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)
    assert scores["DOGE"] > scores["ARB"]
    assert weights["DOGE"] < 0.0  # short overcrowded DOGE
    assert weights["ARB"] > 0.0   # long washed-out ARB


def test_crowding_fade_tick_persists_idempotent_and_dd_stops(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CrowdingFadeConfig(starting_capital_usd=50_000.0, max_single_weight=0.25, max_dd_stop_pct=5.0)
    d = tmp_path / "cf"
    univ = _sample_universe()
    res1 = run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, universe=univ)
    assert res1["status"] == "ok"
    assert len(res1["state"]["positions"]) >= 2
    assert (d / "state.json").is_file()
    assert (d / "ticks.parquet").is_file()

    dup = run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 60_000, universe=univ)
    assert dup["status"] == "duplicate_tick_skipped"

    # Adverse shock triggers hard DD stop and flattens book
    shock = {k: dict(v) for k, v in univ.items()}
    shock["DOGE"]["mark_px"] = 0.56  # +100% against short DOGE
    shock["ARB"]["mark_px"] = 0.36   # -50% against long ARB
    res2 = run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, universe=shock)
    assert res2["state"]["dd_stop_halted"] is True
    assert res2["state"]["positions"] == []
