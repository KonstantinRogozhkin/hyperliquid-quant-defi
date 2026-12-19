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
        "DOGE": {"mark_px": 0.25, "oracle_px": 0.245, "prev_day_px": 0.22, "funding_h": 0.00012, "funding_apr_pct": 105.0, "day_vol_usd": 300e6, "oi_usd": 900e6},
        "ARB": {"mark_px": 0.78, "oracle_px": 0.79, "prev_day_px": 0.85, "funding_h": -0.00008, "funding_apr_pct": -70.0, "day_vol_usd": 200e6, "oi_usd": 100e6},
    }


def _sample_20_coin_universe() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for i in range(20):
        # Funding from -40% APR up to +55% APR; 24h returns stay inside (-8%, +10%)
        fund_apr = -40.0 + i * 5.0
        mark = 10.0 + i * 0.5
        prev = mark / (1.0 + (-0.07 + i * 0.008))
        ora = mark / (1.0 + (-0.003 + i * 0.0003))
        out[f"COIN{i:02d}"] = {
            "mark_px": mark,
            "oracle_px": ora,
            "prev_day_px": prev,
            "funding_h": fund_apr / 100.0 / 8760.0,
            "funding_apr_pct": fund_apr,
            "day_vol_usd": 50e6 + i * 2e6,
            "oi_usd": 25e6 + i * 3e6,
        }
    return out


def test_crowding_fade_targets_fades_overcrowded_tails_dollar_neutral() -> None:
    cfg = CrowdingFadeConfig(
        target_gross_leverage=1.0,
        max_single_weight=0.40,
        min_side_legs=1,
        max_side_legs=2,
    )
    weights, scores, meta = compute_crowding_fade_targets(_sample_universe(), {}, cfg)
    assert meta["universe_count"] == 4
    assert meta["long_legs"] == meta["short_legs"]
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)
    assert scores["DOGE"] > scores["ARB"]
    assert weights["DOGE"] < 0.0  # short overcrowded DOGE
    assert weights["ARB"] > 0.0   # long washed-out ARB


def test_crowding_fade_symmetric_diversified_basket_on_20_coins() -> None:
    cfg = CrowdingFadeConfig()
    weights, _scores, meta = compute_crowding_fade_targets(_sample_20_coin_universe(), {}, cfg)
    assert meta["universe_count"] == 20
    assert meta["long_legs"] >= 5
    assert meta["short_legs"] >= 5
    assert meta["long_legs"] == meta["short_legs"]
    assert max(abs(w) for w in weights.values()) <= cfg.max_single_weight + 1e-6
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)
    expected_gross = min(cfg.target_gross_leverage, 2 * meta["long_legs"] * cfg.max_single_weight)
    assert sum(abs(w) for w in weights.values()) == pytest.approx(expected_gross, abs=1e-3)


def test_crowding_fade_blocks_falling_knife_from_longs() -> None:
    univ = _sample_20_coin_universe()
    # Add an INIT-style falling knife with deep negative funding & -18% 24h return
    univ["KNIFE"] = {
        "mark_px": 0.82,
        "oracle_px": 0.83,
        "prev_day_px": 1.00,
        "funding_h": -0.0002,
        "funding_apr_pct": -175.0,
        "day_vol_usd": 80e6,
        "oi_usd": 30e6,
    }
    cfg = CrowdingFadeConfig()
    weights, _scores, meta = compute_crowding_fade_targets(univ, {}, cfg)
    assert "KNIFE" in meta["crash_filtered"]
    assert weights.get("KNIFE", 0.0) == 0.0
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)


def test_crowding_fade_exited_leg_bypasses_deadband(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    d = tmp_path / "cf_exit"
    univ = _sample_20_coin_universe()
    cfg = CrowdingFadeConfig(starting_capital_usd=50_000.0, rebalance_deadband_weight=0.05)
    run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, universe=univ)
    # Turn one currently-held long coin into a falling knife -> must unwind immediately despite deadband
    st1 = run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 600_000, universe=univ)["state"]
    long_coin = next(p["coin"] for p in st1["positions"] if p["side"] == "long")
    shocked = {k: dict(v) for k, v in univ.items()}
    shocked[long_coin]["mark_px"] = shocked[long_coin]["prev_day_px"] * 0.80  # -20% falling knife
    res = run_crowding_fade_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 5 * 3_600_000,
        universe=shocked,
    )
    coins_after = {p["coin"] for p in res["state"]["positions"]}
    assert long_coin not in coins_after


def test_crowding_fade_tick_persists_idempotent_and_dd_stops(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CrowdingFadeConfig(
        starting_capital_usd=50_000.0,
        max_single_weight=0.25,
        min_side_legs=1,
        max_side_legs=2,
        max_dd_stop_pct=5.0,
    )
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
