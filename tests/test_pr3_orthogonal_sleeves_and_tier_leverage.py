"""PR 3 tests: Tier-based leverage, active Boros fixed-rate lock, MM sleeve, and HIP-3 equity CTA."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(mid: float = 100.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(5_000.0, 50_000.0 / max(mid, 1e-6))
    return [(mid * 0.9999, qty)], [(mid * 1.0001, qty)]


def test_tier_based_perp_leverage_in_scan_and_open(tmp_path: Path):
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=2.0,
        mid_cap_perp_leverage=1.5,
        small_meme_perp_leverage=1.25,
    )
    markets = [
        {
            "base_symbol": "ETH",
            "spot_pair": "@1",
            "spot_token": "UETH",
            "spot_mid_px": 3000.0,
            "perp_mark_px": 3001.0,
            "perp_oracle_px": 3000.0,
            "funding_rate_h": 0.00004,
            "spot_day_vol_usd": 5_000_000.0,
            "perp_day_vol_usd": 20_000_000.0,
            "perp_oi_usd": 50_000_000.0,
            "max_leverage": 25,
        },
        {
            "base_symbol": "PUMP",
            "spot_pair": "@2",
            "spot_token": "UPUMP",
            "spot_mid_px": 1.0,
            "perp_mark_px": 1.0002,
            "perp_oracle_px": 1.0,
            "funding_rate_h": 0.00005,
            "spot_day_vol_usd": 2_000_000.0,
            "perp_day_vol_usd": 5_000_000.0,
            "perp_oi_usd": 10_000_000.0,
            "max_leverage": 10,
        },
    ]

    def _books(coin_key: str):
        px = 3000.0 if coin_key in ("ETH", "@1") else 1.0
        return _flat_book(px)

    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=1_795_700_000_000,
        markets=markets,
        book_fetcher=_books,
        hlp_summary=(10.0, 150_000_000.0),
    )
    pos = res["state"]["positions"]
    assert "ETH" in pos and "PUMP" in pos
    # ETH (Large Cap) uses ~2.0x perp leverage; PUMP (Small/Meme) uses ~1.25x
    assert pos["ETH"]["effective_perp_leverage"] > 1.8
    assert pos["PUMP"]["effective_perp_leverage"] < 1.4


def test_boros_fixed_rate_lock_activates_and_protects_against_funding_flip(tmp_path: Path):
    data_root = tmp_path
    t0 = 1_795_700_000_000
    boros_dir = data_root / "hl_boros"
    boros_dir.mkdir(parents=True, exist_ok=True)
    (boros_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0,
                "markets": [
                    {
                        "underlying": "HYPE",
                        "name": "Hyperliquid HYPE 28d",
                        "is_hyperliquid": True,
                        "is_spread_market": False,
                        "is_actionable": True,
                        "maturity_ts": (t0 // 1000) + 28 * 86_400,
                        "days_to_maturity": 28.0,
                        "best_bid_apr_pct": 25.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        enable_boros_fixed_lock=True,
        boros_lock_min_edge_apr_pct=2.0,
    )
    mkt_open = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "spot_mid_px": 25.0,
            "perp_mark_px": 25.01,
            "perp_oracle_px": 25.0,
            "funding_rate_h": 12.0 / 100.0 / 8760.0,  # 12% floating APR < net ~21.2% Boros fixed
            "spot_day_vol_usd": 5_000_000.0,
            "perp_day_vol_usd": 20_000_000.0,
            "perp_oi_usd": 40_000_000.0,
            "max_leverage": 10,
        }
    ]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=data_root / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=t0,
        markets=mkt_open,
        book_fetcher=lambda _: _flat_book(25.0),
        hlp_summary=(10.0, 150_000_000.0),
    )
    hype_pos = r1["state"]["positions"]["HYPE"]
    assert hype_pos["rate_mode"] == "boros_fixed"
    assert hype_pos["boros_locked_apr_pct"] > 18.0
    vb = r1["state"]["risk_telemetry"]["venue_breakdown_usd"]
    assert "Pendle Boros Margin" in vb
    assert sum(vb.values()) == pytest.approx(r1["state"]["equity_usd"], abs=1.0)

    # Next tick: floating funding flips deeply negative (-30%), but Boros-locked position stays open & earns fixed rate
    mkt_flip = [{**mkt_open[0], "funding_rate_h": -30.0 / 100.0 / 8760.0}]
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=data_root / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=mkt_flip,
        book_fetcher=lambda _: _flat_book(25.0),
        hlp_summary=(10.0, 150_000_000.0),
    )
    assert "HYPE" in r2["state"]["positions"]
    assert r2["state"]["positions"]["HYPE"]["cum_funding_usd"] > 0.0


def test_mm_as_sleeve_and_hip3_equity_cta_look_through(tmp_path: Path):
    for folder, eq in [
        ("hl_spot_perp_paper", 100_000.0),
        ("hl_cross_dex_paper", 80_000.0),
        ("hl_hip3_paper", 50_000.0),
    ]:
        d = tmp_path / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps({"equity_usd": eq, "positions": {}}), encoding="utf-8")

    mm_dir = tmp_path / "hl_mm_testnet"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "summary.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 10_000.0,
                "equity_usd": 10_250.0,
                "summaries": {
                    "ETH": {"fills_count": 15, "vw_markout_5s_bps": 3.5, "net_pnl_usd": 150.0},
                    "BTC": {"fills_count": 12, "vw_markout_5s_bps": 2.2, "net_pnl_usd": 100.0},
                },
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {"tick_ms": [1_795_000_000_000 + i * 14_400_000 for i in range(8)], "equity_usd": [10_000 + i * 30 for i in range(8)]}
    ).to_parquet(mm_dir / "ticks.parquet", index=False)

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "mm_as_sleeve" in sleeves
    cfg = ap.AutopilotConfig(max_mm_sleeve_weight=0.15, min_mm_fills_for_alloc=10)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert 0.0 < w["mm_as_sleeve"] <= 0.15 + 1e-6
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)

    # Verify HIP-3 equity CTA classification in look-through tiers
    ap_state = {
        "sleeve_allocations_usd": {"crisis_cta": 10_000.0},
        "cta_state": {"weights": {"xyz:NVDA": 0.6, "BTC": 0.4}},
    }
    tiers = ar._autopilot_look_through_tiers(ap_state, None, None)
    assert "Equities RWA (HIP-3 CTA)" in tiers
    assert tiers["Equities RWA (HIP-3 CTA)"] == pytest.approx(6_000.0, abs=1.0)
