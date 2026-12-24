"""Offline unit tests for the cross-venue CEX vs HL basis dislocation paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick


def test_cex_dex_basis_opens_and_closes_on_convergence(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(
        starting_capital_usd=50_000.0,
        entry_basis_bps=20.0,
        exit_basis_bps=4.0,
        min_persist_ticks=1,
        min_aligned_funding_apr_pct=0.0,
        require_multi_venue_consensus=False,  # one venue in this fixture
    )
    d = tmp_path / "basis"

    hl_open = {"BTC": {"mark_px": 60_180.0, "funding_apr_pct": 15.0, "day_vol_usd": 500e6, "oi_usd": 200e6}}
    cex_open = {"binance": {"BTC": {"mark_px": 60_000.0, "funding_apr_pct": 8.0, "day_vol_usd": 900e6, "oi_usd": 500e6}}}
    res1 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, hl_quotes=hl_open, cex_quotes=cex_open)
    assert res1["status"] == "ok"
    assert len(res1["state"]["positions"]) == 1
    assert res1["state"]["positions"][0]["direction"] == "short_hl_long_cex"
    assert res1["state"]["positions"][0]["entry_basis_bps"] == 30.0

    # Duplicate tick skipped
    dup = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 60_000, hl_quotes=hl_open, cex_quotes=cex_open)
    assert dup["status"] == "duplicate_tick_skipped"

    # Basis converges to 1.67 bps -> closes with positive basis PnL
    hl_conv = {"BTC": {"mark_px": 60_010.0, "funding_apr_pct": 10.0, "day_vol_usd": 500e6, "oi_usd": 200e6}}
    cex_conv = {"binance": {"BTC": {"mark_px": 60_000.0, "funding_apr_pct": 9.0, "day_vol_usd": 900e6, "oi_usd": 500e6}}}
    res2 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, hl_quotes=hl_conv, cex_quotes=cex_conv)
    assert res2["state"]["positions"] == []
    assert res2["state"]["closed_pairs_count"] == 1
    assert res2["state"]["cum_basis_pnl_usd"] > 20.0
    assert res2["state"]["equity_usd"] > 50_000.0


def test_cex_dex_basis_rejects_bad_quote_spike_above_max_bps(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(max_entry_basis_bps=250.0)
    hl = {"SOL": {"mark_px": 250.0, "funding_apr_pct": 10.0, "day_vol_usd": 100e6, "oi_usd": 50e6}}
    cex = {"bybit": {"SOL": {"mark_px": 200.0, "funding_apr_pct": 10.0, "day_vol_usd": 100e6, "oi_usd": 50e6}}}
    res = run_cex_dex_basis_paper_tick(None, state_dir=tmp_path / "b_bad", cfg=cfg, now_ms=t0, hl_quotes=hl, cex_quotes=cex)
    assert res["state"]["positions"] == []


def test_cex_dex_basis_rejects_single_stale_venue_against_consensus(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(entry_basis_bps=20.0, max_venue_vs_median_bps=25.0)
    hl = {"ETH": {"mark_px": 3000.0, "funding_apr_pct": 10.0, "day_vol_usd": 400e6, "oi_usd": 150e6}}
    # Binance and Bybit agree with HL (3000); OKX is stale at 2985 (-50 bps deviation) -> rejected
    cex = {
        "binance": {"ETH": {"mark_px": 3000.0, "funding_apr_pct": 10.0, "day_vol_usd": 800e6, "oi_usd": 400e6}},
        "bybit": {"ETH": {"mark_px": 3000.3, "funding_apr_pct": 10.0, "day_vol_usd": 600e6, "oi_usd": 300e6}},
        "okx": {"ETH": {"mark_px": 2985.0, "funding_apr_pct": 10.0, "day_vol_usd": 500e6, "oi_usd": 250e6}},
    }
    res = run_cex_dex_basis_paper_tick(None, state_dir=tmp_path / "b_stale", cfg=cfg, now_ms=t0, hl_quotes=hl, cex_quotes=cex)
    assert res["state"]["positions"] == []
    assert res["state"]["basis_snapshot"]["consensus_rejected"] == 1


def test_cex_dex_basis_funding_alignment_boost_and_headwind_rejection(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(
        max_slots=1,
        entry_basis_bps=20.0,
        min_aligned_funding_apr_pct=-150.0,
        min_persist_ticks=1,
        require_multi_venue_consensus=False,  # one venue in this fixture
    )
    hl = {
        # Basis 25 bps + favorable aligned funding (+120% APR) -> boosted above ETH
        "SOL": {"mark_px": 200.50, "funding_apr_pct": 130.0, "day_vol_usd": 200e6, "oi_usd": 100e6},
        # Basis 28 bps but neutral funding (0% diff) -> lower effective score than SOL
        "ETH": {"mark_px": 3008.40, "funding_apr_pct": 10.0, "day_vol_usd": 400e6, "oi_usd": 150e6},
        # Basis 40 bps but extreme adverse funding (-250% APR) -> rejected
        "DOGE": {"mark_px": 0.4016, "funding_apr_pct": -240.0, "day_vol_usd": 150e6, "oi_usd": 80e6},
    }
    cex = {
        "binance": {
            "SOL": {"mark_px": 200.0, "funding_apr_pct": 10.0, "day_vol_usd": 500e6, "oi_usd": 300e6},
            "ETH": {"mark_px": 3000.0, "funding_apr_pct": 10.0, "day_vol_usd": 900e6, "oi_usd": 500e6},
            "DOGE": {"mark_px": 0.4000, "funding_apr_pct": 10.0, "day_vol_usd": 300e6, "oi_usd": 200e6},
        }
    }
    res = run_cex_dex_basis_paper_tick(None, state_dir=tmp_path / "b_fund", cfg=cfg, now_ms=t0, hl_quotes=hl, cex_quotes=cex)
    pos = res["state"]["positions"]
    assert len(pos) == 1
    assert pos[0]["coin"] == "SOL"
    assert pos[0]["funding_boost_bps"] > 0.0
    assert res["state"]["basis_snapshot"]["funding_rejected"] >= 1


def test_cex_dex_basis_fx_bias_and_2tick_persistence(tmp_path: Path) -> None:
    """Cross-sectional FX median bias (+5 bps) is subtracted before entry and 2 consecutive ticks are required."""
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Defaults: FX norm on (>=6 coins), entry=15bps, min_persist=2, min_fund=15%; one venue in this fixture.
    cfg = CexDexBasisConfig(require_multi_venue_consensus=False)
    coins = ["BTC", "ETH", "SOL", "BNB", "XRP", "AVAX", "LINK"]
    # 6 coins sit at +5 bps raw basis (USDT/USDC FX offset); LINK sits at +25 bps raw (+20 bps FX-adjusted)
    hl = {
        c: {
            "mark_px": 100.0 * (1.0 + (0.0025 if c == "LINK" else 0.0005)),
            "funding_apr_pct": 30.0 if c == "LINK" else 5.0,
            "day_vol_usd": 200e6,
            "oi_usd": 100e6,
        }
        for c in coins
    }
    cex = {
        "binance": {
            c: {"mark_px": 100.0, "funding_apr_pct": 5.0, "day_vol_usd": 300e6, "oi_usd": 150e6}
            for c in coins
        }
    }
    d = tmp_path / "fx_persist"
    # Tick 1: LINK is pending (streak=1), zero positions opened yet, FX bias detected as ~+5.0 bps
    r1 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, hl_quotes=hl, cex_quotes=cex)
    assert r1["state"]["positions"] == []
    assert r1["state"]["basis_snapshot"]["persistence_pending"] == 1
    assert abs(r1["state"]["basis_snapshot"]["fx_bias_bps_by_venue"]["binance"] - 5.0) < 0.2
    # Tick 2: LINK confirms (streak=2) -> opens with raw entry_basis_bps ~25.0 and fx ~20.0
    r2 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 600_000, hl_quotes=hl, cex_quotes=cex)
    assert len(r2["state"]["positions"]) == 1
    p = r2["state"]["positions"][0]
    assert p["coin"] == "LINK"
    assert abs(p["entry_basis_bps"] - 25.0) < 0.5
    assert abs(p["live_basis_fx_bps"] - 20.0) < 0.5


def test_cex_dex_basis_carry_extension_72h(tmp_path: Path) -> None:
    """Open pair extends past 24h while aligned carry >= 18%, exits once carry fades, and hard-closes at 72h."""
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(
        min_persist_ticks=1,
        entry_basis_bps=15.0,
        min_aligned_funding_apr_pct=15.0,
        require_multi_venue_consensus=False,  # one venue in this fixture
    )
    d = tmp_path / "carry_ext"
    hl_hi = {"ETH": {"mark_px": 3006.0, "funding_apr_pct": 35.0, "day_vol_usd": 400e6, "oi_usd": 200e6}}
    cex_hi = {"binance": {"ETH": {"mark_px": 3000.0, "funding_apr_pct": 5.0, "day_vol_usd": 600e6, "oi_usd": 300e6}}}
    r1 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0, hl_quotes=hl_hi, cex_quotes=cex_hi)
    assert len(r1["state"]["positions"]) == 1
    # At 30h with 30% APR carry (>= 18%) and basis still 20 bps -> stays open
    r2 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 30 * 3_600_000, hl_quotes=hl_hi, cex_quotes=cex_hi)
    assert len(r2["state"]["positions"]) == 1
    # At 73h with neutral basis (no fresh entry signal) -> hard max_hold_hours=72h closes position without reopening
    hl_flat = {"ETH": {"mark_px": 3001.5, "funding_apr_pct": 35.0, "day_vol_usd": 400e6, "oi_usd": 200e6}}
    r3 = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 73 * 3_600_000, hl_quotes=hl_flat, cex_quotes=cex_hi)
    assert r3["state"]["positions"] == []
    assert r3["state"]["closed_pairs_count"] == 1
