"""Offline unit tests for the cross-venue CEX vs HL basis dislocation paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick


def test_cex_dex_basis_opens_and_closes_on_convergence(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(starting_capital_usd=50_000.0, entry_basis_bps=20.0, exit_basis_bps=4.0)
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
    cfg = CexDexBasisConfig(max_slots=1, entry_basis_bps=20.0, min_aligned_funding_apr_pct=-150.0)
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
