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
