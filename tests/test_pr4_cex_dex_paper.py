"""PR 4 tests: CEXxDEX Multi-Venue Paper Sleeve (OKX/Bybit/Binance x HL), <=25% venue cap, and integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import scheduler as sched


def _q(dex: str, coin: str, raw: str, mark: float, apr: float, vol: float = 20_000_000.0) -> cds.DexMarketQuote:
    rate_h = apr / 100.0 / cds.HOURS_PER_YEAR
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        funding_rate_h=rate_h,
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=50_000_000.0,
        spread_bps=1.0,
    )


def _book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(1_000.0, 100_000.0 / max(mid, 1e-6))
    return [(mid * 0.9999, qty)], [(mid * 1.0001, qty)]


def test_cex_live_quote_and_l2_parsers_normalize_8h_funding_and_okx_kilo():
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/fapi/v1/premiumIndex" in url:
            return httpx.Response(200, json=[{"symbol": "1000PEPEUSDT", "markPrice": "0.02", "lastFundingRate": "0.0008"}])
        if "/fapi/v1/ticker/24hr" in url:
            return httpx.Response(200, json=[{"symbol": "1000PEPEUSDT", "quoteVolume": "50000000"}])
        if "/api/v5/market/tickers" in url:
            return httpx.Response(
                200,
                json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "last": "90000", "bidPx": "89990", "askPx": "90010", "volCcy24h": "1000"}]},
            )
        if "/v5/market/tickers" in url:
            return httpx.Response(
                200,
                json={"retCode": 0, "result": {"list": [{"symbol": "ETHUSDT", "markPrice": "3000", "fundingRate": "0.0004", "fundingIntervalHour": "8", "turnover24h": "100000000", "openInterestValue": "80000000", "bid1Price": "2999", "ask1Price": "3001"}]}},
            )
        if "/api/v5/public/funding-rate" in url:
            return httpx.Response(
                200,
                json={"code": "0", "data": [{"fundingRate": "0.0008", "fundingTime": "1700000000000", "nextFundingTime": "1700028800000"}]},
            )
        if "/api/v5/market/books" in url:
            return httpx.Response(200, json={"code": "0", "data": [{"bids": [["89990", "2"]], "asks": [["90010", "2"]]}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        bq = cex.fetch_binance_live_quotes(client)
        assert "kPEPE" in bq
        assert bq["kPEPE"].funding_rate_h == pytest.approx(0.0001, abs=1e-9)

        byq = cex.fetch_bybit_live_quotes(client)
        assert "ETH" in byq
        assert byq["ETH"].funding_rate_h == pytest.approx(0.00005, abs=1e-9)

        oq = cex.fetch_okx_live_quotes(client)
        assert "BTC" in oq
        assert oq["BTC"].funding_rate_h == pytest.approx(0.0001, abs=1e-9)
        bids, asks = cex.fetch_okx_l2_book(client, "BTC-USDT-SWAP")
        assert bids[0][0] == 89990.0 and asks[0][0] == 90010.0


def test_cex_dex_paper_enforces_25pct_venue_cap_and_cash_conservation(tmp_path: Path):
    # 8 coins all best on OKX, but <= 25% cap ($25k margin on $100k equity, $5k CEX margin/slot -> max 5 slots on OKX)
    coins = ["BTC", "ETH", "SOL", "HYPE", "ARB", "OP", "SUI", "AVAX"]
    hl_q = {c: _q("hyperliquid", c, c, 100.0, 125.0) for c in coins}
    cex_q = {
        "okx": {c: _q("okx", c, f"{c}-USDT-SWAP", 100.0, 2.0) for c in coins},
        "bybit": {},
        "binance": {},
    }
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        max_slots=8,
        slot_notional_usd=10_000.0,  # $5k/leg margin -> 5 slots = $25k (25% cap)
        per_leg_leverage=2.0,
        max_single_cex_venue_share=0.25,
        min_persistence_ticks=2,
        min_streak_spacing_hours=3.5,
    )
    t0 = 1_795_700_000_000
    d = tmp_path / "hl_cex_dex_paper"
    r1 = cxdp.run_cex_dex_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t0, hl_quotes=hl_q, cex_quotes_by_venue=cex_q, book_fetcher=lambda v, s, c="": _book(100.0)
    )
    assert len(r1["state"]["positions"]) == 0  # persistence gate = 2

    r2 = cxdp.run_cex_dex_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": _book(100.0),
    )
    st = r2["state"]
    assert 1 <= len(st["positions"]) <= 5
    vb = st["risk_telemetry"]["venue_breakdown_usd"]
    assert vb.get("OKX", 0.0) <= st["equity_usd"] * 0.25 + 1.0
    assert sum(vb.values()) == pytest.approx(st["equity_usd"], abs=1.0)

    # Integration with Autopilot, Analytics, and Scheduler
    for folder, eq in [("hl_spot_perp_paper", 100_000.0), ("hl_cross_dex_paper", 80_000.0), ("hl_hip3_paper", 50_000.0)]:
        sd = tmp_path / folder
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "state.json").write_text(json.dumps({"equity_usd": eq, "positions": {}}), encoding="utf-8")

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "cex_dex_paper" in sleeves
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True)
    assert w["cex_dex_paper"] > 0.0
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)

    analytics = ar.build_desk_analytics_payload(tmp_path)
    assert any(r["id"] == "cex_dex_paper" for r in analytics["leaderboard"])

    jobs = {j.name: j for j in sched.build_job_specs()}
    assert "cex_dex_paper" in jobs
    assert jobs["cex_dex_paper"].readonly is True


def test_cex_dex_risk_monitor_oi_floor_settlement_4h_and_pre_payback_lock(tmp_path: Path):
    from dataclasses import replace
    from datetime import datetime, timezone

    # 20:15 UTC -> 3.75h to 00:00 UTC (<= 4.0h window)
    t_open = int(datetime(2026, 11, 24, 20, 15, tzinfo=timezone.utc).timestamp() * 1000)

    hl_q = {
        "BTC": _q("hyperliquid", "BTC", "BTC", 100.0, 125.0),
        "LOWOI": _q("hyperliquid", "LOWOI", "LOWOI", 100.0, 140.0),
    }
    cex_q = {
        "okx": {
            "BTC": replace(_q("okx", "BTC", "BTC-USDT-SWAP", 100.0, 2.0), oi_usd=10_000_000.0),
            "LOWOI": replace(_q("okx", "LOWOI", "LOWOI-USDT-SWAP", 100.0, 2.0), oi_usd=500_000.0),
        },
        "bybit": {},
        "binance": {},
    }
    cfg = cxdp.CexDexPaperConfig(
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.40,
        min_tick_interval_ms=1_200_000,
        min_other_oi_usd=2_000_000.0,
        enforce_cex_settlement_clock=True,
        payback_bleed_exit_cost_ratio=0.35,
        min_hold_hours_before_soft_exit=4.0,
        exit_apr_pct=5.0,
        hard_flip_apr_pct=-10.0,
        exit_confirm_ticks=1,
        min_negative_exit_ticks=1,
    )
    d = tmp_path / "cex_dex"
    r1 = cxdp.run_cex_dex_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t_open, hl_quotes=hl_q, cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": _book(100.0),
    )
    assert r1["state"]["last_tick_ms"] == t_open

    # exit_only at +15m does not starve full tick at +30m
    r_risk = cxdp.run_cex_dex_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t_open + 900_000, hl_quotes=hl_q, cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": _book(100.0), exit_only=True,
    )
    assert r_risk["state"]["last_tick_ms"] == t_open
    assert r_risk["state"]["last_risk_check_ms"] == t_open + 900_000

    # Full tick at +30m (20:45 UTC, hrs_to_cex_settle=3.25 <= 4.0) opens BTC and rejects LOWOI
    r2 = cxdp.run_cex_dex_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t_open + 1_800_000, hl_quotes=hl_q, cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": _book(100.0),
    )
    assert "BTC" in r2["state"]["positions"]
    assert "LOWOI" not in r2["state"]["positions"]

    # At +5h (> 4h min_hold), soft decay (1% < 5%) must NOT close pre-payback
    hl_decay = {"BTC": _q("hyperliquid", "BTC", "BTC", 100.0, 3.0)}
    r3 = cxdp.run_cex_dex_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t_open + 5 * 3_600_000, hl_quotes=hl_decay, cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": _book(100.0),
    )
    assert "BTC" in r3["state"]["positions"]
