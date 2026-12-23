"""Focused unit tests for Live Cross-Exchange Arbitrage spread history & API."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.cross_dex_scanner import DexMarketQuote
from hl_quant.hl_live_arb_history import (
    HOUR_MS,
    _expand_events_to_hourly_rates,
    build_live_arb_history_payload,
)
from hl_quant.live_desk import LiveDeskService


def _q(
    venue: str,
    coin: str,
    raw_symbol: str,
    mark_px: float,
    funding_apr_pct: float,
    interval_h: float = 1.0,
) -> DexMarketQuote:
    return DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        funding_rate_h=funding_apr_pct / 100.0 / 8760.0,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=25_000_000.0,
        oi_usd=10_000_000.0,
        spread_bps=1.5,
        oracle_px=mark_px,
        funding_interval_h=interval_h,
    )


def test_expand_events_to_hourly_rates_8h_coupons_and_forward_fill() -> None:
    base = 1_700_000_000_000 // HOUR_MS * HOUR_MS
    events = [
        (base + 8 * HOUR_MS, 0.0008),   # 0.0001 / hour across [base+1h .. base+8h]
        (base + 16 * HOUR_MS, 0.0016),  # 0.0002 / hour across [base+9h .. base+16h]
    ]
    hourly = _expand_events_to_hourly_rates(
        events,
        start_ms=base,
        end_ms=base + 19 * HOUR_MS,
        is_hourly_rate=False,
        interval_h_hint=8.0,
    )
    assert hourly[base + 8 * HOUR_MS] == 0.0001
    assert hourly[base + 16 * HOUR_MS] == 0.0002
    # Forward-filled up to current open hour (base+19h)
    assert hourly[base + 19 * HOUR_MS] == 0.0002


def test_build_live_arb_history_short_hl_and_unit_rescaling() -> None:
    now_ms = (1_796_750_000_000 // HOUR_MS) * HOUR_MS + 15 * 60_000
    h0 = (now_ms // HOUR_MS) * HOUR_MS
    hl_q = _q("hyperliquid", "kPEPE", "kPEPE", mark_px=0.01205, funding_apr_pct=60.0, interval_h=1.0)
    bybit_q = _q("bybit", "kPEPE", "1000PEPEUSDT", mark_px=0.01200, funding_apr_pct=10.0, interval_h=8.0)

    def fake_closes(venue: str, symbol: str, _s: int, _e: int) -> dict[int, float]:
        if venue == "hyperliquid":
            return {h0 - 2 * HOUR_MS: 0.01202, h0 - HOUR_MS: 0.01204, h0: 0.01206}
        # Deliberately off by 1000x to verify _rescale_to_reference fixes venue scaling
        return {h0 - 2 * HOUR_MS: 12.00, h0 - HOUR_MS: 12.01, h0: 12.02}

    def fake_funding(venue: str, _sym: str, _s: int, _e: int, _hint: float | None) -> dict[int, float]:
        if venue == "hyperliquid":
            return {h0 - 2 * HOUR_MS: 0.00008, h0 - HOUR_MS: 0.00007, h0: 0.00006}
        return {h0 - 2 * HOUR_MS: 0.00001, h0 - HOUR_MS: 0.00001, h0: 0.00002}

    payload = build_live_arb_history_payload(
        coin="kPEPE",
        venue_key="bybit",
        leg_a_venue="hyperliquid",
        leg_a_label="HL",
        leg_a_quote=hl_q,
        leg_b_venue="bybit",
        leg_b_label="Bybit",
        leg_b_quote=bybit_q,
        short_a=True,
        now_ms=now_ms,
        fetch_closes=fake_closes,
        fetch_funding=fake_funding,
    )

    assert payload["direction"] == "Short HL / Long Bybit"
    assert payload["short_hl"] is True
    assert len(payload["points"]) == 4  # 3 hourly bars + 1 live mark anchor
    # First point: short_px=0.01202, long_px=0.01200 -> +16.667 bps
    assert abs(payload["points"][0]["spread_bps"] - 16.667) < 0.05
    # Last point is live marks: (0.01205 - 0.01200) / 0.01200 * 1e4 = +41.667 bps
    assert abs(payload["stats"]["basis_now_bps"] - 41.667) < 0.05
    assert len(payload["funding"]) == 3
    assert payload["funding"][0]["net_apr_pct"] > 0.0
    assert payload["stats"]["funding_positive_share_pct"] == 100.0
    assert payload["stats"]["live_spread_apr_pct"] == 50.0
    assert "candles:hyperliquid" in payload["sources"]
    assert "candles:bybit" in payload["sources"]
    assert payload["warnings"] == []


def test_build_live_arb_history_degrades_gracefully_for_unsupported_venue() -> None:
    now_ms = 1_796_750_000_000
    hl_q = _q("hyperliquid", "HYPE", "HYPE", mark_px=25.0, funding_apr_pct=15.0)
    var_q = _q("variational", "HYPE", "HYPE", mark_px=25.05, funding_apr_pct=45.0)

    payload = build_live_arb_history_payload(
        coin="HYPE",
        venue_key="variational",
        leg_a_venue="hyperliquid",
        leg_a_label="HL",
        leg_a_quote=hl_q,
        leg_b_venue="variational",
        leg_b_label="Variational",
        leg_b_quote=var_q,
        short_a=False,
        live_ticks=[{"ts_ms": now_ms - 10_000, "spread_apr_pct": 29.5, "basis_bps": 19.0}],
        now_ms=now_ms,
        fetch_closes=lambda v, _s, _a, _b: {now_ms - HOUR_MS: 24.9} if v == "hyperliquid" else {},
        fetch_funding=lambda v, _s, _a, _b, _h: {now_ms - HOUR_MS: 0.00002} if v == "hyperliquid" else {},
    )

    assert payload["direction"] == "Long HL / Short Variational"
    assert len(payload["points"]) == 1  # Live mark anchor still present
    assert payload["funding"] == []
    assert len(payload["live_ticks"]) == 1
    assert any("Variational" in w for w in payload["warnings"])


def test_api_live_arb_history_validation_and_success(tmp_path: Path) -> None:
    mock_desk = MagicMock(spec=LiveDeskService)
    mock_desk.get_live_arb_history.return_value = {
        "coin": "SOL",
        "venue": "bybit",
        "direction": "Short HL / Long Bybit",
        "short_hl": True,
        "observed_at_ms": 1_796_750_000_000,
        "window_start_ms": 1_796_145_200_000,
        "legs": [],
        "points": [],
        "funding": [],
        "live_ticks": [],
        "stats": {},
        "sources": ["live_marks"],
        "warnings": [],
    }
    app = create_app(data_root=tmp_path, live_service=mock_desk)
    client = TestClient(app)

    # Validation rejects malformed coin and unsupported/evil venues
    assert client.get("/api/v1/live/arb-history?coin=../etc&venue=bybit").status_code == 422
    assert client.get("/api/v1/live/arb-history?coin=SOL&venue=evil_exchange").status_code == 422
    assert client.get("/api/v1/live/arb-history?coin=SOL&venue=bybit:bybit").status_code == 422
    assert client.get("/api/v1/live/arb-history?coin=SOL&venue=hyperliquid").status_code == 422

    # Valid HL-anchored request
    res = client.get("/api/v1/live/arb-history?coin=SOL&venue=bybit&short_hl=true")
    assert res.status_code == 200
    assert res.headers.get("cache-control") == "no-store"
    assert res.json()["coin"] == "SOL"
    mock_desk.get_live_arb_history.assert_called_with("SOL", "bybit", short_hl=True)

    # Valid cross-venue pair request
    res2 = client.get("/api/v1/live/arb-history?coin=SOL&venue=binance:bybit&short_hl=false")
    assert res2.status_code == 200
    mock_desk.get_live_arb_history.assert_called_with("SOL", "binance:bybit", short_hl=False)

    # Missing market -> 404 (MarketNotFoundError)
    from hl_quant.api.live_service_base import MarketNotFoundError

    mock_desk.get_live_arb_history.side_effect = MarketNotFoundError("Market XYZ not found")
    assert client.get("/api/v1/live/arb-history?coin=XYZ&venue=bybit").status_code == 404
