"""Wave-4 PR 3 regression tests: Deribit USDC, Phemex, Variational Omni, GRVT, and carry utilization fixes."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import live_desk as ld
from hl_quant import persistence_clock as pc
from hl_quant import scheduler as sched
from hl_quant.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def _load_cli_app(rel_path: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


def _dex_q(
    dex: str,
    coin: str,
    raw_symbol: str,
    mark_px: float,
    apr_pct: float,
    *,
    vol: float = 20_000_000.0,
    oi: float = 10_000_000.0,
    iv_h: float = 8.0,
    next_ms: int | None = None,
    interval_verified: bool = True,
    spread_bps: float | None = 2.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        funding_rate_h=(apr_pct / 100.0) / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr_pct,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=spread_bps,
        oracle_px=mark_px,
        funding_interval_h=iv_h,
        next_funding_ms=next_ms,
        interval_verified=interval_verified,
    )


def _book(mid: float, *, half_spread_bps: float = 1.0, depth_usd: float = 500_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    bid = mid * (1.0 - half_spread_bps / 1e4)
    ask = mid * (1.0 + half_spread_bps / 1e4)
    return [(bid, depth_usd / bid)], [(ask, depth_usd / ask)]


def test_deribit_usdc_and_phemex_collectors_and_l2_books() -> None:
    """Deribit USDC (8h scaling + live sign flip) and Phemex (USDT + orderbook_p) parse accurately."""

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "deribit.com" in url and "get_book_summary_by_currency" in url:
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "instrument_name": "BTC_USDC-PERPETUAL",
                            "mark_price": 90_000.0,
                            "estimated_delivery_price": 89_990.0,
                            "open_interest": 250.0,  # base coins -> $22.5M
                            "volume_usd": 120_000_000.0,
                            "funding_8h": -0.0005,  # -54.75% APR
                            "current_funding": -0.0006,  # 8h decimal (-65.70% APR)
                            "bid_price": 89_995.0,
                            "ask_price": 90_005.0,
                        },
                        {
                            "instrument_name": "SOL_USDC-PERPETUAL",
                            "mark_price": 150.0,
                            "estimated_delivery_price": 150.0,
                            "open_interest": 10_000.0,
                            "volume_usd": 15_000_000.0,
                            "funding_8h": 0.0004,  # +43.8% APR
                            "current_funding": -0.0002,  # sign-flipped live -> prefer current_funding
                            "bid_price": 149.98,
                            "ask_price": 150.02,
                        },
                        {
                            "instrument_name": "BTC_USDC-26DEC26",  # dated future -> ignore
                            "mark_price": 92_000.0,
                            "open_interest": 100.0,
                        },
                    ]
                },
            )
        if "deribit.com" in url and "get_order_book" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "bids": [[89_995.0, 2.5], [89_990.0, 5.0]],
                        "asks": [[90_005.0, 2.5], [90_010.0, 5.0]],
                    }
                },
            )
        if "phemex.com" in url and "/md/v3/ticker/24hr/all" in url:
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "symbol": "ETHUSDT",
                            "markRp": "3000.0",
                            "indexRp": "2999.5",
                            "fundingRateRr": "0.0003",  # +32.85% APR
                            "openInterestRv": "4000.0",  # $12M OI
                            "turnoverRv": "85000000.0",
                        },
                        {
                            "symbol": "BTCUSD",  # coin-margined inverse -> ignore
                            "markRp": "90000.0",
                            "fundingRateRr": "0.0001",
                            "openInterestRv": "100.0",
                            "turnoverRv": "1000000.0",
                        },
                    ]
                },
            )
        if "phemex.com" in url and "/md/v2/orderbook" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "orderbook_p": {
                            "bids": [["2999.5", "10.0"], ["2999.0", "20.0"]],
                            "asks": [["3000.5", "10.0"], ["3001.0", "20.0"]],
                        }
                    }
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        dq = cex.fetch_deribit_usdc_live_quotes(client)
        assert set(dq.keys()) == {"BTC", "SOL"}
        assert dq["BTC"].oi_usd == pytest.approx(22_500_000.0)
        assert dq["BTC"].funding_apr_pct == pytest.approx(-0.0005 * 109_500.0, rel=1e-4)
        assert dq["BTC"].funding_interval_h == pytest.approx(1.0)
        # SOL flipped sign between funding_8h (+0.0004) and current_funding (-0.0002): must use live current_funding
        assert dq["SOL"].funding_apr_pct == pytest.approx(-0.0002 * 109_500.0, rel=1e-4)

        db, da = cex.fetch_cex_l2_book(client, "deribit_usdc", "BTC_USDC-PERPETUAL")
        assert db[0] == (89_995.0, 2.5) and da[0] == (90_005.0, 2.5)

        pq = cex.fetch_phemex_live_quotes(client)
        assert set(pq.keys()) == {"ETH"}
        assert pq["ETH"].oi_usd == pytest.approx(12_000_000.0)
        assert pq["ETH"].funding_apr_pct == pytest.approx(0.0003 * 109_500.0, rel=1e-4)
        assert pq["ETH"].funding_interval_h == pytest.approx(8.0)

        pb, pa = cex.fetch_cex_l2_book(client, "phemex", "ETHUSDT")
        assert pb[0] == (2999.5, 10.0) and pa[0] == (3000.5, 10.0)


def test_variational_rfq_and_grvt_pct_point_collectors() -> None:
    """Variational RFQ interpolation + synthetic ladder and GRVT pct-point/ns/depth=10 parsing."""
    grvt_book_depths: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "variational.io" in url:
            return httpx.Response(
                200,
                json={
                    "listings": [
                        {
                            "ticker": "BTC-PERP",
                            "contract_type": "perpetual",
                            "mark_price": "90000.0",
                            "volume_24h": "25000000.0",
                            "open_interest": {"long_open_interest": "6000000.0", "short_open_interest": "5000000.0"},
                            "funding": {
                                "interval_seconds": 28800,
                                "next_timestamp": 1796500800,
                                "next": {"annualized_rate": "0.45"},
                            },
                            "quotes": {
                                "base": {"bid": "89991.0", "ask": "90009.0"},  # 2 bps full spread
                                "size_1k": {"bid": "89991.0", "ask": "90009.0"},  # 2 bps
                                "size_100k": {"bid": "89955.0", "ask": "90045.0"},  # 10 bps
                            },
                        },
                        {
                            "ticker": "XAU-PERP",
                            "contract_type": "perpetual",
                            "mark_price": "2650.0",
                            "volume_24h": "4000000.0",
                            "open_interest": {"long_open_interest": "1500000.0", "short_open_interest": "1500000.0"},
                            "funding": {
                                "interval_seconds": 28800,
                                "next_timestamp": 1796500800,
                                "next": {"annualized_rate": "0.35"},
                            },
                            "quotes": {
                                "size_1k": {"bid": "2649.47", "ask": "2650.53"},
                                "size_100k": {"bid": "2648.675", "ask": "2651.325"},
                            },
                        },
                    ]
                },
            )
        if "grvt.io" in url and url.endswith("/all_instruments"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {"instrument": "ETH_USDT_Perp", "kind": "PERPETUAL", "base": "ETH", "quote": "USDT", "funding_interval_hours": 8},
                    ]
                },
            )
        if "grvt.io" in url and url.endswith("/ticker"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "mark_price": "3000.0",
                        "index_price": "2999.8",
                        "funding_rate_8h_curr": "0.01",  # 0.01% per 8h = 10.95% APR!
                        "buy_volume_24h_q": "15000000.0",
                        "sell_volume_24h_q": "12000000.0",
                        "open_interest": "2000.0",
                        "best_bid_price": "2999.7",
                        "best_ask_price": "3000.3",
                        "next_funding_time": "1796500800000000000",  # nanoseconds!
                    }
                },
            )
        if "grvt.io" in url and url.endswith("/book"):
            body = json.loads(req.content.decode("utf-8"))
            grvt_book_depths.append(int(body.get("depth", 0)))
            return httpx.Response(
                200,
                json={
                    "result": {
                        "bids": [{"price": "2999.7", "size": "10.0"}, {"price": "2999.4", "size": "20.0"}],
                        "asks": [{"price": "3000.3", "size": "10.0"}, {"price": "3000.6", "size": "20.0"}],
                    }
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        vq = cds.fetch_variational_quotes(client)
        assert "BTC" in vq and "XAU" in vq
        assert vq["BTC"].funding_apr_pct == pytest.approx(45.0)
        assert vq["BTC"].oi_usd == pytest.approx(5_500_000.0)
        assert vq["BTC"].next_funding_ms == 1_796_500_800_000
        # Spread at $10k should lie strictly between 2 bps ($1k) and 10 bps ($100k)
        assert vq["BTC"].spread_bps is not None and 2.1 < vq["BTC"].spread_bps < 4.0

        vb, va = cds.fetch_dex_l2_book(client, "variational", "BTC-PERP")
        assert len(vb) >= 5 and len(va) >= 5
        assert vb[0][0] == pytest.approx(89_991.0) and va[0][0] == pytest.approx(90_009.0)

        # RWA alias XAU -> GOLD maps cleanly into Hip3BuilderMarket
        rwa_mkts = hip3.fetch_variational_rwa_as_hip3_markets(client, hip3_bases={"GOLD", "NVDA"})
        assert len(rwa_mkts) == 1
        assert rwa_mkts[0].base_symbol == "GOLD" and rwa_mkts[0].full_symbol == "variational:XAU-PERP"
        assert rwa_mkts[0].est_maker_fee_bps == 0.0 and rwa_mkts[0].est_taker_fee_bps == 0.0

        # GRVT percentage-point scaling & nanosecond next_funding_time & depth=10
        gq = cds.fetch_grvt_quotes(client, hl_coins={"ETH"})
        assert "ETH" in gq
        assert gq["ETH"].funding_apr_pct == pytest.approx(10.95, rel=1e-4)
        assert gq["ETH"].funding_rate_h == pytest.approx(0.0001 / 8.0, rel=1e-4)
        assert gq["ETH"].next_funding_ms == 1_796_500_800_000
        assert gq["ETH"].oi_usd == pytest.approx(6_000_000.0)
        assert gq["ETH"].day_vol_usd == pytest.approx(27_000_000.0)

        gb, ga = cds.fetch_dex_l2_book(client, "grvt", "ETH_USDT_Perp")
        assert grvt_book_depths == [10]
        assert gb[0] == (2999.7, 10.0) and ga[0] == (3000.3, 10.0)


def test_mexc_cycle_cache_unverified_drop_aster_hl_overlap_and_mark_parity(tmp_path: Path) -> None:
    """MEXC drops unverified collectCycle rows; Aster ranks HL-overlapping spreads first; mark parity blocks PURR collision."""
    # 1. Mark parity helper blocks 120x PURRUSDT vs Hyperliquid PURR collision
    assert cds.is_mark_price_parity_ok(0.08, 9.60) is False
    assert cds.is_mark_price_parity_ok(100.0, 102.0) is True

    # 2. MEXC unverified interval dropped when require_verified_interval=True
    mexc_meta_calls: list[str] = []

    def mexc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/api/v1/contract/ticker" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"symbol": "BTC_USDT", "fairPrice": 90000.0, "fundingRate": 0.0004, "amount24": 1e8, "holdVol": 5000.0},
                        {"symbol": "MYSTERY_USDT", "fairPrice": 2.0, "fundingRate": 0.0020, "amount24": 5e7, "holdVol": 1e6},
                    ]
                },
            )
        if "/api/v1/contract/funding_rate/BTC_USDT" in url:
            mexc_meta_calls.append("BTC_USDT")
            return httpx.Response(200, json={"data": {"collectCycle": 8, "fundingRate": 0.0004, "nextSettleTime": 1796500800000}})
        if "/api/v1/contract/funding_rate/MYSTERY_USDT" in url:
            mexc_meta_calls.append("MYSTERY_USDT")
            return httpx.Response(500)
        return httpx.Response(404)

    cache_file = tmp_path / "mexc_cycle.json"
    with httpx.Client(transport=httpx.MockTransport(mexc_handler)) as client:
        mq_all = cex.fetch_mexc_live_quotes(client, hl_coins={"BTC", "MYSTERY"}, cache_path=cache_file, require_verified_interval=False)
        assert mq_all["BTC"].interval_verified is True
        assert mq_all["MYSTERY"].interval_verified is False

        mq_verified = cex.fetch_mexc_live_quotes(client, hl_coins={"BTC", "MYSTERY"}, cache_path=cache_file, require_verified_interval=True)
        assert "BTC" in mq_verified and "MYSTERY" not in mq_verified

    # 3. Aster prioritizes HL-overlapping wide spreads even when max_oi_lookups is small
    aster_oi_calls: list[str] = []

    def aster_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/fapi/v1/premiumIndex" in url:
            return httpx.Response(
                200,
                json=[
                    {"symbol": "NONHLUSDT", "markPrice": "10.0", "indexPrice": "10.0", "lastFundingRate": "0.0001"},
                    {"symbol": "HYPEUSDT", "markPrice": "30.0", "indexPrice": "30.0", "lastFundingRate": "0.0012"},
                ],
            )
        if "/fapi/v1/ticker/24hr" in url:
            return httpx.Response(
                200,
                json=[
                    {"symbol": "NONHLUSDT", "quoteVolume": "900000000.0"},  # huge vol, NOT on HL
                    {"symbol": "HYPEUSDT", "quoteVolume": "15000000.0"},  # on HL + huge spread!
                ],
            )
        if "/fapi/v1/fundingInfo" in url:
            return httpx.Response(200, json=[{"symbol": "HYPEUSDT", "fundingIntervalHours": 8}])
        if "/fapi/v1/openInterest" in url:
            sym = req.url.params.get("symbol", "")
            aster_oi_calls.append(sym)
            return httpx.Response(200, json={"symbol": sym, "openInterest": "200000.0"})
        return httpx.Response(404)

    hl_ref = {"HYPE": _dex_q("hyperliquid", "HYPE", "HYPE", 30.0, 10.95)}
    with httpx.Client(transport=httpx.MockTransport(aster_handler)) as client:
        aq = cds.fetch_aster_quotes(client, hl_coins={"HYPE"}, hl_quotes=hl_ref, fetch_oi_limit=1)
        assert aster_oi_calls == ["HYPEUSDT"]
        assert aq["HYPE"].oi_usd == pytest.approx(6_000_000.0)


def test_half_life_bugs_3a_and_3b_fixed_across_carry_sleeves() -> None:
    """Bug 3A (WLFI high-shelf AR1) and Bug 3B (HYPE upside-spike shelf) no longer falsely collapse half-life."""
    t0 = 1_796_000_000_000
    # Bug 3A: WLFI oscillating +155%..+210% across 20 1h ticks
    wlfi_samples = [[t0 + i * 3_600_000, 210.0 if i % 2 == 0 else 155.0] for i in range(20)]
    for fn in (cdp.estimate_carry_half_life_hours, cxd.estimate_carry_half_life_hours, hp.estimate_carry_half_life_hours):
        hl_wlfi = fn(wlfi_samples, spread_apr=180.0, ewma_apr=180.0, min_samples=6, entry_apr_pct=22.0)
        assert hl_wlfi >= 24.0, f"WLFI persistent +155..210% shelf collapsed to {hl_wlfi}h"
        # Truly decaying/sign-flipping spread still yields short half-life
        decay_flip = [[t0 + i * 3_600_000, 60.0 if i % 2 == 0 else -10.0] for i in range(12)]
        hl_flip = fn(decay_flip, spread_apr=25.0, ewma_apr=25.0, min_samples=6, entry_apr_pct=22.0)
        assert hl_flip <= 2.0

    # Bug 3B: HYPE steady +10.95% HL baseline with brief +106% upside spike (168h window)
    base_r = 0.0000125  # +10.95% APR
    hype_rates = [base_r] * 168
    for idx in range(50, 56):
        hype_rates[idx] = 0.000121  # +106% APR spike
    hl_hype = spa.compute_funding_half_life_hours(hype_rates, step_hours=1.0, directional_sign=1.0)
    assert hl_hype is not None and hl_hype >= 168.0

    # Exact 6.0h exponential decay & 1.0h flip remain intact
    decay_6h = [0.0004 * (0.5 ** (i / 6.0)) for i in range(36)]
    assert spa.compute_funding_half_life_hours(decay_6h, step_hours=1.0, directional_sign=1.0) == pytest.approx(6.0, abs=0.2)
    flipped = [0.0004] * 24 + [-0.0001]
    assert spa.compute_funding_half_life_hours(flipped, step_hours=1.0, directional_sign=1.0) == pytest.approx(1.0)


def test_spot_perp_alo_decouples_xmr_taker_slip_and_fast_tracks_high_funding(tmp_path: Path) -> None:
    """Passive ALO decouples XMR from full-clip taker sweep cap while taker mode still blocks wide slip; HYPE fast-track opens at streak 1."""
    ts_ms = int(datetime(2026, 12, 4, 14, 20, tzinfo=timezone.utc).timestamp() * 1000)
    # Book has tight BBO (2 bps total -> 1 bps half-spread) for ALO, with L2 6 bps away so a full $25k taker sweep slips ~9.5 bps (>4 bps taker cap, <=20 bps ALO sanity)!
    shallow_l1_book = (
        [(199.98, 25.0), (199.88, 500.0)],  # $5k at touch, rest 6 bps away
        [(200.02, 25.0), (200.12, 500.0)],
    )
    mkt_xmr = {
        "base_symbol": "XMR",
        "spot_pair": "@201",
        "spot_token": "UXMR",
        "spot_mid_px": 200.0,
        "perp_mark_px": 200.05,
        "perp_oracle_px": 200.0,
        "funding_rate_h": (45.0 / 100.0) / 8760.0,
        "funding_apr_pct": 45.0,
        "spot_day_vol_usd": 5_000_000.0,
        "perp_day_vol_usd": 50_000_000.0,
        "perp_oi_usd": 30_000_000.0,
        "max_leverage": 10,
        "only_isolated": False,
        "expected_half_life_hours": 168.0,
    }
    cfg_alo = spa.SpotPerpPaperConfig(
        entry_apr_pct=15.0,
        max_l2_slip_bps=4.0,
        use_maker_fees=True,
        use_alo_maker_execution=True,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        min_clean_streak=2,
        slot_equity_usd=25_000.0,
    )
    mock_hl_client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])))
    with mock_hl_client:
        snap_alo = spa.scan_spot_perp_opportunities(
            mock_hl_client,
            markets=[mkt_xmr],
            cfg=cfg_alo,
            book_fetcher=lambda _s: shallow_l1_book,
            now_ms=ts_ms,
        )
        assert snap_alo.opportunities and snap_alo.opportunities[0].eligible is True, snap_alo.opportunities[0].reject_reason

        cfg_taker = spa.SpotPerpPaperConfig(
            entry_apr_pct=15.0,
            max_l2_slip_bps=4.0,
            use_maker_fees=False,
            use_alo_maker_execution=True,
            enforce_settlement_window=False,
            require_hlp_hurdle=False,
            require_capital_adjusted_hurdle=False,
            slot_equity_usd=25_000.0,
        )
        snap_taker = spa.scan_spot_perp_opportunities(
            mock_hl_client,
            markets=[mkt_xmr],
            cfg=cfg_taker,
            book_fetcher=lambda _s: shallow_l1_book,
            now_ms=ts_ms,
        )
        assert snap_taker.opportunities and snap_taker.opportunities[0].eligible is False

        # High-funding fast-track (live >= 25%, 6h EWMA >= 20%, basis >= 0) opens at streak=1 even when min_clean_streak=3
        deep_hype = _book(30.0, half_spread_bps=0.5, depth_usd=500_000.0)
        mkt_hype = {
            **mkt_xmr,
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "spot_mid_px": 30.0,
            "perp_mark_px": 30.01,
            "perp_oracle_px": 30.0,
            "funding_rate_h": (32.0 / 100.0) / 8760.0,
            "funding_apr_pct": 32.0,
        }
        res_ft = spa.run_spot_perp_paper_tick(
            mock_hl_client,
            state_dir=tmp_path / "sp_ft",
            cfg=spa.SpotPerpPaperConfig(
                min_clean_streak=3,
                enforce_settlement_window=False,
                require_hlp_hurdle=False,
                require_capital_adjusted_hurdle=False,
                use_24h_ewma_roe_hurdle=False,
                use_maker_fees=True,
                use_alo_maker_execution=True,
            ),
            now_ms=ts_ms,
            markets=[mkt_hype],
            book_fetcher=lambda _s: deep_hype,
            hlp_summary=(6.0, 1e8),
        )
    assert "HYPE" in res_ft["state"]["positions"]


def test_cex_dex_decay_hysteresis_1h_exempt_parity_and_cross_dex_oi_cap(tmp_path: Path) -> None:
    """Streak decay-by-1 hysteresis, 1h Deribit clock exemption, PURR parity block, and Cross-DEX 2.5% OI cap."""
    # 1. Persistence clock decay_step=1 vs default hard reset
    t0 = 1_796_000_000_000
    s1 = pc.update_streak_map({}, ["A"], now_ms=t0, min_spacing_hours=1.0, decay_step=1)
    s2 = pc.update_streak_map(s1, ["A"], now_ms=t0 + 4_000_000, min_spacing_hours=1.0, decay_step=1)
    assert pc.streak_count(s2.get("A")) == 2
    s3_hyst = pc.update_streak_map(s2, [], now_ms=t0 + 8_000_000, min_spacing_hours=1.0, decay_step=1)
    assert pc.streak_count(s3_hyst.get("A")) == 1  # decayed by 1 instead of hard reset
    s3_hard = pc.update_streak_map(s2, [], now_ms=t0 + 8_000_000, min_spacing_hours=1.0)
    assert pc.streak_count(s3_hard.get("A")) == 0

    # 2. CEXxDEX: Deribit USDC (1h funding) exempted from 8h settlement clock & pre-settle blackout,
    #    while Bybit PURR (120x price collision) is blocked by mark parity!
    # Pick 07:50 UTC (10 min before 08:00 UTC 8h CEX blackout!)
    t_blackout = int(datetime(2026, 12, 4, 7, 50, tzinfo=timezone.utc).timestamp() * 1000)
    hl_q = {
        "BTC": _dex_q("hyperliquid", "BTC", "BTC", 90_000.0, 10.95, oi=50_000_000.0),
        "PURR": _dex_q("hyperliquid", "PURR", "PURR", 0.08, 10.95, oi=10_000_000.0),
    }
    cex_q = {
        "deribit_usdc": {
            "BTC": _dex_q("deribit_usdc", "BTC", "BTC_USDC-PERPETUAL", 90_000.0, -45.0, iv_h=1.0, oi=20_000_000.0),
        },
        "bybit": {
            "PURR": _dex_q("bybit", "PURR", "PURRUSDT", 9.60, 250.0, iv_h=8.0, oi=20_000_000.0),
        },
    }
    cxd_cfg = cxd.CexDexPaperConfig(
        enabled_cex_venues=("deribit_usdc", "bybit"),
        entry_apr_pct=22.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        enforce_cex_settlement_clock=True,
        cex_entry_blackout_min=15.0,
        use_maker_fees=True,
        require_7d_hl_funding_stability=False,
        min_tick_interval_ms=0,
    )
    res_cxd = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cxd_deribit",
        cfg=cxd_cfg,
        now_ms=t_blackout,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda _v, _s, _c="": _book(90_000.0),
    )
    assert "BTC" in res_cxd["state"]["positions"]
    assert res_cxd["state"]["positions"]["BTC"]["cex_venue"] == "deribit_usdc"
    assert "PURR" not in res_cxd["state"]["positions"]

    # 3. Cross-DEX dynamic 2.5% OI sizing cap + Variational RFQ crossing slip (never zeroed by ALO)
    hl_var = {"SOL": _dex_q("hyperliquid", "SOL", "SOL", 150.0, 65.0, oi=50_000_000.0)}
    var_q = {"SOL": _dex_q("variational", "SOL", "SOL-PERP", 150.0, 5.0, oi=120_000.0, spread_bps=4.0)}  # 2.5% * $120k = $3,000 cap
    cd_cfg = cdp.CrossDexPaperConfig(
        enable_variational=True,
        enable_extended=False,
        enable_paradex=False,
        enable_dydx=False,
        enable_aster=False,
        slot_notional_usd=5_000.0,
        min_other_oi_usd=100_000.0,
        max_leg_oi_share=0.025,
        entry_apr_pct=22.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        require_7d_hl_funding_stability=False,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        min_tick_interval_ms=0,
    )
    res_cd = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=tmp_path / "cd_var",
        cfg=cd_cfg,
        now_ms=t_blackout,
        hl_quotes=hl_var,
        lighter_quotes={},
        variational_quotes=var_q,
        book_fetcher=lambda v, _s: _book(150.0, half_spread_bps=1.5 if v == "variational" else 1.0),
    )
    assert "SOL" in res_cd["state"]["positions"]
    pos_sol = res_cd["state"]["positions"]["SOL"]
    assert pos_sol["other_dex"] == "variational"
    assert pos_sol["leg_notional_usd"] == pytest.approx(3_000.0)
    # Variational RFQ leg MUST pay crossing slip (cum_cost_usd > pure HL 1.5 bps maker fee)
    assert pos_sol["cum_cost_usd"] > 3_000.0 * 1.5e-4


def test_hip3_24x7_commodity_exemption_and_variational_rfq_cost(tmp_path: Path) -> None:
    """24/7 commodities/pre-IPO (GOLD, OAI) trade on weekends while US equities (NVDA) stay strictly blocked; Variational RFQ pays spread."""
    ts_sun = int(datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Sunday US_WEEKEND
    assert hip3.is_hip3_underlying_off_hours("GOLD", ts_sun) is False
    assert hip3.is_hip3_underlying_off_hours("SILVER", ts_sun) is False
    assert hip3.is_hip3_underlying_off_hours("OAI", ts_sun) is False
    assert hip3.is_hip3_underlying_off_hours("SPCX", ts_sun) is True  # on Nasdaq since 2026-06-12
    assert hip3.is_hip3_underlying_off_hours("ANTH", ts_sun) is True  # on Nasdaq since 2026-11-19
    assert hip3.is_hip3_underlying_off_hours("NVDA", ts_sun) is True
    assert hip3.is_hip3_underlying_off_hours("SKHX", ts_sun) is True

    # HIP-3 paper opens GOLD xyz <-> variational on Sunday, blocks NVDA, and charges Variational RFQ crossing slip
    mkts = [
        hip3.Hip3BuilderMarket(
            dex="xyz", dex_full_name="XYZ", full_symbol="xyz:GOLD", base_symbol="GOLD",
            mark_px=2650.0, oracle_px=2650.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=(65.0 / 100.0) / 8760.0, funding_apr_pct=65.0,
            day_vol_usd=10_000_000.0, oi_usd=5_000_000.0, only_isolated=False,
            max_leverage=10, growth_mode=True, deployer_fee_scale=1.0,
            est_taker_fee_bps=0.9, est_maker_fee_bps=0.3,
        ),
        hip3.Hip3BuilderMarket(
            dex="variational", dex_full_name="Variational Omni RWA", full_symbol="variational:XAU-PERP", base_symbol="GOLD",
            mark_px=2650.0, oracle_px=2650.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=(5.0 / 100.0) / 8760.0, funding_apr_pct=5.0,
            day_vol_usd=5_000_000.0, oi_usd=3_000_000.0, only_isolated=False,
            max_leverage=10, growth_mode=True, deployer_fee_scale=0.0,
            est_taker_fee_bps=0.0, est_maker_fee_bps=0.0,
        ),
        hip3.Hip3BuilderMarket(
            dex="xyz", dex_full_name="XYZ", full_symbol="xyz:NVDA", base_symbol="NVDA",
            mark_px=140.0, oracle_px=140.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=(80.0 / 100.0) / 8760.0, funding_apr_pct=80.0,
            day_vol_usd=10_000_000.0, oi_usd=5_000_000.0, only_isolated=False,
            max_leverage=10, growth_mode=True, deployer_fee_scale=1.0,
            est_taker_fee_bps=0.9, est_maker_fee_bps=0.3,
        ),
        hip3.Hip3BuilderMarket(
            dex="variational", dex_full_name="Variational Omni RWA", full_symbol="variational:NVDA-PERP", base_symbol="NVDA",
            mark_px=140.0, oracle_px=140.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0, funding_apr_pct=0.0,
            day_vol_usd=5_000_000.0, oi_usd=3_000_000.0, only_isolated=False,
            max_leverage=10, growth_mode=True, deployer_fee_scale=0.0,
            est_taker_fee_bps=0.0, est_maker_fee_bps=0.0,
        ),
    ]
    h_cfg = hp.Hip3PaperConfig(
        allowed_dexes=("xyz", "io", "para"),
        enable_variational_rwa=True,
        block_off_hours_entries=True,
        min_clean_streak=1,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
        use_passive_alo=True,
        use_taker_fees=False,
        alo_adverse_selection_half_spread_mult=0.0,  # even at 0 ALO mult, Variational RFQ leg MUST pay its RFQ half-spread!
    )
    res_h = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_var",
        cfg=h_cfg,
        now_ms=ts_sun,
        markets=mkts,
        book_fetcher=lambda s: _book(2650.0 if "GOLD" in s or "XAU" in s else 140.0, half_spread_bps=2.0),
    )
    assert "GOLD" in res_h["state"]["positions"]
    assert "NVDA" not in res_h["state"]["positions"]
    gold_pos = res_h["state"]["positions"]["GOLD"]
    # HL leg fee = 0.3 bps + Variational RFQ slip = 2.0 bps -> total entry cost >= 2.3 bps!
    expected_min_cost = gold_pos["leg_notional_usd"] * 2.2e-4
    assert gold_pos["cum_cost_usd"] >= expected_min_cost

    # Emergency flip close MUST ALSO charge Variational RFQ crossing slip on exit!
    mkts_flip = [
        dc_replace(mkts[0], funding_rate_h=(-65.0 / 100.0) / 8760.0, funding_apr_pct=-65.0),
        mkts[1],
    ]
    res_close = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_var",
        cfg=h_cfg,
        now_ms=ts_sun + 3_600_000,
        markets=mkts_flip,
        book_fetcher=lambda s: _book(2650.0 if "GOLD" in s or "XAU" in s else 140.0, half_spread_bps=2.0),
    )
    assert "GOLD" not in res_close["state"]["positions"]
    assert res_close["state"]["cum_costs_usd"] >= gold_pos["leg_notional_usd"] * 4.4e-4


def test_deribit_phemex_settled_funding_and_mexc_fail_closed_engine(tmp_path: Path) -> None:
    """Deribit USDC & Phemex fetch realized funding history; CEXxDEX never opens unverified MEXC quotes."""
    t_now = 1_796_400_000_000

    def hist_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "deribit.com/api/v2/public/get_funding_rate_history" in url:
            return httpx.Response(200, json={"result": [{"timestamp": t_now - 3_600_000, "interest_1h": 0.00005}]})
        if "api.phemex.com/api-data/public/data/funding-rate-history" in url:
            return httpx.Response(200, json={"data": {"rows": [{"fundingTime": t_now - 3_600_000, "fundingRate": "0.0004"}]}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(hist_handler)) as client:
        d_ev = cxd._fetch_cex_settled_funding_events(client, "deribit_usdc", "BTC_USDC-PERPETUAL", t_now - 7_200_000, t_now, now_ms=t_now)
        assert d_ev and len(d_ev) == 1 and d_ev[0][1] == pytest.approx(0.00005)
        p_ev = cxd._fetch_cex_settled_funding_events(client, "phemex", "SOLUSDT", t_now - 7_200_000, t_now, now_ms=t_now)
        assert p_ev and len(p_ev) == 1 and p_ev[0][1] == pytest.approx(0.0004)

    cfg = cxd.CexDexPaperConfig(
        enabled_cex_venues=("mexc",),
        entry_mode="maker_alo",
        use_maker_fees=True,
        entry_apr_pct=22.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        allow_persistent_8h_squeeze=True,
        min_tick_interval_ms=0,
    )
    hl_q = {"UNVER": _dex_q("hyperliquid", "UNVER", "UNVER", 100.0, 10.95, iv_h=1.0)}
    mexc_unver = {"UNVER": _dex_q("mexc", "UNVER", "UNVER_USDT", 100.0, 95.0, iv_h=8.0, interval_verified=False)}
    res = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "mexc_fail_closed",
        cfg=cfg,
        now_ms=t_now,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"mexc": mexc_unver},
        book_fetcher=lambda _v, _s, _c="": _book(100.0),
    )
    assert "UNVER" not in res["state"]["positions"]


def test_live_desk_api_and_scheduler_wave4_pr3_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """New Wave-4 PR 3 venues are wired across live_desk, FastAPI arb-depth, and scheduler CLI round-trips."""
    new_venues = ("deribit_usdc", "phemex", "variational", "grvt")
    for v in new_venues:
        assert v in ld.VENUE_LABELS
        assert v in ld.VENUE_TYPES
        assert v in ld.LIVE_ARB_RT_COST_BPS

    # FastAPI /api/v1/live/arb-depth accepts all 4 new venues and rejects unknown ones
    seen: list[str] = []

    def _fake_depth(_self: Any, coin: str, venue: str, *, clip_usd: float = 10_000.0, short_hl: bool = True) -> dict[str, Any]:
        seen.append(venue)
        return {"coin": coin, "venue": venue, "clip_usd": clip_usd, "short_hl": short_hl, "ok": True}

    monkeypatch.setattr(ld.LiveDeskService, "get_live_arb_depth", _fake_depth)
    api_client = TestClient(create_app(data_root=tmp_path))
    for v in new_venues:
        resp = api_client.get(f"/api/v1/live/arb-depth?coin=BTC&venue={v}")
        assert resp.status_code == 200, f"{v}: {resp.text}"
    assert seen == list(new_venues)
    assert api_client.get("/api/v1/live/arb-depth?coin=BTC&venue=unknown_dex").status_code == 422

    # LiveDeskService skips unverified MEXC quotes in get_live_arb_spreads
    hl_map = {"BAD": _dex_q("hyperliquid", "BAD", "BAD", 100.0, 10.0), "GOOD": _dex_q("hyperliquid", "GOOD", "GOOD", 100.0, 10.0)}
    mexc_map = {
        "BAD": _dex_q("mexc", "BAD", "BAD_USDT", 100.0, 90.0, interval_verified=False),
        "GOOD": _dex_q("mexc", "GOOD", "GOOD_USDT", 100.0, 90.0, interval_verified=True),
    }
    var_map = {"GOOD": _dex_q("variational", "GOOD", "GOOD-PERP", 100.0, 85.0)}
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: hl_map)
    monkeypatch.setattr(cex, "fetch_mexc_live_quotes", lambda _c, **_kw: mexc_map)
    monkeypatch.setattr(cds, "fetch_variational_quotes", lambda _c: var_map)
    for mod, fn in (
        (cex, "fetch_binance_live_quotes"),
        (cex, "fetch_bybit_live_quotes"),
        (cex, "fetch_okx_live_quotes"),
        (cex, "fetch_gate_live_quotes"),
        (cex, "fetch_bitget_live_quotes"),
        (cex, "fetch_kraken_futures_live_quotes"),
        (cex, "fetch_deribit_usdc_live_quotes"),
        (cex, "fetch_phemex_live_quotes"),
        (cds, "fetch_lighter_quotes"),
        (cds, "fetch_extended_quotes"),
        (cds, "fetch_aster_quotes"),
        (cds, "fetch_dydx_quotes"),
        (cds, "fetch_paradex_quotes"),
        (cds, "fetch_grvt_quotes"),
    ):
        monkeypatch.setattr(mod, fn, lambda _c, **_kw: {})

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    out = svc.get_live_arb_spreads(force=True, min_day_vol_usd=0.0)
    rows = out.get("opportunities") or out.get("rows") or []
    coins_out = {r["coin"] for r in rows}
    venues_out = {r["venue"] for r in rows}
    assert "BAD" not in coins_out
    assert "GOOD" in coins_out
    assert {"mexc", "variational"}.issubset(venues_out)

    jobs = {j.name: j for j in sched.build_job_specs()}
    cd_cmd = jobs["cross_dex_paper"].build_command(ROOT, tmp_path, False)
    cx_cmd = jobs["cex_dex_paper"].build_command(ROOT, tmp_path, False)
    hp_cmd = jobs["hip3_paper"].build_command(ROOT, tmp_path, False)
    sp_cmd = jobs["spot_perp_paper"].build_command(ROOT, tmp_path, False)

    assert "--enable-variational" in cd_cmd and "--enable-grvt" in cd_cmd and "--no-enable-dydx" in cd_cmd
    assert "--max-leg-oi-share" in cd_cmd and "0.025" in cd_cmd
    assert "--streak-decay-hysteresis" in cx_cmd
    assert "--kraken-entry-apr-pct" not in cx_cmd  # Kraken enters at the common hurdle
    assert "--kraken-min-persistence-ticks" in cx_cmd and "2" in cx_cmd
    venues_arg = cx_cmd[cx_cmd.index("--enabled-cex-venues") + 1]
    assert "deribit_usdc" in venues_arg and "phemex" in venues_arg
    assert "--lighter-rwa" in hp_cmd and "--variational-rwa" in hp_cmd
    assert "--min-streak-spacing-hours" in sp_cmd and "0.85" in sp_cmd

    runner = CliRunner()
    monkeypatch.setattr(cdp, "run_cross_dex_paper_tick", lambda *_a, **_kw: {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}})
    monkeypatch.setattr(cxd, "run_cex_dex_paper_tick", lambda *_a, **_kw: {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}})
    monkeypatch.setattr(hp, "run_hip3_paper_tick", lambda *_a, **_kw: {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}})
    monkeypatch.setattr(spa, "run_spot_perp_paper_tick", lambda *_a, **_kw: {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}})
    for rel, cmd in (
        ("scripts/analytics/run_hl_cross_dex_paper_tick.py", cd_cmd),
        ("scripts/analytics/run_hl_cex_dex_paper_tick.py", cx_cmd),
        ("scripts/analytics/run_hl_hip3_paper_tick.py", hp_cmd),
        ("scripts/analytics/run_hl_spot_perp_paper_tick.py", sp_cmd),
    ):
        res = runner.invoke(_load_cli_app(rel), cmd[2:])
        assert res.exit_code == 0, f"{rel} failed: {res.output}"



def test_pr143_codex_variational_rfq_vwap_exact_and_cache_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex #1 & #5: RFQ marginal tranches reproduce exact $100k spread; expired cache is invalidated on empty refresh."""
    quotes_obj = {
        "base": {"bid": "99.99", "ask": "100.01"},
        "size_1k": {"bid": "99.99", "ask": "100.01"},
        "size_100k": {"bid": "99.95", "ask": "100.05"},
    }
    bids, asks = cds._build_variational_rfq_book(quotes_obj, mark_px=100.0)
    b_1k, f_b1 = cds.compute_book_vwap(bids, 1_000.0)
    a_1k, f_a1 = cds.compute_book_vwap(asks, 1_000.0)
    assert f_b1 == pytest.approx(1_000.0, abs=0.1) and f_a1 == pytest.approx(1_000.0, abs=0.1)
    assert (a_1k - b_1k) / 100.0 * 1e4 == pytest.approx(2.0, abs=0.05)

    b_100k, f_b100 = cds.compute_book_vwap(bids, 100_000.0)
    a_100k, f_a100 = cds.compute_book_vwap(asks, 100_000.0)
    assert f_b100 == pytest.approx(100_000.0, abs=1.0) and f_a100 == pytest.approx(100_000.0, abs=1.0)
    assert b_100k == pytest.approx(99.95, abs=1e-4)
    assert a_100k == pytest.approx(100.05, abs=1e-4)
    assert (a_100k - b_100k) / 100.0 * 1e4 == pytest.approx(10.0, abs=0.05)

    # Expired RFQ cache must NOT survive a refresh that returns stats without usable RFQ quotes
    call_n = {"n": 0}

    def _var_handler(_req: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        if call_n["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "listings": [
                        {
                            "ticker": "ETH-PERP",
                            "contract_type": "perpetual",
                            "mark_price": "100.0",
                            "volume_24h": "5000000",
                            "open_interest": {"long_open_interest": "1000000", "short_open_interest": "1000000"},
                            "funding": {"interval_seconds": 28800, "next": {"annualized_rate": "0.10"}},
                            "quotes": quotes_obj,
                        }
                    ]
                },
            )
        # Second response has mark & funding, NO RFQ quotes
        return httpx.Response(
            200,
            json={
                "listings": [
                    {
                        "ticker": "ETH-PERP",
                        "contract_type": "perpetual",
                        "mark_price": "105.0",
                        "volume_24h": "5000000",
                        "open_interest": {"long_open_interest": "1000000", "short_open_interest": "1000000"},
                        "funding": {"interval_seconds": 28800, "next": {"annualized_rate": "0.10"}},
                    }
                ]
            },
        )

    fake_now = {"t": 1_000.0}
    monkeypatch.setattr(cds.time, "monotonic", lambda: fake_now["t"])
    with httpx.Client(transport=httpx.MockTransport(_var_handler)) as c:
        b1, a1 = cds.fetch_dex_l2_book(c, "variational", "ETH-PERP")
        assert b1 and a1
        # Advance past 120s TTL -> refresh returns no quotes -> must return empty book, NOT expired cache!
        fake_now["t"] = 1_200.0
        b2, a2 = cds.fetch_dex_l2_book(c, "variational", "ETH-PERP")
        assert b2 == [] and a2 == []


def test_pr143_codex_cex_dex_dual_maker_cap_retained_and_oi_cap_enforced_all_paths(tmp_path: Path) -> None:
    """Codex #2 & #3: Dual-Maker ALO retains relaxed eff_l2_slip_cap; max_leg_oi_share caps normal L2 path & rejects below min clip."""
    t0 = 1_796_000_000_000

    # Part A: Dual-Maker ALO gate with 10 bps ToB spread (l2_slip = 5.0 bps > 4.0 bps max_l2_slip_bps)
    # and dynamic payback disabled -> MUST STILL OPEN because eff_l2_slip_cap retains 5.0 bps!
    cfg_dm = cxd.CexDexPaperConfig(
        starting_capital_usd=50_000.0,
        max_slots=2,
        slot_notional_usd=4_000.0,
        child_clip_usd=2_000.0,
        min_adaptive_clip_usd=2_000.0,
        entry_apr_pct=15.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
        max_l2_slip_bps=4.0,
        entry_mode="maker_alo",
        use_maker_fees=True,
        enable_dynamic_slip_payback_gate=False,
        enable_maker_first_legging=False,
        enable_concave_child_slicing=False,
        enable_adaptive_clip_sizing=False,
        maker_alo_max_tob_spread_bps=12.0,
        maker_alo_min_depth_25bps_mult=3.0,
        max_leg_oi_share=0.025,
        use_ewma_entry_gate=False,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        cex_entry_blackout_min=0.0,
        enabled_cex_venues=("okx",),
    )
    hl_q = {"ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 100.0, 0.0005, 438.0, 50_000_000.0, 50_000_000.0, 10.0, 100.0)}
    okx_q = {"ETH": cds.DexMarketQuote("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.00005, 43.8, 50_000_000.0, 50_000_000.0, 10.0, 100.0, 8.0, t0 + 4 * 3_600_000)}
    # 10 bps ToB spread (99.95 / 100.05) with deep liquidity within 25 bps (> $20k >> 3x $2k)
    wide_book = ([(99.95, 200.0), (99.85, 200.0)], [(100.05, 200.0), (100.15, 200.0)])

    r_dm = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "dm",
        cfg=cfg_dm,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=lambda _v, _sym, _c=None: wide_book,
    )
    assert "ETH" in r_dm["state"]["positions"]

    # Part B: OI sizing cap enforced on NORMAL L2 path (not bypassed) AND rejects when oi_cap < min_adaptive_clip_usd
    cfg_oi = cxd.CexDexPaperConfig(
        starting_capital_usd=50_000.0,
        max_slots=2,
        slot_notional_usd=10_000.0,
        child_clip_usd=0.0,
        min_adaptive_clip_usd=2_000.0,
        entry_apr_pct=15.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
        min_other_oi_usd=10_000.0,
        max_l2_slip_bps=10.0,
        max_leg_oi_share=0.025,
        use_ewma_entry_gate=False,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        cex_entry_blackout_min=0.0,
        enabled_cex_venues=("okx",),
    )
    tight_book = ([(99.99, 500.0)], [(100.01, 500.0)])
    # CEX OI = $200k -> 2.5% cap = $5,000 (<= $10k slot, >= $2k min) -> MUST cap leg notional to $5,000!
    okx_oi_200k = {"ETH": cds.DexMarketQuote("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.00005, 43.8, 50_000_000.0, 200_000.0, 2.0, 100.0, 8.0, t0 + 4 * 3_600_000)}
    r_cap = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "oi_cap",
        cfg=cfg_oi,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_oi_200k},
        book_fetcher=lambda _v, _sym, _c=None: tight_book,
    )
    assert "ETH" in r_cap["state"]["positions"]
    assert r_cap["state"]["positions"]["ETH"]["leg_notional_usd"] == pytest.approx(5_000.0, abs=1.0)

    # CEX OI = $50k -> 2.5% cap = $1,250 < $2,000 min_adaptive_clip_usd -> MUST REJECT (never raise cap back to $2,000)!
    okx_oi_50k = {"ETH": cds.DexMarketQuote("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.00005, 43.8, 50_000_000.0, 50_000.0, 2.0, 100.0, 8.0, t0 + 4 * 3_600_000)}
    r_rej = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "oi_rej",
        cfg=cfg_oi,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_oi_50k},
        book_fetcher=lambda _v, _sym, _c=None: tight_book,
    )
    assert "ETH" not in r_rej["state"]["positions"]


def test_pr143_codex_hip3_variational_discrete_8h_settlement_timing(tmp_path: Path) -> None:
    """Codex #4: Variational RWA in HIP-3 preserves 8h settlement timing (09:00->10:00 books 0; 15:00->16:00 books full 8h coupon)."""
    # Anchor at 16:00 UTC (8h period -> settlements at 00:00, 08:00, 16:00 UTC)
    t_0900 = 1_796_461_200_000  # 2026-12-05 09:00:00 UTC
    t_1000 = t_0900 + 3_600_000
    t_1500 = t_0900 + 6 * 3_600_000
    t_1600 = t_0900 + 7 * 3_600_000

    # Verify fetch_variational_rwa_as_hip3_markets preserves funding_interval_h=8.0 and next_funding_ms
    def _var_rwa_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "listings": [
                    {
                        "ticker": "NVDA-PERP",
                        "contract_type": "perpetual",
                        "mark_price": "100.0",
                        "volume_24h": "2000000",
                        "open_interest": {"long_open_interest": "1000000", "short_open_interest": "1000000"},
                        "funding": {
                            "interval_seconds": 28800,
                            "next_timestamp": t_1600 / 1000.0,
                            "next": {"annualized_rate": "-0.1752"},
                        },
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_var_rwa_handler)) as c:
        var_mkts = hip3.fetch_variational_rwa_as_hip3_markets(c, hip3_bases={"NVDA"})
    assert len(var_mkts) == 1
    assert var_mkts[0].funding_interval_h == pytest.approx(8.0)
    assert var_mkts[0].next_funding_ms == t_1600

    # Verify HIP-3 paper discrete coupon accrual on Variational leg (short HL 1h + long Variational 8h)
    hl_m = hip3.Hip3BuilderMarket(
        dex="xyz",
        dex_full_name="XYZ",
        full_symbol="xyz:NVDA",
        base_symbol="NVDA",
        mark_px=100.0,
        oracle_px=100.0,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=0.0001,  # 1 bps/h on HL (1h settlement)
        funding_apr_pct=87.6,
        day_vol_usd=10_000_000.0,
        oi_usd=10_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        est_maker_fee_bps=0.30,
        funding_interval_h=1.0,
    )
    var_m = hip3.Hip3BuilderMarket(
        dex="variational",
        dex_full_name="Variational Omni RWA",
        full_symbol="variational:NVDA-PERP",
        base_symbol="NVDA",
        mark_px=100.0,
        oracle_px=100.0,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=-0.0002,  # -2 bps/h -> long receives +2 bps/h * 8h = +16 bps coupon at 16:00 UTC!
        funding_apr_pct=-175.2,
        day_vol_usd=10_000_000.0,
        oi_usd=10_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        est_maker_fee_bps=0.0,
        funding_interval_h=8.0,
        next_funding_ms=t_1600,
    )
    cfg_h3 = hp.Hip3PaperConfig(
        starting_capital_usd=20_000.0,
        max_slots=2,
        slot_notional_usd=5_000.0,
        min_clean_streak=1,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
        entry_apr_pct=10.0,
        enable_variational_rwa=True,
        allowed_dexes=("xyz",),
        block_off_hours_entries=False,
        use_passive_alo=True,
        use_taker_fees=False,
    )
    book = ([(99.99, 500.0)], [(100.01, 500.0)])
    h3_dir = tmp_path / "hip3_var_discrete"
    mock_h3_client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])))
    with mock_h3_client:
        # Open at 09:00 UTC
        r0 = hp.run_hip3_paper_tick(
            mock_h3_client,
            state_dir=h3_dir,
            cfg=cfg_h3,
            now_ms=t_0900,
            markets=[hl_m, var_m],
            book_fetcher=lambda _sym: book,
        )
        assert "NVDA" in r0["state"]["positions"]
        # Tick 09:00 -> 10:00 UTC: HL settles 1h (+$0.50), Variational crosses NO 8h boundary ($0.00!)
        r1 = hp.run_hip3_paper_tick(
            mock_h3_client,
            state_dir=h3_dir,
            cfg=cfg_h3,
            now_ms=t_1000,
            markets=[hl_m, var_m],
            book_fetcher=lambda _sym: book,
        )
        pos1 = r1["state"]["positions"]["NVDA"]
        assert pos1["cum_short_funding_usd"] == pytest.approx(5_000.0 * 0.0001, abs=0.02)
        assert pos1["cum_long_funding_usd"] == pytest.approx(0.0, abs=1e-4)

        # Advance 10:00 -> 15:00 UTC (still no 16:00 boundary -> Variational STILL $0.00)
        r2 = hp.run_hip3_paper_tick(
            mock_h3_client,
            state_dir=h3_dir,
            cfg=cfg_h3,
            now_ms=t_1500,
            markets=[hl_m, var_m],
            book_fetcher=lambda _sym: book,
        )
        assert r2["state"]["positions"]["NVDA"]["cum_long_funding_usd"] == pytest.approx(0.0, abs=1e-4)

        # Tick 15:00 -> 16:00 UTC: crosses 16:00 UTC boundary -> Variational books FULL 8h coupon ($5k * 0.0002 * 8 = +$8.00)!
        r3 = hp.run_hip3_paper_tick(
            mock_h3_client,
            state_dir=h3_dir,
            cfg=cfg_h3,
            now_ms=t_1600,
            markets=[hl_m, var_m],
            book_fetcher=lambda _sym: book,
        )
        assert r3["state"]["positions"]["NVDA"]["cum_long_funding_usd"] == pytest.approx(5_000.0 * 0.0002 * 8.0, abs=0.05)
