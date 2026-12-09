"""Track B Quant Realism unit tests: live borrow rates, empirical markout, USDT/USDC FX."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import paper_tracker as pt
from hl_quant.alpha.markout import (
    MarkoutConfig,
    classify_markout_tier,
    compute_passive_markout_cost_bps,
)
from hl_quant.data.borrow_rates_public import (
    BorrowReserveState,
    clear_borrow_cache,
    evaluate_borrow_gate,
    fetch_defillama_borrow_rates,
    fetch_hypercore_borrow_reserves,
    fetch_live_borrow_reserves,
    parse_hypercore_borrow_reserve_states,
)
from hl_quant.data.fx_usdt_usdc import (
    UsdtUsdcFxQuote,
    clear_fx_cache,
    compute_fx_adjusted_basis_bps,
    fetch_usdt_usdc_fx_rate,
    normalize_cex_l2_book_to_usdc,
    normalize_usdt_price_to_usdc,
)


# --------------------------------------------------------------------------- 1. Live Borrow Rates


def test_parse_hypercore_borrow_reserve_states_handles_multiple_shapes() -> None:
    ts = 1_770_000_000_000

    # Shape A: HyperCore [token_idx, state_dict] with decimal yearly rates & oraclePx
    raw_pairs = [
        [
            1,
            {
                "borrowYearlyRate": "0.085",
                "supplyYearlyRate": "0.042",
                "totalSupplied": "10000",
                "totalBorrowed": "6000",
                "balance": "4000",
                "oraclePx": "25.0",
            },
        ],
        [
            2,
            {
                "coin": "UBTC",
                "borrowAprPct": 6.25,
                "supplyAprPct": 2.10,
                "utilization_pct": 55.0,
                "available_liquidity_usd": 450_000.0,
                "total_borrowed_usd": 550_000.0,
                "total_supplied_usd": 1_000_000.0,
            },
        ],
        ["BAD_ENTRY", "not-a-dict"],
    ]
    parsed_a = parse_hypercore_borrow_reserve_states(
        raw_pairs, ts_ms=ts, token_map={1: "HYPE"}
    )
    assert set(parsed_a) == {"HYPE", "UBTC"}
    hype = parsed_a["HYPE"]
    assert hype.borrow_apr_pct == pytest.approx(8.5)
    assert hype.supply_apr_pct == pytest.approx(4.2)
    assert hype.total_supplied_usd == pytest.approx(250_000.0)
    assert hype.total_borrowed_usd == pytest.approx(150_000.0)
    assert hype.available_liquidity_usd == pytest.approx(100_000.0)
    assert hype.utilization_pct == pytest.approx(60.0)
    assert hype.source == "hypercore"
    assert hype.ts_ms == ts

    # Shape B: Dict keyed by coin inside wrapper key
    raw_wrapped = {
        "reserves": {
            "SOL": {
                "borrowRate": 0.12,
                "supplyRate": 0.05,
                "utilization": 0.72,
                "availableLiquidityUsd": 220_000.0,
                "totalSuppliedUsd": 800_000.0,
            }
        }
    }
    parsed_b = parse_hypercore_borrow_reserve_states(raw_wrapped, ts_ms=ts)
    assert "SOL" in parsed_b
    assert parsed_b["SOL"].borrow_apr_pct == pytest.approx(12.0)
    assert parsed_b["SOL"].utilization_pct == pytest.approx(72.0)

    # Shape C: Defensive against None / junk
    assert parse_hypercore_borrow_reserve_states(None, ts_ms=ts) == {}
    assert parse_hypercore_borrow_reserve_states([{"coin": "X", "borrowYearlyRate": "nan"}], ts_ms=ts) == {}


def test_evaluate_borrow_gate_fail_closed_utilization_liquidity_and_staleness() -> None:
    now_ms = 1_770_000_000_000
    reserves = {
        "HYPE": BorrowReserveState(
            coin="HYPE",
            borrow_apr_pct=9.4,
            supply_apr_pct=4.1,
            utilization_pct=70.0,
            available_liquidity_usd=250_000.0,
            total_borrowed_usd=583_333.0,
            total_supplied_usd=833_333.0,
            source="hypercore",
            ts_ms=now_ms - 30_000,
        ),
        "SQUEEZE": BorrowReserveState(
            coin="SQUEEZE",
            borrow_apr_pct=45.0,
            supply_apr_pct=30.0,
            utilization_pct=88.5,
            available_liquidity_usd=180_000.0,
            total_borrowed_usd=1_385_000.0,
            total_supplied_usd=1_565_000.0,
            source="hypercore",
            ts_ms=now_ms - 10_000,
        ),
        "THIN": BorrowReserveState(
            coin="THIN",
            borrow_apr_pct=7.0,
            supply_apr_pct=2.0,
            utilization_pct=50.0,
            available_liquidity_usd=35_000.0,
            total_borrowed_usd=35_000.0,
            total_supplied_usd=70_000.0,
            source="hypercore",
            ts_ms=now_ms - 10_000,
        ),
        "STALE": BorrowReserveState(
            coin="STALE",
            borrow_apr_pct=6.0,
            supply_apr_pct=2.0,
            utilization_pct=40.0,
            available_liquidity_usd=500_000.0,
            total_borrowed_usd=333_000.0,
            total_supplied_usd=833_000.0,
            source="hypercore",
            ts_ms=now_ms - 900_000,  # 15m old > 600s
        ),
        "BTC": BorrowReserveState(
            coin="BTC",
            borrow_apr_pct=4.2,
            supply_apr_pct=1.5,
            utilization_pct=55.0,
            available_liquidity_usd=900_000.0,
            total_borrowed_usd=1_100_000.0,
            total_supplied_usd=2_000_000.0,
            source="hypercore",
            ts_ms=now_ms - 5_000,
        ),
    }

    # Fresh & healthy -> pass with live rate
    ok = evaluate_borrow_gate("HYPE", 25_000.0, reserves, now_ms=now_ms)
    assert ok.blocked is False
    assert ok.block_reason is None
    assert ok.borrow_apr_pct == pytest.approx(9.4)
    assert ok.utilization_pct == pytest.approx(70.0)
    assert ok.source == "hypercore"

    # Bridge alias UBTC -> BTC
    alias_ok = evaluate_borrow_gate("UBTC", 25_000.0, reserves, now_ms=now_ms)
    assert alias_ok.blocked is False
    assert alias_ok.borrow_apr_pct == pytest.approx(4.2)

    # Utilization >= 85% -> fail-closed
    hi_util = evaluate_borrow_gate("SQUEEZE", 10_000.0, reserves, max_utilization_pct=85.0, now_ms=now_ms)
    assert hi_util.blocked is True
    assert hi_util.block_reason is not None and "borrow_utilization_high" in hi_util.block_reason

    # Available liquidity < min_available_usd -> fail-closed
    thin = evaluate_borrow_gate("THIN", 10_000.0, reserves, min_available_usd=50_000.0, now_ms=now_ms)
    assert thin.blocked is True
    assert thin.block_reason is not None and "borrow_liquidity_low" in thin.block_reason

    # Notional exceeds available liquidity even when above min_available_usd
    too_big = evaluate_borrow_gate("HYPE", 300_000.0, reserves, min_available_usd=50_000.0, now_ms=now_ms)
    assert too_big.blocked is True
    assert too_big.block_reason is not None and "borrow_liquidity_low" in too_big.block_reason

    # Stale reserve -> blocked when fail_closed_on_missing=True, fallback when False
    stale_blocked = evaluate_borrow_gate("STALE", 10_000.0, reserves, max_age_s=600.0, now_ms=now_ms, fail_closed_on_missing=True)
    assert stale_blocked.blocked is True
    assert stale_blocked.block_reason == "borrow_reserve_stale"

    stale_fb = evaluate_borrow_gate("STALE", 10_000.0, reserves, max_age_s=600.0, now_ms=now_ms, fail_closed_on_missing=False)
    assert stale_fb.blocked is False
    assert stale_fb.borrow_apr_pct == pytest.approx(5.0)

    # Missing reserve -> blocked when fail_closed_on_missing=True
    miss_blocked = evaluate_borrow_gate("DOGE", 10_000.0, reserves, now_ms=now_ms, fail_closed_on_missing=True)
    assert miss_blocked.blocked is True
    assert miss_blocked.block_reason == "borrow_reserve_missing"


def test_fetch_borrow_reserves_http_mock_cache_and_defillama_fallback(tmp_path: Path) -> None:
    clear_borrow_cache()
    now_ms = 1_770_000_000_000
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url}")
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("type") == "allBorrowLendReserveStates":
                return httpx.Response(
                    200,
                    json=[[0, {"borrowYearlyRate": "0.075", "supplyYearlyRate": "0.03", "totalSupplied": "500000", "totalBorrowed": "250000", "oraclePx": "1.0"}]],
                )
            if body.get("type") == "spotMeta":
                return httpx.Response(200, json={"tokens": [{"index": 0, "name": "USDC"}]})
        return httpx.Response(404)

    cache_file = tmp_path / "borrow_cache.json"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res1 = fetch_hypercore_borrow_reserves(
            client, cache_path=cache_file, max_age_s=300.0, now_ms=now_ms, use_cache=True
        )
        assert "USDC" in res1
        assert res1["USDC"].borrow_apr_pct == pytest.approx(7.5)
        assert cache_file.is_file()
        n_calls_after_first = len(calls)

        # Second call within TTL hits memory cache -> zero extra HTTP calls
        res2 = fetch_hypercore_borrow_reserves(
            client, cache_path=cache_file, max_age_s=300.0, now_ms=now_ms + 10_000, use_cache=True
        )
        assert res2["USDC"].borrow_apr_pct == pytest.approx(7.5)
        assert len(calls) == n_calls_after_first

        # Clear memory cache -> hits disk cache -> still zero extra HTTP calls
        clear_borrow_cache()
        res3 = fetch_hypercore_borrow_reserves(
            client, cache_path=cache_file, max_age_s=300.0, now_ms=now_ms + 20_000, use_cache=True
        )
        assert res3["USDC"].borrow_apr_pct == pytest.approx(7.5)
        assert len(calls) == n_calls_after_first

    # DeFiLlama fallback when HyperCore returns 503
    def _fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(503, text="down")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "project": "hyperlend",
                        "symbol": "HYPE",
                        "apyBaseBorrow": 10.2,
                        "apyBase": 4.0,
                        "totalSupplyUsd": 1_000_000.0,
                        "totalBorrowUsd": 620_000.0,
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_fallback_handler)) as client:
        fb_direct = fetch_defillama_borrow_rates(client, now_ms=now_ms)
        assert fb_direct["HYPE"].borrow_apr_pct == pytest.approx(10.2)
        assert fb_direct["HYPE"].utilization_pct == pytest.approx(62.0)

        live_fb = fetch_live_borrow_reserves(client, allow_defillama_fallback=True, now_ms=now_ms, use_cache=False)
        assert "HYPE" in live_fb
        assert live_fb["HYPE"].source == "defillama:hyperlend"


def test_hl_spot_perp_arb_live_borrow_rate_and_utilization_gate(tmp_path: Path) -> None:
    ts_ms = 1_770_000_000_000
    markets = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 25.0,
            "perp_mark_px": 25.0,
            "perp_oracle_px": 25.0,
            "funding_rate_h": -40.0 / (spa.HOURS_PER_YEAR * 100.0),  # -40% APR -> reverse carry
            "spot_day_vol_usd": 10_000_000.0,
            "perp_day_vol_usd": 50_000_000.0,
            "perp_oi_usd": 20_000_000.0,
        }
    ]

    def _book(_coin: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return ([(24.999, 50_000.0)], [(25.001, 50_000.0)])

    # 1) Live borrow reserve healthy -> applies 11.5% APR and records source & utilization
    healthy_reserves = {
        "HYPE": BorrowReserveState(
            coin="HYPE",
            borrow_apr_pct=11.5,
            supply_apr_pct=5.0,
            utilization_pct=68.0,
            available_liquidity_usd=500_000.0,
            total_borrowed_usd=1_062_500.0,
            total_supplied_usd=1_562_500.0,
            source="hypercore",
            ts_ms=ts_ms - 5_000,
        )
    }
    cfg = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        use_live_borrow_rates=True,
        max_borrow_utilization_pct=85.0,
        min_borrow_available_usd=50_000.0,
        borrow_fail_closed_on_missing=True,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        min_clean_streak=1,
    )
    snap_ok = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=ts_ms,
        borrow_reserves=healthy_reserves,
    )
    opp_ok = snap_ok.opportunities[0]
    assert opp_ok.direction == "reverse"
    assert opp_ok.eligible is True
    assert opp_ok.borrow_apr_pct == pytest.approx(11.5)
    assert opp_ok.borrow_rate_source == "hypercore"
    assert opp_ok.borrow_utilization_pct == pytest.approx(68.0)

    # Tick opens reverse position and records borrow_rate_source & borrow_utilization_pct
    res_tick = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "ok_run",
        cfg=cfg,
        now_ms=ts_ms,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(8.0, 100_000_000.0),
        borrow_reserves=healthy_reserves,
    )
    assert res_tick["status"] == "ok"
    pos = res_tick["state"]["positions"]["HYPE"]
    assert pos["direction"] == "reverse"
    assert pos["borrow_apr_pct"] == pytest.approx(11.5)
    assert pos["borrow_rate_source"] == "hypercore"
    assert pos["borrow_utilization_pct"] == pytest.approx(68.0)
    assert res_tick["trades_this_tick"][0]["borrow_rate_source"] == "hypercore"
    assert res_tick["trades_this_tick"][0]["borrow_utilization_pct"] == pytest.approx(68.0)

    # 2) High utilization (>=85%) -> blocked fail-closed in scan and tick
    high_util_reserves = {
        "HYPE": BorrowReserveState(
            coin="HYPE",
            borrow_apr_pct=11.5,
            supply_apr_pct=5.0,
            utilization_pct=91.0,
            available_liquidity_usd=200_000.0,
            total_borrowed_usd=2_022_000.0,
            total_supplied_usd=2_222_000.0,
            source="hypercore",
            ts_ms=ts_ms - 5_000,
        )
    }
    snap_blocked = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(8.0, 100_000_000.0),
        now_ms=ts_ms,
        borrow_reserves=high_util_reserves,
    )
    opp_blk = snap_blocked.opportunities[0]
    assert opp_blk.eligible is False
    assert "live_borrow_blocked:borrow_utilization_high" in opp_blk.reject_reason
    assert opp_blk.borrow_utilization_pct == pytest.approx(91.0)


# --------------------------------------------------------------------------- 2. Empirical Markout Model


def test_empirical_markout_model_tiers_horizons_vol_and_spread() -> None:
    # Tier classification
    assert classify_markout_tier("BTC") == "major"
    assert classify_markout_tier("hype") == "major"
    assert classify_markout_tier("UBTC") == "major"
    assert classify_markout_tier("DOGE") == "alt"
    assert classify_markout_tier("xyz:NVDA") == "hip3"
    assert classify_markout_tier("para:GOLD") == "hip3"

    # Exact 30s and 60s baselines for majors
    btc_30 = compute_passive_markout_cost_bps("BTC", maker_fee_bps=1.5, horizon_s=30)
    btc_60 = compute_passive_markout_cost_bps("BTC", maker_fee_bps=1.5, horizon_s=60)
    hype_60 = compute_passive_markout_cost_bps("HYPE", maker_fee_bps=1.5, horizon_s=60)
    assert btc_30.adverse_markout_bps == pytest.approx(3.0)
    assert btc_30.effective_passive_cost_bps == pytest.approx(4.5)
    assert btc_60.adverse_markout_bps == pytest.approx(3.8)
    assert btc_60.effective_passive_cost_bps == pytest.approx(5.3)
    assert hype_60.adverse_markout_bps == pytest.approx(3.8)

    # Alt and HIP-3 tier scaling
    alt_60 = compute_passive_markout_cost_bps("DOGE", maker_fee_bps=1.5, horizon_s=60)
    hip3_60 = compute_passive_markout_cost_bps("xyz:NVDA", maker_fee_bps=1.5, horizon_s=60)
    assert alt_60.tier == "alt"
    assert hip3_60.tier == "hip3"
    assert alt_60.adverse_markout_bps == pytest.approx(3.8 * 1.45, rel=1e-4)
    assert hip3_60.adverse_markout_bps == pytest.approx(3.8 * 1.65, rel=1e-4)
    assert btc_60.adverse_markout_bps < alt_60.adverse_markout_bps < hip3_60.adverse_markout_bps

    # Horizon, realized vol, and half-spread monotonicity + cap
    btc_15 = compute_passive_markout_cost_bps("BTC", horizon_s=15)
    btc_45 = compute_passive_markout_cost_bps("BTC", horizon_s=45)
    btc_120 = compute_passive_markout_cost_bps("BTC", horizon_s=120)
    assert btc_15.adverse_markout_bps < btc_30.adverse_markout_bps < btc_45.adverse_markout_bps < btc_60.adverse_markout_bps < btc_120.adverse_markout_bps

    low_vol = compute_passive_markout_cost_bps("ETH", horizon_s=60, realized_vol_ann_pct=30.0)
    base_vol = compute_passive_markout_cost_bps("ETH", horizon_s=60, realized_vol_ann_pct=60.0)
    hi_vol = compute_passive_markout_cost_bps("ETH", horizon_s=60, realized_vol_ann_pct=120.0)
    assert low_vol.adverse_markout_bps < base_vol.adverse_markout_bps < hi_vol.adverse_markout_bps
    assert base_vol.adverse_markout_bps == pytest.approx(3.8)

    wide_sp = compute_passive_markout_cost_bps("ETH", horizon_s=60, half_spread_bps=10.0)
    assert wide_sp.adverse_markout_bps == pytest.approx(3.8 + 0.20 * 10.0)

    capped = compute_passive_markout_cost_bps(
        "xyz:NVDA",
        horizon_s=600,
        realized_vol_ann_pct=400.0,
        half_spread_bps=80.0,
        config=MarkoutConfig(max_markout_bps=25.0),
    )
    assert capped.adverse_markout_bps == pytest.approx(25.0)


def _mini_wide_market(coin: str = "BTC", n_hours: int = 8) -> af.WideMarket:
    base_ms = 1_760_000_000_000
    hours = np.array([base_ms + i * 3_600_000 for i in range(n_hours)], dtype=np.int64)
    idx = pd.Index(hours)
    px = pd.DataFrame({coin: [100_000.0] * n_hours}, index=idx)
    zeros = pd.DataFrame({coin: [0.0] * n_hours}, index=idx)
    ntl = pd.DataFrame({coin: [1_000_000.0] * n_hours}, index=idx)
    return af.WideMarket(
        hours=hours,
        coins=[coin],
        hl_close=px,
        hl_ret_next=zeros,
        hl_fund_next=zeros,
        hl_rate_h=zeros,
        hl_notional=ntl,
        bybit_close=px,
        bybit_ret_next=zeros,
        bybit_fund_next=zeros,
        bybit_rate_h=zeros,
        bybit_notional=ntl,
        binance_close=px,
        binance_ret_next=zeros,
        binance_fund_next=zeros,
        binance_rate_h=zeros,
        binance_notional=ntl,
        okx_close=px,
        okx_ret_next=zeros,
        okx_fund_next=zeros,
        okx_rate_h=zeros,
        okx_notional=ntl,
    )


def test_paper_tracker_passive_markout_deduction_and_backward_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    market = _mini_wide_market("BTC")
    quotes = {
        "BTC": pt.L2Quote(
            coin="BTC",
            best_bid=99_990.0,
            best_ask=100_010.0,
            mid_px=100_000.0,
            spread_bps=2.0,
            top5_bid_usd=500_000.0,
            top5_ask_usd=500_000.0,
        )
    }

    monkeypatch.setattr(
        pt,
        "compute_latest_target_positions",
        lambda m, s: {"BTC": {"hl_weight": 0.50, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""}},
    )

    # Legacy default (enable_passive_markout=False): 1.5 bps maker + 0.5*2 bps spread = 2.5 bps on $50k = $12.50
    res_legacy = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "legacy",
        sleeves=[],
        starting_capital_usd=100_000.0,
        hl_fee_bps=1.5,
        l2_spread_fraction=0.5,
        enable_passive_markout=False,
    )
    assert res_legacy["cost_pnl_usd"] == pytest.approx(-12.5)
    assert res_legacy["adverse_markout_usd"] == pytest.approx(0.0)

    # Markout enabled (60s horizon): BTC base 3.8 + 0.20 * (half_spread=1.0) = 4.0 bps -> $20.00 extra cost
    res_mk = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "markout",
        sleeves=[],
        starting_capital_usd=100_000.0,
        hl_fee_bps=1.5,
        l2_spread_fraction=0.5,
        enable_passive_markout=True,
        markout_horizon_s=60,
    )
    expected_mk_bps = compute_passive_markout_cost_bps("BTC", maker_fee_bps=1.5, horizon_s=60, half_spread_bps=1.0).adverse_markout_bps
    expected_mk_usd = 100_000.0 * 0.50 * expected_mk_bps / 1e4
    assert expected_mk_bps == pytest.approx(4.0)
    assert res_mk["adverse_markout_usd"] == pytest.approx(expected_mk_usd, abs=1e-4)
    assert res_mk["cost_pnl_usd"] == pytest.approx(-12.5 - expected_mk_usd, abs=1e-4)
    assert res_mk["equity_usd"] == pytest.approx(res_legacy["equity_usd"] - expected_mk_usd, abs=1e-4)

    # Persisted in state.json position & trades.parquet
    st = json.loads((tmp_path / "markout" / "state.json").read_text(encoding="utf-8"))
    assert st["positions"]["BTC"]["adverse_markout_bps"] == pytest.approx(expected_mk_bps)
    assert st["positions"]["BTC"]["adverse_markout_usd"] == pytest.approx(expected_mk_usd)
    assert st["cum_adverse_markout_usd"] == pytest.approx(expected_mk_usd)
    trades_df = pd.read_parquet(tmp_path / "markout" / "trades.parquet")
    assert float(trades_df.iloc[0]["adverse_markout_bps"]) == pytest.approx(expected_mk_bps)
    assert float(trades_df.iloc[0]["adverse_markout_usd"]) == pytest.approx(expected_mk_usd)


# --------------------------------------------------------------------------- 3. USDT/USDC FX Normalization


def test_usdt_usdc_fx_median_outlier_filter_fallback_and_basis_math() -> None:
    clear_fx_cache()
    now_ms = 1_770_000_000_000

    # 3 healthy venues -> exact median
    def _ok_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "binance" in host:
            return httpx.Response(200, json={"symbol": "USDCUSDT", "bidPrice": "1.0013", "askPrice": "1.0015"})
        if "okx" in host:
            return httpx.Response(200, json={"data": [{"bidPx": "1.0015", "askPx": "1.0017"}]})
        if "bybit" in host:
            return httpx.Response(200, json={"result": {"list": [{"bid1Price": "1.0014", "ask1Price": "1.0016"}]}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_ok_handler)) as client:
        q = fetch_usdt_usdc_fx_rate(client=client, now_ms=now_ms)
    assert q.is_fallback is False
    assert set(q.sources) == {"binance", "okx", "bybit"}
    assert q.usdt_per_usdc == pytest.approx(1.0015, abs=1e-6)
    assert q.usdc_per_usdt == pytest.approx(1.0 / 1.0015, abs=1e-6)
    assert q.peg_deviation_bps == pytest.approx(15.0, abs=1e-2)

    # Outlier outside [0.98, 1.02] filtered out cleanly
    def _outlier_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "binance" in host:
            return httpx.Response(200, json={"bidPrice": "0.9984", "askPrice": "0.9986"})
        if "okx" in host:
            return httpx.Response(200, json={"data": [{"bidPx": "1.5000", "askPx": "1.5100"}]})  # glitch
        if "bybit" in host:
            return httpx.Response(200, json={"result": {"list": [{"bid1Price": "0.9986", "ask1Price": "0.9988"}]}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_outlier_handler)) as client:
        q_out = fetch_usdt_usdc_fx_rate(client=client, now_ms=now_ms)
    assert q_out.is_fallback is False
    assert "okx" not in q_out.sources
    assert q_out.usdt_per_usdc == pytest.approx(0.9986, abs=1e-6)
    assert q_out.peg_deviation_bps == pytest.approx(-14.0, abs=1e-2)

    # Offline / all 503 -> clean fallback to 1.0
    def _down_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="offline")

    with httpx.Client(transport=httpx.MockTransport(_down_handler)) as client:
        q_fb = fetch_usdt_usdc_fx_rate(client=client, now_ms=now_ms)
    assert q_fb.is_fallback is True
    assert q_fb.usdt_per_usdc == pytest.approx(1.0)
    assert q_fb.usdc_per_usdt == pytest.approx(1.0)
    assert q_fb.peg_deviation_bps == pytest.approx(0.0)
    assert q_fb.sources == {}

    # Phantom 15 bps spread elimination
    hl_usdc = 100_000.0
    cex_usdt = 100_150.0  # identical economic price when 1 USDC = 1.0015 USDT
    raw_phantom_bps = (hl_usdc - cex_usdt) / cex_usdt * 1e4
    assert raw_phantom_bps == pytest.approx(-14.9775, abs=0.05)
    assert normalize_usdt_price_to_usdc(cex_usdt, q) == pytest.approx(100_000.0, abs=1e-3)
    assert compute_fx_adjusted_basis_bps(hl_usdc, cex_usdt, q, short_hl=True) == pytest.approx(0.0, abs=1e-2)
    assert compute_fx_adjusted_basis_bps(hl_usdc, cex_usdt, q, short_hl=False) == pytest.approx(0.0, abs=1e-2)

    # L2 book price normalization preserves base coin size
    nb, na = normalize_cex_l2_book_to_usdc([(100_150.0, 2.5)], [(100_160.0, 3.0)], q)
    assert nb[0][0] == pytest.approx(100_000.0, abs=1e-2)
    assert nb[0][1] == pytest.approx(2.5)
    assert na[0][0] == pytest.approx(100_160.0 / 1.0015, abs=1e-2)
    assert na[0][1] == pytest.approx(3.0)


def test_hl_cex_dex_paper_eliminates_phantom_usdt_usdc_basis_and_records_fx(tmp_path: Path) -> None:
    ts_ms = 1_770_000_000_000
    hl_px = 100_000.0
    fx_rate = 1.0015  # 15 bps USDC premium -> Binance USDT quotes 100,150 for exact parity
    cex_px_usdt = hl_px * fx_rate

    hl_quotes = {
        "BTC": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="BTC",
            raw_symbol="BTC",
            mark_px=hl_px,
            oracle_px=hl_px,
            funding_rate_h=150.0 / (cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=150.0,
            day_vol_usd=500_000_000.0,
            oi_usd=200_000_000.0,
            spread_bps=0.2,
        )
    }
    cex_quotes = {
        "binance": {
            "BTC": cds.DexMarketQuote(
                dex="binance",
                coin="BTC",
                raw_symbol="BTCUSDT",
                mark_px=cex_px_usdt,
                oracle_px=cex_px_usdt,
                funding_rate_h=10.0 / (cds.HOURS_PER_YEAR * 100.0),
                funding_apr_pct=10.0,
                day_vol_usd=900_000_000.0,
                oi_usd=500_000_000.0,
                spread_bps=0.2,
            )
        },
        "deribit_usdc": {
            "BTC": cds.DexMarketQuote(
                dex="deribit_usdc",
                coin="BTC",
                raw_symbol="BTC_USDC-PERPETUAL",
                mark_px=hl_px,
                oracle_px=hl_px,
                funding_rate_h=145.0 / (cds.HOURS_PER_YEAR * 100.0),
                funding_apr_pct=145.0,
                day_vol_usd=100_000_000.0,
                oi_usd=50_000_000.0,
                spread_bps=0.2,
            )
        },
    }

    def _books(venue: str, _sym: str, _coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if venue == "hyperliquid":
            return ([(99_999.0, 5.0)], [(100_001.0, 5.0)])
        if venue == "binance":
            return ([(cex_px_usdt - 1.0, 5.0)], [(cex_px_usdt + 1.0, 5.0)])
        return ([(99_999.0, 5.0)], [(100_001.0, 5.0)])

    cfg = cdp.CexDexPaperConfig(
        enabled_cex_venues=("binance", "deribit_usdc"),
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        min_exec_basis_bps=-3.0,
        max_payback_hours=24.0,  # Passes at ~0 bps FX-adjusted basis (~20h), fails at -15 bps phantom basis (~35h)
        use_passive_alo=False,
        use_hl_maker_fee=False,
        use_maker_fees=False,
        entry_mode="taker",
    )

    # Without FX normalization: raw -15 bps phantom basis inflates payback above 4h and rejects entry
    res_no_fx = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "no_fx",
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_books,
    )
    assert "BTC" not in res_no_fx["state"]["positions"]
    assert res_no_fx["state"]["usdt_usdc_fx_rate"] == pytest.approx(1.0)
    assert res_no_fx["state"]["fx_peg_deviation_bps"] == pytest.approx(0.0)

    # With live FX quote (1.0015): phantom 15 bps basis vanishes -> entry opens cleanly at ~0 bps basis
    fx_q = UsdtUsdcFxQuote(
        usdt_per_usdc=fx_rate,
        usdc_per_usdt=round(1.0 / fx_rate, 8),
        peg_deviation_bps=15.0,
        sources={"binance": fx_rate, "okx": fx_rate, "bybit": fx_rate},
        is_fallback=False,
        ts_ms=ts_ms,
    )
    res_fx = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "with_fx",
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_books,
        usdt_usdc_fx=fx_q,
    )
    assert "BTC" in res_fx["state"]["positions"]
    pos = res_fx["state"]["positions"]["BTC"]
    assert pos["cex_venue"] == "binance"
    assert abs(pos["entry_exec_basis_bps"]) < 0.5
    assert pos["last_cex_px"] == pytest.approx(hl_px, abs=1e-2)
    assert res_fx["state"]["usdt_usdc_fx_rate"] == pytest.approx(1.0015)
    assert res_fx["state"]["fx_peg_deviation_bps"] == pytest.approx(15.0)

    # Snapshot metadata records FX rate and peg deviation; Deribit USDC stays unscaled
    snap = json.loads((tmp_path / "with_fx" / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["usdt_usdc_fx_rate"] == pytest.approx(1.0015)
    assert snap["fx_peg_deviation_bps"] == pytest.approx(15.0)
    deribit_rows = [c for c in snap["candidates"] if c["cex_venue"] == "deribit_usdc"]
    assert len(deribit_rows) == 1
    assert deribit_rows[0]["cex_mark_px"] == pytest.approx(hl_px)
