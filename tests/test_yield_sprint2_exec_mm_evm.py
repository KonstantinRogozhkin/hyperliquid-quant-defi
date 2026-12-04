from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec
from scripts.analytics import run_hl_mm_paper_tick as mm_cli


def test_cross_dex_hysteresis_uses_neg_carry_streak_not_hours_held(tmp_path: Path) -> None:
    """Positions held >5h must NOT close on a 1-tick negative touch (-0.4% or -4% EWMA)."""
    t0 = 1_796_000_000_000
    state_dir = tmp_path / "cross_dex"

    def _book(_venue: str, _sym: str, _coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return [(99.99, 50_000.0)], [(100.01, 50_000.0)]

    cfg = cdp.CrossDexPaperConfig(
        entry_apr_pct=35.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-15.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=1.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        exit_review_window_hours=24.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
    )

    hl_open = {"LIT": cds.DexMarketQuote("hyperliquid", "LIT", "LIT", 100.0, 0.0005, 60.0, 20_000_000.0, 10_000_000.0, 1.0)}
    lt_open = {"LIT": cds.DexMarketQuote("lighter", "LIT", "LIT", 100.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0)}

    r0 = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_open,
        lighter_quotes=lt_open,
        extended_quotes={},
        book_fetcher=_book,
    )
    assert "LIT" in r0["state"]["positions"]

    # Hold profitably for 10 hours (hours_held = 10h >= hysteresis_min_neg_hours = 5h)
    r1 = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 10 * 3_600_000,
        hl_quotes=hl_open,
        lighter_quotes=lt_open,
        extended_quotes={},
        book_fetcher=_book,
    )
    assert r1["state"]["positions"]["LIT"]["hours_held"] >= 10.0

    # Single 1h dip to -6.0% APR: hours_held is 11h (>= 5h), but neg_carry_streak_hours is only 1h!
    hl_dip = {"LIT": cds.DexMarketQuote("hyperliquid", "LIT", "LIT", 100.0, -0.00007, -6.0, 20_000_000.0, 10_000_000.0, 1.0)}
    r2 = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 11 * 3_600_000,
        hl_quotes=hl_dip,
        lighter_quotes=lt_open,
        extended_quotes={},
        book_fetcher=_book,
    )
    assert "LIT" in r2["state"]["positions"]
    assert r2["tick"]["closed_count"] == 0

    # Sustained negative inversion (-28% APR, below -35% opposite entry threshold) across >= 5 consecutive hours triggers hysteresis exit
    hl_deep = {"LIT": cds.DexMarketQuote("hyperliquid", "LIT", "LIT", 100.0, -0.00032, -28.0, 20_000_000.0, 10_000_000.0, 1.0)}
    for h_step in range(12, 18):
        r_last = cdp.run_cross_dex_paper_tick(
            None,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=t0 + h_step * 3_600_000,
            hl_quotes=hl_deep,
            lighter_quotes=lt_open,
            extended_quotes={},
            book_fetcher=_book,
        )
    assert "LIT" not in r_last["state"]["positions"]


def test_hip3_growth_mode_alo_fee_and_two_tier_exit_hysteresis(tmp_path: Path) -> None:
    """HIP-3 Growth Mode uses 0.30 bps/leg ALO maker fee (1.2 bps RT) and suppresses 1-tick negative flips."""
    # Monday 15:00 UTC -> NY_REGULAR session
    t0 = 1_764_601_200_000
    state_dir = tmp_path / "hip3"

    def _mk_markets(short_apr: float, long_apr: float) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket(
                "xyz",
                "TradeXYZ",
                "xyz:NVDA",
                "NVDA",
                140.0,
                140.0,
                0.0,
                short_apr / (8760.0 * 100.0),
                short_apr,
                8_000_000.0,
                5_000_000.0,
                False,
                20,
                growth_mode=True,
            ),
            hip3.Hip3BuilderMarket(
                "io",
                "IOBuilder",
                "io:NVDA",
                "NVDA",
                140.0,
                140.0,
                0.0,
                long_apr / (8760.0 * 100.0),
                long_apr,
                8_000_000.0,
                5_000_000.0,
                False,
                20,
                growth_mode=True,
            ),
        ]

    books = {
        "xyz:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)]),
        "io:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)]),
    }
    cfg = hp.Hip3PaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        use_taker_fees=False,
        use_passive_alo=True,
        require_growth_mode=True,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        exit_confirm_ticks=3,
        min_negative_exit_ticks=3,
        exit_review_window_hours=24.0,
        block_off_hours_entries=False,
        defer_off_hours_soft_exits=False,
    )

    r_open = hp.run_hip3_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        markets=_mk_markets(35.0, 0.0),
        book_fetcher=lambda s: books[s],
    )
    pos = r_open["state"]["positions"]["NVDA"]
    # 0.30 bps + 0.30 bps = 0.60 bps entry (1.20 bps round-trip instead of 10 bps taker!)
    assert pos["entry_fee_bps"] == pytest.approx(0.60)
    assert pos["entry_payback_hours"] < 7.0

    # 1-tick mild negative dip (-5% APR) does NOT close the position
    r_dip = hp.run_hip3_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        markets=_mk_markets(-5.0, 0.0),
        book_fetcher=lambda s: books[s],
    )
    assert "NVDA" in r_dip["state"]["positions"]

    # Sustained negative inversion (-18% APR, below 20% opposite entry threshold) across >= 5h closes cleanly via ALO
    for h_step in range(2, 8):
        r_exit = hp.run_hip3_paper_tick(
            None,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=t0 + h_step * 3_600_000,
            markets=_mk_markets(-18.0, 0.0),
            book_fetcher=lambda s: books[s],
        )
    assert "NVDA" not in r_exit["state"]["positions"]


def test_mm_fee_scaled_min_book_spread_unpauses_hip3_growth_and_preserves_tier0_floor(tmp_path: Path) -> None:
    """xyz:ANT at 1.80 bps (> 1.10 bps Growth Mode floor) quotes, while Tier-0 DOGE at 3.0 bps halts."""
    params = mm.ASParams.retargeted_hip3_growth()

    # xyz:ANT at 1.80 bps spread (> 2 * 0.30 + 0.5 = 1.10 bps) -> unpaused!
    ant_mid = 100.0
    ant_half = ant_mid * 0.90 * 1e-4  # 1.80 bps total spread
    ant_book = mm.L2BookSnapshot(
        coin="xyz:ANT",
        observed_ms=1_796_000_000_000,
        best_bid=ant_mid - ant_half,
        best_ask=ant_mid + ant_half,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=ant_mid,
        microprice=ant_mid,
        book_spread_bps=1.80,
    )
    dec_ant = mm.compute_as_quotes(
        ant_book,
        AssetSpec("xyz:ANT", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=params,
    )
    assert dec_ant.halt_reason is None
    assert dec_ant.bid_px is not None and dec_ant.ask_px is not None

    # xyz:ANT below 1.10 bps (0.90 bps) -> compressed_book_spread halt
    ant_ultra_tight = mm.L2BookSnapshot(
        coin="xyz:ANT",
        observed_ms=1_796_000_000_000,
        best_bid=99.9955,
        best_ask=100.0045,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=0.90,
    )
    dec_tight = mm.compute_as_quotes(
        ant_ultra_tight,
        AssetSpec("xyz:ANT", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=params,
    )
    assert dec_tight.halt_reason is not None and dec_tight.halt_reason.startswith("compressed_book_spread:")

    # Paper tick on xyz:ANT (1.80 bps) vs DOGE (3.00 bps): xyz:ANT active, DOGE paused!
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:ANT", "DOGE"),
        snapshots={
            "xyz:ANT": ([(99.991, 50.0)], [(100.009, 50.0)]),  # 1.80 bps
            "DOGE": ([(0.99985, 5000.0)], [(1.00015, 5000.0)]),  # 3.00 bps
        },
        params=params,
        now_ms=1_796_000_000_000,
    )
    assert res["summaries"]["xyz:ANT"]["paused"] is False
    assert res["summaries"]["DOGE"]["paused"] is True
    assert str(res["summaries"]["DOGE"]["halt_reason"]).startswith("compressed_book_spread:")


def test_mm_inventory_unloading_quote_stays_near_bbo_while_toxic_side_widens() -> None:
    """Holding >= 1 lot long keeps unloading ask <= 1.8 bps while toxic accumulating bid widens."""
    params = mm.ASParams.retargeted_hip3_growth(base_order_usd=30.0, max_quoting_half_spread_bps=8.0)
    book = mm.L2BookSnapshot(
        coin="xyz:NVDA",
        observed_ms=1_796_000_000_000,
        best_bid=99.90,
        best_ask=100.10,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=2.0,
    )
    # 1 lot long ($30 = 0.30 units at $100) under negative rolling markout (-7 bps) & depth toxicity (4.5 bps)
    dec = mm.compute_as_quotes(
        book,
        AssetSpec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.30,
        sigma_tau_bps=6.0,
        params=params,
        rolling_markout_5s_bps=-7.0,
        depth_toxicity_bps=4.5,
    )
    assert dec.halt_reason is None
    assert dec.ask_half_spread_bps <= 1.80
    assert dec.bid_half_spread_bps > dec.ask_half_spread_bps + 2.0


def test_mm_cex_fallback_chain_hip3_lead_and_tkan_micro_burst(tmp_path: Path) -> None:
    """HTTP 451 on fapi.binance.com falls back to Binance Vision CDN; T-KAN micro-burst warms lag buffer & +5s IC."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "imbalance1": rng.uniform(-0.8, 0.8, size=180),
            "imbalance5": rng.uniform(-0.8, 0.8, size=180),
            "micro_disp_bps": rng.normal(0.0, 1.0, size=180),
            "spread_bps": rng.uniform(2.0, 6.0, size=180),
        }
    )
    y = 4.0 * df["imbalance1"].to_numpy() + 2.0 * df["imbalance5"].to_numpy()
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4), max_pred_bps=8.0)
    x_mat, names = fc.build_lagged_matrix(df)
    fc.fit(x_mat, y, feature_names=names)

    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "tkan_models.json").write_text(json.dumps({"xyz:ANT": fc.to_dict()}), encoding="utf-8")

    step_counter = {"n": 0}

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "fapi.binance.com" in url:
            return httpx.Response(451, json={"msg": "Service unavailable from restricted location"})
        if "data-api.binance.vision" in url:
            return httpx.Response(200, json=[{"symbol": "PENDLEUSDT", "bidPrice": "5.10", "askPrice": "5.12"}])
        if url.endswith("/info"):
            body = json.loads(req.content)
            if body.get("type") == "perpDexs":
                return httpx.Response(200, json=[{"name": "xyz", "fullName": "TradeXYZ"}, {"name": "io", "fullName": "IO"}])
            if body.get("type") == "metaAndAssetCtxs":
                dex = body.get("dex")
                px = "100.00" if dex == "xyz" else "100.05"
                return httpx.Response(
                    200,
                    json=[
                        {"universe": [{"name": f"{dex}:ANT", "szDecimals": 2, "maxLeverage": 10, "growthMode": "enabled"}]},
                        [{"markPx": px, "oraclePx": "100.02", "funding": "0.00001", "dayNtlVlm": "5000000", "openInterest": "10000"}],
                    ],
                )
            if body.get("type") == "l2Book":
                step_counter["n"] += 1
                k = step_counter["n"]
                obs_ms = 1_796_000_000_000 + (k * 250 if k < 6 else 6_500)
                mid = 100.0 + 0.02 * k
                bid_sz = 80.0 + 15.0 * k
                ask_sz = 20.0
                return httpx.Response(
                    200,
                    json={
                        "time": obs_ms,
                        "levels": [
                            [{"px": f"{mid - 0.01:.4f}", "sz": f"{bid_sz:.1f}"}],
                            [{"px": f"{mid + 0.01:.4f}", "sz": f"{ask_sz:.1f}"}],
                        ],
                    },
                )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        cex_mids = mm_cli.fetch_cex_bbo_mids(client, coins=("PENDLE", "xyz:ANT"))
        assert cex_mids["PENDLE"] == pytest.approx(5.11)
        hip3_mids = mm_cli.fetch_hip3_lead_reference_mids(client, coins=("PENDLE", "xyz:ANT"))
        assert hip3_mids["xyz:ANT"] == pytest.approx(100.05)

        warmed = mm_cli.warm_up_tkan_micro_burst(
            tmp_path,
            client,
            coins=("xyz:ANT",),
            steps=6,
            step_sleep_s=0.0,
        )
        assert warmed == 6

        summary_doc = json.loads((tmp_path / "hl_mm_paper_queue" / "summary.json").read_text(encoding="utf-8"))
        assert "observed_at_ms" not in summary_doc
        tick_ms = int(summary_doc["tkan_observed_at_ms"]) + 1_000
        res = mm.run_mm_paper_queue_tick(
            tmp_path,
            client=client,
            coins=("xyz:ANT",),
            out_subdir="hl_mm_paper_queue",
            params=mm.ASParams.retargeted_hip3_growth(),
            cex_mids={**hip3_mids, **cex_mids},
            now_ms=tick_ms,
        )

    ant = res["summaries"]["xyz:ANT"]
    assert ant["lead_active"] is True
    assert ant["paused"] is False
    assert abs(float(ant["tkan_tilt_bps"])) == 0.0
    assert float(ant["tkan_confidence_scale"]) == 0.0
    assert len(ant["tkan_state"]["monitor"]["pairs"]) >= 1


def test_hyperevm_default_rpc_pool_and_decoupled_usdt0_peg_sweep() -> None:
    """Slow RPC (>100ms) skips HFT spot_arb but still surfaces +10.48 bps USDC->USDT0 peg-sweep."""
    usdc_addr = evm.HYPEREVM_TOKENS["USDC"][0].lower()
    # 1 USDC = 1.001048 USDT0 (+10.48 bps USDT0 discount) with concentrated 1bp stablecoin virtual liquidity ($500M)
    sqrt_p = math.sqrt(1.001048)
    sqrt_x96 = int(sqrt_p * (1 << 96))
    slot0_hex = "0x" + hex(sqrt_x96)[2:].rjust(64, "0")
    liq_hex = "0x" + hex(int(500_000_000 * 1e6))[2:].rjust(64, "0")
    t0_hex = "0x" + usdc_addr[2:].rjust(64, "0")

    seen_probe_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content)
        if url == "https://mock-core.local/info":
            t = body.get("type")
            if t == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": []}, []])
            if t == "spotMetaAndAssetCtxs":
                return httpx.Response(200, json=[{"tokens": [], "universe": []}, []])
            return httpx.Response(200, json={})
        method = body.get("method")
        if method == "eth_blockNumber":
            seen_probe_urls.append(url)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x200"})
        if method == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x3e7"})
        if method == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x5f5e100"})
        if method == "eth_call":
            call_obj = body["params"][0]
            data = call_obj["data"]
            if data == evm.SEL_SLOT0:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": slot0_hex})
            if data == evm.SEL_LIQUIDITY:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": liq_hex})
            if data == evm.SEL_TOKEN0:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": t0_hex})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        snap = evm.run_hyperevm_defi_scan(
            client=client,
            info_url="https://mock-core.local/info",
            use_default_rpc_pool=True,
            # Force HFT spot_arb latency skip (any positive RTT > 0.0001 ms) while keeping stable_peg_arb active!
            max_spot_arb_rpc_latency_ms=0.0001,
        )

    assert len(set(seen_probe_urls)) >= len(evm.DEFAULT_HYPEREVM_RPC_CANDIDATES)
    assert snap.spot_arb_skipped_reason == "high_rpc_latency"
    assert snap.evm_arb == []
    assert len(snap.stable_peg_arb) == 2
    best_peg = snap.stable_peg_arb[0]
    assert best_peg.direction == "USDC -> USDT0"
    assert best_peg.peg_discount_bps == pytest.approx(10.48, abs=0.05)
    assert best_peg.net_peg_arb_bps == pytest.approx(9.48, abs=0.05)
    assert best_peg.executable is True
