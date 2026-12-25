"""Unit tests for PR #59 (all 19 post-merge Codex audit fixes across PRs #54-#58)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_hyperevm_yield_stack as ys
from hl_quant import hl_payback as pb


def _quote(dex: str, coin: str, raw: str, mark: float, apr_pct: float, vol: float = 50_000_000.0) -> cds.DexMarketQuote:
    rate_h = (apr_pct / 100.0) / cds.HOURS_PER_YEAR
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        funding_rate_h=rate_h,
        funding_apr_pct=apr_pct,
        day_vol_usd=vol,
        oi_usd=10_000_000.0,
        spread_bps=1.0,
    )


def test_p1_1_cex_dex_positive_funding_increases_margin_and_equity(tmp_path: Path):
    t0 = 1_795_800_000_000
    t1 = t0 + 10 * 3_600_000
    state_dir = tmp_path / "hl_cex_dex_paper"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Seed 2 positions: BTC (short_hl=-1: HL +50% APR, Binance +10% APR -> +40% net)
    # and ETH (short_hl=+1: Binance +50% APR, HL +10% APR -> +40% net)
    init_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 80_000.0,
        "last_tick_ms": t0,
        "positions": {
            "BTC": {
                "coin": "BTC",
                "cex_venue": "binance",
                "cex_raw_symbol": "BTCUSDT",
                "hl_sign": -1.0,
                "leg_notional_usd": 20_000.0,
                "hl_notional_usd": 20_000.0,
                "cex_notional_usd": 20_000.0,
                "hl_margin_usd": 5_000.0,
                "cex_margin_usd": 5_000.0,
                "margin_locked_usd": 10_000.0,
                "last_hl_px": 90_000.0,
                "last_cex_px": 90_000.0,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "hours_held": 0.0,
                "last_accrual_ms": t0,
            },
            "ETH": {
                "coin": "ETH",
                "cex_venue": "bybit",
                "cex_raw_symbol": "ETHUSDT",
                "hl_sign": 1.0,
                "leg_notional_usd": 20_000.0,
                "hl_notional_usd": 20_000.0,
                "cex_notional_usd": 20_000.0,
                "hl_margin_usd": 5_000.0,
                "cex_margin_usd": 5_000.0,
                "margin_locked_usd": 10_000.0,
                "last_hl_px": 3_000.0,
                "last_cex_px": 3_000.0,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "hours_held": 0.0,
                "last_accrual_ms": t0,
            },
        },
    }
    (state_dir / "state.json").write_text(json.dumps(init_state), encoding="utf-8")

    hl_q = {
        "BTC": _quote("hyperliquid", "BTC", "BTC", 90_000.0, 50.0),
        "ETH": _quote("hyperliquid", "ETH", "ETH", 3_000.0, 10.0),
    }
    cex_q = {
        "binance": {"BTC": _quote("binance", "BTC", "BTCUSDT", 90_000.0, 10.0)},
        "bybit": {"ETH": _quote("bybit", "ETH", "ETHUSDT", 3_000.0, 50.0)},
        "okx": {},
    }
    cfg = cdx.CexDexPaperConfig(max_single_cex_venue_share=0.5)
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, s, c="": ([(100.0, 1000.0)], [(100.0, 1000.0)]),
    )
    st = res["state"]
    btc_pos = st["positions"]["BTC"]
    eth_pos = st["positions"]["ETH"]
    assert btc_pos["cum_funding_usd"] > 0.0
    assert eth_pos["cum_funding_usd"] > 0.0
    assert btc_pos["hl_margin_usd"] > 5_000.0
    assert eth_pos["cex_margin_usd"] > 5_000.0
    expected_eq = round(
        100_000.0 + btc_pos["cum_funding_usd"] + eth_pos["cum_funding_usd"] + st.get("cum_idle_yield_usd", 0.0),
        2,
    )
    assert st["equity_usd"] == pytest.approx(expected_eq, abs=0.05)


def test_p1_2_binance_funding_info_interval_override():
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/fapi/v1/premiumIndex" in url:
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "markPrice": "200", "lastFundingRate": "0.0004"}])
        if "/fapi/v1/fundingInfo" in url:
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "fundingIntervalHours": 4}])
        if "/fapi/v1/ticker/24hr" in url:
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "quoteVolume": "10000000"}])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        quotes = cex.fetch_binance_live_quotes(client)
    assert quotes["SOL"].funding_rate_h == pytest.approx(0.0004 / 4.0, abs=1e-9)


def test_p1_3_and_p2_16_okx_ctval_kilo_and_held_priority():
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/api/v5/market/tickers" in url:
            return httpx.Response(
                200,
                json={
                    "code": "0",
                    "data": [
                        {"instId": "BTC-USDT-SWAP", "last": "90000", "bidPx": "89990", "askPx": "90010", "volCcy24h": "1000"},
                        {"instId": "PEPE-USDT-SWAP", "last": "0.00002", "bidPx": "0.0000199", "askPx": "0.0000201", "volCcy24h": "100"},
                    ],
                },
            )
        if "/api/v5/public/funding-rate" in url:
            return httpx.Response(
                200,
                json={"code": "0", "data": [{"fundingRate": "0.0008", "fundingTime": "1700000000000", "nextFundingTime": "1700028800000"}]},
            )
        if "/api/v5/public/instruments" in url:
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "ctVal": "0.01"}]})
        if "/api/v5/market/books" in url:
            return httpx.Response(200, json={"code": "0", "data": [{"bids": [["90000", "2"]], "asks": [["90010", "3"]]}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        oq = cex.fetch_okx_live_quotes(
            client,
            coins=["BTC", "kPEPE"],
            held_coins=["kPEPE"],
            max_funding_requests=1,
        )
        assert "kPEPE" in oq
        assert oq["kPEPE"].mark_px == pytest.approx(0.02, rel=1e-3)
        assert "BTC" in oq

        bids, asks = cex.fetch_okx_l2_book(client, "BTC-USDT-SWAP")
        assert bids[0] == pytest.approx((90_000.0, 0.02), abs=1e-9)
        assert asks[0] == pytest.approx((90_010.0, 0.03), abs=1e-9)


def test_p2_17_and_p2_18_book_isolation_and_dynamic_venue_cap(tmp_path: Path):
    t0 = 1_795_800_000_000
    t1 = t0 + 2 * 3_600_000
    state_dir = tmp_path / "hl_cex_dex_paper"
    state_dir.mkdir(parents=True, exist_ok=True)
    # 2 Binance positions each at $15k margin ($30k > 25% of $100k) -> triggers cex_venue_cap_rebalance on lowest APR (SOL)
    init_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 40_000.0,
        "last_tick_ms": t0,
        "positions": {
            "BTC": {
                "coin": "BTC",
                "cex_venue": "binance",
                "cex_raw_symbol": "BTCUSDT",
                "hl_sign": -1.0,
                "leg_notional_usd": 45_000.0,
                "hl_notional_usd": 45_000.0,
                "cex_notional_usd": 45_000.0,
                "hl_margin_usd": 15_000.0,
                "cex_margin_usd": 15_000.0,
                "margin_locked_usd": 30_000.0,
                "last_hl_px": 90_000.0,
                "last_cex_px": 90_000.0,
                "live_spread_apr_pct": 40.0,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "hours_held": 0.0,
                "last_accrual_ms": t0,
            },
            "SOL": {
                "coin": "SOL",
                "cex_venue": "binance",
                "cex_raw_symbol": "SOLUSDT",
                "hl_sign": -1.0,
                "leg_notional_usd": 45_000.0,
                "hl_notional_usd": 45_000.0,
                "cex_notional_usd": 45_000.0,
                "hl_margin_usd": 15_000.0,
                "cex_margin_usd": 15_000.0,
                "margin_locked_usd": 30_000.0,
                "last_hl_px": 200.0,
                "last_cex_px": 200.0,
                "live_spread_apr_pct": 25.0,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "hours_held": 0.0,
                "last_accrual_ms": t0,
            },
        },
    }
    (state_dir / "state.json").write_text(json.dumps(init_state), encoding="utf-8")

    hl_q = {
        "BTC": _quote("hyperliquid", "BTC", "BTC", 90_000.0, 50.0),
        "SOL": _quote("hyperliquid", "SOL", "SOL", 200.0, 35.0),
        "DOGE": _quote("hyperliquid", "DOGE", "DOGE", 0.20, 110.0),
        "ADA": _quote("hyperliquid", "ADA", "ADA", 0.50, 100.0),
    }
    cex_q = {
        "binance": {
            "BTC": _quote("binance", "BTC", "BTCUSDT", 90_000.0, 10.0),
            "SOL": _quote("binance", "SOL", "SOLUSDT", 200.0, 10.0),
        },
        "bybit": {"DOGE": _quote("bybit", "DOGE", "DOGEUSDT", 0.20, 10.0)},
        "okx": {"ADA": _quote("okx", "ADA", "ADA-USDT-SWAP", 0.50, 10.0)},
    }

    def flaky_book(venue: str, sym: str, coin: str = ""):
        if venue == "bybit" and "DOGE" in sym:
            raise RuntimeError("transient bybit 502")
        if coin == "ADA" or "ADA" in sym:
            return ([(0.49999, 500_000.0)], [(0.50001, 500_000.0)])
        return ([(100.0, 1_000.0)], [(100.0, 1_000.0)])

    cfg = cdx.CexDexPaperConfig(min_persistence_ticks=1, max_single_cex_venue_share=0.25)
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=flaky_book,
    )
    st = res["state"]
    assert "SOL" not in st["positions"]
    assert "BTC" in st["positions"]
    assert "ADA" in st["positions"]  # Bybit DOGE exception did not abort OKX ADA entry
    assert any(t["action"] == "CLOSE" and t["coin"] == "SOL" and t["reason"] == "cex_venue_cap_rebalance" for t in res["trades_this_tick"])


def test_p1_4_and_p1_5_circuit_breaker_h6_events_and_no_wallclock_release(tmp_path: Path):
    t0 = 1_795_800_000_000
    oc_dir = tmp_path / "hl_onchain_events"
    oc_dir.mkdir(parents=True, exist_ok=True)
    (oc_dir / "latest_snapshot.json").write_text(
        json.dumps({"ts_ms": t0, "h6_events": [{"coin": "BTC", "stress_type": "CRASH_BOOK_STRESS", "alert": True}]}),
        encoding="utf-8",
    )
    st = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert st["tripped"] is True
    assert st["severity"] == "degraded"
    assert any(r["code"] == "h6_critical_stress" for r in st["reasons"])

    # Clean signal written on disk, cooldown elapsed, but evaluate_global_circuit_breaker NOT called yet
    (oc_dir / "latest_snapshot.json").write_text(json.dumps({"ts_ms": t0 + 180 * 60_000, "h6_events": []}), encoding="utf-8")
    still_halted, _ = cb.is_entries_halted(tmp_path, now_ms=t0 + 180 * 60_000)
    assert still_halted is True

    # Only after evaluate_global_circuit_breaker sees clean signals post-cooldown does it clear
    st2 = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 180 * 60_000)
    assert st2["tripped"] is False
    halted_after, _ = cb.is_entries_halted(tmp_path, now_ms=t0 + 180 * 60_000)
    assert halted_after is False


def test_p2_6_payback_golive_reads_testnet_audit_recent():
    ov = {
        "testnet_audit_recent": [{"mode": "live", "is_agent_wallet": True}],
        "circuit_breaker": {"tripped": False},
    }
    gate = pb._build_go_live_gate([], [], [], ov)
    aw = next(c for c in gate["criteria"] if c["id"] == "agent_wallet_verified")
    assert aw["passed"] is True


def test_p2_7_p2_8_p2_10_p2_11_autopilot_fixes(tmp_path: Path):
    # P2 #8: min_tier0_reserve_weight honored above target_reserve_weight
    sleeves = {
        "spot_perp_paper": {"active": True, "returns": [0.001] * 12, "deployed_frac": 1.0, "positions_count": 2},
        "cross_dex_paper": {"active": True, "returns": [0.001] * 12, "deployed_frac": 1.0, "positions_count": 2},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg_res = ap.AutopilotConfig(target_reserve_weight=0.15, min_reserve_weight=0.15, min_tier0_reserve_weight=0.25)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg_res)
    assert w["tier0_lending_reserve"] >= 0.25

    # P2 #7: cb_halted blocks initial deployment into trading sleeves
    (tmp_path / "circuit_breaker.json").write_text(
        json.dumps({"tripped": True, "severity": "halted", "reasons": [{"code": "h6_critical_stress"}]}),
        encoding="utf-8",
    )
    closes = {"BTC": [80_000.0 + i * 200.0 for i in range(60)], "ETH": [2_500.0 + i * 10.0 for i in range(60)]}
    t0 = 1_795_800_000_000
    res = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, daily_closes=closes)
    st = res["state"]
    assert st["sleeve_allocations_usd"]["tier0_lending_reserve"] == pytest.approx(250_000.0, abs=1.0)
    assert st["sleeve_allocations_usd"]["crisis_cta"] == 0.0
    assert st["cta_state"]["weights"] == {}

    # Clear CB, run two ticks and check P2 #10 cum_tier0_lending_yield_usd persistence
    cb.clear_circuit_breaker(tmp_path, now_ms=t0 + 1000)
    ap_dir = tmp_path / "hl_autopilot"
    # Reset state cleanly for non-halted test
    for p in ap_dir.glob("*"):
        p.unlink()
    ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, daily_closes=closes)
    st2 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0 + 24 * 3_600_000, daily_closes=closes)["state"]
    assert st2["cum_tier0_lending_yield_usd"] > 0.0
    assert st2["tier0_lending_first_ts_ms"] == t0

    # P2 #11: enforce_readiness_caps=True reads leaderboard/strategy_readiness from build_desk_analytics_payload
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {"ETH": {"notional_usd": 10_000.0}}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"tick_ms": t0 - 2 * 3_600_000, "equity_usd": 100_000.0},
            {"tick_ms": t0 - 3_600_000, "equity_usd": 100_100.0},
            {"tick_ms": t0, "equity_usd": 100_200.0},
        ]
    ).to_parquet(sp_dir / "ticks.parquet", index=False)
    for p in ap_dir.glob("*"):
        p.unlink()
    res_rc = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=t0,
        daily_closes=closes,
        cfg=ap.AutopilotConfig(enforce_readiness_caps=True),
    )
    # spot_perp with <14 days tracked gets Sandbox (10%) or Observation (0%) cap, strictly below default 25%
    assert res_rc["state"]["target_weights"]["spot_perp_paper"] <= 0.10 + 1e-4


def test_p2_9_hyperevm_yield_stack_populates_hyperlend_and_felix_usdc():
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "HYPE"}]},
                    [{"markPx": "25.0", "funding": "0.00001"}],
                ],
            )
        if "yields.llama.fi" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"chain": "Hyperliquid L1", "project": "hyperlend-pooled", "symbol": "USDC", "tvlUsd": 5_000_000, "apy": 6.2},
                        {"chain": "Hyperliquid L1", "project": "felix-cdp", "symbol": "FEUSD", "tvlUsd": 4_000_000, "apy": 7.4},
                        {"chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 150_000_000, "apy": 12.0},
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = ys.fetch_hyperevm_yield_inputs(client)
    assert inp.hyperlend_usdc_apy_pct == pytest.approx(6.2)
    assert inp.hyperlend_usdc_tvl_usd == pytest.approx(5_000_000.0)
    assert inp.felix_usdc_apy_pct == pytest.approx(7.4)
    assert inp.felix_usdc_tvl_usd == pytest.approx(4_000_000.0)


def test_p2_12_13_14_15_analytics_risk_fixes(tmp_path: Path):
    # P2 #12: HIP-3 cross_builder_opps
    h3_dir = tmp_path / "hl_hip3_arb"
    h3_dir.mkdir(parents=True, exist_ok=True)
    (h3_dir / "snapshot.json").write_text(
        json.dumps({"cross_builder_opps": [{"l2_slip_5k_bps": 2.0, "oracle_risk_warning": False}] * 2}),
        encoding="utf-8",
    )
    cap_h3 = ar._estimate_strategy_capacity(tmp_path, "hip3_paper", 10_000.0)
    assert cap_h3["capacity_cap_usd"] == pytest.approx(50_000.0)

    # P2 #14: Cross-DEX $50k rejects >5 bps l2_slip_50k_bps and credits $10k
    cd_dir = tmp_path / "hl_cross_dex_v2"
    cd_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"l2_slip_10k_bps": 2.5, "depth_50k_ok": True, "l2_slip_50k_bps": 12.0}]
    ).to_parquet(cd_dir / "opportunities.parquet", index=False)
    cap_cd = ar._estimate_strategy_capacity(tmp_path, "cross_dex", 10_000.0)
    assert cap_cd["capacity_cap_usd"] == pytest.approx(10_000.0)

    # P2 #13: testnet_alo_live reads real_alo_fill_rate_pct
    att_dir = tmp_path / "hl_testnet_attribution"
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "attribution.json").write_text(json.dumps({"real_alo_fill_rate_pct": 80.0}), encoding="utf-8")
    rd_alo, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path, {"id": "testnet_alo_live", "days_tracked": 5, "sharpe_net": 1.0, "max_dd_net_pct": 1.0}
    )
    assert rd_alo["axes"]["execution"] == pytest.approx(90.0)

    # P2 #15: autopilot payback axis uses realized gross gain vs costs
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 253_000.0,
                "cum_rebalance_cost_usd": 500.0,
                "cum_mgmt_fee_usd": 500.0,
                "cum_perf_fee_usd": 0.0,
            }
        ),
        encoding="utf-8",
    )
    rd_ap, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path, {"id": "autopilot", "days_tracked": 14, "sharpe_net": 1.5, "max_dd_net_pct": 1.0}
    )
    assert rd_ap["axes"]["payback"] == pytest.approx(100.0)
