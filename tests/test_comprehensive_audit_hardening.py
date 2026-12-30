"""Comprehensive regression tests for the production audit hardening pass."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient
import httpx
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_funding_settlement_study as fss
from hl_quant import hl_hyperevm_defi as defi
from hl_quant import hl_liquidation_and_funding_alpha as lfa
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_reconciliation as rec
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_strategy_updates as su
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler as sched
from hl_quant.api.app import create_app
from hl_quant.live_desk import LiveDeskService, SiweAuthManager


def test_cex_dex_no_counterfeit_margin_ratchet_and_split_leg_liquidation(tmp_path: Path) -> None:
    def _q(dex: str, mark: float, apr: float) -> cds.DexMarketQuote:
        return cds.DexMarketQuote(dex, "ETH", "ETH-USDT-SWAP", mark, apr / 100.0 / cds.HOURS_PER_YEAR, apr, 50e6, 80e6, 1.0)

    def _bk(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return [(mid * 0.9999, 500.0)], [(mid * 1.0001, 500.0)]

    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,  # $4,000 margin per leg
        min_persistence_ticks=1,
        max_tick_nav_jump_pct=0.0,
    )
    t0 = 1_796_000_000_000
    d = tmp_path / "cex_dex"

    # Tick 1: open Short HL / Long OKX at $100
    r1 = cxdp.run_cex_dex_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"ETH": _q("hyperliquid", 100.0, 110.0)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", 100.0, 2.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _bk(100.0),
    )
    assert "ETH" in r1["state"]["positions"]
    c1 = r1["state"]["cum_costs_usd"]
    assert r1["state"]["equity_usd"] == pytest.approx(100_000.0 - c1, abs=0.05)

    # Tick 2: +40% synchronous rally ($100 -> $140) with zero funding -> HL margin drops from $4,000 to $800
    # (> 2.5% MMR * $11,200 = $280 -> solvent!), total equity must stay strictly conserved (no ratchet!).
    r2 = cxdp.run_cex_dex_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes={"ETH": _q("hyperliquid", 140.0, 0.0)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", 140.0, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _bk(140.0),
    )
    assert "ETH" in r2["state"]["positions"]
    assert r2["state"]["equity_usd"] == pytest.approx(
        100_000.0
        + r2["state"]["cum_funding_usd"]
        + r2["state"].get("cum_idle_yield_usd", 0.0)
        - r2["state"]["cum_costs_usd"],
        abs=0.05,
    )

    # Tick 3: +65% synchronous rally from entry ($140 -> $165) breaches short-HL MMR and force-closes!
    r3 = cxdp.run_cex_dex_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        hl_quotes={"ETH": _q("hyperliquid", 165.0, 30.0)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", 165.0, 2.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _bk(165.0),
    )
    assert "ETH" not in r3["state"]["positions"]
    assert any(t["reason"] == "split_margin_leg_liquidation" for t in r3["trades_this_tick"])


def test_stat_arb_candle_timestamp_alignment_and_nav_guard_clock(tmp_path: Path) -> None:
    hour = 3_600_000
    t_now = 1_796_000_000_000 - (1_796_000_000_000 % hour) + 15 * 60_000  # 15m into current hour
    cur_hour = (t_now // hour) * hour

    # ETH has a missing bar at h=10 AND an incomplete open bar at cur_hour with wild outlier price 99999;
    # BTC has all 30 closed bars with identical 30:1 ratio -> aligned z-score must be ~0 (no false signal!).
    eth_bars = []
    btc_bars = []
    for i in range(30, 0, -1):
        ts = cur_hour - i * hour
        px_b = 90_000.0 + (i % 5) * 300.0
        px_e = px_b / 30.0
        btc_bars.append({"t": ts, "c": str(px_b)})
        if i != 10:
            eth_bars.append({"t": ts, "c": str(px_e)})
    eth_bars.append({"t": cur_hour, "c": "99999.0"})  # incomplete open bar must be ignored!

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "candleSnapshot":
            c = body["req"]["coin"]
            return httpx.Response(200, json=eth_bars if c == "ETH" else btc_bars)
        return httpx.Response(200, json=[{"universe": []}, []])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = sa.run_stat_arb_paper_tick(
            client,
            state_dir=tmp_path / "sa",
            now_ms=t_now,
            pairs=(("ETH", "BTC"),),
            live_marks={"ETH": 3_000.0, "BTC": 90_000.0},
            funding_rates_h={"ETH": 0.0001, "BTC": 0.0001},
        )
    assert res["state"]["positions"] == {}  # exact 30:1 alignment prevents false entry!


def test_hyperevm_v3_slippage_invariant_to_token0_token1_order() -> None:
    # Pool 1: token0 = BASE (18 dec, $60), token1 = QUOTE (6 dec, $1), EVM rich (+50 bps: 60.30 vs 60.00)
    # Pool 2: token0 = QUOTE (6 dec, $1), token1 = BASE (18 dec, $60), EVM rich (+50 bps: 60.30 vs 60.00)
    addr_low = "0x1111111111111111111111111111111111111111"
    addr_high = "0x9999999999999999999999999999999999999999"
    evm_px = 60.30
    target_v_usd = 50_000.0

    # Case A: token0 = BASE (18 dec), token1 = QUOTE (6 dec) -> raw price = evm_px * 10^(6-18)
    sqrt_a = int(math.sqrt(evm_px * 1e-12) * (1 << 96))
    liq_a = int((target_v_usd / 60.0) * (10**18) * (float(sqrt_a) / float(1 << 96)))
    slot0_a = "0x" + hex(sqrt_a)[2:].rjust(64, "0") + "0" * 64

    # Case B: token0 = QUOTE (6 dec), token1 = BASE (18 dec) -> raw price = (1 / evm_px) * 10^(18-6)
    sqrt_b = int(math.sqrt((1.0 / evm_px) * 1e12) * (1 << 96))
    liq_b = int((target_v_usd / 1.0) * (10**6) * (float(sqrt_b) / float(1 << 96)))
    slot0_b = "0x" + hex(sqrt_b)[2:].rjust(64, "0") + "0" * 64

    pool_a = defi.PoolSpec("V3", "HYPE/USDC A", "0xaaaa000000000000000000000000000000000001", "WHYPE", "USDC", "HYPE", None, 5.0)
    pool_b = defi.PoolSpec("V3", "HYPE/USDC B", "0xbbbb000000000000000000000000000000000002", "WHYPE", "USDC", "HYPE", None, 5.0)

    def make_rpc(t0_is_base: bool, slot0_hex: str, liq_val: int):
        t0_word = "0x" + (addr_low if t0_is_base else addr_low)[2:].rjust(64, "0")
        t1_word = "0x" + addr_high[2:].rjust(64, "0")

        def _h(req: httpx.Request) -> httpx.Response:
            b = json.loads(req.content)
            d = b["params"][0]["data"]
            if d == defi.SEL_SLOT0:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": slot0_hex})
            if d == defi.SEL_LIQUIDITY:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(liq_val)})
            if d == defi.SEL_TOKEN0:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": t0_word})
            if d == defi.SEL_TOKEN1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": t1_word})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

        return _h

    perps = {"HYPE": {"mid_px": 60.0}}
    spots: dict[str, dict[str, Any]] = {}

    orig_tokens = dict(defi.HYPEREVM_TOKENS)
    try:
        defi.HYPEREVM_TOKENS["WHYPE"] = (addr_low, 18)
        defi.HYPEREVM_TOKENS["USDC"] = (addr_high, 6)
        with httpx.Client(transport=httpx.MockTransport(make_rpc(True, slot0_a, liq_a))) as ca:
            res_a = defi.scan_hyperevm_vs_hypercore_arb(ca, perps, spots, pools=(pool_a,))[0]

        defi.HYPEREVM_TOKENS["USDC"] = (addr_low, 6)
        defi.HYPEREVM_TOKENS["WHYPE"] = (addr_high, 18)
        with httpx.Client(transport=httpx.MockTransport(make_rpc(False, slot0_b, liq_b))) as cb_cli:
            res_b = defi.scan_hyperevm_vs_hypercore_arb(cb_cli, perps, spots, pools=(pool_b,))[0]
    finally:
        defi.HYPEREVM_TOKENS.clear()
        defi.HYPEREVM_TOKENS.update(orig_tokens)

    assert res_a.slippage_25k_bps == pytest.approx(res_b.slippage_25k_bps, abs=0.5)


def test_boros_coupon_collateral_yield_and_signed_cta_funding(tmp_path: Path) -> None:
    # 1. Crisis-CTA shorts earn positive funding when funding map has +40% APR
    oc_dir = tmp_path / "hl_onchain_events"
    oc_dir.mkdir(parents=True)
    (oc_dir / "latest_snapshot.json").write_text(
        json.dumps({"funding_rates_apr_pct": {c: 40.0 for c in ap.CTA_UNIVERSE}}),
        encoding="utf-8",
    )
    bear_closes = {c: [round(100.0 * ((0.988) ** i), 4) for i in range(55)] for c in ap.CTA_UNIVERSE}
    t0 = 1_796_000_000_000
    r1 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0, daily_closes=bear_closes)
    assert all(w <= 0 for w in r1["state"]["cta_state"]["weights"].values())
    c_init = r1["state"]["cta_state"]["cum_cost_usd"]
    # Advance 24h on flat marks: short CTA positions RECEIVE +40% APR funding -> cum_cost_usd decreases!
    r2 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0 + 24 * 3_600_000, daily_closes=bear_closes)
    assert r2["state"]["cta_state"]["cum_cost_usd"] < c_init

    # 2. Autopilot boros_locked_usd reads rate_mode == "boros_fixed"
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {"HYPE": {"rate_mode": "boros_fixed", "boros_margin_usd": 5_000.0, "perp_notional_usd": 50_000.0}},
            }
        ),
        encoding="utf-8",
    )
    r3 = ap.run_autopilot_tick(data_root=tmp_path, now_ms=t0 + 48 * 3_600_000, daily_closes=bear_closes)
    ll = r3["state"]["risk_telemetry"]["liquidity_ladder"]
    assert ll["t4d_locked_usd"] > 0.0

    # 3. Spot+Perp Boros lock preserves full net coupon (no double margin haircut)
    sp_live_dir = tmp_path / "sp_boros_live"
    mkts = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "spot_mid_px": 50.0,
            "perp_mark_px": 50.02,
            "perp_oracle_px": 50.0,
            "funding_rate_h": 0.10 / spa.HOURS_PER_YEAR,
            "spot_day_vol_usd": 20_000_000.0,
            "perp_day_vol_usd": 100_000_000.0,
            "perp_oi_usd": 40_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
        }
    ]
    boros_map = {"HYPE": {"fixed_bid_apr_pct": 22.0, "maturity_ms": t0 + 30 * 86_400_000, "days_to_maturity": 30.0}}
    sp_cfg = spa.SpotPerpPaperConfig(min_clean_streak=1, require_hlp_hurdle=False, enable_boros_fixed_lock=True)
    sp_res = spa.run_spot_perp_paper_tick(
        state_dir=sp_live_dir,
        cfg=sp_cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=lambda _k: ([(50.0, 5_000.0)], [(50.01, 5_000.0)]),
        hlp_summary=(12.0, 150e6),
        boros_rates=boros_map,
    )
    hype_pos = sp_res["state"]["positions"]["HYPE"]
    assert hype_pos["rate_mode"] == "boros_fixed"
    # Net coupon = 22.0% - amortized fee (~1.22%) = ~20.78% (NOT double-haircutted by 0.90 to ~18.58%!)
    assert hype_pos["boros_locked_apr_pct"] > 20.0


def test_settlement_microstructure_zero_prev_rate_no_lookahead_and_clustered_t_sign() -> None:
    hour = 3_600_000
    minute = 60_000
    base = 1_796_000_000_000 - (1_796_000_000_000 % hour)
    t_settle = base + hour
    candles = [{"t": t_settle + m * minute, "o": "100.0", "c": "100.0"} for m in range(-10, 10)]
    # Prior hour settled at 0.0, then T0 settles at -0.001 (-10 bps): causal decision at T-5m MUST NOT peek
    # at future -0.001 to flip long (+10 bps); deterministic short tie-breaker pays -10 bps!
    hist = {base: 0.0, t_settle: -0.001}
    row = lfa.compute_hourly_settlement_microstructure(
        candles, coin="ETH", mark_px=100.0, open_interest_usd=10e6, funding_hourly=-0.001, round_trip_maker_bps=0.0, funding_history=hist
    )
    assert row is not None
    assert row.net_capture_5m_bps == pytest.approx(-10.0, abs=0.1)

    # Unbalanced clusters: 1 hour with 10 positive events (+6 bps) and 3 hours with 1 negative event (-2 bps):
    # Pooled net mean at cost=3.0 is (60 - 6)/13 - 3 = +1.15 bps > 0 -> clustered t-stat MUST also be > 0!
    rows_unbal = [{"t0_ms": base, "s": 6.0 + 0.01 * i} for i in range(10)] + [
        {"t0_ms": base + k * hour, "s": -2.0} for k in (1, 2, 3)
    ]
    df_unbal = pd.DataFrame(rows_unbal)
    t_val, n_cl = fss._clustered_t_stat(df_unbal, "s", cost_bps=3.0)
    assert n_cl == 4
    assert t_val > 0.0


def test_as_mm_lot_skew_volatility_tightening_and_zero_fill_paper_tick(tmp_path: Path) -> None:
    spec = ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    bk = mm.L2BookSnapshot("ETH", 1_796_000_000_000, 2497.0, 2503.0, 10.0, 10.0, 0.0, 2500.0, 2500.0, 24.0)
    p100 = mm.ASParams(gamma=0.08, kappa=0.40, base_order_usd=30.0, max_inventory_usd=100.0, max_book_spread_bps=50.0, clamp_to_bbo=False, min_half_spread_bps=0.5, maker_fee_bps=0.0, min_edge_bps=0.0)
    p1000 = mm.ASParams(gamma=0.08, kappa=0.40, base_order_usd=30.0, max_inventory_usd=1_000.0, max_book_spread_bps=50.0, clamp_to_bbo=False, min_half_spread_bps=0.5, maker_fee_bps=0.0, min_edge_bps=0.0)

    # Holding 1 lot long ($30): skew_bps is invariant to max_inventory_usd ($100 vs $1000)
    one_lot_sz = 30.0 / 2500.0
    q_a = mm.compute_as_quotes(bk, spec, inventory_sz=one_lot_sz, sigma_tau_bps=8.0, params=p100)
    q_b = mm.compute_as_quotes(bk, spec, inventory_sz=one_lot_sz, sigma_tau_bps=8.0, params=p1000)
    assert q_a.skew_bps == pytest.approx(q_b.skew_bps, abs=1e-9)

    # Holding 1.5 lots long ($45): higher volatility tightens the unloading ask closer to fair_px!
    lot_15_sz = 45.0 / 2500.0
    q_low_vol = mm.compute_as_quotes(bk, spec, inventory_sz=lot_15_sz, sigma_tau_bps=5.0, params=p100)
    q_high_vol = mm.compute_as_quotes(bk, spec, inventory_sz=lot_15_sz, sigma_tau_bps=12.0, params=p100)
    assert q_low_vol.ask_px is not None and q_high_vol.ask_px is not None
    assert q_high_vol.ask_px < q_low_vol.ask_px

    # Low calibrated arrival intensity produces 0 fills and $0 profit on quiet book
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "ETH": {
                    "calibration_ok": True,
                    "adverse_term_bps": 2.0,
                    "implied_min_half_spread_bps": 6.0,
                    "kappa_non_adverse_per_bp": 0.90,
                    "arrival_a_non_adverse_per_sec": 0.01,
                }
            }
        ),
        encoding="utf-8",
    )
    res_mm = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("ETH",), snapshots={"ETH": ([(2499.0, 5.0)], [(2501.0, 5.0)])}, now_ms=1_796_000_000_000
    )
    assert res_mm["summaries"]["ETH"]["fills_count"] == 0
    assert res_mm["equity_usd"] == pytest.approx(10_000.0)


def test_circuit_breaker_negative_oracle_crash_corrupt_fail_closed_and_rotation_guard(tmp_path: Path) -> None:
    # 1. Negative -8.5% perp crash below oracle trips global circuit breaker!
    (tmp_path / "hl_testnet_risk").mkdir(parents=True)
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"drawdown_pct": 0.5, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": -8.5}),
        encoding="utf-8",
    )
    st = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=1_796_000_000_000)
    assert st["tripped"] is True
    assert any(r["code"] == "mark_oracle_divergence" for r in st["reasons"])

    # 2. Market-neutral rotation (Long SOL +$2k / Short ETH -$2k -> Long BTC +$2k / Short ETH -$2k):
    # while CB is tripped, BTC buy is blocked -> rotation guard MUST hold SOL reduce_only close so Short ETH is not stranded naked!
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"SOL": 10.0, "ETH": -1.0},
        position_notional_usd={"SOL": 2_000.0, "ETH": -2_000.0},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    meta = {
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=20),
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
    }
    bbo = {
        "SOL": (199.9, 200.1, 1_796_000_000_000),
        "ETH": (1999.0, 2001.0, 1_796_000_000_000),
        "BTC": (99990.0, 100010.0, 1_796_000_000_000),
    }
    adapter = ex.DryRunAdapter()
    summary = ex.execute_rebalance_cycle(
        acct,
        {"SOL": 0.0, "BTC": 0.20, "ETH": -0.20},
        meta,
        bbo,
        adapter,
        high_water_mark_usd=10_000.0,
        data_root=tmp_path,
        now_ms=1_796_000_000_000,
    )
    sol_sold_usd = sum(float(o.get("sz", 0)) * 200.0 for o in summary["orders"] if o.get("coin") == "SOL")
    # Post-net exposure stays within 10% tolerance ($1,000), never dumping all $2,000 SOL!
    assert sol_sold_usd <= 1_050.0

    # 3. Corrupt circuit_breaker.json fails closed
    (tmp_path / "circuit_breaker.json").write_text("{corrupt", encoding="utf-8")
    halted, reason = cb.is_entries_halted(tmp_path)
    assert halted is True
    assert reason == "corrupt_circuit_breaker_state"

    # 4. Reconciliation szi repricing ignores pure 5% 7-minute price move when szi is unchanged
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 10_000.0, "per_coin": [{"coin": "ETH", "szi": 1.0, "mark_px": 2000.0, "notional_usd": 2000.0}]}),
        encoding="utf-8",
    )
    ch_moved = {
        "marginSummary": {"accountValue": "10100"},
        "assetPositions": [{"position": {"coin": "ETH", "szi": "1.0", "positionValue": "2100", "entryPx": "2000"}}],
    }
    rep = rec.run_reconciliation_tick(data_root=tmp_path, now_ms=1_796_000_420_000, clearinghouse_state=ch_moved)
    assert rep["ok"] is True
    assert rep["total_pos_drift_usd"] == 0.0

    # 5. Netting preserves lowercase 'k' on kPEPE across sleeves
    (tmp_path / "hl_stat_arb_paper").mkdir(parents=True)
    (tmp_path / "hl_stat_arb_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "P1": {"coin_a": "kPEPE", "coin_b": "DOGE", "sign_a": 1.0, "notional_a_usd": 8_000.0, "notional_b_usd": 8_000.0},
                    "P2": {"coin_a": "kPEPE", "coin_b": "WIF", "sign_a": -1.0, "notional_a_usd": 3_000.0, "notional_b_usd": 3_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    net_rep = pn.build_autopilot_netting_snapshot(tmp_path, {"sleeve_allocations_usd": {"stat_arb_paper": 50_000.0}})
    coins_net = {r["coin"] for r in net_rep["per_coin"]}
    assert "kPEPE" in coins_net and "KPEPE" not in coins_net
    assert sum(r["gross_notional_usd"] for r in net_rep["per_coin"]) == pytest.approx(net_rep["gross_order_notional_usd"], abs=0.05)


def test_api_non_ascii_headers_stateless_siwe_flood_arb_cache_and_sentinels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_METRICS_BEARER_TOKEN", "secret-ascii-token")
    monkeypatch.setenv("HL_AUTH_SECRET", "stateless-siwe-secret-32-bytes-ok!")
    monkeypatch.delenv("HL_ADMIN_WALLETS", raising=False)

    fetch_count = {"n": 0}
    hl_q = {"BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 95000.0, 0.0001, 87.6, 50_000_000.0, 80_000_000.0, 0.5)}
    bin_q = {"BTC": cds.DexMarketQuote("binance", "BTC", "BTCUSDT", 94990.0, 0.00001, 8.76, 100_000_000.0, 200_000_000.0, 0.3)}

    def counting_hl(_c: Any) -> dict[str, cds.DexMarketQuote]:
        fetch_count["n"] += 1
        return hl_q

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", counting_hl)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: bin_q)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_bybit_live_quotes", lambda _c: {})
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_okx_live_quotes", lambda _c, **_kw: {})
    monkeypatch.setattr(cds, "fetch_lighter_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_extended_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_dydx_quotes", lambda _c: {})
    monkeypatch.setattr(cds, "fetch_paradex_quotes", lambda _c: {})

    auth_mgr = SiweAuthManager(secret="stateless-siwe-secret-32-bytes-ok!")
    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    (tmp_path / "hl_mm_paper_queue").mkdir(parents=True)
    (tmp_path / "hl_mm_paper_queue" / "summary.json").write_text(
        json.dumps({"equity_usd": 10_012.5, "observed_at_ms": 1_796_000_000_000, "summaries": {"ETH": {"coin": "ETH", "fills_count": 4}}}),
        encoding="utf-8",
    )
    app = create_app(data_root=tmp_path, auth_manager=auth_mgr, live_service=svc)
    client = TestClient(app, base_url="https://hl.example.com")

    # 1. Non-ASCII raw-byte Bearer token & non-ASCII session cookie return 401 / unauthenticated, NEVER 500!
    r_bad_bearer = client.get("/metrics", headers=[(b"authorization", b"Bearer caf\xe9")])
    assert r_bad_bearer.status_code == 401
    assert auth_mgr.verify_session_token("payload.подпись") is None
    r_bad_cookie = client.get("/api/v1/auth/session", headers=[(b"cookie", b"hl_desk_session=payload.caf\xe9")])
    assert r_bad_cookie.status_code == 200 and r_bad_cookie.json()["authenticated"] is False

    # 2. Varying min_day_vol_usd=100,200,300 hits the single 'arb_spreads:all' cache entry (1 upstream fetch!)
    for v_usd in (100_000, 200_000, 300_000, 500_000):
        res_sp = client.get(f"/api/v1/live/arb-spreads?min_day_vol_usd={v_usd}")
        assert res_sp.status_code == 200
    assert fetch_count["n"] == 1

    # 3. Stateless SIWE nonce survives 600 concurrent unauthenticated /auth/nonce floods (> MAX_ACTIVE_NONCES=512)!
    wallet = Account.create()
    hdrs = {"X-Forwarded-Proto": "https", "Host": "hl.example.com", "Origin": "https://hl.example.com"}
    legit_nonce = client.get("/api/v1/auth/nonce", headers=hdrs).json()
    for _ in range(600):
        _ = auth_mgr.issue_nonce(domain=legit_nonce["domain"], uri=legit_nonce["uri"])
    assert client.get("/api/v1/auth/nonce", headers=hdrs).status_code == 200
    siwe_msg = "\n".join(
        [
            f"{legit_nonce['domain']} wants you to sign in with your Ethereum account:",
            wallet.address,
            "",
            "Sign in to Hyperliquid Quant DeFi Live Desk.",
            "",
            f"URI: {legit_nonce['uri']}",
            "Version: 1",
            f"Chain ID: {legit_nonce['chain_id']}",
            f"Nonce: {legit_nonce['nonce']}",
            f"Issued At: {legit_nonce['issued_at']}",
            f"Expiration Time: {legit_nonce['expiration_time']}",
        ]
    )
    sig = Account.sign_message(encode_defunct(text=siwe_msg), private_key=wallet.key).signature.hex()
    r_ver = client.post(
        "/api/v1/auth/verify",
        headers=hdrs,
        json={"address": wallet.address, "message": siwe_msg, "signature": sig if sig.startswith("0x") else f"0x{sig}"},
    )
    assert r_ver.status_code == 200 and r_ver.json()["authenticated"] is True

    # 4. mm_paper_queue strategy detail modal payload has full mandate + coin summaries
    det = su.build_strategy_detail_payload(tmp_path, "mm_paper_queue")
    assert det is not None
    assert det["mandate"].get("max_leverage") is not None
    assert len(det["positions"]) == 1 and det["positions"][0]["coin"] == "ETH"

    # 5. Every bootstrap-eligible read-only job in WorkerScheduler has a bootstrap sentinel
    #    and bootstrap executes upstream dependencies before downstream dependents without self-deadlock!
    ran_scripts: list[str] = []
    ws = sched.WorkerScheduler(
        data_dir=tmp_path / "boot_ws",
        telegram_enabled=False,
        runner=lambda cmd, _env, _to: (ran_scripts.append(Path(cmd[1]).name) or 0),
    )
    for j in ws.jobs:
        if j.bootstrap_eligible and j.readonly:
            assert ws._bootstrap_sentinel_for(j.name) is not None, f"Missing sentinel for {j.name}"
    t_boot0 = time.monotonic()
    ws.run_bootstrap_readonly()
    # A self-deadlock waits out a dependency budget (510 s and up); even one retry takes 15 s.
    assert (time.monotonic() - t_boot0) < 12.0
    idx_auto = ran_scripts.index("run_hl_autopilot_tick.py")
    for upstream_script in (
        "run_hl_stat_arb_paper_tick.py",
        "run_hl_cex_dex_paper_tick.py",
        "run_hl_frontier_persistence_tick.py",
        "run_hl_hip3_paper_tick.py",
    ):
        assert ran_scripts.index(upstream_script) < idx_auto


def test_codex_pr81_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant import hl_cross_dex_paper as cdp
    from hl_quant import hl_stat_arb_paper as sap
    from hl_quant.live_desk import AuthError, MAX_ACTIVE_NONCES

    # 1. Held ETH position with 0 orders placed in execute_rebalance_cycle stays tracked in reconciliation!
    rec_root = tmp_path / "rec_held"
    rec_root.mkdir(parents=True)
    acct_held = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 1.0},
        position_notional_usd={"ETH": 2_000.0},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    meta_eth = {"ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)}
    bbo_eth = {"ETH": (1999.5, 2000.5, 1_796_000_000_000)}
    live_summary = ex.execute_rebalance_cycle(
        acct_held,
        {"ETH": 0.20},
        meta_eth,
        bbo_eth,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(),
        audit_log_path=rec_root / "hl_testnet_audit.jsonl",
        now_ms=1_796_000_000_000,
    )
    assert live_summary["placed_count"] == 0
    assert live_summary["positions_sz"] == {"ETH": 1.0}
    # Simulate live mode tag in audit log with 0 orders
    audit_obj = json.loads((rec_root / "hl_testnet_audit.jsonl").read_text(encoding="utf-8").strip())
    audit_obj["mode"] = "testnet_live"
    (rec_root / "hl_testnet_audit.jsonl").write_text(json.dumps(audit_obj) + "\n", encoding="utf-8")
    (rec_root / "hl_testnet_risk").mkdir(parents=True)
    (rec_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 10_000.0, "per_coin": [{"coin": "ETH", "szi": 1.0, "mark_px": 2000.0, "notional_usd": 2000.0}]}),
        encoding="utf-8",
    )
    ch_eth = {
        "marginSummary": {"accountValue": "10000"},
        "assetPositions": [{"position": {"coin": "ETH", "szi": "1.0", "positionValue": "2000", "entryPx": "2000"}}],
    }
    rep_held = rec.run_reconciliation_tick(data_root=rec_root, now_ms=1_796_000_060_000, clearinghouse_state=ch_eth)
    assert rep_held["ok"] is True and rep_held["breaches"] == []

    # 1b. Unquoted orphan recorded as {coin: sz} dict in execute_rebalance_cycle is STILL flagged as untracked!
    acct_orph = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 1.0, "SHIB": 500.0},
        position_notional_usd={"ETH": 2_000.0, "SHIB": 500.0},
        open_orders=[],
        observed_at_ms=1_796_000_120_000,
    )
    orph_summary = ex.execute_rebalance_cycle(
        acct_orph,
        {"ETH": 0.20},
        meta_eth,
        bbo_eth,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(unwind_unquoted_orphans=False),
        audit_log_path=rec_root / "hl_testnet_audit.jsonl",
        now_ms=1_796_000_120_000,
    )
    assert orph_summary["orphan_positions"] == {"SHIB": 500.0}
    lines_aud = (rec_root / "hl_testnet_audit.jsonl").read_text(encoding="utf-8").splitlines()
    last_aud = json.loads(lines_aud[-1])
    last_aud["mode"] = "testnet_live"
    lines_aud[-1] = json.dumps(last_aud)
    (rec_root / "hl_testnet_audit.jsonl").write_text("\n".join(lines_aud) + "\n", encoding="utf-8")
    (rec_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "per_coin": [
                    {"coin": "ETH", "szi": 1.0, "mark_px": 2000.0, "notional_usd": 2000.0},
                    {"coin": "SHIB", "szi": 500.0, "mark_px": 1.0, "notional_usd": 500.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    ch_orph = {
        "marginSummary": {"accountValue": "10000"},
        "assetPositions": [
            {"position": {"coin": "ETH", "szi": "1.0", "positionValue": "2000", "entryPx": "2000"}},
            {"position": {"coin": "SHIB", "szi": "500.0", "positionValue": "500", "entryPx": "1.0"}},
        ],
    }
    rep_orph = rec.run_reconciliation_tick(data_root=rec_root, now_ms=1_796_000_180_000, clearinghouse_state=ch_orph)
    assert rep_orph["ok"] is False
    assert any("untracked_exchange_position:SHIB" in b for b in rep_orph["breaches"])

    # 2. Cross-DEX aggregate venue pool: offsetting pairs on HL stay solvent without false liquidation/relief
    cd_dir = tmp_path / "cd_pool"
    cd_dir.mkdir(parents=True)
    cd_cfg = cdp.CrossDexPaperConfig(starting_capital_usd=20_000.0, slot_notional_usd=5_000.0, max_tick_nav_jump_pct=0.0)
    (cd_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 20_000.0,
                "equity_usd": 20_000.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_costs_usd": 0.0,
                "last_tick_ms": 1_796_000_000_000,
                "positions": {
                    "BTC": {
                        "coin": "BTC",
                        "raw_hl_symbol": "BTC",
                        "other_dex": "lighter",
                        "direction": "Short HL / Long Lighter",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 5_000.0,
                        "hl_qty": 1.0,
                        "other_qty": 1.0,
                        "entry_hl_px": 5_000.0,
                        "entry_other_px": 5_000.0,
                        "last_hl_px": 5_000.0,
                        "last_other_px": 5_000.0,
                        "last_accrual_ms": 1_796_000_000_000,
                        "hours_held": 4.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_basis_mtm_usd": 0.0,
                    },
                    "ETH": {
                        "coin": "ETH",
                        "raw_hl_symbol": "ETH",
                        "other_dex": "lighter",
                        "direction": "Long HL / Short Lighter",
                        "hl_sign": 1.0,
                        "leg_notional_usd": 5_000.0,
                        "hl_qty": 1.0,
                        "other_qty": 1.0,
                        "entry_hl_px": 5_000.0,
                        "entry_other_px": 5_000.0,
                        "last_hl_px": 5_000.0,
                        "last_other_px": 5_000.0,
                        "last_accrual_ms": 1_796_000_000_000,
                        "hours_held": 4.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_basis_mtm_usd": 0.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    # Both BTC & ETH triple to 15,000: BTC loses -$10k on HL (+10k on Lighter), ETH gains +$10k on HL (-$10k on Lighter) -> both pools stay at $10k!
    hl_m = {
        "BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 15_000.0, 0.0003, 262.8, 50e6, 80e6, 0.5),
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 15_000.0, -0.0003, -262.8, 50e6, 80e6, 0.5),
    }
    lt_m = {
        "BTC": cds.DexMarketQuote("lighter", "BTC", "BTC", 15_000.0, 0.0, 0.0, 50e6, 80e6, 0.5),
        "ETH": cds.DexMarketQuote("lighter", "ETH", "ETH", 15_000.0, 0.0, 0.0, 50e6, 80e6, 0.5),
    }
    res_cd = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=cd_dir,
        cfg=cd_cfg,
        now_ms=1_796_000_000_000 + 3_600_000,
        hl_quotes=hl_m,
        lighter_quotes=lt_m,
        book_fetcher=lambda _v, _s: ([(14_999.0, 100.0)], [(15_001.0, 100.0)]),
    )
    assert set(res_cd["state"]["positions"].keys()) == {"BTC", "ETH"}

    # 2b. Unquoted ETH leg (with +$10k recorded HL gain at last_hl_px=15,000) still offsets BTC's -$10k HL loss!
    res_cd_missing = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=cd_dir,
        cfg=cd_cfg,
        now_ms=1_796_000_000_000 + 7_200_000,
        hl_quotes={"BTC": hl_m["BTC"]},
        lighter_quotes={"BTC": lt_m["BTC"]},
        book_fetcher=lambda _v, _s: ([(14_999.0, 100.0)], [(15_001.0, 100.0)]),
    )
    assert set(res_cd_missing["state"]["positions"].keys()) == {"BTC", "ETH"}

    # 2c. Realized losses shrink venue pool: $20k start -> $10k remaining equity ($5k HL pool) -> -$6k HL loss liquidates!
    cd_shrunk = tmp_path / "cd_shrunk"
    cd_shrunk.mkdir(parents=True)
    (cd_shrunk / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 20_000.0,
                "equity_usd": 10_000.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": -10_000.0,
                "cum_costs_usd": 0.0,
                "last_tick_ms": 1_796_000_000_000,
                "positions": {
                    "BTC": {
                        "coin": "BTC",
                        "raw_hl_symbol": "BTC",
                        "other_dex": "lighter",
                        "direction": "Short HL / Long Lighter",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 5_000.0,
                        "hl_qty": 1.0,
                        "other_qty": 1.0,
                        "entry_hl_px": 5_000.0,
                        "entry_other_px": 5_000.0,
                        "last_hl_px": 5_000.0,
                        "last_other_px": 5_000.0,
                        "last_accrual_ms": 1_796_000_000_000,
                        "hours_held": 4.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_basis_mtm_usd": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_shrunk = cdp.run_cross_dex_paper_tick(
        None,
        state_dir=cd_shrunk,
        cfg=cd_cfg,
        now_ms=1_796_000_000_000 + 3_600_000,
        hl_quotes={"BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 11_000.0, 0.0003, 262.8, 50e6, 80e6, 0.5)},
        lighter_quotes={"BTC": cds.DexMarketQuote("lighter", "BTC", "BTC", 11_000.0, 0.0, 0.0, 50e6, 80e6, 0.5)},
        book_fetcher=lambda _v, _s: ([(10_999.0, 100.0)], [(11_001.0, 100.0)]),
    )
    assert "BTC" not in res_shrunk["state"]["positions"]

    # 3. SIWE replay cache rejects unauthorized wallets before recording nonce and fails closed at capacity
    w_admin = Account.create()
    w_other = Account.create()
    monkeypatch.setenv("HL_ADMIN_WALLETS", w_admin.address)
    mgr = SiweAuthManager(secret="codex-pr81-replay-test-secret-32b!")
    ch_other = mgr.issue_nonce(domain="hl.example.com", uri="https://hl.example.com", now_s=1_700_000_000.0)
    msg_other = "\n".join(
        [
            "hl.example.com wants you to sign in with your Ethereum account:",
            w_other.address,
            "",
            "Sign in.",
            "",
            f"URI: {ch_other['uri']}",
            "Version: 1",
            "Chain ID: 1",
            f"Nonce: {ch_other['nonce']}",
            f"Issued At: {ch_other['issued_at']}",
            f"Expiration Time: {ch_other['expiration_time']}",
        ]
    )
    sig_other = Account.sign_message(encode_defunct(text=msg_other), private_key=w_other.key).signature.hex()
    with pytest.raises(AuthError) as exc_403:
        mgr.verify_siwe_and_mint_session(
            address=w_other.address,
            message=msg_other,
            signature=f"0x{sig_other}" if not sig_other.startswith("0x") else sig_other,
            expected_domain="hl.example.com",
            now_s=1_700_000_010.0,
        )
    assert exc_403.value.status_code == 403
    assert len(mgr._used_nonces) == 0  # Non-admin wallet did NOT pollute _used_nonces!

    for idx in range(max(MAX_ACTIVE_NONCES, 4096)):
        mgr._used_nonces[f"u{idx}"] = 1_700_000_250.0
    ch_adm = mgr.issue_nonce(domain="hl.example.com", uri="https://hl.example.com", now_s=1_700_000_000.0)
    msg_adm = msg_other.replace(w_other.address, w_admin.address).replace(ch_other["nonce"], ch_adm["nonce"])
    sig_adm = Account.sign_message(encode_defunct(text=msg_adm), private_key=w_admin.key).signature.hex()
    with pytest.raises(AuthError) as exc_429:
        mgr.verify_siwe_and_mint_session(
            address=w_admin.address,
            message=msg_adm,
            signature=f"0x{sig_adm}" if not sig_adm.startswith("0x") else sig_adm,
            expected_domain="hl.example.com",
            now_s=1_700_000_010.0,
        )
    assert exc_429.value.status_code == 429
    assert "u0" in mgr._used_nonces  # Oldest unexpired consumed nonce was NEVER evicted!

    # 4. Stat-Arb maintenance margin nets shared coin exposures across pairs (Long SOL in P1 + Short SOL in P2 -> 0 SOL MMR)
    sa_dir = tmp_path / "sa_net_mmr"
    sa_dir.mkdir(parents=True)
    # Equity = $700: un-netted 4 legs ($40,000 * 2.5% = $1,000) would falsely liquidate; netted 2 legs ($20,000 * 2.5% = $500) stays solvent!
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 700.0,
                "free_cash_usd": 300.0,
                "last_tick_ms": 1_796_000_000_000,
                "positions": {
                    "SOL/SUI": {
                        "pair": "SOL/SUI",
                        "coin_a": "SOL",
                        "coin_b": "SUI",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "margin_locked_usd": 200.0,
                        "last_px_a": 150.0,
                        "last_px_b": 2.0,
                        "last_accrual_ms": 1_796_000_000_000,
                        "hours_held": 1.0,
                    },
                    "HYPE/SOL": {
                        "pair": "HYPE/SOL",
                        "coin_a": "HYPE",
                        "coin_b": "SOL",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "margin_locked_usd": 200.0,
                        "last_px_a": 50.0,
                        "last_px_b": 150.0,
                        "last_accrual_ms": 1_796_000_000_000,
                        "hours_held": 1.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    sa_res = sap.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=sap.StatArbPaperConfig(max_tick_nav_jump_pct=0.0, max_pair_gross_equity_frac=0.0),
        now_ms=1_796_000_000_000 + 3_600_000,
        pairs=(),
        candle_closes={},
        live_marks={"SOL": 150.0, "SUI": 2.0, "HYPE": 50.0},
        funding_rates_h={},
    )
    assert set(sa_res["state"]["positions"].keys()) == {"SOL/SUI", "HYPE/SOL"}

    # 5. Live HyperliquidTestnetSDKAdapter nested {"order": {"coin": "ETH"}} schema + immediate CB recovery!
    live_sdk_root = tmp_path / "live_sdk_recon"
    (live_sdk_root / "hl_testnet_risk").mkdir(parents=True)
    (live_sdk_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 940.61, "per_coin": [{"coin": "ETH", "szi": 0.05, "mark_px": 2549.4, "notional_usd": 127.47}]}),
        encoding="utf-8",
    )
    # First trip CB on reconciliation_drift (simulating pre-fix false alarm)
    (live_sdk_root / "hl_reconciliation").mkdir(parents=True)
    (live_sdk_root / "hl_reconciliation" / "latest.json").write_text(
        json.dumps({"ok": False, "breaches": ["untracked_exchange_position:ETH=$127.47"]}),
        encoding="utf-8",
    )
    cb_tripped = cb.evaluate_global_circuit_breaker(live_sdk_root, now_ms=1_796_000_000_000)
    assert cb_tripped["tripped"] is True and cb_tripped["severity"] == "degraded"
    # Bootstrap refresh detects ok == False on testnet_reconciliation sentinel
    ws_chk = sched.WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    assert ws_chk._bootstrap_needs_refresh("testnet_reconciliation", live_sdk_root / "hl_reconciliation" / "latest.json") is True
    # Live SDK audit record nests coin inside order.coin (without top-level target_weights on legacy rows)
    (live_sdk_root / "hl_testnet_audit.jsonl").write_text(
        json.dumps(
            {
                "ts_ms": 1_795_999_000_000,
                "mode": "testnet_live",
                "orders": [{"mode": "testnet_live", "order": {"coin": "ETH", "side": "buy", "sz": 0.05}, "response": {"status": "ok"}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ch_live_eth = {
        "marginSummary": {"accountValue": "940.61"},
        "assetPositions": [{"position": {"coin": "ETH", "szi": "0.05", "positionValue": "127.47", "entryPx": "2549.4"}}],
    }
    rep_fixed = rec.run_reconciliation_tick(data_root=live_sdk_root, now_ms=1_796_000_060_000, clearinghouse_state=ch_live_eth)
    assert rep_fixed["ok"] is True and rep_fixed["breaches"] == []
    # Re-evaluating CB 1 minute later clears reconciliation-only degraded latch immediately (no 60m wait)!
    cb_healed = cb.evaluate_global_circuit_breaker(live_sdk_root, now_ms=1_796_000_060_000)
    assert cb_healed["tripped"] is False and cb_healed["severity"] == "ok" and cb_healed["reasons"] == []

    # Market-stress cooldown MUST survive an intervening reconciliation-only tick!
    (live_sdk_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 940.61, "drawdown_pct": 0.5, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 6.0}),
        encoding="utf-8",
    )
    (live_sdk_root / "hl_reconciliation" / "latest.json").write_text(
        json.dumps({"ok": False, "breaches": ["pos_drift:ETH=$50.00>$25.00"]}),
        encoding="utf-8",
    )
    cb_s1 = cb.evaluate_global_circuit_breaker(live_sdk_root, now_ms=1_796_000_120_000)
    assert cb_s1["tripped"] is True
    # 1m later: oracle normalizes (0.2%), recon still failing -> market_cooldown_until_ms preserved
    (live_sdk_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 940.61, "drawdown_pct": 0.5, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 0.2}),
        encoding="utf-8",
    )
    cb_s2 = cb.evaluate_global_circuit_breaker(live_sdk_root, now_ms=1_796_000_180_000)
    assert cb_s2["tripped"] is True
    # 2m later: recon also recovers -> market-stress 60m cooldown remains active!
    (live_sdk_root / "hl_reconciliation" / "latest.json").write_text(
        json.dumps({"ok": True, "breaches": []}),
        encoding="utf-8",
    )
    cb_s3 = cb.evaluate_global_circuit_breaker(live_sdk_root, now_ms=1_796_000_240_000)
    assert cb_s3["tripped"] is True and cb_s3["severity"] == "degraded"
    assert all(r["code"] != "reconciliation_drift" for r in cb_s3["reasons"])
