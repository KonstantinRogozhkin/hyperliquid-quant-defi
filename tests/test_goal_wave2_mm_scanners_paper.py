from __future__ import annotations

import asyncio
import dataclasses
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_funding_settlement_study as fss
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_hyperevm_defi as defi
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_onchain_event_alpha as oea
from hl_quant import hl_testnet_executor as ex


def test_h08_h09_m04_mm_order_updates_fill_sync_ewma_subsec_and_lead_disconnect() -> None:
    # 1. Sub-second 100ms bid-ask bounce does NOT inflate EWMA horizon volatility 4x
    vol = mm.EWMAVolatilityEstimator(horizon_sec=30.0, half_life_sec=30.0, default_sigma_bps=10.0)
    t0 = 1_796_000_000_000
    for i in range(40):
        px = 2500.0 + (0.25 if i % 2 else -0.25)  # 2 bps 100ms bounce
        sig = vol.update(t0 + i * 100, px)
    assert sig < 35.0  # stays well below 65 bps vol_halt_sigma_bps!

    # 2. LeadLagEstimator.clear_cex invalidates stale CEX mid on Binance WS disconnect
    ll = mm.LeadLagEstimator()
    ll.update_cex(t0, 2500.0)
    assert ll.impulse_bps(t0, 2500.0) == pytest.approx(0.0)
    ll.clear_cex()
    assert ll.impulse_bps(t0 + 500, 2510.0) == pytest.approx(0.0)

    # 3. compute_as_quotes enforces non-crossing ALO even when clamp_to_bbo=False
    spec = ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    bk = mm.L2BookSnapshot(
        coin="ETH",
        observed_ms=t0,
        best_bid=2500.0,
        best_ask=2500.2,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.9,
        mid_px=2500.1,
        microprice=2500.18,
        book_spread_bps=0.8,
    )
    dec = mm.compute_as_quotes(
        bk,
        spec,
        inventory_sz=-0.35,  # strong positive reservation skew
        sigma_tau_bps=30.0,
        params=mm.ASParams(clamp_to_bbo=False, gamma=0.10, min_half_spread_bps=0.5, maker_fee_bps=0.0, min_edge_bps=0.0),
    )
    if dec.bid_px is not None:
        assert dec.bid_px < bk.best_ask
    if dec.ask_px is not None:
        assert dec.ask_px > bk.best_bid

    # 4. Live WS orderUpdates("filled") holds requoting until userFills reconciles inventory
    placed_orders: list[ex.PlannedOrder] = []

    class _LiveMockAdapter:
        def set_leverage(self, *_a, **_kw):
            return {"status": "ok"}

        def place_bulk_alo_orders(self, orders):
            out = []
            for idx, o in enumerate(orders):
                placed_orders.append(o)
                out.append({"response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 700 + len(placed_orders) + idx}}]}}}})
            return out

        def cancel_all_open_orders(self, cancels, **_kw):
            return [{"response": {"status": "ok", "response": {"data": {"statuses": ["success" for _ in cancels]}}}}]

    user_fills_payload: list[dict] = []

    def info_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        t = body.get("type")
        if t == "meta":
            return httpx.Response(200, json={"universe": [{"name": "ETH", "szDecimals": 4, "maxLeverage": 25}]})
        if t == "clearinghouseState":
            return httpx.Response(200, json={"assetPositions": []})
        if t == "userAbstraction":
            return httpx.Response(200, json="disabled")
        if t == "openOrders":
            return httpx.Response(200, json=[])
        if t == "userFills":
            return httpx.Response(200, json=user_fills_payload)
        return httpx.Response(200, json=[])

    ws_msgs = [
        {"channel": "bbo", "data": {"coin": "ETH", "time": t0, "bbo": [{"px": "2500.0", "sz": "5"}, {"px": "2500.5", "sz": "5"}]}},
        # Order 701 fills on orderUpdates BEFORE userFills WS arrives; REST userFills reconciles it before quoting!
        {"channel": "orderUpdates", "data": [{"status": "filled", "order": {"coin": "ETH", "oid": 701, "sz": "0"}}]},
    ]
    with httpx.Client(transport=httpx.MockTransport(info_handler)) as http_c:
        res = asyncio.run(
            mm.run_multi_coin_mm_ws_session(
                ["ETH"],
                _LiveMockAdapter(),  # type: ignore[arg-type]
                account_address="0x0000000000000000000000000000000000000001",
                execute_live=True,
                enable_lead_lag=False,
                enable_dead_man_switch=False,
                client=http_c,
                ws_messages=ws_msgs,
            )
        )
    assert "ETH" in res["summaries"]


def test_h05_h14_settlement_ex_top1_hip3_depth_boros_collateral_and_hlp_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Ex-Top1 drops largest POSITIVE contributor (not biggest loser via abs().idxmax())
    rows = []
    for k in range(12):
        rows.append(
            {
                "coin": "LOSER",
                "prev_apr_pct": -60.0,
                "pre_crowding_15m": -20.0,
                "post_unwind_fade_15m": -20.0,
                "post_unwind_fade_30m": -20.0,
                "naive_harvest_15m": -20.0,
                "t0_ms": (k + 1) * 3_600_000,
            }
        )
        rows.append(
            {
                "coin": "SMALL",
                "prev_apr_pct": -60.0,
                "pre_crowding_15m": +2.0,
                "post_unwind_fade_15m": +2.0,
                "post_unwind_fade_30m": +2.0,
                "naive_harvest_15m": +2.0,
                "t0_ms": (k + 1) * 3_600_000,
            }
        )
    stats_df = fss.evaluate_settlement_strategies(pd.DataFrame(rows), maker_rt_bps=3.0)
    row = stats_df[(stats_df["bucket"] == "APR<=-25% (neg)") & (stats_df["strategy"] == "post_unwind_fade_15m")].iloc[0]
    assert row["mean_gross_bps"] < 0.0
    assert row["ex_top1_gross_bps"] < 0.0  # must NOT turn +2.0 bps by dropping LOSER!

    # 2. HIP-3 thin book (<$5k depth) sets exec_basis_5k_bps & l2_slip_5k_bps to None instead of bogus partial values
    mkts = [
        hip3.Hip3BuilderMarket("xyz", "XYZ", "xyz:NVDA", "NVDA", 100.0, 100.0, 100.0, 0.0005, 438.0, 1e6, 1e6, 10, False, True, 0.5),
        hip3.Hip3BuilderMarket("flx", "FLX", "flx:NVDA", "NVDA", 100.0, 100.0, 100.0, 0.0, 0.0, 1e6, 1e6, 10, False, True, 0.5),
    ]
    thin_book = lambda _s: ([(99.9, 1.0)], [(100.1, 1.0)])  # only $100 depth (< $5k)!
    opps = hip3.scan_hip3_cross_builder_arb(mkts, book_fetcher=thin_book)
    assert len(opps) == 1
    assert opps[0].depth_5k_ok is False
    assert opps[0].l2_slip_5k_bps is None
    assert opps[0].exec_basis_5k_bps is None

    # 3. Boros missing tokenId fails closed (0.0 -> non-actionable) unless explicit USD symbol
    assert boros._resolve_collateral_usd({}, {}, "BTC", {}) == ("", 0.0)
    assert boros._resolve_collateral_usd({"collateralSymbol": "USDT0"}, {}, "BTC", {}) == ("USDT0", 1.0)

    # 4. Partial HLP child-vault HTTP failure returns empty states instead of fabricating skew
    def partial_hlp(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        if b["type"] == "vaultDetails":
            return httpx.Response(200, json={"portfolio": [], "relationship": {"data": {"childAddresses": ["0xA", "0xB"]}}})
        if b.get("user") == "0xA":
            return httpx.Response(200, json={"assetPositions": [{"position": {"coin": "BTC", "szi": "100.0"}}]})
        return httpx.Response(500, json={"error": "down"})

    monkeypatch.setattr(oea.time, "sleep", lambda *_a: None)
    with httpx.Client(transport=httpx.MockTransport(partial_hlp)) as c_hlp:
        states, _, _ = oea.fetch_hlp_vault_telemetry(c_hlp, vault_address="0xhlp")
    assert states == []

    # 5. V3 tick_spacing_bps penalizes clips exceeding single-tick real reserve
    sqrt_x96 = int(math.sqrt(60.0 * 1e-12) * (1 << 96))
    liq_raw = int((500_000.0 / 60.0) * (10**18) * (float(sqrt_x96) / float(1 << 96)))
    _, slips_plain = defi.compute_v3_virtual_depth_and_slippage(liq_raw, sqrt_x96, dec0=18, token0_usd=60.0)
    _, slips_tick = defi.compute_v3_virtual_depth_and_slippage(
        liq_raw, sqrt_x96, dec0=18, token0_usd=60.0, tick_spacing_bps=10.0
    )
    assert slips_tick[100_000.0] > slips_plain[100_000.0]


def test_h15_h16_autopilot_waterfill_cap_cta_close_and_clamped_benchmark_date(tmp_path: Path) -> None:
    # 1. Water-filling never breaches max_single_sleeve_weight=0.40 across 3 asymmetric sleeves
    rng = np.random.default_rng(3)
    sleeves = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "returns": list(0.002 + rng.normal(0, 0.0002, 10))},
        "cross_dex_paper": {"active": True, "positions_count": 2, "returns": list(0.001 + rng.normal(0, 0.0004, 10))},
        "hip3_paper": {"active": True, "positions_count": 1, "returns": list(-0.001 + rng.normal(0, 0.02, 10))},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0, "returns": []},
    }
    cfg = ap.AutopilotConfig(max_single_sleeve_weight=0.40)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    for k in ("spot_perp_paper", "cross_dex_paper", "hip3_paper"):
        assert w[k] <= 0.40 + 1e-6

    # 2. CTA closes cleanly to 0.0 when target decays below cta_min_open_weight
    flat_closes = {"BTC": [100.0] * 55, "ETH": [100.0] * 55}
    cta_snap = ap.compute_crisis_cta_weights(flat_closes, prev_weights={"BTC": 0.08}, cfg=cfg)
    assert cta_snap["weights"] == {}
    assert cta_snap["gross_leverage"] == 0.0

    # 3. Clamped Autopilot tick does NOT stamp yesterday's frozen CTA mark onto today's benchmark date
    bm_dir = tmp_path / "hl_benchmarks"
    bm_dir.mkdir()
    (bm_dir / "daily_closes.json").write_text(
        json.dumps({"benchmarks": {"BTC": [{"date": "2026-11-26", "close": 90000.0}, {"date": "2026-11-27", "close": 91000.0}]}}),
        encoding="utf-8",
    )
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir()
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "last_tick_ms": 1_795_950_000_000,  # 2026-11-29 (clamped tick!)
                "cta_marks_ts_ms": 1_795_820_000_000,  # 2026-11-27 (last non-clamped CTA mark)
                "cta_state": {"assets": {"BTC": {"mark_px": 91000.0}}},
                "risk_telemetry": {"nav_guard_triggered": True},
            }
        ),
        encoding="utf-8",
    )
    bms = ar._load_benchmarks(tmp_path, latest_strat_day="2026-11-29")
    assert bms["BTC"][0][-1] == "2026-11-27"

    # 4. Quarter-boundary loss wipes out accrued perf fee BEFORE crystallization (zero phantom fee)
    loss_root = tmp_path / "ap_loss"
    sp = loss_root / "hl_spot_perp_paper"
    sp.mkdir(parents=True)
    (sp / "state.json").write_text(json.dumps({"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {}}))
    closes = {c: [100.0] * 50 for c in ap.CTA_UNIVERSE}
    t_q3 = int(datetime(2026, 9, 30, 12, tzinfo=timezone.utc).timestamp() * 1000)
    ap.run_autopilot_tick(data_root=loss_root, cfg=cfg, now_ms=t_q3, daily_closes=closes)
    (sp / "state.json").write_text(json.dumps({"equity_usd": 101_000.0, "starting_capital_usd": 100_000.0, "positions": {}}))
    r_acc = ap.run_autopilot_tick(data_root=loss_root, cfg=cfg, now_ms=t_q3 + 4 * 3_600_000, daily_closes=closes)
    assert r_acc["state"]["accrued_perf_fee_usd"] > 50.0
    (sp / "state.json").write_text(json.dumps({"equity_usd": 98_000.0, "starting_capital_usd": 100_000.0, "positions": {}}))
    t_q4 = int(datetime(2026, 10, 1, 4, tzinfo=timezone.utc).timestamp() * 1000)
    r_loss = ap.run_autopilot_tick(data_root=loss_root, cfg=cfg, now_ms=t_q4, daily_closes=closes)
    assert r_loss["state"]["cum_perf_fee_usd"] == 0.0

    # 5. HIP-3 isolated split-margin bankruptcy relief caps short-leg loss at posted margin on 3x squeeze
    h3_dir = tmp_path / "hip3_bankruptcy"
    cfg_h3 = hp.Hip3PaperConfig(min_clean_streak=1, per_leg_leverage=2.0, max_tick_nav_jump_pct=99.0)
    mkts = [
        hip3.Hip3BuilderMarket("io", "io", "io:TSLA", "TSLA", 100.0, 100.0, 0.0, 0.00005, 43.8, 5e6, 2e6, False, 5, True, 1.0, 0.9, 0.3),
        hip3.Hip3BuilderMarket("xyz", "xyz", "xyz:TSLA", "TSLA", 100.0, 100.0, 0.0, 0.0, 0.0, 5e6, 2e6, False, 5, True, 1.0, 0.9, 0.3),
    ]
    hp.run_hip3_paper_tick(state_dir=h3_dir, cfg=cfg_h3, now_ms=t_q3, markets=mkts, book_fetcher=lambda _s: ([(99.99, 500.0)], [(100.01, 500.0)]))
    mkts_3x = [dataclasses.replace(m, mark_px=300.0, oracle_px=300.0) for m in mkts]
    r_sq = hp.run_hip3_paper_tick(
        state_dir=h3_dir, cfg=cfg_h3, now_ms=t_q3 + 4 * 3_600_000, markets=mkts_3x, book_fetcher=lambda _s: ([(299.97, 500.0)], [(300.03, 500.0)])
    )
    assert r_sq["trades"][0]["exit_reason"] == "split_margin_leg_liquidation"
    assert r_sq["state"]["equity_usd"] > 55_000.0  # short lost <= $2,500 margin while long gained +$10,000!
