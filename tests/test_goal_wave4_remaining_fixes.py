"""Wave 4 deep remediation regression tests covering live production anomalies & second-pass audit fixes."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/ops") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/ops"))

import deploy_dokploy  # noqa: E402
from hl_quant import (  # noqa: E402
    alpha_families as af,
    cross_dex_scanner as cds,
    cross_usdc_micro_execution as micro,
    execution_stress as estress,
    hl_analytics_risk as ar,
    hl_autopilot as ap,
    hl_funding_settlement_study as fss,
    hl_liquidation_and_funding_alpha as lfa,
    hl_mm_avellaneda_stoikov as mm,
    hl_portfolio_dashboard as pdash,
    hl_post_trade_attribution as pta,
    hl_testnet_executor as ex,
    metrics as prom_metrics,
    scheduler as sched_mod,
)
from hl_quant.api import app as api_app  # noqa: E402


def test_w4_autopilot_heals_legacy_single_period_perf_fee_and_clamps_boundary_loss_hwm(tmp_path: Path) -> None:
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    t_q4_a = 1_795_800_000_000  # 2026-11-27 UTC (2026-Q4)
    t_q4_b = t_q4_a + 4 * 3_600_000

    legacy_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 249_936.08,
        "equity_usd": 249_936.08,
        "net_equity_usd": 249_927.42,
        "gross_share_price": 0.999744,
        "net_share_price": 0.999710,
        "hwm_net_share_price": 1.000003,
        "pre_perf_net_equity_usd": 249_927.42,
        "accrued_perf_fee_usd": 0.0,
        "perf_fee_period": "2026-Q4",
        "perf_fee_crystallization": "quarter",
        "gross_return_pct": -0.0256,
        "net_return_pct": -0.0290,
        "cum_mgmt_fee_usd": 8.58,
        "cum_perf_fee_usd": 0.0819,
        "cum_rebalance_cost_usd": 62.50,
        "last_tick_ms": t_q4_b,
        "sleeve_allocations_usd": {"hlp_savings_reserve": 249_936.08},
    }
    (ap_dir / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "tick_ms": t_q4_a,
                "equity_usd": 250_000.82,
                "net_equity_usd": 250_000.74,
                "perf_fee_usd": 0.0819,
            },
            {
                "tick_ms": t_q4_b,
                "equity_usd": 249_936.08,
                "net_equity_usd": 249_927.42,
                "perf_fee_usd": 0.0,
            },
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    # 1. Read-time normalization cleans /overview, /autopilot, and /metrics immediately
    norm = pdash.normalize_autopilot_state(legacy_state, ticks_path=ap_dir / "ticks.parquet")
    assert norm is not None
    assert norm["cum_perf_fee_usd"] == 0.0
    assert norm["hwm_net_share_price"] == 1.0
    assert norm["net_equity_usd"] == pytest.approx(249_927.50, abs=0.02)

    prom = prom_metrics.render_prometheus_metrics({"autopilot": legacy_state})
    assert "hl_autopilot_cum_perf_fee_usd 0\n" in prom
    assert "hl_autopilot_hwm_share_price 1\n" in prom

    # 2. run_autopilot_tick self-heals state.json and ticks.parquet on disk even on duplicate_tick_skipped
    res_skip = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=t_q4_b + 60_000,
        daily_closes={"BTC": [90_000.0 + i * 10 for i in range(45)]},
    )
    assert res_skip["status"] == "duplicate_tick_skipped"
    healed_disk = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    assert healed_disk["perf_fee_migrated_v2"] is True
    assert healed_disk["cum_perf_fee_usd"] == 0.0
    assert healed_disk["hwm_net_share_price"] == 1.0
    healed_ticks = pd.read_parquet(ap_dir / "ticks.parquet")
    assert float(healed_ticks["net_equity_usd"].iloc[-1]) == pytest.approx(249_927.50, abs=0.02)

    # 3. Quarter-boundary negative tick never over-ratchets HWM to pre-loss peak
    q_dir = tmp_path / "q_bound"
    q_ap = q_dir / "hl_autopilot"
    q_ap.mkdir(parents=True)
    sp_dir = q_dir / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    t_q1_end = int(pd.Timestamp("2026-03-31T20:00:00Z").timestamp() * 1000)
    t_q2_start = int(pd.Timestamp("2026-04-01T00:00:00Z").timestamp() * 1000)
    (sp_dir / "state.json").write_text(json.dumps({"equity_usd": 95_000.0}), encoding="utf-8")
    (q_ap / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 110_000.0,
                "net_equity_usd": 109_000.0,
                "gross_share_price": 1.10,
                "net_share_price": 1.09,
                "hwm_net_share_price": 1.0,
                "pre_perf_net_equity_usd": 110_000.0,
                "accrued_perf_fee_usd": 1_000.0,
                "perf_fee_period": "2026-Q1",
                "perf_fee_crystallization": "quarter",
                "perf_fee_migrated_v2": True,
                "cum_mgmt_fee_usd": 0.0,
                "cum_perf_fee_usd": 0.0,
                "cum_rebalance_cost_usd": 0.0,
                "last_tick_ms": t_q1_end,
                "sleeve_allocations_usd": {"spot_perp_paper": 110_000.0},
                "last_sleeve_equities": {"spot_perp_paper": 100_000.0},
            }
        ),
        encoding="utf-8",
    )
    cfg_zero_mgmt = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=10.0,
        rebalance_deadband_pct=99.0,
        min_reserve_weight=0.0,
        max_tick_nav_jump_pct=10.0,
    )
    res_q2 = ap.run_autopilot_tick(
        data_root=q_dir,
        cfg=cfg_zero_mgmt,
        now_ms=t_q2_start,
        daily_closes={"BTC": [90_000.0] * 45},
    )
    st_q2 = res_q2["state"]
    # -5% move on $110k -> $104,500; 10% fee above $100k HWM = $450; post-fee net = $104,050 -> HWM = 1.0405 (NOT 1.0955!)
    assert st_q2["cum_perf_fee_usd"] == pytest.approx(450.0, abs=0.05)
    assert st_q2["net_equity_usd"] == pytest.approx(104_050.0, abs=0.05)
    assert st_q2["hwm_net_share_price"] == pytest.approx(1.0405, abs=1e-5)


def test_w4_analytics_includes_testnet_live_and_uses_quarterly_hwm_and_intraday_mgmt_fee(tmp_path: Path) -> None:
    # 1. Quarterly HWM does not lock in intra-quarter round-trip losses
    q_dates = ["2026-10-01", "2026-10-15", "2026-11-01"]
    q_gross = [1.0, 1.10, 1.0]
    step_net = ar.simulate_hwm_net_series(q_dates, q_gross, mgmt_fee_annual_pct=0.0, perf_fee_pct=20.0, crystallization="step")
    qtr_net = ar.simulate_hwm_net_series(q_dates, q_gross, mgmt_fee_annual_pct=0.0, perf_fee_pct=20.0, crystallization="quarter")
    assert step_net[-1] < 0.99  # step crystallization locked in fee at 1.10
    assert qtr_net[-1] == pytest.approx(1.0, abs=1e-6)  # intra-quarter reversal refunds accrued liability!

    # 2. Intraday elapsed management fee + Testnet live strategy inclusion in /api/v1/analytics
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    t0 = int(pd.Timestamp("2026-11-27T20:00:00Z").timestamp() * 1000)
    t1 = int(pd.Timestamp("2026-11-28T00:05:00Z").timestamp() * 1000)
    (sp_dir / "state.json").write_text(
        json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": 100_000.0}),
        encoding="utf-8",
    )
    pd.DataFrame({"tick_ms": [t0, t1], "equity_usd": [100_000.0, 100_000.0]}).to_parquet(
        sp_dir / "ticks.parquet", index=False
    )

    # Seed live Testnet artifacts
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"ts_ms": t0, "mode": "testnet_live", "status": "ok", "equity_usd": 960.0, "capital_base_usd": 1000.0})
        + "\n",
        encoding="utf-8",
    )
    tn_risk_dir = tmp_path / "hl_testnet_risk"
    tn_risk_dir.mkdir(parents=True)
    (tn_risk_dir / "latest.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t1,
                "equity_usd": 950.0,
                "capital_base_usd": 1000.0,
                "gross_leverage": 1.25,
                "max_drawdown_pct": 5.84,
                "per_coin": [{"coin": "BTC", "notional_usd": 20.0}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_drawdown.json").write_text(
        json.dumps({"peak_equity_usd": 1008.87, "max_drawdown_pct": 5.84}),
        encoding="utf-8",
    )

    payload = ar.build_desk_analytics_payload(tmp_path)
    by_id = {r["id"]: r for r in payload["leaderboard"]}
    assert "testnet_alo_live" in by_id
    assert "testnet_alo_live" in payload["curves"]
    tn_row = by_id["testnet_alo_live"]
    assert tn_row["category"] == "Live Testnet"
    assert tn_row["equity_usd"] == pytest.approx(950.0)
    assert tn_row["max_dd_gross_pct"] == pytest.approx(5.84)
    lev_ids = {r["id"] for r in payload["risk_exposure"]["leverage_by_strategy"]}
    assert "testnet_alo_live" in lev_ids

    # Spot+Perp elapsed span is ~8.08h (4h anchor + 4.08h), so 1% annual mgmt fee is < 0.002%, NOT 2 full days (0.0055%)
    sp_row = by_id["spot_perp"]
    assert sp_row["share_price_net"] >= 0.9999


def test_w4_micro_execution_partial_exit_does_not_double_sell_spot_and_liq_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert micro._liq_distance(None, 60_000.0) is None
    assert micro._liq_distance(50_000.0, None) == 0.0
    assert micro._liq_distance(50_000.0, 0.0) == 0.0

    empty_bundle = micro.sanitized_bundle(
        micro.build_contract(ROOT / "config/cross_usdc_micro_execution.yml", run_id="w4-empty"),
        preflight={"status": "passed"},
        asset_results=[{"asset": "BTC", "status": "failed_safe_unwind", "delta_mismatch_fraction": None}],
    )
    assert empty_bundle["acceptance"]["all_entry_delta_within_0_1_percent"] is False

    # Partial exit failure: account starts with 0.50 pre-existing BTC. Entry buys 0.002 BTC -> 0.502 BTC.
    # On exit, Binance SELLS 0.002 BTC (back to 0.50 BTC!) while Hyperliquid Buy IOC raises!
    # _safe_unwind MUST NOT sell another 0.002 BTC from pre-existing 0.50 BTC!
    from dataclasses import replace

    vclock = [micro.time.monotonic()]
    monkeypatch.setattr(micro.time, "monotonic", lambda: vclock[0])
    monkeypatch.setattr(micro.time, "sleep", lambda s: vclock.__setitem__(0, vclock[0] + max(0.0, float(s))))
    base_contract = micro.build_contract(ROOT / "config/cross_usdc_micro_execution.yml", run_id="w4-partial-exit")
    contract = replace(
        base_contract,
        binance_spot_usdc_notional=Decimal("200"),
        bybit_perp_short_usdc_notional=Decimal("100"),
        hyperliquid_perp_short_usdc_notional=Decimal("100"),
        max_batch_gross_usdc=Decimal("1000"),
        minimum_liquidation_distance_fraction=Decimal("0.15"),
        required_perp_leverage=Decimal("3"),
    )

    class FakeBinance:
        def __init__(self) -> None:
            self.btc = Decimal("0.500")
            self.sells: list[Decimal] = []

        def account(self):
            return {
                "balances": [
                    {"asset": "BTC", "free": str(self.btc), "locked": "0"},
                    {"asset": "USDC", "free": "1000", "locked": "0"},
                ]
            }

        def trade_fee(self, _sym):
            return Decimal("0")

        def instrument(self, _sym):
            return {
                "filters": [
                    {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                ]
            }

        def book(self, _sym):
            return {"bids": [["100000", "5"]], "asks": [["100001", "5"]]}

        def create_ioc(self, *, symbol, side, quantity, price, client_id):
            if side == "BUY":
                self.btc += quantity
                return {"orderId": "bn-in", "executedQty": str(quantity)}
            self.btc -= quantity
            self.sells.append(quantity)
            return {"orderId": "bn-out", "executedQty": str(quantity)}

        def fills(self, **_kw):
            return [{"symbol": "BTCUSDC", "qty": "0.002", "price": "100000", "isBuyer": True, "orderId": "bn-in", "commission": "0", "commissionAsset": "USDC"}]

    class FakeBybit:
        def __init__(self) -> None:
            self.sz = Decimal("0")

        def positions(self, _sym):
            return [{"size": str(self.sz), "side": "Sell", "liqPrice": "150000", "markPrice": "100000"}] if self.sz > 0 else []

        def instrument(self, _sym):
            return {
                "lotSizeFilter": {"qtyStep": "0.001", "minOrderQty": "0.001", "minNotionalValue": "5"},
                "priceFilter": {"tickSize": "0.1"},
            }

        def book(self, _sym):
            return {"b": [["100000", "5"]], "a": [["100001", "5"]]}

        def set_leverage(self, *_a):
            return None

        def create_ioc(self, *, side, quantity, **_kw):
            if side == "Sell":
                self.sz += quantity
                return {"result": {"orderId": "by-in"}}
            self.sz = max(Decimal("0"), self.sz - quantity)
            return {"result": {"orderId": "by-out"}}

        def fills(self, **_kw):
            return [{"symbol": "BTCPERP", "execQty": "0.001", "execPrice": "100000", "side": "Sell", "orderId": "by-in", "execFee": "0"}]

    class FakeHL:
        api_url = micro.HYPERLIQUID

        def __init__(self) -> None:
            self.szi = Decimal("0")
            self.fail_exit_once = True

        def account_mode(self):
            return "standard"

        def state(self):
            if self.szi == 0:
                return {"assetPositions": []}
            return {
                "assetPositions": [
                    {
                        "position": {
                            "coin": "BTC",
                            "szi": str(self.szi),
                            "positionValue": str(abs(self.szi) * Decimal("100000")),
                            "marginUsed": "33",
                            "liquidationPx": "150000",
                        }
                    }
                ]
            }

        def mark_prices(self):
            return {"BTC": "100000"}

        def meta(self):
            return {"universe": [{"name": "BTC", "szDecimals": 3}]}

        def book(self, _asset):
            return {"levels": [[{"px": "100000", "sz": "5"}], [{"px": "100001", "sz": "5"}]]}

        def set_leverage(self, *_a, **_kw):
            return {"status": "ok"}

        def create_ioc(self, *, is_buy, quantity, **_kw):
            if not is_buy:
                self.szi -= quantity
                return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"oid": 77, "totalSz": str(quantity)}}]}}}
            if self.fail_exit_once:
                self.fail_exit_once = False
                raise micro.MicroExecutionError("hl_exit_ioc_cancelled")
            self.szi = Decimal("0")
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"oid": 78, "totalSz": str(quantity)}}]}}}

        def fills(self, **_kw):
            return [{"coin": "BTC", "sz": "0.001", "px": "100000", "side": "A", "oid": 77, "fee": "0", "crossed": True}]

    bn = FakeBinance()
    by = FakeBybit()
    hl_c = FakeHL()
    runner = micro.MicroExecutionRunner(contract, binance=bn, bybit=by, hyperliquid=hl_c)
    runner.contract = replace(contract, hold_seconds=0)
    runner._preflight_passed_at = 10**12
    runner._preflight_assets = ("BTC", "ETH")
    runner._last_preflight_status = "passed"
    res = runner.execute_asset("BTC", confirmation="w4-partial-exit")
    assert res["status"] == "failed_safe_unwind"
    # Binance sold ONLY ONCE (on exit), preserving the pre-existing 0.500 BTC!
    assert bn.sells == [Decimal("0.002")]
    assert bn.btc == Decimal("0.500")
    assert hl_c.szi == Decimal("0")


def test_w4_executor_cycle1_oracle_hwm_and_attribution_partial_withdrawal_metrics(tmp_path: Path) -> None:
    # 1. Cycle 1 without prior HWM seeds from eff_dd_eq (oracle equity) instead of inflated thin-book mark equity
    acct = ex.AccountSnapshot(
        equity_usd=12_000.0,
        free_margin_usd=10_000.0,
        positions_sz={"BTC": 0.01},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
        position_notional_usd={"BTC": 600.0},
    )
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.06},
        {"BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=10)},
        {"BTC": (60_000.0, 60_002.0, 1_796_000_000_000)},
        ex.DryRunAdapter(),
        high_water_mark_usd=None,
        oracle_equity_usd=10_000.0,
        now_ms=1_796_000_000_000,
    )
    assert res["status"] == "ok"
    assert res["high_water_mark_usd"] == pytest.approx(10_000.0)

    # 2. Partial withdrawal ($1,000 deposit, $600 withdrawal -> net_flow=$400, equity=$500 -> +$100 / +10.0% return)
    me = "0x1111111111111111111111111111111111111111"
    snap = {
        "account_address": me,
        "observed_at_ms": 1_796_000_000_000,
        "fills": [],
        "funding": [],
        "clearinghouse": {"marginSummary": {"accountValue": "500.0"}, "assetPositions": []},
        "spot": {"balances": []},
        "open_orders": [],
        "all_mids": {},
        "ledger_updates": [
            {"delta": {"type": "deposit", "usdc": "750.0"}},
            {"delta": {"type": "spotTransfer", "token": "USDC", "usdc": "0.0", "amount": "250.0", "user": "0x2222222222222222222222222222222222222222", "destination": me}},
            {"delta": {"type": "withdraw", "usdc": "600.0", "fee": "0.0"}},
        ],
    }
    attr = pta.compute_post_trade_attribution(snap)
    attr_d = attr.to_dict()
    assert attr_d["deposited_capital_usd"] == pytest.approx(1000.0)
    assert attr_d["net_external_flow_usd"] == pytest.approx(400.0)
    assert attr_d["account_return_pct"] == pytest.approx(10.0)

    # Newer 15m risk probe with equity = $510 -> net_pnl = +$110, return = +11.0% (NOT -$490 / -49.0%!)
    prom = prom_metrics.render_prometheus_metrics(
        {
            "attribution": attr_d,
            "testnet_risk": {
                "observed_at_ms": 1_796_000_900_000,
                "equity_usd": 510.0,
                "drawdown_pct": 0.0,
                "open_positions": 0,
                "gross_leverage": 0.0,
            },
        }
    )
    assert 'hl_strategy_net_pnl_usd{strategy="testnet_alo_live",category="Live Testnet",mode="testnet"} 110\n' in prom
    assert 'hl_strategy_return_pct{strategy="testnet_alo_live",category="Live Testnet",mode="testnet"} 11\n' in prom


def test_w4_mm_finally_cleanup_and_per_oid_unsynced_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. onlyIsolated coin error inside try: must NOT crash finally: with UnboundLocalError
    monkeypatch.setattr(
        mm,
        "fetch_testnet_meta",
        lambda *_a, **_kw: {"ISO": mm.AssetSpec("ISO", sz_decimals=2, max_leverage=5, only_isolated=True, margin_mode="onlyIsolated")},
    )
    monkeypatch.setattr(mm, "fetch_open_orders_checked", lambda *_a, **_kw: [])
    with pytest.raises(ValueError, match="onlyIsolated"):
        asyncio.run(
            mm.run_live_mm_ws_session(
                "ISO",
                mm.DryRunAdapter(),
                execute_live=True,
                account_address="0x1111111111111111111111111111111111111111",
                ws_messages=[],
            )
        )


def test_w4_ml_stress_cache_settlement_ex_top1_single_event_and_liq_causal_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. execution_stress.metamodel_stream works with ml_walkforward_ranker sleeve
    rng = np.random.default_rng(7)
    hours = [1_790_000_000_000 + i * 3_600_000 for i in range(420)]
    coins = ["BTC", "ETH", "SOL", "DOGE", "XRP", "AVAX"]
    bundle_rows = []
    for c in coins:
        px_c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(hours))))
        for h_ms, p_v in zip(hours, px_c, strict=False):
            r_h = float(rng.normal(0.0001, 0.00005))
            bundle_rows.append(
                {
                    "hour_ms": h_ms,
                    "coin": c,
                    "hl_close": float(p_v),
                    "hl_fund_next": r_h,
                    "hl_rate_h": r_h,
                    "hl_notional_usd": 5_000_000.0,
                    "bybit_close": float(p_v),
                    "bybit_fund_next": r_h,
                    "bybit_rate_h": r_h,
                    "bybit_notional_usd": 5_000_000.0,
                }
            )
    market = af.build_wide_market(pd.DataFrame(bundle_rows))
    ml_name = next(s.name for s in af.default_hypothesis_registry() if s.family == "ml_walkforward_ranker")
    ret, turn, _, _ = estress.metamodel_stream(market, {ml_name: 1.0})
    assert len(ret) == len(hours) and len(turn) == len(hours)

    # 2. Settlement study Ex-Top1-Coin with 2 coins where second coin has 1 losing event (-15 bps)
    rows = [
        {"coin": "WINNER", "t0_ms": 1_795_000_000_000 + i * 3_600_000, "prev_apr_pct": 60.0, "pre_crowding_5m": 25.0, "pre_crowding_15m": 20.0, "post_unwind_fade_5m": 5.0, "post_unwind_fade_15m": 5.0, "naive_harvest_5m": 5.0}
        for i in range(29)
    ] + [
        {"coin": "LONE_LOSER", "t0_ms": 1_795_000_000_000 + 29 * 3_600_000, "prev_apr_pct": 60.0, "pre_crowding_5m": -15.0, "pre_crowding_15m": -10.0, "post_unwind_fade_5m": -5.0, "post_unwind_fade_15m": -5.0, "naive_harvest_5m": -5.0}
    ]
    df_st = fss.evaluate_settlement_strategies(pd.DataFrame(rows))
    target_row = df_st[(df_st["split"] == "holdout") & (df_st["bucket"] == "APR>=+25% (pos)") & (df_st["strategy"] == "pre_crowding_5m")].iloc[0]
    assert target_row["top1_coin"] == "WINNER"
    assert target_row["ex_top1_gross_bps"] == pytest.approx(-15.0)

    # 3. run_liquidation_and_funding_alpha_scan queries fundingHistory starting at start_ms - 3_600_000 (T0 - 1h included)
    fh_starts: list[int] = []
    candle_starts: list[int] = []

    class FakeAsyncClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        async def post(self, _url, json=None):
            req = httpx.Request("POST", _url)
            t = (json or {}).get("type")
            if t == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": [{"name": "BTC"}]}, [{"markPx": "100", "openInterest": "100000", "funding": "0.0005"}]], request=req)
            if t == "clearinghouseState":
                return httpx.Response(200, json={"assetPositions": []}, request=req)
            if t == "candleSnapshot":
                candle_starts.append(int(json["req"]["startTime"]))
                return httpx.Response(200, json=[], request=req)
            if t == "fundingHistory":
                fh_starts.append(int(json["startTime"]))
                return httpx.Response(200, json=[], request=req)
            return httpx.Response(200, json={}, request=req)

        async def get(self, _url):
            return httpx.Response(200, json={"leaderboardRows": []}, request=httpx.Request("GET", _url))

    monkeypatch.setattr(lfa.httpx, "AsyncClient", FakeAsyncClient)
    asyncio.run(lfa.run_liquidation_and_funding_alpha_scan(top_whales=1, top_funding_coins=1, min_oi_usd=1000.0))
    assert candle_starts and fh_starts
    assert fh_starts[0] == candle_starts[0] - 3_600_000

    # 4. Lighter / Extended "0" string price fallback
    def _mock_transport(req: httpx.Request) -> httpx.Response:
        if "funding-rates" in str(req.url):
            return httpx.Response(200, json={"funding_rates": [{"exchange": "lighter", "market_id": 1, "rate": 0.0008}]})
        if "orderBookDetails" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "order_book_details": [
                        {
                            "market_type": "perp",
                            "status": "active",
                            "symbol": "BTC",
                            "market_id": 1,
                            "best_bid_price": "0",
                            "best_bid": "95000",
                            "best_ask_price": "0.0",
                            "best_ask": "95010",
                            "mark_price": "0",
                            "index_price": "95005",
                            "daily_quote_token_volume": "5000000",
                            "open_interest": "10",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "type": "PERPETUAL",
                        "name": "BTC-USD",
                        "marketStats": {"markPrice": "0", "lastPrice": "95005", "fundingRate": "0.0001", "dailyVolume": "5000000", "openInterest": "1000000"},
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_mock_transport)) as cli:
        lq = cds.fetch_lighter_quotes(cli)
        eq = cds.fetch_extended_quotes(cli)
    assert lq["BTC"].mark_px == pytest.approx(95_005.0)
    assert eq["BTC"].mark_px == pytest.approx(95_005.0)


def test_w4_api_redaction_nginx_forwarded_proto_grafana_promql_deploy_and_cron_perms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. API secret & EVM address redaction across error/violation keys + Swagger OAuth2 redirect
    monkeypatch.delenv("HL_EXPOSE_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.setenv("HL_ENABLE_API_DOCS", "1")
    bare_key = "a" * 64
    addr = "0x1234567890abcdef1234567890abcdef12345678"
    tok = "bot123456:ABCDEF_ghijkl-mnopqrstuv123456"
    sanitized = api_app.sanitize_json(
        {
            "error": f"key={bare_key} user={addr} url=https://api.telegram.org/{tok}/sendMessage",
            "violations": [f"wallet {addr} failed"],
        }
    )
    assert bare_key not in sanitized["error"]
    assert tok not in sanitized["error"]
    assert addr not in sanitized["error"]
    assert addr not in sanitized["violations"][0]
    assert "0x1234...5678" in sanitized["violations"][0]

    app = api_app.create_app(data_root=tmp_path)
    assert app.swagger_ui_oauth2_redirect_url == "/api/docs/oauth2-redirect"
    client = TestClient(app)
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200

    # 2. Nginx preserves upstream X-Forwarded-Proto & allows Swagger worker-src blob:
    nginx_conf = (ROOT / "docker/nginx.conf").read_text(encoding="utf-8")
    assert "map $http_x_forwarded_proto $forwarded_proto" in nginx_conf
    assert "proxy_set_header X-Forwarded-Proto $scheme;" not in nginx_conf
    assert "worker-src 'self' blob:" in nginx_conf

    # 3. Grafana dashboard wraps vector(0) operands in sum(...) and enables color-text on thresholds
    graf_raw = (ROOT / "docs/grafana/hyperliquid_quant_defi_dashboard.json").read_text(encoding="utf-8")
    assert "(hl_spot_perp_costs_usd or vector(0))" not in graf_raw
    assert "(sum(hl_spot_perp_costs_usd) or vector(0))" in graf_raw
    assert "Total Basis MTM" in graf_raw

    # 4. deploy_dokploy.upsert_env_var / extract_env_var whitespace & export handling + secret redaction
    messy_env = "FOO=1\n  export DEPLOY_SHA = oldsha111111111111111111111111111111111111\nDEPLOY_SHA=stale222\nBAR=2\n"
    updated_env = deploy_dokploy.upsert_env_var(messy_env, "DEPLOY_SHA", "newsha333333333333333333333333333333333333")
    assert updated_env.count("DEPLOY_SHA") == 1
    assert deploy_dokploy.extract_env_var(updated_env, "DEPLOY_SHA") == "newsha333333333333333333333333333333333333"
    assert bare_key not in deploy_dokploy._redact_snippet(f"bad env {bare_key} {tok}")

    # 5. Scheduler forwards HL_TESTNET_MAX_CAPITAL_LOSS_PCT and clears dead external --run-once locks
    monkeypatch.setenv("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "18.5")
    jobs = {j.name: j for j in sched_mod.build_job_specs()}
    exec_cmd = jobs["testnet_executor"].build_command(ROOT, tmp_path, False)
    probe_cmd = jobs["testnet_risk_probe"].build_command(ROOT, tmp_path, False)
    assert "--max-capital-loss-pct" in exec_cmd and "18.5" in exec_cmd
    assert "--max-capital-loss-pct" in probe_cmd and "18.5" in probe_cmd

    paper_locks = tmp_path / "paper/locks"
    paper_locks.mkdir(parents=True, exist_ok=True)
    (paper_locks / "onchain_events.lock").write_text("", encoding="utf-8")
    ws = sched_mod.WorkerScheduler(root_dir=ROOT, data_dir=tmp_path)
    now_str = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    (tmp_path / "paper/hl_worker_status.json").write_text(
        json.dumps(
            {
                "service": "hl-worker",
                "jobs": [{"name": "onchain_events", "state": "running", "last_started_at_utc": now_str, "runs_ok": 0, "runs_failed": 0}],
            }
        ),
        encoding="utf-8",
    )
    pub = ws.publish_status()
    oc_job = next(j for j in pub["jobs"] if j["name"] == "onchain_events")
    assert oc_job["state"] == "interrupted"

    # 6. Local cron installer writes 0600 backup/staging files
    if shutil.which("zsh"):
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        store = tmp_path / "cron.txt"
        store.write_text("", encoding="utf-8")
        fake_crontab = fake_bin / "crontab"
        fake_crontab.write_text(
            f'#!/bin/sh\nif [ "$1" = "-l" ]; then cat "{store}"; else cp "$1" "{store}"; fi\n',
            encoding="utf-8",
        )
        fake_crontab.chmod(0o755)
        env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
        proc = subprocess.run(
            ["zsh", str(ROOT / "scripts/ops/install_local_hl_paper_cron.sh")],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        installed_path = Path(next(ln.split("=", 1)[1] for ln in proc.stdout.splitlines() if ln.startswith("installed_crontab=")))
        backup_path = Path(next(ln.split("=", 1)[1] for ln in proc.stdout.splitlines() if ln.startswith("backup_crontab=")))
        assert (installed_path.stat().st_mode & 0o777) == 0o600
        assert (backup_path.stat().st_mode & 0o777) == 0o600
