from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import cex_perp_public as cex
from hl_quant import cross_usdc_micro_execution as micro
from hl_quant import execution_stress as es
from hl_quant import funding_arb as fa
from hl_quant import hl_liquidation_and_funding_alpha as lfa
from hl_quant import hl_microstructure as ms
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant import hyperliquid as hl
from hl_quant import paper_tracker as pt
from hl_quant import universe_selection as us


def test_c01_subsecond_settlement_jitter_captured_on_hl_and_binance() -> None:
    h_ms = hl.FUNDING_STEP_MS
    floor_h = 1_795_881_600_000
    observed = floor_h + 300_000  # 00:05 UTC cron

    def hl_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        rows = [
            {"coin": "BTC", "fundingRate": "0.0001", "premium": "0.0", "time": floor_h - h_ms + 12},
            {"coin": "BTC", "fundingRate": "0.0002", "premium": "0.0", "time": floor_h + 70},  # 70ms jitter!
            {"coin": "BTC", "fundingRate": "0.0009", "premium": "0.0", "time": floor_h + h_ms + 5},
        ]
        out = [r for r in rows if body["startTime"] <= r["time"] <= body["endTime"]]
        return httpx.Response(200, json=out)

    hl_client = hl.HyperliquidInfoClient(transport=httpx.MockTransport(hl_handler), sleep=lambda _: None)
    hl_got = hl.collect_funding(hl_client, "BTC", floor_h - 2 * h_ms, floor_h, now_ms=observed)
    assert len(hl_got.rows) == 2
    assert int(hl_got.rows["time_ms"].iloc[-1]) == floor_h + 70

    def bn_handler(req: httpx.Request) -> httpx.Response:
        lo = int(req.url.params["startTime"])
        hi = int(req.url.params["endTime"])
        rows = [
            {"symbol": "BTCUSDT", "fundingTime": floor_h + 15, "fundingRate": "0.0003"},
            {"symbol": "BTCUSDT", "fundingTime": floor_h + 8 * h_ms + 10, "fundingRate": "0.0008"},
        ]
        return httpx.Response(200, json=[r for r in rows if lo <= r["fundingTime"] <= hi])

    bn_client = cex.PublicGetClient(cex.BINANCE_FAPI, transport=httpx.MockTransport(bn_handler), sleep=lambda _: None)
    bn_got = cex.collect_funding(bn_client, "binance", "BTCUSDT", floor_h - 8 * h_ms, floor_h, now_ms=observed)
    assert len(bn_got.rows) == 1
    assert float(bn_got.rows["funding_rate"].iloc[0]) == pytest.approx(0.0003)


def test_c01_okx_dogs_1token_and_kilo_live_mid_scaling() -> None:
    assert "DOGS" not in cex.OKX_DEFAULT_HL_KILO_BASES
    assert cex.okx_price_scale("DOGS-USDT-SWAP") == 1.0
    assert cex.okx_price_scale("DOGS-USDT-SWAP", hl_coin="DOGS") == 1.0
    assert cex.okx_price_scale("CAT-USDT-SWAP", hl_coin="kCAT") == 1_000.0

    okx_mock = SimpleNamespace(
        get=lambda _p, _q: {
            "code": "0",
            "data": [
                {"instId": "DOGS-USDT-SWAP", "bidPx": "0.0005", "askPx": "0.0005"},
                {"instId": "CAT-USDT-SWAP", "bidPx": "0.00002", "askPx": "0.00002"},
            ],
        }
    )
    mids = cex.fetch_live_mid_prices(okx_mock, "okx", {"DOGS": "DOGS-USDT-SWAP", "kCAT": "CAT-USDT-SWAP"})
    assert mids["DOGS-USDT-SWAP"] == pytest.approx(0.0005)
    assert mids["CAT-USDT-SWAP"] == pytest.approx(0.02)


def test_c02_attribution_excludes_fresh_resting_and_orphan_unwinds_and_counts_rejected_alo(tmp_path: Path) -> None:
    now_ms = 1_795_882_936_000  # 16:22 UTC
    exec_ts = now_ms - 10 * 60_000  # 16:12 UTC (10m earlier -> within 1h resting grace)
    old_ts = now_ms - 5 * 3_600_000  # 5h earlier
    audit = tmp_path / "hl_testnet_audit.jsonl"
    records = [
        {
            "ts_ms": old_ts,
            "mode": "testnet_live",
            "status": "ok",
            "orders": [
                {
                    "order": {"coin": "BTC", "tif": "Alo", "notional_usd": 100.0},
                    "response": {"response": {"data": {"statuses": [{"filled": {"oid": 1}}]}}},
                },
                {
                    "order": {"coin": "ETH", "tif": "Alo", "notional_usd": 100.0},
                    "response": {"response": {"data": {"statuses": [{"error": "Post only rejected"}]}}},
                },
            ],
        },
        {
            "ts_ms": old_ts + 60_000,
            "mode": "testnet_live",
            "status": "kill_switch_triggered",
            "derisk_mode": "orphan_unwind_only",
            "orders": [
                {
                    "order": {"coin": "WLFI", "tif": "Alo", "reduce_only": True, "notional_usd": 50.0},
                    "response": {"response": {"data": {"statuses": [{"resting": {"oid": 2}}]}}},
                }
            ],
        },
        {
            "ts_ms": exec_ts,
            "mode": "testnet_live",
            "status": "ok",
            "orders": [
                {
                    "order": {"coin": "SOL", "tif": "Alo", "notional_usd": 100.0},
                    "response": {"response": {"data": {"statuses": [{"resting": {"oid": 3}}]}}},
                }
            ],
        },
    ]
    audit.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    snap = {
        "account_address": "0xTEST",
        "observed_at_ms": now_ms,
        "fills": [
            {"coin": "BTC", "px": "50000", "sz": "0.002", "side": "B", "oid": 1, "crossed": False, "fee": "0.015", "builderFee": "0.005", "closedPnl": "0.0", "time": old_ts + 1000}
        ],
        "funding": [],
        "clearinghouse": {"marginSummary": {"accountValue": "1000.0"}, "assetPositions": []},
        "spot": {"balances": []},
        "open_orders": [{"coin": "SOL", "oid": 3}],
        "all_mids": {"BTC": 50000.0, "SOL": 100.0},
    }
    res = pta.compute_post_trade_attribution(snap, audit_log_path=audit)
    # oid=1 filled ($100/$100 = 1.0), ETH rejected ALO (+1 in denom), oid=2 orphan_unwind_only excluded, oid=3 fresh resting excluded -> 1 / 2 = 50.0%
    assert res.real_alo_fill_rate_pct == pytest.approx(50.0)
    # The API's ``fee`` is the total, builderFee (0.005) included.
    assert res.fees_usd == pytest.approx(-0.015)


def test_c03_h11_micro_execution_unindexed_fill_unwind_and_one_time_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vclock = [micro.time.monotonic()]
    monkeypatch.setattr(micro.time, "monotonic", lambda: vclock[0])
    monkeypatch.setattr(micro.time, "sleep", lambda s: vclock.__setitem__(0, vclock[0] + max(0.0, float(s))))
    root = Path(__file__).resolve().parents[1]
    cfg = micro.build_contract(root / "config/cross_usdc_micro_execution.yml", run_id="goal-wave1-micro")

    class _LaggingBybit:
        def __init__(self) -> None:
            self.pos_qty = Decimal("0")
            self.unwound_qty = Decimal("0")

        def query_api(self):
            return {"result": {"permissions": ["ContractTrade"]}}

        def wallet(self):
            return {"result": {"list": [{"coin": [{"coin": "USDC", "availableToWithdraw": "500"}]}]}}

        def account_info(self):
            return {"result": {"marginMode": "REGULAR_MARGIN"}}

        def fee_rate(self, symbol):
            return {"result": {"list": [{"takerFeeRate": "0.00055"}]}}

        def positions(self, symbol):
            return [{"size": str(self.pos_qty), "side": "Sell", "positionIdx": 0, "leverage": "2"}] if self.pos_qty > 0 else []

        def set_leverage(self, symbol, leverage):
            return {"retCode": 0}

        def instrument(self, symbol):
            return {
                "lotSizeFilter": {"qtyStep": "0.001", "minOrderQty": "0.001", "minNotionalValue": "5"},
                "priceFilter": {"tickSize": "0.1"},
                "leverageFilter": {"maxLeverage": "50"},
            }

        def book(self, symbol):
            return {"b": [["63760", "2"]], "a": [["63761", "2"]]}

        def create_ioc(self, *, symbol, side, quantity, price, client_id, reduce_only):
            if not reduce_only:
                # Entry fills on live exchange even though fills() lags and response omits cumExecQty!
                self.pos_qty += quantity
            else:
                self.unwound_qty += quantity
                self.pos_qty = max(Decimal("0"), self.pos_qty - quantity)
            return {"retCode": 0, "result": {"orderId": "by-1"}}

        def fills(self, **_kw):
            return []  # Simulate >2s indexer lag!

    class _RejectHL:
        api_url = micro.HYPERLIQUID
        api_wallet_address = "0xagent"

        def state(self):
            return {"withdrawable": "500", "assetPositions": []}

        def spot_state(self):
            return {"balances": []}

        def account_mode(self):
            return "disabled"

        def extra_agents(self):
            return [{"address": "0xagent", "validUntil": 0}]

        def user_fees(self):
            return {"userCrossRate": "0.00035"}

        def meta(self):
            return {"universe": [{"name": "BTC", "szDecimals": 5, "maxLeverage": 20}, {"name": "ETH", "szDecimals": 4, "maxLeverage": 20}]}

        def mark_prices(self):
            return {"BTC": "63755", "ETH": "2500"}

        def book(self, asset):
            px = "63755" if asset == "BTC" else "2500"
            return {"levels": [[{"px": px, "sz": "2"}], [{"px": px, "sz": "2"}]]}

        def set_leverage(self, *_a, **_kw):
            return {"status": "ok"}

        def create_ioc(self, **_kw):
            raise micro.MicroExecutionError("hyperliquid_ioc_cancelled")

        def fills(self, **_kw):
            return []

    class _MockBn:
        def account(self):
            return {"canTrade": True, "takerCommission": 10, "balances": [{"asset": "USDC", "free": "500", "locked": "0"}]}

        def bnb_burn_status(self):
            return {"spotBNBBurn": False}

        def instrument(self, symbol):
            return {
                "filters": [
                    {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                ]
            }

        def book(self, symbol):
            return {"bids": [["63766", "2"]], "asks": [["63767", "2"]]}

        def create_ioc(self, **_kw):
            return {"orderId": 1, "executedQty": "0"}

        def fills(self, **_kw):
            return []

    bybit = _LaggingBybit()
    runner = micro.MicroExecutionRunner(cfg, binance=_MockBn(), bybit=bybit, hyperliquid=_RejectHL())  # type: ignore[arg-type]
    pf = runner.preflight(assets=("BTC",))
    assert pf["status"] == "passed"
    # External subaccount activity opens 0.010 BTC short right before execute_asset snapshots pre_entry:
    bybit.pos_qty = Decimal("0.010")
    res = runner.execute_asset("BTC", confirmation="goal-wave1-micro")
    assert res["status"] == "failed_safe_unwind"
    # Unindexed Bybit entry WAS detected via live position delta vs pre_entry (0.010) and unwound, leaving pre-existing 0.010 intact!
    assert bybit.unwound_qty > Decimal("0")
    assert bybit.pos_qty == Decimal("0.010")
    # Reusing the same one-time confirmation for BTC must be blocked immediately!
    with pytest.raises(micro.PreflightBlocked, match="already_consumed"):
        runner.execute_asset("BTC", confirmation="goal-wave1-micro")


def test_c05_settlement_microstructure_no_phantom_compounding_or_future_leak() -> None:
    hour = 3_600_000
    minute = 60_000
    t0 = 1_795_800_000_000 - (1_795_800_000_000 % hour)
    candles = []
    # 3 settlements where price jumps 100 -> 110 at T0 and returns 110 -> 100 at T+5m (0.00 bps net round-trip!)
    for h in range(3):
        ts_h = t0 + (h + 1) * hour
        for m in range(-6, 6):
            ts = ts_h + m * minute
            if m == -5:
                o, c = 100.0, 100.0
            elif m == 0:
                o, c = 110.0, 105.0
            elif m == 4:
                o, c = 101.0, 100.0
            else:
                o, c = 100.0, 100.0
            candles.append({"t": ts, "o": str(o), "c": str(c)})
    # Only first 2 settlements exist in fundingHistory; 3rd must NOT leak live funding_hourly=0.01 (+100 bps)!
    hist = {t0 + hour: 0.0, t0 + 2 * hour: 0.0}
    row = lfa.compute_hourly_settlement_microstructure(
        candles,
        coin="VOL",
        mark_px=100.0,
        open_interest_usd=5_000_000.0,
        funding_hourly=0.01,
        round_trip_maker_bps=0.0,
        funding_history=hist,
    )
    assert row is not None
    assert row.settlements_measured == 2
    assert row.net_capture_5m_bps == pytest.approx(0.0, abs=1e-4)


def test_h06_h07_margin_audit_short_hl_and_perold_microstructure_no_double_count() -> None:
    idx = pd.RangeIndex(10)
    # +5% hourly rally on HL hurts a cross-venue short-HL position (w > 0)
    ret_up = pd.DataFrame({"BTC": np.full(10, 0.05)}, index=idx)
    w_pos = pd.DataFrame({"BTC": np.full(10, 0.5)}, index=idx)
    mb = es.margin_buffer_audit(ret_up, w_pos, leverages=(1.0,), cross_venue_short_hl=True)
    assert mb[0]["worst_24h_single_leg_pct"] < -20.0

    # Fair martingale 100 -> 99 (fill) vs 100 -> 101 (nofill) with 0 spread and 0 fees -> -50 bps, NOT -100 bps!
    l2_rows = []
    tr_rows = []
    for k, target_px in enumerate((99.0, 101.0)):
        base_t = 1_000_000 + k * 200_000
        l2_rows.append(
            {
                "recv_ms": base_t,
                "book_time_ms": base_t,
                "coin": "M",
                "best_bid": 100.0,
                "best_ask": 100.0,
                "mid_px": 100.0,
                "spread_bps": 0.0,
                "bid_sz1": 10.0,
                "ask_sz1": 10.0,
                "bid_usd1": 1000.0,
                "ask_usd1": 1000.0,
                "bid_usd5": 1000.0,
                "ask_usd5": 1000.0,
                "imbalance1": 0.0,
                "imbalance5": 0.0,
                "source": "bbo",
            }
        )
        for dt in (1_000, 35_000, 70_000):
            l2_rows.append({**l2_rows[-1], "recv_ms": base_t + dt, "book_time_ms": base_t + dt, "best_bid": target_px, "best_ask": target_px, "mid_px": target_px})
        tr_rows.append(
            {
                "recv_ms": base_t + 1_000,
                "trade_time_ms": base_t + 1_000,
                "coin": "M",
                "side": "sell" if target_px < 100.0 else "buy",
                "px": target_px,
                "sz": 10.0,
                "notional_usd": target_px * 10.0,
                "tid": k + 1,
            }
        )
    l2_rows.append({**l2_rows[-1], "recv_ms": 1_390_000, "book_time_ms": 1_390_000})
    rep = ms.simulate_passive_alo_coin(
        pd.DataFrame(l2_rows),
        pd.DataFrame(tr_rows),
        order_usd=100.0,
        timeout_sec=30.0,
        sample_interval_sec=200.0,
        hl_maker_fee_bps=0.0,
        hl_taker_fee_bps=0.0,
    )
    assert rep is not None
    assert rep.alo_fill_rate == pytest.approx(0.5)
    assert rep.maker_eff_cost_bps == pytest.approx(-50.0, abs=1.0)


def test_h10_m05_m12_testnet_executor_and_risk_edge_cases() -> None:
    # round_hl_price refuses to silently return 0.0 on tiny buy prices
    with pytest.raises(ValueError, match="rounds to 0"):
        ex.round_hl_price(1e-8, sz_decimals=4, side="buy")

    # 1-coin neutralize_target_weights offsets fixed_net_weight instead of ignoring it
    assert ex.neutralize_target_weights({"BTC": 0.20}, max_gross=0.50, fixed_net_weight=0.12) == {"BTC": -0.12}

    # Full close of $15 position with max_child_usd=$8 collapses to 1 slice instead of two <$10 rejected slices
    slices = ex._emit_sliced_alo_leg(
        "SOL",
        "sell",
        0.15,
        100.0,
        sz_decimals=2,
        reduce_only=True,
        is_full_close=True,
        max_child_usd=8.0,
        min_order_usd=10.0,
    )
    assert len(slices) == 1
    assert slices[0].sz == pytest.approx(0.15)

    # Empty statuses in exchange response is NOT counted as succeeded
    assert ex._order_record_succeeded({"response": {"status": "ok", "response": {"data": {"statuses": []}}}}) is False

    # Tiny $10 resting order on $5,000 orphan does NOT suppress unmanaged_orphan_positions
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"WLFI": 50_000.0},
        open_orders=[{"coin": "WLFI", "side": "A", "sz": "100.0", "reduceOnly": True}],  # 0.2% of position!
        observed_at_ms=1_795_800_000_000,
        position_notional_usd={"WLFI": 5_000.0},
    )
    snap = risk.build_risk_snapshot(
        acct,
        high_water_mark_usd=10_000.0,
        asset_ctxs={"WLFI": risk.AssetCtx(mark_px=0.10, oracle_px=0.10, funding_apr_pct=0.0)},
        book_sides={"WLFI": "empty"},
    )
    assert snap["unmanaged_orphan_positions"] == 1


def test_h13_best_cex_hysteresis_price_parity_and_portfolio_turnover() -> None:
    # Price parity mismatch (> 0.15 log ratio, e.g. 1000x scale mismatch) rejected by train_liquidity_stats
    idx = pd.Index([i * fa.HOUR_MS for i in range(60)], name="hour_ms")
    bad_panel = pd.DataFrame(
        {
            "hl_close": np.full(60, 0.01),
            "cex_close": np.full(60, 10.0),  # 1000x mismatch!
            "hl_notional_usd": np.full(60, 10_000_000.0),
            "cex_notional_usd": np.full(60, 10_000_000.0),
        },
        index=idx,
    )
    liq = us.train_liquidity_stats("SHIB", bad_panel, split_hour_ms=48 * fa.HOUR_MS, expected_train_hours=48)
    assert not liq.eligible
    assert "price_parity_mismatch" in liq.reject_reason

    # fa.portfolio preserves simultaneous opposing flips (+1 -> -1 and -1 -> +1) in turnover
    s1 = pd.DataFrame({"funding_pnl": [0.0, 0.0], "basis_pnl": [0.0, 0.0], "cost_pnl": [0.0, 0.0], "ret": [0.0, 0.0], "position": [1.0, -1.0]}, index=idx[:2])
    s2 = pd.DataFrame({"funding_pnl": [0.0, 0.0], "basis_pnl": [0.0, 0.0], "cost_pnl": [0.0, 0.0], "ret": [0.0, 0.0], "position": [-1.0, 1.0]}, index=idx[:2])
    port = fa.portfolio({"A": s1, "B": s2})
    assert fa.metrics(port)["position_changes"] == pytest.approx(3.0)

    # best_cex hysteresis suppresses 0.5% APR spread wobble (< 2% switch hysteresis)
    n_h = 400
    hours = np.arange(n_h, dtype="int64") * fa.HOUR_MS
    by_rate = np.full(n_h, 0.0)
    bn_rate = np.where(np.arange(n_h) % 2 == 0, -0.0000005, 0.0000005)  # tiny +/-0.4% APR wobble around Bybit
    df = pd.DataFrame(
        {
            "hour_ms": hours,
            "coin": "BTC",
            "hl_close": 50000.0,
            "hl_notional_usd": 10_000_000.0,
            "hl_fund_next": 0.00005,
            "hl_rate_h": 0.00005,
            "bybit_close": 50000.0,
            "bybit_notional_usd": 10_000_000.0,
            "bybit_fund_next": 0.0,
            "bybit_rate_h": by_rate,
            "binance_close": 50000.0,
            "binance_notional_usd": 10_000_000.0,
            "binance_fund_next": 0.0,
            "binance_rate_h": bn_rate,
        }
    )
    mkt = af.build_wide_market(df)
    w_df, vc_df = af.build_funding_carry_weights(mkt, {"lookback_h": 4, "entry_apr": 0.10, "exit_apr": 0.05, "mode": "best_cex"})
    assert vc_df is not None
    active_venues = vc_df.loc[w_df["BTC"] != 0, "BTC"].tolist()
    assert len(set(active_venues)) == 1  # zero venue flip-flopping on sub-2% APR noise!
    assert pt.apply_alo_fill_rate_throttle([], 50.0) == []

