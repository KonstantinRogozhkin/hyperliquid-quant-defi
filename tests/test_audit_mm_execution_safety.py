"""Regression tests for audit security/safety/execution fixes (Subagent 1D)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex
from hl_quant import metrics as hl_metrics
from hl_quant import mm_testnet_ledger as mtl
from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.data.market_data_bus import MarketDataBus, MarketDataDaemon
from hl_quant.diagnostics.telemetry.risk_stress import build_risk_stress_payload
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
from hl_quant.execution.core import _ensure_testnet_pinned
from hl_quant.risk.precision import _step_order_passive_one_tick
from hl_quant.storage.order_ledger import OrderEventType, OrderLedger
from scripts.analytics import run_hl_mm_testnet as testnet_cli

SUB = "0x1111111111111111111111111111111111111111"
MASTER = "0xAbCdEf0123456789aBcDeF0123456789AbCdEf01"
TEST_KEY = "0x" + "11" * 32


# --------------------------------------------------------------------------- 1. Circuit breaker + MM metrics


def test_mm_runner_refuses_when_global_circuit_breaker_tripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mm_dir = tmp_path / "hl_mm_testnet_live"
    mm_dir.mkdir(parents=True)
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", TEST_KEY)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", MASTER)
    monkeypatch.setenv("HL_MM_TESTNET_SUBACCOUNT", SUB)
    monkeypatch.setattr(testnet_cli, "_load_dotenv", lambda *_a, **_k: None)
    (tmp_path / "circuit_breaker.json").write_text(
        json.dumps(
            {
                "tripped": True,
                "severity": "halted",
                "manual_ack_required": True,
                "reasons": [{"source": "testnet_risk", "code": "drawdown_kill_switch", "detail": "dd=12%"}],
            }
        ),
        encoding="utf-8",
    )
    built: list[Any] = []
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *a, **k: built.append((a, k)))
    res = CliRunner().invoke(
        testnet_cli.app,
        ["--coins", "BTC", "--execute-testnet", "--no-live-ledger", "--output-dir", str(mm_dir)],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output.strip().splitlines()[-1])
    assert payload["status"] == "halted"
    assert "circuit_breaker:drawdown_kill_switch" in payload["halt_reason"]
    assert built == []


def test_mm_live_metrics_only_emit_when_ledger_exists(tmp_path: Path) -> None:
    text_empty = hl_metrics.render_prometheus_metrics({}, data_root=tmp_path)
    assert "hl_mm_testnet_live_halted" not in text_empty
    assert "hl_mm_testnet_live_open_positions" not in text_empty

    live_dir = tmp_path / "hl_mm_testnet_live"
    live_dir.mkdir(parents=True)
    (live_dir / "ledger.json").write_text(
        json.dumps({"halted": True, "open_positions_count": 3}),
        encoding="utf-8",
    )
    text_present = hl_metrics.render_prometheus_metrics({}, data_root=tmp_path)
    assert "hl_mm_testnet_live_halted 1" in text_present
    assert "hl_mm_testnet_live_open_positions 3" in text_present


def test_surveillance_meta_code_version_uses_hl_build_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "deadbeef1234")
    monkeypatch.delenv("APP_GIT_SHA", raising=False)
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
        observed_at_ms=1_795_000_000_000,
    )
    meta = {"BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=20, only_isolated=False)}
    bbo = {"BTC": (99_990.0, 100_010.0, 1_795_000_000_000)}
    summary = ex.execute_rebalance_cycle(
        acct, {"BTC": 0.0}, meta, bbo, ex.DryRunAdapter(), high_water_mark_usd=10_000.0, now_ms=1_795_000_000_000
    )
    assert summary["surveillance_meta"]["code_version"] == "deadbeef1234"


# --------------------------------------------------------------------------- 2. mm_testnet_ledger


def test_mm_ledger_is_halted_fails_closed_on_corrupt_or_non_bool(tmp_path: Path) -> None:
    assert mtl.is_halted(tmp_path) == (False, "")

    ledger_path = tmp_path / mtl.LEDGER_FILE
    ledger_path.write_text("{corrupt", encoding="utf-8")
    assert mtl.is_halted(tmp_path) == (True, "corrupt_mm_ledger_state")

    ledger_path.write_text(json.dumps({"halted": "false"}), encoding="utf-8")
    assert mtl.is_halted(tmp_path) == (True, "corrupt_mm_ledger_state")

    ledger_path.write_text(json.dumps({"halted": False, "halt_reason": ""}), encoding="utf-8")
    assert mtl.is_halted(tmp_path) == (False, "")


def test_mm_ledger_unified_account_avoids_double_counting() -> None:
    perp = {"marginSummary": {"accountValue": "1000.0"}, "assetPositions": []}
    spot = {"balances": [{"coin": "USDC", "total": "1000.0"}]}
    assert mtl.account_equity_usd(perp, spot) == pytest.approx(2000.0)
    assert mtl.account_equity_usd(perp, spot, user_abstraction="unifiedAccount") == pytest.approx(1000.0)
    assert mtl.account_equity_usd(perp, spot, account_mode="portfolioMargin") == pytest.approx(1000.0)


# --------------------------------------------------------------------------- 3. _ensure_testnet_pinned


def test_ensure_testnet_pinned_fails_closed_on_missing_api_url_and_nested_inner() -> None:
    class _MissingUrl:
        mode = "testnet_live"

    with pytest.raises(ValueError, match="hard-pinned"):
        _ensure_testnet_pinned(_MissingUrl(), label="test")

    class _BadInner:
        api_url = "https://api.hyperliquid.xyz"

    class _Wrapper:
        api_url = ex.TESTNET_API_URL
        _inner = _BadInner()

    with pytest.raises(ValueError, match="hard-pinned"):
        _ensure_testnet_pinned(_Wrapper(), label="test")


# --------------------------------------------------------------------------- 4. hl_circuit_breaker


def test_circuit_breaker_corrupt_drawdown_and_preserves_latch_reasons(tmp_path: Path) -> None:
    t0 = 1_795_800_000_000
    risk_dir = tmp_path / "hl_testnet_risk"
    risk_dir.mkdir(parents=True)
    (risk_dir / "latest.json").write_text(json.dumps({"drawdown_pct": "not_a_number"}), encoding="utf-8")
    st1 = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert st1["severity"] == "halted"
    assert st1["manual_ack_required"] is True
    assert any(r["code"] == "corrupt_drawdown_pct" for r in st1["reasons"])

    # Now set clean drawdown but concurrent mark_oracle_divergence (degraded): prior halt latch reason must remain.
    cb.clear_circuit_breaker(tmp_path, now_ms=t0 + 1_000)
    (risk_dir / "latest.json").write_text(
        json.dumps({"drawdown_pct": 12.0, "kill_switch_drawdown_pct": 10.0}), encoding="utf-8"
    )
    st_halt = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 2_000)
    assert any(r["code"] == "drawdown_kill_switch" for r in st_halt["reasons"])

    (risk_dir / "latest.json").write_text(
        json.dumps({"drawdown_pct": 1.0, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 6.0}),
        encoding="utf-8",
    )
    st_merged = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 3_000)
    assert st_merged["severity"] == "halted"
    codes = {r["code"] for r in st_merged["reasons"]}
    assert "drawdown_kill_switch" in codes
    assert "mark_oracle_divergence" in codes


# --------------------------------------------------------------------------- 5. MM quoting, precision, WS halt


def test_mm_unloading_tightening_uses_actual_inventory_not_funding_shifted_q_lots() -> None:
    book = L2BookSnapshot(
        coin="ETH",
        observed_ms=1_795_000_000_000,
        best_bid=2998.0,
        best_ask=3002.0,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=3000.0,
        microprice=3000.0,
        book_spread_bps=13.33,
    )
    spec = ex.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)
    params = ASParams(
        base_order_usd=30.0,
        max_inventory_usd=100.0,
        min_half_spread_bps=3.0,
        funding_target_inventory_share=0.5,
        funding_target_inventory_min_apr_pct=10.0,
        tighten_unloading_quote_on_inventory=True,
    )
    # Zero actual inventory with huge positive funding shifts target_inv_usd < 0 -> q_lots > 0.5,
    # but actual inventory is 0 so ask MUST NOT be tightened down to unload_cap.
    dec = compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=params,
        funding_rate_1h_bps=2.0,
        toxicity_mult=2.0,
    )
    assert dec.ask_px is not None and dec.bid_px is not None
    ask_half_bps = (dec.ask_px - book.mid_px) / book.mid_px * 1e4
    assert ask_half_bps > 3.0


def test_step_order_passive_one_tick_at_btc_100k_boundary() -> None:
    spec = ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40)
    buy_ord = ex.PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.001, notional_usd=100.0, tif="Alo")
    stepped = _step_order_passive_one_tick(buy_ord, spec)
    assert stepped is not None
    assert stepped.limit_px == pytest.approx(99_999.0)


def test_mm_ws_halt_bypasses_can_act_and_cancels_fast(tmp_path: Path) -> None:
    cancel_calls: list[tuple[list[dict[str, Any]], bool]] = []

    class _CancelSpy:
        def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            return {"mode": "testnet_live", "order": order.to_dict(), "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 77}}]}}}}

        def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
            return [
                {
                    "mode": "testnet_live",
                    "order": o.to_dict(),
                    "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 77 + i}}]}}},
                }
                for i, o in enumerate(orders)
            ]

        def cancel_all_open_orders(self, orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            cancel_calls.append((list(orders), bool(fast)))
            return [
                {
                    "mode": "testnet_live",
                    "fast": bool(fast),
                    "requests": [{"coin": o["coin"], "oid": o["oid"]} for o in orders],
                    "response": {"status": "ok", "response": {"data": {"statuses": ["success"] * len(orders)}}},
                }
            ]

    meta_resp = (
        {"universe": [{"name": "BTC", "szDecimals": 5, "maxLeverage": 40, "onlyIsolated": False}]},
        [{"funding": "0.0"}],
    )

    class _FakeHttp:
        def post(self, _url: str, json: dict[str, Any]) -> Any:
            t = json["type"]
            body: Any = []
            if t == "meta":
                body = meta_resp[0]
            elif t == "metaAndAssetCtxs":
                body = list(meta_resp)
            elif t == "userAbstraction":
                body = "standard"
            elif t == "clearinghouseState":
                body = {"marginSummary": {"accountValue": "1000"}, "assetPositions": []}
            elif t == "openOrders":
                body = []
            elif t == "userFills":
                body = []
            return type("_R", (), {"status_code": 200, "json": lambda self=None, b=body: b, "raise_for_status": lambda self=None: None})()

        def close(self) -> None:
            pass

    msgs = [
        {"channel": "bbo", "data": {"coin": "BTC", "time": 1_000, "bbo": [{"px": "99990", "sz": "1"}, {"px": "100010", "sz": "1"}]}},
        {"channel": "bbo", "data": {"coin": "BTC", "time": 2_000, "bbo": [{"px": "99000", "sz": "1"}, {"px": "101000", "sz": "1"}]}},
    ]
    params = ASParams(max_book_spread_bps=20.0, min_book_spread_bps=1.0, base_order_usd=30.0, max_inventory_usd=100.0)
    asyncio.run(
        mm.run_multi_coin_mm_ws_session(
            ["BTC"],
            adapter=_CancelSpy(),  # type: ignore[arg-type]
            account_address=SUB,
            execute_live=True,
            min_action_interval_ms=60_000,
            enable_lead_lag=False,
            enable_dead_man_switch=False,
            params=params,
            client=_FakeHttp(),  # type: ignore[arg-type]
            ws_messages=msgs,
        )
    )
    assert cancel_calls
    assert cancel_calls[0][1] is True


# --------------------------------------------------------------------------- 6. modify_bulk_alo_orders & auto_cloid


def test_sdk_modify_bulk_alo_attaches_cloid_and_validates_tif() -> None:
    captured: list[Any] = []
    sdk = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk._exchange = type(
        "_Ex",
        (),
        {
            "base_url": ex.TESTNET_API_URL,
            "bulk_modify_orders_new": lambda _self, reqs: (captured.extend(reqs) or {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 99}}]}}}),
        },
    )()
    bad = ex.PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.001, notional_usd=100.0, tif="Ioc")
    with pytest.raises(ValueError, match="pure ALO"):
        sdk.modify_bulk_alo_orders([(1, bad)])

    cid = "0x" + "ab" * 16
    good = ex.PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.001, notional_usd=100.0, tif="Alo", cloid=cid)
    sdk.modify_bulk_alo_orders([(1, good)])
    assert len(captured) == 1
    assert "cloid" in captured[0]["order"]


def test_venue_adapter_modify_only_cancels_old_oid_when_confirmed_and_boot_ms_cloid(tmp_path: Path) -> None:
    class _Inner:
        api_url = ex.TESTNET_API_URL
        is_agent_wallet = True
        _exchange = type("_E", (), {"base_url": ex.TESTNET_API_URL})()

        def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            return {"mode": "testnet_live", "order": order.to_dict(), "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 10}}]}}}}

        def modify_bulk_alo_orders(self, mods: list[tuple[int, ex.PlannedOrder]]) -> list[dict[str, Any]]:
            return [{"mode": "testnet_live", "prev_oid": oid, "order": o.to_dict(), "response": {"status": "ok", "response": {"data": {"statuses": [{"error": "reject"}]}}}} for oid, o in mods]

    with OrderLedger(tmp_path / "ledger.sqlite3") as ledger:
        ad1 = TestnetExecutorVenueAdapter(_Inner(), ledger=ledger, strategy_id="s")
        ord1 = ex.PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.001, notional_usd=100.0, tif="Alo")
        ad1.place_alo_order(ord1)
        assert 10 in ad1._oid_index
        ad1.modify_bulk_alo_orders([(10, ex.PlannedOrder(coin="BTC", side="buy", limit_px=99_999.0, sz=0.001, notional_usd=99.99, tif="Alo"))])
        assert 10 in ad1._oid_index  # rejected modify must NOT pop old_oid

        with patch("hl_quant.execution.adapters.hl_testnet.time.time", return_value=2_000_000.0):
            ad2 = TestnetExecutorVenueAdapter(_Inner(), ledger=ledger, strategy_id="s")
        with patch("hl_quant.execution.adapters.hl_testnet.time.time", return_value=2_000_001.0):
            ad3 = TestnetExecutorVenueAdapter(_Inner(), ledger=ledger, strategy_id="s")
        assert ad2._ensure_order_cloid(ord1).cloid != ad3._ensure_order_cloid(ord1).cloid


# --------------------------------------------------------------------------- 7. OrderLedger


def test_order_ledger_failed_rollover_reopens_and_reconcile_unpriced_drift(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite3"
    with OrderLedger(db, max_db_bytes=0) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid="0x" + "01" * 16,
            venue="testnet_live",
            strategy_id="s",
            coin="MYSTERY",
            side="buy",
            tif="Alo",
            limit_px=None,
            order_sz=2.0,
        )
        rep = ledger.reconcile_on_boot(
            venue="testnet_live",
            exchange_open_orders=[],
            exchange_positions={"MYSTERY": 2.0},
            mark_prices={},
        )
        assert not rep.ok
        assert any(b.startswith("boot_position_drift_unpriced:MYSTERY:") for b in rep.breaches)

        with patch("hl_quant.storage.order_ledger.compact_and_rollover_db", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                ledger.rotate_if_oversized(max_db_bytes=1)
        # The caller's connection may be closed by now: the ledger opens the file again and goes on.
        assert ledger._require_conn().execute("SELECT count(*) FROM order_events").fetchone()[0] >= 1


def test_order_ledger_nested_shared_to_exclusive_lock_upgrade(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite3"
    with OrderLedger(db, max_db_bytes=0) as ledger:
        with ledger._file_lock(shared=True):
            assert ledger._lock_exclusive is False
            with ledger._file_lock(shared=False):
                assert ledger._lock_exclusive is True
            assert ledger._lock_exclusive is True
        assert ledger._lock_exclusive is False


def test_mm_ledger_update_queries_user_abstraction_unified(tmp_path: Path) -> None:
    def _post(body: dict[str, Any]) -> Any:
        t = body["type"]
        if t == "clearinghouseState":
            return {"marginSummary": {"accountValue": "500.0"}, "assetPositions": []}
        if t == "userAbstraction":
            return "unifiedAccount"
        if t == "spotClearinghouseState":
            return {"balances": [{"coin": "USDC", "total": "500.0"}]}
        if t == "userNonFundingLedgerUpdates":
            return [{"delta": {"type": "subAccountTransfer", "usdc": "500.0", "user": MASTER.lower(), "destination": SUB}}]
        if t == "userFillsByTime":
            return []
        raise AssertionError(t)

    doc = mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=1_797_000_000_000, post=_post)
    assert doc["equity_usd"] == pytest.approx(500.0)
    assert doc["pnl_usd"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- 8. MarketDataBus


def test_market_data_bus_allmids_does_not_overwrite_oracle_and_drop_cleans_all() -> None:
    bus = MarketDataBus()
    assert bus.ingest_ws_message(
        {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {"oraclePx": "100000", "funding": "0.0001"}}},
        now_ms=1000,
    )
    assert bus.ingest_ws_message({"channel": "allMids", "data": {"mids": {"BTC": "100500", "ETH": "3000"}}}, now_ms=1001)
    assert bus._oracle["BTC"] == pytest.approx(100_000.0)
    assert bus._mids["BTC"] == pytest.approx(100_500.0)
    snap = bus.snapshot(now_ms=1002)
    assert snap.oracle_by_coin["BTC"] == pytest.approx(100_000.0)
    assert snap.oracle_by_coin["ETH"] == pytest.approx(3000.0)

    bus.ingest_ws_message({"channel": "trades", "data": [{"coin": "BTC", "side": "B", "px": "100000", "sz": "1", "time": 1000, "tid": 1}]}, now_ms=1003)
    bus.drop_coin_book("BTC")
    assert "BTC" not in bus._trades
    assert "BTC" not in bus._funding
    assert "BTC" not in bus._mids


def test_market_data_daemon_reconnects_on_silence(tmp_path: Path) -> None:
    from hl_quant.data.market_data_bus import SharedMarketSnapshotStore

    store = SharedMarketSnapshotStore(tmp_path / "snap.json")
    bus = MarketDataBus(snapshot_store=store)
    connections = 0

    class _SilentWs:
        async def send(self, _msg: str) -> None:
            pass

        async def recv(self) -> str:
            await asyncio.sleep(5.0)
            return "{}"

    @asynccontextmanager
    async def _connect(*_a: Any, **_k: Any):
        nonlocal connections
        connections += 1
        yield _SilentWs()

    daemon = MarketDataDaemon(
        bus,
        ["BTC"],
        ws_connect_fn=_connect,
        flush_interval_sec=0.05,
        reconnect_base_sec=0.02,
        max_silent_sec=0.08,
    )
    asyncio.run(daemon.run(duration_sec=0.35))
    assert connections >= 2
    assert bus.reconnect_count >= 1
    assert (tmp_path / "snap.json").is_file()


# --------------------------------------------------------------------------- 9. post_trade_attribution


def test_post_trade_attribution_strictly_causal_beta_and_anchor() -> None:
    # Fill at 100_000 ms; only future candle exists at 120_000 ms -> benchmark return must be None (no look-ahead).
    series_future_only = [(120_000, 100.0), (180_000, 101.0)]
    assert pta._lookup_benchmark_return_bps(series_future_only, 100_000, 60_000) is None

    # Sparse data default beta 0.0 for non-crypto HIP-3
    assert pta._estimate_coin_btc_beta([(1_000, 100.0)], [(1_000, 50_000.0)], default_beta=0.0) == 0.0

    # Future spike beyond max_ts_ms must not affect causal beta
    btc = [(i * 60_000, 100.0 * (1.0 + 0.001 * i)) for i in range(10)]
    coin_same = [(i * 60_000, 100.0 * (1.0 + 0.001 * i)) for i in range(10)]
    # Add wildly negative correlated future points after 9*60_000
    btc_ext = btc + [(10 * 60_000, 120.0), (11 * 60_000, 90.0)]
    coin_ext = coin_same + [(10 * 60_000, 80.0), (11 * 60_000, 130.0)]
    b_causal = pta._estimate_coin_btc_beta(coin_ext, btc_ext, max_ts_ms=9 * 60_000)
    b_ref = pta._estimate_coin_btc_beta(coin_same, btc)
    assert b_causal == pytest.approx(b_ref)


# --------------------------------------------------------------------------- 10. risk_stress


def test_risk_stress_stat_arb_uses_notional_a_and_b_and_leverage_fallback(tmp_path: Path) -> None:
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "sleeve_allocations_usd": {"stat_arb_paper": 50_000.0},
            }
        ),
        encoding="utf-8",
    )
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "positions": {"ETH-SOL": {"pair": "ETH-SOL", "notional_a_usd": 12_000.0, "notional_b_usd": 13_000.0}},
            }
        ),
        encoding="utf-8",
    )
    res = build_risk_stress_payload(tmp_path)
    sc = next(s for s in res["scenarios"] if s["scenario"] == "xsec_statarb_dispersion_shock")
    assert sc["portfolio_pnl_usd"] < 0.0

    # Fallback to gross_leverage * equity_usd when positions carry no notional fields
    (sa_dir / "state.json").write_text(
        json.dumps({"equity_usd": 50_000.0, "gross_leverage": 1.5, "positions": {}}),
        encoding="utf-8",
    )
    res2 = build_risk_stress_payload(tmp_path)
    sc2 = next(s for s in res2["scenarios"] if s["scenario"] == "xsec_statarb_dispersion_shock")
    assert sc2["portfolio_pnl_usd"] < 0.0
