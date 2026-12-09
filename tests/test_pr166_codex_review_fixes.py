"""Regression tests for all 6 PR #166 Codex review findings (4 P1 + 2 P2)."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import pytest

import scripts.analytics.run_hl_testnet_executor as exec_cli
import scripts.analytics.run_hl_unified_portfolio_tick as up_cli
import scripts.ops.run_hl_low_latency_runner as ll_cli
from hl_quant.apps.inprocess_worker import worker_watchdog_fast
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import (
    BookSnapshot,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.domain.contracts import OrderEventType, generate_cloid
from hl_quant.execution_core import ExecutionCore, PaperL2QueueAdapter
from hl_quant.hl_mm_avellaneda_stoikov import ASParams
from hl_quant.hl_testnet_executor import AccountSnapshot, AssetSpec, RiskLimits, TESTNET_API_URL
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path


def _make_book(coin: str, mid: float, ts_ms: int, spread_bps: float = 4.0) -> BookSnapshot:
    half = mid * (spread_bps / 2e4)
    bb = round(mid - half, 4)
    ba = round(mid + half, 4)
    return BookSnapshot(
        coin=coin,
        best_bid=bb,
        best_ask=ba,
        bid_sz1=50.0,
        ask_sz1=50.0,
        bid_usd1=bb * 50.0,
        ask_usd1=ba * 50.0,
        top5_depth_usd=mid * 250.0,
        mid_px=mid,
        spread_bps=spread_bps,
        imbalance5=0.0,
        ts_ms=ts_ms,
    )


def _make_snap(
    coin: str,
    mid: float,
    ts_ms: int,
    seq: int,
    *,
    trades: list[dict[str, Any]] | None = None,
) -> MarketDataSnapshot:
    bk = _make_book(coin, mid, ts_ms)
    return MarketDataSnapshot(
        seq=seq,
        ts_ms=ts_ms,
        bbo_by_coin={coin: (bk.best_bid, bk.best_ask, ts_ms)},
        books_by_coin={coin: bk},
        recent_trades_by_coin={coin: list(trades)} if trades else {},
        oracle_by_coin={coin: mid},
        funding_by_coin={coin: 0.0},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )


# --------------------------------------------------------------------------- P1 #1: Testnet executor boot fills


def test_p1_testnet_executor_supplies_exchange_fills_before_boot_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resting ALO filled between runs must be reconciled via fetched fills (no false lost_in_flight/reduce-only)."""
    t0 = 1_796_700_000_000
    ledger_path = default_order_ledger_path(tmp_path)
    cloid = generate_cloid("hl_v21", "stat_arb", "ETH", "buy", "resting_1")
    with OrderLedger(ledger_path) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="ETH",
            side="buy",
            tif="Alo",
            limit_px=2500.0,
            order_sz=0.1,
            ts_ms=t0 - 10_000,
        )
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=777,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="ETH",
            side="buy",
            tif="Alo",
            limit_px=2500.0,
            order_sz=0.1,
            ts_ms=t0 - 9_500,
        )

    class _DummyTestnetAdapter(exec_cli.ex.HyperliquidTestnetSDKAdapter):  # type: ignore[misc]
        mode = "testnet_live"
        api_url = TESTNET_API_URL
        account_address = "0x1111111111111111111111111111111111111111"
        is_agent_wallet = True

        def __init__(self) -> None:
            self._exchange = type("_Ex", (), {"base_url": TESTNET_API_URL})()

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            return {"mode": "testnet_live", "order": order.to_dict(), "response": {"status": "ok"}}

        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self.place_alo_order(order)

        def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
            return [self.place_alo_order(o) for o in orders]

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, Any]]) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in modifications]

        def cancel_order(self, coin: str, oid: int) -> dict[str, Any]:
            return {"status": "ok"}

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in open_orders]

        def set_leverage(self, coin: str, leverage: int, *, is_cross: bool = False) -> dict[str, Any]:
            return {"status": "ok"}

    class _FakeResp:
        def __init__(self, data: Any) -> None:
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._data

    class _FakeInfoClient:
        def __init__(self) -> None:
            self.seen_types: list[str] = []

        def post(self, url: str, *, json: dict[str, Any], timeout: float | None = None) -> _FakeResp:
            assert url.startswith(TESTNET_API_URL)
            req_type = str(json.get("type") or "")
            self.seen_types.append(req_type)
            if req_type == "clearinghouseState":
                return _FakeResp(
                    {
                        "marginSummary": {"accountValue": "10000.0", "totalMarginUsed": "250.0"},
                        "withdrawable": "9750.0",
                        "assetPositions": [
                            {"position": {"coin": "ETH", "szi": "0.1", "positionValue": "250.0", "entryPx": "2500.0"}}
                        ],
                    }
                )
            if req_type == "userAbstraction":
                return _FakeResp("standard")
            if req_type == "spotClearinghouseState":
                return _FakeResp({"balances": []})
            if req_type == "frontendOpenOrders":
                return _FakeResp([])
            if req_type == "userFills":
                return _FakeResp(
                    [
                        {
                            "coin": "ETH",
                            "side": "B",
                            "sz": "0.1",
                            "px": "2500.0",
                            "oid": 777,
                            "cloid": cloid,
                            "tid": 99001,
                            "fee": "0.025",
                            "time": t0 - 5_000,
                        }
                    ]
                )
            raise AssertionError(f"Unexpected info call: {req_type}")

    fake_client = _FakeInfoClient()
    acct = exec_cli.ex.fetch_testnet_account(fake_client, "0x1111111111111111111111111111111111111111")  # type: ignore[arg-type]
    assert "userFills" in fake_client.seen_types
    assert acct.recent_fills is not None and len(acct.recent_fills) == 1
    acct = AccountSnapshot(
        equity_usd=acct.equity_usd,
        free_margin_usd=acct.free_margin_usd,
        positions_sz=acct.positions_sz,
        open_orders=acct.open_orders,
        observed_at_ms=t0,
        recent_fills=acct.recent_fills,
    )
    meta = {"ETH": AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)}
    bbo = {"ETH": (2499.5, 2500.5, t0)}
    limits = RiskLimits(max_gross_leverage=1.0, max_alt_coin_weight=0.5)

    res = exec_cli.run_executor_with_v2_core(
        account=acct,
        target_weights={"ETH": 0.025},
        meta=meta,
        bbo=bbo,
        adapter=_DummyTestnetAdapter(),  # type: ignore[arg-type]
        limits=limits,
        data_root=tmp_path,
        execute_testnet=True,
        strategy_id="stat_arb",
        now_ms=t0,
    )

    boot = res["execution_core"]["boot_reconciliation"]
    assert boot["ok"] is True
    assert boot["lost_in_flight"] == []
    assert cloid in boot["reconciled_filled"]
    assert boot["position_drifts"] == []


# --------------------------------------------------------------------------- P1 #2: Multi-handle OrderLedger rollover


def test_p1_order_ledger_second_handle_reconnects_after_rollover(tmp_path: Path) -> None:
    """Handle B sharing an OrderLedger DB must detect rollover inode replacement and write to the active DB."""
    db_path = tmp_path / "hl_order_ledger" / "order_ledger.sqlite3"
    t0 = 1_796_700_000_000

    h1 = OrderLedger(db_path, auto_checkpoint=False)
    h2 = OrderLedger(db_path, auto_checkpoint=False)
    try:
        for i in range(40):
            h1.append_event(
                OrderEventType.ORDER_SUBMITTED,
                cloid=generate_cloid("hl_v21", "s", "ETH", "buy", f"pre_{i}"),
                venue="paper_l2",
                strategy_id="s",
                coin="ETH",
                side="buy",
                limit_px=2500.0,
                order_sz=0.1,
                payload={"pad": "x" * 200},
                ts_ms=t0 + i,
            )

        # Handle 1 triggers atomic DB replacement via rollover
        arch = h1.rotate_if_oversized(max_db_bytes=1, max_archives=2, now_ms=t0 + 1_000)
        assert arch is not None and arch.exists()

        # Handle 2 appends AFTER Handle 1 replaced the file — must NOT write to the unlinked inode!
        post_cloid = generate_cloid("hl_v21", "s", "BTC", "buy", "post_rollover")
        h2.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=post_cloid,
            venue="paper_l2",
            strategy_id="s",
            coin="BTC",
            side="buy",
            limit_px=90_000.0,
            order_sz=0.01,
            ts_ms=t0 + 2_000,
        )
    finally:
        h2.close()
        h1.close()

    with OrderLedger(db_path, read_only=True) as fresh:
        open_cloids = {o.cloid for o in fresh.get_open_orders()}
        assert post_cloid in open_cloids


# --------------------------------------------------------------------------- P1 #3: Live Testnet inventory fail-closed


def test_p1_low_latency_runner_feeds_live_testnet_inventory_and_fails_closed(tmp_path: Path) -> None:
    """Live Testnet quote loop must read live inventory (not 0.0) and halt fail-closed when unavailable."""
    t0 = 1_796_700_000_000
    coin = "xyz:META"

    class _LiveAdapterStub:
        mode = "testnet_live"
        api_url = TESTNET_API_URL
        is_agent_wallet = True

        def __init__(self, positions: dict[str, float] | None, *, equity_usd: float = 10_000.0, free_margin_usd: float = 8_000.0) -> None:
            self._positions = positions
            self._equity_usd = equity_usd
            self._free_margin_usd = free_margin_usd
            self.submitted: list[Any] = []
            self.cancelled: list[tuple[str, int]] = []

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot | None:
            if self._positions is None:
                return None
            return AccountSnapshot(
                equity_usd=self._equity_usd,
                free_margin_usd=self._free_margin_usd,
                positions_sz=dict(self._positions),
                open_orders=[],
                observed_at_ms=int(ts_ms or t0),
            )

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            self.submitted.append(order)
            return {"mode": "testnet_live", "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 100}}]}}}}

        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self.place_alo_order(order)

        def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
            self.submitted.extend(orders)
            return [
                {"mode": "testnet_live", "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 100 + i}}]}}}}
                for i, _ in enumerate(orders)
            ]

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, Any]]) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in modifications]

        def cancel_order(self, coin_c: str, oid: int) -> dict[str, Any]:
            self.cancelled.append((coin_c, oid))
            return {"status": "ok"}

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in open_orders]

        def set_leverage(self, coin: str, leverage: int, *, is_cross: bool = False) -> dict[str, Any]:
            return {"status": "ok"}

    # Case A: live inventory is at max long cap -> bid must be suppressed/reduce-only skew, NOT treated as flat!
    adapter_ok = _LiveAdapterStub({coin: 50.0})
    core_ok = ExecutionCore(adapter=adapter_ok, strategy_id="mm_live_test")  # type: ignore[arg-type]
    runner_ok = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        execution_core=core_ok,
        mm_coins=[coin],
        as_params_by_coin={
            coin: ASParams(
                gamma=0.1,
                kappa=1.5,
                max_inventory_usd=1_000.0,
                base_order_usd=200.0,
                min_half_spread_bps=2.0,
            )
        },
    )
    snap = _make_snap(coin, 100.0, t0, seq=1)
    rep_ok = runner_ok.on_snapshot(snap, now_ms=t0)
    assert rep_ok.halted is False
    dec = runner_ok.last_decisions[coin]
    # 50.0 * $100 = $5,000 long >> $1,000 max_inventory_usd -> q_norm >= 1.0, bid blocked (reduce-only ask only)
    assert dec.q_norm >= 1.0
    assert dec.bid_px is None
    assert dec.ask_px is not None and dec.ask_reduce_only is True

    # Case B: live inventory fetch fails -> MUST fail closed and submit zero orders!
    adapter_fail = _LiveAdapterStub(None)
    core_fail = ExecutionCore(adapter=adapter_fail, strategy_id="mm_live_test")  # type: ignore[arg-type]
    runner_fail = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        execution_core=core_fail,
        mm_coins=[coin],
    )
    rep_fail = runner_fail.on_snapshot(snap, now_ms=t0)
    assert rep_fail.halted is True
    assert rep_fail.halt_reason == "live_inventory_unavailable"
    assert rep_fail.orders_submitted == 0
    assert adapter_fail.submitted == []


# --------------------------------------------------------------------------- P1 #4: Preserve flock coordination files


def test_p1_worker_watchdog_preserves_scheduler_lock_files(tmp_path: Path) -> None:
    """worker_watchdog_fast must NEVER unlink locks/*.lock files (avoids POSIX flock inode split-brain)."""
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir(parents=True)
    lock_file = locks_dir / "testnet_executor.lock"
    lock_file.write_text("pid=123\n", encoding="utf-8")
    old_mtime = time.time() - 7200.0
    os.utime(lock_file, (old_mtime, old_mtime))
    orig_ino = lock_file.stat().st_ino

    res = worker_watchdog_fast(tmp_path, stale_lock_age_s=3600.0)
    assert res["ok"] is True
    assert res["writable"] is True
    assert res["cleaned_locks"] == 0
    assert res["checked_locks"] == 1
    assert lock_file.exists()
    assert lock_file.stat().st_ino == orig_ino


# --------------------------------------------------------------------------- P2 #5: No double-counted idle release yield


def test_p2_unified_portfolio_does_not_double_count_released_idle_yield(tmp_path: Path) -> None:
    """Released idle floors are a subset of swept_idle_weight and must not inflate total expected APY."""
    from hl_quant.portfolio.yield_target import YieldTargetConfig, evaluate_portfolio_yield_target

    # Reproduce exact Codex example: 90% swept at 5% APR with 20% released floor -> total must stay 4.5%, not 5.5%
    swept_idle_weight = 0.90
    raw_freed = 0.20
    apr = 5.0
    eff_freed = min(raw_freed, swept_idle_weight)
    base_ys = max(0.0, swept_idle_weight - eff_freed)

    yt = evaluate_portfolio_yield_target(
        equity_usd=250_000.0,
        sleeve_weights={},
        sleeve_expected_apr_pct={},
        yield_stack_weight=base_ys,
        yield_stack_apr_pct=apr,
        freed_idle_weight=eff_freed,
        idle_base_apr_pct=0.0,
        reallocation_target_apr_pct=apr,
        opposing_sleeve_flow_usd=0.0,
        config=YieldTargetConfig(target_net_apy_pct=30.0),
    )
    assert yt.current_expected_net_apy_pct == pytest.approx(4.5, abs=1e-4)
    # Confirm run_hl_unified_portfolio_tick applies the same decomposition
    src_text = Path(up_cli.__file__).read_text(encoding="utf-8")
    assert "base_yield_stack_weight = max(0.0, swept_idle_weight - eff_freed_idle_weight)" in src_text


# --------------------------------------------------------------------------- P2 #6: Preserve trade prints on hot path


def test_p2_hot_snapshot_path_merges_full_snapshot_trades_for_paper_fills(tmp_path: Path) -> None:
    """When hot_snapshot.json omits recent_trades_by_coin, run_low_latency_once merges full snapshot trades."""
    t0 = 1_796_700_000_000
    coin = "xyz:META"
    store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path), prefer_hot=True)

    # Full snapshot has live trade print; hot snapshot intentionally omits recent_trades_by_coin
    full_snap = _make_snap(
        coin,
        100.0,
        t0,
        seq=1,
        trades=[{"coin": coin, "px": "99.90", "sz": "25.0", "side": "A", "time": t0 + 100, "tid": 5001}],
    )
    hot_snap = _make_snap(coin, 100.0, t0, seq=1, trades=None)
    store.publish(full_snap)
    store.publish_hot(hot_snap)

    seen_trades: list[dict[str, list[dict[str, Any]]]] = []
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta={coin: AssetSpec(coin=coin, sz_decimals=2, max_leverage=20, only_isolated=True, growth_mode=True)},
    )
    core = ExecutionCore(adapter=adapter, strategy_id="mm_hot_trades_test")
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        execution_core=core,
        mm_coins=[coin],
    )
    orig_on_snap = runner.on_snapshot

    def _spy_on_snap(snap: MarketDataSnapshot, **kw: Any) -> Any:
        seen_trades.append(dict(snap.recent_trades_by_coin))
        return orig_on_snap(snap, **kw)

    runner.on_snapshot = _spy_on_snap  # type: ignore[method-assign]

    ll_cli.run_low_latency_once(
        tmp_path,
        coins=[coin],
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        now_ms=t0 + 200,
        runner=runner,
        snapshot_store=store,
        write_state=False,
    )
    assert len(seen_trades) == 1
    assert coin in seen_trades[0]
    assert len(seen_trades[0][coin]) == 1
    assert seen_trades[0][coin][0]["tid"] == 5001


# --------------------------------------------------------------------------- Round-2 P1 #1: Dedup IOC placement fills vs userFills


def test_r2_p1_reconcile_on_boot_deduplicates_ioc_placement_fills_against_user_fills(tmp_path: Path) -> None:
    """Synchronous IOC placement fill (no tid) must NOT be double-counted by userFills with tid."""
    t0 = 1_796_700_000_000
    db_path = default_order_ledger_path(tmp_path)
    cloid_full = generate_cloid("hl_v21", "stat_arb", "ETH", "buy", "ioc_full")
    cloid_part = generate_cloid("hl_v21", "stat_arb", "BTC", "buy", "ioc_partial")

    with OrderLedger(db_path) as ledger:
        # Case A: IOC filled synchronously (0.1 ETH recorded without tid via placement envelope)
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid_full,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="ETH",
            side="buy",
            tif="Ioc",
            limit_px=2500.0,
            order_sz=0.1,
            ts_ms=t0 - 10_000,
        )
        ledger.record_fill(
            cloid=cloid_full,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="ETH",
            side="buy",
            fill_sz=0.1,
            fill_px=2500.0,
            oid=801,
            tid=None,
            ts_ms=t0 - 9_900,
            is_complete=True,
        )

        # Case B: Partial synchronous fill 0.04 BTC (no tid), then remaining 0.06 BTC filled later
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid_part,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="BTC",
            side="buy",
            tif="Alo",
            limit_px=90_000.0,
            order_sz=0.10,
            ts_ms=t0 - 8_000,
        )
        ledger.record_fill(
            cloid=cloid_part,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="BTC",
            side="buy",
            fill_sz=0.04,
            fill_px=90_000.0,
            oid=802,
            tid=None,
            ts_ms=t0 - 7_900,
        )

        user_fills = [
            {"coin": "ETH", "side": "B", "sz": "0.1", "px": "2500.0", "oid": 801, "cloid": cloid_full, "tid": 55001, "time": t0 - 9_900},
            {"coin": "BTC", "side": "B", "sz": "0.04", "px": "90000.0", "oid": 802, "cloid": cloid_part, "tid": 55002, "time": t0 - 7_900},
            {"coin": "BTC", "side": "B", "sz": "0.06", "px": "90000.0", "oid": 802, "cloid": cloid_part, "tid": 55003, "time": t0 - 5_000},
        ]

        # Boot 1: ETH must remain 0.1 (NOT 0.2), BTC must become 0.10 (NOT 0.14)
        rep1 = ledger.reconcile_on_boot(
            exchange_open_orders=[],
            exchange_positions={"ETH": 0.1, "BTC": 0.10},
            recent_fills=user_fills,
            venue="testnet_live",
            mark_prices={"ETH": 2500.0, "BTC": 90_000.0},
            now_ms=t0,
        )
        assert rep1.ok is True, rep1.breaches
        assert rep1.position_drifts == []
        net1 = ledger.get_net_positions(venue="testnet_live")
        assert net1["ETH"] == pytest.approx(0.1, abs=1e-9)
        assert net1["BTC"] == pytest.approx(0.10, abs=1e-9)

        # Boot 2 with identical userFills must stay completely idempotent!
        rep2 = ledger.reconcile_on_boot(
            exchange_open_orders=[],
            exchange_positions={"ETH": 0.1, "BTC": 0.10},
            recent_fills=user_fills,
            venue="testnet_live",
            mark_prices={"ETH": 2500.0, "BTC": 90_000.0},
            now_ms=t0 + 10_000,
        )
        assert rep2.ok is True, rep2.breaches
        net2 = ledger.get_net_positions(venue="testnet_live")
        assert net2["ETH"] == pytest.approx(0.1, abs=1e-9)
        assert net2["BTC"] == pytest.approx(0.10, abs=1e-9)


# --------------------------------------------------------------------------- Round-2 P1 #2 & #3: Cancel confirmation + account risk gates


def test_r2_p1_low_latency_runner_retains_unconfirmed_cancels_and_enforces_account_risk_gates(tmp_path: Path) -> None:
    """Live runner must retain unconfirmed cancels, block replacements, and enforce check_kill_switch()."""
    t0 = 1_796_700_000_000
    coin = "xyz:META"

    class _StrictLiveAdapter:
        mode = "testnet_live"
        api_url = TESTNET_API_URL
        is_agent_wallet = True

        def __init__(self) -> None:
            self.equity_usd = 10_000.0
            self.free_margin_usd = 8_000.0
            self.positions: dict[str, float] = {}
            self.open_orders: list[dict[str, Any]] = []
            self.fail_cancels = False
            self.submitted: list[Any] = []
            self.cancel_calls: list[list[dict[str, Any]]] = []
            self._oid = 500

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
            return AccountSnapshot(
                equity_usd=self.equity_usd,
                free_margin_usd=self.free_margin_usd,
                positions_sz=dict(self.positions),
                open_orders=list(self.open_orders),
                observed_at_ms=int(ts_ms or t0),
            )

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            self._oid += 1
            self.submitted.append(order)
            self.open_orders.append({"coin": order.coin, "oid": self._oid})
            return {"mode": "testnet_live", "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._oid}}]}}}}

        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self.place_alo_order(order)

        def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
            return [self.place_alo_order(o) for o in orders]

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, Any]]) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in modifications]

        def cancel_order(self, coin_c: str, oid: int) -> dict[str, Any]:
            return {"status": "ok"}

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            self.cancel_calls.append(list(open_orders))
            if self.fail_cancels:
                return [
                    {
                        "mode": "testnet_live",
                        "requests": [{"coin": o["coin"], "oid": o["oid"]} for o in open_orders],
                        "response": {"status": "err", "response": "rate limit exceeded"},
                    }
                ]
            return [
                {
                    "mode": "testnet_live",
                    "requests": [{"coin": o["coin"], "oid": o["oid"]} for o in open_orders],
                    "response": {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success" for _ in open_orders]}}},
                }
            ]

        def set_leverage(self, coin_c: str, leverage: int, *, is_cross: bool = False) -> dict[str, Any]:
            return {"status": "ok"}

    # Persist real executor hl_testnet_hwm.json via save_high_water_mark() (with net_external_flow_usd schema)
    from hl_quant.hl_testnet_executor import save_high_water_mark

    save_high_water_mark(tmp_path / "hl_testnet_hwm.json", 10_000.0, net_external_flow_usd=10_000.0)

    adapter = _StrictLiveAdapter()
    core = ExecutionCore(adapter=adapter, strategy_id="mm_strict_test")  # type: ignore[arg-type]
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True, max_quote_age_ms=10_000.0),
        data_root=tmp_path,
        execution_core=core,
        mm_coins=[coin],
        as_params_by_coin={
            coin: ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0, requote_threshold_bps=5.0)
        },
    )

    # Tick 1: Healthy account -> places resting orders
    rep1 = runner.on_snapshot(_make_snap(coin, 100.0, t0, seq=1), now_ms=t0)
    assert rep1.halted is False
    assert rep1.orders_submitted == 2
    orig_oids = list(runner.active_quotes[coin]["oids"])
    assert len(orig_oids) == 2

    # Tick 2: Price moves sharply, triggering requote, BUT exchange rejects cancel!
    # Runner MUST retain original OIDs and MUST NOT place replacement orders.
    adapter.fail_cancels = True
    rep2 = runner.on_snapshot(_make_snap(coin, 105.0, t0 + 1_000, seq=2), now_ms=t0 + 1_000)
    assert rep2.halted is False
    assert rep2.orders_submitted == 0
    assert runner.active_quotes[coin]["oids"] == orig_oids
    assert len(adapter.submitted) == 2

    # Tick 3: Account drawdown drops to $8,800 (12% drawdown + capital_floor breach) after TTL refresh ->
    # check_kill_switch halts fail-closed and retries cancellation of the retained OIDs now that cancels succeed!
    adapter.fail_cancels = False
    adapter.equity_usd = 8_800.0
    rep3 = runner.on_snapshot(_make_snap(coin, 105.0, t0 + 6_000, seq=3), now_ms=t0 + 6_000)
    assert rep3.halted is True
    assert rep3.halt_reason is not None and "drawdown_limit" in rep3.halt_reason and "capital_floor" in rep3.halt_reason
    assert rep3.orders_submitted == 0
    assert rep3.stale_quotes_cancelled == 1
    assert runner.active_quotes == {}
    assert [o["oid"] for o in adapter.cancel_calls[-1]] == orig_oids

    # Tick 4 (fresh restarted runner): must STILL read hl_testnet_hwm.json (not depressed $8,800 equity) and halt!
    restarted = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True, max_quote_age_ms=10_000.0),
        data_root=tmp_path,
        execution_core=core,
        mm_coins=[coin],
    )
    rep_restart = restarted.on_snapshot(_make_snap(coin, 105.0, t0 + 7_000, seq=4), now_ms=t0 + 7_000)
    assert rep_restart.halted is True
    assert rep_restart.halt_reason is not None and "drawdown_limit" in rep_restart.halt_reason and "capital_floor" in rep_restart.halt_reason
    assert rep_restart.orders_submitted == 0

    # Tick 5-6 (live quote fill detection): healthy account places 2 quotes, both fill leaving open_orders=[] and flat
    # with unchanged mid inside deadband -> after TTL refresh, runner must detect missing OIDs & re-quote (not renew)!
    adapter.equity_usd = 10_000.0
    adapter.open_orders = []
    runner2 = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True, max_quote_age_ms=10_000.0),
        data_root=tmp_path,
        execution_core=core,
        mm_coins=[coin],
        as_params_by_coin={
            coin: ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0, requote_threshold_bps=5.0)
        },
    )
    rep_q1 = runner2.on_snapshot(_make_snap(coin, 100.0, t0 + 20_000, seq=10), now_ms=t0 + 20_000)
    assert rep_q1.halted is False and rep_q1.orders_submitted == 2
    placed_oids = list(runner2.active_quotes[coin]["oids"])
    # Both legs fill on exchange (leaving account flat & open_orders=[]), mid price stays identical at 100.0
    adapter.open_orders = []
    rep_q2 = runner2.on_snapshot(_make_snap(coin, 100.0, t0 + 35_000, seq=11), now_ms=t0 + 35_000)
    assert rep_q2.halted is False
    assert rep_q2.orders_submitted == 2
    assert runner2.active_quotes[coin]["oids"] != placed_oids


# --------------------------------------------------------------------------- Round-2 P2 #4: CEX legacy USDT mark migration


def test_r2_p2_cex_dex_migrates_legacy_usdt_mark_without_fictitious_loss(tmp_path: Path) -> None:
    """Upgrading with an existing USDT-persisted CEX position must migrate last_cex_px before USDC MTM."""
    import json
    from hl_quant import hl_cex_dex_paper as cd

    t0 = 1_796_700_000_000
    state_path = tmp_path / "state.json"
    # Legacy state persisted BEFORE cex_px_currency existed: last_cex_px = 100.0 USDT, leg = $10,000 long CEX
    legacy_state = {
        "schema_version": 1,
        "started_ms": t0 - 3_600_000,
        "last_tick_ms": t0 - 600_000,
        "initial_capital_usd": 100_000.0,
        "cash_usd": 90_000.0,
        "equity_usd": 100_000.0,
        "hl_equity_usd": 50_000.0,
        "cex_equity_usd": 50_000.0,
        "positions": {
            "SOL": {
                "coin": "SOL",
                "cex_venue": "bybit",
                "cex_raw_symbol": "SOLUSDT",
                "direction": "short_hl_long_cex",
                "short_hl": True,
                "hl_sign": -1.0,
                "leg_notional_usd": 10_000.0,
                "hl_notional_usd": 10_000.0,
                "cex_notional_usd": 10_000.0,
                "hl_margin_usd": 5_000.0,
                "cex_margin_usd": 5_000.0,
                "margin_locked_usd": 10_000.0,
                "per_leg_leverage": 2.0,
                "last_hl_px": 100.0,
                "last_cex_px": 100.0,
                "entry_hl_mark_px": 100.0,
                "entry_cex_mark_px": 100.0,
                "entry_spread_apr_pct": 40.0,
                "live_spread_apr_pct": 40.0,
                "ewma_spread_apr_pct": 40.0,
                "opened_ms": t0 - 3_600_000,
                "last_accrual_ms": t0 - 600_000,
                "hours_held": 1.0,
                "cum_funding_usd": 0.0,
                "cum_basis_pnl_usd": 0.0,
                "entry_cost_usd": 10.0,
            }
        },
        "closed_trades": [],
        "equity_curve": [],
    }
    state_path.write_text(json.dumps(legacy_state), encoding="utf-8")

    hl_q = cd.cds.DexMarketQuote(
        dex="hyperliquid", coin="SOL", raw_symbol="SOL", mark_px=100.0,
        funding_rate_h=0.0001, funding_apr_pct=87.6, day_vol_usd=100_000_000.0, oi_usd=50_000_000.0, spread_bps=2.0,
    )
    cq = cd.cds.DexMarketQuote(
        dex="bybit", coin="SOL", raw_symbol="SOLUSDT", mark_px=100.0,
        funding_rate_h=0.00001, funding_apr_pct=8.76, day_vol_usd=100_000_000.0, oi_usd=50_000_000.0, spread_bps=2.0,
    )
    fx = cd.UsdtUsdcFxQuote(
        usdt_per_usdc=1.001, usdc_per_usdt=1.0 / 1.001, peg_deviation_bps=10.0,
        sources={"test": 1.001}, is_fallback=False, ts_ms=t0,
    )
    cfg = cd.CexDexPaperConfig(enabled_cex_venues=("bybit",), max_slots=1, min_day_vol_usd=1_000_000.0)
    cd.run_cex_dex_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"SOL": hl_q},
        cex_quotes_by_venue={"bybit": {"SOL": cq}},
        usdt_usdc_fx=fx,
        exit_only=True,
    )
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    pos = persisted["positions"]["SOL"]
    assert pos["cex_px_currency"] == "usdc"
    assert pos["cum_basis_pnl_usd"] == pytest.approx(0.0, abs=1e-6)
    assert pos["cex_notional_usd"] == pytest.approx(10_000.0, abs=1e-4)
    assert pos["last_cex_px"] == pytest.approx(100.0 / 1.001, rel=1e-6)


# --------------------------------------------------------------------------- Round-2 P2 #5: Stress-alpha freshness gate


def test_r2_p2_stress_alpha_rejects_missing_expired_and_future_snapshots(tmp_path: Path) -> None:
    """load_stress_alpha_intents must reject expired (e.g. observed_at_ms=1), missing, or future snapshots."""
    import json
    from hl_quant.portfolio.stress_intents import load_stress_alpha_intents

    t_now = 1_796_700_000_000
    snap_dir = tmp_path / "hl_liq_funding_alpha"
    snap_dir.mkdir(parents=True)
    snap_file = snap_dir / "snapshot.json"

    def _write_snap(ts_val: Any) -> None:
        doc: dict[str, Any] = {
            "funding_micro": [
                {
                    "coin": "ETH",
                    "receiver_side": "short",
                    "settlements_measured": 12,
                    "open_interest_usd": 80_000_000.0,
                    "net_capture_5m_bps": 20.0,
                }
            ]
        }
        if ts_val is not None:
            doc["observed_at_ms"] = ts_val
        snap_file.write_text(json.dumps(doc), encoding="utf-8")

    # 1. Expired timestamp (Codex exact repro: observed_at_ms=1) -> rejected
    _write_snap(1)
    b_exp = load_stress_alpha_intents(tmp_path, equity_usd=250_000.0, now_ms=t_now)
    assert b_exp.intents == []

    # 2. Missing timestamp -> rejected
    _write_snap(None)
    b_miss = load_stress_alpha_intents(tmp_path, equity_usd=250_000.0, now_ms=t_now)
    assert b_miss.intents == []

    # 3. Future timestamp beyond skew tolerance -> rejected
    _write_snap(t_now + 600_000)
    b_fut = load_stress_alpha_intents(tmp_path, equity_usd=250_000.0, now_ms=t_now)
    assert b_fut.intents == []

    # 4. Fresh snapshot within freshness window -> accepted
    _write_snap(t_now - 60_000)
    b_ok = load_stress_alpha_intents(tmp_path, equity_usd=250_000.0, now_ms=t_now)
    assert len(b_ok.intents) == 1
    assert b_ok.intents[0].symbol == "ETH"


# --------------------------------------------------------------------------- Round-3 P2 #2: PaperL2 reduce-only semantics


def test_r3_p2_paper_l2_enforces_reduce_only_clamping_and_rejection() -> None:
    """PaperL2QueueAdapter must clamp reduce-only fills to opposing inventory and reject non-reducing orders."""
    from hl_quant.execution.adapters.paper_l2 import L2TopBook
    from hl_quant.hl_testnet_executor import PlannedOrder

    t0 = 1_796_700_000_000
    bk = L2TopBook(
        coin="ETH",
        best_bid=2_499.0,
        best_ask=2_501.0,
        bid_usd1=50_000.0,
        ask_usd1=50_000.0,
        top5_depth_usd=200_000.0,
        ts_ms=t0,
    )
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        books={"ETH": bk},
        meta={"ETH": AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)},
    )
    # Seed 0.25 ETH long (Codex exact repro: reduce-only sell of 1.0 ETH must NOT flip to -0.75 ETH!)
    adapter.positions["ETH"] = 0.25
    ro_alo = PlannedOrder(
        coin="ETH", side="sell", sz=1.0, limit_px=2_501.0, notional_usd=2_501.0, tif="Alo", reduce_only=True
    )
    env = adapter.place_alo_order(ro_alo)
    assert "resting" in env["response"]["response"]["data"]["statuses"][0]

    fills = adapter.advance_trades(
        "ETH", [{"px": "2502.0", "sz": "5.0", "side": "B", "time": t0 + 100}], ts_ms=t0 + 100
    )
    assert len(fills) == 1
    assert float(fills[0]["sz"]) == pytest.approx(0.25, abs=1e-9)
    assert adapter.positions.get("ETH", 0.0) == pytest.approx(0.0, abs=1e-9)
    assert adapter._resting_orders == {}

    # IOC reduce-only sell when flat must be rejected cleanly with zero position change
    ro_ioc_flat = PlannedOrder(
        coin="ETH", side="sell", sz=1.0, limit_px=2_490.0, notional_usd=2_490.0, tif="Ioc", reduce_only=True
    )
    env_flat = adapter.place_ioc_order(ro_ioc_flat)
    assert "error" in env_flat["response"]["response"]["data"]["statuses"][0]
    assert adapter.positions.get("ETH", 0.0) == pytest.approx(0.0, abs=1e-9)

    # IOC reduce-only sell of 1.0 ETH against 0.25 ETH long must clamp to 0.25 ETH (flat, never -0.75)
    adapter.positions["ETH"] = 0.25
    env_clamp = adapter.place_ioc_order(ro_ioc_flat)
    filled_info = env_clamp["response"]["response"]["data"]["statuses"][0]["filled"]
    assert float(filled_info["totalSz"]) == pytest.approx(0.25, abs=1e-9)
    assert adapter.positions.get("ETH", 0.0) == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- Round-3 P2 #4: Reject unmeasurable orthogonality


def test_r3_p2_rl_oou_validator_rejects_unmeasurable_orthogonality() -> None:
    """With require_orthogonality_check=True, <5 daily buckets (unmeasurable correlation) must REJECT, not promote."""
    import numpy as np
    import pandas as pd
    from hl_quant.alpha.rl_oou_validator import RLCandidateGatePolicy, evaluate_alpha_candidate

    rng = np.random.default_rng(7)
    # 96 hourly bars = 4 days (< 5 daily buckets -> _daily_correlation returns None!)
    idx = pd.date_range("2026-10-01", periods=96, freq="1h", tz="UTC")
    coins = ["BTC"] + [f"ALT{i}" for i in range(1, 21)]
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, (96, len(coins))), axis=0)), index=idx, columns=coins)
    rate = pd.DataFrame(rng.normal(0.0001, 0.0001, (96, len(coins))), index=idx, columns=coins)
    notional = pd.DataFrame(rng.uniform(5e6, 5e7, (96, len(coins))), index=idx, columns=coins)

    def _causal_cand(c: pd.DataFrame, r: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
        raw = -r.shift(1).fillna(0.0)
        return raw.sub(raw.mean(axis=1), axis=0)

    ens_w = _causal_cand(close, rate, notional)  # Identical to candidate!
    verdict = evaluate_alpha_candidate(
        "short_history_twin",
        _causal_cand,
        close,
        rate,
        notional,
        policy=RLCandidateGatePolicy(
            min_oou_coins=10,
            min_oou_sharpe_5bp=-99.0,
            min_lag1_sharpe=-99.0,
            min_lag2_sharpe=-99.0,
            min_loco_sharpe=-99.0,
            require_orthogonality_check=True,
        ),
        ensemble_weights=ens_w,
    )
    assert verdict.passed is False
    assert verdict.status == "REJECT"
    assert any(g.startswith("orthogonality_unmeasurable:") for g in verdict.failed_gates)


# --------------------------------------------------------------------------- Round-4 P1 #1: Merge HIP-3 open orders


def test_r4_p1_fetch_testnet_live_account_merges_hip3_open_orders_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIP-3 open orders must be fetched per dex and merged so resting HIP-3 OIDs are not falsely pruned."""
    import httpx
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker, fetch_testnet_live_account_snapshot

    fail_dex_oo = False

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any], timeout: float | None = None) -> _FakeResp:
            assert url.startswith(TESTNET_API_URL)
            req_type = str(json.get("type") or "")
            dex = json.get("dex")
            if req_type == "clearinghouseState":
                if dex == "xyz":
                    return _FakeResp(
                        200,
                        {
                            "marginSummary": {"accountValue": "2000.0", "totalMarginUsed": "200.0"},
                            "assetPositions": [{"position": {"coin": "META", "szi": "2.0", "positionValue": "200.0"}}],
                        },
                    )
                return _FakeResp(
                    200,
                    {"marginSummary": {"accountValue": "10000.0", "totalMarginUsed": "200.0"}, "withdrawable": "9800.0", "assetPositions": []},
                )
            if req_type == "userAbstraction":
                return _FakeResp(200, "standard")
            if req_type == "spotClearinghouseState":
                return _FakeResp(200, {"balances": []})
            if req_type == "userFills":
                return _FakeResp(200, [])
            if req_type in {"frontendOpenOrders", "openOrders"}:
                if dex == "xyz":
                    if fail_dex_oo:
                        return _FakeResp(500, {"error": "unavailable"})
                    return _FakeResp(200, [{"coin": "META", "oid": 9001}])
                return _FakeResp(200, [])
            raise AssertionError(f"Unexpected info payload: {json}")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    addr = "0x1111111111111111111111111111111111111111"
    acct = fetch_testnet_live_account_snapshot(addr, coins=["xyz:META"])
    assert acct is not None
    assert acct.positions_sz["xyz:META"] == pytest.approx(2.0)
    assert any(o.get("oid") == 9001 and o.get("coin") == "xyz:META" for o in acct.open_orders)

    # Confirm LiveInventoryTracker keeps resting HIP-3 OID 9001 alive after refresh!
    tracker = LiveInventoryTracker(refresh_ttl_ms=1_000)

    class _SdkLikeStub:
        account_address = addr

    core_stub = type("_Core", (), {"adapter": _SdkLikeStub()})()
    inv, halt = tracker.resolve(core_stub, dry_run=False, inventory_by_coin=None, ts_ms=2_000, coins=["xyz:META"])
    assert halt is None and inv is not None
    still_open, any_gone = tracker.reconcile_live_resting_orders([(9001, "cl1")], quoted_ts_ms=1_000)
    assert any_gone is False
    assert still_open == [(9001, "cl1")]

    # Fail closed if HIP-3 dex open-order coverage fails
    fail_dex_oo = True
    assert fetch_testnet_live_account_snapshot(addr, coins=["xyz:META"]) is None


# --------------------------------------------------------------------------- Round-4 P2 #2: Promotion gate requires measured parity


def test_r4_p2_promotion_gate_requires_measured_weight_parity_before_cutover() -> None:
    """169 otherwise-clean ticks with unmeasured Autopilot comparison must NEVER approve cutover."""
    from hl_quant.shadow.promotion_gate import evaluate_unified_portfolio_promotion_gate

    t0 = 1_796_000_000_000
    rows = [
        {
            "observed_at_ms": t0 + i * 3_600_000,
            "equity_usd": 250_000.0,
            "gross_intent_flow_usd": 100_000.0,
            "pretrade_netting_efficiency_pct": 25.0,
            "estimated_fee_savings_usd": 15.0,
            "net_dollar_frac": 0.002,
            "net_btc_beta": 0.005,
            "gross_leverage": 1.0,
            "solve_ms": 1.0,
            "converged": True,
            "target_weights": {"BTC": 0.2, "ETH": -0.2},
            # Intentionally NO autopilot_weights and NO weight_l1_drift_vs_autopilot!
            "treasury": {
                "required_margin_usd": 50_000.0,
                "free_collateral_usd": 200_000.0,
                "tier0_lending_usd": 190_000.0,
                "yield_stack_usd": 0.0,
                "hlp_vault_usd": 10_000.0,
                "unswept_cash_pct": 0.0,
                "hlp_weight": 0.04,
            },
        }
        for i in range(169)
    ]
    verdict = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)
    assert verdict.summary_metrics["weight_drift_measured"] is False
    assert verdict.status == "NOT_READY"
    assert verdict.eligible_for_cutover is False
    assert any("weight_l1_drift_unmeasured" in r for r in verdict.failed_reasons)


# --------------------------------------------------------------------------- Round-5 P1 #1: HIP-3 Standard Account per-DEX collateral


def test_r5_p1_hip3_standard_account_enforces_per_dex_collateral_risk_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standard Account with $10k free on native perps but $1k equity / $900 used on HIP-3 xyz must halt fail-closed."""
    import httpx
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any], timeout: float | None = None) -> _FakeResp:
            req_type = str(json.get("type") or "")
            dex = json.get("dex")
            if req_type == "clearinghouseState":
                if dex == "xyz":
                    # Codex exact repro: $1,000 equity with $900 margin used (10% free < 20% gate)
                    return _FakeResp(
                        200,
                        {
                            "marginSummary": {"accountValue": "1000.0", "totalMarginUsed": "900.0"},
                            "assetPositions": [{"position": {"coin": "META", "szi": "5.0", "positionValue": "500.0"}}],
                        },
                    )
                return _FakeResp(
                    200,
                    {
                        "marginSummary": {"accountValue": "10000.0", "totalMarginUsed": "0.0"},
                        "withdrawable": "10000.0",
                        "assetPositions": [],
                    },
                )
            if req_type == "userAbstraction":
                return _FakeResp(200, "standard")
            if req_type == "spotClearinghouseState":
                return _FakeResp(200, {"balances": []})
            if req_type in {"frontendOpenOrders", "openOrders", "userFills"}:
                return _FakeResp(200, [])
            raise AssertionError(f"Unexpected info call: {json}")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    addr = "0x1111111111111111111111111111111111111111"
    core_stub = type("_Core", (), {"adapter": type("_Ad", (), {"account_address": addr})()})()
    tracker = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt = tracker.resolve(core_stub, dry_run=False, inventory_by_coin=None, ts_ms=5_000, coins=["xyz:META"])
    assert halt is not None
    assert "hip3_dex:xyz:low_free_margin" in halt


# --------------------------------------------------------------------------- Round-5 P1 #2: Reconcile surviving live quotes on restart


def test_r5_p1_live_runner_reconciles_surviving_exchange_orders_on_restart(tmp_path: Path) -> None:
    """Restarted live runner must reconcile/cancel surviving exchange orders before placing replacements."""
    t0 = 1_796_700_000_000
    coin = "xyz:META"

    class _SurvivingOrdersAdapter:
        mode = "testnet_live"
        api_url = TESTNET_API_URL
        is_agent_wallet = True

        def __init__(self, *, fail_cancel: bool) -> None:
            self.fail_cancel = fail_cancel
            self.open_orders = [{"coin": coin, "oid": 901}, {"coin": coin, "oid": 902}]
            self.submitted: list[Any] = []
            self.cancel_calls: list[list[dict[str, Any]]] = []
            self._oid = 950

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
            return AccountSnapshot(
                equity_usd=10_000.0,
                free_margin_usd=8_000.0,
                positions_sz={},
                open_orders=list(self.open_orders),
                observed_at_ms=int(ts_ms or t0),
            )

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            self._oid += 1
            self.submitted.append(order)
            return {"mode": "testnet_live", "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._oid}}]}}}}

        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self.place_alo_order(order)

        def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
            return [self.place_alo_order(o) for o in orders]

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, Any]]) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in modifications]

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            self.cancel_calls.append(list(open_orders))
            if self.fail_cancel:
                return [{"mode": "testnet_live", "requests": open_orders, "response": {"status": "err", "response": "busy"}}]
            cancelled = {int(o["oid"]) for o in open_orders}
            self.open_orders = [o for o in self.open_orders if int(o["oid"]) not in cancelled]
            return [{"mode": "testnet_live", "requests": open_orders, "response": {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success" for _ in open_orders]}}}}]

        def set_leverage(self, coin_c: str, leverage: int, *, is_cross: bool = False) -> dict[str, Any]:
            return {"status": "ok"}

    # Case A: Cancel fails on startup -> surviving OIDs [901, 902] adopted as cancel_pending, ZERO replacements placed,
    # and subsequent ws_disconnected halt retries and cancels [901, 902]!
    ad_fail = _SurvivingOrdersAdapter(fail_cancel=True)
    r_fail = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        execution_core=ExecutionCore(adapter=ad_fail, strategy_id="mm_restart"),  # type: ignore[arg-type]
        mm_coins=[coin],
        as_params_by_coin={coin: ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0)},
    )
    rep1 = r_fail.on_snapshot(_make_snap(coin, 100.0, t0, seq=1), now_ms=t0)
    assert rep1.orders_submitted == 0
    assert ad_fail.submitted == []
    assert r_fail.active_quotes[coin]["oids"] == [901, 902]

    from dataclasses import replace as dc_replace

    ad_fail.fail_cancel = False
    disc_snap = dc_replace(_make_snap(coin, 100.0, t0 + 1_000, seq=2), ws_connected=False)
    rep_halt = r_fail.on_snapshot(disc_snap, now_ms=t0 + 1_000)
    assert rep_halt.halted is True and rep_halt.stale_quotes_cancelled == 1
    assert ad_fail.open_orders == []

    # Case B: Cancel succeeds on startup -> [901, 902] cancelled FIRST, then fresh quotes placed cleanly
    ad_ok = _SurvivingOrdersAdapter(fail_cancel=False)
    r_ok = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True),
        execution_core=ExecutionCore(adapter=ad_ok, strategy_id="mm_restart"),  # type: ignore[arg-type]
        mm_coins=[coin],
        as_params_by_coin={coin: ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0)},
    )
    rep_ok = r_ok.on_snapshot(_make_snap(coin, 100.0, t0, seq=1), now_ms=t0)
    assert len(ad_ok.cancel_calls) == 1 and [o["oid"] for o in ad_ok.cancel_calls[0]] == [901, 902]
    assert rep_ok.orders_submitted == 2


# --------------------------------------------------------------------------- Round-5 P1 #3: Keep shadow state across NAV drift


def test_r5_p1_shadow_exec_adapter_preserves_state_when_autopilot_equity_changes(tmp_path: Path) -> None:
    """Autopilot NAV change ($250,000 -> $250,001) must NOT wipe saved shadow positions, fees, or ticks."""
    state_file = tmp_path / "shadow_exec_state.json"
    meta = {"ETH": AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)}

    ad0, meta0 = up_cli._restore_shadow_exec_adapter(state_file, equity_usd=250_000.0, meta=meta)
    ad0.positions["ETH"] = 2.0
    ad0.entry_prices["ETH"] = 2_500.0
    ad0.fees_paid_usd = 12.5
    meta0["ticks"] = 5
    meta0["total_fills_count"] = 3
    up_cli._save_shadow_exec_adapter(state_file, ad0, meta0)

    # Restore with Autopilot NAV shifted by +$1 (Codex exact repro: $250,000 -> $250,001)
    ad1, meta1 = up_cli._restore_shadow_exec_adapter(state_file, equity_usd=250_001.0, meta=meta)
    assert ad1.initial_equity_usd == pytest.approx(250_000.0)
    assert ad1.positions["ETH"] == pytest.approx(2.0)
    assert ad1.fees_paid_usd == pytest.approx(12.5)
    assert meta1["ticks"] == 5
    assert meta1["total_fills_count"] == 3


# --------------------------------------------------------------------------- Round-5 P2 #4: Persist HLP holdings & 96h lockup


def test_r5_p2_unified_portfolio_persists_hlp_holdings_and_96h_lockup_into_treasury(tmp_path: Path) -> None:
    """Locked HLP holdings ($4,000 on $100k equity within 96h) must be preserved across ticks, not reset to $1,500."""
    import json
    from hl_quant.treasury.central_treasury import CentralTreasuryConfig

    t0 = 1_796_700_000_000
    (tmp_path / "hl_unified_portfolio").mkdir(parents=True)
    # Seed prior unified state holding $4,000 deposited 12h ago (still within 96h lockup!)
    (tmp_path / "hl_unified_portfolio" / "state.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 12 * 3_600_000,
                "equity_usd": 100_000.0,
                "target_notionals_usd": {},
                "treasury": {
                    "hlp_vault_usd": 4_000.0,
                    "hlp_lots": [{"deposited_at_ms": t0 - 12 * 3_600_000, "amount_usd": 4_000.0}],
                },
            }
        ),
        encoding="utf-8",
    )
    snap_store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path))
    snap_store.publish(_make_snap("BTC", 95_000.0, t0, seq=1))

    res = up_cli.run_unified_portfolio_tick(
        tmp_path,
        equity_usd=100_000.0,
        now_ms=t0,
        treasury_cfg=CentralTreasuryConfig(max_hlp_weight=0.05, target_hlp_weight=0.03, max_daily_hlp_inflow_weight=0.015, hlp_lockup_hours=96.0),
    )
    assert res["treasury"]["hlp_vault_usd"] == pytest.approx(4_000.0, abs=1.0)
    assert res["treasury"]["hlp_locked_usd"] == pytest.approx(4_000.0, abs=1.0)
    assert len(res["treasury"]["hlp_lots"]) == 1


# --------------------------------------------------------------------------- Round-6 P2 #1: Exclude HIP-3 from native leverage


def test_r6_p2_standard_account_excludes_hip3_positions_from_native_leverage_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standard Account with $1k unused native collateral and $2k HIP-3 pos backed by $10k on xyz must NOT false-halt."""
    import httpx
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any], timeout: float | None = None) -> _FakeResp:
            req_type = str(json.get("type") or "")
            dex = json.get("dex")
            if req_type == "clearinghouseState":
                if dex == "xyz":
                    # Healthy independently funded HIP-3 DEX: $10k equity, $2k pos (0.2x leverage, 90% free)
                    return _FakeResp(
                        200,
                        {
                            "marginSummary": {"accountValue": "10000.0", "totalMarginUsed": "1000.0"},
                            "assetPositions": [{"position": {"coin": "META", "szi": "20.0", "positionValue": "2000.0"}}],
                        },
                    )
                # Smaller unused native collateral ($1k equity, $0 used, 0 native positions)
                return _FakeResp(
                    200,
                    {
                        "marginSummary": {"accountValue": "1000.0", "totalMarginUsed": "0.0"},
                        "withdrawable": "1000.0",
                        "assetPositions": [],
                    },
                )
            if req_type == "userAbstraction":
                return _FakeResp(200, "standard")
            if req_type == "spotClearinghouseState":
                return _FakeResp(200, {"balances": []})
            if req_type in {"frontendOpenOrders", "openOrders", "userFills"}:
                return _FakeResp(200, [])
            raise AssertionError(f"Unexpected info call: {json}")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    addr = "0x1111111111111111111111111111111111111111"
    core_stub = type("_Core", (), {"adapter": type("_Ad", (), {"account_address": addr})()})()
    tracker = LiveInventoryTracker(refresh_ttl_ms=1_000)
    inv, halt = tracker.resolve(core_stub, dry_run=False, inventory_by_coin=None, ts_ms=5_000, coins=["xyz:META"])
    assert halt is None
    assert inv is not None and inv["xyz:META"] == pytest.approx(20.0)


# --------------------------------------------------------------------------- Round-6 P2 #2: Rolling 24h HLP inflow cap


def test_r6_p2_unified_portfolio_enforces_rolling_24h_hlp_inflow_cap_across_ticks(tmp_path: Path) -> None:
    """Two unified-portfolio ticks 1 minute apart on $100k equity must stay capped at $1,500 HLP (not $3,000)."""
    from hl_quant.treasury.central_treasury import CentralTreasuryConfig

    t0 = 1_796_700_000_000
    snap_store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path))
    snap_store.publish(_make_snap("BTC", 95_000.0, t0, seq=1))
    cfg = CentralTreasuryConfig(
        max_hlp_weight=0.05,
        target_hlp_weight=0.03,
        max_daily_hlp_inflow_weight=0.015,
        hlp_lockup_hours=96.0,
    )

    # Tick 1: allocates 1.5% = $1,500 HLP
    r1 = up_cli.run_unified_portfolio_tick(tmp_path, equity_usd=100_000.0, now_ms=t0, treasury_cfg=cfg)
    assert r1["treasury"]["hlp_vault_usd"] == pytest.approx(1_500.0, abs=1.0)

    # Tick 2 (1 minute later): 24h inflow allowance is already exhausted -> must STAY $1,500 (not $3,000!)
    snap_store.publish(_make_snap("BTC", 95_000.0, t0 + 60_000, seq=2))
    r2 = up_cli.run_unified_portfolio_tick(tmp_path, equity_usd=100_000.0, now_ms=t0 + 60_000, treasury_cfg=cfg)
    assert r2["treasury"]["hlp_vault_usd"] == pytest.approx(1_500.0, abs=1.0)

    # Tick 3 (25 hours later): previous deposit aged out of 24h window -> now allowed to step up to $3,000 target!
    t3 = t0 + 25 * 3_600_000
    snap_store.publish(_make_snap("BTC", 95_000.0, t3, seq=3))
    r3 = up_cli.run_unified_portfolio_tick(tmp_path, equity_usd=100_000.0, now_ms=t3, treasury_cfg=cfg)
    assert r3["treasury"]["hlp_vault_usd"] == pytest.approx(3_000.0, abs=1.0)


# --------------------------------------------------------------------------- Round-7 P1 #1: Live account coverage after final universe selection


def test_r7_p1_live_account_resolved_after_universe_transition_to_new_hip3_dex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transitioning universe from ETH to xyz:META must resolve xyz DEX collateral/inventory BEFORE quoting."""
    import json
    import httpx

    t0 = 1_796_700_000_000
    (tmp_path / "hl_mm_universe.json").write_text(json.dumps({"active_coins": ["ETH"]}), encoding="utf-8")

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any], timeout: float | None = None) -> _FakeResp:
            req_type = str(json.get("type") or "")
            dex = json.get("dex")
            if req_type == "clearinghouseState":
                if dex == "xyz":
                    # Breached xyz DEX collateral ($1k eq, $900 used = 10% free < 20%)
                    return _FakeResp(
                        200,
                        {
                            "marginSummary": {"accountValue": "1000.0", "totalMarginUsed": "900.0"},
                            "assetPositions": [{"position": {"coin": "META", "szi": "30.0", "positionValue": "3000.0"}}],
                        },
                    )
                return _FakeResp(
                    200,
                    {"marginSummary": {"accountValue": "10000.0", "totalMarginUsed": "0.0"}, "withdrawable": "10000.0", "assetPositions": []},
                )
            if req_type == "userAbstraction":
                return _FakeResp(200, "standard")
            if req_type == "spotClearinghouseState":
                return _FakeResp(200, {"balances": []})
            if req_type in {"frontendOpenOrders", "openOrders", "userFills"}:
                return _FakeResp(200, [])
            raise AssertionError(f"Unexpected info call: {json}")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    class _SdkLikeAdapter:
        mode = "testnet_live"
        api_url = TESTNET_API_URL
        account_address = "0x1111111111111111111111111111111111111111"
        is_agent_wallet = True

        def __init__(self) -> None:
            self.submitted: list[Any] = []

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            self.submitted.append(order)
            return {"mode": "testnet_live", "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 701}}]}}}}

        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self.place_alo_order(order)

        def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
            return [self.place_alo_order(o) for o in orders]

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, Any]]) -> list[dict[str, Any]]:
            return [{"status": "ok"} for _ in modifications]

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            return [{"mode": "testnet_live", "requests": open_orders, "response": {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success" for _ in open_orders]}}}}]

        def set_leverage(self, coin_c: str, leverage: int, *, is_cross: bool = False) -> dict[str, Any]:
            return {"status": "ok"}

    ad = _SdkLikeAdapter()
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=False),
        data_root=tmp_path,
        execution_core=ExecutionCore(adapter=ad, strategy_id="mm_uni_shift"),  # type: ignore[arg-type]
        mm_coins=None,
    )
    assert runner.mm_coins == ("ETH",)

    # Universe file flips to xyz:META right before the tick!
    (tmp_path / "hl_mm_universe.json").write_text(json.dumps({"active_coins": ["xyz:META"]}), encoding="utf-8")
    os.utime(tmp_path / "hl_mm_universe.json", (time.time() + 10.0, time.time() + 10.0))

    rep = runner.on_snapshot(_make_snap("xyz:META", 100.0, t0 + 1_000, seq=2), now_ms=t0 + 1_000)
    assert rep.halted is True
    assert rep.halt_reason is not None and "hip3_dex:xyz:" in rep.halt_reason
    assert rep.orders_submitted == 0
    assert ad.submitted == []


# --------------------------------------------------------------------------- Round-7 P2 #2: Reject stale snapshots in ShadowRunner tick


def test_r7_p2_shadow_tick_rejects_stale_snapshots_and_excludes_outage_gaps(tmp_path: Path) -> None:
    """Stalled market_snapshot must NOT accumulate 168 clean_hours, and recovery after a 168h outage must not credit the gap."""
    import scripts.analytics.run_hl_shadow_tick as shadow_cli
    from hl_quant.shadow import ParameterBundle, ParameterStore

    t0 = 1_796_700_000_000
    store = ParameterStore(tmp_path)
    store.set_active(
        ParameterBundle(strategy_id="xs_meta", config_version="ctrl_v1", params={"mode": "weights", "target_weights": {"BTC": 0.1}}, build_sha="sha1"),
        reason="init",
        now_ms=t0,
    )
    cand = ParameterBundle(strategy_id="xs_meta", config_version="cand_v1", params={"mode": "weights", "target_weights": {"BTC": 0.15}}, build_sha="sha1")

    snap_store = SharedMarketSnapshotStore(default_market_snapshot_path(tmp_path))
    snap_store.publish(_make_snap("BTC", 95_000.0, t0, seq=1))

    # Tick 1 (fresh): initializes shadow checkpoint at ticks=1, clean_hours=0.0
    r1 = shadow_cli.run_shadow_evaluation_tick(tmp_path, strategy_id="xs_meta", candidate_bundles=[cand], now_ms=t0)
    assert r1["snapshot_used"] is True
    assert r1["variants"]["cand_v1"]["ticks"] == 1
    assert r1["variants"]["cand_v1"]["clean_hours"] == pytest.approx(0.0)

    # Tick 2 (168h later, market daemon stalled — snapshot still from t0!): MUST be rejected, clean_hours stays 0.0!
    t_outage = t0 + 168 * 3_600_000
    r_stale = shadow_cli.run_shadow_evaluation_tick(tmp_path, strategy_id="xs_meta", candidate_bundles=[cand], now_ms=t_outage)
    assert r_stale["snapshot_used"] is False
    assert r_stale["feed_stale_reason"] is not None and "snapshot_stale" in r_stale["feed_stale_reason"]
    assert r_stale["variants"]["cand_v1"]["ticks"] == 1
    assert r_stale["variants"]["cand_v1"]["clean_hours"] == pytest.approx(0.0)

    # Tick 3 (daemon recovers at t0 + 169h with a fresh snapshot): outage gap (169h > 2h max_step_gap_ms) MUST NOT count as clean_hours!
    t_rec = t0 + 169 * 3_600_000
    snap_store.publish(_make_snap("BTC", 95_100.0, t_rec, seq=2))
    r_rec = shadow_cli.run_shadow_evaluation_tick(tmp_path, strategy_id="xs_meta", candidate_bundles=[cand], now_ms=t_rec)
    assert r_rec["snapshot_used"] is True
    assert r_rec["variants"]["cand_v1"]["ticks"] == 2
    assert r_rec["variants"]["cand_v1"]["clean_hours"] == pytest.approx(0.0)

    # Tick 4 (1h later with continuous fresh snapshots): clean_hours advances honestly to 1.0h!
    t_next = t_rec + 3_600_000
    snap_store.publish(_make_snap("BTC", 95_200.0, t_next, seq=3))
    r_next = shadow_cli.run_shadow_evaluation_tick(tmp_path, strategy_id="xs_meta", candidate_bundles=[cand], now_ms=t_next)
    assert r_next["snapshot_used"] is True
    assert r_next["variants"]["cand_v1"]["ticks"] == 3
    assert r_next["variants"]["cand_v1"]["clean_hours"] == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- Round-8 P1 #1: Persist live runner HWM peaks


def test_r8_p1_live_inventory_tracker_persists_new_hwm_across_restart(tmp_path: Path) -> None:
    """Standalone live runner must persist newly observed HWM peaks so restarting after drawdown still halts."""
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker
    from hl_quant.hl_testnet_executor import load_high_water_mark, load_hwm_net_flow, save_high_water_mark

    class _DynEqAdapter:
        def __init__(self, eq: float) -> None:
            self.eq = eq

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
            return AccountSnapshot(
                equity_usd=self.eq,
                free_margin_usd=self.eq * 0.8,
                positions_sz={},
                open_orders=[],
                observed_at_ms=int(ts_ms or 1_000),
            )

    # 1. Fresh data_root with NO pre-existing hl_testnet_hwm.json: observe $10,000 -> drop to $9,400 (6% >= 5%)
    ad = _DynEqAdapter(10_000.0)
    core = type("_Core", (), {"adapter": ad})()
    t1 = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt1 = t1.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=1_000, coins=["BTC"], data_root=tmp_path)
    assert halt1 is None
    assert (tmp_path / "hl_testnet_hwm.json").is_file()
    assert load_high_water_mark(tmp_path / "hl_testnet_hwm.json") == pytest.approx(10_000.0)

    ad.eq = 9_400.0
    _, halt2 = t1.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=3_000, coins=["BTC"], data_root=tmp_path)
    assert halt2 is not None and "drawdown_limit:6.00%>=5.00%" in halt2

    # 2. Restart brand-new tracker at depressed $9,400 -> MUST still halt from persisted $10,000 HWM!
    t2 = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt_restart = t2.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=5_000, coins=["BTC"], data_root=tmp_path)
    assert halt_restart is not None and "drawdown_limit:6.00%>=5.00%" in halt_restart

    # 3. Flow-tracked baseline ($10k HWM, $10k flow) + $1k deposit -> if ledger flow is unreadable (None),
    # persistence MUST be deferred (hwm_persist_allowed=False) so executor doesn't double-add the deposit to $12k!
    from hl_quant.hl_testnet_executor import flow_adjusted_high_water_mark

    save_high_water_mark(tmp_path / "hl_testnet_hwm.json", 10_000.0, net_external_flow_usd=10_000.0)
    ad.eq = 11_000.0
    t3 = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt_defer = t3.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=7_000, coins=["BTC"], data_root=tmp_path)
    assert halt_defer is None
    assert load_high_water_mark(tmp_path / "hl_testnet_hwm.json") == pytest.approx(10_000.0)
    assert load_hwm_net_flow(tmp_path / "hl_testnet_hwm.json") == pytest.approx(10_000.0)
    # Next executor cycle with reconciled flow=$11k computes $11k HWM (0% drawdown, NOT $12k / 8.33%!)
    assert flow_adjusted_high_water_mark(
        load_high_water_mark(tmp_path / "hl_testnet_hwm.json"),
        load_hwm_net_flow(tmp_path / "hl_testnet_hwm.json"),
        11_000.0,
        current_equity_usd=11_000.0,
    ) == pytest.approx(11_000.0)

    # 4. When external flow IS readable ($11k), both HWM and net_external_flow_usd update atomically to $11k!
    ad.fetch_net_external_flow_usd = lambda: 11_000.0  # type: ignore[attr-defined]
    t4 = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt_sync = t4.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=9_000, coins=["BTC"], data_root=tmp_path)
    assert halt_sync is None
    assert load_high_water_mark(tmp_path / "hl_testnet_hwm.json") == pytest.approx(11_000.0)
    assert load_hwm_net_flow(tmp_path / "hl_testnet_hwm.json") == pytest.approx(11_000.0)


# --------------------------------------------------------------------------- Round-9 P1 #1: Reconcile deposits below peak


def test_r9_p1_reconciles_external_flows_even_below_saved_equity_peak(tmp_path: Path) -> None:
    """A $500 deposit during drawdown ($9,400 -> $9,900 vs $10,000 peak) must adjust HWM to $10,500 and stay halted."""
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker
    from hl_quant.hl_testnet_executor import load_high_water_mark, load_hwm_net_flow, save_high_water_mark

    hwm_path = tmp_path / "hl_testnet_hwm.json"
    save_high_water_mark(hwm_path, 10_000.0, net_external_flow_usd=10_000.0, last_equity_usd=9_400.0)

    class _FlowAdapter:
        def __init__(self, eq: float, flow: float) -> None:
            self.eq = eq
            self.flow = flow

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
            return AccountSnapshot(
                equity_usd=self.eq,
                free_margin_usd=self.eq * 0.8,
                positions_sz={},
                open_orders=[],
                observed_at_ms=int(ts_ms or 1_000),
            )

        def fetch_net_external_flow_usd(self) -> float:
            return self.flow

    # 1. Start in drawdown ($9,400 vs $10,000 HWM, 6.00% >= 5.00% -> halted)
    ad = _FlowAdapter(9_400.0, 10_000.0)
    core = type("_Core", (), {"adapter": ad})()
    tracker = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt1 = tracker.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=1_000, coins=["BTC"], data_root=tmp_path)
    assert halt1 is not None and "drawdown_limit:6.00%>=5.00%" in halt1

    # 2. Deposit $500 while still below old $10,000 peak ($9,900 eq, $10,500 flow -> $10,500 HWM, 5.71% >= 5.00%!)
    ad.eq = 9_900.0
    ad.flow = 10_500.0
    _, halt2 = tracker.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=3_000, coins=["BTC"], data_root=tmp_path)
    assert halt2 is not None and "drawdown_limit:5.71%>=5.00%" in halt2
    assert load_high_water_mark(hwm_path) == pytest.approx(10_500.0)
    assert load_hwm_net_flow(hwm_path) == pytest.approx(10_500.0)

    # 3. Withdrawal from healthy equity ($10,500 -> $8,500 after $2,000 withdrawal) must lower HWM cleanly (0% DD)
    save_high_water_mark(hwm_path, 10_500.0, net_external_flow_usd=10_500.0, last_equity_usd=10_500.0)
    ad.eq = 8_500.0
    ad.flow = 8_500.0
    t_wd = LiveInventoryTracker(refresh_ttl_ms=1_000)
    _, halt_wd = t_wd.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=5_000, coins=["BTC"], data_root=tmp_path)
    assert halt_wd is None
    assert load_high_water_mark(hwm_path) == pytest.approx(8_500.0)
    assert load_hwm_net_flow(hwm_path) == pytest.approx(8_500.0)


# --------------------------------------------------------------------------- Round-9 P1 #2: Cancel quotes on feed silence


def test_r9_p1_event_driven_run_cancels_quotes_on_feed_silence_and_circuit_breaker(tmp_path: Path) -> None:
    """LowLatencyExecutionRunner.run() must cancel resting quotes when the feed goes silent or circuit breaker trips."""
    import asyncio
    import json
    from hl_quant.data.market_data_bus import MarketDataBus

    async def _run_silence_check() -> tuple[int, int]:
        bus = MarketDataBus(max_stale_ms=60_000)
        bus.ws_connected = True
        adapter = PaperL2QueueAdapter(initial_equity_usd=25_000.0)
        core = ExecutionCore(adapter=adapter, strategy_id="mm_silence_test")
        runner = LowLatencyExecutionRunner(
            config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True, max_feed_stale_ms=120.0),
            data_root=tmp_path,
            execution_core=core,
            mm_coins=["xyz:META"],
            as_params_by_coin={"xyz:META": ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0)},
        )
        stop_ev = asyncio.Event()
        task = asyncio.create_task(runner.run(bus, stop_event=stop_ev))
        await asyncio.sleep(0.02)
        t0 = int(time.time() * 1000)
        bus.ingest_ws_message(
            {"channel": "l2Book", "data": {"coin": "xyz:META", "time": t0, "levels": [[{"px": "99.9", "sz": "50"}], [{"px": "100.1", "sz": "50"}]]}},
            now_ms=t0,
        )
        await asyncio.sleep(0.03)
        resting_after_tick = len(adapter._resting_orders)
        # Go silent past max_feed_stale_ms=120ms -> watchdog inside run() must cancel resting quotes!
        await asyncio.sleep(0.22)
        resting_after_silence = len(adapter._resting_orders)
        assert runner.active_quotes == {}
        stop_ev.set()
        await asyncio.wait_for(task, timeout=2.0)
        return resting_after_tick, resting_after_silence

    resting_before, resting_after = asyncio.run(_run_silence_check())
    assert resting_before > 0
    assert resting_after == 0

    # Also verify operator circuit-breaker trip cancels resting quotes even before max_feed_stale_ms elapses!
    async def _run_cb_check() -> tuple[int, int]:
        bus = MarketDataBus(max_stale_ms=60_000)
        bus.ws_connected = True
        adapter = PaperL2QueueAdapter(initial_equity_usd=25_000.0)
        core = ExecutionCore(adapter=adapter, strategy_id="mm_cb_silence")
        cb_root = tmp_path / "cb_case"
        cb_root.mkdir()
        runner = LowLatencyExecutionRunner(
            config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=True, max_feed_stale_ms=10_000.0),
            data_root=cb_root,
            execution_core=core,
            mm_coins=["xyz:META"],
            as_params_by_coin={"xyz:META": ASParams(gamma=0.1, kappa=1.5, max_inventory_usd=1_000.0, base_order_usd=200.0, min_half_spread_bps=2.0)},
        )
        stop_ev = asyncio.Event()
        task = asyncio.create_task(runner.run(bus, stop_event=stop_ev))
        await asyncio.sleep(0.02)
        t0 = int(time.time() * 1000)
        bus.ingest_ws_message(
            {"channel": "l2Book", "data": {"coin": "xyz:META", "time": t0, "levels": [[{"px": "99.9", "sz": "50"}], [{"px": "100.1", "sz": "50"}]]}},
            now_ms=t0,
        )
        await asyncio.sleep(0.03)
        before_cb = len(adapter._resting_orders)
        (cb_root / "circuit_breaker.json").write_text(
            json.dumps({"tripped": True, "reasons": [{"code": "operator_halt_test"}]}),
            encoding="utf-8",
        )
        await asyncio.sleep(0.35)
        after_cb = len(adapter._resting_orders)
        stop_ev.set()
        await asyncio.wait_for(task, timeout=2.0)
        return before_cb, after_cb

    cb_before, cb_after = asyncio.run(_run_cb_check())
    assert cb_before > 0
    assert cb_after == 0


# --------------------------------------------------------------------------- Round-9 P2 #3: Initial backtest turnover cost


def test_r9_p2_rl_oou_backtest_charges_initial_allocation_turnover() -> None:
    """backtest_weight_matrix must charge entry turnover on bar 0 so lag_hours=0 cannot enter for free."""
    import pandas as pd
    from hl_quant.alpha.rl_oou_validator import backtest_weight_matrix

    idx = pd.date_range("2026-10-01", periods=5, freq="1h", tz="UTC")
    close = pd.DataFrame({"BTC": [100.0] * 5, "ETH": [100.0] * 5}, index=idx)
    rate = pd.DataFrame({"BTC": [0.0] * 5, "ETH": [0.0] * 5}, index=idx)
    weights = pd.DataFrame({"BTC": [0.5] * 5, "ETH": [-0.5] * 5}, index=idx)

    ret0, stats0 = backtest_weight_matrix(weights, close, rate, cost_bps=5.0, lag_hours=0)
    ret1, stats1 = backtest_weight_matrix(weights, close, rate, cost_bps=5.0, lag_hours=1)
    # Gross initial allocation is 1.0 -> 5 bps = -0.0005 entry cost on bar 0 (and total cost matches lag_hours=1!)
    assert float(ret0.iloc[0]) == pytest.approx(-0.0005, abs=1e-12)
    assert float(ret0.sum()) == pytest.approx(-0.0005, abs=1e-12)
    assert float(ret1.sum()) == pytest.approx(-0.0005, abs=1e-12)
    assert stats0["avg_daily_turnover"] == pytest.approx(stats1["avg_daily_turnover"], rel=1e-9)


# --------------------------------------------------------------------------- Round-10 P1 #1: Refresh account/flow on external HWM update


def test_r10_p1_external_hwm_update_within_ttl_refreshes_account_and_flows(tmp_path: Path) -> None:
    """An external HWM update within refresh_ttl_ms must refresh account + flows (never reuse stale flow/equity)."""
    from hl_quant.apps.low_latency_calibration import LiveInventoryTracker
    from hl_quant.hl_testnet_executor import (
        flow_adjusted_high_water_mark,
        load_high_water_mark,
        load_hwm_net_flow,
        save_high_water_mark,
    )

    hwm_path = tmp_path / "hl_testnet_hwm.json"
    save_high_water_mark(hwm_path, 10_000.0, net_external_flow_usd=10_000.0, last_equity_usd=9_400.0)

    class _DynamicAdapter:
        def __init__(self, eq: float, flow: float) -> None:
            self.eq = eq
            self.flow = flow
            self.fail_account = False
            self.account_calls = 0
            self.flow_calls = 0

        def fetch_account(self, ts_ms: int | None = None) -> AccountSnapshot:
            self.account_calls += 1
            if self.fail_account:
                raise RuntimeError("exchange temporarily unavailable")
            return AccountSnapshot(
                equity_usd=self.eq,
                free_margin_usd=self.eq * 0.8,
                positions_sz={},
                open_orders=[],
                observed_at_ms=int(ts_ms or 1_000),
            )

        def fetch_net_external_flow_usd(self) -> float:
            self.flow_calls += 1
            return self.flow

    ad = _DynamicAdapter(9_400.0, 10_000.0)
    core = type("_Core", (), {"adapter": ad})()
    tracker = LiveInventoryTracker(refresh_ttl_ms=5_000, max_stale_ms=15_000)

    # 1. Tick at t=1_000ms caches equity=$9,400, flow=$10,000 -> 6.00% drawdown halt
    _, halt1 = tracker.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=1_000, coins=["BTC"], data_root=tmp_path)
    assert halt1 is not None and "drawdown_limit:6.00%>=5.00%" in halt1
    assert ad.account_calls == 1 and ad.flow_calls == 1

    # 2. Within the 5s TTL (t=2_000ms), user withdraws $5,000 and executor writes reconciled HWM ($4,680.85, flow=$5,000)!
    expected_hwm = flow_adjusted_high_water_mark(
        10_000.0, 10_000.0, 5_000.0, current_equity_usd=4_400.0, pre_flow_equity_usd=9_400.0
    )
    assert expected_hwm == pytest.approx(4_680.8510638, abs=1e-4)
    save_high_water_mark(hwm_path, expected_hwm, net_external_flow_usd=5_000.0, last_equity_usd=4_400.0)
    ad.eq = 4_400.0
    ad.flow = 5_000.0

    _, halt2 = tracker.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=2_000, coins=["BTC"], data_root=tmp_path)
    assert ad.account_calls == 2 and ad.flow_calls == 2
    assert load_high_water_mark(hwm_path) == pytest.approx(expected_hwm, abs=1e-4)
    assert load_hwm_net_flow(hwm_path) == pytest.approx(5_000.0)
    assert halt2 is not None and "drawdown_limit:6.00%>=5.00%" in halt2

    # 3. If another external HWM update occurs within TTL while live account fetch fails, fail closed & do NOT corrupt HWM!
    save_high_water_mark(hwm_path, 4_000.0, net_external_flow_usd=4_500.0, last_equity_usd=3_800.0)
    hwm_before_fail = load_high_water_mark(hwm_path)
    ad.fail_account = True
    inv_fail, halt_fail = tracker.resolve(core, dry_run=False, inventory_by_coin=None, ts_ms=2_500, coins=["BTC"], data_root=tmp_path)
    assert inv_fail is None and halt_fail == "live_inventory_unavailable"
    assert load_high_water_mark(hwm_path) == pytest.approx(hwm_before_fail, abs=1e-9)
    assert load_hwm_net_flow(hwm_path) == pytest.approx(4_500.0)
