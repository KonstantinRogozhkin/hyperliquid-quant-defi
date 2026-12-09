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

        def __init__(self, positions: dict[str, float] | None) -> None:
            self._positions = positions
            self.submitted: list[Any] = []
            self.cancelled: list[tuple[str, int]] = []

        def fetch_positions(self) -> dict[str, float] | None:
            return self._positions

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
