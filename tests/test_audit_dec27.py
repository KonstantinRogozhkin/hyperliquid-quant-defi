"""Regressions of the 2026-12-27 audit: missing data that looked like no data, and gates that one branch skipped."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_testnet_executor as ex
from hl_quant.alpha import rl_oou_validator as rv
from hl_quant.analytics.desk_payload import build_desk_analytics_payload
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.apps.cross_dex.valuation import apply_nav_guard as cross_dex_guard
from hl_quant.apps.low_latency_daemon import daemon as ll_daemon
from hl_quant.apps.low_latency_live_guard import fetch_testnet_live_account_bundle, reconcile_live_startup_orders
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import MarketDataBus, MarketDataSnapshot
from hl_quant.diagnostics.health_sla import build_mm_feature_health
from hl_quant.domain.contracts import OrderEventType
from hl_quant.execution.core import ExecutionCore
from hl_quant.hl_live_marks import _parse_snapshot
from hl_quant.portfolio.pt_loop import build_pendle_pt_loop_row_kwargs
from hl_quant.scheduler import WorkerScheduler
from hl_quant.storage import data_backup as db
from hl_quant.storage.order_ledger import OrderLedger
from tests import test_audit_dec25_carryA as carry_a
from tests import test_audit_dec25_carryB as carry_b
from tests import test_data_backup as backup_tests
from tests import test_deploy_dokploy as deploy_tests
from tests import test_pt_costs_and_cash_entry as pt_tests
from tests.test_audit_dec24_low_latency import COIN, T0, _snapshot
from tests.test_cex_dex_margin_tiers import _close_reasons
from tests.test_scheduler_lock_order_and_stale_slots import _job

NOW = 1_798_000_000_000
H = 3_600_000
SPECS = {"BTC": ex.AssetSpec("BTC", 5, 40, False), "SOL": ex.AssetSpec("SOL", 2, 20, False)}


# --------------------------------------------------------------------------- Testnet: orders


class _Rejecting(ex.DryRunAdapter):
    """The first batch crosses the book, which has moved to ``bbo``."""

    def __init__(self, bbo: str) -> None:
        super().__init__()
        self.bbo, self.batches = bbo, 0

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        self.batches += 1
        if self.batches > 1:
            return super().place_bulk_alo_orders(orders)
        error = {"error": f"Post only order would have immediately matched, bbo was {self.bbo}"}
        return [{"status": "err", "response": {"status": "ok", "response": {"data": {"statuses": [error]}}}} for _ in orders]


@pytest.mark.parametrize(
    ("bbo", "reduce_only", "sent"),
    [
        ("100.4@100.5", False, (100.5, 9.95)),  # a repriced entry stays within the $1,000 child
        ("109.9@110.0", False, None),  # 10% away: the quote it was approved on is gone
        ("109.9@110.0", True, (110.0, 10.0)),  # a close goes on, and in full
    ],
)
def test_repriced_order_keeps_the_limits_of_an_entry(bbo: str, reduce_only: bool, sent: tuple[float, float] | None) -> None:
    venue = _Rejecting(bbo)
    order = ex.PlannedOrder("SOL", "sell", 100.0, 10.0, 1_000.0, "Alo", reduce_only)
    ex._submit_alo_orders(venue, [order], meta=SPECS, limits=ex.RiskLimits(max_child_usd=1_000.0))
    assert [(o["limit_px"], o["sz"]) for o in venue.placed] == ([sent] if sent else [])


def test_slices_are_capped_at_the_price_of_the_order() -> None:
    legs = ex._emit_sliced_alo_leg("SOL", "sell", 20.0, 100.01, 2, reduce_only=False, is_full_close=False,
                                   max_child_usd=1_000.0, min_order_usd=15.0, ref_px=100.0)  # fmt: skip
    assert len(legs) == 2 and all(o.sz * o.limit_px <= 1_000.0 for o in legs)


def _account_client(state: Any, orders: Any) -> httpx.Client:
    def reply(req: httpx.Request) -> httpx.Response:
        body = {
            "clearinghouseState": state, "userAbstraction": "unifiedAccount", "frontendOpenOrders": orders, "openOrders": orders,
            "spotClearinghouseState": {"balances": [{"coin": "USDC", "total": "1000", "hold": "0"}]},
        }.get(json.loads(req.content)["type"], [])  # fmt: skip
        return httpx.Response(200, content=json.dumps(body))

    return httpx.Client(transport=httpx.MockTransport(reply))


_FLAT = {"marginSummary": {"accountValue": "50", "totalMarginUsed": "0"}, "withdrawable": "0", "assetPositions": []}


@pytest.mark.parametrize(
    ("state", "orders"),
    [
        (None, []),
        ({}, []),
        ({**_FLAT, "assetPositions": None}, []),
        ({**_FLAT, "assetPositions": [{"position": {"coin": "BTC", "szi": "NaN"}}]}, []),
        ({**_FLAT, "assetPositions": [{"position": {"coin": "BTC"}}]}, []),
        (_FLAT, {"error": "try later"}),
    ],
)
def test_unreadable_account_is_not_a_flat_one(state: Any, orders: Any) -> None:
    """On a unified account the equity comes from the spot wallet, so the rest of the snapshot looked healthy."""
    with _account_client(state, orders) as client, pytest.raises(ex.IncompleteAccountError):
        ex.fetch_testnet_account(client, "0xA")


@pytest.mark.parametrize(("dex_state", "read"), [({"assetPositions": []}, True), ({}, False), ({"assetPositions": [{"position": {"coin": "NVDA"}}]}, False)])
def test_unreadable_builder_dex_stops_the_runner(monkeypatch: pytest.MonkeyPatch, dex_state: dict[str, Any], read: bool) -> None:
    def reply(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        return httpx.Response(200, json=dex_state if body["type"] == "clearinghouseState" else [])

    real = httpx.Client
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a: ex.AccountSnapshot(1_000.0, 1_000.0, {}, [], NOW))
    monkeypatch.setattr(httpx, "Client", lambda **_kw: real(transport=httpx.MockTransport(reply)))
    assert (fetch_testnet_live_account_bundle("0xA", coins=["xyz:NVDA"]) is not None) is read


def test_flat_account_is_still_read() -> None:
    with _account_client(_FLAT, []) as client:
        account = ex.fetch_testnet_account(client, "0xA")
    assert (account.equity_usd, account.positions_sz, account.open_orders) == (1_000.0, {}, [])


@pytest.mark.parametrize(("age_s", "px"), [(5, 150.05), (3_600, 151.0)])  # the oracle says 151
def test_exit_is_not_priced_off_an_old_book(age_s: int, px: float) -> None:
    account = ex.AccountSnapshot(1_000.0, 900.0, {"SOL": 1.0}, [], NOW, position_notional_usd={"SOL": 150.0})
    quote = (150.0, 150.05, NOW - age_s * 1000)
    venue = ex.DryRunAdapter()
    ex.execute_rebalance_cycle(
        account, {}, SPECS, {"SOL": quote}, venue, book_tops={"SOL": quote}, reference_px={"SOL": 151.0}, now_ms=NOW, high_water_mark_usd=1_000.0
    )
    (order,) = venue.placed
    assert order["reduce_only"] and order["limit_px"] == pytest.approx(px, rel=1e-3)


# --------------------------------------------------------------------------- low-latency runner: orders of a dead process


class _LiveVenue(ex.DryRunAdapter):
    mode, api_url, is_agent_wallet = "testnet_live", ex.TESTNET_API_URL, True

    def __init__(self, orders: list[dict[str, Any]]) -> None:
        super().__init__()
        self.book = orders

    def fetch_account(self, ts_ms: int | None = None) -> ex.AccountSnapshot:
        return ex.AccountSnapshot(1_000.0, 1_000.0, {}, list(self.book), int(ts_ms or 0))

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        gone = {o["oid"] for o in open_orders}
        self.book = [o for o in self.book if o["oid"] not in gone]
        reply = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"] * len(open_orders)}}}
        return [{"mode": self.mode, "requests": open_orders, "response": reply}]


def _restarted(tmp_path: Path) -> tuple[_LiveVenue, LowLatencyExecutionRunner]:
    ledger = OrderLedger(tmp_path / "ledger.sqlite3")
    book = []
    for oid, owner in ((1, "maker"), (2, "alo_executor")):
        cloid = f"0x{oid:032x}"
        ledger.append_event(OrderEventType.ORDER_ACK_RESTING, cloid=cloid, venue="testnet_live", strategy_id=owner,
                            coin=COIN, side="buy", oid=oid, limit_px=100.0, order_sz=1.0, ts_ms=T0)  # fmt: skip
        book.append({"coin": COIN, "oid": oid, "cloid": cloid})
    venue = _LiveVenue(book)
    core = ExecutionCore(adapter=venue, strategy_id="maker", ledger=ledger)  # type: ignore[arg-type]
    runner = LowLatencyExecutionRunner(config=LowLatencyRunnerConfig(dry_run=False), execution_core=core, mm_coins=[COIN])
    return venue, runner


@pytest.mark.parametrize("halt", ["breaker", "socket", "shutdown"])
def test_halt_after_a_restart_cancels_own_orders_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, halt: str) -> None:
    venue, runner = _restarted(tmp_path)
    snap = _snapshot(1, T0, book_ms=T0)
    if halt == "breaker":
        monkeypatch.setattr(runner, "_check_circuit_breaker", lambda _ts: (True, "tripped"))
    if halt == "shutdown":
        assert ll_daemon._leave_no_live_quotes(runner) == 1
    else:
        report = runner.on_snapshot(replace(snap, ws_connected=halt != "socket"), now_ms=T0)
        assert report.halted and report.stale_quotes_cancelled == 1
    assert [o["oid"] for o in venue.book] == [2]  # the executor's order on the same coin stays


def test_order_of_unknown_origin_is_left_to_the_operator(tmp_path: Path) -> None:
    _venue, runner = _restarted(tmp_path)
    rows = [{"coin": COIN, "oid": 9, "cloid": "0xabc"}, {"coin": "ZEC", "oid": 10, "cloid": None}]
    assert reconcile_live_startup_orders(runner.execution_core, rows, target_coins=[COIN]) == ({}, 0, f"unowned_live_orders:{COIN}")


# --------------------------------------------------------------------------- paper books: a halt closes every way in


def test_halted_fund_moves_no_reserve_into_the_yield_stack() -> None:
    quotes = [pt_tests._quote(pt_tests.SUSDX, "axis", 14.0, 90), pt_tests._quote(pt_tests.LIMUSD, "liminal", 13.0, None, "HyperEVM")]
    kw: dict[str, Any] = {"target_fractions": {"axis": 0.5, "liminal": 0.5}, "target_apr_pct": 13.5, "tier0_apr_pct": 5.2, "in_cash": True}
    mix = {o: pt_tests._mix({}, {}, {"axis": 14.0, "liminal": 13.0}, quotes, entries_open=o, **kw) for o in (True, False)}
    assert mix[True].fractions.keys() == {"axis", "liminal"}
    assert mix[False].fractions == {} and mix[False].switch_cost_usd == 0.0


def test_halted_fund_swaps_no_lot_but_still_sells() -> None:
    held, lots = {"liminal": 1.0}, {"liminal": {**pt_tests._lot(pt_tests.LIMUSD, 6.0, None), "chain": "HyperEVM"}}
    quotes = [pt_tests._quote(pt_tests.SUSDX, "axis", 25.0, 90), pt_tests._quote(pt_tests.LIMUSD, "liminal", 6.0, None, "HyperEVM")]
    aprs = {"axis": 25.0, "liminal": 6.0}
    swap: dict[str, Any] = {"target_fractions": {"axis": 1.0}, "target_apr_pct": 25.0, "tier0_apr_pct": 5.2}
    assert pt_tests._mix(held, lots, aprs, quotes, **swap).reason == "switch_payback"
    assert pt_tests._mix(held, lots, aprs, quotes, entries_open=False, **swap).fractions.keys() == {"liminal"}
    sell: dict[str, Any] = {"target_fractions": {}, "target_apr_pct": 30.0, "tier0_apr_pct": 30.0}
    assert pt_tests._mix(held, lots, aprs, quotes, entries_open=False, **sell).fractions == {}


@pytest.mark.parametrize(("halted", "exit_only", "locked"), [(False, True, True), (True, True, False), (True, False, False)])
def test_halted_book_takes_no_boros_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, halted: bool, exit_only: bool, locked: bool
) -> None:
    carry_a._reserve_inputs(tmp_path, observed_ms=carry_a.WED - H, peg_bps=3.0, peg_ms=carry_a.WED)
    cfg = carry_a._prod_cfg(tmp_path, monkeypatch)
    carry_a._spot_state(tmp_path, {"BTC": carry_a._held("BTC", "UBTC", "@142", own_margin=800.0, max_lev=40)}, ewma=2.0)
    monkeypatch.setattr(spa, "stop_entries", lambda *_a: halted)
    market = carry_a._market("BTC", "UBTC", "@142", apr=2.07, max_lev=40)
    res = carry_a._spot_tick(tmp_path, cfg, carry_a.WED, [market], boros_rates=carry_a._boros(10.0), exit_only=exit_only)
    assert ("BOROS_LOCK" in [t["action"] for t in res["trades_this_tick"]]) is locked


@pytest.mark.parametrize(("hours_before", "coupon_hours"), [(0, 12), (4, 8)])
def test_matured_lock_pays_its_coupon_to_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hours_before: int, coupon_hours: int
) -> None:
    """20% fixed against a zero floating rate: 12 hours pay for the hours up to the maturity, and nothing after it."""
    cfg = carry_a._prod_cfg(tmp_path, monkeypatch)
    maturity = carry_a.WED - hours_before * H
    pos = carry_a._held("BTC", "UBTC", "@142", own_margin=800.0, max_lev=40, rate_mode="boros_fixed", boros_locked_apr_pct=20.0,
                        boros_maturity_ms=maturity, boros_margin_usd=800.0, last_accrual_ms=carry_a.WED - 12 * H)  # fmt: skip
    carry_a._spot_state(tmp_path, {"BTC": pos}, last_tick_ms=carry_a.WED - 12 * H)
    res = carry_a._spot_tick(tmp_path, cfg, carry_a.WED, [carry_a._market("BTC", "UBTC", "@142", apr=0.0, max_lev=40)], boros_rates={}, exit_only=True)
    after = res["state"]["positions"]["BTC"]
    assert after["rate_mode"] == "floating"
    assert after["cum_funding_usd"] - 12.0 == pytest.approx(8_001.6 * 0.20 * coupon_hours / 8_760, abs=0.02)


# --------------------------------------------------------------------------- paper books: the guard sees the whole jump


def test_hip3_guard_counts_the_relief_of_a_liquidated_leg(tmp_path: Path) -> None:
    """Both legs jump 100 -> 250: the marks cancel out, the capped loss of the short added 10% to the fund unseen."""
    start = carry_b._hip3(tmp_path, carry_b.US_DAY, [carry_b._mkt("xyz", 60.0), carry_b._mkt("io", 0.0)])["state"]
    jumped = [carry_b._mkt("xyz", 60.0, px=250.0), carry_b._mkt("io", 0.0, px=250.0)]
    held = carry_b._hip3(tmp_path, carry_b.US_DAY + H, jumped)
    assert held["state"]["nav_guard_triggered"] and held["trades"] == []
    assert held["state"]["equity_usd"] == pytest.approx(start["equity_usd"], abs=1.0)
    confirmed = carry_b._hip3(tmp_path, carry_b.US_DAY + 2 * H + 60_000, jumped)  # the same price an hour later is real
    assert [t["exit_reason"] for t in confirmed["trades"]] == ["split_margin_leg_liquidation"]


def test_cex_dex_guard_counts_the_relief_of_a_liquidated_leg(tmp_path: Path) -> None:
    assert _close_reasons(tmp_path / "a", px=150.0, cached_rate=None)[0] == ["split_margin_leg_liquidation"]  # +2%: plausible
    reasons, positions = _close_reasons(tmp_path / "b", px=250.0, cached_rate=None)  # +14% of the fund in one tick
    assert reasons == [] and "SOL" in positions
    assert json.loads((tmp_path / "b" / "state.json").read_text())["nav_guard_triggered"]


def test_cross_dex_guard_counts_the_relief_of_a_liquidated_pool() -> None:
    for relief, clamped in ((0.0, False), (9_000.0, True)):
        tick = SimpleNamespace(
            state={"equity_usd": 100_000.0}, cfg=SimpleNamespace(max_tick_nav_jump_pct=8.0, starting_capital_usd=1e5), ts_ms=NOW,
            prev_ms=NOW - H, tick_funding_usd=1.0, tick_basis_mtm_usd=0.0, tick_idle_yield_usd=0.0, positions={},
            venue_relief_by_coin={"SOL": relief},
        )  # fmt: skip
        cross_dex_guard(tick, {})  # type: ignore[arg-type]
        assert tick.nav_guard_triggered is clamped


def test_pt_loop_needs_a_known_amount_to_borrow() -> None:
    kw: dict[str, Any] = dict(
        pt_sym="PT-X", pt_chain="Ethereum", pt_group="g", pt_days=90.0, pt_liq=2.5e6, pt_implied=13.02, pt_drag=0.0, hyperlend_usdc_apy_pct=4.0,
        morpho_feusd_apy_pct=4.0, hyperlend_usdc_utilization_pct=None, hlp_apr_pct=10.0, verified_borrow_apr_pct=5.0,
    )  # fmt: skip
    allocatable = {usd: build_pendle_pt_loop_row_kwargs(**kw, verified_borrow_available_usd=usd)["allocatable"] for usd in (None, 1.0, 2e5)}  # type: ignore[index]
    assert allocatable == {None: False, 1.0: False, 2e5: True}


# --------------------------------------------------------------------------- prices, scanner, analytics


def _bus(at: dict[str, int]) -> MarketDataBus:
    """BTC and ETH arrive by ``allMids`` at T0; later messages of one channel at a time."""
    bus = MarketDataBus()
    bus.ws_connected = True
    bus.ingest_ws_message({"channel": "allMids", "data": {"mids": {"BTC": "60000", "ETH": "3000"}}}, now_ms=NOW)
    for channel, ts in at.items():
        data = {"mids": {"BTC": "60000", "ETH": "3000"}} if channel == "allMids" else {"coin": "ETH", "ctx": {"oraclePx": "3100"}}
        bus.ingest_ws_message({"channel": channel, "data": data}, now_ms=ts)
    return bus


def test_price_of_a_silent_channel_is_not_live() -> None:
    late = NOW + 290_000
    for channels, btc_live in (({"activeAssetCtx": late}, False), ({"activeAssetCtx": late, "allMids": late}, True)):
        raw = _bus(channels).snapshot(now_ms=late).to_dict()
        marks = _parse_snapshot(raw, now_ms=late, source="bus")
        assert marks.available and marks.price("ETH") == (3_100.0, True)
        assert marks.price("BTC") == ((60_000.0, True) if btc_live else (None, False))  # resent unchanged, it is live
        assert MarketDataSnapshot.from_dict(raw).price_ts_by_coin == raw["price_ts_by_coin"]


def test_payback_is_not_promised_for_a_clip_the_book_cannot_fill() -> None:
    def quote(px: float, rate_h: float) -> Any:
        return SimpleNamespace(mark_px=px, funding_apr_pct=rate_h * 876_000, funding_rate_h=rate_h)

    for size, filled in ((1.0, False), (1_000.0, True)):
        bundle = dict(
            leg_a_venue="hyperliquid", leg_b_venue="bybit", leg_a_label="HL", leg_b_label="Bybit", venue_label="Bybit", taker_rt_bps=20.0,
            q_a=quote(100.1, 1e-4), q_b=quote(100.0, 0.0), a_bids=[(100.1, size)], a_asks=[(100.11, size)], b_bids=[(99.99, size)],
            b_asks=[(100.0, size)], observed_at_utc="",
        )  # fmt: skip
        clip = LiveDeskService._evaluate_depth_clips("X", "bybit", bundle, eff_clip=10_000.0, short_hl=True)["clips"][1]
        assert clip["full_fill_ok"] is filled
        assert (clip["net_payback_taker_h"] is not None) is filled and (clip["net_payback_maker_h"] is not None) is filled


def test_one_read_of_the_venues_is_one_observation() -> None:
    svc = LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    hl, bybit, hl2, bybit2 = object(), object(), object(), object()
    streaks = [svc._record_spread_tick("BTC", "bybit", True, 40.0, legs=legs)[0] for legs in ((hl, bybit), (hl, bybit), (hl2, bybit), (hl2, bybit2))]
    assert streaks == [1, 1, 1, 2]


def _prices(bars: int = 480, coins: int = 6) -> pd.DataFrame:
    steps = np.random.default_rng(22).normal(0, 0.01, (bars, coins))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, 0)), columns=[f"C{i}" for i in range(coins)])


@pytest.mark.parametrize("drop_rows", [True, False])
def test_future_prices_are_found_whatever_the_generator_does_with_the_last_rows(drop_rows: bool) -> None:
    def leaky(close: pd.DataFrame, _rate: pd.DataFrame, _ntl: pd.DataFrame) -> pd.DataFrame:
        ahead = close.shift(-3) / close - 1.0
        return ahead.iloc[:-3] if drop_rows else ahead

    def causal(close: pd.DataFrame, _rate: pd.DataFrame, _ntl: pd.DataFrame) -> pd.DataFrame:
        return (close / close.shift(3) - 1.0).iloc[3:]  # drops its warm-up, which hides nothing

    px = _prices()
    assert rv.check_two_prefix_causality(leaky, px, px * 0, px * 0) > 1e-3
    assert rv.check_two_prefix_causality(causal, px, px * 0, px * 0) == 0.0


@pytest.mark.parametrize(
    ("path", "side", "drawdown"),
    [([1.0, 0.5, 0.5], 1.0, -50.05), ([1.0, 1.1, 1.1], 1.0, 0.0), ([1.0, 3.0, 3.0], -1.0, -100.0)],  # the short loses 200%
)
def test_drawdown_starts_from_the_initial_capital(path: list[float], side: float, drawdown: float) -> None:
    close = pd.DataFrame({"A": path})
    _, stats = rv.backtest_weight_matrix(close * 0 + side, close, close * 0)
    assert stats["max_dd_pct"] == pytest.approx(drawdown, abs=0.01)


def test_one_answer_has_one_return_for_a_window(tmp_path: Path) -> None:
    """The book ticked 90 minutes ago: 24 hours back from its last tick and from now are different ticks."""
    now = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    book = tmp_path / "hl_cex_dex_paper"
    book.mkdir()
    equity = [100_000.0 + 7.0 * i * i for i in range(60)]
    stamps = [now - 90 * 60_000 - (len(equity) - 1 - i) * H for i in range(len(equity))]
    pd.DataFrame({"tick_ms": stamps, "equity_usd": equity}).to_parquet(book / "ticks.parquet")
    (book / "state.json").write_text(json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": equity[-1]}), encoding="utf-8")
    payload = build_desk_analytics_payload(tmp_path, window="24h")
    row = next(r for r in payload["leaderboard"] if r["id"] == "cex_dex_paper")
    shares = payload["curves"]["cex_dex_paper"]["net_shares"]
    drawn = (shares[-1] / shares[0] - 1.0) * 100.0
    assert row["window_return_pct"] == row["metrics_by_window"]["24h"]["return_pct"] == pytest.approx(drawn, abs=1e-3)


# --------------------------------------------------------------------------- backups, scheduler, deploy, Doctor

data, _fast = backup_tests.data, backup_tests._fast


def _busy_book(monkeypatch: pytest.MonkeyPatch) -> None:
    real = db._copy_directory

    def copy(root: Path, directory: Path, *args: Any, **kw: Any) -> list[Path]:
        if directory.as_posix() == backup_tests.BOOK:
            raise db._LedgerBusy
        return real(root, directory, *args, **kw)

    monkeypatch.setattr(db, "_copy_directory", copy)


def test_incomplete_copy_is_restored_only_on_request(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _busy_book(monkeypatch)
    dest = tmp_path / "backups"
    assert backup_tests._backup(data, dest)["status"] == "partial"
    cli = __import__("scripts.ops.backup_hl_data", fromlist=["main"]).main
    assert cli(["--backup-dir", str(dest), "--verify"]) == 1
    assert "not copied: hl_cex_dex_paper/ (locked)" in capsys.readouterr().err
    assert cli(["--backup-dir", str(dest), "--restore-to", str(tmp_path / "no")]) == 1 and not (tmp_path / "no").exists()
    assert cli(["--backup-dir", str(dest), "--restore-to", str(tmp_path / "yes"), "--allow-partial"]) == 0
    assert (tmp_path / "yes" / "hl_autopilot" / "state.json").is_file()


def test_book_torn_by_its_writer_makes_the_copy_partial(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest, book = tmp_path / "backups", data / "hl_options_vrp_paper"
    book.mkdir()
    for name in ("a.json", "state.json"):
        (book / name).write_text('{"tick": 0}', encoding="utf-8")
    good = backup_tests._backup(data, dest)
    real_copy, writes = shutil.copy2, [0]

    def copy(src: Any, dst: Any) -> Any:
        result = real_copy(src, dst)
        if Path(src) == book / "a.json":
            writes[0] += 1
            for name in ("a.json", "state.json"):
                (book / name).write_text(json.dumps({"tick": writes[0], "pad": "x" * writes[0]}), encoding="utf-8")
        return result

    monkeypatch.setattr(db.shutil, "copy2", copy)
    torn = backup_tests._backup(data, dest, now=backup_tests.NOW + timedelta(days=1))
    assert torn["status"] == "partial" and "hl_options_vrp_paper" in torn["problems"][0]
    assert db.newest_archive(dest).name == good["archive"]


@pytest.mark.parametrize(("left_s", "runs"), [(60.0, 2), (0.3, 1)])
def test_retry_keeps_to_the_deadline_of_its_slot(tmp_path: Path, left_s: float, runs: int) -> None:
    calls: list[int] = []

    def runner(*_args: Any) -> int:
        calls.append(1)
        return 1 if len(calls) == 1 else 0

    job = replace(_job("micro_alpha_paper"), retries=1)
    worker = WorkerScheduler(data_dir=tmp_path, jobs=[job], telegram_enabled=False, runner=runner, readonly_retry_delay_s=0.5)
    worker.run_job(job, not_after_utc=datetime.now(tz=timezone.utc) + timedelta(seconds=left_s))
    assert len(calls) == runs
    entry = worker._state["micro_alpha_paper"]
    assert entry["state"] == ("ok" if runs == 2 else "failed")
    assert runs == 2 or "past the slot deadline" in entry["last_error"]


@pytest.mark.parametrize("lost", ["write", "read"])
def test_deploy_undoes_a_sha_whose_reply_was_lost(lost: str) -> None:
    old = "1" * 40

    class Client(deploy_tests._FakeDokployClient):
        failures = 1

        def _drop(self, what: str) -> None:
            if what == lost and self.failures and ("b" * 40) in self.env:
                self.failures = 0
                raise RuntimeError(f"Dokploy API call failed on {what}: TimeoutError")

        def get_compose(self, compose_id: str) -> dict[str, Any]:
            self._drop("read")
            return super().get_compose(compose_id)

        def update_compose_env(self, compose_id: str, env_text: str) -> None:
            super().update_compose_env(compose_id, env_text)
            self._drop("write")

    client = Client()
    with pytest.raises(RuntimeError, match="TimeoutError"):
        deploy_tests.mod.deploy_sha_to_dokploy(client, compose_id="c", sha="b" * 40)
    assert deploy_tests.mod.extract_env_var(client.env, "DEPLOY_SHA") == old and len(client.deployments) == 1


def test_deploy_does_not_undo_the_release_of_someone_else() -> None:
    class Client(deploy_tests._FakeDokployClient):
        def list_deployments(self, compose_id: str) -> list[dict[str, Any]]:
            self.env = self.env.replace("b" * 40, "c" * 40)
            raise RuntimeError("Dokploy is busy")

    client = Client()
    with pytest.raises(RuntimeError, match="busy"):
        deploy_tests.mod.deploy_sha_to_dokploy(client, compose_id="c", sha="b" * 40)
    assert deploy_tests.mod.extract_env_var(client.env, "DEPLOY_SHA") == "c" * 40


@pytest.mark.parametrize(
    ("age_min", "reason", "fresh", "stale"),
    [
        (100.0, "adverse_markout_pause", ["xyz:TSLA"], []),
        (301.0, "adverse_markout_pause", [], ["xyz:TSLA"]),  # by age alone: five hours, whatever paused the coin
        (2_103.3, "stale_calibration:2103.3m>180m", [], ["xyz:TSLA"]),
        (200.0, "stale_calibration:200.0m>180m", [], ["xyz:TSLA"]),  # stale for the quoting engine already
        (None, "missing_calibration", [], []),
    ],
)
def test_old_calibration_is_not_counted_as_fresh(age_min: float | None, reason: str, fresh: list[str], stale: list[str]) -> None:
    summary = {"paused": True, "pause_reason": reason, "calibration_age_min": age_min, "calibration_ok": True if age_min else None}
    health = build_mm_feature_health({"summaries": {"xyz:TSLA": summary}}, calibration={}, calibration_mtime_ms=None, now_ms=NOW)
    assert (health["calibrated_but_halted"], health["stale_calibrated_halted"]) == (fresh, stale)
