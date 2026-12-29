"""Regressions of the 2026-12-25 fund audit: market making (paper queue, calibration, Testnet session and its halt)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner
import websockets

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant import mm_testnet_ledger as mtl
from hl_quant.apps.low_latency_live_guard import extract_unconfirmed_cancel_orders
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.apps.mm_calibration.fitting import _fit_coin_tkan_model
from hl_quant.apps.mm_paper import tick as paper_tick
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.diagnostics.health_sla import build_mm_feature_health
from hl_quant.execution import mm_session, mm_testnet_halted
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter as VenueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.hl_lob_tkan import TemporalKANSplineForecaster
from scripts.analytics import run_hl_mm_testnet as testnet_cli
from tests.test_audit_dec24_mm import ADDR, COIN, QUEUE, QUOTED, T0, _seed, _tick
from tests.test_r3_domain_c_fixes import _book_snap, _mkt_snap

# --------------------------------------------------------------------------- 60s markout


@pytest.mark.parametrize("move_bps", [-60.0, 60.0])
def test_60s_markout_charges_the_move_that_caused_the_fill(tmp_path: Path, move_bps: float) -> None:
    """The mid jumped between two runs and swept a quote. If it then stands still, the 60s markout is the P&L of the fill."""
    _seed(tmp_path, QUOTED, observed_ms=T0 - 900_000)
    mid = 180.0 * (1 + move_bps / 1e4)
    first = _tick(tmp_path, mid, T0)
    assert first["adverse_fills_count"] == 1
    later = _tick(tmp_path, mid, T0 + 61_000)
    assert later["realized_60s_fills_count"] == 1
    assert later["realized_vw_markout_60s_bps"] == pytest.approx(first["vw_markout_5s_bps"], abs=0.05)
    assert later["realized_vw_markout_60s_bps"] < 0.0  # used to be the half-spread less the fee, always a gain


def test_markouts_of_the_previous_basis_are_set_aside_with_the_ones_before_them(tmp_path: Path) -> None:
    first_basis = {"reason": "fills priced at the quote of the previous run", "vw_markout_60s_bps": -11.1, "fills_count": 147}
    _seed(tmp_path, {
        **QUOTED, "arrival_progress": 0.0, "markout_60s_basis": "live_quote_v2", "fills_count": 104,
        "vw_markout_60s_bps": 5.1, "synthetic_vw_markout_60s_bps": -10.9, "realized_vw_markout_60s_bps": 5.1,
        "realized_60s_fills_count": 3, "realized_60s_superseded": first_basis, "vw_markout_5s_bps": 0.6,
        "vw_markout_1s_bps": 2.0, "cum_spread_capture_usd": 1.0,
    })
    out = _tick(tmp_path, 180.0, T0)
    assert out["markout_60s_source"] == "synthetic_sqrt_fallback"
    assert out["vw_markout_60s_bps"] == pytest.approx(-10.9, abs=0.01)
    aside = out["realized_60s_superseded"]
    assert (aside["vw_markout_60s_bps"], aside["fills_count"], aside["earlier"]) == (5.1, 3, first_basis)
    assert aside["reason"] != first_basis["reason"]


def test_one_measured_fill_does_not_speak_for_the_whole_coin(tmp_path: Path) -> None:
    row = {
        "coin": COIN, "fills_count": 104, "vw_markout_5s_bps": 0.6, "inventory_usd": 0.0, "maker_fee_bps": 0.3,
        "vw_markout_60s_bps": 7.0, "realized_vw_markout_60s_bps": 7.0, "realized_60s_fills_count": 1,
        "markout_60s_source": "realized_60s", "synthetic_vw_markout_60s_bps": -10.9,
    }
    doc = {"observed_at_ms": T0, "active_universe": [COIN], "summaries": {COIN: row}}
    (tmp_path / QUEUE).mkdir()
    (tmp_path / QUEUE / "summary.json").write_text(json.dumps(doc))
    expected = (7.0 + 103 * -10.9) / 104
    # The allocator refuses the sleeve while this is not positive; one lucky fill used to lift it to +7.
    assert collect_desk_sleeve_metrics(tmp_path)["mm_as_sleeve"]["avg_markout_60s_bps"] == pytest.approx(expected, abs=0.001)
    tiers = build_mm_feature_health(doc)["fee_tier_breakdown"]
    assert tiers["hip3_growth_0_3bps"]["vw_markout_60s_bps"] == pytest.approx(expected, abs=0.01)
    row["realized_60s_fills_count"] = 104  # all of them measured
    (tmp_path / QUEUE / "summary.json").write_text(json.dumps(doc))
    assert collect_desk_sleeve_metrics(tmp_path)["mm_as_sleeve"]["avg_markout_60s_bps"] == 7.0


# --------------------------------------------------------------------------- calibration and paper fills


@pytest.mark.parametrize("depth_bps", [2.2, 2.6])
def test_calibration_is_not_accepted_on_a_single_trade(depth_bps: float) -> None:
    """One touch and one imputed zero make a perfect line: R^2 = 1.0 with a kappa set by the depth grid."""
    ts = np.arange(0, 300_000, 1_000) + T0
    book = pd.DataFrame({"recv_ms": ts, "book_time_ms": ts, "best_bid": 100 * (1 - 1.5e-4), "best_ask": 100 * (1 + 1.5e-4)})
    trade = {"recv_ms": int(ts[61]), "trade_time_ms": int(ts[61]), "px": 100 * (1 + depth_bps / 1e4), "sz": 1.0, "side": "buy"}
    res = mm.calibrate_as_arrival_intensity(
        book, pd.DataFrame([trade]), coin="io:X", horizon_sec=5.0, window_sec=5.0, maker_fee_bps=0.3, is_growth_mode=True
    )
    assert res.r2_fit > 0.5 and res.toxic_at_calibration is False
    assert res.calibration_ok is False and res.calibration_reject_reason == "insufficient_fit_points:1<4"


def test_paper_arrivals_use_the_calibrated_curve_only(tmp_path: Path) -> None:
    """The calibrated intercept was multiplied by the slope of another line (``ewma_kappa``, 1 / spread between fills)."""
    _seed(tmp_path, {**QUOTED, "arrival_progress": 0.0, "ewma_kappa": 0.05})
    out = _tick(tmp_path, 180.0, T0)
    calibrated = 2.0 * 0.08 * math.exp(-0.4 * out["avg_half_spread_bps"]) * 0.4  # both sides, 400 ms since the last tick
    assert out["arrival_progress"] == pytest.approx(calibrated, rel=0.01)


def test_lead_lag_needs_a_move_of_the_reference(tmp_path: Path) -> None:
    """The sibling mark is read every 10 s and a run takes 4: against a frozen mark our own mid looked like a lead."""
    _seed(tmp_path, {**QUOTED, "arrival_progress": 0.0})
    ticks = [(180.0, 180.0), (180.05, 180.0), (180.05, 180.09)]  # (our mid, the reference)
    rows = [_tick(tmp_path, mid, T0 + 1_500 * i, cex_mids={COIN: ref}) for i, (mid, ref) in enumerate(ticks)]
    assert [r["lead_active"] for r in rows] == [True] * 3
    assert rows[1]["lead_impulse_bps"] == 0.0 and rows[1]["lead_pulls_count"] == 0 and rows[1]["last_bid_px"] is not None
    # A real move of the reference counts net of our own since it was last seen: 5.0 - 2.8 bps.
    assert rows[2]["lead_impulse_bps"] == pytest.approx(2.2, abs=0.05) and rows[2]["lead_pulls_count"] == 1
    # The next run finds the reference where it was, but the basis is 15 minutes old: it starts anew, or the first real
    # move of that run would be taken for basis drift.
    later = T0 + 900_000
    assert _tick(tmp_path, 180.3, later, cex_mids={COIN: 180.09})["lead_impulse_bps"] == 0.0
    assert _tick(tmp_path, 180.3, later + 1_500, cex_mids={COIN: 180.18})["lead_impulse_bps"] == pytest.approx(5.0, abs=0.05)


def test_rejected_hip3_tkan_model_predicts_zero_after_a_reload() -> None:
    ts = np.arange(300) * 1_000 + T0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        mid = 100.0 * np.exp(np.cumsum(rng.normal(0.3, 1.0, 300)) / 1e4)  # a drifting market: the mean move is the bias
        fit = _fit_coin_tkan_model(pd.DataFrame({
            "book_time_ms": ts, "best_bid": mid * (1 - 2e-4), "best_ask": mid * (1 + 2e-4),
            "bid_sz1": rng.uniform(1, 9, 300), "ask_sz1": rng.uniform(1, 9, 300), "imbalance5": rng.uniform(-1, 1, 300),
        }), COIN)
        assert fit is not None
        if fit["fit_meta"]["holdout_ic"] <= 0.0:
            break
    assert fit["fit_meta"]["holdout_ic"] <= 0.0
    loaded = TemporalKANSplineForecaster.from_dict(json.loads(json.dumps(fit)))
    assert loaded.predict_one([0.4, -0.2, 0.5, 4.0] * 3) == 0.0


def test_inverted_book_is_not_quoted() -> None:
    book = mm.L2BookSnapshot("ETH", T0, 100.10, 100.00, 5.0, 5.0, 0.0, 100.05, 100.05, -10.0)
    dec = mm.compute_as_quotes(book, ex.AssetSpec("ETH", 4, 25), inventory_sz=0.0, sigma_tau_bps=5.0, params=mm.ASParams())
    assert dec.halt_reason == "invalid_book_prices" and dec.bid_px is None and dec.ask_px is None


# --------------------------------------------------------------------------- paper tick


def _run_paper_tick(root: Path, *, persistent_ws: bool = False) -> None:
    paper_tick.run_mm_paper_tick(
        data_root=root, out_subdir=QUEUE, coins=COIN, hip3_growth_mode=True, maker_fee_bps=1.5, hip3_growth_only=None,
        min_book_spread_bps=1.2, exclude_compressed_majors=None, max_calibration_age_hours=3.0,
        require_fresh_calibration=False, max_quoting_half_spread_book_mult=6.0, max_quoting_half_spread_hard_cap_bps=20.0,
        refresh_cycles=4, refresh_interval_sec=0.05, persistent_ws=persistent_ws, ws_duration_sec=1.0, quote_refresh_ms=350.0,
        state_flush_sec=5.0, adverse_pause_cooldown_min=60.0, us_open_toxicity_mult=2.5, mm_v31_hip3_growth=True,
        pause_on_us_open_equities=True, pause_on_weekend_equities=False, require_book_half_spread_ge_calibrated=False,
        enable_btc_dvol_guard=False, asset_vol_warn_sigma_1s_bps=10.0, asset_vol_halt_sigma_1s_bps=18.0,
        asia_toxicity_mult=1.5, weekend_spread_mult=1.0, max_quote_age_sec=2.0, bootstrap_missing_calibration=False,
        gamma=0.14, fast_scratch_age_sec=12.0,
    )


@pytest.fixture
def offline_paper_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_tick, "_fetch_hip3_markets_safe", lambda *_a, **_k: [])
    monkeypatch.setattr(paper_tick, "resolve_relevant_hip3_dexes", lambda *_a, **_k: ("xyz",))
    monkeypatch.setattr(paper_tick, "fetch_cex_bbo_mids", lambda *_a, **_k: {})
    monkeypatch.setattr(paper_tick, "fetch_hip3_lead_reference_mids", lambda *_a, **_k: {COIN: 180.0})
    monkeypatch.setattr(paper_tick, "fetch_mm_funding_apr_by_coin", lambda *_a, **_k: {})
    monkeypatch.setattr(paper_tick, "warm_up_tkan_micro_burst", lambda *_a, **_k: 0)


@pytest.mark.usefixtures("offline_paper_tick")
@pytest.mark.parametrize("unreadable", [False, True])
def test_persistent_ws_loop_stops_when_the_breaker_trips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: bool) -> None:
    breaker = tmp_path / "circuit_breaker.json"
    stopped: list[bool] = []

    async def ws_loop(_root: Path, *, stop_event: asyncio.Event, **_k: Any) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        assert not stop_event.is_set()
        now_ms = int(time.time() * 1000)
        reasons = [{"code": "h6_critical_stress", "detail": "test"}]
        if unreadable:
            monkeypatch.setattr(paper_tick, "fund_entry_halt", lambda *_a: 1 / 0)
        breaker.write_text(json.dumps({"tripped": True, "severity": "halted", "reasons": reasons, "evaluated_at_ms": now_ms}))
        await asyncio.wait_for(stop_event.wait(), timeout=5.0)
        stopped.append(True)
        return {}

    monkeypatch.setattr(paper_tick, "WS_BREAKER_POLL_SEC", 0.01)
    monkeypatch.setattr(paper_tick.mm, "run_mm_paper_ws_loop", ws_loop)
    _run_paper_tick(tmp_path, persistent_ws=True)
    assert stopped == [True]


def test_failed_paper_flush_keeps_its_rows_for_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Socket:
        n = 0

        async def __aenter__(self) -> Socket:
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def send(self, _msg: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(0.05)
            Socket.n += 1
            px = 50.0 + 0.01 * (Socket.n % 7)
            levels = [[{"px": f"{px - 0.02:.4f}", "sz": "22"}], [{"px": f"{px + 0.02:.4f}", "sz": "4"}]]
            return json.dumps({"channel": "l2Book", "data": {"coin": "io:NBIS", "time": int(time.time() * 1000), "levels": levels}})

    flush, calls = mm._flush_mm_paper_state_atomic, []

    def flaky(out_dir: Path, **kwargs: Any) -> None:
        calls.append(kwargs["write_parquet"])
        if len(calls) == 2:
            raise OSError("disk full")
        flush(out_dir, **kwargs)

    monkeypatch.setattr(websockets, "connect", lambda *_a, **_k: Socket())
    monkeypatch.setattr(mm, "_flush_mm_paper_state_atomic", flaky)
    asyncio.run(mm.run_mm_paper_ws_loop(
        tmp_path, coins=("io:NBIS",), params=mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True), duration_sec=2.2,
        state_flush_sec=0.5, parquet_flush_sec=0.5,
    ))
    assert len(calls) >= 4 and all(calls)
    assert len(pd.read_parquet(tmp_path / QUEUE / "ticks.parquet")) == len(calls)
    assert "mm_paper_state_flush_failed: OSError" in caplog.text


# --------------------------------------------------------------------------- cancel replies


def _reply(response: Any, **extra: Any) -> list[dict[str, Any]]:
    return [{"mode": "testnet_live", "coin": "BTC", "oid": 1, "response": response, **extra}]


def _statuses(*statuses: Any) -> dict[str, Any]:
    return {"status": "ok", "response": {"type": "cancel", "data": {"statuses": list(statuses)}}}


UNREADABLE = _reply({"error": "Could not parse JSON: <html>"})  # what the SDK returns for HTTP 200 with a broken body
GONE = {"error": "Order was never placed, already canceled, or filled."}
TWO = {"requests": [{"coin": "BTC", "oid": 1}, {"coin": "BTC", "oid": 2}]}


@pytest.mark.parametrize(
    ("reply", "ok", "gone"),
    [
        (_reply(_statuses("success")), True, False),
        (_reply(_statuses("success", "success"), **TWO), True, False),
        (_reply(_statuses(GONE)), False, True),
        (_reply(_statuses("success", GONE), **TWO), False, True),
        (UNREADABLE, False, False),
        (_reply(_statuses()), False, False),
        (_reply({"status": "ok", "response": {"type": "default"}}), False, False),
        (_reply(None), False, False),
        (_reply(_statuses("success"), **TWO), False, False),  # the second order was not mentioned
        (_reply(_statuses(GONE), **TWO), False, False),
        (_reply({"status": "err", "response": "Too many cumulative requests"}), False, False),
        ([None], False, False),
        ([], False, False),
        ([{"mode": "dry_run", "status": "simulated_cancel"}], True, False),
    ],
)
def test_cancel_counts_only_when_every_order_is_confirmed(reply: Any, ok: bool, gone: bool) -> None:
    assert mm._cancel_response_ok(reply) is ok
    assert mm._cancel_response_confirmed_gone(reply) is gone


def test_low_latency_cancel_without_a_status_is_not_confirmed() -> None:
    no_status = _reply({"status": "ok", "response": {"type": "default"}})
    assert extract_unconfirmed_cancel_orders([(1, "c1")], no_status) == [(1, "c1")]
    assert extract_unconfirmed_cancel_orders([(1, "c1")], UNREADABLE) == [(1, "c1")]
    assert extract_unconfirmed_cancel_orders([(1, "c1")], _reply(_statuses("success"))) == []


class _UnreadableCancels:
    def __init__(self) -> None:
        self.placed, self.cancels = 0, 0

    def cancel_all_open_orders(self, _orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancels += 1
        return UNREADABLE

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        self.placed += len(orders)
        return [{"response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 100 + self.placed}}]}}}}]


def test_unreadable_cancel_neither_stacks_quotes_nor_forgets_them_on_a_halt() -> None:
    venue = _UnreadableCancels()
    active = {"BTC": {"buy": {"oid": 1, "px": 100.0, "sz": 1.0, "reduce_only": False}}}
    for i, px in enumerate((99.0, 98.0, 97.0)):
        dec: Any = SimpleNamespace(bid_px=px, bid_sz=1.0, bid_reduce_only=False, ask_px=None, ask_sz=0.0, ask_reduce_only=False)
        asyncio.run(mm._sync_coin_quotes_atomic(
            "BTC", dec, active["BTC"], {1}, venue, mid_px=100.0, params=mm.ASParams(), recv_ms=i, audit_log_path=None,
            prefer_explicit_cancel=True, execute_live=True,
        ))
    assert (venue.placed, venue.cancels, active["BTC"]["buy"]["oid"]) == (0, 3, 1)
    stats: dict[str, Any] = {"BTC": {"halt_events": [], "api_attempts": 0, "cancelled": 0}}
    for _ in range(2):
        asyncio.run(mm_testnet_halted.cancel_active_orders_for_cb_halt(
            ["BTC"], active, stats, {}, venue, "circuit_breaker:x", 0.0,
            cancel_ok_fn=mm._cancel_response_ok, cancel_gone_fn=mm._cancel_response_confirmed_gone,
        ))
    assert venue.cancels == 5 and active["BTC"]["buy"]["oid"] == 1 and stats["BTC"]["cancelled"] == 0


# --------------------------------------------------------------------------- live Testnet session

RATE_LIMITED = "Too many cumulative requests sent (109157 > 108087) for cumulative volume traded $98088.57."


class _Exchange:
    """Testnet double: quotes rest until ``refusing`` is set, then every new order is over the address budget."""

    def __init__(self) -> None:
        self.refusing, self.oid, self.open, self.sent = False, 0, {}, []  # type: ignore[var-annotated]
        self.fills: list[dict[str, Any]] | None = []  # ``None``: the request fails
        self.positions: list[dict[str, Any]] = []
        self.refusal = RATE_LIMITED
        self.cancels_unreadable = False
        self.pulled: list[list[str]] = []  # sides taken off by each cancel request

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["type"] == "userFills" and self.fills is None:
            return httpx.Response(502)
        levels = [[{"px": "89990", "sz": "5"}], [{"px": "90010", "sz": "5"}]]
        answers: dict[str, Any] = {
            "clearinghouseState": {"assetPositions": self.positions, "marginSummary": {"accountValue": "330"}},
            "spotClearinghouseState": {"balances": []},
            "openOrders": [{"oid": oid, **row} for oid, row in self.open.items()],
            "userFills": self.fills,
            "meta": {"universe": [{"name": c, "szDecimals": 5, "maxLeverage": 40} for c in ("BTC", "ETH")]},
            "l2Book": {"coin": body.get("coin"), "time": int(time.time() * 1000), "levels": levels},
            "userNonFundingLedgerUpdates": [{"delta": {"type": "deposit", "usdc": "350"}}],
        }
        return httpx.Response(200, json=answers.get(body["type"], []))

    def _place(self, orders: list[ex.PlannedOrder], kind: str) -> list[dict[str, Any]]:
        self.sent.append((kind, orders[0].coin))
        if self.refusing:
            return [{"mode": "testnet_live", "response": _statuses({"error": self.refusal})} for _ in orders]
        out = []
        for o in orders:
            self.oid += 1
            self.open[self.oid] = {"coin": o.coin, "side": "B" if o.side == "buy" else "A", "limitPx": str(o.limit_px), "sz": str(o.sz)}
            out.append({"mode": "testnet_live", "response": _statuses({"resting": {"oid": self.oid}})})
        return out

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        return self._place(orders, "place")

    def cancel_all_open_orders(self, orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.sent.append(("cancel", orders[0]["coin"]))
        if self.cancels_unreadable:
            return UNREADABLE
        self.pulled.append([self.open[int(o["oid"])]["side"] for o in orders if int(o["oid"]) in self.open])
        return _reply(_statuses(*["success" if self.open.pop(int(o["oid"]), None) else GONE for o in orders]), requests=orders)

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.sent.append((f"ioc {order.side} {order.sz} reduce_only={order.reduce_only}", order.coin))
        self.positions = []
        return {"mode": "testnet_live", "response": _statuses({"filled": {"totalSz": str(order.sz), "avgPx": str(order.limit_px), "oid": 999}})}

    def schedule_cancel(self, _trigger_ms: int | None) -> dict[str, Any]:
        text = f"Cannot set scheduled cancel time until enough volume traded. User: {ADDR}"
        return {"mode": "testnet_live", "response": {"status": "err", "response": text}}

    def set_leverage(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        return {}


def _bbo(coin: str, px: float) -> dict[str, Any]:
    sides = [{"px": str(px), "sz": "1"}, {"px": str(px + 10), "sz": "1"}]
    return {"channel": "bbo", "data": {"coin": coin, "time": int(time.time() * 1000), "bbo": sides}}


def _session(venue: _Exchange, coins: list[str], min_action_interval_ms: int = 0, **kwargs: Any) -> dict[str, Any]:
    with httpx.Client(transport=httpx.MockTransport(venue.handler)) as client:
        return asyncio.run(mm.run_multi_coin_mm_ws_session(
            coins, venue, account_address=ADDR, execute_live=True, client=client,  # type: ignore[arg-type]
            min_action_interval_ms=min_action_interval_ms, params=mm.ASParams(base_order_usd=30.0), **kwargs,
        ))


def test_address_rate_limit_pauses_every_coin_but_a_shock_still_pulls_quotes() -> None:
    venue = _Exchange()

    def messages() -> Any:
        yield _bbo("ETH", 90_000)
        venue.refusing = True
        for i in range(20):  # moves enough for a new quote on every message
            yield _bbo("BTC", 90_000 + 40 * (i % 2))
        yield {"channel": "cexLead", "data": {"coin": "ETH", "mid": 90_005.0}}
        yield _bbo("ETH", 90_000)
        yield {"channel": "cexLead", "data": {"coin": "ETH", "mid": 90_095.0}}  # +10 bps on Binance
        yield _bbo("ETH", 90_000)

    btc = _session(venue, ["BTC", "ETH"], ws_messages=messages())["summaries"]["BTC"]
    assert venue.sent == [("place", "ETH"), ("place", "BTC"), ("cancel", "ETH")]  # it used to be 20 packets for BTC
    assert btc.halt_events.count("address_rate_limited") == 1 and btc.rate_limit_throttles == 19


def test_refused_order_waits_for_the_action_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an accepted order used to start the interval: a refused one was sent again with the next book message."""
    venue = _Exchange()
    venue.refusing, venue.refusal = True, "Post only order would have immediately matched, bbo was 89990@90010."

    class Socket:
        async def __aenter__(self) -> Socket:
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def send(self, _msg: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(0.02)
            return json.dumps(_bbo("BTC", 90_000))

    monkeypatch.setattr(websockets, "connect", lambda *_a, **_k: Socket())
    out = _session(
        venue, ["BTC"], min_action_interval_ms=400, duration_sec=1.0, enable_lead_lag=False, enable_dead_man_switch=False
    )["summaries"]["BTC"]
    assert out.ticks_observed > 15 and 1 <= venue.sent.count(("place", "BTC")) <= 3
    assert "address_rate_limited" not in out.halt_events


def test_rate_limit_pause_still_pulls_a_side_the_model_has_dropped() -> None:
    venue = _Exchange()

    def messages() -> Any:
        yield _bbo("BTC", 90_000)
        venue.refusing = True
        yield _bbo("ETH", 90_000)  # refused: the pause starts for the whole address
        bid = next(oid for oid, row in venue.open.items() if row["side"] == "B")
        fill = {"coin": "BTC", "oid": bid, "side": "B", "px": "90000", "sz": "0.0012", "tid": 1, "time": int(time.time() * 1000)}
        yield {"channel": "userFills", "data": {"fills": [fill]}}  # partly filled up to the inventory limit
        yield _bbo("BTC", 90_000)

    _session(venue, ["BTC", "ETH"], ws_messages=messages())
    assert venue.sent[:3] == [("place", "BTC"), ("place", "ETH"), ("cancel", "BTC")]
    assert venue.pulled[0] == ["B"]  # the bid does not wait for the pause to end, the unloading ask stays


def test_refused_dead_man_switch_is_reported_and_quoting_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    venue = _Exchange()
    out = _session(venue, ["BTC"], ws_messages=[_bbo("BTC", 90_000)], enable_dead_man_switch=True)["summaries"]["BTC"]
    assert out.dead_man_refreshes == 0 and out.quotes_placed == 2
    (event,) = out.halt_events
    assert event.startswith("dead_man_switch_refused:Cannot set scheduled cancel time") and ADDR not in event
    assert "mm_dead_man_switch_refused: Cannot set" in caplog.text


@pytest.mark.parametrize(
    ("reply", "refusal"),
    [({"status": "ok"}, None), ({"mode": "testnet_live", "response": {"status": "ok", "response": {"type": "default"}}}, None),
     ({"mode": "testnet_live", "response": {"status": "err", "response": "no"}}, "no"), (None, "invalid_response:NoneType"),
     ({"mode": "testnet_live", "response": {"error": "Could not parse JSON"}}, "unrecognized reply")],
)
def test_dead_man_switch_is_armed_only_on_an_explicit_ok(reply: Any, refusal: str | None) -> None:
    assert mm_session.arm_dead_man_switch(SimpleNamespace(schedule_cancel=lambda _t: reply), T0) == refusal


@pytest.mark.parametrize(("told_before_the_drop", "rest_down_too"), [(True, False), (False, False), (False, True)])
def test_reconnect_holds_quotes_while_a_fill_is_missing(
    monkeypatch: pytest.MonkeyPatch, told_before_the_drop: bool, rest_down_too: bool
) -> None:
    """A bid was filled around a socket drop and ``userFills`` lags: the next quote must not use the old inventory."""
    venue = _Exchange()
    connections: list[int] = []
    sent_before_drop: list[int] = []

    class Socket:
        def __init__(self) -> None:
            connections.append(1)
            self.n = 0
            venue.fills = []

        async def __aenter__(self) -> Socket:
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def send(self, _msg: str) -> None:
            return None

        async def recv(self) -> str:
            self.n += 1
            await asyncio.sleep(0.02)
            if len(connections) > 1 or self.n == 1:
                return json.dumps(_bbo("BTC", 90_000 if len(connections) == 1 else 90_040))
            if self.n == 2:
                bid = next(oid for oid, row in venue.open.items() if row["side"] == "B")
                venue.open.pop(bid)
                if told_before_the_drop:
                    upd = {"order": {"coin": "BTC", "oid": bid, "sz": "0.0"}, "status": "filled"}
                    return json.dumps({"channel": "orderUpdates", "data": [upd]})
            sent_before_drop.append(len(venue.sent))
            if rest_down_too:
                venue.fills = None
            raise ConnectionResetError("drop")

    monkeypatch.setattr(websockets, "connect", lambda *_a, **_k: Socket())
    out = _session(venue, ["BTC"], duration_sec=1.2, enable_lead_lag=False, enable_dead_man_switch=False)["summaries"]["BTC"]
    assert len(connections) == 2 and out.ticks_observed > 3
    assert "unsynced_order_fill_pending" in out.halt_events
    assert ("place", "BTC") not in venue.sent[sent_before_drop[0]:]


@pytest.mark.parametrize("unreadable", [False, True])
def test_session_does_not_quote_over_an_old_order_it_could_not_cancel(unreadable: bool, caplog: pytest.LogCaptureFixture) -> None:
    """Nothing tracks an order of the previous session: quotes on top of it would double the exposure."""
    venue = _Exchange()
    venue.cancels_unreadable = unreadable
    venue.open = {7: {"coin": "BTC", "side": "B", "limitPx": "80000", "sz": "0.001"}}
    out = _session(venue, ["BTC"], ws_messages=[_bbo("BTC", 90_000)], close_inherited=True)["summaries"]["BTC"]
    assert out.quotes_placed == (0 if unreadable else 2)
    assert ("init_clearinghouse_unavailable" in out.halt_events) is unreadable
    assert ("mm_inherited_orders_may_still_rest count=1" in caplog.text) is unreadable


# --------------------------------------------------------------------------- halted Testnet MM


@pytest.fixture
def halted_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[_Exchange, list[Any], Path]:
    venue, built = _Exchange(), []  # type: ignore[var-annotated]
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "1" * 40)
    monkeypatch.setenv("HL_MM_TESTNET_ACCOUNT_ADDRESS", ADDR)
    monkeypatch.setenv("HL_MM_TESTNET_PRIVATE_KEY", "test-only")
    monkeypatch.setattr(testnet_cli, "_load_dotenv", lambda *_a, **_k: None)

    def build(*args: Any, **kwargs: Any) -> _Exchange:
        built.append((args[1], kwargs))
        return venue

    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", build)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **_k: real_client(transport=httpx.MockTransport(venue.handler)))
    out_dir = tmp_path / "hl_mm_testnet_live"
    out_dir.mkdir()
    halt = {"halted": True, "halt_reason": "drawdown 5.12% >= 5.00%", "pnl_usd": -17.7, "peak_pnl_usd": 0.2}
    (out_dir / mtl.LEDGER_FILE).write_text(json.dumps(halt))
    return venue, built, out_dir


def _run_halted(out_dir: Path, *extra: str) -> dict[str, Any]:
    res = CliRunner().invoke(testnet_cli.app, ["--coins", "BTC", "--execute-testnet", "--output-dir", str(out_dir), *extra])
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_halted_maker_closes_a_leftover_position_and_stays_halted(halted_cli: tuple[_Exchange, list[Any], Path]) -> None:
    venue, built, out_dir = halted_cli
    short = {"position": {"coin": "BTC", "szi": "-0.00909", "positionValue": "440"}}
    venue.positions = [short]
    venue.open = {7: {"coin": "BTC", "side": "B", "limitPx": "80000", "sz": "0.001"}}
    assert _run_halted(out_dir)["open_positions_count"] == 1 and venue.sent == []  # only with --flatten-on-exit
    out = _run_halted(out_dir, "--flatten-on-exit")
    assert venue.sent == [("cancel", "BTC"), ("ioc buy 0.00909 reduce_only=True", "BTC")]
    assert built == [(ADDR, {"require_agent_wallet": True})]
    assert (out["status"], out["leftovers"], out["open_positions_count"]) == ("halted", "close_attempted", 0)
    assert "ws_inherited_ioc" in (out_dir / "mm_audit.jsonl").read_text()
    again = _run_halted(out_dir, "--flatten-on-exit")  # nothing left: no adapter, no orders, still halted
    assert len(built) == 1 and len(venue.sent) == 2 and "leftovers" not in again
    assert mtl.is_halted(out_dir) == (True, "drawdown 5.12% >= 5.00%")


def test_halted_maker_reports_a_position_it_could_not_close(
    halted_cli: tuple[_Exchange, list[Any], Path], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    venue, _built, out_dir = halted_cli
    venue.positions = [{"position": {"coin": "BTC", "szi": "0.01", "positionValue": "900"}}]

    def no_key(*_a: Any, **_k: Any) -> Any:
        raise ValueError("no agent wallet")

    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", no_key)
    out = _run_halted(out_dir, "--flatten-on-exit")
    assert (out["leftovers"], out["open_positions_count"]) == ("close_failed", 1)
    assert "mm_halted_with_open_position count=1" in caplog.text


def test_halted_maker_reports_an_order_it_could_not_cancel(halted_cli: tuple[_Exchange, list[Any], Path]) -> None:
    venue, _built, out_dir = halted_cli
    venue.cancels_unreadable = True
    venue.open = {7: {"coin": "BTC", "side": "B", "limitPx": "80000", "sz": "0.001"}}
    assert _run_halted(out_dir, "--flatten-on-exit")["leftovers"] == "close_failed"
    venue.cancels_unreadable = False  # the next run tries again
    assert _run_halted(out_dir, "--flatten-on-exit")["leftovers"] == "close_attempted" and venue.open == {}


def test_reset_during_a_ledger_update_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = {"halted": True, "halt_reason": "drawdown", "pnl_usd": -20.0, "peak_pnl_usd": 0.2}  # 5.8% of the net flows
    (tmp_path / mtl.LEDGER_FILE).write_text(json.dumps(ledger))
    operator = threading.Thread(target=lambda: mtl.reset_halt(tmp_path, now_ms=T0))

    def post(body: dict[str, Any]) -> Any:
        if body["type"] == "userFillsByTime":  # the update has read the old ledger; the operator resets the halt now
            operator.start()
            operator.join(timeout=0.3)
        return {
            "clearinghouseState": {"marginSummary": {"accountValue": "330"}, "assetPositions": []},
            "spotClearinghouseState": {"balances": []},
            "userNonFundingLedgerUpdates": [{"delta": {"type": "deposit", "usdc": "350"}}],
        }.get(body["type"], [])

    monkeypatch.setattr(mtl, "_testnet_post", lambda _http: post)
    mm_testnet_halted.refresh_ledger(tmp_path, ADDR, 5.0)
    operator.join(timeout=5.0)
    assert mtl.is_halted(tmp_path) == (False, "")
    assert mtl.update_mm_testnet_ledger(tmp_path, address=ADDR, now_ms=T0, post=lambda b: [] if b["type"] == "userFillsByTime" else post(b))["halted"] is False


# --------------------------------------------------------------------------- low-latency runner


def test_lost_order_reply_does_not_leave_orphans_in_the_book() -> None:
    """The send times out after the venue took the orders: they are found on the account and cancelled before new quotes."""

    class Venue(ex.DryRunAdapter):
        api_url = ex.TESTNET_API_URL

        def __init__(self) -> None:
            super().__init__()
            self.book: dict[int, str] = {}
            self.cloids: dict[int, str | None] = {}
            self.placements = 0

        def fetch_account(self, ts_ms: int | None = None) -> ex.AccountSnapshot:
            return ex.AccountSnapshot(
                equity_usd=1000.0, free_margin_usd=1000.0, positions_sz={},
                open_orders=[{"coin": c, "oid": oid, "side": "B", "cloid": self.cloids[oid]} for oid, c in self.book.items()],
                observed_at_ms=int(ts_ms or 0),
            )

        def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
            self.placements += 1
            out = []
            for o in orders:
                oid = 10 * self.placements + len(out)
                self.book[oid], self.cloids[oid] = o.coin, o.cloid
                out.append({"mode": "testnet_live", "response": _statuses({"resting": {"oid": oid}})})
            if self.placements == 2:
                raise TimeoutError("read timeout")
            return out

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            for o in open_orders:
                self.book.pop(int(o["oid"]), None)
            return _reply(_statuses(*["success"] * len(open_orders)), requests=open_orders)

    venue = Venue()
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, hip3_growth_only=False, max_quote_age_ms=1000.0, max_feed_stale_ms=2000.0),
        mm_coins=["ETH", "SOL"], execution_core=ExecutionCore(adapter=VenueAdapter(venue), strategy_id="t"),
    )
    for i in range(3):
        ts = T0 + 50 * i
        runner.on_snapshot(_mkt_snap(i + 1, ts, {"ETH": _book_snap("ETH", 2000.0, ts), "SOL": _book_snap("SOL", 100.0, ts)}), now_ms=ts)
    tracked = {oid for q in runner.active_quotes.values() for oid in q["oids"]}
    assert set(venue.book) == tracked and set(venue.book.values()) == {"ETH", "SOL"}
    assert venue.placements == 4  # ETH, SOL (lost), and both again after the account was read
