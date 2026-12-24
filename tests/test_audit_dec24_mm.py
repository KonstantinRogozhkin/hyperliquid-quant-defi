"""Regressions of the 2026-12-24 fund audit: market making (Testnet sessions, paper queue, signals)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_liquidation_and_funding_alpha as lfa
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant import mm_testnet_ledger as mtl
from hl_quant.apps.mm_paper.universe import load_liq_cascade_biases
from hl_quant.execution import mm_session
from hl_quant.hl_lob_tkan import TemporalKANSplineForecaster
from scripts.analytics import run_hl_liquidation_and_funding_alpha as liq_cli

ADDR = "0x" + "a" * 40
SRC = Path(mm.__file__).resolve().parents[1]


# --------------------------------------------------------------------------- live Testnet session

_SIGTERM_CHILD = """
import asyncio, json, sys, time
import httpx, websockets
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec

log = open(sys.argv[1], "a", buffering=1)
OK = {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 1}}]}}}

class Stub:
    def place_bulk_alo_orders(self, orders):
        log.write("place\\n"); return [{"status": "ok", "response": OK} for _ in orders]
    def modify_bulk_alo_orders(self, mods): return [{"status": "ok", "response": OK} for _ in mods]
    def cancel_all_open_orders(self, orders, fast=False):
        log.write("cancel\\n")
        return [{"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"] * len(orders)}}}]
    def place_ioc_order(self, order): log.write(f"flatten {order.side}\\n"); return {"mode": "dry_run"}
    def schedule_cancel(self, ts): return {"status": "ok"}
    def set_leverage(self, *a, **k): return {}

class Socket:
    n = 0
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def send(self, msg): pass
    async def recv(self):
        await asyncio.sleep(0.05)
        Socket.n += 1
        if Socket.n == 5:  # one sell sweeps the resting bid, so the session holds inventory
            log.write("filled\\n")
            return json.dumps({"channel": "trades", "data": [{"coin": "BTC", "side": "A", "px": "80000", "sz": "1"}]})
        bbo = [{"px": "90000", "sz": "1"}, {"px": "90010", "sz": "1"}]
        return json.dumps({"channel": "bbo", "data": {"coin": "BTC", "time": int(time.time() * 1000), "bbo": bbo}})

websockets.connect = lambda *a, **k: Socket()
mm.fetch_testnet_meta = lambda c: {"BTC": AssetSpec("BTC", sz_decimals=5, max_leverage=40)}
client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[])))
asyncio.run(mm.run_multi_coin_mm_ws_session(
    ["BTC"], Stub(), duration_sec=60.0, enable_lead_lag=False, flatten_on_exit=True, client=client,
    params=mm.ASParams(base_order_usd=30.0)))
log.write("clean exit\\n")
"""


def test_sigterm_ends_the_session_through_cancel_and_flatten(tmp_path: Path) -> None:
    child, log = tmp_path / "child.py", tmp_path / "log.txt"
    child.write_text(textwrap.dedent(_SIGTERM_CHILD))
    log.touch()
    proc = subprocess.Popen([sys.executable, str(child), str(log)], env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"})
    try:
        deadline = time.monotonic() + 60.0
        while "filled" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0  # the worker kills the process after 15 s
    finally:
        proc.kill()
    events = log.read_text().split("\n")
    after = events[events.index("filled"):]
    assert "cancel" in after and "flatten sell" in after and after.index("cancel") < after.index("flatten sell")
    assert "clean exit" in after


class _MmAccount:
    """The MM's own account after a killed session: a leftover position and a quote nobody cancelled."""

    def __init__(self, szi: float = 0.01) -> None:
        self.szi, self.open, self.sent = szi, [{"coin": "BTC", "oid": 7, "side": "B", "sz": "0.001"}], []

    def handler(self, request: httpx.Request) -> httpx.Response:
        kind = json.loads(request.content)["type"]
        pos = {"coin": "BTC", "szi": str(self.szi), "positionValue": str(abs(self.szi) * 90_000.0)}
        levels = [[{"px": "89990", "sz": "5"}], [{"px": "90010", "sz": "5"}]]
        answers: dict[str, Any] = {
            "clearinghouseState": {"assetPositions": [{"position": pos}] if self.szi else []},
            "openOrders": self.open,
            "l2Book": {"coin": "BTC", "time": int(time.time() * 1000), "levels": levels},
        }
        return httpx.Response(200, json=answers.get(kind, []))

    def cancel_all_open_orders(self, orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.sent.append(("cancel", [o["oid"] for o in orders]))
        self.open = []
        return []

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.sent.append((order.side, order.sz, order.reduce_only, order.tif))
        self.szi = 0.0
        return {"mode": "testnet_live"}

    def set_leverage(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        return {}


@pytest.mark.parametrize("dedicated", [True, False])
def test_inherited_position_of_the_dedicated_account_is_closed_at_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dedicated: bool
) -> None:
    acct = _MmAccount()
    monkeypatch.setattr(mm, "fetch_testnet_meta", lambda _c: {"BTC": ex.AssetSpec("BTC", 5, 40)})
    with httpx.Client(transport=httpx.MockTransport(acct.handler)) as client:
        res = asyncio.run(mm.run_multi_coin_mm_ws_session(
            ["BTC"], acct, account_address=ADDR, execute_live=True, client=client, ws_messages=[],  # type: ignore[arg-type]
            enable_dead_man_switch=False, flatten_on_exit=True, close_inherited=dedicated,
            audit_log_path=tmp_path / "mm_audit.jsonl",
        ))
    if dedicated:
        assert acct.sent == [("cancel", [7]), ("sell", 0.01, True, "Ioc")]
        assert res["summaries"]["BTC"].start_inventory_sz == 0.0
        assert "ws_inherited_ioc" in (tmp_path / "mm_audit.jsonl").read_text()
    else:  # a shared account keeps positions that may belong to another engine
        assert acct.sent == [] and res["summaries"]["BTC"].start_inventory_sz == 0.01


def test_inherited_position_without_a_book_is_left_and_reported(caplog: pytest.LogCaptureFixture) -> None:
    acct = _MmAccount()

    def one_sided(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["type"] == "l2Book":
            return httpx.Response(200, json={"coin": "BTC", "levels": [[], [{"px": "90010", "sz": "5"}]]})
        return acct.handler(request)

    with httpx.Client(transport=httpx.MockTransport(one_sided)) as client:
        state = mm_session.fetch_clearinghouse_state_checked(client, ADDR)
        assert state is not None
        meta = {"BTC": ex.AssetSpec("BTC", 5, 40)}
        after = asyncio.run(mm_session.close_inherited_inventory(client, acct, ADDR, state, meta))  # type: ignore[arg-type]
    assert after is not None and after["assetPositions"][0]["position"]["szi"] == "0.01"
    assert acct.sent == [("cancel", [7])] and "mm_inherited_position_not_closed coin=BTC" in caplog.text


def test_corrupt_mm_ledger_stays_halted_until_the_operator_resets_it(tmp_path: Path) -> None:
    def post(body: dict[str, Any]) -> Any:
        return {
            "clearinghouseState": {"marginSummary": {"accountValue": "0"}, "assetPositions": []},
            "userAbstraction": "unifiedAccount",
            "spotClearinghouseState": {"balances": [{"coin": "USDC", "total": "925"}]},
            "userNonFundingLedgerUpdates": [{"delta": {"type": "deposit", "usdc": "1000"}}],
            "userFillsByTime": [],
        }[body["type"]]

    path = tmp_path / mtl.LEDGER_FILE
    path.write_text('{"halted": true, "halt_reason": "drawdown 7.45')  # cut short: the latched halt is unreadable
    for now_ms in (1_000, 2_000):
        doc = mtl.update_mm_testnet_ledger(tmp_path, address=ADDR, now_ms=now_ms, post=post)
        assert doc["halted"] is True and mtl.is_halted(tmp_path) == (True, "corrupt_mm_ledger_state")
    assert [p.name for p in tmp_path.glob("ledger.json.corrupt.*")] == ["ledger.json.corrupt.1000"]
    mtl.reset_halt(tmp_path, now_ms=3_000)
    assert mtl.update_mm_testnet_ledger(tmp_path, address=ADDR, now_ms=4_000, post=post)["halted"] is False


# --------------------------------------------------------------------------- paper queue tick

COIN = "xyz:NVDA"
QUEUE = "hl_mm_paper_queue"
T0 = 1_796_760_000_000


def _seed(root: Path, row: dict[str, Any], *, coin: str = COIN, observed_ms: int = T0 - 400) -> None:
    cal = {
        "coin": coin, "calibration_ok": True, "observed_at_ms": T0, "empirical_sigma_tau_bps": 1.5,
        "implied_min_half_spread_bps": 1.5, "adverse_term_bps": 1.2, "maker_fee_bps": 0.3,
        "median_book_spread_bps": 4.0, "r2_fit": 0.9, "adverse_fill_share": 0.4, "kappa_non_adverse_per_bp": 0.4,
        "arrival_a_non_adverse_per_sec": 0.08, "is_growth_mode": True,
    }
    (root / "hl_mm_calibration").mkdir(exist_ok=True)
    (root / "hl_mm_calibration" / "calibration.json").write_text(json.dumps({coin: cal}))
    (root / QUEUE).mkdir(exist_ok=True)
    summary = {"observed_at_ms": observed_ms, "summaries": {coin: {"coin": coin, "observed_at_ms": observed_ms, **row}}}
    (root / QUEUE / "summary.json").write_text(json.dumps(summary))


def _tick(root: Path, mid: float, now_ms: int, *, coin: str = COIN, half: float = 2.0, **kwargs: Any) -> dict[str, Any]:
    params = mm.ASParams.mm_v31_hip3_growth(
        hip3_growth_only=True, require_book_half_spread_ge_calibrated=False, require_fresh_calibration=True,
        lead_pull_bps=1.0,
    )
    book = ([(mid * (1 - half / 1e4), 50.0)], [(mid * (1 + half / 1e4), 50.0)])
    out = mm.run_mm_paper_queue_tick(
        root, coins=(coin,), params=params, snapshots={coin: book}, now_ms=now_ms, out_subdir=QUEUE, **kwargs
    )
    return out["summaries"][coin]


# A quoting coin whose next tick is due a fill (``arrival_progress``).
QUOTED = {
    "last_mid_px": 180.0, "last_bid_px": 179.93, "last_ask_px": 180.07, "arrival_progress": 0.9999,
    "markout_60s_basis": mm.MARKOUT_60S_BASIS,
}


def test_60s_markout_never_uses_a_quote_of_the_previous_run(tmp_path: Path) -> None:
    """The mid fell 40 bps in the 15 minutes between two runs; the 60s markout must not contain that move."""
    _seed(tmp_path, QUOTED, observed_ms=T0 - 900_000)
    mid = 180.0 * (1 - 40.0 / 1e4)
    first = _tick(tmp_path, mid, T0)
    assert first["bid_fills_count"] == 1
    fill = first["pending_60s_markouts"][0]
    assert fill["side"] == "bid" and fill["fill_px"] < mid
    # 60 seconds later the price has not moved: the fill earned its half-spread less the fee.
    later = _tick(tmp_path, mid, T0 + 61_000)
    assert later["realized_60s_fills_count"] == 1
    assert 0.0 < later["realized_vw_markout_60s_bps"] < 40.0


def test_60s_markout_keeps_the_resting_price_within_a_run(tmp_path: Path) -> None:
    _seed(tmp_path, QUOTED, observed_ms=T0 - 400)
    out = _tick(tmp_path, 180.0 * (1 - 1.0 / 1e4), T0)
    assert out["pending_60s_markouts"][0]["fill_px"] == pytest.approx(179.93)


def test_accumulated_60s_markouts_are_set_aside_once(tmp_path: Path) -> None:
    old = {
        "last_mid_px": 180.0, "fills_count": 147, "net_pnl_usd": 2.84, "vw_markout_60s_bps": -11.1,
        "vw_markout_1s_bps": 4.9, "vw_markout_5s_bps": 4.6, "cum_spread_capture_usd": 2.2,
        "synthetic_vw_markout_60s_bps": 3.6, "realized_vw_markout_60s_bps": -11.1, "realized_60s_fills_count": 147,
        "realized_60s_fill_notional_usd": 4410.0, "markout_60s_source": "realized_60s",
        "pending_60s_markouts": [{"ts_ms": T0 - 400, "side": "bid", "fill_px": 180.9, "notional_usd": 30.0, "count": 1}],
    }
    _seed(tmp_path, old)
    out = _tick(tmp_path, 180.0, T0)
    assert out["realized_60s_fills_count"] == 0 and out["realized_vw_markout_60s_bps"] is None
    assert out["vw_markout_60s_bps"] == pytest.approx(3.6, abs=0.1) and out["markout_60s_source"] == "synthetic_sqrt_fallback"
    assert out["realized_60s_superseded"]["vw_markout_60s_bps"] == -11.1
    assert out["realized_60s_superseded"]["fills_count"] == 147
    assert out["net_pnl_usd"] == pytest.approx(2.84)  # P&L history is not touched
    again = _tick(tmp_path, 180.0, T0 + 400)
    assert again["realized_60s_superseded"] == out["realized_60s_superseded"]


def test_tkan_warmup_pairs_are_counted_once(tmp_path: Path) -> None:
    """Ten holdout pairs fed on every tick used to pass the 20-observation gate as twenty."""
    rng = np.random.default_rng(3)
    model = TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 3), ridge_alpha=120.0, max_pred_bps=2.5, lag_grid_sec=1.0)
    model.fit(rng.normal(size=(300, 12)), rng.normal(size=300))
    _seed(tmp_path, QUOTED)
    pairs = [[float(p), float(r)] for p, r in rng.normal(size=(10, 2))]
    models = tmp_path / "hl_mm_calibration" / "tkan_models.json"
    models.write_text(json.dumps({COIN: {**model.to_dict(), "warmup_ic_pairs": pairs}}))
    for i in range(4):
        row = _tick(tmp_path, 180.0, T0 + i * 400)
        assert len(row["tkan_state"]["monitor"]["pairs"]) == 10
        assert row["tkan_warmup_pct"] == 50.0 and row["tkan_confidence_scale"] == 0.0 and row["tkan_tilt_bps"] == 0.0


def test_lead_lag_basis_restarts_after_a_gap() -> None:
    est = mm.LeadLagEstimator()
    est.update_cex(0, 100.0)
    assert est.impulse_bps(0, 100.0) == 0.0
    est.update_cex(400, 100.04)
    assert est.impulse_bps(400, 100.0) == pytest.approx(4.0)  # a live CEX move is still an impulse
    est.clear_cex()  # Binance is down for ten minutes while the basis drifts by 4 bps
    est.update_cex(600_400, 100.08)
    assert est.impulse_bps(600_400, 100.0) == 0.0
    est.update_cex(600_800, 100.12)
    assert est.impulse_bps(600_800, 100.0) == pytest.approx(4.0)


def test_idle_paper_tick_still_marks_and_unwinds_held_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.mm_paper import idle
    from hl_quant.apps.mm_paper import tick as paper_tick

    now = int(time.time() * 1000)
    row = {"inventory_usd": 90.0, "last_mid_px": 180.0, "net_pnl_usd": 0.0, "tkan_alpha_ic": -0.3}
    _seed(tmp_path, row, observed_ms=now - 6 * 3_600_000)
    summary_path = tmp_path / QUEUE / "summary.json"
    seeded = json.loads(summary_path.read_text())
    retired = {"coin": "xyz:OLD", "inventory_usd": 0.0, "net_pnl_usd": 1.0, "fills_count": 9, "calibration_age_min": None}
    seeded["active_universe"] = [COIN]
    seeded["summaries"]["xyz:OLD"] = retired
    summary_path.write_text(json.dumps(seeded))
    # A freshly calibrated coin that failed the quality gates must not be quoted instead.
    cal_path = tmp_path / "hl_mm_calibration" / "calibration.json"
    cal = json.loads(cal_path.read_text())[COIN]
    cal_path.write_text(json.dumps({"xyz:TSLA": {**cal, "coin": "xyz:TSLA", "observed_at_ms": now}}))

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body == {"type": "l2Book", "coin": COIN}
        return httpx.Response(200, json={"levels": [[{"px": "181.6", "sz": "9"}], [{"px": "182.0", "sz": "9"}]]})

    monkeypatch.setattr(paper_tick, "_fetch_hip3_markets_safe", lambda *_a, **_k: [])
    monkeypatch.setattr(paper_tick.mm, "discover_mm_target_coins", lambda *_a, **_k: ())
    monkeypatch.setattr(paper_tick, "make_client", lambda **_k: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(idle, "fetch_mm_funding_apr_by_coin", lambda *_a, **_k: {COIN: 10.0})
    # The paper tick needs no Testnet account, so it also keeps an existing circuit breaker evaluated.
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=now - 3 * 3_600_000)
    assert cb.is_entries_halted(tmp_path) == (True, "stale_circuit_breaker_evaluation")
    paper_tick.run_mm_paper_tick(
        data_root=tmp_path, out_subdir=QUEUE, coins="AUTO", hip3_growth_mode=True, maker_fee_bps=1.5, hip3_growth_only=None,
        min_book_spread_bps=1.2, exclude_compressed_majors=None, max_calibration_age_hours=3.0,
        require_fresh_calibration=True, max_quoting_half_spread_book_mult=6.0, max_quoting_half_spread_hard_cap_bps=20.0,
        refresh_cycles=1, refresh_interval_sec=0.05, persistent_ws=False, ws_duration_sec=1.0, quote_refresh_ms=350.0,
        state_flush_sec=5.0, adverse_pause_cooldown_min=60.0, us_open_toxicity_mult=2.5, mm_v31_hip3_growth=True,
        pause_on_us_open_equities=True, pause_on_weekend_equities=False, require_book_half_spread_ge_calibrated=False,
        enable_btc_dvol_guard=False, asset_vol_warn_sigma_1s_bps=10.0, asset_vol_halt_sigma_1s_bps=18.0,
        asia_toxicity_mult=1.5, weekend_spread_mult=1.0, max_quote_age_sec=2.0, bootstrap_missing_calibration=False,
        gamma=0.14, fast_scratch_age_sec=12.0,
    )
    doc = json.loads((tmp_path / QUEUE / "summary.json").read_text())
    held = doc["summaries"][COIN]
    assert held["inventory_usd"] == 0.0 and held["last_mid_px"] == pytest.approx(181.8)
    assert held["cum_inventory_mtm_usd"] == pytest.approx(0.9, abs=0.01)  # +1% on $90
    assert list(doc["summaries"]) == [COIN, "xyz:OLD"] and doc["active_universe"] == [COIN]  # the last quoted one
    assert doc["idle_reason"] == "no_eligible_coins"
    assert cb.is_entries_halted(tmp_path) == (False, "")


def test_fill_at_an_unchanged_mid_is_booked_on_the_side_that_unloads(tmp_path: Path) -> None:
    _seed(tmp_path, {**QUOTED, "inventory_usd": 30.0, "inventory_open_ts_ms": T0 - 900_000})
    out = _tick(tmp_path, 180.0, T0)
    ask_dist_bps = (out["last_ask_px"] / 180.0 - 1.0) * 1e4
    bid_dist_bps = (1.0 - out["last_bid_px"] / 180.0) * 1e4
    assert bid_dist_bps > ask_dist_bps + 1.0  # the skew widens the loading side
    sold = 30.0 - out["inventory_usd"]
    assert sold > 0.0 and (out["bid_fills_count"], out["ask_fills_count"]) == (0, 1)
    assert out["pending_60s_markouts"][0]["side"] == "ask"
    assert out["cum_spread_capture_usd"] / sold * 1e4 == pytest.approx(ask_dist_bps, abs=0.05)


@pytest.mark.parametrize("px", [60.237, 5.2341, 2.0825, 0.0064321])
def test_cheap_coins_are_quoted_at_their_real_price_step(tmp_path: Path, px: float) -> None:
    """Four size decimals leave two price decimals: a $5 coin was quoted up to 23 bps away, a sub-cent one not at all."""
    _seed(tmp_path, {"last_mid_px": px}, coin="xyz:KORU")
    out = _tick(tmp_path, px, T0, coin="xyz:KORU")
    assert out["last_bid_px"] is not None
    assert (1.0 - out["last_bid_px"] / px) * 1e4 < 6.0 and (out["last_ask_px"] / px - 1.0) * 1e4 < 6.0


# --------------------------------------------------------------------------- liquidation walls


@pytest.mark.parametrize(
    ("walls", "age_h", "bias"),
    [
        ([("long", -1.0)], 0.0, -0.875),
        ([("short", 4.0)], 0.0, 0.5),
        ([("long", -9.5)], 0.0, None),  # used to be the maximal -1.0, which switches the bid off
        ([("long", -1.0)], 2.0, None),  # the job runs every 4 hours; a stopped one would bias forever
    ],
)
def test_liquidation_bias_needs_a_fresh_and_near_wall(
    tmp_path: Path, walls: list[tuple[str, float]], age_h: float, bias: float | None
) -> None:
    positions = [
        lfa.WhaleLiqPosition(f"w{side}", "SOL", side, 1e6, 100.0, 100.0, 100.0 * (1 + dist / 100), dist, "cross:10")
        for side, dist in walls
    ]
    now_ms = int(time.time() * 1000)
    clusters = lfa.aggregate_liquidation_clusters(positions, {"SOL": 100.0})
    snap = lfa.LiquidationAndFundingAlphaSnapshot(now_ms - int(age_h * 3.6e6), 1, 1, 1, clusters, [])
    (tmp_path / "hl_liq_funding_alpha").mkdir()
    (tmp_path / "hl_liq_funding_alpha" / "snapshot.json").write_text(json.dumps(snap.to_dict()))
    assert load_liq_cascade_biases(tmp_path) == ({} if bias is None else {"SOL": pytest.approx(bias)})


@pytest.mark.parametrize(("failing", "published"), [(1, True), (3, False)])
def test_incomplete_whale_scan_keeps_the_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: int, published: bool
) -> None:
    """429 on the whale states used to be published as a healthy "no walls" snapshot."""
    wallets = [f"0x{i}" for i in range(6)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["type"] == "metaAndAssetCtxs":
            ctx = {"markPx": "100", "openInterest": "1e6", "funding": "0"}
            return httpx.Response(200, json=[{"universe": [{"name": "BTC"}]}, [ctx]])
        return httpx.Response(429) if body["user"] in wallets[:failing] else httpx.Response(200, json={"assetPositions": []})

    async def no_wait(_sec: float) -> None:
        return None

    real_client = httpx.AsyncClient
    monkeypatch.setattr(lfa.httpx, "AsyncClient", lambda **_k: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(lfa.asyncio, "sleep", no_wait)
    monkeypatch.setattr(liq_cli, "_load_dotenv", lambda _p: None)
    (tmp_path / "whales_cache.json").write_text(json.dumps({"cached_at_ms": int(time.time() * 1000), "wallets": wallets}))
    snapshot = tmp_path / "out" / "snapshot.json"
    snapshot.parent.mkdir()
    snapshot.write_text("previous")
    res = CliRunner().invoke(liq_cli.app, ["--top-whales", "6", "--output-dir", str(tmp_path / "out")])
    assert (res.exit_code == 0) is published
    if published:
        assert json.loads(snapshot.read_text())["whales_failed"] == failing
    else:
        assert snapshot.read_text() == "previous"


@pytest.mark.parametrize("universe", [["xyz:NVDA"], []])
def test_idle_maker_does_not_bring_retired_coins_back(tmp_path: Path, universe: list[str]) -> None:
    """Production, 2026-12-24 18:26 UTC: an idle tick read as "15 active symbols without calibration", 68 coins in all."""
    from hl_quant.apps.mm_as.universe import resolve_mm_universe
    from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
    from hl_quant.diagnostics.doctor import evaluate_system_invariants
    from hl_quant.diagnostics.mm import build_mm_diagnostics_payload

    def coin_row(coin: str, **extra: Any) -> dict[str, Any]:
        return {"coin": coin, "inventory_usd": 0.0, "fills_count": 5, "vw_markout_5s_bps": 2.0, "calibration_age_min": None, **extra}

    doc = {
        "observed_at_ms": T0, "starting_capital_usd": 10_000.0, "equity_usd": 10_010.0, "active_universe": universe,
        "idle_reason": "no_eligible_coins",
        "summaries": {"xyz:NVDA": coin_row("xyz:NVDA"), "kBONK": coin_row("kBONK"), "xyz:BE": coin_row("xyz:BE", halt_reason="stale")},
    }
    (tmp_path / QUEUE).mkdir()
    (tmp_path / QUEUE / "summary.json").write_text(json.dumps(doc))

    invariants = {i["id"]: i for i in evaluate_system_invariants(tmp_path, now_ms=T0)[0]}
    for inv_id in ("INV-09", "INV-10"):
        assert invariants[inv_id]["status"] == "PASS" and "idle" in invariants[inv_id]["message"]
    assert build_mm_diagnostics_payload(tmp_path)["total_coins"] == 0
    # The allocator keeps weighing the last quoted coins and never the retired ones.
    assert collect_desk_sleeve_metrics(tmp_path)["mm_as_sleeve"]["fills_count"] == 5 * len(universe)
    assert list(resolve_mm_universe(data_root=tmp_path)["active_paper_coins"]) == universe

    # A quoting tick drops the reason, and the coin it quotes without a calibration is reported again.
    del doc["idle_reason"]
    doc["active_universe"] = ["xyz:NVDA"]
    (tmp_path / QUEUE / "summary.json").write_text(json.dumps(doc))
    inv09 = next(i for i in evaluate_system_invariants(tmp_path, now_ms=T0)[0] if i["id"] == "INV-09")
    assert inv09["status"] == "FAIL" and inv09["uncalibrated_active"] == ["xyz:NVDA"]
