"""Regressions for the audit of 28 December 2026: caches, copies, the MM ledger, trades without a quote, gate numbers."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant import mm_testnet_ledger as mtl
from hl_quant.alpha.forward_paper import tracker
from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.alpha.xsec.features import _extract_closed_hourly_closes
from hl_quant.apps.xsec.market import _fetch_paginated_funding_history, fetch_hypercore_candles_cached
from hl_quant.storage import data_backup as db
from tests import test_data_backup as backup_tests
from tests.test_audit_dec27 import _busy_book

data = backup_tests.data
_fast = backup_tests._fast  # autouse: no waiting for quiet or locked books

HOUR = 3_600_000
END = 500_000 * HOUR + 300_000

# ------------------------------------------------------------------------------------------ funding and candle caches


class _Funding:
    """Pages of 500 hourly rates, oldest first; ``broken`` lists the calls answered with HTTP 429."""

    def __init__(self, *broken: int) -> None:
        self.broken = set(broken)
        self.asked: list[int] = []

    def post(self, _url: str, json: dict[str, Any], **_kw: Any) -> Any:
        self.asked.append(json["startTime"])
        if len(self.asked) in self.broken:
            return SimpleNamespace(status_code=429, json=lambda: None)
        first = -(-json["startTime"] // HOUR)
        rows = [{"time": h * HOUR + 36, "fundingRate": "0.00001"} for h in range(first, json["endTime"] // HOUR + 1)]
        return SimpleNamespace(status_code=200, json=lambda: rows[:500])


def _hours(rows: list[dict[str, Any]]) -> list[int]:
    return [int(r["time"]) // HOUR for r in rows]


def _is_whole(rows: list[dict[str, Any]], window_h: int, end: int) -> bool:
    return _hours(rows) == list(range(-(-(end - window_h * HOUR) // HOUR), end // HOUR + 1))


def test_funding_gap_left_by_a_failed_page_is_loaded_on_the_next_call(tmp_path: Path) -> None:
    client: Any = _Funding(3)

    def load(window_h: int, end: int = END) -> list[dict[str, Any]]:
        return _fetch_paginated_funding_history(client, "ETH", end - window_h * HOUR, end, cache_dir=tmp_path)

    assert _is_whole(load(192), 192, END)
    assert not _is_whole(load(768), 768, END)  # the second page of the wider window failed
    calls = len(client.asked)
    assert _is_whole(load(192), 192, END) and len(client.asked) == calls  # the short window is whole: no request
    assert _is_whole(load(768, END + 60_000), 768, END + 60_000)  # inside the cache TTL
    calls = len(client.asked)
    assert _is_whole(load(768, END + 120_000), 768, END + 120_000) and len(client.asked) == calls


def test_a_second_failure_over_the_same_gap_does_not_hide_it(tmp_path: Path) -> None:
    client: Any = _Funding(3, 5)

    def load(window_h: int, end: int = END) -> list[dict[str, Any]]:
        return _fetch_paginated_funding_history(client, "ETH", end - window_h * HOUR, end, cache_dir=tmp_path)

    load(192)
    load(768)
    load(864)  # its first page ends inside the page of the previous attempt, far before the gap
    assert _is_whole(load(768), 768, END)
    assert _is_whole(load(864), 864, END)


def test_short_window_after_a_broken_long_one_does_not_claim_the_hours_between(tmp_path: Path) -> None:
    client: Any = _Funding(2)  # a new coin: the long window gets its first page only

    def load(window_h: int) -> list[dict[str, Any]]:
        return _fetch_paginated_funding_history(client, "ETH", END - window_h * HOUR, END, cache_dir=tmp_path)

    load(864)
    assert _is_whole(load(192), 192, END)
    assert _is_whole(load(864), 864, END)


def test_short_window_after_a_long_pause_does_not_claim_the_pause(tmp_path: Path) -> None:
    client: Any = _Candles()

    def hours(window_h: int, end: int) -> list[int]:
        client.now = end
        rows = fetch_hypercore_candles_cached(client, "ETH", end - window_h * HOUR, end, cache_dir=tmp_path)
        return [int(r["t"]) // HOUR for r in rows]

    hours(192, END - 400 * HOUR)
    hours(192, END)
    wide = hours(864, END)
    assert wide == list(range(wide[0], END // HOUR + 1)) and len(wide) >= 864


class _Candles:
    def __init__(self) -> None:
        self.status = 200
        self.empty = False
        self.now = 0

    def post(self, _url: str, json: dict[str, Any], **_kw: Any) -> Any:
        req = json["req"]
        hours = range(-(-req["startTime"] // HOUR), req["endTime"] // HOUR + 1)
        # A bar that is still open shows the price of the moment; the closed one always ends at 100.
        rows = [{"t": h * HOUR, "c": "100" if (h + 1) * HOUR <= self.now else "105.9"} for h in hours]
        return SimpleNamespace(status_code=self.status, json=lambda: [] if self.empty else rows)


@pytest.mark.parametrize("failure", ["http_429", "empty_reply"])
def test_bar_cached_while_open_is_not_passed_as_closed(tmp_path: Path, failure: str) -> None:
    client: Any = _Candles()
    hour = END // HOUR * HOUR

    def closes(now: int) -> dict[int, float]:
        client.now = now
        rows = fetch_hypercore_candles_cached(client, "BTC", hour - 72 * HOUR, now, cache_dir=tmp_path)
        return dict(_extract_closed_hourly_closes(rows, now_ms=now))

    assert hour not in closes(hour + 59 * 60_000)
    client.status, client.empty = (429, False) if failure == "http_429" else (200, True)
    failed = closes(hour + 65 * 60_000)
    assert hour not in failed and failed[hour - HOUR] == 100.0
    client.status, client.empty = 200, False
    assert closes(hour + 66 * 60_000)[hour] == 100.0


# -------------------------------------------------------------------------------------------------- copies of the data


def test_archive_without_its_json_is_restored_only_on_request(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _busy_book(monkeypatch)
    dest = tmp_path / "backups"
    assert backup_tests._backup(data, dest)["status"] == "partial"
    lone = tmp_path / "moved" / db.newest_archive(dest).name
    lone.parent.mkdir()
    shutil.copyfile(db.newest_archive(dest), lone)
    cli = __import__("scripts.ops.backup_hl_data", fromlist=["main"]).main
    assert cli(["--archive", str(lone), "--verify"]) == 1
    assert cli(["--archive", str(lone), "--restore-to", str(tmp_path / "no")]) == 1 and not (tmp_path / "no").exists()
    assert lone.name.replace(".tar.gz", ".json") in capsys.readouterr().err
    assert cli(["--archive", str(lone), "--restore-to", str(tmp_path / "yes"), "--allow-partial"]) == 0
    assert (tmp_path / "yes" / "hl_autopilot" / "state.json").is_file()


# ----------------------------------------------------------------------------------------------- the MM Testnet ledger

USDC_1000 = {"balances": [{"coin": "USDC", "total": "1000"}]}


def _mm_tick(out_dir: Path, spot: Any, *, second: int, abstraction: str = "unifiedAccount") -> dict[str, Any]:
    replies = {
        "clearinghouseState": {"marginSummary": {"accountValue": "0"}, "assetPositions": []},
        "userNonFundingLedgerUpdates": [{"delta": {"type": "deposit", "usdc": "1000"}}],
        "userAbstraction": abstraction,
        "userFillsByTime": [],
        "spotClearinghouseState": spot,
    }
    return mtl.update_mm_testnet_ledger(
        out_dir, address="0x" + "a" * 40, now_ms=END + second * 1000, post=lambda q: replies[q["type"]]
    )


@pytest.mark.parametrize("abstraction", ["unifiedAccount", "default"])
@pytest.mark.parametrize(
    "bad", [None, {"error": "try later"}, {"balances": None}, {"balances": [{"coin": "USDC", "total": None}]}]
)
def test_unreadable_balance_is_not_a_total_loss(tmp_path: Path, bad: Any, abstraction: str) -> None:
    _mm_tick(tmp_path, USDC_1000, second=0, abstraction=abstraction)
    before = (tmp_path / mtl.LEDGER_FILE).read_bytes()
    with pytest.raises(RuntimeError, match="spotClearinghouseState"):
        _mm_tick(tmp_path, bad, second=1, abstraction=abstraction)
    assert (tmp_path / mtl.LEDGER_FILE).read_bytes() == before
    row = _mm_tick(tmp_path, USDC_1000, second=2, abstraction=abstraction)
    assert (row["equity_usd"], row["halted"]) == (1000.0, False)


def test_funded_unified_account_without_usdc_is_unreadable_and_a_real_loss_still_halts(tmp_path: Path) -> None:
    _mm_tick(tmp_path, USDC_1000, second=0)
    with pytest.raises(RuntimeError, match="no USDC balance"):
        _mm_tick(tmp_path, {"balances": []}, second=1)
    row = _mm_tick(tmp_path, {"balances": [{"coin": "USDC", "total": "940"}]}, second=2)
    assert row["halted"] is True and row["drawdown_pct"] == pytest.approx(6.0)


# ------------------------------------------------------------------------------------ forward paper: trades need a quote

T0 = datetime(2026, 12, 28, 12, 50, tzinfo=timezone.utc)


def _spec(**params: Any) -> Any:
    _universes, specs = load_goal100_catalog()
    base = next(s for s in specs if not s.params.get("flat_outside_phase"))
    return replace(base, rebalance_hours=24, params={**base.params, **params})


def _step(
    spec: Any, prev: dict[str, Any], hours: float, marks: dict[str, float], weights: dict[str, float] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    now = T0 + timedelta(hours=hours)
    snapshot = MarketSnapshot(
        marks=marks, funding_hourly={}, perp_daily=pd.DataFrame(), venue_daily=pd.DataFrame(), venue_health={}
    )
    return tracker._step_goal100_candidate(
        spec, json.loads(json.dumps(prev)), snapshot, pd.DataFrame(), {},
        now=now, now_ms=int(now.timestamp() * 1000), signal_fn=lambda *_a, **_k: weights,
    )  # fmt: skip


def test_position_without_a_quote_is_closed_at_the_price_that_comes_back() -> None:
    spec = _spec()
    book, _ = _step(spec, {}, 0, {"AAA": 100.0, "BBB": 100.0}, {"AAA": 0.05, "BBB": -0.05})
    qty = book["positions"]["AAA"]
    held, row = _step(spec, book, 24, {"BBB": 100.0}, {})
    assert row["rebalanced"] and held["positions"] == {"AAA": qty}
    assert held["deferred_trades"]["AAA"]["weight"] == 0.0
    waiting, row = _step(spec, held, 28, {"BBB": 100.0}, {})
    assert waiting["positions"] == {"AAA": qty} and row["turnover_usd"] == 0.0
    done, row = _step(spec, waiting, 32, {"AAA": 50.0, "BBB": 100.0}, {})
    assert row["price_pnl_usd"] == pytest.approx(-50.0 * qty, abs=0.01)
    assert row["turnover_usd"] == pytest.approx(50.0 * qty, abs=0.01)
    assert done["positions"] == {} and done["deferred_trades"] == {}
    assert row["rebalanced"] is False and done["rebalance_cycles"] == 2  # the late trade is not one more cycle
    assert done["fees_paid_usd"] > waiting["fees_paid_usd"]


@pytest.mark.parametrize("history", ["whole", "missing"])
def test_funding_of_an_outage_is_booked_when_the_quote_comes_back(history: str) -> None:
    spec = _spec()
    book, _ = _step(spec, {}, 0, {"AAA": 100.0}, {"AAA": 0.05})
    qty = book["positions"]["AAA"]
    for hours in (4, 8):
        book, row = _step(spec, book, hours, {}, None)
        assert row["funding_pnl_usd"] == 0.0
    hourly = pd.date_range(pd.Timestamp(T0).floor("h"), periods=13, freq="h")
    settled = pd.DataFrame({"hour_utc": hourly, "coin": "AAA", "funding_rate": [0.5, *[0.001] * 12]})
    now = T0 + timedelta(hours=12)
    snapshot = MarketSnapshot(
        marks={"AAA": 100.0}, funding_hourly={"AAA": 0.002}, perp_daily=pd.DataFrame(), venue_daily=pd.DataFrame(),
        venue_health={}, held_funding_hourly=settled if history == "whole" else settled.tail(4),
    )  # fmt: skip
    now_ms = int(now.timestamp() * 1000)
    done, row = tracker._step_goal100_candidate(
        spec, book, snapshot, pd.DataFrame(), {}, now=now, now_ms=now_ms, signal_fn=lambda *_a, **_k: None
    )
    rate = 0.001 if history == "whole" else 0.002  # without the whole history the rate of the tick stands in
    assert row["funding_pnl_usd"] == pytest.approx(-qty * 100.0 * rate * 12, rel=1e-3)
    assert done["funding_unpaid_since_ms"] == {}


def test_waiting_trade_goes_to_its_target_and_a_new_rebalance_replaces_it() -> None:
    spec = _spec()
    book, _ = _step(spec, {}, 0, {"AAA": 100.0}, {"AAA": 0.05})
    held, _ = _step(spec, book, 24, {}, {"AAA": 0.02})
    resized, _ = _step(spec, held, 28, {"AAA": 100.0}, None)
    assert resized["positions"]["AAA"] == pytest.approx(0.02 * resized["nav_usd"] / 100.0, rel=1e-3)
    flipped, _ = _step(spec, held, 48, {"AAA": 100.0}, {"AAA": -0.03})
    assert flipped["positions"]["AAA"] < 0.0 and flipped["deferred_trades"] == {}


def test_symbol_without_a_quote_for_three_days_is_settled_at_the_last_price() -> None:
    spec = _spec()
    book, _ = _step(spec, {}, 0, {"AAA": 100.0}, {"AAA": 0.05})
    for hours in (24, 48, 72, 92):
        book, _ = _step(spec, book, hours, {}, {})
        assert book["active_positions"] == 1, hours
    gone, row = _step(spec, book, 96, {}, {})
    assert gone["active_positions"] == 0 and gone["deferred_trades"] == {}
    assert row["turnover_usd"] > 0.0 and row["price_pnl_usd"] == 0.0


def test_position_waiting_for_a_quote_outside_the_phase_does_not_rebalance_on_every_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_phase = True
    monkeypatch.setattr(tracker, "_eval_gates", lambda *_a: in_phase)
    spec = _spec(flat_outside_phase=True)
    book, _ = _step(spec, {}, 0, {"AAA": 100.0}, {"AAA": 0.05})
    in_phase = False
    for hours in (4, 8, 12):
        book, _ = _step(spec, book, hours, {}, {})
    assert book["active_positions"] == 1 and book["rebalance_cycles"] == 2


def test_no_entry_at_a_price_of_an_earlier_tick() -> None:
    core = next(s for s in tracker.CANDIDATE_SPECS if s.signal_kind == "cascade_absorb_24h")
    now = T0 + timedelta(hours=core.rebalance_hours)
    prev = {"last_marks": {"BTC": 100.0}, "last_tick_ms": int(T0.timestamp() * 1000), "nav_usd": 25_000.0}
    snapshot = MarketSnapshot(
        marks={}, funding_hourly={}, perp_daily=pd.DataFrame(), venue_daily=pd.DataFrame(), venue_health={}
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracker, "compute_cascade_absorb_24h_weights", lambda *_a, **_k: {"BTC": 0.5})
        doc, row = tracker._step_candidate(core, prev, snapshot, now=now, now_ms=int(now.timestamp() * 1000))
    assert doc["positions"] == {} and row["turnover_usd"] == 0.0


# --------------------------------------------------------------------------------------- numbers next to the gate limits


def test_public_row_carries_the_cycles_the_gate_counts(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from hl_quant.api.app import create_app

    spec = _spec()
    doc = {**tracker._pending_goal100_doc(spec), "status": "tracking", "rebalance_cycles": 18, "traded_cycles": 6}
    assert tracker._evaluate_gate({**doc, "target_cycles": 10, "ann_sharpe": 2.0, "corr_with_pap": 0.0}) is False
    folder = tmp_path / tracker.PAPER_DIR_NAME
    folder.mkdir()
    (folder / tracker.STATE_FILE_NAME).write_text(json.dumps({"candidates": [doc]}), encoding="utf-8")
    body = TestClient(create_app(data_root=tmp_path)).get("/api/v1/overview?include=summary").json()
    rows = {r["candidate_id"]: r for r in body["forward_paper_summary"]["candidates"]}
    assert (rows[spec.candidate_id]["rebalance_cycles"], rows[spec.candidate_id]["traded_cycles"]) == (18, 6)
    assert {r["traded_cycles"] for cid, r in rows.items() if cid != spec.candidate_id} == {0}


@pytest.mark.parametrize(("n_models", "limit"), [(2, 0.5), (3, 1 / 3), (5, 0.25)])
def test_graduation_reports_the_model_share_limit_it_applied(n_models: int, limit: float) -> None:
    models = [
        {"public_id": f"m{i}", "status": "active", "active_signal": True, "effective_tier": "sandbox", "ensemble_share": 1 / n_models}
        for i in range(n_models)
    ]
    grad = pool.evaluate_promoted_pool_graduation(
        {"integrity_errors": [], "policy": {"max_single_model_share": 0.25}, "models": models},
        {"equity_usd": 52_000.0, "starting_capital_usd": 50_000.0, "positions_count": 5},
        policy=pool.PromotedPoolGraduationPolicy(sandbox_min_models=2, min_active_models=2),
    )
    assert grad["gate_results"]["concentration"] is True
    assert grad["max_single_model_share"] == 0.25
    applied = grad.get("effective_model_share_limit", grad["max_single_model_share"])  # sent only when it differs
    assert applied == pytest.approx(limit, abs=1e-6)
    assert grad["max_model_share"] <= applied + 1e-6
