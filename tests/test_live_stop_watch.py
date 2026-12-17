"""Paper-book stops checked against live prices between ticks (``hl_quant.live_stop_watch``)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.hl_live_marks import LiveMarks
from hl_quant.live_stop_watch import (
    LIVE_STOP_BOOKS,
    SLOT_MARGIN_MS,
    TRIGGER_COOLDOWN_MS,
    book_config,
    check_live_stops,
    live_stop_watch_enabled,
    scan_books,
    trigger_block_reason,
)
from hl_quant.scheduler import RUN_TRIGGER_LIVE_STOP, RUN_TRIGGERS, WorkerScheduler, build_job_specs

NOW_MS = 1_800_000_000_000
HOUR_MS = 3_600_000


def _marks(prices: dict[str, float], *, now_ms: int = NOW_MS, ws: bool = True, age_ms: int = 1_000) -> LiveMarks:
    return LiveMarks(now_ms=now_ms, snapshot_ts_ms=now_ms - age_ms, ws_connected=ws, source="test", mids=dict(prices))


def _state(*, sol_entry: float = 150.0, last_tick_ms: int = NOW_MS - 30 * 60_000) -> dict[str, Any]:
    """One short SOL leg (entered at 150, BTC at 100k) and the BTC hedge leg."""
    return {
        "equity_usd": 50_000.0,
        "last_tick_ms": last_tick_ms,
        "positions": {
            "SOL": {
                "coin": "SOL",
                "qty": -10.0,
                "entry_px": sol_entry,
                "last_mark_px": sol_entry,
                "entry_btc_px": 100_000.0,
                "btc_beta": 1.0,
                "signed_notional_usd": -10.0 * sol_entry,
                "opened_ms": NOW_MS - 2 * HOUR_MS,
                "hours_held": 2.0,
            },
            "BTC": {
                "coin": "BTC",
                "qty": 0.015,
                "entry_px": 100_000.0,
                "last_mark_px": 100_000.0,
                "entry_btc_px": 100_000.0,
                "btc_beta": 1.0,
                "signed_notional_usd": 1_500.0,
                "opened_ms": NOW_MS - 2 * HOUR_MS,
            },
        },
    }


def test_live_stop_trigger_is_a_known_run_trigger() -> None:
    assert RUN_TRIGGER_LIVE_STOP == "live_stop"
    assert RUN_TRIGGER_LIVE_STOP in RUN_TRIGGERS


def test_watch_is_off_unless_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_LIVE_STOP_WATCH", raising=False)
    assert live_stop_watch_enabled() is False
    monkeypatch.setenv("HL_LIVE_STOP_WATCH", "true")
    assert live_stop_watch_enabled() is True


def test_watched_books_are_scheduler_jobs_with_exit_only_ticks() -> None:
    jobs = {j.name: j for j in build_job_specs()}
    for name, subdir in LIVE_STOP_BOOKS.items():
        assert name in jobs, name
        cmd = jobs[name].build_command(Path("/r"), Path("/d"), False)
        assert str(Path("/d") / "paper" / subdir) in cmd
        assert "--exit-only" not in cmd
        assert book_config(name).per_coin_stop_loss_bps > 0
    # The promoted pool's --exit-only flattens every leg, so it must never be watched.
    assert not any("promoted" in name for name in LIVE_STOP_BOOKS)


def test_live_breach_is_reported_and_state_is_untouched() -> None:
    cfg = book_config("xs_funding_shock_paper")
    state = _state()
    before = json.dumps(state, sort_keys=True)
    # SOL short +30% against flat BTC: a -3000 bps residual, past any hard stop.
    breach = check_live_stops(state, _marks({"SOL": 195.0, "BTC": 100_000.0}), cfg, now_ms=NOW_MS)
    assert breach is not None
    assert "SOL" in breach.stopped
    assert breach.stopped["SOL"] <= -cfg.per_coin_stop_loss_bps
    assert "BTC" not in breach.stopped  # the beta hedge leg is never stopped
    assert "SOL" in breach.summary()
    assert json.dumps(state, sort_keys=True) == before


def test_no_breach_when_price_is_inside_the_stop() -> None:
    cfg = book_config("xs_funding_shock_paper")
    assert check_live_stops(_state(), _marks({"SOL": 150.5, "BTC": 100_000.0}), cfg, now_ms=NOW_MS) is None


def test_no_breach_without_live_prices() -> None:
    cfg = book_config("xs_funding_shock_paper")
    state = _state()
    crashed = {"SOL": 195.0, "BTC": 100_000.0}
    assert check_live_stops(state, _marks(crashed, ws=False), cfg, now_ms=NOW_MS) is None
    assert check_live_stops(state, _marks(crashed, age_ms=60_000), cfg, now_ms=NOW_MS) is None
    # BTC is the residual's reference: no live BTC, no verdict.
    assert check_live_stops(state, _marks({"SOL": 195.0}), cfg, now_ms=NOW_MS) is None


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"state": {"last_tick_ms": NOW_MS - 5 * 60_000}}, "tick_guard"),
        ({"next_slot_ms": NOW_MS + SLOT_MARGIN_MS - 1}, "next_slot_soon"),
        ({"last_trigger_ms": NOW_MS - TRIGGER_COOLDOWN_MS + 1}, "cooldown"),
        ({"state": {"disabled": True}}, "disabled"),
        ({}, None),
    ],
)
def test_trigger_guards(kwargs: dict[str, Any], reason: str | None) -> None:
    args: dict[str, Any] = {
        "state": {"last_tick_ms": NOW_MS - 30 * 60_000},
        "now_ms": NOW_MS,
        "next_slot_ms": NOW_MS + 30 * 60_000,
        "last_trigger_ms": None,
        "min_tick_interval_ms": 600_000,
    }
    args.update(kwargs)
    assert trigger_block_reason(**args) == reason


def _write_state(paper_dir: Path, subdir: str, state: dict[str, Any]) -> None:
    path = paper_dir / subdir / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def test_scan_books_skips_running_and_guarded_books(tmp_path: Path) -> None:
    _write_state(tmp_path, "hl_xs_funding_shock_paper", _state())
    _write_state(tmp_path, "hl_xs_funding_vr_paper", _state())
    marks = _marks({"SOL": 195.0, "BTC": 100_000.0})
    common: dict[str, Any] = {
        "now_ms": NOW_MS,
        "job_names": ["xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"],
        "next_slot_ms": lambda _n: NOW_MS + 30 * 60_000,
    }
    hits = scan_books(tmp_path, marks, last_trigger_ms={}, is_running=lambda _n: False, **common)
    assert [n for n, _ in hits] == ["xs_funding_shock_paper", "xs_funding_vr_paper"]

    hits = scan_books(
        tmp_path,
        marks,
        last_trigger_ms={"xs_funding_vr_paper": NOW_MS - 60_000},
        is_running=lambda n: n == "xs_funding_shock_paper",
        **common,
    )
    assert hits == []
    # Prices not live: nothing is started at all.
    assert scan_books(tmp_path, _marks({"SOL": 195.0, "BTC": 100_000.0}, ws=False), last_trigger_ms={},
                      is_running=lambda _n: False, **common) == []


def _snapshot_doc(now_ms: int, prices: dict[str, float]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "seq": 1,
        "ts_ms": now_ms - 1_000,
        "bbo_by_coin": {},
        "books_by_coin": {},
        "recent_trades_by_coin": {},
        "oracle_by_coin": prices,
        "funding_by_coin": {},
        "stale_coins": [],
        "ws_connected": True,
        "reconnect_count": 0,
        "dropped_messages": 0,
    }


def _worker(tmp_path: Path, calls: list[list[str]]) -> WorkerScheduler:
    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        calls.append(list(cmd))
        return 0

    job = next(j for j in build_job_specs() if j.name == "xs_funding_shock_paper")
    return WorkerScheduler(data_dir=tmp_path, jobs=[job], runner=runner, telegram_enabled=False, dependency_wait_s={})


def test_scheduler_runs_exit_only_tick_on_live_breach(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    worker = _worker(tmp_path, calls)
    job = worker.jobs[0]
    # Midway between two :03 slots, so neither the tick guard nor the next slot blocks it.
    now = datetime(2027, 1, 5, 10, 33, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    state = _state(last_tick_ms=now_ms - 30 * 60_000)
    for pos in state["positions"].values():
        pos["opened_ms"] = now_ms - 2 * HOUR_MS
    _write_state(worker.paper_dir, "hl_xs_funding_shock_paper", state)
    snap = worker.paper_dir / "hl_live_marks" / "snapshot.json"
    snap.parent.mkdir(parents=True, exist_ok=True)

    # Inside the stop: nothing runs.
    snap.write_text(json.dumps(_snapshot_doc(now_ms, {"SOL": 151.0, "BTC": 100_000.0})), encoding="utf-8")
    assert worker.check_live_stops_once(now_ms=now_ms) == []
    assert calls == []

    # Through the stop: the book's own tick runs once, exit-only, recorded as a live_stop run.
    snap.write_text(json.dumps(_snapshot_doc(now_ms, {"SOL": 195.0, "BTC": 100_000.0})), encoding="utf-8")
    assert worker.check_live_stops_once(now_ms=now_ms) == ["xs_funding_shock_paper"]
    assert len(calls) == 1
    assert calls[0][-1] == "--exit-only"
    assert calls[0].count("--exit-only") == 1
    assert str(worker.paper_dir / "hl_xs_funding_shock_paper") in calls[0]
    assert worker._state[job.name]["last_trigger"] == RUN_TRIGGER_LIVE_STOP

    # Same breach a minute later: the per-book cooldown holds it.
    assert worker.check_live_stops_once(now_ms=now_ms + 60_000) == []
    assert len(calls) == 1


def test_scheduler_does_nothing_with_no_watched_jobs(tmp_path: Path) -> None:
    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    worker = WorkerScheduler(
        data_dir=tmp_path, jobs=[allocator], runner=lambda *_a: 0, telegram_enabled=False, dependency_wait_s={}
    )
    assert worker.check_live_stops_once(now_ms=NOW_MS) == []


def test_dokploy_turns_on_hourly_autopilot_live_stops_and_the_price_daemon() -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    doc = yaml.safe_load((root / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    worker_env = doc["services"]["worker"]["environment"]
    assert worker_env["HL_AUTOPILOT_HOURLY"] == "${HL_AUTOPILOT_HOURLY:-true}"
    assert worker_env["HL_LIVE_STOP_WATCH"] == "${HL_LIVE_STOP_WATCH:-true}"

    md = doc["services"]["market-data"]
    cmd = " ".join(md["command"]) if isinstance(md["command"], list) else str(md["command"])
    assert "run_hl_market_data_daemon.py" in cmd
    # Its own snapshot dir, so the MM / regime readers of the default bus path are unaffected.
    assert "--snapshot-dir /app/data/paper/hl_live_marks" in cmd
    env = md.get("environment") or {}
    assert not any(k in env for k in ("HL_PRIVATE_KEY", "HL_API_SECRET", "TELEGRAM_BOT_TOKEN", "HL_API_TOKEN"))
    assert not any("KEY" in k or "SECRET" in k or "TOKEN" in k for k in env)
    assert "secrets" not in md and "env_file" not in md
