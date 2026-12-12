"""Paper watch timing at the scheduler and Prometheus boundaries."""

from datetime import datetime, timezone

import pytest

from hl_quant.autopilot import market_data, risk_budget
from hl_quant.common.io import write_json_atomic
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.scheduler import WorkerScheduler

T0 = 20500 * risk_budget.DAY_MS + 3600000


def test_allocator_defers_on_busy_book_and_retries_after_combined_tick(tmp_path, monkeypatch):
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    calls = []

    def runner(cmd, env, timeout):
        calls.append(cmd[1])
        if len(calls) == 2:
            worker._stop_event.set()
            worker._risk_wakeup.set()
        return 0

    worker = WorkerScheduler(
        data_dir=tmp_path, plane="all", runner=runner, telegram_enabled=False,
        dependency_wait_s={"autopilot_allocator": ("xs_meta_combiner", 0.01)}, dependency_poll_s=0.01,
    )
    jobs = {j.name: j for j in worker.jobs}
    allocator = jobs["autopilot_allocator"]
    upstream = jobs["xs_meta_combiner"]
    with worker._job_locks[upstream.name]:
        assert worker.run_job(allocator) == 0
        assert calls == []
        status = worker._state[allocator.name]
        assert status["deferred_for"] == [upstream.name]
        assert status["runs_ok"] == 0
    resumed = WorkerScheduler(data_dir=tmp_path, plane="all", runner=runner, telegram_enabled=False)
    assert resumed._state[allocator.name]["deferred_for"] == [upstream.name]
    worker = resumed
    status = worker._state[allocator.name]
    assert worker.run_job(upstream) == 0
    assert worker._risk_wakeup.is_set()
    monkeypatch.setattr(market_data, "fetch_mid_prices", lambda *_a, **_kw: {})
    monkeypatch.setattr(risk_budget, "check_paper_book", lambda *_a, **_kw: False)
    # Bound the loop even if no retry is scheduled.
    monkeypatch.setattr(worker._risk_wakeup, "wait", lambda *_a, **_kw: worker._stop_event.set())
    worker._watch_paper_risk(allocator)
    assert len(calls) == 2
    assert status["runs_ok"] == 1
    assert not status.get("deferred_for")


@pytest.mark.parametrize("invalid", ["age", "next_tick", "future", "utc_roll", "budget_day", "guard", "missing"])
def test_stale_watch_cannot_override_current_fund_metrics(tmp_path, invalid):
    directory = tmp_path / "hl_autopilot"
    at = T0 + 60000
    state = {"last_tick_ms": T0}
    watch = {
        "ts_ms": at, "base_tick_ms": T0, "has_mids": True, "estimated_net_usd": 249400,
        "budget": {"mode": "defensive", "daily_pnl_usd": -600, "day_utc": at // risk_budget.DAY_MS},
    }

    def render(ms):
        write_json_atomic(directory / "risk_watch.json", watch)
        if state:
            write_json_atomic(directory / "state.json", state)
        else:
            (directory / "state.json").unlink()
        now = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        return render_prometheus_metrics({}, data_root=tmp_path, now_utc=now)

    fresh = render(at + 299999)
    assert "hl_autopilot_daily_pnl_estimate_usd -600" in fresh
    assert "hl_autopilot_loss_mode 2" in fresh
    now = at
    if invalid == "age":
        now += 300000
    elif invalid == "next_tick":
        state["last_tick_ms"] = at
    elif invalid == "future":
        now -= 1
    elif invalid == "utc_roll":
        now = (at // risk_budget.DAY_MS + 1) * risk_budget.DAY_MS
        watch["ts_ms"] = now - 1
    elif invalid == "budget_day":
        watch["budget"]["day_utc"] -= 1
    elif invalid == "guard":
        state["nav_guard_pending_ms"] = T0
    elif invalid == "missing":
        state.clear()
    expired = render(now)
    assert "hl_autopilot_watch_timestamp_seconds" in expired
    assert "hl_autopilot_daily_pnl_estimate_usd" not in expired
    assert "hl_autopilot_loss_mode" not in expired


def test_disabled_allocator_disables_watch_freshness_alert():
    metrics = render_prometheus_metrics({
        "worker_status": {"jobs": [{"name": "autopilot_allocator", "enabled": False}]},
        "artifact_freshness": {"autopilot_watch": {"exists": False}},
    })
    assert 'hl_artifact_enabled{artifact="autopilot_watch"} 0' in metrics
