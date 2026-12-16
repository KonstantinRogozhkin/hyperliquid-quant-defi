"""Scheduler regressions: ledger lock vs dependency wait, stale slot at start, bootstrap reservations."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable

from hl_quant.scheduler import JobSpec, WorkerScheduler, build_job_specs

_BASE = next(j for j in build_job_specs() if j.name == "micro_alpha_paper")


def _job(name: str, *, ledger: str | None = None, lag: tuple[tuple[int, int], ...] = ()) -> JobSpec:
    return replace(
        _BASE,
        name=name,
        description=name,
        readonly=True,
        bootstrap_eligible=True,
        retries=0,
        timeout_s=60,
        ledger_lock_name=ledger,
        minute_max_catchup_lag_s=lag,
        build_command=lambda _root, _data, _tg, _n=name: ["fake", _n],
        is_enabled=lambda: (True, "active"),
        has_required_credentials=lambda: (True, "ok"),
        plane="batch",
    )


def _wait_until(cond: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def _scheduler(tmp_path: Path, jobs: list[JobSpec], runner: Any, deps: dict[str, Any] | None = None) -> WorkerScheduler:
    return WorkerScheduler(
        data_dir=tmp_path,
        jobs=jobs,
        telegram_enabled=False,
        runner=runner,
        readonly_retries=0,
        dependency_wait_s=deps or {},
        dependency_poll_s=0.01,
    )


def test_ledger_lock_is_not_held_while_waiting_for_dependencies(tmp_path: Path) -> None:
    """A dependent waiting on its upstream must not starve a sibling job sharing its ledger."""
    calls: list[str] = []
    up, dependent, sibling = _job("up"), _job("dependent", ledger="shared"), _job("sibling", ledger="shared")
    sched = _scheduler(
        tmp_path, [up, dependent, sibling], lambda cmd, _e, _t: calls.append(cmd[1]) or 0,
        deps={"dependent": ("up", 5.0)},
    )
    waiting = threading.Event()
    orig_wait = sched._wait_for_dependency

    def spy_wait(job_name: str, **kw: Any) -> bool:
        waiting.set()
        return orig_wait(job_name, **kw)

    sched._wait_for_dependency = spy_wait  # type: ignore[method-assign]
    up_lock = sched._job_locks["up"]
    up_lock.acquire()  # upstream "running"
    try:
        t = threading.Thread(target=sched.run_job, args=(dependent,))
        t.start()
        assert waiting.wait(2.0)
        time.sleep(0.05)
        assert calls == []
        assert not sched._ledger_locks["shared"].locked()
        t0 = time.monotonic()
        assert sched.run_job(sibling) == 0
        assert time.monotonic() - t0 < 2.0
        assert calls == ["sibling"]
    finally:
        up_lock.release()
    t.join(5.0)
    assert not t.is_alive()
    assert calls == ["sibling", "dependent"]
    assert sched._state["dependent"]["runs_ok"] == 1


def test_dependencies_are_rechecked_after_the_ledger_is_acquired(tmp_path: Path) -> None:
    """An upstream that starts while the dependent waits for the ledger still delays the run."""
    calls: list[str] = []
    up, dependent = _job("up"), _job("dependent", ledger="shared")
    sched = _scheduler(
        tmp_path, [up, dependent], lambda cmd, _e, _t: calls.append(cmd[1]) or 0,
        deps={"dependent": ("up", 5.0)},
    )
    entered = threading.Event()
    orig_acquire = sched._acquire_ledger_lock

    def spy_acquire(name: str, **kw: Any) -> Any:
        entered.set()
        return orig_acquire(name, **kw)

    sched._acquire_ledger_lock = spy_acquire  # type: ignore[method-assign]
    ledger = sched._ledger_locks["shared"]
    up_lock = sched._job_locks["up"]
    ledger.acquire()  # a sibling writer holds the ledger
    t = threading.Thread(target=sched.run_job, args=(dependent,))
    try:
        t.start()
        assert entered.wait(2.0)
        up_lock.acquire()  # upstream starts while the dependent waits for the ledger
        ledger.release()
        # The dependent takes the ledger, sees the busy upstream, and gives the ledger back.
        time.sleep(0.3)
        assert _wait_until(lambda: not ledger.locked())
        assert calls == []
        assert sched._state["dependent"]["state"] != "running"
    finally:
        if ledger.locked() and not entered.is_set():
            ledger.release()
        if up_lock.locked():
            up_lock.release()
    t.join(5.0)
    assert not t.is_alive()
    assert calls == ["dependent"]


def test_allocator_still_defers_when_upstream_stays_busy_after_ledger(tmp_path: Path) -> None:
    calls: list[str] = []
    up, alloc = _job("up"), _job("autopilot_allocator", ledger="alloc")
    sched = _scheduler(
        tmp_path, [up, alloc], lambda cmd, _e, _t: calls.append(cmd[1]) or 0,
        deps={"autopilot_allocator": ("up", 0.05)},
    )
    with sched._job_locks["up"]:
        assert sched.run_job(alloc) == 0
    assert calls == []
    assert sched._state["autopilot_allocator"]["deferred_for"] == ["up"]
    assert not sched._ledger_locks["alloc"].locked()


def test_stale_time_critical_slot_is_skipped_at_start(tmp_path: Path) -> None:
    calls: list[str] = []
    job = _job("micro", lag=((56, 180), (1, 90)))
    sched = _scheduler(tmp_path, [job], lambda cmd, _e, _t: calls.append(cmd[1]) or 0)

    assert sched._slot_not_after_utc(job, "2026-12-16 10:56:30") == datetime(2026, 12, 16, 10, 59, 30, tzinfo=timezone.utc)
    assert sched._slot_not_after_utc(job, "2026-12-16 11:01") == datetime(2026, 12, 16, 11, 2, 30, tzinfo=timezone.utc)
    assert sched._slot_not_after_utc(job, "2026-12-16 11:15") is None
    assert sched._slot_not_after_utc(job, "garbage") is None

    before = dict(sched._state["micro"])
    now = datetime.now(tz=timezone.utc)
    assert sched.run_job(job, not_after_utc=now - timedelta(seconds=1)) == 0
    entry = sched._state["micro"]
    assert calls == []
    assert entry["stale_slot_skips"] == 1
    assert entry["state"] == before["state"] and entry["runs_ok"] == before["runs_ok"] == 0
    assert entry["last_started_at_utc"] is None
    assert not sched.runs_log_path.exists()  # skips never write a finished-run record

    assert sched.run_job(job, not_after_utc=now + timedelta(minutes=5)) == 0
    assert calls == ["micro"]
    assert sched._run_queued_job(job, None) == 0  # no deadline -> no lag check
    assert calls == ["micro", "micro"]


def test_slot_that_turns_stale_while_waiting_for_its_ledger_is_skipped(tmp_path: Path) -> None:
    """The lag is re-checked right before spawning, after queueing/lock waits, not only at enqueue."""
    calls: list[str] = []
    job = _job("micro", ledger="shared", lag=((56, 180),))
    sched = _scheduler(tmp_path, [job], lambda cmd, _e, _t: calls.append(cmd[1]) or 0)
    ledger = sched._ledger_locks["shared"]
    ledger.acquire()
    timer = threading.Timer(0.3, ledger.release)
    timer.start()
    try:
        rc = sched.run_job(job, not_after_utc=datetime.now(tz=timezone.utc) + timedelta(seconds=0.1))
    finally:
        timer.join()
    assert rc == 0
    assert calls == []
    assert sched._state["micro"]["stale_slot_skips"] == 1
    assert not ledger.locked()
    assert not sched._job_locks["micro"].locked()


def test_bootstrap_reservation_blocks_dependents_only_until_a_healthy_run(tmp_path: Path) -> None:
    """Bootstrap still holds dependents back from unseeded upstreams, but a pool run releases them."""
    calls: list[str] = []
    gate = threading.Event()

    def runner(cmd: list[str], _env: dict[str, str], _timeout: float) -> int:
        calls.append(cmd[1])
        if cmd[1] == "slow_seed":
            gate.wait(5.0)
        return 0

    slow, up, down = _job("slow_seed"), _job("up"), _job("down")
    sched = _scheduler(tmp_path, [slow, up, down], runner, deps={"down": ("up", 5.0)})
    boot = threading.Thread(target=sched.run_bootstrap_readonly)
    boot.start()
    try:
        assert _wait_until(lambda: "slow_seed" in calls)
        # Not seeded yet: dependents must still treat the upstream as pending...
        assert sched._is_job_running("up")
        # ...without the reservation masquerading as a queued pool run.
        assert sched._queued_or_running == {}
        # The pool runs the upstream on its own slot: the reservation ends with that healthy run.
        assert sched.run_job(up) == 0
        assert not sched._is_job_running("up")
        t0 = time.monotonic()
        assert sched.run_job(down) == 0
        assert time.monotonic() - t0 < 1.0
        assert calls == ["slow_seed", "up", "down"]
    finally:
        gate.set()
        boot.join(5.0)
    assert not boot.is_alive()
    assert sched._bootstrap_reserved == set()


def test_failed_pool_run_keeps_the_bootstrap_reservation(tmp_path: Path) -> None:
    gate = threading.Event()
    calls: list[str] = []

    def runner(cmd: list[str], _env: dict[str, str], _timeout: float) -> int:
        calls.append(cmd[1])
        if cmd[1] == "slow_seed":
            gate.wait(5.0)
            return 0
        return 1 if len(calls) == 2 else 0

    slow, up = _job("slow_seed"), _job("up")
    sched = _scheduler(tmp_path, [slow, up], runner)
    boot = threading.Thread(target=sched.run_bootstrap_readonly)
    boot.start()
    try:
        assert _wait_until(lambda: "slow_seed" in calls)
        assert sched.run_job(up) == 1
        assert sched._is_job_running("up")
    finally:
        gate.set()
        boot.join(5.0)
    assert not sched._is_job_running("up")
    assert sched._state["up"]["runs_ok"] == 1
