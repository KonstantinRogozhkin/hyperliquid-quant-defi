"""Golden snapshot of the worker runtime: status JSON, run ledger, alerts, locks and dependencies.

``tests/test_scheduler_job_specs_golden.py`` freezes the job table. This file freezes what
``WorkerScheduler`` does with it, with a scripted runner instead of subprocesses:

- ``lifecycle``: state restored from an existing ``hl_worker_status.json`` (running -> interrupted,
  alert memory, ``deferred_for``), one catch-up ``tick_minute`` with ok / failed / degraded / recovered
  runs, the chained ``fund_portfolios`` tick, the resulting status JSON, ``hl_worker_runs.jsonl``,
  Telegram alerts and the ``locks/*.lock`` files the runs created;
- ``due_slots``: ``collect_due_jobs`` order and slot keys across catch-up, sub-minute and later polls;
- ``dependencies``: the effective dependency table per signal source, dependency depth, and the
  outcome of ``_wait_dependencies_then_lock_ledger`` for every dependent job while all its
  upstreams are busy;
- ``locks``: a run skipped on a held process lock (flock skip counters) and a ledger lock that
  cannot be taken while another process holds it;
- ``planes``: the merged status document of an execution and a batch worker sharing one data dir,
  then a ``--run-once`` merge of a single job;
- ``bootstrap``: the order in which ``run_bootstrap_readonly`` seeds a fresh data dir.

Volatile values (wall-clock timestamps, durations, ``ts_ms``, the temp dir) are normalized.

Regenerate only for an intentional behaviour change::

    SCHEDULER_GOLDEN_UPDATE=1 .venv/bin/pytest -q tests/test_scheduler_runtime_golden.py
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

import pytest

from hl_quant import scheduler as sched

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "scheduler_runtime_golden.json"
# 12:41 UTC: the 4-hourly allocator slot (:40) plus a 20-minute catch-up window of hourly books.
FIXED_NOW = datetime(2026, 12, 1, 12, 41, 0, tzinfo=timezone.utc)
HISTORY_UTC = "2026-12-01 11:00:00 UTC"

_UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?: UTC|Z|\+00:00)?")
_DURATION_RE = re.compile(r"\b\d+\.\ds\b")
_VOLATILE_NUMBERS = frozenset({"ts_ms", "duration_s", "last_duration_s", "data_disk_free_bytes"})
# Deterministic: computed from the ``now_utc`` the test passes to ``publish_status``.
_STABLE_TIMESTAMPS = frozenset({"next_run_utc"})

# Scripted outcomes: exit code and the stderr summary the subprocess runner would have extracted.
OUTCOMES: dict[str, tuple[int, str | None]] = {
    "hip3_paper": (1, "RuntimeError: venue timeout"),
    "settlement_study": (2, "degraded collection"),
    "boros_paper": (1, None),
}


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("HL_", "TELEGRAM_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HL_BUILD_SHA", "golden")


def _normalize(value: Any, tmp: Path, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: _normalize(v, tmp, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v, tmp, key) for v in value]
    if key in _VOLATILE_NUMBERS and isinstance(value, (int, float)) and not isinstance(value, bool):
        return "<NUM>"
    if isinstance(value, str):
        out = value.replace(str(tmp), "<TMP>")
        if key not in _STABLE_TIMESTAMPS:
            out = _UTC_RE.sub("<UTC>", out)
        return _DURATION_RE.sub("<DUR>", out)
    return value


class ScriptedRunner:
    """Stands in for ``_subprocess_runner``: records each call and returns the scripted outcome."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.worker: sched.WorkerScheduler | None = None
        self._lock = threading.Lock()

    def __call__(self, cmd: list[str], _env: dict[str, str], _timeout_s: float) -> int:
        name = cmd[0]
        with self._lock:
            self.calls.append(name)
        rc, err = OUTCOMES.get(name, (0, None))
        if self.worker is not None:
            self.worker._thread_local.last_stderr = err
        return rc


def _tagged_jobs() -> list[sched.JobSpec]:
    """The default job table with each argv replaced by its job name (argv is frozen elsewhere)."""
    jobs = sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())
    return [replace(job, build_command=lambda _r, _d, _tg, n=job.name: [n]) for job in jobs]


def _worker(
    data_dir: Path,
    runner: ScriptedRunner,
    *,
    jobs: list[sched.JobSpec] | None = None,
    **kwargs: Any,
) -> sched.WorkerScheduler:
    kwargs.setdefault("telegram_enabled", False)
    worker = sched.WorkerScheduler(
        root_dir=sched.ROOT_DIR,
        data_dir=data_dir,
        jobs=_tagged_jobs() if jobs is None else jobs,
        runner=runner,
        readonly_retry_delay_s=0.0,
        dependency_poll_s=0.01,
        inprocess_fast_jobs=False,
        counterfactual_evaluator=lambda _paper: {"post_exit_trades_count": 0, "rejected_gates_count": 0},
        **kwargs,
    )
    runner.worker = worker
    return worker


def _join_chained_threads() -> None:
    for thread in threading.enumerate():
        if thread.name == "hl-fund-portfolios":
            thread.join(timeout=10.0)


def _read_status(worker: sched.WorkerScheduler) -> dict[str, Any]:
    return json.loads(worker.status_path.read_text(encoding="utf-8"))


def _read_runs(worker: sched.WorkerScheduler) -> list[dict[str, Any]]:
    if not worker.runs_log_path.is_file():
        return []
    lines = worker.runs_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _lock_files(worker: sched.WorkerScheduler) -> list[str]:
    lock_dir = worker.paper_dir / "locks"
    return sorted(p.name for p in lock_dir.glob("*.lock")) if lock_dir.is_dir() else []


def _seed_history(paper: Path, job_names: list[str]) -> None:
    """A status file from a previous worker: every job started once, plus edge states to restore."""
    jobs: list[dict[str, Any]] = []
    for name in job_names:
        entry: dict[str, Any] = {
            "name": name,
            "state": "ok",
            "last_started_at_utc": HISTORY_UTC,
            "last_finished_at_utc": HISTORY_UTC,
            "last_exit_code": 0,
            "last_duration_s": 1.0,
            "last_error": None,
            "last_trigger": "cron",
            "runs_ok": 3,
            "runs_failed": 0,
        }
        if name == "cross_dex_paper":
            # Killed mid-run by a deploy: restored as interrupted and re-run by the catch-up.
            entry.update(state="running", last_finished_at_utc=None, last_exit_code=None)
        elif name == "stat_arb_paper":
            # Failed and alerted before the restart: a healthy run now sends a recovery alert.
            entry.update(
                state="failed",
                last_exit_code=1,
                last_error="exit_code=1",
                runs_failed=2,
                alerted_failed=True,
                last_failure_alert_utc="2026-11-30 10:00:00 UTC",
            )
        elif name == "autopilot_allocator":
            entry["deferred_for"] = ["spot_perp_paper"]
        elif name == "listing_short_paper":
            entry.update(last_trigger="not-a-trigger", state="", last_exit_code=1)
        jobs.append(entry)
    paper.mkdir(parents=True, exist_ok=True)
    doc = {"service": "hl-worker", "plane": "all", "flock_skips_total": 4, "jobs": jobs}
    (paper / "hl_worker_status.json").write_text(json.dumps(doc), encoding="utf-8")


def _scenario_lifecycle(tmp: Path) -> dict[str, Any]:
    data = tmp / "lifecycle"
    _seed_history(data / "paper", [j.name for j in _tagged_jobs()])
    runner = ScriptedRunner()
    alerts: list[str] = []
    worker = _worker(data, runner, telegram_enabled=True, alert_sender=alerts.append)
    restored = {
        name: {k: worker._state[name][k] for k in ("state", "last_trigger", "alerted_failed", "runs_ok", "runs_failed")}
        for name in ("cross_dex_paper", "stat_arb_paper", "listing_short_paper", "metamodel_paper")
    }
    ran = worker.tick_minute(FIXED_NOW)
    _join_chained_threads()
    worker.publish_status(FIXED_NOW)
    runs = sorted(_read_runs(worker), key=lambda r: str(r["job"]))
    return _normalize(
        {
            "restored": restored,
            "restored_deferred_for": worker._state["autopilot_allocator"].get("deferred_for"),
            "tick_ran": ran,
            "runner_calls": sorted(runner.calls),
            "status": _read_status(worker),
            "runs": runs,
            "alerts": alerts,
            "lock_files": _lock_files(worker),
        },
        tmp,
    )


def _slots(pairs: list[tuple[sched.JobSpec, str]]) -> list[list[str]]:
    return [[job.name, slot_key] for job, slot_key in pairs]


def _scenario_due_slots(tmp: Path) -> dict[str, Any]:
    data = tmp / "due"
    _seed_history(data / "paper", [j.name for j in _tagged_jobs()])
    worker = _worker(data, ScriptedRunner())
    out: dict[str, Any] = {"startup_catchup": _slots(worker.collect_due_jobs(FIXED_NOW))}
    for label, now in (
        ("same_minute_again", FIXED_NOW + timedelta(seconds=40)),
        ("t_12_56_00", FIXED_NOW.replace(minute=56)),
        ("t_12_56_31", FIXED_NOW.replace(minute=56, second=31)),
        ("t_13_00_05", FIXED_NOW.replace(hour=13, minute=0, second=5)),
        ("gap_to_15_02", FIXED_NOW.replace(hour=15, minute=2)),
    ):
        out[label] = _slots(worker.collect_due_jobs(now))
    fresh = _worker(tmp / "due_fresh", ScriptedRunner())
    out["fresh_worker_no_history"] = _slots(fresh.collect_due_jobs(FIXED_NOW))
    out["next_poll_wait_s"] = {
        label: round(fresh._next_poll_wait_seconds(now, 15.0), 3)
        for label, now in (
            ("12_56_20", FIXED_NOW.replace(minute=56, second=20)),
            ("12_56_29", FIXED_NOW.replace(minute=56, second=29)),
            ("12_57_00", FIXED_NOW.replace(minute=57)),
        )
    }
    return out


def _scenario_dependencies(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for source in ("", "stat_arb", "metamodel", "micro_alpha", "xs_core"):
        with monkeypatch.context() as mp:
            if source:
                mp.setenv("HL_TESTNET_SIGNAL_SOURCE", source)
            worker = _worker(tmp / f"deps_{source or 'default'}", ScriptedRunner())
            tables[source or "<unset>"] = {
                name: [list(worker._dependency_spec(name)[0]), worker._dependency_spec(name)[1]]
                for name in sorted(worker._job_dependencies)
            }
    worker = _worker(tmp / "deps_wait", ScriptedRunner())
    depth = {job.name: worker._dependency_depth(job.name) for job in worker.jobs}
    # Same upstream names, tiny budget: every dependent job sees all its upstreams busy.
    worker._job_dependencies = {
        name: (worker._dependency_spec(name)[0], 0.05) for name in worker._job_dependencies
    }
    outcomes: dict[str, Any] = {}
    by_name = {job.name: job for job in worker.jobs}
    for name in sorted(worker._job_dependencies):
        job = by_name.get(name)
        if job is None:
            continue
        upstreams = worker._dependency_spec(name)[0]
        for dep in upstreams:
            worker._mark_job_queued(dep)
        try:
            outcome, acquired = worker._wait_dependencies_then_lock_ledger(job)
            if acquired is not None:
                t_lock, fd = acquired
                worker._release_process_lock(fd)
                t_lock.release()
        finally:
            for dep in upstreams:
                worker._unmark_job_queued(dep)
        outcomes[name] = {
            "outcome": outcome,
            "ledger_taken": acquired is not None,
            "deferred_for": worker._state[name].get("deferred_for"),
        }
    return {"tables": tables, "depth": depth, "busy_upstream_outcomes": outcomes}


def _hold_flock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def _scenario_locks(tmp: Path) -> dict[str, Any]:
    runner = ScriptedRunner()
    worker = _worker(tmp / "locks", runner)
    by_name = {job.name: job for job in worker.jobs}
    held = _hold_flock(worker.paper_dir / "locks" / "boros_paper.lock")
    try:
        held_by_other = worker._is_process_lock_held("boros_paper")
        rc_skip = worker.run_job(by_name["boros_paper"])
    finally:
        os.close(held)
    held_ledger = _hold_flock(worker.paper_dir / "locks" / "ledger_stat_arb_paper.lock")
    try:
        ledger_blocked = worker._acquire_ledger_lock("stat_arb_paper", timeout_s=0.2) is None
    finally:
        os.close(held_ledger)
    acquired = worker._acquire_ledger_lock("stat_arb_paper", timeout_s=0.2)
    ledger_free = acquired is not None
    if acquired is not None:
        worker._release_process_lock(acquired[1])
        acquired[0].release()
    rc_run = worker.run_job(by_name["stat_arb_exit_monitor"], trigger=sched.RUN_TRIGGER_MANUAL)
    worker.publish_status(FIXED_NOW)
    status = _read_status(worker)
    entries = {j["name"]: j for j in status["jobs"]}
    return _normalize(
        {
            "held_by_other": held_by_other,
            "released_after_close": worker._is_process_lock_held("boros_paper"),
            "rc_skip": rc_skip,
            "ledger_blocked_by_other_process": ledger_blocked,
            "ledger_free_after_release": ledger_free,
            "rc_run": rc_run,
            "runner_calls": runner.calls,
            "flock_skips_total": status["flock_skips_total"],
            "boros_paper": entries["boros_paper"],
            "stat_arb_exit_monitor": entries["stat_arb_exit_monitor"],
            "lock_files": _lock_files(worker),
        },
        tmp,
    )


def _scenario_planes(tmp: Path) -> dict[str, Any]:
    data = tmp / "planes"
    exec_runner, batch_runner = ScriptedRunner(), ScriptedRunner()
    tagged = _tagged_jobs()
    exec_worker = _worker(data, exec_runner, jobs=tagged, plane="execution")
    batch_worker = _worker(data, batch_runner, jobs=tagged, plane="batch")
    exec_worker.publish_status(FIXED_NOW)
    batch_worker.publish_status(FIXED_NOW)
    exec_worker.run_job(next(j for j in exec_worker.jobs if j.name == "carry_risk_monitor"))
    exec_worker.publish_status(FIXED_NOW)
    merged = _read_status(exec_worker)
    once_runner = ScriptedRunner()
    once = _worker(data, once_runner, jobs=tagged, plane="batch", single_job_mode="market_snapshot")
    once.run_job(next(j for j in once.jobs if j.name == "market_snapshot"), trigger=sched.RUN_TRIGGER_MANUAL)
    once.publish_status(FIXED_NOW)
    after_once = _read_status(once)
    return _normalize(
        {
            "execution_jobs": [j.name for j in exec_worker.jobs],
            "batch_jobs": [j.name for j in batch_worker.jobs],
            "merged_status": merged,
            "run_once_status": after_once,
            "run_once_calls": once_runner.calls,
        },
        tmp,
    )


def _scenario_bootstrap(tmp: Path) -> dict[str, Any]:
    runner = ScriptedRunner()
    worker = _worker(tmp / "bootstrap", runner)
    worker.run_bootstrap_readonly()
    _join_chained_threads()
    status = {j["name"]: j for j in _read_status(worker)["jobs"]}
    return {
        "seed_order": [name for name in runner.calls if name != "fund_portfolios"],
        "chained_fund_portfolios": runner.calls.count("fund_portfolios"),
        "triggers": {name: status[name]["last_trigger"] for name in sorted(status) if status[name]["last_trigger"]},
        "reserved_after": sorted(worker._bootstrap_reserved),
    }


def _build_snapshot(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    _clean_env(monkeypatch)
    return {
        "lifecycle": _scenario_lifecycle(tmp),
        "due_slots": _scenario_due_slots(tmp),
        "dependencies": _scenario_dependencies(tmp, monkeypatch),
        "locks": _scenario_locks(tmp),
        "planes": _scenario_planes(tmp),
        "bootstrap": _scenario_bootstrap(tmp),
    }


def test_scheduler_runtime_matches_golden_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _build_snapshot(tmp_path, monkeypatch)
    rendered = json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n"
    if os.environ.get("SCHEDULER_GOLDEN_UPDATE") == "1":
        GOLDEN_PATH.write_text(rendered, encoding="utf-8")
    assert GOLDEN_PATH.is_file(), f"missing golden snapshot {GOLDEN_PATH}; run with SCHEDULER_GOLDEN_UPDATE=1"
    expected = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert list(snapshot) == list(expected), "scenario set drifted"
    for name, exp in expected.items():
        got = snapshot[name]
        assert list(got) == list(exp), name
        for key in exp:
            assert got[key] == exp[key], f"{name}:{key}"
    assert rendered == GOLDEN_PATH.read_text(encoding="utf-8")
