"""In-process fast jobs honour ``timeout_s``: a hung handler fails its run, never the loop or its siblings."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from hl_quant.apps.inprocess_worker import InProcessJobSpec, InProcessLoopRunner


def _runner(tmp_path: Path, jobs: list[InProcessJobSpec]) -> InProcessLoopRunner:
    return InProcessLoopRunner(data_dir=tmp_path, jobs=jobs, alert_sender=lambda _msg: None)


def test_a_hung_handler_times_out_without_blocking_the_other_jobs(tmp_path: Path) -> None:
    release = threading.Event()
    calls = {"hung": 0, "fast": 0}

    def hung(_root: Path) -> dict:
        calls["hung"] += 1
        release.wait(10.0)
        return {"ok": True}

    def fast(_root: Path) -> dict:
        calls["fast"] += 1
        return {"ok": True, "detail": "fine"}

    jobs = [
        InProcessJobSpec(name="hung", interval_s=0.0, handler=hung, timeout_s=0.2),
        InProcessJobSpec(name="fast", interval_s=0.0, handler=fast, timeout_s=0.2),
    ]
    runner = _runner(tmp_path, jobs)
    try:
        started = time.monotonic()
        first = {r.job: r for r in runner.run_once(force=True)}
        assert time.monotonic() - started < 2.0  # bounded by the timeout, not by the hung handler
        assert first["hung"].ok is False and "timeout_after_0.2s" in (first["hung"].error or "")
        assert first["fast"].ok is True

        # While the stuck run is alive the job is not started again (no overlap), siblings keep running.
        second = {r.job: r for r in runner.run_once(force=True)}
        assert second["hung"].ok is False and "previous_run_still_running" in (second["hung"].error or "")
        assert calls == {"hung": 1, "fast": 2}

        # Once the stuck thread ends the job runs normally again.
        release.set()
        time.sleep(0.2)
        third = {r.job: r for r in runner.run_once(force=True)}
        assert third["hung"].ok is True and calls["hung"] == 2
    finally:
        release.set()


def test_handler_errors_and_results_are_reported_as_before(tmp_path: Path) -> None:
    def boom(_root: Path) -> dict:
        raise RuntimeError("feed down")

    def not_ok(_root: Path) -> dict:
        return {"ok": False, "error": "stale"}

    runner = _runner(
        tmp_path,
        [
            InProcessJobSpec(name="boom", interval_s=0.0, handler=boom, timeout_s=1.0),
            InProcessJobSpec(name="not_ok", interval_s=0.0, handler=not_ok, timeout_s=1.0),
            InProcessJobSpec(name="inline", interval_s=0.0, handler=lambda _r: {"ok": True}, timeout_s=0.0),
        ],
    )
    res = {r.job: r for r in runner.run_once(force=True)}
    assert res["boom"].ok is False and "RuntimeError: feed down" in (res["boom"].error or "")
    assert res["not_ok"].ok is False and res["not_ok"].error == "stale"
    assert res["inline"].ok is True


@pytest.mark.parametrize("timeout_s", [0.0, -1.0])
def test_non_positive_timeout_runs_inline(tmp_path: Path, timeout_s: float) -> None:
    seen: list[str] = []
    job = InProcessJobSpec(name="j", interval_s=0.0, handler=lambda _r: seen.append(threading.current_thread().name) or {"ok": True}, timeout_s=timeout_s)
    runner = _runner(tmp_path, [job])
    assert runner.run_once(force=True)[0].ok is True
    assert seen == [threading.current_thread().name]
