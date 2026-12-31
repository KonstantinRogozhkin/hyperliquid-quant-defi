"""What the worker can no longer hide: blind jobs, stale artifacts, a dead live-stop watch, stray processes.

Jobs here are real child processes of the real ``WorkerScheduler``; metrics come from the real status file.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from hl_quant.api.app import (
    ARTIFACT_FILES,
    ARTIFACT_SLA_MINUTES,
    ARTIFACT_TO_JOB_NAME,
    collect_artifact_freshness,
    create_app,
)
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.risk_budget import check_paper_book
from hl_quant.common.degradation import REPORT_ENV, public_name, read_report
from hl_quant.common.io import write_json_atomic
from hl_quant.common.job_schedule import JOB_SCHEDULE_BY_NAME
from hl_quant.diagnostics.health_sla import _JOB_ARTIFACT_KEY
from hl_quant.metrics import render_worker_health_metrics
from hl_quant.scheduler import JobSpec, WorkerScheduler, build_job_specs
from hl_quant.scheduling.degradations import MAX_ROWS, merge_degradations

ROOT = Path(__file__).resolve().parents[1]
NOTE = "from hl_quant.common.degradation import note_degraded as note\n"


def _job(name: str, code: str, **kw: Any) -> JobSpec:
    spec: dict[str, Any] = {
        "description": name,
        "cron_expr": "* * * * *",
        "minutes": tuple(range(60)),
        "hours": None,
        "timeout_s": 20.0,
        "readonly": True,
        "bootstrap_eligible": False,
        "build_command": lambda _root, _data, _tg: [sys.executable, "-c", code],
        "is_enabled": lambda: (True, "active"),
        "has_required_credentials": lambda: (True, "ok"),
        "retries": 0,
        **kw,
    }
    return JobSpec(name=name, **spec)


def _worker(data_dir: Path, *jobs: JobSpec, **kw: Any) -> WorkerScheduler:
    return WorkerScheduler(data_dir=data_dir, jobs=list(jobs), telegram_enabled=False, dependency_wait_s={}, **kw)


def _status(data_dir: Path) -> dict[str, Any]:
    return json.loads((data_dir / "paper" / "hl_worker_status.json").read_text(encoding="utf-8"))


def _entry(data_dir: Path, name: str) -> dict[str, Any]:
    return next(j for j in _status(data_dir)["jobs"] if j["name"] == name)


def _samples(text: str) -> dict[str, float]:
    rows = (line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    return {name: float(value) for name, value in rows}


def _worker_samples(status: dict[str, Any], freshness: dict[str, Any] | None = None, **kw: Any) -> dict[str, float]:
    return _samples(render_worker_health_metrics(status, freshness, **kw))


def _alert_rules() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    prom = yaml.safe_load((ROOT / "docs/grafana/prometheus_alerts.yml").read_text(encoding="utf-8"))
    graf = yaml.safe_load((ROOT / "docs/grafana/grafana_alert_rules.yml").read_text(encoding="utf-8"))
    return (
        {r["alert"]: r for g in prom["groups"] for r in g["rules"]},
        {r["uid"]: r for g in graf["groups"] for r in g["rules"]},
    )


# --------------------------------------------------------------------------- 1. swallowed failures of a job's sources


def _no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every connection of a child Python process fails at once, whatever HTTP client it uses."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import socket\n"
        "def _refuse(*_a, **_k):\n"
        "    raise OSError('network is off')\n"
        "socket.getaddrinfo = socket.create_connection = socket.socket.connect = _refuse\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(site))


def test_a_book_without_its_source_is_green_everywhere_except_in_the_new_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(tmp_path, monkeypatch)
    monkeypatch.setenv("HL_DISABLE_DOTENV", "1")
    book = next(j for j in build_job_specs() if j.name == "crowding_fade_paper")
    data = tmp_path / "data"
    assert _worker(data, book).run_job(book) == 0
    entry = _entry(data, book.name)
    assert (entry["state"], entry["last_error"]) == ("ok", None)
    assert (data / "paper" / "hl_crowding_fade_paper" / "state.json").is_file()
    assert [(r["module"], r["op"], r["total"]) for r in entry["degradations"]] == [
        ("apps.crowding_fade.engine", "fetch_hl_positioning_universe", 1)
    ]
    run = json.loads((data / "paper" / "hl_worker_runs.jsonl").read_text(encoding="utf-8"))
    assert run["state"] == "ok" and run["degraded"] == 1

    got = _samples(TestClient(create_app(data_root=data / "paper", warmup=False)).get("/api/v1/metrics").text)
    labels = '{worker_job="crowding_fade_paper",module="apps.crowding_fade.engine",op="fetch_hl_positioning_universe"}'
    assert got[f"hl_degradations_total{labels}"] == 1.0
    assert got[f"hl_degradation_streak_seconds{labels}"] == 0.0


@pytest.mark.parametrize(
    ("ending", "exit_code", "count"),
    [
        ("", 0, 3),
        ("raise RuntimeError('boom')", 1, 3),
        ("import sys; sys.exit(4)", 4, 3),
        # Killed without a chance to report the totals: the pair is known, its count is not.
        ("import os; os._exit(5)", 5, 1),
        ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", -9, 1),
    ],
)
def test_counters_survive_every_way_a_job_can_end(tmp_path: Path, ending: str, exit_code: int, count: int) -> None:
    job = _job("j", f"{NOTE}for _ in range(3): note('hl_quant.apps.x', 'read')\n{ending}")
    assert _worker(tmp_path, job).run_job(job) == exit_code
    rows = _entry(tmp_path, "j")["degradations"]
    assert [(r["module"], r["op"], r["last_count"]) for r in rows] == [("apps.x", "read", count)]


def test_a_child_of_the_job_counts_and_the_report_file_is_gone_afterwards(tmp_path: Path) -> None:
    child = f"{NOTE}note('m', 'read')"
    code = f"{NOTE}import os, subprocess, sys\nnote('m', 'read')\nsubprocess.run([sys.executable, '-c', {child!r}])\nsys.stderr.write(os.environ[{REPORT_ENV!r}])\nsys.exit(1)"
    job = _job("j", code)
    _worker(tmp_path, job).run_job(job)
    entry = _entry(tmp_path, "j")
    assert entry["degradations"][0]["total"] == 2
    assert "hl-degraded-" in entry["last_error"] and not Path(entry["last_error"]).exists()


def test_a_forked_child_counts_from_zero(tmp_path: Path) -> None:
    """It used to report what its parent had counted before the fork a second time."""
    code = (
        f"{NOTE}import os, sys\n"
        "for _ in range(5): note('m', 'read')\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    note('m', 'in_child')\n"
        "    sys.exit(0)\n"
        "os.waitpid(pid, 0)\n"
    )
    job = _job("j", code)
    assert _worker(tmp_path, job).run_job(job) == 0
    assert {r["op"]: r["total"] for r in _entry(tmp_path, "j")["degradations"]} == {"read": 5, "in_child": 1}


def test_a_fork_while_another_thread_counts_does_not_block_the_child(tmp_path: Path) -> None:
    code = (
        "import os, sys, hl_quant.common.degradation as d\n"
        "with d._LOCK:\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        d.note_degraded('m', 'in_child')\n"
        "        os._exit(0)\n"
        "assert os.waitpid(pid, 0)[1] == 0\n"
    )
    job = _job("j", code, timeout_s=8.0)
    assert _worker(tmp_path, job).run_job(job) == 0


def test_a_process_outside_the_worker_only_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = {k: v for k, v in os.environ.items() if k != REPORT_ENV} | {"PYTHONPATH": str(ROOT / "src")}
    code = f"{NOTE}from hl_quant.common.degradation import degradation_counts\nnote('m', 'read'); print(degradation_counts())"
    run = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "{('m', 'read'): 1}" and run.stderr == ""
    # A child that outlives its job must not bring the removed file back.
    gone = tmp_path / "gone"
    subprocess.run([sys.executable, "-c", code], env={**env, REPORT_ENV: str(gone)}, cwd=tmp_path, capture_output=True, check=True)
    assert list(tmp_path.iterdir()) == []


def test_only_names_leave_the_process(tmp_path: Path) -> None:
    key = "ab12" * 16
    part = key[:16]  # names are cut to 64 characters, so a leak would not be the whole key
    assert public_name(f"fetch_regime:https://x.test/?api_key={key}") == "fetch_regime"
    assert public_name("parse_ledger_line_4711") == "parse_ledger_line"
    assert public_name("hip3_l2:xyz:NVDA") == "hip3_l2"
    assert part not in public_name(f"read_{key}") and len(public_name("x" * 500)) == 64
    job = _job("j", f"{NOTE}note('m', 'read_0x{key}', RuntimeError('token {key}'))")
    _worker(tmp_path, job).run_job(job)
    assert part not in (tmp_path / "paper" / "hl_worker_status.json").read_text(encoding="utf-8")
    report = tmp_path / "report"
    report.write_text(f'[1, "m", "read_{key}", 2]\nnot json\n[1]\n[2, "m", null, 1]\n[3, "m", "ok", "x"]\n', encoding="utf-8")
    found = read_report(report)
    assert part not in str(found) and list(found.values()) == [2]


# What may stand in an ``op`` before the colon: numbers and names that are constants of the code. ``:`` is cut off.
_CONSTANTS_IN_OPS = frozenset(
    {
        # venues, HIP-3 dexes and the four assets of the NMR hedge
        "venue", "leg.venue", "dex", "sym", "currency",
        # endpoints and file names the code itself chose
        "path", "path.parent.name", "path.name", "path.stem", "fname", "hl_fund_path.name",
        "idx", "batch_idx", "attempt", "'_'.join(missing)",
    }
)
_ALLORA_TOPIC_PARTS = frozenset({"spec_name", "spec.name", "spec.binance_symbol", "symbol", "ccy", "dvol_ccy", "p.name"})


def _parts_before_the_colon(op: ast.JoinedStr) -> Iterator[str]:
    for part in op.values:
        if isinstance(part, ast.FormattedValue):
            yield ast.unparse(part.value)
        elif isinstance(part, ast.Constant) and ":" in str(part.value):
            return


def test_an_op_name_never_carries_a_name_out_of_the_data() -> None:
    """``op`` is a public label. A model name, a ticker or an address goes after ``:``, where the export cuts it."""
    seen, wrong = 0, []
    for path in sorted((ROOT / "src").rglob("*.py")):
        allowed = _CONSTANTS_IN_OPS | (_ALLORA_TOPIC_PARTS if path.parent.name == "allora" else set())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            func = getattr(node, "func", None)
            if isinstance(node, ast.Call) and getattr(func, "id", getattr(func, "attr", "")) in {"note_degraded", "warn_degraded"}:
                op = node.args[1] if len(node.args) > 1 else None
                if isinstance(op, ast.JoinedStr):
                    seen += 1
                    wrong += [f"{path.name}:{node.lineno} {p}" for p in _parts_before_the_colon(op) if p not in allowed]
    assert seen > 30 and wrong == []


def test_the_digest_does_not_publish_the_names_of_the_models() -> None:
    from hl_quant.apps.daily_digest.collector import collect_numerai_section
    from hl_quant.common.degradation import public_degradation_counts

    def refuse(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("off")

    before = public_degradation_counts()
    with httpx.Client(transport=httpx.MockTransport(refuse)) as client:
        collect_numerai_section(["my_secret_model"], [], http_client=client)
    assert dict(public_degradation_counts() - before) == {("apps.daily_digest.collector", "digest_numerai"): 1}


T0 = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _utc(hours: float) -> str:
    return (T0 + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S UTC")


def _streaks(rows: list[dict[str, Any]], **job: Any) -> dict[str, float]:
    status = {"jobs": [{"name": "j", "enabled": True, "state": "ok", "degradations": rows, **job}]}
    prefix = "hl_degradation_streak_seconds"
    return {k.split('op="')[1].rstrip('"}'): v for k, v in _worker_samples(status).items() if k.startswith(prefix)}


def test_a_series_lasts_until_a_healthy_run_without_the_fallback() -> None:
    rows: list[dict[str, Any]] = []
    for hour in range(8):
        rows = merge_degradations(rows, {("m", "a"): 2, ("m", "b"): 1}, at_utc=_utc(hour), healthy=True)
    assert _streaks(rows) == {"a": 7 * 3600.0, "b": 7 * 3600.0}
    assert _streaks(rows, enabled=False) == {}  # a job switched off is not failing
    # A run that failed before the read says nothing about it; a healthy one without it ends the series.
    rows = merge_degradations(rows, {("m", "a"): 1}, at_utc=_utc(8), healthy=False)
    assert _streaks(rows) == {"a": 8 * 3600.0, "b": 7 * 3600.0}
    rows = merge_degradations(rows, {("m", "a"): 1}, at_utc=_utc(9), healthy=True)
    assert _streaks(rows) == {"a": 9 * 3600.0, "b": 0.0}
    assert {r["op"]: r["total"] for r in rows} == {"a": 18, "b": 8}  # counters never go back


def test_the_table_of_one_job_is_bounded_and_keeps_its_pairs() -> None:
    found = {("m", f"op{i:03d}"): 1 for i in range(200)}
    first = merge_degradations([], found, at_utc=_utc(0), healthy=True)
    assert len(first) == MAX_ROWS and sum(r["total"] for r in first) == 200
    louder = {pair: (50 if pair == ("m", "op150") else n) for pair, n in found.items()}
    second = merge_degradations(first, louder, at_utc=_utc(1), healthy=True)
    assert {r["op"] for r in second} == {r["op"] for r in first}


def test_the_table_survives_a_restart_and_a_status_file_of_another_build(tmp_path: Path) -> None:
    job = _job("j", f"{NOTE}note('m', 'read')")
    _worker(tmp_path, job).run_job(job)
    restarted = _worker(tmp_path, job)
    restarted.run_job(job)
    assert _entry(tmp_path, "j")["degradations"][0]["total"] == 2
    path = tmp_path / "paper" / "hl_worker_status.json"
    for old in (None, "x", [1, {"module": "m"}, {"module": "m", "op": "read", "total": None}]):
        doc = _status(tmp_path)
        doc["jobs"][0]["degradations"] = old
        if old is None:
            del doc["jobs"][0]["degradations"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert _worker(tmp_path, job).run_job(job) == 0
        assert _entry(tmp_path, "j")["degradations"][0]["total"] == 1


def test_fallbacks_of_the_worker_itself_are_exported(tmp_path: Path) -> None:
    from hl_quant.common.degradation import note_degraded

    worker = _worker(tmp_path)
    assert "worker_degradations" not in worker.publish_status()
    note_degraded("hl_quant.portfolio.issuer_peg", "quote:usdai")
    got = _worker_samples(worker.publish_status())
    assert got['hl_degradations_total{worker_job="hl-worker",module="portfolio.issuer_peg",op="quote"}'] == 1.0
    assert "worker_degradations" not in _worker(tmp_path).publish_status()  # a new process starts from zero


def test_an_interrupted_run_leaves_the_table_alone(tmp_path: Path) -> None:
    job = _job("j", f"{NOTE}note('m', 'read')")

    def runner(cmd: list[str], env: dict[str, str], timeout_s: float) -> int:
        worker._stop_event.set()
        worker._thread_local.last_degradations = {("m", "read"): 1}
        return -15

    worker = _worker(tmp_path, job, runner=runner)
    worker.run_job(job)
    assert _entry(tmp_path, "j")["state"] == "interrupted" and "degradations" not in _entry(tmp_path, "j")


def test_a_long_series_has_a_soft_alert() -> None:
    prom, graf = _alert_rules()
    p, g = prom["HLJobSourceDegraded"], graf["hl-warn-job-source-degraded"]
    assert p["expr"] == "hl_degradation_streak_seconds > 21600"
    assert g["data"][0]["model"]["expr"] == "hl_degradation_streak_seconds"
    assert g["data"][1]["model"]["conditions"][0]["evaluator"] == {"type": "gt", "params": [21600]}
    assert p["labels"]["severity"] == g["labels"]["severity"] == "warning" and p["for"] == g["for"]


# --------------------------------------------------------------------------- 2. every artifact has its own limit


def _stale_by_the_shared_rule(data: Path, now: datetime) -> set[str]:
    """The artifacts ``HLArtifactStale`` would name, from the metrics of a real data directory."""
    got = _worker_samples(_status(data), collect_artifact_freshness(data / "paper", now_utc=now), now_utc=now)

    def by_artifact(metric: str) -> dict[str, float]:
        return {k.split('"')[1]: v for k, v in got.items() if k.startswith(metric + "{")}

    age, limit, on = (by_artifact(f"hl_artifact_{m}") for m in ("age_minutes", "sla_minutes", "enabled"))
    skipped = re.findall(r'hl_artifact_age_minutes{artifact!~"([^"]+)"}', _alert_rules()[0]["HLArtifactStale"]["expr"])[0]
    return {a for a in age if age[a] > limit[a] and on[a] == 1 and not re.fullmatch(skipped, a)}


def test_a_job_that_writes_nothing_is_stale_by_the_limit_of_its_own_artifact(tmp_path: Path) -> None:
    now = datetime.now(tz=timezone.utc)
    ages = {"mm_paper_queue": 40, "carry_risk_monitor": 70, "stat_arb_paper": 100, "autopilot": 100, "ai_council_tick": 400}
    for key, minutes in ages.items():
        path = tmp_path / "paper" / ARTIFACT_FILES[key]
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (now.timestamp() - minutes * 60,) * 2)
    _worker(tmp_path).publish_status(now)
    # All of them were quiet under the shared limit of 360 minutes, except the council, which had the right to its 400.
    assert _stale_by_the_shared_rule(tmp_path, now) == {"mm_paper_queue", "carry_risk_monitor", "stat_arb_paper"}


def test_the_artifact_rule_uses_the_limits_in_both_files() -> None:
    prom, graf = _alert_rules()
    for expr in (prom["HLArtifactStale"]["expr"], graf["hl-warn-artifact-stale"]["data"][0]["model"]["expr"]):
        assert "> hl_artifact_sla_minutes" in expr and "360" not in expr
        assert expr.rstrip().endswith("and on() hl_worker_up == 1")


def _producers() -> dict[str, tuple[str, ...]]:
    """Artifact -> the jobs that write it."""
    books = {"xsec_alpha_paper", "xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper", "promoted_alpha_pool_paper"}
    out = {key: (job,) for job, key in _JOB_ARTIFACT_KEY.items()}
    out |= {key: (job,) for key, job in ARTIFACT_TO_JOB_NAME.items()}
    out |= {key: (key, "xs_meta_combiner") for key in books}
    return out | {"benchmarks": ("autopilot_allocator",), "circuit_breaker": ("testnet_risk_probe",)}


def test_no_artifact_is_stale_between_two_runs_of_its_job() -> None:
    """The slowest slots of every job, so a new job cannot get a limit it breaks on schedule."""
    timeouts = {j.name: j.timeout_s for j in build_job_specs()} | {"xs_meta_combiner": 300.0}
    producers = _producers()
    checked = 0
    for key in ARTIFACT_FILES.keys() - {"worker_status", "autopilot_watch"}:
        for job in producers.get(key, (key,)):
            slots = JOB_SCHEDULE_BY_NAME[job]
            starts = [h * 60 + m for h in (slots.hours or range(24)) for m in slots.minutes]
            gap = max(b - a for a, b in zip(starts, [*starts[1:], starts[0] + 1440], strict=True))
            # The alert waits 15 minutes more; without them there is still room for a run that uses its whole timeout.
            assert ARTIFACT_SLA_MINUTES.get(key, 300) >= gap + min(15.0, timeouts[job] / 60), (key, job, gap)
            checked += 1
    assert checked >= len(ARTIFACT_FILES) - 2


# --------------------------------------------------------------------------- 3. the live stop watch


def _live_stop_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[WorkerScheduler, list[str], int]:
    """Two held XS books whose SOL short is far through its stop, and live prices that show it."""
    from tests.test_live_stop_watch import _snapshot_doc, _state, _write_state

    ticked: list[str] = []

    def runner(cmd: list[str], env: dict[str, str], timeout_s: float) -> int:
        ticked.append(next(book for book in books if f"hl_{book}" in " ".join(cmd)))
        return 0

    books = ("xs_funding_shock_paper", "xs_funding_vr_paper")
    now_ms = int(datetime(2027, 1, 5, 10, 33, tzinfo=timezone.utc).timestamp() * 1000)
    worker = _worker(tmp_path, *(j for j in build_job_specs() if j.name in books), runner=runner)
    for book in books:
        state = _state(last_tick_ms=now_ms - 30 * 60_000)
        for position in state["positions"].values():
            position["opened_ms"] = now_ms - 2 * 3_600_000
        _write_state(worker.paper_dir, f"hl_{book}", state)
    _write_state(worker.paper_dir, "hl_live_marks", {})
    prices = _snapshot_doc(now_ms, {"SOL": 195.0, "BTC": 100_000.0})
    (worker.paper_dir / "hl_live_marks" / "snapshot.json").write_text(json.dumps(prices), encoding="utf-8")
    monkeypatch.setattr(WorkerScheduler, "_exchange_marks", lambda *_a: None)
    return worker, ticked, now_ms


def _run_watch(worker: WorkerScheduler, monkeypatch: pytest.MonkeyPatch, now_ms: int, passes: int) -> None:
    """The real watch loop for ``passes`` passes."""
    import hl_quant.scheduling.watchers as watchers

    left = [passes]

    def wait(_timeout: float) -> bool:
        left[0] -= 1
        if left[0] == 0:
            worker._stop_event.set()
        return True

    monkeypatch.setattr(worker._stop_event, "wait", wait)
    monkeypatch.setattr(watchers.time, "time", lambda: now_ms / 1000)
    worker._watch_live_stops()
    worker._stop_event.clear()


def test_a_watch_that_fails_on_every_pass_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hl_quant.live_stop_watch as lsw

    worker, ticked, now_ms = _live_stop_worker(tmp_path, monkeypatch)
    assert "live_stop_watch" not in worker.publish_status()  # switched off: nothing to alert on
    real, broken = lsw.book_config, {"xs_funding_shock_paper"}

    def config(name: str) -> Any:
        if name in broken:
            raise AttributeError(name)
        return real(name)

    monkeypatch.setattr(lsw, "book_config", config)
    _run_watch(worker, monkeypatch, now_ms, passes=3)
    assert ticked == ["xs_funding_vr_paper"]  # the broken book does not take the other one's stop with it
    later = datetime.now(tz=timezone.utc) + timedelta(minutes=10)
    status = worker.publish_status(later)
    assert status["live_stop_watch"]["last_error"] == "xs_funding_shock_paper: AttributeError"
    got = _worker_samples(status)
    assert got["hl_live_stop_watch_failed_passes"] == 3.0
    assert 590.0 <= got["hl_live_stop_watch_ok_age_seconds"] <= 660.0

    broken.clear()
    _run_watch(worker, monkeypatch, now_ms, passes=1)
    assert ticked == ["xs_funding_vr_paper", "xs_funding_shock_paper"]
    got = _worker_samples(worker.publish_status())
    assert got["hl_live_stop_watch_failed_passes"] == 0.0 and got["hl_live_stop_watch_ok_age_seconds"] <= 2.0


@pytest.mark.parametrize("torn", ['{"equity_usd": 50000.0, "positions": {"SOL"', "", "[]", "{}"])
def test_a_book_that_cannot_be_read_is_not_a_checked_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torn: str) -> None:
    worker, ticked, now_ms = _live_stop_worker(tmp_path, monkeypatch)
    (worker.paper_dir / "hl_xs_funding_shock_paper" / "state.json").write_text(torn, encoding="utf-8")
    _run_watch(worker, monkeypatch, now_ms, passes=2)
    status = worker.publish_status()
    assert status["live_stop_watch"]["last_error"].startswith("xs_funding_shock_paper: ")
    assert _worker_samples(status)["hl_live_stop_watch_failed_passes"] == 2.0
    assert ticked == ["xs_funding_vr_paper"]


@pytest.mark.parametrize("outage", ["disconnected", "stale", "no BTC price"])
def test_without_live_prices_no_book_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outage: str) -> None:
    from tests.test_live_stop_watch import _snapshot_doc

    worker, ticked, now_ms = _live_stop_worker(tmp_path, monkeypatch)
    path = worker.paper_dir / "hl_live_marks" / "snapshot.json"
    fresh = path.read_text(encoding="utf-8")
    prices = {
        "disconnected": _snapshot_doc(now_ms, {"SOL": 195.0, "BTC": 100_000.0}) | {"ws_connected": False},
        "stale": _snapshot_doc(now_ms - 3_600_000, {"SOL": 195.0, "BTC": 100_000.0}),
        "no BTC price": _snapshot_doc(now_ms, {"SOL": 195.0}),
    }[outage]
    path.write_text(json.dumps(prices), encoding="utf-8")
    _run_watch(worker, monkeypatch, now_ms, passes=3)
    status = worker.publish_status()
    assert status["live_stop_watch"]["last_error"] == "xs_funding_shock_paper: LivePriceMissing, xs_funding_vr_paper: LivePriceMissing"
    assert _worker_samples(status)["hl_live_stop_watch_failed_passes"] == 3.0 and ticked == []
    path.write_text(fresh, encoding="utf-8")
    _run_watch(worker, monkeypatch, now_ms, passes=1)
    assert _worker_samples(worker.publish_status())["hl_live_stop_watch_failed_passes"] == 0.0 and len(ticked) == 2


def test_without_live_prices_an_empty_book_is_no_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_live_stop_watch import _write_state

    worker, _ticked, now_ms = _live_stop_worker(tmp_path, monkeypatch)
    (worker.paper_dir / "hl_live_marks" / "snapshot.json").unlink()
    for book in ("xs_funding_shock_paper", "xs_funding_vr_paper"):
        _write_state(worker.paper_dir, f"hl_{book}", {"equity_usd": 50_000.0, "positions": {}, "last_tick_ms": now_ms})
    _run_watch(worker, monkeypatch, now_ms, passes=2)
    assert _worker_samples(worker.publish_status())["hl_live_stop_watch_failed_passes"] == 0.0


def test_a_book_that_does_not_exist_yet_is_no_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, ticked, now_ms = _live_stop_worker(tmp_path, monkeypatch)
    shutil.rmtree(worker.paper_dir / "hl_xs_funding_shock_paper")
    _run_watch(worker, monkeypatch, now_ms, passes=1)
    assert _worker_samples(worker.publish_status())["hl_live_stop_watch_failed_passes"] == 0.0
    assert ticked == ["xs_funding_vr_paper"]


def test_another_plane_keeps_what_the_stop_watch_said(tmp_path: Path) -> None:
    books = [j for j in build_job_specs() if j.name == "xs_funding_shock_paper"]
    batch = _worker(tmp_path, *books, plane="batch")
    batch._note_live_stop_pass("KeyError")
    batch.publish_status()
    assert _worker(tmp_path, plane="execution").publish_status()["live_stop_watch"]["failed_passes"] == 1
    # The plane that owns the books and runs without the watch takes the record away.
    assert "live_stop_watch" not in _worker(tmp_path, *books, plane="batch").publish_status()


def test_the_stop_watch_has_an_alert() -> None:
    prom, graf = _alert_rules()
    p, g = prom["HLLiveStopWatchFailing"], graf["hl-warn-live-stop-watch"]
    assert p["expr"] == "hl_live_stop_watch_failed_passes > 0 or hl_live_stop_watch_ok_age_seconds > 1800"
    assert g["data"][0]["model"]["expr"].replace("> bool", ">") == (
        "(hl_live_stop_watch_failed_passes > 0) + (hl_live_stop_watch_ok_age_seconds > 1800)"
    )
    assert p["for"] == g["for"] == "5m"


# --------------------------------------------------------------------------- 4. defensive mode of the fund, disk space


def test_defensive_mode_reaches_the_metric_and_both_alerts(tmp_path: Path) -> None:
    now_ms = int((T0 + timedelta(hours=10, minutes=45)).timestamp() * 1000)
    tick_ms = now_ms - 5 * 60_000
    opened = {"day_utc": now_ms // 86_400_000, "opening_net_usd": 250_000.0, "peak_net_usd": 250_000.0, "mode": "normal"}
    fund = {
        "last_tick_ms": tick_ms,
        "net_equity_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "sleeve_allocations_usd": {"cex_dex_paper": 50_000.0},
        "last_sleeve_equities": {"cex_dex_paper": 50_000.0},
        "risk_telemetry": {"loss_budget": opened},
    }
    write_json_atomic(tmp_path / "hl_autopilot" / "state.json", fund)
    write_json_atomic(tmp_path / "hl_cex_dex_paper" / "state.json", {"equity_usd": 45_000.0})
    check_paper_book(tmp_path, now_ms=now_ms, mids={}, policy=primary_policy())
    now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    assert _worker_samples({}, data_root=tmp_path, now_utc=now)["hl_autopilot_loss_mode"] == 2.0
    # The next fund tick hides the gauge until the watch has seen the new book: a plain ``== 2`` would start its
    # ``for`` anew every hour, so both rules look at a window.
    write_json_atomic(tmp_path / "hl_autopilot" / "state.json", {**fund, "last_tick_ms": now_ms + 1})
    assert "hl_autopilot_loss_mode" not in _worker_samples({}, data_root=tmp_path, now_utc=now)

    prom, graf = _alert_rules()
    soon, day = prom["HLAutopilotDefensiveMode"], prom["HLAutopilotDefensiveOverDay"]
    assert (soon["expr"], soon["for"]) == ("last_over_time(hl_autopilot_loss_mode[10m]) == 2", "5m")
    assert "min_over_time(hl_autopilot_loss_mode[1d]) == 2" in day["expr"] and "offset 1d) == 2" in day["expr"]
    for uid, window in (("hl-warn-autopilot-defensive", "[10m]"), ("hl-warn-autopilot-defensive-day", "[1d]")):
        query, threshold = (step["model"] for step in graf[uid]["data"])
        assert window in query["expr"]
        assert threshold["conditions"][0]["evaluator"] == {"type": "gt", "params": [1]}


def test_free_disk_space_is_known_before_the_daily_copy_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _worker(tmp_path)
    free = shutil.disk_usage(tmp_path).free
    assert _worker_samples(worker.publish_status())["hl_data_disk_free_bytes"] == pytest.approx(free, rel=0.05)

    prom, graf = _alert_rules()
    limit = graf["hl-warn-data-disk-space"]["data"][1]["model"]["conditions"][0]["evaluator"]
    assert prom["HLDataDiskSpaceLow"]["expr"] == f"hl_data_disk_free_bytes < {limit['params'][0]}" and limit["type"] == "lt"
    compose = (ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8")
    reserve_gb = float(re.findall(r"HL_BACKUP_MIN_FREE_GB:-([\d.]+)", compose)[0])
    assert limit["params"][0] > reserve_gb * 1e9

    def unreadable(_path: Path) -> Any:
        raise OSError("gone")

    monkeypatch.setattr("hl_quant.scheduling.status.shutil.disk_usage", unreadable)
    assert "data_disk_free_bytes" not in worker.publish_status()


# --------------------------------------------------------------------------- 5. stray processes and silent schedules

_STUBBORN_CHILD = (
    "import signal, sys, time, os, pathlib\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
    "time.sleep(60)\n"
)


def _family(pid_file: Path) -> list[str]:
    """A job that obeys SIGTERM with a child that does not."""
    code = (
        "import subprocess, sys, time, pathlib\n"
        f"subprocess.Popen([sys.executable, '-c', {_STUBBORN_CHILD!r}, {str(pid_file)!r}])\n"
        "time.sleep(60)\n"
    )
    return [sys.executable, "-c", code]


def _wait_for(condition: Callable[[], bool], seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


def _is_gone(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not state or state.startswith("Z")  # an orphan waits for PID 1 to reap it


@pytest.mark.parametrize("ending", ["timeout", "shutdown"])
def test_a_child_that_ignores_sigterm_does_not_outlive_its_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    monkeypatch.setattr("hl_quant.scheduling.processes._TERM_GRACE_S", 1.0)
    pid_file = tmp_path / "pid"
    worker = _worker(tmp_path)
    codes: list[int] = []
    timeout_s = 3.0 if ending == "timeout" else 60.0
    job = threading.Thread(target=lambda: codes.append(worker._subprocess_runner(_family(pid_file), dict(os.environ), timeout_s)))
    job.start()
    assert _wait_for(lambda: pid_file.is_file() and bool(pid_file.read_text()))
    child = int(pid_file.read_text())
    try:
        assert not _is_gone(child)
        if ending == "shutdown":
            worker._stop_event.set()
            worker.terminate_active_children(grace_sec=1.0)
        job.join(timeout=15.0)
        assert not job.is_alive() and codes == ([124] if ending == "timeout" else [-15])
        assert _wait_for(lambda: _is_gone(child), 3.0)
    finally:
        if not _is_gone(child):
            os.kill(child, signal.SIGKILL)


def test_a_child_gets_the_rest_of_the_grace_after_its_job_has_exited(tmp_path: Path) -> None:
    done = tmp_path / "done"
    child = _STUBBORN_CHILD.replace("signal.SIG_IGN", "lambda *_: (time.sleep(1.5), pathlib.Path(sys.argv[2]).write_text('ok'), sys.exit())")
    pid_file = tmp_path / "pid"
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}, {str(pid_file)!r}, {str(done)!r}])\n"
        "time.sleep(60)\n"
    )
    assert _worker(tmp_path)._subprocess_runner([sys.executable, "-c", code], dict(os.environ), 3.0) == 124
    assert done.read_text() == "ok"


@pytest.mark.parametrize(
    ("name", "schedulers"),
    [("docker-compose.dokploy.yml", {"worker"}), ("docker-compose.yml", {"worker", "worker-exec", "worker-batch"})],
)
def test_pid_1_of_the_worker_container_reaps_orphans(name: str, schedulers: set[str]) -> None:
    services = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]
    assert {service for service, spec in services.items() if spec.get("init") is True} == schedulers


def _lag(status: dict[str, Any], hours: float, name: str = "j") -> float | None:
    got = _worker_samples(status, now_utc=T0 + timedelta(hours=hours))
    return got.get(f'hl_worker_job_phase_lag_seconds{{worker_job="{name}"}}')


def test_a_job_that_has_never_started_becomes_late(tmp_path: Path) -> None:
    job = _job("j", "", cron_expr="30 * * * *", minutes=(30,))
    status = _worker(tmp_path, job).publish_status(T0)
    status["jobs"][0]["enabled_since_utc"] = _utc(0)
    (tmp_path / "paper" / "hl_worker_status.json").write_text(json.dumps(status), encoding="utf-8")
    # Restarts do not move the moment: with a deploy a day a daily job would never be late.
    status = _worker(tmp_path, job).publish_status(T0 + timedelta(hours=1))
    assert status["jobs"][0]["enabled_since_utc"] == _utc(0) and status["jobs"][0]["last_started_at_utc"] is None
    assert _lag(status, 1.5) is None  # one slot (00:30) is not a stopped job yet
    assert _lag(status, 1.75) == 1.25 * 3600


def test_a_job_switched_on_again_is_not_late_for_the_time_it_was_off(tmp_path: Path) -> None:
    on = [True]
    job = _job("j", "", cron_expr="30 21 * * *", minutes=(30,), hours=(21,), is_enabled=lambda: (on[0], "env"))
    worker = _worker(tmp_path, job)
    worker._state["j"].update(state="ok", last_started_at_utc=_utc(-2.5), enabled_since_utc=_utc(-100))
    on[0] = False
    assert worker.publish_status(T0)["jobs"][0]["enabled_since_utc"] is None
    on[0] = True
    status = worker.publish_status(T0 + timedelta(hours=72))
    status["jobs"][0]["state"] = "ok"
    assert (_lag(status, 73) or 0.0) <= 120.0
    assert (_lag(status, 72 + 24) or 0.0) > 120.0  # the first slot after that counts again


def test_a_status_file_of_an_older_build_gives_no_false_alarm(tmp_path: Path) -> None:
    job = _job("j", "", cron_expr="30 * * * *", minutes=(30,))
    path = tmp_path / "paper" / "hl_worker_status.json"
    status = _worker(tmp_path, job).publish_status()
    del status["jobs"][0]["enabled_since_utc"]
    path.write_text(json.dumps(status), encoding="utf-8")
    fresh = _parse(_worker(tmp_path, job).publish_status()["jobs"][0]["enabled_since_utc"])
    assert abs((datetime.now(tz=timezone.utc) - fresh).total_seconds()) < 60


def _parse(raw: str) -> datetime:
    return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)


def test_a_job_switched_off_or_gone_has_an_alert_of_its_own() -> None:
    prom, graf = _alert_rules()
    p, g = prom["HLWorkerJobSwitchedOff"], graf["hl-warn-worker-job-switched-off"]
    # ``unless`` and not ``== 0``: an opt-in job without its variable is not in the list at all.
    for expr in (" ".join(p["expr"].split()), g["data"][0]["model"]["expr"]):
        assert "max_over_time(hl_worker_job_enabled[1d])" in expr
        assert "unless on(worker_job) hl_worker_job_enabled == 1" in expr
        assert expr.endswith("and on() hl_worker_up == 1")
    assert p["for"] == g["for"] == "10m"
