"""Targeted regression tests for C2, C5, H12, M2, M6, L2 fixes across scheduler, carry monitor,
in-process runner, activity log, Prometheus/OpenMetrics exporter, Grafana alerts, and Dokploy compose.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml

from hl_quant.api.app import _tail_jsonl_lines
from hl_quant.apps.inprocess_worker import InProcessJobSpec, InProcessLoopRunner
from hl_quant.hl_activity_log import build_activity_log_payload
from hl_quant.metrics import build_openmetrics_text, render_prometheus_metrics
from hl_quant.scheduler import (
    CARRY_SLEEVE_NAMES,
    WorkerScheduler,
    build_carry_sleeve_cmd,
    build_job_specs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_carry_risk_monitor():
    path = REPO_ROOT / "scripts" / "analytics" / "run_hl_carry_risk_monitor.py"
    spec = importlib.util.spec_from_file_location("run_hl_carry_risk_monitor_fixes_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_prom_samples(prom_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        series, _, raw_val = line.rpartition(" ")
        out[series] = float(raw_val)
    return out


# --------------------------------------------------------------------------- C2: DRY CLI flags + flock


def test_c2_carry_risk_monitor_100pct_cli_flag_parity_with_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crm = _load_carry_risk_monitor()
    jobs = {j.name: j for j in build_job_specs()}

    # All 4 carry sleeves have canonical ledger_lock_name matching their sleeve name
    for sleeve in CARRY_SLEEVE_NAMES:
        assert jobs[sleeve].ledger_lock_name == sleeve

    # 1) Default environment parity
    crm_cmds_default = dict(crm.build_sleeve_commands(REPO_ROOT, tmp_path / "paper", python_exe=sys.executable))
    for sleeve in CARRY_SLEEVE_NAMES:
        sched_cmd = jobs[sleeve].build_command(REPO_ROOT, tmp_path, False)
        assert crm_cmds_default[sleeve] == sched_cmd + ["--exit-only"], f"CLI drift for {sleeve} under defaults"

    # 2) Heavily customized environment parity (every carry flag toggled/overridden)
    custom_env = {
        "HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS": "2.5",
        "HL_SPOT_PERP_MIN_PAYBACK_HOLD_MULT": "2.0",
        "HL_SPOT_PERP_HURDLE_AMORT_DAYS": "21.0",
        "HL_SPOT_PERP_UETH_COLLAT_APR": "3.1",
        "HL_SPOT_PERP_UBTC_COLLAT_APR": "1.2",
        "HL_SPOT_PERP_MIN_HOLD_PASSIVE_UW_H": "72.0",
        "HL_SPOT_PERP_HLP_RESERVE_SHARE": "0.10",
        "HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE": "0.15",
        "HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE": "0.05",
        "HL_SPOT_PERP_PORTFOLIO_MARGIN": "false",
        "HL_CROSS_DEX_ENTRY_APR_PCT": "30.0",
        "HL_CROSS_DEX_MIN_OTHER_OI_USD": "500000",
        "HL_CROSS_DEX_MAX_LEG_OI_SHARE": "0.03",
        "HL_CROSS_DEX_MAX_SLOTS": "9",
        "HL_CROSS_DEX_SLOT_NOTIONAL_USD": "7500",
        "HL_CROSS_DEX_PER_LEG_LEVERAGE": "2.5",
        "HL_CROSS_DEX_REQUIRE_7D_STABILITY": "true",
        "HL_CROSS_DEX_ENABLE_PARADEX": "true",
        "HL_CROSS_DEX_ENABLE_DYDX": "true",
        "HL_CROSS_DEX_ENABLE_ASTER": "false",
        "HL_CROSS_DEX_ENABLE_VARIATIONAL": "false",
        "HL_CROSS_DEX_ENABLE_GRVT": "false",
        "HL_HIP3_ALLOWED_DEXES": "xyz,io",
        "HL_HIP3_ORACLE_DIV_ALLOWLIST": "NVDA,AAPL",
        "HL_HIP3_MIN_CLEAN_STREAK": "4",
        "HL_HIP3_MIN_EXEC_BASIS_BPS": "3.5",
        "HL_HIP3_MIN_LEG_OI_USD": "250000",
        "HL_HIP3_CHILD_CLIP_USD": "3000",
        "HL_HIP3_UNDERWATER_ROE_EXIT": "false",
        "HL_HIP3_CONCAVE_CHILD_SLICING": "false",
        "HL_HIP3_ALLOW_US_OVERNIGHT": "false",
        "HL_HIP3_ENABLE_LIGHTER_RWA": "false",
        "HL_HIP3_ENABLE_VARIATIONAL_RWA": "false",
        "HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY": "false",
        "HL_CEX_DEX_CHILD_CLIP_USD": "4000",
        "HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT": "28.0",
        "HL_CEX_DEX_KRAKEN_MIN_PERSISTENCE_TICKS": "3",
        "HL_CEX_DEX_KRAKEN_MIN_OI_USD": "2000000",
        "HL_CEX_DEX_REQUIRE_EWMA_6H_SPOT_RATIO": "0.85",
        "HL_CEX_DEX_MAX_SLOTS": "8",
        "HL_CEX_DEX_SLOT_NOTIONAL_USD": "6000",
        "HL_CEX_DEX_PER_LEG_LEVERAGE": "2.0",
        "HL_CEX_DEX_STREAK_DECAY_HYSTERESIS": "false",
        "HL_CEX_DEX_DISCRETE_SETTLEMENT": "false",
    }
    for k, v in custom_env.items():
        monkeypatch.setenv(k, v)

    crm_cmds_custom = dict(crm.build_sleeve_commands(REPO_ROOT, tmp_path / "paper", python_exe=sys.executable))
    for sleeve in CARRY_SLEEVE_NAMES:
        sched_cmd = jobs[sleeve].build_command(REPO_ROOT, tmp_path, False)
        assert crm_cmds_custom[sleeve] == sched_cmd + ["--exit-only"], f"CLI drift for {sleeve} under custom env"

    with pytest.raises(ValueError, match="Unknown carry sleeve"):
        build_carry_sleeve_cmd("unknown_sleeve", REPO_ROOT, tmp_path / "paper")


def test_c2_carry_risk_monitor_and_scheduler_share_ledger_flock(tmp_path: Path) -> None:
    crm = _load_carry_risk_monitor()
    paper_dir = tmp_path / "paper"
    locks_dir = paper_dir / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hold spot_perp_paper's ledger lock (same path WorkerScheduler uses: locks/ledger_<sleeve>.lock)
    lock_file = locks_dir / "ledger_spot_perp_paper.lock"
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    invoked: list[str] = []

    def fake_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        invoked.append(Path(cmd[1]).name)
        return SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")

    try:
        payload = crm.run_carry_risk_monitor(
            root=REPO_ROOT,
            data_root=paper_dir,
            timeout_s=5.0,
            lock_timeout_s=0.05,
            runner=fake_runner,
        )
    finally:
        os.close(fd)

    by_sleeve = {s["sleeve"]: s for s in payload["sleeves"]}
    assert "run_hl_spot_perp_paper_tick.py" not in invoked
    assert len(invoked) == len(CARRY_SLEEVE_NAMES) - 1
    assert by_sleeve["spot_perp_paper"]["ok"] is True
    assert by_sleeve["spot_perp_paper"]["skipped"] is True
    assert by_sleeve["spot_perp_paper"]["skip_reason"] == "ledger_lock_busy"
    assert payload["errors_count"] == 0

    # 2) Held briefly by scheduler batch thread -> monitor waits and runs strictly AFTER release
    events: list[tuple[str, float]] = []
    cd_lock_file = locks_dir / "ledger_cross_dex_paper.lock"
    fd2 = os.open(cd_lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _release_soon() -> None:
        time.sleep(0.12)
        events.append(("batch_release", time.monotonic()))
        os.close(fd2)

    def tracking_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        if "cross_dex" in cmd[1]:
            events.append(("monitor_start", time.monotonic()))
        return SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")

    rel_thread = threading.Thread(target=_release_soon)
    rel_thread.start()
    try:
        payload2 = crm.run_carry_risk_monitor(
            root=REPO_ROOT,
            data_root=paper_dir,
            timeout_s=5.0,
            lock_timeout_s=2.0,
            runner=tracking_runner,
        )
    finally:
        rel_thread.join(timeout=3.0)

    assert payload2["errors_count"] == 0
    ev_map = dict(events)
    assert "batch_release" in ev_map and "monitor_start" in ev_map
    assert ev_map["monitor_start"] >= ev_map["batch_release"]


# --------------------------------------------------------------------------- C5 + M6: Multi-plane status & metrics


def test_c5_scheduler_preserves_inprocess_heartbeat_per_plane_sha_and_deterministic_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_SCHEDULER_INPROCESS_FAST_JOBS", "true")
    monkeypatch.setenv("HL_BUILD_SHA", "execsha11111")
    sched_exec = WorkerScheduler(data_dir=tmp_path, plane="execution", telegram_enabled=False)
    assert sched_exec._inprocess_runner is not None

    t0 = datetime(2026, 12, 8, 12, 0, 5, tzinfo=timezone.utc)
    sched_exec._inprocess_runner.run_once(force=True, now_utc=t0)

    # Scheduler publish_status on execution plane must preserve in_process_heartbeat_utc & record build_sha
    t1 = datetime(2026, 12, 8, 12, 0, 15, tzinfo=timezone.utc)
    pub_exec = sched_exec.publish_status(now_utc=t1)
    assert pub_exec["planes"]["execution"]["in_process_heartbeat_utc"] == "2026-12-08 12:00:05 UTC"
    assert pub_exec["planes"]["execution"]["build_sha"] == "execsha11111"

    # Batch plane publishes with different SHA -> preserves execution plane & produces identical deterministic job order
    monkeypatch.setenv("HL_BUILD_SHA", "batchsha2222")
    sched_batch = WorkerScheduler(data_dir=tmp_path, plane="batch", telegram_enabled=False)
    t2 = datetime(2026, 12, 8, 12, 0, 20, tzinfo=timezone.utc)
    pub_batch = sched_batch.publish_status(now_utc=t2)
    assert pub_batch["plane"] == "multi"
    assert pub_batch["planes"]["execution"]["in_process_heartbeat_utc"] == "2026-12-08 12:00:05 UTC"
    assert pub_batch["planes"]["execution"]["build_sha"] == "execsha11111"
    assert pub_batch["planes"]["batch"]["build_sha"] == "batchsha2222"

    # Execution plane publishes again -> job order must remain 100% identical (no thrashing between planes)
    monkeypatch.setenv("HL_BUILD_SHA", "execsha11111")
    pub_exec_2 = sched_exec.publish_status(now_utc=t2 + timedelta(seconds=5))
    assert [j["name"] for j in pub_batch["jobs"]] == [j["name"] for j in pub_exec_2["jobs"]]
    assert pub_exec_2["planes"]["execution"]["in_process_heartbeat_utc"] == "2026-12-08 12:00:05 UTC"


def test_c5_m6_metrics_multi_plane_worst_heartbeat_and_per_plane_gauges() -> None:
    now = datetime(2026, 12, 8, 12, 10, 0, tzinfo=timezone.utc)
    # execution is fresh (10s old), batch crashed (600s old)
    overview = {
        "worker_status": {
            "plane": "multi",
            "build_sha": "execsha11111",
            "heartbeat_utc": "2026-12-08 12:09:50 UTC",
            "planes": {
                "execution": {
                    "heartbeat_utc": "2026-12-08 12:09:50 UTC",
                    "in_process_heartbeat_utc": "2026-12-08 12:09:55 UTC",
                    "build_sha": "execsha11111abcdef",
                    "jobs_count": 6,
                },
                "batch": {
                    "heartbeat_utc": "2026-12-08 12:00:00 UTC",
                    "build_sha": "batchsha2222abcdef",
                    "jobs_count": 26,
                },
            },
            "jobs": [],
        }
    }
    samples = _parse_prom_samples(render_prometheus_metrics(overview, now_utc=now))
    assert samples["hl_worker_heartbeat_age_seconds"] == pytest.approx(600.0)
    assert samples["hl_worker_up"] == 0.0  # HLWorkerDown fires when batch plane dies!
    assert samples['hl_worker_plane_up{plane="execution"}'] == 1.0
    assert samples['hl_worker_plane_up{plane="batch"}'] == 0.0
    assert samples['hl_worker_plane_heartbeat_age_seconds{plane="execution"}'] == pytest.approx(10.0)
    assert samples['hl_worker_plane_heartbeat_age_seconds{plane="batch"}'] == pytest.approx(600.0)
    assert samples['hl_worker_build_info{plane="execution",sha="execsha11111"}'] == 1.0
    assert samples['hl_worker_build_info{plane="batch",sha="batchsha2222"}'] == 1.0

    # When both planes are healthy, hl_worker_up == 1 and age == max(10, 45) == 45
    overview["worker_status"]["planes"]["batch"]["heartbeat_utc"] = "2026-12-08 12:09:15 UTC"
    samples_ok = _parse_prom_samples(render_prometheus_metrics(overview, now_utc=now))
    assert samples_ok["hl_worker_heartbeat_age_seconds"] == pytest.approx(45.0)
    assert samples_ok["hl_worker_up"] == 1.0
    assert samples_ok['hl_worker_plane_up{plane="batch"}'] == 1.0


# --------------------------------------------------------------------------- H12: InProcess throttle & alerts


def test_h12_inprocess_worker_throttles_ok_runs_preserves_heartbeat_and_dispatches_alerts(
    tmp_path: Path,
) -> None:
    outcomes: list[dict[str, Any]] = [
        {"ok": True, "detail": "ok1"},
        {"ok": True, "detail": "ok2"},
        {"ok": True, "detail": "ok3"},
        {"ok": False, "detail": "bad", "error": "boom 0x" + "f" * 64},
        {"ok": False, "detail": "still_bad", "error": "still_boom"},
        {"ok": True, "detail": "recovered"},
        {"ok": True, "detail": "ok_suppressed"},
        {"ok": True, "detail": "ok_after_15m"},
    ]
    alerts: list[str] = []

    def _handler(_data_dir: Path) -> dict[str, Any]:
        return outcomes.pop(0)

    spec = InProcessJobSpec(name="bus_health_probe", interval_s=20.0, handler=_handler, plane="execution")
    runner = InProcessLoopRunner(
        data_dir=tmp_path,
        plane="execution",
        jobs=[spec],
        alert_sender=alerts.append,
        alert_cooldown_s=3600.0,
    )

    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    # 1) First ok -> logged
    runner.run_job(spec, now_utc=t0)
    # 2) +20s ok -> NOT logged to jsonl, but status updated
    runner.run_job(spec, now_utc=t0 + timedelta(seconds=20))
    # 3) +14m ok -> NOT logged to jsonl, but status updated
    runner.run_job(spec, now_utc=t0 + timedelta(minutes=14))
    runs_after_3 = [json.loads(ln) for ln in (tmp_path / "hl_worker_runs.jsonl").read_text().splitlines() if ln.strip()]
    assert len(runs_after_3) == 1
    st = json.loads((tmp_path / "hl_worker_status.json").read_text())
    job_st = next(j for j in st["jobs"] if j["name"] == "bus_health_probe")
    assert job_st["runs_ok"] == 3
    assert st["planes"]["execution"]["in_process_heartbeat_utc"] == "2026-12-08 12:14:00 UTC"

    # 4) Failure -> ALWAYS logged + alert dispatched with redacted secret + alerted_failed=True
    t_fail1 = t0 + timedelta(minutes=14, seconds=20)
    runner.run_job(spec, now_utc=t_fail1)
    assert len(alerts) == 1
    assert "сбой bus_health_probe" in alerts[0]
    assert "f" * 64 not in alerts[0]
    assert "0x[REDACTED_KEY]" in alerts[0]
    st_fail = json.loads((tmp_path / "hl_worker_status.json").read_text())
    job_fail = next(j for j in st_fail["jobs"] if j["name"] == "bus_health_probe")
    assert job_fail["alerted_failed"] is True
    assert job_fail["last_failure_alert_utc"] == "2026-12-08 12:14:20 UTC"

    # 5) Second failure within cooldown -> ALWAYS logged, alert suppressed
    runner.run_job(spec, now_utc=t0 + timedelta(minutes=14, seconds=40))
    assert len(alerts) == 1

    # 6) Recovery failed -> ok -> ALWAYS logged + recovery alert + alerted_failed cleared
    t_rec = t0 + timedelta(minutes=15, seconds=0)
    runner.run_job(spec, now_utc=t_rec)
    assert len(alerts) == 2
    assert "восстановлен bus_health_probe" in alerts[1]
    st_rec = json.loads((tmp_path / "hl_worker_status.json").read_text())
    job_rec = next(j for j in st_rec["jobs"] if j["name"] == "bus_health_probe")
    assert job_rec["alerted_failed"] is False
    assert job_rec["last_failure_alert_utc"] is None

    # 7) Stable ok 20s later -> throttled; 8) +15m later -> logged!
    runner.run_job(spec, now_utc=t_rec + timedelta(seconds=20))
    runner.run_job(spec, now_utc=t_rec + timedelta(minutes=15))

    final_runs = [json.loads(ln) for ln in (tmp_path / "hl_worker_runs.jsonl").read_text().splitlines() if ln.strip()]
    # Logged: #1 (first ok), #4 (fail1), #5 (fail2), #6 (recovery ok), #8 (+15m ok) = 5 records out of 8 runs
    assert [(r["state"], r["detail"]) for r in final_runs] == [
        ("ok", "ok1"),
        ("failed", "bad"),
        ("failed", "still_bad"),
        ("ok", "recovered"),
        ("ok", "ok_after_15m"),
    ]


# --------------------------------------------------------------------------- H12 + L2: Activity Log fixes


def test_h12_l2_activity_log_preserves_old_failures_maps_strategies_and_nan_pnl_is_none(tmp_path: Path) -> None:
    t0 = 1_796_500_000_000
    rows: list[dict[str, Any]] = [
        # Buried failure well before the last 300 lines
        {"ts_ms": t0, "job": "autopilot_allocator", "state": "failed", "exit_code": 1, "duration_s": 5.0, "last_error": "buried_err"},
    ]
    # Add 400 ok records after the failure, including stat_arb_exit_monitor, xs_meta_combiner, and all 5 XS strategies
    special_jobs = [
        "autopilot_allocator",
        "stat_arb_exit_monitor",
        "xs_meta_combiner",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
    ]
    for i in range(1, 401):
        jname = special_jobs[i - 1] if i <= len(special_jobs) else "bus_health_probe"
        rows.append(
            {
                "ts_ms": t0 + i * 1_000,
                "job": jname,
                "state": "ok",
                "exit_code": 0,
                "duration_s": 0.1,
                "attempts": 1,
                "last_error": None,
            }
        )
    # Place special jobs at the tail too so they appear in the 300-line tail
    for idx, jname in enumerate(special_jobs, start=401):
        rows.append(
            {
                "ts_ms": t0 + idx * 1_000,
                "job": jname,
                "state": "ok",
                "exit_code": 0,
                "duration_s": 0.2,
                "attempts": 1,
                "last_error": None,
            }
        )
    (tmp_path / "hl_worker_runs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    # Seed an OPEN trade with NaN final_net_pnl_usd and a CLOSE trade with finite PnL
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"ts_ms": t0 + 900_000, "action": "OPEN", "base_symbol": "BTC", "leg_notional_usd": 5000.0, "final_net_pnl_usd": float("nan")},
            {"ts_ms": t0 + 901_000, "action": "CLOSE", "base_symbol": "BTC", "leg_notional_usd": 5000.0, "final_net_pnl_usd": 12.3456},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "trades.parquet")

    payload = build_activity_log_payload(
        tmp_path,
        tail_fn=lambda p, n: _tail_jsonl_lines(p, max_lines=n),
        limit=500,
    )
    events = payload["events"]

    # 1) Buried failure survived tail window
    failed_evs = [e for e in events if e["category"] == "scheduler" and e["level"] == "error"]
    assert len(failed_evs) == 1
    assert failed_evs[0]["context"]["last_error"] == "buried_err"
    assert failed_evs[0]["strategy_id"] == "autopilot"

    # 2) Strategy IDs mapped cleanly for autopilot_allocator, stat_arb_exit_monitor, xs_meta_combiner & 5 XS sleeves
    by_job = {e["context"]["job"]: e["strategy_id"] for e in events if e["category"] == "scheduler"}
    assert by_job["autopilot_allocator"] == "autopilot"
    assert by_job["stat_arb_exit_monitor"] == "stat_arb_paper"
    assert by_job["xs_meta_combiner"] == "xs_meta_combiner"
    assert by_job["xsec_alpha_paper"] == "xsec_alpha_paper"
    assert by_job["xs_funding_shock_paper"] == "xs_funding_shock_paper"
    assert by_job["xs_session_vol_paper"] == "xs_session_vol_paper"
    assert by_job["xs_clv_pressure_paper"] == "xs_clv_pressure_paper"
    assert by_job["xs_funding_vr_paper"] == "xs_funding_vr_paper"

    # 3) OPEN trade with NaN PnL produces None (NOT 0.0)
    trade_evs = {e["context"]["action"]: e for e in events if e["category"] == "trade"}
    assert trade_evs["OPEN"]["context"]["final_net_pnl_usd"] is None
    assert trade_evs["CLOSE"]["context"]["final_net_pnl_usd"] == pytest.approx(12.3456)


# --------------------------------------------------------------------------- H12: Missing metrics & ALO split


def test_h12_metrics_hyperevm_funding_micro_artifact_enabled_and_alo_reject_split(tmp_path: Path) -> None:
    now = datetime(2026, 12, 8, 12, 0, 30, tzinfo=timezone.utc)
    # Write summary.json with 0 rejects & 95 routine MM cancels out of 100 submitted (legacy mixed ratio 0.95!)
    (tmp_path / "hl_order_ledger").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_order_ledger" / "summary.json").write_text(
        json.dumps(
            {
                "alo_submitted_count": 100,
                "alo_rejected_count": 2,
                "alo_cancelled_count": 90,
                "filled_count": 8,
                "alo_reject_cancel_ratio": 0.92,
            }
        ),
        encoding="utf-8",
    )

    overview = {
        "worker_status": {
            "heartbeat_utc": "2026-12-08 12:00:00 UTC",
            "jobs": [
                {"name": "spot_perp_paper", "enabled": True, "state": "ok"},
                {"name": "metamodel_paper", "enabled": False, "state": "disabled"},
                {"name": "testnet_reconciliation", "enabled": False, "state": "disabled"},
                {"name": "testnet_risk_probe", "enabled": False, "state": "disabled"},
            ],
        },
        "artifact_freshness": {
            "spot_perp_paper": {"exists": True, "age_minutes": 5.0},
            "metamodel_paper": {"exists": False, "disabled": True},
            "reconciliation": {"exists": False},
            "circuit_breaker": {"exists": False},
        },
        "hyperevm": {
            "chain": {"block_number": 2_000_000, "rpc_latency_ms": 84.5},
        },
        "liq_funding": {
            "funding_micro": [
                {"coin": "BTC", "avg_pre_5m_bps": -1.2, "net_capture_1m_bps": 2.4, "net_capture_5m_bps": 4.8},
                {"coin": "ETH", "avg_pre_5m_bps": -0.8, "net_capture_1m_bps": 1.6, "net_capture_5m_bps": 3.2},
            ],
        },
    }
    samples = _parse_prom_samples(render_prometheus_metrics(overview, data_root=tmp_path, now_utc=now))

    # HyperEVM latency picked up from overview["hyperevm"]["chain"]["rpc_latency_ms"]
    assert samples["hl_hyperevm_rpc_latency_p95_ms"] == pytest.approx(84.5)

    # Funding micro picked up from overview["liq_funding"]["funding_micro"] + avg_pre_5m_bps
    assert samples["hl_micro_alpha_avg_pre_slip_bps"] == pytest.approx(-1.0)
    assert samples['hl_micro_alpha_avg_net_capture_bps{horizon="1m"}'] == pytest.approx(2.0)
    assert samples['hl_micro_alpha_avg_net_capture_bps{horizon="5m"}'] == pytest.approx(4.0)

    # Artifact enabled flags suppress disabled metamodel_paper / reconciliation / circuit_breaker
    assert samples['hl_artifact_enabled{artifact="spot_perp_paper"}'] == 1.0
    assert samples['hl_artifact_enabled{artifact="metamodel_paper"}'] == 0.0
    assert samples['hl_artifact_enabled{artifact="reconciliation"}'] == 0.0
    assert samples['hl_artifact_enabled{artifact="circuit_breaker"}'] == 0.0

    # ALO reject ratio uses ONLY alo_rejected_count / alo_submitted_count (0.02), NOT routine cancels (0.90)
    assert samples["hl_quant_alo_reject_cancel_ratio"] == pytest.approx(0.02)
    assert samples["hl_quant_mm_quote_cancel_ratio"] == pytest.approx(0.90)

    # Explicit alo_reject_ratio from Worker 4 summary.json takes precedence when present
    (tmp_path / "hl_order_ledger" / "summary.json").write_text(
        json.dumps(
            {
                "alo_submitted_count": 100,
                "alo_rejected_count": 2,
                "alo_cancelled_count": 90,
                "alo_reject_ratio": 0.035,
            }
        ),
        encoding="utf-8",
    )
    samples_explicit = _parse_prom_samples(build_openmetrics_text(tmp_path))
    assert samples_explicit["hl_quant_alo_reject_cancel_ratio"] == pytest.approx(0.035)
    assert samples_explicit["hl_quant_mm_quote_cancel_ratio"] == pytest.approx(0.90)


# --------------------------------------------------------------------------- M6, M2, L2: Timeout 124, MM 1.2, Alerts, Dokploy


def test_m6_subprocess_timeout_124_preserves_timeout_prefix_with_stderr_suffix(tmp_path: Path) -> None:
    sched = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    cmd = [
        sys.executable,
        "-c",
        "import sys, time; sys.stderr.write('ValueError: partial warning before hang\\n'); sys.stderr.flush(); time.sleep(10)",
    ]
    rc = sched._subprocess_runner(cmd, dict(os.environ), timeout_s=1)
    assert rc == 124
    last_err = str(getattr(sched._thread_local, "last_stderr", ""))
    assert last_err.startswith("timed out after 1s: ")
    assert "ValueError: partial warning before hang" in last_err


def test_m2_mm_default_min_book_spread_bps_is_1_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_MM_MIN_BOOK_SPREAD_BPS", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    for jname in ("mm_calibration", "mm_paper_queue"):
        cmd = jobs[jname].build_command(REPO_ROOT, tmp_path, False)
        idx = cmd.index("--min-book-spread-bps")
        assert cmd[idx + 1] == "1.2", f"{jname} expected default 1.2 bps, got {cmd[idx + 1]}"


def test_m6_h12_prometheus_and_grafana_alert_rules_parity() -> None:
    prom = yaml.safe_load((REPO_ROOT / "docs/grafana/prometheus_alerts.yml").read_text(encoding="utf-8"))
    graf = yaml.safe_load((REPO_ROOT / "docs/grafana/grafana_alert_rules.yml").read_text(encoding="utf-8"))
    prom_by_name = {r["alert"]: r for g in prom["groups"] for r in g["rules"]}
    graf_by_uid = {r["uid"]: r for g in graf["groups"] for r in g["rules"]}

    # Autopilot HLP reserve cap parity
    ap_graf_expr = graf_by_uid["hl-crit-autopilot-breach"]["data"][0]["model"]["expr"]
    assert "hl_autopilot_hlp_reserve_pct > bool 11.0" in ap_graf_expr
    assert "hl_autopilot_hlp_reserve_pct > 11.0" in prom_by_name["HLAutopilotRiskLimitBreach"]["expr"]

    # Signed phase lag abs() in both
    assert prom_by_name["HLWorkerJobPhaseLagViolated"]["expr"].strip() == "abs(hl_worker_job_phase_lag_seconds) > 120"
    assert graf_by_uid["hl-warn-worker-phase-lag"]["data"][0]["model"]["expr"] == "max(abs(hl_worker_job_phase_lag_seconds))"

    # Artifact stale gated by hl_artifact_enabled == 1
    assert "and on(artifact) hl_artifact_enabled == 1" in prom_by_name["HLArtifactStale"]["expr"]
    assert "and on(artifact) hl_artifact_enabled == 1" in graf_by_uid["hl-warn-artifact-stale"]["data"][0]["model"]["expr"]


def test_l2_dokploy_compose_stat_arb_max_loss_vol_mult_and_security_invariants() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    worker_env = compose["services"]["worker"]["environment"]
    assert worker_env["HL_STAT_ARB_MAX_LOSS_VOL_MULT"] == "${HL_STAT_ARB_MAX_LOSS_VOL_MULT:-1.8}"

    # Security invariants (SECURITY.md): backend stays :ro and zero worker secrets; frontend stays volume/secret-free
    backend = compose["services"]["backend"]
    assert any(str(v).endswith(":ro") for v in backend["volumes"])
    backend_env = backend["environment"]
    for forbidden in ("HL_TESTNET_PRIVATE_KEY", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        assert forbidden not in backend_env
    frontend = compose["services"]["frontend"]
    assert "volumes" not in frontend
    assert "environment" not in frontend
