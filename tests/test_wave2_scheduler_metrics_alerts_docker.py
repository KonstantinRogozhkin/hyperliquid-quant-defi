"""Wave 1-3 regression tests for Scheduler, Carry Risk Monitor, OpenMetrics, Alerts, and Docker/Dokploy."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from hl_quant.metrics import (
    PROMETHEUS_CONTENT_TYPE,
    render_prometheus_metrics,
    render_realtime_v2_metrics,
)
from hl_quant.scheduler import (
    CARRY_SLEEVE_NAMES,
    WorkerScheduler,
    build_carry_sleeve_cmd,
    build_job_specs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_carry_risk_monitor():
    path = REPO_ROOT / "scripts" / "analytics" / "run_hl_carry_risk_monitor.py"
    spec = importlib.util.spec_from_file_location("run_hl_carry_risk_monitor_wave2_test", path)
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
        val = float(raw_val)
        assert math.isfinite(val), f"Non-finite value in {line!r}"
        out[series] = val
    return out


def _validate_openmetrics_structure(prom_text: str) -> dict[str, str]:
    """Assert zero duplicate # HELP / # TYPE families, no interleaved samples, and strict _total suffixing."""
    types_by_fam: dict[str, str] = {}
    seen_help: set[str] = set()
    current_fam: str | None = None
    for line in prom_text.splitlines():
        if not line:
            continue
        if line.startswith("# HELP "):
            fam = line.split(" ", 3)[2]
            assert fam not in seen_help, f"Duplicate # HELP for {fam}"
            seen_help.add(fam)
        elif line.startswith("# TYPE "):
            _, _, rest = line.partition("# TYPE ")
            fam, mtype = rest.split(" ", 1)
            assert fam not in types_by_fam, f"Duplicate # TYPE for {fam}"
            types_by_fam[fam] = mtype
            current_fam = fam
            if mtype == "counter":
                assert fam.endswith("_total"), f"Counter {fam} must end with _total"
            else:
                assert not fam.endswith("_total"), f"Non-counter {fam} ({mtype}) must not end with _total"
        elif not line.startswith("#"):
            metric_name = line.split("{", 1)[0].split(" ", 1)[0]
            base_fam = metric_name
            if types_by_fam.get(current_fam or "") == "histogram":
                for suffix in ("_bucket", "_sum", "_count"):
                    if metric_name.endswith(suffix):
                        base_fam = metric_name[: -len(suffix)]
                        break
            assert base_fam == current_fam, f"Interleaved sample {metric_name} inside {current_fam}"
    return types_by_fam


# --------------------------------------------------------------------------- 1. Scheduler: H8, #1, #2, M9, #10


def test_h8_and_opp2_relaxed_carry_min_streak_spacing_defaults_and_crm_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_key in (
        "HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS",
        "HL_CROSS_DEX_MIN_STREAK_SPACING_HOURS",
        "HL_HIP3_MIN_STREAK_SPACING_HOURS",
        "HL_CEX_DEX_MIN_STREAK_SPACING_HOURS",
    ):
        monkeypatch.delenv(env_key, raising=False)

    expected = {
        "spot_perp_paper": "0.85",
        "cross_dex_paper": "0.85",
        "hip3_paper": "0.85",
        "cex_dex_paper": "1.35",
    }
    crm = _load_carry_risk_monitor()
    crm_cmds = dict(crm.build_sleeve_commands(REPO_ROOT, tmp_path / "paper", python_exe=sys.executable))
    jobs = {j.name: j for j in build_job_specs()}

    for sleeve in CARRY_SLEEVE_NAMES:
        cmd = build_carry_sleeve_cmd(sleeve, REPO_ROOT, tmp_path / "paper", python_exe=sys.executable)
        idx = cmd.index("--min-streak-spacing-hours")
        assert cmd[idx + 1] == expected[sleeve], sleeve
        # Exact parity with scheduler & carry risk monitor
        sched_cmd = jobs[sleeve].build_command(REPO_ROOT, tmp_path, False)
        assert sched_cmd == cmd
        assert crm_cmds[sleeve] == cmd + ["--exit-only"]


def test_opp1_xsec_alpha_rebalance_cadence_2h_default_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_XSEC_ALPHA_REBAL_HOURS", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    cmd = jobs["xsec_alpha_paper"].build_command(REPO_ROOT, tmp_path, False)
    idx = cmd.index("--rebalance-interval-hours")
    assert cmd[idx + 1] == "2.0"

    monkeypatch.setenv("HL_XSEC_ALPHA_REBAL_HOURS", "4.0")
    cmd_override = jobs["xsec_alpha_paper"].build_command(REPO_ROOT, tmp_path, False)
    assert cmd_override[cmd_override.index("--rebalance-interval-hours") + 1] == "4.0"


def test_m9_planes_jobs_count_includes_inprocess_jobs_across_multi_plane_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_SCHEDULER_INPROCESS_FAST_JOBS", "true")
    monkeypatch.delenv("HL_USE_XS_META_COMBINER", raising=False)
    monkeypatch.delenv("HL_ENABLE_V2_SHADOW_JOBS", raising=False)

    sched_exec = WorkerScheduler(data_dir=tmp_path, plane="execution", telegram_enabled=False)
    sched_batch = WorkerScheduler(data_dir=tmp_path, plane="batch", telegram_enabled=False)
    assert sched_exec._inprocess_runner is not None

    t0 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    # Run in-process fast jobs so they register in hl_worker_status.json
    sched_exec._inprocess_runner.run_once(force=True, now_utc=t0)
    pub_exec = sched_exec.publish_status(now_utc=t0)
    inproc_count = len(sched_exec._inprocess_runner.jobs)
    assert pub_exec["planes"]["execution"]["jobs_count"] == len(sched_exec.jobs) + inproc_count
    assert pub_exec["planes"]["execution"]["jobs_count"] == len(pub_exec["jobs"])

    # Merge batch plane -> sum(planes[*].jobs_count) == total jobs (32 + 2 = 34)
    pub_multi = sched_batch.publish_status(now_utc=t0)
    assert pub_multi["plane"] == "multi"
    sum_plane_counts = sum(int(p["jobs_count"]) for p in pub_multi["planes"].values())
    assert sum_plane_counts == len(pub_multi["jobs"])
    assert pub_multi["planes"]["execution"]["jobs_count"] == len(sched_exec.jobs) + inproc_count
    assert pub_multi["planes"]["batch"]["jobs_count"] == len(sched_batch.jobs)


def test_opp10_carry_risk_monitor_skip_counterfactuals_and_batch_offload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crm = _load_carry_risk_monitor()
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)

    # Verify scheduler passes --skip-counterfactuals on execution-plane carry_risk_monitor
    jobs = {j.name: j for j in build_job_specs()}
    crm_job = jobs["carry_risk_monitor"]
    assert crm_job.plane == "execution"
    crm_cmd = crm_job.build_command(REPO_ROOT, tmp_path, False)
    assert "--skip-counterfactuals" in crm_cmd

    # Track evaluate_counterfactuals invocations
    cf_calls: list[Path] = []

    def fake_eval_cf(dr: Path) -> dict[str, Any]:
        cf_calls.append(dr)
        return {"post_exit_trades_count": 3, "rejected_gates_count": 7}

    import hl_quant.hl_counterfactual as cf_mod

    monkeypatch.setattr(cf_mod, "evaluate_counterfactuals", fake_eval_cf)

    def ok_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")

    # 1) skip_counterfactuals=True skips evaluate_counterfactuals
    res_skip = crm.run_carry_risk_monitor(
        root=REPO_ROOT,
        data_root=paper_dir,
        timeout_s=5.0,
        runner=ok_runner,
        skip_counterfactuals=True,
    )
    assert res_skip["errors_count"] == 0
    assert res_skip.get("counterfactual_skipped") is True
    assert "counterfactual" not in res_skip
    assert len(cf_calls) == 0

    # 2) Standalone default (skip_counterfactuals=False) remains backward compatible and runs counterfactuals
    res_default = crm.run_carry_risk_monitor(
        root=REPO_ROOT,
        data_root=paper_dir,
        timeout_s=5.0,
        runner=ok_runner,
    )
    assert res_default["errors_count"] == 0
    assert res_default["counterfactual"] == {"post_exit_trades_count": 3, "rejected_gates_count": 7}
    assert len(cf_calls) == 1

    # 3) Batch-plane scheduler runs counterfactual_evaluator after spot_perp_paper succeeds
    batch_cf_calls: list[Path] = []
    sched_batch = WorkerScheduler(
        data_dir=tmp_path,
        plane="batch",
        telegram_enabled=False,
        runner=lambda _c, _e, _t: 0,
        counterfactual_evaluator=lambda dr: (batch_cf_calls.append(dr) or {"post_exit_trades_count": 1, "rejected_gates_count": 2}),
    )
    sp_job = next(j for j in sched_batch.jobs if j.name == "spot_perp_paper")
    assert sched_batch.run_job(sp_job) == 0
    assert batch_cf_calls == [paper_dir]

    # Failed spot_perp_paper must NOT run counterfactual evaluation
    sched_batch_fail = WorkerScheduler(
        data_dir=tmp_path,
        plane="batch",
        telegram_enabled=False,
        readonly_retries=0,
        runner=lambda _c, _e, _t: 1,
        counterfactual_evaluator=lambda dr: (batch_cf_calls.append(dr) or {}),
    )
    sp_job_fail = next(j for j in sched_batch_fail.jobs if j.name == "spot_perp_paper")
    assert sched_batch_fail.run_job(sp_job_fail) == 1
    assert len(batch_cf_calls) == 1


def test_opp10_scheduler_flock_skips_persisted_and_exported_to_prometheus(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper"
    locks_dir = paper_dir / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)

    sched = WorkerScheduler(
        data_dir=tmp_path,
        plane="batch",
        telegram_enabled=False,
        runner=lambda _c, _e, _t: 0,
    )
    job = next(j for j in sched.jobs if j.name == "onchain_events")

    # Hold the per-job process flock externally so run_job skips with flock busy
    lock_file = locks_dir / "onchain_events.lock"
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert sched.run_job(job) == 0
        assert sched.run_job(job) == 0
    finally:
        os.close(fd)

    status_doc = json.loads((paper_dir / "hl_worker_status.json").read_text(encoding="utf-8"))
    assert status_doc["flock_skips_total"] == 2
    assert status_doc["planes"]["batch"]["flock_skips_total"] == 2

    # Counter persists across scheduler restart
    sched_restarted = WorkerScheduler(data_dir=tmp_path, plane="batch", telegram_enabled=False)
    pub_restarted = sched_restarted.publish_status()
    assert pub_restarted["flock_skips_total"] == 2

    # Exported as OpenMetrics counter hl_scheduler_flock_skips_total
    prom_text = render_prometheus_metrics({"worker_status": pub_restarted})
    types = _validate_openmetrics_structure(prom_text)
    assert types["hl_scheduler_flock_skips_total"] == "counter"
    samples = _parse_prom_samples(prom_text)
    assert samples["hl_scheduler_flock_skips_total"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- 2. Metrics: H12, L1, M7, Split-Cache #10


def test_h12_position_excess_roe_fallback_uses_canonical_ewma_and_includes_boros(tmp_path: Path) -> None:
    # Position held 12h (>= 6h) with EWMA spread 18% (above Tier-0) vs volatile 1-tick spot 1% (below Tier-0)
    # Plus an open boros_paper position using collateral_posted_usd
    overview = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 251_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 5.0},
        },
        "cex_dex_paper": {
            "equity_usd": 100_000.0,
            "positions": {
                "ZEC": {
                    "coin": "ZEC",
                    "leg_notional_usd": 5_000.0,
                    "margin_locked_usd": 4_000.0,
                    "hours_held": 12.0,
                    "live_spread_apr_pct": 1.0,
                    "ewma_spread_apr_pct": 18.0,
                }
            },
        },
        "boros_paper": {
            "equity_usd": 50_000.0,
            "positions": {
                "mkt_42": {
                    "symbol": "HL-ETH-28D",
                    "notional_usd": 25_000.0,
                    "collateral_posted_usd": 2_500.0,
                    "hours_held": 8.0,
                    "live_spread_apr_pct": 12.0,
                }
            },
        },
    }

    # Without diagnostics bundle -> must fall back to canonical iter_open_positions_excess_roe
    prom_text = render_prometheus_metrics(overview, diagnostics=None, data_root=tmp_path)
    _validate_openmetrics_structure(prom_text)
    samples = _parse_prom_samples(prom_text)

    # ZEC: EWMA 18% on $5k / $4k margin = 22.5% ROE -> excess vs 5.0% Tier-0 = +17.5% (NOT negative from 1% spot!)
    assert samples['hl_position_excess_roe_vs_tier0_pct{strategy="cex_dex_paper",coin="ZEC"}'] == pytest.approx(17.5)
    # Boros included: 12% on $25k / $2.5k collateral = 120% ROE -> excess vs 5.0% Tier-0 = +115.0%
    assert samples['hl_position_excess_roe_vs_tier0_pct{strategy="boros_paper",coin="HL-ETH-28D"}'] == pytest.approx(115.0)


def test_h12_autopilot_max_nav_move_and_dynamic_inv01_threshold_exported() -> None:
    overview = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 255_000.0,
        }
    }
    diagnostics = {
        "autopilot_target_jump_turnover_24h_pct": 24.5,
        "autopilot_unattributed_pnl_abs_usd": 12.0,
        "autopilot_attribution": {
            "max_sleeve_nav_move_24h_pct": 1.35,
            "reconciliation": {"sum_sleeve_pnl_usd": 1_000.0},
            "sleeves": [{"sleeve": "spot_perp_paper", "actual_weight_pct": 50.0, "pnl_itd_usd": 1_000.0}],
        },
    }
    prom_text = render_prometheus_metrics(overview, diagnostics=diagnostics)
    _validate_openmetrics_structure(prom_text)
    samples = _parse_prom_samples(prom_text)

    assert samples["hl_autopilot_max_sleeve_nav_move_24h_pct"] == pytest.approx(1.35)
    # Doctor INV-01 formula: 0.02 * |1000.0| + 5.0 = 25.0
    assert samples["hl_autopilot_unattributed_pnl_threshold_usd"] == pytest.approx(25.0)


def test_l1_boros_paper_live_apr_and_capacity_utilization_emitted_when_open() -> None:
    overview = {
        "boros_paper": {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "gross_notional_usd": 75_000.0,
            "collateral_used_usd": 7_500.0,
            "positions": {
                "m1": {"symbol": "HL-BTC-28D", "notional_usd": 25_000.0, "collateral_posted_usd": 2_500.0, "live_spread_apr_pct": 12.0, "gross_locked_roe_apr_pct": 120.0},
                "m2": {"symbol": "HL-ETH-28D", "notional_usd": 25_000.0, "collateral_posted_usd": 2_500.0, "live_spread_apr_pct": 14.0, "gross_locked_roe_apr_pct": 140.0},
                "m3": {"symbol": "HL-SOL-28D", "notional_usd": 25_000.0, "collateral_posted_usd": 2_500.0, "gross_locked_roe_apr_pct": 100.0},
            },
        }
    }
    # Even if analytics leaderboard says utilization_pct=0.0 (0% Autopilot allocation), real deployed Boros positions surface
    analytics = {
        "leaderboard": [
            {
                "id": "boros_paper",
                "is_benchmark": False,
                "capacity": {"capacity_cap_usd": 100_000.0, "utilization_pct": 0.0},
            }
        ]
    }
    prom_text = render_prometheus_metrics(overview, analytics=analytics)
    _validate_openmetrics_structure(prom_text)
    samples = _parse_prom_samples(prom_text)

    # Carry USD/yr = 25k*12% + 25k*14% + 2.5k*100% = $3k + $3.5k + $2.5k = $9,000 / $50,000 equity = 18.0%
    assert samples['hl_strategy_live_apr_pct{strategy="boros_paper",category="Rates",mode="paper"}'] == pytest.approx(18.0)
    # Utilization = $75k gross notional / $100k capacity = 75.0%
    assert samples['hl_strategy_capacity_utilization_pct{strategy="boros_paper"}'] == pytest.approx(75.0)

    # Also works cleanly when analytics=None
    prom_no_analytics = render_prometheus_metrics(overview, analytics=None)
    samples_no_a = _parse_prom_samples(prom_no_analytics)
    assert samples_no_a['hl_strategy_live_apr_pct{strategy="boros_paper",category="Rates",mode="paper"}'] == pytest.approx(18.0)
    assert samples_no_a['hl_strategy_capacity_utilization_pct{strategy="boros_paper"}'] == pytest.approx(75.0)


def test_m7_exec_orders_total_shadow_ledger_fallback_without_diagnostics(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "hl_order_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    (ledger_dir / "summary.json").write_text(
        json.dumps(
            {
                "alo_submitted_count": 42,
                "alo_rejected_count": 1,
                "alo_cancelled_count": 10,
                "filled_count": 31,
                "signal_to_ack_ms": {"p50": 18.0, "p95": 42.5, "latest": 21.0},
            }
        ),
        encoding="utf-8",
    )
    prom_text = render_prometheus_metrics({}, diagnostics=None, data_root=tmp_path)
    _validate_openmetrics_structure(prom_text)
    samples = _parse_prom_samples(prom_text)

    assert samples['hl_exec_orders_total{venue="hl_shadow_ledger",status="submitted"}'] == pytest.approx(42.0)
    assert samples['hl_exec_orders_total{venue="hl_shadow_ledger",status="filled_full"}'] == pytest.approx(31.0)
    assert samples['hl_exec_orders_total{venue="hl_shadow_ledger",status="alo_rejected_cross"}'] == pytest.approx(1.0)
    assert samples['hl_exec_orders_total{venue="hl_shadow_ledger",status="canceled_stale"}'] == pytest.approx(10.0)
    assert samples['hl_exec_order_ack_latency_p95_ms{venue="hl_shadow_ledger"}'] == pytest.approx(42.5)


def test_opp10_split_metrics_contract_zero_duplicates_ledger_dir_size_and_api_http_metrics(
    tmp_path: Path,
) -> None:
    ledger_dir = tmp_path / "hl_order_ledger"
    archive_dir = ledger_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    (ledger_dir / "order_ledger.sqlite3").write_bytes(b"x" * 500_000)
    (ledger_dir / "order_ledger.sqlite3-wal").write_bytes(b"w" * 250_000)
    (ledger_dir / "order_ledger.sqlite3-shm").write_bytes(b"s" * 50_000)
    (ledger_dir / "order_ledger.sqlite3.corrupt.123").write_bytes(b"c" * 100_000)
    (archive_dir / "old_20261201.sqlite3").write_bytes(b"a" * 100_000)
    # Total bytes = 1,000,000 bytes == 1.0 MB

    v2_arch = {
        "order_ledger": {"present": True, "open_orders_count": 3, "total_events": 120, "last_reconciliation_ok": True},
        "market_data_bus": {"present": True, "ws_connected": True, "stale_coins_count": 0, "dropped_messages": 1},
        "unified_portfolio": {
            "present": True,
            "pretrade_netting_efficiency_pct": 22.5,
            "treasury": {"unswept_cash_pct": 1.2, "hlp_weight": 0.08},
        },
        "shadow_runner": {"present": True, "candidates_count": 4, "approved_count": 1},
    }
    api_http = {
        "requests_total": 1234,
        "errors_5xx_total": 2,
        "latency_p95_ms": 34.5,
        "metrics_latency_p95_ms": 12.75,
    }
    overview = {
        "build_info": {"service": "hl-backend", "sha": "abcdef123456"},
        "worker_status": {
            "heartbeat_utc": "2026-12-08 12:00:00 UTC",
            "flock_skips_total": 3,
            "jobs": [{"name": "spot_perp_paper", "enabled": True, "state": "ok", "runs_ok": 5, "runs_failed": 0}],
        },
    }
    now = datetime(2026, 12, 8, 12, 0, 15, tzinfo=timezone.utc)

    # Split mode: slow (include_v2_architecture=False) + fast (render_realtime_v2_metrics)
    slow_part = render_prometheus_metrics(
        overview,
        v2_architecture=v2_arch,
        data_root=tmp_path,
        now_utc=now,
        include_v2_architecture=False,
        api_http_metrics=api_http,
    )
    assert "hl_v2_order_ledger_open_orders" not in slow_part
    assert "hl_order_ledger_dir_size_mb" not in slow_part
    assert "hl_api_requests_total" not in slow_part

    fast_part = render_realtime_v2_metrics(
        v2_arch,
        data_root=tmp_path,
        api_http_metrics=api_http,
    )
    fast_samples = _parse_prom_samples(fast_part)
    assert fast_samples["hl_v2_order_ledger_open_orders"] == pytest.approx(3.0)
    assert fast_samples["hl_v2_market_data_ws_connected"] == pytest.approx(1.0)
    assert fast_samples["hl_order_ledger_dir_size_mb"] == pytest.approx(1.0)
    assert fast_samples["hl_api_requests_total"] == pytest.approx(1234.0)
    assert fast_samples["hl_api_errors_5xx_total"] == pytest.approx(2.0)
    assert fast_samples["hl_api_request_latency_p95_ms"] == pytest.approx(34.5)
    assert fast_samples["hl_api_metrics_latency_p95_ms"] == pytest.approx(12.75)

    # Concatenation must have ZERO duplicate # HELP / # TYPE headers and match full combined render!
    combined = slow_part + fast_part
    combined_types = _validate_openmetrics_structure(combined)

    full_render = render_prometheus_metrics(
        overview,
        v2_architecture=v2_arch,
        data_root=tmp_path,
        now_utc=now,
        include_v2_architecture=True,
        api_http_metrics=api_http,
    )
    full_types = _validate_openmetrics_structure(full_render)
    assert combined_types == full_types
    assert _parse_prom_samples(combined) == _parse_prom_samples(full_render)
    assert PROMETHEUS_CONTENT_TYPE.startswith("text/plain")

    # Safe with api_http_metrics=None or {}
    empty_none = render_realtime_v2_metrics(None, data_root=None, api_http_metrics=None)
    empty_dict = render_realtime_v2_metrics(None, data_root=None, api_http_metrics={})
    _validate_openmetrics_structure(empty_none)
    _validate_openmetrics_structure(empty_dict)
    assert "hl_api_requests_total" not in empty_none
    assert "hl_api_requests_total" not in empty_dict
    assert _parse_prom_samples(empty_none)["hl_order_ledger_dir_size_mb"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- 3. Alerts: H12 + M7 1:1 Parity


def test_h12_m7_prometheus_and_grafana_alerts_strict_parity() -> None:
    prom = yaml.safe_load((REPO_ROOT / "docs/grafana/prometheus_alerts.yml").read_text(encoding="utf-8"))
    graf = yaml.safe_load((REPO_ROOT / "docs/grafana/grafana_alert_rules.yml").read_text(encoding="utf-8"))

    # Rule counts preserved
    assert len(prom["groups"][0]["rules"]) == 19
    assert len(prom["groups"][1]["rules"]) == 33
    assert len(graf["groups"][0]["rules"]) == 19
    assert len(graf["groups"][1]["rules"]) == 33

    prom_by_name = {r["alert"]: r for g in prom["groups"] for r in g["rules"]}
    graf_by_uid = {r["uid"]: r for g in graf["groups"] for r in g["rules"]}

    # 1) HLCarryNegativeExcessROE aligned to < -0.5 (Doctor INV-04)
    assert prom_by_name["HLCarryNegativeExcessROE"]["expr"].strip() == "hl_position_excess_roe_vs_tier0_pct < -0.5"
    g_roe = graf_by_uid["hl-warn-carry-neg-excess-roe"]
    assert g_roe["data"][0]["model"]["expr"] == "min by (strategy, coin) (hl_position_excess_roe_vs_tier0_pct)"
    assert g_roe["data"][1]["model"]["conditions"][0]["evaluator"] == {"type": "lt", "params": [-0.5]}

    # 2) HLAutopilotUnattributedPnLHigh gated with max_sleeve_nav_move_24h_pct < 0.5 & dynamic INV-01 threshold
    p_ap = str(prom_by_name["HLAutopilotUnattributedPnLHigh"]["expr"])
    g_ap = str(graf_by_uid["hl-warn-autopilot-unattr-or-churn"]["data"][0]["model"]["expr"])
    for expr in (p_ap, g_ap):
        assert "hl_autopilot_unattributed_pnl_abs_usd" in expr
        assert "hl_autopilot_unattributed_pnl_threshold_usd" in expr
        assert "hl_autopilot_target_jump_turnover_24h_pct" in expr
        assert "hl_autopilot_max_sleeve_nav_move_24h_pct" in expr
        assert "0.5" in expr
        assert "bool(" not in expr

    # 3) HLPaybackFeeChurnHigh excludes non-carry sleeves stat_arb_paper & mm_paper_queue
    p_pb = str(prom_by_name["HLPaybackFeeChurnHigh"]["expr"])
    g_pb = str(graf_by_uid["hl-warn-payback-fee-churn"]["data"][0]["model"]["expr"])
    for expr in (p_pb, g_pb):
        assert 'strategy!~"stat_arb_paper|mm_paper_queue"' in expr


# --------------------------------------------------------------------------- 4. Docker Compose: H6 + #10 + Security


def test_h6_and_opp10_dokploy_and_v2_dev_compose_thread_pinning_ledger_cap_and_security() -> None:
    dok = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    v2 = yaml.safe_load((REPO_ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))

    thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

    # Dokploy: both backend and worker have thread pins + HL_ORDER_LEDGER_MAX_MB default 50
    for svc in ("backend", "worker"):
        env = dok["services"][svc]["environment"]
        assert env["HL_ORDER_LEDGER_MAX_MB"] == "${HL_ORDER_LEDGER_MAX_MB:-50}", svc
        for tv in thread_vars:
            assert str(env[tv]) == "1", f"dokploy.{svc}.{tv}"

    # Dokploy security invariants preserved
    assert any(str(v).endswith(":ro") for v in dok["services"]["backend"]["volumes"])
    assert dok["services"]["worker"]["environment"]["HL_ENABLE_TESTNET_EXECUTION"] == "${HL_ENABLE_TESTNET_EXECUTION:-false}"
    for forbidden in ("HL_TESTNET_PRIVATE_KEY", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY", "OPENAI_API_KEY", "DOKPLOY_API_KEY"):
        assert forbidden not in dok["services"]["backend"]["environment"]
    assert "volumes" not in dok["services"]["frontend"]
    assert "environment" not in dok["services"]["frontend"]

    # v2-dev: all 5 Python services have all 4 BLAS/NumExpr thread pins
    for svc in ("backend", "market-data", "low-latency-runner", "worker-exec", "worker-batch"):
        env = v2["services"][svc]["environment"]
        for tv in thread_vars:
            assert str(env[tv]) == "1", f"v2-dev.{svc}.{tv}"
    for ledger_writer in ("low-latency-runner", "worker-exec", "worker-batch"):
        assert str(v2["services"][ledger_writer]["environment"]["HL_ORDER_LEDGER_MAX_MB"]) == "25", ledger_writer

    # v2-dev security invariants preserved
    assert any(str(v).endswith(":ro") for v in v2["services"]["backend"]["volumes"])
    for exec_svc in ("low-latency-runner", "worker-exec", "worker-batch"):
        assert str(v2["services"][exec_svc]["environment"]["HL_ENABLE_TESTNET_EXECUTION"]).lower() == "false"
