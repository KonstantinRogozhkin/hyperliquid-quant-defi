"""Comprehensive regression tests for Audit 0ded5a8 remediation:
1. Precise hourly :56:30 UTC pre-settlement / :15:00 UTC auto-close scheduler + no stale startup catch-up.
2. Micro-Alpha strict pre-settlement entry window, Maker ALO |APR|>=50%, settlement_capture_usd credit,
   <=30m auto-close, fail-closed BTC/ETH/ALT beta hedge with finite avg_unhedged_beta_usd, and Tier-0 idle cash sweep.
3. Analytics capital_efficiency / idle_cash_drag recognition of Tier-0 sweep across all 6+1 paper sleeves.
4. Telemetry diagnostics surfacing Boros gate rejections and Micro-Alpha avg_unhedged_beta_usd.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.api.app import ARTIFACT_SLA_MINUTES
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from tests.micro_alpha_patching import patch_micro_alpha


def _ts_utc(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc).timestamp() * 1000)


def _load_cli_module(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Scheduler: :56:30 UTC Pre-Settlement & :15:00 UTC Auto-Close + No Late Catch-Up
# ---------------------------------------------------------------------------


def test_scheduler_micro_alpha_exact_56_30_and_15_00_triggers_and_no_post_00_catchup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    ma = jobs["micro_alpha_paper"]

    # Hourly cadence at :56:30 UTC entry, :01:00/:05:00 settlement exits, and :15:00 UTC auto-close
    assert ma.hours is None
    assert ma.minutes == (1, 5, 15, 56)
    assert ma.cron_expr == "1,5,15,56 * * * *"
    assert ma.second_for_minute(56) == 30
    assert ma.second_for_minute(1) == 0
    assert ma.second_for_minute(5) == 0
    assert ma.second_for_minute(15) == 0
    assert ma.max_catchup_lag_s_for_minute(56) == 180
    assert ma.max_catchup_lag_s_for_minute(1) == 90
    assert ma.max_catchup_lag_s_for_minute(5) == 90
    assert ma.max_catchup_lag_s_for_minute(15) is None
    assert ARTIFACT_SLA_MINUTES["micro_alpha_paper"] == 120

    # Second-level trigger precision checks
    assert not ma.should_run_at(datetime(2026, 12, 2, 12, 56, 0, tzinfo=timezone.utc))
    assert not ma.should_run_at(datetime(2026, 12, 2, 12, 56, 29, tzinfo=timezone.utc))
    assert ma.should_run_at(datetime(2026, 12, 2, 12, 56, 30, tzinfo=timezone.utc))
    assert ma.should_run_at(datetime(2026, 12, 2, 13, 15, 0, tzinfo=timezone.utc))

    # next_run_utc precision across sub-minute boundary
    assert ma.next_run_utc(datetime(2026, 12, 2, 12, 56, 10, tzinfo=timezone.utc)) == datetime(
        2026, 12, 2, 12, 56, 30, tzinfo=timezone.utc
    )
    assert ma.next_run_utc(datetime(2026, 12, 2, 12, 56, 30, tzinfo=timezone.utc)) == datetime(
        2026, 12, 2, 13, 1, 0, tzinfo=timezone.utc
    )
    assert ma.next_run_utc(datetime(2026, 12, 2, 13, 1, 0, tzinfo=timezone.utc)) == datetime(
        2026, 12, 2, 13, 5, 0, tzinfo=timezone.utc
    )
    assert ma.next_run_utc(datetime(2026, 12, 2, 13, 5, 0, tzinfo=timezone.utc)) == datetime(
        2026, 12, 2, 13, 15, 0, tzinfo=timezone.utc
    )
    assert ma.next_run_utc(datetime(2026, 12, 2, 13, 15, 0, tzinfo=timezone.utc)) == datetime(
        2026, 12, 2, 13, 56, 30, tzinfo=timezone.utc
    )

    # Interactive poll sequence: :56:15 must NOT fire; :56:35 MUST fire once; :56:50 must NOT re-fire
    sched = WorkerScheduler(data_dir=tmp_path / "run_seq", jobs=[ma], telegram_enabled=False)
    due_early = [j.name for j, _ in sched.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 15, tzinfo=timezone.utc))]
    assert due_early == []
    due_exact = [j.name for j, _ in sched.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 35, tzinfo=timezone.utc))]
    assert due_exact == ["micro_alpha_paper"]
    due_dup = [j.name for j, _ in sched.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 50, tzinfo=timezone.utc))]
    assert due_dup == []
    # Next hour :15:00 fires cleanly for post-settlement auto-close
    due_close = [j.name for j, _ in sched.collect_due_jobs(datetime(2026, 12, 2, 13, 15, 0, tzinfo=timezone.utc))]
    assert due_close == ["micro_alpha_paper"]

    # Sub-minute wakeup tightens wait_s before :56:30
    wait_s = sched._next_poll_wait_seconds(datetime(2026, 12, 2, 12, 56, 24, tzinfo=timezone.utc), 15.0)
    assert 5.5 <= wait_s <= 6.5

    # Startup catch-up at :03:10 UTC with prior history at 12:15 UTC MUST NEVER trigger stale 12:56:30 entry!
    d_03 = tmp_path / "catchup_03"
    _write_json(
        d_03 / "paper" / "hl_worker_status.json",
        {
            "service": "hl-worker",
            "jobs": [
                {
                    "name": "micro_alpha_paper",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 12:15:00 UTC",
                    "last_exit_code": 0,
                    "runs_ok": 4,
                    "runs_failed": 0,
                }
            ],
        },
    )
    sched_03 = WorkerScheduler(data_dir=d_03, jobs=[ma], telegram_enabled=False, startup_catchup_minutes=20)
    due_at_03 = [j.name for j, _ in sched_03.collect_due_jobs(datetime(2026, 12, 2, 13, 3, 10, tzinfo=timezone.utc))]
    assert due_at_03 == []

    # Startup catch-up at :16:38 UTC with prior history at 12:56:30 UTC runs ONLY the 13:15:00 auto-close slot
    d_16 = tmp_path / "catchup_16"
    _write_json(
        d_16 / "paper" / "hl_worker_status.json",
        {
            "service": "hl-worker",
            "jobs": [
                {
                    "name": "micro_alpha_paper",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 12:56:30 UTC",
                    "last_exit_code": 0,
                    "runs_ok": 5,
                    "runs_failed": 0,
                }
            ],
        },
    )
    sched_16 = WorkerScheduler(data_dir=d_16, jobs=[ma], telegram_enabled=False, startup_catchup_minutes=25)
    due_at_16 = sched_16.collect_due_jobs(datetime(2026, 12, 2, 13, 16, 38, tzinfo=timezone.utc))
    assert [(j.name, sk) for j, sk in due_at_16] == [("micro_alpha_paper", "2026-12-02 13:15")]


def test_scheduler_mm_calibration_dynamic_hip3_growth_and_security_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_MM_CALIBRATION_COINS", "")  # empty env must safely fallback to AUTO
    monkeypatch.delenv("HL_MM_HIP3_GROWTH_MODE", raising=False)
    monkeypatch.delenv("HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE", raising=False)
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    jobs = {j.name: j for j in build_job_specs()}

    mm_cal_cmd = jobs["mm_calibration"].build_command(Path("/repo"), tmp_path, False)
    assert isinstance(mm_cal_cmd, list)
    assert mm_cal_cmd[mm_cal_cmd.index("--coins") + 1] == "AUTO"
    assert "--hip3-growth-mode" in mm_cal_cmd
    assert "--sync-paper-universe" in mm_cal_cmd
    assert "BTC,ETH,SOL,HYPE" not in mm_cal_cmd

    mm_q_cmd = jobs["mm_paper_queue"].build_command(Path("/repo"), tmp_path, False)
    assert "--hip3-growth-mode" in mm_q_cmd
    assert "--sync-paper-universe" not in mm_q_cmd
    assert ARTIFACT_SLA_MINUTES["mm_paper_queue"] == 30

    monkeypatch.setenv("HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE", "0")
    mm_cal_nosync = jobs["mm_calibration"].build_command(Path("/repo"), tmp_path, False)
    assert "--no-sync-paper-universe" in mm_cal_nosync

    # Security invariant: testnet_executor remains disabled by default
    assert jobs["testnet_executor"].is_enabled()[0] is False


# ---------------------------------------------------------------------------
# 2. Micro-Alpha: Pre-Settlement Guard, Maker ALO |APR|>=50%, Settlement Capture,
#    Auto-Close <=30m, Fail-Closed Beta Hedge & Tier-0 Idle Cash Sweep
# ---------------------------------------------------------------------------


def _micro_snap(ts_ms: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"observed_at_ms": ts_ms, "clusters": [], "funding_micro": rows}


def test_micro_alpha_rejects_post_00_opens_and_enforces_apr50_maker_alo_and_beta_hedge(tmp_path: Path) -> None:
    cfg = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        settlement_use_maker_alo=True,
        settlement_max_hold_minutes=25.0,
        settlement_post_hour_max_minutes=20.0,
        settlement_min_post_hour_close_minutes=10.0,
        min_tick_interval_ms=120_000,
    )
    good_row = {
        "coin": "KPEPE",
        "mark_px": 0.01,
        "open_interest_usd": 40_000_000.0,
        "funding_hourly_bps": 10.0,  # 876% APR >= 50%
        "receiver_side": "short",
        "net_capture_1m_bps": 8.0,
        "net_capture_5m_bps": 9.5,
        "beta_btc": 1.5,
    }
    low_apr_row = {
        "coin": "LOWAPR",
        "mark_px": 2.0,
        "open_interest_usd": 40_000_000.0,
        "funding_hourly_bps": 0.30,  # 26.28% APR < 50%
        "receiver_side": "short",
        "net_capture_1m_bps": 8.0,
        "net_capture_5m_bps": 9.5,
        "beta_btc": 1.0,
    }

    # Post-:00 timestamps (:00:00, :03:10, :15:00, :16:38) and :59:50 (inside 15s buffer) MUST ALL REJECT opens!
    for label, ts_bad in (
        ("exact_00", _ts_utc(2026, 12, 2, 13, 0, 0)),
        ("lag_03_10", _ts_utc(2026, 12, 2, 13, 3, 10)),
        ("close_15_00", _ts_utc(2026, 12, 2, 13, 15, 0)),
        ("lag_16_38", _ts_utc(2026, 12, 2, 13, 16, 38)),
        ("too_close_59_50", _ts_utc(2026, 12, 2, 12, 59, 50)),
        ("too_early_53_59", _ts_utc(2026, 12, 2, 12, 53, 59)),
    ):
        res_bad = mapaper.run_micro_alpha_paper_tick(
            state_dir=tmp_path / f"bad_{label}",
            cfg=cfg,
            now_ms=ts_bad,
            snapshot=_micro_snap(ts_bad, [good_row]),
            live_marks={"KPEPE": 0.01, "BTC": 90_000.0},
            live_funding_hourly_bps={"KPEPE": 10.0, "BTC": 1.0},
        )
        assert res_bad["state"]["settlement_positions"] == {}, f"Unexpected open at {label}"
        assert res_bad["trades"] == []
        assert res_bad["state"]["gate_rejections"].get("timing_gate", 0) >= 1

    # Fail-closed beta hedge at valid :56:30 when BTC price is missing
    t_5630 = _ts_utc(2026, 12, 2, 12, 56, 30)
    res_no_btc = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "no_btc",
        cfg=cfg,
        now_ms=t_5630,
        snapshot=_micro_snap(t_5630, [good_row, low_apr_row]),
        live_marks={"KPEPE": 0.01, "LOWAPR": 2.0},  # BTC missing!
        live_funding_hourly_bps={"KPEPE": 10.0, "LOWAPR": 0.30},
    )
    assert res_no_btc["state"]["settlement_positions"] == {}
    assert res_no_btc["state"]["gate_rejections"].get("hedge_gate", 0) == 1
    assert res_no_btc["state"]["gate_rejections"].get("spread_gate", 0) == 1  # LOWAPR < 50% APR


def test_micro_alpha_full_lifecycle_56_30_to_15_00_settlement_capture_beta_hedge_and_tier0_sweep(
    tmp_path: Path,
) -> None:
    # Seed live Tier-0 benchmark (11.50% APR) in parent paper directory
    paper_root = tmp_path / "paper"
    _write_json(paper_root / "hl_hyperevm_defi" / "snapshot.json", {"tier0_lending_apr_pct": 11.50})
    state_dir = paper_root / "hl_micro_alpha_paper"

    cfg = mapaper.MicroAlphaPaperConfig(
        starting_capital_usd=25_000.0,
        settlement_slot_notional_usd=4_000.0,
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        settlement_use_maker_alo=True,
        settlement_max_hold_minutes=25.0,
        settlement_post_hour_max_minutes=20.0,
        settlement_min_post_hour_close_minutes=10.0,
        min_tick_interval_ms=120_000,
        reserve_sweep_enabled=True,
        use_live_reserve_benchmark=True,
    )

    # Tick 0 at 12:15:00 UTC (flat -> 100% cash swept into Tier-0 at 11.50% APR)
    t_1215 = _ts_utc(2026, 12, 2, 12, 15, 0)
    r0 = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_1215,
        snapshot=_micro_snap(t_1215, []),
    )
    assert r0["state"]["reserve_sweep_enabled"] is True
    assert r0["state"]["reserve_apr_pct"] == pytest.approx(11.50)
    assert r0["state"]["idle_cash_usd"] == pytest.approx(25_000.0)
    assert r0["state"]["swept_treasury_usd"] == pytest.approx(25_000.0)
    assert r0["state"]["free_cash_usd"] == pytest.approx(0.0)
    assert r0["state"]["reserve_yield_usd"] == pytest.approx(0.0)  # tick 0 dt=0

    # Tick 1 at 12:56:30 UTC (41.5 min elapsed -> accrues Tier-0 yield + opens beta-hedged :00 short KPEPE)
    t_125630 = _ts_utc(2026, 12, 2, 12, 56, 30)
    snap_open = _micro_snap(
        t_125630,
        [
            {
                "coin": "KPEPE",
                "mark_px": 0.01,
                "open_interest_usd": 45_000_000.0,
                "funding_hourly_bps": 12.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 13.0,
                "beta_btc": 1.25,
            }
        ],
    )
    r1 = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_125630,
        snapshot=snap_open,
        live_marks={"KPEPE": 0.01, "BTC": 90_000.0},
        live_funding_hourly_bps={"KPEPE": 12.0, "BTC": 1.0},
        live_betas={"KPEPE": 1.25},
    )
    expected_y1 = 25_000.0 * (11.50 / 100.0 / 8_760.0) * (41.5 / 60.0)
    assert r1["state"]["reserve_yield_usd"] == pytest.approx(expected_y1, rel=1e-3)
    assert r1["state"]["idle_cash_yield_usd"] == pytest.approx(expected_y1, rel=1e-3)
    assert r1["summary"]["reserve_yield_usd"] == pytest.approx(expected_y1, rel=1e-3)
    assert "KPEPE" in r1["state"]["settlement_positions"]
    spos = r1["state"]["settlement_positions"]["KPEPE"]
    assert spos["beta_hedged"] is True
    assert spos["hedge_coin"] == "BTC"
    assert spos["hedge_notional_usd"] == pytest.approx(5_000.0)
    assert spos["opened_lag_sec"] == pytest.approx(-210.0)
    assert spos["execution_mode"] == "maker_alo"
    assert math.isfinite(spos["unhedged_beta_usd"]) and spos["unhedged_beta_usd"] == pytest.approx(0.0)

    # Duplicate tick at 12:57:00 (< 120s min_tick_interval_ms) must skip idempotently without double-accruing Tier-0 yield
    r_dup = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_125630 + 30_000,
        snapshot=snap_open,
        live_marks={"KPEPE": 0.01, "BTC": 90_000.0},
    )
    assert r_dup["status"] == "duplicate_hour_skipped"
    assert r_dup["state"]["reserve_yield_usd"] == pytest.approx(r1["state"]["reserve_yield_usd"])

    # Stray tick at 13:04:00 (4m after :00, < 10m close floor) holds the hedged position until 10-20m exit window
    t_1304 = _ts_utc(2026, 12, 2, 13, 4, 0)
    r_hold = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_1304,
        snapshot=snap_open,
        live_marks={"KPEPE": 0.0102, "BTC": 91_440.0},
    )
    assert "KPEPE" in r_hold["state"]["settlement_positions"]

    # Tick at 13:15:00 UTC (15m after :00:00, 18.5m total hold <= 30m): auto-closes, credits settlement_capture_usd!
    # KPEPE rallied +2.5% (-$100 on $4k short) while BTC rallied +2.0% (+$100 on $5k long hedge -> net basis $0!)
    # Settled funding: KPEPE +12 bps (+$4.80), BTC +1 bps (-$0.50 on $5k long) -> settlement_capture_usd = +$4.30!
    t_1315 = _ts_utc(2026, 12, 2, 13, 15, 0)
    r2 = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_1315,
        snapshot=snap_open,
        live_marks={"KPEPE": 0.01025, "BTC": 91_800.0},
        settled_funding_hourly_bps={"KPEPE": 12.0, "BTC": 1.0},
    )
    assert r2["state"]["settlement_positions"] == {}
    assert r2["tick"]["settlement_trades"] == 1
    close_tr = [t for t in r2["trades"] if t["action"] == "SETTLEMENT_CLOSE"][0]
    assert close_tr["reason"] == "realized_settlement_exit"
    assert close_tr["crossed_settlement"] is True
    assert close_tr["settlement_capture_usd"] == pytest.approx(4.30, abs=1e-3)
    assert close_tr["hedge_pnl_usd"] == pytest.approx(100.0, abs=1e-2)
    assert close_tr["price_pnl_usd"] == pytest.approx(-100.0, abs=1e-2)
    assert close_tr["opened_lag_sec"] == pytest.approx(-210.0)
    assert close_tr["hold_minutes"] == pytest.approx(18.5)
    assert isinstance(close_tr["avg_unhedged_beta_usd"], float) and math.isfinite(close_tr["avg_unhedged_beta_usd"])
    assert r2["summary"]["settlement_capture_usd"] == pytest.approx(4.30, abs=1e-3)
    assert isinstance(r2["summary"]["avg_unhedged_beta_usd"], float)
    assert r2["state"]["reserve_yield_usd"] > expected_y1

    # Verify /api/v1/trades surfaces settlement_capture_usd, negative opened_lag_sec, and non-null avg_unhedged_beta_usd!
    tr_doc = td.build_trades_payload(paper_root, strategy="micro_alpha_paper", status="closed")
    assert tr_doc["count"] == 1
    tr0 = tr_doc["trades"][0]
    assert tr0["settlement_capture_usd"] == pytest.approx(4.30, abs=1e-3)
    assert tr0["event_timing"]["opened_lag_sec"] == pytest.approx(-210.0)
    assert tr0["event_timing"]["avg_unhedged_beta_usd"] is not None
    assert math.isfinite(tr0["event_timing"]["avg_unhedged_beta_usd"])


def test_micro_alpha_hard_max_hold_30m_force_closes_even_without_marks(tmp_path: Path) -> None:
    cfg = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_max_hold_minutes=60.0,  # deliberately >30m; engine MUST clamp hard max hold <= 30m!
        settlement_post_hour_max_minutes=20.0,
        min_tick_interval_ms=60_000,
    )
    t_open = _ts_utc(2026, 12, 2, 12, 56, 30)
    snap = _micro_snap(
        t_open,
        [
            {
                "coin": "WLD",
                "mark_px": 2.0,
                "open_interest_usd": 30_000_000.0,
                "funding_hourly_bps": 8.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 7.0,
                "net_capture_5m_bps": 8.0,
                "beta_btc": 1.0,
            }
        ],
    )
    mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t_open,
        snapshot=snap,
        live_marks={"WLD": 2.0, "BTC": 90_000.0},
    )
    # 31 minutes later with NO live marks -> MUST force-close via timeout (NEVER hold 4-12 hours!)
    t_late = t_open + 31 * 60_000
    r_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t_late,
        snapshot=_micro_snap(t_open, []),
        live_marks=None,
    )
    assert r_close["state"]["settlement_positions"] == {}
    assert r_close["trades"][0]["reason"] == "settlement_max_hold_timeout"


def test_run_hl_micro_alpha_paper_tick_cli_new_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paper_root = tmp_path / "paper"
    _write_json(paper_root / "hl_hyperevm_defi" / "snapshot.json", {"tier0_lending_apr_pct": 12.25})
    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_audit_0ded5a8")
    captured: dict[str, Any] = {}

    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_marks_and_funding", lambda: ({}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_market_context", lambda: ({}, {}, {}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_settled_funding_bps_for_open_positions", lambda *_a, **_kw: {}, cli=mod)
    patch_micro_alpha(monkeypatch, "_extract_snapshot_coins", lambda *_a, **_kw: [], cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_betas", lambda *_a, **_kw: {}, cli=mod)

    def _fake_tick(**kwargs):
        captured["cfg"] = kwargs["cfg"]
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}}

    patch_micro_alpha(monkeypatch, "run_micro_alpha_paper_tick", _fake_tick)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(paper_root / "hl_micro_alpha_paper")])
    assert res.exit_code == 0, res.output
    cfg: mapaper.MicroAlphaPaperConfig = captured["cfg"]
    assert cfg.enforce_settlement_entry_window is True
    assert cfg.settlement_beta_hedge is True
    assert cfg.settlement_max_hold_minutes <= 30.0
    assert cfg.settlement_post_hour_max_minutes == pytest.approx(20.0)
    assert cfg.settlement_min_post_hour_close_minutes == pytest.approx(10.0)
    assert cfg.settlement_min_abs_apr_pct == pytest.approx(50.0)
    assert cfg.settlement_use_maker_alo is True
    assert cfg.reserve_sweep_enabled is True
    assert cfg.idle_cash_lending_apr_pct == pytest.approx(12.25)


# ---------------------------------------------------------------------------
# 3. Analytics: Tier-0 Idle Cash Sweep Recognition Across ALL 6+1 Paper Sleeves
# ---------------------------------------------------------------------------


def test_analytics_idle_cash_drag_recognizes_tier0_sweep_across_all_6_paper_sleeves(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 1, 0, 0)
    t1 = _ts_utc(2026, 12, 2, 0, 0)
    _write_json(tmp_path / "hl_hyperevm_defi" / "snapshot.json", {"tier0_lending_apr_pct": 10.42})
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 10.42},
            "sleeves": [
                {"name": "micro_alpha_paper", "target_weight_pct": 10.0, "actual_weight_pct": 10.0, "allocation_usd": 25_000.0},
                {"name": "boros_paper", "target_weight_pct": 10.0, "actual_weight_pct": 10.0, "allocation_usd": 25_000.0},
                {"name": "stat_arb_paper", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
                {"name": "cex_dex_paper", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
                {"name": "cross_dex_paper", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
                {"name": "hip3_paper", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
            ],
        },
    )

    # Seed ALL 6 paper sleeves + spot_perp using the full variety of Tier-0 sweep schemas
    sleeves_states: dict[str, tuple[str, dict[str, Any]]] = {
        "spot_perp": (
            "hl_spot_perp_paper",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_200.0,
                "hlp_reserve_usd": 15_000.0,
                "swept_treasury_usd": 85_000.0,
                "free_cash_usd": 0.0,
                "treasury_lending_apr_pct": 10.42,
                "cum_idle_yield_usd": 24.5,
                "positions": {},
            },
        ),
        "stat_arb_paper": (
            "hl_stat_arb_paper",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_150.0,
                "swept_treasury_usd": 50_150.0,
                "free_cash_usd": 0.0,
                "treasury_lending_apr_pct": 10.42,
                "cum_idle_yield_usd": 15.0,
                "positions": {},
            },
        ),
        "cex_dex_paper": (
            "hl_cex_dex_paper",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_100.0,
                "swept_treasury_usd": 48_000.0,
                "free_cash_usd": 2_100.0,  # small hot operational buffer
                "treasury_lending_apr_pct": 10.42,
                "cum_tier0_lending_yield_usd": 12.0,
                "positions": {},
            },
        ),
        "cross_dex": (
            "hl_cross_dex_paper",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_080.0,
                "pooled_treasury_usd": 50_080.0,
                "free_cash_usd": 0.0,
                "treasury_lending_apr_pct": 10.42,
                "cum_idle_yield_usd": 11.2,
                "positions": {},
            },
        ),
        "hip3_paper": (
            "hl_hip3_paper",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_120.0,
                "swept_to_treasury_usd": 50_120.0,
                "free_cash_usd": 0.0,
                "treasury_lending_apr_pct": 10.42,
                "cum_idle_yield_usd": 14.0,
                "positions": {},
            },
        ),
        "micro_alpha_paper": (
            "hl_micro_alpha_paper",
            {
                "starting_capital_usd": 25_000.0,
                "equity_usd": 25_040.0,
                "idle_cash_usd": 25_040.0,
                "swept_treasury_usd": 25_040.0,
                "free_cash_usd": 0.0,
                "reserve_sweep_enabled": True,
                "reserve_apr_pct": 10.42,
                "reserve_yield_usd": 7.1,
                "idle_cash_yield_usd": 7.1,
                "avg_unhedged_beta_usd": 12.5,
                "positions": {},
                "settlement_positions": {},
            },
        ),
        "boros_paper": (
            "hl_boros_paper",
            {
                # Schema where sleeve sets reserve_sweep_enabled + free_collateral_usd + reserve_apr_pct/reserve_yield_usd
                "starting_capital_usd": 25_000.0,
                "equity_usd": 25_060.0,
                "collateral_used_usd": 5_000.0,
                "free_collateral_usd": 20_060.0,
                "reserve_sweep_enabled": True,
                "reserve_apr_pct": 10.42,
                "reserve_yield_usd": 5.8,
                "positions": {},
            },
        ),
    }

    for _rid, (folder, st_doc) in sleeves_states.items():
        _write_json(tmp_path / folder / "state.json", st_doc)
        pd.DataFrame(
            [
                {"ts_ms": t0, "equity_usd": st_doc["starting_capital_usd"]},
                {"ts_ms": t1, "equity_usd": st_doc["equity_usd"]},
            ]
        ).to_parquet(tmp_path / folder / "ticks.parquet", index=False)

    payload = ar.build_desk_analytics_payload(tmp_path)
    lb = {r["id"]: r for r in payload["leaderboard"]}

    for rid in ("spot_perp", "stat_arb_paper", "cross_dex", "hip3_paper", "micro_alpha_paper", "boros_paper"):
        row = lb[rid]
        drag = row["idle_cash_drag"]
        assert drag["reserve_sweep_enabled"] is True, f"{rid} missed reserve_sweep_enabled"
        assert drag["uninvested_cash_usd"] == pytest.approx(0.0), f"{rid} double-penalized swept cash: {drag}"
        assert drag["foregone_tier0_yield_usd_per_day"] == pytest.approx(0.0), f"{rid} has false idle drag: {drag}"
        assert drag["idle_cash_drag_usd_per_day"] == pytest.approx(0.0)
        assert drag["hlp_or_tier0_swept_usd"] > 0.0
        assert drag["reserve_apr_pct"] == pytest.approx(10.42)
        assert drag["reserve_yield_usd"] > 0.0
        assert row["capital_efficiency"] is not None
        assert row["capital_efficiency"]["reserve_sweep_enabled"] is True

    # cex_dex_paper kept $2,100 operational buffer, swept $48,000 -> drag ONLY on $2,100 (NOT $50,100!)
    cx_drag = lb["cex_dex_paper"]["idle_cash_drag"]
    assert cx_drag["hlp_or_tier0_swept_usd"] == pytest.approx(48_000.0)
    assert cx_drag["uninvested_cash_usd"] == pytest.approx(2_100.0)
    assert cx_drag["idle_cash_drag_usd_per_day"] == pytest.approx(2_100.0 * 0.1042 / 365.0, abs=1e-3)

    # micro_alpha_paper surfaces finite avg_unhedged_beta_usd on analytics leaderboard
    assert lb["micro_alpha_paper"]["avg_unhedged_beta_usd"] == pytest.approx(12.5)

    # Telemetry bundle idle cash also drops to 0 for swept sleeves!
    bundle = td.build_metrics_diagnostics_bundle(tmp_path)
    assert bundle["sleeve_idle_uninvested_cash_usd"]["micro_alpha_paper"] == pytest.approx(0.0)
    assert bundle["sleeve_idle_uninvested_cash_usd"]["boros_paper"] == pytest.approx(0.0)
    assert bundle["sleeve_idle_uninvested_cash_usd"]["stat_arb_paper"] == pytest.approx(0.0)
    assert bundle["sleeve_idle_uninvested_cash_usd"]["cex_dex_paper"] == pytest.approx(2_100.0)

    # Autopilot look-through recognizes Tier-0 sweep across all 6 sleeves (only cex_dex $2.1k buffer is idle)
    ap_attr = td.build_autopilot_attribution_payload(tmp_path)
    assert ap_attr["lookthrough"]["lookthrough_tier0_pct"] > 90.0
    assert ap_attr["lookthrough"]["lookthrough_idle_cash_pct"] < 1.5
    assert "micro_alpha_paper" not in ap_attr["lookthrough_idle_cash"]["by_sleeve_usd"]
    assert "boros_paper" not in ap_attr["lookthrough_idle_cash"]["by_sleeve_usd"]


# ---------------------------------------------------------------------------
# 4. Telemetry Diagnostics: Boros Gate Rejections (Persisted & Snapshot-Derived)
# ---------------------------------------------------------------------------


def test_telemetry_diagnostics_surfaces_boros_gate_rejections_not_100pct_pass(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)

    # Case A: Boros state has 1 open position and NO explicit gate_rejections, while hl_boros/snapshot.json
    # contains illiquid, short-TTM, and below-hurdle rejected markets -> must derive rejections & pass_rate < 100%!
    d_synth = tmp_path / "synth"
    _write_json(
        d_synth / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 25_000.0,
            "last_tick_ms": now_ms,
            "positions": {"101": {"market_id": "101", "symbol": "HL-ETH-40D", "notional_usd": 5_000.0}},
        },
    )
    _write_json(
        d_synth / "hl_boros" / "snapshot.json",
        {
            "observed_at_ms": now_ms,
            "markets": [
                {"market_id": "101", "symbol": "HL-ETH-40D", "is_actionable": True, "days_to_maturity": 40.0, "best_ask_apr_pct": 5.0, "floating_apr_pct": 15.0},
                {"market_id": "102", "symbol": "HL-TINY-30D", "is_actionable": False, "days_to_maturity": 30.0, "best_ask_apr_pct": 2.0, "floating_apr_pct": 15.0},
                {"market_id": "103", "symbol": "HL-BTC-3D", "is_actionable": True, "days_to_maturity": 3.0, "best_ask_apr_pct": 4.0, "floating_apr_pct": 20.0},
                {"market_id": "104", "symbol": "HL-SOL-30D", "is_actionable": True, "days_to_maturity": 30.0, "best_bid_apr_pct": 10.0, "best_ask_apr_pct": 11.0, "floating_apr_pct": 10.5},
            ],
        },
    )
    gates_a = td.build_gates_diagnostics_payload(d_synth, window="24h")
    bo_a = gates_a["by_strategy"]["boros_paper"]
    assert bo_a["passed"] == 1
    assert bo_a["rejected"] == 3
    assert bo_a["total_evaluated"] == 4
    assert bo_a["pass_rate_pct"] == pytest.approx(25.0)
    assert bo_a["counts_by_reason"]["liquidity_gate"] == 1  # not_actionable (illiquid)
    assert bo_a["counts_by_reason"]["payback_gate"] == 2  # days_to_maturity < 7 + below_ttm_hurdle

    bundle_a = td.build_metrics_diagnostics_bundle(d_synth)
    assert bundle_a["gate_rejections"]["boros_paper"]["payback_gate"] == 2
    assert bundle_a["gate_pass_rate_24h_pct"]["boros_paper"] == pytest.approx(25.0)

    # Case B: Boros state has explicit persisted gate_rejections (preferred over snapshot derivation)
    d_explicit = tmp_path / "explicit"
    _write_json(
        d_explicit / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 25_000.0,
            "last_tick_ms": now_ms,
            "signals_passed_count": 0,
            "gate_rejections": {"below_ttm_hurdle": 14, "min_days_to_maturity": 6, "min_abs_fixed_apr": 4},
            "recent_gate_rejections": [
                {
                    "ts_ms": now_ms,
                    "symbol": "HL-HYPE-28D",
                    "venue": "boros",
                    "apr_pct": 3.5,
                    "reason": "below_ttm_hurdle",
                    "detail": "edge < hurdle",
                }
            ],
            "positions": {},
        },
    )
    gates_b = td.build_gates_diagnostics_payload(d_explicit, window="24h")
    bo_b = gates_b["by_strategy"]["boros_paper"]
    assert bo_b["passed"] == 0
    assert bo_b["rejected"] == 24
    assert bo_b["total_evaluated"] == 24
    assert bo_b["pass_rate_pct"] == pytest.approx(0.0)
    assert bo_b["counts_by_reason"] == {"payback_gate": 20, "spread_gate": 4}
    assert any(ev["strategy"] == "boros_paper" for ev in gates_b["top_rejected"])


# ---------------------------------------------------------------------------
# 5. Adversarial Review Regression Tests: M1, M6, M9, L1, L2, L4
# ---------------------------------------------------------------------------


def test_m1_lookthrough_venue_and_tier_symmetry_for_cxd_boros_micro_alpha(tmp_path: Path) -> None:
    """M1: Tier-0 swept cash in cex_dex_paper, boros_paper, and micro_alpha_paper must match across venue & tier."""
    ap = {
        "equity_usd": 100_000.0,
        "sleeve_allocations_usd": {
            "cex_dex_paper": 50_000.0,
            "boros_paper": 30_000.0,
            "micro_alpha_paper": 20_000.0,
        },
    }
    cxd = {
        "equity_usd": 100_000.0,
        "positions": {"BTC": {"margin_locked_usd": 20_000.0}},
        "swept_treasury_usd": 72_000.0,
        "free_cash_usd": 8_000.0,
        "risk_telemetry": {
            "venue_breakdown_usd": {
                "HyperCore": 10_000.0,
                "OKX": 10_000.0,
                "HyperEVM Lending (Morpho/Felix)": 72_000.0,
                "Cash / USDC": 8_000.0,
            }
        },
    }
    boros = {
        "equity_usd": 25_000.0,
        "collateral_used_usd": 5_000.0,
        "swept_treasury_usd": 18_000.0,
        "free_cash_usd": 2_000.0,
        "reserve_sweep_enabled": True,
        "reserve_apr_pct": 10.42,
        "positions": {"101": {"collateral_posted_usd": 5_000.0}},
    }
    micro_alpha = {
        "equity_usd": 25_000.0,
        "margin_locked_usd": 2_500.0,
        "swept_treasury_usd": 20_250.0,
        "free_cash_usd": 2_250.0,
        "reserve_sweep_enabled": True,
        "reserve_apr_pct": 10.42,
        "settlement_positions": {"KPEPE": {"margin_locked_usd": 2_500.0}},
    }

    _write_json(tmp_path / "hl_autopilot" / "state.json", ap)
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", cxd)
    _write_json(tmp_path / "hl_boros_paper" / "state.json", boros)
    _write_json(tmp_path / "hl_micro_alpha_paper" / "state.json", micro_alpha)

    exp = ar.build_consolidated_risk_exposure(tmp_path)
    venues = {r["label"]: r["usd"] for r in exp["venue_concentration"]}
    tiers = {r["label"]: r["usd"] for r in exp["asset_tier_concentration"]}

    # Expected Tier-0 Lending USD across all 3 sleeves:
    # cxd: 50k * (72k/100k) = 36,000
    # boros: 30k * (18k/25k) = 21,600
    # micro_alpha: 20k * (20.25k/25k) = 16,200
    # Total Lending = 73,800; Total Cash = 4,000 + 2,400 + 1,800 = 8,200
    assert venues[ar.VENUE_LENDING] == pytest.approx(73_800.0)
    assert tiers[ar.TIER_LENDING] == pytest.approx(73_800.0)
    assert venues[ar.TIER_CASH] == pytest.approx(8_200.0)
    assert tiers[ar.TIER_CASH] == pytest.approx(8_200.0)
    # Deployed portions per sleeve match exactly: cxd=10k, boros=6k, micro_alpha=2k
    assert tiers["Crypto - CEXxDEX Neutral"] == pytest.approx(10_000.0)
    assert venues["HyperCore"] + venues["OKX"] == pytest.approx(10_000.0)
    assert venues["Pendle Boros"] == pytest.approx(6_000.0)
    assert tiers["Crypto - Boros Fixed Funding"] == pytest.approx(6_000.0)
    assert venues["HyperCore Perp (Micro-Alpha)"] == pytest.approx(2_000.0)
    assert tiers["Crypto - Event-Driven / Directional-Tilted"] == pytest.approx(2_000.0)

    # Backward compatibility: direct call without new kwargs still succeeds
    legacy_tiers = ar._autopilot_look_through_tiers(ap, None, None, None, None, None)
    assert sum(legacy_tiers.values()) == pytest.approx(100_000.0)


def test_m6_beta_hedge_rt_fee_screening_and_non_positive_empirical_beta_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6: Screening subtracts 2*beta*fee_bps on hedge leg & _fetch_live_betas preserves raw_beta<=0 for fail-closed."""
    t_5630 = _ts_utc(2026, 12, 2, 12, 56, 30)

    # 1. Entry screening subtracts beta-hedge RT fee:
    # cap_1m=9.0, beta=1.5, maker_fee=1.5 -> hedge RT fee = 2 * 1.5 * 1.5 = 4.5 bps -> eff_cap_1m = 4.5 < 5.0 -> REJECT!
    cfg_maker = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_use_maker_alo=True,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        min_tick_interval_ms=60_000,
    )
    snap_marginal = _micro_snap(
        t_5630,
        [
            {
                "coin": "MEME",
                "mark_px": 1.0,
                "open_interest_usd": 25_000_000.0,
                "funding_hourly_bps": 10.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 9.0,
                "net_capture_5m_bps": 9.5,
                "beta_btc": 1.5,
            }
        ],
    )
    r_rej = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "m6_maker_rej",
        cfg=cfg_maker,
        now_ms=t_5630,
        snapshot=snap_marginal,
        live_marks={"MEME": 1.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"MEME": 10.0, "BTC": 0.0},
    )
    assert r_rej["state"]["settlement_positions"] == {}
    assert r_rej["state"]["gate_rejections"].get("spread_gate", 0) >= 1
    assert any(ev.get("reason_raw") == "min_capture" for ev in r_rej["state"].get("recent_gate_rejections") or [])

    # Same trade with higher capture (14.0 bps): passes under maker_alo (14.0 - 4.5 = 9.5 >= 5.0)
    # but REJECTS under taker (14.0 - 2 * 1.5 * 4.5 = 0.5 < 5.0)!
    snap_mid = _micro_snap(
        t_5630,
        [
            {
                "coin": "MEME",
                "mark_px": 1.0,
                "open_interest_usd": 25_000_000.0,
                "funding_hourly_bps": 16.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 14.0,
                "net_capture_5m_bps": 14.0,
                "beta_btc": 1.5,
            }
        ],
    )
    r_pass_maker = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "m6_maker_ok",
        cfg=cfg_maker,
        now_ms=t_5630,
        snapshot=snap_mid,
        live_marks={"MEME": 1.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"MEME": 16.0, "BTC": 0.0},
    )
    assert "MEME" in r_pass_maker["state"]["settlement_positions"]

    cfg_taker = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_use_maker_alo=False,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        min_tick_interval_ms=60_000,
    )
    r_rej_taker = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "m6_taker_rej",
        cfg=cfg_taker,
        now_ms=t_5630,
        snapshot=snap_mid,
        live_marks={"MEME": 1.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"MEME": 16.0, "BTC": 0.0},
    )
    assert r_rej_taker["state"]["settlement_positions"] == {}
    assert r_rej_taker["state"]["gate_rejections"].get("spread_gate", 0) >= 1
    assert any(ev.get("reason_raw") == "min_capture" for ev in r_rej_taker["state"].get("recent_gate_rejections") or [])

    # 2. _fetch_live_betas records negative/zero raw_beta (e.g. PAXG inversely correlated to BTC) instead of omitting
    cli_mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_m6_beta")
    btc_rets = {i: (0.01 if i % 2 == 0 else -0.01) for i in range(48)}
    paxg_rets = {i: -0.35 * v for i, v in btc_rets.items()}  # negative empirical beta = -0.35
    flat_rets = {i: 0.0 for i in range(48)}  # zero empirical beta = 0.0

    def _fake_candle_returns(_client, coin, _start, _end):
        if coin == "BTC":
            return btc_rets
        if coin == "PAXG":
            return paxg_rets
        if coin == "USDE":
            return flat_rets
        return {}

    patch_micro_alpha(monkeypatch, "_fetch_candle_returns", _fake_candle_returns, cli=cli_mod)
    betas = cli_mod._fetch_live_betas(["PAXG", "USDE"], now_ms=t_5630, hedge_coin="BTC")
    assert "PAXG" in betas and betas["PAXG"] == pytest.approx(-0.35)
    assert "USDE" in betas and betas["USDE"] == pytest.approx(0.0)

    # Feeding those live_betas into run_micro_alpha_paper_tick MUST fail closed (NOT fallback to default beta=1.0)
    snap_paxg = _micro_snap(
        t_5630,
        [
            {
                "coin": "PAXG",
                "mark_px": 2700.0,
                "open_interest_usd": 40_000_000.0,
                "funding_hourly_bps": 20.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 18.0,
                "net_capture_5m_bps": 18.0,
            }
        ],
    )
    r_paxg = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "m6_paxg_fail_closed",
        cfg=cfg_maker,
        now_ms=t_5630,
        snapshot=snap_paxg,
        live_marks={"PAXG": 2700.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PAXG": 20.0, "BTC": 0.0},
        live_betas=betas,
    )
    assert r_paxg["state"]["settlement_positions"] == {}
    assert r_paxg["state"]["gate_rejections"].get("hedge_gate", 0) >= 1
    assert any(ev.get("reason_raw") == "missing_beta_hedge" for ev in r_paxg["state"].get("recent_gate_rejections") or [])


def test_m9_readiness_payback_does_not_double_count_boros_mtm_or_micro_bounce(tmp_path: Path) -> None:
    """M9: boros_paper cum_mtm_usd and micro_alpha_paper cum_bounce_pnl_usd must not be added twice."""
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 25_200.0,
            "starting_capital_usd": 25_000.0,
            "cum_funding_usd": 100.0,
            "cum_mtm_usd": 200.0,
            "cum_costs_usd": 100.0,
        },
    )
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 25_200.0,
            "starting_capital_usd": 25_000.0,
            "cum_funding_usd": 100.0,
            "cum_bounce_pnl_usd": 200.0,
            "cum_costs_usd": 100.0,
        },
    )
    row_base = {
        "days_tracked": 10,
        "sharpe_net": 1.2,
        "max_dd_net_pct": -1.0,
        "share_price_net": 1.008,
        "net_returns": {"all_time": 0.8},
    }
    rd_boros, _ = ar.compute_strategy_readiness_and_capacity(tmp_path, {**row_base, "id": "boros_paper"})
    rd_micro, _ = ar.compute_strategy_readiness_and_capacity(tmp_path, {**row_base, "id": "micro_alpha_paper"})

    # carry = 100 + 200 = 300; costs = 100 -> gross_over_cost_ratio MUST be 3.0 (NOT 5.0 from double-counting!)
    assert rd_boros["axes_explain"]["payback"]["gross_over_cost_ratio"] == pytest.approx(3.0)
    assert rd_boros["axes_explain"]["payback"]["raw_value"] == pytest.approx(3.0)
    assert rd_micro["axes_explain"]["payback"]["gross_over_cost_ratio"] == pytest.approx(3.0)
    assert rd_micro["axes_explain"]["payback"]["raw_value"] == pytest.approx(3.0)


def test_l1_micro_alpha_taker_exit_fee_no_hour_wraparound_and_closed_beta_preservation(tmp_path: Path) -> None:
    """L1: Taker exit fee symmetry, multi-hour post-settlement elapsed minutes without wraparound, and closed beta preservation."""
    # 1. Taker exit fee uses taker_fee_bps when settlement_use_maker_alo=False
    cfg_taker = mapaper.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_use_maker_alo=False,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_max_hold_minutes=25.0,
        settlement_post_hour_max_minutes=20.0,
        settlement_min_post_hour_close_minutes=10.0,
        min_tick_interval_ms=60_000,
    )
    t_open = _ts_utc(2026, 12, 2, 11, 56, 30)
    snap = _micro_snap(
        t_open,
        [
            {
                "coin": "PENDLE",
                "mark_px": 5.0,
                "open_interest_usd": 35_000_000.0,
                "funding_hourly_bps": 24.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 22.0,
                "net_capture_5m_bps": 22.0,
                "beta_btc": 1.0,
            }
        ],
    )
    d_taker = tmp_path / "l1_taker"
    r_open = mapaper.run_micro_alpha_paper_tick(
        state_dir=d_taker,
        cfg=cfg_taker,
        now_ms=t_open,
        snapshot=snap,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PENDLE": 24.0, "BTC": 0.0},
    )
    assert "PENDLE" in r_open["state"]["settlement_positions"]
    # Entry fee = (4000 + 4000) * 4.5 bps = $3.60
    assert r_open["state"]["settlement_positions"]["PENDLE"]["entry_fee_usd"] == pytest.approx(3.60)

    t_close = _ts_utc(2026, 12, 2, 12, 15, 0)
    r_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=d_taker,
        cfg=cfg_taker,
        now_ms=t_close,
        snapshot=_micro_snap(t_close, []),
        live_marks={"PENDLE": 5.20, "BTC": 90_000.0},  # primary moves +4% so closed avg_unhedged_beta_usd > 0
        settled_funding_hourly_bps={"PENDLE": 20.0, "BTC": 0.0},
    )
    cl_tr = [t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"][0]
    # Exit fee MUST ALSO use taker_fee_bps: (4000 + 4000) * 4.5 bps = $3.60 -> RT cost = $7.20
    assert cl_tr["cost_usd"] == pytest.approx(3.60)
    assert cl_tr["round_trip_cost_usd"] == pytest.approx(7.20)
    hist_beta = r_close["state"]["avg_unhedged_beta_usd"]
    assert hist_beta > 0.0

    # 3. Opening a new perfectly hedged position (open unhedged = 0.0) must preserve historical closed avg_unhedged_beta_usd
    t_open2 = _ts_utc(2026, 12, 2, 12, 56, 30)
    from dataclasses import replace

    cfg_taker_nocd = replace(cfg_taker, losing_coin_cooldown_hours=0.0)
    r_open2 = mapaper.run_micro_alpha_paper_tick(
        state_dir=d_taker,
        cfg=cfg_taker_nocd,
        now_ms=t_open2,
        snapshot=_micro_snap(
            t_open2,
            [
                {
                    "coin": "PENDLE",
                    "mark_px": 5.0,
                    "open_interest_usd": 35_000_000.0,
                    "funding_hourly_bps": 20.0,
                    "receiver_side": "short",
                    "net_capture_1m_bps": 18.0,
                    "net_capture_5m_bps": 18.0,
                    "beta_btc": 1.0,
                }
            ],
        ),
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PENDLE": 24.0, "BTC": 0.0},
    )
    assert "PENDLE" in r_open2["state"]["settlement_positions"]
    assert r_open2["state"]["avg_unhedged_beta_usd"] == pytest.approx(hist_beta)
    assert r_open2["state"]["open_unhedged_beta_usd"] == pytest.approx(0.0)

    # 2. min_after_hour elapsed past settle_hour_ms without modulo wraparound:
    # Opened 11:56:30 (settle=12:00:00), max_hold disabled (enforce_entry_window=False), post_hour_max=20m, min_post_close=10m.
    # Evaluated at 13:02:00 UTC (62m after 12:00:00, even though minute-of-hour is :02 < 10m!) -> MUST close!
    cfg_nowrap = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=False,
        settlement_beta_hedge=False,
        settlement_max_hold_minutes=0.0,  # disable elapsed max_hold to isolate min_after_hour check
        settlement_post_hour_max_minutes=20.0,
        settlement_min_post_hour_close_minutes=10.0,
        min_tick_interval_ms=60_000,
    )
    d_wrap = tmp_path / "l1_nowrap"
    mapaper.run_micro_alpha_paper_tick(
        state_dir=d_wrap,
        cfg=cfg_nowrap,
        now_ms=t_open,
        snapshot=snap,
        live_marks={"PENDLE": 5.0},
    )
    t_1302 = _ts_utc(2026, 12, 2, 13, 2, 0)
    r_1302 = mapaper.run_micro_alpha_paper_tick(
        state_dir=d_wrap,
        cfg=cfg_nowrap,
        now_ms=t_1302,
        snapshot=_micro_snap(t_1302, []),
        live_marks={"PENDLE": 5.0},
    )
    assert r_1302["state"]["settlement_positions"] == {}
    assert any(t["action"] == "SETTLEMENT_CLOSE" for t in r_1302["trades"])


def test_l2_boros_fallback_ttm_40pct_threshold_and_reason_priority(tmp_path: Path) -> None:
    """L2: normalize_gate_reason prioritizes ttm over hurdle, and fallback Boros TTM ratio uses 0.40*days."""
    assert td.normalize_gate_reason("below_ttm_hurdle") == "payback_gate"
    assert td.normalize_gate_reason("min_days_to_maturity") == "payback_gate"
    assert td.normalize_gate_reason("below_roe_hurdle") == "roe_hurdle"

    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    # rt_cost_bps = 19.0 (DEFAULT_PERP_ROUND_TRIP_COST_BPS=9.0 + 10.0 boros fee) -> 0.19%
    # At days=30, hurdle ~ (0.19 / 30) * 365 * ... let's use days=25:
    # breakeven_days = (0.19 / edge) * 365 = 69.35 / edge
    # Market A (edge=9.0%, days=25): breakeven=7.71d = 0.308 * 25d -> between 0.25 and 0.40 -> MUST PASS fallback check!
    # Market B (edge=6.0%, days=25): breakeven=11.56d = 0.462 * 25d -> > 0.40 * 25d -> MUST REJECT as payback_gate!
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {"equity_usd": 25_000.0, "last_tick_ms": now_ms, "positions": {}},
    )
    _write_json(
        tmp_path / "hl_boros" / "snapshot.json",
        {
            "observed_at_ms": now_ms,
            "markets": [
                {
                    "market_id": "201",
                    "symbol": "HL-PASS-30PCT",
                    "is_actionable": True,
                    "days_to_maturity": 25.0,
                    "best_ask_apr_pct": 5.0,
                    "floating_apr_pct": 14.0,  # edge = 9.0% -> breakeven ~7.7d (31% of 25d <= 40%)
                },
                {
                    "market_id": "202",
                    "symbol": "HL-REJ-46PCT",
                    "is_actionable": True,
                    "days_to_maturity": 25.0,
                    "best_ask_apr_pct": 5.0,
                    "floating_apr_pct": 11.0,  # edge = 6.0% -> breakeven ~11.6d (46% of 25d > 40%)
                },
            ],
        },
    )
    gates = td.build_gates_diagnostics_payload(tmp_path, window="24h")
    bo = gates["by_strategy"]["boros_paper"]
    assert bo["rejected"] == 1
    assert bo["counts_by_reason"] == {"payback_gate": 1}
    assert any(ev["symbol"] == "HL-REJ-46PCT" and ev["reason"] == "payback_gate" for ev in gates["top_rejected"])
    assert not any(ev["symbol"] == "HL-PASS-30PCT" for ev in gates["top_rejected"])


def test_l4_scheduler_last_slot_run_second_level_hydration(tmp_path: Path) -> None:
    """L4: Earlier run between :56:00 and :56:29 must NOT suppress :56:30 after restart; >= :56:30 MUST dedup."""
    ma = {j.name: j for j in build_job_specs()}["micro_alpha_paper"]

    # Case 1: Manual/bootstrap run at 12:56:05 UTC, restart before 12:56:30 -> MUST still fire at 12:56:30 UTC!
    d_early = tmp_path / "l4_early"
    _write_json(
        d_early / "paper" / "hl_worker_status.json",
        {
            "jobs": [
                {
                    "name": "micro_alpha_paper",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 12:56:05 UTC",
                    "last_finished_at_utc": "2026-12-02 12:56:08 UTC",
                    "last_exit_code": 0,
                    "runs_ok": 1,
                }
            ]
        },
    )
    sched_early = WorkerScheduler(data_dir=d_early, jobs=[ma], telegram_enabled=False, startup_catchup_minutes=20)
    assert "micro_alpha_paper" not in sched_early._last_slot_run
    assert sched_early.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 20, tzinfo=timezone.utc)) == []
    due_at_30 = sched_early.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 30, tzinfo=timezone.utc))
    assert [(j.name, sk) for j, sk in due_at_30] == [("micro_alpha_paper", "2026-12-02 12:56:30")]

    # Case 2: Scheduled run already started at 12:56:32 UTC, restart at 12:56:45 -> MUST NOT re-fire!
    d_done = tmp_path / "l4_done"
    _write_json(
        d_done / "paper" / "hl_worker_status.json",
        {
            "jobs": [
                {
                    "name": "micro_alpha_paper",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 12:56:32 UTC",
                    "last_finished_at_utc": "2026-12-02 12:56:36 UTC",
                    "last_exit_code": 0,
                    "runs_ok": 1,
                }
            ]
        },
    )
    sched_done = WorkerScheduler(data_dir=d_done, jobs=[ma], telegram_enabled=False, startup_catchup_minutes=20)
    assert sched_done._last_slot_run.get("micro_alpha_paper") == "2026-12-02 12:56:30"
    assert sched_done.collect_due_jobs(datetime(2026, 12, 2, 12, 56, 45, tzinfo=timezone.utc)) == []


def test_codex_p2_micro_alpha_holds_position_opened_at_54_through_00_boundary(tmp_path: Path) -> None:
    """Codex P2 #4: position opened at :54:00 (horizon=5m) must NOT close at :59:00 before :00:00 settlement."""
    d = tmp_path / "micro_alpha_54"
    cfg = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_hedge_coin="BTC",
        settlement_use_maker_alo=True,
        settlement_min_abs_apr_pct=50.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_post_hour_close_minutes=10.0,
        settlement_post_hour_max_minutes=20.0,
        settlement_max_hold_minutes=25.0,
        min_tick_interval_ms=60_000,
    )
    t_54 = _ts_utc(2026, 12, 2, 11, 54, 0)
    t_59 = _ts_utc(2026, 12, 2, 11, 59, 0)
    t_15 = _ts_utc(2026, 12, 2, 12, 15, 0)
    snap = {
        "observed_at_ms": t_54,
        "funding_micro": [
            {
                "coin": "TRUMP",
                "mark_px": 10.0,
                "open_interest_usd": 40_000_000.0,
                "funding_hourly_bps": 25.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 18.0,
                "net_capture_5m_bps": 22.0,
                "beta_btc": 1.0,
            }
        ],
        "liq_walls": [],
    }
    r1 = mapaper.run_micro_alpha_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t_54,
        snapshot=snap,
        live_marks={"TRUMP": 10.0, "BTC": 60_000.0},
        live_funding_hourly_bps={"TRUMP": 25.0, "BTC": 1.0},
        live_betas={"TRUMP": 1.0},
    )
    assert "TRUMP" in r1["state"]["settlement_positions"]

    # Tick at :59:00 (elapsed 5m == exit_horizon_min, BEFORE :00:00!) -> MUST stay open!
    r2 = mapaper.run_micro_alpha_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t_59,
        snapshot={**snap, "observed_at_ms": t_59},
        live_marks={"TRUMP": 10.0, "BTC": 60_000.0},
        live_funding_hourly_bps={"TRUMP": 25.0, "BTC": 1.0},
        live_betas={"TRUMP": 1.0},
    )
    assert "TRUMP" in r2["state"]["settlement_positions"]
    assert r2["trades"] == []

    # Tick at :15:00 (post-settlement >= 10m) -> closes with full :00:00 settlement capture!
    r3 = mapaper.run_micro_alpha_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t_15,
        snapshot={**snap, "observed_at_ms": t_15},
        live_marks={"TRUMP": 10.0, "BTC": 60_000.0},
        live_funding_hourly_bps={"TRUMP": 25.0, "BTC": 1.0},
        settled_funding_hourly_bps={"TRUMP": 25.0, "BTC": 1.0},
        live_betas={"TRUMP": 1.0},
    )
    assert "TRUMP" not in r3["state"]["settlement_positions"]
    close_tr = next(t for t in r3["trades"] if t["action"] == "SETTLEMENT_CLOSE")
    assert close_tr["crossed_settlement"] is True
    assert close_tr["settlement_capture_usd"] > 0.0


def test_codex_p2_micro_alpha_taker_mode_deducts_primary_leg_extra_fee(tmp_path: Path) -> None:
    """Codex P2 #7: --taker mode must deduct 2*(taker-maker)=6 bps extra primary fee before capture gates."""
    t_56 = _ts_utc(2026, 12, 2, 11, 56, 30)
    # Snapshot capture = 15 bps (net of 3 bps maker RT). With beta=1, zero hedge funding:
    # - Hedge taker RT fee = 2 * 1.0 * 4.5 = 9.0 bps
    # - Primary extra taker RT fee = 2 * (4.5 - 1.5) = 6.0 bps
    # Total extra drag = 15.0 bps -> true net capture = 0.0 bps < 5.0 bps floor -> MUST REJECT!
    snap = {
        "observed_at_ms": t_56,
        "funding_micro": [
            {
                "coin": "WLD",
                "mark_px": 2.0,
                "open_interest_usd": 35_000_000.0,
                "funding_hourly_bps": 18.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 15.0,
                "net_capture_5m_bps": 15.0,
                "beta_btc": 1.0,
            }
        ],
        "liq_walls": [],
    }
    cfg_taker = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_hedge_coin="BTC",
        settlement_use_maker_alo=False,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        settlement_min_abs_apr_pct=50.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
    )
    res_rej = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "taker_rej",
        cfg=cfg_taker,
        now_ms=t_56,
        snapshot=snap,
        live_marks={"WLD": 2.0, "BTC": 60_000.0},
        live_funding_hourly_bps={"WLD": 18.0, "BTC": 0.0},
        live_betas={"WLD": 1.0},
    )
    assert res_rej["state"]["settlement_positions"] == {}
    assert res_rej["state"]["gate_rejections"].get("spread_gate", 0) >= 1

    # With capture=21 bps: 21 - 6 (primary extra) - 9 (hedge RT) = 6.0 bps >= 5.0 -> ADMITTED!
    snap_ok = {
        "observed_at_ms": t_56,
        "funding_micro": [{**snap["funding_micro"][0], "net_capture_1m_bps": 21.0, "net_capture_5m_bps": 21.0}],
        "liq_walls": [],
    }
    res_ok = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "taker_ok",
        cfg=cfg_taker,
        now_ms=t_56,
        snapshot=snap_ok,
        live_marks={"WLD": 2.0, "BTC": 60_000.0},
        live_funding_hourly_bps={"WLD": 18.0, "BTC": 0.0},
        live_betas={"WLD": 1.0},
    )
    assert "WLD" in res_ok["state"]["settlement_positions"]
