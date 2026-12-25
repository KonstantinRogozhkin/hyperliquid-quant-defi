from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_portfolio_dashboard as pdash
from hl_quant.api.app import create_app, sanitize_json
from hl_quant.metrics import _fmt_value, render_prometheus_metrics
from hl_quant.scheduler import JobSpec, WorkerScheduler


def test_h02_h03_m08_intraday_max_dd_nav_guard_filter_leverage_backfill_and_simple_ols(tmp_path: Path) -> None:
    # 1. H-02: Intraday 4h tick trough (-1.20%) on Day 1 is preserved in max_dd_gross_pct even after
    # Day 1 closes higher (-0.40%) and Day 2 recovers (-0.10%), and nav_guard_triggered rows are excluded!
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(
        json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": 99_900.0, "positions": {}}),
        encoding="utf-8",
    )
    t_base = int(datetime(2026, 11, 27, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
    pd.DataFrame(
        [
            {"tick_ms": t_base, "equity_usd": 98_800.0, "nav_guard_triggered": False},  # -1.20% intraday trough!
            {"tick_ms": t_base + 4 * 3_600_000, "equity_usd": 70_000.0, "nav_guard_triggered": True},  # clamped glitch -> ignored!
            {"tick_ms": t_base + 16 * 3_600_000, "equity_usd": 99_600.0, "nav_guard_triggered": False},  # Day 1 close (-0.40%)
            {"tick_ms": t_base + 28 * 3_600_000, "equity_usd": 99_900.0, "nav_guard_triggered": False},  # Day 2 close (-0.10%)
        ]
    ).to_parquet(sp_dir / "ticks.parquet", index=False)

    payload = ar.build_desk_analytics_payload(tmp_path)
    sp_row = next(r for r in payload["leaderboard"] if r["id"] == "spot_perp")
    assert sp_row["max_dd_gross_pct"] == pytest.approx(1.20, abs=0.02)
    assert sp_row["observations"] == 3  # 3 non-clamped ticks (not 2 daily closes, and clamped 70k excluded!)

    # 2. H-03: _leverage_history_stats backfills pre-migration NaN gross_leverage rows from gross_notional_usd / equity_usd
    # and does NOT duplicate the latest tick when state_ts_ms <= max_tick_ms
    h3_dir = tmp_path / "hl_hip3_paper"
    h3_dir.mkdir(parents=True)
    (h3_dir / "state.json").write_text(
        json.dumps({"equity_usd": 50_000.0, "last_tick_ms": t_base + 8 * 3_600_000, "positions": {}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"ts_ms": t_base, "equity_usd": 50_000.0, "gross_notional_usd": 30_000.0, "gross_leverage": float("nan")},
            {"ts_ms": t_base + 4 * 3_600_000, "equity_usd": 50_000.0, "gross_notional_usd": 30_000.0, "gross_leverage": float("nan")},
            {"ts_ms": t_base + 8 * 3_600_000, "equity_usd": 50_000.0, "gross_notional_usd": 0.0, "gross_leverage": 0.0},
        ]
    ).to_parquet(h3_dir / "ticks.parquet", index=False)
    risk = ar.build_consolidated_risk_exposure(tmp_path)
    h3_lev = next(r for r in risk["leverage_by_strategy"] if r["id"] == "hip3_paper")
    assert h3_lev["leverage_30d_max"] == pytest.approx(0.6)
    assert h3_lev["leverage_30d_avg"] == pytest.approx(0.4)  # (0.6 + 0.6 + 0.0) / 3 = 0.400 (no duplicate 4th 0.0!)

    # 3. M-08: Simple-return OLS eliminates spurious Jensen's inequality alpha on pure 1x buy-and-hold tracking
    idx = pd.date_range("2026-10-01", periods=33, freq="D").strftime("%Y-%m-%d")
    btc_vals = [100.0]
    for i in range(32):
        btc_vals.append(btc_vals[-1] * (1.08 if i % 2 == 0 else 0.9259259259259259))  # volatile zero-drift path
    btc_ser = pd.Series(btc_vals, index=idx)
    ols = ar.compute_ols_market_exposure({"trk": ("1x Tracker", btc_ser)}, btc_ser, factor_name="BTC")
    assert ols["rows"][0]["beta"] == pytest.approx(1.0, abs=1e-4)
    assert ols["rows"][0]["alpha_ann_pct"] == pytest.approx(0.0, abs=1e-4)


def test_h04_m02_m07_api_redaction_nan_resilience_and_metrics_net_pnl_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_EXPOSE_ACCOUNT_ADDRESS", raising=False)
    # 1. H-04: sanitize_json masks wallet addresses & redacts tokens/keys/addresses in last_error
    cleaned = sanitize_json(
        {
            "account_address": "0x2222222222222222222222222222222222222222",
            "user_address": "0x1111111111111111111111111111111111111111",
            "last_error": "HTTPError https://api.telegram.org/bot123456:ABCDEF_secret_token_1234567890/send addr=0x2222222222222222222222222222222222222222 key=0x"
            + "a" * 64,
        }
    )
    assert cleaned["account_address"] == "0x2222...2222"
    assert cleaned["user_address"] == "0x1111...1111"
    assert "ABCDEF_secret_token" not in cleaned["last_error"]
    assert "0x2222222222222222222222222222222222222222" not in cleaned["last_error"]
    assert "a" * 32 not in cleaned["last_error"]

    # 2. M-02: Prometheus hl_strategy_net_pnl_usd matches net_return_pct sign/value & _fmt_value(-1e-9) == "0"
    assert _fmt_value(-1e-9) == "0"
    overview = {"hip3_paper": {"starting_capital_usd": 50_000.0, "equity_usd": 50_020.0, "return_pct": 0.04, "positions": {}}}
    analytics = {"leaderboard": [{"id": "hip3_paper", "share_price_net": 0.9998, "net_returns": {"all_time": -0.02}, "max_dd_gross_pct": 0.1}]}
    prom = render_prometheus_metrics(overview, analytics=analytics)
    assert 'hl_strategy_net_pnl_usd{strategy="hip3_split_margin",category="Market Neutral",mode="paper"} -10' in prom

    # 3. M-07: Corrupt/non-numeric metamodel state never 500s /api/v1/overview or /metrics
    mm_dir = tmp_path / "hl_metamodel"
    mm_dir.mkdir(parents=True)
    (mm_dir / "state.json").write_text(
        json.dumps({"positions": {"BTC": {"hl_weight": "corrupt", "cex_legs": {"bybit": "bad"}, "cum_pnl_usd": None}}}),
        encoding="utf-8",
    )
    client = TestClient(create_app(data_root=tmp_path))
    assert client.get("/api/v1/overview").status_code == 200
    assert client.get("/metrics").status_code == 200

    # Legacy pre-PR37 intra-tick cum_perf_fee_usd is normalized to 0.0 when underwater without perf_fee_period
    norm_ap = pdash.normalize_autopilot_state(
        {"gross_share_price": 0.9997, "hwm_net_share_price": 1.0, "cum_perf_fee_usd": 0.0819}
    )
    assert norm_ap is not None and norm_ap["cum_perf_fee_usd"] == 0.0


def test_h05_h12_m10_scheduler_run_once_sync_bootstrap_order_and_schema_refresh(tmp_path: Path) -> None:
    alerts: list[str] = []

    def _ok_cmd(_r: Path, _d: Path, _tg: bool) -> list[str]:
        return ["echo", "ok"]

    j_fast = JobSpec("onchain_events", "fast", "*/15 * * * *", (0, 15, 30, 45), None, 30, True, True, _ok_cmd, lambda: (True, "active"), lambda: (True, "ok"))
    j_heavy = JobSpec("settlement_study", "heavy", "34 5 * * *", (34,), (5,), 30, True, True, _ok_cmd, lambda: (True, "active"), lambda: (True, "ok"))
    j_probe = JobSpec("testnet_risk_probe", "probe", "2-59/15 * * * *", (2, 17, 32, 47), None, 30, True, True, _ok_cmd, lambda: (True, "active"), lambda: (True, "ok"))
    j_dis = JobSpec("testnet_executor", "exec", "10 */4 * * *", (10,), (0, 4), 30, False, False, _ok_cmd, lambda: (False, "disabled"), lambda: (True, "ok"))

    ran_order: list[str] = []
    sched = WorkerScheduler(
        data_dir=tmp_path,
        jobs=[j_heavy, j_fast, j_probe, j_dis],
        runner=lambda cmd, _env, _t: (ran_order.append(cmd[-1]) or 0),
        telegram_enabled=True,
        alert_sender=alerts.append,
    )
    # 1. M-10: Bootstrap seeds fast jobs (onchain_events, testnet_risk_probe) BEFORE heavy settlement_study!
    ran_boot: list[str] = []
    sched_boot = WorkerScheduler(
        data_dir=tmp_path / "boot",
        jobs=[j_heavy, j_fast, j_probe],
        runner=lambda _cmd, _env, _t: 0,
        telegram_enabled=False,
    )
    orig_run = sched_boot.run_job
    sched_boot.run_job = lambda job, force=False, **kw: (ran_boot.append(job.name) or orig_run(job, force=force, **kw))  # type: ignore[method-assign]
    sched_boot.run_bootstrap_readonly()
    assert ran_boot == ["onchain_events", "testnet_risk_probe", "settlement_study"]

    # 2. H-05: Legacy settlement_study stats.parquet without net_t_stat_clustered triggers bootstrap refresh
    ss_dir = tmp_path / "paper" / "hl_funding_settlement_study"
    ss_dir.mkdir(parents=True)
    pd.DataFrame([{"strategy": "s", "t_stat": 2.5}]).to_parquet(ss_dir / "stats.parquet", index=False)
    (ss_dir / "meta.json").write_text(json.dumps({"coins_requested": 10, "coins_collected": 10}), encoding="utf-8")
    assert sched._bootstrap_needs_refresh("settlement_study", ss_dir / "stats.parquet") is True

    # 3. H-12: `--run-once testnet_executor --force` preserves state="ok" (not clobbered back to "disabled")
    sched_once = WorkerScheduler(
        data_dir=tmp_path,
        jobs=[j_fast, j_dis],
        runner=lambda _c, _e, _t: 0,
        single_job_mode="testnet_executor",
    )
    sched_once.run_job(j_dis, force=True)
    saved = json.loads((tmp_path / "paper" / "hl_worker_status.json").read_text(encoding="utf-8"))
    dis_entry = next(j for j in saved["jobs"] if j["name"] == "testnet_executor")
    assert dis_entry["state"] == "ok"

    # 4. H-12: External `--run-once` recovery clears _alerted_failed_jobs (no phantom recovery alert 4h later)
    # and updates _last_started_dt so daemon does NOT re-fire the same scheduled slot!
    t_now = datetime(2026, 11, 28, 12, 0, 10, tzinfo=timezone.utc)
    sched._state["onchain_events"]["state"] = "failed"
    sched._state["onchain_events"]["alerted_failed"] = True
    sched._alerted_failed_jobs.add("onchain_events")
    (tmp_path / "paper" / "hl_worker_status.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "name": "onchain_events",
                        "state": "ok",
                        "runs_ok": 5,
                        "runs_failed": 0,
                        "last_started_at_utc": "2026-11-28 12:15:02 UTC",
                        "last_finished_at_utc": "2026-11-28 12:15:05 UTC",
                        "alerted_failed": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sched._last_checked_minute = datetime(2026, 11, 28, 12, 14, 0, tzinfo=timezone.utc)
    sched.publish_status(t_now + timedelta(minutes=15))
    assert "onchain_events" not in sched._alerted_failed_jobs
    due = sched.collect_due_jobs(datetime(2026, 11, 28, 12, 15, 20, tzinfo=timezone.utc))
    assert all(j.name != "onchain_events" for j, _ in due)
    sched.run_job(j_fast)
    assert alerts == []
