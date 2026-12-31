"""The fund's portfolios tick in their own job, on the snapshot the live fund's tick publishes."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios import load_portfolio_specs
from hl_quant.autopilot.portfolios.runner import (
    TICK_SNAPSHOT_MAX_AGE_MS,
    read_tick_snapshot,
    write_tick_snapshot,
)
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.portfolios.worker import URGENT_PORTFOLIO_MIN_INTERVAL_S, tick_urgent_portfolios
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.scheduler import RUN_TRIGGER_CHAINED, RUN_TRIGGER_RISK_WATCH, WorkerScheduler, build_job_specs
from tests.live_fund import live_fund_config

ROOT = Path(__file__).resolve().parents[1]
REPO_CONFIG = ROOT / "config"
DAY_MS = 86_400_000
T0 = 20500 * DAY_MS + 3_600_000
MARKET = {
    "closes": {c: [100.0 + i for i in range(60)] for c in ("BTC", "ETH", "SOL")},
    "mids": {"BTC": 160.0, "ETH": 160.0, "SOL": 160.0},
    "funding": {"BTC": 0.0001, "ETH": 0.0001, "SOL": 0.0001},
}


def _load_script():
    path = ROOT / "scripts" / "analytics" / "run_hl_fund_portfolios_tick.py"
    spec = importlib.util.spec_from_file_location("run_hl_fund_portfolios_tick", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed(root: Path) -> None:
    write_json_atomic(
        root / "hl_cex_dex_paper/state.json",
        {"equity_usd": 100000, "cum_costs_usd": 40, "positions": {"BTC": {"hl_notional_usd": 30000, "cex_notional_usd": 30000, "hl_sign": -1}}},
    )


def _specs(tmp_path: Path) -> list:
    folder = tmp_path / "config" / "portfolios"
    folder.mkdir(parents=True)
    for name in ("autopilot", "evidence", "max_sharpe"):
        (folder / f"{name}.yaml").write_bytes((REPO_CONFIG / "portfolios" / f"{name}.yaml").read_bytes())
    return load_portfolio_specs(tmp_path / "config")


def test_snapshot_round_trips_the_fund_config_and_expires(tmp_path: Path) -> None:
    cfg = AutopilotConfig(starting_capital_usd=123_456.0, fixed_sleeve_caps=(("cex_dex_paper", 0.2),))
    write_tick_snapshot(tmp_path, ts_ms=T0, market=MARKET, cfg=cfg)
    got = read_tick_snapshot(tmp_path, now_ms=T0 + 60_000)
    assert got is not None
    ts, market, cfg2 = got
    assert ts == T0 and market["closes"]["BTC"][:2] == [100.0, 101.0] and cfg2 == cfg
    assert read_tick_snapshot(tmp_path, now_ms=T0 + TICK_SNAPSHOT_MAX_AGE_MS + 1) is None
    write_json_atomic(portfolio_store(tmp_path).tick_snapshot, {"version": 99, "ts_ms": T0})
    assert read_tick_snapshot(tmp_path, now_ms=T0) is None


def test_job_ticks_every_portfolio_on_the_snapshot_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "paper"
    _seed(root)
    cfg = live_fund_config()
    specs = _specs(tmp_path)
    mod = _load_script()
    monkeypatch.setattr(mod, "load_portfolio_specs", lambda _root: specs)
    monkeypatch.setattr(mod.time, "time", lambda: (T0 + 120_000) / 1000)
    runner = CliRunner()
    # Before the fund ever ticked there is nothing to tick the portfolios on.
    out = runner.invoke(mod.app, ["--data-root", str(root)])
    assert out.exit_code == 0 and json.loads(out.stdout)["status"] == "no_snapshot"

    market = {k: dict(v) for k, v in MARKET.items()}
    res = run_autopilot_tick(data_root=root, cfg=cfg, now_ms=T0, risk_policy=primary_policy(REPO_CONFIG), market_snapshot=market)
    write_tick_snapshot(root, ts_ms=res["state"]["last_tick_ms"], market=market, cfg=cfg)
    fund_ticks = len(pd.read_parquet(portfolio_store(root).ticks))
    for _ in range(2):  # the chained run and the :55 catch-up of the same hour
        out = runner.invoke(mod.app, ["--data-root", str(root)])
        assert out.exit_code == 0, out.stdout
        assert json.loads(out.stdout)["status"] == "ok"
    for pid in ("evidence", "max_sharpe"):
        store = portfolio_store(root, pid)
        assert len(pd.read_parquet(store.ticks)) == 1  # the second run was a no-op
        assert (store.read_state() or {})["last_tick_ms"] == T0
    # The job never writes the live fund's ledger.
    assert len(pd.read_parquet(portfolio_store(root).ticks)) == fund_ticks
    # --live without --only is refused.
    assert runner.invoke(mod.app, ["--data-root", str(root), "--live"]).exit_code != 0


def _scheduler(tmp_path: Path, calls: list[list[str]], *, alloc_rc: int = 0) -> WorkerScheduler:
    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        calls.append(list(cmd))
        return alloc_rc if "run_hl_autopilot_tick.py" in cmd[1] else 0

    specs = {j.name: j for j in build_job_specs()}
    # No retries: a failed allocator run would otherwise back off and retry for seconds.
    jobs = [replace(specs["autopilot_allocator"], retries=0), specs["fund_portfolios"]]
    return WorkerScheduler(data_dir=tmp_path, jobs=jobs, runner=runner, telegram_enabled=False, dependency_wait_s={})


def _wait_for(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_a_successful_fund_tick_chains_the_portfolio_job(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    worker = _scheduler(tmp_path, calls)
    allocator = next(j for j in worker.jobs if j.name == "autopilot_allocator")
    assert worker.run_job(allocator, quiet=True) == 0
    assert _wait_for(lambda: any("run_hl_fund_portfolios_tick.py" in c[1] for c in calls))
    assert _wait_for(lambda: worker._state["fund_portfolios"].get("last_trigger") == RUN_TRIGGER_CHAINED)
    fund_cmd = next(c for c in calls if "run_hl_fund_portfolios_tick.py" in c[1])
    assert "--live" not in fund_cmd


def test_a_failed_fund_tick_does_not_chain(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    worker = _scheduler(tmp_path, calls, alloc_rc=1)
    allocator = next(j for j in worker.jobs if j.name == "autopilot_allocator")
    worker.run_job(allocator, quiet=True)
    time.sleep(0.3)
    assert not any("run_hl_fund_portfolios_tick.py" in c[1] for c in calls)


def test_an_urgent_virtual_portfolio_ticks_alone_and_rate_limited(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    worker = _scheduler(tmp_path, calls)
    triggers: list[str] = []
    real = worker.run_job

    def record(job, **kwargs):
        triggers.append(kwargs.get("trigger", ""))
        return real(job, **kwargs)

    worker.run_job = record  # type: ignore[method-assign]
    now = int(time.time() * 1000)
    tick_urgent_portfolios(worker, ["evidence"], now)
    tick_urgent_portfolios(worker, ["evidence"], now + 60_000)  # within the interval: skipped
    live = [c for c in calls if "run_hl_fund_portfolios_tick.py" in c[1]]
    assert len(live) == 1 and live[0][-3:] == ["--only", "evidence", "--live"]
    assert triggers == [RUN_TRIGGER_RISK_WATCH]
    tick_urgent_portfolios(worker, ["evidence"], now + int(URGENT_PORTFOLIO_MIN_INTERVAL_S * 1000) + 1)
    assert len([c for c in calls if "run_hl_fund_portfolios_tick.py" in c[1]]) == 2
    # The live fund's allocator is never started by a virtual portfolio.
    assert not any("run_hl_autopilot_tick.py" in c[1] for c in calls)
    assert threading.active_count() >= 1
