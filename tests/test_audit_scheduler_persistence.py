"""Focused regression tests for scheduler, CrowdCent, UW feed, SLA, borrow, and persistence fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.models import GrandmasterEnsemble
from hl_quant.apps.crowdcent import pipeline as cc_pipeline
from hl_quant.apps.crowdcent import v3_pipeline as cc_v3
from hl_quant.apps.inprocess_worker import InProcessLoopRunner
from hl_quant.cex_perp_public import _save_mexc_disk_cycle_cache
from hl_quant.cross_usdc_micro_execution import BinanceClient, BybitClient
from hl_quant.data import borrow_rates_public as brp
from hl_quant.data import uw_feed
from hl_quant.diagnostics import health_sla
from hl_quant.hl_onchain_event_alpha import _append_parquet
from hl_quant.scheduling import commands as sched_commands
from hl_quant.scheduling.runner import WorkerScheduler
from hl_quant.scheduling.specs import JobSpec


# ---------------------------------------------------------------------------
# 1. scheduling/commands.py path & CLI flag fixes
# ---------------------------------------------------------------------------


def test_hlp_flow_liq_paper_cmd_uses_paper_paths(tmp_path: Path) -> None:
    builders = sched_commands.job_command_builders(sys.executable, {})
    data_dir = tmp_path / "data"
    cmd = builders._hlp_flow_liq_paper_cmd(tmp_path, data_dir, False)
    assert cmd[cmd.index("--onchain-path") + 1] == str(data_dir / "paper/hl_onchain_events/latest_snapshot.json")
    assert cmd[cmd.index("--hlp-hedge-path") + 1] == str(data_dir / "paper/hl_hlp_hedge/snapshot.json")


def test_crowdcent_daily_cmd_passes_persistent_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HL_CROWDCENT_SLOT", "1")
    data_dir = tmp_path / "data"
    cmd = sched_commands._crowdcent_ranking_daily_cmd(tmp_path, data_dir, False)
    idx = cmd.index("--cache-dir")
    assert cmd[idx + 1] == str(data_dir / "paper" / "hl_crowdcent")
    assert "--include-experimental" in cmd

    monkeypatch.setenv("HL_CROWDCENT_SLOT", "2")
    cmd2 = sched_commands._crowdcent_ranking_daily_cmd(tmp_path, data_dir, False)
    assert cmd2[cmd2.index("--cache-dir") + 1] == str(data_dir / "paper" / "hl_crowdcent")
    assert "--primary-only" in cmd2


# ---------------------------------------------------------------------------
# 2. CrowdCent fixes
# ---------------------------------------------------------------------------


def test_crowdcent_config_env_defaults_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HL_DATA_DIR", raising=False)
    monkeypatch.delenv("HL_DATA_ROOT", raising=False)
    monkeypatch.delenv("HL_CROWDCENT_SLOT", raising=False)
    cfg_default = CrowdCentConfig()
    assert cfg_default.cache_dir == Path(".neira/research-cache/crowdcent")
    assert cfg_default.hypercore_cache_dir == Path(".neira/research-cache/crowdcent/hypercore")
    assert cfg_default.slot == 1

    monkeypatch.setenv("HL_DATA_ROOT", str(tmp_path / "root_paper"))
    cfg_root = CrowdCentConfig()
    assert cfg_root.cache_dir == tmp_path / "root_paper" / "hl_crowdcent"
    assert cfg_root.hypercore_cache_dir == tmp_path / "root_paper" / "hl_crowdcent" / "hypercore"

    monkeypatch.setenv("HL_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setenv("HL_CROWDCENT_SLOT", "3")
    cfg_dir = CrowdCentConfig()
    assert cfg_dir.cache_dir == tmp_path / "app_data" / "paper" / "hl_crowdcent"
    assert cfg_dir.hypercore_cache_dir == tmp_path / "app_data" / "paper" / "hl_crowdcent" / "hypercore"
    assert cfg_dir.slot == 3


def test_crowdcent_cache_ttl_refresh_and_slot_honored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    rows = []
    for d in dates:
        for coin in ("BTC", "ETH", "SOL", "ARB", "SUI", "AVAX"):
            rows.append(
                {
                    "id": coin,
                    "date": d,
                    "feature_0_lag0": float(rng.uniform()),
                    "feature_1_lag0": float(rng.uniform()),
                    "target_10d": float(rng.uniform()),
                    "target_30d": float(rng.uniform()),
                }
            )
    train_df = pd.DataFrame(rows)
    inf_df = train_df[train_df["date"] == dates[-1]].drop(columns=["target_10d", "target_30d"]).copy()

    cache_dir = tmp_path / "cc_cache"
    cache_dir.mkdir(parents=True)
    stale_train = cache_dir / "training_data_3.0.parquet"
    train_df.to_parquet(stale_train, index=False)
    old_mtime = time.time() - (25 * 3600)
    os.utime(stale_train, (old_mtime, old_mtime))

    inf_path = cache_dir / "inference_current.parquet"
    inf_df.to_parquet(inf_path, index=False)

    downloads: list[str] = []
    submitted: list[dict[str, Any]] = []

    class FakeClient:
        def list_submissions(self) -> list[dict[str, Any]]:
            return []

        def download_training_dataset(self, version: str, dest: Path) -> Path:
            downloads.append(version)
            train_df.to_parquet(dest, index=False)
            return dest

        def download_inference_data(self, period: str, dest: Path) -> Path:
            inf_df.to_parquet(dest, index=False)
            return dest

        def submit_predictions(self, path: Path, **kwargs: Any) -> dict[str, Any]:
            submitted.append({"path": path, **kwargs})
            return {"status": "pending", "slot": kwargs.get("slot")}  # what CrowdCent answers in time; "queued" is a late one

        def close(self) -> None:
            pass

    from hl_quant.apps.crowdcent import v6_grandmaster as cc_v6

    monkeypatch.setattr(cc_v3, "_fit_hl_live_preds", lambda *a, **kw: (None, 0))
    monkeypatch.setattr(cc_v3, "refresh_macro_caches", lambda **kw: {})
    monkeypatch.setattr(cc_v6, "build_crypto_regime_panel", lambda *a, **kw: (pd.DataFrame(), []))
    cfg = CrowdCentConfig(cache_dir=cache_dir, hypercore_cache_dir=cache_dir / "hc", slot=3)
    res = cc_v3.run_daily_multi_slot(cfg, include_experimental=False, cc_client=FakeClient())  # type: ignore[arg-type]

    assert downloads == ["3.0"], "stale training_data_3.0.parquet (>24h) must be refreshed"
    assert len(submitted) == 1
    assert submitted[0]["slot"] == 3
    assert submitted[0]["is_experimental"] is False
    assert (cache_dir / "submission_slot3.parquet").is_file()
    assert (cache_dir / "submission_latest.parquet").is_file()
    assert json.loads((cache_dir / "last_submission.json").read_text(encoding="utf-8"))["slot"] == 3
    assert res["submitted_slots"][0]["slot"] == 3


def test_crowdcent_benchmark_selects_best_hl_weight_from_purge31(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    coins = ["BTC", "ETH", "SOL", "AVAX", "SUI"]
    base_rows = [
        {"id": c, "date": d, "feature_0": 0.5, "target_10d": float(i), "target_30d": float(i)}
        for d in dates
        for i, c in enumerate(coins)
    ]
    base_df = pd.DataFrame(base_rows)
    cache_dir = tmp_path / "cc"
    cache_dir.mkdir(parents=True)
    base_df.to_parquet(cache_dir / "training_data_3.0.parquet", index=False)
    base_df.to_parquet(cache_dir / "inference_current.parquet", index=False)
    meta_df = base_df[["id", "date"]].rename(columns={"date": "release_date"}).copy()
    meta_df["pred_10d"] = np.nan
    meta_df["pred_30d"] = np.nan
    meta_df.to_parquet(cache_dir / "meta_model.parquet", index=False)

    # Synthetic OOF: purge=10 gives inflated HL signal, purge=31 gives negative/zero HL signal
    hl_p10 = base_df[["id", "date", "target_10d", "target_30d"]].copy()
    hl_p10["meta_10d"] = np.nan
    hl_p10["meta_30d"] = np.nan
    hl_p10["hl_pred_10d"] = hl_p10["target_10d"]  # leaked perfection
    hl_p10["hl_pred_30d"] = hl_p10["target_30d"]

    hl_p31 = base_df[["id", "date", "target_10d", "target_30d"]].copy()
    hl_p31["meta_10d"] = np.nan
    hl_p31["meta_30d"] = np.nan
    hl_p31["hl_pred_10d"] = -hl_p31["target_10d"]  # anti-predictive under strict purge=31
    hl_p31["hl_pred_30d"] = -hl_p31["target_30d"]

    # Mock one valid v3 fold producing flat predictions overlapping hl_p10 / hl_p31
    # so both `blends` (purge=10, inflated perfection) and `blends_purge31` (anti-predictive) run!
    fake_fold = [{"train_end": dates[20], "val_start": dates[30], "val_end": dates[59]}]

    class FlatEnsemble:
        def fit(self, *a: Any, **kw: Any) -> FlatEnsemble:
            return self

        def predict(self, x_df: pd.DataFrame) -> np.ndarray:
            # Weak positive correlation (ranks [1,5,2,4,3]) so +HL lifts and -HL lowers composite
            return np.resize(np.array([0.1, 0.9, 0.3, 0.7, 0.5], dtype=np.float64), len(x_df))

    btc_candles = pd.DataFrame(
        {"open_ms": [int(dates[0].timestamp() * 1000), int(dates[-1].timestamp() * 1000)]}
    )
    monkeypatch.setattr(cc_pipeline, "fetch_hypercore_universe_panel", lambda *a, **kw: ({"BTC": btc_candles}, {}))
    monkeypatch.setattr(cc_pipeline, "build_hypercore_feature_panel", lambda *a, **kw: base_df[["id", "date"]].assign(nfrc=0.1))
    monkeypatch.setattr(cc_pipeline, "compute_forward_rank_targets_from_candles", lambda *a, **kw: base_df[["id", "date", "target_10d", "target_30d"]])
    monkeypatch.setattr(cc_pipeline, "make_purged_walkforward_folds", lambda *a, **kw: fake_fold)
    monkeypatch.setattr(cc_pipeline, "_make_ensemble", lambda _cfg: FlatEnsemble())
    monkeypatch.setattr(cc_pipeline, "_walkforward_hl_predictions", lambda *a, **kw: hl_p31 if kw.get("purge_days") == 31 else hl_p10)

    class DummyClient:
        def download_training_dataset(self, *a: Any) -> None:
            raise AssertionError("fresh cache should not re-download")

        def download_meta_model(self, *a: Any) -> None:
            raise AssertionError("cached")

        def download_inference_data(self, *a: Any) -> None:
            raise AssertionError("cached")

        def close(self) -> None:
            pass

    cfg = CrowdCentConfig(cache_dir=cache_dir, hypercore_cache_dir=cache_dir / "hc")
    report = cc_pipeline.run_benchmark(cfg, cc_client=DummyClient())  # type: ignore[arg-type]
    # Leaked purge=10 blend beats baseline, strict purge=31 blend trails baseline -> best_hl_weight must be 0.0!
    v3_base = report["part_b_hypercore_uplift"]["purge31_v3_only_composite"]
    assert report["part_b_hypercore_uplift"]["blends"]["w_0.40"]["composite"] > v3_base
    assert report["part_b_hypercore_uplift"]["blends_purge31"]["w_0.40"]["composite"] < v3_base
    assert report["best_hl_weight"] == 0.0


def test_grandmaster_ensemble_sorts_dates_before_mlp_truncation() -> None:
    rng = np.random.default_rng(7)
    n = 120
    # Unsorted dates: newest dates intentionally placed at the start!
    dates = pd.Series(pd.date_range("2025-01-01", periods=n, freq="D")[::-1])
    x_df = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    # Encode chronological rank directly in target so the newest rows have the largest y values
    y = np.arange(n, 0, -1, dtype=np.float64) / float(n)

    captured: dict[str, np.ndarray] = {}

    class SpyMLP:
        def fit(self, x: np.ndarray, target: np.ndarray) -> None:
            captured["y"] = np.asarray(target, dtype=np.float64)

        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.zeros(len(x), dtype=np.float64)

    gm = GrandmasterEnsemble(include_mlp=True, hgb_max_iter=5, random_seed=0)
    gm._mlp = SpyMLP()
    gm.fit(x_df, y, dates=dates)

    # Sorted ascending by date -> y must be monotonically ascending from ~1/n to 1.0
    assert np.all(np.diff(captured["y"]) >= 0.0)
    assert captured["y"][-1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Scheduler runner exception handling & future inspection
# ---------------------------------------------------------------------------


def test_scheduler_run_job_catches_build_command_exception(tmp_path: Path) -> None:
    alerts: list[str] = []

    def _boom(_root: Path, _data: Path, _tg: bool) -> list[str]:
        raise RuntimeError("broken_command_builder_secret=topsecret")

    job = JobSpec(
        name="boom_job",
        description="test boom",
        cron_expr="* * * * *",
        minutes=(0,),
        hours=tuple(range(24)),
        timeout_s=5.0,
        readonly=True,
        bootstrap_eligible=False,
        build_command=_boom,
        is_enabled=lambda: (True, "active"),
        has_required_credentials=lambda: (True, "active"),
    )
    sched = WorkerScheduler(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        jobs=[job],
        telegram_enabled=True,
        alert_sender=alerts.append,
        runner=lambda _c, _e, _t: 0,
    )
    rc = sched.run_job(job)
    assert rc == 1
    entry = sched._state["boom_job"]
    assert entry["state"] == "failed"
    assert entry["runs_failed"] == 1
    assert "RuntimeError" in str(entry["last_error"])
    assert sched.runs_log_path.is_file()
    recs = [json.loads(ln) for ln in sched.runs_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert recs[-1]["job"] == "boom_job"
    assert recs[-1]["state"] == "failed"
    assert len(alerts) == 1


def test_scheduler_run_forever_logs_future_exception(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _dummy_cmd(_r: Path, _d: Path, _t: bool) -> list[str]:
        return [sys.executable, "-c", "pass"]

    job = JobSpec(
        name="fut_err_job",
        description="future err",
        cron_expr="* * * * *",
        minutes=tuple(range(60)),
        hours=tuple(range(24)),
        timeout_s=5.0,
        readonly=True,
        bootstrap_eligible=False,
        build_command=_dummy_cmd,
        is_enabled=lambda: (True, "active"),
        has_required_credentials=lambda: (True, "active"),
    )
    sched = WorkerScheduler(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        jobs=[job],
        telegram_enabled=False,
        inprocess_fast_jobs=False,
    )

    def _boom_queued(_job: JobSpec, _not_after: Any) -> int:
        sched._stop_event.set()
        raise RuntimeError("kaboom_future")

    sched._run_queued_job = _boom_queued  # type: ignore[method-assign]
    # Run loop until the future completes on next poll iteration by replacing _stop_event.wait
    orig_wait = sched._stop_event.wait
    calls = {"n": 0}

    def _delayed_wait(timeout: float | None = None) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(0.15)
            return False  # Force one more loop pass so completed future is inspected!
        return orig_wait(timeout=0.01)

    sched._stop_event.wait = _delayed_wait  # type: ignore[method-assign]
    sched.run_forever(bootstrap=False, poll_seconds=0.25)
    out = capsys.readouterr().out
    assert "unexpected exception in job future" in out
    assert "kaboom_future" in out


# ---------------------------------------------------------------------------
# 4. UW feed exit code & retry amplification
# ---------------------------------------------------------------------------


def test_uw_feed_cli_exits_nonzero_on_error(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_uw_feed.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import runpy, sys; from unittest.mock import patch; "
        f"sys.argv=['run_hl_uw_feed.py','--data-root','{tmp_path}']; "
        f"patch('hl_quant.data.uw_feed.run_uw_feed_sync', "
        f"return_value={{'status':'error','tickers_fetched':0,'errors_count':5,'vintage_files_written':0,'updated_at_utc':'2026-12-23'}}).start(); "
        f"runpy.run_path('{script}', run_name='__main__')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 1
    assert "uw_feed error" in proc.stdout


def test_uw_feed_disables_transport_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen_retries: list[int] = []

    def _fake_make_client(*, timeout: float = 20.0, retries: int = 0, **kw: Any) -> httpx.Client:
        seen_retries.append(retries)
        return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"data": []})))

    monkeypatch.setattr(uw_feed, "make_client", _fake_make_client)
    monkeypatch.setattr(uw_feed, "uw_api_key", lambda *_a: "dummy-key")
    uw_feed.run_uw_feed_sync(tmp_path, max_tickers=10, pace_sec=0.0)
    assert seen_retries == [0]


# ---------------------------------------------------------------------------
# 5. health_sla._JOB_ARTIFACT_KEY coverage
# ---------------------------------------------------------------------------


def test_health_sla_covers_mm_and_aux_jobs() -> None:
    from hl_quant.api import app as api_app

    expected = {
        "options_vrp_paper": "options_vrp_paper",
        "hip3_tradfi_mm_paper": "hip3_tradfi_mm_paper",
        "hip3_equity_rv_paper": "hip3_equity_rv_paper",
        "cex_dex_basis_paper": "cex_dex_basis_paper",
        "cex_dex_canary_dry": "cex_dex_canary_dry",
        "crowding_fade_paper": "crowding_fade_paper",
        "hlp_flow_liq_paper": "hlp_flow_liq_paper",
        "forward_paper_tracker": "forward_paper",
        "uw_feed_daily": "uw_feed",
        "ai_council_tick": "ai_council_tick",
    }
    for job_name, art_key in expected.items():
        assert health_sla._JOB_ARTIFACT_KEY.get(job_name) == art_key
        assert art_key in api_app.ARTIFACT_SLA_MINUTES
        if art_key != "ai_council_tick":
            assert art_key in api_app.ARTIFACT_FILES


# ---------------------------------------------------------------------------
# 6. DefiLlama HyperEVM preference, health predicate & unique temp names
# ---------------------------------------------------------------------------


def test_defillama_borrow_rates_prefers_hyperevm_and_healthy_regardless_of_order() -> None:
    pools = [
        # Huge healthy Ethereum pool encountered first
        {
            "project": "aave-v3",
            "chain": "Ethereum",
            "symbol": "USDC",
            "apyBaseBorrow": 2.0,
            "totalSupplyUsd": 500_000_000.0,
            "totalBorrowUsd": 100_000_000.0,
        },
        # Unhealthy HyperEVM pool with larger liquidity
        {
            "project": "hyperlend-pooled",
            "chain": "Hyperliquid",
            "symbol": "USDC",
            "apyBaseBorrow": 18.0,
            "totalSupplyUsd": 20_000_000.0,
            "totalBorrowUsd": 19_000_000.0,  # 95% util
        },
        # Healthy HyperEVM pool with smaller liquidity
        {
            "project": "felix-cdp",
            "chain": "HyperEVM",
            "symbol": "USDC",
            "apyBaseBorrow": 6.5,
            "totalSupplyUsd": 5_000_000.0,
            "totalBorrowUsd": 2_500_000.0,  # 50% util
        },
    ]

    for ordering in (pools, list(reversed(pools))):
        client = httpx.Client(transport=httpx.MockTransport(lambda req, data=ordering: httpx.Response(200, json={"data": data})))
        with client:
            res = brp.fetch_defillama_borrow_rates(client, now_ms=1_770_000_000_000)
        assert res["USDC"].source == "defillama:felix-cdp"
        assert res["USDC"].borrow_apr_pct == pytest.approx(6.5)


def test_disk_caches_use_unique_pid_tid_temp_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    replaced: list[tuple[Path, Path]] = []
    orig_replace = os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replaced.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    brp._write_disk_cache(
        tmp_path / "borrow.json",
        {
            "USDC": brp.BorrowReserveState(
                coin="USDC",
                borrow_apr_pct=5.0,
                supply_apr_pct=2.0,
                utilization_pct=50.0,
                available_liquidity_usd=1000.0,
                total_borrowed_usd=1000.0,
                total_supplied_usd=2000.0,
                source="hypercore",
                ts_ms=1_770_000_000_000,
            )
        },
        now_ms=1_770_000_000_000,
    )
    _save_mexc_disk_cycle_cache(
        tmp_path / "mexc.json",
        {},
        {"BTC": (8.0, 1_770_000_000_000, 0.0001, 0.0)},
        now_wall_s=1_770_000_000.0,
    )
    suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
    assert len(replaced) == 2
    assert replaced[0][0].name == f"borrow.json{suffix}"
    assert replaced[1][0].name == f"mexc.json{suffix}"


# ---------------------------------------------------------------------------
# 7. Persistence retention, permissions, and HTTP client cleanup
# ---------------------------------------------------------------------------


def test_onchain_append_parquet_enforces_retention_and_max_rows(tmp_path: Path) -> None:
    p = tmp_path / "h2.parquet"
    now_ms = 1_770_000_000_000
    old_rows = [{"ts_ms": now_ms - 40 * 86_400_000, "coin": "BTC", "val": 1}]
    new_rows = [{"ts_ms": now_ms - i * 1000, "coin": "ETH", "val": i} for i in range(10)]
    _append_parquet(p, old_rows, max_age_days=30.0, max_rows=5)
    out = _append_parquet(p, new_rows, max_age_days=30.0, max_rows=5)
    assert len(out) == 5
    assert all(out["coin"] == "ETH")


def test_binance_and_bybit_clients_close_only_owned_client() -> None:
    with BinanceClient("k", "s") as bn:
        assert not bn.client.is_closed
    assert bn.client.is_closed

    with BybitClient("k", "s") as bb:
        assert not bb.client.is_closed
    assert bb.client.is_closed

    ext = httpx.Client()
    try:
        with BinanceClient("k", "s", client=ext):
            pass
        assert not ext.is_closed
        with BybitClient("k", "s", client=ext):
            pass
        assert not ext.is_closed
    finally:
        ext.close()


def test_runs_log_rotation_sets_umask_respecting_mode(tmp_path: Path) -> None:
    old_umask = os.umask(0o022)
    os.umask(old_umask)
    expected_mode = 0o644 & ~old_umask

    # WorkerScheduler StatusMixin._append_run_record
    sched = WorkerScheduler(root_dir=tmp_path, data_dir=tmp_path / "data", jobs=[], telegram_enabled=False)
    sched.runs_log_path.parent.mkdir(parents=True, exist_ok=True)
    sched.runs_log_path.write_text(("x" * 2_000_010) + "\n", encoding="utf-8")
    sched._append_run_record({"job": "t1", "state": "ok"})
    mode_sched = stat.S_IMODE(sched.runs_log_path.stat().st_mode)
    assert mode_sched == expected_mode

    # InProcessLoopRunner._append_run_record
    runner = InProcessLoopRunner(data_dir=tmp_path / "data2", plane="fast", jobs=[])
    runner.runs_log_path.parent.mkdir(parents=True, exist_ok=True)
    runner.runs_log_path.write_text(("y" * 2_000_010) + "\n", encoding="utf-8")
    runner._append_run_record({"job": "t2", "state": "ok"})
    mode_inproc = stat.S_IMODE(runner.runs_log_path.stat().st_mode)
    assert mode_inproc == expected_mode
