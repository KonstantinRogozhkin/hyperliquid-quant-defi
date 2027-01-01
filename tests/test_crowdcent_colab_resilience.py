"""Regression tests for Colab runner headless auth resolution, idle timeout, retry, and partial-batch submit."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant.apps.crowdcent import colab_runner, v3_pipeline
from hl_quant.apps.crowdcent.colab_runner import (
    ColabRuntimeConfig,
    _resolve_colab_auth_mode,
    _run_single_vm_batch,
    run_daily_multi_slot_colab,
)
from hl_quant.apps.crowdcent.config import CrowdCentConfig

pytestmark = pytest.mark.usefixtures("isolated_data_root")


def test_resolve_colab_auth_mode_prefers_adc_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_CLI_AUTH", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert _resolve_colab_auth_mode("auto") == "oauth2"
    assert _resolve_colab_auth_mode("adc") == "adc"

    adc_file = tmp_path / ".config" / "gcloud" / "application_default_credentials.json"
    adc_file.parent.mkdir(parents=True)
    adc_file.write_text("{}", encoding="utf-8")
    assert _resolve_colab_auth_mode("auto") == "adc"
    assert _resolve_colab_auth_mode("oauth2") == "oauth2"

    monkeypatch.setenv("COLAB_CLI_AUTH", "oauth2")
    assert _resolve_colab_auth_mode("auto") == "oauth2"


def test_single_vm_batch_retries_once_on_timeout_and_passes_auth_and_idle_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_CLI_AUTH", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    archive = tmp_path / "src.tar.gz"
    archive.write_bytes(b"tgz")
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    rt = ColabRuntimeConfig(
        gpu="T4",
        high_mem=True,
        colab_bin="colab",
        auth_mode="adc",
        exec_idle_timeout_s=300.0,
        exec_retries=1,
    )

    cmds: list[list[str]] = []
    exec_calls = 0

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal exec_calls
        cmds.append(list(cmd))
        assert cmd[1:3] == ["--auth", "adc"]
        if "upload" in cmd:
            assert "-s" in cmd
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "new" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        if "exec" in cmd:
            exec_calls += 1
            assert "--timeout" in cmd
            assert cmd[cmd.index("--timeout") + 1] == "300"
            if exec_calls == 1:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=300)
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        if "download" in cmd:
            dst = Path(cmd[-1])
            if dst.name.startswith(".colab_result_"):
                dst.write_text(
                    json.dumps(
                        {
                            "hardware": {"gpu": "T4"},
                            "installed_packages": [],
                            "wall_seconds": 12.0,
                            "inference_date": "2026-12-25",
                            "n_rows": 2,
                            "expected_ids": ["BTC", "ETH"],
                            "used_lightgbm": True,
                            "slots": [{"slot": 1, "preset": "v6_grandmaster", "is_experimental": False}],
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(
                    dst, index=False
                )
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "stop" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "stopped", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)

    out = _run_single_vm_batch(
        batch_idx=1,
        slots=[{"slot": 1, "preset": "v6_grandmaster", "is_experimental": False, "notes": "test"}],
        cfg=cfg,
        runtime=rt,
        colab_bin="colab",
        archive_path=archive,
        urls={"training": "u1", "inference": "u2", "meta_model": None},
    )
    assert exec_calls == 2
    assert out["attempt"] == 2
    assert out["auth_mode"] == "adc"
    stops = [c for c in cmds if "stop" in c]
    assert len(stops) == 2


def test_keyring_auth_error_fails_fast_with_adc_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = tmp_path / "src.tar.gz"
    archive.write_bytes(b"tgz")
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    calls = 0

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "Warning: Could not read the OAuth token from the OS keyring (Operation 'get_password' timed out after 30.0s).",
        )

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="gcloud auth application-default login"):
        _run_single_vm_batch(
            batch_idx=1,
            slots=[{"slot": 2, "preset": "v3_high_unique", "is_experimental": True, "notes": "t"}],
            cfg=cfg,
            runtime=ColabRuntimeConfig(colab_bin="colab", auth_mode="oauth2", exec_retries=2),
            colab_bin="colab",
            archive_path=archive,
            urls={"training": "u1", "inference": "u2", "meta_model": None},
        )
    assert calls == 1


def test_partial_batch_success_submits_completed_slots_before_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    submitted: list[int] = []

    class _FakeClient:
        def resolve_training_download_url(self, _v: str) -> str:
            return "https://example.com/train.parquet"

        def resolve_inference_download_url(self, _p: str) -> tuple[str, str]:
            return "https://example.com/inf.parquet", "current"

        def resolve_meta_model_download_url(self) -> str:
            return "https://example.com/meta.parquet"

        def list_submissions(self) -> list[dict[str, Any]]:
            return []

        def get_current_period(self) -> dict[str, Any]:
            return {"release_date": "2026-12-25T14:00:00Z"}

        def submit_predictions(
            self,
            _path: Path,
            *,
            slot: int,
            queue_next: bool,
            is_experimental: bool,
            notes: str,
        ) -> dict[str, Any]:
            submitted.append(slot)
            return {"id": 100 + slot, "slot": slot, "http_status": 201}

        def close(self) -> None:
            pass

    monkeypatch.setattr(colab_runner, "_submitted_slots_for_current_period", lambda *_a, **_k: set())
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"tgz") and dest)

    def fake_batch(*, batch_idx: int, slots: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        if batch_idx == 2:
            raise RuntimeError("batch 2 stalled")
        slot_num = int(slots[0]["slot"])
        pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
        pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(pq, index=False)
        return {
            "session_name": f"hlcc-{batch_idx}",
            "gpu_tier": "T4",
            "hardware": {"gpu": "T4"},
            "remote_wall_seconds": 10.0,
            "total_wall_seconds": 15.0,
            "inference_date": "2026-12-25",
            "n_rows": 2,
            "expected_ids": ["BTC", "ETH"],
            "used_lightgbm": True,
            "slots": [
                {
                    "slot": slot_num,
                    "preset": str(slots[0]["preset"]),
                    "is_experimental": False,
                    "notes": "ok",
                    "submission_path": str(pq),
                }
            ],
        }

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", fake_batch)

    with pytest.raises(RuntimeError, match="Submitted completed slots"):
        run_daily_multi_slot_colab(
            cfg,
            include_experimental=True,
            runtime=ColabRuntimeConfig(parallel_vms=2, colab_bin="colab"),
            cc_client=_FakeClient(),  # type: ignore[arg-type]
        )
    assert len(submitted) == 1


class _StubCrowdCentClient:
    def __init__(self, *, fail_submit: bool = False) -> None:
        self.fail_submit = fail_submit
        self.submitted: list[int] = []

    def resolve_training_download_url(self, _v: str) -> str:
        return "https://example.com/train.parquet"

    def resolve_inference_download_url(self, _p: str) -> tuple[str, str]:
        return "https://example.com/inf.parquet", "current"

    def resolve_meta_model_download_url(self) -> str:
        return "https://example.com/meta.parquet"

    def list_submissions(self) -> list[dict[str, Any]]:
        return []

    def get_current_period(self) -> dict[str, Any]:
        return {"release_date": "2026-12-26T14:00:00Z"}

    def submit_predictions(
        self,
        _path: Path,
        *,
        slot: int,
        queue_next: bool,
        is_experimental: bool,
        notes: str,
    ) -> dict[str, Any]:
        if self.fail_submit:
            raise RuntimeError("HTTP 500")
        self.submitted.append(slot)
        return {"id": 200 + slot, "slot": slot, "http_status": 201}

    def download_inference_data(self, _period: str, dest: Path) -> Path:
        dest.write_bytes(b"PAR1infPAR1")
        return dest

    def close(self) -> None:
        pass


def test_colab_total_failure_falls_back_to_local_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    client = _StubCrowdCentClient()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(colab_runner, "_submitted_slots_for_current_period", lambda *_a, **_k: set())
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"tgz") and dest)
    monkeypatch.setattr(
        colab_runner,
        "_run_single_vm_batch",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("Allocation refused")),
    )

    def fake_local(local_cfg: CrowdCentConfig, **kwargs: Any) -> dict[str, Any]:
        captured["cfg"] = local_cfg
        captured.update(kwargs)
        return {
            "skipped": False,
            "inference_source": "current",
            "inference_date": "2026-12-26",
            "n_rows": 2,
            "used_lightgbm": False,
            "submitted_slots": [{"slot": s} for s in kwargs["only_slots"]],
            "skipped_slots": [],
        }

    monkeypatch.setattr(colab_runner, "run_daily_multi_slot", fake_local)

    res = run_daily_multi_slot_colab(
        cfg,
        include_experimental=True,
        predict_only=False,
        runtime=ColabRuntimeConfig(parallel_vms=2, colab_bin="colab", fallback_local=True),
        cc_client=client,  # type: ignore[arg-type]
    )
    assert captured["only_slots"] == [1, 2, 3, 4, 5]
    assert captured["predict_only"] is False
    assert captured["cc_client"] is client
    assert res["compute_backend"] == "local_fallback"
    assert res["colab_fallback_used"] is True
    assert len(res["failed_batches"]) == 2
    assert res["vm_runs"] == []


def test_colab_partial_failure_falls_back_only_for_failed_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    client = _StubCrowdCentClient()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(colab_runner, "_submitted_slots_for_current_period", lambda *_a, **_k: set())
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"tgz") and dest)

    def fake_batch(*, batch_idx: int, slots: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        if batch_idx == 1:
            raise RuntimeError("Allocation refused")
        out_slots: list[dict[str, Any]] = []
        for sp in slots:
            slot_num = int(sp["slot"])
            pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
            pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(
                pq, index=False
            )
            out_slots.append(
                {
                    "slot": slot_num,
                    "preset": str(sp["preset"]),
                    "is_experimental": bool(sp["is_experimental"]),
                    "notes": "ok",
                    "submission_path": str(pq),
                }
            )
        return {
            "session_name": f"hlcc-{batch_idx}",
            "gpu_tier": "CPU",
            "hardware": {"gpu": None},
            "remote_wall_seconds": 10.0,
            "total_wall_seconds": 15.0,
            "inference_date": "2026-12-26",
            "n_rows": 2,
            "expected_ids": ["BTC", "ETH"],
            "used_lightgbm": True,
            "slots": out_slots,
        }

    def fake_local(_local_cfg: CrowdCentConfig, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "skipped": False,
            "used_lightgbm": False,
            "submitted_slots": [{"slot": s, "source": "local"} for s in kwargs["only_slots"]],
            "skipped_slots": [],
        }

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", fake_batch)
    monkeypatch.setattr(colab_runner, "run_daily_multi_slot", fake_local)

    res = run_daily_multi_slot_colab(
        cfg,
        force=True,
        include_experimental=True,
        runtime=ColabRuntimeConfig(parallel_vms=2, colab_bin="colab", fallback_local=True),
        cc_client=client,  # type: ignore[arg-type]
    )
    assert sorted(client.submitted) == [2, 3]
    assert captured["only_slots"] == [1, 4, 5]
    assert res["compute_backend"] == "colab+local_fallback"
    assert res["colab_fallback_used"] is True
    assert res["local_fallback_slots"] == [1, 4, 5]
    assert [int(s["slot"]) for s in res["submitted_slots"]] == [1, 2, 3, 4, 5]


def test_colab_submit_error_not_swallowed_by_local_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    client = _StubCrowdCentClient(fail_submit=True)
    local_called = False

    monkeypatch.setattr(colab_runner, "_submitted_slots_for_current_period", lambda *_a, **_k: set())
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"tgz") and dest)

    def fake_batch(*, batch_idx: int, slots: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        slot_num = int(slots[0]["slot"])
        pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
        pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(pq, index=False)
        return {
            "session_name": f"hlcc-{batch_idx}",
            "gpu_tier": "T4",
            "hardware": {"gpu": "T4"},
            "remote_wall_seconds": 10.0,
            "total_wall_seconds": 15.0,
            "inference_date": "2026-12-26",
            "n_rows": 2,
            "expected_ids": ["BTC", "ETH"],
            "used_lightgbm": True,
            "slots": [
                {
                    "slot": slot_num,
                    "preset": str(slots[0]["preset"]),
                    "is_experimental": False,
                    "notes": "ok",
                    "submission_path": str(pq),
                }
            ],
        }

    def fake_local(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal local_called
        local_called = True
        return {}

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", fake_batch)
    monkeypatch.setattr(colab_runner, "run_daily_multi_slot", fake_local)

    with pytest.raises(RuntimeError, match="HTTP 500"):
        run_daily_multi_slot_colab(
            cfg,
            include_experimental=False,
            runtime=ColabRuntimeConfig(parallel_vms=1, colab_bin="colab", fallback_local=True),
            cc_client=client,  # type: ignore[arg-type]
        )
    assert local_called is False


def test_cli_submit_daily_colab_fallback_local_default_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_crowdcent_ranking.py"
    spec = importlib.util.spec_from_file_location("run_hl_crowdcent_ranking_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    captured_runtimes: list[ColabRuntimeConfig] = []

    monkeypatch.setattr(mod, "_bootstrap_env", lambda _c=None: CrowdCentConfig(cache_dir=tmp_path / "cache"))

    def fake_colab(_cfg: CrowdCentConfig, **kwargs: Any) -> dict[str, Any]:
        captured_runtimes.append(kwargs["runtime"])
        return {"skipped": False, "compute_backend": "colab"}

    monkeypatch.setattr(mod, "run_daily_multi_slot_colab", fake_colab)
    runner = CliRunner()

    res_default = runner.invoke(mod.app, ["submit-daily-colab"])
    assert res_default.exit_code == 0, res_default.output
    assert captured_runtimes[-1].fallback_local is True

    res_disabled = runner.invoke(mod.app, ["submit-daily-colab", "--no-fallback-local"])
    assert res_disabled.exit_code == 0, res_disabled.output
    assert captured_runtimes[-1].fallback_local is False


def test_run_daily_multi_slot_filters_only_slots_and_respects_predict_only(
    tmp_path: Path,
    isolated_data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    train_pq = cache_dir / "training_data_3.0.parquet"
    inf_pq = cache_dir / "inference_current.parquet"
    meta_pq = cache_dir / "meta_model.parquet"
    train_pq.write_bytes(b"PAR1trainPAR1")
    inf_pq.write_bytes(b"PAR1infPAR1")
    meta_pq.write_bytes(b"PAR1metaPAR1")

    client = _StubCrowdCentClient()
    captured_specs: list[dict[str, Any]] = []

    monkeypatch.setattr(v3_pipeline, "_is_cache_fresh", lambda _p: True)

    def fake_download_inf(_period: str, dest: Path) -> Path:
        dest.write_bytes(b"PAR1infPAR1")
        return dest

    monkeypatch.setattr(client, "download_inference_data", fake_download_inf)

    def fake_train(_cfg: CrowdCentConfig, pending_specs: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        captured_specs.extend(pending_specs)
        return {
            "inference_date": "2026-12-26",
            "n_rows": 2,
            "used_lightgbm": False,
            "macro_refresh_status": {},
            "funding_cut_off_coins": 0,
            "skipped_slots": [],
            "slots": [
                {
                    "slot": int(sp["slot"]),
                    "preset": str(sp["preset"]),
                    "is_experimental": bool(sp["is_experimental"]),
                    "notes": "dry run",
                    "submission_path": str(cache_dir / f"submission_slot{int(sp['slot'])}.parquet"),
                }
                for sp in pending_specs
            ],
        }

    monkeypatch.setattr(v3_pipeline, "train_and_predict_slot_specs", fake_train)

    cfg = CrowdCentConfig(cache_dir=cache_dir, hypercore_cache_dir=cache_dir / "hc")
    res = v3_pipeline.run_daily_multi_slot(
        cfg,
        include_experimental=True,
        predict_only=True,
        only_slots={1},
        cc_client=client,  # type: ignore[arg-type]
    )
    assert [int(sp["slot"]) for sp in captured_specs] == [1]
    assert client.submitted == []
    assert res["predict_only"] is True
    assert [int(s["slot"]) for s in res["submitted_slots"]] == [1]
    assert "receipt" not in res["submitted_slots"][0]
    assert (isolated_data_root / "hl_crowdcent" / "meta_model.parquet").read_bytes() == meta_pq.read_bytes()


def test_gpu_batch_never_falls_back_to_colab_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ColabRuntimeConfig().gpu_fallbacks == ("T4", "L4")

    archive = tmp_path / "src.tar.gz"
    archive.write_bytes(b"tgz")
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    new_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "new" in cmd:
            new_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, "", "Allocation refused")

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="Failed to provision Colab VM"):
        _run_single_vm_batch(
            batch_idx=1,
            slots=[{"slot": 1, "preset": "v6_grandmaster", "is_experimental": False, "notes": "gpu"}],
            cfg=cfg,
            runtime=ColabRuntimeConfig(colab_bin="colab", auth_mode="adc", exec_retries=0),
            colab_bin="colab",
            archive_path=archive,
            urls={"training": "u1", "inference": "u2", "meta_model": None},
        )
    assert len(new_cmds) == 2
    assert all("--gpu" in cmd for cmd in new_cmds)
    assert [cmd[cmd.index("--gpu") + 1] for cmd in new_cmds] == ["T4", "L4"]

    new_cmds.clear()
    with pytest.raises(RuntimeError, match="Failed to provision Colab VM"):
        _run_single_vm_batch(
            batch_idx=2,
            slots=[{"slot": 2, "preset": "v3_high_unique", "is_experimental": True, "notes": "cpu"}],
            cfg=cfg,
            runtime=ColabRuntimeConfig(colab_bin="colab", auth_mode="adc", exec_retries=0),
            colab_bin="colab",
            archive_path=archive,
            urls={"training": "u1", "inference": "u2", "meta_model": None},
        )
    assert len(new_cmds) == 1
    assert "--gpu" not in new_cmds[0]


def test_colab_defers_experimental_batch_until_primary_submitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    cfg = CrowdCentConfig(cache_dir=tmp_path / "cache")
    cfg.cache_dir.mkdir(parents=True)
    client = _StubCrowdCentClient()

    monkeypatch.setattr(colab_runner, "_submitted_slots_for_current_period", lambda *_a, **_k: set())
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"tgz") and dest)

    def fake_batch(*, batch_idx: int, slots: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        # Make experimental batch 2 finish BEFORE primary batch 1.
        if batch_idx == 1:
            time.sleep(0.15)
        out_slots: list[dict[str, Any]] = []
        for sp in slots:
            slot_num = int(sp["slot"])
            pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
            pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(
                pq, index=False
            )
            out_slots.append(
                {
                    "slot": slot_num,
                    "preset": str(sp["preset"]),
                    "is_experimental": bool(sp["is_experimental"]),
                    "notes": "ok",
                    "submission_path": str(pq),
                }
            )
        return {
            "session_name": f"hlcc-{batch_idx}",
            "gpu_tier": "T4" if batch_idx == 1 else "CPU",
            "hardware": {"gpu": "T4" if batch_idx == 1 else None},
            "remote_wall_seconds": 10.0,
            "total_wall_seconds": 15.0,
            "inference_date": "2026-12-28",
            "n_rows": 2,
            "expected_ids": ["BTC", "ETH"],
            "used_lightgbm": True,
            "slots": out_slots,
        }

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", fake_batch)

    res = run_daily_multi_slot_colab(
        cfg,
        include_experimental=True,
        runtime=ColabRuntimeConfig(parallel_vms=2, colab_bin="colab", fallback_local=False),
        cc_client=client,  # type: ignore[arg-type]
    )
    assert res["skipped"] is False
    # Slot 1 MUST be submitted strictly before experimental Slots 2 and 3.
    assert client.submitted[0] == 1
    assert set(client.submitted) == {1, 2, 3, 4, 5}


def test_slot5_spec_and_hypercore_tail_only_refresh(tmp_path: Path) -> None:
    import httpx
    from hl_quant.apps.crowdcent.features import MS_PER_HOUR, fetch_hypercore_candles_1h

    specs = {int(s["slot"]): s for s in colab_runner.build_daily_slot_specs(CrowdCentConfig(), include_experimental=True)}
    assert specs[1]["preset"] == "v6_grandmaster"
    assert specs[1]["is_experimental"] is False
    assert specs[1]["neutralization"] == 0.30
    assert specs[1]["hl_weight"] == 0.30
    assert specs[5]["preset"] == "v5_champion"
    assert specs[5]["neutralization"] == 0.25
    assert specs[5]["hl_weight"] == 0.25
    assert (specs[1]["neutralization"], specs[1]["hl_weight"]) != (specs[5]["neutralization"], specs[5]["hl_weight"])

    cache_dir = tmp_path / "hc"
    (cache_dir / "candles").mkdir(parents=True)
    # Seed a cached coin whose min_ts is much newer than start_ms (simulates newly listed coin).
    end_ms = 1_798_500_000_000
    start_ms = end_ms - 180 * 24 * MS_PER_HOUR
    cached_min = end_ms - 30 * 24 * MS_PER_HOUR
    cached_max = end_ms - 10 * MS_PER_HOUR
    pd.DataFrame(
        {
            "open_ms": [cached_min, cached_max],
            "close_ms": [cached_min + MS_PER_HOUR - 1, cached_max + MS_PER_HOUR - 1],
            "open": [10.0, 11.0],
            "high": [10.5, 11.5],
            "low": [9.5, 10.5],
            "close": [10.2, 11.2],
            "volume": [100.0, 200.0],
        }
    ).to_parquet(cache_dir / "candles" / "NEWCOIN.parquet", index=False)

    seen_starts: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_starts.append(int(body["req"]["startTime"]))
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        fetch_hypercore_candles_1h(
            http,
            "NEWCOIN",
            start_ms,
            end_ms,
            cache_dir=cache_dir,
            tail_only=True,
        )
    assert seen_starts == [cached_max - 6 * MS_PER_HOUR]


def test_hypercore_tail_only_funding_allows_stale_catchup_and_marks_exhausted(tmp_path: Path) -> None:
    import httpx
    from hl_quant.apps.crowdcent.features import MS_PER_HOUR, fetch_hypercore_funding_1h

    cache_dir = tmp_path / "hc"
    (cache_dir / "funding").mkdir(parents=True)
    end_ms = 1_798_500_000_000
    start_ms = end_ms - 180 * 24 * MS_PER_HOUR
    stale_max = end_ms - 60 * 24 * MS_PER_HOUR  # > 41 days stale (needs >= 3 pages of 500h)
    pd.DataFrame({"ts_ms": [stale_max], "funding_rate": [0.0001]}).to_parquet(
        cache_dir / "funding" / "STALE.parquet", index=False
    )

    pages_seen = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal pages_seen
        pages_seen += 1
        body = json.loads(req.content.decode("utf-8"))
        st = int(body["startTime"])
        rows = [{"time": st + i * MS_PER_HOUR, "fundingRate": "0.0001"} for i in range(500)]
        return httpx.Response(200, json=rows)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        out = fetch_hypercore_funding_1h(
            http,
            "STALE",
            start_ms,
            end_ms,
            cache_dir=cache_dir,
            max_pages=2,
            tail_only=True,
        )
    assert pages_seen == 2
    assert out.attrs.get("incomplete") is True

    pages_seen = 0

    def handler_catchup(req: httpx.Request) -> httpx.Response:
        nonlocal pages_seen
        pages_seen += 1
        body = json.loads(req.content.decode("utf-8"))
        st = int(body["startTime"])
        if pages_seen < 3:
            return httpx.Response(
                200, json=[{"time": st + i * MS_PER_HOUR, "fundingRate": "0.0001"} for i in range(500)]
            )
        return httpx.Response(200, json=[{"time": end_ms - MS_PER_HOUR, "fundingRate": "0.0002"}])

    with httpx.Client(transport=httpx.MockTransport(handler_catchup)) as http:
        out2 = fetch_hypercore_funding_1h(
            http,
            "STALE",
            start_ms,
            end_ms,
            cache_dir=cache_dir,
            max_pages=16,
            tail_only=True,
        )
    assert pages_seen == 3
    assert out2.attrs.get("incomplete") is False


def test_colab_mirrors_slot5_immediately_when_batch2_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirrored_slots: list[list[int]] = []

    def fake_mirror(
        cache_dir: Path,
        data_root: Path | None = None,
        *,
        slot_entries: list[dict[str, Any]] | None = None,
        inference_date: str | None = None,
    ) -> dict[str, str]:
        mirrored_slots.append([int(e["slot"]) for e in (slot_entries or [])])
        return {}

    class _Client:
        def resolve_training_download_url(self, version: str) -> str:
            return "https://s3.example.com/train.parquet"

        def resolve_inference_download_url(self, release_date: str = "current") -> tuple[str, str]:
            return "https://s3.example.com/inf.parquet", "current"

        def resolve_meta_model_download_url(self) -> str:
            return "https://s3.example.com/meta.parquet"

        def list_submissions(self) -> list[dict[str, Any]]:
            return []

        def submit_predictions(
            self,
            path: Path,
            *,
            slot: int,
            queue_next: bool,
            is_experimental: bool,
            notes: str,
        ) -> dict[str, Any]:
            return {"slot": slot, "submitted_at": "2026-12-30T10:00:00Z", "inference_data_release_date": "2026-12-30"}

        def close(self) -> None:
            pass

    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc")
    cfg.cache_dir.mkdir(parents=True)
    monkeypatch.setattr(colab_runner, "_resolve_colab_bin", lambda _b: "colab")
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, p: p.write_bytes(b"tar"))
    monkeypatch.setattr(colab_runner, "mirror_crowdcent_forward_paper_feed", fake_mirror)

    def fake_batch(
        *,
        batch_idx: int,
        slots: list[dict[str, Any]],
        cfg: CrowdCentConfig,
        runtime: ColabRuntimeConfig,
        colab_bin: str,
        archive_path: Path,
        urls: dict[str, str | None],
    ) -> dict[str, Any]:
        if batch_idx == 2:
            raise RuntimeError("Batch 2 VM died")
        out_slots: list[dict[str, Any]] = []
        for sp in slots:
            slot_num = int(sp["slot"])
            pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
            pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(
                pq, index=False
            )
            out_slots.append(
                {
                    "slot": slot_num,
                    "preset": str(sp["preset"]),
                    "is_experimental": bool(sp["is_experimental"]),
                    "notes": "ok",
                    "submission_path": str(pq),
                }
            )
        return {
            "session_name": f"hlcc-{batch_idx}",
            "gpu_tier": "T4",
            "hardware": {"gpu": "T4"},
            "remote_wall_seconds": 5.0,
            "total_wall_seconds": 8.0,
            "inference_date": "2026-12-30",
            "n_rows": 2,
            "expected_ids": ["BTC", "ETH"],
            "used_lightgbm": True,
            "slots": out_slots,
        }

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", fake_batch)

    with pytest.raises(RuntimeError, match="Batch 2 VM died"):
        run_daily_multi_slot_colab(
            cfg,
            include_experimental=True,
            runtime=ColabRuntimeConfig(parallel_vms=2, colab_bin="colab", fallback_local=False),
            cc_client=_Client(),  # type: ignore[arg-type]
        )
    assert mirrored_slots == [[5]]


def test_v3_pipeline_records_zero_hl_features_when_hl_weight_is_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from hl_quant.apps.crowdcent import v3_pipeline

    dates = [pd.Timestamp("2026-01-01")] * 3 + [pd.Timestamp("2026-01-02")] * 3
    ids = ["BTC", "ETH", "SOL", "BTC", "ETH", "SOL"]
    train_df = pd.DataFrame(
        {
            "id": ids,
            "date": dates,
            "feature_0_lag0": [0.1, 0.5, 0.9, 0.2, 0.4, 0.8],
            "feature_1_lag0": [0.9, 0.5, 0.1, 0.8, 0.6, 0.2],
            "target_10d": [0.2, 0.5, 0.8, 0.3, 0.5, 0.7],
            "target_30d": [0.1, 0.5, 0.9, 0.2, 0.6, 0.8],
        }
    )
    inf_df = pd.DataFrame(
        {
            "id": ["BTC", "ETH", "SOL"],
            "date": [pd.Timestamp("2026-01-03")] * 3,
            "feature_0_lag0": [0.2, 0.5, 0.8],
            "feature_1_lag0": [0.8, 0.5, 0.2],
        }
    )
    train_path = tmp_path / "train.parquet"
    inf_path = tmp_path / "inf.parquet"
    train_df.to_parquet(train_path, index=False)
    inf_df.to_parquet(inf_path, index=False)

    monkeypatch.setattr(v3_pipeline, "refresh_macro_caches", lambda: {})
    monkeypatch.setattr(
        v3_pipeline,
        "_fit_hl_live_preds",
        lambda *_a, **_kw: ({"10d": np.array([0.9, 0.1, 0.0]), "30d": np.array([0.9, 0.1, 0.0])}, 18),
    )
    monkeypatch.setattr(
        v3_pipeline,
        "fit_predict_track_a_v4",
        lambda *_a, **_kw: {
            "pred_10d": np.array([0.2, 0.5, 0.8]),
            "pred_30d": np.array([0.3, 0.5, 0.7]),
            "lgb_rank_10d": np.array([0.2, 0.5, 0.8]),
            "lgb_rank_30d": np.array([0.3, 0.5, 0.7]),
            "v2_10d": np.array([0.2, 0.5, 0.8]),
            "v2_30d": np.array([0.3, 0.5, 0.7]),
            "used_lightgbm": False,
        },
    )
    monkeypatch.setattr(
        v3_pipeline,
        "fit_predict_macro_blend",
        lambda *_a, **_kw: ({"10d": np.array([0.2, 0.5, 0.8]), "30d": np.array([0.3, 0.5, 0.7])}, 0),
    )
    monkeypatch.setattr(v3_pipeline, "fit_predict_xgb_ndcg", lambda *_a, **_kw: {"used_xgboost": False, "device": "none"})
    monkeypatch.setattr(v3_pipeline, "fit_predict_neural_set_and_tabm", lambda *_a, **_kw: {"used_torch": False, "device": "none"})
    monkeypatch.setattr(v3_pipeline, "fit_predict_uncrowded_drop", lambda *_a, **_kw: {"used_uncrowded": False})
    monkeypatch.setattr(
        v3_pipeline,
        "fit_predict_crypto_regime",
        lambda *_a, **_kw: {"n_crypto_cols": 0, "10d": np.array([0.2, 0.5, 0.8]), "30d": np.array([0.3, 0.5, 0.7])},
    )

    slot_specs = [
        {"slot": 1, "preset": "v4_champion", "is_experimental": False, "neutralization": 0.0, "cross_horizon": 0.0, "hl_weight": 0.30, "notes": "with hl"},
        {"slot": 4, "preset": "v4_champion", "is_experimental": True, "neutralization": 0.0, "cross_horizon": 0.0, "hl_weight": 0.0, "notes": "no hl"},
    ]
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", slot=1)
    cfg.cache_dir.mkdir(parents=True)
    res = v3_pipeline.train_and_predict_slot_specs(cfg, slot_specs, train_path=train_path, meta_path=None, inf_path=inf_path)
    by_slot = {int(s["slot"]): s for s in res["slots"]}
    assert by_slot[1]["n_hl_features"] == 18
    assert by_slot[4]["n_hl_features"] == 0
