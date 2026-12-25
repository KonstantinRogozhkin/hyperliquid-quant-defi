"""Regression tests for Colab runner headless auth resolution, idle timeout, retry, and partial-batch submit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.apps.crowdcent import colab_runner
from hl_quant.apps.crowdcent.colab_runner import (
    ColabRuntimeConfig,
    _resolve_colab_auth_mode,
    _run_single_vm_batch,
    run_daily_multi_slot_colab,
)
from hl_quant.apps.crowdcent.config import CrowdCentConfig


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
