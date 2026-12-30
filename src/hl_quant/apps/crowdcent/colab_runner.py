"""Parallel Google Colab GPU/High-RAM offload runner for CrowdCent daily submissions.

Security & hygiene invariants:
- ``CROWDCENT_API_KEY`` NEVER leaves the local Mac: Colab VMs receive only temporary
  presigned S3 GET URLs in ``job_spec.json``.
- Each parallel Colab VM uses an isolated ``--config <tmp_json>`` state file so concurrent
  ``colab new/exec/download/stop`` calls never race on ``~/.config/colab-cli/sessions.json``.
- Every provisioned VM is stopped in ``finally:`` so zero idle VMs leak compute units.
- Local validation (``validate_submission_df``) and CrowdCent POST submission run on the Mac.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from typing import Any
import uuid

import pandas as pd

from hl_quant.apps.crowdcent.client import CrowdCentClient
from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.pipeline import validate_submission_df
from hl_quant.apps.crowdcent.v3_pipeline import (
    _submitted_slots_for_current_period,
    build_daily_slot_specs,
    mirror_crowdcent_forward_paper_feed,
    raise_if_late,
    run_daily_multi_slot,
)
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.io import write_json_atomic

__all__ = [
    "DEFAULT_COLAB_BIN",
    "ColabRuntimeConfig",
    "partition_slots_for_colab_vms",
    "run_daily_multi_slot_colab",
]

DEFAULT_COLAB_BIN = "/Users/konstantin/.local/bin/colab"
_V4_PRESETS = frozenset({"v6_grandmaster", "v6_max_unique", "v5_champion", "v5_xgb_ndcg", "v4_champion", "v4_high_unique", "v2"})
_GPU_PRESETS = frozenset({"v6_grandmaster", "v6_max_unique", "v5_xgb_ndcg"})
_REPO_ROOT = Path(__file__).resolve().parents[4]

_REMOTE_WORKER_SOURCE = '''\
"""Self-contained Colab VM worker for CrowdCent training and prediction generation."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

CONTENT_DIR = Path("/content")
REPO_DIR = CONTENT_DIR / "repo"
WORK_DIR = CONTENT_DIR / "work"
CACHE_DIR = WORK_DIR / "cache"


def _log(msg: str) -> None:
    print(f"[colab] {msg}", flush=True)


def _probe_hardware() -> dict[str, object]:
    info: dict[str, object] = {"cpu_count": os.cpu_count() or 1, "gpu": None, "ram_gb": None}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info["ram_gb"] = round(int(parts[1]) / (1024 * 1024), 1)
                break
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info["gpu"] = proc.stdout.strip().splitlines()[0]
    return info


def _ensure_deps(extra_pkgs: list[tuple[str, str]] | None = None) -> list[str]:
    required = [
        ("httpx", "httpx"),
        ("lightgbm", "lightgbm"),
        ("pyarrow", "pyarrow"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        *(extra_pkgs or []),
    ]
    missing = [pkg for mod, pkg in required if importlib.util.find_spec(mod) is None]
    if missing:
        _log(f"Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    return missing


def _is_valid_parquet(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 8:
        return False
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, os.SEEK_END)
        tail = fh.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def _download(url: str, dest: Path, label: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hl-quant-colab-worker/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 16)
    if dest.suffix.lower() == ".parquet" and not _is_valid_parquet(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {label} is not a valid parquet file")
    tmp.replace(dest)
    _log(f"Downloaded {label}: {dest.stat().st_size / (1024 * 1024):.2f} MiB")
    return dest


def main() -> None:
    t0 = time.monotonic()
    hw = _probe_hardware()
    _log(f"Hardware: {hw}")
    stop_hb = __import__("threading").Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            _log(f"heartbeat elapsed={round(time.monotonic() - t0, 1)}s")

    hb_thread = __import__("threading").Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    try:
        spec = json.loads((CONTENT_DIR / "job_spec.json").read_text(encoding="utf-8"))
        slots = spec.get("slots", [])
        extra: list[tuple[str, str]] = []
        if any(sp.get("preset") == "v5_xgb_ndcg" for sp in slots):
            extra.append(("xgboost", "xgboost"))
        if any(sp.get("preset") in ("v6_grandmaster", "v6_max_unique") for sp in slots):
            extra.append(("torch", "torch"))
        installed = _ensure_deps(extra)

        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        archive = CONTENT_DIR / "hl_quant_src.tar.gz"
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(REPO_DIR)

        src_path = str(REPO_DIR / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        urls = spec["urls"]
        train_path = _download(urls["training"], CACHE_DIR / f"training_data_{spec['training_version']}.parquet", "training")
        inf_path = _download(urls["inference"], CACHE_DIR / "inference_current.parquet", "inference")
        meta_path: Path | None = None
        if urls.get("meta_model"):
            try:
                meta_path = _download(urls["meta_model"], CACHE_DIR / "meta_model.parquet", "meta_model")
            except Exception as exc:
                _log(f"meta_model download skipped: {type(exc).__name__}: {exc}")

        from hl_quant.apps.crowdcent.config import CrowdCentConfig
        from hl_quant.apps.crowdcent.v3_pipeline import train_and_predict_slot_specs

        cfg_params = spec["config"]
        cfg = CrowdCentConfig(
            cache_dir=CACHE_DIR,
            hypercore_cache_dir=CACHE_DIR / "hypercore",
            training_version=str(spec["training_version"]),
            slot=int(cfg_params["slot"]),
            ridge_alpha=float(cfg_params["ridge_alpha"]),
            hgb_max_iter=int(cfg_params["hgb_max_iter"]),
            hgb_max_depth=int(cfg_params["hgb_max_depth"]),
            hgb_learning_rate=float(cfg_params["hgb_learning_rate"]),
            hgb_min_samples_leaf=int(cfg_params["hgb_min_samples_leaf"]),
            ridge_weight=float(cfg_params["ridge_weight"]),
            random_seed=int(cfg_params["random_seed"]),
            recency_half_life_days=float(cfg_params["recency_half_life_days"]),
            ndcg_tail_power=float(cfg_params["ndcg_tail_power"]),
            neutralization_components=int(cfg_params["neutralization_components"]),
            cross_horizon_blend=float(cfg_params["cross_horizon_blend"]),
            queue_next=bool(cfg_params["queue_next"]),
        )

        out = train_and_predict_slot_specs(
            cfg,
            list(spec["slots"]),
            train_path=train_path,
            meta_path=meta_path,
            inf_path=inf_path,
            n_jobs=-1,
            progress=_log,
        )
        out["hardware"] = hw
        out["installed_packages"] = installed
        out["wall_seconds"] = round(time.monotonic() - t0, 2)
        result_path = WORK_DIR / "worker_result.json"
        result_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        _log(f"Finished batch in {out['wall_seconds']}s (used_lightgbm={out['used_lightgbm']})")
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
'''


_ADC_LOGIN_HINT = (
    "Headless macOS Keychain cannot be unlocked under launchd. Run once in Terminal to switch to ADC: "
    "gcloud auth application-default login "
    "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
    "https://www.googleapis.com/auth/userinfo.email,"
    "https://www.googleapis.com/auth/colaboratory"
)


@dataclass(frozen=True)
class ColabRuntimeConfig:
    """Configuration for offloading CrowdCent training to Google Colab VMs."""

    gpu: str = "T4"
    high_mem: bool = True
    parallel_vms: int = 2
    colab_bin: str | None = None
    auth_mode: str = "auto"
    provision_timeout_s: float = 60.0
    exec_idle_timeout_s: float = 300.0
    exec_timeout_s: float = 1500.0
    exec_retries: int = 1
    gpu_fallbacks: tuple[str, ...] = ("T4", "L4")
    fallback_local: bool = False


def _resolve_colab_auth_mode(auth_mode: str | None = "auto") -> str:
    """Resolve ``colab`` CLI ``--auth`` mode: auto-prefer ADC when credentials exist on disk."""
    raw = str(auth_mode or "auto").strip().lower()
    if raw in ("adc", "oauth2"):
        return raw
    env_auth = env_str("COLAB_CLI_AUTH", "").strip().lower()
    if env_auth in ("adc", "oauth2"):
        return env_auth
    gac = env_str("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if gac and Path(gac).is_file():
        return "adc"
    default_adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    if default_adc.is_file():
        return "adc"
    return "oauth2"


def _is_keyring_auth_error(text: str) -> bool:
    low = (text or "").lower()
    return "os keyring" in low or "get_password" in low or "to authorize colab-cli" in low


def _resolve_colab_bin(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which("colab")
    if found:
        return found
    return DEFAULT_COLAB_BIN


def partition_slots_for_colab_vms(
    pending_specs: list[dict[str, Any]],
    *,
    parallel_vms: int = 2,
) -> list[list[dict[str, Any]]]:
    """Partition slots across VMs by shared model family so zero models are trained twice."""
    if parallel_vms <= 1 or len(pending_specs) <= 1:
        return [list(pending_specs)] if pending_specs else []
    v4_group = [sp for sp in pending_specs if str(sp.get("preset")) in _V4_PRESETS]
    v3_group = [sp for sp in pending_specs if str(sp.get("preset")) not in _V4_PRESETS]
    return [g for g in (v4_group, v3_group) if g]


def _build_src_archive(repo_root: Path, dest_tar_gz: Path) -> Path:
    src_pkg = repo_root / "src" / "hl_quant"
    if not src_pkg.is_dir():
        raise FileNotFoundError(f"Package directory not found: {src_pkg}")
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        for path in sorted(src_pkg.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if any(part == "__pycache__" for part in rel.parts):
                continue
            if path.suffix in (".pyc", ".pyo") or path.name == ".DS_Store":
                continue
            tf.add(path, arcname=rel.as_posix())
    return dest_tar_gz


def _run_colab_cmd(
    colab_bin: str,
    config_path: Path,
    args: list[str],
    *,
    timeout: float,
    auth_mode: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin]
    if auth_mode in ("adc", "oauth2"):
        cmd.extend(["--auth", auth_mode])
    cmd.extend(["--config", str(config_path), *args])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _gpu_candidates(preferred_gpu: str, fallbacks: tuple[str, ...]) -> list[str]:
    ordered: list[str] = []
    for raw in (preferred_gpu, *fallbacks):
        cand = str(raw or "").strip().upper()
        if cand and cand not in ordered:
            ordered.append(cand)
    return ordered or ["CPU"]


def _provision_colab_vm(
    colab_bin: str,
    config_path: Path,
    session_name: str,
    *,
    preferred_gpu: str,
    high_mem: bool,
    fallbacks: tuple[str, ...],
    timeout_s: float = 60.0,
    auth_mode: str | None = None,
) -> str:
    errors: list[str] = []
    for cand in _gpu_candidates(preferred_gpu, fallbacks):
        args = ["new", "-s", session_name]
        if cand != "CPU":
            args.extend(["--gpu", cand])
        if high_mem and cand != "L4":
            args.append("--high-mem")
        try:
            proc = _run_colab_cmd(
                colab_bin,
                config_path,
                args,
                timeout=float(timeout_s),
                auth_mode=auth_mode,
            )
        except subprocess.TimeoutExpired:
            _stop_colab_vm(colab_bin, config_path, session_name, auth_mode=auth_mode)
            errors.append(f"{cand}: timed out after {timeout_s:.0f}s")
            continue
        if proc.returncode == 0:
            return cand
        raw_detail = (proc.stderr or proc.stdout or "").strip().replace("\n", " ")
        detail = raw_detail[:220]
        if _is_keyring_auth_error(raw_detail):
            raise RuntimeError(
                f"Failed to provision Colab VM {session_name}: {cand}: rc={proc.returncode} ({detail}). "
                f"{_ADC_LOGIN_HINT}"
            )
        errors.append(f"{cand}: rc={proc.returncode} ({detail})")
    raise RuntimeError(f"Failed to provision Colab VM {session_name}: " + " | ".join(errors))


def _stop_colab_vm(
    colab_bin: str,
    config_path: Path,
    session_name: str,
    *,
    auth_mode: str | None = None,
) -> None:
    try:
        proc = _run_colab_cmd(
            colab_bin,
            config_path,
            ["stop", "-s", session_name],
            timeout=90.0,
            auth_mode=auth_mode,
        )
        if proc.returncode != 0:
            note_degraded(__name__, "stop_colab_vm", RuntimeError(f"rc={proc.returncode}: {proc.stderr[:200]}"))
    except Exception as exc:
        note_degraded(__name__, "stop_colab_vm", exc)


def _run_single_vm_batch(
    *,
    batch_idx: int,
    slots: list[dict[str, Any]],
    cfg: CrowdCentConfig,
    runtime: ColabRuntimeConfig,
    colab_bin: str,
    archive_path: Path,
    urls: dict[str, str | None],
) -> dict[str, Any]:
    auth_mode = _resolve_colab_auth_mode(runtime.auth_mode)
    needs_gpu = any(str(sp.get("preset")) in _GPU_PRESETS for sp in slots)
    pref_gpu = runtime.gpu if needs_gpu else "CPU"
    fallbacks = runtime.gpu_fallbacks if needs_gpu else ("CPU",)
    idle_timeout_arg = str(int(max(0, round(float(runtime.exec_idle_timeout_s)))))
    max_attempts = 1 + max(0, int(runtime.exec_retries))

    job_spec = {
        "training_version": cfg.training_version,
        "urls": urls,
        "slots": slots,
        "config": {
            "slot": int(cfg.slot),
            "ridge_alpha": float(cfg.ridge_alpha),
            "hgb_max_iter": int(cfg.hgb_max_iter),
            "hgb_max_depth": int(cfg.hgb_max_depth),
            "hgb_learning_rate": float(cfg.hgb_learning_rate),
            "hgb_min_samples_leaf": int(cfg.hgb_min_samples_leaf),
            "ridge_weight": float(cfg.ridge_weight),
            "random_seed": int(cfg.random_seed),
            "recency_half_life_days": float(cfg.recency_half_life_days),
            "ndcg_tail_power": float(cfg.ndcg_tail_power),
            "neutralization_components": int(cfg.neutralization_components),
            "cross_horizon_blend": float(cfg.cross_horizon_blend),
            "queue_next": bool(cfg.queue_next),
        },
    }

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        token = uuid.uuid4().hex[:8]
        session_name = f"hlcc-{batch_idx}-{token}"
        config_path = cfg.cache_dir / f".colab_session_{session_name}.json"
        spec_path = cfg.cache_dir / f".colab_spec_{session_name}.json"
        worker_path = cfg.cache_dir / f".colab_worker_{session_name}.py"
        result_local = cfg.cache_dir / f".colab_result_{session_name}.json"
        write_json_atomic(spec_path, job_spec)
        worker_path.write_text(_REMOTE_WORKER_SOURCE, encoding="utf-8")

        started = time.monotonic()
        allocated_tier: str | None = None
        try:
            allocated_tier = _provision_colab_vm(
                colab_bin,
                config_path,
                session_name,
                preferred_gpu=pref_gpu,
                high_mem=runtime.high_mem,
                fallbacks=fallbacks,
                timeout_s=runtime.provision_timeout_s,
                auth_mode=auth_mode,
            )

            for local_f, remote_f in (
                (archive_path, "/content/hl_quant_src.tar.gz"),
                (spec_path, "/content/job_spec.json"),
            ):
                up = _run_colab_cmd(
                    colab_bin,
                    config_path,
                    ["upload", "-s", session_name, str(local_f), remote_f],
                    timeout=120.0,
                    auth_mode=auth_mode,
                )
                if up.returncode != 0:
                    detail = (up.stderr or up.stdout or "").strip()[:240]
                    raise RuntimeError(f"Colab upload failed for {remote_f}: {detail}")

            ex = _run_colab_cmd(
                colab_bin,
                config_path,
                ["exec", "-s", session_name, "-f", str(worker_path), "--timeout", idle_timeout_arg],
                timeout=float(runtime.exec_timeout_s),
                auth_mode=auth_mode,
            )
            if ex.returncode != 0:
                detail = (ex.stderr or ex.stdout or "").strip()[-400:]
                raise RuntimeError(f"Colab exec failed on {session_name}: rc={ex.returncode} ({detail})")

            dl_res = _run_colab_cmd(
                colab_bin,
                config_path,
                ["download", "-s", session_name, "/content/work/worker_result.json", str(result_local)],
                timeout=120.0,
                auth_mode=auth_mode,
            )
            if dl_res.returncode != 0:
                detail = (dl_res.stderr or dl_res.stdout or "").strip()[:240]
                raise RuntimeError(f"Colab download failed for worker_result.json: {detail}")
            worker_out = json.loads(result_local.read_text(encoding="utf-8"))

            local_slots: list[dict[str, Any]] = []
            for out in worker_out["slots"]:
                slot_num = int(out["slot"])
                remote_pq = f"/content/work/cache/submission_slot{slot_num}.parquet"
                local_pq = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
                dl_pq = _run_colab_cmd(
                    colab_bin,
                    config_path,
                    ["download", "-s", session_name, remote_pq, str(local_pq)],
                    timeout=120.0,
                    auth_mode=auth_mode,
                )
                if dl_pq.returncode != 0:
                    detail = (dl_pq.stderr or dl_pq.stdout or "").strip()[:240]
                    raise RuntimeError(f"Colab download failed for {remote_pq}: {detail}")
                updated = dict(out)
                updated["submission_path"] = str(local_pq)
                local_slots.append(updated)

            return {
                "session_name": session_name,
                "gpu_tier": allocated_tier,
                "auth_mode": auth_mode,
                "attempt": attempt,
                "hardware": worker_out.get("hardware"),
                "installed_packages": worker_out.get("installed_packages", []),
                "remote_wall_seconds": worker_out.get("wall_seconds"),
                "total_wall_seconds": round(time.monotonic() - started, 2),
                "inference_date": worker_out["inference_date"],
                "n_rows": int(worker_out["n_rows"]),
                "expected_ids": list(worker_out["expected_ids"]),
                "used_lightgbm": bool(worker_out.get("used_lightgbm", False)),
                "used_xgboost": bool(worker_out.get("used_xgboost", False)),
                "xgb_device": str(worker_out.get("xgb_device", "none")),
                "used_torch": bool(worker_out.get("used_torch", False)),
                "torch_device": str(worker_out.get("torch_device", "none")),
                "used_uncrowded": bool(worker_out.get("used_uncrowded", False)),
                "n_crypto_regime_cols": int(worker_out.get("n_crypto_regime_cols", 0)),
                "macro_refresh_status": dict(worker_out.get("macro_refresh_status") or {}),
                "funding_cut_off_coins": int(worker_out.get("funding_cut_off_coins", 0)),
                "skipped_slots": list(worker_out.get("skipped_slots") or []),
                "slots": local_slots,
            }
        except Exception as exc:
            last_exc = exc
            if _is_keyring_auth_error(str(exc)) or attempt >= max_attempts:
                raise
            note_degraded(__name__, f"retry_colab_batch_{batch_idx}_attempt_{attempt}", exc)
        finally:
            if allocated_tier is not None:
                _stop_colab_vm(colab_bin, config_path, session_name, auth_mode=auth_mode)
            for tmp_file in (
                config_path,
                config_path.with_name(f"{config_path.name}.lock"),
                spec_path,
                worker_path,
                result_local,
            ):
                try:
                    tmp_file.unlink(missing_ok=True)
                except OSError as exc:
                    note_degraded(__name__, "cleanup_colab_tmp", exc)
    assert last_exc is not None
    raise last_exc


def _maybe_mirror_slot5(cache_dir: Path, entry: dict[str, Any], inference_date: str) -> None:
    if int(entry["slot"]) == 5:
        mirror_crowdcent_forward_paper_feed(
            cache_dir,
            slot_entries=[entry],
            inference_date=inference_date,
        )


def _refresh_local_meta_model(cache_dir: Path, client: CrowdCentClient) -> None:
    local_meta_path = cache_dir / "meta_model.parquet"
    if not local_meta_path.is_file() or (time.time() - local_meta_path.stat().st_mtime) > 72_000.0:
        try:
            client.download_meta_model(local_meta_path)
        except Exception as exc:
            note_degraded(__name__, "refresh_local_meta_model_colab", exc)


def run_daily_multi_slot_colab(
    cfg: CrowdCentConfig,
    *,
    force: bool = False,
    include_experimental: bool = True,
    predict_only: bool = False,
    runtime: ColabRuntimeConfig | None = None,
    cc_client: CrowdCentClient | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Train CrowdCent slots in parallel on Google Colab VMs, validate & submit from Mac."""
    rt = runtime if runtime is not None else ColabRuntimeConfig()
    colab_bin = _resolve_colab_bin(rt.colab_bin)
    root = repo_root if repo_root is not None else _REPO_ROOT
    owns_cc = cc_client is None
    client = cc_client if cc_client is not None else CrowdCentClient(cfg.challenge_slug, base_url=cfg.base_url)

    try:
        already = _submitted_slots_for_current_period(client, cfg.cache_dir) if (not force and not predict_only) else set()
        primary_slot = max(1, int(cfg.slot))
        slot_specs = build_daily_slot_specs(cfg, include_experimental=include_experimental)
        pending_specs = [sp for sp in slot_specs if int(sp["slot"]) not in already]
        if not pending_specs:
            return {
                "skipped": True,
                "reason": "all_slots_already_submitted_for_current_period",
                "already_submitted_slots": sorted(already),
                "compute_backend": "colab",
            }

        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        train_url = client.resolve_training_download_url(cfg.training_version)
        inf_url, inf_source = client.resolve_inference_download_url("current")
        meta_url: str | None = None
        try:
            meta_url = client.resolve_meta_model_download_url()
        except Exception as exc:
            note_degraded(__name__, "resolve_meta_model_url", exc)

        urls: dict[str, str | None] = {
            "training": train_url,
            "inference": inf_url,
            "meta_model": meta_url,
        }

        archive_path = cfg.cache_dir / f".colab_src_{uuid.uuid4().hex[:8]}.tar.gz"
        _build_src_archive(root, archive_path)
        batches = partition_slots_for_colab_vms(pending_specs, parallel_vms=rt.parallel_vms)

        t0 = time.monotonic()
        vm_runs: list[dict[str, Any]] = []
        colab_errors: list[dict[str, Any]] = []
        submit_errors: list[dict[str, Any]] = []
        slot_results: list[dict[str, Any]] = []
        primary_ready = (primary_slot in already) or predict_only
        deferred_exp_batches: list[dict[str, Any]] = []

        def _send_batch(vr: dict[str, Any]) -> None:
            nonlocal primary_ready
            ordered_slots = sorted(
                vr["slots"],
                key=lambda s: (bool(s.get("is_experimental", False)), int(s["slot"])),
            )
            for out in ordered_slots:
                slot_num = int(out["slot"])
                is_exp = bool(out["is_experimental"])
                try:
                    slot_path = Path(str(out["submission_path"]))
                    sub_df = pd.read_parquet(slot_path)
                    validate_submission_df(sub_df, list(vr["expected_ids"]))
                    entry = {k: v for k, v in out.items() if k != "notes"}
                    if slot_num == primary_slot:
                        sub_df.to_parquet(cfg.cache_dir / "submission_latest.parquet", index=False)
                    if not predict_only:
                        entry["receipt"] = client.submit_predictions(
                            slot_path,
                            slot=slot_num,
                            queue_next=cfg.queue_next,
                            is_experimental=is_exp,
                            notes=str(out["notes"]),
                        )
                        write_json_atomic(cfg.cache_dir / f"last_submission_slot{slot_num}.json", entry)
                        if slot_num == primary_slot:
                            write_json_atomic(cfg.cache_dir / "last_submission.json", entry)
                    if not is_exp or slot_num == primary_slot:
                        primary_ready = True
                    slot_results.append(entry)
                    _maybe_mirror_slot5(cfg.cache_dir, entry, str(vr.get("inference_date") or ""))
                except Exception as exc:
                    submit_errors.append(
                        {"batch_idx": vr["session_name"], "slots": [slot_num], "error": f"{type(exc).__name__}: {exc}"}
                    )

        try:
            with ThreadPoolExecutor(max_workers=len(batches)) as pool:
                future_to_meta = {
                    pool.submit(
                        _run_single_vm_batch,
                        batch_idx=idx,
                        slots=batch,
                        cfg=cfg,
                        runtime=rt,
                        colab_bin=colab_bin,
                        archive_path=archive_path,
                        urls=urls,
                    ): (idx, [int(sp["slot"]) for sp in batch])
                    for idx, batch in enumerate(batches, start=1)
                }
                for fut in as_completed(future_to_meta):
                    b_idx, b_slots = future_to_meta[fut]
                    try:
                        vr = fut.result()
                        vm_runs.append(vr)
                        has_non_exp = any(not bool(out.get("is_experimental", False)) for out in vr["slots"])
                        if primary_ready or has_non_exp:
                            # Send non-experimental slot first so CrowdCent accepts experimental slots right after.
                            _send_batch(vr)
                            if primary_ready and deferred_exp_batches:
                                for dvr in deferred_exp_batches:
                                    _send_batch(dvr)
                                deferred_exp_batches.clear()
                        else:
                            deferred_exp_batches.append(vr)
                    except Exception as exc:
                        colab_errors.append(
                            {"batch_idx": b_idx, "slots": b_slots, "error": f"{type(exc).__name__}: {exc}"}
                        )
        finally:
            try:
                archive_path.unlink(missing_ok=True)
            except OSError as exc:
                note_degraded(__name__, "cleanup_src_archive", exc)

        batch_errors = [*colab_errors, *submit_errors]
        if not vm_runs:
            msg = "; ".join(f"batch {e['batch_idx']} (slots {e['slots']}): {e['error']}" for e in colab_errors)
            if rt.fallback_local and colab_errors:
                note_degraded(__name__, "colab_fallback_local", RuntimeError(msg))
                remaining_slots = sorted({int(s) for e in colab_errors for s in e["slots"]})
                local_res = run_daily_multi_slot(
                    cfg,
                    force=force,
                    include_experimental=include_experimental,
                    predict_only=predict_only,
                    only_slots=remaining_slots,
                    cc_client=client,
                )
                return {
                    **local_res,
                    "compute_backend": "local_fallback",
                    "colab_fallback_used": True,
                    "predict_only": bool(predict_only),
                    "total_wall_seconds": round(time.monotonic() - t0, 2),
                    "vm_runs": [],
                    "failed_batches": colab_errors,
                }
            raise RuntimeError(f"All Colab batches failed: {msg}")

        vm_runs.sort(key=lambda r: str(r["session_name"]))
        slot_results.sort(key=lambda s: int(s["slot"]))

        used_lgb = any(bool(vr.get("used_lightgbm", False)) for vr in vm_runs)
        used_xgb = any(bool(vr.get("used_xgboost", False)) for vr in vm_runs)
        used_torch = any(bool(vr.get("used_torch", False)) for vr in vm_runs)
        used_uncr = any(bool(vr.get("used_uncrowded", False)) for vr in vm_runs)
        xgb_devices = [str(vr.get("xgb_device", "none")) for vr in vm_runs if vr.get("used_xgboost")]
        torch_devices = [str(vr.get("torch_device", "none")) for vr in vm_runs if vr.get("used_torch")]
        result_payload: dict[str, Any] = {
            "skipped": False,
            "compute_backend": "colab",
            "colab_fallback_used": False,
            "predict_only": bool(predict_only),
            "inference_source": inf_source,
            "inference_date": vm_runs[0]["inference_date"],
            "n_rows": int(vm_runs[0]["n_rows"]),
            "used_lightgbm": used_lgb,
            "used_xgboost": used_xgb,
            "xgb_device": xgb_devices[0] if xgb_devices else "none",
            "used_torch": used_torch,
            "torch_device": torch_devices[0] if torch_devices else "none",
            "used_uncrowded": used_uncr,
            "total_wall_seconds": round(time.monotonic() - t0, 2),
            "vm_runs": [
                {
                    "session_name": vr["session_name"],
                    "gpu_tier": vr["gpu_tier"],
                    "hardware": vr["hardware"],
                    "remote_wall_seconds": vr["remote_wall_seconds"],
                    "total_wall_seconds": vr["total_wall_seconds"],
                    "used_lightgbm": vr["used_lightgbm"],
                    "used_xgboost": vr.get("used_xgboost", False),
                    "xgb_device": vr.get("xgb_device", "none"),
                    "used_torch": vr.get("used_torch", False),
                    "torch_device": vr.get("torch_device", "none"),
                    "used_uncrowded": vr.get("used_uncrowded", False),
                    "n_crypto_regime_cols": vr.get("n_crypto_regime_cols", 0),
                    "macro_refresh_status": vr.get("macro_refresh_status", {}),
                    "funding_cut_off_coins": vr.get("funding_cut_off_coins", 0),
                    "skipped_slots": vr.get("skipped_slots", []),
                    "slots": [int(s["slot"]) for s in vr["slots"]],
                }
                for vr in vm_runs
            ],
            "already_submitted_slots": sorted(already),
            "submitted_slots": slot_results,
            "failed_batches": batch_errors,
        }
        if rt.fallback_local and colab_errors:
            colab_msg = "; ".join(f"batch {e['batch_idx']} (slots {e['slots']}): {e['error']}" for e in colab_errors)
            note_degraded(__name__, "colab_partial_fallback_local", RuntimeError(colab_msg))
            remaining_slots = sorted({int(s) for e in colab_errors for s in e["slots"]})
            local_res = run_daily_multi_slot(
                cfg,
                force=force,
                include_experimental=include_experimental,
                predict_only=predict_only,
                only_slots=remaining_slots,
                cc_client=client,
            )
            local_slots = list(local_res.get("submitted_slots") or [])
            if any(
                int(s["slot"]) == primary_slot or not bool(s.get("is_experimental", False))
                for s in local_slots
            ):
                primary_ready = True
                if deferred_exp_batches:
                    for dvr in deferred_exp_batches:
                        _send_batch(dvr)
                    deferred_exp_batches.clear()
            merged_slots = sorted([*slot_results, *local_slots], key=lambda s: int(s["slot"]))
            result_payload["compute_backend"] = "colab+local_fallback"
            result_payload["colab_fallback_used"] = True
            result_payload["local_fallback_slots"] = [int(s["slot"]) for s in local_slots]
            result_payload["local_fallback_skipped_slots"] = list(local_res.get("skipped_slots") or [])
            result_payload["submitted_slots"] = merged_slots
            result_payload["used_lightgbm"] = bool(used_lgb or local_res.get("used_lightgbm", False))
            result_payload["total_wall_seconds"] = round(time.monotonic() - t0, 2)
            if submit_errors:
                sub_msg = "; ".join(f"batch {e['batch_idx']} (slots {e['slots']}): {e['error']}" for e in submit_errors)
                raise RuntimeError(
                    f"Submitted completed slots {[int(s['slot']) for s in merged_slots]}, "
                    f"but failed batch(es): {sub_msg}"
                )
            _refresh_local_meta_model(cfg.cache_dir, client)
            if not predict_only:
                raise_if_late(merged_slots)
            mirror_crowdcent_forward_paper_feed(
                cfg.cache_dir,
                slot_entries=merged_slots,
                inference_date=str(vm_runs[0]["inference_date"]),
            )
            return result_payload
        if batch_errors:
            msg = "; ".join(f"batch {e['batch_idx']} (slots {e['slots']}): {e['error']}" for e in batch_errors)
            raise RuntimeError(
                f"Submitted completed slots {[int(s['slot']) for s in slot_results]}, "
                f"but failed batch(es): {msg}"
            )
        _refresh_local_meta_model(cfg.cache_dir, client)
        if not predict_only:
            raise_if_late(slot_results)
        mirror_crowdcent_forward_paper_feed(
            cfg.cache_dir,
            slot_entries=slot_results,
            inference_date=str(vm_runs[0]["inference_date"]),
        )
        return result_payload
    finally:
        if owns_cc:
            client.close()
