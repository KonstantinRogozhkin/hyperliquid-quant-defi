#!/usr/bin/env python3
"""Run fast 30-minute read-only carry risk monitor across paper carry sleeves.

Invokes ``--exit-only`` concurrently on Spot+Perp, Cross-DEX, HIP-3, and CEXxDEX
paper tick runners with per-subprocess timeout and isolated error capture so one
failing or slow venue never blocks exit/risk checks on the remaining sleeves.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import typer

ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hl_quant.scheduler import CARRY_SLEEVE_NAMES, build_carry_sleeve_cmd  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _acquire_ledger_lock(data_root: Path, sleeve_id: str, *, timeout_s: float = 30.0) -> int | None:
    """Acquire cross-process ``flock`` on ``locks/ledger_{sleeve_id}.lock`` (shared with ``hl_quant.scheduler``).

    Returns the locked file descriptor, ``-1`` when ``fcntl`` is unavailable, or ``None`` if
    another process still holds the ledger lock after ``timeout_s``.
    """
    try:
        import fcntl
    except ImportError:
        return -1
    lock_path = data_root / "locks" / f"ledger_{sleeve_id}.lock"
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        fd = -1
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            time.sleep(min(0.05, rem))
        except OSError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return -1


def _release_ledger_lock(fd: int | None) -> None:
    if fd is not None and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass


def build_sleeve_commands(root: Path, data_root: Path, python_exe: str | None = None) -> list[tuple[str, list[str]]]:
    """Return ordered ``(sleeve_id, argv)`` pairs for ``--exit-only`` risk checks.

    Delegates directly to :func:`hl_quant.scheduler.build_carry_sleeve_cmd` so every
    venue/policy/risk CLI flag stays 100% synchronized with ``hl_quant.scheduler`` and
    ``--exit-only`` passes never force-close healthy positions due to flag drift.
    """
    return [
        (
            sleeve_id,
            build_carry_sleeve_cmd(
                sleeve_id,
                root,
                data_root,
                telegram=False,
                exit_only=True,
                python_exe=python_exe,
            ),
        )
        for sleeve_id in CARRY_SLEEVE_NAMES
    ]


def run_carry_risk_monitor(
    *,
    root: Path = ROOT,
    data_root: Path = ROOT / "data/paper",
    timeout_s: float = 120.0,
    lock_timeout_s: float | None = None,
    output_json: Path | None = None,
    runner: Any = None,
    skip_counterfactuals: bool = False,
) -> dict[str, Any]:
    """Execute ``--exit-only`` concurrently across all 4 carry sleeves with per-sleeve ledger ``flock``."""
    exec_fn = runner or subprocess.run
    cmds = build_sleeve_commands(root, data_root)
    eff_lock_timeout_s = min(max(0.0, float(timeout_s)), 30.0) if lock_timeout_s is None else max(0.0, float(lock_timeout_s))

    def _run_one(sleeve_id: str, cmd: list[str]) -> dict[str, Any]:
        t0 = time.monotonic()
        entry: dict[str, Any] = {
            "sleeve": sleeve_id,
            "script": Path(cmd[1]).name,
            "ok": False,
            "returncode": None,
            "error": None,
            "duration_s": 0.0,
        }
        lock_fd = _acquire_ledger_lock(data_root, sleeve_id, timeout_s=eff_lock_timeout_s)
        if lock_fd is None:
            entry["ok"] = True
            entry["returncode"] = 0
            entry["skipped"] = True
            entry["skip_reason"] = "ledger_lock_busy"
            entry["duration_s"] = round(time.monotonic() - t0, 3)
            return entry
        try:
            proc = exec_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            rc = int(getattr(proc, "returncode", 1))
            entry["returncode"] = rc
            entry["ok"] = rc == 0
            stdout = (getattr(proc, "stdout", "") or "").strip()
            stderr = (getattr(proc, "stderr", "") or "").strip()
            if stdout:
                entry["stdout_tail"] = stdout.splitlines()[-1][:400]
            if rc != 0:
                entry["error"] = (stderr.splitlines()[-1][:400] if stderr else f"exit_code_{rc}")
        except subprocess.TimeoutExpired:
            entry["error"] = f"timeout_after_{timeout_s:.0f}s"
        except Exception as exc:  # noqa: BLE001
            entry["error"] = str(exc)[:400]
        finally:
            _release_ledger_lock(lock_fd)
        entry["duration_s"] = round(time.monotonic() - t0, 3)
        return entry

    max_workers = min(6, max(1, len(cmds)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, sleeve_id, cmd) for sleeve_id, cmd in cmds]
        results = [fut.result() for fut in futures]
    errors_count = sum(1 for entry in results if not entry["ok"])
    flock_skips_count = sum(1 for entry in results if entry.get("skip_reason") == "ledger_lock_busy")

    cf_summary: dict[str, Any] | None = None
    if not skip_counterfactuals:
        try:
            src_dir = root / "src"
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            from hl_quant.hl_counterfactual import evaluate_counterfactuals

            cf_res = evaluate_counterfactuals(data_root)
            cf_summary = {
                "post_exit_trades_count": cf_res.get("post_exit_trades_count", 0),
                "rejected_gates_count": cf_res.get("rejected_gates_count", 0),
            }
        except Exception:
            cf_summary = None

    payload: dict[str, Any] = {
        "observed_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "status": "ok" if errors_count == 0 else "partial_error",
        "errors_count": errors_count,
        "flock_skips_count": flock_skips_count,
        "sleeves": results,
        **({"counterfactual": cf_summary} if cf_summary is not None else {}),
        **({"counterfactual_skipped": True} if skip_counterfactuals else {}),
    }
    out_path = output_json or (data_root / "hl_carry_risk_monitor/latest.json")
    _write_json_atomic(out_path, payload)
    return payload


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper data root directory"),
    timeout_s: float = typer.Option(120.0, min=5.0, max=600.0, help="Per-sleeve subprocess timeout (seconds)"),
    output_json: Path | None = typer.Option(None, help="Optional output summary JSON path"),
    skip_counterfactuals: bool = typer.Option(
        False,
        "--skip-counterfactuals",
        help="Skip counterfactual evaluation (offloaded to batch plane when invoked by scheduler)",
    ),
) -> None:
    payload = run_carry_risk_monitor(
        root=ROOT,
        data_root=data_root,
        timeout_s=timeout_s,
        output_json=output_json,
        skip_counterfactuals=skip_counterfactuals,
    )
    typer.echo(json.dumps(payload, default=str))
    if payload["errors_count"] > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
