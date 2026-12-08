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


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def build_sleeve_commands(root: Path, data_root: Path, python_exe: str | None = None) -> list[tuple[str, list[str]]]:
    """Return ordered ``(sleeve_id, argv)`` pairs for ``--exit-only`` risk checks.

    Keeps venue/policy flags strictly synchronized with ``hl_quant.scheduler`` so an
    ``--exit-only`` pass never force-closes healthy positions (e.g. ``venue_disabled_policy``
    on Lighter/Variational RWA legs in ``hip3_paper``).
    """
    py = python_exe or sys.executable
    spot_perp_cmd = [
        py,
        str(root / "scripts/analytics/run_hl_spot_perp_paper_tick.py"),
        "--state-dir",
        str(data_root / "hl_spot_perp_paper"),
        "--min-streak-spacing-hours",
        os.environ.get("HL_SPOT_PERP_MIN_STREAK_SPACING_HOURS", "1.0"),
        "--min-payback-hold-mult",
        os.environ.get("HL_SPOT_PERP_MIN_PAYBACK_HOLD_MULT", "1.5"),
        "--min-hold-hours-before-passive-uw-exit",
        os.environ.get("HL_SPOT_PERP_MIN_HOLD_PASSIVE_UW_H", "48.0"),
        "--enforce-alo-maker-fee-floor",
    ]
    if _env_flag("HL_SPOT_PERP_PORTFOLIO_MARGIN", True):
        spot_perp_cmd.append("--enable-portfolio-margin")
    if os.environ.get("HL_SPOT_PERP_HLP_RESERVE_SHARE"):
        spot_perp_cmd.extend(["--hlp-reserve-share", os.environ["HL_SPOT_PERP_HLP_RESERVE_SHARE"]])
    if os.environ.get("HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE"):
        spot_perp_cmd.extend(["--max-hlp-reserve-share", os.environ["HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE"]])
    if os.environ.get("HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE"):
        spot_perp_cmd.extend(
            ["--idle-sweep-max-hlp-share", os.environ["HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE"]]
        )
    spot_perp_cmd.append("--exit-only")

    cross_dex_cmd = [
        py,
        str(root / "scripts/analytics/run_hl_cross_dex_paper_tick.py"),
        "--state-dir",
        str(data_root / "hl_cross_dex_paper"),
        "--margin-buffer-share",
        os.environ.get("HL_CROSS_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
        "--min-streak-spacing-hours",
        os.environ.get("HL_CROSS_DEX_MIN_STREAK_SPACING_HOURS", "1.0"),
        "--min-payback-hold-mult",
        os.environ.get("HL_CROSS_DEX_MIN_PAYBACK_HOLD_MULT", "1.5"),
        "--max-book-mark-divergence-bps",
        os.environ.get("HL_CROSS_DEX_MAX_BOOK_MARK_DIV_BPS", "10.0"),
        "--adaptive-book-mark-div",
        (
            "--require-7d-hl-funding-stability"
            if _env_flag("HL_CROSS_DEX_REQUIRE_7D_STABILITY", False)
            else "--no-require-7d-hl-funding-stability"
        ),
        "--enable-paradex" if _env_flag("HL_CROSS_DEX_ENABLE_PARADEX", False) else "--no-enable-paradex",
        "--enable-dydx" if _env_flag("HL_CROSS_DEX_ENABLE_DYDX", False) else "--no-enable-dydx",
        "--enable-aster" if _env_flag("HL_CROSS_DEX_ENABLE_ASTER", True) else "--no-enable-aster",
        "--enable-variational" if _env_flag("HL_CROSS_DEX_ENABLE_VARIATIONAL", True) else "--no-enable-variational",
        "--enable-grvt" if _env_flag("HL_CROSS_DEX_ENABLE_GRVT", True) else "--no-enable-grvt",
    ]
    if os.environ.get("HL_CROSS_DEX_MAX_SLOTS"):
        cross_dex_cmd.extend(["--max-slots", os.environ["HL_CROSS_DEX_MAX_SLOTS"]])
    if os.environ.get("HL_CROSS_DEX_SLOT_NOTIONAL_USD"):
        cross_dex_cmd.extend(["--slot-notional-usd", os.environ["HL_CROSS_DEX_SLOT_NOTIONAL_USD"]])
    if os.environ.get("HL_CROSS_DEX_PER_LEG_LEVERAGE"):
        cross_dex_cmd.extend(["--per-leg-leverage", os.environ["HL_CROSS_DEX_PER_LEG_LEVERAGE"]])
    cross_dex_cmd.append("--exit-only")

    hip3_cmd = [
        py,
        str(root / "scripts/analytics/run_hl_hip3_paper_tick.py"),
        "--state-dir",
        str(data_root / "hl_hip3_paper"),
        "--frontier-summary",
        str(data_root / "hl_frontier_history/latest_summary.json"),
        "--allowed-dexes",
        os.environ.get("HL_HIP3_ALLOWED_DEXES", "xyz,io,para"),
        "--oracle-div-allowlist",
        os.environ.get("HL_HIP3_ORACLE_DIV_ALLOWLIST", ""),
        "--default-expected-half-life-hours",
        os.environ.get("HL_HIP3_DEFAULT_HALF_LIFE_HOURS", "36.0"),
        "--min-streak-spacing-hours",
        os.environ.get("HL_HIP3_MIN_STREAK_SPACING_HOURS", "1.0"),
        "--margin-buffer-share",
        os.environ.get("HL_HIP3_MARGIN_BUFFER_SHARE", "0.0075"),
        "--payback-funding-only",
        (
            "--underwater-roe-exit"
            if _env_flag("HL_HIP3_UNDERWATER_ROE_EXIT", True)
            else "--no-underwater-roe-exit"
        ),
        (
            "--allow-liquid-us-overnight-entries"
            if _env_flag("HL_HIP3_ALLOW_US_OVERNIGHT", True)
            else "--no-allow-liquid-us-overnight-entries"
        ),
        "--lighter-rwa" if _env_flag("HL_HIP3_ENABLE_LIGHTER_RWA", True) else "--no-lighter-rwa",
        "--variational-rwa" if _env_flag("HL_HIP3_ENABLE_VARIATIONAL_RWA", True) else "--no-variational-rwa",
    ]
    if _env_flag("HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY", True):
        hip3_cmd.append("--allow-weekend-extreme-carry-entries")
    hip3_cmd.append("--exit-only")

    cex_dex_cmd = [
        py,
        str(root / "scripts/analytics/run_hl_cex_dex_paper_tick.py"),
        "--state-dir",
        str(data_root / "hl_cex_dex_paper"),
        "--margin-buffer-share",
        os.environ.get("HL_CEX_DEX_MARGIN_BUFFER_SHARE", "0.0075"),
        "--allow-calendar-normalized-squeeze",
        "--entry-mode",
        os.environ.get("HL_CEX_DEX_ENTRY_MODE", "maker_alo"),
        "--enabled-cex-venues",
        os.environ.get(
            "HL_CEX_DEX_VENUES",
            "okx,bybit,binance,gate,bitget,mexc,kraken_futures,deribit_usdc,phemex",
        ),
        "--cex-entry-blackout-min",
        os.environ.get("HL_CEX_DEX_ENTRY_BLACKOUT_MIN", "15.0"),
        "--cex-soft-exit-blackout-min",
        os.environ.get("HL_CEX_DEX_EXIT_BLACKOUT_MIN", "25.0"),
        "--min-streak-spacing-hours",
        os.environ.get("HL_CEX_DEX_MIN_STREAK_SPACING_HOURS", "1.5"),
        "--underwater-roe-exit-gap-apr-pct",
        os.environ.get("HL_CEX_DEX_UW_ROE_GAP_APR_PCT", "0.5"),
        (
            "--streak-decay-hysteresis"
            if _env_flag("HL_CEX_DEX_STREAK_DECAY_HYSTERESIS", True)
            else "--no-streak-decay-hysteresis"
        ),
        (
            "--use-discrete-settlement-accrual"
            if _env_flag("HL_CEX_DEX_DISCRETE_SETTLEMENT", True)
            else "--no-use-discrete-settlement-accrual"
        ),
    ]
    if os.environ.get("HL_CEX_DEX_MAX_SLOTS"):
        cex_dex_cmd.extend(["--max-slots", os.environ["HL_CEX_DEX_MAX_SLOTS"]])
    if os.environ.get("HL_CEX_DEX_SLOT_NOTIONAL_USD"):
        cex_dex_cmd.extend(["--slot-notional-usd", os.environ["HL_CEX_DEX_SLOT_NOTIONAL_USD"]])
    if os.environ.get("HL_CEX_DEX_PER_LEG_LEVERAGE"):
        cex_dex_cmd.extend(["--per-leg-leverage", os.environ["HL_CEX_DEX_PER_LEG_LEVERAGE"]])
    cex_dex_cmd.append("--exit-only")

    return [
        ("spot_perp_paper", spot_perp_cmd),
        ("cross_dex_paper", cross_dex_cmd),
        ("hip3_paper", hip3_cmd),
        ("cex_dex_paper", cex_dex_cmd),
    ]


def run_carry_risk_monitor(
    *,
    root: Path = ROOT,
    data_root: Path = ROOT / "data/paper",
    timeout_s: float = 120.0,
    output_json: Path | None = None,
    runner: Any = None,
) -> dict[str, Any]:
    """Execute ``--exit-only`` concurrently across all 4 carry sleeves with isolated error capture."""
    exec_fn = runner or subprocess.run
    cmds = build_sleeve_commands(root, data_root)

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
        entry["duration_s"] = round(time.monotonic() - t0, 3)
        return entry

    max_workers = min(6, max(1, len(cmds)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, sleeve_id, cmd) for sleeve_id, cmd in cmds]
        results = [fut.result() for fut in futures]
    errors_count = sum(1 for entry in results if not entry["ok"])

    cf_summary: dict[str, Any] | None = None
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
        "sleeves": results,
        **({"counterfactual": cf_summary} if cf_summary is not None else {}),
    }
    out_path = output_json or (data_root / "hl_carry_risk_monitor/latest.json")
    _write_json_atomic(out_path, payload)
    return payload


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper data root directory"),
    timeout_s: float = typer.Option(120.0, min=5.0, max=600.0, help="Per-sleeve subprocess timeout (seconds)"),
    output_json: Path | None = typer.Option(None, help="Optional output summary JSON path"),
) -> None:
    payload = run_carry_risk_monitor(
        root=ROOT,
        data_root=data_root,
        timeout_s=timeout_s,
        output_json=output_json,
    )
    typer.echo(json.dumps(payload, default=str))
    if payload["errors_count"] > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
