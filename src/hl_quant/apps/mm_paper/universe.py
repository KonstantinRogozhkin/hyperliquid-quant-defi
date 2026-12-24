"""Paper MM universe inputs: liquidation-cascade biases, calibrated-coin priority, on-demand calibration bootstrap.

Moved verbatim from ``scripts/analytics/run_hl_mm_paper_tick.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.common.num import as_float, opt_finite_float

# Repository root (four levels above this file), the same directory the CLI script resolves as ``ROOT``.
ROOT = Path(__file__).resolve().parents[4]

# 50 non-overlapping 5-second windows (``CalibrationToxicityConfig.min_windows_ok``) plus the start-up.
MIN_CALIBRATION_SEC = 270.0


def load_liq_cascade_biases(
    data_root: Path,
    *,
    max_age_ms: int = 60 * 60_000,
    max_wall_pct: float = 8.0,
    now_ms: int | None = None,
) -> dict[str, float]:
    """Read H2 liquidation cluster walls from ``hl_liq_funding/latest.json`` (or ``hl_liq_funding_alpha/snapshot.json``).

    Whale positions move within minutes and the job runs every 4 hours, so a snapshot older than ``max_age_ms`` (or
    without a time) gives no bias. The strength falls with the distance to the nearest wall on the cascade side,
    on the same scale as ``load_h2_liq_wall_biases``: a wall 9% away must not switch a quote off.
    """
    candidates = [
        data_root / "hl_liq_funding" / "latest.json",
        data_root / "hl_liq_funding_alpha" / "snapshot.json",
    ]
    doc: dict | None = None
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    doc = loaded
                    break
            except Exception:
                continue
    if not doc:
        return {}
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    if ref_ms - as_float(doc.get("observed_at_ms")) > max_age_ms:
        return {}
    clusters = doc.get("clusters") or []
    out: dict[str, float] = {}
    for c in clusters:
        if not isinstance(c, dict):
            continue
        coin = str(c.get("coin") or "").strip()
        if not coin:
            continue
        if c.get("liq_cascade_bias") is not None:
            try:
                val = float(c["liq_cascade_bias"])
                if math.isfinite(val):
                    out[coin] = max(-1.0, min(1.0, val))
                    continue
            except (TypeError, ValueError):
                pass
        side = {"downside_cascade": ("long", -1.0), "upside_squeeze": ("short", 1.0)}.get(str(c.get("cascade_bias")))
        wall_pct = opt_finite_float(c.get(f"nearest_{side[0]}_dist_pct")) if side is not None else None
        if side is None or wall_pct is None or not 0.0 <= wall_pct < max_wall_pct:
            continue
        out[coin] = round(side[1] * max(0.25, 1.0 - wall_pct / max_wall_pct), 4)
    return out


def _prioritize_calibrated_coins(
    data_root: Path,
    discovered: Sequence[str],
    *,
    hip3_growth_mode: bool,
    max_calibration_age_hours: float,
    now_ms: int | None = None,
    require_fresh_calibration: bool = False,
) -> tuple[str, ...]:
    """Order freshly calibrated coins ahead of newly discovered uncalibrated ones to keep MM universe synced."""
    if not discovered:
        return ()
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if not cal_path.is_file():
        return tuple(discovered)
    try:
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return tuple(discovered)
    if not isinstance(cal_doc, dict) or not cal_doc:
        return tuple(discovered)
    eff_now = int(now_ms if now_ms and now_ms > 0 else time.time() * 1000.0)
    uni = mm.resolve_mm_universe(
        data_root=data_root,
        discovered_coins=discovered,
        cal_map=cal_doc,
        hip3_growth_mode=hip3_growth_mode,
        hip3_growth_only=hip3_growth_mode,
        max_calibration_age_hours=max_calibration_age_hours,
        require_fresh_calibration=require_fresh_calibration,
        now_ms=eff_now,
        allow_fresh_fallback=False,
    )
    fresh_calibrated = list(uni["fresh_calibrated_coins"])
    if not fresh_calibrated:
        return tuple(discovered)
    # Load T-KAN IC & calibration spread/vol metrics BEFORE slicing [:len(discovered)]
    # so compressed or negative-IC coins (<-0.02) are demoted/evicted ahead of the cutoff.
    ic_by_coin: dict[str, float] = {}
    sum_path = data_root / "hl_mm_paper_queue" / "summary.json"
    if sum_path.is_file():
        try:
            sum_doc = json.loads(sum_path.read_text(encoding="utf-8"))
            if isinstance(sum_doc, dict):
                summaries = sum_doc.get("summaries") or {}
                if isinstance(summaries, dict):
                    for k_c, s_c in summaries.items():
                        if not isinstance(s_c, dict):
                            continue
                        ic_raw = s_c["tkan_alpha_ic"] if s_c.get("tkan_alpha_ic") is not None else s_c.get("tkan_ic_5s")
                        if ic_raw is not None:
                            ic_by_coin[str(k_c)] = float(ic_raw)
        except Exception:
            ic_by_coin = {}

    def _is_toxic_or_compressed(coin_name: str) -> bool:
        ic_v = ic_by_coin.get(coin_name)
        if ic_v is not None and math.isfinite(ic_v) and ic_v < -0.02:
            return True
        c_row = cal_doc.get(coin_name)
        if isinstance(c_row, dict):
            sp_bps = float(c_row.get("median_book_spread_bps") or 0.0)
            sig_1s = float(c_row.get("empirical_sigma_1s_bps") or 0.0)
            fee_bps = float(c_row.get("maker_fee_bps") or (mm.HIP3_GROWTH_MAKER_FEE_BPS if ":" in coin_name else 1.5))
            if sp_bps > 0.0 and sig_1s > 0.0:
                stv = (0.5 * sp_bps - fee_bps) / max(sig_1s, 0.10)
                if stv < 1.5:
                    return True
        return False

    fresh_set = set(fresh_calibrated)
    pool: list[str] = []
    seen: set[str] = set()
    # 1. Discovered coins that already have fresh calibration (highest priority)
    for c in discovered:
        if c in fresh_set and c not in seen:
            seen.add(c)
            pool.append(c)
    # 2. Remaining freshly calibrated coins
    for c in fresh_calibrated:
        if c not in seen:
            seen.add(c)
            pool.append(c)
    # 3. Remaining newly discovered coins
    for c in discovered:
        if c not in seen:
            seen.add(c)
            pool.append(c)

    def _ic_and_quality_key(coin_name: str) -> tuple[int, int, int]:
        bad_tier = 1 if _is_toxic_or_compressed(coin_name) else 0
        uncal_tier = 0 if coin_name in fresh_set else 1
        ic_v = ic_by_coin.get(coin_name)
        if ic_v is None:
            ic_tier = 1
        elif ic_v >= 0.05:
            ic_tier = 0
        elif ic_v < -0.02:
            ic_tier = 2
        else:
            ic_tier = 1
        return (uncal_tier, bad_tier, ic_tier)

    ordered = sorted(pool, key=_ic_and_quality_key)
    eff_limit = max(len(discovered), len(fresh_set))
    return tuple(ordered[:eff_limit])


def _maybe_bootstrap_missing_or_stale_calibrations(
    data_root: Path,
    coins: Sequence[str],
    *,
    max_calibration_age_hours: float,
    min_book_spread_bps: float,
    hip3_growth_mode: bool,
    now_ms: int | None = None,
) -> list[str]:
    """Run on-demand bootstrap WS calibration for newly rotated or stale active_universe coins.

    Off unless ``HL_MM_BOOTSTRAP_CALIBRATION_SEC`` allows a recording that can pass: a shorter one always ends in
    ``insufficient_windows`` and only replaces the coin's row with a rejected one. The recording runs inside the
    tick, so the job timeout (180 s) must be raised with it. The scheduled calibration (every 2 h, 300 s) covers
    new coins.
    """
    try:
        dur_sec = float(os.environ.get("HL_MM_BOOTSTRAP_CALIBRATION_SEC", "").strip() or 0.0)
    except ValueError:
        dur_sec = 0.0
    if not coins or dur_sec < MIN_CALIBRATION_SEC:
        return []
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_doc: dict[str, Any] = {}
    if cal_path.is_file():
        try:
            raw = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cal_doc = raw
        except Exception:
            cal_doc = {}
    eff_now = int(now_ms if now_ms and now_ms > 0 else time.time() * 1000)
    max_age_ms = max(0.25, float(max_calibration_age_hours)) * 3_600_000.0
    need_bootstrap: list[str] = []
    for coin in coins:
        c_s = str(coin or "").strip()
        if not c_s:
            continue
        row = cal_doc.get(c_s)
        obs_ms = int(row.get("observed_at_ms") or 0) if isinstance(row, dict) else 0
        if not isinstance(row, dict) or obs_ms <= 0 or (eff_now - obs_ms) > max_age_ms:
            need_bootstrap.append(c_s)
    if not need_bootstrap:
        return []
    import subprocess

    cal_script = ROOT / "scripts" / "analytics" / "run_hl_mm_calibration.py"
    if not cal_script.is_file():
        return []
    adv_sec = os.environ.get("HL_MM_CALIBRATION_ADVERSE_HORIZON_SEC", "30.0").strip() or "30.0"
    cmd = [
        sys.executable,
        str(cal_script),
        "--coins",
        ",".join(need_bootstrap[:4]),
        "--duration-sec",
        str(dur_sec),
        "--horizon-sec",
        "5.0",
        "--adverse-horizon-sec",
        adv_sec,
        "--ws-network",
        "mainnet",
        "--min-book-spread-bps",
        str(max(0.0, float(min_book_spread_bps))),
        "--capture-dir",
        str(data_root / "hl_mm_calibration"),
        "--hip3-growth-mode" if hip3_growth_mode else "--no-hip3-growth-mode",
        "--no-sync-paper-universe",
    ]
    try:
        subprocess.run(cmd, timeout=dur_sec + 35.0, check=False, capture_output=True, text=True)
    except Exception:
        return []
    return need_bootstrap[:4]
