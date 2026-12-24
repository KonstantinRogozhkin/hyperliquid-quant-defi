#!/usr/bin/env python3
"""Read-only On-Chain Event Study CLI for H2-H6 hypotheses.

Loads recorded H2, H4, H5, and H6 Parquet ledgers from ``data/paper/hl_onchain_events``,
computes 15m / 1h / 4h forward-return statistics (count, hit-rate, mean return in bps,
and Information Coefficient) per hypothesis family, and writes an atomic JSON summary.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
app = typer.Typer(add_completion=False, help=__doc__)

HORIZONS: tuple[tuple[str, str], ...] = (
    ("15m", "ret_15m_bps"),
    ("1h", "ret_1h_bps"),
    ("4h", "ret_4h_bps"),
)

HYPOTHESIS_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "H2": ("h2_liq_events.parquet", ("weighted_near_usd", "total_0_10_usd", "total_0_5_usd")),
    "H4": ("h4_evm_dislocations.parquet", ("peg_adjusted_spread_bps", "net_arb_bps", "gross_spread_bps")),
    "H5": ("h5_hlp_skew.parquet", ("hlp_net_usd", "hlp_abs_usd", "hlp_tvl_share_pct")),
    # Signed columns first: ``max_disloc_bps`` is a magnitude and says nothing about direction.
    "H6": ("h6_mark_oracle_disloc.parquet", ("mark_vs_oracle_bps", "mid_vs_mark_bps", "max_disloc_bps")),
}
# H2 wall sizes are magnitudes; the side of the wall (cascade_bias) gives the direction of the magnet.
_BIAS_SIGN = {"upside_squeeze": 1.0, "downside_cascade": -1.0}
_EMPTY = {"count": 0, "hit_rate_pct": None, "mean_ret_bps": None, "ic": None}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _pearson_ic(signal: np.ndarray, ret: np.ndarray) -> float | None:
    if len(signal) < 3 or len(ret) != len(signal):
        return None
    s_std = float(np.std(signal))
    r_std = float(np.std(ret))
    if not (math.isfinite(s_std) and math.isfinite(r_std)) or s_std <= 1e-12 or r_std <= 1e-12:
        return None
    corr = float(np.corrcoef(signal, ret)[0, 1])
    return round(corr, 4) if math.isfinite(corr) else None


def _pick_signal_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    return next((col for col in candidates if col in df.columns), None)


def compute_family_study(
    df: pd.DataFrame,
    *,
    signal_candidates: tuple[str, ...],
    alerts_only: bool = False,
) -> dict[str, Any]:
    """Compute 15m / 1h / 4h hit-rate (signal sign == return sign), mean return (bps), and IC for one family."""
    total_rows = int(len(df))
    if df.empty:
        return {
            "total_events": 0,
            "alerts_count": 0,
            "signal_column": None,
            "horizons": {label: dict(_EMPTY) for label, _ in HORIZONS},
        }

    alerts_count = int(df["alert"].astype(bool).sum()) if "alert" in df.columns else 0
    work = df[df["alert"].astype(bool)].copy() if (alerts_only and "alert" in df.columns) else df.copy()
    sig_col = _pick_signal_column(work, signal_candidates)
    side = work["cascade_bias"].map(_BIAS_SIGN).fillna(0.0) if "cascade_bias" in work.columns else 1.0

    horizons_out: dict[str, dict[str, Any]] = {}
    for label, ret_col in HORIZONS:
        if ret_col not in work.columns or work.empty:
            horizons_out[label] = dict(_EMPTY)
            continue
        rets = pd.to_numeric(work[ret_col], errors="coerce")
        valid_mask = rets.notna() & np.isfinite(rets)
        if sig_col is not None:
            sigs = pd.to_numeric(work[sig_col], errors="coerce") * side
            valid_mask = valid_mask & sigs.notna() & np.isfinite(sigs)
            sig_arr = sigs[valid_mask].to_numpy(dtype=float)
        else:
            sig_arr = np.ones(len(rets[valid_mask]), dtype=float)
        ret_arr = rets[valid_mask].to_numpy(dtype=float)
        n = int(len(ret_arr))
        if n == 0:
            horizons_out[label] = dict(_EMPTY)
            continue
        directional = sig_arr != 0.0
        hits = np.sign(sig_arr[directional]) == np.sign(ret_arr[directional])
        hit_rate = round(float(np.mean(hits)) * 100.0, 2) if len(hits) else None
        ic = _pearson_ic(sig_arr, ret_arr) if sig_col is not None else None
        horizons_out[label] = {
            "count": n,
            "hit_rate_pct": hit_rate,
            "mean_ret_bps": round(float(np.mean(ret_arr)), 2),
            "ic": ic,
        }

    return {
        "total_events": total_rows,
        "alerts_count": alerts_count,
        "signal_column": sig_col,
        "horizons": horizons_out,
    }


def run_onchain_event_study(
    events_dir: Path = ROOT / "data/paper/hl_onchain_events",
    *,
    output_json: Path | None = None,
    alerts_only: bool = False,
) -> dict[str, Any]:
    """Load H2-H6 event ledgers and compute forward-return study across all families."""
    families: dict[str, Any] = {}
    for fam, (fname, sig_cols) in HYPOTHESIS_FILES.items():
        path = events_dir / fname
        df = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
        families[fam] = compute_family_study(
            df,
            signal_candidates=sig_cols,
            alerts_only=alerts_only,
        )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "events_dir": str(events_dir),
        "alerts_only": alerts_only,
        "families": families,
    }
    out_path = output_json or (events_dir / "event_study_summary.json")
    _write_json_atomic(out_path, summary)
    return summary


@app.command()
def main(
    events_dir: Path = typer.Option(ROOT / "data/paper/hl_onchain_events", help="Recorded H2-H6 event ledger directory"),
    output_json: Path | None = typer.Option(None, help="Output JSON summary path"),
    alerts_only: bool = typer.Option(False, help="Restrict study to alert==True events"),
) -> None:
    summary = run_onchain_event_study(
        events_dir=events_dir,
        output_json=output_json,
        alerts_only=alerts_only,
    )
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
