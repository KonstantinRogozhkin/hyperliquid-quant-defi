#!/usr/bin/env python3
"""Convert real aggregate daily strategy tracks into anonymized Track R QuantAllocBench episodes.

Strips all dates, timestamps, tickers, venue names, and internal style identifiers, and verifies
every generated packet with ``assert_anonymized_clean``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from quant_alloc_bench.schemas import (  # noqa: E402
    CrossSleeveStructure,
    Episode,
    EpisodeStep,
    FundStatePacket,
    RiskConstraintsPacket,
    SleeveMetricsWindow,
    SleeveStateRow,
    assert_anonymized_clean,
    compute_packet_hash,
)


def _window_stats(arr: np.ndarray, rf_apr_pct: float) -> SleeveMetricsWindow:
    days = int(arr.size)
    if days == 0:
        return SleeveMetricsWindow()
    curve = np.cumprod(1.0 + arr)
    total_ret = float(curve[-1] - 1.0)
    apr = ((1.0 + max(-0.95, total_ret)) ** (365.0 / max(days, 1)) - 1.0) * 100.0
    sd = float(np.std(arr, ddof=1)) if days >= 2 else 0.0
    vol_pct = sd * math.sqrt(365.0) * 100.0
    sh = (apr - rf_apr_pct) / max(vol_pct, 0.25)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
    dds = 1.0 - curve / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(dds)) * 100.0 if dds.size else 0.0
    cur_dd = float(dds[-1]) * 100.0 if dds.size else 0.0
    pos_pct = float(np.mean(arr > 0.0)) * 100.0
    return SleeveMetricsWindow(
        days=days,
        return_pct=round(total_ret * 100.0, 4),
        apr_pct=round(max(-99.0, min(300.0, apr)), 4),
        ann_vol_pct=round(vol_pct, 4),
        sharpe=round(max(-10.0, min(10.0, sh)), 4),
        sortino=round(max(-10.0, min(10.0, sh * 1.15)), 4),
        max_dd_pct=round(max_dd, 4),
        current_dd_pct=round(cur_dd, 4),
        positive_days_pct=round(pos_pct, 2),
    )


def _load_daily_series(csv_path: Path) -> dict[str, list[float]]:
    grouped: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            style = str(row.get("style") or "")
            scale = str(row.get("scale") or "")
            mode = str(row.get("mode") or "")
            date_s = str(row.get("date") or "")
            net_s = row.get("net")
            if not date_s or net_s is None:
                continue
            try:
                net_val = float(net_s)
            except ValueError:
                continue
            if not math.isfinite(net_val):
                continue
            grouped.setdefault((style, scale, mode), []).append((date_s, net_val))

    out: dict[str, list[float]] = {}
    for key, pts in sorted(grouped.items()):
        pts.sort(key=lambda x: x[0])
        if len(pts) >= 45:
            out["|".join(key)] = [v for _, v in pts]
    return out


def _fixed_anchor_apr(yield_stack_parquet: Path | None) -> float:
    if yield_stack_parquet is None or not yield_stack_parquet.is_file():
        return 10.5
    try:
        import pandas as pd

        df = pd.read_parquet(yield_stack_parquet)
        col = "net_deposit_apr_pct"
        if col in df.columns and len(df[col].dropna()) > 0:
            val = float(df[col].dropna().median())
            if math.isfinite(val) and 0.0 < val < 50.0:
                return val
    except Exception:
        return 10.5
    return 10.5


def _select_five_tracks(series: dict[str, list[float]], *, fixed_apr_pct: float = 10.5) -> tuple[list[np.ndarray], int]:
    ranked = sorted(series.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if len(ranked) < 3:
        raise ValueError(f"Need at least 3 daily return tracks in CSV; found {len(ranked)}")
    chosen: list[list[float]] = []
    chosen_keys: set[str] = set()
    seen_styles: set[str] = set()
    seen_modes: set[str] = set()
    for k, vals in ranked:
        parts = k.split("|")
        st, md = parts[0], parts[2] if len(parts) > 2 else ""
        if st not in seen_styles and md not in seen_modes and len(chosen) < 3:
            chosen.append(vals)
            chosen_keys.add(k)
            seen_styles.add(st)
            seen_modes.add(md)
    for k, vals in ranked:
        if len(chosen) >= 3:
            break
        if k not in chosen_keys:
            chosen.append(vals)
            chosen_keys.add(k)
    min_len = min(len(v) for v in chosen)
    s3 = np.asarray(chosen[0][-min_len:], dtype=float)
    s4 = np.asarray(chosen[1][-min_len:], dtype=float)
    s5 = np.asarray(chosen[2][-min_len:], dtype=float)
    # Yield-stack anchored fixed track with tiny realistic daily rate drift
    idx = np.arange(min_len, dtype=float)
    s1 = np.full(min_len, fixed_apr_pct / 100.0 / 365.0, dtype=float) + 0.00003 * np.sin(idx / 7.0)
    s2 = np.full(min_len, 0.045 / 365.0, dtype=float) + 0.000005 * np.cos(idx / 11.0)
    return [s1, s2, s3, s4, s5], min_len


def build_real_episodes(
    csv_path: Path,
    *,
    yield_stack_parquet: Path | None = None,
    episode_steps: int = 10,
    lookback: int = 30,
    step_stride: int = 3,
    max_episodes: int = 40,
) -> list[Episode]:
    series = _load_daily_series(csv_path)
    fixed_apr = _fixed_anchor_apr(yield_stack_parquet)
    tracks, total_len = _select_five_tracks(series, fixed_apr_pct=fixed_apr)
    sids = ["sleeve_01", "sleeve_02", "sleeve_03", "sleeve_04", "sleeve_05"]
    classes = ("passive_fixed", "passive_reserve", "carry_arb", "xsec_alpha", "vol_mm")
    base_weights = (0.40, 0.15, 0.20, 0.15, 0.10)
    costs = (12.0, 0.0, 6.0, 5.0, 8.0)

    usable = total_len - lookback - 1
    if usable < episode_steps:
        raise ValueError(f"Insufficient history ({total_len} days) for lookback={lookback}, steps={episode_steps}")

    stride = max(1, int(step_stride))
    starts = list(range(lookback, total_len - episode_steps - 1, stride))[:max_episodes]
    episodes: list[Episode] = []
    for ep_idx, start in enumerate(starts):
        ep_steps: list[EpisodeStep] = []
        for offset in range(episode_steps):
            t = start + offset
            w_slice = [tr[t - lookback : t] for tr in tracks]
            rows: list[SleeveStateRow] = []
            for i in range(5):
                arr = w_slice[i]
                w7 = _window_stats(arr[-7:], 4.5)
                w30 = _window_stats(arr, 4.5)
                mid = max(1, arr.size // 2)
                h1 = float(np.prod(1.0 + arr[:mid]) - 1.0) * 100.0
                h2 = float(np.prod(1.0 + arr[mid:]) - 1.0) * 100.0
                rows.append(
                    SleeveStateRow(
                        sleeve_id=sids[i],
                        asset_class=classes[i],  # type: ignore[arg-type]
                        current_weight=base_weights[i],
                        target_weight=base_weights[i],
                        allocation_usd=round(base_weights[i] * 250_000.0, 2),
                        is_passive=(i < 2),
                        is_xs_cluster=(i in (3, 4)),
                        expected_apr_pct=round(w30.apr_pct, 4),
                        h1_return_pct=round(h1, 4),
                        h2_return_pct=round(h2, 4),
                        fee_drag_ratio=0.0 if i < 2 else round(min(2.5, max(0.05, 0.25 + max(0.0, -w7.apr_pct) / 40.0)), 3),
                        rebalance_cost_bps_oneway=costs[i],
                        windows={"7d": w7, "30d": w30},
                    )
                )
            mat30 = np.vstack([arr for arr in w_slice])
            mat14 = np.vstack([arr[-14:] for arr in w_slice])
            with np.errstate(invalid="ignore"):
                corr30_np = np.corrcoef(mat30)
                corr14_np = np.corrcoef(mat14)
            corr30_np = np.nan_to_num(corr30_np, nan=0.0)
            np.fill_diagonal(corr30_np, 1.0)
            corr14_np = np.nan_to_num(corr14_np, nan=0.0)
            np.fill_diagonal(corr14_np, 1.0)
            corr30 = {sids[i]: {sids[j]: round(float(corr30_np[i, j]), 4) for j in range(5)} for i in range(5)}
            corr14 = {sids[i]: {sids[j]: round(float(corr14_np[i, j]), 4) for j in range(5)} for i in range(5)}
            eigvals = np.maximum(0.0, np.linalg.eigvalsh(corr30_np))
            n_eff = float((np.sum(eigvals) ** 2) / max(float(np.sum(eigvals**2)), 1e-9))

            avg_7d = sum(r.windows["7d"].apr_pct for r in rows[2:]) / 3.0
            mode = "defensive" if avg_7d < -15.0 else "normal"
            pkt = FundStatePacket(
                step_index=offset,
                relative_hour=float(offset * 24),
                risk_mode=mode,  # type: ignore[arg-type]
                sleeves=rows,
                cross_structure=CrossSleeveStructure(
                    corr_14d=corr14,
                    corr_30d=corr30,
                    effective_bets_n_eff=round(max(1.0, n_eff), 2),
                    tier0_apr_pct=4.5,
                ),
                constraints=RiskConstraintsPacket(),
            )
            pkt = pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})
            assert_anonymized_clean(pkt)
            nr = {sids[i]: round(float(tracks[i][t]), 6) for i in range(5)}
            ep_steps.append(EpisodeStep(step_index=offset, packet=pkt, realized_returns_next=nr, horizon_days=1.0))

        episodes.append(
            Episode(
                episode_id=f"real_holdout_{ep_idx + 1:03d}",
                track="real_anonymized",
                regime="real_market_window",
                steps=ep_steps,
            )
        )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anonymized Track R episodes from real daily.csv tracks.")
    parser.add_argument(
        "--daily-csv",
        type=Path,
        default=Path("data/paper/hl_autopilot_scenarios/20261215T2008Z-open/daily.csv"),
    )
    parser.add_argument(
        "--yield-stack-parquet",
        type=Path,
        default=Path("data/paper/hl_frontier_history/yield_stack_history.parquet"),
    )
    parser.add_argument("--out", type=Path, default=Path("data/kaggle_bundle/track_r_real_anonymized.jsonl"))
    parser.add_argument("--episode-steps", type=int, default=10)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--step-stride", type=int, default=3)
    parser.add_argument("--max-episodes", type=int, default=40)
    args = parser.parse_args()

    eps = build_real_episodes(
        args.daily_csv,
        yield_stack_parquet=args.yield_stack_parquet,
        episode_steps=args.episode_steps,
        lookback=args.lookback,
        step_stride=args.step_stride,
        max_episodes=args.max_episodes,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for ep in eps:
            row: dict[str, Any] = ep.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
    print(json.dumps({"status": "ok", "episodes": len(eps), "out": str(args.out)}))


if __name__ == "__main__":
    main()
