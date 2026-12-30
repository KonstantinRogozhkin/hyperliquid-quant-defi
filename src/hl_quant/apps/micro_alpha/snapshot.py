"""Liquidation-wall and funding snapshots the tick reads from disk or from its caller."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from hl_quant.apps.micro_alpha.accounting import _int_safe
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.hl_liquidation_and_funding_alpha import (
    CoinLiquidationCluster,
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)


def _to_dict(item: CoinLiquidationCluster | HourlyFundingMicroRow | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, (CoinLiquidationCluster, HourlyFundingMicroRow)):
        return asdict(item)
    return dict(item)


def default_snapshot_candidates(state_dir: Path) -> tuple[Path, ...]:
    """Return ordered default snapshot paths shared by scanner discovery and paper tick loading."""
    return (
        state_dir.parent / "hl_liq_funding" / "latest.json",
        state_dir.parent / "hl_liq_funding_alpha" / "snapshot.json",
        state_dir.parent / "hl_liq_funding" / "snapshot.json",
    )


def _load_snapshot(
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None,
    snapshot_path: Path | None,
    state_dir: Path,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    if snapshot is not None:
        if isinstance(snapshot, LiquidationAndFundingAlphaSnapshot):
            return (
                max(0, _int_safe(snapshot.observed_at_ms, 0)),
                [_to_dict(c) for c in snapshot.clusters],
                [_to_dict(f) for f in snapshot.funding_micro],
            )
        obs = max(0, _int_safe(snapshot.get("observed_at_ms"), 0))
        clusters = [_to_dict(c) for c in (snapshot.get("clusters") or []) if isinstance(c, (dict, CoinLiquidationCluster))]
        micro = [_to_dict(f) for f in (snapshot.get("funding_micro") or []) if isinstance(f, (dict, HourlyFundingMicroRow))]
        return obs, clusters, micro

    candidates = [snapshot_path] if snapshot_path is not None else list(default_snapshot_candidates(state_dir))
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = max(0, _int_safe(doc.get("observed_at_ms"), 0))
                    clusters = [_to_dict(c) for c in (doc.get("clusters") or []) if isinstance(c, dict)]
                    micro = [_to_dict(f) for f in (doc.get("funding_micro") or []) if isinstance(f, dict)]
                    return obs, clusters, micro
            except Exception as exc:
                note_degraded(__name__, "read_snapshot", exc)
                continue
    return 0, [], []


def _load_onchain_h2_clusters(
    state_dir: Path,
    onchain_snapshot_path: Path | None = None,
    *,
    now_ms: int = 0,
    max_age_hours: float = 2.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Load fresh 15m H2 whale liquidation walls from ``hl_onchain_events/latest_snapshot.json``."""
    path = (
        onchain_snapshot_path
        if onchain_snapshot_path is not None
        else (state_dir.parent / "hl_onchain_events" / "latest_snapshot.json")
    )
    if not path.is_file():
        return 0, []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return 0, []
    if not isinstance(doc, dict):
        return 0, []
    obs_ms = max(0, _int_safe(doc.get("observed_at_ms") or doc.get("ts_ms"), 0))
    if now_ms > 0 and obs_ms > 0 and max_age_hours > 0.0:
        age_h = (now_ms - obs_ms) / 3_600_000.0
        if age_h > max_age_hours or age_h < -0.5:
            return 0, []
    raw_events = doc.get("h2_events")
    if not isinstance(raw_events, list) or not raw_events:
        return obs_ms, []
    out: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip().upper()
        mark_px = as_float(ev.get("mark_px"), 0.0)
        if not coin or mark_px <= 0.0:
            continue
        long_0_5 = max(0.0, as_float(ev.get("long_0_5_usd"), 0.0))
        short_0_5 = max(0.0, as_float(ev.get("short_0_5_usd"), 0.0))
        if long_0_5 <= 0.0 and short_0_5 <= 0.0:
            continue
        long_0_2_opt = opt_finite_float(ev.get("long_liq_0_2_usd"))
        long_2_5_opt = opt_finite_float(ev.get("long_liq_2_5_usd"))
        short_0_2_opt = opt_finite_float(ev.get("short_liq_0_2_usd"))
        short_2_5_opt = opt_finite_float(ev.get("short_liq_2_5_usd"))
        has_side_dist = ("nearest_long_dist_pct" in ev) or ("nearest_short_dist_pct" in ev)
        near_l = opt_finite_float(ev.get("nearest_long_dist_pct"))
        near_s = opt_finite_float(ev.get("nearest_short_dist_pct"))
        if not has_side_dist:
            # Legacy snapshot without side-specific distances: only map nearest_wall_pct when a single side has walls;
            # never guess the side from notional when both long and short walls are present.
            wall_pct = opt_finite_float(ev.get("nearest_wall_pct"))
            if long_0_5 > 0.0 and short_0_5 <= 0.0:
                near_l = wall_pct
            elif short_0_5 > 0.0 and long_0_5 <= 0.0:
                near_s = wall_pct
        row_ts = max(obs_ms, _int_safe(ev.get("ts_ms"), 0))
        out.append(
            {
                "coin": coin,
                "mark_px": mark_px,
                "long_liq_0_2_usd": max(0.0, long_0_2_opt) if long_0_2_opt is not None else long_0_5,
                "long_liq_2_5_usd": max(0.0, long_2_5_opt) if long_2_5_opt is not None else 0.0,
                "short_liq_0_2_usd": max(0.0, short_0_2_opt) if short_0_2_opt is not None else short_0_5,
                "short_liq_2_5_usd": max(0.0, short_2_5_opt) if short_2_5_opt is not None else 0.0,
                "nearest_long_dist_pct": near_l,
                "nearest_short_dist_pct": near_s,
                "cascade_bias": as_float(ev.get("cascade_bias"), 0.0),
                "source": "hl_onchain_events",
                "observed_at_ms": row_ts,
            }
        )
    return obs_ms, out
