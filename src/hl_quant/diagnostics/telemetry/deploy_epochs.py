"""Post-deploy epoch comparison (``compute_deploy_epoch_comparison``).

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from functools import cache
import math
from pathlib import Path
from typing import Any

from hl_quant.common.env import build_sha as env_build_sha
from hl_quant.common.frames import string_records
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.diagnostics.standards import canonical_strategy_id, current_build_sha
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_FOLDERS,
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _opt_f,
    _read_json,
    _row_ts_ms,
)


# --------------------------------------------------------------------------- Wave 7 P0: Post-Deploy Epoch Comparison Engine

_EPOCH_EXTRA_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = (
    ("mm_as", "hl_mm_paper_queue"),
    ("metamodel", "hl_metamodel"),
)

_CLOSING_TRADE_ACTIONS = frozenset({"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT"})
_OPENING_TRADE_ACTIONS = frozenset({"OPEN", "SETTLEMENT_OPEN", "FILL"})
MAX_PRIOR_EPOCHS = 10


def _extract_trade_row_fee_usd(rec: dict[str, Any], *, has_open_rows: bool) -> float:
    """Extract non-negative fee/cost USD from a single ``trades.parquet`` row without double-counting."""
    act = str(rec.get("action") or "").strip().upper()
    if act in _OPENING_TRADE_ACTIONS:
        cand_keys = ("entry_fee_usd", "fee_usd", "cost_usd", "trade_cost_usd")
    elif act in _CLOSING_TRADE_ACTIONS or act == "PARTIAL_CLOSE":
        cand_keys = ("exit_fee_usd", "fee_usd", "cost_usd", "trade_cost_usd")
    else:
        cand_keys = ("fee_usd", "cost_usd", "trade_cost_usd", "exit_fee_usd", "entry_fee_usd")
    for k in cand_keys:
        val = _opt_f(rec.get(k))
        if val is not None:
            return abs(val)
    if not has_open_rows:
        for k_rt in ("round_trip_cost_usd", "costs_usd"):
            rt_val = _opt_f(rec.get(k_rt))
            if rt_val is not None:
                return abs(rt_val)
    return 0.0


def _compute_epoch_curve_metrics(
    points: list[tuple[int, float]],
) -> tuple[float, float, float | None, float]:
    """Return ``(net_pnl_usd, return_pct, realized_sharpe, max_dd_pct)`` from ``[(ts_ms, eq)]``."""
    if not points:
        return 0.0, 0.0, None, 0.0
    anchor_eq = float(points[0][1])
    end_eq = float(points[-1][1])
    net_pnl = end_eq - anchor_eq
    ret_pct = ((end_eq / anchor_eq) - 1.0) * 100.0 if anchor_eq > 0.0 else 0.0

    peak = 0.0
    max_dd = 0.0
    for _, eq in points:
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = ((peak - eq) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    rets: list[float] = []
    dt_hours_list: list[float] = []
    for idx in range(1, len(points)):
        t_prev, eq_prev = points[idx - 1]
        t_cur, eq_cur = points[idx]
        dt_h = (t_cur - t_prev) / 3_600_000.0
        if dt_h <= 0.0 or eq_prev <= 0.0:
            continue
        r = (eq_cur - eq_prev) / eq_prev
        if math.isfinite(r):
            rets.append(r)
            dt_hours_list.append(dt_h)

    sharpe: float | None = None
    if len(rets) >= 2:
        avg_dt_h = sum(dt_hours_list) / len(dt_hours_list)
        mu = sum(rets) / len(rets)
        var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
        sd = math.sqrt(max(var, 0.0))
        if sd > 1e-12:
            ppy = 8760.0 / max(avg_dt_h, 1e-6)
            raw_sh = (mu / sd) * math.sqrt(ppy)
            sharpe = round(max(-100.0, min(100.0, raw_sh)), 3)
        else:
            sharpe = 0.0

    return net_pnl, ret_pct, sharpe, max_dd


# Incremental expenses only. Overlay rebalances are included in rebalance_cost_usd.
# The reversible performance fee accrual is not another cash charge.
_FUND_FEE_FIELDS = (
    "fund_mgmt_fee_usd", "fund_crystallized_fee_usd", "fund_cta_turnover_usd", "fund_sleeve_fees_usd",
)


def _segment_finder(segments: list[dict[str, Any]]) -> Callable[[int, tuple[str, str]], dict[str, Any] | None]:
    """``find(trade_ms, (build_sha, config_hash))``: the epoch a trade belongs to.

    ``segments`` come from ticks in time order, so their starts and their ends are both sorted.
    """
    keys = [(s["build_sha"], s["config_hash"]) for s in segments]
    starts = [s["start_ms"] for s in segments]
    ends = [s["end_ms"] for s in segments]
    any_build = all(k == ("unknown", "unknown") for k in keys)

    @cache  # before the first tick or after the last one, the nearest epoch of a build does not depend on the time
    def nearest(key: tuple[str, str], before: bool) -> dict[str, Any] | None:
        same_key = [s for s, k in zip(segments, keys, strict=True) if k == key]
        if not same_key and (key == ("unknown", "unknown") or any_build):
            same_key = segments
        if not same_key:
            return None
        return min(same_key, key=lambda s: s["start_ms"] if before else -s["end_ms"])

    def find(t_ms: int, key: tuple[str, str]) -> dict[str, Any] | None:
        first, stop = bisect_left(ends, t_ms), bisect_right(starts, t_ms)
        if first < stop:  # inside these epochs; more than one only when they share a tick time
            return segments[next((i for i in range(stop - 1, first - 1, -1) if keys[i] == key), stop - 1)]
        if 0 < stop < len(segments):  # between two epochs: the later one, unless the trade names the earlier one
            return segments[stop - 1 if keys[stop] != key and keys[stop - 1] == key else stop]
        return nearest(key, stop == 0)

    return find


def _compute_sleeve_deploy_epochs(
    data_root: Path,
    folder: str,
    strategy_id: str,
    *,
    current_sha: str,
    min_epoch_hours: float,
) -> dict[str, Any] | None:
    """Segment a single sleeve's ``ticks.parquet`` & ``trades.parquet`` into contiguous deploy epochs."""
    sleeve_dir = data_root / folder
    ticks_df = _read_parquet_cached(sleeve_dir / "ticks.parquet")
    trades_df = _read_parquet_cached(sleeve_dir / "trades.parquet")
    st_doc = _read_json(sleeve_dir / "state.json") or {}

    tick_records: list[dict[str, Any]] = []
    if ticks_df is not None and not ticks_df.empty:
        ts_col = next((c for c in ("ts_ms", "tick_ms", "tick_hour_ms", "time_ms") if c in ticks_df.columns), None)
        eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in ticks_df.columns), None)
        if ts_col is not None and eq_col is not None:
            for row_idx, rec in enumerate(string_records(ticks_df)):
                ts_v = _opt_f(rec.get(ts_col))
                eq_v = _opt_f(rec.get(eq_col))
                if ts_v is None or ts_v <= 0.0 or eq_v is None:
                    continue
                sha = _clean_str(rec.get("build_sha"), default="unknown")
                cfg_h = _clean_str(rec.get("config_hash"), default="unknown")
                tick_fee = 0.0
                for fk in ("tick_costs_usd", "rebalance_cost_usd", "cost_pnl_usd", "fees_usd", "fee_usd"):
                    fv = _opt_f(rec.get(fk))
                    if fv is not None:
                        tick_fee = abs(fv)
                        break
                fund_costs = {}
                if strategy_id == "autopilot":
                    components = [_opt_f(rec.get(field)) for field in _FUND_FEE_FIELDS]
                    tick_fee += sum(max(0.0, cost) for cost in components if cost is not None)
                    fund_costs = {
                        "fee_coverage": rec.get("fund_fee_coverage_complete") is True
                        and _opt_f(rec.get("rebalance_cost_usd")) is not None
                        and all(cost is not None and cost >= 0 for cost in components),
                        "fund_sleeve_fees_usd": max(0.0, _f(rec.get("fund_sleeve_fees_usd"))),
                    }
                tick_closed = max(0, int(_f(rec.get("closed_count"))))
                cum_costs = _first_opt_f(rec.get("costs_usd"), rec.get("cum_maker_fees_usd"))
                cum_fills_raw = _opt_f(rec.get("fills_count"))
                start_cap_row = _opt_f(rec.get("starting_capital_usd"))
                tick_records.append(
                    {
                        "ts_ms": int(ts_v),
                        "row_idx": row_idx,
                        "eq": float(eq_v),
                        "build_sha": sha,
                        "config_hash": cfg_h,
                        "tick_fee_usd": tick_fee,
                        **fund_costs,
                        "cum_costs_usd": abs(cum_costs) if cum_costs is not None else None,
                        "cum_fills_count": max(0, int(cum_fills_raw)) if cum_fills_raw is not None else None,
                        "starting_capital_usd": start_cap_row,
                        "capital_reset": bool(rec.get("capital_reset")),
                        "tick_closed_count": tick_closed,
                    }
                )
            tick_records.sort(key=lambda r: (r["ts_ms"], r["row_idx"]))

    trade_records: list[dict[str, Any]] = []
    if trades_df is not None and not trades_df.empty:
        for row_idx, rec in enumerate(string_records(trades_df)):
            ts_ms = _row_ts_ms(rec)
            if ts_ms <= 0:
                continue
            sha = _clean_str(rec.get("build_sha"), default="unknown")
            cfg_h = _clean_str(rec.get("config_hash"), default="unknown")
            trade_records.append(
                {
                    "ts_ms": ts_ms,
                    "row_idx": row_idx,
                    "build_sha": sha,
                    "config_hash": cfg_h,
                    "rec": rec,
                }
            )
        trade_records.sort(key=lambda r: (r["ts_ms"], r["row_idx"]))

    if not tick_records and not trade_records:
        return None

    # Build contiguous epoch segments from ticks (preferred) or trades (fallback).
    segments: list[dict[str, Any]] = []
    if tick_records:
        for i, tk in enumerate(tick_records):
            key = (tk["build_sha"], tk["config_hash"])
            if not segments or (segments[-1]["build_sha"], segments[-1]["config_hash"]) != key:
                prev_tk = tick_records[i - 1] if i > 0 else None
                segments.append(
                    {
                        "build_sha": tk["build_sha"],
                        "config_hash": tk["config_hash"],
                        "start_ms": tk["ts_ms"],
                        "end_ms": tk["ts_ms"],
                        "ticks": [tk],
                        "trades": [],
                        "prev_ts_ms": prev_tk["ts_ms"] if prev_tk is not None else None,
                        "prev_eq": prev_tk["eq"] if prev_tk is not None else None,
                        "prev_cum_costs_usd": prev_tk.get("cum_costs_usd") if prev_tk is not None else None,
                        "prev_cum_fills_count": prev_tk.get("cum_fills_count") if prev_tk is not None else None,
                        "prev_starting_capital_usd": prev_tk.get("starting_capital_usd") if prev_tk is not None else None,
                    }
                )
            else:
                seg = segments[-1]
                seg["ticks"].append(tk)
                seg["end_ms"] = tk["ts_ms"]

        # Assign every trade row deterministically to its execution epoch segment.
        # Inherited positions (e.g. XS sleeves) can preserve their opening build_sha on later
        # CLOSE/REBALANCE rows; therefore execution-timestamp containment takes precedence over
        # position-origin build_sha equality.
        find_segment = _segment_finder(segments)
        for tr in trade_records:
            target_seg = find_segment(tr["ts_ms"], (tr["build_sha"], tr["config_hash"]))
            if target_seg is not None:
                target_seg["trades"].append(tr["rec"])
    else:
        for tr in trade_records:
            key = (tr["build_sha"], tr["config_hash"])
            rec = tr["rec"]
            opened_v = int(_f(rec.get("opened_ms") or rec.get("entry_ms"), 0.0))
            eff_start = opened_v if (0 < opened_v < tr["ts_ms"]) else tr["ts_ms"]
            if not segments or (segments[-1]["build_sha"], segments[-1]["config_hash"]) != key:
                segments.append(
                    {
                        "build_sha": tr["build_sha"],
                        "config_hash": tr["config_hash"],
                        "start_ms": eff_start,
                        "end_ms": tr["ts_ms"],
                        "ticks": [],
                        "trades": [rec],
                        "prev_ts_ms": None,
                        "prev_eq": None,
                        "prev_cum_costs_usd": None,
                    }
                )
            else:
                seg = segments[-1]
                seg["trades"].append(rec)
                seg["start_ms"] = min(seg["start_ms"], eff_start)
                seg["end_ms"] = max(seg["end_ms"], tr["ts_ms"])

    start_cap_fallback = max(_f(st_doc.get("starting_capital_usd"), 0.0), 0.0)
    min_h = max(0.0, float(min_epoch_hours))

    evaluated_epochs: list[dict[str, Any]] = []
    for seg_idx, seg in enumerate(segments):
        s_ms = int(seg["start_ms"])
        e_ms = int(seg["end_ms"])
        dur_h = max(0.0, (e_ms - s_ms) / 3_600_000.0)
        seg_ticks: list[dict[str, Any]] = seg["ticks"]
        seg_trades: list[dict[str, Any]] = seg["trades"]

        # Trades & fees accounting
        open_like = [r for r in seg_trades if str(r.get("action") or "").strip().upper() in _OPENING_TRADE_ACTIONS]
        close_like = [r for r in seg_trades if str(r.get("action") or "").strip().upper() in _CLOSING_TRADE_ACTIONS]
        # Completed deals only: rebalances, top-ups, quotes and the H2 entry ``FILL`` are not trades. The metamodel
        # ledger has no ``action`` column; each of its rows is one trade.
        trades_count = len(close_like) or sum(1 for r in seg_trades if not str(r.get("action") or "").strip())
        has_open_rows = bool(open_like)
        fees_usd = sum(_extract_trade_row_fee_usd(r, has_open_rows=has_open_rows) for r in seg_trades)

        valuation_dur_h = dur_h
        if seg_ticks:
            prev_eq = seg.get("prev_eq")
            prev_ts = seg.get("prev_ts_ms")
            first_cap = seg_ticks[0].get("starting_capital_usd")
            prev_cap = seg.get("prev_starting_capital_usd")
            explicit_reset = bool(seg_ticks[0].get("capital_reset")) or (
                first_cap is not None
                and prev_cap is not None
                and float(prev_cap) > 0.0
                and abs(float(first_cap) - float(prev_cap)) / float(prev_cap) > 1e-6
            )
            used_prev_anchor = False
            points: list[tuple[int, float]] = []
            if prev_eq is not None and float(prev_eq) > 0.0 and not explicit_reset:
                anchor_ts = int(prev_ts) if (prev_ts is not None and int(prev_ts) < int(seg_ticks[0]["ts_ms"])) else int(seg_ticks[0]["ts_ms"])
                points.append((anchor_ts, float(prev_eq)))
                used_prev_anchor = True
            for tk in seg_ticks:
                points.append((int(tk["ts_ms"]), float(tk["eq"])))
            net_pnl_usd, ret_pct, sharpe, max_dd_pct = _compute_epoch_curve_metrics(points)
            if len(points) >= 2:
                valuation_dur_h = max(0.0, (points[-1][0] - points[0][0]) / 3_600_000.0)

            tick_fees = sum(float(t["tick_fee_usd"]) for t in seg_ticks)
            cum_vals = [float(t["cum_costs_usd"]) for t in seg_ticks if t.get("cum_costs_usd") is not None]
            has_epoch_local_cum_costs = False
            cum_tick_fees = 0.0
            if cum_vals:
                prev_cum_c = seg.get("prev_cum_costs_usd")
                if used_prev_anchor and prev_cum_c is not None:
                    anchor_cum_c = float(prev_cum_c)
                    has_epoch_local_cum_costs = True
                elif len(cum_vals) >= 2:
                    anchor_cum_c = cum_vals[0]
                    has_epoch_local_cum_costs = True
                else:
                    anchor_cum_c = cum_vals[0]
                cum_tick_fees = max(0.0, cum_vals[-1] - anchor_cum_c)
            if strategy_id == "autopilot" and tick_fees > 0:
                fees_usd = tick_fees
            elif has_epoch_local_cum_costs:
                # Prefer epoch-local cumulative tick-cost deltas (e.g. Listing Short ticks.costs_usd)
                # over round-trip close-trade costs that include entry fees paid in a prior epoch.
                fees_usd = cum_tick_fees
            elif fees_usd <= 1e-12 and tick_fees > 0.0:
                fees_usd = tick_fees
            if trades_count == 0:
                cum_fills_vals = [int(t["cum_fills_count"]) for t in seg_ticks if t.get("cum_fills_count") is not None]
                if cum_fills_vals:
                    prev_cum_f = seg.get("prev_cum_fills_count")
                    if used_prev_anchor and prev_cum_f is not None:
                        anchor_fills = int(prev_cum_f)
                    elif len(cum_fills_vals) >= 2:
                        anchor_fills = cum_fills_vals[0]
                    else:
                        anchor_fills = 0
                    trades_count = max(0, cum_fills_vals[-1] - anchor_fills)
                else:
                    trades_count = sum(int(t["tick_closed_count"]) for t in seg_ticks)
        else:
            pnl_rows = close_like if close_like else seg_trades
            tr_pnls = [
                _f(_first_opt_f(r.get("final_net_pnl_usd"), r.get("net_pnl_usd"), r.get("pnl_usd")), 0.0)
                for r in pnl_rows
            ]
            net_pnl_usd = sum(tr_pnls)
            if start_cap_fallback > 0.0:
                cur_eq = start_cap_fallback
                pts_tr: list[tuple[int, float]] = [(s_ms, cur_eq)]
                for r_row, p_val in zip(pnl_rows, tr_pnls, strict=False):
                    cur_eq += p_val
                    pts_tr.append((_row_ts_ms(r_row) or e_ms, cur_eq))
                _, ret_pct, sharpe, max_dd_pct = _compute_epoch_curve_metrics(pts_tr)
            else:
                ret_pct = 0.0
                sharpe = None
                max_dd_pct = 0.0

        meets_min = dur_h >= max(min_h - (5.0 / 3600.0), 1e-9) if min_h > 0.0 else (dur_h > 0.0)
        if meets_min and valuation_dur_h > 0.0:
            raw_apr = ret_pct * (8760.0 / valuation_dur_h)
            ann_apr: float | None = round(max(-9999.0, min(9999.0, raw_apr)), 2)
        else:
            ann_apr = None

        gross_pnl_usd = net_pnl_usd + fees_usd
        if fees_usd <= 1e-12:
            fee_to_gross: float | None = 0.0
        elif gross_pnl_usd > 1e-9:
            fee_to_gross = round(min(999.0, fees_usd / gross_pnl_usd), 4)
        else:
            fee_to_gross = None

        fund_fees = {}
        if strategy_id == "autopilot":
            fund_fees = {
                "fees_coverage_complete": bool(seg_ticks) and all(t["fee_coverage"] for t in seg_ticks),
                "attributed_sleeve_fees_usd": round(sum(t["fund_sleeve_fees_usd"] for t in seg_ticks), 4),
            }
        evaluated_epochs.append(
            {
                "epoch_index": seg_idx,
                "epoch_key": f"{seg['build_sha']}:{seg['config_hash']}",
                "build_sha": seg["build_sha"],
                "config_hash": seg["config_hash"],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "start_utc": _fmt_utc(s_ms),
                "end_utc": _fmt_utc(e_ms),
                "duration_hours": round(dur_h, 3),
                "meets_min_duration": meets_min,
                "ticks_count": len(seg_ticks),
                "net_pnl_usd": round(net_pnl_usd, 4),
                "return_pct": round(ret_pct, 4),
                "annualized_apr_pct": ann_apr,
                "realized_sharpe": sharpe,
                "max_dd_pct": round(max_dd_pct, 4),
                "trades_count": int(trades_count),
                "fees_usd": round(fees_usd, 4),
                **fund_fees,
                "fee_to_gross_ratio": fee_to_gross,
            }
        )

    # Identify current_epoch ONLY when the latest contiguous segment matches current_sha.
    # After a rollback (A -> B -> A) before any post-rollback tick under A, the final
    # segment belongs to B, so we must NOT resurrect the stale pre-B segment of A.
    cur_idx: int | None = None
    if current_sha and current_sha != "unknown" and evaluated_epochs:
        if str(evaluated_epochs[-1].get("build_sha") or "").strip() == current_sha:
            cur_idx = len(evaluated_epochs) - 1

    current_epoch = evaluated_epochs[cur_idx] if cur_idx is not None else None
    raw_priors = [ep for idx, ep in enumerate(evaluated_epochs) if idx != cur_idx]
    all_prior_epochs = [ep for ep in raw_priors if ep["duration_hours"] >= min_h - 1e-9]
    filtered_short_count = len(raw_priors) - len(all_prior_epochs)
    # Short epochs are left out of the list only. A deploy that lived for one hourly tick lasts 0 h here, and
    # without its P&L the totals would not add up to the NAV.
    prior_totals = {
        "net_pnl_usd": round(sum(_f(ep.get("net_pnl_usd")) for ep in raw_priors), 4),
        "fees_usd": round(sum(_f(ep.get("fees_usd")) for ep in raw_priors), 4),
        "trades_count": sum(int(_f(ep.get("trades_count"))) for ep in raw_priors),
        "count": len(raw_priors),
    }
    prior_epochs = all_prior_epochs[-MAX_PRIOR_EPOCHS:] if len(all_prior_epochs) > MAX_PRIOR_EPOCHS else all_prior_epochs
    prior_truncated_count = len(all_prior_epochs) - len(prior_epochs)

    if current_epoch is not None and prior_epochs:
        prior_ref = prior_epochs[-1]
        apr_delta = (
            round(current_epoch["annualized_apr_pct"] - prior_ref["annualized_apr_pct"], 2)
            if (current_epoch["annualized_apr_pct"] is not None and prior_ref["annualized_apr_pct"] is not None)
            else None
        )
        dd_delta = round(current_epoch["max_dd_pct"] - prior_ref["max_dd_pct"], 4)
        fee_ratio_delta = (
            round(current_epoch["fee_to_gross_ratio"] - prior_ref["fee_to_gross_ratio"], 4)
            if (current_epoch["fee_to_gross_ratio"] is not None and prior_ref["fee_to_gross_ratio"] is not None)
            else None
        )
        sharpe_delta = (
            round(current_epoch["realized_sharpe"] - prior_ref["realized_sharpe"], 3)
            if (current_epoch["realized_sharpe"] is not None and prior_ref["realized_sharpe"] is not None)
            else None
        )
        epoch_delta: dict[str, Any] = {
            "apr_delta_pct": apr_delta,
            "dd_delta_pct": dd_delta,
            "fee_ratio_delta": fee_ratio_delta,
            "net_pnl_delta_usd": round(current_epoch["net_pnl_usd"] - prior_ref["net_pnl_usd"], 4),
            "return_delta_pct": round(current_epoch["return_pct"] - prior_ref["return_pct"], 4),
            "sharpe_delta": sharpe_delta,
            "prior_build_sha": prior_ref["build_sha"],
            "prior_config_hash": prior_ref["config_hash"],
        }
    else:
        epoch_delta = {
            "apr_delta_pct": None,
            "dd_delta_pct": None,
            "fee_ratio_delta": None,
            "net_pnl_delta_usd": None,
            "return_delta_pct": None,
            "sharpe_delta": None,
            "prior_build_sha": None,
            "prior_config_hash": None,
        }

    out_ep: dict[str, Any] = {
        "strategy_id": canonical_strategy_id(strategy_id) or strategy_id,
        "current_epoch": current_epoch,
        "prior_epochs": prior_epochs,
        "filtered_short_epochs_count": filtered_short_count,
        "epoch_delta_vs_prior": epoch_delta,
    }
    if prior_truncated_count > 0:
        out_ep["prior_epochs_truncated_count"] = prior_truncated_count
        out_ep["prior_epochs_total_count"] = len(all_prior_epochs)
    out_ep["_prior_totals"] = prior_totals
    return out_ep


def compute_deploy_epoch_comparison(
    data_root: Path,
    *,
    min_epoch_hours: float = 1.0,
    build_sha: str | None = None,
) -> dict[str, Any]:
    """Segment every sleeve's tick & trade history by ``(build_sha, config_hash)`` deploy epochs.

    Separates ``current_epoch`` (matching ``current_build_sha()``) from ``prior_epochs`` and
    returns per-sleeve metrics plus a portfolio-level post-deploy cleanliness summary so
    operators never conflate legacy pre-fix P&L with post-deploy performance.
    """
    eff_min_hours = max(0.0, float(min_epoch_hours)) if math.isfinite(float(min_epoch_hours)) else 1.0
    api_sha = str(build_sha).strip() if (build_sha and str(build_sha).strip()) else None
    ep_doc = _read_json(data_root / "deploy_epoch.json") or {}
    worker_doc = _read_json(data_root / "hl_worker_status.json") or {}
    doc_sha = str(ep_doc.get("build_sha") or "").strip()
    worker_sha = str(worker_doc.get("build_sha") or "").strip()
    env_sha = env_build_sha("")
    # Align priority with resolve_deploy_epoch: worker/deploy_epoch SHA is authoritative for data ticks;
    # keep backend build_sha separately as api_build_sha.
    cur_sha = doc_sha or worker_sha or api_sha or env_sha or current_build_sha() or "dev"
    eff_api_sha = api_sha or (env_sha if env_sha else None)

    sleeves_out: dict[str, Any] = {}
    for strat, folder in list(_STRATEGY_FOLDERS.items()) + list(_EPOCH_EXTRA_SLEEVE_FOLDERS):
        sleeve_ep = _compute_sleeve_deploy_epochs(
            data_root,
            folder,
            strat,
            current_sha=cur_sha,
            min_epoch_hours=eff_min_hours,
        )
        if sleeve_ep is not None:
            sleeves_out[strat] = sleeve_ep

    autopilot_ep = _compute_sleeve_deploy_epochs(
        data_root,
        "hl_autopilot",
        "autopilot",
        current_sha=cur_sha,
        min_epoch_hours=eff_min_hours,
    )

    # Aggregate portfolio summary across capital-eligible production sleeves (never double-counting
    # autopilot and excluding unallocated Sandbox/experimental sleeves while keeping their per-sleeve
    # diagnostics visible under ``sleeves``).
    from hl_quant.analytics._shared import _effective_experimental_analytics_ids

    exp_ids = _effective_experimental_analytics_ids(data_root)
    _exp_alias = {"mm_as": "mm_paper_queue"}
    eligible_sleeves_out = [
        ep
        for s_name, ep in sleeves_out.items()
        if _exp_alias.get(s_name, s_name) not in exp_ids
    ]
    excluded_experimental_sleeves = sorted(
        s_name
        for s_name in sleeves_out
        if _exp_alias.get(s_name, s_name) in exp_ids
    )
    # Prefer Autopilot as the authoritative portfolio-level source for P&L and fees when
    # available (preserving Crisis-CTA, Tier-0, HLP, yield-stack returns, and capital weights),
    # while aggregating active sleeve counts, trade counts, and epoch duration across
    # eligible sleeves so portfolio_summary never reports active_sleeves=1 / trades=0 / hours=0.
    pnl_sources = [autopilot_ep] if autopilot_ep is not None else eligible_sleeves_out
    activity_sources = eligible_sleeves_out if eligible_sleeves_out else pnl_sources

    cur_net_pnl = 0.0
    prior_net_pnl = 0.0
    cur_fees = 0.0
    prior_fees = 0.0
    for s_ep in pnl_sources:
        cur = s_ep.get("current_epoch")
        if isinstance(cur, dict):
            cur_net_pnl += _f(cur.get("net_pnl_usd"))
            cur_fees += _f(cur.get("fees_usd"))
        pt = s_ep.get("_prior_totals")
        if isinstance(pt, dict):
            prior_net_pnl += _f(pt.get("net_pnl_usd"))
            prior_fees += _f(pt.get("fees_usd"))
        else:
            for pr in s_ep.get("prior_epochs") or []:
                if isinstance(pr, dict):
                    prior_net_pnl += _f(pr.get("net_pnl_usd"))
                    prior_fees += _f(pr.get("fees_usd"))

    cur_trades = 0
    prior_trades = 0
    cur_hours_list: list[float] = []
    active_cur_sleeves = 0
    sleeves_with_priors = 0
    for s_ep in activity_sources:
        cur = s_ep.get("current_epoch")
        if isinstance(cur, dict):
            active_cur_sleeves += 1
            cur_trades += int(_f(cur.get("trades_count")))
            cur_hours_list.append(_f(cur.get("duration_hours")))
        pt = s_ep.get("_prior_totals")
        if isinstance(pt, dict):
            if int(_f(pt.get("count"))) > 0:
                sleeves_with_priors += 1
                prior_trades += int(_f(pt.get("trades_count")))
        else:
            priors = s_ep.get("prior_epochs") or []
            if priors:
                sleeves_with_priors += 1
                for pr in priors:
                    if isinstance(pr, dict):
                        prior_trades += int(_f(pr.get("trades_count")))
    for s_ep in sleeves_out.values():
        s_ep.pop("_prior_totals", None)
    if autopilot_ep is not None:
        autopilot_ep.pop("_prior_totals", None)
    if autopilot_ep is not None and isinstance(autopilot_ep.get("current_epoch"), dict):
        ap_h = _f(autopilot_ep["current_epoch"].get("duration_hours"))
        if ap_h > 0.0:
            cur_hours_list.append(ap_h)

    cur_epoch_hours = round(max(cur_hours_list), 3) if cur_hours_list else 0.0
    is_clean = bool(cur_epoch_hours >= 24.0)

    # A sleeve trades its own reference account. Its full fees are not a fund expense.
    sleeve_fees = sum(
        _f(epoch.get("fees_usd"))
        for sleeve in eligible_sleeves_out
        if isinstance(epoch := sleeve.get("current_epoch"), dict)
    )
    fund_epoch = (autopilot_ep or {}).get("current_epoch")
    if autopilot_ep is None:
        coverage = "sleeves_only"
    elif not isinstance(fund_epoch, dict):
        coverage = "pending_fund_tick"
    else:
        coverage = "complete" if fund_epoch.get("fees_coverage_complete") else "partial"

    portfolio_summary = {
        "current_build_sha": cur_sha,
        "api_build_sha": eff_api_sha,
        "current_epoch_hours": cur_epoch_hours,
        "current_epoch_net_pnl_usd": round(cur_net_pnl, 4),
        "prior_epochs_net_pnl_usd": round(prior_net_pnl, 4),
        "current_epoch_fees_usd": round(cur_fees, 4),
        "current_epoch_fee_coverage": coverage,
        "current_epoch_sleeves_fees_usd": round(sleeve_fees, 4),
        "current_epoch_attributed_sleeve_fees_usd": (fund_epoch or {}).get("attributed_sleeve_fees_usd"),
        "prior_epochs_fees_usd": round(prior_fees, 4),
        "current_epoch_trades_count": cur_trades,
        "prior_epochs_trades_count": prior_trades,
        "active_sleeves_in_current_epoch": active_cur_sleeves,
        "sleeves_with_prior_epochs": sleeves_with_priors,
        "excluded_experimental_sleeves": excluded_experimental_sleeves,
        "is_clean_post_deploy_sample": is_clean,
    }

    return {
        "current_build_sha": cur_sha,
        "api_build_sha": eff_api_sha,
        "min_epoch_hours": eff_min_hours,
        "current_epoch_hours": cur_epoch_hours,
        "current_epoch_net_pnl_usd": round(cur_net_pnl, 4),
        "prior_epochs_net_pnl_usd": round(prior_net_pnl, 4),
        "is_clean_post_deploy_sample": is_clean,
        "portfolio_summary": portfolio_summary,
        "sleeves": sleeves_out,
        **({"autopilot": autopilot_ep} if autopilot_ep is not None else {}),
    }
