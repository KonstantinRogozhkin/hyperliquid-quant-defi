"""Daily equity curves, the forecast fan, drawdown and open Testnet lots, computed from the books' ledgers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.analytics._shared import is_dry_run_audit_rec
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import lenient_float as _sf, strict_float
from hl_quant.portfolio.compare_equity import testnet_daily_equity
from hl_quant.portfolio.sleeve_ledger_costs import _TS_COL_CANDIDATES


def _testnet_open_lot_stats(fills_df: pd.DataFrame | None, now_ms: int) -> dict[str, tuple[float | None, float]]:
    """Compute ``{coin: (hours_held, open_lot_fees_usd)}`` since the latest flat-to-open transition."""
    if fills_df is None or fills_df.empty or "coin" not in fills_df.columns:
        return {}
    ts_col = next((c for c in ("time_ms", "time", "ts_ms") if c in fills_df.columns), None)
    if ts_col is None:
        return {}
    work = fills_df.copy()
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work = work.dropna(subset=["_ts"]).sort_values("_ts")
    out: dict[str, tuple[float | None, float]] = {}
    for coin, grp in work.groupby("coin"):
        opened_ts: float | None = None
        lot_fees = 0.0
        for row in grp.to_dict("records"):
            start_pos = _sf(row.get("startPosition"), 0.0)
            sz = abs(_sf(row.get("sz"), 0.0))
            side = str(row.get("side") or "").upper()
            signed_fill = sz if side in ("B", "BUY") else (-sz if side in ("A", "S", "SELL") else 0.0)
            end_pos = start_pos + signed_fill
            fee_abs = abs(_sf(row.get("fee"), 0.0))
            t_val = float(row["_ts"])
            if abs(end_pos) <= 1e-9:
                opened_ts = None
                lot_fees = 0.0
            elif abs(start_pos) <= 1e-9 or (start_pos * end_pos < 0.0):
                opened_ts = t_val
                lot_fees = fee_abs
            else:
                if opened_ts is None:
                    opened_ts = t_val
                lot_fees += fee_abs
        if opened_ts is not None and opened_ts > 0:
            hrs = max(0.0, (now_ms - opened_ts) / 3_600_000.0) if now_ms > opened_ts else 0.0
            out[str(coin)] = (round(hrs, 1), lot_fees)
    return out


def _build_usd_history_from_ticks(
    df: pd.DataFrame | None,
    *,
    starting_capital_usd: float,
    current_equity_usd: float,
    eq_col_candidates: tuple[str, ...],
    now_utc: datetime,
) -> list[dict[str, Any]]:
    today_str = now_utc.strftime("%Y-%m-%d")
    if df is None or df.empty:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    eq_col = next((c for c in eq_col_candidates if c in df.columns), None)
    if ts_col is None or eq_col is None:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    work = df[[ts_col, eq_col]].copy()
    if "nav_guard_triggered" in df.columns:
        guard = df["nav_guard_triggered"].fillna(False).astype(bool)
        work = work[~guard]
    work["ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["eq"] = pd.to_numeric(work[eq_col], errors="coerce")
    work = work.dropna(subset=["ts", "eq"])
    work = work[(work["ts"] > 0) & (work["eq"] > 0)].sort_values("ts")
    if work.empty:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    work["date"] = pd.to_datetime(work["ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    daily = work.groupby("date", as_index=False)[["eq"]].last().sort_values("date")
    first_dt = datetime.strptime(str(daily["date"].iloc[0]), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    anchor_date = (first_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    pts: list[dict[str, Any]] = [{"date": anchor_date, "equity_usd": round(starting_capital_usd, 2)}]
    for row in daily.itertuples(index=False):
        pts.append({"date": str(row.date), "equity_usd": round(strict_float(row.eq), 2)})
    if pts[-1]["date"] == today_str:
        pts[-1]["equity_usd"] = round(current_equity_usd, 2)
    else:
        pts.append({"date": today_str, "equity_usd": round(current_equity_usd, 2)})
    return pts[-90:]


def _build_testnet_usd_history(
    data_root: Path,
    *,
    starting_capital_usd: float,
    current_equity_usd: float,
    now_utc: datetime,
) -> tuple[list[dict[str, Any]], int]:
    today_str = now_utc.strftime("%Y-%m-%d")
    audit_path = data_root / "hl_testnet_audit.jsonl"
    recs: list[tuple[int, float, float | None]] = []
    min_live_ts_ms = 0
    if audit_path.is_file():
        try:
            text = audit_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except ValueError:
                rec = None
            if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                continue
            ts_ms = int(_sf(rec.get("ts_ms"), 0.0))
            eq = _sf(rec.get("equity_usd"), 0.0)
            cap_b = _sf(rec.get("capital_base_usd"), 0.0)
            if ts_ms <= 0 or eq <= 0:
                continue
            if min_live_ts_ms == 0 or ts_ms < min_live_ts_ms:
                min_live_ts_ms = ts_ms
            recs.append((ts_ms, eq, cap_b if cap_b > 0 else None))
    by_day = testnet_daily_equity(recs, starting_capital_usd)
    if not by_day:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return (
            [
                {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
                {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
            ],
            min_live_ts_ms,
        )
    sorted_days = sorted(by_day.keys())
    first_dt = datetime.strptime(sorted_days[0], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    pts = [{"date": (first_dt - timedelta(days=1)).strftime("%Y-%m-%d"), "equity_usd": round(starting_capital_usd, 2)}]
    for d in sorted_days:
        pts.append({"date": d, "equity_usd": round(by_day[d], 2)})
    if pts[-1]["date"] == today_str:
        pts[-1]["equity_usd"] = round(current_equity_usd, 2)
    else:
        pts.append({"date": today_str, "equity_usd": round(current_equity_usd, 2)})
    return pts[-90:], min_live_ts_ms


def _build_forecast_fan(
    *,
    now_utc: datetime,
    current_equity_usd: float,
    starting_capital_usd: float,
    net_carry_per_day_usd: float,
    target_working_apr_pct: float,
    conservative_apr_pct: float,
    horizon_days: int,
    step_days: int,
    days_observed: float = 30.0,
) -> list[dict[str, Any]]:
    target_daily = starting_capital_usd * (target_working_apr_pct / 100.0) / 365.0
    cons_floor_daily = starting_capital_usd * (conservative_apr_pct / 100.0) / 365.0
    turnover_drag_daily = starting_capital_usd * 0.012 / 365.0
    cons_base = net_carry_per_day_usd if net_carry_per_day_usd > 0 else cons_floor_daily
    cons_daily = max(0.0, 0.5 * max(cons_base, cons_floor_daily) - 0.25 * turnover_drag_daily)
    cur_daily = net_carry_per_day_usd
    damp_short_negative = cur_daily < 0.0 and days_observed < 14.0
    damp_tau_days = 5.0

    points: list[dict[str, Any]] = []
    offsets = list(range(0, horizon_days + 1, step_days))
    if offsets[-1] != horizon_days:
        offsets.append(horizon_days)
    for d in offsets:
        dt_str = (now_utc + timedelta(days=d)).strftime("%Y-%m-%d")
        if damp_short_negative and d > 0:
            cur_delta = cur_daily * damp_tau_days * (1.0 - math.exp(-float(d) / damp_tau_days))
        else:
            cur_delta = cur_daily * d
        points.append(
            {
                "day_offset": d,
                "date": dt_str,
                "current_pace_usd": round(current_equity_usd + cur_delta, 2),
                "target_mode_usd": round(current_equity_usd + target_daily * d, 2),
                # The cautious case never beats the current pace, a losing one included.
                "conservative_usd": round(current_equity_usd + min(cur_delta, cons_daily * d), 2),
            }
        )
    return points


def _ticks_max_drawdown_pct(
    df: pd.DataFrame | None,
    *,
    starting_capital_usd: float | None = None,
) -> float | None:
    """Compute true peak-to-trough max drawdown (%) across a ticks.parquet equity series.

    When ``starting_capital_usd`` is supplied (> 0), seeds the initial running peak at
    ``starting_capital_usd`` (or ``1.0`` for share-price columns) for parity with ``/analytics``.
    """
    if df is None or df.empty:
        return None
    work = df
    if "tick_ms" in work.columns:
        try:
            work = work.sort_values("tick_ms", kind="mergesort")
        except Exception as exc:
            note_degraded(__name__, "ticks_sort", exc)
    if "nav_guard_triggered" in work.columns:
        try:
            work = work[~work["nav_guard_triggered"].fillna(False).astype(bool)]
        except Exception as exc:
            note_degraded(__name__, "nav_guard_filter", exc)
    has_start_peak = (
        starting_capital_usd is not None
        and math.isfinite(float(starting_capital_usd))
        and float(starting_capital_usd) > 0.0
    )
    min_len = 1 if has_start_peak else 2
    series: pd.Series | None = None
    chosen_col: str | None = None
    for col in ("net_equity_usd", "equity_usd", "gross_equity_usd", "net_share_price", "gross_share_price"):
        if col in work.columns:
            cand = pd.to_numeric(work[col], errors="coerce").dropna()
            cand = cand[cand > 0.0]
            if len(cand) >= min_len:
                series = cand
                chosen_col = col
                break
    if series is None or len(series) < min_len or chosen_col is None:
        return None
    if has_start_peak and starting_capital_usd is not None:
        peak = float(starting_capital_usd) if chosen_col in ("net_equity_usd", "equity_usd", "gross_equity_usd") else 1.0
    else:
        peak = -1.0
    max_dd = 0.0
    for val in series.tolist():
        v = float(val)
        if not math.isfinite(v) or v <= 0.0:
            continue
        if v > peak:
            peak = v
        elif peak > 0.0:
            dd = (peak - v) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 4)
