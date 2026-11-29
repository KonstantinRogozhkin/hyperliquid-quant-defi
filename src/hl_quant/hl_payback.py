"""Capital & Payback («Окупаемость и капитал») telemetry and scenario forecasting.

Computes transparent, dollar-denominated breakeven distance, real-time net carry velocity,
round-trip fee recovery progress, 30d/90d 3-scenario equity fan trajectories, deal-level
payback anatomy, and a Churn-vs-Carry / thin-book outlier detector across all desk engines.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.hl_analytics_risk import _read_parquet_cached
from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload, normalize_autopilot_state


def _sf(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_positions_list(raw_positions: Any) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_positions, dict):
        for k, v in raw_positions.items():
            if isinstance(v, dict):
                sym = str(v.get("base_symbol") or v.get("coin") or k)
                out.append((sym, v))
    elif isinstance(raw_positions, list):
        for item in raw_positions:
            if isinstance(item, dict):
                sym = str(item.get("base_symbol") or item.get("coin") or "UNKNOWN")
                out.append((sym, item))
    return out


_TS_COL_CANDIDATES: tuple[str, ...] = ("tick_ms", "ts_ms", "tick_hour_ms", "hour_ms", "observed_at_ms")


def _ticks_observed_days(df: pd.DataFrame | None) -> float:
    if df is None or df.empty:
        return 1.0
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    if ts_col is None:
        return max(1.0 / 24.0, len(df) / 24.0)
    vals = pd.to_numeric(df[ts_col], errors="coerce").dropna()
    if len(vals) < 2:
        return 1.0 / 24.0
    span_days = (float(vals.max()) - float(vals.min())) / 86_400_000.0
    return max(1.0 / 24.0, span_days)


def _post_bootstrap_cost_usd(df: pd.DataFrame | None, cost_col: str, fallback_total_cost: float) -> float:
    """Exclude tick-0 cold-start initial portfolio build fee when >= 2 ticks exist."""
    if df is None or df.empty or cost_col not in df.columns or len(df) < 2:
        return max(0.0, fallback_total_cost)
    ts_col = next((c for c in _TS_COL_CANDIDATES if c in df.columns), None)
    ordered = df.sort_values(ts_col) if ts_col is not None else df
    vals = pd.to_numeric(ordered[cost_col], errors="coerce").fillna(0.0).abs()
    return float(vals.iloc[1:].sum())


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
    daily = work.groupby("date", as_index=False)["eq"].last().sort_values("date")
    first_dt = datetime.strptime(str(daily["date"].iloc[0]), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    anchor_date = (first_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    pts: list[dict[str, Any]] = [{"date": anchor_date, "equity_usd": round(starting_capital_usd, 2)}]
    for row in daily.itertuples(index=False):
        pts.append({"date": str(row.date), "equity_usd": round(float(row.eq), 2)})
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
) -> list[dict[str, Any]]:
    today_str = now_utc.strftime("%Y-%m-%d")
    audit_path = data_root / "hl_testnet_audit.jsonl"
    by_day: dict[str, float] = {}
    if audit_path.is_file():
        try:
            for line in audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
                    continue
                ts_ms = int(_sf(rec.get("ts_ms"), 0.0))
                eq = _sf(rec.get("equity_usd"), 0.0)
                cap_b = _sf(rec.get("capital_base_usd"), 0.0)
                if ts_ms <= 0 or eq <= 0:
                    continue
                # Flow-normalize historical equity relative to current starting_capital_usd
                adj_eq = starting_capital_usd + (eq - cap_b) if cap_b > 0 else eq
                day_s = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                by_day[day_s] = adj_eq
        except OSError:
            pass
    if not by_day:
        prev_day = (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        return [
            {"date": prev_day, "equity_usd": round(starting_capital_usd, 2)},
            {"date": today_str, "equity_usd": round(current_equity_usd, 2)},
        ]
    sorted_days = sorted(by_day.keys())
    first_dt = datetime.strptime(sorted_days[0], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    pts = [{"date": (first_dt - timedelta(days=1)).strftime("%Y-%m-%d"), "equity_usd": round(starting_capital_usd, 2)}]
    for d in sorted_days:
        pts.append({"date": d, "equity_usd": round(by_day[d], 2)})
    if pts[-1]["date"] == today_str:
        pts[-1]["equity_usd"] = round(current_equity_usd, 2)
    else:
        pts.append({"date": today_str, "equity_usd": round(current_equity_usd, 2)})
    return pts[-90:]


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
    # Conservative ray: 50% funding compression vs current/conservative carry minus ~1.2% p.a. turnover fee drag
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
            # Decay early cold-start negative drag exponentially (tau=5d) instead of projecting a 90d linear wipeout
            cur_delta = cur_daily * damp_tau_days * (1.0 - math.exp(-float(d) / damp_tau_days))
        else:
            cur_delta = cur_daily * d
        points.append(
            {
                "day_offset": d,
                "date": dt_str,
                "current_pace_usd": round(current_equity_usd + cur_delta, 2),
                "target_mode_usd": round(current_equity_usd + target_daily * d, 2),
                "conservative_usd": round(current_equity_usd + cons_daily * d, 2),
            }
        )
    return points


def _finalize_strategy_row(
    *,
    strategy_id: str,
    label_en: str,
    label_ru: str,
    category: str,
    is_live: bool,
    starting_capital_usd: float,
    current_equity_usd: float,
    sunk_entry_fees_usd: float,
    est_exit_cost_usd: float,
    earned_carry_usd: float,
    basis_mtm_usd: float,
    gross_carry_per_day_usd: float,
    mgmt_fee_per_day_usd: float,
    open_positions_count: int,
    active_notional_usd: float,
    reserve_notional_usd: float,
    target_working_apr_pct: float,
    conservative_apr_pct: float,
    history: list[dict[str, Any]],
    now_utc: datetime,
    days_observed: float = 30.0,
    idle_reason_en: str = "In cash — awaiting session / spread",
    idle_reason_ru: str = "В кэше — ждёт сессию / спред",
) -> dict[str, Any]:
    start_cap = max(1.0, starting_capital_usd)
    net_delta_usd = current_equity_usd - start_cap
    net_delta_pct = (net_delta_usd / start_cap) * 100.0
    gap_to_start_usd = max(0.0, start_cap - current_equity_usd)
    profit_above_start_usd = max(0.0, current_equity_usd - start_cap)
    total_fee_budget_usd = max(0.0, sunk_entry_fees_usd) + max(0.0, est_exit_cost_usd)
    breakeven_required_usd = max(0.0, start_cap + max(0.0, est_exit_cost_usd) - current_equity_usd)

    net_carry_per_day_usd = gross_carry_per_day_usd - mgmt_fee_per_day_usd
    net_carry_per_month_usd = net_carry_per_day_usd * 30.0
    current_net_apr_pct = (net_carry_per_day_usd * 365.0 / start_cap) * 100.0
    target_daily_usd = start_cap * (target_working_apr_pct / 100.0) / 365.0

    if total_fee_budget_usd <= 1e-6:
        raw_recovered_pct = 100.0 if net_delta_usd >= -1e-6 else 0.0
    else:
        raw_recovered_pct = max(0.0, (max(0.0, earned_carry_usd) / total_fee_budget_usd) * 100.0)
    fees_recovered_pct = min(100.0, raw_recovered_pct)

    eta_days: float | None = None
    eta_date_utc: str | None = None
    eta_target_mode_days: float | None = (
        round(breakeven_required_usd / target_daily_usd, 1)
        if breakeven_required_usd > 0.01 and target_daily_usd > 0.01
        else (0.0 if breakeven_required_usd <= 0.01 else None)
    )

    if (
        breakeven_required_usd <= 0.01
        and open_positions_count == 0
        and reserve_notional_usd <= 0.01
        and profit_above_start_usd <= 0.01
        and abs(net_carry_per_day_usd) <= 0.01
    ):
        status_code = "in_cash_waiting"
        eta_days = 0.0
        eta_date_utc = None
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif breakeven_required_usd <= 0.01:
        status_code = "in_profit"
        eta_days = 0.0
        eta_date_utc = now_utc.strftime("%Y-%m-%d")
        status_en = f"In net profit (+${profit_above_start_usd:,.2f})"
        status_ru = f"В чистом плюсе (+${profit_above_start_usd:,.2f})"
    elif net_carry_per_day_usd > max(0.01, start_cap * 1e-5):
        raw_eta = breakeven_required_usd / net_carry_per_day_usd
        eta_days = round(min(raw_eta, 999.0), 1)
        eta_date_utc = (now_utc + timedelta(days=min(raw_eta, 999.0))).strftime("%Y-%m-%d")
        status_code = "recovering"
        status_en = f"~{eta_days:.1f}d to breakeven ({eta_date_utc})"
        status_ru = f"~{eta_days:.1f} дн. до нуля ({eta_date_utc})"
    elif open_positions_count == 0 and reserve_notional_usd <= 0.01:
        status_code = "in_cash_waiting"
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif net_carry_per_day_usd >= -0.01:
        status_code = "in_cash_waiting"
        status_en = "Near-flat pace — sleeves awaiting spreads"
        status_ru = "Околонулевой ход — рукава ждут спред"
    else:
        status_code = "churn_exceeds_carry"
        status_en = "Fee / thin-book drag > live carry"
        status_ru = "Комиссии / стакан выше текущего кэри"

    return {
        "strategy_id": strategy_id,
        "label_en": label_en,
        "label_ru": label_ru,
        "category": category,
        "is_live": is_live,
        "starting_capital_usd": round(start_cap, 2),
        "current_equity_usd": round(current_equity_usd, 2),
        "net_delta_usd": round(net_delta_usd, 2),
        "net_delta_pct": round(net_delta_pct, 4),
        "gap_to_start_usd": round(gap_to_start_usd, 2),
        "profit_above_start_usd": round(profit_above_start_usd, 2),
        "sunk_entry_fees_usd": round(max(0.0, sunk_entry_fees_usd), 2),
        "est_exit_cost_usd": round(max(0.0, est_exit_cost_usd), 2),
        "total_fee_budget_usd": round(total_fee_budget_usd, 2),
        "breakeven_required_usd": round(breakeven_required_usd, 2),
        "earned_carry_usd": round(earned_carry_usd, 2),
        "basis_mtm_usd": round(basis_mtm_usd, 2),
        "fees_recovered_pct": round(fees_recovered_pct, 1),
        "raw_fees_recovered_pct": round(raw_recovered_pct, 1),
        "gross_carry_per_day_usd": round(gross_carry_per_day_usd, 2),
        "mgmt_fee_per_day_usd": round(mgmt_fee_per_day_usd, 2),
        "net_carry_per_day_usd": round(net_carry_per_day_usd, 2),
        "net_carry_per_month_usd": round(net_carry_per_month_usd, 2),
        "current_net_apr_pct": round(current_net_apr_pct, 2),
        "target_working_apr_pct": round(target_working_apr_pct, 2),
        "conservative_apr_pct": round(conservative_apr_pct, 2),
        "open_positions_count": int(open_positions_count),
        "active_notional_usd": round(active_notional_usd, 2),
        "reserve_notional_usd": round(reserve_notional_usd, 2),
        "eta_breakeven_days": eta_days,
        "eta_breakeven_date_utc": eta_date_utc,
        "eta_target_mode_days": eta_target_mode_days,
        "status_code": status_code,
        "status_en": status_en,
        "status_ru": status_ru,
        "history": history,
        "forecast_30d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=30,
            step_days=5,
            days_observed=days_observed,
        ),
        "forecast_90d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=90,
            step_days=10,
            days_observed=days_observed,
        ),
    }


def build_payback_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build complete Capital & Payback payload for ``GET /api/v1/payback`` and ``overview.payback``."""
    now = now_utc or datetime.now(tz=timezone.utc)
    ov = overview if overview is not None else collect_dashboard_payload(data_root)

    autopilot = ov.get("autopilot")
    if not isinstance(autopilot, dict):
        autopilot = normalize_autopilot_state(
            _read_json(data_root / "hl_autopilot" / "state.json"),
            ticks_path=data_root / "hl_autopilot" / "ticks.parquet",
        )
    sp_state = ov.get("spot_perp_paper") if isinstance(ov.get("spot_perp_paper"), dict) else _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    cd_state = ov.get("cross_dex_paper") if isinstance(ov.get("cross_dex_paper"), dict) else _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    h3_state = ov.get("hip3_paper") if isinstance(ov.get("hip3_paper"), dict) else _read_json(data_root / "hl_hip3_paper" / "state.json")
    mm_paper = ov.get("paper") if isinstance(ov.get("paper"), dict) else None
    mm_state = _read_json(data_root / "hl_metamodel" / "state.json") or {}
    tn_attr = ov.get("attribution") if isinstance(ov.get("attribution"), dict) else _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    tn_risk = ov.get("testnet_risk") if isinstance(ov.get("testnet_risk"), dict) else _read_json(data_root / "hl_testnet_risk" / "latest.json")
    tn_hwm = _read_json(data_root / "hl_testnet_hwm.json") or {}
    tn_audit_recent = ov.get("testnet_audit_recent") if isinstance(ov.get("testnet_audit_recent"), list) else []

    ap_ticks_df = _read_parquet_cached(data_root / "hl_autopilot" / "ticks.parquet")
    sp_ticks_df = _read_parquet_cached(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    cd_ticks_df = _read_parquet_cached(data_root / "hl_cross_dex_paper" / "ticks.parquet")
    h3_ticks_df = _read_parquet_cached(data_root / "hl_hip3_paper" / "ticks.parquet")
    mm_ticks_df = _read_parquet_cached(data_root / "hl_metamodel" / "ticks.parquet")

    open_positions_rows: list[dict[str, Any]] = []
    strategies: list[dict[str, Any]] = []

    # 1. Spot + Perp + HLP Reserve ($100k)
    sp_start = _sf((sp_state or {}).get("starting_capital_usd"), 100_000.0)
    sp_eq = _sf((sp_state or {}).get("equity_usd"), sp_start)
    sp_hlp_usd = _sf((sp_state or {}).get("hlp_reserve_usd"), 0.0)
    sp_hlp_apr = _sf((sp_state or {}).get("hlp_apr_pct"), 0.0)
    sp_fund = _sf((sp_state or {}).get("cum_funding_usd"), 0.0)
    sp_hlp_yield = _sf((sp_state or {}).get("cum_hlp_yield_usd"), 0.0)
    sp_basis = _sf((sp_state or {}).get("cum_basis_mtm_usd"), 0.0)
    sp_costs = abs(_sf((sp_state or {}).get("cum_costs_usd"), 0.0))
    sp_pos_list = _extract_positions_list((sp_state or {}).get("positions"))
    sp_pair_daily = 0.0
    sp_exit_cost = 0.0
    sp_active_ntl = 0.0
    for sym, p in sp_pos_list:
        perp_ntl = abs(_sf(p.get("perp_notional_usd"), _sf(p.get("spot_notional_usd"), 0.0)))
        spot_ntl = abs(_sf(p.get("spot_notional_usd"), perp_ntl))
        live_apr = _sf(p.get("live_funding_apr_pct"), _sf(p.get("entry_funding_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        est_exit_c = (perp_ntl + spot_ntl) * 0.00045
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = perp_ntl * (live_apr / 100.0) / 365.0
        sp_pair_daily += d_carry
        sp_exit_cost += est_exit_c
        sp_active_ntl += perp_ntl + spot_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = 100.0 if tot_c <= 1e-6 else min(100.0, max(0.0, (earned_c / tot_c) * 100.0))
        open_positions_rows.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp + HLP",
                "strategy_label_ru": "Спот + Перп + HLP",
                "symbol": sym,
                "direction": f"Long {p.get('spot_pair') or sym} / Short Perp",
                "notional_usd": round(perp_ntl, 2),
                "hours_held": round(_sf(p.get("hours_held"), 0.0), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Negative funding"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Отриц. фандинг"),
            }
        )
    sp_hlp_daily = sp_hlp_usd * (sp_hlp_apr / 100.0) / 365.0
    if sp_hlp_usd > 1.0:
        open_positions_rows.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp + HLP",
                "strategy_label_ru": "Спот + Перп + HLP",
                "symbol": "HLP Vault",
                "direction": "Idle USDC Reserve",
                "notional_usd": round(sp_hlp_usd, 2),
                "hours_held": round(_ticks_observed_days(sp_ticks_df) * 24.0, 1),
                "entry_plus_exit_cost_usd": 0.0,
                "earned_carry_usd": round(sp_hlp_yield, 2),
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": round(sp_hlp_yield, 2),
                "payback_pct": 100.0,
                "carry_per_day_usd": round(sp_hlp_daily, 2),
                "live_apr_pct": round(sp_hlp_apr, 2),
                "eta_breakeven_hours": 0.0,
                "status_code": "in_profit",
                "status_en": "Zero-fee vault yield",
                "status_ru": "Доход хранилища без комиссий",
            }
        )
    sp_gross_daily = sp_pair_daily + sp_hlp_daily
    sp_row = _finalize_strategy_row(
        strategy_id="spot_perp_paper",
        label_en="Spot + Perp + HLP ($100k)",
        label_ru="Спот + Перп + HLP ($100k)",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=sp_start,
        current_equity_usd=sp_eq,
        sunk_entry_fees_usd=sp_costs,
        est_exit_cost_usd=sp_exit_cost,
        earned_carry_usd=sp_fund + sp_hlp_yield,
        basis_mtm_usd=sp_basis,
        gross_carry_per_day_usd=sp_gross_daily,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(sp_pos_list),
        active_notional_usd=sp_active_ntl,
        reserve_notional_usd=sp_hlp_usd,
        target_working_apr_pct=11.5,
        conservative_apr_pct=6.5,
        history=_build_usd_history_from_ticks(
            sp_ticks_df,
            starting_capital_usd=sp_start,
            current_equity_usd=sp_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        idle_reason_en="In HLP / cash — awaiting positive funding streak",
        idle_reason_ru="В резерве HLP / кэше — ждёт положительный фандинг",
    )

    # 2. Cross-DEX HL x Lighter ($100k)
    cd_start = _sf((cd_state or {}).get("starting_capital_usd"), 100_000.0)
    cd_eq = _sf((cd_state or {}).get("equity_usd"), cd_start)
    cd_fund = _sf((cd_state or {}).get("cum_funding_usd"), 0.0)
    cd_basis = _sf((cd_state or {}).get("cum_basis_mtm_usd"), 0.0)
    cd_costs = abs(_sf((cd_state or {}).get("cum_costs_usd"), 0.0))
    cd_pos_list = _extract_positions_list((cd_state or {}).get("positions"))
    cd_daily = 0.0
    cd_exit_cost = 0.0
    cd_active_ntl = 0.0
    for sym, p in cd_pos_list:
        leg_ntl = abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        est_exit_c = entry_c if entry_c > 0 else leg_ntl * 0.0005
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = leg_ntl * (live_apr / 100.0) / 365.0
        cd_daily += d_carry
        cd_exit_cost += est_exit_c
        cd_active_ntl += 2.0 * leg_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = 100.0 if tot_c <= 1e-6 else min(100.0, max(0.0, (earned_c / tot_c) * 100.0))
        open_positions_rows.append(
            {
                "strategy_id": "cross_dex_paper",
                "strategy_label_en": "Cross-DEX HL×Lighter",
                "strategy_label_ru": "Кросс-DEX HL×Lighter",
                "symbol": sym,
                "direction": str(p.get("direction") or "HL vs Lighter"),
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_sf(p.get("hours_held"), 0.0), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Spread flipped"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Спред сжался"),
            }
        )
    cd_row = _finalize_strategy_row(
        strategy_id="cross_dex_paper",
        label_en="Cross-DEX HL×Lighter ($100k)",
        label_ru="Кросс-DEX HL×Lighter ($100k)",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=cd_start,
        current_equity_usd=cd_eq,
        sunk_entry_fees_usd=cd_costs,
        est_exit_cost_usd=cd_exit_cost,
        earned_carry_usd=cd_fund,
        basis_mtm_usd=cd_basis,
        gross_carry_per_day_usd=cd_daily,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(cd_pos_list),
        active_notional_usd=cd_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=9.0,
        conservative_apr_pct=4.5,
        history=_build_usd_history_from_ticks(
            cd_ticks_df,
            starting_capital_usd=cd_start,
            current_equity_usd=cd_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        idle_reason_en="In cash — awaiting >15% Cross-DEX spread",
        idle_reason_ru="В кэше — ждёт спред >15% между DEX",
    )

    # 3. HIP-3 Cross-Builder ($100k)
    h3_start = _sf((h3_state or {}).get("starting_capital_usd"), 100_000.0)
    h3_eq = _sf((h3_state or {}).get("equity_usd"), h3_start)
    h3_fund = _sf((h3_state or {}).get("cum_funding_usd"), 0.0)
    h3_basis = _sf((h3_state or {}).get("cum_basis_mtm_usd"), 0.0)
    h3_costs = abs(_sf((h3_state or {}).get("cum_costs_usd"), 0.0))
    h3_pos_list = _extract_positions_list((h3_state or {}).get("positions"))
    h3_daily = 0.0
    h3_exit_cost = 0.0
    h3_active_ntl = 0.0
    for sym, p in h3_pos_list:
        leg_ntl = abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        est_exit_c = entry_c if entry_c > 0 else leg_ntl * 0.0009
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = leg_ntl * (live_apr / 100.0) / 365.0
        h3_daily += d_carry
        h3_exit_cost += est_exit_c
        h3_active_ntl += 2.0 * leg_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = 100.0 if tot_c <= 1e-6 else min(100.0, max(0.0, (earned_c / tot_c) * 100.0))
        open_positions_rows.append(
            {
                "strategy_id": "hip3_paper",
                "strategy_label_en": "HIP-3 Cross-Builder",
                "strategy_label_ru": "HIP-3 Меж-площадочный",
                "symbol": sym,
                "direction": str(p.get("direction") or "HIP-3 Pair"),
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_sf(p.get("hours_held"), 0.0), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Weekend / flat spread"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Выходные / узкий спред"),
            }
        )
    h3_row = _finalize_strategy_row(
        strategy_id="hip3_paper",
        label_en="HIP-3 Cross-Builder ($100k)",
        label_ru="HIP-3 Меж-площадочный ($100k)",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=h3_start,
        current_equity_usd=h3_eq,
        sunk_entry_fees_usd=h3_costs,
        est_exit_cost_usd=h3_exit_cost,
        earned_carry_usd=h3_fund,
        basis_mtm_usd=h3_basis,
        gross_carry_per_day_usd=h3_daily,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(h3_pos_list),
        active_notional_usd=h3_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=8.5,
        conservative_apr_pct=4.0,
        history=_build_usd_history_from_ticks(
            h3_ticks_df,
            starting_capital_usd=h3_start,
            current_equity_usd=h3_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        idle_reason_en="In cash — awaiting TradFi / RWA session open",
        idle_reason_ru="В кэше — ждёт открытие сессии TradFi / RWA",
    )

    # 4. Paper Metamodel HL+CEX ($100k)
    mm_start = _sf((mm_paper or {}).get("starting_capital_usd"), _sf(mm_state.get("starting_capital_usd"), 100_000.0))
    mm_eq = _sf((mm_paper or {}).get("equity_usd"), _sf(mm_state.get("equity_usd"), mm_start))
    mm_fund = _sf((mm_paper or {}).get("cum_funding_usd"), _sf(mm_state.get("cum_funding_usd"), 0.0))
    mm_costs = abs(_sf((mm_paper or {}).get("cum_costs_usd"), _sf(mm_state.get("cum_costs_usd"), 0.0)))
    if mm_ticks_df is not None and not mm_ticks_df.empty:
        if mm_fund == 0.0 and "fund_pnl_usd" in mm_ticks_df.columns:
            mm_fund = float(pd.to_numeric(mm_ticks_df["fund_pnl_usd"], errors="coerce").fillna(0.0).sum())
        if mm_costs == 0.0 and "cost_pnl_usd" in mm_ticks_df.columns:
            mm_costs = abs(float(pd.to_numeric(mm_ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).sum()))
    mm_days = _ticks_observed_days(mm_ticks_df)
    mm_basis = (mm_eq - mm_start) - mm_fund + mm_costs
    mm_pos_raw = mm_state.get("positions") if isinstance(mm_state.get("positions"), dict) else {}
    mm_open_cnt = sum(1 for v in mm_pos_raw.values() if isinstance(v, dict) and abs(_sf(v.get("hl_weight"), 0.0)) >= 1e-4)
    mm_active_ntl = sum(
        (abs(_sf(v.get("hl_weight"), 0.0)) + abs(_sf(v.get("cex_weight"), 0.0))) * mm_eq
        for v in mm_pos_raw.values()
        if isinstance(v, dict)
    )
    mm_exit_cost = mm_active_ntl * 0.00035
    mm_ongoing_costs = _post_bootstrap_cost_usd(mm_ticks_df, "cost_pnl_usd", mm_costs)
    mm_daily_carry = mm_fund / mm_days if mm_days > 0 else 0.0
    mm_daily_fee_burn = mm_ongoing_costs / mm_days if mm_days > 0 else 0.0
    # Net operational carry after post-bootstrap rebalance fee drag (excluding tick-0 cold-start build cost)
    mm_net_daily_pace = mm_daily_carry - mm_daily_fee_burn
    mm_row = _finalize_strategy_row(
        strategy_id="metamodel_paper",
        label_en="Paper Metamodel HL+CEX ($100k)",
        label_ru="Метамодель HL+CEX ($100k)",
        category="Multi-Factor",
        is_live=False,
        starting_capital_usd=mm_start,
        current_equity_usd=mm_eq,
        sunk_entry_fees_usd=mm_costs,
        est_exit_cost_usd=mm_exit_cost,
        earned_carry_usd=mm_fund,
        basis_mtm_usd=mm_basis,
        gross_carry_per_day_usd=mm_net_daily_pace,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=mm_open_cnt,
        active_notional_usd=mm_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=12.0,
        conservative_apr_pct=6.0,
        history=_build_usd_history_from_ticks(
            mm_ticks_df,
            starting_capital_usd=mm_start,
            current_equity_usd=mm_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=now,
        ),
        now_utc=now,
        days_observed=mm_days,
    )

    # 5. Capital Autopilot ($250k) — aggregates sleeve carry velocity minus 1% p.a. management fee
    ap_start = _sf((autopilot or {}).get("starting_capital_usd"), 250_000.0)
    ap_eq = _sf((autopilot or {}).get("net_equity_usd"), _sf((autopilot or {}).get("equity_usd"), ap_start))
    ap_mgmt = abs(_sf((autopilot or {}).get("cum_mgmt_fee_usd"), 0.0))
    ap_perf = abs(_sf((autopilot or {}).get("cum_perf_fee_usd"), 0.0)) + abs(_sf((autopilot or {}).get("accrued_perf_fee_usd"), 0.0))
    ap_reb_cost = abs(_sf((autopilot or {}).get("cum_rebalance_cost_usd"), 0.0))
    ap_sleeves = (autopilot or {}).get("sleeves") if isinstance((autopilot or {}).get("sleeves"), list) else []

    sleeve_by_name = {
        "spot_perp_paper": (sp_start, sp_gross_daily, sp_fund + sp_hlp_yield, sp_basis, sp_exit_cost, sp_active_ntl, sp_hlp_usd, len(sp_pos_list)),
        "cross_dex_paper": (cd_start, cd_daily, cd_fund, cd_basis, cd_exit_cost, cd_active_ntl, 0.0, len(cd_pos_list)),
        "hip3_paper": (h3_start, h3_daily, h3_fund, h3_basis, h3_exit_cost, h3_active_ntl, 0.0, len(h3_pos_list)),
    }
    ap_gross_daily = 0.0
    ap_earned_carry = 0.0
    ap_basis_mtm = 0.0
    ap_exit_cost = 0.0
    ap_active_ntl = 0.0
    ap_reserve_ntl = 0.0
    ap_open_cnt = 0
    if ap_sleeves:
        for sl in ap_sleeves:
            if not isinstance(sl, dict):
                continue
            s_name = str(sl.get("name") or "")
            alloc_usd = _sf(sl.get("allocation_usd"), ap_start * _sf(sl.get("actual_weight_pct"), 0.0) / 100.0)
            if s_name in sleeve_by_name:
                b_cap, b_daily, b_carry, b_mtm, b_exit, b_act, b_res, b_cnt = sleeve_by_name[s_name]
                ratio = alloc_usd / max(b_cap, 1.0)
                ap_gross_daily += b_daily * ratio
                ap_earned_carry += b_carry * ratio
                ap_basis_mtm += b_mtm * ratio
                ap_exit_cost += b_exit * ratio
                ap_active_ntl += b_act * ratio
                ap_reserve_ntl += b_res * ratio
                ap_open_cnt += b_cnt
    else:
        # Default 40% Spot+Perp, 35% Cross-DEX, 25% HIP-3 fallback
        ap_gross_daily = sp_gross_daily * (100_000.0 / max(sp_start, 1.0))
        ap_reserve_ntl = sp_hlp_usd
    ap_mgmt_daily = ap_eq * 0.01 / 365.0
    ap_sunk_fees = ap_mgmt + ap_perf + ap_reb_cost
    # Include underlying sleeve entry fees reflected inside sleeve NAVs so fee recovery bar reflects total friction
    if ap_sleeves:
        sleeve_entry_fees = 0.0
        for sl in ap_sleeves:
            if not isinstance(sl, dict):
                continue
            s_name = str(sl.get("name") or "")
            alloc_usd = _sf(sl.get("allocation_usd"), 0.0)
            if s_name == "spot_perp_paper":
                sleeve_entry_fees += sp_costs * (alloc_usd / max(sp_start, 1.0))
            elif s_name == "cross_dex_paper":
                sleeve_entry_fees += cd_costs * (alloc_usd / max(cd_start, 1.0))
            elif s_name == "hip3_paper":
                sleeve_entry_fees += h3_costs * (alloc_usd / max(h3_start, 1.0))
        ap_sunk_fees += sleeve_entry_fees
    ap_row = _finalize_strategy_row(
        strategy_id="autopilot",
        label_en="Capital Autopilot ($250k)",
        label_ru="Автопилот капитала ($250k)",
        category="Multi-Strategy",
        is_live=False,
        starting_capital_usd=ap_start,
        current_equity_usd=ap_eq,
        sunk_entry_fees_usd=ap_sunk_fees,
        est_exit_cost_usd=ap_exit_cost,
        earned_carry_usd=ap_earned_carry,
        basis_mtm_usd=ap_basis_mtm,
        gross_carry_per_day_usd=ap_gross_daily,
        mgmt_fee_per_day_usd=ap_mgmt_daily,
        open_positions_count=ap_open_cnt,
        active_notional_usd=ap_active_ntl,
        reserve_notional_usd=ap_reserve_ntl,
        target_working_apr_pct=10.0,
        conservative_apr_pct=5.0,
        history=_build_usd_history_from_ticks(
            ap_ticks_df,
            starting_capital_usd=ap_start,
            current_equity_usd=ap_eq,
            eq_col_candidates=("net_equity_usd", "equity_usd", "gross_equity_usd"),
            now_utc=now,
        ),
        now_utc=now,
    )

    # 6. Live Hyperliquid Testnet ALO ($1k deposited base)
    tn_cap_base = _sf(tn_hwm.get("net_external_flow_usd"), 0.0)
    if tn_cap_base <= 0 and tn_audit_recent:
        for r_aud in tn_audit_recent:
            if isinstance(r_aud, dict) and _sf(r_aud.get("capital_base_usd"), 0.0) > 0:
                tn_cap_base = _sf(r_aud.get("capital_base_usd"), 0.0)
                break
    if tn_cap_base <= 0:
        tn_cap_base = 1_000.0
    tn_attr_ts = int(_sf((tn_attr or {}).get("observed_at_ms"), 0.0))
    tn_risk_ts = int(_sf((tn_risk or {}).get("observed_at_ms"), 0.0))
    if tn_risk is not None and tn_risk_ts >= tn_attr_ts and _sf(tn_risk.get("oracle_adjusted_equity_usd"), _sf(tn_risk.get("equity_usd"), 0.0)) > 0:
        tn_eq = _sf(tn_risk.get("oracle_adjusted_equity_usd"), _sf(tn_risk.get("equity_usd"), tn_cap_base))
        tn_open_cnt = int(_sf(tn_risk.get("open_positions"), _sf(tn_risk.get("open_positions_count"), 0.0)))
    elif tn_attr is not None and _sf(tn_attr.get("equity_usd"), 0.0) > 0:
        tn_eq = _sf(tn_attr.get("equity_usd"), tn_cap_base)
        tn_open_cnt = int(_sf(tn_attr.get("open_positions_count"), 0.0))
    else:
        tn_eq = tn_cap_base
        tn_open_cnt = 0

    tn_fund = _sf((tn_attr or {}).get("funding_pnl_usd"), 0.0)
    tn_fees = abs(_sf((tn_attr or {}).get("fees_usd"), 0.0))
    tn_price_pnl = _sf((tn_attr or {}).get("realized_price_pnl_usd"), 0.0) + _sf((tn_attr or {}).get("unrealized_price_pnl_usd"), 0.0)
    tn_per_coin = (tn_attr or {}).get("per_coin") if isinstance((tn_attr or {}).get("per_coin"), list) else []
    tn_active_ntl = 0.0
    for pc in tn_per_coin:
        if not isinstance(pc, dict):
            continue
        pos_sz = _sf(pc.get("position_sz"), 0.0)
        pos_usd = abs(_sf(pc.get("position_usd"), 0.0))
        if abs(pos_sz) <= 1e-12 or pos_usd <= 0.01:
            continue
        tn_active_ntl += pos_usd
        c_sym = str(pc.get("coin") or "UNKNOWN")
        c_fees = abs(_sf(pc.get("fees_usd"), 0.0))
        c_est_exit = pos_usd * 0.00015
        c_tot_c = c_fees + c_est_exit
        c_fund = _sf(pc.get("funding_pnl_usd"), 0.0)
        c_mtm = _sf(pc.get("realized_pnl_usd"), 0.0) + _sf(pc.get("unrealized_pnl_usd"), 0.0)
        c_net = _sf(pc.get("net_pnl_usd"), c_fund + c_mtm - c_fees)
        c_pb = 100.0 if c_tot_c <= 1e-6 else min(100.0, max(0.0, (max(0.0, c_fund) / c_tot_c) * 100.0))
        open_positions_rows.append(
            {
                "strategy_id": "testnet_alo_live",
                "strategy_label_en": "Live Testnet ALO",
                "strategy_label_ru": "Живой Testnet ALO",
                "symbol": c_sym,
                "direction": ("Long Perp" if pos_sz > 0 else "Short Perp") + f" ({pc.get('leverage_mode') or 'cross'})",
                "notional_usd": round(pos_usd, 2),
                "hours_held": None,
                "entry_plus_exit_cost_usd": round(c_tot_c, 2),
                "earned_carry_usd": round(c_fund, 2),
                "basis_mtm_usd": round(c_mtm, 2),
                "net_pnl_usd": round(c_net, 2),
                "payback_pct": round(c_pb, 1),
                "carry_per_day_usd": 0.0,
                "live_apr_pct": 0.0,
                "eta_breakeven_hours": 0.0 if c_net >= 0 else None,
                "status_code": "in_profit" if c_net >= 0 else "churn_exceeds_carry",
                "status_en": "Net positive" if c_net >= 0 else "Directional / Testnet book",
                "status_ru": "В плюсе" if c_net >= 0 else "Перекос стакана Testnet",
            }
        )
    tn_hist = _build_testnet_usd_history(
        data_root,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        now_utc=now,
    )
    tn_days = max(1.0, float(max(1, len(tn_hist) - 1)))
    tn_daily_carry = tn_fund / tn_days
    tn_daily_fees = tn_fees / tn_days
    tn_exit_cost = tn_active_ntl * 0.00015
    tn_row = _finalize_strategy_row(
        strategy_id="testnet_alo_live",
        label_en="Live Testnet ALO",
        label_ru="Живой Testnet ALO",
        category="Execution Validation",
        is_live=True,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        sunk_entry_fees_usd=tn_fees,
        est_exit_cost_usd=tn_exit_cost,
        earned_carry_usd=tn_fund,
        basis_mtm_usd=tn_price_pnl,
        gross_carry_per_day_usd=tn_daily_carry - tn_daily_fees,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=tn_open_cnt,
        active_notional_usd=tn_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=15.0,
        conservative_apr_pct=8.0,
        history=tn_hist,
        now_utc=now,
        days_observed=tn_days,
    )

    strategies = [ap_row, sp_row, cd_row, h3_row, mm_row, tn_row]

    # Section 4: Churn vs Carry & Thin-Book Outlier Detector
    worst_coin: str | None = None
    worst_coin_pnl: float = 0.0
    best_coin: str | None = None
    best_coin_pnl: float = 0.0
    for pc in tn_per_coin:
        if not isinstance(pc, dict):
            continue
        c_name = str(pc.get("coin") or "")
        c_net = _sf(pc.get("net_pnl_usd"), 0.0)
        if c_name and (worst_coin is None or c_net < worst_coin_pnl):
            worst_coin = c_name
            worst_coin_pnl = c_net
        if c_name and (best_coin is None or c_net > best_coin_pnl):
            best_coin = c_name
            best_coin_pnl = c_net
    tn_total_loss_abs = abs(min(0.0, tn_eq - tn_cap_base))
    worst_loss_share_pct = (
        min(100.0, (abs(min(0.0, worst_coin_pnl)) / tn_total_loss_abs) * 100.0)
        if tn_total_loss_abs > 0.01 and worst_coin_pnl < 0
        else 0.0
    )
    rec_15pct_days = (
        round(tn_row["breakeven_required_usd"] / max(tn_cap_base * 0.15 / 365.0, 0.01), 0)
        if tn_row["breakeven_required_usd"] > 0.01
        else 0.0
    )
    recent_thin_blocked: list[str] = []
    recent_oracle_blocked: list[str] = []
    for r_aud in tn_audit_recent[:8]:
        if isinstance(r_aud, dict):
            for c_b in r_aud.get("thin_book_blocked_coins") or []:
                if str(c_b) not in recent_thin_blocked:
                    recent_thin_blocked.append(str(c_b))
            for c_o in r_aud.get("oracle_band_blocked_coins") or []:
                if str(c_o) not in recent_oracle_blocked:
                    recent_oracle_blocked.append(str(c_o))

    sp_days = max(1.0, _ticks_observed_days(sp_ticks_df))
    sp_open_entry_costs = sum(
        abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0))) for _, p in sp_pos_list
    )
    sp_closed_churn_costs = max(0.0, sp_costs - sp_open_entry_costs)
    sp_daily_fees = sp_closed_churn_costs / sp_days
    ap_days = max(1.0, _ticks_observed_days(ap_ticks_df))

    churn_detectors = [
        {
            "strategy_id": "autopilot",
            "label_en": "Capital Autopilot ($250k)",
            "label_ru": "Автопилот капитала ($250k)",
            "days_observed": round(ap_days, 1),
            "daily_carry_usd": round(ap_gross_daily, 2),
            "daily_fee_burn_usd": round(ap_mgmt_daily + (ap_reb_cost / ap_days), 2),
            "fee_to_carry_ratio": round((ap_mgmt_daily + (ap_reb_cost / ap_days)) / max(ap_gross_daily, 0.01), 2)
            if ap_gross_daily > 0.01
            else None,
            "verdict": "healthy_carry" if ap_row["net_carry_per_day_usd"] > 0 else "idle_cash",
            "note_en": f"HLP + active sleeves earn +${ap_gross_daily:.2f}/day vs -${ap_mgmt_daily:.2f}/day mgmt fee.",
            "note_ru": f"Резерв HLP и открытые пары дают +${ap_gross_daily:.2f}/день против -${ap_mgmt_daily:.2f}/день комиссии управления.",
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "spot_perp_paper",
            "label_en": "Spot + Perp + HLP ($100k)",
            "label_ru": "Спот + Перп + HLP ($100k)",
            "days_observed": round(sp_days, 1),
            "daily_carry_usd": round(sp_gross_daily, 2),
            "daily_fee_burn_usd": round(sp_daily_fees, 2),
            "fee_to_carry_ratio": round(sp_daily_fees / max(sp_gross_daily, 0.01), 2) if sp_gross_daily > 0.01 else None,
            "verdict": "healthy_carry" if sp_gross_daily > sp_daily_fees else "fee_churn_warning",
            "note_en": "Low-turnover carry sleeve; idle cash earns HLP yield with zero entry fee.",
            "note_ru": "Низкий оборот; свободный кэш работает в HLP без комиссий входа.",
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "metamodel_paper",
            "label_en": "Paper Metamodel HL+CEX ($100k)",
            "label_ru": "Метамодель HL+CEX ($100k)",
            "days_observed": round(mm_days, 1),
            "daily_carry_usd": round(mm_daily_carry, 2),
            "daily_fee_burn_usd": round(mm_daily_fee_burn, 2),
            "fee_to_carry_ratio": round(mm_daily_fee_burn / max(abs(mm_daily_carry), 0.01), 2)
            if abs(mm_daily_carry) > 0.01
            else None,
            "verdict": "fee_churn_warning" if mm_daily_fee_burn > max(0.0, mm_daily_carry) else "healthy_carry",
            "note_en": (
                f"Fee burn (${mm_daily_fee_burn:.2f}/d) > funding carry (${mm_daily_carry:.2f}/d) — widen rebalance deadband to speed payback."
                if mm_daily_fee_burn > max(0.0, mm_daily_carry)
                else f"Funding carry (${mm_daily_carry:.2f}/d) covers rebalance fees (${mm_daily_fee_burn:.2f}/d)."
            ),
            "note_ru": (
                f"Комиссии ребаланса (${mm_daily_fee_burn:.2f}/дн) выше фандинга (${mm_daily_carry:.2f}/дн) — более редкая ротация ускорит выход в плюс."
                if mm_daily_fee_burn > max(0.0, mm_daily_carry)
                else f"Фандинг (${mm_daily_carry:.2f}/дн) перекрывает комиссии ротации (${mm_daily_fee_burn:.2f}/дн)."
            ),
            "worst_coin": None,
            "worst_coin_pnl_usd": None,
            "worst_coin_share_pct": None,
            "best_coin": None,
            "best_coin_pnl_usd": None,
            "recovery_days_at_15pct_apr": None,
            "thin_book_guards_active": False,
            "recent_blocked_coins": [],
        },
        {
            "strategy_id": "testnet_alo_live",
            "label_en": "Live Testnet ALO ($1k)",
            "label_ru": "Живой Testnet ALO ($1k)",
            "days_observed": round(tn_days, 1),
            "daily_carry_usd": round(tn_daily_carry, 2),
            "daily_fee_burn_usd": round(tn_daily_fees, 2),
            "fee_to_carry_ratio": round(tn_daily_fees / max(abs(tn_daily_carry), 0.01), 2)
            if abs(tn_daily_carry) > 0.01
            else None,
            "verdict": "thin_book_outlier" if worst_loss_share_pct >= 40.0 else ("fee_churn_warning" if tn_daily_fees > max(0.0, tn_daily_carry) else "healthy_carry"),
            "note_en": (
                f"{worst_coin} caused {worst_loss_share_pct:.0f}% of drawdown (${worst_coin_pnl:+.2f}) on thin Testnet book"
                + (f" (vs {best_coin} ${best_coin_pnl:+.2f}). " if best_coin and best_coin_pnl > 0 else ". ")
                + "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
                if worst_coin and worst_coin_pnl < 0
                else "4 thin-book guards active: <=45bps spread, >=$250/5x L2 depth, <=1% oracle band, <=8% alt cap & 3% exit collar."
            ),
            "note_ru": (
                f"Монета {worst_coin} дала {worst_loss_share_pct:.0f}% просадки (${worst_coin_pnl:+.2f}) на пустом стакане Testnet"
                + (f" (тогда как {best_coin} принёс ${best_coin_pnl:+.2f}). " if best_coin and best_coin_pnl > 0 else ". ")
                + "Включены 4 защиты: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, коридор оракула <=1%, лимит альткоина <=8% и 3% коридор выхода."
                if worst_coin and worst_coin_pnl < 0
                else "Включены 4 защиты от пустого стакана: спред <=45 б.п., глубина L2 >=$250 / 5x ордера, оракул <=1%, лимит альта <=8% и 3% коридор выхода."
            ),
            "worst_coin": worst_coin,
            "worst_coin_pnl_usd": round(worst_coin_pnl, 2) if worst_coin else None,
            "worst_coin_share_pct": round(worst_loss_share_pct, 1) if worst_coin else None,
            "best_coin": best_coin,
            "best_coin_pnl_usd": round(best_coin_pnl, 2) if best_coin else None,
            "recovery_days_at_15pct_apr": rec_15pct_days,
            "thin_book_guards_active": True,
            "thin_book_guards": {
                "max_entry_spread_bps": 45.0,
                "min_entry_top5_depth_usd": 250.0,
                "min_entry_depth_order_mult": 5.0,
                "max_entry_oracle_dev_pct": 1.0,
                "max_alt_coin_weight_pct": 8.0,
                "max_exit_oracle_collar_pct": 3.0,
            },
            "recent_blocked_coins": sorted(set(recent_thin_blocked + recent_oracle_blocked)),
        },
    ]

    return {
        "generated_at_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "primary_strategy_id": "autopilot",
        "strategies": strategies,
        "open_positions": open_positions_rows,
        "churn_detectors": churn_detectors,
    }
