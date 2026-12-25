"""Series sources: cached benchmark daily closes and the live testnet ALO equity series.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from hl_quant.common.num import as_float as _f
from hl_quant.domain.share_history import (
    _to_utc_dt,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.compare_equity import backfill_capital_base
from hl_quant.analytics._shared import (
    _read_json,
    is_dry_run_audit_rec,
)


# --------------------------------------------------------------------------- Artifact Loaders


def _live_cta_benchmark_price(ap_state: dict[str, Any] | None, sym: str) -> float:
    """Extract live mark/close price for ``sym`` from ``hl_autopilot/state.json`` CTA state if available."""
    if not isinstance(ap_state, dict):
        return 0.0
    cta = ap_state.get("cta_state")
    if not isinstance(cta, dict):
        return 0.0
    assets = cta.get("assets")
    if isinstance(assets, dict):
        ainfo = assets.get(sym) or assets.get(sym.upper())
        if isinstance(ainfo, dict):
            px = _f(ainfo.get("mark_px")) or _f(ainfo.get("last_close"))
            if px > 0:
                return px
    last_closes = cta.get("last_closes")
    if isinstance(last_closes, dict):
        px = _f(last_closes.get(sym)) or _f(last_closes.get(sym.upper()))
        if px > 0:
            return px
    return 0.0


def _load_benchmarks(
    data_root: Path,
    *,
    latest_strat_day: str | None = None,
) -> dict[str, tuple[list[str], list[float]]]:
    """Load cached daily benchmark closes from ``hl_benchmarks/daily_closes.json``.

    When strategies already have observations on a newer UTC calendar day ``latest_strat_day``
    than the last completed 1d candle in ``daily_closes.json`` (today's 1d bar is dropped until
    00:00 UTC), extend the benchmark series with ``(latest_strat_day, live_px)`` from
    ``hl_autopilot/state.json`` (``cta_state.assets[sym].mark_px`` or ``last_close``) so
    benchmark curves and OLS daily log-return windows end on the exact same date as strategies.
    """
    raw = _read_json(data_root / "hl_benchmarks" / "daily_closes.json")
    if not raw:
        return {}
    series = raw.get("benchmarks") or {}
    if not isinstance(series, dict):
        return {}
    ap_state = _read_json(portfolio_store(data_root).state)
    ap_source_day: str | None = None
    if isinstance(ap_state, dict):
        marks_ms = int(_f(ap_state.get("cta_marks_ts_ms")))
        clamped_now = bool((ap_state.get("risk_telemetry") or {}).get("nav_guard_triggered"))
        last_ms = marks_ms if marks_ms > 0 else (0 if clamped_now else int(_f(ap_state.get("last_tick_ms"))))
        if last_ms > 0:
            ap_source_day = datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        elif not clamped_now:
            obs_raw = str(ap_state.get("observed_at_utc") or "").strip()
            if len(obs_raw) >= 10 and obs_raw[4:5] == "-" and obs_raw[7:8] == "-":
                ap_source_day = obs_raw[:10]
    req_day = latest_strat_day[:10] if isinstance(latest_strat_day, str) and len(latest_strat_day) >= 10 else None
    # Stamp live Autopilot marks strictly with Autopilot's own verified UTC day (never re-labeling an
    # older Autopilot mark with a newer sleeve's date when Autopilot is delayed/clamped).
    eff_latest_day = (
        ap_source_day
        if (ap_source_day is not None and (req_day is None or ap_source_day <= req_day))
        else None
    )

    out: dict[str, tuple[list[str], list[float]]] = {}
    for sym, pts in series.items():
        if not isinstance(pts, list) or not pts:
            continue
        sym_up = str(sym).upper()
        dates = [str(p["date"]) for p in pts if isinstance(p, dict) and p.get("date") and _f(p.get("close")) > 0]
        closes = [_f(p["close"]) for p in pts if isinstance(p, dict) and p.get("date") and _f(p.get("close")) > 0]
        if dates and eff_latest_day and eff_latest_day > dates[-1][:10]:
            live_px = _live_cta_benchmark_price(ap_state, sym_up)
            if live_px > 0:
                dates.append(eff_latest_day)
                closes.append(live_px)
        if len(dates) >= 2 and closes[0] > 0:
            out[sym_up] = (dates, closes)
    return out



def _load_testnet_live_series(
    data_root: Path,
) -> tuple[list[str], list[float], list[str], list[float], float | None, float, float]:
    """Load Live Testnet ALO share series + persisted all-time & current drawdowns from local Testnet artifacts."""
    audit_path = data_root / "hl_testnet_audit.jsonl"
    risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    hwm_doc = _read_json(data_root / "hl_testnet_hwm.json")
    dd_doc = _read_json(data_root / "hl_testnet_drawdown.json")
    if not audit_path.is_file() and risk is None and attr is None:
        return [], [], [], [], None, 0.0, 0.0

    dep_cap = 0.0
    if attr is not None:
        dep_cap = max(dep_cap, _f(attr.get("deposited_capital_usd")))
    if risk is not None:
        dep_cap = max(dep_cap, _f(risk.get("capital_base_usd")))
    if hwm_doc is not None:
        dep_cap = max(
            dep_cap,
            _f(hwm_doc.get("capital_base_usd")),
            _f(hwm_doc.get("initial_capital_usd")),
            _f(hwm_doc.get("net_external_flow_usd")),
        )

    pts: list[tuple[int, float, float | None]] = []
    if audit_path.is_file():
        try:
            for line in audit_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                    continue
                t_ms = int(_f(rec.get("ts_ms")))
                eq = _f(rec.get("equity_usd"))
                rec_base = _f(rec.get("capital_base_usd"))
                if dep_cap <= 0.0 and rec_base > 0.0:
                    dep_cap = rec_base
                if t_ms > 0 and eq > 0.0:
                    pts.append((t_ms, eq, rec_base if rec_base > 0.0 else None))
        except OSError:
            pass

    if dep_cap <= 0.0 and isinstance(attr, dict) and _f(attr.get("equity_usd")) > 0.0 and attr.get("net_attributed_pnl_usd") is not None:
        dep_cap = max(1.0, _f(attr.get("equity_usd")) - _f(attr.get("net_attributed_pnl_usd")))

    attr_obs_ms = int(_f((attr or {}).get("observed_at_ms"))) if isinstance(attr, dict) else 0
    for snap, is_attr in ((attr, True), (risk, False)):
        if not isinstance(snap, dict):
            continue
        t_ms = int(_f(snap.get("observed_at_ms")))
        if t_ms <= 0:
            dt_obs = _to_utc_dt(str(snap.get("observed_at_utc") or ""))
            t_ms = int(dt_obs.timestamp() * 1000) if dt_obs is not None else 0
        eq = _f(snap.get("equity_usd"))
        flow_opt: float | None = None
        if is_attr:
            if snap.get("net_external_flow_usd") is not None:
                flow_opt = _f(snap.get("net_external_flow_usd"))
            elif _f(snap.get("deposited_capital_usd")) > 0.0:
                flow_opt = _f(snap.get("deposited_capital_usd"))
        else:
            if isinstance(attr, dict) and attr.get("net_external_flow_usd") is not None and (attr_obs_ms <= 0 or t_ms >= attr_obs_ms):
                flow_opt = _f(attr.get("net_external_flow_usd"))
            elif _f(snap.get("capital_base_usd")) > 0.0:
                flow_opt = _f(snap.get("capital_base_usd"))
            elif isinstance(hwm_doc, dict) and hwm_doc.get("net_external_flow_usd") is not None:
                flow_opt = _f(hwm_doc.get("net_external_flow_usd"))
        if t_ms > 0 and eq > 0.0:
            pts.append((t_ms, eq, flow_opt))

    if not pts:
        return [], [], [], [], None, 0.0, 0.0

    pts.sort(key=lambda x: x[0])
    pts = [(t, eq, fl) for (t, eq, _), fl in zip(pts, backfill_capital_base([fl for _, _, fl in pts]), strict=True)]
    base_cap = dep_cap if dep_cap > 0.0 else pts[0][1]
    intra_dates = [
        datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for t, _, _ in pts
    ]
    intra_shares = [
        max(0.0, round(1.0 + (eq - (fl if fl is not None else base_cap)) / base_cap, 6))
        for _, eq, fl in pts
    ]
    cur_eq = pts[-1][1]

    by_day: dict[str, float] = {}
    for (t, _, _), sp in zip(pts, intra_shares, strict=False):
        day_s = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day[day_s] = sp
    if len(by_day) >= 2:
        daily_dates = sorted(by_day.keys())
        daily_shares = [by_day[k] for k in daily_dates]
    else:
        daily_dates = list(intra_dates)
        daily_shares = list(intra_shares)

    persisted_max_dd = max(
        _f((risk or {}).get("max_drawdown_pct")),
        _f((dd_doc or {}).get("max_drawdown_pct")),
        0.0,
    )
    peak_eq = max(_f((risk or {}).get("peak_equity_usd")), _f((dd_doc or {}).get("peak_equity_usd")), 0.0)
    persisted_cur_dd = _f((risk or {}).get("drawdown_from_peak_pct"))
    if persisted_cur_dd <= 0.0 and peak_eq > cur_eq > 0.0 and pts[-1][2] in (None, base_cap):
        persisted_cur_dd = (peak_eq - cur_eq) / peak_eq * 100.0
    return (
        daily_dates,
        daily_shares,
        intra_dates,
        intra_shares,
        cur_eq,
        round(persisted_max_dd, 2),
        round(max(0.0, persisted_cur_dd), 2),
    )
