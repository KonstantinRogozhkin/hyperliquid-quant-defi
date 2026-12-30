"""Adapter mapping ``hl_nmr_hedge`` artifacts onto the unified desk analytics & updates contracts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty, read_json_safe

NMR_HEDGE_STATE_REL = "hl_nmr_hedge/state.json"
NMR_HEDGE_LEDGER_REL = "hl_nmr_hedge/ledger.jsonl"


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 or abs(v) < 1e-12 else v


def _num(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _parse_iso_day_and_ts(raw: Any) -> tuple[str, str] | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_u = dt.astimezone(timezone.utc)
        return dt_u.strftime("%Y-%m-%d"), dt_u.isoformat()
    except ValueError:
        return None


def _read_ledger_rows(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = ledger_path.read_text(encoding="utf-8")
    except OSError as exc:
        note_degraded(__name__, "read_nmr_hedge_ledger", exc)
        return []
    for idx, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except ValueError as exc:
            note_degraded(__name__, f"parse_nmr_hedge_ledger_line_{idx}", exc)
            continue
        if isinstance(rec, dict):
            rows.append(rec)
    return rows


def _venue_net_pnl(venue: dict[str, Any]) -> float:
    return (
        _num(venue.get("total_funding_usd"))
        + _num(venue.get("total_price_pnl_usd"))
        + _num(venue.get("total_earn_usd"))
        - abs(_num(venue.get("total_fees_usd")))
    )


def _first_ledger_eq(rows: list[dict[str, Any]], key: str) -> float | None:
    for rec in rows:
        val = _num(rec.get(key))
        if val > 0.0:
            return val
    return None


def _infer_venue_start(venue: dict[str, Any], cur_eq: float, first_ledger_eq: float | None) -> float:
    """Keep inception capital fixed when liquidation penalties occurred."""
    if int(_num(venue.get("liquidated_bars"))) > 0 and first_ledger_eq is not None:
        return first_ledger_eq
    return cur_eq - _venue_net_pnl(venue)


def _implied_mark_px(coin: str, dec: dict[str, Any], qty_key: str, ntl_key: str) -> float | None:
    if coin == "NMR":
        mark = _num(dec.get("nmr_mark_price"))
        return mark if mark > 0.0 else None
    t_qty = abs(_num(dict_or_empty(dec.get(qty_key)).get(coin)))
    t_ntl = abs(_num(dict_or_empty(dec.get(ntl_key)).get(coin)))
    return (t_ntl / t_qty) if (t_qty > 1e-12 and t_ntl > 0.0) else None


def load_nmr_hedge_series(
    data_root: Path,
) -> tuple[list[str], list[float], list[str], list[float], float | None, dict[str, Any] | None]:
    """Load daily & intraday total-equity share curve for ``nmr_hedge_paper``."""
    st = read_json_safe(data_root / NMR_HEDGE_STATE_REL)
    if not isinstance(st, dict) or not st.get("last_bar_ms"):
        return [], [], [], [], None, None

    bb = dict_or_empty(st.get("bybit"))
    hl = dict_or_empty(st.get("hyperliquid"))
    cur_nmr_eq = _num(st.get("nmr_eq_usd"))
    cur_bb_eq = _num(bb.get("equity_usd"))
    cur_hl_eq = _num(hl.get("equity_usd"))
    cur_total = cur_nmr_eq + cur_bb_eq + cur_hl_eq
    if cur_total <= 0.0:
        return [], [], [], [], None, st

    rows = _read_ledger_rows(data_root / NMR_HEDGE_LEDGER_REL)
    intra_pts: list[tuple[str, str, float]] = []
    for rec in rows:
        parsed = _parse_iso_day_and_ts(rec.get("bar_utc") or rec.get("tick_utc"))
        if parsed is None:
            continue
        tot = _num(rec.get("nmr_eq_usd")) + _num(rec.get("bybit_eq_usd")) + _num(rec.get("hl_eq_usd"))
        if tot > 0.0:
            intra_pts.append((parsed[0], parsed[1], tot))

    cur_parsed = _parse_iso_day_and_ts(st.get("last_bar_utc") or st.get("updated_at_utc"))
    if cur_parsed is not None and (not intra_pts or intra_pts[-1][1] != cur_parsed[1]):
        intra_pts.append((cur_parsed[0], cur_parsed[1], cur_total))

    if not intra_pts:
        return [], [], [], [], round(cur_total, 2), st

    nmr_start = _first_ledger_eq(rows, "nmr_eq_usd")
    if nmr_start is None:
        nmr_start = cur_nmr_eq
    bb_start = _infer_venue_start(bb, cur_bb_eq, _first_ledger_eq(rows, "bybit_eq_usd"))
    hl_start = _infer_venue_start(hl, cur_hl_eq, _first_ledger_eq(rows, "hl_eq_usd"))
    start_total = nmr_start + bb_start + hl_start
    base = start_total if start_total > 0.0 else intra_pts[0][2]

    day_close: dict[str, float] = {}
    intra_dates: list[str] = []
    intra_shares: list[float] = []
    for day, ts_iso, tot in intra_pts:
        sh = round(tot / base, 6)
        day_close[day] = sh
        intra_dates.append(ts_iso)
        intra_shares.append(sh)

    daily_dates = sorted(day_close.keys())
    daily_shares = [day_close[d] for d in daily_dates]
    if len(daily_dates) < 2 and len(intra_dates) >= 2:
        return intra_dates, intra_shares, intra_dates, intra_shares, round(cur_total, 2), st
    return daily_dates, daily_shares, intra_dates, intra_shares, round(cur_total, 2), st


def compute_nmr_hedge_pnl_bridge(data_root: Path) -> dict[str, Any]:
    """Sum venue-level funding, price MTM (incl. Spot NMR), Earn yield, and fees for ``nmr_hedge_paper``."""
    st_dict = dict_or_empty(read_json_safe(data_root / NMR_HEDGE_STATE_REL))
    bb = dict_or_empty(st_dict.get("bybit"))
    hl = dict_or_empty(st_dict.get("hyperliquid"))

    cur_nmr_eq = _num(st_dict.get("nmr_eq_usd"))
    rows = _read_ledger_rows(data_root / NMR_HEDGE_LEDGER_REL)
    nmr_start = _first_ledger_eq(rows, "nmr_eq_usd")
    nmr_spot_mtm = (cur_nmr_eq - nmr_start) if nmr_start is not None else 0.0
    bb_start = _infer_venue_start(bb, _num(bb.get("equity_usd")), _first_ledger_eq(rows, "bybit_eq_usd"))
    hl_start = _infer_venue_start(hl, _num(hl.get("equity_usd")), _first_ledger_eq(rows, "hl_eq_usd"))
    liq_residual = (
        (_num(bb.get("equity_usd")) - (bb_start + _venue_net_pnl(bb)))
        + (_num(hl.get("equity_usd")) - (hl_start + _venue_net_pnl(hl)))
    )

    gross_funding = _num(bb.get("total_funding_usd")) + _num(hl.get("total_funding_usd"))
    gross_price = _num(bb.get("total_price_pnl_usd")) + _num(hl.get("total_price_pnl_usd")) + nmr_spot_mtm + liq_residual
    idle_earn = _num(bb.get("total_earn_usd")) + _num(hl.get("total_earn_usd"))
    fees_abs = abs(_num(bb.get("total_fees_usd"))) + abs(_num(hl.get("total_fees_usd")))

    total_gross = gross_funding + gross_price + idle_earn
    net_total = total_gross - fees_abs
    gross_alpha = gross_funding + gross_price
    if fees_abs <= 1e-9:
        cost_ratio: float | None = 0.0
    elif gross_alpha > 1e-4:
        cost_ratio = round(fees_abs / gross_alpha, 2)
    else:
        cost_ratio = None

    return {
        "gross_funding_usd": round(gross_funding, 2),
        "gross_basis_or_pair_mtm_usd": round(gross_price, 2),
        "idle_reserve_yield_usd": round(idle_earn, 2),
        "total_gross_income_usd": round(total_gross, 2),
        "entry_exit_fees_usd": _clean_zero(round(-fees_abs, 2)),
        "slippage_impact_usd": 0.0,
        "total_execution_costs_usd": _clean_zero(round(-fees_abs, 2)),
        "net_total_pnl_usd": round(net_total, 2),
        "cost_to_gross_alpha_ratio": cost_ratio,
    }


def compute_nmr_hedge_exposure(state_doc: dict[str, Any]) -> tuple[float, float]:
    """Return ``(gross_leverage, net_exposure_pct)`` across Spot NMR + Bybit + Hyperliquid."""
    bb = dict_or_empty(state_doc.get("bybit"))
    hl = dict_or_empty(state_doc.get("hyperliquid"))
    dec = dict_or_empty(state_doc.get("last_decision"))

    nmr_eq = _num(state_doc.get("nmr_eq_usd"))
    total_eq = max(nmr_eq + _num(bb.get("equity_usd")) + _num(hl.get("equity_usd")), 1.0)

    short_usd = 0.0
    bb_pos = dict_or_empty(bb.get("positions_qty"))
    hl_pos = dict_or_empty(hl.get("positions_qty"))

    for coin, qty in bb_pos.items():
        q_abs = abs(_num(qty))
        if q_abs <= 1e-12:
            continue
        c_str = str(coin)
        mark = _implied_mark_px(c_str, dec, "nmr_proxy_targets_short_qty", "nmr_proxy_targets_notional_usd")
        if mark is None and c_str != "NMR":
            mark = _implied_mark_px(c_str, dec, "bear_targets_short_qty", "bear_targets_notional_usd")
        if mark is not None:
            short_usd += q_abs * mark
    for coin, qty in hl_pos.items():
        q_abs = abs(_num(qty))
        if q_abs <= 1e-12:
            continue
        mark = _implied_mark_px(str(coin), dec, "bear_targets_short_qty", "bear_targets_notional_usd")
        if mark is not None:
            short_usd += q_abs * mark

    gross_lev = round((nmr_eq + short_usd) / total_eq, 3)
    net_pct = _clean_zero(round(((nmr_eq - short_usd) / total_eq) * 100.0, 2))
    return gross_lev, net_pct


def build_nmr_hedge_updates(data_root: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Build chronological bilingual updates from ``hl_nmr_hedge/ledger.jsonl``."""
    rows = _read_ledger_rows(data_root / NMR_HEDGE_LEDGER_REL)
    if not rows:
        return []
    out: list[dict[str, Any]] = []
    for rec in rows[-max(1, int(limit)):]:
        bar_utc = str(rec.get("bar_utc") or rec.get("tick_utc") or "")
        ts_ms = 0
        if bar_utc:
            try:
                dt = datetime.fromisoformat(bar_utc.replace("Z", "+00:00"))
                ts_ms = int(dt.timestamp() * 1000.0)
            except ValueError:
                ts_ms = 0
        tot = _num(rec.get("nmr_eq_usd")) + _num(rec.get("bybit_eq_usd")) + _num(rec.get("hl_eq_usd"))
        nmr_short = abs(_num(rec.get("nmr_short_qty")))
        mmr = _num(rec.get("bybit_max_mmr_util_pct"))
        out.append(
            {
                "ts_ms": ts_ms,
                "observed_at_utc": bar_utc,
                "strategy_id": "nmr_hedge_paper",
                "category": "hedge",
                "title_en": f"Counter-NMR 4h Tick (${tot:,.0f} NAV, short {nmr_short:.1f} NMR, MMR {mmr:.1f}%)",
                "title_ru": f"Тик Counter-NMR 4ч (${tot:,.0f} NAV, шорт {nmr_short:.1f} NMR, MMR {mmr:.1f}%)",
            }
        )
    return out


def append_nmr_hedge_leverage_row(
    data_root: Path,
    leverage_rows: list[dict[str, Any]],
    strategy_name: str,
) -> None:
    """Append ``nmr_hedge_paper`` leverage summary when its state checkpoint exists."""
    st = read_json_safe(data_root / NMR_HEDGE_STATE_REL)
    if not isinstance(st, dict) or not st.get("last_bar_ms"):
        return
    lev, net_pct = compute_nmr_hedge_exposure(st)
    leverage_rows.append(
        {
            "id": "nmr_hedge_paper",
            "strategy": strategy_name,
            "current_leverage": lev,
            "leverage_30d_avg": lev,
            "leverage_30d_max": lev,
            "net_exposure_pct": net_pct,
            "nav_guard_triggers": 0,
        }
    )


def append_nmr_hedge_series(
    data_root: Path,
    leaderboard: list[dict[str, Any]],
    curves: dict[str, dict[str, Any]],
    intraday_map: dict[str, tuple[list[str], list[float]]],
    window_ticks: dict[str, tuple[list[str], list[float], list[float] | None]],
    corr_inputs: dict[str, Any],
    ols_strat_inputs: dict[str, tuple[str, Any]],
    *,
    strategy_name: str,
    compute_perf_fn: Any,
    with_anchor_fn: Any,
    canonical_id_fn: Any,
    mode_fn: Any,
    series_cls: Any,
) -> None:
    """Append ``nmr_hedge_paper`` row and curve to desk analytics accumulators."""
    nmr_dates, nmr_shares, nmr_intra_d, nmr_intra_g, nmr_eq, _nmr_st = load_nmr_hedge_series(data_root)
    if not (nmr_dates and nmr_shares):
        return
    nmr_row = compute_perf_fn(
        strategy_id="nmr_hedge_paper",
        name=strategy_name,
        category="Tail Hedge",
        dates=nmr_dates,
        gross_shares=nmr_shares,
        net_shares=nmr_shares,
        equity_usd=nmr_eq,
        mgmt_fee_pct=0.0,
        perf_fee_pct=0.0,
        is_benchmark=False,
        inception_share=1.0,
        intraday_dates=nmr_intra_d or None,
        intraday_gross_shares=nmr_intra_g or None,
        intraday_net_shares=nmr_intra_g or None,
    )
    nmr_row["fee_schedule"] = "Paper (10 bps RT + live funding)"
    nmr_row["is_experimental"] = False
    leaderboard.append(nmr_row)
    if nmr_intra_d and nmr_intra_g:
        intraday_map["nmr_hedge_paper"] = (list(nmr_intra_d), list(nmr_intra_g))
        window_ticks["nmr_hedge_paper"] = (list(nmr_intra_d), list(nmr_intra_g), None)
    nmr_c_dates, nmr_c_g, nmr_c_n = with_anchor_fn(nmr_dates, nmr_shares, nmr_shares)
    curves["nmr_hedge_paper"] = {
        "id": "nmr_hedge_paper",
        "strategy_id": canonical_id_fn("nmr_hedge_paper"),
        "mode": mode_fn("nmr_hedge_paper"),
        "name": strategy_name,
        "category": "Tail Hedge",
        "is_benchmark": False,
        "is_experimental": False,
        "dates": nmr_c_dates,
        "gross_shares": nmr_c_g,
        "net_shares": nmr_c_n,
        "inception_share": 1.0,
    }
    if len(nmr_dates) >= 2:
        nmr_ser = series_cls(nmr_shares, index=[d[:10] for d in nmr_dates]).groupby(level=0).last()
        corr_inputs["nmr_hedge_paper"] = nmr_ser
        ols_strat_inputs["nmr_hedge_paper"] = (strategy_name, nmr_ser)
