"""Net directional exposure of the market-neutral sleeves (INV-08)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.diagnostics.health_sla import _ALL_PAPER_SLEEVE_FOLDERS, _MARKET_NEUTRAL_SLEEVES, _f, _opt_f
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant
from hl_quant.diagnostics.standards import canonical_strategy_id


def _ticks_peak(ticks_p: Path, min_ts_ms: int) -> tuple[bool, float, float]:
    """``(found, peak_pct, peak_usd)`` over the ticks since ``min_ts_ms``.

    A ledger that fails half-way returns the peak of the rows read before the failure.
    """
    found = False
    peak_pct = 0.0
    peak_usd = 0.0
    if ticks_p.is_file():
        try:
            from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

            df_t = _read_parquet_cached(ticks_p)
            if df_t is not None and not df_t.empty:
                ts_col = "ts_ms" if "ts_ms" in df_t.columns else ("tick_ms" if "tick_ms" in df_t.columns else None)
                if ts_col:
                    df_w = df_t[df_t[ts_col].astype(float) >= float(min_ts_ms)]
                    if not df_w.empty:
                        found = True
                        eq_col = (
                            "net_equity_usd"
                            if "net_equity_usd" in df_w.columns
                            else ("equity_usd" if "equity_usd" in df_w.columns else None)
                        )
                        for row in df_w.to_dict(orient="records"):
                            eq_r = max(_f(row.get(eq_col), 25_000.0) if eq_col else 25_000.0, 1.0)
                            nd_u = _opt_f(row.get("net_dollar_exposure_usd"))
                            nd_p = _opt_f(row.get("net_delta_pct"))
                            if nd_u is not None:
                                u_val = abs(nd_u)
                                p_val = (u_val / eq_r) * 100.0
                            elif nd_p is not None:
                                p_val = abs(nd_p)
                                u_val = eq_r * (p_val / 100.0)
                            else:
                                continue
                            if p_val > peak_pct:
                                peak_pct = p_val
                                peak_usd = u_val
        except Exception as exc:
            note_degraded(__name__, "net_delta_peak", exc)
    return found, peak_pct, peak_usd


def _signed_positions_usd(pos_map: dict[str, Any]) -> float:
    """Net signed notional of a book; every engine names its legs differently."""
    signed_sum = 0.0
    for p in pos_map.values():
        if not isinstance(p, dict):
            continue
        sn = _opt_f(p.get("signed_notional_usd"))
        if sn is not None:
            signed_sum += sn
        elif "spot_notional_usd" in p or "perp_notional_usd" in p:
            sp_sign = -1.0 if str(p.get("direction") or "").strip().lower() == "reverse" else 1.0
            signed_sum += sp_sign * (abs(_f(p.get("spot_notional_usd"))) - abs(_f(p.get("perp_notional_usd"))))
        elif "notional_a_usd" in p or "notional_b_usd" in p:
            sgn_a = _f(p.get("sign_a"), 1.0)
            sgn_a = 1.0 if sgn_a >= 0.0 else -1.0
            sgn_b = _opt_f(p.get("sign_b"))
            sgn_b = (1.0 if sgn_b >= 0.0 else -1.0) if sgn_b is not None else -sgn_a
            signed_sum += sgn_a * abs(_f(p.get("notional_a_usd"))) + sgn_b * abs(_f(p.get("notional_b_usd")))
        elif "long_notional_usd" in p or "short_notional_usd" in p:
            signed_sum += abs(_f(p.get("long_notional_usd"))) - abs(_f(p.get("short_notional_usd")))
        elif "hl_notional_usd" in p or "other_notional_usd" in p or "cex_notional_usd" in p:
            hl_s = _f(p.get("hl_sign"), 1.0)
            hl_s = 1.0 if hl_s >= 0 else -1.0
            hedge_leg = p.get("other_notional_usd") if "other_notional_usd" in p else p.get("cex_notional_usd")
            signed_sum += hl_s * (abs(_f(p.get("hl_notional_usd"))) - abs(_f(hedge_leg)))
        else:
            ntl = _f(p.get("notional_usd"))
            side_s = str(p.get("side") or "").strip().lower()
            if side_s in {"short", "sell"}:
                signed_sum -= abs(ntl)
            elif side_s in {"long", "buy"}:
                signed_sum += abs(ntl)
    return signed_sum


def _state_exposure(st_doc: dict[str, Any]) -> tuple[float, float]:
    """``(pct of equity, USD)`` of the last state: reported net exposure first, then the open positions."""
    eq_s = max(_f(st_doc.get("equity_usd"), 25_000.0), 1.0)
    rt_s = dict_or_empty(st_doc.get("risk_telemetry"))
    state_nd_u = _opt_f(st_doc.get("net_dollar_exposure_usd"))
    state_nd_p = _opt_f(st_doc.get("net_delta_pct"))
    rt_nd_p = _opt_f(rt_s.get("net_delta_pct"))
    if state_nd_u is not None:
        u_val = abs(state_nd_u)
        p_val = (u_val / eq_s) * 100.0
    elif state_nd_p is not None:
        p_val = abs(state_nd_p)
        u_val = eq_s * (p_val / 100.0)
    elif rt_nd_p is not None:
        p_val = abs(rt_nd_p)
        u_val = eq_s * (p_val / 100.0)
    else:
        pos_map = st_doc.get("positions")
        if isinstance(pos_map, dict) and pos_map:
            signed_sum = _signed_positions_usd(pos_map)
            u_val = abs(signed_sum)
            p_val = (u_val / eq_s) * 100.0
        else:
            p_val = 0.0
            u_val = 0.0
    return p_val, u_val


def _windowed_neutrality_peak(
    data_root: Path,
    sid: str,
    st_doc: dict[str, Any],
    folder_name: str | None,
    min_ts_ms: int,
) -> tuple[float, float] | None:
    """Return (max_dir_pct, max_dir_usd) from post-cutoff ticks/state when available."""
    if min_ts_ms <= 0 or sid == "micro_alpha_paper":
        return None
    found = False
    peak_pct = 0.0
    peak_usd = 0.0
    if folder_name:
        found, peak_pct, peak_usd = _ticks_peak(data_root / folder_name / "ticks.parquet", min_ts_ms)
    last_ms = int(_f(st_doc.get("last_tick_ms") or st_doc.get("observed_at_ms") or 0))
    if last_ms >= min_ts_ms:
        found = True
        p_val, u_val = _state_exposure(st_doc)
        if p_val > peak_pct:
            peak_pct = p_val
            peak_usd = u_val
    if not found:
        return None
    return round(peak_pct, 2), round(peak_usd, 2)


def _state_only_exposure(
    sid: str, st: dict[str, Any], closed_by_strat: dict[str, list[dict[str, Any]]]
) -> tuple[float, float, bool]:
    """Direct lightweight check when analytics wasn't passed (e.g. direct unit call): ``(pct, usd, hedged)``."""
    eq_s = max(_f(st.get("equity_usd"), 25_000.0), 1.0)
    max_dir_usd = 0.0
    hedged = True
    if sid == "micro_alpha_paper":
        # Check open positions & settlement_positions + 24h closed unhedged trades
        unh_open = 0.0
        for p in (st.get("positions") or {}).values() if isinstance(st.get("positions"), dict) else ():
            if isinstance(p, dict) and p.get("status") == "open":
                unh_open += abs(_f(p.get("notional_usd")))
                hedged = False
        for sp_p in (
            (st.get("settlement_positions") or {}).values() if isinstance(st.get("settlement_positions"), dict) else ()
        ):
            if isinstance(sp_p, dict):
                if not bool(sp_p.get("beta_hedged", False)):
                    unh_open += abs(_f(sp_p.get("notional_usd")))
                    hedged = False
                else:
                    unh_open += abs(_f(sp_p.get("unhedged_beta_usd")))
        unh_24h = 0.0
        for tr in closed_by_strat.get("micro_alpha_paper", []):
            u_b = _opt_f(dict_or_empty(tr.get("event_timing")).get("avg_unhedged_beta_usd"))
            if u_b is not None and u_b > 0.0:
                unh_24h += u_b
                hedged = False
        max_dir_usd = max(unh_open, unh_24h, _f(st.get("avg_unhedged_beta_usd")))
    else:
        rt_s = dict_or_empty(st.get("risk_telemetry"))
        nd_p = abs(_f(st.get("net_delta_pct"), _f(rt_s.get("net_delta_pct"), 0.0)))
        max_dir_usd = eq_s * (nd_p / 100.0)
    max_dir_pct = round((max_dir_usd / eq_s) * 100.0, 2) if eq_s > 0.0 else 0.0
    return max_dir_pct, max_dir_usd, hedged


def check_inv08(ctx: InvariantContext) -> dict[str, Any]:
    """Market Neutral sleeves: max_net_directional_pct_nav < 5%"""
    data_root, ov, analytics = ctx.data_root, ctx.carry_books.overview, ctx.analytics
    norm_window, cutoff_ms = ctx.window, ctx.cutoff_ms
    lb_by_sid: dict[str, dict[str, Any]] = {}
    if isinstance(analytics, dict):
        for r in analytics.get("leaderboard") or []:
            if isinstance(r, dict):
                cs = canonical_strategy_id(r.get("strategy_id") or r.get("id"))
                if cs:
                    lb_by_sid[cs] = r
    mn_breaches: list[dict[str, Any]] = []
    folder_map = dict(_ALL_PAPER_SLEEVE_FOLDERS)
    for sid in _MARKET_NEUTRAL_SLEEVES:
        lb_row = lb_by_sid.get(sid)
        na = (
            lb_row["neutrality_audit"]
            if isinstance(lb_row, dict) and isinstance(lb_row.get("neutrality_audit"), dict)
            else None
        )
        folder = folder_map.get(sid)
        st = (
            ov[sid]
            if isinstance(ov.get(sid), dict)
            else (read_json_safe(data_root / folder / "state.json") if folder else None)
        ) or {}
        win_peak = (
            _windowed_neutrality_peak(data_root, sid, st, folder, cutoff_ms)
            if (norm_window == "since_deploy" and cutoff_ms > 0)
            else None
        )
        if win_peak is not None:
            max_dir_pct, max_dir_usd = win_peak
            hedged = bool(na.get("is_hedged_structure", True)) if na is not None else True
        elif na is not None:
            max_dir_pct = _f(na.get("max_net_directional_pct_nav"))
            max_dir_usd = _f(na.get("max_net_directional_usd_24h"))
            hedged = bool(na.get("is_hedged_structure", True))
        else:
            max_dir_pct, max_dir_usd, hedged = _state_only_exposure(sid, st, ctx.closed_by_strat)
        if max_dir_pct >= 5.0:
            mn_breaches.append(
                {
                    "strategy_id": sid,
                    "is_hedged_structure": hedged,
                    "max_net_directional_usd_24h": round(max_dir_usd, 2),
                    "max_net_directional_pct_nav": round(max_dir_pct, 2),
                }
            )
    inv08_fail = bool(mn_breaches)
    worst_mn = max(mn_breaches, key=lambda x: x["max_net_directional_pct_nav"]) if mn_breaches else None
    return make_invariant(
        "INV-08",
        code="MARKET_NEUTRAL_DIRECTIONAL_BREACH",
        status="FAIL" if inv08_fail else "PASS",
        severity="critical" if inv08_fail else "ok",
        component=worst_mn["strategy_id"] if worst_mn else "market_neutral",
        formula="Market Neutral max_net_directional_pct_nav < 5%",
        message=(
            f"{worst_mn['strategy_id']} reached {worst_mn['max_net_directional_pct_nav']:.1f}% NAV net directional exposure "
            f"(${worst_mn['max_net_directional_usd_24h']:,.0f}, hedged={worst_mn['is_hedged_structure']})"
            if (inv08_fail and worst_mn)
            else "All Market Neutral sleeves remain below 5% NAV directional exposure"
        ),
        metric_value=worst_mn["max_net_directional_pct_nav"] if worst_mn else 0.0,
        threshold=5.0,
        evidence={"breaches": mn_breaches},
    )
