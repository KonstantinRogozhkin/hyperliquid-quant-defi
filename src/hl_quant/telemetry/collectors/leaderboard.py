"""Unified strategy leaderboard (benchmarks, readiness, capacity), settlement study and per-sleeve live APRs."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder

LbFields = Callable[[str, float], tuple[float, float, float | None, float | None]]
LbCurrentDd = Callable[[str], float | None]
LbNetPnl = Callable[[str, float, float], float]


def _compute_boros_live_apr_and_utilization(
    boros_st: dict[str, Any] | None,
    *,
    capacity_cap_usd: float | None = None,
) -> tuple[float, float]:
    """Compute equity-weighted live portfolio APR % and L2 capacity utilization % for ``boros_paper``."""
    if not isinstance(boros_st, dict):
        return 0.0, 0.0
    es = boros_st["summary"] if isinstance(boros_st.get("summary"), dict) else boros_st
    eq = max(_num(es.get("equity_usd")) or _num(boros_st.get("equity_usd")) or 0.0, 1.0)
    positions = dict_or_empty(boros_st.get("positions"))

    annual_carry_pct_usd = 0.0
    gross_ntl = 0.0
    collat_used = 0.0
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        ntl = max(0.0, _num(pos.get("notional_usd")) or 0.0)
        collat = max(
            0.0,
            _num(pos.get("collateral_posted_usd"))
            or _num(pos.get("margin_locked_usd"))
            or _num(pos.get("boros_margin_usd"))
            or 0.0,
        )
        gross_ntl += ntl
        collat_used += collat

        pos_h = max(0.0, _num(pos.get("hours_held")) or 0.0)
        ewma_apr = _num(pos.get("ewma_spread_apr_pct"))
        nom_apr: float | None = ewma_apr if (pos_h >= 6.0 and ewma_apr is not None) else None
        if nom_apr is None:
            for k in (
                "live_spread_apr_pct",
                "spread_apr_pct",
                "entry_edge_apr_pct",
                "entry_spread_apr_pct",
                "ewma_spread_apr_pct",
                "entry_fixed_apr_pct",
            ):
                v = _num(pos.get(k))
                if v is not None:
                    nom_apr = v
                    break
        locked_roe = _num(pos.get("gross_locked_roe_apr_pct"))
        if locked_roe is None:
            locked_roe = _num(pos.get("locked_roe_at_entry_pct"))

        if nom_apr is not None and nom_apr != 0.0 and ntl > 0.0:
            annual_carry_pct_usd += ntl * nom_apr
        elif locked_roe is not None and collat > 0.0:
            annual_carry_pct_usd += collat * locked_roe
        elif nom_apr is not None and ntl > 0.0:
            annual_carry_pct_usd += ntl * nom_apr

    swept_usd = max(
        0.0,
        _num(boros_st.get("swept_treasury_usd"))
        or _num(es.get("swept_treasury_usd"))
        or 0.0,
    )
    res_apr = max(
        0.0,
        _num(boros_st.get("reserve_apr_pct"))
        or _num(es.get("reserve_apr_pct"))
        or 0.0,
    )
    if swept_usd > 0.0 and res_apr > 0.0:
        annual_carry_pct_usd += swept_usd * res_apr

    if positions or (swept_usd > 0.0 and res_apr > 0.0):
        live_apr = round(annual_carry_pct_usd / eq, 2)
    else:
        live_apr = 0.0
    if live_apr == 0.0:
        explicit_apr = _num(es.get("live_apr_pct"))
        if explicit_apr is None:
            explicit_apr = _num(boros_st.get("blended_portfolio_apr_pct"))
        if explicit_apr is not None and explicit_apr != 0.0:
            live_apr = round(explicit_apr, 2)

    if gross_ntl <= 0.0:
        gross_ntl = max(0.0, _num(boros_st.get("gross_notional_usd")) or 0.0)
    if collat_used <= 0.0:
        collat_used = max(0.0, _num(boros_st.get("collateral_used_usd")) or 0.0)
    eff_cap = capacity_cap_usd if (capacity_cap_usd is not None and capacity_cap_usd > 0.0) else 100_000.0
    if gross_ntl > 0.0:
        util_pct = round(min(999.9, max(0.0, (gross_ntl / eff_cap) * 100.0)), 1)
    elif collat_used > 0.0:
        util_pct = round(min(999.9, max(0.0, (collat_used / eq) * 100.0)), 1)
    else:
        util_pct = 0.0
    return live_apr, util_pct


def _cross_dex_pair_gross(pos: dict[str, Any]) -> float:
    hl_n = _num(pos.get("hl_notional_usd"))
    oth_n = _num(pos.get("other_notional_usd"))
    if hl_n is not None and oth_n is not None and hl_n > 0.0 and oth_n > 0.0:
        return hl_n + oth_n
    return 2.0 * (_num(pos.get("leg_notional_usd")) or 0.0)


def _hip3_pair_gross(pos: dict[str, Any]) -> float:
    s_n = _num(pos.get("short_notional_usd"))
    l_n = _num(pos.get("long_notional_usd"))
    if s_n is not None and l_n is not None and s_n > 0.0 and l_n > 0.0:
        return s_n + l_n
    return 2.0 * (_num(pos.get("leg_notional_usd")) or 0.0)


def _cex_dex_live_apr(cxd: Any) -> float:
    """Equity-weighted live funding spread APR % of the open CEX x DEX pairs."""
    positions = dict_or_empty(cxd.get("positions")) if isinstance(cxd, dict) else {}
    carry = sum(
        (_num(p.get("leg_notional_usd")) or 0.0) * (_num(p.get("live_spread_apr_pct")) or 0.0)
        for p in positions.values()
        if isinstance(p, dict)
    )
    return round(carry / max(_num(cxd.get("equity_usd")) or 0.0, 1.0), 2) if carry else 0.0


def collect_leaderboard(b: _PromBuilder, ctx: MetricsContext) -> None:
    """10. Leaderboard benchmarks, strategy readiness and L2 capacity utilization; indexes rows for later rows."""
    overview = ctx.overview
    analytics = ctx.analytics
    lb_by_id: dict[str, dict[str, Any]] = {}
    btc_beta_by_id: dict[str, float] = {}
    if isinstance(analytics, dict):
        for row in analytics.get("leaderboard") or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            rid = str(row["id"])
            lb_by_id[rid] = row
            if bool(row.get("is_benchmark")):
                asset = rid.removeprefix("bench_").upper()
                blbl = {"asset": asset}
                b.emit("hl_benchmark_price_usd", row.get("spot_price_usd"), help_text="Live benchmark spot price USD", labels=blbl)
                b.emit("hl_benchmark_return_pct", (row.get("gross_returns") or {}).get("all_time"), help_text="Benchmark trailing 1Y (370D) cumulative return %", labels=blbl)
                b.emit("hl_benchmark_max_dd_pct", row.get("max_dd_gross_pct"), help_text="Benchmark trailing 1Y (370D) max drawdown %", labels=blbl)
            else:
                rd = row.get("readiness")
                if isinstance(rd, dict) and rd.get("score_pct") is not None:
                    b.emit(
                        "hl_strategy_readiness_score_pct",
                        rd.get("score_pct"),
                        help_text="6-axis Strategy Readiness Score (0-100%)",
                        labels={"strategy": rid, "tier": str(rd.get("tier") or "Observation")},
                    )
                cap = row.get("capacity")
                if isinstance(cap, dict) and cap.get("utilization_pct") is not None:
                    cap_util_val = _num(cap.get("utilization_pct"))
                    if rid == "boros_paper" and (cap_util_val is None or cap_util_val <= 0.0):
                        _, boros_pos_util = _compute_boros_live_apr_and_utilization(
                            overview["boros_paper"] if isinstance(overview.get("boros_paper"), dict) else None,
                            capacity_cap_usd=_num(cap.get("capacity_cap_usd")),
                        )
                        if boros_pos_util > 0.0:
                            cap_util_val = boros_pos_util
                    b.emit(
                        "hl_strategy_capacity_utilization_pct",
                        cap_util_val if cap_util_val is not None else cap.get("utilization_pct"),
                        help_text="Strategy L2 Capacity Utilization %",
                        labels={"strategy": rid},
                    )
        btc_exp = (analytics.get("market_exposure") or {}).get("BTC") or {}
        for erow in btc_exp.get("rows") or []:
            if isinstance(erow, dict) and erow.get("id") and _num(erow.get("beta")) is not None:
                btc_beta_by_id[str(erow["id"])] = float(erow["beta"])
    ctx.lb_by_id = lb_by_id
    ctx.btc_beta_by_id = btc_beta_by_id


def leaderboard_lookups(ctx: MetricsContext) -> tuple[LbFields, LbCurrentDd, LbNetPnl]:
    """Return the leaderboard lookup closures (``_lb_fields``, ``_lb_current_dd``, ``_lb_net_pnl_usd``)."""
    lb_by_id = ctx.lb_by_id
    btc_beta_by_id = ctx.btc_beta_by_id

    def _lb_fields(lb_id: str, fallback_ret: float) -> tuple[float, float, float | None, float | None]:
        row = lb_by_id.get(lb_id) or {}
        net_r = _num((row.get("net_returns") or {}).get("all_time"))
        max_dd = _num(row.get("max_dd_gross_pct"))
        sh90 = _num(row.get("sharpe_gross"))
        beta = btc_beta_by_id.get(lb_id)
        return (
            net_r if net_r is not None else fallback_ret,
            max_dd if max_dd is not None else 0.0,
            sh90,
            beta,
        )

    def _lb_current_dd(lb_id: str) -> float | None:
        return _num((lb_by_id.get(lb_id) or {}).get("current_dd_gross_pct"))

    def _lb_net_pnl_usd(lb_id: str, sc_val: float, eq_val: float) -> float:
        row = lb_by_id.get(lb_id)
        if isinstance(row, dict) and sc_val > 0.0:
            sp_net = _num(row.get("share_price_net"))
            if sp_net is not None:
                return round(sc_val * (sp_net - 1.0), 2)
            nr = _num((row.get("net_returns") or {}).get("all_time"))
            if nr is not None:
                return round(sc_val * (nr / 100.0), 2)
        return round(eq_val - sc_val, 2)

    return _lb_fields, _lb_current_dd, _lb_net_pnl_usd


def collect_settlement_study(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Settlement study degradation flag (<80% of requested coins collected)."""
    overview = ctx.overview
    s_meta = overview.get("settlement_last_attempt") or overview.get("settlement_meta")
    if isinstance(s_meta, dict):
        degraded_val: bool | None = None
        if "degraded" in s_meta and s_meta.get("degraded") is not None:
            degraded_val = bool(s_meta.get("degraded"))
        req_c = _num(s_meta.get("coins_requested"))
        col_c = _num(s_meta.get("coins_collected"))
        if req_c is not None and req_c > 0 and col_c is not None:
            ratio_degraded = bool(int(col_c) < math.ceil(0.8 * int(req_c)))
            degraded_val = bool(degraded_val or ratio_degraded) if degraded_val is not None else ratio_degraded
        if degraded_val is not None:
            b.emit(
                "hl_settlement_study_degraded",
                degraded_val,
                help_text="1 if latest settlement study run collected <80% of requested coins",
            )


def collect_sleeve_live_aprs(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Pre-compute per-sleeve live APRs (no emission) so Capital Autopilot reports its allocation-weighted APR."""
    overview = ctx.overview
    sp = ctx.sp
    cdp = ctx.cdp
    hp = ctx.hp
    hlp_apr_val = ctx.hlp_apr_val
    ap_st = ctx.ap_st
    lb_by_id = ctx.lb_by_id
    sp_live_apr = (_num(sp.get("blended_portfolio_apr_pct")) or 0.0) if isinstance(sp, dict) else 0.0
    cd_live_apr = 0.0
    if isinstance(cdp, dict):
        cd_eq_tmp = max(_num(cdp.get("equity_usd")) or 0.0, 1.0)
        cpos_tmp = cdp.get("positions") or {}
        if isinstance(cpos_tmp, dict):
            cd_live_apr = round(
                sum(
                    (0.5 * _cross_dex_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0)
                    for p in cpos_tmp.values()
                    if isinstance(p, dict)
                )
                / cd_eq_tmp,
                2,
            )
    hp_live_apr = 0.0
    if isinstance(hp, dict):
        hp_eq_tmp = max(_num(hp.get("equity_usd")) or 0.0, 1.0)
        hpos_tmp = hp.get("positions") or {}
        if isinstance(hpos_tmp, dict):
            hp_live_apr = round(
                sum(
                    (0.5 * _hip3_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0)
                    for p in hpos_tmp.values()
                    if isinstance(p, dict)
                )
                / hp_eq_tmp,
                2,
            )
    hlp_live_apr = (
        hlp_apr_val
        if hlp_apr_val is not None
        else ((_num(sp.get("hlp_apr_pct")) or 0.0) if isinstance(sp, dict) else 0.0)
    )
    tier0_live_apr = 5.0
    if isinstance(ap_st, dict) and isinstance(ap_st.get("risk_telemetry"), dict):
        t0_val = _num(ap_st["risk_telemetry"].get("tier0_lending_apr_pct"))
        if t0_val is not None and t0_val > 0.0:
            tier0_live_apr = t0_val
    boros_live_apr, boros_util_pct = _compute_boros_live_apr_and_utilization(
        overview["boros_paper"] if isinstance(overview.get("boros_paper"), dict) else None,
        capacity_cap_usd=_num(((lb_by_id.get("boros_paper") or {}).get("capacity") or {}).get("capacity_cap_usd")),
    )
    # Only sleeves with an observable carry rate: the XS, Stat-Arb, Micro-Alpha, MM and CTA books have
    # none, and the fund row reports their weight in hl_autopilot_live_apr_uncovered_weight_pct.
    sleeve_apr_map = {
        "spot_perp_paper": sp_live_apr,
        "cross_dex_paper": cd_live_apr,
        "cex_dex_paper": _cex_dex_live_apr(overview.get("cex_dex_paper")),
        "hip3_paper": hp_live_apr,
        "boros_paper": boros_live_apr,
        "tier0_lending_reserve": tier0_live_apr,
        "hlp_savings_reserve": hlp_live_apr,
    }
    stack_apr = _num(ap_st.get("yield_stack_apr_pct")) if isinstance(ap_st, dict) else None
    if stack_apr is not None:
        sleeve_apr_map["hyperevm_yield_stack"] = stack_apr
    ctx.sp_live_apr = sp_live_apr
    ctx.sleeve_apr_map = sleeve_apr_map
    ctx.boros_live_apr = boros_live_apr
    ctx.boros_util_pct = boros_util_pct
