"""Metamodel observation paper (5 bps) gauges and its ``metamodel_5bps`` strategy row."""

from __future__ import annotations

from typing import Any

from hl_quant.telemetry.collectors.leaderboard import leaderboard_lookups
from hl_quant.telemetry.collectors.strategies import _emit_strategy_row
from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder


def _metamodel_position_gross(pos: dict[str, Any]) -> float:
    hl_w = abs(_num(pos.get("hl_weight")) or 0.0)
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_w = sum(abs(_num(v) or 0.0) for v in legs.values())
    else:
        cex_w = abs(_num(pos.get("cex_weight")) or 0.0)
    return hl_w + cex_w


def collect_metamodel_paper(b: _PromBuilder, ctx: MetricsContext) -> None:
    """6. Metamodel observation paper (5 bps); resolves the disabled state from paper/freshness/job."""
    overview = ctx.overview
    ws = ctx.ws
    freshness = ctx.freshness
    paper = overview.get("paper")
    mm_job = next(
        (j for j in ((ws.get("jobs") or []) if isinstance(ws, dict) else []) if isinstance(j, dict) and str(j.get("name") or "") == "metamodel_paper"),
        None,
    )
    mm_fresh = freshness["metamodel_paper"] if isinstance(freshness, dict) and isinstance(freshness.get("metamodel_paper"), dict) else {}
    metamodel_disabled = bool(
        (isinstance(paper, dict) and paper.get("disabled") is True)
        or (mm_fresh.get("disabled") is True)
        or (
            isinstance(mm_job, dict)
            and (mm_job.get("enabled") is False or str(mm_job.get("state") or "").strip().lower() == "disabled")
        )
    )
    if isinstance(paper, dict):
        b.emit("hl_metamodel_paper_equity_usd", paper.get("equity_usd"), help_text="Metamodel observation paper equity USD (5 bps)")
        b.emit("hl_metamodel_paper_return_pct", paper.get("return_pct"), help_text="Metamodel observation paper return %")
        b.emit(
            "hl_metamodel_paper_active_positions",
            0 if metamodel_disabled else paper.get("active_positions"),
            help_text="Active metamodel paper positions",
        )
        b.emit("hl_metamodel_paper_ticks_total", paper.get("ticks"), metric_type="counter", help_text="Total metamodel paper ticks")
        if _num(paper.get("nav_guard_triggers")) is not None:
            b.emit(
                "hl_metamodel_nav_guard_triggers_total",
                paper.get("nav_guard_triggers"),
                metric_type="counter",
                help_text="Metamodel paper bounded NAV sanity guard triggers",
            )
    ctx.paper = paper
    ctx.metamodel_disabled = metamodel_disabled


def collect_metamodel_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``metamodel_5bps`` observation strategy row (counted as core only when Autopilot allocates to it)."""
    overview = ctx.overview
    paper = ctx.paper
    metamodel_disabled = ctx.metamodel_disabled
    ap_st = ctx.ap_st
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    exp_open_pos = ctx.exp_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    if isinstance(paper, dict):
        eq = _num(paper.get("equity_usd")) or 0.0
        sc = _num(paper.get("starting_capital_usd")) or 100_000.0
        ret = _num(paper.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("metamodel", ret)
        pos_cnt = 0 if metamodel_disabled else int(_num(paper.get("active_positions")) or 0)
        paper_positions = [] if metamodel_disabled else overview.get("paper_positions")
        raw_paper_pos = {} if metamodel_disabled else paper.get("positions")
        if metamodel_disabled:
            mm_lev = 0.0
        elif _num(paper.get("gross_hl")) is not None or _num(paper.get("gross_cex")) is not None:
            mm_lev = round((_num(paper.get("gross_hl")) or 0.0) + (_num(paper.get("gross_cex")) or 0.0), 4)
        elif isinstance(paper_positions, list) and paper_positions:
            mm_lev = round(sum(_metamodel_position_gross(p) for p in paper_positions if isinstance(p, dict)), 4)
        elif isinstance(raw_paper_pos, dict) and raw_paper_pos:
            mm_lev = round(sum(_metamodel_position_gross(p) for p in raw_paper_pos.values() if isinstance(p, dict)), 4)
        else:
            mm_lev = 1.0 if pos_cnt > 0 else 0.0
        total_paper_eq += eq
        mm_allocated = False
        if isinstance(ap_st, dict):
            ap_alloc_map = ap_st.get("sleeve_allocations_usd")
            if isinstance(ap_alloc_map, dict) and (_num(ap_alloc_map.get("metamodel_paper")) or 0.0) > 1.0:
                mm_allocated = True
            for sl_r in ap_st.get("sleeves") or []:
                if isinstance(sl_r, dict) and sl_r.get("name") == "metamodel_paper" and (
                    (_num(sl_r.get("allocation_usd")) or 0.0) > 1.0
                    or (_num(sl_r.get("actual_weight_pct")) or 0.0) > 0.01
                    or (_num(sl_r.get("target_weight_pct")) or 0.0) > 0.01
                ):
                    mm_allocated = True
        if mm_allocated:
            total_open_pos += pos_cnt
        else:
            exp_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="metamodel_5bps",
            category="Observation",
            mode="paper",
            status_ok=True if metamodel_disabled else (not bool(paper.get("nav_guard_triggered"))),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("metamodel", sc, eq),
            funding_pnl_usd=_num(paper.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(paper.get("cum_costs_usd")) or 0.0),
            live_apr_pct=0.0,
            open_positions=pos_cnt,
            leverage=mm_lev,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("metamodel"),
            fund_weight_pct=ctx.fund_weights_pct.get("metamodel_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos
    ctx.exp_open_pos = exp_open_pos
