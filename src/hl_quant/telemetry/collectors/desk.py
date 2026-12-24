"""Desk-wide aggregates: NAV-guard totals, fee payback / go-live gate and desk equity / position totals."""

from __future__ import annotations

from hl_quant.domain.strategy_registry import telemetry_sleeve_folders
from hl_quant.telemetry.core import MetricsContext, _int_opt, _nav_guard_active, _PromBuilder


def collect_nav_guards(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Aggregate Bounded NAV Sanity Guard triggers / active state across desk ledgers (no emission)."""
    analytics = ctx.analytics
    sp = ctx.sp
    ap_st = ctx.ap_st
    cdp = ctx.cdp
    hp = ctx.hp
    paper = ctx.paper
    sp_nav_guards = ctx.sp_nav_guards
    ap_nav_guards = ctx.ap_nav_guards
    analytics_nav_guards = (
        int(((analytics.get("risk_exposure") or {}).get("total_nav_guard_triggers") or 0))
        if isinstance(analytics, dict)
        else 0
    )
    cdp_nav_guards = int((cdp.get("nav_guard_triggers") or 0)) if isinstance(cdp, dict) else 0
    hp_nav_guards = int((hp.get("nav_guard_triggers") or 0)) if isinstance(hp, dict) else 0
    mm_nav_guards = int((paper.get("nav_guard_triggers") or 0)) if isinstance(paper, dict) else 0
    # Every other paper book of the fund (CEX x DEX, Stat-Arb, Boros, Micro-Alpha, the XS books).
    counted = {"spot_perp_paper", "cross_dex_paper", "hip3_paper"}
    other_books = [
        book for sid in telemetry_sleeve_folders() if sid not in counted and isinstance(book := ctx.overview.get(sid), dict)
    ]
    total_nav_guards = max(
        sp_nav_guards + ap_nav_guards + cdp_nav_guards + hp_nav_guards + mm_nav_guards
        + sum(_int_opt(book.get("nav_guard_triggers")) or 0 for book in other_books),
        analytics_nav_guards,
    )
    nav_guard_active = any(_nav_guard_active(ledger) for ledger in (sp, ap_st, cdp, hp, paper, *other_books))
    ctx.total_nav_guards = total_nav_guards
    ctx.nav_guard_active = nav_guard_active


def collect_payback(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Fee payback velocity, churn detectors, closed hit rates and Mainnet Go-Live Gate readiness."""
    overview = ctx.overview
    pb_doc = overview.get("payback")
    if isinstance(pb_doc, dict):
        for pb_st in pb_doc.get("strategies") or []:
            if not isinstance(pb_st, dict) or not pb_st.get("strategy_id"):
                continue
            pb_lbl = {"strategy": str(pb_st["strategy_id"])}
            b.emit(
                "hl_payback_breakeven_required_usd",
                pb_st.get("breakeven_required_usd"),
                help_text="USD required to reach breakeven including estimated exit fees",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_net_carry_per_day_usd",
                pb_st.get("net_carry_per_day_usd"),
                help_text="Net daily carry velocity USD/day after fees",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_fees_recovered_pct",
                pb_st.get("fees_recovered_pct"),
                help_text="Percentage of total fee budget recovered by earned carry (0-100)",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_reserve_notional_usd",
                pb_st.get("reserve_notional_usd"),
                help_text="Idle capital swept into HLP reserve USD for strategy",
                labels=pb_lbl,
            )
            if pb_st.get("eta_breakeven_days") is not None:
                b.emit(
                    "hl_payback_eta_days",
                    pb_st.get("eta_breakeven_days"),
                    help_text="Estimated days to breakeven at current net carry pace",
                    labels=pb_lbl,
                )
        for ch_row in pb_doc.get("churn_detectors") or []:
            if isinstance(ch_row, dict) and ch_row.get("strategy_id") and ch_row.get("fee_to_carry_ratio") is not None:
                b.emit(
                    "hl_payback_fee_to_carry_ratio",
                    ch_row.get("fee_to_carry_ratio"),
                    help_text="Fee burn to gross carry ratio for strategy",
                    labels={"strategy": str(ch_row["strategy_id"])},
                )
        for cs_row in pb_doc.get("closed_summary") or []:
            if isinstance(cs_row, dict) and cs_row.get("strategy_id") and cs_row.get("payback_hit_rate_pct") is not None:
                b.emit(
                    "hl_payback_closed_hit_rate_pct",
                    cs_row.get("payback_hit_rate_pct"),
                    help_text="Share of closed round-trips that covered entry + exit fees (%)",
                    labels={"strategy": str(cs_row["strategy_id"])},
                )
        gl_gate = pb_doc.get("go_live_gate")
        if isinstance(gl_gate, dict) and gl_gate.get("readiness_pct") is not None:
            b.emit(
                "hl_payback_golive_readiness_pct",
                gl_gate.get("readiness_pct"),
                help_text="Mainnet Go-Live Gate readiness percentage across objective criteria (0-100)",
            )
    ctx.pb_doc = pb_doc


def collect_desk_totals(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Desk totals: standalone paper equity, core/experimental open positions and NAV-guard state."""
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    exp_open_pos = ctx.exp_open_pos
    nav_guard_active = ctx.nav_guard_active
    total_nav_guards = ctx.total_nav_guards
    b.emit("hl_desk_total_paper_equity_usd", round(total_paper_eq, 2), help_text="Sum of standalone paper sleeve equities USD (excludes Master Vault wrapper)")
    b.emit("hl_desk_total_open_positions", total_open_pos, help_text="Total open positions across core portfolio strategies (excludes 0%-weight experiments)")
    b.emit("hl_desk_experimental_open_positions", exp_open_pos, help_text="Total open positions across experimental / sandbox strategies (metamodel, testnet, mm_paper_queue)")
    b.emit(
        "hl_desk_nav_guard_active",
        nav_guard_active,
        help_text="1 if any desk strategy ledger currently has Bounded NAV Sanity Guard active",
    )
    b.emit(
        "hl_desk_nav_guard_triggers_total",
        total_nav_guards,
        metric_type="counter",
        help_text="Total Bounded NAV Sanity Guard triggers across desk ledgers",
    )
