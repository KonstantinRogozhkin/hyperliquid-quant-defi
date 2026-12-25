"""Standardized ``hl_strategy_*`` rows for carry sleeves, extra summary sleeves and the HLP benchmark."""

from __future__ import annotations

from typing import Any

from hl_quant.telemetry.collectors.leaderboard import (
    _cex_dex_live_apr,
    _cross_dex_pair_gross,
    _hip3_pair_gross,
    leaderboard_lookups,
)
from hl_quant.telemetry.core import MetricsContext, _nav_guard_active, _num, _PromBuilder


def _emit_strategy_row(
    b: _PromBuilder,
    *,
    strategy: str,
    category: str,
    mode: str,
    status_ok: bool,
    equity_usd: Any,
    starting_capital_usd: Any,
    return_pct: Any,
    net_return_pct: Any,
    net_pnl_usd: Any,
    funding_pnl_usd: Any,
    costs_usd: Any,
    live_apr_pct: Any,
    open_positions: Any,
    leverage: Any,
    max_dd_pct: Any,
    share_price: Any,
    sharpe_90d: Any = None,
    beta_btc: Any = None,
    current_dd_pct: Any = None,
    fund_weight_pct: Any = None,
) -> None:
    """Emit standardized unified strategy-leaderboard gauges sharing identical labels."""
    lbl = {"strategy": strategy, "category": category, "mode": mode}
    b.emit("hl_strategy_status_ok", status_ok, help_text="1 if strategy is healthy, 0 on kill-switch/guard", labels=lbl)
    b.emit("hl_strategy_equity_usd", equity_usd, help_text="Current strategy equity USD", labels=lbl)
    b.emit("hl_strategy_starting_capital_usd", starting_capital_usd, help_text="Initial strategy capital USD", labels=lbl)
    b.emit("hl_strategy_return_pct", return_pct, help_text="Cumulative gross return %", labels=lbl)
    b.emit("hl_strategy_net_return_pct", net_return_pct, help_text="Cumulative net HWM return %", labels=lbl)
    b.emit("hl_strategy_net_pnl_usd", net_pnl_usd, help_text="Cumulative net PnL USD", labels=lbl)
    b.emit("hl_strategy_funding_pnl_usd", funding_pnl_usd, help_text="Cumulative funding / yield PnL USD", labels=lbl)
    b.emit("hl_strategy_costs_usd", costs_usd, help_text="Cumulative trading fees and slippage USD", labels=lbl)
    b.emit("hl_strategy_live_apr_pct", live_apr_pct, help_text="Live weighted portfolio carry/yield APR %", labels=lbl)
    b.emit("hl_strategy_open_positions", open_positions, help_text="Currently open positions or pairs", labels=lbl)
    b.emit("hl_strategy_leverage", leverage, help_text="Current gross leverage multiple", labels=lbl)
    b.emit("hl_strategy_max_dd_pct", max_dd_pct, help_text="Maximum historical drawdown %", labels=lbl)
    if current_dd_pct is not None:
        b.emit(
            "hl_strategy_current_dd_pct",
            current_dd_pct,
            help_text="Current drawdown below the running share-price peak % (0 at a high-water mark)",
            labels=lbl,
        )
    b.emit("hl_strategy_share_price", share_price, help_text="Normalized NAV share price ($1.00 inception)", labels=lbl)
    if sharpe_90d is not None:
        b.emit("hl_strategy_sharpe_90d", sharpe_90d, help_text="Trailing 90D Sharpe ratio (>=5 calendar days)", labels=lbl)
    if beta_btc is not None:
        b.emit("hl_strategy_beta_btc", beta_btc, help_text="OLS beta against BTC daily simple returns", labels=lbl)
    if fund_weight_pct is not None:
        b.emit("hl_strategy_fund_weight_pct", fund_weight_pct, help_text="Share of the fund held in this strategy %", labels=lbl)


def collect_spot_perp_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``spot_perp_hlp`` market-neutral strategy row (HyperCore Spot+Perp + HLP reserve)."""
    sp = ctx.sp
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    if isinstance(sp, dict):
        eq = _num(sp.get("equity_usd")) or 0.0
        sc = _num(sp.get("starting_capital_usd")) or 100_000.0
        ret = _num(sp.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("spot_perp", ret)
        sp_rt = sp.get("risk_telemetry") or {}
        pos_cnt = len(sp.get("positions") or {}) if isinstance(sp.get("positions"), dict) else 0
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="spot_perp_hlp",
            category="Market Neutral",
            mode="paper",
            status_ok=not _nav_guard_active(sp),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("spot_perp", sc, eq),
            funding_pnl_usd=round(
                (_num(sp.get("cum_funding_usd")) or 0.0)
                + (_num(sp.get("cum_hlp_yield_usd")) or 0.0)
                + (_num(sp.get("cum_collateral_yield_usd")) or 0.0),
                4,
            ),
            costs_usd=_num(sp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=_num(sp.get("blended_portfolio_apr_pct")) or 0.0,
            open_positions=pos_cnt,
            leverage=_num(sp_rt.get("gross_leverage")) or 0.0,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("spot_perp"),
            fund_weight_pct=ctx.fund_weights_pct.get("spot_perp_paper"),
            share_price=_num(sp.get("share_price")) or (eq / sc if sc > 0 else 1.0),
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos


def collect_cross_dex_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``cross_dex_v2`` market-neutral strategy row (equity-weighted pair APR, gross leverage)."""
    cdp = ctx.cdp
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    if isinstance(cdp, dict):
        eq = _num(cdp.get("equity_usd")) or 0.0
        sc = _num(cdp.get("starting_capital_usd")) or 50_000.0
        ret = round((eq / sc - 1.0) * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("cross_dex", ret)
        cpos = cdp.get("positions") or {}
        pos_cnt = len(cpos) if isinstance(cpos, dict) else 0
        gross_ntl = sum(_cross_dex_pair_gross(p) for p in cpos.values() if isinstance(p, dict)) if isinstance(cpos, dict) else 0.0
        weighted_apr = (
            sum((0.5 * _cross_dex_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0) for p in cpos.values() if isinstance(p, dict))
            / max(eq, 1.0)
            if isinstance(cpos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="cross_dex_v2",
            category="Market Neutral",
            mode="paper",
            status_ok=not _nav_guard_active(cdp),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("cross_dex", sc, eq),
            funding_pnl_usd=_num(cdp.get("cum_funding_usd")) or 0.0,
            costs_usd=_num(cdp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=round(weighted_apr, 2),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("cross_dex"),
            fund_weight_pct=ctx.fund_weights_pct.get("cross_dex_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos


def collect_hip3_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``hip3_split_margin`` market-neutral strategy row (oracle-divergence aware health)."""
    hp = ctx.hp
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    if isinstance(hp, dict):
        eq = _num(hp.get("equity_usd")) or 0.0
        sc = _num(hp.get("starting_capital_usd")) or 50_000.0
        ret = _num(hp.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("hip3_paper", ret)
        hpos = hp.get("positions") or {}
        pos_cnt = len(hpos) if isinstance(hpos, dict) else 0
        gross_ntl = sum(_hip3_pair_gross(p) for p in hpos.values() if isinstance(p, dict)) if isinstance(hpos, dict) else 0.0
        weighted_apr = (
            sum((0.5 * _hip3_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0) for p in hpos.values() if isinstance(p, dict))
            / max(eq, 1.0)
            if isinstance(hpos, dict)
            else 0.0
        )
        max_ora_div = max((_num(p.get("live_oracle_div_bps")) or 0.0 for p in hpos.values() if isinstance(p, dict)), default=0.0) if isinstance(hpos, dict) else 0.0
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="hip3_split_margin",
            category="Market Neutral",
            mode="paper",
            status_ok=(max_ora_div <= 30.0) and not _nav_guard_active(hp),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("hip3_paper", sc, eq),
            funding_pnl_usd=_num(hp.get("cum_funding_usd")) or 0.0,
            costs_usd=_num(hp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=round(weighted_apr, 2),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("hip3_paper"),
            fund_weight_pct=ctx.fund_weights_pct.get("hip3_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos


def collect_cex_dex_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``cex_dex_paper`` multi-venue market-neutral strategy row."""
    overview = ctx.overview
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    cxd = overview.get("cex_dex_paper")
    if isinstance(cxd, dict):
        eq = _num(cxd.get("equity_usd")) or 0.0
        sc = _num(cxd.get("starting_capital_usd")) or 100_000.0
        ret = round((eq - sc) / sc * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("cex_dex_paper", ret)
        cxd_pos = cxd.get("positions") or {}
        pos_cnt = len(cxd_pos) if isinstance(cxd_pos, dict) else 0
        gross_ntl = (
            sum(
                (_num(p.get("hl_notional_usd")) or _num(p.get("leg_notional_usd")) or 0.0)
                + (_num(p.get("cex_notional_usd")) or _num(p.get("leg_notional_usd")) or 0.0)
                for p in cxd_pos.values()
                if isinstance(p, dict)
            )
            if isinstance(cxd_pos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="cex_dex_paper",
            category="Market Neutral",
            mode="paper",
            status_ok=not _nav_guard_active(cxd),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("cex_dex_paper", sc, eq),
            funding_pnl_usd=_num(cxd.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(cxd.get("cum_costs_usd")) or 0.0),
            live_apr_pct=_cex_dex_live_apr(cxd),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("cex_dex_paper"),
            fund_weight_pct=ctx.fund_weights_pct.get("cex_dex_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos


def collect_stat_arb_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``stat_arb_paper`` zero-beta pairs strategy row."""
    overview = ctx.overview
    total_paper_eq = ctx.total_paper_eq
    total_open_pos = ctx.total_open_pos
    _lb_fields, _lb_current_dd, _lb_net_pnl_usd = leaderboard_lookups(ctx)
    sa = overview.get("stat_arb_paper")
    if isinstance(sa, dict):
        eq = _num(sa.get("equity_usd")) or 0.0
        sc = _num(sa.get("starting_capital_usd")) or 100_000.0
        ret = round((eq - sc) / sc * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("stat_arb_paper", ret)
        sa_pos = sa.get("positions") or {}
        pos_cnt = len(sa_pos) if isinstance(sa_pos, dict) else 0
        gross_ntl = (
            sum(
                abs(_num(p.get("notional_a_usd")) or 0.0) + abs(_num(p.get("notional_b_usd")) or 0.0)
                for p in sa_pos.values()
                if isinstance(p, dict)
            )
            if isinstance(sa_pos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="stat_arb_paper",
            category="Market Neutral",
            mode="paper",
            status_ok=not _nav_guard_active(sa),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("stat_arb_paper", sc, eq),
            funding_pnl_usd=_num(sa.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(sa.get("cum_costs_usd")) or 0.0),
            live_apr_pct=0.0,
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("stat_arb_paper"),
            fund_weight_pct=ctx.fund_weights_pct.get("stat_arb_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )
    ctx.total_paper_eq = total_paper_eq
    ctx.total_open_pos = total_open_pos


def collect_extra_strategy_rows(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Strategy rows for summary-driven paper sleeves (Boros, micro-alpha, cross-sectional, listing short, promoted pool)."""
    overview = ctx.overview
    boros_live_apr = ctx.boros_live_apr
    boros_util_pct = ctx.boros_util_pct
    _lb_fields, _, _ = leaderboard_lookups(ctx)
    for extra_key, extra_cat in (
        ("boros_paper", "Rates"),
        ("micro_alpha_paper", "MicroAlpha"),
        ("xsec_alpha_paper", "Market Neutral"),
        ("xs_funding_shock_paper", "Market Neutral"),
        ("xs_session_vol_paper", "Market Neutral"),
        ("xs_clv_pressure_paper", "Market Neutral"),
        ("xs_funding_vr_paper", "Market Neutral"),
        ("listing_short_paper", "Event Driven"),
        ("promoted_alpha_pool_paper", "Market Neutral"),
    ):
        extra_st = overview.get(extra_key)
        if isinstance(extra_st, dict):
            es = extra_st["summary"] if isinstance(extra_st.get("summary"), dict) else extra_st
            es_eq = _num(es.get("equity_usd"))
            if es_eq is None:
                continue
            es_sc = _num(es.get("starting_capital_usd")) or 50_000.0
            es_ret = _num(es.get("return_pct"))
            if es_ret is None:
                es_ret = round((es_eq - es_sc) / es_sc * 100.0, 4) if es_sc > 0 else 0.0
            es_pos = es.get("open_positions")
            if es_pos is None:
                es_pos = len(extra_st.get("positions") or {})
            es_lev = _num(es.get("leverage"))
            if es_lev is None:
                es_lev = _num(extra_st.get("gross_leverage")) or 0.0
            es_live_apr = boros_live_apr if extra_key == "boros_paper" else 0.0
            _, _, es_sharpe, es_beta = _lb_fields(extra_key, es_ret)
            es_weight = ctx.fund_weights_pct.get(extra_key)
            ctx.total_paper_eq += es_eq
            if es_weight:
                ctx.total_open_pos += int(es_pos)
            else:
                ctx.exp_open_pos += int(es_pos)
            _emit_strategy_row(
                b,
                strategy=extra_key,
                category=extra_cat,
                mode="paper",
                status_ok=not _nav_guard_active(extra_st),
                equity_usd=es_eq,
                starting_capital_usd=es_sc,
                return_pct=es_ret,
                net_return_pct=es_ret,
                net_pnl_usd=_num(es.get("net_pnl_usd")) if _num(es.get("net_pnl_usd")) is not None else round(es_eq - es_sc, 2),
                funding_pnl_usd=_num(es.get("funding_pnl_usd")) if _num(es.get("funding_pnl_usd")) is not None else (_num(extra_st.get("cum_funding_usd")) or 0.0),
                costs_usd=_num(es.get("costs_usd")) if _num(es.get("costs_usd")) is not None else (_num(extra_st.get("cum_costs_usd")) or 0.0),
                live_apr_pct=es_live_apr,
                open_positions=int(es_pos),
                leverage=es_lev,
                max_dd_pct=_num(es.get("max_dd_pct")) or 0.0,
                current_dd_pct=_num(es.get("current_dd_pct")),
                share_price=_num(es.get("share_price")) or (round(es_eq / es_sc, 6) if es_sc > 0 else 1.0),
                sharpe_90d=es_sharpe,
                beta_btc=es_beta,
                fund_weight_pct=es_weight,
            )
            if extra_key == "boros_paper" and boros_util_pct > 0.0:
                b.emit(
                    "hl_strategy_capacity_utilization_pct",
                    boros_util_pct,
                    help_text="Strategy L2 Capacity Utilization %",
                    labels={"strategy": "boros_paper"},
                )


def collect_hlp_benchmark_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Mainnet HLP vault benchmark strategy row."""
    hlp_apr_val = ctx.hlp_apr_val
    hlp_tvl_val = ctx.hlp_tvl_val
    if hlp_apr_val is not None or hlp_tvl_val is not None:
        _emit_strategy_row(
            b,
            strategy="hlp_benchmark",
            category="Benchmark",
            mode="mainnet",
            status_ok=True,
            equity_usd=hlp_tvl_val or 0.0,
            starting_capital_usd=hlp_tvl_val or 0.0,
            return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_usd=0.0,
            funding_pnl_usd=0.0,
            costs_usd=0.0,
            live_apr_pct=hlp_apr_val or 0.0,
            open_positions=1,
            leverage=1.0,
            max_dd_pct=0.0,
            share_price=1.0,
        )
