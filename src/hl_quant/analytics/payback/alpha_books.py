"""Books of the payback report that do not live off a hedged spread: Stat-Arb, the Metamodel, the fund's other sleeves."""

from __future__ import annotations

from typing import Any

import pandas as pd

from hl_quant.analytics.lookthrough import metamodel_position_gross
from hl_quant.analytics.payback.history import _build_usd_history_from_ticks
from hl_quant.analytics.payback.model import BookReport, OtherSleeves, PaybackInputs, Row, SleeveTotals
from hl_quant.analytics.payback.rows import (
    _deal_payback_pct,
    _extract_positions_list,
    _finalize_strategy_row,
    _fmt_cap_tag,
    _live_hours_held,
)
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import lenient_float as _sf
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.portfolio.fund_positions import SleeveBook, is_resting_order
from hl_quant.portfolio.payback_bridge import is_metamodel_disabled
from hl_quant.portfolio.sleeve_ledger_costs import (
    _observed_rotation,
    _post_bootstrap_cost_usd,
    _sleeve_churn_cost_usd,
    _ticks_observed_days,
)

# Paper sleeves without a card of their own: (id, folder, starting capital, exit cost per dollar of notional).
_OTHER_SLEEVES: tuple[tuple[str, str, float, float], ...] = (
    ("xsec_alpha_paper", "hl_xsec_alpha_paper", 50_000.0, 0.00025),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper", 50_000.0, 0.00025),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper", 50_000.0, 0.00025),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper", 50_000.0, 0.00025),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper", 50_000.0, 0.00025),
    ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper", 50_000.0, 0.00025),
    ("micro_alpha_paper", "hl_micro_alpha_paper", 25_000.0, 0.00035),
    ("boros_paper", "hl_boros_paper", 50_000.0, 0.0005),
)


def stat_arb_report(inp: PaybackInputs) -> tuple[BookReport | None, float]:
    """Stat-Arb Pairs ($100k default) and their price P&L; no report until the first tick."""
    sa_state, sa_ticks_df = inp.stat_arb
    if not isinstance(sa_state, dict):
        return None, 0.0
    deals: list[Row] = []
    sa_eq = _sf(sa_state.get("equity_usd"), 100_000.0)
    sa_days = max(1.0 / 24.0, _ticks_observed_days(sa_ticks_df))
    sa_funding = _sf(sa_state.get("cum_funding_usd"), 0.0)
    sa_price_pnl = _sf(sa_state.get("cum_pair_pnl_usd"), 0.0) - sa_funding
    sa_costs = abs(_sf(sa_state.get("cum_costs_usd"), 0.0))
    sa_open_entry_costs = 0.0
    sa_exit_cost = 0.0
    sa_active_ntl = 0.0
    sa_tag = _fmt_cap_tag(_sf(sa_state.get("starting_capital_usd"), 100_000.0))
    sa_start = _sf(sa_state.get("starting_capital_usd"), 100_000.0)
    sa_pos_list = _extract_positions_list(sa_state.get("positions"))
    for pair_sym, p in sa_pos_list:
        ntl_a = abs(_sf(p.get("notional_a_usd"), 0.0))
        ntl_b = abs(_sf(p.get("notional_b_usd"), 0.0))
        pair_ntl = 0.5 * (ntl_a + ntl_b) if (ntl_a > 0 and ntl_b > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), 0.0))
        sa_open_entry_costs += entry_c
        est_exit_c = entry_c if entry_c > 0 else pair_ntl * 0.0008
        tot_c = entry_c + est_exit_c
        p_pnl = _sf(p.get("cum_pair_pnl_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), p_pnl - entry_c)
        sa_exit_cost += est_exit_c
        sa_active_ntl += ntl_a + ntl_b
        rem_usd = max(0.0, tot_c - p_pnl)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        hrs_p = _live_hours_held(p, inp.now_ms)
        # Stat-Arb pairs earn mean-reversion price spread MTM, not funding carry;
        # never extrapolate short-horizon price MTM into carry_per_day_usd / carry_payback_pct.
        deals.append(
            {
                "strategy_id": "stat_arb_paper",
                "strategy_label_en": "Stat-Arb Pairs",
                "strategy_label_ru": "Стат-арбитраж пар",
                "symbol": pair_sym,
                "direction": str(p.get("direction") or pair_sym),
                "notional_usd": round(pair_ntl, 2),
                "hours_held": round(hrs_p, 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": 0.0,
                "basis_mtm_usd": round(p_pnl, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": 0.0,
                "carry_per_day_usd": 0.0,
                "live_apr_pct": 0.0,
                "eta_breakeven_hours": 0.0 if rem_usd <= 0.001 else None,
                "status_code": "in_profit" if rem_usd <= 0.001 else "recovering",
                "status_en": "Paid back" if rem_usd <= 0.001 else "Mean-reverting pair",
                "status_ru": "Окупилась" if rem_usd <= 0.001 else "В возврате к среднему",
            }
        )
    # Pair P&L includes funding. Only the signed funding stream belongs in carry.
    sa_daily = sa_funding / max(sa_days, 7.0)
    sa_swept = max(0.0, _sf(sa_state.get("swept_treasury_usd"), 0.0))
    sa_idle_yield = max(
        0.0,
        _sf(sa_state.get("cum_idle_yield_usd"), _sf(sa_state.get("cum_idle_reserve_yield_usd"), 0.0)),
    )
    sa_t0_apr = _sf(
        sa_state.get("reserve_apr_pct"),
        _sf(sa_state.get("idle_reserve_apr_pct"), inp.tier0_apr_pct()),
    )
    sa_res_daily = sa_swept * (sa_t0_apr / 100.0) / 365.0
    sa_churn_costs = _sleeve_churn_cost_usd(
        sa_ticks_df,
        "tick_costs_usd",
        total_costs_usd=sa_costs,
        open_entry_costs_usd=sa_open_entry_costs,
        open_positions=sa_pos_list,
    )
    sa_daily_fees = sa_churn_costs / max(sa_days, 1.0)
    sa_rotation = _observed_rotation(sa_ticks_df, sa_daily_fees)
    sa_row = _finalize_strategy_row(
        strategy_id="stat_arb_paper",
        label_en=f"Stat-Arb Pairs ({sa_tag})",
        label_ru=f"Стат-арбитраж пар ({sa_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=sa_start,
        current_equity_usd=sa_eq,
        sunk_entry_fees_usd=sa_costs,
        est_exit_cost_usd=sa_exit_cost,
        earned_carry_usd=sa_idle_yield + sa_funding,
        basis_mtm_usd=0.0,
        gross_carry_per_day_usd=sa_daily + sa_res_daily,
        ongoing_fee_burn_per_day_usd=sa_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(sa_pos_list),
        active_notional_usd=sa_active_ntl,
        reserve_notional_usd=sa_swept,
        target_working_apr_pct=12.0,
        conservative_apr_pct=6.0,
        history=_build_usd_history_from_ticks(
            sa_ticks_df,
            starting_capital_usd=sa_start,
            current_equity_usd=sa_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=sa_days,
        idle_reason_en="In cash — awaiting cointegrated z-score entry",
        idle_reason_ru="В кэше — ждёт сигнал коинтеграции",
    )
    sa_row["alpha_price_pnl_usd"] = round(sa_price_pnl, 2)
    report = BookReport(
        tag=sa_tag,
        card=sa_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=sa_eq,
            days=sa_days,
            daily_usd=sa_daily + sa_res_daily,
            earned_carry_usd=sa_idle_yield + sa_funding,
            costs_usd=sa_costs,
            open_entry_costs_usd=sa_open_entry_costs,
            exit_cost_usd=sa_exit_cost,
            active_notional_usd=sa_active_ntl,
            reserve_notional_usd=sa_swept,
            open_count=len(sa_pos_list),
            rotation_per_day_usd=sa_rotation,
        ),
        rotation_fees_daily_usd=sa_daily_fees,
        book=SleeveBook(sa_eq, deals, idle_usd=sa_swept, idle_apr_pct=max(0.0, sa_t0_apr), state=sa_state),
    )
    return report, sa_price_pnl


def metamodel_report(inp: PaybackInputs) -> tuple[BookReport, bool]:
    """Paper Metamodel HL+CEX ($100k) and whether its job is switched off."""
    mm_state, mm_ticks_df = inp.metamodel.state or {}, inp.metamodel.ticks
    mm_paper = inp.metamodel_overview
    deals: list[Row] = []
    _ws = inp.overview.get("worker_status")
    mm_disabled = is_metamodel_disabled(
        mm_state,
        mm_paper,
        _ws if isinstance(_ws, dict) else read_json_safe(inp.data_root / "hl_worker_status.json"),
    )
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
    mm_pos_raw = dict_or_empty(mm_state.get("positions")) if not mm_disabled else {}
    mm_open_items = [
        (str(sym), v)
        for sym, v in mm_pos_raw.items()
        if isinstance(v, dict) and metamodel_position_gross(v) >= 1e-4
    ]
    mm_open_cnt = len(mm_open_items)
    mm_active_ntl = sum(metamodel_position_gross(v) * mm_eq for _, v in mm_open_items)
    mm_exit_cost = mm_active_ntl * 0.00035
    mm_ongoing_costs = _post_bootstrap_cost_usd(mm_ticks_df, "cost_pnl_usd", mm_costs)
    mm_daily_carry = 0.0 if mm_disabled else (mm_fund / mm_days if mm_days > 0 else 0.0)
    mm_daily_fee_burn = 0.0 if mm_disabled else (mm_ongoing_costs / mm_days if mm_days > 0 else 0.0)
    for sym, v in sorted(mm_open_items, key=lambda kv: -metamodel_position_gross(kv[1])):
        hl_w = _sf(v.get("hl_weight"), 0.0)
        cex_w = _sf(v.get("cex_weight"), 0.0)
        cex_v = str(v.get("cex_venue") or "").upper() or "CEX"
        if abs(hl_w) >= 1e-4 and abs(cex_w) >= 1e-4:
            mm_dir = f"{'Long' if hl_w > 0 else 'Short'} HL / {'Long' if cex_w > 0 else 'Short'} {cex_v}"
        elif abs(hl_w) >= 1e-4:
            mm_dir = f"{'Long' if hl_w > 0 else 'Short'} HL (XS)"
        else:
            mm_dir = f"{'Long' if cex_w > 0 else 'Short'} {cex_v}"
        pos_ntl = metamodel_position_gross(v) * mm_eq
        est_rt_c = pos_ntl * (0.0007 + 0.5 * _sf(v.get("l2_spread_bps"), 2.0) * 1e-4)
        c_net = _sf(v.get("cum_pnl_usd"), 0.0)
        c_pb = 100.0 if c_net >= 0 else min(99.9, max(0.0, ((est_rt_c + c_net) / max(est_rt_c, 1e-6)) * 100.0))
        deals.append(
            {
                "strategy_id": "metamodel_paper",
                "strategy_label_en": "Paper Metamodel HL+CEX",
                "strategy_label_ru": "Метамодель HL+CEX",
                "symbol": sym,
                "direction": mm_dir,
                "notional_usd": round(pos_ntl, 2),
                "hours_held": None,
                "entry_plus_exit_cost_usd": round(est_rt_c, 2),
                "earned_carry_usd": 0.0,
                "basis_mtm_usd": round(c_net, 2),
                "net_pnl_usd": round(c_net, 2),
                "payback_pct": round(c_pb, 1),
                "carry_per_day_usd": 0.0,
                "live_apr_pct": 0.0,
                "eta_breakeven_hours": 0.0 if c_net >= 0 else None,
                "status_code": "in_profit" if c_net >= 0 else "recovering",
                "status_en": "Net positive" if c_net >= 0 else "Active leg",
                "status_ru": "В плюсе" if c_net >= 0 else "В работе",
            }
        )
    mm_tag = _fmt_cap_tag(mm_start)
    mm_row = _finalize_strategy_row(
        strategy_id="metamodel_paper",
        label_en=f"Paper Metamodel HL+CEX ({mm_tag})",
        label_ru=f"Метамодель HL+CEX ({mm_tag})",
        category="Multi-Factor",
        is_live=False,
        starting_capital_usd=mm_start,
        current_equity_usd=mm_eq,
        sunk_entry_fees_usd=mm_costs,
        est_exit_cost_usd=mm_exit_cost,
        earned_carry_usd=mm_fund,
        basis_mtm_usd=mm_basis,
        gross_carry_per_day_usd=mm_daily_carry,
        mgmt_fee_per_day_usd=0.0,
        ongoing_fee_burn_per_day_usd=mm_daily_fee_burn,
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
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=mm_days,
    )
    if mm_disabled:  # A switched-off book has no pace to project.
        mm_row["forecast_30d"] = mm_row["forecast_90d"] = []
    report = BookReport(
        tag=mm_tag,
        card=mm_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=mm_eq,
            days=mm_days,
            daily_usd=mm_daily_carry,
            earned_carry_usd=mm_fund,
            costs_usd=mm_costs,
            open_entry_costs_usd=0.0,
            exit_cost_usd=mm_exit_cost,
            active_notional_usd=mm_active_ntl,
            reserve_notional_usd=0.0,
            open_count=mm_open_cnt,
            rotation_per_day_usd=_observed_rotation(mm_ticks_df, mm_daily_fee_burn),
        ),
        rotation_fees_daily_usd=mm_daily_fee_burn,
        book=SleeveBook(mm_eq, deals, state=mm_state),
    )
    return report, mm_disabled


def _other_sleeve(
    es_state: dict[str, Any],
    es_ticks_df: pd.DataFrame | None,
    *,
    sleeve_id: str,
    default_start: float,
    exit_rate: float,
    fallback_t0_apr_pct: float,
) -> tuple[SleeveTotals, SleeveBook, float | None]:
    """Totals, book and price P&L of one sleeve; the price P&L is ``None`` for Boros, which has only its rate."""
    es_price_pnl: float | None = None
    es_start = max(1.0, _sf(es_state.get("starting_capital_usd"), default_start))
    es_eq = max(1.0, _sf(es_state.get("equity_usd"), es_start))
    es_days = max(1.0 / 24.0, _ticks_observed_days(es_ticks_df))
    es_costs = abs(_sf(es_state.get("cum_costs_usd"), _sf(es_state.get("cum_cost_usd"), 0.0)))
    es_swept = max(0.0, _sf(es_state.get("swept_treasury_usd"), 0.0))
    es_idle_yield = max(
        0.0,
        _sf(es_state.get("cum_idle_yield_usd"), _sf(es_state.get("cum_idle_reserve_yield_usd"), 0.0)),
    )
    es_t0_apr = _sf(es_state.get("reserve_apr_pct"), _sf(es_state.get("idle_reserve_apr_pct"), fallback_t0_apr_pct))
    es_res_daily = es_swept * (max(0.0, es_t0_apr) / 100.0) / 365.0
    es_pos_list = _extract_positions_list(es_state.get("positions"))
    if sleeve_id == "micro_alpha_paper":
        # A resting ALO quote is not a position yet: no notional, no exit cost, no open-deal count.
        es_pos_list = [(s, p) for s, p in es_pos_list if not is_resting_order(p)]
        es_pos_list.extend(_extract_positions_list(es_state.get("settlement_positions")))
    es_active_ntl = 0.0
    es_open_entry_c = 0.0
    es_carry_daily = 0.0
    for _sym_e, _pe in es_pos_list:
        _ntl_e = abs(_sf(_pe.get("notional_usd"), _sf(_pe.get("leg_notional_usd"), 0.0)))
        es_active_ntl += _ntl_e
        es_open_entry_c += abs(_sf(_pe.get("cum_cost_usd"), _sf(_pe.get("entry_cost_usd"), 0.0)))
        if sleeve_id == "boros_paper" and _ntl_e > 0.0:
            _b_apr = _sf(_pe.get("live_spread_apr_pct"), _sf(_pe.get("entry_spread_apr_pct"), 0.0))
            es_carry_daily += _ntl_e * (_b_apr / 100.0) / 365.0
    es_rotation = _sleeve_churn_cost_usd(
        es_ticks_df, "tick_costs_usd", total_costs_usd=es_costs,
        open_entry_costs_usd=es_open_entry_c, open_positions=es_pos_list,
    ) / max(es_days, 1.0)
    es_exit_cost = es_active_ntl * exit_rate
    if sleeve_id == "boros_paper":
        es_earned = _sf(es_state.get("cum_funding_usd"), 0.0) + es_idle_yield
        es_daily_tot = es_carry_daily + es_res_daily
    else:
        es_funding = _sf(es_state.get("cum_funding_usd"), 0.0)
        es_price_pnl = (
            _sf(es_state.get("cum_price_pnl_usd"), 0.0)
            + _sf(es_state.get("cum_settlement_price_pnl_usd"), 0.0)
            + _sf(es_state.get("cum_bounce_pnl_usd"), 0.0)
        )
        # Keep earned_carry strictly funding + Tier-0 idle yield; track signed XS/micro price MTM separately.
        es_earned = es_funding + es_idle_yield
        es_daily_tot = es_funding / max(es_days, 7.0) + es_res_daily
    totals = SleeveTotals(
        equity_usd=es_eq,
        days=es_days,
        daily_usd=es_daily_tot,
        earned_carry_usd=es_earned,
        costs_usd=es_costs,
        open_entry_costs_usd=es_open_entry_c,
        exit_cost_usd=es_exit_cost,
        active_notional_usd=es_active_ntl,
        reserve_notional_usd=es_swept,
        open_count=len(es_pos_list),
        rotation_per_day_usd=_observed_rotation(es_ticks_df, es_rotation),
    )
    book = SleeveBook(
        es_eq, state=es_state, exit_cost_rate=exit_rate,
        idle_usd=es_swept, idle_apr_pct=max(0.0, es_t0_apr),
    )
    return totals, book, es_price_pnl


def other_sleeves(inp: PaybackInputs) -> OtherSleeves:
    """The cross-sectional books, micro-alpha and Boros, for complete Autopilot payback tracking."""
    out = OtherSleeves({}, {}, {})
    fallback_t0_apr_pct = inp.tier0_apr_pct()
    for sleeve_id, folder, default_start, exit_rate in _OTHER_SLEEVES:
        state = read_json_safe(inp.data_root / folder / "state.json")
        if not isinstance(state, dict) or not state:
            continue
        out.totals[sleeve_id], out.books[sleeve_id], price_pnl = _other_sleeve(
            state,
            read_parquet_cached(inp.data_root / folder / "ticks.parquet"),
            sleeve_id=sleeve_id,
            default_start=default_start,
            exit_rate=exit_rate,
            fallback_t0_apr_pct=fallback_t0_apr_pct,
        )
        if price_pnl is not None:
            out.price_pnl_usd[sleeve_id] = price_pnl
    return out
