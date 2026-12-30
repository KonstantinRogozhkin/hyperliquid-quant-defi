"""The delta-neutral carry books of the payback report: Spot+Perp, Cross-DEX, HIP-3 and CEX×DEX."""

from __future__ import annotations

from hl_quant.analytics.payback.history import _build_usd_history_from_ticks
from hl_quant.analytics.payback.model import BookReport, CexDexPace, PaybackInputs, Row, SleeveTotals
from hl_quant.analytics.payback.rows import (
    _deal_payback_pct,
    _extract_positions_list,
    _finalize_strategy_row,
    _fmt_cap_tag,
    _live_hours_held,
    format_spot_leg_label,
)
from hl_quant.common.num import lenient_float as _sf
from hl_quant.portfolio.carry_forecast import projected_spread_apr
from hl_quant.portfolio.fund_positions import SleeveBook
from hl_quant.portfolio.payback_bridge import observed_daily_income
from hl_quant.portfolio.sleeve_ledger_costs import _observed_rotation, _sleeve_churn_cost_usd, _ticks_observed_days


def spot_perp_report(inp: PaybackInputs) -> BookReport:
    """Spot + Perp + HLP Reserve ($100k); its HLP and Tier-0 reserves are listed among its deals."""
    sp_state, sp_ticks_df = inp.spot_perp
    deals: list[Row] = []
    sp_start = _sf((sp_state or {}).get("starting_capital_usd"), 100_000.0)
    sp_eq = _sf((sp_state or {}).get("equity_usd"), sp_start)
    sp_hlp_usd = _sf((sp_state or {}).get("hlp_reserve_usd"), 0.0)
    sp_hlp_apr = _sf((sp_state or {}).get("hlp_apr_pct"), 0.0)
    sp_fund = _sf((sp_state or {}).get("cum_funding_usd"), 0.0)
    sp_hlp_yield = _sf((sp_state or {}).get("cum_hlp_yield_usd"), 0.0)
    sp_col_yield = _sf((sp_state or {}).get("cum_collateral_yield_usd"), 0.0)
    sp_basis = _sf((sp_state or {}).get("cum_basis_mtm_usd"), 0.0)
    sp_costs = abs(_sf((sp_state or {}).get("cum_costs_usd"), 0.0))
    sp_pos_list = _extract_positions_list((sp_state or {}).get("positions"))
    sp_days = max(1.0 / 24.0, _ticks_observed_days(sp_ticks_df))
    sp_pair_daily = 0.0
    sp_exit_cost = 0.0
    sp_active_ntl = 0.0
    sp_open_entry_costs = 0.0
    for sym, p in sp_pos_list:
        perp_ntl = abs(_sf(p.get("perp_notional_usd"), _sf(p.get("spot_notional_usd"), 0.0)))
        spot_ntl = abs(_sf(p.get("spot_notional_usd"), perp_ntl))
        if (
            p.get("rate_mode") == "boros_fixed"
            and inp.now_ms < int(_sf(p.get("boros_maturity_ms"), 0.0))
            and _sf(p.get("boros_locked_apr_pct"), 0.0) > 0.0
        ):
            live_apr = _sf(p.get("boros_locked_apr_pct"), 0.0)
        else:
            live_apr = _sf(p.get("live_funding_apr_pct"), _sf(p.get("entry_funding_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        sp_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else (perp_ntl + spot_ntl) * 0.00045
        tot_c = entry_c + est_exit_c
        col_apr_p = _sf(p.get("collateral_apr_pct"), 0.0)
        earned_c = _sf(p.get("cum_funding_usd"), 0.0) + _sf(p.get("cum_collateral_yield_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = (perp_ntl * (live_apr / 100.0) + spot_ntl * (col_apr_p / 100.0)) / 365.0
        eff_live_apr = live_apr + (col_apr_p * (spot_ntl / perp_ntl) if perp_ntl > 0 else col_apr_p)
        sp_pair_daily += d_carry
        sp_exit_cost += est_exit_c
        sp_active_ntl += perp_ntl + spot_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        deals.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp",
                "strategy_label_ru": "Спот + Перп",
                "symbol": sym,
                "direction": f"Long {format_spot_leg_label(sym, p)} / Short Perp",
                "notional_usd": round(perp_ntl, 2),
                "hours_held": round(_live_hours_held(p, inp.now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(eff_live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Negative funding"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Отриц. фандинг"),
            }
        )
    sp_hlp_daily = sp_hlp_usd * (sp_hlp_apr / 100.0) / 365.0
    sp_swept = max(0.0, _sf((sp_state or {}).get("swept_treasury_usd"), 0.0))
    sp_t0_apr = _sf(
        (sp_state or {}).get("treasury_lending_apr_pct"),
        inp.tier0_apr_pct(),
    )
    sp_idle_yield = max(
        0.0,
        _sf(
            (sp_state or {}).get("cum_tier0_lending_yield_usd"),
            _sf((sp_state or {}).get("cum_idle_yield_usd"), 0.0),
        ),
    )
    sp_t0_daily = sp_swept * (max(0.0, sp_t0_apr) / 100.0) / 365.0
    if sp_hlp_usd > 1.0:
        deals.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp",
                "strategy_label_ru": "Спот + Перп",
                "symbol": "HLP Vault",
                "direction": "Idle USDC Reserve",
                "notional_usd": round(sp_hlp_usd, 2),
                "hours_held": round(sp_days * 24.0, 1),
                "entry_plus_exit_cost_usd": 0.0,
                "earned_carry_usd": round(sp_hlp_yield, 2),
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": round(sp_hlp_yield, 2),
                "payback_pct": 100.0,
                "carry_payback_pct": 100.0,
                "carry_per_day_usd": round(sp_hlp_daily, 2),
                "live_apr_pct": round(sp_hlp_apr, 2),
                "eta_breakeven_hours": 0.0,
                "status_code": "in_profit",
                "status_en": "Zero-fee vault yield",
                "status_ru": "Доход хранилища без комиссий",
            }
        )
    if sp_swept > 1.0:
        deals.append(
            {
                "strategy_id": "spot_perp_paper",
                "strategy_label_en": "Spot + Perp",
                "strategy_label_ru": "Спот + Перп",
                "symbol": "Tier-0 Treasury Sweep",
                "direction": "HyperEVM Lending Reserve",
                "notional_usd": round(sp_swept, 2),
                "hours_held": round(sp_days * 24.0, 1),
                "entry_plus_exit_cost_usd": 0.0,
                "earned_carry_usd": round(sp_idle_yield, 2),
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": round(sp_idle_yield, 2),
                "payback_pct": 100.0,
                "carry_payback_pct": 100.0,
                "carry_per_day_usd": round(sp_t0_daily, 2),
                "live_apr_pct": round(sp_t0_apr, 2),
                "eta_breakeven_hours": 0.0,
                "status_code": "in_profit",
                "status_en": "Zero-fee lending reserve",
                "status_ru": "Резерв лендинга (0% комиссий)",
            }
        )
    sp_gross_daily = sp_pair_daily + sp_hlp_daily + sp_t0_daily
    sp_tag = _fmt_cap_tag(sp_start)
    sp_churn_costs = _sleeve_churn_cost_usd(
        sp_ticks_df,
        "tick_costs_usd",
        total_costs_usd=sp_costs,
        open_entry_costs_usd=sp_open_entry_costs,
        open_positions=sp_pos_list,
    )
    sp_daily_fees = sp_churn_costs / max(sp_days, 1.0)
    sp_rotation = _observed_rotation(sp_ticks_df, sp_daily_fees)
    sp_row = _finalize_strategy_row(
        strategy_id="spot_perp_paper",
        label_en=f"Spot + Perp ({sp_tag})",
        label_ru=f"Спот + Перп ({sp_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=sp_start,
        current_equity_usd=sp_eq,
        sunk_entry_fees_usd=sp_costs,
        est_exit_cost_usd=sp_exit_cost,
        earned_carry_usd=sp_fund + sp_hlp_yield + sp_col_yield + sp_idle_yield,
        basis_mtm_usd=sp_basis,
        gross_carry_per_day_usd=sp_gross_daily,
        ongoing_fee_burn_per_day_usd=sp_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(sp_pos_list),
        active_notional_usd=sp_active_ntl,
        reserve_notional_usd=sp_hlp_usd + sp_swept,
        target_working_apr_pct=11.5,
        conservative_apr_pct=6.5,
        history=_build_usd_history_from_ticks(
            sp_ticks_df,
            starting_capital_usd=sp_start,
            current_equity_usd=sp_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=sp_days,
        idle_reason_en="In HLP / cash — awaiting positive funding streak",
        idle_reason_ru="В резерве HLP / кэше — ждёт положительный фандинг",
    )
    return BookReport(
        tag=sp_tag,
        card=sp_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=sp_eq,
            days=sp_days,
            daily_usd=sp_gross_daily,
            earned_carry_usd=sp_fund + sp_hlp_yield + sp_col_yield + sp_idle_yield,
            costs_usd=sp_costs,
            open_entry_costs_usd=sp_open_entry_costs,
            exit_cost_usd=sp_exit_cost,
            active_notional_usd=sp_active_ntl,
            reserve_notional_usd=sp_hlp_usd + sp_swept,
            open_count=len(sp_pos_list),
            rotation_per_day_usd=sp_rotation,
        ),
        rotation_fees_daily_usd=sp_daily_fees,
        book=SleeveBook(sp_eq, deals, state=sp_state),
        pairs_daily_usd=sp_pair_daily,
    )


def cross_dex_report(inp: PaybackInputs) -> BookReport:
    """Cross-DEX HL x Lighter x Extended ($50k default)."""
    cd_state, cd_ticks_df = inp.cross_dex
    deals: list[Row] = []
    cd_start = _sf((cd_state or {}).get("starting_capital_usd"), 50_000.0)
    cd_eq = _sf((cd_state or {}).get("equity_usd"), cd_start)
    cd_fund = _sf((cd_state or {}).get("cum_funding_usd"), 0.0)
    cd_basis = _sf((cd_state or {}).get("cum_basis_mtm_usd"), 0.0)
    cd_costs = abs(_sf((cd_state or {}).get("cum_costs_usd"), 0.0))
    cd_pos_list = _extract_positions_list((cd_state or {}).get("positions"))
    cd_days = max(1.0 / 24.0, _ticks_observed_days(cd_ticks_df))
    cd_daily = 0.0
    cd_exit_cost = 0.0
    cd_active_ntl = 0.0
    cd_open_entry_costs = 0.0
    for sym, p in cd_pos_list:
        hl_ntl = abs(_sf(p.get("hl_notional_usd"), 0.0))
        oth_ntl = abs(_sf(p.get("other_notional_usd"), 0.0))
        leg_ntl = 0.5 * (hl_ntl + oth_ntl) if (hl_ntl > 0 and oth_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        cd_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.00065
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
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        deals.append(
            {
                "strategy_id": "cross_dex_paper",
                "strategy_label_en": "Cross-DEX HL×Lighter×Ext",
                "strategy_label_ru": "Кросс-DEX HL×Lighter×Ext",
                "symbol": sym,
                "direction": str(p.get("direction") or "HL vs Lighter"),
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_live_hours_held(p, inp.now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Spread flipped"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Спред сжался"),
            }
        )
    cd_tag = _fmt_cap_tag(cd_start)
    cd_swept = max(0.0, _sf((cd_state or {}).get("swept_treasury_usd"), 0.0))
    cd_idle_yield = max(
        0.0,
        _sf((cd_state or {}).get("cum_idle_yield_usd"), _sf((cd_state or {}).get("reserve_yield_usd"), 0.0)),
    )
    cd_res_apr = max(
        0.0,
        _sf((cd_state or {}).get("reserve_apr_pct"), _sf((cd_state or {}).get("treasury_lending_apr_pct"), 0.0)),
    )
    cd_res_daily = cd_swept * (cd_res_apr / 100.0) / 365.0
    cd_churn_costs = _sleeve_churn_cost_usd(
        cd_ticks_df,
        "tick_costs_usd",
        total_costs_usd=cd_costs,
        open_entry_costs_usd=cd_open_entry_costs,
        open_positions=cd_pos_list,
    )
    cd_daily_fees = cd_churn_costs / max(cd_days, 1.0)
    cd_rotation = _observed_rotation(cd_ticks_df, cd_daily_fees)
    cd_row = _finalize_strategy_row(
        strategy_id="cross_dex_paper",
        label_en=f"Cross-DEX HL×Lighter×Ext ({cd_tag})",
        label_ru=f"Кросс-DEX HL×Lighter×Ext ({cd_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=cd_start,
        current_equity_usd=cd_eq,
        sunk_entry_fees_usd=cd_costs,
        est_exit_cost_usd=cd_exit_cost,
        earned_carry_usd=cd_fund + cd_idle_yield,
        basis_mtm_usd=cd_basis,
        gross_carry_per_day_usd=cd_daily + cd_res_daily,
        ongoing_fee_burn_per_day_usd=cd_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(cd_pos_list),
        active_notional_usd=cd_active_ntl,
        reserve_notional_usd=cd_swept,
        target_working_apr_pct=9.0,
        conservative_apr_pct=4.5,
        history=_build_usd_history_from_ticks(
            cd_ticks_df,
            starting_capital_usd=cd_start,
            current_equity_usd=cd_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=cd_days,
        idle_reason_en="In cash — awaiting >15% Cross-DEX spread",
        idle_reason_ru="В кэше — ждёт спред >15% между DEX",
    )
    return BookReport(
        tag=cd_tag,
        card=cd_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=cd_eq,
            days=cd_days,
            daily_usd=cd_daily + cd_res_daily,
            earned_carry_usd=cd_fund + cd_idle_yield,
            costs_usd=cd_costs,
            open_entry_costs_usd=cd_open_entry_costs,
            exit_cost_usd=cd_exit_cost,
            active_notional_usd=cd_active_ntl,
            reserve_notional_usd=cd_swept,
            open_count=len(cd_pos_list),
            rotation_per_day_usd=cd_rotation,
        ),
        rotation_fees_daily_usd=cd_daily_fees,
        book=SleeveBook(cd_eq, deals, idle_usd=cd_swept, idle_apr_pct=cd_res_apr, state=cd_state),
        pairs_daily_usd=cd_daily,
    )


def hip3_report(inp: PaybackInputs) -> BookReport:
    """HIP-3 Cross-Builder ($50k default)."""
    h3_state, h3_ticks_df = inp.hip3
    deals: list[Row] = []
    h3_start = _sf((h3_state or {}).get("starting_capital_usd"), 50_000.0)
    h3_eq = _sf((h3_state or {}).get("equity_usd"), h3_start)
    h3_fund = _sf((h3_state or {}).get("cum_funding_usd"), 0.0)
    h3_basis = _sf((h3_state or {}).get("cum_basis_mtm_usd"), 0.0)
    h3_costs = abs(_sf((h3_state or {}).get("cum_costs_usd"), 0.0))
    h3_pos_list = _extract_positions_list((h3_state or {}).get("positions"))
    h3_days = max(1.0 / 24.0, _ticks_observed_days(h3_ticks_df))
    h3_daily = 0.0
    h3_exit_cost = 0.0
    h3_active_ntl = 0.0
    h3_open_entry_costs = 0.0
    for sym, p in h3_pos_list:
        s_ntl = abs(_sf(p.get("short_notional_usd"), 0.0))
        l_ntl = abs(_sf(p.get("long_notional_usd"), 0.0))
        leg_ntl = 0.5 * (s_ntl + l_ntl) if (s_ntl > 0 and l_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        h3_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.0009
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
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        dir_str = str(
            p.get("direction")
            or (
                f"Short {p['short_symbol']} / Long {p['long_symbol']}"
                if p.get("short_symbol") and p.get("long_symbol")
                else "HIP-3 Pair"
            )
        )
        deals.append(
            {
                "strategy_id": "hip3_paper",
                "strategy_label_en": "HIP-3 Cross-Builder",
                "strategy_label_ru": "HIP-3 Меж-площадочный",
                "symbol": sym,
                "direction": dir_str,
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_live_hours_held(p, inp.now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Weekend / flat spread"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Выходные / узкий спред"),
            }
        )
    h3_tag = _fmt_cap_tag(h3_start)
    h3_swept = max(0.0, _sf((h3_state or {}).get("swept_treasury_usd"), 0.0))
    h3_idle_yield = max(
        0.0,
        _sf((h3_state or {}).get("cum_idle_yield_usd"), _sf((h3_state or {}).get("reserve_yield_usd"), 0.0)),
    )
    h3_res_apr = max(
        0.0,
        _sf((h3_state or {}).get("reserve_apr_pct"), _sf((h3_state or {}).get("treasury_lending_apr_pct"), 0.0)),
    )
    h3_res_daily = h3_swept * (h3_res_apr / 100.0) / 365.0
    h3_churn_costs = _sleeve_churn_cost_usd(
        h3_ticks_df,
        "tick_costs_usd",
        total_costs_usd=h3_costs,
        open_entry_costs_usd=h3_open_entry_costs,
        open_positions=h3_pos_list,
    )
    h3_daily_fees = h3_churn_costs / max(h3_days, 1.0)
    h3_rotation = _observed_rotation(h3_ticks_df, h3_daily_fees)
    h3_row = _finalize_strategy_row(
        strategy_id="hip3_paper",
        label_en=f"HIP-3 Cross-Builder ({h3_tag})",
        label_ru=f"HIP-3 Меж-площадочный ({h3_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=h3_start,
        current_equity_usd=h3_eq,
        sunk_entry_fees_usd=h3_costs,
        est_exit_cost_usd=h3_exit_cost,
        earned_carry_usd=h3_fund + h3_idle_yield,
        basis_mtm_usd=h3_basis,
        gross_carry_per_day_usd=h3_daily + h3_res_daily,
        ongoing_fee_burn_per_day_usd=h3_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(h3_pos_list),
        active_notional_usd=h3_active_ntl,
        reserve_notional_usd=h3_swept,
        target_working_apr_pct=8.5,
        conservative_apr_pct=4.0,
        history=_build_usd_history_from_ticks(
            h3_ticks_df,
            starting_capital_usd=h3_start,
            current_equity_usd=h3_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=h3_days,
        idle_reason_en="In cash — awaiting TradFi / RWA session open",
        idle_reason_ru="В кэше — ждёт открытие сессии TradFi / RWA",
    )
    return BookReport(
        tag=h3_tag,
        card=h3_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=h3_eq,
            days=h3_days,
            daily_usd=h3_daily + h3_res_daily,
            earned_carry_usd=h3_fund + h3_idle_yield,
            costs_usd=h3_costs,
            open_entry_costs_usd=h3_open_entry_costs,
            exit_cost_usd=h3_exit_cost,
            active_notional_usd=h3_active_ntl,
            reserve_notional_usd=h3_swept,
            open_count=len(h3_pos_list),
            rotation_per_day_usd=h3_rotation,
        ),
        rotation_fees_daily_usd=h3_daily_fees,
        book=SleeveBook(h3_eq, deals, idle_usd=h3_swept, idle_apr_pct=h3_res_apr, state=h3_state),
        pairs_daily_usd=h3_daily,
    )


def cex_dex_report(inp: PaybackInputs) -> tuple[BookReport | None, CexDexPace]:
    """CEX x DEX HL x OKX/Bybit/Binance ($100k default); no report until its first tick."""
    cx_state, cx_ticks_df = inp.cex_dex
    if not isinstance(cx_state, dict):
        return None, CexDexPace()
    deals: list[Row] = []
    cx_eq = _sf(cx_state.get("equity_usd"), 100_000.0)
    cx_days = max(1.0 / 24.0, _ticks_observed_days(cx_ticks_df))
    cx_daily = 0.0
    cx_projected: dict[str, float] = {}
    cx_fund = _sf(cx_state.get("cum_funding_usd"), 0.0)
    cx_costs = abs(_sf(cx_state.get("cum_costs_usd"), 0.0))
    cx_open_entry_costs = 0.0
    cx_exit_cost = 0.0
    cx_active_ntl = 0.0
    cx_tag = _fmt_cap_tag(_sf(cx_state.get("starting_capital_usd"), 100_000.0))
    cx_start = _sf(cx_state.get("starting_capital_usd"), 100_000.0)
    cx_basis = _sf(cx_state.get("cum_basis_mtm_usd"), 0.0)
    cx_pos_list = _extract_positions_list(cx_state.get("positions"))
    for sym, p in cx_pos_list:
        hl_ntl = abs(_sf(p.get("hl_notional_usd"), 0.0))
        cex_ntl = abs(_sf(p.get("cex_notional_usd"), _sf(p.get("other_notional_usd"), 0.0)))
        leg_ntl = 0.5 * (hl_ntl + cex_ntl) if (hl_ntl > 0 and cex_ntl > 0) else abs(_sf(p.get("leg_notional_usd"), 0.0))
        live_apr = _sf(p.get("live_spread_apr_pct"), _sf(p.get("entry_spread_apr_pct"), 0.0))
        entry_c = abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0)))
        cx_open_entry_costs += entry_c
        stored_exit = _sf(p.get("est_exit_cost_usd"), 0.0)
        est_exit_c = stored_exit if stored_exit > 0 else leg_ntl * 0.0007
        tot_c = entry_c + est_exit_c
        earned_c = _sf(p.get("cum_funding_usd"), 0.0)
        b_mtm = _sf(p.get("cum_basis_mtm_usd"), 0.0)
        net_p = _sf(p.get("net_pnl_usd"), earned_c + b_mtm - entry_c)
        d_carry = leg_ntl * (live_apr / 100.0) / 365.0
        cx_daily += d_carry
        coin = str(p.get("coin") or sym).upper()
        projected = leg_ntl * projected_spread_apr(p, live_apr) / 36_500.0
        cx_projected[coin] = cx_projected.get(coin, 0.0) + projected
        cx_exit_cost += est_exit_c
        cx_active_ntl += 2.0 * leg_ntl
        rem_usd = max(0.0, tot_c - (earned_c + b_mtm))
        eta_h = round((rem_usd / d_carry) * 24.0, 1) if rem_usd > 0.001 and d_carry > 0.001 else (0.0 if rem_usd <= 0.001 else None)
        pb_pct = _deal_payback_pct(tot_c, rem_usd)
        carry_pb = round(min(100.0, max(0.0, (earned_c / tot_c) * 100.0)), 1) if tot_c > 0.001 else 100.0
        deals.append(
            {
                "strategy_id": "cex_dex_paper",
                "strategy_label_en": "CEX×DEX HL×OKX/Bybit/Bin",
                "strategy_label_ru": "CEX×DEX HL×OKX/Bybit/Bin",
                "symbol": sym,
                "direction": str(p.get("direction") or "HL vs CEX"),
                "notional_usd": round(leg_ntl, 2),
                "hours_held": round(_live_hours_held(p, inp.now_ms), 1),
                "entry_plus_exit_cost_usd": round(tot_c, 2),
                "earned_carry_usd": round(earned_c, 2),
                "basis_mtm_usd": round(b_mtm, 2),
                "net_pnl_usd": round(net_p, 2),
                "payback_pct": round(pb_pct, 1),
                "carry_payback_pct": carry_pb,
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(live_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_usd <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Paid back" if rem_usd <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Spread flipped"),
                "status_ru": "Окупилась" if rem_usd <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Спред сжался"),
            }
        )
    cx_swept = max(0.0, _sf(cx_state.get("swept_treasury_usd"), 0.0))
    cx_idle_yield = max(
        0.0,
        _sf(cx_state.get("cum_idle_yield_usd"), _sf(cx_state.get("reserve_yield_usd"), 0.0)),
    )
    cx_res_apr = max(
        0.0,
        _sf(cx_state.get("reserve_apr_pct"), _sf(cx_state.get("treasury_lending_apr_pct"), 0.0)),
    )
    cx_res_daily = cx_swept * (cx_res_apr / 100.0) / 365.0
    cx_churn_costs = _sleeve_churn_cost_usd(
        cx_ticks_df,
        "tick_costs_usd",
        total_costs_usd=cx_costs,
        open_entry_costs_usd=cx_open_entry_costs,
        open_positions=cx_pos_list,
    )
    cx_daily_fees = cx_churn_costs / max(cx_days, 1.0)
    cx_rotation = _observed_rotation(cx_ticks_df, cx_daily_fees)
    # Pairs open and close all day: the income is the average of the same days as the rotation cost, not of this minute.
    cx_average = observed_daily_income(cx_ticks_df, ("tick_funding_usd", "tick_idle_yield_usd"), cx_days)
    cx_row = _finalize_strategy_row(
        strategy_id="cex_dex_paper",
        label_en=f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
        label_ru=f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
        category="Market Neutral",
        is_live=False,
        starting_capital_usd=cx_start,
        current_equity_usd=cx_eq,
        sunk_entry_fees_usd=cx_costs,
        est_exit_cost_usd=cx_exit_cost,
        earned_carry_usd=cx_fund + cx_idle_yield,
        basis_mtm_usd=cx_basis,
        gross_carry_per_day_usd=cx_daily + cx_res_daily if cx_average is None else cx_average,
        ongoing_fee_burn_per_day_usd=cx_rotation,
        mgmt_fee_per_day_usd=0.0,
        open_positions_count=len(cx_pos_list),
        active_notional_usd=cx_active_ntl,
        reserve_notional_usd=cx_swept,
        target_working_apr_pct=10.0,
        conservative_apr_pct=5.0,
        history=_build_usd_history_from_ticks(
            cx_ticks_df,
            starting_capital_usd=cx_start,
            current_equity_usd=cx_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=cx_days,
        idle_reason_en="In cash — awaiting persistent CEX×DEX spread",
        idle_reason_ru="В кэше — ждёт устойчивый спред CEX×DEX",
    )
    report = BookReport(
        tag=cx_tag,
        card=cx_row,
        deals=deals,
        totals=SleeveTotals(
            equity_usd=cx_eq,
            days=cx_days,
            daily_usd=cx_daily + cx_res_daily if cx_average is None else cx_average,
            earned_carry_usd=cx_fund + cx_idle_yield,
            costs_usd=cx_costs,
            open_entry_costs_usd=cx_open_entry_costs,
            exit_cost_usd=cx_exit_cost,
            active_notional_usd=cx_active_ntl,
            reserve_notional_usd=cx_swept,
            open_count=len(cx_pos_list),
            rotation_per_day_usd=cx_rotation,
        ),
        rotation_fees_daily_usd=cx_daily_fees,
        book=SleeveBook(cx_eq, deals, idle_usd=cx_swept, idle_apr_pct=cx_res_apr, state=cx_state),
        pairs_daily_usd=cx_daily,
    )
    return report, CexDexPace(cx_daily, cx_res_daily, cx_average, cx_projected)
