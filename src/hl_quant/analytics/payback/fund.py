"""The Capital Autopilot in the payback report: its card, and the positions the fund itself holds.

The fund takes its share of every funded book (``SleeveTotals``) and adds what it holds directly: the Tier-0 and HLP
reserves, the HyperEVM yield stack and the Crisis CTA. Sleeves are added one by one into ``_Running``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pandas as pd

from hl_quant.analytics.payback.history import _build_usd_history_from_ticks
from hl_quant.analytics.payback.model import CardBooks, CexDexPace, OtherSleeves, PaybackInputs, Row, SleeveTotals
from hl_quant.analytics.payback.rows import _finalize_strategy_row, _fmt_cap_tag
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import lenient_float as _sf
from hl_quant.portfolio.fund_positions import SleeveBook, build_fund_positions, yield_stack_rows
from hl_quant.portfolio.payback_bridge import (
    attribute_active_sleeve_pnl,
    attribute_remaining_autopilot_pnl,
    rebalance_pace,
    resolve_hlp_reserve_earned_usd,
)
from hl_quant.portfolio.sleeve_ledger_costs import _ticks_observed_days


class FundReport(NamedTuple):
    tag: str
    card: Row
    fund_positions: list[Row]
    start: float
    days: float
    gross_daily: float
    fee_burn_daily: float
    rebalance_daily: float
    rebalance_one_off: float
    rebalance_all_daily: float


@dataclass(frozen=True, slots=True)
class _Fund:
    """The fund's own state, read once."""

    state: Any
    ticks: pd.DataFrame | None
    start: float
    eq: float
    gross_eq: float
    days: float
    sleeves: list[Any]
    sleeve_cum_pnl: dict[str, Any]
    cta_state: dict[str, Any]
    cta_cum_cost: float
    booked_fees: float
    telemetry: Any
    tier0_apr_pct: float
    reserve_blocked: bool
    hlp_apr_pct: float


@dataclass(slots=True)
class _Running:
    """Totals of the fund while its sleeves are added; ``rows`` is the report's ``open_positions`` list."""

    sunk_fees: float
    rows: list[Row]
    cx_ratio: float = 0.0
    rotation_daily: float = 0.0
    gross_daily: float = 0.0
    earned_carry: float = 0.0
    alpha_price_pnl: float = 0.0
    exit_cost: float = 0.0
    active_ntl: float = 0.0
    reserve_ntl: float = 0.0
    open_cnt: int = 0
    alpha_by_sleeve: dict[str, float] = field(default_factory=dict)
    attributed: set[str] = field(default_factory=set)
    own_rows: dict[str, list[Row]] = field(default_factory=dict)


def _load_fund(inp: PaybackInputs) -> _Fund:
    state, ticks = inp.fund
    ap_start = _sf((state or {}).get("starting_capital_usd"), 250_000.0)
    ap_eq = _sf((state or {}).get("net_equity_usd"), _sf((state or {}).get("equity_usd"), ap_start))
    ap_gross_eq = _sf(
        (state or {}).get("gross_equity_usd"),
        _sf((state or {}).get("equity_usd"), ap_eq),
    )
    ap_mgmt = abs(_sf((state or {}).get("cum_mgmt_fee_usd"), 0.0))
    ap_perf = abs(_sf((state or {}).get("cum_perf_fee_usd"), 0.0)) + abs(_sf((state or {}).get("accrued_perf_fee_usd"), 0.0))
    ap_reb_cost = abs(_sf((state or {}).get("cum_rebalance_cost_usd"), 0.0))
    ap_sleeves = (state or {})["sleeves"] if isinstance((state or {}).get("sleeves"), list) else []
    ap_days = max(1.0 / 24.0, _ticks_observed_days(ticks))

    eff_hlp_apr = _sf((inp.spot_perp.state or {}).get("hlp_apr_pct"), 0.0)
    if eff_hlp_apr <= 0.0:
        evm_vaults = ((inp.overview.get("hyperevm") or {}).get("vaults")) if isinstance(inp.overview.get("hyperevm"), dict) else None
        if isinstance(evm_vaults, list) and evm_vaults and isinstance(evm_vaults[0], dict):
            eff_hlp_apr = _sf(evm_vaults[0].get("apr_pct"), 0.0)
    if eff_hlp_apr <= 0.0 and isinstance(inp.overview.get("yield_stack"), dict):
        eff_hlp_apr = _sf(((inp.overview.get("yield_stack") or {}).get("inputs") or {}).get("hlp_apr_pct"), 13.5)

    ap_sleeve_cum_pnl = (
        state["sleeve_cum_pnl_usd"]
        if isinstance(state, dict) and isinstance(state.get("sleeve_cum_pnl_usd"), dict)
        else {}
    )
    cta_st = (state or {})["cta_state"] if isinstance((state or {}).get("cta_state"), dict) else {}
    # Preserve the pre-split net expense once. Historical funding credits
    # must not cancel new, separately measured trading fees.
    if "cum_turnover_cost_usd" in cta_st:
        cta_cum_cost = max(0.0, _sf(cta_st.get("legacy_net_cost_usd"), 0.0)) + max(
            0.0, _sf(cta_st.get("cum_turnover_cost_usd"), 0.0)
        )
    else:
        cta_cum_cost = max(0.0, _sf(cta_st.get("cum_cost_usd"), 0.0))
    ap_sunk_fees = ap_mgmt + ap_perf + ap_reb_cost + cta_cum_cost
    ap_rt_pb_top = (state.get("risk_telemetry") or {}) if isinstance(state, dict) else {}
    eff_tier0_apr_ap = max(0.0, _sf(ap_rt_pb_top.get("tier0_lending_apr_pct"), 5.0))
    reserve_blocked = dict_or_empty(ap_rt_pb_top.get("reserve_guard")).get("blocked") is True
    return _Fund(
        state=state,
        ticks=ticks,
        start=ap_start,
        eq=ap_eq,
        gross_eq=ap_gross_eq,
        days=ap_days,
        sleeves=ap_sleeves,
        sleeve_cum_pnl=ap_sleeve_cum_pnl,
        cta_state=cta_st,
        cta_cum_cost=cta_cum_cost,
        booked_fees=ap_sunk_fees,
        telemetry=ap_rt_pb_top,
        tier0_apr_pct=eff_tier0_apr_ap,
        reserve_blocked=reserve_blocked,
        hlp_apr_pct=eff_hlp_apr,
    )


def _add_book(
    fund: _Fund, run: _Running, name: str, alloc_usd: float, book: SleeveTotals, price_pnl_usd: Mapping[str, float]
) -> None:
    live_ratio = alloc_usd / max(book.equity_usd, 1.0)
    hist_overlap = min(1.0, fund.days / max(book.days, 1e-6))
    if name == "cex_dex_paper":
        run.cx_ratio += live_ratio
    run.gross_daily += book.daily_usd * live_ratio
    run.rotation_daily += book.rotation_per_day_usd * live_ratio
    carry, alpha, sunk = attribute_active_sleeve_pnl(
        name,
        sleeve_cum_pnl=fund.sleeve_cum_pnl,
        attributed=run.attributed,
        alpha_by_sleeve=run.alpha_by_sleeve,
        sleeve_alpha_price_pnl=price_pnl_usd,
        b_carry=book.earned_carry_usd,
        b_costs=book.costs_usd,
        b_open_c=book.open_entry_costs_usd,
        live_ratio=live_ratio,
        hist_overlap=hist_overlap,
    )
    run.earned_carry += carry
    run.alpha_price_pnl += alpha
    run.sunk_fees += sunk
    run.exit_cost += book.exit_cost_usd * live_ratio
    run.active_ntl += book.active_notional_usd * live_ratio
    run.reserve_ntl += book.reserve_notional_usd * live_ratio
    run.open_cnt += book.open_count


def _add_tier0_reserve(inp: PaybackInputs, fund: _Fund, run: _Running, alloc_usd: float) -> None:
    run.attributed.add("tier0_lending_reserve")
    eff_tier0_apr = 0.0 if fund.reserve_blocked else fund.tier0_apr_pct
    t0_dir_daily = alloc_usd * (eff_tier0_apr / 100.0) / 365.0
    if isinstance(fund.state, dict) and "cum_tier0_lending_yield_usd" in fund.state:
        t0_dir_earned = max(0.0, _sf(fund.state.get("cum_tier0_lending_yield_usd"), 0.0))
        t0_first_ms = int(_sf(fund.state.get("tier0_lending_first_ts_ms"), 0.0))
        t0_hours_held = (
            max(0.0, (inp.now.timestamp() * 1000.0 - t0_first_ms) / 3_600_000.0)
            if t0_first_ms > 0
            else 0.0
        )
    else:
        t0_dir_earned = 0.0
        t0_hours_held = 0.0
    run.gross_daily += t0_dir_daily
    run.earned_carry += t0_dir_earned
    run.reserve_ntl += alloc_usd
    run.rows.insert(
        0,
        {
            "strategy_id": "autopilot",
            "strategy_label_en": "Capital Autopilot",
            "strategy_label_ru": "Автопилот капитала",
            "symbol": f"Tier-0 Lending ({(alloc_usd / max(fund.eq, 1.0)) * 100.0:.1f}%)",
            "direction": "HyperEVM Stable Lending Reserve",
            "notional_usd": round(alloc_usd, 2),
            "hours_held": round(t0_hours_held, 1),
            "entry_plus_exit_cost_usd": 0.0,
            "earned_carry_usd": round(t0_dir_earned, 2),
            "basis_mtm_usd": 0.0,
            "net_pnl_usd": round(t0_dir_earned, 2),
            "payback_pct": 100.0,
            "carry_payback_pct": 100.0,
            "carry_per_day_usd": round(t0_dir_daily, 2),
            "live_apr_pct": round(eff_tier0_apr, 2),
            "eta_breakeven_hours": 0.0,
            "status_code": "in_profit",
            "status_en": "Zero-fee lending reserve",
            "status_ru": "Резерв лендинга (0% комиссий)",
        },
    )
    run.own_rows["tier0_lending_reserve"] = [run.rows[0]]


def _add_hlp_reserve(fund: _Fund, run: _Running, alloc_usd: float) -> None:
    run.attributed.add("hlp_savings_reserve")
    hlp_dir_daily = alloc_usd * (fund.hlp_apr_pct / 100.0) / 365.0
    hlp_dir_earned = resolve_hlp_reserve_earned_usd(
        fund.state,
        fund.sleeve_cum_pnl,
        hlp_dir_daily * fund.days if (fund.ticks is not None and not fund.ticks.empty) else 0.0,
    )
    run.gross_daily += hlp_dir_daily
    run.earned_carry += hlp_dir_earned
    run.reserve_ntl += alloc_usd
    run.rows.insert(
        0,
        {
            "strategy_id": "autopilot",
            "strategy_label_en": "Capital Autopilot",
            "strategy_label_ru": "Автопилот капитала",
            "symbol": f"HLP Savings ({(alloc_usd / max(fund.eq, 1.0)) * 100.0:.1f}%)",
            "direction": "Direct HLP Vault Reserve",
            "notional_usd": round(alloc_usd, 2),
            "hours_held": round(fund.days * 24.0, 1),
            "entry_plus_exit_cost_usd": 0.0,
            "earned_carry_usd": round(hlp_dir_earned, 2),
            "basis_mtm_usd": 0.0,
            "net_pnl_usd": round(hlp_dir_earned, 2),
            "payback_pct": 100.0,
            "carry_payback_pct": 100.0,
            "carry_per_day_usd": round(hlp_dir_daily, 2),
            "live_apr_pct": round(fund.hlp_apr_pct, 2),
            "eta_breakeven_hours": 0.0,
            "status_code": "in_profit",
            "status_en": "Zero-fee vault yield",
            "status_ru": "Доход хранилища без комиссий",
        },
    )
    run.own_rows["hlp_savings_reserve"] = [run.rows[0]]


def _add_yield_stack(inp: PaybackInputs, fund: _Fund, run: _Running, alloc_usd: float) -> None:
    run.attributed.add("hyperevm_yield_stack")
    ys_blended_ap = _sf((fund.state or {}).get("yield_stack_apr_pct"), 0.0)
    if fund.reserve_blocked:
        ys_eff_apr = 0.0
    elif ys_blended_ap > 0.0:
        ys_eff_apr = ys_blended_ap
    else:
        ys_doc_pb = dict_or_empty(inp.overview.get("yield_stack"))
        ys_strats_pb = ys_doc_pb["strategies"] if isinstance(ys_doc_pb.get("strategies"), list) else []
        ys_eff_apr = max(
            (
                _sf(s.get("net_deposit_apr_pct"), 0.0)
                for s in ys_strats_pb
                if isinstance(s, dict)
                and inp.readers.is_allocatable_yield_stack_row(s)
                and (s.get("liq_buffer_pct") is None or _sf(s.get("liq_buffer_pct"), 0.0) >= 20.0)
            ),
            default=0.0,
        )
    run.own_rows["hyperevm_yield_stack"] = yield_stack_rows(
        fund.state or {}, alloc_usd, stack_apr_pct=max(0.0, ys_eff_apr), tier0_apr_pct=fund.tier0_apr_pct,
        exit_cost_bps=inp.readers.yield_stack_exit_cost_bps(),
        blocked=fund.reserve_blocked, now_ms=inp.now_ms,
    )
    ys_dir_daily = sum(r["carry_per_day_usd"] for r in run.own_rows["hyperevm_yield_stack"])
    if "hyperevm_yield_stack" in fund.sleeve_cum_pnl:
        ys_dir_earned = max(0.0, _sf(fund.sleeve_cum_pnl.get("hyperevm_yield_stack"), 0.0))
    else:
        ys_dir_earned = (
            ys_dir_daily * fund.days
            if (fund.ticks is not None and not fund.ticks.empty)
            else 0.0
        )
    run.gross_daily += ys_dir_daily
    run.earned_carry += ys_dir_earned
    run.reserve_ntl += alloc_usd
    # Unlike Tier-0, leaving the stack is not free: the fund pays this on every withdrawal.
    run.exit_cost += sum(r["entry_plus_exit_cost_usd"] for r in run.own_rows["hyperevm_yield_stack"])


def _add_crisis_cta(inp: PaybackInputs, fund: _Fund, run: _Running, alloc_usd: float) -> None:
    run.attributed.add("crisis_cta")
    cta_lev = abs(_sf(fund.cta_state.get("gross_leverage"), 0.0))
    cta_ntl = alloc_usd * cta_lev
    cta_exit = cta_ntl * 0.00045
    cta_collat_enabled = bool(fund.cta_state.get("collateral_yield_enabled", True))
    # Conservative CTA idle-sweep aligned with hl_telemetry_diagnostics._cta_idle_cash_and_swept_tier0:
    # cap swept collateral share at uninvested max(0, 1 - gross_lev) and <= 0.90.
    cta_uninvested_frac = max(0.0, 1.0 - min(1.0, cta_lev))
    if cta_collat_enabled and cta_uninvested_frac > 0.0:
        raw_cta_swept = fund.cta_state.get("idle_collateral_swept_share")
        if raw_cta_swept is not None:
            cta_idle_sh = min(cta_uninvested_frac, max(0.0, min(0.90, _sf(raw_cta_swept, 0.0))))
        else:
            cta_idle_sh = min(cta_uninvested_frac, 0.90)
    else:
        cta_idle_sh = 0.0
    cta_collat_daily = 0.0 if fund.reserve_blocked else alloc_usd * cta_idle_sh * (fund.tier0_apr_pct / 100.0) / 365.0
    persisted_cta_fund = dict_or_empty(fund.cta_state.get("funding_apr_by_coin"))
    cta_fund_map = {**inp.readers.local_funding_apr(inp.data_root), **persisted_cta_fund}
    cta_fallback_cost_apr = abs(_sf(fund.cta_state.get("funding_cost_fallback_apr_pct"), 10.0))
    cta_weights = dict_or_empty(fund.cta_state.get("weights"))
    cta_opened_map = dict_or_empty(fund.cta_state.get("leg_opened_ms"))
    cta_active = [(str(k), _sf(w, 0.0)) for k, w in cta_weights.items() if abs(_sf(w, 0.0)) >= 1e-4]
    cta_funding_daily = 0.0
    run.exit_cost += cta_exit
    run.active_ntl += cta_ntl
    run.reserve_ntl += alloc_usd * cta_idle_sh
    run.open_cnt += len(cta_active)
    for k_sym, w_val in cta_active:
        leg_u = abs(w_val) * alloc_usd
        base_k = k_sym.split(":", 1)[-1].upper()
        f_apr_raw = cta_fund_map.get(k_sym, cta_fund_map.get(base_k))
        # Longs (w > 0) pay positive funding; shorts (w < 0) receive positive funding.
        # When no live/local funding rate exists for a coin, retain Autopilot's conservative cost fallback.
        leg_carry_apr = (
            (-_sf(f_apr_raw, 0.0) if w_val > 0.0 else _sf(f_apr_raw, 0.0))
            if f_apr_raw is not None
            else -cta_fallback_cost_apr
        )
        leg_daily = leg_u * (leg_carry_apr / 100.0) / 365.0
        cta_funding_daily += leg_daily
        opened_ms_raw = cta_opened_map.get(k_sym)
        cta_held_h = (
            round(max(0.0, (inp.now_ms - int(opened_ms_raw)) / 3_600_000.0), 1)
            if isinstance(opened_ms_raw, (int, float)) and int(opened_ms_raw) > 0
            else None
        )
        run.rows.append(
            {
                "strategy_id": "autopilot",
                "strategy_label_en": "Capital Autopilot",
                "strategy_label_ru": "Автопилот капитала",
                "symbol": f"{k_sym} (CTA)",
                "direction": f"{'Long' if w_val > 0 else 'Short'} Perp TSMOM",
                "notional_usd": round(leg_u, 2),
                "hours_held": cta_held_h,
                "entry_plus_exit_cost_usd": round(leg_u * 0.0009, 2),
                "earned_carry_usd": 0.0,
                "basis_mtm_usd": 0.0,
                "net_pnl_usd": 0.0,
                "payback_pct": 0.0,
                "carry_per_day_usd": round(leg_daily, 2),
                "live_apr_pct": round(leg_carry_apr, 2),
                "eta_breakeven_hours": None,
                "status_code": "flat" if leg_carry_apr >= 0.0 else "recovering",
                "status_en": "Crisis tail hedge",
                "status_ru": "Защитный CTA-рукав",
            }
        )
        # The fund books the P&L of the CTA as a whole (``cta_state.cum_pnl_usd``). A leg has neither an entry price nor a
        # ledger of its own (``portfolio.open_leg_pnl`` covers the paper books only), so its P&L is unknown. The rows of
        # ``open_positions`` promise numbers to the clients of the API, so there it stays the zero it always was.
        unknown = dict.fromkeys(("earned_carry_usd", "basis_mtm_usd", "net_pnl_usd", "payback_pct"))
        run.own_rows.setdefault("crisis_cta", []).append(
            {**run.rows[-1], "category": "cta", "side": "long" if w_val > 0 else "short", **unknown}
        )
    run.gross_daily += cta_collat_daily + cta_funding_daily


def _add_margin_income(fund: _Fund, run: _Running) -> None:
    """Disjoint yield-bearing perp margin collateral + standing cross-sleeve margin netting recycle.

    Both are strictly disjoint from the Tier-0 idle sweep, as enforced in ``hl_capital_efficiency.py``.
    """
    ap_cap_eff_pb = dict_or_empty(fund.telemetry.get("capital_efficiency"))
    if ap_cap_eff_pb.get("yield_bearing_margin_enabled"):
        collat_inc_apr = max(0.0, _sf(ap_cap_eff_pb.get("portfolio_incremental_apr_pct"), 0.0))
        if collat_inc_apr > 0.0:
            run.gross_daily += fund.eq * (collat_inc_apr / 100.0) / 365.0
    if ap_cap_eff_pb.get("standing_margin_netting_recycle_enabled") and not fund.reserve_blocked:
        raw_recycled_u = ap_cap_eff_pb.get("recycled_hc_margin_usd")
        if raw_recycled_u is not None:
            recycled_principal_u = max(0.0, _sf(raw_recycled_u, 0.0))
            if recycled_principal_u > 0.0 and fund.tier0_apr_pct > 0.0:
                run.gross_daily += recycled_principal_u * (fund.tier0_apr_pct / 100.0) / 365.0
        else:
            recycle_inc_apr = max(0.0, _sf(fund.telemetry.get("standing_margin_recycle_apr_pct"), 0.0))
            hc_locked_pb = _sf(ap_cap_eff_pb.get("hc_locked_margin_usd"), -1.0)
            if hc_locked_pb >= 0.0 and fund.eq > 0.0:
                max_recycle_apr = (0.50 * hc_locked_pb / fund.eq) * max(0.0, fund.tier0_apr_pct)
                recycle_inc_apr = min(recycle_inc_apr, max_recycle_apr)
            if recycle_inc_apr > 0.0:
                run.gross_daily += fund.eq * (recycle_inc_apr / 100.0) / 365.0


def _add_portable_alpha(fund: _Fund, run: _Running, totals: Mapping[str, SleeveTotals]) -> dict[str, Any] | None:
    """Gated Portable Alpha Overlay: pure excess alpha minus the Tier-0 opportunity cost of its HyperCore margin.

    Zero double-counting with the Tier-0 sweep or the collateral yield. Returns the overlay per sleeve, if enabled.
    """
    ap_pa_pb = dict_or_empty(fund.telemetry.get("portable_alpha"))
    if ap_pa_pb.get("enabled") and isinstance(ap_pa_pb.get("overlay_usd"), dict):
        ov_margin_map = dict_or_empty(ap_pa_pb.get("per_sleeve_overlay_margin_usd"))
        for ov_s, raw_ov_u in ap_pa_pb["overlay_usd"].items():
            ov_u = max(0.0, _sf(raw_ov_u, 0.0))
            if ov_u <= 0.01 or ov_s not in totals:
                continue
            b_eq, _b_days, b_daily, _b_carry, _b_costs, _b_open_c, b_exit, b_act, b_res, _b_cnt, b_rotation = totals[ov_s]
            ov_ratio = ov_u / max(b_eq, 1.0)
            b_idle_daily = max(0.0, b_res) * (fund.tier0_apr_pct / 100.0) / 365.0
            if ov_s == "cex_dex_paper":
                run.cx_ratio += ov_ratio
            ov_excess_daily = (b_daily - b_idle_daily) * ov_ratio
            ov_m_u = (
                max(0.0, _sf(ov_margin_map.get(ov_s), 0.0))
                if ov_s in ov_margin_map
                else ov_u * min(1.0, max(0.0, 1.0 - max(0.0, b_res) / max(b_eq, 1.0)))
            )
            ov_opp_daily = ov_m_u * (fund.tier0_apr_pct / 100.0) / 365.0
            run.gross_daily += ov_excess_daily - ov_opp_daily
            run.rotation_daily += b_rotation * ov_ratio
            run.exit_cost += b_exit * ov_ratio
            run.active_ntl += b_act * ov_ratio
            run.reserve_ntl = max(0.0, run.reserve_ntl - ov_m_u)
    return dict_or_empty(ap_pa_pb.get("overlay_usd")) if ap_pa_pb.get("enabled") else None


def _held_positions(
    inp: PaybackInputs, fund: _Fund, run: _Running, books: Mapping[str, SleeveBook], overlay_usd: dict[str, Any] | None
) -> list[Row]:
    # The tick snapshot has every perp; the carry scans quote only their coins.
    market = inp.readers.tick_market(inp.data_root, inp.now_ms)
    return build_fund_positions(
        fund.sleeves,
        books=books,
        fund_rows=run.own_rows,
        fund_state=fund.state,
        overlay_usd=overlay_usd,
        funding_apr_by_coin={
            **inp.readers.local_funding_apr(inp.data_root),
            **dict_or_empty(market.get("funding") if market else None),
        },
        now_ms=inp.now_ms,
    )


def _add_released_sleeves(fund: _Fund, run: _Running) -> None:
    """Realized P&L of sleeves that are at 0% now."""
    extra_carry, extra_alpha = attribute_remaining_autopilot_pnl(
        fund.state, fund.sleeve_cum_pnl, run.attributed, run.alpha_by_sleeve
    )
    run.earned_carry += extra_carry
    run.alpha_price_pnl += extra_alpha
    # When crisis_cta is at 0% allocation, sleeve_cum_pnl_usd["crisis_cta"] is NET of the CTA's costs while the sunk
    # fees also keep them. Gross up the price P&L by those costs, or the basis MTM absorbs them as a phantom gain.
    if (
        fund.cta_cum_cost > 0.0
        and "crisis_cta" not in run.attributed
        and "crisis_cta" in fund.sleeve_cum_pnl
        and abs(_sf(fund.sleeve_cum_pnl.get("crisis_cta"), 0.0)) > 1e-6
    ):
        run.alpha_price_pnl += fund.cta_cum_cost
        run.alpha_by_sleeve["crisis_cta"] = round(
            run.alpha_by_sleeve.get("crisis_cta", 0.0) + fund.cta_cum_cost, 2
        )


def _add_default_mix(inp: PaybackInputs, fund: _Fund, run: _Running, cards: CardBooks) -> None:
    """A fund state without sleeves: assume the original fixed mix of the three carry books and HLP."""
    spot, cross, hip3 = cards.spot_perp.totals, cards.cross_dex.totals, cards.hip3.totals
    cross_pairs_daily, hip3_pairs_daily = cards.cross_dex.pairs_daily_usd, cards.hip3.pairs_daily_usd
    spot_hlp_usd = _sf((inp.spot_perp.state or {}).get("hlp_reserve_usd"), 0.0)
    run.gross_daily = (
        spot.daily_usd * (85_000.0 / max(spot.equity_usd, 1.0))
        + cross_pairs_daily * (65_000.0 / max(cross.equity_usd, 1.0))
        + hip3_pairs_daily * (50_000.0 / max(hip3.equity_usd, 1.0))
        + 37_500.0 * (fund.hlp_apr_pct / 100.0) / 365.0
    )
    run.reserve_ntl = spot_hlp_usd * (85_000.0 / max(spot.equity_usd, 1.0)) + 37_500.0


def fund_report(
    inp: PaybackInputs, cards: CardBooks, pace: CexDexPace, other: OtherSleeves, rows: list[Row]
) -> FundReport:
    """Capital Autopilot ($250k): ALL sleeves (incl. HLP Savings Reserve & Crisis CTA) minus the 1% mgmt fee.

    The reserves go in front of ``rows`` and the CTA legs to its end.
    """
    fund = _load_fund(inp)
    run = _Running(sunk_fees=fund.booked_fees, rows=rows)
    totals = {**{name: report.totals for name, report in cards.by_sleeve().items()}, **other.totals}
    books = {**{name: report.book for name, report in cards.by_sleeve().items()}, **other.books}
    fund_positions: list[Row] = []
    if fund.sleeves:
        for sl in fund.sleeves:
            if not isinstance(sl, dict):
                continue
            s_name = str(sl.get("name") or "")
            alloc_usd = _sf(sl.get("allocation_usd"), fund.start * _sf(sl.get("actual_weight_pct"), 0.0) / 100.0)
            if alloc_usd <= 0.01:
                continue
            if s_name in totals:
                _add_book(fund, run, s_name, alloc_usd, totals[s_name], other.price_pnl_usd)
            elif s_name == "uninvested_cash":
                run.reserve_ntl += alloc_usd
            elif s_name == "tier0_lending_reserve":
                _add_tier0_reserve(inp, fund, run, alloc_usd)
            elif s_name == "hlp_savings_reserve":
                _add_hlp_reserve(fund, run, alloc_usd)
            elif s_name == "hyperevm_yield_stack":
                _add_yield_stack(inp, fund, run, alloc_usd)
            elif s_name == "crisis_cta":
                _add_crisis_cta(inp, fund, run, alloc_usd)
        _add_margin_income(fund, run)
        overlay_usd = _add_portable_alpha(fund, run, totals)
        fund_positions = _held_positions(inp, fund, run, books, overlay_usd)
        _add_released_sleeves(fund, run)
    else:
        _add_default_mix(inp, fund, run, cards)
    return _fund_card(inp, fund, run, pace, fund_positions)


def _fund_card(
    inp: PaybackInputs, fund: _Fund, run: _Running, pace: CexDexPace, fund_positions: list[Row]
) -> FundReport:
    raw_mgmt_mult = fund.telemetry.get("mgmt_fee_base_mult")
    if raw_mgmt_mult is not None:
        eff_mgmt_mult = max(0.0, min(1.0, _sf(raw_mgmt_mult, 1.0)))
    elif fund.sleeves:
        eff_mgmt_mult = max(0.0, min(1.0, 1.0 - (run.reserve_ntl / max(fund.eq, 1.0))))
    else:
        eff_mgmt_mult = 1.0
    ap_mgmt_daily = fund.eq * eff_mgmt_mult * 0.01 / 365.0
    ap_rebal_daily, ap_rebal_one_off, ap_rebal_all_daily = rebalance_pace(fund.ticks, fund.days)
    ap_daily_fee_burn = ap_mgmt_daily + ap_rebal_daily + run.rotation_daily
    spot_net_daily = run.gross_daily - ap_daily_fee_burn
    if pace.average_usd is None:
        run.gross_daily -= (pace.pairs_daily_usd - sum(pace.projected_by_coin.values())) * run.cx_ratio
    else:
        spot_net_daily += (pace.pairs_daily_usd + pace.reserve_daily_usd - pace.average_usd) * run.cx_ratio
    ap_basis_mtm = (fund.eq - fund.start) - run.earned_carry - run.alpha_price_pnl + run.sunk_fees
    ap_tag = _fmt_cap_tag(fund.start)
    ap_row = _finalize_strategy_row(
        strategy_id="autopilot",
        label_en=f"Capital Autopilot ({ap_tag})",
        label_ru=f"Автопилот капитала ({ap_tag})",
        category="Multi-Strategy",
        is_live=False,
        starting_capital_usd=fund.start,
        current_equity_usd=fund.eq,
        sunk_entry_fees_usd=run.sunk_fees,
        est_exit_cost_usd=run.exit_cost,
        earned_carry_usd=run.earned_carry,
        basis_mtm_usd=ap_basis_mtm,
        gross_carry_per_day_usd=run.gross_daily,
        mgmt_fee_per_day_usd=ap_mgmt_daily,
        ongoing_fee_burn_per_day_usd=ap_rebal_daily + run.rotation_daily,
        open_positions_count=run.open_cnt,
        active_notional_usd=run.active_ntl,
        reserve_notional_usd=run.reserve_ntl,
        target_working_apr_pct=10.0,
        conservative_apr_pct=5.0,
        history=_build_usd_history_from_ticks(
            fund.ticks,
            starting_capital_usd=fund.start,
            current_equity_usd=fund.eq,
            eq_col_candidates=("net_equity_usd", "equity_usd", "gross_equity_usd"),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=fund.days,
    )
    ap_row["spot_net_carry_per_day_usd"] = round(spot_net_daily, 2)
    if run.cx_ratio > 0 and pace.projected_by_coin and pace.average_usd is None:
        leader, contribution = max(pace.projected_by_coin.items(), key=lambda entry: entry[1])
        if contribution > 0:
            ap_row["largest_cex_dex_coin"] = leader
            ap_row["net_carry_without_top_cex_dex_per_day_usd"] = round(
                run.gross_daily - ap_daily_fee_burn - contribution * run.cx_ratio, 2
            )
    ap_row["gross_equity_usd"] = round(fund.gross_eq, 2)
    ap_row["net_equity_usd"] = round(fund.eq, 2)
    ap_row["reference_tier0_apr_pct"] = None if fund.reserve_blocked else fund.telemetry.get("tier0_lending_apr_pct")
    ap_row["sleeve_rotation_per_day_usd"] = round(run.rotation_daily, 2)
    ap_row["rebalance_one_off_cost_14d_usd"] = round(ap_rebal_one_off, 2)
    ap_row["observed_net_apr_pct"] = None
    ap_row["observed_net_pnl_per_day_usd"] = None
    if fund.ticks is not None and "tick_ms" in fund.ticks:
        marks = pd.to_numeric(fund.ticks["tick_ms"], errors="coerce").dropna()
        marks = marks[marks > 0]
        if marks.nunique() >= 2:
            elapsed_days = (marks.max() - marks.min()) / 86_400_000.0
            observed_daily = (fund.eq - fund.start) / elapsed_days
            ap_row["observed_net_pnl_per_day_usd"] = round(observed_daily, 2)
            if fund.start > 0:
                ap_row["observed_net_apr_pct"] = round(observed_daily * 36_500 / fund.start, 2)
    ap_row["alpha_price_pnl_usd"] = round(run.alpha_price_pnl, 2)
    ap_row["alpha_price_pnl_by_sleeve_usd"] = dict(sorted(run.alpha_by_sleeve.items()))
    return FundReport(
        tag=ap_tag,
        card=ap_row,
        fund_positions=fund_positions,
        start=fund.start,
        days=fund.days,
        gross_daily=run.gross_daily,
        fee_burn_daily=ap_daily_fee_burn,
        rebalance_daily=ap_rebal_daily,
        rebalance_one_off=ap_rebal_one_off,
        rebalance_all_daily=ap_rebal_all_daily,
    )
