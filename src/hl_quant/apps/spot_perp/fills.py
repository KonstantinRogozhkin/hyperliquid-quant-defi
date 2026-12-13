from __future__ import annotations

from typing import Any

from hl_quant import hl_boros_fixed_funding as boros
from hl_quant.alpha.carry.spot_perp.models import SpotPerpOpportunity
from hl_quant.apps.spot_perp.allocation import SpotAllocation
from hl_quant.apps.spot_perp.budget import EntryBudget
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.eligibility import EntryTerms
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.common.num import as_float
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count


def open_position(
    *,
    eff_boros_open: dict[str, dict[str, Any]],
    opp: SpotPerpOpportunity,
    tick: SpotTick,
    sources: SpotSources,
    market: SpotMarket,
    book: SpotBook,
    budget: EntryBudget,
    terms: EntryTerms,
    allocation: SpotAllocation,
) -> None:
    entry_slip = (
        float(terms.boosted_entry_slip)
        if terms.boosted_entry_slip is not None
        else (float(opp.entry_l2_slip_bps) if opp.entry_l2_slip_bps is not None else 3.0)
    )

    open_exec_mode = "TAKER"
    open_tif = "Ioc"
    open_spot_limit_px: float | None = None
    open_perp_limit_px: float | None = None
    open_alo_cost_bps: float | None = None
    open_alo_safe: bool | None = None
    open_alo_fb: bool | None = None
    if tick.cfg.use_alo_maker_execution:
        raw_spot_o: Any = None
        raw_perp_o: Any = None
        if sources.book_fetcher is not None or sources.http_client is not None:
            try:
                raw_spot_o = market.get_book(opp.spot_pair)
                raw_perp_o = market.get_book(opp.base_symbol)
            except Exception:
                raw_spot_o, raw_perp_o = None, None
        alo_entry = sources.quote_alo(
            base_symbol=opp.base_symbol,
            spot_pair=opp.spot_pair,
            direction=opp.direction,
            is_exit=False,
            notional_usd=allocation.notional,
            spot_mid_px=opp.spot_mid_px,
            perp_mark_px=opp.perp_mark_px,
            spot_book=raw_spot_o,
            perp_book=raw_perp_o,
            cfg=tick.cfg,
            now_ms=tick.ts_ms,
        )
        if alo_entry.get("halt_reason") is not None or (
            tick.cfg.require_alo_post_only_safe
            and not alo_entry["post_only_safe"]
            and not alo_entry["used_l2_fallback"]
        ):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=opp.base_symbol,
                venue="hyperliquid",
                apr_pct=terms.expected_roe,
                reason="l2_slip",
                detail=str(alo_entry.get("halt_reason") or "alo_not_post_only_safe"),
                direction=opp.direction,
                borrow_apr_pct=opp.borrow_apr_pct,
            )
            return None
        open_spot_limit_px = float(alo_entry["spot_limit_px"])
        open_perp_limit_px = float(alo_entry["perp_limit_px"])
        open_alo_safe = bool(alo_entry["post_only_safe"])
        open_alo_fb = bool(alo_entry["used_l2_fallback"])
        if alo_entry.get("halt_reason") is None and (alo_entry["post_only_safe"] or alo_entry["used_l2_fallback"]):
            open_exec_mode = "ALO"
            open_tif = "Alo"
            open_alo_cost_bps = float(alo_entry["effective_cost_bps"])
            if tick.cfg.enable_realistic_alo_fill_model:
                p_fill_sp = max(0.40, min(0.90, as_float(alo_entry.get("fill_prob_est"), 0.72)))
                if allocation.alloc_eq * p_fill_sp >= max(1_000.0, tick.cfg.slot_equity_usd * 0.25):
                    allocation.alloc_eq = round(allocation.alloc_eq * p_fill_sp, 4)
                    if terms.use_khype_loop_open:
                        allocation.notional = allocation.alloc_eq * terms.eff_cap_eff_open
                        own_perp_margin = allocation.alloc_eq - allocation.notional
                        allocation.khype_borrowed_open = round(allocation.notional * terms.khype_borrowed_ratio, 4)
                        allocation.perp_margin = own_perp_margin + allocation.khype_borrowed_open
                    else:
                        allocation.notional = allocation.alloc_eq * terms.cap_eff
                        own_perp_margin = allocation.alloc_eq - allocation.notional
                        allocation.khype_borrowed_open = 0.0
                        allocation.perp_margin = own_perp_margin
                open_alo_cost_bps = round(open_alo_cost_bps + (1.0 - p_fill_sp) * 2.0, 4)
            entry_cost = allocation.notional * open_alo_cost_bps / 1e4
        else:
            open_exec_mode = "TAKER"
            open_tif = "Ioc"
            entry_cost = allocation.notional * (tick.cfg.one_way_fee_bps + entry_slip) / 1e4
    else:
        entry_cost = allocation.notional * (tick.cfg.one_way_fee_bps + entry_slip) / 1e4
    if allocation.perp_margin <= entry_cost:
        return None
    perp_margin_after_fee = allocation.perp_margin - entry_cost
    qty = allocation.notional / opp.spot_mid_px

    book.tick_costs_usd += entry_cost
    book.free_cash = round(book.free_cash - allocation.alloc_eq, 4)
    open_rate_mode = "floating"
    open_boros_apr = None
    open_boros_mat_ms = None
    open_boros_margin = 0.0
    if tick.cfg.enable_boros_fixed_lock and opp.direction != "reverse" and opp.base_symbol.upper() in eff_boros_open:
        b_info = eff_boros_open[opp.base_symbol.upper()]
        b_bid = as_float(b_info.get("fixed_bid_apr_pct"))
        b_mat_ms = int(b_info.get("maturity_ms") or 0)
        b_days = (
            (b_mat_ms - tick.ts_ms) / 86_400_000.0
            if b_mat_ms > tick.ts_ms
            else max(7.0, as_float(b_info.get("days_to_maturity"), 28.0))
        )
        fee_drag_open = (tick.cfg.boros_fee_drag_bps / 100.0) * (365.0 / max(b_days, 7.0))
        net_coupon_open = b_bid - fee_drag_open
        eff_fixed = net_coupon_open / (1.0 + max(0.0, tick.cfg.boros_margin_share))
        req_bm = round((qty * opp.perp_mark_px) * tick.cfg.boros_margin_share, 2)
        eff_boros_hurdle = (
            boros.compute_boros_ttm_lock_hurdle_apr(
                b_days,
                base_edge_apr_pct=tick.cfg.boros_lock_min_edge_apr_pct,
                boros_fee_bps=tick.cfg.boros_fee_drag_bps,
            )
            if tick.cfg.use_dynamic_boros_ttm_hurdle
            else tick.cfg.boros_lock_min_edge_apr_pct
        )
        if (
            b_days >= 7.0
            and eff_fixed - opp.funding_apr_pct >= eff_boros_hurdle
            and (allocation.available_to_deploy - allocation.alloc_eq) >= req_bm
        ):
            open_rate_mode = "boros_fixed"
            open_boros_apr = round(net_coupon_open, 2)
            open_boros_mat_ms = b_mat_ms if b_mat_ms > tick.ts_ms else tick.ts_ms + int(b_days * 86_400_000)
            open_boros_margin = req_bm
            book.free_cash = round(book.free_cash - open_boros_margin, 4)

    perp_ntl_open = qty * opp.perp_mark_px
    if terms.use_pm_open:
        hc_open = max(0.0, min(0.95, float(tick.cfg.portfolio_margin_collateral_haircut)))
        pm_credit_open = allocation.notional * (1.0 - hc_open)
        eff_margin_open = perp_margin_after_fee + pm_credit_open
    else:
        hc_open = 0.0
        pm_credit_open = 0.0
        eff_margin_open = perp_margin_after_fee
    book.positions[opp.base_symbol] = {
        "base_symbol": opp.base_symbol,
        "spot_pair": opp.spot_pair,
        "spot_token": opp.spot_token,
        "asset_tier": opp.asset_tier,
        "rate_mode": open_rate_mode,
        "boros_locked_apr_pct": open_boros_apr,
        "boros_maturity_ms": open_boros_mat_ms,
        "boros_margin_usd": open_boros_margin,
        "is_proxy_hedge": opp.is_proxy_hedge,
        "only_isolated": opp.only_isolated,
        "max_leverage": opp.max_leverage,
        "qty": qty,
        "entry_spot_px": opp.spot_mid_px,
        "entry_perp_px": opp.perp_mark_px,
        "last_spot_px": opp.spot_mid_px,
        "last_perp_px": opp.perp_mark_px,
        "spot_notional_usd": round(allocation.notional, 4),
        "spot_collateral_usd": round(allocation.notional, 4),
        "perp_notional_usd": round(perp_ntl_open, 4),
        "perp_margin_usd": round(perp_margin_after_fee, 4),
        "margin_locked_usd": round(max(0.0, perp_margin_after_fee - allocation.khype_borrowed_open), 4),
        "capital_lock_multiplier": round(terms.cap_lock_mult_open, 4),
        "khype_collateral_loop": bool(terms.use_khype_loop_open),
        "khype_staking_apr_pct": round(terms.khype_staking_apr_open, 2) if terms.use_khype_loop_open else 0.0,
        "khype_borrow_apr_pct": round(terms.khype_borrow_apr_open, 2) if terms.use_khype_loop_open else 0.0,
        "khype_borrowed_margin_usd": round(allocation.khype_borrowed_open, 4),
        "khype_cdp_ltv": round(allocation.khype_borrowed_open / max(allocation.notional, 1.0), 4)
        if terms.use_khype_loop_open
        else 0.0,
        "khype_net_collateral_apr_pct": round(terms.net_col_yield_on_notional, 2) if terms.use_khype_loop_open else 0.0,
        "cum_khype_borrow_cost_usd": 0.0,
        "cum_net_collateral_yield_usd": 0.0,
        "ewma_24h_funding_apr_pct": round(allocation.open_ewma24_dir, 4),
        "gross_locked_roe_apr_pct": round(allocation.open_expected_roe, 2),
        "live_locked_roe_apr_pct": round(allocation.open_expected_roe, 2),
        "portfolio_margin": terms.use_pm_open,
        "pm_collateral_haircut": hc_open,
        "pm_collateral_credit_usd": round(pm_credit_open, 4),
        "effective_perp_leverage": round(perp_ntl_open / max(eff_margin_open, 1.0), 3),
        "perp_liq_distance_pct": round(
            max(0.0, (eff_margin_open / max(perp_ntl_open, 1.0) - terms.mmr_open) / (1.0 + terms.mmr_open) * 100.0),
            2,
        ),
        "entry_funding_apr_pct": opp.funding_apr_pct,
        "live_funding_apr_pct": opp.funding_apr_pct,
        "entry_exec_basis_bps": opp.exec_basis_bps,
        "live_mark_basis_bps": opp.mark_basis_bps,
        "entry_l2_slip_bps": entry_slip,
        "entry_cost_usd": round(entry_cost, 4),
        "cum_cost_usd": round(entry_cost, 4),
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_collateral_yield_usd": 0.0,
        "collateral_apr_pct": round(terms.col_apr_open, 2),
        "net_pnl_usd": round(-entry_cost, 4),
        "hours_held": 0.0,
        "opened_ms": tick.ts_ms,
        "last_accrual_ms": tick.ts_ms,
        "payback_achieved": False,
        "direction": opp.direction,
        "borrow_apr_pct": allocation.open_borrow_apr,
        "borrow_verified": allocation.open_borrow_verified,
        "borrow_venue": allocation.open_borrow_venue,
        "borrow_rate_source": allocation.open_borrow_rate_source,
        "borrow_utilization_pct": allocation.open_borrow_utilization_pct,
        "cum_borrow_usd": 0.0,
        "opened_at_utc": tick.obs_utc,
        "execution_mode": open_exec_mode,
        "tif": open_tif,
        "spot_limit_px": open_spot_limit_px,
        "perp_limit_px": open_perp_limit_px,
        "alo_effective_cost_bps": open_alo_cost_bps,
        "alo_post_only_safe": open_alo_safe,
        "alo_used_l2_fallback": open_alo_fb,
        "signal_source": "ewma_24h_funding" if tick.cfg.use_24h_ewma_roe_hurdle else "spot_1h_funding",
        "spot_apr_at_entry": round(float(opp.funding_apr_pct), 2),
        "ewma_24h_apr_at_entry": round(float(allocation.open_ewma24_dir), 2),
        "locked_roe_at_entry_pct": round(float(allocation.open_expected_roe), 2),
        "benchmark_tier0_apr_at_entry": round(float(market.tier0_apr_eff), 2),
    }
    book.trade_rows.append(
        {
            "tick_ms": tick.ts_ms,
            "observed_at_utc": tick.obs_utc,
            "action": "OPEN",
            "base_symbol": opp.base_symbol,
            "spot_pair": opp.spot_pair,
            "direction": opp.direction,
            "borrow_apr_pct": round(as_float(allocation.open_borrow_apr, 0.0), 4),
            "borrow_rate_source": allocation.open_borrow_rate_source,
            "borrow_utilization_pct": allocation.open_borrow_utilization_pct,
            "notional_usd": round(allocation.notional, 2),
            "spot_notional_usd": round(allocation.notional, 2),
            "margin_locked_usd": round(max(0.0, perp_margin_after_fee - allocation.khype_borrowed_open), 2),
            "funding_apr_pct": opp.funding_apr_pct,
            "signal_source": "ewma_24h_funding" if tick.cfg.use_24h_ewma_roe_hurdle else "spot_1h_funding",
            "spot_apr_at_entry": round(float(opp.funding_apr_pct), 2),
            "ewma_24h_apr_at_entry": round(float(allocation.open_ewma24_dir), 2),
            "capital_lock_multiplier": round(float(terms.cap_lock_mult_open), 4),
            "locked_roe_at_entry_pct": round(float(allocation.open_expected_roe), 2),
            "benchmark_tier0_apr_at_entry": round(float(market.tier0_apr_eff), 2),
            "cost_usd": round(entry_cost, 4),
            "reason": f"streak={streak_count(budget.clean_streaks[opp.base_symbol])},basis={opp.exec_basis_bps}bps",
            "execution_mode": open_exec_mode,
            "tif": open_tif,
            "spot_limit_px": open_spot_limit_px,
            "perp_limit_px": open_perp_limit_px,
            "alo_post_only_safe": open_alo_safe,
        }
    )
