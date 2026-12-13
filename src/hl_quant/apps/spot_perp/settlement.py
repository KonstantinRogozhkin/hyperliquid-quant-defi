from __future__ import annotations

import math
from typing import Any

from hl_quant.alpha.carry.spot_perp.sizing import _pos_spot_equity
from hl_quant.apps.spot_perp.budget import EntryBudget
from hl_quant.apps.spot_perp.context import SpotMarket, SpotTick
from hl_quant.apps.spot_perp.state import _compute_30d_leverage_stats
from hl_quant.apps.spot_perp.valuation import NavDecision, SpotBook
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.storage.paper_ledger import commit_paper_tick


def settle_tick(
    *, tick: SpotTick, market: SpotMarket, book: SpotBook, nav: NavDecision, budget: EntryBudget
) -> dict[str, Any]:
    # 6. Compute final equity, exit-cost liquidation NAV & Neutral-style Live Risk & Exposure telemetry
    for p in book.positions.values():
        alo_row_bps = opt_finite_float(p.get("alo_effective_cost_bps"))
        if tick.cfg.use_alo_maker_execution and p.get("execution_mode") == "ALO" and alo_row_bps is not None:
            est_exit_bps_row = alo_row_bps
        else:
            est_exit_bps_row = tick.cfg.one_way_fee_bps + as_float(p.get("entry_l2_slip_bps"), 3.0)
        est_exit_usd = round(as_float(p.get("spot_notional_usd"), 0.0) * est_exit_bps_row / 1e4, 4)
        p["est_exit_cost_usd"] = est_exit_usd
        p["liquidation_net_pnl_usd"] = round(as_float(p.get("net_pnl_usd"), 0.0) - est_exit_usd, 4)

    spot_total_usd = sum(as_float(p.get("spot_notional_usd"), 0.0) for p in book.positions.values())
    spot_col_total_usd = sum(_pos_spot_equity(p) for p in book.positions.values())
    perp_total_usd = sum(as_float(p.get("perp_notional_usd"), 0.0) for p in book.positions.values())
    perp_margin_total_usd = sum(as_float(p.get("perp_margin_usd"), 0.0) for p in book.positions.values())
    khype_borrowed_total_usd = sum(as_float(p.get("khype_borrowed_margin_usd"), 0.0) for p in book.positions.values())
    boros_margin_total = sum(
        as_float(p.get("boros_margin_usd"), 0.0) for p in book.positions.values() if p.get("rate_mode") == "boros_fixed"
    )
    raw_final_eq = (
        spot_col_total_usd
        + perp_margin_total_usd
        - khype_borrowed_total_usd
        + boros_margin_total
        + book.hlp_usd
        + book.free_cash
        + nav.swept_usd
    )
    final_equity = round(raw_final_eq, 2) if math.isfinite(raw_final_eq) else round(book.prev_equity, 2)
    est_exit_costs_usd = round(sum(as_float(p.get("est_exit_cost_usd"), 0.0) for p in book.positions.values()), 2)
    liquidation_equity_usd = round(final_equity - est_exit_costs_usd, 2)
    start_cap = as_float(tick.state.get("starting_capital_usd"), tick.cfg.starting_capital_usd)
    ret_pct = round((final_equity / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0
    share_price = round(final_equity / start_cap, 6) if start_cap > 0 else 1.0

    gross_notional_usd = spot_total_usd + perp_total_usd + book.hlp_usd
    gross_leverage = round(gross_notional_usd / max(final_equity, 1.0), 3)
    lev_30d_avg, lev_30d_max = _compute_30d_leverage_stats(tick.ticks_path, gross_leverage, tick.ts_ms)
    net_delta_usd = round(
        sum(
            (-1.0 if p.get("direction") == "reverse" else 1.0)
            * (as_float(p.get("spot_notional_usd"), 0.0) - as_float(p.get("perp_notional_usd"), 0.0))
            for p in book.positions.values()
        ),
        2,
    )
    net_delta_pct = round(net_delta_usd / max(final_equity, 1.0) * 100.0, 4)
    min_liq_dist = (
        min(as_float(p.get("perp_liq_distance_pct"), 100.0) for p in book.positions.values())
        if book.positions
        else 100.0
    )

    # Weighted live expected APR across deployed portfolio (spot+perp funding/Boros lock + HLP + Tier-0 sweep)
    def _pos_expected_apr(p_row: dict[str, Any]) -> float:
        if (
            p_row.get("rate_mode") == "boros_fixed"
            and tick.ts_ms < as_int(p_row.get("boros_maturity_ms"), 0)
            and as_float(p_row.get("boros_locked_apr_pct")) > 0.0
        ):
            return as_float(p_row.get("boros_locked_apr_pct"))
        if p_row.get("direction") == "reverse":
            return -as_float(p_row.get("live_funding_apr_pct"), 0.0) - as_float(
                p_row.get("borrow_apr_pct"), tick.cfg.default_spot_borrow_apr_pct
            )
        return as_float(p_row.get("live_funding_apr_pct"), 0.0)

    blended_apr_num = (
        sum(as_float(p.get("perp_notional_usd"), 0.0) * _pos_expected_apr(p) for p in book.positions.values())
        + book.hlp_usd * book.hlp_apr
        + nav.swept_usd * market.tier0_apr_eff
    )
    blended_portfolio_apr_pct = round(blended_apr_num / max(final_equity, 1.0), 2)

    tier_breakdown: dict[str, float] = {}
    for p in book.positions.values():
        tier = str(p.get("asset_tier") or "Crypto - Small/Meme")
        tier_breakdown[tier] = round(
            tier_breakdown.get(tier, 0.0)
            + _pos_spot_equity(p)
            + as_float(p.get("perp_margin_usd"), 0.0)
            - as_float(p.get("khype_borrowed_margin_usd"), 0.0),
            2,
        )
    if boros_margin_total > 0:
        tier_breakdown["Pendle Boros Margin"] = round(boros_margin_total, 2)
    if book.hlp_usd > 0:
        tier_breakdown["HLP Vault Reserve"] = round(book.hlp_usd, 2)
    if nav.swept_usd > 0:
        tier_breakdown["Stablecoin Lending (Tier-0)"] = round(nav.swept_usd, 2)
    if abs(book.free_cash) > 0:
        tier_breakdown["Free USDC Buffer"] = round(book.free_cash, 2)

    net_own_perp_margin_usd = max(0.0, perp_margin_total_usd - khype_borrowed_total_usd)
    khype_debt_spillover_to_spot = max(0.0, khype_borrowed_total_usd - perp_margin_total_usd)
    net_spot_venue_usd = max(0.0, spot_col_total_usd - khype_debt_spillover_to_spot)
    venue_breakdown = {
        "HyperCore Spot": round(net_spot_venue_usd, 2),
        "HyperCore Perp Margin": round(net_own_perp_margin_usd, 2),
        "HyperCore HLP Vault": round(book.hlp_usd, 2),
        "Free USDC Reserve": round(book.free_cash, 2),
    }
    if nav.swept_usd > 0:
        venue_breakdown["HyperEVM Lending (Morpho/Felix)"] = round(nav.swept_usd, 2)
    if boros_margin_total > 0:
        venue_breakdown["Pendle Boros Margin"] = round(boros_margin_total, 2)

    cum_idle_total = round(as_float(tick.state.get("cum_idle_yield_usd"), 0.0), 4)
    tick.state.update(
        {
            "equity_usd": final_equity,
            "est_exit_costs_usd": est_exit_costs_usd,
            "liquidation_equity_usd": liquidation_equity_usd,
            "share_price": share_price,
            "return_pct": ret_pct,
            "hlp_reserve_usd": round(book.hlp_usd, 4),
            "hlp_reserve_share_pct": round(book.hlp_usd / max(final_equity, 1.0) * 100.0, 2),
            "hlp_apr_pct": book.hlp_apr,
            "hlp_tvl_usd": market.scan.hlp_tvl_usd,
            "free_cash_usd": round(book.free_cash, 4),
            "idle_cash_usd": round(nav.swept_usd, 4),
            "reserve_apr_pct": round(max(0.0, float(market.tier0_apr_eff)), 4),
            "reserve_yield_usd": cum_idle_total,
            "idle_cash_yield_usd": cum_idle_total,
            "tick_reserve_yield_usd": round(book.tick_idle_yield_usd, 4),
            "tick_idle_yield_usd": round(book.tick_idle_yield_usd, 4),
            "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
            "cum_funding_usd": round(as_float(tick.state.get("cum_funding_usd"), 0.0) + book.tick_funding_usd, 4),
            "cum_hlp_yield_usd": round(as_float(tick.state.get("cum_hlp_yield_usd"), 0.0) + book.tick_hlp_usd, 4),
            "cum_collateral_yield_usd": round(
                as_float(tick.state.get("cum_collateral_yield_usd"), 0.0) + book.tick_collateral_yield_usd, 4
            ),
            "cum_khype_borrow_cost_usd": round(
                as_float(tick.state.get("cum_khype_borrow_cost_usd"), 0.0) + book.tick_khype_borrow_cost_usd, 4
            ),
            "cum_basis_mtm_usd": round(as_float(tick.state.get("cum_basis_mtm_usd"), 0.0) + book.tick_basis_mtm_usd, 4),
            "cum_costs_usd": round(as_float(tick.state.get("cum_costs_usd"), 0.0) + book.tick_costs_usd, 4),
            "last_tick_ms": tick.prev_ms if (book.nav_guard_triggered or tick.exit_only) else tick.ts_ms,
            "last_risk_check_ms": (tick.prev_risk_ms if book.nav_guard_triggered else tick.ts_ms)
            if tick.exit_only
            else tick.prev_risk_ms,
            "last_hlp_accrual_ms": book.prev_hlp_ms if book.nav_guard_triggered else tick.ts_ms,
            "last_idle_accrual_ms": book.prev_idle_ms if book.nav_guard_triggered else tick.ts_ms,
            "last_clamped_ms": tick.ts_ms if book.nav_guard_triggered else 0,
            "nav_guard_pending_ms": nav.nav_guard_pending,
            "nav_guard_pending_ret_pct": nav.nav_guard_pending_ret,
            "observed_at_utc": tick.obs_utc,
            "positions": book.positions,
            "clean_streaks": budget.clean_streaks,
            "low_apr_streaks": book.low_apr_streaks,
            "ewma_exit_apr_by_symbol": book.ewma_exit_map,
            "ewma_entry_apr_by_symbol": book.ewma_entry_map,
            "ewma_24h_apr_by_symbol": book.ewma_24h_map,
            "funding_history_by_symbol": book.fh_state_map,
            "risk_telemetry": {
                "gross_leverage": gross_leverage,
                "leverage_30d_avg": lev_30d_avg,
                "leverage_30d_max": lev_30d_max,
                "active_assets": len(book.positions),
                "venues_count": 1,
                "net_delta_usd": net_delta_usd,
                "net_delta_pct": net_delta_pct,
                "min_perp_liq_distance_pct": round(min_liq_dist, 2),
                "venue_breakdown_usd": venue_breakdown,
                "asset_tier_breakdown_usd": tier_breakdown,
                "khype_cdp_debt_usd": round(khype_borrowed_total_usd, 2),
                "nav_guard_triggered": book.nav_guard_triggered,
                "nav_guard_reason": book.nav_guard_reason,
            },
        }
    )

    # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
    tick_row = {
        "tick_ms": tick.ts_ms,
        "observed_at_utc": tick.obs_utc,
        "equity_usd": final_equity,
        "share_price": share_price,
        "return_pct": ret_pct,
        "gross_leverage": gross_leverage,
        "net_delta_pct": net_delta_pct,
        "active_assets": len(book.positions),
        "hlp_reserve_usd": round(book.hlp_usd, 2),
        "swept_treasury_usd": round(nav.swept_usd, 2),
        "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
        "tick_funding_usd": round(book.tick_funding_usd, 4),
        "tick_hlp_usd": round(book.tick_hlp_usd, 4),
        "tick_idle_yield_usd": round(book.tick_idle_yield_usd, 4),
        "tick_basis_mtm_usd": round(book.tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(book.tick_costs_usd, 4),
        "nav_guard_triggered": book.nav_guard_triggered,
    }
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(tick.state, book.trade_rows, cfg=tick.cfg, ts_ms=tick.ts_ms, tick_rows=[tick_row])
    commit_paper_tick(tick.state_dir, tick.state, ticks=[tick_row], trades=book.trade_rows)

    return {
        "status": "ok",
        "state": tick.state,
        "scan": market.scan.to_dict(),
        "trades_this_tick": book.trade_rows,
    }
