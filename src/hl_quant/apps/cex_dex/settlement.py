from __future__ import annotations

import math
from typing import Any

from hl_quant.alpha.carry.cex_dex.models import VENUE_DISPLAY
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.state import _compute_30d_leverage_stats
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.portfolio.reserve_sweep import apply_idle_cash_reserve_sweep_to_state
from hl_quant.storage.paper_ledger import commit_paper_tick


def settle_tick(
    *, candidates: list[dict[str, Any]], tick: PairTick, market: PairMarket, book: PairBook, history: SpreadHistory
) -> dict[str, Any]:
    # 5. Final equity & venue breakdown
    locked_total = sum(as_float(p.get("margin_locked_usd")) for p in book.positions.values())
    raw_final_eq = book.free_cash + locked_total
    final_equity = round(raw_final_eq, 4) if math.isfinite(raw_final_eq) else round(book.prev_equity, 4)
    gross_ntl = sum(
        as_float(p.get("hl_notional_usd")) + as_float(p.get("cex_notional_usd")) for p in book.positions.values()
    )
    gross_lev = round(gross_ntl / max(final_equity, 1.0), 3)
    lev_30d_avg, lev_30d_max = _compute_30d_leverage_stats(tick.ticks_path, gross_lev, tick.ts_ms)
    start_cap = float(tick.state.get("starting_capital_usd", tick.cfg.starting_capital_usd))
    ret_pct = round((final_equity / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0

    tick.state.update(
        {
            "equity_usd": final_equity,
            "share_price": round(final_equity / start_cap, 6) if start_cap > 0 else 1.0,
            "return_pct": ret_pct,
            "cum_funding_usd": round(as_float(tick.state.get("cum_funding_usd")) + book.tick_funding_usd, 4),
            "cum_basis_mtm_usd": round(as_float(tick.state.get("cum_basis_mtm_usd")) + book.tick_basis_mtm_usd, 4),
            "cum_costs_usd": round(as_float(tick.state.get("cum_costs_usd")) + book.tick_costs_usd, 4),
            "last_tick_ms": tick.prev_ms if (book.nav_guard_triggered or tick.exit_only) else tick.ts_ms,
            "last_risk_check_ms": (tick.prev_risk_ms if book.nav_guard_triggered else tick.ts_ms)
            if tick.exit_only
            else tick.prev_risk_ms,
            "last_clamped_ms": tick.ts_ms if book.nav_guard_triggered else 0,
            "observed_at_utc": tick.obs_utc,
            "positions": book.positions,
            "spread_streaks": book.spread_streaks,
            "ewma_apr_by_key": history.ewma_apr_by_key,
            "spread_history_by_key": history.spread_hist_by_key,
            "nav_guard_triggered": book.nav_guard_triggered,
            "nav_guard_reason": book.nav_guard_reason,
            "nav_guard_pending_ms": book.nav_guard_pending if book.nav_guard_triggered else None,
            "nav_guard_pending_ret_pct": book.nav_guard_pending_ret if book.nav_guard_triggered else None,
            "usdt_usdc_fx_rate": round(market.fx_quote.usdt_per_usdc, 6),
            "fx_peg_deviation_bps": round(market.fx_quote.peg_deviation_bps, 4),
            "usdt_usdc_fx_is_fallback": bool(market.fx_quote.is_fallback),
        }
    )
    post_sweep_out = apply_idle_cash_reserve_sweep_to_state(
        tick.state,
        now_ms=tick.ts_ms,
        locked_capital_usd=locked_total,
        equity_usd=final_equity,
        reserve_apr_pct=book.eff_idle_apr_pct,
        tick_reserve_yield_usd=book.tick_idle_yield_usd,
        has_open_positions=bool(book.positions),
        margin_buffer_share=tick.cfg.min_cash_buffer_share,
        prev_swept_usd=book.prev_swept,
        prev_last_idle_ms=book.last_idle_ms,
        signal_triggered=bool(history.opened_coins_this_tick),
        nav_guard_triggered=book.nav_guard_triggered,
        enabled=True,
    )

    venue_breakdown: dict[str, float] = {}
    hl_margin_sum = sum(as_float(p.get("hl_margin_usd")) for p in book.positions.values())
    if hl_margin_sum > 0:
        venue_breakdown["Hyperliquid"] = round(hl_margin_sum, 2)
    breakdown_venues = tuple(
        dict.fromkeys(
            (
                *market.active_cex_venues,
                *(str(p.get("cex_venue") or "").strip().lower() for p in book.positions.values() if p.get("cex_venue")),
            )
        )
    )
    for v in breakdown_venues:
        vm = sum(
            as_float(p.get("cex_margin_usd"))
            for p in book.positions.values()
            if str(p.get("cex_venue") or "").lower() == v
        )
        if vm > 0:
            venue_breakdown[VENUE_DISPLAY.get(v, v.upper())] = round(vm, 2)
    if post_sweep_out["free_cash_usd"] > 0:
        venue_breakdown["Cash / USDC"] = round(post_sweep_out["free_cash_usd"], 2)
    if post_sweep_out["swept_treasury_usd"] > 0:
        venue_breakdown["HyperEVM Lending (Morpho/Felix)"] = round(post_sweep_out["swept_treasury_usd"], 2)

    tick.state["risk_telemetry"] = {
        "gross_leverage": gross_lev,
        "leverage_30d_avg": lev_30d_avg,
        "leverage_30d_max": lev_30d_max,
        "active_pairs": len(book.positions),
        "venue_breakdown_usd": venue_breakdown,
        "nav_guard_triggered": book.nav_guard_triggered,
        "usdt_usdc_fx_rate": round(market.fx_quote.usdt_per_usdc, 6),
        "fx_peg_deviation_bps": round(market.fx_quote.peg_deviation_bps, 4),
    }

    tick_row = {
        "tick_ms": tick.ts_ms,
        "observed_at_utc": tick.obs_utc,
        "equity_usd": final_equity,
        "return_pct": ret_pct,
        "gross_leverage": gross_lev,
        "gross_notional_usd": round(gross_ntl, 2),
        "active_pairs": len(book.positions),
        "idle_cash_usd": tick.state["idle_cash_usd"],
        "swept_treasury_usd": tick.state["swept_treasury_usd"],
        "tick_funding_usd": round(book.tick_funding_usd, 4),
        "tick_basis_mtm_usd": round(book.tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(book.tick_costs_usd, 4),
        "tick_reserve_yield_usd": round(book.tick_idle_yield_usd, 4),
        "tick_idle_yield_usd": round(book.tick_idle_yield_usd, 4),
        "nav_guard_triggered": book.nav_guard_triggered,
        "usdt_usdc_fx_rate": round(market.fx_quote.usdt_per_usdc, 6),
        "fx_peg_deviation_bps": round(market.fx_quote.peg_deviation_bps, 4),
    }
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    # Leave historical config epochs intact when replaying without the new entry gates.
    epoch_cfg = tick.cfg.to_dict()
    if not tick.cfg.max_venue_notional_to_equity:
        epoch_cfg.pop("max_venue_notional_to_equity")
    if tick.cfg.stress_round_trip_mult == 1.0:
        epoch_cfg.pop("stress_round_trip_mult")
    stamp_strategy_tick_artifacts(tick.state, book.trade_rows, cfg=epoch_cfg, ts_ms=tick.ts_ms, tick_rows=[tick_row])
    all_spread_rates = [
        {
            "coin": r["coin"],
            "cex_venue": r["cex_venue"],
            "short_hl": bool(r["short_hl"]),
            "hl_apr_pct": r["hl_apr_pct"],
            "cex_apr_pct": r["cex_apr_pct"],
            "spread_apr_pct": r["spread_apr_pct"],
        }
        for r in candidates[40:]
    ]
    write_json_atomic(
        tick.snap_path,
        {
            "observed_at_ms": tick.ts_ms,
            "observed_at_utc": tick.obs_utc,
            "usdt_usdc_fx_rate": round(market.fx_quote.usdt_per_usdc, 6),
            "fx_peg_deviation_bps": round(market.fx_quote.peg_deviation_bps, 4),
            "usdt_usdc_fx_is_fallback": bool(market.fx_quote.is_fallback),
            "usdt_usdc_fx_sources": dict(market.fx_quote.sources),
            "candidates": candidates[:40],
            "all_spread_rates": all_spread_rates,
        },
    )
    commit_paper_tick(tick.state_dir, tick.state, ticks=[tick_row], trades=book.trade_rows)
    return {"status": "ok", "state": tick.state, "trades_this_tick": book.trade_rows}
