from __future__ import annotations

from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.depth import DepthQuote
from hl_quant.apps.cex_dex.eligibility import SpreadSignal
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.pricing import PairQuote
from hl_quant.apps.cex_dex.rotation import EntryEconomics
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import as_float
from hl_quant.persistence_clock import streak_count


def open_pair(
    *,
    r: dict[str, Any],
    tick: PairTick,
    market: PairMarket,
    book: PairBook,
    history: SpreadHistory,
    budget: EntryBudget,
    signal: SpreadSignal,
    depth: DepthQuote,
    quote: PairQuote,
    economics: EntryEconomics,
) -> None:
    assert depth.l2_slip is not None  # quote_entry rejects missing depth before any rotation.
    entry_cost = economics.projected_cost
    book.tick_costs_usd += entry_cost
    book.free_cash = round(book.free_cash - quote.pair_margin - entry_cost, 4)
    budget.per_cex_locked[signal.venue] = budget.per_cex_locked.get(signal.venue, 0.0) + quote.leg_margin
    signal_source = (
        "spot_1h_funding"
        if (signal.fast_track_ok or not tick.cfg.use_ewma_entry_gate or signal.s_key not in history.warmed_ewma_keys)
        else "ewma_24h_funding"
    )
    book.positions[signal.coin] = {
        "coin": signal.coin,
        "cex_venue": signal.venue,
        "cex_raw_symbol": r["cex_raw_symbol"],
        "direction": r["direction"],
        "short_hl": bool(r["short_hl"]),
        "entry_mode": "soft_persistence_starter" if signal.soft_persistence_starter_used else "standard",
        "slot_scale": round(signal.cand_soft_persist_scale, 4) if signal.soft_persistence_starter_used else 1.0,
        "hl_sign": r["hl_sign"],
        "execution_tif": quote.entry_tif,
        "limit_px": quote.entry_hl_limit_px if quote.entry_hl_limit_px is not None else quote.entry_cex_limit_px,
        "entry_hl_limit_px": quote.entry_hl_limit_px,
        "entry_cex_limit_px": quote.entry_cex_limit_px,
        "post_only_safe": quote.entry_alo_post_only_safe,
        "entry_alo_fill_prob": quote.entry_alo_fill_prob,
        "leg_notional_usd": depth.eff_clip_usd,
        "hl_notional_usd": depth.eff_clip_usd,
        "cex_notional_usd": depth.eff_clip_usd,
        "hl_margin_usd": round(quote.leg_margin, 4),
        "cex_margin_usd": round(quote.leg_margin, 4),
        "margin_locked_usd": round(quote.pair_margin, 4),
        "per_leg_leverage": tick.cfg.per_leg_leverage,
        "last_hl_px": r["hl_mark_px"],
        "last_cex_px": r["cex_mark_px"],
        "cex_px_currency": "usdc",
        "entry_spread_apr_pct": r["spread_apr_pct"],
        "live_spread_apr_pct": r["spread_apr_pct"],
        "ewma_24h_apr_at_entry": round(float(signal.ewma_apr), 4),
        "ewma_spread_apr_pct": round(float(signal.ewma_apr), 4),
        "signal_source": signal_source,
        "entry_l2_slip_bps": round(depth.l2_slip, 2),
        "entry_exec_slip_bps": round(quote.exec_slip_bps, 4),
        "concave_slice_count": int(depth.concave_slice_count),
        "concave_child_clip_usd": round(depth.concave_child_clip_usd, 2),
        "concave_exec_sec": round(depth.concave_exec_sec, 1),
        "entry_one_way_fee_bps": round(economics.eff_one_way_fee_bps, 4),
        "maker_first_leg": depth.maker_first_leg,
        "entry_exec_basis_bps": round(depth.exec_basis or 0.0, 2),
        "entry_hl_mark_px": r["hl_mark_px"],
        "entry_cex_mark_px": r["cex_mark_px"],
        "entry_signed_spread_bps": (
            round(as_float(r["hl_sign"], -1.0) * (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4, 4)
            if r["cex_mark_px"] > 0.0
            else 0.0
        ),
        "entry_breakeven_hours": round(economics.est_payback_h, 1),
        "entry_expected_half_life_hours": round(economics.expected_hl_h, 2),
        "entry_hl_to_breakeven_ratio": round(economics.hl_to_be_ratio, 3),
        "interval_mismatch_aligned": bool(signal.calendar_squeeze_used),
        "basis_stop_guard_bps": (
            max(
                float(tick.cfg.squeeze_basis_stop_guard_bps),
                float(tick.cfg.soft_persistence_basis_stop_guard_bps),
            )
            if (
                signal.calendar_squeeze_used
                and signal.soft_persistence_starter_used
                and float(tick.cfg.soft_persistence_basis_stop_guard_bps) < 0.0
            )
            else (
                float(tick.cfg.squeeze_basis_stop_guard_bps)
                if signal.calendar_squeeze_used
                else (
                    float(tick.cfg.soft_persistence_basis_stop_guard_bps)
                    if (
                        signal.soft_persistence_starter_used
                        and float(tick.cfg.soft_persistence_basis_stop_guard_bps) < 0.0
                    )
                    else None
                )
            )
        ),
        "cex_funding_interval_hours": round(float(signal.cex_interval_h_cand), 2),
        "cex_next_funding_ms": int(signal.next_cex_ms_cand),
        "discrete_settlement_accrual": bool(tick.cfg.use_discrete_settlement_accrual),
        "last_hl_funding_rate_h": as_float(
            getattr(signal.hl_cand_q, "funding_rate_h", None),
            as_float(r.get("hl_apr_pct")) / (cds.HOURS_PER_YEAR * 100.0),
        ),
        "last_cex_funding_rate_h": as_float(
            getattr((market.cex_maps.get(signal.venue) or {}).get(signal.coin), "funding_rate_h", None),
            as_float(r.get("cex_apr_pct")) / (cds.HOURS_PER_YEAR * 100.0),
        ),
        "cum_cost_usd": round(entry_cost, 4),
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": round(-entry_cost, 4),
        "hours_held": 0.0,
        "opened_ms": tick.ts_ms,
        "last_accrual_ms": tick.ts_ms,
        "opened_at_utc": tick.obs_utc,
    }
    history.opened_coins_this_tick.append(signal.coin)
    book.trade_rows.append(
        {
            "tick_ms": tick.ts_ms,
            "observed_at_utc": tick.obs_utc,
            "action": "OPEN",
            "coin": signal.coin,
            "cex_venue": signal.venue,
            "direction": r["direction"],
            "short_hl": bool(r["short_hl"]),
            "entry_mode": "soft_persistence_starter" if signal.soft_persistence_starter_used else "standard",
            "slot_scale": round(signal.cand_soft_persist_scale, 4) if signal.soft_persistence_starter_used else 1.0,
            "execution_tif": quote.entry_tif,
            "limit_px": quote.entry_hl_limit_px if quote.entry_hl_limit_px is not None else quote.entry_cex_limit_px,
            "entry_hl_limit_px": quote.entry_hl_limit_px,
            "entry_cex_limit_px": quote.entry_cex_limit_px,
            "post_only_safe": quote.entry_alo_post_only_safe,
            "notional_usd": depth.eff_clip_usd,
            "ewma_24h_apr_at_entry": round(float(signal.ewma_apr), 4),
            "signal_source": signal_source,
            "cost_usd": round(entry_cost, 4),
            "final_net_pnl_usd": round(-entry_cost, 4),
            "paid_back": False,
            "reason": f"streak={streak_count(book.spread_streaks[signal.s_key])}",
        }
    )
