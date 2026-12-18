"""Close one cross-DEX pair: exit execution (ALO / IOC), costs, trade row and timeline."""

from __future__ import annotations

from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.context import CrossDexTick
from hl_quant.apps.cross_dex.pricing import (
    _compute_one_leg_slip_bps,
    _other_supports_maker_alo,
    _split_raw_l2_book,
)
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import finalize_closed_position_timeline


def close_position(tick: CrossDexTick, close_coin: str, reason: str) -> bool:
    """Close ``close_coin``; False when a non-protective ALO exit is not post-only safe (pair kept)."""
    cfg = tick.cfg
    state = tick.state
    state_dir = tick.state_dir
    ts_ms = tick.ts_ms
    hl_q = tick.hl_q
    venue_quotes = tick.venue_quotes
    get_book = tick.get_book
    compute_passive_execution_quote = tick.compute_passive_execution_quote
    positions = tick.positions
    trade_rows = tick.trade_rows
    venue_relief_by_coin = tick.venue_relief_by_coin
    closed_this_tick = tick.closed_this_tick
    c_pos = positions[close_coin]
    c_dex = str(c_pos.get("other_dex") or "lighter")
    ch = hl_q.get(close_coin)
    c_oth = (venue_quotes.get(c_dex) or {}).get(close_coin)
    c_live_dir_apr = float(c_pos.get("live_spread_apr_pct", 0.0))
    notional = float(c_pos["leg_notional_usd"])
    hl_qty = float(c_pos.get("hl_qty") or 0.0)
    oth_qty = float(c_pos.get("other_qty") or 0.0)
    exit_notional = (
        0.5 * (hl_qty * ch.mark_px + oth_qty * c_oth.mark_px)
        if (ch and c_oth and hl_qty > 0 and oth_qty > 0)
        else notional
    )
    short_hl_exit = float(c_pos["hl_sign"]) > 0
    is_forced_liq = reason == "split_margin_leg_liquidation"
    r_low = str(reason or "").lower()
    is_protective_exit = (
        is_forced_liq
        or r_low.startswith("hard_")
        or r_low.startswith("emergency_")
        or r_low.startswith("sustained_neg_")
        or "liq" in r_low
        or "oracle_div" in r_low
        or "missing" in r_low
        or "basis" in r_low
        or "margin" in r_low
        or "stop" in r_low
    )
    use_alo_exit = bool(cfg.use_alo_maker_active and not is_forced_liq)
    l2_slip = 2.0
    raw_hl_book: Any = None
    raw_oth_book: Any = None
    if ch and c_oth:
        hl_book_sym = str(c_pos.get("raw_hl_symbol") or ch.raw_symbol)
        raw_hl_book = get_book("hyperliquid", hl_book_sym)
        raw_oth_book = get_book(c_dex, c_oth.raw_symbol)
        hb, ha = _split_raw_l2_book(raw_hl_book)
        ob, oa = _split_raw_l2_book(raw_oth_book)
        _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
            hb, ha, ob, oa, short_hl=short_hl_exit, clip_usd=exit_notional
        )
        l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)

    exit_tif = "Alo" if use_alo_exit else "Ioc"
    exit_hl_limit_px: float | None = None
    exit_other_limit_px: float | None = None
    exit_post_only_safe = False
    if use_alo_exit:
        hl_mid_exit = ch.mark_px if ch else float(c_pos.get("last_hl_px") or 0.0)
        hl_q_exit = compute_passive_execution_quote(
            close_coin,
            "buy" if float(c_pos["hl_sign"]) < 0 else "sell",
            l2_book=raw_hl_book,
            mid_px=hl_mid_exit if hl_mid_exit > 0.0 else None,
            notional_usd=exit_notional,
            max_inventory_usd=max(exit_notional, 10_000.0),
            maker_fee_bps=cfg.hl_maker_fee_bps,
            urgency=cfg.passive_urgency,
            horizon_sec=cfg.passive_horizon_sec,
            reduce_only=True,
            now_ms=ts_ms,
        )
        exit_hl_limit_px = hl_q_exit.limit_px
        exit_post_only_safe = bool(hl_q_exit.post_only_safe and hl_q_exit.halt_reason is None)
        other_alo_exit = bool(cfg.use_other_maker_alo and _other_supports_maker_alo(c_dex))
        if other_alo_exit:
            oth_mid_exit = c_oth.mark_px if c_oth else float(c_pos.get("last_other_px") or c_pos.get("last_lt_px") or 0.0)
            oth_q_exit = compute_passive_execution_quote(
                close_coin,
                "sell" if float(c_pos["hl_sign"]) < 0 else "buy",
                l2_book=raw_oth_book,
                mid_px=oth_mid_exit if oth_mid_exit > 0.0 else None,
                notional_usd=exit_notional,
                max_inventory_usd=max(exit_notional, 10_000.0),
                maker_fee_bps=cfg.other_fee_bps(c_dex, is_maker=True),
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=True,
                now_ms=ts_ms,
            )
            exit_other_limit_px = oth_q_exit.limit_px
            exit_post_only_safe = exit_post_only_safe and bool(
                oth_q_exit.post_only_safe and oth_q_exit.halt_reason is None
            )
            exec_slip = 0.0
        elif not _other_supports_maker_alo(c_dex):
            ob_ex, oa_ex = _split_raw_l2_book(raw_oth_book)
            rfq_exit_slip = _compute_one_leg_slip_bps(
                ob_ex,
                oa_ex,
                is_sell=(float(c_pos["hl_sign"]) < 0),
                clip_usd=exit_notional,
            )
            exec_slip = (
                rfq_exit_slip
                if rfq_exit_slip is not None
                else (opt_finite_float(c_pos.get("entry_exec_slip_bps")) or l2_slip)
            )
        else:
            exec_slip = 0.5 * l2_slip
        if not exit_post_only_safe:
            if not is_protective_exit:
                return False
            exit_tif = "Ioc"
            exit_hl_limit_px = None
            exit_other_limit_px = None
            exit_cost_bps = cfg.hl_fee_bps + cfg.other_fee_bps(c_dex, is_maker=False) + l2_slip
        else:
            exit_cost_bps = cfg.eff_hl_fee_bps + cfg.other_fee_bps(c_dex, is_maker=other_alo_exit) + exec_slip
    else:
        exit_hl_fee = cfg.hl_fee_bps if is_forced_liq else cfg.eff_hl_fee_bps
        exit_cost_bps = exit_hl_fee + cfg.other_fee_bps(c_dex, is_maker=False) + l2_slip
    exit_cost_usd = exit_notional * exit_cost_bps * 1e-4
    if reason == "split_margin_leg_liquidation":
        relief = float(venue_relief_by_coin.get(close_coin, 0.0) or 0.0)
        if relief > 0.0:
            tick.tick_basis_mtm_usd += relief
            c_pos["cum_basis_mtm_usd"] = round(float(c_pos.get("cum_basis_mtm_usd", 0.0)) + relief, 4)
    tick.tick_costs_usd += exit_cost_usd
    c_pos["cum_cost_usd"] = round(float(c_pos.get("cum_cost_usd", 0.0)) + exit_cost_usd, 4)
    final_net = round(c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"] - c_pos["cum_cost_usd"], 4)
    state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
    paid_back_ok = (c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"]) >= c_pos["cum_cost_usd"]
    if paid_back_ok:
        state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
    trade_rows.append(
        {
            "ts_ms": ts_ms,
            "action": "CLOSE",
            "coin": close_coin,
            "other_dex": c_dex,
            "entry_type": str(c_pos.get("entry_type", "carry_persistent")),
            "exit_reason": reason or "apr_decay",
            "reason": reason or "apr_decay",
            "execution_tif": exit_tif,
            "limit_px": exit_hl_limit_px,
            "exit_hl_limit_px": exit_hl_limit_px,
            "exit_other_limit_px": exit_other_limit_px,
            "post_only_safe": exit_post_only_safe,
            "direction": c_pos["direction"],
            "short_hl": bool(as_float(c_pos.get("hl_sign"), -1.0) < 0.0),
            "leg_notional_usd": notional,
            "spread_apr_pct": c_live_dir_apr,
            "l2_slip_bps": round(l2_slip, 2),
            "cost_usd": round(exit_cost_usd, 4),
            "round_trip_cost_usd": round(c_pos["cum_cost_usd"], 4),
            "hours_held": c_pos["hours_held"],
            "final_net_pnl_usd": final_net,
            "funding_pnl_usd": round(float(c_pos.get("cum_funding_usd", 0.0)), 4),
            "basis_pnl_usd": round(float(c_pos.get("cum_basis_mtm_usd", 0.0)), 4),
            "entry_spread_apr_pct": float(c_pos.get("entry_spread_apr_pct", 0.0)),
            "mae_bps": c_pos.get("mae_bps"),
            "mfe_bps": c_pos.get("mfe_bps"),
            "paid_back": paid_back_ok,
        }
    )
    finalize_closed_position_timeline(
        state_dir,
        strategy_id="cross_dex_paper",
        pair=f"{close_coin}@{c_dex}" if c_dex else close_coin,
        pos=c_pos,
        ts_ms=ts_ms,
        exit_reason=reason or "apr_decay",
        spot_1h_apr=c_live_dir_apr,
        ewma_24h_apr=opt_finite_float(c_pos.get("ewma_spread_apr_pct")),
        cum_funding_usd=float(c_pos.get("cum_funding_usd", 0.0)),
        cum_fees_usd=float(c_pos.get("cum_cost_usd", 0.0)),
        net_pnl_usd=final_net,
    )
    positions.pop(close_coin, None)
    closed_this_tick.add(close_coin)
    return True
