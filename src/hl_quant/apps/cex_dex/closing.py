from __future__ import annotations

from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cex_dex.context import PairMarket, PairTick
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import as_float
from hl_quant.hl_telemetry_diagnostics import finalize_closed_position_timeline
from hl_quant.portfolio.accounting import PositionClose, cost_from_bps


def _settle_close(
    *,
    exit_post_only_safe: bool,
    leg_ntl: float,
    exit_cost: float,
    c_pos: dict[str, Any],
    close_coin: str,
    reason: str,
    cv: str,
    exit_tif: str,
    exit_hl_limit_px: float | None,
    exit_cex_limit_px: float | None,
    tick: PairTick,
    book: PairBook,
) -> None:
    book.tick_costs_usd += exit_cost
    released = as_float(c_pos.get("margin_locked_usd")) - exit_cost
    book.free_cash = round(book.free_cash + released, 4)
    entry_cost_acc = as_float(c_pos.get("cum_cost_usd"))
    result = PositionClose.settle(
        funding=as_float(c_pos.get("cum_funding_usd")),
        mark=as_float(c_pos.get("cum_basis_mtm_usd")),
        accrued_cost=entry_cost_acc,
        exit_cost=exit_cost,
    )
    tot_cost = result.round_trip_cost
    paid_back = result.paid_back
    venue_trim = reason == "cex_venue_cap_rebalance"
    if venue_trim:
        c_pos["cum_cost_usd"] = round(tot_cost, 4)
    tick.state["closed_pairs_count"] = int(tick.state.get("closed_pairs_count", 0)) + 1
    if paid_back:
        tick.state["payback_achieved_count"] = int(tick.state.get("payback_achieved_count", 0)) + 1
    close_short_hl = (
        bool(c_pos["short_hl"])
        if isinstance(c_pos.get("short_hl"), bool)
        else (as_float(c_pos.get("hl_sign"), -1.0) < 0.0)
    )
    close_direction = str(c_pos.get("direction") or "").strip() or (
        "short_hl_long_cex" if close_short_hl else "long_hl_short_cex"
    )
    book.trade_rows.append(
        {
            "tick_ms": tick.ts_ms,
            "observed_at_utc": tick.obs_utc,
            "action": "CLOSE",
            "coin": close_coin,
            "cex_venue": cv,
            **({} if venue_trim else {"direction": close_direction, "short_hl": close_short_hl}),
            "execution_tif": exit_tif,
            "limit_px": exit_hl_limit_px if exit_hl_limit_px is not None else exit_cex_limit_px,
            "exit_hl_limit_px": exit_hl_limit_px,
            "exit_cex_limit_px": exit_cex_limit_px,
            "post_only_safe": exit_post_only_safe,
            "notional_usd": round(leg_ntl, 2),
            "cost_usd": round(exit_cost, 4),
            **({"entry_fee_usd": round(entry_cost_acc, 4), "exit_fee_usd": round(exit_cost, 4)} if venue_trim else {}),
            "round_trip_cost_usd": round(tot_cost, 4),
            "hours_held": round(as_float(c_pos.get("hours_held")), 2),
            "final_net_pnl_usd": round(result.net, 4),
            "funding_pnl_usd": round(as_float(c_pos.get("cum_funding_usd")), 4),
            "basis_pnl_usd": round(as_float(c_pos.get("cum_basis_mtm_usd")), 4),
            "entry_spread_apr_pct": as_float(c_pos.get("entry_spread_apr_pct")),
            "ewma_24h_apr_at_entry": as_float(c_pos.get("ewma_24h_apr_at_entry")),
            "signal_source": str(
                c_pos.get("signal_source")
                or ("ewma_24h_funding" if as_float(c_pos.get("ewma_24h_apr_at_entry")) != 0.0 else "spot_1h_funding")
            ),
            "spread_apr_pct": as_float(c_pos.get("live_spread_apr_pct")),
            "mae_bps": c_pos.get("mae_bps"),
            "mfe_bps": c_pos.get("mfe_bps"),
            "paid_back": paid_back,
            "reason": reason,
        }
    )
    finalize_closed_position_timeline(
        tick.state_dir,
        strategy_id="cex_dex_paper",
        pair=f"{close_coin}@{cv}" if cv else close_coin,
        pos=c_pos,
        ts_ms=tick.ts_ms,
        exit_reason=reason or "apr_decay",
        spot_1h_apr=as_float(c_pos.get("live_spread_apr_pct")),
        ewma_24h_apr=as_float(c_pos.get("ewma_spread_apr_pct"))
        if c_pos.get("ewma_spread_apr_pct") is not None
        else None,
        cum_funding_usd=as_float(c_pos.get("cum_funding_usd")),
        cum_fees_usd=tot_cost,
        net_pnl_usd=round(result.net, 4),
    )
    del book.positions[close_coin]
    book.closed_this_tick.add(close_coin)


def close_pair(*, close_coin: str, reason: str, tick: PairTick, market: PairMarket, book: PairBook) -> bool:
    c_pos = book.positions[close_coin]
    cv = str(c_pos.get("cex_venue") or "")
    leg_ntl = 0.5 * (as_float(c_pos.get("hl_notional_usd")) + as_float(c_pos.get("cex_notional_usd")))
    is_forced_liq = reason == "split_margin_leg_liquidation"
    r_low = str(reason or "").lower()
    is_protective_exit = (
        is_forced_liq
        or r_low.startswith("hard_")
        or r_low.startswith("emergency_")
        or "liq" in r_low
        or "oracle_div" in r_low
        or "missing" in r_low
        or "basis" in r_low
        or "margin" in r_low
        or "stop" in r_low
    )
    use_alo_exit = bool(tick.cfg.use_alo_maker_active and not is_forced_liq)
    exit_tif = "Alo" if use_alo_exit else "Ioc"
    exit_hl_limit_px: float | None = None
    exit_cex_limit_px: float | None = None
    exit_post_only_safe = False
    if use_alo_exit:
        safe_flags: list[bool] = []
        if tick.cfg.hl_alo_active:
            hl_q_exit_mkt = market.hl_map.get(close_coin)
            raw_hl_book_e: Any = None
            try:
                raw_hl_book_e = market.get_book("hyperliquid", close_coin)
            except Exception:
                raw_hl_book_e = None
            hl_mid_e = hl_q_exit_mkt.mark_px if hl_q_exit_mkt else as_float(c_pos.get("last_hl_px"))
            has_nonempty_hl_book = (
                raw_hl_book_e is not None and raw_hl_book_e != ([], []) and raw_hl_book_e != (None, None)
            )
            if has_nonempty_hl_book or hl_mid_e > 0.0:
                try:
                    hl_q_exit = market.compute_passive_execution_quote(
                        close_coin,
                        "buy" if as_float(c_pos.get("hl_sign"), -1.0) < 0 else "sell",
                        l2_book=raw_hl_book_e,
                        mid_px=hl_mid_e if hl_mid_e > 0.0 else None,
                        notional_usd=leg_ntl,
                        max_inventory_usd=max(leg_ntl, 10_000.0),
                        maker_fee_bps=tick.cfg.hl_maker_fee_bps,
                        urgency=tick.cfg.passive_urgency,
                        horizon_sec=tick.cfg.passive_horizon_sec,
                        reduce_only=True,
                        now_ms=tick.ts_ms,
                    )
                    exit_hl_limit_px = hl_q_exit.limit_px
                    safe_flags.append(bool(hl_q_exit.post_only_safe and hl_q_exit.halt_reason is None))
                except ValueError:
                    safe_flags.append(False)
        if tick.cfg.cex_alo_active:
            cex_q_exit_mkt = (market.cex_maps.get(cv) or {}).get(close_coin)
            raw_cex_book_e: Any = None
            cex_raw_sym = str(c_pos.get("cex_raw_symbol") or close_coin)
            try:
                raw_cex_book_e = market.get_book(cv, cex_raw_sym, close_coin)
            except Exception:
                raw_cex_book_e = None
            cex_mid_e = (
                market.normalize_price(cv, cex_q_exit_mkt.mark_px)
                if cex_q_exit_mkt
                else (
                    as_float(c_pos.get("last_cex_px"))
                    if str(c_pos.get("cex_px_currency") or "").strip().lower() == "usdc"
                    else market.normalize_price(cv, as_float(c_pos.get("last_cex_px")))
                )
            )
            if isinstance(raw_cex_book_e, (tuple, list)) and len(raw_cex_book_e) == 2:
                raw_cex_book_e = market.normalize_book(cv, raw_cex_book_e[0], raw_cex_book_e[1])
            has_nonempty_cex_book = (
                raw_cex_book_e is not None and raw_cex_book_e != ([], []) and raw_cex_book_e != (None, None)
            )
            if has_nonempty_cex_book or cex_mid_e > 0.0:
                try:
                    cex_q_exit = market.compute_passive_execution_quote(
                        close_coin,
                        "sell" if as_float(c_pos.get("hl_sign"), -1.0) < 0 else "buy",
                        l2_book=raw_cex_book_e,
                        mid_px=cex_mid_e if cex_mid_e > 0.0 else None,
                        notional_usd=leg_ntl,
                        max_inventory_usd=max(leg_ntl, 10_000.0),
                        maker_fee_bps=tick.cfg.cex_maker_fee_bps_for(cv),
                        urgency=tick.cfg.passive_urgency,
                        horizon_sec=tick.cfg.passive_horizon_sec,
                        reduce_only=True,
                        now_ms=tick.ts_ms,
                    )
                    exit_cex_limit_px = cex_q_exit.limit_px
                    safe_flags.append(bool(cex_q_exit.post_only_safe and cex_q_exit.halt_reason is None))
                except ValueError:
                    safe_flags.append(False)
        exit_post_only_safe = bool(safe_flags) and all(safe_flags)
        if not exit_post_only_safe:
            if not is_protective_exit:
                return False
            exit_tif = "Ioc"
            exit_hl_limit_px = None
            exit_cex_limit_px = None
            exit_fee_bps = tick.cfg.hl_taker_fee_bps + tick.cfg.cex_taker_fee_bps_for(cv) + tick.cfg.rebalance_drag_bps
            exit_cost = cost_from_bps(leg_ntl, (exit_fee_bps + 2.0))
        else:
            exit_cost = cost_from_bps(leg_ntl, tick.cfg.normal_exit_bps_for(cv))
    elif is_forced_liq:
        exit_fee_bps = tick.cfg.hl_taker_fee_bps + tick.cfg.cex_taker_fee_bps_for(cv) + tick.cfg.rebalance_drag_bps
        exit_cost = cost_from_bps(leg_ntl, exit_fee_bps + 2.0)
    else:
        exit_cost = cost_from_bps(leg_ntl, tick.cfg.normal_exit_bps_for(cv))
    if reason == "split_margin_leg_liquidation":
        hl_def = max(0.0, -as_float(c_pos.get("hl_margin_usd")))
        cex_margin = as_float(c_pos.get("cex_margin_usd"))
        cex_mmr = as_float(c_pos.get("cex_mmr")) or lc.FALLBACK_LEG_MMR
        cex_leg_liquidated = cex_margin <= as_float(c_pos.get("cex_notional_usd")) * cex_mmr
        # A negative margin is the venue's loss. What is left above zero is the venue's too: a centralized exchange
        # takes the position over at its bankruptcy price and puts the rest of the margin into its insurance fund.
        relief = hl_def - (cex_margin if cex_leg_liquidated else 0.0)
        if relief != 0.0:
            book.tick_basis_mtm_usd += relief
            c_pos["cum_basis_mtm_usd"] = round(as_float(c_pos.get("cum_basis_mtm_usd")) + relief, 4)
            c_pos["hl_margin_usd"] = round(max(0.0, as_float(c_pos.get("hl_margin_usd"))), 4)
            c_pos["cex_margin_usd"] = 0.0 if cex_leg_liquidated else cex_margin
            c_pos["margin_locked_usd"] = round(c_pos["hl_margin_usd"] + c_pos["cex_margin_usd"], 4)
    _settle_close(
        tick=tick,
        book=book,
        close_coin=close_coin,
        reason=reason,
        c_pos=c_pos,
        cv=cv,
        leg_ntl=leg_ntl,
        exit_cost=exit_cost,
        exit_tif=exit_tif,
        exit_hl_limit_px=exit_hl_limit_px,
        exit_cex_limit_px=exit_cex_limit_px,
        exit_post_only_safe=exit_post_only_safe,
    )
    return True


def enforce_venue_limits(*, tick: PairTick, market: PairMarket, book: PairBook) -> None:
    if book.nav_guard_triggered:
        return
    # 3b. Dynamic post-MTM <= max_single_cex_venue_share rebalance
    all_tracked_venues = tuple(
        dict.fromkeys(
            (
                *market.active_cex_venues,
                *(str(p.get("cex_venue") or "").strip().lower() for p in book.positions.values() if p.get("cex_venue")),
            )
        )
    )
    while True:
        cur_eq_cap = book.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in book.positions.values())
        breached_venue = ""
        for v_chk in all_tracked_venues:
            cap_limit_v = cur_eq_cap * tick.cfg.max_venue_share_for(v_chk)
            v_locked = sum(
                as_float(p.get("cex_margin_usd"))
                for p in book.positions.values()
                if str(p.get("cex_venue") or "") == v_chk
            )
            if v_locked > cap_limit_v * 1.02 + 1e-6:
                breached_venue = v_chk
                break
        if not breached_venue:
            break
        v_cands = [
            (c_name, p_obj)
            for c_name, p_obj in book.positions.items()
            if str(p_obj.get("cex_venue") or "") == breached_venue
        ]
        if not v_cands:
            break
        trim_coin, trim_pos = min(
            v_cands,
            key=lambda item: (as_float(item[1].get("live_spread_apr_pct")), item[0]),
        )
        leg_ntl = 0.5 * (as_float(trim_pos.get("hl_notional_usd")) + as_float(trim_pos.get("cex_notional_usd")))
        exit_fee_bps = (
            tick.cfg.hl_taker_fee_bps + tick.cfg.cex_taker_fee_bps_for(breached_venue) + tick.cfg.rebalance_drag_bps
        )
        exit_cost = cost_from_bps(leg_ntl, (exit_fee_bps + 2.0))
        _settle_close(
            tick=tick,
            book=book,
            close_coin=trim_coin,
            reason="cex_venue_cap_rebalance",
            c_pos=trim_pos,
            cv=breached_venue,
            leg_ntl=leg_ntl,
            exit_cost=exit_cost,
            exit_tif="Ioc",
            exit_hl_limit_px=None,
            exit_cex_limit_px=None,
            exit_post_only_safe=False,
        )
