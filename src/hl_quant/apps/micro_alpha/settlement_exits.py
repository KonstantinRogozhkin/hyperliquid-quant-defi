"""Exits of the ``:00`` settlement trades: timing, dynamic stop, realized PnL and booking."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from hl_quant.apps.micro_alpha.accounting import _int_safe
from hl_quant.apps.micro_alpha.context import Flow, MicroAlphaTick, SettlementExit
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import finalize_closed_position_timeline


def time_exit(tk: MicroAlphaTick, cand: SettlementExit, coin: str, spos: dict[str, Any]) -> Flow:
    """How long the trade is held, whether it crossed ``:00`` and whether it timed out."""
    eff_max_hold_min = tk.eff_max_hold_min
    eff_post_hour_max_min = tk.eff_post_hour_max_min
    min_post_close_min = tk.min_post_close_min
    ts_ms = tk.ts_ms
    cand.opened_snap = max(0, _int_safe(spos.get("opened_snap_ms"), 0))
    cand.opened_ms = max(0, _int_safe(spos.get("opened_ms"), 0))
    cand.exit_horizon_min = max(1, _int_safe(spos.get("exit_horizon_min"), 5))
    cand.elapsed_min = ((ts_ms - cand.opened_ms) / 60_000.0) if cand.opened_ms > 0 else float(cand.exit_horizon_min)
    cand.crossed_settlement = (ts_ms // 3_600_000) > (cand.opened_ms // 3_600_000) if cand.opened_ms > 0 else True
    s_hour_ms_chk = max(0, _int_safe(spos.get("settlement_hour_ms"), 0))
    if cand.crossed_settlement:
        if s_hour_ms_chk > cand.opened_ms and s_hour_ms_chk > 0:
            target_settle_ms = s_hour_ms_chk
        elif cand.opened_ms > 0:
            target_settle_ms = ((cand.opened_ms // 3_600_000) + 1) * 3_600_000
        elif s_hour_ms_chk > 0:
            target_settle_ms = s_hour_ms_chk
        else:
            target_settle_ms = (ts_ms // 3_600_000) * 3_600_000
        cand.min_after_hour = max(0.0, (ts_ms - target_settle_ms) / 60_000.0)
    else:
        cand.min_after_hour = 0.0
    cand.post_hour_expired = (
        eff_post_hour_max_min > 0.0
        and cand.crossed_settlement
        and cand.min_after_hour >= min_post_close_min
    )
    cand.timed_out = (
        (eff_max_hold_min > 0.0 and cand.elapsed_min >= eff_max_hold_min)
        or (
            eff_post_hour_max_min > 0.0
            and cand.crossed_settlement
            and cand.min_after_hour >= eff_post_hour_max_min
        )
    )
    return Flow.NEXT


def check_stop_loss(tk: MicroAlphaTick, cand: SettlementExit, coin: str, spos: dict[str, Any]) -> Flow:
    """Dynamic stop-loss on the net result of price, hedge, funding and fees."""
    cfg = tk.cfg
    eff_settlement_maker_one_way_bps = tk.eff_settlement_maker_one_way_bps
    fresh_snapshot = tk.fresh_snapshot
    has_live_marks = tk.has_live_marks
    live_mark_coins = tk.live_mark_coins
    mark_by_coin = tk.mark_by_coin
    settled_funding_map = tk.settled_funding_map
    snap_funding_bps_by_coin = tk.snap_funding_bps_by_coin
    snap_obs_ms = tk.snap_obs_ms
    ts_ms = tk.ts_ms
    # Never soft-close a pre-settlement position before it crosses the :00:00 funding boundary,
    # and when an explicit post-:00 close floor (e.g. 10m) is configured, hold through the
    # target window unless the hard timeout or dynamic stop-loss has fired.
    cand.live_exit_px = mark_by_coin.get(coin)
    cand.stop_loss_triggered = False
    cand.stop_loss_detail = ""
    fresh_stop_obs = (
        (snap_obs_ms > cand.opened_snap and cand.opened_snap > 0)
        or (fresh_snapshot and ts_ms > cand.opened_ms)
        or (has_live_marks and ts_ms > cand.opened_ms and coin in live_mark_coins)
    )
    if fresh_stop_obs and cand.live_exit_px is not None and cand.live_exit_px > 0.0:
        sl_entry_px = as_float(spos.get("entry_mark_px"))
        sl_ntl = as_float(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
        if sl_entry_px > 0.0 and sl_ntl > 0.0:
            sl_side_sgn = -1.0 if str(spos.get("side") or "short") == "short" else 1.0
            sl_price_pnl = sl_side_sgn * (sl_ntl / sl_entry_px) * (cand.live_exit_px - sl_entry_px)
            sl_hedge_pnl = 0.0
            sl_h_ntl = as_float(spos.get("hedge_notional_usd"))
            sl_h_epx = as_float(spos.get("hedge_entry_px"))
            if bool(spos.get("beta_hedged", False)) and sl_h_ntl > 0.0 and sl_h_epx > 0.0:
                sl_h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
                sl_h_px = as_float(mark_by_coin.get(sl_h_coin), sl_h_epx)
                sl_hedge_pnl = (-sl_side_sgn) * (sl_h_ntl / sl_h_epx) * (sl_h_px - sl_h_epx)
            sl_fee_bps = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
            sl_exit_fee = (sl_ntl + (sl_h_ntl if bool(spos.get("beta_hedged", False)) else 0.0)) * sl_fee_bps * 1e-4
            sl_entry_fee = as_float(spos.get("entry_fee_usd"), sl_exit_fee)
            sl_fund_usd = 0.0
            sl_hedge_fund_usd = 0.0
            if cand.crossed_settlement:
                sl_fund_bps = as_float(
                    settled_funding_map.get(coin),
                    as_float(spos.get("funding_hourly_bps"), as_float(snap_funding_bps_by_coin.get(coin), 0.0)),
                )
                sl_fund_usd = (-sl_side_sgn) * sl_ntl * (sl_fund_bps * 1e-4)
                if bool(spos.get("beta_hedged", False)) and sl_h_ntl > 0.0 and sl_h_epx > 0.0:
                    sl_h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
                    if sl_h_coin in settled_funding_map:
                        sl_h_fund_bps = settled_funding_map[sl_h_coin]
                    elif spos.get("hedge_funding_hourly_bps") is not None:
                        sl_h_fund_bps = as_float(spos.get("hedge_funding_hourly_bps"), 0.0)
                    else:
                        sl_h_fund_bps = as_float(snap_funding_bps_by_coin.get(sl_h_coin), 0.0)
                    sl_hedge_fund_usd = sl_side_sgn * sl_h_ntl * (sl_h_fund_bps * 1e-4)
            cur_net_bps = ((sl_fund_usd + sl_hedge_fund_usd + sl_price_pnl + sl_hedge_pnl - sl_entry_fee - sl_exit_fee) / sl_ntl) * 1e4
            rvol_pos = opt_finite_float(spos.get("residual_vol_18m_bps"))
            rvol_sl = (
                max(15.0, float(cfg.settlement_stop_loss_rvol_mult) * float(rvol_pos))
                if (cfg.settlement_stop_loss_rvol_mult > 0.0 and rvol_pos is not None and rvol_pos > 0.0)
                else 0.0
            )
            hard_sl = max(0.0, float(cfg.settlement_stop_loss_bps))
            dyn_sl_bps = min(hard_sl, rvol_sl) if (hard_sl > 0.0 and rvol_sl > 0.0) else max(hard_sl, rvol_sl)
            if dyn_sl_bps > 0.0 and cur_net_bps <= -dyn_sl_bps:
                cand.stop_loss_triggered = True
                cand.stop_loss_detail = f"settlement_dynamic_stop_loss({cur_net_bps:+.1f}bps<=-{dyn_sl_bps:.1f}bps)"
    return Flow.NEXT


def decide_exit(tk: MicroAlphaTick, cand: SettlementExit, coin: str, spos: dict[str, Any]) -> Flow:
    """Hold the trade until its window, its horizon and a fresh price allow the exit."""
    cfg = tk.cfg
    fresh_snapshot = tk.fresh_snapshot
    has_live_marks = tk.has_live_marks
    snap_obs_ms = tk.snap_obs_ms
    ts_ms = tk.ts_ms
    if not cand.timed_out and not cand.stop_loss_triggered:
        if (
            cfg.enforce_settlement_entry_window
            or cfg.settlement_min_post_hour_close_minutes > 0.0
        ) and not cand.crossed_settlement:
            return Flow.SKIP
        if (
            cfg.settlement_min_post_hour_close_minutes > 0.0
            and cand.crossed_settlement
            and cand.min_after_hour < cfg.settlement_min_post_hour_close_minutes
        ):
            return Flow.SKIP
    cand.exit_px = cand.live_exit_px
    if cand.exit_px is None or cand.exit_px <= 0.0:
        if not cand.timed_out:
            return Flow.SKIP
        cand.exit_px = as_float(spos.get("entry_mark_px"))
        if cand.exit_px <= 0.0:
            return Flow.SKIP
    if not cand.timed_out and not cand.post_hour_expired and not cand.stop_loss_triggered:
        # Only settle against a newer observation (or live mark) after the selected exit horizon has elapsed
        if cand.elapsed_min < float(cand.exit_horizon_min):
            return Flow.SKIP
        if not (
            (snap_obs_ms > cand.opened_snap and cand.opened_snap > 0)
            or (fresh_snapshot and ts_ms > cand.opened_ms)
            or (has_live_marks and ts_ms > cand.opened_ms)
        ):
            return Flow.SKIP
    return Flow.NEXT


def price_exit(tk: MicroAlphaTick, cand: SettlementExit, coin: str, spos: dict[str, Any]) -> Flow:
    """Price, hedge, funding and fee legs of the round trip."""
    cfg = tk.cfg
    eff_settlement_maker_one_way_bps = tk.eff_settlement_maker_one_way_bps
    mark_by_coin = tk.mark_by_coin
    micro_by_coin = tk.micro_by_coin
    settled_funding_map = tk.settled_funding_map
    snap_funding_bps_by_coin = tk.snap_funding_bps_by_coin
    entry_px = as_float(spos.get("entry_mark_px"))
    cand.notional = as_float(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
    cand.side = str(spos.get("side") or "short")
    side_sign = -1.0 if cand.side == "short" else 1.0
    qty = (cand.notional / entry_px) if entry_px > 0.0 else 0.0
    cand.price_pnl = side_sign * qty * (cand.exit_px - entry_px)
    cand.beta_val = as_float(spos.get("beta_value"), as_float(cfg.settlement_default_beta, 1.0))
    if cand.beta_val <= 0.0:
        cand.beta_val = 1.0
    cand.is_hedged = bool(spos.get("beta_hedged", False))
    cand.h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper() if cand.is_hedged else ""
    h_entry_px = as_float(spos.get("hedge_entry_px"))
    cand.h_ntl = as_float(spos.get("hedge_notional_usd"))
    h_exit_px = as_float(mark_by_coin.get(cand.h_coin), h_entry_px) if cand.is_hedged else 0.0
    eff_exit_fee_bps = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
    cand.hedge_pnl = 0.0
    hedge_exit_fee = 0.0
    cand.hedge_funding_usd = 0.0
    if cand.is_hedged and h_entry_px > 0.0 and h_exit_px > 0.0 and cand.h_ntl > 0.0:
        hedge_sign = -side_sign
        cand.hedge_pnl = hedge_sign * (cand.h_ntl / h_entry_px) * (h_exit_px - h_entry_px)
        hedge_exit_fee = cand.h_ntl * eff_exit_fee_bps * 1e-4
        if cand.crossed_settlement:
            if cand.h_coin in settled_funding_map:
                h_fund_bps = settled_funding_map[cand.h_coin]
            elif spos.get("hedge_funding_hourly_bps") is not None:
                h_fund_bps = as_float(spos.get("hedge_funding_hourly_bps"), 0.0)
            else:
                h_fund_bps = as_float(snap_funding_bps_by_coin.get(cand.h_coin), 0.0)
            # Long hedge (+1) pays positive funding (-h_fund_bps); short hedge (-1) receives positive funding (+h_fund_bps)
            cand.hedge_funding_usd = (-hedge_sign) * cand.h_ntl * (h_fund_bps * 1e-4)

    primary_cur_val = cand.notional * (cand.exit_px / entry_px) if (entry_px > 0.0 and cand.exit_px > 0.0) else cand.notional
    if cand.is_hedged and cand.h_ntl > 0.0:
        hedge_cur_val = cand.h_ntl * (h_exit_px / h_entry_px) if (h_entry_px > 0.0 and h_exit_px > 0.0) else cand.h_ntl
        unhedged_open = abs(side_sign * cand.notional * cand.beta_val + (-side_sign) * cand.h_ntl)
        unhedged_close = abs(side_sign * primary_cur_val * cand.beta_val + (-side_sign) * hedge_cur_val)
    else:
        unhedged_open = abs(cand.notional * cand.beta_val)
        unhedged_close = abs(primary_cur_val * cand.beta_val)
    cand.avg_unhedged_beta_usd = round(0.5 * (unhedged_open + unhedged_close), 4)

    m_row = micro_by_coin.get(coin) or {}
    if coin in settled_funding_map:
        fund_bps = settled_funding_map[coin]
    elif spos.get("funding_hourly_bps") is not None:
        fund_bps = as_float(spos.get("funding_hourly_bps"))
    else:
        fund_bps = as_float(snap_funding_bps_by_coin.get(coin), as_float(m_row.get("funding_hourly_bps")))
    # Short receives positive funding; long receives negative funding, only when spanning :00 settlement boundary
    cand.primary_funding_usd = ((-side_sign) * cand.notional * (fund_bps * 1e-4)) if cand.crossed_settlement else 0.0
    cand.funding_usd = cand.primary_funding_usd + cand.hedge_funding_usd
    cand.settlement_capture_usd = round(cand.funding_usd, 4)
    cand.exit_fee = cand.notional * eff_exit_fee_bps * 1e-4 + hedge_exit_fee
    entry_fee_recorded = as_float(spos.get("entry_fee_usd"), cand.exit_fee)
    cand.rt_cost_usd = round(entry_fee_recorded + cand.exit_fee, 4)
    cand.close_net_pnl = round(cand.funding_usd + cand.price_pnl + cand.hedge_pnl - cand.exit_fee, 4)
    cand.final_rt_net_pnl = round(cand.funding_usd + cand.price_pnl + cand.hedge_pnl - cand.exit_fee - entry_fee_recorded, 4)
    s_hour_ms = max(0, _int_safe(spos.get("settlement_hour_ms"), 0))
    if s_hour_ms <= 0 and cand.opened_ms > 0:
        rem_o = cand.opened_ms % 3_600_000
        s_hour_ms = cand.opened_ms - rem_o if rem_o <= 1_800_000 else cand.opened_ms + (3_600_000 - rem_o)
    cand.target_ev_str = str(spos.get("target_event_ts") or "") or (
        datetime.fromtimestamp(s_hour_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if s_hour_ms > 0
        else None
    )
    cand.opened_lag = opt_finite_float(spos.get("opened_lag_sec"))
    if cand.opened_lag is None and cand.opened_ms > 0 and s_hour_ms > 0:
        cand.opened_lag = round((cand.opened_ms - s_hour_ms) / 1000.0, 1)
    return Flow.NEXT


def book_exit(tk: MicroAlphaTick, cand: SettlementExit, coin: str, spos: dict[str, Any]) -> Flow:
    """Book the closed trade: counters, timeline, loss cooldown, trade row."""
    cfg = tk.cfg
    ts_ms = tk.ts_ms
    # Separate pure funding coupons from directional settlement price + hedge PnL so
    # cum_funding_usd / funding_pnl_usd strictly reflects settled funding cashflows.
    tk.tick_funding_usd += cand.funding_usd
    tk.tick_settlement_price_pnl_usd += cand.price_pnl + cand.hedge_pnl
    tk.tick_settlement_capture_usd += cand.settlement_capture_usd
    tk.tick_hedge_pnl_usd += cand.hedge_pnl
    tk.tick_costs_usd += cand.exit_fee
    tk.settlement_trades += 1
    tk.closed_unhedged_betas.append(cand.avg_unhedged_beta_usd)
    if cand.notional > 0.0:
        tk.closed_returns_bps.append(round((cand.final_rt_net_pnl / cand.notional) * 1e4, 4))
    tk.closed_timelines.append(
        {
            "pair": coin,
            "pos": spos,
            "exit_reason": cand.stop_loss_detail if cand.stop_loss_triggered else "settlement_exit",
            "spot_1h_apr": opt_finite_float(spos.get("funding_apr_pct")),
            "cum_funding_usd": round(cand.primary_funding_usd + cand.hedge_funding_usd, 4),
            "cum_fees_usd": cand.rt_cost_usd,
            "net_pnl_usd": cand.final_rt_net_pnl,
        }
    )
    tk.settlement_positions.pop(coin, None)
    if cfg.losing_coin_cooldown_hours > 0.0 and cand.final_rt_net_pnl < 0.0:
        tk.coin_loss_cooldowns[coin] = ts_ms + int(cfg.losing_coin_cooldown_hours * 3_600_000)
    tk.trade_rows.append(
        {
            "ts_ms": ts_ms,
            "sleeve": "settlement_00",
            "action": "SETTLEMENT_CLOSE",
            "coin": coin,
            "side": cand.side,
            "notional_usd": cand.notional,
            "price": cand.exit_px,
            "cost_usd": round(cand.exit_fee, 4),
            "round_trip_cost_usd": cand.rt_cost_usd,
            "funding_pnl_usd": round(cand.funding_usd, 4),
            "settlement_capture_usd": cand.settlement_capture_usd,
            "primary_funding_usd": round(cand.primary_funding_usd, 4),
            "hedge_funding_usd": round(cand.hedge_funding_usd, 4),
            "basis_pnl_usd": round(cand.price_pnl + cand.hedge_pnl, 4),
            "price_pnl_usd": round(cand.price_pnl, 4),
            "hedge_pnl_usd": round(cand.hedge_pnl, 4),
            "net_pnl_usd": cand.close_net_pnl,
            "final_net_pnl_usd": cand.final_rt_net_pnl,
            "hours_held": round(max(0.0, cand.elapsed_min) / 60.0, 4),
            "hold_minutes": round(max(0.0, cand.elapsed_min), 2),
            "crossed_settlement": bool(cand.crossed_settlement),
            "target_event_ts": cand.target_ev_str,
            "opened_lag_sec": cand.opened_lag,
            "beta_hedged": cand.is_hedged,
            "hedge_coin": cand.h_coin,
            "hedge_notional_usd": round(cand.h_ntl, 2),
            "beta_value": round(cand.beta_val, 4),
            "avg_unhedged_beta_usd": cand.avg_unhedged_beta_usd,
            "vol_scale": round(as_float(spos.get("vol_scale"), 1.0), 4),
            "residual_vol_18m_bps": opt_finite_float(spos.get("residual_vol_18m_bps")),
            "snr": opt_finite_float(spos.get("snr")),
            "execution_mode": str(spos.get("execution_mode") or ("maker_alo" if cfg.settlement_use_maker_alo else "taker")),
            "reason": cand.stop_loss_detail if cand.stop_loss_triggered else ("settlement_max_hold_timeout" if cand.timed_out else "realized_settlement_exit"),
        }
    )
    return Flow.NEXT


def close_settlements(tk: MicroAlphaTick) -> None:
    """2. Close ``:00`` trades: the signal comes from history, the PnL from the later mark and the settled funding."""
    cfg = tk.cfg
    # 2. :00 Settlement sleeve — signal selection from historical study, realized PnL from subsequent mark + funding
    eff_max_hold_min = (
        min(30.0, cfg.settlement_max_hold_minutes)
        if (cfg.enforce_settlement_entry_window and cfg.settlement_max_hold_minutes > 0.0)
        else (30.0 if cfg.enforce_settlement_entry_window else cfg.settlement_max_hold_minutes)
    )
    tk.eff_max_hold_min = eff_max_hold_min
    eff_post_hour_max_min = (
        min(20.0, cfg.settlement_post_hour_max_minutes)
        if (cfg.enforce_settlement_entry_window and cfg.settlement_post_hour_max_minutes > 0.0)
        else (20.0 if cfg.enforce_settlement_entry_window else cfg.settlement_post_hour_max_minutes)
    )
    tk.eff_post_hour_max_min = eff_post_hour_max_min
    min_post_close_min = (
        max(1.0, float(cfg.settlement_min_post_hour_close_minutes))
        if cfg.settlement_min_post_hour_close_minutes > 0.0
        else 1.0
    )
    tk.min_post_close_min = min_post_close_min

    for coin, spos in list(tk.settlement_positions.items()):
        cand = SettlementExit()
        flow = Flow.NEXT
        for step in EXIT_STEPS:
            flow = step(tk, cand, coin, spos)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


def write_closed_timelines(tk: MicroAlphaTick) -> None:
    """Timelines of the closed trades. Runs after the NAV guard: a trade it put back is not closed."""
    for closed in tk.closed_timelines:
        finalize_closed_position_timeline(
            tk.state_dir, strategy_id="micro_alpha_paper", ts_ms=tk.ts_ms, qualifier="settlement_00", **closed
        )


# Former body of the loop, in order; each step returns ``Flow``.
EXIT_STEPS = (time_exit, check_stop_loss, decide_exit, price_exit, book_exit,)
