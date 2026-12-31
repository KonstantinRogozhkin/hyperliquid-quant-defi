"""H2 liquidation-wall bounce: setup detection, resting ALO fills and marks, exits, new orders."""

from __future__ import annotations

from typing import Any

from hl_quant.apps.micro_alpha.accounting import _compute_locked_margin_usd, _int_safe
from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.apps.micro_alpha.context import MicroAlphaTick
from hl_quant.apps.micro_alpha.snapshot import _to_dict
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import finalize_closed_position_timeline, record_gate_rejection
from hl_quant.hl_liquidation_and_funding_alpha import CoinLiquidationCluster


def detect_h2_bounce_setup(
    cluster: CoinLiquidationCluster | dict[str, Any],
    cfg: MicroAlphaPaperConfig,
) -> dict[str, Any] | None:
    """Detect an asymmetric >= $25M liquidation wall within 3% of mark and compute ALO bounce levels."""
    cluster_d = _to_dict(cluster)
    coin = str(cluster_d.get("coin") or "").strip().upper()
    mark_px = as_float(cluster_d.get("mark_px"))
    if not coin or mark_px <= 0.0:
        return None

    long_dist = opt_finite_float(cluster_d.get("nearest_long_dist_pct"))
    short_dist = opt_finite_float(cluster_d.get("nearest_short_dist_pct"))

    long_in_range = long_dist is None or abs(long_dist) <= cfg.h2_max_wall_dist_pct
    short_in_range = short_dist is None or abs(short_dist) <= cfg.h2_max_wall_dist_pct

    long_wall = (as_float(cluster_d.get("long_liq_0_2_usd")) + as_float(cluster_d.get("long_liq_2_5_usd"))) if long_in_range else 0.0
    short_wall = (as_float(cluster_d.get("short_liq_0_2_usd")) + as_float(cluster_d.get("short_liq_2_5_usd"))) if short_in_range else 0.0

    offset_pct = min(cfg.h2_bounce_offset_max_pct, max(cfg.h2_bounce_offset_min_pct, cfg.h2_default_offset_pct))

    # Downside long-liq wall -> place passive ALO long bounce order -1.5%..-3.5% beyond the wall
    if long_wall >= cfg.h2_min_wall_usd and long_wall >= cfg.h2_min_asymmetry_ratio * max(short_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(long_dist) if long_dist is not None else 1.5)
        limit_px = mark_px * (1.0 - (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "long",
            "wall_usd": round(long_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 + cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 - cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    # Upside short-liq wall -> place passive ALO short bounce order +1.5%..+3.5% beyond the wall
    if short_wall >= cfg.h2_min_wall_usd and short_wall >= cfg.h2_min_asymmetry_ratio * max(long_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(short_dist) if short_dist is not None else 1.5)
        limit_px = mark_px * (1.0 + (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "short",
            "wall_usd": round(short_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 - cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 + cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    return None


def mark_bounce_orders(tk: MicroAlphaTick) -> None:
    """1. Fill resting orders the price has touched and mark open bounce positions."""
    candle_range_by_coin = tk.candle_range_by_coin
    cfg = tk.cfg
    dt_hours = tk.dt_hours
    mark_by_coin = tk.mark_by_coin
    ts_ms = tk.ts_ms
    # 1. Process existing H2 bounce orders / positions (fill resting ALO, MTM open, TP/SL/time-stop)
    for coin, pos in list(tk.positions.items()):
        mark_px = mark_by_coin.get(coin)
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + dt_hours, 2)
        if mark_px is None or mark_px <= 0.0:
            continue

        side = str(pos.get("side") or "long")
        side_sign = 1.0 if side == "long" else -1.0
        limit_px = as_float(pos.get("limit_px"))
        notional = as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)

        if pos.get("status") == "resting_alo":
            c_range = candle_range_by_coin.get(coin)
            eff_low = min(mark_px, c_range[0]) if c_range is not None else mark_px
            eff_high = max(mark_px, c_range[1]) if c_range is not None else mark_px
            filled = (side == "long" and eff_low <= limit_px) or (side == "short" and eff_high >= limit_px)
            if filled:
                entry_fee = notional * cfg.maker_fee_bps * 1e-4
                tk.tick_costs_usd += entry_fee
                qty = notional / limit_px if limit_px > 0 else 0.0
                mtm = side_sign * qty * (mark_px - limit_px)
                tk.tick_bounce_pnl_usd += mtm
                bounce_mr = max(
                    0.05,
                    min(
                        1.0,
                        as_float(
                            cfg.bounce_margin_ratio
                            if cfg.bounce_margin_ratio is not None
                            else cfg.settlement_margin_ratio,
                            0.25,
                        ),
                    ),
                )
                pos["status"] = "open"
                pos["entry_px"] = limit_px
                pos["last_px"] = mark_px
                pos["qty"] = round(qty, 8)
                pos["margin_locked_usd"] = round(notional * bounce_mr, 2)
                pos["cum_pnl_usd"] = round(mtm, 4)
                pos["cum_cost_usd"] = round(entry_fee, 4)
                pos["net_pnl_usd"] = round(mtm - entry_fee, 4)
                tk.trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "FILL",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": limit_px,
                        "cost_usd": round(entry_fee, 4),
                        "net_pnl_usd": round(mtm - entry_fee, 4),
                        "reason": "alo_wall_bounce_wick_fill" if (c_range is not None and not ((side == "long" and mark_px <= limit_px) or (side == "short" and mark_px >= limit_px))) else "alo_wall_bounce_fill",
                    }
                )
        elif pos.get("status") == "open":
            prev_px = as_float(pos.get("last_px"), as_float(pos.get("entry_px"), mark_px))
            qty = as_float(pos.get("qty"), notional / prev_px if prev_px > 0 else 0.0)
            mtm_delta = side_sign * qty * (mark_px - prev_px)
            tk.tick_bounce_pnl_usd += mtm_delta
            pos["last_px"] = mark_px
            pos["cum_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) + mtm_delta, 4)
            pos["net_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) - as_float(pos.get("cum_cost_usd")), 4)


def close_bounce_positions(tk: MicroAlphaTick) -> None:
    """4. Close positions on take-profit, stop-loss or time, cancel stale resting orders."""
    candle_range_by_coin = tk.candle_range_by_coin
    cfg = tk.cfg
    closed_returns_bps = tk.closed_returns_bps
    closed_this_tick = tk.closed_this_tick
    cluster_by_coin = tk.cluster_by_coin
    entries_halted = tk.entries_halted
    mark_by_coin = tk.mark_by_coin
    nav_guard_triggered = tk.nav_guard_triggered
    positions = tk.positions
    state = tk.state
    state_dir = tk.state_dir
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    # 4. Close H2 bounce positions hitting TP / SL / time-stop (or cancel stale resting ALO)
    if not nav_guard_triggered:
        for coin, pos in list(positions.items()):
            mark_px = mark_by_coin.get(coin)
            hours_held = as_float(pos.get("hours_held"))
            if pos.get("status") == "resting_alo":
                if entries_halted or hours_held >= cfg.h2_max_hold_hours or coin not in cluster_by_coin:
                    positions.pop(coin, None)
                    trade_rows.append(
                        {
                            "ts_ms": ts_ms,
                            "sleeve": "h2_bounce",
                            "action": "CANCEL",
                            "coin": coin,
                            "side": pos.get("side", "long"),
                            "notional_usd": pos.get("notional_usd", 0.0),
                            "price": pos.get("limit_px", 0.0),
                            "cost_usd": 0.0,
                            "net_pnl_usd": 0.0,
                            "reason": "circuit_breaker" if entries_halted else "alo_expired_or_wall_gone",
                        }
                    )
                continue

            if mark_px is None or mark_px <= 0.0:
                continue
            side = str(pos.get("side") or "long")
            side_sign = 1.0 if side == "long" else -1.0
            tp_px = as_float(pos.get("tp_px"))
            sl_px = as_float(pos.get("sl_px"))
            c_range = candle_range_by_coin.get(coin)
            eff_low = min(mark_px, c_range[0]) if c_range is not None else mark_px
            eff_high = max(mark_px, c_range[1]) if c_range is not None else mark_px
            hit_tp = (side == "long" and mark_px >= tp_px) or (side == "short" and mark_px <= tp_px)
            hit_sl = (side == "long" and eff_low <= sl_px) or (side == "short" and eff_high >= sl_px)
            hit_time = hours_held >= cfg.h2_max_hold_hours
            if hit_tp or hit_sl or hit_time:
                notional = as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)
                # Conservative priority: stop-loss precedes take-profit on ambiguous intra-interval wicks.
                reason = "stop_loss" if hit_sl else ("take_profit" if hit_tp else "max_hold_exit")
                close_px = sl_px if (hit_sl and sl_px > 0.0 and ((side == "long" and mark_px > sl_px) or (side == "short" and mark_px < sl_px))) else mark_px
                if abs(close_px - mark_px) > 1e-12:
                    qty_c = as_float(pos.get("qty"), notional / mark_px if mark_px > 0 else 0.0)
                    adj_mtm = side_sign * qty_c * (close_px - mark_px)
                    tk.tick_bounce_pnl_usd += adj_mtm
                    pos["cum_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) + adj_mtm, 4)
                exit_fee = notional * (cfg.taker_fee_bps if reason == "stop_loss" else cfg.maker_fee_bps) * 1e-4
                tk.tick_costs_usd += exit_fee
                final_net = as_float(pos.get("cum_pnl_usd")) - as_float(pos.get("cum_cost_usd")) - exit_fee
                tk.bounce_closed += 1
                state["bounce_trades_count"] = max(0, _int_safe(state.get("bounce_trades_count"), 0)) + 1
                if notional > 0.0:
                    closed_returns_bps.append(round((final_net / notional) * 1e4, 4))
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "CLOSE",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": close_px,
                        "cost_usd": round(exit_fee, 4),
                        "net_pnl_usd": round(final_net, 4),
                        "reason": reason,
                    }
                )
                finalize_closed_position_timeline(
                    state_dir,
                    strategy_id="micro_alpha_paper",
                    pair=coin,
                    pos=pos,
                    ts_ms=ts_ms,
                    exit_reason=reason,
                    cum_funding_usd=0.0,
                    cum_fees_usd=as_float(pos.get("cum_cost_usd")) + exit_fee,
                    net_pnl_usd=round(final_net, 4),
                    qualifier="h2_bounce",
                )
                positions.pop(coin, None)
                closed_this_tick.add(coin)


def place_bounce_orders(tk: MicroAlphaTick) -> None:
    """5. Rest new passive orders beyond the liquidation walls."""
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    clusters = tk.clusters
    exit_only = tk.exit_only
    nav_guard_triggered = tk.nav_guard_triggered
    positions = tk.positions
    prev_equity_start = tk.prev_equity_start
    settlement_positions = tk.settlement_positions
    state = tk.state
    tick_bounce_pnl_usd = tk.tick_bounce_pnl_usd
    tick_costs_usd = tk.tick_costs_usd
    tick_funding_usd = tk.tick_funding_usd
    tick_reserve_yield_usd = tk.tick_reserve_yield_usd
    tick_settlement_price_pnl_usd = tk.tick_settlement_price_pnl_usd
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    # 5. Place new H2 Liquidation-Wall Bounce passive ALO orders
    if (
        cfg.h2_bounce_enabled
        and not exit_only
        and not nav_guard_triggered
        and (len(settlement_positions) + len(positions)) < cfg.max_slots
    ):
        bounce_cands: list[dict[str, Any]] = []
        for c in clusters:
            setup = detect_h2_bounce_setup(c, cfg)
            if setup is not None and setup["coin"] not in positions and setup["coin"] not in closed_this_tick:
                bounce_cands.append(setup)
        bounce_cands.sort(key=lambda s: -s["wall_usd"])

        bounce_margin_ratio = max(
            0.05,
            min(
                1.0,
                as_float(
                    cfg.bounce_margin_ratio if cfg.bounce_margin_ratio is not None else cfg.settlement_margin_ratio,
                    0.25,
                ),
            ),
        )
        eff_min_free_cash_bounce = max(0.0, min(0.95, as_float(cfg.min_free_cash_share, 0.05)))
        for setup in bounce_cands:
            if (len(settlement_positions) + len(positions)) >= cfg.max_slots:
                break
            coin = setup["coin"]
            req_bounce_margin = round(cfg.bounce_slot_notional_usd * bounce_margin_ratio, 2)
            cur_eq_bounce = (
                prev_equity_start
                + tick_funding_usd
                + tick_settlement_price_pnl_usd
                + tick_bounce_pnl_usd
                + tick_reserve_yield_usd
                - tick_costs_usd
            )
            locked_bounce = _compute_locked_margin_usd(positions, settlement_positions, cfg)
            free_cash_bounce = cur_eq_bounce - locked_bounce
            min_free_cash_bounce = max(0.0, cur_eq_bounce) * eff_min_free_cash_bounce
            if req_bounce_margin <= 0.0 or (free_cash_bounce - req_bounce_margin) < min_free_cash_bounce:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=None,
                    reason="margin_cap",
                    detail=(
                        f"free_cash={free_cash_bounce:.2f}-req={req_bounce_margin:.2f}"
                        f"<min={min_free_cash_bounce:.2f}"
                    ),
                )
                continue
            positions[coin] = {
                "coin": coin,
                "sleeve": "h2_bounce",
                "status": "resting_alo",
                "side": setup["side"],
                "notional_usd": cfg.bounce_slot_notional_usd,
                "margin_locked_usd": req_bounce_margin,
                "wall_usd": setup["wall_usd"],
                "wall_dist_pct": setup["wall_dist_pct"],
                "bounce_offset_pct": setup["bounce_offset_pct"],
                "limit_px": setup["limit_px"],
                "tp_px": setup["tp_px"],
                "sl_px": setup["sl_px"],
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_pnl_usd": 0.0,
                "cum_cost_usd": 0.0,
                "net_pnl_usd": 0.0,
            }
            tk.bounce_opened += 1
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "sleeve": "h2_bounce",
                    "action": "PLACE_ALO",
                    "coin": coin,
                    "side": setup["side"],
                    "notional_usd": cfg.bounce_slot_notional_usd,
                    "price": setup["limit_px"],
                    "cost_usd": 0.0,
                    "net_pnl_usd": 0.0,
                    "reason": f"wall_${setup['wall_usd']/1e6:.1f}M@{setup['wall_dist_pct']:.1f}%",
                }
            )
