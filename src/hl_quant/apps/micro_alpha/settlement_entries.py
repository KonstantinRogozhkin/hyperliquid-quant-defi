"""Opening ``:00`` settlement trades from the screened coins."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from hl_quant.apps.micro_alpha.accounting import _compute_locked_margin_usd
from hl_quant.apps.micro_alpha.context import Flow, MicroAlphaTick, SettlementEntry
from hl_quant.apps.micro_alpha.volatility import compute_settlement_residual_vol_scale
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection


def admit_entry(tk: MicroAlphaTick, cand: SettlementEntry, passed: tuple[Any, ...]) -> Flow:
    """Free slots, never at or after ``:00``, one trade per coin and settlement hour."""
    blocked_coins = tk.blocked_coins
    cfg = tk.cfg
    seen_settlement_set = tk.seen_settlement_set
    settle_hour_ms = tk.settle_hour_ms
    ts_ms = tk.ts_ms
    (
        cand.selected_cap, cand.exit_horizon_min,
        cand.r,
        cand.eff_fund_bps,
        cand.side,
        cand.eff_fund_apr_pct,
        cand.rvol_18m,
        cand.snr_val,
        cand.tier_slot_scale,
        cand.adaptive_clip_override,
        cand.adaptive_clip_scale,
        cand.adaptive_l2_resized,
        cand.entry_l2_slip_bps,
    ) = passed
    if len(tk.settlement_positions) + len(tk.positions) >= cfg.max_slots:
        return Flow.STOP
    if cfg.enforce_settlement_entry_window and ts_ms >= settle_hour_ms:
        # Fail-closed invariant: never open a :00 settlement position at or after :00:00 UTC!
        return Flow.STOP
    cand.coin = str(cand.r.get("coin") or "").strip().upper()
    if not cand.coin or cand.coin in blocked_coins or cand.coin in tk.settlement_positions:
        return Flow.SKIP
    cand.dedup_key = f"{cand.coin}:{settle_hour_ms}"
    if cand.dedup_key in seen_settlement_set:
        return Flow.SKIP
    return Flow.NEXT


def size_entry(tk: MicroAlphaTick, cand: SettlementEntry, passed: tuple[Any, ...]) -> Flow:
    """Clip, entry fee, beta hedge leg and the margin both legs lock."""
    cfg = tk.cfg
    eff_settlement_maker_one_way_bps = tk.eff_settlement_maker_one_way_bps
    entry_funding_bps_by_coin = tk.entry_funding_bps_by_coin
    live_betas_u = tk.live_betas_u
    live_oi_map = tk.live_oi_map
    mark_by_coin = tk.mark_by_coin
    cand.entry_px = as_float(mark_by_coin.get(cand.coin), as_float(cand.r.get("mark_px")))
    cand.vol_scale = compute_settlement_residual_vol_scale(cand.rvol_18m, cfg)
    if cand.adaptive_clip_override is not None:
        cand.notional = cand.adaptive_clip_override
    else:
        cand.notional = round(cfg.settlement_slot_notional_usd * cand.vol_scale * cand.tier_slot_scale, 2)
        if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0:
            eff_oi_open = live_oi_map.get(cand.coin, as_float(cand.r.get("open_interest_usd")))
            if eff_oi_open > 0.0:
                cand.notional = min(cand.notional, round(eff_oi_open * float(cfg.settlement_max_clip_oi_share), 2))
    cand.use_maker = bool(cfg.settlement_use_maker_alo)
    entry_fee_bps = eff_settlement_maker_one_way_bps if cand.use_maker else cfg.taker_fee_bps
    cand.entry_fee = cand.notional * entry_fee_bps * 1e-4
    cand.beta_hedged = False
    cand.hedge_coin = ""
    cand.hedge_entry_px = 0.0
    cand.hedge_notional = 0.0
    cand.hedge_fund_bps_open = 0.0
    cand.beta_val_open = as_float(cfg.settlement_default_beta, 1.0)
    if cand.beta_val_open <= 0.0:
        cand.beta_val_open = 1.0
    if cfg.settlement_beta_hedge:
        cand_h = (
            str(cand.r.get("hedge_coin") or "").strip().upper()
            or ("ETH" if cand.coin == "BTC" else cfg.settlement_hedge_coin.strip().upper())
        )
        h_px = as_float(mark_by_coin.get(cand_h))
        raw_beta = (
            opt_finite_float(live_betas_u.get(cand.coin))
            if cand.coin in live_betas_u
            else opt_finite_float(cand.r.get("beta_btc"))
        )
        if raw_beta is None:
            raw_beta = as_float(cfg.settlement_default_beta, 1.0)
        if h_px <= 0.0 or raw_beta <= 0.0:
            return Flow.SKIP
        cand.beta_val_open = max(0.5, min(2.5, raw_beta))
        cand.beta_hedged = True
        cand.hedge_coin = cand_h
        cand.hedge_entry_px = h_px
        cand.hedge_notional = round(cand.notional * cand.beta_val_open, 2)
        cand.hedge_fund_bps_open = as_float(entry_funding_bps_by_coin.get(cand_h), 0.0)
        cand.entry_fee += cand.hedge_notional * entry_fee_bps * 1e-4
    side_sign_open = -1.0 if cand.side == "short" else 1.0
    cand.unhedged_beta_open = (
        round(abs(side_sign_open * cand.notional * cand.beta_val_open + (-side_sign_open) * cand.hedge_notional), 4)
        if cand.beta_hedged
        else round(abs(cand.notional * cand.beta_val_open), 4)
    )
    margin_ratio = max(0.05, min(1.0, as_float(cfg.settlement_margin_ratio, 0.25)))
    cand.pos_margin_locked = round((cand.notional + (cand.hedge_notional if cand.beta_hedged else 0.0)) * margin_ratio, 2)
    return Flow.NEXT


def check_entry_margin(tk: MicroAlphaTick, cand: SettlementEntry, passed: tuple[Any, ...]) -> Flow:
    """Keep the free-cash floor after the margin and the entry fee."""
    cfg = tk.cfg
    eff_min_free_cash_share = tk.eff_min_free_cash_share
    prev_equity_start = tk.prev_equity_start
    state = tk.state
    ts_ms = tk.ts_ms
    cur_eq_settle = (
        prev_equity_start
        + tk.tick_funding_usd
        + tk.tick_settlement_price_pnl_usd
        + tk.tick_bounce_pnl_usd
        + tk.tick_reserve_yield_usd
        - tk.tick_costs_usd
    )
    locked_settle = _compute_locked_margin_usd(tk.positions, tk.settlement_positions, cfg)
    free_cash_settle = cur_eq_settle - locked_settle
    min_free_cash_settle = max(0.0, cur_eq_settle) * eff_min_free_cash_share
    if cand.pos_margin_locked <= 0.0 or (free_cash_settle - cand.pos_margin_locked - cand.entry_fee) < min_free_cash_settle:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(cand.eff_fund_apr_pct),
            reason="margin_cap",
            detail=(
                f"free_cash={free_cash_settle:.2f}-req={cand.pos_margin_locked + cand.entry_fee:.2f}"
                f"<min={min_free_cash_settle:.2f}"
            ),
        )
        return Flow.SKIP
    return Flow.NEXT


def _oi_floor_passed(tk: MicroAlphaTick, cand: SettlementEntry) -> str:
    """The highest open-interest floor the coin clears: the main one, Tier-2 or the clip-scaled one (``$10M``)."""
    cfg = tk.cfg
    lower = [cfg.settlement_tier2_min_oi_usd]
    if cfg.enable_oi_scaled_clip_gate:
        lower.append(cfg.settlement_oi_scaled_min_oi_usd)
    floors = [cfg.settlement_min_oi_usd, *(f for f in lower if 0.0 < f < cfg.settlement_min_oi_usd)]
    oi_usd = tk.live_oi_map.get(cand.coin, as_float(cand.r.get("open_interest_usd")))
    return f"${max((f for f in floors if oi_usd >= f), default=min(floors)) / 1e6:g}M"


def book_entry(tk: MicroAlphaTick, cand: SettlementEntry, passed: tuple[Any, ...]) -> Flow:
    """Book the entry: position, dedup key, trade row."""
    cfg = tk.cfg
    live_bbo_map = tk.live_bbo_map
    live_bbo_source_map = tk.live_bbo_source_map
    live_impact_map = tk.live_impact_map
    opened_lag_open = tk.opened_lag_open
    seen_settlement_set = tk.seen_settlement_set
    settle_hour_ms = tk.settle_hour_ms
    snap_obs_ms = tk.snap_obs_ms
    target_ev_open_str = tk.target_ev_open_str
    ts_ms = tk.ts_ms
    exec_mode = "maker_alo" if cand.use_maker else "taker"
    tk.tick_costs_usd += cand.entry_fee
    tk.settlement_opened += 1
    tk.settlement_positions[cand.coin] = {
        "coin": cand.coin,
        "side": cand.side,
        "notional_usd": cand.notional,
        "margin_locked_usd": cand.pos_margin_locked,
        "entry_mark_px": cand.entry_px,
        "funding_hourly_bps": cand.eff_fund_bps,
        "entry_funding_apr_pct": round(cand.eff_fund_apr_pct, 2),
        "entry_fee_usd": round(cand.entry_fee, 4),
        "opened_ms": ts_ms,
        "opened_snap_ms": snap_obs_ms,
        "settlement_hour_ms": settle_hour_ms,
        "target_event_ts": target_ev_open_str,
        "opened_lag_sec": opened_lag_open,
        "exit_horizon_min": cand.exit_horizon_min,
        "entry_lead_sec": cfg.settlement_entry_lead_sec,
        "beta_hedged": cand.beta_hedged,
        "beta_value": round(cand.beta_val_open, 4),
        "unhedged_beta_usd": cand.unhedged_beta_open,
        "hedge_coin": cand.hedge_coin,
        "hedge_entry_px": cand.hedge_entry_px,
        "hedge_notional_usd": cand.hedge_notional,
        "hedge_funding_hourly_bps": cand.hedge_fund_bps_open,
        "vol_scale": cand.vol_scale,
        "adaptive_clip_scale": cand.adaptive_clip_scale,
        "adaptive_l2_resized": cand.adaptive_l2_resized,
        "entry_l2_slip_bps": round(cand.entry_l2_slip_bps, 4) if cand.entry_l2_slip_bps is not None else None,
        "bbo_spread_bps": round(live_bbo_map[cand.coin], 4) if cand.coin in live_bbo_map else None,
        "bbo_source": live_bbo_source_map.get(cand.coin),
        "impact_spread_bps": round(live_impact_map[cand.coin], 4) if cand.coin in live_impact_map else None,
        "residual_vol_18m_bps": round(cand.rvol_18m, 2) if cand.rvol_18m is not None else None,
        "snr": cand.snr_val,
        "execution_mode": exec_mode,
    }
    tk.seen_settlements.append(cand.dedup_key)
    seen_settlement_set.add(cand.dedup_key)
    tk.trade_rows.append(
        {
            "ts_ms": ts_ms,
            "sleeve": "settlement_00",
            "action": "SETTLEMENT_OPEN",
            "coin": cand.coin,
            "side": cand.side,
            "notional_usd": cand.notional,
            "price": cand.entry_px,
            "cost_usd": round(cand.entry_fee, 4),
            "net_pnl_usd": round(-cand.entry_fee, 4),
            "spread_apr_pct": round(abs(cand.eff_fund_apr_pct), 2),
            "target_event_ts": target_ev_open_str,
            "settle_hour_ms": settle_hour_ms,
            "opened_lag_sec": opened_lag_open,
            "beta_hedged": cand.beta_hedged,
            "beta_value": round(cand.beta_val_open, 4),
            "hedge_coin": cand.hedge_coin,
            "hedge_notional_usd": cand.hedge_notional,
            "avg_unhedged_beta_usd": cand.unhedged_beta_open,
            "vol_scale": cand.vol_scale,
            "adaptive_clip_scale": cand.adaptive_clip_scale,
            "adaptive_l2_resized": cand.adaptive_l2_resized,
            "entry_l2_slip_bps": round(cand.entry_l2_slip_bps, 4) if cand.entry_l2_slip_bps is not None else None,
            "residual_vol_18m_bps": round(cand.rvol_18m, 2) if cand.rvol_18m is not None else None,
            "snr": cand.snr_val,
            "execution_mode": exec_mode,
            "exit_horizon_min": cand.exit_horizon_min,
            "entry_lead_sec": cfg.settlement_entry_lead_sec,
            "reason": f"signal_oi>={_oi_floor_passed(tk, cand)}_hist{cand.exit_horizon_min}m({cand.selected_cap:.2f}bps)",
        }
    )
    return Flow.NEXT


def open_settlements(tk: MicroAlphaTick) -> None:
    """Rank the screened coins and open trades while slots and free cash last."""
    cfg = tk.cfg
    qual_micro = tk.qual_micro
    settle_hour_ms = tk.settle_hour_ms
    ts_ms = tk.ts_ms
    qual_micro.sort(
        key=lambda item: (
            -(item[7] if (cfg.settlement_min_snr > 0.0 and item[7] is not None) else item[0]),
            -item[0],
        )
    )
    target_ev_open_str = datetime.fromtimestamp(settle_hour_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tk.target_ev_open_str = target_ev_open_str
    opened_lag_open = round((ts_ms - settle_hour_ms) / 1000.0, 1)
    tk.opened_lag_open = opened_lag_open
    eff_min_free_cash_share = max(0.0, min(0.95, as_float(cfg.min_free_cash_share, 0.05)))
    tk.eff_min_free_cash_share = eff_min_free_cash_share

    for passed in qual_micro:
        cand = SettlementEntry()
        flow = Flow.NEXT
        for step in ENTRY_STEPS:
            flow = step(tk, cand, passed)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


# Former body of the loop, in order; each step returns ``Flow``.
ENTRY_STEPS = (admit_entry, size_entry, check_entry_margin, book_entry,)
