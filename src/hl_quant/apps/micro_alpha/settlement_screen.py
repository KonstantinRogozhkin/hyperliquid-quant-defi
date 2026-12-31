"""Entry gates of the ``:00`` settlement sleeve: from the entry window to the clip size of each coin."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

from hl_quant.apps.micro_alpha.context import Flow, MicroAlphaTick, SettlementCandidate
from hl_quant.apps.micro_alpha.l2_depth import _compute_l2_book_slip_bps, _extract_l2_levels, _find_adaptive_l2_clip
from hl_quant.apps.micro_alpha.volatility import compute_settlement_residual_vol_scale
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection


def check_entry_window(tk: MicroAlphaTick) -> None:
    """Whether the clock and the age of the data allow new ``:00`` entries."""
    cfg = tk.cfg
    exit_only = tk.exit_only
    fresh_snapshot = tk.fresh_snapshot
    funding_micro = tk.funding_micro
    has_live_funding = tk.has_live_funding
    has_live_marks = tk.has_live_marks
    has_live_micro_rows = tk.has_live_micro_rows
    has_open = tk.has_open
    prev_snap_obs_ms = tk.prev_snap_obs_ms
    snap_obs_ms = tk.snap_obs_ms
    state = tk.state
    ts_ms = tk.ts_ms
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    sec_in_hour = dt_utc.minute * 60 + dt_utc.second
    tk.sec_in_hour = sec_in_hour
    win_start_sec = max(0, min(3599, int(cfg.settlement_entry_window_start_sec)))
    tk.win_start_sec = win_start_sec
    win_end_sec = max(win_start_sec, min(3599, int(cfg.settlement_entry_window_end_sec)))
    entry_window_ok = (not cfg.enforce_settlement_entry_window) or (win_start_sec <= sec_in_hour <= win_end_sec)
    tk.entry_window_ok = entry_window_ok
    snap_age_ms = (ts_ms - snap_obs_ms) if (snap_obs_ms > 0 and ts_ms >= snap_obs_ms) else float("inf")
    funding_obs_fresh = (
        cfg.max_funding_age_minutes <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_funding_age_minutes * 60_000.0)
        or has_live_funding
    )
    snapshot_obs_fresh = (
        cfg.max_snapshot_age_hours <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_snapshot_age_hours * 3_600_000.0)
    )
    tk.snapshot_obs_fresh = snapshot_obs_fresh
    study_obs_fresh = snapshot_obs_fresh or has_live_micro_rows
    if cfg.enforce_settlement_entry_window:
        tk.can_open_settlement = (
            study_obs_fresh
            and funding_obs_fresh
            and (fresh_snapshot or has_live_marks or has_live_funding or has_live_micro_rows)
        )
    else:
        tk.can_open_settlement = (fresh_snapshot or has_live_micro_rows) and (prev_snap_obs_ms == 0 or study_obs_fresh)
    is_idle_post_settlement_noop = (
        dt_utc.minute < 30
        and (not cfg.h2_bounce_enabled)
        and (not has_open)
        and (not tk.settlement_positions)
        and (not tk.positions)
        and tk.settlement_trades == 0
    )
    if (
        not exit_only
        and not entry_window_ok
        and funding_micro
        and cfg.enforce_settlement_entry_window
        and not is_idle_post_settlement_noop
    ):
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol="ALL",
            venue="hyperliquid",
            apr_pct=0.0,
            reason="post_settlement_window" if dt_utc.minute < 30 else "outside_entry_window",
            detail=f"utc={dt_utc.strftime('%H:%M:%S')} outside :{win_start_sec // 60:02d}:{win_start_sec % 60:02d}..:{win_end_sec // 60:02d}:{win_end_sec % 60:02d}",
        )


def screen_liquidity(tk: MicroAlphaTick, cand: SettlementCandidate, r: dict[str, Any]) -> Flow:
    """Blocked and cooling coins, stale rows, OI floor and tier, L2 slippage."""
    blocked_coins = tk.blocked_coins
    cfg = tk.cfg
    eff_adaptive_l2_enabled = tk.eff_adaptive_l2_enabled
    live_bbo_map = tk.live_bbo_map
    live_funding_map = tk.live_funding_map
    live_l2_books_u = tk.live_l2_books_u
    live_micro_coins = tk.live_micro_coins
    live_oi_map = tk.live_oi_map
    mark_by_coin = tk.mark_by_coin
    snapshot_obs_fresh = tk.snapshot_obs_fresh
    state = tk.state
    ts_ms = tk.ts_ms
    cand.coin = str(r.get("coin") or "").strip().upper()
    if not cand.coin or cand.coin in blocked_coins:
        if cand.coin in blocked_coins:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.coin,
                venue="hyperliquid",
                apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                reason="blocked_coin",
                detail="coin in settlement_blocked_coins",
            )
        return Flow.SKIP
    if cfg.losing_coin_cooldown_hours > 0.0 and ts_ms < tk.coin_loss_cooldowns.get(cand.coin, 0):
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
            reason="coin_loss_cooldown",
            detail=f"until={tk.coin_loss_cooldowns[cand.coin]}",
        )
        return Flow.SKIP
    if not snapshot_obs_fresh and cand.coin not in live_micro_coins:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
            reason="stale_snapshot",
            detail="snapshot expired and coin not refreshed by live scan",
        )
        return Flow.SKIP
    eff_mark_px = as_float(mark_by_coin.get(cand.coin), as_float(r.get("mark_px")))
    cand.eff_oi_usd = live_oi_map.get(cand.coin, as_float(r.get("open_interest_usd")))
    tier2_enabled = 0.0 < cfg.settlement_tier2_min_oi_usd < cfg.settlement_min_oi_usd
    eff_min_oi = cfg.settlement_tier2_min_oi_usd if tier2_enabled else cfg.settlement_min_oi_usd
    if cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_min_oi_usd > 0.0:
        eff_min_oi = min(eff_min_oi, float(cfg.settlement_oi_scaled_min_oi_usd))
    if cand.eff_oi_usd < eff_min_oi or eff_mark_px <= 0.0:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
            reason="min_oi",
            detail=f"oi={cand.eff_oi_usd:.0f} < {eff_min_oi:.0f}",
        )
        return Flow.SKIP
    cand.is_tier2_oi = tier2_enabled and cand.eff_oi_usd < cfg.settlement_min_oi_usd
    cand.tier_slot_scale = (
        max(0.10, min(1.0, float(cfg.settlement_tier2_slot_scale)))
        if cand.is_tier2_oi
        else 1.0
    )
    raw_l2_book = (
        live_l2_books_u.get(cand.coin)
        or r.get("l2_book")
        or ((r.get("bids"), r.get("asks")) if ("bids" in r and "asks" in r) else None)
    )
    cand.l2_levels = _extract_l2_levels(raw_l2_book)
    cand.l2_slip_gate_active = (
        cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_max_slippage_bps > 0.0
    ) or (cand.l2_levels is not None and cfg.settlement_oi_scaled_max_slippage_bps > 0.0)
    if cand.l2_slip_gate_active and not eff_adaptive_l2_enabled:
        if cand.l2_levels is not None:
            pre_fund_bps = as_float(live_funding_map.get(cand.coin), as_float(r.get("funding_hourly_bps")))
            pre_side = str(r.get("receiver_side") or ("short" if pre_fund_bps >= 0.0 else "long"))
            pre_clip = round(cfg.settlement_slot_notional_usd * cand.tier_slot_scale, 2)
            if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0 and cand.eff_oi_usd > 0.0:
                pre_clip = min(pre_clip, round(cand.eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2))
            oi_scaled_bbo = _compute_l2_book_slip_bps(cand.l2_levels, side=pre_side, clip_usd=pre_clip)
            if (
                oi_scaled_bbo is None
                or (not math.isfinite(oi_scaled_bbo))
                or oi_scaled_bbo > float(cfg.settlement_oi_scaled_max_slippage_bps)
            ):
                slip_det = f"{oi_scaled_bbo:.2f}bps" if oi_scaled_bbo is not None else "insufficient_depth"
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                    reason="l2_slippage",
                    detail=f"oi={cand.eff_oi_usd:.0f} l2_slip={slip_det}>{cfg.settlement_oi_scaled_max_slippage_bps:.1f}bps",
                )
                return Flow.SKIP
        else:
            oi_scaled_bbo = live_bbo_map.get(cand.coin)
            if oi_scaled_bbo is None:
                oi_scaled_bbo = opt_finite_float(r.get("l2_slip_bps"))
            if oi_scaled_bbo is None:
                oi_scaled_bbo = opt_finite_float(r.get("bbo_spread_bps"))
            if (
                oi_scaled_bbo is not None
                and math.isfinite(oi_scaled_bbo)
                and oi_scaled_bbo > float(cfg.settlement_oi_scaled_max_slippage_bps)
            ):
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                    reason="l2_slippage",
                    detail=f"oi={cand.eff_oi_usd:.0f} bbo_slip={oi_scaled_bbo:.2f}bps>{cfg.settlement_oi_scaled_max_slippage_bps:.1f}bps",
                )
                return Flow.SKIP
    if (not cfg.enable_economic_spread_gate) and cand.is_tier2_oi and cfg.settlement_tier2_max_spread_bps > 0.0:
        coin_bbo_sp = live_bbo_map.get(cand.coin)
        if coin_bbo_sp is not None and coin_bbo_sp > cfg.settlement_tier2_max_spread_bps:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.coin,
                venue="hyperliquid",
                apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                reason="tier2_wide_spread",
                detail=f"oi={cand.eff_oi_usd:.0f} bbo_spread={coin_bbo_sp:.2f}bps>{cfg.settlement_tier2_max_spread_bps:.1f}bps",
            )
            return Flow.SKIP
    return Flow.NEXT


def screen_funding(tk: MicroAlphaTick, cand: SettlementCandidate, r: dict[str, Any]) -> Flow:
    """Live funding side and size, asymmetric APR floors."""
    cfg = tk.cfg
    live_funding_map = tk.live_funding_map
    state = tk.state
    ts_ms = tk.ts_ms
    snap_fund_bps = as_float(r.get("funding_hourly_bps"))
    snap_side = str(r.get("receiver_side") or ("short" if snap_fund_bps >= 0.0 else "long"))
    if cand.coin in live_funding_map:
        cand.eff_fund_bps = live_funding_map[cand.coin]
        if abs(cand.eff_fund_bps) < 1e-6:
            return Flow.SKIP
        cand.eff_side = "short" if cand.eff_fund_bps > 0.0 else "long"
        if cand.eff_side != snap_side:
            # Live funding flipped sign since empirical snapshot -> do not enter stale direction!
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.coin,
                venue="hyperliquid",
                apr_pct=abs(cand.eff_fund_bps * 87.6),
                reason="funding_sign_flip",
                detail=f"live={cand.eff_side} != snap={snap_side}",
            )
            return Flow.SKIP
        cand.live_fund_delta_bps = abs(cand.eff_fund_bps) - abs(snap_fund_bps)
    else:
        cand.eff_fund_bps = snap_fund_bps
        cand.eff_side = snap_side
        cand.live_fund_delta_bps = 0.0
    cand.eff_fund_apr_pct = cand.eff_fund_bps * 87.6
    if cfg.settlement_short_positive_funding_only and not cfg.allow_long_negative_funding and cand.eff_fund_apr_pct <= 0.0:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=cand.eff_fund_apr_pct,
            reason="neg_funding_blocked",
            detail=f"apr={cand.eff_fund_apr_pct:+.1f}%<=0 (short_positive_funding_only)",
        )
        return Flow.SKIP
    if cand.eff_fund_apr_pct > 0.0 and cfg.settlement_min_pos_apr_pct > 0.0:
        eff_min_apr_req = (
            min(cfg.settlement_min_abs_apr_pct, cfg.settlement_min_pos_apr_pct)
            if cfg.settlement_min_abs_apr_pct > 0.0
            else cfg.settlement_min_pos_apr_pct
        )
    else:
        eff_min_apr_req = cfg.settlement_min_abs_apr_pct
    if eff_min_apr_req > 0.0 and abs(cand.eff_fund_apr_pct) < eff_min_apr_req:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(cand.eff_fund_apr_pct),
            reason="min_apr",
            detail=f"|apr|={abs(cand.eff_fund_apr_pct):.1f}% < {eff_min_apr_req:.1f}%",
        )
        return Flow.SKIP
    return Flow.NEXT


def screen_spread(tk: MicroAlphaTick, cand: SettlementCandidate, r: dict[str, Any]) -> Flow:
    """Spread cap and the funding-over-spread EV hurdle; wide spreads shrink the slot."""
    cfg = tk.cfg
    live_bbo_map = tk.live_bbo_map
    live_bbo_source_map = tk.live_bbo_source_map
    state = tk.state
    ts_ms = tk.ts_ms
    cand.eff_rt_cost_bps = cfg.effective_settlement_rt_cost_bps
    coin_bbo_sp = live_bbo_map.get(cand.coin)
    coin_bbo_src = live_bbo_source_map.get(cand.coin)
    if cand.l2_levels is not None:
        bb_l1, ba_l1 = cand.l2_levels[0][0][0], cand.l2_levels[1][0][0]
        mid_l1 = 0.5 * (bb_l1 + ba_l1)
        if mid_l1 > 0.0 and ba_l1 >= bb_l1:
            l1_from_book = round(((ba_l1 - bb_l1) / mid_l1) * 1e4, 4)
            if coin_bbo_sp is None or coin_bbo_src == "impact_fallback":
                coin_bbo_sp = l1_from_book
                coin_bbo_src = "l2_book"
    if cfg.enable_economic_spread_gate:
        if coin_bbo_sp is None or not math.isfinite(coin_bbo_sp) or coin_bbo_sp < 0.0:
            if cfg.fail_closed_missing_bbo_spread:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(cand.eff_fund_apr_pct),
                    reason="missing_bbo_spread",
                    detail=f"oi={cand.eff_oi_usd:.0f} missing_live_bbo_spread",
                )
                return Flow.SKIP
        else:
            eff_ev_spread_bps = float(coin_bbo_sp)
            eff_cap_spread_bps = float(coin_bbo_sp)
            if cfg.settlement_use_maker_alo:
                if coin_bbo_src in ("market_data_bus", "l2_book") or (
                    coin_bbo_src is None and cand.l2_levels is not None
                ):
                    queue_frac = max(0.0, min(1.0, float(cfg.settlement_maker_l1_queue_slip_fraction)))
                    maker_sp = queue_frac * float(coin_bbo_sp)
                    if cand.l2_levels is not None:
                        est_clip = round(cfg.settlement_slot_notional_usd * cand.tier_slot_scale, 2)
                        if (
                            cfg.enable_oi_scaled_clip_gate
                            and cfg.settlement_max_clip_oi_share > 0.0
                            and cand.eff_oi_usd > 0.0
                        ):
                            est_clip = min(
                                est_clip,
                                round(cand.eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2),
                            )
                        clip_l2_slip = _compute_l2_book_slip_bps(cand.l2_levels, side=cand.eff_side, clip_usd=est_clip)
                        if clip_l2_slip is not None and math.isfinite(clip_l2_slip):
                            maker_sp = min(float(coin_bbo_sp), maker_sp + 0.25 * float(clip_l2_slip))
                    eff_ev_spread_bps = round(max(0.0, maker_sp), 4)
                    eff_cap_spread_bps = float(coin_bbo_sp)
                elif coin_bbo_src == "impact_fallback":
                    fb_scale = max(0.05, min(1.0, float(cfg.settlement_maker_impact_fallback_scale)))
                    eff_ev_spread_bps = round(min(float(coin_bbo_sp), max(0.5, float(coin_bbo_sp) * fb_scale)), 4)
                    eff_cap_spread_bps = eff_ev_spread_bps
            raw_impact_hard_cap = (
                max(50.0, 2.5 * float(cfg.settlement_max_spread_bps))
                if (coin_bbo_src == "impact_fallback" and cfg.settlement_max_spread_bps > 0.0)
                else 0.0
            )
            if cfg.settlement_max_spread_bps > 0.0 and (
                eff_cap_spread_bps > cfg.settlement_max_spread_bps
                or (raw_impact_hard_cap > 0.0 and float(coin_bbo_sp) > raw_impact_hard_cap)
            ):
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(cand.eff_fund_apr_pct),
                    reason="wide_spread_hard_cap",
                    detail=f"bbo_spread={eff_cap_spread_bps:.2f}bps>{cfg.settlement_max_spread_bps:.1f}bps",
                )
                return Flow.SKIP
            req_ev_fund_bps = float(cfg.settlement_spread_ev_mult) * (eff_ev_spread_bps + cand.eff_rt_cost_bps)
            if cfg.settlement_spread_ev_mult > 0.0 and abs(cand.eff_fund_bps) < req_ev_fund_bps:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(cand.eff_fund_apr_pct),
                    reason="spread_ev_insufficient",
                    detail=f"|fund|={abs(cand.eff_fund_bps):.2f}bps<{cfg.settlement_spread_ev_mult:.1f}x({eff_ev_spread_bps:.2f}+{cand.eff_rt_cost_bps:.2f})",
                )
                return Flow.SKIP
            if (
                cfg.settlement_wide_spread_scale_bps > 0.0
                and eff_cap_spread_bps > cfg.settlement_wide_spread_scale_bps
            ):
                cand.tier_slot_scale *= max(0.10, min(1.0, float(cfg.settlement_wide_spread_slot_scale)))
    return Flow.NEXT


def screen_capture(tk: MicroAlphaTick, cand: SettlementCandidate, r: dict[str, Any]) -> Flow:
    """Expected capture after fees, hedge funding and hedge costs."""
    cfg = tk.cfg
    eff_settlement_maker_one_way_bps = tk.eff_settlement_maker_one_way_bps
    entry_funding_bps_by_coin = tk.entry_funding_bps_by_coin
    liquid_1m_coins = tk.liquid_1m_coins
    live_betas_u = tk.live_betas_u
    mark_by_coin = tk.mark_by_coin
    state = tk.state
    ts_ms = tk.ts_ms
    row_rt_bps = as_float(r.get("round_trip_maker_bps"), 2.0 * float(cfg.maker_fee_bps))
    rt_cost_adj_bps = (
        (row_rt_bps - cand.eff_rt_cost_bps)
        if (cfg.settlement_use_maker_alo and cfg.settlement_alo_rt_cost_bps > 0.0)
        else 0.0
    )
    cap_1m = as_float(r.get("net_capture_1m_bps")) + cand.live_fund_delta_bps + rt_cost_adj_bps
    cap_5m = as_float(r.get("net_capture_5m_bps")) + cand.live_fund_delta_bps + rt_cost_adj_bps
    hedge_fund_drag_bps = 0.0
    if cfg.settlement_beta_hedge:
        cand_h_chk = (
            str(r.get("hedge_coin") or "").strip().upper()
            or ("ETH" if cand.coin == "BTC" else cfg.settlement_hedge_coin.strip().upper())
        )
        h_px_chk = as_float(mark_by_coin.get(cand_h_chk))
        raw_beta_chk = (
            opt_finite_float(live_betas_u.get(cand.coin))
            if cand.coin in live_betas_u
            else opt_finite_float(r.get("beta_btc"))
        )
        if raw_beta_chk is None:
            raw_beta_chk = as_float(cfg.settlement_default_beta, 1.0)
        if h_px_chk <= 0.0 or raw_beta_chk <= 0.0:
            # Fail-closed: never open an unhedged directional settlement trade when beta hedge is required
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.coin,
                venue="hyperliquid",
                apr_pct=abs(cand.eff_fund_apr_pct),
                reason="missing_beta_hedge",
                detail=f"hedge={cand_h_chk} px={h_px_chk:.4f} beta={raw_beta_chk:.4f}",
            )
            return Flow.SKIP
        beta_chk = max(0.5, min(2.5, raw_beta_chk))
        h_fund_chk = as_float(entry_funding_bps_by_coin.get(cand_h_chk), 0.0)
        side_sgn_chk = -1.0 if cand.eff_side == "short" else 1.0
        hedge_sgn_chk = -side_sgn_chk
        # Signed hedge funding contribution + round-trip beta-hedge execution fee per 1x primary notional in bps
        eff_fee_bps_chk = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
        hedge_rt_fee_bps = 2.0 * beta_chk * eff_fee_bps_chk
        hedge_fund_contrib_bps = (-hedge_sgn_chk) * beta_chk * h_fund_chk
        hedge_fund_drag_bps = hedge_fund_contrib_bps - hedge_rt_fee_bps
    primary_ow_fee_chk = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
    primary_rt_fee_chk = 2.0 * primary_ow_fee_chk
    cand.total_rt_fee_chk = primary_rt_fee_chk + (hedge_rt_fee_bps if cfg.settlement_beta_hedge else 0.0)
    min_fund_hurdle_bps = cand.total_rt_fee_chk + max(0.0, float(cfg.settlement_min_net_funding_bps))
    if (cfg.settlement_alo_rt_cost_bps > 0.0 or cfg.settlement_min_net_funding_bps > 0.0) and abs(cand.eff_fund_bps) < min_fund_hurdle_bps:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(cand.eff_fund_apr_pct),
            reason="min_funding_net_cost",
            detail=f"|fund|={abs(cand.eff_fund_bps):.2f}bps < hurdle={min_fund_hurdle_bps:.2f}bps (rt={cand.total_rt_fee_chk:.2f}bps)",
        )
        return Flow.SKIP
    primary_extra_fee_bps = (
        0.0
        if cfg.settlement_use_maker_alo
        else max(0.0, 2.0 * (cfg.taker_fee_bps - eff_settlement_maker_one_way_bps))
    )
    eff_cap_1m = cap_1m - primary_extra_fee_bps + hedge_fund_drag_bps
    eff_cap_5m = cap_5m - primary_extra_fee_bps + hedge_fund_drag_bps
    if eff_cap_1m < cfg.settlement_min_capture_1m_bps:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(cand.eff_fund_apr_pct),
            reason="min_capture",
            detail=f"cap_1m={eff_cap_1m:.2f} < {cfg.settlement_min_capture_1m_bps:.2f}",
        )
        return Flow.SKIP
    can_enforce_1m = 0 < cfg.min_tick_interval_ms <= 60_000
    if can_enforce_1m and cand.coin in liquid_1m_coins and eff_cap_1m >= cfg.settlement_min_capture_5m_bps:
        cand.selected_cap, cand.exit_horizon_min = eff_cap_1m, 1
    else:
        cand.selected_cap, cand.exit_horizon_min = eff_cap_5m, 5
    return Flow.NEXT


def size_clip(tk: MicroAlphaTick, cand: SettlementCandidate, r: dict[str, Any]) -> Flow:
    """Signal-to-noise gate and the clip that the L2 book can take."""
    cfg = tk.cfg
    eff_adaptive_l2_enabled = tk.eff_adaptive_l2_enabled
    eff_min_adaptive_scale = tk.eff_min_adaptive_scale
    eff_min_adaptive_usd = tk.eff_min_adaptive_usd
    live_bbo_map = tk.live_bbo_map
    live_rvol_u = tk.live_rvol_u
    qual_micro = tk.qual_micro
    state = tk.state
    ts_ms = tk.ts_ms
    if cand.selected_cap >= cfg.settlement_min_capture_5m_bps:
        rvol_18m = live_rvol_u.get(cand.coin)
        if rvol_18m is None:
            snap_rvol = opt_finite_float(r.get("residual_vol_18m_bps"))
            rvol_18m = snap_rvol if (snap_rvol is not None and snap_rvol > 0.0) else None
        snr_val = round(cand.selected_cap / rvol_18m, 4) if (rvol_18m is not None and rvol_18m > 0.0) else None
        eff_min_snr = (
            max(float(cfg.settlement_min_snr), float(cfg.settlement_tier2_min_snr))
            if cand.is_tier2_oi
            else float(cfg.settlement_min_snr)
        )
        if eff_min_snr > 0.0:
            if rvol_18m is None or rvol_18m <= 0.0:
                if cfg.settlement_fail_closed_missing_residual_vol:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=cand.coin,
                        venue="hyperliquid",
                        apr_pct=abs(cand.eff_fund_apr_pct),
                        reason="missing_residual_vol",
                        detail=f"cap={cand.selected_cap:.2f}bps missing_rvol18m",
                    )
                    return Flow.SKIP
            elif snr_val is not None and snr_val < eff_min_snr:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.coin,
                    venue="hyperliquid",
                    apr_pct=abs(cand.eff_fund_apr_pct),
                    reason="low_snr",
                    detail=f"snr={snr_val:.3f} (cap={cand.selected_cap:.2f}bps/rvol18m={rvol_18m:.1f}bps) < {eff_min_snr:.2f}",
                )
                return Flow.SKIP
        adaptive_clip_override: float | None = None
        adaptive_clip_scale = 1.0
        adaptive_l2_resized = False
        entry_l2_slip_bps: float | None = None
        if cand.l2_slip_gate_active and eff_adaptive_l2_enabled:
            cand_vol_scale = compute_settlement_residual_vol_scale(rvol_18m, cfg)
            full_clip_usd = round(cfg.settlement_slot_notional_usd * cand_vol_scale * cand.tier_slot_scale, 2)
            if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0 and cand.eff_oi_usd > 0.0:
                full_clip_usd = min(full_clip_usd, round(cand.eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2))
            max_slip_cap = float(cfg.settlement_oi_scaled_max_slippage_bps)
            scalar_slip = live_bbo_map.get(cand.coin)
            if scalar_slip is None:
                scalar_slip = opt_finite_float(r.get("l2_slip_bps"))
            if scalar_slip is None:
                scalar_slip = opt_finite_float(r.get("bbo_spread_bps"))
            tob_floor_bps = (
                0.5 * float(opt_finite_float(r.get("bbo_spread_bps")) or 0.0)
                if (opt_finite_float(r.get("l2_slip_bps")) is not None and opt_finite_float(r.get("bbo_spread_bps")) is not None)
                else 0.0
            )
            full_slip = (
                _compute_l2_book_slip_bps(cand.l2_levels, side=cand.eff_side, clip_usd=full_clip_usd)
                if cand.l2_levels is not None
                else scalar_slip
            )
            full_failed_slip = (cand.l2_levels is not None and full_slip is None) or (
                full_slip is not None and math.isfinite(full_slip) and full_slip > max_slip_cap
            )
            if full_failed_slip:
                ev_slip_cap = (
                    max_slip_cap
                    if cfg.settlement_use_maker_alo
                    else min(max_slip_cap, max(0.0, cand.selected_cap - 1e-3))
                )
                net_ev_after_fees_ok = cand.selected_cap > 0.0 and abs(cand.eff_fund_bps) > cand.total_rt_fee_chk
                best_clip, best_slip, best_scale = (
                    _find_adaptive_l2_clip(
                        full_clip_usd=full_clip_usd,
                        max_slip_bps=ev_slip_cap,
                        min_scale=eff_min_adaptive_scale,
                        min_clip_usd=eff_min_adaptive_usd,
                        l2_levels=cand.l2_levels,
                        side=cand.eff_side,
                        full_scalar_slip_bps=scalar_slip,
                        tob_floor_bps=tob_floor_bps,
                    )
                    if (net_ev_after_fees_ok and ev_slip_cap > 0.0)
                    else (None, full_slip, 0.0)
                )
                if best_clip is None or best_slip is None or not net_ev_after_fees_ok:
                    slip_det = f"{full_slip:.2f}bps" if full_slip is not None else "insufficient_depth"
                    min_det = f"{best_slip:.2f}bps" if best_slip is not None else "insufficient_depth"
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=cand.coin,
                        venue="hyperliquid",
                        apr_pct=abs(cand.eff_fund_apr_pct),
                        reason="l2_slippage",
                        detail=f"oi={cand.eff_oi_usd:.0f} full_slip={slip_det} min_clip_slip={min_det}>{max_slip_cap:.1f}bps",
                    )
                    return Flow.SKIP
                adaptive_clip_override = best_clip
                adaptive_clip_scale = best_scale
                adaptive_l2_resized = True
                entry_l2_slip_bps = best_slip
            else:
                entry_l2_slip_bps = full_slip
        qual_micro.append(
            (
                cand.selected_cap,
                cand.exit_horizon_min,
                r,
                cand.eff_fund_bps,
                cand.eff_side,
                cand.eff_fund_apr_pct,
                rvol_18m,
                snr_val,
                cand.tier_slot_scale,
                adaptive_clip_override,
                adaptive_clip_scale,
                adaptive_l2_resized,
                entry_l2_slip_bps,
            )
        )
    else:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=cand.coin,
            venue="hyperliquid",
            apr_pct=abs(cand.eff_fund_apr_pct),
            reason="min_capture",
            detail=f"cap={cand.selected_cap:.2f} < {cfg.settlement_min_capture_5m_bps:.2f}",
        )
    return Flow.NEXT


def screen_settlements(tk: MicroAlphaTick) -> None:
    """Collect the coins that pass every ``:00`` entry gate."""
    cfg = tk.cfg
    funding_micro = tk.funding_micro
    live_betas = tk.live_betas
    live_residual_vol_18m_bps = tk.live_residual_vol_18m_bps
    sec_in_hour = tk.sec_in_hour
    ts_ms = tk.ts_ms
    win_start_sec = tk.win_start_sec
    settle_hour_ms = (
        ((ts_ms // 3_600_000) + 1) * 3_600_000
        if (cfg.enforce_settlement_entry_window or sec_in_hour >= win_start_sec)
        else (ts_ms // 3_600_000) * 3_600_000
    )
    tk.settle_hour_ms = settle_hour_ms
    liquid_1m_coins = {str(c).strip().upper() for c in cfg.settlement_liquid_1m_coins}
    tk.liquid_1m_coins = liquid_1m_coins
    blocked_coins = {str(c).strip().upper() for c in cfg.settlement_blocked_coins if str(c).strip()}
    tk.blocked_coins = blocked_coins
    live_betas_u = {
        str(k).strip().upper(): float(v)
        for k, v in (live_betas or {}).items()
        if opt_finite_float(v) is not None
    }
    tk.live_betas_u = live_betas_u
    live_rvol_u = {
        str(k).strip().upper(): float(v)
        for k, v in (live_residual_vol_18m_bps or {}).items()
        if opt_finite_float(v) is not None and float(v) > 0.0
    }
    tk.live_rvol_u = live_rvol_u
    qual_micro: list[tuple[float, int, dict[str, Any], float, str, float, float | None, float | None, float, float | None, float, bool, float | None]] = []
    tk.qual_micro = qual_micro

    for r in funding_micro:
        cand = SettlementCandidate()
        flow = Flow.NEXT
        for step in SCREEN_STEPS:
            flow = step(tk, cand, r)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


# Former body of the loop, in order; each step returns ``Flow``.
SCREEN_STEPS = (screen_liquidity, screen_funding, screen_spread, screen_capture, size_clip,)
