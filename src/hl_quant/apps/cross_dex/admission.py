"""Cross-DEX entry admission: L2 / book-mark / basis / EWMA gates, ALO quotes, breakeven, ROE, half-life, 7d."""

from __future__ import annotations

import math
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.context import CrossDexTick, EntryPlan, EntrySignal, EntrySizing, SpreadBook
from hl_quant.apps.cross_dex.pricing import (
    _compute_one_leg_slip_bps,
    _other_supports_maker_alo,
    estimate_carry_half_life_hours,
)
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.hl_payback import compute_carry_net_roe_apr, resolve_live_reserve_benchmark_apr


def admit_entry(
    tick: CrossDexTick,
    sig: EntrySignal,
    sz: EntrySizing,
    *,
    gated_stats: dict[str, int],
    stability_cache: dict[str, tuple[float, float] | None],
    spreads: SpreadBook,
) -> EntryPlan | None:
    """Price the sized entry and run the admission gates; None when it is skipped (rejections are recorded)."""
    cfg = tick.cfg
    state = tick.state
    state_dir = tick.state_dir
    ts_ms = tick.ts_ms
    client = tick.client
    compute_passive_execution_quote = tick.compute_passive_execution_quote
    spread_hist_by_key = spreads.spread_hist_by_key
    r = sig.r
    coin = sig.coin
    other_dex = sig.other_dex
    direction = sig.direction
    short_hl = sig.short_hl
    spread_apr = sig.spread_apr
    h = sig.h
    oth = sig.oth
    streak_key = sig.streak_key
    ewma_apr = sig.ewma_apr
    streak = sig.streak
    mark_basis_dir = sig.mark_basis_dir
    combo_persist_ok = sig.combo_persist_ok
    passes_persist = sig.passes_persist
    starter_roe_floor_pct = sig.starter_roe_floor_pct
    soft_persistence_starter_used = sig.soft_persistence_starter_used
    raw_hl_book = sz.raw_hl_book
    raw_oth_book = sz.raw_oth_book
    hb = sz.hb
    ha = sz.ha
    ob = sz.ob
    oa = sz.oa
    eff_clip_usd = sz.eff_clip_usd
    alo_order_clip_usd = sz.alo_order_clip_usd
    maker_first_leg = sz.maker_first_leg
    exec_basis = sz.exec_basis
    l2_slip = sz.l2_slip
    full_ok = sz.full_ok
    use_alo_entry = sz.use_alo_entry
    other_alo_allowed = sz.other_alo_allowed
    oth_fee = sz.oth_fee
    oth_maker_fee = sz.oth_maker_fee
    lvr_v = sz.lvr_v
    eff_l2_slip_cap = sz.eff_l2_slip_cap
    hl_q_alo_pre: Any = None
    oth_q_alo_pre: Any = None
    if use_alo_entry and (
        not full_ok
        or l2_slip is None
        or exec_basis is None
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
    ):
        if maker_first_leg != other_dex:
            hl_q_alo_pre = compute_passive_execution_quote(
                coin,
                "sell" if short_hl else "buy",
                l2_book=raw_hl_book,
                mid_px=h.mark_px,
                notional_usd=eff_clip_usd,
                max_inventory_usd=max(eff_clip_usd, 10_000.0),
                maker_fee_bps=cfg.hl_maker_fee_bps,
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=ts_ms,
            )
            if (not hl_q_alo_pre.post_only_safe) or hl_q_alo_pre.halt_reason is not None:
                gated_stats["skipped_alo_safety"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo_pre.post_only_safe}/{hl_q_alo_pre.halt_reason}", direction=direction, short_hl=short_hl)
                return None
        if other_alo_allowed and maker_first_leg != "hyperliquid":
            oth_q_alo_pre = compute_passive_execution_quote(
                coin,
                "buy" if short_hl else "sell",
                l2_book=raw_oth_book,
                mid_px=oth.mark_px,
                notional_usd=eff_clip_usd,
                max_inventory_usd=max(eff_clip_usd, 10_000.0),
                maker_fee_bps=oth_maker_fee,
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=ts_ms,
            )
            if (not oth_q_alo_pre.post_only_safe) or oth_q_alo_pre.halt_reason is not None:
                gated_stats["skipped_alo_safety"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo_pre.post_only_safe}/{oth_q_alo_pre.halt_reason}", direction=direction, short_hl=short_hl)
                return None
    if (
        not full_ok
        or l2_slip is None
        or exec_basis is None
        or (not math.isfinite(l2_slip))
        or (not math.isfinite(exec_basis))
        or l2_slip > eff_l2_slip_cap
    ):
        gated_stats["skipped_l2_slip"] += 1
        _cd_fg = ["l2_slippage"]
        if not passes_persist:
            _cd_fg.append("persistence")
        if cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct:
            _cd_fg.append("ewma_gate")
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=coin,
            venue=other_dex,
            apr_pct=spread_apr,
            reason="l2_slippage",
            detail=f"l2_slip={l2_slip}",
            direction=direction,
            short_hl=short_hl,
            failed_gates=_cd_fg,
        )
        return None

    book_mid_basis = cds.compute_book_mid_basis_bps(hb, ha, ob, oa, short_hl=short_hl)
    bm_div_bps = (
        abs(book_mid_basis - mark_basis_dir)
        if (book_mid_basis is not None and math.isfinite(book_mid_basis))
        else float("inf")
    )
    eff_max_bm_div = float(cfg.max_book_mark_divergence_bps)
    if cfg.enable_adaptive_book_mark_div:
        exp_24h_carry_bps = max(0.0, float(spread_apr)) / 365.0 * 100.0
        eff_max_bm_div = min(
            max(eff_max_bm_div, float(cfg.max_adaptive_book_mark_div_bps)),
            max(eff_max_bm_div, 0.25 * exp_24h_carry_bps),
        )
    if (
        book_mid_basis is None
        or (not math.isfinite(book_mid_basis))
        or bm_div_bps > eff_max_bm_div
    ):
        gated_stats["skipped_basis_source"] += 1
        _bm_fg = ["book_mark_div"]
        if not passes_persist:
            _bm_fg.append("persistence")
        if cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct:
            _bm_fg.append("ewma_gate")
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=coin,
            venue=other_dex,
            apr_pct=spread_apr,
            reason="book_mark_div",
            detail=f"div={bm_div_bps:.1f}bps>{eff_max_bm_div:.1f}bps" if math.isfinite(bm_div_bps) else "book_mark_div",
            direction=direction,
            short_hl=short_hl,
            failed_gates=_bm_fg,
        )
        return None
    extra_bm_div_cost_bps = (
        max(0.0, bm_div_bps - float(cfg.max_book_mark_divergence_bps))
        if cfg.enable_adaptive_book_mark_div
        else 0.0
    )
    credited_basis = cds.credited_entry_basis_bps(exec_basis, mark_basis_dir)
    if not math.isfinite(credited_basis):
        gated_stats["skipped_basis"] += 1
        return None

    # Exact leg fees under Maker-First Legging vs standard execution:
    # Passive leg pays maker fee + maker_subslot_lvr_bps; market-hedged leg pays TAKER fee + L2 slip!
    if maker_first_leg == "hyperliquid":
        one_way_fee = cfg.hl_maker_fee_bps + lvr_v + oth_fee
    elif maker_first_leg == other_dex:
        one_way_fee = cfg.hl_fee_bps + oth_maker_fee + lvr_v
    else:
        one_way_fee = cfg.eff_hl_fee_bps + (oth_maker_fee if (use_alo_entry and other_alo_allowed) else oth_fee)
    venue_rt_fee_bps = 2.0 * one_way_fee + cfg.bridge_drag_bps
    combo_basis_floor = max(cfg.combo_min_exec_basis_bps, venue_rt_fee_bps)
    combo_ewma_ok = (
        (not cfg.combo_require_ewma_gate)
        or (not cfg.use_ewma_entry_gate)
        or (ewma_apr >= cfg.combo_min_apr_pct)
    )
    is_h1_combo = (
        cfg.enable_basis_carry_combo
        and spread_apr >= cfg.combo_min_apr_pct
        and combo_persist_ok
        and credited_basis >= combo_basis_floor
        and combo_ewma_ok
    )
    if not is_h1_combo:
        _post_fg: list[str] = []
        if not passes_persist:
            _post_fg.append("persistence")
        if credited_basis < cfg.min_exec_basis_bps:
            _post_fg.append("basis_gate")
        if (cfg.use_ewma_entry_gate and ewma_apr < cfg.entry_apr_pct) or (not combo_ewma_ok):
            _post_fg.append("ewma_gate")
        if (
            not passes_persist
            and not combo_ewma_ok
            and cfg.enable_basis_carry_combo
            and spread_apr >= cfg.combo_min_apr_pct
            and combo_persist_ok
            and credited_basis >= combo_basis_floor
        ):
            gated_stats["skipped_ewma"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="ewma_gate",
                detail=f"combo_ewma={ewma_apr:.1f}%",
                direction=direction,
                short_hl=short_hl,
                failed_gates=_post_fg,
            )
            return None
        if (not passes_persist) and (not soft_persistence_starter_used):
            gated_stats["skipped_persistence"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="persistence",
                detail=f"streak={streak}",
                direction=direction,
                short_hl=short_hl,
                failed_gates=_post_fg,
            )
            return None
        if credited_basis < cfg.min_exec_basis_bps:
            gated_stats["skipped_basis"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="basis_gate",
                detail=f"basis={credited_basis:.2f}bps",
                direction=direction,
                short_hl=short_hl,
                failed_gates=_post_fg,
            )
            return None

    if cfg.use_ewma_entry_gate and not is_h1_combo and ewma_apr < cfg.entry_apr_pct:
        gated_stats["skipped_ewma"] += 1
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=coin,
            venue=other_dex,
            apr_pct=spread_apr,
            reason="ewma_gate",
            detail=f"ewma={ewma_apr:.1f}%",
            direction=direction,
            short_hl=short_hl,
            failed_gates=["ewma_gate"],
        )
        return None

    entry_tif = "Alo" if (use_alo_entry or bool(maker_first_leg)) else "Ioc"
    entry_hl_limit_px: float | None = None
    entry_other_limit_px: float | None = None
    entry_alo_post_only_safe = False
    entry_alo_fill_prob: float | None = None
    if maker_first_leg == "hyperliquid":
        hl_q_alo = hl_q_alo_pre or compute_passive_execution_quote(
            coin,
            "sell" if short_hl else "buy",
            l2_book=raw_hl_book,
            mid_px=h.mark_px,
            notional_usd=eff_clip_usd,
            max_inventory_usd=max(eff_clip_usd, 10_000.0),
            maker_fee_bps=cfg.hl_maker_fee_bps,
            urgency=cfg.passive_urgency,
            horizon_sec=cfg.passive_horizon_sec,
            reduce_only=False,
            now_ms=ts_ms,
        )
        if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
            gated_stats["skipped_alo_safety"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
            return None
        entry_hl_limit_px = hl_q_alo.limit_px
        entry_alo_post_only_safe = bool(hl_q_alo.post_only_safe)
        entry_alo_fill_prob = round(float(hl_q_alo.fill_prob_est), 4)
        # Market-hedged other_dex leg incurs exact L2 sweep slippage (never zeroed out)
        exec_slip_bps = float(l2_slip)
    elif maker_first_leg == other_dex:
        oth_q_alo = oth_q_alo_pre or compute_passive_execution_quote(
            coin,
            "buy" if short_hl else "sell",
            l2_book=raw_oth_book,
            mid_px=oth.mark_px,
            notional_usd=eff_clip_usd,
            max_inventory_usd=max(eff_clip_usd, 10_000.0),
            maker_fee_bps=oth_maker_fee,
            urgency=cfg.passive_urgency,
            horizon_sec=cfg.passive_horizon_sec,
            reduce_only=False,
            now_ms=ts_ms,
        )
        if (not oth_q_alo.post_only_safe) or oth_q_alo.halt_reason is not None:
            gated_stats["skipped_alo_safety"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo.post_only_safe}/{oth_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
            return None
        entry_other_limit_px = oth_q_alo.limit_px
        entry_alo_post_only_safe = bool(oth_q_alo.post_only_safe)
        entry_alo_fill_prob = round(float(oth_q_alo.fill_prob_est), 4)
        # Market-hedged Hyperliquid leg incurs exact L2 sweep slippage (never zeroed out)
        exec_slip_bps = float(l2_slip)
    elif use_alo_entry:
        hl_q_alo = hl_q_alo_pre or compute_passive_execution_quote(
            coin,
            "sell" if short_hl else "buy",
            l2_book=raw_hl_book,
            mid_px=h.mark_px,
            notional_usd=alo_order_clip_usd,
            max_inventory_usd=max(eff_clip_usd, 10_000.0),
            maker_fee_bps=cfg.hl_maker_fee_bps,
            urgency=cfg.passive_urgency,
            horizon_sec=cfg.passive_horizon_sec,
            reduce_only=False,
            now_ms=ts_ms,
        )
        if (not hl_q_alo.post_only_safe) or hl_q_alo.halt_reason is not None:
            gated_stats["skipped_alo_safety"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"hl={hl_q_alo.post_only_safe}/{hl_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
            return None
        entry_hl_limit_px = hl_q_alo.limit_px
        entry_alo_post_only_safe = bool(hl_q_alo.post_only_safe)
        entry_alo_fill_prob = float(hl_q_alo.fill_prob_est)
        if other_alo_allowed:
            oth_q_alo = oth_q_alo_pre or compute_passive_execution_quote(
                coin,
                "buy" if short_hl else "sell",
                l2_book=raw_oth_book,
                mid_px=oth.mark_px,
                notional_usd=alo_order_clip_usd,
                max_inventory_usd=max(eff_clip_usd, 10_000.0),
                maker_fee_bps=oth_maker_fee,
                urgency=cfg.passive_urgency,
                horizon_sec=cfg.passive_horizon_sec,
                reduce_only=False,
                now_ms=ts_ms,
            )
            if (not oth_q_alo.post_only_safe) or oth_q_alo.halt_reason is not None:
                gated_stats["skipped_alo_safety"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="alo_safety", detail=f"oth={oth_q_alo.post_only_safe}/{oth_q_alo.halt_reason}", direction=direction, short_hl=short_hl)
                return None
            entry_other_limit_px = oth_q_alo.limit_px
            entry_alo_fill_prob = round(min(entry_alo_fill_prob, float(oth_q_alo.fill_prob_est)), 4)
            exec_slip_bps = 0.0
        elif not _other_supports_maker_alo(other_dex):
            rfq_entry_slip = _compute_one_leg_slip_bps(
                ob, oa, is_sell=(not short_hl), clip_usd=eff_clip_usd
            )
            exec_slip_bps = rfq_entry_slip if rfq_entry_slip is not None else float(l2_slip)
        else:
            exec_slip_bps = 0.5 * float(l2_slip)
    else:
        exec_slip_bps = float(l2_slip)

    entry_cost_bps = one_way_fee + cfg.bridge_drag_bps + exec_slip_bps
    if cfg.credit_entry_basis_in_breakeven:
        eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
        basis_credit_bps = min(max(float(eff_exec_basis), -50.0), one_way_fee)
        est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 1.0 * exec_slip_bps + extra_bm_div_cost_bps - basis_credit_bps)
    else:
        adverse_basis_bps = min(0.0, float(credited_basis))
        est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, adverse_basis_bps))
    disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
    eff_spread_apr = max(0.0, spread_apr * (1.0 - disc))
    hourly_bps = eff_spread_apr / (cds.HOURS_PER_YEAR * 100.0) * 1e4
    be_hours = (est_rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")
    eff_max_be = (
        float(cfg.max_breakeven_hours)
        if cfg.max_breakeven_hours is not None
        else (
            float(cfg.max_breakeven_hours_taker)
            if maker_first_leg in (other_dex, "hyperliquid")
            else cfg.eff_max_breakeven_hours
        )
    )
    if (
        cfg.max_breakeven_hours is None
        and eff_max_be > 0.0
        and streak >= 2
        and (not soft_persistence_starter_used)
        and float(cfg.streak_relaxed_max_breakeven_hours) > eff_max_be
    ):
        eff_max_be = float(cfg.streak_relaxed_max_breakeven_hours)
    if eff_max_be > 0.0 and be_hours > eff_max_be:
        gated_stats["skipped_breakeven"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="payback_gate", detail=f"be={be_hours:.1f}h>{eff_max_be:.1f}h", direction=direction, short_hl=short_hl)
        return None

    full_rt_cost_bps = max(
        est_rt_cost_bps,
        venue_rt_fee_bps + 2.0 * exec_slip_bps + extra_bm_div_cost_bps - max(-50.0, min(0.0, float(credited_basis))),
    )
    total_locked_capital_usd = 2.0 * (eff_clip_usd / max(cfg.per_leg_leverage, 1.0))
    expected_net_roe_apr = compute_carry_net_roe_apr(
        spread_apr_pct=spread_apr,
        leg_notional_usd=eff_clip_usd,
        total_locked_capital_usd=total_locked_capital_usd,
        rt_cost_bps=full_rt_cost_bps,
        amort_days=cfg.roe_hurdle_amort_days,
    )
    if expected_net_roe_apr <= 0.0:
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=coin,
            venue=other_dex,
            apr_pct=expected_net_roe_apr,
            reason="roe_hurdle",
            detail=f"net_roe={expected_net_roe_apr:.2f}%<=0.0%(rt={full_rt_cost_bps:.1f}bps)",
            direction=direction,
            short_hl=short_hl,
        )
        return None
    if soft_persistence_starter_used:
        starter_eff_spread = min(spread_apr, ewma_apr) if ewma_apr > 0.0 else spread_apr
        starter_locked_cap = max(1.0, total_locked_capital_usd)
        starter_locked_roe_pct = starter_eff_spread * (eff_clip_usd / starter_locked_cap)
        starter_net_roe = compute_carry_net_roe_apr(
            spread_apr_pct=starter_eff_spread,
            leg_notional_usd=eff_clip_usd,
            total_locked_capital_usd=starter_locked_cap,
            rt_cost_bps=full_rt_cost_bps,
            amort_days=cfg.roe_hurdle_amort_days,
        )
        if starter_locked_roe_pct < starter_roe_floor_pct or starter_net_roe < 0.0:
            gated_stats["skipped_persistence"] += 1
            below_tier0 = starter_locked_roe_pct < starter_roe_floor_pct
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=starter_locked_roe_pct if below_tier0 else spread_apr,
                reason="roe_hurdle" if below_tier0 else "persistence",
                detail=(
                    f"soft_persistence_below_tier0_roe({starter_locked_roe_pct:.2f}%<{starter_roe_floor_pct:.2f}%)"
                    if below_tier0
                    else f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)"
                ),
                direction=direction,
                short_hl=short_hl,
            )
            return None
    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
        reserve_bench = (
            float(cfg.reserve_benchmark_apr_pct)
            if cfg.reserve_benchmark_apr_pct > 0.0
            else resolve_live_reserve_benchmark_apr(
                state_dir.parent,
                default_tier0_apr_pct=(
                    float(cfg.idle_cash_lending_apr_pct)
                    if cfg.idle_cash_lending_apr_pct is not None and cfg.idle_cash_lending_apr_pct > 0.0
                    else 10.42
                ),
            )[2]
        )
        roe_hurdle_apr = reserve_bench + cfg.min_roe_excess_over_reserve_apr_pct
        if expected_net_roe_apr < roe_hurdle_apr:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=expected_net_roe_apr,
                reason="roe_hurdle",
                detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                direction=direction,
                short_hl=short_hl,
            )
            return None

    expected_hl_h = estimate_carry_half_life_hours(
        spread_hist_by_key.get(streak_key) or [],
        spread_apr=spread_apr,
        ewma_apr=ewma_apr,
        default_half_life_hours=cfg.default_expected_half_life_hours,
        explicit_half_life_hours=getattr(r, "expected_half_life_hours", None),
        entry_apr_pct=cfg.entry_apr_pct,
    )
    hl_to_be_ratio = expected_hl_h / max(be_hours, 1e-6)
    if cfg.min_half_life_to_breakeven_ratio > 0.0 and hl_to_be_ratio < cfg.min_half_life_to_breakeven_ratio:
        gated_stats["skipped_half_life"] += 1
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=coin,
            venue=other_dex,
            apr_pct=spread_apr,
            reason="half_life_gate",
            detail=f"hl={expected_hl_h:.1f}h/be={be_hours:.1f}h={hl_to_be_ratio:.2f}<{cfg.min_half_life_to_breakeven_ratio:.2f}",
            direction=direction,
            short_hl=short_hl,
        )
        return None

    if cfg.require_7d_hl_funding_stability:
        other_apr_cur = float(getattr(oth, "funding_apr_pct", 0.0) or 0.0)
        other_driven_long_hl = (not short_hl) and other_apr_cur > 0.0
        hl_long_tol = max(20.0, 0.35 * other_apr_cur) if other_driven_long_hl else 5.0
        adverse_hl_leg = (short_hl and h.funding_apr_pct < -5.0) or (
            (not short_hl) and h.funding_apr_pct > hl_long_tol
        )
        if adverse_hl_leg:
            gated_stats["skipped_7d_stability"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_cur", direction=direction, short_hl=short_hl)
            return None
        if client is not None:
            from hl_quant.hl_spot_perp_arb import fetch_7d_funding_stability

            if coin not in stability_cache:
                stability_cache[coin] = fetch_7d_funding_stability(client, coin, ts_ms)
            stab = stability_cache[coin]
            if stab is not None:
                med_7d, pos_7d = stab
                same_sign_pct = pos_7d if short_hl else (100.0 - pos_7d)
                adverse_med_7d = (short_hl and med_7d < -5.0) or ((not short_hl) and med_7d > hl_long_tol)
                sign_check_fails = (not other_driven_long_hl) and (same_sign_pct < cfg.min_7d_hl_same_sign_share_pct)
                if sign_check_fails or adverse_med_7d:
                    gated_stats["skipped_7d_stability"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_hist", direction=direction, short_hl=short_hl)
                    return None

    return EntryPlan(
        sig=sig,
        sz=sz,
        l2_slip=l2_slip,
        exec_basis=exec_basis,
        book_mid_basis=book_mid_basis,
        credited_basis=credited_basis,
        one_way_fee=one_way_fee,
        is_h1_combo=is_h1_combo,
        entry_tif=entry_tif,
        entry_hl_limit_px=entry_hl_limit_px,
        entry_other_limit_px=entry_other_limit_px,
        entry_alo_post_only_safe=entry_alo_post_only_safe,
        entry_alo_fill_prob=entry_alo_fill_prob,
        exec_slip_bps=exec_slip_bps,
        entry_cost_bps=entry_cost_bps,
        disc=disc,
        be_hours=be_hours,
        expected_hl_h=expected_hl_h,
        hl_to_be_ratio=hl_to_be_ratio,
    )
