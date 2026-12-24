"""Opening new pairs: the candidate loop and the open (or opportunity switch) of one pair."""

from __future__ import annotations

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.hip3.admission import admit_candidate
from hl_quant.apps.hip3.candidates import screen_candidate
from hl_quant.apps.hip3.closing import close_position
from hl_quant.apps.hip3.context import Flow, Hip3Candidate, Hip3Tick
from hl_quant.apps.hip3.pricing import _is_rfq_venue_market
from hl_quant.apps.hip3.sizing import price_books, size_candidate
from hl_quant.common.num import as_float
from hl_quant.data.uw_feed import get_borrow_fee_pct


def open_pair(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> Flow:
    """Open the pair, switching out the worst paid-back slot when all slots are taken."""
    admission = tk.admission
    cfg = tk.cfg
    max_margin_usd = tk.max_margin_usd
    opened_symbols = tk.opened_symbols
    positions = tk.positions
    reentry_pending = tk.reentry_pending
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    if cand.need_switch:
        paid_back_cands = [
            (b_k, b_p)
            for b_k, b_p in positions.items()
            if bool(b_p.get("payback_achieved")) and not b_p.get("split_margin_leg_liquidated")
        ]
        if not paid_back_cands:
            return Flow.STOP
        worst_base, worst_pos = min(
            paid_back_cands, key=lambda kv: float(kv[1].get("live_spread_apr_pct", 0.0))
        )
        uplift_apr = cand.persistent_apr - float(worst_pos.get("live_spread_apr_pct", 0.0))
        switch_slip = 0.0 if cand.use_alo_entry else (cand.l2_slip + 2.0)
        switch_cost_bps = cand.entry_fee_bps + float(worst_pos.get("entry_fee_bps", 0.6)) + switch_slip
        switch_hourly_bps = max(0.0, uplift_apr * (1.0 - cand.disc)) / (hip3.HOURS_PER_YEAR * 100.0) * 1e4
        switch_be_h = (switch_cost_bps / switch_hourly_bps) if switch_hourly_bps > 1e-9 else float("inf")
        worst_margin = float(worst_pos.get("margin_locked_usd", 0.0))
        if (
            uplift_apr < cfg.switch_uplift_apr_pct
            or switch_be_h > cfg.switch_max_payback_hours
            or (tk.used_margin - worst_margin + cand.pair_margin) > max_margin_usd + 1e-6
        ):
            return Flow.SKIP
        if not close_position(tk, worst_base, f"opportunity_switch(+{uplift_apr:.1f}%->{opp.base_symbol})"):
            return Flow.SKIP
        tk.used_margin -= worst_margin
        tk.has_paid_back_slot = any(
            bool(p.get("payback_achieved")) and not p.get("split_margin_leg_liquidated")
            for p in positions.values()
        )

    entry_cost_bps = cand.entry_fee_bps + cand.exec_slip_bps
    entry_cost_usd = cand.leg_notional * entry_cost_bps * 1e-4
    tk.tick_costs_usd += entry_cost_usd
    tk.used_margin += cand.pair_margin

    positions[opp.base_symbol] = {
        **(admission.open() if admission else {}),
        "base_symbol": opp.base_symbol,
        "short_symbol": opp.short_symbol,
        "long_symbol": opp.long_symbol,
        "direction": f"Short {opp.short_symbol} / Long {opp.long_symbol}",
        "short_dex": opp.short_dex,
        "long_dex": opp.long_dex,
        "short_funding_interval_hours": float(getattr(cand.s_mkt, "funding_interval_h", 1.0) or 1.0),
        "long_funding_interval_hours": float(getattr(cand.l_mkt, "funding_interval_h", 1.0) or 1.0),
        "short_next_funding_ms": getattr(cand.s_mkt, "next_funding_ms", None),
        "long_next_funding_ms": getattr(cand.l_mkt, "next_funding_ms", None),
        "discrete_short_settlement": bool(
            _is_rfq_venue_market(cand.s_mkt) or float(getattr(cand.s_mkt, "funding_interval_h", 1.0) or 1.0) > 1.0
        ),
        "discrete_long_settlement": bool(
            _is_rfq_venue_market(cand.l_mkt) or float(getattr(cand.l_mkt, "funding_interval_h", 1.0) or 1.0) > 1.0
        ),
        "last_short_funding_rate_h": as_float(cand.s_mkt.funding_rate_h, 0.0),
        "last_long_funding_rate_h": as_float(cand.l_mkt.funding_rate_h, 0.0),
        "both_growth_mode": bool(opp.both_growth_mode),
        "any_only_isolated": bool(opp.any_only_isolated),
        "margin_mode": "isolated" if opp.any_only_isolated else "cross",
        "entry_mode": "soft_persistence_starter" if cand.soft_persistence_starter_used else "standard",
        "slot_scale": cand.eff_slot_scale,
        "execution_tif": cand.entry_tif,
        "limit_px": cand.entry_short_limit_px,
        "entry_short_limit_px": cand.entry_short_limit_px,
        "entry_long_limit_px": cand.entry_long_limit_px,
        "post_only_safe": cand.entry_alo_post_only_safe,
        "entry_alo_fill_prob": cand.entry_alo_fill_prob,
        "leg_notional_usd": cand.leg_notional,
        "short_qty": round(cand.leg_notional / cand.s_mkt.mark_px, 8) if cand.s_mkt.mark_px > 0 else 0.0,
        "long_qty": round(cand.leg_notional / cand.l_mkt.mark_px, 8) if cand.l_mkt.mark_px > 0 else 0.0,
        "short_notional_usd": cand.leg_notional,
        "long_notional_usd": cand.leg_notional,
        "net_delta_usd": 0.0,
        "margin_locked_usd": cand.pair_margin,
        "per_leg_leverage": cfg.per_leg_leverage,
        "opened_ms": ts_ms,
        "last_accrual_ms": ts_ms,
        "hours_held": 0.0,
        "entry_short_px": cand.s_mkt.mark_px,
        "entry_long_px": cand.l_mkt.mark_px,
        "last_short_px": cand.s_mkt.mark_px,
        "last_long_px": cand.l_mkt.mark_px,
        "entry_spread_apr_pct": opp.spread_apr_pct,
        "live_spread_apr_pct": opp.spread_apr_pct,
        "ewma_24h_apr_at_entry": round(float(cand.ewma_apr), 4),
        "ewma_spread_apr_pct": round(float(cand.ewma_apr), 4),
        # Return on the 2 * N / L margin locked across both DEXs: spread * L / 2.
        "net_apr_split_margin_pct": round(opp.spread_apr_pct * cfg.per_leg_leverage / 2.0, 2),
        "entry_oracle_div_bps": opp.oracle_divergence_bps,
        "live_oracle_div_bps": opp.oracle_divergence_bps,
        "entry_fee_bps": round(cand.entry_fee_bps, 2),
        "entry_alo_adverse_bps": round(cand.exec_slip_bps, 4) if cand.use_alo_entry else 0.0,
        "entry_l2_slip_bps": round(cand.l2_slip, 2),
        "entry_exec_basis_bps": round(cand.exec_basis, 2),
        "entry_credited_basis_bps": round(cand.credited_basis, 2),
        "live_mark_basis_bps": opp.mark_basis_bps,
        "entry_payback_hours": round(cand.be_hours, 1),
        "entry_expected_half_life_hours": round(cand.expected_hl_h, 2),
        "entry_hl_to_breakeven_ratio": round(cand.hl_to_be_ratio, 3),
        "entry_cost_usd": round(entry_cost_usd, 4),
        "cum_cost_usd": round(entry_cost_usd, 4),
        "cum_funding_usd": 0.0,
        "cum_short_funding_usd": 0.0,
        "cum_long_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": round(-entry_cost_usd, 4),
        "payback_achieved": False,
        "clean_streak": cand.eff_streak,
        "missing_quote_ticks": 0,
    }
    if tk.uw_snapshot is not None:
        entry_borrow = get_borrow_fee_pct(tk.uw_snapshot, opp.base_symbol)
        if entry_borrow is not None:
            positions[opp.base_symbol]["entry_uw_borrow_fee_pct"] = round(float(entry_borrow), 3)
    opened_symbols.append(opp.base_symbol)
    reentry_pending.discard(opp.base_symbol)
    trade_rows.append(
        {
            "ts_ms": ts_ms,
            "action": "OPEN",
            "min_payback_hours_at_entry": round(cand.be_hours, 1),
            "exit_reason": "",
            "base_symbol": opp.base_symbol,
            "short_symbol": opp.short_symbol,
            "long_symbol": opp.long_symbol,
            "any_only_isolated": bool(opp.any_only_isolated),
            "both_growth_mode": bool(opp.both_growth_mode),
            "entry_mode": "soft_persistence_starter" if cand.soft_persistence_starter_used else "standard",
            "slot_scale": cand.eff_slot_scale,
            "execution_tif": cand.entry_tif,
            "limit_px": cand.entry_short_limit_px,
            "entry_short_limit_px": cand.entry_short_limit_px,
            "entry_long_limit_px": cand.entry_long_limit_px,
            "post_only_safe": cand.entry_alo_post_only_safe,
            "leg_notional_usd": cand.leg_notional,
            "margin_locked_usd": cand.pair_margin,
            "spread_apr_pct": opp.spread_apr_pct,
            "oracle_div_bps": opp.oracle_divergence_bps,
            "l2_slip_bps": round(cand.l2_slip, 2),
            "cost_usd": round(entry_cost_usd, 4),
            "hours_held": 0.0,
            "final_net_pnl_usd": round(-entry_cost_usd, 4),
        }
    )
    return Flow.NEXT


def allocate_pairs(tk: Hip3Tick) -> None:
    """4. Open qualified new pairs within slot and split-margin limits."""
    cfg = tk.cfg
    exit_only = stop_entries(tk.state, tk.state_dir, tk.ts_ms) or tk.exit_only
    nav_guard_triggered = tk.nav_guard_triggered
    opps = tk.opps
    positions = tk.positions
    state = tk.state
    tick_funding_usd = tk.tick_funding_usd
    tick_idle_yield_usd = tk.tick_idle_yield_usd
    # 4. Open qualified new pairs within slot & split-margin limits
    opened_symbols: list[str] = []
    tk.opened_symbols = opened_symbols
    gated_stats = {
        "skipped_oracle": 0,
        "skipped_oracle_median": 0,
        "skipped_isolated": 0,
        "skipped_streak": 0,
        "skipped_l2_slip": 0,
        "skipped_basis": 0,
        "skipped_basis_source": 0,
        "skipped_payback": 0,
        "skipped_half_life": 0,
        "skipped_alo_safety": 0,
        "skipped_margin": 0,
        "skipped_ewma": 0,
        "skipped_premium_contradiction": 0,
        "skipped_growth_mode": 0,
        "skipped_oi": 0,
        "skipped_protective_cooldown": 0,
    }
    tk.gated_stats = gated_stats
    est_equity = float(state["equity_usd"]) + tick_funding_usd + tk.tick_basis_mtm_usd + tick_idle_yield_usd - tk.tick_costs_usd
    tk.used_margin = sum(float(p.get("margin_locked_usd", 0.0)) for p in positions.values())
    max_margin_usd = max(0.0, est_equity * cfg.max_margin_utilization)
    tk.max_margin_usd = max_margin_usd
    tk.has_paid_back_slot = any(
        bool(p.get("payback_achieved")) and not p.get("split_margin_leg_liquidated")
        for p in positions.values()
    )

    tk.ranked_opps = opps
    if (cfg.basis_mean_reversion_weight > 0.0 or (cfg.enable_uw_borrow_filter and tk.uw_snapshot is not None and cfg.uw_borrow_rank_penalty_mult > 0.0)) and opps:
        w_bmr = max(0.0, float(cfg.basis_mean_reversion_weight))
        w_bor = max(0.0, float(cfg.uw_borrow_rank_penalty_mult)) if (cfg.enable_uw_borrow_filter and tk.uw_snapshot is not None) else 0.0

        def _rank_key(o: hip3.Hip3CrossBuilderOpp) -> float:
            score = float(o.spread_apr_pct)
            if w_bmr > 0.0:
                score += w_bmr * min(50.0, max(0.0, float(o.mark_basis_bps) - abs(float(o.oracle_divergence_bps))))
            if w_bor > 0.0:
                bf = get_borrow_fee_pct(tk.uw_snapshot, o.base_symbol)
                if bf is not None and bf > 0.0:
                    score -= w_bor * bf
            return -score

        tk.ranked_opps = sorted(opps, key=_rank_key)

    for opp in (tk.ranked_opps if (not exit_only and not nav_guard_triggered) else []):
        cand = Hip3Candidate()
        flow = Flow.NEXT
        for step in ENTRY_STEPS:
            flow = step(tk, cand, opp)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


# Former body of the candidate loop, in order; each step returns ``Flow``.
ENTRY_STEPS = (screen_candidate, size_candidate, price_books, admit_candidate, open_pair)
