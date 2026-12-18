"""Entry economics of one candidate: maker quotes, fees, breakeven, half-life and ROE gates."""

from __future__ import annotations

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant.alpha.carry.entry_economics import net_locked_roe
from hl_quant.apps.hip3.context import Flow, Hip3Candidate, Hip3Tick
from hl_quant.apps.hip3.pricing import (
    _book_half_spread_bps,
    _leg_fee_bps,
    _leg_rfq_vwap_slip_bps,
    estimate_carry_half_life_hours,
)
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.hl_payback import compute_carry_net_roe_apr, resolve_live_reserve_benchmark_apr


def admit_candidate(tk: Hip3Tick, cand: Hip3Candidate, opp: hip3.Hip3CrossBuilderOpp) -> Flow:
    """Fees and payback gates after the book check."""
    admission = tk.admission
    apr_hist_by_key = tk.apr_hist_by_key
    cfg = tk.cfg
    compute_passive_execution_quote = tk.compute_passive_execution_quote
    eff_hip3_data_root = tk.eff_hip3_data_root
    gated_stats = tk.gated_stats
    state = tk.state
    ts_ms = tk.ts_ms
    cand.entry_short_limit_px = None
    cand.entry_long_limit_px = None
    cand.entry_alo_post_only_safe = True
    cand.entry_alo_fill_prob = None
    if cand.use_alo_entry:
        s_q = (
            None
            if cand.s_is_rfq
            else (
                cand.s_q_pre
                or compute_passive_execution_quote(
                    opp.short_symbol,
                    "sell",
                    l2_book=cand.raw_s_book,
                    mid_px=cand.s_mkt.mark_px,
                    notional_usd=cand.l2_eval_clip,
                    growth_mode=cand.s_mkt.growth_mode,
                    maker_fee_bps=_leg_fee_bps(cand.s_mkt, use_taker=False),
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=False,
                    now_ms=ts_ms,
                )
            )
        )
        l_q = (
            None
            if cand.l_is_rfq
            else (
                cand.l_q_pre
                or compute_passive_execution_quote(
                    opp.long_symbol,
                    "buy",
                    l2_book=cand.raw_l_book,
                    mid_px=cand.l_mkt.mark_px,
                    notional_usd=cand.l2_eval_clip,
                    growth_mode=cand.l_mkt.growth_mode,
                    maker_fee_bps=_leg_fee_bps(cand.l_mkt, use_taker=False),
                    urgency=cfg.passive_urgency,
                    horizon_sec=cfg.passive_horizon_sec,
                    reduce_only=False,
                    now_ms=ts_ms,
                )
            )
        )
        s_ok = cand.s_is_rfq or (s_q is not None and s_q.post_only_safe and s_q.halt_reason is None)
        l_ok = cand.l_is_rfq or (l_q is not None and l_q.post_only_safe and l_q.halt_reason is None)
        if (not s_ok) or (not l_ok):
            gated_stats["skipped_alo_safety"] += 1
            s_det = "rfq" if s_q is None else f"{s_q.post_only_safe}/{s_q.halt_reason}"
            l_det = "rfq" if l_q is None else f"{l_q.post_only_safe}/{l_q.halt_reason}"
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=opp.spread_apr_pct,
                reason="alo_safety",
                detail=f"s={s_det},l={l_det}",
                direction=cand.opp_dir,
            )
            return Flow.SKIP
        cand.entry_fee_bps = (
            (_leg_fee_bps(cand.s_mkt, use_taker=True) if s_q is None else float(s_q.maker_fee_bps))
            + (_leg_fee_bps(cand.l_mkt, use_taker=True) if l_q is None else float(l_q.maker_fee_bps))
        )
        s_entry_slip = (
            _leg_rfq_vwap_slip_bps(cand.raw_s_book, side="sell", clip_usd=cand.l2_eval_clip)
            if s_q is None
            else (
                cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(cand.raw_s_book)
                if cfg.alo_adverse_selection_half_spread_mult > 0.0
                else 0.0
            )
        )
        l_entry_slip = (
            _leg_rfq_vwap_slip_bps(cand.raw_l_book, side="buy", clip_usd=cand.l2_eval_clip)
            if l_q is None
            else (
                cfg.alo_adverse_selection_half_spread_mult * _book_half_spread_bps(cand.raw_l_book)
                if cfg.alo_adverse_selection_half_spread_mult > 0.0
                else 0.0
            )
        )
        cand.exec_slip_bps = round(s_entry_slip + l_entry_slip, 4)
        cand.entry_tif = "Alo"
        cand.entry_short_limit_px = None if s_q is None else s_q.limit_px
        cand.entry_long_limit_px = None if l_q is None else l_q.limit_px
        fill_probs = [
            float(q.fill_prob_est) for q in (s_q, l_q) if q is not None
        ]
        cand.entry_alo_fill_prob = round(min(fill_probs), 4) if fill_probs else 1.0
    else:
        cand.entry_fee_bps = _leg_fee_bps(cand.s_mkt, use_taker=True) + _leg_fee_bps(
            cand.l_mkt, use_taker=True
        )
        cand.exec_slip_bps = float(cand.l2_slip)
        cand.entry_tif = "Ioc"
        cand.entry_short_limit_px = None
        cand.entry_long_limit_px = None
        cand.entry_alo_post_only_safe = False

    rt_fee_bps = 2.0 * cand.entry_fee_bps
    if cfg.credit_entry_basis_in_breakeven:
        eff_exec_basis = (0.5 * cand.credited_basis) if cand.credited_basis > 0 else cand.credited_basis
        basis_credit = min(max(float(eff_exec_basis), -50.0), cand.entry_fee_bps)
        est_rt_cost_bps = max(1.0, rt_fee_bps + 1.0 * cand.exec_slip_bps - basis_credit)
    else:
        adverse_basis = min(0.0, float(cand.credited_basis))
        est_rt_cost_bps = max(1.0, rt_fee_bps + 2.0 * cand.exec_slip_bps - max(-50.0, adverse_basis))
    cand.disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
    cand.persistent_apr = min(opp.spread_apr_pct, cand.ewma_apr) if admission else opp.spread_apr_pct
    eff_spread_apr = max(0.0, cand.persistent_apr * (1.0 - cand.disc))
    hourly_bps = eff_spread_apr / (hip3.HOURS_PER_YEAR * 100.0) * 1e4
    cand.be_hours = (est_rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")
    if cand.be_hours > cfg.max_payback_hours:
        gated_stats["skipped_payback"] += 1
        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hip3", apr_pct=opp.spread_apr_pct, reason="payback_gate", detail=f"be={cand.be_hours:.1f}h", direction=cand.opp_dir)
        return Flow.SKIP
    cand.expected_hl_h = estimate_carry_half_life_hours(
        apr_hist_by_key.get(cand.key) or [],
        spread_apr=opp.spread_apr_pct,
        ewma_apr=cand.ewma_apr,
        default_half_life_hours=cfg.default_expected_half_life_hours,
        min_samples=cfg.half_life_min_samples,
        explicit_half_life_hours=getattr(opp, "expected_half_life_hours", None),
        shrink_short_samples=cfg.shrink_short_half_life,
        entry_apr_pct=cfg.entry_apr_pct,
    )
    if cand.soft_persistence_starter_used:
        starter_locked_cap = max(1.0, 2.0 * (cand.leg_notional / max(cfg.per_leg_leverage, 1.0)))
        starter_net_roe = compute_carry_net_roe_apr(
            spread_apr_pct=min(float(opp.spread_apr_pct), cand.ewma_apr) if cand.ewma_apr > 0.0 else float(opp.spread_apr_pct),
            leg_notional_usd=cand.leg_notional,
            total_locked_capital_usd=starter_locked_cap,
            rt_cost_bps=est_rt_cost_bps,
            amort_days=cfg.roe_hurdle_amort_days,
        )
        if starter_net_roe < 0.0:
            gated_stats["skipped_streak"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=opp.spread_apr_pct,
                reason="persistence",
                detail=f"soft_persistence_neg_net_carry({starter_net_roe:.2f}%)",
                direction=cand.opp_dir,
            )
            return Flow.SKIP
    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0:
        total_locked_capital_usd = 2.0 * (cand.leg_notional / max(cfg.per_leg_leverage, 1.0))
        if admission:
            expected_net_roe_apr = net_locked_roe(
                spread_apr_pct=eff_spread_apr, cost_bps=est_rt_cost_bps,
                horizon_hours=min(cand.expected_hl_h, cfg.max_payback_hours, cfg.roe_hurdle_amort_days * 24),
                margin_fraction=total_locked_capital_usd / max(cand.leg_notional, 1e-9),
            )
        else:
            expected_net_roe_apr = compute_carry_net_roe_apr(
                spread_apr_pct=opp.spread_apr_pct,
                leg_notional_usd=cand.leg_notional,
                total_locked_capital_usd=total_locked_capital_usd,
                rt_cost_bps=est_rt_cost_bps,
                amort_days=cfg.roe_hurdle_amort_days,
            )
        reserve_bench = (
            float(cfg.reserve_benchmark_apr_pct)
            if cfg.reserve_benchmark_apr_pct > 0.0
            else resolve_live_reserve_benchmark_apr(
                eff_hip3_data_root,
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
                symbol=opp.base_symbol,
                venue="hip3",
                apr_pct=expected_net_roe_apr,
                reason="roe_hurdle",
                detail=f"net_roe={expected_net_roe_apr:.2f}%<hurdle={roe_hurdle_apr:.2f}%",
                direction=cand.opp_dir,
            )
            return Flow.SKIP
    cand.hl_to_be_ratio = cand.expected_hl_h / max(cand.be_hours, 1e-6)
    if cfg.min_half_life_to_breakeven_ratio > 0.0 and cand.hl_to_be_ratio < cfg.min_half_life_to_breakeven_ratio:
        gated_stats["skipped_half_life"] += 1
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol=opp.base_symbol,
            venue="hip3",
            apr_pct=opp.spread_apr_pct,
            reason="half_life_gate",
            detail=f"hl={cand.expected_hl_h:.1f}h/be={cand.be_hours:.1f}h={cand.hl_to_be_ratio:.2f}<{cfg.min_half_life_to_breakeven_ratio:.2f}",
            direction=cand.opp_dir,
        )
        return Flow.SKIP
    return Flow.NEXT
