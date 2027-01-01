"""Gate rotations, reversals and emergency reductions before booking trades."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.config import logger
from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct
from hl_quant.autopilot.rebalance_costs import RebalanceCosts, RotationQuote
from hl_quant.autopilot.rebalance_plan import PlannedTransfers, RebalanceBands
from hl_quant.autopilot.regime_shift_guard import evaluate_non_protective_regime_shift_gate
from hl_quant.autopilot.risk_budget import XS
from hl_quant.autopilot.sleeve_quality import _sleeve_health_baseline_equity_usd
from hl_quant.autopilot.tick_inputs import _ALPHA_SLEEVES, TickContext
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int
from hl_quant.portfolio.sleeve_trades import (
    MIN_SLEEVE_TRADE_WEIGHT,
    REVERSAL_GUARD_HOURS,
    is_regime_shift,
    recent_sleeve_trades,
    rotation_shift_pct,
    traded_within,
)


# How far over the volatility target the held XS baskets may drift before they are cut back to it.
XS_VOL_TOLERANCE = 0.10
# How far over its evidence weight a sleeve may stand: a quarter of that weight, and at least 1% of NAV. One new day moves
# the t-statistic of a month-old track by about 0.2, a tenth of the sleeve's whole weight. A smaller band trades that noise.
EVIDENCE_TOLERANCE = 0.25
EVIDENCE_MIN_EXCESS = 0.01


@dataclass(frozen=True, slots=True)
class RebalanceDecision:
    """Rotation decision after reversal guard, carry hurdle and mandatory reductions."""

    recent_trades: dict[str, dict[str, int]]
    normal_rebal_due: bool
    derisk_blocked_payback_donors: set[str]
    derisk_blocked_payback_only: bool
    should_rebalance: bool
    rebalance_skip_reason: str
    # Why a risk rule of the allocator sold ``derisk_blocked_payback_donors`` on its own, empty when none did.
    risk_cut_reason: str = ""


def _below_reserve_donors(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    actual_weights: dict[str, float],
    planned_exec_weights: dict[str, float],
) -> frozenset[str]:
    """Over-target alpha/carry sleeves whose expected net APR is below the Tier-0 reserve yield.

    A derisk-only rebalance moves such a donor's excess into the reserve, which earns more than the donor
    is expected to, so it pays back even while the full rotation (into another destination) does not.
    """
    if not ctx.cfg.derisk_below_reserve_donors:
        return frozenset()
    if ctx.pause_reserve_accrual or (ctx.sleeves.get("tier0_lending_reserve") or {}).get("reserve_blocked"):
        return frozenset()  # proceeds would sit in uninvested cash, not in a higher-yield reserve
    tier0_apr = as_float(allocation.cta.tier0_apr_cta, 0.0)
    if tier0_apr <= 0.0:
        return frozenset()
    out: set[str] = set()
    for sk in _ALPHA_SLEEVES:
        if sk not in ctx.sleeves:
            continue
        act_sk = max(0.0, as_float(actual_weights.get(sk), 0.0))
        tgt_sk = max(0.0, as_float(planned_exec_weights.get(sk), 0.0))
        if act_sk <= tgt_sk + 0.005:
            continue
        if estimate_sleeve_expected_apr_pct(sk, ctx.sleeves, cfg=ctx.cfg, tier0_apr_pct=tier0_apr) < tier0_apr:
            out.add(sk)
    return frozenset(out)


def _risk_cuts(
    ctx: TickContext, allocation: AllocationSnapshot, actual_weights: dict[str, float], planned_exec_weights: dict[str, float]
) -> dict[str, str]:
    """Sleeves held above a weight that a risk rule of the allocator cut, with the rule.

    Selling a book that is expected to earn 45% into a 5% reserve never pays back, so the payback gate would keep
    exactly the position the rule wants smaller. Like the trims of a coin limit these cuts skip the gate, the
    deadband and the cooldown, touch only the sleeves of the rule, and leave ordinary noise alone.
    """
    over = {k: v - planned_exec_weights.get(k, 0.0) for k, v in actual_weights.items()}
    cuts: dict[str, str] = {}
    record = allocation.model.evidence_allocation
    # A strategy taken off the portfolio's list leaves at any size, not only when it is small enough for the tail sweep.
    selection = getattr(ctx.risk_policy, "selection", None)
    if selection is not None:
        cuts.update({
            k: "sleeve_removed"
            for k, excess in over.items()
            if excess > MIN_SLEEVE_TRADE_WEIGHT and k in _ALPHA_SLEEVES and not selection.admits(k)
        })
    # Without this cut a weight by evidence could only grow: purchases pass the payback gate, sales never do.
    for k, share in dict_or_empty(dict_or_empty(record.get("evidence")).get("share")).items():
        excess = over.get(k, 0.0)
        if (
            as_float(share, 1.0) < 1.0
            and excess > max(EVIDENCE_MIN_EXCESS, planned_exec_weights.get(k, 0.0) * EVIDENCE_TOLERANCE)
        ):
            cuts[k] = "evidence_weight"
    vol_scale = min(
        as_float(record.get("vol_scale"), 1.0), as_float(dict_or_empty(record.get("holdings_vol")).get("scale"), 1.0)
    )
    held_xs = sum(actual_weights.get(k, 0.0) for k in XS)
    planned_xs = sum(planned_exec_weights.get(k, 0.0) for k in XS)
    # The scaled weights sit on the volatility target, so the excess of weight is the excess of volatility.
    if (
        vol_scale < 1.0
        and held_xs > planned_xs * (1.0 + XS_VOL_TOLERANCE)
        and held_xs - planned_xs > MIN_SLEEVE_TRADE_WEIGHT
    ):
        cuts.update({k: "volatility_target" for k in XS if over.get(k, 0.0) > 1e-4})
    cuts.update(
        {k: "drawdown_brake" for k in allocation.model.dd_halved if over.get(k, 0.0) > MIN_SLEEVE_TRADE_WEIGHT}
    )
    return cuts


def _decide_rebalance(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    bands: RebalanceBands,
    plan: PlannedTransfers,
    quote: RotationQuote,
) -> RebalanceDecision:
    book = allocation.book
    breaches = allocation.breaches
    limits = allocation.limits
    eff_rebal_cooldown_ok = quote.eff_rebal_cooldown_ok
    state = ctx.state
    is_initial = book.is_initial
    actual_weights = limits.actual_weights
    hard_breach = breaches.hard_breach
    exec_target_weights = bands.exec_target_weights
    hours_since_last_rebal = bands.hours_since_last_rebal
    planned_exec_weights = plan.planned_exec_weights
    eff_deadband_triggered = quote.eff_deadband_triggered
    recent_trades = recent_sleeve_trades(
        state, last_rebal_ms=bands.last_rebal_ms, now_ms=ctx.ts_ms, journal=None if is_initial else ctx.rebal_path
    )

    def _undoes_recent_trade(planned: dict[str, float], hours: float, sales: tuple[str, ...]) -> bool:
        """True when a sleeve would be bought within ``hours`` of a sale (``sales``), or sold within them of a purchase."""
        for dk, traded in recent_trades.items():
            cur_d = planned.get(dk, 0.0) - actual_weights.get(dk, 0.0)
            if abs(cur_d) >= MIN_SLEEVE_TRADE_WEIGHT and any(
                traded_within(traded, side, ctx.ts_ms, hours) for side in (sales if cur_d > 0.0 else ("buy",))
            ):
                return True
        return False

    # Safe asymmetric policy-floor / newly activated sleeve fast-path (>=6h, non-reversing within 12h, <=1d payback, >=5x 7d gain/cost)
    eff_fp_uplift_d = (
        quote.point_delta_expected_daily_net_carry_usd
        if quote.policy_floor_cold_start_payback_override
        else quote.delta_expected_daily_net_carry_usd
    )
    eff_fp_payback_d = (
        round(quote.est_rebal_cost_usd / eff_fp_uplift_d, 2)
        if (quote.est_rebal_cost_usd > 0.01 and eff_fp_uplift_d > 1e-9)
        else quote.rebalance_payback_days_est
    )
    if (
        ctx.cfg.enable_policy_floor_fast_path
        and not is_initial
        and not hard_breach
        and not eff_rebal_cooldown_ok
        and eff_deadband_triggered
        and quote.rebal_payback_ok
        and (hours_since_last_rebal is None or hours_since_last_rebal >= 6.0)
        and eff_fp_uplift_d > 0.0
    ):
        fp_cost_ok = quote.est_rebal_cost_usd <= 0.01 or (
            eff_fp_payback_d is not None
            and eff_fp_payback_d <= 1.0
            and (7.0 * eff_fp_uplift_d) >= (5.0 * quote.est_rebal_cost_usd)
        )
        reverses_recent = _undoes_recent_trade(exec_target_weights, 12.0, ("sell", "trim"))
        cta_floor_eff = min(ctx.cfg.min_crisis_cta_floor_weight, ctx.cfg.max_directional_weight)
        cta_under_floor = (
            allocation.holdings.cta_active_now
            and cta_floor_eff > 0.0
            and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff - 0.01
            and exec_target_weights.get("crisis_cta", 0.0) >= actual_weights.get("crisis_cta", 0.0) + 0.01
        )
        new_alpha_deploy = any(
            (actual_weights.get(k, 0.0) <= 0.005 and exec_target_weights.get(k, 0.0) >= 0.03)
            or (
                quote.policy_floor_cold_start_payback_override
                and (allocation.model.post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                and actual_weights.get(k, 0.0) < 0.5 * allocation.model.post_ewma_floors.get(k, 0.0)
                and exec_target_weights.get(k, 0.0) >= actual_weights.get(k, 0.0) + 0.03
            )
            for k in _ALPHA_SLEEVES
        )
        if fp_cost_ok and (not reverses_recent) and (cta_under_floor or new_alpha_deploy):
            eff_rebal_cooldown_ok = True

    # Universal anti-ping-pong reversal guard: never undo a sleeve's planned trade within REVERSAL_GUARD_HOURS on
    # weight_drift. A sleeve cut by a risk limit is held back alone (rebalance_plan), so the rest can still move.
    reverses_within_6h = not is_initial and _undoes_recent_trade(planned_exec_weights, REVERSAL_GUARD_HOURS, ("sell",))
    # Block reversing a paid Yield Stack purchase into a paid sale for 24h (while keeping
    # the 6h window for re-entry from uninvested cash).
    if not is_initial and ctx.cfg.yield_stack_rebalance_cost_bps > 0.0:
        cur_ys_d = planned_exec_weights.get("hyperevm_yield_stack", 0.0) - actual_weights.get("hyperevm_yield_stack", 0.0)
        if cur_ys_d <= -MIN_SLEEVE_TRADE_WEIGHT and traded_within(
            recent_trades.get("hyperevm_yield_stack", {}), "buy", ctx.ts_ms, 24.0
        ):
            reverses_within_6h = True
    if plan.held_after_trim:
        # What is left of the plan without the held sleeves must be worth a rebalance (and its cooldown) by itself.
        left = [abs(planned_exec_weights.get(k, 0.0) - actual_weights.get(k, 0.0)) * 100.0 for k in planned_exec_weights]
        l1_band = bands.effective_l1_deadband_pct
        if max(left, default=0.0) < quote.eff_deadband_pct and (l1_band <= 0.0 or sum(left) < l1_band):
            reverses_within_6h = True
    if reverses_within_6h and not hard_breach:
        eff_rebal_cooldown_ok = False

    normal_rebal_due = (
        (not ctx.cb_halted) and eff_rebal_cooldown_ok and quote.rebal_payback_ok and eff_deadband_triggered
    )

    # Non-protective regime_shift payback & cooldown guard (never blocks protective or de-risk exits).
    regime_shift_blocked_reason = ""
    if (
        ctx.cfg.enable_regime_shift_guard
        and normal_rebal_due
        and not is_initial
        and not hard_breach
        and not ctx.cb_halted
        and not limits.budget_breach
    ):
        opt_jump, nav_drift = rotation_shift_pct(
            state,
            actual_weights,
            planned_exec_weights,
            target_jump_pct=limits.optimizer_target_jump_pct,
            nav_drift_pct=allocation.holdings.market_nav_drift_pct,
        )
        hours_since_flip: float | None = None
        last_rs_ms = as_int(state.get("last_regime_shift_ms"), 0)
        if last_rs_ms <= 0 and ctx.rebal_path.is_file():
            try:
                _rb_df_rs = pd.read_parquet(ctx.rebal_path)
                if not _rb_df_rs.empty and "trigger_reason" in _rb_df_rs.columns:
                    _rs_rows = _rb_df_rs[
                        (_rb_df_rs["trigger_reason"] == "regime_shift") & (_rb_df_rs["reason"] != "paper_risk_budget")
                    ]
                    if not _rs_rows.empty:
                        last_rs_ms = as_int(_rs_rows.iloc[-1].get("tick_ms"), 0)
            except Exception as exc:
                logger.debug("regime_shift history lookup skipped: %s", exc)
        if last_rs_ms > 0 and ctx.ts_ms > 0:
            hours_since_flip = max(0.0, (ctx.ts_ms - last_rs_ms) / 3_600_000.0)
        est_turnover_usd = (
            0.5
            * sum(
                abs(planned_exec_weights.get(k, 0.0) - actual_weights.get(k, 0.0))
                for k in sorted(set(planned_exec_weights) | set(actual_weights))
            )
            * max(0.0, as_float(allocation.holdings.gross_before_rebal, 0.0))
        )
        shifted = is_regime_shift(opt_jump, nav_drift, deadband_pct=ctx.cfg.rebalance_deadband_pct)
        gate_res = evaluate_non_protective_regime_shift_gate(
            trigger_reason="regime_shift" if shifted else "drift_band_breach",
            est_cost_usd=quote.est_rebal_cost_usd,
            turnover_usd=est_turnover_usd,
            delta_expected_daily_net_carry_usd=quote.delta_expected_daily_net_carry_usd,
            hours_since_last_regime_flip=hours_since_flip,
            is_initial=is_initial,
            cb_halted=ctx.cb_halted,
            min_high_cost_bps=ctx.cfg.regime_shift_guard_min_cost_bps,
            max_payback_days=ctx.cfg.regime_shift_guard_max_payback_days,
            min_cooldown_hours=ctx.cfg.regime_shift_guard_cooldown_hours,
        )
        if not gate_res.allowed:
            normal_rebal_due = False
            regime_shift_blocked_reason = gate_res.reason

    # Priority 1: Decouple de-risking from blocked re-investment ("clamp deadlock" fix).
    # When an active destination sleeve fails payback_hurdle_failed (or regime_shift_guard), unconditionally
    # de-risk over-target underwater / bleeding / zero-capped donor sleeves into Central Treasury reserves.
    derisk_blocked_payback_donors: set[str] = set()
    if (
        not is_initial
        and not book.nav_guard_triggered
        and not ctx.cb_halted
        and not hard_breach
        and not normal_rebal_due
        and eff_deadband_triggered
        and eff_rebal_cooldown_ok
        and (not quote.rebal_payback_ok or bool(regime_shift_blocked_reason))
    ):
        has_blocked_alpha_dest = any(
            planned_exec_weights.get(dk, 0.0) > actual_weights.get(dk, 0.0) + 0.005 for dk in _ALPHA_SLEEVES
        )
        has_fee_churn_donor = any(
            bool((ctx.sleeves.get(sk) or {}).get("fee_churn_warning", False))
            and max(0.0, as_float(actual_weights.get(sk), 0.0))
            > max(0.0, as_float(planned_exec_weights.get(sk), 0.0)) + 0.005
            for sk in _ALPHA_SLEEVES
        )
        below_reserve_donors = _below_reserve_donors(ctx, allocation, actual_weights, planned_exec_weights)
        if has_blocked_alpha_dest or has_fee_churn_donor or below_reserve_donors:
            for sk in _ALPHA_SLEEVES:
                act_sk = max(0.0, as_float(actual_weights.get(sk), 0.0))
                tgt_sk = max(0.0, as_float(planned_exec_weights.get(sk), 0.0))
                if act_sk <= tgt_sk + 0.005 or sk not in ctx.sleeves:
                    continue
                s_inf_dr = ctx.sleeves.get(sk) or {}
                base_eq_dr = _sleeve_health_baseline_equity_usd(
                    s_inf_dr, as_float(s_inf_dr.get("starting_capital_usd"), 0.0)
                )
                eq_dr = as_float(s_inf_dr.get("equity_usd"), base_eq_dr)
                underwater_dr = base_eq_dr > 0.0 and eq_dr < base_eq_dr * 0.999
                flat_idle_dr = (
                    as_int(s_inf_dr.get("positions_count"), 0) == 0
                    and as_float(s_inf_dr.get("deployed_frac"), 0.0) <= 1e-6
                )
                fee_churn_dr = bool(s_inf_dr.get("fee_churn_warning", False))
                is_degraded_donor = (
                    tgt_sk <= 1e-6
                    or as_float(breaches.tick_hard_caps.get(sk), 1.0) <= 1e-6
                    or sk in breaches.quarantined_sleeves_set
                    or as_float(breaches.cusum_budget_scales_tick.get(sk), 1.0) < 1.0 - 1e-6
                    or sk in limits.bleeding_scaleup_blocks
                    or underwater_dr
                    or flat_idle_dr
                    or fee_churn_dr
                    or sk in below_reserve_donors
                )
                if is_degraded_donor:
                    derisk_blocked_payback_donors.add(sk)
    risk_cuts: dict[str, str] = {}
    if not (is_initial or book.nav_guard_triggered or ctx.cb_halted or hard_breach or normal_rebal_due):
        risk_cuts = _risk_cuts(ctx, allocation, actual_weights, planned_exec_weights)
        derisk_blocked_payback_donors |= risk_cuts.keys()
    derisk_blocked_payback_only = bool(derisk_blocked_payback_donors)

    should_rebalance = (not book.nav_guard_triggered) and (not ctx.stop_only) and (
        (is_initial and not ctx.cb_halted)
        or normal_rebal_due
        or hard_breach
        or derisk_blocked_payback_only
        or limits.budget_breach
    )

    rebalance_skip_reason = ""
    if not should_rebalance and not is_initial:
        if book.nav_guard_triggered:
            rebalance_skip_reason = "nav_guard_triggered"
        elif ctx.stop_only:
            rebalance_skip_reason = "stale_prices_stop_only"
        elif bands.hlp_lockup_blocked_w > 1e-6 and bands.model_deadband_triggered and not eff_deadband_triggered:
            rebalance_skip_reason = "hlp_lockup_active"
        elif eff_deadband_triggered and ctx.cb_halted and not hard_breach:
            rebalance_skip_reason = "circuit_breaker_halted"
        elif eff_deadband_triggered and not eff_rebal_cooldown_ok and not hard_breach:
            rebalance_skip_reason = "cooldown_active"
        elif eff_deadband_triggered and eff_rebal_cooldown_ok and not quote.rebal_payback_ok and not hard_breach:
            rebalance_skip_reason = "payback_hurdle_failed"
        elif regime_shift_blocked_reason:
            rebalance_skip_reason = f"regime_shift_guard:{regime_shift_blocked_reason}"
    if rebalance_skip_reason:
        skip_counts_map = dict(state.get("rebalance_skip_counts") or {})
        skip_counts_map[rebalance_skip_reason] = as_int(skip_counts_map.get(rebalance_skip_reason), 0) + 1
        state["rebalance_skip_counts"] = skip_counts_map
    return RebalanceDecision(
        recent_trades=recent_trades,
        normal_rebal_due=normal_rebal_due,
        derisk_blocked_payback_donors=derisk_blocked_payback_donors,
        derisk_blocked_payback_only=derisk_blocked_payback_only,
        should_rebalance=should_rebalance,
        rebalance_skip_reason=rebalance_skip_reason,
        risk_cut_reason=min(risk_cuts.values(), default=""),
    )


@dataclass(frozen=True, slots=True)
class RebalanceProposal:
    """Decision and estimated costs used by the booking and reporting stages."""

    bands: RebalanceBands
    plan: PlannedTransfers
    costs: RebalanceCosts
    quote: RotationQuote
    decision: RebalanceDecision
