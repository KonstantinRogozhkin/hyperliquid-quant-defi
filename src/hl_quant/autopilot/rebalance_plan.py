"""Project executable weights, trading bands and per-sleeve step limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.autopilot.allocation_limits import AllocationSnapshot
from hl_quant.autopilot.allocation_targets import ModelTargets
from hl_quant.autopilot.config import (
    SLEEVE_CATEGORY,
    AutopilotConfig,
)
from hl_quant.autopilot.fund_valuation import FundHoldings
from hl_quant.autopilot.tick_inputs import _ALPHA_SLEEVES, TickContext
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS,
    _apply_hlp_lockup_constraint,
    _apply_single_step_unwind_cap,
)

# Sleeves `_apply_symmetric_step_clamp` never clamps: Tier-0 absorbs the clamped residual instead.
_STEP_CLAMP_EXEMPT_SLEEVES = frozenset({"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "uninvested_cash"})

_CASH_RESERVES = frozenset({"tier0_lending_reserve", "uninvested_cash"})
# A sleeve is not traded back within this many hours of the trade it would undo.
REVERSAL_GUARD_HOURS = 6.0
# Weight change (share of NAV) that counts as a trade of the sleeve.
MIN_SLEEVE_TRADE_WEIGHT = 0.005


def recent_sleeve_trades(state: dict[str, Any], *, last_rebal_ms: int) -> dict[str, dict[str, int]]:
    """When each sleeve was last bought, sold by a planned rebalance and cut by a risk limit (``buy`` / ``sell`` / ``trim``).

    Times are kept per sleeve: a risk cut does not move the portfolio's cooldown clock, so the last deltas and that
    clock can describe two different trades. A checkpoint from before the times were kept has only those two.
    """
    known = state.get("sleeve_trade_ms")
    if isinstance(known, dict):
        return {str(k): {side: as_int(ms) for side, ms in v.items()} for k, v in known.items() if isinstance(v, dict)}
    return book_sleeve_trades({}, dict_or_empty(state.get("last_rebalance_deltas")), ts_ms=last_rebal_ms, trim=False)


def book_sleeve_trades(
    known: dict[str, dict[str, int]], deltas: dict[str, Any], *, ts_ms: int, trim: bool
) -> dict[str, dict[str, int]]:
    """``known`` trade times with one more rebalance; ``trim`` when a risk limit made the sales, not the plan.

    The cash a risk cut frees is not a purchase of Tier-0: recorded as one, it would keep the next plan from
    using that cash.
    """
    out = {k: dict(v) for k, v in known.items()}
    for k, raw in deltas.items():
        delta = as_float(raw)
        if abs(delta) < MIN_SLEEVE_TRADE_WEIGHT or ts_ms <= 0 or (trim and k in _CASH_RESERVES):
            continue
        side = "buy" if delta > 0.0 else ("trim" if trim and k not in _STEP_CLAMP_EXEMPT_SLEEVES else "sell")
        out.setdefault(k, {})[side] = ts_ms
    return out


def traded_within(traded: dict[str, int], side: str, now_ms: int, hours: float) -> bool:
    at = as_int(traded.get(side))
    return at > 0 and (now_ms - at) < hours * 3_600_000.0


def _rebalance_step_limit_reason(
    sleeve: str,
    *,
    pre_rebal_weight: float,
    target_weight: float,
    max_single_step_unwind_frac: float,
    max_rebalance_step_weight: float,
) -> str | None:
    """Name the per-rebalance limit that kept ``sleeve`` above target on an executed rebalance.

    Two limits can stop a decrease short of target: the fractional single-step unwind cap
    (``max_single_step_unwind_frac < 1``) and the absolute symmetric step clamp
    (``max_rebalance_step_weight > 0``, 0.06 in prod). When both apply, the one that allows the
    smaller decrease is the binding one. Returns ``None`` when neither limit applies.
    """
    excess = max(0.0, pre_rebal_weight) - max(0.0, target_weight)
    allowed_drops: list[tuple[float, str]] = []
    if max_single_step_unwind_frac < 1.0:
        allowed_drops.append(
            (
                excess * max(0.0, max_single_step_unwind_frac),
                f"max_single_step_unwind_{int(round(max_single_step_unwind_frac * 100))}pct",
            )
        )
    if max_rebalance_step_weight > 0.0 and sleeve not in _STEP_CLAMP_EXEMPT_SLEEVES:
        step_cap = max(0.005, float(max_rebalance_step_weight))
        if excess > step_cap + 1e-9:
            allowed_drops.append((step_cap, f"max_rebalance_step_{int(round(step_cap * 100))}pct"))
    if not allowed_drops:
        return None
    return min(allowed_drops, key=lambda drop: drop[0])[1]


@dataclass(frozen=True, slots=True)
class RebalanceBands:
    """Executable weights, drift and cooldown after the HLP lockup waterfall."""

    exec_target_weights: dict[str, float]
    hlp_lockup_blocked_w: float
    l1_drift_pct: float
    max_drift_pct: float
    is_reserve_to_alpha: bool
    model_deadband_triggered: bool
    deadband_triggered: bool
    last_rebal_ms: int
    hours_since_last_rebal: float | None
    eff_jitter_h: float
    rebal_cooldown_ok: bool
    effective_deadband_pct: float
    effective_l1_deadband_pct: float


def _rebalance_bands(
    ctx: TickContext,
    allocation: AllocationSnapshot,
) -> RebalanceBands:
    holdings = allocation.holdings
    limits = allocation.limits
    cfg = ctx.cfg
    target_weights = limits.target_weights
    actual_weights = limits.actual_weights
    # Apply 96h HLP vault lockup on executable rebalance target (preserving unconstrained model target_weights)
    exec_target_weights, hlp_lockup_blocked_w = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=holdings.hlp_lockup_active,
        max_hlp_reserve_weight=allocation.model.eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=holdings.internal_hlp_share,
        locked_hlp_weight=holdings.locked_hlp_weight,
        min_crisis_cta_floor_weight=allocation.model.eff_cfg.min_crisis_cta_floor_weight,
        cta_active=holdings.cta_active_now,
        sleeve_expected_apr=holdings.lockup_expected_apr,
        zero_position_sleeves=holdings.lockup_zero_pos,
        min_tier0_floor_under_lockup=holdings.lockup_t0_floor,
    )

    if limits.budget:
        exec_target_weights = limits.budget.limit(exec_target_weights, limits.held)
    model_max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - target_weights[k]) * 100.0 for k in target_weights), default=0.0), 3
    )
    model_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - target_weights[k]) for k in target_weights) * 100.0, 3
    )
    max_drift_pct = round(
        max(
            (abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) * 100.0 for k in exec_target_weights), default=0.0
        ),
        3,
    )
    l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) for k in exec_target_weights) * 100.0, 3
    )
    _deploy_target_keys = (
        _ALPHA_SLEEVES
        + ("hlp_savings_reserve", "hyperevm_yield_stack")
        + (("crisis_cta",) if holdings.cta_active_now else ())
    )
    t0_outflow = max(
        0.0, actual_weights.get("tier0_lending_reserve", 0.0) - exec_target_weights.get("tier0_lending_reserve", 0.0)
    )
    deploy_increases = sum(
        max(0.0, exec_target_weights.get(k, 0.0) - actual_weights.get(k, 0.0)) for k in _deploy_target_keys
    )
    alpha_decreases = sum(
        max(0.0, actual_weights.get(k, 0.0) - exec_target_weights.get(k, 0.0))
        for k in _ALPHA_SLEEVES
        if SLEEVE_CATEGORY.get(k) != "ED"
        and not (
            exec_target_weights.get(k, 0.0) <= 1e-6
            and int(as_float((ctx.sleeves.get(k) or {}).get("positions_count"), 0.0)) == 0
        )
    )
    _t0_deadband_w = (
        max(0.005, float(cfg.reserve_to_alpha_deadband_pct) / 100.0)
        if cfg.reserve_to_alpha_deadband_pct > 0.0
        else 0.005
    )
    t0_over_cap = cfg.max_tier0_reserve_weight < 0.999 and actual_weights.get("tier0_lending_reserve", 0.0) > (
        cfg.max_tier0_reserve_weight + _t0_deadband_w
    )
    is_reserve_to_alpha = (
        (not allocation.book.is_initial)
        and (t0_outflow >= _t0_deadband_w)
        and (deploy_increases > 0.005)
        and (
            alpha_decreases <= 0.005
            or (
                t0_over_cap
                and t0_outflow >= max(0.10, 3.0 * alpha_decreases)
                and deploy_increases >= 2.0 * alpha_decreases
            )
        )
    )
    eff_deadband_pct = (
        cfg.reserve_to_alpha_deadband_pct
        if is_reserve_to_alpha and cfg.reserve_to_alpha_deadband_pct > 0.0
        else cfg.rebalance_deadband_pct
    )
    eff_l1_deadband_pct = (
        max(cfg.rebalance_l1_deadband_pct, eff_deadband_pct) if cfg.rebalance_l1_deadband_pct > 0.0 else 0.0
    )
    model_deadband_triggered = (model_max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and model_l1_drift_pct >= eff_l1_deadband_pct
    )
    deadband_triggered = (max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and l1_drift_pct >= eff_l1_deadband_pct
    )
    last_rebal_ms = max(as_int(ctx.state.get("last_rebalance_ms"), 0), as_int(ctx.state.get("last_rebalance_ts_ms"), 0))
    hours_since_last_rebal = (
        round(max(0.0, (ctx.ts_ms - last_rebal_ms) / 3_600_000.0), 2) if last_rebal_ms > 0 else None
    )
    eff_interval_h = (
        min(float(cfg.min_rebalance_interval_hours), float(cfg.reserve_to_alpha_cooldown_hours))
        if is_reserve_to_alpha and cfg.min_rebalance_interval_hours > 0.0 and cfg.reserve_to_alpha_cooldown_hours > 0.0
        else float(cfg.min_rebalance_interval_hours)
    )
    eff_jitter_h = (
        min(
            max(0.0, float(cfg.rebalance_cooldown_jitter_minutes)) / 60.0,
            0.25 * eff_interval_h,
        )
        if eff_interval_h > 0.0
        else 0.0
    )
    eff_cooldown_h = max(0.0, eff_interval_h - eff_jitter_h)
    rebal_cooldown_ok = (
        eff_interval_h <= 0.0 or last_rebal_ms <= 0 or ((ctx.ts_ms - last_rebal_ms) / 3_600_000.0) >= eff_cooldown_h
    )
    return RebalanceBands(
        exec_target_weights=exec_target_weights,
        hlp_lockup_blocked_w=hlp_lockup_blocked_w,
        l1_drift_pct=l1_drift_pct,
        max_drift_pct=max_drift_pct,
        is_reserve_to_alpha=is_reserve_to_alpha,
        model_deadband_triggered=model_deadband_triggered,
        deadband_triggered=deadband_triggered,
        last_rebal_ms=last_rebal_ms,
        hours_since_last_rebal=hours_since_last_rebal,
        eff_jitter_h=eff_jitter_h,
        rebal_cooldown_ok=rebal_cooldown_ok,
        effective_deadband_pct=eff_deadband_pct,
        effective_l1_deadband_pct=eff_l1_deadband_pct,
    )


def _apply_symmetric_step_clamp(
    cand_weights: dict[str, float],
    cfg: AutopilotConfig,
    model: ModelTargets,
    holdings: FundHoldings,
    actual_weights: dict[str, float],
    *,
    exempt_decrease_keys: set[str] | frozenset[str] = frozenset(),
    skip_keys: set[str] | frozenset[str] = frozenset(),
) -> dict[str, float]:
    eff_cfg = model.eff_cfg
    if cfg.max_rebalance_step_weight <= 0.0:
        return dict(cand_weights)
    step_cap = max(0.005, float(cfg.max_rebalance_step_weight))
    clamped = dict(cand_weights)
    step_delta_sum = 0.0
    any_step_clamped = False
    for k_st in list(clamped.keys()):
        if k_st in _STEP_CLAMP_EXEMPT_SLEEVES:
            continue
        if k_st in skip_keys:
            continue
        act_st = max(0.0, as_float(actual_weights.get(k_st), 0.0))
        tgt_st = max(0.0, as_float(clamped.get(k_st), 0.0))
        if k_st in exempt_decrease_keys and tgt_st < act_st:
            continue
        if abs(tgt_st - act_st) > step_cap + 1e-9:
            new_st = act_st + (step_cap if tgt_st > act_st else -step_cap)
            step_delta_sum += tgt_st - new_st
            clamped[k_st] = max(0.0, new_st)
            any_step_clamped = True
    if not any_step_clamped:
        return clamped
    if abs(step_delta_sum) > 1e-9:
        t0_target = max(0.0, clamped.get("tier0_lending_reserve", 0.0))
        t0_new = t0_target + step_delta_sum
        # A clamped sale frees less money than the plan spends. Cut the purchases it was to pay for: first the
        # sleeves', then what goes into the vaults. Tier-0 keeps its floor and the stack what it already holds.
        rem_def = min(t0_target, max(0.0, float(eff_cfg.min_tier0_reserve_weight))) - t0_new
        for buys in (
            [k_i for k_i in clamped if k_i not in _STEP_CLAMP_EXEMPT_SLEEVES],
            ["hyperevm_yield_stack", "hlp_savings_reserve"],
        ):
            inc_st = {
                k_i: max(0.0, clamped.get(k_i, 0.0) - max(0.0, as_float(actual_weights.get(k_i), 0.0))) for k_i in buys
            }
            inc_st_tot = sum(inc_st.values())
            if rem_def <= 1e-9 or inc_st_tot <= 1e-9:
                continue
            sc_i = min(1.0, rem_def / inc_st_tot)
            for k_i, d_i in inc_st.items():
                if d_i > 0.0:
                    clamped[k_i] -= d_i * sc_i
            t0_new += inc_st_tot * sc_i
            rem_def -= inc_st_tot * sc_i
        if t0_new < 0.0:
            clamped["hyperevm_yield_stack"] = max(0.0, clamped.get("hyperevm_yield_stack", 0.0) + t0_new)
        clamped["tier0_lending_reserve"] = max(0.0, t0_new)
    s_cl = sum(clamped.values()) or 1.0
    out_cl = {k_c: round(v_c / s_cl, 4) for k_c, v_c in clamped.items()}
    diff_cl = round(1.0 - sum(out_cl.values()), 4)
    if abs(diff_cl) > 0.0:
        out_cl["tier0_lending_reserve"] = round(max(0.0, out_cl.get("tier0_lending_reserve", 0.0) + diff_cl), 4)
    if holdings.hlp_lockup_active:
        out_cl, _ = _apply_hlp_lockup_constraint(
            out_cl,
            actual_weights,
            hlp_lockup_active=holdings.hlp_lockup_active,
            max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
            internal_hlp_share=holdings.internal_hlp_share,
            locked_hlp_weight=holdings.locked_hlp_weight,
            min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
            cta_active=holdings.cta_active_now,
            sleeve_expected_apr=holdings.lockup_expected_apr,
            zero_position_sleeves=holdings.lockup_zero_pos,
            min_tier0_floor_under_lockup=holdings.lockup_t0_floor,
        )
    return out_cl


@dataclass(frozen=True, slots=True)
class PlannedTransfers:
    """Projected non-emergency transfers used to price a proposed rotation."""

    eff_dust_unwind_threshold: float
    planned_exec_weights: dict[str, float]
    planned_dust_unwinds: list[str]
    # Sleeves a risk limit cut within ``REVERSAL_GUARD_HOURS``: kept at their weight, the rest of the plan stands.
    held_after_trim: tuple[str, ...] = ()


def _plan_transfers(
    ctx: TickContext,
    allocation: AllocationSnapshot,
    bands: RebalanceBands,
) -> PlannedTransfers:
    holdings = allocation.holdings
    breaches = allocation.breaches
    cfg = ctx.cfg
    actual_weights = allocation.limits.actual_weights
    # Finalize the non-breach executable target (including single-step unwind & symmetric step clamp)
    # BEFORE flow-netting, cost estimation, and carry/payback gating so a step-clamped rotation with
    # negative carry uplift is rejected before execution instead of slipping past the payback check.
    eff_dust_unwind_threshold = max(
        0.005,
        float(cfg.dust_unwind_full_threshold_weight),
        (float(cfg.max_rebalance_step_weight) + 0.015) if float(cfg.max_rebalance_step_weight) > 0.0 else 0.0,
    )
    planned_exec_weights = dict(bands.exec_target_weights)
    planned_dust_unwinds: list[str] = []
    if not allocation.book.is_initial and not breaches.risk_emergency_breach:
        xs_exempt_keys = (
            {k_xs for k_xs, cl_name in SLEEVE_RISK_CLUSTERS.items() if cl_name == "xs_momentum_cluster"}
            if breaches.xs_cluster_cap_breach
            else set()
        )
        dd_exempt_keys = (
            {
                s_name
                for s_name in ctx.sleeves
                if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(s_name, 0.0) > 0.005
                and as_float((ctx.sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
            }
            if breaches.dd_stop_breach
            else set()
        )
        cusum_exempt_keys = (
            {
                sk
                for sk in breaches.quarantined_sleeves_set
                if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(sk, 0.0) > 0.005
                and actual_weights.get(sk, 0.0)
                > max(0.0, as_float(allocation.limits.target_weights.get(sk), 0.0)) + 0.005
            }
            if breaches.cusum_quarantine_breach
            else set()
        )
        cap_exempt_keys = frozenset(
            {
                k_ex
                for k_ex, breached in (
                    ("crisis_cta", holdings.cta_cap_breach),
                    ("hlp_savings_reserve", breaches.hlp_cap_breach),
                    ("spot_perp_paper", breaches.hlp_cap_breach),
                    ("promoted_alpha_pool_paper", breaches.promoted_pool_cap_breach),
                )
                if breached
            }
            | xs_exempt_keys
            | dd_exempt_keys
            | cusum_exempt_keys
            | breaches.zero_cap_breach_sleeves
        )
        planned_exec_weights, planned_dust_unwinds = _apply_single_step_unwind_cap(
            planned_exec_weights,
            actual_weights,
            max_single_step_unwind_frac=cfg.max_single_step_unwind_frac,
            dust_unwind_full_threshold_weight=eff_dust_unwind_threshold,
            hlp_lockup_active=holdings.hlp_lockup_active,
            locked_floor_weights={"hlp_savings_reserve": holdings.locked_hlp_weight}
            if holdings.hlp_lockup_active
            else None,
            exempt_keys=cap_exempt_keys,
        )
        if cfg.max_rebalance_step_weight > 0.0:
            planned_exec_weights = _apply_symmetric_step_clamp(
                planned_exec_weights,
                cfg,
                allocation.model,
                holdings,
                actual_weights,
                exempt_decrease_keys=cap_exempt_keys,
                skip_keys=set(planned_dust_unwinds),
            )
    held_after_trim: list[str] = []
    if not allocation.book.is_initial and not breaches.risk_emergency_breach:
        # Buying back what a loss limit or a coin cap sold an hour ago pays two commissions for nothing. Only that
        # sleeve waits: coin-cap trims come every few hours, and blocking the plan would starve it.
        for sk, traded in recent_sleeve_trades(ctx.state, last_rebal_ms=bands.last_rebal_ms).items():
            act_sk = max(0.0, as_float(actual_weights.get(sk), 0.0))
            back = planned_exec_weights.get(sk, 0.0) - act_sk
            if back > 1e-9 and traded_within(traded, "trim", ctx.ts_ms, REVERSAL_GUARD_HOURS):
                planned_exec_weights[sk] = act_sk
                planned_exec_weights["tier0_lending_reserve"] = round(
                    planned_exec_weights.get("tier0_lending_reserve", 0.0) + back, 4
                )
                held_after_trim.append(sk)
    return PlannedTransfers(
        eff_dust_unwind_threshold=eff_dust_unwind_threshold,
        planned_exec_weights=planned_exec_weights,
        planned_dust_unwinds=planned_dust_unwinds,
        held_after_trim=tuple(sorted(held_after_trim)),
    )
