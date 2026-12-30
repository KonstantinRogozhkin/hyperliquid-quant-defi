"""Build model weights and capture pre-trade holdings and vault lockups."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from hl_quant.autopilot.caps import _enforce_post_ewma_hard_caps, below_reserve_directional_cap
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.cta_tick import CtaValuation
from hl_quant.autopilot.evidence_allocation import BASE_KEYS
from hl_quant.autopilot.risk_budget import RESERVE
from hl_quant.autopilot.sleeve_quality import _build_autopilot_smart_regime_summary
from hl_quant.autopilot.tick_inputs import TickContext, TickMarket
from hl_quant.autopilot.weights import compute_autopilot_target_weights
from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float, as_int


@dataclass(frozen=True, slots=True)
class ModelTargets:
    """Unconstrained model allocation and policy settings for this market regime."""

    eff_cfg: AutopilotConfig
    smart_autopilot_regime_summary: dict[str, Any]
    dynamic_idle_floor_telemetry: dict[str, Any]
    cusum_decay_telemetry: dict[str, Any]
    post_ewma_floors: dict[str, float]
    target_weights: dict[str, float]
    # Decision record of a profile that replaces the model targets (forward-trial profile D).
    evidence_allocation: dict[str, Any] = field(default_factory=dict)
    # Sleeves past the drawdown warning whose allocator weight this tick was cut in half.
    dd_halved: frozenset[str] = frozenset()


def _model_targets(
    market: TickMarket,
    ctx: TickContext,
    cta: CtaValuation,
    enable_dynamic_idle_floor_release: bool | None,
    enable_cusum_alpha_brake: bool | None,
) -> ModelTargets:
    cfg = ctx.cfg
    state = ctx.state
    alloc_map_prev = state.get("sleeve_allocations_usd")
    # 2. Compute target master weights (hedge-gate HLP cap > unhedged_hlp_reserve_cap via hl_hlp_hedge/snapshot.json)
    eff_max_hlp_weight = cfg.max_hlp_reserve_weight
    if eff_max_hlp_weight > cfg.unhedged_hlp_reserve_cap:
        hlp_hedge_snap = read_json_safe(ctx.data_root / "hl_hlp_hedge" / "snapshot.json")
        nd_raw = (
            hlp_hedge_snap.get("hlp_net_directional_pct", hlp_hedge_snap.get("net_delta_pct"))
            if isinstance(hlp_hedge_snap, dict)
            else None
        )
        if nd_raw is None or abs(as_float(nd_raw, 999.0)) > 5.0:
            eff_max_hlp_weight = cfg.unhedged_hlp_reserve_cap
    eff_cfg = (
        cfg
        if eff_max_hlp_weight == cfg.max_hlp_reserve_weight
        else replace(cfg, max_hlp_reserve_weight=eff_max_hlp_weight)
    )
    if getattr(ctx.risk_policy, "cta_below_reserve_exit", False):
        # One effective directional cap for targets, the breach check and execution alike.
        cta_cap = below_reserve_directional_cap(ctx.sleeves, cfg=eff_cfg)
        if cta_cap is not None and cta_cap < eff_cfg.max_directional_weight:
            eff_cfg = replace(
                eff_cfg,
                max_directional_weight=cta_cap,
                min_crisis_cta_floor_weight=min(eff_cfg.min_crisis_cta_floor_weight, cta_cap),
            )
    prev_alloc_for_hlp = alloc_map_prev if isinstance(alloc_map_prev, dict) else {}
    prev_alloc_tot_hlp = sum(max(0.0, as_float(v)) for v in prev_alloc_for_hlp.values())
    prev_hlp_w = (
        max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve"))) / prev_alloc_tot_hlp
        if prev_alloc_tot_hlp > 0.0
        else max(0.0, as_float((state.get("actual_weights") or {}).get("hlp_savings_reserve")))
    )
    _pre_hlp_lockup_ms = int(round(max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0))
    _pre_raw_tranches = state.get("hlp_tranches")
    _pre_locked_hlp_usd = 0.0
    _pre_is_initial = not (isinstance(alloc_map_prev, dict) and bool(alloc_map_prev))
    if not _pre_is_initial and _pre_hlp_lockup_ms > 0 and prev_hlp_w > 1e-6:
        if isinstance(_pre_raw_tranches, list) and _pre_raw_tranches:
            _pre_locked_hlp_usd = sum(
                max(0.0, as_float(t.get("amount_usd")))
                for t in _pre_raw_tranches
                if isinstance(t, dict)
                and as_int(t.get("ts_ms"), 0) > 0
                and (ctx.ts_ms - as_int(t.get("ts_ms"), 0)) < _pre_hlp_lockup_ms
            )
        elif (
            as_int(state.get("hlp_last_deposit_ts_ms"), 0) > 0
            and (ctx.ts_ms - as_int(state.get("hlp_last_deposit_ts_ms"), 0)) < _pre_hlp_lockup_ms
        ):
            _pre_locked_hlp_usd = max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve")))
    _pre_locked_hlp_w = (
        round(min(prev_hlp_w, _pre_locked_hlp_usd / max(prev_alloc_tot_hlp, 1.0)), 4)
        if prev_alloc_tot_hlp > 0.0 and _pre_locked_hlp_usd > 1e-2
        else 0.0
    )
    _pre_hlp_lockup_active = bool((not _pre_is_initial) and _pre_locked_hlp_w > 1e-6)
    smart_autopilot_regime_summary = _build_autopilot_smart_regime_summary(
        ctx.data_root,
        btc_dvol=cta.eff_btc_dvol,
        cta_snap=cta.cta_snap,
        closes_map=market.closes_map,
    )
    dynamic_idle_floor_telemetry: dict[str, Any] = {}
    cusum_decay_telemetry: dict[str, Any] = {}
    post_ewma_floors: dict[str, float] = {}
    target_weights = compute_autopilot_target_weights(
        ctx.sleeves,
        cta_active=cta.cta_active_tick,
        cfg=eff_cfg,
        prev_hlp_weight=prev_hlp_w,
        hlp_lockup_active=_pre_hlp_lockup_active,
        locked_hlp_weight=_pre_locked_hlp_w,
        btc_dvol=cta.eff_btc_dvol,
        daily_closes=market.closes_map,
        enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
        idle_floor_release_telemetry_out=dynamic_idle_floor_telemetry,
        enable_cusum_alpha_brake=enable_cusum_alpha_brake,
        cusum_decay_telemetry_out=cusum_decay_telemetry,
        now_ms=ctx.ts_ms,
        protected_floors_out=post_ewma_floors,
    )
    evidence_allocation: dict[str, Any] = {}
    dd_halved: frozenset[str] = frozenset()
    allocate = getattr(ctx.risk_policy, "allocate", None)
    if allocate is not None:
        tier0_apr = as_float(
            (ctx.sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), cfg.default_tier0_lending_apr_pct
        )
        from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy, VolTargetSharpePolicy

        if isinstance(ctx.risk_policy, AiDecisionPolicy):
            prev_w = state.get("actual_weights") if isinstance(state.get("actual_weights"), dict) else None
            target_weights, evidence_allocation = allocate(
                ctx.sleeves,
                target_weights,
                tier0_apr_pct=tier0_apr,
                min_tier0_weight=eff_cfg.min_tier0_reserve_weight,
                data_root=ctx.data_root,
                now_ms=ctx.ts_ms,
                current_weights=prev_w,
            )
        elif isinstance(ctx.risk_policy, VolTargetSharpePolicy):
            cboe_skew_val: float | None = None
            if ctx.risk_policy.enable_cboe_skew_filter:
                from hl_quant.portfolio.cboe_skew_filter import read_latest_cboe_skew

                cboe_skew_val = read_latest_cboe_skew(ctx.data_root, now_ms=ctx.ts_ms)
            finzdata_macro_val: dict[str, Any] | None = None
            if ctx.risk_policy.enable_finzdata_macro_filter:
                from hl_quant.portfolio.finzdata_macro_filter import read_latest_finzdata_macro

                finzdata_macro_val = read_latest_finzdata_macro(ctx.data_root, now_ms=ctx.ts_ms)
            target_weights, evidence_allocation = allocate(
                ctx.sleeves,
                target_weights,
                tier0_apr_pct=tier0_apr,
                min_tier0_weight=eff_cfg.min_tier0_reserve_weight,
                btc_dvol=cta.eff_btc_dvol,
                cboe_skew=cboe_skew_val,
                finzdata_macro=finzdata_macro_val,
                daily_closes=market.closes_map,
                xs_exposures=market.xs_exposures,
                coin_risk=market.coin_risk,
            )
        else:
            target_weights, evidence_allocation = allocate(
                ctx.sleeves, target_weights, tier0_apr_pct=tier0_apr, min_tier0_weight=eff_cfg.min_tier0_reserve_weight
            )
        if not isinstance(ctx.risk_policy, AiDecisionPolicy):
            # An AI decision and its HOLD carry the weights held now: halved every tick, they would fade to zero.
            # Its packet already names the halved ceiling of a sleeve in drawdown.
            target_weights, dd_halved = _halve_sleeves_in_drawdown(target_weights, ctx.sleeves, cfg=eff_cfg)
        # The base model's protected floors belong to its own rule, not to this profile's; its hard
        # sleeve caps are shared risk limits and bind before the first booking too.
        post_ewma_floors = {}
        _release_fixed_sleeves_from_cusum(cusum_decay_telemetry, eff_cfg)
        target_weights = _enforce_post_ewma_hard_caps(
            target_weights,
            ctx.sleeves,
            cfg=eff_cfg,
            internal_hlp_share=max(
                0.0, min(1.0, as_float((ctx.sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0))
            ),
            floors={},
            cusum_budget_scales=(
                dict(cusum_decay_telemetry.get("budget_scales") or {})
                if eff_cfg.fixed_sleeve_caps
                else cusum_decay_telemetry.get("budget_scales") or None
            ),
        )
    return ModelTargets(
        eff_cfg=eff_cfg,
        smart_autopilot_regime_summary=smart_autopilot_regime_summary,
        dynamic_idle_floor_telemetry=dynamic_idle_floor_telemetry,
        cusum_decay_telemetry=cusum_decay_telemetry,
        post_ewma_floors=post_ewma_floors,
        target_weights=target_weights,
        evidence_allocation=evidence_allocation,
        dd_halved=dd_halved,
    )


def _halve_sleeves_in_drawdown(
    weights: dict[str, float], sleeves: dict[str, dict[str, Any]], *, cfg: AutopilotConfig
) -> tuple[dict[str, float], frozenset[str]]:
    """Half of the allocator's weight for each sleeve between the drawdown warning and the stop, the rest to Tier-0.

    The hard cap halves the ceiling only. That is the whole weight for a fixed target, but an allocator with a 30%
    ceiling gives a sleeve 5%, and half of the ceiling never touches it.
    """
    out = dict(weights)
    if not cfg.enable_sleeve_dd_brake:
        return out, frozenset()
    halved = frozenset(
        key
        for key, weight in weights.items()
        if key not in BASE_KEYS
        and key != RESERVE
        and weight > 0.0
        and cfg.sleeve_dd_warn_pct
        <= as_float((sleeves.get(key) or {}).get("trailing_dd_pct"))
        < cfg.sleeve_dd_stop_pct
    )
    for key in halved:
        out[key] *= 0.5
    if halved:
        out[RESERVE] = out.get(RESERVE, 0.0) + sum(out[key] for key in sorted(halved))
    return out, halved


def _release_fixed_sleeves_from_cusum(telemetry: dict[str, Any], cfg: AutopilotConfig) -> None:
    """A fixed-target profile sizes its sleeves itself: drop them from the CUSUM brake, keep the record."""
    fixed = {key for key, _ in cfg.fixed_sleeve_caps}
    if not fixed or not telemetry:
        return
    scales = dict(telemetry.get("budget_scales") or {})
    released = {key: scales.pop(key) for key in sorted(fixed & scales.keys())}
    telemetry["budget_scales"] = scales
    for field_name in ("quarantined_sleeves", "warn_sleeves"):
        if isinstance(telemetry.get(field_name), list):
            telemetry[field_name] = [key for key in telemetry[field_name] if key not in fixed]
    if released:
        telemetry["released_by_fixed_profile"] = released
