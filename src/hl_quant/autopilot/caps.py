"""Readiness/graduation checks and per-sleeve hard caps (incl. post-EWMA enforcement).

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS as SLEEVE_RISK_CLUSTERS,
    _enforce_xs_cluster_cap_on_weights as _enforce_xs_cluster_cap_on_weights,
    _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol,
    _trim_rounded_xs_cluster_overflow as _trim_rounded_xs_cluster_overflow,
)
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.config import AutopilotConfig, _XSEC_ALPHA_SLEEVES
from hl_quant.autopilot.expected_returns import (
    estimate_sleeve_expected_apr_pct,
    estimate_sleeve_obs_days_and_vol_pct,
    realized_track_apr_pct,
)
from hl_quant.domain.strategy_registry import carry_stress_ids
from hl_quant.autopilot.sleeve_quality import (
    _compute_shrunk_sleeve_quality_scores,
    _evaluate_sleeve_cusum_for_autopilot,
    _resolve_cusum_alpha_brake,
    _sleeve_graduation_baseline_equity_usd,
    _sleeve_health_baseline_equity_usd,
)
from hl_quant.autopilot.yield_stack import _effective_yield_stack_cap


def _is_14d_track_confirmed(
    name: str,
    info: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    go_live_gate: dict[str, Any] | None = None,
) -> bool:
    """Return True if ``name`` has confirmed the 14-day track record / Mainnet Go-Live Gate."""
    if cfg.enforce_readiness_caps and str(info.get("readiness_tier") or "").strip().lower() == "observation":
        return False
    if cfg.enable_sleeve_dd_brake and as_float(info.get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct:
        return False
    if info.get("go_live_gate_passed") is not None:
        return bool(info["go_live_gate_passed"])
    has_explicit_days = info.get("days_tracked") is not None or info.get("confirmed_track_days") is not None
    days = as_float(info.get("days_tracked"), as_float(info.get("confirmed_track_days"), 0.0))
    gate = go_live_gate if isinstance(go_live_gate, dict) else info.get("go_live_gate")
    if isinstance(gate, dict):
        if gate.get("ready_for_mainnet") is False:
            return False
        if gate.get("ready_for_mainnet") is True:
            if has_explicit_days:
                return days >= float(cfg.go_live_gate_min_days)
            return True
    return days >= float(cfg.go_live_gate_min_days)


def _is_micro_alpha_statistically_proven(
    info: dict[str, Any],
    *,
    cfg: AutopilotConfig,
) -> bool:
    """Return True only when Micro-Alpha has >=100 closed trades and statistically positive ex-outlier Sharpe."""
    if not isinstance(info, dict) or not info:
        return False
    closed_trades = max(
        as_int(info.get("closed_trades"), 0),
        as_int(info.get("closed_trades_count"), 0),
        as_int(info.get("closed_pairs_count"), 0),
    )
    if closed_trades < int(cfg.micro_alpha_min_closed_trades):
        return False
    raw_ex_sh = info.get("sharpe_ex_outliers")
    if raw_ex_sh is None:
        raw_ex_sh = info.get("ex_outlier_sharpe")
    if raw_ex_sh is not None:
        ex_sh = as_float(raw_ex_sh, float("nan"))
        return math.isfinite(ex_sh) and ex_sh >= float(cfg.micro_alpha_min_ex_outlier_sharpe)
    rets = [
        as_float(r, 0.0)
        for r in (info.get("returns") or [])
        if isinstance(r, (int, float)) and math.isfinite(float(r))
    ]
    if len(rets) < 5:
        return False
    dts_raw = info.get("returns_dt_hours")
    dts = list(dts_raw) if isinstance(dts_raw, list) and len(dts_raw) == len(rets) else None
    max_idx = max(range(len(rets)), key=lambda i: rets[i])
    trimmed_rets = [r for i, r in enumerate(rets) if i != max_idx]
    trimmed_dts = [d for i, d in enumerate(dts) if i != max_idx] if dts is not None else None
    sh_ex, _ = _sleeve_sharpe_and_vol(trimmed_rets, dt_hours=trimmed_dts)
    return math.isfinite(sh_ex) and sh_ex >= float(cfg.micro_alpha_min_ex_outlier_sharpe)


def _extract_readiness_meta(s_info: dict[str, Any]) -> tuple[float | None, str, bool]:
    """Extract (readiness_cap_weight, readiness_tier_lc, has_metadata) from sleeve snapshot."""
    if not isinstance(s_info, dict) or not s_info:
        return None, "", False
    rd = dict_or_empty(s_info.get("readiness"))
    rc: float | None = None
    if rd.get("recommended_cap_weight_pct") is not None:
        rc = max(0.0, as_float(rd.get("recommended_cap_weight_pct"), 0.0) / 100.0)
    elif s_info.get("readiness_cap_weight") is not None:
        rc = max(0.0, as_float(s_info.get("readiness_cap_weight"), 0.0))
    elif s_info.get("recommended_cap_weight_pct") is not None:
        rc = max(0.0, as_float(s_info.get("recommended_cap_weight_pct"), 0.0) / 100.0)
    tier_lc = str(rd.get("tier") or s_info.get("readiness_tier") or "").strip().lower()
    has_meta = (rc is not None) or bool(tier_lc)
    return rc, tier_lc, has_meta


def _is_negative_itd_observation_sleeve(s_info: dict[str, Any] | None) -> bool:
    """Return True when a sleeve is in Observation tier (or <=0 readiness cap) AND has negative ITD/epoch equity."""
    if not isinstance(s_info, dict) or not s_info:
        return False
    rc_v, tier_lc, _has_rd = _extract_readiness_meta(s_info)
    if tier_lc != "observation" and not (rc_v is not None and float(rc_v) <= 0.0):
        return False
    st_v = _sleeve_health_baseline_equity_usd(s_info, as_float(s_info.get("starting_capital_usd"), 0.0))
    eq_v = as_float(s_info.get("equity_usd"), st_v)
    return st_v > 0.0 and eq_v < st_v


def _is_boros_sandbox_eligible(info: dict[str, Any] | None, cfg: AutopilotConfig) -> bool:
    """Return True when ``boros_paper`` qualifies for intermediate 3%-5% sandbox allocation.

    Unlocks bounded sandbox capital when Boros holds active locked-ROE spread positions with
    positive expected ROE and non-negative active-epoch equity, while keeping full-scale 10% cap
    gated by ``boros_min_closed_trades``.
    """
    if not isinstance(info, dict) or not info:
        return False
    if cfg.boros_sandbox_weight_cap <= 0.0 or cfg.boros_sandbox_min_open_positions <= 0:
        return False
    b_start = _sleeve_health_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
    b_eq = as_float(info.get("equity_usd"), 0.0)
    if b_start > 0.0 and b_eq < b_start:
        return False
    if as_float(info.get("trailing_dd_pct"), 0.0) >= cfg.sleeve_dd_stop_pct:
        return False
    pos_cnt = as_int(info.get("positions_count"), as_int(info.get("positions"), 0))
    locked_cnt = as_int(info.get("locked_roe_positions_count"), pos_cnt)
    if min(pos_cnt, locked_cnt) < cfg.boros_sandbox_min_open_positions:
        return False
    exp_roe = as_float(info.get("expected_roe_pct"), as_float(info.get("apr_pct"), 0.0))
    return exp_roe > 0.0


def _promoted_pool_graduation_policy(cfg: AutopilotConfig) -> Any:
    """Build :class:`PromotedPoolGraduationPolicy` from ``AutopilotConfig`` fields."""
    from hl_quant.hl_promoted_alpha_pool import PromotedPoolGraduationPolicy

    sb_cap = min(0.25, max(0.0, float(cfg.promoted_pool_sandbox_weight_cap)))
    core_cap = min(0.35, max(sb_cap, float(cfg.promoted_pool_core_weight_cap)))
    return PromotedPoolGraduationPolicy(
        sandbox_weight_cap=sb_cap,
        core_weight_cap=core_cap,
        min_active_models=max(1, int(cfg.promoted_pool_min_active_models)),
        sandbox_min_models=max(1, int(cfg.promoted_pool_sandbox_min_models)),
        sandbox_min_hours=max(24.0, float(cfg.promoted_pool_sandbox_min_hours)),
        sandbox_min_sharpe=float(cfg.promoted_pool_sandbox_min_sharpe),
        sandbox_min_tstat=max(0.0, float(cfg.promoted_pool_sandbox_min_tstat)),
        sandbox_max_dd_pct=max(0.5, float(cfg.promoted_pool_sandbox_max_dd_pct)),
        sandbox_max_abs_btc_beta=max(0.05, float(cfg.promoted_pool_sandbox_max_abs_btc_beta)),
        core_min_models=max(1, int(cfg.promoted_pool_core_min_models)),
        core_min_hours=max(float(cfg.promoted_pool_sandbox_min_hours), float(cfg.promoted_pool_core_min_hours)),
        core_min_sharpe=float(cfg.promoted_pool_core_min_sharpe),
        core_min_tstat=max(0.0, float(cfg.promoted_pool_core_min_tstat)),
        core_max_dd_pct=max(0.5, float(cfg.promoted_pool_core_max_dd_pct)),
        core_max_abs_btc_beta=max(0.05, float(cfg.promoted_pool_core_max_abs_btc_beta)),
    )


def _evaluate_promoted_pool_for_autopilot(
    info: dict[str, Any] | None,
    cfg: AutopilotConfig,
) -> dict[str, Any]:
    """Evaluate strict fail-closed Shadow (0%) -> Sandbox (7d+) -> Core (14d+) graduation for Autopilot."""
    from hl_quant.hl_promoted_alpha_pool import evaluate_promoted_pool_graduation

    s_info = info if isinstance(info, dict) else {}
    p_summary = s_info.get("pool_summary") if isinstance(s_info.get("pool_summary"), dict) else None
    t_metrics = s_info.get("pool_tick_metrics") if isinstance(s_info.get("pool_tick_metrics"), dict) else None
    # Generic portfolio metrics use display defaults for missing values. Never use those
    # to authorize admission. Retain the independently computed epoch baseline and DD.
    evidence = s_info.get("pool_state_evidence")
    if isinstance(evidence, dict):
        s_info = {**s_info, **evidence}
    return evaluate_promoted_pool_graduation(
        p_summary,
        s_info,
        policy=_promoted_pool_graduation_policy(cfg),
        tick_metrics=t_metrics,
    )


_CARRY_SLEEVES: frozenset[str] = frozenset(carry_stress_ids())


def _below_reserve_carry_cap(name: str, sleeves: dict[str, dict[str, Any]], *, cfg: AutopilotConfig) -> float | None:
    """Incubation cap for a carry sleeve that both expects and has earned less than Tier-0, else ``None``.

    A low-volatility carry book earning below the reserve still drew a large inverse-volatility weight
    (HIP-3: 5.1% NAV target on a 4.0% track, Cross-DEX: 4.7% on 2.2%, Tier-0 7.3%). Once the compounded
    live track covers ``below_reserve_min_track_days`` and the forward estimate agrees, the sleeve keeps
    only ``below_reserve_weight_cap``; the cap lifts by itself when either turns above the reserve.
    Never applies while the reserve guard is blocked.
    """
    if name not in _CARRY_SLEEVES or cfg.below_reserve_min_track_days <= 0.0:
        return None
    t0_info = sleeves.get("tier0_lending_reserve") or {}
    # A blocked reserve pays nothing: its stale quote is no yield to rotate into.
    tier0_apr = 0.0 if t0_info.get("reserve_blocked") else as_float(t0_info.get("apr_pct"), 0.0)
    if tier0_apr <= 0.0:
        return None
    track = realized_track_apr_pct(sleeves.get(name) or {})
    if track is None or track[1] < float(cfg.below_reserve_min_track_days) or track[0] >= tier0_apr:
        return None
    if estimate_sleeve_expected_apr_pct(name, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr) >= tier0_apr:
        return None
    return max(0.0, float(cfg.below_reserve_weight_cap))


def below_reserve_directional_cap(sleeves: dict[str, dict[str, Any]], *, cfg: AutopilotConfig) -> float | None:
    """The carry sleeves' below-Tier-0 cap (#265) applied to Crisis-CTA, else ``None``.

    A directional sleeve is held for convexity, not for its yield. When its compounded live track over
    ``below_reserve_min_track_days`` and its forward estimate both trail Tier-0, it keeps only
    ``below_reserve_weight_cap``; the cap lifts by itself when either recovers above the reserve.
    """
    if cfg.below_reserve_min_track_days <= 0.0:
        return None
    t0_info = sleeves.get("tier0_lending_reserve") or {}
    tier0_apr = 0.0 if t0_info.get("reserve_blocked") else as_float(t0_info.get("apr_pct"), 0.0)
    if tier0_apr <= 0.0:
        return None
    track = realized_track_apr_pct(sleeves.get("crisis_cta") or {})
    if track is None or track[1] < float(cfg.below_reserve_min_track_days) or track[0] >= tier0_apr:
        return None
    if estimate_sleeve_expected_apr_pct("crisis_cta", sleeves, cfg=cfg, tier0_apr_pct=tier0_apr) >= tier0_apr:
        return None
    return max(0.0, float(cfg.below_reserve_weight_cap))


def fixed_sleeve_cap(name: str, cfg: AutopilotConfig) -> float | None:
    """The weight a fixed-target profile assigns to ``name``, or None when the model sizes it."""
    for key, weight in cfg.fixed_sleeve_caps:
        if key == name:
            return max(0.0, float(weight))
    return None


def _compute_sleeve_hard_cap(
    name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    sa_confirmed: bool,
    ma_confirmed: bool,
) -> float:
    fixed = fixed_sleeve_cap(name, cfg)
    if fixed is not None:
        eff_fixed = fixed
        if name == "micro_alpha_paper" and cfg.policy_micro_alpha_unproven_cap_weight is not None:
            ma_info = sleeves.get("micro_alpha_paper") or {}
            if not _is_micro_alpha_statistically_proven(ma_info, cfg=cfg):
                eff_fixed = min(eff_fixed, max(0.0, float(cfg.policy_micro_alpha_unproven_cap_weight)))
        # A fixed-target profile sets the weight itself; only the drawdown brake still cuts it.
        if cfg.enable_sleeve_dd_brake:
            dd = as_float((sleeves.get(name) or {}).get("trailing_dd_pct"))
            if dd >= cfg.sleeve_dd_stop_pct:
                return 0.0
            if dd >= cfg.sleeve_dd_warn_pct:
                return eff_fixed * 0.5
        return eff_fixed
    base_cap = cfg.max_single_sleeve_weight
    if name == "mm_as_sleeve":
        base_cap = min(base_cap, cfg.max_mm_sleeve_weight)
    elif name == "boros_paper":
        b_info_cap = sleeves.get("boros_paper") or {}
        b_closed_cap = as_int(b_info_cap.get("closed_pairs_count", b_info_cap.get("closed_trades_count")), 0)
        b_eq_cap = as_float(b_info_cap.get("equity_usd"), 0.0)
        b_start_cap = _sleeve_graduation_baseline_equity_usd(
            b_info_cap, as_float(b_info_cap.get("starting_capital_usd"), 0.0)
        )
        b_full_proven_cap = (
            cfg.boros_min_closed_trades <= 0
            or (b_closed_cap >= cfg.boros_min_closed_trades and (b_start_cap <= 0.0 or b_eq_cap > b_start_cap))
        )
        if b_full_proven_cap:
            base_cap = min(base_cap, 0.10)
        elif _is_boros_sandbox_eligible(b_info_cap, cfg):
            base_cap = min(base_cap, cfg.boros_sandbox_weight_cap)
        else:
            base_cap = 0.0
    elif name == "micro_alpha_paper":
        if cfg.enable_go_live_gate_scaling:
            ma_cap = cfg.micro_alpha_post_gate_cap_weight if ma_confirmed else cfg.micro_alpha_pre_gate_cap_weight
            base_cap = min(base_cap, ma_cap)
        else:
            base_cap = min(base_cap, 0.05)
    elif name == "stat_arb_paper" and cfg.enable_go_live_gate_scaling:
        sa_cap = cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight
        base_cap = min(base_cap, sa_cap)
    elif name == "xsec_alpha_paper":
        base_cap = min(base_cap, cfg.max_xsec_alpha_weight)
    elif name == "xs_funding_shock_paper":
        base_cap = min(base_cap, cfg.max_xs_funding_shock_weight)
    elif name == "xs_session_vol_paper":
        base_cap = min(base_cap, cfg.max_xs_session_vol_weight)
    elif name == "xs_clv_pressure_paper":
        base_cap = min(base_cap, cfg.max_xs_clv_pressure_weight)
    elif name == "xs_funding_vr_paper":
        base_cap = min(base_cap, cfg.max_xs_funding_vr_weight)
    elif name == "promoted_alpha_pool_paper":
        pap_grad_cap = _evaluate_promoted_pool_for_autopilot(sleeves.get("promoted_alpha_pool_paper"), cfg)
        base_cap = min(base_cap, float(pap_grad_cap["cap_weight"]))
    elif name == "hip3_paper":
        base_cap = min(base_cap, cfg.max_hip3_weight)
    if name == "spot_perp_paper" and internal_hlp_share > 1e-6:
        # Reserve direct HLP room so spot_perp internal HLP never squeezes direct hlp_savings_reserve to 0%
        reserved_direct_hlp = min(cfg.target_hlp_reserve_weight, 0.80 * cfg.max_hlp_reserve_weight)
        sp_hlp_budget = max(0.0, cfg.max_hlp_reserve_weight - reserved_direct_hlp)
        base_cap = min(base_cap, sp_hlp_budget / max(internal_hlp_share, 1e-6))
    readiness_cap_applied: float | None = None
    s_info = sleeves.get(name) or {}
    rc, tier_lc, has_rd_meta = _extract_readiness_meta(s_info)
    if cfg.enforce_readiness_caps or has_rd_meta:
        if rc is None and tier_lc == "observation":
            rc = 0.0
        elif rc is None and tier_lc == "sandbox":
            rc = 0.10
        if rc is not None:
            eff_rc = max(0.0, float(rc))
            if (
                name == "stat_arb_paper"
                and cfg.enforce_readiness_caps
                and cfg.enable_go_live_gate_scaling
                and not _is_negative_itd_observation_sleeve(s_info)
                and (int(as_float(s_info.get("positions_count"))) > 0 or as_float(s_info.get("equity_usd")) > as_float(s_info.get("starting_capital_usd"), 1e18))
            ):
                if eff_rc <= 0.0:
                    # Do not zero out an active profitable Stat-Arb sleeve solely due to <7d age ("observation");
                    # cap it cleanly at max(min_stat_arb_weight, stat_arb_pre_gate_cap_weight) until readiness promotes.
                    eff_rc = (
                        max(cfg.min_stat_arb_weight, cfg.stat_arb_pre_gate_cap_weight)
                        if cfg.min_stat_arb_weight > 0.0
                        else (cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight)
                    )
                elif (
                    cfg.stat_arb_pre_gate_cap_weight > eff_rc
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                ):
                    # When production explicitly configures stat_arb_pre_gate_cap_weight above the generic 10%
                    # Sandbox cap (e.g. 20%), do not downgrade a profitable active Stat-Arb sleeve upon promotion
                    # from Observation -> Sandbox.
                    eff_rc = min(
                        cfg.stat_arb_post_gate_cap_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight,
                        cfg.max_single_sleeve_weight,
                    )
            elif name == "boros_paper" and eff_rc <= 0.0 and _is_boros_sandbox_eligible(s_info, cfg):
                eff_rc = min(cfg.boros_sandbox_weight_cap, base_cap)
            elif name == "promoted_alpha_pool_paper":
                pap_grad_rd = _evaluate_promoted_pool_for_autopilot(s_info, cfg)
                pap_cap_rd = float(pap_grad_rd["cap_weight"])
                if pap_cap_rd <= 0.0:
                    eff_rc = 0.0
                elif eff_rc <= 0.0 or pap_grad_rd.get("stage") == "core":
                    # Graduated 48h+ Sandbox or 168h+ Core pool is governed by its strict graduation cap,
                    # not zeroed out by generic <7d analytics age ("observation").
                    eff_rc = min(pap_cap_rd, base_cap)
                else:
                    eff_rc = min(eff_rc, pap_cap_rd, base_cap)
            elif eff_rc > 0.0 and tier_lc != "observation":
                if (
                    name == "micro_alpha_paper"
                    and cfg.min_micro_alpha_weight > 0.0
                    and cfg.enable_go_live_gate_scaling
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_ma_cap = cfg.micro_alpha_post_gate_cap_weight if ma_confirmed else max(
                        cfg.min_micro_alpha_weight, cfg.micro_alpha_pre_gate_cap_weight
                    )
                    if eff_rc < target_ma_cap:
                        eff_rc = min(target_ma_cap, cfg.max_single_sleeve_weight)
                elif (
                    name == "cex_dex_paper"
                    and cfg.min_healthy_cex_dex_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.99
                ):
                    target_cx_cap = min(cfg.min_healthy_cex_dex_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_cx_cap:
                        eff_rc = target_cx_cap
                elif (
                    name == "cross_dex_paper"
                    and cfg.min_healthy_cross_dex_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.99
                ):
                    target_cd_cap = min(cfg.min_healthy_cross_dex_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_cd_cap:
                        eff_rc = target_cd_cap
                elif (
                    name == "xsec_alpha_paper"
                    and cfg.min_xsec_alpha_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_xs_cap = min(cfg.min_xsec_alpha_weight, cfg.max_xsec_alpha_weight, cfg.max_single_sleeve_weight)
                    if eff_rc < target_xs_cap:
                        eff_rc = target_xs_cap
                elif (
                    name == "xs_funding_shock_paper"
                    and cfg.min_xs_funding_shock_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_fs_cap = min(
                        cfg.min_xs_funding_shock_weight, cfg.max_xs_funding_shock_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_fs_cap:
                        eff_rc = target_fs_cap
                elif (
                    name == "xs_session_vol_paper"
                    and cfg.min_xs_session_vol_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_sv_cap = min(
                        cfg.min_xs_session_vol_weight, cfg.max_xs_session_vol_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_sv_cap:
                        eff_rc = target_sv_cap
                elif (
                    name == "xs_clv_pressure_paper"
                    and cfg.min_xs_clv_pressure_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_clv_cap = min(
                        cfg.min_xs_clv_pressure_weight, cfg.max_xs_clv_pressure_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_clv_cap:
                        eff_rc = target_clv_cap
                elif (
                    name == "xs_funding_vr_paper"
                    and cfg.min_xs_funding_vr_weight > 0.0
                    and as_float(s_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(s_info.get("equity_usd"), 0.0) >= _sleeve_health_baseline_equity_usd(s_info, 1e18) * 0.98
                ):
                    target_fvr_cap = min(
                        cfg.min_xs_funding_vr_weight, cfg.max_xs_funding_vr_weight, cfg.max_single_sleeve_weight
                    )
                    if eff_rc < target_fvr_cap:
                        eff_rc = target_fvr_cap
            readiness_cap_applied = eff_rc
            base_cap = min(base_cap, eff_rc)
    if name in _XSEC_ALPHA_SLEEVES and cfg.xs_young_sleeve_min_days > 0.0:
        # Fail-closed sandbox cap for young xs sleeves even when readiness metadata is missing or optimistic:
        # a few lucky days on the shared LIQ30 universe are not a track record.
        xs_obs_days, _ = estimate_sleeve_obs_days_and_vol_pct(name, sleeves)
        if xs_obs_days < float(cfg.xs_young_sleeve_min_days):
            base_cap = min(base_cap, max(0.0, float(cfg.xs_young_sleeve_weight_cap)))
    below_reserve_cap = _below_reserve_carry_cap(name, sleeves, cfg=cfg)
    if below_reserve_cap is not None:
        base_cap = min(base_cap, below_reserve_cap)
    if name == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0:
        eff_sa_floor = (
            max(cfg.min_stat_arb_weight, cfg.stat_arb_post_gate_target_weight)
            if sa_confirmed
            else cfg.min_stat_arb_weight
        )
        floor_ceiling = cfg.max_single_sleeve_weight
        if cfg.enable_go_live_gate_scaling:
            floor_ceiling = min(
                floor_ceiling,
                cfg.stat_arb_post_gate_cap_weight
                if sa_confirmed
                else max(cfg.min_stat_arb_weight, cfg.stat_arb_pre_gate_cap_weight),
            )
        if readiness_cap_applied is not None:
            floor_ceiling = min(floor_ceiling, readiness_cap_applied)
        base_cap = max(base_cap, min(eff_sa_floor, floor_ceiling))
    elif name == "micro_alpha_paper" and cfg.min_micro_alpha_weight > 0.0:
        eff_ma_floor = (
            max(cfg.min_micro_alpha_weight, cfg.micro_alpha_post_gate_target_weight)
            if ma_confirmed
            else cfg.min_micro_alpha_weight
        )
        ma_floor_ceiling = cfg.max_single_sleeve_weight
        if cfg.enable_go_live_gate_scaling:
            ma_floor_ceiling = min(
                ma_floor_ceiling,
                cfg.micro_alpha_post_gate_cap_weight
                if ma_confirmed
                else max(cfg.min_micro_alpha_weight, cfg.micro_alpha_pre_gate_cap_weight),
            )
        if readiness_cap_applied is not None:
            ma_floor_ceiling = min(ma_floor_ceiling, readiness_cap_applied)
        base_cap = max(base_cap, min(eff_ma_floor, ma_floor_ceiling))
    if cfg.enable_sleeve_dd_brake:
        dd = as_float((sleeves.get(name) or {}).get("trailing_dd_pct"))
        if dd >= cfg.sleeve_dd_stop_pct:
            base_cap = 0.0
        elif dd >= cfg.sleeve_dd_warn_pct:
            base_cap = base_cap * 0.5
    if name == "micro_alpha_paper":
        ma_info = sleeves.get("micro_alpha_paper") or {}
        has_trade_telemetry = any(
            k in ma_info
            for k in (
                "closed_trades",
                "closed_trades_count",
                "closed_pairs_count",
                "sharpe_ex_outliers",
                "ex_outlier_sharpe",
            )
        )
        if has_trade_telemetry or cfg.min_micro_alpha_weight <= cfg.micro_alpha_unproven_cap_weight:
            if not _is_micro_alpha_statistically_proven(ma_info, cfg=cfg):
                base_cap = min(base_cap, cfg.micro_alpha_unproven_cap_weight)
    return max(0.0, base_cap)


def _enforce_post_ewma_hard_caps(
    weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    go_live_gate: dict[str, Any] | None = None,
    floors: dict[str, float] | None = None,
    cusum_budget_scales: dict[str, float] | None = None,
) -> dict[str, float]:
    """Re-enforce hard weight caps after EWMA blending, redirecting excess into ``tier0_lending_reserve``."""
    eff_gate = go_live_gate if isinstance(go_live_gate, dict) else (
        sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    )
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    out = {k: max(0.0, as_float(v, 0.0)) for k, v in weights.items()}
    reserve_excess = 0.0
    non_sleeve_keys = {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
        "crisis_cta",
    }

    eff_cusum: dict[str, float] = {}
    if cusum_budget_scales is not None:
        eff_cusum = {
            str(k): max(0.0, min(1.0, as_float(v, 1.0)))
            for k, v in cusum_budget_scales.items()
            if as_float(v, 1.0) < 1.0 - 1e-9
        }
    elif _resolve_cusum_alpha_brake(cfg, None):
        for k in out:
            if k in non_sleeve_keys:
                continue
            s_inf = sleeves.get(k) or {}
            cs = _evaluate_sleeve_cusum_for_autopilot(k, s_inf, cfg=cfg)
            if cs.status in {"warn", "quarantine"} and cs.budget_scale < 1.0 - 1e-9:
                eff_cusum[k] = max(0.0, min(1.0, float(cs.budget_scale)))

    def _eff_cap(k: str) -> float:
        base_cap = _compute_sleeve_hard_cap(
            k,
            sleeves,
            cfg=cfg,
            internal_hlp_share=internal_hlp_share,
            sa_confirmed=sa_confirmed,
            ma_confirmed=ma_confirmed,
        )
        if k in eff_cusum and fixed_sleeve_cap(k, cfg) is None:
            base_cap *= eff_cusum[k]
        return max(0.0, base_cap)

    eff_floors: dict[str, float] = {}
    if floors:
        for fk, fv in floors.items():
            if fk in non_sleeve_keys:
                continue
            fl_val = min(max(0.0, as_float(fv, 0.0)), _eff_cap(fk))
            if fl_val > 1e-9:
                eff_floors[fk] = fl_val

    def _floor4(x: float) -> float:
        return math.floor(max(0.0, x) * 10_000.0 + 1e-12) / 10_000.0

    def _clamp_key(k: str, cap: float) -> None:
        nonlocal reserve_excess
        cap_val = max(0.0, cap)
        cur = out.get(k, 0.0)
        if cur > cap_val:
            reserve_excess += cur - cap_val
            out[k] = cap_val

    for k in list(out.keys()):
        if k in non_sleeve_keys:
            continue
        _clamp_key(k, _eff_cap(k))
    xs_q_post = _compute_shrunk_sleeve_quality_scores(sleeves)
    if cfg.max_xs_cluster_weight > 0.0:
        reserve_excess += _enforce_xs_cluster_cap_on_weights(
            out,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=xs_q_post,
        )
    if "crisis_cta" in out:
        _clamp_key("crisis_cta", cfg.max_directional_weight)
    if "hyperevm_yield_stack" in out:
        t0_info_ew = sleeves.get("tier0_lending_reserve") or {}
        ys_healthy_ew = bool(t0_info_ew.get("yield_stack_healthy", False))
        ys_apr_ew = as_float(t0_info_ew.get("yield_stack_apr_pct"), 0.0)
        t0_apr_ew = as_float(t0_info_ew.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        if t0_info_ew.get("reserve_blocked"):
            # Preserve existing held principal while blocked; AllocationBudget.limit enforces min(w, held).
            eff_ys_cap = max(0.0, float(cfg.max_yield_stack_weight))
        else:
            eff_ys_cap = (
                _effective_yield_stack_cap(cfg, t0_info_ew)
                if (not cfg.enable_dynamic_reserve_yield_floor or (ys_healthy_ew and ys_apr_ew > max(cfg.yield_stack_min_apr_pct, t0_apr_ew)))
                else _effective_yield_stack_cap(cfg, t0_info_ew, buying=False)
            )
        _clamp_key("hyperevm_yield_stack", eff_ys_cap)

    if internal_hlp_share > 1e-6 and "spot_perp_paper" in out:
        _clamp_key("spot_perp_paper", cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6))
    if "hlp_savings_reserve" in out:
        direct_hlp_cap = max(0.0, cfg.max_hlp_reserve_weight - out.get("spot_perp_paper", 0.0) * internal_hlp_share)
        _clamp_key("hlp_savings_reserve", direct_hlp_cap)

    if "tier0_lending_reserve" in out:
        out["tier0_lending_reserve"] = max(0.0, out["tier0_lending_reserve"] + reserve_excess)
    elif reserve_excess > 0.0:
        out["tier0_lending_reserve"] = reserve_excess

    # Preserve healthy minimum floors after EWMA/normalization without breaching caps or XS cluster limits
    if eff_floors:
        t0_min_ew = max(0.0, float(cfg.min_tier0_reserve_weight))
        if cfg.min_lookthrough_tier0_weight > 0.0:
            child_sw = sum(
                max(0.0, out.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
                for sk in out
                if sk not in non_sleeve_keys
            )
            t0_min_ew = max(0.0, min(t0_min_ew, cfg.min_lookthrough_tier0_weight - child_sw))
        for fk, fl_v in eff_floors.items():
            cur_f = out.get(fk, 0.0)
            if cur_f >= fl_v - 1e-9:
                continue
            need_f = fl_v - cur_f
            if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(fk) == "xs_momentum_cluster":
                xs_sum_now = sum(out.get(xk, 0.0) for xk in out if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster")
                need_f = min(need_f, max(0.0, cfg.max_xs_cluster_weight - xs_sum_now))
            if need_f <= 1e-9:
                continue
            t0_avail = max(0.0, out.get("tier0_lending_reserve", 0.0) - t0_min_ew)
            take_t0 = min(need_f, t0_avail)
            if take_t0 > 1e-9:
                out["tier0_lending_reserve"] -= take_t0
                out[fk] = out.get(fk, 0.0) + take_t0
                need_f -= take_t0
            if need_f > 1e-9:
                donor_keys = [
                    dk
                    for dk in out
                    if dk not in ("tier0_lending_reserve",)
                    and dk != fk
                    and out.get(dk, 0.0) > eff_floors.get(dk, 0.0) + 1e-9
                ]
                donor_tot = sum(out[dk] - eff_floors.get(dk, 0.0) for dk in donor_keys)
                if donor_tot > 1e-9:
                    take_d = min(need_f, donor_tot)
                    for dk in donor_keys:
                        hr = out[dk] - eff_floors.get(dk, 0.0)
                        out[dk] -= take_d * (hr / donor_tot)
                    out[fk] = out.get(fk, 0.0) + take_d

    rounded: dict[str, float] = {}
    for k, v in out.items():
        if k in ("tier0_lending_reserve", "hlp_savings_reserve"):
            continue
        rv = round(v, 4)
        if k not in non_sleeve_keys:
            cap_k = _eff_cap(k)
            if rv > cap_k + 1e-12:
                rv = _floor4(cap_k)
            fl_k = eff_floors.get(k, 0.0)
            if fl_k > 0.0 and rv < round(fl_k, 4) - 1e-12:
                rv = min(round(fl_k, 4), _floor4(cap_k))
        elif k == "crisis_cta" and rv > cfg.max_directional_weight + 1e-12:
            rv = _floor4(cfg.max_directional_weight)
        elif k == "hyperevm_yield_stack":
            t0_hard = sleeves.get("tier0_lending_reserve") or {}
            eff_ys_hard = (
                max(0.0, float(cfg.max_yield_stack_weight))
                if t0_hard.get("reserve_blocked")
                else _effective_yield_stack_cap(cfg, t0_hard)
            )
            if rv > eff_ys_hard + 1e-12:
                rv = _floor4(eff_ys_hard)
        rounded[k] = rv

    if cfg.max_xs_cluster_weight > 0.0:
        _trim_rounded_xs_cluster_overflow(
            rounded,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=xs_q_post,
        )

    if "hlp_savings_reserve" in out:
        sp_rounded = rounded.get("spot_perp_paper", 0.0)
        direct_cap_r = max(0.0, cfg.max_hlp_reserve_weight - sp_rounded * internal_hlp_share)
        rv_hlp = round(out["hlp_savings_reserve"], 4)
        if rv_hlp > direct_cap_r + 1e-12:
            rv_hlp = _floor4(direct_cap_r)
        rounded["hlp_savings_reserve"] = rv_hlp

    other_sum = sum(rounded.values())
    tier0_val = round(1.0 - other_sum, 4)
    if tier0_val < 0.0:
        rounded["tier0_lending_reserve"] = 0.0
        excess_tot = round(sum(rounded.values()) - 1.0, 4)
        if excess_tot > 0.0:
            rem_ex = excess_tot
            # Deduct excess strictly from headroom above healthy floors before ever cutting below a floor
            inferred_floors = dict(eff_floors)
            if not inferred_floors:
                cfg_fl_map = {
                    "cex_dex_paper": cfg.min_healthy_cex_dex_weight,
                    "cross_dex_paper": cfg.min_healthy_cross_dex_weight,
                    "stat_arb_paper": cfg.min_stat_arb_weight,
                    "micro_alpha_paper": cfg.min_micro_alpha_weight,
                    "xsec_alpha_paper": cfg.min_xsec_alpha_weight,
                    "xs_funding_shock_paper": cfg.min_xs_funding_shock_weight,
                    "xs_session_vol_paper": cfg.min_xs_session_vol_weight,
                    "xs_clv_pressure_paper": cfg.min_xs_clv_pressure_weight,
                    "xs_funding_vr_paper": cfg.min_xs_funding_vr_weight,
                }
                for fk_i, fv_i in cfg_fl_map.items():
                    if fv_i > 0.0 and fk_i in rounded:
                        inferred_floors[fk_i] = min(rounded[fk_i], fv_i, _eff_cap(fk_i))
            for dk in sorted(
                (k for k in rounded if k != "tier0_lending_reserve"),
                key=lambda x: rounded[x] - inferred_floors.get(x, 0.0),
                reverse=True,
            ):
                if rem_ex <= 1e-9:
                    break
                hr = max(0.0, round(rounded[dk] - inferred_floors.get(dk, 0.0), 4))
                if hr > 0.0:
                    cut = min(rem_ex, hr)
                    rounded[dk] = round(rounded[dk] - cut, 4)
                    rem_ex = round(rem_ex - cut, 4)
            if rem_ex > 1e-9:
                largest_k = max(rounded, key=lambda x: rounded[x])
                rounded[largest_k] = round(max(0.0, rounded[largest_k] - rem_ex), 4)
    else:
        rounded["tier0_lending_reserve"] = tier0_val

    ordered = {k: rounded[k] for k in out if k in rounded}
    for k, v in rounded.items():
        if k not in ordered:
            ordered[k] = v
    return ordered
