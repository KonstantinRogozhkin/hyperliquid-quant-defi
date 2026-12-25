from __future__ import annotations

from typing import Any

from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.alpha.xsec.features import _compute_coin_liquidity_cap
from hl_quant.alpha.xsec.projection import _clamp_directional_exposure_targets
from hl_quant.alpha.xsec.risk import (
    _apply_opposite_leg_neutrality_trim,
    _project_post_deadband_targets,
    _suppress_dust_resizes,
)
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.stops import StopDecisions, soft_trim_limits_usd
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.num import as_float, opt_finite_float


def trim_after_stops(
    *,
    ctxs: dict[str, dict[str, Any]],
    exit_only: bool,
    cfg: XSecAlphaConfig,
    valuation: Valuation,
    stops: StopDecisions,
    rebalance: RebalancePlan,
) -> None:
    # 4a. Immediate per-coin stop-loss / vol-scaled soft-trim execution on inter-rebalance or exit_only ticks
    if (rebalance.exec_planned_targets is None) and (stops.stopped_coins or stops.soft_trimmed_coins):
        sl_planned: dict[str, float] = {}
        sl_valid: list[str] = []
        sl_frozen_dollar = 0.0
        sl_frozen_beta = 0.0
        sl_betas: dict[str, float] = {}
        sl_soft_targets: dict[str, float] = {}
        for coin in sorted(valuation.positions.keys()):
            cur_pos = valuation.positions[coin]
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0)
            cur_beta = as_float(cur_pos.get("btc_beta"), 1.0)
            c_ctx = ctxs.get(coin)
            if not isinstance(c_ctx, dict) or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0:
                sl_frozen_dollar += cur_signed_ntl
                sl_frozen_beta += cur_signed_ntl * cur_beta
                continue
            sl_valid.append(coin)
            if coin in stops.stopped_coins:
                sl_planned[coin] = 0.0
            elif coin in stops.soft_trimmed_coins:
                st_frac = float(stops.soft_trimmed_coins[coin].get("trim_frac", cfg.soft_trim_fraction))
                trimmed_val = cur_signed_ntl * (1.0 - st_frac)
                if abs(trimmed_val) < cfg.min_position_notional_usd:
                    trimmed_val = 0.0
                sl_planned[coin] = trimmed_val
                sl_soft_targets[coin] = trimmed_val
            else:
                sl_planned[coin] = cur_signed_ntl
            sl_betas[coin] = cur_beta
        if sl_planned:
            sl_before = dict(sl_planned)
            # First proportionally trim worst/largest opposite-side leg(s) to preserve dollar neutrality (INV-08)
            stops.stop_neutrality_trimmed_coins = _apply_opposite_leg_neutrality_trim(
                sl_planned,
                valuation.positions,
                locked_coins=set(stops.stopped_coins.keys()) | set(stops.soft_trimmed_coins.keys()),
                equity_usd=valuation.mid_equity,
                frozen_net_dollar_usd=sl_frozen_dollar,
                cfg=cfg,
            )
            sl_post_net = sl_frozen_dollar + sum(sl_planned.values())
            sl_post_beta = sl_frozen_beta + sum(v * sl_betas.get(c, 1.0) for c, v in sl_planned.items())
            sl_needs_recenter = (
                (abs(sl_post_net) / valuation.mid_equity) > 0.025
                or (
                    cfg.drift_recenter_net_delta_frac > 0.0
                    and (abs(sl_post_net) / valuation.mid_equity) >= cfg.drift_recenter_net_delta_frac
                )
                or (
                    cfg.btc_beta_neutralize
                    and cfg.max_post_deadband_net_beta > 0.0
                    and (abs(sl_post_beta) / valuation.mid_equity) >= cfg.max_post_deadband_net_beta
                )
            )
            if sl_needs_recenter:
                sl_trim_limits = soft_trim_limits_usd(valuation.positions, ctxs, stops.soft_trimmed_coins)
                sl_coin_caps: dict[str, float] = {}
                for c in sl_planned:
                    if c in stops.stopped_coins:
                        sl_coin_caps[c] = 0.0
                        continue
                    if c in stops.soft_trimmed_coins:
                        sl_coin_caps[c] = abs(sl_soft_targets.get(c, sl_planned[c]))
                        continue
                    c_ctx_sl = ctxs.get(c) or {}
                    cap_sl = (
                        _compute_coin_liquidity_cap(
                            c_ctx_sl,
                            cfg=cfg,
                            equity_usd=valuation.mid_equity,
                            n_eligible=len(sl_planned),
                        )
                        * valuation.mid_equity
                    )
                    cap_sl = min(cap_sl, sl_trim_limits.get(c, cap_sl), rebalance.fund_limits_usd.get(c, cap_sl))
                    imp_bps_sl = opt_finite_float(c_ctx_sl.get("impact_spread_bps"))
                    if exit_only or imp_bps_sl is None or imp_bps_sl < 0.0 or imp_bps_sl > cfg.max_impact_spread_bps:
                        cap_sl = min(cap_sl, abs(sl_planned[c]))
                    sl_coin_caps[c] = cap_sl
                sl_planned = _project_post_deadband_targets(
                    sl_planned,
                    sl_planned,
                    [],
                    equity_usd=valuation.mid_equity,
                    max_net_delta_frac=(
                        cfg.max_post_deadband_net_delta_frac if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.0075
                    ),
                    min_position_notional_usd=cfg.min_position_notional_usd,
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    betas=sl_betas,
                    frozen_net_beta_usd=sl_frozen_beta,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    max_single_notional_usd=cfg.max_single_coin_weight * valuation.mid_equity,
                    max_notional_by_coin=sl_coin_caps,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                )
                sl_planned = _clamp_directional_exposure_targets(
                    sl_planned,
                    equity_usd=valuation.mid_equity,
                    max_net_frac=0.02,
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                )
                for c_st in stops.stopped_coins:
                    if c_st in sl_planned:
                        sl_planned[c_st] = 0.0
                for c_trim, trim_v in sl_soft_targets.items():
                    if c_trim in sl_planned and abs(sl_planned[c_trim]) > abs(trim_v) + 1e-6:
                        sl_planned[c_trim] = trim_v
                sl_planned = _suppress_dust_resizes(
                    sl_planned,
                    valuation.positions,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                    equity_usd=valuation.mid_equity,
                    max_net_dollar_frac=(
                        min(cfg.max_post_deadband_net_delta_frac, 0.02)
                        if cfg.max_post_deadband_net_delta_frac > 0.0
                        else 0.02
                    ),
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    betas=sl_betas,
                    frozen_net_beta_usd=sl_frozen_beta,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                )
                for c_trim, trim_v in sl_soft_targets.items():
                    if c_trim in sl_planned and abs(sl_planned[c_trim]) > abs(trim_v) + 1e-6:
                        sl_planned[c_trim] = trim_v
            if any(
                abs(sl_planned.get(c, 0.0) - sl_before.get(c, 0.0)) > 1e-6
                for c in sl_valid
                if c not in stops.stopped_coins and c not in stops.soft_trimmed_coins
            ):
                rebalance.did_drift_recenter = True
            rebalance.exec_planned_targets = sl_planned
            rebalance.exec_valid_coins = sl_valid


def recenter_drift(
    *,
    ctxs: dict[str, dict[str, Any]],
    cfg: XSecAlphaConfig,
    valuation: Valuation,
    rebalance: RebalancePlan,
    reduce_only: bool = False,
) -> None:
    # 4b. Inter-rebalance & failed-signal MTM drift neutrality re-centering (keeps INV-08 strictly green without churning alpha)
    if (rebalance.exec_planned_targets is None) and rebalance.drift_recenter_needed:
        rc_planned: dict[str, float] = {}
        rc_valid: list[str] = []
        rc_frozen_dollar = 0.0
        rc_frozen_beta = 0.0
        rc_betas: dict[str, float] = {}
        for coin in sorted(valuation.positions.keys()):
            cur_pos = valuation.positions[coin]
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0)
            cur_beta = as_float(cur_pos.get("btc_beta"), 1.0)
            c_ctx = ctxs.get(coin)
            if not isinstance(c_ctx, dict) or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0:
                rc_frozen_dollar += cur_signed_ntl
                rc_frozen_beta += cur_signed_ntl * cur_beta
                continue
            rc_valid.append(coin)
            rc_planned[coin] = cur_signed_ntl
            rc_betas[coin] = cur_beta
        if rc_planned:
            rc_trim_limits = soft_trim_limits_usd(valuation.positions, ctxs, {})
            rc_coin_caps: dict[str, float] = {}
            for c in rc_planned:
                c_ctx_rc = ctxs.get(c) or {}
                cap_rc = (
                    _compute_coin_liquidity_cap(
                        c_ctx_rc,
                        cfg=cfg,
                        equity_usd=valuation.mid_equity,
                        n_eligible=len(rc_planned),
                    )
                    * valuation.mid_equity
                )
                cap_rc = min(cap_rc, rc_trim_limits.get(c, cap_rc), rebalance.fund_limits_usd.get(c, cap_rc))
                imp_bps_rc = opt_finite_float(c_ctx_rc.get("impact_spread_bps"))
                if reduce_only or imp_bps_rc is None or imp_bps_rc < 0.0 or imp_bps_rc > cfg.max_impact_spread_bps:
                    # Exit-only spread band or a tripped breaker: never expand the leg during drift recentering.
                    cap_rc = min(cap_rc, abs(rc_planned[c]))
                rc_coin_caps[c] = cap_rc
            recentered = _project_post_deadband_targets(
                rc_planned,
                rc_planned,
                [],
                equity_usd=valuation.mid_equity,
                max_net_delta_frac=(
                    cfg.max_post_deadband_net_delta_frac if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.0075
                ),
                min_position_notional_usd=cfg.min_position_notional_usd,
                frozen_net_dollar_usd=rc_frozen_dollar,
                betas=rc_betas,
                frozen_net_beta_usd=rc_frozen_beta,
                max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                max_single_notional_usd=cfg.max_single_coin_weight * valuation.mid_equity,
                max_notional_by_coin=rc_coin_caps,
                min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
            )
            recentered = _clamp_directional_exposure_targets(
                recentered,
                equity_usd=valuation.mid_equity,
                max_net_frac=0.02,
                frozen_net_dollar_usd=rc_frozen_dollar,
                min_position_notional_usd=cfg.min_position_notional_usd,
            )
            recentered = _suppress_dust_resizes(
                recentered,
                valuation.positions,
                min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                equity_usd=valuation.mid_equity,
                max_net_dollar_frac=(
                    min(cfg.max_post_deadband_net_delta_frac, 0.02)
                    if cfg.max_post_deadband_net_delta_frac > 0.0
                    else 0.02
                ),
                frozen_net_dollar_usd=rc_frozen_dollar,
                betas=rc_betas,
                frozen_net_beta_usd=rc_frozen_beta,
                max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
            )
            if any(abs(recentered.get(c, 0.0) - rc_planned.get(c, 0.0)) > 1e-6 for c in rc_valid):
                rebalance.did_drift_recenter = True
                rebalance.exec_planned_targets = recentered
                rebalance.exec_valid_coins = rc_valid
