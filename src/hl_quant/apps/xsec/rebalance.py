from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.alpha.xsec.config import (
    DATA_GAP_HOLD_HOURS,
    MS_PER_HOUR,
    LinearEmaXSecConfig,
    XSecAlphaConfig,
    _int_safe,
)
from hl_quant.alpha.xsec.features import _compute_coin_liquidity_cap, _compute_one_way_cost_bps
from hl_quant.alpha.xsec.projection import _clamp_directional_exposure_targets
from hl_quant.alpha.xsec.risk import _normalize_dvol_snapshot, _project_post_deadband_targets, _suppress_dust_resizes
from hl_quant.apps.xsec.fund_limits import LEG_LIMIT_BAND, fund_leg_limits
from hl_quant.apps.xsec.signals import DATA_GAP_REASONS
from hl_quant.apps.xsec.stops import StopDecisions, soft_trim_limits_usd
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection


def requires_drift_recenter(
    *, cfg: XSecAlphaConfig, mid_equity: float, pre_net_dollar: float, pre_net_beta_usd: float
) -> bool:
    return (
        (abs(pre_net_dollar) / mid_equity) > 0.025
        or (
            cfg.drift_recenter_net_delta_frac > 0.0
            and (abs(pre_net_dollar) / mid_equity) >= cfg.drift_recenter_net_delta_frac
        )
        or (
            cfg.btc_beta_neutralize
            and cfg.max_post_deadband_net_beta > 0.0
            and (abs(pre_net_beta_usd) / mid_equity) >= cfg.max_post_deadband_net_beta
        )
    )


@dataclass(slots=True)
class RebalancePlan:
    rebal_due: bool
    drift_recenter_needed: bool
    did_rebalance: bool
    did_drift_recenter: bool
    rebal_turnover_usd: float
    sig_meta: dict[str, Any]
    exec_planned_targets: dict[str, float] | None
    exec_valid_coins: list[str]
    allow_selective_rotation: bool = False
    # Largest notional per coin that keeps the live fund within its coin limit; empty outside the fund.
    fund_limits_usd: dict[str, float] = field(default_factory=dict)


def schedule_rebalance(
    *,
    ts_ms: int,
    state: dict[str, Any],
    exit_only: bool,
    cfg: XSecAlphaConfig,
    candles: dict[str, list[dict[str, Any]]],
    config_epoch_changed: bool,
    force_rebalance: bool,
    valuation: Valuation,
    entries_halted: bool = False,
) -> RebalancePlan:
    # 4. Scheduled Cross-Sectional Rebalance (every rebalance_interval_hours, initial open, or immediate DD halt)
    last_rebal_ms = int(state.get("last_rebalance_ms") or 0)
    dd_emergency_flatten = (
        (not valuation.nav_guard_triggered)
        and (valuation.dd_cur >= cfg.dd_halt_entries_pct)
        and bool(valuation.positions)
    )
    pre_net_dollar = sum(as_float(p.get("signed_notional_usd")) for p in valuation.positions.values())
    pre_net_beta_usd = sum(
        as_float(p.get("signed_notional_usd")) * as_float(p.get("btc_beta"), 1.0) for p in valuation.positions.values()
    )
    drift_recenter_needed = (
        (not valuation.nav_guard_triggered)
        and (not exit_only)
        and len(valuation.positions) >= 1
        and (len(valuation.positions) >= 2 or bool(candles))
        and requires_drift_recenter(
            cfg=cfg, mid_equity=valuation.mid_equity, pre_net_dollar=pre_net_dollar, pre_net_beta_usd=pre_net_beta_usd
        )
    )
    rebal_jitter_ms = min(300_000, int(0.1 * max(0.0, float(cfg.rebalance_interval_hours)) * MS_PER_HOUR))
    rebal_due = dd_emergency_flatten or (
        (not valuation.nav_guard_triggered)
        and (not exit_only)
        and (not entries_halted)
        and (
            force_rebalance
            or config_epoch_changed
            or last_rebal_ms <= 0
            or (ts_ms - last_rebal_ms) >= max(0, int(cfg.rebalance_interval_hours * MS_PER_HOUR) - rebal_jitter_ms)
        )
    )
    did_rebalance = False
    did_drift_recenter = False
    rebal_turnover_usd = 0.0
    sig_meta: dict[str, Any] = dict(state.get("last_signal_meta") or {})
    exec_planned_targets: dict[str, float] | None = None
    exec_valid_coins: list[str] = []

    return RebalancePlan(
        rebal_due=rebal_due,
        drift_recenter_needed=drift_recenter_needed,
        did_rebalance=did_rebalance,
        did_drift_recenter=did_drift_recenter,
        rebal_turnover_usd=rebal_turnover_usd,
        sig_meta=sig_meta,
        exec_planned_targets=exec_planned_targets,
        exec_valid_coins=exec_valid_coins,
        allow_selective_rotation=not (force_rebalance or exit_only or config_epoch_changed),
    )


def _data_gap_betas(
    state: dict[str, Any], positions: dict[str, dict[str, Any]], latent: dict[str, float], *, ts_ms: int
) -> dict[str, float]:
    """Held coins that may keep their leg through a gap in their data, with their last known beta.

    A leg whose latent weight is gone or points the other way was already on its way out; it is not held.
    """
    since = dict_or_empty(state.get("data_gap_since_ms"))
    return {
        coin: as_float(pos.get("btc_beta"), 1.0)
        for coin, pos in positions.items()
        if latent.get(coin, 0.0) * as_float(pos.get("signed_notional_usd"), 0.0) > 0.0
        and ts_ms - _int_safe(since.get(coin), ts_ms) < DATA_GAP_HOLD_HOURS * MS_PER_HOUR
    }


def _record_data_gaps(
    state: dict[str, Any], positions: dict[str, dict[str, Any]], sig_meta: dict[str, Any], *, ts_ms: int
) -> None:
    """Remember since when each held coin has no usable data."""
    if sig_meta.get("reason") == "btc_history_unavailable":
        return  # no coin was checked on this tick
    since = dict_or_empty(state.get("data_gap_since_ms"))
    rejected = dict_or_empty(sig_meta.get("rejected"))
    gaps = {c: _int_safe(since.get(c), ts_ms) for c in positions if rejected.get(c) in DATA_GAP_REASONS}
    if gaps:
        state["data_gap_since_ms"] = gaps
    else:
        state.pop("data_gap_since_ms", None)


def plan_targets(
    *,
    ts_ms: int,
    state_dir: Path,
    state: dict[str, Any],
    ctxs: dict[str, dict[str, Any]],
    client: httpx.Client | None,
    cfg: XSecAlphaConfig,
    btc_dvol_snap: dict[str, Any] | tuple[float | None, float | None] | None,
    live_ctxs: dict[str, dict[str, Any]] | None,
    candles: dict[str, list[dict[str, Any]]],
    fund_hist: dict[str, list[dict[str, Any]]],
    precomputed_betas: dict[str, float] | None,
    weight_model: Callable[..., tuple[dict[str, float], dict[str, Any]]],
    valuation: Valuation,
    stops: StopDecisions,
    rebalance: RebalancePlan,
) -> None:
    if stops.stopped_coins or stops.soft_trimmed_coins:
        rebalance.allow_selective_rotation = False
    fund_limits = {
        c: w * valuation.mid_equity
        for c, w in fund_leg_limits(state_dir, cfg.strategy_id, {*ctxs, *valuation.positions}, ts_ms).items()
    }
    rebalance.fund_limits_usd = fund_limits
    if cfg.use_promoted_alpha_pool and (not rebalance.rebal_due or valuation.dd_cur >= cfg.dd_halt_entries_pct):
        # The pool trades every rebalance_interval_hours, but admission requires a model tracker and
        # pool_summary.json no older than 3h and within 15 min of the latest tick, and the tracker
        # credits at most 2h per step. Evaluate the models every tick; only a rebalance trades them.
        weight_model(
            live_ctxs=ctxs,
            candles_by_coin=candles,
            funding_by_coin=fund_hist,
            now_ms=ts_ms,
            cfg=cfg,
            prev_weights=None,
            effective_gross_leverage=cfg.target_gross_leverage,
            equity_usd=valuation.mid_equity,
            held_coins=frozenset(valuation.positions.keys()),
            precomputed_betas=precomputed_betas,
            cooldown_coins=stops.active_stop_excluded,
            state_dir=state_dir,
        )
    if rebalance.rebal_due:
        # Drawdown brake: halve leverage above dd_half_leverage_pct, flatten above dd_halt_entries_pct
        eff_gross = 0.0
        linear_latent: dict[str, float] | None = None
        ema_prev_weights: dict[str, float] = {}
        trim_limits = soft_trim_limits_usd(valuation.positions, ctxs, stops.soft_trimmed_coins)
        dvol_guard_active = False
        if valuation.dd_cur >= cfg.dd_halt_entries_pct:
            target_weights: dict[str, float] = {}
            rebalance.sig_meta = {
                "reason": f"dd_halt({valuation.dd_cur:.2f}%)",
                "gross_leverage": 0.0,
                "intentional_flatten": True,
            }
        else:
            eff_gross = cfg.target_gross_leverage * (0.5 if valuation.dd_cur >= cfg.dd_half_leverage_pct else 1.0)
            dvol_guard_info: dict[str, Any] = {
                "enabled": bool(cfg.enable_dvol_spike_guard),
                "active": False, "gross_scale": 1.0,
                "observed_at_ms": ts_ms,  # the fund reads the level as its second source of BTC DVOL
            }
            if cfg.enable_dvol_spike_guard:
                dvol_raw: Any = btc_dvol_snap
                if dvol_raw is None and (client is not None or live_ctxs is None):
                    try:
                        from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

                        if client is not None:
                            dvol_raw = fetch_deribit_btc_dvol(client, now_ms=ts_ms)
                        else:
                            with make_client(timeout=5.0, retries=1) as dvol_client:
                                dvol_raw = fetch_deribit_btc_dvol(dvol_client, now_ms=ts_ms)
                    except Exception:
                        dvol_raw = {"ok": False}
                dvol_doc = _normalize_dvol_snapshot(dvol_raw)
                if bool(dvol_doc.get("ok")):
                    cur_dv = opt_finite_float(dvol_doc.get("btc_dvol"))
                    cur_dv_ratio = opt_finite_float(dvol_doc.get("btc_dvol_24h_ratio"))
                    dvol_guard_info["btc_dvol"] = round(cur_dv, 2) if cur_dv is not None else None
                    dvol_guard_info["btc_dvol_24h_ratio"] = round(cur_dv_ratio, 4) if cur_dv_ratio is not None else None
                    eff_ratio_thresh = float(cfg.dvol_spike_24h_ratio)
                    if cfg.use_relative_dvol_guard and cur_dv_ratio is not None:
                        rel_ratio_thresh = (
                            max(eff_ratio_thresh, 1.15) if abs(eff_ratio_thresh - 1.12) < 1e-9 else eff_ratio_thresh
                        )
                        is_dv_spike = bool(
                            (cur_dv is not None and cur_dv > float(cfg.dvol_extreme_panic_level))
                            or (
                                cur_dv_ratio > rel_ratio_thresh
                                and (cur_dv is None or cur_dv >= float(cfg.dvol_spike_ratio_min_level))
                            )
                        )
                        dvol_guard_info["mode"] = "relative_24h"
                        dvol_guard_info["ratio_threshold"] = round(rel_ratio_thresh, 4)
                    else:
                        is_dv_spike = bool(
                            (cur_dv is not None and cur_dv > float(cfg.dvol_spike_level))
                            or (
                                cur_dv_ratio is not None
                                and cur_dv_ratio > eff_ratio_thresh
                                and (cur_dv is None or cur_dv >= float(cfg.dvol_spike_ratio_min_level))
                            )
                        )
                        dvol_guard_info["mode"] = "static_fallback" if cfg.use_relative_dvol_guard else "static"
                    if is_dv_spike:
                        dv_scale = max(0.05, min(1.0, float(cfg.dvol_spike_gross_scale)))
                        eff_gross *= dv_scale
                        dvol_guard_active = True
                        dvol_guard_info["active"] = True
                        dvol_guard_info["gross_scale"] = round(dv_scale, 4)
            state["dvol_guard"] = dvol_guard_info
            cur_weights = {
                c: as_float(p.get("signed_notional_usd")) / valuation.mid_equity
                for c, p in valuation.positions.items()
                if abs(as_float(p.get("signed_notional_usd"))) > 1e-6
            }
            # Persist and accumulate latent smoothed EMA target weights separately from executed
            # positions so sub-deadband hourly EMA steps (e.g. alpha=0.04 vs 3% deadband) accumulate
            # smoothly across ticks until they breach the turnover deadband instead of freezing.
            ema_prev_weights = cur_weights
            if cfg.weight_ema_alpha < 1.0:
                raw_latent = state.get("latent_target_weights")
                if isinstance(raw_latent, dict) and raw_latent:
                    parsed_latent = {
                        str(k): float(v)
                        for k, v in raw_latent.items()
                        if isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(float(v))
                        and abs(float(v)) > 1e-8
                    }
                    if parsed_latent:
                        ema_prev_weights = parsed_latent
                elif isinstance(raw_latent, dict) and isinstance(cfg, LinearEmaXSecConfig) and cfg.linear_target_ema:
                    # An emptied average restarts from the fresh book, never from executed positions.
                    ema_prev_weights = {}
            target_weights, rebalance.sig_meta = weight_model(
                live_ctxs=ctxs,
                candles_by_coin=candles,
                funding_by_coin=fund_hist,
                now_ms=ts_ms,
                cfg=cfg,
                prev_weights=ema_prev_weights,
                effective_gross_leverage=eff_gross,
                equity_usd=valuation.mid_equity,
                held_coins=frozenset(valuation.positions.keys()),
                precomputed_betas=precomputed_betas,
                cooldown_coins=stops.active_stop_excluded,
                state_dir=state_dir,
                data_gap_betas=_data_gap_betas(state, valuation.positions, ema_prev_weights, ts_ms=ts_ms),
                coin_weight_limits={
                    c: min(v, trim_limits.get(c, v)) / valuation.mid_equity for c, v in {**trim_limits, **fund_limits}.items()
                },
            )
            _record_data_gaps(state, valuation.positions, rebalance.sig_meta, ts_ms=ts_ms)
            linear_latent = rebalance.sig_meta.pop("latent_weights", None)
            if linear_latent is not None:
                # Linear EMA: the unprojected average is the state; the projected target is only its output.
                state["latent_target_weights"] = {
                    c: round(float(w), 8) for c, w in linear_latent.items() if abs(float(w)) > 1e-8
                }
            if cfg.enable_dvol_spike_guard:
                rebalance.sig_meta = {**rebalance.sig_meta, "dvol_guard": dvol_guard_info}
            if not target_weights and rebalance.sig_meta.get("reason") in (
                "insufficient_liquid_universe",
                "btc_history_unavailable",
                "insufficient_funding_history",
                "insufficient_session_vol_history",
                "insufficient_wave4_factor_history",
            ):
                rsn_str = str(rebalance.sig_meta.get("reason") or "other")
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol="BTC" if rsn_str == "btc_history_unavailable" else "BASKET",
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="other",
                    detail=(
                        "btc_history_unavailable"
                        if rsn_str == "btc_history_unavailable"
                        else f"eligible={rebalance.sig_meta.get('alpha_count', 0)}<{cfg.min_active_coins}"
                    ),
                )

        intentional_flatten = (
            bool(rebalance.sig_meta.get("intentional_flatten")) or valuation.dd_cur >= cfg.dd_halt_entries_pct
        )
        if target_weights or (intentional_flatten and valuation.positions):
            rebalance.did_rebalance = True
            state["last_rebalance_ms"] = ts_ms
            state["rebalance_count"] = int(state.get("rebalance_count") or 0) + 1
            state["last_signal_meta"] = rebalance.sig_meta

            deadband_usd = max(cfg.min_position_notional_usd, valuation.mid_equity * cfg.rebalance_deadband_frac)
            # Defensive uniform scale if any leg still exceeds OI cap (preserves dollar + BTC-beta neutrality)
            oi_scale = 1.0
            if target_weights and cfg.max_coin_oi_share > 0.0:
                for c_chk, w_chk in target_weights.items():
                    c_oi_chk = as_float((ctxs.get(c_chk) or {}).get("oi_usd"), 0.0)
                    raw_abs = abs(w_chk * valuation.mid_equity)
                    if c_oi_chk > 0.0 and raw_abs > c_oi_chk * cfg.max_coin_oi_share:
                        oi_scale = min(oi_scale, (c_oi_chk * cfg.max_coin_oi_share) / raw_abs)
            defensive_gross_cut = bool(dvol_guard_active or valuation.dd_cur >= cfg.dd_half_leverage_pct)
            # A leg without fresh history is not traded on the signal, but stops, soft trims and the defensive
            # gross cut need only its live price and still apply.
            gap_held = set() if intentional_flatten else set(rebalance.sig_meta.get("data_gap_held") or ())
            frozen_gap_coins = {
                c
                for c in gap_held - stops.stopped_coins.keys() - stops.soft_trimmed_coins.keys()
                if not defensive_gross_cut
                or abs(target_weights.get(c, 0.0) * oi_scale * valuation.mid_equity)
                >= abs(as_float((valuation.positions.get(c) or {}).get("signed_notional_usd"), 0.0))
            }
            if linear_latent is not None:
                pass  # already stored above, unprojected
            elif intentional_flatten and not target_weights:
                state["latent_target_weights"] = {}
            elif target_weights:
                state["latent_target_weights"] = {
                    c: round(float(w) * oi_scale, 8)
                    for c, w in target_weights.items()
                    if abs(float(w) * oi_scale) > 1e-8
                } | {c: ema_prev_weights[c] for c in frozen_gap_coins}
            all_coins = sorted(set(valuation.positions.keys()) | set(target_weights.keys()))
            max_leg = min(cfg.max_single_coin_weight, cfg.max_effective_coin_weight) * valuation.mid_equity
            if tighter := {c: v for c, v in fund_limits.items() if c in target_weights and v < max_leg}:
                rebalance.sig_meta["fund_coin_limits"] = {c: round(v / valuation.mid_equity, 4) for c, v in tighter.items()}
            over_fund_limit = {
                c
                for c, p in valuation.positions.items()
                if abs(as_float(p.get("signed_notional_usd"))) > fund_limits.get(c, math.inf) * (1.0 + LEG_LIMIT_BAND)
            }
            # Phase A: compute initial post-dust & post-deadband planned target notionals
            raw_targets_map: dict[str, float] = {}
            planned_targets_map: dict[str, float] = {}
            skipped_deadband_coins: list[str] = []
            spread_capped_coins: dict[str, float] = {}
            valid_exec_coins: list[str] = []
            frozen_net_dollar_usd = 0.0
            frozen_net_beta_usd = 0.0
            for coin in all_coins:
                c_ctx = ctxs.get(coin)
                if (
                    coin in frozen_gap_coins
                    or not isinstance(c_ctx, dict)
                    or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0
                ):
                    cur_unpriced = valuation.positions.get(coin)
                    if cur_unpriced is not None:
                        u_ntl = as_float(cur_unpriced.get("signed_notional_usd"), 0.0)
                        frozen_net_dollar_usd += u_ntl
                        frozen_net_beta_usd += u_ntl * as_float(cur_unpriced.get("btc_beta"), 1.0)
                    continue
                valid_exec_coins.append(coin)
                raw_t = target_weights.get(coin, 0.0) * oi_scale * valuation.mid_equity
                raw_t = math.copysign(min(abs(raw_t), fund_limits.get(coin, math.inf)), raw_t)
                if coin in stops.stopped_coins or (
                    coin in stops.stop_loss_cooldowns and valuation.positions.get(coin) is None
                ):
                    raw_t = 0.0
                    raw_targets_map[coin] = 0.0
                    planned_targets_map[coin] = 0.0
                    spread_capped_coins[coin] = 0.0
                    continue
                if coin in stops.soft_trimmed_coins and valuation.positions.get(coin) is not None:
                    cur_signed_st = as_float(valuation.positions[coin].get("signed_notional_usd"), 0.0)
                    st_cap_abs = trim_limits[coin]
                    if (raw_t * cur_signed_st) > 0.0 and abs(raw_t) > st_cap_abs:
                        raw_t = math.copysign(st_cap_abs, cur_signed_st)
                    if abs(raw_t) < cfg.min_position_notional_usd:
                        raw_t = 0.0
                    raw_targets_map[coin] = raw_t
                    planned_targets_map[coin] = raw_t
                    spread_capped_coins[coin] = abs(raw_t)
                    continue
                if abs(raw_t) < cfg.min_position_notional_usd:
                    raw_t = 0.0
                if coin in gap_held:
                    # Defensive cut of a leg without fresh history: reduce it, never flip or expand it.
                    if raw_t * as_float((valuation.positions.get(coin) or {}).get("signed_notional_usd"), 0.0) <= 0.0:
                        raw_t = 0.0
                    raw_targets_map[coin] = raw_t
                    planned_targets_map[coin] = raw_t
                    spread_capped_coins[coin] = abs(raw_t)
                    continue
                cur_pos = valuation.positions.get(coin)
                cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
                if coin in trim_limits and raw_t * cur_signed_ntl > 0.0:
                    raw_t = math.copysign(min(abs(raw_t), trim_limits[coin]), raw_t)
                raw_targets_map[coin] = raw_t
                delta_ntl = raw_t - cur_signed_ntl
                is_closing = raw_t == 0.0 and cur_pos is not None
                is_opening = raw_t != 0.0 and cur_pos is None
                is_flip = (cur_signed_ntl * raw_t) < -1e-6
                # Never let turnover deadband suppress defensive DVOL / DD risk reductions on open books
                is_defensive_trim = bool(defensive_gross_cut and abs(raw_t) < abs(cur_signed_ntl) - 1e-6)
                rel_deadband_usd = (
                    max(0.0, float(cfg.relative_no_trade_buffer_frac)) * max(abs(raw_t), abs(cur_signed_ntl))
                    if cfg.relative_no_trade_buffer_frac > 0.0
                    else 0.0
                )
                eff_coin_deadband_usd = max(deadband_usd, rel_deadband_usd)
                imp_bps_cur = opt_finite_float(c_ctx.get("impact_spread_bps"))
                in_spread_hysteresis = bool(imp_bps_cur is not None and imp_bps_cur > cfg.max_impact_spread_bps)
                in_spread_hysteresis_expand = bool(
                    cur_pos is not None and in_spread_hysteresis and abs(raw_t) > abs(cur_signed_ntl) + 1e-6
                )
                if cur_pos is not None and is_flip and in_spread_hysteresis:
                    # Exit-only hysteresis band: permit closing the existing leg, but suppress
                    # opening a fresh opposite-side position until live spread returns within entry cap.
                    raw_targets_map[coin] = 0.0
                    planned_targets_map[coin] = 0.0
                    spread_capped_coins[coin] = 0.0
                elif (not is_closing) and (not is_opening) and (not is_flip) and in_spread_hysteresis_expand:
                    # Keep liquidity-blocked expansions out of skipped_deadband_coins so neutrality
                    # projection can never un-skip and expand a wide-spread coin past its held size.
                    raw_targets_map[coin] = cur_signed_ntl
                    planned_targets_map[coin] = cur_signed_ntl
                    spread_capped_coins[coin] = abs(cur_signed_ntl)
                elif (
                    (not is_closing)
                    and (not is_opening)
                    and (not is_flip)
                    and (not is_defensive_trim)
                    and coin not in over_fund_limit
                    and abs(delta_ntl) < eff_coin_deadband_usd
                ):
                    planned_targets_map[coin] = cur_signed_ntl
                    skipped_deadband_coins.append(coin)
                else:
                    edge_cost_blocked = False
                    if (
                        cfg.min_expected_edge_to_cost_ratio > 0.0
                        and raw_t != 0.0
                        and (not is_closing)
                        and (not is_defensive_trim)
                        and (is_opening or is_flip or abs(raw_t) > abs(cur_signed_ntl))
                    ):
                        score_c = abs(as_float((rebalance.sig_meta.get("scores") or {}).get(coin), 0.0))
                        vol_c = max(1e-4, as_float((rebalance.sig_meta.get("vols") or {}).get(coin), 0.01))
                        exp_edge_bps = (
                            score_c * vol_c * math.sqrt(max(1.0, float(cfg.rebalance_interval_hours))) * 1e4 * 0.05
                        )
                        eff_imp_c = (
                            imp_bps_cur
                            if (imp_bps_cur is not None and imp_bps_cur >= 0.0)
                            else cfg.max_impact_spread_bps
                        )
                        _, _, one_way_bps_c = _compute_one_way_cost_bps(cfg, eff_imp_c)
                        rt_cost_bps_c = 2.0 * one_way_bps_c
                        if exp_edge_bps < float(cfg.min_expected_edge_to_cost_ratio) * max(rt_cost_bps_c, 1e-6):
                            edge_cost_blocked = True
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue="hyperliquid",
                                apr_pct=exp_edge_bps,
                                reason="edge_to_cost",
                                detail=f"edge={exp_edge_bps:.1f}bps<{cfg.min_expected_edge_to_cost_ratio:.2f}x*{rt_cost_bps_c:.1f}bps",
                            )
                    if edge_cost_blocked:
                        held_target = 0.0 if (is_opening or is_flip) else cur_signed_ntl
                        planned_targets_map[coin] = held_target
                        spread_capped_coins[coin] = abs(held_target)
                    else:
                        planned_targets_map[coin] = raw_t
                        if in_spread_hysteresis:
                            spread_capped_coins[coin] = abs(raw_t)

            # Enforce guarded gross leverage ceiling when defensive DVOL / DD cut is active
            if defensive_gross_cut and eff_gross > 0.0:
                max_guarded_gross_usd = eff_gross * oi_scale * valuation.mid_equity
                planned_gross_usd = sum(abs(v) for v in planned_targets_map.values())
                if planned_gross_usd > max_guarded_gross_usd * 1.02 and planned_gross_usd > 1e-6:
                    # First apply exact raw targets on any remaining skipped legs before proportional cap
                    for c_sk in list(skipped_deadband_coins):
                        planned_targets_map[c_sk] = raw_targets_map.get(c_sk, 0.0)
                    skipped_deadband_coins.clear()
                    planned_gross_usd = sum(abs(v) for v in planned_targets_map.values())
                    if planned_gross_usd > max_guarded_gross_usd * 1.02 and planned_gross_usd > 1e-6:
                        g_scale = max_guarded_gross_usd / planned_gross_usd
                        for c_k, v_k in list(planned_targets_map.items()):
                            nv = v_k * g_scale
                            planned_targets_map[c_k] = nv if abs(nv) >= cfg.min_position_notional_usd else 0.0

            # Phase B: Post-deadband dollar & BTC-beta neutrality guard (accounts for unpriced/frozen legs)
            if (not intentional_flatten) and (
                cfg.max_post_deadband_net_delta_frac > 0.0
                or (cfg.btc_beta_neutralize and cfg.max_post_deadband_net_beta > 0.0)
            ):
                sig_betas = dict_or_empty(rebalance.sig_meta.get("betas"))
                proj_betas = {
                    c: as_float(sig_betas.get(c), as_float((valuation.positions.get(c) or {}).get("btc_beta"), 1.0))
                    for c in planned_targets_map
                }
                proj_coin_caps: dict[str, float] = {}
                n_elig_p = _int_safe(rebalance.sig_meta.get("eligible_count"), len(planned_targets_map))
                sig_vols_24h = dict_or_empty(rebalance.sig_meta.get("vols_24h_daily"))
                for c in planned_targets_map:
                    c_ctx_p = ctxs.get(c) or {}
                    cap_c_w_p = _compute_coin_liquidity_cap(
                        c_ctx_p,
                        cfg=cfg,
                        equity_usd=valuation.mid_equity,
                        n_eligible=n_elig_p,
                    )
                    v24_p = as_float(sig_vols_24h.get(c), 0.0)
                    if cfg.max_coin_daily_vol_risk_pct > 0.0 and v24_p > 1e-6:
                        cap_c_w_p = min(cap_c_w_p, float(cfg.max_coin_daily_vol_risk_pct) / v24_p)
                    cap_c = cap_c_w_p * valuation.mid_equity
                    if c in spread_capped_coins:
                        cap_c = min(cap_c, spread_capped_coins[c])
                    cap_c = min(cap_c, trim_limits.get(c, cap_c), fund_limits.get(c, cap_c))
                    imp_bps_p = opt_finite_float(c_ctx_p.get("impact_spread_bps"))
                    if imp_bps_p is None or imp_bps_p < 0.0 or imp_bps_p > cfg.max_impact_spread_bps:
                        # Universally cap every exit-only / wide-spread leg (including deadband-held legs)
                        # so neutrality projection can never expand it beyond its planned/held notional.
                        cap_c = min(cap_c, abs(planned_targets_map[c]))
                    proj_coin_caps[c] = cap_c
                planned_targets_map = _project_post_deadband_targets(
                    planned_targets_map,
                    raw_targets_map,
                    skipped_deadband_coins,
                    equity_usd=valuation.mid_equity,
                    max_net_delta_frac=min(cfg.max_post_deadband_net_delta_frac, 0.02)
                    if cfg.max_post_deadband_net_delta_frac > 0.0
                    else 0.02,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    betas=proj_betas,
                    frozen_net_beta_usd=frozen_net_beta_usd,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    max_single_notional_usd=cfg.max_single_coin_weight * valuation.mid_equity,
                    max_notional_by_coin=proj_coin_caps,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                )
            if not intentional_flatten:
                planned_targets_map = _clamp_directional_exposure_targets(
                    planned_targets_map,
                    equity_usd=valuation.mid_equity,
                    max_net_frac=0.02,
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                )
                sig_betas_dust = dict_or_empty(rebalance.sig_meta.get("betas"))
                dust_betas = {
                    c: as_float(
                        sig_betas_dust.get(c), as_float((valuation.positions.get(c) or {}).get("btc_beta"), 1.0)
                    )
                    for c in planned_targets_map
                }
                planned_targets_map = _suppress_dust_resizes(
                    planned_targets_map,
                    {c: p for c, p in valuation.positions.items() if c not in over_fund_limit},
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                    equity_usd=valuation.mid_equity,
                    max_net_dollar_frac=(
                        min(cfg.max_post_deadband_net_delta_frac, 0.02)
                        if cfg.max_post_deadband_net_delta_frac > 0.0
                        else 0.02
                    ),
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    betas=dust_betas,
                    frozen_net_beta_usd=frozen_net_beta_usd,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    relative_deadband_frac=min(0.20, max(0.0, float(cfg.relative_no_trade_buffer_frac))),
                )
            rebalance.exec_planned_targets = planned_targets_map
            rebalance.exec_valid_coins = valid_exec_coins
