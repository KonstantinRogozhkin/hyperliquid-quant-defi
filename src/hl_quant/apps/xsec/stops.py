from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.xsec.config import MS_PER_HOUR, XSecAlphaConfig, _int_safe
from hl_quant.alpha.xsec.risk import _estimate_coin_horizon_sigma_bps
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.num import as_float


@dataclass(slots=True)
class StopDecisions:
    stop_loss_cooldowns: dict[str, int]
    stopped_coins: dict[str, float]
    soft_trimmed_coins: dict[str, dict[str, float]]
    stop_neutrality_trimmed_coins: set[str]
    active_stop_excluded: set[str]


def soft_trim_limits_usd(
    positions: dict[str, dict[str, Any]],
    ctxs: dict[str, dict[str, Any]],
    soft_trimmed: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Largest notional a soft-trimmed leg may have: the size left by the trim, at the live price.

    Without it the unchanged signal buys the trimmed half back on the next rebalance. The limit lasts while
    the leg loses (``evaluate_stops`` lifts it at break-even) and dies with the position.
    """
    limits: dict[str, float] = {}
    for coin, pos in positions.items():
        if coin in soft_trimmed:
            kept = 1.0 - float(soft_trimmed[coin]["trim_frac"])
            limits[coin] = abs(as_float(pos.get("signed_notional_usd"), 0.0)) * kept
            continue
        max_qty = as_float(pos.get("soft_trim_max_qty"), 0.0)
        mark_px = as_float((ctxs.get(coin) or {}).get("mark_px"), as_float(pos.get("last_mark_px"), 0.0))
        if max_qty > 0.0 and mark_px > 0.0:
            limits[coin] = max_qty * mark_px
    return limits


def evaluate_stops(
    *,
    ts_ms: int,
    state: dict[str, Any],
    ctxs: dict[str, dict[str, Any]],
    cfg: XSecAlphaConfig,
    candles: dict[str, list[dict[str, Any]]],
    config_epoch_changed: bool,
    valuation: Valuation,
) -> StopDecisions:
    # 3b. Per-coin tail stop-loss & cooldown enforcement (runs on every tick, including inter-rebalance)
    raw_cooldowns = state.get("stop_loss_cooldowns")
    clear_stale_cd = config_epoch_changed
    stop_loss_cooldowns: dict[str, int] = (
        {}
        if clear_stale_cd
        else {
            str(c): _int_safe(exp_ms, 0)
            for c, exp_ms in (raw_cooldowns.items() if isinstance(raw_cooldowns, dict) else ())
            if str(c).strip()
            and _int_safe(exp_ms, 0) > ts_ms
            and not (cfg.btc_beta_neutralize and str(c).strip().upper() == "BTC")
        }
    )
    stopped_coins: dict[str, float] = {}
    stale_stopped_coins: dict[str, float] = {}
    soft_trimmed_coins: dict[str, dict[str, float]] = {}
    stop_neutrality_trimmed_coins: set[str] = set()
    if (not valuation.nav_guard_triggered) and cfg.per_coin_stop_loss_bps > 0.0 and valuation.positions:
        stop_thresh_bps = float(cfg.per_coin_stop_loss_bps)
        cd_ms = int(max(0.0, float(cfg.per_coin_stop_cooldown_hours)) * MS_PER_HOUR)
        prior_sig_meta = state.get("last_signal_meta") if isinstance(state.get("last_signal_meta"), dict) else None
        for coin_sl, pos_sl in valuation.positions.items():
            # Never stop-loss or cooldown BTC when it serves as the portfolio's beta hedge leg.
            if cfg.btc_beta_neutralize and str(coin_sl).strip().upper() == "BTC":
                continue
            c_ctx_sl = ctxs.get(coin_sl)
            if not isinstance(c_ctx_sl, dict):
                continue
            cur_px_sl = as_float(c_ctx_sl.get("mark_px"), 0.0)
            if cur_px_sl <= 0.0:
                continue
            beta_i = as_float(pos_sl.get("btc_beta"), 1.0)
            entry_px_sl = as_float(pos_sl.get("entry_px"), 0.0)
            entry_btc_sl = as_float(pos_sl.get("entry_btc_px"), 0.0)
            qty_sl = as_float(pos_sl.get("qty"), 0.0)
            cur_signed_sl = as_float(pos_sl.get("signed_notional_usd"), 0.0)
            ref_ntl_sl = (
                abs(qty_sl) * entry_px_sl if (entry_px_sl > 0.0 and abs(qty_sl) > 1e-12) else abs(cur_signed_sl)
            )
            resid_net_pnl_usd = (
                as_float(pos_sl.get("cum_resid_price_pnl_usd"), as_float(pos_sl.get("cum_price_pnl_usd")))
                + as_float(pos_sl.get("cum_funding_usd"))
                - as_float(pos_sl.get("cum_cost_usd"))
            )
            resid_pnl_ret_bps = (resid_net_pnl_usd / max(ref_ntl_sl, 1.0)) * 1e4
            if entry_px_sl > 0.0 and abs(qty_sl) > 1e-12:
                side_sign_sl = 1.0 if qty_sl > 0.0 else -1.0
                coin_ret = (cur_px_sl / entry_px_sl) - 1.0
                btc_ret = (
                    ((valuation.btc_px_now / entry_btc_sl) - 1.0)
                    if (valuation.btc_px_now > 0.0 and entry_btc_sl > 0.0)
                    else 0.0
                )
                resid_px_ret_bps = side_sign_sl * (coin_ret - beta_i * btc_ret) * 1e4
                live_mtm_ret_bps = min(resid_px_ret_bps, resid_pnl_ret_bps)
            else:
                live_mtm_ret_bps = resid_pnl_ret_bps
            if pos_sl.get("soft_trim_max_qty") and live_mtm_ret_bps >= 0.0:
                # Back at break-even: the leg may grow again, and a new loss trims it again.
                pos_sl.pop("soft_trim_max_qty")
                pos_sl.pop("soft_trim_applied", None)

            eff_hard_thresh_bps = stop_thresh_bps
            eff_soft_thresh_bps: float | None = None
            coin_sigma_bps: float | None = None
            if (
                cfg.use_vol_scaled_soft_trim
                and float(cfg.soft_trim_sigma) > 0.0
                and float(cfg.hard_stop_sigma) > float(cfg.soft_trim_sigma)
            ):
                coin_sigma_bps = _estimate_coin_horizon_sigma_bps(
                    coin_sl,
                    pos_sl,
                    candles_by_coin=candles,
                    sig_meta=prior_sig_meta,
                    now_ms=ts_ms,
                    cfg=cfg,
                )
                if coin_sigma_bps is not None and coin_sigma_bps > 0.0:
                    vol_soft = max(
                        float(cfg.soft_trim_min_bps),
                        min(float(cfg.soft_trim_max_bps), float(cfg.soft_trim_sigma) * coin_sigma_bps),
                    )
                    vol_hard = max(
                        max(vol_soft + 50.0, float(cfg.hard_stop_min_bps)),
                        min(float(cfg.hard_stop_max_bps), float(cfg.hard_stop_sigma) * coin_sigma_bps),
                    )
                    # per_coin_stop_loss_bps is always a hard ceiling: the vol-scaled stop may only
                    # tighten it, never loosen it (the default 1200 bps used to defer to vol_hard
                    # up to hard_stop_max_bps = 2400 bps). The soft trim keeps its sigma ratio below it.
                    eff_hard_thresh_bps = min(vol_hard, stop_thresh_bps)
                    ratio_sh = float(cfg.soft_trim_sigma) / max(float(cfg.hard_stop_sigma), 1e-6)
                    eff_soft_thresh_bps = min(vol_soft, eff_hard_thresh_bps * ratio_sh)

            original_hard_thresh_bps = eff_hard_thresh_bps
            if float(cfg.stale_loser_hours) > 0.0 and float(cfg.stale_loser_stop_bps) > 0.0:
                opened_ms_sl = _int_safe(pos_sl.get("opened_ms"), 0)
                age_h_sl = (
                    max(0.0, (ts_ms - opened_ms_sl) / MS_PER_HOUR)
                    if opened_ms_sl > 0
                    else as_float(pos_sl.get("hours_held"))
                )
                if age_h_sl >= float(cfg.stale_loser_hours) and float(cfg.stale_loser_stop_bps) < eff_hard_thresh_bps:
                    eff_hard_thresh_bps = float(cfg.stale_loser_stop_bps)
                    if eff_soft_thresh_bps is not None:
                        eff_soft_thresh_bps = min(eff_soft_thresh_bps, eff_hard_thresh_bps)

            if math.isfinite(live_mtm_ret_bps) and live_mtm_ret_bps <= -eff_hard_thresh_bps:
                # Count only closes that would not have hit the original (possibly vol-scaled) stop.
                if live_mtm_ret_bps > -original_hard_thresh_bps:
                    stale_stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                if cd_ms > 0:
                    stop_loss_cooldowns[coin_sl] = ts_ms + cd_ms
            elif (
                eff_soft_thresh_bps is not None
                and not bool(pos_sl.get("soft_trim_applied", False))
                and math.isfinite(live_mtm_ret_bps)
                and live_mtm_ret_bps <= -eff_soft_thresh_bps
            ):
                eff_trim_frac = max(0.10, min(0.90, float(cfg.soft_trim_fraction)))
                cur_abs_sl = abs(cur_signed_sl)
                post_trim_abs = cur_abs_sl * (1.0 - eff_trim_frac)
                if post_trim_abs < cfg.min_position_notional_usd:
                    if cur_abs_sl > cfg.min_position_notional_usd * 1.15:
                        eff_trim_frac = max(0.10, 1.0 - (cfg.min_position_notional_usd / cur_abs_sl))
                    else:
                        stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                        if cd_ms > 0:
                            stop_loss_cooldowns[coin_sl] = ts_ms + cd_ms
                        continue
                soft_trimmed_coins[coin_sl] = {
                    "ret_bps": round(live_mtm_ret_bps, 2),
                    "sigma_bps": round(coin_sigma_bps or 0.0, 2),
                    "soft_thresh_bps": round(eff_soft_thresh_bps, 2),
                    "hard_thresh_bps": round(eff_hard_thresh_bps, 2),
                    "trim_frac": round(eff_trim_frac, 4),
                }
    state["stop_loss_cooldowns"] = stop_loss_cooldowns
    if stale_stopped_coins:
        state["stale_loser_stops_count"] = _int_safe(state.get("stale_loser_stops_count"), 0) + len(stale_stopped_coins)
        state["last_stale_loser_stops"] = {"ts_ms": ts_ms, "coins": dict(stale_stopped_coins)}
    active_stop_excluded = set(stopped_coins.keys()) | set(stop_loss_cooldowns.keys())

    return StopDecisions(
        stop_loss_cooldowns=stop_loss_cooldowns,
        stopped_coins=stopped_coins,
        soft_trimmed_coins=soft_trimmed_coins,
        stop_neutrality_trimmed_coins=stop_neutrality_trimmed_coins,
        active_stop_excluded=active_stop_excluded,
    )
