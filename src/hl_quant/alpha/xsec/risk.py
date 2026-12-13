from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.alpha.xsec.config import MS_PER_HOUR, XSecAlphaConfig
from hl_quant.alpha.xsec.features import _extract_closed_hourly_closes
from hl_quant.common.num import as_float, opt_finite_float


def _normalize_dvol_snapshot(raw: Any) -> dict[str, Any]:
    """Normalize a Deribit BTC DVOL reading from either ``(dvol, ratio_24h)`` tuple or dict."""
    if isinstance(raw, dict):
        dv = opt_finite_float(raw.get("btc_dvol"))
        rat = opt_finite_float(raw.get("btc_dvol_24h_ratio"))
        ok = bool(raw.get("ok")) if "ok" in raw else (dv is not None or rat is not None)
        return {"ok": ok, "btc_dvol": dv, "btc_dvol_24h_ratio": rat}
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        dv = opt_finite_float(raw[0])
        rat = opt_finite_float(raw[1])
        return {"ok": (dv is not None or rat is not None), "btc_dvol": dv, "btc_dvol_24h_ratio": rat}
    return {"ok": False, "btc_dvol": None, "btc_dvol_24h_ratio": None}


def _estimate_coin_horizon_sigma_bps(
    coin: str,
    pos: dict[str, Any],
    *,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None,
    sig_meta: dict[str, Any] | None,
    now_ms: int,
    cfg: XSecAlphaConfig,
) -> float | None:
    """Estimate per-coin horizon residual volatility ``sigma`` (in bps) for vol-scaled stop-loss / soft-trim."""
    vol_h: float | None = None
    lb_vol = max(24, int(cfg.vol_lookback_hours))
    if candles_by_coin and coin in candles_by_coin:
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
        if len(coin_rets) >= 12:
            recent_pairs = coin_rets[-lb_vol:]
            beta_i = as_float(pos.get("btc_beta"), 1.0)
            btc_ret_map: dict[int, float] = {}
            if coin.upper() != "BTC" and "BTC" in candles_by_coin:
                btc_ser = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
                for i in range(1, len(btc_ser)):
                    t_p, p_p = btc_ser[i - 1]
                    t_c, p_c = btc_ser[i]
                    if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                        btc_ret_map[t_c] = math.log(p_c / p_p)
            resid_samples = [r_c - beta_i * btc_ret_map[t_c] for t_c, r_c in recent_pairs if t_c in btc_ret_map]
            samples = resid_samples if len(resid_samples) >= 12 else [r_c for _, r_c in recent_pairs]
            sd = float(np.std(samples))
            if math.isfinite(sd) and sd > 0.0:
                vol_h = sd

    if vol_h is None:
        stored_v = opt_finite_float(pos.get("hourly_vol"))
        if stored_v is not None and stored_v > 0.0:
            vol_h = stored_v
    if vol_h is None and isinstance(sig_meta, dict):
        meta_vols = sig_meta.get("vols")
        if isinstance(meta_vols, dict):
            mv = opt_finite_float(meta_vols.get(coin))
            if mv is not None and mv > 0.0:
                vol_h = mv
    if vol_h is None:
        return None

    # Clamp hourly vol cleanly to [20 bps/h, 800 bps/h] so sigma never divides by zero or explodes.
    eff_vol_h = max(0.002, min(0.08, float(vol_h)))
    rebal_h = float(cfg.rebalance_interval_hours)
    horizon_h = max(6.0, min(24.0, rebal_h if rebal_h >= 6.0 else 12.0))
    return round(eff_vol_h * math.sqrt(horizon_h) * 1e4, 4)


def _apply_opposite_leg_neutrality_trim(
    planned: dict[str, float],
    positions: dict[str, dict[str, Any]],
    *,
    locked_coins: set[str],
    equity_usd: float,
    frozen_net_dollar_usd: float,
    cfg: XSecAlphaConfig,
) -> set[str]:
    """Proportionally trim worst/largest opposite-side leg(s) after a stop/soft-trim to preserve INV-08 neutrality."""
    trimmed_opp: set[str] = set()
    if equity_usd <= 0.0 or not planned:
        return trimmed_opp
    post_net = frozen_net_dollar_usd + sum(planned.values())
    max_tol_frac = (
        min(float(cfg.max_post_deadband_net_delta_frac), 0.02) if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.0075
    )
    max_tol_usd = max_tol_frac * equity_usd
    if abs(post_net) <= max_tol_usd:
        return trimmed_opp

    excess_sign = 1.0 if post_net > 0.0 else -1.0
    opp_cands = [
        c
        for c, v in planned.items()
        if c not in locked_coins
        and (v * excess_sign) > 1e-6
        and not (cfg.btc_beta_neutralize and str(c).strip().upper() == "BTC")
    ]
    if not opp_cands:
        opp_cands = [c for c, v in planned.items() if c not in locked_coins and (v * excess_sign) > 1e-6]
    if not opp_cands:
        return trimmed_opp

    # Prioritize trimming worst-performing opposite-side legs first, breaking ties by largest notional.
    opp_cands.sort(
        key=lambda c: (
            as_float((positions.get(c) or {}).get("net_pnl_usd"), 0.0),
            -abs(planned[c]),
            c,
        )
    )
    need_reduce = abs(post_net)
    min_ntl = max(0.0, float(cfg.min_position_notional_usd))
    inv08_safe_usd = 0.02 * equity_usd

    for idx, c_opp in enumerate(opp_cands):
        if need_reduce <= max_tol_usd * 0.25:
            break
        cur_v = planned[c_opp]
        cur_abs = abs(cur_v)
        sgn = 1.0 if cur_v > 0.0 else -1.0
        rem_others_abs = sum(abs(planned[o]) for o in opp_cands[idx + 1 :])
        if cur_abs - need_reduce >= min_ntl:
            trim_amt = need_reduce
        elif cur_abs > min_ntl and (need_reduce - (cur_abs - min_ntl)) <= inv08_safe_usd:
            # Keep leg above min_position_notional_usd while landing comfortably inside INV-08 <= 2% net delta.
            trim_amt = cur_abs - min_ntl
        elif rem_others_abs >= max(0.0, need_reduce - max(0.0, cur_abs - min_ntl)) and cur_abs > min_ntl:
            trim_amt = cur_abs - min_ntl
        else:
            trim_amt = cur_abs
        if trim_amt <= 1e-6:
            continue
        new_abs = max(0.0, cur_abs - trim_amt)
        planned[c_opp] = 0.0 if new_abs < min_ntl - 1e-6 else (sgn * new_abs)
        need_reduce = max(0.0, need_reduce - trim_amt)
        trimmed_opp.add(c_opp)
    return trimmed_opp


def _project_post_deadband_targets(
    planned: dict[str, float],
    raw_targets: dict[str, float],
    skipped_coins: list[str],
    *,
    equity_usd: float,
    max_net_delta_frac: float,
    min_position_notional_usd: float,
    frozen_net_dollar_usd: float = 0.0,
    betas: dict[str, float] | None = None,
    frozen_net_beta_usd: float = 0.0,
    max_net_beta: float = 0.0,
    max_single_notional_usd: float | None = None,
    max_notional_by_coin: dict[str, float] | None = None,
    min_rebalance_notional_usd: float = 0.0,
) -> dict[str, float]:
    """Ensure post-deadband/post-dust target notionals stay dollar- and BTC-beta-neutral.

    Accounts for any unpriced/frozen open exposure (``frozen_net_dollar_usd``, ``frozen_net_beta_usd``)
    so missing live contexts cannot leak directional bias past INV-08, while respecting per-coin
    NAV and OI notional ceilings (``max_notional_by_coin``) when adding neutrality hedges or
    performing same-side beta swaps.
    """
    if (max_net_delta_frac <= 0.0 and max_net_beta <= 0.0) or equity_usd <= 0.0 or not planned:
        return planned
    out = dict(planned)
    min_ntl = max(0.0, float(min_position_notional_usd))
    max_leg_cap = (
        float(max_single_notional_usd)
        if (max_single_notional_usd is not None and max_single_notional_usd > 0.0)
        else 0.25 * float(equity_usd)
    )
    max_allowed = float(max_net_delta_frac) * float(equity_usd) if max_net_delta_frac > 0.0 else 0.0
    tol_usd = 0.25 * max_allowed
    remaining_skipped = list(skipped_coins)

    def _coin_cap(c: str) -> float:
        if max_notional_by_coin and c in max_notional_by_coin:
            c_lim = float(max_notional_by_coin[c])
            if math.isfinite(c_lim) and c_lim >= 0.0:
                return min(max_leg_cap, c_lim)
        return max_leg_cap

    def _recenter_dollar() -> None:
        if max_allowed <= 0.0:
            return
        net_p = float(frozen_net_dollar_usd) + sum(out.values())
        if abs(net_p) <= max_allowed:
            return

        # Step 1: selectively un-skip deadband coins whose target delta reduces |net_p|
        aligned = [
            (c, raw_targets.get(c, 0.0) - out.get(c, 0.0))
            for c in list(remaining_skipped)
            if (raw_targets.get(c, 0.0) - out.get(c, 0.0)) * net_p < -1e-6
        ]
        aligned.sort(key=lambda kv: abs(kv[1]), reverse=True)
        for c, d_c in aligned:
            if abs(net_p) <= tol_usd:
                break
            if abs(net_p + d_c) < abs(net_p):
                out[c] = raw_targets.get(c, 0.0)
                net_p += d_c
                if c in remaining_skipped:
                    remaining_skipped.remove(c)

        # Step 2: iteratively trim slack above min_ntl, then discretely drop single overweight legs
        # while rechecking neutrality after each removal until |net_p| <= max_allowed.
        max_iters = 2 * len(out) + 4
        for _ in range(max_iters):
            net_p = float(frozen_net_dollar_usd) + sum(out.values())
            if abs(net_p) <= max_allowed + 1e-9:
                break
            ow_sign = 1.0 if net_p > 0.0 else -1.0
            slack_map = {c: max(0.0, abs(v) - min_ntl) for c, v in out.items() if v * ow_sign > 1e-6}
            tot_slack = sum(slack_map.values())
            if tot_slack > 1e-6:
                take = min(abs(net_p) - tol_usd, tot_slack)
                pos_slacks = [(c, sl) for c, sl in slack_map.items() if sl > 1e-6]
                min_rebal = max(0.0, float(min_rebalance_notional_usd))
                prop_creates_dust = min_rebal > 0.0 and any(take * (sl / tot_slack) < min_rebal for _, sl in pos_slacks)
                if prop_creates_dust:
                    # Concentrate trim onto largest-slack legs so neutrality recentering does not spray dust trades
                    rem_take = take
                    for c, sl in sorted(pos_slacks, key=lambda kv: (-kv[1], kv[0])):
                        if rem_take <= 1e-6:
                            break
                        cut = min(sl, rem_take)
                        out[c] -= ow_sign * cut
                        rem_take -= cut
                else:
                    for c, sl in pos_slacks:
                        cut = take * (sl / tot_slack)
                        out[c] -= ow_sign * cut
                continue
            ow_legs = [(c, abs(v)) for c, v in out.items() if v * ow_sign > 1e-6]
            if ow_legs:
                best_c, _ = min(
                    ow_legs,
                    key=lambda kv: (abs(net_p - ow_sign * kv[1]), kv[1], kv[0]),
                )
                out[best_c] = 0.0
                continue
            # All priced overweight legs are 0 (only frozen/unpriced exposure remains): offset via opposite-side liquid legs
            opp_sign = -ow_sign
            opp_room = {
                c: max(0.0, _coin_cap(c) - abs(v))
                for c, v in out.items()
                if v * opp_sign > 1e-6 or (abs(v) <= 1e-6 and c == "BTC")
            }
            tot_room = sum(opp_room.values())
            if tot_room <= 1e-6:
                break
            add_tot = min(abs(net_p) - tol_usd, tot_room)
            for c, rm in opp_room.items():
                if rm > 1e-6:
                    add_c = add_tot * (rm / tot_room)
                    cand_v = out[c] + opp_sign * add_c
                    if abs(cand_v) >= min_ntl:
                        out[c] = cand_v
            break

    _recenter_dollar()

    # Step 3: BTC-beta re-centering via dollar-neutral pair adjustments
    if max_net_beta > 0.0 and betas:
        max_beta_usd = float(max_net_beta) * float(equity_usd)
        tol_beta_usd = 0.50 * max_beta_usd

        def _cur_net_beta_usd() -> float:
            return float(frozen_net_beta_usd) + sum(v * float(betas.get(c, 1.0)) for c, v in out.items())

        nb_usd = _cur_net_beta_usd()
        if abs(nb_usd) > max_beta_usd and remaining_skipped:
            b_aligned = [
                (c, (raw_targets.get(c, 0.0) - out.get(c, 0.0)) * float(betas.get(c, 1.0)))
                for c in list(remaining_skipped)
                if ((raw_targets.get(c, 0.0) - out.get(c, 0.0)) * float(betas.get(c, 1.0))) * nb_usd < -1e-6
            ]
            b_aligned.sort(key=lambda kv: abs(kv[1]), reverse=True)
            for c, db_c in b_aligned:
                if abs(nb_usd) <= tol_beta_usd:
                    break
                if abs(nb_usd + db_c) < abs(nb_usd):
                    out[c] = raw_targets.get(c, 0.0)
                    nb_usd += db_c
                    if c in remaining_skipped:
                        remaining_skipped.remove(c)
            _recenter_dollar()

        # Dollar-neutral pairs: decrease c_dec by d, increase c_inc by d -> delta_dollar = 0,
        # delta_beta = -d * (beta[c_dec] - beta[c_inc]).
        max_beta_iters = 2 * len(out) + 4
        for _ in range(max_beta_iters):
            nb_usd = _cur_net_beta_usd()
            if abs(nb_usd) <= max_beta_usd + 1e-9:
                break
            b_sign = 1.0 if nb_usd > 0.0 else -1.0
            # When b_sign > 0 (too long beta), want delta_beta < 0 => beta[c_dec] > beta[c_inc].
            # When b_sign < 0 (too short beta), want delta_beta > 0 => beta[c_inc] > beta[c_dec].
            # Prefer gross-reducing pairs first (trim long + trim short), then same-side beta swaps.
            longs = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v > min_ntl + 1e-6]
            shorts = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v < -(min_ntl + 1e-6)]
            best_pair: tuple[str, str, float, float] | None = None  # (c_dec, c_inc, max_d, b_diff)

            if b_sign > 0.0:
                # 1) Gross-reducing: trim high-beta long (c_dec) & trim low-beta short (c_inc, adds +d toward 0)
                if longs and shorts:
                    hi_l = max(longs, key=lambda x: x[2])
                    lo_s = min(shorts, key=lambda x: x[2])
                    b_diff = hi_l[2] - lo_s[2]
                    if b_diff > 0.05:
                        max_d = min(hi_l[1] - min_ntl, abs(lo_s[1]) - min_ntl)
                        if max_d > 1e-3:
                            best_pair = (hi_l[0], lo_s[0], max_d, b_diff)
                # 2) Same-side swap: shift long from high-beta to low-beta, or short from low-beta to high-beta
                if best_pair is None:
                    cands: list[tuple[str, str, float, float]] = []
                    if len(longs) >= 2:
                        hi_l = max(longs, key=lambda x: x[2])
                        lo_l_opts = [x for x in longs if x[0] != hi_l[0] and (_coin_cap(x[0]) - x[1]) > 1e-3]
                        if lo_l_opts:
                            lo_l = min(lo_l_opts, key=lambda x: x[2])
                            if hi_l[2] - lo_l[2] > 0.05:
                                cands.append(
                                    (
                                        hi_l[0],
                                        lo_l[0],
                                        min(hi_l[1] - min_ntl, _coin_cap(lo_l[0]) - lo_l[1]),
                                        hi_l[2] - lo_l[2],
                                    )
                                )
                    if len(shorts) >= 2:
                        lo_s = min(shorts, key=lambda x: x[2])
                        hi_s_opts = [x for x in shorts if x[0] != lo_s[0] and (_coin_cap(x[0]) - abs(x[1])) > 1e-3]
                        if hi_s_opts:
                            hi_s = max(hi_s_opts, key=lambda x: x[2])
                            if hi_s[2] - lo_s[2] > 0.05:
                                # Making hi_s MORE negative (-d) and lo_s LESS negative (+d): c_dec=hi_s, c_inc=lo_s
                                cands.append(
                                    (
                                        hi_s[0],
                                        lo_s[0],
                                        min(abs(lo_s[1]) - min_ntl, _coin_cap(hi_s[0]) - abs(hi_s[1])),
                                        hi_s[2] - lo_s[2],
                                    )
                                )
                    if cands:
                        best_pair = max(cands, key=lambda t: t[3] * t[2])
            else:
                # 1) Gross-reducing: trim high-beta short (c_inc, adds +d toward 0) & trim low-beta long (c_dec, subtracts -d toward 0)
                if longs and shorts:
                    hi_s = max(shorts, key=lambda x: x[2])
                    lo_l = min(longs, key=lambda x: x[2])
                    b_diff = hi_s[2] - lo_l[2]
                    if b_diff > 0.05:
                        max_d = min(abs(hi_s[1]) - min_ntl, lo_l[1] - min_ntl)
                        if max_d > 1e-3:
                            best_pair = (lo_l[0], hi_s[0], max_d, b_diff)
                # 2) Same-side swap: shift long from low-beta to high-beta, or short from high-beta to low-beta
                if best_pair is None:
                    cands = []
                    if len(longs) >= 2:
                        lo_l = min(longs, key=lambda x: x[2])
                        hi_l_opts = [x for x in longs if x[0] != lo_l[0] and (_coin_cap(x[0]) - x[1]) > 1e-3]
                        if hi_l_opts:
                            hi_l = max(hi_l_opts, key=lambda x: x[2])
                            if hi_l[2] - lo_l[2] > 0.05:
                                cands.append(
                                    (
                                        lo_l[0],
                                        hi_l[0],
                                        min(lo_l[1] - min_ntl, _coin_cap(hi_l[0]) - hi_l[1]),
                                        hi_l[2] - lo_l[2],
                                    )
                                )
                    if len(shorts) >= 2:
                        hi_s = max(shorts, key=lambda x: x[2])
                        lo_s_opts = [x for x in shorts if x[0] != hi_s[0] and (_coin_cap(x[0]) - abs(x[1])) > 1e-3]
                        if lo_s_opts:
                            lo_s = min(lo_s_opts, key=lambda x: x[2])
                            if hi_s[2] - lo_s[2] > 0.05:
                                # Making lo_s MORE negative (-d) and hi_s LESS negative (+d): c_dec=lo_s, c_inc=hi_s
                                cands.append(
                                    (
                                        lo_s[0],
                                        hi_s[0],
                                        min(abs(hi_s[1]) - min_ntl, _coin_cap(lo_s[0]) - abs(lo_s[1])),
                                        hi_s[2] - lo_s[2],
                                    )
                                )
                    if cands:
                        best_pair = max(cands, key=lambda t: t[3] * t[2])

            if best_pair is None:
                # Discrete pair-close fallback when continuous trimming hits min_ntl:
                # close one long/short pair (or trim by min(|v_l|, |v_s|)) that lowers |nb_usd|
                # while keeping dollar neutrality intact.
                all_longs = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v > 1e-6]
                all_shorts = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v < -1e-6]
                if not all_longs or not all_shorts:
                    break
                if b_sign > 0.0:
                    hi_l = max(all_longs, key=lambda x: (x[2], x[1]))
                    lo_s = min(all_shorts, key=lambda x: (x[2], -abs(x[1])))
                    b_diff_d = hi_l[2] - lo_s[2]
                    if b_diff_d <= 0.05:
                        break
                    pair_d = min(hi_l[1], abs(lo_s[1]))
                    if abs(nb_usd - pair_d * b_diff_d) >= abs(nb_usd) - 1e-6:
                        break
                    new_l = hi_l[1] - pair_d
                    new_s = lo_s[1] + pair_d
                    out[hi_l[0]] = 0.0 if new_l < min_ntl - 1e-9 else new_l
                    out[lo_s[0]] = 0.0 if abs(new_s) < min_ntl - 1e-9 else new_s
                else:
                    hi_s = max(all_shorts, key=lambda x: (x[2], abs(x[1])))
                    lo_l = min(all_longs, key=lambda x: (x[2], -x[1]))
                    b_diff_d = hi_s[2] - lo_l[2]
                    if b_diff_d <= 0.05:
                        break
                    pair_d = min(lo_l[1], abs(hi_s[1]))
                    if abs(nb_usd + pair_d * b_diff_d) >= abs(nb_usd) - 1e-6:
                        break
                    new_l = lo_l[1] - pair_d
                    new_s = hi_s[1] + pair_d
                    out[lo_l[0]] = 0.0 if new_l < min_ntl - 1e-9 else new_l
                    out[hi_s[0]] = 0.0 if abs(new_s) < min_ntl - 1e-9 else new_s
                _recenter_dollar()
                continue
            c_dec, c_inc, max_d, b_diff = best_pair
            need_d = max(0.0, (abs(nb_usd) - tol_beta_usd) / max(b_diff, 1e-6))
            step_d = min(max_d, need_d)
            if step_d <= 1e-3:
                break
            out[c_dec] -= step_d
            out[c_inc] += step_d

        _recenter_dollar()

    return out


def _suppress_dust_resizes(
    planned: dict[str, float],
    positions: dict[str, dict[str, Any]],
    *,
    min_rebalance_notional_usd: float,
    equity_usd: float,
    max_net_dollar_frac: float = 0.02,
    frozen_net_dollar_usd: float = 0.0,
    betas: dict[str, float] | None = None,
    frozen_net_beta_usd: float = 0.0,
    max_net_beta: float = 0.0,
    relative_deadband_frac: float = 0.0,
) -> dict[str, float]:
    """Suppress sub-threshold same-side resize deltas (< min_rebalance_notional_usd or < relative_deadband_frac) while preserving neutrality.

    Never suppresses opens, closes, or sign flips; only snaps tiny same-side adjustments back to held
    notional when doing so keeps dollar and BTC-beta exposure within neutrality limits.
    """
    min_rebal = max(0.0, float(min_rebalance_notional_usd))
    rel_db = max(0.0, float(relative_deadband_frac))
    if (min_rebal <= 0.0 and rel_db <= 0.0) or not planned or equity_usd <= 0.0:
        return planned
    out = dict(planned)
    max_net_dollar_usd = max(0.0, float(max_net_dollar_frac)) * float(equity_usd)
    max_net_beta_usd = max(0.0, float(max_net_beta)) * float(equity_usd) if (max_net_beta > 0.0 and betas) else 0.0

    candidates: list[tuple[float, str, float, float]] = []
    for c, target_v in out.items():
        cur_pos = positions.get(c)
        if cur_pos is None or target_v == 0.0:
            continue
        cur_v = as_float(cur_pos.get("signed_notional_usd"), 0.0)
        if (cur_v * target_v) <= 1e-6:
            continue  # flip or opening from zero -> never suppress
        delta = target_v - cur_v
        abs_d = abs(delta)
        eff_thresh = max(min_rebal, rel_db * abs(cur_v))
        if 1e-6 < abs_d < eff_thresh:
            candidates.append((abs_d, c, cur_v, delta))

    if not candidates:
        return out

    cur_net_dollar = float(frozen_net_dollar_usd) + sum(out.values())
    cur_net_beta_usd = (
        float(frozen_net_beta_usd) + sum(v * float(betas.get(c, 1.0)) for c, v in out.items()) if betas else 0.0
    )
    candidates.sort(key=lambda item: (item[0], item[1]))
    for _abs_d, c, cur_v, delta in candidates:
        cand_net_dollar = cur_net_dollar - delta
        dollar_ok = (abs(cand_net_dollar) <= max_net_dollar_usd + 1e-6) or (
            abs(cand_net_dollar) <= abs(cur_net_dollar) + 1e-6
        )
        if not dollar_ok:
            continue
        if max_net_beta_usd > 0.0 and betas:
            b_c = float(betas.get(c, 1.0))
            cand_net_beta = cur_net_beta_usd - delta * b_c
            beta_ok = (abs(cand_net_beta) <= max_net_beta_usd + 1e-6) or (
                abs(cand_net_beta) <= abs(cur_net_beta_usd) + 1e-6
            )
            if not beta_ok:
                continue
            cur_net_beta_usd = cand_net_beta
        out[c] = cur_v
        cur_net_dollar = cand_net_dollar
    return out
