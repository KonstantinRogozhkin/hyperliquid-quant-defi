from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.alpha.xsec.config import MS_PER_HOUR, LinearEmaXSecConfig, XSecAlphaConfig
from hl_quant.alpha.xsec.features import (
    _compute_coin_liquidity_cap,
    _cross_sectional_rank_scores,
    _extract_closed_hourly_closes,
    _extract_closed_hourly_ohlc,
    _extract_closed_hourly_volumes,
    _extract_funding_by_hour,
    _extract_funding_series,
    _last_funding_ts,
    _winsorized_zscores,
)
from hl_quant.alpha.xsec.projection import _compute_alt_index_betas, _project_dollar_and_beta_neutral
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.hl_promoted_alpha_pool import PromotedAlphaPoolSnapshot, evaluate_promoted_alpha_pool_snapshot
from hl_quant.hl_rl_alpha_ensemble import (
    FUNDING_STALE_HOURS,
    RLAlphaEnsembleConfig,
    compute_rl_alpha_ensemble_snapshot,
)

# These rejections say that a coin's data did not arrive, not that it left the universe: either the exchange's
# list came without the coin or its price or impact spread, or its history failed to load after its live price,
# OI, volume and spread have passed.
DATA_GAP_REASONS: frozenset[str] = frozenset(
    {
        "missing_live_context",
        "invalid_mark",
        "missing_impact_spread",
        "short_history",
        "gappy_candles",
        "insufficient_btc_overlap",
        "stale_candle_endpoint",
        "gappy_signal_window",
        "unaligned_btc_window",
        "stale_funding_history",
    }
)


def compute_xsec_target_weights(
    *,
    live_ctxs: dict[str, dict[str, Any]],
    candles_by_coin: dict[str, list[dict[str, Any]]],
    funding_by_coin: dict[str, list[dict[str, Any]]] | None,
    now_ms: int,
    cfg: XSecAlphaConfig,
    prev_weights: dict[str, float] | None = None,
    effective_gross_leverage: float | None = None,
    equity_usd: float | None = None,
    held_coins: set[str] | frozenset[str] | None = None,
    precomputed_betas: dict[str, float] | None = None,
    cooldown_coins: set[str] | frozenset[str] | None = None,
    state_dir: Path | None = None,
    data_gap_betas: Mapping[str, float] | None = None,
    coin_weight_limits: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute strictly causal cross-sectional target weights and diagnostic metadata.

    With ``LinearEmaXSecConfig`` the metadata also carries ``latent_weights``: the EMA before
    projection. Pass it back as ``prev_weights`` on the next tick instead of the returned targets.

    ``data_gap_betas`` (coin -> last known BTC beta) lists the held coins that may outlive a gap in their data:
    they keep their ``prev_weights`` entry, get no fresh signal and are named in ``data_gap_held``.
    ``coin_weight_limits`` tightens the weight cap of single coins (soft-trimmed legs).
    """
    bl = {str(c).strip().upper() for c in cfg.blacklisted_coins if str(c).strip()}
    cd_set = {str(c).strip().upper() for c in (cooldown_coins or ()) if str(c).strip()}
    target_gross = (
        max(0.0, min(cfg.max_gross_leverage, float(effective_gross_leverage)))
        if effective_gross_leverage is not None
        else max(0.0, min(cfg.max_gross_leverage, float(cfg.target_gross_leverage)))
    )
    if target_gross <= 1e-12:
        return {}, {
            "eligible_count": 0,
            "alpha_count": 0,
            "min_active_coins": cfg.min_active_coins,
            "gross_leverage": 0.0,
            "intentional_flatten": True,
            "reason": "zero_target_gross",
        }
    btc_series = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
    btc_by_ts = dict(btc_series)
    btc_ts = [t for t, _ in btc_series]
    btc_ret_by_ts: dict[int, float] = {}
    for i in range(1, len(btc_series)):
        t_prev, p_prev = btc_series[i - 1]
        t_cur, p_cur = btc_series[i]
        if t_cur - t_prev == MS_PER_HOUR and p_prev > 0.0 and p_cur > 0.0:
            btc_ret_by_ts[t_cur] = math.log(p_cur / p_prev)

    lb_sig = max(6, int(cfg.signal_lookback_hours))
    lb_beta = max(48, int(cfg.beta_lookback_hours))
    lb_vol = max(24, int(cfg.vol_lookback_hours))
    expected_last_ts = ((int(now_ms) // MS_PER_HOUR) - 1) * MS_PER_HOUR
    min_fresh_end_ts = expected_last_ts - MS_PER_HOUR

    if cfg.btc_beta_neutralize and (
        len(btc_series) < max(lb_sig + 2, 48) or len(btc_ret_by_ts) < 24 or btc_series[-1][0] < min_fresh_end_ts
    ):
        return {}, {
            "eligible_count": 0,
            "alpha_count": 0,
            "min_active_coins": cfg.min_active_coins,
            "rejected": {"BTC": "btc_history_unavailable"},
            "reason": "btc_history_unavailable",
        }
    common_end_ts = btc_series[-1][0] if (btc_series and btc_series[-1][0] >= min_fresh_end_ts) else expected_last_ts

    # Books that rank coins by funding alone cannot place a coin whose latest rates are unknown (BTC is the hedge).
    needs_funding = cfg.use_rl_alpha_ensemble or (cfg.funding_shock_weight > 0.0 and cfg.rev_weight <= 0.0)
    eligible_coins: list[str] = []
    rejected: dict[str, str] = {}
    resid_rev_raw: dict[str, float] = {}
    f_shock_raw: dict[str, float] = {}
    p_disloc_raw: dict[str, float] = {}
    us_session_raw: dict[str, float] = {}
    vol_surge_raw: dict[str, float] = {}
    clv_pressure_raw: dict[str, float] = {}
    nfrc_raw: dict[str, float] = {}
    var_ratio_raw: dict[str, float] = {}
    betas: dict[str, float] = {"BTC": 1.0}
    vols: dict[str, float] = {}
    vols_24h_daily: dict[str, float] = {}
    impact_by_coin: dict[str, float] = {}
    resid_by_coin_ts: dict[str, dict[int, float]] = {}

    for raw_coin, ctx in sorted(live_ctxs.items()):
        coin = str(raw_coin).strip()
        if not coin or ":" in coin or coin.upper() in bl:
            continue
        if coin.upper() in cd_set and not (cfg.btc_beta_neutralize and coin.upper() == "BTC"):
            rejected[coin] = "stop_loss_cooldown"
            continue
        mark_px = as_float(ctx.get("mark_px"), 0.0)
        oi_usd = as_float(ctx.get("oi_usd"), 0.0)
        day_vol = as_float(ctx.get("day_vol_usd"), 0.0)
        imp_bps = opt_finite_float(ctx.get("impact_spread_bps"))
        if mark_px <= 0.0:
            rejected[coin] = "invalid_mark"
            continue
        if oi_usd < cfg.min_oi_usd:
            rejected[coin] = f"oi<{cfg.min_oi_usd / 1e6:.0f}M"
            continue
        if day_vol < cfg.min_day_vol_usd:
            rejected[coin] = f"vol<{cfg.min_day_vol_usd / 1e6:.0f}M"
            continue
        if imp_bps is None or imp_bps < 0.0:
            rejected[coin] = "missing_impact_spread"
            continue
        eff_max_impact = (
            cfg.max_impact_spread_bps * max(1.0, float(cfg.exit_impact_spread_mult))
            if (held_coins and coin in held_coins)
            else cfg.max_impact_spread_bps
        )
        if imp_bps > eff_max_impact:
            rejected[coin] = f"impact>{eff_max_impact:.1f}bp"
            continue
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        if len(series) < max(lb_sig + 2, 48):
            rejected[coin] = "short_history"
            continue

        # Hourly log returns aligned by timestamp for rolling OLS beta & vol
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
        if len(coin_rets) < max(lb_sig, 36):
            rejected[coin] = "gappy_candles"
            continue

        recent_vol_r = [r for _, r in coin_rets[-lb_vol:]]
        recent_24h_r = [r for _, r in coin_rets[-24:]]
        vol_h = max(0.002, float(np.std(recent_vol_r))) if len(recent_vol_r) >= 12 else 0.01
        vol_24h_h = max(0.002, float(np.std(recent_24h_r))) if len(recent_24h_r) >= 12 else vol_h
        vols[coin] = max(vol_h, vol_24h_h)
        vols_24h_daily[coin] = vol_24h_h * math.sqrt(24.0)
        impact_by_coin[coin] = imp_bps

        # Rolling OLS beta vs BTC over trailing beta_lookback_hours
        if coin == "BTC":
            beta_i = 1.0
        elif precomputed_betas is not None and coin in precomputed_betas:
            beta_i = float(precomputed_betas[coin])
        else:
            paired_x: list[float] = []
            paired_y: list[float] = []
            for t_c, r_c in coin_rets[-lb_beta:]:
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    paired_x.append(r_b)
                    paired_y.append(r_c)
            if len(paired_x) >= 24:
                x_arr = np.array(paired_x, dtype=np.float64)
                y_arr = np.array(paired_y, dtype=np.float64)
                var_x = float(np.var(x_arr))
                if var_x > 1e-12:
                    cov_xy = float(np.mean((x_arr - np.mean(x_arr)) * (y_arr - np.mean(y_arr))))
                    beta_i = max(0.0, min(3.0, cov_xy / var_x))
                else:
                    beta_i = 1.0
            elif cfg.btc_beta_neutralize:
                rejected[coin] = "insufficient_btc_overlap"
                continue
            else:
                beta_i = 1.0
        betas[coin] = beta_i
        if cfg.alt_index_neutralize and coin != "BTC":
            resid_by_coin_ts[coin] = {
                t_c: r_c - beta_i * btc_ret_by_ts[t_c] for t_c, r_c in coin_rets[-lb_beta:] if t_c in btc_ret_by_ts
            }

        # 24h BTC-residual return (strictly closed bars on a common fresh UTC endpoint)
        series_by_ts = dict(series)
        if series[-1][0] < common_end_ts or common_end_ts not in series_by_ts:
            rejected[coin] = "stale_candle_endpoint"
            continue
        t_last = common_end_ts
        p_last = series_by_ts[t_last]
        t_prev_sig = t_last - lb_sig * MS_PER_HOUR
        p_prev_sig = series_by_ts.get(t_prev_sig)
        if p_prev_sig is None or p_prev_sig <= 0.0:
            rejected[coin] = "gappy_signal_window"
            continue
        ret_sig = math.log(p_last / p_prev_sig) if p_last > 0.0 else 0.0
        btc_now = btc_by_ts.get(t_last)
        btc_prev = btc_by_ts.get(t_prev_sig)
        if btc_now is None or btc_prev is None or btc_now <= 0.0 or btc_prev <= 0.0:
            if cfg.btc_beta_neutralize:
                rejected[coin] = "unaligned_btc_window"
                continue
            if btc_ts:
                btc_now = btc_by_ts[btc_ts[-1]]
                btc_prev = btc_by_ts[btc_ts[max(0, len(btc_ts) - lb_sig - 1)]]
        btc_ret_sig = (
            math.log(btc_now / btc_prev)
            if (btc_now is not None and btc_prev is not None and btc_now > 0.0 and btc_prev > 0.0)
            else 0.0
        )
        resid_24h = ret_sig - beta_i * btc_ret_sig
        f_rows = (funding_by_coin or {}).get(coin) or []
        funding_fresh = now_ms - _last_funding_ts(f_rows, now_ms=now_ms) <= FUNDING_STALE_HOURS * MS_PER_HOUR
        if needs_funding and not funding_fresh and coin != "BTC":
            rejected[coin] = "stale_funding_history"
            continue
        eligible_coins.append(coin)
        # Reversal factor: negate 24h residual return (short winners, long oversold)
        resid_rev_raw[coin] = -resid_24h

        # Optional Dislocation Tilt: Funding Shock (8h - 168h) & Premium Dislocation (4h - 72h)
        f_vals, p_vals = _extract_funding_series(f_rows, now_ms=now_ms) if funding_fresh else ([], [])
        if len(f_vals) >= 24:
            short_f = float(np.mean(f_vals[-8:]))
            long_f = float(np.mean(f_vals[-min(len(f_vals), 168) :]))
            f_shock_raw[coin] = -(short_f - long_f)
        if len(p_vals) >= 24:
            short_p = float(np.mean(p_vals[-4:]))
            long_p = float(np.mean(p_vals[-min(len(p_vals), 72) :]))
            p_disloc_raw[coin] = -(short_p - long_p)

        # Optional US Institutional Session Momentum (14d 13:00-21:00 UTC BTC-residual returns / vol_72h)
        if cfg.us_session_weight > 0.0 and coin != "BTC":
            us_lb_h = max(48, int(cfg.us_session_lookback_hours))
            us_min_ts = common_end_ts - us_lb_h * MS_PER_HOUR
            us_start_h = max(0, min(23, int(cfg.us_session_start_utc)))
            us_end_h = max(us_start_h + 1, min(24, int(cfg.us_session_end_utc)))
            us_resids: list[float] = []
            for t_c, r_c in coin_rets:
                if t_c <= us_min_ts or t_c > common_end_ts:
                    continue
                h_utc = datetime.fromtimestamp(t_c / 1000.0, tz=timezone.utc).hour
                if us_start_h <= h_utc < us_end_h:
                    r_b = btc_ret_by_ts.get(t_c)
                    if r_b is None:
                        continue
                    us_resids.append(r_c - beta_i * r_b)
            min_us_bars = max(16, int((us_lb_h * (us_end_h - us_start_h) / 24.0) * 0.5))
            if len(us_resids) >= min_us_bars:
                us_session_raw[coin] = float(sum(us_resids)) / max(vol_h, 0.002)

        # Optional High-Volume Return Premium (VolSurge: log(MA_short(vol_usd) / MA_long(vol_usd)))
        if cfg.vol_surge_weight > 0.0 and coin != "BTC":
            vol_series = _extract_closed_hourly_volumes(candles_by_coin.get(coin) or [], now_ms=now_ms)
            vs_short_h = max(2, int(cfg.vol_surge_short_hours))
            vs_long_h = max(vs_short_h * 2, int(cfg.vol_surge_long_hours))
            vs_short_min = common_end_ts - vs_short_h * MS_PER_HOUR
            vs_long_min = common_end_ts - vs_long_h * MS_PER_HOUR
            v_short = [v for t_v, v in vol_series if vs_short_min < t_v <= common_end_ts]
            v_long = [v for t_v, v in vol_series if vs_long_min < t_v <= common_end_ts]
            if len(v_short) >= max(3, vs_short_h // 2) and len(v_long) >= max(24, vs_long_h // 2):
                mean_long = float(np.mean(v_long))
                if mean_long > 0.0:
                    vol_surge_raw[coin] = math.log((float(np.mean(v_short)) + 1.0) / max(1.0, mean_long))

        # Optional Close Location Value Pressure (Wave-4 Winner #1: unweighted mean_336h((2C-H-L)/(H-L)))
        if cfg.clv_pressure_weight > 0.0 and coin != "BTC":
            clv_lb_h = max(48, int(cfg.clv_lookback_hours))
            clv_min_ts = common_end_ts - clv_lb_h * MS_PER_HOUR
            ohlc_series = _extract_closed_hourly_ohlc(candles_by_coin.get(coin) or [], now_ms=now_ms)
            clv_vals: list[float] = []
            for t_b, h_px, l_px, c_px in ohlc_series:
                if t_b <= clv_min_ts or t_b > common_end_ts:
                    continue
                rng_b = h_px - l_px
                if rng_b > 1e-12:
                    clv_b = (2.0 * c_px - h_px - l_px) / rng_b
                    if math.isfinite(clv_b):
                        clv_vals.append(max(-1.0, min(1.0, clv_b)))
            min_clv_bars = max(48, clv_lb_h // 3)
            if len(clv_vals) >= min_clv_bars:
                clv_pressure_raw[coin] = float(np.mean(clv_vals))

        # Optional Spot-vs-Perp Funding Decoupling NFRC (Wave-4 Winner #2a: -corr_30d(resid_8h, fund_8h))
        if cfg.nfrc_weight > 0.0 and coin != "BTC":
            nfrc_lb_h = max(120, int(cfg.nfrc_lookback_hours))
            nfrc_h = max(2, int(cfg.nfrc_horizon_hours))
            nfrc_min_ts = common_end_ts - nfrc_lb_h * MS_PER_HOUR
            f_by_hour = _extract_funding_by_hour(f_rows, now_ms=now_ms)
            resid_by_ts: dict[int, float] = {}
            for t_c, r_c in coin_rets:
                if t_c <= nfrc_min_ts or t_c > common_end_ts:
                    continue
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    resid_by_ts[t_c] = r_c - beta_i * r_b
            # Align each closed candle [t_c, t_c+1h) with its closing :00 funding settlement (t_c + 1h),
            # falling back to same-timestamp alignment if an external feed labels funding by candle open.
            cnt_close_align = sum(1 for t_c in resid_by_ts if (t_c + MS_PER_HOUR) in f_by_hour)
            cnt_open_align = sum(1 for t_c in resid_by_ts if t_c in f_by_hour)
            f_offset = MS_PER_HOUR if cnt_close_align >= cnt_open_align else 0
            aligned_ts = sorted(t_c for t_c in resid_by_ts if (t_c + f_offset) in f_by_hour)
            r_win_list: list[float] = []
            f_win_list: list[float] = []
            for idx_a in range(nfrc_h - 1, len(aligned_ts)):
                t_start_w = aligned_ts[idx_a - (nfrc_h - 1)]
                t_end_w = aligned_ts[idx_a]
                if t_end_w - t_start_w != (nfrc_h - 1) * MS_PER_HOUR:
                    continue
                r_sum_w = 0.0
                f_sum_w = 0.0
                for j_w in range(idx_a - nfrc_h + 1, idx_a + 1):
                    tj = aligned_ts[j_w]
                    r_sum_w += resid_by_ts[tj]
                    f_sum_w += f_by_hour[tj + f_offset]
                r_win_list.append(r_sum_w)
                f_win_list.append(f_sum_w)
            min_nfrc_pairs = max(120, nfrc_lb_h // 3)
            if len(r_win_list) >= min_nfrc_pairs:
                r_arr_n = np.array(r_win_list, dtype=np.float64)
                f_arr_n = np.array(f_win_list, dtype=np.float64)
                sd_r = float(np.std(r_arr_n))
                sd_f = float(np.std(f_arr_n))
                if sd_r > 1e-10 and sd_f > 1e-10:
                    corr_rf = float(np.mean((r_arr_n - np.mean(r_arr_n)) * (f_arr_n - np.mean(f_arr_n)))) / (
                        sd_r * sd_f
                    )
                    if math.isfinite(corr_rf):
                        nfrc_raw[coin] = -max(-1.0, min(1.0, corr_rf))

        # Optional Multi-Horizon Variance Ratio (Wave-4 Winner #2b: mean_k(log(Var(r_k)/(k*Var(r_1h)))) over 14d)
        if cfg.var_ratio_weight > 0.0 and coin != "BTC":
            vr_lb_h = max(48, int(cfg.var_ratio_lookback_hours))
            vr_min_ts = common_end_ts - vr_lb_h * MS_PER_HOUR
            vr_pts: list[tuple[int, float]] = []
            for t_c, r_c in coin_rets:
                if t_c <= vr_min_ts or t_c > common_end_ts:
                    continue
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    vr_pts.append((t_c, r_c - beta_i * r_b))
            min_vr_bars = max(48, vr_lb_h // 3)
            if len(vr_pts) >= min_vr_bars:
                r1_arr = np.array([v for _, v in vr_pts], dtype=np.float64)
                var_1h = float(np.var(r1_arr))
                if math.isfinite(var_1h) and var_1h > 1e-12:
                    horizons = tuple(int(k) for k in cfg.var_ratio_horizons if int(k) >= 2) or (4, 8)
                    vr_terms: list[float] = []
                    for k_h in horizons:
                        rk_vals: list[float] = []
                        for idx_v in range(k_h - 1, len(vr_pts)):
                            if vr_pts[idx_v][0] - vr_pts[idx_v - (k_h - 1)][0] != (k_h - 1) * MS_PER_HOUR:
                                continue
                            rk_vals.append(sum(vr_pts[j_v][1] for j_v in range(idx_v - k_h + 1, idx_v + 1)))
                        if len(rk_vals) >= 32:
                            var_kh = float(np.var(np.array(rk_vals, dtype=np.float64)))
                            ratio_k = var_kh / (float(k_h) * var_1h)
                            if math.isfinite(ratio_k) and ratio_k > 0.0:
                                vr_terms.append(math.log(max(0.1, min(4.0, ratio_k))))
                    if vr_terms:
                        var_ratio_raw[coin] = float(np.mean(vr_terms))

    for coin in held_coins or ():
        if coin not in live_ctxs:
            rejected[coin] = "missing_live_context"
    data_gap_held: dict[str, float] = {}
    for coin, beta_held in (data_gap_betas or {}).items():
        prev_held = float((prev_weights or {}).get(coin, 0.0))
        if rejected.get(coin) in DATA_GAP_REASONS and abs(prev_held) > 1e-8:
            data_gap_held[coin] = prev_held
            betas.setdefault(coin, float(beta_held))

    # Exclude BTC from alpha-signal ranking when BTC acts as dedicated beta hedge (keep if < min_active_coins)
    alpha_coins = [c for c in eligible_coins if c != "BTC"]
    btc_eligible = "BTC" in eligible_coins
    if len(alpha_coins) < cfg.min_active_coins:
        no_funding = sum(1 for reason in rejected.values() if reason == "stale_funding_history")
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": (
                "insufficient_funding_history"
                if len(alpha_coins) + no_funding >= cfg.min_active_coins
                else "insufficient_liquid_universe"
            ),
        }

    _norm_fn = _cross_sectional_rank_scores if cfg.use_rank_normalization else _winsorized_zscores
    z_rev = _norm_fn({c: resid_rev_raw[c] for c in alpha_coins}) if cfg.rev_weight > 0.0 else {}
    use_fshock = (
        cfg.funding_shock_weight > 0.0 and len([c for c in alpha_coins if c in f_shock_raw]) >= cfg.min_active_coins
    )
    use_pdisloc = (
        cfg.premium_disloc_weight > 0.0 and len([c for c in alpha_coins if c in p_disloc_raw]) >= cfg.min_active_coins
    )
    use_us_session = (
        cfg.us_session_weight > 0.0 and len([c for c in alpha_coins if c in us_session_raw]) >= cfg.min_active_coins
    )
    use_vol_surge = (
        cfg.vol_surge_weight > 0.0 and len([c for c in alpha_coins if c in vol_surge_raw]) >= cfg.min_active_coins
    )
    use_clv_pressure = (
        cfg.clv_pressure_weight > 0.0 and len([c for c in alpha_coins if c in clv_pressure_raw]) >= cfg.min_active_coins
    )
    use_nfrc = cfg.nfrc_weight > 0.0 and len([c for c in alpha_coins if c in nfrc_raw]) >= cfg.min_active_coins
    use_var_ratio = (
        cfg.var_ratio_weight > 0.0 and len([c for c in alpha_coins if c in var_ratio_raw]) >= cfg.min_active_coins
    )
    if cfg.rev_weight <= 0.0 and cfg.funding_shock_weight > 0.0 and not use_fshock:
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "funding_count": len([c for c in alpha_coins if c in f_shock_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_funding_history",
        }
    if (
        cfg.rev_weight <= 0.0
        and cfg.funding_shock_weight <= 0.0
        and (cfg.us_session_weight > 0.0 or cfg.vol_surge_weight > 0.0)
        and not (use_us_session or use_vol_surge)
    ):
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "us_session_count": len([c for c in alpha_coins if c in us_session_raw]),
            "vol_surge_count": len([c for c in alpha_coins if c in vol_surge_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_session_vol_history",
        }
    if (
        cfg.rev_weight <= 0.0
        and cfg.funding_shock_weight <= 0.0
        and cfg.us_session_weight <= 0.0
        and cfg.vol_surge_weight <= 0.0
        and (cfg.clv_pressure_weight > 0.0 or cfg.nfrc_weight > 0.0 or cfg.var_ratio_weight > 0.0)
        and not (use_clv_pressure or use_nfrc or use_var_ratio)
    ):
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "clv_pressure_count": len([c for c in alpha_coins if c in clv_pressure_raw]),
            "nfrc_count": len([c for c in alpha_coins if c in nfrc_raw]),
            "var_ratio_count": len([c for c in alpha_coins if c in var_ratio_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_wave4_factor_history",
        }
    z_fshock = _norm_fn({c: f_shock_raw[c] for c in alpha_coins if c in f_shock_raw}) if use_fshock else {}
    z_pdisloc = _norm_fn({c: p_disloc_raw[c] for c in alpha_coins if c in p_disloc_raw}) if use_pdisloc else {}
    z_us_session = (
        _norm_fn({c: us_session_raw[c] for c in alpha_coins if c in us_session_raw}) if use_us_session else {}
    )
    z_vol_surge = _norm_fn({c: vol_surge_raw[c] for c in alpha_coins if c in vol_surge_raw}) if use_vol_surge else {}
    z_clv_pressure = (
        _norm_fn({c: clv_pressure_raw[c] for c in alpha_coins if c in clv_pressure_raw}) if use_clv_pressure else {}
    )
    z_nfrc = _norm_fn({c: nfrc_raw[c] for c in alpha_coins if c in nfrc_raw}) if use_nfrc else {}
    z_var_ratio = _norm_fn({c: var_ratio_raw[c] for c in alpha_coins if c in var_ratio_raw}) if use_var_ratio else {}

    raw_w: dict[str, float] = {}
    scores_by_coin: dict[str, float] = {}
    for c in alpha_coins:
        w_sum = 0.0
        comp = 0.0
        if cfg.rev_weight > 0.0 and c in z_rev:
            comp += cfg.rev_weight * z_rev[c]
            w_sum += cfg.rev_weight
        if use_fshock and c in z_fshock:
            comp += cfg.funding_shock_weight * z_fshock[c]
            w_sum += cfg.funding_shock_weight
        if use_pdisloc and c in z_pdisloc:
            comp += cfg.premium_disloc_weight * z_pdisloc[c]
            w_sum += cfg.premium_disloc_weight
        if use_us_session and c in z_us_session:
            comp += cfg.us_session_weight * z_us_session[c]
            w_sum += cfg.us_session_weight
        if use_vol_surge and c in z_vol_surge:
            comp += cfg.vol_surge_weight * z_vol_surge[c]
            w_sum += cfg.vol_surge_weight
        if use_clv_pressure and c in z_clv_pressure:
            comp += cfg.clv_pressure_weight * z_clv_pressure[c]
            w_sum += cfg.clv_pressure_weight
        if use_nfrc and c in z_nfrc:
            comp += cfg.nfrc_weight * z_nfrc[c]
            w_sum += cfg.nfrc_weight
        if use_var_ratio and c in z_var_ratio:
            comp += cfg.var_ratio_weight * z_var_ratio[c]
            w_sum += cfg.var_ratio_weight
        if w_sum <= 1e-9:
            continue
        score = comp / w_sum
        scores_by_coin[c] = round(score, 6)
        raw_w[c] = score / max(vols.get(c, 0.01), 0.002)

    book_coins = [*eligible_coins, *data_gap_held]
    n_elig = len(book_coins)
    per_coin_caps: dict[str, float] = {}
    for c in book_coins:
        cap_c_w = _compute_coin_liquidity_cap(
            live_ctxs.get(c),
            cfg=cfg,
            equity_usd=equity_usd,
            n_eligible=n_elig,
        )
        v24_d = vols_24h_daily.get(c, 0.0)
        if cfg.max_coin_daily_vol_risk_pct > 0.0 and v24_d > 1e-6:
            cap_c_w = min(cap_c_w, float(cfg.max_coin_daily_vol_risk_pct) / v24_d)
        if coin_weight_limits and c in coin_weight_limits:
            cap_c_w = min(cap_c_w, coin_weight_limits[c])
        per_coin_caps[c] = cap_c_w
    eff_max_single_w = (
        min(cfg.max_single_coin_weight, cfg.max_effective_coin_weight) if n_elig >= 15 else cfg.max_single_coin_weight
    )

    # Opt-in short-leg asymmetry controls (alt-index neutrality, leg vol-parity, short-side 24h vol cap)
    extra_neutral_loadings: dict[str, dict[str, float]] = {}
    alt_betas: dict[str, float] = {}
    if cfg.alt_index_neutralize:
        alt_betas = _compute_alt_index_betas({c: resid_by_coin_ts.get(c, {}) for c in alpha_coins})
        if alt_betas:
            extra_neutral_loadings["alt_index_beta"] = alt_betas
    if cfg.vol_parity_legs:
        extra_neutral_loadings["leg_vol_parity"] = {c: float(vols.get(c, 0.01)) for c in book_coins}
    short_side_caps: dict[str, float] = {}
    if cfg.max_short_coin_vol_24h_daily > 0.0:
        for c in alpha_coins:
            if vols_24h_daily.get(c, 0.0) > float(cfg.max_short_coin_vol_24h_daily):
                short_side_caps[c] = 0.0

    rl_snap = None
    pool_snap: PromotedAlphaPoolSnapshot | None = None
    if cfg.use_promoted_alpha_pool:
        pool_snap = evaluate_promoted_alpha_pool_snapshot(
            candles_by_coin,
            funding_by_coin or {},
            eligible_coins=eligible_coins,
            now_ms=now_ms,
            registry_dir=cfg.promoted_alpha_registry_dir,
            state_dir=state_dir,
            min_assets=max(4, int(cfg.min_active_coins)),
            live_ctxs=live_ctxs,
        )
        if not pool_snap.weights:
            # A data outage alone preserves the basket. A risk exit must still remove
            # quarantined exposure when a different model cannot run in this same tick.
            unavailable = (
                not pool_snap.quarantined_models
                and not pool_snap.integrity_errors
                and any(row.get("deferred_reason") for row in pool_snap.model_summaries)
                and not any(row.get("runtime_failed") for row in pool_snap.model_summaries)
            )
            return {}, {
                "eligible_count": len(eligible_coins),
                "alpha_count": len(alpha_coins),
                "rejected": rejected,
                "reason": "promoted_pool_unavailable" if unavailable else "promoted_pool_empty",
                "intentional_flatten": not unavailable,
                "used_promoted_alpha_pool": True,
                "promoted_pool_models_total": int(pool_snap.total_models),
                "promoted_pool_active_models": int(pool_snap.active_models),
                "promoted_pool_quarantined_models": int(pool_snap.quarantined_models),
                "promoted_pool_retired_models": int(pool_snap.retired_models),
                "promoted_pool_tier_counts": dict(pool_snap.tier_counts),
                "promoted_pool_internal_netting_pct": float(pool_snap.internal_netting_pct),
                "promoted_pool_last_replenished_date_utc": pool_snap.last_replenished_date_utc,
                "promoted_pool_integrity_errors": list(pool_snap.integrity_errors),
            }
        # The models rank a daily universe; the book trades only the coins that pass its filters now.
        raw_w = {c: w for c, w in pool_snap.weights.items() if c in eligible_coins}
        # Winsorized inverse-vol scaling + bounded adverse-funding haircut for the blended pool
        pool_vols = [max(vols.get(c, 0.01), 0.004) for c in raw_w if abs(raw_w[c]) > 0.0]
        if pool_vols:
            med_vol = sorted(pool_vols)[len(pool_vols) // 2]
            scaled_w: dict[str, float] = {}
            for c, w in raw_w.items():
                v_c = max(vols.get(c, med_vol), 0.004)
                vol_mult = max(0.5, min(2.0, med_vol / v_c))
                fund_apr = as_float((live_ctxs.get(c) or {}).get("funding_apr_pct"), 0.0)
                adverse_apr = (w > 0.0 and fund_apr > 40.0 and fund_apr) or (w < 0.0 and fund_apr < -40.0 and abs(fund_apr)) or 0.0
                fund_mult = max(0.5, 1.0 - min(0.5, (adverse_apr - 40.0) / 160.0)) if adverse_apr > 40.0 else 1.0
                scaled_w[c] = w * vol_mult * fund_mult
            raw_w = scaled_w
        scores_by_coin = {c: round(float(v), 6) for c, v in raw_w.items()}
    elif cfg.use_rl_alpha_ensemble:
        rl_cfg = RLAlphaEnsembleConfig(
            target_gross=float(target_gross),
            max_single_coin_weight=float(eff_max_single_w),
            min_assets=max(4, min(int(cfg.min_active_coins), n_elig)),
        )
        rl_snap = compute_rl_alpha_ensemble_snapshot(
            candles_by_coin,
            funding_by_coin or {},
            eligible_coins=eligible_coins,
            now_ms=now_ms,
            config=rl_cfg,
            project_final=False,
        )
        if rl_snap.weights:
            raw_w = dict(rl_snap.weights)
            scores_by_coin = {c: round(float(v), 6) for c, v in rl_snap.weights.items()}

    # The linear EMA averages books at nominal gross; a drawdown or DVOL cut limits only its output, so
    # the average depends on the market alone and not on this ledger's high-water mark.
    linear_ema = isinstance(cfg, LinearEmaXSecConfig) and cfg.linear_target_ema
    signal_gross = max(0.0, min(cfg.max_gross_leverage, float(cfg.target_gross_leverage))) if linear_ema else target_gross
    fresh_weights = _project_dollar_and_beta_neutral(
        raw_w,
        betas,
        target_gross=signal_gross,
        max_single_weight=eff_max_single_w,
        btc_beta_neutralize=cfg.btc_beta_neutralize,
        allow_btc_hedge=btc_eligible,
        per_coin_caps=per_coin_caps,
        extra_neutral_loadings=extra_neutral_loadings or None,
        short_side_caps=short_side_caps or None,
    )
    if not fresh_weights:
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "rejected": rejected,
            "reason": "degenerate_signal",
        }

    # EMA smoothing against prior drifted weights to control rebalance turnover (floor 0.01 allows slow hourly 0.03-0.04 smoothing)
    alpha = max(0.01, min(1.0, float(cfg.weight_ema_alpha)))
    prev_w = dict(prev_weights or {})
    latent_weights = dict(fresh_weights)
    use_prev = bool(prev_w) and (alpha < 1.0 or bool(data_gap_held))
    if use_prev:
        blended: dict[str, float] = {}
        for c in set(fresh_weights.keys()) | set(prev_w.keys()):
            if c in data_gap_held:
                blended[c] = data_gap_held[c]
                continue
            if c not in eligible_coins:
                continue  # dropped from liquid universe -> exit cleanly to 0
            blended[c] = alpha * fresh_weights.get(c, 0.0) + (1.0 - alpha) * prev_w.get(c, 0.0)
        latent_weights = blended
    if linear_ema or use_prev:
        # Re-project to preserve neutrality and gross leverage after EMA blend. The linear EMA is held to
        # its own gross (sum |w| before the neutrality step) instead of being scaled up to target_gross:
        # books that disagree over time cancel out and the sleeve holds less.
        latent_gross = sum(abs(w) for w in latent_weights.values())
        target_weights = _project_dollar_and_beta_neutral(
            latent_weights,
            betas,
            target_gross=min(target_gross, latent_gross) if linear_ema else target_gross,
            max_single_weight=eff_max_single_w,
            btc_beta_neutralize=cfg.btc_beta_neutralize,
            allow_btc_hedge=btc_eligible,
            per_coin_caps=per_coin_caps,
            extra_neutral_loadings=extra_neutral_loadings or None,
            short_side_caps=short_side_caps or None,
        )
    else:
        target_weights = fresh_weights

    net_dollar = sum(target_weights.values())
    net_beta = sum(w * float(betas.get(c, 1.0)) for c, w in target_weights.items())
    gross_lev = sum(abs(w) for w in target_weights.values())
    meta = {
        "eligible_count": len(eligible_coins),
        "alpha_count": len(alpha_coins),
        "active_weights_count": len(target_weights),
        "used_funding_shock": use_fshock,
        "used_premium_disloc": use_pdisloc,
        "used_us_session_mom": use_us_session,
        "used_vol_surge": use_vol_surge,
        "used_clv_pressure": use_clv_pressure,
        "used_nfrc": use_nfrc,
        "used_var_ratio": use_var_ratio,
        "used_rl_alpha_ensemble": bool(rl_snap is not None and bool(rl_snap.weights)),
        "rl_ensemble_active_components": int(rl_snap.active_components) if rl_snap is not None else 0,
        "rl_ensemble_internal_netting_pct": float(rl_snap.internal_netting_pct) if rl_snap is not None else 0.0,
        "rl_ensemble_component_gross": dict(rl_snap.component_gross) if rl_snap is not None else {},
        "used_promoted_alpha_pool": bool(pool_snap is not None and bool(pool_snap.weights)),
        "promoted_pool_models_total": int(pool_snap.total_models) if pool_snap is not None else 0,
        "promoted_pool_active_models": int(pool_snap.active_models) if pool_snap is not None else 0,
        "promoted_pool_quarantined_models": int(pool_snap.quarantined_models) if pool_snap is not None else 0,
        "promoted_pool_retired_models": int(pool_snap.retired_models) if pool_snap is not None else 0,
        "promoted_pool_tier_counts": dict(pool_snap.tier_counts) if pool_snap is not None else {},
        "promoted_pool_internal_netting_pct": float(pool_snap.internal_netting_pct) if pool_snap is not None else 0.0,
        "promoted_pool_last_replenished_date_utc": pool_snap.last_replenished_date_utc
        if pool_snap is not None
        else None,
        "alpha_bps_by_coin": (
            dict(pool_snap.alpha_bps_by_coin)
            if pool_snap is not None
            else (dict(rl_snap.alpha_bps_by_coin) if rl_snap is not None else {})
        ),
        "gross_leverage": round(gross_lev, 4),
        "net_dollar_exposure": round(net_dollar, 6),
        "net_btc_beta": round(net_beta, 6),
        "betas": {
            c: round(float(betas.get(c, 1.0)), 4)
            for c in (set(target_weights.keys()) | (set(held_coins or ()) & set(betas.keys())))
        },
        "impact_bps": {c: round(float(impact_by_coin.get(c, 0.0)), 2) for c in target_weights},
        "scores": {c: scores_by_coin[c] for c in target_weights if c in scores_by_coin},
        "vols": {
            c: round(float(vols.get(c, 0.01)), 6) for c in target_weights if c in vols or c not in data_gap_held
        },
        "vols_24h_daily": {
            c: round(float(vols_24h_daily.get(c, 0.05)), 6)
            for c in (set(target_weights.keys()) | (set(held_coins or ()) & set(vols_24h_daily.keys())))
        },
        "rejected": rejected,
    }
    if data_gap_held:
        meta["data_gap_held"] = sorted(data_gap_held)
    if linear_ema:
        meta["latent_weights"] = latent_weights
        if not target_weights:  # the averaged books cancelled out: close the basket, do not freeze it
            meta["reason"] = "linear_ema_cancelled"
            meta["intentional_flatten"] = True
    if extra_neutral_loadings:
        meta["extra_neutral_loadings"] = extra_neutral_loadings
    if cfg.alt_index_neutralize:
        meta["net_alt_index_beta"] = round(sum(w * float(alt_betas.get(c, 0.0)) for c, w in target_weights.items()), 6)
    if cfg.vol_parity_legs or cfg.max_short_coin_vol_24h_daily > 0.0:
        meta["leg_vol_long"] = round(sum(w * float(vols.get(c, 0.01)) for c, w in target_weights.items() if w > 0.0), 6)
        meta["leg_vol_short"] = round(
            sum(-w * float(vols.get(c, 0.01)) for c, w in target_weights.items() if w < 0.0), 6
        )
    if short_side_caps:
        meta["short_vol_capped_coins"] = sorted(short_side_caps)
    return target_weights, meta
