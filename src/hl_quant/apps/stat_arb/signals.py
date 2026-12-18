"""Pair signals: z-score, OU half-life, stationarity, rolling spread vol, cointegration stats."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.apps.stat_arb.config import pair_cluster
from hl_quant.apps.stat_arb.context import StatArbTick
from hl_quant.apps.stat_arb.models import (
    compute_adf_tstat,
    compute_hurst_exponent,
    compute_kalman_hedge_ratio,
    compute_pair_half_life_hours,
    compute_pair_prev_zscore,
    compute_pair_zscore,
    compute_single_leg_breakout_divergence,
    compute_spread_vol_jump_ratio,
)
from hl_quant.common.num import as_float


def build_signals(tk: StatArbTick) -> None:
    """Build the per-pair signal rows (z-score, half-life, ADF / Hurst, spread vols)."""
    btc_vol_regime = tk.btc_vol_regime
    cfg = tk.cfg
    closes_by_ts = tk.closes_by_ts
    closes_map = tk.closes_map
    marks = tk.marks
    signal_pairs = tk.signal_pairs
    # Build z-score, OU half-life, stationarity, and rolling spread-vol signals for all pairs
    signals: list[dict[str, Any]] = []
    tk.signals = signals
    sig_by_pair: dict[str, dict[str, Any]] = {}
    tk.sig_by_pair = sig_by_pair
    vol_stats_by_pair: dict[str, dict[str, float]] = {}
    tk.vol_stats_by_pair = vol_stats_by_pair
    for a, b in signal_pairs:
        max_hist_bars = max(
            cfg.lookback_bars,
            cfg.vol_parity_lookback_bars if cfg.enable_vol_parity_sizing else cfg.lookback_bars,
            (cfg.lookback_bars + 24) if (cfg.enable_reversion_prob_model or cfg.enable_stationarity_filter) else cfg.lookback_bars,
            cfg.stationarity_lookback_bars if cfg.stationarity_lookback_bars > 0 else cfg.lookback_bars,
        )
        if closes_by_ts is not None:
            ts_a = closes_by_ts.get(a) or {}
            ts_b = closes_by_ts.get(b) or {}
            common_ts = sorted(ts_a.keys() & ts_b.keys())
            if a in marks and b in marks and marks[a] > 0.0 and marks[b] > 0.0:
                hist_ts = common_ts[-(max(1, cfg.lookback_bars - 1)):]
                sa = [ts_a[t] for t in hist_ts] + [marks[a]]
                sb = [ts_b[t] for t in hist_ts] + [marks[b]]
                hist_14d_ts = common_ts[-(max(1, max_hist_bars - 1)):]
                sa_14d = [ts_a[t] for t in hist_14d_ts] + [marks[a]]
                sb_14d = [ts_b[t] for t in hist_14d_ts] + [marks[b]]
                drift_ts = common_ts[-1439:]
                sa_drift = [ts_a[t] for t in drift_ts] + [marks[a]]
                sb_drift = [ts_b[t] for t in drift_ts] + [marks[b]]
            else:
                hist_ts = common_ts[-cfg.lookback_bars:]
                sa = [ts_a[t] for t in hist_ts]
                sb = [ts_b[t] for t in hist_ts]
                hist_14d_ts = common_ts[-max_hist_bars:]
                sa_14d = [ts_a[t] for t in hist_14d_ts]
                sb_14d = [ts_b[t] for t in hist_14d_ts]
                drift_ts = common_ts[-1440:]
                sa_drift = [ts_a[t] for t in drift_ts]
                sb_drift = [ts_b[t] for t in drift_ts]
        else:
            raw_sa = list(closes_map.get(a) or [])
            raw_sb = list(closes_map.get(b) or [])
            if a in marks and raw_sa:
                raw_sa = raw_sa[:-1] + [marks[a]]
            if b in marks and raw_sb:
                raw_sb = raw_sb[:-1] + [marks[b]]
            sa = raw_sa[-cfg.lookback_bars:] if len(raw_sa) > cfg.lookback_bars else raw_sa
            sb = raw_sb[-cfg.lookback_bars:] if len(raw_sb) > cfg.lookback_bars else raw_sb
            sa_14d = raw_sa[-max_hist_bars:]
            sb_14d = raw_sb[-max_hist_bars:]
            sa_drift = raw_sa[-1440:]
            sb_drift = raw_sb[-1440:]
        hedge_beta = (
            compute_kalman_hedge_ratio(sa, sb, lookback=cfg.lookback_bars)
            if cfg.use_beta_neutral_sizing
            else 1.0
        )
        z, mu, sd = compute_pair_zscore(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
        prev_z = compute_pair_prev_zscore(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
        z_delta_abs = (
            round(abs(z) - abs(prev_z), 3)
            if (z is not None and prev_z is not None)
            else None
        )
        sd_14d = sd
        sigma_spread_24h = sd * math.sqrt(24.0) if sd > 1e-8 else 0.0
        n_14d = min(len(sa_14d), len(sb_14d), max_hist_bars)
        if n_14d >= 20:
            arr_a14 = np.asarray(sa_14d[-n_14d:], dtype=float)
            arr_b14 = np.asarray(sb_14d[-n_14d:], dtype=float)
            if np.all(arr_a14 > 0.0) and np.all(arr_b14 > 0.0):
                sp_14 = np.log(arr_a14) - hedge_beta * np.log(arr_b14)
                cand_sd14 = float(np.std(np.diff(sp_14), ddof=1)) * math.sqrt(24.0) if len(sp_14) >= 24 else float(np.std(sp_14[:-1], ddof=1))
                if math.isfinite(cand_sd14) and cand_sd14 > 1e-8:
                    sigma_spread_24h = cand_sd14
                    if cfg.enable_vol_parity_sizing:
                        sd_14d = cand_sd14
        brk_za, brk_zb = (
            compute_single_leg_breakout_divergence(
                sa,
                sb,
                window_bars=cfg.breakout_window_bars,
                lookback_bars=cfg.lookback_bars,
            )
            if cfg.enable_breakout_divergence_filter
            else (0.0, 0.0)
        )
        hl_h = compute_pair_half_life_hours(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
        hl_change_24h = 0.5
        if len(sa_14d) >= cfg.lookback_bars + 24 and len(sb_14d) >= cfg.lookback_bars + 24:
            hl_prev24 = compute_pair_half_life_hours(
                sa_14d[:-24], sb_14d[:-24], lookback=cfg.lookback_bars, hedge_beta=hedge_beta
            )
            if hl_h is not None and hl_prev24 is not None:
                hl_change_24h = max(-2.0, min(3.0, (hl_h - hl_prev24) / max(hl_prev24, 6.0)))
            elif hl_h is None and hl_prev24 is not None:
                hl_change_24h = 2.0
            elif hl_h is not None and hl_prev24 is None:
                hl_change_24h = -0.5
            else:
                hl_change_24h = 1.0
        n_sp = min(len(sa), len(sb), cfg.lookback_bars)
        adf_tstat: float | None = None
        hurst_val: float | None = None
        recent_dv = 0.0
        base_dv = 0.0
        vol_jump_ratio = 1.0
        entry_dv = 0.0
        if n_sp >= 20:
            arr_a = np.asarray(sa[-n_sp:], dtype=float)
            arr_b = np.asarray(sb[-n_sp:], dtype=float)
            if np.all(arr_a > 0.0) and np.all(arr_b > 0.0):
                spread_arr = np.log(arr_a) - hedge_beta * np.log(arr_b)
                st_arr = spread_arr
                if cfg.stationarity_lookback_bars > cfg.lookback_bars:
                    n_st = min(len(sa_14d), len(sb_14d), cfg.stationarity_lookback_bars)
                    if n_st >= 20:
                        arr_st_a = np.asarray(sa_14d[-n_st:], dtype=float)
                        arr_st_b = np.asarray(sb_14d[-n_st:], dtype=float)
                        if np.all(arr_st_a > 0.0) and np.all(arr_st_b > 0.0):
                            st_arr = np.log(arr_st_a) - hedge_beta * np.log(arr_st_b)
                adf_tstat = compute_adf_tstat(st_arr)
                hurst_val = compute_hurst_exponent(st_arr)
                recent_dv, base_dv, vol_jump_ratio = compute_spread_vol_jump_ratio(
                    spread_arr,
                    short_window=cfg.vol_jump_short_window,
                )
                d_arr = np.diff(spread_arr)
                if len(d_arr) >= 5:
                    entry_dv = float(np.std(d_arr[:-1], ddof=1))
        drift_divergence_ann_pct: float | None = None
        drift_divergence_z: float | None = None
        n_drift = min(len(sa_drift), len(sb_drift), 1440)
        if n_drift >= 24:
            a0, a1 = as_float(sa_drift[-n_drift]), as_float(sa_drift[-1])
            b0, b1 = as_float(sb_drift[-n_drift]), as_float(sb_drift[-1])
            if a0 > 0.0 and a1 > 0.0 and b0 > 0.0 and b1 > 0.0:
                bars_elapsed = max(1, n_drift - 1)
                cum_diff = math.log(a1 / a0) - math.log(b1 / b0)
                drift_a_ann = (math.log(a1 / a0) / bars_elapsed) * 8760.0 * 100.0
                drift_b_ann = (math.log(b1 / b0) / bars_elapsed) * 8760.0 * 100.0
                drift_divergence_ann_pct = round(abs(drift_a_ann - drift_b_ann), 2)
                arr_da = np.asarray(sa_drift[-n_drift:], dtype=float)
                arr_db = np.asarray(sb_drift[-n_drift:], dtype=float)
                if np.all(arr_da > 0.0) and np.all(arr_db > 0.0):
                    rel_diffs = np.diff(np.log(arr_da) - np.log(arr_db))
                    bar_sd = float(np.std(rel_diffs, ddof=1)) if len(rel_diffs) >= 2 else 0.0
                    if math.isfinite(bar_sd) and bar_sd > 1e-8:
                        dz = abs(cum_diff) / (bar_sd * math.sqrt(bars_elapsed))
                        if math.isfinite(dz):
                            drift_divergence_z = round(dz, 3)
                    elif abs(cum_diff) > 1e-6:
                        drift_divergence_z = 999.0
                    else:
                        drift_divergence_z = 0.0
        pair_id = f"{a}/{b}"
        row = {
            "pair": pair_id,
            "coin_a": a,
            "coin_b": b,
            "cluster": pair_cluster(a, b),
            "px_a": marks.get(a, 0.0),
            "px_b": marks.get(b, 0.0),
            "zscore": round(z, 3) if z is not None else None,
            "prev_zscore": round(prev_z, 3) if prev_z is not None else None,
            "z_delta_abs": z_delta_abs,
            "half_life_hours": round(hl_h, 2) if hl_h is not None else None,
            "half_life_change_24h": round(hl_change_24h, 4),
            "btc_vol_regime": btc_vol_regime,
            "hedge_beta": round(hedge_beta, 4),
            "adf_tstat": round(adf_tstat, 3) if adf_tstat is not None else None,
            "hurst": round(hurst_val, 3) if hurst_val is not None else None,
            "mean_log_ratio": round(mu, 6),
            "std_log_ratio": round(sd, 6),
            "spread_vol": round(sd, 6),
            "spread_vol_14d": round(sd_14d, 6),
            "sigma_spread_24h": round(sigma_spread_24h, 6),
            "breakout_z_a": round(brk_za, 3),
            "breakout_z_b": round(brk_zb, 3),
            "vol_jump_ratio": round(vol_jump_ratio, 3),
            "drift_divergence_ann_pct": drift_divergence_ann_pct,
            "drift_divergence_z": drift_divergence_z,
        }
        signals.append(row)
        sig_by_pair[pair_id] = row
        vol_stats_by_pair[pair_id] = {
            "recent_diff_vol": recent_dv,
            "base_diff_vol": base_dv,
            "entry_diff_vol": entry_dv if math.isfinite(entry_dv) else 0.0,
            "vol_jump_ratio": vol_jump_ratio,
        }
