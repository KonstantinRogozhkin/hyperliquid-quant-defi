"""Calibration of the order arrival intensity from L2 books and trades."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hl_quant.alpha.mm.toxicity import CalibrationToxicityConfig, evaluate_calibration_toxicity
from hl_quant.apps.mm_as.models import ArrivalCalibrationResult
from hl_quant.domain.instruments import HIP3_GROWTH_MAKER_FEE_BPS, is_hip3_growth_market


def calibrate_as_arrival_intensity(
    l2_df: pd.DataFrame,
    trades_df: pd.DataFrame | None = None,
    *,
    coin: str = "ETH",
    horizon_sec: float = 30.0,
    window_sec: float = 5.0,
    adverse_horizon_sec: float | None = None,
    deltas_bps: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 8.0, 12.0, 16.0),
    step_sec: float | None = None,
    maker_fee_bps: float = 1.5,
    min_windows_ok: int = 50,
    min_r2_ok: float = 0.5,
    separate_adverse_fills: bool = True,
    adverse_drift_threshold_bps: float = 1.5,
    is_growth_mode: bool | None = None,
    min_book_spread_bps: float | None = None,
) -> ArrivalCalibrationResult:
    """Calibrate Avellaneda–Stoikov ``(kappa, A)`` and 1s volatility from recorded L2 + trades.

    Uses Poisson hazard inversion over stepped quoting windows ``[t_j, t_j + window_sec]``:
    ``lambda(delta) = -ln(1 - p_fill(delta)) / window_sec``, then fits
    ``ln(lambda(delta)) = ln(A) - kappa * delta`` via weighted least squares.
    """
    if l2_df.empty:
        raise ValueError("l2_df is empty")
    has_exch_clock = (
        "book_time_ms" in l2_df.columns
        and bool((pd.to_numeric(l2_df["book_time_ms"], errors="coerce") > 0).all())
        and (trades_df is None or trades_df.empty or "trade_time_ms" in trades_df.columns)
    )
    if has_exch_clock and (trades_df is not None and not trades_df.empty and "recv_ms" not in trades_df.columns):
        ts_col = "book_time_ms"
        t_col_sel = "trade_time_ms"
    elif "recv_ms" in l2_df.columns and (trades_df is None or trades_df.empty or "recv_ms" in trades_df.columns):
        ts_col = "recv_ms"
        t_col_sel = "recv_ms"
    elif has_exch_clock:
        ts_col = "book_time_ms"
        t_col_sel = "trade_time_ms"
    else:
        ts_col = "recv_ms" if "recv_ms" in l2_df.columns else "book_time_ms"
        t_col_sel = "trade_time_ms" if (trades_df is not None and "trade_time_ms" in trades_df.columns) else "recv_ms"
    df = l2_df.sort_values(ts_col).reset_index(drop=True)
    ts = df[ts_col].to_numpy(dtype=np.int64)
    bids = df["best_bid"].to_numpy(dtype=np.float64)
    asks = df["best_ask"].to_numpy(dtype=np.float64)
    mids = 0.5 * (bids + asks)
    spreads_bps = (asks - bids) / np.maximum(mids, 1e-12) * 1e4
    med_book_spread_bps = float(np.median(spreads_bps))
    duration_sec = max(1.0, (int(ts[-1]) - int(ts[0])) / 1000.0)

    # 1. Resampled 1-second mid-price realized volatility (avoids tick bid-ask bounce bias)
    sec_df = pd.DataFrame({"sec": ts // 1000, "mid": mids}).groupby("sec", as_index=True)["mid"].last()
    if len(sec_df) >= 3:
        full_idx = np.arange(int(sec_df.index[0]), int(sec_df.index[-1]) + 1)
        sec_aligned = sec_df.reindex(full_idx).ffill(limit=5).to_numpy(dtype=np.float64)
        # Difference BEFORE dropping NaNs so feed outages > 5s are never stitched into fake 1s returns
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_rets = np.diff(np.log(sec_aligned))
        rets_bps = raw_rets[np.isfinite(raw_rets)] * 1e4
        rets_bps = np.clip(rets_bps, -100.0, 100.0)
        sigma_1s = float(np.std(rets_bps, ddof=1)) if len(rets_bps) >= 2 else 1.5
    else:
        sigma_1s = 1.5
    sigma_1s = max(0.1, sigma_1s)
    sigma_tau = sigma_1s * math.sqrt(max(1.0, horizon_sec))

    # 2. Prepare trades arrays if available (aligned to same clock domain & filtered >= ts[0])
    tr_ts = np.array([], dtype=np.int64)
    tr_px = np.array([], dtype=np.float64)
    tr_is_buy = np.array([], dtype=bool)
    if trades_df is not None and not trades_df.empty:
        tdf = trades_df.sort_values(t_col_sel)
        tdf = tdf[tdf[t_col_sel] >= int(ts[0])]
        if "book_time_ms" in df.columns and "trade_time_ms" in tdf.columns:
            valid_bt = pd.to_numeric(df["book_time_ms"], errors="coerce")
            valid_bt = valid_bt[valid_bt > 0]
            if not valid_bt.empty:
                min_bt_ms = int(valid_bt.min()) - 1_000
                tdf = tdf[pd.to_numeric(tdf["trade_time_ms"], errors="coerce").fillna(0) >= min_bt_ms]
        tr_ts = tdf[t_col_sel].to_numpy(dtype=np.int64)
        tr_px = tdf["px"].to_numpy(dtype=np.float64)
        tr_is_buy = tdf["side"].astype(str).isin({"buy", "B"}).to_numpy()

    # 3. Quoting windows. Default step = window length (non-overlapping): overlapping windows
    #    share fills, violate the independent-trial assumption of the hazard inversion and
    #    inflate the apparent sample size / R^2.
    win_ms = int(max(1.0, window_sec) * 1000)
    adv_ms = int(
        max(
            1.0,
            window_sec,
            adverse_horizon_sec if adverse_horizon_sec is not None else window_sec,
        )
        * 1000
    )
    step_ms = int(max(1.0, step_sec if step_sec is not None else window_sec) * 1000)
    t_start = int(ts[0])
    t_end = int(ts[-1]) - win_ms
    epochs = list(range(t_start, max(t_start + 1, t_end + 1), step_ms))
    if not epochs:
        epochs = [t_start]

    # Precompute window extrema AND end-of-window adverse drift per epoch using strictly causal m0 prevailing AT t0
    bid_excursions_bps: list[float] = []
    ask_excursions_bps: list[float] = []
    bid_adverse_drift_bps: list[float] = []
    ask_adverse_drift_bps: list[float] = []
    for t0 in epochs:
        i0 = max(0, int(np.searchsorted(ts, t0, side="right")) - 1)
        i_lo = int(np.searchsorted(ts, t0, side="left"))
        i1 = int(np.searchsorted(ts, t0 + win_ms, side="right"))
        if i0 >= len(ts):
            continue
        m0 = float(mids[i0])
        if m0 <= 0:
            continue
        sl_start = i_lo if i1 > i_lo else i0
        sl_end = max(sl_start + 1, i1)
        i_adv = i1 if adv_ms == win_ms else int(np.searchsorted(ts, t0 + adv_ms, side="right"))
        adv_end = max(sl_start + 1, i_adv)
        i_end = min(len(mids) - 1, max(i0, adv_end - 1))
        m_end = float(mids[i_end])
        lo_px = float(np.min(asks[sl_start:sl_end]))
        hi_px = float(np.max(bids[sl_start:sl_end]))
        if len(tr_ts) > 0:
            j0 = int(np.searchsorted(tr_ts, t0, side="left"))
            j1 = int(np.searchsorted(tr_ts, t0 + win_ms, side="right"))
            if j1 > j0:
                sells = tr_px[j0:j1][~tr_is_buy[j0:j1]]
                buys = tr_px[j0:j1][tr_is_buy[j0:j1]]
                if len(sells) > 0:
                    lo_px = min(lo_px, float(np.min(sells)))
                if len(buys) > 0:
                    hi_px = max(hi_px, float(np.max(buys)))
        bid_excursions_bps.append((m0 - lo_px) / m0 * 1e4)
        ask_excursions_bps.append((hi_px - m0) / m0 * 1e4)
        # Positive value = window mid drifted AGAINST the resting side by t0 + win_ms
        bid_adverse_drift_bps.append((m0 - m_end) / m0 * 1e4)
        ask_adverse_drift_bps.append((m_end - m0) / m0 * 1e4)

    exc = np.array(bid_excursions_bps + ask_excursions_bps, dtype=np.float64)
    adv_drift = np.array(bid_adverse_drift_bps + ask_adverse_drift_bps, dtype=np.float64)
    adv_mask = adv_drift >= max(0.0, float(adverse_drift_threshold_bps))
    n_trials = max(1, len(exc))
    raw_curve: list[dict[str, float]] = []
    fit_x: list[float] = []
    fit_y: list[float] = []
    fit_w: list[float] = []
    fit_y_non_adv: list[float] = []
    fit_w_non_adv: list[float] = []
    non_adv_hit_counts: list[int] = []
    adv_hit_counts: list[int] = []
    toxicity_by_depth_bps: dict[str, float] = {}
    last_nonzero_tox_bps: float = 0.0
    zero_hit_tox_keys: list[str] = []

    for d in deltas_bps:
        hit_mask = exc >= d
        hits = int(np.sum(hit_mask))
        adv_hits = int(np.sum(hit_mask & adv_mask))
        non_adv_hits = max(0, hits - adv_hits)
        key_d = f"{float(d):g}"
        if hits > 0:
            # Measure post-fill adverse toxicity relative to the resting quote fill price (m0 +/- d),
            # not from mid m0, preventing the tox(d) > d back-of-book death spiral.
            depth_tox_bps = max(0.0, float(np.mean(adv_drift[hit_mask] - float(d))))
            if depth_tox_bps > 0.0:
                last_nonzero_tox_bps = depth_tox_bps
        else:
            depth_tox_bps = last_nonzero_tox_bps
            if last_nonzero_tox_bps <= 0.0:
                zero_hit_tox_keys.append(key_d)
        toxicity_by_depth_bps[key_d] = round(depth_tox_bps, 4)
        p_hit = hits / n_trials
        # Haldane-Anscombe (+0.5) keeps zero-hit deltas in the fit instead of dropping them,
        # which biased kappa low (only the near-touch, high-hit deltas survived).
        p_eff = min((hits + 0.5) / (n_trials + 1.0), 1.0 - 0.5 / n_trials)
        lam = -math.log(max(1.0 - p_eff, 1e-9)) / max(1.0, window_sec)
        p_eff_na = min((non_adv_hits + 0.5) / (n_trials + 1.0), 1.0 - 0.5 / n_trials)
        lam_na = -math.log(max(1.0 - p_eff_na, 1e-9)) / max(1.0, window_sec)
        fit_x.append(float(d))
        fit_y.append(math.log(max(lam, 1e-9)))
        fit_w.append(float(hits) + 0.5)
        fit_y_non_adv.append(math.log(max(lam_na, 1e-9)))
        fit_w_non_adv.append(float(non_adv_hits) + 0.5)
        non_adv_hit_counts.append(non_adv_hits)
        adv_hit_counts.append(adv_hits)
        if hits == 0:
            lam = 0.0
        if non_adv_hits == 0:
            lam_na = 0.0
        raw_curve.append(
            {
                "delta_bps": float(d),
                "hits": float(hits),
                "adverse_hits": float(adv_hits),
                "non_adverse_hits": float(non_adv_hits),
                "fill_prob": round(p_hit, 4),
                "lambda_per_sec": round(lam, 6),
                "lambda_non_adverse_per_sec": round(lam_na, 6),
            }
        )

    # 4. Weighted log-linear regression: ln(lambda) = ln(A) - kappa * delta
    # Exclude in-spread plateau points (delta <= 0.5 * median_book_spread_bps) when >= 2 points exist above half-spread,
    # and cap zero-hit tail bins at the FIRST zero-hit depth so repeated trailing zeros do not flatten kappa.
    half_sp_floor = 0.5 * med_book_spread_bps
    above_idxs = [idx_f for idx_f, dx in enumerate(fit_x) if dx > half_sp_floor]
    cand_idxs = above_idxs if len(above_idxs) >= 2 else list(range(len(fit_x)))
    trimmed_idxs: list[int] = []
    seen_zero_hit = False
    for idx_f in cand_idxs:
        is_zero = raw_curve[idx_f]["hits"] <= 0.0
        if is_zero:
            if seen_zero_hit:
                continue
            seen_zero_hit = True
        trimmed_idxs.append(idx_f)
    use_idxs = trimmed_idxs if len(trimmed_idxs) >= 2 else cand_idxs
    if len(use_idxs) >= 2:
        x = np.array([fit_x[k] for k in use_idxs], dtype=np.float64)
        y = np.array([fit_y[k] for k in use_idxs], dtype=np.float64)
        w = np.array([fit_w[k] for k in use_idxs], dtype=np.float64)
        w_sum = float(np.sum(w))
        x_bar = float(np.sum(w * x) / w_sum)
        y_bar = float(np.sum(w * y) / w_sum)
        denom = float(np.sum(w * (x - x_bar) ** 2))
        slope = float(np.sum(w * (x - x_bar) * (y - y_bar)) / denom) if denom > 1e-12 else -0.35
        intercept = y_bar - slope * x_bar
        y_hat = intercept + slope * x
        ss_res = float(np.sum(w * (y - y_hat) ** 2))
        ss_tot = float(np.sum(w * (y - y_bar) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        kappa = min(max(-slope, 0.05), 2.5)
        a_rate = math.exp(min(max(intercept, -10.0), 5.0))
    else:
        kappa = 0.35
        a_rate = 0.25
        r2 = 0.0

    # 5. Lalor-Swishchuk (2026) non-adverse arrival hazard fit (excluding directional sweeps)
    if len(use_idxs) >= 2 and sum(1 for k in use_idxs if non_adv_hit_counts[k] > 0) >= 2:
        x_na = np.array([fit_x[k] for k in use_idxs], dtype=np.float64)
        y_na = np.array([fit_y_non_adv[k] for k in use_idxs], dtype=np.float64)
        w_na = np.array([fit_w_non_adv[k] for k in use_idxs], dtype=np.float64)
        w_na_sum = float(np.sum(w_na))
        x_na_bar = float(np.sum(w_na * x_na) / w_na_sum)
        y_na_bar = float(np.sum(w_na * y_na) / w_na_sum)
        denom_na = float(np.sum(w_na * (x_na - x_na_bar) ** 2))
        slope_na = float(np.sum(w_na * (x_na - x_na_bar) * (y_na - y_na_bar)) / denom_na) if denom_na > 1e-12 else -kappa
        intercept_na = y_na_bar - slope_na * x_na_bar
        kappa_non_adv = min(max(-slope_na, 0.05), 2.5)
        a_non_adv = math.exp(min(max(intercept_na, -10.0), 5.0))
    else:
        kappa_non_adv = kappa
        a_non_adv = a_rate

    tot_hits_sum = sum(int(r["hits"]) for r in raw_curve)
    adv_hits_sum = sum(adv_hit_counts)
    adv_share = (adv_hits_sum / tot_hits_sum) if tot_hits_sum > 0 else 0.0

    if separate_adverse_fills and adv_share > 0.0:
        # Non-adverse fills earn 1/kappa_non_adv while toxic sweeps impose an adverse-share surcharge
        base_adv_term = max(1.0 / kappa, 1.0 / kappa_non_adv)
        eff_adv_term = round(min(40.0, base_adv_term * (1.0 + 0.5 * adv_share)), 2)
    else:
        eff_adv_term = round(1.0 / kappa, 2)

    for zk in zero_hit_tox_keys:
        toxicity_by_depth_bps[zk] = round(eff_adv_term, 4)

    depth_curve = [
        {**row, "fitted_lambda": round(a_rate * math.exp(-kappa * row["delta_bps"]), 6)}
        for row in raw_curve
    ]

    eff_med_book_sp = round(float(np.median(spreads_bps)), 3)
    eff_implied_min_half = round(eff_adv_term + max(0.0, maker_fee_bps), 2)
    fit_pts = int(sum(1 for row in raw_curve if row["hits"] > 0))
    # Touches inside the spread are not in the regression and its zero-hit point is imputed. With one observed rate
    # (a single trade is enough) or two points, the depth grid sets kappa and R^2 is 1.0: that slope is not measured.
    observed_rates = {raw_curve[k]["hits"] for k in use_idxs if raw_curve[k]["hits"] > 0}
    if len(use_idxs) < 3 or len(observed_rates) < 2:
        fit_pts = min(fit_pts, len(observed_rates))
    eff_adv_share = round(adv_share, 4)
    eff_is_growth_mode = (
        bool(is_growth_mode)
        if is_growth_mode is not None
        else bool(is_hip3_growth_market(coin) and float(maker_fee_bps) <= HIP3_GROWTH_MAKER_FEE_BPS + 1e-9)
    )
    eff_cal_min_book_sp = (
        max(0.0, float(min_book_spread_bps))
        if (min_book_spread_bps is not None and math.isfinite(float(min_book_spread_bps)))
        else (round(2.0 * HIP3_GROWTH_MAKER_FEE_BPS + 0.5, 2) if eff_is_growth_mode else 0.0)
    )
    cal_tox = evaluate_calibration_toxicity(
        coin,
        adverse_fill_share=eff_adv_share,
        r2_fit=round(r2, 4),
        implied_min_half_spread_bps=eff_implied_min_half,
        median_book_spread_bps=eff_med_book_sp,
        n_windows=len(bid_excursions_bps),
        fit_points=fit_pts,
        min_windows_ok=min_windows_ok,
        is_growth_mode=eff_is_growth_mode,
        config=CalibrationToxicityConfig(
            min_r2_ok=min_r2_ok,
            min_book_spread_bps=eff_cal_min_book_sp,
        ),
    )

    return ArrivalCalibrationResult(
        coin=coin,
        duration_sec=round(duration_sec, 2),
        l2_ticks=len(df),
        trades_count=len(tr_ts),
        empirical_sigma_1s_bps=round(sigma_1s, 3),
        empirical_sigma_tau_bps=round(sigma_tau, 2),
        horizon_sec=float(horizon_sec),
        median_book_spread_bps=eff_med_book_sp,
        kappa_per_bp=round(kappa, 4),
        arrival_a_per_sec=round(a_rate, 4),
        r2_fit=round(r2, 4),
        # Minimum profitable half-spread: adverse-selection term plus the maker fee paid
        # on each fill (the inventory term 0.5*gamma*sigma^2*tau is added by the quoting engine).
        implied_min_half_spread_bps=eff_implied_min_half,
        depth_curve=depth_curve,
        adverse_term_bps=eff_adv_term,
        maker_fee_bps=float(maker_fee_bps),
        n_windows=len(bid_excursions_bps),
        fit_points=fit_pts,
        observed_at_ms=int(ts[-1]),
        calibration_ok=cal_tox.calibration_ok,
        kappa_non_adverse_per_bp=round(kappa_non_adv, 4),
        arrival_a_non_adverse_per_sec=round(a_non_adv, 4),
        adverse_fill_share=eff_adv_share,
        toxicity_by_depth_bps=toxicity_by_depth_bps,
        adverse_horizon_sec=round(adv_ms / 1000.0, 2),
        is_growth_mode=eff_is_growth_mode,
        toxic_at_calibration=cal_tox.toxic_at_calibration,
        calibration_reject_reason=None if cal_tox.calibration_ok else cal_tox.reason,
    )


calibrate_arrival_from_l2 = calibrate_as_arrival_intensity
