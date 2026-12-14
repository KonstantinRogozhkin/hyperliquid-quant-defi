"""Pure-math portfolio capped-simplex projection, shrinkage covariance, and ERC solvers.

Extracted from :mod:`hl_quant.hl_autopilot` as Strangler-Fig Iteration 1.
Strictly pure math (stdlib + NumPy/pandas only) with zero network, storage,
execution, API, or scheduler dependencies:

- :func:`project_capped_simplex_weights` (alias ``_project_capped_simplex_weights``):
  exact capped-simplex projection honoring per-sleeve floors, hard caps, fixed keys,
  and ``xs_momentum_cluster`` combined caps;
- :func:`ledoit_wolf_shrink_cov` and :func:`ledoit_wolf_shrink_corr`: Ledoit-Wolf
  (2004) shrinkage toward diagonal/cluster-prior targets with PSD projection;
- :func:`solve_erc_tilt_scores` (alias ``_solve_erc_tilt_scores``): Equal Risk
  Contribution (ERC) risk-budget tilt solver;
- Lockup, single-step unwind, Sharpe/vol, and exact cent allocation helpers.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd

from hl_quant.common.num import as_float
from hl_quant.domain.strategy_registry import xsec_engine_ids

__all__ = [
    "XS_MOMENTUM_CLUSTER_SLEEVES",
    "SLEEVE_RISK_CLUSTERS",
    "solve_erc_tilt_scores",
    "_solve_erc_tilt_scores",
    "_enforce_xs_cluster_cap_on_weights",
    "_trim_rounded_xs_cluster_overflow",
    "ledoit_wolf_shrink_cov",
    "_project_nearest_psd_corr",
    "ledoit_wolf_shrink_corr",
    "_sleeve_sharpe_and_vol",
    "project_capped_simplex_weights",
    "_project_capped_simplex_weights",
    "_apply_hlp_lockup_constraint",
    "_apply_single_step_unwind_cap",
    "_allocate_exact_usd",
]

XS_MOMENTUM_CLUSTER_SLEEVES: tuple[str, ...] = xsec_engine_ids()

SLEEVE_RISK_CLUSTERS: dict[str, str] = {
    # XS momentum / cross-sectional dispersion cluster
    "xsec_alpha_paper": "xs_momentum_cluster",
    "xs_funding_shock_paper": "xs_momentum_cluster",
    "xs_session_vol_paper": "xs_momentum_cluster",
    "xs_clv_pressure_paper": "xs_momentum_cluster",
    "xs_funding_vr_paper": "xs_momentum_cluster",
    "promoted_alpha_pool_paper": "xs_momentum_cluster",
    # Delta-neutral funding & basis carry cluster
    "spot_perp_paper": "carry_cluster",
    "cross_dex_paper": "carry_cluster",
    "cex_dex_paper": "carry_cluster",
    "hip3_paper": "carry_cluster",
    "boros_paper": "carry_cluster",
    # Zero-beta stat-arb cluster
    "stat_arb_paper": "stat_arb_cluster",
    # Event-driven / micro-alpha cluster
    "micro_alpha_paper": "event_micro_cluster",
    "listing_short_paper": "event_micro_cluster",
    # Market-making cluster
    "mm_paper_queue": "mm_cluster",
    "mm_as_sleeve": "mm_cluster",
    # Directional Crisis-CTA cluster
    "crisis_cta": "cta_cluster",
    # Reserve / savings cluster
    "tier0_reserve": "reserve_cluster",
    "tier0_lending_reserve": "reserve_cluster",
    "hlp_vault": "reserve_cluster",
    "hlp_savings_reserve": "reserve_cluster",
    "yield_stack": "reserve_cluster",
    "hyperevm_yield_stack": "reserve_cluster",
}


def _solve_erc_tilt_scores(
    corr_matrix: np.ndarray,
    tilts: np.ndarray,
    *,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve ``x_i * (R x)_i = tilt_i^2`` for positive ERC risk-budget scores ``x > 0``.

    When ``R = I`` (e.g. ``overlapping_days < 7`` or absent correlation inputs), returns
    ``tilts`` identically in 1 iteration so ``x_i / sigma_i == inv_vol_i * tilt_i``.
    """
    k = len(tilts)
    if k == 0:
        return np.zeros(0, dtype=float)
    t = np.maximum(np.asarray(tilts, dtype=float), 1e-6)
    r = np.asarray(corr_matrix, dtype=float)
    if r.shape != (k, k):
        return t.copy()
    x = t.copy()
    for _ in range(max_iter):
        prev = x.copy()
        for i in range(k):
            c_i = float(np.dot(r[i], x) - r[i, i] * x[i])
            diag_i = max(float(r[i, i]), 1e-6)
            disc = max(0.0, c_i * c_i + 4.0 * diag_i * (t[i] ** 2))
            x[i] = max(1e-6, (-c_i + math.sqrt(disc)) / (2.0 * diag_i))
        if float(np.max(np.abs(x - prev))) <= tol:
            break
    return x


solve_erc_tilt_scores = _solve_erc_tilt_scores


def _enforce_xs_cluster_cap_on_weights(
    weights: dict[str, float],
    *,
    max_xs_cluster_weight: float,
    quality_scores: Mapping[str, float] | None = None,
) -> float:
    """Trim ``xs_momentum_cluster`` weights in-place so their sum <= ``max_xs_cluster_weight``.

    When ``quality_scores`` is provided, solves ``w_new[k] = w[k] * min(1.0, tau * q[k])``
    so lower-quality sleeves absorb cuts first while preserving ``0 <= w_new[k] <= w[k]``
    (individual caps remain intact) and reducing identically to proportional scaling when
    all quality scores are equal or omitted.
    """
    cap = max(0.0, float(max_xs_cluster_weight))
    if cap <= 0.0:
        return 0.0
    xs_keys = [
        k for k in weights if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster" and weights.get(k, 0.0) > 0.0
    ]
    xs_sum = sum(weights[k] for k in xs_keys)
    if xs_sum <= cap + 1e-9:
        return 0.0
    excess = xs_sum - cap
    if quality_scores:
        q_map = {k: max(0.05, as_float(quality_scores.get(k), 1.0)) for k in xs_keys}
        q_vals = list(q_map.values())
        if max(q_vals) - min(q_vals) > 1e-9:
            lo = 0.0
            hi = 1.0 / min(q_vals)
            for _ in range(56):
                mid = 0.5 * (lo + hi)
                cur_s = sum(weights[k] * min(1.0, mid * q_map[k]) for k in xs_keys)
                if cur_s < cap:
                    lo = mid
                else:
                    hi = mid
            tau = 0.5 * (lo + hi)
            for k in xs_keys:
                weights[k] = weights[k] * min(1.0, tau * q_map[k])
            return excess
    scale = cap / xs_sum
    for k in xs_keys:
        weights[k] = weights[k] * scale
    return excess


def _trim_rounded_xs_cluster_overflow(
    rounded: dict[str, float],
    *,
    max_xs_cluster_weight: float,
    quality_scores: Mapping[str, float] | None = None,
) -> float:
    """Eliminate 1e-4 rounding overshoot across ``xs_momentum_cluster`` keys; returns trimmed excess."""
    cap = max(0.0, float(max_xs_cluster_weight))
    if cap <= 0.0:
        return 0.0
    xs_keys = [
        k for k in rounded if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster" and rounded.get(k, 0.0) > 0.0
    ]
    if not xs_keys:
        return 0.0
    xs_sum = round(sum(rounded[k] for k in xs_keys), 4)
    overflow = round(xs_sum - round(cap, 4), 4)
    trimmed = 0.0
    if overflow > 0.0:
        if quality_scores:
            ordered_keys = sorted(xs_keys, key=lambda x: (as_float(quality_scores.get(x), 1.0), -rounded[x]))
        else:
            ordered_keys = sorted(xs_keys, key=lambda x: rounded[x], reverse=True)
        for k in ordered_keys:
            if overflow <= 1e-9:
                break
            cut = min(rounded[k], overflow)
            rounded[k] = round(max(0.0, rounded[k] - cut), 4)
            overflow = round(overflow - cut, 4)
            trimmed = round(trimmed + cut, 4)
    return trimmed


def ledoit_wolf_shrink_cov(returns_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink sample covariance toward its diagonal target using Ledoit-Wolf (2004).

    Applies a short-sample floor ``delta >= max(0.5, 1 - T / 14)`` when ``T < 14``
    so 4-5 day windows cannot produce degenerate 0.999+ cross-sleeve collinearity.
    """
    x = np.asarray(returns_matrix, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        return np.zeros((0, 0), dtype=float), 1.0
    t_obs, p_dim = x.shape
    if t_obs < 2:
        diag_var = np.ones(p_dim, dtype=float) * 1e-4
        return np.diag(diag_var), 1.0

    xc = x - np.mean(x, axis=0, keepdims=True)
    sample_cov = (xc.T @ xc) / float(t_obs)
    diag_target = np.diag(np.diag(sample_cov))

    # Ledoit-Wolf optimal shrinkage toward diagonal target F = diag(S)
    x2 = xc * xc
    phi_mat = (x2.T @ x2) / float(t_obs) - sample_cov * sample_cov
    # Exclude diagonal from pi_hat / gamma_hat since target matches diagonal
    np.fill_diagonal(phi_mat, 0.0)
    pi_hat = float(np.sum(phi_mat))
    diff_mat = sample_cov - diag_target
    gamma_hat = float(np.sum(diff_mat * diff_mat))
    if gamma_hat <= 1e-18 or not math.isfinite(gamma_hat):
        delta = 1.0
    else:
        kappa = pi_hat / gamma_hat
        delta = max(0.0, min(1.0, kappa / float(t_obs)))
    if t_obs < 14:
        delta = max(delta, max(0.5, 1.0 - float(t_obs) / 14.0))
    shrunk = (1.0 - delta) * sample_cov + delta * diag_target
    return shrunk, round(delta, 4)


def _project_nearest_psd_corr(corr_mat: np.ndarray) -> np.ndarray:
    """Symmetrize and project a correlation matrix to the nearest strictly PSD unit-diagonal matrix."""
    sym = 0.5 * (corr_mat + corr_mat.T)
    np.fill_diagonal(sym, 1.0)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) < 1e-6:
        clipped = np.maximum(eigvals, 1e-6)
        psd = (eigvecs * clipped) @ eigvecs.T
        d_psd = np.sqrt(np.maximum(np.diag(psd), 1e-18))
        sym = np.clip(psd / np.outer(d_psd, d_psd), -1.0, 1.0)
        np.fill_diagonal(sym, 1.0)
    return sym


def ledoit_wolf_shrink_corr(
    returns_df: pd.DataFrame,
    *,
    sleeve_names: list[str] | tuple[str, ...] | dict[str, str] | None = None,
    min_overlap_full_weight: int = 14,
    prior_shrinkage_k: float = 14.0,
    same_cluster_prior_corr: float = 0.45,
    cross_cluster_prior_corr: float = 0.10,
    risk_clusters: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, float]], float]:
    """Compute a Ledoit-Wolf shrunk correlation matrix from a DataFrame of sleeve returns.

    Standardizes columns to unit variance before shrinkage so heterogeneous sleeve volatilities
    cannot inflate ``pi_hat / gamma_hat`` to ``delta = 1.0``, and uses pairwise-complete overlap
    when newly launched sleeves reduce the listwise common intersection below 4 rows.

    When ``sleeve_names`` is provided, applies sample-size-aware shrinkage of each pair ``(i, j)``
    with ``n_ij`` overlapping observations toward a risk-cluster prior correlation
    (``same_cluster_prior_corr`` within the same ``SLEEVE_RISK_CLUSTERS`` group,
    ``cross_cluster_prior_corr`` across groups) before Ledoit-Wolf shrinkage and PSD projection,
    preventing false diversification on young strategies with 2-4 overlapping days.
    """
    if returns_df is None or returns_df.shape[1] < 2:
        return {}, 1.0
    cols = [str(c) for c in returns_df.columns]
    if returns_df.empty and sleeve_names is None:
        return {}, 1.0
    numeric_df = returns_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if not isinstance(numeric_df, pd.DataFrame):  # pragma: no cover - column-wise to_numeric yields a DataFrame
        return {}, 1.0

    if sleeve_names is not None:
        clusters_map = risk_clusters if risk_clusters is not None else SLEEVE_RISK_CLUSTERS
        if isinstance(sleeve_names, dict):
            name_map = {c: str(sleeve_names.get(c, c)) for c in cols}
        elif len(sleeve_names) == len(cols):
            name_map = {cols[idx]: str(sleeve_names[idx]) for idx in range(len(cols))}
        else:
            name_map = {c: c for c in cols}
        same_prior = max(-0.95, min(0.95, float(same_cluster_prior_corr)))
        cross_prior = max(-0.95, min(0.95, float(cross_cluster_prior_corr)))
        min_full = max(2, int(min_overlap_full_weight))
        shrink_k = max(1.0, float(prior_shrinkage_k))

        n_cols = len(cols)
        corr_mat = np.eye(n_cols, dtype=float)
        pair_deltas: list[float] = []
        for i in range(n_cols):
            ci_cluster = clusters_map.get(name_map[cols[i]])
            for j in range(i + 1, n_cols):
                cj_cluster = clusters_map.get(name_map[cols[j]])
                prior_ij = (
                    same_prior
                    if (ci_cluster is not None and cj_cluster is not None and ci_cluster == cj_cluster)
                    else cross_prior
                )
                pair_df = numeric_df[[cols[i], cols[j]]].dropna(how="any")
                n_ij = len(pair_df)
                r_sample: float | None = None
                d_pair = 1.0
                if n_ij >= 2:
                    p_arr = pair_df.to_numpy(dtype=float)
                    p_std = np.std(p_arr, axis=0)
                    if p_std[0] > 1e-12 and p_std[1] > 1e-12:
                        z_pair = (p_arr - np.mean(p_arr, axis=0, keepdims=True)) / p_std
                        raw_r = float(np.mean(z_pair[:, 0] * z_pair[:, 1]))
                        if math.isfinite(raw_r):
                            r_sample = max(-1.0, min(1.0, raw_r))
                            _, d_pair = ledoit_wolf_shrink_cov(z_pair)
                if r_sample is None or n_ij < 2:
                    r_shrunk = prior_ij
                else:
                    if n_ij < 5:
                        # Heavily anchor ultra-short overlaps (<5 obs) to cluster prior
                        w_ij = (float(n_ij) / (float(n_ij) + shrink_k)) * (float(n_ij) / 5.0)
                    elif n_ij < min_full:
                        w_ij = float(n_ij) / (float(n_ij) + shrink_k)
                    else:
                        w_ij = 1.0
                    r_blend = w_ij * r_sample + (1.0 - w_ij) * prior_ij
                    lw_target = prior_ij if n_ij < min_full else 0.0
                    r_shrunk = (1.0 - float(d_pair)) * r_blend + float(d_pair) * lw_target
                r_shrunk = max(-1.0, min(1.0, float(r_shrunk)))
                corr_mat[i, j] = r_shrunk
                corr_mat[j, i] = r_shrunk
                pair_deltas.append(float(d_pair))

        corr_mat = _project_nearest_psd_corr(corr_mat)
        delta = round(float(np.mean(pair_deltas)), 4) if pair_deltas else 1.0
        out_prior: dict[str, dict[str, float]] = {}
        for i, c1 in enumerate(cols):
            out_prior[c1] = {}
            for j, c2 in enumerate(cols):
                if i == j:
                    out_prior[c1][c2] = 1.0
                else:
                    val = float(corr_mat[i, j])
                    out_prior[c1][c2] = round(val, 4) if math.isfinite(val) else 0.0
        return out_prior, delta

    active_cols: list[str] = []
    for c in cols:
        ser = numeric_df[c].dropna()
        if len(ser) >= 2 and float(np.std(ser.to_numpy(dtype=float))) > 1e-12:
            active_cols.append(c)
    if len(active_cols) < 2:
        ident = {c1: {c2: (1.0 if c1 == c2 else 0.0) for c2 in cols} for c1 in cols}
        return ident, 1.0

    common = numeric_df[active_cols].dropna(how="any")
    corr_active = np.eye(len(active_cols), dtype=float)
    if len(common) >= 4:
        arr = common.to_numpy(dtype=float)
        stds_col = np.std(arr, axis=0)
        valid_mask = stds_col > 1e-12
        if int(np.sum(valid_mask)) >= 2:
            sub_idx = np.where(valid_mask)[0]
            sub_arr = arr[:, sub_idx]
            z_mat = (sub_arr - np.mean(sub_arr, axis=0, keepdims=True)) / np.std(sub_arr, axis=0, keepdims=True)
            shrunk_cov, delta = ledoit_wolf_shrink_cov(z_mat)
            stds = np.sqrt(np.maximum(np.diag(shrunk_cov), 1e-18))
            denom = np.outer(stds, stds)
            sub_corr = np.divide(shrunk_cov, denom, out=np.eye(len(sub_idx)), where=denom > 1e-18)
            np.fill_diagonal(sub_corr, 1.0)
            sub_corr = np.clip(sub_corr, -1.0, 1.0)
            for ii, idx_i in enumerate(sub_idx):
                for jj, idx_j in enumerate(sub_idx):
                    corr_active[idx_i, idx_j] = float(sub_corr[ii, jj])
        else:
            delta = 1.0
    else:
        pair_deltas = []
        n_act = len(active_cols)
        for i in range(n_act):
            for j in range(i + 1, n_act):
                pair_df = numeric_df[[active_cols[i], active_cols[j]]].dropna(how="any")
                if len(pair_df) < 2:
                    continue
                p_arr = pair_df.to_numpy(dtype=float)
                p_std = np.std(p_arr, axis=0)
                if p_std[0] <= 1e-12 or p_std[1] <= 1e-12:
                    continue
                z_pair = (p_arr - np.mean(p_arr, axis=0, keepdims=True)) / p_std
                sc_pair, d_pair = ledoit_wolf_shrink_cov(z_pair)
                sd_pair = np.sqrt(np.maximum(np.diag(sc_pair), 1e-18))
                r_ij = float(sc_pair[0, 1] / max(sd_pair[0] * sd_pair[1], 1e-18))
                if math.isfinite(r_ij):
                    r_ij = max(-1.0, min(1.0, r_ij))
                    corr_active[i, j] = r_ij
                    corr_active[j, i] = r_ij
                    pair_deltas.append(float(d_pair))
        delta = round(float(np.mean(pair_deltas)), 4) if pair_deltas else 1.0
        corr_active = _project_nearest_psd_corr(corr_active)

    act_idx = {c: i for i, c in enumerate(active_cols)}
    out: dict[str, dict[str, float]] = {}
    for c1 in cols:
        out[c1] = {}
        for c2 in cols:
            if c1 == c2:
                out[c1][c2] = 1.0
            elif c1 in act_idx and c2 in act_idx:
                val = float(corr_active[act_idx[c1], act_idx[c2]])
                out[c1][c2] = round(val, 4) if math.isfinite(val) else 0.0
            else:
                out[c1][c2] = 0.0
    return out, delta


def _sleeve_sharpe_and_vol(
    rets: list[float],
    *,
    periods_per_year: float = 2190.0,
    dt_hours: list[float] | None = None,
    rf_apr: float = 0.0,
) -> tuple[float, float]:
    """Annualized Sharpe and volatility from sleeve tick returns.

    With ``dt_hours`` (irregular ticks): drift = sum(r) / sum(dt) per hour and volatility =
    std(r / sqrt(dt)) per sqrt-hour, each annualized over 8760 h, so neither depends on tick
    cadence. Without it, returns are treated as regular 4h ticks (2190 = 365 * 6).
    ``rf_apr`` (annual, decimal) is subtracted from the annualized drift: pass the Tier-0 rate
    for a Sharpe in excess of the reserve a sleeve could hold instead.
    """
    if len(rets) < 3:
        return 0.0, 0.05
    arr = np.asarray(rets, dtype=float)
    if dt_hours is not None and len(dt_hours) == len(rets):
        dts = np.maximum(np.asarray(dt_hours, dtype=float), 1e-6)
        hours_per_year = 8760.0
        mean_h = float(arr.sum() / dts.sum())
        resid = (arr - mean_h * dts) / np.sqrt(dts)
        vol = float(np.std(resid, ddof=1)) * math.sqrt(hours_per_year)
        mean = mean_h * hours_per_year - rf_apr
        if vol <= 1e-8:
            return 0.0, 0.05
        return mean / vol, max(vol, 0.01)
    vol = float(np.std(arr, ddof=1)) * math.sqrt(periods_per_year)
    mean = float(np.mean(arr)) * periods_per_year - rf_apr
    if vol <= 1e-8:
        return 0.0, 0.05
    return mean / vol, max(vol, 0.01)


def _project_capped_simplex_weights(
    weights: dict[str, float],
    *,
    caps: dict[str, float] | None = None,
    floors: dict[str, float] | None = None,
    fixed_keys: set[str] | None = None,
    max_xs_cluster_weight: float = 0.0,
    xs_quality_scores: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Project weights onto the capped simplex ``sum == 1.0`` honoring floors and hard caps."""
    out = {k: max(0.0, as_float(v, 0.0)) for k, v in weights.items()}
    if "tier0_lending_reserve" not in out:
        out["tier0_lending_reserve"] = 0.0
    floor_map = {k: max(0.0, as_float(v, 0.0)) for k, v in (floors or {}).items()}
    cap_map = {k: max(0.0, as_float(v, 0.0)) for k, v in (caps or {}).items()}
    fixed = set(fixed_keys or ())

    for k, fl in floor_map.items():
        out[k] = max(out.get(k, 0.0), fl)
    for k, cap_v in cap_map.items():
        if k in out and k not in fixed:
            out[k] = min(out[k], max(floor_map.get(k, 0.0), cap_v))
    if max_xs_cluster_weight > 0.0:
        _enforce_xs_cluster_cap_on_weights(
            out,
            max_xs_cluster_weight=max_xs_cluster_weight,
            quality_scores=xs_quality_scores,
        )

    gap = 1.0 - sum(out.values())
    if gap > 1e-12:
        for rk in ("hyperevm_yield_stack", "tier0_lending_reserve"):
            if gap <= 1e-12:
                break
            if rk in fixed:
                continue
            if rk == "hyperevm_yield_stack" and (rk not in cap_map or out.get(rk, 0.0) <= 1e-12):
                continue
            r_cap = max(floor_map.get(rk, 0.0), cap_map.get(rk, 1.0))
            add = min(gap, max(0.0, r_cap - out.get(rk, 0.0)))
            if add > 1e-12:
                out[rk] = out.get(rk, 0.0) + add
                gap -= add
        for _ in range(12):
            if gap <= 1e-12:
                break
            elig = [
                k
                for k in out
                if k not in fixed
                and k != "crisis_cta"
                and out[k] < max(floor_map.get(k, 0.0), cap_map.get(k, 1.0)) - 1e-12
            ]
            if not elig:
                break
            elig_w = sum(out[k] for k in elig)
            added_tot = 0.0
            for k in elig:
                k_cap = max(floor_map.get(k, 0.0), cap_map.get(k, 1.0))
                share = (out[k] / elig_w) if elig_w > 1e-12 else (1.0 / len(elig))
                add_k = min(gap * share, max(0.0, k_cap - out[k]))
                out[k] += add_k
                added_tot += add_k
            gap -= added_tot
            if added_tot <= 1e-12:
                break
        if gap > 1e-12:
            out["tier0_lending_reserve"] = out.get("tier0_lending_reserve", 0.0) + gap
    elif gap < -1e-12:
        excess = -gap
        for rk in ("tier0_lending_reserve", "hyperevm_yield_stack"):
            if excess <= 1e-12:
                break
            if rk in fixed or rk not in out:
                continue
            cut_r = min(excess, max(0.0, out[rk] - floor_map.get(rk, 0.0)))
            out[rk] -= cut_r
            excess -= cut_r
        for _ in range(12):
            if excess <= 1e-12:
                break
            elig = [k for k in out if k not in fixed and out[k] > floor_map.get(k, 0.0) + 1e-12]
            if not elig:
                break
            elig_avail = sum(out[k] - floor_map.get(k, 0.0) for k in elig)
            if elig_avail <= 1e-12:
                break
            scale = min(1.0, excess / elig_avail)
            cut_tot = 0.0
            for k in elig:
                cut_k = (out[k] - floor_map.get(k, 0.0)) * scale
                out[k] -= cut_k
                cut_tot += cut_k
            excess -= cut_tot
            if cut_tot <= 1e-12:
                break

    rounded = {k: round(max(0.0, v), 4) for k, v in out.items()}
    for k, cap_v in cap_map.items():
        if k in rounded and k not in fixed:
            eff_cap = max(floor_map.get(k, 0.0), cap_v)
            if rounded[k] > eff_cap + 1e-12:
                rounded[k] = math.floor(eff_cap * 10_000.0 + 1e-12) / 10_000.0
    if max_xs_cluster_weight > 0.0:
        _trim_rounded_xs_cluster_overflow(
            rounded,
            max_xs_cluster_weight=max_xs_cluster_weight,
            quality_scores=xs_quality_scores,
        )
    diff = round(1.0 - sum(rounded.values()), 4)
    if abs(diff) > 0.0:
        if "tier0_lending_reserve" not in fixed:
            rounded["tier0_lending_reserve"] = round(
                max(floor_map.get("tier0_lending_reserve", 0.0), rounded.get("tier0_lending_reserve", 0.0) + diff), 4
            )
        else:
            fallback_k = next((k for k in rounded if k not in fixed and k != "crisis_cta"), "tier0_lending_reserve")
            rounded[fallback_k] = round(max(0.0, rounded[fallback_k] + diff), 4)
    return rounded


project_capped_simplex_weights = _project_capped_simplex_weights


def _apply_hlp_lockup_constraint(
    target_weights: dict[str, float],
    actual_weights: dict[str, float],
    *,
    hlp_lockup_active: bool,
    max_hlp_reserve_weight: float | None = None,
    internal_hlp_share: float = 0.0,
    locked_hlp_weight: float | None = None,
    min_crisis_cta_floor_weight: float = 0.0,
    cta_active: bool = False,
    sleeve_expected_apr: dict[str, float] | None = None,
    zero_position_sleeves: set[str] | None = None,
    min_tier0_floor_under_lockup: float = 0.0,
) -> tuple[dict[str, float], float]:
    """Block reducing ``hlp_savings_reserve`` below its locked tranche weight while inside HLP's 96h deposit lockup.

    Preserves ``sum(weights) == 1.0`` by absorbing the locked HLP delta from liquid reserves
    first (preserving ``min_tier0_floor_under_lockup`` until other increases are absorbed), then
    trimming planned target increases in ascending expected-APR waterfall order when
    ``sleeve_expected_apr`` is supplied (``hyperevm_yield_stack`` -> ``0``-position sleeves ->
    lowest-APR active sleeves first, protecting highest-APR alpha sleeves), protects
    ``crisis_cta`` floor when ``cta_active`` is True, and caps ``spot_perp_paper`` so look-through
    HLP never breaches ``max_hlp_reserve_weight`` while direct HLP is locked.
    Returns ``(constrained_weights, blocked_reduction_weight)``.
    """
    out = {k: max(0.0, as_float(v, 0.0)) for k, v in target_weights.items()}
    if not hlp_lockup_active:
        return out, 0.0
    cur_hlp = max(0.0, as_float(actual_weights.get("hlp_savings_reserve"), 0.0))
    min_hlp_w = cur_hlp if locked_hlp_weight is None else min(cur_hlp, max(0.0, as_float(locked_hlp_weight, 0.0)))
    tgt_hlp = max(0.0, as_float(out.get("hlp_savings_reserve"), 0.0))
    if min_hlp_w <= tgt_hlp + 1e-9:
        return out, 0.0

    blocked = min_hlp_w - tgt_hlp
    out["hlp_savings_reserve"] = min_hlp_w
    need = blocked

    if max_hlp_reserve_weight is not None and internal_hlp_share > 1e-6 and "spot_perp_paper" in out:
        sp_cap_locked = max(0.0, (max_hlp_reserve_weight - min_hlp_w) / max(internal_hlp_share, 1e-6))
        if out["spot_perp_paper"] > sp_cap_locked + 1e-9:
            sp_excess = out["spot_perp_paper"] - sp_cap_locked
            out["spot_perp_paper"] = sp_cap_locked
            out["tier0_lending_reserve"] = out.get("tier0_lending_reserve", 0.0) + sp_excess

    t0_floor_prot = max(0.0, min(as_float(min_tier0_floor_under_lockup, 0.0), out.get("tier0_lending_reserve", 0.0)))
    t0_avail = max(0.0, out.get("tier0_lending_reserve", 0.0) - t0_floor_prot)
    take_t0 = min(need, t0_avail)
    if take_t0 > 0.0:
        out["tier0_lending_reserve"] = max(0.0, out.get("tier0_lending_reserve", 0.0) - take_t0)
        need -= take_t0

    cta_floor = (
        min(max(0.0, min_crisis_cta_floor_weight), out.get("crisis_cta", 0.0))
        if (cta_active and min_crisis_cta_floor_weight > 0.0)
        else 0.0
    )
    zero_pos_set = set(zero_position_sleeves or ())

    def _waterfall_priority(k: str) -> tuple[int, float, str]:
        if k in zero_pos_set:
            return (0, as_float((sleeve_expected_apr or {}).get(k), 0.0), k)
        if k == "hyperevm_yield_stack":
            return (1, as_float((sleeve_expected_apr or {}).get(k), 0.0), k)
        return (2, as_float((sleeve_expected_apr or {}).get(k), 0.0), k)

    if need > 1e-9:
        inc_avail: dict[str, float] = {}
        for k in out:
            if k in ("hlp_savings_reserve", "tier0_lending_reserve"):
                continue
            act_k = max(0.0, as_float(actual_weights.get(k), 0.0))
            if out[k] <= act_k + 1e-9:
                continue
            avail_k = out[k] - max(act_k, cta_floor) if k == "crisis_cta" else (out[k] - act_k)
            if avail_k > 1e-9:
                inc_avail[k] = avail_k
        if isinstance(sleeve_expected_apr, dict):
            ys_exp_apr = as_float(sleeve_expected_apr.get("hyperevm_yield_stack"), 0.0)
            # 1) Never drain a live Yield Stack to fund 0-position or lower-APR planned increases
            pre_ys_keys = [
                k
                for k in inc_avail
                if k != "hyperevm_yield_stack"
                and (k in zero_pos_set or as_float(sleeve_expected_apr.get(k), 0.0) < ys_exp_apr)
            ]
            for k in sorted(pre_ys_keys, key=_waterfall_priority):
                if need <= 1e-9:
                    break
                delta_k = min(need, inc_avail[k])
                out[k] = max(0.0, out[k] - delta_k)
                inc_avail[k] = max(0.0, inc_avail[k] - delta_k)
                need -= delta_k
            # 2) Drain passive 0-fee Yield Stack before trimming higher-APR active alpha increases
            if need > 1e-9 and out.get("hyperevm_yield_stack", 0.0) > 1e-9:
                take_ys_all = min(need, out["hyperevm_yield_stack"])
                out["hyperevm_yield_stack"] = max(0.0, out["hyperevm_yield_stack"] - take_ys_all)
                inc_avail.pop("hyperevm_yield_stack", None)
                need -= take_ys_all
            # 3) Trim remaining higher-APR alpha increases in ascending-APR waterfall order
            if need > 1e-9:
                for k in sorted(inc_avail.keys(), key=_waterfall_priority):
                    if need <= 1e-9:
                        break
                    if inc_avail[k] <= 1e-9:
                        continue
                    delta_k = min(need, inc_avail[k])
                    out[k] = max(0.0, out[k] - delta_k)
                    need -= delta_k
        elif inc_avail:
            inc_tot = sum(inc_avail.values())
            if inc_tot > 1e-9:
                scale = min(1.0, need / inc_tot)
                for k, avail_k in inc_avail.items():
                    delta_k = avail_k * scale
                    out[k] = max(0.0, out[k] - delta_k)
                    need -= delta_k

    if need > 1e-9:
        rem_avail = {
            k: (max(0.0, out[k] - cta_floor) if k == "crisis_cta" else out[k])
            for k in out
            if k != "hlp_savings_reserve"
        }
        if isinstance(sleeve_expected_apr, dict):
            # Drain remaining Tier-0 last among reserves, then ascending-APR active sleeves
            def _rem_priority(k: str) -> tuple[int, float, str]:
                if k == "tier0_lending_reserve":
                    return (0, 0.0, k)
                return (1 + _waterfall_priority(k)[0], as_float(sleeve_expected_apr.get(k), 0.0), k)

            for k in sorted(rem_avail.keys(), key=_rem_priority):
                if need <= 1e-9:
                    break
                avail_k = rem_avail[k]
                if avail_k <= 1e-9:
                    continue
                delta_k = min(need, avail_k)
                out[k] = max(0.0, out[k] - delta_k)
                need -= delta_k
        else:
            rem_tot = sum(v for v in rem_avail.values() if v > 1e-9)
            if rem_tot > 1e-9:
                scale = min(1.0, need / rem_tot)
                for k, avail_k in rem_avail.items():
                    if avail_k <= 1e-9:
                        continue
                    delta_k = avail_k * scale
                    out[k] = max(0.0, out[k] - delta_k)
                    need -= delta_k

    rounded = {k: round(v, 4) for k, v in out.items()}
    rounded["hlp_savings_reserve"] = round(min_hlp_w, 4)
    if max_hlp_reserve_weight is not None and internal_hlp_share > 1e-6 and "spot_perp_paper" in rounded:
        max_sp_r = max(0.0, (max_hlp_reserve_weight - rounded["hlp_savings_reserve"]) / max(internal_hlp_share, 1e-6))
        if rounded["spot_perp_paper"] > max_sp_r + 1e-12:
            rounded["spot_perp_paper"] = math.floor(max_sp_r * 10_000.0 + 1e-12) / 10_000.0
    diff = round(1.0 - sum(rounded.values()), 4)
    if abs(diff) > 0.0:
        if rounded.get("tier0_lending_reserve", 0.0) + diff >= 0.0:
            rounded["tier0_lending_reserve"] = round(rounded.get("tier0_lending_reserve", 0.0) + diff, 4)
        else:
            cand = [
                k
                for k in rounded
                if k != "hlp_savings_reserve"
                and rounded[k] + diff >= (cta_floor if k == "crisis_cta" else 0.0)
            ]
            if cand:
                pick = max(cand, key=lambda k: rounded[k])
                rounded[pick] = round(rounded[pick] + diff, 4)
    return rounded, round(blocked, 6)


def _apply_single_step_unwind_cap(
    target_weights: dict[str, float],
    actual_weights: dict[str, float],
    *,
    max_single_step_unwind_frac: float = 1.0,
    dust_unwind_full_threshold_weight: float = 0.05,
    hlp_lockup_active: bool = False,
    locked_floor_weights: dict[str, float] | None = None,
    exempt_keys: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Cap large single-step unwinds while allowing 100% single-step exits for <5% dust sleeves.

    When ``0 < max_single_step_unwind_frac < 1.0`` (e.g. ``0.70``), sleeves with ``target_w == 0.0``
    and ``actual_w < dust_unwind_full_threshold_weight`` (default 5% NAV) bypass the partial unwind
    cap so residual dust (like ``0.036 = 0.12 * 0.30``) unwinds completely in one step and frees
    allocation capacity immediately. Locked sleeves (e.g. ``hlp_savings_reserve`` during 96h
    lockup) are strictly pinned at or above their locked floor through renormalization and rounding.
    """
    out = {k: max(0.0, as_float(v, 0.0)) for k, v in target_weights.items()}
    dust_full_unwinds: list[str] = []
    cap_frac = as_float(max_single_step_unwind_frac, 1.0)
    dust_thresh = max(0.0, as_float(dust_unwind_full_threshold_weight, 0.05))

    locked_floors: dict[str, float] = {
        str(k): max(0.0, as_float(v, 0.0)) for k, v in (locked_floor_weights or {}).items() if as_float(v, 0.0) > 1e-9
    }
    if hlp_lockup_active and "hlp_savings_reserve" not in (locked_floor_weights or {}):
        cur_hlp_floor = max(0.0, as_float(actual_weights.get("hlp_savings_reserve"), 0.0))
        if cur_hlp_floor > 1e-9:
            locked_floors["hlp_savings_reserve"] = max(locked_floors.get("hlp_savings_reserve", 0.0), cur_hlp_floor)
    for lk, lv in locked_floors.items():
        if lk in out:
            out[lk] = max(out[lk], lv)

    for k in list(out.keys()):
        cur_w = max(0.0, as_float(actual_weights.get(k), 0.0))
        tgt_w = max(0.0, as_float(out.get(k), 0.0))
        if cur_w <= tgt_w + 1e-9:
            continue
        if k in locked_floors:
            out[k] = max(out[k], locked_floors[k])
            continue
        if tgt_w <= 1e-6 and 0.001 < cur_w <= dust_thresh + 1e-9:
            out[k] = 0.0
            dust_full_unwinds.append(k)
            continue
        if exempt_keys and k in exempt_keys:
            continue
        if 0.0 < cap_frac < 1.0 and k != "tier0_lending_reserve":
            max_drop = (cur_w - tgt_w) * cap_frac
            retained_w = cur_w - max_drop
            if tgt_w <= 1e-6 and retained_w < 0.01:
                out[k] = 0.0
                dust_full_unwinds.append(k)
            else:
                out[k] = max(tgt_w, retained_w)

    tot = sum(out.values())
    if abs(tot - 1.0) > 1e-9:
        excess = tot - 1.0
        if excess > 0.0:
            t0_w = out.get("tier0_lending_reserve", 0.0)
            t0_floor = locked_floors.get("tier0_lending_reserve", 0.0)
            t0_cur = max(t0_floor, as_float(actual_weights.get("tier0_lending_reserve"), 0.0))
            t0_inc = max(0.0, t0_w - t0_cur)
            take = min(excess, t0_inc)
            if take > 0.0:
                out["tier0_lending_reserve"] = max(t0_floor, t0_w - take)
                excess -= take
            if excess > 1e-9:
                inc_keys = [
                    k
                    for k in out
                    if k != "tier0_lending_reserve"
                    and out[k] > max(locked_floors.get(k, 0.0), as_float(actual_weights.get(k), 0.0)) + 1e-9
                ]
                inc_tot = sum(
                    out[k] - max(locked_floors.get(k, 0.0), as_float(actual_weights.get(k), 0.0)) for k in inc_keys
                )
                if inc_tot > 1e-9:
                    scale = min(1.0, excess / inc_tot)
                    for k in inc_keys:
                        floor_k = max(locked_floors.get(k, 0.0), as_float(actual_weights.get(k), 0.0))
                        delta_k = (out[k] - floor_k) * scale
                        out[k] = max(floor_k, out[k] - delta_k)
                        excess -= delta_k
            if excess > 1e-9 and out.get("tier0_lending_reserve", 0.0) > t0_floor + 1e-9:
                take2 = min(excess, out["tier0_lending_reserve"] - t0_floor)
                out["tier0_lending_reserve"] = max(t0_floor, out["tier0_lending_reserve"] - take2)
                excess -= take2
            if excess > 1e-9:
                # Pin locked floors (e.g. 96h HLP lockup) strictly and renormalize unlocked headroom to 1.0 - locked_sum
                locked_sum = sum(locked_floors.get(k, 0.0) for k in out)
                unlocked_budget = max(0.0, 1.0 - locked_sum)
                headroom = {k: max(0.0, out[k] - locked_floors.get(k, 0.0)) for k in out}
                headroom_sum = sum(headroom.values())
                if headroom_sum > 1e-9 and locked_sum <= 1.0 + 1e-9:
                    scale_u = unlocked_budget / headroom_sum
                    for k in out:
                        out[k] = locked_floors.get(k, 0.0) + headroom[k] * scale_u
                else:
                    rem = sum(out.values())
                    if rem > 1e-9:
                        out = {k: v / rem for k, v in out.items()}
        else:
            out["tier0_lending_reserve"] = max(0.0, out.get("tier0_lending_reserve", 0.0) - excess)

    rounded = {k: round(v, 4) for k, v in out.items()}
    for lk, lv in locked_floors.items():
        if lk in rounded:
            rounded[lk] = max(rounded[lk], round(lv, 4))
    diff = round(1.0 - sum(rounded.values()), 4)
    if abs(diff) > 0.0:
        t0_floor_r = round(locked_floors.get("tier0_lending_reserve", 0.0), 4)
        if "tier0_lending_reserve" in rounded and rounded["tier0_lending_reserve"] + diff >= t0_floor_r - 1e-12:
            rounded["tier0_lending_reserve"] = round(rounded["tier0_lending_reserve"] + diff, 4)
        else:
            cand = [
                k
                for k in rounded
                if (diff >= 0.0 or k not in locked_floors)
                and rounded[k] + diff >= (round(locked_floors.get(k, 0.0), 4) - 1e-12 if diff < 0.0 else 0.0)
            ]
            if not cand:
                cand = [k for k in rounded if rounded[k] + diff >= 0.0]
            if cand:
                pick = max(cand, key=lambda k: rounded[k])
                rounded[pick] = round(rounded[pick] + diff, 4)
    return rounded, dust_full_unwinds


def _allocate_exact_usd(total_usd: float, weights: dict[str, float]) -> dict[str, float]:
    """Allocate ``total_usd`` across ``weights`` so rounded cents sum exactly to ``round(total_usd, 2)``."""
    target_cents = int(round(max(0.0, as_float(total_usd)) * 100.0))
    clean_w = {str(k): max(0.0, as_float(v, 0.0)) for k, v in weights.items()}
    w_sum = sum(clean_w.values())
    if target_cents <= 0 or w_sum <= 1e-12:
        return {k: 0.0 for k in clean_w}
    raw_cents = {k: (target_cents * v / w_sum) for k, v in clean_w.items()}
    alloc_cents = {k: int(round(c)) for k, c in raw_cents.items()}
    diff_cents = target_cents - sum(alloc_cents.values())
    if diff_cents != 0:
        if clean_w.get("uninvested_cash", 0.0) > 0 and alloc_cents["uninvested_cash"] + diff_cents >= 0:
            alloc_cents["uninvested_cash"] += diff_cents
        elif "tier0_lending_reserve" in alloc_cents and alloc_cents["tier0_lending_reserve"] + diff_cents >= 0:
            alloc_cents["tier0_lending_reserve"] += diff_cents
        else:
            cand = [k for k in alloc_cents if alloc_cents[k] + diff_cents >= 0]
            if cand:
                pick = max(cand, key=lambda k: alloc_cents[k])
                alloc_cents[pick] += diff_cents
    return {k: round(c / 100.0, 2) for k, c in alloc_cents.items()}
