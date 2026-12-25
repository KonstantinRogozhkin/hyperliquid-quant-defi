from __future__ import annotations

import math

import numpy as np


def _project_dollar_and_beta_neutral(
    raw_weights: dict[str, float],
    betas: dict[str, float],
    *,
    target_gross: float,
    max_single_weight: float,
    btc_beta_neutralize: bool,
    allow_btc_hedge: bool,
    per_coin_caps: dict[str, float] | None = None,
    extra_neutral_loadings: dict[str, dict[str, float]] | None = None,
    short_side_caps: dict[str, float] | None = None,
) -> dict[str, float]:
    """Project weights onto dollar-neutral & BTC-beta-neutral subspace with per-coin caps.

    ``extra_neutral_loadings`` adds further exact linear neutrality constraints
    ``sum_i w_i * x_i = 0`` (e.g. alt-index beta, leg vol-parity); coins missing from a
    loading map get ``x_i = 0``. ``short_side_caps`` tightens the short-side bound per coin
    (``w_i >= -short_cap_i``); a zero short cap removes a coin from the basket whenever the
    projection would otherwise leave it short. Both default to ``None`` -> legacy behaviour.
    """
    if not raw_weights or target_gross <= 0.0:
        return {}
    if short_side_caps:
        # Coins whose short side is closed: iteratively drop those the projection leaves short.
        no_short = {c for c, v in short_side_caps.items() if float(v) <= 1e-9}
        dropped: set[str] = set()
        out: dict[str, float] = {}
        for _ in range(len(raw_weights) + 1):
            out = _project_dollar_and_beta_neutral_core(
                {c: v for c, v in raw_weights.items() if c not in dropped},
                betas,
                target_gross=target_gross,
                max_single_weight=max_single_weight,
                btc_beta_neutralize=btc_beta_neutralize,
                allow_btc_hedge=allow_btc_hedge and "BTC" not in dropped,
                per_coin_caps=per_coin_caps,
                extra_neutral_loadings=extra_neutral_loadings,
                short_side_caps=short_side_caps,
            )
            newly_short = {c for c, w in out.items() if c in no_short and w < 0.0}
            if not newly_short:
                return out
            dropped |= newly_short
        return {}
    return _project_dollar_and_beta_neutral_core(
        raw_weights,
        betas,
        target_gross=target_gross,
        max_single_weight=max_single_weight,
        btc_beta_neutralize=btc_beta_neutralize,
        allow_btc_hedge=allow_btc_hedge,
        per_coin_caps=per_coin_caps,
        extra_neutral_loadings=extra_neutral_loadings,
    )


def _project_dollar_and_beta_neutral_core(
    raw_weights: dict[str, float],
    betas: dict[str, float],
    *,
    target_gross: float,
    max_single_weight: float,
    btc_beta_neutralize: bool,
    allow_btc_hedge: bool,
    per_coin_caps: dict[str, float] | None = None,
    extra_neutral_loadings: dict[str, dict[str, float]] | None = None,
    short_side_caps: dict[str, float] | None = None,
) -> dict[str, float]:
    if not raw_weights or target_gross <= 0.0:
        return {}
    coins = sorted(raw_weights.keys())
    if btc_beta_neutralize and allow_btc_hedge and "BTC" not in raw_weights:
        coins = sorted(set(coins) | {"BTC"})
    if per_coin_caps:
        # A coin with no room at all takes no part: the final scaling has no ratio for it.
        coins = [c for c in coins if float(per_coin_caps.get(c, 1.0)) > 1e-12]
    n = len(coins)
    if n < 2:
        return {}
    w = np.array([float(raw_weights.get(c, 0.0)) for c in coins], dtype=np.float64)
    b = np.array([float(betas.get(c, 1.0)) for c in coins], dtype=np.float64)
    b_centered = b - np.mean(b)
    b_denom = float(np.dot(b_centered, b_centered))
    eff_cap = max(1e-6, float(max_single_weight))
    if per_coin_caps:
        cap_vec = np.array(
            [max(0.0, min(eff_cap, float(per_coin_caps.get(c, eff_cap)))) for c in coins],
            dtype=np.float64,
        )
    else:
        cap_vec = np.full(n, eff_cap, dtype=np.float64)
    if short_side_caps:
        short_cap_vec = np.array(
            [
                max(0.0, min(float(cap_vec[i]), float(short_side_caps.get(c, float(cap_vec[i])))))
                for i, c in enumerate(coins)
            ],
            dtype=np.float64,
        )
    else:
        short_cap_vec = cap_vec
    cap_sum = float(np.sum(cap_vec))
    if cap_sum <= 1e-12:
        return {}
    eff_target_gross = min(float(target_gross), cap_sum)

    # Orthonormal basis of the extra constraint loadings, orthogonalised against the dollar
    # (ones) and BTC-beta directions so the legacy projection steps stay untouched.
    extra_basis: np.ndarray | None = None
    if extra_neutral_loadings:
        base_cols = [np.ones(n, dtype=np.float64) / math.sqrt(n)]
        if btc_beta_neutralize and b_denom > 1e-10:
            base_cols.append(b_centered / math.sqrt(b_denom))
        cols: list[np.ndarray] = []
        for loading in extra_neutral_loadings.values():
            x = np.array([float(loading.get(c, 0.0)) for c in coins], dtype=np.float64)
            if not np.all(np.isfinite(x)):
                continue
            x_norm0 = float(np.linalg.norm(x))
            if x_norm0 <= 1e-12:
                continue
            for q in base_cols + cols:
                x = x - float(np.dot(x, q)) * q
            x_norm = float(np.linalg.norm(x))
            if x_norm > 1e-6 * x_norm0:
                cols.append(x / x_norm)
        # Keep at least one free dimension beyond the constraints so the basket cannot collapse.
        max_extra = max(0, n - len(base_cols) - 2)
        if cols and max_extra > 0:
            extra_basis = np.column_stack(cols[:max_extra])

    def _subspace_project(vec: np.ndarray) -> np.ndarray:
        v = vec - np.mean(vec)
        if btc_beta_neutralize and b_denom > 1e-10:
            v = v - (float(np.dot(v, b_centered)) / b_denom) * b_centered
            v = v - np.mean(v)
        if extra_basis is not None:
            v = v - extra_basis @ (extra_basis.T @ v)
        return v

    for _ in range(40):
        w = _subspace_project(w)
        gross = float(np.sum(np.abs(w)))
        if gross <= 1e-12:
            return {}
        w = w * (eff_target_gross / gross)
        if bool(np.all(w <= cap_vec + 1e-9)) and bool(np.all(w >= -short_cap_vec - 1e-9)):
            break
        w = np.clip(w, -short_cap_vec, cap_vec)

    def _scale_into_caps(vec: np.ndarray, scale: float) -> np.ndarray:
        """Uniform scaling: preserves exact neutrality and all per-coin & OI caps."""
        v = vec * scale
        abs_v = np.abs(v)
        side_cap = np.where(v < 0.0, short_cap_vec, cap_vec)
        # A coin pinned at zero cap on its side contributes no ratio (handled by the caller's drop loop).
        ratios = np.where((abs_v > 1e-12) & (side_cap > 1e-12), side_cap / np.maximum(abs_v, 1e-12), np.inf)
        return v * min(1.0, max(0.0, float(np.min(ratios))))

    # Final exact subspace projection
    w = _subspace_project(w)
    gross = float(np.sum(np.abs(w)))
    if gross <= 1e-12:
        return {}
    full = w * (eff_target_gross / gross)
    w = _scale_into_caps(w, eff_target_gross / gross)
    fitted_gross = float(np.sum(np.abs(w)))
    if fitted_gross < eff_target_gross * (1.0 - 1e-6):
        # One tight leg shrinks the whole book by its own ratio. Prefer the nearest neutral book inside the caps
        # (Dykstra's projections), where only the legs that must give way do.
        inside, carry = full, np.zeros(n, dtype=np.float64)
        for _ in range(1000):
            neutral = _subspace_project(inside)
            inside = np.clip(neutral + carry, -short_cap_vec, cap_vec)
            carry = carry + neutral - inside
            if float(np.max(np.abs(inside - neutral))) < 1e-9:
                break
        nearest = _subspace_project(inside)
        gross = float(np.sum(np.abs(nearest)))
        nearest = _scale_into_caps(nearest, min(1.0, eff_target_gross / max(gross, 1e-12)))
        if float(np.sum(np.abs(nearest))) > fitted_gross:
            w = nearest
    return {c: float(w[i]) for i, c in enumerate(coins) if abs(float(w[i])) > 1e-6}


def _compute_alt_index_betas(
    resid_by_coin_ts: dict[str, dict[int, float]],
    *,
    min_overlap: int = 24,
) -> dict[str, float]:
    """OLS betas of each coin's BTC-residual hourly returns to their equal-weight cross-sectional mean.

    The equal-weight mean of BTC-residual returns is the alt-index factor left over after BTC
    neutralization; a dollar- and BTC-neutral basket that is long low-gamma / short high-gamma
    alts still carries it. Betas are clipped to ``[0, 3]`` like the BTC betas; coins with fewer
    than ``min_overlap`` aligned bars are omitted (loading 0).
    """
    coins = [c for c, rows in resid_by_coin_ts.items() if rows]
    if len(coins) < 3:
        return {}
    all_ts = sorted({t for c in coins for t in resid_by_coin_ts[c]})
    min_members = max(3, len(coins) // 2)
    index_by_ts: dict[int, float] = {}
    for t in all_ts:
        vals = [resid_by_coin_ts[c][t] for c in coins if t in resid_by_coin_ts[c]]
        if len(vals) >= min_members:
            index_by_ts[t] = float(np.mean(vals))
    out: dict[str, float] = {}
    for c in coins:
        pairs = [(index_by_ts[t], r) for t, r in resid_by_coin_ts[c].items() if t in index_by_ts]
        if len(pairs) < min_overlap:
            continue
        x = np.array([p[0] for p in pairs], dtype=np.float64)
        y = np.array([p[1] for p in pairs], dtype=np.float64)
        var_x = float(np.var(x))
        if var_x <= 1e-14:
            continue
        cov_xy = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
        g = cov_xy / var_x
        if math.isfinite(g):
            out[c] = max(0.0, min(3.0, g))
    return out


def _clamp_directional_exposure_targets(
    targets: dict[str, float],
    *,
    equity_usd: float,
    max_net_frac: float = 0.02,
    frozen_net_dollar_usd: float = 0.0,
    min_position_notional_usd: float = 250.0,
) -> dict[str, float]:
    """Clamp post-sizing targets so |net_directional_exposure| <= max_net_frac * equity_usd."""
    out = dict(targets)
    eq = max(1.0, float(equity_usd))
    max_net_usd = max(0.0, float(max_net_frac)) * eq
    for _ in range(6):
        net_dollar = sum(out.values()) + float(frozen_net_dollar_usd)
        if abs(net_dollar) <= max_net_usd + 1e-6:
            break
        changed = False
        if net_dollar > max_net_usd:
            excess = net_dollar - max_net_usd
            long_sum = sum(v for v in out.values() if v > 0.0)
            if long_sum > 1e-6:
                scale = max(0.0, (long_sum - excess) / long_sum)
                for c, v in list(out.items()):
                    if v > 0.0:
                        nv = v * scale
                        nv_clamped = nv if abs(nv) >= min_position_notional_usd else 0.0
                        if nv_clamped != v:
                            out[c] = nv_clamped
                            changed = True
        elif net_dollar < -max_net_usd:
            excess = -net_dollar - max_net_usd
            short_sum = sum(-v for v in out.values() if v < 0.0)
            if short_sum > 1e-6:
                scale = max(0.0, (short_sum - excess) / short_sum)
                for c, v in list(out.items()):
                    if v < 0.0:
                        nv = v * scale
                        nv_clamped = nv if abs(nv) >= min_position_notional_usd else 0.0
                        if nv_clamped != v:
                            out[c] = nv_clamped
                            changed = True
        if not changed:
            break
    return out
