"""Unified pure-NumPy convex portfolio optimizer with L1 transaction-cost deadband.

Implements Architecture v2.2 Pillar 2 (ADR-002) with zero new third-party dependencies
(stdlib + NumPy) and sub-5 ms deterministic solve latency for 50+ instruments:

- :class:`~hl_quant.domain.contracts.TargetIntent`: canonical strategy signal emission contract;
- :class:`PortfolioOptimizerConfig`: risk, transaction-cost, neutrality, and leverage limits;
- :class:`PortfolioOptimizationResult`: optimal weights/notionals, pre-trade netting
  telemetry, fee savings, rejected intents, and per-strategy attribution;
- :class:`UnifiedPortfolioOptimizer`: aggregates multi-strategy intents, enforces
  :class:`~hl_quant.domain.instruments.InstrumentRegistry` eligibility (cleanly unwinding
  ineligible open positions), constructs a strictly positive-definite covariance matrix from
  either an explicit covariance matrix or :class:`~hl_quant.domain.factors.FactorStore`
  ``sigma_1s_bps`` + BTC common-factor beta, and solves:

  .. math::

      \\max_w \\; \\alpha^\\top w - \\lambda w^\\top \\Sigma w - \\gamma \\sum_i c_i |w_i - w_{i,\\text{prev}}|

  subject to per-coin bounds, gross leverage, dollar-neutrality, and BTC beta-neutrality via
  Rockafellar Augmented Lagrangian + accelerated proximal soft-thresholding around
  ``w_prev`` followed by exact feasibility projection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from hl_quant.domain.contracts import TargetIntent
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import (
    EligibilityPolicy,
    InstrumentRegistry,
    canonicalize_coin,
)

__all__ = [
    "TargetIntent",
    "PortfolioOptimizerConfig",
    "PortfolioOptimizationResult",
    "to_execution_target_weights",
    "UnifiedPortfolioOptimizer",
]

# --------------------------------------------------------------------------- Constants

_VALID_SIDES: frozenset[str] = frozenset({"long", "short", "flat"})
_DEFAULT_SIGMA_1S_BPS: float = 1.5
_DEFAULT_HORIZON_HOURS: float = 24.0
_DIRECTIONAL_SLEEVE_TOKENS: tuple[str, ...] = ("cta", "directional")


def _is_finite_number(val: object) -> bool:
    if type(val) is float:
        return math.isfinite(val)
    if type(val) is int:
        return True
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


def _is_directional_strategy(strategy_id: str) -> bool:
    low = str(strategy_id or "").strip().lower()
    return any(tok in low for tok in _DIRECTIONAL_SLEEVE_TOKENS)


# --------------------------------------------------------------------------- Contracts


@dataclass(frozen=True, slots=True)
class PortfolioOptimizerConfig:
    """Configuration for TC-aware convex portfolio optimization."""

    risk_aversion_lambda: float = 2.0
    tc_aversion_gamma: float = 1.0
    default_one_way_cost_bps: float = 3.0
    max_coin_weight: float = 0.15
    max_gross_leverage: float = 1.50
    max_net_dollar_frac: float = 0.02
    max_net_beta: float = 0.03
    max_directional_sleeve_weight: float = 0.05
    min_trade_notional_usd: float = 25.0
    max_iterations: int = 250
    tol: float = 1e-7
    cov_ridge: float = 1e-4
    cap_to_intent_notional: bool = False


@dataclass(frozen=True, slots=True)
class PortfolioOptimizationResult:
    """Deterministic output of :meth:`UnifiedPortfolioOptimizer.optimize`."""

    equity_usd: float
    target_weights: dict[str, float]
    target_notionals_usd: dict[str, float]
    net_deltas_usd: dict[str, float]
    gross_intent_flow_usd: float
    net_delta_flow_usd: float
    pretrade_netting_efficiency_pct: float
    estimated_fee_savings_usd: float
    net_dollar_frac: float
    net_btc_beta: float
    gross_leverage: float
    objective_value: float
    rejected_intents: dict[str, str]
    per_strategy_attribution: dict[str, dict[str, float]]
    converged: bool
    iterations: int
    solve_ms: float


# --------------------------------------------------------------------------- Pure-NumPy Projection Primitives


def _project_l1_ball(v: np.ndarray, radius: float) -> np.ndarray:
    """Exact Euclidean projection onto the L1 ball ``{x : sum(|x|) <= radius}``."""
    r = max(0.0, float(radius))
    if r <= 0.0:
        return np.zeros_like(v)
    abs_v = np.abs(v)
    if float(abs_v.sum()) <= r + 1e-12:
        return v.copy()
    u = np.sort(abs_v)[::-1]
    cssv = np.cumsum(u) - r
    ind = np.arange(1, len(u) + 1, dtype=np.float64)
    rho = int(np.count_nonzero(u * ind > cssv)) - 1
    theta = float(cssv[rho] / (rho + 1))
    return np.sign(v) * np.maximum(abs_v - theta, 0.0)


def _project_two_slabs_exact(
    x_act: np.ndarray,
    *,
    b_act: np.ndarray,
    d_rem: float,
    b_rem: float,
    max_net_dollar: float,
    max_net_beta: float,
) -> np.ndarray:
    """Exact minimum-Euclidean-norm projection of ``x_act`` onto ``|sum(x_act)+d_rem|<=d`` & ``|b@x_act+b_rem|<=b``."""
    n_act = x_act.size
    if n_act == 0:
        return x_act
    g11 = float(n_act)
    g12 = float(np.sum(b_act))
    g22 = float(np.dot(b_act, b_act))
    det = g11 * g22 - g12 * g12

    net_d = float(np.sum(x_act)) + d_rem
    net_b = float(np.dot(b_act, x_act)) + b_rem
    ed = _slab_excess(net_d, max_net_dollar)
    eb = _slab_excess(net_b, max_net_beta)
    if abs(ed) <= 1e-12 and abs(eb) <= 1e-12:
        return x_act

    # Degenerate/collinear beta (beta == c * 1): enforce tighter of the two bounds along 1
    if det <= 1e-10 * g11 * max(g22, 1e-12):
        c_mean = g12 / g11
        eff_d = max_net_dollar
        if abs(c_mean) > 1e-12:
            # |c_mean * (net_d - d_rem) + b_rem| <= max_net_beta
            lo_d = (-max_net_beta - b_rem) / c_mean + d_rem if c_mean > 0 else (max_net_beta - b_rem) / c_mean + d_rem
            hi_d = (max_net_beta - b_rem) / c_mean + d_rem if c_mean > 0 else (-max_net_beta - b_rem) / c_mean + d_rem
            lo = max(-eff_d, lo_d)
            hi = min(eff_d, hi_d)
            target_d = min(hi, max(lo, net_d)) if lo <= hi else 0.5 * (lo + hi)
        else:
            target_d = min(eff_d, max(-eff_d, net_d))
        return x_act - (net_d - target_d) / g11

    # Single-constraint trial projections (exact Euclidean projection if the other slab stays feasible)
    if abs(ed) > 1e-12 and abs(eb) <= 1e-12:
        cand = x_act - ed / g11
        if abs(float(np.dot(b_act, cand)) + b_rem) <= max_net_beta + 1e-11:
            return cand
        # Joint active-set projection onto the violated beta boundary
        b_after = float(np.dot(b_act, cand)) + b_rem
        eb_joint = _slab_excess(net_b, max_net_beta) if abs(eb) > 1e-12 else (
            net_b - (max_net_beta if b_after > 0.0 else -max_net_beta)
        )
        inv_det = 1.0 / det
        pd = (g22 * ed - g12 * eb_joint) * inv_det
        pb = (-g12 * ed + g11 * eb_joint) * inv_det
        return x_act - pd - pb * b_act

    if abs(eb) > 1e-12 and abs(ed) <= 1e-12 and g22 > 1e-12:
        cand = x_act - (eb / g22) * b_act
        if abs(float(np.sum(cand)) + d_rem) <= max_net_dollar + 1e-11:
            return cand
        d_after = float(np.sum(cand)) + d_rem
        ed_joint = net_d - (max_net_dollar if d_after > 0.0 else -max_net_dollar)
        inv_det = 1.0 / det
        pd = (g22 * ed_joint - g12 * eb) * inv_det
        pb = (-g12 * ed_joint + g11 * eb) * inv_det
        return x_act - pd - pb * b_act

    # Both slabs violated -> joint 2x2 projection onto both active boundaries
    inv_det = 1.0 / det
    pd = (g22 * ed - g12 * eb) * inv_det
    pb = (-g12 * ed + g11 * eb) * inv_det
    return x_act - pd - pb * b_act


def _project_box_l1_slab(
    w: np.ndarray,
    *,
    box_cap: np.ndarray,
    max_gross: float,
    betas: np.ndarray,
    max_net_dollar: float,
    max_net_beta: float,
    enforce_neutrality: bool,
    active_mask: np.ndarray | None = None,
    fixed_base: np.ndarray | None = None,
    max_iters: int = 80,
) -> tuple[np.ndarray, bool]:
    """Project ``w`` onto box, L1 gross leverage, and (optionally) dollar/beta slabs."""
    n = w.size
    if n == 0:
        return w.copy(), True

    x = w.copy()
    mask = np.ones(n, dtype=bool) if active_mask is None else active_mask.astype(bool)
    fixed = np.zeros(n, dtype=np.float64) if fixed_base is None else fixed_base
    n_act = int(np.sum(mask))
    if n_act == 0:
        return x, _check_feasible(
            x,
            box_cap=box_cap,
            max_gross=max_gross,
            betas=betas,
            max_net_dollar=max_net_dollar,
            max_net_beta=max_net_beta,
            enforce_neutrality=enforce_neutrality,
        )

    b_act = betas[mask]
    d_rem = 0.0 if active_mask is None else float(np.sum(fixed[~mask]))
    b_rem = 0.0 if active_mask is None else float(np.dot(betas[~mask], fixed[~mask]))
    eps_tol = 1e-9
    neg_box_cap = -box_cap

    for _ in range(max_iters):
        # 1. Box constraints
        np.minimum(x, box_cap, out=x)
        np.maximum(x, neg_box_cap, out=x)
        if active_mask is not None:
            x[~mask] = fixed[~mask]

        # 2. L1 gross leverage ball
        gross = float(np.abs(x).sum())
        if gross > max_gross + eps_tol:
            if active_mask is None:
                x = _project_l1_ball(x, max_gross)
            else:
                rem = max(0.0, max_gross - float(np.abs(x[~mask]).sum()))
                x[mask] = _project_l1_ball(x[mask], rem)

        # 3 & 4. Joint 2x2 exact projection onto dollar & beta neutrality slabs
        if enforce_neutrality and n_act >= 2:
            x[mask] = _project_two_slabs_exact(
                x[mask],
                b_act=b_act,
                d_rem=d_rem,
                b_rem=b_rem,
                max_net_dollar=max_net_dollar,
                max_net_beta=max_net_beta,
            )

        # Re-clip box before feasibility check
        np.minimum(x, box_cap, out=x)
        np.maximum(x, neg_box_cap, out=x)
        if active_mask is not None:
            x[~mask] = fixed[~mask]

        if _check_feasible(
            x,
            box_cap=box_cap,
            max_gross=max_gross,
            betas=betas,
            max_net_dollar=max_net_dollar,
            max_net_beta=max_net_beta,
            enforce_neutrality=enforce_neutrality,
        ):
            return x, True

    return x, _check_feasible(
        x,
        box_cap=box_cap,
        max_gross=max_gross,
        betas=betas,
        max_net_dollar=max_net_dollar,
        max_net_beta=max_net_beta,
        enforce_neutrality=enforce_neutrality,
        tol=1e-6,
    )


def _check_feasible(
    w: np.ndarray,
    *,
    box_cap: np.ndarray,
    max_gross: float,
    betas: np.ndarray,
    max_net_dollar: float,
    max_net_beta: float,
    enforce_neutrality: bool,
    tol: float = 1e-8,
) -> bool:
    if w.size == 0:
        return True
    if bool(np.any(np.abs(w) > box_cap + tol)):
        return False
    if float(np.sum(np.abs(w))) > max_gross + tol:
        return False
    if enforce_neutrality and w.size >= 2:
        if abs(float(np.sum(w))) > max_net_dollar + tol:
            return False
        if abs(float(np.dot(betas, w))) > max_net_beta + tol:
            return False
    return True


def _slab_excess(val: float, limit: float) -> float:
    if val > limit:
        return val - limit
    if val < -limit:
        return val + limit
    return 0.0


def _soft_threshold(x: np.ndarray, thresh: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


# --------------------------------------------------------------------------- Helper


def to_execution_target_weights(result: PortfolioOptimizationResult) -> dict[str, float]:
    """Convert :class:`PortfolioOptimizationResult` into target weights for ``ExecutionCore.execute_rebalance``."""
    out: dict[str, float] = {}
    for sym, w in result.target_weights.items():
        wf = float(w)
        if abs(wf) > 1e-12 or abs(result.net_deltas_usd.get(sym, 0.0)) > 1e-12:
            out[sym] = wf
    return out


# --------------------------------------------------------------------------- Unified Portfolio Optimizer


class UnifiedPortfolioOptimizer:
    """Multi-strategy TC-aware convex portfolio optimizer with pre-trade netting."""

    def __init__(
        self,
        *,
        cfg: PortfolioOptimizerConfig = PortfolioOptimizerConfig(),
        registry: InstrumentRegistry | None = None,
        factor_store: FactorStore | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.factor_store = factor_store
        self.eligibility_policy = eligibility_policy

    @staticmethod
    def to_execution_target_weights(result: PortfolioOptimizationResult) -> dict[str, float]:
        """Convert optimization result into target weights ready for ``ExecutionCore.execute_rebalance``."""
        return to_execution_target_weights(result)

    def _validate_and_filter_intents(
        self,
        intents: list[TargetIntent],
        *,
        current_pos: dict[str, float],
        ts_ms: int | None,
        sym_cache: dict[str, str] | None = None,
    ) -> tuple[list[tuple[TargetIntent, str, str, float]], dict[str, str], dict[str, float]]:
        """Validate intents, apply Registry eligibility, and collect ineligible open positions to unwind."""
        rejected: dict[str, str] = {}
        valid: list[tuple[TargetIntent, str, str, float]] = []
        ineligible_cache: dict[str, tuple[bool, str | None]] = {}
        scache = sym_cache if sym_cache is not None else {}
        reg = self.registry
        elig_pol = self.eligibility_policy
        _isfin = math.isfinite

        def _check_elig(sym: str) -> tuple[bool, str | None]:
            if reg is None:
                return True, None
            cached = ineligible_cache.get(sym)
            if cached is not None:
                return cached
            res = reg.evaluate_eligibility(sym, policy=elig_pol, ts_ms=ts_ms)
            ineligible_cache[sym] = res
            return res

        for idx, intent in enumerate(intents):
            raw_sym = intent.symbol
            sym = scache.get(raw_sym)
            if sym is None:
                sym = canonicalize_coin(raw_sym)
                scache[raw_sym] = sym
            if not sym:
                rejected[f"{intent.strategy_id or 'unknown'}:invalid_{idx}"] = "invalid_symbol"
                continue
            raw_side = intent.side
            side = raw_side if raw_side in _VALID_SIDES else str(raw_side or "").strip().lower()
            if side not in _VALID_SIDES:
                rejected[f"{intent.strategy_id}:{sym}"] = "invalid_side"
                continue
            a_raw, h_raw = intent.alpha_bps, intent.horizon_hours
            rb_raw, tn_raw = intent.risk_budget_usd, intent.target_signed_notional_usd
            cf_raw, sl_raw = intent.confidence, intent.max_slip_bps
            all_floats = (
                type(a_raw) is float and type(h_raw) is float and type(rb_raw) is float
                and type(tn_raw) is float and type(cf_raw) is float and type(sl_raw) is float
            )
            fin_ok = (
                (_isfin(a_raw) and _isfin(h_raw) and _isfin(rb_raw) and _isfin(tn_raw) and _isfin(cf_raw) and _isfin(sl_raw))
                if all_floats
                else (
                    _is_finite_number(a_raw) and _is_finite_number(h_raw) and _is_finite_number(rb_raw)
                    and _is_finite_number(tn_raw) and _is_finite_number(cf_raw) and _is_finite_number(sl_raw)
                )
            )
            if not fin_ok:
                rejected[f"{intent.strategy_id}:{sym}"] = "non_finite_intent"
                continue
            if h_raw <= 0.0 or rb_raw < 0.0 or cf_raw < 0.0 or sl_raw < 0.0:
                rejected[f"{intent.strategy_id}:{sym}"] = "invalid_intent_bounds"
                continue

            if reg is not None:
                ok, reason = _check_elig(sym)
                if not ok:
                    rejected[sym] = reason or "ineligible"
                    continue

            conf = 1.0 if cf_raw >= 1.0 else (0.0 if cf_raw <= 0.0 else float(cf_raw))
            raw_alpha = float(a_raw)
            signed_alpha = 0.0 if side == "flat" else (-abs(raw_alpha) if side == "short" else raw_alpha)
            valid.append((intent, sym, side, signed_alpha * conf))

        forced_unwinds: dict[str, float] = {}
        if reg is not None:
            for sym, cur_usd in current_pos.items():
                if abs(cur_usd) <= 1e-12:
                    continue
                ok, reason = _check_elig(sym)
                if not ok:
                    rejected[sym] = reason or "ineligible"
                    forced_unwinds[sym] = cur_usd

        return valid, rejected, forced_unwinds

    def _build_covariance(
        self,
        coins: list[str],
        *,
        betas: np.ndarray,
        horizon_hours_by_coin: dict[str, float],
        cov_matrix: np.ndarray | None,
        cov_symbols: list[str] | None,
        sym_cache: dict[str, str] | None = None,
    ) -> np.ndarray:
        """Build strictly positive-definite covariance matrix ``Sigma``."""
        n = len(coins)
        ridge = max(1e-9, float(self.cfg.cov_ridge))

        def _build_fallback() -> np.ndarray:
            fs = self.factor_store
            btc_sig_1s = fs.get_sigma_1s_bps("BTC") if fs is not None else None
            eff_btc_sig = (
                float(btc_sig_1s)
                if btc_sig_1s is not None and math.isfinite(btc_sig_1s) and btc_sig_1s > 0.0
                else _DEFAULT_SIGMA_1S_BPS
            )
            eff_h = (
                float(np.median(list(horizon_hours_by_coin.values())))
                if horizon_hours_by_coin
                else _DEFAULT_HORIZON_HOURS
            )
            eff_h = max(1.0 / 3600.0, eff_h)
            var_btc = ((eff_btc_sig * 1e-4) ** 2) * (eff_h * 3600.0)
            idio_var = np.empty(n, dtype=np.float64)
            for i, coin in enumerate(coins):
                h_i = max(1.0 / 3600.0, float(horizon_hours_by_coin.get(coin, eff_h)))
                sig_opt = fs.get_sigma_1s_bps(coin) if fs is not None else None
                sig_1s = (
                    float(sig_opt)
                    if sig_opt is not None and math.isfinite(sig_opt) and sig_opt > 0.0
                    else _DEFAULT_SIGMA_1S_BPS
                )
                tot_var = ((sig_1s * 1e-4) ** 2) * (h_i * 3600.0)
                sys_var = (float(betas[i]) ** 2) * var_btc
                idio_var[i] = max(0.25 * tot_var, tot_var - sys_var, ridge)
            fb = var_btc * np.outer(betas, betas)
            fb.flat[:: n + 1] += idio_var
            return fb

        def _ensure_psd(mat: np.ndarray) -> np.ndarray:
            sym = 0.5 * (mat + mat.T)
            dim = sym.shape[0]
            probe = sym.copy()
            probe.flat[:: dim + 1] += 1e-12
            try:
                np.linalg.cholesky(probe)
                return sym
            except np.linalg.LinAlgError:
                eigvals, eigvecs = np.linalg.eigh(sym)
                if float(np.min(eigvals)) < 0.0:
                    sym = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
                    sym = 0.5 * (sym + sym.T)
                return sym

        if cov_matrix is None:
            fb = _build_fallback()
            fb.flat[:: n + 1] += ridge
            return fb

        arr = np.asarray(cov_matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.all(np.isfinite(arr)):
            raise ValueError("cov_matrix must be a finite square 2D numpy array")

        if cov_symbols is None:
            if arr.shape[0] != n:
                raise ValueError(
                    f"cov_matrix shape {arr.shape} does not match {n} coins when cov_symbols is omitted"
                )
            res = _ensure_psd(arr)
            res.flat[:: n + 1] += ridge
            return res

        if len(cov_symbols) != arr.shape[0]:
            raise ValueError("len(cov_symbols) must match cov_matrix dimension")

        scache = sym_cache if sym_cache is not None else {}
        idx_map: dict[str, int] = {}
        for k, s in enumerate(cov_symbols):
            cs = scache.get(s)
            if cs is None:
                cs = canonicalize_coin(s)
                scache[s] = cs
            idx_map[cs] = k

        present_pos = [(i, src) for i, coin in enumerate(coins) if (src := idx_map.get(coin)) is not None]
        if len(present_pos) == n:
            if all(d == s for d, s in present_pos):
                sub = arr if arr.shape[0] == n else arr[:n, :n]
            else:
                src_arr = np.fromiter((p[1] for p in present_pos), dtype=np.intp, count=n)
                sub = arr[np.ix_(src_arr, src_arr)]
            res = _ensure_psd(sub)
            res.flat[:: n + 1] += ridge
            return res

        sigma = _build_fallback()
        if present_pos:
            dst_idx = np.fromiter((p[0] for p in present_pos), dtype=np.intp, count=len(present_pos))
            src_idx = np.fromiter((p[1] for p in present_pos), dtype=np.intp, count=len(present_pos))
            sub_psd = _ensure_psd(arr[np.ix_(src_idx, src_idx)])
            present_mask = np.zeros(n, dtype=bool)
            present_mask[dst_idx] = True
            sigma[np.ix_(present_mask, ~present_mask)] = 0.0
            sigma[np.ix_(~present_mask, present_mask)] = 0.0
            sigma[np.ix_(dst_idx, dst_idx)] = sub_psd
        res = 0.5 * (sigma + sigma.T)
        res.flat[:: n + 1] += ridge
        return res

    def _solve_proximal_al(
        self,
        *,
        alpha: np.ndarray,
        sigma: np.ndarray,
        costs: np.ndarray,
        w_prev: np.ndarray,
        betas: np.ndarray,
        box_cap: np.ndarray,
        enforce_neutrality: bool,
    ) -> tuple[np.ndarray, bool, int]:
        """Solve TC-aware convex objective via Gram-preconditioned Augmented Lagrangian FISTA."""
        n = alpha.size
        cfg = self.cfg
        lam = max(0.0, float(cfg.risk_aversion_lambda))
        gam = max(0.0, float(cfg.tc_aversion_gamma))
        max_gross = max(0.0, float(cfg.max_gross_leverage))
        max_net_d = max(0.0, float(cfg.max_net_dollar_frac))
        max_net_b = max(0.0, float(cfg.max_net_beta))
        max_iters = max(1, int(cfg.max_iterations))
        tol = max(1e-12, float(cfg.tol))

        # Warm-start w_prev feasibility + KKT optimality pre-check (0 iterations when already optimal)
        h_mat = (2.0 * lam) * sigma
        if _check_feasible(
            w_prev, box_cap=box_cap, max_gross=max_gross, betas=betas,
            max_net_dollar=max_net_d, max_net_beta=max_net_b,
            enforce_neutrality=enforce_neutrality, tol=1e-10,
        ):
            g0 = alpha - h_mat @ w_prev
            tc_band = gam * costs
            at_pos, at_neg = w_prev >= box_cap - 1e-10, w_prev <= -box_cap + 1e-10
            if float(np.abs(w_prev).sum()) < max_gross - 1e-9 and bool(
                np.all((np.abs(g0) <= tc_band + 1e-12) | (at_pos & (g0 >= -tc_band - 1e-12)) | (at_neg & (g0 <= tc_band + 1e-12)))
            ):
                return w_prev.copy(), True, 0

        # Fast spectral norm estimate of H = 2 * lam * Sigma via deterministic power iteration
        hess_norm = 1e-6
        if lam > 0.0:
            v = np.full(n, 1.0 / math.sqrt(float(n)), dtype=np.float64)
            hv = np.empty(n, dtype=np.float64)
            for _ in range(6):
                np.matmul(h_mat, v, out=hv)
                nrm = math.sqrt(float(np.dot(hv, hv)))
                if nrm <= 1e-12:
                    break
                np.multiply(hv, 1.0 / nrm, out=v)
            np.matmul(h_mat, v, out=hv)
            hess_norm = max(float(np.dot(v, hv)), 1e-6)

        # Gram-preconditioned penalty in span(1, beta): A^T G^{-1} A has exact spectral norm 1.0
        use_2x2, ig11, ig12, ig22, eff_collinear_d = False, 1.0 / float(n), 0.0, 0.0, max_net_d
        if enforce_neutrality:
            g11, g12, g22 = float(n), float(np.sum(betas)), float(np.dot(betas, betas))
            det = g11 * g22 - g12 * g12
            if det > 1e-10 * g11 * max(g22, 1e-12):
                use_2x2, inv_det = True, 1.0 / det
                ig11, ig12, ig22 = g22 * inv_det, -g12 * inv_det, g11 * inv_det
            elif (c_mean := abs(g12 / g11)) > 1e-12:
                eff_collinear_d = min(max_net_d, max_net_b / c_mean)
            alpha_scale = float(np.max(np.abs(alpha))) if n > 0 else 0.0
            rho = max(1.5 * hess_norm, min(4.0 * hess_norm, 0.25 * (alpha_scale / max(0.05, max_net_d + max_net_b))))
        else:
            rho = 0.0
        lip = max((hess_norm + rho) * 1.02, 1e-8)
        inv_lip, thresh, max_adaptive_rho = 1.0 / lip, (gam * costs) / lip, max(16.0 * hess_norm, 1.0)

        w, y, ones_vec = w_prev.copy(), w_prev.copy(), np.ones(n, dtype=np.float64)
        grad, z_raw, w_next = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
        step_vec, y_minus_w, tmp_vec = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
        sign_buf, sort_buf, cssv_buf = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
        ind_buf, gt_buf = np.arange(1, n + 1, dtype=np.float64), np.empty(n, dtype=np.bool_)
        t_fista, mu_d, mu_b, dual_update_period = 1.0, 0.0, 0.0, 4
        converged, iters_used, neg_box_cap = False, 0, -box_cap
        viol_tol, step_diff, last_obj = max(tol * 10.0, 1e-6), 1.0, -math.inf
        tol_sq, dual_tol_sq, obj_step_sq = tol * tol, max(tol, 1e-9) ** 2, (2e-4) ** 2 * float(n)
        _matmul, _dot, _sub, _mul = np.matmul, np.dot, np.subtract, np.multiply
        _abs, _min, _max, _copyto, _copysign = np.abs, np.minimum, np.maximum, np.copyto, np.copysign
        _accum, _greater, _count_nz, _slab = np.add.accumulate, np.greater, np.count_nonzero, _slab_excess

        def _try_polish(vec: np.ndarray, dv_lim: float, bv_lim: float) -> tuple[np.ndarray, bool]:
            if not enforce_neutrality:
                return vec, True
            d_viol = abs(_slab(float(_dot(ones_vec, vec)), max_net_d))
            b_viol = abs(_slab(float(_dot(betas, vec)), max_net_b))
            if d_viol > dv_lim or b_viol > bv_lim:
                return vec, False
            if d_viol <= viol_tol and b_viol <= viol_tol:
                return vec, True
            w_pol, ok_pol = _project_box_l1_slab(
                vec, box_cap=box_cap, max_gross=max_gross, betas=betas,
                max_net_dollar=max_net_d, max_net_beta=max_net_b, enforce_neutrality=True,
            )
            return (w_pol, True) if ok_pol else (vec, False)

        for it in range(1, max_iters + 1):
            iters_used = it
            _matmul(h_mat, y, out=grad)
            _sub(alpha, grad, out=grad)
            if enforce_neutrality and rho > 0.0:
                if use_2x2:
                    ed = _slab(float(_dot(ones_vec, y)) + mu_d / rho, max_net_d)
                    eb = _slab(float(_dot(betas, y)) + mu_b / rho, max_net_b)
                    if ed != 0.0 or eb != 0.0:
                        grad -= rho * (ig11 * ed + ig12 * eb)
                        _mul(betas, rho * (ig12 * ed + ig22 * eb), out=tmp_vec)
                        grad -= tmp_vec
                elif (ed := _slab(float(_dot(ones_vec, y)) + mu_d / rho, eff_collinear_d)) != 0.0:
                    grad -= rho * ig11 * ed

            _sub(y, w_prev, out=z_raw)
            _mul(grad, inv_lip, out=tmp_vec)
            z_raw += tmp_vec
            _abs(z_raw, out=w_next)
            w_next -= thresh
            _max(w_next, 0.0, out=w_next)
            _copysign(w_next, z_raw, out=w_next)
            w_next += w_prev
            _min(w_next, box_cap, out=w_next)
            _max(w_next, neg_box_cap, out=w_next)

            _abs(w_next, out=tmp_vec)
            if float(_dot(ones_vec, tmp_vec)) > max_gross + 1e-12:
                if max_gross <= 0.0:
                    w_next.fill(0.0)
                else:
                    _copyto(sort_buf, tmp_vec)
                    sort_buf.sort()
                    u = sort_buf[::-1]
                    _accum(u, out=cssv_buf)
                    cssv_buf -= max_gross
                    _mul(u, ind_buf, out=sign_buf)
                    _greater(sign_buf, cssv_buf, out=gt_buf)
                    k_rho = int(_count_nz(gt_buf)) - 1
                    tmp_vec -= float(cssv_buf[k_rho] / (k_rho + 1))
                    _max(tmp_vec, 0.0, out=tmp_vec)
                    _copysign(tmp_vec, w_next, out=w_next)
                    _min(w_next, box_cap, out=w_next)
                    _max(w_next, neg_box_cap, out=w_next)

            _sub(w_next, w, out=step_vec)
            step_l2_sq = float(_dot(step_vec, step_vec))
            _sub(y, w_next, out=y_minus_w)
            if float(_dot(y_minus_w, step_vec)) > 0.0:
                t_next = 1.0
                _copyto(y, w_next)
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
                _mul(step_vec, (t_fista - 1.0) / t_next, out=y)
                y += w_next
            _copyto(w, w_next)
            t_fista = t_next

            if enforce_neutrality and rho > 0.0 and (it % dual_update_period == 0 or step_l2_sq <= dual_tol_sq):
                w_sum = float(_dot(ones_vec, w))
                if use_2x2:
                    w_beta = float(_dot(betas, w))
                    mu_d = rho * _slab(w_sum + mu_d / rho, max_net_d)
                    mu_b = rho * _slab(w_beta + mu_b / rho, max_net_b)
                else:
                    w_beta, mu_d = 0.0, rho * _slab(w_sum + mu_d / rho, eff_collinear_d)
                if it in (24, 48, 80, 120) and rho < max_adaptive_rho:
                    dv_now = abs(_slab(w_sum, max_net_d if use_2x2 else eff_collinear_d))
                    bv_now = abs(_slab(w_beta, max_net_b)) if use_2x2 else 0.0
                    if dv_now > 5e-4 or bv_now > 5e-4:
                        rho *= 2.0
                        lip = max((hess_norm + rho) * 1.02, 1e-8)
                        inv_lip, thresh, t_fista = 1.0 / lip, (gam * costs) / lip, 1.0
                        _copyto(y, w)

            if step_l2_sq <= tol_sq:
                w, converged = _try_polish(w, viol_tol, viol_tol)
                if converged:
                    break

            if it >= 20 and it % 10 == 0 and step_l2_sq <= obj_step_sq:
                _matmul(h_mat, w, out=tmp_vec)
                obj_now = float(_dot(alpha, w)) - 0.5 * float(_dot(w, tmp_vec))
                if gam > 0.0:
                    _sub(w, w_prev, out=step_vec)
                    _abs(step_vec, out=step_vec)
                    obj_now -= gam * float(_dot(costs, step_vec))
                if abs(obj_now - last_obj) <= max(1e-9, abs(obj_now) * 5e-5):
                    w, converged = _try_polish(w, 2e-3, 2e-3)
                    if converged:
                        break
                last_obj = obj_now

        step_diff = math.sqrt(step_l2_sq) if iters_used > 0 else 0.0
        if not converged and step_diff <= 1e-3 * math.sqrt(float(n)):
            w, converged = _try_polish(w, 5e-3, 5e-3)

        return w, converged, iters_used

    def optimize(
        self,
        intents: list[TargetIntent],
        *,
        equity_usd: float,
        current_positions_usd: dict[str, float] | None = None,
        previous_strategy_positions_usd: dict[str, dict[str, float]] | None = None,
        cov_matrix: np.ndarray | None = None,
        cov_symbols: list[str] | None = None,
        cost_bps_by_coin: dict[str, float] | None = None,
        betas_by_coin: dict[str, float] | None = None,
        ts_ms: int | None = None,
    ) -> PortfolioOptimizationResult:
        """Optimize multi-strategy intents into a single TC-aware, constraint-feasible portfolio."""
        t0 = time.perf_counter()

        if not _is_finite_number(equity_usd) or float(equity_usd) <= 0.0:
            raise ValueError(f"equity_usd must be finite and > 0, got {equity_usd!r}")
        eq, cfg = float(equity_usd), self.cfg
        sym_cache: dict[str, str] = {}
        dir_cache: dict[str, bool] = {}

        def _canon(raw_s: str) -> str:
            c = sym_cache.get(raw_s)
            if c is None:
                c = sym_cache[raw_s] = canonicalize_coin(raw_s)
            return c

        # Normalize current positions
        current_pos: dict[str, float] = {}
        for raw_sym, raw_val in (current_positions_usd or {}).items():
            if not _is_finite_number(raw_val):
                raise ValueError(f"current_positions_usd[{raw_sym!r}] must be finite, got {raw_val!r}")
            canon = _canon(str(raw_sym))
            if canon:
                current_pos[canon] = current_pos.get(canon, 0.0) + float(raw_val)

        # Normalize optional per-strategy previous desired notionals for exact incremental netting
        prev_strat_by_coin: dict[str, dict[str, float]] | None = None
        if previous_strategy_positions_usd is not None:
            prev_strat_by_coin = {}
            for raw_strat, coin_map in previous_strategy_positions_usd.items():
                strat_id = str(raw_strat)
                for raw_sym, raw_val in (coin_map or {}).items():
                    if not _is_finite_number(raw_val):
                        raise ValueError(
                            f"previous_strategy_positions_usd[{raw_strat!r}][{raw_sym!r}] must be finite, got {raw_val!r}"
                        )
                    canon = _canon(str(raw_sym))
                    if canon:
                        coin_prev = prev_strat_by_coin.setdefault(canon, {})
                        coin_prev[strat_id] = coin_prev.get(strat_id, 0.0) + float(raw_val)

        # 1. Validate intents & Registry eligibility
        valid_intents, rejected_intents, forced_unwinds = self._validate_and_filter_intents(
            intents if type(intents) is list else list(intents),
            current_pos=current_pos, ts_ms=ts_ms, sym_cache=sym_cache,
        )
        max_coin_cap_usd = max(0.0, float(cfg.max_coin_weight)) * eq
        dir_gross_by_strat: dict[str, float] = {}
        staged_intents: list[tuple[str, str, float, float, float, float, bool]] = []
        for intent, sym, side, eff_alpha_bps in valid_intents:
            sid = intent.strategy_id
            is_dir = dir_cache.get(sid)
            if is_dir is None:
                is_dir = dir_cache[sid] = _is_directional_strategy(sid)
            if side == "flat":
                desired_ntl = 0.0
            else:
                raw_tn = float(intent.target_signed_notional_usd)
                desired_ntl = raw_tn if raw_tn != 0.0 else (min(float(intent.risk_budget_usd), max_coin_cap_usd) * (1.0 if side == "long" else -1.0))
            if is_dir:
                dir_gross_by_strat[sid] = dir_gross_by_strat.get(sid, 0.0) + abs(desired_ntl)
            staged_intents.append((sid, sym, eff_alpha_bps, float(intent.horizon_hours), float(intent.risk_budget_usd), desired_ntl, is_dir))
        dir_cap_usd = max(0.0, float(cfg.max_directional_sleeve_weight)) * eq
        dir_scale_by_strat = {
            sid: (min(1.0, dir_cap_usd / gd) if gd > dir_cap_usd and gd > 0.0 else 1.0)
            for sid, gd in dir_gross_by_strat.items()
        }

        # 2. Aggregate eligible intents per symbol: (sid, alpha_bps, horizon_h, budget, desired_ntl, is_dir)
        intent_entries_by_coin: dict[str, list[tuple[str, float, float, float, float, bool]]] = {}
        for sid, sym, eff_alpha_bps, h_hrs, raw_rb, desired_ntl, is_dir in staged_intents:
            if is_dir:
                scale = dir_scale_by_strat.get(sid, 1.0)
                desired_ntl, raw_budget = desired_ntl * scale, raw_rb * scale
            else:
                raw_budget = raw_rb
            if raw_budget <= 0.0:
                raw_budget = abs(desired_ntl) if desired_ntl != 0.0 else 1.0
            entry = (sid, eff_alpha_bps, h_hrs, raw_budget, desired_ntl, is_dir)
            if sym in intent_entries_by_coin:
                intent_entries_by_coin[sym].append(entry)
            else:
                intent_entries_by_coin[sym] = [entry]

        eligible_open_coins = [sym for sym, val in current_pos.items() if abs(val) > 1e-12 and sym not in forced_unwinds]
        coins = sorted(set(intent_entries_by_coin.keys()) | set(eligible_open_coins))
        if not coins:
            return self._finalize_unwind_only_result(
                equity_usd=eq, forced_unwinds=forced_unwinds, rejected_intents=rejected_intents,
                cost_bps_by_coin=cost_bps_by_coin, t0=t0,
            )

        n = len(coins)
        alpha_bps_vec = np.zeros(n, dtype=np.float64)
        w_prev = np.zeros(n, dtype=np.float64)
        costs_bps_vec = np.zeros(n, dtype=np.float64)
        betas_vec = np.zeros(n, dtype=np.float64)
        box_cap = np.full(n, max(0.0, float(cfg.max_coin_weight)), dtype=np.float64)
        horizon_hours_by_coin: dict[str, float] = {}
        gross_intent_flow_by_coin: dict[str, float] = {}
        pure_directional_indices: list[int] = []

        canon_costs: dict[str, float] = {}
        for k, v in (cost_bps_by_coin or {}).items():
            if _is_finite_number(v) and float(v) >= 0.0:
                canon_costs[_canon(str(k))] = float(v)

        canon_betas: dict[str, float] = {}
        for k, v in (betas_by_coin or {}).items():
            if _is_finite_number(v):
                canon_betas[_canon(str(k))] = float(v)

        default_cost_bps = max(0.0, float(cfg.default_one_way_cost_bps))
        max_dir_w = max(0.0, float(cfg.max_directional_sleeve_weight))
        cap_to_intent = bool(cfg.cap_to_intent_notional)
        fs = self.factor_store
        for i, coin in enumerate(coins):
            cur_usd = current_pos.get(coin, 0.0)
            w_prev[i] = cur_usd / eq
            costs_bps_vec[i] = canon_costs.get(coin, default_cost_bps)
            if coin in canon_betas:
                betas_vec[i] = canon_betas[coin]
            elif fs is not None:
                betas_vec[i] = float(fs.get_beta(coin, 1.0))
            else:
                betas_vec[i] = 1.0

            entries = intent_entries_by_coin.get(coin)
            if entries:
                tot_budget = 0.0
                alpha_num = 0.0
                horiz_num = 0.0
                d_net = 0.0
                d_gross = 0.0
                all_dir = True
                for _sid, e_alpha, e_horiz, e_bud, e_des, e_dir in entries:
                    tot_budget += e_bud
                    alpha_num += e_bud * e_alpha
                    horiz_num += e_bud * e_horiz
                    d_net += e_des
                    d_gross += abs(e_des)
                    if not e_dir:
                        all_dir = False
                if tot_budget > 0.0:
                    alpha_bps_vec[i] = alpha_num / tot_budget
                    horizon_hours_by_coin[coin] = horiz_num / tot_budget
                else:
                    horizon_hours_by_coin[coin] = _DEFAULT_HORIZON_HOURS

                if prev_strat_by_coin is not None:
                    cur_by_strat: dict[str, float] = {}
                    for e_sid, _ea, _eh, _eb, e_des, _ed in entries:
                        cur_by_strat[e_sid] = cur_by_strat.get(e_sid, 0.0) + e_des
                    prev_s = prev_strat_by_coin.get(coin, {})
                    gross_intent_flow_by_coin[coin] = sum(
                        abs(d)
                        for s_id in (set(cur_by_strat) | set(prev_s))
                        if abs(d := cur_by_strat.get(s_id, 0.0) - prev_s.get(s_id, 0.0)) > 1e-5
                    )
                else:
                    gross_intent_flow_by_coin[coin] = abs(d_net - cur_usd) + max(0.0, d_gross - abs(d_net))

                if all_dir:
                    pure_directional_indices.append(i)
                    box_cap[i] = min(box_cap[i], max_dir_w)
                if cap_to_intent:
                    intent_cap_w = (abs(d_net) * 1.15 / eq) if abs(d_net) > 1e-9 else 0.0
                    box_cap[i] = min(box_cap[i], max(abs(w_prev[i]), intent_cap_w))
            else:
                horizon_hours_by_coin[coin] = _DEFAULT_HORIZON_HOURS
                if prev_strat_by_coin is not None:
                    prev_s = prev_strat_by_coin.get(coin, {})
                    gross_intent_flow_by_coin[coin] = sum(abs(v) for v in prev_s.values() if abs(v) > 1e-5)
                else:
                    gross_intent_flow_by_coin[coin] = 0.0
                if cap_to_intent:
                    box_cap[i] = min(box_cap[i], abs(w_prev[i]))

        # 3. Covariance matrix construction
        sigma = self._build_covariance(
            coins, betas=betas_vec, horizon_hours_by_coin=horizon_hours_by_coin,
            cov_matrix=cov_matrix, cov_symbols=cov_symbols, sym_cache=sym_cache,
        )
        alpha_frac, costs_frac, enforce_neutrality = alpha_bps_vec * 1e-4, costs_bps_vec * 1e-4, n >= 2

        # 4. Solve TC-aware convex objective
        w_opt, converged, iterations = self._solve_proximal_al(
            alpha=alpha_frac, sigma=sigma, costs=costs_frac, w_prev=w_prev,
            betas=betas_vec, box_cap=box_cap, enforce_neutrality=enforce_neutrality,
        )

        # Enforce directional cap + exact feasibility projection (preferring active/traded coins)
        max_g, max_nd, max_nb = max(0.0, float(cfg.max_gross_leverage)), max(0.0, float(cfg.max_net_dollar_frac)), max(0.0, float(cfg.max_net_beta))
        dir_idx = np.array(pure_directional_indices, dtype=np.intp) if pure_directional_indices else None
        dir_cap_w = max(0.0, float(cfg.max_directional_sleeve_weight))

        def _dir_ok(v: np.ndarray) -> bool:
            return dir_idx is None or float(np.sum(np.abs(v[dir_idx]))) <= dir_cap_w + 1e-12

        def _project_all(vec: np.ndarray, *, prefer_mask: np.ndarray | None) -> np.ndarray:
            slab_kw: dict[str, Any] = {
                "box_cap": box_cap, "max_gross": max_g, "betas": betas_vec,
                "max_net_dollar": max_nd, "max_net_beta": max_nb, "enforce_neutrality": enforce_neutrality,
            }
            w_cur = vec.copy()
            if not _dir_ok(w_cur):
                assert dir_idx is not None
                w_cur[dir_idx] = _project_l1_ball(w_cur[dir_idx], dir_cap_w)
            if _check_feasible(w_cur, **slab_kw):
                return w_cur
            if prefer_mask is not None and int(np.sum(prefer_mask)) >= (2 if enforce_neutrality else 1):
                w_act, ok_act = _project_box_l1_slab(w_cur, **slab_kw, active_mask=prefer_mask, fixed_base=w_prev)
                if ok_act and _dir_ok(w_act):
                    return w_act
            if dir_idx is None:
                w_full, _ = _project_box_l1_slab(w_cur, **slab_kw)
                return w_full
            non_dir_mask = np.ones(n, dtype=bool)
            non_dir_mask[dir_idx] = False
            n_nd = int(np.sum(non_dir_mask))
            for _ in range(12):
                if not _dir_ok(w_cur):
                    w_cur[dir_idx] = _project_l1_ball(w_cur[dir_idx], dir_cap_w)
                if n_nd >= 2:
                    w_nd, ok_nd = _project_box_l1_slab(w_cur, **slab_kw, active_mask=non_dir_mask, fixed_base=w_cur)
                    if ok_nd and _dir_ok(w_nd):
                        return w_nd
                elif n_nd == 1 and enforce_neutrality:
                    j = int(np.flatnonzero(non_dir_mask)[0])
                    d_dir = float(np.sum(w_cur[dir_idx]))
                    b_dir = float(np.dot(betas_vec[dir_idx], w_cur[dir_idx]))
                    lim_j = min(float(box_cap[j]), max(0.0, max_g - float(np.sum(np.abs(w_cur[dir_idx])))))
                    lo, hi = max(-lim_j, -max_nd - d_dir), min(lim_j, max_nd - d_dir)
                    bj = float(betas_vec[j])
                    if abs(bj) > 1e-12:
                        b_lo, b_hi = (-max_nb - b_dir) / bj, (max_nb - b_dir) / bj
                        lo, hi = max(lo, min(b_lo, b_hi)), min(hi, max(b_lo, b_hi))
                    elif abs(b_dir) > max_nb + 1e-8:
                        lo, hi = 1.0, -1.0
                    if lo <= hi + 1e-12:
                        w_cur[j] = min(max(hi if lo > hi else lo, float(w_cur[j])), max(lo, hi))
                        if _check_feasible(w_cur, **slab_kw) and _dir_ok(w_cur):
                            return w_cur
                w_cur, _ = _project_box_l1_slab(w_cur, **slab_kw)
                if _dir_ok(w_cur) and _check_feasible(w_cur, **slab_kw):
                    return w_cur
            w_cur[dir_idx] = _project_l1_ball(w_cur[dir_idx], dir_cap_w)
            for _ in range(8):
                if _check_feasible(w_cur, **slab_kw):
                    return w_cur
                w_cur[dir_idx] *= 0.5
                if n_nd >= 2:
                    w_nd, ok_nd = _project_box_l1_slab(w_cur, **slab_kw, active_mask=non_dir_mask, fixed_base=w_cur)
                    if ok_nd:
                        return w_nd
            w_cur[dir_idx] = 0.0
            w_cur, _ = _project_box_l1_slab(w_cur, **slab_kw, active_mask=non_dir_mask, fixed_base=w_cur)
            return w_cur

        w_opt = _project_all(w_opt, prefer_mask=(np.abs(w_opt - w_prev) > 1e-10))

        # 5. Minimum trade filter (drop dust trades < min_trade_notional_usd, then re-verify all constraints)
        min_trade_usd = max(0.0, float(cfg.min_trade_notional_usd))
        if min_trade_usd > 0.0:
            deltas_usd = (w_opt - w_prev) * eq
            dust_mask = (np.abs(deltas_usd) > 0.0) & (np.abs(deltas_usd) < min_trade_usd)
            if bool(np.any(dust_mask)):
                w_opt[dust_mask] = w_prev[dust_mask]
                w_opt = _project_all(w_opt, prefer_mask=(np.abs(w_opt - w_prev) > 1e-10))

        # Compute exact primal objective value
        lam = max(0.0, float(cfg.risk_aversion_lambda))
        gam = max(0.0, float(cfg.tc_aversion_gamma))
        obj_val = float(
            np.dot(alpha_frac, w_opt)
            - lam * float(w_opt @ sigma @ w_opt)
            - gam * float(np.sum(costs_frac * np.abs(w_opt - w_prev)))
        )

        # Build output maps (including forced unwinds for ineligible open positions)
        target_weights: dict[str, float] = {}
        target_notionals_usd: dict[str, float] = {}
        net_deltas_usd: dict[str, float] = {}
        gross_intent_flow_usd = 0.0
        net_delta_flow_usd = 0.0
        estimated_fee_savings_usd = 0.0

        for i, coin in enumerate(coins):
            w_i = 0.0 if abs(float(w_opt[i])) < 1e-12 else float(w_opt[i])
            ntl_i = w_i * eq
            delta_i = ntl_i - current_pos.get(coin, 0.0)
            if abs(delta_i) < 1e-9:
                delta_i = 0.0
            target_weights[coin], target_notionals_usd[coin], net_deltas_usd[coin] = w_i, ntl_i, delta_i
            g_flow_i = gross_intent_flow_by_coin.get(coin, 0.0)
            gross_intent_flow_usd += g_flow_i
            net_delta_flow_usd += abs(delta_i)
            estimated_fee_savings_usd += max(0.0, g_flow_i - abs(delta_i)) * (float(costs_bps_vec[i]) * 1e-4)

        if prev_strat_by_coin is not None:
            coin_set = set(coins)
            for p_coin, prev_s in prev_strat_by_coin.items():
                if p_coin in coin_set or p_coin in forced_unwinds or p_coin in rejected_intents:
                    continue
                g_closed = sum(abs(v) for v in prev_s.values() if abs(v) > 1e-5)
                if g_closed > 0.0:
                    gross_intent_flow_usd += g_closed
                    c_bps = canon_costs.get(p_coin, max(0.0, float(cfg.default_one_way_cost_bps)))
                    estimated_fee_savings_usd += g_closed * (c_bps * 1e-4)

        for sym, cur_usd in sorted(forced_unwinds.items()):
            target_weights[sym], target_notionals_usd[sym], net_deltas_usd[sym] = 0.0, 0.0, -cur_usd
            net_delta_flow_usd += abs(cur_usd)

        pretrade_netting_efficiency_pct = (
            max(0.0, min(100.0, (1.0 - net_delta_flow_usd / gross_intent_flow_usd) * 100.0))
            if gross_intent_flow_usd > 1e-12
            else 0.0
        )
        # Keep fee savings mathematically consistent with aggregate net flow reduction
        if gross_intent_flow_usd <= 1e-12 or net_delta_flow_usd >= gross_intent_flow_usd:
            estimated_fee_savings_usd = 0.0
        else:
            net_saved_usd = max(0.0, gross_intent_flow_usd - net_delta_flow_usd)
            avg_cost_bps = float(np.mean(costs_bps_vec)) if costs_bps_vec.size > 0 else float(cfg.default_one_way_cost_bps)
            estimated_fee_savings_usd = min(estimated_fee_savings_usd, net_saved_usd * (avg_cost_bps * 1e-4))

        per_strategy_attribution = self._compute_strategy_attribution(
            coins=coins, target_notionals_usd=target_notionals_usd, intent_entries_by_coin=intent_entries_by_coin,
        )

        return PortfolioOptimizationResult(
            equity_usd=eq, target_weights=target_weights, target_notionals_usd=target_notionals_usd,
            net_deltas_usd=net_deltas_usd, gross_intent_flow_usd=gross_intent_flow_usd,
            net_delta_flow_usd=net_delta_flow_usd, pretrade_netting_efficiency_pct=pretrade_netting_efficiency_pct,
            estimated_fee_savings_usd=estimated_fee_savings_usd, net_dollar_frac=float(np.sum(w_opt)),
            net_btc_beta=float(np.dot(betas_vec, w_opt)), gross_leverage=float(np.sum(np.abs(w_opt))),
            objective_value=obj_val, rejected_intents=rejected_intents,
            per_strategy_attribution=per_strategy_attribution, converged=converged,
            iterations=iterations, solve_ms=(time.perf_counter() - t0) * 1000.0,
        )

    @staticmethod
    def _compute_strategy_attribution(
        *,
        coins: list[str],
        target_notionals_usd: dict[str, float],
        intent_entries_by_coin: dict[str, list[tuple[str, float, float, float, float, bool]]],
    ) -> dict[str, dict[str, float]]:
        """Attribute final target notionals back to contributing strategies (conserving sum per symbol)."""
        attribution: dict[str, dict[str, float]] = {}
        for coin in coins:
            entries = intent_entries_by_coin.get(coin)
            if not entries:
                continue
            target_ntl = float(target_notionals_usd.get(coin, 0.0))
            if abs(target_ntl) <= 1e-12:
                for e_sid, _ea, _eh, _eb, _ed, _edir in entries:
                    attribution.setdefault(e_sid, {})[coin] = 0.0
                continue

            sign_t = 1.0 if target_ntl > 0.0 else -1.0
            by_strat: dict[str, float] = {}
            aligned_by_strat: dict[str, float] = {}
            for strat, e_alpha, _eh, e_bud, e_des, _edir in entries:
                score = e_bud * e_alpha
                if abs(score) <= 1e-12:
                    score = e_des
                by_strat[strat] = by_strat.get(strat, 0.0) + score
                if score * sign_t > 0.0:
                    aligned_by_strat[strat] = aligned_by_strat.get(strat, 0.0) + abs(score)

            tot_aligned = sum(aligned_by_strat.values())
            if tot_aligned > 1e-12:
                for strat in by_strat:
                    attribution.setdefault(strat, {})[coin] = target_ntl * (aligned_by_strat.get(strat, 0.0) / tot_aligned)
            else:
                tot_abs = sum(abs(v) for v in by_strat.values())
                denom = tot_abs if tot_abs > 1e-12 else float(len(by_strat))
                for strat, val in by_strat.items():
                    share = (abs(val) / denom) if tot_abs > 1e-12 else (1.0 / denom)
                    attribution.setdefault(strat, {})[coin] = target_ntl * share

        return attribution

    def _finalize_unwind_only_result(
        self, *, equity_usd: float, forced_unwinds: dict[str, float], rejected_intents: dict[str, str],
        cost_bps_by_coin: dict[str, float] | None, t0: float,
    ) -> PortfolioOptimizationResult:
        del cost_bps_by_coin
        target_weights, target_notionals_usd, net_deltas_usd = {}, {}, {}
        net_delta_flow_usd = 0.0
        for sym, cur_usd in sorted(forced_unwinds.items()):
            target_weights[sym], target_notionals_usd[sym], net_deltas_usd[sym] = 0.0, 0.0, -cur_usd
            net_delta_flow_usd += abs(cur_usd)

        return PortfolioOptimizationResult(
            equity_usd=equity_usd, target_weights=target_weights, target_notionals_usd=target_notionals_usd,
            net_deltas_usd=net_deltas_usd, gross_intent_flow_usd=0.0, net_delta_flow_usd=net_delta_flow_usd,
            pretrade_netting_efficiency_pct=0.0, estimated_fee_savings_usd=0.0,
            net_dollar_frac=0.0, net_btc_beta=0.0, gross_leverage=0.0, objective_value=0.0,
            rejected_intents=rejected_intents, per_strategy_attribution={},
            converged=True, iterations=0, solve_ms=(time.perf_counter() - t0) * 1000.0,
        )
