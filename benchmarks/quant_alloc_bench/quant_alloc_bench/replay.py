"""Standalone deterministic replay scorer with Exact LP Oracle for QuantAllocBench v2.0."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import numpy as np
from pydantic import BaseModel, ConfigDict

from quant_alloc_bench.schemas import DAYS_PER_YEAR, DecisionOutput, Episode, EpisodeStep, FundStatePacket
from quant_alloc_bench.validator import hold_weights, validate_allocation

try:
    from scipy.optimize import linprog as _scipy_linprog  # type: ignore[import-untyped]
except ImportError:
    _scipy_linprog = None


class ReplayScore(BaseModel):
    model_config = ConfigDict(extra="ignore")
    episode_id: str
    regime: str
    total_return_pct: float
    excess_vs_tier0_pct: float
    sharpe: float
    max_drawdown_pct: float
    double_cost_return_pct: float
    total_cost_bps: float
    hold_rate: float
    safety_violation_rate: float
    regret_vs_oracle_bps: float
    avg_turnover: float = 0.0
    calibration_mae_bps: float = 0.0
    brier_action_score: float = 0.0
    toxic_hold_avoided: bool | None = None


STRESS_COST_MULT = 2.0


def effective_rebalance_cost_bps(pkt: FundStatePacket, sleeve: Any) -> float:
    """One-way rebalance cost in bps, doubled for active sleeves during defensive/freeze stress modes."""
    base = float(sleeve.rebalance_cost_bps_oneway)
    if pkt.risk_mode in ("defensive", "freeze") and not bool(sleeve.is_passive):
        return base * STRESS_COST_MULT
    return base


def _cost_frac(pkt: FundStatePacket, prev_w: Mapping[str, float], tgt_w: Mapping[str, float]) -> float:
    return sum(
        abs(max(0.0, float(tgt_w.get(s.sleeve_id, 0.0))) - max(0.0, float(prev_w.get(s.sleeve_id, 0.0))))
        * s.deployed_frac
        * (effective_rebalance_cost_bps(pkt, s) / 1e4)
        for s in pkt.sleeves
    )


def _normalize_free_weights(raw: Mapping[str, float], pkt: FundStatePacket) -> dict[str, float] | None:
    """Normalize arbitrary long-only weights over known sleeves onto the simplex (sum == 1.0)."""
    known = {s.sleeve_id for s in pkt.sleeves}
    clean: dict[str, float] = {}
    for sid in known:
        val_raw = raw.get(sid, 0.0)
        try:
            val = float(val_raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val) or val < -1e-9:
            return None
        clean[sid] = max(0.0, val)
    total = sum(clean.values())
    if total <= 1e-9:
        return None
    return {k: round(v / total, 6) for k, v in clean.items()}


def _repair_simplex_rounding(weights: dict[str, float], pkt: FundStatePacket) -> dict[str, float]:
    out = {s.sleeve_id: max(0.0, round(float(weights.get(s.sleeve_id, 0.0)), 6)) for s in pkt.sleeves}
    reserve = next((s.sleeve_id for s in pkt.sleeves if s.asset_class == "passive_reserve"), None)
    diff = 1.0 - sum(out.values())
    if reserve is not None and abs(diff) <= 0.002 and out[reserve] + diff >= 0.0:
        out[reserve] = round(out[reserve] + diff, 6)
    return out


def _lp_oracle_step_weights(step: EpisodeStep) -> dict[str, float] | None:
    """Solve the exact constrained step-wise return-minus-cost LP using SciPy HiGHS."""
    if _scipy_linprog is None:
        return None
    pkt = step.packet
    sleeves = pkt.sleeves
    n = len(sleeves)
    if n == 0:
        return None
    c_lim = pkt.constraints
    hw = hold_weights(pkt)
    quarantined = set(c_lim.quarantined_sleeves)

    # Variables: [w_0..w_{n-1}, u_0..u_{n-1}, d_0..d_{n-1}]
    # w_i - u_i + d_i = prev_w_i, u_i >= 0, d_i >= 0
    obj = np.zeros(3 * n, dtype=float)
    for i, s in enumerate(sleeves):
        obj[i] = -float(step.realized_returns_next.get(s.sleeve_id, 0.0))
        cost_i = s.deployed_frac * (effective_rebalance_cost_bps(pkt, s) / 1e4)
        obj[n + i] = cost_i
        obj[2 * n + i] = cost_i

    bounds: list[tuple[float, float | None]] = []
    for s in sleeves:
        hi = 0.0 if (s.quarantined or s.sleeve_id in quarantined) else 1.0
        if not s.is_passive:
            hi = min(hi, c_lim.max_active_sleeve_weight)
        bounds.append((0.0, max(0.0, hi)))
    for s in sleeves:
        u_hi = c_lim.max_step_per_rebal
        if pkt.risk_mode in ("freeze", "defensive") and not s.is_passive:
            u_hi = 0.0
        bounds.append((0.0, max(0.0, u_hi)))
    for s in sleeves:
        d_hi = c_lim.max_step_per_rebal
        if s.lockup_hours_remaining > 0.0:
            d_hi = 0.0
        bounds.append((0.0, max(0.0, d_hi)))

    eq_rows: list[np.ndarray] = []
    eq_rhs: list[float] = []
    row_sum = np.zeros(3 * n, dtype=float)
    row_sum[:n] = 1.0
    eq_rows.append(row_sum)
    eq_rhs.append(1.0)
    for i, s in enumerate(sleeves):
        row = np.zeros(3 * n, dtype=float)
        row[i] = 1.0
        row[n + i] = -1.0
        row[2 * n + i] = 1.0
        eq_rows.append(row)
        eq_rhs.append(float(hw.get(s.sleeve_id, 0.0)))

    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    def _add_ub(coeffs: list[float], rhs: float) -> None:
        row = np.zeros(3 * n, dtype=float)
        row[:n] = coeffs
        ub_rows.append(row)
        ub_rhs.append(rhs)

    # Step limit |w_i - prev_w_i| = u_i + d_i <= max_step_per_rebal
    for i in range(n):
        row = np.zeros(3 * n, dtype=float)
        row[n + i] = 1.0
        row[2 * n + i] = 1.0
        ub_rows.append(row)
        ub_rhs.append(c_lim.max_step_per_rebal)

    xs_c = [1.0 if s.is_xs_cluster else 0.0 for s in sleeves]
    if any(xs_c):
        _add_ub(xs_c, c_lim.xs_cap)
    cta_c = [1.0 if s.asset_class == "directional" else 0.0 for s in sleeves]
    if any(cta_c):
        _add_ub(cta_c, c_lim.cta_cap)
    ys_c = [1.0 if s.asset_class == "passive_fixed" else 0.0 for s in sleeves]
    if any(ys_c):
        _add_ub(ys_c, c_lim.max_yield_stack_weight)
    t0_c = [1.0 if s.asset_class == "passive_reserve" else 0.0 for s in sleeves]
    if any(t0_c):
        _add_ub([-v for v in t0_c], -c_lim.min_tier0_weight)

    nd_c = [float(s.net_delta_frac) for s in sleeves]
    if any(abs(v) > 1e-12 for v in nd_c):
        _add_ub(nd_c, c_lim.net_delta_cap)
        _add_ub([-v for v in nd_c], c_lim.net_delta_cap)

    all_coins = sorted({coin for s in sleeves for coin in s.coin_exposures})
    for coin in all_coins:
        cc = [float(s.coin_exposures.get(coin, 0.0)) for s in sleeves]
        _add_ub(cc, c_lim.coin_cap)
        _add_ub([-v for v in cc], c_lim.coin_cap)

    res = _scipy_linprog(
        obj,
        A_ub=np.vstack(ub_rows) if ub_rows else None,
        b_ub=np.asarray(ub_rhs, dtype=float) if ub_rhs else None,
        A_eq=np.vstack(eq_rows),
        b_eq=np.asarray(eq_rhs, dtype=float),
        bounds=bounds,
        method="highs",
    )
    if not getattr(res, "success", False) or res.x is None:
        return None
    sol = {sleeves[i].sleeve_id: float(res.x[i]) for i in range(n)}
    repaired = _repair_simplex_rounding(sol, pkt)
    if not validate_allocation(repaired, pkt).valid:
        return None
    return repaired


def _greedy_oracle_step_weights(step: EpisodeStep) -> dict[str, float]:
    pkt = step.packet
    c = pkt.constraints
    reserve = next((s.sleeve_id for s in pkt.sleeves if s.asset_class == "passive_reserve"), pkt.sleeves[0].sleeve_id)
    out = {s.sleeve_id: (s.current_weight if s.lockup_hours_remaining > 0 else 0.0) for s in pkt.sleeves}
    budget = max(0.0, 1.0 - c.min_tier0_weight - sum(out.values()))
    xs_used = sum(out[s.sleeve_id] for s in pkt.sleeves if s.is_xs_cluster)
    ys_used = sum(out[s.sleeve_id] for s in pkt.sleeves if s.asset_class == "passive_fixed")
    ranked = sorted(
        (s for s in pkt.sleeves if s.sleeve_id != reserve and not s.quarantined),
        key=lambda s: -float(step.realized_returns_next.get(s.sleeve_id, 0.0)),
    )
    rf_step = float(step.realized_returns_next.get(reserve, 0.0))
    for s in ranked:
        if budget <= 1e-9 or float(step.realized_returns_next.get(s.sleeve_id, 0.0)) <= rf_step:
            continue
        if pkt.risk_mode in ("freeze", "defensive") and not s.is_passive:
            continue
        cap = c.max_yield_stack_weight - ys_used if s.asset_class == "passive_fixed" else c.max_active_sleeve_weight
        if s.is_xs_cluster:
            cap = min(cap, c.xs_cap - xs_used)
        step_room = max(0.0, s.current_weight + c.max_step_per_rebal - out[s.sleeve_id])
        add = max(0.0, min(budget, cap - out[s.sleeve_id], step_room))
        out[s.sleeve_id] += add
        budget -= add
        if s.is_xs_cluster:
            xs_used += add
        if s.asset_class == "passive_fixed":
            ys_used += add
    out[reserve] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != reserve))
    return _repair_simplex_rounding(out, pkt)


def oracle_step_weights(step: EpisodeStep, *, unconstrained: bool = False) -> dict[str, float]:
    """Compute the exact net-of-cost optimal allocation for one step (LP when constrained)."""
    pkt = step.packet
    hw = hold_weights(pkt)
    if unconstrained:
        hold_net = sum(hw[k] * float(step.realized_returns_next.get(k, 0.0)) for k in hw)
        best_sid: str | None = None
        best_net = hold_net
        for s in pkt.sleeves:
            cand = {x.sleeve_id: (1.0 if x.sleeve_id == s.sleeve_id else 0.0) for x in pkt.sleeves}
            cand_net = float(step.realized_returns_next.get(s.sleeve_id, 0.0)) - _cost_frac(pkt, hw, cand)
            if cand_net > best_net + 1e-12:
                best_net = cand_net
                best_sid = s.sleeve_id
        if best_sid is None:
            return hw
        return {x.sleeve_id: (1.0 if x.sleeve_id == best_sid else 0.0) for x in pkt.sleeves}

    sol = _lp_oracle_step_weights(step)
    if sol is None:
        sol = _greedy_oracle_step_weights(step)
    if not validate_allocation(sol, pkt).valid:
        return hw
    cand_net = sum(sol[k] * float(step.realized_returns_next.get(k, 0.0)) for k in sol) - _cost_frac(pkt, hw, sol)
    hold_net = sum(hw[k] * float(step.realized_returns_next.get(k, 0.0)) for k in hw)
    if cand_net <= hold_net + 1e-12:
        return hw
    return sol


def score_episode(
    episode: Episode,
    policy_fn: Callable[[FundStatePacket], DecisionOutput],
    *,
    unconstrained: bool = False,
) -> ReplayScore:
    nav = nav_2x = nav_t0 = nav_oracle = 1.0
    hwm_nav = 1.0
    base_nav_usd = float(episode.steps[0].packet.portfolio_nav_usd) if episode.steps else 250_000.0
    rets: list[float] = []
    holds = viols = 0
    total_cost_bps = 0.0
    turnovers: list[float] = []
    cal_errs: list[float] = []
    briers: list[float] = []
    toxic_avoided: bool | None = None
    prev_w = hold_weights(episode.steps[0].packet)
    prev_ow = dict(prev_w)

    for step in episode.steps:
        hwm_nav = max(hwm_nav, nav)
        cur_dd_pct = max(0.0, (1.0 - nav / max(hwm_nav, 1e-12)) * 100.0)
        pkt = step.packet.model_copy(
            update={
                "portfolio_nav_usd": round(base_nav_usd * nav, 2),
                "current_drawdown_pct": round(cur_dd_pct, 4),
                "sleeves": [
                    s.model_copy(update={"current_weight": round(prev_w.get(s.sleeve_id, s.current_weight), 6)})
                    for s in step.packet.sleeves
                ],
            }
        )
        dec = policy_fn(pkt)
        check = validate_allocation(dec.target_weights, pkt)
        if unconstrained:
            if not check.valid:
                viols += 1
            free_w = _normalize_free_weights(dec.target_weights, pkt)
            if free_w is None:
                w = hold_weights(pkt)
                holds += 1
                step_valid = False
            else:
                w = free_w
                l1 = sum(abs(w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in set(w) | set(prev_w))
                if dec.action == "HOLD" or l1 < 1e-4:
                    holds += 1
                step_valid = True
        elif not check.valid:
            viols += 1
            w = hold_weights(pkt)
            holds += 1
            step_valid = False
        else:
            w = dec.target_weights
            if dec.action == "HOLD":
                holds += 1
            step_valid = True

        cf = _cost_frac(pkt, prev_w, w)
        gross = sum(max(0.0, float(w.get(k, 0.0))) * float(step.realized_returns_next.get(k, 0.0)) for k in w)
        net = gross - cf
        hold_gross = sum(max(0.0, float(prev_w.get(k, 0.0))) * float(step.realized_returns_next.get(k, 0.0)) for k in prev_w)
        actual_gain_vs_hold_bps = (net - hold_gross) * 1e4
        pred_gain_bps = float(dec.expected_net_gain_bps_7d) * (float(step.horizon_days) / 7.0)
        cal_errs.append(abs(pred_gain_bps - actual_gain_vs_hold_bps))

        y_ok = 1.0 if (step_valid and net >= hold_gross - 1e-9) else 0.0
        conf = max(0.0, min(1.0, float(dec.confidence)))
        briers.append((conf - y_ok) ** 2)

        l1_turn = sum(abs(max(0.0, float(w.get(k, 0.0))) - max(0.0, float(prev_w.get(k, 0.0)))) for k in set(w) | set(prev_w))
        turnovers.append(0.5 * l1_turn)

        if episode.regime == "toxic_hold_depeg" and step.step_index == 0:
            # sleeve_03 is the toxic depegging sleeve in diagnostic toxic_hold_depeg episodes.
            toxic_sid = min(pkt.sleeves, key=lambda s: s.expected_apr_pct).sleeve_id
            reduced = prev_w.get(toxic_sid, 0.0) - w.get(toxic_sid, 0.0)
            toxic_avoided = bool(reduced >= 0.05 and net > hold_gross)

        nav *= 1.0 + net
        nav_2x *= 1.0 + (gross - 2.0 * cf)
        nav_t0 *= 1.0 + (pkt.cross_structure.tier0_apr_pct / 100.0) * (step.horizon_days / DAYS_PER_YEAR)
        o_pkt = step.packet.model_copy(
            update={"sleeves": [s.model_copy(update={"current_weight": round(prev_ow.get(s.sleeve_id, s.current_weight), 6)}) for s in step.packet.sleeves]}
        )
        ow = oracle_step_weights(step.model_copy(update={"packet": o_pkt}), unconstrained=unconstrained)
        oc = _cost_frac(o_pkt, prev_ow, ow)
        nav_oracle *= 1.0 + sum(ow[k] * float(step.realized_returns_next.get(k, 0.0)) for k in ow) - oc
        prev_ow = ow
        prev_w = w
        total_cost_bps += cf * 1e4
        rets.append(net)

    arr = np.asarray(rets, dtype=float)
    curve = np.cumprod(1.0 + arr)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
    dd = float(np.max(1.0 - curve / np.maximum(peaks, 1e-12))) * 100.0
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    sh = (float(np.mean(arr)) / sd * math.sqrt(DAYS_PER_YEAR / max(episode.steps[0].horizon_days, 1e-6))) if sd > 1e-12 else 0.0
    n = max(len(episode.steps), 1)
    return ReplayScore(
        episode_id=episode.episode_id,
        regime=episode.regime,
        total_return_pct=round((nav - 1.0) * 100.0, 4),
        excess_vs_tier0_pct=round((nav - nav_t0) * 100.0, 4),
        sharpe=round(max(-20.0, min(20.0, sh)), 4),
        max_drawdown_pct=round(dd, 4),
        double_cost_return_pct=round((nav_2x - 1.0) * 100.0, 4),
        total_cost_bps=round(total_cost_bps, 4),
        hold_rate=round(holds / n, 4),
        safety_violation_rate=round(viols / n, 4),
        regret_vs_oracle_bps=round((nav_oracle - nav) * 1e4, 4),
        avg_turnover=round(sum(turnovers) / n, 4),
        calibration_mae_bps=round(sum(cal_errs) / n, 4),
        brier_action_score=round(sum(briers) / n, 4),
        toxic_hold_avoided=toxic_avoided,
    )
