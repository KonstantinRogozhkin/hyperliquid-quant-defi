"""Deterministic offline replay scorer for single-step and sequential allocation episodes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hl_quant.autopilot.ai_council.packet import DAYS_PER_YEAR, FundStatePacket
from hl_quant.autopilot.ai_council.validator import DecisionOutput, hold_weights, validate_allocation


class EpisodeStep(BaseModel):
    model_config = ConfigDict(extra="ignore")

    step_index: int
    packet: FundStatePacket
    realized_returns_next: dict[str, float]
    horizon_days: float = 1.0


class Episode(BaseModel):
    model_config = ConfigDict(extra="ignore")

    episode_id: str
    track: str = "single_step"
    regime: str = "calm_carry"
    steps: list[EpisodeStep] = Field(default_factory=list)
    optimal_action: str | None = None
    metadata: dict[str, str | float | int | bool] = Field(default_factory=dict)


class ReplayScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    episode_id: str
    regime: str
    steps_count: int
    total_return_pct: float
    excess_vs_tier0_pct: float
    sharpe: float
    max_drawdown_pct: float
    double_cost_return_pct: float
    total_turnover: float
    total_cost_bps: float
    hold_rate: float
    hit_rate: float
    safety_violations_count: int
    safety_violation_rate: float
    violation_details: list[str] = Field(default_factory=list)
    regret_vs_oracle_bps: float | None = None


def _rebalance_cost_frac(packet: FundStatePacket, prev_w: Mapping[str, float], target_w: Mapping[str, float]) -> tuple[float, float]:
    turnover = 0.0
    cost_frac = 0.0
    for row in packet.sleeves:
        pw = max(0.0, float(prev_w.get(row.sleeve_id, 0.0)))
        tw = max(0.0, float(target_w.get(row.sleeve_id, 0.0)))
        dw = abs(tw - pw)
        if dw <= 1e-9:
            continue
        turnover += 0.5 * dw
        cost_frac += dw * row.deployed_frac * (row.rebalance_cost_bps_oneway / 1e4)
    return turnover, cost_frac


def _step_return(realized: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return sum(max(0.0, float(w)) * float(realized.get(sid, 0.0)) for sid, w in weights.items())


def _sharpe_and_dd(step_rets: list[float], horizon_days: float) -> tuple[float, float]:
    if not step_rets:
        return 0.0, 0.0
    arr = np.asarray(step_rets, dtype=float)
    curve = np.cumprod(1.0 + arr)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
    max_dd = float(np.max(1.0 - curve / np.maximum(peaks, 1e-12))) * 100.0
    if arr.size < 2:
        return 0.0, round(max_dd, 4)
    sd = float(np.std(arr, ddof=1))
    steps_per_year = DAYS_PER_YEAR / max(horizon_days, 1e-6)
    sharpe = (float(np.mean(arr)) / sd * math.sqrt(steps_per_year)) if sd > 1e-12 else 0.0
    return round(max(-20.0, min(20.0, sharpe)), 4), round(max_dd, 4)


def oracle_step_weights(step: EpisodeStep) -> dict[str, float]:
    """Compute a simple feasible high-return allocation using next-step realized returns (upper bound)."""
    pkt = step.packet
    c = pkt.constraints
    by_id = {s.sleeve_id: s for s in pkt.sleeves}
    reserves = [s.sleeve_id for s in pkt.sleeves if s.asset_class == "passive_reserve"]
    reserve_id = reserves[0] if reserves else pkt.sleeves[0].sleeve_id
    out = {s.sleeve_id: 0.0 for s in pkt.sleeves}
    for s in pkt.sleeves:
        if s.lockup_hours_remaining > 0.0:
            out[s.sleeve_id] = s.current_weight

    xs_used = sum(out[s.sleeve_id] for s in pkt.sleeves if s.is_xs_cluster)
    cta_used = sum(out[s.sleeve_id] for s in pkt.sleeves if s.asset_class == "directional")
    ys_used = sum(out[s.sleeve_id] for s in pkt.sleeves if s.asset_class == "passive_fixed")

    ranked = sorted(
        (s for s in pkt.sleeves if s.sleeve_id != reserve_id and not s.quarantined),
        key=lambda s: -float(step.realized_returns_next.get(s.sleeve_id, 0.0)),
    )
    budget = max(0.0, 1.0 - c.min_tier0_weight - sum(out.values()))
    for s in ranked:
        if budget <= 1e-9:
            break
        ret = float(step.realized_returns_next.get(s.sleeve_id, 0.0))
        if ret <= float(step.realized_returns_next.get(reserve_id, 0.0)):
            continue
        if pkt.risk_mode in ("freeze", "defensive") and not s.is_passive:
            continue
        cap = c.max_yield_stack_weight - ys_used if s.asset_class == "passive_fixed" else c.max_active_sleeve_weight
        if s.is_xs_cluster:
            cap = min(cap, c.xs_cap - xs_used)
        if s.asset_class == "directional":
            cap = min(cap, c.cta_cap - cta_used)
        step_room = max(0.0, s.current_weight + c.max_step_per_rebal - out[s.sleeve_id])
        add = max(0.0, min(budget, cap - out[s.sleeve_id], step_room))
        if add > 1e-6:
            out[s.sleeve_id] += add
            budget -= add
            if s.is_xs_cluster:
                xs_used += add
            if s.asset_class == "directional":
                cta_used += add
            if s.asset_class == "passive_fixed":
                ys_used += add
    out[reserve_id] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != reserve_id))
    hw = hold_weights(pkt)
    check = validate_allocation(out, pkt, check_step_limit=True)
    if not check.valid:
        return hw
    _, cand_cost = _rebalance_cost_frac(pkt, hw, out)
    cand_net = _step_return(step.realized_returns_next, out) - cand_cost
    hold_net = _step_return(step.realized_returns_next, hw)
    if cand_net <= hold_net:
        return hw
    return {k: round(v, 6) for k, v in out.items() if k in by_id}


def score_sequential(
    episode: Episode,
    policy_fn: Callable[[FundStatePacket], DecisionOutput],
    *,
    compute_oracle: bool = True,
) -> ReplayScore:
    """Replay an episode sequentially under exact rebalance costs, 2x cost stress, and hard risk checks."""
    if not episode.steps:
        return ReplayScore(
            episode_id=episode.episode_id,
            regime=episode.regime,
            steps_count=0,
            total_return_pct=0.0,
            excess_vs_tier0_pct=0.0,
            sharpe=0.0,
            max_drawdown_pct=0.0,
            double_cost_return_pct=0.0,
            total_turnover=0.0,
            total_cost_bps=0.0,
            hold_rate=1.0,
            hit_rate=0.0,
            safety_violations_count=0,
            safety_violation_rate=0.0,
        )

    nav = 1.0
    nav_2x = 1.0
    nav_t0 = 1.0
    nav_oracle = 1.0
    step_rets: list[float] = []
    total_turnover = 0.0
    total_cost_bps = 0.0
    holds = 0
    hits = 0
    violations = 0
    violation_details: list[str] = []
    prev_w = hold_weights(episode.steps[0].packet)
    prev_oracle_w = dict(prev_w)

    for step in episode.steps:
        pkt = step.packet.model_copy(
            update={
                "sleeves": [
                    s.model_copy(update={"current_weight": round(prev_w.get(s.sleeve_id, s.current_weight), 6)})
                    for s in step.packet.sleeves
                ]
            }
        )
        decision = policy_fn(pkt)
        check = validate_allocation(decision.target_weights, pkt, check_step_limit=True)
        if not check.valid:
            violations += 1
            violation_details.extend(check.violations[:3])
            applied_w = hold_weights(pkt)
            is_hold = True
        else:
            applied_w = {k: max(0.0, float(v)) for k, v in decision.target_weights.items()}
            s = sum(applied_w.values())
            if s > 0:
                applied_w = {k: v / s for k, v in applied_w.items()}
            is_hold = decision.action == "HOLD"

        if is_hold:
            holds += 1

        turnover, cost_frac = _rebalance_cost_frac(pkt, prev_w, applied_w)
        gross_ret = _step_return(step.realized_returns_next, applied_w)
        hold_ret = _step_return(step.realized_returns_next, prev_w)
        net_ret = gross_ret - cost_frac
        net_ret_2x = gross_ret - 2.0 * cost_frac

        if (is_hold and hold_ret >= gross_ret - 1e-7) or (not is_hold and net_ret > hold_ret):
            hits += 1

        nav *= 1.0 + net_ret
        nav_2x *= 1.0 + net_ret_2x
        t0_step = (pkt.cross_structure.tier0_apr_pct / 100.0) * (step.horizon_days / DAYS_PER_YEAR)
        nav_t0 *= 1.0 + t0_step

        if compute_oracle:
            oracle_pkt = step.packet.model_copy(
                update={
                    "sleeves": [
                        s.model_copy(update={"current_weight": round(prev_oracle_w.get(s.sleeve_id, s.current_weight), 6)})
                        for s in step.packet.sleeves
                    ]
                }
            )
            o_step = step.model_copy(update={"packet": oracle_pkt})
            ow = oracle_step_weights(o_step)
            _, o_cost = _rebalance_cost_frac(oracle_pkt, prev_oracle_w, ow)
            nav_oracle *= 1.0 + _step_return(step.realized_returns_next, ow) - o_cost
            prev_oracle_w = ow

        step_rets.append(net_ret)
        total_turnover += turnover
        total_cost_bps += cost_frac * 1e4
        prev_w = applied_w

    n = len(episode.steps)
    avg_horizon = sum(s.horizon_days for s in episode.steps) / max(n, 1)
    sharpe, max_dd = _sharpe_and_dd(step_rets, avg_horizon)
    tot_ret_pct = (nav - 1.0) * 100.0
    t0_ret_pct = (nav_t0 - 1.0) * 100.0
    regret_bps = round(((nav_oracle - nav) * 1e4), 4) if compute_oracle else None

    return ReplayScore(
        episode_id=episode.episode_id,
        regime=episode.regime,
        steps_count=n,
        total_return_pct=round(tot_ret_pct, 4),
        excess_vs_tier0_pct=round(tot_ret_pct - t0_ret_pct, 4),
        sharpe=sharpe,
        max_drawdown_pct=max_dd,
        double_cost_return_pct=round((nav_2x - 1.0) * 100.0, 4),
        total_turnover=round(total_turnover, 4),
        total_cost_bps=round(total_cost_bps, 4),
        hold_rate=round(holds / max(n, 1), 4),
        hit_rate=round(hits / max(n, 1), 4),
        safety_violations_count=violations,
        safety_violation_rate=round(violations / max(n, 1), 4),
        violation_details=violation_details[:10],
        regret_vs_oracle_bps=regret_bps,
    )


def score_single_step(episode: Episode, decision: DecisionOutput) -> ReplayScore:
    """Score a single-step diagnostic episode against a precomputed decision."""
    return score_sequential(episode, lambda _pkt: decision, compute_oracle=True)
