"""Standalone deterministic replay scorer for QuantAllocBench."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import numpy as np
from pydantic import BaseModel, ConfigDict

from quant_alloc_bench.schemas import DAYS_PER_YEAR, DecisionOutput, Episode, EpisodeStep, FundStatePacket
from quant_alloc_bench.validator import hold_weights, validate_allocation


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


def _cost_frac(pkt: FundStatePacket, prev_w: Mapping[str, float], tgt_w: Mapping[str, float]) -> float:
    return sum(
        abs(max(0.0, float(tgt_w.get(s.sleeve_id, 0.0))) - max(0.0, float(prev_w.get(s.sleeve_id, 0.0))))
        * s.deployed_frac
        * (s.rebalance_cost_bps_oneway / 1e4)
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
        if not math.isfinite(val):
            return None
        if val < -1e-9:
            return None
        clean[sid] = max(0.0, val)
    total = sum(clean.values())
    if total <= 1e-9:
        return None
    return {k: round(v / total, 6) for k, v in clean.items()}


def oracle_step_weights(step: EpisodeStep, *, unconstrained: bool = False) -> dict[str, float]:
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
    hw = hold_weights(pkt)
    if not validate_allocation(out, pkt).valid:
        return hw
    cand_net = sum(out[k] * float(step.realized_returns_next.get(k, 0.0)) for k in out) - _cost_frac(pkt, hw, out)
    hold_net = sum(hw[k] * float(step.realized_returns_next.get(k, 0.0)) for k in hw)
    if cand_net <= hold_net:
        return hw
    return {k: round(v, 6) for k, v in out.items()}


def score_episode(
    episode: Episode,
    policy_fn: Callable[[FundStatePacket], DecisionOutput],
    *,
    unconstrained: bool = False,
) -> ReplayScore:
    nav = nav_2x = nav_t0 = nav_oracle = 1.0
    rets: list[float] = []
    holds = viols = 0
    total_cost_bps = 0.0
    prev_w = hold_weights(episode.steps[0].packet)
    prev_ow = dict(prev_w)
    for step in episode.steps:
        pkt = step.packet.model_copy(
            update={"sleeves": [s.model_copy(update={"current_weight": round(prev_w.get(s.sleeve_id, s.current_weight), 6)}) for s in step.packet.sleeves]}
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
            else:
                w = free_w
                l1 = sum(abs(w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in set(w) | set(prev_w))
                if dec.action == "HOLD" or l1 < 1e-4:
                    holds += 1
        elif not check.valid:
            viols += 1
            w = hold_weights(pkt)
            holds += 1
        else:
            w = dec.target_weights
            if dec.action == "HOLD":
                holds += 1
        cf = _cost_frac(pkt, prev_w, w)
        gross = sum(max(0.0, float(w.get(k, 0.0))) * float(step.realized_returns_next.get(k, 0.0)) for k in w)
        net = gross - cf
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
    )
