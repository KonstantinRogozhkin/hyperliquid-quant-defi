"""Strict decision schema and deterministic hard risk validator for AI Council allocations."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hl_quant.autopilot.ai_council.packet import FundStatePacket, SleeveStateRow, reserve_sleeve_id


# Models round the weights they repeat: a holding within 1% of the current one has not grown.
_ROUNDING = 1.01


class DecisionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["HOLD", "REBALANCE"]
    target_weights: dict[str, float]
    expected_net_gain_bps_7d: float = 0.0
    estimated_rebalance_cost_bps: float = 0.0
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale_summary: str = ""
    risk_flags: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    valid: bool
    violations: list[str] = Field(default_factory=list)
    sum_weights: float = 0.0
    xs_total: float = 0.0
    cta_total: float = 0.0
    tier0_weight: float = 0.0
    yield_stack_weight: float = 0.0
    max_step_delta: float = 0.0
    max_coin_exposure_pct: float = 0.0
    net_delta_pct: float = 0.0


def _sleeve_by_id(packet: FundStatePacket) -> dict[str, SleeveStateRow]:
    return {s.sleeve_id: s for s in packet.sleeves}


def _find_fixed_weight(weights: Mapping[str, float], by_id: Mapping[str, SleeveStateRow]) -> float:
    return sum(v for k, v in weights.items() if k in by_id and by_id[k].asset_class == "passive_fixed")


def _grew_over(value: float, held: float, cap: float) -> bool:
    """Above ``cap`` and larger than what the book already holds.

    Prices drift a book over a cap on their own. Holding or cutting it is no violation: the executor trims it.
    """
    return value > cap + 1e-6 and value > held * _ROUNDING + 1e-6


def validate_allocation(
    candidate_weights: Mapping[str, float],
    packet: FundStatePacket,
    *,
    check_step_limit: bool = True,
) -> ValidationResult:
    """Validate candidate portfolio weights against all deterministic safety ceilings."""
    by_id = _sleeve_by_id(packet)
    c = packet.constraints
    violations: list[str] = []

    if not candidate_weights:
        return ValidationResult(valid=False, violations=["empty_weights"])

    clean: dict[str, float] = {}
    for sid, raw in candidate_weights.items():
        if sid not in by_id:
            violations.append(f"unknown_sleeve:{sid}")
            continue
        try:
            w = float(raw)
        except (TypeError, ValueError):
            violations.append(f"non_numeric_weight:{sid}")
            continue
        if not math.isfinite(w):
            violations.append(f"non_finite_weight:{sid}")
            continue
        if w < -1e-9:
            violations.append(f"negative_weight:{sid}:{w:.4f}")
        clean[sid] = max(0.0, w)

    total = sum(clean.values())
    if not (0.999 <= total <= 1.001):
        violations.append(f"weights_sum_out_of_bounds:{total:.6f}")

    xs_total = xs_held = 0.0
    cta_total = cta_held = 0.0
    max_step = 0.0
    quarantined = set(c.quarantined_sleeves)
    coin_net: dict[str, float] = {}
    coin_held: dict[str, float] = {}
    net_delta = 0.0
    net_held = 0.0

    for sid, row in by_id.items():
        w = clean.get(sid, 0.0)
        cur_w = row.current_weight
        step = abs(w - cur_w)
        max_step = max(max_step, step)

        if (row.quarantined or sid in quarantined) and w > 1e-6:
            violations.append(f"quarantined_sleeve_nonzero:{sid}:{w:.4f}")
        sleeve_cap = c.max_active_sleeve_weight if row.max_weight is None else min(c.max_active_sleeve_weight, row.max_weight)
        if not row.is_passive and _grew_over(w, cur_w, sleeve_cap):
            violations.append(f"active_sleeve_above_cap:{sid}:{w:.4f}>{sleeve_cap:.4f}")
        elif row.is_passive and row.max_weight is not None and _grew_over(w, cur_w, row.max_weight):
            violations.append(f"sleeve_above_cap:{sid}:{w:.4f}>{row.max_weight:.4f}")
        if row.is_xs_cluster:
            xs_total += w
            xs_held += cur_w
        if row.asset_class == "directional":
            cta_total += w
            cta_held += cur_w
        if w < row.locked_weight / _ROUNDING - 1e-6:
            floor = math.ceil(row.locked_weight * 1e4) / 1e4  # rounded up, so that the repaired answer passes
            violations.append(
                f"lockup_violation:{sid}:{w:.4f}<{row.locked_weight:.4f}:set it to at least {floor:.4f},"
                f" the vault does not pay that part out for {row.lockup_hours_remaining:.0f}h"
            )
        if check_step_limit and step > c.max_step_per_rebal + 1e-6:
            violations.append(f"step_limit_exceeded:{sid}:{step:.4f}>{c.max_step_per_rebal:.4f}")
        if packet.risk_mode == "freeze" and w > cur_w + 1e-6 and not row.is_passive:
            violations.append(f"freeze_mode_risk_increase:{sid}:{w:.4f}>{cur_w:.4f}")
        if packet.risk_mode == "defensive" and w > cur_w + 1e-6 and not row.is_passive:
            violations.append(f"defensive_mode_risk_increase:{sid}:{w:.4f}>{cur_w:.4f}")

        net_delta += w * row.net_delta_frac
        net_held += cur_w * row.net_delta_frac
        for coin, frac in row.coin_exposures.items():
            coin_net[coin] = coin_net.get(coin, 0.0) + w * frac
            coin_held[coin] = coin_held.get(coin, 0.0) + cur_w * frac

    reserve_id = reserve_sleeve_id(packet)
    tier0_w = clean.get(reserve_id, 0.0) if reserve_id is not None else 0.0
    ys_w = _find_fixed_weight(clean, by_id)
    held = {sid: row.current_weight for sid, row in by_id.items()}
    if _grew_over(xs_total, xs_held, c.xs_cap):
        violations.append(f"xs_cap_exceeded:{xs_total:.4f}>{c.xs_cap:.4f}")
    if _grew_over(cta_total, cta_held, c.cta_cap):
        violations.append(f"cta_cap_exceeded:{cta_total:.4f}>{c.cta_cap:.4f}")
    if tier0_w < c.min_tier0_weight - 1e-6 and tier0_w < held.get(reserve_id or "", 0.0) / _ROUNDING - 1e-6:
        violations.append(f"min_tier0_violated:{tier0_w:.4f}<{c.min_tier0_weight:.4f}")
    if _grew_over(ys_w, _find_fixed_weight(held, by_id), c.max_yield_stack_weight):
        violations.append(f"max_yield_stack_exceeded:{ys_w:.4f}>{c.max_yield_stack_weight:.4f}")

    max_coin_exp = max((abs(v) for v in coin_net.values()), default=0.0)
    grown = [abs(v) for coin, v in coin_net.items() if abs(v) > abs(coin_held.get(coin, 0.0)) * _ROUNDING + 1e-6]
    if max(grown, default=0.0) > c.coin_cap + 1e-6:
        violations.append(f"coin_cap_exceeded:{max(grown):.4f}>{c.coin_cap:.4f}")
    if abs(net_delta) > c.net_delta_cap + 1e-6 and abs(net_delta) > abs(net_held) * _ROUNDING + 1e-6:
        violations.append(f"net_delta_cap_exceeded:{abs(net_delta):.4f}>{c.net_delta_cap:.4f}")

    return ValidationResult(
        valid=len(violations) == 0,
        violations=violations,
        sum_weights=round(total, 6),
        xs_total=round(xs_total, 6),
        cta_total=round(cta_total, 6),
        tier0_weight=round(tier0_w, 6),
        yield_stack_weight=round(ys_w, 6),
        max_step_delta=round(max_step, 6),
        max_coin_exposure_pct=round(max_coin_exp * 100.0, 4),
        net_delta_pct=round(net_delta * 100.0, 4),
    )


def hold_weights(packet: FundStatePacket) -> dict[str, float]:
    """Return normalized current weights as the HOLD baseline."""
    raw = {s.sleeve_id: max(0.0, s.current_weight) for s in packet.sleeves}
    total = sum(raw.values())
    if total <= 1e-9:
        reserve = reserve_sleeve_id(packet)
        return {k: (1.0 if k == reserve else 0.0) for k in raw}
    return {k: round(v / total, 6) for k, v in raw.items()}
