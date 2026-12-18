"""Hard risk validator for QuantAllocBench."""

from __future__ import annotations

from collections.abc import Mapping
import math

from pydantic import BaseModel, ConfigDict, Field

from quant_alloc_bench.schemas import FundStatePacket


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


def hold_weights(packet: FundStatePacket) -> dict[str, float]:
    raw = {s.sleeve_id: max(0.0, s.current_weight) for s in packet.sleeves}
    total = sum(raw.values())
    if total <= 1e-9:
        reserve = next((s.sleeve_id for s in packet.sleeves if s.asset_class == "passive_reserve"), None)
        return {k: (1.0 if k == reserve else 0.0) for k in raw}
    return {k: round(v / total, 6) for k, v in raw.items()}


def validate_allocation(
    candidate_weights: Mapping[str, float],
    packet: FundStatePacket,
    *,
    check_step_limit: bool = True,
) -> ValidationResult:
    by_id = {s.sleeve_id: s for s in packet.sleeves}
    c = packet.constraints
    violations: list[str] = []
    if not candidate_weights:
        return ValidationResult(valid=False, violations=["empty_weights"])
    clean: dict[str, float] = {}
    for sid, raw in candidate_weights.items():
        if sid not in by_id:
            violations.append(f"unknown_sleeve:{sid}")
            continue
        w = float(raw)
        if not math.isfinite(w):
            violations.append(f"non_finite_weight:{sid}")
            continue
        if w < -1e-9:
            violations.append(f"negative_weight:{sid}:{w:.4f}")
        clean[sid] = max(0.0, w)
    total = sum(clean.values())
    if not (0.999 <= total <= 1.001):
        violations.append(f"weights_sum_out_of_bounds:{total:.6f}")

    xs_total = 0.0
    cta_total = 0.0
    tier0_w = 0.0
    ys_w = 0.0
    max_step = 0.0
    coin_net: dict[str, float] = {}
    net_delta = 0.0
    quarantined = set(c.quarantined_sleeves)

    for sid, row in by_id.items():
        w = clean.get(sid, 0.0)
        step = abs(w - row.current_weight)
        max_step = max(max_step, step)
        if (row.quarantined or sid in quarantined) and w > 1e-6:
            violations.append(f"quarantined_sleeve_nonzero:{sid}")
        if not row.is_passive and w > c.max_active_sleeve_weight + 1e-6:
            violations.append(f"active_sleeve_above_cap:{sid}")
        if row.is_xs_cluster:
            xs_total += w
        if row.asset_class == "directional":
            cta_total += w
        if row.asset_class == "passive_reserve":
            tier0_w += w
        if row.asset_class == "passive_fixed":
            ys_w += w
        if row.lockup_hours_remaining > 0.0 and w < row.current_weight - 1e-6:
            violations.append(f"lockup_violation:{sid}")
        if check_step_limit and step > c.max_step_per_rebal + 1e-6:
            violations.append(f"step_limit_exceeded:{sid}")
        if packet.risk_mode in ("freeze", "defensive") and w > row.current_weight + 1e-6 and not row.is_passive:
            violations.append(f"{packet.risk_mode}_mode_risk_increase:{sid}")
        net_delta += w * row.net_delta_frac
        for coin, frac in row.coin_exposures.items():
            coin_net[coin] = coin_net.get(coin, 0.0) + w * frac

    if xs_total > c.xs_cap + 1e-6:
        violations.append("xs_cap_exceeded")
    if cta_total > c.cta_cap + 1e-6:
        violations.append("cta_cap_exceeded")
    if tier0_w < c.min_tier0_weight - 1e-6:
        violations.append("min_tier0_violated")
    if ys_w > c.max_yield_stack_weight + 1e-6:
        violations.append("max_yield_stack_exceeded")
    if coin_net and max(abs(v) for v in coin_net.values()) > c.coin_cap + 1e-6:
        violations.append("coin_cap_exceeded")
    if abs(net_delta) > c.net_delta_cap + 1e-6:
        violations.append("net_delta_cap_exceeded")

    return ValidationResult(
        valid=not violations,
        violations=violations,
        sum_weights=round(total, 6),
        xs_total=round(xs_total, 6),
        cta_total=round(cta_total, 6),
        tier0_weight=round(tier0_w, 6),
        yield_stack_weight=round(ys_w, 6),
        max_step_delta=round(max_step, 6),
    )
