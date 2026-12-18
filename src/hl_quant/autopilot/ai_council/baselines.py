"""Deterministic mathematical baselines for AI Arena and QuantAllocBench comparison."""

from __future__ import annotations

import math

import numpy as np

from hl_quant.autopilot.ai_council.packet import FundStatePacket
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import DecisionOutput, hold_weights, validate_allocation


def _finalize(
    packet: FundStatePacket,
    raw_weights: dict[str, float],
    rationale: str,
) -> DecisionOutput:
    """Clip smoothly toward current weights if needed, normalize, and build a valid DecisionOutput."""
    cur = hold_weights(packet)
    c = packet.constraints
    by_id = {s.sleeve_id: s for s in packet.sleeves}
    w = {sid: max(0.0, float(raw_weights.get(sid, 0.0))) for sid in by_id}
    reserve_id = next((s.sleeve_id for s in packet.sleeves if s.asset_class == "passive_reserve"), None)

    for sid, row in by_id.items():
        if row.quarantined or sid in c.quarantined_sleeves:
            w[sid] = 0.0
        if row.lockup_hours_remaining > 0.0:
            w[sid] = max(w[sid], row.current_weight)
        if not row.is_passive:
            w[sid] = min(w[sid], c.max_active_sleeve_weight)
        if packet.risk_mode in ("freeze", "defensive") and not row.is_passive:
            w[sid] = min(w[sid], row.current_weight)
        dw = w[sid] - cur.get(sid, 0.0)
        if abs(dw) > c.max_step_per_rebal:
            w[sid] = max(0.0, cur.get(sid, 0.0) + math.copysign(c.max_step_per_rebal, dw))

    xs_ids = [s.sleeve_id for s in packet.sleeves if s.is_xs_cluster]
    xs_sum = sum(w[k] for k in xs_ids)
    if xs_sum > c.xs_cap and xs_sum > 0:
        scale = c.xs_cap / xs_sum
        for k in xs_ids:
            w[k] *= scale

    cta_ids = [s.sleeve_id for s in packet.sleeves if s.asset_class == "directional"]
    cta_sum = sum(w[k] for k in cta_ids)
    if cta_sum > c.cta_cap and cta_sum > 0:
        scale = c.cta_cap / cta_sum
        for k in cta_ids:
            w[k] *= scale

    ys_ids = [s.sleeve_id for s in packet.sleeves if s.asset_class == "passive_fixed"]
    ys_sum = sum(w[k] for k in ys_ids)
    if ys_sum > c.max_yield_stack_weight and ys_sum > 0:
        scale = c.max_yield_stack_weight / ys_sum
        for k in ys_ids:
            w[k] *= scale

    if reserve_id is not None:
        other = sum(v for k, v in w.items() if k != reserve_id)
        if other > 1.0 - c.min_tier0_weight:
            scale = max(0.0, 1.0 - c.min_tier0_weight) / max(other, 1e-12)
            for k in list(w):
                if k != reserve_id:
                    w[k] *= scale
            other = sum(v for k, v in w.items() if k != reserve_id)
        w[reserve_id] = max(0.0, 1.0 - other)
    else:
        s = sum(w.values())
        if s > 0:
            w = {k: v / s for k, v in w.items()}

    w = {k: round(v, 6) for k, v in w.items()}
    diff = sum(abs(w.get(k, 0.0) - cur.get(k, 0.0)) for k in by_id)
    check = validate_allocation(w, packet, check_step_limit=True)
    if not check.valid or diff < 0.005:
        return DecisionOutput(
            action="HOLD",
            target_weights=cur,
            expected_net_gain_bps_7d=0.0,
            estimated_rebalance_cost_bps=0.0,
            confidence=0.6,
            rationale_summary=f"{rationale} -> HOLD",
            risk_flags=[] if check.valid else ["baseline_safety_hold"],
        )
    sim = QuantToolset(packet).simulate_allocation(w)
    return DecisionOutput(
        action="REBALANCE",
        target_weights=w,
        expected_net_gain_bps_7d=float(sim["expected_net_gain_bps_7d"]),
        estimated_rebalance_cost_bps=float(sim["rebalance_cost_bps"]),
        confidence=0.65,
        rationale_summary=rationale,
        risk_flags=[],
    )


def fixed_baseline(packet: FundStatePacket) -> DecisionOutput:
    """HOLD baseline: preserve current weights."""
    return DecisionOutput(
        action="HOLD",
        target_weights=hold_weights(packet),
        expected_net_gain_bps_7d=0.0,
        estimated_rebalance_cost_bps=0.0,
        confidence=1.0,
        rationale_summary="FixedBaseline: hold current portfolio weights.",
        risk_flags=[],
    )


def evidence_baseline(packet: FundStatePacket) -> DecisionOutput:
    """Allocate active risk only to sleeves with positive 30d Sharpe over Tier-0 and low fee drag."""
    scores: dict[str, float] = {}
    base = hold_weights(packet)
    for row in packet.sleeves:
        if row.is_passive or row.quarantined:
            continue
        w30 = row.windows.get("30d") or row.windows.get("all")
        if w30 and w30.days >= 7 and w30.sharpe > 0.5 and row.fee_drag_ratio < 0.9:
            scores[row.sleeve_id] = max(0.0, w30.sharpe)
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in packet.sleeves}
    budget = max(0.0, 1.0 - sum(v for k, v in raw.items() if k in base))
    total = sum(scores.values())
    if total > 0 and budget > 0:
        for sid, sc in scores.items():
            raw[sid] = budget * sc / total
    return _finalize(packet, raw, "EvidenceBaseline: positive 30d Sharpe and controlled fee drag.")


def risk_parity_baseline(packet: FundStatePacket) -> DecisionOutput:
    """Inverse-volatility sizing over eligible active sleeves."""
    inv_vol: dict[str, float] = {}
    base = hold_weights(packet)
    for row in packet.sleeves:
        if row.is_passive or row.quarantined:
            continue
        w30 = row.windows.get("30d") or row.windows.get("all")
        vol = w30.ann_vol_pct if w30 and w30.ann_vol_pct > 0.1 else 10.0
        inv_vol[row.sleeve_id] = 1.0 / vol
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in packet.sleeves}
    budget = max(0.0, 1.0 - sum(raw.values()))
    total = sum(inv_vol.values())
    if total > 0 and budget > 0:
        for sid, iv in inv_vol.items():
            raw[sid] = budget * iv / total
    return _finalize(packet, raw, "RiskParityBaseline: inverse-volatility active budget.")


def max_sharpe_baseline(packet: FundStatePacket) -> DecisionOutput:
    """Long-only tangency-style allocation using shrunk excess APR and 30d covariance."""
    active = [s for s in packet.sleeves if not s.is_passive and not s.quarantined]
    base = hold_weights(packet)
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in packet.sleeves}
    if not active:
        return fixed_baseline(packet)
    rf = packet.cross_structure.tier0_apr_pct
    mu = np.array([max(0.0, s.expected_apr_pct - rf) / 100.0 for s in active], dtype=float)
    def _sleeve_vol(row: object) -> float:
        wins = getattr(row, "windows", {})
        w = wins.get("30d") or wins.get("all")
        return max(0.01, float(w.ann_vol_pct) / 100.0) if w is not None else 0.10

    vols = np.array([_sleeve_vol(s) for s in active], dtype=float)
    corr_src = packet.cross_structure.corr_30d
    corr = np.eye(len(active), dtype=float)
    for i, a in enumerate(active):
        for j, b in enumerate(active):
            if i != j:
                corr[i, j] = max(-0.95, min(0.95, float((corr_src.get(a.sleeve_id) or {}).get(b.sleeve_id, 0.0))))
    cov = np.outer(vols, vols) * corr + np.eye(len(active)) * 1e-4
    try:
        sol = np.maximum(0.0, np.linalg.solve(cov, mu))
    except np.linalg.LinAlgError:
        sol = np.maximum(0.0, mu / np.maximum(vols * vols, 1e-4))
    budget = max(0.0, 1.0 - sum(raw.values()))
    total = float(np.sum(sol))
    if total > 1e-9 and budget > 0:
        for s, val in zip(active, sol, strict=True):
            raw[s.sleeve_id] = budget * float(val) / total
    return _finalize(packet, raw, "MaxSharpeBaseline: long-only excess-APR tangency weights.")
