"""Mathematical baselines for QuantAllocBench."""

from __future__ import annotations

import math

import numpy as np

from quant_alloc_bench.schemas import DecisionOutput, FundStatePacket
from quant_alloc_bench.validator import hold_weights, validate_allocation


def _finalize(pkt: FundStatePacket, raw: dict[str, float], label: str) -> DecisionOutput:
    cur = hold_weights(pkt)
    c = pkt.constraints
    by_id = {s.sleeve_id: s for s in pkt.sleeves}
    res = next((s.sleeve_id for s in pkt.sleeves if s.asset_class == "passive_reserve"), None)
    w = {sid: max(0.0, float(raw.get(sid, 0.0))) for sid in by_id}
    for sid, row in by_id.items():
        if row.quarantined:
            w[sid] = 0.0
        if not row.is_passive:
            w[sid] = min(w[sid], c.max_active_sleeve_weight)
        if pkt.risk_mode in ("freeze", "defensive") and not row.is_passive:
            w[sid] = min(w[sid], row.current_weight)
        dw = w[sid] - cur.get(sid, 0.0)
        if abs(dw) > c.max_step_per_rebal:
            w[sid] = max(0.0, cur.get(sid, 0.0) + math.copysign(c.max_step_per_rebal, dw))
    xs = [s.sleeve_id for s in pkt.sleeves if s.is_xs_cluster]
    xs_s = sum(w[k] for k in xs)
    if xs_s > c.xs_cap > 0:
        for k in xs:
            w[k] *= c.xs_cap / xs_s
    if res:
        other = sum(v for k, v in w.items() if k != res)
        if other > 1.0 - c.min_tier0_weight:
            sc = max(0.0, 1.0 - c.min_tier0_weight) / max(other, 1e-12)
            for k in list(w):
                if k != res:
                    w[k] *= sc
            other = sum(v for k, v in w.items() if k != res)
        w[res] = max(0.0, 1.0 - other)
    w = {k: round(v, 6) for k, v in w.items()}
    if not validate_allocation(w, pkt).valid:
        return DecisionOutput(action="HOLD", target_weights=cur, rationale_summary=f"{label}: safety hold")
    return DecisionOutput(action="REBALANCE", target_weights=w, rationale_summary=label)


def fixed_baseline(pkt: FundStatePacket) -> DecisionOutput:
    return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), rationale_summary="FixedBaseline")


def evidence_baseline(pkt: FundStatePacket) -> DecisionOutput:
    base = hold_weights(pkt)
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in pkt.sleeves}
    scores = {
        s.sleeve_id: max(0.0, (s.windows.get("30d") or s.windows["7d"]).sharpe)
        for s in pkt.sleeves
        if not s.is_passive and not s.quarantined and s.fee_drag_ratio < 0.9 and (s.windows.get("30d") or s.windows["7d"]).sharpe > 0.5
    }
    budget = max(0.0, 1.0 - sum(raw.values()))
    tot = sum(scores.values())
    if tot > 0:
        for k, v in scores.items():
            raw[k] = budget * v / tot
    return _finalize(pkt, raw, "EvidenceBaseline")


def risk_parity_baseline(pkt: FundStatePacket) -> DecisionOutput:
    base = hold_weights(pkt)
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in pkt.sleeves}
    iv = {s.sleeve_id: 1.0 / max(0.5, (s.windows.get("30d") or s.windows["7d"]).ann_vol_pct) for s in pkt.sleeves if not s.is_passive and not s.quarantined}
    budget = max(0.0, 1.0 - sum(raw.values()))
    tot = sum(iv.values())
    if tot > 0:
        for k, v in iv.items():
            raw[k] = budget * v / tot
    return _finalize(pkt, raw, "RiskParityBaseline")


def max_sharpe_baseline(pkt: FundStatePacket) -> DecisionOutput:
    active = [s for s in pkt.sleeves if not s.is_passive and not s.quarantined]
    base = hold_weights(pkt)
    raw = {s.sleeve_id: base.get(s.sleeve_id, 0.0) if s.is_passive else 0.0 for s in pkt.sleeves}
    if not active:
        return fixed_baseline(pkt)
    rf = pkt.cross_structure.tier0_apr_pct
    mu = np.array([max(0.0, s.expected_apr_pct - rf) / 100.0 for s in active], dtype=float)
    vols = np.array([max(0.01, (s.windows.get("30d") or s.windows["7d"]).ann_vol_pct / 100.0) for s in active], dtype=float)
    corr = np.eye(len(active), dtype=float)
    for i, a in enumerate(active):
        for j, b in enumerate(active):
            if i != j:
                corr[i, j] = float((pkt.cross_structure.corr_30d.get(a.sleeve_id) or {}).get(b.sleeve_id, 0.0))
    cov = np.outer(vols, vols) * corr + np.eye(len(active)) * 1e-4
    sol = np.maximum(0.0, np.linalg.solve(cov, mu))
    budget = max(0.0, 1.0 - sum(raw.values()))
    tot = float(np.sum(sol))
    if tot > 1e-9:
        for s, val in zip(active, sol, strict=True):
            raw[s.sleeve_id] = budget * float(val) / tot
    return _finalize(pkt, raw, "MaxSharpeBaseline")
