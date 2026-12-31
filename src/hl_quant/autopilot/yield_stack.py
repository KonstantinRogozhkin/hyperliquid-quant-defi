"""HyperEVM yield-stack qualifying protocols, effective cap and blended APR.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from typing import Any

from hl_quant.common.num import as_float
from hl_quant.autopilot.config import AutopilotConfig


def _yield_stack_qualifying_protocols(cfg: AutopilotConfig, t0_info: dict[str, Any]) -> list[tuple[str, float]]:
    """Return distinct Yield Stack protocols beating ``max(yield_stack_min_apr_pct, tier0_apr)``."""
    proto_aprs = t0_info.get("yield_stack_protocol_aprs")
    if not isinstance(proto_aprs, dict) or not proto_aprs:
        return []
    t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    min_apr = max(float(cfg.yield_stack_min_apr_pct), t0_apr)
    qual = [
        (str(proto), as_float(apr_v, 0.0))
        for proto, apr_v in proto_aprs.items()
        if str(proto).strip() and as_float(apr_v, 0.0) > min_apr
    ]
    qual.sort(key=lambda kv: (-kv[1], kv[0]))
    return qual


# Credit-backed issuers hold less than the general single-protocol cap.
_CREDIT_PROTOCOL_CAP = {"usdai": 0.05}


def _protocol_cap(proto: str, single_cap: float) -> float:
    return min(single_cap, _CREDIT_PROTOCOL_CAP.get(proto, single_cap))


def _effective_yield_stack_cap(cfg: AutopilotConfig, t0_info: dict[str, Any], *, buying: bool = True) -> float:
    """Resolve effective Yield Stack weight cap honoring single-protocol issuer limits.

    Retains the single-protocol cap unless distinct qualifying protocols (each beating Tier-0
    and ``yield_stack_min_apr_pct``) have explicit per-protocol APRs so issuer-capped blended
    allocations and returns can be modeled accurately.

    What may be bought does not decide what is sold. A lot that need not be sold
    (``yield_stack_held_weights`` of ``portfolio.yield_stack_feed.with_held_lots``) keeps its place, up to its
    issuer's cap, when that issuer is not on offer. ``buying=False``: nothing is worth buying at all, so only
    those lots count. Leaving them for Tier-0 has to pay, and ``resolve_held_mix`` decides when it does.
    """
    base_cap = max(0.0, float(cfg.max_yield_stack_weight))
    single_cap = max(0.0, float(cfg.max_single_protocol_yield_stack_weight))
    if buying and single_cap >= base_cap:
        return base_cap
    qual_protos = _yield_stack_qualifying_protocols(cfg, t0_info) if buying else []
    offered = {proto for proto, _ in qual_protos}
    held = sum(
        min(as_float(weight), _protocol_cap(proto, single_cap))
        for proto, weight in (t0_info.get("yield_stack_held_weights") or {}).items()
        if proto not in offered
    )
    if not qual_protos:
        return min(base_cap, max(single_cap if buying else 0.0, held))
    # Capacity is what the allocator can place. Counting usdai at the full single cap left 5% NAV
    # labelled as stack but booked at the Tier-0 rate.
    return min(base_cap, sum(_protocol_cap(proto, single_cap) for proto in offered) + held)


def _compute_yield_stack_blended_apr(
    cfg: AutopilotConfig,
    t0_info: dict[str, Any],
    alloc_weight: float,
) -> tuple[float, dict[str, float]]:
    """Compute issuer-capped excess-APR-weighted Yield Stack weights and blended APR (%).

    Allocates strictly to protocols beating ``max(yield_stack_min_apr_pct, tier0_apr)`` using
    iterative excess-APR weighting capped at ``max_single_protocol_yield_stack_weight`` (and
    ``<= 0.05`` for credit-backed buckets like ``usdai``), preventing 100% single-protocol
    concentration even when total Yield Stack weight is partially ramped.
    """
    fallback_apr = as_float(t0_info.get("yield_stack_apr_pct"), 0.0)
    proto_aprs = t0_info.get("yield_stack_protocol_aprs")
    w_tot = max(0.0, float(alloc_weight))
    if not isinstance(proto_aprs, dict) or not proto_aprs or w_tot <= 1e-9:
        return round(fallback_apr, 4), {}
    single_cap = max(0.0, min(float(cfg.max_yield_stack_weight), float(cfg.max_single_protocol_yield_stack_weight)))
    if single_cap <= 1e-9:
        return 0.0, {}
    t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    qual = _yield_stack_qualifying_protocols(cfg, t0_info)
    if not qual:
        return round(t0_apr, 4), {}
    caps: dict[str, float] = {
        proto: _protocol_cap(proto, single_cap)
        for proto, _ in qual
    }
    scores: dict[str, float] = {proto: max(0.25, apr_v - t0_apr) for proto, apr_v in qual}
    apr_map: dict[str, float] = dict(qual)
    allocs: dict[str, float] = {proto: 0.0 for proto, _ in qual}
    rem = w_tot
    for _ in range(len(qual) + 1):
        if rem <= 1e-9:
            break
        open_protos = [p for p, _ in qual if caps[p] - allocs[p] > 1e-9]
        if not open_protos:
            break
        tot_score = sum(scores[p] for p in open_protos)
        if tot_score <= 1e-9:
            break
        distributed = 0.0
        for p in open_protos:
            room_p = caps[p] - allocs[p]
            add_p = min(room_p, rem * (scores[p] / tot_score))
            if add_p > 1e-12:
                allocs[p] += add_p
                distributed += add_p
        if distributed <= 1e-12:
            break
        rem = max(0.0, rem - distributed)
    proto_weights = {p: round(w_p, 6) for p, w_p in allocs.items() if w_p > 1e-9}
    weighted_sum = sum(allocs[p] * apr_map[p] for p in allocs)
    if rem > 1e-9:
        weighted_sum += rem * t0_apr
    return round(weighted_sum / w_tot, 4), proto_weights

