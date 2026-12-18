"""The protocol mix a Yield Stack sleeve holds between ticks, and when moving it pays.

Pure math, no config or I/O: the Autopilot passes its excess-APR target mix, the live issuer APRs and
the issuer caps. Without this the stack was re-optimized every hour at zero cost, so its paper APR was
an upper bound no real book could earn after bridges, Pendle PT swaps and mint/redeem fees.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class YieldStackSwitchPolicy:
    """``cost_bps``: one-way cost per protocol leg on its |delta share| of the stack.
    ``payback_days``: move only when the APR uplift repays that cost within this window.
    ``cap_tolerance``: relative slack over an issuer cap before a held mix must be cut back.
    """

    cost_bps: float = 15.0
    payback_days: float = 14.0
    cap_tolerance: float = 0.05


@dataclass(frozen=True, slots=True)
class YieldStackMix:
    """Protocol mix the stack holds this tick and what moving it cost.

    ``fractions`` are shares of the stack sleeve per issuer group; whatever they leave unallocated
    earns Tier-0. ``apr_pct`` is the blended APR of that held mix at the current quotes.
    """

    fractions: dict[str, float]
    apr_pct: float
    target_fractions: dict[str, float]
    target_apr_pct: float
    switch_cost_usd: float
    switched: bool
    reason: str

    def diagnostics(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "switched": self.switched,
            "switch_cost_usd": round(self.switch_cost_usd, 4),
            "held_apr_pct": round(self.apr_pct, 4),
            "target_apr_pct": round(self.target_apr_pct, 4),
            "held_fractions": {p: round(f, 6) for p, f in sorted(self.fractions.items())},
            "target_fractions": {p: round(f, 6) for p, f in sorted(self.target_fractions.items())},
        }


def target_mix(target_apr_pct: float, target_fractions: Mapping[str, float], reason: str) -> YieldStackMix:
    """The legacy behaviour: hold the target itself, at no cost."""
    frac = dict(target_fractions)
    return YieldStackMix(frac, target_apr_pct, dict(frac), target_apr_pct, 0.0, False, reason)


def resolve_held_mix(
    *,
    target_fractions: Mapping[str, float],
    target_apr_pct: float,
    protocol_aprs: Mapping[str, float],
    tier0_apr_pct: float,
    protocol_cap: Callable[[str], float],
    alloc_weight: float,
    alloc_usd: float,
    held_fractions: Mapping[str, float] | None,
    policy: YieldStackSwitchPolicy,
) -> YieldStackMix:
    """Resolve the protocol mix the stack earns on this tick, charging the cost of any switch.

    ``protocol_cap(p)`` is issuer ``p``'s cap as a share of NAV; ``alloc_weight`` is the stack's.
    An empty target (no issuer beats Tier-0) is a real target: the held mix exits to Tier-0 once that pays.
    """
    held = {str(p): float(f) for p, f in (held_fractions or {}).items() if float(f) > 1e-9}
    if not protocol_aprs or alloc_usd <= 0.0:
        # No quotes to price the held mix: keep it for the next tick and accrue the fallback rate.
        frac = held or dict(target_fractions)
        return YieldStackMix(frac, target_apr_pct, dict(target_fractions), target_apr_pct, 0.0, False, "no_quotes")
    if not held:
        # First tick under this policy: the stack is already invested, so adopting the target is free.
        return target_mix(target_apr_pct, target_fractions, "initial")

    protos = set(held) | set(target_fractions)
    turnover = sum(abs(target_fractions.get(p, 0.0) - held.get(p, 0.0)) for p in protos)
    cost = alloc_usd * turnover * max(0.0, policy.cost_bps) / 1e4

    def _switch(reason: str) -> YieldStackMix:
        frac = dict(target_fractions)
        return YieldStackMix(frac, target_apr_pct, dict(frac), target_apr_pct, cost, turnover > 1e-9, reason)

    missing = sorted(p for p in held if p not in protocol_aprs)
    if missing:
        return _switch(f"forced_missing({','.join(missing)})")
    tol = 1.0 + max(0.0, policy.cap_tolerance)
    over_cap = sorted(p for p, f in held.items() if f * alloc_weight > protocol_cap(p) * tol + 1e-9)
    if over_cap:
        return _switch(f"forced_cap({','.join(over_cap)})")

    invested = sum(held.values())
    held_apr = sum(f * float(protocol_aprs[p]) for p, f in held.items()) + max(0.0, 1.0 - invested) * tier0_apr_pct
    uplift_daily_usd = (target_apr_pct - held_apr) / 100.0 * alloc_usd / 365.0
    if turnover > 1e-9 and uplift_daily_usd > 0.0 and uplift_daily_usd * max(0.0, policy.payback_days) >= cost:
        return _switch("switch_payback")
    return YieldStackMix(held, round(held_apr, 4), dict(target_fractions), target_apr_pct, 0.0, False, "held")
