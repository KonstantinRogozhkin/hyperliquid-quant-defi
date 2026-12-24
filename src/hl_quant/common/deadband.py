"""Rebalance deadband that keeps a dollar-neutral book neutral."""

from __future__ import annotations

from collections.abc import Mapping


def legs_held_by_deadband(
    current: Mapping[str, float],
    targets: Mapping[str, float],
    *,
    deadband: float,
    max_net: float,
) -> set[str]:
    """Return the open legs a rebalance may leave alone.

    A leg stays when it has a target and drifted less than ``deadband`` from it. The drifts add up, so the ones that
    push the book's net weight beyond ``max_net`` are released (largest first) and trade to target after all.
    Weights are fractions of NAV; ``targets`` are expected to net to about zero.
    """
    gaps = {
        coin: targets[coin] - weight
        for coin, weight in current.items()
        if abs(targets.get(coin, 0.0)) >= 1e-6 and abs(targets[coin] - weight) < deadband
    }
    net = sum(targets.values()) - sum(gaps.values())
    while abs(net) > max_net:
        offsetting = [c for c, gap in gaps.items() if gap * net < 0.0]
        if not offsetting:
            break
        net += gaps.pop(max(offsetting, key=lambda c: abs(gaps[c])))
    return set(gaps)
