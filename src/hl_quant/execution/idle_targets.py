"""Why a coin with a target got no order in a rebalance cycle: an empty cycle must explain itself in the audit log."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from hl_quant.risk.violations import AccountSnapshot, effective_perp_equity_usd


def idle_target_reasons(
    targets: Mapping[str, float],
    account: AccountSnapshot,
    bbo: Mapping[str, tuple[float, float, int]],
    *,
    sent_coins: Collection[str],
    foreign: Collection[str],
    min_order_usd: float,
    gates: Mapping[str, Collection[str]],
    halted_by: str = "",
) -> dict[str, str]:
    """``{coin: reason}``. ``gates`` name the coins each filter refused, ``halted_by`` a stop of every entry."""
    equity = max(0.0, effective_perp_equity_usd(account))
    out: dict[str, str] = {}
    for coin, weight in sorted(targets.items()):
        if abs(weight) <= 1e-9 or coin in sent_coins or coin in foreign:
            continue
        if coin not in bbo:
            out[coin] = "no_quote"
            continue
        mid = 0.5 * (bbo[coin][0] + bbo[coin][1])
        missing_usd = abs(equity * weight - float(account.positions_sz.get(coin, 0.0) or 0.0) * mid)
        refused = [gate for gate, coins in gates.items() if coin in coins]
        if missing_usd < min_order_usd:
            out[coin] = f"below_min_order:${missing_usd:.2f}"
        elif refused:
            out[coin] = "blocked:" + ",".join(refused)
        else:
            # Neither a filter of the coin nor its size: the other leg was refused, or the first one did not fill.
            out[coin] = halted_by or "other_leg"
    return out
