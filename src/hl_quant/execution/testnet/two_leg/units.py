"""Which entry orders form the two legs of a unit."""

from __future__ import annotations

from hl_quant.execution.alo_submit import _submit_alo_orders
from hl_quant.execution.testnet.two_leg.context import TwoLegRun
from hl_quant.risk.violations import PlannedOrder


def _leg_liq_score(run: TwoLegRun, orders: list[PlannedOrder]) -> tuple[float, float]:
    liqs = [float(run.order_liquidity_key(o)[1]) for o in orders]
    return (min(liqs) if liqs else float("inf"), sum(liqs))


def build_units(
    run: TwoLegRun, entry_orders: list[PlannedOrder]
) -> list[tuple[list[PlannedOrder], list[PlannedOrder], str]]:
    """``(first leg, second leg, label)`` per unit; one-sided leftovers are sent at once."""
    foreign = run.foreign
    # Build atomic two-leg units from disjoint pair_groups first, then group remaining two-sided entries.
    units: list[tuple[list[PlannedOrder], list[PlannedOrder], str]] = []
    consumed_indices: set[int] = set()
    if run.pair_groups:
        coin_pair_freq: dict[str, int] = {}
        valid_pws: list[dict[str, float]] = []
        for pw in run.pair_groups:
            if not isinstance(pw, dict):
                continue
            pw_coins = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if len(pw_coins) >= 2:
                valid_pws.append(pw)
                for c in pw_coins:
                    coin_pair_freq[c] = coin_pair_freq.get(c, 0) + 1
        for pw in valid_pws:
            pw_coins = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if any(coin_pair_freq.get(c, 0) > 1 for c in pw_coins):
                continue
            pw_idxs = [i for i, o in enumerate(entry_orders) if i not in consumed_indices and o.coin in pw_coins]
            if not pw_idxs:
                continue
            pw_buys = [i for i in pw_idxs if entry_orders[i].side == "buy"]
            pw_sells = [i for i in pw_idxs if entry_orders[i].side == "sell"]
            if not (pw_buys and pw_sells):
                continue
            buy_ords = [entry_orders[i] for i in pw_buys]
            sell_ords = [entry_orders[i] for i in pw_sells]
            if _leg_liq_score(run, buy_ords) <= _leg_liq_score(run, sell_ords):
                units.append((buy_ords, sell_ords, "/".join(sorted(pw_coins))))
            else:
                units.append((sell_ords, buy_ords, "/".join(sorted(pw_coins))))
            consumed_indices.update(pw_idxs)

    rem_entries = [o for i, o in enumerate(entry_orders) if i not in consumed_indices]
    rem_buys = [o for o in rem_entries if o.side == "buy"]
    rem_sells = [o for o in rem_entries if o.side == "sell"]
    if rem_buys and rem_sells:
        if _leg_liq_score(run, rem_buys) <= _leg_liq_score(run, rem_sells):
            units.append((rem_buys, rem_sells, "basket"))
        else:
            units.append((rem_sells, rem_buys, "basket"))
        rem_entries = []
    elif rem_entries:
        # Unpaired single-sided remaining entries (already delta-guarded by EXEC-10): submit directly.
        rem_resps = _submit_alo_orders(run.adapter, rem_entries, meta=run.meta, limits=run.limits)
        run.submitted.extend(rem_entries)
        run.placed.extend(rem_resps)
    return units
