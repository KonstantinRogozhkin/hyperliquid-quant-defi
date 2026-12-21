"""The protocol mix a Yield Stack sleeve holds between ticks, and when moving it pays.

Pure math, no config or I/O: the Autopilot passes its excess-APR target mix, the live instrument
quotes and the issuer caps. Without this the stack was re-optimized every hour at zero cost, so its
paper APR was an upper bound no real book could earn after bridges, Pendle PT swaps and mint/redeem fees.

Each issuer group the stack holds is a *lot* of one instrument. A floating lot accrues its current
quote. A Pendle PT lot is a zero-coupon bond: it is priced ``(1 + y)^-tau`` at the market implied
yield ``y`` and the time to maturity ``tau``, so holding it to maturity earns exactly the yield locked
at entry, a move in the market yield shows as mark-to-market, and an early exit realizes that mark.
At maturity the lot redeems at par into cash (Tier-0) without an exit cost.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import re
from typing import Any

HOURS_PER_YEAR = 8760.0
MS_PER_DAY = 86_400_000
MS_PER_YEAR = 365.0 * MS_PER_DAY
# Venues the fund already holds collateral on: no bridge is needed to enter or leave them.
HOME_CHAINS = frozenset({"", "hyperevm", "hyperliquid", "hypercore"})
_PT_DAYS_RE = re.compile(r",?\s*(\d+(?:\.\d+)?)d\)")
_LOOP_RE = re.compile(r"\bloop\s+(\d+(?:\.\d+)?)x", re.IGNORECASE)


def instrument_leverage(instrument: object) -> float:
    """Collateral held per $1 of the stack's own money, from the ``Loop 2x`` part of an instrument name."""
    m = _LOOP_RE.search(str(instrument or ""))
    return max(1.0, float(m.group(1))) if m else 1.0


def loop_depeg_scenarios(
    fractions: Mapping[str, Any], lots: Mapping[str, Any], stack_usd: float
) -> list[dict[str, Any]]:
    """Loss of the Yield Stack's looped lots when the stable behind the collateral loses its peg.

    A loop holds ``L`` dollars of collateral per dollar of its own money and owes the rest in another
    stable, so a drop ``d`` of the collateral costs ``L * d`` of the lot, at most all of it.
    """
    loops: dict[str, tuple[float, float]] = {}
    for issuer, frac in fractions.items():
        leverage = instrument_leverage((lots.get(issuer) or {}).get("instrument"))
        if leverage > 1.0 and float(frac or 0.0) > 0.0:
            loops[str(issuer)] = (stack_usd * float(frac or 0.0), leverage)
    if not loops:
        return []
    out = []
    for drop in (0.05, 0.10):
        losses = {issuer: usd * min(1.0, leverage * drop) for issuer, (usd, leverage) in loops.items()}
        worst = max(losses, key=lambda issuer: losses[issuer])
        out.append(
            {
                "scenario": f"pt_loop_depeg_neg{round(drop * 100)}",
                "label": f"PT Loop Collateral Depeg (-{round(drop * 100)}%)",
                "portfolio_pnl_usd": round(-sum(losses.values()), 2),
                "loop_equity_usd": round(sum(usd for usd, _ in loops.values()), 2),
                "loop_collateral_usd": round(sum(usd * leverage for usd, leverage in loops.values()), 2),
                "largest_issuer": worst,
                "largest_issuer_pnl_usd": round(-losses[worst], 2),
                "notes": "All looped PT / LIMUSD lots lose the peg together while the borrowed stable holds; "
                "largest_issuer_pnl_usd is the same drop for one issuer only",
            }
        )
    return out


@dataclass(frozen=True, slots=True)
class InstrumentQuote:
    """One allocatable Yield Stack row: the instrument, its issuer group and its current net APR."""

    instrument_id: str
    group: str
    apr_pct: float
    fixed: bool
    chain: str
    days_to_maturity: float | None


def parse_instrument_quote(row: Mapping[str, Any], group: str) -> InstrumentQuote:
    """Read a ``hl_hyperevm_yield_stack`` strategy row as an instrument quote.

    Only a plain Pendle PT (``Fixed (Pendle PT)`` without a perp hedge) is a fixed-rate lot. Its row
    name carries the days to maturity (``Pendle PT-sUSDx (Ethereum, 96d)``); the id drops them so the
    same PT keeps one identity as maturity approaches.
    """
    name = str(row.get("name") or "").strip()
    rate_type = str(row.get("rate_type") or "").strip().lower()
    fixed = rate_type.startswith("fixed (pendle pt") and "perp" not in name.lower()
    days: float | None = None
    instrument_id = name
    if fixed:
        m = _PT_DAYS_RE.search(name)
        if m:
            days = float(m.group(1))
            instrument_id = (name[: m.start()] + ")" + name[m.end():]).replace(" )", ")").replace("()", "").strip()
    try:
        apr = float(row.get("net_deposit_apr_pct") or 0.0)
    except (TypeError, ValueError):
        apr = 0.0
    return InstrumentQuote(
        instrument_id=instrument_id,
        group=group,
        apr_pct=apr,
        fixed=fixed and days is not None,
        chain=str(row.get("chain") or "").strip(),
        days_to_maturity=days,
    )


@dataclass(frozen=True, slots=True)
class YieldStackSwitchPolicy:
    """Costs and thresholds for moving the held mix.

    A protocol leg costs ``floating_cost_bps`` (mint/redeem), plus ``cross_chain_cost_bps`` off the
    fund's home chains (bridge), plus ``pt_cost_bps`` for a Pendle PT (AMM swap). ``cost_bps`` prices a
    leg whose instrument is unknown. ``payback_days``: move only when the APR uplift repays the cost
    within this window. ``cap_tolerance``: relative slack over an issuer cap before a held mix is cut back.
    """

    cost_bps: float = 15.0
    payback_days: float = 14.0
    cap_tolerance: float = 0.05
    floating_cost_bps: float = 5.0
    cross_chain_cost_bps: float = 10.0
    pt_cost_bps: float = 10.0

    def leg_cost_bps(self, lot: Mapping[str, Any] | None) -> float:
        if not lot or not str(lot.get("instrument") or ""):
            return max(0.0, self.cost_bps)
        bps = self.floating_cost_bps
        if str(lot.get("chain") or "").strip().lower() not in HOME_CHAINS:
            bps += self.cross_chain_cost_bps
        if bool(lot.get("fixed")):
            bps += self.pt_cost_bps
        return max(0.0, bps)


@dataclass(frozen=True, slots=True)
class YieldStackMix:
    """Protocol mix the stack holds after this tick, what it earned over the tick and what moving it cost.

    ``fractions`` are shares of the stack sleeve per issuer group; whatever they leave unallocated
    earns Tier-0. ``lots`` describe the instrument behind each group. ``apr_pct`` is the forward APR of
    the held mix at the current quotes. ``period_return`` is the sleeve's return over the tick before
    any switch cost, including PT mark-to-market.
    """

    fractions: dict[str, float]
    apr_pct: float
    target_fractions: dict[str, float]
    target_apr_pct: float
    switch_cost_usd: float
    switched: bool
    reason: str
    lots: dict[str, dict[str, Any]]
    period_return: float
    matured: tuple[str, ...] = ()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "switched": self.switched,
            "switch_cost_usd": round(self.switch_cost_usd, 4),
            "held_apr_pct": round(self.apr_pct, 4),
            "target_apr_pct": round(self.target_apr_pct, 4),
            "period_return_pct": round(self.period_return * 100.0, 6),
            "held_fractions": {p: round(f, 6) for p, f in sorted(self.fractions.items())},
            "target_fractions": {p: round(f, 6) for p, f in sorted(self.target_fractions.items())},
            "lots": {p: dict(lot) for p, lot in sorted(self.lots.items())},
            "matured": list(self.matured),
        }


def pt_price(yield_pct: float, years: float) -> float:
    """Price per unit of face of a zero-coupon PT at an annual implied yield."""
    if years <= 0.0:
        return 1.0
    return (1.0 + max(-0.99, yield_pct / 100.0)) ** (-years)


def _best_quote(quotes: Mapping[str, InstrumentQuote], group: str) -> InstrumentQuote | None:
    cands = [q for q in quotes.values() if q.group == group]
    return min(cands, key=lambda q: (-q.apr_pct, q.instrument_id)) if cands else None


def _new_lot(group: str, quotes: Mapping[str, InstrumentQuote], fallback_apr: float, now_ms: int) -> dict[str, Any]:
    """A lot entered at ``now_ms`` in the group's best quoted instrument."""
    q = _best_quote(quotes, group)
    if q is None:
        return {"instrument": "", "fixed": False, "chain": "", "maturity_ms": None,
                "entry_apr_pct": round(fallback_apr, 4), "mark_apr_pct": round(fallback_apr, 4)}
    maturity = int(now_ms + q.days_to_maturity * MS_PER_DAY) if q.fixed and q.days_to_maturity else None
    return {"instrument": q.instrument_id, "fixed": bool(maturity), "chain": q.chain, "maturity_ms": maturity,
            "entry_apr_pct": round(q.apr_pct, 4), "mark_apr_pct": round(q.apr_pct, 4)}


def target_mix(
    target_apr_pct: float,
    target_fractions: Mapping[str, float],
    reason: str,
    *,
    accrual_hours: float = 0.0,
    lots: Mapping[str, Mapping[str, Any]] | None = None,
) -> YieldStackMix:
    """The legacy behaviour: hold the target itself, at no cost, accruing the target APR."""
    frac = dict(target_fractions)
    ret = target_apr_pct / 100.0 / HOURS_PER_YEAR * max(0.0, accrual_hours)
    return YieldStackMix(
        frac, target_apr_pct, dict(frac), target_apr_pct, 0.0, False, reason,
        {p: dict(v) for p, v in (lots or {}).items()}, ret,
    )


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
    quotes: Mapping[str, InstrumentQuote] | None = None,
    held_lots: Mapping[str, Mapping[str, Any]] | None = None,
    now_ms: int = 0,
    prev_ms: int = 0,
    accrual_hours: float = 0.0,
) -> YieldStackMix:
    """Accrue the held mix over the tick, then decide whether to move it to the target.

    ``protocol_cap(p)`` is issuer ``p``'s cap as a share of NAV; ``alloc_weight`` is the stack's.
    An empty target (no issuer beats Tier-0) is a real target: the held mix exits to Tier-0 once that pays.
    """
    q_map: Mapping[str, InstrumentQuote] = quotes or {}
    hours = max(0.0, accrual_hours)
    held = {str(p): float(f) for p, f in (held_fractions or {}).items() if float(f) > 1e-9}
    target_lots = {p: _new_lot(p, q_map, protocol_aprs.get(p, target_apr_pct), now_ms) for p in target_fractions}
    if not protocol_aprs or alloc_usd <= 0.0:
        # No quotes to price the held mix: keep it for the next tick and accrue the fallback rate.
        frac = held or dict(target_fractions)
        lots = {p: dict(v) for p, v in (held_lots or {}).items() if p in frac} if held else target_lots
        ret = target_apr_pct / 100.0 / HOURS_PER_YEAR * hours
        return YieldStackMix(frac, target_apr_pct, dict(target_fractions), target_apr_pct, 0.0, False, "no_quotes", lots, ret)
    if not held:
        # First tick under this policy: the stack is already invested, so adopting the target is free.
        return target_mix(target_apr_pct, target_fractions, "initial", accrual_hours=hours, lots=target_lots)

    # 1. Accrue each held lot over the tick. A held group without a lot (state from before lots) is
    #    adopted at its best quote now, like a first tick.
    lots: dict[str, dict[str, Any]] = {}
    rets: dict[str, float] = {}
    for p in held:
        lot = dict(held_lots[p]) if held_lots and isinstance(held_lots.get(p), Mapping) else _new_lot(
            p, q_map, protocol_aprs.get(p, tier0_apr_pct), prev_ms or now_ms
        )
        inst = str(lot.get("instrument") or "")
        mark_prev = float(lot.get("mark_apr_pct") or 0.0)
        if inst and inst in q_map:
            mark_now = q_map[inst].apr_pct
        elif not inst and p in protocol_aprs:
            mark_now = float(protocol_aprs[p])
        else:
            mark_now = mark_prev  # quote gone: hold the last mark
        maturity = lot.get("maturity_ms")
        if lot.get("fixed") and maturity:
            tau_prev = (int(maturity) - (prev_ms or now_ms)) / MS_PER_YEAR
            tau_now = (int(maturity) - now_ms) / MS_PER_YEAR
            rets[p] = pt_price(mark_now, tau_now) / pt_price(mark_prev, tau_prev) - 1.0
        else:
            rets[p] = mark_now / 100.0 / HOURS_PER_YEAR * hours
        lot["mark_apr_pct"] = round(mark_now, 4)
        lots[p] = lot
    invested = sum(held.values())
    cash_ret = tier0_apr_pct / 100.0 / HOURS_PER_YEAR * hours
    period_ret = sum(held[p] * rets[p] for p in held) + max(0.0, 1.0 - invested) * cash_ret

    # 2. Weights drift with the lots' returns; matured PTs redeem at par into cash at no cost.
    grow = 1.0 + period_ret
    drifted = {p: held[p] * (1.0 + rets[p]) / grow for p in held} if grow > 0.0 else dict(held)
    matured = tuple(sorted(
        p for p, lot in lots.items() if lot.get("fixed") and lot.get("maturity_ms") and int(lot["maturity_ms"]) <= now_ms
    ))
    for p in matured:
        drifted.pop(p, None)
        lots.pop(p, None)
    held_apr = sum(f * float(lots[p]["mark_apr_pct"]) for p, f in drifted.items()) + max(
        0.0, 1.0 - sum(drifted.values())
    ) * tier0_apr_pct

    # 3. Price the move to the target: each leg at its own instrument's cost; changing the instrument
    #    inside a group exits the whole held lot and enters the whole target lot.
    cost_frac = 0.0
    for p in set(drifted) | set(target_fractions):
        h_f, t_f = drifted.get(p, 0.0), target_fractions.get(p, 0.0)
        h_lot, t_lot = lots.get(p), target_lots.get(p)
        same = bool(h_lot and t_lot and h_lot.get("instrument") == t_lot.get("instrument"))
        if same or not h_lot or not t_lot:
            leg_lot = (t_lot if t_f > h_f else h_lot) or t_lot or h_lot
            cost_frac += abs(t_f - h_f) * policy.leg_cost_bps(leg_lot)
        else:
            cost_frac += h_f * policy.leg_cost_bps(h_lot) + t_f * policy.leg_cost_bps(t_lot)
    cost = alloc_usd * cost_frac / 1e4
    changes = cost_frac > 1e-12

    def _switch(reason: str) -> YieldStackMix:
        # Keep a held lot (its locked rate and maturity) where the target holds the same instrument.
        new_lots = {
            p: (lots[p] if p in lots and lots[p].get("instrument") == t.get("instrument") else t)
            for p, t in target_lots.items()
        }
        return YieldStackMix(dict(target_fractions), target_apr_pct, dict(target_fractions), target_apr_pct,
                             cost, changes, reason, new_lots, period_ret, matured)

    missing = sorted(p for p in drifted if p not in protocol_aprs)
    if missing:
        return _switch(f"forced_missing({','.join(missing)})")
    tol = 1.0 + max(0.0, policy.cap_tolerance)
    over_cap = sorted(p for p, f in drifted.items() if f * alloc_weight > protocol_cap(p) * tol + 1e-9)
    if over_cap:
        return _switch(f"forced_cap({','.join(over_cap)})")
    uplift_daily_usd = (target_apr_pct - held_apr) / 100.0 * alloc_usd / 365.0
    if changes and uplift_daily_usd > 0.0 and uplift_daily_usd * max(0.0, policy.payback_days) >= cost:
        return _switch("switch_payback")
    return YieldStackMix(drifted, round(held_apr, 4), dict(target_fractions), target_apr_pct, 0.0, False,
                         "matured" if matured else "held", lots, period_ret, matured)
