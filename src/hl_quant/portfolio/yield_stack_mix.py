"""The protocol mix a Yield Stack sleeve holds between ticks, and when moving it pays.

Pure math, no config or I/O: the Autopilot passes its excess-APR target mix, the live instrument
quotes and the issuer caps. Without this the stack was re-optimized every hour at zero cost, so its
paper APR was an upper bound no real book could earn after bridges, Pendle PT swaps and mint/redeem fees.

Each issuer group the stack holds is a *lot* of one instrument. A floating lot accrues its current
quote. A Pendle PT lot is a zero-coupon bond: it is priced ``(1 + y)^-tau`` at the market implied
yield ``y`` and the time to maturity ``tau``, so holding it to maturity earns exactly the yield locked
at entry, a move in the market yield shows as mark-to-market, and an early exit realizes that mark.
At maturity the lot redeems at par into cash (Tier-0) without an exit cost.

A PT loop lot is ``L`` units of that PT against ``L - 1`` units of floating debt. It is marked from its two
parts, the PT's own yield and the borrow rate, never from the net loop APR: a dearer borrow is a cost, not a
bond gain. The parts stay quoted when the loop itself is blocked, re-levered or too short to open anew.

Entry filters (implied yield, pool liquidity, days to maturity) decide what may be bought, never what a held lot
is worth: a held PT is marked at any live quote of its own series (``PtMark``). A lot nobody quotes for now is put
back at its last mark before it gets here (``portfolio.yield_stack_feed``).

All of that is in the issuer's stablecoin. A lot's dollar value also carries that coin's price (``asset_px`` of the
lot, absent at par), and an issuer whose coin broke is sold whole at its sale quote (``portfolio.issuer_peg``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
import math
import re
from typing import Any, NamedTuple

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import opt_finite_float
from hl_quant.portfolio.issuer_peg import IssuerPegs, peg_factor
from hl_quant.portfolio.pt_loop import PT_LOOP_FRICTION_PCT

HOURS_PER_YEAR = 8760.0
MS_PER_DAY = 86_400_000
MS_PER_YEAR = 365.0 * MS_PER_DAY
# Venues the fund already holds collateral on: no bridge is needed to enter or leave them.
HOME_CHAINS = frozenset({"", "hyperevm", "hyperliquid", "hypercore"})
_PT_DAYS_RE = re.compile(r",?\s*(\d+(?:\.\d+)?)d\)")
_PT_LOOP_RE = re.compile(r"\s+Loop\s+(\d+(?:\.\d+)?)x")
_ANY_LOOP_RE = re.compile(r"\bloop\s+(\d+(?:\.\d+)?)x", re.IGNORECASE)
# A lot's maturity comes from whole days in the row name; two series of one PT are at least a week apart.
PT_SERIES_TOLERANCE_MS = 3 * MS_PER_DAY
# A dearer quote is an empty pool or a broken route (PT-sUSDe on Monad: 44% on $10k in a $15M pool). It closes a
# series to new money, but nobody would sell a held lot at it.
MAX_EXIT_SWAP_BPS = 1_000.0


def instrument_leverage(instrument: object) -> float:
    """Collateral held per $1 of equity, parsed from ``Loop 2x`` / ``Loop 2.5x`` in any instrument name."""
    m = _ANY_LOOP_RE.search(str(instrument or ""))
    return max(1.0, float(m.group(1))) if m else 1.0


@dataclass(frozen=True, slots=True)
class InstrumentQuote:
    """One Yield Stack row: the instrument, its issuer group and its current net APR.

    ``borrow_apr_pct`` is the loan rate behind a PT loop. ``tradable`` is False for a row closed to new money (a
    blocked loop, a rate at or below zero): it still marks a held lot, but no new lot is opened in it.
    ``mean_apr_pct`` is what a row that follows the last hour of HYPE funding earns at the 30-day mean of it.
    """

    instrument_id: str
    group: str
    apr_pct: float
    fixed: bool
    chain: str
    days_to_maturity: float | None
    borrow_apr_pct: float | None = None
    tradable: bool = True
    unverified_borrow: bool = False
    mean_apr_pct: float | None = None


@dataclass(frozen=True, slots=True)
class PtMark:
    """Live net yield of one PT series, quoted whether or not the series may be bought.

    ``pt`` is the token (``chain id-address``) and ``swap_bps`` its measured one-way cost (``portfolio.pt_series``).
    """

    instrument_id: str
    apr_pct: float
    maturity_ms: int
    pt: str = ""
    swap_bps: float | None = None


def split_pt_loop(instrument_id: str) -> tuple[str, float]:
    """``(plain PT id, leverage)`` of an instrument id; leverage 1.0 when it is not a PT loop."""
    m = _PT_LOOP_RE.search(instrument_id) if instrument_id.startswith("Pendle PT-") else None
    if m is None:
        return instrument_id, 1.0
    return instrument_id[: m.start()] + instrument_id[m.end():], max(1.0, float(m.group(1)))


def pt_loop_apr_pct(pt_yield_pct: float, borrow_apr_pct: float, leverage: float) -> float:
    """Net APR of a PT loop on its own capital."""
    return leverage * pt_yield_pct - (leverage - 1.0) * borrow_apr_pct - PT_LOOP_FRICTION_PCT


def undated_instrument(name: str) -> tuple[str, float | None]:
    """``(id, days)`` of a row name: the id drops the days to maturity, which change every day."""
    m = _PT_DAYS_RE.search(name)
    if m is None:
        return name, None
    bare = (name[: m.start()] + ")" + name[m.end():]).replace(" )", ")").replace("()", "")
    return " ".join(bare.split()), float(m.group(1))


def parse_instrument_quote(row: Mapping[str, Any], group: str) -> InstrumentQuote:
    """Read a ``hl_hyperevm_yield_stack`` strategy row as an instrument quote.

    Only a plain Pendle PT (``Fixed (Pendle PT)`` without a perp hedge) is a fixed-rate lot. Row names
    carry the days to maturity (``Pendle PT-sUSDx (Ethereum, 96d)``); the id drops them so the same
    instrument keeps one identity as maturity approaches.
    """
    name = str(row.get("name") or "").strip()
    rate_type = str(row.get("rate_type") or "").strip().lower()
    blocked = row.get("allocatable") is False or rate_type.startswith("blocked")
    is_loop = instrument_leverage(name) > 1.0
    is_pt_loop = split_pt_loop(name)[1] > 1.0
    fixed = (rate_type.startswith("fixed (pendle pt") or (blocked and is_pt_loop)) and "perp" not in name.lower()
    instrument_id, days = undated_instrument(name)
    try:
        apr = float(row.get("net_deposit_apr_pct") or 0.0)
    except (TypeError, ValueError):
        apr = 0.0
    try:
        borrow = float(row.get("borrow_apr_pct") or 0.0) if is_loop else 0.0
    except (TypeError, ValueError):
        borrow = 0.0
    return InstrumentQuote(
        instrument_id=instrument_id,
        group=group,
        apr_pct=apr,
        fixed=fixed and days is not None,
        chain=str(row.get("chain") or "").strip(),
        days_to_maturity=days if fixed else None,
        borrow_apr_pct=borrow if borrow > 0.0 else None,
        tradable=not blocked,
        unverified_borrow="unverified" in rate_type,
        mean_apr_pct=opt_finite_float(row.get("mean_apr_pct")),
    )


def mark_only_quotes(rows: Iterable[Any]) -> list[InstrumentQuote]:
    """Every row of the scan as a quote closed to new money: what a held lot earns now, below zero included.

    The caller puts the rows open to new money over them. A benchmark is not an instrument of the stack.
    """
    return [
        replace(parse_instrument_quote(r, str(r.get("issuer_group") or "")), tradable=False)
        for r in rows
        if isinstance(r, Mapping) and "benchmark" not in f"{r.get('name')} {r.get('rate_type')}".lower()
    ]


def lot_mark(lot: Mapping[str, Any], pt_yield_pct: float) -> PtMark:
    """A mark of the very PT a lot holds, at a yield of the caller's."""
    return PtMark(split_pt_loop(str(lot.get("instrument") or ""))[0], pt_yield_pct, int(lot["maturity_ms"]))


def in_series(days: float | None, maturity_ms: int, now_ms: int) -> bool:
    """Whether a quote with ``days`` to maturity is of the series that matures at ``maturity_ms``."""
    return days is None or abs(now_ms + days * MS_PER_DAY - maturity_ms) <= PT_SERIES_TOLERANCE_MS


def series_mark(marks: Iterable[PtMark], lot: Mapping[str, Any]) -> PtMark | None:
    """The live mark of the very series a fixed lot holds, matched by name and maturity."""
    maturity = lot.get("maturity_ms")
    if not lot.get("fixed") or not maturity:
        return None
    base, _ = split_pt_loop(str(lot.get("instrument") or ""))
    near = [m for m in marks if m.instrument_id == base and abs(m.maturity_ms - int(maturity)) <= PT_SERIES_TOLERANCE_MS]
    return min(near, key=lambda m: abs(m.maturity_ms - int(maturity))) if near else None


@dataclass(frozen=True, slots=True)
class YieldStackSwitchPolicy:
    """Costs and thresholds for moving the held mix.

    A PT leg costs what its quotes measured (``swap_bps`` of the lot). Until they have, and for any other leg, it is
    ``floating_cost_bps`` (mint/redeem), plus ``cross_chain_cost_bps`` off the fund's home chains (bridge), plus
    ``pt_cost_bps`` for a Pendle PT (AMM swap). ``cost_bps`` prices a leg whose instrument is unknown.
    ``payback_days``: move only when the APR uplift repays the cost within this window. ``cap_tolerance``: relative
    slack over an issuer cap before a held mix is cut back.
    """

    cost_bps: float = 15.0
    payback_days: float = 14.0
    cap_tolerance: float = 0.05
    floating_cost_bps: float = 5.0
    cross_chain_cost_bps: float = 10.0
    pt_cost_bps: float = 10.0
    # Exit a held blocked PT loop once its net APR falls below unlevered PT yield + this risk premium.
    blocked_loop_min_spread_over_unlevered_pct: float = 1.0
    # A plain PT this close to maturity is held to redemption when its quote is gone. The scanner drops PTs
    # under MIN_PENDLE_PT_TTM_DAYS (14); the extra day covers the rounding of a lot's stored maturity.
    pt_runoff_days: float = 15.0
    # Free cash buys a PT to hold to maturity, where leaving is free: the entry may take this share of what the PT
    # earns over Tier-0 until then. The rest covers selling the redeemed stablecoin and a Tier-0 rate that rises.
    max_entry_cost_share: float = 1.0 / 3.0
    # Drifting weights call for a tiny trade at every tick, and one swap cheap enough to pay back would make them all.
    min_trade_fraction: float = 0.02

    @classmethod
    def from_config(cls, cfg: Any) -> YieldStackSwitchPolicy:
        """The policy of an ``AutopilotConfig``."""
        return cls(
            cost_bps=cfg.yield_stack_switch_cost_bps,
            payback_days=cfg.yield_stack_switch_payback_days,
            cap_tolerance=cfg.yield_stack_cap_tolerance,
            floating_cost_bps=cfg.yield_stack_floating_cost_bps,
            cross_chain_cost_bps=cfg.yield_stack_cross_chain_cost_bps,
            pt_cost_bps=cfg.yield_stack_pt_cost_bps,
        )

    def leg_cost_bps(self, lot: Mapping[str, Any] | None) -> float:
        if not lot or not str(lot.get("instrument") or ""):
            return max(0.0, self.cost_bps)
        if lot.get("swap_bps") is not None:
            return max(0.0, float(lot["swap_bps"]))
        bps = self.floating_cost_bps
        if str(lot.get("chain") or "").strip().lower() not in HOME_CHAINS:
            bps += self.cross_chain_cost_bps
        if bool(lot.get("fixed")):
            bps += self.pt_cost_bps
        return max(0.0, bps)

    def entry_pays(self, lot: Mapping[str, Any], tier0_apr_pct: float, now_ms: int) -> bool:
        """True when buying ``lot`` with cash that now earns Tier-0 is worth its cost."""
        premium_bps_per_day = (float(lot.get("mark_apr_pct") or 0.0) - tier0_apr_pct) * 100.0 / 365.0
        maturity = lot.get("maturity_ms")
        if lot.get("fixed") and maturity:
            days = (int(maturity) - now_ms) / MS_PER_DAY * self.max_entry_cost_share
        else:
            days = self.payback_days
        return premium_bps_per_day > 0.0 and premium_bps_per_day * max(0.0, days) >= self.leg_cost_bps(lot)


def any_cost_measured(fractions: Mapping[str, Any], lots: Mapping[str, Any]) -> bool:
    return any((lots.get(p) or {}).get("swap_bps") is not None for p in fractions)


def stack_leg_cost_bps(cfg: Any, fractions: Mapping[str, Any], lots: Mapping[str, Any]) -> float:
    """One-way cost of moving a slice of the whole stack: every lot at its own cost, its cash for free.

    Until a lot's cost was measured it is the flat ``yield_stack_rebalance_cost_bps`` of ``cfg``; 0 there makes the
    stack free to move, as it once was.
    """
    flat = max(0.0, float(cfg.yield_stack_rebalance_cost_bps))
    if not flat or not any_cost_measured(fractions, lots):
        return flat
    policy = YieldStackSwitchPolicy.from_config(cfg)
    return sum(float(f or 0.0) * policy.leg_cost_bps(lots.get(p)) for p, f in fractions.items())


class LotTick(NamedTuple):
    """One lot over one tick, in dollars. ``carry`` is the part of ``pnl`` earned at an unchanged rate."""

    usd_before: float
    pnl: float
    carry: float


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
    # Issuers sold at the depeg stop, and the return a twice-read stablecoin price explains, that sale included.
    stopped: tuple[str, ...] = ()
    settled_return: float = 0.0
    # What each lot held before the tick was worth and earned over it. Trade costs are not in it.
    lot_ticks: dict[str, LotTick] = field(default_factory=dict)
    # Dollars of the stack after its marks: ``fractions`` and ``switch_cost_usd`` are of this sum.
    stack_usd: float = 0.0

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


def _follows_funding(instrument: str) -> bool:
    """True for a lot hedged with a HYPE short: its rate is the last hour's funding, not a yield over a year."""
    return "short hype" in instrument.lower()


def lot_return(instrument: str, rate_pct: float, hours: float) -> float:
    """What a lot earns over ``hours`` at an unchanged rate: a yearly yield is compounded, funding is not."""
    if _follows_funding(instrument):
        return rate_pct / 100.0 / HOURS_PER_YEAR * hours
    return (1.0 + max(-0.99, rate_pct / 100.0)) ** (hours / HOURS_PER_YEAR) - 1.0


def lot_interval_return(before: Mapping[str, Any], after: Mapping[str, Any], hours: float, now_ms: int) -> tuple[float, float] | None:
    """``(return, carry part)`` of an unlevered lot between two of its marks, ``None`` for a loop.

    The same arithmetic as ``resolve_held_mix``, for rebuilding the past from saved marks.
    """
    instrument = str(after.get("instrument") or "")
    if instrument_leverage(instrument) > 1.0:
        return None
    y_prev, y_now = float(before.get("mark_apr_pct") or 0.0), float(after.get("mark_apr_pct") or 0.0)
    if after.get("fixed") and after.get("maturity_ms"):
        tau_now = (int(after["maturity_ms"]) - now_ms) / MS_PER_YEAR
        ret = pt_price(y_now, tau_now) / pt_price(y_prev, tau_now + hours / HOURS_PER_YEAR) - 1.0
        carry = lot_return(instrument, y_prev, hours)
    else:
        ret = carry = lot_return(instrument, y_now, hours)
    px_prev, px_now = float(before.get("asset_px") or 1.0), float(after.get("asset_px") or 1.0)
    return (1.0 + ret) * peg_factor(1.0, px_prev, px_now) - 1.0, carry


def _agreed_jump_return(before: Mapping[str, Any], lot: Mapping[str, Any], now_ms: int) -> float:
    """Return of a PT whose jump is booked this tick, as far as two snapshots agree on it (``portfolio.pt_series``).

    That part had its second look, so the NAV guard need not hold the fund for another hour; it judges the rest.
    """
    jump = dict_or_empty(lot.get("pt_jump"))
    leverage = split_pt_loop(str(lot.get("instrument") or ""))[1]
    last, agreed = before.get("pt_yield_pct" if leverage > 1.0 else "mark_apr_pct"), jump.get("agreed_apr_pct")
    if agreed is None or last is None or last != jump.get("from_apr_pct") or not lot.get("maturity_ms"):
        return 0.0
    years = (int(lot["maturity_ms"]) - now_ms) / MS_PER_YEAR
    return leverage * (pt_price(float(agreed), years) / pt_price(float(last), years) - 1.0)


def _untraded_reason(unquoted: list[str], weak: list[str], pegs: IssuerPegs) -> str:
    """Why the mix is not re-optimized: a price jump that waits for a second look, no quote, or a weak issuer."""
    waiting = sorted(pegs.waiting & {*unquoted, *weak})
    if waiting:
        return f"held_unconfirmed_mark({','.join(waiting)})"
    if unquoted:
        return f"held_unquoted({','.join(unquoted)})"
    return f"{'held_pt_discount' if pegs.discounted.issuperset(weak) else 'held_weak_peg'}({','.join(weak)})"


def _with_swap_cost(lot: dict[str, Any], own: PtMark | None, limit_bps: float = math.inf) -> None:
    """Put the measured swap cost of the lot's series on the lot; the last one stays when there is no newer."""
    if own is not None and own.swap_bps is not None and own.swap_bps <= limit_bps:
        lot["swap_bps"] = round(own.swap_bps * instrument_leverage(lot.get("instrument")), 2)


def _best_quote(quotes: Mapping[str, InstrumentQuote], group: str) -> InstrumentQuote | None:
    cands = [q for q in quotes.values() if q.group == group and q.tradable]
    return min(cands, key=lambda q: (-q.apr_pct, q.instrument_id)) if cands else None


def _loop_market(quotes: Mapping[str, InstrumentQuote], instrument_id: str) -> tuple[float | None, float | None]:
    """Current ``(PT yield, borrow APR)`` behind a PT loop, from the plain PT and any loop on it."""
    base, _ = split_pt_loop(instrument_id)
    loops = [q for k, q in quotes.items() if q.borrow_apr_pct is not None and split_pt_loop(k)[0] == base]
    loop = min(loops, key=lambda q: (q.instrument_id != instrument_id, q.instrument_id)) if loops else None
    borrow = loop.borrow_apr_pct if loop else None
    if base in quotes:
        return quotes[base].apr_pct, borrow
    if loop is None or borrow is None:
        return None, borrow
    lev = split_pt_loop(loop.instrument_id)[1]
    return (loop.apr_pct + PT_LOOP_FRICTION_PCT + (lev - 1.0) * borrow) / lev, borrow


def _mark_loop(
    lot: dict[str, Any], quotes: Mapping[str, InstrumentQuote], *, tau_prev: float, tau_now: float, hours: float
) -> float | None:
    """Re-mark a held PT loop in place and return its return over the tick; ``None`` when it cannot be split.

    A part whose quote is gone keeps its last value. A lot from before the split starts from the current parts,
    so correcting its mark books no gain or loss.
    """
    inst = str(lot.get("instrument") or "")
    lev = split_pt_loop(inst)[1]
    y_quote, b_quote = _loop_market(quotes, inst)
    y_prev = lot.get("pt_yield_pct")
    b_prev = lot.get("borrow_apr_pct")
    y_now = y_quote if y_quote is not None else y_prev
    b_now = b_quote if b_quote is not None else b_prev
    if y_now is None or b_now is None:
        return None
    y_prev = float(y_now if y_prev is None else y_prev)
    b_prev = float(b_now if b_prev is None else b_prev)
    pt_ret = pt_price(float(y_now), tau_now) / pt_price(y_prev, tau_prev) - 1.0
    carry_cost = ((lev - 1.0) * b_prev + PT_LOOP_FRICTION_PCT) / 100.0 / HOURS_PER_YEAR * hours
    lot["pt_yield_pct"] = round(float(y_now), 4)
    lot["borrow_apr_pct"] = round(float(b_now), 4)
    lot["mark_apr_pct"] = round(pt_loop_apr_pct(float(y_now), float(b_now), lev), 4)
    return lev * pt_ret - carry_cost


def _new_lot(group: str, quotes: Mapping[str, InstrumentQuote], fallback_apr: float, now_ms: int) -> dict[str, Any]:
    """A lot entered at ``now_ms`` in the group's best quoted instrument."""
    q = _best_quote(quotes, group)
    if q is None:
        return {"instrument": "", "fixed": False, "chain": "", "maturity_ms": None,
                "entry_apr_pct": round(fallback_apr, 4), "mark_apr_pct": round(fallback_apr, 4)}
    maturity = int(now_ms + q.days_to_maturity * MS_PER_DAY) if q.fixed and q.days_to_maturity else None
    lot = {"instrument": q.instrument_id, "fixed": bool(maturity), "chain": q.chain, "maturity_ms": maturity,
           "entry_apr_pct": round(q.apr_pct, 4), "mark_apr_pct": round(q.apr_pct, 4)}
    if maturity and split_pt_loop(q.instrument_id)[1] > 1.0:
        pt_yield, borrow = _loop_market(quotes, q.instrument_id)
        if pt_yield is not None and borrow is not None:
            lot |= {"pt_yield_pct": round(pt_yield, 4), "borrow_apr_pct": round(borrow, 4)}
    return lot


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


def stack_depeg_scenarios(
    fractions: Mapping[str, Any], lots: Mapping[str, Any], stack_usd: float
) -> list[dict[str, Any]]:
    """Loss of the whole Yield Stack when its issuers' stables lose the peg, with or without a loop.

    ``loop_depeg_scenarios`` is empty once every loop is unwound, but a plain PT still takes the full drop.
    """
    held = {
        str(issuer): (stack_usd * float(frac or 0.0), instrument_leverage((lots.get(issuer) or {}).get("instrument")))
        for issuer, frac in fractions.items()
        if float(frac or 0.0) > 0.0
    }
    if not held or stack_usd <= 0.0:
        return []
    out = []
    for drop in (0.05, 0.10):
        losses = {issuer: usd * min(1.0, leverage * drop) for issuer, (usd, leverage) in held.items()}
        worst = max(losses, key=lambda issuer: losses[issuer])
        out.append(
            {
                "scenario": f"yield_stack_depeg_neg{round(drop * 100)}",
                "label": f"Yield Stack Issuer Depeg (-{round(drop * 100)}%)",
                "portfolio_pnl_usd": round(-sum(losses.values()), 2),
                "largest_issuer": worst,
                "largest_issuer_pnl_usd": round(-losses[worst], 2),
                "notes": "All Yield Stack issuers lose the peg together, each at its own leverage (1x without a loop); "
                "largest_issuer_pnl_usd is the same drop for one issuer only",
            }
        )
    return out


def _is_unverified_pt_loop(instrument_id: str, quotes: Mapping[str, InstrumentQuote]) -> bool:
    """True when a held PT loop has no tradable quote and all matching loop quotes are unverified."""
    base, lev = split_pt_loop(instrument_id)
    if lev <= 1.0:
        return False
    loop_quotes = [q for k, q in quotes.items() if q.borrow_apr_pct is not None and split_pt_loop(k)[0] == base]
    if not loop_quotes or any(q.tradable for q in loop_quotes):
        return False
    return all(q.unverified_borrow for q in loop_quotes)


def _blocked_loop_unlevered_breach(
    lots: Mapping[str, Mapping[str, Any]],
    drifted: Mapping[str, float],
    quotes: Mapping[str, InstrumentQuote],
    min_spread_pct: float,
) -> list[str]:
    """Issuers holding a blocked loop whose net APR no longer clears the unlevered instrument + risk premium."""
    breached: list[str] = []
    req_spread = max(0.0, float(min_spread_pct))
    for p in sorted(drifted):
        lot = lots.get(p) or {}
        inst = str(lot.get("instrument") or "")
        base, lev = split_pt_loop(inst)
        if lev > 1.0:
            loop_quotes = [q for k, q in quotes.items() if q.borrow_apr_pct is not None and split_pt_loop(k)[0] == base]
            unlevered_apr = quotes[base].apr_pct if base in quotes else lot.get("pt_yield_pct")
        elif instrument_leverage(inst) > 1.0:
            # A floating loop (LIMUSD): the plain instrument is the issuer's best quote without leverage.
            loop_quotes = [quotes[inst]] if inst in quotes else []
            plain = [q.apr_pct for q in quotes.values() if q.group == p and q.tradable and q.borrow_apr_pct is None]
            unlevered_apr = max(plain, default=None)
        else:
            continue
        if not loop_quotes or any(q.tradable for q in loop_quotes):
            continue
        if unlevered_apr is None:
            continue
        if float(lot.get("mark_apr_pct") or 0.0) < float(unlevered_apr) + req_spread:
            breached.append(p)
    return breached


def runs_off(lot: Mapping[str, Any], now_ms: int, runoff_days: float) -> bool:
    """True for a plain (unlevered) PT lot within ``runoff_days`` of its maturity."""
    maturity = lot.get("maturity_ms")
    if not lot.get("fixed") or not maturity or instrument_leverage(lot.get("instrument")) > 1.0:
        return False
    return (int(maturity) - now_ms) / MS_PER_DAY <= runoff_days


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


@dataclass(frozen=True, slots=True)
class _Accrual:
    """The held lots after a tick, before any trade. Every mapping is keyed by issuer group."""

    lots: dict[str, dict[str, Any]]
    returns: dict[str, float]
    # The part of ``returns`` the lot earns at an unchanged rate; the rest is its mark.
    carry: dict[str, float]
    # Rates to plan on, where they differ from the mark.
    forward: dict[str, float]
    delevered_unverified: list[str]
    settled_return: float


def _accrue_lots(
    held: Mapping[str, float],
    held_lots: Mapping[str, Mapping[str, Any]] | None,
    *,
    q_map: Mapping[str, InstrumentQuote],
    closed_aprs: Mapping[str, float],
    protocol_aprs: Mapping[str, float],
    tier0_apr_pct: float,
    marks: list[PtMark],
    pegs: IssuerPegs,
    hours: float,
    now_ms: int,
    prev_ms: int,
) -> _Accrual:
    """Accrue each held lot over the tick at its live mark.

    A held group without a lot (state from before lots) is adopted at its best quote now, like a first tick.
    """
    lots: dict[str, dict[str, Any]] = {}
    rets: dict[str, float] = {}
    forward: dict[str, float] = {}
    carry: dict[str, float] = {}
    delevered_unverified: list[str] = []
    for p in held:
        lot = dict(held_lots[p]) if held_lots and isinstance(held_lots.get(p), Mapping) else _new_lot(
            p, q_map, protocol_aprs.get(p, tier0_apr_pct), prev_ms or now_ms
        )
        inst = undated_instrument(str(lot.get("instrument") or ""))[0]
        lot["instrument"] = inst
        base_inst, loop_lev = split_pt_loop(inst)
        # The lot's own series is marked at its live quote even when it may no longer be bought (depeg, thin pool).
        own = series_mark(marks, lot)
        _with_swap_cost(lot, own, MAX_EXIT_SWAP_BPS)
        lot_quotes = q_map
        if own is not None:
            base_quote = q_map.get(base_inst) or InstrumentQuote(
                base_inst, p, own.apr_pct, True, str(lot.get("chain") or ""), None, tradable=False
            )
            lot_quotes = {**q_map, base_inst: replace(base_quote, apr_pct=own.apr_pct)}
        # A yield nobody would buy at prices the lot, but it is not income to plan on.
        unbuyable = own is not None and (p in pegs.discounted or not lot_quotes[base_inst].tradable)
        if loop_lev > 1.0 and _is_unverified_pt_loop(inst, q_map):
            base_q = lot_quotes.get(base_inst)
            plain_apr = base_q.apr_pct if base_q is not None else float(lot.get("pt_yield_pct") or lot.get("mark_apr_pct") or 0.0)
            maturity_val = lot.get("maturity_ms")
            peg = {"asset_px": lot["asset_px"]} if "asset_px" in lot else {}
            lot = {
                **peg,
                "instrument": base_inst,
                "fixed": bool(maturity_val),
                "chain": str(lot.get("chain") or (base_q.chain if base_q is not None else "")),
                "maturity_ms": maturity_val,
                "entry_apr_pct": round(plain_apr, 4),
                "mark_apr_pct": round(plain_apr, 4),
            }
            _with_swap_cost(lot, own, MAX_EXIT_SWAP_BPS)
            rets[p] = carry[p] = plain_apr / 100.0 / HOURS_PER_YEAR * hours
            lots[p] = lot
            delevered_unverified.append(p)
            continue
        mark_prev = float(lot.get("mark_apr_pct") or 0.0)
        if inst and inst in lot_quotes:
            mark_now = lot_quotes[inst].apr_pct
        elif not inst and p in protocol_aprs:
            mark_now = float(protocol_aprs[p])
        elif not lot.get("fixed") and (p in protocol_aprs or p in closed_aprs):
            # A floating rate is not locked: without its own quote it earns no more than the issuer pays now.
            mark_now = min(mark_prev, float(protocol_aprs[p] if p in protocol_aprs else closed_aprs[p]))
        else:
            mark_now = mark_prev  # a PT keeps the yield it was bought at until it is quoted again
        maturity = lot.get("maturity_ms")
        carry[p] = lot_return(inst, mark_prev, hours)
        if lot.get("fixed") and maturity:
            tau_now = (int(maturity) - now_ms) / MS_PER_YEAR
            tau_prev = (
                tau_now + hours / HOURS_PER_YEAR
                if hours > 0.0
                else (int(maturity) - (prev_ms or now_ms)) / MS_PER_YEAR
            )
            if split_pt_loop(inst)[1] > 1.0:
                loop_ret = _mark_loop(lot, lot_quotes, tau_prev=tau_prev, tau_now=tau_now, hours=hours)
                if loop_ret is not None:
                    rets[p], lots[p] = loop_ret, lot
                    if unbuyable:
                        forward[p] = min(lot["mark_apr_pct"], float(lot.get("entry_apr_pct") or 0.0))
                    continue
            rets[p] = pt_price(mark_now, tau_now) / pt_price(mark_prev, tau_prev) - 1.0
            if unbuyable:
                forward[p] = min(mark_now, float(lot.get("entry_apr_pct") or 0.0))
        else:
            rets[p] = carry[p] = lot_return(inst, mark_now, hours)
            if mark_now <= 0.0 and _follows_funding(inst):
                # An hour of negative funding costs what it costs, but is not a rate to plan on.
                usual = lot_quotes[inst].mean_apr_pct if inst in lot_quotes else None
                forward[p] = float(lot.get("entry_apr_pct") or 0.0) if usual is None else usual
        lot["mark_apr_pct"] = round(mark_now, 4)
        lots[p] = lot
    settled_ret = 0.0
    for p, lot in lots.items():
        if held_lots and "pt_jump" in lot:
            settled_ret += held[p] * _agreed_jump_return(held_lots[p], lot, now_ms)
        px_prev = float(lot.get("asset_px") or 1.0)
        px_now = pegs.marks.get(p, px_prev)
        if px_now != px_prev:
            before_peg = 1.0 + rets[p]
            rets[p] = before_peg * peg_factor(instrument_leverage(lot.get("instrument")), px_prev, px_now) - 1.0
            if p in pegs.settled:
                settled_ret += held[p] * (1.0 + rets[p] - before_peg)
        if px_now < 1.0:
            lot["asset_px"] = round(px_now, 6)
        else:
            lot.pop("asset_px", None)
    return _Accrual(lots, rets, carry, forward, delevered_unverified, settled_ret)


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
    marks: Iterable[PtMark] = (),
    unquoted: Iterable[str] = (),
    pegs: IssuerPegs | None = None,
    in_cash: bool = False,
    entries_open: bool = True,
) -> YieldStackMix:
    """Accrue the held mix over the tick, then decide whether to move it to the target.

    ``protocol_cap(p)`` is issuer ``p``'s cap as a share of NAV; ``alloc_weight`` is the stack's.
    An empty target (no issuer beats Tier-0) is a real target: the held mix exits to Tier-0 once that pays.
    ``marks`` price held PTs that may no longer be bought. ``unquoted`` names the issuers kept at their last mark
    (``portfolio.yield_stack_feed``): with no price for them the mix is not re-optimized. ``pegs`` are the dollar
    prices of the issuers' stablecoins; a weak issuer is not bought, and one due to be sold leaves on its own.
    ``in_cash``: an empty held mix is a stack whose lots all left for Tier-0, so its target is bought, not adopted.
    ``entries_open`` is False while the circuit breaker halts new positions: cash then stays in Tier-0, nothing is
    swapped, and a lot that has to go leaves without a replacement. Redemptions, stops and cap trims run as usual.
    """
    marks = list(marks)
    pegs = pegs or IssuerPegs()
    unquoted = sorted(unquoted)
    q_map: Mapping[str, InstrumentQuote] = quotes or {}
    # The best rate of an issuer whose every row is closed to new money, a loss included.
    closed_aprs: dict[str, float] = {}
    for q in q_map.values():
        if not q.tradable and q.group not in protocol_aprs:
            closed_aprs[q.group] = max(q.apr_pct, closed_aprs.get(q.group, -math.inf))
    hours = max(0.0, accrual_hours)
    held = {str(p): float(f) for p, f in (held_fractions or {}).items() if float(f) > 1e-9}
    adopts_target = not held and not in_cash
    target_lots = {p: _new_lot(p, q_map, protocol_aprs.get(p, target_apr_pct), now_ms) for p in target_fractions}
    for p, new_lot in target_lots.items():
        _with_swap_cost(new_lot, series_mark(marks, new_lot))
        if pegs.marks.get(p, 1.0) < 1.0:
            new_lot["asset_px"] = round(pegs.marks[p], 6)
    if alloc_usd <= 0.0 or not (protocol_aprs or any(series_mark(marks, lot) for lot in (held_lots or {}).values())):
        # No quotes to price the held mix: keep it for the next tick and accrue the fallback rate.
        frac = dict(target_fractions) if adopts_target else held
        lots = target_lots if adopts_target else {p: dict(v) for p, v in (held_lots or {}).items() if p in frac}
        ret = target_apr_pct / 100.0 / HOURS_PER_YEAR * hours
        flat = {} if adopts_target else {p: LotTick(usd := alloc_usd * f, usd * ret, usd * ret) for p, f in held.items()}
        return YieldStackMix(frac, target_apr_pct, dict(target_fractions), target_apr_pct, 0.0, False, "no_quotes", lots, ret,
                             lot_ticks=flat)
    if adopts_target:
        # First tick under this policy: the stack is already invested, so adopting the target is free.
        return target_mix(target_apr_pct, target_fractions, "initial", accrual_hours=hours, lots=target_lots)

    # 1. Accrue each held lot over the tick.
    accrual = _accrue_lots(
        held, held_lots, q_map=q_map, closed_aprs=closed_aprs, protocol_aprs=protocol_aprs, tier0_apr_pct=tier0_apr_pct,
        marks=marks, pegs=pegs, hours=hours, now_ms=now_ms, prev_ms=prev_ms,
    )
    lots, rets, forward = accrual.lots, accrual.returns, accrual.forward
    delevered_unverified, settled_ret = accrual.delevered_unverified, accrual.settled_return
    lot_ticks = {p: LotTick(usd := alloc_usd * f, usd * rets[p], usd * accrual.carry[p]) for p, f in held.items()}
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

    def _mix_apr(fracs: Mapping[str, float], of_lots: Mapping[str, Mapping[str, Any]]) -> float:
        """Forward APR of a mix; whatever it leaves unallocated earns Tier-0."""
        lot_apr = sum(
            f * (forward[p] if p in forward and of_lots[p] is lots.get(p) else float(of_lots[p]["mark_apr_pct"]))
            for p, f in fracs.items()
        )
        return lot_apr + max(0.0, 1.0 - sum(fracs.values())) * tier0_apr_pct

    held_apr = _mix_apr(drifted, lots)

    # 3. Price the move to the target: each leg at its own instrument's cost; changing the instrument
    #    inside a group exits the whole held lot and enters the whole target lot.
    cost_frac = 0.0
    turnover = 0.0
    for p in sorted(set(drifted) | set(target_fractions)):
        h_f, t_f = drifted.get(p, 0.0), target_fractions.get(p, 0.0)
        h_lot, t_lot = lots.get(p), target_lots.get(p)
        same = bool(h_lot and t_lot and h_lot.get("instrument") == t_lot.get("instrument"))
        if same or not h_lot or not t_lot:
            leg_lot = (t_lot if t_f > h_f else h_lot) or t_lot or h_lot
            cost_frac += abs(t_f - h_f) * policy.leg_cost_bps(leg_lot)
            turnover += abs(t_f - h_f)
        else:
            cost_frac += h_f * policy.leg_cost_bps(h_lot) + t_f * policy.leg_cost_bps(t_lot)
            turnover += h_f + t_f
    # The shares are of the stack after its marks, so their dollars are too: a lot sold after a crash is a smaller one.
    stack_usd = alloc_usd * grow
    cost = stack_usd * cost_frac / 1e4
    changes = cost_frac > 1e-12
    worth_a_trade = turnover >= policy.min_trade_fraction

    def _switch(reason: str) -> YieldStackMix:
        # Keep a held lot (its locked rate and maturity) where the target holds the same instrument.
        new_lots = {
            p: (lots[p] if p in lots and lots[p].get("instrument") == t.get("instrument") else t)
            for p, t in target_lots.items()
        }
        return YieldStackMix(dict(target_fractions), target_apr_pct, dict(target_fractions), target_apr_pct,
                             cost, changes, reason, new_lots, period_ret, matured, settled_return=settled_ret, lot_ticks=lot_ticks, stack_usd=stack_usd)

    def _exit_issuers(breached: list[str], reason: str, sale_loss: Mapping[str, float] | None = None) -> YieldStackMix:
        # Exit/replace only the listed issuer(s); leave the other held lots untouched at zero cost.
        # ``sale_loss``: share of each lot's mark its sale quote falls short of, in place of the usual leg cost.
        new_fracs = dict(drifted)
        new_lots = dict(lots)
        exit_cost_frac = 0.0
        for p in breached:
            held_f = new_fracs.get(p, 0.0)
            held_lot = new_lots.get(p)
            exit_cost_frac += held_f * (policy.leg_cost_bps(held_lot) if sale_loss is None else sale_loss[p] * 1e4)
            tgt_lot = target_lots.get(p) if entries_open and p not in pegs.no_buy else None
            if tgt_lot is not None and tgt_lot.get("instrument") != (held_lot or {}).get("instrument"):
                rep_f = min(held_f, protocol_cap(p) / max(alloc_weight, 1e-9)) if alloc_weight > 0.0 else held_f
                exit_cost_frac += rep_f * policy.leg_cost_bps(tgt_lot)
                new_fracs[p] = rep_f
                new_lots[p] = dict(tgt_lot)
            else:
                new_fracs.pop(p, None)
                new_lots.pop(p, None)
        new_held_apr = _mix_apr(new_fracs, new_lots)
        exit_cost_usd = stack_usd * exit_cost_frac / 1e4
        return YieldStackMix(
            new_fracs, round(new_held_apr, 4), dict(target_fractions), target_apr_pct,
            exit_cost_usd, exit_cost_frac > 1e-12 or sale_loss is not None, reason, new_lots, period_ret, matured,
            stopped=tuple(breached) if sale_loss is not None else (),
            settled_return=settled_ret - (grow * exit_cost_frac / 1e4 if sale_loss is not None else 0.0),
            lot_ticks=lot_ticks, stack_usd=stack_usd,
        )

    due = pegs.due_stops(drifted)
    if due:
        sale_loss = {}
        for p in due:
            px = float(lots[p].get("asset_px") or 1.0)
            kept = peg_factor(instrument_leverage(lots[p].get("instrument")), px, min(px, pegs.exits[p]))
            sale_loss[p] = 1.0 - kept
        return _exit_issuers(due, f"forced_depeg({','.join(due)})", sale_loss)

    # An issuer without any quote is sold on its own; a rate below zero is a quote. A PT close to maturity only left
    # the scanner's window: it redeems at par for free, so it is held and keeps the yield it was last marked at. A PT
    # whose series is still quoted only left the entry filters: it is held at that quote.
    missing = sorted(
        p
        for p in drifted
        if p not in protocol_aprs
        and p not in closed_aprs
        and not runs_off(lots[p], now_ms, policy.pt_runoff_days)
        and series_mark(marks, lots[p]) is None
    )
    if missing:
        return _exit_issuers(missing, f"forced_missing({','.join(missing)})")

    def _trim_over_cap(breached: list[str], reason: str) -> YieldStackMix:
        # Trim only the excess above each breached issuer's cap; keep healthy lots and locked rates untouched.
        new_fracs = dict(drifted)
        new_lots = dict(lots)
        trim_cost_frac = 0.0
        for p in breached:
            held_f = new_fracs.get(p, 0.0)
            cap_f = (
                max(0.0, min(held_f, protocol_cap(p) / max(alloc_weight, 1e-9)))
                if alloc_weight > 0.0
                else 0.0
            )
            trim_f = max(0.0, held_f - cap_f)
            trim_cost_frac += trim_f * policy.leg_cost_bps(new_lots.get(p))
            if cap_f > 1e-9:
                new_fracs[p] = cap_f
            else:
                new_fracs.pop(p, None)
                new_lots.pop(p, None)
        new_held_apr = _mix_apr(new_fracs, new_lots)
        trim_cost_usd = stack_usd * trim_cost_frac / 1e4
        return YieldStackMix(
            new_fracs, round(new_held_apr, 4), dict(target_fractions), target_apr_pct,
            trim_cost_usd, trim_cost_frac > 1e-12, reason, new_lots, period_ret, matured, settled_return=settled_ret, lot_ticks=lot_ticks, stack_usd=stack_usd,
        )

    def _fill_cash() -> dict[str, float]:
        """Shares of the stack to buy with the cash a redeemed or sold lot left in Tier-0, best yield first.

        Held lots are not touched, so only the entry has to pay (``entry_pays``). An issuer is bought up to its
        target share. One held in another instrument or series is left alone: the stack keeps one lot per issuer.
        """
        cash = 1.0 - sum(drifted.values())
        out: dict[str, float] = {}
        for p in sorted(target_fractions, key=lambda p: (-float(target_lots[p]["mark_apr_pct"]), p)):
            lot, new = lots.get(p), target_lots[p]
            if p in pegs.no_buy or not new.get("instrument"):
                continue
            if lot is not None and (
                lot.get("instrument") != new["instrument"]
                or abs(int(lot.get("maturity_ms") or 0) - int(new.get("maturity_ms") or 0)) > PT_SERIES_TOLERANCE_MS
            ):
                continue
            cap = protocol_cap(p) / alloc_weight if alloc_weight > 0.0 else 0.0
            share = min(cash, min(target_fractions[p], cap) - drifted.get(p, 0.0))
            if share >= policy.min_trade_fraction and policy.entry_pays(new, tier0_apr_pct, now_ms):
                out[p] = share
                cash -= share
        return out

    tol = 1.0 + max(0.0, policy.cap_tolerance)
    over_cap = sorted(p for p, f in drifted.items() if f * alloc_weight > protocol_cap(p) * tol + 1e-9)
    if over_cap:
        return _trim_over_cap(over_cap, f"forced_cap({','.join(over_cap)})")
    blocked_exit = _blocked_loop_unlevered_breach(lots, drifted, q_map, policy.blocked_loop_min_spread_over_unlevered_pct)
    if blocked_exit:
        return _exit_issuers(blocked_exit, f"forced_blocked_loop({','.join(blocked_exit)})")
    bought = _fill_cash() if entries_open and not unquoted else {}
    if bought:
        new_fracs = {p: drifted.get(p, 0.0) + bought.get(p, 0.0) for p in {**drifted, **bought}}
        new_lots = {**{p: dict(target_lots[p]) for p in bought}, **lots}
        entry_cost_frac = sum(f * policy.leg_cost_bps(new_lots[p]) for p, f in bought.items())
        return YieldStackMix(
            new_fracs, round(_mix_apr(new_fracs, new_lots), 4), dict(target_fractions), target_apr_pct,
            stack_usd * entry_cost_frac / 1e4, True, f"cash_entry({','.join(sorted(bought))})", new_lots, period_ret,
            matured, settled_return=settled_ret, lot_ticks=lot_ticks, stack_usd=stack_usd,
        )
    uplift_daily_usd = (target_apr_pct - held_apr) / 100.0 * alloc_usd / 365.0
    weak = sorted(set(drifted) & pegs.no_buy)
    may_switch = entries_open or not target_fractions  # an empty target only sells
    if may_switch and not unquoted and not weak and changes and worth_a_trade and uplift_daily_usd > 0.0 and uplift_daily_usd * max(0.0, policy.payback_days) >= cost:
        return _switch("switch_payback")
    hold_reason = (
        f"delevered_unverified_pt_loop({','.join(sorted(delevered_unverified))})"
        if delevered_unverified
        else (
            "matured"
            if matured
            else _untraded_reason(unquoted, weak, pegs)
            if unquoted or weak
            else "held"
        )
    )
    return YieldStackMix(drifted, round(held_apr, 4), dict(target_fractions), target_apr_pct, 0.0, False,
                         hold_reason, lots, period_ret, matured, settled_return=settled_ret, lot_ticks=lot_ticks, stack_usd=stack_usd)
