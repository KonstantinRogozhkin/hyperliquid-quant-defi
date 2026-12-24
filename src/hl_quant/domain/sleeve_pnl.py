"""P&L ledger contract between paper sleeves (``state.json`` writers) and their readers.

Pure domain module (stdlib only, zero I/O). Each sleeve engine writes its cumulative P&L under
its own historical ``state.json`` keys (``cum_price_pnl_usd`` for the xsec engine,
``cum_pair_pnl_usd`` for stat-arb pairs, ``cum_basis_mtm_usd`` for carry, ``cum_mtm_usd`` for
Boros, ...). Readers used to resolve that with per-strategy-id ``if/elif`` ladders, so a new
sleeve running an existing engine (the promoted alpha pool runs the xsec engine) silently fell
into the wrong branch and reported 0 price P&L.

:func:`read_sleeve_pnl` dispatches on the strategy registry ``engine`` instead: every sleeve
of an engine is read the same way, and an engine without a reader fails loudly. Engines whose
ledger needs I/O (``metamodel`` rebuilds funding/costs from ``ticks.parquet``) are listed in
:data:`IO_READ_ENGINES` and stay with their caller.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

__all__ = [
    "CtaPnl",
    "SleevePnl",
    "IO_READ_ENGINES",
    "LEGACY_POSITION_COST_KEYS",
    "LEGACY_SLEEVE_COSTS_KEYS",
    "PNL_READER_ENGINES",
    "POSITION_COST_KEY",
    "SLEEVE_COSTS_KEY",
    "read_cta_pnl",
    "read_sleeve_pnl",
    "sleeve_cost_magnitude_usd",
]

# Engines read by the caller because their ledger lives outside ``state.json``.
IO_READ_ENGINES: frozenset[str] = frozenset({"metamodel"})

# Cost keys of the ledgers. A sleeve's ``state.json`` keeps its cumulative execution cost (fees,
# slippage) under ``SLEEVE_COSTS_KEY``; each open position keeps its own under
# ``POSITION_COST_KEY``. Every paper writer uses these; the legacy keys are only read, from files
# written before the listing sleeve was moved onto them. (``cta_state.cum_cost_usd`` in the
# Autopilot state is a different quantity: the Crisis-CTA cost net of the funding it receives.)
SLEEVE_COSTS_KEY = "cum_costs_usd"
POSITION_COST_KEY = "cum_cost_usd"
LEGACY_SLEEVE_COSTS_KEYS: tuple[str, ...] = ("cum_cost_usd", "costs_usd")
LEGACY_POSITION_COST_KEYS: tuple[str, ...] = ("costs_usd",)


def _num(value: object, default: float = 0.0) -> float:
    """Finite float or ``default`` (bools, ``None``, non-numeric, NaN and inf -> ``default``)."""
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return default
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


@dataclass(frozen=True, slots=True)
class CtaPnl:
    """Crisis-CTA ledger in USD: ``price + funding + collateral_yield - fees == net``."""

    price_usd: float
    funding_usd: float
    collateral_yield_usd: float
    fees_usd: float

    @property
    def net_usd(self) -> float:
        return self.price_usd + self.funding_usd + self.collateral_yield_usd - self.fees_usd


def read_cta_pnl(cta_state: Mapping[str, Any] | None) -> CtaPnl:
    """Read ``cta_state`` of a fund's ``state.json``.

    ``cum_pnl_usd`` there is the price P&L alone; ``cum_cost_usd`` is the turnover cost net of signed
    funding (negative when the shorts earned more than they paid). Turnover fees have their own key since
    the split; before it only their net with funding is known.
    """
    st = cta_state if isinstance(cta_state, Mapping) else {}
    net_cost = _num(st.get("cum_cost_usd"))
    if "cum_turnover_cost_usd" in st:
        fees = max(0.0, _num(st.get("legacy_net_cost_usd"))) + max(0.0, _num(st.get("cum_turnover_cost_usd")))
    else:
        fees = max(0.0, net_cost)
    return CtaPnl(
        price_usd=_num(st.get("cum_pnl_usd")),
        funding_usd=fees - net_cost,
        collateral_yield_usd=_num(st.get("cum_collateral_yield_usd")),
        fees_usd=fees,
    )


def _summary(state: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = state.get("summary")
    return summary if isinstance(summary, Mapping) else {}


@dataclass(frozen=True, slots=True)
class SleevePnl:
    """Cumulative P&L components of one sleeve, as read from its ``state.json``.

    ``price_usd`` is ``None`` when the ledger publishes no price P&L key: the caller then derives
    it as the residual ``(equity - starting capital) + costs - funding - idle yield``.
    """

    funding_usd: float
    price_usd: float | None
    costs_usd: float

    @property
    def gross_alpha_usd(self) -> float:
        return self.funding_usd + (self.price_usd or 0.0)


def sleeve_cost_magnitude_usd(engine: str, state: Mapping[str, Any]) -> float:
    """Total execution cost magnitude (fees + slippage + rebalance) of a sleeve's ledger."""
    total = abs(_num(state.get(SLEEVE_COSTS_KEY), _num(state.get("cum_cost_usd")))) + abs(
        _num(state.get("cum_rebalance_cost_usd"))
    )
    if engine == "listing" and total == 0.0:
        # Listing ledgers written before the key contract: top-level ``costs_usd`` or the summary.
        total = abs(_num(state.get("costs_usd"), _num(_summary(state).get("costs_usd"))))
    return total


def _read_carry(state: Mapping[str, Any], _eq: float, _sc: float) -> tuple[float, float | None]:
    funding = _num(state.get("cum_funding_usd"))
    price = _num(state.get("cum_basis_mtm_usd")) + _num(state.get("cum_pair_pnl_usd")) + _num(state.get("cum_mtm_usd"))
    return funding, price


def _read_fixed_rate(state: Mapping[str, Any], _eq: float, _sc: float) -> tuple[float, float | None]:
    return _num(state.get("cum_funding_usd")), _num(state.get("cum_mtm_usd"))


def _read_pairs(state: Mapping[str, Any], _eq: float, _sc: float) -> tuple[float, float | None]:
    # ``cum_pair_pnl_usd`` already includes the pair's funding.
    funding = _num(state.get("cum_funding_usd"))
    return funding, _num(state.get("cum_pair_pnl_usd")) - funding


def _read_event(state: Mapping[str, Any], _eq: float, _sc: float) -> tuple[float, float | None]:
    # ``cum_funding_usd`` already includes settlement capture and hedge P&L.
    funding = _num(state.get("cum_funding_usd"))
    settle_cap = _num(state.get("cum_settlement_capture_usd"))
    settle_price_pnl = _num(state.get("cum_settlement_price_pnl_usd"))
    hedge_pnl = _num(state.get("cum_hedge_pnl_usd"))
    bounce_pnl = _num(state.get("cum_bounce_pnl_usd"))
    if settle_cap != 0.0 or hedge_pnl != 0.0 or settle_price_pnl != 0.0:
        return settle_cap, (funding - settle_cap) + bounce_pnl + settle_price_pnl
    return funding, bounce_pnl


def _read_xsec(state: Mapping[str, Any], _eq: float, _sc: float) -> tuple[float, float | None]:
    funding = _num(state.get("cum_funding_usd"))
    for key in ("cum_price_pnl_usd", "cum_dispersion_pnl_usd"):
        if state.get(key) is not None:
            return funding, _num(state.get(key))
    summary = _summary(state)
    if summary.get("price_pnl_usd") is not None:
        return funding, _num(summary.get("price_pnl_usd"))
    return funding, None


def _read_listing(state: Mapping[str, Any], eq: float, sc: float) -> tuple[float, float | None]:
    summary = _summary(state)
    funding = _num(state.get("funding_pnl_usd"), _num(summary.get("funding_pnl_usd")))
    realized = _num(state.get("realized_pnl_usd"), _num(summary.get("realized_pnl_usd")))
    if summary.get("unrealized_pnl_usd") is not None:
        unrealized = _num(summary.get("unrealized_pnl_usd"))
    elif sc > 0.0:
        costs = abs(
            _num(state.get(SLEEVE_COSTS_KEY), _num(state.get("costs_usd"), _num(summary.get("costs_usd"))))
        )
        unrealized = (eq - sc) + costs - realized - funding
    else:
        unrealized = 0.0
    return funding, realized + unrealized


_READERS = {
    "carry": _read_carry,
    "fixed_rate": _read_fixed_rate,
    "pairs": _read_pairs,
    "event": _read_event,
    "xsec": _read_xsec,
    "listing": _read_listing,
}
# Engines with a pure ``state.json`` reader here.
PNL_READER_ENGINES: frozenset[str] = frozenset(_READERS)


def read_sleeve_pnl(
    engine: str,
    state: Mapping[str, Any],
    *,
    equity_usd: float = 0.0,
    starting_capital_usd: float = 0.0,
) -> SleevePnl:
    """Read a sleeve's cumulative funding, price P&L and costs for its registry ``engine``.

    Raises ``ValueError`` for an engine without a ``state.json`` reader (including
    :data:`IO_READ_ENGINES`), so a new engine cannot silently fall into another engine's keys.
    """
    reader = _READERS.get(engine)
    if reader is None:
        raise ValueError(f"no state.json P&L reader for engine {engine!r}")
    funding, price = reader(state, float(equity_usd), float(starting_capital_usd))
    return SleevePnl(funding_usd=funding, price_usd=price, costs_usd=sleeve_cost_magnitude_usd(engine, state))
