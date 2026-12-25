"""Doctor check of the stablecoins behind the fund's Yield Stack lots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.standards import _f, _make_check, _opt_f
from hl_quant.portfolio.issuer_peg import ISSUER_PRICE_FILE, NO_BUY_BELOW, READING_TTL_MS, STOP_BELOW, held_issuers


def issuer_peg_checks(data_root: Path, *, now_ms: int) -> list[dict[str, Any]]:
    """The stablecoins behind the fund's own Yield Stack lots; empty where nobody reads their prices."""
    doc = read_json_safe(data_root / ISSUER_PRICE_FILE)
    if not doc:
        return []
    rows = dict_or_empty(doc.get("issuers"))
    state = read_json_safe(portfolio_store(data_root).state) or {}
    lots, mix = dict_or_empty(state.get("yield_stack_held_lots")), dict_or_empty(state.get("yield_stack_held_mix"))
    stack_usd = _f(dict_or_empty(state.get("sleeve_allocations_usd")).get("hyperevm_yield_stack"))
    # A PT without a row lost its depeg stop: its price is unknown. A floating lot (LIMUSD) never had one, no market
    # prices it apart from its issuer, so the check only says how much is held that way.
    unwatched = {
        p: round(stack_usd * _f(mix.get(p)), 2)
        for p in held_issuers(state)
        if p not in rows and not dict_or_empty(lots.get(p)).get("fixed")
    }
    held = [p for p in held_issuers(state) if p not in unwatched]
    prices = {p: _opt_f(dict_or_empty(rows.get(p)).get("price")) for p in held}
    weak = {p: px for p, px in prices.items() if px is None or px < NO_BUY_BELOW}
    broken = sorted(p for p, px in weak.items() if px is not None and px < STOP_BELOW)
    age_min = (now_ms - _f(doc.get("observed_ms"))) / 60_000.0
    stale = age_min > READING_TTL_MS / 60_000.0
    listed = ", ".join(f"{p} " + ("unconfirmed" if px is None else f"${px:.3f}") for p, px in sorted(weak.items()))
    unpriced = ", ".join(f"{p} ${usd:,.0f}" for p, usd in sorted(unwatched.items()))
    check = _make_check(
        "YIELD_STACK_ISSUER_PEG",
        category="reserve",
        status="CRIT" if broken and not stale else "WARN" if weak or stale else "OK",
        summary=(
            f"Issuer prices of the Yield Stack are {age_min:.0f} min old: no depeg stop until they refresh"
            if stale
            else f"Stablecoin off its peg behind a held Yield Stack lot: {listed}"
            if weak
            else f"{len(held)} held Yield Stack issuer(s) at their peg"
        )
        + (f"; no price watch for {unpriced}" if unwatched else ""),
        metric_value=min((px for px in prices.values() if px is not None), default=None),
        threshold=NO_BUY_BELOW,
        affected_strategies=["autopilot"] if weak or stale else [],
        hint=f"Below ${NO_BUY_BELOW} the fund stops buying the issuer; below ${STOP_BELOW} on two readings it sells the lot.",
        evidence={"prices": prices, "age_min": round(age_min, 1), "unwatched_usd": unwatched},
    )
    return [check]
