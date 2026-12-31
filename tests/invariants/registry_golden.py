"""Golden snapshots compare the strategies that existed when they were recorded.

A golden proves that a refactoring changed nothing. A newly registered strategy adds its own names to the views,
an idle row to the payloads and a zero to the fund's weights, so every golden asked to be re-recorded (71 files of
the allocator, the live fund's tick and the gate diagnostics for one registry entry), and a real drift could hide
in that diff. The helpers here leave out what belongs to a later strategy, and only while it is idle.

The new strategy itself is covered by the checks that read the registry: ``test_strategy_registry.py`` (b),
``test_position_contract.py``, ``test_ledger_cost_keys.py``, ``test_sleeve_pnl_contract.py``.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY

_T = TypeVar("_T")

# Strategies registered on 2026-12-30. Remove an id together with its strategy; a new one does not go here.
RECORDED_STRATEGY_IDS: frozenset[str] = frozenset(
    {
        "autopilot",
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "listing_short_paper",
        "promoted_alpha_pool_paper",
        "crisis_cta",
        "metamodel",
        "testnet_alo",
        "mm_as",
        "xs_meta_combiner",
        "options_vrp_paper",
        "hip3_tradfi_mm_paper",
        "hip3_equity_rv_paper",
        "cex_dex_basis_paper",
        "crowding_fade_paper",
        "hlp_flow_liq_paper",
        "nmr_hedge_paper",
    }
)


def later_names() -> frozenset[str]:
    """Every name of the strategies registered after the goldens were recorded."""
    return frozenset(
        name
        for spec in STRATEGY_REGISTRY
        if spec.id not in RECORDED_STRATEGY_IDS
        for name in (spec.id, spec.analytics_id, spec.artifact_key, *spec.aliases, *spec.route_aliases)
        if name is not None
    )


def recorded(view: _T) -> _T:
    """A registry view (dict, tuple, list or set of names) without the later strategies."""
    later = later_names()
    if isinstance(view, dict):
        return {k: v for k, v in view.items() if k not in later}  # type: ignore[return-value]
    return type(view)(name for name in view if name not in later)  # type: ignore[call-arg, attr-defined]


def _is_idle(value: Any) -> bool:
    """No money, positions or events: every number inside is zero."""
    if isinstance(value, dict):
        return all(_is_idle(v) for v in value.values())
    if isinstance(value, list):
        return all(_is_idle(v) for v in value)
    return isinstance(value, (str, bool)) or not value


def without_idle_later(expected: Any, actual: Any) -> Any:
    """``actual`` without the idle entries of later strategies that ``expected`` does not have.

    An entry of a recorded strategy, or a later one with a non-zero number, stays and fails the comparison.
    """
    later = later_names()

    def names(row: Any) -> set[str]:
        return {v for v in row.values() if isinstance(v, str)} & later if isinstance(row, dict) else set()

    def clean(exp: Any, act: Any) -> Any:
        if isinstance(exp, dict) and isinstance(act, dict):
            return {
                k: clean(exp.get(k), v) for k, v in act.items() if k in exp or k not in later or not _is_idle(v)
            }
        if isinstance(exp, list) and isinstance(act, list):
            known = set().union(*map(names, exp))
            rows = [row for row in act if not (names(row) - known and _is_idle(row))]
            return [clean(e, a) for e, a in zip(exp, rows, strict=True)] if len(exp) == len(rows) else act
        if isinstance(exp, str) and isinstance(act, str) and exp != act and exp[:1] == act[:1] == "{":
            try:  # ``rebalances.parquet`` stores the weights as JSON text
                return json.dumps(clean(json.loads(exp), json.loads(act)))
            except ValueError:
                return act
        return act

    return clean(expected, actual) if later else actual
