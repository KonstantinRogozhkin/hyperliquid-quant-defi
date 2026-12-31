"""The fund and the paper books must read the same Tier-0 rate from the same HyperEVM snapshots.

The fund had its own copy of the pool list, and its fallback on ``hl_hyperevm_defi`` missed the Felix feUSD pool: 6% for
the fund and 11% for the books on one snapshot. Only the rate without any quote differs on purpose: it is the caller's.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.autopilot.reserve_yield import resolve_live_reserve_benchmark_apr
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics

NO_QUOTE_APR = 5.0


def _pools(**quotes: tuple[float, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for pool, (apy, tvl) in quotes.items():
        out |= {f"{pool}_apy_pct": apy, f"{pool}_tvl_usd": tvl}
    return out


LENDING = _pools(
    morpho_feusd=(5.2, 13e6),
    hyperlend_usdc=(6.0, 20e6),
    felix_usdc=(4.4, 8e6),
    morpho_feusdt0=(5.5, 3e6),
    hyperbeat_usdc=(5.1, 2e6),
    hyperliquid_earn_usdc=(2.55, 40e6),
)
STABILITY = _pools(felix_feusd_stability=(11.0, 3e6))
CROSS_CHAIN = _pools(arb_morpho_gtusdgp=(9.0, 6e6))
GATED = {**LENDING, "hyperlend_usdc_utilization_gated": True}
DEPEG = {"chain": {"usdt0_peg_discount_bps": 80.0}}

SNAPSHOTS: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None, float]] = {
    "every_pool": ({"inputs": {**LENDING, **STABILITY}}, {}, 11.0),
    "with_cross_chain": ({"inputs": {**LENDING, **STABILITY, **CROSS_CHAIN}}, {}, 10.0),
    "utilization_gated": ({"inputs": GATED}, {}, 5.5),
    "usdt0_off_peg": ({"inputs": {**LENDING, **STABILITY}}, DEPEG, 11.0),  # the reserve guard stops the yield, not the rate
    "only_cross_chain": ({"inputs": CROSS_CHAIN}, {}, (NO_QUOTE_APR + 9.0) / 2),
    "no_stack_snapshot": (None, {**LENDING, **STABILITY}, 11.0),
    "no_stack_snapshot_nested": (None, {"inputs": {**LENDING, **STABILITY}}, 11.0),
    "only_stability_pool": (None, STABILITY, 11.0),
    "cross_chain_and_fallback": ({"inputs": CROSS_CHAIN}, {**LENDING, **STABILITY}, 10.0),
    "named_rate": (None, {"tier0_lending_apr_pct": 7.25}, 7.25),
    "too_small": ({"inputs": _pools(felix_usdc=(9.0, 5e5))}, {}, NO_QUOTE_APR),
    "no_snapshots": (None, None, NO_QUOTE_APR),
}


@pytest.mark.parametrize("name", SNAPSHOTS)
def test_fund_and_books_read_one_tier0_rate(name: str, tmp_path: Path) -> None:
    stack, defi, expected = SNAPSHOTS[name]
    for folder, doc in (("hl_hyperevm_yield_stack", stack), ("hl_hyperevm_defi", defi)):
        if doc is not None:
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "snapshot.json").write_text(json.dumps(doc), encoding="utf-8")

    fund = collect_desk_sleeve_metrics(tmp_path, default_tier0_lending_apr_pct=NO_QUOTE_APR)
    books, _hlp, _best = resolve_live_reserve_benchmark_apr(tmp_path, default_tier0_apr_pct=NO_QUOTE_APR)

    assert fund["tier0_lending_reserve"]["apr_pct"] == pytest.approx(expected)
    assert books == pytest.approx(expected)
