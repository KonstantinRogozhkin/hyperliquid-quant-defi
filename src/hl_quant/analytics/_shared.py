"""Shared constants (strategy names, experimental ids, APY/Sharpe minimums) and small readers.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from hl_quant.common.num import as_float as _f
from hl_quant.domain.strategy_registry import (
    experimental_analytics_ids,
    strategy_display_names,
)
from hl_quant.common.portfolio_store import portfolio_store


MS_PER_DAY = 86_400_000
# Never annualize a return measured over fewer than this many elapsed days: compounding a few hours
# (or a 7-day bounce) to 365 days produces meaningless four-digit APYs.
MIN_APY_DAYS = 14.0
# Require at least 14 elapsed calendar days before publishing Sharpe/Sortino ratios.
MIN_SHARPE_DAYS = 14


# Strategy display names (leaderboard rows and risk-exposure leverage rows), derived from the
# strategy registry SSOT (``hl_quant.domain.strategy_registry``).
STRATEGY_NAMES: dict[str, str] = strategy_display_names()

EXPERIMENTAL_ANALYTICS_IDS: frozenset[str] = experimental_analytics_ids()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None



def is_dry_run_audit_rec(rec: dict[str, Any]) -> bool:
    """Detect both modern ``mode == 'dry_run'`` and legacy top-level-modeless dry-run audit records."""
    mode = str(rec.get("mode") or "").strip()
    if mode == "dry_run":
        return True
    if not mode:
        orders = rec.get("orders")
        if isinstance(orders, list) and orders and all(isinstance(o, dict) and o.get("mode") == "dry_run" for o in orders):
            return True
        levs = rec.get("leverage_updates")
        if isinstance(levs, list) and levs and all(isinstance(o, dict) and o.get("mode") == "dry_run" for o in levs):
            return True
    return False


def backfill_capital_base(bases: Sequence[float | None]) -> list[float | None]:
    """Give Testnet audit records written before ``capital_base_usd`` existed the base of the next record that has it.

    Today's total of deposits is not their base: it counts money that came later.
    """
    out = list(bases)
    known: float | None = None
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None:
            out[i] = known
        else:
            known = out[i]
    return out


def _effective_experimental_analytics_ids(data_root: Path) -> set[str]:
    """Return experimental analytics IDs that currently have zero live Autopilot capital allocation."""
    eff = set(EXPERIMENTAL_ANALYTICS_IDS)
    ap_st = _read_json(portfolio_store(data_root).state) or {}
    allocated: set[str] = set()
    alloc_map = ap_st.get("sleeve_allocations_usd")
    if isinstance(alloc_map, dict):
        for k_sl, v_usd in alloc_map.items():
            if _f(v_usd) > 1.0:
                allocated.add(str(k_sl))
    sleeves_list = ap_st.get("sleeves")
    if isinstance(sleeves_list, list):
        for sl_row in sleeves_list:
            if isinstance(sl_row, dict) and (
                _f(sl_row.get("allocation_usd")) > 1.0
                or _f(sl_row.get("actual_weight_pct")) > 0.01
                or _f(sl_row.get("target_weight_pct")) > 0.01
            ):
                allocated.add(str(sl_row.get("name") or ""))
    if "metamodel_paper" in allocated or "metamodel" in allocated:
        eff.discard("metamodel")
    if "mm_as_sleeve" in allocated or "mm_paper_queue" in allocated:
        eff.discard("mm_paper_queue")
    if "listing_short_paper" in allocated:
        eff.discard("listing_short_paper")
    if "promoted_alpha_pool_paper" in allocated:
        eff.discard("promoted_alpha_pool_paper")
    return eff
