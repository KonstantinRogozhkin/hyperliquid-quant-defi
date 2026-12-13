from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.carry.spot_perp.sizing import _pos_net_equity
from hl_quant.apps.spot_perp.context import SpotMarket, SpotTick
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.persistence_clock import update_streak_map


@dataclass(frozen=True, slots=True)
class EntryBudget:
    clean_streaks: dict[str, Any]
    hurdle_apr: float
    cur_equity: float
    min_free_cash: float


def prepare_entries(*, tick: SpotTick, market: SpotMarket, book: SpotBook) -> EntryBudget:
    # 5. Update clean persistence streaks & evaluate new entries
    if book.nav_guard_triggered:
        clean_streaks = dict(tick.state.get("clean_streaks") or {})
    else:
        opp_dir_by_base = {o.base_symbol: o.direction for o in market.scan.opportunities if o.eligible}
        prev_clean_map = dict(tick.state.get("clean_streaks") or {})
        for b_sym, b_dir in opp_dir_by_base.items():
            prev_ent = prev_clean_map.get(b_sym)
            if isinstance(prev_ent, dict) and prev_ent.get("direction") and prev_ent.get("direction") != b_dir:
                prev_clean_map.pop(b_sym, None)
        clean_streaks = dict[str, Any](
            update_streak_map(
                prev_clean_map,
                set(opp_dir_by_base.keys()),
                now_ms=tick.ts_ms,
                min_spacing_hours=tick.cfg.min_streak_spacing_hours,
                keep_non_qualifying=True,
                decay_step=1,
            )
        )
        for b_sym, b_dir in opp_dir_by_base.items():
            if isinstance(clean_streaks.get(b_sym), dict):
                clean_streaks[b_sym] = {**clean_streaks[b_sym], "direction": b_dir}
    hurdle_apr = book.hlp_apr * tick.cfg.hlp_hurdle_mult if tick.cfg.require_hlp_hurdle else float("-inf")

    # Recompute total equity before sizing new entries
    deployed_eq = sum(_pos_net_equity(p) for p in book.positions.values())
    cur_equity = round(deployed_eq + book.hlp_usd + book.free_cash, 2)
    min_free_cash = cur_equity * tick.cfg.min_cash_buffer_share

    return EntryBudget(
        clean_streaks=clean_streaks, hurdle_apr=hurdle_apr, cur_equity=cur_equity, min_free_cash=min_free_cash
    )
