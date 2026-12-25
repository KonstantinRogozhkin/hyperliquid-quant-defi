from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.carry.entry_gates import spread_ewma_weight
from hl_quant.apps.carry_entry import record_signed_spread
from hl_quant.apps.cex_dex.context import PairTick
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.persistence_clock import effective_spacing_ms, update_streak_map


@dataclass(frozen=True, slots=True)
class SpreadHistory:
    ewma_apr_by_key: dict[str, float]
    warmed_ewma_keys: set[str]
    spread_hist_by_key: dict[str, list[list[float]]]
    opened_coins_this_tick: list[str]


def update_spreads(*, candidates: list[dict[str, Any]], tick: PairTick, book: PairBook) -> SpreadHistory:
    # 4. Update persistence streaks & open new entries respecting <=25% single CEX cap
    ewma_apr_by_key: dict[str, float] = dict(tick.state.get("ewma_apr_by_key") or {})
    warmed_ewma_keys: set[str] = set()
    spread_hist_by_key: dict[str, list[list[float]]] = {
        str(k): [
            [float(pt_row[0]), float(pt_row[1])]
            for pt_row in (v or [])
            if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2
        ]
        for k, v in (tick.state.get("spread_history_by_key") or {}).items()
    }
    hist_win = max(6, int(tick.cfg.spread_history_window))
    min_hist_spacing_ms = effective_spacing_ms(tick.cfg.min_streak_spacing_hours)
    opened_coins_this_tick: list[str] = []
    if not book.nav_guard_triggered:
        ewma_weight = spread_ewma_weight(tick.cfg.ewma_alpha, prev_ms=tick.prev_ms, now_ms=tick.ts_ms)
        qual_keys: set[str] = set()
        for r in candidates:
            pair = f"{r['coin']}@{r['cex_venue']}"
            s_key, opposite_key = (
                (f"{pair}:short_hl", f"{pair}:long_hl") if r["short_hl"] else (f"{pair}:long_hl", f"{pair}:short_hl")
            )
            live_r_apr = float(r["spread_apr_pct"])
            if not math.isfinite(live_r_apr):
                continue
            # The exit-only risk monitor runs between the ticks and opens nothing: it must not age the history.
            if not tick.exit_only and record_signed_spread(
                ewma_apr_by_key,
                spread_hist_by_key,
                key=s_key,
                opposite_key=opposite_key,
                apr_pct=live_r_apr,
                ewma_weight=ewma_weight,
                now_ms=tick.ts_ms,
                min_spacing_ms=min_hist_spacing_ms,
                window=hist_win,
                prev_tick_ms=tick.prev_ms,
            ):
                warmed_ewma_keys.add(s_key)

            # Advance persistence streaks on live spread >= per-venue entry hurdle so EWMA warm-up and
            # persistence progress in parallel instead of double-locking each other on 20m/1h cadences.
            if live_r_apr >= tick.cfg.entry_apr_pct_for(r["cex_venue"]):
                qual_keys.add(s_key)
        book.spread_streaks = update_streak_map(
            book.spread_streaks,
            qual_keys,
            now_ms=tick.ts_ms,
            min_spacing_hours=tick.cfg.min_streak_spacing_hours,
            decay_step=1 if tick.cfg.use_streak_decay_hysteresis else None,
        )

    return SpreadHistory(
        ewma_apr_by_key=ewma_apr_by_key,
        warmed_ewma_keys=warmed_ewma_keys,
        spread_hist_by_key=spread_hist_by_key,
        opened_coins_this_tick=opened_coins_this_tick,
    )
