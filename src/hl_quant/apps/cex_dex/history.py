from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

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
        alpha = max(0.05, min(1.0, float(tick.cfg.ewma_alpha)))
        qual_keys: set[str] = set()
        for r in candidates:
            s_key = f"{r['coin']}@{r['cex_venue']}:{'short_hl' if r['short_hl'] else 'long_hl'}"
            live_r_apr = float(r["spread_apr_pct"])
            if not math.isfinite(live_r_apr):
                continue
            prev_e = ewma_apr_by_key.get(s_key)
            if prev_e is not None:
                warmed_ewma_keys.add(s_key)
            ewma_v = live_r_apr if prev_e is None else (alpha * live_r_apr + (1.0 - alpha) * float(prev_e))
            ewma_apr_by_key[s_key] = round(ewma_v, 4)

            s_hist = spread_hist_by_key.setdefault(s_key, [])
            if not s_hist or (tick.ts_ms - int(s_hist[-1][0])) >= max(1, min_hist_spacing_ms):
                s_hist.append([float(tick.ts_ms), round(live_r_apr, 4)])
                if len(s_hist) > hist_win:
                    del s_hist[:-hist_win]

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
