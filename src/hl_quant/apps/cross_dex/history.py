"""Cross-DEX opportunity scan, spread EWMA / history and persistence streaks."""

from __future__ import annotations

import math

import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.entry_gates import spread_ewma_weight
from hl_quant.apps.carry_entry import record_signed_spread
from hl_quant.apps.cross_dex.context import CrossDexTick, SpreadBook
from hl_quant.apps.cross_dex.pricing import _other_supports_maker_alo
from hl_quant.common.num import strict_float
from hl_quant.persistence_clock import effective_spacing_ms, update_streak_map


def scan_opportunities(tick: CrossDexTick) -> pd.DataFrame:
    """Scan HL against every online venue; candidates sorted by spread APR (descending)."""
    cfg = tick.cfg
    hl_q = tick.hl_q
    venue_quotes = tick.venue_quotes
    cand_frames: list[pd.DataFrame] = []
    for dex_name, v_q in venue_quotes.items():
        if not v_q:
            continue
        df_v = cds.scan_cross_dex_opportunities(
            hl_q,
            # An assumed funding interval makes the APR wrong: it opens no pair and stays out of the history.
            {c: q for c, q in v_q.items() if q.interval_verified},
            min_day_vol_usd=cfg.min_day_vol_usd,
            round_trip_fee_bps=2.0
            * (
                cfg.eff_hl_fee_bps
                + cfg.other_fee_bps(
                    dex_name,
                    is_maker=bool(
                        cfg.use_alo_maker_active
                        and cfg.use_other_maker_alo
                        and _other_supports_maker_alo(dex_name)
                    ),
                )
            ),
            bridge_rebalance_drag_bps=cfg.bridge_drag_bps,
        )
        if not df_v.empty:
            cand_frames.append(df_v)

    all_opps = (
        pd.concat(cand_frames, ignore_index=True).sort_values("spread_apr_pct", ascending=False)
        if cand_frames
        else pd.DataFrame()
    )
    return all_opps


def update_spread_history(tick: CrossDexTick, all_opps: pd.DataFrame) -> SpreadBook:
    """Advance spread EWMA, spaced spread history and the carry / combo persistence streaks."""
    state = tick.state
    cfg = tick.cfg
    ts_ms = tick.ts_ms
    nav_guard_triggered = tick.nav_guard_triggered
    exit_only = tick.exit_only
    ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
    spread_hist_by_key: dict[str, list[list[float]]] = {
        str(k): [[float(pt_row[0]), float(pt_row[1])] for pt_row in (v or []) if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2]
        for k, v in (state.get("spread_history_by_key") or {}).items()
    }
    hist_win = max(6, int(cfg.spread_history_window))
    min_hist_spacing_ms = effective_spacing_ms(cfg.min_streak_spacing_hours)
    qualifying_keys: list[str] = []
    if not all_opps.empty:
        ewma_weight = spread_ewma_weight(cfg.ewma_alpha, prev_ms=tick.prev_ms, now_ms=ts_ms)
        for r in all_opps.itertuples(index=False):
            key = f"{r.coin}@{r.other_dex}:{r.direction}"
            live_r_apr = strict_float(r.spread_apr_pct)
            if not math.isfinite(live_r_apr):
                continue
            if not (nav_guard_triggered or exit_only):
                opposite = (
                    f"Long HL / Short {r.other_dex}"
                    if str(r.direction).startswith("Short HL")
                    else f"Short HL / Long {r.other_dex}"
                )
                record_signed_spread(
                    ewma_apr_by_key,
                    spread_hist_by_key,
                    key=key,
                    opposite_key=f"{r.coin}@{r.other_dex}:{opposite}",
                    apr_pct=live_r_apr,
                    ewma_weight=ewma_weight,
                    now_ms=ts_ms,
                    min_spacing_ms=min_hist_spacing_ms,
                    window=hist_win,
                    prev_tick_ms=tick.prev_ms,
                )
            # Advance persistence streaks on live spread >= entry_apr_pct so EWMA warm-up and
            # persistence progress in parallel (matching CEXxDEX), while EWMA remains gated at entry.
            if live_r_apr >= cfg.entry_apr_pct:
                qualifying_keys.append(key)
    state["ewma_apr_by_key"] = ewma_apr_by_key
    state["spread_history_by_key"] = spread_hist_by_key
    if nav_guard_triggered or exit_only:
        new_streaks = dict(state.get("spread_streaks") or {})
        combo_streaks = dict(state.get("combo_streaks") or {})
    else:
        new_streaks = update_streak_map(
            state.get("spread_streaks") or {},
            qualifying_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["spread_streaks"] = new_streaks
        combo_keys: list[str] = []
        if cfg.enable_basis_carry_combo and not all_opps.empty:
            for r in all_opps.itertuples(index=False):
                if strict_float(r.spread_apr_pct) >= cfg.combo_min_apr_pct:
                    combo_keys.append(f"{r.coin}@{r.other_dex}:{r.direction}")
        combo_streaks = update_streak_map(
            state.get("combo_streaks") or {},
            combo_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["combo_streaks"] = combo_streaks
    return SpreadBook(
        ewma_apr_by_key=ewma_apr_by_key,
        spread_hist_by_key=spread_hist_by_key,
        new_streaks=new_streaks,
        combo_streaks=combo_streaks,
    )
