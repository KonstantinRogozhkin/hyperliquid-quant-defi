"""Cross-DEX entry screening before the L2 books: blacklist, quotes, OI, premium, persistence, timing."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.context import CrossDexTick, EntrySignal, SpreadBook
from hl_quant.apps.cross_dex.market import fetch_aster_open_interest_usd
from hl_quant.apps.carry_entry import resolve_soft_persistence_tier0_roe_floor_pct as _resolve_soft_persistence_tier0_roe_floor_pct
from hl_quant.common.num import strict_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.domain.instruments import canonicalize_coin
from hl_quant.execution_stress import evaluate_settlement_timing_overlay
from hl_quant.persistence_clock import streak_count


def screen_candidate(
    tick: CrossDexTick,
    r: Any,
    *,
    exit_blacklist: frozenset[str],
    spreads: SpreadBook,
    gated_stats: dict[str, int],
) -> EntrySignal | None:
    """Gates of one scanned pair that need no L2 book; None when it is skipped (rejections are recorded)."""
    cfg = tick.cfg
    state = tick.state
    state_dir = tick.state_dir
    ts_ms = tick.ts_ms
    hl_q = tick.hl_q
    venue_quotes = tick.venue_quotes
    positions = tick.positions
    closed_this_tick = tick.closed_this_tick
    eff_idle_apr_pct = tick.eff_idle_apr_pct
    eff_soft_persist_enabled = tick.eff_soft_persist_enabled
    eff_soft_persist_hurdle_mult = tick.eff_soft_persist_hurdle_mult
    ewma_apr_by_key = spreads.ewma_apr_by_key
    new_streaks = spreads.new_streaks
    combo_streaks = spreads.combo_streaks
    coin = str(r.coin)
    other_dex = str(r.other_dex)
    direction = str(r.direction)
    short_hl = direction.startswith("Short HL")
    spread_apr = strict_float(r.spread_apr_pct)
    if coin in positions or coin in closed_this_tick:
        return None
    coin_upper = str(coin).strip().upper()
    coin_canon = canonicalize_coin(coin_upper).upper()
    pair_tag_upper = f"{coin_upper}@{str(other_dex).strip().upper()}"
    if (
        coin_upper in exit_blacklist
        or coin_canon in exit_blacklist
        or pair_tag_upper in exit_blacklist
    ):
        record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="blacklisted_pair", detail="blacklisted_pair", direction=direction, short_hl=short_hl)
        return None

    h = hl_q[coin]
    oth = venue_quotes[other_dex][coin]
    if not (
        math.isfinite(h.mark_px)
        and h.mark_px > 0.0
        and math.isfinite(oth.mark_px)
        and oth.mark_px > 0.0
        and math.isfinite(spread_apr)
    ):
        return None
    if not cds.is_mark_price_parity_ok(h.mark_px, oth.mark_px):
        return None
    if cfg.min_other_oi_usd > 0.0:
        oth_oi = float(getattr(oth, "oi_usd", 0.0) or 0.0)
        if oth_oi > 0.0 and oth_oi < cfg.min_other_oi_usd:
            gated_stats["skipped_oi"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="min_other_oi_usd",
                detail=f"min_other_oi_usd:{oth_oi:.0f}<{cfg.min_other_oi_usd:.0f}",
                direction=direction,
                short_hl=short_hl,
            )
            return None
    streak_key = f"{coin}@{other_dex}:{direction}"
    ewma_apr = float(ewma_apr_by_key.get(streak_key, spread_apr))
    streak = streak_count(new_streaks.get(streak_key))
    combo_streak = streak_count(combo_streaks.get(streak_key))

    # Predicted funding / mark-oracle premium contradiction guard
    if h.oracle_px is not None and h.oracle_px > 0:
        hl_prem_bps = (h.mark_px - h.oracle_px) / h.oracle_px * 1e4
        if (short_hl and hl_prem_bps < -cfg.premium_contradiction_bps) or (
            (not short_hl) and hl_prem_bps > cfg.premium_contradiction_bps
        ):
            gated_stats["skipped_premium_contradiction"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="basis_gate", detail=f"prem={hl_prem_bps:.1f}bps", direction=direction, short_hl=short_hl)
            return None

    # Quick mark-basis pre-filter before hitting L2 endpoints if persistence not yet met
    # Same directional denominator as cds.favorable_basis_bps / compute_book_mid_basis_bps
    # (other venue when short HL, HL when long HL) so the two bases are comparable.
    mark_basis_dir = (h.mark_px - oth.mark_px) / oth.mark_px * 1e4 if short_hl else (oth.mark_px - h.mark_px) / h.mark_px * 1e4
    combo_persist_ok = combo_streak >= max(1, int(cfg.combo_min_persistence_ticks))
    could_be_combo = (
        cfg.enable_basis_carry_combo
        and spread_apr >= cfg.combo_min_apr_pct
        and combo_persist_ok
        and mark_basis_dir >= (cfg.combo_min_exec_basis_bps - 2.0)
    )
    passes_persist = spread_apr >= cfg.entry_apr_pct and streak >= cfg.min_persistence_ticks
    soft_persist_base_ok = (
        eff_soft_persist_enabled
        and (not passes_persist)
        and (not could_be_combo)
        and len(positions) < cfg.max_slots
        and streak >= 1
        and spread_apr >= eff_soft_persist_hurdle_mult * cfg.entry_apr_pct
        and ewma_apr > 0.0
        and ((not cfg.use_ewma_entry_gate) or ewma_apr >= cfg.entry_apr_pct)
    )
    starter_roe_floor_pct = (
        _resolve_soft_persistence_tier0_roe_floor_pct(eff_idle_apr_pct, state_dir.parent)
        if soft_persist_base_ok
        else 0.0
    )
    starter_eff_spread_pre = min(spread_apr, ewma_apr) if ewma_apr > 0.0 else spread_apr
    starter_locked_roe_pre = starter_eff_spread_pre * (max(float(cfg.per_leg_leverage), 1.0) / 2.0)
    soft_persistence_starter_used = (
        soft_persist_base_ok and starter_locked_roe_pre >= starter_roe_floor_pct
    )
    if not (passes_persist or could_be_combo or soft_persistence_starter_used):
        if soft_persist_base_ok and starter_locked_roe_pre < starter_roe_floor_pct:
            gated_stats["skipped_persistence"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=starter_locked_roe_pre,
                reason="roe_hurdle",
                detail=f"soft_persistence_below_tier0_roe({starter_locked_roe_pre:.2f}%<{starter_roe_floor_pct:.2f}%)",
                direction=direction,
                short_hl=short_hl,
            )
        elif spread_apr >= cfg.entry_apr_pct or (
            cfg.enable_basis_carry_combo and spread_apr >= cfg.combo_min_apr_pct and not combo_persist_ok
        ):
            gated_stats["skipped_persistence"] += 1
            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail=f"streak={streak}", direction=direction, short_hl=short_hl)
        return None

    if cfg.enable_settlement_timing_overlay:
        defer_entry, defer_entry_rsn = evaluate_settlement_timing_overlay(
            ts_ms,
            hl_funding_apr_pct=float(h.funding_apr_pct),
            is_entry=True,
            short_hl=short_hl,
            high_funding_apr_threshold=cfg.settlement_overlay_min_apr_pct,
        )
        if defer_entry:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="timing_gate",
                detail=defer_entry_rsn,
                direction=direction,
                short_hl=short_hl,
            )
            return None

    # Aster serves open interest one symbol at a time, so a quote may come without it: an unknown OI
    # must not pass the floor and the OI share cap as if it were large.
    if oth.oi_missing and (cfg.min_other_oi_usd > 0.0 or cfg.max_leg_oi_share > 0.0):
        oi_usd = (
            fetch_aster_open_interest_usd(tick.client, oth)
            if tick.client is not None and other_dex == "aster"
            else 0.0
        )
        if oi_usd <= 0.0 or oi_usd < cfg.min_other_oi_usd:
            gated_stats["skipped_oi"] += 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=coin,
                venue=other_dex,
                apr_pct=spread_apr,
                reason="min_other_oi_usd",
                detail=(
                    f"min_other_oi_usd:{oi_usd:.0f}<{cfg.min_other_oi_usd:.0f}" if oi_usd > 0.0 else "other_oi_unknown"
                ),
                direction=direction,
                short_hl=short_hl,
            )
            return None
        oth = replace(oth, oi_usd=oi_usd, oi_missing=False)

    return EntrySignal(
        r=r,
        coin=coin,
        other_dex=other_dex,
        direction=direction,
        short_hl=short_hl,
        spread_apr=spread_apr,
        h=h,
        oth=oth,
        streak_key=streak_key,
        ewma_apr=ewma_apr,
        streak=streak,
        combo_streak=combo_streak,
        mark_basis_dir=mark_basis_dir,
        combo_persist_ok=combo_persist_ok,
        passes_persist=passes_persist,
        starter_roe_floor_pct=starter_roe_floor_pct,
        soft_persistence_starter_used=soft_persistence_starter_used,
    )
