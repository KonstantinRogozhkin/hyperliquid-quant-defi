from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.cex_dex.models import CEX_VENUES
from hl_quant.alpha.carry.cex_dex.spreads import _hours_to_upcoming_cex_settlement
from hl_quant.apps.cex_dex.context import EntryBudget, PairMarket, PairTick
from hl_quant.apps.cex_dex.history import SpreadHistory
from hl_quant.apps.cex_dex.market import fetch_binance_open_interest_usd
from hl_quant.apps.carry_entry import resolve_soft_persistence_tier0_roe_floor_pct as _resolve_soft_persistence_tier0_roe_floor_pct
from hl_quant.apps.cex_dex.valuation import PairBook
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.instruments import canonicalize_coin
from hl_quant.execution_stress import evaluate_settlement_timing_overlay
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count


@dataclass(frozen=True, slots=True)
class SpreadSignal:
    apr_cand: float
    starter_roe_floor_pct: float
    calendar_squeeze_used: bool
    cand_dir: str
    cand_short_hl: bool
    cand_soft_persist_scale: float
    cex_interval_h_cand: float
    coin: str
    ewma_apr: float
    fast_track_ok: bool
    hl_cand_q: cds.DexMarketQuote | None
    hl_oi_usd: float
    next_cex_ms_cand: int
    oth_oi_usd: float
    per_leg_leverage: float  # the usual one until ``pair_leverage`` lowers it for a coin close to liquidation
    persistent_8h_squeeze_used: bool
    pre_mark_basis: float
    s_key: str
    soft_persistence_starter_used: bool
    venue: str
    venue_entry_apr: float


def screen_spread(
    *,
    r: dict[str, Any],
    tick: PairTick,
    market: PairMarket,
    book: PairBook,
    history: SpreadHistory,
    budget: EntryBudget,
) -> SpreadSignal | None:
    coin = r["coin"]
    v = r["cex_venue"]
    if coin in book.positions or coin in book.closed_this_tick:
        return None
    coin_upper = str(coin).strip().upper()
    coin_canon = canonicalize_coin(coin_upper).upper()
    pair_tag_upper = f"{coin_upper}@{str(v).strip().upper()}"
    if (
        coin_upper in budget.effective_blacklist
        or coin_canon in budget.effective_blacklist
        or pair_tag_upper in budget.effective_blacklist
    ):
        cand_short_bl = bool(r["short_hl"])
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=coin,
            venue=v,
            apr_pct=float(r["spread_apr_pct"]),
            reason="blacklisted_pair",
            detail="blacklisted",
            direction="short_hl" if cand_short_bl else "long_hl",
            short_hl=cand_short_bl,
        )
        return None
    venue_min_oi = tick.cfg.min_other_oi_usd_for(v)
    if venue_min_oi > 0.0:
        oth_oi = as_float(r.get("other_oi_usd"))
        if oth_oi > 0.0 and oth_oi < venue_min_oi:
            cand_short_oi = bool(r["short_hl"])
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=coin,
                venue=v,
                apr_pct=float(r["spread_apr_pct"]),
                reason="min_other_oi_usd",
                detail=f"min_other_oi_usd:{oth_oi:.0f}<{venue_min_oi:.0f}",
                direction="short_hl" if cand_short_oi else "long_hl",
                short_hl=cand_short_oi,
            )
            return None
    cand_short_hl = bool(r["short_hl"])
    cand_dir = "short_hl" if cand_short_hl else "long_hl"
    s_key = f"{coin}@{v}:{cand_dir}"
    apr_cand = float(r["spread_apr_pct"])
    venue_entry_apr = tick.cfg.entry_apr_pct_for(v)
    if apr_cand < venue_entry_apr:
        return None
    ewma_apr = float(history.ewma_apr_by_key.get(s_key, apr_cand))
    hl_cand_q = market.hl_map.get(coin)
    hl_oi_usd = (
        float(getattr(hl_cand_q, "oi_usd", 0.0) or 0.0) if hl_cand_q is not None else as_float(r.get("hl_oi_usd"))
    )
    oth_oi_usd = as_float(r.get("other_oi_usd"))
    cex_cand_q = (market.cex_maps.get(v) or {}).get(coin)
    oth_oi_missing = cex_cand_q is not None and cex_cand_q.oi_missing
    pre_mark_basis = (
        (r["hl_mark_px"] - r["cex_mark_px"]) / r["cex_mark_px"] * 1e4
        if cand_short_hl
        else (r["cex_mark_px"] - r["hl_mark_px"]) / r["hl_mark_px"] * 1e4
    )
    fast_track_ok = (
        tick.cfg.enable_positive_basis_fast_track
        and apr_cand >= tick.cfg.fast_track_min_live_apr_pct
        and pre_mark_basis >= tick.cfg.fast_track_min_basis_bps
        and (hl_oi_usd <= 0.0 or hl_oi_usd >= tick.cfg.fast_track_min_oi_usd)
        and not oth_oi_missing
        and (oth_oi_usd <= 0.0 or oth_oi_usd >= tick.cfg.fast_track_min_oi_usd)
    )
    persistent_8h_squeeze_used = False
    calendar_squeeze_used = False
    cex_interval_h_cand = as_float(r.get("cex_funding_interval_hours"), 8.0)
    next_cex_ms_cand = as_int(r.get("cex_next_funding_ms"), 0)
    hrs_to_cex_cand = _hours_to_upcoming_cex_settlement(
        tick.ts_ms,
        next_funding_ms=next_cex_ms_cand,
        interval_hours=cex_interval_h_cand,
    )
    cand_is_hourly_or_continuous = bool(cex_interval_h_cand <= 1.05 or v in ("kraken_futures", "deribit_usdc"))
    cand_cex_open_window_ok = (
        (not tick.cfg.enforce_cex_settlement_clock) or cand_is_hourly_or_continuous or (hrs_to_cex_cand <= 6.5)
    )
    if tick.cfg.require_funding_interval_match_on_squeeze:
        hl_apr_v = as_float(r.get("hl_apr_pct"), as_float(r.get("hl_funding_apr_pct")))
        cex_apr_v = as_float(r.get("cex_apr_pct"), as_float(r.get("cex_funding_apr_pct")))
        sq_abs_thresh = abs(float(tick.cfg.squeeze_funding_apr_threshold))
        check_pos_squeeze = bool(tick.cfg.guard_positive_funding_squeeze or tick.cfg.allow_calendar_normalized_squeeze)
        is_extreme_squeeze = min(hl_apr_v, cex_apr_v) <= tick.cfg.squeeze_funding_apr_threshold or (
            check_pos_squeeze and sq_abs_thresh > 0.0 and max(hl_apr_v, cex_apr_v) >= sq_abs_thresh
        )
        if is_extreme_squeeze:
            cex_interval_h = cex_interval_h_cand
            if abs(cex_interval_h - 1.0) > 1e-3:
                hrs_to_cex_sq = hrs_to_cex_cand if next_cex_ms_cand > tick.ts_ms else float("inf")
                cur_sq_streak = streak_count(book.spread_streaks.get(s_key))
                persistent_4h_ok = (
                    tick.cfg.allow_persistent_4h_squeeze
                    and abs(cex_interval_h - 4.0) <= 0.5
                    and cur_sq_streak >= 3
                    and (pre_mark_basis >= 5.0 or hrs_to_cex_sq <= 2.5)
                )
                persistent_8h_ok = (
                    tick.cfg.allow_persistent_8h_squeeze
                    and abs(cex_interval_h - 8.0) <= 0.5
                    and cur_sq_streak >= max(1, int(tick.cfg.persistent_8h_squeeze_min_streak))
                    and apr_cand >= float(tick.cfg.persistent_8h_squeeze_min_apr_pct)
                    and pre_mark_basis >= 5.0
                    and hrs_to_cex_sq <= 2.5
                )
                # Lever 5: Calendar-normalized tolerance (compare accumulated 4h/8h HL funding vs
                # projected CEX settlement, require post-CEX-settlement alignment, $2k clip, basis stop guard).
                hl_window_bps = (hl_apr_v / (cds.HOURS_PER_YEAR * 100.0) * 1e4) * cex_interval_h
                cex_window_bps = (cex_apr_v / (cds.HOURS_PER_YEAR * 100.0) * 1e4) * cex_interval_h
                net_window_bps = (hl_window_bps - cex_window_bps) if cand_short_hl else (cex_window_bps - hl_window_bps)
                eff_hrs_for_align = hrs_to_cex_sq if math.isfinite(hrs_to_cex_sq) else hrs_to_cex_cand
                elapsed_since_cex_sq = (
                    (cex_interval_h - eff_hrs_for_align)
                    if (math.isfinite(eff_hrs_for_align) and eff_hrs_for_align <= cex_interval_h + 1e-6)
                    else float("inf")
                )
                post_cex_aligned = math.isfinite(elapsed_since_cex_sq) and 0.0 <= elapsed_since_cex_sq <= float(
                    tick.cfg.squeeze_post_cex_align_hours
                )
                calendar_normalized_ok = (
                    tick.cfg.allow_calendar_normalized_squeeze
                    and post_cex_aligned
                    and net_window_bps > 0.0
                    and apr_cand >= tick.cfg.entry_apr_pct
                    and pre_mark_basis >= float(tick.cfg.squeeze_basis_stop_guard_bps)
                )
                if persistent_8h_ok and not persistent_4h_ok:
                    persistent_8h_squeeze_used = True
                if calendar_normalized_ok and not (persistent_4h_ok or persistent_8h_ok):
                    calendar_squeeze_used = True
                if not (persistent_4h_ok or persistent_8h_ok or calendar_normalized_ok):
                    if not cand_cex_open_window_ok:
                        return None
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=coin,
                        venue=v,
                        apr_pct=apr_cand,
                        reason="interval_mismatch_squeeze_spread",
                        detail=f"funding_interval_mismatch_squeeze({cex_interval_h:.0f}h!=1h)",
                        direction=cand_dir,
                        short_hl=cand_short_hl,
                    )
                    return None
    if (not cand_cex_open_window_ok) and (not calendar_squeeze_used):
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=coin,
            venue=v,
            apr_pct=apr_cand,
            reason="timing_gate",
            detail=f"hrs_to_cex_settlement={hrs_to_cex_cand:.2f}h",
            direction=cand_dir,
            short_hl=cand_short_hl,
        )
        return None
    eff_ewma_floor = venue_entry_apr * max(0.5, min(1.0, float(tick.cfg.ewma_entry_gate_ratio)))
    venue_min_persist = tick.cfg.min_persistence_ticks_for(v)
    req_streak = 1 if fast_track_ok else venue_min_persist
    ewma_spot_ratio_failed = bool(
        tick.cfg.require_ewma_6h_spot_ratio > 0.0
        and apr_cand > 0.0
        and ewma_apr < float(tick.cfg.require_ewma_6h_spot_ratio) * apr_cand
    )
    ewma_failed = bool(
        (tick.cfg.use_ewma_entry_gate and ewma_apr < eff_ewma_floor and not fast_track_ok) or ewma_spot_ratio_failed
    )
    persist_failed = streak_count(book.spread_streaks.get(s_key)) < req_streak
    basis_prem_failed = False
    hl_prem_bps = 0.0
    if hl_cand_q is not None and hl_cand_q.oracle_px is not None and hl_cand_q.oracle_px > 0:
        hl_prem_bps = (hl_cand_q.mark_px - hl_cand_q.oracle_px) / hl_cand_q.oracle_px * 1e4
        if (cand_short_hl and hl_prem_bps < -tick.cfg.premium_contradiction_bps) or (
            (not cand_short_hl) and hl_prem_bps > tick.cfg.premium_contradiction_bps
        ):
            basis_prem_failed = True
    defer_en = False
    defer_en_rsn = ""
    mins_to_cex_cand = hrs_to_cex_cand * 60.0
    if (
        (not cand_is_hourly_or_continuous)
        and tick.cfg.cex_entry_blackout_min > 0.0
        and 0.0 < mins_to_cex_cand <= float(tick.cfg.cex_entry_blackout_min)
    ):
        defer_en = True
        defer_en_rsn = f"cex_pre_settle_blackout({mins_to_cex_cand:.1f}m<={tick.cfg.cex_entry_blackout_min:.0f}m)"
    elif tick.cfg.enable_settlement_timing_overlay and hl_cand_q is not None:
        defer_en, defer_en_rsn = evaluate_settlement_timing_overlay(
            tick.ts_ms,
            hl_funding_apr_pct=float(hl_cand_q.funding_apr_pct),
            is_entry=True,
            short_hl=cand_short_hl,
            high_funding_apr_threshold=tick.cfg.settlement_overlay_min_apr_pct,
        )
    pre_failed: list[str] = []
    if ewma_failed:
        pre_failed.append("ewma_gate")
    if persist_failed:
        pre_failed.append("persistence")
    if basis_prem_failed:
        pre_failed.append("basis_gate")
    if defer_en:
        pre_failed.append("timing_gate")

    if ewma_failed:
        ewma_detail = (
            f"ewma_spot_ratio={ewma_apr / max(apr_cand, 1e-6):.2f}<{tick.cfg.require_ewma_6h_spot_ratio:.2f}"
            if (ewma_spot_ratio_failed and ewma_apr >= eff_ewma_floor)
            else f"ewma={ewma_apr:.1f}%<{eff_ewma_floor:.1f}%"
        )
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=coin,
            venue=v,
            apr_pct=apr_cand,
            reason="ewma_gate",
            detail=ewma_detail,
            direction=cand_dir,
            short_hl=cand_short_hl,
            failed_gates=pre_failed,
        )
        return None
    soft_persistence_starter_used = False
    cand_soft_persist_scale = tick.eff_soft_persist_scale
    starter_roe_floor_pct = 0.0
    if persist_failed:
        cur_streak_val = streak_count(book.spread_streaks.get(s_key))
        is_thin_cex_venue = str(v).strip().lower() not in CEX_VENUES
        thin_venue_ewma_ok = (
            (not is_thin_cex_venue)
            or (not tick.cfg.soft_persistence_require_warmed_ewma_on_thin_venues)
            or (s_key in history.warmed_ewma_keys and ewma_apr >= tick.eff_soft_persist_hurdle_mult * venue_entry_apr)
        )
        soft_persist_base_ok = (
            tick.eff_soft_persist_enabled
            and len(book.positions) < tick.cfg.max_slots
            and cur_streak_val >= 1
            and (not ewma_failed)
            and (not basis_prem_failed)
            and (not defer_en)
            and thin_venue_ewma_ok
            and apr_cand >= tick.eff_soft_persist_hurdle_mult * venue_entry_apr
            and ewma_apr > 0.0
            and ((not tick.cfg.use_ewma_entry_gate) or ewma_apr >= eff_ewma_floor)
        )
        if soft_persist_base_ok:
            starter_roe_floor_pct = _resolve_soft_persistence_tier0_roe_floor_pct(
                book.eff_idle_apr_pct, tick.state_dir.parent
            )
            starter_eff_spread_pre = min(apr_cand, ewma_apr) if ewma_apr > 0.0 else apr_cand
            starter_locked_roe_pre = starter_eff_spread_pre * (max(float(tick.cfg.per_leg_leverage), 1.0) / 2.0)
            if starter_locked_roe_pre >= starter_roe_floor_pct:
                soft_persistence_starter_used = True
                if is_thin_cex_venue:
                    thin_scale = max(
                        0.05,
                        min(1.0, float(tick.cfg.soft_persistence_thin_venue_starter_scale)),
                    )
                    cand_soft_persist_scale = min(tick.eff_soft_persist_scale, thin_scale)
            else:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=coin,
                    venue=v,
                    apr_pct=starter_locked_roe_pre,
                    reason="roe_hurdle",
                    detail=f"soft_persistence_below_tier0_roe({starter_locked_roe_pre:.2f}%<{starter_roe_floor_pct:.2f}%)",
                    direction=cand_dir,
                    short_hl=cand_short_hl,
                    failed_gates=[*pre_failed, "roe_hurdle"],
                )
                return None
        else:
            persist_detail = (
                f"soft_persistence_thin_venue_unwarmed_ewma({v})"
                if (
                    tick.eff_soft_persist_enabled
                    and is_thin_cex_venue
                    and tick.cfg.soft_persistence_require_warmed_ewma_on_thin_venues
                    and not thin_venue_ewma_ok
                )
                else f"streak={cur_streak_val}<{req_streak}"
            )
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=coin,
                venue=v,
                apr_pct=apr_cand,
                reason="persistence",
                detail=persist_detail,
                direction=cand_dir,
                short_hl=cand_short_hl,
                failed_gates=pre_failed,
            )
            return None
    if basis_prem_failed:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=coin,
            venue=v,
            apr_pct=apr_cand,
            reason="basis_gate",
            detail=f"prem={hl_prem_bps:.1f}bps",
            direction=cand_dir,
            short_hl=cand_short_hl,
            failed_gates=pre_failed,
        )
        return None
    if defer_en:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=coin,
            venue=v,
            apr_pct=apr_cand,
            reason="timing_gate",
            detail=defer_en_rsn,
            direction=cand_dir,
            short_hl=cand_short_hl,
            failed_gates=pre_failed,
        )
        return None

    # Binance serves open interest one symbol at a time, so a quote may come without it: an unknown OI
    # must not pass the floor and the OI share cap as if it were large.
    if cex_cand_q is not None and oth_oi_missing and (venue_min_oi > 0.0 or tick.cfg.max_leg_oi_share > 0.0):
        if market.http_client is not None and v == "binance":
            oth_oi_usd = fetch_binance_open_interest_usd(market.http_client, cex_cand_q)
        if oth_oi_usd <= 0.0 or oth_oi_usd < venue_min_oi:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=coin,
                venue=v,
                apr_pct=apr_cand,
                reason="min_other_oi_usd",
                detail=(
                    f"min_other_oi_usd:{oth_oi_usd:.0f}<{venue_min_oi:.0f}" if oth_oi_usd > 0.0 else "other_oi_unknown"
                ),
                direction=cand_dir,
                short_hl=cand_short_hl,
                failed_gates=pre_failed,
            )
            return None

    return SpreadSignal(
        apr_cand=apr_cand,
        starter_roe_floor_pct=starter_roe_floor_pct,
        calendar_squeeze_used=calendar_squeeze_used,
        cand_dir=cand_dir,
        cand_short_hl=cand_short_hl,
        cand_soft_persist_scale=cand_soft_persist_scale,
        cex_interval_h_cand=cex_interval_h_cand,
        coin=coin,
        ewma_apr=ewma_apr,
        fast_track_ok=fast_track_ok,
        hl_cand_q=hl_cand_q,
        hl_oi_usd=hl_oi_usd,
        next_cex_ms_cand=next_cex_ms_cand,
        oth_oi_usd=oth_oi_usd,
        per_leg_leverage=max(tick.cfg.per_leg_leverage, 1.0),
        persistent_8h_squeeze_used=persistent_8h_squeeze_used,
        pre_mark_basis=pre_mark_basis,
        s_key=s_key,
        soft_persistence_starter_used=soft_persistence_starter_used,
        venue=v,
        venue_entry_apr=venue_entry_apr,
    )
