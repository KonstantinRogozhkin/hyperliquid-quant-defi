"""Cross-DEX entry allocation: candidate pool, slot rotation and opening the admitted pairs."""

from __future__ import annotations

import functools
import math
from typing import Any

import pandas as pd

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cross_dex.admission import admit_entry
from hl_quant.apps.cross_dex.candidates import screen_candidate
from hl_quant.apps.cross_dex.closing import close_position
from hl_quant.apps.cross_dex.context import CrossDexTick, EntryPlan, SpreadBook
from hl_quant.apps.cross_dex.pricing import _estimate_exit_cost_usd, _other_supports_maker_alo
from hl_quant.apps.cross_dex.sizing import size_entry
from hl_quant.apps.cross_dex.state import _is_underwater_rotatable_pos, _rotation_excess_carry_usd
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.common.num import as_float


def _has_rotatable_slot(tick: CrossDexTick, tier0_bench_rot: float) -> bool:
    cfg = tick.cfg
    positions = tick.positions
    for p in positions.values():
        if p.get("split_margin_leg_liquidated"):
            continue
        if bool(p.get("payback_achieved")):
            return True
        if cfg.enable_underwater_slot_rotation and _is_underwater_rotatable_pos(
            p,
            tier0_apr_pct=tier0_bench_rot,
            default_slot_usd=cfg.slot_notional_usd,
            default_lev=cfg.per_leg_leverage,
            min_hold_h=cfg.underwater_rotate_min_hold_hours,
        ):
            return True
    return False


def open_pair(tick: CrossDexTick, plan: EntryPlan, opened_coins: list[str]) -> None:
    """Book an admitted pair: position, estimated exit cost, OPEN trade row and the entry cost."""
    cfg = tick.cfg
    ts_ms = tick.ts_ms
    eff_soft_persist_scale = tick.eff_soft_persist_scale
    positions = tick.positions
    trade_rows = tick.trade_rows
    sig = plan.sig
    sz = plan.sz
    h = sig.h
    oth = sig.oth
    coin = sig.coin
    other_dex = sig.other_dex
    direction = sig.direction
    short_hl = sig.short_hl
    spread_apr = sig.spread_apr
    ewma_apr = sig.ewma_apr
    streak = sig.streak
    combo_streak = sig.combo_streak
    mark_basis_dir = sig.mark_basis_dir
    soft_persistence_starter_used = sig.soft_persistence_starter_used
    eff_clip_usd = sz.eff_clip_usd
    maker_first_leg = sz.maker_first_leg
    concave_slice_count = sz.concave_slice_count
    concave_child_clip_usd = sz.concave_child_clip_usd
    concave_exec_sec = sz.concave_exec_sec
    l2_slip = plan.l2_slip
    exec_basis = plan.exec_basis
    book_mid_basis = plan.book_mid_basis
    credited_basis = plan.credited_basis
    one_way_fee = plan.one_way_fee
    is_h1_combo = plan.is_h1_combo
    entry_tif = plan.entry_tif
    entry_hl_limit_px = plan.entry_hl_limit_px
    entry_other_limit_px = plan.entry_other_limit_px
    entry_alo_post_only_safe = plan.entry_alo_post_only_safe
    entry_alo_fill_prob = plan.entry_alo_fill_prob
    exec_slip_bps = plan.exec_slip_bps
    entry_cost_bps = plan.entry_cost_bps
    be_hours = plan.be_hours
    expected_hl_h = plan.expected_hl_h
    hl_to_be_ratio = plan.hl_to_be_ratio

    entry_type = "basis_carry_combo" if is_h1_combo else "carry_persistent"
    entry_cost_usd = eff_clip_usd * entry_cost_bps * 1e-4
    tick.tick_costs_usd += entry_cost_usd
    pair_margin_locked = round(2.0 * eff_clip_usd / max(cfg.per_leg_leverage, 1.0), 4)
    raw_other_sym = str(getattr(oth, "raw_symbol", "") or "").strip()
    other_market_id = (
        (raw_other_sym.split(":", 1)[-1].strip() if ":" in raw_other_sym else raw_other_sym)
        if other_dex == "lighter"
        else ""
    )
    positions[coin] = {
        "coin": coin,
        "raw_hl_symbol": h.raw_symbol,
        "other_dex": other_dex,
        "raw_other_symbol": raw_other_sym or None,
        "entry_type": entry_type,
        "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
        "slot_scale": round(eff_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
        "direction": direction,
        "hl_sign": -1.0 if short_hl else 1.0,
        "leg_notional_usd": eff_clip_usd,
        "hl_qty": round(eff_clip_usd / h.mark_px, 8) if h.mark_px > 0 else 0.0,
        "other_qty": round(eff_clip_usd / oth.mark_px, 8) if oth.mark_px > 0 else 0.0,
        "hl_notional_usd": round(eff_clip_usd, 2),
        "other_notional_usd": round(eff_clip_usd, 2),
        "per_leg_leverage": cfg.per_leg_leverage,
        "margin_locked_usd": pair_margin_locked,
        "maker_first_leg": maker_first_leg,
        "opened_ms": ts_ms,
        "last_accrual_ms": ts_ms,
        "hours_held": 0.0,
        "entry_hl_px": h.mark_px,
        "entry_other_px": oth.mark_px,
        "last_hl_px": h.mark_px,
        "last_other_px": oth.mark_px,
        "entry_spread_apr_pct": spread_apr,
        "live_spread_apr_pct": spread_apr,
        "ewma_24h_apr_at_entry": round(float(ewma_apr), 4),
        "ewma_spread_apr_pct": round(float(ewma_apr), 4),
        "execution_tif": entry_tif,
        "limit_px": entry_hl_limit_px if entry_hl_limit_px is not None else entry_other_limit_px,
        "entry_hl_limit_px": entry_hl_limit_px,
        "entry_other_limit_px": entry_other_limit_px,
        "post_only_safe": entry_alo_post_only_safe,
        "entry_alo_fill_prob": entry_alo_fill_prob,
        "entry_l2_slip_bps": round(l2_slip, 2),
        "entry_exec_slip_bps": round(exec_slip_bps, 4),
        "concave_slice_count": int(concave_slice_count),
        "concave_child_clip_usd": round(concave_child_clip_usd, 2),
        "concave_exec_sec": round(concave_exec_sec, 1),
        "entry_one_way_fee_bps": round(one_way_fee, 4),
        "entry_exec_basis_bps": round(exec_basis, 2),
        "entry_book_mid_basis_bps": round(book_mid_basis, 2),
        "entry_credited_basis_bps": round(credited_basis, 2),
        "live_mark_basis_bps": round(mark_basis_dir, 2),
        "entry_breakeven_hours": round(be_hours, 1),
        "entry_expected_half_life_hours": round(expected_hl_h, 2),
        "entry_hl_to_breakeven_ratio": round(hl_to_be_ratio, 3),
        "entry_cost_usd": round(entry_cost_usd, 4),
        "cum_cost_usd": round(entry_cost_usd, 4),
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": round(-entry_cost_usd, 4),
        "payback_achieved": False,
        "persistence_streak": streak,
        "combo_persistence_streak": combo_streak,
        "other_funding_interval_hours": round(
            float(
                getattr(oth, "funding_interval_h", None)
                or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
            ),
            2,
        ),
        "other_next_funding_ms": int(getattr(oth, "next_funding_ms", 0) or 0),
        "discrete_other_settlement": bool(
            other_dex in {"aster", "grvt", "variational"}
            and float(
                getattr(oth, "funding_interval_h", None)
                or (8.0 if other_dex in {"aster", "grvt"} else 1.0)
            )
            > 1.0
        ),
        "last_other_funding_rate_h": as_float(oth.funding_rate_h, 0.0),
    }
    if other_dex == "lighter":
        positions[coin]["entry_lt_px"] = oth.mark_px  # legacy alias (Lighter only)
        positions[coin]["last_lt_px"] = oth.mark_px
        if other_market_id.isdigit():
            positions[coin]["other_market_id"] = other_market_id
    est_exit = _estimate_exit_cost_usd(
        cfg, other_dex, eff_clip_usd, eff_clip_usd, positions[coin]
    )
    positions[coin]["est_exit_cost_usd"] = round(est_exit, 4)
    positions[coin]["liquidation_net_pnl_usd"] = round(-entry_cost_usd - est_exit, 4)
    opened_coins.append(f"{coin}@{other_dex}")
    hl_lim_valid = (
        float(entry_hl_limit_px)
        if (
            entry_hl_limit_px is not None
            and math.isfinite(float(entry_hl_limit_px))
            and float(entry_hl_limit_px) > 0.0
        )
        else None
    )
    oth_lim_valid = (
        float(entry_other_limit_px)
        if (
            entry_other_limit_px is not None
            and math.isfinite(float(entry_other_limit_px))
            and float(entry_other_limit_px) > 0.0
        )
        else None
    )
    if entry_tif == "Alo":
        hl_mark_fb = as_float(h.mark_px, 0.0)
        oth_mark_fb = as_float(oth.mark_px, 0.0)
        trade_hl_limit_px = hl_lim_valid if hl_lim_valid is not None else (hl_mark_fb if hl_mark_fb > 0.0 else None)
        trade_other_limit_px = (
            oth_lim_valid if oth_lim_valid is not None else (oth_mark_fb if oth_mark_fb > 0.0 else None)
        )
        trade_limit_px = (
            hl_lim_valid
            if hl_lim_valid is not None
            else (
                oth_lim_valid
                if oth_lim_valid is not None
                else (trade_hl_limit_px if trade_hl_limit_px is not None else trade_other_limit_px)
            )
        )
    else:
        trade_hl_limit_px = hl_lim_valid
        trade_other_limit_px = oth_lim_valid
        trade_limit_px = hl_lim_valid if hl_lim_valid is not None else oth_lim_valid
    trade_rows.append(
        {
            "ts_ms": ts_ms,
            "action": "OPEN",
            "coin": coin,
            "other_dex": other_dex,
            "entry_type": entry_type,
            "entry_mode": "soft_persistence_starter" if soft_persistence_starter_used else "standard",
            "slot_scale": round(eff_soft_persist_scale, 4) if soft_persistence_starter_used else 1.0,
            "execution_tif": entry_tif,
            "limit_px": trade_limit_px,
            "entry_hl_limit_px": trade_hl_limit_px,
            "entry_other_limit_px": trade_other_limit_px,
            "post_only_safe": entry_alo_post_only_safe,
            "direction": direction,
            "short_hl": bool(short_hl),
            "leg_notional_usd": eff_clip_usd,
            "spread_apr_pct": spread_apr,
            "l2_slip_bps": round(l2_slip, 2),
            "cost_usd": round(entry_cost_usd, 4),
            "hours_held": 0.0,
            "final_net_pnl_usd": round(-entry_cost_usd, 4),
        }
    )


def allocate_pairs(
    tick: CrossDexTick,
    *,
    all_opps: pd.DataFrame,
    exit_blacklist: frozenset[str],
    spreads: SpreadBook,
) -> tuple[list[str], dict[str, int]]:
    """Walk the candidate pool; open admitted pairs into free or rotated-out slots. Returns (opened, gated stats)."""
    cfg = tick.cfg
    exit_only = stop_entries(tick.state, tick.state_dir, tick.ts_ms) or tick.exit_only
    nav_guard_triggered = tick.nav_guard_triggered
    eff_idle_apr_pct = tick.eff_idle_apr_pct
    positions = tick.positions
    opened_coins: list[str] = []
    gated_stats = {
        "skipped_persistence": 0,
        "skipped_l2_slip": 0,
        "skipped_basis": 0,
        "skipped_breakeven": 0,
        "skipped_half_life": 0,
        "skipped_alo_safety": 0,
        "skipped_basis_source": 0,
        "skipped_7d_stability": 0,
        "skipped_ewma": 0,
        "skipped_premium_contradiction": 0,
        "skipped_oi": 0,
    }
    stability_cache: dict[str, tuple[float, float] | None] = {}
    tier0_bench_rot = (
        float(cfg.reserve_benchmark_apr_pct)
        if cfg.reserve_benchmark_apr_pct > 0.0
        else (eff_idle_apr_pct if eff_idle_apr_pct > 0.0 else 10.42)
    )

    if (
        not exit_only
        and not nav_guard_triggered
        and not all_opps.empty
        and (len(positions) < cfg.max_slots or _has_rotatable_slot(tick, tier0_bench_rot))
    ):
        # Check top 30 candidates by spread UNIONED with any H1-combo candidates with strong favorable basis
        min_scan_apr = min(cfg.entry_apr_pct, cfg.combo_min_apr_pct) if cfg.enable_basis_carry_combo else cfg.entry_apr_pct
        elig_opps = all_opps[all_opps["spread_apr_pct"] >= min_scan_apr]
        top30 = elig_opps.head(30)
        if cfg.enable_basis_carry_combo and "favorable_basis_bps" in elig_opps.columns:
            combo_cands = elig_opps[
                (elig_opps["spread_apr_pct"] >= cfg.combo_min_apr_pct)
                & (elig_opps["favorable_basis_bps"] >= (cfg.combo_min_exec_basis_bps - 2.0))
            ]
            pool = pd.concat([top30, combo_cands], ignore_index=False)
            pool = pool[~pool.index.duplicated(keep="first")]
        else:
            pool = top30

        for r in pool.itertuples(index=False):
            if len(positions) >= cfg.max_slots and not _has_rotatable_slot(tick, tier0_bench_rot):
                break
            sig = screen_candidate(tick, r, exit_blacklist=exit_blacklist, spreads=spreads, gated_stats=gated_stats)
            if sig is None:
                continue
            sz = size_entry(tick, sig, gated_stats)
            if sz is None:
                continue
            plan = admit_entry(tick, sig, sz, gated_stats=gated_stats, stability_cache=stability_cache, spreads=spreads)
            if plan is None:
                continue
            coin = sig.coin
            spread_apr = sig.spread_apr
            streak = sig.streak
            soft_persistence_starter_used = sig.soft_persistence_starter_used
            eff_clip_usd = sz.eff_clip_usd
            entry_cost_bps = plan.entry_cost_bps
            disc = plan.disc

            if len(positions) >= cfg.max_slots:
                cand_streak_confirmed = streak >= 2 and (not soft_persistence_starter_used)
                rotatable_cands: list[tuple[str, dict[str, Any], bool]] = []
                for c_k, c_p in positions.items():
                    if c_p.get("split_margin_leg_liquidated"):
                        continue
                    is_uw_slot = bool(
                        cfg.enable_underwater_slot_rotation
                        and _is_underwater_rotatable_pos(
                            c_p,
                            tier0_apr_pct=tier0_bench_rot,
                            default_slot_usd=cfg.slot_notional_usd,
                            default_lev=cfg.per_leg_leverage,
                            min_hold_h=cfg.underwater_rotate_min_hold_hours,
                        )
                    )
                    if bool(c_p.get("payback_achieved")) or (is_uw_slot and cand_streak_confirmed):
                        rotatable_cands.append((c_k, c_p, is_uw_slot))
                if not rotatable_cands:
                    if not _has_rotatable_slot(tick, tier0_bench_rot):
                        break
                    continue

                idle_apr_frac = max(0.0, float(eff_idle_apr_pct)) / 100.0

                worst_coin, worst_pos, worst_is_underwater = min(
                    rotatable_cands,
                    key=functools.partial(_rotation_excess_carry_usd, cfg=cfg, disc=disc, idle_apr_frac=idle_apr_frac),
                )
                old_leg_ntl = max(
                    1.0, float(worst_pos.get("leg_notional_usd", cfg.slot_notional_usd) or cfg.slot_notional_usd)
                )
                old_apr = float(worst_pos.get("live_spread_apr_pct", 0.0) or 0.0)
                uplift_apr = spread_apr - old_apr
                worst_dex = str(worst_pos.get("other_dex") or "lighter")
                old_margin_locked = float(
                    worst_pos.get("margin_locked_usd")
                    or (
                        2.0
                        * old_leg_ntl
                        / max(float(worst_pos.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
                    )
                )
                new_pair_margin = 2.0 * eff_clip_usd / max(cfg.per_leg_leverage, 1.0)
                margin_delta = old_margin_locked - new_pair_margin
                old_annual_carry_usd = old_leg_ntl * (old_apr * (1.0 - disc) / 100.0)
                new_annual_carry_usd = (
                    eff_clip_usd * (spread_apr * (1.0 - disc) / 100.0) + margin_delta * idle_apr_frac
                )
                net_annual_uplift_usd = new_annual_carry_usd - old_annual_carry_usd
                worst_other_alo = bool(
                    cfg.use_alo_maker_active
                    and cfg.use_other_maker_alo
                    and _other_supports_maker_alo(worst_dex)
                )
                min_exit_slip_bps = 0.0 if worst_other_alo else 2.0
                old_exit_cost_usd = max(
                    _estimate_exit_cost_usd(cfg, worst_dex, old_leg_ntl, old_leg_ntl, worst_pos),
                    old_leg_ntl
                    * (
                        cfg.eff_hl_fee_bps
                        + cfg.other_fee_bps(worst_dex, is_maker=worst_other_alo)
                        + min_exit_slip_bps
                    )
                    * 1e-4,
                )
                new_entry_cost_usd = eff_clip_usd * entry_cost_bps * 1e-4
                switch_cost_usd = old_exit_cost_usd + new_entry_cost_usd
                switch_be_h = lc.switch_payback_hours(
                    switch_cost_usd=switch_cost_usd, net_annual_uplift_usd=net_annual_uplift_usd
                )
                use_underwater_rot = bool(worst_is_underwater and cand_streak_confirmed)
                eff_sw_max_pb_h = min(24.0, float(cfg.switch_max_payback_hours)) if cfg.switch_max_payback_hours > 0 else 24.0
                if use_underwater_rot:
                    min_uw_rot_uplift = min(float(cfg.switch_uplift_apr_pct), 12.0)
                    if (
                        float(worst_pos.get("hours_held") or 0.0) < float(cfg.underwater_rotate_min_hold_hours)
                        or uplift_apr < min_uw_rot_uplift
                        or spread_apr <= tier0_bench_rot
                        or net_annual_uplift_usd <= 0.0
                        or switch_be_h > eff_sw_max_pb_h
                    ):
                        continue
                elif (
                    (not bool(worst_pos.get("payback_achieved")))
                    or uplift_apr < cfg.switch_uplift_apr_pct
                    or net_annual_uplift_usd <= 0.0
                    or switch_be_h > eff_sw_max_pb_h
                ):
                    continue
                sw_reason = (
                    f"opportunity_switch(+{uplift_apr:.1f}%->{coin},underwater)"
                    if (use_underwater_rot and not bool(worst_pos.get("payback_achieved")))
                    else f"opportunity_switch(+{uplift_apr:.1f}%->{coin})"
                )
                if not close_position(tick, worst_coin, sw_reason):
                    continue

            open_pair(tick, plan, opened_coins)
    return opened_coins, gated_stats
