"""Opening new pairs: the candidate loop and the open of one pair."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.stat_arb.candidates import screen_candidate
from hl_quant.apps.stat_arb.context import Flow, StatArbCandidate, StatArbTick
from hl_quant.apps.stat_arb.execution import _quote_alo_pair_legs
from hl_quant.apps.stat_arb.sizing import assess_candidate, size_candidate
from hl_quant.common.num import as_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection


def open_pair(tk: StatArbTick, cand: StatArbCandidate, s: dict[str, Any]) -> Flow:
    """Quote both legs, net against open exposure, book the entry."""
    book_fetcher = tk.book_fetcher
    cfg = tk.cfg
    hl_q = tk.hl_q
    http_client = tk.http_client
    info_url = tk.info_url
    l2_books = tk.l2_books
    l2_cache = tk.l2_cache
    live_marks = tk.live_marks
    maker_fee_bps_by_coin = tk.maker_fee_bps_by_coin
    marks = tk.marks
    obs_utc = tk.obs_utc
    opened_this_tick = tk.opened_this_tick
    positions = tk.positions
    state = tk.state
    trade_rows = tk.trade_rows
    ts_ms = tk.ts_ms
    vol_stats_by_pair = tk.vol_stats_by_pair
    q_ent_a = q_ent_b = None
    eff_bps_a = eff_bps_b = cfg.one_way_cost_bps
    ent_slip_bps: list[float] = []
    if cfg.use_alo_maker:
        ent_side_a = "buy" if cand.sign_a > 0 else "sell"
        ent_side_b = "sell" if cand.sign_a > 0 else "buy"
        q_ent_a, q_ent_b, eff_bps_a, eff_bps_b = _quote_alo_pair_legs(
            s["coin_a"],
            s["coin_b"],
            ent_side_a,
            ent_side_b,
            cand.notional_a,
            cand.notional_b,
            marks=marks,
            hl_quotes=hl_q,
            l2_books=l2_books,
            book_fetcher=book_fetcher,
            http_client=http_client,
            live_marks_provided=(live_marks is not None),
            info_url=info_url,
            cfg=cfg,
            ts_ms=ts_ms,
            reduce_only=False,
            l2_cache=l2_cache,
            maker_fee_bps_by_coin=maker_fee_bps_by_coin,
            out_slippage_bps=ent_slip_bps,
        )
        if not (
            q_ent_a.post_only_safe
            and q_ent_b.post_only_safe
            and q_ent_a.halt_reason is None
            and q_ent_b.halt_reason is None
        ):
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="alo_post_only_unsafe",
                detail=f"{q_ent_a.halt_reason or ''}/{q_ent_b.halt_reason or ''}".strip("/"),
            )
            return Flow.SKIP

    net_by_coin: dict[str, float] = {}
    for op in positions.values():
        oa = str(op.get("coin_a") or "")
        ob = str(op.get("coin_b") or "")
        osign = as_float(op.get("sign_a"), 1.0)
        if oa:
            net_by_coin[oa] = net_by_coin.get(oa, 0.0) + osign * abs(as_float(op.get("notional_a_usd")))
        if ob:
            net_by_coin[ob] = net_by_coin.get(ob, 0.0) - osign * abs(as_float(op.get("notional_b_usd")))
    offset_a = min(cand.notional_a, max(0.0, -cand.sign_a * net_by_coin.get(s["coin_a"], 0.0)))
    offset_b = min(cand.notional_b, max(0.0, cand.sign_a * net_by_coin.get(s["coin_b"], 0.0)))
    fee_savings = round(offset_a * (eff_bps_a / 1e4) + offset_b * (eff_bps_b / 1e4), 4)
    entry_cost = max(0.0, cand.notional_a - offset_a) * (eff_bps_a / 1e4) + max(0.0, cand.notional_b - offset_b) * (eff_bps_b / 1e4)
    entry_slippage_usd = (
        max(0.0, cand.notional_a - offset_a) * (ent_slip_bps[0] / 1e4)
        + max(0.0, cand.notional_b - offset_b) * (ent_slip_bps[1] / 1e4)
        if (cfg.use_alo_maker and len(ent_slip_bps) == 2)
        else 0.0
    )
    if fee_savings > 0.0:
        state["cum_netted_fee_savings_usd"] = round(as_float(state.get("cum_netted_fee_savings_usd")) + fee_savings, 4)
    tk.tick_costs_usd += entry_cost
    tk.tick_slippage_usd += entry_slippage_usd
    tk.free_cash = round(tk.free_cash - cand.pair_margin - entry_cost, 4)
    v_stats_ent = vol_stats_by_pair.get(cand.pair_id) or {}
    positions[cand.pair_id] = {
        "pair": cand.pair_id,
        "coin_a": s["coin_a"],
        "coin_b": s["coin_b"],
        "cluster": cand.cand_cluster,
        "sign_a": cand.sign_a,
        "direction": f"Long {s['coin_a']} / Short {s['coin_b']}" if cand.sign_a > 0 else f"Short {s['coin_a']} / Long {s['coin_b']}",
        "notional_a_usd": cand.notional_a,
        "notional_b_usd": cand.notional_b,
        "vol_scale": cand.vol_scale,
        "entry_spread_vol": round(cand.spread_vol, 6),
        "entry_diff_vol": round(as_float(v_stats_ent.get("entry_diff_vol")), 6),
        "entry_hedge_beta": round(cand.hedge_beta, 4),
        "entry_hurst": round(float(cand.hurst_v), 4) if cand.hurst_v is not None else None,
        "entry_adf_tstat": round(float(cand.adf_val), 4) if cand.adf_val is not None else None,
        "entry_half_life_hours": round(float(cand.hl_val), 2) if cand.hl_val is not None else None,
        "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
        "tif": "Alo" if cfg.use_alo_maker else "Ioc",
        "entry_limit_px_a": round(float(q_ent_a.limit_px), 6) if q_ent_a is not None else None,
        "entry_limit_px_b": round(float(q_ent_b.limit_px), 6) if q_ent_b is not None else None,
        "used_l2_fallback": bool(q_ent_a.used_l2_fallback or q_ent_b.used_l2_fallback) if (q_ent_a and q_ent_b) else False,
        "margin_locked_usd": round(cand.pair_margin, 4),
        "entry_px_a": s["px_a"],
        "entry_px_b": s["px_b"],
        "last_px_a": s["px_a"],
        "last_px_b": s["px_b"],
        "entry_z": round(cand.z, 3),
        "entry_reversion_prob": cand.entry_reversion_prob,
        "entry_conf_scale": cand.entry_conf_scale,
        "effective_stop_z": (
            max(cfg.stop_z, round(abs(cand.z) + max(float(cfg.min_stop_z_distance), 0.85 if cand.hook_extended_entry else 0.0), 3))
            if (cand.hook_extended_entry or float(cfg.min_stop_z_distance) > 0.0)
            else cfg.stop_z
        ),
        "hook_extended_entry": cand.hook_extended_entry,
        "z_hook_partial_probe": cand.z_hook_partial_probe,
        "partial_probe_fraction": round(cand.z_hook_probe_frac, 4) if cand.z_hook_partial_probe else 1.0,
        "cum_cost_usd": round(entry_cost, 4),
        "cum_slippage_usd": round(entry_slippage_usd, 4),
        "cum_funding_usd": 0.0,
        "cum_pair_pnl_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "net_pnl_usd": round(-entry_cost, 4),
        "hours_held": 0.0,
        "opened_ms": ts_ms,
        "last_accrual_ms": ts_ms,
        "opened_at_utc": obs_utc,
    }
    opened_this_tick.append(cand.pair_id)
    trade_rows.append(
        {
            "tick_ms": ts_ms,
            "observed_at_utc": obs_utc,
            "action": "OPEN",
            "pair": cand.pair_id,
            "notional_usd": round(cand.eff_slot_ntl, 2),
            "vol_scale": cand.vol_scale,
            "cost_usd": round(entry_cost, 4),
            "slippage_usd": round(entry_slippage_usd, 4),
            "netted_fee_savings_usd": fee_savings,
            "final_net_pnl_usd": round(-entry_cost, 4),
            "paid_back": False,
            "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
            "tif": "Alo" if cfg.use_alo_maker else "Ioc",
            "entry_limit_px_a": round(float(q_ent_a.limit_px), 6) if q_ent_a is not None else None,
            "entry_limit_px_b": round(float(q_ent_b.limit_px), 6) if q_ent_b is not None else None,
            "used_l2_fallback": bool(q_ent_a.used_l2_fallback or q_ent_b.used_l2_fallback) if (q_ent_a and q_ent_b) else False,
            "reason": (
                f"z={cand.z:+.2f},z_hook_partial_probe({cand.z_hook_probe_frac:.0%})"
                if cand.z_hook_partial_probe
                else f"z={cand.z:+.2f}"
            ),
        }
    )
    return Flow.NEXT


def allocate_pairs(tk: StatArbTick) -> None:
    """4. Rank the signals and open new pairs on |z| >= entry_z (not on exit_only ticks or under the breaker)."""
    btc_vol_regime = tk.btc_vol_regime
    cfg = tk.cfg
    exit_only = stop_entries(tk.state, tk.state_dir, tk.ts_ms) or tk.exit_only
    positions = tk.positions
    retired_open_pair_ids = tk.retired_open_pair_ids
    signals = tk.signals
    ts_ms = tk.ts_ms
    # Prune expired cooldowns
    tk.pair_cooldowns_ms = {k: v for k, v in tk.pair_cooldowns_ms.items() if v > ts_ms}

    # 4. New Entries on |z| >= entry_z (skipped on intrahour exit_only risk/TP ticks and while the breaker is tripped)
    cur_eq = tk.free_cash + sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
    tk.cur_eq = cur_eq
    min_free = cur_eq * cfg.min_cash_buffer_share
    tk.min_free = min_free
    blacklisted_set = {str(p).strip().upper() for p in cfg.blacklisted_pairs if str(p).strip()}
    tk.blacklisted_set = blacklisted_set
    valid_14d_vols = sorted(
        float(sig_row.get("spread_vol_14d") or sig_row.get("std_log_ratio") or 0.0)
        for sig_row in signals
        if sig_row.get("pair") not in retired_open_pair_ids
        and float(sig_row.get("spread_vol_14d") or sig_row.get("std_log_ratio") or 0.0) > 1e-8
    )
    median_uni_vol = (
        float(np.median(valid_14d_vols))
        if valid_14d_vols
        else float(cfg.target_spread_vol)
    )
    tk.median_uni_vol = median_uni_vol
    ranked = (
        []
        if exit_only
        else sorted(
            (s for s in signals if s["zscore"] is not None and s["pair"] not in retired_open_pair_ids),
            key=lambda r: -abs(float(r["zscore"])),
        )
    )
    tk.ranked = ranked
    tk.eff_entry_z = float(cfg.entry_z)
    if cfg.enable_vol_adaptive_entry_z:
        lo_z = max(0.5, float(cfg.vol_adaptive_entry_z_min))
        hi_z = max(lo_z, float(cfg.vol_adaptive_entry_z_max))
        tk.eff_entry_z = max(
            lo_z,
            min(hi_z, float(cfg.entry_z) * math.sqrt(max(0.25, float(btc_vol_regime)))),
        )

    for s in ranked:
        cand = StatArbCandidate()
        flow = Flow.NEXT
        for step in STEPS:
            flow = step(tk, cand, s)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


# Former body of the loop, in order; each step returns ``Flow``.
STEPS = (screen_candidate, assess_candidate, size_candidate, open_pair,)
