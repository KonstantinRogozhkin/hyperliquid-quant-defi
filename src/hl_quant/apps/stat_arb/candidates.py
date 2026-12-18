"""Entry gates of one candidate pair before the model and sizing checks."""

from __future__ import annotations

from typing import Any

from hl_quant.apps.stat_arb.config import pair_cluster
from hl_quant.apps.stat_arb.context import Flow, StatArbCandidate, StatArbTick
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.hl_hip3_builder_arb import is_hip3_underlying_off_hours


def screen_candidate(tk: StatArbTick, cand: StatArbCandidate, s: dict[str, Any]) -> Flow:
    """Slots, cooldown, blacklist, OI / impact, off-hours, cluster and coin caps, z bands, hook, drift and breakout filters."""
    blacklisted_set = tk.blacklisted_set
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    eff_entry_z = tk.eff_entry_z
    hl_q = tk.hl_q
    pair_cooldowns_ms = tk.pair_cooldowns_ms
    positions = tk.positions
    state = tk.state
    ts_ms = tk.ts_ms
    if len(positions) >= cfg.max_slots:
        return Flow.STOP
    cand.pair_id = s["pair"]
    cand.z = float(s["zscore"])
    if cand.pair_id in positions or cand.pair_id in closed_this_tick or abs(cand.z) < eff_entry_z:
        return Flow.SKIP
    if cand.pair_id.strip().upper() in blacklisted_set:
        record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=0.0, reason="blacklisted_pair", detail=cand.pair_id)
        return Flow.SKIP
    if hl_q and (cfg.min_pair_oi_usd > 0.0 or cfg.max_pair_impact_spread_bps > 0.0):
        qa_liq = hl_q.get(s["coin_a"])
        qb_liq = hl_q.get(s["coin_b"])
        if qa_liq is not None and qb_liq is not None:
            min_oi = min(as_float(getattr(qa_liq, "oi_usd", 0.0)), as_float(getattr(qb_liq, "oi_usd", 0.0)))
            sp_a = opt_finite_float(getattr(qa_liq, "spread_bps", None))
            sp_b = opt_finite_float(getattr(qb_liq, "spread_bps", None))
            max_sp = max(sp_a or 0.0, sp_b or 0.0) if (sp_a is not None or sp_b is not None) else 0.0
            if cfg.min_pair_oi_usd > 0.0 and min_oi < cfg.min_pair_oi_usd:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.pair_id,
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="min_oi",
                    detail=f"min_oi=${min_oi/1e6:.2f}M<${cfg.min_pair_oi_usd/1e6:.2f}M",
                )
                return Flow.SKIP
            if cfg.max_pair_impact_spread_bps > 0.0 and max_sp > cfg.max_pair_impact_spread_bps:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.pair_id,
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="l2_slippage",
                    detail=f"impact_sp={max_sp:.1f}bps>{cfg.max_pair_impact_spread_bps:.1f}bps",
                )
                return Flow.SKIP
    if cfg.respect_hip3_off_hours and (
        (":" in s["coin_a"] and is_hip3_underlying_off_hours(s["coin_a"].split(":", 1)[-1], ts_ms))
        or (":" in s["coin_b"] and is_hip3_underlying_off_hours(s["coin_b"].split(":", 1)[-1], ts_ms))
    ):
        record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hip3", apr_pct=0.0, reason="hip3_off_hours", detail="underlying_off_hours")
        return Flow.SKIP
    cand.cand_cluster = str(s.get("cluster") or pair_cluster(s["coin_a"], s["coin_b"]))
    if cfg.max_pairs_per_cluster > 0:
        open_in_cluster = sum(
            1
            for op in positions.values()
            if isinstance(op, dict)
            and str(op.get("cluster") or pair_cluster(str(op.get("coin_a") or ""), str(op.get("coin_b") or "")))
            == cand.cand_cluster
        )
        if open_in_cluster >= cfg.max_pairs_per_cluster:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="slot_cap",
                detail=f"cluster_cap({cand.cand_cluster}:{open_in_cluster}/{cfg.max_pairs_per_cluster})",
            )
            return Flow.SKIP
    if cfg.max_pairs_per_coin > 0:
        ca_u = str(s["coin_a"]).upper()
        cb_u = str(s["coin_b"]).upper()
        ca_cnt = sum(
            1
            for op in positions.values()
            if isinstance(op, dict)
            and (str(op.get("coin_a") or "").upper() == ca_u or str(op.get("coin_b") or "").upper() == ca_u)
        )
        cb_cnt = sum(
            1
            for op in positions.values()
            if isinstance(op, dict)
            and (str(op.get("coin_a") or "").upper() == cb_u or str(op.get("coin_b") or "").upper() == cb_u)
        )
        if ca_cnt >= cfg.max_pairs_per_coin or cb_cnt >= cfg.max_pairs_per_coin:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="slot_cap",
                detail=f"coin_cap({ca_u}:{ca_cnt},{cb_u}:{cb_cnt}/{cfg.max_pairs_per_coin})",
            )
            return Flow.SKIP
    if cfg.min_take_profit_roe_bps > 0.0:
        est_conv_bps = max(0.0, (abs(cand.z) - cfg.exit_z) * float(s.get("std_log_ratio") or 0.0) * 1e4)
        if est_conv_bps < cfg.min_take_profit_roe_bps:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="roe_hurdle",
                detail=f"est_conv={est_conv_bps:.1f}bps<{cfg.min_take_profit_roe_bps:.1f}",
            )
            return Flow.SKIP
    if ts_ms < int(pair_cooldowns_ms.get(cand.pair_id, 0) or 0):
        record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=0.0, reason="cooldown", detail=f"z={cand.z:+.2f}")
        return Flow.SKIP
    eff_max_entry_z = (
        max(cfg.max_entry_z, cfg.hook_confirmed_max_entry_z)
        if (cfg.require_z_hook_confirmation and cfg.max_entry_z > 0.0 and cfg.hook_confirmed_max_entry_z > cfg.max_entry_z)
        else cfg.max_entry_z
    )
    if eff_max_entry_z > 0.0 and abs(cand.z) >= eff_max_entry_z:
        record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=0.0, reason="spread_gate", detail=f"max_z={cand.z:+.2f}")
        return Flow.SKIP
    cand.hook_extended_entry = bool(
        cfg.require_z_hook_confirmation
        and cfg.max_entry_z > 0.0
        and cfg.hook_confirmed_max_entry_z > cfg.max_entry_z
        and abs(cand.z) >= cfg.max_entry_z
    )
    if cfg.enable_vol_normalized_drift_filter and cfg.max_drift_divergence_z > 0.0:
        dz_val = s.get("drift_divergence_z")
        if dz_val is not None:
            if float(dz_val) > cfg.max_drift_divergence_z:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.pair_id,
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="drift_divergence",
                    detail=f"drift_z={float(dz_val):.2f}>{cfg.max_drift_divergence_z:.2f}",
                )
                return Flow.SKIP
        elif cfg.max_drift_divergence_ann_pct > 0.0:
            dd_ann = s.get("drift_divergence_ann_pct")
            if dd_ann is not None and float(dd_ann) > cfg.max_drift_divergence_ann_pct:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.pair_id,
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="drift_divergence",
                    detail=f"drift_diff={float(dd_ann):.1f}%>{cfg.max_drift_divergence_ann_pct:.1f}%",
                )
                return Flow.SKIP
    elif cfg.max_drift_divergence_ann_pct > 0.0:
        dd_ann = s.get("drift_divergence_ann_pct")
        if dd_ann is not None and float(dd_ann) > cfg.max_drift_divergence_ann_pct:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="drift_divergence",
                detail=f"drift_diff={float(dd_ann):.1f}%>{cfg.max_drift_divergence_ann_pct:.1f}%",
            )
            return Flow.SKIP
    cand.z_hook_partial_probe = False
    cand.z_hook_probe_frac = 1.0
    if cfg.require_z_hook_confirmation:
        prev_z_sig = opt_finite_float(s.get("prev_zscore"))
        eff_probe_frac = max(0.0, min(0.90, float(cfg.partial_entry_on_unconfirmed_z_hook_fraction)))
        eff_probe_min_z = max(float(eff_entry_z), float(cfg.partial_entry_min_abs_z))
        can_partial_probe = (
            eff_probe_frac > 0.0
            and (not cand.hook_extended_entry)
            and abs(cand.z) >= eff_probe_min_z
        )
        if prev_z_sig is None or (prev_z_sig * cand.z) <= 0.0:
            if can_partial_probe:
                cand.z_hook_partial_probe = True
                cand.z_hook_probe_frac = eff_probe_frac
            else:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=cand.pair_id,
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="z_hook_unconfirmed",
                    detail=f"z={cand.z:+.2f},prev={prev_z_sig}",
                )
                return Flow.SKIP
        else:
            z_accel = abs(cand.z) - abs(prev_z_sig)
            if z_accel > float(cfg.max_entry_z_accel) + 1e-9:
                if can_partial_probe:
                    cand.z_hook_partial_probe = True
                    cand.z_hook_probe_frac = eff_probe_frac
                else:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=cand.pair_id,
                        venue="hyperliquid",
                        apr_pct=0.0,
                        reason="z_hook_unconfirmed",
                        detail=f"z={cand.z:+.2f},prev={prev_z_sig:+.2f},d|z|={z_accel:+.2f}>{cfg.max_entry_z_accel:.2f}",
                    )
                    return Flow.SKIP
    if cfg.enable_breakout_divergence_filter and cfg.max_leg_breakout_z > 0.0:
        b_za = float(s.get("breakout_z_a") or 0.0)
        b_zb = float(s.get("breakout_z_b") or 0.0)
        # Block fading any leg experiencing an adverse directional momentum or
        # liquidation breakout (without requiring the hedge leg to be completely flat).
        adverse_leg_breakout = (
            (cand.z > 0.0 and (b_za >= cfg.max_leg_breakout_z or b_zb <= -cfg.max_leg_breakout_z))
            or (cand.z < 0.0 and (b_za <= -cfg.max_leg_breakout_z or b_zb >= cfg.max_leg_breakout_z))
        )
        if adverse_leg_breakout:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="momentum_breakout",
                detail=f"leg_z=({b_za:+.2f},{b_zb:+.2f})",
            )
            return Flow.SKIP
    return Flow.NEXT
