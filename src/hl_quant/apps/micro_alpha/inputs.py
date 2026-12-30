"""Inputs of the tick: snapshot, on-chain walls and live maps, then the ledger's positions and idle-cash yield."""

from __future__ import annotations

from typing import Any

from hl_quant.apps.micro_alpha.accounting import _compute_locked_margin_usd, _int_safe, _resolve_reserve_sweep_config
from hl_quant.apps.micro_alpha.context import MicroAlphaTick
from hl_quant.apps.micro_alpha.snapshot import _load_onchain_h2_clusters, _load_snapshot
from hl_quant.apps.micro_alpha.state import _sanitize_bounce_position, _sanitize_settlement_position
from hl_quant.autopilot.treasury import compute_treasury_auto_sweep
from hl_quant.common.num import as_float, opt_finite_float


def collect_inputs(tk: MicroAlphaTick) -> None:
    """Load the snapshot, merge the live rows into it and normalize every live map to upper-case coins."""
    live_bbo_source_by_coin = tk.live_bbo_source_by_coin
    live_bbo_spread_bps = tk.live_bbo_spread_bps
    live_candle_ranges = tk.live_candle_ranges
    live_funding_hourly_bps = tk.live_funding_hourly_bps
    live_funding_micro_rows = tk.live_funding_micro_rows
    live_impact_spread_bps = tk.live_impact_spread_bps
    live_marks = tk.live_marks
    live_oi_usd = tk.live_oi_usd
    onchain_snapshot_path = tk.onchain_snapshot_path
    settled_funding_hourly_bps = tk.settled_funding_hourly_bps
    snapshot = tk.snapshot
    snapshot_path = tk.snapshot_path
    state_dir = tk.state_dir
    ts_ms = tk.ts_ms
    snap_obs_ms, tk.clusters, tk.funding_micro = _load_snapshot(snapshot, snapshot_path, state_dir)
    tk.snap_obs_ms = snap_obs_ms
    if snapshot is None or onchain_snapshot_path is not None:
        oc_obs_ms, oc_clusters = _load_onchain_h2_clusters(
            state_dir,
            onchain_snapshot_path=onchain_snapshot_path,
            now_ms=ts_ms,
        )
        if oc_clusters:
            merged_clusters: dict[str, dict[str, Any]] = {}
            for c_row in tk.clusters:
                c_u = str(c_row.get("coin") or "").strip().upper()
                if c_u:
                    merged_clusters[c_u] = dict(c_row)
            for oc_row in oc_clusters:
                c_u = str(oc_row.get("coin") or "").strip().upper()
                if not c_u:
                    continue
                if c_u not in merged_clusters or oc_obs_ms >= snap_obs_ms:
                    merged_clusters[c_u] = dict(oc_row)
            tk.clusters = list(merged_clusters.values())
    candle_range_by_coin: dict[str, tuple[float, float]] = {}
    tk.candle_range_by_coin = candle_range_by_coin
    if isinstance(live_candle_ranges, dict):
        for cr_coin, cr_val in live_candle_ranges.items():
            c_u = str(cr_coin or "").strip().upper()
            if c_u and isinstance(cr_val, (tuple, list)) and len(cr_val) >= 2:
                lo_v = opt_finite_float(cr_val[0])
                hi_v = opt_finite_float(cr_val[1])
                if lo_v is not None and hi_v is not None and lo_v > 0.0 and hi_v >= lo_v:
                    candle_range_by_coin[c_u] = (lo_v, hi_v)
    live_micro_coins: set[str] = set()
    tk.live_micro_coins = live_micro_coins
    if isinstance(live_funding_micro_rows, list) and live_funding_micro_rows:
        merged_micro: dict[str, dict[str, Any]] = {}
        for f_row in tk.funding_micro:
            if isinstance(f_row, dict):
                c_u = str(f_row.get("coin") or "").strip().upper()
                if c_u:
                    merged_micro[c_u] = dict(f_row)
        for lr in live_funding_micro_rows:
            if isinstance(lr, dict):
                c_u = str(lr.get("coin") or "").strip().upper()
                if c_u:
                    merged_micro[c_u] = dict(lr)
                    live_micro_coins.add(c_u)
        if live_micro_coins:
            tk.funding_micro = list(merged_micro.values())
    has_live_micro_rows = bool(live_micro_coins)
    tk.has_live_micro_rows = has_live_micro_rows
    live_oi_map: dict[str, float] = {}
    tk.live_oi_map = live_oi_map
    if isinstance(live_oi_usd, dict):
        for k, v in live_oi_usd.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv > 0.0:
                live_oi_map[c_u] = fv
    live_bbo_map: dict[str, float] = {}
    tk.live_bbo_map = live_bbo_map
    if isinstance(live_bbo_spread_bps, dict):
        for k, v in live_bbo_spread_bps.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv >= 0.0:
                live_bbo_map[c_u] = fv
    live_impact_map: dict[str, float] = {}
    tk.live_impact_map = live_impact_map
    if isinstance(live_impact_spread_bps, dict):
        for k, v in live_impact_spread_bps.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv >= 0.0:
                live_impact_map[c_u] = fv
    live_bbo_source_map: dict[str, str] = {}
    tk.live_bbo_source_map = live_bbo_source_map
    if isinstance(live_bbo_source_by_coin, dict):
        for k, v in live_bbo_source_by_coin.items():
            c_u = str(k or "").strip().upper()
            sv = str(v or "").strip()
            if c_u and sv:
                live_bbo_source_map[c_u] = sv
    mark_by_coin: dict[str, float] = {}
    tk.mark_by_coin = mark_by_coin
    cluster_by_coin: dict[str, dict[str, Any]] = {}
    tk.cluster_by_coin = cluster_by_coin
    for c in tk.clusters:
        coin = str(c.get("coin") or "").strip().upper()
        px = as_float(c.get("mark_px"))
        if coin:
            cluster_by_coin[coin] = c
            if px > 0.0:
                mark_by_coin[coin] = px
    for f_row in tk.funding_micro:
        coin = str(f_row.get("coin") or "").strip().upper()
        px = as_float(f_row.get("mark_px"))
        if coin and px > 0.0 and coin not in mark_by_coin:
            mark_by_coin[coin] = px
    tk.has_live_marks = False
    live_mark_coins: set[str] = set()
    tk.live_mark_coins = live_mark_coins
    if isinstance(live_marks, dict):
        for lm_coin, lm_px in live_marks.items():
            c_u = str(lm_coin or "").strip().upper()
            px_v = as_float(lm_px)
            if c_u and px_v > 0.0:
                mark_by_coin[c_u] = px_v
                live_mark_coins.add(c_u)
                tk.has_live_marks = True

    snap_funding_bps_by_coin: dict[str, float] = {}
    tk.snap_funding_bps_by_coin = snap_funding_bps_by_coin
    for f_row in tk.funding_micro:
        c_u = str(f_row.get("coin") or "").strip().upper()
        if c_u and f_row.get("funding_hourly_bps") is not None:
            snap_funding_bps_by_coin[c_u] = as_float(f_row.get("funding_hourly_bps"))
    tk.has_live_funding = False
    live_funding_map: dict[str, float] = {}
    tk.live_funding_map = live_funding_map
    if isinstance(live_funding_hourly_bps, dict):
        for lf_coin, lf_bps in live_funding_hourly_bps.items():
            c_u = str(lf_coin or "").strip().upper()
            f_val = opt_finite_float(lf_bps)
            if c_u and f_val is not None:
                live_funding_map[c_u] = f_val
                tk.has_live_funding = True
    # Entry funding map merges empirical snapshot with pre-:00 live metaAndAssetCtxs funding;
    # post-:00 settlement exits NEVER use live_funding_map (which reflects the new hour's rate).
    entry_funding_bps_by_coin: dict[str, float] = {**snap_funding_bps_by_coin, **live_funding_map}
    tk.entry_funding_bps_by_coin = entry_funding_bps_by_coin
    settled_funding_map: dict[str, float] = {}
    tk.settled_funding_map = settled_funding_map
    if isinstance(settled_funding_hourly_bps, dict):
        for sf_coin, sf_bps in settled_funding_hourly_bps.items():
            c_u = str(sf_coin or "").strip().upper()
            sf_val = opt_finite_float(sf_bps)
            if c_u and sf_val is not None:
                settled_funding_map[c_u] = sf_val


def open_book(tk: MicroAlphaTick) -> None:
    """Read the positions, keep backups for the NAV guard, accrue the Tier-0 yield and zero the tick counters."""
    cfg = tk.cfg
    funding_micro = tk.funding_micro
    prev_ms = tk.prev_ms
    snap_obs_ms = tk.snap_obs_ms
    state = tk.state
    state_dir = tk.state_dir
    ts_ms = tk.ts_ms
    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    tk.dt_hours = dt_hours

    raw_positions = state.get("positions")
    tk.positions = (
        {str(k): _sanitize_bounce_position(v, cfg) for k, v in raw_positions.items() if isinstance(v, dict)}
        if isinstance(raw_positions, dict)
        else {}
    )
    positions_backup = {k: dict(v) for k, v in tk.positions.items()}
    tk.positions_backup = positions_backup
    raw_settlement = state.get("settlement_positions")
    tk.settlement_positions = (
        {str(k): _sanitize_settlement_position(v, cfg) for k, v in raw_settlement.items() if isinstance(v, dict)}
        if isinstance(raw_settlement, dict)
        else {}
    )
    settlement_backup = {k: dict(v) for k, v in tk.settlement_positions.items()}
    tk.settlement_backup = settlement_backup
    tk.coin_loss_cooldowns = {
        str(k).strip().upper(): _int_safe(v, 0)
        for k, v in (state.get("coin_loss_cooldown_until_ms") or {}).items()
        if str(k).strip() and _int_safe(v, 0) > ts_ms
    }
    coin_loss_cooldowns_backup = dict(tk.coin_loss_cooldowns)
    tk.coin_loss_cooldowns_backup = coin_loss_cooldowns_backup
    raw_seen = state.get("seen_settlement_keys")
    tk.seen_settlements = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
    seen_settlement_set: set[str] = set(tk.seen_settlements)
    tk.seen_settlement_set = seen_settlement_set
    seen_settlements_backup: list[str] = list(tk.seen_settlements)
    tk.seen_settlements_backup = seen_settlements_backup
    prev_snap_obs_ms = max(0, _int_safe(state.get("snapshot_observed_at_ms"), 0))
    tk.prev_snap_obs_ms = prev_snap_obs_ms
    fresh_snapshot = snap_obs_ms > prev_snap_obs_ms or prev_snap_obs_ms == 0
    tk.fresh_snapshot = fresh_snapshot

    # Tier-0 idle cash reserve sweep accrual (idempotent via last_idle_accrual_ms)
    has_open = bool((state.get("positions") or {}) or (state.get("settlement_positions") or {}))
    tk.has_open = has_open
    reserve_sweep_enabled, reserve_apr_pct = _resolve_reserve_sweep_config(state_dir, cfg, now_ms=ts_ms, has_open_positions=has_open)
    tk.reserve_sweep_enabled = reserve_sweep_enabled
    tk.reserve_apr_pct = reserve_apr_pct
    prev_equity_start = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    tk.prev_equity_start = prev_equity_start
    prev_swept = max(0.0, as_float(state.get("swept_treasury_usd"), as_float(state.get("pooled_treasury_usd"), 0.0)))
    tk.prev_swept = prev_swept
    locked_start = _compute_locked_margin_usd(tk.positions, tk.settlement_positions, cfg)
    open_cnt_start = sum(1 for p in tk.positions.values() if p.get("status") == "open") + len(tk.settlement_positions)
    last_idle_ms = max(0, _int_safe(state.get("last_idle_accrual_ms"), prev_ms)) or prev_ms
    tk.last_idle_ms = last_idle_ms
    idle_dt_hours = (
        max(0.0, min(dt_cap_h, (ts_ms - last_idle_ms) / 3_600_000.0))
        if (last_idle_ms > 0 and ts_ms > last_idle_ms)
        else 0.0
    )
    pre_sweep = compute_treasury_auto_sweep(
        prev_equity_start,
        locked_start,
        open_cnt_start,
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_treasury_usd=prev_swept,
        lending_apr_pct=reserve_apr_pct,
        dt_hours=idle_dt_hours,
        accrue_yield=(reserve_sweep_enabled and idle_dt_hours > 0.0 and reserve_apr_pct > 0.0),
    )
    tk.tick_reserve_yield_usd = pre_sweep.tick_idle_yield_usd if reserve_sweep_enabled else 0.0

    tk.tick_funding_usd = 0.0
    tk.tick_settlement_price_pnl_usd = 0.0
    tk.tick_settlement_capture_usd = 0.0
    tk.tick_hedge_pnl_usd = 0.0
    tk.tick_bounce_pnl_usd = 0.0
    tk.tick_costs_usd = 0.0
    tk.trade_rows = []
    tk.settlement_trades = 0
    tk.settlement_opened = 0
    tk.bounce_opened = 0
    tk.bounce_closed = 0
    closed_this_tick: set[str] = set()
    tk.closed_this_tick = closed_this_tick
    tk.closed_unhedged_betas = []
    tk.closed_returns_bps = list(state.get("closed_trade_returns_bps") or [])
    closed_returns_backup: list[float] = list(tk.closed_returns_bps)
    tk.closed_returns_backup = closed_returns_backup
    eff_settlement_maker_one_way_bps = (
        min(float(cfg.maker_fee_bps), 0.5 * float(cfg.settlement_alo_rt_cost_bps))
        if (cfg.settlement_use_maker_alo and cfg.settlement_alo_rt_cost_bps > 0.0)
        else float(cfg.maker_fee_bps)
    )
    tk.eff_settlement_maker_one_way_bps = eff_settlement_maker_one_way_bps

    micro_by_coin: dict[str, dict[str, Any]] = {
        str(r.get("coin") or "").strip().upper(): r
        for r in funding_micro
        if str(r.get("coin") or "").strip()
    }
    tk.micro_by_coin = micro_by_coin
