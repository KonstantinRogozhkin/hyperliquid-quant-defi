"""Idempotent paper tick engine for HIP-3 TradFi equity perps maker-only MM (AdverseGuard model)."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from hl_quant.apps.hip3_tradfi_mm.config import HL_INFO_URL, Hip3TradfiMmConfig
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.data.uw_feed import check_earnings_blackout, load_uw_snapshot
from hl_quant.domain.instruments import classify_ny_tradfi_session

_NY_TZ = ZoneInfo("America/New_York")
HOURS_PER_YEAR = 8_760.0


def _base_symbol(sym: str) -> str:
    return str(sym or "").split(":", 1)[-1].strip().upper()


def _utc_label(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def classify_ny_session(ts_ms: int) -> str:
    """Classify timestamp into US equity market session via canonical domain calendar."""
    raw = str(classify_ny_tradfi_session(ts_ms) or "").upper()
    if "WEEKEND" in raw:
        return "WEEKEND"
    if "REGULAR" in raw:
        return "US_REGULAR"
    if "PRE" in raw:
        return "US_PREMARKET"
    if "MAINT" in raw:
        return "US_MAINTENANCE"
    return "US_AFTERHOURS"


def _is_friday_pre_weekend_flatten(ts_ms: int) -> bool:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=_NY_TZ)
    mins = dt.hour * 60 + dt.minute
    # 19:00 - 20:00 ET Friday. The job ticks once an hour (:28), so a window shorter than an hour is never hit.
    return dt.weekday() == 4 and 1140 <= mins < 1200


def compute_microprice_skew(book: dict[str, Any]) -> tuple[float, float, float]:
    """Return ``(mid_px, spread_bps, imbalance)`` from a Hyperliquid L2 snapshot."""
    levels = book.get("levels") or [[], []]
    bids = levels[0] if len(levels) > 0 else []
    asks = levels[1] if len(levels) > 1 else []
    if not bids or not asks:
        return 0.0, 0.0, 0.0
    b_px = as_float(bids[0].get("px"), 0.0)
    a_px = as_float(asks[0].get("px"), 0.0)
    if b_px <= 0.0 or a_px <= 0.0 or a_px < b_px:
        return 0.0, 0.0, 0.0
    mid = 0.5 * (b_px + a_px)
    spread_bps = ((a_px - b_px) / mid) * 10_000.0 if mid > 0.0 else 0.0
    b_sz = sum(as_float(lv.get("sz"), 0.0) for lv in bids[:3])
    a_sz = sum(as_float(lv.get("sz"), 0.0) for lv in asks[:3])
    tot = b_sz + a_sz
    imbalance = (b_sz - a_sz) / tot if tot > 0.0 else 0.0
    return mid, round(spread_bps, 4), round(imbalance, 4)


def _fetch_hip3_snapshots(
    client: httpx.Client,
    cfg: Hip3TradfiMmConfig,
    info_url: str = HL_INFO_URL,
) -> list[dict[str, Any]]:
    """Fetch live HIP-3 mark contexts and top L2 order books across allowed builder DEXes."""
    out: list[dict[str, Any]] = []
    for dex in cfg.allowed_dexes:
        try:
            resp = client.post(info_url, json={"type": "metaAndAssetCtxs", "dex": dex}, timeout=12.0)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if not isinstance(payload, list) or len(payload) < 2:
                continue
            universe = (payload[0] or {}).get("universe") or []
            ctxs = payload[1] or []
            for meta, ctx in zip(universe, ctxs, strict=False):
                name = str(meta.get("name") or "").strip()
                if not name:
                    continue
                mark_px = as_float(ctx.get("markPx"), 0.0)
                day_ntl = as_float(ctx.get("dayNtlVlm"), 0.0)
                if mark_px <= 0.0 or day_ntl < 100_000.0:
                    continue
                oracle_px = as_float(ctx.get("oraclePx"), mark_px)
                funding_apr = as_float(ctx.get("funding"), 0.0) * HOURS_PER_YEAR * 100.0
                out.append({
                    "symbol": name,
                    "dex": dex,
                    "mark_px": mark_px,
                    "oracle_px": oracle_px if oracle_px > 0.0 else mark_px,
                    "funding_apr_pct": funding_apr,
                    "day_ntl_vlm": day_ntl,
                    "book": None,
                })
        except Exception as exc:
            note_degraded(__name__, f"hip3_fetch.{dex}", exc)
            continue
    out.sort(key=lambda r: -r["day_ntl_vlm"])
    selected = out[: cfg.max_symbols]
    for row in selected:
        try:
            r_book = client.post(info_url, json={"type": "l2Book", "coin": row["symbol"]}, timeout=8.0)
            if r_book.status_code == 200:
                row["book"] = r_book.json()
        except Exception as exc:
            note_degraded(__name__, f"hip3_l2.{row['symbol']}", exc)
            row["book"] = None
    return selected


def _append_tick(ticks_path: Path, row: dict[str, Any]) -> None:
    new_df = pd.DataFrame([row])
    if ticks_path.is_file():
        try:
            old_df = pd.read_parquet(ticks_path)
            df = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["tick_ms"], keep="last")
        except Exception as exc:
            corrupt_path = ticks_path.with_name(f"{ticks_path.name}.corrupt.{int(time.time_ns())}")
            try:
                os.replace(ticks_path, corrupt_path)
            except OSError as rename_exc:
                note_degraded(__name__, "append_tick_quarantine_corrupt", rename_exc)
            note_degraded(__name__, "hip3_tradfi_mm.read_ticks", exc)
            df = new_df
    else:
        df = new_df
    ticks_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ticks_path.with_name(
        f".{ticks_path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, ticks_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _init_state(cfg: Hip3TradfiMmConfig, ts_ms: int) -> dict[str, Any]:
    return {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "cash_usd": cfg.starting_capital_usd,
        "positions": {},
        "cum_spread_pnl_usd": 0.0,
        "cum_inventory_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "gross_leverage": 0.0,
        "ny_session": classify_ny_session(ts_ms),
        "dd_stop_halted": False,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "uw_earnings_blackouts": [],
    }


def run_hip3_tradfi_mm_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: Hip3TradfiMmConfig | None = None,
    now_ms: int | None = None,
    market_snapshots: list[dict[str, Any]] | None = None,
    uw_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one idempotent HIP-3 TradFi equity perps maker-only MM paper tick."""
    eff_cfg = cfg or Hip3TradfiMmConfig()
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"

    state = read_json_safe(state_path)
    if not isinstance(state, dict) or not state.get("starting_capital_usd"):
        state = _init_state(eff_cfg, ts_ms)
        prev_ms = ts_ms
        dt_hours = 0.0
    else:
        prev_ms = int(as_float(state.get("last_tick_ms"), float(ts_ms)))
        if ts_ms - prev_ms < eff_cfg.min_tick_interval_ms:
            return {"status": "duplicate_tick_skipped", "state": state}
        dt_hours = max(0.0, min(24.0, (ts_ms - prev_ms) / 3_600_000.0))

    session = classify_ny_session(ts_ms)
    snaps = list(market_snapshots) if market_snapshots is not None else (_fetch_hip3_snapshots(client, eff_cfg) if client else [])
    eff_uw: dict[str, Any] | None = (
        uw_snapshot
        if uw_snapshot is not None
        else (load_uw_snapshot(state_dir.parent, now_ms=ts_ms) if eff_cfg.enable_uw_earnings_blackout else None)
    )

    cash = as_float(state.get("cash_usd"), eff_cfg.starting_capital_usd)
    cum_spread = as_float(state.get("cum_spread_pnl_usd"), 0.0)
    cum_inv = as_float(state.get("cum_inventory_pnl_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    positions: dict[str, dict[str, Any]] = dict(state.get("positions") or {})

    # 1. Idle yield accrual on free unencumbered cash (minus estimated locked margin)
    if dt_hours > 0.0 and cash > 0.0:
        prev_gross = sum(abs(as_float(p.get("qty"), 0.0) * as_float(p.get("mark_px"), 0.0)) for p in positions.values())
        locked_margin = prev_gross / max(eff_cfg.max_gross_leverage, 1.0)
        free_cash = max(0.0, cash - locked_margin)
        idle_earn = free_cash * (eff_cfg.tier0_idle_apr_pct / 100.0) * (dt_hours / HOURS_PER_YEAR)
        cash += idle_earn
        cum_idle += idle_earn

    # 2. Mark existing inventory
    snap_by_sym = {str(s["symbol"]): s for s in snaps if s.get("symbol")}
    for sym, pos in list(positions.items()):
        snap = snap_by_sym.get(sym)
        mark_px = as_float(snap.get("mark_px"), 0.0) if snap is not None else 0.0
        # Without a quote the funding hours stay due and accrue on the next tick that has one.
        funded_ms = as_float(pos.get("last_funding_ms"), float(prev_ms))
        if snap is None or mark_px <= 0.0:
            pos["last_funding_ms"] = int(funded_ms)
            continue
        qty = as_float(pos.get("qty"), 0.0)
        prev_px = as_float(pos.get("mark_px"), mark_px)
        pnl = qty * (mark_px - prev_px)
        fund_apr = as_float(snap.get("funding_apr_pct"), 0.0)
        fund_hours = max(0.0, (ts_ms - funded_ms) / 3_600_000.0)
        fund_pnl = -qty * mark_px * (fund_apr / 100.0) * (fund_hours / HOURS_PER_YEAR)
        pos["last_funding_ms"] = ts_ms
        cash += pnl + fund_pnl
        cum_inv += pnl + fund_pnl
        pos["mark_px"] = round(mark_px, 6)

    blackout_syms: set[str] = set()
    if eff_cfg.enable_uw_earnings_blackout and isinstance(eff_uw, dict):
        for sym in sorted(set(positions) | {str(s["symbol"]) for s in snaps if s.get("symbol")}):
            blocked, _ = check_earnings_blackout(
                eff_uw,
                _base_symbol(sym),
                ts_ms,
                days_before=eff_cfg.uw_earnings_days_before,
                days_after=eff_cfg.uw_earnings_days_after,
            )
            if blocked:
                blackout_syms.add(sym)

    # Reduce-only flatten US equity inventory ahead of Friday weekend freeze
    weekend_flat = _is_friday_pre_weekend_flatten(ts_ms) or session == "WEEKEND"
    if positions and weekend_flat:
        for pos in positions.values():
            qty = as_float(pos.get("qty"), 0.0)
            px = as_float(pos.get("mark_px"), 0.0)
            fee = abs(qty) * px * (eff_cfg.maker_fee_bps / 1e4)
            cash -= fee
            cum_costs += fee
        positions = {}

    # Reduce-only flatten symbols entering proactive UW earnings blackout [-2d, +1d]
    if positions and blackout_syms:
        for sym in list(positions):
            if sym not in blackout_syms:
                continue
            pos = positions.pop(sym)
            qty = as_float(pos.get("qty"), 0.0)
            px = as_float(pos.get("mark_px"), 0.0)
            fee = abs(qty) * px * (eff_cfg.maker_fee_bps / 1e4)
            cash -= fee
            cum_costs += fee

    equity = cash
    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    # 3. Hard DD stop: flatten all inventory
    if halted and positions:
        for pos in positions.values():
            qty = as_float(pos.get("qty"), 0.0)
            px = as_float(pos.get("mark_px"), 0.0)
            fee = abs(qty) * px * (eff_cfg.maker_fee_bps / 1e4)
            cash -= fee
            cum_costs += fee
        positions = {}
        equity = cash

    # 4. Passive maker quoting with NY session spread widening & microprice adverse-selection filter
    spread_mult = 1.0 if session == "US_REGULAR" else eff_cfg.us_offhours_spread_mult
    max_gross_usd = equity * eff_cfg.max_gross_leverage
    max_sym_usd = equity * eff_cfg.max_single_symbol_weight
    gross_usd = sum(abs(as_float(p.get("qty"), 0.0) * as_float(p.get("mark_px"), 0.0)) for p in positions.values())

    if not halted and not weekend_flat:
        for snap in snaps:
            sym = str(snap["symbol"])
            mark_px = as_float(snap.get("mark_px"), 0.0)
            if mark_px <= 0.0:
                continue
            if sym in blackout_syms:
                continue
            book = snap.get("book") or {}
            mid, book_spread_bps, imb = compute_microprice_skew(book)
            ref_px = mid if mid > 0.0 else mark_px
            eff_spread_bps = max(eff_cfg.target_edge_bps * spread_mult, book_spread_bps)
            half_spread = 0.5 * eff_spread_bps
            # Skip toxic one-sided books or wide oracle dislocations (adverse-selection guard)
            oracle_px = as_float(snap.get("oracle_px"), mark_px)
            basis_bps = abs((mark_px - oracle_px) / max(oracle_px, 1e-12) * 1e4) if oracle_px > 0.0 else 0.0
            if abs(imb) > 0.70 or basis_bps > eff_cfg.max_oracle_basis_bps:
                continue
            cur_pos = positions.get(sym)
            prev_pos_mark = as_float(cur_pos.get("mark_px"), ref_px) if cur_pos else ref_px
            cur_qty = as_float(cur_pos.get("qty"), 0.0) if cur_pos else 0.0
            cur_ntl = cur_qty * ref_px
            inv_frac = cur_ntl / max(max_sym_usd, 1.0)
            # Inventory mean-reversion skew: lean quotes to reduce inventory
            desired_delta_ntl = -inv_frac * min(max_sym_usd * 0.25, 2_500.0)
            if abs(desired_delta_ntl) < 250.0:
                # Balanced symmetric maker quote simulation -> tiny residual drift based on book imbalance
                desired_delta_ntl = max(-1_000.0, min(1_000.0, imb * 500.0))
            if abs(cur_ntl + desired_delta_ntl) > max_sym_usd:
                continue
            if gross_usd - abs(cur_ntl) + abs(cur_ntl + desired_delta_ntl) > max_gross_usd:
                continue
            # Mark existing inventory from last mark_px to quote ref_px so mark-to-mid PnL is never dropped.
            if cur_pos is not None and abs(cur_qty) > 0.0 and prev_pos_mark > 0.0:
                mtm_adj = cur_qty * (ref_px - prev_pos_mark)
                cash += mtm_adj
                cum_inv += mtm_adj
            trade_ntl = abs(desired_delta_ntl)
            # Gross spread capture after adverse-selection haircut; ALWAYS deduct maker fee from cash so
            # starting_capital + cum_spread + cum_inv + cum_idle - cum_costs == equity holds identically.
            gross_capture_bps = max(0.0, half_spread * (1.0 - eff_cfg.adverse_selection_half_spread_mult))
            spread_gain = trade_ntl * (gross_capture_bps / 1e4)
            fee_cost = trade_ntl * (eff_cfg.maker_fee_bps / 1e4)
            cash += spread_gain - fee_cost
            cum_spread += spread_gain
            cum_costs += fee_cost
            new_qty = cur_qty + (desired_delta_ntl / ref_px)
            gross_usd = gross_usd - abs(cur_ntl) + abs(new_qty * ref_px)
            if abs(new_qty * ref_px) < 50.0:
                positions.pop(sym, None)
            else:
                positions[sym] = {
                    "coin": sym,
                    "qty": round(new_qty, 6),
                    "mark_px": round(ref_px, 6),
                    "imbalance": imb,
                    "net_pnl_usd": 0.0,
                    "last_funding_ms": int(as_float((cur_pos or {}).get("last_funding_ms"), float(ts_ms))),
                }

    equity = round(cash, 4)
    start_eq = as_float(state.get("starting_capital_usd"), eff_cfg.starting_capital_usd)
    ret_pct = round((equity / max(start_eq, 1.0) - 1.0) * 100.0, 4)
    hwm = max(hwm, equity)
    gross_lev = round(gross_usd / max(equity, 1.0), 4)

    new_state = {
        "strategy_id": eff_cfg.strategy_id,
        "starting_capital_usd": start_eq,
        "equity_usd": equity,
        "hwm_equity_usd": round(hwm, 4),
        "share_price": round(equity / max(start_eq, 1.0), 6),
        "return_pct": ret_pct,
        "max_drawdown_pct": round(max_dd, 4),
        "cash_usd": round(cash, 4),
        "positions": positions,
        "cum_spread_pnl_usd": round(cum_spread, 4),
        "cum_inventory_pnl_usd": round(cum_inv, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "gross_leverage": gross_lev,
        "ny_session": session,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "uw_earnings_blackouts": sorted(blackout_syms),
    }
    write_json_atomic(state_path, new_state)
    _append_tick(
        ticks_path,
        {
            "tick_ms": ts_ms,
            "equity_usd": equity,
            "return_pct": ret_pct,
            "max_drawdown_pct": round(max_dd, 4),
            "gross_leverage": gross_lev,
            "open_symbols": len(positions),
            "ny_session": session,
            "dd_stop_halted": halted,
        },
    )
    return {"status": "ok", "state": new_state}
