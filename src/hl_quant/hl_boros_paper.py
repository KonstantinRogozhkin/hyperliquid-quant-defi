"""Read-only Pendle Boros Fixed-Rate Funding Paper Sleeve for Hyperliquid.

Zero orders placed. Consumes ``hl_boros/snapshot.json`` (or an in-memory
``BorosScannerSnapshot`` / dict) and simulates:
- **Long YU** (pay fixed ``best_ask_apr_pct``, receive floating — capturing structural
  HL floor discounts such as ``HYPE`` or negative-ask ``BRENTOIL`` locks).
- **Short YU** (receive fixed ``best_bid_apr_pct``, pay floating).

All entries are gated by ``is_actionable``, ``days_to_maturity >= 7``, and
``compute_boros_ttm_lock_hurdle_apr``. Tracks implied-APR MTM decaying to ``0`` at
maturity, collateral margin usage, hourly idempotency, bounded NAV sanity guard,
and atomic JSON/Parquet persistence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.hl_boros_fixed_funding import (
    BorosActiveMarket,
    BorosScannerSnapshot,
    DEFAULT_PERP_ROUND_TRIP_COST_BPS,
    compute_boros_ttm_lock_hurdle_apr,
)

NAV_GUARD_CONFIRM_MS = 3_600_000
HOURS_PER_YEAR = 8_760.0


@dataclass(frozen=True, slots=True)
class BorosPaperConfig:
    starting_capital_usd: float = 25_000.0
    max_slots: int = 4
    slot_notional_usd: float = 5_000.0
    collateral_margin_ratio: float = 0.25
    min_days_to_maturity: float = 7.0
    exit_days_to_maturity: float = 1.0
    base_edge_apr_pct: float = 2.0
    perp_round_trip_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS
    boros_fee_bps: float = 10.0
    jump_buffer_apr_pct: float = 0.75
    min_entry_edge_apr_pct: float = 0.0
    max_payback_ttm_share: float = 0.0
    exit_edge_apr_pct: float = -2.0
    max_missing_ticks: int = 3
    max_tick_nav_jump_pct: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(v: object) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_or_init_state(state_path: Path, cfg: BorosPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("starting_capital_usd", cfg.starting_capital_usd)
        st.setdefault("equity_usd", cfg.starting_capital_usd)
        st.setdefault("hwm_equity_usd", max(cfg.starting_capital_usd, _f(st.get("equity_usd"), cfg.starting_capital_usd)))
        st.setdefault("max_dd_pct", 0.0)
        st.setdefault("current_dd_pct", 0.0)
        st.setdefault("cum_funding_usd", 0.0)
        st.setdefault("cum_mtm_usd", 0.0)
        st.setdefault("cum_costs_usd", 0.0)
        st.setdefault("last_tick_ms", 0)
        st.setdefault("last_clamped_ms", 0)
        st.setdefault("positions", {})
        st.setdefault("closed_trades_count", 0)
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("nav_guard_triggered", False)
        st.setdefault("nav_guard_reason", "")
        st.setdefault("nav_guard_pending_ms", None)
        st.setdefault("nav_guard_pending_ret_pct", None)
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "last_tick_ms": 0,
        "last_clamped_ms": 0,
        "positions": {},
        "closed_trades_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
    }


def _normalize_market(raw: BorosActiveMarket | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, BorosActiveMarket):
        return raw.to_dict()
    return dict(raw)


def _load_snapshot(
    snapshot: BorosScannerSnapshot | dict[str, Any] | None,
    snapshot_path: Path | None,
    state_dir: Path,
) -> tuple[int, list[dict[str, Any]]]:
    if snapshot is not None:
        if isinstance(snapshot, BorosScannerSnapshot):
            return int(snapshot.observed_at_ms), [_normalize_market(m) for m in snapshot.markets]
        obs = int(snapshot.get("observed_at_ms") or 0)
        raw_mkts = snapshot.get("markets") or []
        return obs, [_normalize_market(m) for m in raw_mkts if isinstance(m, (dict, BorosActiveMarket))]

    candidates = [snapshot_path] if snapshot_path is not None else [state_dir.parent / "hl_boros" / "snapshot.json"]
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = int(doc.get("observed_at_ms") or 0)
                    raw_mkts = doc.get("markets") or []
                    return obs, [_normalize_market(m) for m in raw_mkts if isinstance(m, dict)]
            except Exception:
                continue
    return 0, []


def compute_implied_apr_mtm_usd(
    side: str,
    entry_fixed_apr_pct: float,
    mark_apr_pct: float,
    days_to_maturity: float,
    notional_usd: float,
) -> float:
    """Compute implied-APR MTM value of a YU position, decaying linearly to 0 at maturity."""
    ttm_years = max(0.0, float(days_to_maturity)) / 365.0
    if ttm_years <= 0.0 or notional_usd <= 0.0:
        return 0.0
    side_sign = 1.0 if side == "long_yu" else -1.0
    return side_sign * ((mark_apr_pct - entry_fixed_apr_pct) / 100.0) * ttm_years * notional_usd


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Build the standardized Autopilot/API/metrics summary dict."""
    start_cap = max(_f(state.get("starting_capital_usd"), 1.0), 1e-9)
    equity = _f(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    positions = state.get("positions") or {}
    gross_notional = sum(max(0.0, _f(p.get("notional_usd"))) for p in positions.values())
    leverage = gross_notional / max(equity, 1.0)
    return {
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(_f(state.get("cum_funding_usd")), 4),
        "costs_usd": round(_f(state.get("cum_costs_usd")), 4),
        "open_positions": len(positions),
        "leverage": round(leverage, 4),
        "max_dd_pct": round(_f(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(_f(state.get("current_dd_pct")), 4),
        "share_price": round(equity / start_cap, 6),
        "nav_guard_active": bool(state.get("nav_guard_triggered", False)),
    }


def _evaluate_candidate(mkt: dict[str, Any], cfg: BorosPaperConfig) -> dict[str, Any] | None:
    if not bool(mkt.get("is_actionable", True)):
        return None
    days = _f(mkt.get("days_to_maturity"), 0.0)
    if days < cfg.min_days_to_maturity:
        return None

    hurdle = compute_boros_ttm_lock_hurdle_apr(
        days,
        base_edge_apr_pct=cfg.base_edge_apr_pct,
        perp_rt_cost_bps=cfg.perp_round_trip_cost_bps,
        boros_fee_bps=cfg.boros_fee_bps,
        jump_buffer_apr_pct=cfg.jump_buffer_apr_pct,
    )
    floating_apr = _f(mkt.get("floating_apr_pct"), 0.0)
    bid_apr = _opt_f(mkt.get("best_bid_apr_pct"))
    ask_apr = _opt_f(mkt.get("best_ask_apr_pct"))

    long_edge = (floating_apr - ask_apr) if ask_apr is not None else None
    short_edge = (bid_apr - floating_apr) if bid_apr is not None else None

    best_side: str | None = None
    best_edge = -math.inf
    entry_fixed_apr = 0.0
    eff_hurdle = max(hurdle, cfg.min_entry_edge_apr_pct)

    if long_edge is not None and long_edge >= eff_hurdle and long_edge > best_edge:
        best_side = "long_yu"
        best_edge = long_edge
        entry_fixed_apr = ask_apr  # type: ignore[assignment]
    if short_edge is not None and short_edge >= eff_hurdle and short_edge > best_edge:
        best_side = "short_yu"
        best_edge = short_edge
        entry_fixed_apr = bid_apr  # type: ignore[assignment]

    if best_side is None:
        return None
    if cfg.max_payback_ttm_share > 0.0:
        rt_fee_bps = cfg.perp_round_trip_cost_bps + cfg.boros_fee_bps
        if best_edge <= 0.0:
            return None
        payback_days = (rt_fee_bps / 100.0) / (best_edge / 365.0)
        if payback_days > cfg.max_payback_ttm_share * days:
            return None

    return {
        "market_id": str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name")),
        "name": str(mkt.get("name") or ""),
        "symbol": str(mkt.get("symbol") or ""),
        "underlying": str(mkt.get("underlying") or ""),
        "side": best_side,
        "entry_fixed_apr_pct": float(entry_fixed_apr),
        "floating_apr_pct": floating_apr,
        "mark_apr_pct": _f(mkt.get("mark_apr_pct"), floating_apr),
        "days_to_maturity": days,
        "edge_apr_pct": round(best_edge, 4),
        "hurdle_apr_pct": hurdle,
        "collateral_symbol": str(mkt.get("collateral_symbol") or "USDT0"),
    }


def _update_collateral_and_dd(state: dict[str, Any]) -> None:
    positions = state.get("positions") or {}
    equity = _f(state.get("equity_usd"), 0.0)
    collateral_used = sum(max(0.0, _f(p.get("collateral_posted_usd"))) for p in positions.values())
    gross_notional = sum(max(0.0, _f(p.get("notional_usd"))) for p in positions.values())
    state["collateral_used_usd"] = round(collateral_used, 4)
    state["free_collateral_usd"] = round(max(0.0, equity - collateral_used), 4)
    state["gross_notional_usd"] = round(gross_notional, 2)
    state["gross_leverage"] = round(gross_notional / max(equity, 1.0), 4)

    hwm = max(_f(state.get("hwm_equity_usd"), equity), equity)
    state["hwm_equity_usd"] = round(hwm, 4)
    cur_dd = max(0.0, (hwm - equity) / hwm * 100.0) if hwm > 0.0 else 0.0
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(_f(state.get("max_dd_pct")), cur_dd), 4)


def run_boros_paper_tick(
    *,
    state_dir: Path,
    cfg: BorosPaperConfig = BorosPaperConfig(),
    now_ms: int | None = None,
    snapshot: BorosScannerSnapshot | dict[str, Any] | None = None,
    snapshot_path: Path | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent Pendle Boros YU paper tick and update the ledger."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = int(state.get("last_tick_ms", 0) or 0)
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
    same_clamped_hour = (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    )
    if same_prev_hour or same_clamped_hour:
        summary = build_summary(state)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "open_positions": len(state.get("positions") or {}),
                "tick_funding_usd": 0.0,
                "tick_mtm_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "opened_count": 0,
                "closed_count": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "summary": summary,
            "trades": [],
        }

    snap_obs_ms, markets = _load_snapshot(snapshot, snapshot_path, state_dir)
    mkt_by_id = {str(m.get("market_id") or m.get("symbol") or m.get("name")): m for m in markets}

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    tick_funding_usd = 0.0
    tick_mtm_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    closed_this_tick: set[str] = set()

    # 1. Accrue fixed-vs-floating carry & implied-APR MTM on open YU positions
    for mid, pos in list(positions.items()):
        notional = _f(pos.get("notional_usd"), cfg.slot_notional_usd)
        side = str(pos.get("side") or "long_yu")
        side_sign = 1.0 if side == "long_yu" else -1.0
        entry_fixed = _f(pos.get("entry_fixed_apr_pct"))
        mkt = mkt_by_id.get(mid)

        if mkt is None:
            pos["missing_ticks"] = int(pos.get("missing_ticks", 0)) + 1
            live_float = _f(pos.get("last_floating_apr_pct"), entry_fixed)
            live_mark = _f(pos.get("last_mark_apr_pct"), entry_fixed)
            rem_days = max(0.0, _f(pos.get("days_to_maturity")) - (dt_hours / 24.0))
        else:
            pos["missing_ticks"] = 0
            live_float = _f(mkt.get("floating_apr_pct"), entry_fixed)
            live_mark = _f(mkt.get("mark_apr_pct"), live_float)
            rem_days = max(0.0, _f(mkt.get("days_to_maturity"), _f(pos.get("days_to_maturity")) - dt_hours / 24.0))

        carry_apr = side_sign * (live_float - entry_fixed)
        fund_pnl = notional * (carry_apr / 100.0) * (dt_hours / HOURS_PER_YEAR) if dt_hours > 0 else 0.0

        prev_mtm = _f(pos.get("mtm_value_usd"), 0.0)
        new_mtm = compute_implied_apr_mtm_usd(side, entry_fixed, live_mark, rem_days, notional)
        mtm_delta = new_mtm - prev_mtm

        pos["days_to_maturity"] = round(rem_days, 3)
        pos["last_floating_apr_pct"] = round(live_float, 4)
        pos["last_mark_apr_pct"] = round(live_mark, 4)
        pos["mtm_value_usd"] = round(new_mtm, 4)
        pos["hours_held"] = round(_f(pos.get("hours_held")) + dt_hours, 2)
        pos["cum_funding_usd"] = round(_f(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["net_pnl_usd"] = round(_f(pos.get("cum_funding_usd")) + new_mtm - _f(pos.get("cum_cost_usd")), 4)

        tick_funding_usd += fund_pnl
        tick_mtm_usd += mtm_delta

    # 1b. Bounded NAV Sanity Guard
    prev_equity = _f(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tick_funding_usd + tick_mtm_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = state.get("nav_guard_pending_ms")
    nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    nav_guard_pending_ret: float | None = float(pending_ret_raw) if pending_ret_raw is not None else None
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and cfg.max_tick_nav_jump_pct > 0.0
        and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
    )
    nav_guard_triggered = False
    nav_guard_reason = ""
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = nav_guard_pending_ret is None or (
            (raw_ret_pct * nav_guard_pending_ret) > 0.0
            and abs(raw_ret_pct - nav_guard_pending_ret)
            <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
        )
        if confirmed:
            nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted >=1h; accepted"
            nav_guard_pending = None
            nav_guard_pending_ret = None
        else:
            nav_guard_triggered = True
            nav_guard_reason = f"NAV jump {raw_ret_pct:+.2f}% reversed vs pending {nav_guard_pending_ret:+.2f}%; clamped"
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4)
    elif jump_exceeded:
        nav_guard_triggered = True
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4)
        nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% exceeds +/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamped"
    else:
        nav_guard_pending = None
        nav_guard_pending_ret = None

    if nav_guard_triggered:
        positions = positions_backup
        tick_funding_usd = 0.0
        tick_mtm_usd = 0.0
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1

    # 2. Exits (maturity settlement, missing quote expiry, or edge inversion)
    half_rt_bps = 0.5 * (cfg.perp_round_trip_cost_bps + cfg.boros_fee_bps)
    if not nav_guard_triggered:
        for mid, pos in list(positions.items()):
            rem_days = _f(pos.get("days_to_maturity"))
            side = str(pos.get("side") or "long_yu")
            side_sign = 1.0 if side == "long_yu" else -1.0
            entry_fixed = _f(pos.get("entry_fixed_apr_pct"))
            live_float = _f(pos.get("last_floating_apr_pct"), entry_fixed)
            live_edge = side_sign * (live_float - entry_fixed)

            reason: str | None = None
            if rem_days <= cfg.exit_days_to_maturity:
                reason = "maturity_settlement" if rem_days <= 0.0 else "near_maturity_exit"
            elif int(pos.get("missing_ticks", 0)) >= cfg.max_missing_ticks:
                reason = "missing_quote"
            elif live_edge < cfg.exit_edge_apr_pct:
                reason = f"edge_inverted({live_edge:+.2f}%)"

            if reason is not None:
                notional = _f(pos.get("notional_usd"), cfg.slot_notional_usd)
                exit_cost = 0.0 if rem_days <= 0.0 else notional * half_rt_bps * 1e-4
                tick_costs_usd += exit_cost
                final_net = _f(pos.get("cum_funding_usd")) + _f(pos.get("mtm_value_usd")) - _f(pos.get("cum_cost_usd")) - exit_cost
                state["closed_trades_count"] = int(state.get("closed_trades_count", 0)) + 1
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "action": "CLOSE",
                        "market_id": mid,
                        "symbol": pos.get("symbol", ""),
                        "side": side,
                        "notional_usd": notional,
                        "entry_fixed_apr_pct": entry_fixed,
                        "exit_mark_apr_pct": pos.get("last_mark_apr_pct", 0.0),
                        "days_to_maturity": rem_days,
                        "cost_usd": round(exit_cost, 4),
                        "hours_held": pos.get("hours_held", 0.0),
                        "final_net_pnl_usd": round(final_net, 4),
                        "reason": reason,
                    }
                )
                positions.pop(mid, None)
                closed_this_tick.add(mid)

    # 3. Entries (gated by is_actionable, days_to_maturity >= 7, compute_boros_ttm_lock_hurdle_apr)
    opened_count = 0
    if not exit_only and not nav_guard_triggered and len(positions) < cfg.max_slots:
        cands: list[dict[str, Any]] = []
        for mkt in markets:
            cand = _evaluate_candidate(mkt, cfg)
            if cand is not None and cand["market_id"] not in positions and cand["market_id"] not in closed_this_tick:
                cands.append(cand)
        cands.sort(key=lambda c: -c["edge_apr_pct"])

        collateral_used = sum(max(0.0, _f(p.get("collateral_posted_usd"))) for p in positions.values())
        free_collateral = max(0.0, _f(state.get("equity_usd"), cfg.starting_capital_usd) - collateral_used)
        req_collateral = cfg.slot_notional_usd * cfg.collateral_margin_ratio
        open_symbols = {str(p.get("symbol") or "").strip().upper() for p in positions.values() if p.get("symbol")}

        for cand in cands:
            if len(positions) >= cfg.max_slots:
                break
            if free_collateral < req_collateral:
                break
            mid = cand["market_id"]
            sym_u = str(cand.get("symbol") or "").strip().upper()
            if mid in positions or mid in closed_this_tick or (sym_u and sym_u in open_symbols):
                continue
            entry_cost = cfg.slot_notional_usd * half_rt_bps * 1e-4
            tick_costs_usd += entry_cost
            free_collateral -= req_collateral
            init_mtm = compute_implied_apr_mtm_usd(
                cand["side"],
                cand["entry_fixed_apr_pct"],
                cand["mark_apr_pct"],
                cand["days_to_maturity"],
                cfg.slot_notional_usd,
            )
            tick_mtm_usd += init_mtm
            positions[mid] = {
                "market_id": mid,
                "name": cand["name"],
                "symbol": cand["symbol"],
                "underlying": cand["underlying"],
                "side": cand["side"],
                "notional_usd": cfg.slot_notional_usd,
                "collateral_posted_usd": round(req_collateral, 4),
                "collateral_symbol": cand["collateral_symbol"],
                "entry_fixed_apr_pct": round(cand["entry_fixed_apr_pct"], 4),
                "last_floating_apr_pct": round(cand["floating_apr_pct"], 4),
                "last_mark_apr_pct": round(cand["mark_apr_pct"], 4),
                "days_to_maturity": round(cand["days_to_maturity"], 3),
                "hurdle_apr_pct": cand["hurdle_apr_pct"],
                "entry_edge_apr_pct": cand["edge_apr_pct"],
                "mtm_value_usd": round(init_mtm, 4),
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_funding_usd": 0.0,
                "cum_cost_usd": round(entry_cost, 4),
                "net_pnl_usd": round(init_mtm - entry_cost, 4),
                "missing_ticks": 0,
            }
            opened_count += 1
            if sym_u:
                open_symbols.add(sym_u)
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "action": "OPEN",
                    "market_id": mid,
                    "symbol": cand["symbol"],
                    "side": cand["side"],
                    "notional_usd": cfg.slot_notional_usd,
                    "entry_fixed_apr_pct": cand["entry_fixed_apr_pct"],
                    "exit_mark_apr_pct": cand["mark_apr_pct"],
                    "days_to_maturity": cand["days_to_maturity"],
                    "cost_usd": round(entry_cost, 4),
                    "hours_held": 0.0,
                    "final_net_pnl_usd": round(init_mtm - entry_cost, 4),
                    "reason": f"edge({cand['edge_apr_pct']:+.2f}%>={cand['hurdle_apr_pct']:.2f}%)",
                }
            )

    # 4. Finalize equity, drawdown, collateral & persist atomically
    tick_net_pnl = tick_funding_usd + tick_mtm_usd - tick_costs_usd
    state["equity_usd"] = round(_f(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl, 4)
    state["cum_funding_usd"] = round(_f(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    state["cum_mtm_usd"] = round(_f(state.get("cum_mtm_usd")) + tick_mtm_usd, 4)
    state["cum_costs_usd"] = round(_f(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    state["snapshot_observed_at_ms"] = snap_obs_ms
    _update_collateral_and_dd(state)
    summary = build_summary(state)
    state["summary"] = summary

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "collateral_used_usd": state["collateral_used_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_mtm_usd": round(tick_mtm_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": opened_count,
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    _append_parquet(state_dir / "ticks.parquet", [tick_row])
    _append_parquet(state_dir / "trades.parquet", trade_rows)
    _write_json_atomic(state_path, state)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "summary": summary,
        "trades": trade_rows,
        "markets_scanned": len(markets),
    }


def format_boros_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Pendle Boros YU Paper Sleeve ({ts})",
        "",
        f"- **Equity:** `${sm['equity_usd']:,.2f}` (`{sm['return_pct']:+.3f}%` · Share `${sm['share_price']:.4f}` · MaxDD `{sm['max_dd_pct']:.2f}%`)",
        f"- **Open Positions:** `{sm['open_positions']}` · Leverage `{sm['leverage']:.2f}x` · Collateral Used `${st.get('collateral_used_usd', 0.0):,.2f}`",
        f"- **Cumulative PnL:** Funding `{sm['funding_pnl_usd']:+.2f}$` + MTM `{st.get('cum_mtm_usd', 0.0):+.2f}$` - Costs `{sm['costs_usd']:.2f}$`",
    ]
    if st.get("positions"):
        lines.extend(["", "| Market | Side | TTM | Fixed Entry | Float | MTM | Net PnL |", "|---|---|---:|---:|---:|---:|---:|"])
        for p in st["positions"].values():
            lines.append(
                f"| `{p.get('symbol') or p.get('market_id')}` | {p['side']} | {p['days_to_maturity']:.1f}d | "
                f"{p['entry_fixed_apr_pct']:+.2f}% | {p['last_floating_apr_pct']:+.2f}% | "
                f"{p['mtm_value_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
            )
    return "\n".join(lines) + "\n"


def format_boros_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    dot = "🟢" if sm["return_pct"] >= 0 else "🔴"
    return (
        f"<h1>🔒 Pendle Boros Paper Sleeve · {html.escape(ts)}</h1>"
        f"<p>{dot} <b>Equity:</b> ${sm['equity_usd']:,.2f} ({sm['return_pct']:+.3f}%)<br>"
        f"<b>Positions:</b> {sm['open_positions']} · Funding {sm['funding_pnl_usd']:+.2f}$ · Costs -{sm['costs_usd']:.2f}$</p>"
    )
