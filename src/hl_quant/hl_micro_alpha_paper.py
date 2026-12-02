"""Read-only Hyperliquid Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce).

Zero orders placed. Consumes ``hl_liq_funding/latest.json`` or
``hl_liq_funding_alpha/snapshot.json`` (or an in-memory
``LiquidationAndFundingAlphaSnapshot`` / dict) and simulates two orthogonal micro-sleeves:

1. **``:00`` Hourly Funding Settlement Sleeve**:
   Filters strictly to liquid coins (``open_interest_usd >= $10M``) with positive
   5-minute settlement capture (``net_capture_5m_bps >= 5.0``) and simulates passive
   ALO round-trip capture with maker fees.
2. **``H2`` Liquidation-Wall Bounce Sleeve**:
   Detects asymmetric liquidation clusters (``>= $25M`` wall within ``3%`` of mark)
   and simulates deep passive ALO bounce orders placed ``-1.5%..-3.5%`` beyond the
   wall with tight take-profit / stop-loss.

Includes atomic ``state.json`` / ``ticks.parquet`` / ``trades.parquet`` persistence,
idempotent hourly clock, bounded NAV sanity guard, and standardized ``summary`` dict.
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

from hl_quant.hl_liquidation_and_funding_alpha import (
    CoinLiquidationCluster,
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)

NAV_GUARD_CONFIRM_MS = 3_600_000


@dataclass(frozen=True, slots=True)
class MicroAlphaPaperConfig:
    starting_capital_usd: float = 25_000.0
    max_slots: int = 6
    settlement_slot_notional_usd: float = 4_000.0
    bounce_slot_notional_usd: float = 3_500.0
    settlement_min_oi_usd: float = 10_000_000.0
    settlement_min_capture_5m_bps: float = 5.0
    settlement_liquid_1m_coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "kPEPE", "HYPE")
    settlement_entry_lead_sec: int = 45
    settlement_max_hold_minutes: float = 0.0
    min_tick_interval_ms: int = 0
    maker_fee_bps: float = 1.5
    h2_min_wall_usd: float = 25_000_000.0
    h2_max_wall_dist_pct: float = 3.0
    h2_min_asymmetry_ratio: float = 1.5
    h2_bounce_offset_min_pct: float = 1.5
    h2_bounce_offset_max_pct: float = 3.5
    h2_default_offset_pct: float = 2.0
    h2_take_profit_bps: float = 45.0
    h2_stop_loss_bps: float = 35.0
    h2_max_hold_hours: float = 12.0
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


def _load_or_init_state(state_path: Path, cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("starting_capital_usd", cfg.starting_capital_usd)
        st.setdefault("equity_usd", cfg.starting_capital_usd)
        st.setdefault("hwm_equity_usd", max(cfg.starting_capital_usd, _f(st.get("equity_usd"), cfg.starting_capital_usd)))
        st.setdefault("max_dd_pct", 0.0)
        st.setdefault("current_dd_pct", 0.0)
        st.setdefault("cum_funding_usd", 0.0)
        st.setdefault("cum_bounce_pnl_usd", 0.0)
        st.setdefault("cum_costs_usd", 0.0)
        st.setdefault("last_tick_ms", 0)
        st.setdefault("last_clamped_ms", 0)
        st.setdefault("positions", {})
        st.setdefault("settlement_trades_count", 0)
        st.setdefault("bounce_trades_count", 0)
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
        "cum_bounce_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "last_tick_ms": 0,
        "last_clamped_ms": 0,
        "positions": {},
        "settlement_trades_count": 0,
        "bounce_trades_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
    }


def _to_dict(item: CoinLiquidationCluster | HourlyFundingMicroRow | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, (CoinLiquidationCluster, HourlyFundingMicroRow)):
        return asdict(item)
    return dict(item)


def _load_snapshot(
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None,
    snapshot_path: Path | None,
    state_dir: Path,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    if snapshot is not None:
        if isinstance(snapshot, LiquidationAndFundingAlphaSnapshot):
            return (
                int(snapshot.observed_at_ms),
                [_to_dict(c) for c in snapshot.clusters],
                [_to_dict(f) for f in snapshot.funding_micro],
            )
        obs = int(snapshot.get("observed_at_ms") or 0)
        clusters = [_to_dict(c) for c in (snapshot.get("clusters") or []) if isinstance(c, (dict, CoinLiquidationCluster))]
        micro = [_to_dict(f) for f in (snapshot.get("funding_micro") or []) if isinstance(f, (dict, HourlyFundingMicroRow))]
        return obs, clusters, micro

    candidates = (
        [snapshot_path]
        if snapshot_path is not None
        else [
            state_dir.parent / "hl_liq_funding" / "latest.json",
            state_dir.parent / "hl_liq_funding_alpha" / "snapshot.json",
        ]
    )
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = int(doc.get("observed_at_ms") or 0)
                    clusters = [_to_dict(c) for c in (doc.get("clusters") or []) if isinstance(c, dict)]
                    micro = [_to_dict(f) for f in (doc.get("funding_micro") or []) if isinstance(f, dict)]
                    return obs, clusters, micro
            except Exception:
                continue
    return 0, [], []


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Build the standardized Autopilot/API/metrics summary dict."""
    start_cap = max(_f(state.get("starting_capital_usd"), 1.0), 1e-9)
    equity = _f(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    positions = state.get("positions") or {}
    settlement_positions = state.get("settlement_positions") or {}
    open_filled = [p for p in positions.values() if p.get("status") == "open"]
    gross_notional = sum(max(0.0, _f(p.get("notional_usd"))) for p in open_filled) + sum(
        max(0.0, _f(p.get("notional_usd"))) for p in settlement_positions.values()
    )
    leverage = gross_notional / max(equity, 1.0)
    return {
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(_f(state.get("cum_funding_usd")), 4),
        "costs_usd": round(_f(state.get("cum_costs_usd")), 4),
        "open_positions": len(positions) + len(settlement_positions),
        "leverage": round(leverage, 4),
        "max_dd_pct": round(_f(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(_f(state.get("current_dd_pct")), 4),
        "share_price": round(equity / start_cap, 6),
        "nav_guard_active": bool(state.get("nav_guard_triggered", False)),
    }


def detect_h2_bounce_setup(
    cluster: CoinLiquidationCluster | dict[str, Any],
    cfg: MicroAlphaPaperConfig,
) -> dict[str, Any] | None:
    """Detect an asymmetric >= $25M liquidation wall within 3% of mark and compute ALO bounce levels."""
    cluster_d = _to_dict(cluster)
    coin = str(cluster_d.get("coin") or "").strip().upper()
    mark_px = _f(cluster_d.get("mark_px"))
    if not coin or mark_px <= 0.0:
        return None

    long_dist = _opt_f(cluster_d.get("nearest_long_dist_pct"))
    short_dist = _opt_f(cluster_d.get("nearest_short_dist_pct"))

    long_in_range = long_dist is None or abs(long_dist) <= cfg.h2_max_wall_dist_pct
    short_in_range = short_dist is None or abs(short_dist) <= cfg.h2_max_wall_dist_pct

    long_wall = (_f(cluster_d.get("long_liq_0_2_usd")) + _f(cluster_d.get("long_liq_2_5_usd"))) if long_in_range else 0.0
    short_wall = (_f(cluster_d.get("short_liq_0_2_usd")) + _f(cluster_d.get("short_liq_2_5_usd"))) if short_in_range else 0.0

    offset_pct = min(cfg.h2_bounce_offset_max_pct, max(cfg.h2_bounce_offset_min_pct, cfg.h2_default_offset_pct))

    # Downside long-liq wall -> place passive ALO long bounce order -1.5%..-3.5% beyond the wall
    if long_wall >= cfg.h2_min_wall_usd and long_wall >= cfg.h2_min_asymmetry_ratio * max(short_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(long_dist) if long_dist is not None else 1.5)
        limit_px = mark_px * (1.0 - (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "long",
            "wall_usd": round(long_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 + cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 - cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    # Upside short-liq wall -> place passive ALO short bounce order +1.5%..+3.5% beyond the wall
    if short_wall >= cfg.h2_min_wall_usd and short_wall >= cfg.h2_min_asymmetry_ratio * max(long_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(short_dist) if short_dist is not None else 1.5)
        limit_px = mark_px * (1.0 + (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "short",
            "wall_usd": round(short_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 - cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 + cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    return None


def _update_dd_and_leverage(state: dict[str, Any]) -> None:
    positions = state.get("positions") or {}
    settlement_positions = state.get("settlement_positions") or {}
    equity = _f(state.get("equity_usd"), 0.0)
    gross_notional = sum(
        max(0.0, _f(p.get("notional_usd"))) for p in positions.values() if p.get("status") == "open"
    ) + sum(max(0.0, _f(p.get("notional_usd"))) for p in settlement_positions.values())
    state["gross_notional_usd"] = round(gross_notional, 2)
    state["gross_leverage"] = round(gross_notional / max(equity, 1.0), 4)

    hwm = max(_f(state.get("hwm_equity_usd"), equity), equity)
    state["hwm_equity_usd"] = round(hwm, 4)
    cur_dd = max(0.0, (hwm - equity) / hwm * 100.0) if hwm > 0.0 else 0.0
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(_f(state.get("max_dd_pct")), cur_dd), 4)


def run_micro_alpha_paper_tick(
    *,
    state_dir: Path,
    cfg: MicroAlphaPaperConfig = MicroAlphaPaperConfig(),
    now_ms: int | None = None,
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None = None,
    snapshot_path: Path | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent :00 Settlement + H2 Liquidation-Wall Bounce paper tick."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = int(state.get("last_tick_ms", 0) or 0)
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    if cfg.min_tick_interval_ms > 0:
        same_prev_hour = prev_ms > 0 and (ts_ms - prev_ms) < cfg.min_tick_interval_ms
    else:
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
                "tick_bounce_pnl_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "settlement_trades": 0,
                "bounce_opened": 0,
                "bounce_closed": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "summary": summary,
            "trades": [],
        }

    snap_obs_ms, clusters, funding_micro = _load_snapshot(snapshot, snapshot_path, state_dir)
    mark_by_coin: dict[str, float] = {}
    cluster_by_coin: dict[str, dict[str, Any]] = {}
    for c in clusters:
        coin = str(c.get("coin") or "").strip().upper()
        px = _f(c.get("mark_px"))
        if coin:
            cluster_by_coin[coin] = c
            if px > 0.0:
                mark_by_coin[coin] = px
    for f_row in funding_micro:
        coin = str(f_row.get("coin") or "").strip().upper()
        px = _f(f_row.get("mark_px"))
        if coin and px > 0.0 and coin not in mark_by_coin:
            mark_by_coin[coin] = px

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    settlement_positions: dict[str, dict[str, Any]] = dict(state.get("settlement_positions") or {})
    settlement_backup = {k: dict(v) for k, v in settlement_positions.items()}
    seen_settlements: list[str] = list(state.get("seen_settlement_keys") or [])
    seen_settlement_set: set[str] = set(seen_settlements)
    prev_snap_obs_ms = int(state.get("snapshot_observed_at_ms") or 0)
    fresh_snapshot = snap_obs_ms > prev_snap_obs_ms or prev_snap_obs_ms == 0
    tick_funding_usd = 0.0
    tick_bounce_pnl_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    settlement_trades = 0
    bounce_opened = 0
    bounce_closed = 0
    closed_this_tick: set[str] = set()

    micro_by_coin: dict[str, dict[str, Any]] = {
        str(r.get("coin") or "").strip().upper(): r
        for r in funding_micro
        if str(r.get("coin") or "").strip()
    }

    # 1. Process existing H2 bounce orders / positions (fill resting ALO, MTM open, TP/SL/time-stop)
    for coin, pos in list(positions.items()):
        mark_px = mark_by_coin.get(coin)
        pos["hours_held"] = round(_f(pos.get("hours_held")) + dt_hours, 2)
        if mark_px is None or mark_px <= 0.0:
            continue

        side = str(pos.get("side") or "long")
        side_sign = 1.0 if side == "long" else -1.0
        limit_px = _f(pos.get("limit_px"))
        notional = _f(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)

        if pos.get("status") == "resting_alo":
            filled = (side == "long" and mark_px <= limit_px) or (side == "short" and mark_px >= limit_px)
            if filled:
                entry_fee = notional * cfg.maker_fee_bps * 1e-4
                tick_costs_usd += entry_fee
                qty = notional / limit_px if limit_px > 0 else 0.0
                mtm = side_sign * qty * (mark_px - limit_px)
                tick_bounce_pnl_usd += mtm
                pos["status"] = "open"
                pos["entry_px"] = limit_px
                pos["last_px"] = mark_px
                pos["qty"] = round(qty, 8)
                pos["cum_pnl_usd"] = round(mtm, 4)
                pos["cum_cost_usd"] = round(entry_fee, 4)
                pos["net_pnl_usd"] = round(mtm - entry_fee, 4)
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "FILL",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": limit_px,
                        "cost_usd": round(entry_fee, 4),
                        "net_pnl_usd": round(mtm - entry_fee, 4),
                        "reason": "alo_wall_bounce_fill",
                    }
                )
        elif pos.get("status") == "open":
            prev_px = _f(pos.get("last_px"), _f(pos.get("entry_px"), mark_px))
            qty = _f(pos.get("qty"), notional / prev_px if prev_px > 0 else 0.0)
            mtm_delta = side_sign * qty * (mark_px - prev_px)
            tick_bounce_pnl_usd += mtm_delta
            pos["last_px"] = mark_px
            pos["cum_pnl_usd"] = round(_f(pos.get("cum_pnl_usd")) + mtm_delta, 4)
            pos["net_pnl_usd"] = round(_f(pos.get("cum_pnl_usd")) - _f(pos.get("cum_cost_usd")), 4)

    # 2. :00 Settlement sleeve — signal selection from historical study, realized PnL from subsequent mark + funding
    for coin, spos in list(settlement_positions.items()):
        opened_snap = int(spos.get("opened_snap_ms") or 0)
        opened_ms = int(spos.get("opened_ms") or 0)
        exit_horizon_min = max(1, int(_f(spos.get("exit_horizon_min"), 5)))
        elapsed_min = ((ts_ms - opened_ms) / 60_000.0) if opened_ms > 0 else float(exit_horizon_min)
        timed_out = cfg.settlement_max_hold_minutes > 0.0 and elapsed_min >= cfg.settlement_max_hold_minutes
        exit_px = mark_by_coin.get(coin)
        if exit_px is None or exit_px <= 0.0:
            if not timed_out:
                continue
            exit_px = _f(spos.get("entry_mark_px"))
            if exit_px <= 0.0:
                continue
        if not timed_out:
            # Only settle against a newer observation after the selected exit horizon has elapsed
            if elapsed_min < float(exit_horizon_min):
                continue
            if not ((snap_obs_ms > opened_snap and opened_snap > 0) or (fresh_snapshot and ts_ms > opened_ms)):
                continue
        entry_px = _f(spos.get("entry_mark_px"))
        notional = _f(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
        side = str(spos.get("side") or "short")
        side_sign = -1.0 if side == "short" else 1.0
        qty = (notional / entry_px) if entry_px > 0.0 else 0.0
        price_pnl = side_sign * qty * (exit_px - entry_px)
        m_row = micro_by_coin.get(coin) or {}
        fund_bps = _f(m_row.get("funding_hourly_bps"), _f(spos.get("funding_hourly_bps")))
        crossed_settlement = (ts_ms // 3_600_000) > (opened_ms // 3_600_000) if opened_ms > 0 else True
        # Short receives positive funding; long receives negative funding, only when spanning :00 settlement boundary
        funding_usd = ((-side_sign) * notional * (fund_bps * 1e-4)) if crossed_settlement else 0.0
        exit_fee = notional * cfg.maker_fee_bps * 1e-4
        tick_funding_usd += funding_usd + price_pnl
        tick_costs_usd += exit_fee
        settlement_trades += 1
        settlement_positions.pop(coin, None)
        trade_rows.append(
            {
                "ts_ms": ts_ms,
                "sleeve": "settlement_00",
                "action": "SETTLEMENT_CLOSE",
                "coin": coin,
                "side": side,
                "notional_usd": notional,
                "price": exit_px,
                "cost_usd": round(exit_fee, 4),
                "net_pnl_usd": round(funding_usd + price_pnl - exit_fee, 4),
                "reason": "settlement_max_hold_timeout" if timed_out else "realized_settlement_exit",
            }
        )

    if not exit_only and fresh_snapshot:
        settle_hour_ms = (ts_ms // 3_600_000) * 3_600_000
        liquid_1m_coins = {str(c).strip().upper() for c in cfg.settlement_liquid_1m_coins}
        qual_micro: list[tuple[float, int, dict[str, Any]]] = []
        for r in funding_micro:
            if _f(r.get("open_interest_usd")) < cfg.settlement_min_oi_usd or _f(r.get("mark_px")) <= 0.0:
                continue
            coin = str(r.get("coin") or "").strip().upper()
            cap_1m = _f(r.get("net_capture_1m_bps"))
            cap_5m = _f(r.get("net_capture_5m_bps"))
            can_enforce_1m = 0 < cfg.min_tick_interval_ms <= 60_000
            if can_enforce_1m and coin in liquid_1m_coins and cap_1m >= cfg.settlement_min_capture_5m_bps:
                selected_cap, exit_horizon_min = cap_1m, 1
            else:
                selected_cap, exit_horizon_min = cap_5m, 5
            if selected_cap >= cfg.settlement_min_capture_5m_bps:
                qual_micro.append((selected_cap, exit_horizon_min, r))
        qual_micro.sort(key=lambda item: -item[0])
        for selected_cap, exit_horizon_min, r in qual_micro[: cfg.max_slots]:
            coin = str(r.get("coin") or "").strip().upper()
            if not coin or coin in settlement_positions:
                continue
            dedup_key = f"{coin}:{settle_hour_ms}"
            if dedup_key in seen_settlement_set:
                continue
            entry_px = _f(r.get("mark_px"))
            notional = cfg.settlement_slot_notional_usd
            entry_fee = notional * cfg.maker_fee_bps * 1e-4
            side = str(r.get("receiver_side") or "short")
            tick_costs_usd += entry_fee
            settlement_positions[coin] = {
                "coin": coin,
                "side": side,
                "notional_usd": notional,
                "entry_mark_px": entry_px,
                "funding_hourly_bps": _f(r.get("funding_hourly_bps")),
                "opened_ms": ts_ms,
                "opened_snap_ms": snap_obs_ms,
                "settlement_hour_ms": settle_hour_ms,
                "exit_horizon_min": exit_horizon_min,
                "entry_lead_sec": cfg.settlement_entry_lead_sec,
            }
            seen_settlements.append(dedup_key)
            seen_settlement_set.add(dedup_key)
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "sleeve": "settlement_00",
                    "action": "SETTLEMENT_OPEN",
                    "coin": coin,
                    "side": side,
                    "notional_usd": notional,
                    "price": entry_px,
                    "cost_usd": round(entry_fee, 4),
                    "net_pnl_usd": round(-entry_fee, 4),
                    "exit_horizon_min": exit_horizon_min,
                    "entry_lead_sec": cfg.settlement_entry_lead_sec,
                    "reason": f"signal_oi>=$10M_hist{exit_horizon_min}m({selected_cap:.2f}bps)",
                }
            )

    # 3. Bounded NAV Sanity Guard
    prev_equity = _f(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tick_funding_usd + tick_bounce_pnl_usd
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
        settlement_positions = settlement_backup
        tick_funding_usd = 0.0
        tick_bounce_pnl_usd = 0.0
        tick_costs_usd = 0.0
        trade_rows = []
        settlement_trades = 0
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1

    # 4. Close H2 bounce positions hitting TP / SL / time-stop (or cancel stale resting ALO)
    if not nav_guard_triggered:
        for coin, pos in list(positions.items()):
            mark_px = mark_by_coin.get(coin)
            hours_held = _f(pos.get("hours_held"))
            if pos.get("status") == "resting_alo":
                if hours_held >= cfg.h2_max_hold_hours or coin not in cluster_by_coin:
                    positions.pop(coin, None)
                    trade_rows.append(
                        {
                            "ts_ms": ts_ms,
                            "sleeve": "h2_bounce",
                            "action": "CANCEL",
                            "coin": coin,
                            "side": pos.get("side", "long"),
                            "notional_usd": pos.get("notional_usd", 0.0),
                            "price": pos.get("limit_px", 0.0),
                            "cost_usd": 0.0,
                            "net_pnl_usd": 0.0,
                            "reason": "alo_expired_or_wall_gone",
                        }
                    )
                continue

            if mark_px is None or mark_px <= 0.0:
                continue
            side = str(pos.get("side") or "long")
            tp_px = _f(pos.get("tp_px"))
            sl_px = _f(pos.get("sl_px"))
            hit_tp = (side == "long" and mark_px >= tp_px) or (side == "short" and mark_px <= tp_px)
            hit_sl = (side == "long" and mark_px <= sl_px) or (side == "short" and mark_px >= sl_px)
            hit_time = hours_held >= cfg.h2_max_hold_hours
            if hit_tp or hit_sl or hit_time:
                notional = _f(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)
                exit_fee = notional * cfg.maker_fee_bps * 1e-4
                tick_costs_usd += exit_fee
                final_net = _f(pos.get("cum_pnl_usd")) - _f(pos.get("cum_cost_usd")) - exit_fee
                bounce_closed += 1
                state["bounce_trades_count"] = int(state.get("bounce_trades_count", 0)) + 1
                reason = "take_profit" if hit_tp else ("stop_loss" if hit_sl else "max_hold_exit")
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "CLOSE",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": mark_px,
                        "cost_usd": round(exit_fee, 4),
                        "net_pnl_usd": round(final_net, 4),
                        "reason": reason,
                    }
                )
                positions.pop(coin, None)
                closed_this_tick.add(coin)

    # 5. Place new H2 Liquidation-Wall Bounce passive ALO orders
    if not exit_only and not nav_guard_triggered and len(positions) < cfg.max_slots:
        bounce_cands: list[dict[str, Any]] = []
        for c in clusters:
            setup = detect_h2_bounce_setup(c, cfg)
            if setup is not None and setup["coin"] not in positions and setup["coin"] not in closed_this_tick:
                bounce_cands.append(setup)
        bounce_cands.sort(key=lambda s: -s["wall_usd"])

        for setup in bounce_cands:
            if len(positions) >= cfg.max_slots:
                break
            coin = setup["coin"]
            positions[coin] = {
                "coin": coin,
                "sleeve": "h2_bounce",
                "status": "resting_alo",
                "side": setup["side"],
                "notional_usd": cfg.bounce_slot_notional_usd,
                "wall_usd": setup["wall_usd"],
                "wall_dist_pct": setup["wall_dist_pct"],
                "bounce_offset_pct": setup["bounce_offset_pct"],
                "limit_px": setup["limit_px"],
                "tp_px": setup["tp_px"],
                "sl_px": setup["sl_px"],
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_pnl_usd": 0.0,
                "cum_cost_usd": 0.0,
                "net_pnl_usd": 0.0,
            }
            bounce_opened += 1
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "sleeve": "h2_bounce",
                    "action": "PLACE_ALO",
                    "coin": coin,
                    "side": setup["side"],
                    "notional_usd": cfg.bounce_slot_notional_usd,
                    "price": setup["limit_px"],
                    "cost_usd": 0.0,
                    "net_pnl_usd": 0.0,
                    "reason": f"wall_${setup['wall_usd']/1e6:.1f}M@{setup['wall_dist_pct']:.1f}%",
                }
            )

    # 6. Finalize equity, drawdown, and persist atomically
    tick_net_pnl = tick_funding_usd + tick_bounce_pnl_usd - tick_costs_usd
    state["equity_usd"] = round(_f(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl, 4)
    state["cum_funding_usd"] = round(_f(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    state["cum_bounce_pnl_usd"] = round(_f(state.get("cum_bounce_pnl_usd")) + tick_bounce_pnl_usd, 4)
    state["cum_costs_usd"] = round(_f(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    state["settlement_trades_count"] = int(state.get("settlement_trades_count", 0)) + settlement_trades
    state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    state["settlement_positions"] = settlement_positions
    state["seen_settlement_keys"] = seen_settlements[-500:]
    state["snapshot_observed_at_ms"] = snap_obs_ms
    _update_dd_and_leverage(state)
    summary = build_summary(state)
    state["summary"] = summary

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_bounce_pnl_usd": round(tick_bounce_pnl_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "settlement_trades": settlement_trades,
        "bounce_opened": bounce_opened,
        "bounce_closed": bounce_closed,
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
        "clusters_scanned": len(clusters),
        "funding_micro_scanned": len(funding_micro),
    }


def format_micro_alpha_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Micro-Alpha Paper Sleeve (:00 Settlement + H2 Bounce · {ts})",
        "",
        f"- **Equity:** `${sm['equity_usd']:,.2f}` (`{sm['return_pct']:+.3f}%` · Share `${sm['share_price']:.4f}` · MaxDD `{sm['max_dd_pct']:.2f}%`)",
        f"- **Open Bounce Orders/Positions:** `{sm['open_positions']}` · Leverage `{sm['leverage']:.2f}x`",
        f"- **Cumulative PnL:** `:00` Settlement `{sm['funding_pnl_usd']:+.2f}$` + H2 Bounce `{st.get('cum_bounce_pnl_usd', 0.0):+.2f}$` - Costs `{sm['costs_usd']:.2f}$`",
        f"- **Activity:** Settlement Trades `{st.get('settlement_trades_count', 0)}` · Closed Bounces `{st.get('bounce_trades_count', 0)}`",
    ]
    if st.get("positions"):
        lines.extend(["", "| Coin | Status | Side | Wall ($M) | Limit Px | TP / SL | Net PnL |", "|---|---|---|---:|---:|---:|---:|"])
        for p in st["positions"].values():
            lines.append(
                f"| `{p['coin']}` | {p['status']} | {p['side']} | ${p['wall_usd']/1e6:.1f}M | "
                f"{p['limit_px']:.4f} | {p['tp_px']:.4f} / {p['sl_px']:.4f} | **{p['net_pnl_usd']:+.2f}$** |"
            )
    return "\n".join(lines) + "\n"


def format_micro_alpha_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    dot = "🟢" if sm["return_pct"] >= 0 else "🔴"
    return (
        f"<h1>⚡ Micro-Alpha Paper (:00 + H2 Bounce) · {html.escape(ts)}</h1>"
        f"<p>{dot} <b>Equity:</b> ${sm['equity_usd']:,.2f} ({sm['return_pct']:+.3f}%)<br>"
        f"<b>Positions:</b> {sm['open_positions']} · Settlement {sm['funding_pnl_usd']:+.2f}$ · Costs -{sm['costs_usd']:.2f}$</p>"
    )
