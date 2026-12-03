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
    settlement_min_capture_1m_bps: float = 0.0
    settlement_post_hour_max_minutes: float = 0.0
    enforce_settlement_entry_window: bool = False
    settlement_beta_hedge: bool = False
    settlement_hedge_coin: str = "BTC"
    settlement_default_beta: float = 1.0
    settlement_blocked_coins: tuple[str, ...] = ()
    max_funding_age_minutes: float = 75.0
    max_snapshot_age_hours: float = 6.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _f(v: object, default: float = 0.0) -> float:
    if isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(v: object) -> float | None:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int_safe(v: object, default: int = 0) -> int:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    if isinstance(v, int):
        return v
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default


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


def _sanitize_bounce_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["sleeve"] = str(pos.get("sleeve") or "h2_bounce")
    pos["status"] = str(pos.get("status") or "resting_alo")
    pos["side"] = str(pos.get("side") or "long")
    pos["notional_usd"] = max(0.0, _f(pos.get("notional_usd"), cfg.bounce_slot_notional_usd))
    pos["wall_usd"] = max(0.0, _f(pos.get("wall_usd"), 0.0))
    pos["wall_dist_pct"] = max(0.0, _f(pos.get("wall_dist_pct"), 0.0))
    pos["bounce_offset_pct"] = max(0.0, _f(pos.get("bounce_offset_pct"), 0.0))
    pos["limit_px"] = max(0.0, _f(pos.get("limit_px"), 0.0))
    pos["tp_px"] = max(0.0, _f(pos.get("tp_px"), 0.0))
    pos["sl_px"] = max(0.0, _f(pos.get("sl_px"), 0.0))
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["hours_held"] = max(0.0, _f(pos.get("hours_held"), 0.0))
    pos["cum_pnl_usd"] = _f(pos.get("cum_pnl_usd"), 0.0)
    pos["cum_cost_usd"] = _f(pos.get("cum_cost_usd"), 0.0)
    pos["net_pnl_usd"] = _f(pos.get("net_pnl_usd"), pos["cum_pnl_usd"] - pos["cum_cost_usd"])
    if "entry_px" in pos:
        pos["entry_px"] = max(0.0, _f(pos.get("entry_px"), pos["limit_px"]))
    if "last_px" in pos:
        pos["last_px"] = max(0.0, _f(pos.get("last_px"), pos.get("entry_px", pos["limit_px"])))
    if "qty" in pos:
        pos["qty"] = max(0.0, _f(pos.get("qty"), 0.0))
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _sanitize_settlement_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["side"] = str(pos.get("side") or "short")
    pos["notional_usd"] = max(0.0, _f(pos.get("notional_usd"), cfg.settlement_slot_notional_usd))
    pos["entry_mark_px"] = max(0.0, _f(pos.get("entry_mark_px"), 0.0))
    pos["funding_hourly_bps"] = _f(pos.get("funding_hourly_bps"), 0.0)
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["opened_snap_ms"] = max(0, _int_safe(pos.get("opened_snap_ms"), 0))
    pos["settlement_hour_ms"] = max(0, _int_safe(pos.get("settlement_hour_ms"), 0))
    pos["exit_horizon_min"] = max(1, _int_safe(pos.get("exit_horizon_min"), 5))
    pos["entry_lead_sec"] = max(0, _int_safe(pos.get("entry_lead_sec"), cfg.settlement_entry_lead_sec))
    pos["beta_hedged"] = bool(pos.get("beta_hedged", False))
    if "hedge_coin" in pos:
        pos["hedge_coin"] = str(pos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
    for hk in ("hedge_entry_px", "hedge_notional_usd"):
        if hk in pos:
            pos[hk] = max(0.0, _f(pos.get(hk), 0.0))
    if "hedge_funding_hourly_bps" in pos:
        pos["hedge_funding_hourly_bps"] = _f(pos.get("hedge_funding_hourly_bps"), 0.0)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            st = None
        if isinstance(st, dict):
            start_cap = _f(st.get("starting_capital_usd"), cfg.starting_capital_usd)
            if start_cap <= 0.0:
                start_cap = cfg.starting_capital_usd
            st["starting_capital_usd"] = start_cap
            st["equity_usd"] = _f(st.get("equity_usd"), start_cap)
            st["hwm_equity_usd"] = max(start_cap, _f(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
            st["max_dd_pct"] = max(0.0, _f(st.get("max_dd_pct"), 0.0))
            st["current_dd_pct"] = max(0.0, _f(st.get("current_dd_pct"), 0.0))
            st["cum_funding_usd"] = _f(st.get("cum_funding_usd"), 0.0)
            st["cum_bounce_pnl_usd"] = _f(st.get("cum_bounce_pnl_usd"), 0.0)
            st["cum_costs_usd"] = _f(st.get("cum_costs_usd"), 0.0)
            st["last_tick_ms"] = max(0, _int_safe(st.get("last_tick_ms"), 0))
            st["last_clamped_ms"] = max(0, _int_safe(st.get("last_clamped_ms"), 0))
            st["snapshot_observed_at_ms"] = max(0, _int_safe(st.get("snapshot_observed_at_ms"), 0))
            raw_positions = st.get("positions")
            if isinstance(raw_positions, dict):
                clean_positions: dict[str, dict[str, Any]] = {}
                for k, v in raw_positions.items():
                    if isinstance(v, dict):
                        sp = _sanitize_bounce_position(v, cfg)
                        if not sp["coin"]:
                            sp["coin"] = str(k).strip().upper()
                        clean_positions[str(k)] = sp
                st["positions"] = clean_positions
            else:
                st["positions"] = {}
            raw_settlement = st.get("settlement_positions")
            if isinstance(raw_settlement, dict):
                clean_settlement: dict[str, dict[str, Any]] = {}
                for k, v in raw_settlement.items():
                    if isinstance(v, dict):
                        ssp = _sanitize_settlement_position(v, cfg)
                        if not ssp["coin"]:
                            ssp["coin"] = str(k).strip().upper()
                        clean_settlement[str(k)] = ssp
                st["settlement_positions"] = clean_settlement
            else:
                st["settlement_positions"] = {}
            raw_seen = st.get("seen_settlement_keys")
            st["seen_settlement_keys"] = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
            st["settlement_trades_count"] = max(0, _int_safe(st.get("settlement_trades_count"), 0))
            st["bounce_trades_count"] = max(0, _int_safe(st.get("bounce_trades_count"), 0))
            st["nav_guard_triggers"] = max(0, _int_safe(st.get("nav_guard_triggers"), 0))
            st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
            st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
            ng_pend = _int_safe(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            st["nav_guard_pending_ret_pct"] = _opt_f(st.get("nav_guard_pending_ret_pct"))
            for opt_num_k in ("gross_notional_usd", "gross_leverage"):
                if opt_num_k in st:
                    st[opt_num_k] = max(0.0, _f(st.get(opt_num_k), 0.0))
            if isinstance(st.get("summary"), dict):
                st["summary"] = build_summary(st)
            for k, v in list(st.items()):
                if isinstance(v, float) and not math.isfinite(v):
                    st[k] = 0.0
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
        "snapshot_observed_at_ms": 0,
        "positions": {},
        "settlement_positions": {},
        "seen_settlement_keys": [],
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
                max(0, _int_safe(snapshot.observed_at_ms, 0)),
                [_to_dict(c) for c in snapshot.clusters],
                [_to_dict(f) for f in snapshot.funding_micro],
            )
        obs = max(0, _int_safe(snapshot.get("observed_at_ms"), 0))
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
                    obs = max(0, _int_safe(doc.get("observed_at_ms"), 0))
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
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    open_filled = [p for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"]
    gross_notional = sum(max(0.0, _f(p.get("notional_usd"))) for p in open_filled) + sum(
        max(0.0, _f(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict)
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
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    equity = _f(state.get("equity_usd"), 0.0)
    gross_notional = sum(
        max(0.0, _f(p.get("notional_usd"))) for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"
    ) + sum(max(0.0, _f(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict))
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
    live_marks: dict[str, float] | None = None,
    live_funding_hourly_bps: dict[str, float] | None = None,
    settled_funding_hourly_bps: dict[str, float] | None = None,
    live_betas: dict[str, float] | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent :00 Settlement + H2 Liquidation-Wall Bounce paper tick."""
    now_f = _opt_f(now_ms)
    ts_ms = int(now_f if now_f is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = max(0, _int_safe(state.get("last_tick_ms"), 0))
    last_clamped_ms = max(0, _int_safe(state.get("last_clamped_ms"), 0))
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
    has_live_marks = False
    if isinstance(live_marks, dict):
        for lm_coin, lm_px in live_marks.items():
            c_u = str(lm_coin or "").strip().upper()
            px_v = _f(lm_px)
            if c_u and px_v > 0.0:
                mark_by_coin[c_u] = px_v
                has_live_marks = True

    snap_funding_bps_by_coin: dict[str, float] = {}
    for f_row in funding_micro:
        c_u = str(f_row.get("coin") or "").strip().upper()
        if c_u and f_row.get("funding_hourly_bps") is not None:
            snap_funding_bps_by_coin[c_u] = _f(f_row.get("funding_hourly_bps"))
    has_live_funding = False
    live_funding_map: dict[str, float] = {}
    if isinstance(live_funding_hourly_bps, dict):
        for lf_coin, lf_bps in live_funding_hourly_bps.items():
            c_u = str(lf_coin or "").strip().upper()
            f_val = _opt_f(lf_bps)
            if c_u and f_val is not None:
                live_funding_map[c_u] = f_val
                has_live_funding = True
    # Entry funding map merges empirical snapshot with pre-:00 live metaAndAssetCtxs funding;
    # post-:00 settlement exits NEVER use live_funding_map (which reflects the new hour's rate).
    entry_funding_bps_by_coin: dict[str, float] = {**snap_funding_bps_by_coin, **live_funding_map}
    settled_funding_map: dict[str, float] = {}
    if isinstance(settled_funding_hourly_bps, dict):
        for sf_coin, sf_bps in settled_funding_hourly_bps.items():
            c_u = str(sf_coin or "").strip().upper()
            sf_val = _opt_f(sf_bps)
            if c_u and sf_val is not None:
                settled_funding_map[c_u] = sf_val

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    raw_positions = state.get("positions")
    positions: dict[str, dict[str, Any]] = (
        {str(k): _sanitize_bounce_position(v, cfg) for k, v in raw_positions.items() if isinstance(v, dict)}
        if isinstance(raw_positions, dict)
        else {}
    )
    positions_backup = {k: dict(v) for k, v in positions.items()}
    raw_settlement = state.get("settlement_positions")
    settlement_positions: dict[str, dict[str, Any]] = (
        {str(k): _sanitize_settlement_position(v, cfg) for k, v in raw_settlement.items() if isinstance(v, dict)}
        if isinstance(raw_settlement, dict)
        else {}
    )
    settlement_backup = {k: dict(v) for k, v in settlement_positions.items()}
    raw_seen = state.get("seen_settlement_keys")
    seen_settlements: list[str] = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
    seen_settlement_set: set[str] = set(seen_settlements)
    prev_snap_obs_ms = max(0, _int_safe(state.get("snapshot_observed_at_ms"), 0))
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
        opened_snap = max(0, _int_safe(spos.get("opened_snap_ms"), 0))
        opened_ms = max(0, _int_safe(spos.get("opened_ms"), 0))
        exit_horizon_min = max(1, _int_safe(spos.get("exit_horizon_min"), 5))
        elapsed_min = ((ts_ms - opened_ms) / 60_000.0) if opened_ms > 0 else float(exit_horizon_min)
        crossed_settlement = (ts_ms // 3_600_000) > (opened_ms // 3_600_000) if opened_ms > 0 else True
        min_after_hour = ((ts_ms - (ts_ms // 3_600_000) * 3_600_000) / 60_000.0) if crossed_settlement else 0.0
        post_hour_expired = (
            cfg.settlement_post_hour_max_minutes > 0.0
            and crossed_settlement
            and min_after_hour >= 1.0
        )
        timed_out = (
            (cfg.settlement_max_hold_minutes > 0.0 and elapsed_min >= cfg.settlement_max_hold_minutes)
            or (
                cfg.settlement_post_hour_max_minutes > 0.0
                and crossed_settlement
                and min_after_hour >= cfg.settlement_post_hour_max_minutes
            )
        )
        exit_px = mark_by_coin.get(coin)
        if exit_px is None or exit_px <= 0.0:
            if not timed_out:
                continue
            exit_px = _f(spos.get("entry_mark_px"))
            if exit_px <= 0.0:
                continue
        if not timed_out and not post_hour_expired:
            # Only settle against a newer observation (or live mark) after the selected exit horizon has elapsed
            if elapsed_min < float(exit_horizon_min):
                continue
            if not (
                (snap_obs_ms > opened_snap and opened_snap > 0)
                or (fresh_snapshot and ts_ms > opened_ms)
                or (has_live_marks and ts_ms > opened_ms)
            ):
                continue
        entry_px = _f(spos.get("entry_mark_px"))
        notional = _f(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
        side = str(spos.get("side") or "short")
        side_sign = -1.0 if side == "short" else 1.0
        qty = (notional / entry_px) if entry_px > 0.0 else 0.0
        price_pnl = side_sign * qty * (exit_px - entry_px)
        hedge_pnl = 0.0
        hedge_exit_fee = 0.0
        hedge_funding_usd = 0.0
        if bool(spos.get("beta_hedged", False)):
            h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
            h_entry_px = _f(spos.get("hedge_entry_px"))
            h_ntl = _f(spos.get("hedge_notional_usd"))
            h_exit_px = _f(mark_by_coin.get(h_coin), h_entry_px)
            if h_entry_px > 0.0 and h_exit_px > 0.0 and h_ntl > 0.0:
                hedge_sign = -side_sign
                hedge_pnl = hedge_sign * (h_ntl / h_entry_px) * (h_exit_px - h_entry_px)
                hedge_exit_fee = h_ntl * cfg.maker_fee_bps * 1e-4
                if crossed_settlement:
                    if h_coin in settled_funding_map:
                        h_fund_bps = settled_funding_map[h_coin]
                    elif spos.get("hedge_funding_hourly_bps") is not None:
                        h_fund_bps = _f(spos.get("hedge_funding_hourly_bps"), 0.0)
                    else:
                        h_fund_bps = _f(snap_funding_bps_by_coin.get(h_coin), 0.0)
                    # Long hedge (+1) pays positive funding (-h_fund_bps); short hedge (-1) receives positive funding (+h_fund_bps)
                    hedge_funding_usd = (-hedge_sign) * h_ntl * (h_fund_bps * 1e-4)
        m_row = micro_by_coin.get(coin) or {}
        if coin in settled_funding_map:
            fund_bps = settled_funding_map[coin]
        elif spos.get("funding_hourly_bps") is not None:
            fund_bps = _f(spos.get("funding_hourly_bps"))
        else:
            fund_bps = _f(snap_funding_bps_by_coin.get(coin), _f(m_row.get("funding_hourly_bps")))
        # Short receives positive funding; long receives negative funding, only when spanning :00 settlement boundary
        primary_funding_usd = ((-side_sign) * notional * (fund_bps * 1e-4)) if crossed_settlement else 0.0
        funding_usd = primary_funding_usd + hedge_funding_usd
        exit_fee = notional * cfg.maker_fee_bps * 1e-4 + hedge_exit_fee
        tick_funding_usd += funding_usd + price_pnl + hedge_pnl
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
                "net_pnl_usd": round(funding_usd + price_pnl + hedge_pnl - exit_fee, 4),
                "reason": "settlement_max_hold_timeout" if timed_out else "realized_settlement_exit",
            }
        )

    utc_minute = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).minute
    entry_window_ok = (not cfg.enforce_settlement_entry_window) or (55 <= utc_minute <= 59)
    snap_age_ms = (ts_ms - snap_obs_ms) if (snap_obs_ms > 0 and ts_ms >= snap_obs_ms) else float("inf")
    funding_obs_fresh = (
        cfg.max_funding_age_minutes <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_funding_age_minutes * 60_000.0)
        or has_live_funding
    )
    study_obs_fresh = (
        cfg.max_snapshot_age_hours <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_snapshot_age_hours * 3_600_000.0)
    )
    if cfg.enforce_settlement_entry_window:
        can_open_settlement = (
            study_obs_fresh
            and funding_obs_fresh
            and (fresh_snapshot or has_live_marks or has_live_funding)
        )
    else:
        can_open_settlement = fresh_snapshot and (prev_snap_obs_ms == 0 or study_obs_fresh)
    if not exit_only and entry_window_ok and can_open_settlement:
        settle_hour_ms = (
            ((ts_ms // 3_600_000) + 1) * 3_600_000
            if (cfg.enforce_settlement_entry_window and utc_minute >= 55)
            else (ts_ms // 3_600_000) * 3_600_000
        )
        liquid_1m_coins = {str(c).strip().upper() for c in cfg.settlement_liquid_1m_coins}
        blocked_coins = {str(c).strip().upper() for c in cfg.settlement_blocked_coins if str(c).strip()}
        live_betas_u = {
            str(k).strip().upper(): float(v)
            for k, v in (live_betas or {}).items()
            if _opt_f(v) is not None
        }
        qual_micro: list[tuple[float, int, dict[str, Any], float, str]] = []
        for r in funding_micro:
            coin = str(r.get("coin") or "").strip().upper()
            if not coin or coin in blocked_coins:
                continue
            eff_mark_px = _f(mark_by_coin.get(coin), _f(r.get("mark_px")))
            if _f(r.get("open_interest_usd")) < cfg.settlement_min_oi_usd or eff_mark_px <= 0.0:
                continue
            snap_fund_bps = _f(r.get("funding_hourly_bps"))
            snap_side = str(r.get("receiver_side") or ("short" if snap_fund_bps >= 0.0 else "long"))
            if coin in live_funding_map:
                eff_fund_bps = live_funding_map[coin]
                if abs(eff_fund_bps) < 1e-6:
                    continue
                eff_side = "short" if eff_fund_bps > 0.0 else "long"
                if eff_side != snap_side:
                    # Live funding flipped sign since empirical snapshot -> do not enter stale direction!
                    continue
                live_fund_delta_bps = abs(eff_fund_bps) - abs(snap_fund_bps)
            else:
                eff_fund_bps = snap_fund_bps
                eff_side = snap_side
                live_fund_delta_bps = 0.0
            cap_1m = _f(r.get("net_capture_1m_bps")) + live_fund_delta_bps
            cap_5m = _f(r.get("net_capture_5m_bps")) + live_fund_delta_bps
            hedge_fund_drag_bps = 0.0
            if cfg.settlement_beta_hedge:
                cand_h_chk = "ETH" if coin == "BTC" else cfg.settlement_hedge_coin.strip().upper()
                h_px_chk = _f(mark_by_coin.get(cand_h_chk))
                raw_beta_chk = (
                    _opt_f(live_betas_u.get(coin))
                    if coin in live_betas_u
                    else _opt_f(r.get("beta_btc"))
                )
                if raw_beta_chk is None:
                    raw_beta_chk = _f(cfg.settlement_default_beta, 1.0)
                if h_px_chk <= 0.0 or raw_beta_chk <= 0.0:
                    # Fail-closed: never open an unhedged directional settlement trade when beta hedge is required
                    continue
                beta_chk = max(0.5, min(2.5, raw_beta_chk))
                h_fund_chk = _f(entry_funding_bps_by_coin.get(cand_h_chk), 0.0)
                side_sgn_chk = -1.0 if eff_side == "short" else 1.0
                hedge_sgn_chk = -side_sgn_chk
                # Signed hedge funding contribution per 1x primary notional in bps
                hedge_fund_contrib_bps = (-hedge_sgn_chk) * beta_chk * h_fund_chk
                hedge_fund_drag_bps = hedge_fund_contrib_bps
            eff_cap_1m = cap_1m + hedge_fund_drag_bps
            eff_cap_5m = cap_5m + hedge_fund_drag_bps
            if eff_cap_1m < cfg.settlement_min_capture_1m_bps:
                continue
            can_enforce_1m = 0 < cfg.min_tick_interval_ms <= 60_000
            if can_enforce_1m and coin in liquid_1m_coins and eff_cap_1m >= cfg.settlement_min_capture_5m_bps:
                selected_cap, exit_horizon_min = eff_cap_1m, 1
            else:
                selected_cap, exit_horizon_min = eff_cap_5m, 5
            if selected_cap >= cfg.settlement_min_capture_5m_bps:
                qual_micro.append((selected_cap, exit_horizon_min, r, eff_fund_bps, eff_side))
        qual_micro.sort(key=lambda item: -item[0])
        for selected_cap, exit_horizon_min, r, eff_fund_bps, side in qual_micro[: cfg.max_slots]:
            coin = str(r.get("coin") or "").strip().upper()
            if not coin or coin in blocked_coins or coin in settlement_positions:
                continue
            dedup_key = f"{coin}:{settle_hour_ms}"
            if dedup_key in seen_settlement_set:
                continue
            entry_px = _f(mark_by_coin.get(coin), _f(r.get("mark_px")))
            notional = cfg.settlement_slot_notional_usd
            entry_fee = notional * cfg.maker_fee_bps * 1e-4
            beta_hedged = False
            hedge_coin = ""
            hedge_entry_px = 0.0
            hedge_notional = 0.0
            hedge_fund_bps_open = 0.0
            if cfg.settlement_beta_hedge:
                cand_h = "ETH" if coin == "BTC" else cfg.settlement_hedge_coin.strip().upper()
                h_px = _f(mark_by_coin.get(cand_h))
                raw_beta = (
                    _opt_f(live_betas_u.get(coin))
                    if coin in live_betas_u
                    else _opt_f(r.get("beta_btc"))
                )
                if raw_beta is None:
                    raw_beta = _f(cfg.settlement_default_beta, 1.0)
                if h_px <= 0.0 or raw_beta <= 0.0:
                    continue
                beta_val = max(0.5, min(2.5, raw_beta))
                beta_hedged = True
                hedge_coin = cand_h
                hedge_entry_px = h_px
                hedge_notional = round(notional * beta_val, 2)
                hedge_fund_bps_open = _f(entry_funding_bps_by_coin.get(cand_h), 0.0)
                entry_fee += hedge_notional * cfg.maker_fee_bps * 1e-4
            tick_costs_usd += entry_fee
            settlement_positions[coin] = {
                "coin": coin,
                "side": side,
                "notional_usd": notional,
                "entry_mark_px": entry_px,
                "funding_hourly_bps": eff_fund_bps,
                "opened_ms": ts_ms,
                "opened_snap_ms": snap_obs_ms,
                "settlement_hour_ms": settle_hour_ms,
                "exit_horizon_min": exit_horizon_min,
                "entry_lead_sec": cfg.settlement_entry_lead_sec,
                "beta_hedged": beta_hedged,
                "hedge_coin": hedge_coin,
                "hedge_entry_px": hedge_entry_px,
                "hedge_notional_usd": hedge_notional,
                "hedge_funding_hourly_bps": hedge_fund_bps_open,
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
    pending_ms_f = _opt_f(state.get("nav_guard_pending_ms"))
    nav_guard_pending: int | None = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f > 0.0) else None
    nav_guard_pending_ret: float | None = _opt_f(state.get("nav_guard_pending_ret_pct"))
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
    )
    nav_guard_triggered = False
    nav_guard_reason = ""
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted >=1h; accepted"
            nav_guard_pending = None
            nav_guard_pending_ret = None
        else:
            nav_guard_triggered = True
            nav_guard_reason = (
                "Tick NAV jump non-finite; clamped"
                if not math.isfinite(raw_ret_pct)
                else f"NAV jump {raw_ret_pct:+.2f}% reversed vs pending {nav_guard_pending_ret:+.2f}%; clamped"
            )
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
    elif jump_exceeded:
        nav_guard_triggered = True
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
        nav_guard_reason = (
            "Tick NAV jump non-finite; clamped"
            if not math.isfinite(raw_ret_pct)
            else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeds +/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamped"
        )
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
        state["nav_guard_triggers"] = max(0, _int_safe(state.get("nav_guard_triggers"), 0)) + 1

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
                state["bounce_trades_count"] = max(0, _int_safe(state.get("bounce_trades_count"), 0)) + 1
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
    state["settlement_trades_count"] = max(0, _int_safe(state.get("settlement_trades_count"), 0)) + settlement_trades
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
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms)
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
