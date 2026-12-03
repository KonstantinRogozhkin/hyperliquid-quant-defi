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
    max_breakeven_ttm_ratio: float = 0.25
    min_spread_apr_pct: float = 4.0
    hold_to_maturity: bool = True
    exit_edge_apr_pct: float = -25.0
    exit_confirm_ticks: int = 3
    min_entry_edge_apr_pct: float = 0.0
    max_payback_ttm_share: float = 0.0
    max_missing_ticks: int = 3
    max_tick_nav_jump_pct: float = 8.0
    use_term_ewma_exit_reference: bool = False
    floating_ewma_tau_hours: float = 168.0
    min_hold_hours_before_exit: float = 0.0
    min_cum_neg_bleed_bps_for_exit: float = 0.0
    min_abs_fixed_apr_pct: float = 0.0
    require_exit_beats_cost: bool = True
    use_limit_exit_order: bool = False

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


def _sanitize_boros_position(raw_pos: dict[str, Any], cfg: BorosPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["low_edge_streak"] = max(0, _int_safe(pos.get("low_edge_streak"), 0))
    pos["missing_ticks"] = max(0, _int_safe(pos.get("missing_ticks"), 0))
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["notional_usd"] = max(0.0, _f(pos.get("notional_usd"), cfg.slot_notional_usd))
    pos["collateral_posted_usd"] = max(0.0, _f(pos.get("collateral_posted_usd"), 0.0))
    entry_fixed = _f(pos.get("entry_fixed_apr_pct"), 0.0)
    pos["entry_fixed_apr_pct"] = entry_fixed
    last_float = _f(pos.get("last_floating_apr_pct"), entry_fixed)
    pos["last_floating_apr_pct"] = last_float
    pos["ewma_floating_apr_pct"] = _f(pos.get("ewma_floating_apr_pct"), last_float)
    pos["last_mark_apr_pct"] = _f(pos.get("last_mark_apr_pct"), last_float)
    pos["days_to_maturity"] = max(0.0, _f(pos.get("days_to_maturity"), 0.0))
    for opt_k in ("breakeven_days", "spread_abs_apr_pct", "hurdle_apr_pct", "entry_edge_apr_pct", "cum_neg_bleed_bps"):
        if opt_k in pos:
            pos[opt_k] = _f(pos.get(opt_k), 0.0)
    pos["mtm_value_usd"] = _f(pos.get("mtm_value_usd"), 0.0)
    pos["hours_held"] = max(0.0, _f(pos.get("hours_held"), 0.0))
    pos["cum_funding_usd"] = _f(pos.get("cum_funding_usd"), 0.0)
    pos["cum_cost_usd"] = _f(pos.get("cum_cost_usd"), 0.0)
    pos["is_spread_market"] = bool(pos.get("is_spread_market", False))
    pos["floating_reference_source"] = str(pos.get("floating_reference_source") or "boros_api")
    pos["net_pnl_usd"] = _f(
        pos.get("net_pnl_usd"),
        pos["cum_funding_usd"] + pos["mtm_value_usd"] - pos["cum_cost_usd"],
    )
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: BorosPaperConfig) -> dict[str, Any]:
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
            st["cum_mtm_usd"] = _f(st.get("cum_mtm_usd"), 0.0)
            st["cum_costs_usd"] = _f(st.get("cum_costs_usd"), 0.0)
            st["last_tick_ms"] = _int_safe(st.get("last_tick_ms"), 0)
            st["last_clamped_ms"] = _int_safe(st.get("last_clamped_ms"), 0)
            raw_positions = st.get("positions")
            if isinstance(raw_positions, dict):
                st["positions"] = {
                    str(mid): _sanitize_boros_position(pos_v, cfg)
                    for mid, pos_v in raw_positions.items()
                    if isinstance(pos_v, dict)
                }
            else:
                st["positions"] = {}
            st["closed_trades_count"] = max(0, _int_safe(st.get("closed_trades_count"), 0))
            st["nav_guard_triggers"] = max(0, _int_safe(st.get("nav_guard_triggers"), 0))
            st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
            st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
            ng_pend = _int_safe(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            st["nav_guard_pending_ret_pct"] = _opt_f(st.get("nav_guard_pending_ret_pct"))
            st["free_collateral_usd"] = max(0.0, _f(st.get("free_collateral_usd"), st["equity_usd"]))
            raw_ewma = st.get("floating_ewma_by_market")
            if isinstance(raw_ewma, dict):
                clean_ewma: dict[str, dict[str, Any]] = {}
                for mk_id, rec in raw_ewma.items():
                    if isinstance(rec, dict):
                        v_opt = _opt_f(rec.get("val"))
                        if v_opt is not None:
                            clean_ewma[str(mk_id)] = {
                                "val": round(v_opt, 4),
                                "last_ms": max(0, _int_safe(rec.get("last_ms"), 0)),
                                "samples": max(1, _int_safe(rec.get("samples"), 1)),
                            }
                st["floating_ewma_by_market"] = clean_ewma
            else:
                st["floating_ewma_by_market"] = {}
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
        "floating_ewma_by_market": {},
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
            return int(_f(snapshot.observed_at_ms, 0.0)), [_normalize_market(m) for m in snapshot.markets]
        obs = int(_f(snapshot.get("observed_at_ms"), 0.0))
        raw_mkts = snapshot.get("markets") or []
        return obs, [_normalize_market(m) for m in raw_mkts if isinstance(m, (dict, BorosActiveMarket))]

    candidates = [snapshot_path] if snapshot_path is not None else [state_dir.parent / "hl_boros" / "snapshot.json"]
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = int(_f(doc.get("observed_at_ms"), 0.0))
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


def _evaluate_candidate(
    mkt: dict[str, Any],
    cfg: BorosPaperConfig,
    *,
    ewma_floating_apr_pct: float | None = None,
) -> dict[str, Any] | None:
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
    is_spread_mkt = (
        bool(mkt.get("is_spread_market", False))
        or "GATE" in str(mkt.get("name") or "").upper()
        or "GATE" in str(mkt.get("symbol") or "").upper()
    )
    ref_source = str(mkt.get("floating_reference_source") or "boros_api")
    spread_flt = _opt_f(mkt.get("spread_floating_apr_pct"))
    floating_apr = _opt_f(mkt.get("floating_apr_pct"))
    if is_spread_mkt and spread_flt is not None and (floating_apr is None or ref_source == "hl_minus_gate_live"):
        floating_apr = spread_flt
    if floating_apr is None:
        return None
    ref_float = (
        ewma_floating_apr_pct
        if (cfg.use_term_ewma_exit_reference and ewma_floating_apr_pct is not None)
        else floating_apr
    )
    bid_apr = _opt_f(mkt.get("best_bid_apr_pct"))
    ask_apr = _opt_f(mkt.get("best_ask_apr_pct"))

    long_edge = (
        min(floating_apr - ask_apr, ref_float - ask_apr)
        if (ask_apr is not None and cfg.use_term_ewma_exit_reference)
        else ((floating_apr - ask_apr) if ask_apr is not None else None)
    )
    short_edge = (
        min(bid_apr - floating_apr, bid_apr - ref_float)
        if (bid_apr is not None and cfg.use_term_ewma_exit_reference)
        else ((bid_apr - floating_apr) if bid_apr is not None else None)
    )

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
    if cfg.min_abs_fixed_apr_pct > 0.0 and abs(float(entry_fixed_apr)) < cfg.min_abs_fixed_apr_pct:
        return None
    if cfg.max_payback_ttm_share > 0.0:
        rt_fee_bps = cfg.perp_round_trip_cost_bps + cfg.boros_fee_bps
        if best_edge <= 0.0:
            return None
        payback_days = (rt_fee_bps / 100.0) / (best_edge / 365.0)
        if payback_days > cfg.max_payback_ttm_share * days:
            return None

    spread_abs = min(abs(float(entry_fixed_apr) - floating_apr), abs(float(entry_fixed_apr) - ref_float))
    if cfg.min_spread_apr_pct > 0.0 and spread_abs < cfg.min_spread_apr_pct:
        return None

    rt_cost_bps = max(0.0, float(cfg.perp_round_trip_cost_bps)) + max(0.0, float(cfg.boros_fee_bps))
    breakeven_days = ((rt_cost_bps / 100.0) / best_edge) * 365.0 if best_edge > 1e-9 else math.inf
    if cfg.max_breakeven_ttm_ratio > 0.0 and breakeven_days > cfg.max_breakeven_ttm_ratio * days:
        return None

    return {
        "market_id": str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name")),
        "name": str(mkt.get("name") or ""),
        "symbol": str(mkt.get("symbol") or ""),
        "underlying": str(mkt.get("underlying") or ""),
        "side": best_side,
        "entry_fixed_apr_pct": float(entry_fixed_apr),
        "floating_apr_pct": floating_apr,
        "ewma_floating_apr_pct": round(ref_float, 4),
        "mark_apr_pct": _f(mkt.get("mark_apr_pct"), floating_apr),
        "days_to_maturity": days,
        "edge_apr_pct": round(best_edge, 4),
        "spread_abs_apr_pct": round(spread_abs, 4),
        "breakeven_days": round(breakeven_days, 3),
        "hurdle_apr_pct": hurdle,
        "collateral_symbol": str(mkt.get("collateral_symbol") or "USDT0"),
        "is_spread_market": is_spread_mkt,
        "floating_reference_source": ref_source,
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
    now_f = _opt_f(now_ms)
    ts_ms = int(now_f if now_f is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = _int_safe(state.get("last_tick_ms"), 0)
    last_clamped_ms = _int_safe(state.get("last_clamped_ms"), 0)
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
    ewma_map: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (state.get("floating_ewma_by_market") or {}).items() if isinstance(v, dict)
    }
    ewma_backup = {k: dict(v) for k, v in ewma_map.items()}
    tau_ewma_h = max(1.0, float(cfg.floating_ewma_tau_hours))
    for mk_id, mkt_row in mkt_by_id.items():
        is_spread_row = (
            bool(mkt_row.get("is_spread_market", False))
            or "GATE" in str(mkt_row.get("name") or "").upper()
            or "GATE" in str(mkt_row.get("symbol") or "").upper()
        )
        if is_spread_row:
            spread_flt = _opt_f(mkt_row.get("spread_floating_apr_pct"))
            flt_opt = spread_flt if spread_flt is not None else _opt_f(mkt_row.get("floating_apr_pct"))
            hl_ew7 = _opt_f(mkt_row.get("hl_ewma_7d_floating_apr_pct"))
            gate_ew7 = _opt_f(mkt_row.get("gate_ewma_7d_floating_apr_pct"))
            if hl_ew7 is not None and gate_ew7 is not None:
                ext_ewma: float | None = hl_ew7 - gate_ew7
            else:
                ext_ewma = _opt_f(mkt_row.get("spread_ewma_7d_floating_apr_pct"))
                if ext_ewma is None and str(mkt_row.get("floating_reference_source") or "") == "hl_minus_gate_live":
                    ext_ewma = _opt_f(mkt_row.get("ewma_7d_floating_apr_pct"))
        else:
            flt_opt = _opt_f(mkt_row.get("floating_apr_pct"))
            ext_ewma = _opt_f(mkt_row.get("ewma_7d_floating_apr_pct"))
            if ext_ewma is None:
                ext_ewma = _opt_f(mkt_row.get("ewma_14d_floating_apr_pct"))
        if flt_opt is None:
            continue
        prev_ew = ewma_map.get(mk_id)
        if ext_ewma is not None:
            ewma_map[mk_id] = {
                "val": round(ext_ewma, 4),
                "last_ms": ts_ms,
                "samples": max(2, _int_safe((prev_ew or {}).get("samples"), 2)),
            }
        elif not isinstance(prev_ew, dict) or _opt_f(prev_ew.get("val")) is None:
            ewma_map[mk_id] = {"val": round(flt_opt, 4), "last_ms": ts_ms, "samples": 1}
        else:
            last_ew_ms = _int_safe(prev_ew.get("last_ms"), 0)
            dt_ew_h = max(0.0, (ts_ms - last_ew_ms) / 3_600_000.0) if last_ew_ms > 0 else dt_hours
            if dt_ew_h > 0.0:
                alpha_ew = 1.0 - math.exp(-dt_ew_h / tau_ewma_h)
                new_ew = alpha_ew * flt_opt + (1.0 - alpha_ew) * _f(prev_ew.get("val"), flt_opt)
                ewma_map[mk_id] = {
                    "val": round(new_ew, 4),
                    "last_ms": ts_ms,
                    "samples": _int_safe(prev_ew.get("samples"), 1) + 1,
                }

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

        prev_rem_days = max(0.0, _f(pos.get("days_to_maturity")))
        accrual_hours = min(dt_hours, prev_rem_days * 24.0) if dt_hours > 0.0 else 0.0
        if mkt is None:
            pos["missing_ticks"] = _int_safe(pos.get("missing_ticks"), 0) + 1
            live_float = _f(pos.get("last_floating_apr_pct"), entry_fixed)
            live_mark = _f(pos.get("last_mark_apr_pct"), entry_fixed)
            rem_days = max(0.0, prev_rem_days - (dt_hours / 24.0))
        else:
            pos["missing_ticks"] = 0
            is_spread_pos = (
                bool(mkt.get("is_spread_market", pos.get("is_spread_market", False)))
                or "GATE" in str(mkt.get("name") or pos.get("name") or "").upper()
            )
            spread_flt_pos = _opt_f(mkt.get("spread_floating_apr_pct"))
            if is_spread_pos and spread_flt_pos is not None:
                live_float = spread_flt_pos
            else:
                live_float = _f(mkt.get("floating_apr_pct"), entry_fixed)
            pos["is_spread_market"] = is_spread_pos
            if mkt.get("floating_reference_source"):
                pos["floating_reference_source"] = str(mkt["floating_reference_source"])
            live_mark = _f(mkt.get("mark_apr_pct"), live_float)
            rem_days = max(0.0, _f(mkt.get("days_to_maturity"), prev_rem_days - dt_hours / 24.0))

        carry_apr = side_sign * (live_float - entry_fixed)
        fund_pnl = notional * (carry_apr / 100.0) * (accrual_hours / HOURS_PER_YEAR) if accrual_hours > 0 else 0.0
        ew_rec = ewma_map.get(mid)
        ewma_float = _f(ew_rec.get("val"), _f(pos.get("ewma_floating_apr_pct"), live_float)) if isinstance(ew_rec, dict) else _f(pos.get("ewma_floating_apr_pct"), live_float)
        prev_bleed_bps = max(0.0, _f(pos.get("cum_neg_bleed_bps"), 0.0))
        if accrual_hours > 0.0:
            carry_step_bps = (carry_apr / 100.0) * (accrual_hours / HOURS_PER_YEAR) * 1e4
            cur_bleed_bps = max(0.0, prev_bleed_bps - carry_step_bps)
        else:
            cur_bleed_bps = prev_bleed_bps

        prev_mtm = _f(pos.get("mtm_value_usd"), 0.0)
        new_mtm = compute_implied_apr_mtm_usd(side, entry_fixed, live_mark, rem_days, notional)
        mtm_delta = new_mtm - prev_mtm

        pos["days_to_maturity"] = round(rem_days, 3)
        pos["last_floating_apr_pct"] = round(live_float, 4)
        pos["ewma_floating_apr_pct"] = round(ewma_float, 4)
        pos["cum_neg_bleed_bps"] = round(cur_bleed_bps, 4)
        pos["last_mark_apr_pct"] = round(live_mark, 4)
        pos["mtm_value_usd"] = round(new_mtm, 4)
        pos["hours_held"] = round(_f(pos.get("hours_held")) + accrual_hours, 2)
        pos["cum_funding_usd"] = round(_f(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["net_pnl_usd"] = round(_f(pos.get("cum_funding_usd")) + new_mtm - _f(pos.get("cum_cost_usd")), 4)

        tick_funding_usd += fund_pnl
        tick_mtm_usd += mtm_delta

    # 1b. Bounded NAV Sanity Guard
    prev_equity = _f(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tick_funding_usd + tick_mtm_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_ms_f = _opt_f(state.get("nav_guard_pending_ms"))
    nav_guard_pending: int | None = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f != 0.0) else None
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
        ewma_map = ewma_backup
        tick_funding_usd = 0.0
        tick_mtm_usd = 0.0
        state["nav_guard_triggers"] = _int_safe(state.get("nav_guard_triggers"), 0) + 1

    # 2. Exits (maturity settlement, missing quote expiry, or edge inversion)
    half_rt_bps = 0.5 * (cfg.perp_round_trip_cost_bps + cfg.boros_fee_bps)
    exit_boros_fee_bps = (0.25 if cfg.use_limit_exit_order else 0.5) * cfg.boros_fee_bps
    exit_cost_bps = 0.5 * cfg.perp_round_trip_cost_bps + exit_boros_fee_bps
    if not nav_guard_triggered:
        for mid, pos in list(positions.items()):
            rem_days = _f(pos.get("days_to_maturity"))
            side = str(pos.get("side") or "long_yu")
            side_sign = 1.0 if side == "long_yu" else -1.0
            entry_fixed = _f(pos.get("entry_fixed_apr_pct"))
            live_float = _f(pos.get("last_floating_apr_pct"), entry_fixed)
            ref_float = (
                _f(pos.get("ewma_floating_apr_pct"), live_float)
                if cfg.use_term_ewma_exit_reference
                else live_float
            )
            live_edge = side_sign * (ref_float - entry_fixed)
            held_ok = _f(pos.get("hours_held")) >= cfg.min_hold_hours_before_exit
            bleed_ok = (
                cfg.min_cum_neg_bleed_bps_for_exit <= 0.0
                or _f(pos.get("cum_neg_bleed_bps")) >= cfg.min_cum_neg_bleed_bps_for_exit
            )
            expected_neg_carry_bps = (abs(live_edge) * (rem_days / 365.0) * 100.0) if live_edge < 0.0 else 0.0
            exit_beats_cost_ok = (not cfg.require_exit_beats_cost) or (expected_neg_carry_bps > exit_cost_bps)

            reason: str | None = None
            if rem_days <= 0.0:
                reason = "maturity_settlement"
            elif _int_safe(pos.get("missing_ticks"), 0) >= cfg.max_missing_ticks:
                reason = "missing_quote"
            elif not cfg.hold_to_maturity:
                if rem_days <= cfg.exit_days_to_maturity:
                    reason = "near_maturity_exit"
                elif live_edge < cfg.exit_edge_apr_pct:
                    pos["low_edge_streak"] = _int_safe(pos.get("low_edge_streak"), 0) + 1
                    if (
                        pos["low_edge_streak"] >= max(1, int(cfg.exit_confirm_ticks))
                        and held_ok
                        and bleed_ok
                        and exit_beats_cost_ok
                    ):
                        reason = f"edge_inverted({live_edge:+.2f}%)"
                else:
                    pos["low_edge_streak"] = 0
            else:
                pos["low_edge_streak"] = 0

            if reason is not None:
                notional = _f(pos.get("notional_usd"), cfg.slot_notional_usd)
                exit_cost = 0.0 if rem_days <= 0.0 else notional * exit_cost_bps * 1e-4
                tick_costs_usd += exit_cost
                final_net = _f(pos.get("cum_funding_usd")) + _f(pos.get("mtm_value_usd")) - _f(pos.get("cum_cost_usd")) - exit_cost
                state["closed_trades_count"] = _int_safe(state.get("closed_trades_count"), 0) + 1
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "action": "CLOSE",
                        "market_id": mid,
                        "symbol": pos.get("symbol", ""),
                        "side": side,
                        "notional_usd": notional,
                        "entry_fixed_apr_pct": entry_fixed,
                        "exit_mark_apr_pct": _f(pos.get("last_mark_apr_pct"), 0.0),
                        "days_to_maturity": rem_days,
                        "cost_usd": round(exit_cost, 4),
                        "hours_held": _f(pos.get("hours_held"), 0.0),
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
            mk_id = str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name"))
            ew_rec_c = ewma_map.get(mk_id)
            ew_val_c = (
                _opt_f(ew_rec_c.get("val"))
                if isinstance(ew_rec_c, dict) and _int_safe(ew_rec_c.get("samples"), 0) >= 2
                else (_opt_f(mkt.get("ewma_7d_floating_apr_pct")) or _opt_f(mkt.get("ewma_14d_floating_apr_pct")))
            )
            cand = _evaluate_candidate(mkt, cfg, ewma_floating_apr_pct=ew_val_c)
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
                "ewma_floating_apr_pct": round(cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"]), 4),
                "cum_neg_bleed_bps": 0.0,
                "last_mark_apr_pct": round(cand["mark_apr_pct"], 4),
                "days_to_maturity": round(cand["days_to_maturity"], 3),
                "breakeven_days": cand["breakeven_days"],
                "spread_abs_apr_pct": cand["spread_abs_apr_pct"],
                "hurdle_apr_pct": cand["hurdle_apr_pct"],
                "entry_edge_apr_pct": cand["edge_apr_pct"],
                "low_edge_streak": 0,
                "mtm_value_usd": round(init_mtm, 4),
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_funding_usd": 0.0,
                "cum_cost_usd": round(entry_cost, 4),
                "net_pnl_usd": round(init_mtm - entry_cost, 4),
                "missing_ticks": 0,
                "is_spread_market": bool(cand.get("is_spread_market", False)),
                "floating_reference_source": str(cand.get("floating_reference_source") or "boros_api"),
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
    state["floating_ewma_by_market"] = ewma_map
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
