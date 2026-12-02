"""Read-only Telemetry Diagnostics, P&L Attribution & Stress-Testing Helpers.

Powers the 4 diagnostic JSON endpoints (``/api/v1/trades``, ``/api/v1/diagnostics/gates``,
``/api/v1/autopilot/attribution``, ``/api/v1/risk/stress``) and supplies low-cardinality
aggregates to ``hl_quant.metrics.render_prometheus_metrics``.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd

from hl_quant.hl_analytics_risk import _read_parquet_cached
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state

_STRATEGY_FOLDERS: dict[str, str] = {
    "spot_perp_paper": "hl_spot_perp_paper",
    "cross_dex_paper": "hl_cross_dex_paper",
    "cex_dex_paper": "hl_cex_dex_paper",
    "hip3_paper": "hl_hip3_paper",
    "stat_arb_paper": "hl_stat_arb_paper",
    "boros_paper": "hl_boros_paper",
    "micro_alpha_paper": "hl_micro_alpha_paper",
}

_STRATEGY_ALIASES: dict[str, str] = {
    "spot_perp": "spot_perp_paper",
    "spot_perp_hlp": "spot_perp_paper",
    "spot_perp_paper": "spot_perp_paper",
    "cross_dex": "cross_dex_paper",
    "cross_dex_paper": "cross_dex_paper",
    "cex_dex": "cex_dex_paper",
    "cex_dex_paper": "cex_dex_paper",
    "hip3": "hip3_paper",
    "hip3_paper": "hip3_paper",
    "stat_arb": "stat_arb_paper",
    "stat_arb_paper": "stat_arb_paper",
    "boros": "boros_paper",
    "boros_paper": "boros_paper",
    "micro_alpha": "micro_alpha_paper",
    "micro_alpha_paper": "micro_alpha_paper",
}

CANONICAL_GATE_REASONS = frozenset(
    {
        "l2_slippage",
        "lvr_gate",
        "persistence",
        "roe_hurdle",
        "basis_gate",
        "margin_cap",
        "cooldown",
        "book_mark_div",
        "payback_gate",
        "ewma_gate",
        "spread_gate",
        "slot_cap",
        "other",
    }
)

CANONICAL_EXIT_REASONS = frozenset(
    {
        "spread_inverted",
        "below_exit_threshold",
        "stop_loss",
        "max_hold",
        "basis_blowout",
        "rebalance",
        "liquidation",
        "missing_market",
        "oracle_divergence",
        "mean_reverted",
        "time_stop",
        "maturity",
        "take_profit",
        "other",
    }
)

CANONICAL_REBALANCE_REASONS = frozenset(
    {
        "weight_drift",
        "risk_parity_shift",
        "readiness_change",
        "cap_breach",
        "initial",
        "other",
    }
)


def _f(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _clean_str(*vals: Any, default: str = "") -> str:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            continue
        s = str(v).strip()
        if s.lower() in {"", "nan", "none", "null", "nat"}:
            continue
        return s
    return default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _fmt_utc(ts_ms: int) -> str | None:
    if ts_ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return None


def _row_ts_ms(row: dict[str, Any]) -> int:
    for key in ("ts_ms", "tick_ms", "time_ms", "closed_at_ms", "opened_ms"):
        v = _opt_f(row.get(key))
        if v is not None and v > 0:
            return int(v)
    return 0


def normalize_gate_reason(raw: str | None) -> str:
    """Map raw gate rejection strings into a bounded low-cardinality Prometheus label."""
    s = str(raw or "").strip().lower()
    if not s:
        return "other"
    if s in CANONICAL_GATE_REASONS:
        return s
    if "l2" in s or "slip" in s:
        return "l2_slippage"
    if "lvr" in s:
        return "lvr_gate"
    if "persist" in s or "streak" in s:
        return "persistence"
    if "roe" in s or "hurdle" in s:
        return "roe_hurdle"
    if "book_mark" in s or "book-mark" in s:
        return "book_mark_div"
    if "basis" in s:
        return "basis_gate"
    if "payback" in s or "breakeven" in s:
        return "payback_gate"
    if "ewma" in s:
        return "ewma_gate"
    if "cooldown" in s:
        return "cooldown"
    if "slot" in s:
        return "slot_cap"
    if "margin" in s or "cap" in s or "venue_cap" in s:
        return "margin_cap"
    if "spread" in s or "apr" in s or "z_score" in s or "edge" in s:
        return "spread_gate"
    return "other"


def normalize_exit_reason(raw: str | None) -> str:
    """Map raw exit reason strings into a bounded low-cardinality Prometheus label."""
    s = str(raw or "").strip().lower()
    if not s:
        return "other"
    if s in CANONICAL_EXIT_REASONS:
        return s
    if "hard_flip" in s or "hard_funding_flip" in s or "invert" in s:
        return "spread_inverted"
    if "liquidation" in s:
        return "liquidation"
    if "missing" in s or "delist" in s:
        return "missing_market"
    if "oracle" in s:
        return "oracle_divergence"
    if "mean_reverted" in s:
        return "mean_reverted"
    if "time_stop" in s:
        return "time_stop"
    if "max_hold" in s:
        return "max_hold"
    if "stop_z" in s or "stop_loss" in s:
        return "stop_loss"
    if "take_profit" in s:
        return "take_profit"
    if "matur" in s:
        return "maturity"
    if "rebalance" in s or "venue_cap" in s or "trim" in s:
        return "rebalance"
    if "basis" in s:
        return "basis_blowout"
    if "decay" in s or "below" in s or "exit_edge" in s or "apr" in s or "settlement" in s:
        return "below_exit_threshold"
    return "other"


def normalize_rebalance_reason(raw: str | None) -> str:
    """Map raw Autopilot rebalance reason strings into a bounded Prometheus label."""
    s = str(raw or "").strip().lower()
    if not s:
        return "other"
    if s in CANONICAL_REBALANCE_REASONS:
        return s
    if "initial" in s:
        return "initial"
    if "hard_limit" in s or "cap" in s or "breach" in s:
        return "cap_breach"
    if "readiness" in s or "gate" in s:
        return "readiness_change"
    if "risk_parity" in s or "vol" in s or "parity" in s:
        return "risk_parity_shift"
    if "drift" in s or "deadband" in s or "weight" in s:
        return "weight_drift"
    return "other"


def record_gate_rejection(
    state: dict[str, Any],
    *,
    ts_ms: int,
    symbol: str,
    venue: str = "",
    apr_pct: float = 0.0,
    reason: str,
    detail: str = "",
    max_recent: int = 100,
) -> None:
    """Increment low-cardinality gate rejection counter and append to bounded recent log."""
    canon = normalize_gate_reason(reason)
    counts = state.setdefault("gate_rejections", {})
    if isinstance(counts, dict):
        counts[canon] = int(counts.get(canon, 0) or 0) + 1
    recent = state.setdefault("recent_gate_rejections", [])
    if isinstance(recent, list):
        recent.append(
            {
                "ts_ms": int(ts_ms),
                "symbol": str(symbol),
                "venue": str(venue),
                "apr_pct": round(_f(apr_pct), 2),
                "reason": canon,
                "reason_raw": str(reason),
                "detail": str(detail),
            }
        )
        if len(recent) > max_recent:
            del recent[: len(recent) - max_recent]


def update_position_excursion(pos: dict[str, Any], *, notional_usd: float, pnl_usd: float) -> None:
    """Track running MAE and MFE in bps on an open paper position."""
    if notional_usd <= 0.0:
        return
    ret_bps = (pnl_usd / notional_usd) * 1e4
    prev_mae = _opt_f(pos.get("mae_bps"))
    prev_mfe = _opt_f(pos.get("mfe_bps"))
    pos["mae_bps"] = round(min(prev_mae, ret_bps) if prev_mae is not None else min(0.0, ret_bps), 2)
    pos["mfe_bps"] = round(max(prev_mfe, ret_bps) if prev_mfe is not None else max(0.0, ret_bps), 2)


def _parse_window_ms(window: str | None, default_hours: float = 24.0) -> int:
    s = str(window or "").strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([hdm])$", s)
    if not m:
        return int(default_hours * 3_600_000)
    val = float(m.group(1))
    unit = m.group(2)
    mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[unit]
    return max(60_000, int(val * mult))


def _trade_pair_and_legs(strategy: str, row: dict[str, Any]) -> tuple[str, list[str]]:
    if strategy == "spot_perp_paper":
        sym = str(row.get("base_symbol") or row.get("symbol") or row.get("coin") or "").strip()
        return sym, [f"{sym}-SPOT", f"{sym}-PERP"] if sym else []
    if strategy == "cross_dex_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        dex = str(row.get("other_dex") or "").strip()
        pair = f"{coin}@{dex}" if coin and dex else coin
        return pair, [f"{coin}@hl", f"{coin}@{dex}"] if coin and dex else ([coin] if coin else [])
    if strategy == "cex_dex_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        venue = str(row.get("cex_venue") or "").strip()
        pair = f"{coin}@{venue}" if coin and venue else coin
        return pair, [f"{coin}@hl", f"{coin}@{venue}"] if coin and venue else ([coin] if coin else [])
    if strategy == "hip3_paper":
        base = str(row.get("base_symbol") or "").strip()
        short_s = str(row.get("short_symbol") or "").strip()
        long_s = str(row.get("long_symbol") or "").strip()
        legs = [x for x in (short_s, long_s) if x]
        return base or "/".join(legs), legs
    if strategy == "stat_arb_paper":
        pair = str(row.get("pair") or row.get("symbol") or "").strip()
        parts = [p.strip() for p in pair.split("/") if p.strip()] if "/" in pair else ([pair] if pair else [])
        return pair, parts
    if strategy == "boros_paper":
        sym = str(row.get("symbol") or row.get("market_id") or "").strip()
        side = str(row.get("side") or "").strip()
        return sym, [f"{sym}:{side}"] if sym and side else ([sym] if sym else [])
    if strategy == "micro_alpha_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        sleeve = str(row.get("sleeve") or "").strip()
        return coin, [f"{coin}:{sleeve}"] if coin and sleeve else ([coin] if coin else [])
    sym = str(row.get("pair") or row.get("symbol") or row.get("coin") or "").strip()
    return sym, [sym] if sym else []


def _extract_strategy_trades(data_root: Path, strategy: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    folder = _STRATEGY_FOLDERS[strategy]
    st = _read_json(data_root / folder / "state.json") or {}
    df = _read_parquet_cached(data_root / folder / "trades.parquet")

    closed_rows: list[dict[str, Any]] = []
    if df is not None and not df.empty and "action" in df.columns:
        open_by_key: dict[str, dict[str, Any]] = {}
        for rec in df.to_dict(orient="records"):
            act = str(rec.get("action") or "").upper()
            pair, legs = _trade_pair_and_legs(strategy, rec)
            if strategy == "micro_alpha_paper" and rec.get("sleeve"):
                match_key = f"{pair}:{rec.get('sleeve')}"
            elif strategy == "boros_paper" and rec.get("market_id"):
                match_key = str(rec.get("market_id"))
            else:
                match_key = pair
            ts_ms = _row_ts_ms(rec)
            if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                open_by_key[match_key] = {
                    "ts_ms": ts_ms,
                    "entry_spread_apr": _opt_f(rec.get("spread_apr_pct") or rec.get("entry_fixed_apr_pct")),
                    "entry_cost_usd": abs(_f(rec.get("cost_usd"))),
                    "notional_usd": abs(_f(rec.get("notional_usd") or rec.get("leg_notional_usd"))),
                }
                continue
            if act not in {"CLOSE", "SETTLEMENT_CLOSE"}:
                continue
            prev_open = open_by_key.get(match_key) or {}
            open_ms = int(prev_open.get("ts_ms") or 0)
            hrs_raw = _opt_f(rec.get("hours_held"))
            if hrs_raw is not None:
                hold_hours = max(0.0, hrs_raw)
            elif open_ms > 0 and ts_ms > open_ms:
                hold_hours = round((ts_ms - open_ms) / 3_600_000.0, 2)
            else:
                hold_hours = 0.0

            notional = abs(_f(rec.get("notional_usd") or rec.get("leg_notional_usd") or prev_open.get("notional_usd")))
            exit_cost_usd = abs(_f(rec.get("cost_usd")))
            entry_cost_usd = abs(_f(prev_open.get("entry_cost_usd")))
            rt_cost_usd = _f(rec.get("round_trip_cost_usd"), entry_cost_usd + exit_cost_usd)
            if entry_cost_usd <= 0.0 and rt_cost_usd > exit_cost_usd:
                entry_cost_usd = rt_cost_usd - exit_cost_usd
            entry_cost_bps = round((entry_cost_usd / notional) * 1e4, 2) if notional > 0 else None
            exit_cost_bps = round((exit_cost_usd / notional) * 1e4, 2) if notional > 0 else None

            net_pnl = _opt_f(rec.get("final_net_pnl_usd"))
            if net_pnl is None:
                net_pnl = _opt_f(rec.get("net_pnl_usd"))
                if net_pnl is not None and act == "SETTLEMENT_CLOSE":
                    net_pnl = round(net_pnl - entry_cost_usd, 4)
            funding_pnl = _opt_f(rec.get("funding_pnl_usd"))
            basis_pnl = _opt_f(rec.get("basis_pnl_usd"))
            if funding_pnl is None and basis_pnl is None and net_pnl is not None:
                funding_pnl = round(net_pnl + rt_cost_usd, 4)

            raw_reason = _clean_str(rec.get("exit_reason"), rec.get("reason"), default="exit")
            paid_back_raw = rec.get("paid_back")
            if paid_back_raw is None or (isinstance(paid_back_raw, float) and math.isnan(paid_back_raw)):
                paid_back = bool(net_pnl is not None and net_pnl > 0.0)
            else:
                paid_back = bool(paid_back_raw)

            exit_apr = _opt_f(rec.get("spread_apr_pct") or rec.get("exit_mark_apr_pct"))
            entry_apr = _opt_f(rec.get("entry_spread_apr_pct") or prev_open.get("entry_spread_apr"))
            avg_apr = _opt_f(rec.get("avg_realized_spread_apr_pct"))
            if avg_apr is None and entry_apr is not None and exit_apr is not None:
                avg_apr = round(0.5 * (entry_apr + exit_apr), 2)

            closed_rows.append(
                {
                    "strategy": strategy,
                    "status": "closed",
                    "pair": pair,
                    "legs": legs,
                    "opened_at": _fmt_utc(open_ms) if open_ms > 0 else None,
                    "opened_at_ms": open_ms if open_ms > 0 else None,
                    "closed_at": _clean_str(rec.get("observed_at_utc"), _fmt_utc(ts_ms), default=""),
                    "closed_at_ms": ts_ms,
                    "hold_hours": round(hold_hours, 2),
                    "notional_usd": round(notional, 2),
                    "entry_spread_apr": round(entry_apr, 2) if entry_apr is not None else None,
                    "avg_realized_spread_apr": round(avg_apr, 2) if avg_apr is not None else None,
                    "exit_spread_apr": round(exit_apr, 2) if exit_apr is not None else None,
                    "entry_cost_bps": entry_cost_bps,
                    "exit_cost_bps": exit_cost_bps,
                    "round_trip_cost_usd": round(rt_cost_usd, 4),
                    "funding_pnl_usd": round(funding_pnl, 4) if funding_pnl is not None else None,
                    "basis_pnl_usd": round(basis_pnl, 4) if basis_pnl is not None else None,
                    "net_pnl_usd": round(net_pnl, 4) if net_pnl is not None else None,
                    "payback_achieved": paid_back,
                    "exit_reason": normalize_exit_reason(raw_reason),
                    "exit_reason_raw": raw_reason,
                    "max_adverse_excursion_bps": _opt_f(rec.get("mae_bps")),
                    "max_favorable_excursion_bps": _opt_f(rec.get("mfe_bps")),
                }
            )

    open_rows: list[dict[str, Any]] = []
    pos_books: list[tuple[dict[str, Any] | None, str | None]] = [(st.get("positions"), None)]
    if strategy == "micro_alpha_paper":
        pos_books.append((st.get("settlement_positions"), "settlement_00"))
    for raw_positions, book_sleeve in pos_books:
        if not isinstance(raw_positions, dict):
            continue
        for key, pos in raw_positions.items():
            if not isinstance(pos, dict):
                continue
            pair = str(pos.get("pair") or pos.get("symbol") or pos.get("coin") or key)
            sleeve_tag = str(pos.get("sleeve") or book_sleeve or ("h2_bounce" if strategy == "micro_alpha_paper" else ""))
            legs = [f"{pair}:{sleeve_tag}"] if sleeve_tag else [pair]
            open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms")))
            raw_ntl = pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("hl_notional_usd")
            if not raw_ntl and strategy == "spot_perp_paper":
                raw_ntl = pos.get("perp_notional_usd") or pos.get("spot_notional_usd")
            elif not raw_ntl and strategy == "stat_arb_paper":
                na = _f(pos.get("notional_a_usd"))
                nb = _f(pos.get("notional_b_usd"))
                if na > 0.0 or nb > 0.0:
                    raw_ntl = 0.5 * (na + nb)
            notional = abs(_f(raw_ntl))
            entry_spr = _opt_f(
                pos.get("entry_spread_apr_pct")
                or pos.get("entry_funding_apr_pct")
                or pos.get("entry_fixed_apr_pct")
                or pos.get("entry_apr_pct")
            )
            avg_spr = _opt_f(pos.get("live_spread_apr_pct") or pos.get("live_funding_apr_pct"))
            open_rows.append(
                {
                    "strategy": strategy,
                    "status": "open",
                    "pair": pair,
                    "legs": legs,
                    "opened_at": str(pos.get("opened_at_utc") or _fmt_utc(open_ms) or ""),
                    "opened_at_ms": open_ms if open_ms > 0 else None,
                    "closed_at": None,
                    "closed_at_ms": None,
                    "hold_hours": round(_f(pos.get("hours_held")), 2),
                    "notional_usd": round(notional, 2),
                    "entry_spread_apr": entry_spr,
                    "avg_realized_spread_apr": avg_spr,
                    "exit_spread_apr": None,
                    "entry_cost_bps": None,
                    "exit_cost_bps": None,
                    "round_trip_cost_usd": round(_f(pos.get("cum_cost_usd")), 4),
                    "funding_pnl_usd": round(_f(pos.get("cum_funding_usd")), 4),
                    "basis_pnl_usd": round(_f(pos.get("cum_basis_mtm_usd")), 4),
                    "net_pnl_usd": round(_f(pos.get("net_pnl_usd")), 4),
                    "payback_achieved": bool(pos.get("payback_achieved")),
                    "exit_reason": None,
                    "exit_reason_raw": None,
                    "max_adverse_excursion_bps": _opt_f(pos.get("mae_bps")),
                    "max_favorable_excursion_bps": _opt_f(pos.get("mfe_bps")),
                }
            )
    return closed_rows, open_rows


def build_trades_payload(
    data_root: Path,
    *,
    strategy: str | None = None,
    status: str = "closed",
    limit: int = 100,
) -> dict[str, Any]:
    """Build ``GET /api/v1/trades`` payload across paper strategies."""
    norm_status = str(status or "closed").strip().lower()
    if norm_status not in {"closed", "open", "all"}:
        norm_status = "closed"
    eff_limit = max(1, min(int(limit or 100), 1000))

    if strategy:
        canon = _STRATEGY_ALIASES.get(strategy.strip().lower(), strategy.strip())
        target_strategies = [canon] if canon in _STRATEGY_FOLDERS else []
    else:
        target_strategies = list(_STRATEGY_FOLDERS.keys())

    trades: list[dict[str, Any]] = []
    summary_by_strategy: dict[str, dict[str, Any]] = {}
    for strat in target_strategies:
        c_rows, o_rows = _extract_strategy_trades(data_root, strat)
        if c_rows or o_rows:
            paid_cnt = sum(1 for r in c_rows if r.get("payback_achieved"))
            summary_by_strategy[strat] = {
                "closed_count": len(c_rows),
                "open_count": len(o_rows),
                "payback_rate_pct": round((paid_cnt / len(c_rows)) * 100.0, 1) if c_rows else None,
                "avg_hold_hours": round(sum(_f(r.get("hold_hours")) for r in c_rows) / len(c_rows), 2)
                if c_rows
                else None,
                "realized_net_pnl_usd": round(sum(_f(r.get("net_pnl_usd")) for r in c_rows), 2) if c_rows else 0.0,
            }
        if norm_status in {"closed", "all"}:
            trades.extend(c_rows)
        if norm_status in {"open", "all"}:
            trades.extend(o_rows)

    trades.sort(
        key=lambda r: (
            -(int(r.get("closed_at_ms") or r.get("opened_at_ms") or 0)),
            str(r.get("strategy") or ""),
            str(r.get("pair") or ""),
        )
    )
    return {
        "status": norm_status,
        "strategy": strategy,
        "count": len(trades[:eff_limit]),
        "total_available": len(trades),
        "summary_by_strategy": summary_by_strategy,
        "trades": trades[:eff_limit],
    }


def build_gates_diagnostics_payload(
    data_root: Path,
    *,
    window: str = "24h",
    limit: int = 10,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/gates`` opportunity-cost report."""
    window_ms = _parse_window_ms(window, default_hours=24.0)
    eff_limit = max(1, min(int(limit or 10), 100))

    latest_ts_ms = 0
    recent_events: list[dict[str, Any]] = []
    counts_by_strategy_reason: dict[str, dict[str, int]] = {}
    total_rejections = 0

    for strat, folder in _STRATEGY_FOLDERS.items():
        st = _read_json(data_root / folder / "state.json")
        if not isinstance(st, dict):
            continue
        ts = int(_f(st.get("last_tick_ms") or st.get("observed_at_ms")))
        if ts > latest_ts_ms:
            latest_ts_ms = ts
        raw_counts = st.get("gate_rejections")
        if isinstance(raw_counts, dict):
            strat_map = counts_by_strategy_reason.setdefault(strat, {})
            for r_key, cnt in raw_counts.items():
                canon = normalize_gate_reason(str(r_key))
                c_val = max(0, int(_f(cnt)))
                strat_map[canon] = strat_map.get(canon, 0) + c_val
                total_rejections += c_val
        raw_recent = st.get("recent_gate_rejections")
        if isinstance(raw_recent, list):
            for ev in raw_recent:
                if not isinstance(ev, dict):
                    continue
                ev_ts = int(_f(ev.get("ts_ms")))
                if ev_ts > latest_ts_ms:
                    latest_ts_ms = ev_ts
                recent_events.append({"strategy": strat, **ev})

    cutoff_ms = (latest_ts_ms - window_ms) if latest_ts_ms > 0 else 0
    window_events: list[dict[str, Any]] = []
    for ev in recent_events:
        ev_ts = int(_f(ev.get("ts_ms")))
        if cutoff_ms > 0 and ev_ts > 0 and ev_ts < cutoff_ms:
            continue
        raw_reason = _clean_str(ev.get("reason"), default="other")
        window_events.append(
            {
                "strategy": ev.get("strategy"),
                "symbol": _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default=""),
                "venue": _clean_str(ev.get("venue"), default=""),
                "apr_pct": round(_f(ev.get("apr_pct")), 2),
                "reason": normalize_gate_reason(raw_reason),
                "reason_raw": raw_reason,
                "detail": _clean_str(ev.get("detail"), default=""),
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )

    window_events.sort(key=lambda r: (-_f(r.get("apr_pct")), -int(r.get("ts_ms") or 0)))
    return {
        "window": window,
        "window_hours": round(window_ms / 3_600_000.0, 2),
        "total_rejections": total_rejections,
        "window_events_count": len(window_events),
        "counts_by_strategy_reason": counts_by_strategy_reason,
        "top_rejected": window_events[:eff_limit],
    }


def _compute_lookthrough_metrics(
    data_root: Path,
    *,
    ap_st: dict[str, Any] | None,
    overview: dict[str, Any] | None,
    analytics: dict[str, Any] | None,
) -> dict[str, Any]:
    ov = overview or {}
    ap = normalize_autopilot_state(
        ap_st if isinstance(ap_st, dict) else _read_json(data_root / "hl_autopilot" / "state.json"),
        ticks_path=data_root / "hl_autopilot" / "ticks.parquet",
    )
    if not isinstance(ap, dict):
        return {
            "lookthrough_idle_cash_pct": None,
            "lookthrough_hlp_pct": None,
            "lookthrough_tier0_pct": None,
            "expected_blended_net_apr_pct": None,
            "net_btc_beta": None,
        }

    master_eq = max(_f(ap.get("gross_equity_usd")), 0.0)
    sleeves = [s for s in (ap.get("sleeves") or []) if isinstance(s, dict)]
    alloc_map = ap.get("sleeve_allocations_usd") if isinstance(ap.get("sleeve_allocations_usd"), dict) else {}

    sp_st = ov.get("spot_perp_paper") if isinstance(ov.get("spot_perp_paper"), dict) else _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    cd_st = ov.get("cross_dex_paper") if isinstance(ov.get("cross_dex_paper"), dict) else _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    cx_st = ov.get("cex_dex_paper") if isinstance(ov.get("cex_dex_paper"), dict) else _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    hp_st = ov.get("hip3_paper") if isinstance(ov.get("hip3_paper"), dict) else _read_json(data_root / "hl_hip3_paper" / "state.json")
    sa_st = ov.get("stat_arb_paper") if isinstance(ov.get("stat_arb_paper"), dict) else _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    bo_st = ov.get("boros_paper") if isinstance(ov.get("boros_paper"), dict) else _read_json(data_root / "hl_boros_paper" / "state.json")
    ma_st = ov.get("micro_alpha_paper") if isinstance(ov.get("micro_alpha_paper"), dict) else _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    ys_snap = ov.get("yield_stack") if isinstance(ov.get("yield_stack"), dict) else _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    hlp_apr = _f((ov.get("hlp_metrics") or {}).get("apr_pct"), _f((sp_st or {}).get("hlp_apr_pct"), 0.0))
    tier0_apr = _f((ap.get("risk_telemetry") or {}).get("tier0_lending_apr_pct"), 5.0)

    ys_best_apr = 0.0
    if isinstance(ys_snap, dict):
        strats = [r for r in (ys_snap.get("strategies") or []) if isinstance(r, dict) and r.get("rate_type") != "Benchmark"]
        if strats:
            ys_best_apr = max(_f(r.get("net_deposit_apr_pct")) for r in strats)

    sleeve_docs: dict[str, dict[str, Any] | None] = {
        "spot_perp_paper": sp_st,
        "cross_dex_paper": cd_st,
        "cex_dex_paper": cx_st,
        "hip3_paper": hp_st,
        "stat_arb_paper": sa_st,
        "boros_paper": bo_st,
        "micro_alpha_paper": ma_st,
    }

    idle_cash_usd = 0.0
    hlp_usd = 0.0
    tier0_usd = 0.0
    weighted_apr_sum = 0.0
    net_beta_sum = 0.0

    lb_beta: dict[str, float] = {}
    if isinstance(analytics, dict):
        btc_rows = ((analytics.get("market_exposure") or {}).get("BTC") or {}).get("rows") or []
        for row in btc_rows:
            if isinstance(row, dict) and row.get("id") and _opt_f(row.get("beta")) is not None:
                lb_beta[str(row["id"])] = _f(row["beta"])
        for row in analytics.get("leaderboard") or []:
            if isinstance(row, dict) and row.get("id") and row.get("beta_btc") is not None:
                lb_beta.setdefault(str(row["id"]), _f(row["beta_btc"]))
    lb_beta_aliases = {
        "spot_perp_paper": lb_beta.get("spot_perp", 0.0),
        "cross_dex_paper": lb_beta.get("cross_dex", 0.0),
        "cex_dex_paper": lb_beta.get("cex_dex_paper", 0.0),
        "hip3_paper": lb_beta.get("hip3_paper", 0.0),
        "stat_arb_paper": lb_beta.get("stat_arb_paper", 0.0),
        "boros_paper": lb_beta.get("boros_paper", 0.0),
        "micro_alpha_paper": lb_beta.get("micro_alpha_paper", 0.0),
    }

    seen_sleeves: set[str] = set()
    sleeve_iter: list[tuple[str, float, float]] = []
    for s in sleeves:
        sname = str(s.get("name") or "")
        if not sname:
            continue
        seen_sleeves.add(sname)
        alloc = max(0.0, _f(s.get("allocation_usd"), _f(alloc_map.get(sname))))
        wt = _f(s.get("actual_weight_pct")) / 100.0 if s.get("actual_weight_pct") is not None else (alloc / master_eq if master_eq > 0 else 0.0)
        sleeve_iter.append((sname, alloc, wt))
    for sname, alloc in alloc_map.items():
        if sname not in seen_sleeves:
            a_v = max(0.0, _f(alloc))
            sleeve_iter.append((str(sname), a_v, a_v / master_eq if master_eq > 0 else 0.0))

    for sname, alloc, wt in sleeve_iter:
        if alloc <= 0.0 and wt <= 0.0:
            continue
        if sname == "tier0_lending_reserve":
            tier0_usd += alloc
            weighted_apr_sum += wt * tier0_apr
            continue
        if sname == "hlp_savings_reserve":
            hlp_usd += alloc
            weighted_apr_sum += wt * hlp_apr
            continue
        if sname == "hyperevm_yield_stack":
            weighted_apr_sum += wt * ys_best_apr
            continue
        if sname == "crisis_cta":
            cta_w = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
            btc_w = _f(cta_w.get("BTC"))
            net_beta_sum += wt * btc_w
            cta_gross = min(1.0, sum(abs(_f(w)) for w in cta_w.values()))
            idle_cash_usd += alloc * max(0.0, 1.0 - cta_gross)
            continue

        s_doc = sleeve_docs.get(sname)
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_hlp = max(0.0, _f(s_doc.get("hlp_reserve_usd")))
            s_swept_t0 = max(0.0, _f(s_doc.get("swept_treasury_usd"), _f(s_doc.get("pooled_treasury_usd"))))
            s_free_opt = _opt_f(s_doc.get("free_cash_usd"))
            s_locked = max(0.0, _f(s_doc.get("margin_locked_usd")))
            if s_locked <= 0.0 and isinstance(s_doc.get("positions"), dict):
                for p in s_doc["positions"].values():
                    if not isinstance(p, dict):
                        continue
                    pm = max(0.0, _f(p.get("margin_locked_usd")))
                    if pm <= 0.0:
                        pm = (
                            max(0.0, _f(p.get("spot_notional_usd")))
                            + max(0.0, _f(p.get("perp_margin_usd")))
                            + max(0.0, _f(p.get("boros_margin_usd")))
                        )
                    s_locked += pm
            if s_free_opt is not None:
                unallocated_in_sleeve = max(0.0, s_free_opt)
            else:
                unallocated_in_sleeve = max(0.0, s_eq - s_locked - s_hlp - s_swept_t0)
            hlp_usd += alloc * min(1.0, s_hlp / s_eq)
            tier0_usd += alloc * min(1.0, s_swept_t0 / s_eq)
            idle_cash_usd += alloc * min(1.0, unallocated_in_sleeve / s_eq)

            s_apr = _f(s_doc.get("blended_portfolio_apr_pct"), 0.0)
            if s_apr == 0.0 and isinstance(s_doc.get("positions"), dict) and s_doc["positions"]:
                s_apr = sum(
                    _f(p.get("leg_notional_usd") or p.get("hl_notional_usd") or p.get("notional_usd")) * _f(p.get("live_spread_apr_pct"))
                    for p in s_doc["positions"].values()
                    if isinstance(p, dict)
                ) / s_eq
            weighted_apr_sum += wt * s_apr
        net_beta_sum += wt * lb_beta_aliases.get(sname, 0.0)

    if master_eq <= 0.0:
        return {
            "lookthrough_idle_cash_pct": 0.0,
            "lookthrough_hlp_pct": 0.0,
            "lookthrough_tier0_pct": 0.0,
            "expected_blended_net_apr_pct": 0.0,
            "net_btc_beta": 0.0,
        }

    return {
        "lookthrough_idle_cash_pct": round((idle_cash_usd / master_eq) * 100.0, 2),
        "lookthrough_hlp_pct": round((hlp_usd / master_eq) * 100.0, 2),
        "lookthrough_tier0_pct": round((tier0_usd / master_eq) * 100.0, 2),
        "expected_blended_net_apr_pct": round(weighted_apr_sum, 2),
        "net_btc_beta": round(net_beta_sum, 4),
    }


def _sleeve_daily_returns(path: Path) -> pd.Series | None:
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return None
    ts_col = next((c for c in ("tick_ms", "ts_ms") if c in df.columns), None)
    eq_col = next((c for c in ("equity_usd", "gross_equity_usd", "share_price") if c in df.columns), None)
    if not ts_col or not eq_col:
        return None
    work = df[[ts_col, eq_col]].dropna().copy()
    if len(work) < 2:
        return None
    work["day"] = pd.to_datetime(work[ts_col], unit="ms", utc=True).dt.floor("D")
    daily = work.groupby("day")[eq_col].last().astype(float)
    rets = daily.pct_change().dropna()
    return rets if len(rets) >= 2 else None


def _reconstruct_historical_sleeve_pnl(
    data_root: Path,
    ap: dict[str, Any],
    rebal_df: pd.DataFrame | None,
) -> dict[str, float]:
    """Reconstruct ITD per-sleeve USD PnL from rebalance weight intervals and sleeve tick curves."""
    ap_ticks = _read_parquet_cached(data_root / "hl_autopilot" / "ticks.parquet")
    start_ms = 0
    end_ms = int(_f(ap.get("last_tick_ms") or ap.get("observed_at_ms")))
    if ap_ticks is not None and not ap_ticks.empty:
        ts_col = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks.columns), None)
        if ts_col:
            valid_ts = ap_ticks[ts_col].dropna().astype("int64")
            if not valid_ts.empty:
                start_ms = int(valid_ts.iloc[0])
                if end_ms <= 0:
                    end_ms = int(valid_ts.iloc[-1])
    if start_ms <= 0:
        start_ms = int(_f(ap.get("started_at_ms")))

    start_cap = _f(ap.get("starting_capital_usd"), 250_000.0)
    # Each interval is (t_a, t_b, eq_ref, w_map, is_closing_weights).
    # `before_weights_json` and current `actual_weight_pct` snapshot closing weights (after interval return),
    # so opening allocation is recovered via alloc_end / (1 + r) -> pnl = alloc_end * (r / (1 + r)).
    intervals: list[tuple[int, int, float, dict[str, float], bool]] = []

    rebal_recs: list[tuple[int, dict[str, Any]]] = []
    if rebal_df is not None and not rebal_df.empty:
        for rec in rebal_df.to_dict(orient="records"):
            rts = _row_ts_ms(rec)
            if rts > 0:
                rebal_recs.append((rts, rec))
        rebal_recs.sort(key=lambda x: x[0])

    def _parse_w(raw_json: Any) -> dict[str, float]:
        if isinstance(raw_json, dict):
            return {str(k): _f(v) for k, v in raw_json.items()}
        if isinstance(raw_json, str) and raw_json.strip().startswith("{"):
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict):
                    return {str(k): _f(v) for k, v in obj.items()}
            except Exception:
                return {}
        return {}

    if rebal_recs:
        first_ts, first_rec = rebal_recs[0]
        if start_ms <= 0 or first_ts < start_ms:
            start_ms = first_ts
        if end_ms < rebal_recs[-1][0]:
            end_ms = rebal_recs[-1][0]
        bw0 = _parse_w(first_rec.get("before_weights_json"))
        if bw0 and first_ts > start_ms:
            eq_first_rebal = _f(first_rec.get("gross_equity_usd"), start_cap)
            intervals.append((start_ms, first_ts, eq_first_rebal, bw0, True))
        for idx, (rts, rec) in enumerate(rebal_recs):
            nxt_ts = rebal_recs[idx + 1][0] if idx + 1 < len(rebal_recs) else end_ms
            aw = _parse_w(rec.get("after_weights_json"))
            eq_a = _f(rec.get("gross_equity_usd"), start_cap)
            if aw and nxt_ts > rts:
                intervals.append((rts, nxt_ts, eq_a, aw, False))
    elif start_ms > 0 and end_ms > start_ms:
        cur_w = {
            str(s["name"]): _f(s.get("actual_weight_pct")) / 100.0
            for s in (ap.get("sleeves") or [])
            if isinstance(s, dict) and s.get("name")
        }
        eq_end = _f(ap.get("gross_equity_usd"), start_cap)
        intervals.append((start_ms, end_ms, eq_end, cur_w, True))

    if not intervals:
        return {}

    reconstructed: dict[str, float] = {}
    for sname, folder in _STRATEGY_FOLDERS.items():
        sdf = _read_parquet_cached(data_root / folder / "ticks.parquet")
        if sdf is None or sdf.empty:
            continue
        ts_col = next((c for c in ("tick_ms", "ts_ms") if c in sdf.columns), None)
        eq_col = next((c for c in ("equity_usd", "gross_equity_usd", "share_price") if c in sdf.columns), None)
        if not ts_col or not eq_col:
            continue
        work = sdf[[ts_col, eq_col]].dropna().sort_values(ts_col)
        if len(work) < 2:
            continue
        ts_vals = [int(v) for v in work[ts_col].tolist()]
        eq_vals = [float(v) for v in work[eq_col].tolist()]
        pnl_sum = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get(sname))
            if w <= 0.0 or t_b <= t_a or eq_ref <= 0.0:
                continue
            idx_a = max(0, min(len(ts_vals) - 1, bisect_right(ts_vals, t_a) - 1))
            idx_b = max(0, min(len(ts_vals) - 1, bisect_right(ts_vals, t_b) - 1))
            eq_s_a = eq_vals[idx_a]
            eq_s_b = eq_vals[idx_b]
            if eq_s_a > 0.0 and eq_s_b > 0.0:
                r_int = (eq_s_b / eq_s_a) - 1.0
                if is_closing:
                    if 1.0 + r_int > 1e-6:
                        pnl_sum += (eq_ref * w) * (r_int / (1.0 + r_int))
                else:
                    pnl_sum += (eq_ref * w) * r_int
        reconstructed[sname] = round(pnl_sum, 2)

    ys_apr = _f((ap.get("risk_telemetry") or {}).get("yield_stack_apr_pct"))
    if ys_apr <= 0.0:
        ys_snap = _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if isinstance(ys_snap, dict):
            ys_apr = max(
                (
                    _f(r.get("net_deposit_apr_pct"), _f(r.get("net_apr_pct")))
                    for r in (ys_snap.get("strategies") or [])
                    if isinstance(r, dict) and r.get("rate_type") != "Benchmark"
                ),
                default=0.0,
            )
    if ys_apr > 0.0:
        ys_pnl = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get("hyperevm_yield_stack"))
            if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                r_int = (ys_apr / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                if is_closing:
                    ys_pnl += (eq_ref * w) * (r_int / (1.0 + r_int))
                else:
                    ys_pnl += (eq_ref * w) * r_int
        reconstructed["hyperevm_yield_stack"] = round(ys_pnl, 2)

    t0_apr_rec = _f((ap.get("risk_telemetry") or {}).get("tier0_lending_apr_pct"), 5.0)
    if t0_apr_rec > 0.0:
        t0_pnl_rec = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get("tier0_lending_reserve"))
            if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                r_int = (t0_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                t0_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
        reconstructed["tier0_lending_reserve"] = round(t0_pnl_rec, 2)

    hlp_apr_rec = _f((ap.get("risk_telemetry") or {}).get("hlp_reserve_apr_pct"), 10.0)
    if hlp_apr_rec > 0.0:
        hlp_pnl_rec = 0.0
        for t_a, t_b, eq_ref, w_map, is_closing in intervals:
            w = _f(w_map.get("hlp_savings_reserve"))
            if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                r_int = (hlp_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                hlp_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
        reconstructed["hlp_savings_reserve"] = round(hlp_pnl_rec, 2)

    return reconstructed


def build_autopilot_attribution_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/autopilot/attribution`` payload."""
    ap_raw = (overview or {}).get("autopilot") if isinstance((overview or {}).get("autopilot"), dict) else _read_json(data_root / "hl_autopilot" / "state.json")
    ap = normalize_autopilot_state(ap_raw, ticks_path=data_root / "hl_autopilot" / "ticks.parquet")
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap, overview=overview, analytics=analytics)

    sleeve_pnl_itd: dict[str, float] = {}
    if isinstance(ap, dict):
        raw_spnl = ap.get("sleeve_cum_pnl_usd")
        if isinstance(raw_spnl, dict):
            for k, v in raw_spnl.items():
                sleeve_pnl_itd[str(k)] = round(_f(v), 2)
        cta_pnl = _f((ap.get("cta_state") or {}).get("cum_pnl_usd"))
        if "crisis_cta" not in sleeve_pnl_itd and cta_pnl != 0.0:
            sleeve_pnl_itd["crisis_cta"] = round(cta_pnl, 2)
        t0_yield = _f(ap.get("cum_tier0_lending_yield_usd"))
        if "tier0_lending_reserve" not in sleeve_pnl_itd and t0_yield != 0.0:
            sleeve_pnl_itd["tier0_lending_reserve"] = round(t0_yield, 2)
        hlp_yield = _f(ap.get("cum_hlp_savings_yield_usd"))
        if "hlp_savings_reserve" not in sleeve_pnl_itd and hlp_yield != 0.0:
            sleeve_pnl_itd["hlp_savings_reserve"] = round(hlp_yield, 2)

    ap_ticks_df = _read_parquet_cached(data_root / "hl_autopilot" / "ticks.parquet")
    rebal_df = _read_parquet_cached(data_root / "hl_autopilot" / "rebalances.parquet")
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v1"):
        reconstructed_pnl = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        for sname, rval in reconstructed_pnl.items():
            if abs(_f(sleeve_pnl_itd.get(sname))) < 1e-6 and abs(rval) >= 1e-6:
                sleeve_pnl_itd[sname] = round(rval, 2)

    sleeve_rows: list[dict[str, Any]] = []
    seen_row_sleeves: set[str] = set()
    if isinstance(ap, dict):
        for s in ap.get("sleeves") or []:
            if not isinstance(s, dict) or not s.get("name"):
                continue
            sname = str(s["name"])
            seen_row_sleeves.add(sname)
            sleeve_rows.append(
                {
                    "sleeve": sname,
                    "label": str(s.get("label") or sname),
                    "target_weight_pct": round(_f(s.get("target_weight_pct")), 2),
                    "actual_weight_pct": round(_f(s.get("actual_weight_pct")), 2),
                    "allocation_usd": round(_f(s.get("allocation_usd")), 2),
                    "pnl_itd_usd": sleeve_pnl_itd.get(sname, 0.0),
                }
            )
    for hist_sname, hist_pnl in sorted(sleeve_pnl_itd.items()):
        if hist_sname not in seen_row_sleeves and abs(hist_pnl) >= 0.01:
            seen_row_sleeves.add(hist_sname)
            sleeve_rows.append(
                {
                    "sleeve": hist_sname,
                    "label": f"{hist_sname} (retired)",
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 0.0,
                    "allocation_usd": 0.0,
                    "pnl_itd_usd": round(hist_pnl, 2),
                }
            )

    rebalance_log: list[dict[str, Any]] = []
    rebalance_reasons: dict[str, int] = {}
    cum_rebal_cost = 0.0
    rebal_turnover_sum = 0.0
    cum_turnover_usd = _f((ap or {}).get("cum_turnover_usd"))
    if rebal_df is not None and not rebal_df.empty:
        for rec in rebal_df.to_dict(orient="records"):
            raw_r = _clean_str(rec.get("reason"), default="weight_drift")
            norm_r = normalize_rebalance_reason(raw_r)
            rebalance_reasons[norm_r] = rebalance_reasons.get(norm_r, 0) + 1
            cost_u = _f(rec.get("cost_usd"))
            cum_rebal_cost += cost_u
            turn_u = _opt_f(rec.get("turnover_usd"))
            if turn_u is None:
                turn_u = round((_f(rec.get("turnover_pct")) / 100.0) * _f(rec.get("gross_equity_usd")), 2)
            rebal_turnover_sum += max(0.0, turn_u)
            bw = rec.get("before_weights_json")
            aw = rec.get("after_weights_json")
            rebalance_log.append(
                {
                    "ts_ms": _row_ts_ms(rec),
                    "date": _clean_str(rec.get("observed_at_utc"), _fmt_utc(_row_ts_ms(rec)), default=""),
                    "reason": norm_r,
                    "reason_raw": raw_r,
                    "before_weights": json.loads(bw) if isinstance(bw, str) and bw.startswith("{") else None,
                    "after_weights": json.loads(aw) if isinstance(aw, str) and aw.startswith("{") else None,
                    "turnover_usd": round(turn_u, 2),
                    "cost_usd": round(cost_u, 4),
                    "counterfactual_no_rebal_delta_usd": round(cost_u, 4),
                }
            )
    cum_turnover_usd = max(cum_turnover_usd, rebal_turnover_sum)

    if isinstance(ap, dict) and isinstance(ap.get("rebalance_reasons"), dict):
        for rk, rv in ap["rebalance_reasons"].items():
            nr = normalize_rebalance_reason(str(rk))
            rebalance_reasons[nr] = max(rebalance_reasons.get(nr, 0), int(_f(rv)))

    # Pairwise sleeve return correlation matrix (Ledoit-Wolf shrunk for short windows)
    series_map: dict[str, pd.Series] = {}
    for sname, folder in _STRATEGY_FOLDERS.items():
        ser = _sleeve_daily_returns(data_root / folder / "ticks.parquet")
        if ser is not None:
            series_map[sname] = ser
    corr_matrix: dict[str, dict[str, float]] = {}
    corr_shrinkage_delta: float | None = None
    if len(series_map) >= 2:
        from hl_quant.hl_autopilot import ledoit_wolf_shrink_corr

        aligned = pd.DataFrame(series_map).dropna(how="all")
        corr_matrix, corr_shrinkage_delta = ledoit_wolf_shrink_corr(aligned)

    master_net_pnl = 0.0
    cum_fees_usd = 0.0
    sc = 250_000.0
    if isinstance(ap, dict):
        sc = _f(ap.get("starting_capital_usd"), 250_000.0)
        eq = _f(ap.get("net_equity_usd"), _f(ap.get("gross_equity_usd"), sc))
        master_net_pnl = round(eq - sc, 2)
        cum_fees_usd = round(
            _f(ap.get("cum_mgmt_fee_usd")) + _f(ap.get("cum_perf_fee_usd")) + _f(ap.get("accrued_perf_fee_usd")),
            2,
        )

    ticks_rebal_cost = 0.0
    bootstrap_cost_usd = 0.0
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        if "rebalance_cost_usd" in ap_ticks_df.columns:
            ticks_rebal_cost = float(ap_ticks_df["rebalance_cost_usd"].fillna(0.0).abs().sum())
        row0 = ap_ticks_df.iloc[0]
        row0_reb = abs(_f(row0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in ap_ticks_df.columns else 0.0
        row0_eq_col = next((c for c in ("equity_usd", "gross_equity_usd") if c in ap_ticks_df.columns), None)
        if row0_reb > 0.0:
            bootstrap_cost_usd = round(row0_reb, 2)
        elif row0_eq_col is not None and not bool(row0.get("rebalanced", False)):
            row0_eq = _f(row0.get(row0_eq_col), sc)
            gap0 = sc - row0_eq
            # Day-0 bootstrap allocation fee (e.g. 5 bps on $140k fundable sleeves = $70.00)
            if 0.0 < gap0 <= sc * 0.002:
                bootstrap_cost_usd = round(gap0, 2)

    eff_rebal_cost = round(
        max(
            _f((ap or {}).get("cum_rebalance_cost_usd")),
            cum_rebal_cost + bootstrap_cost_usd,
            ticks_rebal_cost,
        ),
        2,
    )
    attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
    unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v2 states that stamped sleeve_pnl_backfill_v1=True without backfilling pre-upgrade sleeve PnL
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v2") and abs(unattributed_pnl) > 0.50:
        reconstructed_v2 = _reconstruct_historical_sleeve_pnl(data_root, ap, rebal_df)
        if reconstructed_v2:
            merged_pnl_by_sleeve: dict[str, float] = {
                str(r["sleeve"]): _f(r.get("pnl_itd_usd")) for r in sleeve_rows
            }
            for sname, rval in reconstructed_v2.items():
                if sname in merged_pnl_by_sleeve or abs(rval) >= 0.01:
                    merged_pnl_by_sleeve[sname] = round(rval, 2)
            rec_sum = sum(merged_pnl_by_sleeve.values())
            rec_unattr = round(master_net_pnl - (rec_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for sname, rval in reconstructed_v2.items():
                    if sname in row_by_name:
                        row_by_name[sname]["pnl_itd_usd"] = round(rval, 2)
                    elif abs(rval) >= 0.01:
                        sleeve_rows.append(
                            {
                                "sleeve": sname,
                                "label": f"{sname} (retired)",
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    return {
        "master_net_pnl_itd_usd": master_net_pnl,
        "cum_rebalance_cost_usd": eff_rebal_cost,
        "bootstrap_cost_usd": bootstrap_cost_usd,
        "ongoing_rebalance_cost_usd": round(max(0.0, eff_rebal_cost - bootstrap_cost_usd), 2),
        "cum_fees_usd": cum_fees_usd,
        "unattributed_pnl_usd": unattributed_pnl,
        "cum_turnover_usd": round(cum_turnover_usd, 2),
        "rebalance_reasons": rebalance_reasons,
        "sleeves": sleeve_rows,
        "rebalances": rebalance_log[-100:],
        "lookthrough": lookthrough,
        "correlation_matrix": corr_matrix,
        "correlation_shrinkage_delta": corr_shrinkage_delta,
    }


def _compute_venue_margin_headroom(data_root: Path, overview: dict[str, Any] | None) -> dict[str, float]:
    ov = overview or {}
    headroom: dict[str, float] = {}
    venue_locked: dict[str, float] = {}
    venue_equity: dict[str, float] = {}

    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov.get(strat) if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if not isinstance(st, dict):
            continue
        eq = max(_f(st.get("equity_usd")), 0.0)
        if eq <= 0.0:
            continue
        positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
        if strat in {"spot_perp_paper", "hip3_paper", "stat_arb_paper", "boros_paper", "micro_alpha_paper"}:
            locked = sum(
                max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd"))))
                for p in positions.values()
                if isinstance(p, dict)
            )
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + locked
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + eq
        elif strat in {"cross_dex_paper", "cex_dex_paper"}:
            hl_l = 0.0
            seen_ext_venues: set[str] = set()
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                v = str(p.get("cex_venue") or p.get("other_dex") or "").strip().lower()
                leg_m = max(0.0, _f(p.get("margin_locked_usd"))) * 0.5
                hl_l += leg_m
                if v:
                    venue_locked[v] = venue_locked.get(v, 0.0) + leg_m
                    if v not in seen_ext_venues:
                        seen_ext_venues.add(v)
                        venue_equity[v] = venue_equity.get(v, 0.0) + (eq * 0.5)
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + hl_l
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + (eq * 0.5)

    for v, eq_v in venue_equity.items():
        if eq_v > 0:
            used_pct = min(100.0, (venue_locked.get(v, 0.0) / eq_v) * 100.0)
            headroom[v] = round(max(0.0, 100.0 - used_pct), 2)
    return headroom


def build_risk_stress_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/risk/stress`` scenario & margin headroom report."""
    ov = overview or {}
    ap = ov.get("autopilot") if isinstance(ov.get("autopilot"), dict) else _read_json(data_root / "hl_autopilot" / "state.json")
    ap_norm = normalize_autopilot_state(ap, ticks_path=data_root / "hl_autopilot" / "ticks.parquet") if isinstance(ap, dict) else {}
    raw_eq = _opt_f((ap_norm or {}).get("gross_equity_usd"))
    master_eq = raw_eq if (raw_eq is not None and raw_eq > 0.0) else 250_000.0

    headroom = _compute_venue_margin_headroom(data_root, ov)
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap_norm, overview=ov, analytics=analytics)
    net_btc_beta = _f(lookthrough.get("net_btc_beta"))
    hlp_pct = _f(lookthrough.get("lookthrough_hlp_pct")) / 100.0
    tier0_pct = _f(lookthrough.get("lookthrough_tier0_pct")) / 100.0
    hlp_usd = master_eq * hlp_pct
    tier0_usd = master_eq * tier0_pct

    # Rough directional alt exposure from CTA non-BTC weights
    cta_w = ((ap_norm or {}).get("cta_state") or {}).get("weights") if isinstance((ap_norm or {}).get("cta_state"), dict) else {}
    cta_alloc = _f(((ap_norm or {}).get("sleeve_allocations_usd") or {}).get("crisis_cta"))
    alt_net_usd = sum(_f(w) * cta_alloc for c, w in (cta_w or {}).items() if str(c).upper() != "BTC")

    scenarios = [
        {
            "scenario": "btc_down_20",
            "label": "BTC -20% Spot Shock",
            "portfolio_pnl_usd": round(master_eq * net_btc_beta * (-0.20) - hlp_usd * 0.03, 2),
            "notes": "Portfolio BTC beta MTM + estimated 3% HLP inventory adverse drawdown",
        },
        {
            "scenario": "btc_up_20",
            "label": "BTC +20% Spot Shock",
            "portfolio_pnl_usd": round(master_eq * net_btc_beta * (+0.20) - hlp_usd * 0.02, 2),
            "notes": "Portfolio BTC beta MTM + estimated 2% HLP short-squeeze inventory impact",
        },
        {
            "scenario": "alts_down_35",
            "label": "Alts -35% De-risking",
            "portfolio_pnl_usd": round(alt_net_usd * (-0.35) - hlp_usd * 0.04, 2),
            "notes": "CTA alt exposure + HLP tail inventory shock; delta-neutral carry assumes no leg liquidation",
        },
        {
            "scenario": "funding_inversion_neg50",
            "label": "Funding Inversion (-50% APR for 7d)",
            "portfolio_pnl_usd": round(-(master_eq * 0.25) * (0.50 * (7.0 / 365.0)), 2),
            "notes": "7-day negative carry bleed before persistence exits flatten inverted carry pairs",
        },
        {
            "scenario": "hlp_4d_lockup_squeeze",
            "label": "HLP 4-Day Lockup Liquidity Squeeze",
            "portfolio_pnl_usd": round(-hlp_usd * 0.02, 2),
            "immediate_illiquid_usd": round(hlp_usd, 2),
            "notes": "HLP redemptions gated for 4 days; immediate liquidity depends on Tier-0 + idle cash",
        },
        {
            "scenario": "usdt0_depeg_neg1",
            "label": "USDT0 / Stable Depeg (-1%)",
            "portfolio_pnl_usd": round(-tier0_usd * 0.01, 2),
            "notes": "1% haircut on HyperEVM/Tier-0 stablecoin reserve",
        },
    ]
    for sc in scenarios:
        sc["portfolio_pnl_pct"] = round((sc["portfolio_pnl_usd"] / master_eq) * 100.0, 2) if master_eq > 0 else 0.0

    return {
        "master_equity_usd": round(master_eq, 2),
        "venue_margin_headroom_pct": headroom,
        "lookthrough": lookthrough,
        "scenarios": scenarios,
    }


def _compute_execution_funnel_and_te(data_root: Path, overview: dict[str, Any] | None) -> dict[str, Any]:
    ov = overview or {}
    exec_orders: dict[str, dict[str, int]] = {}
    fill_latencies_ms: dict[str, list[float]] = {}
    ack_latencies_ms: dict[str, list[float]] = {}

    # 1. Testnet executor audit JSONL
    audit_path = data_root / "hl_testnet_audit.jsonl"
    saw_filled_count = False
    if audit_path.is_file():
        counts = exec_orders.setdefault("hl_testnet", {})
        try:
            for line in audit_path.read_text(encoding="utf-8").splitlines()[-500:]:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    continue
                placed = int(_f(rec.get("placed_count")))
                rejected = int(_f(rec.get("rejected_count")))
                cancelled = int(_f(rec.get("cancelled_count")))
                counts["submitted"] = counts.get("submitted", 0) + placed
                counts["alo_rejected_cross"] = counts.get("alo_rejected_cross", 0) + rejected
                counts["canceled_stale"] = counts.get("canceled_stale", 0) + cancelled
                if rec.get("filled_count") is not None:
                    saw_filled_count = True
                    counts["filled_full"] = counts.get("filled_full", 0) + max(0, int(_f(rec.get("filled_count"))))
                if str(rec.get("status") or "") == "error":
                    counts["error"] = counts.get("error", 0) + 1
                lat = _opt_f(rec.get("ack_latency_ms"))
                if lat is not None and lat >= 0:
                    ack_latencies_ms.setdefault("hl_testnet", []).append(lat)
                flat = _opt_f(rec.get("time_to_fill_ms"))
                if flat is not None and flat >= 0:
                    fill_latencies_ms.setdefault("hl_testnet", []).append(flat)
        except Exception:
            pass

    # 2. Tracking error decomposition from testnet_attribution
    te_components: dict[str, float] = {}
    attr = ov.get("testnet_attribution") if isinstance(ov.get("testnet_attribution"), dict) else _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    if isinstance(attr, dict):
        if not saw_filled_count:
            attr_fills = _opt_f(attr.get("fills_count") or attr.get("total_fills"))
            if attr_fills is None and (_opt_f(attr.get("maker_fills")) is not None or _opt_f(attr.get("taker_fills")) is not None):
                attr_fills = _f(attr.get("maker_fills")) + _f(attr.get("taker_fills"))
            if attr_fills is not None:
                exec_orders.setdefault("hl_testnet", {})["filled_full"] = max(0, int(attr_fills))
        te = attr.get("tracking_error_components_bps")
        if isinstance(te, dict):
            for k in ("missed_fills", "price_slippage", "fees", "funding", "post_tge_outliers"):
                v = _opt_f(te.get(k))
                if v is not None:
                    te_components[k] = round(v, 3)
        elif _opt_f(attr.get("tracking_error_bps")) is not None:
            fees_u = abs(_f(attr.get("fees_usd")))
            fund_u = _f(attr.get("funding_pnl_usd"))
            eq_u = max(_f(attr.get("equity_usd")), 1.0)
            te_components["fees"] = round(-(fees_u / eq_u) * 1e4, 3)
            te_components["funding"] = round((fund_u / eq_u) * 1e4, 3)

    return {
        "exec_orders_total": exec_orders,
        "fill_latencies_ms": fill_latencies_ms,
        "ack_latency_p95_ms": {
            v: round(float(pd.Series(vals).quantile(0.95)), 2) for v, vals in ack_latencies_ms.items() if vals
        },
        "tracking_error_components_bps": te_components,
    }


def build_metrics_diagnostics_bundle(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact low-cardinality diagnostics bundle for ``render_prometheus_metrics``."""
    ov = overview or {}
    gate_rejections: dict[str, dict[str, int]] = {}
    trade_exits: dict[str, dict[str, int]] = {}
    hold_hours_by_strategy: dict[str, list[float]] = {}
    strategy_ratios: dict[str, dict[str, float]] = {}
    sleeve_stats: dict[str, dict[str, float]] = {}

    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov.get(strat) if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if isinstance(st, dict):
            raw_gr = st.get("gate_rejections")
            if isinstance(raw_gr, dict):
                gmap: dict[str, int] = {}
                for k, v in raw_gr.items():
                    c = normalize_gate_reason(str(k))
                    gmap[c] = gmap.get(c, 0) + max(0, int(_f(v)))
                if gmap:
                    gate_rejections[strat] = gmap

            eq = _f(st.get("equity_usd"))
            costs = _f(st.get("cum_costs_usd"), _f(st.get("cum_cost_usd")))
            funding = _f(st.get("cum_funding_usd"))
            locked = _f(st.get("margin_locked_usd"))
            if locked <= 0.0 and isinstance(st.get("positions"), dict):
                locked = sum(max(0.0, _f(p.get("margin_locked_usd") or p.get("notional_usd"))) for p in st["positions"].values() if isinstance(p, dict))
            free_cash = max(0.0, _f(st.get("free_cash_usd"), max(0.0, eq - locked - _f(st.get("hlp_reserve_usd")))))
            sleeve_stats[strat] = {
                "equity_usd": round(eq, 2),
                "cum_costs_usd": round(costs, 4),
                "deployed_notional_usd": round(locked, 2),
                "idle_cash_usd": round(free_cash, 2),
            }
            gross_alpha = (
                funding
                + _f(st.get("cum_pair_pnl_usd"))
                + _f(st.get("cum_hlp_yield_usd"))
                + _f(st.get("cum_collateral_yield_usd"))
                + _f(st.get("cum_bounce_pnl_usd"))
                + _f(st.get("cum_mtm_usd"))
            )
            if gross_alpha > 0.0:
                strategy_ratios.setdefault(strat, {})["cost_to_alpha_ratio"] = round(costs / gross_alpha, 4)

        closed_rows, _ = _extract_strategy_trades(data_root, strat)
        if closed_rows:
            exits_map: dict[str, int] = {}
            holds: list[float] = []
            wins = 0
            gross_win = 0.0
            gross_loss = 0.0
            paid = 0
            for r in closed_rows:
                er = str(r.get("exit_reason") or "other")
                exits_map[er] = exits_map.get(er, 0) + 1
                holds.append(_f(r.get("hold_hours")))
                pnl = _f(r.get("net_pnl_usd"))
                if pnl > 0:
                    wins += 1
                    gross_win += pnl
                elif pnl < 0:
                    gross_loss += abs(pnl)
                if r.get("payback_achieved"):
                    paid += 1
            trade_exits[strat] = exits_map
            hold_hours_by_strategy[strat] = holds
            n_tr = len(closed_rows)
            sleeve_stats.setdefault(strat, {})["win_rate_pct"] = round((wins / n_tr) * 100.0, 2)
            if gross_loss > 0:
                sleeve_stats[strat]["profit_factor"] = round(gross_win / gross_loss, 4)
            strategy_ratios.setdefault(strat, {})["realized_payback_rate_pct"] = round((paid / n_tr) * 100.0, 2)

    ap_attr = build_autopilot_attribution_payload(data_root, overview=ov, analytics=analytics)
    ap_st = ov.get("autopilot") if isinstance(ov.get("autopilot"), dict) else _read_json(data_root / "hl_autopilot" / "state.json")
    if isinstance(ap_st, dict):
        cta_st = ap_st.get("cta_state") if isinstance(ap_st.get("cta_state"), dict) else {}
        cta_alloc = _f((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta"))
        cta_pnl = _f(cta_st.get("cum_pnl_usd"))
        cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
        if cta_eq > 0 or cta_st:
            cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
            cta_deployed = round(cta_eq * sum(abs(_f(w)) for w in cta_w.values()), 2)
            sleeve_stats["crisis_cta"] = {
                "equity_usd": cta_eq,
                "cum_costs_usd": round(_f(cta_st.get("cum_cost_usd")), 4),
                "deployed_notional_usd": cta_deployed,
                "idle_cash_usd": round(max(0.0, cta_eq - cta_deployed), 2),
            }

    # micro_alpha_paper specific summary metrics
    ma_st = ov.get("micro_alpha_paper") if isinstance(ov.get("micro_alpha_paper"), dict) else _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    micro_alpha_metrics: dict[str, Any] = {}
    if isinstance(ma_st, dict):
        msum = ma_st.get("summary") if isinstance(ma_st.get("summary"), dict) else ma_st
        if _opt_f(msum.get("avg_pre_slip_bps")) is not None:
            micro_alpha_metrics["avg_pre_slip_bps"] = _f(msum.get("avg_pre_slip_bps"))
        if _opt_f(msum.get("avg_net_capture_1m_bps")) is not None:
            micro_alpha_metrics["avg_net_capture_1m_bps"] = _f(msum.get("avg_net_capture_1m_bps"))
        if _opt_f(msum.get("avg_net_capture_5m_bps")) is not None:
            micro_alpha_metrics["avg_net_capture_5m_bps"] = _f(msum.get("avg_net_capture_5m_bps"))
    if not micro_alpha_metrics:
        liq_snap = _read_json(data_root / "hl_liq_funding_alpha" / "snapshot.json")
        if isinstance(liq_snap, dict):
            rows = [r for r in (liq_snap.get("hourly_funding_micro") or []) if isinstance(r, dict)]
            if rows:
                micro_alpha_metrics["avg_pre_slip_bps"] = round(sum(_f(r.get("pre_slip_bps")) for r in rows) / len(rows), 3)
                micro_alpha_metrics["avg_net_capture_1m_bps"] = round(sum(_f(r.get("net_capture_1m_bps")) for r in rows) / len(rows), 3)
                micro_alpha_metrics["avg_net_capture_5m_bps"] = round(sum(_f(r.get("net_capture_5m_bps")) for r in rows) / len(rows), 3)

    # hlp_delta_hedge metrics (supports both analyze_hlp_vault_delta() schema & direct summary overrides)
    hlp_hedge_doc = ov.get("hlp_hedge") if isinstance(ov.get("hlp_hedge"), dict) else _read_json(data_root / "hl_hlp_hedge" / "snapshot.json")
    hlp_hedge_metrics: dict[str, float] = {}
    if isinstance(hlp_hedge_doc, dict):
        hlp_net_d = _opt_f(hlp_hedge_doc.get("hlp_net_delta_usd"))
        if hlp_net_d is None:
            hlp_net_d = _opt_f(hlp_hedge_doc.get("net_delta_usd"))
        alloc = max(_f(hlp_hedge_doc.get("autopilot_hlp_alloc_usd")), 0.0)
        hlp_eq = max(_f(hlp_hedge_doc.get("hlp_equity_usd")), 0.0)
        scaled_net_d = _opt_f(hlp_hedge_doc.get("scaled_net_delta_usd"))
        if scaled_net_d is None and hlp_net_d is not None:
            scaled_net_d = (hlp_net_d * (alloc / hlp_eq)) if (hlp_eq > 0.0 and alloc > 0.0) else hlp_net_d

        rec_hedges = hlp_hedge_doc.get("recommended_hedges")
        exec_hedge_signed = 0.0
        if isinstance(rec_hedges, list):
            for h in rec_hedges:
                if isinstance(h, dict) and h.get("executable"):
                    exec_hedge_signed += _f(h.get("recommended_hedge_usd"))

        if _opt_f(hlp_hedge_doc.get("residual_delta_usd")) is not None:
            residual_d = _f(hlp_hedge_doc.get("residual_delta_usd"))
        elif scaled_net_d is not None:
            residual_d = round(scaled_net_d + exec_hedge_signed, 2)
        else:
            residual_d = 0.0

        if _opt_f(hlp_hedge_doc.get("hedge_ratio_pct")) is not None:
            hlp_hedge_metrics["hedge_ratio_pct"] = _f(hlp_hedge_doc.get("hedge_ratio_pct"))
        elif scaled_net_d is not None and abs(scaled_net_d) > 1e-6:
            covered = max(0.0, abs(scaled_net_d) - abs(residual_d))
            hlp_hedge_metrics["hedge_ratio_pct"] = round(min(100.0, (covered / abs(scaled_net_d)) * 100.0), 2)

        if _opt_f(hlp_hedge_doc.get("cum_cost_usd")) is not None:
            hlp_hedge_metrics["cum_cost_usd"] = _f(hlp_hedge_doc.get("cum_cost_usd"))
        elif _opt_f(hlp_hedge_doc.get("est_hedge_funding_drag_apr_pct")) is not None and alloc > 0.0:
            hlp_hedge_metrics["cum_cost_usd"] = round(
                alloc * (_f(hlp_hedge_doc.get("est_hedge_funding_drag_apr_pct")) / 100.0) / 365.0, 4
            )
        elif _opt_f(hlp_hedge_doc.get("est_annual_funding_drag_usd")) is not None:
            hlp_hedge_metrics["cum_cost_usd"] = round(_f(hlp_hedge_doc.get("est_annual_funding_drag_usd")) / 365.0, 4)

        if scaled_net_d is not None or _opt_f(hlp_hedge_doc.get("residual_delta_usd")) is not None:
            hlp_hedge_metrics["residual_delta_usd"] = residual_d

    exec_te = _compute_execution_funnel_and_te(data_root, ov)
    venue_headroom = _compute_venue_margin_headroom(data_root, ov)
    evm_doc = ov.get("hyperevm_defi") if isinstance(ov.get("hyperevm_defi"), dict) else _read_json(data_root / "hl_hyperevm_defi" / "snapshot.json")
    rpc_p95 = _opt_f(evm_doc.get("rpc_latency_p95_ms")) if isinstance(evm_doc, dict) else None

    return {
        "gate_rejections": gate_rejections,
        "trade_exits": trade_exits,
        "hold_hours_by_strategy": hold_hours_by_strategy,
        "strategy_ratios": strategy_ratios,
        "sleeve_stats": sleeve_stats,
        "autopilot_attribution": ap_attr,
        "micro_alpha_metrics": micro_alpha_metrics,
        "hlp_hedge_metrics": hlp_hedge_metrics,
        "venue_margin_headroom_pct": venue_headroom,
        "hyperevm_rpc_latency_p95_ms": rpc_p95,
        **exec_te,
    }
