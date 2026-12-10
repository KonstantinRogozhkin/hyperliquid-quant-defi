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
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd

from hl_quant.hl_analytics_risk import _read_parquet_cached, extract_sleeve_cash_and_sweep
from hl_quant.hl_boros_fixed_funding import (
    DEFAULT_PERP_ROUND_TRIP_COST_BPS,
    compute_boros_ttm_lock_hurdle_apr,
)
from hl_quant.hl_diagnostics_doctor import (
    _parse_utc_to_ms,
    build_doctor_diagnostics_payload,
    build_mm_diagnostics_payload,
    canonical_strategy_id,
    compute_capital_efficiency,
    extract_position_nominal_apr,
    extract_testnet_net_delta_pct,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
    strategy_mode,
)
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state

_STRATEGY_FOLDERS: dict[str, str] = {
    "spot_perp_paper": "hl_spot_perp_paper",
    "cross_dex_paper": "hl_cross_dex_paper",
    "cex_dex_paper": "hl_cex_dex_paper",
    "hip3_paper": "hl_hip3_paper",
    "stat_arb_paper": "hl_stat_arb_paper",
    "boros_paper": "hl_boros_paper",
    "micro_alpha_paper": "hl_micro_alpha_paper",
    "xsec_alpha_paper": "hl_xsec_alpha_paper",
    "xs_funding_shock_paper": "hl_xs_funding_shock_paper",
    "xs_session_vol_paper": "hl_xs_session_vol_paper",
    "xs_clv_pressure_paper": "hl_xs_clv_pressure_paper",
    "xs_funding_vr_paper": "hl_xs_funding_vr_paper",
    "listing_short_paper": "hl_listing_short_paper",
    "promoted_alpha_pool_paper": "hl_promoted_alpha_pool_paper",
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
    "xsec_alpha": "xsec_alpha_paper",
    "xsec_alpha_paper": "xsec_alpha_paper",
    "xs_funding_shock": "xs_funding_shock_paper",
    "xs_funding_shock_paper": "xs_funding_shock_paper",
    "xs_session_vol": "xs_session_vol_paper",
    "xs_session_vol_paper": "xs_session_vol_paper",
    "xs_clv_pressure": "xs_clv_pressure_paper",
    "xs_clv_pressure_paper": "xs_clv_pressure_paper",
    "xs_funding_vr": "xs_funding_vr_paper",
    "xs_funding_vr_paper": "xs_funding_vr_paper",
    "listing_short": "listing_short_paper",
    "listing_short_paper": "listing_short_paper",
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
    "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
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
        "wide_spread",
        "slot_cap",
        "timing_gate",
        "hedge_gate",
        "liquidity_gate",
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
        "signal_flip",
        "risk_filter",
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


def _first_opt_f(*values: Any) -> float | None:
    """Return the first finite float among ``values`` (immune to truthy ``float('nan')`` in ``a or b``)."""
    for v in values:
        parsed = _opt_f(v)
        if parsed is not None:
            return parsed
    return None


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
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _fmt_utc_or_norm(ts_ms: int, raw: Any = None) -> str:
    """Format timestamp canonically as UTC ``Z`` ISO-8601, preferring epoch ``ts_ms`` over raw string."""
    if ts_ms > 0:
        formatted = _fmt_utc(ts_ms)
        if formatted:
            return formatted
    cleaned = _clean_str(raw, default="")
    if cleaned:
        parsed_ms = _parse_utc_to_ms(cleaned)
        if parsed_ms > 0:
            formatted = _fmt_utc(parsed_ms)
            if formatted:
                return formatted
    return cleaned


def _row_ts_ms(row: dict[str, Any]) -> int:
    for key in ("ts_ms", "tick_ms", "tick_hour_ms", "time_ms", "closed_at_ms", "exit_ms", "opened_ms"):
        v = _opt_f(row.get(key))
        if v is not None and v > 0:
            return int(v)
    return 0


def _normalize_gate_token(s: str) -> str:
    if not s:
        return "other"
    if s in CANONICAL_GATE_REASONS:
        return s
    if "wide_spread" in s or "missing_bbo_spread" in s:
        return "wide_spread"
    if "l2" in s or "slip" in s or "alo_" in s:
        return "l2_slippage"
    if (
        "min_oi" in s
        or "min_other_oi" in s
        or "min_vol" in s
        or "liquidity" in s
        or "illiquid" in s
        or "not_actionable" in s
    ):
        return "liquidity_gate"
    if "lvr" in s:
        return "lvr_gate"
    if "persist" in s or "streak" in s or "half_life" in s:
        return "persistence"
    if "payback" in s or "breakeven" in s or "ttm" in s or "maturity" in s:
        return "payback_gate"
    if "roe" in s or "hurdle" in s:
        return "roe_hurdle"
    if "book_mark" in s or "book-mark" in s or "oracle_div" in s:
        return "book_mark_div"
    if "basis" in s or "drift_divergence" in s or "momentum_breakout" in s:
        return "basis_gate"
    if "ewma" in s:
        return "ewma_gate"
    if (
        "post_settlement" in s
        or "entry_window" in s
        or "timing" in s
        or "z_hook" in s
        or "off_hours" in s
        or "stale_snapshot" in s
        or "interval_mismatch_squeeze" in s
        or "funding_interval_mismatch" in s
    ):
        return "timing_gate"
    if "beta_hedge" in s or "hedge" in s or "residual_vol" in s:
        return "hedge_gate"
    if "cooldown" in s or "blacklist" in s or "blocked_coin" in s:
        return "cooldown"
    if "slot" in s:
        return "slot_cap"
    if "spread" in s:
        return "spread_gate"
    if "margin" in s or "venue_cap" in s or "collateral" in s or ("cap" in s and "capture" not in s):
        return "margin_cap"
    if (
        "apr" in s
        or "z_score" in s
        or "edge" in s
        or "capture" in s
        or "fixed" in s
        or "sign_flip" in s
        or "snr" in s
        or "growth_mode" in s
        or "min_funding_net_cost" in s
    ):
        return "spread_gate"
    return "other"


def normalize_gate_reason(raw: str | None, *, detail: str | None = None) -> str:
    """Map raw gate rejection strings into a bounded low-cardinality Prometheus label.

    When ``raw`` resolves to ``"other"`` and ``detail`` is provided, inspects ``detail``
    to recover the true canonical gate reason (e.g. ``blacklisted``, ``min_other_oi``,
    ``interval_mismatch_squeeze``, ``illiquid``).
    """
    s = str(raw or "").strip().lower()
    mapped = _normalize_gate_token(s)
    if mapped == "other" and detail:
        det_mapped = _normalize_gate_token(str(detail).strip().lower())
        if det_mapped != "other":
            return det_mapped
    return mapped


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
    if "max_hold" in s or "hold_expiry" in s:
        return "max_hold"
    if "stop_z" in s or "stop_loss" in s or "catastrophe_stop" in s:
        return "stop_loss"
    if "take_profit" in s:
        return "take_profit"
    if "matur" in s:
        return "maturity"
    if "rebalance" in s or "venue_cap" in s or "trim" in s or "switch" in s:
        return "rebalance"
    if "signal_flip" in s:
        return "signal_flip"
    if "blacklist" in s or "risk_filter" in s or "toxic" in s:
        return "risk_filter"
    if "basis" in s:
        return "basis_blowout"
    if "decay" in s or "below" in s or "exit_edge" in s or "apr" in s or "settlement" in s or "underwater" in s or "roe_exit" in s:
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


def _increment_gate_hourly_bucket(
    state: dict[str, Any],
    *,
    ts_ms: int,
    field: str,
    max_hours: int = 168,
) -> None:
    """Maintain bounded per-hour aggregate gate counts (up to 7d) immune to 100-item ring truncation."""
    if ts_ms <= 0:
        return
    hour_idx = int(ts_ms) // 3_600_000
    buckets = state.setdefault("gate_hourly_buckets", {})
    if not isinstance(buckets, dict):
        return
    hk = str(hour_idx)
    entry = buckets.get(hk)
    if not isinstance(entry, dict):
        entry = {"rejected": 0, "passed": 0}
        buckets[hk] = entry
    entry[field] = int(entry.get(field, 0) or 0) + 1
    if len(buckets) > max_hours:
        min_keep_hour = hour_idx - max_hours
        for old_k in list(buckets.keys()):
            try:
                if int(old_k) < min_keep_hour:
                    del buckets[old_k]
            except ValueError:
                del buckets[old_k]


def _init_gate_bucket_coverage_marker(state: dict[str, Any], *, ts_ms: int) -> None:
    """Record when hourly-bucket aggregation began so legacy upgrades never drop pre-upgrade events.

    Fresh states with zero prior events get ``gate_hourly_buckets_since_ms = 1`` (complete coverage
    from inception); pre-existing states with prior rejections/passes get ``int(ts_ms)``.
    """
    if int(_f(state.get("gate_hourly_buckets_since_ms"))) > 0 or ts_ms <= 0:
        return
    counts = state.get("gate_rejections")
    prior_rej = sum(max(0, int(_f(v))) for v in counts.values()) if isinstance(counts, dict) else 0
    prior_pass = max(0, int(_f(state.get("signals_passed_count"))))
    prior_ring = len(state.get("recent_gate_rejections") or []) + len(state.get("recent_gate_passes") or [])
    state["gate_hourly_buckets_since_ms"] = int(ts_ms) if (prior_rej > 0 or prior_pass > 0 or prior_ring > 0) else 1


def record_gate_rejection(
    state: dict[str, Any],
    *,
    ts_ms: int,
    symbol: str,
    venue: str = "",
    apr_pct: float = 0.0,
    reason: str,
    detail: str = "",
    direction: str = "",
    short_hl: bool | None = None,
    borrow_apr_pct: float | None = None,
    l2_slip_bps: float | None = None,
    exec_basis_bps: float | None = None,
    failed_gates: list[str] | tuple[str, ...] | set[str] | None = None,
    max_recent: int = 100,
) -> None:
    """Increment low-cardinality gate rejection counter, multi-gate breakdown, hourly bucket, and bounded recent log."""
    _init_gate_bucket_coverage_marker(state, ts_ms=int(ts_ms))
    canon = normalize_gate_reason(reason, detail=detail)
    counts = state.setdefault("gate_rejections", {})
    if isinstance(counts, dict):
        counts[canon] = int(counts.get(canon, 0) or 0) + 1

    # Multi-gate failure mask tracking (sole_blocker_count vs co-failed pairs)
    norm_failed: list[str] = [canon]
    if failed_gates:
        for fg in failed_gates:
            fg_str = str(fg)
            c_fg = normalize_gate_reason(fg_str, detail=detail if fg_str.strip().lower() == "other" else None)
            if c_fg not in norm_failed:
                norm_failed.append(c_fg)
    breakdown = state.setdefault("gate_breakdown", {})
    if isinstance(breakdown, dict):
        is_sole = len(norm_failed) == 1
        for fg in norm_failed:
            entry = breakdown.get(fg)
            if not isinstance(entry, dict):
                entry = {"failed_total": 0, "sole_blocker_count": 0}
                breakdown[fg] = entry
            entry["failed_total"] = int(entry.get("failed_total", 0) or 0) + 1
            if is_sole:
                entry["sole_blocker_count"] = int(entry.get("sole_blocker_count", 0) or 0) + 1
            else:
                for other_g in norm_failed:
                    if other_g != fg:
                        co_k = f"co_failed_with_{other_g}"
                        entry[co_k] = int(entry.get(co_k, 0) or 0) + 1

    _increment_gate_hourly_bucket(state, ts_ms=int(ts_ms), field="rejected")
    recent = state.setdefault("recent_gate_rejections", [])
    if isinstance(recent, list):
        ev_row: dict[str, Any] = {
            "ts_ms": int(ts_ms),
            "symbol": str(symbol),
            "venue": str(venue),
            "apr_pct": round(_f(apr_pct), 2),
            "reason": canon,
            "reason_raw": str(reason),
            "detail": str(detail),
            "failed_gates": norm_failed,
        }
        if direction:
            ev_row["direction"] = str(direction)
        if isinstance(short_hl, bool):
            ev_row["short_hl"] = short_hl
        if borrow_apr_pct is not None and math.isfinite(float(borrow_apr_pct)):
            ev_row["borrow_apr_pct"] = round(max(0.0, float(borrow_apr_pct)), 4)
        if l2_slip_bps is not None and math.isfinite(float(l2_slip_bps)):
            ev_row["l2_slip_bps"] = round(max(0.0, float(l2_slip_bps)), 3)
        if exec_basis_bps is not None and math.isfinite(float(exec_basis_bps)):
            ev_row["exec_basis_bps"] = round(float(exec_basis_bps), 3)
        recent.append(ev_row)
        if len(recent) > max_recent:
            del recent[: len(recent) - max_recent]


def record_gate_pass(
    state: dict[str, Any],
    *,
    ts_ms: int,
    symbol: str,
    venue: str = "",
    apr_pct: float = 0.0,
    max_recent: int = 100,
) -> None:
    """Increment passed-signal counter, hourly bucket, and timestamped pass log for period-matched pass rates."""
    _init_gate_bucket_coverage_marker(state, ts_ms=int(ts_ms))
    state["signals_passed_count"] = int(state.get("signals_passed_count", 0) or 0) + 1
    _increment_gate_hourly_bucket(state, ts_ms=int(ts_ms), field="passed")
    recent = state.setdefault("recent_gate_passes", [])
    if isinstance(recent, list):
        recent.append(
            {
                "ts_ms": int(ts_ms),
                "symbol": str(symbol),
                "venue": str(venue),
                "apr_pct": round(_f(apr_pct), 2),
            }
        )
        if len(recent) > max_recent:
            del recent[: len(recent) - max_recent]


def make_trade_id(
    strategy_id: str,
    pair: str,
    opened_at_ms: int | None,
    *,
    fallback_ts_ms: int | None = None,
    qualifier: str | None = None,
) -> str:
    """Build deterministic URL-safe trade identifier (``<strategy_id>:<pair>[~<qualifier>]:<opened_ts_sec>``)."""
    sid = canonical_strategy_id(strategy_id) or str(strategy_id or "unknown").strip()
    p_clean = str(pair or "UNKNOWN").strip()
    q_clean = str(qualifier or "").strip()
    ts_ref = int(opened_at_ms or 0)
    if ts_ref <= 0:
        ts_ref = int(fallback_ts_ms or 0)
    ts_sec = ts_ref // 1000 if ts_ref > 10_000_000_000 else ts_ref
    if q_clean and q_clean.upper() != p_clean.upper():
        return f"{sid}:{p_clean}~{q_clean}:{ts_sec}"
    return f"{sid}:{p_clean}:{ts_sec}"


def append_trade_timeline_snapshot(
    pos: dict[str, Any],
    *,
    ts_ms: int,
    spot_1h_apr: float | None = None,
    ewma_24h_apr: float | None = None,
    fixed_yu_apr: float | None = None,
    cum_funding_usd: float = 0.0,
    cum_fees_usd: float = 0.0,
    net_pnl_usd: float = 0.0,
    event: str | None = None,
    max_points: int = 168,
    px_long: float | None = None,
    px_short: float | None = None,
) -> dict[str, Any]:
    """Append an hourly black-box snapshot onto an open position's bounded ring buffer.

    ``px_long`` / ``px_short`` (optional) are the engine's leg marks; the deal modal's spread chart prefers
    them over public candles for the same hour.
    """
    opened_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms"), ts_ms))
    if opened_ms <= 0:
        opened_ms = int(ts_ms)
    elapsed_h = round(max(0.0, (int(ts_ms) - opened_ms) / 3_600_000.0), 2)
    snap: dict[str, Any] = {
        "t_plus_h": elapsed_h,
        "ts_ms": int(ts_ms),
        "observed_at_utc": _fmt_utc(int(ts_ms)),
        "spot_1h_apr": round(float(spot_1h_apr), 2) if (spot_1h_apr is not None and math.isfinite(float(spot_1h_apr))) else None,
        "ewma_24h_apr": round(float(ewma_24h_apr), 2) if (ewma_24h_apr is not None and math.isfinite(float(ewma_24h_apr))) else None,
        "fixed_yu_apr": round(float(fixed_yu_apr), 2) if (fixed_yu_apr is not None and math.isfinite(float(fixed_yu_apr))) else None,
        "cum_funding_usd": round(_f(cum_funding_usd), 4),
        "cum_fees_usd": round(-abs(_f(cum_fees_usd)), 4),
        "net_pnl_usd": round(_f(net_pnl_usd), 4),
    }
    for key, px in (("px_long", px_long), ("px_short", px_short)):
        if px is not None and math.isfinite(float(px)) and float(px) > 0.0:
            snap[key] = round(float(px), 8)
    if event:
        snap["event"] = str(event)

    ring = pos.setdefault("timeline_snapshots", [])
    if not isinstance(ring, list):
        ring = []
        pos["timeline_snapshots"] = ring

    if ring and not event:
        last = ring[-1] if isinstance(ring[-1], dict) else None
        if last is not None:
            last_h_bucket = int(_f(last.get("t_plus_h"), -1.0))
            cur_h_bucket = int(elapsed_h)
            if last_h_bucket == cur_h_bucket and not last.get("event"):
                ring[-1] = snap
                return snap
    ring.append(snap)
    if len(ring) > max_points:
        del ring[: len(ring) - max_points]
    return snap


_XSEC_STRATEGIES: frozenset[str] = frozenset(
    {
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
    }
)


def _load_lifecycle_partial_trims(
    trades_path: Path,
    strategy: str,
    match_key: str,
    *,
    open_ms: int = 0,
    end_ms: int | None = None,
) -> list[dict[str, float]]:
    """Return chronological realized partial-trim records belonging to one trade lifecycle."""
    df = _read_parquet_cached(trades_path)
    if df is None or df.empty or "action" not in df.columns:
        return []
    key_norm = str(match_key or "").strip()
    if not key_norm:
        return []
    active_trims: list[dict[str, float]] = []
    for rec in df.to_dict(orient="records"):
        act = str(rec.get("action") or "").upper()
        if not act:
            continue
        pair, _ = _trade_pair_and_legs(strategy, rec)
        if strategy == "micro_alpha_paper" and _clean_str(rec.get("sleeve"), default=""):
            rec_key = f"{pair}:{_clean_str(rec.get('sleeve'), default='')}"
        elif strategy == "boros_paper" and _clean_str(rec.get("market_id"), default=""):
            rec_key = _clean_str(rec.get("market_id"), default="")
        else:
            rec_key = pair
        if rec_key != key_norm:
            continue
        ts_ms = _row_ts_ms(rec)
        if end_ms is not None and end_ms > 0 and ts_ms > end_ms + 60_000:
            break
        if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
            if end_ms is not None and end_ms > 0 and ts_ms > end_ms:
                break
            active_trims = []
            continue
        if act in {"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT"}:
            if end_ms is not None and end_ms > 0 and abs(ts_ms - end_ms) <= 120_000:
                break
            if open_ms > 0 and ts_ms > 0 and ts_ms < open_ms - 60_000:
                active_trims = []
                continue
            if end_ms is None:
                active_trims = []
                continue
            break
        if act in {"PARTIAL_CLOSE", "REBALANCE"}:
            p_net = _first_opt_f(rec.get("final_net_pnl_usd"), rec.get("net_pnl_usd"))
            is_trim = (act == "PARTIAL_CLOSE") or (p_net is not None)
            if not is_trim:
                continue
            if open_ms > 0 and ts_ms > 0 and ts_ms < open_ms - 60_000:
                continue
            p_exit_c = abs(_f(rec.get("cost_usd")))
            p_rt_c = abs(_f(rec.get("round_trip_cost_usd"), p_exit_c))
            p_fund = _f(rec.get("funding_pnl_usd"))
            p_basis_opt = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
            active_trims.append(
                {
                    "ts_ms": float(ts_ms),
                    "net_pnl": float(p_net or 0.0),
                    "funding_pnl": float(p_fund),
                    "basis_pnl": float(p_basis_opt) if p_basis_opt is not None else float((p_net or 0.0) + p_rt_c - p_fund),
                    "rt_cost": float(p_rt_c),
                }
            )
    return active_trims


def _apply_partial_trims_to_snapshots(
    snaps: list[dict[str, Any]],
    trims: list[dict[str, float]],
    *,
    matched_trade: dict[str, Any] | None = None,
    reconcile_exit: bool = True,
) -> list[dict[str, Any]]:
    """Fold cumulative realized partial trims into timeline snapshots so curves and terminal PnL match ``/api/v1/trades``."""
    out = [dict(s) for s in snaps if isinstance(s, dict)]
    if not out:
        return out
    if trims:
        for snap in out:
            if snap.get("partials_included") is True:
                continue
            ev_s = str(snap.get("event") or "").strip().lower()
            if ev_s in {"open", "partial_close"}:
                continue
            is_exit = ev_s.startswith("exit:")
            if is_exit and not reconcile_exit:
                continue
            s_ts = int(_f(snap.get("ts_ms"), 0.0))
            rel_trims = [t for t in trims if s_ts <= 0 or int(t["ts_ms"]) <= s_ts]
            if not rel_trims:
                continue
            add_net = sum(t["net_pnl"] for t in rel_trims)
            add_fund = sum(t["funding_pnl"] for t in rel_trims)
            add_fees = sum(t["rt_cost"] for t in rel_trims)
            snap["cum_funding_usd"] = round(_f(snap.get("cum_funding_usd")) + add_fund, 4)
            snap["cum_fees_usd"] = round(-(abs(_f(snap.get("cum_fees_usd"))) + add_fees), 4)
            snap["net_pnl_usd"] = round(_f(snap.get("net_pnl_usd")) + add_net, 4)
    if reconcile_exit and isinstance(matched_trade, dict) and matched_trade.get("net_pnl_usd") is not None:
        last_snap = out[-1]
        last_ev = str(last_snap.get("event") or "").strip().lower()
        if last_ev.startswith("exit:") or (str(matched_trade.get("status") or "").lower() == "open" and trims):
            tr_net = round(_f(matched_trade.get("net_pnl_usd")), 4)
            tr_fund = round(_f(matched_trade.get("funding_pnl_usd")), 4)
            tr_fees = round(-abs(_f(matched_trade.get("round_trip_cost_usd"))), 4)
            last_snap["net_pnl_usd"] = tr_net
            last_snap["cum_funding_usd"] = tr_fund
            last_snap["cum_fees_usd"] = tr_fees
    return out


def persist_closed_trade_timeline(
    state_dir: Path,
    *,
    trade_id: str,
    strategy_id: str,
    pair: str,
    snapshots: list[dict[str, Any]],
    max_trades: int = 200,
    partials_reconciled: bool = False,
) -> None:
    """Persist closed trade timeline ring buffer atomically into ``state_dir/trade_timelines.json``."""
    if not trade_id or not snapshots:
        return
    path = state_dir / "trade_timelines.json"
    doc = _read_json(path) or {}
    trades_map = doc.get("trades") if isinstance(doc.get("trades"), dict) else {}
    trades_map = dict(trades_map)
    trades_map[str(trade_id)] = {
        "trade_id": str(trade_id),
        "strategy_id": canonical_strategy_id(strategy_id) or str(strategy_id),
        "pair": str(pair),
        "status": "closed",
        "saved_at_ms": int(datetime.now(tz=timezone.utc).timestamp() * 1000.0),
        **({"partials_reconciled": True} if partials_reconciled else {}),
        "snapshots": list(snapshots)[-168:],
    }
    if len(trades_map) > max_trades:
        ordered = sorted(
            trades_map.items(),
            key=lambda kv: int(_f((kv[1] or {}).get("saved_at_ms"))),
            reverse=True,
        )[:max_trades]
        trades_map = dict(ordered)
    out = {"trades": trades_map}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(path)


def finalize_closed_position_timeline(
    state_dir: Path,
    *,
    strategy_id: str,
    pair: str,
    pos: dict[str, Any],
    ts_ms: int,
    exit_reason: str,
    spot_1h_apr: float | None = None,
    ewma_24h_apr: float | None = None,
    fixed_yu_apr: float | None = None,
    cum_funding_usd: float = 0.0,
    cum_fees_usd: float = 0.0,
    net_pnl_usd: float = 0.0,
    qualifier: str | None = None,
) -> None:
    """Append exit event onto a position's timeline ring buffer and persist to ``trade_timelines.json``."""
    try:
        from hl_quant.hl_position_spread import extract_leg_marks

        leg_marks = extract_leg_marks(pos) or {}
        append_trade_timeline_snapshot(
            pos,
            ts_ms=int(ts_ms),
            spot_1h_apr=spot_1h_apr,
            ewma_24h_apr=ewma_24h_apr,
            fixed_yu_apr=fixed_yu_apr,
            cum_funding_usd=cum_funding_usd,
            cum_fees_usd=cum_fees_usd,
            net_pnl_usd=net_pnl_usd,
            event=f"exit:{exit_reason or 'closed'}",
            px_long=leg_marks.get("px_long"),
            px_short=leg_marks.get("px_short"),
        )
        opened_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms"), ts_ms))
        eff_qual = qualifier
        canon_s = canonical_strategy_id(strategy_id)
        if not eff_qual and canon_s == "boros_paper":
            eff_qual = _clean_str(pos.get("market_id"), default="") or None
        elif not eff_qual and canon_s == "micro_alpha_paper":
            eff_qual = (
                _clean_str(pos.get("sleeve"), default="")
                or ("settlement_00" if (pos.get("settlement_hour_ms") or pos.get("settle_hour_ms")) else "h2_bounce")
            )
        tid = make_trade_id(strategy_id, pair, opened_ms, fallback_ts_ms=ts_ms, qualifier=eff_qual)
        raw_snaps = list(pos.get("timeline_snapshots") or [])
        reconciled_flag = False
        # Reconcile prior realized PARTIAL_CLOSE trims for positions whose exit args cover only the remaining slice
        # (e.g. XSec sleeves, which do not maintain partial_realized_cost_usd on pos like stat_arb_paper does).
        pos_already_tracks_partials = (
            pos.get("partial_realized_cost_usd") is not None
            or pos.get("partial_realized_gross_pnl_usd") is not None
            or pos.get("partial_realized_pnl_usd") is not None
        )
        if pos_already_tracks_partials:
            reconciled_flag = True
        elif canon_s in _XSEC_STRATEGIES:
            trims = _load_lifecycle_partial_trims(
                state_dir / "trades.parquet",
                canon_s,
                pair,
                open_ms=opened_ms,
                end_ms=int(ts_ms),
            )
            if trims:
                raw_snaps = _apply_partial_trims_to_snapshots(raw_snaps, trims, reconcile_exit=True)
                reconciled_flag = True
        persist_closed_trade_timeline(
            state_dir,
            trade_id=tid,
            strategy_id=strategy_id,
            pair=pair,
            snapshots=raw_snaps,
            partials_reconciled=reconciled_flag,
        )
    except Exception:
        pass


def stamp_strategy_tick_artifacts(
    state: dict[str, Any],
    trade_rows: list[dict[str, Any]],
    *,
    cfg: Any = None,
    build_sha: str | None = None,
    ts_ms: int | None = None,
    tick_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Stamp ``build_sha`` & ``config_hash`` onto strategy state, positions, ticks, and trades, log OPEN passes, and append hourly timelines."""
    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha
    from hl_quant.hl_position_spread import extract_leg_marks

    sha = str(build_sha or current_build_sha()).strip() or "dev"
    cfg_h = compute_config_hash(cfg)
    state["build_sha"] = sha
    state["config_hash"] = cfg_h
    eff_ts = int(ts_ms if ts_ms and ts_ms > 0 else _f(state.get("last_tick_ms"), 0.0))
    for pos_key in ("positions", "settlement_positions"):
        p_map = state.get(pos_key)
        if isinstance(p_map, dict):
            for pos in p_map.values():
                if isinstance(pos, dict):
                    pos.setdefault("build_sha", sha)
                    pos.setdefault("config_hash", cfg_h)
                    if eff_ts > 0:
                        spot_apr = _opt_f(
                            pos.get("live_spot_spread_apr_pct")
                            or pos.get("live_funding_apr_pct")
                            or pos.get("last_floating_apr_pct")
                            or pos.get("live_spread_apr_pct")
                        )
                        ewma_apr = _opt_f(
                            pos.get("ewma_24h_apr_pct")
                            or pos.get("ewma_spread_apr_pct")
                            or pos.get("ewma_floating_apr_pct")
                            or pos.get("live_spread_apr_pct")
                        )
                        fixed_apr = _opt_f(pos.get("entry_fixed_apr_pct"))
                        pos_open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms"), 0.0))
                        pos_hold_h = _opt_f(pos.get("hours_held"))
                        is_new_open = (
                            not pos.get("timeline_snapshots")
                            and (
                                (pos_open_ms > 0 and abs(eff_ts - pos_open_ms) <= 120_000)
                                or (pos_open_ms <= 0 and (pos_hold_h is None or pos_hold_h <= 0.05))
                            )
                        )
                        leg_marks = extract_leg_marks(pos) or {}
                        part_fund = _f(pos.get("partial_realized_funding_usd"))
                        part_cost = abs(
                            _f(
                                pos.get("partial_realized_cost_usd"),
                                _f(pos.get("partial_realized_fees_usd")),
                            )
                        )
                        if pos.get("partial_realized_pnl_usd") is not None:
                            part_net = _f(pos.get("partial_realized_pnl_usd"))
                        elif pos.get("partial_realized_gross_pnl_usd") is not None:
                            part_net = _f(pos.get("partial_realized_gross_pnl_usd")) - part_cost
                        else:
                            part_net = 0.0
                        has_pos_partials = (
                            abs(part_net) > 1e-9 or abs(part_fund) > 1e-9 or part_cost > 1e-9
                        )
                        append_trade_timeline_snapshot(
                            pos,
                            ts_ms=eff_ts,
                            spot_1h_apr=spot_apr,
                            ewma_24h_apr=ewma_apr,
                            fixed_yu_apr=fixed_apr,
                            cum_funding_usd=_f(pos.get("cum_funding_usd")) + part_fund,
                            cum_fees_usd=abs(_f(pos.get("cum_cost_usd"))) + part_cost,
                            net_pnl_usd=_f(pos.get("net_pnl_usd")) + part_net,
                            event="open" if is_new_open else None,
                            px_long=leg_marks.get("px_long"),
                            px_short=leg_marks.get("px_short"),
                        )
                        if has_pos_partials and isinstance(pos.get("timeline_snapshots"), list) and pos["timeline_snapshots"]:
                            pos["timeline_snapshots"][-1]["partials_included"] = True
    for row in trade_rows:
        if not isinstance(row, dict):
            continue
        row["build_sha"] = sha
        row["config_hash"] = cfg_h
        act = str(row.get("action") or "").upper()
        if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
            ev_ts = int(ts_ms if ts_ms and ts_ms > 0 else _row_ts_ms(row))
            sym = _clean_str(
                row.get("pair"),
                row.get("base_symbol"),
                row.get("symbol"),
                row.get("coin"),
                row.get("market_id"),
                default="",
            )
            ven = _clean_str(row.get("cex_venue"), row.get("other_dex"), row.get("sleeve"), default="")
            apr = _f(
                row.get("spread_apr_pct")
                or row.get("entry_spread_apr_pct")
                or row.get("entry_fixed_apr_pct")
                or row.get("funding_apr_pct")
            )
            record_gate_pass(state, ts_ms=ev_ts, symbol=sym, venue=ven, apr_pct=apr)
    for tick_row in tick_rows or ():
        if isinstance(tick_row, dict):
            tick_row["build_sha"] = sha
            tick_row["config_hash"] = cfg_h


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
    if strategy == "listing_short_paper":
        coin = str(row.get("coin") or row.get("symbol") or row.get("pair") or "").strip()
        return coin, [f"SHORT {coin}", "LONG BTC (1.5x)"] if coin else []
    sym = str(row.get("pair") or row.get("symbol") or row.get("coin") or "").strip()
    return sym, [sym] if sym else []


def _compute_min_payback_hours(notional: float, rt_cost_usd: float, entry_apr_pct: float | None) -> float | None:
    if notional <= 0.0 or rt_cost_usd <= 0.0 or entry_apr_pct is None or entry_apr_pct <= 0.0:
        return None
    hourly_earn = notional * (entry_apr_pct / 100.0) / 8760.0
    if hourly_earn <= 0.0:
        return None
    return round(rt_cost_usd / hourly_earn, 2)


def _load_counterfactual_lookup(data_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load read-only persisted counterfactual evaluations (trade post-exit & gate shadow PnL)."""
    doc = _read_json(data_root / "hl_counterfactual" / "latest.json") or {}
    tr_map = doc.get("post_exit_trades") if isinstance(doc.get("post_exit_trades"), dict) else {}
    gate_map = doc.get("rejected_gates") if isinstance(doc.get("rejected_gates"), dict) else {}
    return tr_map, gate_map


def _trade_counterfactual_key(strategy_id: str, pair: str, closed_at_ms: int) -> str:
    return f"{strategy_id}|{pair}|{int(closed_at_ms)}"


def _gate_counterfactual_key(strategy_id: str, symbol: str, venue: str, ts_ms: int) -> str:
    return f"{strategy_id}|{symbol}|{venue}|{int(ts_ms)}"


def _extract_strategy_trades(
    data_root: Path,
    strategy: str,
    *,
    tier0_apr: float = 5.0,
    counterfactual_trades: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    folder = _STRATEGY_FOLDERS[strategy]
    st = _read_json(data_root / folder / "state.json") or {}
    df = _read_parquet_cached(data_root / folder / "trades.parquet")
    canon_sid = canonical_strategy_id(strategy)
    s_mode = strategy_mode(strategy)
    st_sha = _clean_str(st.get("build_sha"), default="") or None
    st_cfg_hash = _clean_str(st.get("config_hash"), default="") or None

    closed_rows: list[dict[str, Any]] = []
    open_by_key: dict[str, dict[str, Any]] = {}
    partials_by_key: dict[str, dict[str, Any]] = {}
    if df is not None and not df.empty and ("action" in df.columns or strategy == "listing_short_paper"):
        for rec in df.to_dict(orient="records"):
            act = str(rec.get("action") or "").upper()
            if not act and strategy == "listing_short_paper" and _opt_f(rec.get("exit_ms")) is not None:
                act = "CLOSE_SHORT"
            pair, legs = _trade_pair_and_legs(strategy, rec)
            if strategy == "micro_alpha_paper" and _clean_str(rec.get("sleeve"), default=""):
                match_key = f"{pair}:{_clean_str(rec.get('sleeve'), default='')}"
            elif strategy == "boros_paper" and _clean_str(rec.get("market_id"), default=""):
                match_key = _clean_str(rec.get("market_id"), default="")
            else:
                match_key = pair
            ts_ms = _row_ts_ms(rec)
            if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                partials_by_key.pop(match_key, None)
                open_by_key[match_key] = {
                    "ts_ms": ts_ms,
                    "entry_spread_apr": _first_opt_f(
                        rec.get("entry_spread_apr_pct"),
                        rec.get("spread_apr_pct"),
                        rec.get("entry_fixed_apr_pct"),
                    ),
                    "entry_fixed_apr_pct": _opt_f(rec.get("entry_fixed_apr_pct")),
                    "entry_ewma_apr": _first_opt_f(rec.get("entry_ewma_apr_pct"), rec.get("ewma_apr_pct"), rec.get("spread_apr_pct")),
                    "entry_cost_usd": abs(_f(rec.get("cost_usd"))),
                    "entry_fee_usd": _first_opt_f(rec.get("entry_fee_usd"), rec.get("fee_usd")),
                    "entry_slippage_usd": _first_opt_f(rec.get("entry_slippage_usd"), rec.get("slippage_usd")),
                    "modeled_rt_bps": _opt_f(rec.get("modeled_rt_bps")),
                    "notional_usd": abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0)),
                    "build_sha": _clean_str(rec.get("build_sha"), default="") or None,
                    "config_hash": _clean_str(rec.get("config_hash"), default="") or None,
                    "target_event_ts": _first_opt_f(rec.get("target_event_ts"), rec.get("settle_hour_ms"))
                    if _first_opt_f(rec.get("target_event_ts"), rec.get("settle_hour_ms")) is not None
                    else (_clean_str(rec.get("target_event_ts"), default="") or None),
                    "opened_lag_sec": _opt_f(rec.get("opened_lag_sec")),
                    "beta_hedged": bool(rec.get("beta_hedged", False)),
                    "beta_value": _opt_f(rec.get("beta_value")),
                    "hedge_notional_usd": _opt_f(rec.get("hedge_notional_usd")),
                    "avg_unhedged_beta_usd": _opt_f(rec.get("avg_unhedged_beta_usd")),
                    "direction": _clean_str(rec.get("direction"), rec.get("side"), default="") or None,
                    "short_hl": rec.get("short_hl") if isinstance(rec.get("short_hl"), bool) else None,
                    "borrow_apr_pct": _opt_f(rec.get("borrow_apr_pct")),
                    "market_id": _clean_str(rec.get("market_id"), default="") or None,
                    "signal_source": _clean_str(rec.get("signal_source"), default="") or None,
                    "spot_apr_at_entry": _first_opt_f(rec.get("spot_apr_at_entry"), rec.get("funding_apr_pct"), rec.get("spread_apr_pct")),
                    "ewma_24h_apr_at_entry": _first_opt_f(rec.get("ewma_24h_apr_at_entry"), rec.get("entry_ewma_apr_pct"), rec.get("ewma_apr_pct")),
                    "ewma_7d_apr_at_entry": _first_opt_f(rec.get("ewma_7d_apr_at_entry"), rec.get("ewma_72h_apr_at_entry")),
                    "capital_lock_multiplier": _opt_f(rec.get("capital_lock_multiplier")),
                    "locked_roe_at_entry_pct": _first_opt_f(rec.get("locked_roe_at_entry_pct"), rec.get("gross_locked_roe_apr_pct")),
                    "benchmark_tier0_apr_at_entry": _opt_f(rec.get("benchmark_tier0_apr_at_entry")),
                    "hours_to_maturity_at_entry": _opt_f(rec.get("hours_to_maturity_at_entry"))
                    if _opt_f(rec.get("hours_to_maturity_at_entry")) is not None
                    else (_opt_f(rec.get("days_to_maturity")) * 24.0 if _opt_f(rec.get("days_to_maturity")) is not None else None),
                    "min_payback_hours_at_entry": _opt_f(rec.get("min_payback_hours_at_entry")),
                    "spot_notional_usd": _opt_f(rec.get("spot_notional_usd")),
                    "margin_locked_usd": _first_opt_f(rec.get("margin_locked_usd"), rec.get("perp_margin_usd")),
                    "mae_bps": _first_opt_f(rec.get("mae_bps"), rec.get("max_adverse_excursion_bps")),
                    "mfe_bps": _first_opt_f(rec.get("mfe_bps"), rec.get("max_favorable_excursion_bps")),
                }
                continue
            if act in {"PARTIAL_CLOSE", "REBALANCE"}:
                p_net = _first_opt_f(rec.get("final_net_pnl_usd"), rec.get("net_pnl_usd"))
                is_trim_row = (act == "PARTIAL_CLOSE") or (p_net is not None)
                p_acc = partials_by_key.setdefault(
                    match_key,
                    {
                        "net_pnl": 0.0,
                        "funding_pnl": 0.0,
                        "has_funding": 0.0,
                        "basis_pnl": 0.0,
                        "has_basis": 0.0,
                        "exit_cost": 0.0,
                        "rt_cost": 0.0,
                        "exit_fee": 0.0,
                        "has_fee": 0.0,
                        "exit_slip": 0.0,
                        "has_slip": 0.0,
                        "notional": 0.0,
                        "addon_cost": 0.0,
                        "addon_fee": 0.0,
                        "addon_slip": 0.0,
                        "addon_notional": 0.0,
                        "trim_count": 0.0,
                        "addon_count": 0.0,
                        "trims": [],
                    },
                )
                if is_trim_row:
                    p_acc["trim_count"] += 1.0
                    if p_net is not None:
                        p_acc["net_pnl"] += p_net
                    p_fund = _opt_f(rec.get("funding_pnl_usd"))
                    if p_fund is not None:
                        p_acc["funding_pnl"] += p_fund
                        p_acc["has_funding"] = 1.0
                    p_basis = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
                    if p_basis is not None:
                        p_acc["basis_pnl"] += p_basis
                        p_acc["has_basis"] = 1.0
                    p_exit_c = abs(_f(rec.get("cost_usd")))
                    p_rt_c = _f(rec.get("round_trip_cost_usd"), p_exit_c)
                    p_acc["exit_cost"] += p_exit_c
                    p_acc["rt_cost"] += p_rt_c
                    p_acc["trims"].append(
                        {
                            "ts_ms": float(ts_ms),
                            "net_pnl": float(p_net or 0.0),
                            "funding_pnl": float(p_fund or 0.0),
                            "basis_pnl": float(p_basis) if p_basis is not None else float((p_net or 0.0) + p_rt_c - (p_fund or 0.0)),
                            "rt_cost": float(p_rt_c),
                        }
                    )
                    p_fee = _first_opt_f(rec.get("exit_fee_usd"), rec.get("fee_usd"))
                    if p_fee is not None:
                        p_acc["exit_fee"] += abs(p_fee)
                        p_acc["has_fee"] = 1.0
                    p_slip = _first_opt_f(rec.get("exit_slippage_usd"), rec.get("slippage_usd"))
                    if p_slip is not None:
                        p_acc["exit_slip"] += abs(p_slip)
                        p_acc["has_slip"] = 1.0
                    p_acc["notional"] += abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0))
                else:
                    p_acc["addon_count"] += 1.0
                    p_acc["addon_cost"] += abs(_f(rec.get("cost_usd")))
                    a_fee = _first_opt_f(rec.get("entry_fee_usd"), rec.get("fee_usd"))
                    if a_fee is not None:
                        p_acc["addon_fee"] += abs(a_fee)
                    a_slip = _first_opt_f(rec.get("entry_slippage_usd"), rec.get("slippage_usd"))
                    if a_slip is not None:
                        p_acc["addon_slip"] += abs(a_slip)
                    p_acc["addon_notional"] += abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0))
                continue
            if act not in {"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT"}:
                continue
            prev_open = open_by_key.pop(match_key, None) or {}
            partial_acc = partials_by_key.pop(match_key, None) or {}
            open_ms = int(prev_open.get("ts_ms") or _f(rec.get("opened_ms") or rec.get("entry_ms")))
            hrs_raw = _opt_f(rec.get("hours_held"))
            if hrs_raw is not None:
                hold_hours = max(0.0, hrs_raw)
            elif open_ms > 0 and ts_ms > open_ms:
                hold_hours = round((ts_ms - open_ms) / 3_600_000.0, 2)
            else:
                hold_hours = 0.0

            close_ntl = abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd"), prev_open.get("notional_usd")), 0.0))
            open_ntl = abs(_f(prev_open.get("notional_usd")))
            trim_ntl = _f(partial_acc.get("notional"))
            addon_ntl = _f(partial_acc.get("addon_notional"))
            if partial_acc:
                notional = max(
                    close_ntl,
                    (open_ntl + addon_ntl) if open_ntl > 0.0 else 0.0,
                    close_ntl + trim_ntl,
                )
            else:
                notional = close_ntl
            has_trims = _f(partial_acc.get("trim_count")) > 0.0
            addon_cost_usd = _f(partial_acc.get("addon_cost"))
            exit_cost_usd = abs(_f(rec.get("cost_usd"))) + _f(partial_acc.get("exit_cost"))
            entry_cost_usd = abs(_f(prev_open.get("entry_cost_usd")))
            settle_fee_usd = max(0.0, _f(rec.get("settle_fee_usd")))
            raw_rt_cost = _first_opt_f(rec.get("round_trip_cost_usd"), rec.get("costs_usd"))
            if raw_rt_cost is not None:
                rt_cost_usd = raw_rt_cost + _f(partial_acc.get("rt_cost"))
            else:
                rt_cost_usd = entry_cost_usd + exit_cost_usd + settle_fee_usd + addon_cost_usd
            if entry_cost_usd <= 0.0 and rt_cost_usd > (exit_cost_usd + settle_fee_usd):
                entry_cost_usd = max(0.0, rt_cost_usd - exit_cost_usd - settle_fee_usd - addon_cost_usd)

            net_pnl = _opt_f(rec.get("final_net_pnl_usd"))
            if net_pnl is None:
                net_pnl = _opt_f(rec.get("net_pnl_usd"))
                if net_pnl is not None and act == "SETTLEMENT_CLOSE":
                    net_pnl = round(net_pnl - entry_cost_usd, 4)
            if net_pnl is not None and has_trims:
                net_pnl = round(net_pnl + _f(partial_acc.get("net_pnl")), 4)
            funding_pnl = _first_opt_f(rec.get("funding_pnl_usd"), rec.get("funding_usd"))
            if partial_acc and partial_acc.get("has_funding", 0.0) > 0.0:
                funding_pnl = round(_f(funding_pnl) + _f(partial_acc.get("funding_pnl")), 4)
            basis_pnl = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
            if partial_acc and partial_acc.get("has_basis", 0.0) > 0.0:
                basis_pnl = round(_f(basis_pnl) + _f(partial_acc.get("basis_pnl")), 4)
            settlement_pnl = _opt_f(rec.get("settlement_capture_usd"))
            if settlement_pnl is None:
                settlement_pnl = _opt_f(rec.get("bounce_pnl_usd"))
            if net_pnl is None and funding_pnl is not None:
                net_pnl = round(funding_pnl + _f(basis_pnl) - rt_cost_usd, 4)
            elif net_pnl is None and rt_cost_usd > 0.0 and strategy == "spot_perp_paper":
                # Recover net_pnl_usd for legacy spot_perp parquet rows that recorded costs without final_net_pnl_usd
                net_pnl = round(_f(funding_pnl) + _f(basis_pnl) - rt_cost_usd, 4)
            if net_pnl is not None:
                if funding_pnl is None and basis_pnl is None and settlement_pnl is None:
                    if strategy == "stat_arb_paper":
                        # Legacy pre-PR-#90 Stat-Arb rows omitted funding_pnl_usd; gross PnL is pair price spread, not funding.
                        basis_pnl = round(net_pnl + rt_cost_usd, 4)
                        funding_pnl = 0.0
                    else:
                        funding_pnl = round(net_pnl + rt_cost_usd, 4)
                elif basis_pnl is None and settlement_pnl is None and funding_pnl is not None:
                    # Recover price/pair PnL for strategies (e.g. stat_arb_paper) that only emit final_net_pnl_usd + funding_pnl_usd
                    basis_pnl = round((net_pnl + rt_cost_usd) - funding_pnl, 4)

            # On SETTLEMENT_CLOSE rows, settlement_capture_usd aliases pure funding_pnl_usd (since PR #124).
            # Only add settlement_pnl when funding_pnl is absent/zero (preserving legacy pre-PR #124 rows).
            eff_settlement_pnl = (
                0.0
                if (act == "SETTLEMENT_CLOSE" and funding_pnl is not None and abs(funding_pnl) > 1e-9)
                else _f(settlement_pnl)
            )
            gross_alpha = round(
                _f(funding_pnl) + _f(basis_pnl) + eff_settlement_pnl,
                4,
            )

            open_entry_fee = _opt_f(prev_open.get("entry_fee_usd"))
            open_entry_slip = _opt_f(prev_open.get("entry_slippage_usd"))
            close_entry_fee = _opt_f(rec.get("entry_fee_usd"))
            close_entry_slip = _opt_f(rec.get("entry_slippage_usd"))
            if has_trims:
                entry_fee = _first_opt_f(open_entry_fee, close_entry_fee)
                entry_slip = _first_opt_f(open_entry_slip, close_entry_slip)
            else:
                entry_fee = _first_opt_f(close_entry_fee, open_entry_fee)
                entry_slip = _first_opt_f(close_entry_slip, open_entry_slip)
            exit_fee = _first_opt_f(rec.get("exit_fee_usd"), rec.get("fee_usd"))
            exit_slip = _first_opt_f(rec.get("exit_slippage_usd"), rec.get("slippage_usd"))
            if partial_acc and partial_acc.get("has_slip", 0.0) > 0.0:
                exit_slip = round(_f(exit_slip) + _f(partial_acc.get("exit_slip")), 4)
            if partial_acc and partial_acc.get("has_fee", 0.0) > 0.0 and exit_fee is not None:
                exit_fee = round(exit_fee + _f(partial_acc.get("exit_fee")), 4)
            if (not has_trims) and close_entry_fee is not None:
                eff_entry_cap = abs(close_entry_fee) + abs(_f(close_entry_slip))
                if eff_entry_cap > 0.0:
                    entry_cost_usd = eff_entry_cap
            if entry_fee is None:
                entry_fee = round(max(0.0, entry_cost_usd - _f(entry_slip)), 4) if entry_slip is not None else round(entry_cost_usd, 4)
            if entry_slip is None:
                entry_slip = round(max(0.0, entry_cost_usd - entry_fee), 4)
            if exit_fee is None:
                exit_fee = round(max(0.0, exit_cost_usd - _f(exit_slip)), 4) if exit_slip is not None else round(exit_cost_usd, 4)
            if exit_slip is None:
                exit_slip = round(max(0.0, exit_cost_usd - exit_fee), 4)

            rt_cost_rounded = round(rt_cost_usd, 4)
            settle_rounded = round(settle_fee_usd, 4) if settle_fee_usd > 0.0 else 0.0
            entry_fee = round(max(0.0, entry_fee), 4)
            entry_slip = round(max(0.0, entry_slip), 4)
            exit_fee = round(max(0.0, exit_fee), 4)
            exit_slip = round(max(0.0, exit_slip), 4)
            known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
            if known_cost_sum > rt_cost_rounded + 1e-4 and rt_cost_rounded > 0.0:
                avail_entry = max(0.0, round(rt_cost_rounded - exit_fee - exit_slip - settle_rounded, 4))
                cur_entry_tot = entry_fee + entry_slip
                if cur_entry_tot > avail_entry and cur_entry_tot > 0.0:
                    ratio_e = avail_entry / cur_entry_tot
                    entry_fee = round(entry_fee * ratio_e, 4)
                    entry_slip = round(max(0.0, avail_entry - entry_fee), 4)
                known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
                if known_cost_sum > rt_cost_rounded + 1e-4:
                    avail_exit = max(0.0, round(rt_cost_rounded - entry_fee - entry_slip - settle_rounded, 4))
                    cur_exit_tot = exit_fee + exit_slip
                    if cur_exit_tot > 0.0:
                        ratio_x = avail_exit / cur_exit_tot
                        exit_fee = round(exit_fee * ratio_x, 4)
                        exit_slip = round(max(0.0, avail_exit - exit_fee), 4)
                    known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
            rebalance_or_other_fee = round(max(0.0, rt_cost_rounded - known_cost_sum), 4)

            modeled_rt_bps = _opt_f(rec.get("modeled_rt_bps") or prev_open.get("modeled_rt_bps"))
            realized_rt_bps = round((rt_cost_rounded / notional) * 1e4, 2) if notional > 0 else None
            if notional > 0 and realized_rt_bps is not None:
                entry_cost_eff_usd = round(entry_fee + entry_slip, 4)
                exit_cost_eff_usd = round(exit_fee + exit_slip, 4)
                entry_cost_bps = round((entry_cost_eff_usd / notional) * 1e4, 2)
                exit_cost_bps = round((exit_cost_eff_usd / notional) * 1e4, 2)
                if rebalance_or_other_fee > 0.0 or settle_rounded > 0.0:
                    rebalance_bps: float | None = round(max(0.0, realized_rt_bps - entry_cost_bps - exit_cost_bps), 2)
                else:
                    rebalance_bps = 0.0
                    bps_diff = round(realized_rt_bps - (entry_cost_bps + exit_cost_bps), 2)
                    if abs(bps_diff) <= 0.02 and bps_diff != 0.0:
                        if exit_cost_bps > 0.0 or entry_cost_bps == 0.0:
                            exit_cost_bps = round(max(0.0, exit_cost_bps + bps_diff), 2)
                        else:
                            entry_cost_bps = round(max(0.0, entry_cost_bps + bps_diff), 2)
            else:
                entry_cost_bps = None
                exit_cost_bps = None
                rebalance_bps = None

            raw_reason = _clean_str(rec.get("exit_reason"), rec.get("reason"), default="exit")
            canon_exit = normalize_exit_reason(raw_reason)
            paid_back_raw = rec.get("paid_back")
            if paid_back_raw is None or (isinstance(paid_back_raw, float) and math.isnan(paid_back_raw)):
                paid_back = bool(net_pnl is not None and net_pnl > 0.0)
            else:
                paid_back = bool(paid_back_raw)

            exit_apr = _opt_f(
                rec.get("spread_apr_pct")
                if rec.get("spread_apr_pct") is not None
                else rec.get("exit_mark_apr_pct")
            )
            entry_fixed_apr = _opt_f(
                rec.get("entry_fixed_apr_pct")
                if rec.get("entry_fixed_apr_pct") is not None
                else prev_open.get("entry_fixed_apr_pct")
            )
            entry_apr = _first_opt_f(
                rec.get("entry_spread_apr_pct"),
                rec.get("entry_edge_apr_pct"),
                prev_open.get("entry_spread_apr_pct"),
                prev_open.get("entry_edge_apr_pct"),
                prev_open.get("entry_spread_apr"),
                None if strategy == "boros_paper" else entry_fixed_apr,
            )
            avg_apr = _opt_f(rec.get("avg_realized_spread_apr_pct"))
            if avg_apr is None and entry_apr is not None and exit_apr is not None:
                avg_apr = round(0.5 * (entry_apr + exit_apr), 2)

            min_payback_h = _opt_f(rec.get("min_payback_hours_at_entry"))
            if min_payback_h is None:
                min_payback_h = _compute_min_payback_hours(notional, rt_cost_usd, entry_apr)
            hold_to_payback = round(hold_hours / min_payback_h, 4) if (min_payback_h is not None and min_payback_h > 0.0) else None
            is_settlement_trade = act == "SETTLEMENT_CLOSE" or str(rec.get("sleeve") or "").strip().lower().startswith("settlement")
            is_scheduled_settlement_exit = bool(
                strategy == "micro_alpha_paper"
                and is_settlement_trade
                and (
                    "post_hour" in str(raw_reason or "").lower()
                    or "settlement" in str(raw_reason or "").lower()
                    or canon_exit in {"below_exit_threshold", "time_stop", "other"}
                )
            )
            premature_flag = bool(
                (not is_scheduled_settlement_exit)
                and hold_to_payback is not None
                and hold_to_payback < 0.25
                and (not paid_back)
                and canon_exit not in {
                    "stop_loss",
                    "liquidation",
                    "missing_market",
                    "oracle_divergence",
                    "maturity",
                    "take_profit",
                }
            )
            exit_ewma_24h = _opt_f(rec.get("exit_ewma_24h_apr_pct") or rec.get("ewma_24h_apr_pct"))
            exit_cost_vs_bleed: float | None = None
            if notional > 0.0 and exit_cost_usd > 0.0 and exit_apr is not None and exit_apr < 0.0:
                daily_bleed = notional * (abs(exit_apr) / 100.0) / 365.0
                if daily_bleed > 1e-6:
                    exit_cost_vs_bleed = round(exit_cost_usd / daily_bleed, 2)

            # Event timing for :00 settlement sleeve only
            target_ev = rec.get("target_event_ts")
            if target_ev is None or (isinstance(target_ev, float) and math.isnan(target_ev)) or str(target_ev).strip() == "":
                target_ev = prev_open.get("target_event_ts")
            if isinstance(target_ev, (int, float)) and not isinstance(target_ev, bool) and math.isfinite(float(target_ev)) and float(target_ev) > 1e9:
                target_ev = _fmt_utc(int(target_ev))
            opened_lag_sec = _opt_f(rec.get("opened_lag_sec"))
            if opened_lag_sec is None:
                opened_lag_sec = _opt_f(prev_open.get("opened_lag_sec"))
            if opened_lag_sec is None and open_ms > 0 and strategy == "micro_alpha_paper" and is_settlement_trade:
                # Signed distance to nearest :00 hour boundary (e.g. 12:59:30 -> -30.0s, 13:03:00 -> +180.0s)
                rem_ms = open_ms % 3_600_000
                nearest_hour = open_ms - rem_ms if rem_ms <= 1_800_000 else open_ms + (3_600_000 - rem_ms)
                opened_lag_sec = round((open_ms - nearest_hour) / 1000.0, 1)
                if target_ev is None:
                    target_ev = _fmt_utc(nearest_hour)
            avg_unhedged_beta = _opt_f(rec.get("avg_unhedged_beta_usd"))
            if avg_unhedged_beta is None:
                avg_unhedged_beta = _opt_f(prev_open.get("avg_unhedged_beta_usd"))
            if avg_unhedged_beta is None and strategy == "micro_alpha_paper" and is_settlement_trade:
                was_hedged = bool(rec.get("beta_hedged") or prev_open.get("beta_hedged"))
                if was_hedged:
                    h_ntl = max(0.0, _f(rec.get("hedge_notional_usd"), _f(prev_open.get("hedge_notional_usd"), 0.0)))
                    b_val = max(0.0, _f(rec.get("beta_value"), _f(prev_open.get("beta_value"), 1.0))) or 1.0
                    avg_unhedged_beta = round(abs(notional * b_val - h_ntl), 4)
                else:
                    avg_unhedged_beta = round(notional, 2)

            cf_tr = (
                (counterfactual_trades or {}).get(_trade_counterfactual_key(canon_sid, pair, ts_ms))
                if ts_ms > 0
                else None
            )
            cf_4h = _opt_f(rec.get("would_have_earned_4h_usd"))
            if cf_4h is None and isinstance(cf_tr, dict):
                cf_4h = _opt_f(cf_tr.get("would_have_earned_4h_usd"))
            cf_24h = _opt_f(rec.get("would_have_earned_24h_usd"))
            if cf_24h is None and isinstance(cf_tr, dict):
                cf_24h = _opt_f(cf_tr.get("would_have_earned_24h_usd"))

            trade_dir = _clean_str(rec.get("direction"), rec.get("side"), prev_open.get("direction"), prev_open.get("side"), default="") or None
            trade_short_hl = (
                rec.get("short_hl")
                if isinstance(rec.get("short_hl"), bool)
                else (prev_open.get("short_hl") if isinstance(prev_open.get("short_hl"), bool) else None)
            )
            if trade_dir is None:
                if trade_short_hl is not None:
                    trade_dir = "short_hl" if trade_short_hl else "long_hl"
                elif strategy == "stat_arb_paper":
                    _sgn_a = _opt_f(rec.get("sign_a") if rec.get("sign_a") is not None else prev_open.get("sign_a"))
                    if _sgn_a is not None and abs(_sgn_a) > 0.0:
                        trade_dir = "long_a_short_b" if _sgn_a > 0.0 else "short_a_long_b"
                elif strategy == "hip3_paper":
                    _ss = _clean_str(rec.get("short_symbol"), prev_open.get("short_symbol"), default="")
                    _ls = _clean_str(rec.get("long_symbol"), prev_open.get("long_symbol"), default="")
                    if _ss and _ls:
                        trade_dir = f"short_{_ss}/long_{_ls}"
                elif strategy == "listing_short_paper":
                    trade_dir = "short_listing/long_btc"
            trade_symbol = (
                _clean_str(
                    rec.get("symbol"),
                    rec.get("coin"),
                    rec.get("base_symbol"),
                    rec.get("pair_id"),
                    prev_open.get("symbol"),
                    prev_open.get("coin"),
                    prev_open.get("base_symbol"),
                    pair,
                    default="",
                )
                or pair
            )
            _s_dex_c = _clean_str(rec.get("short_dex"), prev_open.get("short_dex"), default="")
            _l_dex_c = _clean_str(rec.get("long_dex"), prev_open.get("long_dex"), default="")
            trade_venue = (
                _clean_str(
                    rec.get("venue"),
                    rec.get("cex_venue"),
                    rec.get("other_dex"),
                    prev_open.get("venue"),
                    prev_open.get("cex_venue"),
                    prev_open.get("other_dex"),
                    f"{_s_dex_c}/{_l_dex_c}" if (_s_dex_c and _l_dex_c) else "",
                    default="",
                )
                or ("boros" if strategy == "boros_paper" else "hyperliquid")
            )
            trade_market_id = _clean_str(rec.get("market_id"), prev_open.get("market_id"), default="") or None
            trade_rem_days = _opt_f(rec.get("days_to_maturity"))
            trade_borrow_apr = _opt_f(
                rec.get("borrow_apr_pct")
                if rec.get("borrow_apr_pct") is not None
                else prev_open.get("borrow_apr_pct")
            )
            trade_qualifier: str | None = None
            if strategy == "boros_paper" and trade_market_id:
                trade_qualifier = trade_market_id
            elif strategy == "micro_alpha_paper":
                slv_q = _clean_str(rec.get("sleeve"), default="")
                if slv_q:
                    trade_qualifier = slv_q
            explicit_tid = _clean_str(rec.get("trade_id"), default="")
            trade_id = explicit_tid or make_trade_id(
                canon_sid,
                pair,
                open_ms if open_ms > 0 else None,
                fallback_ts_ms=ts_ms,
                qualifier=trade_qualifier,
            )
            if min_payback_h is None:
                min_payback_h = _opt_f(prev_open.get("min_payback_hours_at_entry"))
            # Build entry_decision_audit for closed trade (use _first_opt_f to avoid truthy pandas NaN traps)
            eda_spot = _first_opt_f(rec.get("spot_apr_at_entry"), prev_open.get("spot_apr_at_entry"), entry_apr)
            eda_ewma24 = _first_opt_f(
                rec.get("ewma_24h_apr_at_entry"),
                rec.get("entry_ewma_apr_pct"),
                prev_open.get("ewma_24h_apr_at_entry"),
                prev_open.get("entry_ewma_apr"),
            )
            eda_ewma7d = _first_opt_f(rec.get("ewma_7d_apr_at_entry"), prev_open.get("ewma_7d_apr_at_entry"))
            eda_sig_src = _clean_str(rec.get("signal_source"), prev_open.get("signal_source"), default="")
            if not eda_sig_src:
                if strategy == "boros_paper":
                    eda_sig_src = "ewma_72h_floating" if (eda_ewma24 is not None and eda_spot is not None and abs(eda_ewma24 - eda_spot) > 1e-4) else "spot_1h_funding"
                elif strategy == "stat_arb_paper":
                    eda_sig_src = "zscore_pairs"
                elif strategy == "micro_alpha_paper":
                    eda_sig_src = "settlement_00" if is_settlement_trade else "h2_liq_wall"
                elif strategy == "xsec_alpha_paper":
                    eda_sig_src = "xsec_24h_btc_resid_rev"
                elif strategy == "xs_funding_shock_paper":
                    eda_sig_src = "xs_funding_shock_8h_168h"
                elif strategy == "xs_session_vol_paper":
                    eda_sig_src = "xs_us_session_14d_vol_surge_12h"
                elif strategy == "xs_clv_pressure_paper":
                    eda_sig_src = "xs_clv_14d_rank"
                elif strategy == "xs_funding_vr_paper":
                    eda_sig_src = "xs_nfrc_30d_var_ratio_14d"
                elif strategy.startswith("xs_"):
                    eda_sig_src = strategy
                elif strategy == "listing_short_paper":
                    eda_sig_src = "listing_short_vol20m_btc15"
                elif strategy == "promoted_alpha_pool_paper":
                    eda_sig_src = "promoted_neutral_alpha_pool_8feat"
                else:
                    eda_sig_src = "ewma_funding_spread" if eda_ewma24 is not None else "spot_1h_funding"
            eda_cap_mult = _first_opt_f(rec.get("capital_lock_multiplier"), prev_open.get("capital_lock_multiplier"))
            if eda_cap_mult is None:
                o_spot_l = max(0.0, _f(prev_open.get("spot_notional_usd")))
                o_marg_l = max(0.0, _f(prev_open.get("margin_locked_usd")))
                if o_spot_l + o_marg_l > 0.0 and notional > 0.0:
                    eda_cap_mult = round((o_spot_l + o_marg_l) / notional, 3)
                elif strategy == "spot_perp_paper":
                    eda_cap_mult = 1.43
                elif strategy == "boros_paper":
                    eda_cap_mult = 0.25
                else:
                    eda_cap_mult = 1.0
            eda_locked_roe = _first_opt_f(
                rec.get("locked_roe_at_entry_pct"),
                rec.get("gross_locked_roe_apr_pct"),
                prev_open.get("locked_roe_at_entry_pct"),
            )
            if eda_locked_roe is None and entry_apr is not None and eda_cap_mult > 0.0:
                eff_entry_apr = (
                    -entry_apr
                    if (
                        strategy == "micro_alpha_paper"
                        and is_settlement_trade
                        and str(trade_dir or "").strip().lower() == "long"
                        and entry_apr < 0.0
                    )
                    else entry_apr
                )
                eda_locked_roe = round(eff_entry_apr / eda_cap_mult, 2)
            eda_bench_t0 = _first_opt_f(
                rec.get("benchmark_tier0_apr_at_entry"),
                prev_open.get("benchmark_tier0_apr_at_entry"),
            )
            if eda_bench_t0 is None:
                eda_bench_t0 = round(tier0_apr, 2)
            eda_excess_roe = round(eda_locked_roe - eda_bench_t0, 2) if eda_locked_roe is not None else None
            eda_ttm_h = _first_opt_f(rec.get("hours_to_maturity_at_entry"), prev_open.get("hours_to_maturity_at_entry"))
            if eda_ttm_h is None and strategy == "boros_paper" and trade_rem_days is not None:
                eda_ttm_h = round(max(0.0, trade_rem_days * 24.0 + hold_hours), 2)
            min_payback_h = _first_opt_f(rec.get("min_payback_hours_at_entry"), prev_open.get("min_payback_hours_at_entry"), min_payback_h)
            eda_pb_exceeds = bool(
                eda_ttm_h is not None and eda_ttm_h > 0.0 and min_payback_h is not None and min_payback_h > eda_ttm_h
            )

            closed_rows.append(
                {
                    "trade_id": trade_id,
                    "strategy": strategy,
                    "strategy_id": canon_sid,
                    "mode": s_mode,
                    "build_sha": _clean_str(rec.get("build_sha"), prev_open.get("build_sha"), st_sha, default="") or None,
                    "config_hash": _clean_str(rec.get("config_hash"), prev_open.get("config_hash"), st_cfg_hash, default="") or None,
                    "status": "closed",
                    "pair": pair,
                    "symbol": trade_symbol,
                    "venue": trade_venue,
                    "legs": legs,
                    **({"direction": trade_dir} if trade_dir is not None else {}),
                    **({"short_hl": trade_short_hl} if trade_short_hl is not None else {}),
                    **({"borrow_apr_pct": round(trade_borrow_apr, 4)} if trade_borrow_apr is not None else {}),
                    **({"market_id": trade_market_id} if trade_market_id is not None else {}),
                    **({"entry_fixed_apr_pct": round(entry_fixed_apr, 4)} if entry_fixed_apr is not None else {}),
                    **({"days_to_maturity": round(trade_rem_days, 4)} if trade_rem_days is not None else {}),
                    "opened_at": _fmt_utc(open_ms) if open_ms > 0 else None,
                    "opened_at_ms": open_ms if open_ms > 0 else None,
                    "closed_at": _fmt_utc_or_norm(ts_ms, rec.get("observed_at_utc")),
                    "closed_at_ms": ts_ms,
                    "hold_hours": round(hold_hours, 2),
                    "notional_usd": round(notional, 2),
                    "entry_spread_apr": round(entry_apr, 2) if entry_apr is not None else None,
                    "avg_realized_spread_apr": round(avg_apr, 2) if avg_apr is not None else None,
                    "exit_spread_apr": round(exit_apr, 2) if exit_apr is not None else None,
                    "entry_cost_bps": entry_cost_bps,
                    "exit_cost_bps": exit_cost_bps,
                    "rebalance_cost_bps": rebalance_bps,
                    "round_trip_cost_usd": rt_cost_rounded,
                    "gross_alpha_usd": gross_alpha,
                    "funding_pnl_usd": round(funding_pnl, 4) if funding_pnl is not None else 0.0,
                    "basis_pnl_usd": round(basis_pnl, 4) if basis_pnl is not None else 0.0,
                    "basis_or_pair_pnl_usd": round(basis_pnl, 4) if basis_pnl is not None else 0.0,
                    "settlement_capture_usd": round(settlement_pnl, 4) if settlement_pnl is not None else 0.0,
                    "costs_breakdown_usd": {
                        "entry_fee": entry_fee,
                        "exit_fee": exit_fee,
                        "entry_slippage": entry_slip,
                        "exit_slippage": exit_slip,
                        **({"settle_fee": settle_rounded} if settle_rounded > 0.0 else {}),
                        **({"rebalance_or_other_fee": rebalance_or_other_fee} if rebalance_or_other_fee > 0.0 else {}),
                    },
                    "slippage_audit_bps": {
                        "modeled_rt_bps": modeled_rt_bps,
                        "realized_rt_bps": realized_rt_bps,
                    },
                    "net_pnl_usd": round(net_pnl, 4) if net_pnl is not None else None,
                    "payback_achieved": paid_back,
                    "exit_reason": canon_exit,
                    "exit_reason_raw": raw_reason,
                    "entry_decision_audit": {
                        "signal_source": eda_sig_src,
                        "spot_apr_at_entry": round(eda_spot, 2) if eda_spot is not None else None,
                        "ewma_24h_apr_at_entry": round(eda_ewma24, 2) if eda_ewma24 is not None else None,
                        "ewma_7d_apr_at_entry": round(eda_ewma7d, 2) if eda_ewma7d is not None else None,
                        "capital_lock_multiplier": round(eda_cap_mult, 3),
                        "locked_roe_at_entry_pct": round(eda_locked_roe, 2) if eda_locked_roe is not None else None,
                        "benchmark_tier0_apr_at_entry": round(eda_bench_t0, 2),
                        "excess_roe_at_entry_pct": eda_excess_roe,
                        "hours_to_maturity_at_entry": round(eda_ttm_h, 2) if eda_ttm_h is not None else None,
                        "payback_exceeds_maturity": eda_pb_exceeds,
                    },
                    "exit_diagnostics": {
                        "min_payback_hours_at_entry": min_payback_h,
                        "hold_to_payback_ratio": hold_to_payback,
                        "premature_exit_flag": premature_flag,
                        "entry_signal_ewma_apr": _opt_f(rec.get("entry_ewma_apr_pct") or prev_open.get("entry_ewma_apr") or entry_apr),
                        "exit_spot_apr": round(exit_apr, 2) if exit_apr is not None else None,
                        "exit_ewma_24h_apr": exit_ewma_24h,
                        "exit_cost_vs_24h_bleed_ratio": exit_cost_vs_bleed,
                    },
                    "event_timing": {
                        "target_event_ts": target_ev,
                        "opened_lag_sec": opened_lag_sec,
                        "avg_unhedged_beta_usd": avg_unhedged_beta,
                    },
                    "post_exit_counterfactual": {
                        "would_have_earned_4h_usd": cf_4h,
                        "would_have_earned_24h_usd": cf_24h,
                    },
                    "max_adverse_excursion_bps": _first_opt_f(
                        rec.get("mae_bps"),
                        rec.get("max_adverse_excursion_bps"),
                        prev_open.get("mae_bps"),
                        prev_open.get("max_adverse_excursion_bps"),
                    ),
                    "max_favorable_excursion_bps": _first_opt_f(
                        rec.get("mfe_bps"),
                        rec.get("max_favorable_excursion_bps"),
                        prev_open.get("mfe_bps"),
                        prev_open.get("max_favorable_excursion_bps"),
                    ),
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
            if strategy == "listing_short_paper":
                legs = [f"SHORT {pair}", "LONG BTC (1.5x)"]
            else:
                legs = [f"{pair}:{sleeve_tag}"] if sleeve_tag else [pair]
            open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms")))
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
            is_long_settle_open = (
                strategy == "micro_alpha_paper"
                and sleeve_tag.startswith("settlement")
                and str(pos.get("side") or "").strip().lower() == "long"
            )
            if is_long_settle_open:
                # Long :00 settlement positions receive negative funding; orient APR in receiver direction.
                if entry_spr is not None and pos.get("entry_spread_apr_pct") is None and entry_spr < 0.0:
                    entry_spr = -entry_spr
                if avg_spr is not None and pos.get("live_spread_apr_pct") is None and avg_spr < 0.0:
                    avg_spr = -avg_spr
            spot_l = max(0.0, _f(pos.get("spot_notional_usd")))
            marg_l = max(0.0, _f(pos.get("margin_locked_usd"), _f(pos.get("perp_margin_usd"))))
            has_funding_apr = avg_spr is not None or entry_spr is not None
            cap_eff = (
                compute_capital_efficiency(
                    notional_usd=notional,
                    locked_spot_usd=spot_l,
                    locked_margin_usd=marg_l,
                    nominal_apr_pct=_f(avg_spr if avg_spr is not None else entry_spr),
                    benchmark_tier0_apr_pct=tier0_apr,
                )
                if (notional > 0.0 and has_funding_apr)
                else None
            )
            open_event_timing: dict[str, Any] | None = None
            if strategy == "micro_alpha_paper" and sleeve_tag.startswith("settlement"):
                o_target = pos.get("target_event_ts") or _fmt_utc(int(_f(pos.get("settlement_hour_ms") or pos.get("settle_hour_ms"))))
                o_lag = _opt_f(pos.get("opened_lag_sec"))
                if o_lag is None and open_ms > 0:
                    s_h_ms = int(_f(pos.get("settlement_hour_ms") or pos.get("settle_hour_ms")))
                    if s_h_ms > 0:
                        o_lag = round((open_ms - s_h_ms) / 1000.0, 1)
                o_unhedged = _opt_f(pos.get("unhedged_beta_usd"))
                if o_unhedged is None:
                    if bool(pos.get("beta_hedged", False)):
                        h_ntl = max(0.0, _f(pos.get("hedge_notional_usd")))
                        b_val = max(0.0, _f(pos.get("beta_value"), 1.0)) or 1.0
                        o_unhedged = round(abs(notional * b_val - h_ntl), 4)
                    else:
                        o_unhedged = round(notional, 2)
                open_event_timing = {
                    "target_event_ts": o_target,
                    "opened_lag_sec": o_lag,
                    "avg_unhedged_beta_usd": o_unhedged,
                }
            open_qual: str | None = None
            if strategy == "boros_paper":
                open_qual = _clean_str(pos.get("market_id"), key, default="") or None
            elif strategy == "micro_alpha_paper" and sleeve_tag:
                open_qual = sleeve_tag
            open_trade_id = make_trade_id(
                canon_sid,
                pair,
                open_ms if open_ms > 0 else None,
                fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                qualifier=open_qual,
            )
            # Build entry_decision_audit + live_health for open position
            o_tot_locked = spot_l + marg_l
            o_cap_mult = _opt_f(pos.get("capital_lock_multiplier"))
            if o_cap_mult is None:
                o_cap_mult = round(o_tot_locked / notional, 3) if (o_tot_locked > 0.0 and notional > 0.0) else (0.25 if strategy == "boros_paper" else 1.0)
            o_spot_entry = (
                entry_spr
                if is_long_settle_open and entry_spr is not None
                else _opt_f(pos.get("spot_apr_at_entry") or pos.get("entry_funding_apr_pct") or entry_spr)
            )
            o_ewma24_entry = _opt_f(pos.get("ewma_24h_apr_at_entry") or pos.get("entry_ewma_apr_pct") or pos.get("ewma_floating_apr_pct"))
            o_ewma7d_entry = _opt_f(pos.get("ewma_7d_apr_at_entry"))
            o_sig_src = _clean_str(pos.get("signal_source"), default="")
            if not o_sig_src:
                if strategy == "boros_paper":
                    o_sig_src = "ewma_72h_floating" if pos.get("ewma_floating_apr_pct") is not None else "spot_1h_funding"
                elif strategy == "stat_arb_paper":
                    o_sig_src = "zscore_pairs"
                elif strategy == "micro_alpha_paper":
                    o_sig_src = "settlement_00" if sleeve_tag.startswith("settlement") else "h2_liq_wall"
                elif strategy == "xsec_alpha_paper":
                    o_sig_src = "xsec_24h_btc_resid_rev"
                elif strategy == "xs_funding_shock_paper":
                    o_sig_src = "xs_funding_shock_8h_168h"
                elif strategy == "xs_session_vol_paper":
                    o_sig_src = "xs_us_session_14d_vol_surge_12h"
                elif strategy == "xs_clv_pressure_paper":
                    o_sig_src = "xs_clv_14d_rank"
                elif strategy == "xs_funding_vr_paper":
                    o_sig_src = "xs_nfrc_30d_var_ratio_14d"
                elif strategy.startswith("xs_"):
                    o_sig_src = strategy
                elif strategy == "listing_short_paper":
                    o_sig_src = "listing_short_vol20m_btc15"
                elif strategy == "promoted_alpha_pool_paper":
                    o_sig_src = "promoted_neutral_alpha_pool_8feat"
                else:
                    o_sig_src = "ewma_funding_spread" if o_ewma24_entry is not None else "spot_1h_funding"
            o_locked_roe_entry = _opt_f(pos.get("locked_roe_at_entry_pct") or pos.get("gross_locked_roe_apr_pct"))
            if o_locked_roe_entry is None and entry_spr is not None and o_cap_mult > 0.0:
                o_locked_roe_entry = round(entry_spr / o_cap_mult, 2)
            o_bench_t0 = _opt_f(pos.get("benchmark_tier0_apr_at_entry"))
            if o_bench_t0 is None:
                o_bench_t0 = round(tier0_apr, 2)
            o_excess_entry = round(o_locked_roe_entry - o_bench_t0, 2) if o_locked_roe_entry is not None else None
            o_ttm_entry_h = _opt_f(pos.get("hours_to_maturity_at_entry"))
            if o_ttm_entry_h is None and strategy == "boros_paper":
                if _opt_f(pos.get("entry_days_to_maturity")) is not None:
                    o_ttm_entry_h = round(_f(pos.get("entry_days_to_maturity")) * 24.0, 2)
                elif _opt_f(pos.get("hours_to_maturity")) is not None:
                    o_ttm_entry_h = round(_f(pos.get("hours_to_maturity")) + _f(pos.get("hours_held")), 2)
            o_min_pb_h = _opt_f(pos.get("min_payback_hours_at_entry"))
            if o_min_pb_h is None and notional > 0.0 and entry_spr is not None and entry_spr > 0.0:
                est_rt_c = max(abs(_f(pos.get("cum_cost_usd"))) * 2.0, abs(_f(pos.get("est_rt_cost_usd"))))
                o_min_pb_h = _compute_min_payback_hours(notional, est_rt_c, entry_spr)
            o_pb_exceeds = bool(
                o_ttm_entry_h is not None and o_ttm_entry_h > 0.0 and o_min_pb_h is not None and o_min_pb_h > o_ttm_entry_h
            )

            # Live health telemetry for open positions
            cur_spot_apr = _opt_f(pos.get("live_spot_spread_apr_pct") or pos.get("live_funding_apr_pct"))
            if cur_spot_apr is None and strategy == "boros_paper":
                b_sgn = 1.0 if str(pos.get("side") or "long_yu") == "long_yu" else -1.0
                if _opt_f(pos.get("last_floating_apr_pct")) is not None and _opt_f(pos.get("entry_fixed_apr_pct")) is not None:
                    cur_spot_apr = round(b_sgn * (_f(pos.get("last_floating_apr_pct")) - _f(pos.get("entry_fixed_apr_pct"))), 2)
            if cur_spot_apr is None:
                cur_spot_apr = avg_spr
            cur_ewma24_apr = _opt_f(pos.get("ewma_24h_apr_pct") or pos.get("ewma_spread_apr_pct") or avg_spr or cur_spot_apr)
            live_locked_roe = cap_eff["gross_roe_on_locked_pct"] if isinstance(cap_eff, dict) else None
            live_excess_t0 = cap_eff["excess_roe_vs_tier0_pct"] if isinstance(cap_eff, dict) else None

            o_funding_usd = _f(pos.get("cum_funding_usd"), _f(pos.get("funding_usd")))
            if strategy == "listing_short_paper":
                ls_size = _f(pos.get("size"))
                ls_epx = _f(pos.get("entry_px"))
                ls_mpx = _f(pos.get("last_mark_px"), ls_epx) or ls_epx
                ls_bsize = _f(pos.get("btc_size"))
                ls_bepx = _f(pos.get("btc_entry_px"))
                ls_bmpx = _f(pos.get("last_btc_px"), ls_bepx) or ls_bepx
                o_basis_usd = ls_size * (ls_epx - ls_mpx) + ls_bsize * (ls_bmpx - ls_bepx)
            elif strategy == "stat_arb_paper" and pos.get("cum_pair_pnl_usd") is not None:
                o_basis_usd = _f(pos.get("cum_pair_pnl_usd")) - o_funding_usd
            elif strategy in ("xsec_alpha_paper", "xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper") and pos.get("cum_price_pnl_usd") is not None:
                o_basis_usd = _f(pos.get("cum_price_pnl_usd"))
            else:
                o_basis_usd = _f(pos.get("cum_basis_mtm_usd"))

            cum_cost_o = abs(_f(pos.get("cum_cost_usd"), _f(pos.get("costs_usd"))))
            # Fold realized partial-trim PnL/funding/basis/costs on still-open positions
            # (e.g. XSec / Stat-Arb PARTIAL_CLOSE rows) so open_rows + closed_rows reconcile to equity.
            if strategy == "micro_alpha_paper" and sleeve_tag:
                open_match_key = f"{pair}:{sleeve_tag}"
            elif strategy == "boros_paper":
                open_match_key = _clean_str(pos.get("market_id"), key, default=pair)
            else:
                open_match_key = pair
            open_partial_acc = partials_by_key.get(open_match_key) or (
                partials_by_key.get(str(key)) if str(key) != open_match_key else None
            )
            open_partial_net = 0.0
            folded_open_trims = False
            if isinstance(open_partial_acc, dict) and open_partial_acc.get("trims"):
                active_open_trims = [
                    tr_p
                    for tr_p in open_partial_acc["trims"]
                    if open_ms <= 0 or int(_f(tr_p.get("ts_ms"))) <= 0 or int(_f(tr_p.get("ts_ms"))) >= open_ms - 60_000
                ]
                if active_open_trims:
                    o_funding_usd += sum(_f(tr_p.get("funding_pnl")) for tr_p in active_open_trims)
                    o_basis_usd += sum(_f(tr_p.get("basis_pnl")) for tr_p in active_open_trims)
                    cum_cost_o += sum(abs(_f(tr_p.get("rt_cost"))) for tr_p in active_open_trims)
                    open_partial_net = sum(_f(tr_p.get("net_pnl")) for tr_p in active_open_trims)
                    folded_open_trims = True
            if not folded_open_trims:
                pos_p_cost = abs(
                    _f(pos.get("partial_realized_cost_usd"), _f(pos.get("partial_realized_fees_usd")))
                )
                pos_p_fund = _f(pos.get("partial_realized_funding_usd"))
                if pos.get("partial_realized_pnl_usd") is not None:
                    pos_p_net = _f(pos.get("partial_realized_pnl_usd"))
                    pos_p_gross = _f(
                        pos.get("partial_realized_gross_pnl_usd"),
                        pos_p_net + pos_p_cost,
                    )
                elif pos.get("partial_realized_gross_pnl_usd") is not None:
                    pos_p_gross = _f(pos.get("partial_realized_gross_pnl_usd"))
                    pos_p_net = pos_p_gross - pos_p_cost
                else:
                    pos_p_gross = 0.0
                    pos_p_net = 0.0
                if abs(pos_p_net) > 1e-9 or abs(pos_p_fund) > 1e-9 or pos_p_cost > 1e-9:
                    o_funding_usd += pos_p_fund
                    o_basis_usd += pos_p_gross - pos_p_fund
                    cum_cost_o += pos_p_cost
                    open_partial_net = pos_p_net
            est_rt_cost_o = _opt_f(pos.get("est_rt_cost_usd"))
            if est_rt_cost_o is None or est_rt_cost_o <= 0.0:
                est_rt_cost_o = cum_cost_o * 2.0 if cum_cost_o > 0.0 else 0.0
            earned_o = o_funding_usd + o_basis_usd + _f(pos.get("mtm_value_usd"))
            if pos.get("payback_achieved"):
                pb_prog_pct = 100.0
            elif est_rt_cost_o > 1e-6:
                pb_prog_pct = round(max(0.0, min(100.0, (earned_o / est_rt_cost_o) * 100.0)), 1)
            else:
                pb_prog_pct = 0.0
            rem_be_usd = max(0.0, est_rt_cost_o - earned_o)
            eff_live_apr = cur_ewma24_apr if cur_ewma24_apr is not None else cur_spot_apr
            if rem_be_usd <= 1e-6:
                eta_be_h: float | None = 0.0
            elif notional > 0.0 and eff_live_apr is not None and eff_live_apr > 0.0:
                hr_earn = notional * (eff_live_apr / 100.0) / 8760.0
                eta_be_h = round(rem_be_usd / hr_earn, 1) if hr_earn > 1e-6 else None
            else:
                eta_be_h = None

            exit_rules: list[tuple[float, str]] = []
            if has_funding_apr:
                if live_excess_t0 is not None:
                    exit_rules.append((live_excess_t0, "reserve_opportunity_cost"))
                if eff_live_apr is not None:
                    exit_floor = -25.0 if strategy == "boros_paper" else 0.0
                    exit_rules.append((eff_live_apr - exit_floor, "spread_inversion"))
            if exit_rules:
                nearest_dist, nearest_rule = min(exit_rules, key=lambda x: x[0])
                dist_exit_apr: float | None = round(nearest_dist, 2)
                nearest_rule_out: str | None = nearest_rule
            else:
                dist_exit_apr = None
                nearest_rule_out = None
            o_dir = _clean_str(pos.get("direction"), pos.get("side"), default="") or None
            if o_dir is None:
                o_short_hl = pos.get("short_hl") if isinstance(pos.get("short_hl"), bool) else None
                if o_short_hl is not None:
                    o_dir = "short_hl" if o_short_hl else "long_hl"
                elif strategy == "stat_arb_paper":
                    _o_sgn = _opt_f(pos.get("sign_a"))
                    if _o_sgn is not None and abs(_o_sgn) > 0.0:
                        o_dir = "long_a_short_b" if _o_sgn > 0.0 else "short_a_long_b"
                elif strategy == "hip3_paper":
                    _o_ss = _clean_str(pos.get("short_symbol"), default="")
                    _o_ls = _clean_str(pos.get("long_symbol"), default="")
                    if _o_ss and _o_ls:
                        o_dir = f"short_{_o_ss}/long_{_o_ls}"
                elif strategy == "listing_short_paper":
                    o_dir = "short_listing/long_btc"
            o_symbol = (
                _clean_str(pos.get("symbol"), pos.get("coin"), pos.get("base_symbol"), pos.get("pair_id"), pair, default="")
                or pair
            )
            _o_sd = _clean_str(pos.get("short_dex"), default="")
            _o_ld = _clean_str(pos.get("long_dex"), default="")
            o_venue = (
                _clean_str(
                    pos.get("venue"),
                    pos.get("cex_venue"),
                    pos.get("other_dex"),
                    f"{_o_sd}/{_o_ld}" if (_o_sd and _o_ld) else "",
                    default="",
                )
                or ("boros" if strategy == "boros_paper" else "hyperliquid")
            )
            o_hold_hours = _opt_f(pos.get("hours_held"))
            if o_hold_hours is None:
                st_last_ms = int(_f(st.get("last_tick_ms")))
                o_hold_hours = round((st_last_ms - open_ms) / 3_600_000.0, 2) if (open_ms > 0 and st_last_ms > open_ms) else 0.0
            o_net_pnl_usd = (
                round(o_funding_usd + o_basis_usd - cum_cost_o, 4)
                if strategy == "listing_short_paper" and pos.get("net_pnl_usd") is None
                else round(_f(pos.get("net_pnl_usd")) + open_partial_net, 4)
            )
            open_row: dict[str, Any] = {
                "trade_id": open_trade_id,
                "strategy": strategy,
                "strategy_id": canon_sid,
                "mode": s_mode,
                "build_sha": _clean_str(pos.get("build_sha"), st_sha, default="") or None,
                "config_hash": _clean_str(pos.get("config_hash"), st_cfg_hash, default="") or None,
                "status": "open",
                "pair": pair,
                "symbol": o_symbol,
                "venue": o_venue,
                "legs": legs,
                **({"direction": o_dir} if o_dir is not None else {}),
                "opened_at": _fmt_utc_or_norm(open_ms, pos.get("opened_at_utc")),
                "opened_at_ms": open_ms if open_ms > 0 else None,
                "closed_at": None,
                "closed_at_ms": None,
                "hold_hours": round(o_hold_hours, 2),
                "notional_usd": round(notional, 2),
                "entry_spread_apr": entry_spr,
                "avg_realized_spread_apr": avg_spr,
                "exit_spread_apr": None,
                "entry_cost_bps": None,
                "exit_cost_bps": None,
                "round_trip_cost_usd": round(cum_cost_o, 4),
                "gross_alpha_usd": round(o_funding_usd + o_basis_usd, 4),
                "funding_pnl_usd": round(o_funding_usd, 4),
                "basis_pnl_usd": round(o_basis_usd, 4),
                "basis_or_pair_pnl_usd": round(o_basis_usd, 4),
                "settlement_capture_usd": 0.0,
                "net_pnl_usd": o_net_pnl_usd,
                "payback_achieved": bool(pos.get("payback_achieved")),
                "exit_reason": None,
                "exit_reason_raw": None,
                "capital_efficiency": cap_eff,
                "entry_decision_audit": {
                    "signal_source": o_sig_src,
                    "spot_apr_at_entry": round(o_spot_entry, 2) if o_spot_entry is not None else None,
                    "ewma_24h_apr_at_entry": round(o_ewma24_entry, 2) if o_ewma24_entry is not None else None,
                    "ewma_7d_apr_at_entry": round(o_ewma7d_entry, 2) if o_ewma7d_entry is not None else None,
                    "capital_lock_multiplier": round(o_cap_mult, 3),
                    "locked_roe_at_entry_pct": round(o_locked_roe_entry, 2) if o_locked_roe_entry is not None else None,
                    "benchmark_tier0_apr_at_entry": round(o_bench_t0, 2),
                    "excess_roe_at_entry_pct": o_excess_entry,
                    "hours_to_maturity_at_entry": round(o_ttm_entry_h, 2) if o_ttm_entry_h is not None else None,
                    "payback_exceeds_maturity": o_pb_exceeds,
                },
                "live_health": {
                    "current_spread_spot_apr": round(cur_spot_apr, 2) if cur_spot_apr is not None else None,
                    "current_spread_ewma_24h_apr": round(cur_ewma24_apr, 2) if cur_ewma24_apr is not None else None,
                    "live_locked_roe_pct": live_locked_roe,
                    "live_excess_vs_tier0_pct": live_excess_t0,
                    "payback_progress_pct": pb_prog_pct,
                    "eta_to_breakeven_hours": eta_be_h,
                    "distance_to_exit_trigger_apr": dist_exit_apr,
                    "nearest_exit_rule": nearest_rule_out,
                },
                "max_adverse_excursion_bps": _first_opt_f(pos.get("mae_bps"), pos.get("max_adverse_excursion_bps")),
                "max_favorable_excursion_bps": _first_opt_f(pos.get("mfe_bps"), pos.get("max_favorable_excursion_bps")),
            }
            if open_event_timing is not None:
                open_row["event_timing"] = open_event_timing
            open_rows.append(open_row)
    # Deterministically disambiguate any legacy colliding trade_ids per strategy in stable row order
    # so both /api/v1/trades and /api/v1/trades/{trade_id}/timeline resolve identical IDs.
    _disambiguate_trade_ids([*closed_rows, *open_rows])
    return closed_rows, open_rows


def _disambiguate_trade_ids(rows: list[dict[str, Any]]) -> int:
    """Guarantee deterministic, stable unique ``trade_id`` values across extracted rows."""
    seen: dict[str, int] = {}
    disambiguated = 0
    for row in rows:
        raw_tid = str(row.get("trade_id") or "")
        if not raw_tid:
            continue
        cnt = seen.get(raw_tid, 0) + 1
        seen[raw_tid] = cnt
        if cnt > 1:
            row["trade_id"] = f"{raw_tid}~{cnt}"
            row["_trade_id_disambiguated"] = True
            disambiguated += 1
    return disambiguated


def build_trades_payload(
    data_root: Path,
    *,
    strategy: str | None = None,
    status: str = "closed",
    limit: int = 100,
    window: str = "itd",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/trades`` payload across paper strategies."""
    norm_status = str(status or "closed").strip().lower()
    if norm_status not in {"closed", "open", "all"}:
        norm_status = "closed"
    eff_limit = 100 if limit is None else max(1, min(int(limit), 1000))

    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    cf_trades, _ = _load_counterfactual_lookup(data_root)

    if strategy:
        raw_s = strategy.strip().lower()
        canon = _STRATEGY_ALIASES.get(raw_s, canonical_strategy_id(raw_s))
        target_strategies = [canon] if canon in _STRATEGY_FOLDERS else []
    else:
        target_strategies = list(_STRATEGY_FOLDERS.keys())

    trades: list[dict[str, Any]] = []
    summary_by_strategy: dict[str, dict[str, Any]] = {}
    for strat in target_strategies:
        c_rows, o_rows = _extract_strategy_trades(
            data_root, strat, tier0_apr=tier0_apr, counterfactual_trades=cf_trades
        )
        if cutoff_ms > 0:
            c_rows = [r for r in c_rows if int(_f(r.get("closed_at_ms") or r.get("opened_at_ms"))) >= cutoff_ms]
        if c_rows or o_rows:
            paid_cnt = sum(1 for r in c_rows if r.get("payback_achieved"))
            premature_cnt = sum(1 for r in c_rows if (r.get("exit_diagnostics") or {}).get("premature_exit_flag"))
            summary_by_strategy[strat] = {
                "strategy_id": canonical_strategy_id(strat),
                "mode": strategy_mode(strat),
                "closed_count": len(c_rows),
                "open_count": len(o_rows),
                "payback_rate_pct": round((paid_cnt / len(c_rows)) * 100.0, 1) if c_rows else None,
                "premature_exits_count": premature_cnt,
                "avg_hold_hours": round(sum(_f(r.get("hold_hours")) for r in c_rows) / len(c_rows), 2)
                if c_rows
                else None,
                "realized_net_pnl_usd": round(sum(_f(r.get("net_pnl_usd")) for r in c_rows), 2) if c_rows else 0.0,
                "missing_net_pnl_count": sum(1 for r in c_rows if r.get("net_pnl_usd") is None),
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
    # Count rows already disambiguated stably in _extract_strategy_trades and guard against any cross-strategy collision
    disambiguated_count = sum(1 for row in trades if row.pop("_trade_id_disambiguated", False))
    disambiguated_count += _disambiguate_trade_ids(trades)
    for row in trades:
        row.pop("_trade_id_disambiguated", None)
    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "status": norm_status,
        "strategy": strategy,
        "count": len(trades[:eff_limit]),
        "total_available": len(trades),
        "duplicate_trade_ids_disambiguated": disambiguated_count,
        "summary_by_strategy": summary_by_strategy,
        "trades": trades[:eff_limit],
    }


def build_trade_timeline_payload(data_root: Path, trade_id: str) -> dict[str, Any] | None:
    """Build ``GET /api/v1/trades/{trade_id}/timeline`` hourly black-box snapshots."""
    req_id = str(trade_id or "").strip()
    if not req_id or len(req_id) > 200 or ".." in req_id:
        return None

    # Build legacy unqualified fallback key (e.g. ``sid:pair~qual:ts`` -> ``sid:pair:ts``) for pre-qualifier sidecars;
    # keep collision-suffixed IDs (``...:ts~2``) targeting their exact disambiguated record in step 3 unless directly stored.
    has_collision_suffix = False
    tail_parts = req_id.rsplit(":", 1)
    if len(tail_parts) == 2 and "~" in tail_parts[1] and tail_parts[1].split("~", 1)[1].isdigit():
        has_collision_suffix = True
    legacy_req_id: str | None = None
    if (not has_collision_suffix) and "~" in req_id and ":" in req_id:
        parts_r = req_id.split(":")
        if len(parts_r) >= 3 and "~" in parts_r[1]:
            base_pair_r = parts_r[1].split("~", 1)[0]
            legacy_req_id = ":".join([parts_r[0], base_pair_r, *parts_r[2:]])

    def _find_extracted_trade(strat_key: str) -> dict[str, Any] | None:
        try:
            c_tr, o_tr = _extract_strategy_trades(data_root, strat_key)
            for cand_tr in [*o_tr, *c_tr]:
                cand_tid = str(cand_tr.get("trade_id") or "")
                if cand_tid == req_id or (legacy_req_id and cand_tid == legacy_req_id):
                    return cand_tr
        except Exception:
            return None
        return None

    def _ensure_ring_buffer_open(
        raw_snaps: list[Any],
        *,
        strat_key: str,
        pos_doc: dict[str, Any] | None = None,
        matched_trade: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        out_snaps = [dict(s) for s in raw_snaps if isinstance(s, dict)]
        # Strip bogus event="open" from late snapshots (e.g. t+8.0h legacy snapshots mislabeled as open)
        for snap_i in out_snaps:
            if str(snap_i.get("event") or "").strip().lower() == "open":
                th_val = _opt_f(snap_i.get("t_plus_h"))
                if th_val is not None and th_val > 0.05:
                    snap_i.pop("event", None)

        has_valid_open = bool(
            out_snaps
            and str(out_snaps[0].get("event") or "").strip().lower() == "open"
            and ((_opt_f(out_snaps[0].get("t_plus_h")) or 0.0) <= 0.05)
        )
        if not has_valid_open:
            open_ms_syn = 0
            if isinstance(pos_doc, dict):
                open_ms_syn = int(_f(pos_doc.get("opened_ms") or pos_doc.get("settle_hour_ms") or pos_doc.get("entry_ms")))
            if open_ms_syn <= 0 and isinstance(matched_trade, dict):
                open_ms_syn = int(_f(matched_trade.get("opened_at_ms")))
            if open_ms_syn <= 0 and ":" in req_id:
                tail_tok = req_id.rsplit(":", 1)[-1].split("~", 1)[0]
                if tail_tok.isdigit():
                    ts_val = int(tail_tok)
                    open_ms_syn = ts_val * 1000 if ts_val < 10_000_000_000 else ts_val
            if open_ms_syn <= 0 and out_snaps:
                first_ts = int(_f(out_snaps[0].get("ts_ms")))
                first_th = max(0.0, _f(out_snaps[0].get("t_plus_h")))
                if first_ts > 0:
                    open_ms_syn = max(1, first_ts - int(round(first_th * 3_600_000)))
            first_s = out_snaps[0] if out_snaps else {}
            if isinstance(pos_doc, dict):
                entry_fee_syn = abs(_f(pos_doc.get("entry_cost_usd"), _f(pos_doc.get("cum_cost_usd"))))
                spot_syn = _first_opt_f(
                    pos_doc.get("spot_apr_at_entry"),
                    pos_doc.get("entry_spread_apr_pct"),
                    pos_doc.get("entry_funding_apr_pct"),
                    first_s.get("spot_1h_apr"),
                )
                ewma_syn = _first_opt_f(
                    pos_doc.get("ewma_24h_apr_at_entry"),
                    pos_doc.get("entry_ewma_apr_pct"),
                    first_s.get("ewma_24h_apr"),
                )
                fixed_syn = _first_opt_f(pos_doc.get("entry_fixed_apr_pct"), first_s.get("fixed_yu_apr"))
            else:
                entry_fee_syn = abs(_f(first_s.get("cum_fees_usd"))) * 0.5
                spot_syn = _opt_f(first_s.get("spot_1h_apr"))
                ewma_syn = _opt_f(first_s.get("ewma_24h_apr"))
                fixed_syn = _opt_f(first_s.get("fixed_yu_apr"))
                cand_tr = matched_trade if isinstance(matched_trade, dict) else _find_extracted_trade(strat_key)
                if isinstance(cand_tr, dict):
                    tr_open = int(_f(cand_tr.get("opened_at_ms")))
                    if tr_open > 0:
                        open_ms_syn = tr_open
                    cb = cand_tr.get("costs_breakdown_usd") if isinstance(cand_tr.get("costs_breakdown_usd"), dict) else {}
                    ef_tr = abs(_f(cb.get("entry_fee")) + _f(cb.get("entry_slippage")))
                    if ef_tr > 0.0:
                        entry_fee_syn = ef_tr
                    eda_tr = cand_tr.get("entry_decision_audit") if isinstance(cand_tr.get("entry_decision_audit"), dict) else {}
                    spot_syn = _first_opt_f(eda_tr.get("spot_apr_at_entry"), spot_syn)
                    ewma_syn = _first_opt_f(eda_tr.get("ewma_24h_apr_at_entry"), ewma_syn)
                    fixed_syn = _first_opt_f(cand_tr.get("entry_fixed_apr_pct"), fixed_syn)
            open_snap = {
                "t_plus_h": 0.0,
                "ts_ms": open_ms_syn if open_ms_syn > 0 else None,
                "observed_at_utc": _fmt_utc(open_ms_syn) if open_ms_syn > 0 else None,
                "spot_1h_apr": round(spot_syn, 2) if spot_syn is not None else None,
                "ewma_24h_apr": round(ewma_syn, 2) if ewma_syn is not None else None,
                "fixed_yu_apr": round(fixed_syn, 2) if fixed_syn is not None else None,
                "cum_funding_usd": 0.0,
                "cum_fees_usd": round(-abs(entry_fee_syn), 4),
                "net_pnl_usd": round(-abs(entry_fee_syn), 4),
                "event": "open",
            }
            out_snaps.insert(0, open_snap)
        return out_snaps

    def _reconcile_ring_buffer_partials(
        snaps: list[dict[str, Any]],
        *,
        strat_key: str,
        folder: str,
        pair_key: str,
        matched_trade: dict[str, Any] | None,
        status_str: str,
        already_reconciled: bool = False,
    ) -> list[dict[str, Any]]:
        if not snaps:
            return snaps
        open_ms_ref = int(_f((matched_trade or {}).get("opened_at_ms")))
        if open_ms_ref <= 0 and snaps:
            open_ms_ref = int(_f(snaps[0].get("ts_ms")))
        close_ms_ref: int | None = None
        if status_str == "closed":
            cm = int(_f((matched_trade or {}).get("closed_at_ms")))
            if cm <= 0 and snaps:
                cm = int(_f(snaps[-1].get("ts_ms")))
            close_ms_ref = cm if cm > 0 else None
        trims = _load_lifecycle_partial_trims(
            data_root / folder / "trades.parquet",
            strat_key,
            pair_key,
            open_ms=open_ms_ref,
            end_ms=close_ms_ref,
        )
        if not trims:
            return snaps
        # Detect whether persisted closed terminal snapshot ALREADY reflects the full trade PnL
        # (e.g. stat_arb_paper passes whole_net_pnl directly, or new timelines with partials_reconciled=True).
        last_snap = snaps[-1]
        exit_already_matches = bool(already_reconciled)
        if not exit_already_matches and status_str == "closed":
            if isinstance(matched_trade, dict) and matched_trade.get("net_pnl_usd") is not None:
                tr_net_v = _f(matched_trade.get("net_pnl_usd"))
                ex_net_v = _f(last_snap.get("net_pnl_usd"))
                if abs(ex_net_v - tr_net_v) <= 1e-2:
                    exit_already_matches = True
            elif strat_key == "stat_arb_paper":
                exit_already_matches = True
        if already_reconciled:
            return _apply_partial_trims_to_snapshots(
                snaps,
                [],
                matched_trade=matched_trade,
                reconcile_exit=not exit_already_matches,
            )
        return _apply_partial_trims_to_snapshots(
            snaps,
            trims,
            matched_trade=matched_trade,
            reconcile_exit=not exit_already_matches,
        )

    # 1. Check persisted closed trade timelines sidecars first
    for strat, folder in _STRATEGY_FOLDERS.items():
        tl_doc = _read_json(data_root / folder / "trade_timelines.json")
        if isinstance(tl_doc, dict) and isinstance(tl_doc.get("trades"), dict):
            hit = tl_doc["trades"].get(req_id)
            if hit is None and legacy_req_id:
                hit = tl_doc["trades"].get(legacy_req_id)
            if isinstance(hit, dict) and isinstance(hit.get("snapshots"), list):
                matched_tr = _find_extracted_trade(strat)
                hit_pair = str(hit.get("pair") or (matched_tr or {}).get("pair") or "")
                hit_status = str(hit.get("status") or "closed")
                snaps_out = _ensure_ring_buffer_open(
                    hit["snapshots"],
                    strat_key=strat,
                    matched_trade=matched_tr,
                )
                snaps_out = _reconcile_ring_buffer_partials(
                    snaps_out,
                    strat_key=strat,
                    folder=folder,
                    pair_key=hit_pair,
                    matched_trade=matched_tr,
                    status_str=hit_status,
                    already_reconciled=bool(hit.get("partials_reconciled")),
                )
                return {
                    "trade_id": req_id,
                    "strategy_id": canonical_strategy_id(hit.get("strategy_id") or strat),
                    "pair": hit_pair,
                    "status": hit_status,
                    "source": "ring_buffer",
                    "snapshots": snaps_out,
                }

    # 2. Check open positions' live ring buffers in state.json
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = _read_json(data_root / folder / "state.json") or {}
        canon_sid = canonical_strategy_id(strat)
        pos_books_tl: list[tuple[dict[str, Any] | None, str | None]] = [(st.get("positions"), None)]
        if strat == "micro_alpha_paper":
            pos_books_tl.append((st.get("settlement_positions"), "settlement_00"))
        for raw_pos, book_sleeve in pos_books_tl:
            if not isinstance(raw_pos, dict):
                continue
            for key, pos in raw_pos.items():
                if not isinstance(pos, dict):
                    continue
                pair = str(pos.get("pair") or pos.get("symbol") or pos.get("coin") or key)
                open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms")))
                tl_qual: str | None = None
                if strat == "boros_paper":
                    tl_qual = _clean_str(pos.get("market_id"), key, default="") or None
                elif strat == "micro_alpha_paper":
                    tl_qual = _clean_str(pos.get("sleeve"), book_sleeve, "h2_bounce", default="") or None
                cand_id = make_trade_id(
                    canon_sid,
                    pair,
                    open_ms if open_ms > 0 else None,
                    fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                    qualifier=tl_qual,
                )
                legacy_id = make_trade_id(
                    canon_sid,
                    pair,
                    open_ms if open_ms > 0 else None,
                    fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                )
                if cand_id == req_id or legacy_id == req_id:
                    snaps = pos.get("timeline_snapshots") if isinstance(pos.get("timeline_snapshots"), list) else []
                    if snaps:
                        matched_tr = _find_extracted_trade(strat)
                        snaps_out = _ensure_ring_buffer_open(
                            snaps,
                            strat_key=strat,
                            pos_doc=pos,
                            matched_trade=matched_tr,
                        )
                        snaps_out = _reconcile_ring_buffer_partials(
                            snaps_out,
                            strat_key=strat,
                            folder=folder,
                            pair_key=pair,
                            matched_trade=matched_tr,
                            status_str="open",
                            already_reconciled=False,
                        )
                        return {
                            "trade_id": req_id,
                            "strategy_id": canon_sid,
                            "pair": pair,
                            "status": "open",
                            "source": "ring_buffer",
                            "snapshots": snaps_out,
                        }

    # 3. Fallback reconstruction from extracted trade record + rate_observations.json (for historical trades)
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    obs_doc = _read_json(data_root / "hl_counterfactual" / "rate_observations.json") or {}
    obs_series = obs_doc.get("series") if isinstance(obs_doc.get("series"), dict) else {}

    for strat in _STRATEGY_FOLDERS:
        c_rows, o_rows = _extract_strategy_trades(data_root, strat, tier0_apr=tier0_apr)
        for tr in [*o_rows, *c_rows]:
            if str(tr.get("trade_id") or "") != req_id:
                continue
            sid = str(tr.get("strategy_id") or strat)
            pair = str(tr.get("pair") or "")
            status_tr = str(tr.get("status") or "closed")
            eda = tr.get("entry_decision_audit") if isinstance(tr.get("entry_decision_audit"), dict) else {}
            costs_b = tr.get("costs_breakdown_usd") if isinstance(tr.get("costs_breakdown_usd"), dict) else {}
            entry_fees = abs(_f(costs_b.get("entry_fee")) + _f(costs_b.get("entry_slippage")))
            if entry_fees <= 0.0:
                entry_fees = abs(_f(tr.get("round_trip_cost_usd"))) * (0.5 if status_tr == "closed" else 1.0)
            total_fees = abs(_f(tr.get("round_trip_cost_usd"), entry_fees))
            fixed_yu = _opt_f(tr.get("entry_fixed_apr_pct"))
            open_ms = int(_f(tr.get("opened_at_ms")))
            close_ms = int(_f(tr.get("closed_at_ms")))
            hold_h = round(_f(tr.get("hold_hours")), 2)

            snapshots: list[dict[str, Any]] = [
                {
                    "t_plus_h": 0.0,
                    "ts_ms": open_ms if open_ms > 0 else None,
                    "observed_at_utc": tr.get("opened_at"),
                    "spot_1h_apr": eda.get("spot_apr_at_entry"),
                    "ewma_24h_apr": eda.get("ewma_24h_apr_at_entry"),
                    "fixed_yu_apr": fixed_yu,
                    "cum_funding_usd": 0.0,
                    "cum_fees_usd": round(-entry_fees, 4),
                    "net_pnl_usd": round(-entry_fees, 4),
                    "event": "open",
                }
            ]

            # Fill intermediate hourly points from rate_observations.json when available
            if open_ms > 0 and close_ms > open_ms + 3_600_000 and obs_series:
                pair_u = pair.upper()
                matching_ser: list[list[float]] = []
                for k_obs, pts in obs_series.items():
                    if k_obs.startswith(f"{sid}|{pair_u}") and isinstance(pts, list) and pts:
                        matching_ser = pts
                        break
                if matching_ser:
                    last_bucket = 0
                    notional_u = _f(tr.get("notional_usd"))
                    for pt in matching_ser:
                        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                            continue
                        p_ts = int(_f(pt[0]))
                        p_apr = _f(pt[1])
                        if open_ms < p_ts < close_ms:
                            h_el = round((p_ts - open_ms) / 3_600_000.0, 2)
                            h_b = int(h_el)
                            if h_b > last_bucket:
                                last_bucket = h_b
                                est_fund = round(notional_u * (p_apr / 100.0) * (h_el / 8760.0), 4) if notional_u > 0 else 0.0
                                snapshots.append(
                                    {
                                        "t_plus_h": h_el,
                                        "ts_ms": p_ts,
                                        "observed_at_utc": _fmt_utc(p_ts),
                                        "spot_1h_apr": round(p_apr, 2),
                                        "ewma_24h_apr": eda.get("ewma_24h_apr_at_entry"),
                                        "fixed_yu_apr": fixed_yu,
                                        "cum_funding_usd": est_fund,
                                        "cum_fees_usd": round(-entry_fees, 4),
                                        "net_pnl_usd": round(est_fund - entry_fees, 4),
                                    }
                                )

            if status_tr == "closed":
                ed = tr.get("exit_diagnostics") if isinstance(tr.get("exit_diagnostics"), dict) else {}
                raw_er = _clean_str(tr.get("exit_reason_raw"), tr.get("exit_reason"), default="closed")
                snapshots.append(
                    {
                        "t_plus_h": hold_h,
                        "ts_ms": close_ms if close_ms > 0 else None,
                        "observed_at_utc": tr.get("closed_at"),
                        "spot_1h_apr": ed.get("exit_spot_apr") if ed.get("exit_spot_apr") is not None else tr.get("exit_spread_apr"),
                        "ewma_24h_apr": ed.get("exit_ewma_24h_apr"),
                        "fixed_yu_apr": fixed_yu,
                        "cum_funding_usd": round(_f(tr.get("funding_pnl_usd")), 4),
                        "cum_fees_usd": round(-total_fees, 4),
                        "net_pnl_usd": round(_f(tr.get("net_pnl_usd")), 4),
                        "event": f"exit:{raw_er}",
                    }
                )
            elif hold_h > 0.0:
                lh = tr.get("live_health") if isinstance(tr.get("live_health"), dict) else {}
                st_live = _read_json(data_root / _STRATEGY_FOLDERS[strat] / "state.json") or {}
                live_ts_ms = int(_f(st_live.get("last_tick_ms") or st_live.get("observed_at_ms")))
                if live_ts_ms <= 0 or (open_ms > 0 and live_ts_ms < open_ms):
                    if open_ms > 0:
                        live_ts_ms = open_ms + int(round(hold_h * 3_600_000))
                    else:
                        live_ts_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
                snapshots.append(
                    {
                        "t_plus_h": hold_h,
                        "ts_ms": live_ts_ms,
                        "observed_at_utc": _fmt_utc(live_ts_ms),
                        "spot_1h_apr": lh.get("current_spread_spot_apr"),
                        "ewma_24h_apr": lh.get("current_spread_ewma_24h_apr"),
                        "fixed_yu_apr": fixed_yu,
                        "cum_funding_usd": round(_f(tr.get("funding_pnl_usd")), 4),
                        "cum_fees_usd": round(-entry_fees, 4),
                        "net_pnl_usd": round(_f(tr.get("net_pnl_usd")), 4),
                        "event": "live",
                    }
                )

            return {
                "trade_id": req_id,
                "strategy_id": sid,
                "pair": pair,
                "status": status_tr,
                "source": "reconstructed",
                "snapshots": snapshots,
            }

    return None


def _extract_boros_gate_state(data_root: Path, st: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve Boros gate rejections from persisted state counters or derive from ``hl_boros/snapshot.json``."""
    if not isinstance(st, dict):
        return None
    raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
    if isinstance(raw_counts, dict) and any(int(_f(v)) > 0 for v in raw_counts.values()):
        return st

    snap = _read_json(data_root / "hl_boros" / "snapshot.json")
    markets = snap.get("markets") if isinstance(snap, dict) and isinstance(snap.get("markets"), list) else None
    if not markets:
        return st

    positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
    open_ids = {str(k) for k in positions.keys()}
    open_syms = {str(p.get("symbol") or "").strip().upper() for p in positions.values() if isinstance(p, dict) and p.get("symbol")}
    snap_obs_ms = int(_f(snap.get("observed_at_ms"), _f(st.get("last_tick_ms"))))
    synth_counts: dict[str, int] = {}
    synth_breakdown: dict[str, dict[str, int]] = {}
    synth_recent: list[dict[str, Any]] = []
    rt_cost_bps = float(DEFAULT_PERP_ROUND_TRIP_COST_BPS) + 10.0

    for mkt in markets:
        if not isinstance(mkt, dict):
            continue
        mid = str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name") or "")
        sym = str(mkt.get("symbol") or mkt.get("name") or mid)
        sym_u = sym.strip().upper()
        if mid in open_ids or (sym_u and sym_u in open_syms):
            continue

        from hl_quant.hl_boros_fixed_funding import is_boros_spread_market_meta

        days = _f(mkt.get("days_to_maturity"), 0.0)
        is_spread = is_boros_spread_market_meta(
            explicit_flag=mkt.get("is_spread_market"),
            name=mkt.get("name"),
            symbol=sym_u,
        )
        ref_source = str(mkt.get("floating_reference_source") or "boros_api")
        spread_flt = _opt_f(mkt.get("spread_floating_apr_pct"))
        flt = _opt_f(mkt.get("floating_apr_pct"))
        if is_spread and spread_flt is not None and (flt is None or ref_source == "hl_minus_gate_live"):
            flt = spread_flt
        bid = _opt_f(mkt.get("best_bid_apr_pct"))
        ask = _opt_f(mkt.get("best_ask_apr_pct"))

        reason_raw = ""
        detail = ""
        cand_apr = 0.0
        failed_raw: list[str] = []
        if not bool(mkt.get("is_actionable", True)):
            reason_raw = "not_actionable"
            detail = "illiquid or unquoted Boros market"
            failed_raw = [reason_raw]
        elif days < 7.0:
            reason_raw = "min_days_to_maturity"
            detail = f"ttm={days:.1f}d < 7.0d"
            failed_raw = [reason_raw]
        elif flt is None or (bid is None and ask is None):
            reason_raw = "missing_quote"
            detail = "missing floating or bid/ask APR"
            failed_raw = [reason_raw]
        else:
            hurdle = compute_boros_ttm_lock_hurdle_apr(days, perp_rt_cost_bps=DEFAULT_PERP_ROUND_TRIP_COST_BPS, boros_fee_bps=10.0)
            long_e = (flt - ask) if ask is not None else -math.inf
            short_e = (bid - flt) if bid is not None else -math.inf
            best_e = max(long_e, short_e)
            entry_fixed = ask if (long_e >= short_e and ask is not None) else (bid if bid is not None else 0.0)
            cand_apr = round(max(0.0, best_e), 2) if math.isfinite(best_e) else 0.0
            fails: list[tuple[str, str]] = []
            if best_e < hurdle:
                fails.append(("below_ttm_hurdle", f"edge={best_e:+.2f}% < hurdle={hurdle:.2f}%"))
            if abs(float(entry_fixed)) < 1.0:
                fails.append(("min_abs_fixed_apr", f"|fixed|={abs(float(entry_fixed)):.2f}% < 1.0%"))
            if abs(float(entry_fixed) - flt) < 4.0:
                fails.append(("min_spread_apr", f"|spread|={abs(float(entry_fixed) - flt):.2f}% < 4.0%"))
            breakeven_days = ((rt_cost_bps / 100.0) / best_e) * 365.0 if best_e > 1e-9 else math.inf
            if breakeven_days > 0.40 * days:
                fails.append(("breakeven_ttm_ratio", f"breakeven={breakeven_days:.1f}d > 0.40*ttm({days:.1f}d)"))
            if len(open_ids) >= 4:
                fails.append(("slot_cap", f"open_slots={len(open_ids)} >= 4"))
            if not fails:
                continue
            reason_raw, detail = fails[0]
            failed_raw = [r for r, _ in fails]

        canon = normalize_gate_reason(reason_raw)
        synth_counts[canon] = synth_counts.get(canon, 0) + 1
        norm_fg: list[str] = []
        for fr in failed_raw:
            cf = normalize_gate_reason(fr)
            if cf not in norm_fg:
                norm_fg.append(cf)
        if not norm_fg:
            norm_fg = [canon]
        is_sole = len(norm_fg) == 1
        for fg in norm_fg:
            be = synth_breakdown.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
            be["failed_total"] += 1
            if is_sole:
                be["sole_blocker_count"] += 1
            else:
                for og in norm_fg:
                    if og != fg:
                        co_k = f"co_failed_with_{og}"
                        be[co_k] = be.get(co_k, 0) + 1
        synth_recent.append(
            {
                "ts_ms": snap_obs_ms,
                "symbol": sym,
                "venue": "boros",
                "apr_pct": cand_apr,
                "reason": canon,
                "reason_raw": reason_raw,
                "detail": detail,
                "failed_gates": norm_fg,
            }
        )

    if not synth_counts:
        return st
    merged = dict(st)
    merged["gate_rejections"] = synth_counts
    merged["gate_breakdown"] = synth_breakdown
    existing_recent = st.get("recent_gate_rejections") if isinstance(st.get("recent_gate_rejections"), list) else []
    merged["recent_gate_rejections"] = existing_recent if existing_recent else synth_recent[:100]
    merged["last_tick_ms"] = max(int(_f(st.get("last_tick_ms"))), snap_obs_ms)
    if merged.get("signals_passed_count") is None and merged.get("opened_count") is None:
        merged["signals_passed_count"] = len(open_ids)
    merged["_boros_snapshot_derived"] = True
    return merged


_SAFETY_GATE_RAW_TOKENS: tuple[str, ...] = (
    "blacklisted_pair",
    "blacklisted",
    "blacklist",
    "blocked_coin",
    "toxic_asset",
    "underlying_cash_closed",
    "cash_closed",
    "off_hours",
    "market_closed",
    "weekend",
    "stale_snapshot",
    "stale_quote",
    "stale_oracle",
    "circuit_breaker",
    "kill_switch",
    "drawdown_halt",
    "entries_halted",
    "nav_guard",
    "oracle_div",
    "oracle_band",
    "book_mark",
    "delist",
    "missing_market",
    "missing_quote",
    "not_actionable",
    "post_settlement",
    "entry_window",
    "neg_funding_blocked",
    "isolated_margin_unsafe",
    "cooldown",
    "beta_hedge",
    "wide_spread_hard_cap",
    "wide_spread",
    "missing_bbo_spread",
    "min_oi",
    "min_other_oi",
    "illiquid",
    "interval_mismatch_squeeze",
    "funding_interval_mismatch",
)

_SAFETY_GATE_CANONICAL: frozenset[str] = frozenset(
    {
        "book_mark_div",
        "cooldown",
        "timing_gate",
        "hedge_gate",
        "wide_spread",
        "liquidity_gate",
    }
)


def _resolve_event_gate_reason(ev: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(canon_reason, raw_reason, detail)`` recovering canonical reason from ``reason_raw`` / ``detail``."""
    raw_reason = _clean_str(ev.get("reason_raw"), ev.get("reason"), default="other")
    detail_s = _clean_str(ev.get("detail"), default="")
    canon_reason = normalize_gate_reason(raw_reason, detail=detail_s)
    if canon_reason == "other":
        canon_reason = normalize_gate_reason(_clean_str(ev.get("reason"), default="other"), detail=detail_s)
    return canon_reason, raw_reason, detail_s


def _classify_gate_class(
    canon_reason: str,
    raw_reason: str,
    failed_gates: list[str] | None = None,
    detail: str = "",
) -> str:
    """Classify a gate rejection as ``'safety'`` (hard compliance/blacklist/off-hours/risk guard) or ``'tunable'``."""
    canon_l = str(canon_reason or "").strip().lower()
    raw_l = str(raw_reason or "").strip().lower()
    det_l = str(detail or "").strip().lower()
    if canon_l in _SAFETY_GATE_CANONICAL:
        return "safety"
    if any(tok in raw_l or tok in det_l for tok in _SAFETY_GATE_RAW_TOKENS):
        return "safety"
    if isinstance(failed_gates, list) and failed_gates:
        norm_fgs = [str(g or "").strip().lower() for g in failed_gates if g]
        if any(g in _SAFETY_GATE_CANONICAL for g in norm_fgs) or any(
            any(tok in g for tok in _SAFETY_GATE_RAW_TOKENS) for g in norm_fgs
        ):
            return "safety"
    return "tunable"


def build_gates_diagnostics_payload(
    data_root: Path,
    *,
    window: str = "24h",
    limit: int = 10,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/gates`` opportunity-cost report across all 9 sleeves."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, abs_cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    window_ms = _parse_window_ms(window, default_hours=24.0)
    eff_limit = 10 if limit is None else max(1, min(int(limit), 100))
    _, cf_gates = _load_counterfactual_lookup(data_root)

    # First pass: load all 9 sleeve state/summary docs to establish latest_ts_ms, earliest_ts_ms, and consistent cutoff_ms
    raw_sources: list[tuple[str, dict[str, Any] | None, bool]] = []
    latest_ts_ms = 0
    earliest_ts_ms = 0

    def _note_ts_bounds(ts_val: int) -> None:
        nonlocal latest_ts_ms, earliest_ts_ms
        if ts_val <= 1_000_000_000_000:
            return
        if ts_val > latest_ts_ms:
            latest_ts_ms = ts_val
        if earliest_ts_ms == 0 or ts_val < earliest_ts_ms:
            earliest_ts_ms = ts_val

    def _scan_latest(st: dict[str, Any] | None) -> None:
        if not isinstance(st, dict):
            return
        ts = int(_f(st.get("last_tick_ms") or st.get("observed_at_ms")))
        _note_ts_bounds(ts)
        st_start = int(_f(st.get("started_at_ms") or st.get("gate_hourly_buckets_since_ms")))
        _note_ts_bounds(st_start)
        raw_b = st.get("gate_hourly_buckets")
        if isinstance(raw_b, dict):
            for hk in raw_b:
                try:
                    h_ms = int(hk) * 3_600_000
                except (TypeError, ValueError):
                    continue
                _note_ts_bounds(h_ms)
        for key in ("recent_gate_rejections", "recent_gate_passes"):
            raw_ev = st.get(key)
            if isinstance(raw_ev, list):
                for ev in raw_ev:
                    if isinstance(ev, dict):
                        ev_ts = int(_f(ev.get("ts_ms")))
                        _note_ts_bounds(ev_ts)

    for strat, folder in _STRATEGY_FOLDERS.items():
        st_doc = _read_json(data_root / folder / "state.json")
        is_snap_derived = False
        if strat == "boros_paper":
            st_doc = _extract_boros_gate_state(data_root, st_doc)
            is_snap_derived = bool(isinstance(st_doc, dict) and st_doc.get("_boros_snapshot_derived"))
        _scan_latest(st_doc)
        raw_sources.append((strat, st_doc, is_snap_derived))

    # 8th sleeve: mm_paper_queue (scoped strictly to active_universe + open-inventory coins so retired coins never leak in)
    mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or {}
    mm_synth: dict[str, Any] | None = None
    if mm_doc:
        summaries = mm_doc.get("summaries") if isinstance(mm_doc.get("summaries"), dict) else {}
        raw_mm_univ = mm_doc.get("active_universe")
        mm_active_univ: set[str] | None = (
            {str(c).strip() for c in raw_mm_univ if str(c).strip()}
            if isinstance(raw_mm_univ, list) and raw_mm_univ
            else None
        )
        mm_rej: dict[str, int] = {}
        active_mm = 0
        for coin_k, csum in summaries.items():
            if not isinstance(csum, dict):
                continue
            c_name = str(csum.get("coin") or coin_k)
            inv_abs = abs(_f(csum.get("inventory_usd"), 0.0))
            if mm_active_univ is not None and c_name not in mm_active_univ and inv_abs <= 1e-6:
                continue
            pr = str(csum.get("halt_reason") or csum.get("pause_reason") or "").strip()
            is_paused = bool(csum.get("paused") or pr)
            if is_paused:
                r_key = normalize_gate_reason(pr.split(":", 1)[0].strip() if pr else "paused")
                mm_rej[r_key] = mm_rej.get(r_key, 0) + 1
            else:
                active_mm += 1
        raw_mm_recent = [e for e in (mm_doc.get("recent_gate_rejections") or []) if isinstance(e, dict)]
        if mm_active_univ is not None:
            raw_mm_recent = [
                e for e in raw_mm_recent
                if str(e.get("symbol") or e.get("coin") or "").strip() in mm_active_univ
            ]
        mm_gate_counts = mm_rej if (mm_active_univ is not None or not mm_doc.get("gate_rejections")) else mm_doc.get("gate_rejections")
        mm_synth = {
            "last_tick_ms": mm_doc.get("observed_at_ms"),
            "gate_rejections": mm_gate_counts,
            "signals_passed_count": active_mm,
            "recent_gate_rejections": raw_mm_recent,
        }
        _scan_latest(mm_synth)
    raw_sources.append(("mm_paper_queue", mm_synth, True))

    # 9th sleeve: testnet_executor
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    tn_attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
    tn_synth: dict[str, Any] | None = None
    if tn_risk or tn_attr:
        tn_attr_obs_ms = int(_f(tn_attr.get("observed_at_ms"), 0.0))
        tn_obs_ms = int(_f(tn_risk.get("observed_at_ms") or tn_attr_obs_ms or latest_ts_ms, 0.0))
        tn_rej: dict[str, int] = {}
        tn_recent_rej: list[dict[str, Any]] = []
        tn_gate_breakdown: dict[str, dict[str, int]] = {}
        if norm_window in {"24h", "7d", "since_deploy"}:
            from hl_quant.hl_analytics_risk import is_dry_run_audit_rec

            tn_wins = (
                tn_attr.get("windowed_attribution")
                if isinstance(tn_attr.get("windowed_attribution"), dict)
                else (tn_attr.get("windows") if isinstance(tn_attr.get("windows"), dict) else {})
            )
            tn_win = tn_wins.get(norm_window) if (norm_window in {"24h", "7d"} and isinstance(tn_wins.get(norm_window), dict)) else None
            if norm_window == "since_deploy":
                tn_cut_ms = abs_cutoff_ms
                tn_upper_ms = 0
            else:
                # Anchor rolling audit window to tn_attr.observed_at_ms when windowed_attribution is present
                # so fills and rejections cover the exact same [tn_upper_ms - window_ms, tn_upper_ms] interval.
                tn_upper_ms = tn_attr_obs_ms if (tn_win is not None and tn_attr_obs_ms > 0) else 0
                anchor_ms = tn_upper_ms if tn_upper_ms > 0 else tn_obs_ms
                tn_cut_ms = (anchor_ms - window_ms) if anchor_ms > 0 else abs_cutoff_ms
            if tn_win is not None:
                passed_tn: float | None = _opt_f(tn_win.get("fills_count"))
                if passed_tn is None:
                    passed_tn = 0.0
            elif norm_window == "since_deploy" and abs_cutoff_ms > 0:
                passed_tn = None
            else:
                passed_tn = _opt_f(tn_attr.get("total_fills"))
                if passed_tn is None:
                    passed_tn = _opt_f(tn_attr.get("fills_count"))
            audit_path = data_root / "hl_testnet_audit.jsonl"
            if audit_path.is_file():
                since_deploy_fills = 0
                has_fill_evidence = False
                try:
                    raw_lines = audit_path.read_text(encoding="utf-8").splitlines()
                except Exception:
                    raw_lines = []
                for raw_line in raw_lines:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        rec = json.loads(raw_line)
                    except Exception:
                        continue
                    if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                        continue
                    r_ts = int(_f(rec.get("ts_ms") or rec.get("observed_at_ms"), 0.0))
                    if tn_cut_ms > 0 and r_ts > 0 and r_ts < tn_cut_ms:
                        continue
                    if tn_upper_ms > 0 and r_ts > tn_upper_ms:
                        continue
                    if norm_window == "since_deploy" and abs_cutoff_ms > 0:
                        fc = _opt_f(rec.get("filled_count"))
                        if fc is not None:
                            since_deploy_fills += max(0, int(fc))
                            has_fill_evidence = True
                        elif isinstance(rec.get("fills"), list):
                            since_deploy_fills += len(rec["fills"])
                            has_fill_evidence = True
                    per_coin_gates: dict[str, list[str]] = {}
                    per_coin_raw: dict[str, list[str]] = {}

                    def _add_coin_gate(c_name: str, gate: str, raw_r: str) -> None:
                        gs = per_coin_gates.setdefault(c_name, [])
                        if gate not in gs:
                            gs.append(gate)
                        rs = per_coin_raw.setdefault(c_name, [])
                        if raw_r not in rs:
                            rs.append(raw_r)

                    l2_liq = rec.get("l2_liquidity_rejections") if isinstance(rec.get("l2_liquidity_rejections"), dict) else {}
                    for l2_coin, l2_reasons in l2_liq.items():
                        coin_s = str(l2_coin or "").strip()
                        if not coin_s:
                            continue
                        r_list = [str(x).lower() for x in (l2_reasons if isinstance(l2_reasons, list) else [l2_reasons]) if x]
                        raw_str = ",".join(r_list) or "l2_liquidity_rejections"
                        added_l2 = False
                        for r_item in r_list:
                            if "spread" in r_item:
                                _add_coin_gate(coin_s, "spread_gate", raw_str)
                            else:
                                _add_coin_gate(coin_s, "l2_slippage", raw_str)
                            added_l2 = True
                        if not added_l2:
                            _add_coin_gate(coin_s, "l2_slippage", raw_str)
                    thin_coins = rec.get("thin_book_blocked_coins")
                    if isinstance(thin_coins, list):
                        for cb in thin_coins:
                            coin_s = str(cb or "").strip()
                            if coin_s and coin_s not in l2_liq:
                                _add_coin_gate(coin_s, "l2_slippage", "thin_book_blocked_coins")
                    block_groups = (
                        ("oracle_band_blocked_coins", "book_mark_div"),
                        ("allowlist_blocked_coins", "liquidity_gate"),
                        ("toxic_asset_blocked_coins", "other"),
                    )
                    for fld, canon_r in block_groups:
                        coins_b = rec.get(fld)
                        if not isinstance(coins_b, list):
                            continue
                        for cb in coins_b:
                            coin_s = str(cb or "").strip()
                            if coin_s:
                                _add_coin_gate(coin_s, canon_r, fld)
                    for coin_s, gates_list in per_coin_gates.items():
                        primary_gate = gates_list[0]
                        tn_rej[primary_gate] = tn_rej.get(primary_gate, 0) + 1
                        is_sole_g = len(gates_list) == 1
                        for fg in gates_list:
                            dst_gb = tn_gate_breakdown.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
                            dst_gb["failed_total"] += 1
                            if is_sole_g:
                                dst_gb["sole_blocker_count"] += 1
                            else:
                                for og in gates_list:
                                    if og != fg:
                                        co_k = f"co_failed_with_{og}"
                                        dst_gb[co_k] = int(dst_gb.get(co_k, 0)) + 1
                        tn_recent_rej.append(
                            {
                                "ts_ms": r_ts or tn_obs_ms,
                                "symbol": coin_s,
                                "reason": primary_gate,
                                "reason_raw": ",".join(per_coin_raw.get(coin_s, [])),
                                "failed_gates": gates_list,
                            }
                        )
                if norm_window == "since_deploy" and abs_cutoff_ms > 0 and has_fill_evidence:
                    passed_tn = float(since_deploy_fills)
            if not tn_rej and isinstance(tn_attr.get("gate_rejections"), dict) and norm_window == "since_deploy" and abs_cutoff_ms <= 0:
                tn_rej = dict(tn_attr["gate_rejections"])
        else:
            if isinstance(tn_attr.get("gate_rejections"), dict):
                tn_rej = dict(tn_attr["gate_rejections"])
            elif int(_f(tn_attr.get("alo_rejected_cross"))) > 0:
                tn_rej["spread_gate"] = int(_f(tn_attr.get("alo_rejected_cross")))
            passed_tn = _opt_f(tn_attr.get("total_fills"))
            if passed_tn is None:
                passed_tn = _opt_f(tn_attr.get("fills_count"))
            tn_recent_rej = list(tn_attr.get("recent_gate_rejections") or [])
        tn_synth = {
            "last_tick_ms": tn_risk.get("observed_at_ms") or tn_attr.get("observed_at_ms"),
            "gate_rejections": tn_rej,
            **({"gate_breakdown": tn_gate_breakdown} if tn_gate_breakdown else {}),
            **({"signals_passed_count": int(passed_tn)} if passed_tn is not None else {}),
            "recent_gate_rejections": tn_recent_rej[-100:],
        }
        _scan_latest(tn_synth)
    raw_sources.append(("testnet_executor", tn_synth, False))

    if norm_window in {"since_deploy", "itd"}:
        cutoff_ms = abs_cutoff_ms
    else:
        cutoff_ms = (latest_ts_ms - window_ms) if latest_ts_ms > 0 else abs_cutoff_ms

    def _count_trade_opens(strat_key: str, *, min_ts_ms: int) -> int | None:
        folder = _STRATEGY_FOLDERS.get(strat_key)
        if not folder:
            return None
        df = _read_parquet_cached(data_root / folder / "trades.parquet")
        if df is None or df.empty or "action" not in df.columns:
            return None
        cnt = 0
        for rec in df.to_dict(orient="records"):
            act = str(rec.get("action") or "").upper()
            if act not in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                continue
            ev_ts = _row_ts_ms(rec)
            if min_ts_ms > 0 and ev_ts > 0 and ev_ts < min_ts_ms:
                continue
            cnt += 1
        return cnt

    recent_events: list[dict[str, Any]] = []
    counts_by_strategy_reason: dict[str, dict[str, int]] = {}
    by_strategy: dict[str, dict[str, Any]] = {}
    agg_first_hit: dict[str, int] = {}
    agg_marginal: dict[str, int] = {}
    agg_breakdown: dict[str, dict[str, int]] = {}
    total_rejections = 0
    any_breakdown_truncated = False
    tier0_apr_gates = resolve_tier0_benchmark_apr(data_root)

    for strat_key, st, is_snapshot in raw_sources:
        canon_sid = canonical_strategy_id(strat_key)
        s_mode = strategy_mode(strat_key)
        if not isinstance(st, dict):
            by_strategy[strat_key] = {
                "strategy_id": canon_sid,
                "mode": s_mode,
                "total_evaluated": 0,
                "passed": None,
                "rejected": 0,
                "pass_rate_pct": None,
                "pass_rate_scope": "unavailable",
                "counts_by_reason": {},
                "first_hit_rejections": {},
                "marginal_blocking_rejections": {},
                "gate_breakdown": {},
                "passed_but_failed_payback_24h": 0,
                "gate_leakage_rate_pct": None,
                "what_if_unlocks": {},
            }
            continue

        strat_map: dict[str, int] = {}
        raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
        if isinstance(raw_counts, dict):
            for r_key, cnt in raw_counts.items():
                canon = normalize_gate_reason(str(r_key))
                c_val = max(0, int(_f(cnt)))
                if c_val > 0:
                    strat_map[canon] = strat_map.get(canon, 0) + c_val

        rej_lifetime = sum(strat_map.values())
        raw_rej_field = st.get("recent_gate_rejections")
        if not isinstance(raw_rej_field, list):
            raw_rej_field = st.get("rejected_candidates")
        raw_recent_rej = [e for e in (raw_rej_field or []) if isinstance(e, dict)]
        raw_recent_pass = [e for e in (st.get("recent_gate_passes") or []) if isinstance(e, dict)]

        def _breakdown_from_events(
            events: list[dict[str, Any]],
            fallback_map: dict[str, int],
            *,
            allow_maskless_events: bool = False,
        ) -> dict[str, dict[str, Any]]:
            bd: dict[str, dict[str, Any]] = {}
            has_masks = any(isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] for ev in events)
            if has_masks or (allow_maskless_events and events):
                for ev in events:
                    canon_ev, _raw_ev, detail_ev = _resolve_event_gate_reason(ev)
                    raw_fg = ev.get("failed_gates")
                    if not isinstance(raw_fg, list) or not raw_fg:
                        norm_fg = [canon_ev]
                    else:
                        if len(raw_fg) == 1 and str(raw_fg[0] or "").strip().lower() == str(ev.get("reason") or "").strip().lower():
                            norm_fg = [canon_ev]
                        else:
                            norm_fg = list(
                                dict.fromkeys(
                                    normalize_gate_reason(
                                        str(x),
                                        detail=detail_ev if str(x).strip().lower() == "other" else None,
                                    )
                                    for x in raw_fg
                                )
                            )
                    is_sole = len(norm_fg) == 1
                    for fg in norm_fg:
                        dst = bd.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
                        dst["failed_total"] += 1
                        if is_sole:
                            dst["sole_blocker_count"] += 1
                        else:
                            for og in norm_fg:
                                if og != fg:
                                    co_key = f"co_failed_with_{og}"
                                    dst[co_key] = int(dst.get(co_key, 0)) + 1
            elif fallback_map:
                single_reason_only = len(fallback_map) == 1
                for g_k, g_cnt in fallback_map.items():
                    bd[g_k] = {
                        "failed_total": g_cnt,
                        "sole_blocker_count": g_cnt if single_reason_only else None,
                    }
            return bd

        # Build per-strategy multi-gate breakdown (first_hit vs sole_blocker vs co_failed)
        strat_breakdown: dict[str, dict[str, Any]] = {}
        raw_gb = st.get("gate_breakdown")
        if isinstance(raw_gb, dict) and raw_gb:
            for g_k, g_v in raw_gb.items():
                if not isinstance(g_v, dict):
                    continue
                cg = normalize_gate_reason(str(g_k))
                dst = strat_breakdown.setdefault(cg, {"failed_total": 0, "sole_blocker_count": 0})
                dst["failed_total"] += max(0, int(_f(g_v.get("failed_total"))))
                dst["sole_blocker_count"] += max(0, int(_f(g_v.get("sole_blocker_count"))))
                for sub_k, sub_v in g_v.items():
                    if str(sub_k).startswith("co_failed_with_"):
                        other_c = normalize_gate_reason(str(sub_k)[len("co_failed_with_") :])
                        co_key = f"co_failed_with_{other_c}"
                        c_n = max(0, int(_f(sub_v)))
                        if c_n > 0:
                            dst[co_key] = int(dst.get(co_key, 0)) + c_n
        else:
            strat_breakdown = _breakdown_from_events(raw_recent_rej, strat_map)

        # False-Positive Audit: trades that passed gates yet failed payback / exited prematurely
        passed_failed_pb_24h = 0
        gate_leakage_pct: float | None = None
        if strat_key in _STRATEGY_FOLDERS:
            closed_s, _ = _extract_strategy_trades(data_root, strat_key, tier0_apr=tier0_apr_gates)
            fp_cutoff = cutoff_ms if cutoff_ms > 0 else 0
            closed_in_win = [
                r
                for r in closed_s
                if fp_cutoff <= 0 or int(_f(r.get("closed_at_ms"))) <= 0 or int(_f(r.get("closed_at_ms"))) >= fp_cutoff
            ]
            if closed_in_win:
                passed_failed_pb_24h = sum(
                    1
                    for r in closed_in_win
                    if (not bool(r.get("payback_achieved")))
                    or ((r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True)
                )
                gate_leakage_pct = round((passed_failed_pb_24h / len(closed_in_win)) * 100.0, 1)

        for ev in raw_recent_rej:
            recent_events.append({"strategy": strat_key, "strategy_id": canon_sid, "mode": s_mode, **ev})

        # Compute period-matched passed/rejected counts (never compare open positions against lifetime rejections)
        passed_i: int | None = None
        rej_for_rate = rej_lifetime
        rate_scope = "unavailable"
        explicit_passed = _opt_f(st.get("signals_passed_count"))
        if explicit_passed is None:
            explicit_passed = _opt_f(st.get("opened_count"))

        if is_snapshot:
            passed_i = max(0, int(explicit_passed or 0))
            rej_for_rate = rej_lifetime
            rate_scope = "snapshot"
        elif cutoff_ms > 0:
            # Prefer exact untruncated hourly buckets ONLY when bucket coverage starts at or before
            # cutoff_ms and falls within the 168h retention horizon (never discard pre-upgrade legacy events).
            # When cutoff_ms falls partway through cutoff_hour, exclude pre-cutoff events using the fine-grained
            # recent event rings whenever they provably cover [cutoff_ms, boundary_end_ms); otherwise explicitly
            # report pass_rate_scope="window_hourly_approx" rather than mislabeling a full boundary hour as exact.
            raw_buckets = st.get("gate_hourly_buckets")
            bucket_used = False
            incomplete_bucket_coverage = False
            latest_hour = int(latest_ts_ms) // 3_600_000 if latest_ts_ms > 0 else 0
            cutoff_hour = int(cutoff_ms) // 3_600_000
            boundary_end_ms = (cutoff_hour + 1) * 3_600_000
            is_hour_aligned = (int(cutoff_ms) % 3_600_000) == 0
            rej_ts_list = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) > 0]
            pass_ts_list = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_pass if int(_f(ev.get("ts_ms"))) > 0]

            if isinstance(raw_buckets, dict) and raw_buckets:
                valid_hours: list[int] = []
                tot_b_rej = 0
                tot_b_pass = 0
                post_pass = 0
                post_rej = 0
                bound_pass = 0
                bound_rej = 0
                for hk, b_entry in raw_buckets.items():
                    if not isinstance(b_entry, dict):
                        continue
                    try:
                        h_idx = int(hk)
                    except (TypeError, ValueError):
                        continue
                    valid_hours.append(h_idx)
                    bp = max(0, int(_f(b_entry.get("passed"))))
                    br = max(0, int(_f(b_entry.get("rejected"))))
                    tot_b_pass += bp
                    tot_b_rej += br
                    if h_idx > cutoff_hour:
                        post_pass += bp
                        post_rej += br
                    elif h_idx == cutoff_hour:
                        bound_pass += bp
                        bound_rej += br

                if valid_hours:
                    raw_since = int(_f(st.get("gate_hourly_buckets_since_ms")))
                    if raw_since > 0:
                        buckets_since_ms = raw_since
                    else:
                        min_b_hour = min(valid_hours)
                        all_ts = rej_ts_list + pass_ts_list
                        earliest_ring_ts = min(all_ts) if all_ts else 0
                        all_accounted = (
                            tot_b_rej >= rej_lifetime
                            and (explicit_passed is None or tot_b_pass >= int(explicit_passed))
                            and (earliest_ring_ts == 0 or earliest_ring_ts >= min_b_hour * 3_600_000)
                        )
                        buckets_since_ms = 1 if all_accounted else min_b_hour * 3_600_000

                    within_retention = latest_hour <= 0 or (latest_hour - cutoff_hour) <= 168
                    if buckets_since_ms <= cutoff_ms and within_retention:
                        if is_hour_aligned or (bound_pass == 0 and bound_rej == 0):
                            passed_i = post_pass + bound_pass
                            rej_for_rate = post_rej + bound_rej
                            rate_scope = "window"
                            bucket_used = True
                        else:
                            def _ring_covers_boundary(ts_vals: list[int], raw_evs: list[dict[str, Any]], b_cnt: int) -> bool:
                                if b_cnt <= 0:
                                    return True
                                if not ts_vals:
                                    return False
                                in_h = sum(1 for t in ts_vals if (t // 3_600_000) == cutoff_hour)
                                if len(raw_evs) < 100:
                                    return in_h == b_cnt
                                return min(ts_vals) < cutoff_ms and max(ts_vals) >= cutoff_hour * 3_600_000

                            rej_cov = _ring_covers_boundary(rej_ts_list, raw_recent_rej, bound_rej)
                            pass_cov = _ring_covers_boundary(pass_ts_list, raw_recent_pass, bound_pass)
                            eff_bound_rej = (
                                sum(1 for t in rej_ts_list if cutoff_ms <= t < boundary_end_ms)
                                if rej_cov
                                else bound_rej
                            )
                            eff_bound_pass = (
                                sum(1 for t in pass_ts_list if cutoff_ms <= t < boundary_end_ms)
                                if pass_cov
                                else bound_pass
                            )
                            passed_i = post_pass + eff_bound_pass
                            rej_for_rate = post_rej + eff_bound_rej
                            rate_scope = "window" if (rej_cov and pass_cov) else "window_hourly_approx"
                            bucket_used = True
                    elif buckets_since_ms > cutoff_ms:
                        incomplete_bucket_coverage = True

            if not bucket_used:
                rej_ring_truncated = len(raw_recent_rej) >= 100 and bool(rej_ts_list) and min(rej_ts_list) >= cutoff_ms
                pass_ring_truncated = len(raw_recent_pass) >= 100 and bool(pass_ts_list) and min(pass_ts_list) >= cutoff_ms

                if rej_ring_truncated or pass_ring_truncated:
                    if incomplete_bucket_coverage:
                        # Do not mix post-upgrade signals_passed_count with pre-upgrade lifetime rejections
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "incomplete_coverage"
                    elif explicit_passed is not None:
                        passed_i = max(0, int(explicit_passed))
                        rej_for_rate = rej_lifetime
                        rate_scope = "cumulative_counter"
                    else:
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "truncated_ring"
                else:
                    win_rej = sum(1 for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
                    win_pass_ev: int | None = None
                    if raw_recent_pass:
                        win_pass_ring = sum(1 for ev in raw_recent_pass if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
                        if incomplete_bucket_coverage:
                            tr_opens = _count_trade_opens(strat_key, min_ts_ms=cutoff_ms)
                            win_pass_ev = max(win_pass_ring, tr_opens) if tr_opens is not None else win_pass_ring
                        else:
                            win_pass_ev = win_pass_ring
                    else:
                        tr_opens = _count_trade_opens(strat_key, min_ts_ms=cutoff_ms)
                        if tr_opens is not None:
                            win_pass_ev = tr_opens

                    if win_pass_ev is not None and (raw_recent_rej or rej_lifetime == 0):
                        passed_i = max(0, int(win_pass_ev))
                        rej_for_rate = win_rej
                        rate_scope = "window"
                    elif incomplete_bucket_coverage:
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "incomplete_coverage"
                    elif explicit_passed is not None:
                        passed_i = max(0, int(explicit_passed))
                        rej_for_rate = rej_lifetime
                        rate_scope = "cumulative_counter"
        else:
            if explicit_passed is not None:
                passed_i = max(0, int(explicit_passed))
                rej_for_rate = rej_lifetime
                rate_scope = "itd"
            else:
                tr_opens_itd = _count_trade_opens(strat_key, min_ts_ms=0)
                if tr_opens_itd is not None:
                    passed_i = max(0, int(tr_opens_itd))
                    rej_for_rate = rej_lifetime
                    rate_scope = "itd"
                else:
                    raw_buckets_itd = st.get("gate_hourly_buckets")
                    if isinstance(raw_buckets_itd, dict) and raw_buckets_itd:
                        passed_i = sum(
                            max(0, int(_f(b_ent.get("passed"))))
                            for b_ent in raw_buckets_itd.values()
                            if isinstance(b_ent, dict)
                        )
                        rej_for_rate = rej_lifetime
                        rate_scope = "itd"

        if passed_i is not None:
            tot_eval = max(rej_for_rate + passed_i, int(_f(st.get("total_evaluated"), 0)) if rate_scope in {"itd", "cumulative_counter"} else rej_for_rate + passed_i)
            pass_rate = round((passed_i / tot_eval) * 100.0, 2) if tot_eval > 0 else None
        else:
            tot_eval = rej_for_rate
            pass_rate = None

        breakdown_window_applied = False
        breakdown_truncated = False
        if cutoff_ms > 0 and (not is_snapshot) and strat_key != "testnet_executor" and rate_scope != "cumulative_counter":
            win_events_strat = [ev for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms]
            win_strat_map: dict[str, int] = {}
            for ev in win_events_strat:
                canon_r, _, _ = _resolve_event_gate_reason(ev)
                win_strat_map[canon_r] = win_strat_map.get(canon_r, 0) + 1
            effective_strat_map = win_strat_map
            strat_breakdown = _breakdown_from_events(win_events_strat, win_strat_map, allow_maskless_events=True)
            breakdown_window_applied = True
            rej_ts_check = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) > 0]
            ring_trunc = len(raw_recent_rej) >= 100 and bool(rej_ts_check) and min(rej_ts_check) >= cutoff_ms
            if rate_scope in {"window", "window_hourly_approx"}:
                breakdown_truncated = rej_for_rate > len(win_events_strat)
            else:
                breakdown_truncated = bool(
                    ring_trunc
                    or rate_scope in {"truncated_ring", "incomplete_coverage"}
                    or (rej_lifetime > len(raw_recent_rej) and not win_events_strat)
                )
            if breakdown_truncated:
                any_breakdown_truncated = True
        else:
            effective_strat_map = strat_map
            breakdown_window_applied = bool(cutoff_ms > 0 and strat_key == "testnet_executor")

        strat_marginal: dict[str, int] = {}
        for g_k, g_d in strat_breakdown.items():
            sb = g_d.get("sole_blocker_count")
            if isinstance(sb, int):
                strat_marginal[g_k] = sb
                agg_marginal[g_k] = agg_marginal.get(g_k, 0) + sb
            agg_d = agg_breakdown.setdefault(g_k, {"failed_total": 0, "sole_blocker_count": 0})
            agg_d["failed_total"] += max(0, int(_f(g_d.get("failed_total"))))
            if isinstance(sb, int):
                agg_d["sole_blocker_count"] += max(0, sb)
            for sub_k, sub_v in g_d.items():
                if str(sub_k).startswith("co_failed_with_"):
                    agg_d[sub_k] = int(agg_d.get(sub_k, 0)) + max(0, int(_f(sub_v)))

        if effective_strat_map:
            counts_by_strategy_reason[strat_key] = effective_strat_map
            for r_k, r_cnt in effective_strat_map.items():
                agg_first_hit[r_k] = agg_first_hit.get(r_k, 0) + r_cnt

        if cutoff_ms > 0:
            if rate_scope in {"window", "window_hourly_approx"}:
                total_rejections += rej_for_rate
            else:
                total_rejections += sum(effective_strat_map.values())
        else:
            total_rejections += sum(effective_strat_map.values())

        what_if: dict[str, Any] = {}
        if effective_strat_map.get("l2_slippage", 0) > 0:
            l2_c = effective_strat_map["l2_slippage"]
            est_unlock = int(round(l2_c * 0.8))
            what_if["if_sliced_clip_2000_usd"] = {
                "estimated_unlocked_signals": est_unlock,
                "detail": f"+{est_unlock} signals (l2_slippage drops {l2_c} -> {l2_c - est_unlock})",
            }
        pb_ewma = effective_strat_map.get("payback_gate", 0) + effective_strat_map.get("ewma_gate", 0)
        if pb_ewma > 0:
            est_alo = int(round(pb_ewma * 0.25))
            what_if["if_maker_alo_post_only"] = {
                "estimated_unlocked_signals": est_alo,
                "detail": f"+{est_alo} signals (payback_gate + ewma_gate)",
            }

        by_strategy[strat_key] = {
            "strategy_id": canon_sid,
            "mode": s_mode,
            "total_evaluated": tot_eval,
            "passed": passed_i,
            "rejected": rej_for_rate,
            "rejected_lifetime": rej_lifetime,
            "pass_rate_pct": pass_rate,
            "pass_rate_scope": rate_scope,
            "breakdown_window_applied": breakdown_window_applied,
            "truncated": breakdown_truncated,
            "counts_by_reason": effective_strat_map,
            "first_hit_rejections": dict(effective_strat_map),
            "marginal_blocking_rejections": strat_marginal,
            "gate_breakdown": strat_breakdown,
            "passed_but_failed_payback_24h": passed_failed_pb_24h,
            "gate_leakage_rate_pct": gate_leakage_pct,
            "what_if_unlocks": what_if,
        }


    def _build_shadow_outcome(cf_obj: dict[str, Any] | None, *, fallback_bps: float | None = None, inline: Any = None) -> dict[str, Any] | None:
        if isinstance(inline, dict) and inline.get("verdict"):
            return dict(inline)
        if isinstance(cf_obj, dict):
            sh_bps_c = _opt_f(cf_obj.get("shadow_net_pnl_24h_bps"))
            r24 = _opt_f(cf_obj.get("avg_apr_24h_pct"))
            r6 = _opt_f(cf_obj.get("avg_apr_6h_pct"))
            if sh_bps_c is not None or r24 is not None:
                paid_ok = bool(cf_obj["would_have_paid_back"]) if isinstance(cf_obj.get("would_have_paid_back"), bool) else bool(sh_bps_c is not None and sh_bps_c > 0.0)
                verdict = str(cf_obj.get("verdict") or ("true_missed_alpha" if paid_ok else "saved_from_funding_mirage"))
                return {
                    "realized_mean_apr_6h": round(r6, 2) if r6 is not None else None,
                    "realized_mean_apr_24h": round(r24, 2) if r24 is not None else None,
                    "would_have_paid_back": paid_ok,
                    "verdict": verdict,
                }
        if fallback_bps is not None:
            paid_ok = fallback_bps > 0.0
            return {
                "realized_mean_apr_6h": None,
                "realized_mean_apr_24h": None,
                "would_have_paid_back": paid_ok,
                "verdict": "true_missed_alpha" if paid_ok else "saved_from_funding_mirage",
            }
        return None

    recent_by_cf_key: dict[str, dict[str, Any]] = {}
    for ev in recent_events:
        ev_ts_k = int(_f(ev.get("ts_ms")))
        sym_k = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_k = _clean_str(ev.get("venue"), default="")
        if ev_ts_k > 0 and sym_k:
            recent_by_cf_key[_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_k, ven_k, ev_ts_k)] = ev

    window_events: list[dict[str, Any]] = []
    for ev in recent_events:
        ev_ts = int(_f(ev.get("ts_ms")))
        if cutoff_ms > 0 and ev_ts > 0 and ev_ts < cutoff_ms:
            continue
        canon_reason, raw_reason, detail_s = _resolve_event_gate_reason(ev)
        sym_s = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_s = _clean_str(ev.get("venue"), default="")
        fg_list = ev.get("failed_gates") if isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] else [canon_reason]
        gate_cls = _classify_gate_class(canon_reason, raw_reason, fg_list, detail_s)
        shadow_bps = _opt_f(ev.get("shadow_net_pnl_24h_bps") or ev.get("counterfactual_24h_bps"))
        cf_g = cf_gates.get(_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_s, ven_s, ev_ts)) if ev_ts > 0 else None
        if shadow_bps is None and isinstance(cf_g, dict):
            shadow_bps = _opt_f(cf_g.get("shadow_net_pnl_24h_bps"))
        shadow_outcome = _build_shadow_outcome(cf_g if isinstance(cf_g, dict) else None, fallback_bps=shadow_bps, inline=ev.get("shadow_outcome_24h"))
        window_events.append(
            {
                "strategy": ev.get("strategy"),
                "strategy_id": ev.get("strategy_id"),
                "mode": ev.get("mode"),
                "symbol": sym_s,
                "venue": ven_s,
                "apr_pct": round(_f(ev.get("apr_pct")), 2),
                "reason": canon_reason,
                "reason_raw": raw_reason,
                "gate_class": gate_cls,
                "detail": detail_s,
                "failed_gates": fg_list,
                "shadow_net_pnl_24h_bps": shadow_bps,
                "shadow_outcome_24h": shadow_outcome,
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )

    window_events.sort(key=lambda r: (-_f(r.get("apr_pct")), -int(r.get("ts_ms") or 0)))
    top_rejected = window_events[:eff_limit]
    shadow_items: list[dict[str, Any]] = []
    seen_shadow_triples: set[tuple[str, str, str]] = set()
    for e in top_rejected:
        if e.get("shadow_net_pnl_24h_bps") is None:
            continue
        triple = (
            canonical_strategy_id(str(e.get("strategy_id") or e.get("strategy") or "")),
            str(e.get("symbol") or "").strip().upper(),
            str(e.get("venue") or "").strip().lower(),
        )
        if triple in seen_shadow_triples:
            continue
        seen_shadow_triples.add(triple)
        shadow_items.append(e)
    seen_shadow_keys = {
        _gate_counterfactual_key(
            str(e.get("strategy_id") or ""),
            str(e.get("symbol") or ""),
            str(e.get("venue") or ""),
            int(_f(e.get("ts_ms"))),
        )
        for e in shadow_items
    }
    # Also surface matured evaluations from durable hl_counterfactual/latest.json even if source ring rotated
    for cf_k, cf_v in sorted(
        cf_gates.items(),
        key=lambda kv: int(_f((kv[1] or {}).get("evaluated_at_ms") or (kv[1] or {}).get("ts_ms"))),
        reverse=True,
    ):
        if len(shadow_items) >= eff_limit:
            break
        if cf_k in seen_shadow_keys or not isinstance(cf_v, dict):
            continue
        sh_bps = _opt_f(cf_v.get("shadow_net_pnl_24h_bps"))
        if sh_bps is None:
            continue
        ev_ts = int(_f(cf_v.get("ts_ms")))
        eval_ts = int(_f(cf_v.get("evaluated_at_ms"), ev_ts))
        if cutoff_ms > 0 and eval_ts > 0 and eval_ts < cutoff_ms and ev_ts < cutoff_ms:
            continue
        sid_cf = str(cf_v.get("strategy_id") or "")
        cf_triple = (
            canonical_strategy_id(sid_cf),
            str(cf_v.get("symbol") or "").strip().upper(),
            str(cf_v.get("venue") or "").strip().lower(),
        )
        if cf_triple in seen_shadow_triples:
            continue
        seen_shadow_triples.add(cf_triple)
        orig_ev = recent_by_cf_key.get(cf_k) or {}
        orig_reason_raw = _clean_str(
            cf_v.get("reason_raw"),
            cf_v.get("reason"),
            orig_ev.get("reason_raw"),
            orig_ev.get("reason"),
            default="",
        )
        cf_detail = _clean_str(cf_v.get("detail"), orig_ev.get("detail"), cf_v.get("direction"), default="")
        orig_reason_canon = (
            normalize_gate_reason(orig_reason_raw, detail=cf_detail)
            if orig_reason_raw
            else "counterfactual_matured"
        )
        if orig_reason_canon == "other" and orig_reason_raw:
            orig_reason_canon = normalize_gate_reason(_clean_str(cf_v.get("reason"), orig_reason_raw, default=""), detail=cf_detail)
        orig_reason_raw_out = orig_reason_raw or "counterfactual_matured"
        orig_failed_gates = (
            list(cf_v["failed_gates"])
            if isinstance(cf_v.get("failed_gates"), list) and cf_v["failed_gates"]
            else (
                list(orig_ev["failed_gates"])
                if isinstance(orig_ev.get("failed_gates"), list) and orig_ev["failed_gates"]
                else ([orig_reason_canon] if orig_reason_raw else [])
            )
        )
        entry_apr_cf = _first_opt_f(cf_v.get("entry_apr_pct"), cf_v.get("apr_pct"), orig_ev.get("apr_pct"))
        realized_24h_apr_cf = _opt_f(cf_v.get("avg_apr_24h_pct"))
        eff_apr_cf = entry_apr_cf if entry_apr_cf is not None else _f(realized_24h_apr_cf)
        shadow_items.append(
            {
                "strategy": sid_cf,
                "strategy_id": canonical_strategy_id(sid_cf),
                "mode": strategy_mode(sid_cf),
                "symbol": str(cf_v.get("symbol") or ""),
                "venue": str(cf_v.get("venue") or ""),
                "apr_pct": round(eff_apr_cf, 2),
                "entry_apr_pct": round(entry_apr_cf, 2) if entry_apr_cf is not None else None,
                "realized_24h_apr_pct": round(realized_24h_apr_cf, 2) if realized_24h_apr_cf is not None else None,
                "reason": orig_reason_canon,
                "reason_raw": orig_reason_raw_out,
                "failed_gates": orig_failed_gates,
                "gate_class": _classify_gate_class(orig_reason_canon, orig_reason_raw_out, orig_failed_gates, cf_detail),
                "detail": cf_detail,
                "shadow_net_pnl_24h_bps": sh_bps,
                "shadow_outcome_24h": _build_shadow_outcome(cf_v, fallback_bps=sh_bps),
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )
        seen_shadow_keys.add(cf_k)
    false_rej = sum(1 for e in shadow_items if _f(e.get("shadow_net_pnl_24h_bps")) > 0.0)
    saved_cnt = max(0, len(shadow_items) - false_rej)
    saved_loss_bps = round(sum(abs(_f(e.get("shadow_net_pnl_24h_bps"))) for e in shadow_items if _f(e.get("shadow_net_pnl_24h_bps")) < 0.0), 2)

    end_ts_ms = latest_ts_ms if latest_ts_ms > 0 else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    if norm_window == "since_deploy":
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - abs_cutoff_ms) / 3_600_000.0), 2)
            if (abs_cutoff_ms > 0 and end_ts_ms >= abs_cutoff_ms)
            else 0.0
        )
    elif norm_window == "itd":
        if earliest_ts_ms <= 0:
            ep_c = int(_f(deploy_epoch.get("cutoff_ms")))
            if ep_c > 0:
                earliest_ts_ms = ep_c
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - earliest_ts_ms) / 3_600_000.0), 2)
            if (earliest_ts_ms > 0 and end_ts_ms >= earliest_ts_ms)
            else 0.0
        )
    else:
        eff_window_hours = round(window_ms / 3_600_000.0, 2)

    top_missed = [
        e for e in window_events
        if _f(e.get("apr_pct")) > 0.0 and e.get("gate_class") != "safety"
    ][:eff_limit]

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "window_hours": eff_window_hours,
        "breakdown_window_applied": bool(cutoff_ms > 0),
        "truncated": any_breakdown_truncated,
        "total_rejections": total_rejections,
        "window_events_count": len(window_events),
        "counts_by_strategy_reason": counts_by_strategy_reason,
        "first_hit_rejections": agg_first_hit,
        "marginal_blocking_rejections": agg_marginal,
        "gate_breakdown": agg_breakdown,
        "by_strategy": by_strategy,
        "top_rejected": top_rejected,
        "top_missed_opportunities": top_missed,
        "rejected_counterfactual_24h": {
            "items": shadow_items,
            "evaluated_count": len(shadow_items),
            "false_rejection_rate_pct": round((false_rej / len(shadow_items)) * 100.0, 1) if shadow_items else None,
            "gate_precision_pct": round((saved_cnt / len(shadow_items)) * 100.0, 1) if shadow_items else None,
            "saved_loss_bps": saved_loss_bps,
        },
    }


_CARRY_STRESS_SLEEVES: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "boros_paper",
)

CARRY_EXCESS_ROE_SLEEVES: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "boros_paper",
)

_DISPERSION_STRESS_SLEEVES: tuple[str, ...] = (
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "stat_arb_paper",
    "listing_short_paper",
)

_CEX_VENUE_CAP_WEIGHTS: dict[str, float] = {
    "binance": 0.25,
    "okx": 0.25,
    "bybit": 0.25,
    "bitget": 0.25,
    "gate": 0.25,
    "kucoin": 0.25,
    "deribit_usdc": 0.25,
    "phemex": 0.20,
    "mexc": 0.15,
    "kraken_futures": 0.15,
    "kraken": 0.15,
}

_EXTERNAL_DEX_VENUES: frozenset[str] = frozenset(
    {
        "lighter",
        "variational",
        "paradex",
        "edgex",
        "extended",
        "ethereal",
        "pacifica",
        "ostium",
        "vest",
        "aster",
        "grvt",
        "drift",
        "dydx",
        "gmx",
        "aevo",
        "bybit",
        "binance",
        "okx",
        "bitget",
        "gate",
        "kucoin",
        "coinbase",
        "kraken",
        "mexc",
    }
)

_HL_INTERNAL_DEX_NAMES: frozenset[str] = frozenset(
    {"", "hl", "hyperliquid", "core", "hl_core", "main", "xyz", "flx", "km", "hyna", "vntl", "cash", "io", "para"}
)

_NON_CRYPTO_SYMBOLS: frozenset[str] = frozenset(
    {
        # Precious & industrial metals
        "PAXG", "XAU", "XAUT", "GOLD", "XAG", "SILVER", "PLATINUM", "XPT",
        "PALLADIUM", "XPD", "COPPER", "HG", "ALUMINUM", "NICKEL",
        # Energy & commodities
        "CL", "WTI", "CRUDE", "OIL", "BRENTOIL", "BRENT", "NATGAS", "NG",
        "USOIL", "UKOIL", "WHEAT", "CORN", "SOYBEAN",
        # FX
        "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "CNY", "CNH",
        "KRW", "MXN", "SGD", "HKD", "INR", "BRL", "TRY", "ZAR", "SEK", "NOK",
        "DXY", "USDJPY", "EURUSD", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD",
        # Indices & rates
        "SP500", "SPX", "SPY", "ES", "XYZ100", "NDX", "QQQ", "NAS100", "NQ",
        "DJI", "DOW", "US30", "RUT", "IWM", "VIX", "DAX", "FTSE", "NIKKEI",
        "TLT", "US10Y", "US2Y", "US30Y", "ZB", "ZN",
        # TradFi equities / ETFs
        "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META",
        "COIN", "MSTR", "HOOD", "PLTR", "AMD", "INTC", "NFLX", "ORCL",
        "CRCL", "ARM", "AVGO", "MU", "SMCI", "BABA", "GME", "AMC",
        "GLD", "SLV", "USO", "EWY", "EWZ", "FXI", "HYG",
        # Stablecoins
        "USDC", "USDT", "USDT0", "DAI", "USDE", "USDS", "FDUSD", "USDH",
    }
)


def _is_non_crypto_symbol(raw_symbol: str) -> bool:
    """Return True for TradFi / FX / Commodities / Metals / Equities / Stablecoin tickers."""
    s = str(raw_symbol or "").strip().upper()
    if not s:
        return False
    if ":" in s:
        prefix, base = s.split(":", 1)
        if prefix in {"XYZ", "KM", "FLX", "CASH", "VNTL"}:
            return True
        s = base.strip()
    for sep in ("-", "/"):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    return s in _NON_CRYPTO_SYMBOLS


def _autopilot_allocation_map(ap: dict[str, Any] | None) -> dict[str, float]:
    """Extract non-negative Autopilot per-sleeve USD allocations from normalized state."""
    if not isinstance(ap, dict):
        return {}
    out: dict[str, float] = {}
    raw_alloc = ap.get("sleeve_allocations_usd")
    if isinstance(raw_alloc, dict):
        for k, v in raw_alloc.items():
            out[str(k)] = max(0.0, _f(v))
    for s in ap.get("sleeves") or []:
        if isinstance(s, dict) and s.get("name"):
            sname = str(s["name"])
            if sname not in out:
                out[sname] = max(0.0, _f(s.get("allocation_usd")))
    return out


def _compute_sleeve_locked_usd(sname: str, s_doc: dict[str, Any]) -> float:
    """Unified locked-capital / margin calculator used consistently across lookthrough, idle cash & headroom."""
    if not isinstance(s_doc, dict):
        return 0.0
    pos_vals: list[dict[str, Any]] = []
    if isinstance(s_doc.get("positions"), dict):
        pos_vals.extend(p for p in s_doc["positions"].values() if isinstance(p, dict))
    if sname == "micro_alpha_paper" and isinstance(s_doc.get("settlement_positions"), dict):
        pos_vals.extend(p for p in s_doc["settlement_positions"].values() if isinstance(p, dict))

    agg_locked = max(0.0, _f(s_doc.get("margin_locked_usd"), _f(s_doc.get("collateral_used_usd"))))

    if sname == "spot_perp_paper":
        pos_locked = 0.0
        for p in pos_vals:
            spot_l = max(0.0, _f(p.get("spot_notional_usd")))
            perp_l = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd"))))
            boros_l = max(0.0, _f(p.get("boros_margin_usd")))
            pos_locked += spot_l + perp_l + boros_l
        return pos_locked if pos_locked > 0.0 else agg_locked

    if sname == "boros_paper":
        pos_locked = 0.0
        for p in pos_vals:
            pm = max(
                0.0,
                _f(
                    p.get("collateral_posted_usd"),
                    _f(p.get("boros_margin_usd"), _f(p.get("margin_locked_usd"))),
                ),
            )
            pos_locked += pm
        if pos_locked > 0.0:
            return pos_locked
        return max(0.0, _f(s_doc.get("collateral_used_usd"), _f(s_doc.get("margin_locked_usd"))))

    if sname == "listing_short_paper":
        if agg_locked > 0.0:
            return agg_locked
        pos_locked = 0.0
        for p in pos_vals:
            pm = max(0.0, _f(p.get("margin_locked_usd")))
            if pm <= 0.0:
                coin_ntl = abs(_f(p.get("notional_usd")))
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_ntl = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                pm = (coin_ntl + btc_ntl) / 3.0
            pos_locked += pm
        if pos_locked > 0.0:
            return pos_locked
        gross_n = max(0.0, _f(s_doc.get("gross_notional_usd")))
        return gross_n / 3.0 if gross_n > 0.0 else 0.0

    pos_locked = 0.0
    for p in pos_vals:
        pm = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("collateral_posted_usd"))))
        if pm <= 0.0:
            pm = (
                max(0.0, _f(p.get("spot_notional_usd")))
                + max(0.0, _f(p.get("perp_margin_usd")))
                + max(0.0, _f(p.get("boros_margin_usd")))
            )
        pos_locked += pm
    return pos_locked if pos_locked > 0.0 else agg_locked


def _extract_ex_ante_sleeve_btc_beta(sname: str, s_doc: dict[str, Any] | None) -> float | None:
    """Derive ex-ante BTC beta / net BTC exposure from sleeve state when OLS beta is unavailable."""
    if not isinstance(s_doc, dict):
        return None
    rt = s_doc.get("risk_telemetry") if isinstance(s_doc.get("risk_telemetry"), dict) else {}
    for cand in (
        s_doc.get("net_btc_beta"),
        s_doc.get("ex_ante_btc_beta"),
        s_doc.get("beta_btc"),
        rt.get("net_btc_beta"),
    ):
        v = _opt_f(cand)
        if v is not None:
            return v
    eq = _f(s_doc.get("equity_usd"))
    positions = s_doc.get("positions") if isinstance(s_doc.get("positions"), dict) else {}
    if eq > 0.0 and positions:
        if sname == "listing_short_paper":
            signed_beta_usd = 0.0
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_ntl = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                alt_ntl = abs(_f(p.get("notional_usd")))
                alt_beta = _f(p.get("btc_beta"), 1.0)
                signed_beta_usd += btc_ntl - alt_ntl * alt_beta
            return round(signed_beta_usd / eq, 4)
        has_beta_fields = any(
            isinstance(p, dict) and p.get("signed_notional_usd") is not None and p.get("btc_beta") is not None
            for p in positions.values()
        )
        if has_beta_fields:
            beta_usd = sum(
                _f(p.get("signed_notional_usd")) * _f(p.get("btc_beta"), 1.0)
                for p in positions.values()
                if isinstance(p, dict)
            )
            return round(beta_usd / eq, 4)
        # Direct unhedged BTC directional exposure fallback (single-leg positions with coin == BTC)
        btc_dir_usd = 0.0
        found_btc_dir = False
        for pkey, p in positions.items():
            if not isinstance(p, dict):
                continue
            sym = str(p.get("coin") or p.get("symbol") or pkey).strip().upper()
            if sym != "BTC":
                continue
            if any(k in p for k in ("spot_notional_usd", "perp_notional_usd", "other_dex", "cex_venue", "short_dex", "long_dex")):
                continue
            sn = _opt_f(p.get("signed_notional_usd"))
            if sn is not None:
                btc_dir_usd += sn
                found_btc_dir = True
            else:
                side_s = str(p.get("side") or "").strip().lower()
                ntl = abs(_f(p.get("notional_usd")))
                if ntl > 0.0 and side_s in {"long", "buy", "short", "sell"}:
                    btc_dir_usd += ntl if side_s in {"long", "buy"} else -ntl
                    found_btc_dir = True
        if found_btc_dir:
            return round(btc_dir_usd / eq, 4)
    return None


def _extract_hip3_leg_venues(pos: dict[str, Any]) -> tuple[str, str]:
    """Return ``(venue_leg_1, venue_leg_2)`` for a HIP-3 position, routing external DEX legs (e.g. lighter) out of HL."""
    def _norm_leg(dex_raw: Any, sym_raw: Any) -> str:
        d = str(dex_raw or "").strip().lower()
        if not d and ":" in str(sym_raw or ""):
            d = str(sym_raw).split(":", 1)[0].strip().lower()
        if d in _EXTERNAL_DEX_VENUES:
            return d
        if d and d not in _HL_INTERNAL_DEX_NAMES:
            return d
        return "hyperliquid"

    v_short = _norm_leg(pos.get("short_dex"), pos.get("short_symbol"))
    v_long = _norm_leg(pos.get("long_dex"), pos.get("long_symbol"))
    if v_short == "hyperliquid" and v_long == "hyperliquid":
        o_dex = str(pos.get("other_dex") or pos.get("cex_venue") or "").strip().lower()
        if o_dex and o_dex not in _HL_INTERNAL_DEX_NAMES:
            return "hyperliquid", o_dex
    return v_short, v_long


def _extract_cta_net_btc_usd(ap: dict[str, Any] | None, cta_alloc_usd: float) -> float:
    """Return signed BTC USD exposure held by ``crisis_cta`` (negative = net short).

    Prefers live ``positions_qty["BTC"] * mark_px`` (via ``last_closes`` / ``assets``),
    then ``assets["BTC"]["signed_notional_usd"]`` / ``notional_usd``, then
    ``weights["BTC"] * cta_alloc_usd``. Matches BTC keys case-insensitively.
    """
    if not isinstance(ap, dict):
        return 0.0
    cta_st = ap.get("cta_state") if isinstance(ap.get("cta_state"), dict) else {}
    if not cta_st:
        return 0.0

    def _is_btc_key(raw_k: Any) -> bool:
        k = str(raw_k or "").strip().upper()
        if ":" in k:
            k = k.split(":", 1)[1].strip()
        for suf in ("-PERP", "/USDC", "/USDT", "-USD", "PERP"):
            if k.endswith(suf) and k != suf:
                k = k[: -len(suf)].strip("-_/")
        return k == "BTC"

    pos_qty = cta_st.get("positions_qty") if isinstance(cta_st.get("positions_qty"), dict) else {}
    last_closes = cta_st.get("last_closes") if isinstance(cta_st.get("last_closes"), dict) else {}
    assets = cta_st.get("assets") if isinstance(cta_st.get("assets"), dict) else {}
    weights = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}

    # 1. Exact live quantity * mark price (already in Autopilot-allocated USD)
    qty_usd = 0.0
    found_qty = False
    for k, q_raw in pos_qty.items():
        if not _is_btc_key(k):
            continue
        q = _f(q_raw, 0.0)
        if abs(q) <= 1e-12:
            continue
        a_info = (
            assets.get(k)
            if isinstance(assets.get(k), dict)
            else (assets.get("BTC") if isinstance(assets.get("BTC"), dict) else {})
        )
        px = _f(
            last_closes.get(k),
            _f(
                last_closes.get("BTC"),
                _f(a_info.get("mark_px"), _f(a_info.get("last_close"), _f(a_info.get("price"), 0.0))),
            ),
        )
        if px > 0.0:
            qty_usd += q * px
            found_qty = True
    if found_qty:
        return qty_usd

    # 2. Signed notional in assets["BTC"]
    asset_usd = 0.0
    found_asset_ntl = False
    for k, a_info in assets.items():
        if not _is_btc_key(k) or not isinstance(a_info, dict):
            continue
        sn = _opt_f(a_info.get("signed_notional_usd"))
        if sn is not None:
            asset_usd += sn
            found_asset_ntl = True
        else:
            ntl = _opt_f(a_info.get("notional_usd"))
            side_s = str(a_info.get("side") or "").strip().lower()
            if ntl is not None and abs(ntl) > 0.0 and side_s in {"long", "buy", "short", "sell"}:
                asset_usd += abs(ntl) if side_s in {"long", "buy"} else -abs(ntl)
                found_asset_ntl = True
    if found_asset_ntl:
        return asset_usd

    # 3. CTA weight * allocation_usd
    alloc = max(0.0, _f(cta_alloc_usd, 0.0))
    if alloc <= 0.0:
        return 0.0
    btc_w = 0.0
    found_w = False
    for k, w_raw in weights.items():
        if _is_btc_key(k):
            btc_w += _f(w_raw, 0.0)
            found_w = True
    if not found_w:
        for k, a_info in assets.items():
            if _is_btc_key(k) and isinstance(a_info, dict) and _opt_f(a_info.get("weight")) is not None:
                btc_w += _f(a_info.get("weight"), 0.0)
                found_w = True
    if found_w:
        return btc_w * alloc
    return 0.0


def _allocate_external_venue_equity(
    strat: str,
    st: dict[str, Any],
    venues: list[str],
    eq_pool: float,
) -> dict[str, float]:
    """Allocate a sleeve's external-venue equity pool without locked-margin cancellation.

    Priority:
      1. Explicit per-venue equity/balance map in ``st`` (``venue_equity_usd``,
         ``per_venue_equity_usd``, ``venue_balances_usd``) normalized to ``eq_pool``.
      2. Explicit per-venue cap/share map in ``st`` (``venue_cap_shares``,
         ``max_venue_shares``, ``venue_weights``) normalized across ``venues``.
      3. Strategy cap-weighted allocation (``_CEX_VENUE_CAP_WEIGHTS`` for
         ``cex_dex_paper`` matching venue margin caps; equal-weighted across active
         external venues for ``cross_dex_paper`` and ``hip3_paper``).
    """
    if not venues or eq_pool <= 0.0:
        return {}
    for field in ("venue_equity_usd", "per_venue_equity_usd", "venue_balances_usd"):
        raw_map = st.get(field)
        if isinstance(raw_map, dict) and raw_map:
            norm_map = {str(k).strip().lower(): max(0.0, _f(val)) for k, val in raw_map.items()}
            vals = {v: norm_map.get(v, 0.0) for v in venues}
            tot = sum(vals.values())
            if tot > 0.0:
                return {v: eq_pool * (vals[v] / tot) for v in venues}
    for field in ("venue_cap_shares", "max_venue_shares", "venue_weights"):
        raw_map = st.get(field)
        if isinstance(raw_map, dict) and raw_map:
            norm_map = {str(k).strip().lower(): max(0.0, _f(val)) for k, val in raw_map.items()}
            vals = {v: norm_map.get(v, 0.0) for v in venues}
            tot = sum(vals.values())
            if tot > 0.0:
                return {v: eq_pool * (vals[v] / tot) for v in venues}
    if strat == "cex_dex_paper":
        weights = {v: _CEX_VENUE_CAP_WEIGHTS.get(v, 0.20) for v in venues}
    else:
        weights = {v: 1.0 for v in venues}
    tot_w = sum(weights.values())
    if tot_w <= 0.0:
        eq_each = eq_pool / len(venues)
        return {v: eq_each for v in venues}
    return {v: eq_pool * (weights[v] / tot_w) for v in venues}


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
            "lookthrough_hyperevm_pct": None,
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
    xs_st = ov.get("xsec_alpha_paper") if isinstance(ov.get("xsec_alpha_paper"), dict) else _read_json(data_root / "hl_xsec_alpha_paper" / "state.json")
    xsfs_st = ov.get("xs_funding_shock_paper") if isinstance(ov.get("xs_funding_shock_paper"), dict) else _read_json(data_root / "hl_xs_funding_shock_paper" / "state.json")
    xssv_st = ov.get("xs_session_vol_paper") if isinstance(ov.get("xs_session_vol_paper"), dict) else _read_json(data_root / "hl_xs_session_vol_paper" / "state.json")
    xsclv_st = ov.get("xs_clv_pressure_paper") if isinstance(ov.get("xs_clv_pressure_paper"), dict) else _read_json(data_root / "hl_xs_clv_pressure_paper" / "state.json")
    xsfvr_st = ov.get("xs_funding_vr_paper") if isinstance(ov.get("xs_funding_vr_paper"), dict) else _read_json(data_root / "hl_xs_funding_vr_paper" / "state.json")
    ls_st = ov.get("listing_short_paper") if isinstance(ov.get("listing_short_paper"), dict) else _read_json(data_root / "hl_listing_short_paper" / "state.json")
    ys_snap = ov.get("yield_stack") if isinstance(ov.get("yield_stack"), dict) else _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    hlp_apr = _f((ov.get("hlp_metrics") or {}).get("apr_pct"), _f((sp_st or {}).get("hlp_apr_pct"), 0.0))
    tier0_apr = _f((ap.get("risk_telemetry") or {}).get("tier0_lending_apr_pct"), 5.0)

    ys_best_apr = _f(ap.get("yield_stack_apr_pct"), 0.0) if isinstance(ap, dict) else 0.0
    if ys_best_apr <= 0.0 and isinstance(ys_snap, dict):
        from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

        strats = [r for r in (ys_snap.get("strategies") or []) if isinstance(r, dict) and is_allocatable_yield_stack_strategy(r)]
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
        "xsec_alpha_paper": xs_st,
        "xs_funding_shock_paper": xsfs_st,
        "xs_session_vol_paper": xssv_st,
        "xs_clv_pressure_paper": xsclv_st,
        "xs_funding_vr_paper": xsfvr_st,
        "listing_short_paper": ls_st,
    }

    idle_cash_usd = 0.0
    hlp_usd = 0.0
    tier0_usd = 0.0
    ys_usd = 0.0
    weighted_apr_sum = 0.0
    net_beta_sum = 0.0

    lb_beta: dict[str, float] = {}
    lb_days: dict[str, float] = {}
    lb_rows_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(analytics, dict):
        btc_rows = ((analytics.get("market_exposure") or {}).get("BTC") or {}).get("rows") or []
        for row in btc_rows:
            if isinstance(row, dict) and row.get("id") and _opt_f(row.get("beta")) is not None:
                lb_beta[str(row["id"])] = _f(row["beta"])
        for row in analytics.get("leaderboard") or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            rid = str(row["id"])
            lb_rows_by_id[rid] = row
            if row.get("beta_btc") is not None:
                lb_beta.setdefault(rid, _f(row["beta_btc"]))
            if row.get("days_tracked") is not None:
                lb_days[rid] = max(0.0, _f(row["days_tracked"]))
    lb_beta_aliases: dict[str, float | None] = {
        "spot_perp_paper": lb_beta.get("spot_perp") if "spot_perp" in lb_beta else lb_beta.get("spot_perp_paper"),
        "cross_dex_paper": lb_beta.get("cross_dex") if "cross_dex" in lb_beta else lb_beta.get("cross_dex_paper"),
        "cex_dex_paper": lb_beta.get("cex_dex_paper") if "cex_dex_paper" in lb_beta else lb_beta.get("cex_dex"),
        "hip3_paper": lb_beta.get("hip3_paper") if "hip3_paper" in lb_beta else lb_beta.get("hip3"),
        "stat_arb_paper": lb_beta.get("stat_arb_paper") if "stat_arb_paper" in lb_beta else lb_beta.get("stat_arb"),
        "boros_paper": lb_beta.get("boros_paper") if "boros_paper" in lb_beta else lb_beta.get("boros"),
        "micro_alpha_paper": lb_beta.get("micro_alpha_paper") if "micro_alpha_paper" in lb_beta else lb_beta.get("micro_alpha"),
        "xsec_alpha_paper": lb_beta.get("xsec_alpha_paper"),
        "xs_funding_shock_paper": lb_beta.get("xs_funding_shock_paper"),
        "xs_session_vol_paper": lb_beta.get("xs_session_vol_paper"),
        "xs_clv_pressure_paper": lb_beta.get("xs_clv_pressure_paper"),
        "xs_funding_vr_paper": lb_beta.get("xs_funding_vr_paper"),
        "listing_short_paper": lb_beta.get("listing_short_paper") if "listing_short_paper" in lb_beta else lb_beta.get("listing_short"),
    }

    def _estimate_lookthrough_sleeve_apr_pct(
        sname: str,
        s_doc: dict[str, Any],
        *,
        s_eq: float,
        s_swept_t0: float,
        s_hlp: float,
    ) -> float:
        swept_reserve_apr = (s_swept_t0 / s_eq) * tier0_apr + (s_hlp / s_eq) * hlp_apr
        if sname in ("stat_arb_paper", "micro_alpha_paper", "xsec_alpha_paper", "xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper"):
            cum_ret: float | None = None
            tot_h = 0.0
            folder = _STRATEGY_FOLDERS.get(sname)
            if folder:
                t_df = _read_parquet_cached(data_root / folder / "ticks.parquet")
                ts_col = (
                    "tick_ms"
                    if (t_df is not None and "tick_ms" in t_df.columns)
                    else ("ts_ms" if (t_df is not None and "ts_ms" in t_df.columns) else None)
                )
                if t_df is not None and not t_df.empty and "equity_usd" in t_df.columns and ts_col is not None:
                    valid_df = (
                        t_df[[ts_col, "equity_usd"]]
                        .rename(columns={ts_col: "tick_ms"})
                        .apply(pd.to_numeric, errors="coerce")
                        .dropna()
                        .sort_values("tick_ms")
                    )
                    if len(valid_df) >= 2 and float(valid_df["equity_usd"].iloc[0]) > 0.0:
                        span_h = (float(valid_df["tick_ms"].iloc[-1]) - float(valid_df["tick_ms"].iloc[0])) / 3_600_000.0
                        if span_h >= 6.0:
                            cum_ret = (float(valid_df["equity_usd"].iloc[-1]) / float(valid_df["equity_usd"].iloc[0])) - 1.0
                            tot_h = span_h
            if cum_ret is None:
                st_cap = _f(s_doc.get("starting_capital_usd"), 0.0)
                days_t = lb_days.get(sname, 0.0)
                if st_cap > 0.0 and days_t >= 1.0:
                    cum_ret = (s_eq / st_cap) - 1.0
                    tot_h = days_t * 24.0
            if cum_ret is not None and tot_h >= 6.0:
                is_xsec_sleeve = sname in (
                    "xsec_alpha_paper",
                    "xs_funding_shock_paper",
                    "xs_session_vol_paper",
                    "xs_clv_pressure_paper",
                    "xs_funding_vr_paper",
                )
                ann_cap_hi = 75.0 if (is_xsec_sleeve and cum_ret > 0.0 and tot_h >= 24.0) else 45.0
                shrink_h = 72.0 if (is_xsec_sleeve and tot_h >= 24.0) else 168.0
                ann_realized = max(-25.0, min(ann_cap_hi, cum_ret * (8760.0 / tot_h) * 100.0))
                w_obs = min(0.85, tot_h / (tot_h + shrink_h))
                shrunk_apr = w_obs * ann_realized + (1.0 - w_obs) * tier0_apr
                return max(swept_reserve_apr, shrunk_apr) if shrunk_apr >= tier0_apr else shrunk_apr
            return swept_reserve_apr

        explicit_apr_opt = _opt_f(s_doc.get("blended_portfolio_apr_pct"))
        if explicit_apr_opt is not None:
            return explicit_apr_opt
        active_carry_apr = 0.0
        if isinstance(s_doc.get("positions"), dict) and s_doc["positions"]:
            active_carry_apr = sum(
                _f(p.get("leg_notional_usd") or p.get("hl_notional_usd") or p.get("notional_usd")) * _f(p.get("live_spread_apr_pct"))
                for p in s_doc["positions"].values()
                if isinstance(p, dict)
            ) / s_eq
        return active_carry_apr + swept_reserve_apr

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

    active_risk_weight = 0.0
    cta_btc_counted = False
    sleeve_est_apr_map: dict[str, float] = {}
    sleeve_swept_frac_map: dict[str, float] = {}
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
            ys_usd += alloc
            weighted_apr_sum += wt * ys_best_apr
            continue
        if sname == "crisis_cta":
            active_risk_weight += wt
            cta_btc_counted = True
            eff_cta_alloc = alloc if alloc > 0.0 else (wt * master_eq if master_eq > 0.0 else 0.0)
            cta_btc_usd = _extract_cta_net_btc_usd(ap, eff_cta_alloc)
            if master_eq > 0.0 and abs(cta_btc_usd) > 1e-6:
                net_beta_sum += cta_btc_usd / master_eq
            else:
                cta_w = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
                btc_w = _f(cta_w.get("BTC"))
                net_beta_sum += wt * btc_w
            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            tier0_usd += cta_swept_t0
            idle_cash_usd += cta_unswept_cash
            cta_idle_apr = ((cta_swept_t0 / alloc) * tier0_apr) if alloc > 0.0 else 0.0
            cta_lb = lb_rows_by_id.get("crisis_cta") or {}
            cta_days = _f(cta_lb.get("days_tracked"), 0.0)
            cta_sp = _f(cta_lb.get("share_price_gross"), 0.0)
            if cta_days >= 3.0 and cta_sp > 0.0:
                ann_cta = max(-15.0, min(25.0, (cta_sp - 1.0) * (365.0 / cta_days) * 100.0))
                w_cta = min(0.75, (cta_days * 24.0) / (cta_days * 24.0 + 336.0))
                cta_est_apr = cta_idle_apr + w_cta * ann_cta
                weighted_apr_sum += wt * cta_est_apr
            else:
                weighted_apr_sum += wt * cta_idle_apr
            continue

        active_risk_weight += wt
        s_doc = sleeve_docs.get(sname)
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_locked = _compute_sleeve_locked_usd(sname, s_doc)
            cash_info = extract_sleeve_cash_and_sweep(s_doc, eq=s_eq, locked=s_locked, tier0_apr=tier0_apr)
            s_hlp = float(cash_info["hlp_reserve_usd"])
            s_swept_t0 = float(cash_info["tier0_swept_usd"])
            unallocated_in_sleeve = float(cash_info["uninvested_cash_usd"])
            hlp_usd += alloc * min(1.0, s_hlp / s_eq)
            tier0_usd += alloc * min(1.0, s_swept_t0 / s_eq)
            idle_cash_usd += alloc * min(1.0, unallocated_in_sleeve / s_eq)

            s_apr = _estimate_lookthrough_sleeve_apr_pct(
                sname,
                s_doc,
                s_eq=s_eq,
                s_swept_t0=s_swept_t0,
                s_hlp=s_hlp,
            )
            sleeve_est_apr_map[sname] = s_apr
            sleeve_swept_frac_map[sname] = min(1.0, max(0.0, s_swept_t0 / s_eq))
            weighted_apr_sum += wt * s_apr
        s_ols_beta = lb_beta_aliases.get(sname)
        if s_ols_beta is not None:
            s_eff_beta = s_ols_beta
        else:
            ex_ante_b = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
            s_eff_beta = ex_ante_b if ex_ante_b is not None else 0.0
        net_beta_sum += wt * s_eff_beta

    # Capture live CTA BTC exposure even if crisis_cta was omitted from sleeve_iter
    if not cta_btc_counted and master_eq > 0.0:
        cta_btc_extra = _extract_cta_net_btc_usd(ap, _f(alloc_map.get("crisis_cta")))
        if abs(cta_btc_extra) > 1e-6:
            net_beta_sum += cta_btc_extra / master_eq

    # Add disjoint yield-bearing margin collateral & standing cross-sleeve margin netting recycle APR
    ap_rt_lt = (ap.get("risk_telemetry") or {}) if isinstance(ap, dict) else {}
    cap_eff_lt = ap_rt_lt.get("capital_efficiency") if isinstance(ap_rt_lt.get("capital_efficiency"), dict) else {}
    if cap_eff_lt.get("yield_bearing_margin_enabled"):
        weighted_apr_sum += max(0.0, _f(cap_eff_lt.get("portfolio_incremental_apr_pct"), 0.0))
    if cap_eff_lt.get("standing_margin_netting_recycle_enabled"):
        raw_recycled_lt = cap_eff_lt.get("recycled_hc_margin_usd")
        if raw_recycled_lt is not None and master_eq > 0.0:
            recycled_principal_lt = max(0.0, _f(raw_recycled_lt, 0.0))
            weighted_apr_sum += (recycled_principal_lt / master_eq) * max(0.0, tier0_apr)
        else:
            recycle_apr_lt = max(0.0, _f(ap_rt_lt.get("standing_margin_recycle_apr_pct"), 0.0))
            hc_locked_lt = _f(cap_eff_lt.get("hc_locked_margin_usd"), -1.0)
            if hc_locked_lt >= 0.0 and master_eq > 0.0:
                recycle_apr_lt = min(recycle_apr_lt, (0.50 * hc_locked_lt / master_eq) * max(0.0, tier0_apr))
            weighted_apr_sum += recycle_apr_lt

    # Add gated Portable Alpha Overlay net excess APR (strictly excluding internal Tier-0 sweep yield
    # and deducting Tier-0 opportunity cost of incremental HyperCore margin — zero double-counting).
    pa_lt = ap_rt_lt.get("portable_alpha") if isinstance(ap_rt_lt.get("portable_alpha"), dict) else {}
    if pa_lt.get("enabled") and isinstance(pa_lt.get("overlay_usd"), dict) and master_eq > 0.0:
        ov_margin_lt = (
            pa_lt.get("per_sleeve_overlay_margin_usd")
            if isinstance(pa_lt.get("per_sleeve_overlay_margin_usd"), dict)
            else {}
        )
        for ov_s, raw_ov_u in pa_lt["overlay_usd"].items():
            ov_u = max(0.0, _f(raw_ov_u, 0.0))
            if ov_u <= 0.01:
                continue
            ov_s_str = str(ov_s)
            if ov_s_str in sleeve_est_apr_map:
                ov_s_apr = sleeve_est_apr_map[ov_s_str]
                ov_swept_frac = sleeve_swept_frac_map.get(ov_s_str, 0.0)
            else:
                ov_doc = sleeve_docs.get(ov_s_str)
                if not isinstance(ov_doc, dict):
                    continue
                ov_eq = max(_f(ov_doc.get("equity_usd")), 1.0)
                ov_locked = _compute_sleeve_locked_usd(ov_s_str, ov_doc)
                ov_cash = extract_sleeve_cash_and_sweep(ov_doc, eq=ov_eq, locked=ov_locked, tier0_apr=tier0_apr)
                ov_swept_t0 = float(ov_cash["tier0_swept_usd"])
                ov_hlp = float(ov_cash["hlp_reserve_usd"])
                ov_swept_frac = min(1.0, max(0.0, ov_swept_t0 / ov_eq))
                ov_s_apr = _estimate_lookthrough_sleeve_apr_pct(
                    ov_s_str,
                    ov_doc,
                    s_eq=ov_eq,
                    s_swept_t0=ov_swept_t0,
                    s_hlp=ov_hlp,
                )
            ov_wt = ov_u / master_eq
            ov_excess_apr = ov_s_apr - ov_swept_frac * tier0_apr
            ov_m_u = (
                max(0.0, _f(ov_margin_lt.get(ov_s_str), 0.0))
                if ov_s_str in ov_margin_lt
                else ov_u * max(0.0, 1.0 - ov_swept_frac)
            )
            weighted_apr_sum += ov_wt * ov_excess_apr - (ov_m_u / master_eq) * max(0.0, tier0_apr)

    if active_risk_weight > 0.0 and master_eq > 0.0:
        # Match hl_autopilot.py:5696: passive Tier-0, HLP, and Yield Stack reserves are exempt from 1% active mgmt fee
        lookthrough_active_share = max(0.0, 1.0 - (tier0_usd + hlp_usd + ys_usd) / master_eq)
        weighted_apr_sum -= 1.0 * lookthrough_active_share

    if master_eq <= 0.0:
        return {
            "lookthrough_idle_cash_pct": 0.0,
            "lookthrough_hlp_pct": 0.0,
            "lookthrough_tier0_pct": 0.0,
            "lookthrough_hyperevm_pct": 0.0,
            "expected_blended_net_apr_pct": 0.0,
            "net_btc_beta": 0.0,
        }

    return {
        "lookthrough_idle_cash_pct": round((idle_cash_usd / master_eq) * 100.0, 2),
        "lookthrough_hlp_pct": round((hlp_usd / master_eq) * 100.0, 2),
        "lookthrough_tier0_pct": round((tier0_usd / master_eq) * 100.0, 2),
        "lookthrough_hyperevm_pct": round((ys_usd / master_eq) * 100.0, 2),
        "expected_blended_net_apr_pct": round(weighted_apr_sum, 2),
        "net_btc_beta": round(net_beta_sum, 4),
    }


def _cta_idle_cash_and_swept_tier0(ap: dict[str, Any] | None, alloc_usd: float) -> tuple[float, float]:
    """Split uninvested ``crisis_cta`` allocation into ``(swept_tier0_usd, unswept_idle_cash_usd)``.

    When ``enable_cta_collateral_yield`` is active (evidenced by ``idle_collateral_swept_share``,
    ``collateral_yield_enabled``, or positive ``cum_collateral_yield_usd``), up to 90% of uninvested
    CTA collateral earns live Tier-0 lending yield rather than sitting as 0% idle cash.
    """
    alloc = max(0.0, _f(alloc_usd))
    if alloc <= 0.0:
        return 0.0, 0.0
    cta_st = ap.get("cta_state") if isinstance(ap, dict) and isinstance(ap.get("cta_state"), dict) else {}
    cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
    cta_gross = min(1.0, sum(abs(_f(w)) for w in cta_w.values()))
    uninvested_frac = max(0.0, 1.0 - cta_gross)
    if uninvested_frac <= 0.0:
        return 0.0, 0.0
    explicit_swept = _opt_f(cta_st.get("idle_collateral_swept_share"))
    if explicit_swept is not None:
        swept_frac = min(uninvested_frac, max(0.0, explicit_swept))
    elif bool(cta_st.get("collateral_yield_enabled")) or _f(cta_st.get("cum_collateral_yield_usd")) > 0.0:
        swept_frac = min(uninvested_frac, 0.90)
    else:
        swept_frac = 0.0
    swept_usd = alloc * swept_frac
    unswept_usd = alloc * max(0.0, uninvested_frac - swept_frac)
    return swept_usd, unswept_usd


def _detect_day0_bootstrap_cost_usd(
    ap_ticks_df: pd.DataFrame | None,
    rebal_df: pd.DataFrame | None,
    *,
    starting_capital_usd: float,
) -> float:
    """Detect Day-0 initial portfolio allocation cost when omitted from ``rebalances.parquet``."""
    if ap_ticks_df is None or ap_ticks_df.empty or starting_capital_usd <= 0.0:
        return 0.0
    row0 = ap_ticks_df.iloc[0]
    row0_ts = _row_ts_ms(row0.to_dict())
    first_rebal_ts = 0
    if rebal_df is not None and not rebal_df.empty:
        reb_ts_list = [_row_ts_ms(rec) for rec in rebal_df.to_dict(orient="records")]
        pos_reb_ts = [t for t in reb_ts_list if t > 0]
        if pos_reb_ts:
            first_rebal_ts = min(pos_reb_ts)
    row0_rebalanced = bool(row0.get("rebalanced", False))
    row0_before_first_rebal = row0_ts > 0 and first_rebal_ts > 0 and row0_ts < first_rebal_ts - 60_000
    if row0_rebalanced and not row0_before_first_rebal:
        return 0.0
    row0_reb = abs(_f(row0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in ap_ticks_df.columns else 0.0
    if row0_reb > 0.0:
        return round(row0_reb, 2)
    row0_eq_col = next((c for c in ("gross_equity_usd", "equity_usd") if c in ap_ticks_df.columns), None)
    if row0_eq_col is not None:
        row0_eq = _f(row0.get(row0_eq_col), starting_capital_usd)
        gap0 = starting_capital_usd - row0_eq
        if 0.0 < gap0 <= starting_capital_usd * 0.002:
            return round(gap0, 2)
    return 0.0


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


def _sleeve_intraday_nav_move_24h_pct(path: Path) -> float:
    """Compute max intraday 24h sleeve NAV move (%) from raw ticks (works from Day 1)."""
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return 0.0
    ts_col = next((c for c in ("tick_ms", "ts_ms") if c in df.columns), None)
    eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd", "share_price") if c in df.columns), None)
    if not ts_col or not eq_col:
        return 0.0
    work = df[[ts_col, eq_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(ts_col)
    if len(work) < 2:
        return 0.0
    ts_vals = work[ts_col].to_numpy(dtype="int64")
    eq_vals = work[eq_col].to_numpy(dtype="float64")
    last_ts = int(ts_vals[-1])
    cut_24h = last_ts - 86_400_000
    in_win_idx = [i for i, t in enumerate(ts_vals) if int(t) >= cut_24h]
    if not in_win_idx:
        return 0.0
    first_in = in_win_idx[0]
    # Include the immediately preceding tick only when close to the 24h boundary (<= 4h prior),
    # never bridging multi-day gaps into a synthetic 24h move.
    if first_in > 0 and int(ts_vals[first_in - 1]) >= cut_24h - 4 * 3_600_000:
        start_idx = first_in - 1
    else:
        start_idx = first_in
    win_eq = eq_vals[start_idx:]
    if len(win_eq) < 2:
        return 0.0
    base_eq = float(win_eq[0])
    end_eq = float(win_eq[-1])
    if base_eq <= 0.0:
        return 0.0
    net_move_pct = abs((end_eq / base_eq) - 1.0) * 100.0
    range_move_pct = ((float(win_eq.max()) - float(win_eq.min())) / base_eq) * 100.0
    return max(net_move_pct, range_move_pct)


LEGACY_PRE_SCHEMA_SLEEVE_KEY = "legacy_pre_schema_sleeves"
LEGACY_PRE_SCHEMA_SLEEVE_LABEL = "Legacy pre-schema sleeves (unlogged weights)"


def _parse_weight_json(raw_json: Any) -> dict[str, float]:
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


def _reconstruct_historical_sleeve_pnl(
    data_root: Path,
    ap: dict[str, Any],
    rebal_df: pd.DataFrame | None,
    *,
    skip_pre_weight_extrapolation: bool = False,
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

    if rebal_recs:
        first_ts, _first_rec = rebal_recs[0]
        if start_ms <= 0 or first_ts < start_ms:
            start_ms = first_ts
        if end_ms < rebal_recs[-1][0]:
            end_ms = rebal_recs[-1][0]
        # Find the earliest rebalance carrying valid before_weights_json.
        first_w_idx: int | None = None
        first_bw: dict[str, float] = {}
        for idx, (rts, rec) in enumerate(rebal_recs):
            bw_cand = _parse_weight_json(rec.get("before_weights_json"))
            if bw_cand:
                first_w_idx = idx
                first_bw = bw_cand
                if rts > start_ms and not (skip_pre_weight_extrapolation and idx > 0):
                    eq_first_w = _f(rec.get("gross_equity_usd"), start_cap)
                    intervals.append((start_ms, rts, eq_first_w, first_bw, True))
                break
        start_loop_idx = first_w_idx if first_w_idx is not None else 0
        for idx in range(start_loop_idx, len(rebal_recs)):
            rts, rec = rebal_recs[idx]
            nxt_ts = rebal_recs[idx + 1][0] if idx + 1 < len(rebal_recs) else end_ms
            if nxt_ts <= rts:
                continue
            aw = _parse_weight_json(rec.get("after_weights_json"))
            if aw:
                eq_a = _f(rec.get("gross_equity_usd"), start_cap)
                intervals.append((rts, nxt_ts, eq_a, aw, False))
            elif idx + 1 < len(rebal_recs):
                nxt_bw = _parse_weight_json(rebal_recs[idx + 1][1].get("before_weights_json"))
                if nxt_bw:
                    eq_b = _f(rebal_recs[idx + 1][1].get("gross_equity_usd"), start_cap)
                    intervals.append((rts, nxt_ts, eq_b, nxt_bw, True))
        if not intervals and not skip_pre_weight_extrapolation and start_ms > 0 and end_ms > start_ms:
            cur_w = {
                str(s["name"]): _f(s.get("actual_weight_pct")) / 100.0
                for s in (ap.get("sleeves") or [])
                if isinstance(s, dict) and s.get("name")
            }
            if cur_w:
                eq_end = _f(ap.get("gross_equity_usd"), start_cap)
                intervals.append((start_ms, end_ms, eq_end, cur_w, True))
    elif not skip_pre_weight_extrapolation and start_ms > 0 and end_ms > start_ms:
        cur_w = {
            str(s["name"]): _f(s.get("actual_weight_pct")) / 100.0
            for s in (ap.get("sleeves") or [])
            if isinstance(s, dict) and s.get("name")
        }
        eq_end = _f(ap.get("gross_equity_usd"), start_cap)
        intervals.append((start_ms, end_ms, eq_end, cur_w, True))

    if not intervals and not skip_pre_weight_extrapolation:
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
            from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

            ys_apr = max(
                (
                    _f(r.get("net_deposit_apr_pct"), _f(r.get("net_apr_pct")))
                    for r in (ys_snap.get("strategies") or [])
                    if isinstance(r, dict) and is_allocatable_yield_stack_strategy(r)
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

    t0_cum_auth = _f(ap.get("cum_tier0_lending_yield_usd"))
    if t0_cum_auth > 0.0:
        reconstructed["tier0_lending_reserve"] = round(t0_cum_auth, 2)
    else:
        t0_apr_rec = _f((ap.get("risk_telemetry") or {}).get("tier0_lending_apr_pct"), 5.0)
        if t0_apr_rec > 0.0:
            t0_pnl_rec = 0.0
            for t_a, t_b, eq_ref, w_map, is_closing in intervals:
                w = _f(w_map.get("tier0_lending_reserve"))
                if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                    r_int = (t0_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                    t0_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
            reconstructed["tier0_lending_reserve"] = round(t0_pnl_rec, 2)

    hlp_cum_auth = _f(ap.get("cum_hlp_savings_yield_usd"))
    if hlp_cum_auth > 0.0:
        reconstructed["hlp_savings_reserve"] = round(hlp_cum_auth, 2)
    else:
        hlp_apr_rec = _f((ap.get("risk_telemetry") or {}).get("hlp_reserve_apr_pct"), 10.0)
        if hlp_apr_rec > 0.0:
            hlp_pnl_rec = 0.0
            for t_a, t_b, eq_ref, w_map, is_closing in intervals:
                w = _f(w_map.get("hlp_savings_reserve"))
                if w > 0.0 and t_b > t_a and eq_ref > 0.0:
                    r_int = (hlp_apr_rec / 100.0) * ((t_b - t_a) / (8760.0 * 3_600_000.0))
                    hlp_pnl_rec += (eq_ref * w) * (r_int / (1.0 + r_int)) if is_closing else (eq_ref * w) * r_int
            reconstructed["hlp_savings_reserve"] = round(hlp_pnl_rec, 2)

    cta_st_rec = ap.get("cta_state") if isinstance(ap.get("cta_state"), dict) else None
    if isinstance(cta_st_rec, dict):
        cta_raw_pnl = _f(cta_st_rec.get("cum_pnl_usd"))
        cta_raw_cost = _f(cta_st_rec.get("cum_cost_usd"))
        cta_raw_yield = _f(cta_st_rec.get("cum_collateral_yield_usd"))
        if abs(cta_raw_pnl) > 1e-6 or abs(cta_raw_cost) > 1e-6 or abs(cta_raw_yield) > 1e-6:
            reconstructed["crisis_cta"] = round(cta_raw_pnl - cta_raw_cost + cta_raw_yield, 2)

    return reconstructed


def _reconstruct_legacy_null_weight_attribution(
    data_root: Path,
    ap: dict[str, Any],
    rebal_df: pd.DataFrame | None,
    *,
    target_gross_sleeve_usd: float,
) -> dict[str, float] | None:
    """Reconcile legacy states whose early rebalances lacked logged ``before_weights_json``.

    Avoids fabricating pre-schema per-sleeve PnL by extrapolating later weights backwards
    across unlogged rebalances. Instead:
    - Authoritative internal accumulators (Tier-0, HLP, CTA) keep exact ITD values.
    - External trading sleeves are reconstructed strictly over intervals with logged weights.
    - The exact unlogged pre-schema epoch residual is frozen once into
      ``legacy_pre_schema_sleeves`` so future accounting bugs are never masked.

    Returns ``None`` when no legacy null-weight rebalances precede logged-weight rebalances.
    """
    if rebal_df is None or rebal_df.empty or not math.isfinite(target_gross_sleeve_usd):
        return None
    rebal_recs: list[tuple[int, dict[str, Any]]] = []
    for rec in rebal_df.to_dict(orient="records"):
        rts = _row_ts_ms(rec)
        if rts > 0:
            rebal_recs.append((rts, rec))
    if not rebal_recs:
        return None
    rebal_recs.sort(key=lambda x: x[0])

    first_w_idx: int | None = None
    for idx, (_rts, rec) in enumerate(rebal_recs):
        if _parse_weight_json(rec.get("before_weights_json")):
            first_w_idx = idx
            break
    if first_w_idx is None or first_w_idx == 0:
        return None

    rec_logged = _reconstruct_historical_sleeve_pnl(
        data_root,
        ap,
        rebal_df,
        skip_pre_weight_extrapolation=True,
    )
    if not rec_logged:
        return None
    known_sum = sum(_f(v) for v in rec_logged.values())
    legacy_residual = round(float(target_gross_sleeve_usd) - known_sum, 2)
    out = {k: round(_f(v), 2) for k, v in rec_logged.items()}
    if abs(legacy_residual) >= 0.01:
        out[LEGACY_PRE_SCHEMA_SLEEVE_KEY] = legacy_residual
    return out


def build_autopilot_attribution_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    window: str = "itd",
    now_ms: int | None = None,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/autopilot/attribution`` payload."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=overview)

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
    residual_dust_sleeves: list[dict[str, Any]] = []
    if isinstance(ap, dict):
        for s in ap.get("sleeves") or []:
            if not isinstance(s, dict) or not s.get("name"):
                continue
            sname = str(s["name"])
            seen_row_sleeves.add(sname)
            tw = round(_f(s.get("target_weight_pct")), 2)
            aw = round(_f(s.get("actual_weight_pct")), 2)
            alloc_u = round(_f(s.get("allocation_usd")), 2)
            sleeve_rows.append(
                {
                    "sleeve": sname,
                    "strategy_id": canonical_strategy_id(sname),
                    "mode": strategy_mode(sname),
                    "label": str(s.get("label") or sname),
                    "target_weight_pct": tw,
                    "actual_weight_pct": aw,
                    "allocation_usd": alloc_u,
                    "pnl_itd_usd": sleeve_pnl_itd.get(sname, 0.0),
                }
            )
            if tw <= 0.0 and aw > 0.1 and alloc_u > 1.0:
                residual_dust_sleeves.append(
                    {
                        "sleeve": sname,
                        "strategy_id": canonical_strategy_id(sname),
                        "target_weight_pct": tw,
                        "actual_weight_pct": aw,
                        "allocation_usd": alloc_u,
                    }
                )
    for hist_sname, hist_pnl in sorted(sleeve_pnl_itd.items()):
        if hist_sname not in seen_row_sleeves and abs(hist_pnl) >= 0.01:
            seen_row_sleeves.add(hist_sname)
            hist_label = (
                LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                if hist_sname == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                else f"{hist_sname} (retired)"
            )
            sleeve_rows.append(
                {
                    "sleeve": hist_sname,
                    "strategy_id": canonical_strategy_id(hist_sname),
                    "mode": strategy_mode(hist_sname),
                    "label": hist_label,
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 0.0,
                    "allocation_usd": 0.0,
                    "pnl_itd_usd": round(hist_pnl, 2),
                }
            )

    rebalance_log: list[dict[str, Any]] = []
    rebalance_reasons: dict[str, int] = {}
    cum_rebal_cost = 0.0
    cum_rebal_cost_all = 0.0
    rebal_turnover_sum = 0.0
    cum_turnover_usd = _f((ap or {}).get("cum_turnover_usd"))
    eff_now_ms = int(now_ms) if (now_ms is not None and now_ms > 0) else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    ap_last_ts_24h = int(_f((ap or {}).get("last_tick_ms") or (ap or {}).get("observed_at_ms"))) if isinstance(ap, dict) else 0
    cutoff_24h_ms = (ap_last_ts_24h if ap_last_ts_24h > 0 else eff_now_ms) - 86_400_000
    target_jump_turn_24h_pct: float | None = None
    prior_rebal_deltas: list[tuple[int, dict[str, float]]] = []
    running_hlp_deposit_ms = 0
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        t0_col = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
        if t0_col:
            t0_ms = int(_f(ap_ticks_df.iloc[0].get(t0_col)))
            w0_hlp = _f(ap_ticks_df.iloc[0].get("w_hlp_savings_reserve")) if "w_hlp_savings_reserve" in ap_ticks_df.columns else 0.0
            if t0_ms > 0 and w0_hlp > 0.005:
                running_hlp_deposit_ms = t0_ms
    ap_hlp_dep_st = int(_f((ap or {}).get("hlp_last_deposit_ts_ms"))) if isinstance(ap, dict) else 0
    if running_hlp_deposit_ms <= 0 and ap_hlp_dep_st > 0:
        running_hlp_deposit_ms = ap_hlp_dep_st

    if rebal_df is not None and not rebal_df.empty:
        rebal_recs_sorted = sorted(rebal_df.to_dict(orient="records"), key=_row_ts_ms)
        for rec in rebal_recs_sorted:
            ts_ms = _row_ts_ms(rec)
            bw = rec.get("before_weights_json")
            aw = rec.get("after_weights_json")
            bw_obj = json.loads(bw) if isinstance(bw, str) and bw.startswith("{") else (bw if isinstance(bw, dict) else None)
            aw_obj = json.loads(aw) if isinstance(aw, str) and aw.startswith("{") else (aw if isinstance(aw, dict) else None)

            # Track chronological HLP lockup remaining hours and weight-delta reversals even across window boundaries
            eff_hlp_dep_ms = running_hlp_deposit_ms
            if ap_hlp_dep_st > 0 and ts_ms >= ap_hlp_dep_st:
                eff_hlp_dep_ms = max(eff_hlp_dep_ms, ap_hlp_dep_st)
            hlp_lockup_rem_h = _opt_f(rec.get("hlp_lockup_remaining_hours"))
            if hlp_lockup_rem_h is None:
                if eff_hlp_dep_ms > 0 and ts_ms >= eff_hlp_dep_ms:
                    rem_h = max(0.0, 96.0 - (ts_ms - eff_hlp_dep_ms) / 3_600_000.0)
                    bw_hlp = _f((bw_obj or {}).get("hlp_savings_reserve"))
                    hlp_lockup_rem_h = round(rem_h, 2) if (bw_hlp > 0.001 or rem_h > 0.0) else 0.0
                else:
                    hlp_lockup_rem_h = 0.0

            cur_deltas: dict[str, float] = {}
            if isinstance(bw_obj, dict) and isinstance(aw_obj, dict):
                for dk in set(bw_obj) | set(aw_obj):
                    cur_deltas[str(dk)] = _f(aw_obj.get(dk)) - _f(bw_obj.get(dk))
                if cur_deltas.get("hlp_savings_reserve", 0.0) > 0.005 and ts_ms > 0:
                    running_hlp_deposit_ms = ts_ms

            reverses_prev_6h = False
            if cur_deltas and ts_ms > 0:
                for prev_ts, prev_d in prior_rebal_deltas:
                    if 0 < (ts_ms - prev_ts) <= 6 * 3_600_000:
                        for dk, dv in cur_deltas.items():
                            pdv = prev_d.get(dk, 0.0)
                            if dv * pdv < 0.0 and abs(dv) >= 0.02 and abs(pdv) >= 0.02:
                                reverses_prev_6h = True
                                break
                    if reverses_prev_6h:
                        break
                prior_rebal_deltas.append((ts_ms, cur_deltas))

            cost_u_all = _f(rec.get("cost_usd"), _f(rec.get("rebalance_cost_usd")))
            cum_rebal_cost_all += cost_u_all

            # Compute 24h target-jump turnover BEFORE applying requested window cutoff so short windows never erase 24h churn telemetry
            opt_jump = _opt_f(rec.get("optimizer_target_jump_pct"))
            if ts_ms >= cutoff_24h_ms and opt_jump is not None:
                target_jump_turn_24h_pct = round((target_jump_turn_24h_pct or 0.0) + max(0.0, opt_jump), 2)

            if cutoff_ms > 0 and ts_ms > 0 and ts_ms < cutoff_ms:
                continue
            raw_r = _clean_str(rec.get("reason"), default="weight_drift")
            norm_r = normalize_rebalance_reason(raw_r)
            rebalance_reasons[norm_r] = rebalance_reasons.get(norm_r, 0) + 1
            cost_u = cost_u_all
            cum_rebal_cost += cost_u
            turn_u = _opt_f(rec.get("turnover_usd"))
            gross_eq_r = max(_f(rec.get("gross_equity_usd"), _f((ap or {}).get("gross_equity_usd"))), 1.0)
            if turn_u is None:
                turn_u = round((_f(rec.get("turnover_pct")) / 100.0) * gross_eq_r, 2)
            rebal_turnover_sum += max(0.0, turn_u)

            market_nav_drift = _opt_f(rec.get("market_nav_drift_pct"))
            if market_nav_drift is None:
                market_nav_drift = _opt_f(rec.get("nav_drift_pct"))

            exp_uplift_7d = _opt_f(rec.get("expected_7d_yield_uplift_usd"))
            exp_daily_uplift = _opt_f(rec.get("delta_expected_daily_net_carry_usd"))
            if exp_daily_uplift is None and exp_uplift_7d is not None:
                exp_daily_uplift = round(exp_uplift_7d / 7.0, 4)
            payback_days = _opt_f(rec.get("rebalance_payback_days_est"))
            if payback_days is None:
                if exp_uplift_7d is not None and exp_uplift_7d > 0.0:
                    payback_days = round((cost_u / exp_uplift_7d) * 7.0, 2)
                elif exp_daily_uplift is not None and exp_daily_uplift > 0.0:
                    payback_days = round(cost_u / exp_daily_uplift, 2)

            trig_raw = _clean_str(rec.get("trigger_reason"), default="")
            if trig_raw:
                trigger_reason = trig_raw
            else:
                rl = raw_r.lower()
                if "hard" in rl or "cap" in rl or "breach" in rl:
                    trigger_reason = "hard_limit_breach"
                elif "initial" in rl or "restart" in rl or "manual" in rl or "deploy" in rl:
                    trigger_reason = "manual_or_deploy_restart"
                elif "regime" in rl or (
                    opt_jump is not None
                    and opt_jump >= 5.0
                    and (market_nav_drift is None or opt_jump > market_nav_drift * 1.25)
                ):
                    trigger_reason = "regime_shift"
                else:
                    trigger_reason = "drift_band_breach"

            rebalance_log.append(
                {
                    "ts_ms": ts_ms,
                    "date": _clean_str(rec.get("observed_at_utc"), _fmt_utc(ts_ms), default=""),
                    "reason": norm_r,
                    "reason_raw": raw_r,
                    "trigger_reason": trigger_reason,
                    "before_weights": bw_obj,
                    "after_weights": aw_obj,
                    "turnover_usd": round(turn_u, 2),
                    "cost_usd": round(cost_u, 4),
                    "expected_daily_carry_uplift_usd": round(exp_daily_uplift, 4) if exp_daily_uplift is not None else None,
                    "estimated_rebalance_payback_days": round(payback_days, 2) if payback_days is not None else None,
                    "reverses_previous_rebalance_within_6h": reverses_prev_6h,
                    "hlp_lockup_remaining_hours": round(hlp_lockup_rem_h, 2) if hlp_lockup_rem_h is not None else 0.0,
                    **(
                        {"hlp_locked_weight_before": round(float(_opt_f(rec.get("hlp_locked_weight_before"))), 6)}
                        if _opt_f(rec.get("hlp_locked_weight_before")) is not None
                        else {}
                    ),
                    "counterfactual_no_rebal_delta_usd": round(cost_u, 4),
                    "drift_breakdown": {
                        "market_nav_drift_pct": market_nav_drift,
                        "optimizer_target_jump_pct": opt_jump,
                        "expected_7d_yield_uplift_usd": exp_uplift_7d,
                        "rebalance_cost_usd": round(cost_u, 4),
                        "rebalance_payback_days": payback_days,
                        "residual_dust_sleeves": [d["sleeve"] for d in residual_dust_sleeves],
                    },
                }
            )
    cum_turnover_usd = max(cum_turnover_usd, rebal_turnover_sum)

    if cutoff_ms <= 0 and isinstance(ap, dict) and isinstance(ap.get("rebalance_reasons"), dict):
        for rk, rv in ap["rebalance_reasons"].items():
            nr = normalize_rebalance_reason(str(rk))
            rebalance_reasons[nr] = max(rebalance_reasons.get(nr, 0), int(_f(rv)))

    # Pairwise sleeve return correlation matrix (Ledoit-Wolf shrunk for short windows) & max 24h sleeve NAV move (intraday, Day-1 ready)
    series_map: dict[str, pd.Series] = {}
    max_nav_move_24h_pct = 0.0
    for sname, folder in _STRATEGY_FOLDERS.items():
        ticks_f = data_root / folder / "ticks.parquet"
        intraday_move = _sleeve_intraday_nav_move_24h_pct(ticks_f)
        if intraday_move > max_nav_move_24h_pct:
            max_nav_move_24h_pct = intraday_move
        ser = _sleeve_daily_returns(ticks_f)
        if ser is not None:
            series_map[sname] = ser
            if len(ser) >= 1:
                max_nav_move_24h_pct = max(max_nav_move_24h_pct, abs(float(ser.iloc[-1])) * 100.0)
    corr_matrix: dict[str, dict[str, float]] = {}
    corr_shrinkage_delta: float | None = None
    if len(series_map) >= 2:
        from hl_quant.hl_autopilot import ledoit_wolf_shrink_corr

        aligned = pd.DataFrame(series_map).dropna(how="all")
        corr_matrix, corr_shrinkage_delta = ledoit_wolf_shrink_corr(aligned)

    master_net_pnl = 0.0
    cum_fees_usd = 0.0
    sc = 250_000.0
    master_eq = 0.0
    if isinstance(ap, dict):
        sc = _f(ap.get("starting_capital_usd"), 250_000.0)
        eq = _f(ap.get("net_equity_usd"), _f(ap.get("gross_equity_usd"), sc))
        master_eq = max(_f(ap.get("gross_equity_usd"), eq), 0.0)
        master_net_pnl = round(eq - sc, 2)
        cum_fees_usd = round(
            _f(ap.get("cum_mgmt_fee_usd")) + _f(ap.get("cum_perf_fee_usd")) + _f(ap.get("accrued_perf_fee_usd")),
            2,
        )

    ticks_rebal_cost = 0.0
    bootstrap_cost_usd = round(_f((ap or {}).get("bootstrap_cost_usd")), 2)
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        if "rebalance_cost_usd" in ap_ticks_df.columns:
            ticks_rebal_cost = float(ap_ticks_df["rebalance_cost_usd"].fillna(0.0).abs().sum())
        if bootstrap_cost_usd <= 0.0:
            bootstrap_cost_usd = _detect_day0_bootstrap_cost_usd(
                ap_ticks_df,
                rebal_df,
                starting_capital_usd=sc,
            )

    ap_cum_rebal = _f((ap or {}).get("cum_rebalance_cost_usd"))
    ongoing_rebal_itd = max(ap_cum_rebal, cum_rebal_cost_all, cum_rebal_cost, ticks_rebal_cost)
    if bootstrap_cost_usd > 0.0 and ap_cum_rebal <= cum_rebal_cost_all + bootstrap_cost_usd * 0.5:
        eff_rebal_cost = round(ongoing_rebal_itd + bootstrap_cost_usd, 2)
    else:
        eff_rebal_cost = round(
            max(
                ap_cum_rebal,
                max(cum_rebal_cost_all, cum_rebal_cost) + bootstrap_cost_usd,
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
                                "strategy_id": canonical_strategy_id(sname),
                                "mode": strategy_mode(sname),
                                "label": f"{sname} (retired)",
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Reconcile pre-v3 legacy states whose early rebalances lacked weight snapshots without
    # fabricating pre-upgrade external sleeve PnL by extrapolating later weights backward.
    if isinstance(ap, dict) and not ap.get("sleeve_pnl_backfill_v3") and abs(unattributed_pnl) > 0.50:
        target_gross_sleeve_v3 = round(master_net_pnl + eff_rebal_cost + cum_fees_usd, 2)
        rec_v3 = _reconstruct_legacy_null_weight_attribution(
            data_root,
            ap,
            rebal_df,
            target_gross_sleeve_usd=target_gross_sleeve_v3,
        )
        if rec_v3:
            rec_v3_sum = sum(_f(v) for v in rec_v3.values())
            rec_v3_unattr = round(master_net_pnl - (rec_v3_sum - eff_rebal_cost - cum_fees_usd), 2)
            if abs(rec_v3_unattr) < abs(unattributed_pnl):
                row_by_name = {r["sleeve"]: r for r in sleeve_rows}
                for row in sleeve_rows:
                    sname_r = str(row["sleeve"])
                    row["pnl_itd_usd"] = round(_f(rec_v3.get(sname_r), 0.0), 2)
                for sname_v3, rval_v3 in rec_v3.items():
                    if sname_v3 not in row_by_name and abs(rval_v3) >= 0.01:
                        lbl_v3 = (
                            LEGACY_PRE_SCHEMA_SLEEVE_LABEL
                            if sname_v3 == LEGACY_PRE_SCHEMA_SLEEVE_KEY
                            else f"{sname_v3} (retired)"
                        )
                        sleeve_rows.append(
                            {
                                "sleeve": sname_v3,
                                "strategy_id": canonical_strategy_id(sname_v3),
                                "mode": strategy_mode(sname_v3),
                                "label": lbl_v3,
                                "target_weight_pct": 0.0,
                                "actual_weight_pct": 0.0,
                                "allocation_usd": 0.0,
                                "pnl_itd_usd": round(rval_v3, 2),
                            }
                        )
                attributed_sleeve_sum = sum(_f(r.get("pnl_itd_usd")) for r in sleeve_rows)
                unattributed_pnl = round(master_net_pnl - (attributed_sleeve_sum - eff_rebal_cost - cum_fees_usd), 2)

    # Preserve unknown reconciliation causes unless explicitly evidenced by autopilot state
    ev_attr = (ap.get("unattributed_pnl_breakdown_usd") if isinstance(ap, dict) and isinstance(ap.get("unattributed_pnl_breakdown_usd"), dict) else {})
    sync_skew_usd = _opt_f(ev_attr.get("timestamp_sync_skew_usd"))
    cash_lag_usd = _opt_f(ev_attr.get("unallocated_cash_lag_usd"))
    fee_rounding_usd = _opt_f(ev_attr.get("fee_accrual_rounding_usd"))
    explained_sum = sum(v for v in (sync_skew_usd, cash_lag_usd, fee_rounding_usd) if v is not None)
    unexplained_residual_usd = round(unattributed_pnl - explained_sum, 2)

    # Full reconciliation waterfall & active weight constraints audit
    mgmt_fee_only = round(_f((ap or {}).get("cum_mgmt_fee_usd")), 2)
    perf_fee_total = round(
        _f((ap or {}).get("cum_perf_fee_usd")) + _f((ap or {}).get("accrued_perf_fee_usd")),
        2,
    )
    rt_ap = (ap or {}).get("risk_telemetry") if isinstance((ap or {}).get("risk_telemetry"), dict) else {}
    passive_mgmt_fee = _opt_f((ap or {}).get("cum_mgmt_fee_on_passive_reserves_usd"))
    if passive_mgmt_fee is None:
        fee_mult = _opt_f(rt_ap.get("mgmt_fee_base_mult"))
        if fee_mult is None or fee_mult >= 0.99:
            pass_share = max(0.0, min(1.0, (_f(rt_ap.get("tier0_reserve_pct")) + _f(rt_ap.get("hlp_reserve_pct"))) / 100.0))
            passive_mgmt_fee = round(mgmt_fee_only * pass_share, 2)
        else:
            passive_mgmt_fee = 0.0

    rounding_dust = round(_f(fee_rounding_usd), 2) if fee_rounding_usd is not None else (unattributed_pnl if abs(unattributed_pnl) <= 0.05 else 0.0)
    rem_unattr = round(unattributed_pnl - rounding_dust, 2)
    explicit_reset_skew = _opt_f(ev_attr.get("sleeve_epoch_reset_skew_usd"))
    explicit_ts_async = _opt_f(ev_attr.get("tick_timestamp_asynchronicity_usd"))
    if explicit_reset_skew is not None or explicit_ts_async is not None:
        reset_skew_usd = round(_f(explicit_reset_skew), 2)
        ts_async_usd = round(_f(explicit_ts_async, rem_unattr - reset_skew_usd), 2)
    elif abs(rem_unattr) < 0.01:
        reset_skew_usd = 0.0
        ts_async_usd = 0.0
    else:
        # Diagnose epoch-reset skew vs tick-timestamp asynchronicity empirically from tick boundaries
        ap_first_ms = 0
        ap_last_ms = int(_f((ap or {}).get("last_tick_ms")))
        if ap_ticks_df is not None and not ap_ticks_df.empty:
            t_col_ap = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
            if t_col_ap:
                ap_first_ms = int(_f(ap_ticks_df[t_col_ap].min()))
                if ap_last_ms <= 0:
                    ap_last_ms = int(_f(ap_ticks_df[t_col_ap].max()))
        has_epoch_reset = False
        has_ts_async = False
        for s_r in sleeve_rows:
            sn = str(s_r.get("sleeve") or "")
            if sn not in _STRATEGY_FOLDERS:
                continue
            s_st_c = (overview or {}).get(sn) if isinstance((overview or {}).get(sn), dict) else _read_json(data_root / _STRATEGY_FOLDERS[sn] / "state.json")
            if isinstance(s_st_c, dict):
                s_last = int(_f(s_st_c.get("last_tick_ms")))
                if ap_last_ms > 0 and s_last > 0 and abs(ap_last_ms - s_last) > 60_000:
                    has_ts_async = True
            sdf_c = _read_parquet_cached(data_root / _STRATEGY_FOLDERS[sn] / "ticks.parquet")
            if sdf_c is not None and not sdf_c.empty and ap_first_ms > 0:
                tc_s = next((c for c in ("tick_ms", "ts_ms") if c in sdf_c.columns), None)
                if tc_s and int(_f(sdf_c[tc_s].min())) > ap_first_ms + 3_600_000:
                    has_epoch_reset = True
        if has_epoch_reset and has_ts_async:
            reset_skew_usd = round(rem_unattr * 0.75, 2)
            ts_async_usd = round(rem_unattr - reset_skew_usd, 2)
        elif has_epoch_reset:
            reset_skew_usd = rem_unattr
            ts_async_usd = 0.0
        else:
            reset_skew_usd = 0.0
            ts_async_usd = rem_unattr

    reconciliation = {
        "sum_sleeve_pnl_usd": round(attributed_sleeve_sum, 2),
        "rebalance_costs_usd": round(-abs(eff_rebal_cost), 2) if eff_rebal_cost > 0 else 0.0,
        "mgmt_fee_usd": round(-abs(mgmt_fee_only), 2) if mgmt_fee_only > 0 else 0.0,
        "mgmt_fee_on_passive_reserves_usd": round(-abs(passive_mgmt_fee), 2) if passive_mgmt_fee > 0 else 0.0,
        "perf_fee_usd": round(-abs(perf_fee_total), 2) if perf_fee_total > 0 else 0.0,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_causes": {
            "sleeve_epoch_reset_skew_usd": reset_skew_usd,
            "tick_timestamp_asynchronicity_usd": ts_async_usd,
            "rounding_dust_usd": rounding_dust,
        },
    }

    weight_constraints_active: list[dict[str, Any]] = []
    raw_wc = (ap or {}).get("weight_constraints_active") if isinstance(ap, dict) else None
    if isinstance(raw_wc, list) and raw_wc:
        weight_constraints_active = [dict(x) for x in raw_wc if isinstance(x, dict)]
    else:
        deficits_s = [
            (
                str(r["sleeve"]),
                (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) / 100.0,
            )
            for r in sleeve_rows
            if (_f(r.get("target_weight_pct")) - _f(r.get("actual_weight_pct"))) > 0.2
        ]
        deficits_s.sort(key=lambda kv: -kv[1])
        top_dest = deficits_s[0][0] if deficits_s else None
        hlp_locked_flag = bool(rt_ap.get("hlp_lockup_active"))
        skip_rsn = str(rt_ap.get("rebalance_skip_reason") or "").strip()
        for r in sleeve_rows:
            sn = str(r.get("sleeve") or "")
            tw_f = round(_f(r.get("target_weight_pct")) / 100.0, 4)
            aw_f = round(_f(r.get("actual_weight_pct")) / 100.0, 4)
            if aw_f - tw_f > 0.002:
                if sn == "hlp_savings_reserve" and hlp_locked_flag:
                    cl_rsn = "hlp_96h_lockup_active"
                elif skip_rsn:
                    cl_rsn = skip_rsn
                elif tw_f <= 1e-6 and aw_f > 0.002:
                    cl_rsn = "max_single_step_unwind_70pct"
                else:
                    cl_rsn = "deadband_or_step_constraint"
                weight_constraints_active.append(
                    {
                        "sleeve": sn,
                        "target_weight": tw_f,
                        "actual_weight": aw_f,
                        "clamp_reason": cl_rsn,
                        "blocked_destination_sleeve": top_dest if top_dest != sn else None,
                    }
                )

    # Netting diagnostics from hl_autopilot/netting_snapshot.json
    net_snap = _read_json(data_root / "hl_autopilot" / "netting_snapshot.json") or {}
    sum_abs_deltas = _f(net_snap.get("gross_order_notional_usd"))
    netted_offset_two_way = _f(net_snap.get("netted_offset_usd"))
    matched_internal = _f(net_snap.get("matched_internal_volume_usd"), round(0.5 * netted_offset_two_way, 2))
    net_deltas = round(max(0.0, sum_abs_deltas - netted_offset_two_way), 2)
    net_eff_pct = _f(net_snap.get("netting_efficiency_pct"))
    why_zero = None
    if matched_internal <= 0.0:
        why_zero = (
            "sleeves_execute_in_isolated_paper_ledgers"
            if sum_abs_deltas > 0.0
            else "no_overlapping_coin_exposures_across_sleeves"
        )

    # Lookthrough idle cash breakdown by sleeve (scaled to master's actual allocation, using unified _compute_sleeve_locked_usd)
    idle_by_sleeve: dict[str, float] = {}
    alloc_map = _autopilot_allocation_map(ap)
    seen_idle_sleeves: set[str] = set()
    idle_candidates: list[tuple[str, float]] = []
    for s_row in sleeve_rows:
        sn = str(s_row.get("sleeve") or "")
        if not sn:
            continue
        seen_idle_sleeves.add(sn)
        idle_candidates.append((sn, max(0.0, _f(s_row.get("allocation_usd"), _f(alloc_map.get(sn))))))
    for sn, alloc_val in alloc_map.items():
        if sn not in seen_idle_sleeves:
            idle_candidates.append((sn, max(0.0, _f(alloc_val))))

    for sname, alloc_u in idle_candidates:
        if alloc_u <= 0.0:
            continue
        if sname == "crisis_cta":
            _, cta_unswept = _cta_idle_cash_and_swept_tier0(ap, alloc_u)
            if cta_unswept > 0.01:
                idle_by_sleeve["crisis_cta"] = round(cta_unswept, 2)
            continue
        if sname not in _STRATEGY_FOLDERS:
            continue
        folder = _STRATEGY_FOLDERS[sname]
        s_doc = (overview or {}).get(sname) if isinstance((overview or {}).get(sname), dict) else _read_json(data_root / folder / "state.json")
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_locked = _compute_sleeve_locked_usd(sname, s_doc)
            cash_info = extract_sleeve_cash_and_sweep(s_doc, eq=s_eq, locked=s_locked, tier0_apr=tier0_apr)
            unallocated_in_sleeve = float(cash_info["uninvested_cash_usd"])
            scaled_idle = round(alloc_u * min(1.0, unallocated_in_sleeve / s_eq), 2)
            if scaled_idle > 0.0:
                idle_by_sleeve[sname] = scaled_idle
    total_idle_usd = round(sum(idle_by_sleeve.values()), 2)
    lt_idle_pct = round((total_idle_usd / master_eq) * 100.0, 2) if master_eq > 0.0 else _f(lookthrough.get("lookthrough_idle_cash_pct"))
    if isinstance(lookthrough, dict) and isinstance(ap, dict) and master_eq > 0.0:
        lookthrough["lookthrough_idle_cash_pct"] = lt_idle_pct
    foregone_daily = round(total_idle_usd * (tier0_apr / 100.0) / 365.0, 4)

    # Windowed P&L, turnover & rebalance cost (preserving ITD totals for backward compatibility)
    if cutoff_ms <= 0:
        window_pnl_usd = master_net_pnl
        window_turnover_usd = round(cum_turnover_usd, 2)
        window_rebalance_cost_usd = eff_rebal_cost
    else:
        window_turnover_usd = round(rebal_turnover_sum, 2)
        window_rebalance_cost_usd = round(cum_rebal_cost, 2)
        window_pnl_usd = 0.0
        if ap_ticks_df is not None and not ap_ticks_df.empty:
            t_col_w = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
            eq_col_w = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in ap_ticks_df.columns), None)
            if t_col_w and eq_col_w:
                wdf = ap_ticks_df[[t_col_w, eq_col_w]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(t_col_w)
                if not wdf.empty:
                    in_w = wdf[wdf[t_col_w] >= float(cutoff_ms)]
                    pre_w = wdf[wdf[t_col_w] < float(cutoff_ms)]
                    if not in_w.empty:
                        start_eq_w = float(pre_w[eq_col_w].iloc[-1]) if not pre_w.empty else float(in_w[eq_col_w].iloc[0])
                        end_eq_w = float(in_w[eq_col_w].iloc[-1])
                        window_pnl_usd = round(end_eq_w - start_eq_w, 2)
        if ap_ticks_df is not None and not ap_ticks_df.empty and "rebalance_cost_usd" in ap_ticks_df.columns:
            t_col_rc = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
            if t_col_rc:
                in_rc = ap_ticks_df[ap_ticks_df[t_col_rc].astype(float) >= float(cutoff_ms)]
                if not in_rc.empty:
                    ticks_win_rc = float(in_rc["rebalance_cost_usd"].fillna(0.0).abs().sum())
                    window_rebalance_cost_usd = round(max(window_rebalance_cost_usd, ticks_win_rc), 2)

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "master_net_pnl_itd_usd": master_net_pnl,
        "window_pnl_usd": window_pnl_usd,
        "window_turnover_usd": window_turnover_usd,
        "window_rebalance_cost_usd": window_rebalance_cost_usd,
        "cum_rebalance_cost_usd": eff_rebal_cost,
        "bootstrap_cost_usd": bootstrap_cost_usd,
        "ongoing_rebalance_cost_usd": round(max(0.0, eff_rebal_cost - bootstrap_cost_usd), 2),
        "cum_fees_usd": cum_fees_usd,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_pnl_breakdown_usd": {
            "timestamp_sync_skew_usd": sync_skew_usd,
            "unallocated_cash_lag_usd": cash_lag_usd,
            "fee_accrual_rounding_usd": fee_rounding_usd,
            "unexplained_residual_usd": unexplained_residual_usd,
        },
        "reconciliation": reconciliation,
        "weight_constraints_active": weight_constraints_active,
        "cum_turnover_usd": round(cum_turnover_usd, 2),
        "target_jump_turnover_24h_pct": round(target_jump_turn_24h_pct, 2) if target_jump_turn_24h_pct is not None else None,
        "max_sleeve_nav_move_24h_pct": round(max_nav_move_24h_pct, 4),
        "rebalance_reasons": rebalance_reasons,
        "residual_dust_sleeves": residual_dust_sleeves,
        "sleeves": sleeve_rows,
        "rebalances": rebalance_log[-100:],
        "netting_diagnostics": {
            "sum_abs_sleeve_deltas_usd": round(sum_abs_deltas, 2),
            "net_portfolio_deltas_usd": net_deltas,
            "matched_internal_volume_usd": round(matched_internal, 2),
            "netting_efficiency_pct": round(net_eff_pct, 2),
            "pretrade_netting_efficiency_pct": round(_f(net_snap.get("pretrade_netting_efficiency_pct")), 2),
            "pretrade_estimated_fee_savings_usd": round(_f(net_snap.get("pretrade_estimated_fee_savings_usd")), 4),
            "standing_freed_margin_usd": round(_f(net_snap.get("standing_freed_margin_usd")), 2),
            "standing_margin_recycle_apr_pct": round(_f(net_snap.get("standing_margin_recycle_apr_pct")), 4),
            "why_zero_reason": why_zero,
        },
        "lookthrough": lookthrough,
        "lookthrough_idle_cash": {
            "total_idle_cash_usd": total_idle_usd,
            "total_idle_cash_pct": lt_idle_pct,
            "by_sleeve_usd": idle_by_sleeve,
            "benchmark_tier0_apr_pct": tier0_apr,
            "foregone_tier0_yield_usd_per_day": foregone_daily,
        },
        "correlation_matrix": corr_matrix,
        "correlation_shrinkage_delta": corr_shrinkage_delta,
    }


def _compute_venue_margin_headroom(data_root: Path, overview: dict[str, Any] | None) -> dict[str, float]:
    ov = overview or {}
    headroom: dict[str, float] = {}
    venue_locked: dict[str, float] = {}
    venue_equity: dict[str, float] = {}

    ap_raw = ov.get("autopilot") if isinstance(ov.get("autopilot"), dict) else _read_json(data_root / "hl_autopilot" / "state.json")
    ap = (
        normalize_autopilot_state(ap_raw, ticks_path=data_root / "hl_autopilot" / "ticks.parquet")
        if isinstance(ap_raw, dict)
        else None
    )
    alloc_map = _autopilot_allocation_map(ap)
    has_autopilot = bool(alloc_map)

    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov.get(strat) if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if not isinstance(st, dict):
            continue
        eq = max(_f(st.get("equity_usd")), 0.0)
        if eq <= 0.0:
            continue
        if has_autopilot:
            alloc_u = alloc_map.get(strat, 0.0)
            if alloc_u <= 0.0:
                continue
            scale = alloc_u / eq
            eff_eq = alloc_u
        else:
            scale = 1.0
            eff_eq = eq

        positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
        if strat in {"cross_dex_paper", "cex_dex_paper"}:
            hl_l = 0.0
            ext_locked: dict[str, float] = {}
            seen_ext: list[str] = []
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                v = str(p.get("cex_venue") or p.get("other_dex") or "").strip().lower()
                leg_m = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd")))) * 0.5 * scale
                hl_l += leg_m
                if v:
                    ext_locked[v] = ext_locked.get(v, 0.0) + leg_m
                    if v not in seen_ext:
                        seen_ext.append(v)
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + hl_l
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + (eff_eq * 0.5)
            ext_eq_pool = eff_eq * 0.5
            for v, v_l in ext_locked.items():
                venue_locked[v] = venue_locked.get(v, 0.0) + v_l
            if seen_ext:
                ext_eq_alloc = _allocate_external_venue_equity(strat, st, seen_ext, ext_eq_pool)
                for v, v_eq in ext_eq_alloc.items():
                    venue_equity[v] = venue_equity.get(v, 0.0) + v_eq
        elif strat == "hip3_paper":
            hip3_v_locked: dict[str, float] = {}
            seen_hip3_ext: list[str] = []
            hl_legs = 0
            ext_legs = 0
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                pm = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd")))) * scale
                v1, v2 = _extract_hip3_leg_venues(p)
                hip3_v_locked[v1] = hip3_v_locked.get(v1, 0.0) + pm * 0.5
                hip3_v_locked[v2] = hip3_v_locked.get(v2, 0.0) + pm * 0.5
                for vv in (v1, v2):
                    if vv == "hyperliquid":
                        hl_legs += 1
                    else:
                        ext_legs += 1
                        if vv not in seen_hip3_ext:
                            seen_hip3_ext.append(vv)
            if not seen_hip3_ext:
                locked_h = sum(hip3_v_locked.values())
                if locked_h <= 0.0:
                    locked_h = _compute_sleeve_locked_usd(strat, st) * scale
                venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + locked_h
                venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + eff_eq
            else:
                for vv, vl in hip3_v_locked.items():
                    venue_locked[vv] = venue_locked.get(vv, 0.0) + vl
                tot_legs = hl_legs + ext_legs
                hl_share = (hl_legs / tot_legs) if tot_legs > 0 else 0.5
                venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + (eff_eq * hl_share)
                ext_eq_alloc = _allocate_external_venue_equity(strat, st, seen_hip3_ext, eff_eq * (1.0 - hl_share))
                for vv, v_eq in ext_eq_alloc.items():
                    venue_equity[vv] = venue_equity.get(vv, 0.0) + v_eq
        else:
            locked = _compute_sleeve_locked_usd(strat, st) * scale
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + locked
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + eff_eq

    if has_autopilot and isinstance(ap, dict):
        cta_alloc = alloc_map.get("crisis_cta", 0.0)
        if cta_alloc > 0.0:
            cta_st = ap.get("cta_state") if isinstance(ap.get("cta_state"), dict) else {}
            cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
            cta_gross = sum(abs(_f(w)) for w in cta_w.values()) if cta_w else max(0.0, _f(cta_st.get("gross_leverage")))
            cta_locked = min(cta_alloc, cta_alloc * min(1.0, cta_gross))
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + cta_locked
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + cta_alloc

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
    alloc_map = _autopilot_allocation_map(ap_norm if isinstance(ap_norm, dict) else None)
    has_autopilot = bool(alloc_map)

    headroom = _compute_venue_margin_headroom(data_root, ov)
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap_norm, overview=ov, analytics=analytics)
    net_btc_beta = _f(lookthrough.get("net_btc_beta"))
    if abs(net_btc_beta) <= 1e-9:
        # Fallback to ex-ante BTC beta / net BTC exposure from sleeve states + crisis_cta when OLS beta is 0 or absent
        ex_ante_beta_sum = 0.0
        if has_autopilot and master_eq > 0.0:
            for sname, alloc_u in alloc_map.items():
                if alloc_u <= 0.0 or sname not in _STRATEGY_FOLDERS:
                    continue
                s_doc = ov.get(sname) if isinstance(ov.get(sname), dict) else _read_json(data_root / _STRATEGY_FOLDERS[sname] / "state.json")
                b_ex = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
                if b_ex is not None:
                    ex_ante_beta_sum += (alloc_u / master_eq) * b_ex
        elif master_eq > 0.0:
            for sname, folder in _STRATEGY_FOLDERS.items():
                s_doc = ov.get(sname) if isinstance(ov.get(sname), dict) else _read_json(data_root / folder / "state.json")
                if not isinstance(s_doc, dict):
                    continue
                s_eq = _f(s_doc.get("equity_usd"))
                b_ex = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
                if b_ex is not None and s_eq > 0.0:
                    ex_ante_beta_sum += (s_eq / master_eq) * b_ex
        cta_alloc_fb = alloc_map.get("crisis_cta", _f(((ap_norm or {}).get("sleeve_allocations_usd") or {}).get("crisis_cta")))
        cta_btc_usd_fb = _extract_cta_net_btc_usd(ap_norm if isinstance(ap_norm, dict) else None, cta_alloc_fb)
        if abs(cta_btc_usd_fb) > 1e-6 and master_eq > 0.0:
            ex_ante_beta_sum += cta_btc_usd_fb / master_eq
        if abs(ex_ante_beta_sum) > 1e-9:
            net_btc_beta = round(ex_ante_beta_sum, 4)
            if isinstance(lookthrough, dict):
                lookthrough["net_btc_beta"] = net_btc_beta

    hlp_pct = _f(lookthrough.get("lookthrough_hlp_pct")) / 100.0
    tier0_pct = _f(lookthrough.get("lookthrough_tier0_pct")) / 100.0
    hyperevm_pct = _f(lookthrough.get("lookthrough_hyperevm_pct")) / 100.0
    hlp_usd = master_eq * hlp_pct
    tier0_usd = master_eq * tier0_pct
    hyperevm_usd = master_eq * hyperevm_pct

    # Directional crypto-alt exposure from CTA non-BTC crypto weights (exclude TradFi / FX / Commodities / Metals / Equities)
    cta_w = ((ap_norm or {}).get("cta_state") or {}).get("weights") if isinstance((ap_norm or {}).get("cta_state"), dict) else {}
    cta_alloc = alloc_map.get("crisis_cta", _f(((ap_norm or {}).get("sleeve_allocations_usd") or {}).get("crisis_cta")))
    alt_net_usd = sum(
        _f(w) * cta_alloc
        for c, w in (cta_w or {}).items()
        if str(c).strip().upper() != "BTC" and not _is_non_crypto_symbol(str(c))
    )

    # Actual Autopilot-scaled open carry notional across carry sleeves (replaces hardcoded 25% * master_eq)
    carry_notional_usd = 0.0
    for c_strat in _CARRY_STRESS_SLEEVES:
        folder = _STRATEGY_FOLDERS.get(c_strat)
        if not folder:
            continue
        s_doc = ov.get(c_strat) if isinstance(ov.get(c_strat), dict) else _read_json(data_root / folder / "state.json")
        if not isinstance(s_doc, dict):
            continue
        s_eq = _f(s_doc.get("equity_usd"))
        if has_autopilot:
            alloc_u = alloc_map.get(c_strat, 0.0)
            if alloc_u <= 0.0 or s_eq <= 0.0:
                continue
            c_scale = alloc_u / s_eq
        else:
            c_scale = 1.0
        pos_map = s_doc.get("positions") if isinstance(s_doc.get("positions"), dict) else {}
        sleeve_ntl = 0.0
        for p in pos_map.values():
            if not isinstance(p, dict):
                continue
            ntl = max(
                0.0,
                _f(
                    p.get("leg_notional_usd")
                    or p.get("hl_notional_usd")
                    or p.get("perp_notional_usd")
                    or p.get("spot_notional_usd")
                    or p.get("notional_usd")
                ),
            )
            sleeve_ntl += ntl
        carry_notional_usd += sleeve_ntl * c_scale

    # Autopilot-scaled gross notional across XSec & Stat-Arb dispersion-sensitive sleeves
    xsec_statarb_gross_notional_usd = 0.0
    xsec_statarb_alloc_usd = 0.0
    for d_strat in _DISPERSION_STRESS_SLEEVES:
        folder = _STRATEGY_FOLDERS.get(d_strat)
        if not folder:
            continue
        s_doc = ov.get(d_strat) if isinstance(ov.get(d_strat), dict) else _read_json(data_root / folder / "state.json")
        if has_autopilot:
            alloc_u = alloc_map.get(d_strat, 0.0)
            if alloc_u <= 0.0:
                continue
            xsec_statarb_alloc_usd += alloc_u
            if not isinstance(s_doc, dict):
                continue
            s_eq = _f(s_doc.get("equity_usd"))
            if s_eq <= 0.0:
                continue
            d_scale = alloc_u / s_eq
        else:
            if not isinstance(s_doc, dict):
                continue
            s_eq = _f(s_doc.get("equity_usd"))
            if s_eq > 0.0:
                xsec_statarb_alloc_usd += s_eq
            d_scale = 1.0
        pos_map = s_doc.get("positions") if isinstance(s_doc.get("positions"), dict) else {}
        sleeve_gross = 0.0
        for p in pos_map.values():
            if not isinstance(p, dict):
                continue
            if d_strat == "stat_arb_paper":
                long_n = abs(_f(p.get("long_notional_usd")))
                short_n = abs(_f(p.get("short_notional_usd")))
                if long_n > 0.0 or short_n > 0.0:
                    sleeve_gross += long_n + short_n
                else:
                    leg_n = abs(_f(p.get("leg_notional_usd")))
                    if leg_n > 0.0:
                        sleeve_gross += 2.0 * leg_n
                    else:
                        sleeve_gross += abs(_f(p.get("gross_notional_usd") or p.get("notional_usd")))
            elif d_strat == "listing_short_paper":
                coin_n = abs(_f(p.get("notional_usd")))
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_n = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                sleeve_gross += coin_n + btc_n
            else:
                sleeve_gross += abs(_f(p.get("signed_notional_usd") or p.get("notional_usd")))
        if sleeve_gross <= 0.0:
            sleeve_gross = max(0.0, _f(s_doc.get("gross_notional_usd")))
        xsec_statarb_gross_notional_usd += sleeve_gross * d_scale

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
            "notes": "CTA crypto-alt exposure (excluding TradFi/FX/commodities/equities) + HLP tail inventory shock",
        },
        {
            "scenario": "funding_inversion_neg50",
            "label": "Funding Inversion (-50% APR for 7d)",
            "portfolio_pnl_usd": round(-carry_notional_usd * (0.50 * (7.0 / 365.0)), 2),
            "carry_notional_usd": round(carry_notional_usd, 2),
            "notes": "7-day negative carry bleed on Autopilot-scaled open carry notional before persistence exits flatten inverted pairs",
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
            "portfolio_pnl_usd": round(-(tier0_usd + hyperevm_usd) * 0.01, 2),
            "notes": "1% haircut on Tier-0 lending + HyperEVM yield stack stablecoin reserves",
        },
    ]
    if xsec_statarb_gross_notional_usd > 0.0 or xsec_statarb_alloc_usd > 0.0:
        scenarios.append(
            {
                "scenario": "xsec_statarb_dispersion_shock",
                "label": "XSec & Stat-Arb Dispersion Shock (-5% Gross)",
                "portfolio_pnl_usd": round(-xsec_statarb_gross_notional_usd * 0.05, 2),
                "dispersion_gross_notional_usd": round(xsec_statarb_gross_notional_usd, 2),
                "notes": "Simultaneous idiosyncratic dispersion / correlation breakdown hurting XSec & Stat-Arb long/short legs (-5% of Autopilot-scaled gross notional)",
            }
        )
    for sc in scenarios:
        sc["portfolio_pnl_pct"] = round((sc["portfolio_pnl_usd"] / master_eq) * 100.0, 2) if master_eq > 0 else 0.0

    return {
        "master_equity_usd": round(master_eq, 2),
        "venue_margin_headroom_pct": headroom,
        "lookthrough": lookthrough,
        "scenarios": scenarios,
    }


def compute_execution_funnel_and_te(
    data_root: Path,
    overview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute execution order funnel, ACK/fill latencies, and tracking-error decomposition.

    Falls back to ``hl_order_ledger/summary.json`` tagged ``venue="hl_shadow_ledger"``
    whenever live/testnet order logs are absent or contain zero orders so execution
    telemetry panels never render empty/NO DATA.
    """
    ov = overview or {}
    exec_orders: dict[str, dict[str, int]] = {}
    fill_latencies_ms: dict[str, list[float]] = {}
    ack_latencies_ms: dict[str, list[float]] = {}
    ack_p95_override: dict[str, float] = {}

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
            te_components.setdefault("missed_fills", 0.0)

    # 3. M7 fallback: read shadow/low-latency order ledger summary when live/testnet order logs are empty
    has_testnet_orders = any(
        int(v) > 0
        for st_map in exec_orders.values()
        if isinstance(st_map, dict)
        for v in st_map.values()
    )
    if not has_testnet_orders:
        ledger_sum = (
            ov.get("order_ledger_summary")
            if isinstance(ov.get("order_ledger_summary"), dict)
            else _read_json(data_root / "hl_order_ledger" / "summary.json")
        )
        if isinstance(ledger_sum, dict) and ledger_sum:
            st_counts = (
                ledger_sum.get("order_status_counts")
                if isinstance(ledger_sum.get("order_status_counts"), dict)
                else (
                    ledger_sum.get("status_counts")
                    if isinstance(ledger_sum.get("status_counts"), dict)
                    else {}
                )
            )
            st_upper = {str(k).strip().upper(): max(0, int(_f(v))) for k, v in st_counts.items()}

            s_sub = _first_opt_f(
                ledger_sum.get("alo_submitted_count"),
                ledger_sum.get("orders_submitted"),
                ledger_sum.get("submitted_count"),
                ledger_sum.get("submitted"),
            )
            s_rej = _first_opt_f(
                ledger_sum.get("alo_rejected_count"),
                ledger_sum.get("orders_rejected"),
                ledger_sum.get("rejected_count"),
                ledger_sum.get("alo_rejected_cross"),
            )
            s_can = _first_opt_f(
                ledger_sum.get("alo_cancelled_count"),
                ledger_sum.get("alo_canceled_count"),
                ledger_sum.get("orders_cancelled"),
                ledger_sum.get("cancelled_count"),
                ledger_sum.get("canceled_stale"),
            )
            s_fil = _first_opt_f(
                ledger_sum.get("filled_count"),
                ledger_sum.get("orders_filled"),
                ledger_sum.get("filled_full"),
            )
            if s_sub is None:
                s_sub = float(
                    st_upper.get("SUBMITTED", 0)
                    + st_upper.get("ACKED", 0)
                    + st_upper.get("OPEN", 0)
                    + st_upper.get("NEW", 0)
                    + st_upper.get("FILLED", 0)
                    + st_upper.get("PARTIAL_FILL", 0)
                    + st_upper.get("CANCELLED", 0)
                    + st_upper.get("CANCELED", 0)
                )
                if s_sub <= 0.0 and _opt_f(ledger_sum.get("total_events")) is not None:
                    s_sub = max(0.0, _f(ledger_sum.get("total_events")))
            if s_rej is None:
                s_rej = float(st_upper.get("REJECTED", 0) + st_upper.get("ALO_REJECTED", 0))
            if s_can is None:
                s_can = float(st_upper.get("CANCELLED", 0) + st_upper.get("CANCELED", 0))
            if s_fil is None:
                s_fil = float(st_upper.get("FILLED", 0) + st_upper.get("PARTIAL_FILL", 0))

            exec_orders["hl_shadow_ledger"] = {
                "submitted": max(0, int(s_sub or 0)),
                "alo_rejected_cross": max(0, int(s_rej or 0)),
                "canceled_stale": max(0, int(s_can or 0)),
                "filled_full": max(0, int(s_fil or 0)),
            }

            raw_ack_list = ledger_sum.get("signal_to_ack_latencies_ms")
            if isinstance(raw_ack_list, list):
                valid_lats = [_f(x, -1.0) for x in raw_ack_list if _opt_f(x) is not None and _f(x, -1.0) >= 0.0]
                if valid_lats:
                    ack_latencies_ms["hl_shadow_ledger"] = valid_lats
            if "hl_shadow_ledger" not in ack_latencies_ms:
                s2a = ledger_sum.get("signal_to_ack_ms")
                p95_val = (
                    _first_opt_f(
                        s2a.get("p95") if isinstance(s2a, dict) else s2a,
                        s2a.get("p50") if isinstance(s2a, dict) else None,
                        s2a.get("latest") if isinstance(s2a, dict) else None,
                        ledger_sum.get("ack_latency_p95_ms"),
                    )
                )
                if p95_val is not None and p95_val >= 0.0:
                    ack_p95_override["hl_shadow_ledger"] = round(p95_val, 2)

            if "missed_fills" not in te_components:
                led_te = ledger_sum.get("tracking_error_components_bps")
                mf_val = _first_opt_f(
                    led_te.get("missed_fills") if isinstance(led_te, dict) else None,
                    ledger_sum.get("missed_fills_bps"),
                )
                te_components["missed_fills"] = round(mf_val, 3) if mf_val is not None else 0.0

    ack_p95_out = {
        v: round(float(pd.Series(vals).quantile(0.95)), 2) for v, vals in ack_latencies_ms.items() if vals
    }
    for v, p95_v in ack_p95_override.items():
        ack_p95_out.setdefault(v, p95_v)

    return {
        "exec_orders_total": exec_orders,
        "fill_latencies_ms": fill_latencies_ms,
        "ack_latency_p95_ms": ack_p95_out,
        "tracking_error_components_bps": te_components,
    }


_compute_execution_funnel_and_te = compute_execution_funnel_and_te


def compute_position_excess_roe_vs_tier0(
    pos: dict[str, Any],
    *,
    tier0_apr_pct: float,
    ewma_min_hold_hours: float = 6.0,
) -> dict[str, float] | None:
    """Canonical locked-capital excess ROE vs Tier-0 for a single open carry position.

    Shared by Doctor ``INV-04``, ``build_metrics_diagnostics_bundle``, and Prometheus
    ``/metrics`` so carry-vs-Tier0 gauges and invariant checks use identical EWMA
    horizon logic (``prefer_ewma=(hours_held >= ewma_min_hold_hours)``) and Boros
    margin fields (``collateral_posted_usd``, ``boros_margin_usd``).
    Returns ``None`` when notional is non-positive.
    """
    if not isinstance(pos, dict):
        return None
    ntl = max(
        0.0,
        _f(
            pos.get("notional_usd")
            or pos.get("leg_notional_usd")
            or pos.get("perp_notional_usd")
            or pos.get("spot_notional_usd")
        ),
    )
    if ntl <= 0.0:
        return None
    pos_hours_held = max(0.0, _f(pos.get("hours_held"), 0.0))
    nom_apr = extract_position_nominal_apr(pos, prefer_ewma=(pos_hours_held >= float(ewma_min_hold_hours)))
    spot_l = max(0.0, _f(pos.get("spot_notional_usd")))
    marg_l = max(
        0.0,
        _f(
            pos.get("margin_locked_usd"),
            _f(
                pos.get("perp_margin_usd"),
                _f(pos.get("collateral_posted_usd"), _f(pos.get("boros_margin_usd"))),
            ),
        ),
    )
    return compute_capital_efficiency(
        notional_usd=ntl,
        locked_spot_usd=spot_l,
        locked_margin_usd=marg_l,
        nominal_apr_pct=nom_apr,
        benchmark_tier0_apr_pct=tier0_apr_pct,
    )


def iter_open_positions_excess_roe(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    tier0_apr_pct: float | None = None,
    sleeves: tuple[str, ...] = CARRY_EXCESS_ROE_SLEEVES,
    ewma_min_hold_hours: float = 6.0,
) -> list[dict[str, Any]]:
    """Compute canonical excess ROE vs Tier-0 for every open carry position (including Boros)."""
    ov = overview or {}
    eff_tier0 = float(tier0_apr_pct) if tier0_apr_pct is not None else resolve_tier0_benchmark_apr(data_root, overview=ov)
    rows: list[dict[str, Any]] = []
    for raw_sid in sleeves:
        sid = canonical_strategy_id(raw_sid) or str(raw_sid)
        folder = _STRATEGY_FOLDERS.get(sid)
        st_p = (
            ov.get(sid)
            if isinstance(ov.get(sid), dict)
            else (_read_json(data_root / folder / "state.json") if folder else None)
        )
        if not isinstance(st_p, dict) or not isinstance(st_p.get("positions"), dict):
            continue
        for pkey, pos in st_p["positions"].items():
            if not isinstance(pos, dict):
                continue
            ce = compute_position_excess_roe_vs_tier0(
                pos,
                tier0_apr_pct=eff_tier0,
                ewma_min_hold_hours=ewma_min_hold_hours,
            )
            if ce is None:
                continue
            coin = str(pos.get("coin") or pos.get("base_symbol") or pos.get("symbol") or pkey)
            rows.append(
                {
                    "strategy_id": sid,
                    "strategy": sid,
                    "pair": coin,
                    "coin": coin,
                    "excess_roe_pct": ce["excess_roe_vs_tier0_pct"],
                    **ce,
                }
            )
    return rows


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

    tier0_apr_bundle = resolve_tier0_benchmark_apr(data_root, overview=ov)
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov.get(strat) if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if strat == "boros_paper" and isinstance(st, dict):
            st = _extract_boros_gate_state(data_root, st)
        if isinstance(st, dict):
            raw_gr = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
            if isinstance(raw_gr, dict):
                gmap: dict[str, int] = {}
                for k, v in raw_gr.items():
                    c = normalize_gate_reason(str(k))
                    c_v = max(0, int(_f(v)))
                    if c_v > 0:
                        gmap[c] = gmap.get(c, 0) + c_v
                if gmap:
                    gate_rejections[strat] = gmap

            eq = _f(st.get("equity_usd"))
            costs = _f(st.get("cum_costs_usd"), _f(st.get("cum_cost_usd")))
            funding = _f(st.get("cum_funding_usd"))
            locked = _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd")))
            if locked <= 0.0:
                pos_iter = list((st.get("positions") or {}).values()) if isinstance(st.get("positions"), dict) else []
                if strat == "micro_alpha_paper" and isinstance(st.get("settlement_positions"), dict):
                    pos_iter.extend(st["settlement_positions"].values())
                locked = sum(
                    max(0.0, _f(p.get("margin_locked_usd") or p.get("collateral_posted_usd") or p.get("notional_usd")))
                    for p in pos_iter
                    if isinstance(p, dict)
                )
            cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr_bundle)
            free_cash = float(cash_info["uninvested_cash_usd"])
            sleeve_stats[strat] = {
                "equity_usd": round(eq, 2),
                "cum_costs_usd": round(costs, 4),
                "deployed_notional_usd": round(locked, 2),
                "idle_cash_usd": round(free_cash, 2),
                "swept_tier0_usd": float(cash_info["tier0_swept_usd"]),
            }
            reserve_yield = float(cash_info["reserve_yield_usd"])
            if strat == "stat_arb_paper":
                gross_alpha = _f(st.get("cum_pair_pnl_usd")) + reserve_yield
            else:
                gross_alpha = (
                    funding
                    + _f(st.get("cum_pair_pnl_usd"))
                    + _f(st.get("cum_hlp_yield_usd"))
                    + _f(st.get("cum_collateral_yield_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_settlement_price_pnl_usd"))
                    + _f(st.get("cum_price_pnl_usd"))
                    + _f(st.get("cum_mtm_usd"))
                    + reserve_yield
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
        liq_snap = (
            ov.get("liq_funding_alpha")
            if isinstance(ov.get("liq_funding_alpha"), dict)
            else (
                ov.get("liq_funding")
                if isinstance(ov.get("liq_funding"), dict)
                else _read_json(data_root / "hl_liq_funding_alpha" / "snapshot.json")
            )
        )
        if isinstance(liq_snap, dict):
            raw_micro_rows = liq_snap.get("funding_micro") or liq_snap.get("hourly_funding_micro") or []
            rows = [r for r in raw_micro_rows if isinstance(r, dict)]
            if rows:
                micro_alpha_metrics["avg_pre_slip_bps"] = round(
                    sum(_f(_first_opt_f(r.get("avg_pre_5m_bps"), r.get("pre_slip_bps"))) for r in rows) / len(rows),
                    3,
                )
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
    evm_doc = (
        ov.get("hyperevm")
        if isinstance(ov.get("hyperevm"), dict)
        else (
            ov.get("hyperevm_defi")
            if isinstance(ov.get("hyperevm_defi"), dict)
            else _read_json(data_root / "hl_hyperevm_defi" / "snapshot.json")
        )
    )
    evm_chain = evm_doc.get("chain") if isinstance(evm_doc, dict) and isinstance(evm_doc.get("chain"), dict) else {}
    rpc_p95 = (
        _first_opt_f(
            evm_doc.get("rpc_latency_p95_ms"),
            evm_chain.get("rpc_latency_p95_ms"),
            evm_chain.get("rpc_latency_ms"),
            evm_doc.get("rpc_latency_ms"),
        )
        if isinstance(evm_doc, dict)
        else None
    )

    # 10 new Prometheus alert metrics inputs (canonical helper shared with Doctor INV-04)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=ov)
    position_excess_roe = [
        {
            "strategy": item["strategy"],
            "coin": item["coin"],
            "excess_roe_pct": item["excess_roe_pct"],
        }
        for item in iter_open_positions_excess_roe(
            data_root,
            overview=ov,
            tier0_apr_pct=tier0_apr,
        )
    ]

    premature_exits_24h: dict[str, int] = {}
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    cutoff_24h = now_ms - 86_400_000
    all_tr_for_doctor: list[dict[str, Any]] = []
    for strat in _STRATEGY_FOLDERS:
        c_rows, _ = _extract_strategy_trades(data_root, strat, tier0_apr=tier0_apr)
        all_tr_for_doctor.extend(c_rows)
        cnt_p = sum(
            1
            for r in c_rows
            if (r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True
            and int(_f(r.get("closed_at_ms"))) >= cutoff_24h
        )
        if cnt_p > 0:
            premature_exits_24h[canonical_strategy_id(strat)] = cnt_p

    mm_diag = build_mm_diagnostics_payload(data_root)
    gates_doc = build_gates_diagnostics_payload(data_root, window="24h")
    gate_pass_rate_24h: dict[str, float] = {}
    for sk, sinfo in (gates_doc.get("by_strategy") or {}).items():
        if isinstance(sinfo, dict) and sinfo.get("pass_rate_pct") is not None:
            gate_pass_rate_24h[str(sinfo.get("strategy_id") or sk)] = _f(sinfo.get("pass_rate_pct"))

    tn_risk_doc = ov.get("testnet_risk") if isinstance(ov.get("testnet_risk"), dict) else (_read_json(data_root / "hl_testnet_risk" / "latest.json") or {})
    live_residual_delta_pct: dict[str, float] = {}
    if isinstance(tn_risk_doc, dict) and tn_risk_doc:
        nd_pct = extract_testnet_net_delta_pct(tn_risk_doc)
        if nd_pct is not None:
            live_residual_delta_pct["testnet"] = nd_pct

    doctor_doc = build_doctor_diagnostics_payload(
        data_root,
        window="24h",
        overview=ov,
        analytics=analytics,
        trades_payload={"trades": all_tr_for_doctor},
        autopilot_attr=ap_attr,
        mm_diag=mm_diag,
    )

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
        "doctor_summary": doctor_doc.get("summary") or {},
        "invariants_summary": doctor_doc.get("invariants_summary") or {},
        "position_excess_roe_vs_tier0": position_excess_roe,
        "sleeve_idle_uninvested_cash_usd": {
            canonical_strategy_id(k): v.get("idle_cash_usd", 0.0)
            for k, v in sleeve_stats.items()
            if isinstance(v, dict)
        },
        "trade_premature_exits_24h": premature_exits_24h,
        "mm_diagnostics_metrics": {
            "tkan_active_ic_by_coin": (mm_diag.get("tkan_health") or {}).get("ic_by_coin") or {},
            "active_quoting_ratio": mm_diag.get("active_quoting_ratio"),
            "horizon_to_calib_ratio": (mm_diag.get("horizon_calibration_audit") or {}).get("horizon_to_calib_ratio"),
        },
        "autopilot_target_jump_turnover_24h_pct": ap_attr.get("target_jump_turnover_24h_pct"),
        "autopilot_unattributed_pnl_abs_usd": round(abs(_f(ap_attr.get("unattributed_pnl_usd"))), 2),
        "live_unhedged_residual_delta_pct": live_residual_delta_pct,
        "gate_pass_rate_24h_pct": gate_pass_rate_24h,
        **exec_te,
    }


# --------------------------------------------------------------------------- Wave 7 P0: Post-Deploy Epoch Comparison Engine

_EPOCH_EXTRA_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = (
    ("mm_as", "hl_mm_paper_queue"),
    ("metamodel", "hl_metamodel"),
)

_CLOSING_TRADE_ACTIONS = frozenset({"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT", "FILL"})
_OPENING_TRADE_ACTIONS = frozenset({"OPEN", "SETTLEMENT_OPEN"})


def _extract_trade_row_fee_usd(rec: dict[str, Any], *, has_open_rows: bool) -> float:
    """Extract non-negative fee/cost USD from a single ``trades.parquet`` row without double-counting."""
    act = str(rec.get("action") or "").strip().upper()
    if act in _OPENING_TRADE_ACTIONS:
        cand_keys = ("entry_fee_usd", "fee_usd", "cost_usd", "trade_cost_usd")
    elif act in _CLOSING_TRADE_ACTIONS or act == "PARTIAL_CLOSE":
        cand_keys = ("exit_fee_usd", "fee_usd", "cost_usd", "trade_cost_usd")
    else:
        cand_keys = ("fee_usd", "cost_usd", "trade_cost_usd", "exit_fee_usd", "entry_fee_usd")
    for k in cand_keys:
        val = _opt_f(rec.get(k))
        if val is not None:
            return abs(val)
    if not has_open_rows:
        for k_rt in ("round_trip_cost_usd", "costs_usd"):
            rt_val = _opt_f(rec.get(k_rt))
            if rt_val is not None:
                return abs(rt_val)
    return 0.0


def _compute_epoch_curve_metrics(
    points: list[tuple[int, float]],
) -> tuple[float, float, float | None, float]:
    """Return ``(net_pnl_usd, return_pct, realized_sharpe, max_dd_pct)`` from ``[(ts_ms, eq)]``."""
    if not points:
        return 0.0, 0.0, None, 0.0
    anchor_eq = float(points[0][1])
    end_eq = float(points[-1][1])
    net_pnl = end_eq - anchor_eq
    ret_pct = ((end_eq / anchor_eq) - 1.0) * 100.0 if anchor_eq > 0.0 else 0.0

    peak = 0.0
    max_dd = 0.0
    for _, eq in points:
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = ((peak - eq) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    rets: list[float] = []
    dt_hours_list: list[float] = []
    for idx in range(1, len(points)):
        t_prev, eq_prev = points[idx - 1]
        t_cur, eq_cur = points[idx]
        dt_h = (t_cur - t_prev) / 3_600_000.0
        if dt_h <= 0.0 or eq_prev <= 0.0:
            continue
        r = (eq_cur - eq_prev) / eq_prev
        if math.isfinite(r):
            rets.append(r)
            dt_hours_list.append(dt_h)

    sharpe: float | None = None
    if len(rets) >= 2:
        avg_dt_h = sum(dt_hours_list) / len(dt_hours_list)
        mu = sum(rets) / len(rets)
        var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
        sd = math.sqrt(max(var, 0.0))
        if sd > 1e-12:
            ppy = 8760.0 / max(avg_dt_h, 1e-6)
            raw_sh = (mu / sd) * math.sqrt(ppy)
            sharpe = round(max(-100.0, min(100.0, raw_sh)), 3)
        else:
            sharpe = 0.0

    return net_pnl, ret_pct, sharpe, max_dd


def _compute_sleeve_deploy_epochs(
    data_root: Path,
    folder: str,
    strategy_id: str,
    *,
    current_sha: str,
    min_epoch_hours: float,
) -> dict[str, Any] | None:
    """Segment a single sleeve's ``ticks.parquet`` & ``trades.parquet`` into contiguous deploy epochs."""
    sleeve_dir = data_root / folder
    ticks_df = _read_parquet_cached(sleeve_dir / "ticks.parquet")
    trades_df = _read_parquet_cached(sleeve_dir / "trades.parquet")
    st_doc = _read_json(sleeve_dir / "state.json") or {}

    tick_records: list[dict[str, Any]] = []
    if ticks_df is not None and not ticks_df.empty:
        ts_col = next((c for c in ("ts_ms", "tick_ms", "tick_hour_ms", "time_ms") if c in ticks_df.columns), None)
        eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in ticks_df.columns), None)
        if ts_col is not None and eq_col is not None:
            for row_idx, rec in enumerate(ticks_df.to_dict(orient="records")):
                ts_v = _opt_f(rec.get(ts_col))
                eq_v = _opt_f(rec.get(eq_col))
                if ts_v is None or ts_v <= 0.0 or eq_v is None:
                    continue
                sha = _clean_str(rec.get("build_sha"), default="unknown")
                cfg_h = _clean_str(rec.get("config_hash"), default="unknown")
                tick_fee = 0.0
                for fk in ("tick_costs_usd", "rebalance_cost_usd", "cost_pnl_usd", "fees_usd", "fee_usd"):
                    fv = _opt_f(rec.get(fk))
                    if fv is not None:
                        tick_fee = abs(fv)
                        break
                tick_closed = max(0, int(_f(rec.get("closed_count"))))
                cum_costs = _first_opt_f(rec.get("costs_usd"), rec.get("cum_maker_fees_usd"))
                cum_fills_raw = _opt_f(rec.get("fills_count"))
                start_cap_row = _opt_f(rec.get("starting_capital_usd"))
                tick_records.append(
                    {
                        "ts_ms": int(ts_v),
                        "row_idx": row_idx,
                        "eq": float(eq_v),
                        "build_sha": sha,
                        "config_hash": cfg_h,
                        "tick_fee_usd": tick_fee,
                        "cum_costs_usd": abs(cum_costs) if cum_costs is not None else None,
                        "cum_fills_count": max(0, int(cum_fills_raw)) if cum_fills_raw is not None else None,
                        "starting_capital_usd": start_cap_row,
                        "capital_reset": bool(rec.get("capital_reset")),
                        "tick_closed_count": tick_closed,
                    }
                )
            tick_records.sort(key=lambda r: (r["ts_ms"], r["row_idx"]))

    trade_records: list[dict[str, Any]] = []
    if trades_df is not None and not trades_df.empty:
        for row_idx, rec in enumerate(trades_df.to_dict(orient="records")):
            ts_ms = _row_ts_ms(rec)
            if ts_ms <= 0:
                continue
            sha = _clean_str(rec.get("build_sha"), default="unknown")
            cfg_h = _clean_str(rec.get("config_hash"), default="unknown")
            trade_records.append(
                {
                    "ts_ms": ts_ms,
                    "row_idx": row_idx,
                    "build_sha": sha,
                    "config_hash": cfg_h,
                    "rec": rec,
                }
            )
        trade_records.sort(key=lambda r: (r["ts_ms"], r["row_idx"]))

    if not tick_records and not trade_records:
        return None

    # Build contiguous epoch segments from ticks (preferred) or trades (fallback).
    segments: list[dict[str, Any]] = []
    if tick_records:
        for i, tk in enumerate(tick_records):
            key = (tk["build_sha"], tk["config_hash"])
            if not segments or (segments[-1]["build_sha"], segments[-1]["config_hash"]) != key:
                prev_tk = tick_records[i - 1] if i > 0 else None
                segments.append(
                    {
                        "build_sha": tk["build_sha"],
                        "config_hash": tk["config_hash"],
                        "start_ms": tk["ts_ms"],
                        "end_ms": tk["ts_ms"],
                        "ticks": [tk],
                        "trades": [],
                        "prev_ts_ms": prev_tk["ts_ms"] if prev_tk is not None else None,
                        "prev_eq": prev_tk["eq"] if prev_tk is not None else None,
                        "prev_cum_costs_usd": prev_tk.get("cum_costs_usd") if prev_tk is not None else None,
                        "prev_cum_fills_count": prev_tk.get("cum_fills_count") if prev_tk is not None else None,
                        "prev_starting_capital_usd": prev_tk.get("starting_capital_usd") if prev_tk is not None else None,
                    }
                )
            else:
                seg = segments[-1]
                seg["ticks"].append(tk)
                seg["end_ms"] = tk["ts_ms"]

        # Assign every trade row deterministically to its execution epoch segment.
        # Inherited positions (e.g. XS sleeves) can preserve their opening build_sha on later
        # CLOSE/REBALANCE rows; therefore execution-timestamp containment takes precedence over
        # position-origin build_sha equality.
        for tr in trade_records:
            t_ms = tr["ts_ms"]
            t_key = (tr["build_sha"], tr["config_hash"])
            target_seg: dict[str, Any] | None = None

            containing = [s for s in segments if s["start_ms"] <= t_ms <= s["end_ms"]]
            if containing:
                matched_c = [s for s in containing if (s["build_sha"], s["config_hash"]) == t_key]
                target_seg = matched_c[-1] if matched_c else containing[-1]
            else:
                for seg_i in range(1, len(segments)):
                    prev_s = segments[seg_i - 1]
                    cur_s = segments[seg_i]
                    if prev_s["end_ms"] < t_ms < cur_s["start_ms"]:
                        if (cur_s["build_sha"], cur_s["config_hash"]) == t_key:
                            target_seg = cur_s
                        elif (prev_s["build_sha"], prev_s["config_hash"]) == t_key:
                            target_seg = prev_s
                        else:
                            target_seg = cur_s
                        break
            if target_seg is None:
                exact_matches = [s for s in segments if (s["build_sha"], s["config_hash"]) == t_key]
                if exact_matches:
                    target_seg = min(
                        exact_matches,
                        key=lambda s: min(abs(t_ms - s["start_ms"]), abs(t_ms - s["end_ms"])),
                    )
                elif t_key == ("unknown", "unknown") or all(
                    (s["build_sha"], s["config_hash"]) == ("unknown", "unknown") for s in segments
                ):
                    target_seg = min(
                        segments,
                        key=lambda s: min(abs(t_ms - s["start_ms"]), abs(t_ms - s["end_ms"])),
                    )
            if target_seg is not None:
                target_seg["trades"].append(tr["rec"])
    else:
        for tr in trade_records:
            key = (tr["build_sha"], tr["config_hash"])
            rec = tr["rec"]
            opened_v = int(_f(rec.get("opened_ms") or rec.get("entry_ms"), 0.0))
            eff_start = opened_v if (0 < opened_v < tr["ts_ms"]) else tr["ts_ms"]
            if not segments or (segments[-1]["build_sha"], segments[-1]["config_hash"]) != key:
                segments.append(
                    {
                        "build_sha": tr["build_sha"],
                        "config_hash": tr["config_hash"],
                        "start_ms": eff_start,
                        "end_ms": tr["ts_ms"],
                        "ticks": [],
                        "trades": [rec],
                        "prev_ts_ms": None,
                        "prev_eq": None,
                        "prev_cum_costs_usd": None,
                    }
                )
            else:
                seg = segments[-1]
                seg["trades"].append(rec)
                seg["start_ms"] = min(seg["start_ms"], eff_start)
                seg["end_ms"] = max(seg["end_ms"], tr["ts_ms"])

    start_cap_fallback = max(_f(st_doc.get("starting_capital_usd"), 0.0), 0.0)
    min_h = max(0.0, float(min_epoch_hours))

    evaluated_epochs: list[dict[str, Any]] = []
    for seg_idx, seg in enumerate(segments):
        s_ms = int(seg["start_ms"])
        e_ms = int(seg["end_ms"])
        dur_h = max(0.0, (e_ms - s_ms) / 3_600_000.0)
        seg_ticks: list[dict[str, Any]] = seg["ticks"]
        seg_trades: list[dict[str, Any]] = seg["trades"]

        # Trades & fees accounting
        open_like = [r for r in seg_trades if str(r.get("action") or "").strip().upper() in _OPENING_TRADE_ACTIONS]
        close_like = [r for r in seg_trades if str(r.get("action") or "").strip().upper() in _CLOSING_TRADE_ACTIONS]
        other_like = [
            r
            for r in seg_trades
            if str(r.get("action") or "").strip().upper() not in (_OPENING_TRADE_ACTIONS | _CLOSING_TRADE_ACTIONS | {"PARTIAL_CLOSE"})
        ]
        trades_count = len(close_like) if close_like else (len(other_like) if other_like else len(open_like))
        has_open_rows = bool(open_like)
        fees_usd = sum(_extract_trade_row_fee_usd(r, has_open_rows=has_open_rows) for r in seg_trades)

        valuation_dur_h = dur_h
        if seg_ticks:
            prev_eq = seg.get("prev_eq")
            prev_ts = seg.get("prev_ts_ms")
            first_cap = seg_ticks[0].get("starting_capital_usd")
            prev_cap = seg.get("prev_starting_capital_usd")
            explicit_reset = bool(seg_ticks[0].get("capital_reset")) or (
                first_cap is not None
                and prev_cap is not None
                and float(prev_cap) > 0.0
                and abs(float(first_cap) - float(prev_cap)) / float(prev_cap) > 1e-6
            )
            used_prev_anchor = False
            points: list[tuple[int, float]] = []
            if prev_eq is not None and float(prev_eq) > 0.0 and not explicit_reset:
                anchor_ts = int(prev_ts) if (prev_ts is not None and int(prev_ts) < int(seg_ticks[0]["ts_ms"])) else int(seg_ticks[0]["ts_ms"])
                points.append((anchor_ts, float(prev_eq)))
                used_prev_anchor = True
            for tk in seg_ticks:
                points.append((int(tk["ts_ms"]), float(tk["eq"])))
            net_pnl_usd, ret_pct, sharpe, max_dd_pct = _compute_epoch_curve_metrics(points)
            if len(points) >= 2:
                valuation_dur_h = max(0.0, (points[-1][0] - points[0][0]) / 3_600_000.0)

            tick_fees = sum(float(t["tick_fee_usd"]) for t in seg_ticks)
            cum_vals = [float(t["cum_costs_usd"]) for t in seg_ticks if t.get("cum_costs_usd") is not None]
            has_epoch_local_cum_costs = False
            cum_tick_fees = 0.0
            if cum_vals:
                prev_cum_c = seg.get("prev_cum_costs_usd")
                if used_prev_anchor and prev_cum_c is not None:
                    anchor_cum_c = float(prev_cum_c)
                    has_epoch_local_cum_costs = True
                elif len(cum_vals) >= 2:
                    anchor_cum_c = cum_vals[0]
                    has_epoch_local_cum_costs = True
                else:
                    anchor_cum_c = cum_vals[0]
                cum_tick_fees = max(0.0, cum_vals[-1] - anchor_cum_c)
            if has_epoch_local_cum_costs:
                # Prefer epoch-local cumulative tick-cost deltas (e.g. Listing Short ticks.costs_usd)
                # over round-trip close-trade costs that include entry fees paid in a prior epoch.
                fees_usd = cum_tick_fees
            elif fees_usd <= 1e-12 and tick_fees > 0.0:
                fees_usd = tick_fees
            if trades_count == 0:
                cum_fills_vals = [int(t["cum_fills_count"]) for t in seg_ticks if t.get("cum_fills_count") is not None]
                if cum_fills_vals:
                    prev_cum_f = seg.get("prev_cum_fills_count")
                    if used_prev_anchor and prev_cum_f is not None:
                        anchor_fills = int(prev_cum_f)
                    elif len(cum_fills_vals) >= 2:
                        anchor_fills = cum_fills_vals[0]
                    else:
                        anchor_fills = 0
                    trades_count = max(0, cum_fills_vals[-1] - anchor_fills)
                else:
                    trades_count = sum(int(t["tick_closed_count"]) for t in seg_ticks)
        else:
            pnl_rows = close_like if close_like else seg_trades
            tr_pnls = [
                _f(_first_opt_f(r.get("final_net_pnl_usd"), r.get("net_pnl_usd"), r.get("pnl_usd")), 0.0)
                for r in pnl_rows
            ]
            net_pnl_usd = sum(tr_pnls)
            if start_cap_fallback > 0.0:
                cur_eq = start_cap_fallback
                pts_tr: list[tuple[int, float]] = [(s_ms, cur_eq)]
                for r_row, p_val in zip(pnl_rows, tr_pnls, strict=False):
                    cur_eq += p_val
                    pts_tr.append((_row_ts_ms(r_row) or e_ms, cur_eq))
                _, ret_pct, sharpe, max_dd_pct = _compute_epoch_curve_metrics(pts_tr)
            else:
                ret_pct = 0.0
                sharpe = None
                max_dd_pct = 0.0

        meets_min = dur_h >= max(min_h - (5.0 / 3600.0), 1e-9) if min_h > 0.0 else (dur_h > 0.0)
        if meets_min and valuation_dur_h > 0.0:
            raw_apr = ret_pct * (8760.0 / valuation_dur_h)
            ann_apr: float | None = round(max(-9999.0, min(9999.0, raw_apr)), 2)
        else:
            ann_apr = None

        gross_pnl_usd = net_pnl_usd + fees_usd
        if fees_usd <= 1e-12:
            fee_to_gross: float | None = 0.0
        elif gross_pnl_usd > 1e-9:
            fee_to_gross = round(min(999.0, fees_usd / gross_pnl_usd), 4)
        else:
            fee_to_gross = None

        evaluated_epochs.append(
            {
                "epoch_index": seg_idx,
                "epoch_key": f"{seg['build_sha']}:{seg['config_hash']}",
                "build_sha": seg["build_sha"],
                "config_hash": seg["config_hash"],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "start_utc": _fmt_utc(s_ms),
                "end_utc": _fmt_utc(e_ms),
                "duration_hours": round(dur_h, 3),
                "meets_min_duration": meets_min,
                "ticks_count": len(seg_ticks),
                "net_pnl_usd": round(net_pnl_usd, 4),
                "return_pct": round(ret_pct, 4),
                "annualized_apr_pct": ann_apr,
                "realized_sharpe": sharpe,
                "max_dd_pct": round(max_dd_pct, 4),
                "trades_count": int(trades_count),
                "fees_usd": round(fees_usd, 4),
                "fee_to_gross_ratio": fee_to_gross,
            }
        )

    # Identify current_epoch ONLY when the latest contiguous segment matches current_sha.
    # After a rollback (A -> B -> A) before any post-rollback tick under A, the final
    # segment belongs to B, so we must NOT resurrect the stale pre-B segment of A.
    cur_idx: int | None = None
    if current_sha and current_sha != "unknown" and evaluated_epochs:
        if str(evaluated_epochs[-1].get("build_sha") or "").strip() == current_sha:
            cur_idx = len(evaluated_epochs) - 1

    current_epoch = evaluated_epochs[cur_idx] if cur_idx is not None else None
    raw_priors = [ep for idx, ep in enumerate(evaluated_epochs) if idx != cur_idx]
    prior_epochs = [ep for ep in raw_priors if ep["duration_hours"] >= min_h - 1e-9]
    filtered_short_count = len(raw_priors) - len(prior_epochs)

    if current_epoch is not None and prior_epochs:
        prior_ref = prior_epochs[-1]
        apr_delta = (
            round(current_epoch["annualized_apr_pct"] - prior_ref["annualized_apr_pct"], 2)
            if (current_epoch["annualized_apr_pct"] is not None and prior_ref["annualized_apr_pct"] is not None)
            else None
        )
        dd_delta = round(current_epoch["max_dd_pct"] - prior_ref["max_dd_pct"], 4)
        fee_ratio_delta = (
            round(current_epoch["fee_to_gross_ratio"] - prior_ref["fee_to_gross_ratio"], 4)
            if (current_epoch["fee_to_gross_ratio"] is not None and prior_ref["fee_to_gross_ratio"] is not None)
            else None
        )
        sharpe_delta = (
            round(current_epoch["realized_sharpe"] - prior_ref["realized_sharpe"], 3)
            if (current_epoch["realized_sharpe"] is not None and prior_ref["realized_sharpe"] is not None)
            else None
        )
        epoch_delta: dict[str, Any] = {
            "apr_delta_pct": apr_delta,
            "dd_delta_pct": dd_delta,
            "fee_ratio_delta": fee_ratio_delta,
            "net_pnl_delta_usd": round(current_epoch["net_pnl_usd"] - prior_ref["net_pnl_usd"], 4),
            "return_delta_pct": round(current_epoch["return_pct"] - prior_ref["return_pct"], 4),
            "sharpe_delta": sharpe_delta,
            "prior_build_sha": prior_ref["build_sha"],
            "prior_config_hash": prior_ref["config_hash"],
        }
    else:
        epoch_delta = {
            "apr_delta_pct": None,
            "dd_delta_pct": None,
            "fee_ratio_delta": None,
            "net_pnl_delta_usd": None,
            "return_delta_pct": None,
            "sharpe_delta": None,
            "prior_build_sha": None,
            "prior_config_hash": None,
        }

    return {
        "strategy_id": canonical_strategy_id(strategy_id) or strategy_id,
        "current_epoch": current_epoch,
        "prior_epochs": prior_epochs,
        "filtered_short_epochs_count": filtered_short_count,
        "epoch_delta_vs_prior": epoch_delta,
    }


def compute_deploy_epoch_comparison(
    data_root: Path,
    *,
    min_epoch_hours: float = 1.0,
    build_sha: str | None = None,
) -> dict[str, Any]:
    """Segment every sleeve's tick & trade history by ``(build_sha, config_hash)`` deploy epochs.

    Separates ``current_epoch`` (matching ``current_build_sha()``) from ``prior_epochs`` and
    returns per-sleeve metrics plus a portfolio-level post-deploy cleanliness summary so
    operators never conflate legacy pre-fix P&L with post-deploy performance.
    """
    from hl_quant import hl_diagnostics_doctor as _doctor_mod

    eff_min_hours = max(0.0, float(min_epoch_hours)) if math.isfinite(float(min_epoch_hours)) else 1.0
    api_sha = str(build_sha).strip() if (build_sha and str(build_sha).strip()) else None
    ep_doc = _read_json(data_root / "deploy_epoch.json") or {}
    worker_doc = _read_json(data_root / "hl_worker_status.json") or {}
    doc_sha = str(ep_doc.get("build_sha") or "").strip()
    worker_sha = str(worker_doc.get("build_sha") or "").strip()
    env_sha = str(os.environ.get("HL_BUILD_SHA") or "").strip()
    # Align priority with resolve_deploy_epoch: worker/deploy_epoch SHA is authoritative for data ticks;
    # keep backend build_sha separately as api_build_sha.
    cur_sha = doc_sha or worker_sha or api_sha or env_sha or _doctor_mod.current_build_sha() or "dev"
    eff_api_sha = api_sha or (env_sha if env_sha else None)

    sleeves_out: dict[str, Any] = {}
    for strat, folder in list(_STRATEGY_FOLDERS.items()) + list(_EPOCH_EXTRA_SLEEVE_FOLDERS):
        sleeve_ep = _compute_sleeve_deploy_epochs(
            data_root,
            folder,
            strat,
            current_sha=cur_sha,
            min_epoch_hours=eff_min_hours,
        )
        if sleeve_ep is not None:
            sleeves_out[strat] = sleeve_ep

    autopilot_ep = _compute_sleeve_deploy_epochs(
        data_root,
        "hl_autopilot",
        "autopilot",
        current_sha=cur_sha,
        min_epoch_hours=eff_min_hours,
    )

    # Aggregate portfolio summary across capital-eligible production sleeves (never double-counting
    # autopilot and excluding unallocated Sandbox/experimental sleeves while keeping their per-sleeve
    # diagnostics visible under ``sleeves``).
    from hl_quant.hl_analytics_risk import _effective_experimental_analytics_ids

    exp_ids = _effective_experimental_analytics_ids(data_root)
    _exp_alias = {"mm_as": "mm_paper_queue"}
    eligible_sleeves_out = [
        ep
        for s_name, ep in sleeves_out.items()
        if _exp_alias.get(s_name, s_name) not in exp_ids
    ]
    excluded_experimental_sleeves = sorted(
        s_name
        for s_name in sleeves_out
        if _exp_alias.get(s_name, s_name) in exp_ids
    )
    # Prefer Autopilot as the authoritative portfolio-level source for P&L and fees when
    # available (preserving Crisis-CTA, Tier-0, HLP, yield-stack returns, and capital weights),
    # while aggregating active sleeve counts, trade counts, and epoch duration across
    # eligible sleeves so portfolio_summary never reports active_sleeves=1 / trades=0 / hours=0.
    pnl_sources = [autopilot_ep] if autopilot_ep is not None else eligible_sleeves_out
    activity_sources = eligible_sleeves_out if eligible_sleeves_out else pnl_sources

    cur_net_pnl = 0.0
    prior_net_pnl = 0.0
    cur_fees = 0.0
    prior_fees = 0.0
    for s_ep in pnl_sources:
        cur = s_ep.get("current_epoch")
        if isinstance(cur, dict):
            cur_net_pnl += _f(cur.get("net_pnl_usd"))
            cur_fees += _f(cur.get("fees_usd"))
        for pr in s_ep.get("prior_epochs") or []:
            if isinstance(pr, dict):
                prior_net_pnl += _f(pr.get("net_pnl_usd"))
                prior_fees += _f(pr.get("fees_usd"))

    cur_trades = 0
    prior_trades = 0
    cur_hours_list: list[float] = []
    active_cur_sleeves = 0
    sleeves_with_priors = 0
    for s_ep in activity_sources:
        cur = s_ep.get("current_epoch")
        if isinstance(cur, dict):
            active_cur_sleeves += 1
            cur_trades += int(_f(cur.get("trades_count")))
            cur_hours_list.append(_f(cur.get("duration_hours")))
        priors = s_ep.get("prior_epochs") or []
        if priors:
            sleeves_with_priors += 1
            for pr in priors:
                if isinstance(pr, dict):
                    prior_trades += int(_f(pr.get("trades_count")))
    if autopilot_ep is not None and isinstance(autopilot_ep.get("current_epoch"), dict):
        ap_h = _f(autopilot_ep["current_epoch"].get("duration_hours"))
        if ap_h > 0.0:
            cur_hours_list.append(ap_h)

    cur_epoch_hours = round(max(cur_hours_list), 3) if cur_hours_list else 0.0
    is_clean = bool(cur_epoch_hours >= 24.0)

    portfolio_summary = {
        "current_build_sha": cur_sha,
        "api_build_sha": eff_api_sha,
        "current_epoch_hours": cur_epoch_hours,
        "current_epoch_net_pnl_usd": round(cur_net_pnl, 4),
        "prior_epochs_net_pnl_usd": round(prior_net_pnl, 4),
        "current_epoch_fees_usd": round(cur_fees, 4),
        "prior_epochs_fees_usd": round(prior_fees, 4),
        "current_epoch_trades_count": cur_trades,
        "prior_epochs_trades_count": prior_trades,
        "active_sleeves_in_current_epoch": active_cur_sleeves,
        "sleeves_with_prior_epochs": sleeves_with_priors,
        "excluded_experimental_sleeves": excluded_experimental_sleeves,
        "is_clean_post_deploy_sample": is_clean,
    }

    return {
        "current_build_sha": cur_sha,
        "api_build_sha": eff_api_sha,
        "min_epoch_hours": eff_min_hours,
        "current_epoch_hours": cur_epoch_hours,
        "current_epoch_net_pnl_usd": round(cur_net_pnl, 4),
        "prior_epochs_net_pnl_usd": round(prior_net_pnl, 4),
        "is_clean_post_deploy_sample": is_clean,
        "portfolio_summary": portfolio_summary,
        "sleeves": sleeves_out,
        **({"autopilot": autopilot_ep} if autopilot_ep is not None else {}),
    }
