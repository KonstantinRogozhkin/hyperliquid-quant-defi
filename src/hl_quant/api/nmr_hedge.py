"""Read-only payload builder for the Counter-NMR forward-paper hedge (``GET /api/v1/nmr-hedge``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from hl_quant.common.degradation import note_degraded

NMR_HEDGE_DIR = "hl_nmr_hedge"

_DEFAULT_FORWARD_GATE_DAYS = 30
_MAX_HISTORY_CAP = 500


def _as_float(raw: Any, default: float | None = None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    if val != val or val in (float("inf"), float("-inf")):
        return default
    return val


def _as_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float_map(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, val in raw.items():
        fv = _as_float(val)
        if fv is not None:
            out[str(key)] = fv
    return out


def _normalize_venue(raw: Any, fallback_venue: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    return {
        "venue": str(raw.get("venue") or fallback_venue),
        "equity_usd": _as_float(raw.get("equity_usd"), 0.0) or 0.0,
        "positions_qty": _as_float_map(raw.get("positions_qty")),
        "liquidated_bars": _as_int(raw.get("liquidated_bars"), 0),
        "deleverage_events": _as_int(raw.get("deleverage_events"), 0),
        "min_equity_usd": _as_float(raw.get("min_equity_usd"), 0.0) or 0.0,
        "max_mmr_util_pct": _as_float(raw.get("max_mmr_util_pct"), 0.0) or 0.0,
        "min_headroom_usd": _as_float(raw.get("min_headroom_usd"), 0.0) or 0.0,
        "total_fees_usd": _as_float(raw.get("total_fees_usd"), 0.0) or 0.0,
        "total_funding_usd": _as_float(raw.get("total_funding_usd"), 0.0) or 0.0,
        "total_price_pnl_usd": _as_float(raw.get("total_price_pnl_usd"), 0.0) or 0.0,
        "total_earn_usd": _as_float(raw.get("total_earn_usd"), 0.0) or 0.0,
        "total_turnover_usd": _as_float(raw.get("total_turnover_usd"), 0.0) or 0.0,
    }


def _normalize_decision(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    return {
        "as_of_ms": _as_int(raw.get("as_of_ms"), 0),
        "as_of_utc": str(raw.get("as_of_utc")) if raw.get("as_of_utc") else None,
        "nmr_hedge_mode": str(raw.get("nmr_hedge_mode") or "unknown"),
        "nmr_mark_price": _as_float(raw.get("nmr_mark_price")),
        "nmr_target_short_qty": _as_float(raw.get("nmr_target_short_qty"), 0.0) or 0.0,
        "nmr_target_notional_usd": _as_float(raw.get("nmr_target_notional_usd"), 0.0) or 0.0,
        "nmr_target_ratio": _as_float(raw.get("nmr_target_ratio"), 0.0) or 0.0,
        "nmr_raw_ratio": _as_float(raw.get("nmr_raw_ratio"), 0.0) or 0.0,
        "nmr_capped_by_headroom": bool(raw.get("nmr_capped_by_headroom", False)),
        "nmr_squeeze_throttled": bool(raw.get("nmr_squeeze_throttled", False)),
        "nmr_proxy_active": bool(raw.get("nmr_proxy_active", False)),
        "nmr_proxy_targets_short_qty": _as_float_map(raw.get("nmr_proxy_targets_short_qty")),
        "nmr_proxy_targets_notional_usd": _as_float_map(raw.get("nmr_proxy_targets_notional_usd")),
        "nmr_funding_24h_apr_pct": _as_float(raw.get("nmr_funding_24h_apr_pct")),
        "nmr_ema20": _as_float(raw.get("nmr_ema20")),
        "nmr_liq_price_usd": _as_float(raw.get("nmr_liq_price_usd")),
        "nmr_squeeze_mult_to_liq": _as_float(raw.get("nmr_squeeze_mult_to_liq")),
        "bear_cta_mode": str(raw.get("bear_cta_mode") or "none"),
        "bear_cta_venue": str(raw.get("bear_cta_venue") or "hyperliquid"),
        "bear_regime": str(raw.get("bear_regime") or "FLAT"),
        "bear_breadth_count": _as_int(raw.get("bear_breadth_count"), 0),
        "bear_rv30": _as_float(raw.get("bear_rv30")),
        "bear_tsmom_avg": _as_float(raw.get("bear_tsmom_avg")),
        "bear_targets_short_qty": _as_float_map(raw.get("bear_targets_short_qty")),
        "bear_targets_notional_usd": _as_float_map(raw.get("bear_targets_notional_usd")),
    }


def _normalize_history_point(raw: dict[str, Any]) -> dict[str, Any] | None:
    bar_utc = raw.get("bar_utc")
    if not isinstance(bar_utc, str) or not bar_utc.strip():
        return None
    nmr_eq = _as_float(raw.get("nmr_eq_usd"), 0.0) or 0.0
    bybit_eq = _as_float(raw.get("bybit_eq_usd"), 0.0) or 0.0
    hl_eq = _as_float(raw.get("hl_eq_usd"), 0.0) or 0.0
    return {
        "bar_utc": bar_utc,
        "tick_utc": str(raw.get("tick_utc")) if raw.get("tick_utc") else None,
        "nmr_eq_usd": nmr_eq,
        "bybit_eq_usd": bybit_eq,
        "hl_eq_usd": hl_eq,
        "total_eq_usd": round(nmr_eq + bybit_eq + hl_eq, 2),
        "nmr_short_qty": _as_float(raw.get("nmr_short_qty"), 0.0) or 0.0,
        "bybit_max_mmr_util_pct": _as_float(raw.get("bybit_max_mmr_util_pct"), 0.0) or 0.0,
        "liquidated_bars_total": _as_int(raw.get("liquidated_bars_total"), 0),
        "bars_processed": _as_int(raw.get("bars_processed"), 1),
    }


def _empty_payload(status: str) -> dict[str, Any]:
    return {
        "available": False,
        "status": status,
        "updated_at_utc": None,
        "config_fingerprint": None,
        "started_at_ms": None,
        "last_bar_ms": None,
        "last_bar_utc": None,
        "days_tracked": 0.0,
        "forward_gate_days": _DEFAULT_FORWARD_GATE_DAYS,
        "gate_ready": False,
        "nmr_total_tokens": 0.0,
        "nmr_eq_usd": 0.0,
        "total_equity_usd": 0.0,
        "bybit": None,
        "hyperliquid": None,
        "last_decision": None,
        "history": [],
        "history_count": 0,
    }


def build_nmr_hedge_payload(
    data_root: Path,
    *,
    tail_fn: Callable[[Path, int], list[str]],
    sanitize_fn: Callable[[Any], Any],
    max_history: int = 180,
    artifact_dir: str = NMR_HEDGE_DIR,
) -> dict[str, Any]:
    """Build sanitized read-only Counter-NMR forward-paper hedge payload from ``data_root``."""
    state_path = data_root / artifact_dir / "state.json"
    if not state_path.is_file():
        # A journal without its state: the book was running and its next tick refuses to start over.
        lost = (data_root / artifact_dir / "ledger.jsonl").is_file()
        return _empty_payload("malformed_state" if lost else "awaiting_first_tick")

    try:
        raw_state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        note_degraded("api.nmr_hedge", "read_state", exc)
        return _empty_payload("malformed_state")

    if not isinstance(raw_state, dict) or not raw_state.get("last_bar_ms"):
        note_degraded("api.nmr_hedge", "state_invalid")
        return _empty_payload("malformed_state")

    eff_max = max(1, min(int(max_history), _MAX_HISTORY_CAP))
    ledger_path = data_root / artifact_dir / "ledger.jsonl"
    history: list[dict[str, Any]] = []
    if ledger_path.is_file():
        try:
            raw_lines = tail_fn(ledger_path, eff_max)
        except OSError as exc:
            note_degraded("api.nmr_hedge", "tail_ledger", exc)
            raw_lines = []
        for idx, line in enumerate(raw_lines):
            try:
                parsed = json.loads(line)
            except ValueError as exc:
                note_degraded("api.nmr_hedge", f"parse_ledger_line_{idx}", exc)
                continue
            if not isinstance(parsed, dict):
                continue
            point = _normalize_history_point(parsed)
            if point is not None:
                history.append(point)

    bybit = _normalize_venue(raw_state.get("bybit"), "bybit")
    hyperliquid = _normalize_venue(raw_state.get("hyperliquid"), "hyperliquid")
    nmr_eq_usd = _as_float(raw_state.get("nmr_eq_usd"), 0.0) or 0.0
    total_equity_usd = (
        nmr_eq_usd
        + ((bybit or {}).get("equity_usd") or 0.0)
        + ((hyperliquid or {}).get("equity_usd") or 0.0)
    )
    gate_ready = bool(raw_state.get("gate_ready", False))

    payload: dict[str, Any] = {
        "available": True,
        "status": "gate_ready" if gate_ready else "paper_tracking",
        "updated_at_utc": str(raw_state.get("updated_at_utc")) if raw_state.get("updated_at_utc") else None,
        "config_fingerprint": (
            str(raw_state.get("config_fingerprint")) if raw_state.get("config_fingerprint") else None
        ),
        "started_at_ms": _as_int(raw_state.get("started_at_ms"), 0) or None,
        "last_bar_ms": _as_int(raw_state.get("last_bar_ms"), 0) or None,
        "last_bar_utc": str(raw_state.get("last_bar_utc")) if raw_state.get("last_bar_utc") else None,
        "days_tracked": _as_float(raw_state.get("days_tracked"), 0.0) or 0.0,
        "forward_gate_days": _as_int(raw_state.get("forward_gate_days"), _DEFAULT_FORWARD_GATE_DAYS),
        "gate_ready": gate_ready,
        "nmr_total_tokens": _as_float(raw_state.get("nmr_total_tokens"), 0.0) or 0.0,
        "nmr_eq_usd": nmr_eq_usd,
        "total_equity_usd": round(total_equity_usd, 2),
        "bybit": bybit,
        "hyperliquid": hyperliquid,
        "last_decision": _normalize_decision(raw_state.get("last_decision")),
        "history": history,
        "history_count": len(history),
    }
    grid = raw_state.get("grid")
    if isinstance(grid, dict):
        payload["grid"] = {
            "anchor_px": _as_float(grid.get("anchor_px")),
            "nmr_level": _as_int(grid.get("nmr_level"), 0),
            "bear_index": _as_float(grid.get("bear_index")),
        }
    return sanitize_fn(payload)
