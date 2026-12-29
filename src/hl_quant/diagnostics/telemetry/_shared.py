"""Shared constants, coercion/time helpers, reason normalizers and trade ids for telemetry diagnostics.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.domain.strategy_registry import telemetry_sleeve_folders
from hl_quant.hl_diagnostics_doctor import _parse_utc_to_ms, canonical_strategy_id


_STRATEGY_FOLDERS: dict[str, str] = telemetry_sleeve_folders()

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
        "circuit_breaker",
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
        "risk_budget",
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
        or "earnings_blackout" in s
        or "entry_window" in s
        or "timing" in s
        or "z_hook" in s
        or "off_hours" in s
        or "stale_snapshot" in s
        or "interval_mismatch_squeeze" in s
        or "funding_interval_mismatch" in s
    ):
        return "timing_gate"
    if "beta_hedge" in s or "hedge" in s or "residual_vol" in s or "hard_to_borrow" in s:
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
    if (
        "stop_z" in s
        or "stop_loss" in s
        or "catastroph" in s
        or "dd_halt" in s
        or "cointegration_break" in s
        or s.partition("(")[0].strip().endswith("_stop")
    ):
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


# Reasons of a cut that a risk rule of the allocator made on its own (``_risk_cuts`` in autopilot/rebalance_decision.py).
RISK_CUT_REASONS = frozenset({"drawdown_brake", "evidence_weight", "sleeve_removed", "volatility_target"})


def normalize_rebalance_reason(raw: str | None) -> str:
    """Map raw Autopilot rebalance reason strings into a bounded Prometheus label."""
    s = str(raw or "").strip().lower()
    if not s:
        return "other"
    if s in CANONICAL_REBALANCE_REASONS:
        return s
    if "initial" in s:
        return "initial"
    if s == "paper_risk_budget":
        return "risk_budget"
    if "hard_limit" in s or "cap" in s or "breach" in s or s in RISK_CUT_REASONS:
        return "cap_breach"
    if "readiness" in s or "gate" in s:
        return "readiness_change"
    if "risk_parity" in s or "vol" in s or "parity" in s:
        return "risk_parity_shift"
    if "drift" in s or "deadband" in s or "weight" in s:
        return "weight_drift"
    return "other"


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
