"""Pure fail-open FinzData Quantitative Macro Model stress-regime filter.

Consumes the local snapshot written by ``hl_quant.data.finzdata_feed`` (zero network I/O)
and scales active risk down into Tier-0 when FinzData's point-in-time macro scorecard or
Markov-switching high-volatility stress probability signals a risk-off regime.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded

FINZDATA_MACRO_FILES: tuple[str, ...] = ("hl_finzdata_feed/snapshot.json",)
MAX_FINZDATA_MACRO_AGE_DAYS = 5
DEFAULT_STRESS_PROB_THRESHOLD = 0.80
DEFAULT_RISK_OFF_THRESHOLD = 4
DEFAULT_MACRO_STRESSED_SCALE = 0.65


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _parse_day(raw: Any) -> date | None:
    text = str(raw or "").strip()[:10]
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def _is_fresh(as_of: date | None, now_ms: int | None) -> bool:
    if now_ms is None:
        return True
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    return as_of is not None and (today - as_of).days <= MAX_FINZDATA_MACRO_AGE_DAYS


def evaluate_finzdata_macro_scale(
    *,
    macro_snapshot: Mapping[str, Any] | None,
    stress_prob_threshold: float = DEFAULT_STRESS_PROB_THRESHOLD,
    risk_off_threshold: int = DEFAULT_RISK_OFF_THRESHOLD,
    stressed_scale: float = DEFAULT_MACRO_STRESSED_SCALE,
) -> dict[str, Any]:
    """Scale active risk down when FinzData macro stress signals risk-off.

    Fails open (``scale = 1.0``) when ``macro_snapshot`` is missing or lacks both
    finite ``market_stress_prob`` and finite ``risk_off_count``.
    """
    prob_thr = max(0.01, min(1.0, float(stress_prob_threshold)))
    ro_thr = max(1, min(7, int(risk_off_threshold)))
    hi_scale = max(0.0, min(1.0, float(stressed_scale)))

    if not isinstance(macro_snapshot, Mapping):
        return {
            "enabled": True,
            "triggered": False,
            "scale": 1.0,
            "market_stress_prob": None,
            "risk_off_count": None,
            "macro_quadrant": None,
            "stress_prob_threshold": round(prob_thr, 4),
            "risk_off_threshold": ro_thr,
            "reason": "missing_finzdata_macro",
        }

    stress_prob = _parse_finite_float(macro_snapshot.get("market_stress_prob"))
    if stress_prob is not None and not (0.0 <= stress_prob <= 1.0):
        stress_prob = None
    ro_raw = _parse_finite_float(macro_snapshot.get("risk_off_count"))
    risk_off = max(0, min(7, int(ro_raw))) if ro_raw is not None else None
    quad_raw = macro_snapshot.get("macro_quadrant")
    quad = str(quad_raw).strip() if quad_raw else None

    if stress_prob is None and risk_off is None:
        return {
            "enabled": True,
            "triggered": False,
            "scale": 1.0,
            "market_stress_prob": None,
            "risk_off_count": None,
            "macro_quadrant": quad,
            "stress_prob_threshold": round(prob_thr, 4),
            "risk_off_threshold": ro_thr,
            "reason": "missing_finzdata_macro",
        }

    by_scorecard = risk_off is not None and risk_off >= ro_thr
    by_stress_prob = (
        stress_prob is not None
        and stress_prob >= prob_thr
        and (risk_off is None or risk_off >= max(1, ro_thr - 1))
    )
    triggered = by_scorecard or by_stress_prob
    scale = hi_scale if triggered else 1.0
    return {
        "enabled": True,
        "triggered": triggered,
        "scale": round(scale, 4),
        "market_stress_prob": round(stress_prob, 4) if stress_prob is not None else None,
        "risk_off_count": risk_off,
        "macro_quadrant": quad,
        "stress_prob_threshold": round(prob_thr, 4),
        "risk_off_threshold": ro_thr,
        "reason": "macro_stress_derisk" if triggered else "macro_normal",
    }


def read_latest_finzdata_macro(data_root: Path | None, *, now_ms: int | None = None) -> dict[str, Any] | None:
    """Read latest fresh FinzData macro model snapshot from local disk (fail-open, zero network I/O)."""
    if data_root is None:
        return None
    snap_path = Path(data_root) / FINZDATA_MACRO_FILES[0]
    if not snap_path.is_file():
        return None
    try:
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        note_degraded(__name__, "read_finzdata_macro_snapshot", exc)
        return None
    if not isinstance(doc, Mapping):
        return None
    model = doc.get("macro_model")
    if not isinstance(model, Mapping):
        return None
    as_of = _parse_day(model.get("as_of_date") or doc.get("as_of_date"))
    if not _is_fresh(as_of, now_ms):
        return None
    return dict(model)


__all__ = [
    "DEFAULT_MACRO_STRESSED_SCALE",
    "DEFAULT_RISK_OFF_THRESHOLD",
    "DEFAULT_STRESS_PROB_THRESHOLD",
    "FINZDATA_MACRO_FILES",
    "MAX_FINZDATA_MACRO_AGE_DAYS",
    "evaluate_finzdata_macro_scale",
    "read_latest_finzdata_macro",
]
