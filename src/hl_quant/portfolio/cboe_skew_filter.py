"""Pure D1 Cboe SKEW tail-risk regime filter (Cboe SKEW index > threshold throttle).

Stage 1/2 evidence (812 days, 2024-10..2026-12, strictly causal 1d lag):
  - Unfiltered V5 active blend: APR +6.67%, Sharpe +0.58, MaxDD -12.27%
  - Existing lab_v5_dvol_vrp:   APR +6.31%, Sharpe +0.61, MaxDD -13.90%
  - D1_cboe_skew_gt145 (0.60x): APR +8.68% (+2.02pp), Sharpe +0.98 (+0.40),
                                MaxDD -9.17% (+3.10pp shallower), +9.9 bps/day on losing days.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded

DEFAULT_CBOE_SKEW_THRESHOLD = 145.0
DEFAULT_HIGH_SKEW_SCALE = 0.60


def evaluate_cboe_skew_scale(
    *,
    cboe_skew: float | None,
    skew_threshold: float = DEFAULT_CBOE_SKEW_THRESHOLD,
    high_skew_scale: float = DEFAULT_HIGH_SKEW_SCALE,
) -> dict[str, Any]:
    """Scale active risk when the prior-close Cboe SKEW index exceeds ``skew_threshold``.

    Fails open (``scale = 1.0``) when ``cboe_skew`` is missing or non-finite.
    """
    threshold = float(skew_threshold)
    hi_scale = max(0.0, min(1.0, float(high_skew_scale)))

    skew_val: float | None = None
    if cboe_skew is not None:
        try:
            cand = float(cboe_skew)
            if math.isfinite(cand) and cand > 0.0:
                skew_val = cand
        except (TypeError, ValueError):
            skew_val = None

    if skew_val is None:
        return {
            "enabled": True,
            "triggered": False,
            "scale": 1.0,
            "cboe_skew": None,
            "threshold": round(threshold, 4),
            "reason": "missing_cboe_skew",
        }

    triggered = skew_val > threshold
    scale = hi_scale if triggered else 1.0
    return {
        "enabled": True,
        "triggered": triggered,
        "scale": round(scale, 4),
        "cboe_skew": round(skew_val, 4),
        "threshold": round(threshold, 4),
        "reason": "high_skew_derisk" if triggered else "skew_normal",
    }


def read_latest_cboe_skew(data_root: Path | None) -> float | None:
    """Read the latest finite Cboe SKEW close from local files only (fail-open, zero network I/O)."""
    if data_root is None:
        return None
    root = Path(data_root)
    json_path = root / "cboe_skew.json"
    if json_path.is_file():
        try:
            doc = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                raw = doc.get("cboe_skew")
                if raw is not None and not isinstance(raw, bool):
                    val = float(raw)
                    if math.isfinite(val) and val > 0.0:
                        return val
        except (OSError, ValueError, TypeError) as exc:
            note_degraded(__name__, "read_cboe_skew_json", exc)

    csv_path = root / "cboe" / "SKEW_History.csv"
    if csv_path.is_file():
        try:
            latest: float | None = None
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    raw_val = row.get("CLOSE") or row.get("SKEW")
                    if raw_val is None:
                        continue
                    try:
                        cand = float(raw_val)
                    except ValueError as exc:
                        note_degraded(__name__, "parse_cboe_skew_row", exc)
                        continue
                    if math.isfinite(cand) and cand > 0.0:
                        latest = cand
            return latest
        except OSError as exc:
            note_degraded(__name__, "read_cboe_skew_csv", exc)
            return None
    return None


__all__ = [
    "DEFAULT_CBOE_SKEW_THRESHOLD",
    "DEFAULT_HIGH_SKEW_SCALE",
    "evaluate_cboe_skew_scale",
    "read_latest_cboe_skew",
]
