"""Pure NumPy/Pandas forward-paper signal adapters for CrowdCent ``crowdcent_v1`` tracks.

Strictly isolated (0% capital) and zero ML library imports: consumes pre-generated
CrowdCent parquet predictions mirrored into ``<data_root>/hl_crowdcent/`` (or an
explicit ``HL_CROWDCENT_CACHE_DIR`` env override).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.alpha.forward_paper.crowdcent_catalog import CROWDCENT_FEED_DIR_NAME
from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.io import read_json_safe


def _resolve_feed_dirs(data_root: Path | None) -> list[Path]:
    dirs: list[Path] = []
    if data_root is not None:
        dirs.append(Path(data_root) / CROWDCENT_FEED_DIR_NAME)
    override = env_str("HL_CROWDCENT_CACHE_DIR", "").strip()
    if override:
        dirs.append(Path(override))
    return dirs


def _find_first_file(feed_dirs: list[Path], names: list[str]) -> Path | None:
    for directory in feed_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _available_hl_marks(snapshot: MarketSnapshot) -> dict[str, str]:
    """Map upper-cased coin name to canonical snapshot symbol casing (e.g. ``KPEPE -> kPEPE``)."""
    merged = {**snapshot.hl_all_marks, **snapshot.marks}
    available: dict[str, str] = {}
    for coin, px in merged.items():
        val = float(px)
        if math.isfinite(val) and val > 0.0:
            sym = str(coin)
            available[sym.upper()] = sym
    return available


def _build_dollar_neutral_weights(
    scores: dict[str, float],
    *,
    top_k: int,
    min_k: int,
    max_weight: float,
    target_gross: float,
) -> dict[str, float] | None:
    items = [
        (coin, float(score))
        for coin, score in scores.items()
        if math.isfinite(float(score))
    ]
    if len(items) < 2 * min_k or top_k <= 0 or min_k <= 0:
        return None
    if max_weight <= 0.0 or target_gross <= 0.0:
        return None
    items.sort(key=lambda pair: (pair[1], pair[0]))
    k = min(top_k, len(items) // 2)
    if k < min_k:
        return None
    per_leg_w = min((target_gross / 2.0) / k, max_weight)
    weights: dict[str, float] = {}
    for coin, _ in items[:k]:
        weights[coin] = -per_leg_w
    for coin, _ in items[-k:]:
        weights[coin] = per_leg_w
    return weights


def _parse_utc_timestamp(value: Any) -> tuple[pd.Timestamp | None, bool]:
    """Return ``(utc_timestamp, is_date_only)`` or ``(None, False)`` if unparseable."""
    if value is None:
        return None, False
    text = str(value).strip()
    if not text:
        return None, False
    ts = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(ts):
        return None, False
    is_date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
    if is_date_only:
        return pd.Timestamp(ts).floor("D"), True
    return pd.Timestamp(ts), False


def _extract_meta_release_ts(
    feed_dir: Path,
    meta_files: list[str],
    *,
    expected_slot: int | None = None,
) -> tuple[pd.Timestamp | None, bool, pd.Timestamp | None]:
    """Return ``(inference_ts, inference_is_date_only, action_ts)`` for freshness/causality checks."""
    for name in meta_files:
        meta = read_json_safe(feed_dir / name)
        if not isinstance(meta, dict):
            continue
        if expected_slot is not None and meta.get("slot") is not None:
            if int(meta["slot"]) != expected_slot:
                continue
        raw_receipt = meta.get("receipt")
        receipt: dict[str, Any] = raw_receipt if isinstance(raw_receipt, dict) else {}
        inf_ts: pd.Timestamp | None = None
        inf_date_only = False
        for raw_inf in (meta.get("inference_date"), receipt.get("inference_data_release_date")):
            ts, is_date_only = _parse_utc_timestamp(raw_inf)
            if ts is not None:
                inf_ts, inf_date_only = ts, is_date_only
                break
        action_ts: pd.Timestamp | None = None
        for raw_act in (meta.get("submitted_at_utc"), receipt.get("submitted_at"), meta.get("generated_at_utc")):
            ts, _ = _parse_utc_timestamp(raw_act)
            if ts is not None:
                action_ts = ts
                break
        if inf_ts is not None or action_ts is not None:
            return inf_ts, inf_date_only, action_ts
    return None, False, None


def _extract_scores(df: pd.DataFrame, score_col: str, available: dict[str, str]) -> dict[str, float]:
    numeric = pd.to_numeric(df[score_col], errors="coerce")
    scores: dict[str, float] = {}
    for raw_id, raw_score in zip(df["id"].tolist(), numeric.tolist(), strict=False):
        canonical = available.get(str(raw_id).strip().upper())
        if canonical is None:
            continue
        if raw_score is None or pd.isna(raw_score):
            continue
        score = float(raw_score)
        if math.isfinite(score):
            scores[canonical] = score
    return scores


def _as_of_timestamps(as_of_utc: pd.Timestamp | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    if as_of_utc is None:
        raise ValueError("as_of_utc is required for deterministic forward-paper CrowdCent signals")
    as_of_ts = pd.Timestamp(as_of_utc)
    if as_of_ts.tzinfo is None:
        as_of_ts = as_of_ts.tz_localize("UTC")
    else:
        as_of_ts = as_of_ts.tz_convert("UTC")
    return as_of_ts, as_of_ts.floor("D")


def _compute_slot_submission_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    *,
    as_of_utc: pd.Timestamp | None,
    data_root: Path | None,
) -> dict[str, float] | None:
    params = spec.params
    score_col = str(params.get("score_col", "pred_10d"))
    preferred_files = [str(f) for f in (params.get("preferred_files") or ["submission_slot5.parquet"])]
    meta_files = [str(f) for f in (params.get("meta_files") or ["slot5_meta.json", "last_submission_slot5.json"])]
    max_staleness_days = int(params.get("max_staleness_days", 5))

    path = _find_first_file(_resolve_feed_dirs(data_root), preferred_files)
    if path is None:
        return None
    try:
        df = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        note_degraded(__name__, "read_crowdcent_submission", exc)
        return None
    if df.empty or not {"id", score_col}.issubset(df.columns):
        return None

    as_of_ts, as_of_day = _as_of_timestamps(as_of_utc)
    date_col = "release_date" if "release_date" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is not None:
        days = pd.to_datetime(df[date_col], utc=True, errors="coerce").dt.floor("D")
        valid_days = days[days <= as_of_day].dropna()
        if valid_days.empty:
            return None
        latest_day = valid_days.max()
        if (as_of_day - latest_day).days > max_staleness_days:
            return None
        df = df.loc[days == latest_day]
    else:
        inf_ts, inf_date_only, action_ts = _extract_meta_release_ts(path.parent, meta_files, expected_slot=5)
        if inf_ts is None and action_ts is None:
            action_ts = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
        if inf_ts is not None:
            if inf_date_only:
                if inf_ts > as_of_day or (as_of_day - inf_ts).days > max_staleness_days:
                    return None
            elif inf_ts > as_of_ts or (as_of_ts - inf_ts) > pd.Timedelta(days=max_staleness_days):
                return None
        if action_ts is not None:
            if action_ts > as_of_ts or (as_of_ts - action_ts) > pd.Timedelta(days=max_staleness_days):
                return None

    scores = _extract_scores(df, score_col, _available_hl_marks(snapshot))
    return _build_dollar_neutral_weights(
        scores,
        top_k=int(params.get("top_k", 15)),
        min_k=int(params.get("min_k", 5)),
        max_weight=float(params.get("max_weight", 0.05)),
        target_gross=float(params.get("target_gross", 1.0)),
    )


def _compute_live_metamodel_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    *,
    as_of_utc: pd.Timestamp | None,
    data_root: Path | None,
) -> dict[str, float] | None:
    params = spec.params
    score_col = str(params.get("score_col", "pred_10d"))
    preferred_files = [str(f) for f in (params.get("preferred_files") or ["meta_model_live.parquet", "meta_model.parquet"])]
    max_staleness_days = int(params.get("max_staleness_days", 5))

    path = _find_first_file(_resolve_feed_dirs(data_root), preferred_files)
    if path is None:
        return None
    try:
        df = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        note_degraded(__name__, "read_crowdcent_metamodel", exc)
        return None
    if df.empty or not {"id", score_col}.issubset(df.columns):
        return None
    date_col = "release_date" if "release_date" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        return None

    _as_of_ts, as_of_day = _as_of_timestamps(as_of_utc)
    days = pd.to_datetime(df[date_col], utc=True, errors="coerce").dt.floor("D")
    # Strictly causal: never consume same-day or future meta-model rows.
    valid_days = days[days < as_of_day].dropna()
    if valid_days.empty:
        return None
    latest_day = valid_days.max()
    # Freshness gate: cleanly skips the 3-month-lagged CITIZEN file until Challenger unlocks daily live data.
    if (as_of_day - latest_day).days > max_staleness_days:
        return None

    day_df = df.loc[days == latest_day]
    scores = _extract_scores(day_df, score_col, _available_hl_marks(snapshot))
    return _build_dollar_neutral_weights(
        scores,
        top_k=int(params.get("top_k", 20)),
        min_k=int(params.get("min_k", 5)),
        max_weight=float(params.get("max_weight", 0.04)),
        target_gross=float(params.get("target_gross", 1.0)),
    )


def compute_crowdcent_fp_target_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    uw_tables: dict[str, pd.DataFrame],
    *,
    as_of_utc: pd.Timestamp | None = None,
    data_root: Path | None = None,
) -> dict[str, float] | None:
    """Dispatch CrowdCent forward-paper kernels with strict causality and freshness gates."""
    del regime_df, uw_tables
    if spec.kernel == "cc1_slot_submission":
        return _compute_slot_submission_weights(spec, snapshot, as_of_utc=as_of_utc, data_root=data_root)
    if spec.kernel == "cc1_live_metamodel":
        return _compute_live_metamodel_weights(spec, snapshot, as_of_utc=as_of_utc, data_root=data_root)
    raise ValueError(f"Unknown CrowdCent forward-paper kernel: {spec.kernel!r}")
