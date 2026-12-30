"""Pure-math allocation, correlation pruning, and shrinkage scoring for Promoted Alpha Pool."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hl_quant.hl_promoted_alpha_pool import PromotedAlphaPolicy

_EPS = 1e-12


def _opt_float(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 2:
        return None
    a = xs[-n:]
    b = ys[-n:]
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da <= _EPS or db <= _EPS:
        return None
    return num / (da * db)


def _cosine_sim(wa: Mapping[str, float], wb: Mapping[str, float]) -> float:
    keys = set(wa) & set(wb)
    if not keys:
        return 0.0
    dot = sum(float(wa[k]) * float(wb[k]) for k in sorted(keys))
    na = math.sqrt(sum(float(v) ** 2 for v in wa.values()))
    nb = math.sqrt(sum(float(v) ** 2 for v in wb.values()))
    if na <= _EPS or nb <= _EPS:
        return 0.0
    return dot / (na * nb)


def _tracker_returns(rec: Mapping[str, Any]) -> list[float]:
    raw = rec.get("returns_history") or rec.get("ret_hist") or []
    if not isinstance(raw, list):
        return []
    out: list[float] = []
    for item in raw:
        v = _opt_float(item[1] if isinstance(item, (list, tuple)) and len(item) >= 2 else item)
        if v is not None:
            out.append(v)
    return out


def prune_correlated_models(
    unit_weights_by_model: Mapping[str, Mapping[str, float]],
    tracker_models: Mapping[str, Any],
    *,
    max_pair_return_corr: float = 0.45,
    max_pair_signal_cosine: float = 0.55,
    max_selected: int = 16,
    min_corr_obs: int = 72,
    priority_scores: Mapping[str, float] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Keep the first eligible models. Count only mutually eligible overflow as cap-pruned."""
    ids = list(unit_weights_by_model.keys())
    if not ids:
        return [], {"input_models": 0, "selected_models": 0, "pruned_corr": 0, "pruned_cosine": 0, "pruned_cap": 0}

    cap = max(1, int(max_selected))

    def _rank_key(pid: str) -> tuple[float, float, str]:
        rec = tracker_models.get(pid) if isinstance(tracker_models, Mapping) else None
        if isinstance(rec, Mapping):
            obs = int(_opt_float(rec.get("obs_count")) or 0)
            tstat = _opt_float(rec.get("live_tstat"))
            sharpe = _opt_float(rec.get("live_sharpe"))
            if obs >= min_corr_obs and tstat is not None:
                return (-tstat, -(sharpe or 0.0), pid)
            if obs >= min_corr_obs and sharpe is not None:
                return (0.0, -sharpe, pid)
        prio = float((priority_scores or {}).get(pid, 0.0))
        return (0.0, -prio, pid)

    ranked = sorted(ids, key=_rank_key)
    rets_by_id = {
        pid: _tracker_returns(tracker_models[pid])
        if isinstance(tracker_models, Mapping) and isinstance(tracker_models.get(pid), Mapping)
        else []
        for pid in ranked
    }

    selected: list[str] = []
    pruned_corr = 0
    pruned_cosine = 0

    for pid in ranked:
        w_cand = unit_weights_by_model[pid]
        r_cand = rets_by_id[pid]
        rejected_reason: str | None = None
        for sel in selected:
            r_sel = rets_by_id[sel]
            if len(r_cand) >= min_corr_obs and len(r_sel) >= min_corr_obs:
                corr = _pearson_corr(r_cand, r_sel)
                if corr is not None and abs(corr) > max_pair_return_corr:
                    rejected_reason = "corr"
                    break
            if abs(_cosine_sim(w_cand, unit_weights_by_model[sel])) > max_pair_signal_cosine:
                rejected_reason = "cosine"
                break
        if rejected_reason == "corr":
            pruned_corr += 1
        elif rejected_reason == "cosine":
            pruned_cosine += 1
        else:
            # Continue the same greedy ordering beyond the cap for diagnostics.
            # Twins of an overflow model would still be rejected with a larger cap.
            selected.append(pid)

    if not selected:
        selected = [ranked[0]]
    pruned_cap = max(0, len(selected) - cap)
    selected = selected[:cap]
    return selected, {
        "input_models": len(ids),
        "selected_models": len(selected),
        "pruned_corr": pruned_corr,
        "pruned_cosine": pruned_cosine,
        "pruned_cap": pruned_cap,
    }


def score_models_for_ensemble(
    selected_ids: list[str],
    tracker_models: Mapping[str, Any],
    *,
    min_live_hours: float = 72.0,
    min_obs: int = 24,
) -> dict[str, float]:
    """Shrinkage t-stat weights once a model has >= min_live_hours; flat 1.0 during warmup."""
    scores: dict[str, float] = {}
    for pid in selected_ids:
        rec = tracker_models.get(pid) if isinstance(tracker_models, Mapping) else None
        if isinstance(rec, Mapping):
            hrs = _opt_float(rec.get("live_effective_hours", rec.get("effective_live_hours")))
            if hrs is None:
                hrs = _opt_float(rec.get("live_hours")) or 0.0
            obs = int(_opt_float(rec.get("obs_count")) or 0)
            tstat = _opt_float(rec.get("live_tstat"))
            if hrs >= min_live_hours and obs >= min_obs and tstat is not None:
                scores[pid] = round(max(0.25, min(2.5, 1.0 + max(-0.75, min(1.5, tstat)))), 6)
                continue
        scores[pid] = 1.0
    return scores


def cap_and_normalize_shares(raw_shares: dict[str, float], *, max_share: float) -> dict[str, float]:
    """Normalize positive model scores and enforce ``max_share`` via iterative redistribution."""
    pos = {k: max(0.0, float(v)) for k, v in raw_shares.items() if float(v) > _EPS}
    if not pos:
        return {}
    n = len(pos)
    eff_cap = max(max_share, 1.0 / n + 1e-6) if n < int(math.ceil(1.0 / max(max_share, 1e-6))) else max_share
    shares = {k: v / sum(pos.values()) for k, v in pos.items()}
    for _ in range(10):
        capped = {k: min(v, eff_cap) for k, v in shares.items()}
        excess = 1.0 - sum(capped.values())
        if excess <= 1e-9:
            shares = capped
            break
        free = [k for k, v in capped.items() if v < eff_cap - 1e-9]
        if not free:
            total = sum(capped.values())
            shares = {k: v / total for k, v in capped.items()} if total > _EPS else capped
            break
        free_sum = sum(capped[k] for k in free)
        if free_sum <= _EPS:
            add = excess / len(free)
            for k in free:
                capped[k] += add
        else:
            for k in free:
                capped[k] += excess * (capped[k] / free_sum)
        shares = capped
    total = sum(shares.values())
    return {k: v / total for k, v in shares.items()} if total > _EPS else {}


def cap_direction_shares(
    shares: dict[str, float],
    *,
    directions: Mapping[str, str],
    max_direction_share: float,
    max_share: float,
) -> dict[str, float]:
    """Hold every signal family (direction) to ``max_direction_share`` as well as every model to ``max_share``."""
    if not shares or max_direction_share >= 1.0:
        return shares
    fam = {pid: str(directions.get(pid) or "unknown") for pid in shares}
    n_fam = len(set(fam.values()))
    dir_cap = max(max_direction_share, 1.0 / n_fam + 1e-6)
    out = dict(shares)
    for _ in range(50):
        totals: dict[str, float] = {}
        for pid, w in out.items():
            totals[fam[pid]] = totals.get(fam[pid], 0.0) + w
        over = {d for d, t in totals.items() if t > dir_cap + 1e-9}
        if not over:
            break
        excess = sum(totals[d] - dir_cap for d in sorted(over))
        free = [pid for pid in out if fam[pid] not in over]
        free_sum = sum(out[pid] for pid in free)
        if not free or free_sum <= _EPS:
            return shares
        for pid in out:
            if fam[pid] in over:
                out[pid] *= dir_cap / totals[fam[pid]]
        for pid in free:
            out[pid] += excess * out[pid] / free_sum
        out = cap_and_normalize_shares(out, max_share=max_share)
    totals = {}
    for pid, w in out.items():
        totals[fam[pid]] = totals.get(fam[pid], 0.0) + w
    if any(t > dir_cap + 1e-6 for t in totals.values()):
        return shares
    return out


def select_ensemble(
    candidates: Mapping[str, Mapping[str, float]],
    tracker: Mapping[str, Any],
    policy: PromotedAlphaPolicy,
    *,
    directions: Mapping[str, str],
    priority_scores: Mapping[str, float],
    prune: bool,
) -> tuple[dict[str, float], dict[str, int]]:
    """Apply the correlation filters before weighting the selected models and capping families."""
    if prune:
        selected, summary = prune_correlated_models(
            candidates, tracker, max_pair_return_corr=policy.max_pair_return_corr,
            max_pair_signal_cosine=policy.max_pair_signal_cosine,
            max_selected=policy.max_ensemble_models, priority_scores=priority_scores,
        )
    else:
        selected = list(candidates)[:policy.max_ensemble_models]
        summary = {
            "input_models": len(candidates), "selected_models": len(selected),
            "pruned_corr": 0, "pruned_cosine": 0, "pruned_cap": len(candidates) - len(selected),
        }
    scores = score_models_for_ensemble(selected, tracker)
    shares = cap_direction_shares(
        cap_and_normalize_shares(scores, max_share=policy.max_single_model_share),
        directions=directions, max_direction_share=policy.max_direction_share, max_share=policy.max_single_model_share,
    )
    return shares, summary


def partition_model_counts(models: Any) -> dict[str, int]:
    """Partition ``models`` into disjoint counts summing exactly to ``len(models)``."""
    active = quarantined = retired = capacity_excluded = deferred = inactive_signal = 0
    for row in models:
        status = str(row.get("status") or "active").strip().lower()
        if status == "retired":
            retired += 1
        elif bool(row.get("quarantined")) or status == "quarantined":
            quarantined += 1
        elif bool(row.get("capacity_excluded")):
            capacity_excluded += 1
        elif row.get("deferred_reason") or bool(row.get("budget_deferred")):
            deferred += 1
        elif bool(row.get("active_signal")):
            active += 1
        else:
            inactive_signal += 1
    return {
        "active_models": active,
        "quarantined_models": quarantined,
        "retired_models": retired,
        "capacity_excluded_models": capacity_excluded,
        "deferred_models": deferred,
        "inactive_signal_models": inactive_signal,
    }


def model_count_fields(models: Any, *, include_active: bool = False) -> dict[str, Any]:
    """Return disjoint model counts plus ``models_count_reconciled`` for summary payloads."""
    part = partition_model_counts(models)
    out: dict[str, Any] = {k: v for k, v in part.items() if include_active or k != "active_models"}
    out["models_count_reconciled"] = sum(part.values()) == len(models)
    return out


def apply_display_sharpe_floor(
    models: list[dict[str, Any]],
    *,
    min_hours: float,
) -> list[dict[str, Any]]:
    """Suppress annualized ``live_sharpe`` until a model has ``min_hours`` elapsed."""
    out: list[dict[str, Any]] = []
    for row in models:
        hours = _opt_float(row.get("live_hours")) or 0.0
        if row.get("live_sharpe") is not None and hours < min_hours:
            out.append({**row, "live_sharpe": None})
        else:
            out.append(row)
    return out
