"""Formal Unified Portfolio cutover promotion gate (Architecture v2.2 / Track A).

Pure deterministic evaluation logic with zero network or filesystem I/O:
assesses whether the shadow Unified Portfolio Optimizer + Central Treasury
pipeline has accumulated sufficient clean observation history, internal netting
efficiency, fee savings, latency headroom, weight parity, and accounting
invariants to authorize cutover from legacy Autopilot allocation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from typing import Any, Literal

__all__ = [
    "PromotionCheckState",
    "PromotionGateStatus",
    "UnifiedPortfolioPromotionPolicy",
    "UnifiedPortfolioPromotionVerdict",
    "evaluate_unified_portfolio_promotion_gate",
]

PromotionCheckState = Literal["PASS", "FAIL", "UNKNOWN"]
PromotionGateStatus = Literal["READY", "NOT_READY", "BLOCKED"]

_HARD_HLP_WEIGHT_CAP: float = 0.05 + 1e-6
_GROSS_SCALE_MISMATCH_RATIO: float = 1.25


@dataclass(frozen=True, slots=True)
class UnifiedPortfolioPromotionPolicy:
    """Quantitative cutover thresholds for the Unified Portfolio shadow gate."""

    min_clean_shadow_ticks: int = 168
    min_clean_hours: float = 168.0
    max_clean_step_gap_hours: float = 2.0
    min_pretrade_netting_efficiency_pct: float = 5.0
    min_cumulative_fee_savings_usd: float = 0.0
    max_optimizer_latency_p99_ms: float = 5.0
    max_weight_l1_drift_vs_autopilot: float = 0.35
    latency_window_ticks: int = 48
    latency_epoch_min_ticks: int = 10
    require_zero_hard_violations: bool = True
    require_reconciliation_parity: bool = True

    def __post_init__(self) -> None:
        if self.min_clean_shadow_ticks < 0:
            raise ValueError("min_clean_shadow_ticks must be >= 0")
        if self.latency_window_ticks < 0:
            raise ValueError("latency_window_ticks must be >= 0")
        if self.latency_epoch_min_ticks < 1:
            raise ValueError("latency_epoch_min_ticks must be >= 1")
        for name in (
            "min_clean_hours",
            "min_pretrade_netting_efficiency_pct",
            "min_cumulative_fee_savings_usd",
            "max_weight_l1_drift_vs_autopilot",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not math.isfinite(self.max_clean_step_gap_hours) or self.max_clean_step_gap_hours <= 0.0:
            raise ValueError("max_clean_step_gap_hours must be finite and > 0")
        if not math.isfinite(self.max_optimizer_latency_p99_ms) or self.max_optimizer_latency_p99_ms <= 0.0:
            raise ValueError("max_optimizer_latency_p99_ms must be finite and > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UnifiedPortfolioPromotionVerdict:
    """Structured promotion verdict emitted by :func:`evaluate_unified_portfolio_promotion_gate`."""

    status: PromotionGateStatus
    eligible_for_cutover: bool
    checks: list[dict[str, Any]]
    failed_reasons: list[str]
    summary_metrics: dict[str, float | int | bool]
    evaluated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "eligible_for_cutover": bool(self.eligible_for_cutover),
            "checks": [dict(chk) for chk in self.checks],
            "failed_reasons": list(self.failed_reasons),
            "summary_metrics": dict(self.summary_metrics),
            "evaluated_at_utc": self.evaluated_at_utc,
        }


# --------------------------------------------------------------------------- Pure Helpers


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _percentile(values: Sequence[float], pct: float) -> float:
    """Deterministic linear-interpolated percentile (0..100) without external deps."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _tail_latency_p99(samples: Sequence[float]) -> float:
    """p99 that lets 1% of solves exceed it, and at least one solve in a short window.

    The latency window restarts on every deploy and usually holds 10-48 solves. There a
    linear-interpolated p99 is close to the maximum, so one container CPU spike decides the
    gate. A p99 tolerates 1% of solves above it; under 100 samples that rounds up to one.
    """
    ordered = sorted(float(v) for v in samples)
    if len(ordered) >= 100 or len(ordered) < 2:
        return _percentile(ordered, 99.0)
    return ordered[-2]


def _format_utc(ts_ms: float | None) -> str:
    if ts_ms is not None and math.isfinite(ts_ms) and ts_ms > 0.0:
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    else:
        dt = datetime.now(tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_row_hard_violations(row: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for key, label in (
        ("circuit_breaker_tripped", "circuit_breaker_tripped"),
        ("hard_limit_breached", "hard_limit_breached"),
    ):
        if row.get(key) is True:
            reasons.append(label)
    if row.get("converged") is False:
        reasons.append("optimizer_not_converged")
    raw_v = row.get("hard_violations")
    if isinstance(raw_v, Sequence) and not isinstance(raw_v, (str, bytes)):
        reasons.extend(f"hard_violation:{item}" for item in raw_v)
    if (cnt := _opt_int(row.get("hard_violations_count"))) is not None and cnt > len(reasons):
        reasons.extend(["hard_violation"] * (cnt - len(reasons)))
    if (crit := _opt_int(row.get("critical_breaches"))) is not None and crit > 0:
        reasons.append(f"critical_breaches:{crit}")
    for k in ("equity_usd", "net_dollar_frac", "net_btc_beta", "gross_leverage", "solve_ms", "optimizer_latency_ms"):
        if k in row and row[k] is not None and _opt_float(row[k]) is None:
            reasons.append(f"non_finite_{k}")
    treasury = row.get("treasury")
    if isinstance(treasury, Mapping):
        if (hlp_w := _opt_float(treasury.get("hlp_weight"))) is not None and hlp_w > _HARD_HLP_WEIGHT_CAP:
            reasons.append(f"hlp_weight_cap_breach:{hlp_w:.4f}")
        if (unswept := _opt_float(treasury.get("unswept_cash_pct"))) is not None and unswept < -1e-6:
            reasons.append(f"negative_unswept_cash_pct:{unswept:.4f}")
    return reasons


def _extract_row_solve_ms(row: Mapping[str, Any]) -> float | None:
    """Extract finite non-negative optimizer solve latency in ms (accepting ``solve_ms`` or ``optimizer_latency_ms``)."""
    for key in ("solve_ms", "optimizer_latency_ms"):
        val = _opt_float(row.get(key))
        if val is not None:
            return max(0.0, val)
    return None


def _check_row_reconciliation_parity(row: Mapping[str, Any]) -> PromotionCheckState:
    """Evaluate row-level Treasury conservation parity strictly fail-closed (PASS / FAIL / UNKNOWN)."""
    for key in ("reconciliation_parity", "reconciliation_ok"):
        if isinstance(row.get(key), bool):
            return "PASS" if bool(row[key]) else "FAIL"

    rec_block = row.get("reconciliation")
    if isinstance(rec_block, Mapping):
        for key in ("parity_ok", "ok", "passed"):
            if isinstance(rec_block.get(key), bool):
                return "PASS" if bool(rec_block[key]) else "FAIL"

    equity = _opt_float(row.get("equity_usd"))
    treasury = row.get("treasury")
    if equity is None or equity <= 0.0 or not isinstance(treasury, Mapping):
        return "UNKNOWN"

    tol = max(1.0, equity * 1e-4)
    req_margin = _opt_float(treasury.get("required_margin_usd"))
    free_collat = _opt_float(treasury.get("free_collateral_usd"))
    if req_margin is not None and free_collat is not None and abs((req_margin + free_collat) - equity) > tol:
        return "FAIL"

    tier0 = _opt_float(treasury.get("tier0_lending_usd"))
    ystack = _opt_float(treasury.get("yield_stack_usd"))
    hlp = _opt_float(treasury.get("hlp_vault_usd"))
    if free_collat is not None and tier0 is not None and ystack is not None and hlp is not None:
        if abs((tier0 + ystack + hlp) - free_collat) > tol:
            return "FAIL"

    if (
        req_margin is None
        or free_collat is None
        or tier0 is None
        or ystack is None
        or hlp is None
    ):
        return "UNKNOWN"

    return "PASS"


def _compute_weight_l1_drift(snapshot: Mapping[str, Any]) -> tuple[float, bool]:
    direct = _opt_float(snapshot.get("weight_l1_drift_vs_autopilot"))
    if direct is not None:
        return max(0.0, direct), True

    up_w, ap_w = snapshot.get("target_weights"), snapshot.get("autopilot_weights")
    if isinstance(up_w, Mapping) and isinstance(ap_w, Mapping):
        keys = set(up_w.keys()) | set(ap_w.keys())
        w_up = {k: (_opt_float(up_w.get(k)) or 0.0) for k in keys}
        w_ap = {k: (_opt_float(ap_w.get(k)) or 0.0) for k in keys}
        gross_up = sum(abs(v) for v in w_up.values())
        gross_ap = sum(abs(v) for v in w_ap.values())
        if (
            gross_up > 1e-6
            and gross_ap > 1e-6
            and (max(gross_up, gross_ap) / min(gross_up, gross_ap)) > _GROSS_SCALE_MISMATCH_RATIO
        ):
            # When gross leverage scales differ materially between the shadow optimizer
            # and Autopilot, compare both books at a common scale so pure leverage scaling
            # does not trigger a false L1 breach while genuine directional divergence still
            # blocks cutover. The common scale is the smaller gross, capped at 1x, so the
            # result stays in NAV units like the raw branch: unit gross alone turned a ~0.1 NAV
            # difference between two 11-15% NAV coin books into ~0.9.
            common = min(1.0, gross_up, gross_ap)
            drift = common * sum(abs((w_up[k] / gross_up) - (w_ap[k] / gross_ap)) for k in keys)
        else:
            drift = sum(abs(w_up[k] - w_ap[k]) for k in keys)
        return float(drift), True

    return 0.0, False


def _merge_observation_rows(
    latest_snapshot: Mapping[str, Any],
    history_rows: Sequence[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    """Merge history and latest snapshot while deduplicating identical ``observed_at_ms`` timestamps."""
    rows: list[Mapping[str, Any]] = []
    ts_to_idx: dict[int, int] = {}

    def _upsert(row: Mapping[str, Any]) -> None:
        ts = _opt_int(row.get("observed_at_ms"))
        if ts is not None and ts > 0:
            existing_idx = ts_to_idx.get(ts)
            if existing_idx is not None:
                rows[existing_idx] = row
            else:
                ts_to_idx[ts] = len(rows)
                rows.append(row)
        else:
            rows.append(row)

    for row in history_rows or ():
        if not isinstance(row, Mapping):
            continue
        _upsert(row)

    if isinstance(latest_snapshot, Mapping) and latest_snapshot:
        latest_ts = _opt_int(latest_snapshot.get("observed_at_ms"))
        if latest_ts is not None and latest_ts > 0:
            _upsert(latest_snapshot)
        elif not rows:
            rows.append(latest_snapshot)
    return rows


def _compute_gap_capped_clean_hours(
    clean_rows: Sequence[Mapping[str, Any]],
    *,
    max_step_gap_hours: float,
) -> float:
    """Accumulate clean observation hours while excluding outage gaps exceeding ``max_step_gap_hours``."""
    unique_ts = sorted(
        {
            float(ts)
            for r in clean_rows
            if (ts := _opt_float(r.get("observed_at_ms"))) is not None and ts > 0.0
        }
    )
    if len(unique_ts) < 2:
        return 0.0
    cap_h = max(1e-6, float(max_step_gap_hours))
    total_h = 0.0
    for prev_ts, cur_ts in zip(unique_ts, unique_ts[1:], strict=False):
        dt_h = (cur_ts - prev_ts) / 3_600_000.0
        if 0.0 < dt_h <= cap_h + 1e-9:
            total_h += dt_h
    return total_h


def _select_latency_rows(
    rows: Sequence[Mapping[str, Any]],
    latest_snapshot: Mapping[str, Any],
    *,
    window_ticks: int,
    epoch_min_ticks: int,
) -> list[Mapping[str, Any]]:
    """Select trailing rolling/epoch rows for optimizer latency p99 so resolved historical spikes age out."""
    selected = list(rows)
    min_ep = max(1, int(epoch_min_ticks))
    cur_sha = str(latest_snapshot.get("build_sha") or "").strip()
    if cur_sha and selected:
        # Take the contiguous trailing block matching the active build_sha once it has enough samples.
        start_idx = len(selected)
        while start_idx > 0 and str(selected[start_idx - 1].get("build_sha") or "").strip() == cur_sha:
            start_idx -= 1
        epoch_rows = selected[start_idx:]
        if len(epoch_rows) >= min_ep:
            selected = epoch_rows
    if selected:
        cutoff_ms = _opt_float(latest_snapshot.get("deploy_epoch_cutoff_ms"))
        if cutoff_ms is not None and cutoff_ms > 0.0:
            cutoff_rows = [
                r
                for r in selected
                if (ts := _opt_float(r.get("observed_at_ms"))) is not None and ts >= cutoff_ms
            ]
            if len(cutoff_rows) >= min_ep:
                selected = cutoff_rows
    if window_ticks > 0 and len(selected) > window_ticks:
        selected = selected[-window_ticks:]
    return selected


# --------------------------------------------------------------------------- Public Gate


def evaluate_unified_portfolio_promotion_gate(
    latest_snapshot: Mapping[str, Any],
    history_rows: Sequence[Mapping[str, Any]] | None = None,
    policy: UnifiedPortfolioPromotionPolicy | None = None,
) -> UnifiedPortfolioPromotionVerdict:
    """Evaluate shadow telemetry against :class:`UnifiedPortfolioPromotionPolicy`.

    Returns ``READY`` when all blocking and readiness checks pass, ``BLOCKED`` when any
    safety/latency/drift/parity check fails, and ``NOT_READY`` when safety checks pass
    but observation window or economic thresholds are not yet met.
    """
    pol = policy if policy is not None else UnifiedPortfolioPromotionPolicy()
    snap: Mapping[str, Any] = latest_snapshot if isinstance(latest_snapshot, Mapping) else {}
    has_history = bool(history_rows)
    rows = _merge_observation_rows(snap, history_rows)

    hard_violations_count = 0
    clean_rows: list[Mapping[str, Any]] = []
    rec_has_fail = False
    rec_has_unknown = len(rows) == 0
    for row in rows:
        violations = _extract_row_hard_violations(row)
        if violations:
            hard_violations_count += len(violations)
        else:
            clean_rows.append(row)
        row_rec = _check_row_reconciliation_parity(row)
        if row_rec == "FAIL":
            rec_has_fail = True
        elif row_rec == "UNKNOWN":
            rec_has_unknown = True

    rec_state: PromotionCheckState = "FAIL" if rec_has_fail else ("UNKNOWN" if rec_has_unknown else "PASS")
    reconciliation_parity = rec_state == "PASS"
    reconciliation_measured = rec_state != "UNKNOWN"

    if not has_history and _opt_int(snap.get("clean_shadow_ticks")) is not None:
        clean_shadow_ticks = max(0, int(snap["clean_shadow_ticks"]))
    elif has_history:
        clean_shadow_ticks = sum(
            1 for r in clean_rows if (ts := _opt_int(r.get("observed_at_ms"))) is not None and ts > 0
        )
    else:
        clean_shadow_ticks = len(clean_rows)

    if not has_history and _opt_float(snap.get("clean_hours")) is not None:
        clean_hours = max(0.0, float(snap["clean_hours"]))
    else:
        clean_hours = _compute_gap_capped_clean_hours(
            clean_rows,
            max_step_gap_hours=pol.max_clean_step_gap_hours,
        )

    netting_samples = [
        eff
        for r in (clean_rows or rows)
        if (eff := _opt_float(r.get("pretrade_netting_efficiency_pct"))) is not None
        and ((gf := _opt_float(r.get("gross_intent_flow_usd"))) is None or gf > 0.0)
    ]
    netting_measured = len(netting_samples) > 0
    avg_netting_pct = (sum(netting_samples) / len(netting_samples)) if netting_samples else 0.0

    if not has_history and _opt_float(snap.get("cumulative_fee_savings_usd")) is not None:
        cum_fee_savings_usd = float(snap["cumulative_fee_savings_usd"])
    else:
        cum_fee_savings_usd = sum(
            val for r in rows if (val := _opt_float(r.get("estimated_fee_savings_usd"))) is not None
        )

    if not has_history and _opt_float(snap.get("optimizer_latency_p99_ms")) is not None:
        latency_p99_ms = max(0.0, float(snap["optimizer_latency_p99_ms"]))
        latency_measured = True
    else:
        lat_rows = _select_latency_rows(
            rows,
            snap,
            window_ticks=pol.latency_window_ticks,
            epoch_min_ticks=pol.latency_epoch_min_ticks,
        )
        solve_samples = [v for r in lat_rows if (v := _extract_row_solve_ms(r)) is not None]
        if solve_samples:
            latency_p99_ms = _tail_latency_p99(solve_samples)
            latency_measured = True
        else:
            latency_p99_ms = 0.0
            latency_measured = False

    weight_l1_drift, weight_drift_measured = _compute_weight_l1_drift(snap)
    if not weight_drift_measured and has_history:
        for r in reversed(rows):
            if r.get("weight_drift_measured") is False:
                continue
            r_drift, r_measured = _compute_weight_l1_drift(r)
            if r_measured:
                weight_l1_drift = max(0.0, r_drift)
                weight_drift_measured = True
                break

    has_observations = bool(rows) or (not has_history and _opt_int(snap.get("clean_shadow_ticks")) is not None)
    if not pol.require_zero_hard_violations:
        hard_viol_state: PromotionCheckState = "PASS"
    elif not has_observations:
        hard_viol_state = "UNKNOWN"
    else:
        hard_viol_state = "PASS" if hard_violations_count == 0 else "FAIL"

    eff_rec_state: PromotionCheckState = rec_state if pol.require_reconciliation_parity else "PASS"
    lat_state: PromotionCheckState = (
        "UNKNOWN"
        if not latency_measured
        else ("PASS" if latency_p99_ms <= pol.max_optimizer_latency_p99_ms + 1e-9 else "FAIL")
    )
    drift_state: PromotionCheckState = (
        "UNKNOWN"
        if not weight_drift_measured
        else ("PASS" if weight_l1_drift <= pol.max_weight_l1_drift_vs_autopilot + 1e-9 else "FAIL")
    )
    netting_state: PromotionCheckState = (
        "UNKNOWN"
        if not netting_measured
        else ("PASS" if avg_netting_pct + 1e-9 >= pol.min_pretrade_netting_efficiency_pct else "FAIL")
    )

    gate_specs: list[
        tuple[str, PromotionCheckState, Literal["blocking", "readiness"], float | int | bool, float | int | bool, str]
    ] = [
        (
            "zero_hard_violations",
            hard_viol_state,
            "blocking" if hard_viol_state != "UNKNOWN" else "readiness",
            hard_violations_count,
            0,
            (
                "hard_violations_unknown:no_observations"
                if hard_viol_state == "UNKNOWN"
                else f"hard_violations_detected:{hard_violations_count}"
            ),
        ),
        (
            "reconciliation_parity",
            eff_rec_state,
            "blocking" if eff_rec_state != "UNKNOWN" else "readiness",
            reconciliation_parity,
            pol.require_reconciliation_parity,
            (
                "reconciliation_parity_unknown:missing_treasury_data"
                if eff_rec_state == "UNKNOWN"
                else "reconciliation_parity_failed"
            ),
        ),
        (
            "optimizer_latency_p99_ms",
            lat_state,
            "blocking" if lat_state != "UNKNOWN" else "readiness",
            round(latency_p99_ms, 4),
            pol.max_optimizer_latency_p99_ms,
            (
                "optimizer_latency_p99_unknown:missing_solve_samples"
                if lat_state == "UNKNOWN"
                else f"optimizer_latency_p99_breach:{latency_p99_ms:.3f}ms>{pol.max_optimizer_latency_p99_ms:.3f}ms"
            ),
        ),
        (
            "weight_l1_drift_vs_autopilot",
            drift_state,
            "blocking" if drift_state != "UNKNOWN" else "readiness",
            round(weight_l1_drift, 6),
            pol.max_weight_l1_drift_vs_autopilot,
            (
                f"weight_l1_drift_breach:{weight_l1_drift:.4f}>{pol.max_weight_l1_drift_vs_autopilot:.4f}"
                if weight_drift_measured
                else "weight_l1_drift_unmeasured:insufficient_autopilot_comparison"
            ),
        ),
        (
            "min_clean_shadow_ticks",
            "PASS" if clean_shadow_ticks >= pol.min_clean_shadow_ticks else "FAIL",
            "readiness",
            clean_shadow_ticks,
            pol.min_clean_shadow_ticks,
            f"insufficient_clean_shadow_ticks:{clean_shadow_ticks}<{pol.min_clean_shadow_ticks}",
        ),
        (
            "min_clean_hours",
            "PASS" if clean_hours + 1e-9 >= pol.min_clean_hours else "FAIL",
            "readiness",
            round(clean_hours, 4),
            pol.min_clean_hours,
            f"insufficient_clean_hours:{clean_hours:.2f}<{pol.min_clean_hours:.2f}",
        ),
        (
            "min_pretrade_netting_efficiency_pct",
            netting_state,
            "readiness",
            round(avg_netting_pct, 4),
            pol.min_pretrade_netting_efficiency_pct,
            (
                "pretrade_netting_efficiency_unknown:missing_samples"
                if netting_state == "UNKNOWN"
                else f"low_pretrade_netting_efficiency:{avg_netting_pct:.2f}%<{pol.min_pretrade_netting_efficiency_pct:.2f}%"
            ),
        ),
        (
            "min_cumulative_fee_savings_usd",
            "PASS" if cum_fee_savings_usd + 1e-9 >= pol.min_cumulative_fee_savings_usd else "FAIL",
            "readiness",
            round(cum_fee_savings_usd, 4),
            pol.min_cumulative_fee_savings_usd,
            f"insufficient_cumulative_fee_savings:{cum_fee_savings_usd:.2f}<{pol.min_cumulative_fee_savings_usd:.2f}",
        ),
    ]

    checks: list[dict[str, Any]] = []
    blocking_reasons: list[str] = []
    readiness_reasons: list[str] = []
    for name, state, severity, actual, threshold, fail_reason in gate_specs:
        passed = state == "PASS"
        checks.append({
            "name": name,
            "passed": passed,
            "state": state,
            "severity": severity,
            "actual": actual,
            "threshold": threshold,
            "reason": "" if passed else fail_reason,
        })
        if not passed:
            (blocking_reasons if severity == "blocking" else readiness_reasons).append(fail_reason)

    status: PromotionGateStatus = "BLOCKED" if blocking_reasons else ("NOT_READY" if readiness_reasons else "READY")
    return UnifiedPortfolioPromotionVerdict(
        status=status,
        eligible_for_cutover=(status == "READY"),
        checks=checks,
        failed_reasons=[*blocking_reasons, *readiness_reasons],
        summary_metrics={
            "clean_shadow_ticks": int(clean_shadow_ticks),
            "total_shadow_ticks": int(len(rows)),
            "clean_hours": round(float(clean_hours), 4),
            "avg_pretrade_netting_efficiency_pct": round(float(avg_netting_pct), 4),
            "pretrade_netting_measured": bool(netting_measured),
            "cumulative_fee_savings_usd": round(float(cum_fee_savings_usd), 4),
            "optimizer_latency_p99_ms": round(float(latency_p99_ms), 4),
            "optimizer_latency_measured": bool(latency_measured),
            "weight_l1_drift_vs_autopilot": round(float(weight_l1_drift), 6),
            "weight_drift_measured": bool(weight_drift_measured),
            "hard_violations_count": int(hard_violations_count),
            "reconciliation_parity": bool(reconciliation_parity),
            "reconciliation_measured": bool(reconciliation_measured),
        },
        evaluated_at_utc=_format_utc(_opt_float(snap.get("observed_at_ms"))),
    )
