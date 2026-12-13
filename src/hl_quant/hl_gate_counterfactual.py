"""Wave 7 P1: Unbiased Counterfactual Gate Dataset & Safe OOS Gate Ablation Engine.

Provides selection-bias-free candidate-signal audit logging, realistic two-leg
fixed-horizon realized outcome simulation, and strictly chronological out-of-sample
(OOS) single-gate marginal ablation with hard-locked immutable safety gates:

1. ``IMMUTABLE_SAFETY_GATES``: ten safety/risk gates that are permanently locked
   (``locked_safety_gate=True``, ``recommendation="KEEP_IMMUTABLE"``) regardless
   of empirical sample statistics.
2. ``SignalAuditRecord`` + ``append_signal_audit_record(log_path, record)``:
   append-only JSONL audit log deduplicated by deterministic
   ``signal_uid = (sleeve, symbol, direction, ts_bucket_ms)``, capturing BOTH
   ``passed=True`` and ``passed=False`` candidate signals uniformly.
3. ``attach_fixed_horizon_outcomes(records, price_funding_lookup, horizons_h=(1.0, 4.0, 24.0))``:
   computes exact realized forward net PnL (bps) simulating BOTH legs'
   executability (maker/taker fees, L2 slippage, funding accrual, basis MTM, and
   leg-2 fill verification with realistic single-leg unwind penalties).
4. ``run_oos_gate_ablation(records, train_frac=0.6, min_oos_samples=15)``:
   enforces a strict chronological IS/OOS split (zero lookahead leakage), evaluates
   single-gate marginal OOS EV and Sharpe impact while keeping all other /
   downstream gates active (zero double-counting of multi-gate rejections), and
   emits bootstrap/SE confidence bounds and institutional verdicts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

IMMUTABLE_SAFETY_GATES: frozenset[str] = frozenset(
    {
        "liquidation_guard",
        "stale_data",
        "oracle_divergence",
        "off_hours_weekend",
        "margin_cap",
        "nav_guard",
        "circuit_breaker",
        "unhedgeable_book",
        "missing_bbo_spread",
        "toxic_asset_blocked",
    }
)

DEFAULT_OUTCOME_HORIZONS_H: tuple[float, ...] = (1.0, 4.0, 24.0)
DEFAULT_BUCKET_MS: int = 3_600_000
HOURS_PER_YEAR: float = 8_760.0
_MAX_FINITE_SHARPE: float = 10.0

VERDICT_KEEP_IMMUTABLE: str = "KEEP_IMMUTABLE"
VERDICT_KEEP_VALUABLE: str = "KEEP_VALUABLE"
VERDICT_CANDIDATE_TUNE: str = "CANDIDATE_TUNE"
VERDICT_CANDIDATE_RELAX: str = "CANDIDATE_RELAX"
VERDICT_INSUFFICIENT_OOS_DATA: str = "INSUFFICIENT_OOS_DATA"


def _sf(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _opt_f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def normalize_gate_name(gate: str) -> str:
    return str(gate or "").strip().lower()


def is_immutable_safety_gate(gate: str) -> bool:
    """Return True if ``gate`` belongs to ``IMMUTABLE_SAFETY_GATES``."""
    return normalize_gate_name(gate) in IMMUTABLE_SAFETY_GATES


def make_signal_uid(
    sleeve: str,
    symbol: str,
    direction: str,
    ts_bucket_ms: int,
) -> str:
    """Build deterministic unique key ``(sleeve, symbol, direction, ts_bucket_ms)``."""
    s = str(sleeve or "").strip().lower()
    sym = str(symbol or "").strip().upper()
    d = str(direction or "").strip().lower()
    return f"{s}|{sym}|{d}|{int(ts_bucket_ms)}"


def _dedup_gate_list(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        norm = normalize_gate_name(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


@dataclass
class SignalAuditRecord:
    """Unbiased candidate-signal audit record logged for BOTH passed and rejected signals."""

    sleeve: str
    symbol: str
    direction: str
    ts_ms: int
    passed: bool
    ts_bucket_ms: int | None = None
    failed_gates: list[str] = field(default_factory=list)
    evaluated_gates: list[str] = field(default_factory=list)
    entry_spread_apr_pct: float = 0.0
    notional_usd: float = 0.0
    venue_leg1: str = "hyperliquid"
    venue_leg2: str = ""
    rt_fee_bps: float = 10.0
    est_slippage_bps: float = 0.0
    leg1_executable: bool = True
    leg2_executable: bool = True
    leg2_fill_prob: float = 1.0
    outcomes_net_pnl_bps: dict[float, float] = field(default_factory=dict)
    outcome_details: dict[float, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    signal_uid: str = ""

    def __post_init__(self) -> None:
        self.sleeve = str(self.sleeve or "").strip().lower()
        self.symbol = str(self.symbol or "").strip().upper()
        self.direction = str(self.direction or "").strip().lower()
        self.ts_ms = int(_sf(self.ts_ms, 0.0))
        if self.ts_bucket_ms is None:
            self.ts_bucket_ms = (self.ts_ms // DEFAULT_BUCKET_MS) * DEFAULT_BUCKET_MS if self.ts_ms > 0 else 0
        else:
            self.ts_bucket_ms = int(_sf(self.ts_bucket_ms, 0.0))
        if self.ts_ms <= 0 and self.ts_bucket_ms > 0:
            self.ts_ms = self.ts_bucket_ms

        self.passed = bool(self.passed)
        self.failed_gates = _dedup_gate_list(self.failed_gates)
        self.evaluated_gates = _dedup_gate_list(self.evaluated_gates)
        if not self.evaluated_gates and self.failed_gates:
            self.evaluated_gates = list(self.failed_gates)

        self.entry_spread_apr_pct = _sf(self.entry_spread_apr_pct, 0.0)
        self.notional_usd = max(0.0, _sf(self.notional_usd, 0.0))
        self.rt_fee_bps = max(0.0, _sf(self.rt_fee_bps, 10.0))
        self.est_slippage_bps = max(0.0, _sf(self.est_slippage_bps, 0.0))
        self.leg1_executable = bool(self.leg1_executable)
        self.leg2_executable = bool(self.leg2_executable)
        self.leg2_fill_prob = min(1.0, max(0.0, _sf(self.leg2_fill_prob, 1.0)))

        # Normalize outcome dicts to float keys
        norm_outcomes: dict[float, float] = {}
        for k, v in (self.outcomes_net_pnl_bps or {}).items():
            hk = _opt_f(k)
            hv = _opt_f(v)
            if hk is not None and hk > 0.0 and hv is not None:
                norm_outcomes[float(hk)] = float(hv)
        self.outcomes_net_pnl_bps = norm_outcomes

        norm_details: dict[float, dict[str, Any]] = {}
        for k, v in (self.outcome_details or {}).items():
            hk = _opt_f(k)
            if hk is not None and hk > 0.0 and isinstance(v, Mapping):
                norm_details[float(hk)] = dict(v)
        self.outcome_details = norm_details

        self.signal_uid = make_signal_uid(self.sleeve, self.symbol, self.direction, self.ts_bucket_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_uid": self.signal_uid,
            "sleeve": self.sleeve,
            "symbol": self.symbol,
            "direction": self.direction,
            "ts_ms": int(self.ts_ms),
            "ts_bucket_ms": int(self.ts_bucket_ms or 0),
            "passed": bool(self.passed),
            "failed_gates": list(self.failed_gates),
            "evaluated_gates": list(self.evaluated_gates),
            "entry_spread_apr_pct": round(self.entry_spread_apr_pct, 4),
            "notional_usd": round(self.notional_usd, 2),
            "venue_leg1": self.venue_leg1,
            "venue_leg2": self.venue_leg2,
            "rt_fee_bps": round(self.rt_fee_bps, 4),
            "est_slippage_bps": round(self.est_slippage_bps, 4),
            "leg1_executable": bool(self.leg1_executable),
            "leg2_executable": bool(self.leg2_executable),
            "leg2_fill_prob": round(self.leg2_fill_prob, 6),
            "outcomes_net_pnl_bps": {str(k): round(v, 6) for k, v in sorted(self.outcomes_net_pnl_bps.items())},
            "outcome_details": {str(k): v for k, v in sorted(self.outcome_details.items())},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SignalAuditRecord:
        return cls(
            sleeve=str(raw.get("sleeve") or ""),
            symbol=str(raw.get("symbol") or ""),
            direction=str(raw.get("direction") or ""),
            ts_ms=int(_sf(raw.get("ts_ms"), 0.0)),
            ts_bucket_ms=int(_sf(raw.get("ts_bucket_ms"), 0.0)) if raw.get("ts_bucket_ms") is not None else None,
            passed=bool(raw.get("passed", False)),
            failed_gates=list(raw.get("failed_gates") or []),
            evaluated_gates=list(raw.get("evaluated_gates") or []),
            entry_spread_apr_pct=_sf(raw.get("entry_spread_apr_pct"), 0.0),
            notional_usd=_sf(raw.get("notional_usd"), 0.0),
            venue_leg1=str(raw.get("venue_leg1") or "hyperliquid"),
            venue_leg2=str(raw.get("venue_leg2") or ""),
            rt_fee_bps=_sf(raw.get("rt_fee_bps"), 10.0),
            est_slippage_bps=_sf(raw.get("est_slippage_bps"), 0.0),
            leg1_executable=bool(raw.get("leg1_executable", True)),
            leg2_executable=bool(raw.get("leg2_executable", True)),
            leg2_fill_prob=_sf(raw.get("leg2_fill_prob"), 1.0),
            outcomes_net_pnl_bps=dict(raw.get("outcomes_net_pnl_bps") or {}),
            outcome_details=dict(raw.get("outcome_details") or {}),
            metadata=dict(raw.get("metadata") or {}),
        )


def _existing_signal_uids(log_path: Path) -> set[str]:
    uids: set[str] = set()
    if not log_path.is_file():
        return uids
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                uid = str(obj.get("signal_uid") or "").strip()
                if not uid:
                    uid = make_signal_uid(
                        str(obj.get("sleeve") or ""),
                        str(obj.get("symbol") or ""),
                        str(obj.get("direction") or ""),
                        int(_sf(obj.get("ts_bucket_ms"), _sf(obj.get("ts_ms"), 0.0))),
                    )
                uids.add(uid)
    except OSError:
        return uids
    return uids


def append_signal_audit_record(
    log_path: Path | str,
    record: SignalAuditRecord | Mapping[str, Any],
) -> bool:
    """Append a candidate-signal audit record to JSONL, deduplicating by ``signal_uid``.

    Logs BOTH ``passed=True`` and ``passed=False`` candidate signals uniformly without
    selection bias. Returns ``True`` if appended or ``False`` if ``signal_uid`` already exists.
    """
    path = Path(log_path)
    rec = record if isinstance(record, SignalAuditRecord) else SignalAuditRecord.from_dict(record)
    seen = _existing_signal_uids(path)
    if rec.signal_uid in seen:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return True


def append_signal_audit_records(
    log_path: Path | str,
    records: Sequence[SignalAuditRecord | Mapping[str, Any]],
) -> int:
    """Batch-append candidate-signal audit records to JSONL, deduplicating by ``signal_uid``."""
    path = Path(log_path)
    seen = _existing_signal_uids(path)
    lines: list[str] = []
    for raw in records:
        rec = raw if isinstance(raw, SignalAuditRecord) else SignalAuditRecord.from_dict(raw)
        if rec.signal_uid in seen:
            continue
        seen.add(rec.signal_uid)
        lines.append(json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
    if not lines:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)
    return len(lines)


def load_signal_audit_records(log_path: Path | str) -> list[SignalAuditRecord]:
    """Load deduplicated ``SignalAuditRecord`` entries from an append-only JSONL audit file."""
    path = Path(log_path)
    if not path.is_file():
        return []
    out: list[SignalAuditRecord] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            rec = SignalAuditRecord.from_dict(obj)
            if rec.signal_uid in seen:
                continue
            seen.add(rec.signal_uid)
            out.append(rec)
    return out


def _resolve_lookup_observation(
    lookup: Callable[[SignalAuditRecord, float], Mapping[str, Any] | None] | Mapping[Any, Any],
    record: SignalAuditRecord,
    horizon_h: float,
) -> Mapping[str, Any] | None:
    if callable(lookup):
        res = lookup(record, horizon_h)
        return res if isinstance(res, Mapping) else None

    if not isinstance(lookup, Mapping):
        return None

    h_f = float(horizon_h)
    h_keys: tuple[Any, ...] = (h_f, int(h_f) if h_f.is_integer() else h_f, str(h_f), f"{int(h_f)}h" if h_f.is_integer() else f"{h_f}h")

    for hk in h_keys:
        for key in (
            (record.signal_uid, hk),
            (record.sleeve, record.symbol, record.direction, record.ts_bucket_ms, hk),
            (record.symbol, record.ts_ms, hk),
            (record.symbol, record.ts_bucket_ms, hk),
        ):
            val = lookup.get(key)
            if isinstance(val, Mapping):
                return val

    nested = lookup.get(record.signal_uid)
    if isinstance(nested, Mapping):
        for hk in h_keys:
            sub = nested.get(hk)
            if isinstance(sub, Mapping):
                return sub
    return None


def _default_leg_signs(direction: str) -> tuple[float, float]:
    d = str(direction or "").strip().lower()
    if d.startswith("long_") or d == "long" or "reverse" in d:
        return 1.0, -1.0
    return -1.0, 1.0


def _simulate_two_leg_horizon_outcome(
    record: SignalAuditRecord,
    horizon_h: float,
    obs: Mapping[str, Any],
    *,
    default_single_leg_unwind_penalty_bps: float = 15.0,
) -> tuple[float, dict[str, Any]]:
    """Simulate realized forward net PnL (bps) across BOTH legs at ``horizon_h``."""
    h = max(0.0, float(horizon_h))
    s1_def, s2_def = _default_leg_signs(record.direction)
    s1 = _sf(obs.get("leg1_sign"), s1_def)
    s2 = _sf(obs.get("leg2_sign"), s2_def)

    # 1. Funding accrual (bps)
    realized_funding_bps = _opt_f(obs.get("realized_funding_bps"))
    if realized_funding_bps is None:
        l1_f = _opt_f(obs.get("leg1_funding_bps"))
        l2_f = _opt_f(obs.get("leg2_funding_bps"))
        if l1_f is not None or l2_f is not None:
            realized_funding_bps = (l1_f or 0.0) + (l2_f or 0.0)
        else:
            apr = _opt_f(obs.get("realized_spread_apr_pct"))
            if apr is None:
                apr = _opt_f(obs.get("avg_spread_apr_pct"))
            if apr is None:
                l1_apr = _opt_f(obs.get("leg1_funding_apr_pct"))
                l2_apr = _opt_f(obs.get("leg2_funding_apr_pct"))
                if l1_apr is not None and l2_apr is not None:
                    # Short perp (-1) receives positive funding (+l1_apr); long perp (+1) pays (-l2_apr)
                    apr = (-s1) * l1_apr + (-s2) * l2_apr
            realized_funding_bps = ((apr or 0.0) * 100.0 / HOURS_PER_YEAR) * h

    # 2. Price / basis MTM (bps) across both legs
    basis_pnl_bps = _opt_f(obs.get("basis_pnl_bps"))
    if basis_pnl_bps is None:
        l1_ret = _opt_f(obs.get("leg1_ret_bps"))
        l2_ret = _opt_f(obs.get("leg2_ret_bps"))
        if l1_ret is not None or l2_ret is not None:
            basis_pnl_bps = (l1_ret or 0.0) + (l2_ret or 0.0)
        else:
            p1_in = _opt_f(obs.get("leg1_entry_px"))
            p1_out = _opt_f(obs.get("leg1_exit_px"))
            p2_in = _opt_f(obs.get("leg2_entry_px"))
            p2_out = _opt_f(obs.get("leg2_exit_px"))
            if (
                p1_in is not None
                and p1_out is not None
                and p2_in is not None
                and p2_out is not None
                and p1_in > 0.0
                and p2_in > 0.0
            ):
                r1 = s1 * ((p1_out - p1_in) / p1_in) * 10_000.0
                r2 = s2 * ((p2_out - p2_in) / p2_in) * 10_000.0
                basis_pnl_bps = r1 + r2
            else:
                basis_pnl_bps = 0.0

    # 3. Round-trip maker/taker fees across BOTH legs (bps)
    l1_fee = _opt_f(obs.get("leg1_rt_fee_bps"))
    l2_fee = _opt_f(obs.get("leg2_rt_fee_bps"))
    if l1_fee is not None or l2_fee is not None:
        leg1_fee_bps = max(0.0, l1_fee or 0.0)
        leg2_fee_bps = max(0.0, l2_fee or 0.0)
        total_fee_bps = leg1_fee_bps + leg2_fee_bps
    elif "leg1_is_maker" in obs or "leg2_is_maker" in obs:
        maker_bps = max(0.0, _sf(obs.get("maker_fee_bps"), 1.5))
        taker_bps = max(0.0, _sf(obs.get("taker_fee_bps"), 4.5))
        leg1_fee_bps = 2.0 * (maker_bps if bool(obs.get("leg1_is_maker", False)) else taker_bps)
        leg2_fee_bps = 2.0 * (maker_bps if bool(obs.get("leg2_is_maker", False)) else taker_bps)
        total_fee_bps = leg1_fee_bps + leg2_fee_bps
    else:
        obs_rt_fee = _opt_f(obs.get("rt_fee_bps"))
        total_fee_bps = max(0.0, obs_rt_fee if obs_rt_fee is not None else record.rt_fee_bps)
        leg1_fee_bps = 0.5 * total_fee_bps
        leg2_fee_bps = 0.5 * total_fee_bps

    # 4. L2 slippage across BOTH legs (bps)
    l1_slip = _opt_f(obs.get("leg1_slippage_bps"))
    l2_slip = _opt_f(obs.get("leg2_slippage_bps"))
    if l1_slip is not None or l2_slip is not None:
        leg1_slip_bps = max(0.0, l1_slip or 0.0)
        leg2_slip_bps = max(0.0, l2_slip or 0.0)
        total_slip_bps = leg1_slip_bps + leg2_slip_bps
    else:
        obs_slip = _opt_f(obs.get("l2_slippage_bps"))
        if obs_slip is None:
            obs_slip = _opt_f(obs.get("est_slippage_bps"))
        total_slip_bps = max(0.0, obs_slip if obs_slip is not None else record.est_slippage_bps)
        leg1_slip_bps = 0.5 * total_slip_bps
        leg2_slip_bps = 0.5 * total_slip_bps

    # 5. Executability & depth-bounded execution across BOTH legs
    raw_l1_exec = obs.get("leg1_filled", obs.get("leg1_executable", record.leg1_executable))
    raw_l2_exec = obs.get("leg2_filled", obs.get("leg2_executable", record.leg2_executable))
    leg1_filled = bool(raw_l1_exec)
    leg2_filled = bool(raw_l2_exec)

    obs_l1_ratio = _opt_f(obs.get("leg1_fill_ratio"))
    if not leg1_filled:
        leg1_fill_ratio = 0.0
    elif obs_l1_ratio is not None:
        leg1_fill_ratio = min(1.0, max(0.0, obs_l1_ratio))
    else:
        leg1_fill_ratio = 1.0

    l1_depth = _opt_f(obs.get("leg1_depth_usd"))
    if l1_depth is not None:
        if l1_depth <= 0.0:
            leg1_fill_ratio = 0.0
            leg1_filled = False
        elif record.notional_usd > 0.0 and l1_depth < record.notional_usd:
            leg1_fill_ratio = min(leg1_fill_ratio, l1_depth / record.notional_usd)

    if leg1_fill_ratio <= 0.0:
        leg1_filled = False

    obs_fill_ratio = _opt_f(obs.get("leg2_fill_ratio"))
    if not leg2_filled:
        leg2_exec_prob = 0.0
    elif obs_fill_ratio is not None:
        leg2_exec_prob = min(1.0, max(0.0, obs_fill_ratio))
    else:
        leg2_exec_prob = min(1.0, max(0.0, record.leg2_fill_prob))

    l2_depth = _opt_f(obs.get("leg2_depth_usd"))
    if l2_depth is not None:
        if l2_depth <= 0.0:
            leg2_exec_prob = 0.0
            leg2_filled = False
            hedged_ratio = 0.0
        elif record.notional_usd > 0.0:
            l2_depth_cap = min(1.0, l2_depth / record.notional_usd)
            hedged_ratio = min(leg1_fill_ratio * leg2_exec_prob, l2_depth_cap)
        else:
            hedged_ratio = leg1_fill_ratio * leg2_exec_prob
    else:
        hedged_ratio = leg1_fill_ratio * leg2_exec_prob

    unmatched_ratio = max(0.0, leg1_fill_ratio - hedged_ratio)
    fill_ratio = (hedged_ratio / leg1_fill_ratio) if leg1_fill_ratio > 0.0 else 0.0
    if hedged_ratio <= 0.0:
        leg2_filled = False

    # 6. Combine hedged portion + realistic single-leg unwind penalty for unhedged leg-2 miss
    if not leg1_filled:
        unexec_pen = max(0.0, _sf(obs.get("unexecutable_penalty_bps"), 0.0))
        net_pnl_bps = -unexec_pen
        single_leg_penalized = False
    else:
        hedged_pnl_bps = realized_funding_bps + basis_pnl_bps - total_fee_bps - total_slip_bps
        unwind_pen_bps = max(
            0.0,
            _sf(obs.get("single_leg_unwind_penalty_bps"), default_single_leg_unwind_penalty_bps),
        )
        scratch_ret_bps = _opt_f(obs.get("leg1_scratch_ret_bps"))
        adverse_scratch_bps = max(0.0, -scratch_ret_bps) if scratch_ret_bps is not None else 0.0
        single_leg_pnl_bps = -(leg1_fee_bps + leg1_slip_bps + unwind_pen_bps + adverse_scratch_bps)

        net_pnl_bps = hedged_ratio * hedged_pnl_bps + unmatched_ratio * single_leg_pnl_bps
        single_leg_penalized = unmatched_ratio > 1e-9

    detail = {
        "horizon_h": h,
        "realized_funding_bps": round(realized_funding_bps, 6),
        "basis_pnl_bps": round(basis_pnl_bps, 6),
        "total_fee_bps": round(total_fee_bps, 6),
        "total_slippage_bps": round(total_slip_bps, 6),
        "leg1_filled": bool(leg1_filled),
        "leg1_fill_ratio": round(leg1_fill_ratio, 6),
        "leg2_filled": bool(leg2_filled),
        "leg2_fill_ratio": round(fill_ratio, 6),
        "hedged_fill_ratio": round(hedged_ratio, 6),
        "unmatched_fill_ratio": round(unmatched_ratio, 6),
        "single_leg_penalized": bool(single_leg_penalized),
        "net_pnl_bps": round(net_pnl_bps, 6),
    }
    return float(net_pnl_bps), detail


def attach_fixed_horizon_outcomes(
    records: Sequence[SignalAuditRecord],
    price_funding_lookup: Callable[[SignalAuditRecord, float], Mapping[str, Any] | None] | Mapping[Any, Any],
    *,
    horizons_h: Sequence[float] = DEFAULT_OUTCOME_HORIZONS_H,
    default_single_leg_unwind_penalty_bps: float = 15.0,
) -> list[SignalAuditRecord]:
    """Attach exact realized forward net PnL (bps) across both legs at fixed horizons.

    Populates ``record.outcomes_net_pnl_bps[h]`` and ``record.outcome_details[h]`` for every
    record and horizon where ``price_funding_lookup`` returns market data. Unexecutable or
    single-leg (leg-2 unfilled/partial) signals are penalized realistically so they cannot
    masquerade as phantom missed alpha.
    """
    clean_h = tuple(sorted({float(h) for h in horizons_h if _sf(h, -1.0) > 0.0}))
    if not clean_h:
        clean_h = DEFAULT_OUTCOME_HORIZONS_H

    out_records = list(records)
    for rec in out_records:
        for h in clean_h:
            obs = _resolve_lookup_observation(price_funding_lookup, rec, h)
            if obs is None:
                continue
            net_pnl_bps, detail = _simulate_two_leg_horizon_outcome(
                rec,
                h,
                obs,
                default_single_leg_unwind_penalty_bps=default_single_leg_unwind_penalty_bps,
            )
            rec.outcomes_net_pnl_bps[h] = round(net_pnl_bps, 6)
            # Late settlement or delayed observations can extend the nominal holding horizon.
            detail["available_at_ms"] = max(
                rec.ts_ms + math.ceil(h * 3_600_000),
                int(_sf(obs.get("available_at_ms"), 0.0)),
                int(_sf(obs.get("evaluated_at_ms"), 0.0)),
            )
            rec.outcome_details[h] = detail
    return out_records


def _compute_sharpe(values: np.ndarray) -> float:
    """Compute finite per-opportunity Sharpe ratio for a 1-D outcome vector."""
    n = int(values.size)
    if n < 2:
        return 0.0
    mean_v = float(np.mean(values))
    std_v = float(np.std(values, ddof=1))
    if std_v <= 1e-12:
        if abs(mean_v) <= 1e-12:
            return 0.0
        return _MAX_FINITE_SHARPE if mean_v > 0.0 else -_MAX_FINITE_SHARPE
    return float(max(-_MAX_FINITE_SHARPE, min(_MAX_FINITE_SHARPE, mean_v / std_v)))


def _group_chronological_clusters(
    timestamps_ms: np.ndarray | None,
    n: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Group observation indices into chronologically ordered timestamp clusters.

    Simultaneous cross-sectional signals sharing the same ``ts_ms`` form an atomic cluster
    so block resampling never splits contemporaneous bets.
    """
    if n <= 0:
        return np.empty(0, dtype=np.int64), []
    if timestamps_ms is None or int(timestamps_ms.size) != n:
        return np.arange(n, dtype=np.int64), [np.asarray([i], dtype=np.int64) for i in range(n)]
    ts_arr = np.asarray(timestamps_ms, dtype=np.int64)
    order = np.argsort(ts_arr, kind="mergesort")
    sorted_ts = ts_arr[order]
    split_pts = np.flatnonzero(sorted_ts[1:] != sorted_ts[:-1]) + 1
    groups = np.split(order, split_pts)
    uniq_ts = np.empty(len(groups), dtype=np.int64)
    for idx, g in enumerate(groups):
        uniq_ts[idx] = ts_arr[g[0]]
    return uniq_ts, list(groups)


def _stationary_bootstrap_cluster_indices(
    n_clusters: int,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    expected_block_len: float | None = None,
) -> np.ndarray:
    """Politis-Romano (1994) stationary block bootstrap over chronological clusters.

    Uses geometric random block lengths (mean ``L``) with circular wrap-around so both
    serial autocorrelation and cross-sectional clustering are preserved without fixed-block
    alternating-sign cancellation artifacts.
    """
    c = int(n_clusters)
    n_boot = max(100, int(n_bootstrap))
    if c <= 1:
        return np.zeros((n_boot, max(1, c)), dtype=np.int64)

    if expected_block_len is None:
        exp_len = max(1.0, min(float(c) / 3.0, float(c) ** (1.0 / 3.0)))
    else:
        exp_len = max(1.0, min(float(c), float(expected_block_len)))
    restart_p = min(1.0, max(1.0 / float(c), 1.0 / exp_len))

    idx = np.empty((n_boot, c), dtype=np.int64)
    idx[:, 0] = rng.integers(0, c, size=n_boot)
    if c > 1:
        restart_mask = rng.random(size=(n_boot, c - 1)) < restart_p
        fresh_starts = rng.integers(0, c, size=(n_boot, c - 1))
        for col in range(1, c):
            prev = idx[:, col - 1]
            cont = (prev + 1) % c
            idx[:, col] = np.where(restart_mask[:, col - 1], fresh_starts[:, col - 1], cont)
    return idx


def _bootstrap_ev_stats(
    blocked_pnls: np.ndarray,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    timestamps_ms: np.ndarray | None = None,
    expected_block_len: float | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(se_bps, ci_low_bps, ci_high_bps, prob_positive)`` via cluster-stationary block bootstrap."""
    k = int(blocked_pnls.size)
    if k == 0:
        return 0.0, 0.0, 0.0, 0.0
    if k == 1:
        v = float(blocked_pnls[0])
        return 0.0, v, v, 1.0 if v > 0.0 else 0.0

    _, clusters = _group_chronological_clusters(timestamps_ms, k)
    c = len(clusters)
    if c == 1:
        # Single timestamp cluster has zero between-cluster degrees of freedom: never emit a
        # zero-width point CI that could falsely certify positive EV from one contemporaneous bar.
        se_single = float(np.std(blocked_pnls, ddof=1)) if k >= 2 else 0.0
        ci_lo_single = min(0.0, float(np.min(blocked_pnls)))
        ci_hi_single = max(0.0, float(np.max(blocked_pnls)))
        return se_single, ci_lo_single, ci_hi_single, 0.0

    c_sums = np.asarray([float(np.sum(blocked_pnls[g])) for g in clusters], dtype=np.float64)
    c_counts = np.asarray([float(g.size) for g in clusters], dtype=np.float64)
    n_boot = max(100, int(n_bootstrap))

    # Conservative envelope over timestamp-clustered Stationary Block Bootstrap and
    # timestamp-clustered bootstrap (L=1): preserves cross-sectional clustering and widens
    # bounds under positive serial dependence without artificially shrinking CIs on short
    # negatively-autocorrelated/alternating sequences.
    block_idx = _stationary_bootstrap_cluster_indices(
        c,
        n_bootstrap=n_boot,
        rng=rng,
        expected_block_len=expected_block_len,
    )
    boot_block = np.sum(c_sums[block_idx], axis=1) / np.maximum(1.0, np.sum(c_counts[block_idx], axis=1))
    se_block = float(np.std(boot_block, ddof=1))
    lo_block = float(np.percentile(boot_block, 2.5))
    hi_block = float(np.percentile(boot_block, 97.5))
    p_block = float(np.mean(boot_block > 0.0))

    if expected_block_len is not None and float(expected_block_len) <= 1.0 + 1e-9:
        return se_block, lo_block, hi_block, p_block

    clust_idx = rng.integers(0, c, size=(n_boot, c))
    boot_clust = np.sum(c_sums[clust_idx], axis=1) / np.maximum(1.0, np.sum(c_counts[clust_idx], axis=1))
    se_clust = float(np.std(boot_clust, ddof=1))
    lo_clust = float(np.percentile(boot_clust, 2.5))
    hi_clust = float(np.percentile(boot_clust, 97.5))
    p_clust = float(np.mean(boot_clust > 0.0))

    mean_obs = float(np.mean(blocked_pnls))
    se = max(se_block, se_clust)
    ci_low = min(lo_block, lo_clust)
    ci_high = max(hi_block, hi_clust)
    prob_pos = min(p_block, p_clust) if mean_obs >= 0.0 else max(p_block, p_clust)
    return se, ci_low, ci_high, prob_pos


def _bootstrap_delta_sharpe_stats(
    base_vec: np.ndarray,
    relax_vec: np.ndarray,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    timestamps_ms: np.ndarray | None = None,
    expected_block_len: float | None = None,
) -> tuple[float, float, float]:
    """Paired cluster-stationary block bootstrap for ``Sharpe(relaxed) - Sharpe(baseline)``."""
    n = int(base_vec.size)
    if n < 2:
        return 0.0, 0.0, 0.0

    _, clusters = _group_chronological_clusters(timestamps_ms, n)
    c = len(clusters)
    if c < 2:
        return 0.0, 0.0, 0.0

    c_counts = np.asarray([float(g.size) for g in clusters], dtype=np.float64)
    b_sums = np.asarray([float(np.sum(base_vec[g])) for g in clusters], dtype=np.float64)
    b_sq_sums = np.asarray([float(np.sum(base_vec[g] * base_vec[g])) for g in clusters], dtype=np.float64)
    r_sums = np.asarray([float(np.sum(relax_vec[g])) for g in clusters], dtype=np.float64)
    r_sq_sums = np.asarray([float(np.sum(relax_vec[g] * relax_vec[g])) for g in clusters], dtype=np.float64)

    def _delta_sharpe_dist(c_idx: np.ndarray) -> np.ndarray:
        tot_n = np.maximum(2.0, np.sum(c_counts[c_idx], axis=1))
        b_mean = np.sum(b_sums[c_idx], axis=1) / tot_n
        r_mean = np.sum(r_sums[c_idx], axis=1) / tot_n
        b_var = np.maximum(0.0, (np.sum(b_sq_sums[c_idx], axis=1) - tot_n * b_mean * b_mean) / (tot_n - 1.0))
        r_var = np.maximum(0.0, (np.sum(r_sq_sums[c_idx], axis=1) - tot_n * r_mean * r_mean) / (tot_n - 1.0))
        b_std = np.sqrt(b_var)
        r_std = np.sqrt(r_var)

        b_sr = np.where(
            b_std > 1e-12,
            np.clip(b_mean / np.where(b_std > 1e-12, b_std, 1.0), -_MAX_FINITE_SHARPE, _MAX_FINITE_SHARPE),
            np.where(np.abs(b_mean) <= 1e-12, 0.0, np.where(b_mean > 0.0, _MAX_FINITE_SHARPE, -_MAX_FINITE_SHARPE)),
        )
        r_sr = np.where(
            r_std > 1e-12,
            np.clip(r_mean / np.where(r_std > 1e-12, r_std, 1.0), -_MAX_FINITE_SHARPE, _MAX_FINITE_SHARPE),
            np.where(np.abs(r_mean) <= 1e-12, 0.0, np.where(r_mean > 0.0, _MAX_FINITE_SHARPE, -_MAX_FINITE_SHARPE)),
        )
        return r_sr - b_sr

    n_boot = max(100, int(n_bootstrap))
    block_idx = _stationary_bootstrap_cluster_indices(
        c,
        n_bootstrap=n_boot,
        rng=rng,
        expected_block_len=expected_block_len,
    )
    d_block = _delta_sharpe_dist(block_idx)
    se_block = float(np.std(d_block, ddof=1))
    lo_block = float(np.percentile(d_block, 2.5))
    hi_block = float(np.percentile(d_block, 97.5))

    if expected_block_len is not None and float(expected_block_len) <= 1.0 + 1e-9:
        return se_block, lo_block, hi_block

    clust_idx = rng.integers(0, c, size=(n_boot, c))
    d_clust = _delta_sharpe_dist(clust_idx)
    se = max(se_block, float(np.std(d_clust, ddof=1)))
    ci_low = min(lo_block, float(np.percentile(d_clust, 2.5)))
    ci_high = max(hi_block, float(np.percentile(d_clust, 97.5)))
    return se, ci_low, ci_high


def _effective_failed_gates(rec: SignalAuditRecord) -> frozenset[str]:
    gates = _dedup_gate_list(rec.failed_gates)
    if gates:
        return frozenset(gates)
    if not rec.passed:
        return frozenset({"unspecified_gate"})
    return frozenset()


def _chronological_is_oos_split(
    records: list[SignalAuditRecord],
    train_frac: float,
    *,
    horizon_h: float = 24.0,
) -> tuple[list[SignalAuditRecord], list[SignalAuditRecord]]:
    """Split records strictly chronologically with zero timestamp-boundary lookahead leakage."""
    ordered = sorted(records, key=lambda r: (r.ts_ms, r.ts_bucket_ms or 0, r.signal_uid))
    n = len(ordered)
    if n == 0:
        return [], []

    unique_ts = sorted({r.ts_ms for r in ordered})
    if len(unique_ts) < 2:
        # Degenerate single-timestamp batch has no temporal holdout: keep all records in IS
        # and leave OOS empty so same-batch cross-sectional rows can never pass as chronological OOS.
        return ordered, []

    frac = min(0.95, max(0.05, _sf(train_frac, 0.6)))
    target_is = frac * n

    # Choose the strict timestamp boundary (max(IS.ts_ms) < min(OOS.ts_ms)) closest to target_is
    counts_by_ts: dict[int, int] = {}
    for rec in ordered:
        counts_by_ts[rec.ts_ms] = counts_by_ts.get(rec.ts_ms, 0) + 1

    best_cut_ts = unique_ts[1]
    best_err = float("inf")
    cum = 0
    for idx in range(len(unique_ts) - 1):
        cum += counts_by_ts[unique_ts[idx]]
        err = abs(cum - target_is)
        if err < best_err:
            best_err = err
            best_cut_ts = unique_ts[idx + 1]

    # Freeze the test set first. At the boundary, event ordering within the same
    # millisecond is unknown, so a label must be fully available strictly before it.
    def available_at(record: SignalAuditRecord) -> int:
        details = record.outcome_details.get(horizon_h, {})
        return max(
            record.ts_ms + math.ceil(horizon_h * 3_600_000),
            int(_sf(details.get("available_at_ms"), 0.0)),
            int(_sf(details.get("evaluated_at_ms"), 0.0)),
        )

    is_recs = [r for r in ordered if r.ts_ms < best_cut_ts and available_at(r) < best_cut_ts]
    oos_recs = [r for r in ordered if r.ts_ms >= best_cut_ts]
    return is_recs, oos_recs


@dataclass(frozen=True)
class GateAblationResult:
    """Out-of-sample single-gate ablation metrics and institutional verdict."""

    gate_name: str
    locked_safety_gate: bool
    verdict: str
    recommendation: str
    total_blocked_is: int
    exclusively_blocked_is: int
    total_blocked_oos: int
    exclusively_blocked_oos: int
    co_blocked_oos: int
    is_blocked_mean_ev_bps: float | None
    oos_blocked_mean_ev_bps: float | None
    oos_marginal_ev_bps: float | None
    oos_delta_total_pnl_bps: float
    oos_baseline_mean_ev_bps: float
    oos_relaxed_mean_ev_bps: float
    oos_baseline_sharpe: float
    oos_relaxed_sharpe: float
    oos_delta_sharpe: float
    ev_se_bps: float
    ev_ci_low_bps: float
    ev_ci_high_bps: float
    sharpe_se: float
    sharpe_ci_low: float
    sharpe_ci_high: float
    prob_relax_positive_ev: float
    is_oos_sign_aligned: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_name": self.gate_name,
            "locked_safety_gate": bool(self.locked_safety_gate),
            "verdict": self.verdict,
            "recommendation": self.recommendation,
            "total_blocked_is": int(self.total_blocked_is),
            "exclusively_blocked_is": int(self.exclusively_blocked_is),
            "total_blocked_oos": int(self.total_blocked_oos),
            "exclusively_blocked_oos": int(self.exclusively_blocked_oos),
            "co_blocked_oos": int(self.co_blocked_oos),
            "is_blocked_mean_ev_bps": (
                round(self.is_blocked_mean_ev_bps, 4) if self.is_blocked_mean_ev_bps is not None else None
            ),
            "oos_blocked_mean_ev_bps": (
                round(self.oos_blocked_mean_ev_bps, 4) if self.oos_blocked_mean_ev_bps is not None else None
            ),
            "oos_marginal_ev_bps": (
                round(self.oos_marginal_ev_bps, 4) if self.oos_marginal_ev_bps is not None else None
            ),
            "oos_delta_total_pnl_bps": round(self.oos_delta_total_pnl_bps, 4),
            "oos_baseline_mean_ev_bps": round(self.oos_baseline_mean_ev_bps, 4),
            "oos_relaxed_mean_ev_bps": round(self.oos_relaxed_mean_ev_bps, 4),
            "oos_baseline_sharpe": round(self.oos_baseline_sharpe, 4),
            "oos_relaxed_sharpe": round(self.oos_relaxed_sharpe, 4),
            "oos_delta_sharpe": round(self.oos_delta_sharpe, 4),
            "ev_se_bps": round(self.ev_se_bps, 4),
            "ev_ci_low_bps": round(self.ev_ci_low_bps, 4),
            "ev_ci_high_bps": round(self.ev_ci_high_bps, 4),
            "sharpe_se": round(self.sharpe_se, 4),
            "sharpe_ci_low": round(self.sharpe_ci_low, 4),
            "sharpe_ci_high": round(self.sharpe_ci_high, 4),
            "prob_relax_positive_ev": round(self.prob_relax_positive_ev, 4),
            "is_oos_sign_aligned": self.is_oos_sign_aligned,
        }


@dataclass(frozen=True)
class GateAblationReport:
    """Full chronological OOS gate ablation report."""

    horizon_h: float
    train_frac: float
    min_oos_samples: int
    total_records: int
    matured_records: int
    is_count: int
    oos_count: int
    is_passed_count: int
    oos_passed_count: int
    is_max_ts_ms: int | None
    oos_min_ts_ms: int | None
    oos_baseline_mean_ev_bps: float
    oos_baseline_sharpe: float
    gates: list[GateAblationResult]
    gates_by_name: dict[str, GateAblationResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_h": self.horizon_h,
            "train_frac": round(self.train_frac, 4),
            "min_oos_samples": int(self.min_oos_samples),
            "total_records": int(self.total_records),
            "matured_records": int(self.matured_records),
            "purged_count": self.matured_records - self.is_count - self.oos_count,
            "is_count": int(self.is_count),
            "oos_count": int(self.oos_count),
            "is_passed_count": int(self.is_passed_count),
            "oos_passed_count": int(self.oos_passed_count),
            "is_max_ts_ms": self.is_max_ts_ms,
            "oos_min_ts_ms": self.oos_min_ts_ms,
            "oos_baseline_mean_ev_bps": round(self.oos_baseline_mean_ev_bps, 4),
            "oos_baseline_sharpe": round(self.oos_baseline_sharpe, 4),
            "gates": [g.to_dict() for g in self.gates],
        }


def run_oos_gate_ablation(
    records: Sequence[SignalAuditRecord | Mapping[str, Any]],
    *,
    train_frac: float = 0.6,
    min_oos_samples: int = 15,
    horizon_h: float = 24.0,
    n_bootstrap: int = 500,
    bootstrap_seed: int = 42,
) -> GateAblationReport:
    """Run strictly chronological OOS sequential single-gate ablation with immutable safety locks.

    Compares the baseline passed OOS signal set against relaxing ONE gate at a time while
    keeping all other / downstream gates active so multi-gate rejections are never
    double-counted. Any gate in ``IMMUTABLE_SAFETY_GATES`` is unconditionally marked
    ``locked_safety_gate=True`` and ``recommendation="KEEP_IMMUTABLE"``.
    """
    # Deduplicate by deterministic signal_uid
    deduped: list[SignalAuditRecord] = []
    seen_uids: set[str] = set()
    for raw in records:
        rec = raw if isinstance(raw, SignalAuditRecord) else SignalAuditRecord.from_dict(raw)
        if rec.signal_uid in seen_uids:
            continue
        seen_uids.add(rec.signal_uid)
        deduped.append(rec)

    eff_horizon = float(horizon_h)
    if not math.isfinite(eff_horizon) or eff_horizon <= 0:
        raise ValueError("horizon_h must be positive and finite")
    matured = [r for r in deduped if eff_horizon in r.outcomes_net_pnl_bps]
    if not matured and deduped:
        # Fall back to largest available horizon if requested horizon was not attached
        available_h = sorted({h for r in deduped for h in r.outcomes_net_pnl_bps.keys()})
        if available_h:
            eff_horizon = available_h[-1]
            matured = [r for r in deduped if eff_horizon in r.outcomes_net_pnl_bps]

    eff_train_frac = min(0.95, max(0.05, _sf(train_frac, 0.6)))
    eff_min_oos = max(1, int(min_oos_samples))

    is_recs, oos_recs = _chronological_is_oos_split(matured, eff_train_frac, horizon_h=eff_horizon)
    is_max_ts = max((r.ts_ms for r in is_recs), default=None)
    oos_min_ts = min((r.ts_ms for r in oos_recs), default=None)

    is_failed = [_effective_failed_gates(r) for r in is_recs]
    oos_failed = [_effective_failed_gates(r) for r in oos_recs]
    is_pnls = np.asarray([r.outcomes_net_pnl_bps[eff_horizon] for r in is_recs], dtype=float)
    oos_pnls = np.asarray([r.outcomes_net_pnl_bps[eff_horizon] for r in oos_recs], dtype=float)
    oos_ts = np.asarray([r.ts_ms for r in oos_recs], dtype=np.int64)

    is_base_mask = np.asarray([len(fg) == 0 for fg in is_failed], dtype=bool)
    oos_base_mask = np.asarray([len(fg) == 0 for fg in oos_failed], dtype=bool)

    is_passed_count = int(np.sum(is_base_mask))
    oos_passed_count = int(np.sum(oos_base_mask))

    oos_base_vec = np.where(oos_base_mask, oos_pnls, 0.0)
    oos_base_mean_ev = float(np.mean(oos_pnls[oos_base_mask])) if oos_passed_count > 0 else 0.0
    oos_base_sharpe = _compute_sharpe(oos_base_vec)

    # Discover all gates referenced across matured records (preserving sorted deterministic order)
    all_gates_set: set[str] = set()
    for fg in is_failed:
        all_gates_set.update(fg)
    for fg in oos_failed:
        all_gates_set.update(fg)
    for rec in matured:
        for g in rec.evaluated_gates:
            all_gates_set.add(normalize_gate_name(g))
    all_gates_set.discard("")
    ordered_gates = sorted(all_gates_set)

    rng = np.random.default_rng(int(bootstrap_seed))
    gate_results: list[GateAblationResult] = []
    gates_by_name: dict[str, GateAblationResult] = {}

    for gate in ordered_gates:
        locked = is_immutable_safety_gate(gate)

        is_tot_mask = np.asarray([gate in fg for fg in is_failed], dtype=bool)
        is_excl_mask = np.asarray([fg == {gate} for fg in is_failed], dtype=bool)
        oos_tot_mask = np.asarray([gate in fg for fg in oos_failed], dtype=bool)
        oos_excl_mask = np.asarray([fg == {gate} for fg in oos_failed], dtype=bool)

        total_blocked_is = int(np.sum(is_tot_mask))
        excl_blocked_is = int(np.sum(is_excl_mask))
        total_blocked_oos = int(np.sum(oos_tot_mask))
        excl_blocked_oos = int(np.sum(oos_excl_mask))
        co_blocked_oos = total_blocked_oos - excl_blocked_oos

        is_blocked_pnls = is_pnls[is_excl_mask]
        oos_blocked_pnls = oos_pnls[oos_excl_mask]

        is_blocked_mean = float(np.mean(is_blocked_pnls)) if excl_blocked_is > 0 else None
        oos_blocked_mean = float(np.mean(oos_blocked_pnls)) if excl_blocked_oos > 0 else None
        oos_delta_total_pnl = float(np.sum(oos_blocked_pnls)) if excl_blocked_oos > 0 else 0.0

        # Relaxing ONLY `gate` admits `oos_base_mask | oos_excl_mask` (downstream gates stay enforced!)
        oos_relax_mask = oos_base_mask | oos_excl_mask
        oos_relax_count = int(np.sum(oos_relax_mask))
        oos_relax_mean_ev = float(np.mean(oos_pnls[oos_relax_mask])) if oos_relax_count > 0 else 0.0

        oos_relax_vec = np.where(oos_relax_mask, oos_pnls, 0.0)
        oos_relax_sharpe = _compute_sharpe(oos_relax_vec)
        oos_delta_sharpe = oos_relax_sharpe - oos_base_sharpe

        excl_oos_ts = oos_ts[oos_excl_mask]
        excl_oos_clusters = int(np.unique(excl_oos_ts).size) if excl_blocked_oos > 0 else 0
        ev_se, ev_ci_lo, ev_ci_hi, prob_pos = _bootstrap_ev_stats(
            oos_blocked_pnls,
            n_bootstrap=n_bootstrap,
            rng=rng,
            timestamps_ms=excl_oos_ts,
        )
        sh_se, sh_ci_lo, sh_ci_hi = _bootstrap_delta_sharpe_stats(
            oos_base_vec,
            oos_relax_vec,
            n_bootstrap=n_bootstrap,
            rng=rng,
            timestamps_ms=oos_ts,
        )

        is_oos_aligned: bool | None = None
        if is_blocked_mean is not None and oos_blocked_mean is not None:
            is_oos_aligned = bool((is_blocked_mean > 0.0) == (oos_blocked_mean > 0.0))

        # Verdict decision hierarchy: safety lock ALWAYS wins over empirical stats;
        # require both >= min_oos_samples and >= 2 independent timestamp clusters.
        min_clusters_req = 2 if eff_min_oos >= 2 else 1
        if locked:
            verdict = VERDICT_KEEP_IMMUTABLE
        elif excl_blocked_oos < eff_min_oos or excl_oos_clusters < min_clusters_req or oos_blocked_mean is None:
            verdict = VERDICT_INSUFFICIENT_OOS_DATA
        elif oos_blocked_mean > 0.0 and ev_ci_lo > 0.0 and oos_delta_sharpe > 0.0:
            verdict = VERDICT_CANDIDATE_RELAX
        elif oos_blocked_mean > 0.0 and (ev_ci_lo > 0.0 or oos_delta_sharpe >= 0.0):
            verdict = VERDICT_CANDIDATE_TUNE
        else:
            verdict = VERDICT_KEEP_VALUABLE

        res = GateAblationResult(
            gate_name=gate,
            locked_safety_gate=locked,
            verdict=verdict,
            recommendation=verdict,
            total_blocked_is=total_blocked_is,
            exclusively_blocked_is=excl_blocked_is,
            total_blocked_oos=total_blocked_oos,
            exclusively_blocked_oos=excl_blocked_oos,
            co_blocked_oos=co_blocked_oos,
            is_blocked_mean_ev_bps=is_blocked_mean,
            oos_blocked_mean_ev_bps=oos_blocked_mean,
            oos_marginal_ev_bps=oos_blocked_mean,
            oos_delta_total_pnl_bps=oos_delta_total_pnl,
            oos_baseline_mean_ev_bps=oos_base_mean_ev,
            oos_relaxed_mean_ev_bps=oos_relax_mean_ev,
            oos_baseline_sharpe=oos_base_sharpe,
            oos_relaxed_sharpe=oos_relax_sharpe,
            oos_delta_sharpe=oos_delta_sharpe,
            ev_se_bps=ev_se,
            ev_ci_low_bps=ev_ci_lo,
            ev_ci_high_bps=ev_ci_hi,
            sharpe_se=sh_se,
            sharpe_ci_low=sh_ci_lo,
            sharpe_ci_high=sh_ci_hi,
            prob_relax_positive_ev=prob_pos,
            is_oos_sign_aligned=is_oos_aligned,
        )
        gate_results.append(res)
        gates_by_name[gate] = res

    return GateAblationReport(
        horizon_h=eff_horizon,
        train_frac=eff_train_frac,
        min_oos_samples=eff_min_oos,
        total_records=len(deduped),
        matured_records=len(matured),
        is_count=len(is_recs),
        oos_count=len(oos_recs),
        is_passed_count=is_passed_count,
        oos_passed_count=oos_passed_count,
        is_max_ts_ms=is_max_ts,
        oos_min_ts_ms=oos_min_ts,
        oos_baseline_mean_ev_bps=oos_base_mean_ev,
        oos_baseline_sharpe=oos_base_sharpe,
        gates=gate_results,
        gates_by_name=gates_by_name,
    )
