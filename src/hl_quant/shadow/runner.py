"""Config/Code Decoupling, Parallel ShadowRunner, and ForwardJudgePromoter (Architecture v2.2, ADR-002).

Decouples tunable strategy parameters (:class:`ParameterBundle`, :class:`ParameterStore`) from
code deployments (``build_sha``) so parameter tuning and statistical promotion NEVER reset
``Forward Judge`` clean post-deploy observation windows:

1. **Security-Protected Parameter Decoupling:**
   :data:`SECURITY_PROTECTED_KEYS` is an immutable case-insensitive key/substring denylist
   enforced recursively on every :class:`ParameterBundle` construction and deserialization,
   guaranteeing parameter configs can NEVER override ``TESTNET_API_URL``,
   ``HL_ENABLE_TESTNET_EXECUTION``, ``HL_ALLOW_MAINNET_MICRO_EXECUTION``,
   ``require_agent_wallet``, ``manual_ack_required``, ``max_capital_loss_pct``, auth secrets,
   or signing keys.

2. **Parallel Isolated Shadow Execution (:class:`ShadowRunner`):**
   Evaluates 1 production ``control`` bundle alongside 1..N candidate bundles on the exact same
   live L2 book and trade stream using isolated :class:`~hl_quant.execution_core.PaperL2QueueAdapter`
   and :class:`~hl_quant.execution_core.ExecutionCore` instances—experiencing realistic L2 queue
   priority, post-only rejections, partial fills, and concave IOC impact with zero mutation of
   live production state or sibling variants.

3. **Statistical Promotion Gate (:class:`ForwardJudgePromoter`):**
   Evaluates paired excess returns ``d_t = r_cand_t - r_ctrl_t`` against
   :class:`PromotionPolicy` (clean hours, closed trades, Sharpe delta, paired t-stat, max DD
   degradation cap, zero critical invariant breaches) and atomically promotes approved bundles
   in :class:`ParameterStore` while preserving ``build_sha`` and instant rollback history.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from hl_quant.domain.instruments import EligibilityPolicy, InstrumentRegistry
from hl_quant.execution_core import (
    ExecutionCore,
    L2TopBook,
    PaperL2QueueAdapter,
    _PaperRestingOrder,
)
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits

__all__ = [
    "CONTROL_VARIANT_ID",
    "SECURITY_PROTECTED_KEYS",
    "SignalCallback",
    "ParameterBundle",
    "ParameterStore",
    "VariantMetrics",
    "ShadowRunner",
    "PromotionPolicy",
    "PromotionDecision",
    "ForwardJudgePromoter",
]

CONTROL_VARIANT_ID: str = "control"

SECURITY_PROTECTED_KEYS: frozenset[str] = frozenset(
    {
        "testnet_api_url",
        "api_url",
        "base_url",
        "hl_enable_testnet_execution",
        "enable_testnet_execution",
        "hl_allow_mainnet_micro_execution",
        "require_agent_wallet",
        "manual_ack_required",
        "max_capital_loss_pct",
        "hl_auth_secret",
        "hl_admin_wallets",
        "hl_metrics_bearer_token",
        "private_key",
        "account_address",
    }
)


# --------------------------------------------------------------------------- Atomic JSON & Validation Helpers


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file and ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write strict JSON (forbidding NaN/Infinity) to ``path``."""
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _is_security_protected_key(key: str) -> bool:
    norm = key.strip().lower()
    if norm in SECURITY_PROTECTED_KEYS:
        return True
    return any(protected in norm for protected in SECURITY_PROTECTED_KEYS)


def _validate_and_copy_param_value(val: Any, path: str) -> Any:
    """Recursively validate security keys, finiteness, and JSON-safety while deep-copying."""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"non_finite_parameter:{path}")
        return fval
    if isinstance(val, Mapping):
        out_dict: dict[str, Any] = {}
        for k, v in val.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"invalid_parameter_key:{path}:{k!r}")
            if _is_security_protected_key(k):
                raise ValueError(f"security_protected_parameter:{k}")
            child_path = f"{path}.{k}" if path else k
            out_dict[k] = _validate_and_copy_param_value(v, child_path)
        return out_dict
    if isinstance(val, (list, tuple)):
        return [_validate_and_copy_param_value(item, f"{path}[{idx}]") for idx, item in enumerate(val)]
    raise ValueError(f"unsupported_parameter_type:{path}:{type(val).__name__}")


def _compute_paired_tstat(control_rets: list[float], candidate_rets: list[float]) -> float:
    """Compute paired t-statistic for ``d_t = r_cand_t - r_ctrl_t`` with safe zero-variance handling."""
    n = min(len(control_rets), len(candidate_rets))
    if n < 2:
        return 0.0
    ctrl_arr = np.asarray(control_rets[:n], dtype=np.float64)
    cand_arr = np.asarray(candidate_rets[:n], dtype=np.float64)
    diff = cand_arr - ctrl_arr
    mean_d = float(np.mean(diff))
    if not math.isfinite(mean_d):
        return 0.0
    std_d = float(np.std(diff, ddof=1))
    if not math.isfinite(std_d) or std_d <= 1e-15:
        if abs(mean_d) <= 1e-15:
            return 0.0
        # Strictly constant non-zero outperformance/underperformance on every tick:
        # return a large finite t-stat preserving sign while staying JSON-safe.
        return math.copysign(100.0, mean_d)
    tstat = mean_d / (std_d / math.sqrt(float(n)))
    return float(tstat) if math.isfinite(tstat) else 0.0


def _compute_guarded_sharpe_delta(
    ctrl: VariantMetrics, cand: VariantMetrics, ctrl_rets: list[float], cand_rets: list[float]
) -> tuple[float, bool]:
    """Return ``(sharpe_delta, ready)`` requiring >=72h clean observation and >=30 non-zero ticks."""
    if min(ctrl.clean_hours, cand.clean_hours) + 1e-9 < 72.0:
        return 0.0, False
    nz_ctrl = sum(1 for r in ctrl_rets if math.isfinite(r) and abs(r) > 1e-12)
    nz_cand = sum(1 for r in cand_rets if math.isfinite(r) and abs(r) > 1e-12)
    if max(nz_ctrl, nz_cand) < 30:
        return 0.0, False
    return cand.sharpe - ctrl.sharpe, True


# --------------------------------------------------------------------------- 1. ParameterBundle & ParameterStore


@dataclass(frozen=True)
class ParameterBundle:
    """Immutable, security-validated strategy parameter bundle decoupled from ``build_sha``."""

    strategy_id: str
    config_version: str
    params: dict[str, Any]
    description: str = ""
    created_at_ms: int = 0
    build_sha: str = ""

    def __post_init__(self) -> None:
        sid = str(self.strategy_id or "").strip()
        if not sid:
            raise ValueError("strategy_id must be a non-empty string")
        cver = str(self.config_version or "").strip()
        if not cver:
            raise ValueError("config_version must be a non-empty string")
        if not isinstance(self.params, Mapping):
            raise TypeError(f"params must be a mapping, got {type(self.params).__name__}")

        clean_params = _validate_and_copy_param_value(self.params, "")
        object.__setattr__(self, "strategy_id", sid)
        object.__setattr__(self, "config_version", cver)
        object.__setattr__(self, "params", clean_params)
        object.__setattr__(self, "description", str(self.description or ""))
        object.__setattr__(self, "created_at_ms", int(self.created_at_ms))
        object.__setattr__(self, "build_sha", str(self.build_sha or ""))

    @property
    def config_sha256(self) -> str:
        """Deterministic 16-hex-char SHA-256 fingerprint of ``strategy_id`` and ``params``."""
        canonical = json.dumps(
            {"strategy_id": self.strategy_id, "params": self.params},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "config_version": self.config_version,
            "config_sha256": self.config_sha256,
            "params": _validate_and_copy_param_value(self.params, ""),
            "description": self.description,
            "created_at_ms": self.created_at_ms,
            "build_sha": self.build_sha,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParameterBundle:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for ParameterBundle, got {type(data).__name__}")
        return cls(
            strategy_id=str(data["strategy_id"]),
            config_version=str(data["config_version"]),
            params=dict(data.get("params") or {}),
            description=str(data.get("description") or ""),
            created_at_ms=int(data.get("created_at_ms") or 0),
            build_sha=str(data.get("build_sha") or ""),
        )


SignalCallback = Callable[[ParameterBundle, dict[str, L2TopBook], dict[str, float], int], dict[str, float]]


class ParameterStore:
    """Atomic file-backed store for active parameter bundles and instant rollback history.

    Persists state under ``data_root / "hl_shadow" / "params"``:
    - ``active_params.json``: current active :class:`ParameterBundle` per ``strategy_id``.
    - ``history.jsonl``: versioned chronological audit log enabling instant rollback without
      modifying ``build_sha``.
    """

    def __init__(self, data_root: Path | str) -> None:
        self.data_root: Path = Path(data_root)
        self.params_dir: Path = self.data_root / "hl_shadow" / "params"
        self.active_path: Path = self.params_dir / "active_params.json"
        self.history_path: Path = self.params_dir / "history.jsonl"

    def _load_active_map(self) -> dict[str, dict[str, Any]]:
        if not self.active_path.is_file():
            return {}
        raw = json.loads(self.active_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        strategies = raw.get("strategies")
        if isinstance(strategies, dict):
            return {str(k): dict(v) for k, v in strategies.items() if isinstance(v, Mapping)}
        return {}

    def _save_active_map(self, active_map: dict[str, dict[str, Any]], *, ts_ms: int) -> None:
        payload = {
            "updated_at_ms": int(ts_ms),
            "strategies": active_map,
        }
        _atomic_write_json(self.active_path, payload)

    def _read_all_history(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for raw_line in self.history_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                records.append(item)
        return records

    def _append_history_entry(self, entry: dict[str, Any]) -> None:
        existing_text = self.history_path.read_text(encoding="utf-8") if self.history_path.is_file() else ""
        if existing_text and not existing_text.endswith("\n"):
            existing_text += "\n"
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        _atomic_write_text(self.history_path, existing_text + line)

    def get_active(self, strategy_id: str) -> ParameterBundle | None:
        """Return the currently active validated :class:`ParameterBundle`, or ``None`` if unset."""
        sid = str(strategy_id or "").strip()
        if not sid:
            return None
        active_map = self._load_active_map()
        raw_bundle = active_map.get(sid)
        if raw_bundle is None:
            return None
        return ParameterBundle.from_dict(raw_bundle)

    def set_active(
        self,
        bundle: ParameterBundle,
        *,
        reason: str = "init",
        now_ms: int | None = None,
    ) -> ParameterBundle:
        """Atomically persist ``bundle`` as active for ``bundle.strategy_id`` and record history."""
        if not isinstance(bundle, ParameterBundle):
            raise TypeError(f"bundle must be a ParameterBundle, got {type(bundle).__name__}")
        # Re-validate in case internal dict was mutated externally via direct reference.
        validated = ParameterBundle(
            strategy_id=bundle.strategy_id,
            config_version=bundle.config_version,
            params=bundle.params,
            description=bundle.description,
            created_at_ms=bundle.created_at_ms,
            build_sha=bundle.build_sha,
        )
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        if validated.created_at_ms <= 0:
            validated = replace(validated, created_at_ms=ts_now)

        active_map = self._load_active_map()
        prev_raw = active_map.get(validated.strategy_id)
        prev_bundle = ParameterBundle.from_dict(prev_raw) if prev_raw is not None else None

        active_map[validated.strategy_id] = validated.to_dict()
        self._save_active_map(active_map, ts_ms=ts_now)
        self._append_history_entry(
            {
                "event": "set_active",
                "strategy_id": validated.strategy_id,
                "config_version": validated.config_version,
                "config_sha256": validated.config_sha256,
                "previous_config_version": prev_bundle.config_version if prev_bundle is not None else None,
                "previous_config_sha256": prev_bundle.config_sha256 if prev_bundle is not None else None,
                "build_sha": validated.build_sha,
                "reason": str(reason or "init"),
                "ts_ms": ts_now,
                "bundle": validated.to_dict(),
            }
        )
        return validated

    def rollback(
        self,
        strategy_id: str,
        *,
        reason: str = "rollback",
        now_ms: int | None = None,
    ) -> ParameterBundle:
        """Atomically roll back ``strategy_id`` to its previous ``config_version`` without changing ``build_sha``."""
        sid = str(strategy_id or "").strip()
        if not sid:
            raise ValueError("strategy_id must be a non-empty string")
        active = self.get_active(sid)
        if active is None:
            raise ValueError(f"No active parameter bundle found for strategy_id={sid!r}")

        stack: list[ParameterBundle] = []
        for entry in self.list_history(sid):
            ev = str(entry.get("event") or "")
            raw_b = entry.get("bundle")
            if ev == "set_active" and isinstance(raw_b, Mapping):
                stack.append(ParameterBundle.from_dict(raw_b))
            elif ev == "rollback" and len(stack) > 1:
                stack.pop()

        if len(stack) < 2:
            raise ValueError(f"No previous parameter version to rollback for strategy_id={sid!r}")

        prev_bundle = stack[-2]
        # Preserve current deployed build_sha so config rollback never mutates deploy epoch metadata.
        preserved_build_sha = active.build_sha if active.build_sha else prev_bundle.build_sha
        restored = replace(prev_bundle, build_sha=preserved_build_sha)
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)

        active_map = self._load_active_map()
        active_map[sid] = restored.to_dict()
        self._save_active_map(active_map, ts_ms=ts_now)
        self._append_history_entry(
            {
                "event": "rollback",
                "strategy_id": sid,
                "config_version": restored.config_version,
                "config_sha256": restored.config_sha256,
                "previous_config_version": active.config_version,
                "previous_config_sha256": active.config_sha256,
                "build_sha": restored.build_sha,
                "reason": str(reason or "rollback"),
                "ts_ms": ts_now,
                "bundle": restored.to_dict(),
            }
        )
        return restored

    def list_history(self, strategy_id: str) -> list[dict[str, Any]]:
        """Return chronological history records for ``strategy_id``."""
        sid = str(strategy_id or "").strip()
        if not sid:
            return []
        return [rec for rec in self._read_all_history() if str(rec.get("strategy_id") or "") == sid]


# --------------------------------------------------------------------------- 2. Parallel ShadowRunner


@dataclass(frozen=True, slots=True)
class VariantMetrics:
    """Point-in-time performance and invariant metrics for one shadow variant."""

    variant_id: str
    config_version: str
    config_sha256: str
    ticks: int
    clean_hours: float
    initial_equity_usd: float
    equity_usd: float
    net_return_pct: float
    sharpe: float
    sortino: float
    max_drawdown_pct: float
    total_turnover_usd: float
    total_fees_usd: float
    fills_count: int
    closed_trades_count: int
    critical_invariant_breaches: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "config_version": self.config_version,
            "config_sha256": self.config_sha256,
            "ticks": self.ticks,
            "clean_hours": round(self.clean_hours, 6),
            "initial_equity_usd": round(self.initial_equity_usd, 6),
            "equity_usd": round(self.equity_usd, 6),
            "net_return_pct": round(self.net_return_pct, 6),
            "sharpe": round(self.sharpe, 6),
            "sortino": round(self.sortino, 6),
            "max_drawdown_pct": round(self.max_drawdown_pct, 6),
            "total_turnover_usd": round(self.total_turnover_usd, 6),
            "total_fees_usd": round(self.total_fees_usd, 6),
            "fills_count": self.fills_count,
            "closed_trades_count": self.closed_trades_count,
            "critical_invariant_breaches": self.critical_invariant_breaches,
        }


@dataclass(slots=True)
class _ShadowVariantState:
    variant_id: str
    bundle: ParameterBundle
    adapter: PaperL2QueueAdapter
    core: ExecutionCore
    initial_equity_usd: float
    high_water_mark_usd: float
    last_equity_usd: float
    max_drawdown_pct: float = 0.0
    total_turnover_usd: float = 0.0
    closed_trades_count: int = 0
    critical_invariant_breaches: int = 0
    ticks: int = 0
    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    clean_elapsed_ms: int = 0
    processed_fills_idx: int = 0
    tracked_positions: dict[str, float] | None = None
    returns: list[tuple[int, float]] | None = None

    def __post_init__(self) -> None:
        if self.tracked_positions is None:
            self.tracked_positions = {}
        if self.returns is None:
            self.returns = []


class ShadowRunner:
    """Runs 1 production ``control`` bundle + 1..N candidate bundles in parallel on identical live ticks.

    Every variant owns an isolated :class:`PaperL2QueueAdapter` and :class:`ExecutionCore` instance
    so shadow variants experience realistic L2 queue priority, post-only rejections, partial fills,
    and concave IOC impact while remaining strictly unable to mutate production state or each other.
    """

    def __init__(
        self,
        *,
        control_bundle: ParameterBundle,
        candidate_bundles: list[ParameterBundle],
        signal_fn: SignalCallback,
        meta: dict[str, AssetSpec],
        initial_equity_usd: float = 100_000.0,
        maker_fee_bps: float = 1.5,
        taker_fee_bps: float = 4.5,
        registry: InstrumentRegistry | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
        risk_limits: RiskLimits | None = None,
    ) -> None:
        if not isinstance(control_bundle, ParameterBundle):
            raise TypeError(f"control_bundle must be a ParameterBundle, got {type(control_bundle).__name__}")
        if not candidate_bundles:
            raise ValueError("candidate_bundles must contain at least one ParameterBundle")
        if not callable(signal_fn):
            raise TypeError("signal_fn must be callable")
        eq = float(initial_equity_usd)
        if not math.isfinite(eq) or eq <= 0.0:
            raise ValueError(f"initial_equity_usd must be finite and positive, got {initial_equity_usd!r}")

        self.control_bundle: ParameterBundle = control_bundle
        self.signal_fn: SignalCallback = signal_fn
        self.meta: dict[str, AssetSpec] = dict(meta)
        self.initial_equity_usd: float = eq
        self.maker_fee_bps: float = max(0.0, float(maker_fee_bps))
        self.taker_fee_bps: float = max(0.0, float(taker_fee_bps))
        self.registry: InstrumentRegistry | None = registry
        self.eligibility_policy: EligibilityPolicy | None = eligibility_policy
        self.risk_limits: RiskLimits = risk_limits if risk_limits is not None else RiskLimits()

        self._variants: dict[str, _ShadowVariantState] = {}
        self._candidate_ids: list[str] = []
        self._step_seq: int = 0
        self._last_ts_ms: int | None = None

        self._register_variant(CONTROL_VARIANT_ID, control_bundle)
        for idx, cand in enumerate(candidate_bundles):
            if not isinstance(cand, ParameterBundle):
                raise TypeError(f"candidate_bundles[{idx}] must be a ParameterBundle, got {type(cand).__name__}")
            if cand.strategy_id != control_bundle.strategy_id:
                raise ValueError(
                    f"candidate strategy_id={cand.strategy_id!r} does not match control strategy_id={control_bundle.strategy_id!r}"
                )
            cid = self._allocate_candidate_id(cand, idx)
            self._register_variant(cid, cand)
            self._candidate_ids.append(cid)

    def _allocate_candidate_id(self, bundle: ParameterBundle, idx: int) -> str:
        base = bundle.config_version
        if base != CONTROL_VARIANT_ID and base not in self._variants:
            return base
        disambig = f"{base}__{bundle.config_sha256[:6]}"
        if disambig != CONTROL_VARIANT_ID and disambig not in self._variants:
            return disambig
        return f"candidate_{idx}_{bundle.config_sha256[:6]}"

    def _register_variant(self, variant_id: str, bundle: ParameterBundle) -> None:
        adapter = PaperL2QueueAdapter(
            initial_equity_usd=self.initial_equity_usd,
            maker_fee_bps=self.maker_fee_bps,
            taker_fee_bps=self.taker_fee_bps,
            meta=dict(self.meta),
            strategy_id=f"{bundle.strategy_id}:{variant_id}",
        )
        core = ExecutionCore(
            adapter=adapter,
            registry=self.registry,
            eligibility_policy=self.eligibility_policy,
            strategy_id=f"{bundle.strategy_id}:{variant_id}",
            namespace=f"shadow_{variant_id}",
        )
        self._variants[variant_id] = _ShadowVariantState(
            variant_id=variant_id,
            bundle=bundle,
            adapter=adapter,
            core=core,
            initial_equity_usd=self.initial_equity_usd,
            high_water_mark_usd=self.initial_equity_usd,
            last_equity_usd=self.initial_equity_usd,
        )

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(self._candidate_ids)

    @property
    def variant_ids(self) -> tuple[str, ...]:
        return tuple(self._variants.keys())

    def _require_variant(self, variant_id: str) -> _ShadowVariantState:
        st = self._variants.get(variant_id)
        if st is None:
            raise KeyError(f"Unknown shadow variant_id={variant_id!r}; known={sorted(self._variants)}")
        return st

    def get_bundle(self, variant_id: str) -> ParameterBundle:
        return self._require_variant(variant_id).bundle

    def get_adapter(self, variant_id: str) -> PaperL2QueueAdapter:
        return self._require_variant(variant_id).adapter

    def get_core(self, variant_id: str) -> ExecutionCore:
        return self._require_variant(variant_id).core

    @staticmethod
    def _ingest_new_fills(state: _ShadowVariantState) -> None:
        """Update turnover and closed-trade counts for any fills added since last check."""
        fills = state.adapter.fills
        tracked = state.tracked_positions
        assert tracked is not None
        while state.processed_fills_idx < len(fills):
            fill = fills[state.processed_fills_idx]
            state.processed_fills_idx += 1
            try:
                px = float(fill.get("px", 0.0))
                sz = float(fill.get("sz", 0.0))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0):
                continue
            state.total_turnover_usd += abs(px * sz)
            coin = str(fill.get("coin") or "")
            side_raw = str(fill.get("side") or "").strip().upper()
            signed_fill = sz if side_raw in {"B", "BUY"} else -sz
            old_sz = tracked.get(coin, 0.0)
            new_sz = old_sz + signed_fill
            if abs(old_sz) > 1e-12:
                crossed_or_flat = (
                    abs(new_sz) <= 1e-12
                    or (old_sz > 0.0 and new_sz < -1e-12)
                    or (old_sz < 0.0 and new_sz > 1e-12)
                )
                if crossed_or_flat:
                    state.closed_trades_count += 1
            if abs(new_sz) <= 1e-12:
                tracked.pop(coin, None)
            else:
                tracked[coin] = new_sz

    def step(
        self,
        books: dict[str, L2TopBook],
        *,
        trades_by_coin: dict[str, list[dict[str, Any]]] | None = None,
        ts_ms: int,
        critical_breaches_by_variant: dict[str, int] | None = None,
        max_step_gap_ms: int | None = None,
    ) -> dict[str, float]:
        """Advance control and all candidate variants by one synchronized market tick."""
        ts_now = int(ts_ms)
        if ts_now < 0:
            raise ValueError(f"ts_ms must be non-negative, got {ts_ms!r}")
        if self._last_ts_ms is not None and ts_now < self._last_ts_ms:
            raise ValueError(f"ts_ms must be non-decreasing ({ts_now} < {self._last_ts_ms})")

        self._step_seq += 1
        self._last_ts_ms = ts_now

        bbo: dict[str, tuple[float, float, int]] = {}
        for coin, book in books.items():
            if book.best_bid > 0.0 and book.best_ask >= book.best_bid:
                obs_ms = int(book.ts_ms) if int(book.ts_ms) > 0 else ts_now
                bbo[coin] = (float(book.best_bid), float(book.best_ask), obs_ms)

        equities: dict[str, float] = {}
        for vid, state in self._variants.items():
            if critical_breaches_by_variant and vid in critical_breaches_by_variant:
                delta_b = int(critical_breaches_by_variant[vid])
                if delta_b < 0:
                    raise ValueError(f"critical breach count must be non-negative for {vid!r}, got {delta_b}")
                state.critical_invariant_breaches += delta_b

            # 1. Feed identical market books and causal trade prints into isolated L2 adapter.
            state.adapter.update_books(books)
            if trades_by_coin:
                for coin, trades in trades_by_coin.items():
                    if trades:
                        state.adapter.advance_trades(coin, trades, ts_ms=ts_now)
            self._ingest_new_fills(state)

            # 2. Evaluate strategy signal on fresh defensive copies of books & positions.
            account = state.adapter.fetch_account(ts_ms=ts_now)
            raw_targets = self.signal_fn(
                state.bundle,
                dict(books),
                dict(account.positions_sz),
                ts_now,
            )
            target_weights: dict[str, float] = {}
            non_finite_target = False
            for coin, raw_w in (raw_targets or {}).items():
                wf = float(raw_w)
                if not math.isfinite(wf):
                    non_finite_target = True
                target_weights[str(coin)] = wf
            if non_finite_target:
                state.critical_invariant_breaches += 1

            # 3. Execute net deltas via isolated ExecutionCore.
            state.core.execute_rebalance(
                account=account,
                target_weights=target_weights,
                meta=self.meta,
                bbo=bbo,
                limits=self.risk_limits,
                high_water_mark_usd=state.high_water_mark_usd,
                cycle_id=f"{vid}_{self._step_seq}",
                now_ms=ts_now,
            )
            self._ingest_new_fills(state)

            # 4. Mark-to-market equity, drawdown, and paired tick return accounting.
            equity = float(state.adapter.equity_usd)
            if state.ticks == 0:
                state.first_ts_ms = ts_now
            else:
                if state.last_ts_ms is not None and (max_step_gap_ms is None or (ts_now - state.last_ts_ms) <= max_step_gap_ms):
                    state.clean_elapsed_ms += max(0, ts_now - state.last_ts_ms)
                prev_eq = state.last_equity_usd
                ret = ((equity - prev_eq) / prev_eq) if prev_eq > 1e-12 else 0.0
                assert state.returns is not None
                state.returns.append((ts_now, float(ret) if math.isfinite(ret) else 0.0))

            state.last_ts_ms = ts_now
            state.last_equity_usd = equity
            state.ticks += 1
            if equity > state.high_water_mark_usd:
                state.high_water_mark_usd = equity
            if state.high_water_mark_usd > 1e-12:
                dd_pct = max(0.0, ((state.high_water_mark_usd - equity) / state.high_water_mark_usd) * 100.0)
                if dd_pct > state.max_drawdown_pct:
                    state.max_drawdown_pct = dd_pct

            equities[vid] = equity

        return equities

    def get_metrics(self, variant_id: str) -> VariantMetrics:
        """Compute point-in-time :class:`VariantMetrics` for ``variant_id``."""
        state = self._require_variant(variant_id)
        equity = float(state.adapter.equity_usd)
        net_ret_pct = ((equity - state.initial_equity_usd) / state.initial_equity_usd) * 100.0
        clean_hours = (max(0.0, state.clean_elapsed_ms / 3_600_000.0) if state.ticks >= 2 else 0.0)

        assert state.returns is not None
        rets = [r for _, r in state.returns]
        nonzero_rets = [r for r in rets if math.isfinite(r) and abs(r) > 1e-12]
        sharpe = 0.0
        sortino = 0.0
        if len(rets) >= 10 and len(nonzero_rets) >= 10 and clean_hours >= 1.0:
            arr = np.asarray(rets, dtype=np.float64)
            mean_r = float(np.mean(arr))
            std_r = float(np.std(arr, ddof=1))
            avg_step_hours = max(0.25, clean_hours / len(rets))
            ann_factor = math.sqrt(8_760.0 / avg_step_hours)
            if math.isfinite(std_r) and std_r > 1e-12:
                sharpe = (mean_r / std_r) * ann_factor
            downside = np.minimum(arr, 0.0)
            down_rms = float(np.sqrt(np.mean(downside * downside)))
            if math.isfinite(down_rms) and down_rms > 1e-12:
                sortino = (mean_r / down_rms) * ann_factor
            elif mean_r > 1e-12 and math.isfinite(std_r) and std_r > 1e-12:
                sortino = sharpe

        return VariantMetrics(
            variant_id=state.variant_id,
            config_version=state.bundle.config_version,
            config_sha256=state.bundle.config_sha256,
            ticks=state.ticks,
            clean_hours=clean_hours,
            initial_equity_usd=state.initial_equity_usd,
            equity_usd=equity,
            net_return_pct=net_ret_pct,
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown_pct=state.max_drawdown_pct,
            total_turnover_usd=state.total_turnover_usd,
            total_fees_usd=float(state.adapter.fees_paid_usd),
            fills_count=len(state.adapter.fills),
            closed_trades_count=state.closed_trades_count,
            critical_invariant_breaches=state.critical_invariant_breaches,
        )

    def get_paired_returns(self, candidate_id: str) -> tuple[list[float], list[float]]:
        """Return timestamp-aligned ``(control_rets, candidate_rets)`` for ``candidate_id``."""
        if candidate_id == CONTROL_VARIANT_ID:
            raise ValueError("candidate_id must refer to a candidate variant, not 'control'")
        ctrl = self._require_variant(CONTROL_VARIANT_ID)
        cand = self._require_variant(candidate_id)
        assert ctrl.returns is not None and cand.returns is not None
        cand_by_ts = dict(cand.returns)
        ctrl_out: list[float] = []
        cand_out: list[float] = []
        for ts_ms, r_ctrl in ctrl.returns:
            if ts_ms in cand_by_ts:
                ctrl_out.append(r_ctrl)
                cand_out.append(cand_by_ts[ts_ms])
        return ctrl_out, cand_out

    def export_report_json(self, path: Path) -> dict[str, Any]:
        """Atomically write a read-only shadow telemetry report without touching live deploy epoch."""
        ctrl_metrics = self.get_metrics(CONTROL_VARIANT_ID)
        variants_doc = {vid: self.get_metrics(vid).to_dict() for vid in self.variant_ids}
        comparisons: dict[str, dict[str, Any]] = {}
        for cid in self._candidate_ids:
            cand_m = self.get_metrics(cid)
            ctrl_r, cand_r = self.get_paired_returns(cid)
            s_delta, s_ready = _compute_guarded_sharpe_delta(ctrl_metrics, cand_m, ctrl_r, cand_r)
            comparisons[cid] = {
                "paired_samples": len(ctrl_r),
                "paired_tstat": round(_compute_paired_tstat(ctrl_r, cand_r), 6),
                "sharpe_delta": round(s_delta, 6),
                "sharpe_delta_ready": s_ready,
                "net_return_delta_pct": round(cand_m.net_return_pct - ctrl_metrics.net_return_pct, 6),
                "max_dd_delta_pct": round(cand_m.max_drawdown_pct - ctrl_metrics.max_drawdown_pct, 6),
            }

        report: dict[str, Any] = {
            "strategy_id": self.control_bundle.strategy_id,
            "build_sha": self.control_bundle.build_sha,
            "observed_at_ms": self._last_ts_ms if self._last_ts_ms is not None else int(time.time() * 1000),
            "ticks": ctrl_metrics.ticks,
            "clean_hours": round(ctrl_metrics.clean_hours, 6),
            "control_variant_id": CONTROL_VARIANT_ID,
            "candidate_ids": list(self._candidate_ids),
            "variants": variants_doc,
            "comparisons": comparisons,
        }
        _atomic_write_json(Path(path), report)
        return report

    def to_checkpoint(self, *, max_history: int = 5_000) -> dict[str, Any]:
        """Serialize deterministic, JSON-safe runner state for multi-cron persistence."""
        cap = max(1, int(max_history))
        variants_doc: dict[str, Any] = {}
        for vid, st in self._variants.items():
            ad = st.adapter
            fills_all = list(ad.fills)
            dropped = max(0, len(fills_all) - cap)
            saved_fills = fills_all[dropped:]
            proc_idx = max(0, min(len(saved_fills), int(st.processed_fills_idx) - dropped))
            resting_doc = [
                {
                    "oid": int(ro.oid), "cloid": str(ro.cloid), "coin": str(ro.coin), "side": str(ro.side),
                    "limit_px": float(ro.limit_px), "orig_sz": float(ro.orig_sz),
                    "remaining_sz": float(ro.remaining_sz), "filled_sz": float(ro.filled_sz),
                    "queue_ahead_usd": float(ro.queue_ahead_usd), "reduce_only": bool(ro.reduce_only),
                    "tif": str(ro.tif), "created_ms": int(ro.created_ms), "updated_ms": int(ro.updated_ms),
                }
                for _, ro in sorted(ad._resting_orders.items())
            ]
            variants_doc[vid] = {
                "variant_id": st.variant_id, "config_version": st.bundle.config_version,
                "config_sha256": st.bundle.config_sha256, "initial_equity_usd": float(st.initial_equity_usd),
                "high_water_mark_usd": float(st.high_water_mark_usd), "last_equity_usd": float(st.last_equity_usd),
                "max_drawdown_pct": float(st.max_drawdown_pct), "total_turnover_usd": float(st.total_turnover_usd),
                "closed_trades_count": int(st.closed_trades_count),
                "critical_invariant_breaches": int(st.critical_invariant_breaches),
                "ticks": int(st.ticks), "first_ts_ms": st.first_ts_ms, "last_ts_ms": st.last_ts_ms, "clean_elapsed_ms": int(st.clean_elapsed_ms),
                "processed_fills_idx": proc_idx,
                "tracked_positions": {str(k): float(v) for k, v in sorted((st.tracked_positions or {}).items())},
                "returns": [[int(t), float(r)] for t, r in (st.returns or [])[-cap:]],
                "adapter": {
                    "cash_usd": float(ad.cash_usd), "realized_pnl_usd": float(ad.realized_pnl_usd),
                    "fees_paid_usd": float(ad.fees_paid_usd),
                    "positions": {str(k): float(v) for k, v in sorted(ad.positions.items())},
                    "entry_prices": {str(k): float(v) for k, v in sorted(ad.entry_prices.items())},
                    "fills": saved_fills, "resting_orders": resting_doc,
                    "next_oid": int(ad._next_oid), "next_tid": int(ad._next_tid), "cloid_seq": int(ad._cloid_seq),
                },
            }
        return {
            "schema_version": 1, "strategy_id": self.control_bundle.strategy_id,
            "control_config_version": self.control_bundle.config_version,
            "control_config_sha256": self.control_bundle.config_sha256,
            "candidate_hashes": {cid: self._variants[cid].bundle.config_sha256 for cid in self._candidate_ids},
            "initial_equity_usd": float(self.initial_equity_usd),
            "maker_fee_bps": float(self.maker_fee_bps), "taker_fee_bps": float(self.taker_fee_bps),
            "step_seq": int(self._step_seq), "last_ts_ms": self._last_ts_ms, "variants": variants_doc,
        }

    def save_checkpoint(self, path: Path | str) -> Path:
        """Atomically persist runner checkpoint JSON to ``path``."""
        target = Path(path)
        _atomic_write_json(target, self.to_checkpoint())
        return target

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Mapping[str, Any] | Path | str | None,
        *,
        control_bundle: ParameterBundle,
        candidate_bundles: list[ParameterBundle],
        signal_fn: SignalCallback,
        meta: dict[str, AssetSpec],
        initial_equity_usd: float = 100_000.0,
        maker_fee_bps: float = 1.5,
        taker_fee_bps: float = 4.5,
        registry: InstrumentRegistry | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
        risk_limits: RiskLimits | None = None,
    ) -> ShadowRunner:
        """Restore a persisted :class:`ShadowRunner`, resetting cleanly on bundle hash mismatch."""
        def _fresh() -> ShadowRunner:
            return cls(
                control_bundle=control_bundle, candidate_bundles=candidate_bundles,
                signal_fn=signal_fn, meta=meta, initial_equity_usd=initial_equity_usd,
                maker_fee_bps=maker_fee_bps, taker_fee_bps=taker_fee_bps,
                registry=registry, eligibility_policy=eligibility_policy, risk_limits=risk_limits,
            )

        runner = _fresh()
        raw_doc: Any = checkpoint
        if isinstance(checkpoint, (Path, str)):
            cp_path = Path(checkpoint)
            if not cp_path.is_file():
                return runner
            try:
                raw_doc = json.loads(cp_path.read_text(encoding="utf-8"))
            except Exception:
                return runner
        if (
            not isinstance(raw_doc, Mapping)
            or int(raw_doc.get("schema_version") or 0) != 1
            or str(raw_doc.get("strategy_id") or "") != control_bundle.strategy_id
            or str(raw_doc.get("control_config_sha256") or "") != control_bundle.config_sha256
        ):
            return runner
        expected_cands = {cid: runner._variants[cid].bundle.config_sha256 for cid in runner._candidate_ids}
        raw_cands = raw_doc.get("candidate_hashes")
        if not isinstance(raw_cands, Mapping) or {str(k): str(v) for k, v in raw_cands.items()} != expected_cands:
            return runner
        try:
            saved_eq = float(raw_doc.get("initial_equity_usd", -1.0))
        except (TypeError, ValueError):
            return runner
        raw_variants = raw_doc.get("variants")
        if not math.isfinite(saved_eq) or abs(saved_eq - runner.initial_equity_usd) > 1e-6 or not isinstance(raw_variants, Mapping):
            return runner

        try:
            step_seq = max(0, int(raw_doc.get("step_seq") or 0))
            last_ts_raw = raw_doc.get("last_ts_ms")
            last_ts_ms = int(last_ts_raw) if last_ts_raw is not None else None
            for vid, st in runner._variants.items():
                vdoc = raw_variants.get(vid)
                if not isinstance(vdoc, Mapping) or str(vdoc.get("config_sha256") or "") != st.bundle.config_sha256:
                    return _fresh()
                st.high_water_mark_usd = float(vdoc["high_water_mark_usd"])
                st.last_equity_usd = float(vdoc["last_equity_usd"])
                st.max_drawdown_pct = max(0.0, float(vdoc["max_drawdown_pct"]))
                st.total_turnover_usd = max(0.0, float(vdoc["total_turnover_usd"]))
                st.closed_trades_count = max(0, int(vdoc["closed_trades_count"]))
                st.critical_invariant_breaches = max(0, int(vdoc["critical_invariant_breaches"]))
                st.ticks = max(0, int(vdoc["ticks"]))
                st.first_ts_ms = int(vdoc["first_ts_ms"]) if vdoc.get("first_ts_ms") is not None else None
                st.last_ts_ms = int(vdoc["last_ts_ms"]) if vdoc.get("last_ts_ms") is not None else None
                st.clean_elapsed_ms = max(0, int(vdoc["clean_elapsed_ms"])) if vdoc.get("clean_elapsed_ms") is not None else (max(0, st.last_ts_ms - st.first_ts_ms) if (st.first_ts_ms is not None and st.last_ts_ms is not None) else 0)
                st.tracked_positions = {
                    str(k): float(v) for k, v in (vdoc.get("tracked_positions") or {}).items()
                    if math.isfinite(float(v)) and abs(float(v)) > 1e-12
                }
                st.returns = [
                    (int(pair[0]), float(pair[1])) for pair in (vdoc.get("returns") or [])
                    if isinstance(pair, (list, tuple)) and len(pair) == 2 and math.isfinite(float(pair[1]))
                ]
                adoc = vdoc.get("adapter")
                if not isinstance(adoc, Mapping):
                    return _fresh()
                ad = st.adapter
                ad.cash_usd = float(adoc["cash_usd"])
                ad.realized_pnl_usd = float(adoc["realized_pnl_usd"])
                ad.fees_paid_usd = max(0.0, float(adoc["fees_paid_usd"]))
                ad.positions = {
                    str(k): float(v) for k, v in (adoc.get("positions") or {}).items()
                    if math.isfinite(float(v)) and abs(float(v)) > 1e-12
                }
                ad.entry_prices = {
                    str(k): float(v) for k, v in (adoc.get("entry_prices") or {}).items()
                    if math.isfinite(float(v)) and float(v) > 0.0
                }
                ad.fills = [dict(f) for f in (adoc.get("fills") or []) if isinstance(f, Mapping)]
                st.processed_fills_idx = max(0, min(len(ad.fills), int(vdoc.get("processed_fills_idx", len(ad.fills)))))
                ad._resting_orders = {
                    int(ro_d["oid"]): _PaperRestingOrder(
                        oid=int(ro_d["oid"]), cloid=str(ro_d["cloid"]), coin=str(ro_d["coin"]),
                        side=str(ro_d["side"]), limit_px=float(ro_d["limit_px"]), orig_sz=float(ro_d["orig_sz"]),
                        remaining_sz=float(ro_d["remaining_sz"]), filled_sz=float(ro_d["filled_sz"]),
                        queue_ahead_usd=float(ro_d["queue_ahead_usd"]), reduce_only=bool(ro_d["reduce_only"]),
                        tif=str(ro_d.get("tif") or "Alo"), created_ms=int(ro_d["created_ms"]),
                        updated_ms=int(ro_d["updated_ms"]),
                    )
                    for ro_d in (adoc.get("resting_orders") or []) if isinstance(ro_d, Mapping)
                }
                ad._next_oid = max(1, int(adoc.get("next_oid") or (max(ad._resting_orders, default=0) + 1)))
                ad._next_tid = max(1, int(adoc.get("next_tid") or (len(ad.fills) + 1)))
                ad._cloid_seq = max(0, int(adoc.get("cloid_seq") or 0))
            runner._step_seq = step_seq
            runner._last_ts_ms = last_ts_ms
        except (KeyError, TypeError, ValueError):
            return _fresh()
        return runner


# --------------------------------------------------------------------------- 3. ForwardJudgePromoter


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Statistical, drawdown, sample-size, and invariant gates for candidate promotion."""

    min_clean_hours: float = 72.0
    min_closed_trades: int = 10
    min_sharpe_delta: float = 0.15
    min_paired_tstat: float = 1.50
    max_dd_degradation_pct: float = 0.50
    require_zero_critical_breaches: bool = True

    def __post_init__(self) -> None:
        for name in ("min_clean_hours", "min_sharpe_delta", "min_paired_tstat", "max_dd_degradation_pct"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
        if int(self.min_closed_trades) < 0:
            raise ValueError(f"min_closed_trades must be non-negative, got {self.min_closed_trades!r}")


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Auditable Forward Judge verdict for promoting a shadow candidate bundle."""

    strategy_id: str
    candidate_id: str
    candidate_config_version: str
    candidate_config_sha256: str
    control_config_sha256: str
    verdict: str
    approved: bool
    reasons: tuple[str, ...]
    paired_tstat: float
    sharpe_delta: float
    net_return_delta_pct: float
    max_dd_delta_pct: float
    clean_hours: float
    closed_trades_count: int
    evaluated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "candidate_id": self.candidate_id,
            "candidate_config_version": self.candidate_config_version,
            "candidate_config_sha256": self.candidate_config_sha256,
            "control_config_sha256": self.control_config_sha256,
            "verdict": self.verdict,
            "approved": self.approved,
            "reasons": list(self.reasons),
            "paired_tstat": round(self.paired_tstat, 6),
            "sharpe_delta": round(self.sharpe_delta, 6),
            "net_return_delta_pct": round(self.net_return_delta_pct, 6),
            "max_dd_delta_pct": round(self.max_dd_delta_pct, 6),
            "clean_hours": round(self.clean_hours, 6),
            "closed_trades_count": self.closed_trades_count,
            "evaluated_at_ms": self.evaluated_at_ms,
        }


class ForwardJudgePromoter:
    """Paired statistical promoter gating transitions from shadow testing to active :class:`ParameterStore`."""

    def evaluate(
        self,
        runner: ShadowRunner,
        candidate_id: str,
        *,
        policy: PromotionPolicy = PromotionPolicy(),
        now_ms: int | None = None,
    ) -> PromotionDecision:
        """Evaluate ``candidate_id`` vs ``control`` and emit ``PROMOTE``, ``HOLD``, or ``REJECT``."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        ctrl = runner.get_metrics(CONTROL_VARIANT_ID)
        cand = runner.get_metrics(candidate_id)
        ctrl_rets, cand_rets = runner.get_paired_returns(candidate_id)

        paired_tstat = _compute_paired_tstat(ctrl_rets, cand_rets)
        sharpe_delta, sharpe_delta_ready = _compute_guarded_sharpe_delta(ctrl, cand, ctrl_rets, cand_rets)
        net_return_delta_pct = cand.net_return_pct - ctrl.net_return_pct
        max_dd_delta_pct = cand.max_drawdown_pct - ctrl.max_drawdown_pct
        clean_hours = min(ctrl.clean_hours, cand.clean_hours)
        closed_trades_count = cand.closed_trades_count

        def _decision(verdict: str, approved: bool, reasons: list[str]) -> PromotionDecision:
            return PromotionDecision(
                strategy_id=runner.control_bundle.strategy_id,
                candidate_id=candidate_id,
                candidate_config_version=cand.config_version,
                candidate_config_sha256=cand.config_sha256,
                control_config_sha256=ctrl.config_sha256,
                verdict=verdict,
                approved=approved,
                reasons=tuple(reasons),
                paired_tstat=paired_tstat,
                sharpe_delta=sharpe_delta,
                net_return_delta_pct=net_return_delta_pct,
                max_dd_delta_pct=max_dd_delta_pct,
                clean_hours=clean_hours,
                closed_trades_count=closed_trades_count,
                evaluated_at_ms=ts_now,
            )

        # 1. Hard safety / invariant rejection (immediate even before warm-up completes).
        hard_reject: list[str] = []
        if policy.require_zero_critical_breaches and cand.critical_invariant_breaches > 0:
            hard_reject.append(f"critical_invariant_breaches:{cand.critical_invariant_breaches}>0")
        if max_dd_delta_pct > policy.max_dd_degradation_pct + 1e-12:
            hard_reject.append(
                f"max_dd_degradation:{max_dd_delta_pct:.4f}%>{policy.max_dd_degradation_pct:.4f}%"
            )
        if hard_reject:
            return _decision("REJECT", False, hard_reject)

        # 2. Clean-window sample sufficiency gate.
        hold_reasons: list[str] = []
        if clean_hours + 1e-12 < policy.min_clean_hours:
            hold_reasons.append(f"insufficient_clean_hours:{clean_hours:.2f}<{policy.min_clean_hours:.2f}")
        if closed_trades_count < policy.min_closed_trades:
            hold_reasons.append(f"insufficient_closed_trades:{closed_trades_count}<{policy.min_closed_trades}")
        if hold_reasons:
            return _decision("HOLD", False, hold_reasons)

        # 3. Full-sample underperformance -> REJECT.
        underperf_reasons: list[str] = []
        if net_return_delta_pct <= 0.0:
            underperf_reasons.append(f"underperforms_net_return:{net_return_delta_pct:.4f}%<=0")
        sharpe_unmeasured = not sharpe_delta_ready
        if sharpe_delta < 0.0 or (sharpe_delta == 0.0 and not sharpe_unmeasured):
            underperf_reasons.append(f"underperforms_sharpe:{sharpe_delta:.4f}<=0")
        if paired_tstat <= 0.0:
            underperf_reasons.append(f"underperforms_paired_tstat:{paired_tstat:.4f}<=0")
        if underperf_reasons:
            return _decision("REJECT", False, underperf_reasons)

        # 4. Positive but statistically inconclusive -> HOLD (not promoted).
        stat_hold: list[str] = []
        if sharpe_delta + 1e-12 < policy.min_sharpe_delta:
            stat_hold.append(f"insufficient_sharpe_delta:{sharpe_delta:.4f}<{policy.min_sharpe_delta:.4f}")
        if paired_tstat + 1e-12 < policy.min_paired_tstat:
            stat_hold.append(f"insufficient_paired_tstat:{paired_tstat:.4f}<{policy.min_paired_tstat:.4f}")
        if stat_hold:
            return _decision("HOLD", False, stat_hold)

        # 5. All gates passed -> PROMOTE.
        return _decision("PROMOTE", True, ["all_gates_passed"])

    def promote_if_approved(
        self,
        runner: ShadowRunner,
        candidate_id: str,
        store: ParameterStore,
        *,
        policy: PromotionPolicy = PromotionPolicy(),
        dry_run: bool = False,
        now_ms: int | None = None,
    ) -> PromotionDecision:
        """Evaluate ``candidate_id`` and atomically promote it in ``store`` when approved and not ``dry_run``.

        Preserves the active ``build_sha`` and rollback history without resetting deploy epochs.
        """
        decision = self.evaluate(runner, candidate_id, policy=policy, now_ms=now_ms)
        if not decision.approved or dry_run:
            return decision

        cand_bundle = runner.get_bundle(candidate_id)
        active = store.get_active(cand_bundle.strategy_id)
        if active is None:
            # Seed control bundle first so instant rollback to control is immediately available.
            store.set_active(
                runner.control_bundle,
                reason="shadow_control_seed",
                now_ms=decision.evaluated_at_ms,
            )
            active = store.get_active(cand_bundle.strategy_id)

        preserved_build_sha = (
            active.build_sha
            if (active is not None and active.build_sha)
            else (runner.control_bundle.build_sha or cand_bundle.build_sha)
        )
        promoted_bundle = replace(cand_bundle, build_sha=preserved_build_sha)
        store.set_active(
            promoted_bundle,
            reason=f"forward_judge_promote:{candidate_id}:tstat={decision.paired_tstat:.2f}",
            now_ms=decision.evaluated_at_ms,
        )
        return decision
