"""Economic cohort fingerprinting, HAC/multiple-testing stats, and ForwardJudgePromoter (v2.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from hl_quant.shadow.runner import ParameterStore, ShadowRunner, VariantMetrics

__all__ = [
    "CONTROL_VARIANT_ID",
    "compute_economic_logic_sha",
    "compute_economic_cohort_id",
    "PromotionPolicy",
    "PromotionDecision",
    "ForwardJudgePromoter",
]

CONTROL_VARIANT_ID: str = "control"

_DEFAULT_ECONOMIC_CODE_REL_PATHS: tuple[str, ...] = (
    "execution/core.py",
    "execution/adapters/paper_l2.py",
    "portfolio/optimizer.py",
    "portfolio/smart_coordinator.py",
    "portfolio/bayes_cusum.py",
    "portfolio/capacity_shortfall.py",
    "portfolio/regimes.py",
    "portfolio/projection.py",
    "treasury/central_treasury.py",
    "hl_autopilot.py",
    "shadow/runner.py",
    "shadow/promoter.py",
)

_DEFAULT_ECONOMIC_CONFIG_REL_PATHS: tuple[str, ...] = (
    "strategies/unified_portfolio.yaml",
    "strategies/autopilot.yaml",
    "strategies/shadow_promotion.yaml",
)


def compute_economic_logic_sha(
    *,
    code_root: Path | None = None,
    config_root: Path | None = None,
    extra_paths: Sequence[Path] | None = None,
) -> str:
    """Compute a 16-hex-char SHA-256 fingerprint of core economic strategy/execution files.

    UI, API, docs, and logging changes do not affect this hash, whereas changes to execution
    models, portfolio optimization, treasury allocation, autopilot, or declarative strategy YAML
    files automatically rotate the economic cohort so incompatible releases are never mixed.
    """
    eff_code_root = Path(code_root) if code_root is not None else Path(__file__).resolve().parents[1]
    eff_cfg_root = Path(config_root) if config_root is not None else (Path(__file__).resolve().parents[3] / "config")

    h = hashlib.sha256()
    for rel in _DEFAULT_ECONOMIC_CODE_REL_PATHS:
        p = eff_code_root / rel
        h.update(f"code:{rel}\0".encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"\0")

    for rel in _DEFAULT_ECONOMIC_CONFIG_REL_PATHS:
        p = eff_cfg_root / rel
        h.update(f"config:{rel}\0".encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"\0")

    for ext in sorted((Path(ep) for ep in (extra_paths or ())), key=lambda x: str(x)):
        h.update(f"extra:{ext.name}\0".encode("utf-8"))
        if ext.is_file():
            h.update(ext.read_bytes())
        h.update(b"\0")

    return h.hexdigest()[:16]


def compute_economic_cohort_id(
    *,
    strategy_id: str,
    control_config_sha256: str,
    candidate_hashes: Mapping[str, str],
    maker_fee_bps: float,
    taker_fee_bps: float,
    economic_logic_sha: str | None = None,
    code_root: Path | None = None,
    config_root: Path | None = None,
) -> str:
    """Compute deterministic 16-hex-char research cohort ID binding parameters to economic logic & fees."""
    eff_logic_sha = (
        str(economic_logic_sha).strip()
        if economic_logic_sha is not None and str(economic_logic_sha).strip()
        else compute_economic_logic_sha(code_root=code_root, config_root=config_root)
    )
    payload = {
        "strategy_id": str(strategy_id).strip(),
        "control_config_sha256": str(control_config_sha256).strip(),
        "candidate_hashes": {str(k): str(v) for k, v in sorted(candidate_hashes.items())},
        "maker_fee_bps": round(float(maker_fee_bps), 6),
        "taker_fee_bps": round(float(taker_fee_bps), 6),
        "economic_logic_sha": eff_logic_sha,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _compute_paired_tstat(control_rets: list[float], candidate_rets: list[float]) -> float:
    """Compute IID paired t-statistic for ``d_t = r_cand_t - r_ctrl_t`` with safe zero-variance handling."""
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
        return math.copysign(100.0, mean_d)
    tstat = mean_d / (std_d / math.sqrt(float(n)))
    return float(tstat) if math.isfinite(tstat) else 0.0


def _compute_hac_paired_tstat(
    control_rets: list[float],
    candidate_rets: list[float],
    *,
    max_lags: int | None = None,
) -> float:
    """Compute Newey-West HAC (Bartlett-kernel) paired t-statistic for ``d_t = r_cand_t - r_ctrl_t``."""
    n = min(len(control_rets), len(candidate_rets))
    if n < 2:
        return 0.0
    ctrl_arr = np.asarray(control_rets[:n], dtype=np.float64)
    cand_arr = np.asarray(candidate_rets[:n], dtype=np.float64)
    diff = cand_arr - ctrl_arr
    mean_d = float(np.mean(diff))
    if not math.isfinite(mean_d):
        return 0.0
    centered = diff - mean_d
    gamma0 = float(np.dot(centered, centered) / float(n - 1))
    if not math.isfinite(gamma0) or gamma0 <= 1e-30:
        if abs(mean_d) <= 1e-15:
            return 0.0
        return math.copysign(100.0, mean_d)

    if max_lags is None:
        lags = 0 if n < 4 else min(n - 2, max(1, int(math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0))))))
    else:
        lags = max(0, min(n - 2, int(max_lags)))

    lrv = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - (float(lag) / float(lags + 1))
        gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / float(n - 1))
        lrv += 2.0 * weight * gamma_l

    eff_lrv = max(lrv, 0.25 * gamma0)
    se = math.sqrt(eff_lrv / float(n))
    if not math.isfinite(se) or se <= 1e-15:
        return 0.0
    tstat = mean_d / se
    return float(tstat) if math.isfinite(tstat) else 0.0


def _multiple_testing_adjusted_tstat(
    base_min_tstat: float,
    *,
    n_hypotheses: int = 1,
    n_interim_looks: int = 1,
) -> float:
    """Compute Bonferroni-adjusted one-sided critical t-threshold across candidates & sequential looks."""
    base_t = max(0.0, float(base_min_tstat))
    m_eff = max(1, int(n_hypotheses)) * max(1, int(n_interim_looks))
    if m_eff <= 1 or base_t <= 0.0:
        return base_t
    norm = NormalDist()
    base_alpha = max(1e-12, min(0.5, 1.0 - norm.cdf(base_t)))
    adj_alpha = max(1e-12, base_alpha / float(m_eff))
    adj_t = float(norm.inv_cdf(1.0 - adj_alpha))
    return max(base_t, adj_t)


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


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Statistical, drawdown, sample-size, and invariant gates for candidate promotion."""

    min_clean_hours: float = 168.0
    min_closed_trades: int = 10
    min_sharpe_delta: float = 0.15
    min_paired_tstat: float = 1.50
    max_dd_degradation_pct: float = 0.50
    require_zero_critical_breaches: bool = True
    use_hac_tstat: bool = True
    hac_max_lags: int | None = None
    apply_multiple_testing_correction: bool = True
    n_interim_looks: int = 1

    def __post_init__(self) -> None:
        for name in ("min_clean_hours", "min_sharpe_delta", "min_paired_tstat", "max_dd_degradation_pct"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
        if int(self.min_closed_trades) < 0:
            raise ValueError(f"min_closed_trades must be non-negative, got {self.min_closed_trades!r}")
        if int(self.n_interim_looks) < 1:
            raise ValueError(f"n_interim_looks must be >= 1, got {self.n_interim_looks!r}")
        if self.hac_max_lags is not None and int(self.hac_max_lags) < 0:
            raise ValueError(f"hac_max_lags must be >= 0, got {self.hac_max_lags!r}")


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
    effective_min_paired_tstat: float = 0.0
    economic_cohort_id: str = ""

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
            "effective_min_paired_tstat": round(self.effective_min_paired_tstat, 6),
            "economic_cohort_id": self.economic_cohort_id,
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
        n_hypotheses: int | None = None,
    ) -> PromotionDecision:
        """Evaluate ``candidate_id`` vs ``control`` and emit ``PROMOTE``, ``HOLD``, or ``REJECT``."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        ctrl = runner.get_metrics(CONTROL_VARIANT_ID)
        cand = runner.get_metrics(candidate_id)
        ctrl_rets, cand_rets = runner.get_paired_returns(candidate_id)

        paired_tstat = (
            _compute_hac_paired_tstat(ctrl_rets, cand_rets, max_lags=policy.hac_max_lags)
            if policy.use_hac_tstat
            else _compute_paired_tstat(ctrl_rets, cand_rets)
        )
        eff_n_hyp = (
            max(1, int(n_hypotheses) if n_hypotheses is not None else len(runner.candidate_ids))
            if policy.apply_multiple_testing_correction
            else 1
        )
        eff_looks = policy.n_interim_looks if policy.apply_multiple_testing_correction else 1
        eff_min_tstat = _multiple_testing_adjusted_tstat(
            policy.min_paired_tstat,
            n_hypotheses=eff_n_hyp,
            n_interim_looks=eff_looks,
        )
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
                effective_min_paired_tstat=eff_min_tstat,
                economic_cohort_id=runner.economic_cohort_id,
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
        if paired_tstat + 1e-12 < eff_min_tstat:
            stat_hold.append(f"insufficient_paired_tstat:{paired_tstat:.4f}<{eff_min_tstat:.4f}")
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
