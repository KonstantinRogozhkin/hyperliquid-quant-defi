"""Smart Autopilot coordinator uniting regime blending, Empirical Bayes, CUSUM, capacity/shortfall, and counterfactual calibration.

Pure math & intent transformation layer (stdlib + NumPy only; strictly ADR-003 compliant:
zero I/O, zero network, zero SQLite, zero FastAPI, zero venue adapters).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np

from hl_quant.domain.contracts import TargetIntent
from hl_quant.portfolio.bayes_cusum import (
    CusumDecayConfig,
    CusumDecayState,
    EmpiricalBayesConfig,
    EmpiricalBayesEstimate,
    compute_empirical_bayes_sharpe,
    evaluate_cusum_alpha_decay,
)
from hl_quant.portfolio.capacity_shortfall import (
    CapacityShortfallConfig,
    apply_shortfall_haircut_bps,
    compute_dynamic_idle_floor_release,
    compute_rosm_hurdle_adjusted_alpha_bps,
)
from hl_quant.portfolio.counterfactual_calibrator import (
    CounterfactualCalibratorConfig,
    CounterfactualReport,
    evaluate_counterfactual_calibration,
)
from hl_quant.portfolio.regimes import (
    RegimeFeatures,
    RegimePosterior,
    blend_regime_alpha,
    blend_regime_covariance,
    classify_market_regime,
)

__all__ = [
    "SmartAutopilotConfig",
    "SmartAutopilotEvaluation",
    "map_strategy_to_sleeve_family",
    "transform_intents_with_smart_autopilot",
]


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _clamp_f(
    mapping: Mapping[str, Any],
    key: str,
    default: float,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    x = _finite(mapping.get(key), default)
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def _sub_map(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = raw.get(key)
    return val if isinstance(val, Mapping) else {}


def _lookup_sleeve_entry(
    mapping: Mapping[str, Any] | None,
    strategy_id: str,
) -> Any | None:
    """Resolve sleeve metadata supporting both ``hl_<name>`` and ``<name>`` keys."""
    if not mapping:
        return None
    key = str(strategy_id or "").strip()
    if not key:
        return None
    if key in mapping:
        return mapping[key]
    stripped = key[3:] if key.startswith("hl_") else key
    if stripped in mapping:
        return mapping[stripped]
    prefixed = f"hl_{stripped}"
    if prefixed in mapping:
        return mapping[prefixed]
    return None


def map_strategy_to_sleeve_family(strategy_id: str) -> str:
    """Map a strategy or sleeve identifier to a canonical regime family.

    Returns one of ``("carry", "xs", "mm", "crisis_cta", "yield_reserve")``.
    """
    low = str(strategy_id or "").strip().lower()
    if "cta" in low or "directional" in low:
        return "crisis_cta"
    if any(
        tok in low
        for tok in ("tier0", "lending", "hlp", "yield_stack", "reserve", "treasury", "savings")
    ):
        return "yield_reserve"
    if low == "mm" or any(
        tok in low
        for tok in ("mm_", "_mm", "market_mak", "micro_alpha", "microstructure", "avellaneda")
    ):
        return "mm"
    if low == "xs" or any(
        tok in low
        for tok in ("xsec", "xs_", "_xs", "stat_arb", "statarb", "cross_sectional", "listing_short")
    ):
        return "xs"
    return "carry"


@dataclass(frozen=True, slots=True)
class SmartAutopilotConfig:
    """Declarative configuration unifying all Smart Autopilot math components."""

    regime_temperature: float = 1.0
    empirical_bayes: EmpiricalBayesConfig = field(default_factory=EmpiricalBayesConfig)
    cusum: CusumDecayConfig = field(default_factory=CusumDecayConfig)
    capacity_shortfall: CapacityShortfallConfig = field(default_factory=CapacityShortfallConfig)
    counterfactual: CounterfactualCalibratorConfig = field(
        default_factory=CounterfactualCalibratorConfig
    )
    idle_collateral_apr_pct: float = 5.0
    default_leverage: float = 3.0
    enable_regime_blending: bool = True
    enable_empirical_bayes: bool = True
    enable_shortfall_haircut: bool = True
    enable_rosm_hurdle: bool = True
    enable_cusum_brake: bool = True

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> SmartAutopilotConfig:
        """Build a validated :class:`SmartAutopilotConfig` from a YAML/JSON mapping."""
        if not isinstance(raw, Mapping):
            return cls()

        eb_r, eb_d = _sub_map(raw, "empirical_bayes"), EmpiricalBayesConfig()
        eb_cfg = EmpiricalBayesConfig(
            prior_sharpe=_clamp_f(eb_r, "prior_sharpe", eb_d.prior_sharpe),
            prior_strength_n_eff=_clamp_f(eb_r, "prior_strength_n_eff", eb_d.prior_strength_n_eff, lo=1e-6),
            min_shrunk_sharpe=_clamp_f(eb_r, "min_shrunk_sharpe", eb_d.min_shrunk_sharpe),
            max_shrunk_sharpe=_clamp_f(eb_r, "max_shrunk_sharpe", eb_d.max_shrunk_sharpe),
        )

        cu_r, cu_d = _sub_map(raw, "cusum"), CusumDecayConfig()
        cu_cfg = CusumDecayConfig(
            reference_drift_k=_clamp_f(cu_r, "reference_drift_k", cu_d.reference_drift_k, lo=0.0),
            warn_threshold_h=_clamp_f(cu_r, "warn_threshold_h", cu_d.warn_threshold_h, lo=1e-6),
            quarantine_threshold_h=_clamp_f(cu_r, "quarantine_threshold_h", cu_d.quarantine_threshold_h, lo=1e-6),
            warn_cap_scale=_clamp_f(cu_r, "warn_cap_scale", cu_d.warn_cap_scale, lo=0.0, hi=1.0),
            quarantine_cap_scale=_clamp_f(cu_r, "quarantine_cap_scale", cu_d.quarantine_cap_scale, lo=0.0, hi=1.0),
            min_observations=max(1, int(_clamp_f(cu_r, "min_observations", float(cu_d.min_observations), lo=1.0))),
        )

        cs_r, cs_d = _sub_map(raw, "capacity_shortfall"), CapacityShortfallConfig()
        cs_cfg = CapacityShortfallConfig(
            impact_coeff_k_bps=_clamp_f(cs_r, "impact_coeff_k_bps", cs_d.impact_coeff_k_bps, lo=0.0),
            default_adv_usd=_clamp_f(cs_r, "default_adv_usd", cs_d.default_adv_usd, lo=1.0),
            isolated_margin_multiplier=_clamp_f(cs_r, "isolated_margin_multiplier", cs_d.isolated_margin_multiplier, lo=1.0),
            shortfall_haircut_weight=_clamp_f(cs_r, "shortfall_haircut_weight", cs_d.shortfall_haircut_weight, lo=0.0),
            max_shortfall_haircut_bps=_clamp_f(cs_r, "max_shortfall_haircut_bps", cs_d.max_shortfall_haircut_bps, lo=0.0),
            idle_floor_release_threshold_deployed_frac=_clamp_f(
                cs_r, "idle_floor_release_threshold_deployed_frac", cs_d.idle_floor_release_threshold_deployed_frac, lo=1e-6, hi=1.0
            ),
            min_retained_floor_frac=_clamp_f(cs_r, "min_retained_floor_frac", cs_d.min_retained_floor_frac, lo=0.0, hi=1.0),
        )

        cf_r, cf_d = _sub_map(raw, "counterfactual"), CounterfactualCalibratorConfig()
        cf_cfg = CounterfactualCalibratorConfig(
            min_window_periods=max(1, int(_clamp_f(cf_r, "min_window_periods", float(cf_d.min_window_periods), lo=1.0))),
            base_tc_aversion_gamma=_clamp_f(cf_r, "base_tc_aversion_gamma", cf_d.base_tc_aversion_gamma, lo=0.0),
            min_tc_aversion_gamma=_clamp_f(cf_r, "min_tc_aversion_gamma", cf_d.min_tc_aversion_gamma, lo=0.0),
            max_tc_aversion_gamma=_clamp_f(cf_r, "max_tc_aversion_gamma", cf_d.max_tc_aversion_gamma, lo=0.0),
            gamma_step_up=_clamp_f(cf_r, "gamma_step_up", cf_d.gamma_step_up, lo=0.0),
            gamma_step_down=_clamp_f(cf_r, "gamma_step_down", cf_d.gamma_step_down, lo=0.0),
            base_rebalance_deadband_pct=_clamp_f(cf_r, "base_rebalance_deadband_pct", cf_d.base_rebalance_deadband_pct, lo=0.0),
            max_rebalance_deadband_pct=_clamp_f(cf_r, "max_rebalance_deadband_pct", cf_d.max_rebalance_deadband_pct, lo=0.0),
            underperformance_tolerance_bps=_clamp_f(
                cf_r, "underperformance_tolerance_bps", cf_d.underperformance_tolerance_bps, lo=0.0
            ),
        )

        d = cls()
        return cls(
            regime_temperature=_clamp_f(raw, "regime_temperature", d.regime_temperature, lo=1e-6),
            empirical_bayes=eb_cfg,
            cusum=cu_cfg,
            capacity_shortfall=cs_cfg,
            counterfactual=cf_cfg,
            idle_collateral_apr_pct=_clamp_f(raw, "idle_collateral_apr_pct", d.idle_collateral_apr_pct, lo=0.0),
            default_leverage=_clamp_f(raw, "default_leverage", d.default_leverage, lo=0.1),
            enable_regime_blending=raw["enable_regime_blending"] if isinstance(raw.get("enable_regime_blending"), bool) else d.enable_regime_blending,
            enable_empirical_bayes=raw["enable_empirical_bayes"] if isinstance(raw.get("enable_empirical_bayes"), bool) else d.enable_empirical_bayes,
            enable_shortfall_haircut=raw["enable_shortfall_haircut"] if isinstance(raw.get("enable_shortfall_haircut"), bool) else d.enable_shortfall_haircut,
            enable_rosm_hurdle=raw["enable_rosm_hurdle"] if isinstance(raw.get("enable_rosm_hurdle"), bool) else d.enable_rosm_hurdle,
            enable_cusum_brake=raw["enable_cusum_brake"] if isinstance(raw.get("enable_cusum_brake"), bool) else d.enable_cusum_brake,
        )


@dataclass(frozen=True, slots=True)
class SmartAutopilotEvaluation:
    """Structured diagnostic output produced by :func:`transform_intents_with_smart_autopilot`."""

    regime: RegimePosterior
    empirical_bayes: dict[str, EmpiricalBayesEstimate]
    cusum_decay: dict[str, CusumDecayState]
    quarantined_sleeves: list[str]
    warn_sleeves: list[str]
    idle_floor_release: dict[str, Any]
    counterfactual: CounterfactualReport
    shortfall_haircut_bps_applied: dict[str, float]
    rosm_isolated_penalty_applied_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation diagnostics into JSON-safe primitives."""
        raw_idle = self.idle_floor_release or {}
        return {
            "regime": self.regime.to_dict(),
            "empirical_bayes": {k: v.to_dict() for k, v in sorted(self.empirical_bayes.items())},
            "cusum_decay": {k: v.to_dict() for k, v in sorted(self.cusum_decay.items())},
            "quarantined_sleeves": list(self.quarantined_sleeves),
            "warn_sleeves": list(self.warn_sleeves),
            "idle_floor_release": {
                "adjusted_floors": {
                    str(k): float(v) for k, v in sorted((raw_idle.get("adjusted_floors") or {}).items())
                },
                "released_total_weight": float(raw_idle.get("released_total_weight", 0.0)),
                "released_by_sleeve": {
                    str(k): float(v)
                    for k, v in sorted((raw_idle.get("released_by_sleeve") or {}).items())
                },
                "threshold_deployed_frac": float(raw_idle.get("threshold_deployed_frac", 0.05)),
                "min_retained_floor_frac": float(raw_idle.get("min_retained_floor_frac", 0.15)),
            },
            "counterfactual": self.counterfactual.to_dict(),
            "shortfall_haircut_bps_applied": {
                k: float(v) for k, v in sorted(self.shortfall_haircut_bps_applied.items())
            },
            "rosm_isolated_penalty_applied_count": int(self.rosm_isolated_penalty_applied_count),
        }


def transform_intents_with_smart_autopilot(
    intents: Sequence[TargetIntent],
    *,
    regime_features: RegimeFeatures | None = None,
    base_cov: np.ndarray | None = None,
    sleeve_metrics: Mapping[str, Mapping[str, Any]] | None = None,
    shortfall_bps_by_sleeve: Mapping[str, float] | None = None,
    base_floors: Mapping[str, float] | None = None,
    deployed_frac_by_sleeve: Mapping[str, float] | None = None,
    open_positions_by_sleeve: Mapping[str, int] | None = None,
    counterfactual_series: Mapping[str, Sequence[float]] | None = None,
    current_gamma: float = 1.0,
    current_deadband_pct: float = 8.0,
    isolated_coins: frozenset[str] | set[str] = frozenset(),
    idle_floor_exempt_sleeves: Sequence[str] | set[str] | frozenset[str] = (),
    already_cusum_braked_sleeves: Sequence[str] | set[str] | frozenset[str] = (),
    config: SmartAutopilotConfig | None = None,
) -> tuple[list[TargetIntent], np.ndarray | None, SmartAutopilotEvaluation]:
    """Transform strategy ``TargetIntent``s and covariance with the full Smart Autopilot stack.

    Never mutates caller ``TargetIntent`` instances, mappings, or ``base_cov``.
    """
    cfg = config or SmartAutopilotConfig()
    feats = regime_features if regime_features is not None else RegimeFeatures()

    # 1. Soft 4-regime posterior & regime-blended PSD covariance
    posterior = classify_market_regime(feats, temperature=cfg.regime_temperature)
    blended_cov: np.ndarray | None = None
    if base_cov is not None:
        blended_cov = (
            blend_regime_covariance(base_cov, posterior)
            if cfg.enable_regime_blending
            else np.asarray(base_cov, dtype=float).copy()
        )

    # 2. Per-sleeve Empirical Bayes Sharpe shrinkage & Page CUSUM alpha-decay brake
    eb_by_sleeve: dict[str, EmpiricalBayesEstimate] = {}
    cusum_by_sleeve: dict[str, CusumDecayState] = {}
    quarantined_sleeves: list[str] = []
    warn_sleeves: list[str] = []

    if sleeve_metrics:
        for raw_sleeve_id in sorted(sleeve_metrics):
            sleeve_id = str(raw_sleeve_id)
            m = sleeve_metrics[raw_sleeve_id]
            if not isinstance(m, Mapping):
                continue
            raw_sharpe = _finite(m.get("raw_sharpe"), cfg.empirical_bayes.prior_sharpe)
            n_eff = max(0.0, _finite(m.get("n_eff_trades"), 0.0))
            eb_by_sleeve[sleeve_id] = compute_empirical_bayes_sharpe(
                sleeve_id,
                raw_sharpe,
                n_eff,
                config=cfg.empirical_bayes,
            )

            z_stream = m.get("standardized_returns")
            if not isinstance(z_stream, Sequence) or isinstance(z_stream, (str, bytes)):
                z_stream = m.get("z_returns")
            if not isinstance(z_stream, Sequence) or isinstance(z_stream, (str, bytes)):
                z_stream = ()
            expected_z = _finite(m.get("expected_z"), 0.0)
            c_state = evaluate_cusum_alpha_decay(
                sleeve_id,
                z_stream,
                expected_z=expected_z,
                config=cfg.cusum,
            )
            cusum_by_sleeve[sleeve_id] = c_state
            if c_state.quarantine_required:
                quarantined_sleeves.append(sleeve_id)
            elif c_state.status == "warn":
                warn_sleeves.append(sleeve_id)

    # 3. Transform each intent immutably
    iso_exact = {str(c).strip() for c in isolated_coins if str(c).strip()}
    iso_upper = {c.upper() for c in iso_exact}
    braked_already: set[str] = set()
    for raw_b in already_cusum_braked_sleeves:
        sb = str(raw_b or "").strip()
        if sb:
            braked_already.add(sb)
            braked_already.add(sb[3:] if sb.startswith("hl_") else f"hl_{sb}")
    shortfall_applied: dict[str, float] = {}
    rosm_iso_count = 0
    adjusted_intents: list[TargetIntent] = []

    for intent in intents:
        strat_id = str(intent.strategy_id)
        family = map_strategy_to_sleeve_family(strat_id)

        alpha = _finite(intent.alpha_bps, 0.0)
        risk_budget = max(0.0, _finite(intent.risk_budget_usd, 0.0))
        target_ntl = _finite(intent.target_signed_notional_usd, 0.0)

        # (a) Smooth regime alpha multiplier.
        # Two-sided cross-venue carry sleeves (CEXxDEX, Cross-DEX, HIP-3, Boros) earn funding
        # *dispersion* rather than directional positive funding, so they must not suffer the
        # 0.45x directional negative-funding penalty in ``negative_funding_squeeze`` (while still
        # respecting ``vol_shock_deleveraging`` deleveraging).
        if cfg.enable_regime_blending:
            low_sid = strat_id.lower()
            is_two_sided_spread_carry = family == "carry" and any(
                tok in low_sid for tok in ("cex_dex", "cross_dex", "hip3", "boros")
            )
            if is_two_sided_spread_carry:
                p_r = posterior.probabilities
                spread_mult = (
                    p_r.get("calm_positive_carry", 0.0) * 1.15
                    + p_r.get("negative_funding_squeeze", 0.0) * 1.05
                    + p_r.get("vol_shock_deleveraging", 0.0) * 0.55
                    + p_r.get("low_vol_chop", 0.0) * 0.85
                )
                alpha *= float(spread_mult)
            else:
                alpha = blend_regime_alpha({family: alpha}, posterior)[family]

        # (b) Empirical Bayes confidence scaling
        if cfg.enable_empirical_bayes:
            eb_est = _lookup_sleeve_entry(eb_by_sleeve, strat_id)
            if isinstance(eb_est, EmpiricalBayesEstimate):
                alpha *= eb_est.confidence_scale

        # (c) Page CUSUM alpha-decay brake + warn/quarantine budget compression
        if cfg.enable_cusum_brake and strat_id not in braked_already:
            c_state = _lookup_sleeve_entry(cusum_by_sleeve, strat_id)
            if isinstance(c_state, CusumDecayState):
                alpha *= c_state.budget_scale
                if c_state.status in {"warn", "quarantine"}:
                    risk_budget *= c_state.budget_scale
                    target_ntl *= c_state.budget_scale

        # (d) Paper -> Live Implementation Shortfall haircut (non-sign-flipping)
        if cfg.enable_shortfall_haircut:
            sf_raw = _lookup_sleeve_entry(shortfall_bps_by_sleeve, strat_id)
            if sf_raw is None:
                m_entry = _lookup_sleeve_entry(sleeve_metrics, strat_id)
                if isinstance(m_entry, Mapping):
                    sf_raw = m_entry.get("measured_shortfall_bps", m_entry.get("shortfall_bps"))
            sf_bps = max(0.0, _finite(sf_raw, 0.0))
            if sf_bps > 0.0:
                alpha_before = alpha
                alpha = apply_shortfall_haircut_bps(
                    alpha,
                    sf_bps,
                    weight=cfg.capacity_shortfall.shortfall_haircut_weight,
                    max_haircut_bps=cfg.capacity_shortfall.max_shortfall_haircut_bps,
                )
                haircut_delta = abs(alpha_before - alpha)
                if haircut_delta > 0.0:
                    shortfall_applied[strat_id] = max(
                        shortfall_applied.get(strat_id, 0.0),
                        round(haircut_delta, 6),
                    )

        # (e) Return-on-Stressed-Margin (RoSM) hurdle (2x penalty for isolated HIP-3 coins)
        if cfg.enable_rosm_hurdle:
            sym = str(intent.symbol or "").strip()
            only_isolated = (":" in sym) or (sym in iso_exact) or (sym.upper() in iso_upper)
            if only_isolated:
                rosm_iso_count += 1
            alpha = compute_rosm_hurdle_adjusted_alpha_bps(
                alpha,
                horizon_hours=max(0.0, _finite(intent.horizon_hours, 24.0)),
                leverage=cfg.default_leverage,
                only_isolated=only_isolated,
                idle_collateral_apr_pct=cfg.idle_collateral_apr_pct,
                isolated_margin_multiplier=cfg.capacity_shortfall.isolated_margin_multiplier,
            )

        adjusted_intents.append(
            replace(
                intent,
                alpha_bps=float(alpha),
                risk_budget_usd=float(risk_budget),
                target_signed_notional_usd=float(target_ntl),
            )
        )

    # 4. Dynamic idle-floor release diagnostics (exempt healthy active event-driven sleeves)
    exempt_floor_keys: set[str] = set()
    for raw_ex in idle_floor_exempt_sleeves:
        se = str(raw_ex or "").strip()
        if se:
            exempt_floor_keys.add(se)
            exempt_floor_keys.add(se[3:] if se.startswith("hl_") else f"hl_{se}")
    raw_floors_map = dict(base_floors or {})
    non_exempt_floors = {
        k: v for k, v in raw_floors_map.items() if str(k) not in exempt_floor_keys
    }
    idle_floor_release = compute_dynamic_idle_floor_release(
        non_exempt_floors,
        deployed_frac_by_sleeve or {},
        open_positions_by_sleeve or {},
        config=cfg.capacity_shortfall,
    )
    if exempt_floor_keys and raw_floors_map:
        adj_fl = dict(idle_floor_release.get("adjusted_floors") or {})
        rel_fl = dict(idle_floor_release.get("released_by_sleeve") or {})
        for k, raw_v in raw_floors_map.items():
            sk = str(k)
            if sk in exempt_floor_keys:
                adj_fl[sk] = float(max(0.0, _finite(raw_v, 0.0)))
                rel_fl[sk] = 0.0
        idle_floor_release = {
            **idle_floor_release,
            "adjusted_floors": adj_fl,
            "released_by_sleeve": rel_fl,
            "released_total_weight": float(sum(rel_fl.values())),
        }

    # 5. Counterfactual benchmark & bounded turnover-aversion calibration
    cf_map = counterfactual_series or {}
    cf_report = evaluate_counterfactual_calibration(
        cf_map.get("active_net_returns_bps") or (),
        cf_map.get("no_trade_returns_bps") or (),
        cf_map.get("equal_weight_returns_bps") or (),
        cf_map.get("tier0_hlp_returns_bps") or (),
        current_gamma=current_gamma,
        current_deadband_pct=current_deadband_pct,
        config=cfg.counterfactual,
    )

    evaluation = SmartAutopilotEvaluation(
        regime=posterior,
        empirical_bayes=eb_by_sleeve,
        cusum_decay=cusum_by_sleeve,
        quarantined_sleeves=sorted(quarantined_sleeves),
        warn_sleeves=sorted(warn_sleeves),
        idle_floor_release=idle_floor_release,
        counterfactual=cf_report,
        shortfall_haircut_bps_applied=shortfall_applied,
        rosm_isolated_penalty_applied_count=rosm_iso_count,
    )
    return adjusted_intents, blended_cov, evaluation
