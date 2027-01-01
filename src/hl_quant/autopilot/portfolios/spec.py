"""Portfolio configs: one YAML file per portfolio in ``config/portfolios/``.

A portfolio is one Autopilot-style fund with its own capital, sleeve selection, allocator and limits.
Portfolios do not trade: they hold virtual shares of the shared paper books (the child sleeves), so a
new portfolio adds no trades and no costs to the books. Each one keeps its own NAV, ticks and
rebalances in ``<data_root>/hl_portfolios/<id>/``.

The live fund itself is ``autopilot.yaml`` with ``runner: primary``: it keeps its own job and state
directory (``hl_autopilot``), and its file is the fund's policy: the tick and the minute risk watch both
read it through ``primary_policy``. Changing the fund's allocator or limits is an edit of that file
(reverted with git). Its file must spell out every limit (no risk profile defaults that code could move).

Every file, the live fund's included, is held to the safety ceilings in code (``SAFETY_CEILINGS``,
``MAX_ACTIVE_SLEEVE_WEIGHT``) and may not give weight to a quarantined sleeve: a file above a ceiling is
rejected with ``PortfolioConfigError``, never clipped. The one exception is ``risk_profile: none`` with the
``model`` allocator: a virtual portfolio with no limits at all, kept only as the unconstrained control of the
forward trial (profile A). It never trades, the live fund's file cannot take it (the live fund lists every
limit), and the Promotion Gate never marks it ready.

An unknown key in any section and a value of another type (``enabled: "false"``) are rejected too: nothing is
coerced or left at its default because of a typo. A section left empty (``null``) is the same as no section.

A portfolio may belong to a cohort: ``cohort: {id: forward_trial, arm: A}`` makes it one arm of the forward
trial of Autopilot risk profiles (``config/portfolios/trial_*.yaml``). The arms tick like every other virtual
portfolio; :mod:`.cohort` scores them together.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from pathlib import Path
import sys
import re
from typing import Any

from hl_quant.autopilot.config import DEFAULT_BASE_WEIGHTS
from hl_quant.autopilot.evidence_allocation import EvidencePolicy
from hl_quant.autopilot.risk_budget import (
    DOUBLE_RISK,
    MAX_ACTIVE_SLEEVE_WEIGHT,
    NEUTRAL,
    QUARANTINE,
    RESERVE,
    SAFETY_CEILINGS,
    V1_TARGETS,
    FixedTargetPolicy,
    PaperRiskPolicy,
)
from hl_quant.common.config_loader import default_config_root, load_yaml_config
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVES
from hl_quant.common.portfolio_store import PORTFOLIOS_DIR, PRIMARY_ID, is_portfolio_id, portfolio_store
from hl_quant.autopilot.portfolios.allocators import (
    ALLOCATORS,
    AiDecisionPolicy,
    EvidencePortfolioPolicy,
    SleeveSelection,
    StatisticalPolicy,
    VolTargetSharpePolicy,
)

RUNNERS = ("primary", "virtual")
# Cohorts a portfolio can join (``cohort.id``); an arm is one capital letter, unique in its cohort.
COHORTS = ("forward_trial", "ai_arena", "v6")
# ``risk_profile`` of a virtual portfolio without limits (forward-trial profile A, ``model`` allocator only).
NO_LIMITS = "none"
_ARM = re.compile(r"^[A-Z]$")
RISK_PROFILES: dict[str, PaperRiskPolicy] = {
    "paper": PaperRiskPolicy(),
    "double_risk": DOUBLE_RISK,
    "neutral": NEUTRAL,
}
FIXED_PRESETS = {"v1": V1_TARGETS}
SLEEVES = frozenset(DEFAULT_BASE_WEIGHTS) | {"hyperevm_yield_stack"}
_LIMIT_FIELDS = frozenset(f.name for f in fields(PaperRiskPolicy))
_BOOL_LIMITS = frozenset(f.name for f in fields(PaperRiskPolicy) if isinstance(f.default, bool))
# Sleeves whose weight is not an active bet: the Tier-0 reserve and the passive yield stack.
_PASSIVE = frozenset({RESERVE, "hyperevm_yield_stack"})
_REBALANCE_OVERRIDE_PARAMS = frozenset(
    {"max_rebalance_payback_days", "min_rebalance_gain_to_cost_ratio", "target_weight_ewma_alpha"}
)
_EVIDENCE_PARAMS = (
    (frozenset(f.name for f in fields(EvidencePolicy)) - _LIMIT_FIELDS - {"allocator"})
    | _REBALANCE_OVERRIDE_PARAMS
    | {"own_sleeve_caps"}
)
_STAT_PARAMS = (
    frozenset(
        {
            "core",
            "active_budget",
            "max_sleeve_weight",
            "min_history_days",
            "lookback_days",
            "incubation_weight",
            "mean_shrink_days",
            "own_sleeve_caps",
        }
    )
    | _REBALANCE_OVERRIDE_PARAMS
)
_AI_PARAMS = frozenset(
    {
        "strategy_kind",
        "model_id",
        "cadence_hours",
        "decision_ttl_hours",
        "bounded_tilt_max",
        "base_weights",
        "stage_models",
        "champion_min_days",
        "champion_hysteresis_usd",
        "champion_cooldown_hours",
        "champion_confirm_ticks",
        "champion_max_drawdown_pct",
    }
)
_AI_STRATEGY_KINDS = frozenset({"solo", "median", "council_3stage", "champion"})
# The keys of a file, per section. An unknown key is a typo: left alone, its setting silently became the default.
_TOP_KEYS = frozenset(
    {
        "id",
        "name",
        "runner",
        "enabled",
        "description",
        "capital_usd",
        "cohort",
        "risk_profile",
        "limits",
        "allocator",
        "selection",
    }
)
_ALLOCATOR_KEYS = {"model": frozenset({"type"}), "fixed": frozenset({"type", "name", "preset", "targets"})}
_PARAMS_ALLOCATOR_KEYS = frozenset({"type", "name", "params"})  # every other allocator
# The policy whose fields declare the types of ``allocator.params`` (``StatisticalPolicy`` for the rest).
_PARAM_OWNERS: dict[str, type] = {
    "evidence": EvidencePortfolioPolicy,
    "ai_decision": AiDecisionPolicy,
    "vol_target_sharpe": VolTargetSharpePolicy,
}
# Allowed ranges of the ``vol_target_sharpe`` numbers that no other check covers.
_VOL_TARGET_RANGES = {
    "reserve_floor": (0.0, 1.0),
    "target_ann_vol_pct": (0.1, 20.0),
    "vol_floor_pct": (0.1, 50.0),
    "min_vol_scale": (0.0, 1.0),
    "sharpe_blend": (0.0, 1.0),
}


class PortfolioConfigError(ValueError):
    """A portfolio file that cannot be run as written."""


def _is_number(raw: Any) -> bool:
    return isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw)


def _check_types(section: dict[str, Any], owner: type, where: str) -> None:
    """Every scalar of ``section`` has the type its field of the dataclass ``owner`` declares; nothing is coerced.

    ``where`` is the prefix of a key in the error message, separator included.
    """
    declared = {f.name: str(f.type) for f in fields(owner)}
    for key, raw in section.items():
        kind, _, optional = declared.get(key, "").partition(" | ")
        if raw is None and optional:
            continue
        if kind == "bool" and not isinstance(raw, bool):
            raise PortfolioConfigError(f"{where}{key} must be true or false")
        if kind == "int" and (isinstance(raw, bool) or not isinstance(raw, int)):
            raise PortfolioConfigError(f"{where}{key} must be an integer")
        if kind == "float" and not _is_number(raw):
            raise PortfolioConfigError(f"{where}{key} must be a finite number")
        if kind == "str" and not isinstance(raw, str):
            raise PortfolioConfigError(f"{where}{key} must be text")


def _section(doc: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    """The mapping under ``key``; ``{}`` when the file has no such key or left the section empty (``null``)."""
    raw = doc.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise PortfolioConfigError(f"{where}: {key} must be a mapping")
    return raw


@dataclass(frozen=True)
class PortfolioSpec:
    id: str
    name: str
    runner: str
    allocator: str
    # ``None`` only for a ``model`` portfolio with ``risk_profile: none`` (no limits at all).
    policy: PaperRiskPolicy | None
    description: str = ""
    enabled: bool = True
    capital_usd: float | None = None
    cohort: str | None = None
    arm: str | None = None

    @property
    def is_primary(self) -> bool:
        return self.runner == "primary"

    def state_dir(self, data_root: Path) -> Path:
        return portfolio_store(data_root, self.id).root


def _sleeve_weights(
    raw: Any, where: str, *, keep_order: bool = False, allow_shadow: bool = False
) -> tuple[tuple[str, float], ...]:
    """Sleeve weights of a file. Fixed targets keep the file's order: it is part of the fund's config hash."""
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise PortfolioConfigError(f"{where}: expected a mapping of sleeve -> weight")
    allowed_set = SLEEVES | SHADOW_ORTHOGONAL_SLEEVES if allow_shadow else SLEEVES
    out = []
    for key, value in raw.items():
        name = str(key)
        if name not in allowed_set:
            raise PortfolioConfigError(f"{where}: unknown sleeve {name!r}")
        weight = float(value) if _is_number(value) else math.nan
        if not 0.0 <= weight <= 1.0:
            raise PortfolioConfigError(f"{where}: weight of {name} must be within [0, 1]")
        out.append((name, weight))
    if sum(w for _, w in out) > 1.0 + 1e-9:
        raise PortfolioConfigError(f"{where}: weights add up to more than 100%")
    return tuple(out) if keep_order else tuple(sorted(out))


def _selection(raw: dict[str, Any], where: str, *, allow_shadow: bool = False) -> SleeveSelection:
    unknown = set(raw) - {"allowed", "min_track_days", "min_sharpe", "max_drawdown_pct"}
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown keys {sorted(unknown)}")
    _check_types(raw, SleeveSelection, f"{where}.")
    listed = raw.get("allowed", [])
    if not isinstance(listed, list):
        raise PortfolioConfigError(f"{where}.allowed must be a list of sleeves")
    allowed = tuple(sorted(str(s) for s in listed))
    allowed_set = SLEEVES | SHADOW_ORTHOGONAL_SLEEVES if allow_shadow else SLEEVES
    bad = [s for s in allowed if s not in allowed_set]
    if bad:
        raise PortfolioConfigError(f"{where}: unknown sleeves {bad}")
    min_sharpe = raw.get("min_sharpe")
    max_dd = raw.get("max_drawdown_pct")
    return SleeveSelection(
        allowed=allowed,
        min_track_days=float(raw.get("min_track_days") or 0.0),
        min_sharpe=None if min_sharpe is None else float(min_sharpe),
        max_drawdown_pct=None if max_dd is None else float(max_dd),
    )


def _limits(doc: dict[str, Any], where: str, *, primary: bool = False) -> dict[str, Any] | None:
    overrides = _section(doc, "limits", where)
    unknown = set(overrides) - _LIMIT_FIELDS
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown limits {sorted(unknown)}")
    for key, value in overrides.items():
        if key in _BOOL_LIMITS:
            if not isinstance(value, bool):
                raise PortfolioConfigError(f"{where}: limits.{key} must be true or false")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise PortfolioConfigError(f"{where}: limits.{key} must be a finite number")
    if primary:
        # The live fund's file is its whole policy: no profile defaults that a code change could move.
        if "risk_profile" in doc:
            raise PortfolioConfigError(f"{where}: the live fund lists its limits, it takes no risk_profile")
        missing = _LIMIT_FIELDS - set(overrides)
        if missing:
            raise PortfolioConfigError(f"{where}: the live fund must list every limit, missing {sorted(missing)}")
        values: dict[str, Any] = {k: v if k in _BOOL_LIMITS else float(v) for k, v in overrides.items()}
        base = PaperRiskPolicy(**values)
    else:
        profile = doc.get("risk_profile", "neutral")
        if not isinstance(profile, str):
            raise PortfolioConfigError(f"{where}: risk_profile must be text")
        if profile == NO_LIMITS:
            if overrides:
                raise PortfolioConfigError(f"{where}: risk_profile none takes no limits")
            return None
        if profile not in RISK_PROFILES:
            raise PortfolioConfigError(f"{where}: risk_profile must be one of {sorted([*RISK_PROFILES, NO_LIMITS])}")
        base = replace(RISK_PROFILES[profile], **overrides)
    return {f.name: getattr(base, f.name) for f in fields(PaperRiskPolicy)}


def check_safety_ceilings(policy: PaperRiskPolicy, where: str, *, primary: bool) -> None:
    """Reject a policy above any safety ceiling in code. Nothing is clipped: the file is wrong."""
    for key, ceiling in SAFETY_CEILINGS.items():
        value = float(getattr(policy, key))
        if not math.isfinite(value) or value < 0.0:
            raise PortfolioConfigError(f"{where}: {key} must be a finite number >= 0")
        if value > ceiling:
            raise PortfolioConfigError(f"{where}: {key}={value:g} is above its safety ceiling {ceiling:g}")
    if not (0.5 < float(policy.coin_cap_headroom) <= 1.0):
        raise PortfolioConfigError(f"{where}: coin_cap_headroom must be in (0.5, 1.0]")
    if policy.sleeve_dd_scale <= 0.0:
        raise PortfolioConfigError(f"{where}: sleeve_dd_scale must be above 0")
    if primary and policy.net_delta_cap <= 0.0:
        raise PortfolioConfigError(f"{where}: the live fund needs net_delta_cap above 0 (0 disables the limit)")
    if primary and policy.coin_risk_cap <= 0.0:
        raise PortfolioConfigError(f"{where}: the live fund needs coin_risk_cap above 0 (0 disables the limit)")
    weights: list[tuple[str, float]] = []
    if isinstance(policy, FixedTargetPolicy):
        weights += list(policy.targets)
    if isinstance(policy, StatisticalPolicy):
        weights += list(policy.core)
    if isinstance(policy, AiDecisionPolicy):
        weights += list(policy.base_weights)
    quarantined = policy.quarantined_sleeves() if policy is not None else QUARANTINE
    for key, weight in weights:
        if key in quarantined:
            raise PortfolioConfigError(f"{where}: {key} is quarantined from the fund and cannot take weight")
        if key not in _PASSIVE and weight > MAX_ACTIVE_SLEEVE_WEIGHT:
            raise PortfolioConfigError(
                f"{where}: weight {weight:g} of {key} is above the per-sleeve ceiling {MAX_ACTIVE_SLEEVE_WEIGHT:g}"
            )
    cap = getattr(policy, "max_sleeve_weight", None)
    if cap is not None and float(cap) > MAX_ACTIVE_SLEEVE_WEIGHT:
        raise PortfolioConfigError(
            f"{where}: max_sleeve_weight {float(cap):g} is above the per-sleeve ceiling {MAX_ACTIVE_SLEEVE_WEIGHT:g}"
        )


def build_policy(doc: dict[str, Any], where: str, *, primary: bool = False) -> tuple[str, PaperRiskPolicy | None]:
    """The allocator id and the risk policy (limits + allocator plug-in) of one portfolio file.

    The policy is checked against the safety ceilings; ``primary`` adds the live fund's stricter rules. The
    policy is ``None`` only for a virtual ``model`` portfolio with ``risk_profile: none`` (see the module doc).
    """
    kind, policy = _build_policy(doc, where, primary=primary)
    if policy is not None:
        check_safety_ceilings(policy, where, primary=primary)
    return kind, policy


_FINZDATA_MACRO_PARAMS: frozenset[str] = frozenset(
    {
        "enable_finzdata_macro_filter",
        "finzdata_stress_prob_threshold",
        "finzdata_risk_off_threshold",
        "finzdata_macro_stressed_scale",
    }
)


def _validate_finzdata_macro_params(vts: dict[str, Any], where: str) -> None:
    """Validate FinzData macro-stress filter parameters for ``vol_target_sharpe`` policies."""
    if "enable_finzdata_macro_filter" in vts and not isinstance(vts["enable_finzdata_macro_filter"], bool):
        raise PortfolioConfigError(f"{where}: allocator.params.enable_finzdata_macro_filter must be true or false")
    if "finzdata_stress_prob_threshold" in vts:
        raw_fp = vts["finzdata_stress_prob_threshold"]
        if (
            isinstance(raw_fp, bool)
            or not isinstance(raw_fp, (int, float))
            or not math.isfinite(raw_fp)
            or not (0.0 < float(raw_fp) <= 1.0)
        ):
            raise PortfolioConfigError(
                f"{where}: allocator.params.finzdata_stress_prob_threshold must be a finite number in (0, 1]"
            )
        vts["finzdata_stress_prob_threshold"] = float(raw_fp)
    if "finzdata_risk_off_threshold" in vts:
        raw_ro = vts["finzdata_risk_off_threshold"]
        if isinstance(raw_ro, bool) or not isinstance(raw_ro, int) or not (1 <= raw_ro <= 7):
            raise PortfolioConfigError(
                f"{where}: allocator.params.finzdata_risk_off_threshold must be an integer in [1, 7]"
            )
        vts["finzdata_risk_off_threshold"] = int(raw_ro)
    if "finzdata_macro_stressed_scale" in vts:
        raw_fs = vts["finzdata_macro_stressed_scale"]
        if (
            isinstance(raw_fs, bool)
            or not isinstance(raw_fs, (int, float))
            or not math.isfinite(raw_fs)
            or not (0.0 <= float(raw_fs) <= 1.0)
        ):
            raise PortfolioConfigError(
                f"{where}: allocator.params.finzdata_macro_stressed_scale must be a finite number in [0, 1]"
            )
        vts["finzdata_macro_stressed_scale"] = float(raw_fs)


def _build_policy(doc: dict[str, Any], where: str, *, primary: bool) -> tuple[str, PaperRiskPolicy | None]:
    alloc = _section(doc, "allocator", where)
    kind = str(alloc.get("type") or "")
    if kind not in ALLOCATORS:
        raise PortfolioConfigError(f"{where}: allocator.type must be one of {list(ALLOCATORS)}")
    unknown = set(alloc) - _ALLOCATOR_KEYS.get(kind, _PARAMS_ALLOCATOR_KEYS)
    if unknown:
        raise PortfolioConfigError(f"{where}: a {kind} allocator takes no {', '.join(sorted(unknown))}")
    params = _section(alloc, "params", f"{where}: allocator")
    _check_types(alloc, FixedTargetPolicy, f"{where}: allocator.")
    _check_types(params, _PARAM_OWNERS.get(kind, StatisticalPolicy), f"{where}: allocator.params.")
    limits = _limits(doc, where, primary=primary)
    allow_shadow_early = kind == "vol_target_sharpe" and not primary and bool(params.get("allow_shadow_sleeves", False))
    selection = _selection(_section(doc, "selection", where), f"{where}: selection", allow_shadow=allow_shadow_early)
    if kind == "model":
        # The Autopilot model's own targets: nothing to configure but the limits.
        if params or selection != SleeveSelection() or set(alloc) - {"type"}:
            raise PortfolioConfigError(f"{where}: a model allocator takes no name, params or selection")
        return kind, None if limits is None else PaperRiskPolicy(**limits)
    if limits is None:
        raise PortfolioConfigError(f"{where}: risk_profile none is only for the model allocator")
    # The policy name is recorded in the tick journal and in the config hash; it defaults to the id.
    name = alloc["name"] if "name" in alloc else str(doc["id"])
    if not is_portfolio_id(name):
        raise PortfolioConfigError(f"{where}: allocator.name must match ^[a-z][a-z0-9_]{{1,39}}$")
    if kind == "fixed":
        preset = alloc.get("preset")
        if preset is not None:
            if not isinstance(preset, str) or preset not in FIXED_PRESETS:
                raise PortfolioConfigError(f"{where}: unknown fixed preset {preset!r}")
            targets = FIXED_PRESETS[preset]
        else:
            targets = _sleeve_weights(alloc.get("targets"), f"{where}: allocator.targets", keep_order=True)
        if not targets:
            raise PortfolioConfigError(f"{where}: a fixed allocator needs targets or a preset")
        if selection != SleeveSelection():
            raise PortfolioConfigError(f"{where}: a fixed allocator selects its sleeves by its targets")
        return kind, FixedTargetPolicy(**limits, targets=tuple(targets), name=name)
    if kind == "evidence":
        unknown = set(params) - _EVIDENCE_PARAMS
        if unknown:
            raise PortfolioConfigError(f"{where}: unknown evidence params {sorted(unknown)}")
        ev_params = dict(params)
        for key in _REBALANCE_OVERRIDE_PARAMS & set(ev_params):
            raw_v = ev_params[key]
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(raw_v):
                raise PortfolioConfigError(f"{where}: allocator.params.{key} must be a finite number")
            if key == "target_weight_ewma_alpha" and not (0.0 < float(raw_v) <= 1.0):
                raise PortfolioConfigError(f"{where}: allocator.params.{key} must be in (0, 1]")
            if key != "target_weight_ewma_alpha" and float(raw_v) < 0.0:
                raise PortfolioConfigError(f"{where}: allocator.params.{key} must be >= 0")
            ev_params[key] = float(raw_v)
        _check_own_sleeve_caps(ev_params, selection, where)
        return kind, EvidencePortfolioPolicy(**limits, **ev_params, name=name, selection=selection)
    if kind == "ai_decision":
        unknown = set(params) - _AI_PARAMS
        if unknown:
            raise PortfolioConfigError(f"{where}: unknown ai_decision params {sorted(unknown)}")
        ai_params = dict(params)
        strategy_kind = ai_params.get("strategy_kind", "solo")
        if strategy_kind not in _AI_STRATEGY_KINDS:
            raise PortfolioConfigError(f"{where}: strategy_kind must be one of {sorted(_AI_STRATEGY_KINDS)}")
        ai_params["strategy_kind"] = strategy_kind
        ai_params["base_weights"] = _sleeve_weights(ai_params.get("base_weights"), f"{where}: allocator.params.base_weights")
        if "stage_models" in ai_params:
            raw_stages = ai_params["stage_models"]
            if not isinstance(raw_stages, (list, tuple)) or any(
                not isinstance(m, str) or not m.strip() for m in raw_stages
            ):
                raise PortfolioConfigError(f"{where}: allocator.params.stage_models must be a list of non-empty strings")
            ai_params["stage_models"] = tuple(m.strip() for m in raw_stages)
        for int_key in ("champion_min_days", "champion_confirm_ticks"):
            if int_key in ai_params:
                raw_v = ai_params[int_key]
                if isinstance(raw_v, bool) or not isinstance(raw_v, int) or raw_v < 1:
                    raise PortfolioConfigError(f"{where}: allocator.params.{int_key} must be an integer >= 1")
        for float_key in ("champion_hysteresis_usd", "champion_cooldown_hours"):
            if float_key in ai_params:
                raw_v = ai_params[float_key]
                if (
                    isinstance(raw_v, bool)
                    or not isinstance(raw_v, (int, float))
                    or not math.isfinite(raw_v)
                    or float(raw_v) < 0.0
                ):
                    raise PortfolioConfigError(f"{where}: allocator.params.{float_key} must be a finite number >= 0")
                ai_params[float_key] = float(raw_v)
        if "champion_max_drawdown_pct" in ai_params:
            raw_dd = ai_params["champion_max_drawdown_pct"]
            if (
                isinstance(raw_dd, bool)
                or not isinstance(raw_dd, (int, float))
                or not math.isfinite(raw_dd)
                or not (0.0 < float(raw_dd) <= 10.0)
            ):
                raise PortfolioConfigError(
                    f"{where}: allocator.params.champion_max_drawdown_pct must be a finite number in (0, 10]"
                )
            ai_params["champion_max_drawdown_pct"] = float(raw_dd)
        return kind, AiDecisionPolicy(**limits, **ai_params, name=name, portfolio_id=str(doc["id"]), selection=selection)
    if kind == "vol_target_sharpe":
        allow_shadow = bool(params.get("allow_shadow_sleeves", False))
        if primary and allow_shadow:
            raise PortfolioConfigError(f"{where}: primary portfolio cannot enable allow_shadow_sleeves")
        vts_params = (_STAT_PARAMS - {"own_sleeve_caps"}) | {  # it always sizes its sleeves by its own cap
            "target_ann_vol_pct",
            "vol_floor_pct",
            "min_vol_scale",
            "sharpe_blend",
            "reserve_floor",
            "prior_weights",
            "allow_shadow_sleeves",
            "max_rebalance_payback_days",
            "min_rebalance_gain_to_cost_ratio",
            "enable_regime_shift_guard",
            "enable_dvol_vrp_filter",
            "dvol_vrp_threshold_pct",
            "dvol_vrp_negative_scale",
            "enable_cboe_skew_filter",
            "cboe_skew_threshold",
            "cboe_skew_high_scale",
            "enable_xs_payback_alignment",
            "freeze_allows_carry_swaps",
            "limit_holdings_vol",
            "evidence_full_t",
            "micro_alpha_unproven_cap_weight",
        }
        unknown = set(params) - vts_params - _FINZDATA_MACRO_PARAMS
        if unknown:
            raise PortfolioConfigError(f"{where}: unknown {kind} params {sorted(unknown)}")
        vts = dict(params)
        for key, (low, high) in _VOL_TARGET_RANGES.items():
            if key in vts and not low <= vts[key] <= high:
                raise PortfolioConfigError(f"{where}: allocator.params.{key} must be within [{low:g}, {high:g}]")
        if "evidence_full_t" in vts:
            raw_t = vts["evidence_full_t"]
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not 0.0 <= float(raw_t) <= 10.0:
                raise PortfolioConfigError(f"{where}: allocator.params.evidence_full_t must be within [0, 10]")
            vts["evidence_full_t"] = float(raw_t)
        if "micro_alpha_unproven_cap_weight" in vts and vts["micro_alpha_unproven_cap_weight"] is not None:
            raw_ma_cap = vts["micro_alpha_unproven_cap_weight"]
            if (
                isinstance(raw_ma_cap, bool)
                or not isinstance(raw_ma_cap, (int, float))
                or not math.isfinite(raw_ma_cap)
                or not 0.0 <= float(raw_ma_cap) <= 1.0
            ):
                raise PortfolioConfigError(
                    f"{where}: allocator.params.micro_alpha_unproven_cap_weight must be a finite number within [0, 1]"
                )
            vts["micro_alpha_unproven_cap_weight"] = float(raw_ma_cap)
        if "dvol_vrp_threshold_pct" in vts:
            raw_thr = vts["dvol_vrp_threshold_pct"]
            if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float)) or not math.isfinite(raw_thr):
                raise PortfolioConfigError(f"{where}: allocator.params.dvol_vrp_threshold_pct must be a finite number")
            vts["dvol_vrp_threshold_pct"] = float(raw_thr)
        if "dvol_vrp_negative_scale" in vts:
            raw_sc = vts["dvol_vrp_negative_scale"]
            if (
                isinstance(raw_sc, bool)
                or not isinstance(raw_sc, (int, float))
                or not math.isfinite(raw_sc)
                or not (0.0 <= float(raw_sc) <= 1.0)
            ):
                raise PortfolioConfigError(
                    f"{where}: allocator.params.dvol_vrp_negative_scale must be a finite number in [0, 1]"
                )
            vts["dvol_vrp_negative_scale"] = float(raw_sc)
        if "cboe_skew_threshold" in vts:
            raw_sk_thr = vts["cboe_skew_threshold"]
            if isinstance(raw_sk_thr, bool) or not isinstance(raw_sk_thr, (int, float)) or not math.isfinite(raw_sk_thr) or float(raw_sk_thr) <= 0.0:
                raise PortfolioConfigError(
                    f"{where}: allocator.params.cboe_skew_threshold must be a positive finite number"
                )
            vts["cboe_skew_threshold"] = float(raw_sk_thr)
        if "cboe_skew_high_scale" in vts:
            raw_sk_sc = vts["cboe_skew_high_scale"]
            if (
                isinstance(raw_sk_sc, bool)
                or not isinstance(raw_sk_sc, (int, float))
                or not math.isfinite(raw_sk_sc)
                or not (0.0 <= float(raw_sk_sc) <= 1.0)
            ):
                raise PortfolioConfigError(
                    f"{where}: allocator.params.cboe_skew_high_scale must be a finite number in [0, 1]"
                )
            vts["cboe_skew_high_scale"] = float(raw_sk_sc)
        _validate_finzdata_macro_params(vts, where)
        _validate_stat_params(vts, where, allow_shadow=allow_shadow)
        vts["prior_weights"] = _sleeve_weights(
            vts.get("prior_weights"), f"{where}: allocator.params.prior_weights", allow_shadow=allow_shadow
        )
        return kind, VolTargetSharpePolicy(**limits, **vts, name=name, method=kind, selection=selection)
    unknown = set(params) - _STAT_PARAMS
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown {kind} params {sorted(unknown)}")
    stat = dict(params)
    _validate_stat_params(stat, where)
    _check_own_sleeve_caps(stat, selection, where)
    return kind, StatisticalPolicy(**limits, **stat, name=name, method=kind, selection=selection)


def _check_own_sleeve_caps(params: dict[str, Any], selection: SleeveSelection, where: str) -> None:
    flag = params.get("own_sleeve_caps", False)
    if not isinstance(flag, bool):
        raise PortfolioConfigError(f"{where}: allocator.params.own_sleeve_caps must be true or false")
    if flag and not selection.allowed:
        raise PortfolioConfigError(f"{where}: own_sleeve_caps needs selection.allowed (the sleeves it caps)")


def _validate_stat_params(stat: dict[str, Any], where: str, *, allow_shadow: bool = False) -> None:
    """Validate shared statistical allocator parameters for statistical and vol_target_sharpe policies."""
    for key in _REBALANCE_OVERRIDE_PARAMS & set(stat):
        raw_v = stat[key]
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(raw_v):
            raise PortfolioConfigError(f"{where}: allocator.params.{key} must be a finite number")
        if key == "target_weight_ewma_alpha" and not (0.0 < float(raw_v) <= 1.0):
            raise PortfolioConfigError(f"{where}: allocator.params.{key} must be in (0, 1]")
        if key != "target_weight_ewma_alpha" and float(raw_v) < 0.0:
            raise PortfolioConfigError(f"{where}: allocator.params.{key} must be >= 0")
        stat[key] = float(raw_v)
    stat["core"] = _sleeve_weights(stat.get("core"), f"{where}: allocator.params.core", allow_shadow=allow_shadow)
    for key in ("active_budget", "max_sleeve_weight", "incubation_weight"):
        if key in stat:
            raw_w = stat[key]
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)) or not math.isfinite(raw_w):
                raise PortfolioConfigError(f"{where}: {key} must be a finite number within [0, 1]")
            if not 0.0 <= float(raw_w) <= 1.0:
                raise PortfolioConfigError(f"{where}: {key} must be within [0, 1]")
    for int_key in ("min_history_days", "lookback_days"):
        if int_key in stat:
            raw_i = stat[int_key]
            if isinstance(raw_i, bool) or not isinstance(raw_i, int) or raw_i < 2:
                raise PortfolioConfigError(f"{where}: allocator.params.{int_key} must be an integer >= 2")
    if "mean_shrink_days" in stat:
        raw_ms = stat["mean_shrink_days"]
        if (
            isinstance(raw_ms, bool)
            or not isinstance(raw_ms, (int, float))
            or not math.isfinite(raw_ms)
            or float(raw_ms) < 0.0
        ):
            raise PortfolioConfigError(f"{where}: allocator.params.mean_shrink_days must be a finite number >= 0")
    if sum(w for _, w in stat["core"]) + float(stat.get("active_budget", StatisticalPolicy.active_budget)) > 1.0 + 1e-9:
        raise PortfolioConfigError(f"{where}: core plus active_budget exceed 100%")


def _cohort(raw: Any, where: str) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, dict) or set(raw) != {"id", "arm"}:
        raise PortfolioConfigError(f"{where}: cohort must be a mapping with id and arm")
    cohort, arm = str(raw["id"]), str(raw["arm"])
    if cohort not in COHORTS:
        raise PortfolioConfigError(f"{where}: cohort.id must be one of {list(COHORTS)}")
    if not _ARM.match(arm):
        raise PortfolioConfigError(f"{where}: cohort.arm must be one capital letter")
    return cohort, arm


def parse_portfolio(doc: Any, where: str) -> PortfolioSpec:
    if not isinstance(doc, dict):
        raise PortfolioConfigError(f"{where}: expected a mapping")
    unknown = set(doc) - _TOP_KEYS
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown keys {sorted(unknown)}")
    _check_types({k: v for k, v in doc.items() if k not in ("allocator", "cohort")}, PortfolioSpec, f"{where}: ")
    pid = str(doc.get("id") or "")
    if not is_portfolio_id(pid):
        raise PortfolioConfigError(f"{where}: id must match ^[a-z][a-z0-9_]{{1,39}}$")
    runner = str(doc.get("runner") or "virtual")
    if runner not in RUNNERS:
        raise PortfolioConfigError(f"{where}: runner must be one of {list(RUNNERS)}")
    if (runner == "primary") != (pid == PRIMARY_ID):
        raise PortfolioConfigError(f"{where}: only the {PRIMARY_ID!r} portfolio runs as primary")
    capital = doc.get("capital_usd")
    if capital is not None and float(capital) <= 0:
        raise PortfolioConfigError(f"{where}: capital_usd must be positive")
    allocator, policy = build_policy(doc, where, primary=runner == "primary")
    cohort, arm = _cohort(doc.get("cohort"), where)
    if cohort is not None and runner == "primary":
        raise PortfolioConfigError(f"{where}: the live fund is no cohort arm")
    if cohort == "v6" or pid.startswith("v6_"):
        from hl_quant.autopilot.portfolios.v6 import V6Policy
        from hl_quant.common.v6_books import BASIS, V6_ARMS

        if cohort != "v6" or arm is None or dict(zip(V6_ARMS, "ABCDE", strict=True)).get(pid) != arm or not isinstance(policy, VolTargetSharpePolicy):
            raise PortfolioConfigError(f"{where}: invalid V6 portfolio or arm")
        allowed = {BASIS} if arm in ("D", "E") else set()
        chosen = set(policy.selection.allowed or ()) | set(dict(policy.prior_weights)) | set(dict(policy.core))
        if (chosen & SHADOW_ORTHOGONAL_SLEEVES) - allowed or set(dict(policy.core)) & SHADOW_ORTHOGONAL_SLEEVES:
            raise PortfolioConfigError(f"{where}: invalid V6 research sleeve")
        # Accept Basis in the selection parser only. Maintain V5 PAP graduation and all other quarantines.
        policy = replace(policy, allow_shadow_sleeves=False)
        if arm != "A":
            policy = V6Policy(**vars(policy), arm=arm)
    return PortfolioSpec(
        id=pid,
        name=str(doc.get("name") or pid),
        runner=runner,
        allocator=allocator,
        policy=policy,
        description=str(doc.get("description") or "").strip(),
        enabled=doc.get("enabled", True),
        capital_usd=None if capital is None else float(capital),
        cohort=cohort,
        arm=arm,
    )


def primary_policy(config_root: Path | None = None) -> PaperRiskPolicy:
    """The live fund's policy, from ``<config_root>/portfolios/autopilot.yaml`` (the repository's by default).

    Only that file is read, so a broken research portfolio never stops the fund. A missing or invalid file
    raises: the fund does not tick (and the risk watch does not run) on a policy nobody wrote.
    """
    path = (config_root or default_config_root()) / "portfolios" / f"{PRIMARY_ID}.yaml"
    where = path.name
    try:
        doc = load_yaml_config(path)
    except (FileNotFoundError, ValueError) as exc:
        raise PortfolioConfigError(f"{where}: {exc}") from exc
    spec = parse_portfolio(doc, where)
    if not spec.is_primary or spec.policy is None:
        raise PortfolioConfigError(f"{where}: the live fund's file must declare runner: primary")
    return spec.policy


def load_portfolio_specs(config_root: Path) -> list[PortfolioSpec]:
    """Every portfolio file under ``<config_root>/portfolios``, sorted by id. Raises on any invalid file."""
    directory = config_root / "portfolios"
    specs: list[PortfolioSpec] = []
    seen: set[str] = set()
    arms: set[tuple[str, str]] = set()
    for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else ():
        try:
            # The shared loader: safe_load plus the protected-key check every config file must pass.
            doc = load_yaml_config(path)
        except ValueError as exc:  # a non-mapping root or a protected (secret / execution) key
            raise PortfolioConfigError(f"{path.name}: {exc}") from exc
        spec = parse_portfolio(doc, path.name)
        if spec.id in seen:
            raise PortfolioConfigError(f"{path.name}: duplicate portfolio id {spec.id!r}")
        seen.add(spec.id)
        if spec.cohort is not None and spec.arm is not None:
            if (spec.cohort, spec.arm) in arms:
                raise PortfolioConfigError(f"{path.name}: duplicate arm {spec.arm} of cohort {spec.cohort}")
            arms.add((spec.cohort, spec.arm))
        specs.append(spec)
    return sorted(specs, key=lambda s: (not s.is_primary, s.id))



def watched_portfolio_specs(config_root: Path, data_root: Path) -> list[PortfolioSpec]:
    """Virtual portfolios the worker's minute risk watch covers: enabled, with risk limits, ticked at least once.

    A portfolio without limits (the forward trial's unconstrained control) has no loss budget to watch. An
    unreadable portfolio file is reported and watches nothing rather than stopping the live fund's watch.
    """
    try:
        specs = load_portfolio_specs(config_root)
    except (OSError, PortfolioConfigError, ValueError) as exc:
        print(f"[hl-worker] portfolio configs unreadable ({type(exc).__name__})", file=sys.stderr, flush=True)
        return []
    return [
        spec
        for spec in specs
        if not spec.is_primary
        and spec.enabled
        and spec.policy is not None
        and portfolio_store(data_root, spec.id).state.is_file()
    ]

__all__ = [
    "COHORTS",
    "NO_LIMITS",
    "PORTFOLIOS_DIR",
    "PRIMARY_ID",
    "PortfolioConfigError",
    "PortfolioSpec",
    "build_policy",
    "check_safety_ceilings",
    "is_portfolio_id",
    "load_portfolio_specs",
    "parse_portfolio",
    "primary_policy",
    "watched_portfolio_specs",
]
