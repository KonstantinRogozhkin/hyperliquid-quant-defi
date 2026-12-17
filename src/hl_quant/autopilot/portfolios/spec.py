"""Portfolio configs: one YAML file per portfolio in ``config/portfolios/``.

A portfolio is one Autopilot-style fund with its own capital, sleeve selection, allocator and limits.
Portfolios do not trade: they hold virtual shares of the shared paper books (the child sleeves), so a
new portfolio adds no trades and no costs to the books. Each one keeps its own NAV, ticks and
rebalances in ``<data_root>/hl_portfolios/<id>/``.

The live fund itself is listed with ``runner: primary``: it keeps its own job, state directory
(``hl_autopilot``) and policy (``PRODUCTION_RISK_POLICY``); its file only names it for the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
import re
from typing import Any

from hl_quant.autopilot.config import DEFAULT_BASE_WEIGHTS
from hl_quant.autopilot.evidence_allocation import EvidencePolicy
from hl_quant.autopilot.risk_budget import (
    DOUBLE_RISK,
    NEUTRAL,
    PRODUCTION_RISK_POLICY,
    V1_TARGETS,
    FixedTargetPolicy,
    PaperRiskPolicy,
)
from hl_quant.common.config_loader import load_yaml_config
from hl_quant.autopilot.portfolios.allocators import (
    ALLOCATORS,
    EvidencePortfolioPolicy,
    SleeveSelection,
    StatisticalPolicy,
)

PORTFOLIOS_DIR = "hl_portfolios"
PRIMARY_ID = "autopilot"
RUNNERS = ("primary", "virtual")
RISK_PROFILES: dict[str, PaperRiskPolicy] = {
    "paper": PaperRiskPolicy(),
    "double_risk": DOUBLE_RISK,
    "neutral": NEUTRAL,
}
FIXED_PRESETS = {"v1": V1_TARGETS}
SLEEVES = frozenset(DEFAULT_BASE_WEIGHTS) | {"hyperevm_yield_stack"}
_ID = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_LIMIT_FIELDS = frozenset(f.name for f in fields(PaperRiskPolicy))
_EVIDENCE_PARAMS = frozenset(f.name for f in fields(EvidencePolicy)) - _LIMIT_FIELDS - {"allocator"}
_STAT_PARAMS = frozenset(
    {
        "core",
        "active_budget",
        "max_sleeve_weight",
        "min_history_days",
        "lookback_days",
        "incubation_weight",
        "mean_shrink_days",
    }
)


class PortfolioConfigError(ValueError):
    """A portfolio file that cannot be run as written."""


@dataclass(frozen=True)
class PortfolioSpec:
    id: str
    name: str
    runner: str
    allocator: str
    policy: PaperRiskPolicy
    description: str = ""
    enabled: bool = True
    capital_usd: float | None = None

    @property
    def is_primary(self) -> bool:
        return self.runner == "primary"

    def state_dir(self, data_root: Path) -> Path:
        return data_root / "hl_autopilot" if self.is_primary else data_root / PORTFOLIOS_DIR / self.id


def _sleeve_weights(raw: Any, where: str) -> tuple[tuple[str, float], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise PortfolioConfigError(f"{where}: expected a mapping of sleeve -> weight")
    out = []
    for key, value in raw.items():
        name = str(key)
        if name not in SLEEVES:
            raise PortfolioConfigError(f"{where}: unknown sleeve {name!r}")
        weight = float(value)
        if not 0.0 <= weight <= 1.0:
            raise PortfolioConfigError(f"{where}: weight of {name} must be within [0, 1]")
        out.append((name, weight))
    if sum(w for _, w in out) > 1.0 + 1e-9:
        raise PortfolioConfigError(f"{where}: weights add up to more than 100%")
    return tuple(sorted(out))


def _selection(raw: Any, where: str) -> SleeveSelection:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise PortfolioConfigError(f"{where}: expected a mapping")
    unknown = set(raw) - {"allowed", "min_track_days", "min_sharpe", "max_drawdown_pct"}
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown keys {sorted(unknown)}")
    allowed = tuple(sorted(str(s) for s in raw.get("allowed") or ()))
    bad = [s for s in allowed if s not in SLEEVES]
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


def _limits(doc: dict[str, Any], where: str) -> dict[str, Any]:
    profile = str(doc.get("risk_profile") or "neutral")
    if profile not in RISK_PROFILES:
        raise PortfolioConfigError(f"{where}: risk_profile must be one of {sorted(RISK_PROFILES)}")
    overrides = doc.get("limits") or {}
    if not isinstance(overrides, dict):
        raise PortfolioConfigError(f"{where}: limits must be a mapping")
    unknown = set(overrides) - _LIMIT_FIELDS
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown limits {sorted(unknown)}")
    base = replace(RISK_PROFILES[profile], **overrides)
    return {f.name: getattr(base, f.name) for f in fields(PaperRiskPolicy)}


def build_policy(doc: dict[str, Any], where: str) -> tuple[str, PaperRiskPolicy]:
    """The allocator id and the risk policy (limits + allocator plug-in) of one portfolio file."""
    alloc = doc.get("allocator") or {}
    if not isinstance(alloc, dict):
        raise PortfolioConfigError(f"{where}: allocator must be a mapping")
    kind = str(alloc.get("type") or "")
    if kind not in ALLOCATORS:
        raise PortfolioConfigError(f"{where}: allocator.type must be one of {list(ALLOCATORS)}")
    params = alloc.get("params") or {}
    if not isinstance(params, dict):
        raise PortfolioConfigError(f"{where}: allocator.params must be a mapping")
    limits = _limits(doc, where)
    selection = _selection(doc.get("selection"), f"{where}: selection")
    name = str(doc["id"])
    if kind == "fixed":
        preset = alloc.get("preset")
        if preset is not None:
            if preset not in FIXED_PRESETS:
                raise PortfolioConfigError(f"{where}: unknown fixed preset {preset!r}")
            targets = FIXED_PRESETS[preset]
        else:
            targets = _sleeve_weights(alloc.get("targets"), f"{where}: allocator.targets")
        if not targets:
            raise PortfolioConfigError(f"{where}: a fixed allocator needs targets or a preset")
        if selection != SleeveSelection():
            raise PortfolioConfigError(f"{where}: a fixed allocator selects its sleeves by its targets")
        return kind, FixedTargetPolicy(**limits, targets=tuple(targets), name=name)
    if kind == "evidence":
        unknown = set(params) - _EVIDENCE_PARAMS
        if unknown:
            raise PortfolioConfigError(f"{where}: unknown evidence params {sorted(unknown)}")
        return kind, EvidencePortfolioPolicy(**limits, **params, name=name, selection=selection)
    unknown = set(params) - _STAT_PARAMS
    if unknown:
        raise PortfolioConfigError(f"{where}: unknown {kind} params {sorted(unknown)}")
    stat = dict(params)
    stat["core"] = _sleeve_weights(stat.get("core"), f"{where}: allocator.params.core")
    for key in ("active_budget", "max_sleeve_weight", "incubation_weight"):
        if key in stat and not 0.0 <= float(stat[key]) <= 1.0:
            raise PortfolioConfigError(f"{where}: {key} must be within [0, 1]")
    if sum(w for _, w in stat["core"]) + float(stat.get("active_budget", StatisticalPolicy.active_budget)) > 1.0 + 1e-9:
        raise PortfolioConfigError(f"{where}: core plus active_budget exceed 100%")
    return kind, StatisticalPolicy(**limits, **stat, name=name, method=kind, selection=selection)


def is_portfolio_id(value: str) -> bool:
    """True for a well-formed portfolio id (safe to use as a directory name under ``hl_portfolios``)."""
    return bool(_ID.match(value))


def parse_portfolio(doc: Any, where: str) -> PortfolioSpec:
    if not isinstance(doc, dict):
        raise PortfolioConfigError(f"{where}: expected a mapping")
    pid = str(doc.get("id") or "")
    if not _ID.match(pid):
        raise PortfolioConfigError(f"{where}: id must match {_ID.pattern}")
    runner = str(doc.get("runner") or "virtual")
    if runner not in RUNNERS:
        raise PortfolioConfigError(f"{where}: runner must be one of {list(RUNNERS)}")
    if (runner == "primary") != (pid == PRIMARY_ID):
        raise PortfolioConfigError(f"{where}: only the {PRIMARY_ID!r} portfolio runs as primary")
    capital = doc.get("capital_usd")
    if capital is not None and float(capital) <= 0:
        raise PortfolioConfigError(f"{where}: capital_usd must be positive")
    if runner == "primary":
        # The live fund keeps the policy defined in code; its file is descriptive only.
        allocator, policy = str(getattr(PRODUCTION_RISK_POLICY, "name", "fixed")), PRODUCTION_RISK_POLICY
    else:
        allocator, policy = build_policy(doc, where)
    return PortfolioSpec(
        id=pid,
        name=str(doc.get("name") or pid),
        runner=runner,
        allocator=allocator,
        policy=policy,
        description=str(doc.get("description") or "").strip(),
        enabled=bool(doc.get("enabled", True)),
        capital_usd=None if capital is None else float(capital),
    )


def load_portfolio_specs(config_root: Path) -> list[PortfolioSpec]:
    """Every portfolio file under ``<config_root>/portfolios``, sorted by id. Raises on any invalid file."""
    directory = config_root / "portfolios"
    specs: list[PortfolioSpec] = []
    seen: set[str] = set()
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
        specs.append(spec)
    return sorted(specs, key=lambda s: (not s.is_primary, s.id))


__all__ = [
    "PORTFOLIOS_DIR",
    "PRIMARY_ID",
    "PortfolioConfigError",
    "PortfolioSpec",
    "build_policy",
    "is_portfolio_id",
    "load_portfolio_specs",
    "parse_portfolio",
]
