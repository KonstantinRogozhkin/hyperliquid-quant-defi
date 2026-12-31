"""Ratchet: hand-written lists of strategies outside the registry may only shrink.

A literal that enumerates 3+ registry strategies is a hand-maintained copy of registry metadata, whatever its
shape: ids, ``("id", "hl_folder")`` pairs, ``{"id": ..., "category": ...}`` rows, a dict by id, or paths such as
``root / "hl_hip3_paper" / "state.json"``. Such copies drift: the promoted alpha pool (xsec engine) was missing
from doctor's directional set, the dispersion stress set, the readiness payback branch and the P&L bridge.
Derive new sets from ``hl_quant.domain.strategy_registry`` instead; the failure message names the closest view.
When you remove a literal from a file, lower its count in ``_BASELINE`` in the same PR.

Not visible here: chains of ``if`` or of calls with one strategy each, and fields named after a strategy.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

from hl_quant.domain import strategy_registry as sr
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY

PKG_ROOT = Path(__file__).resolve().parents[2] / "src" / "hl_quant"
_REGISTRY_FILE = "domain/strategy_registry.py"
_MIN_STRATEGIES = 3

# Per-file count of hand-written strategy lists on 2026-12-30, when the ratchet learned pairs, rows and paths
# (before that it saw 19 of these).
_BASELINE: dict[str, int] = {
    "analytics/desk_payload.py": 1,
    "analytics/exposure.py": 1,
    "analytics/lookthrough.py": 2,
    "analytics/payback/alpha_books.py": 1,
    "analytics/payback/rows.py": 1,
    "api/app.py": 3,
    "api/sanitization.py": 1,
    "apps/testnet_executor/plan.py": 1,
    "autopilot/caps.py": 1,
    "autopilot/config.py": 5,
    "autopilot/rebalance_plan.py": 1,
    "autopilot/risk_budget.py": 1,
    "autopilot/sleeve_metrics.py": 3,
    "autopilot/trial_inputs.py": 1,
    "autopilot/weights.py": 1,
    "common/job_schedule.py": 1,
    "diagnostics/health_sla.py": 1,
    "diagnostics/invariants/__init__.py": 1,
    "hl_activity_log.py": 1,
    "hl_capital_efficiency.py": 3,
    "hl_counterfactual.py": 1,
    "hl_portfolio_dashboard.py": 1,
    "hl_portfolio_netting.py": 2,
    "hl_testnet_executor.py": 2,
    "hl_xs_meta_combiner.py": 1,
    "portfolio/shadow_sleeve_exposures.py": 1,
    "scheduling/bootstrap.py": 1,
    "scheduling/jobs/testnet.py": 1,
    "scheduling/runner.py": 2,
    "scheduling/specs.py": 1,
    "telegram_ai_explainer.py": 1,
    "telemetry/collectors/leaderboard.py": 1,
    "telemetry/collectors/strategies.py": 1,
}


class Listing(NamedTuple):
    line: int
    strategies: frozenset[str]
    has_paths: bool
    has_values: bool  # something besides names and paths: a label, a rate, a category


def _strategy_names() -> dict[str, str]:
    """Every name and artifact folder of a strategy -> its id. One-word names (``boros``) are ordinary words."""
    return {
        name: spec.id
        for spec in STRATEGY_REGISTRY
        for name in (spec.id, spec.analytics_id, spec.artifact_dir, *spec.aliases)
        if name is not None and "_" in name and spec.id != "autopilot"
    }


def _elements(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        return list(node.elts)
    if isinstance(node, ast.Dict):
        return [ast.Tuple(elts=[k, v]) if k is not None else v for k, v in zip(node.keys, node.values, strict=True)]
    return []


def _listing(node: ast.AST, names: dict[str, str]) -> Listing | None:
    """The strategies a literal enumerates: elements that name exactly one strategy each."""
    found: set[str] = set()
    paths = values = False
    for element in _elements(node):
        constants = [n.value for n in ast.walk(element) if isinstance(n, ast.Constant)]
        texts = [v for v in constants if isinstance(v, str)]
        in_element = {names[part] for text in texts for part in text.split("/") if part in names}
        if len(in_element) != 1:
            continue
        found |= in_element
        paths |= any(part.startswith("hl_") for text in texts for part in text.split("/"))
        values |= any(v not in names and not (isinstance(v, str) and ("/" in v or "." in v)) for v in constants)
    return Listing(getattr(node, "lineno", 0), frozenset(found), paths, values) if len(found) >= _MIN_STRATEGIES else None


def _listings(source: str) -> list[Listing]:
    names = _strategy_names()
    return [hit for node in ast.walk(ast.parse(source)) if (hit := _listing(node, names)) is not None]


def _current() -> dict[str, list[Listing]]:
    files = {path.relative_to(PKG_ROOT).as_posix(): path for path in sorted(PKG_ROOT.rglob("*.py"))}
    found = {rel: _listings(path.read_text(encoding="utf-8")) for rel, path in files.items() if rel != _REGISTRY_FILE}
    return {rel: hits for rel, hits in found.items() if hits}


def _registry_views() -> dict[str, frozenset[str]]:
    views = {f'strategy_ids_by_engine("{e}")': frozenset(sr.strategy_ids_by_engine(e)) for e in sr._VALID_ENGINES}
    for group in ("PAPER_SLEEVE_ENGINES", "PAPER_BOOK_ENGINES", "MARKET_NEUTRAL_ENGINES", "DIRECTIONAL_OR_RV_ENGINES"):
        views[f"strategy_ids_by_engine(*{group})"] = frozenset(sr.strategy_ids_by_engine(*getattr(sr, group)))
    for flag in ("carry_sleeve", "telemetry_sleeve", "tracks_position_spread", "experimental"):
        views[f"specs with {flag}=True"] = frozenset(s.id for s in STRATEGY_REGISTRY if getattr(s, flag))
    for pool in ("hypercore", "cex"):
        views[f'specs with margin_pool="{pool}"'] = frozenset(s.id for s in STRATEGY_REGISTRY if s.margin_pool == pool)
    return views


def _hint(hit: Listing) -> str:
    """Which registry view or field replaces the literal."""
    views = _registry_views()
    name = max(views, key=lambda v: (len(views[v] & hit.strategies) / len(views[v] | hit.strategies), v))
    text = f"line {hit.line}: use {name}"
    if missing := sorted(views[name] - hit.strategies):
        text += f"; the literal lacks {', '.join(missing)}"
    if extra := sorted(hit.strategies - views[name]):
        text += f"; the view lacks {', '.join(extra)}"
    if hit.has_paths:
        text += "; take paths from spec.artifact_dir / state_file / artifact_file"
    if hit.has_values:
        text += "; put the per-strategy value in a StrategySpec field"
    return text


def test_no_new_hardcoded_strategy_lists() -> None:
    grown = [
        f"  {rel}: {len(hits)} > baseline {_BASELINE.get(rel, 0)}\n" + "\n".join(f"    {_hint(h)}" for h in hits)
        for rel, hits in _current().items()
        if len(hits) > _BASELINE.get(rel, 0)
    ]
    assert not grown, "Hand-written strategy lists; derive them from domain/strategy_registry.py:\n" + "\n".join(grown)


def test_baseline_is_tight() -> None:
    current = {rel: len(hits) for rel, hits in _current().items()}
    loose = {rel: (n, current.get(rel, 0)) for rel, n in _BASELINE.items() if current.get(rel, 0) < n}
    assert not loose, "Lower _BASELINE to the current counts (ratchet): " + ", ".join(
        f"{rel} {old}->{new}" for rel, (old, new) in loose.items()
    )


@pytest.mark.parametrize(
    "source",
    [
        'X = {"hip3_paper", "cex_dex_paper", "boros_paper"}',
        'X = (("spot_perp", "hl_spot_perp_paper/t.parquet"), ("cross_dex", "hl_cross_dex_paper/t.parquet"), ("hip3_paper", "x"))',
        'X = [{"id": "hip3_paper", "fee": 1.0}, {"id": "cex_dex_paper", "fee": 1.0}, {"id": "boros_paper", "fee": 2.0}]',
        'X = {"a": root / "hl_hip3_paper" / "s.json", "b": root / "hl_boros_paper", "c": root / "hl_cex_dex_paper"}',
        'X = {"hip3_paper": 1, "cex_dex_paper": 2, "boros_paper": 3}',
        'for sid, label in (("hip3_paper", "A"), ("cex_dex_paper", "B"), ("boros_paper", "C")): pass',
        'X = dict([entry("hip3_paper"), entry("cex_dex_paper"), entry("boros_paper")])',
    ],
)
def test_the_ratchet_sees_every_shape_of_a_list(source: str) -> None:
    (hit,) = _listings(source)
    assert len(hit.strategies) == 3


def test_the_ratchet_ignores_other_literals() -> None:
    assert _listings('X = {"hip3_paper", "cex_dex_paper"}') == []  # two strategies are a condition, not a list
    assert _listings('X = {"pendle", "boros", "hip3", "metamodel"}') == []
    assert _listings('X = {"k": ["hip3_paper", "cex_dex_paper"], "v": ["boros_paper", "hip3_paper"]}') == []


def test_the_hint_names_the_view_and_what_the_literal_lacks() -> None:
    (hit,) = _listings('X = (("xsec_alpha_paper", "hl_xsec_alpha_paper"), ("xs_funding_shock_paper", "f"), ("xs_session_vol_paper", "f"), ("xs_clv_pressure_paper", "f"), ("xs_funding_vr_paper", "f"))')
    assert 'use strategy_ids_by_engine("xsec"); the literal lacks promoted_alpha_pool_paper' in _hint(hit)
    assert "spec.artifact_dir" in _hint(hit)
