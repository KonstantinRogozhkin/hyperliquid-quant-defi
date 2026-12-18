"""Ratchet: hand-written collections of strategy ids outside the registry may only shrink.

A literal set/list/tuple/dict-keys holding 3+ registry strategy ids is a hand-maintained copy of
registry metadata. Such copies drifted: the promoted alpha pool (xsec engine) was missing from
doctor's directional set, the dispersion stress set, the readiness payback branch and state map,
and the P&L bridge. Derive new sets from ``hl_quant.domain.strategy_registry`` (``engine`` views)
instead. When you remove literals from a file, lower its count in ``_BASELINE`` in the same PR.
"""

from __future__ import annotations

import ast
from pathlib import Path

from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY

PKG_ROOT = Path(__file__).resolve().parents[2] / "src" / "hl_quant"
_REGISTRY_FILE = "domain/strategy_registry.py"
_MIN_IDS = 3

# Per-file count of literal strategy-id collections on 2026-12-12 (after deriving the engine sets).
_BASELINE: dict[str, int] = {
    "analytics/desk_payload.py": 1,
    "analytics/lookthrough.py": 2,
    "analytics/readiness.py": 1,
    "api/app.py": 1,
    "api/overview_payload.py": 1,
    "api/routers/overview.py": 1,
    "autopilot/caps.py": 1,
    "autopilot/config.py": 5,
    "autopilot/sleeve_metrics.py": 3,
    "autopilot/weights.py": 6,
    "diagnostics/standards.py": 1,
    "diagnostics/telemetry/_shared.py": 1,
    "diagnostics/telemetry/lookthrough.py": 3,
    "hl_activity_log.py": 1,
    "hl_capital_efficiency.py": 1,
    "hl_counterfactual.py": 2,
    "hl_payback.py": 2,
    "hl_portfolio_dashboard.py": 1,
    "hl_strategy_updates.py": 1,
    "portfolio/projection.py": 1,
    "scheduling/bootstrap.py": 1,
    "scheduling/runner.py": 2,
    "scheduling/specs.py": 1,
    "telegram_ai_explainer.py": 1,
    "telemetry/collectors/diagnostics.py": 1,
    "telemetry/collectors/leaderboard.py": 1,
}


def _strategy_ids() -> frozenset[str]:
    ids = {spec.id for spec in STRATEGY_REGISTRY}
    ids |= {spec.analytics_id for spec in STRATEGY_REGISTRY if spec.analytics_id}
    ids.discard("autopilot")  # also a common word in non-strategy keys
    return frozenset(ids)


def _count_literal_sets(path: Path, ids: frozenset[str]) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            elts = node.elts
        elif isinstance(node, ast.Dict):
            elts = [k for k in node.keys if k is not None]
        else:
            continue
        found = {e.value for e in elts if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value in ids}
        if len(found) >= _MIN_IDS:
            lines.append(node.lineno)
    return lines


def _current_counts() -> dict[str, list[int]]:
    ids = _strategy_ids()
    out: dict[str, list[int]] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT).as_posix()
        if rel == _REGISTRY_FILE:
            continue
        lines = _count_literal_sets(path, ids)
        if lines:
            out[rel] = lines
    return out


def test_no_new_hardcoded_strategy_id_collections() -> None:
    grown = {
        rel: f"{len(lines)} > baseline {_BASELINE.get(rel, 0)} (lines {lines})"
        for rel, lines in _current_counts().items()
        if len(lines) > _BASELINE.get(rel, 0)
    }
    assert not grown, (
        "New hand-written strategy-id collections; derive them from strategy_registry engine views:\n"
        + "\n".join(f"  {rel}: {msg}" for rel, msg in grown.items())
    )


def test_baseline_is_tight() -> None:
    current = {rel: len(lines) for rel, lines in _current_counts().items()}
    loose = {rel: (n, current.get(rel, 0)) for rel, n in _BASELINE.items() if current.get(rel, 0) < n}
    assert not loose, "Lower _BASELINE to the current counts (ratchet): " + ", ".join(
        f"{rel} {old}->{new}" for rel, (old, new) in loose.items()
    )
