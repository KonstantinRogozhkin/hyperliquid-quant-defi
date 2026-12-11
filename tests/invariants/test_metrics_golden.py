"""Byte-exact golden snapshots of the Prometheus/OpenMetrics exporter (``hl_quant.metrics``).

Each scenario in ``tests/fixtures/metrics_golden/inputs/<name>.json`` declares an entrypoint
(``render_prometheus_metrics`` / ``build_openmetrics_text`` / ``render_realtime_v2_metrics``),
its payloads (``overview`` / ``analytics`` / ``diagnostics`` / ``v2_architecture`` /
``api_http_metrics``), a fixed ``now_utc`` and optional ``data_root_files`` materialized into a
temporary ``data_root``. The full rendered text is compared byte-for-byte with
``tests/fixtures/metrics_golden/<name>.prom``: metric names, labels, ``# HELP`` / ``# TYPE`` lines,
values *and family/sample order* are all part of the contract, so any refactoring of the
exporter (e.g. splitting it into collectors) must keep every snapshot identical.

Time is pinned through the ``now_utc`` parameter (never by normalizing the text).

Regenerate only for an intentional exposition change::

    METRICS_GOLDEN_UPDATE=1 .venv/bin/pytest -q tests/invariants/test_metrics_golden.py
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

import pytest

from hl_quant import metrics as hl_metrics

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "metrics_golden"
INPUTS_DIR = GOLDEN_DIR / "inputs"
UPDATE = os.environ.get("METRICS_GOLDEN_UPDATE", "").strip() == "1"

ENTRYPOINTS = ("render_prometheus_metrics", "build_openmetrics_text", "render_realtime_v2_metrics")
_SQLITE_MAGIC = b"SQLite format 3\x00"


def _scenario_names() -> list[str]:
    return sorted(p.stem for p in INPUTS_DIR.glob("*.json"))


def _load_scenario(name: str) -> dict[str, Any]:
    data = json.loads((INPUTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{name}: scenario root must be an object"
    assert data.get("entrypoint") in ENTRYPOINTS, f"{name}: unknown entrypoint {data.get('entrypoint')!r}"
    return data


def _materialize_data_root(root: Path, files: dict[str, Any]) -> None:
    """Write scenario artifacts deterministically (fixed JSON formatting -> fixed on-disk sizes)."""
    for rel, content in sorted(files.items()):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, dict) and set(content) == {"__bytes__"}:
            size = int(content["__bytes__"])
            path.write_bytes((_SQLITE_MAGIC + b"\x00" * size)[:size])
        elif isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _render(scenario: dict[str, Any], data_root: Path | None) -> str:
    entry = scenario["entrypoint"]
    now_raw = scenario.get("now_utc")
    now = datetime.fromisoformat(now_raw) if isinstance(now_raw, str) else None
    common: dict[str, Any] = {"api_http_metrics": scenario.get("api_http_metrics")}

    if entry == "render_realtime_v2_metrics":
        return hl_metrics.render_realtime_v2_metrics(
            scenario.get("v2_architecture"),
            data_root=data_root,
            **common,
        )

    payload_kwargs: dict[str, Any] = {
        "analytics": scenario.get("analytics"),
        "diagnostics": scenario.get("diagnostics"),
        "v2_architecture": scenario.get("v2_architecture"),
        "now_utc": now,
        "include_v2_architecture": bool(scenario.get("include_v2_architecture", True)),
        **common,
    }
    if entry == "build_openmetrics_text":
        return hl_metrics.build_openmetrics_text(data_root, overview=scenario.get("overview"), **payload_kwargs)
    return hl_metrics.render_prometheus_metrics(scenario.get("overview") or {}, data_root=data_root, **payload_kwargs)


def test_golden_scenarios_cover_minimum_matrix() -> None:
    names = _scenario_names()
    assert len(names) >= 4, f"Expected >= 4 metrics golden scenarios, found {names}"
    entrypoints = {_load_scenario(n)["entrypoint"] for n in names}
    assert entrypoints == set(ENTRYPOINTS), f"Every public entrypoint must be covered, got {sorted(entrypoints)}"
    if not UPDATE:
        snapshots = sorted(p.stem for p in GOLDEN_DIR.glob("*.prom"))
        assert snapshots == names, f"Snapshot/input mismatch: snapshots={snapshots} inputs={names}"


@pytest.mark.parametrize("name", _scenario_names())
def test_metrics_output_matches_golden_snapshot(name: str, tmp_path: Path) -> None:
    scenario = _load_scenario(name)
    data_root: Path | None = None
    files = scenario.get("data_root_files")
    if isinstance(files, dict):
        data_root = tmp_path / "data"
        data_root.mkdir()
        _materialize_data_root(data_root, files)

    text = _render(scenario, data_root)
    assert text == _render(scenario, data_root), f"{name}: exporter output is not deterministic"
    if data_root is not None:
        assert str(tmp_path) not in text, f"{name}: temporary data_root path leaked into the exposition"

    snapshot = GOLDEN_DIR / f"{name}.prom"
    if UPDATE:
        snapshot.write_bytes(text.encode("utf-8"))
        return
    assert snapshot.is_file(), f"Missing golden snapshot {snapshot}; run with METRICS_GOLDEN_UPDATE=1"
    expected = snapshot.read_bytes()
    actual = text.encode("utf-8")
    if actual != expected:
        exp_lines = expected.decode("utf-8").splitlines()
        act_lines = text.splitlines()
        first_diff = next(
            (i for i, (a, e) in enumerate(zip(act_lines, exp_lines, strict=False)) if a != e),
            min(len(act_lines), len(exp_lines)),
        )
        pytest.fail(
            f"{name}: metrics exposition drifted from golden snapshot at line {first_diff + 1}\n"
            f"  expected: {exp_lines[first_diff] if first_diff < len(exp_lines) else '<EOF>'}\n"
            f"  actual:   {act_lines[first_diff] if first_diff < len(act_lines) else '<EOF>'}\n"
            f"  (expected {len(exp_lines)} lines, got {len(act_lines)}; "
            "regenerate only for intentional changes with METRICS_GOLDEN_UPDATE=1)"
        )
