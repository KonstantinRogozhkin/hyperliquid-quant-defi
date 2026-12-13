"""Static type-check gate: pyright covers the v2 core packages and runs in the CI ``tests`` job."""

from __future__ import annotations

from pathlib import Path
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[2]
CORE_MODULES = {
    "src/hl_quant/alpha/mm/quoting.py",
    "src/hl_quant/apps/low_latency_runner.py",
    "src/hl_quant/hl_autopilot.py",
    "src/hl_quant/hl_circuit_breaker.py",
    "src/hl_quant/hl_xsec_alpha_paper.py",
    "src/hl_quant/metrics.py",
    "src/hl_quant/scheduler.py",
    "src/hl_quant/telemetry/collectors/live_health.py",
    "src/hl_quant/telemetry/collectors/worker.py",
    "src/hl_quant/telemetry/core.py",
}
V2_CORE = {
    "src/hl_quant/alpha/carry",
    "src/hl_quant/alpha/cta",
    "src/hl_quant/autopilot",
    "src/hl_quant/common",
    "src/hl_quant/domain",
    "src/hl_quant/portfolio",
    "src/hl_quant/storage",
    "src/hl_quant/treasury",
}


def test_pyright_config_covers_v2_core_packages() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pyright"]
    assert V2_CORE <= set(cfg["include"])
    assert CORE_MODULES <= set(cfg["include"])
    for module in CORE_MODULES:
        assert (ROOT / module).is_file(), module
    assert cfg["typeCheckingMode"] in {"basic", "standard", "strict"}
    for pkg in V2_CORE:
        assert (ROOT / pkg).is_dir(), pkg


def test_ci_tests_job_runs_pyright_before_pytest() -> None:
    ci_wf = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    run_step = next(s for s in ci_wf["jobs"]["tests"]["steps"] if s.get("name") == "Run checks and unit tests")
    lines = [ln.strip() for ln in run_step["run"].splitlines() if ln.strip()]
    assert ".venv/bin/pyright" in lines
    pytest_idx = next(i for i, ln in enumerate(lines) if ln.startswith(".venv/bin/pytest"))
    assert lines.index(".venv/bin/pyright") < pytest_idx
