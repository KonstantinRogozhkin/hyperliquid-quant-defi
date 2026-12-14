"""Guards for scheduler-job import cost.

Every scheduler job runs in a fresh interpreter, so module-level imports are paid on each of ~1300 runs a
day. These tests pin the lazy edges that keep the dashboard / tear-sheet / MM-model / sandbox stacks out of
modules that nearly every job loads, and the memoization of ``AutopilotConfig`` YAML-backed defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

HEAVY = (
    "hl_quant.hl_payback",
    "hl_quant.hl_portfolio_dashboard",
    "hl_quant.hl_tear_sheet",
    "hl_quant.hl_mm_avellaneda_stoikov",
    "hl_quant.hl_promoted_alpha_pool",
    "hl_quant.strategy_sandbox",
)


def _loaded_after(code: str) -> set[str]:
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        f"{code}\n"
        f"print(json.dumps([m for m in {list(HEAVY)!r} if m in sys.modules]))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, check=True)
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize(
    ("code", "allowed"),
    [
        ("import hl_quant.common.config_loader", set()),
        ("import hl_quant.treasury.central_treasury", set()),
        ("from hl_quant.autopilot.config import AutopilotConfig; AutopilotConfig()", set()),
        ("import hl_quant.hl_tear_sheet", {"hl_quant.hl_tear_sheet"}),
        ("import hl_quant.hl_payback", {"hl_quant.hl_payback"}),
    ],
)
def test_hot_modules_do_not_import_heavy_stacks(code: str, allowed: set[str]) -> None:
    assert _loaded_after(code) - allowed == set()


def test_promoted_pool_policy_reexport_is_same_object() -> None:
    from hl_quant import hl_promoted_alpha_pool as pool
    from hl_quant import promoted_pool_policy as light

    assert pool.PromotedPoolGraduationPolicy is light.PromotedPoolGraduationPolicy
    assert pool.load_promoted_pool_graduation_policy is light.load_promoted_pool_graduation_policy


def _write_autopilot_yaml(root: Path, *, boros_cap: float, sandbox_cap: float) -> None:
    strategies = root / "strategies"
    strategies.mkdir(parents=True, exist_ok=True)
    (strategies / "autopilot.yaml").write_text(
        "boros_sandbox:\n"
        f"  boros_sandbox_weight_cap: {boros_cap}\n"
        "  boros_sandbox_min_open_positions: 3\n"
        "promoted_alpha_pool_graduation:\n"
        f"  sandbox_weight_cap: {sandbox_cap}\n",
        encoding="utf-8",
    )


def test_autopilot_config_yaml_defaults_load_once_per_file_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.autopilot import config as ap_config
    from hl_quant.common import config_loader

    monkeypatch.setattr(config_loader, "default_config_root", lambda: tmp_path)
    monkeypatch.setattr(ap_config, "_YAML_DEFAULTS_MEMO", {})
    calls: list[str] = []
    real_load = config_loader.load_strategy_config

    def counting_load(name: str, config_root: Path | None = None) -> dict:
        calls.append(name)
        return real_load(name, config_root=config_root)

    monkeypatch.setattr(config_loader, "load_strategy_config", counting_load)

    _write_autopilot_yaml(tmp_path, boros_cap=0.04, sandbox_cap=0.05)
    first = ap_config.AutopilotConfig()
    assert first.boros_sandbox_weight_cap == pytest.approx(0.04)
    assert first.boros_sandbox_min_open_positions == 3
    assert first.promoted_pool_sandbox_weight_cap == pytest.approx(0.05)
    # One read for the boros section and one for the graduation policy, not one per field.
    assert len(calls) == 2

    ap_config.AutopilotConfig()
    assert len(calls) == 2

    # Editing the file (new mtime/size) must still take effect on the next construction.
    _write_autopilot_yaml(tmp_path, boros_cap=0.03, sandbox_cap=0.045)
    updated = ap_config.AutopilotConfig()
    assert updated.boros_sandbox_weight_cap == pytest.approx(0.03)
    assert updated.promoted_pool_sandbox_weight_cap == pytest.approx(0.045)
    assert len(calls) == 4


def test_autopilot_config_without_yaml_falls_back_to_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.autopilot import config as ap_config
    from hl_quant.common import config_loader

    monkeypatch.setattr(config_loader, "default_config_root", lambda: tmp_path / "missing")
    monkeypatch.setattr(ap_config, "_YAML_DEFAULTS_MEMO", {})

    cfg = ap_config.AutopilotConfig()
    assert cfg.boros_sandbox_weight_cap == pytest.approx(0.05)
    assert cfg.boros_sandbox_min_open_positions == 2
    assert cfg.promoted_pool_sandbox_weight_cap == pytest.approx(0.06)
    assert ap_config._YAML_DEFAULTS_MEMO == {}
