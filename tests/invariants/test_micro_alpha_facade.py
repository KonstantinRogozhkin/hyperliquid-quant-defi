"""``hl_quant.hl_micro_alpha_paper`` and its CLI script stay complete re-exports of ``hl_quant.apps.micro_alpha``."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

import pytest

from hl_quant import hl_micro_alpha_paper as facade
from hl_quant.apps.micro_alpha import cli_tick, live_inputs, tick
from tests.micro_alpha_patching import package_modules, patch_micro_alpha

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "src" / "hl_quant" / "apps" / "micro_alpha"
FACADE = "hl_quant.hl_micro_alpha_paper"
# Former public and private names of the module before the split; each must resolve to the package's own object.
FORMER_NAMES = (
    "MicroAlphaPaperConfig", "NAV_GUARD_CONFIRM_MS", "FILL_ACTIONS", "HOURS_PER_YEAR", "_f", "_opt_f", "_adaptive_l2_clip_env_enabled",
    "_extract_l2_levels", "_compute_l2_book_slip_bps", "_find_adaptive_l2_clip", "_int_safe", "_sanitize_bounce_position",
    "_sanitize_settlement_position", "_load_or_init_state", "_to_dict", "default_snapshot_candidates", "_load_snapshot",
    "_load_onchain_h2_clusters", "_resolve_reserve_sweep_config", "_compute_locked_margin_usd", "compute_sharpe_ex_outliers",
    "build_summary", "detect_h2_bounce_setup", "_update_dd_and_leverage", "compute_beta_and_residual_vol_18m_bps",
    "compute_settlement_residual_vol_scale", "run_micro_alpha_paper_tick", "format_micro_alpha_paper_markdown",
    "format_micro_alpha_paper_telegram_rich_html",
)  # fmt: skip


def _definitions(path: Path) -> list[str]:
    out: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.append(node.name)
        elif isinstance(node, ast.Assign):
            out.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.append(node.target.id)
    return out


def test_facade_keeps_every_former_name() -> None:
    owner = {name: path.stem for path in sorted(PKG_DIR.glob("*.py")) for name in _definitions(path)}
    for name in FORMER_NAMES:
        mod = importlib.import_module(f"hl_quant.apps.micro_alpha.{owner[name]}")
        assert getattr(facade, name) is getattr(mod, name), f"facade {name} is not {owner[name]}.{name}"


def test_cli_script_reexports_the_live_inputs() -> None:
    import scripts.analytics.run_hl_micro_alpha_paper_tick as cli

    for name in _definitions(PKG_DIR / "live_inputs.py"):
        if name != "HL_INFO_URL":
            assert getattr(cli, name) is getattr(live_inputs, name), f"the CLI does not re-export {name}"
    assert cli.mapaper is facade


def test_package_never_imports_the_facade_and_has_no_cycles() -> None:
    deps: dict[str, set[str]] = {}
    for path in sorted(PKG_DIR.glob("*.py")):
        imported = {n.module or "" for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)}
        assert FACADE not in imported, f"{path.name} imports the facade"
        deps[path.stem] = {m.rsplit(".", 1)[1] for m in imported if m.startswith("hl_quant.apps.micro_alpha.")}
    done: set[str] = set()
    while len(done) < len(deps):
        ready = {m for m, d in deps.items() if m not in done and d <= done}
        assert ready, f"import cycle among {sorted(set(deps) - done)}"
        done |= ready


def test_patch_helper_reaches_the_running_code(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.analytics.run_hl_micro_alpha_paper_tick as cli

    def fake() -> None:
        return None

    patch_micro_alpha(monkeypatch, "run_micro_alpha_paper_tick", fake)
    assert facade.run_micro_alpha_paper_tick is tick.run_micro_alpha_paper_tick is cli_tick.run_micro_alpha_paper_tick is fake
    patch_micro_alpha(monkeypatch, "_fetch_live_betas", fake, cli=cli)
    assert cli._fetch_live_betas is live_inputs._fetch_live_betas is cli_tick._fetch_live_betas is fake
    with pytest.raises(StopIteration):
        patch_micro_alpha(monkeypatch, "no_such_name", fake)
    assert all(m.__name__ in sys.modules for m in package_modules())
