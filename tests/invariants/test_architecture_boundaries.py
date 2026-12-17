"""AST-enforced architectural boundaries and declarative config invariants (ADR-003).

Enforces the 7 hard structural rules documented in ADR-003:
1. ``domain/`` has zero I/O or outer-layer imports.
2. ``api/``, ``metrics.py``, ``telemetry/``, ``diagnostics/`` and ``analytics/`` remain strictly read-only
   (no SQLite/storage/live execution).
3. ``src/hl_quant/**`` never imports ``scripts`` or ``research``.
4. ``portfolio/`` remains pure portfolio math (no I/O, storage, or adapters).
5. ``execution/adapters/paper_l2.py`` is strictly offline; ``execution/adapters/hl_testnet.py``
   has no ``base_url`` parameter and hard-pins ``TESTNET_API_URL``.
6. Every ``config/**/*.yaml|yml`` parses cleanly with ``yaml.safe_load``, contains zero secrets,
   and never enables testnet/mainnet execution.
7. Every module inside v2 domain packages is ``<= 1,200`` lines.

Later rules (8-12) are documented on their tests; rule 12 keeps the worker scheduler package
``scheduling/`` behind its ``hl_quant.scheduler`` facade and out of the API / live execution.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from pathlib import Path
import re
from typing import Any

import yaml

from hl_quant.common.config_loader import (
    EXECUTION_TOGGLE_KEYS,
    SECURITY_PROTECTED_CONFIG_KEYS,
    load_yaml_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "hl_quant"
CONFIG_ROOT = REPO_ROOT / "config"

TESTNET_API_URL_LITERAL = "https://api.hyperliquid-testnet.xyz"
MAINNET_API_URL_LITERAL = "https://api.hyperliquid.xyz"

V2_DOMAIN_PACKAGES: tuple[str, ...] = (
    "domain",
    "data",
    "alpha",
    "autopilot",
    "portfolio",
    "execution",
    "risk",
    "storage",
    "apps",
    "diagnostics",
    "api",
    "telemetry",
    "common",
    "analytics",
    "scheduling",
)
MAX_V2_MODULE_LINES = 1_200

# Pre-existing promoted alpha bundles whose SHA256 manifests are pinned in live track records;
# newly promoted models must pass ``ruff`` hygiene cleanly before manifest hashing.
_GRANDFATHERED_PROMOTED_ALPHA_LINT_IDS: frozenset[str] = frozenset(
    {
        "hl_05181271",
        "hl_34b3c513",
        "hl_37293e0c",
        "hl_4f9d9681",
        "hl_711d72c0",
        "hl_8da6ee74",
        "hl_90aa6e2d",
        "hl_972d00af",
        "hl_9f13482d",
        "hl_a39ecdf6",
        "hl_a54a552f",
        "hl_afb20776",
        "hl_cd4b3dde",
        "hl_e6e31dce",
        "hl_f353e04a",
        "hl_f7f2e479",
    }
)

_HEX_64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_BOT_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")
_PRIVATE_KEY_PEM_RE = re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")


def _iter_py_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*.py") if "__pycache__" not in p.parts
    )


def _extract_imported_modules(file_path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, resolved_module_name)`` pairs for every import in ``file_path``."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    rel = file_path.relative_to(SRC_ROOT)
    package_parts = rel.parts[:-1]

    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                drop = node.level - 1
                if drop <= len(package_parts):
                    base_parts = package_parts[: len(package_parts) - drop]
                else:
                    base_parts = ()
                mod_parts = (*base_parts, node.module) if node.module else base_parts
                base_mod = ".".join(p for p in mod_parts if p)
            else:
                base_mod = node.module or ""

            if base_mod:
                imports.append((node.lineno, base_mod))
            for alias in node.names:
                if alias.name == "*":
                    continue
                target = f"{base_mod}.{alias.name}" if base_mod else alias.name
                imports.append((node.lineno, target))
    return imports


def _matches_forbidden(module_name: str, forbidden: Iterable[str]) -> str | None:
    for prefix in forbidden:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return prefix
    return None


def _collect_import_violations(
    files: Iterable[Path],
    forbidden: tuple[str, ...],
) -> list[str]:
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT)
        for lineno, mod in _extract_imported_modules(path):
            hit = _matches_forbidden(mod, forbidden)
            if hit is not None:
                violations.append(f"{rel}:{lineno} imports forbidden {mod!r} (rule: {hit!r})")
    return violations


# --------------------------------------------------------------------------- Rule 1


def test_domain_has_no_io_or_outer_layer_imports() -> None:
    """Rule 1: ``src/hl_quant/domain/**`` stays pure with zero I/O or outer-layer imports."""
    domain_dir = PKG_ROOT / "domain"
    files = _iter_py_files(domain_dir)
    assert files, f"Expected domain package Python modules under {domain_dir}"

    forbidden = (
        "httpx",
        "websockets",
        "sqlite3",
        "fastapi",
        "uvicorn",
        "hl_quant.execution",
        "hl_quant.storage",
        "hl_quant.data",
        "hl_quant.api",
        "hl_quant.scheduler",
        "hl_quant.scheduling",
        "scripts",
    )
    violations = _collect_import_violations(files, forbidden)
    assert not violations, "Domain boundary violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 2


def test_api_and_metrics_remain_read_only_and_isolated() -> None:
    """Rule 2: ``api/**``, ``metrics.py``, ``telemetry/**``, ``diagnostics/**`` and ``analytics/**`` never import SQLite, storage, or live execution."""
    files = _iter_py_files(PKG_ROOT / "api")
    metrics_file = PKG_ROOT / "metrics.py"
    assert metrics_file.is_file(), f"Missing {metrics_file}"
    files.append(metrics_file)
    telemetry_files = _iter_py_files(PKG_ROOT / "telemetry")
    assert telemetry_files, f"Expected metrics collector modules under {PKG_ROOT / 'telemetry'}"
    files.extend(telemetry_files)
    diagnostics_files = _iter_py_files(PKG_ROOT / "diagnostics")
    assert diagnostics_files, f"Expected diagnostics modules under {PKG_ROOT / 'diagnostics'}"
    files.extend(diagnostics_files)
    analytics_files = _iter_py_files(PKG_ROOT / "analytics")
    assert analytics_files, f"Expected desk analytics modules under {PKG_ROOT / 'analytics'}"
    files.extend(analytics_files)
    files.append(PKG_ROOT / "hl_analytics_risk.py")
    assert files

    forbidden = (
        "sqlite3",
        "hl_quant.storage",
        "hl_quant.execution.adapters.hl_testnet",
        "hl_quant.hl_testnet_executor",
        "hl_quant.cross_usdc_micro_execution",
    )
    violations = _collect_import_violations(files, forbidden)
    assert not violations, "Read-only API/metrics boundary violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 3


def test_src_package_never_imports_scripts_or_research() -> None:
    """Rule 3: No file under ``src/hl_quant/**`` ever imports ``scripts`` or ``research``."""
    files = _iter_py_files(PKG_ROOT)
    assert files

    forbidden = ("scripts", "research")
    violations = _collect_import_violations(files, forbidden)
    assert not violations, "Package-to-scripts/research violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 4


def test_portfolio_has_no_io_storage_or_adapter_imports() -> None:
    """Rule 4: ``portfolio/**`` never imports I/O, storage, or venue adapters."""
    portfolio_files = _iter_py_files(PKG_ROOT / "portfolio")
    assert portfolio_files, f"Expected portfolio modules under {PKG_ROOT / 'portfolio'}"

    forbidden = (
        "httpx",
        "websockets",
        "sqlite3",
        "hl_quant.execution.adapters",
        "hl_quant.storage",
    )
    violations = _collect_import_violations(portfolio_files, forbidden)
    assert not violations, "Portfolio boundary violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 5


def test_execution_adapters_paper_offline_and_testnet_pinned() -> None:
    """Rule 5: ``paper_l2.py`` is offline; ``hl_testnet.py`` has no ``base_url`` param and pins Testnet."""
    paper_l2 = PKG_ROOT / "execution" / "adapters" / "paper_l2.py"
    hl_testnet = PKG_ROOT / "execution" / "adapters" / "hl_testnet.py"
    assert paper_l2.is_file(), f"Expected paper adapter at {paper_l2}"
    assert hl_testnet.is_file(), f"Expected testnet adapter at {hl_testnet}"

    paper_violations = _collect_import_violations(
        [paper_l2],
        ("hyperliquid", "httpx", "websockets"),
    )
    assert not paper_violations, "paper_l2.py offline violations:\n" + "\n".join(paper_violations)

    source = hl_testnet.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(hl_testnet))

    base_url_params: list[str] = []
    references_testnet_const = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                if arg.arg == "base_url":
                    base_url_params.append(f"{node.name}:{node.lineno}")
        elif isinstance(node, ast.Name) and node.id == "TESTNET_API_URL":
            references_testnet_const = True
        elif isinstance(node, ast.ImportFrom):
            if any(a.name == "TESTNET_API_URL" for a in node.names):
                references_testnet_const = True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TESTNET_API_URL":
                    references_testnet_const = True
                    assert (
                        isinstance(node.value, ast.Constant)
                        and node.value.value == TESTNET_API_URL_LITERAL
                    ), f"TESTNET_API_URL must be pinned to {TESTNET_API_URL_LITERAL!r}"
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "TESTNET_API_URL":
                references_testnet_const = True
                assert (
                    isinstance(node.value, ast.Constant)
                    and node.value.value == TESTNET_API_URL_LITERAL
                ), f"TESTNET_API_URL must be pinned to {TESTNET_API_URL_LITERAL!r}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert MAINNET_API_URL_LITERAL not in node.value, (
                f"hl_testnet.py must never reference mainnet URL {MAINNET_API_URL_LITERAL!r}"
            )

    assert not base_url_params, f"hl_testnet.py must not accept base_url param: {base_url_params}"
    assert references_testnet_const, "hl_testnet.py must reference and pin TESTNET_API_URL"


# --------------------------------------------------------------------------- Rule 6


def _walk_yaml_for_violations(val: Any, path: str, violations: list[str]) -> None:
    if isinstance(val, Mapping):
        for k, child in val.items():
            key_str = str(k)
            norm = key_str.strip().lower()
            child_path = f"{path}.{key_str}" if path else key_str
            if norm in SECURITY_PROTECTED_CONFIG_KEYS or any(
                prot in norm for prot in SECURITY_PROTECTED_CONFIG_KEYS
            ):
                violations.append(f"forbidden security key {child_path!r}")
            if (
                norm in EXECUTION_TOGGLE_KEYS
                or any(tok in norm for tok in EXECUTION_TOGGLE_KEYS)
            ) and child is not False:
                violations.append(f"execution toggle must be false: {child_path}={child!r}")
            _walk_yaml_for_violations(child, child_path, violations)
    elif isinstance(val, list):
        for idx, item in enumerate(val):
            _walk_yaml_for_violations(item, f"{path}[{idx}]", violations)


def test_config_yaml_files_are_safe_secret_free_and_execution_disabled() -> None:
    """Rule 6: Every YAML under ``config/`` parses via ``safe_load``, has zero secrets, and keeps execution off."""
    yaml_files = sorted(
        [*CONFIG_ROOT.rglob("*.yaml"), *CONFIG_ROOT.rglob("*.yml")]
    )
    assert yaml_files, f"Expected declarative YAML configs under {CONFIG_ROOT}"

    violations: list[str] = []
    for path in yaml_files:
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")
        if _HEX_64_RE.search(text):
            violations.append(f"{rel}: contains 64-hex secret-like string")
        if _BOT_TOKEN_RE.search(text):
            violations.append(f"{rel}: contains bot-token-like string")
        if _PRIVATE_KEY_PEM_RE.search(text):
            violations.append(f"{rel}: contains PEM private key header")

        parsed = yaml.safe_load(text)
        if not isinstance(parsed, dict) or not parsed:
            violations.append(f"{rel}: YAML root must be a non-empty mapping")
            continue

        file_violations: list[str] = []
        _walk_yaml_for_violations(parsed, "", file_violations)
        for v in file_violations:
            violations.append(f"{rel}: {v}")

        # Must also pass the runtime config_loader security validator cleanly.
        load_yaml_config(path)

    assert not violations, "Config YAML safety violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 7


def test_v2_domain_modules_stay_under_line_budget() -> None:
    """Rule 7: Every subpackage under ``src/hl_quant/`` is registered and every module stays ``<= 1,200`` lines."""
    actual_subpackages = {
        p.name
        for p in PKG_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith("__") and any(p.rglob("*.py"))
    }
    unregistered = sorted(actual_subpackages - set(V2_DOMAIN_PACKAGES))
    assert not unregistered, (
        "Subpackages under src/hl_quant/ missing from V2_DOMAIN_PACKAGES line-budget gate: "
        + ", ".join(unregistered)
    )

    checked = 0
    oversized: list[str] = []
    for pkg in V2_DOMAIN_PACKAGES:
        pkg_dir = PKG_ROOT / pkg
        for path in _iter_py_files(pkg_dir):
            checked += 1
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count > MAX_V2_MODULE_LINES:
                rel = path.relative_to(REPO_ROOT)
                oversized.append(f"{rel}: {line_count} lines (limit {MAX_V2_MODULE_LINES})")

    assert checked > 0, "Expected at least one module under v2 domain packages"
    assert not oversized, "v2 domain module line-budget violations:\n" + "\n".join(oversized)


# --------------------------------------------------------------------------- Rule 8


def test_alpha_and_risk_have_no_io_storage_or_adapter_imports() -> None:
    """Rule 8: ``alpha/**`` and ``risk/**`` remain pure math/signal/risk modules (zero I/O, adapters, storage, or API)."""
    alpha_files = _iter_py_files(PKG_ROOT / "alpha")
    risk_files = _iter_py_files(PKG_ROOT / "risk")
    assert alpha_files, f"Expected pure alpha modules under {PKG_ROOT / 'alpha'}"
    assert risk_files, f"Expected pure risk modules under {PKG_ROOT / 'risk'}"

    forbidden = (
        "httpx",
        "websockets",
        "sqlite3",
        "fastapi",
        "uvicorn",
        "hyperliquid",
        "hl_quant.execution",
        "hl_quant.storage",
        "hl_quant.api",
        "hl_quant.scheduler",
        "hl_quant.scheduling",
        "scripts",
    )
    violations = _collect_import_violations([*alpha_files, *risk_files], forbidden)
    assert not violations, "Alpha/Risk purity boundary violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 9


def test_source_packages_are_not_git_ignored() -> None:
    """Rule 9: ``.gitignore`` must root-anchor runtime dirs (e.g. ``/data/``) so ``src/hl_quant/data/`` is never ignored."""
    import subprocess

    gitignore_lines = [
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "data/" not in gitignore_lines, (
        "Unanchored 'data/' in .gitignore silently ignores src/hl_quant/data/; use '/data/' instead"
    )
    assert "/data/" in gitignore_lines, ".gitignore must root-anchor '/data/'"

    bus_path = PKG_ROOT / "data" / "market_data_bus.py"
    assert bus_path.is_file(), f"Missing canonical data package module: {bus_path}"

    if (REPO_ROOT / ".git").exists():
        sample_paths = [
            str(p.relative_to(REPO_ROOT))
            for p in [
                *PKG_ROOT.rglob("*.py"),
                *CONFIG_ROOT.rglob("*.yaml"),
            ]
            if "__pycache__" not in p.parts
        ]
        proc = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            input="\n".join(sample_paths) + "\n",
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        ignored = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        assert not ignored, (
            "Tracked source/config files must never be matched by .gitignore:\n"
            + "\n".join(ignored)
        )


# --------------------------------------------------------------------------- Rule 10


def test_autopilot_has_no_api_scheduler_or_live_adapter_imports() -> None:
    """Rule 10: ``autopilot/**`` never imports FastAPI, scheduler, raw SQLite, or live execution adapters.

    The worker calls into ``autopilot.portfolios.worker`` hooks, never the other way round.
    """
    autopilot_files = _iter_py_files(PKG_ROOT / "autopilot")
    assert autopilot_files, f"Expected autopilot modules under {PKG_ROOT / 'autopilot'}"

    forbidden = (
        "fastapi",
        "uvicorn",
        "sqlite3",
        "hl_quant.api",
        "hl_quant.scheduler",
        "hl_quant.scheduling",
        "hl_quant.execution.adapters.hl_testnet",
        "hl_quant.hl_testnet_executor",
        "hl_quant.cross_usdc_micro_execution",
        "scripts",
    )
    violations = _collect_import_violations(autopilot_files, forbidden)
    assert not violations, "Autopilot boundary violations:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 11


def test_promoted_alphas_pass_lint_hygiene_ratchet() -> None:
    """Rule 11: Newly promoted alpha bundles under ``config/promoted_alphas/models/`` must pass ruff lint hygiene."""
    import shutil
    import subprocess
    import sys

    models_dir = CONFIG_ROOT / "promoted_alphas" / "models"
    if not models_dir.is_dir():
        return
    strategy_files = sorted(models_dir.glob("*/strategy.py"))
    if not strategy_files:
        return

    ruff_bin = Path(sys.executable).with_name("ruff")
    cmd_prefix = [str(ruff_bin)] if ruff_bin.is_file() else ([shutil.which("ruff") or "ruff"])

    new_models = [p for p in strategy_files if p.parent.name not in _GRANDFATHERED_PROMOTED_ALPHA_LINT_IDS]
    if new_models:
        proc = subprocess.run(
            [*cmd_prefix, "check", "--select", "E9,E402,F401,F811,F821,F841,B", *(str(p) for p in new_models)],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, (
            "Newly promoted alpha strategy.py files failed ruff hygiene (fix before hashing manifest):\n"
            + (proc.stdout or proc.stderr)
        )

    present_ids = {p.parent.name for p in strategy_files}
    stale_grandfathered = sorted(_GRANDFATHERED_PROMOTED_ALPHA_LINT_IDS - present_ids)
    assert not stale_grandfathered, (
        "Remove deleted models from _GRANDFATHERED_PROMOTED_ALPHA_LINT_IDS: " + ", ".join(stale_grandfathered)
    )


# --------------------------------------------------------------------------- Rule 12


def test_scheduling_package_stays_behind_facade_and_out_of_api_and_live_execution() -> None:
    """Rule 12: ``scheduling/**`` (the worker scheduler) never imports its own facade, the API or live execution.

    - ``hl_quant.scheduler`` is the re-export facade of this package: importing it back would be a cycle
      and would bypass the facade's patch forwarding.
    - The worker serves no HTTP and keeps no SQLite: FastAPI/uvicorn/``hl_quant.api``/storage stay out.
    - Orders are placed only by job subprocesses behind the Testnet opt-in gates, never in the worker
      process itself: no execution adapters or executors are imported.
    """
    files = _iter_py_files(PKG_ROOT / "scheduling")
    assert files, f"Expected scheduler modules under {PKG_ROOT / 'scheduling'}"

    forbidden = (
        "hl_quant.scheduler",
        "fastapi",
        "uvicorn",
        "sqlite3",
        "hl_quant.api",
        "hl_quant.storage",
        "hl_quant.execution",
        "hl_quant.hl_testnet_executor",
        "hl_quant.cross_usdc_micro_execution",
        "hyperliquid",
        "scripts",
    )
    violations = _collect_import_violations(files, forbidden)
    assert not violations, "Scheduling package boundary violations:\n" + "\n".join(violations)
