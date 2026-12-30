"""AST-enforced architectural boundaries and declarative config invariants (ADR-003).

Enforces the hard structural rules documented in ADR-003:
1. ``domain/`` is a pure leaf: it imports only the stdlib (minus I/O modules), ``numpy``/``pandas``,
   ``hl_quant.domain.*`` and ``hl_quant.common.num`` (allowlist), and makes no file/env I/O calls.
2. ``api/``, ``metrics.py``, ``telemetry/``, ``diagnostics/`` and ``analytics/`` remain strictly read-only
   (no SQLite/storage/live execution).
3. ``src/hl_quant/**`` never imports ``scripts`` or ``research``.
4. ``portfolio/`` remains pure portfolio math (no I/O, storage, or adapters).
5. ``execution/adapters/paper_l2.py`` is strictly offline; ``execution/adapters/hl_testnet.py``
   has no ``base_url`` parameter and hard-pins ``TESTNET_API_URL``. The SDK adapter it wraps
   (``hl_testnet_sdk.py``) passes that constant to the exchange client, and the constant itself is one
   literal in ``execution/contracts.py`` that nothing in ``src/`` or ``scripts/`` rebinds.
6. Every ``config/**/*.yaml|yml`` parses cleanly with ``yaml.safe_load``, contains zero secrets,
   and never enables testnet/mainnet execution.
7. Every module inside v2 domain packages is ``<= 1,200`` lines.
8. ``alpha/`` and ``risk/`` stay pure (rule 8 below); 9-11: gitignore, autopilot, promoted alphas.
12. The v2 packages form a DAG at package level (function-local imports included).
13. No v2 package imports a flat root re-export shim/facade; it imports the canonical module.
14. Importing ``execution.contracts``, ``execution.adapters.paper_l2`` or ``data.market_data_bus`` loads
    neither ``httpx`` nor the exchange SDK nor the live Testnet executor nor the MM engine.
15. ``domain/``, ``alpha/``, ``risk/`` and ``portfolio/`` never read the wall clock, except pinned
    ``now if now is not None else time.time()`` fallbacks for callers that pass no time.
16. ``scheduling/`` (the worker scheduler) stays behind its ``hl_quant.scheduler`` facade and out of the
    API, storage and live execution.
17. ``execution/`` never imports the ``hl_testnet_executor`` entry point: that module re-exports the package.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import re
import subprocess
import sys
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


# Third-party packages ``domain/`` may use: array math only.
_DOMAIN_ALLOWED_THIRD_PARTY: tuple[str, ...] = ("numpy", "pandas")
# Internal modules ``domain/`` may import (besides itself): the stdlib-only numeric coercions.
_DOMAIN_ALLOWED_INTERNAL: tuple[str, ...] = ("hl_quant.domain", "hl_quant.common.num")
# Stdlib modules that do network, process, database or filesystem-mutation I/O.
_DOMAIN_FORBIDDEN_STDLIB: tuple[str, ...] = (
    "asyncio",
    "ftplib",
    "http",
    "multiprocessing",
    "shutil",
    "smtplib",
    "socket",
    "sqlite3",
    "ssl",
    "subprocess",
    "tempfile",
    "urllib",
)
# Pinned exceptions: (file, imported module) -> why. Each one must stay lazy (inside a function).
_DOMAIN_IMPORT_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("src/hl_quant/domain/mm_universe.py", "hl_quant.apps.mm_universe"): (
        "PEP 562 deprecated alias of resolve_unified_mm_universe for "
        "scripts/ops/run_hl_market_data_daemon.py; drop once that script imports hl_quant.apps.mm_universe"
    ),
    ("src/hl_quant/domain/mm_universe.py", "hl_quant.apps.mm_universe.resolve_unified_mm_universe"): "same alias",
}
# File / environment I/O calls (``obj.<attr>(...)`` or bare names) that ``domain/`` must not make.
_DOMAIN_IO_ATTRS: frozenset[str] = frozenset(
    {
        "getenv",
        "mkdir",
        "read_bytes",
        "read_csv",
        "read_parquet",
        "read_text",
        "rename",
        "replace_file",
        "rmdir",
        "to_csv",
        "to_parquet",
        "touch",
        "unlink",
        "write_bytes",
        "write_text",
    }
)
_DOMAIN_IO_NAMES: frozenset[str] = frozenset({"open", "environ"})
# Pinned exceptions: (file, enclosing function) -> why.
_DOMAIN_IO_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("src/hl_quant/domain/instruments.py", "load_json"): (
        "deprecated read-only InstrumentRegistry.load_json kept for scripts/ops/run_hl_low_latency_runner.py; "
        "canonical: hl_quant.storage.snapshots.load_instrument_registry"
    ),
}


def _domain_import_allowed(module_name: str) -> bool:
    top = module_name.split(".", 1)[0]
    if top == "hl_quant":
        return _matches_forbidden(module_name, _DOMAIN_ALLOWED_INTERNAL) is not None
    if top == "__future__":
        return True
    if top in sys.stdlib_module_names:
        return top not in _DOMAIN_FORBIDDEN_STDLIB
    return top in _DOMAIN_ALLOWED_THIRD_PARTY


def _function_local_import_lines(path: Path) -> set[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    lines.add(inner.lineno)
    return lines


def test_domain_is_a_pure_leaf_by_import_allowlist() -> None:
    """Rule 1a: ``src/hl_quant/domain/**`` imports only allowlisted modules (stdlib, numpy/pandas, itself, ``common.num``)."""
    domain_dir = PKG_ROOT / "domain"
    files = _iter_py_files(domain_dir)
    assert files, f"Expected domain package Python modules under {domain_dir}"

    violations: list[str] = []
    used_exceptions: set[tuple[str, str]] = set()
    for path in files:
        rel = str(path.relative_to(REPO_ROOT))
        local_lines = _function_local_import_lines(path)
        for lineno, mod in _extract_imported_modules(path):
            if _domain_import_allowed(mod):
                continue
            key = (rel, mod)
            if key in _DOMAIN_IMPORT_EXCEPTIONS and lineno in local_lines:
                used_exceptions.add(key)
                continue
            violations.append(f"{rel}:{lineno} imports {mod!r} (not in the domain allowlist)")
    assert not violations, "Domain boundary violations:\n" + "\n".join(violations)
    stale = sorted(set(_DOMAIN_IMPORT_EXCEPTIONS) - used_exceptions)
    assert not stale, f"Remove stale _DOMAIN_IMPORT_EXCEPTIONS entries: {stale}"


def test_domain_makes_no_file_or_env_io_calls() -> None:
    """Rule 1b: ``domain/**`` never reads/writes files or the environment (persistence lives in ``storage/``)."""
    violations: list[str] = []
    used: set[tuple[str, str]] = set()

    for path in _iter_py_files(PKG_ROOT / "domain"):
        rel = str(path.relative_to(REPO_ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def visit(node: ast.AST, func: str, rel: str = rel) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = node.name
            hit: str | None = None
            if isinstance(node, ast.Attribute) and (node.attr in _DOMAIN_IO_ATTRS or node.attr in _DOMAIN_IO_NAMES):
                hit = node.attr
            elif isinstance(node, ast.Name) and node.id in _DOMAIN_IO_NAMES:
                hit = node.id
            if hit is not None:
                if (rel, func) in _DOMAIN_IO_EXCEPTIONS:
                    used.add((rel, func))
                else:
                    violations.append(f"{rel}:{getattr(node, 'lineno', '?')} I/O call {hit!r} in {func or '<module>'}")
            for child in ast.iter_child_nodes(node):
                visit(child, func)

        visit(tree, "")

    assert not violations, "Domain I/O violations (move persistence to hl_quant.storage):\n" + "\n".join(violations)
    stale = sorted(set(_DOMAIN_IO_EXCEPTIONS) - used)
    assert not stale, f"Remove stale _DOMAIN_IO_EXCEPTIONS entries: {stale}"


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
        "hl_quant.execution.adapters.hl_testnet_sdk",
        "hl_quant.execution.testnet",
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


def _is_testnet_const(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Name) and node.id == "TESTNET_API_URL"


def test_sdk_adapter_passes_the_pinned_endpoint_and_takes_no_other() -> None:
    """Rule 5b: ``hl_testnet_sdk.py`` builds its exchange client with ``base_url=TESTNET_API_URL`` and nothing else."""
    path = PKG_ROOT / "execution" / "adapters" / "hl_testnet_sdk.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    clients = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            names = {a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]}
            names |= {a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None}
            urls = sorted(n for n in names if "url" in n.lower() or n in {"network", "host", "kwargs"})
            assert not urls, f"{path.name}:{node.lineno} accepts an endpoint through {urls}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Exchange":
            clients += 1
            base_urls = [k.value for k in node.keywords if k.arg == "base_url"]
            assert len(node.args) == 1 and len(base_urls) == 1 and _is_testnet_const(base_urls[0]), (
                f"{path.name}:{node.lineno} must build Exchange(wallet, base_url=TESTNET_API_URL, ...)"
            )
            assert all(k.arg is not None for k in node.keywords), f"{path.name}:{node.lineno} unpacks keywords into Exchange"
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "api_url" for t in node.targets):
            assert _is_testnet_const(node.value), f"{path.name}:{node.lineno} sets api_url to something else"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in {"environ", "getenv"}, f"{path.name}:{node.lineno} reads the environment"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert MAINNET_API_URL_LITERAL not in node.value, f"{path.name}:{node.lineno} mentions the mainnet URL"
    assert clients == 1, f"Expected exactly one exchange client in {path.name}, found {clients}"


def test_exchange_clients_are_built_only_in_the_two_reviewed_modules() -> None:
    """Rule 5b: the SDK's ``Exchange`` goes to Mainnet without ``base_url``, so nobody else may build or redirect one."""
    allowed = {
        "src/hl_quant/execution/adapters/hl_testnet_sdk.py",  # pinned to Testnet, checked above
        "src/hl_quant/cross_usdc_micro_execution.py",  # CLI-only, behind require_mainnet_execution_opt_in()
    }
    found: set[str] = set()
    redirects: list[str] = []
    for path in [*_iter_py_files(PKG_ROOT), *_iter_py_files(REPO_ROOT / "scripts")]:
        source = path.read_text(encoding="utf-8")
        if "hyperliquid.exchange" not in source and "Exchange(" not in source and "base_url" not in source:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.ImportFrom) and node.module == "hyperliquid.exchange":
                found.add(rel)
            elif isinstance(node, ast.Import) and any(a.name == "hyperliquid.exchange" for a in node.names):
                found.add(rel)
            elif isinstance(node, ast.Call) and (
                getattr(node.func, "id", None) == "Exchange" or getattr(node.func, "attr", None) == "Exchange"
            ):
                found.add(rel)
            elif isinstance(node, ast.Attribute) and node.attr == "base_url" and not isinstance(node.ctx, ast.Load):
                if "exchange" in ast.unparse(node.value).lower():  # ``adapter._exchange.base_url = ...``
                    redirects.append(f"{rel}:{node.lineno}")
    assert found == allowed, f"Exchange clients outside the reviewed modules: {sorted(found ^ allowed)}"
    assert not redirects, f"base_url of an exchange client is reassigned: {redirects}"


def test_testnet_endpoint_is_defined_once_as_a_literal() -> None:
    """Rule 5c: ``TESTNET_API_URL`` is bound once in ``src/`` and ``scripts/``: a literal in ``execution/contracts.py``."""
    bindings: list[str] = []
    for path in [*_iter_py_files(PKG_ROOT), *_iter_py_files(REPO_ROOT / "scripts")]:
        source = path.read_text(encoding="utf-8")
        if "TESTNET_API_URL" not in source:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(ast.parse(source, filename=str(path))):
            stored = (isinstance(node, ast.Name) and node.id == "TESTNET_API_URL") or (
                isinstance(node, ast.Attribute) and node.attr == "TESTNET_API_URL"
            )
            if stored and not isinstance(node.ctx, ast.Load):  # type: ignore[attr-defined]
                bindings.append(f"{rel}:{node.lineno}")  # type: ignore[attr-defined]
            if isinstance(node, ast.arg) and node.arg == "TESTNET_API_URL":
                bindings.append(f"{rel}:{node.lineno} (parameter)")
            if isinstance(node, ast.alias) and node.asname == "TESTNET_API_URL":
                assert node.name == "TESTNET_API_URL", f"{rel}:{node.lineno} binds TESTNET_API_URL to {node.name}"
    contracts = PKG_ROOT / "execution" / "contracts.py"
    tree = ast.parse(contracts.read_text(encoding="utf-8"), filename=str(contracts))
    pins = [n for n in tree.body if isinstance(n, ast.Assign) and any(_is_testnet_const(t) for t in n.targets)]
    assert len(pins) == 1 and isinstance(pins[0].value, ast.Constant) and pins[0].value.value == TESTNET_API_URL_LITERAL
    assert bindings == [f"src/hl_quant/execution/contracts.py:{pins[0].lineno}"], f"TESTNET_API_URL is bound in {bindings}"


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
        "hl_quant.execution.adapters.hl_testnet_sdk",
        "hl_quant.execution.testnet",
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


# --------------------------------------------------------------------------- Rule 16


def test_scheduling_package_stays_behind_facade_and_out_of_api_and_live_execution() -> None:
    """Rule 16: ``scheduling/**`` (the worker scheduler) never imports its own facade, the API or live execution.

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


# --------------------------------------------------------------------------- Rule 17


def test_execution_package_never_imports_the_executor_entry_point() -> None:
    """Rule 17: ``execution/**`` holds the executor; ``hl_testnet_executor`` re-exports it and is never imported back."""
    files = _iter_py_files(PKG_ROOT / "execution")
    assert files, f"Expected execution modules under {PKG_ROOT / 'execution'}"

    violations = _collect_import_violations(files, ("hl_quant.hl_testnet_executor", "hl_quant.execution_core"))
    assert not violations, "execution/ depends on the flat entry point again:\n" + "\n".join(violations)


# --------------------------------------------------------------------------- Rule 12

# Package-level edges allowed to close a cycle, pinned to the only files that may carry them.
# Every other cross-package import must keep the v2 package graph acyclic.
_ALLOWED_CYCLE_EDGES: dict[tuple[str, str], frozenset[str]] = {
    # ``build_eligibility_policy_from_config`` turns config/instruments.yaml into a domain
    # ``EligibilityPolicy``. ``domain`` only imports the stdlib-only ``common.num`` and
    # ``hl_quant.common`` resolves ``config_loader`` lazily (PEP 562), so there is no module cycle.
    ("common", "domain"): frozenset({"src/hl_quant/common/config_loader.py"}),
    # Lazy PEP 562 alias of ``resolve_unified_mm_universe`` for a script (see rule 1a); never runs
    # at import time.
    ("domain", "apps"): frozenset({"src/hl_quant/domain/mm_universe.py"}),
}


def _v2_package_edges() -> dict[tuple[str, str], set[str]]:
    """``(src_pkg, dst_pkg) -> files`` for every import (module-level, function-local, TYPE_CHECKING)."""
    v2 = set(V2_DOMAIN_PACKAGES)
    edges: dict[tuple[str, str], set[str]] = defaultdict(set)
    for pkg in V2_DOMAIN_PACKAGES:
        for path in _iter_py_files(PKG_ROOT / pkg):
            rel = str(path.relative_to(REPO_ROOT))
            for _lineno, mod in _extract_imported_modules(path):
                parts = mod.split(".")
                if len(parts) >= 2 and parts[0] == "hl_quant" and parts[1] in v2 and parts[1] != pkg:
                    edges[(pkg, parts[1])].add(rel)
    return edges


def _find_cycle(graph: Mapping[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if nxt not in state:
                found = dfs(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for start in sorted(graph):
        if start not in state:
            found = dfs(start)
            if found:
                return found
    return None


def test_v2_packages_have_no_package_level_import_cycle() -> None:
    """Rule 12: the v2 packages form a DAG (function-local imports count); only pinned edges may close a loop."""
    edges = _v2_package_edges()
    graph: dict[str, set[str]] = defaultdict(set)
    unexpected_files: list[str] = []
    for (src, dst), files in sorted(edges.items()):
        allowed = _ALLOWED_CYCLE_EDGES.get((src, dst))
        if allowed is not None:
            extra = sorted(files - allowed)
            if extra:
                unexpected_files.append(f"{src} -> {dst} from {extra} (only {sorted(allowed)} is pinned)")
            continue
        graph[src].add(dst)
    assert not unexpected_files, "Pinned cycle edges gained new importers:\n" + "\n".join(unexpected_files)

    cycle = _find_cycle(graph)
    assert cycle is None, "Package-level import cycle between v2 packages: " + " -> ".join(cycle or [])

    stale = sorted(f"{s} -> {d}" for (s, d) in _ALLOWED_CYCLE_EDGES if (s, d) not in edges)
    assert not stale, f"Remove stale _ALLOWED_CYCLE_EDGES entries: {stale}"
    for (src, dst) in _ALLOWED_CYCLE_EDGES:
        assert _find_cycle({**graph, src: {*graph.get(src, set()), dst}}) is not None, (
            f"_ALLOWED_CYCLE_EDGES entry {src} -> {dst} no longer closes a cycle; move it to the plain graph"
        )


# --------------------------------------------------------------------------- Rule 13

# Flat ``src/hl_quant/*.py`` modules that only re-export a v2 package. v2 code imports the canonical
# module instead, so the layering stays visible to rules 1-12.
FLAT_SHIM_MODULES: tuple[str, ...] = (
    "hl_quant.execution_core",
    "hl_quant.hl_analytics_risk",
    "hl_quant.hl_autopilot",
    "hl_quant.hl_diagnostics_doctor",
    "hl_quant.hl_telemetry_diagnostics",
    "hl_quant.instrument_registry",
    "hl_quant.low_latency_runner",
    "hl_quant.market_data_bus",
    "hl_quant.order_ledger",
)
# Pinned imports still to migrate: shim -> files. The set may only shrink (the test fails on stale
# entries). ``api/`` is owned by a separate workstream; the two diagnostics facades are migrated in a
# follow-up (~45 call sites, several tests patch names on the facades).
_PENDING_SHIM_IMPORTS: dict[str, frozenset[str]] = {
    "hl_quant.hl_analytics_risk": frozenset({"src/hl_quant/api/app.py"}),
    "hl_quant.hl_diagnostics_doctor": frozenset(
        {
            "src/hl_quant/analytics/desk_payload.py",
            "src/hl_quant/analytics/sleeve_rows.py",
            "src/hl_quant/api/app.py",
        }
    ),
    "hl_quant.hl_telemetry_diagnostics": frozenset(
        {
            "src/hl_quant/api/app.py",
            "src/hl_quant/api/routers/diagnostics.py",
            "src/hl_quant/apps/cex_dex/closing.py",
            "src/hl_quant/apps/cex_dex/depth.py",
            "src/hl_quant/apps/cex_dex/eligibility.py",
            "src/hl_quant/apps/cex_dex/pricing.py",
            "src/hl_quant/apps/cex_dex/rotation.py",
            "src/hl_quant/apps/cex_dex/settlement.py",
            "src/hl_quant/apps/cex_dex/valuation.py",
            "src/hl_quant/apps/spot_perp/allocation.py",
            "src/hl_quant/apps/spot_perp/eligibility.py",
            "src/hl_quant/apps/spot_perp/entries.py",
            "src/hl_quant/apps/spot_perp/exits.py",
            "src/hl_quant/apps/spot_perp/fills.py",
            "src/hl_quant/apps/spot_perp/settlement.py",
            "src/hl_quant/apps/spot_perp/valuation.py",
            "src/hl_quant/apps/xsec/fills.py",
            "src/hl_quant/apps/xsec/rebalance.py",
            "src/hl_quant/apps/xsec/settlement.py",
            "src/hl_quant/apps/xsec/valuation.py",
            "src/hl_quant/autopilot/tick_inputs.py",
            "src/hl_quant/telemetry/collectors/diagnostics.py",
            "src/hl_quant/telemetry/collectors/execution.py",
        }
    ),
}


def test_v2_packages_never_import_flat_root_shims() -> None:
    """Rule 13: v2 packages import canonical modules, never a flat root re-export shim/facade."""
    for shim in FLAT_SHIM_MODULES:
        assert (SRC_ROOT / (shim.replace(".", "/") + ".py")).is_file(), f"Shim {shim} is gone: drop it from the list"

    violations: list[str] = []
    seen: dict[str, set[str]] = defaultdict(set)
    for pkg in V2_DOMAIN_PACKAGES:
        for path in _iter_py_files(PKG_ROOT / pkg):
            rel = str(path.relative_to(REPO_ROOT))
            for lineno, mod in _extract_imported_modules(path):
                shim = _matches_forbidden(mod, FLAT_SHIM_MODULES)
                if shim is None:
                    continue
                seen[shim].add(rel)
                if rel not in _PENDING_SHIM_IMPORTS.get(shim, frozenset()):
                    violations.append(f"{rel}:{lineno} imports flat shim {mod!r}; import the canonical v2 module")
    assert not violations, "Flat shim imports from v2 packages:\n" + "\n".join(violations)

    stale = sorted(
        f"{shim}: {rel}" for shim, files in _PENDING_SHIM_IMPORTS.items() for rel in files if rel not in seen[shim]
    )
    assert not stale, "Remove migrated entries from _PENDING_SHIM_IMPORTS:\n" + "\n".join(stale)


# --------------------------------------------------------------------------- Rule 14

_ISOLATED_IMPORTS: tuple[str, ...] = (
    "hl_quant.execution.contracts",
    "hl_quant.execution.adapters.paper_l2",
    "hl_quant.data.market_data_bus",
)
_HEAVY_OR_LIVE_MODULES: tuple[str, ...] = (
    "httpx",
    "hyperliquid",
    "hl_quant.execution.testnet",
    "hl_quant.execution.adapters.hl_testnet_sdk",
    "hl_quant.hl_testnet_executor",
    "hl_quant.hl_mm_avellaneda_stoikov",
)


def test_offline_paper_and_market_data_modules_load_no_live_stack() -> None:
    """Rule 14: the contracts, the paper adapter and the market data bus never load httpx, the SDK, the executor or the MM engine."""
    for module in _ISOLATED_IMPORTS:
        probe = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
            f"import {module}\n"
            f"print(json.dumps([m for m in {list(_HEAVY_OR_LIVE_MODULES)!r} if m in sys.modules]))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])
        assert loaded == [], f"import {module} loaded {loaded}"


# --------------------------------------------------------------------------- Rule 15

_PURE_CLOCK_PACKAGES: tuple[str, ...] = ("domain", "alpha", "risk", "portfolio")
_CLOCK_ATTRS_BY_BASE: dict[str, frozenset[str]] = {
    "time": frozenset({"time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns"}),
    "datetime": frozenset({"now", "utcnow", "today"}),
    "date": frozenset({"today"}),
    "Timestamp": frozenset({"now", "utcnow", "today"}),
}
# Pinned ``x if x is not None else time.time()`` fallbacks: (file, enclosing function) -> reason.
# The list may only shrink: make the time a required argument and drop the entry.
_CLOCK_FALLBACK_SITES: dict[tuple[str, str], str] = {
    ("src/hl_quant/domain/instruments.py", "_evaluate_spec_eligibility"): (
        "TradFi off-hours check when evaluate_eligibility() gets no ts_ms"
    ),
    ("src/hl_quant/alpha/carry/spot_perp/borrow.py", "verify_live_borrow_availability"): (
        "borrow-quote age when the caller passes no now_ms"
    ),
    ("src/hl_quant/risk/violations.py", "check_kill_switch"): "funding blackout / staleness when no now_ms",
}


def test_pure_packages_do_not_read_the_wall_clock() -> None:
    """Rule 15: pure packages take time as an argument; only pinned ``None`` fallbacks may call the clock."""
    violations: list[str] = []
    used: set[tuple[str, str]] = set()

    for pkg in _PURE_CLOCK_PACKAGES:
        for path in _iter_py_files(PKG_ROOT / pkg):
            rel = str(path.relative_to(REPO_ROOT))
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

            def visit(node: ast.AST, func: str, rel: str = rel) -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    func = node.name
                hit: str | None = None
                if isinstance(node, ast.ImportFrom) and node.module == "time":
                    clock = sorted(a.name for a in node.names if a.name in _CLOCK_ATTRS_BY_BASE["time"])
                    if clock:
                        hit = f"from time import {', '.join(clock)}"
                elif isinstance(node, ast.Attribute):
                    base = node.value
                    base_name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else ""
                    if node.attr in _CLOCK_ATTRS_BY_BASE.get(base_name, frozenset()):
                        hit = f"{base_name}.{node.attr}"
                if hit is not None:
                    if (rel, func) in _CLOCK_FALLBACK_SITES:
                        used.add((rel, func))
                    else:
                        violations.append(f"{rel}:{getattr(node, 'lineno', '?')} reads the clock ({hit}) in {func or '<module>'}")
                for child in ast.iter_child_nodes(node):
                    visit(child, func)

            visit(tree, "")

    assert not violations, (
        "Pure packages must take the tick time as an argument, not read the clock:\n" + "\n".join(violations)
    )
    stale = sorted(set(_CLOCK_FALLBACK_SITES) - used)
    assert not stale, f"Remove stale _CLOCK_FALLBACK_SITES entries: {stale}"
