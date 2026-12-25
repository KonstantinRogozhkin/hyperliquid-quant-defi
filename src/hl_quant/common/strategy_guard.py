"""What untrusted strategy code may touch: the AST check of its source and the runtime guard of its process.

Used by :mod:`hl_quant.strategy_sandbox`, which runs the code itself.
"""

from __future__ import annotations

import ast
import builtins as _py_builtins
from functools import lru_cache
import importlib
import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType
from typing import Any
import warnings
import zoneinfo

import numpy as np
import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.kernel_jail import confine_process

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "typing",
        "dataclasses",
        "functools",
        "itertools",
        "collections",
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "__import__",
        "compile",
        "globals",
        "locals",
        "breakpoint",
        "input",
        "getattr",
        "setattr",
        "delattr",
    }
)

# Allowed packages carry their own way out: file helpers (``np.load``, ``pd.read_csv``, ``df.to_pickle``), string
# evaluation (``df.eval``/``df.query``), raw pointers and stack frames. Every dunder attribute is forbidden as well.
FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "eval", "query", "open", "ctypes", "ctypeslib", "pickle",
        "load", "loads", "loadtxt", "genfromtxt", "fromfile", "fromregex", "memmap", "open_memmap", "DataSource",
        "dump", "dumps", "save", "savez", "savez_compressed", "savetxt", "tofile", "save_model", "save_binary",
        "ExcelFile", "ExcelWriter", "HDFStore",
        "to_clipboard", "to_csv", "to_excel", "to_feather", "to_gbq", "to_hdf", "to_html", "to_iceberg", "to_json",
        "to_latex", "to_markdown", "to_orc", "to_parquet", "to_pickle", "to_sql", "to_stata", "to_xml",
        "ag_frame", "cr_frame", "f_back", "f_builtins", "f_globals", "f_locals", "gi_frame", "tb_frame", "tb_next",
    }
)  # fmt: skip
FORBIDDEN_ATTR_PREFIXES: tuple[str, ...] = ("read_",)

# Submodules of allowed packages that exist to do I/O or to reach the interpreter.
FORBIDDEN_MODULES: tuple[str, ...] = (
    "numpy.ctypeslib",
    "numpy.f2py",
    "numpy.lib.format",
    "numpy.lib.npyio",
    "numpy.testing",
    "pandas.compat",
    "pandas.core.computation",
    "pandas.io",
    "pandas.testing",
    "pandas.util",
    "scipy.datasets",
    "scipy.io",
    "sklearn.datasets",
    "sklearn.externals",
)

SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "bool",
    "callable",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "hash",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "RuntimeError",
    "ZeroDivisionError",
)


class StrategySandboxError(ValueError):
    """Raised when strategy source violates sandbox security or interface contracts."""


def _check_attr_name(name: str) -> None:
    is_dunder = name.startswith("__") and name.endswith("__")
    if is_dunder or name in FORBIDDEN_ATTRS or name.startswith(FORBIDDEN_ATTR_PREFIXES):
        raise StrategySandboxError(f"forbidden attribute access: {name}")


def _check_module_name(name: str, label: str) -> None:
    parts = name.split(".")
    if (
        parts[0] not in ALLOWED_IMPORTS
        or any(p.startswith("__") for p in parts)
        or any(name == m or name.startswith(f"{m}.") for m in FORBIDDEN_MODULES)
    ):
        raise StrategySandboxError(f"forbidden module access: {label} ({name})")


def _import_or_none(name: str) -> ModuleType | None:
    _check_module_name(name, name)  # before the import: it runs the module's code in this process
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    except SystemExit as exc:
        raise StrategySandboxError(f"module exits on import: {name}") from exc
    _check_module_name(module.__name__, name)
    return module


def _imported_objects(tree: ast.AST) -> dict[str, Any]:
    """Map every name bound by an import to its object; a package missing here fails later, when it is imported."""
    bound: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = _import_or_none(alias.name)
                top = alias.name.split(".")[0]
                bound[alias.asname or top] = module if alias.asname else _import_or_none(top)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = _import_or_none(node.module)
            for alias in node.names:
                if alias.name == "*":
                    raise StrategySandboxError("star imports are not allowed in strategy source")
                _check_attr_name(alias.name)
                obj = getattr(module, alias.name, None)
                if isinstance(obj, ModuleType):
                    _check_module_name(obj.__name__, f"{node.module}.{alias.name}")
                bound[alias.asname or alias.name] = obj
    return bound


def _check_module_reach(tree: ast.AST) -> None:
    """Follow each attribute chain that starts at an imported module and refuse to leave the allowed packages.

    ``pd.io.common.os`` never imports ``os``, so an import allowlist alone does not stop it. A module may only be
    used as ``module.name``: passed around as a value, it could no longer be followed.
    """
    bound = {name: obj for name, obj in _imported_objects(tree).items() if isinstance(obj, ModuleType)}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bound):
            continue
        obj: Any = bound[node.id]
        label = node.id
        cur: ast.AST = node
        while isinstance(obj, ModuleType):
            parent = parents.get(cur)
            if not (isinstance(parent, ast.Attribute) and parent.value is cur):
                raise StrategySandboxError(f"module used as a value: {label}")
            label = f"{label}.{parent.attr}"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obj = getattr(obj, parent.attr, None)
            if isinstance(obj, ModuleType):
                _check_module_name(obj.__name__, label)
            cur = parent


def validate_strategy_source(source: str) -> None:
    """Validate strategy Python AST against allowlisted imports, builtins, and entrypoints."""
    if not isinstance(source, str) or not source.strip():
        raise StrategySandboxError("strategy source must be a non-empty string")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise StrategySandboxError(f"syntax error in strategy source: {exc}") from exc

    has_generate_weights = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "generate_weights":
            has_generate_weights = True
            break
    if not has_generate_weights:
        raise StrategySandboxError("strategy must define a top-level `generate_weights(market, config)` function")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod not in ALLOWED_IMPORTS:
                    raise StrategySandboxError(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise StrategySandboxError("relative imports are not allowed in strategy source")
            top_mod = node.module.split(".")[0]
            if top_mod not in ALLOWED_IMPORTS:
                raise StrategySandboxError(f"forbidden import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                raise StrategySandboxError(f"forbidden builtin call: {node.func.id}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_BUILTINS or (node.id.startswith("__") and node.id.endswith("__")):
                raise StrategySandboxError(f"forbidden builtin reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            _check_attr_name(node.attr)
        elif isinstance(node, ast.MatchClass):
            for attr in node.kwd_attrs:  # ``case Cls(attr=x)`` reads an attribute without an ast.Attribute
                _check_attr_name(attr)
    _check_module_reach(tree)


@lru_cache(maxsize=1024)
def validate_strategy_source_once(source: str) -> None:
    """:func:`validate_strategy_source` remembered per process by the exact source text.

    For readers that reload a whole model registry on every dashboard rebuild. A rejected source raises and is
    checked again each time; the sandbox still validates the source itself before every run.
    """
    validate_strategy_source(source)


def restricted_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise StrategySandboxError("relative imports are not allowed")
    top_mod = name.split(".")[0]
    if top_mod not in ALLOWED_IMPORTS:
        raise StrategySandboxError(f"forbidden import: {name}")
    return _py_builtins.__import__(name, globals_dict, locals_dict, fromlist, level)


# What strategy code may use on top of the loaded libraries: the 67 live models take under 0.15 GiB, even on 180 days
# of 60 coins.
SANDBOX_CPU_SECONDS = 60
SANDBOX_MEMORY_BYTES = 1024**3
SANDBOX_FILE_BYTES = 256 * 1024**2

_DENIED_AUDIT_PREFIXES: tuple[str, ...] = (
    "ctypes.",
    "fcntl.",
    "ftplib.",
    "gc.",
    "http.",
    "mmap.",
    "os.",
    "pty.",
    "resource.",
    "shutil.",
    "signal.",
    "smtplib.",
    "socket.",
    "sqlite3.",
    "subprocess.",
    "tempfile.",
    "urllib.",
    "webbrowser.",
)
_HARMLESS_AUDIT_EVENTS: frozenset[str] = frozenset(
    {
        "os.putenv",
        "os.unsetenv",
        "ctypes.addressof",
        "ctypes.cdata/buffer",
        "ctypes.create_string_buffer",
        "ctypes.create_unicode_buffer",
    }
)


def _library_roots() -> tuple[str, ...]:
    """Directories the guarded process may still read: the standard library, installed packages, time zones."""
    paths = sysconfig.get_paths()
    roots = [paths[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")]
    roots += [str(Path(np.__file__).parents[1]), str(Path(pd.__file__).parents[1]), *zoneinfo.TZPATH]
    return tuple(sorted({os.path.realpath(r) + os.sep for r in roots if r}))


def install_runtime_guard(*, warm_sklearn: bool = False) -> tuple[str, ...]:
    """Take file, process, network and native-library access away from this process for good.

    Runs in the sandbox child right before the strategy code. ``sys.addaudithook`` hooks cannot be removed and see
    the call itself, so this also stops what the AST check cannot follow (``df.apply("to_csv")``, helpers called
    from inside a library). Lazy imports keep working: installed packages stay readable. Native code that opens
    files on its own passes the hook unseen, so on Linux the kernel enforces the same rules; the returned names
    are the :data:`hl_quant.common.kernel_jail.LAYERS` in force.
    """
    if warm_sklearn:
        # threadpoolctl looks the BLAS libraries up through libc once per process: do it before that is denied.
        try:
            from sklearn.utils.parallel import _get_threadpool_controller

            _get_threadpool_controller()
        except (ImportError, AttributeError, OSError) as exc:
            note_degraded(__name__, "warm_sklearn", exc)
    roots = _library_roots()
    layers = confine_process(
        roots, cpu_seconds=SANDBOX_CPU_SECONDS, extra_memory_bytes=SANDBOX_MEMORY_BYTES, file_bytes=SANDBOX_FILE_BYTES
    )
    realpath, fsdecode = os.path.realpath, os.fsdecode
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def _in_libraries(path: object) -> bool:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        return (realpath(fsdecode(path)) + os.sep).startswith(roots)

    def _guard(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            path, mode, flags = (*args, None, None, None)[:3]
            writes = any(ch in "wax+" for ch in mode) if isinstance(mode, str) else bool((flags or 0) & write_flags)
            if not writes and _in_libraries(path):
                return
        elif not event.startswith(_DENIED_AUDIT_PREFIXES) or event in _HARMLESS_AUDIT_EVENTS:
            return
        elif event in ("os.listdir", "os.scandir", "ctypes.dlopen") and _in_libraries(args[0] if args else None):
            return
        elif event == "ctypes.dlsym" and _in_libraries(getattr(args[0], "_name", None)):
            return
        raise PermissionError(f"strategy sandbox denies {event}")

    sys.addaudithook(_guard)
    return layers
