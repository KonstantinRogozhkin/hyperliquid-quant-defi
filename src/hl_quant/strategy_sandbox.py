"""Isolated market-neutral strategy contract, anti-leakage sandbox, and 7-day forward judge.

Research only; no orders placed and zero external monorepo dependencies.
"""

from __future__ import annotations

import ast
import builtins as _py_builtins
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import threading
from types import ModuleType
from typing import Any, Callable
import warnings
import zoneinfo

import numpy as np
import pandas as pd

from hl_quant import alpha_families as af

SUPPORTED_MODES: tuple[str, ...] = ("hl_single_venue", "cross_venue")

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

DEFAULT_EXECUTION_TIMEOUT_SEC = 60.0
LIVE_WINDOW_HOURS = 696  # history the promoted pool replays on every live tick

_SUBPROCESS_BOOTSTRAP = """
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass

sys.dont_write_bytecode = True
src_root, in_npz, in_meta, src_py, out_npz, out_meta = sys.argv[1:7]
if src_root not in sys.path:
    sys.path.insert(0, src_root)

from hl_quant import strategy_sandbox as ss

meta = json.loads(Path(in_meta).read_text(encoding="utf-8"))
coins = list(meta["coins"])
config = dict(meta["config"])

with np.load(in_npz, allow_pickle=False) as data:
    hours = np.asarray(data["hours"], dtype=np.int64)
    view = ss.WideMarketView.from_shifted(
        hours,
        coins,
        {
            name: pd.DataFrame(np.asarray(data[name], dtype=np.float64), index=hours, columns=coins)
            for name in ss.VIEW_FIELDS
        },
    )

source = Path(src_py).read_text(encoding="utf-8")
# The outputs are opened first: from here on the process can neither open files nor start anything.
weights_fh = open(out_npz, "wb")
meta_fh = open(out_meta, "w", encoding="utf-8")
ss.install_runtime_guard(warm_sklearn="sklearn" in source)
fn, mode = ss.load_strategy_callable(source)
weights = fn(view, config)
if not isinstance(weights, pd.DataFrame):
    meta_fh.write(json.dumps({"mode": mode, "is_dataframe": False}))
else:
    idx_list = [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in weights.index.tolist()]
    col_list = [str(c) for c in weights.columns.tolist()]
    arr = np.asarray(weights.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)
    np.savez(weights_fh, weights=arr)
    meta_fh.write(json.dumps({"mode": mode, "is_dataframe": True, "index": idx_list, "columns": col_list}))
weights_fh.close()
meta_fh.close()
"""


class StrategySandboxError(ValueError):
    """Raised when strategy source violates sandbox security or interface contracts."""


@dataclass(frozen=True, slots=True)
class SandboxCosts:
    hl_base_bps: float = 1.5
    hl_stress_bps: float = 5.0
    cross_venue_base_bps: float = 3.5
    cross_venue_stress_bps: float = 5.5


@dataclass(frozen=True, slots=True)
class NeutralityLimits:
    max_net_exposure: float = 1e-3
    max_gross_leverage: float = 1.0
    max_single_coin_weight: float = 0.25
    max_abs_btc_corr: float = 0.15


@dataclass(frozen=True, slots=True)
class ForwardProvenance:
    """Cryptographic and temporal provenance required for auditable forward-hold verdicts."""

    code_sha256: str
    data_sha256: str
    config_sha256: str
    submitted_at_ms: int
    build_sha: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ForwardVerdictThresholds:
    min_forward_hours: int = 144
    min_stressed_sharpe: float = 0.5
    min_stressed_total_return: float = 0.0
    max_drawdown: float = -0.05
    max_abs_btc_corr: float = 0.20
    min_ex_top1_return: float = -0.01
    max_portfolio_corr: float = 0.50
    require_provenance: bool = True
    require_portfolio_corr: bool = True


@dataclass(frozen=True, slots=True)
class DeepQualityGates:
    """Calibrated anti-overfitting, cost/lag stress, stability, LOCO, and OOU quality gates."""

    min_stressed_sharpe: float = 0.50
    min_lag1h_sharpe: float = 0.25
    min_lag2h_sharpe: float = 0.15
    min_stress10bp_sharpe: float = 0.25
    min_mean_gross: float = 0.25
    min_active_hours_frac: float = 0.50
    min_stressed_apr: float = 0.05
    min_h1_sharpe: float = 0.50
    min_h2_sharpe: float = 0.50
    min_positive_months: int = 2
    min_month_sharpe: float = -1.50
    min_ex_top1_return: float = 0.0
    min_loco_sharpe: float = 0.25
    min_oou_stressed_sharpe: float = 0.35
    min_oou_lag1h_sharpe: float = 0.10
    min_oou_mean_gross: float = 0.20


@dataclass(frozen=True, slots=True)
class StrategyEvalReport:
    code_sha256: str
    mode: str
    anti_leakage_ok: bool
    anti_leakage_max_diff: float
    neutrality_ok: bool
    neutrality_violations: list[str]
    base_metrics: dict[str, float]
    stressed_metrics: dict[str, float]
    lag1h_stressed_metrics: dict[str, float]
    ex_top1_stressed_metrics: dict[str, float]
    btc_corr: float | None
    eval_start_ms: int
    eval_end_ms: int
    passed_dev_gates: bool
    gate_reasons: list[str] = field(default_factory=list)
    deep_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ForwardVerdict:
    passed: bool
    status: str  # "accepted" or "rejected"
    reasons: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Observables a strategy may see, in the order they are written to the sandbox input.
VIEW_FIELDS: tuple[str, ...] = (
    "hl_close",
    "hl_open",
    "hl_high",
    "hl_low",
    "hl_rate_h",
    "hl_notional",
    "hl_trades",
    "hl_premium",
    "bybit_close",
    "bybit_rate_h",
    "bybit_notional",
    "binance_close",
    "binance_rate_h",
    "binance_notional",
    "okx_close",
    "okx_rate_h",
    "okx_notional",
)


class WideMarketView:
    """Read-only strictly causal view of ``WideMarket`` (all observables shifted by 1 bar).

    Row ``t`` only exposes completed market data from ``<= t-1`` so unshifted
    ``market.hl_close.pct_change()`` cannot leak ``hl_ret_next[t]``.
    """

    def __init__(self, market: af.WideMarket) -> None:
        self._hours = np.array(market.hours, copy=True)
        self._hours.setflags(write=False)
        self._coins = tuple(market.coins)
        self._hl_close = market.hl_close.shift(1)
        self._hl_open = (market.hl_open if market.hl_open is not None else market.hl_close).shift(1)
        self._hl_high = (market.hl_high if market.hl_high is not None else market.hl_close).shift(1)
        self._hl_low = (market.hl_low if market.hl_low is not None else market.hl_close).shift(1)
        self._hl_rate_h = market.hl_rate_h.shift(1)
        self._hl_notional = market.hl_notional.shift(1)
        zeros = pd.DataFrame(0.0, index=market.hl_close.index, columns=market.hl_close.columns, dtype=float)
        self._hl_trades = (market.hl_trades if market.hl_trades is not None else zeros).shift(1)
        self._hl_premium = (market.hl_premium if market.hl_premium is not None else zeros).shift(1)
        self._bybit_close = market.bybit_close.shift(1)
        self._bybit_rate_h = market.bybit_rate_h.shift(1)
        self._bybit_notional = market.bybit_notional.shift(1)
        self._binance_close = market.binance_close.shift(1)
        self._binance_rate_h = market.binance_rate_h.shift(1)
        self._binance_notional = market.binance_notional.shift(1)
        self._okx_close = market.okx_close.shift(1)
        self._okx_rate_h = market.okx_rate_h.shift(1)
        self._okx_notional = market.okx_notional.shift(1)

    @classmethod
    def from_shifted(cls, hours: np.ndarray, coins: list[str], frames: dict[str, pd.DataFrame]) -> WideMarketView:
        """Rebuild the view in the sandbox child from ``VIEW_FIELDS`` frames that were shifted by the parent."""
        view = cls.__new__(cls)
        view._hours = np.array(hours, copy=True)
        view._hours.setflags(write=False)
        view._coins = tuple(coins)
        for name in VIEW_FIELDS:
            setattr(view, f"_{name}", frames[name])
        return view

    def shifted_frame(self, name: str) -> pd.DataFrame:
        """The causal (shifted) matrix of one ``VIEW_FIELDS`` observable."""
        return getattr(self, f"_{name}")

    @property
    def hours(self) -> np.ndarray:
        return self._hours

    @property
    def coins(self) -> list[str]:
        return list(self._coins)

    @property
    def hl_close(self) -> pd.DataFrame:
        return self._hl_close.copy()

    @property
    def hl_open(self) -> pd.DataFrame:
        return self._hl_open.copy()

    @property
    def hl_high(self) -> pd.DataFrame:
        return self._hl_high.copy()

    @property
    def hl_low(self) -> pd.DataFrame:
        return self._hl_low.copy()

    @property
    def hl_rate_h(self) -> pd.DataFrame:
        return self._hl_rate_h.copy()

    @property
    def hl_notional(self) -> pd.DataFrame:
        return self._hl_notional.copy()

    @property
    def hl_trades(self) -> pd.DataFrame:
        return self._hl_trades.copy()

    @property
    def hl_premium(self) -> pd.DataFrame:
        return self._hl_premium.copy()

    @property
    def bybit_close(self) -> pd.DataFrame:
        return self._bybit_close.copy()

    @property
    def bybit_rate_h(self) -> pd.DataFrame:
        return self._bybit_rate_h.copy()

    @property
    def bybit_notional(self) -> pd.DataFrame:
        return self._bybit_notional.copy()

    @property
    def binance_close(self) -> pd.DataFrame:
        return self._binance_close.copy()

    @property
    def binance_rate_h(self) -> pd.DataFrame:
        return self._binance_rate_h.copy()

    @property
    def binance_notional(self) -> pd.DataFrame:
        return self._binance_notional.copy()

    @property
    def okx_close(self) -> pd.DataFrame:
        return self._okx_close.copy()

    @property
    def okx_rate_h(self) -> pd.DataFrame:
        return self._okx_rate_h.copy()

    @property
    def okx_notional(self) -> pd.DataFrame:
        return self._okx_notional.copy()


def slice_market(market: af.WideMarket, end_idx: int, *, start_idx: int = 0) -> af.WideMarket:
    """Return ``[start_idx:end_idx]`` of ``WideMarket`` for truncation tests and fixed history windows."""
    if end_idx <= 0 or end_idx > len(market.hours):
        raise ValueError(f"end_idx={end_idx} out of range for market with {len(market.hours)} hours")
    if not 0 <= start_idx < end_idx:
        raise ValueError(f"start_idx={start_idx} out of range for end_idx={end_idx}")
    sl = slice(start_idx, end_idx)
    return af.WideMarket(
        hours=market.hours[sl].copy(),
        coins=list(market.coins),
        hl_close=market.hl_close.iloc[sl].copy(),
        hl_ret_next=market.hl_ret_next.iloc[sl].copy(),
        hl_fund_next=market.hl_fund_next.iloc[sl].copy(),
        hl_rate_h=market.hl_rate_h.iloc[sl].copy(),
        hl_notional=market.hl_notional.iloc[sl].copy(),
        bybit_close=market.bybit_close.iloc[sl].copy(),
        bybit_ret_next=market.bybit_ret_next.iloc[sl].copy(),
        bybit_fund_next=market.bybit_fund_next.iloc[sl].copy(),
        bybit_rate_h=market.bybit_rate_h.iloc[sl].copy(),
        bybit_notional=market.bybit_notional.iloc[sl].copy(),
        binance_close=market.binance_close.iloc[sl].copy(),
        binance_ret_next=market.binance_ret_next.iloc[sl].copy(),
        binance_fund_next=market.binance_fund_next.iloc[sl].copy(),
        binance_rate_h=market.binance_rate_h.iloc[sl].copy(),
        binance_notional=market.binance_notional.iloc[sl].copy(),
        okx_close=market.okx_close.iloc[sl].copy(),
        okx_ret_next=market.okx_ret_next.iloc[sl].copy(),
        okx_fund_next=market.okx_fund_next.iloc[sl].copy(),
        okx_rate_h=market.okx_rate_h.iloc[sl].copy(),
        okx_notional=market.okx_notional.iloc[sl].copy(),
        hl_open=market.hl_open.iloc[sl].copy() if market.hl_open is not None else None,
        hl_high=market.hl_high.iloc[sl].copy() if market.hl_high is not None else None,
        hl_low=market.hl_low.iloc[sl].copy() if market.hl_low is not None else None,
        hl_trades=market.hl_trades.iloc[sl].copy() if market.hl_trades is not None else None,
        hl_premium=market.hl_premium.iloc[sl].copy() if market.hl_premium is not None else None,
    )


def _check_attr_name(name: str) -> None:
    is_dunder = name.startswith("__") and name.endswith("__")
    if is_dunder or name in FORBIDDEN_ATTRS or name.startswith(FORBIDDEN_ATTR_PREFIXES):
        raise StrategySandboxError(f"forbidden attribute access: {name}")


def _check_module(module: ModuleType, label: str) -> None:
    name = module.__name__
    if name.split(".")[0] not in ALLOWED_IMPORTS or any(name == m or name.startswith(f"{m}.") for m in FORBIDDEN_MODULES):
        raise StrategySandboxError(f"forbidden module access: {label} ({name})")


def _imported_objects(tree: ast.AST) -> dict[str, Any]:
    """Map every name bound by an import to its object; a package missing here fails later, when it is imported."""
    bound: dict[str, Any] = {}
    for node in ast.walk(tree):
        try:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = importlib.import_module(alias.name)
                    top = alias.name.split(".")[0]
                    bound[alias.asname or top] = module if alias.asname else importlib.import_module(top)
                    _check_module(module, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = importlib.import_module(node.module)
                _check_module(module, node.module)
                for alias in node.names:
                    if alias.name == "*":
                        raise StrategySandboxError("star imports are not allowed in strategy source")
                    _check_attr_name(alias.name)
                    obj = getattr(module, alias.name, None)
                    if isinstance(obj, ModuleType):
                        _check_module(obj, f"{node.module}.{alias.name}")
                    bound[alias.asname or alias.name] = obj
        except ImportError:
            continue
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
                _check_module(obj, label)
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


def _restricted_import(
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


def load_strategy_callable(source: str) -> tuple[Callable[[WideMarketView, dict[str, Any]], object], str]:
    """Validate and compile ``source`` in a restricted namespace, returning ``(generate_weights, mode)``."""
    validate_strategy_source(source)
    safe_builtins: dict[str, Any] = {name: getattr(_py_builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _restricted_import
    namespace: dict[str, Any] = {"__builtins__": safe_builtins}

    compiled = compile(source, "<strategy_candidate>", "exec")
    exec(compiled, namespace, namespace)  # noqa: S102

    fn = namespace.get("generate_weights")
    if not callable(fn):
        raise StrategySandboxError("`generate_weights` must be callable")

    mode = namespace.get("STRATEGY_MODE", "hl_single_venue")
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise StrategySandboxError(f"unsupported STRATEGY_MODE {mode!r}; expected one of {SUPPORTED_MODES}")
    return fn, mode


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


def install_runtime_guard(*, warm_sklearn: bool = False) -> None:
    """Take file, process, network and native-library access away from this process for good.

    Runs in the sandbox child right before the strategy code. ``sys.addaudithook`` hooks cannot be removed and see
    the call itself, so this also stops what the AST check cannot follow (``df.apply("to_csv")``, helpers called
    from inside a library). Lazy imports keep working: installed packages stay readable.
    """
    if warm_sklearn:
        # threadpoolctl looks the BLAS libraries up through libc once per process: do it before that is denied.
        try:
            from sklearn.utils.parallel import _get_threadpool_controller

            _get_threadpool_controller()
        except (ImportError, AttributeError, OSError):
            pass
    roots = _library_roots()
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


_SHARED_MARKET_LOCK = threading.Lock()
_SHARED_MARKET_NPZ: dict[int, tuple[af.WideMarket, Path, tempfile.TemporaryDirectory[str], int]] = {}


def _write_wide_market_npz(target_npz: Path, market: af.WideMarket) -> None:
    """Serialize what a strategy may see to ``target_npz`` once (pickle-free).

    Only the shifted ``WideMarketView`` matrices go in: the file sits next to the strategy process, so it must not
    hold ``*_ret_next``/``*_fund_next`` or the unshifted closes they can be computed from.
    """
    view = WideMarketView(market)
    arrays: dict[str, Any] = {name: view.shifted_frame(name).to_numpy(dtype=np.float64) for name in VIEW_FIELDS}
    np.savez(target_npz, hours=np.asarray(market.hours, dtype=np.int64), **arrays)


@contextmanager
def shared_wide_market_npz(market: af.WideMarket) -> Iterator[Path]:
    """Serialize ``market`` once to a read-only ``.npz`` shared across a batch of sandbox runs.

    Each child ``python -I`` subprocess still executes in its own isolated temporary directory for
    ``cwd``, source, config, and output artifacts, while reusing the read-only (``0o444``) input
    tensor archive instead of rewriting every matrix per model.
    """
    key = id(market)
    created_tmp: tempfile.TemporaryDirectory[str] | None = None
    with _SHARED_MARKET_LOCK:
        existing = _SHARED_MARKET_NPZ.get(key)
        if existing is not None and existing[0] is market:
            _, npz_path, tmp_holder, refcnt = existing
            _SHARED_MARKET_NPZ[key] = (market, npz_path, tmp_holder, refcnt + 1)
            shared_path: Path | None = npz_path
        else:
            shared_path = None

    if shared_path is None:
        created_tmp = tempfile.TemporaryDirectory(prefix="hl_market_batch_")
        try:
            npz_candidate = Path(created_tmp.name) / "market_in.npz"
            _write_wide_market_npz(npz_candidate, market)
            os.chmod(npz_candidate, 0o444)
        except BaseException:
            created_tmp.cleanup()
            raise
        with _SHARED_MARKET_LOCK:
            existing = _SHARED_MARKET_NPZ.get(key)
            if existing is not None and existing[0] is market:
                _, npz_path, tmp_holder, refcnt = existing
                _SHARED_MARKET_NPZ[key] = (market, npz_path, tmp_holder, refcnt + 1)
                shared_path = npz_path
                discard_tmp = created_tmp
            else:
                _SHARED_MARKET_NPZ[key] = (market, npz_candidate, created_tmp, 1)
                shared_path = npz_candidate
                discard_tmp = None
        if discard_tmp is not None:
            try:
                os.chmod(Path(discard_tmp.name) / "market_in.npz", 0o600)
            except OSError:
                pass
            discard_tmp.cleanup()

    try:
        yield shared_path
    finally:
        cleanup_holder: tempfile.TemporaryDirectory[str] | None = None
        cleanup_npz: Path | None = None
        with _SHARED_MARKET_LOCK:
            cur = _SHARED_MARKET_NPZ.get(key)
            if cur is not None and cur[0] is market:
                _, cur_npz, cur_tmp, refcnt = cur
                if refcnt <= 1:
                    _SHARED_MARKET_NPZ.pop(key, None)
                    cleanup_holder = cur_tmp
                    cleanup_npz = cur_npz
                else:
                    _SHARED_MARKET_NPZ[key] = (market, cur_npz, cur_tmp, refcnt - 1)
        if cleanup_holder is not None:
            if cleanup_npz is not None:
                try:
                    os.chmod(cleanup_npz, 0o600)
                except OSError:
                    pass
            cleanup_holder.cleanup()


def _lookup_shared_market_npz(market: af.WideMarket) -> Path | None:
    with _SHARED_MARKET_LOCK:
        entry = _SHARED_MARKET_NPZ.get(id(market))
        if entry is not None and entry[0] is market and entry[1].is_file():
            return entry[1]
    return None


def _run_strategy_subprocess(
    source: str,
    market: af.WideMarket,
    config: dict[str, Any],
    *,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> tuple[pd.DataFrame | None, str]:
    """Execute untrusted strategy code in an isolated child Python process using pickle-free NPZ/JSON IPC."""
    validate_strategy_source(source)
    src_root = str(Path(__file__).resolve().parents[1])
    shared_in_npz = _lookup_shared_market_npz(market)

    with tempfile.TemporaryDirectory(prefix="hl_sandbox_") as tmp:
        tmp_dir = Path(tmp)
        if shared_in_npz is not None:
            in_npz = shared_in_npz
        else:
            in_npz = tmp_dir / "market_in.npz"
            _write_wide_market_npz(in_npz, market)
        in_meta = tmp_dir / "meta_in.json"
        src_py = tmp_dir / "strategy.py"
        out_npz = tmp_dir / "output.npz"
        out_meta = tmp_dir / "output_meta.json"
        in_meta.write_text(
            json.dumps({"coins": list(market.coins), "config": dict(config or {})}),
            encoding="utf-8",
        )
        src_py.write_text(source, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _SUBPROCESS_BOOTSTRAP,
                    src_root,
                    str(in_npz),
                    str(in_meta),
                    str(src_py),
                    str(out_npz),
                    str(out_meta),
                ],
                env={
                    "PATH": "",
                    "PYTHONNOUSERSITE": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                },
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise StrategySandboxError(f"strategy execution timed out after {timeout_seconds:.1f}s") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit code {proc.returncode}"
            raise StrategySandboxError(f"strategy execution failed: {tail}")

        if not out_meta.is_file():
            raise StrategySandboxError("strategy subprocess produced no output metadata")
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        mode = str(meta.get("mode", "hl_single_venue"))
        if not meta.get("is_dataframe", False):
            return None, mode
        if not out_npz.is_file():
            raise StrategySandboxError("strategy subprocess produced no weight matrix")
        with np.load(out_npz, allow_pickle=False) as out_data:
            arr = np.asarray(out_data["weights"], dtype=np.float64)
        idx = meta.get("index") or []
        cols = meta.get("columns") or []
        return pd.DataFrame(arr, index=idx, columns=cols), mode


def run_strategy_on_wide_market(
    source: str,
    market: af.WideMarket,
    *,
    config: dict[str, Any] | None = None,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> tuple[pd.DataFrame, str]:
    """Run ``source`` on ``market`` in the isolated pickle-free subprocess and return ``(weights_df, mode)``."""
    raw_weights, mode = _run_strategy_subprocess(
        source,
        market,
        dict(config or {}),
        timeout_seconds=timeout_seconds,
    )
    if not isinstance(raw_weights, pd.DataFrame):
        raise StrategySandboxError("generate_weights must return a pandas.DataFrame")
    return raw_weights, mode


def check_neutrality_invariants(
    weights: pd.DataFrame,
    *,
    mode: str,
    limits: NeutralityLimits = NeutralityLimits(),
) -> tuple[bool, list[str]]:
    """Verify dollar-neutrality, gross leverage, concentration, and non-trivial activity."""
    violations: list[str] = []
    if weights.empty:
        return False, ["empty_weights"]

    arr = weights.to_numpy(dtype=float, copy=False)
    if not np.isfinite(arr).all():
        violations.append("non_finite_weights")
        return False, violations

    gross = np.abs(arr).sum(axis=1)
    active_mask = gross > 1e-9
    active_hours = int(active_mask.sum())
    if active_hours == 0:
        violations.append("zero_active_hours")
        return False, violations

    max_gross = float(gross.max())
    if max_gross > limits.max_gross_leverage + 1e-4:
        violations.append(f"gross_leverage_exceeded:{max_gross:.4f}>{limits.max_gross_leverage:.4f}")

    max_single = float(np.abs(arr).max())
    if max_single > limits.max_single_coin_weight + 1e-4:
        violations.append(f"single_coin_weight_exceeded:{max_single:.4f}>{limits.max_single_coin_weight:.4f}")

    if mode == "hl_single_venue":
        net = np.abs(arr.sum(axis=1))
        max_net = float(net[active_mask].max())
        if max_net > limits.max_net_exposure:
            violations.append(f"net_exposure_exceeded:{max_net:.6f}>{limits.max_net_exposure:.6f}")

    return len(violations) == 0, violations


def _normalize_weights(
    raw_weights: Any,
    market: af.WideMarket,
    *,
    active_mode: str,
    enforce_liquid_mask: bool,
) -> pd.DataFrame:
    if not isinstance(raw_weights, pd.DataFrame):
        raise StrategySandboxError("generate_weights must return a pandas.DataFrame")
    arr_raw = raw_weights.to_numpy(dtype=float, copy=False)
    if np.isinf(arr_raw).any():
        raise StrategySandboxError("returned weights contain +/-inf")

    w = raw_weights.reindex(index=market.hours, columns=market.coins).fillna(0.0).astype(float)
    if active_mode == "cross_venue":
        hedge_valid = market.hl_close.shift(1).notna() & market.bybit_close.shift(1).notna()
        if not bool(hedge_valid.to_numpy().any()):
            raise StrategySandboxError("cross_venue mode requires valid hedge venue data")
        w = w.where(hedge_valid, 0.0)
    if enforce_liquid_mask:
        mask = af.causal_liquid_mask(market, require_bybit=(active_mode == "cross_venue"))
        w = w.where(mask, 0.0)
    return w


def _simulate_mode(
    market: af.WideMarket,
    weights: pd.DataFrame,
    *,
    mode: str,
    one_way_cost_bps: float,
) -> pd.DataFrame:
    if mode == "hl_single_venue":
        return af.simulate_hl_single_venue(market, weights, one_way_cost_bps=one_way_cost_bps)
    if mode == "cross_venue":
        return af.simulate_cross_venue(market, weights, one_way_cost_bps=one_way_cost_bps)
    raise StrategySandboxError(f"unsupported mode: {mode}")


def _compute_btc_corr(market: af.WideMarket, ret_slice: pd.Series) -> float | None:
    if "BTC" not in market.coins or len(ret_slice) < 3:
        return None
    btc_ret = market.hl_ret_next["BTC"].reindex(ret_slice.index).fillna(0.0)
    if float(btc_ret.std(ddof=1)) <= 1e-12:
        return None
    if float(ret_slice.std(ddof=1)) <= 1e-12:
        return 0.0
    corr = float(ret_slice.corr(btc_ret))
    return corr if math.isfinite(corr) else None


def _series_sharpe(arr: np.ndarray) -> float:
    if len(arr) < 24:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    sr = float(np.mean(arr) / sd * math.sqrt(8760.0))
    return sr if math.isfinite(sr) else 0.0


def _per_coin_net_pnl(
    market: af.WideMarket,
    weights: pd.DataFrame,
    *,
    mode: str,
    stress_bps: float,
    eval_index: pd.Index,
) -> np.ndarray:
    """Return `(T_eval, N_coins)` matrix of hourly per-coin stressed net PnL."""
    w_full = weights.reindex(index=market.hours, columns=market.coins).fillna(0.0).to_numpy(dtype=float, copy=True)
    if len(w_full) == 0:
        return np.zeros((0, len(market.coins)), dtype=float)
    w_full[-1, :] = 0.0
    prev_full = np.vstack([np.zeros((1, w_full.shape[1])), w_full[:-1, :]])
    dw_full = np.abs(w_full - prev_full)

    eval_mask = pd.Index(market.hours).isin(eval_index)
    w_eval = w_full[eval_mask]
    dw_eval = dw_full[eval_mask]

    hl_r = market.hl_ret_next.reindex(index=eval_index, columns=market.coins).fillna(0.0).to_numpy(dtype=float)
    hl_f = market.hl_fund_next.reindex(index=eval_index, columns=market.coins).fillna(0.0).to_numpy(dtype=float)

    if mode == "hl_single_venue":
        gross_pnl = w_eval * hl_r - w_eval * hl_f
        cost_pnl = -(dw_eval * (stress_bps / 1e4))
    else:
        by_r = market.bybit_ret_next.reindex(index=eval_index, columns=market.coins).fillna(0.0).to_numpy(dtype=float)
        by_f = market.bybit_fund_next.reindex(index=eval_index, columns=market.coins).fillna(0.0).to_numpy(dtype=float)
        gross_pnl = 0.5 * w_eval * ((hl_f - by_f) + (by_r - hl_r))
        cost_pnl = -0.5 * dw_eval * (stress_bps / 1e4)
    return gross_pnl + cost_pnl


def _compute_loco_min_sharpe(
    market: af.WideMarket,
    weights: pd.DataFrame,
    *,
    mode: str,
    stress_bps: float,
    eval_index: pd.Index,
) -> tuple[float, str | None]:
    """Compute minimum stressed Sharpe across leaving each altcoin out (LOCO; keeps BTC market hedge intact)."""
    if len(market.coins) < 2 or len(eval_index) < 24:
        return 0.0, None
    coin_pnl = _per_coin_net_pnl(market, weights, mode=mode, stress_bps=stress_bps, eval_index=eval_index)
    if coin_pnl.shape[0] < 24 or coin_pnl.shape[1] < 2:
        return 0.0, None
    total = coin_pnl.sum(axis=1)
    non_btc = [(idx, coin) for idx, coin in enumerate(market.coins) if coin != "BTC"]
    candidates = non_btc if len(non_btc) >= 2 else list(enumerate(market.coins))
    min_sr = float("inf")
    worst_coin: str | None = None
    for idx, coin in candidates:
        sr = _series_sharpe(total - coin_pnl[:, idx])
        if sr < min_sr:
            min_sr = sr
            worst_coin = coin
    return (round(min_sr, 4) if math.isfinite(min_sr) else 0.0), worst_coin


def _top_contributing_coin(
    market: af.WideMarket,
    weights: pd.DataFrame,
    *,
    mode: str,
    stress_bps: float,
    eval_index: pd.Index,
) -> str | None:
    """Identify the single coin contributing the highest stressed net PnL on ``eval_index``."""
    if not market.coins or len(eval_index) == 0:
        return None
    coin_pnl = _per_coin_net_pnl(market, weights, mode=mode, stress_bps=stress_bps, eval_index=eval_index)
    if coin_pnl.shape[0] == 0:
        return None
    net_pnl = coin_pnl.sum(axis=0)
    best_idx = int(np.argmax(net_pnl))
    if float(net_pnl[best_idx]) <= 0.0:
        return None
    return market.coins[best_idx]


def _finite_float(raw: Any) -> float | None:
    """Parse a finite non-boolean float, returning ``None`` for ``NaN``, ``+/-inf``, or invalid types."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _is_valid_sha_token(raw: Any, *, min_len: int = 16) -> bool:
    tok = str(raw or "").strip().lower()
    if len(tok) < min_len:
        return False
    return all(ch in "0123456789abcdef" for ch in tok)


def _check_min_finite(
    raw: Any,
    threshold: float,
    *,
    metric_name: str,
    fail_reason: str,
    reasons: list[str],
    strict_gt: bool = False,
) -> None:
    val = _finite_float(raw)
    if val is None:
        reasons.append(f"non_finite_{metric_name}")
    elif (val <= threshold) if strict_gt else (val < threshold):
        reasons.append(fail_reason)


def evaluate_strategy_full(
    source: str,
    market: af.WideMarket,
    *,
    config: dict[str, Any] | None = None,
    mode: str | None = None,
    costs: SandboxCosts = SandboxCosts(),
    limits: NeutralityLimits = NeutralityLimits(),
    truncation_hours: int = 168,
    eval_start_ms: int | None = None,
    eval_end_ms: int | None = None,
    enforce_liquid_mask: bool = False,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
    deep_gates: DeepQualityGates | None = None,
    oou_market: af.WideMarket | None = None,
) -> tuple[StrategyEvalReport, pd.Series, pd.DataFrame]:
    """Evaluate a strategy source on ``market`` and return ``(report, stressed_returns_slice, weights_slice)``."""
    code_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    cfg = dict(config or {})
    raw_weights, declared_mode = _run_strategy_subprocess(source, market, cfg, timeout_seconds=timeout_seconds)
    active_mode = mode if mode is not None else declared_mode
    if active_mode not in SUPPORTED_MODES:
        raise StrategySandboxError(f"unsupported mode {active_mode!r}")

    weights = _normalize_weights(
        raw_weights,
        market,
        active_mode=active_mode,
        enforce_liquid_mask=enforce_liquid_mask,
    )

    # Anti-leakage truncation test across multiple non-aligned cutoffs so grouped day/8h lookahead cannot hide.
    total_hours = len(market.hours)
    anti_leakage_ok = True
    anti_leakage_max_diff = 0.0
    if total_hours > 24 and truncation_hours > 0:
        base_k = min(truncation_hours, max(12, total_hours // 6))
        raw_cutoffs = [
            total_hours - base_k,
            total_hours - (base_k + 7),
            total_hours - max(13, base_k // 2 + 11),
        ]
        cutoffs = sorted({c for c in raw_cutoffs if 24 < c < total_hours})
        for cutoff in cutoffs:
            trunc_market = slice_market(market, cutoff)
            raw_trunc, _ = _run_strategy_subprocess(source, trunc_market, cfg, timeout_seconds=timeout_seconds)
            w_trunc = _normalize_weights(
                raw_trunc,
                trunc_market,
                active_mode=active_mode,
                enforce_liquid_mask=enforce_liquid_mask,
            )
            w_prefix = weights.iloc[:cutoff]
            diff = np.abs(w_prefix.to_numpy(dtype=float) - w_trunc.to_numpy(dtype=float))
            max_diff = float(diff.max()) if diff.size > 0 else 0.0
            anti_leakage_max_diff = max(anti_leakage_max_diff, max_diff)
            if anti_leakage_max_diff > 1e-6:
                anti_leakage_ok = False
                break

    # The mirror check: the live pool replays a short window, so a model whose book depends on where the history
    # starts trades something else than the research run. Reported only (0 = same book, 2 = nothing in common).
    live_window_l1_gap: float | None = None
    if deep_gates is not None and total_hours >= LIVE_WINDOW_HOURS + 24:
        live_market = slice_market(market, total_hours, start_idx=total_hours - LIVE_WINDOW_HOURS)
        raw_live, _ = _run_strategy_subprocess(source, live_market, cfg, timeout_seconds=timeout_seconds)
        w_live = _normalize_weights(
            raw_live,
            live_market,
            active_mode=active_mode,
            enforce_liquid_mask=enforce_liquid_mask,
        )
        books = [w.iloc[-1].to_numpy(dtype=float) for w in (weights, w_live)]
        unit = [b / max(float(np.abs(b).sum()), 1e-9) for b in books]
        live_window_l1_gap = round(float(np.abs(unit[0] - unit[1]).sum()), 4)

    neutrality_ok, neutrality_violations = check_neutrality_invariants(weights, mode=active_mode, limits=limits)

    base_bps = costs.hl_base_bps if active_mode == "hl_single_venue" else costs.cross_venue_base_bps
    stress_bps = costs.hl_stress_bps if active_mode == "hl_single_venue" else costs.cross_venue_stress_bps

    base_sim = _simulate_mode(market, weights, mode=active_mode, one_way_cost_bps=base_bps)
    stress_sim = _simulate_mode(market, weights, mode=active_mode, one_way_cost_bps=stress_bps)
    lag1h_weights = weights.shift(1).fillna(0.0)
    lag1h_sim = _simulate_mode(market, lag1h_weights, mode=active_mode, one_way_cost_bps=stress_bps)

    start_ms = int(eval_start_ms) if eval_start_ms is not None else int(market.hours[0])
    end_ms = int(eval_end_ms) if eval_end_ms is not None else int(market.hours[-1])
    eval_mask = (base_sim.index >= start_ms) & (base_sim.index <= end_ms)

    # When evaluating an explicit OOS/forward window, also enforce neutrality and non-zero activity
    # on the slice itself so a strategy that goes completely flat during OOS cannot pass on dev history.
    if eval_start_ms is not None or eval_end_ms is not None:
        slice_ok, slice_viols = check_neutrality_invariants(weights.loc[eval_mask], mode=active_mode, limits=limits)
        if not slice_ok:
            neutrality_ok = False
            for viol in slice_viols:
                tagged = f"eval_slice_{viol}"
                if tagged not in neutrality_violations:
                    neutrality_violations.append(tagged)

    base_ret = base_sim.loc[eval_mask, "ret"]
    stress_ret = stress_sim.loc[eval_mask, "ret"]
    lag1h_ret = lag1h_sim.loc[eval_mask, "ret"]

    base_metrics = af.series_metrics(base_ret, base_sim)
    stressed_metrics = af.series_metrics(stress_ret, stress_sim)
    lag1h_stressed_metrics = af.series_metrics(lag1h_ret, lag1h_sim)

    top_coin = _top_contributing_coin(
        market,
        weights,
        mode=active_mode,
        stress_bps=stress_bps,
        eval_index=stress_ret.index,
    )
    if top_coin is not None:
        ex_top1_weights = weights.copy()
        ex_top1_weights[top_coin] = 0.0
        ex_top1_sim = _simulate_mode(market, ex_top1_weights, mode=active_mode, one_way_cost_bps=stress_bps)
        ex_top1_ret = ex_top1_sim.loc[eval_mask, "ret"]
        ex_top1_stressed_metrics = af.series_metrics(ex_top1_ret, ex_top1_sim)
    else:
        ex_top1_stressed_metrics = dict(stressed_metrics)

    btc_corr = _compute_btc_corr(market, stress_ret)
    weights_slice = weights.loc[stress_ret.index]

    # Deep robustness telemetry (gross deployment, 10bp cost stress, +2h lag, H1/H2/M1-M3, LOCO, optional OOU).
    deep_metrics: dict[str, Any] = {}
    n_eval = len(stress_ret)
    if n_eval >= 24:
        gross_series = weights_slice.abs().sum(axis=1).to_numpy(dtype=float)
        ret_arr = stress_ret.to_numpy(dtype=float)
        stress10_sim = _simulate_mode(market, weights, mode=active_mode, one_way_cost_bps=max(10.0, stress_bps * 2.0))
        lag2h_sim = _simulate_mode(market, weights.shift(2).fillna(0.0), mode=active_mode, one_way_cost_bps=stress_bps)
        stress10_m = af.series_metrics(stress10_sim.loc[eval_mask, "ret"], stress10_sim)
        lag2h_m = af.series_metrics(lag2h_sim.loc[eval_mask, "ret"], lag2h_sim)

        act_idx = np.flatnonzero(gross_series >= 0.10)
        first_act = int(act_idx[0]) if len(act_idx) else 0
        ret_stab = ret_arr[first_act:] if 0 < first_act <= n_eval // 2 and (n_eval - first_act) >= 72 else ret_arr
        n_stab, b1, b2 = len(ret_stab), len(ret_stab) // 3, (2 * len(ret_stab)) // 3
        h1_sr, h2_sr, m_srs = _series_sharpe(ret_stab[: n_stab // 2]), _series_sharpe(ret_stab[n_stab // 2 :]), [_series_sharpe(ret_stab[:b1]), _series_sharpe(ret_stab[b1:b2]), _series_sharpe(ret_stab[b2:])]
        loco_min_sr, loco_worst = _compute_loco_min_sharpe(
            market, weights, mode=active_mode, stress_bps=stress_bps, eval_index=stress_ret.index
        )
        eq_end = float(np.prod(1.0 + ret_arr)) if len(ret_arr) else 1.0
        stressed_apr = (eq_end ** (8760.0 / max(1, n_eval)) - 1.0) if eq_end > 0.0 else -1.0
        deep_metrics = {
            "mean_gross": round(float(np.mean(gross_series)), 4),
            "active_hours_frac": round(float(np.mean(gross_series >= 0.10)), 4),
            "stressed_apr": round(float(stressed_apr), 4),
            "stress10bp_sharpe": round(float(stress10_m["sharpe"]), 4),
            "lag2h_sharpe": round(float(lag2h_m["sharpe"]), 4),
            "h1_sharpe": round(h1_sr, 4),
            "h2_sharpe": round(h2_sr, 4),
            "m1_sharpe": round(m_srs[0], 4),
            "m2_sharpe": round(m_srs[1], 4),
            "m3_sharpe": round(m_srs[2], 4),
            "positive_months": int(sum(1 for m in m_srs if m > 0.0)),
            "min_month_sharpe": round(float(min(m_srs)), 4),
            "ex_top1_return": round(float(ex_top1_stressed_metrics["total_return"]), 4),
            "live_window_l1_gap": live_window_l1_gap,
            "loco_min_sharpe": loco_min_sr,
            "loco_worst_coin": loco_worst,
        }

    if oou_market is not None and len(oou_market.hours) >= 72:
        try:
            oou_raw_w, _ = _run_strategy_subprocess(source, oou_market, cfg, timeout_seconds=timeout_seconds)
            oou_w = _normalize_weights(
                oou_raw_w,
                oou_market,
                active_mode=active_mode,
                enforce_liquid_mask=enforce_liquid_mask,
            )
            oou_neut_ok, oou_neut_viol = check_neutrality_invariants(oou_w, mode=active_mode, limits=limits)
            oou_stress_sim = _simulate_mode(oou_market, oou_w, mode=active_mode, one_way_cost_bps=stress_bps)
            oou_lag1_sim = _simulate_mode(oou_market, oou_w.shift(1).fillna(0.0), mode=active_mode, one_way_cost_bps=stress_bps)
            oou_stress_m = af.series_metrics(oou_stress_sim["ret"], oou_stress_sim)
            oou_lag1_m = af.series_metrics(oou_lag1_sim["ret"], oou_lag1_sim)
            oou_gross = float(oou_w.abs().sum(axis=1).mean())
            deep_metrics.update({
                "oou_n_coins": len(oou_market.coins),
                "oou_neutrality_ok": oou_neut_ok,
                "oou_neutrality_violations": oou_neut_viol,
                "oou_stressed_sharpe": round(float(oou_stress_m["sharpe"]), 4),
                "oou_lag1h_sharpe": round(float(oou_lag1_m["sharpe"]), 4),
                "oou_mean_gross": round(oou_gross, 4),
                "oou_total_return": round(float(oou_stress_m["total_return"]), 4),
            })
        except Exception as exc:
            deep_metrics.update({
                "oou_n_coins": len(oou_market.coins),
                "oou_neutrality_ok": False,
                "oou_error": f"{type(exc).__name__}: {str(exc)[:180]}",
            })

    gate_reasons: list[str] = []
    if not anti_leakage_ok:
        gate_reasons.append(f"anti_leakage_failed:max_diff={anti_leakage_max_diff:.6g}")
    if not neutrality_ok:
        gate_reasons.extend(neutrality_violations)
    btc_corr_f = _finite_float(btc_corr)
    if btc_corr is None:
        gate_reasons.append("btc_benchmark_unavailable")
    elif btc_corr_f is None:
        gate_reasons.append("non_finite_btc_corr")
    elif abs(btc_corr_f) > limits.max_abs_btc_corr:
        gate_reasons.append(f"btc_corr_exceeded:{btc_corr_f:+.4f}")

    st_sr = _finite_float(stressed_metrics.get("sharpe"))
    l1_sr = _finite_float(lag1h_stressed_metrics.get("sharpe"))
    if deep_gates is None:
        _check_min_finite(
            st_sr,
            0.0,
            metric_name="stressed_sharpe",
            fail_reason=f"stressed_sharpe_non_positive:{(st_sr or 0.0):.4f}",
            reasons=gate_reasons,
            strict_gt=True,
        )
        _check_min_finite(
            l1_sr,
            0.0,
            metric_name="lag1h_stressed_sharpe",
            fail_reason=f"lag1h_stressed_sharpe_non_positive:{(l1_sr or 0.0):.4f}",
            reasons=gate_reasons,
            strict_gt=True,
        )
    else:
        _check_min_finite(
            st_sr,
            deep_gates.min_stressed_sharpe,
            metric_name="stressed_sharpe",
            fail_reason=f"stressed_sharpe_low:{(st_sr or 0.0):.3f}<{deep_gates.min_stressed_sharpe}",
            reasons=gate_reasons,
        )
        _check_min_finite(
            l1_sr,
            deep_gates.min_lag1h_sharpe,
            metric_name="lag1h_sharpe",
            fail_reason=f"lag1h_sharpe_low:{(l1_sr or 0.0):.3f}<{deep_gates.min_lag1h_sharpe}",
            reasons=gate_reasons,
        )
        if deep_metrics and n_eval >= 360:
            _check_min_finite(
                deep_metrics.get("mean_gross"),
                deep_gates.min_mean_gross,
                metric_name="mean_gross",
                fail_reason=f"mean_gross_low:{deep_metrics['mean_gross']:.3f}<{deep_gates.min_mean_gross}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("active_hours_frac"),
                deep_gates.min_active_hours_frac,
                metric_name="active_hours_frac",
                fail_reason=f"active_hours_low:{deep_metrics['active_hours_frac']:.2f}<{deep_gates.min_active_hours_frac}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("stressed_apr"),
                deep_gates.min_stressed_apr,
                metric_name="stressed_apr",
                fail_reason=f"stressed_apr_low:{deep_metrics['stressed_apr']:.3f}<{deep_gates.min_stressed_apr}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("stress10bp_sharpe"),
                deep_gates.min_stress10bp_sharpe,
                metric_name="stress10bp_sharpe",
                fail_reason=f"stress10bp_sharpe_low:{deep_metrics['stress10bp_sharpe']:.3f}<{deep_gates.min_stress10bp_sharpe}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("lag2h_sharpe"),
                deep_gates.min_lag2h_sharpe,
                metric_name="lag2h_sharpe",
                fail_reason=f"lag2h_sharpe_low:{deep_metrics['lag2h_sharpe']:.3f}<{deep_gates.min_lag2h_sharpe}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("h1_sharpe"),
                deep_gates.min_h1_sharpe,
                metric_name="h1_sharpe",
                fail_reason=f"h1_sharpe_low:{deep_metrics['h1_sharpe']:.3f}<{deep_gates.min_h1_sharpe}",
                reasons=gate_reasons,
            )
            _check_min_finite(
                deep_metrics.get("h2_sharpe"),
                deep_gates.min_h2_sharpe,
                metric_name="h2_sharpe",
                fail_reason=f"h2_sharpe_low:{deep_metrics['h2_sharpe']:.3f}<{deep_gates.min_h2_sharpe}",
                reasons=gate_reasons,
            )
            min_month_sr = _finite_float(deep_metrics.get("min_month_sharpe"))
            if (
                min_month_sr is None
                or deep_metrics["positive_months"] < deep_gates.min_positive_months
                or min_month_sr < deep_gates.min_month_sharpe
            ):
                gate_reasons.append(
                    f"monthly_stability_failed:pos={deep_metrics['positive_months']}/3,min={deep_metrics['min_month_sharpe']:.2f}"
                )
            _check_min_finite(
                deep_metrics.get("ex_top1_return"),
                deep_gates.min_ex_top1_return,
                metric_name="ex_top1_return",
                fail_reason=f"ex_top1_return_non_positive:{deep_metrics['ex_top1_return']:.4f}",
                reasons=gate_reasons,
                strict_gt=True,
            )
            _check_min_finite(
                deep_metrics.get("loco_min_sharpe"),
                deep_gates.min_loco_sharpe,
                metric_name="loco_min_sharpe",
                fail_reason=f"loco_min_sharpe_low:{deep_metrics['loco_min_sharpe']:.3f}<{deep_gates.min_loco_sharpe}({deep_metrics['loco_worst_coin']})",
                reasons=gate_reasons,
            )
        if oou_market is not None and len(oou_market.hours) >= 72:
            if deep_metrics.get("oou_error"):
                gate_reasons.append(f"oou_error:{deep_metrics['oou_error']}")
            else:
                if not deep_metrics.get("oou_neutrality_ok"):
                    gate_reasons.append("oou_neutrality_failed")
                _check_min_finite(
                    deep_metrics.get("oou_mean_gross"),
                    deep_gates.min_oou_mean_gross,
                    metric_name="oou_mean_gross",
                    fail_reason=f"oou_mean_gross_low:{deep_metrics.get('oou_mean_gross', 0.0):.3f}<{deep_gates.min_oou_mean_gross}",
                    reasons=gate_reasons,
                )
                _check_min_finite(
                    deep_metrics.get("oou_stressed_sharpe"),
                    deep_gates.min_oou_stressed_sharpe,
                    metric_name="oou_stressed_sharpe",
                    fail_reason=f"oou_stressed_sharpe_low:{deep_metrics.get('oou_stressed_sharpe', 0.0):.3f}<{deep_gates.min_oou_stressed_sharpe}",
                    reasons=gate_reasons,
                )
                _check_min_finite(
                    deep_metrics.get("oou_lag1h_sharpe"),
                    deep_gates.min_oou_lag1h_sharpe,
                    metric_name="oou_lag1h_sharpe",
                    fail_reason=f"oou_lag1h_sharpe_low:{deep_metrics.get('oou_lag1h_sharpe', 0.0):.3f}<{deep_gates.min_oou_lag1h_sharpe}",
                    reasons=gate_reasons,
                )

    report = StrategyEvalReport(
        code_sha256=code_sha256,
        mode=active_mode,
        anti_leakage_ok=anti_leakage_ok,
        anti_leakage_max_diff=anti_leakage_max_diff,
        neutrality_ok=neutrality_ok,
        neutrality_violations=neutrality_violations,
        base_metrics=base_metrics,
        stressed_metrics=stressed_metrics,
        lag1h_stressed_metrics=lag1h_stressed_metrics,
        ex_top1_stressed_metrics=ex_top1_stressed_metrics,
        btc_corr=btc_corr,
        eval_start_ms=start_ms,
        eval_end_ms=end_ms,
        passed_dev_gates=len(gate_reasons) == 0,
        gate_reasons=gate_reasons,
        deep_metrics=deep_metrics,
    )
    return report, stress_ret, weights_slice


def evaluate_strategy_with_returns(
    source: str,
    market: af.WideMarket,
    *,
    config: dict[str, Any] | None = None,
    mode: str | None = None,
    costs: SandboxCosts = SandboxCosts(),
    limits: NeutralityLimits = NeutralityLimits(),
    truncation_hours: int = 168,
    eval_start_ms: int | None = None,
    eval_end_ms: int | None = None,
    enforce_liquid_mask: bool = False,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> tuple[StrategyEvalReport, pd.Series]:
    """Evaluate a strategy source on ``market`` and return ``(StrategyEvalReport, stressed_returns_slice)``."""
    report, stress_ret, _ = evaluate_strategy_full(
        source,
        market,
        config=config,
        mode=mode,
        costs=costs,
        limits=limits,
        truncation_hours=truncation_hours,
        eval_start_ms=eval_start_ms,
        eval_end_ms=eval_end_ms,
        enforce_liquid_mask=enforce_liquid_mask,
        timeout_seconds=timeout_seconds,
    )
    return report, stress_ret


def evaluate_strategy_source(
    source: str,
    market: af.WideMarket,
    *,
    config: dict[str, Any] | None = None,
    mode: str | None = None,
    costs: SandboxCosts = SandboxCosts(),
    limits: NeutralityLimits = NeutralityLimits(),
    truncation_hours: int = 168,
    eval_start_ms: int | None = None,
    eval_end_ms: int | None = None,
    enforce_liquid_mask: bool = False,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> StrategyEvalReport:
    """Evaluate a strategy source on ``market`` and return a serializable ``StrategyEvalReport``."""
    report, _ = evaluate_strategy_with_returns(
        source,
        market,
        config=config,
        mode=mode,
        costs=costs,
        limits=limits,
        truncation_hours=truncation_hours,
        eval_start_ms=eval_start_ms,
        eval_end_ms=eval_end_ms,
        enforce_liquid_mask=enforce_liquid_mask,
        timeout_seconds=timeout_seconds,
    )
    return report


def judge_forward_hold(
    report: StrategyEvalReport,
    *,
    stressed_returns: pd.Series | None = None,
    existing_returns: pd.DataFrame | None = None,
    provenance: ForwardProvenance | dict[str, Any] | None = None,
    thresholds: ForwardVerdictThresholds = ForwardVerdictThresholds(),
) -> ForwardVerdict:
    """Issue fail-closed ``accepted`` or ``rejected`` verdict on a 7-day future-hold evaluation."""
    reasons: list[str] = []

    raw_hours = _finite_float(report.stressed_metrics.get("hours", 0))
    hours = int(raw_hours) if raw_hours is not None else -1
    stressed_sharpe = _finite_float(report.stressed_metrics.get("sharpe"))
    stressed_ret = _finite_float(report.stressed_metrics.get("total_return"))
    max_dd = _finite_float(report.stressed_metrics.get("max_drawdown"))
    ex_top1_ret = _finite_float(report.ex_top1_stressed_metrics.get("total_return"))
    btc_corr_val = _finite_float(report.btc_corr) if report.btc_corr is not None else None

    if not report.anti_leakage_ok:
        reasons.append("forward_anti_leakage_failed")
    if not report.neutrality_ok:
        reasons.append("forward_neutrality_failed")
    if raw_hours is None:
        reasons.append("forward_non_finite_hours")
    elif hours < thresholds.min_forward_hours:
        reasons.append("forward_too_short")

    if stressed_sharpe is None or stressed_ret is None:
        reasons.append("forward_non_finite_stressed")
    elif stressed_ret < thresholds.min_stressed_total_return or stressed_sharpe < thresholds.min_stressed_sharpe:
        reasons.append("forward_negative_stressed")

    if max_dd is None:
        reasons.append("forward_non_finite_drawdown")
    elif max_dd < thresholds.max_drawdown:
        reasons.append("forward_dd_breach")

    if report.btc_corr is None:
        reasons.append("forward_btc_benchmark_unavailable")
    elif btc_corr_val is None:
        reasons.append("forward_non_finite_btc_corr")
    elif abs(btc_corr_val) > thresholds.max_abs_btc_corr:
        reasons.append("forward_beta_drift")

    if ex_top1_ret is None:
        reasons.append("forward_non_finite_ex_top1")
    elif ex_top1_ret < thresholds.min_ex_top1_return:
        reasons.append("forward_single_coin_luck")

    # Provenance verification (code hash, data hash, config hash, freeze timestamp <= eval_start_ms)
    provenance_verified = False
    if provenance is None:
        if thresholds.require_provenance:
            reasons.append("forward_provenance_missing")
    else:
        prov_dict = provenance.to_dict() if isinstance(provenance, ForwardProvenance) else dict(provenance)
        prov_code = str(prov_dict.get("code_sha256") or "").strip().lower()
        prov_data = str(prov_dict.get("data_sha256") or "").strip().lower()
        prov_cfg = str(prov_dict.get("config_sha256") or "").strip().lower()
        sub_ms_f = _finite_float(prov_dict.get("submitted_at_ms"))
        sub_ms = int(sub_ms_f) if sub_ms_f is not None else 0
        prov_ok = True
        if not _is_valid_sha_token(prov_code) or prov_code != str(report.code_sha256 or "").strip().lower():
            reasons.append("forward_provenance_code_mismatch")
            prov_ok = False
        if not _is_valid_sha_token(prov_data):
            reasons.append("forward_provenance_missing_data_sha")
            prov_ok = False
        if not _is_valid_sha_token(prov_cfg):
            reasons.append("forward_provenance_missing_config_sha")
            prov_ok = False
        if (
            sub_ms <= 0
            or report.eval_start_ms <= 0
            or report.eval_end_ms <= report.eval_start_ms
            or sub_ms > report.eval_start_ms
        ):
            reasons.append("forward_provenance_invalid_window")
            prov_ok = False
        provenance_verified = prov_ok

    # Portfolio correlation check (strictly fail-closed when required or when existing_returns is supplied)
    portfolio_corr_measured = False
    max_port_corr: float | None = None
    if stressed_returns is not None:
        raw_s_arr = stressed_returns.to_numpy(dtype=float, copy=False)
        if raw_s_arr.size > 0 and not np.all(np.isfinite(raw_s_arr)):
            reasons.append("forward_non_finite_stressed_returns")
    if stressed_returns is not None and existing_returns is not None and not existing_returns.empty:
        aligned_s = stressed_returns.replace([np.inf, -np.inf], np.nan).dropna()
        if len(aligned_s) >= 3 and float(aligned_s.std(ddof=1)) > 1e-12:
            corrs: list[float] = []
            for col in existing_returns.columns:
                peer = existing_returns[col].reindex(aligned_s.index).replace([np.inf, -np.inf], np.nan).dropna()
                common = aligned_s.reindex(peer.index).dropna()
                if len(common) >= 3 and float(peer.loc[common.index].std(ddof=1)) > 1e-12:
                    c = float(common.corr(peer.loc[common.index]))
                    if math.isfinite(c):
                        corrs.append(abs(c))
            if corrs:
                max_port_corr = max(corrs)
                portfolio_corr_measured = True
                if max_port_corr > thresholds.max_portfolio_corr:
                    reasons.append("forward_high_portfolio_corr")

    if not portfolio_corr_measured and (thresholds.require_portfolio_corr or existing_returns is not None):
        reasons.append("forward_portfolio_corr_unmeasured")

    passed = len(reasons) == 0
    return ForwardVerdict(
        passed=passed,
        status="accepted" if passed else "rejected",
        reasons=reasons,
        metrics={
            "hours": hours,
            "stressed_sharpe": stressed_sharpe,
            "stressed_total_return": stressed_ret,
            "max_drawdown": max_dd,
            "btc_corr": btc_corr_val,
            "ex_top1_total_return": ex_top1_ret,
            "max_portfolio_corr": max_port_corr,
            "portfolio_corr_measured": portfolio_corr_measured,
            "provenance_verified": provenance_verified,
        },
    )
