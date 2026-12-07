"""Isolated market-neutral strategy contract, anti-leakage sandbox, and 7-day forward judge.

Research only; no orders placed and zero external monorepo dependencies.
"""

from __future__ import annotations

import ast
import builtins as _py_builtins
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from typing import Any, Callable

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

FORBIDDEN_DUNDERS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__import__",
    }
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

_SUBPROCESS_BOOTSTRAP = """
import json
import pickle
import sys
from pathlib import Path

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass

src_root, in_pkl, src_py, cfg_json, out_pkl = sys.argv[1:6]
if src_root not in sys.path:
    sys.path.insert(0, src_root)

from hl_quant import strategy_sandbox as ss

market = pickle.loads(Path(in_pkl).read_bytes())
source = Path(src_py).read_text(encoding="utf-8")
config = json.loads(cfg_json)
fn, mode = ss.load_strategy_callable(source)
weights = fn(ss.WideMarketView(market), config)
Path(out_pkl).write_bytes(pickle.dumps({"mode": mode, "weights": weights}))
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
class ForwardVerdictThresholds:
    min_forward_hours: int = 144
    min_stressed_sharpe: float = 0.5
    min_stressed_total_return: float = 0.0
    max_drawdown: float = -0.05
    max_abs_btc_corr: float = 0.20
    min_ex_top1_return: float = -0.01
    max_portfolio_corr: float = 0.50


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
        self._hl_rate_h = market.hl_rate_h.shift(1)
        self._hl_notional = market.hl_notional.shift(1)
        self._bybit_close = market.bybit_close.shift(1)
        self._bybit_rate_h = market.bybit_rate_h.shift(1)
        self._bybit_notional = market.bybit_notional.shift(1)
        self._binance_close = market.binance_close.shift(1)
        self._binance_rate_h = market.binance_rate_h.shift(1)
        self._binance_notional = market.binance_notional.shift(1)
        self._okx_close = market.okx_close.shift(1)
        self._okx_rate_h = market.okx_rate_h.shift(1)
        self._okx_notional = market.okx_notional.shift(1)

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
    def hl_rate_h(self) -> pd.DataFrame:
        return self._hl_rate_h.copy()

    @property
    def hl_notional(self) -> pd.DataFrame:
        return self._hl_notional.copy()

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


def slice_market(market: af.WideMarket, end_idx: int) -> af.WideMarket:
    """Return a prefix slice ``[:end_idx]`` of ``WideMarket`` for anti-leakage truncation tests."""
    if end_idx <= 0 or end_idx > len(market.hours):
        raise ValueError(f"end_idx={end_idx} out of range for market with {len(market.hours)} hours")
    sl = slice(0, end_idx)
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
    )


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
            if node.id in FORBIDDEN_BUILTINS:
                raise StrategySandboxError(f"forbidden builtin reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                raise StrategySandboxError(f"forbidden attribute access: {node.attr}")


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


def load_strategy_callable(source: str) -> tuple[Callable[[WideMarketView, dict[str, Any]], pd.DataFrame], str]:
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


def _run_strategy_subprocess(
    source: str,
    market: af.WideMarket,
    config: dict[str, Any],
    *,
    timeout_seconds: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> tuple[pd.DataFrame, str]:
    """Execute untrusted strategy code in an isolated child Python process."""
    validate_strategy_source(source)
    src_root = str(Path(__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="hl_sandbox_") as tmp:
        tmp_dir = Path(tmp)
        in_pkl = tmp_dir / "market.pkl"
        src_py = tmp_dir / "strategy.py"
        out_pkl = tmp_dir / "output.pkl"
        in_pkl.write_bytes(pickle.dumps(market))
        src_py.write_text(source, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _SUBPROCESS_BOOTSTRAP,
                    src_root,
                    str(in_pkl),
                    str(src_py),
                    json.dumps(config),
                    str(out_pkl),
                ],
                env={"PATH": "", "PYTHONNOUSERSITE": "1"},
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

        result = pickle.loads(out_pkl.read_bytes())
        return result["weights"], result["mode"]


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

    w_full = weights.reindex(index=market.hours, columns=market.coins).fillna(0.0).to_numpy(dtype=float, copy=True)
    if len(w_full) == 0:
        return None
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

    net_pnl = (gross_pnl + cost_pnl).sum(axis=0)
    best_idx = int(np.argmax(net_pnl))
    if float(net_pnl[best_idx]) <= 0.0:
        return None
    return market.coins[best_idx]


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

    gate_reasons: list[str] = []
    if not anti_leakage_ok:
        gate_reasons.append(f"anti_leakage_failed:max_diff={anti_leakage_max_diff:.6g}")
    if not neutrality_ok:
        gate_reasons.extend(neutrality_violations)
    if btc_corr is None:
        gate_reasons.append("btc_benchmark_unavailable")
    elif abs(btc_corr) > limits.max_abs_btc_corr:
        gate_reasons.append(f"btc_corr_exceeded:{btc_corr:+.4f}")
    if stressed_metrics["sharpe"] <= 0.0:
        gate_reasons.append(f"stressed_sharpe_non_positive:{stressed_metrics['sharpe']:.4f}")
    if lag1h_stressed_metrics["sharpe"] <= 0.0:
        gate_reasons.append(f"lag1h_stressed_sharpe_non_positive:{lag1h_stressed_metrics['sharpe']:.4f}")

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
    )
    weights_slice = weights.loc[stress_ret.index]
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
    thresholds: ForwardVerdictThresholds = ForwardVerdictThresholds(),
) -> ForwardVerdict:
    """Issue final ``accepted`` (``+``) or ``rejected`` (``-``) verdict on a 7-day future-hold evaluation."""
    reasons: list[str] = []
    hours = int(report.stressed_metrics.get("hours", 0))
    stressed_sharpe = float(report.stressed_metrics.get("sharpe", 0.0))
    stressed_ret = float(report.stressed_metrics.get("total_return", 0.0))
    max_dd = float(report.stressed_metrics.get("max_drawdown", 0.0))
    ex_top1_ret = float(report.ex_top1_stressed_metrics.get("total_return", 0.0))

    if not report.anti_leakage_ok:
        reasons.append("forward_anti_leakage_failed")
    if not report.neutrality_ok:
        reasons.append("forward_neutrality_failed")
    if hours < thresholds.min_forward_hours:
        reasons.append("forward_too_short")
    if stressed_ret < thresholds.min_stressed_total_return or stressed_sharpe < thresholds.min_stressed_sharpe:
        reasons.append("forward_negative_stressed")
    if max_dd < thresholds.max_drawdown:
        reasons.append("forward_dd_breach")
    if report.btc_corr is None:
        reasons.append("forward_btc_benchmark_unavailable")
    elif abs(float(report.btc_corr)) > thresholds.max_abs_btc_corr:
        reasons.append("forward_beta_drift")
    if ex_top1_ret < thresholds.min_ex_top1_return:
        reasons.append("forward_single_coin_luck")

    max_port_corr = 0.0
    if stressed_returns is not None and existing_returns is not None and not existing_returns.empty:
        aligned_s = stressed_returns.dropna()
        if len(aligned_s) >= 3 and float(aligned_s.std(ddof=1)) > 1e-12:
            corrs: list[float] = []
            for col in existing_returns.columns:
                peer = existing_returns[col].reindex(aligned_s.index).dropna()
                common = aligned_s.reindex(peer.index).dropna()
                if len(common) >= 3 and float(peer.loc[common.index].std(ddof=1)) > 1e-12:
                    c = float(common.corr(peer.loc[common.index]))
                    if math.isfinite(c):
                        corrs.append(abs(c))
            if corrs:
                max_port_corr = max(corrs)
                if max_port_corr > thresholds.max_portfolio_corr:
                    reasons.append("forward_high_portfolio_corr")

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
            "btc_corr": float(report.btc_corr) if report.btc_corr is not None else None,
            "ex_top1_total_return": ex_top1_ret,
            "max_portfolio_corr": max_port_corr,
        },
    )
