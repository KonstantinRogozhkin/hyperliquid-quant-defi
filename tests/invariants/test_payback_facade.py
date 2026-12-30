"""``hl_quant.hl_payback`` keeps every name it had before the split, and the parts keep their layers.

The report is ``hl_quant.analytics.payback``, which must stay free of the packages that import ``analytics``
(Autopilot, diagnostics, the books) and of the root modules: it gets their data through ``PaybackReaders``. The reserve
helpers of the paper books moved to ``autopilot.reserve_yield``, ``portfolio.reserve_sweep`` and
``portfolio.carry_forecast``.
"""

from __future__ import annotations

import ast
from dataclasses import fields
import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_payback as facade
from hl_quant.analytics.payback.model import PaybackReaders
from hl_quant.autopilot import reserve_yield
from hl_quant.common.num import as_float, lenient_float
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.portfolio.reserve_sweep import idle_cash_reserve_accrual

PKG = "hl_quant.analytics.payback"
PKG_DIR = Path(__file__).resolve().parents[2] / "src" / "hl_quant" / "analytics" / "payback"

# Module-level names of ``hl_payback`` before the split -> where each one lives now.
_MOVED: dict[str, tuple[str, ...]] = {
    f"{PKG}.rows": (
        "EXPERIMENTAL_STRATEGY_IDS",
        "SANDBOX_PAPER_STRATEGY_IDS",
        "_deal_payback_pct",
        "_extract_positions_list",
        "_finalize_strategy_row",
        "_fmt_cap_tag",
        "_fmt_signed_usd",
        "_live_hours_held",
        "estimate_concave_impact_bps",
        "format_spot_leg_label",
    ),
    f"{PKG}.history": (
        "_build_forecast_fan",
        "_build_testnet_usd_history",
        "_build_usd_history_from_ticks",
        "_testnet_open_lot_stats",
        "_ticks_max_drawdown_pct",
    ),
    f"{PKG}.closed_deals": ("_build_closed_deals_analytics",),
    f"{PKG}.go_live_gate": ("_build_go_live_gate",),
    f"{PKG}.digest": ("format_payback_telegram_digest",),
    f"{PKG}.payload": ("_build_boros_locks",),
    "hl_quant.autopilot.reserve_yield": (
        "_CROSS_CHAIN_TIER0_POOL_KEYS",
        "_HYPEREVM_TIER0_POOL_KEYS",
        "accrue_idle_cash_reserve_yield",
        "compute_tier0_lending_apr_from_snapshots",
        "reserve_yield_blocked",
        "resolve_live_reserve_benchmark_apr",
    ),
    "hl_quant.portfolio.reserve_sweep": ("apply_idle_cash_reserve_sweep_to_state",),
    "hl_quant.portfolio.carry_forecast": ("compute_carry_net_roe_apr",),
    "hl_quant.hl_funding_survival": (
        "CarryLifetimeEV",
        "FundingSurvivalResult",
        "compute_expected_lifetime_carry_ev",
        "estimate_funding_survival_curve",
    ),
}


def test_facade_reexports_every_old_name() -> None:
    for module, names in _MOVED.items():
        owner = importlib.import_module(module)
        for name in names:
            assert getattr(facade, name) is getattr(owner, name), f"hl_payback.{name} is not {module}.{name}"
    assert callable(facade.build_payback_payload) and callable(facade.evaluate_carry_survival_ev)


def _imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: use absolute imports"
            out.add(node.module or "")
    return out


def test_report_package_imports_only_the_layers_below_it() -> None:
    allowed = ("hl_quant.analytics.", "hl_quant.common.", "hl_quant.domain.", "hl_quant.portfolio.")
    files = sorted(PKG_DIR.glob("*.py"))
    assert len(files) > 10
    for path in files:
        above = sorted(m for m in _imports(path) if m.startswith("hl_quant") and not f"{m}.".startswith(allowed))
        assert not above, f"{path.name} imports {above}: pass the data in through PaybackReaders instead"


def test_accrual_math_reads_no_files() -> None:
    path = Path(importlib.import_module("hl_quant.portfolio.reserve_sweep").__file__ or "")
    assert {m for m in _imports(path) if m != "__future__"} == {"typing", "hl_quant.common.num"}


def test_sandbox_books_are_the_four_the_gate_was_written_for() -> None:
    """Derived from the registry: a new ``event`` or ``fixed_rate`` book joins the sandbox and must be reviewed here."""
    assert facade.SANDBOX_PAPER_STRATEGY_IDS == frozenset(
        {"boros_paper", "micro_alpha_paper", "metamodel_paper", "promoted_alpha_pool_paper"}
    )
    assert STRATEGY_REGISTRY.find("boros_paper") is not None


def test_readers_are_called_only_where_the_report_needs_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _spy(name: str, real: Any) -> Any:
        def reader(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return real(*args, **kwargs)

        return reader

    class Recording(PaybackReaders):
        def __init__(self, **readers: Any) -> None:
            super().__init__(**{name: _spy(name, real) for name, real in readers.items()})

    monkeypatch.setattr(facade, "PaybackReaders", Recording)
    facade.build_payback_payload(tmp_path, overview={})
    assert set(calls) == {"normalize_fund_state", "tier0_apr_pct"}
    assert {f.name for f in fields(PaybackReaders)} > set(calls)


def test_accrue_resolves_the_rate_and_leaves_the_math_to_the_pure_function(tmp_path: Path) -> None:
    snapshot = tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json"
    snapshot.parent.mkdir()
    snapshot.write_text(json.dumps({"inputs": {"felix_usdc_apy_pct": 9.0, "felix_usdc_tvl_usd": 5e6}}), encoding="utf-8")
    state = {"last_idle_accrual_ms": 1_000_000, "swept_treasury_usd": 40_000.0}
    book: dict[str, Any] = {"now_ms": 1_000_000 + 6 * 3_600_000, "locked_capital_usd": 5_000.0, "equity_usd": 50_000.0}
    live = reserve_yield.accrue_idle_cash_reserve_yield(state, data_root=tmp_path, **book)
    assert live == idle_cash_reserve_accrual(state, reserve_apr_pct=9.0, **book)
    assert live["tick_reserve_yield_usd"] == pytest.approx(40_000.0 * 0.09 * 6 / 8_760, abs=1e-6)
    assert reserve_yield.accrue_idle_cash_reserve_yield(state, data_root=tmp_path, enabled=False, **book)["reserve_apr_pct"] == 0.0


def test_lenient_float_differs_from_as_float_only_on_huge_integers_and_numpy_bools() -> None:
    np = pytest.importorskip("numpy")
    for value in (None, True, "x", "1.5", " 2 ", float("nan"), float("inf"), 3, 2.5, [], {}):
        assert lenient_float(value, 7.0) == as_float(value, 7.0)
    assert lenient_float(10**400, 7.0) == 7.0
    with pytest.raises(OverflowError):
        as_float(10**400)
    assert lenient_float(np.bool_(True), 7.0) == 1.0 and as_float(np.bool_(True), 7.0) == 7.0
