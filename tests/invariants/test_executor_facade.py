"""``hl_quant.hl_testnet_executor`` keeps re-exporting, and forwarding patches to, the code that moved out of it."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from hl_quant import hl_testnet_executor as facade
from hl_quant.execution import contracts, mm_session
from hl_quant.risk import violations

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "src" / "hl_quant" / "execution"


def _modules() -> dict[Path, ModuleType]:
    """Modules that hold code of the former monolith."""
    paths = [PKG_DIR / "adapters" / "dry_run.py", PKG_DIR / "adapters" / "hl_testnet_sdk.py", *sorted((PKG_DIR / "testnet").rglob("*.py"))]
    out: dict[Path, ModuleType] = {}
    for path in paths:
        if path.stem not in ("__init__", "parse"):
            out[path] = importlib.import_module("hl_quant." + ".".join(path.relative_to(PKG_DIR.parent).with_suffix("").parts))
    return out


def _definitions(path: Path) -> list[str]:
    out: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.append(node.name)
        elif isinstance(node, ast.Assign):
            out.extend(t.id for t in node.targets if isinstance(t, ast.Name))
    return [n for n in out if n != "_logger"]


def test_shared_contracts_are_the_same_objects() -> None:
    names = [*_definitions(PKG_DIR / "contracts.py"), "AccountSnapshot", "AssetSpec", "PlannedOrder", "round_hl_price", "round_hl_size"]
    for name in [*names, "extract_hl_order_statuses", "safe_int"]:
        assert getattr(facade, name) is getattr(contracts, name), name
    assert facade.RiskLimits is violations.RiskLimits


# Every top-level definition of the module before the split.
FORMER_NAMES = """
    TESTNET_API_URL TESTNET_INFO_URL SubAccountRegistry ExchangeAdapter _post_testnet_info fetch_testnet_meta
    _top_n_depth_usd _level_px strip_own_orders_from_l2_levels fetch_testnet_book_tops_and_depth
    fetch_testnet_book_tops two_sided_bbo fetch_testnet_bbo fetch_testnet_account PAIR_STATUS_PENDING
    PAIR_STATUS_PARTIAL_UNHEDGED PAIR_STATUS_HEDGED PAIR_STATUS_TTL_EXPIRED_UNWIND PAIR_STATUS_CLOSED
    VALID_PAIR_STATUSES PAIR_ACTION_HOLD PAIR_ACTION_CHASE_SECOND_LEG PAIR_ACTION_TTL_UNWIND_FIRST_LEG
    DEFAULT_PAIR_UNHEDGED_TTL_S DEFAULT_PAIR_MAX_RESIDUAL_USD canonical_pair_id _extract_mid_from_bbo_or_px
    _normalize_trade_side_sign PairExecutionState PairExecutionController compute_execution_shortfall_breakdown
    audit_paired_universe_parity fetch_testnet_funding_apr load_mm_calibration_kappa _emit_sliced_alo_leg
    _passive_alo_limit_px plan_rebalance_orders ORPHAN_MIN_CLOSE_USD plan_orphan_unwind_orders
    orphan_residual_notional_usd load_logged_order_coins load_logged_order_oids leverage_update_ok
    _entry_leverage_set DryRunAdapter HyperliquidTestnetSDKAdapter load_high_water_mark _atomic_write_json
    hwm_file_lock save_high_water_mark load_hwm_net_flow load_hwm_last_equity hwm_persist_allowed
    flow_adjusted_high_water_mark _is_drawdown_flatten_record reanchor_hwm_after_flatten _load_coin_sl_cooldowns
    _save_coin_sl_cooldowns _ioc_filled_sz _execute_two_leg_sequential detect_coin_stop_loss_and_cooldowns
    execute_rebalance_cycle stat_arb_state_to_pair_weights stat_arb_state_to_target_weights
    spot_perp_state_to_target_weights xs_funding_shock_state_to_target_weights
    xs_funding_vr_state_to_target_weights DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE _XS_CORE_COMPONENT_TOKENS
    XS_COMPOSITE_SIGNAL_SOURCES _is_xs_composite_source micro_alpha_state_to_target_weights
    xs_composite_core_to_target_weights resolve_effective_signal_source resolve_executor_target_weights
    reconcile_unhedged_leg_imbalance
""".split()


def test_every_former_name_is_still_available() -> None:
    missing = [name for name in FORMER_NAMES if not hasattr(facade, name)]
    assert not missing, f"hl_testnet_executor lost {missing}"


def test_facade_exposes_the_object_the_new_module_defines() -> None:
    owners: dict[str, ModuleType] = {}
    for path, mod in _modules().items():
        for name in _definitions(path):
            assert name not in owners, f"{name} is defined in {owners[name].__name__} and {mod.__name__}"
            owners[name] = mod
    moved = [name for name in FORMER_NAMES if name in owners]
    for name in moved:
        assert getattr(facade, name) is getattr(owners[name], name), f"facade {name} is not {owners[name].__name__}.{name}"
    assert {"execute_rebalance_cycle", "reconcile_unhedged_leg_imbalance", "_execute_two_leg_sequential", "fetch_testnet_account"} <= set(moved)


def test_every_implementation_module_receives_patches() -> None:
    assert set(facade._IMPLEMENTATION_MODULES) == set(_modules().values())


def test_patch_on_the_facade_reaches_the_code_and_is_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.execution.testnet import info, planner

    original = facade.is_funding_settlement_blackout
    with patch.object(facade, "is_funding_settlement_blackout", return_value=True) as stub:
        assert planner.is_funding_settlement_blackout is stub
        assert violations.is_funding_settlement_blackout is original  # only the executor's own code is rebound
    assert facade.is_funding_settlement_blackout is planner.is_funding_settlement_blackout is original

    reader = facade.fetch_testnet_book_tops
    with monkeypatch.context() as mp:
        mp.setattr("hl_quant.hl_testnet_executor.fetch_testnet_book_tops", lambda *_a, **_k: {"BTC": (1.0, 2.0, 3)})
        assert facade.fetch_testnet_bbo(None, ["BTC"]) == {"BTC": (1.0, 2.0, 3)}  # type: ignore[arg-type]
        assert mm_session.fetch_testnet_book_tops is reader  # another module keeps its own binding, as before
    assert info.fetch_testnet_book_tops is facade.fetch_testnet_book_tops is reader
