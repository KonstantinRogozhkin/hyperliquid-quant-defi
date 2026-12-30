"""State of one rebalance cycle."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.execution.testnet.pairs import PairExecutionController
from hl_quant.portfolio.neutrality import Neutrality
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, BookTop, PlannedOrder, RiskLimits


@dataclass(slots=True)
class RebalanceCycle:
    """State handed between the phases of one rebalance cycle (formerly locals of ``execute_rebalance_cycle``).

    The arguments of the call come first, then what the entry point derives from them. Every later field belongs
    to the phase that sets it; until then it holds an empty default.
    """

    # ---- arguments
    account: AccountSnapshot
    target_weights: dict[str, float]
    meta: dict[str, AssetSpec]
    bbo: dict[str, tuple[float, float, int]]  # ``split_unquoted_positions`` drops stale exit quotes from it
    adapter: ExchangeAdapter
    limits: RiskLimits
    audit_log_path: Path | None
    data_root: Path | None
    now_ms: int | None
    funding_apr_by_coin: dict[str, float] | None
    cancel_unmanaged_orders: bool
    skipped_unquoted_coins: list[str] | None
    book_tops: dict[str, BookTop] | None
    reference_px: dict[str, float] | None
    orphan_target_weights: dict[str, float] | None
    oracle_equity_usd: float | None
    capital_base_usd: float | None
    capital_floor_base_usd: float | None
    book_depth_usd: dict[str, BookDepthUSD] | None
    sleeve_id: str | None
    subaccount_address: str | None
    blocked_entry_coins: set[str] | None
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None
    asset_ctxs: dict[str, Any] | None
    pair_groups: Sequence[dict[str, float]] | None
    paper_universe: Iterable[str] | None
    fetch_account_fn: Callable[[], AccountSnapshot] | None
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None
    two_leg_poll_interval_s: float
    sleep_fn: Callable[[float], None]
    monotonic_fn: Callable[[], float]
    watchdog_reduce_only: bool
    pair_controller: PairExecutionController | None
    pair_controller_state_path: Path | None
    xs_constraints: Neutrality | None

    # ---- derived by the entry point
    cycle_mode: str
    ts_now: int
    eff_data_root: Path | None
    eff_sl_cd_path: Path | None
    eff_dd_eq: float
    hwm: float
    foreign_oids: set[int]
    foreign: set[str]

    # ---- targets.resolve_targets
    eff_target_weights: dict[str, float] = field(default_factory=dict)
    coin_stop_loss_triggered: list[str] = field(default_factory=list)
    coin_sl_cooldown_coins: list[str] = field(default_factory=list)
    sl_active_coins: set[str] = field(default_factory=set)
    sl_pair_adjustments: dict[str, float] = field(default_factory=dict)
    universe_mismatch_coins: list[str] = field(default_factory=list)
    paper_universe_list: list[str] = field(default_factory=list)
    paper_dropped_coins: list[str] = field(default_factory=list)
    # ---- targets.split_unquoted_positions
    skipped_unquoted: list[str] = field(default_factory=list)
    orphan_positions: dict[str, float] = field(default_factory=dict)

    # ---- gates.assess_account
    violations: list[str] = field(default_factory=list)
    account_fields: dict[str, Any] = field(default_factory=dict)
    account_risk: bool = False
    hard_data: bool = False
    derisk_allowed: bool = False
    flatten: bool = False
    # ---- gates.cancel_stale_orders, gates.index_uncancelled_orders
    orders_to_cancel: list[dict[str, Any]] = field(default_factory=list)
    cancelled: list[dict[str, Any]] = field(default_factory=list)
    cancel_failed: set[str] = field(default_factory=set)
    uncancelled_by_coin_side: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    # ---- gates.resolve_entry_gates
    healthy_margin_for_collar: bool = False
    oracle_blocked: set[str] = field(default_factory=set)
    thin_blocked: set[str] = field(default_factory=set)
    allowlist_blocked: set[str] = field(default_factory=set)
    toxic_blocked: set[str] = field(default_factory=set)
    extra_entry_blocked: set[str] = field(default_factory=set)
    entry_blocked: set[str] = field(default_factory=set)
    l2_liquidity_rejections: dict[str, list[str]] = field(default_factory=dict)
    rejection_reasons: dict[str, list[str]] = field(default_factory=dict)

    # ---- derisk.plan_orphan_unwinds
    orphan_unwinds: list[PlannedOrder] = field(default_factory=list)

    # ---- rebalance.plan_orders_and_leverage
    planned: list[PlannedOrder] = field(default_factory=list)
    leverage_updates: list[dict[str, Any]] = field(default_factory=list)
    blocked_isolated_coins: set[str] = field(default_factory=set)
    blocked_leverage_coins: set[str] = field(default_factory=set)
    blocked: set[str] = field(default_factory=set)
    # Orders still to be sent; the halts, the delta guard and the neutrality check thin them out in turn.
    surviving: list[PlannedOrder] = field(default_factory=list)
    # ---- rebalance.apply_entry_halts
    cb_violations: list[str] = field(default_factory=list)
    cb_dropped_coins: set[str] = field(default_factory=set)
    watchdog_dropped_coins: set[str] = field(default_factory=set)
    stp_conflicts: list[dict[str, Any]] = field(default_factory=list)
    stp_dropped_coins: set[str] = field(default_factory=set)
    # The self-trade filter, set only when the halts had orders to filter. ``delta_guard`` relies on it later and
    # raises when it is unset, as the unbound local did before the split.
    check_subaccount_stp_conflicts: Any = None

    # ---- submit.submit_orders
    submitted_orders: list[PlannedOrder] = field(default_factory=list)
    placed: list[dict[str, Any]] = field(default_factory=list)
    two_leg_meta: dict[str, Any] | None = None
    factor_report: dict[str, Any] | None = None
