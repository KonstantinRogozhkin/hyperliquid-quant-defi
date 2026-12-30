"""State of the sequential two-leg entry."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, PlannedOrder, RiskLimits


@dataclass(slots=True)
class TwoLegRun:
    """State shared by the entry units of one sequential submission (formerly closure variables)."""

    adapter: Any
    meta: dict[str, AssetSpec]
    limits: RiskLimits
    order_liquidity_key: Callable[[PlannedOrder], tuple[int, float]]
    fetch_account_fn: Callable[[], AccountSnapshot]
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None
    eff_target_weights: dict[str, float] | None
    high_water_mark_usd: float
    capital_base_usd: float | None
    capital_floor_base_usd: float | None
    eff_data_root: Path | None
    pair_groups: Sequence[dict[str, float]] | None
    foreign: set[str]
    f_oids: set[int]
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None
    own_subaccount: str | None
    sleep_fn: Callable[[float], None]
    monotonic_fn: Callable[[], float]

    # Market view, refreshed in place before every delayed submission.
    cur_bbo: dict[str, tuple[float, float, int]]
    cur_ref_px: dict[str, float]
    cur_depth: dict[str, BookDepthUSD] | None
    cycle_start_mono: float
    cycle_start_ms: int

    # What the caller gets back.
    submitted: list[PlannedOrder]
    placed: list[dict[str, Any]]
    events: list[dict[str, Any]]

    cur_acct: AccountSnapshot
    acct_is_stale: bool = False
    ro_coins: set[str] = field(default_factory=set)
    timeout_s: float = 0.0
    poll_s: float = 0.05
    # First-leg orders of the current unit that may still rest, and whether the status of any is unknown.
    open_leg_a: list[dict[str, Any]] = field(default_factory=list)
    leg_a_outstanding: bool = False


@dataclass(slots=True)
class EntryUnit:
    """One pair of entry legs: ``leg_a`` is the less liquid one and goes first."""

    unit_idx: int
    leg_a: list[PlannedOrder]
    leg_b: list[PlannedOrder]
    unit_label: str
    leg_a_coins: list[str]
    leg_b_coins: list[str]
    unit_coins: list[str]

    # First leg: signed sizes sent, positions the fills are counted from, notionals of the plan.
    expected_signed_sz: dict[str, float] = field(default_factory=dict)
    entry_base_pos: dict[str, float] = field(default_factory=dict)
    planned_a_ntl: float = 0.0
    planned_b_ntl: float = 0.0
    unknown_a: bool = False
    start_t: float = 0.0
    fill_ratio: float = 0.0
    cancel_unconfirmed: bool = False

    # Second leg, scaled to the fill of the first.
    scaled_b: list[PlannedOrder] = field(default_factory=list)
    expected_signed_sz_b: dict[str, float] = field(default_factory=dict)
    entry_base_pos_b: dict[str, float] = field(default_factory=dict)
    slot_notional: float = 0.0
