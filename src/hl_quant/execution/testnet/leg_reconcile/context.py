"""State of the leg reconciliation, and how it sends an order and reports a failure."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.execution.order_replies import _unknown_status_record
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, BookDepthUSD, PlannedOrder, RiskLimits


class LegReconcileError(RuntimeError):
    """The exchange failed in the middle of the reconciliation; ``outcome`` holds what had been sent by then.

    The worker shows the last ``...Error:`` line of a failed job, so the name ends in ``Error`` and the message names
    the cause (redacted by ``safe_exc_summary``).
    """

    def __init__(self, outcome: dict[str, Any], cause: BaseException) -> None:
        super().__init__(f"{safe_exc_summary(cause)} (after {len(outcome['actions'])} actions)")
        self.outcome = outcome


@dataclass(slots=True)
class LegReconcile:
    """State of one leg reconciliation (formerly locals of ``reconcile_unhedged_leg_imbalance``)."""

    adapter: ExchangeAdapter
    meta: dict[str, AssetSpec]
    target_weights: dict[str, float]
    fetch_account_fn: Callable[[], AccountSnapshot]
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]]
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None
    eff_limits: RiskLimits
    leg_chase_timeout_s: float
    leg_chase_mid_shift_bps: float
    max_unhedged_leg_usd: float
    max_residual_delta_pct_nav: float
    residual_hedge_fallback_coins: tuple[str, ...]
    enable_beta_hedge_fallback: bool
    allow_entry_orders: bool
    max_fallback_children: int
    poll_interval_s: float
    foreign: set[str]
    initial_bbo: dict[str, tuple[float, float, int]] | None
    pair_groups: Sequence[dict[str, float]] | None
    unconfirmed_cancel_set: set[str]
    entry_blocked_upper: set[str]
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None
    own_subaccount: str | None
    expected_net_weight: float | None
    sleep_fn: Callable[[float], None]
    monotonic_fn: Callable[[], float]
    start_t: float

    # Latest account view and the imbalance it implies; every step that reads the account updates them.
    acct: AccountSnapshot
    imbalance_usd: float = 0.0
    perp_eq: float = 0.0
    actions: list[dict[str, Any]] = field(default_factory=list)
    managed_coins: list[str] = field(default_factory=list)
    bbo_snap: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    ref_px: dict[str, float] = field(default_factory=dict)
    depth_snap: dict[str, BookDepthUSD] | None = None

    # Coins the later steps must leave alone.
    unconfirmed_still_resting: bool = False
    preserved_pair_coins: set[str] = field(default_factory=set)
    pending_cancel_coins: set[str] = field(default_factory=set)

    # What the unwind left behind for the fallback hedge.
    unwind_statuses: list[str] = field(default_factory=list)
    resting_alo_unwind_coins: set[str] = field(default_factory=set)
    failed_fb_coins: set[str] = field(default_factory=set)
    allowed_entry_upper: set[str] = field(default_factory=set)
    blocked_entry_upper: set[str] = field(default_factory=set)


def send_order(rc: LegReconcile, action: str, order: PlannedOrder) -> dict[str, Any]:
    """The adapter's reply; a failed call is noted as an order of unknown status before it is raised again."""
    place = rc.adapter.place_ioc_order if order.tif == "Ioc" else rc.adapter.place_alo_order
    try:
        resp = place(order)
    except Exception as exc:
        unknown = _unknown_status_record(order, safe_exc_summary(exc))
        rc.actions.append({"action": action, "order": order.to_dict(), "response": unknown})
        raise
    rc.actions.append({"action": action, "order": order.to_dict(), "response": resp})
    return resp
