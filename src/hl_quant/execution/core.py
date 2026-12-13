"""Unified ExecutionCore orchestration, VenueAdapter protocol, and shared helpers (ADR-001).

Provides the venue-agnostic execution surface wiring:
- :class:`~hl_quant.instrument_registry.InstrumentRegistry` (unified paper/live eligibility
  filtering eliminating universe drift such as ``WLFI``);
- :class:`~hl_quant.instrument_registry.FactorStore` (canonical risk & microstructure factors);
- :class:`~hl_quant.order_ledger.OrderLedger` (append-only SQLite WAL event persistence,
  deterministic 128-bit ``cloid`` generation, fill deduplication, and fail-closed
  ``reconcile_on_boot()``);
- :mod:`~hl_quant.hl_portfolio_netting` (pre-trade cross-sleeve netting);
- :mod:`~hl_quant.hl_testnet_executor` (verified kill-switch, circuit-breaker, STP, EXEC-10,
  two-leg sequential ALO->IOC, and regulatory ``surveillance_meta`` pipeline).

Security invariants:
- ``TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"`` remains strictly hard-pinned.
- :class:`ExecutionCore` refuses unknown/non-testnet live venues and fails closed if any
  ``testnet_live`` adapter/exchange points away from ``TESTNET_API_URL``.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any, Protocol, runtime_checkable

from hl_quant.hl_portfolio_netting import SleeveOrderIntent, execute_pretrade_netted_batch
from hl_quant.hl_testnet_executor import (
    AccountSnapshot,
    AssetSpec,
    DryRunAdapter,
    PlannedOrder,
    RiskLimits,
    TESTNET_API_URL,
    execute_rebalance_cycle,
    extract_hl_order_statuses,
    safe_int,
)
from hl_quant.instrument_registry import (
    EligibilityPolicy,
    FactorSnapshot,
    FactorStore,
    InstrumentRegistry,
)
from hl_quant.order_ledger import (
    BootReconciliationReport,
    OrderEventType,
    OrderLedger,
    generate_cloid,
)

ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({"paper_l2", "dry_run", "testnet_live"})
POST_ONLY_CROSS_ERROR = "Post only order would have immediately matched"
IOC_NO_MATCH_ERROR = "Order could not immediately match against any resting orders."
_CANCEL_GONE_ERROR = "Order was never placed, already canceled, or filled"
_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")

_DEFAULT_EXECUTE_REBALANCE_CYCLE = execute_rebalance_cycle


def _resolve_execute_rebalance_cycle() -> Any:
    """Resolve ``execute_rebalance_cycle`` honoring monkeypatches on either ``execution.core`` or legacy shim."""
    shim = sys.modules.get("hl_quant.execution_core")
    if shim is not None:
        shim_fn = getattr(shim, "execute_rebalance_cycle", None)
        if shim_fn is not None and shim_fn is not _DEFAULT_EXECUTE_REBALANCE_CYCLE:
            return shim_fn
    return execute_rebalance_cycle


# --------------------------------------------------------------------------- Canonical Protocol & Envelope


@runtime_checkable
class VenueAdapter(Protocol):
    """Unified venue interface shared across paper L2 simulation and live Testnet execution."""

    mode: str

    @property
    def is_agent_wallet(self) -> bool | None: ...

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]: ...

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]: ...

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]: ...

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]: ...

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]: ...

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]: ...


def make_hl_status_envelope(
    mode: str,
    order: PlannedOrder,
    status_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build a canonical Hyperliquid order response envelope compatible with ``hl_testnet_executor`` helpers."""
    return {
        "mode": str(mode),
        "order": order.to_dict(),
        "response": {
            "status": "ok",
            "response": {
                "type": "order",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }


def _make_cancel_envelope(
    mode: str,
    *,
    coin: str,
    oid: int | None,
    fast: bool,
    status_payload: Any,
    cloid: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "mode": str(mode),
        "fast": bool(fast),
        "coin": str(coin),
        "oid": oid,
        "status": "ok",
        "response": {
            "status": "ok",
            "response": {
                "type": "cancel",
                "data": {
                    "statuses": [status_payload],
                },
            },
        },
    }
    if cloid is not None:
        rec["cloid"] = cloid
    return rec


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _record_ledger_submitted(
    ledger: OrderLedger | None,
    *,
    venue: str,
    strategy_id: str,
    order: PlannedOrder,
    ts_ms: int,
) -> None:
    if ledger is None or not order.cloid:
        return
    ledger.append_event(
        OrderEventType.ORDER_SUBMITTED,
        cloid=order.cloid,
        venue=venue,
        strategy_id=strategy_id,
        coin=order.coin,
        side=order.side,
        tif=order.tif,
        reduce_only=order.reduce_only,
        limit_px=order.limit_px,
        order_sz=order.sz,
        ts_ms=ts_ms,
    )


def _record_ledger_outcome(
    ledger: OrderLedger | None,
    *,
    venue: str,
    strategy_id: str,
    order: PlannedOrder,
    rec: dict[str, Any],
    ts_ms: int,
    oid_index: dict[int, tuple[str, PlannedOrder]] | None = None,
) -> None:
    if ledger is None or not order.cloid:
        return
    if not isinstance(rec, dict) or rec.get("status") == "err" or rec.get("error"):
        ledger.append_event(
            OrderEventType.ORDER_REJECTED,
            cloid=order.cloid,
            venue=venue,
            strategy_id=strategy_id,
            coin=order.coin,
            side=order.side,
            tif=order.tif,
            reduce_only=order.reduce_only,
            limit_px=order.limit_px,
            order_sz=order.sz,
            payload={"response": rec},
            ts_ms=ts_ms,
        )
        return

    statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
    if err_msg is not None:
        ledger.append_event(
            OrderEventType.ORDER_REJECTED,
            cloid=order.cloid,
            venue=venue,
            strategy_id=strategy_id,
            coin=order.coin,
            side=order.side,
            tif=order.tif,
            reduce_only=order.reduce_only,
            limit_px=order.limit_px,
            order_sz=order.sz,
            payload={"error": err_msg},
            ts_ms=ts_ms,
        )
        return

    for st in statuses:
        if not isinstance(st, dict):
            continue
        if isinstance(st.get("resting"), dict):
            oid = safe_int(st["resting"].get("oid"))
            if oid is not None and oid_index is not None:
                oid_index[oid] = (order.cloid, order)
            ledger.append_event(
                OrderEventType.ORDER_ACK_RESTING,
                cloid=order.cloid,
                venue=venue,
                strategy_id=strategy_id,
                coin=order.coin,
                side=order.side,
                tif=order.tif,
                reduce_only=order.reduce_only,
                oid=oid,
                limit_px=order.limit_px,
                order_sz=order.sz,
                payload=st,
                ts_ms=ts_ms,
            )
        elif isinstance(st.get("filled"), dict):
            f_info = st["filled"]
            oid = safe_int(f_info.get("oid"))
            fill_sz = _opt_finite_float(f_info.get("totalSz")) or 0.0
            avg_px = _opt_finite_float(f_info.get("avgPx")) or float(order.limit_px)
            if fill_sz > 0.0:
                complete = fill_sz >= order.sz - 1e-9
                ledger.record_fill(
                    cloid=order.cloid,
                    venue=venue,
                    strategy_id=strategy_id,
                    coin=order.coin,
                    side=order.side,
                    fill_sz=fill_sz,
                    fill_px=avg_px,
                    oid=oid,
                    tid=f_info.get("tid"),
                    raw_fill=f_info,
                    is_complete=complete,
                    ts_ms=ts_ms,
                )
                if order.tif == "Ioc" and not complete:
                    ledger.append_event(
                        OrderEventType.ORDER_CANCELLED,
                        cloid=order.cloid,
                        venue=venue,
                        strategy_id=strategy_id,
                        coin=order.coin,
                        side=order.side,
                        tif=order.tif,
                        reduce_only=order.reduce_only,
                        oid=oid,
                        limit_px=order.limit_px,
                        order_sz=order.sz,
                        payload={"reason": "ioc_unfilled_remainder_cancelled"},
                        ts_ms=ts_ms,
                    )
        elif st.get("error"):
            ledger.append_event(
                OrderEventType.ORDER_REJECTED,
                cloid=order.cloid,
                venue=venue,
                strategy_id=strategy_id,
                coin=order.coin,
                side=order.side,
                tif=order.tif,
                reduce_only=order.reduce_only,
                limit_px=order.limit_px,
                order_sz=order.sz,
                payload={"error": st.get("error")},
                ts_ms=ts_ms,
            )


def _ensure_testnet_pinned(target: Any, *, label: str) -> None:
    """Fail closed if a live Testnet adapter or its SDK exchange points away from ``TESTNET_API_URL``."""
    api_url = str(getattr(target, "api_url", TESTNET_API_URL) or "")
    if api_url != TESTNET_API_URL:
        raise ValueError(f"{label} is hard-pinned to {TESTNET_API_URL} (got api_url={api_url!r})")
    exch = getattr(target, "_exchange", None)
    if exch is not None:
        exch_base = getattr(exch, "base_url", None)
        if exch_base is not None and str(exch_base) != TESTNET_API_URL:
            raise ValueError(f"{label} exchange base_url is hard-pinned to {TESTNET_API_URL} (got {exch_base!r})")


# --------------------------------------------------------------------------- Cycle Cloid Proxy


class _CycleCloidAdapterProxy:
    """Per-cycle adapter proxy attaching deterministic ``cloid``s to every planned order."""

    def __init__(self, core: ExecutionCore, cycle_id: str | int, *, ts_ms: int) -> None:
        self._core = core
        self._adapter = core.adapter
        self._cycle_id = cycle_id
        self._ts_ms = int(ts_ms)
        self._leg_counters: dict[tuple[str, str], int] = {}
        self._proxy_ledger: OrderLedger | None = (
            core.ledger if (core.ledger is not None and getattr(core.adapter, "ledger", None) is not core.ledger) else None
        )
        self.mode: str = core.adapter.mode
        self.is_agent_wallet: bool | None = core.adapter.is_agent_wallet
        if hasattr(core.adapter, "api_url"):
            self.api_url = getattr(core.adapter, "api_url", None)

    def _stamp(self, order: PlannedOrder) -> PlannedOrder:
        if order.cloid is not None:
            return order
        key = (order.coin, order.side.lower())
        leg_idx = self._leg_counters.get(key, int(order.child_index))
        self._leg_counters[key] = leg_idx + 1
        cloid = generate_cloid(
            self._core.namespace,
            self._core.strategy_id,
            order.coin,
            order.side,
            self._cycle_id,
            leg_index=leg_idx,
        )
        return replace(order, cloid=cloid)

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        stamped = self._stamp(order)
        _record_ledger_submitted(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            ts_ms=self._ts_ms,
        )
        rec = self._adapter.place_alo_order(stamped)
        _record_ledger_outcome(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            rec=rec,
            ts_ms=self._ts_ms,
        )
        return rec

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError(
                "place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)"
            )
        stamped_batch = [self._stamp(o) for o in orders]
        for stamped in stamped_batch:
            _record_ledger_submitted(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                ts_ms=self._ts_ms,
            )
        recs = self._adapter.place_bulk_alo_orders(stamped_batch)
        for stamped, rec in zip(stamped_batch, recs, strict=False):
            _record_ledger_outcome(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                rec=rec,
                ts_ms=self._ts_ms,
            )
        return recs

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        prepped = [(int(oid), self._stamp(o)) for oid, o in modifications]
        for _oid, stamped in prepped:
            _record_ledger_submitted(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                ts_ms=self._ts_ms,
            )
        recs = self._adapter.modify_bulk_alo_orders(prepped)
        for (_oid, stamped), rec in zip(prepped, recs, strict=False):
            _record_ledger_outcome(
                self._proxy_ledger,
                venue=self.mode,
                strategy_id=self._core.strategy_id,
                order=stamped,
                rec=rec,
                ts_ms=self._ts_ms,
            )
        return recs

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        stamped = self._stamp(replace(order, tif="Ioc"))
        _record_ledger_submitted(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            ts_ms=self._ts_ms,
        )
        rec = self._adapter.place_ioc_order(stamped)
        _record_ledger_outcome(
            self._proxy_ledger,
            venue=self.mode,
            strategy_id=self._core.strategy_id,
            order=stamped,
            rec=rec,
            ts_ms=self._ts_ms,
        )
        return rec

    def cancel_all_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        *,
        fast: bool = False,
    ) -> list[dict[str, Any]]:
        return self._adapter.cancel_all_open_orders(open_orders, fast=fast)

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        return self._adapter.set_leverage(coin, leverage, is_cross=is_cross)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


# --------------------------------------------------------------------------- Unified ExecutionCore


class ExecutionCore:
    """Single venue-agnostic execution entry point wiring Registry, FactorStore, Ledger, and Testnet executor."""

    def __init__(
        self,
        *,
        adapter: VenueAdapter,
        registry: InstrumentRegistry | None = None,
        factor_store: FactorStore | None = None,
        ledger: OrderLedger | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
        strategy_id: str = "execution_core",
        namespace: str = "hl_v21",
    ) -> None:
        if not isinstance(adapter, VenueAdapter):
            raise TypeError(f"adapter must satisfy VenueAdapter protocol, got {type(adapter).__name__}")
        mode = str(getattr(adapter, "mode", "") or "").strip()
        if mode not in ALLOWED_EXECUTION_MODES:
            raise ValueError(
                f"ExecutionCore refuses unsupported venue mode {mode!r}; allowed modes: {sorted(ALLOWED_EXECUTION_MODES)}"
            )
        if mode == "testnet_live":
            _ensure_testnet_pinned(adapter, label="ExecutionCore(testnet_live)")

        self.adapter: VenueAdapter = adapter
        self.registry: InstrumentRegistry | None = registry
        self.factor_store: FactorStore | None = factor_store
        self.ledger: OrderLedger | None = ledger
        self.eligibility_policy: EligibilityPolicy | None = eligibility_policy
        self.strategy_id: str = str(strategy_id)
        self.namespace: str = str(namespace)

        self.boot_reconciled: bool = False
        self.boot_halted: bool = False
        self.last_boot_report: BootReconciliationReport | None = None

    def get_factor(self, symbol: str) -> FactorSnapshot | None:
        """O(1) lookup of point-in-time risk & microstructure factors for ``symbol``."""
        if self.factor_store is None:
            return None
        return self.factor_store.get(symbol)

    def net_sleeve_intents(
        self,
        intents: list[SleeveOrderIntent],
        *,
        mid_prices: dict[str, float] | None = None,
        external_fee_bps: float = 2.5,
        batch_id: str = "",
    ) -> dict[str, Any]:
        """Cross opposite-side sleeve intents internally before routing net residual deltas externally."""
        return execute_pretrade_netted_batch(
            intents,
            mid_prices=mid_prices,
            external_fee_bps=external_fee_bps,
            batch_id=batch_id,
        )

    def reconcile_on_boot(
        self,
        *,
        exchange_open_orders: list[dict[str, Any]],
        exchange_positions: dict[str, float],
        recent_fills: list[dict[str, Any]] | None = None,
        foreign_coins: set[str] | None = None,
        foreign_order_oids: set[int] | None = None,
        max_pos_drift_usd: float = 25.0,
        mark_prices: dict[str, float] | None = None,
        now_ms: int | None = None,
    ) -> BootReconciliationReport:
        """Run fail-closed startup reconciliation between ``OrderLedger`` and venue state."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        if self.ledger is None:
            report = BootReconciliationReport(
                ok=True,
                ts_ms=ts_now,
                breaches=[],
                reconciled_open=[],
                reconciled_filled=[],
                reconciled_cancelled=[],
                lost_in_flight=[],
                untracked_orders=[],
                position_drifts=[],
            )
            self.boot_reconciled = True
            self.boot_halted = False
            self.last_boot_report = report
            return report

        report = self.ledger.reconcile_on_boot(
            exchange_open_orders,
            exchange_positions,
            recent_fills=recent_fills,
            venue=self.adapter.mode,
            foreign_coins=foreign_coins,
            foreign_order_oids=foreign_order_oids,
            max_pos_drift_usd=max_pos_drift_usd,
            mark_prices=mark_prices,
            now_ms=ts_now,
        )
        self.boot_reconciled = True
        self.boot_halted = not report.ok
        self.last_boot_report = report
        return report

    def filter_targets_by_registry(
        self,
        target_weights: dict[str, float],
        *,
        open_position_coins: set[str] | None = None,
        ts_ms: int | None = None,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Filter ``target_weights`` identically across Paper and Testnet via :class:`InstrumentRegistry`.

        Ineligible coins with non-zero target weight are rejected: set to ``0.0`` when already
        held (for clean unwind) or dropped when flat, and recorded in ``rejected_reasons``.
        """
        if self.registry is None:
            return dict(target_weights), {}

        open_set = {str(c) for c in (open_position_coins or set()) if c}
        filtered: dict[str, float] = {}
        rejected_reasons: dict[str, str] = {}

        for coin, raw_w in target_weights.items():
            w = float(raw_w or 0.0)
            if abs(w) <= 1e-12:
                filtered[coin] = 0.0
                continue
            ok, reason = self.registry.evaluate_eligibility(
                coin,
                policy=self.eligibility_policy,
                ts_ms=ts_ms,
            )
            if ok:
                filtered[coin] = w
            else:
                rejected_reasons[coin] = reason or "ineligible"
                if coin in open_set:
                    filtered[coin] = 0.0
        return filtered, rejected_reasons

    def attach_deterministic_cloids(
        self,
        orders: list[PlannedOrder],
        *,
        cycle_id: str | int,
    ) -> list[PlannedOrder]:
        """Return copies of ``orders`` with deterministic Hyperliquid-compatible ``cloid`` populated."""
        seen_legs: dict[tuple[str, str], int] = {}
        out: list[PlannedOrder] = []
        for order in orders:
            key = (order.coin, order.side.lower())
            leg_idx = seen_legs.get(key, int(order.child_index))
            seen_legs[key] = leg_idx + 1
            cloid = generate_cloid(
                self.namespace,
                self.strategy_id,
                order.coin,
                order.side,
                cycle_id,
                leg_index=leg_idx,
            )
            out.append(replace(order, cloid=cloid))
        return out

    def execute_rebalance(
        self,
        *,
        account: AccountSnapshot,
        target_weights: dict[str, float],
        meta: dict[str, AssetSpec],
        bbo: dict[str, tuple[float, float, int]],
        limits: RiskLimits = RiskLimits(),
        cycle_id: str | int | None = None,
        now_ms: int | None = None,
        summary_json_path: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run one unified rebalance cycle through ``InstrumentRegistry`` gating and ``execute_rebalance_cycle``."""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        eff_cycle_id: str | int = cycle_id if cycle_id is not None else ts_now
        open_pos_coins = {c for c, sz in account.positions_sz.items() if abs(float(sz or 0.0)) > 1e-12}

        eff_targets, registry_rejected = self.filter_targets_by_registry(
            target_weights,
            open_position_coins=open_pos_coins,
            ts_ms=ts_now,
        )

        call_kwargs = dict(kwargs)
        if self.boot_halted:
            # Fail-closed boot reconciliation gate: block all new entries while still permitting
            # reduce-only de-risking of already-held positions.
            call_kwargs["watchdog_reduce_only"] = True
            derisk_targets: dict[str, float] = {}
            for coin, raw_w in eff_targets.items():
                if coin not in open_pos_coins:
                    continue
                cur_sz = float(account.positions_sz.get(coin, 0.0) or 0.0)
                w = float(raw_w or 0.0)
                if abs(w) <= 1e-12 or (cur_sz > 0.0 and w > 0.0) or (cur_sz < 0.0 and w < 0.0):
                    derisk_targets[coin] = w
                else:
                    # Never flip direction while boot-halted; cap at flat unwind.
                    derisk_targets[coin] = 0.0
            eff_targets = derisk_targets

        if "fetch_account_fn" not in call_kwargs and callable(fetch_account := getattr(self.adapter, "fetch_account", None)):
            call_kwargs["fetch_account_fn"] = fetch_account
        if "fetch_bbo_fn" not in call_kwargs and callable(fetch_bbo := getattr(self.adapter, "fetch_bbo", None)):
            call_kwargs["fetch_bbo_fn"] = fetch_bbo

        exec_adapter: Any = (
            self.adapter
            if isinstance(self.adapter, DryRunAdapter)
            else _CycleCloidAdapterProxy(self, eff_cycle_id, ts_ms=ts_now)
        )

        rebalance_fn = _resolve_execute_rebalance_cycle()
        summary = rebalance_fn(
            account,
            eff_targets,
            meta,
            bbo,
            exec_adapter,
            limits=limits,
            now_ms=ts_now,
            **call_kwargs,
        )

        if summary_json_path is not None and self.ledger is not None:
            self.ledger.export_summary_json(Path(summary_json_path), now_ms=ts_now)

        ledger_open = (
            [rec.to_dict() for rec in self.ledger.get_open_orders(venue=self.adapter.mode)]
            if self.ledger is not None
            else []
        )
        summary["execution_core"] = {
            "mode": self.adapter.mode,
            "cycle_id": str(eff_cycle_id),
            "strategy_id": self.strategy_id,
            "registry_rejected": dict(registry_rejected),
            "boot_reconciled": self.boot_reconciled,
            "boot_halted": self.boot_halted,
            "boot_reconciliation_halted": self.boot_halted,
            "ledger_open_orders": ledger_open,
            "ledger_open_orders_count": len(ledger_open),
        }
        if self.boot_halted:
            summary["boot_reconciliation_halted"] = True
        return summary


__all__ = [
    "ALLOWED_EXECUTION_MODES",
    "IOC_NO_MATCH_ERROR",
    "POST_ONLY_CROSS_ERROR",
    "ExecutionCore",
    "VenueAdapter",
    "make_hl_status_envelope",
]
