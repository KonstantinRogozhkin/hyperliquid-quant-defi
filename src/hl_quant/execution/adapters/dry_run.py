"""Zero-network adapter of the Testnet executor: it records what would have been sent."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.execution.contracts import TESTNET_API_URL
from hl_quant.risk.violations import DEFAULT_SPOT_USDC_BUFFER_USD, PlannedOrder


class DryRunAdapter:
    """Zero-network dry-run adapter that records every planned ALO order, cancel, and leverage update."""

    def __init__(self) -> None:
        self.placed: list[dict[str, Any]] = []
        self.modified: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []
        self.leverage_updates: list[dict[str, Any]] = []
        self.scheduled_cancels: list[int | None] = []
        self.spot_transfers: list[dict[str, Any]] = []
        self._next_oid: int = 100_000

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        self._next_oid += 1
        rec = {
            "mode": "dry_run",
            "status": "simulated_alo",
            "oid": self._next_oid,
            "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._next_oid}}]}}},
            **order.to_dict(),
        }
        self.placed.append(rec)
        return rec

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)")
        return [self.place_alo_order(o) for o in orders]

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for oid, order in modifications:
            self._next_oid += 1
            rec = {
                "mode": "dry_run",
                "status": "simulated_modify",
                "prev_oid": int(oid),
                "oid": self._next_oid,
                "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._next_oid}}]}}},
                **order.to_dict(),
            }
            self.modified.append(rec)
            out.append(rec)
        return out

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        rec = {"mode": "dry_run", "status": "simulated_ioc", **{**order.to_dict(), "tif": "Ioc"}}
        self.placed.append(rec)
        return rec

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        out = [
            {"mode": "dry_run", "status": "simulated_cancel", "oid": o.get("oid"), "coin": o.get("coin"), "fast": bool(fast)}
            for o in open_orders
        ]
        self.cancelled.extend(out)
        return out

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        rec = {"mode": "dry_run", "status": "ok", "coin": coin, "leverage": int(leverage), "is_cross": is_cross}
        self.leverage_updates.append(rec)
        return rec

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]:
        self.scheduled_cancels.append(trigger_time_ms)
        return {"mode": "dry_run", "status": "ok", "time": trigger_time_ms}

    def transfer_spot_usdc_to_perps(
        self,
        amount_usd: float,
        *,
        available_spot_usdc_usd: float | None = None,
        spot_buffer_usd: float = DEFAULT_SPOT_USDC_BUFFER_USD,
    ) -> dict[str, Any]:
        """Dry-run no-op mirror of Testnet-only Spot USDC -> Perps usdClassTransfer."""
        amt = round(max(0.0, float(amount_usd)), 2) if math.isfinite(amount_usd) else 0.0
        buf = round(max(0.0, float(spot_buffer_usd)), 2) if math.isfinite(spot_buffer_usd) else DEFAULT_SPOT_USDC_BUFFER_USD
        rec = {
            "mode": "dry_run",
            "action": "usdClassTransfer",
            "to_perp": True,
            "testnet_url": TESTNET_API_URL,
            "amount_usd": amt,
            "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if available_spot_usdc_usd is not None else None,
            "spot_buffer_usd": buf,
            "status": "simulated_noop",
            "transferred": False,
        }
        self.spot_transfers.append(rec)
        return rec
