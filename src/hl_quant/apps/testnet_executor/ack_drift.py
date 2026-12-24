"""Operator acknowledgement of a position drift between the Testnet account and the ``OrderLedger``.

A liquidation, a manual trade or an order sent past the ledger leaves a difference that ``reconcile_on_boot``
can never explain, so live entries stay blocked. Clearing it is a human decision: this module writes the
corrective ledger event only when the operator confirms and gives a reason. It sends no orders.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import Any

from hl_quant import hl_testnet_executor as ex
from hl_quant.apps.testnet_executor.core import _build_mark_prices
from hl_quant.apps.testnet_executor.plan import resolve_foreign_scope
from hl_quant.storage.ledger_baseline import record_position_baseline
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path

VENUE = "testnet_live"


def acknowledge_position_drift(
    *,
    data_root: Path,
    fetch_account_fn: Callable[[], ex.AccountSnapshot],
    asset_ctxs: dict[str, Any],
    mm_coins: str = "",
    mm_audit_log: Path | None = None,
    reason: str = "",
    confirm: bool = False,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Show the ledger-vs-exchange difference; with ``confirm`` write it as a corrective baseline event.

    The confirmed path first runs the ordinary boot reconciliation, so fills the exchange can still explain are
    ingested as fills and only the coins that remain in ``position_drifts`` are corrected.
    """
    ledger_path = default_order_ledger_path(data_root)
    if not ledger_path.is_file():
        return {"status": "no_ledger", "ledger_path": str(ledger_path)}
    if confirm and not reason.strip():
        raise ValueError("a reason is required to acknowledge a position drift")

    if not confirm:
        account = fetch_account_fn()
        foreign_coins, _ = resolve_foreign_scope(account, mm_coins, mm_audit_log)
        with OrderLedger(ledger_path, read_only=True) as ledger:
            local = ledger.get_net_positions(venue=VENUE)
        marks = _build_mark_prices(account=account, asset_ctxs=asset_ctxs, bbo=None, reference_px=None)
        diffs = []
        for coin in sorted((set(local) | set(account.positions_sz)) - foreign_coins):
            diff = float(account.positions_sz.get(coin, 0.0) or 0.0) - local.get(coin, 0.0)
            if abs(diff) > 1e-12:
                usd = round(diff * marks[coin], 2) if coin in marks else None
                diffs.append({"coin": coin, "ledger_qty": local.get(coin, 0.0), "diff_qty": diff, "diff_usd": usd})
        return {"status": "preview", "differences": diffs, "foreign_coins": sorted(foreign_coins)}

    # Same lock as the live executor cycle: no order may be sent between the snapshot and the correction.
    with ex.hwm_file_lock(data_root / "testnet_executor_cycle"), OrderLedger(ledger_path) as ledger:
        account = fetch_account_fn()
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        foreign_coins, foreign_oids = resolve_foreign_scope(account, mm_coins, mm_audit_log)
        marks = _build_mark_prices(account=account, asset_ctxs=asset_ctxs, bbo=None, reference_px=None)
        report = ledger.reconcile_on_boot(
            account.open_orders,
            account.positions_sz,
            recent_fills=[row for row in (account.recent_fills or []) if isinstance(row, dict)],
            venue=VENUE,
            foreign_coins=foreign_coins,
            foreign_order_oids=foreign_oids,
            mark_prices=marks,
            now_ms=ts_ms,
        )
        corrected = record_position_baseline(
            ledger,
            account.positions_sz,
            venue=VENUE,
            reason=f"operator_ack: {reason.strip()}",
            coins={str(row["coin"]) for row in report.position_drifts},
            foreign_coins=foreign_coins,
            mark_prices=marks,
            now_ms=ts_ms,
        )
        ledger.export_summary_json(ledger_path.parent / "summary.json", now_ms=ts_ms)
    return {
        "status": "acknowledged" if corrected else "no_drift",
        "corrected": corrected,
        # Position breaches are settled by the correction; the rest (untracked orders) still block entries.
        "remaining_breaches": [b for b in report.breaches if not b.startswith("boot_position_drift")],
    }
