"""Roll the risk-probe snapshot forward to the exchange state it is reconciled with.

The probe runs about 7 minutes before the reconciliation. Prices, transfers and our own fills move the account
in between; none of them is a ledger drift.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

import httpx

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float as _f
from hl_quant.storage.ledger_baseline import ledger_tracks_order
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path

OwnFill = tuple[float, float, float]  # signed size, price, fee in USD


def external_flow_since_snapshot(
    client: httpx.Client,
    *,
    data_root: Path,
    account_address: str,
) -> tuple[float, str]:
    """Net external USDC flow on the exchange ledger after the risk-probe equity snapshot.

    Returns ``(flow_usd, status)``; status is ``applied``, ``no_snapshot`` or ``ledger_unavailable``
    (flow 0: without the ledger the comparison stays unadjusted, as before).
    """
    risk = read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {}
    snap_ms = int(_f(risk.get("observed_at_ms")))
    if snap_ms <= 0:
        return 0.0, "no_snapshot"
    from hl_quant import hl_post_trade_attribution as pta

    try:
        rows = pta.fetch_all_user_ledger_updates(client, account_address, start_time_ms=snap_ms + 1)
    except Exception:  # noqa: BLE001 - read-only monitor: fall back to the unadjusted comparison
        return 0.0, "ledger_unavailable"
    rows = [r for r in rows if isinstance(r, dict) and int(_f(r.get("time"))) > snap_ms]
    flow = pta.net_external_usdc_flow_usd(rows, account_address)
    return (float(flow) if flow is not None else 0.0), "applied"


def own_fills_since_snapshot(data_root: Path, fills: list[dict[str, Any]] | None) -> dict[str, list[OwnFill]]:
    """``{coin: [(signed_sz, px, fee_usd)]}`` of our own fills after the risk-probe snapshot.

    The snapshot is about 7 minutes older than the exchange state it is compared with, so an ordinary fill of
    a resting ALO order looks like a ledger drift and halts entries across the whole fund. Only fills of orders
    in the ``OrderLedger`` count: a manual trade or a liquidation has no such order and stays a drift.
    """
    snap = read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {}
    snap_ms = int(_f(snap.get("observed_at_ms")))
    recent = [f for f in fills or [] if isinstance(f, dict) and int(_f(f.get("time"))) > snap_ms]
    if snap_ms <= 0 or not recent:
        return {}
    ledger_path = default_order_ledger_path(data_root)
    if not ledger_path.is_file():
        return {}
    out: dict[str, list[OwnFill]] = {}
    try:
        with OrderLedger(ledger_path, read_only=True) as ledger:
            for fill in recent:
                sz, px = _f(fill.get("sz")), _f(fill.get("px"))
                oid = int(_f(fill.get("oid"))) or None
                if sz > 0.0 and px > 0.0 and ledger_tracks_order(ledger, cloid=fill.get("cloid"), oid=oid):
                    signed = sz if str(fill.get("side") or "").upper() in {"B", "BUY"} else -sz
                    out.setdefault(str(fill.get("coin") or ""), []).append((signed, px, _f(fill.get("fee"))))
    except (sqlite3.Error, OSError):
        return {}
    return out


def roll_position_forward(
    szi: float, snapshot_mark: float, fills: list[OwnFill], mark_now: float | None
) -> tuple[float, float]:
    """``(notional_usd, equity_change_usd)`` of a snapshot position after ``fills``, at today's mark.

    A position closed since the snapshot has no exchange mark left: its last fill is the price.
    """
    mark = mark_now or fills[-1][1]
    equity_change = sum(sz * (mark - px) - fee for sz, px, fee in fills)
    if snapshot_mark > 0.0:
        equity_change += szi * (mark - snapshot_mark)
    return (szi + sum(sz for sz, _, _ in fills)) * mark, equity_change
