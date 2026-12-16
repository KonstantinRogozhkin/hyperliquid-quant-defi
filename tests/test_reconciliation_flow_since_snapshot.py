"""Reconciliation must not read a transfer between own wallets as equity drift.

Observed live 2026-12-16: the risk probe snapshot (every 15 min) held $436.56; at 21:20:53 UTC
150 USDC came back from the MM wallet; the 21:24 reconciliation tick compared the stale snapshot
with the exchange ($586.56), reported ``equity_drift:25.57%>1.00%`` and tripped the global
circuit breaker although nothing was out of sync.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hl_quant import hl_reconciliation as rec

ME = "0x6b9c2ee61beacf9ca805a7b5620f21c241573afd"
MM = "0x19bdbcd6314e13a5558f0052f872bae6506924f1"
SNAP_MS = 1_797_455_823_808
SNAP_EQ = 436.558529


def _send(t_ms: int, src: str, dst: str, amount: float, fee: float = 0.0) -> dict:
    return {
        "time": t_ms,
        "hash": f"0x{t_ms:x}",
        "delta": {"type": "send", "user": src, "destination": dst, "token": "USDC", "amount": str(amount), "fee": str(fee)},
    }


def _root(tmp_path: Path) -> Path:
    (tmp_path / "hl_testnet_risk").mkdir()
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"observed_at_ms": SNAP_MS, "equity_usd": SNAP_EQ, "per_coin": []}), encoding="utf-8"
    )
    return tmp_path


def _client(exchange_eq: float, ledger: list[dict] | None) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "api.hyperliquid-testnet.xyz"
        assert req.url.path == "/info"  # read-only: never /exchange
        body = json.loads(req.content)
        t = body["type"]
        if t == "clearinghouseState":
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": str(exchange_eq), "totalMarginUsed": "0"},
                    "withdrawable": str(exchange_eq),
                    "assetPositions": [],
                },
            )
        if t == "userNonFundingLedgerUpdates":
            if ledger is None:
                return httpx.Response(400, json={"error": "down"})
            start = int(body.get("startTime") or 0)
            return httpx.Response(200, json=[r for r in ledger if r["time"] >= start])
        return httpx.Response(200, json=[])

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_transfer_after_snapshot_is_not_equity_drift(tmp_path: Path):
    ledger = [
        _send(SNAP_MS - 600_000, ME, MM, 500.0, fee=1.0),  # already inside the snapshot
        _send(SNAP_MS + 1_000, MM, ME, 150.0),  # after the snapshot: exchange moved, snapshot not
    ]
    with _client(SNAP_EQ + 150.0, ledger) as client:
        rep = rec.run_reconciliation_tick(client, data_root=_root(tmp_path), account_address=ME, now_ms=SNAP_MS + 60_000)
    assert rep["ok"] is True, rep["breaches"]
    assert rep["equity_drift_usd"] == pytest.approx(0.0, abs=0.01)
    assert rep["local_equity_flow_adjust_usd"] == pytest.approx(150.0)
    assert rep["local_equity_flow_adjust_status"] == "applied"
    stored = json.loads((tmp_path / "hl_reconciliation" / "latest.json").read_text())
    assert stored["ok"] is True


def test_withdrawal_after_snapshot_is_not_equity_drift(tmp_path: Path):
    ledger = [_send(SNAP_MS + 5_000, ME, MM, 200.0, fee=1.0)]
    with _client(SNAP_EQ - 201.0, ledger) as client:
        rep = rec.run_reconciliation_tick(client, data_root=_root(tmp_path), account_address=ME, now_ms=SNAP_MS + 60_000)
    assert rep["ok"] is True, rep["breaches"]
    assert rep["local_equity_flow_adjust_usd"] == pytest.approx(-201.0)


def test_unexplained_equity_move_is_still_flagged(tmp_path: Path):
    with _client(SNAP_EQ + 150.0, [_send(SNAP_MS - 600_000, ME, MM, 500.0, fee=1.0)]) as client:
        rep = rec.run_reconciliation_tick(client, data_root=_root(tmp_path), account_address=ME, now_ms=SNAP_MS + 60_000)
    assert rep["ok"] is False
    assert any(b.startswith("equity_drift:") for b in rep["breaches"])
    assert rep["local_equity_flow_adjust_usd"] == 0.0
    assert rep["local_equity_flow_adjust_status"] == "applied"


def test_ledger_outage_keeps_the_unadjusted_comparison(tmp_path: Path):
    with _client(SNAP_EQ + 150.0, None) as client:
        rep = rec.run_reconciliation_tick(client, data_root=_root(tmp_path), account_address=ME, now_ms=SNAP_MS + 60_000)
    assert rep["local_equity_flow_adjust_status"] == "ledger_unavailable"
    assert rep["local_equity_flow_adjust_usd"] == 0.0
    assert any(b.startswith("equity_drift:") for b in rep["breaches"])


def test_caller_supplied_state_skips_the_ledger(tmp_path: Path):
    ch = {"marginSummary": {"accountValue": str(SNAP_EQ)}, "assetPositions": []}
    rep = rec.run_reconciliation_tick(data_root=_root(tmp_path), clearinghouse_state=ch, now_ms=SNAP_MS + 60_000)
    assert rep["ok"] is True
    assert rep["local_equity_flow_adjust_status"] == "not_applied"
