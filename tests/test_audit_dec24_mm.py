"""Regressions of the 2026-12-24 fund audit: market making (Testnet sessions, paper queue, signals)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time
from typing import Any

import httpx
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant import mm_testnet_ledger as mtl
from hl_quant.execution import mm_session

ADDR = "0x" + "a" * 40
SRC = Path(mm.__file__).resolve().parents[1]


# --------------------------------------------------------------------------- live Testnet session

_SIGTERM_CHILD = """
import asyncio, json, sys, time
import httpx, websockets
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec

log = open(sys.argv[1], "a", buffering=1)
OK = {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 1}}]}}}

class Stub:
    def place_bulk_alo_orders(self, orders):
        log.write("place\\n"); return [{"status": "ok", "response": OK} for _ in orders]
    def modify_bulk_alo_orders(self, mods): return [{"status": "ok", "response": OK} for _ in mods]
    def cancel_all_open_orders(self, orders, fast=False):
        log.write("cancel\\n")
        return [{"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"] * len(orders)}}}]
    def place_ioc_order(self, order): log.write(f"flatten {order.side}\\n"); return {"mode": "dry_run"}
    def schedule_cancel(self, ts): return {"status": "ok"}
    def set_leverage(self, *a, **k): return {}

class Socket:
    n = 0
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def send(self, msg): pass
    async def recv(self):
        await asyncio.sleep(0.05)
        Socket.n += 1
        if Socket.n == 5:  # one sell sweeps the resting bid, so the session holds inventory
            log.write("filled\\n")
            return json.dumps({"channel": "trades", "data": [{"coin": "BTC", "side": "A", "px": "80000", "sz": "1"}]})
        bbo = [{"px": "90000", "sz": "1"}, {"px": "90010", "sz": "1"}]
        return json.dumps({"channel": "bbo", "data": {"coin": "BTC", "time": int(time.time() * 1000), "bbo": bbo}})

websockets.connect = lambda *a, **k: Socket()
mm.fetch_testnet_meta = lambda c: {"BTC": AssetSpec("BTC", sz_decimals=5, max_leverage=40)}
client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[])))
asyncio.run(mm.run_multi_coin_mm_ws_session(
    ["BTC"], Stub(), duration_sec=60.0, enable_lead_lag=False, flatten_on_exit=True, client=client,
    params=mm.ASParams(base_order_usd=30.0)))
log.write("clean exit\\n")
"""


def test_sigterm_ends_the_session_through_cancel_and_flatten(tmp_path: Path) -> None:
    child, log = tmp_path / "child.py", tmp_path / "log.txt"
    child.write_text(textwrap.dedent(_SIGTERM_CHILD))
    log.touch()
    proc = subprocess.Popen([sys.executable, str(child), str(log)], env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"})
    try:
        deadline = time.monotonic() + 60.0
        while "filled" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0  # the worker kills the process after 15 s
    finally:
        proc.kill()
    events = log.read_text().split("\n")
    after = events[events.index("filled"):]
    assert "cancel" in after and "flatten sell" in after and after.index("cancel") < after.index("flatten sell")
    assert "clean exit" in after


class _MmAccount:
    """The MM's own account after a killed session: a leftover position and a quote nobody cancelled."""

    def __init__(self, szi: float = 0.01) -> None:
        self.szi, self.open, self.sent = szi, [{"coin": "BTC", "oid": 7, "side": "B", "sz": "0.001"}], []

    def handler(self, request: httpx.Request) -> httpx.Response:
        kind = json.loads(request.content)["type"]
        pos = {"coin": "BTC", "szi": str(self.szi), "positionValue": str(abs(self.szi) * 90_000.0)}
        levels = [[{"px": "89990", "sz": "5"}], [{"px": "90010", "sz": "5"}]]
        answers: dict[str, Any] = {
            "clearinghouseState": {"assetPositions": [{"position": pos}] if self.szi else []},
            "openOrders": self.open,
            "l2Book": {"coin": "BTC", "time": int(time.time() * 1000), "levels": levels},
        }
        return httpx.Response(200, json=answers.get(kind, []))

    def cancel_all_open_orders(self, orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.sent.append(("cancel", [o["oid"] for o in orders]))
        self.open = []
        return []

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.sent.append((order.side, order.sz, order.reduce_only, order.tif))
        self.szi = 0.0
        return {"mode": "testnet_live"}

    def set_leverage(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        return {}


@pytest.mark.parametrize("dedicated", [True, False])
def test_inherited_position_of_the_dedicated_account_is_closed_at_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dedicated: bool
) -> None:
    acct = _MmAccount()
    monkeypatch.setattr(mm, "fetch_testnet_meta", lambda _c: {"BTC": ex.AssetSpec("BTC", 5, 40)})
    with httpx.Client(transport=httpx.MockTransport(acct.handler)) as client:
        res = asyncio.run(mm.run_multi_coin_mm_ws_session(
            ["BTC"], acct, account_address=ADDR, execute_live=True, client=client, ws_messages=[],  # type: ignore[arg-type]
            enable_dead_man_switch=False, flatten_on_exit=True, close_inherited=dedicated,
            audit_log_path=tmp_path / "mm_audit.jsonl",
        ))
    if dedicated:
        assert acct.sent == [("cancel", [7]), ("sell", 0.01, True, "Ioc")]
        assert res["summaries"]["BTC"].start_inventory_sz == 0.0
        assert "ws_inherited_ioc" in (tmp_path / "mm_audit.jsonl").read_text()
    else:  # a shared account keeps positions that may belong to another engine
        assert acct.sent == [] and res["summaries"]["BTC"].start_inventory_sz == 0.01


def test_inherited_position_without_a_book_is_left_and_reported(caplog: pytest.LogCaptureFixture) -> None:
    acct = _MmAccount()

    def one_sided(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["type"] == "l2Book":
            return httpx.Response(200, json={"coin": "BTC", "levels": [[], [{"px": "90010", "sz": "5"}]]})
        return acct.handler(request)

    with httpx.Client(transport=httpx.MockTransport(one_sided)) as client:
        state = mm_session.fetch_clearinghouse_state_checked(client, ADDR)
        assert state is not None
        meta = {"BTC": ex.AssetSpec("BTC", 5, 40)}
        after = asyncio.run(mm_session.close_inherited_inventory(client, acct, ADDR, state, meta))  # type: ignore[arg-type]
    assert after is not None and after["assetPositions"][0]["position"]["szi"] == "0.01"
    assert acct.sent == [("cancel", [7])] and "mm_inherited_position_not_closed coin=BTC" in caplog.text


def test_corrupt_mm_ledger_stays_halted_until_the_operator_resets_it(tmp_path: Path) -> None:
    def post(body: dict[str, Any]) -> Any:
        return {
            "clearinghouseState": {"marginSummary": {"accountValue": "0"}, "assetPositions": []},
            "userAbstraction": "unifiedAccount",
            "spotClearinghouseState": {"balances": [{"coin": "USDC", "total": "925"}]},
            "userNonFundingLedgerUpdates": [{"delta": {"type": "deposit", "usdc": "1000"}}],
            "userFillsByTime": [],
        }[body["type"]]

    path = tmp_path / mtl.LEDGER_FILE
    path.write_text('{"halted": true, "halt_reason": "drawdown 7.45')  # cut short: the latched halt is unreadable
    for now_ms in (1_000, 2_000):
        doc = mtl.update_mm_testnet_ledger(tmp_path, address=ADDR, now_ms=now_ms, post=post)
        assert doc["halted"] is True and mtl.is_halted(tmp_path) == (True, "corrupt_mm_ledger_state")
    assert [p.name for p in tmp_path.glob("ledger.json.corrupt.*")] == ["ledger.json.corrupt.1000"]
    mtl.reset_halt(tmp_path, now_ms=3_000)
    assert mtl.update_mm_testnet_ledger(tmp_path, address=ADDR, now_ms=4_000, post=post)["halted"] is False
