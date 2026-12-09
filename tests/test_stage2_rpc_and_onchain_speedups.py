from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pytest

from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_liquidation_and_funding_alpha as liq
from hl_quant import hl_onchain_event_alpha as oea


def test_rpc_batch_call_single_http_roundtrip_with_out_of_order_ids() -> None:
    http_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        body = json.loads(req.content)
        assert isinstance(body, list) and len(body) == 3
        # Return JSON-RPC responses deliberately out of order to verify id-based remapping
        reply = [
            {"jsonrpc": "2.0", "id": 2, "result": "0x222"},
            {"jsonrpc": "2.0", "id": 0, "result": "0x000"},
            {"jsonrpc": "2.0", "id": 1, "result": "0x111"},
        ]
        return httpx.Response(200, json=reply)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = evm.rpc_batch_call(
            client,
            [
                ("eth_chainId", []),
                ("eth_blockNumber", []),
                ("eth_gasPrice", []),
            ],
            rpc_url="https://mock-rpc.local/evm",
        )

    assert http_calls == 1
    assert res == ["0x000", "0x111", "0x222"]


@pytest.mark.parametrize("reject_mode", ["single_dict_error", "http_400", "all_invalid_request", "legacy_dict_handler"])
def test_rpc_batch_call_gracefully_falls_back_when_rpc_rejects_batching(reject_mode: str) -> None:
    single_methods: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if isinstance(body, list):
            if reject_mode == "single_dict_error":
                return httpx.Response(
                    200,
                    json={"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batch not supported"}},
                )
            if reject_mode == "http_400":
                return httpx.Response(400, json={"error": "batch disabled"})
            if reject_mode == "all_invalid_request":
                return httpx.Response(
                    200,
                    json=[
                        {"jsonrpc": "2.0", "id": item["id"], "error": {"code": -32600, "message": "Invalid Request"}}
                        for item in body
                    ],
                )
            # legacy_dict_handler simulates existing mocks that index body["method"] directly
            _ = body["method"]  # type: ignore[call-overload]
        method = body["method"]
        single_methods.append(method)
        mapping = {"eth_chainId": "0x3e7", "eth_blockNumber": "0x100", "eth_gasPrice": "0x5"}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id", 1), "result": mapping[method]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = evm.rpc_batch_call(
            client,
            [("eth_chainId", []), ("eth_blockNumber", []), ("eth_gasPrice", [])],
            rpc_url="https://mock-rpc.local/evm",
        )

    assert res == ["0x3e7", "0x100", "0x5"]
    assert single_methods == ["eth_chainId", "eth_blockNumber", "eth_gasPrice"]


def test_rpc_batch_call_respects_max_batch_size_and_monkeypatched_rpc_call(monkeypatch: pytest.MonkeyPatch) -> None:
    batch_sizes: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert isinstance(body, list)
        batch_sizes.append(len(body))
        return httpx.Response(
            200,
            json=[{"jsonrpc": "2.0", "id": item["id"], "result": f"ok_{item['params'][0]}"} for item in body],
        )

    calls = [("eth_call", [i]) for i in range(5)]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = evm.rpc_batch_call(client, calls, rpc_url="https://mock-rpc.local/evm", max_batch_size=2)
    assert batch_sizes == [2, 2, 1]
    assert out == ["ok_0", "ok_1", "ok_2", "ok_3", "ok_4"]

    # Monkeypatching rpc_call must bypass HTTP batching cleanly
    seen: list[str] = []
    monkeypatch.setattr(evm, "rpc_call", lambda _c, m, _p, rpc_url="", timeout=None: seen.append(m) or f"m:{m}")
    with httpx.Client() as client:
        patched_out = evm.rpc_batch_call(client, [("eth_chainId", []), ("eth_gasPrice", [])])
    assert seen == ["eth_chainId", "eth_gasPrice"]
    assert patched_out == ["m:eth_chainId", "m:eth_gasPrice"]


def test_batch_usage_in_stable_peg_l1_read_and_v3_arb_scans() -> None:
    pool0_addr = evm.STABLE_PEG_POOLS[0][1].lower()
    pool1_addr = evm.STABLE_PEG_POOLS[1][1].lower()
    usdc_hex = "0x" + evm.HYPEREVM_TOKENS["USDC"][0][2:].rjust(64, "0")
    sqrt_stable = int(math.sqrt(1.0012) * (1 << 96))
    slot0_stable = "0x" + hex(sqrt_stable)[2:].rjust(64, "0") + "0" * 64

    whype_hex = "0x" + evm.HYPEREVM_TOKENS["WHYPE"][0][2:].rjust(64, "0")
    usdt0_hex = "0x" + evm.HYPEREVM_TOKENS["USDT0"][0][2:].rjust(64, "0")
    sqrt_whype = int(math.sqrt(40.10 * 1e-12) * (1 << 96))
    slot0_whype = "0x" + hex(sqrt_whype)[2:].rjust(64, "0") + "0" * 64

    http_requests: list[int] = []

    def _handle_one(item: dict[str, Any]) -> dict[str, Any]:
        rpc_id = item["id"]
        method = item["method"]
        assert method == "eth_call"
        to = item["params"][0]["to"].lower()
        data = item["params"][0]["data"].lower()

        if to == pool0_addr:
            # Pool 0 has zero liquidity -> must fall through to pool 1 within the same batch!
            if data == evm.SEL_LIQUIDITY:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": "0x0"}
            if data == evm.SEL_SLOT0:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": slot0_stable}
            if data == evm.SEL_TOKEN0:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": usdc_hex}
        if to == pool1_addr:
            if data == evm.SEL_SLOT0:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": slot0_stable}
            if data == evm.SEL_LIQUIDITY:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": hex(10**15)}
            if data == evm.SEL_TOKEN0:
                return {"jsonrpc": "2.0", "id": rpc_id, "result": usdc_hex}
        if to == evm.PRECOMPILE_MARK_PX.lower():
            idx = int(data, 16)
            return {"jsonrpc": "2.0", "id": rpc_id, "result": hex((idx + 1) * 100_000)}
        if to == evm.PRECOMPILE_ORACLE_PX.lower():
            idx = int(data, 16)
            return {"jsonrpc": "2.0", "id": rpc_id, "result": hex((idx + 1) * 100_050)}
        if data == evm.SEL_SLOT0:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": slot0_whype}
        if data == evm.SEL_LIQUIDITY:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": hex(5 * 10**17)}
        if data == evm.SEL_TOKEN0:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": whype_hex}
        if data == evm.SEL_TOKEN1:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": usdt0_hex}
        return {"jsonrpc": "2.0", "id": rpc_id, "result": "0x0"}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert isinstance(body, list), "Expected batched JSON-RPC request"
        http_requests.append(len(body))
        # Reverse response order to prove ID mapping inside callers
        return httpx.Response(200, json=[_handle_one(item) for item in reversed(body)])

    perps = {
        "BTC": {"coin": "BTC", "asset_index": 0, "sz_decimals": 5, "mark_px": 10000.0, "mid_px": 10000.0},
        "ETH": {"coin": "ETH", "asset_index": 1, "sz_decimals": 4, "mark_px": 2000.0, "mid_px": 2000.0},
        "SOL": {"coin": "SOL", "asset_index": 2, "sz_decimals": 2, "mark_px": 30.0, "mid_px": 30.0},
        "HYPE": {"coin": "HYPE", "asset_index": 3, "sz_decimals": 2, "mark_px": 40.0, "mid_px": 40.0},
    }
    spots = {"HYPE": {"token": "HYPE", "pair": "@107", "mid_px": 40.0, "day_vol_usd": 10_000_000.0}}
    pools = (
        evm.PoolSpec("PRJX V3", "WHYPE/USDT0 5bp", "0xbd19e19e4b70eb7f248695a42208bc1edbbfb57d", "WHYPE", "USDT0", "HYPE", None, 5.0),
        evm.PoolSpec("HyperSwap V3", "WHYPE/USDT0 5bp", "0x337b56d87a6185cd46af3ac2cdf03cbc37070c30", "WHYPE", "USDT0", "HYPE", None, 5.0),
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        px, fee_bps, peg_name = evm.fetch_stable_peg_usdt0_per_usdc(client, rpc_url="https://mock-rpc.local/evm")
        l1_rows = evm.fetch_hyperevm_l1_read_precompiles(client, perps, rpc_url="https://mock-rpc.local/evm")
        arb_rows = evm.scan_hyperevm_vs_hypercore_arb(
            client, perps, spots, pools=pools, usdt0_per_usdc=px, rpc_url="https://mock-rpc.local/evm"
        )

    # Exactly 3 HTTP round-trips total: 1 for stable peg (6 calls), 1 for L1Read (8 calls), 1 for 2 V3 pools (8 calls)!
    assert http_requests == [6, 8, 8]
    assert px == pytest.approx(1.0012, abs=1e-4)
    assert fee_bps == 1.0
    assert peg_name == evm.STABLE_PEG_POOLS[1][0]
    assert [r.coin for r in l1_rows] == ["BTC", "ETH", "SOL", "HYPE"]
    assert len(arb_rows) == 2


def test_parallel_hlp_child_vault_fetch_concurrency_order_and_error_tolerance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oea.time, "sleep", lambda _s: None)
    child_addrs = ["0xchild_0", "0xchild_1", "0xchild_2", "0xchild_3"]
    # Earlier children sleep longer than later children to prove output preserves deterministic addr order!
    sleep_by_addr = {"0xchild_0": 0.08, "0xchild_1": 0.06, "0xchild_2": 0.04, "0xchild_3": 0.02}

    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def handler_ok(req: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        body = json.loads(req.content)
        if body.get("type") == "vaultDetails":
            return httpx.Response(
                200,
                json={
                    "portfolio": [
                        ["allTime", {"accountValueHistory": [[1, "155000000.0"]], "pnlHistory": [[1, "142000000.0"]]}]
                    ],
                    "relationship": {"data": {"childAddresses": child_addrs}},
                },
            )
        user = str(body.get("user"))
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            # Real sleep (not monkeypatched oea.time.sleep) so threads genuinely overlap
            threading.Event().wait(sleep_by_addr[user])
        finally:
            with lock:
                in_flight -= 1
        return httpx.Response(
            200,
            json={
                "childTag": user,
                "marginSummary": {"accountValue": "10000000.0"},
                "assetPositions": [],
            },
        )

    t0 = time.perf_counter()
    with httpx.Client(transport=httpx.MockTransport(handler_ok)) as client:
        states, tvl, cum_pnl = oea.fetch_hlp_vault_telemetry(client, vault_address="0xhlp", max_workers=4)
    elapsed_s = time.perf_counter() - t0

    assert max_in_flight >= 2, f"Expected parallel HLP child fetches, saw max_in_flight={max_in_flight}"
    assert elapsed_s < 0.18, f"Expected parallel wall time < 0.18s (sequential sum=0.20s), got {elapsed_s:.3f}s"
    assert [s["childTag"] for s in states] == child_addrs
    assert tvl == pytest.approx(155_000_000.0)
    assert cum_pnl == pytest.approx(142_000_000.0)

    # Error tolerance on one failing child vault (raises transport error) -> no crash, fail-closed empty states
    def handler_one_fail(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if body.get("type") == "vaultDetails":
            return httpx.Response(
                200,
                json={
                    "portfolio": [
                        ["allTime", {"accountValueHistory": [[1, "155000000.0"]], "pnlHistory": [[1, "142000000.0"]]}]
                    ],
                    "relationship": {"data": {"childAddresses": child_addrs}},
                },
            )
        user = str(body.get("user"))
        if user == "0xchild_2":
            raise httpx.ConnectError("simulated child vault failure")
        return httpx.Response(
            200,
            json={"childTag": user, "marginSummary": {"accountValue": "10000000.0"}, "assetPositions": []},
        )

    with httpx.Client(transport=httpx.MockTransport(handler_one_fail)) as client:
        states_fail, tvl_fail, cum_pnl_fail = oea.fetch_hlp_vault_telemetry(
            client, vault_address="0xhlp", max_workers=4
        )

    assert states_fail == []
    assert tvl_fail == pytest.approx(155_000_000.0)
    assert cum_pnl_fail == pytest.approx(142_000_000.0)


def test_onchain_event_tick_reuses_fresh_hyperevm_snapshot_and_rejects_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ms = int(time.time() * 1000)
    state_dir = tmp_path / "hl_onchain_events"
    evm_dir = tmp_path / "hl_hyperevm_defi"
    evm_dir.mkdir(parents=True)

    snap = evm.HyperEVMDefiSnapshot(
        observed_at_ms=now_ms - 30_000,
        chain=evm.HyperEVMChainHealth(
            chain_id=999,
            block_number=55_000_000,
            gas_price_gwei=0.1,
            rpc_latency_ms=42.0,
            l1_block_number=1_240_000_000,
            usdt0_per_usdc=1.001,
            usdt0_peg_discount_bps=10.0,
            stable_peg_source="PRJX V3 USDC/USDT0 1bp",
        ),
        l1_read_oracles=[evm.L1ReadOracleRow("BTC", 0, 100_000.0, 100_005.0, 100_000.0, 0.5)],
        evm_arb=[
            evm.EvmPoolArbOpportunity(
                dex="PRJX V3",
                label="WHYPE/USDC 5bp",
                pool_address="0x6c9a",
                evm_price=35.50,
                core_ref_price=35.40,
                gross_spread_bps=28.25,
                peg_adjusted_spread_bps=28.25,
                pool_fee_bps=5.0,
                core_fee_bps=4.5,
                stable_leg_fee_bps=0.0,
                net_arb_bps=18.75,
                direction="Buy Core → Sell EVM",
                active_liquidity_raw=10**18,
                virtual_depth_usd=5_000_000.0,
                slippage_5k_bps=1.0,
                slippage_25k_bps=4.0,
                slippage_100k_bps=15.0,
                net_arb_25k_bps=14.75,
                executable=True,
            )
        ],
        spot_perp_basis=[],
        vaults=[],
        extreme_funding=[],
    )
    snap_path = evm_dir / "snapshot.json"
    snap_path.write_text(json.dumps(snap.to_dict()), encoding="utf-8")

    live_calls = 0

    def _live_scan(*_a: Any, **_kw: Any) -> evm.HyperEVMDefiSnapshot:
        nonlocal live_calls
        live_calls += 1
        return snap

    monkeypatch.setattr(oea.evm, "run_hyperevm_defi_scan", _live_scan)
    liq_snap = liq.LiquidationAndFundingAlphaSnapshot(now_ms, 10, 5, 0, [], [])

    # 1. Fresh snapshot (< 300s) -> reused with ZERO live HyperEVM scan calls!
    res_cached = oea.run_onchain_event_tick(
        state_dir=state_dir,
        now_ms=now_ms,
        liq_snap=liq_snap,
        hlp_child_states=[],
        hlp_tvl_usd=150_000_000.0,
        mark_prices={"BTC": 100_000.0},
        perps_raw={},
    )
    assert live_calls == 0
    assert len(res_cached["h4_events"]) == 1
    assert res_cached["h4_events"][0]["pool"] == "WHYPE/USDC 5bp"
    assert res_cached["h4_events"][0]["l1read_max_drift_bps"] == pytest.approx(0.5)

    # 2. force_live_evm=True bypasses fresh snapshot and runs live scan
    oea.run_onchain_event_tick(
        state_dir=state_dir,
        now_ms=now_ms,
        liq_snap=liq_snap,
        hlp_child_states=[],
        hlp_tvl_usd=150_000_000.0,
        mark_prices={"BTC": 100_000.0},
        perps_raw={},
        force_live_evm=True,
    )
    assert live_calls == 1

    # 3. Stale snapshot (mtime > 300s old) is ignored and falls back to live scan
    old_mtime = time.time() - 600.0
    os.utime(snap_path, (old_mtime, old_mtime))
    oea.run_onchain_event_tick(
        state_dir=state_dir,
        now_ms=now_ms,
        liq_snap=liq_snap,
        hlp_child_states=[],
        hlp_tvl_usd=150_000_000.0,
        mark_prices={"BTC": 100_000.0},
        perps_raw={},
    )
    assert live_calls == 2
