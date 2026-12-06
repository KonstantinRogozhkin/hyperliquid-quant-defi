from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_hyperevm_defi as defi
from hl_quant import hl_testnet_executor as ex


def _load_script_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_toxic_asset_blocked_coins_enforces_limits_blocked_coins_even_with_zero_thresholds():
    limits = ex.RiskLimits(
        blocked_coins=("wlfi",),
        max_abs_funding_apr_pct=0.0,
        max_abs_premium_bps=0.0,
        min_entry_day_vol_usd=0.0,
        min_entry_oi_usd=0.0,
    )
    blocked = ex.toxic_asset_blocked_coins(["BTC", "WLFI", "ETH"], None, limits)
    assert blocked == {"WLFI"}


def test_run_hl_testnet_executor_defaults_vol_50m_and_blocked_wlfi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mod = _load_script_module("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor")
    captured: dict[str, object] = {}

    monkeypatch.delenv("HL_TESTNET_MIN_ENTRY_DAY_VOL_USD", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(mod, "_load_dotenv", lambda _path: None)

    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=20, only_isolated=False),
            "WLFI": ex.AssetSpec(coin="WLFI", sz_decimals=1, max_leverage=5, only_isolated=False),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, _coins, open_orders=None: ({"BTC": (60000.0, 60001.0, 1000)}, {"BTC": (50_000.0, 50_000.0)}),
    )
    monkeypatch.setattr(mod.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    def fake_execute_rebalance_cycle(*args, **kwargs):
        captured["limits"] = kwargs["limits"]
        return {
            "status": "dry_run",
            "equity_usd": 10_000.0,
            "free_margin_usd": 10_000.0,
            "target_weights": {},
            "orders": [],
            "results": [],
        }

    monkeypatch.setattr(ex, "execute_rebalance_cycle", fake_execute_rebalance_cycle)

    runner = CliRunner()
    res = runner.invoke(
        mod.app,
        [
            "--targets",
            "BTC=0.10",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm_audit.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    limits = captured["limits"]
    assert isinstance(limits, ex.RiskLimits)
    assert limits.min_entry_day_vol_usd == 50_000_000.0
    assert limits.blocked_coins == ex.DEFAULT_TESTNET_BLOCKED_COINS


def test_run_hl_testnet_executor_blocked_coins_env_and_cli_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mod = _load_script_module("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_override")
    captured: dict[str, object] = {}

    monkeypatch.setenv("HL_TESTNET_BLOCKED_COINS", "WLFI, PUMP")
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(mod, "_load_dotenv", lambda _path: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {"BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=20, only_isolated=False)},
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, _coins, open_orders=None: ({"BTC": (60000.0, 60001.0, 1000)}, {"BTC": (50_000.0, 50_000.0)}),
    )
    monkeypatch.setattr(mod.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})
    monkeypatch.setattr(
        ex,
        "execute_rebalance_cycle",
        lambda *args, **kwargs: captured.update({"limits": kwargs["limits"]})
        or {"status": "dry_run", "equity_usd": 10_000.0, "free_margin_usd": 10_000.0, "target_weights": {}, "orders": [], "results": []},
    )

    runner = CliRunner()
    res = runner.invoke(
        mod.app,
        [
            "--targets",
            "BTC=0.10",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm_audit.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["limits"].blocked_coins == ("WLFI", "PUMP")

    res_none = runner.invoke(
        mod.app,
        [
            "--targets",
            "BTC=0.10",
            "--blocked-coins",
            "NONE",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm_audit.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_none.exit_code == 0, res_none.output
    assert captured["limits"].blocked_coins == ()


def test_resolve_hyperevm_rpc_url_picks_fastest_and_skips_errors(monkeypatch: pytest.MonkeyPatch):
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen_urls.append(url)
        body = json.loads(req.content)
        assert body["method"] == "eth_blockNumber"
        if "broken.rpc" in url:
            return httpx.Response(503, text="unavailable")
        if "slow.rpc" in url:
            time.sleep(0.03)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x10"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x11"})

    monkeypatch.setenv(
        "HL_HYPEREVM_RPC_URLS",
        "https://broken.rpc/evm, https://slow.rpc/evm, https://fast.rpc/evm, https://fast.rpc/evm",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        best_url, best_ms = defi.resolve_hyperevm_rpc_url(client, primary_url="https://slow.rpc/evm")

    assert best_url == "https://fast.rpc/evm"
    assert best_ms >= 0.0
    assert seen_urls == ["https://broken.rpc/evm", "https://slow.rpc/evm", "https://fast.rpc/evm"]


def test_run_hyperevm_defi_scan_wires_rpc_urls_and_max_arb_latency_env(monkeypatch: pytest.MonkeyPatch):
    rpc_calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == defi.HYPERCORE_INFO_URL:
            body = json.loads(req.content)
            t = body.get("type")
            if t == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": []}, []])
            if t == "spotMetaAndAssetCtxs":
                return httpx.Response(200, json=[{"tokens": [], "universe": []}, []])
            if t == "vaultDetails":
                return httpx.Response(200, json={})
            return httpx.Response(200, json=[])

        rpc_calls.append(url)
        body = json.loads(req.content)
        m = body["method"]
        if "slow.rpc" in url and m == "eth_blockNumber":
            time.sleep(0.025)
        if m == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x3e7"})
        if m == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x100"})
        if m == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x5f5e100"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

    monkeypatch.setenv("HL_HYPEREVM_RPC_URLS", "https://fast.rpc/evm,https://slow.rpc/evm")
    monkeypatch.setenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", "500.0")
    monkeypatch.setattr(defi, "DEFAULT_HYPEREVM_POOLS", ())
    monkeypatch.setattr(defi, "fetch_hl_vault_intelligence", lambda _c, info_url="": [])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        snap = defi.run_hyperevm_defi_scan(client, rpc_url="https://slow.rpc/evm")

    assert snap.spot_arb_skipped_reason is None
    # After the initial probe (1 call to fast, 1 call to slow), all scan RPCs must use fast.rpc
    assert rpc_calls.count("https://slow.rpc/evm") == 1
    assert rpc_calls.count("https://fast.rpc/evm") > 1

    # Lowering HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS below observed latency skips spot arb
    monkeypatch.setenv("HL_HYPEREVM_RPC_URLS", "https://slow.rpc/evm")
    monkeypatch.setenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", "10.0")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        snap_skipped = defi.run_hyperevm_defi_scan(client, rpc_url="https://slow.rpc/evm")
    assert snap_skipped.spot_arb_skipped_reason == "high_rpc_latency"
