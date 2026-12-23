"""Regression tests for DefiLlama Pro API routing and HyperEVM borrow slugs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import yaml

from hl_quant import hl_hyperevm_yield_stack as hys
from hl_quant.alpha.forward_paper import market_feeds as mf
from hl_quant.data.borrow_rates_public import fetch_defillama_borrow_rates
from hl_quant.data.defillama import (
    DEFILLAMA_API_KEY_ENV,
    DEFILLAMA_BORROW_POOLS_URL,
    DEFILLAMA_LEND_BORROW_URL,
    DEFILLAMA_POOLS_URL,
    resolve_defillama_request,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resolve_defillama_request_free_vs_pro_and_no_key_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFILLAMA_API_KEY_ENV, raising=False)
    assert resolve_defillama_request(DEFILLAMA_POOLS_URL) == (DEFILLAMA_POOLS_URL, {})
    assert resolve_defillama_request(DEFILLAMA_BORROW_POOLS_URL) == (DEFILLAMA_BORROW_POOLS_URL, {})
    assert resolve_defillama_request(DEFILLAMA_LEND_BORROW_URL) == (DEFILLAMA_LEND_BORROW_URL, {})

    monkeypatch.setenv(DEFILLAMA_API_KEY_ENV, "   ")
    assert resolve_defillama_request(DEFILLAMA_POOLS_URL) == (DEFILLAMA_POOLS_URL, {})

    secret_key = "llama_test_key_123"
    monkeypatch.setenv(DEFILLAMA_API_KEY_ENV, f"  {secret_key}  ")

    url_pools, hdr_pools = resolve_defillama_request(DEFILLAMA_POOLS_URL)
    assert url_pools == "https://pro-api.llama.fi/yields/v1/pools"
    assert hdr_pools == {"x-api-key": secret_key}
    assert secret_key not in url_pools

    url_borrow, hdr_borrow = resolve_defillama_request(DEFILLAMA_BORROW_POOLS_URL)
    assert url_borrow == "https://pro-api.llama.fi/yields/v1/poolsBorrow"
    assert hdr_borrow == {"x-api-key": secret_key}
    assert secret_key not in url_borrow

    url_lb, hdr_lb = resolve_defillama_request(DEFILLAMA_LEND_BORROW_URL)
    assert url_lb == "https://pro-api.llama.fi/yields/v1/poolsBorrow"
    assert hdr_lb == {"x-api-key": secret_key}
    assert secret_key not in url_lb

    # Query strings preserved without injecting the API key
    url_q, hdr_q = resolve_defillama_request(f"{DEFILLAMA_POOLS_URL}?chain=Hyperliquid")
    assert url_q == "https://pro-api.llama.fi/yields/v1/pools?chain=Hyperliquid"
    assert hdr_q == {"x-api-key": secret_key}

    # Direct pro-api URL preserves URL and attaches header
    direct_pro = "https://pro-api.llama.fi/yields/v1/pools"
    assert resolve_defillama_request(direct_pro) == (direct_pro, {"x-api-key": secret_key})

    # Never leak API key to non-DefiLlama hosts, plain HTTP, or unmapped paths
    assert resolve_defillama_request("https://example.com/pools") == ("https://example.com/pools", {})
    assert resolve_defillama_request("http://yields.llama.fi/pools") == ("http://yields.llama.fi/pools", {})
    assert resolve_defillama_request("https://yields.llama.fi/unknown") == ("https://yields.llama.fi/unknown", {})


def test_fetch_defillama_borrow_rates_matches_live_hyperevm_slugs_and_pro_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "llama_borrow_key"
    monkeypatch.setenv(DEFILLAMA_API_KEY_ENV, secret_key)
    seen: list[tuple[str, str | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("x-api-key")))
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "project": "hyperlend-pooled",
                        "symbol": "USDC",
                        "apyBaseBorrow": 5.2,
                        "apyBase": 3.1,
                        "totalSupplyUsd": 10_000_000.0,
                        "totalBorrowUsd": 6_000_000.0,
                    },
                    {
                        "project": "felix-cdp",
                        "symbol": "FEUSD",
                        "apyBaseBorrow": 6.4,
                        "apyBase": 4.0,
                        "totalSupplyUsd": 8_000_000.0,
                        "totalBorrowUsd": 4_000_000.0,
                    },
                    {
                        "project": "hypurrfi-pooled",
                        "symbol": "USDT0",
                        "apyBaseBorrow": 5.8,
                        "apyBase": 3.5,
                        "totalSupplyUsd": 5_000_000.0,
                        "totalBorrowUsd": 2_500_000.0,
                    },
                    {
                        "project": "morpho-blue",
                        "symbol": "WHYPE",
                        "apyBaseBorrow": 4.9,
                        "apyBase": 2.2,
                        "totalSupplyUsd": 7_000_000.0,
                        "totalBorrowUsd": 3_000_000.0,
                    },
                    {
                        "project": "aave-v3",
                        "symbol": "WETH",
                        "apyBaseBorrow": 2.7,
                        "apyBase": 1.6,
                        "totalSupplyUsd": 50_000_000.0,
                        "totalBorrowUsd": 20_000_000.0,
                    },
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = fetch_defillama_borrow_rates(client, now_ms=1_770_000_000_000)

    assert seen == [("https://pro-api.llama.fi/yields/v1/poolsBorrow", secret_key)]
    assert res["USDC"].source == "defillama:hyperlend-pooled"
    assert res["FEUSD"].source == "defillama:felix-cdp"
    assert res["USDT0"].source == "defillama:hypurrfi-pooled"
    assert res["WHYPE"].source == "defillama:morpho-blue"
    assert res["WETH"].source == "defillama:aave-v3"


def test_fetch_hyperevm_yield_inputs_routes_to_pro_api_with_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "llama_yield_key"
    monkeypatch.setenv(DEFILLAMA_API_KEY_ENV, secret_key)
    seen_llama: list[tuple[str, str | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "llama.fi" in url:
            seen_llama.append((url, request.headers.get("x-api-key")))
        if "api.hyperliquid.xyz/info" in url:
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "HYPE"}]},
                    [{"markPx": "32.0", "funding": str(0.06 / 8760.0)}],
                ],
            )
        if url == "https://pro-api.llama.fi/yields/v1/pools":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "pool": "p-khype",
                            "chain": "Hyperliquid L1",
                            "project": "kinetiq-khype",
                            "symbol": "KHYPE",
                            "tvlUsd": 200_000_000.0,
                            "apy": 2.2,
                        },
                        {
                            "pool": "p-hlend-usdc",
                            "chain": "Hyperliquid L1",
                            "project": "hyperlend-pooled",
                            "symbol": "USDC",
                            "tvlUsd": 15_000_000.0,
                            "apy": 5.0,
                        },
                        {
                            "pool": "p-hlp",
                            "chain": "Hyperliquid L1",
                            "project": "hyperliquid-hlp",
                            "symbol": "HLP",
                            "tvlUsd": 150_000_000.0,
                            "apy": 12.0,
                        },
                    ]
                },
            )
        if url == "https://pro-api.llama.fi/yields/v1/poolsBorrow":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "pool": "p-hlend-usdc",
                            "apyBaseBorrow": 6.5,
                            "apyRewardBorrow": 0.0,
                            "totalSupplyUsd": 15_000_000.0,
                            "totalBorrowUsd": 13_650_000.0,
                        }
                    ],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)

    assert seen_llama == [
        ("https://pro-api.llama.fi/yields/v1/pools", secret_key),
        ("https://pro-api.llama.fi/yields/v1/poolsBorrow", secret_key),
    ]
    assert inp.khype_apy_pct == pytest.approx(2.2)
    assert inp.hyperlend_usdc_utilization_pct == pytest.approx(91.0)
    assert inp.hyperlend_usdc_utilization_gated is True
    assert inp.khype_borrow_pool_unavailable is True


def test_fetch_lst_carry_snapshot_routes_to_pro_api_with_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "llama_lst_key"
    monkeypatch.setenv(DEFILLAMA_API_KEY_ENV, secret_key)
    seen: list[tuple[str, str | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("x-api-key")))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"project": "binance-staked-eth", "symbol": "WBETH", "apy": 3.4},
                    {"project": "binance-staked-sol", "symbol": "BNSOL", "apy": 6.8},
                ]
            },
        )

    def _mock_make_client(**kwargs: object) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(_handler))

    monkeypatch.setattr(mf, "make_client", _mock_make_client)

    apy = mf.fetch_lst_carry_snapshot(tmp_path, now_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))
    assert seen == [("https://pro-api.llama.fi/yields/v1/pools", secret_key)]
    assert apy["ETH"] == pytest.approx(0.034)
    assert apy["SOL"] == pytest.approx(0.068)


def test_dokploy_compose_forwards_defillama_api_key_only_to_worker() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    worker_env = compose["services"]["worker"]["environment"]
    backend_env = compose["services"]["backend"]["environment"]
    assert worker_env.get("DEFILLAMA_API_KEY") == "${DEFILLAMA_API_KEY:-}"
    assert "DEFILLAMA_API_KEY" not in backend_env
