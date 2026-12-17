"""Testnet ALO entry floors read 24h volume / OI from Mainnet, everything else from Testnet.

Regression for 2026-12-01..17: the $50M volume / $15M OI floors were checked against Testnet
contexts (BTC ~$1.9M volume, ETH ~$1.1M), so every coin was ``toxic_asset_blocked`` and the
executor placed no order for 16 days.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.risk import RiskLimits, toxic_asset_blocked_coins
from scripts.analytics import run_hl_testnet_executor as runner


def _ctx(*, vol: float, oi: float, premium_bps: float = 0.0, px: float = 100.0) -> risk.AssetCtx:
    return risk.AssetCtx(
        mark_px=px,
        oracle_px=px,
        funding_apr_pct=10.9,
        premium_bps=premium_bps,
        day_ntl_vlm_usd=vol,
        open_interest_usd=oi,
    )


# Testnet and Mainnet contexts as observed on 2026-12-17.
TESTNET = {
    "BTC": _ctx(vol=1.9e6, oi=2.81e6, premium_bps=126.8),
    "ETH": _ctx(vol=1.07e6, oi=0.93e6, premium_bps=8.5),
    "TESTONLY": _ctx(vol=5e6, oi=5e6),
}
MAINNET = {
    "BTC": _ctx(vol=2.0e9, oi=3.0e9, premium_bps=0.3),
    "ETH": _ctx(vol=1.5e9, oi=2.0e9, premium_bps=-0.2),
}
LIMITS = RiskLimits(max_abs_premium_bps=25.0, min_entry_day_vol_usd=50e6, min_entry_oi_usd=15e6)


def test_overlay_takes_volume_and_oi_from_mainnet_and_keeps_testnet_prices() -> None:
    out = risk.overlay_mainnet_liquidity(TESTNET, MAINNET)
    assert out["ETH"].day_ntl_vlm_usd == pytest.approx(1.5e9)
    assert out["ETH"].open_interest_usd == pytest.approx(2.0e9)
    # The book the orders hit stays Testnet.
    assert out["BTC"].premium_bps == pytest.approx(126.8)
    assert out["ETH"].mark_px == TESTNET["ETH"].mark_px
    assert out["ETH"].funding_apr_pct == TESTNET["ETH"].funding_apr_pct
    # Not listed on Mainnet -> no liquidity evidence -> fail-closed.
    assert out["TESTONLY"].day_ntl_vlm_usd == 0.0
    assert out["TESTONLY"].open_interest_usd == 0.0


def test_toxic_filter_blocks_everything_on_testnet_numbers_but_not_on_mainnet_ones() -> None:
    assert toxic_asset_blocked_coins(TESTNET, TESTNET, LIMITS) == {"BTC", "ETH", "TESTONLY"}
    overlaid = risk.overlay_mainnet_liquidity(TESTNET, MAINNET)
    # BTC still fails the Testnet premium guard; ETH is liquid and its Testnet book is near oracle.
    assert toxic_asset_blocked_coins(overlaid, overlaid, LIMITS) == {"BTC", "TESTONLY"}


def test_fetch_mainnet_asset_ctxs_reads_public_info_only() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = [
            {"universe": [{"name": "ETH"}]},
            [{"markPx": "3000", "oraclePx": "3000", "funding": "0", "dayNtlVlm": "1.5e9", "openInterest": "500000"}],
        ]
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ctxs = risk.fetch_mainnet_asset_ctxs(client)
    assert [str(r.url) for r in seen] == ["https://api.hyperliquid.xyz/info"]
    assert json.loads(seen[0].content) == {"type": "metaAndAssetCtxs"}
    assert ctxs["ETH"].day_ntl_vlm_usd == pytest.approx(1.5e9)
    assert ctxs["ETH"].open_interest_usd == pytest.approx(1.5e9)


def _run_cli(tmp_path: Path, mainnet_fetch) -> dict:
    coins = ["BTC", "ETH"]
    now_ms = int(time.time() * 1000)
    bbo = {c: (99.98, 100.02, now_ms) for c in coins}
    with (
        patch.object(ex, "fetch_testnet_meta", return_value={c: ex.AssetSpec(coin=c, sz_decimals=3, max_leverage=10) for c in coins}),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(bbo, {c: (100_000.0, 100_000.0) for c in coins})),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={c: 10.9 for c in coins}),
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value={c: TESTNET[c] for c in coins}),
        patch.object(runner.risk, "fetch_mainnet_asset_ctxs", side_effect=mainnet_fetch),
    ):
        res = CliRunner().invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.05,ETH=-0.05",
                "--allow-coins",
                "*",
                "--simulated-equity-usd",
                "10000",
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--onchain-events-json",
                str(tmp_path / "missing_onchain.json"),
            ],
        )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    payload["_stderr"] = res.stderr
    return payload


def test_runner_checks_liquidity_floors_against_mainnet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "mainnet")
    payload = _run_cli(tmp_path, lambda _client: MAINNET)
    assert "ETH" not in payload["toxic_asset_blocked_coins"]
    assert "BTC" in payload["toxic_asset_blocked_coins"]  # Testnet premium 127 bps > 25 bps


def test_runner_stays_blocked_when_mainnet_read_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "mainnet")

    def boom(_client):
        raise httpx.ConnectError("mainnet down")

    payload = _run_cli(tmp_path, boom)
    assert set(payload["toxic_asset_blocked_coins"]) == {"BTC", "ETH"}
    assert "mainnet liquidity read failed" in payload["_stderr"]


def test_runner_testnet_source_skips_mainnet_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "testnet")

    def must_not_run(_client):
        raise AssertionError("mainnet read with HL_TESTNET_LIQUIDITY_CTX_SOURCE=testnet")

    payload = _run_cli(tmp_path, must_not_run)
    assert set(payload["toxic_asset_blocked_coins"]) == {"BTC", "ETH"}
