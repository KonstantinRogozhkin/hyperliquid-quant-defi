"""Регрессии аудита 24 декабря: API, планировщик, хранилище и инфраструктура (12.md, 13.md, 21.md)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import live_desk as ld
from hl_quant.api import fanout_limits
from hl_quant.api import live_arb_service as las
from hl_quant.api.app import create_app
from hl_quant.api.live_service_base import _parse_spot_px_map
from hl_quant.api.siwe_auth import AuthError, SiweAuthManager

ROOT = Path(__file__).resolve().parents[1]
ADDR = "0x1111111111111111111111111111111111111111"
WEIGHTS = {"clearinghouseState": 2, "spotClearinghouseState": 2}  # any other /info call weighs 20


# --------------------------------------------------------------------------- live account


class _Exchange:
    """Fake ``/info``: the main dex plus builder dexes ``xyz`` (position + order) and ``flx`` (idle)."""

    def __init__(self, *, abstraction: str = "default", main_equity: str = "1000.0") -> None:
        self.abstraction = abstraction
        self.main_equity = main_equity
        self.calls: Counter[tuple[str, str]] = Counter()
        self.weight = 0
        self.fail: set[tuple[str, str]] = set()
        self.spot_hold = "0.0"
        self.idle_orders: list[dict[str, Any]] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        kind, dex = str(body["type"]), str(body.get("dex") or "")
        self.calls[(kind, dex)] += 1
        self.weight += WEIGHTS.get(kind, 20)
        if (kind, dex) in self.fail:
            return httpx.Response(503)
        return httpx.Response(200, json=self._answer(kind, dex))

    def _answer(self, kind: str, dex: str) -> Any:
        if kind == "perpDexs":
            return [None, {"name": "xyz"}, {"name": "flx"}]
        if kind == "clearinghouseState":
            if dex == "xyz":
                return {
                    "marginSummary": {"accountValue": "300.0", "totalMarginUsed": "50.0", "totalNtlPos": "500.0"},
                    "crossMaintenanceMarginUsed": "10.0",
                    "withdrawable": "250.0",
                    "assetPositions": [
                        {
                            "position": {
                                "coin": "xyz:NVDA",
                                "szi": "-2.5",
                                "entryPx": "210.0",
                                "positionValue": "500.0",
                                "marginUsed": "50.0",
                                "unrealizedPnl": "25.0",
                            }
                        }
                    ],
                }
            equity = "0.0" if dex else self.main_equity
            return {
                "marginSummary": {"accountValue": equity, "totalMarginUsed": "0.0", "totalNtlPos": "0.0"},
                "crossMaintenanceMarginUsed": "0.0",
                "withdrawable": equity,
                "assetPositions": [],
            }
        if kind == "spotClearinghouseState":
            return {"balances": [{"coin": "USDC", "total": "100.0", "hold": self.spot_hold}]}
        if kind == "frontendOpenOrders":
            order = {"side": "B", "limitPx": "190.0", "sz": "1.0", "origSz": "1.0", "tif": "Alo", "timestamp": 1}
            if dex == "xyz":
                return [{**order, "coin": "xyz:NVDA", "oid": 7}]
            return self.idle_orders if dex else [{**order, "coin": "ETH", "oid": 5}]
        if kind == "metaAndAssetCtxs":
            name = "xyz:NVDA" if dex else "ETH"
            return [{"universe": [{"name": name}]}, [{"markPx": "200.0", "oraclePx": "199.0", "funding": "0.0001"}]]
        if kind == "userAbstraction":
            return self.abstraction
        return []

    def service(self) -> ld.LiveDeskService:
        return ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(self)))


def test_spot_price_is_joined_by_pair_name_not_by_index() -> None:
    payload = [
        {
            "tokens": [{"index": 0, "name": "USDC"}, {"index": 2, "name": "UBTC"}, {"index": 3, "name": "HYPE"}],
            "universe": [{"name": "@107", "tokens": [3, 0]}, {"name": "@142", "tokens": [2, 0]}],
        },
        [
            {"coin": "@3", "midPx": "0.001"},  # delisted: present in ctxs only
            {"coin": "@107", "midPx": "30"},
            {"coin": "@142", "midPx": "90000"},
        ],
    ]
    px = _parse_spot_px_map(payload)
    assert px["HYPE"] == 30.0
    assert px["UBTC"] == 90_000.0


def test_live_account_includes_hip3_positions_orders_and_equity() -> None:
    exchange = _Exchange()
    svc = exchange.service()
    try:
        out = svc.get_live_account(ADDR)
    finally:
        svc.close()
    assert out["degraded_sections"] == []
    assert out["hip3_active_dexes"] == ["xyz"]
    pos = out["positions"][0]
    assert (pos["coin"], pos["side"], pos["mark_px"]) == ("xyz:NVDA", "SHORT", 200.0)
    assert pos["funding_apr_pct"] == pytest.approx(87.6)
    assert {o["coin"] for o in out["open_orders"]} == {"ETH", "xyz:NVDA"}
    summary = out["summary"]
    assert summary["raw_perp_account_value_usd"] == 1000.0
    assert summary["hip3_account_value_usd"] == 300.0
    assert summary["perp_equity_usd"] == 1300.0
    assert summary["total_net_worth_usd"] == 1400.0  # 1000 main + 300 xyz + 100 spot
    assert summary["margin_used_usd"] == 50.0
    assert summary["gross_notional_usd"] == 500.0
    assert summary["net_delta_usd"] == -500.0
    assert summary["open_orders_count"] == 2


def test_unified_account_does_not_count_hip3_equity_twice() -> None:
    exchange = _Exchange(abstraction="unifiedAccount", main_equity="0.0")
    svc = exchange.service()
    try:
        out = svc.get_live_account(ADDR)
    finally:
        svc.close()
    assert out["positions"][0]["coin"] == "xyz:NVDA"
    assert out["summary"]["total_net_worth_usd"] == 100.0  # the spot balance backs every dex


def test_unified_account_finds_a_resting_order_on_an_idle_hip3_dex() -> None:
    exchange = _Exchange(abstraction="unifiedAccount", main_equity="0.0")
    exchange.spot_hold = "10.0"
    exchange.idle_orders = [{"coin": "TSLA", "oid": 9, "side": "B", "limitPx": "10", "sz": "1", "timestamp": 2}]
    svc = exchange.service()
    try:
        out = svc.get_live_account(ADDR)
    finally:
        svc.close()
    assert "flx:TSLA" in {o["coin"] for o in out["open_orders"]}


@pytest.mark.parametrize(
    ("failing", "section"),
    [
        (("perpDexs", ""), "hip3"),
        (("clearinghouseState", "xyz"), "hip3"),
        (("frontendOpenOrders", "xyz"), "hip3_orders"),
    ],
)
def test_unreadable_hip3_account_is_reported_not_silently_dropped(failing: tuple[str, str], section: str) -> None:
    exchange = _Exchange()
    exchange.fail.add(failing)
    svc = exchange.service()
    try:
        out = svc.get_live_account(ADDR)
        assert section in out["degraded_sections"]
        assert out["summary"]["open_orders_count"] is None
        if section == "hip3":
            assert out["summary"]["total_net_worth_usd"] is None
            assert out["summary"]["hip3_account_value_usd"] is None
        exchange.fail.clear()
        healed = svc.get_live_account(ADDR)  # a degraded snapshot is not cached
    finally:
        svc.close()
    assert healed["degraded_sections"] == []
    assert healed["summary"]["total_net_worth_usd"] == 1400.0


def test_open_wallet_page_spends_a_fraction_of_the_hyperliquid_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Опрос раз в 4 с при TTL 4 с и задержке биржи 0.5 с: 1 015 веса в минуту до исправления, лимит 1 200."""
    clock = {"t": 1_000.0}
    monkeypatch.setattr(ld.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)
    exchange = _Exchange()
    svc = exchange.service()
    try:
        minutes = 5
        for _ in range(minutes * 60 // 4):
            before = clock["t"]
            if not svc.get_live_account(ADDR)["cache_hit"]:
                clock["t"] = before + 0.5
                # Entries written by this snapshot carry the post-fetch time, as on the real clock.
                key = f"acct:mainnet:{ADDR}"
                svc._cache[key] = (clock["t"], svc._cache[key][1])
            clock["t"] = before + 4.0
    finally:
        svc.close()
    assert exchange.weight / minutes < 550
    # Rarely changing sections: once a minute instead of once per snapshot; the dex list only once.
    for kind in ("subAccounts", "userVaultEquities", "userAbstraction"):
        assert exchange.calls[(kind, "")] <= minutes + 1
    assert exchange.calls[("clearinghouseState", "flx")] <= minutes + 1
    assert exchange.calls[("perpDexs", "")] == 1
    # The account itself and the dex with a position stay live.
    assert exchange.calls[("clearinghouseState", "xyz")] == exchange.calls[("clearinghouseState", "")] >= 30


# --------------------------------------------------------------------------- arb spreads


def test_spread_history_keeps_every_pair_of_an_all_pairs_scan() -> None:
    svc = ld.LiveDeskService(http_client=httpx.Client())
    try:
        for _ in range(3):
            ticks = [svc._record_spread_tick(f"C{i}", "a:b", True, 20.0) for i in range(4_000)]
        assert {streak for streak, _ in ticks} == {3}
    finally:
        svc.close()


def test_spread_history_evicts_the_least_recently_seen_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(las, "MAX_SPREAD_HISTORY_PAIRS", 2)
    svc = ld.LiveDeskService(http_client=httpx.Client())
    try:
        for coin in ("OLD", "NEW", "OLD", "EXTRA"):
            svc._record_spread_tick(coin, "okx", True, 20.0)
        assert set(svc._spread_history) == {("OLD", "okx"), ("EXTRA", "okx")}
    finally:
        svc.close()


def test_background_refresh_does_not_wait_for_a_venue_on_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    def quotes(venue: str) -> dict[str, cds.DexMarketQuote]:
        return {
            "BTC": cds.DexMarketQuote(
                dex=venue, coin="BTC", raw_symbol="BTC", mark_px=10.0, funding_rate_h=1e-5, funding_apr_pct=8.76,
                day_vol_usd=1e7, oi_usd=1e7, spread_bps=None,
            )
        }

    def slow(_c: Any) -> dict[str, cds.DexMarketQuote]:
        time.sleep(0.6)
        return quotes("phemex")

    svc = ld.LiveDeskService(arb_deadline_s=0.3)
    monkeypatch.setattr(
        svc,
        "_venue_fetchers",
        lambda: {"hyperliquid": lambda _c: quotes("hyperliquid"), "okx": lambda _c: quotes("okx"), "phemex": slow},
    )
    try:
        svc.get_live_arb_spreads(min_day_vol_usd=0.0)
        assert "phemex" in svc._venue_slow_until
        time.sleep(0.5)  # the late answer arrives, but the venue is still slower than the deadline
        svc._cache.clear()
        started = time.monotonic()
        svc.get_live_arb_spreads(min_day_vol_usd=0.0, force=True, background=True)
        assert time.monotonic() - started < 0.25
    finally:
        svc.close()


# --------------------------------------------------------------------------- history routes


def _history_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Counter[str], warning: str) -> TestClient:
    from hl_quant.api import app as api_app

    def scanner(_root: Path, _kind: str, base: str, **_kw: Any) -> dict[str, Any]:
        calls["scanner"] += 1
        return {"base_symbol": base, "warnings": [warning] if warning else []}

    def position(_root: Path, _sid: str, sym: str, **_kw: Any) -> dict[str, Any]:
        calls["position"] += 1
        return {"symbol": sym, "warnings": [warning] if warning else []}

    monkeypatch.setattr(api_app, "build_scanner_pair_payload", scanner)
    monkeypatch.setattr(api_app, "build_position_spread_payload", position)
    return TestClient(create_app(data_root=tmp_path, build_sha="deadbeef", warmup=False))


HISTORY_REQUESTS = [
    ("/api/v1/scanner/pair-history", {"kind": "hip3", "base": "GOOGL"}, "scanner"),
    ("/api/v1/positions/spread-history", {"strategy_id": "hip3_paper", "symbol": "NATGAS"}, "position"),
]


@pytest.mark.parametrize(("url", "params", "kind"), HISTORY_REQUESTS)
def test_history_routes_have_the_fanout_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, params: dict[str, str], kind: str
) -> None:
    monkeypatch.setenv("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "6")
    calls: Counter[str] = Counter()
    client = _history_client(tmp_path, monkeypatch, calls, "")
    codes = [client.get(url, params=params).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert calls[kind] == 3


@pytest.mark.parametrize(("url", "params", "kind"), HISTORY_REQUESTS)
def test_failed_history_is_not_retried_upstream_for_a_short_while(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, params: dict[str, str], kind: str
) -> None:
    clock = {"t": 100.0}
    monkeypatch.setattr(fanout_limits.time, "monotonic", lambda: clock["t"])
    calls: Counter[str] = Counter()
    client = _history_client(tmp_path, monkeypatch, calls, "xyz:GOOGL: candles unavailable (HTTPStatusError)")
    first = client.get(url, params=params).json()
    assert client.get(url, params=params).json() == first
    assert calls[kind] == 1
    clock["t"] += fanout_limits.FAILURE_TTL_S + 1.0
    client.get(url, params=params)
    assert calls[kind] == 2


# --------------------------------------------------------------------------- SIWE, nginx


def test_siwe_rejects_a_chain_id_other_than_the_nonce_was_issued_for() -> None:
    mgr = SiweAuthManager(secret="audit-dec24-siwe-secret")
    acct = Account.create()

    def verify(chain_line: str | None) -> None:
        nonce = mgr.issue_nonce(domain="hl.example.com", uri="https://hl.example.com", chain_id=42161)
        lines = [
            "hl.example.com wants you to sign in with your Ethereum account:",
            acct.address,
            "",
            f"URI: {nonce['uri']}",
            "Version: 1",
            *([chain_line] if chain_line else []),
            f"Nonce: {nonce['nonce']}",
            f"Issued At: {nonce['issued_at']}",
        ]
        msg = "\n".join(lines)
        sig = Account.sign_message(encode_defunct(text=msg), acct.key).signature.hex()
        mgr.verify_siwe_and_mint_session(
            address=acct.address, message=msg, signature=sig, expected_domain="hl.example.com"
        )

    verify("Chain ID: 42161")
    for bad, status in (("Chain ID: 1", 401), ("Chain ID: abc", 400), (None, 400)):
        with pytest.raises(AuthError) as err:
            verify(bad)
        assert err.value.status_code == status
