"""Регрессии аудита 24 декабря: API, планировщик, хранилище и инфраструктура (12.md, 13.md, 21.md)."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_allocation_archive as arc
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_liquidation_and_funding_alpha as liq
from hl_quant import hl_onchain_event_alpha as oea
from hl_quant import live_desk as ld
from hl_quant.api import fanout_limits
from hl_quant.api import live_arb_service as las
from hl_quant.api.app import create_app
from hl_quant.api.live_service_base import _parse_spot_px_map
from hl_quant.api.siwe_auth import AuthError, SiweAuthManager
from hl_quant.apps.inprocess_worker import InProcessLoopRunner
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config
from hl_quant.common.jsonl_log import append_jsonl, read_jsonl_tail
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.hyperliquid import HyperliquidInfoClient
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.scheduling import status as status_mod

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

    answer = threading.Event()

    def slow(_c: Any) -> dict[str, cds.DexMarketQuote]:
        answer.wait(30.0)
        return quotes("phemex")

    svc = ld.LiveDeskService(arb_deadline_s=1.0)
    monkeypatch.setattr(
        svc,
        "_venue_fetchers",
        lambda: {"hyperliquid": lambda _c: quotes("hyperliquid"), "okx": lambda _c: quotes("okx"), "phemex": slow},
    )
    try:
        svc.get_live_arb_spreads(min_day_vol_usd=0.0)
        assert "phemex" in svc._venue_slow_until
        time.sleep(0.5)
        answer.set()  # the late answer arrives, but the venue is still slower than the deadline
        give_up = time.monotonic() + 10.0
        while "phemex" not in svc._venue_cache and time.monotonic() < give_up:
            time.sleep(0.01)
        assert "phemex" in svc._venue_cache and "phemex" in svc._venue_slow_until
        # The next fetch hangs again. A refresh that waited for it would take the whole 30 s, on any machine.
        answer.clear()
        svc._arb_deadline_s = 30.0
        svc._cache.clear()
        started = time.monotonic()
        svc.get_live_arb_spreads(min_day_vol_usd=0.0, force=True, background=True)
        assert time.monotonic() - started < 10.0
    finally:
        answer.set()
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


# --------------------------------------------------------------------------- scheduler


def _worker(tmp_path: Path, names: tuple[str, ...], **kwargs: Any) -> WorkerScheduler:
    jobs = [j for j in build_job_specs() if j.name in names]
    kwargs.setdefault("runner", lambda *_a: 0)
    return WorkerScheduler(
        data_dir=tmp_path, jobs=jobs, telegram_enabled=False, startup_catchup_minutes=0, **kwargs
    )


def _disk_full(*_a: Any, **_k: Any) -> None:
    raise OSError(28, "No space left on device")


def test_status_write_failure_does_not_stop_the_worker_or_strand_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path, ("boros_paper",))
    job = worker.jobs[0]
    monkeypatch.setattr(status_mod, "_write_json_atomic", _disk_full)
    assert worker.run_job(job) == 0
    assert worker._state["boros_paper"]["state"] == "ok"
    assert not worker._is_job_running("boros_paper")

    # The main loop polls again instead of leaving ``run_forever`` with the error.
    polls: list[int] = []

    def _collect(_now: Any) -> list[Any]:
        polls.append(1)
        if len(polls) >= 2:
            worker._stop_event.set()
        return []

    monkeypatch.setattr(worker, "collect_due_jobs", _collect)
    monkeypatch.setattr(signal, "signal", lambda *_a: None)
    worker.run_forever(bootstrap=False, poll_seconds=0.25)
    assert len(polls) == 2


def test_dependency_running_in_another_worker_process_is_waited_for(tmp_path: Path) -> None:
    execution = _worker(tmp_path, ("testnet_executor",))
    batch = _worker(tmp_path, ("xs_meta_combiner",))
    assert not execution._is_job_running("xs_meta_combiner")
    fd = batch._acquire_process_lock("xs_meta_combiner")
    try:
        assert execution._is_job_running("xs_meta_combiner")
    finally:
        batch._release_process_lock(fd)
    assert not execution._is_job_running("xs_meta_combiner")


# --------------------------------------------------------------------------- append-only logs


def test_append_after_a_torn_line_keeps_the_new_record(tmp_path: Path) -> None:
    log = tmp_path / "audit.jsonl"
    append_jsonl(log, [{"n": 1}], max_bytes=0)
    with log.open("a", encoding="utf-8") as fh:
        fh.write('{"n": 2, "x"')  # the disk filled up in the middle of the write
    append_jsonl(log, [{"n": 3}], max_bytes=0)
    append_jsonl(log, [{"n": 4}], max_bytes=0)
    assert [r["n"] for r in read_jsonl_tail(log)] == [1, 3, 4]
    assert log.read_text(encoding="utf-8").count("\n") == 4  # no blank lines after clean writes


def test_worker_run_ledgers_and_archive_survive_a_torn_line(tmp_path: Path) -> None:
    worker = _worker(tmp_path, ("boros_paper",))
    inprocess = InProcessLoopRunner(data_dir=tmp_path / "paper", jobs=[])
    for write, path in (
        (worker._append_run_record, worker.runs_log_path),
        (inprocess._append_run_record, inprocess.runs_log_path),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"job": "torn', encoding="utf-8")
        write({"job": "next"})
        assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1]) == {"job": "next"}

    now = 1_798_000_000_000
    snaps = tmp_path / arc.ARCHIVE_DIR / "snapshots"
    snaps.mkdir(parents=True)
    day_file = snaps / f"{arc._utc_day(now)}.jsonl"
    day_file.write_text('{"hour_ms": 1, "sle', encoding="utf-8")
    assert arc.append_snapshot(tmp_path, {"observed_ms": now, "hour_ms": 2, "errors": {}})
    assert [r["hour_ms"] for r in arc._read_day(tmp_path / arc.ARCHIVE_DIR, arc._utc_day(now))] == [2]


# --------------------------------------------------------------------------- archive, config, alerts


def _archive_client(*, delisted: bool) -> HyperliquidInfoClient:
    """BTC trades normally; GONE has no candles any more."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        kind = body["type"]
        if kind == "metaAndAssetCtxs":
            universe = [{"name": "BTC"}, {"name": "GONE", **({"isDelisted": True} if delisted else {})}]
            return httpx.Response(200, json=[{"universe": universe}, [{"markPx": "1"}, {"markPx": "1"}]])
        req = body.get("req") or body
        if req["coin"] == "GONE":
            return httpx.Response(200, json=[])
        day0 = (req["startTime"] // arc.DAY_MS) * arc.DAY_MS
        if kind == "candleSnapshot":
            rows = [
                {"t": day0 + i * 60_000, "T": day0 + (i + 1) * 60_000 - 1, "s": "BTC", "i": "1m",
                 "o": "1", "c": "1", "h": "1", "l": "1", "v": "1", "n": 1}
                for i in range(1440)
            ]
        else:
            rows = [
                {"coin": "BTC", "fundingRate": "0.00001", "premium": "0", "time": day0 + h * arc.HOUR_MS}
                for h in range(24)
            ]
        return httpx.Response(200, json=rows)

    return HyperliquidInfoClient(transport=httpx.MockTransport(handle), max_retries=0, sleep=lambda _s: None)


@pytest.mark.parametrize(("delisted", "status"), [(True, "archived"), (False, "failed")])
def test_archive_day_is_published_without_a_delisted_coin(tmp_path: Path, delisted: bool, status: str) -> None:
    shock = STRATEGY_REGISTRY.get("xs_funding_shock_paper")
    assert shock is not None and shock.state_file
    state = tmp_path / shock.state_file
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"positions": {"BTC": {"qty": 1.0}, "GONE": {"qty": 1.0}}}), encoding="utf-8")

    now = arc.DAY_MS * 20_800 + 4 * arc.HOUR_MS
    [day] = arc.run_archive(tmp_path, now_ms=now, client=_archive_client(delisted=delisted))["market_days"]
    assert day["status"] == status
    if delisted:
        manifest = tmp_path / arc.ARCHIVE_DIR / "market" / day["day"] / "manifest.json"
        assert [m.split(":")[0] for m in json.loads(manifest.read_text())["missing"]] == ["GONE"] * 2


@pytest.mark.parametrize("raw", ["", "  ", "ture"])
def test_blank_or_mistyped_bool_env_keeps_the_autopilot_guard(raw: str) -> None:
    env = {"HL_AUTOPILOT_ENFORCE_READINESS_CAPS": raw}
    assert build_autopilot_cli_args_from_config(environ=env) == build_autopilot_cli_args_from_config(environ={})
    off = build_autopilot_cli_args_from_config(environ={"HL_AUTOPILOT_ENFORCE_READINESS_CAPS": "false"})
    assert "--no-enforce-readiness-caps" in off


def test_onchain_alert_counts_as_sent_only_after_delivery(tmp_path: Path) -> None:
    def tick(minute: int) -> dict[str, Any]:
        return oea.run_onchain_event_tick(
            state_dir=tmp_path,
            now_ms=1_798_000_000_000 + minute * 60_000,
            liq_snap=liq.LiquidationAndFundingAlphaSnapshot(1, 0, 0, 0, [], []),
            evm_snap=evm.HyperEVMDefiSnapshot(
                observed_at_ms=1,
                chain=evm.HyperEVMChainHealth(
                    chain_id=999,
                    block_number=1,
                    gas_price_gwei=0.1,
                    rpc_latency_ms=1.0,
                    l1_block_number=1,
                    usdt0_per_usdc=1.0,
                    usdt0_peg_discount_bps=0.0,
                    stable_peg_source="test",
                ),
                l1_read_oracles=[],
                evm_arb=[],
                spot_perp_basis=[],
                vaults=[],
                extreme_funding=[],
            ),
            hlp_child_states=[],
            hlp_tvl_usd=1.5e8,
            mark_prices={"BTC": 100.0},
            perps_raw={"BTC": {"mark_px": 100.0, "mid_px": 102.0, "oracle_px": 100.0, "day_vol_usd": 5e9}},
            defer_alert_state=True,
        )

    first = tick(0)
    assert first["new_alert_keys"] == ["H6:BTC"]
    retry = tick(15)  # Telegram rejected the message, nobody confirmed the delivery
    assert retry["should_notify"] is True
    oea.mark_alerts_sent(tmp_path, retry)
    assert tick(30)["suppressed_alert_keys"] == ["H6:BTC"]


# --------------------------------------------------------------------------- infrastructure


def _ops_module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"{name}_dec24", ROOT / "scripts" / "ops" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compose_defaults_match_the_yaml_defaults() -> None:
    """Compose always sets the variable, so a different default there silently overrides the YAML in production."""
    worker = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))["services"]["worker"]
    compose: dict[str, str] = {}
    for name, raw in worker["environment"].items():
        match = re.fullmatch(r"\$\{[A-Z0-9_]+:-(.*)\}", str(raw))
        if match:
            compose[name] = match.group(1)
    expected: dict[str, str] = {}
    jobs = yaml.safe_load((ROOT / "config/strategies/scheduler_defaults.yaml").read_text(encoding="utf-8"))["jobs"]
    for section in jobs.values():
        expected.update({k: str(v) for k, v in section.items()})
    autopilot = yaml.safe_load((ROOT / "config/strategies/autopilot.yaml").read_text(encoding="utf-8"))
    for group in ("value_flags", "bool_flags"):
        for spec in autopilot[group].values():
            if spec.get("env"):
                expected[spec["env"]] = str(spec["default"])
    shared = sorted(set(compose) & set(expected))
    assert "HL_LIQ_TOP_FUNDING_COINS" in shared
    diff = {k: (compose[k], expected[k]) for k in shared if compose[k].lower() != expected[k].lower()}
    assert not diff, f"compose default != YAML default: {diff}"


def _git(repo: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *ident, *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_drift_check_accepts_a_docs_commit_on_top_of_the_deployable_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drift = _ops_module("check_prod_drift")
    _git(tmp_path, "init", "-q")
    shas: list[str] = []
    for path in ("src/old.py", "src/new.py", "docs/note.md"):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(path, encoding="utf-8")
        _git(tmp_path, "add", path)
        _git(tmp_path, "commit", "-q", "-m", path)
        shas.append(_git(tmp_path, "rev-parse", "HEAD"))
    monkeypatch.setattr(drift, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(drift.time, "time", lambda: 4_000_000_000.0)  # far past the grace period

    def run(running: str | None) -> int:
        monkeypatch.setattr(drift, "prod_sha", lambda _url: running)
        return drift.main(["--url", "https://example.com"])

    old, expected, docs_tip = shas
    assert run(docs_tip) == 0
    assert run(expected) == 0
    assert run(old) == 1
    assert run("f" * 40) == 1  # not a commit of main
    assert run("HEAD") == 1
    assert run(None) == 1
    capsys.readouterr()


def test_ci_runs_python_tests_for_every_file_they_read() -> None:
    raw = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    steps = yaml.safe_load(raw)["jobs"]["changes"]["steps"]
    script = next(s["run"] for s in steps if s.get("id") == "changes")
    match = re.search(r"grep -Eq '([^']+)'; then\s+echo \"run_py=true\"", script)
    assert match
    run_py = re.compile(match.group(1))
    for path in (
        "frontend/src/fundPolicy.json",
        "README.md",
        "AGENTS.md",
        "docs/wiki/Home.md",
        "docs/DEPLOYMENT_DOKPLOY.md",
        "docs/threat-model.md",
        ".agents/skills/hl-mm-and-microstructure/SKILL.md",
        ".env.example",
        ".github/workflows/prod-drift.yml",
    ):
        assert run_py.search(path), path
    assert not run_py.search("frontend/src/App.tsx")
    # With rename detection ``git mv src/x.py docs/x.py`` lists only the new path.
    assert raw.count("git diff --no-renames --name-only") == raw.count("git diff ") == 6


class _Dokploy:
    """Fake API: the new release fails, the rollback deployment succeeds."""

    def __init__(self) -> None:
        self.env = f"DEPLOY_SHA={'1' * 40}\n"
        self.rows = [{"deploymentId": "old", "status": "done"}]

    def get_compose(self, compose_id: str) -> dict[str, Any]:
        return {"composeId": compose_id, "autoDeploy": False, "env": self.env}

    def update_compose_env(self, _compose_id: str, env_text: str) -> None:
        self.env = env_text

    def list_deployments(self, _compose_id: str) -> list[dict[str, Any]]:
        return list(self.rows)

    def trigger_deploy(self, _compose_id: str, title: str = "") -> None:
        status = "done" if title.startswith("Rollback") else "error"
        self.rows.append({"deploymentId": f"dep-{len(self.rows)}", "status": status})


@pytest.mark.parametrize("rollback_alive", [True, False])
def test_rollback_is_reported_clean_only_after_live_verification(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], rollback_alive: bool
) -> None:
    deploy = _ops_module("deploy_dokploy")
    checked: list[str] = []

    def verify(url: str, *, expected_sha: str, **_kw: Any) -> dict[str, Any]:
        checked.append(expected_sha)
        if not rollback_alive:
            raise RuntimeError("Post-deploy verification failed")
        return {}

    monkeypatch.setattr(deploy, "verify_live_probes", verify)
    with pytest.raises(RuntimeError, match="status='error'"):
        deploy.deploy_sha_to_dokploy(
            _Dokploy(), compose_id="c", sha="2" * 40, public_url="https://hl.example.com", poll_interval_s=0.01
        )
    assert checked == ["1" * 40]
    out = capsys.readouterr().out
    assert ("redeployed previous" in out) is rollback_alive
    assert ("failed to roll back" in out) is not rollback_alive


def test_ci_deploy_without_a_public_url_stops_before_touching_dokploy(monkeypatch: pytest.MonkeyPatch) -> None:
    deploy = _ops_module("deploy_dokploy")
    for name in ("DOKPLOY_API_URL", "DOKPLOY_API_KEY", "DOKPLOY_COMPOSE_ID"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("DOKPLOY_PUBLIC_URL", "")
    monkeypatch.setattr(deploy, "deploy_sha_to_dokploy", lambda *_a, **_k: pytest.fail("deployed without verification"))
    with pytest.raises(RuntimeError, match="DOKPLOY_PUBLIC_URL"):
        deploy.main(["deploy_dokploy.py", "a" * 40])


def test_backup_keeps_rotated_ledgers_and_skips_only_the_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hl_quant.storage import data_backup as backup

    data = tmp_path / "data"
    data.mkdir()
    kept = ["audit.jsonl", "audit.jsonl.1", "audit.jsonl.2", "ledger.db.archive.1798000000", "book.csv", "w.npz"]
    for name in (*kept, "broken.json", ".state.json.12.tmp", "x.parquet.1.2.tmp", "run.lock", "tick.log"):
        (data / name).write_text(name, encoding="utf-8")
    real_copy = shutil.copy2

    def copy(src: Any, dst: Any) -> Any:
        if Path(src).name == "broken.json":
            raise OSError("unexpected end of data")
        return real_copy(src, dst)

    monkeypatch.setattr(backup.shutil, "copy2", copy)
    monkeypatch.setattr(backup.time, "sleep", lambda _s: None)
    res = backup.create_data_backup(data, tmp_path / "out", max_total_bytes=10**9, min_free_bytes=0)
    assert res["status"] == "partial" and "not copied: broken.json" in res["problems"]
    with tarfile.open(tmp_path / "out" / res["archive"], "r:gz") as tf:
        assert sorted(tf.getnames()) == sorted(kept)


def test_backup_survives_a_corrupt_sqlite_file(tmp_path: Path) -> None:
    from hl_quant.storage import data_backup as backup

    data = tmp_path / "data"
    data.mkdir()
    (data / "bad.db").write_bytes(b"not a database, just bytes" * 100)
    (data / "state.json").write_text('{"tick": 1}', encoding="utf-8")
    res = backup.create_data_backup(data, tmp_path / "out", max_total_bytes=10**9, min_free_bytes=0)
    assert res["status"] == "partial" and res["problems"] == ["not copied: bad.db"] and res["files_count"] == 1


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh not available in minimal environment")
def test_manual_autopilot_tick_uses_the_worker_parameters(tmp_path: Path) -> None:
    """Обёртка и ``make run-autopilot`` берут параметры из config/strategies/autopilot.yaml, как воркер."""
    fake = tmp_path / "python"
    fake.write_text(
        f'#!/bin/sh\nif [ "$1" = "-c" ]; then exec "{sys.executable}" "$@"; fi\nprintf "%s\\n" "$@"\n', encoding="utf-8"
    )
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HL_")}
    env.update(
        PYTHON_BIN=str(fake), HL_OPS_LOCK_HELD="1", BACKTESTER_LOG_DIR=str(tmp_path / "logs"),
        HL_DATA_ROOT=str(tmp_path / "paper"), HL_AUTOPILOT_TELEGRAM="0",
        PYTHONPATH=str(ROOT / "src"),  # CI runs from the checkout, the package is not installed there
    )
    wrapper = tmp_path / "scripts/ops/run_hl_autopilot_tick.sh"  # no .venv next to it, so PYTHON_BIN is honoured
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text((ROOT / "scripts/ops/run_hl_autopilot_tick.sh").read_text(encoding="utf-8"), encoding="utf-8")
    proc = subprocess.run(["zsh", str(wrapper), "--extra"], env=env, capture_output=True, text=True, check=True)
    argv = proc.stdout.splitlines()
    assert argv[1:3] == ["--data-root", str(tmp_path / "paper")]
    assert argv[3:] == [*build_autopilot_cli_args_from_config(environ={}), "--extra"]

    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = makefile.partition("\nrun-autopilot:\n")[2].partition("\n\n")[0]
    assert "-m hl_quant.scheduler --run-once autopilot_allocator" in recipe
