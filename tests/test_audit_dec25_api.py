"""Regression tests of the 2026-12-25 audit: latency and caching of the read-only API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant.api import app as api_app
from hl_quant.api.app import create_app
from hl_quant.api.background_refresh import BackgroundRefresher
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.live_service_base import MarketNotFoundError
from hl_quant.common import strategy_guard
from hl_quant.cross_dex_scanner import DexMarketQuote

_MODEL = "def generate_weights(market, config):\n    return market.close * 0.0\n"


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _server(root: Path) -> TestClient:
    """An app in server mode (stale copies allowed). Without ``with`` its warmup loop never starts."""
    return TestClient(create_app(data_root=root, build_sha="dec25", warmup=True))


def _wait_refreshed() -> None:
    for t in threading.enumerate():
        if t.name.startswith("hl-api-"):
            t.join(10.0)


# --------------------------------------------------------------------------- api-1: model registry


def _registry(base: Path, source: str) -> None:
    sha = hashlib.sha256(source.encode()).hexdigest()
    (base / "models" / "hl_aaaa1111").mkdir(parents=True, exist_ok=True)
    (base / "models" / "hl_aaaa1111" / "strategy.py").write_text(source, encoding="utf-8")
    _write_json(base / "registry.json", {"models": [{"public_id": "hl_aaaa1111", "code_sha256": sha, "status": "retired"}]})


def test_registry_reload_checks_an_unchanged_model_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[str] = []
    real = strategy_guard.validate_strategy_source
    monkeypatch.setattr(strategy_guard, "validate_strategy_source", lambda src: (checked.append(src), real(src))[1])
    strategy_guard.validate_strategy_source_once.cache_clear()
    _registry(tmp_path, _MODEL)
    for _ in range(3):
        reg = pool.load_promoted_alpha_registry(tmp_path)
        assert [m.public_id for m in reg.models] == ["hl_aaaa1111"] and reg.integrity_errors == ()
    assert checked == [_MODEL]

    # New code is a new check, and a rejected model stays rejected on every reload.
    _registry(tmp_path, "import os\n" + _MODEL)
    for _ in range(2):
        reg = pool.load_promoted_alpha_registry(tmp_path)
        assert reg.models == () and "ast_rejected" in reg.integrity_errors[0]
    strategy_guard.validate_strategy_source_once.cache_clear()


# --------------------------------------------------------------------------- ext:P1-1: stale copies, one rebuild at a time


def test_background_rebuilds_run_one_at_a_time_and_once_per_key() -> None:
    refresher = BackgroundRefresher()
    running: list[str] = []
    overlap: list[list[str]] = []
    runs: list[str] = []
    release = threading.Event()

    def job(key: str) -> None:
        running.append(key)
        overlap.append(list(running))
        assert release.wait(5.0)
        runs.append(key)
        running.remove(key)

    for key in ("a", "b", "a", "b", "c"):
        refresher.start(key, lambda key=key: job(key))
    release.set()
    _wait_refreshed()
    assert sorted(runs) == ["a", "b", "c"]
    assert all(len(seen) == 1 for seen in overlap)
    refresher.start("a", lambda: job("a"))
    _wait_refreshed()
    assert runs.count("a") == 2


class _Slow:
    """A payload builder that counts its builds and blocks from the second one on."""

    def __init__(self) -> None:
        self.calls = 0
        self.gate = threading.Event()

    def __call__(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls > 1:
            assert self.gate.wait(10.0)
        return {"generation": self.calls}


@pytest.mark.parametrize(
    ("path", "builder"),
    [
        ("/api/v1/autopilot/attribution", "build_autopilot_attribution_payload"),
        ("/api/v1/risk/stress", "build_risk_stress_payload"),
        ("/api/v1/payback", "build_payback_payload"),
    ],
)
def test_heavy_route_answers_with_the_last_copy_while_it_rebuilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, builder: str
) -> None:
    slow = _Slow()
    monkeypatch.setattr(api_app, builder, slow)
    client = _server(tmp_path)
    first = client.get(path)
    assert first.json()["generation"] == 1

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    result: dict[str, Any] = {}
    caller = threading.Thread(target=lambda: result.update(r=client.get(path)), daemon=True)
    caller.start()
    caller.join(5.0)
    slow.gate.set()
    assert "r" in result, "the request waited for the rebuild"
    # An older body never carries the validator of the current files.
    assert result["r"].json()["generation"] == 1 and "etag" not in result["r"].headers
    _wait_refreshed()
    assert client.get(path).json()["generation"] == 2


def test_doctor_serves_only_its_own_window_and_epoch_from_the_last_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []
    real = api_app.build_doctor_diagnostics_payload

    def doctor(*args: Any, **kwargs: Any) -> dict[str, Any]:
        built.append(kwargs["window"])
        return {**real(*args, **kwargs), "generated_at_utc": f"build-{len(built)}"}

    monkeypatch.setattr(api_app, "build_doctor_diagnostics_payload", doctor)
    epoch = tmp_path / "deploy_epoch.json"
    _write_json(epoch, {"epoch_id": "e1", "build_sha": "e1", "cutoff_ms": 1_000})
    client = _server(tmp_path)
    url = "/api/v1/diagnostics/doctor?window="
    day = client.get(url + "24h").json()
    week = client.get(url + "7d").json()
    assert (day["window"], week["window"]) == ("24h", "7d")

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    stale = client.get(url + "24h")
    assert stale.json()["generated_at_utc"] == day["generated_at_utc"]
    _wait_refreshed()
    assert client.get(url + "24h").json()["generated_at_utc"] != day["generated_at_utc"]

    # A new release is another epoch: its first answer is built, whatever copy is left.
    before = client.get(url + "24h").json()["generated_at_utc"]
    _write_json(epoch, {"epoch_id": "e2", "build_sha": "e2", "cutoff_ms": 2_000})
    assert client.get(url + "24h").json()["generated_at_utc"] != before


def test_analytics_of_a_past_epoch_is_never_served_as_the_current_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    epoch = tmp_path / "deploy_epoch.json"

    def analytics(_root: Path, **_kwargs: Any) -> dict[str, Any]:
        return {"epoch": json.loads(epoch.read_text(encoding="utf-8"))["epoch_id"]}

    monkeypatch.setattr(api_app, "build_desk_analytics_payload", analytics)
    _write_json(epoch, {"epoch_id": "e1", "cutoff_ms": 1_000})
    client = _server(tmp_path)
    url = "/api/v1/analytics?window=since_deploy"
    assert client.get(url).json() == {"epoch": "e1"}
    _write_json(epoch, {"epoch_id": "e2", "cutoff_ms": 2_000})
    assert client.get(url).json() == {"epoch": "e2"}


def test_last_copy_is_not_served_after_its_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.api import subroute_cache

    calls = [0]

    def stress(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls[0] += 1
        return {"generation": calls[0]}

    monkeypatch.setattr(api_app, "build_risk_stress_payload", stress)
    client = _server(tmp_path)
    assert client.get("/api/v1/risk/stress").json()["generation"] == 1
    real = time.monotonic
    monkeypatch.setattr(
        subroute_cache, "time", type("_T", (), {"monotonic": staticmethod(lambda: real() + 301.0)})
    )
    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    assert client.get("/api/v1/risk/stress").json()["generation"] == 2


def test_home_page_portfolios_are_built_before_the_first_visitor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After an idle hour there is no recent copy to serve: the warmup loop keeps this payload built."""
    from hl_quant import hl_portfolio_compare

    monkeypatch.setattr(api_app.time, "time", lambda: 1_800_000_005.0)
    built = threading.Semaphore(0)
    builders: list[str] = []

    def compare(_root: Path, *, analytics: Any) -> dict[str, Any]:
        builders.append(threading.current_thread().name)
        built.release()
        return {"portfolios": [], "generation": len(builders)}

    monkeypatch.setattr(hl_portfolio_compare, "build_portfolio_compare_payload", compare)
    with TestClient(create_app(data_root=tmp_path, build_sha="dec25", warmup=True)) as client:
        assert built.acquire(timeout=20.0), "the warmup loop did not build the payload"
        assert client.get("/api/v1/portfolios").json()["generation"] == 1
    assert builders == ["hl-api-warmup"]


# --------------------------------------------------------------------------- prod-api-9: /overview?include=


def test_overview_subset_is_cut_from_the_last_full_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    builds = [0]
    real = api_app.collect_dashboard_payload

    def collect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        builds[0] += 1
        if builds[0] > 1:
            assert gate.wait(10.0)
        return {**real(*args, **kwargs), "generation": builds[0]}

    monkeypatch.setattr(api_app, "collect_dashboard_payload", collect)
    client = _server(tmp_path)
    url = "/api/v1/overview?include=summary,generation"
    assert client.get("/api/v1/overview").json()["generation"] == 1
    first = client.get(url)
    assert first.json()["generation"] == 1 and first.headers["etag"] != client.get("/api/v1/overview").headers["etag"]

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    result: dict[str, Any] = {}

    def call() -> None:
        result["subset"] = client.get(url)
        result["repeat"] = client.get(url, headers={"If-None-Match": first.headers["etag"]})

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    caller.join(5.0)
    gate.set()
    assert "repeat" in result, "the home page waited for the rebuild"
    # The older subset keeps its own validator, so a page that holds it gets a 304.
    assert result["subset"].json()["generation"] == 1
    assert result["subset"].headers["etag"] == first.headers["etag"]
    assert result["repeat"].status_code == 304
    _wait_refreshed()
    fresh = client.get(url, headers={"If-None-Match": first.headers["etag"]})
    assert fresh.status_code == 200 and fresh.json()["generation"] == 2


# --------------------------------------------------------------------------- prod-host-5 / api-1: /metrics


def _metric(body: str, name: str) -> str:
    return next(line for line in body.splitlines() if line.startswith(name + " ") or line.startswith(name + "{"))


def test_metrics_scrape_does_not_wait_for_the_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    renders = [0]
    real = api_app.render_prometheus_metrics

    def render(*args: Any, include_v2_architecture: bool = True, **kwargs: Any) -> str:
        renders[0] += 1
        if renders[0] > 1:
            assert gate.wait(10.0)
        body = real(*args, include_v2_architecture=include_v2_architecture, **kwargs)
        return body + f"# TYPE hl_test_generation gauge\nhl_test_generation {renders[0]}\n"

    monkeypatch.setattr(api_app, "render_prometheus_metrics", render)
    status = tmp_path / "hl_worker_status.json"
    _write_json(status, {"service": "hl-worker", "heartbeat_utc": "2026-12-25 10:00:00 UTC", "jobs": []})
    client = _server(tmp_path)
    assert _metric(client.get("/metrics").text, "hl_test_generation").endswith(" 1")

    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    _write_json(status, {"service": "hl-worker", "heartbeat_utc": "2026-12-25 10:00:15 UTC", "jobs": [], "pad": 1})
    result: dict[str, str] = {}
    caller = threading.Thread(target=lambda: result.update(body=client.get("/metrics").text), daemon=True)
    caller.start()
    caller.join(5.0)
    gate.set()
    assert "body" in result, "the scrape waited for the rebuild"
    assert _metric(result["body"], "hl_test_generation").endswith(" 1")
    assert _metric(result["body"], "hl_metrics_render_errors") == "hl_metrics_render_errors 0"
    _wait_refreshed()
    assert _metric(client.get("/metrics").text, "hl_test_generation").endswith(" 2")


def test_public_scrape_never_gets_the_body_of_an_authorized_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    real = api_app.render_prometheus_metrics

    def render(overview: Any, *args: Any, include_v2_architecture: bool = True, **kwargs: Any) -> str:
        seen.append(include_v2_architecture)
        return real(overview, *args, include_v2_architecture=include_v2_architecture, **kwargs)

    monkeypatch.setattr(api_app, "render_prometheus_metrics", render)
    client = _server(tmp_path)
    monkeypatch.setenv("HL_METRICS_BEARER_TOKEN", "t")
    assert client.get("/metrics", headers={"Authorization": "Bearer t"}).status_code == 200
    monkeypatch.delenv("HL_METRICS_BEARER_TOKEN")
    _write_json(tmp_path / "hl_boros" / "snapshot.json", {"markets": []})
    assert client.get("/metrics").status_code == 200
    assert len(seen) == 2  # built for the public reader, not taken from the unsanitized copy


# --------------------------------------------------------------------------- api-2: Hyperliquid weight of public history

_HOUR_MS = 3_600_000


@pytest.fixture
def hyperliquid_weight(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every history fetcher talks to a fake Hyperliquid that adds up the documented request weights."""
    from hl_quant import hl_cex_dex_paper, hl_live_arb_history, hl_position_spread, hl_scanner_pair_history
    from hl_quant.common.hl_weight import reset_spent_weight

    spent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "hyperliquid" not in request.url.host:
            return httpx.Response(200, json=[])
        body = json.loads(request.content)
        hours = [int(time.time() * 1000) // _HOUR_MS * _HOUR_MS - i * _HOUR_MS for i in range(168)]
        if body["type"] == "candleSnapshot":
            rows = [{"t": t, "c": "1.0"} for t in hours]
            spent.append(20 + len(rows) // 60)
        else:
            rows = [{"time": t, "fundingRate": "0.00001"} for t in hours]
            spent.append(20 + len(rows) // 20)
        return httpx.Response(200, json=rows)

    for module in (hl_position_spread, hl_scanner_pair_history, hl_live_arb_history, hl_cex_dex_paper):
        monkeypatch.setattr(
            module, "make_client", lambda **_k: httpx.Client(transport=httpx.MockTransport(handler)), raising=False
        )
    reset_spent_weight()
    hl_position_spread.clear_cache()
    hl_scanner_pair_history.clear_funding_cache()
    yield spent
    reset_spent_weight()
    hl_position_spread.clear_cache()
    hl_scanner_pair_history.clear_funding_cache()


def _quotes(venue: str, coins: list[str], px: float = 1.0) -> dict[str, DexMarketQuote]:
    return {c: DexMarketQuote(venue, c, c, px, 0.0, 0.0, 1e6, 1e6, 1.0) for c in coins}


def _desk(monkeypatch: pytest.MonkeyPatch, quotes: dict[str, dict[str, DexMarketQuote]]) -> LiveDeskService:
    monkeypatch.setattr(
        LiveDeskService, "_venue_fetchers", lambda _self: {v: (lambda _c, q=q: q) for v, q in quotes.items()}
    )
    return LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))


def test_public_history_stays_inside_its_share_of_the_hyperliquid_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hyperliquid_weight: list[int]
) -> None:
    coins = [f"C{i}" for i in range(40)]
    desk = _desk(monkeypatch, {"hyperliquid": _quotes("hyperliquid", coins), "binance": _quotes("binance", coins)})
    rows = [{"base_symbol": c, "short_symbol": f"xyz:{c}", "long_symbol": f"flx:{c}"} for c in coins]
    _write_json(tmp_path / "hl_hip3_arb" / "snapshot.json", {"cross_builder_opps": rows})
    client = TestClient(create_app(data_root=tmp_path, live_service=desk, warmup=False))

    arb = [client.get("/api/v1/live/arb-history", params={"coin": c, "venue": "binance"}) for c in coins[:20]]
    pairs = [client.get("/api/v1/scanner/pair-history", params={"kind": "hip3", "base": c}) for c in coins[20:30]]
    assert sum(hyperliquid_weight) <= 400
    assert arb[0].status_code == 200 and arb[0].json()["points"]
    refused = [r for r in [*arb, *pairs] if r.status_code == 429]
    assert len(refused) >= 15 and all(r.headers["retry-after"] == "60" for r in refused)
    # What was read is still served from the cache, without new weight.
    spent = sum(hyperliquid_weight)
    again = client.get("/api/v1/live/arb-history", params={"coin": coins[0], "venue": "binance"})
    assert again.status_code == 200 and sum(hyperliquid_weight) == spent


def test_cached_table_polls_leave_room_for_opening_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The spread table polls every 4s; the viewer opens a new pair (history and depth) every 5s for two minutes."""
    from hl_quant.api import fanout_limits

    clock = {"t": 1_000.0}
    monkeypatch.setattr(fanout_limits, "time", type("_T", (), {"monotonic": staticmethod(lambda: clock["t"])}))

    class _Desk:
        def get_live_arb_spreads(self, **_k: Any) -> dict[str, Any]:
            return {"cache_hit": True, "rows": []}

        def get_live_arb_history(self, coin: str, venue: str, **_k: Any) -> dict[str, Any]:
            return {"coin": coin, "venue": venue}

        get_live_arb_depth = get_live_arb_history

    client = TestClient(create_app(data_root=tmp_path, live_service=_Desk(), warmup=False))  # type: ignore[arg-type]
    codes: list[int] = []
    for second in range(120):
        clock["t"] = 1_000.0 + second
        if second % 4 == 0:
            codes.append(client.get("/api/v1/live/arb-spreads").status_code)
        if second % 5 == 0:
            for route in ("arb-history", "arb-depth"):
                codes.append(client.get(f"/api/v1/live/{route}?coin=C{second}&venue=binance").status_code)
    assert set(codes) == {200}
    # A cached answer is cheap, not free: a tight loop still ends in a 429.
    assert 429 in [client.get("/api/v1/live/arb-spreads").status_code for _ in range(130)]


def test_both_spread_tables_share_one_read_of_hyperliquid(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.api import live_arb_service

    clock = {"t": 1_000.0}
    fake_time = type("_T", (), {"monotonic": staticmethod(lambda: clock["t"]), "time": staticmethod(time.time)})
    monkeypatch.setattr(live_arb_service, "time", fake_time)
    reads: list[float] = []
    desk = _desk(monkeypatch, {"hyperliquid": {}, "binance": _quotes("binance", ["SOL"])})
    hl = _quotes("hyperliquid", ["SOL"])
    monkeypatch.setattr(
        LiveDeskService, "_venue_fetchers",
        lambda _self: {"hyperliquid": lambda _c: (reads.append(clock["t"]), hl)[1], "binance": lambda _c: hl},
    )
    # Two visitors, one per table, whose background refreshes come 2.5s apart for a minute.
    for step in range(24):
        clock["t"] = 1_000.0 + 2.5 * step
        desk.get_live_arb_spreads(min_day_vol_usd=0.0, include_cross_venue=bool(step % 2), force=True, background=True)
    assert len(reads) <= 60 / 4


# --------------------------------------------------------------------------- livedata-5, ext:P2-api-3: live spreads


def test_torn_prices_are_flagged_up_to_15_percent_and_counted_beyond(monkeypatch: pytest.MonkeyPatch) -> None:
    hl = {"NEAR": 1.0, "TORN": 0.90, "FAKE": 100.0}
    quotes = {
        "hyperliquid": {c: _quotes("hyperliquid", [c], px)[c] for c, px in hl.items()},
        "binance": _quotes("binance", list(hl), 1.0),
    }
    out = _desk(monkeypatch, quotes).get_live_arb_spreads(min_day_vol_usd=0.0)
    rows = {r["coin"]: r for r in out["rows"]}
    assert set(rows) == {"NEAR", "TORN"}
    assert "PRICE_GAP" in rows["TORN"]["risk_flags"] and "PRICE_GAP" not in rows["NEAR"]["risk_flags"]
    assert rows["TORN"]["quality_score"] < rows["NEAR"]["quality_score"]
    assert out["price_mismatch_count"] == 1


def test_depth_of_a_market_without_a_price_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    quotes = {"hyperliquid": _quotes("hyperliquid", ["SOL"], 0.0), "binance": _quotes("binance", ["SOL"])}
    with pytest.raises(MarketNotFoundError):
        _desk(monkeypatch, quotes).get_live_arb_depth("SOL", "binance")


# --------------------------------------------------------------------------- api-4, ext:P2-api-2: the wallet account

_WALLET = "0x" + "ab" * 20


def _account_desk(answers: dict[str, Any], calls: list[tuple[str, str]]) -> LiveDeskService:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((body["type"], str(body.get("dex") or "")))
        answer = answers.get(body["type"], [])
        return httpx.Response(503) if answer is None else httpx.Response(200, json=answer)

    return LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _account_answers() -> dict[str, Any]:
    empty = {"marginSummary": {"accountValue": "0.0"}, "assetPositions": [], "withdrawable": "0.0"}
    return {
        "clearinghouseState": empty,
        "spotClearinghouseState": {"balances": [{"coin": "USDC", "total": "1000.0", "hold": "0.0"}]},
        "userAbstraction": "default",
        "metaAndAssetCtxs": [{"universe": [{"name": "HYPE"}]}, [{"markPx": "50.0", "oraclePx": "50.0", "funding": "0"}]],
        "delegatorSummary": {"delegated": "8.0", "undelegated": "1.5", "totalPendingWithdrawal": "0.5"},
        "perpDexs": [None, {"name": "xyz"}, {"name": "flx"}],
    }


def test_net_worth_includes_staked_hype_and_never_hides_a_failed_read() -> None:
    answers = _account_answers()
    summary = _account_desk(answers, []).get_live_account(_WALLET)["summary"]
    assert (summary["staking_hype"], summary["staking_equity_usd"]) == (10.0, 500.0)
    assert summary["total_net_worth_usd"] == 1_500.0

    answers["delegatorSummary"] = None
    failed = _account_desk(answers, []).get_live_account(_WALLET)
    assert failed["degraded_sections"] == ["staking"]
    assert failed["summary"]["staking_equity_usd"] is None and failed["summary"]["total_net_worth_usd"] is None


def test_failed_dex_list_keeps_the_last_known_builder_dexes(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.api import live_account_service

    monkeypatch.setattr(live_account_service, "HIP3_DEX_LIST_TTL_S", 0.0)
    monkeypatch.setenv("HL_LIVE_CACHE_TTL_S", "1")
    answers = _account_answers()
    calls: list[tuple[str, str]] = []
    desk = _account_desk(answers, calls)
    assert desk.get_live_account(_WALLET)["degraded_sections"] == []
    answers["perpDexs"] = None
    desk._cache.pop(f"acct:mainnet:{_WALLET}")
    calls.clear()
    second = desk.get_live_account(_WALLET)
    assert second["degraded_sections"] == [] and second["summary"]["total_net_worth_usd"] == 1_500.0
    # The idle dexes were read a moment ago: their states were not thrown away.
    assert not [c for c in calls if c[0] == "clearinghouseState" and c[1]]


def test_failed_main_state_cancels_the_queued_builder_dex_reads() -> None:
    answers = _account_answers()
    answers["clearinghouseState"] = None
    answers["perpDexs"] = [None, *({"name": f"d{i}"} for i in range(60))]
    calls: list[tuple[str, str]] = []
    desk = _account_desk(answers, calls)
    with pytest.raises(httpx.HTTPStatusError):
        desk.get_live_account(_WALLET)
    desk._account_pool.shutdown(wait=True)
    assert len([c for c in calls if c[1]]) < 60


def test_failed_account_read_masks_the_wallet_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from hl_quant.api.siwe_auth import SessionClaims, SiweAuthManager

    monkeypatch.setenv("HL_SESSION_SECRET", "test-secret-key-for-dec25-account")
    auth = SiweAuthManager()
    now = time.time()
    claims = SessionClaims(
        address=_WALLET, issued_at_s=now, expires_at_s=now + 3600, is_admin=False, admin_lock_enabled=False
    )
    token = auth.mint_api_token(claims, ttl_days=1)[1]

    class _Down:
        def get_live_account(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            raise RuntimeError("upstream")

    client = TestClient(create_app(data_root=tmp_path, auth_manager=auth, live_service=_Down(), warmup=False))  # type: ignore[arg-type]
    assert client.get("/api/v1/live/account", headers={"Authorization": f"Bearer {token}"}).status_code == 502
    assert "live_account fetch failed" in caplog.text and "0xabab...abab" in caplog.text.lower()
    assert _WALLET not in caplog.text.lower()
