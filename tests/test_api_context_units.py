"""Unit tests of the units split out of ``build_api_context``: freshness/ETag helpers, sub-route cache,
overview helpers and the app lifespan (warmup join + shutdown of the owned live-desk service)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest import mock

from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
import pytest
from starlette.requests import Request

import hl_quant.api.app as api_app
from hl_quant.api.analytics_cache import AnalyticsVersion
from hl_quant.api.app import create_app
from hl_quant.api.context import make_lifespan
from hl_quant.api.freshness import FreshnessEvaluator, freshness_validator, maybe_not_modified, weak_etag
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.overview_payload import overview_health_flags, strip_overview_internal_bloat
from hl_quant.api.subroute_cache import SubrouteCache, lru_put

NOW_S = 1_800_000_000.0


def _clock(wall: float = NOW_S, mono: float = 1_000.0) -> SimpleNamespace:
    return SimpleNamespace(time=lambda: wall, monotonic=lambda: mono)


def _request(if_none_match: str | None = None) -> Request:
    headers = [] if if_none_match is None else [(b"if-none-match", if_none_match.encode())]
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "query_string": b""})


def _write_json(path: Path, doc: dict[str, Any], *, mtime_s: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    if mtime_s is not None:
        os.utime(path, (mtime_s, mtime_s))


# --------------------------------------------------------------------------- freshness helpers


def test_freshness_validator_flags_missing_and_expired_artifacts() -> None:
    files = {"fresh": "a.json", "old": "b.json", "missing": "c.json", "default_sla": "d.json"}
    sla = {"fresh": 10, "old": 10, "missing": 10}
    stats = (
        ("a.json", int((NOW_S - 5 * 60) * 1e9), 1, 1),
        ("b.json", int((NOW_S - 11 * 60) * 1e9), 1, 1),
        ("d.json", int((NOW_S - 299 * 60) * 1e9), 1, 1),
    )
    fp = (True, 0, 1, False, stats)
    bucket, flags = freshness_validator(fp, artifact_files=files, sla_minutes=sla, now_s=NOW_S, max_age_bucket_s=120)
    assert bucket == int(NOW_S // 120)
    assert dict(flags) == {"fresh": False, "old": True, "missing": True, "default_sla": False}
    # An fp without artifact stats marks everything missing (stale).
    _, flags_empty = freshness_validator((True,), artifact_files=files, sla_minutes=sla, now_s=NOW_S)
    assert all(stale for _, stale in flags_empty)
    # A zero/negative bucket never divides by zero.
    assert freshness_validator(fp, artifact_files={}, sla_minutes={}, now_s=NOW_S, max_age_bucket_s=0)[0] == int(NOW_S)


def test_weak_etag_ignores_ttl_bucket_but_tracks_content_build_route_and_extra() -> None:
    fp = (True, 7, 42, False, (("a.json", 1, 2, 3),))
    etag = weak_etag("sha1", "overview:all", fp)
    assert etag.startswith('W/"') and etag.endswith('"') and len(etag) == 2 + 16 + 2
    assert weak_etag("sha1", "overview:all", (True, 8, 42, False, fp[4])) == etag
    assert weak_etag("sha2", "overview:all", fp) != etag
    assert weak_etag("sha1", "overview:summary", fp) != etag
    assert weak_etag("sha1", "overview:all", fp, extra=(1,)) != etag
    assert weak_etag("sha1", "overview:all", (True, 7, 42, False, (("a.json", 9, 2, 3),))) != etag


@pytest.mark.parametrize(
    ("header", "expect_304"),
    [
        (None, False),
        ('W/"abc"', True),
        ('"abc"', True),
        ('W/"zzz", W/"abc"', True),
        ("*", True),
        ('W/"zzz"', False),
    ],
)
def test_maybe_not_modified_matches_weakly_and_always_sets_etag(header: str | None, expect_304: bool) -> None:
    response = Response()
    out = maybe_not_modified(_request(header), response, 'W/"abc"')
    assert response.headers["ETag"] == 'W/"abc"'
    if expect_304:
        assert out is not None and out.status_code == 304
        assert out.headers["ETag"] == 'W/"abc"' and out.headers["Cache-Control"] == "no-store"
    else:
        assert out is None


def _evaluator(root: Path, clock: Any = None) -> FreshnessEvaluator:
    return FreshnessEvaluator(
        api=api_app, data_root=root, build_sha="unit", cache_lock=threading.Lock(), clock=clock or _clock()
    )


def test_worker_state_signature_ignores_heartbeats_and_follows_job_states(tmp_path: Path) -> None:
    ev = _evaluator(tmp_path)
    assert ev.worker_state_signature() == ()
    status = tmp_path / api_app.ARTIFACT_FILES["worker_status"]
    jobs = [{"name": "autopilot", "state": "ok", "enabled": True}]
    _write_json(status, {"heartbeat_utc": "t1", "build_sha": "b1", "jobs": jobs}, mtime_s=NOW_S - 30)
    sig = ev.worker_state_signature()
    assert sig and sig[1] == "b1"
    _write_json(status, {"heartbeat_utc": "t2", "build_sha": "b1", "jobs": jobs}, mtime_s=NOW_S - 15)
    assert ev.worker_state_signature() == sig
    _write_json(status, {"heartbeat_utc": "t3", "build_sha": "b1", "jobs": [{**jobs[0], "state": "running"}]}, mtime_s=NOW_S)
    assert ev.worker_state_signature() != sig


def test_artifact_fingerprint_drops_heartbeat_fields_of_deploy_epoch(tmp_path: Path) -> None:
    ev = _evaluator(tmp_path)
    epoch = tmp_path / "deploy_epoch.json"
    _write_json(epoch, {"epoch_id": "e1", "last_seen_ms": 1, "last_seen_utc": "x"})
    stable = ev.artifact_fingerprint(1, include_worker_status=False, include_ttl_bucket=False)
    _write_json(epoch, {"epoch_id": "e1", "last_seen_ms": 2, "last_seen_utc": "y"})
    assert ev.artifact_fingerprint(1, include_worker_status=False, include_ttl_bucket=False) == stable
    _write_json(epoch, {"epoch_id": "e2", "last_seen_ms": 2})
    assert ev.artifact_fingerprint(1, include_worker_status=False, include_ttl_bucket=False) != stable
    # The full fingerprint still follows the raw file (mtime/size), and the TTL bucket comes from the clock.
    full = ev.artifact_fingerprint(1, ttl_seconds=30)
    assert full[1] == int(1_000.0 // 30)
    assert any(entry[0] == "deploy_epoch.json" and entry[1] > 0 for entry in full[4])


def test_subroute_fingerprint_buckets_on_the_injected_clock(tmp_path: Path) -> None:
    wall = {"t": NOW_S}
    ev = _evaluator(tmp_path, SimpleNamespace(time=lambda: wall["t"], monotonic=lambda: 1.0))
    fp = ev.subroute_fingerprint("route", ttl_seconds=120)
    assert ev.subroute_fingerprint("route", ttl_seconds=120) == fp
    wall["t"] += 120
    assert ev.subroute_fingerprint("route", ttl_seconds=120) != fp
    version = AnalyticsVersion(etag='W/"x"', expose_addresses=False)
    assert ev.subroute_fingerprint("route", source_version=version, ttl_seconds=2) == (version, int(wall["t"] // 2))
    with_watch = ev.subroute_fingerprint("route", include_risk_watch=True)
    assert with_watch[0][1] == (-1, -1, -1)
    fresh = ev.subroute_fingerprint("route", include_freshness=True)
    assert fresh[1][0] == int(wall["t"] // 120)


def test_analytics_version_is_stable_until_inputs_or_buckets_change(tmp_path: Path) -> None:
    wall = {"t": NOW_S}
    ev = _evaluator(tmp_path, SimpleNamespace(time=lambda: wall["t"], monotonic=lambda: 1.0))
    v1 = ev.analytics_version("itd", None)
    assert v1 == ev.analytics_version("itd", None)
    assert ev.analytics_version("7d", None) != v1
    wall["t"] += 300
    assert ev.analytics_version("itd", None) != v1


# --------------------------------------------------------------------------- sub-route cache


def _cache(**kwargs: Any) -> SubrouteCache:
    return SubrouteCache(lock=threading.Lock(), sanitize=lambda raw: {"clean": raw}, **kwargs)


def test_lru_put_moves_to_end_and_evicts_oldest() -> None:
    od: OrderedDict[str, Any] = OrderedDict()
    for key in ("a", "b", "c"):
        lru_put(od, key, key, 3)
    lru_put(od, "a", "a2", 3)
    lru_put(od, "d", "d", 3)
    assert list(od) == ["c", "a", "d"] and od["a"] == "a2"


def test_subroute_cache_hits_until_the_fingerprint_changes_and_sanitizes_once() -> None:
    cache = _cache()
    calls: list[int] = []

    def build() -> int:
        calls.append(1)
        return len(calls)

    assert cache.get_or_build("k", "fp1", build) == {"clean": 1}
    assert cache.get_or_build("k", "fp1", build) == {"clean": 1}
    assert len(calls) == 1
    assert cache.get_or_build("k", "fp2", build) == {"clean": 2}
    assert len(calls) == 2


def test_subroute_cache_is_lru_bounded_and_keeps_hot_keys() -> None:
    cache = _cache(max_entries=3)
    for key in ("hot", "a", "b"):
        cache.get_or_build(key, "fp", lambda key=key: key)
    cache.get_or_build("hot", "fp", lambda: pytest.fail("hot key rebuilt"))
    cache.get_or_build("c", "fp", lambda: "c")
    assert list(cache.entries) == ["b", "hot", "c"]


def test_subroute_cache_misses_are_opt_in_and_never_evict_entries() -> None:
    cache = _cache(max_entries=2, max_misses=2)
    cache.get_or_build("hit", "fp", lambda: "x")
    calls: list[str] = []

    def miss(key: str) -> None:
        calls.append(key)
        return None

    # Without cache_none a None result is rebuilt every time.
    assert cache.get_or_build("plain", "fp", lambda: miss("plain")) is None
    assert cache.get_or_build("plain", "fp", lambda: miss("plain")) is None
    assert calls == ["plain", "plain"]
    for i in range(5):
        assert cache.get_or_build(f"m{i}", "fp", lambda i=i: miss(f"m{i}"), cache_none=True) is None
    assert cache.get_or_build("m4", "fp", lambda: miss("again"), cache_none=True) is None
    assert "again" not in calls
    assert list(cache.misses) == ["m3", "m4"] and "hit" in cache.entries
    # A later positive result for the key replaces its remembered miss.
    assert cache.get_or_build("m4", "fp2", lambda: "found", cache_none=True) == {"clean": "found"}
    assert "m4" not in cache.misses


def test_subroute_cache_single_flights_concurrent_misses_of_one_key() -> None:
    cache = _cache()
    started, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def slow() -> str:
        calls.append(1)
        started.set()
        release.wait(5)
        return "v"

    results: list[Any] = []
    threads = [threading.Thread(target=lambda: results.append(cache.get_or_build("k", "fp", slow))) for _ in range(4)]
    for t in threads:
        t.start()
    assert started.wait(5)
    release.set()
    for t in threads:
        t.join(5)
    assert calls == [1] and results == [{"clean": "v"}] * 4


# --------------------------------------------------------------------------- overview helpers


def test_strip_overview_internal_bloat_drops_ring_buffers_only() -> None:
    doc = {
        "hip3_paper_ticks": [1],
        "spot_perp_paper_ticks": [2],
        "autopilot_ticks": [{"tick_ms": 1}],
        "autopilot_equity_curve": [{"tick_ms": 1, "net_equity_usd": 1000.0}],
        "stat_arb_paper": {
            "equity_usd": 1.0,
            "spread_history_by_key": {"x": [1]},
            "positions": {"P": {"qty": 1, "timeline_snapshots": [1, 2]}, "Q": {"qty": 2}},
        },
        "mm_session": {"summaries": {"BTC": {"fills": 3, "tkan_state": {"h": 1}}}, "other": 1},
        "untouched": {"spread_history_by_key": 1},
    }
    out = strip_overview_internal_bloat(doc)
    assert "hip3_paper_ticks" not in out and "spot_perp_paper_ticks" not in out and "autopilot_ticks" not in out
    assert out["autopilot_equity_curve"] == [{"tick_ms": 1, "net_equity_usd": 1000.0}]
    assert out["stat_arb_paper"] == {"equity_usd": 1.0, "positions": {"P": {"qty": 1}, "Q": {"qty": 2}}}
    assert out["mm_session"] == {"summaries": {"BTC": {"fills": 3}}, "other": 1}
    assert out["untouched"] == {"spread_history_by_key": 1}
    assert doc["stat_arb_paper"]["positions"]["P"]["timeline_snapshots"] == [1, 2]  # input untouched


def test_overview_health_flags_lists_only_non_ok_checks() -> None:
    flags, anomalies = overview_health_flags(None)
    assert flags == {
        "overall_status": "OK",
        "summary": {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0},
        "invariants_summary": {},
        "active_alerts": [],
    } and anomalies == []
    doc = {
        "overall_status": "WARN",
        "summary": {"total_checks": 2},
        "checks": [
            {"check_id": "a", "status": "OK", "summary": "fine"},
            {"check_id": "b", "status": "WARN", "summary": "slow", "evidence": {"x": 1}},
            "junk",
        ],
        "active_anomalies": [{"code": "X"}],
    }
    flags, anomalies = overview_health_flags(doc)
    assert flags["active_alerts"] == [{"check_id": "b", "status": "WARN", "summary": "slow"}]
    assert anomalies == [{"code": "X"}]


# --------------------------------------------------------------------------- lifespan


def test_make_lifespan_joins_warmup_and_runs_shutdown_hook() -> None:
    warmed = threading.Event()
    events: list[str] = []

    def warm() -> None:
        warmed.set()

    lifespan = make_lifespan(
        warm_once=warm, logger=api_app.logger, on_shutdown=lambda: events.append("closed"), interval_s=0.01
    )

    async def run() -> None:
        async with lifespan(FastAPI()):
            assert warmed.wait(5)

    asyncio.run(run())
    assert events == ["closed"]
    assert not [t for t in threading.enumerate() if t.name == "hl-api-warmup"]


def test_make_lifespan_survives_a_failing_shutdown_hook() -> None:
    def boom() -> None:
        raise RuntimeError("close failed")

    async def run() -> None:
        async with make_lifespan(warm_once=None, logger=api_app.logger, on_shutdown=boom)(FastAPI()):
            pass

    asyncio.run(run())


def _service_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith(("hl-live-desk-", "hl-api-warmup"))]


def test_app_lifespan_closes_only_the_live_desk_service_it_owns(tmp_path: Path) -> None:
    owned_close = mock.patch.object(LiveDeskService, "close", autospec=True, side_effect=LiveDeskService.close)
    with owned_close as close_spy:
        with TestClient(create_app(data_root=tmp_path, warmup=False)):
            pass
        assert close_spy.call_count == 1

    injected = mock.create_autospec(LiveDeskService, instance=True)
    with TestClient(create_app(data_root=tmp_path, warmup=False, live_service=injected)):
        pass
    injected.close.assert_not_called()


def _app_with_tracked_service(tmp_path: Path, **kwargs: Any) -> tuple[FastAPI, LiveDeskService]:
    created: list[LiveDeskService] = []
    real_init = LiveDeskService.__init__

    def tracking_init(self: LiveDeskService, *args: Any, **init_kwargs: Any) -> None:
        real_init(self, *args, **init_kwargs)
        created.append(self)

    with mock.patch.object(LiveDeskService, "__init__", tracking_init):
        app = create_app(data_root=tmp_path, **kwargs)
    (svc,) = created
    return app, svc


def _wait_until(predicate: Any, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def test_repeated_app_lifecycles_do_not_leak_service_or_warmup_threads(tmp_path: Path) -> None:
    def one_lifecycle() -> None:
        app, svc = _app_with_tracked_service(tmp_path, warmup=True)
        with TestClient(app) as client:
            # Start a thread in every pool like live requests would, without touching the network.
            for pool in (svc._account_pool, svc._arb_pool, svc._bg_pool):
                assert pool.submit(lambda: 1).result(5) == 1
            assert client.get("/api/v1/healthz").status_code == 200

    baseline = len(_service_threads())
    for _ in range(4):
        one_lifecycle()
    assert _wait_until(lambda: len(_service_threads()) <= baseline), [t.name for t in _service_threads()]


def test_owned_live_desk_pools_are_shut_down_on_exit(tmp_path: Path) -> None:
    app, svc = _app_with_tracked_service(tmp_path, warmup=False)
    with TestClient(app):
        assert svc._account_pool.submit(lambda: 1).result(5) == 1
        svc._client()
    with pytest.raises(RuntimeError):
        svc._account_pool.submit(lambda: None)
    assert svc._shared_client is None
