"""Regression tests for the public trade-timeline 404 path and the ``/overview?include=`` path.

* A trade ID whose prefix names a registered sleeve is looked up in that sleeve only (sidecar ->
  state -> ledger), ``rate_observations.json`` is parsed only for a trade that needs it, and the
  result for every existing ID is identical to the former all-sleeve scan.
* The sub-route cache evicts least-recently-used entries instead of flushing everything at 128
  keys, and remembers timeline 404s under the same fingerprint a hit would use.
* ``?include=`` sanitizes only the requested subset; the output equals filtering the sanitized
  full document.
* A doctor cache miss serves the last good analytics snapshot instead of blocking on a rebuild.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

import hl_quant.api.app as api_app_mod
from hl_quant.api.app import create_app
from hl_quant.api.routers.overview import select_overview_include
from hl_quant.api.sanitization import sanitize_json
from hl_quant.diagnostics.telemetry import trades as trades_mod
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, make_trade_id
from tests.test_telemetry_invariants_and_timeline import _seed_anomaly_rich_workspace

_BOT_TOKEN = "bot123456:" + "A" * 30
_ADDR = "0x" + "ab" * 20


def _freeze_cache_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sub-route fingerprints carry a 120s time bucket; a slow run must not roll it mid-test.
    frozen = time.time()
    monkeypatch.setattr(api_app_mod.time, "time", lambda: frozen)


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _seed_with_rate_observations(tmp_path: Path) -> int:
    now_ms = _seed_anomaly_rich_workspace(tmp_path)
    sa_open = now_ms - 5 * 3_600_000
    _write_json(
        tmp_path / "hl_counterfactual" / "rate_observations.json",
        {"series": {"stat_arb_paper|ETH/BTC|dir:x": [[sa_open + h * 3_600_000 + 60_000, 12.5] for h in range(1, 4)]}},
    )
    return now_ms


def _known_trade_ids(root: Path) -> list[str]:
    ids: set[str] = set()
    for strat, folder in _STRATEGY_FOLDERS.items():
        sidecar = root / folder / "trade_timelines.json"
        if sidecar.is_file():
            ids.update(json.loads(sidecar.read_text(encoding="utf-8")).get("trades", {}))
        closed, opened = trades_mod._extract_strategy_trades(root, strat)
        ids.update(str(row["trade_id"]) for row in [*closed, *opened])
    return sorted(ids)


def _record_reads(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Path], list[str]]:
    reads: list[Path] = []
    extracted: list[str] = []
    orig_read = trades_mod._read_json
    orig_extract = trades_mod._extract_strategy_trades

    def _read(path: Path) -> Any:
        reads.append(Path(path))
        return orig_read(path)

    def _extract(data_root: Path, strategy: str, *args: Any, **kwargs: Any) -> Any:
        extracted.append(strategy)
        return orig_extract(data_root, strategy, *args, **kwargs)

    monkeypatch.setattr(trades_mod, "_read_json", _read)
    monkeypatch.setattr(trades_mod, "_extract_strategy_trades", _extract)
    return reads, extracted


def test_timeline_scoped_lookup_matches_full_scan_for_every_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_ms = _seed_with_rate_observations(tmp_path)
    ids = _known_trade_ids(tmp_path)
    sa_tid = make_trade_id("stat_arb_paper", "ETH/BTC", now_ms - 5 * 3_600_000)
    assert sa_tid in ids and len({tid.split(":", 1)[0] for tid in ids}) >= 3
    probes = [*ids, "boros_paper:NOPE:12345", "bogus:NOPE:1", "spot_perp:BTC:1", "cex_dex_paper"]

    scoped = {tid: trades_mod.build_trade_timeline_payload(tmp_path, tid) for tid in probes}
    monkeypatch.setattr(trades_mod, "_timeline_search_folders", lambda _req: dict(_STRATEGY_FOLDERS))
    full = {tid: trades_mod.build_trade_timeline_payload(tmp_path, tid) for tid in probes}

    assert scoped == full
    assert all(scoped[tid] is not None for tid in ids)
    # The reconstructed stat-arb trade still gets its intermediate points from rate_observations.json.
    sa_timeline = scoped[sa_tid]
    assert sa_timeline is not None and sa_timeline["source"] == "reconstructed"
    assert [s["spot_1h_apr"] for s in sa_timeline["snapshots"][1:-1]] == [12.5, 12.5]


def test_timeline_miss_with_known_prefix_reads_only_its_sleeve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_with_rate_observations(tmp_path)
    reads, extracted = _record_reads(monkeypatch)

    assert trades_mod.build_trade_timeline_payload(tmp_path, "boros_paper:NOPE:12345") is None
    assert extracted == ["boros_paper"]
    assert {p.parent.name for p in reads} == {"hl_boros_paper"}
    assert all(p.name != "rate_observations.json" for p in reads)

    # Unknown prefixes keep the full scan but never touch state ring buffers or the counterfactual file.
    reads.clear()
    extracted.clear()
    assert trades_mod.build_trade_timeline_payload(tmp_path, "bogus:NOPE:1") is None
    assert extracted == list(_STRATEGY_FOLDERS)
    assert all(p.name == "trade_timelines.json" for p in reads)


def test_timeline_404_is_cached_per_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_ms = _seed_with_rate_observations(tmp_path)
    calls: list[str] = []
    orig = api_app_mod.build_trade_timeline_payload

    @functools.wraps(orig)
    def _counted(data_root: Path, trade_id: str) -> Any:
        calls.append(trade_id)
        return orig(data_root, trade_id)

    monkeypatch.setattr(api_app_mod, "build_trade_timeline_payload", _counted)
    _freeze_cache_clock(monkeypatch)
    client = TestClient(create_app(data_root=tmp_path, build_sha="tl", warmup=False))

    missing = make_trade_id("stat_arb_paper", "SOL/BTC", now_ms - 3_600_000)
    for _ in range(3):
        assert client.get(f"/api/v1/trades/{missing}/timeline").status_code == 404
    assert calls == [missing]

    # New data invalidates the remembered 404: the sidecar is part of the fingerprint.
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "trade_timelines.json",
        {
            "trades": {
                missing: {
                    "trade_id": missing,
                    "strategy_id": "stat_arb_paper",
                    "pair": "SOL/BTC",
                    "status": "closed",
                    "snapshots": [{"t_plus_h": 0.0, "ts_ms": now_ms - 3_600_000, "event": "open", "note": _BOT_TOKEN}],
                }
            }
        },
    )
    res = client.get(f"/api/v1/trades/{missing}/timeline")
    assert res.status_code == 200
    assert calls == [missing, missing]
    # Positive results are still redacted.
    assert _BOT_TOKEN not in res.text
    assert res.json()["snapshots"][0]["note"] == "bot[REDACTED]"


def test_subroute_cache_evicts_lru_instead_of_flushing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_with_rate_observations(tmp_path)
    attr_calls = [0]
    orig_diag = api_app_mod.build_testnet_alo_diagnostics

    def _counted_diag(*args: Any, **kwargs: Any) -> Any:
        attr_calls[0] += 1
        return orig_diag(*args, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_testnet_alo_diagnostics", _counted_diag)
    monkeypatch.setattr(
        api_app_mod,
        "build_trade_timeline_payload",
        lambda _root, tid: {
            "trade_id": tid,
            "strategy_id": "stat_arb_paper",
            "pair": "P",
            "status": "closed",
            "source": "ring_buffer",
            "snapshots": [],
        },
    )
    _freeze_cache_clock(monkeypatch)
    client = TestClient(create_app(data_root=tmp_path, build_sha="lru", warmup=False))

    assert client.get("/api/v1/attribution").status_code == 200
    assert attr_calls[0] == 1
    # 200 distinct per-ID keys; the hot route is touched along the way and must survive.
    for i in range(200):
        assert client.get(f"/api/v1/trades/stat_arb_paper:P{i}:1/timeline").status_code == 200
        if i % 50 == 0:
            assert client.get("/api/v1/attribution").status_code == 200
    assert client.get("/api/v1/attribution").status_code == 200
    assert attr_calls[0] == 1


def _old_include_filter(slim_full: dict[str, Any], requested: set[str], health: Any, anomalies: Any) -> dict[str, Any]:
    """The former filter-after-sanitize implementation, verbatim."""
    filtered: dict[str, Any] = {"build_info": slim_full.get("build_info"), "system_health_flags": health}
    if "summary" in requested:
        for k in (
            "generated_at_utc",
            "autopilot",
            "hlp_metrics",
            "spot_perp_paper",
            "cross_dex_paper",
            "cex_dex_paper",
            "hip3_paper",
            "stat_arb_paper",
            "boros_paper",
            "micro_alpha_paper",
            "xsec_alpha_paper",
            "xs_funding_shock_paper",
            "xs_session_vol_paper",
            "xs_clv_pressure_paper",
            "xs_funding_vr_paper",
            "listing_short_paper",
            "promoted_alpha_pool_paper",
            "promoted_alpha_pool_summary",
            "paper",
        ):
            if k in slim_full:
                filtered[k] = slim_full[k]
    if "anomalies" in requested:
        filtered["active_anomalies"] = anomalies
        for k in ("circuit_breaker", "reconciliation", "testnet_risk", "testnet_alo_live"):
            if k in slim_full:
                filtered[k] = slim_full[k]
    if "scheduler" in requested:
        for k in ("worker_status", "artifact_freshness"):
            if k in slim_full:
                filtered[k] = slim_full[k]
    if "payback" in requested and "payback" in slim_full:
        filtered["payback"] = slim_full["payback"]
    for extra_k in requested - {"summary", "anomalies", "scheduler", "payback"}:
        if extra_k in slim_full:
            filtered[extra_k] = slim_full[extra_k]
    return filtered


@pytest.mark.parametrize("expose", ["", "true"])
@pytest.mark.parametrize(
    "requested",
    [
        {"summary"},
        {"anomalies", "scheduler", "payback"},
        {"summary", "anomalies", "scheduler", "payback", "worker_status", "wallet_address", "nope"},
        {"cex_dex_paper", "account_address", "last_error", "autopilot"},
    ],
)
def test_include_subset_equals_filter_of_sanitized_full(
    requested: set[str], expose: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_EXPOSE_ACCOUNT_ADDRESS", expose)
    doc: dict[str, Any] = {
        "build_info": {"sha": "x", "path": Path("/tmp/a")},
        "generated_at_utc": "2027-01-01 00:00 UTC",
        "autopilot": {"nav": float("nan"), "wallet_address": _ADDR, "positions": [{"user": _ADDR, "pnl": -0.0}]},
        "cex_dex_paper": {"last_error": f"failed {_BOT_TOKEN} for {_ADDR}", "errors": [_BOT_TOKEN, 1.5]},
        "circuit_breaker": {"tripped": False, "reason": "k" * 70 + "0x" + "f" * 64},
        "worker_status": {"jobs": [{"name": "a", "last_error": _BOT_TOKEN}], "inf": float("inf")},
        "artifact_freshness": {"x": {"age_minutes": 1.0}},
        "payback": {"open_positions": [{"address": _ADDR}]},
        # Top-level keys that are themselves redaction keys: masked whether or not they are filtered first.
        "wallet_address": _ADDR,
        "account_address": _ADDR,
        "last_error": f"{_BOT_TOKEN} {_ADDR}",
    }
    health = {"overall_status": "OK", "active_alerts": []}
    anomalies = [{"check_id": "INV-01"}]

    expected = _old_include_filter(sanitize_json(doc), set(requested), health, anomalies)
    got = select_overview_include(doc, frozenset(requested), health, anomalies, sanitize_json)
    assert got == expected
    assert list(got) == list(expected)
    assert _BOT_TOKEN not in json.dumps(got)


def test_include_route_sanitizes_only_the_subset_and_matches_full_overview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_with_rate_observations(tmp_path)
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", {"last_error": f"boom {_BOT_TOKEN}", "positions": {}})
    _freeze_cache_clock(monkeypatch)
    client = TestClient(create_app(data_root=tmp_path, build_sha="inc", warmup=False))
    full = client.get("/api/v1/overview").json()

    sanitized_roots: list[set[str]] = []
    orig = api_app_mod.sanitize_json

    def _recording(value: Any) -> Any:
        if isinstance(value, dict):
            sanitized_roots.append(set(value))
        return orig(value)

    monkeypatch.setattr(api_app_mod, "sanitize_json", _recording)
    include = "generated_at_utc,worker_status,circuit_breaker,payback,cex_dex_paper"
    res = client.get(f"/api/v1/overview?include={include}")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert set(body) >= {"build_info", "system_health_flags", "generated_at_utc", "cex_dex_paper"}
    assert {k: body[k] for k in body} == {k: full[k] for k in body}
    assert _BOT_TOKEN not in res.text
    # Only the requested subset went through the recursive redaction pass.
    assert sanitized_roots and max(len(r) for r in sanitized_roots) <= len(include.split(",")) + 1

    # The same (ETag, keys) is served from encoded bytes; a conditional request still gets 304.
    sanitized_roots.clear()
    again = client.get(f"/api/v1/overview?include={include}")
    assert again.content == res.content and not sanitized_roots
    assert client.get(
        f"/api/v1/overview?include={include}", headers={"If-None-Match": res.headers["etag"]}
    ).status_code == 304


def test_doctor_miss_serves_stale_analytics_while_rebuilding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_with_rate_observations(tmp_path)
    release = threading.Event()
    builds = [0]

    def _analytics(_root: Path, **_kwargs: Any) -> dict[str, Any]:
        builds[0] += 1
        if builds[0] > 1:
            assert release.wait(10.0)
        return {"generation": builds[0]}

    seen: list[Any] = []
    orig_doctor = api_app_mod.build_doctor_diagnostics_payload

    def _doctor(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("analytics"))
        return orig_doctor(*args, **kwargs)

    monkeypatch.setattr(api_app_mod, "build_desk_analytics_payload", _analytics)
    monkeypatch.setattr(api_app_mod, "build_doctor_diagnostics_payload", _doctor)
    # Server mode (SWR); without ``with TestClient(...)`` the lifespan warmup thread never starts.
    client = TestClient(create_app(data_root=tmp_path, build_sha="stale", warmup=True))

    assert client.get("/api/v1/overview?include=summary").status_code == 200
    assert seen[-1] == {"generation": 1}

    # New analytics inputs + a doctor miss: the request must not wait for the (blocked) rebuild.
    _write_json(tmp_path / "hl_autopilot" / "state.json", {"risk_telemetry": {"tier0_lending_apr_pct": 4.2}})
    done = threading.Event()
    result: dict[str, Any] = {}

    def _call() -> None:
        result["status"] = client.get("/api/v1/overview?include=anomalies").status_code
        done.set()

    threading.Thread(target=_call, daemon=True).start()
    try:
        assert done.wait(10.0), "include request blocked on a synchronous analytics rebuild"
    finally:
        release.set()
    assert result["status"] == 200
    assert seen[-1] == {"generation": 1}
