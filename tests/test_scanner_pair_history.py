"""Regression tests for the Market Radar scanner-row history (HIP-3 cross-builder and spot+perp)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hl_quant import hl_scanner_pair_history as sp
from hl_quant.api.app import create_app
from hl_quant.hl_position_spread import HOUR_MS as H
from hl_quant.hl_position_spread import _hour

NOW = 1_796_436_000_000 + 30 * 60_000


def _write(root: Path, rel: str, payload: dict[str, Any]) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _hours(n: int = 24) -> list[int]:
    last = _hour(NOW)
    return [last - (n - 1 - i) * H for i in range(n)]


def _seed_hip3(root: Path) -> None:
    _write(
        root,
        "hl_frontier_history/latest_summary.json",
        {"hip3_persistence": [{"base_symbol": "GOOGL", "short_symbol": "xyz:GOOGL", "long_symbol": "io:GOOGL",
                               "latest_apr_pct": 56.3, "clean_streak": 2, "nested": {"x": 1}}]},
    )
    hist = pd.DataFrame(
        [
            {"ts_ms": NOW - 2 * H, "base_symbol": "GOOGL", "short_symbol": "xyz:GOOGL", "long_symbol": "io:GOOGL",
             "spread_apr_pct": 40.0, "oracle_divergence_bps": 1.5, "exec_basis_5k_bps": -3.0,
             "l2_slip_5k_bps": 2.0, "payback_hours_5k": 20.0},
            {"ts_ms": NOW - 30 * 24 * H, "base_symbol": "GOOGL", "short_symbol": "xyz:GOOGL", "long_symbol": "io:GOOGL",
             "spread_apr_pct": 1.0, "oracle_divergence_bps": 1.0, "exec_basis_5k_bps": 0.0,
             "l2_slip_5k_bps": 1.0, "payback_hours_5k": 1.0},
            {"ts_ms": NOW - H, "base_symbol": "GOOGL", "short_symbol": "para:GOOGL", "long_symbol": "io:GOOGL",
             "spread_apr_pct": 99.0, "oracle_divergence_bps": 1.0, "exec_basis_5k_bps": 0.0,
             "l2_slip_5k_bps": 1.0, "payback_hours_5k": 1.0},
        ]
    )
    (root / "hl_frontier_history").mkdir(parents=True, exist_ok=True)
    hist.to_parquet(root / "hl_frontier_history" / "hip3_history.parquet")


def test_hip3_payload_resolves_legs_from_artifacts_and_builds_series(tmp_path: Path) -> None:
    _seed_hip3(tmp_path)
    calls: list[str] = []

    def closes(venue: str, coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
        calls.append(coin)
        assert venue == "hl" and start_ms == _hour(NOW - sp.LOOKBACK_MS)
        base = 285.0 if coin == "io:GOOGL" else 285.2
        return {t: base + i * 0.1 for i, t in enumerate(_hours())}

    def funding(coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
        # short xyz receives 0.00002/h, long io pays 0.00001/h -> net 0.00001/h = 8.76% APR
        rate = 0.00002 if coin == "xyz:GOOGL" else 0.00001
        return {t: rate for t in _hours()}

    out = sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", now_ms=NOW, fetch_closes=closes, fetch_funding=funding)
    assert out is not None
    assert sorted(calls) == ["io:GOOGL", "xyz:GOOGL"]
    assert out["direction"] == "Short xyz:GOOGL / Long io:GOOGL"
    assert {lg["side"]: lg["symbol"] for lg in out["legs"]} == {"long": "io:GOOGL", "short": "xyz:GOOGL"}
    assert len(out["points"]) == 24
    assert out["points"][0]["spread_bps"] == pytest.approx(0.2 / 285.0 * 1e4, abs=1e-3)
    assert len(out["funding"]) == 24
    assert out["funding"][0]["net_apr_pct"] == pytest.approx(8.76, abs=1e-3)
    assert out["stats"]["realized_net_apr_7d_pct"] == pytest.approx(8.76, abs=1e-2)
    assert out["stats"]["funding_positive_share_pct"] == 100.0
    # scanner history: only this leg pair, only inside the 7d window
    assert [p["spread_apr_pct"] for p in out["scanner_history"]] == [40.0]
    # nested objects are not echoed back
    assert out["snapshot"]["latest_apr_pct"] == 56.3 and "nested" not in out["snapshot"]


def test_spot_perp_payload_has_spot_long_and_perp_short_funding_only(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hl_spot_perp_paper/snapshot.json",
        {"opportunities": [{"base_symbol": "HYPE", "spot_pair": "@107", "funding_apr_pct": 39.3,
                            "eligible": False, "reject_reason": "half_life_ratio<2.5"}]},
    )
    funding_calls: list[str] = []

    def funding(coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
        funding_calls.append(coin)
        return {t: -0.00001 if i % 4 == 0 else 0.00002 for i, t in enumerate(_hours())}

    out = sp.build_scanner_pair_payload(
        tmp_path, "spot_perp", "HYPE", now_ms=NOW,
        fetch_closes=lambda v, c, a, b: {t: 63.0 for t in _hours()}, fetch_funding=funding,
    )
    assert out is not None
    assert funding_calls == ["HYPE"]
    assert out["direction"] == "Long @107 / Short HYPE"
    assert all(p["long_apr_pct"] is None for p in out["funding"])
    assert out["stats"]["funding_positive_share_pct"] == 75.0
    assert out["snapshot"]["reject_reason"] == "half_life_ratio<2.5"
    assert out["scanner_history"] == []


def test_network_failure_degrades_with_warnings(tmp_path: Path) -> None:
    _seed_hip3(tmp_path)

    def boom(*_a: Any) -> dict[int, float]:
        raise TimeoutError

    out = sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", now_ms=NOW, fetch_closes=boom, fetch_funding=boom)
    assert out is not None
    assert out["points"] == [] and out["funding"] == []
    assert len(out["warnings"]) == 4
    assert out["stats"]["realized_net_apr_24h_pct"] is None


def test_unknown_rows_and_kinds_return_none(tmp_path: Path) -> None:
    _seed_hip3(tmp_path)
    assert sp.build_scanner_pair_payload(tmp_path, "hip3", "TSLA", now_ms=NOW) is None
    assert sp.build_scanner_pair_payload(tmp_path, "spot_perp", "HYPE", now_ms=NOW) is None
    assert sp.build_scanner_pair_payload(tmp_path, "boros", "HYPE", now_ms=NOW) is None


def test_fetch_hourly_funding_paginates_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    sp.clear_funding_cache()
    posts: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return self._rows

    class FakeClient:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any]) -> FakeResp:
            posts.append(json)
            start = json["startTime"]
            n = 500 if len(posts) == 1 else 3
            return FakeResp([{"time": start + i * H + 15, "fundingRate": "0.00001"} for i in range(n)])

    monkeypatch.setattr(sp.httpx, "Client", FakeClient)
    out = sp.fetch_hourly_funding("HYPE", NOW - 600 * H, NOW)
    again = sp.fetch_hourly_funding("HYPE", NOW - 600 * H + 60_000, NOW)
    assert len(posts) == 2 and posts[1]["startTime"] > posts[0]["startTime"]
    assert len(out) == 502 and out == again  # page 2 starts inside the last hour of page 1 (deduped)
    sp.clear_funding_cache()


def test_api_scanner_pair_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_hip3(tmp_path)
    monkeypatch.setattr(sp, "fetch_hourly_closes", lambda v, c, a, b: {t: 1.0 for t in _hours(4)})
    monkeypatch.setattr(sp, "fetch_hourly_funding", lambda c, a, b: {t: 0.0 for t in _hours(4)})
    client = TestClient(create_app(data_root=tmp_path, build_sha="deadbeef"))
    url = "/api/v1/scanner/pair-history"
    ok = client.get(url, params={"kind": "hip3", "base": "GOOGL"})
    assert ok.status_code == 200 and ok.json()["kind"] == "hip3"
    assert ok.headers.get("cache-control", "").startswith("no-store")
    assert client.get(url, params={"kind": "boros", "base": "GOOGL"}).status_code == 422
    assert client.get(url, params={"kind": "hip3", "base": "xyz:GOOGL/../x"}).status_code == 422
    assert client.get(url, params={"kind": "hip3", "base": "TSLA"}).status_code == 404


def test_hip3_resolves_the_exact_clicked_pair_not_the_stale_persistence_pair(tmp_path: Path) -> None:
    _seed_hip3(tmp_path)
    # the live scan has since reversed direction for GOOGL (short io / long xyz)
    _write(tmp_path, "hl_hip3_arb/snapshot.json",
           {"cross_builder_opps": [{"base_symbol": "GOOGL", "short_symbol": "io:GOOGL", "long_symbol": "xyz:GOOGL",
                                    "spread_apr_pct": 12.0}]})
    closes = lambda v, c, a, b: {t: 1.0 for t in _hours(4)}  # noqa: E731
    funding = lambda c, a, b: {}  # noqa: E731
    live = sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", short="io:GOOGL", long="xyz:GOOGL", source="live",
                                         now_ms=NOW, fetch_closes=closes, fetch_funding=funding)
    assert live is not None and live["direction"] == "Short io:GOOGL / Long xyz:GOOGL"
    assert live["snapshot"]["spread_apr_pct"] == 12.0
    # without explicit legs the live source is preferred when asked, persistence otherwise
    assert sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", source="live", now_ms=NOW, fetch_closes=closes,
                                         fetch_funding=funding)["direction"] == "Short io:GOOGL / Long xyz:GOOGL"
    assert sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", now_ms=NOW, fetch_closes=closes,
                                         fetch_funding=funding)["direction"] == "Short xyz:GOOGL / Long io:GOOGL"
    # a pair the scanner never saw is not resolved (and therefore never fetched)
    assert sp.build_scanner_pair_payload(tmp_path, "hip3", "GOOGL", short="para:GOOGL", long="xyz:GOOGL",
                                         now_ms=NOW, fetch_closes=closes, fetch_funding=funding) is None


def test_reverse_spot_perp_is_long_perp_short_spot_and_earns_negative_funding(tmp_path: Path) -> None:
    _write(tmp_path, "hl_spot_perp_paper/snapshot.json",
           {"opportunities": [{"base_symbol": "FARTCOIN", "spot_pair": "@162", "direction": "reverse",
                               "funding_apr_pct": -54.5, "eligible": False, "reject_reason": "payback>168h"}]})
    out = sp.build_scanner_pair_payload(
        tmp_path, "spot_perp", "FARTCOIN", now_ms=NOW,
        fetch_closes=lambda v, c, a, b: {t: 1.0 for t in _hours(4)},
        fetch_funding=lambda c, a, b: {t: -0.00002 for t in _hours(4)},
    )
    assert out is not None
    assert out["direction"] == "Short @162 / Long FARTCOIN"
    assert {lg["side"]: lg["venue"] for lg in out["legs"]} == {"long": "hl", "short": "hl_spot"}
    # a long perp *receives* negative funding -> positive net carry
    assert all(p["net_apr_pct"] > 0 and p["short_apr_pct"] is None for p in out["funding"])
    assert out["stats"]["funding_positive_share_pct"] == 100.0


def test_spot_perp_falls_back_to_standalone_scanner_snapshot(tmp_path: Path) -> None:
    _write(tmp_path, "hl_spot_perp_arb/snapshot.json",
           {"opportunities": [{"base_symbol": "BTC", "spot_pair": "@142", "funding_apr_pct": 10.9, "eligible": True,
                               "reject_reason": ""}]})
    out = sp.build_scanner_pair_payload(tmp_path, "spot_perp", "BTC", now_ms=NOW,
                                        fetch_closes=lambda *a: {}, fetch_funding=lambda *a: {})
    assert out is not None and out["direction"] == "Long @142 / Short BTC"


def test_api_scanner_pair_history_leg_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_hip3(tmp_path)
    monkeypatch.setattr(sp, "fetch_hourly_closes", lambda v, c, a, b: {})
    monkeypatch.setattr(sp, "fetch_hourly_funding", lambda c, a, b: {})
    client = TestClient(create_app(data_root=tmp_path, build_sha="deadbeef"))
    url = "/api/v1/scanner/pair-history"
    ok = client.get(url, params={"kind": "hip3", "base": "GOOGL", "short": "xyz:GOOGL", "long": "io:GOOGL", "source": "persistence"})
    assert ok.status_code == 200
    assert client.get(url, params={"kind": "hip3", "base": "GOOGL", "short": "xyz:GOOGL"}).status_code == 422
    assert client.get(url, params={"kind": "hip3", "base": "GOOGL", "short": "x/../y", "long": "io:GOOGL"}).status_code == 422
    assert client.get(url, params={"kind": "hip3", "base": "GOOGL", "source": "boros"}).status_code == 422
    assert client.get(url, params={"kind": "hip3", "base": "GOOGL", "short": "flx:GOOGL", "long": "io:GOOGL"}).status_code == 404
