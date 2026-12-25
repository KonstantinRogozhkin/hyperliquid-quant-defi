"""Regression tests for the per-position two-leg spread history behind the Portfolio deal modal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hl_quant import hl_position_spread as ps
from hl_quant.api.app import create_app
from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

H = ps.HOUR_MS
NOW = 1_796_436_000_000 + 30 * 60_000  # 30 min into an hour
OPENED = NOW - 5 * H


def _write(root: Path, rel: str, payload: dict[str, Any]) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _hourly(start_px: float, step: float, n: int = 12) -> dict[int, float]:
    first = ps._hour(NOW) - (n - 1) * H
    return {first + i * H: start_px + i * step for i in range(n)}


def _hip3_state() -> dict[str, Any]:
    return {
        "positions": {
            "NATGAS": {
                "base_symbol": "NATGAS",
                "short_symbol": "lighter:158",
                "long_symbol": "xyz:NATGAS",
                "short_dex": "lighter",
                "long_dex": "xyz",
                "direction": "Short lighter:158 / Long xyz:NATGAS",
                "opened_ms": OPENED,
                "entry_short_px": 3.5040,
                "entry_long_px": 3.5000,
                "last_short_px": 3.5220,
                "last_long_px": 3.5200,
            }
        }
    }


def test_hip3_legs_map_to_hl_and_lighter_candle_sources() -> None:
    info = ps.resolve_position(_hip3_state(), "hip3_paper", "NATGAS")
    assert info is not None and info["kind"] == "same_asset"
    legs = {lg["side"]: lg for lg in info["legs"]}
    assert (legs["long"]["fetch_venue"], legs["long"]["fetch_symbol"]) == ("hl", "xyz:NATGAS")
    assert (legs["short"]["fetch_venue"], legs["short"]["fetch_symbol"]) == ("lighter", "158")
    assert ps.resolve_position(_hip3_state(), "hip3_paper", "BTC") is None


def test_build_payload_same_asset(tmp_path: Path) -> None:
    _write(tmp_path, "hl_hip3_paper/state.json", _hip3_state())

    def fake_fetch(venue: str, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
        return _hourly(3.50, 0.002) if venue == "hl" else _hourly(3.503, 0.002)

    out = ps.build_position_spread_payload(tmp_path, "hip3_paper", "NATGAS", now_ms=NOW, fetch_closes=fake_fetch)
    assert out is not None
    assert out["kind"] == "same_asset"
    # entry basis = (short - long) / long
    assert out["entry_spread_bps"] == pytest.approx((3.5040 - 3.5000) / 3.5000 * 1e4, abs=1e-3)
    assert out["current_spread_bps"] == pytest.approx((3.5220 - 3.5200) / 3.5200 * 1e4, abs=1e-3)
    assert out["spread_change_bps"] == pytest.approx(out["current_spread_bps"] - out["entry_spread_bps"], abs=1e-3)
    ts = [p["ts_ms"] for p in out["points"]]
    assert ts == sorted(ts) and OPENED in ts and ts[-1] == NOW
    assert len(out["points"]) == 12 + 2
    assert all(p["spread_bps"] is not None for p in out["points"])
    assert out["sources"] == ["candles:hl", "candles:lighter", "engine_last_mark"]
    assert all(lg["has_history"] for lg in out["legs"])
    assert out["warnings"] == []


def test_engine_snapshots_override_candles_for_their_hour(tmp_path: Path) -> None:
    state = _hip3_state()
    snap_ts = ps._hour(NOW) - 2 * H + 24 * 60_000
    state["positions"]["NATGAS"]["timeline_snapshots"] = [{"ts_ms": snap_ts, "px_long": 9.0, "px_short": 9.9}]
    _write(tmp_path, "hl_hip3_paper/state.json", state)
    out = ps.build_position_spread_payload(
        tmp_path, "hip3_paper", "NATGAS", now_ms=NOW,
        fetch_closes=lambda v, s, a, b: _hourly(3.50, 0.002),
    )
    assert out is not None
    by_ts = {p["ts_ms"]: p for p in out["points"]}
    assert snap_ts in by_ts and by_ts[snap_ts]["long_px"] == 9.0
    assert ps._hour(snap_ts) not in by_ts
    assert "engine_snapshots" in out["sources"]


def test_fetch_failure_degrades_to_engine_marks(tmp_path: Path) -> None:
    _write(tmp_path, "hl_hip3_paper/state.json", _hip3_state())

    def boom(venue: str, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
        raise TimeoutError("upstream slow")

    out = ps.build_position_spread_payload(tmp_path, "hip3_paper", "NATGAS", now_ms=NOW, fetch_closes=boom)
    assert out is not None
    assert [p["ts_ms"] for p in out["points"]] == [OPENED, NOW]
    assert len(out["warnings"]) == 2 and all("TimeoutError" in w for w in out["warnings"])
    assert not any(lg["has_history"] for lg in out["legs"])


def test_cex_dex_short_hl_and_unit_rescale(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hl_cex_dex_paper/state.json",
        {
            "positions": {
                "kPEPE": {
                    "coin": "kPEPE",
                    "cex_venue": "okx",
                    "cex_raw_symbol": "PEPE-USDT-SWAP",
                    "hl_sign": -1.0,
                    "direction": "Long OKX / Short HL",
                    "opened_ms": OPENED,
                    "entry_hl_mark_px": 0.0101,
                    "entry_cex_mark_px": 0.0100,
                    "last_hl_px": 0.0102,
                    "last_cex_px": 0.0102,
                }
            }
        },
    )

    def fake_fetch(venue: str, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
        # OKX quotes per single token (1000x smaller than HL's kPEPE)
        return _hourly(0.0000100, 0.0000001) if venue == "okx" else _hourly(0.0100, 0.0001)

    out = ps.build_position_spread_payload(tmp_path, "cex_dex_paper", "kPEPE", now_ms=NOW, fetch_closes=fake_fetch)
    assert out is not None
    legs = {lg["side"]: lg for lg in out["legs"]}
    assert legs["long"]["venue"] == "okx" and legs["short"]["venue"] == "hl"
    candle_pts = [p for p in out["points"] if p["ts_ms"] not in (OPENED, NOW)]
    assert candle_pts and all(0.005 < p["long_px"] < 0.02 for p in candle_pts)


def test_stat_arb_pair_derives_entry_from_candles(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hl_stat_arb_paper/state.json",
        {
            "positions": {
                "xyz:NVDA/xyz:AVGO": {
                    "coin_a": "xyz:NVDA",
                    "coin_b": "xyz:AVGO",
                    "sign_a": 1.0,
                    "direction": "Long xyz:NVDA / Short xyz:AVGO",
                    "opened_ms": OPENED,
                    "entry_z": -2.1,
                    "last_px_a": 110.0,
                    "last_px_b": 300.0,
                }
            }
        },
    )

    def fake_fetch(venue: str, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
        return _hourly(100.0, 1.0) if symbol == "xyz:NVDA" else _hourly(300.0, 0.0)

    out = ps.build_position_spread_payload(
        tmp_path, "stat_arb_paper", "xyz:NVDA/xyz:AVGO", now_ms=NOW, fetch_closes=fake_fetch
    )
    assert out is not None and out["kind"] == "pair" and out["entry_z"] == -2.1
    legs = {lg["side"]: lg for lg in out["legs"]}
    entry_a = _hourly(100.0, 1.0)[ps._hour(OPENED)]
    assert legs["long"]["entry_px"] == entry_a
    assert out["entry_spread_bps"] == 0.0
    assert out["current_spread_bps"] == pytest.approx((110.0 / entry_a - 1.0) * 1e4, abs=1e-3)


def test_autopilot_cta_single_leg_and_reserve(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "hl_autopilot/state.json",
        {
            "cta_state": {"weights": {"BTC": -0.2}, "leg_opened_ms": {"BTC": OPENED}, "last_closes": {"BTC": 90000.0}},
            "sleeve_allocations_usd": {"hlp_savings_reserve": 77_500.0},
        },
    )
    out = ps.build_position_spread_payload(
        tmp_path, "autopilot", "BTC (CTA)", now_ms=NOW, fetch_closes=lambda v, s, a, b: _hourly(91000.0, -50.0)
    )
    assert out is not None and out["kind"] == "single"
    assert out["legs"][0]["side"] == "short" and out["legs"][0]["entry_px"] is not None
    assert all(p["long_px"] is None and p["short_px"] for p in out["points"])
    reserve = ps.build_position_spread_payload(tmp_path, "autopilot", "HLP Savings (31.0%)", now_ms=NOW)
    assert reserve is not None and reserve["kind"] == "reserve" and reserve["points"] == []
    assert ps.build_position_spread_payload(tmp_path, "autopilot", "ETH (CTA)", now_ms=NOW) is None
    assert ps.build_position_spread_payload(tmp_path, "autopilot", "FAKE_RESERVE", now_ms=NOW) is None


@pytest.mark.parametrize(
    ("pos", "expected"),
    [
        ({"last_long_px": 2.0, "last_short_px": 2.1}, {"px_long": 2.0, "px_short": 2.1}),
        ({"last_hl_px": 5.0, "last_cex_px": 5.1, "hl_sign": -1.0}, {"px_long": 5.1, "px_short": 5.0}),
        ({"last_hl_px": 5.0, "last_other_px": 5.1, "hl_sign": 1.0}, {"px_long": 5.0, "px_short": 5.1}),
        ({"last_px_a": 10.0, "last_px_b": 20.0, "sign_a": -1.0}, {"px_long": 20.0, "px_short": 10.0}),
        ({"last_spot_px": 7.0, "last_perp_px": 7.1}, {"px_long": 7.0, "px_short": 7.1}),
        ({"last_long_px": 0.0, "last_short_px": 2.1}, None),
        ({"cum_funding_usd": 1.0}, None),
    ],
)
def test_extract_leg_marks_families(pos: dict[str, Any], expected: dict[str, float] | None) -> None:
    assert ps.extract_leg_marks(pos) == expected


def test_timeline_snapshot_records_leg_marks() -> None:
    state: dict[str, Any] = {"positions": {"NATGAS": dict(_hip3_state()["positions"]["NATGAS"])}}
    stamp_strategy_tick_artifacts(state, [], build_sha="deadbeef", ts_ms=NOW)
    snap = state["positions"]["NATGAS"]["timeline_snapshots"][-1]
    assert snap["px_long"] == 3.52 and snap["px_short"] == 3.522
    state_no_px: dict[str, Any] = {"positions": {"X": {"opened_ms": OPENED, "cum_funding_usd": 1.0}}}
    stamp_strategy_tick_artifacts(state_no_px, [], build_sha="deadbeef", ts_ms=NOW)
    assert "px_long" not in state_no_px["positions"]["X"]["timeline_snapshots"][-1]


def test_fetch_hourly_closes_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    ps.clear_cache()
    calls = {"n": 0}

    def counting(client: Any, symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
        calls["n"] += 1
        base = ps._hour(start_ms)
        return {base: 1.0, base + H: float("nan"), base + 2 * H: -1.0}

    monkeypatch.setitem(ps._FETCHERS, "hl", counting)
    first = ps.fetch_hourly_closes("hl", "BTC", NOW - 3 * H, NOW)
    second = ps.fetch_hourly_closes("hl", "BTC", NOW - 3 * H + 60_000, NOW + 60_000)
    # A close belongs to the end of its bar, not to the hour the bar opened.
    assert first == second == {ps._hour(NOW - 3 * H) + H: 1.0}
    assert calls["n"] == 1
    assert ps.fetch_hourly_closes("unknown_venue", "BTC", NOW - H, NOW) == {}
    ps.clear_cache()


def test_api_spread_history_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "hl_hip3_paper/state.json", _hip3_state())
    monkeypatch.setattr(ps, "fetch_hourly_closes", lambda v, s, a, b: _hourly(3.5, 0.001))
    client = TestClient(create_app(data_root=tmp_path, build_sha="deadbeef"))

    ok = client.get("/api/v1/positions/spread-history", params={"strategy_id": "hip3_paper", "symbol": "NATGAS"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["kind"] == "same_asset" and len(body["points"]) >= 3
    assert ok.headers.get("cache-control", "").startswith("no-store")

    assert client.get("/api/v1/positions/spread-history", params={"strategy_id": "nope", "symbol": "NATGAS"}).status_code == 404
    assert (
        client.get("/api/v1/positions/spread-history", params={"strategy_id": "hip3_paper", "symbol": "../etc"}).status_code
        == 422
    )
    assert (
        client.get("/api/v1/positions/spread-history", params={"strategy_id": "hip3_paper", "symbol": "<script>"}).status_code
        == 422
    )
    assert client.get("/api/v1/positions/spread-history", params={"strategy_id": "hip3_paper", "symbol": "BTC"}).status_code == 404


def test_reverse_spot_perp_flips_leg_sides() -> None:
    pos = {"direction": "reverse", "entry_spot_px": 10.0, "entry_perp_px": 10.05, "last_spot_px": 10.2, "last_perp_px": 10.21}
    info = ps.resolve_position({"positions": {"HYPE": pos}}, "spot_perp_paper", "HYPE")
    assert info is not None
    legs = {lg["side"]: lg for lg in info["legs"]}
    assert legs["long"]["venue"] == "hl" and legs["long"]["last_px"] == 10.21
    assert legs["short"]["venue"] == "hl_spot" and legs["short"]["last_px"] == 10.2
    assert ps.extract_leg_marks(pos) == {"px_long": 10.21, "px_short": 10.2}
    forward = ps.resolve_position({"positions": {"HYPE": {**pos, "direction": "forward"}}}, "spot_perp_paper", "HYPE")
    assert forward is not None and {lg["side"]: lg["venue"] for lg in forward["legs"]} == {"long": "hl_spot", "short": "hl"}


def test_entry_not_inferred_when_opening_hour_is_outside_candle_history(tmp_path: Path) -> None:
    old_open = NOW - 30 * 24 * H  # older than the 14-day lookback
    _write(
        tmp_path,
        "hl_stat_arb_paper/state.json",
        {"positions": {"A/B": {"coin_a": "A", "coin_b": "B", "sign_a": 1.0, "opened_ms": old_open,
                               "last_px_a": 11.0, "last_px_b": 20.0}}},
    )
    out = ps.build_position_spread_payload(
        tmp_path, "stat_arb_paper", "A/B", now_ms=NOW, fetch_closes=lambda v, s, a, b: _hourly(10.0, 0.1)
    )
    assert out is not None
    assert all(lg["entry_px"] is None for lg in out["legs"])
    assert out["entry_spread_bps"] is None and out["current_spread_bps"] is None
    assert out["entry_px_estimated"] is False
    assert any("entry price unknown" in w for w in out["warnings"])


def test_stat_arb_pair_result_is_weighted_by_leg_notionals(tmp_path: Path) -> None:
    # $1,000 long rising 10% vs $2,000 short rising 8% loses $60 -> -400 bps on the $1,500 average notional
    _write(
        tmp_path,
        "hl_stat_arb_paper/state.json",
        {"positions": {"A/B": {"coin_a": "A", "coin_b": "B", "sign_a": 1.0, "opened_ms": OPENED,
                               "notional_a_usd": 1000.0, "notional_b_usd": 2000.0,
                               "entry_px_a": 100.0, "entry_px_b": 50.0, "last_px_a": 110.0, "last_px_b": 54.0}}},
    )
    out = ps.build_position_spread_payload(tmp_path, "stat_arb_paper", "A/B", now_ms=NOW, fetch_closes=lambda *a: {})
    assert out is not None
    assert out["leg_weights"] == pytest.approx([2 / 3, 4 / 3])
    assert out["current_spread_bps"] == pytest.approx(-400.0, abs=1e-6)
    assert out["current_spread_bps"] * 1500.0 / 1e4 == pytest.approx(-60.0, abs=1e-6)
    assert out["entry_px_estimated"] is False
