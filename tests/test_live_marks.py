"""Live prices for the compare page: daemon snapshot reader, held-coin list and the live overlay."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant.api.app import create_app
from hl_quant.hl_live_marks import (
    COIN_MAX_AGE_MS,
    SNAPSHOT_MAX_AGE_MS,
    LiveMarks,
    build_live_overlay,
    is_perp_coin,
    load_live_marks,
    open_position_coins,
)
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload

ROOT = Path(__file__).resolve().parents[1]
DAY_MS = 86_400_000


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _book(mid: float, ts_ms: int) -> dict[str, Any]:
    return {
        "coin": "x",
        "best_bid": mid * 0.9999,
        "best_ask": mid * 1.0001,
        "bid_sz1": 1.0,
        "ask_sz1": 1.0,
        "bid_usd1": mid,
        "ask_usd1": mid,
        "top5_depth_usd": mid * 10,
        "mid_px": mid,
        "spread_bps": 2.0,
        "imbalance5": 0.0,
        "ts_ms": ts_ms,
    }


def _snapshot(now_ms: int, *, books: dict[str, tuple[float, int]], mids: dict[str, float], ws: bool = True, age_ms: int = 1_000) -> dict:
    return {
        "schema_version": 1,
        "seq": 7,
        "ts_ms": now_ms - age_ms,
        "bbo_by_coin": {},
        "books_by_coin": {c: _book(px, ts) for c, (px, ts) in books.items()},
        "recent_trades_by_coin": {},
        "oracle_by_coin": mids,
        "funding_by_coin": {},
        "stale_coins": [],
        "ws_connected": ws,
        "reconnect_count": 0,
        "dropped_messages": 0,
    }


def _seed_books(root: Path, now: int) -> None:
    t0 = now - 5 * DAY_MS
    vr = root / "hl_xs_funding_vr_paper"
    _write_json(
        vr / "state.json",
        {
            "equity_usd": 51_000.0,
            "starting_capital_usd": 50_000.0,
            "positions": {
                "HYPE": {"coin": "HYPE", "side": "long", "qty": 10.0, "entry_px": 50.0, "last_mark_px": 60.0,
                         "notional_usd": 600.0, "signed_notional_usd": 600.0, "net_pnl_usd": 98.5},
                "SOL": {"coin": "SOL", "side": "short", "qty": -6.0, "entry_px": 150.0, "last_mark_px": 150.0,
                        "notional_usd": 900.0, "signed_notional_usd": -900.0, "net_pnl_usd": -12.0},
            },
        },
    )
    pd.DataFrame([{"ts_ms": t0 + i * DAY_MS, "equity_usd": 50_000.0 + 200.0 * i} for i in range(6)]).to_parquet(
        vr / "ticks.parquet", index=False
    )
    ap = root / "hl_autopilot"
    _write_json(
        ap / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "net_equity_usd": 250_500.0,
            "equity_usd": 250_500.0,
            "last_tick_ms": now,
            "sleeves": [{"name": "xs_funding_vr_paper", "actual_weight_pct": 8.0, "allocation_usd": 20_400.0}],
            "actual_weights": {"xs_funding_vr_paper": 0.08, "crisis_cta": 0.05},
            "sleeve_allocations_usd": {"xs_funding_vr_paper": 20_400.0, "crisis_cta": 12_500.0},
            "cta_state": {"positions_qty": {"BTC": -0.1}, "assets": {"BTC": {"mark_px": 50_000.0}}, "cum_pnl_usd": -50.0},
        },
    )
    pd.DataFrame(
        [{"tick_ms": t0 + i * DAY_MS, "equity_usd": 250_000.0 + 100.0 * i, "net_equity_usd": 250_000.0 + 100.0 * i,
          "tier0_lending_apr_pct": 3.65} for i in range(6)]
    ).to_parquet(ap / "ticks.parquet", index=False)
    # A carry book: subscribed for prices, but its P&L keeps tick values. A spot coin is never subscribed.
    _write_json(
        root / "hl_cex_dex_paper" / "state.json",
        {"positions": {"ENA": {"coin": "ENA", "leg_notional_usd": 300.0, "net_pnl_usd": 1.0},
                       "@107": {"coin": "@107", "leg_notional_usd": 999_999.0}}},
    )


def _base_payload(now: int) -> dict[str, Any]:
    return {
        "portfolios": [
            {"id": "autopilot", "equity_usd": 250_500.0, "pnl_usd": 500.0, "open_pnl_usd": None, "return_pct": 0.2},
            {"id": "xs_funding_vr_paper", "equity_usd": 51_000.0, "pnl_usd": 1_000.0, "open_pnl_usd": 86.5,
             "return_pct": 2.0},
            {"id": "crisis_cta", "equity_usd": 12_500.0, "pnl_usd": -50.0, "open_pnl_usd": None, "return_pct": -0.4},
            {"id": "cex_dex_paper", "equity_usd": 10_000.0, "pnl_usd": 5.0, "open_pnl_usd": 1.0, "return_pct": 0.05},
        ]
    }


def test_is_perp_coin_accepts_perps_and_rejects_spot_and_synthetic_keys() -> None:
    assert is_perp_coin("BTC") and is_perp_coin("kPEPE") and is_perp_coin("xyz:NVDA")
    for bad in ("@107", "PURR/USDC", "BTC:settlement_00", "", None, "a" * 30):
        assert not is_perp_coin(bad)


def test_price_is_live_only_for_a_fresh_connected_snapshot() -> None:
    now = 1_000_000_000
    marks = LiveMarks(
        now_ms=now,
        snapshot_ts_ms=now - 1_000,
        ws_connected=True,
        source="hl_live_marks",
        book_mid={"HYPE": (61.0, now - 500), "OLD": (5.0, now - COIN_MAX_AGE_MS - 1)},
        mids={"OLD": 5.5, "SOL": 140.0},
    )
    assert marks.price("HYPE") == (61.0, True)
    # A book that stopped updating falls back to allMids while the socket is up.
    assert marks.price("OLD") == (5.5, True)
    assert marks.price("SOL") == (140.0, True)
    assert marks.price("NOPE") == (None, False)
    assert marks.status()["state"] == "live"

    stale = LiveMarks(now_ms=now, snapshot_ts_ms=now - SNAPSHOT_MAX_AGE_MS - 1, ws_connected=True, source="x",
                      book_mid={"HYPE": (61.0, now)}, mids={"HYPE": 61.0})
    assert stale.price("HYPE") == (None, False)
    assert stale.status()["state"] == "stale" and stale.status()["live"] is False
    down = LiveMarks(now_ms=now, snapshot_ts_ms=now, ws_connected=False, source="x", mids={"HYPE": 61.0})
    assert down.price("HYPE") == (None, False) and down.status()["state"] == "disconnected"
    assert LiveMarks(now_ms=now).status()["state"] == "missing"


def test_load_live_marks_prefers_the_isolated_store_and_falls_back_to_the_bus(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    assert load_live_marks(tmp_path, now_ms=now).status()["state"] == "missing"
    _write_json(tmp_path / "hl_market_data_bus" / "snapshot.json", _snapshot(now, books={}, mids={"BTC": 1.0}))
    assert load_live_marks(tmp_path, now_ms=now).source == "hl_market_data_bus"
    _write_json(tmp_path / "hl_live_marks" / "snapshot.json",
                _snapshot(now, books={"HYPE": (62.0, now - 200)}, mids={"BTC": 2.0}))
    marks = load_live_marks(tmp_path, now_ms=now)
    assert marks.source == "hl_live_marks"
    assert marks.price("HYPE") == (62.0, True) and marks.price("BTC") == (2.0, True)
    # A stale isolated store does not hide a fresh bus snapshot.
    _write_json(tmp_path / "hl_live_marks" / "snapshot.json", _snapshot(now, books={}, mids={}, age_ms=60_000))
    assert load_live_marks(tmp_path, now_ms=now).source == "hl_market_data_bus"
    # Corrupt files read as nothing live.
    (tmp_path / "hl_market_data_bus" / "snapshot.json").write_text("{", encoding="utf-8")
    assert load_live_marks(tmp_path, now_ms=now).status()["live"] is False


def test_open_position_coins_lists_held_perps_by_notional(tmp_path: Path) -> None:
    _seed_books(tmp_path, int(time.time() * 1000))
    coins = open_position_coins(tmp_path)
    assert coins[:3] == ["BTC", "SOL", "HYPE"]  # CTA short 0.1 BTC = $5,000
    assert set(coins) == {"SOL", "HYPE", "ENA", "BTC"}
    assert "@107" not in coins
    assert open_position_coins(tmp_path, max_coins=1) == ["BTC"]


def test_live_overlay_revalues_xs_and_cta_books_and_estimates_the_fund(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(
        tmp_path / "hl_live_marks" / "snapshot.json",
        _snapshot(now, books={"HYPE": (62.0, now - 100)}, mids={"SOL": 145.0, "BTC": 49_000.0}),
    )
    base = _base_payload(now)
    base["portfolios"][0].update(equity_usd=251_500.0, net_equity_usd=250_500.0)
    out = build_live_overlay(tmp_path, base, now_ms=now)
    assert out["marks"]["live"] is True
    vr = out["portfolios"]["xs_funding_vr_paper"]
    # HYPE +10 * (62 - 60) = +20, SOL -6 * (145 - 150) = +30.
    assert vr["pnl_basis"] == "live" and vr["delta_usd"] == 50.0
    assert vr["equity_usd"] == 51_050.0 and vr["pnl_usd"] == 1_050.0 and vr["open_pnl_usd"] == 136.5
    assert vr["return_pct"] == pytest.approx(((1.02 * 51_050.0 / 51_000.0) - 1.0) * 100.0, abs=1e-4)
    by_label = {p["label"]: p for p in vr["positions"]}
    assert by_label["HYPE"] == {"label": "HYPE", "mark_px": 62.0, "pnl_usd": 118.5, "live": True}
    cta = out["portfolios"]["crisis_cta"]
    assert cta["delta_usd"] == 100.0  # -0.1 * (49_000 - 50_000)
    # Carry books keep their tick values.
    assert "cex_dex_paper" not in out["portfolios"]
    fund = out["portfolios"]["autopilot"]
    assert fund["pnl_basis"] == "estimate"
    assert fund["net_equity_usd"] == 250_620.0
    assert fund["equity_usd"] == 251_620.0
    assert fund["return_pct"] == pytest.approx(0.248)
    assert fund["delta_usd"] == pytest.approx(20_400.0 * 50.0 / 51_000.0 + 100.0, abs=0.01)


def test_live_overlay_keeps_tick_values_without_live_prices(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(
        tmp_path / "hl_live_marks" / "snapshot.json",
        _snapshot(now, books={"HYPE": (62.0, now)}, mids={"SOL": 145.0}, age_ms=SNAPSHOT_MAX_AGE_MS + 5_000),
    )
    out = build_live_overlay(tmp_path, _base_payload(now), now_ms=now)
    assert out["marks"]["state"] == "stale"
    vr = out["portfolios"]["xs_funding_vr_paper"]
    assert vr["pnl_basis"] == "tick" and vr["delta_usd"] == 0.0
    assert vr["equity_usd"] == 51_000.0 and vr["open_pnl_usd"] == 86.5 and vr["return_pct"] == 2.0
    assert all(p["live"] is False and p["mark_px"] is None for p in vr["positions"])
    assert out["portfolios"]["autopilot"]["pnl_basis"] == "tick"


def test_live_overlay_partial_when_some_coins_have_no_live_price(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(tmp_path / "hl_live_marks" / "snapshot.json", _snapshot(now, books={"HYPE": (62.0, now)}, mids={}))
    vr = build_live_overlay(tmp_path, _base_payload(now), now_ms=now)["portfolios"]["xs_funding_vr_paper"]
    assert vr["pnl_basis"] == "partial" and vr["live_positions"] == 1 and vr["stale_positions"] == 1
    assert vr["delta_usd"] == 20.0


def test_portfolios_live_route_overlays_the_compare_payload(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(tmp_path / "hl_live_marks" / "snapshot.json",
                _snapshot(now, books={"HYPE": (62.0, now)}, mids={"SOL": 150.0, "BTC": 50_000.0}))
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    resp = client.get("/api/v1/portfolios/live")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    assert body["marks"]["live"] is True
    vr = body["portfolios"]["xs_funding_vr_paper"]
    assert vr["pnl_basis"] == "live" and vr["delta_usd"] == 20.0  # HYPE +10 * (62 - 60)
    assert body["portfolios"]["autopilot"]["pnl_basis"] == "estimate"
    # Without a daemon snapshot the overlay is empty of live values.
    assert build_live_overlay(tmp_path / "nowhere", build_portfolio_compare_payload(tmp_path, analytics={}))["marks"]["live"] is False
    # The tick payload itself is unchanged by the live route.
    assert client.get("/api/v1/portfolios").status_code == 200


def _load_daemon_cli() -> Any:
    script_path = ROOT / "scripts/ops/run_hl_market_data_daemon.py"
    spec = importlib.util.spec_from_file_location("run_hl_market_data_daemon_live", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_daemon_subscribes_to_held_coins_unless_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_books(tmp_path, int(time.time() * 1000))
    mod = _load_daemon_cli()
    coins = mod.resolve_daemon_coins(tmp_path, ["BTC", "ETH"])
    assert coins[:2] == ["BTC", "ETH"]
    assert {"SOL", "HYPE", "ENA"} <= set(coins)
    monkeypatch.setenv("HL_MARKET_DATA_POSITION_COINS", "0")
    assert not {"SOL", "HYPE"} & set(mod.resolve_daemon_coins(tmp_path, ["BTC"]))


def test_daemon_writes_to_the_isolated_snapshot_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_daemon_cli()

    async def fake_run(self: Any, stop_event: Any = None, *, duration_sec: float | None = None) -> dict[str, Any]:
        _ = stop_event
        self.bus.flush_to_store(force=True)
        return {"coins": list(self.coins), "duration_sec": duration_sec or 0.0}

    monkeypatch.setattr(mod.MarketDataDaemon, "run", fake_run)
    out_dir = tmp_path / "hl_live_marks"
    res = CliRunner().invoke(
        mod.app,
        ["--data-root", str(tmp_path), "--coins", "BTC", "--duration-sec", "1", "--snapshot-dir", str(out_dir)],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output.strip().splitlines()[-1])
    assert summary["snapshot_path"] == str(out_dir / "snapshot.json")
    assert (out_dir / "snapshot.json").is_file()
    assert not (tmp_path / "hl_market_data_bus").exists()


def test_live_overlay_estimates_every_virtual_portfolio_from_its_own_state(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(
        tmp_path / "hl_live_marks" / "snapshot.json",
        _snapshot(now, books={"HYPE": (62.0, now - 100)}, mids={"SOL": 145.0, "BTC": 49_000.0, "ETH": 2_100.0}),
    )
    # A neutral portfolio: half the primary's xs allocation and no Crisis-CTA legs of its own.
    _write_json(
        tmp_path / "hl_portfolios" / "evidence" / "state.json",
        {"net_equity_usd": 100_000.0, "sleeve_allocations_usd": {"xs_funding_vr_paper": 10_200.0}},
    )
    # A directional portfolio holds its own CTA quantities, unrelated to the primary fund's.
    _write_json(
        tmp_path / "hl_portfolios" / "max_sharpe" / "state.json",
        {
            "net_equity_usd": 100_000.0,
            "sleeve_allocations_usd": {"crisis_cta": 5_000.0},
            "cta_state": {"positions_qty": {"ETH": 1.0}, "assets": {"ETH": {"mark_px": 2_000.0}}},
        },
    )
    payload = _base_payload(now)
    payload["portfolios"] += [
        {"id": "pf_evidence", "equity_usd": 100_000.0, "pnl_usd": 0.0, "open_pnl_usd": None, "return_pct": 0.0},
        {"id": "pf_max_sharpe", "equity_usd": 100_000.0, "pnl_usd": 0.0, "open_pnl_usd": None, "return_pct": 0.0},
        # Not a valid portfolio id: never turned into a path.
        {"id": "pf_../hl_autopilot", "equity_usd": 1.0, "pnl_usd": 0.0, "open_pnl_usd": None, "return_pct": 0.0},
    ]
    out = build_live_overlay(tmp_path, payload, now_ms=now)["portfolios"]
    evidence = out["pf_evidence"]
    assert evidence["pnl_basis"] == "estimate"
    # The primary's BTC short (+100 live) is not the virtual portfolio's position.
    assert evidence["delta_usd"] == pytest.approx(10_200.0 * 50.0 / 51_000.0, abs=0.01)
    assert evidence["equity_usd"] == pytest.approx(100_010.0, abs=0.01)
    sharpe = out["pf_max_sharpe"]
    assert sharpe["pnl_basis"] == "estimate" and sharpe["delta_usd"] == 100.0  # 1 ETH * (2100 - 2000)
    assert "pf_../hl_autopilot" not in out
    # The primary fund keeps its own estimate.
    assert out["autopilot"]["delta_usd"] == pytest.approx(20_400.0 * 50.0 / 51_000.0 + 100.0, abs=0.01)


def test_virtual_portfolio_without_state_keeps_tick_values(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _seed_books(tmp_path, now)
    _write_json(tmp_path / "hl_live_marks" / "snapshot.json", _snapshot(now, books={"HYPE": (62.0, now)}, mids={"SOL": 145.0}))
    payload = _base_payload(now)
    payload["portfolios"].append(
        {"id": "pf_risk_parity", "equity_usd": 100_000.0, "pnl_usd": 0.0, "open_pnl_usd": None, "return_pct": 0.0}
    )
    row = build_live_overlay(tmp_path, payload, now_ms=now)["portfolios"]["pf_risk_parity"]
    assert row["pnl_basis"] == "tick" and row["delta_usd"] == 0.0 and row["equity_usd"] == 100_000.0
