"""Unit & integration tests for the isolated C3 48h forward-paper OOS tracker."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper import (
    C3_4V_VENUES,
    build_forward_paper_view,
    compute_c3_target_weights,
    run_forward_paper_tick,
)
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.api.app import create_app


def _make_synthetic_panel(days: int = 55, *, end_day: str = "2026-12-21") -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    coins = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC"]
    idx = pd.date_range(end=pd.Timestamp(end_day, tz="UTC"), periods=days, freq="D")
    perp_rows = []
    venue_rows = []
    for c_i, coin in enumerate(coins):
        px = 100.0 * (c_i + 1)
        for d in idx:
            px *= float(np.exp(rng.normal(0.0, 0.02)))
            vol = float(rng.uniform(1e6, 2e6))
            perp_rows.append({"day": d, "coin": coin, "close": px, "volume": vol / px, "quote_vol": vol * 10.0})
            for v in C3_4V_VENUES:
                v_vol = float(rng.uniform(500.0, 1500.0))
                if v == "upbit":
                    v_q = v_vol * px * 1500.0
                else:
                    v_q = v_vol * px
                venue_rows.append({"day": d, "venue": v, "coin": coin, "volume": v_vol, "quote_vol": v_q})
    return pd.DataFrame(venue_rows), pd.DataFrame(perp_rows)


def test_c3_signal_is_strictly_causal_shift_1() -> None:
    venue_df, perp_df = _make_synthetic_panel(days=55, end_day="2026-12-21")
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")

    base_w = compute_c3_target_weights(venue_df, perp_df, venues=C3_4V_VENUES, as_of_utc=as_of)
    assert base_w
    assert abs(sum(base_w.values())) < 1e-4
    assert 0.50 <= sum(abs(v) for v in base_w.values()) <= 0.80 + 1e-4
    assert max(abs(v) for v in base_w.values()) <= 0.15 + 1e-4

    # Spike volumes on the INCOMPLETE current day (2026-12-21) -> weights MUST stay identical.
    spiked = venue_df.copy()
    today_mask = (spiked["day"] == pd.Timestamp("2026-12-21", tz="UTC")) & (spiked["coin"] == "SOL")
    spiked.loc[today_mask, "volume"] *= 100.0
    spiked.loc[today_mask, "quote_vol"] *= 100.0
    w_same = compute_c3_target_weights(spiked, perp_df, venues=C3_4V_VENUES, as_of_utc=as_of)
    assert w_same == base_w

    # Spike volumes on the LAST completed day (2026-12-20) -> MUST stay identical because z-score uses shift(1) mean/std,
    # Wait: the observation itself is day 2026-12-20, so changing 2026-12-20 DOES change the signal for 2026-12-21.
    spiked_y = venue_df.copy()
    y_mask = (spiked_y["day"] == pd.Timestamp("2026-12-20", tz="UTC")) & (spiked_y["coin"] == "SOL")
    spiked_y.loc[y_mask, "volume"] *= 100.0
    spiked_y.loc[y_mask, "quote_vol"] *= 100.0
    w_changed = compute_c3_target_weights(spiked_y, perp_df, venues=C3_4V_VENUES, as_of_utc=as_of)
    assert w_changed != base_w


def test_forward_paper_tick_48h_cycle_mtm_and_isolation(tmp_path: Path) -> None:
    venue_df, perp_df = _make_synthetic_panel(days=55, end_day="2026-12-21")
    coins = sorted(perp_df["coin"].unique())
    base_marks = {c: float(perp_df[perp_df["coin"] == c]["close"].iloc[-1]) for c in coins}
    base_funding = {c: 0.0001 for c in coins}
    degraded_health = {
        "coinbase": {"status": "ok", "coins_ok": 10, "coins_err": 0, "last_error": None},
        "kraken": {"status": "ok", "coins_ok": 10, "coins_err": 0, "last_error": None},
        "upbit": {"status": "degraded", "coins_ok": 2, "coins_err": 8, "last_error": "HTTPStatusError"},
        "bitfinex": {"status": "ok", "coins_ok": 10, "coins_err": 0, "last_error": None},
    }

    t0 = datetime(2026, 12, 21, 12, 50, tzinfo=timezone.utc)
    state0 = run_forward_paper_tick(
        tmp_path,
        now_utc=t0,
        fetcher=lambda _p, _n: MarketSnapshot(
            marks=base_marks,
            funding_hourly=base_funding,
            perp_daily=perp_df,
            venue_daily=venue_df,
            venue_health=degraded_health,
        ),
    )
    assert state0["isolated_from_capital"] is True
    assert state0["capital_weight_pct"] == 0.0
    assert state0["venue_health"]["upbit"]["status"] == "degraded"
    c4v_0 = next(c for c in state0["candidates"] if c["candidate_id"] == "C3_4v_comp_48h")
    assert c4v_0["rebalance_cycles"] == 1
    assert c4v_0["active_positions"] >= 6
    assert c4v_0["maker_nav_usd"] > c4v_0["nav_usd"]  # 1.5 bps maker < 5.0 bps taker

    # +4h tick: MTM + funding only, NO rebalance yet (<48h).
    t1 = t0 + timedelta(hours=4)
    bumped_marks = {c: px * (1.01 if c == "BTC" else 1.0) for c, px in base_marks.items()}
    state1 = run_forward_paper_tick(
        tmp_path,
        now_utc=t1,
        fetcher=lambda _p, _n: MarketSnapshot(
            marks=bumped_marks,
            funding_hourly=base_funding,
            perp_daily=perp_df,
            venue_daily=venue_df,
            venue_health=degraded_health,
        ),
    )
    c4v_1 = next(c for c in state1["candidates"] if c["candidate_id"] == "C3_4v_comp_48h")
    assert c4v_1["rebalance_cycles"] == 1
    assert c4v_1["live_hours"] == pytest.approx(4.0, abs=0.05)

    # +48h tick: triggers rebalance #2.
    t2 = t0 + timedelta(hours=48)
    state2 = run_forward_paper_tick(
        tmp_path,
        now_utc=t2,
        fetcher=lambda _p, _n: MarketSnapshot(
            marks=bumped_marks,
            funding_hourly=base_funding,
            perp_daily=perp_df,
            venue_daily=venue_df,
            venue_health=degraded_health,
        ),
    )
    c4v_2 = next(c for c in state2["candidates"] if c["candidate_id"] == "C3_4v_comp_48h")
    assert c4v_2["rebalance_cycles"] == 2

    # Ensure registry.json was untouched and API overview surfaces the isolated summary.
    view = build_forward_paper_view(tmp_path)
    assert view["isolated_from_capital"] is True
    assert view["capital_weight_pct"] == 0.0
    assert "positions" not in view["candidates"][0]  # internal state stripped from public API

    app = create_app(data_root=tmp_path)
    client = TestClient(app)
    resp = client.get("/api/v1/overview?include=summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["forward_paper_summary"]["isolated_from_capital"] is True
    assert body["forward_paper_summary"]["capital_weight_pct"] == 0.0
    assert len(body["forward_paper_summary"]["candidates"]) == 3
    gex_pub = next(c for c in body["forward_paper_summary"]["candidates"] if c["candidate_id"] == "UW_gex_beta_tilt_24h")
    assert gex_pub["status"] == "pending"
    assert gex_pub["capital_weight_pct"] == 0.0

    reg = json.loads(Path("config/promoted_alphas/registry.json").read_text(encoding="utf-8"))
    assert reg["policy"]["max_active_models"] == 67


def test_bitfinex_retries_once_on_429_and_records_status_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from hl_quant.alpha.forward_paper import venues as venues_mod

    class _FakeResp:
        def __init__(self, status_code: int, payload: object = None, headers: dict[str, str] | None = None) -> None:
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.request = httpx.Request("GET", "https://api-pub.bitfinex.com/v2/candles/trade:1D:tBTCUSD/hist")

        def json(self) -> object:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=self.request,
                    response=httpx.Response(self.status_code, request=self.request),
                )

    sleeps: list[float] = []
    calls = {"n": 0}

    class _RetryClient:
        def get(self, url: str, params: dict[str, object] | None = None) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResp(429, headers={"Retry-After": "1.5"})
            return _FakeResp(200, payload=[[1766275200000, 100.0, 105.0, 110.0, 99.0, 25.0]])

    rows = venues_mod._fetch_bitfinex_coin(
        _RetryClient(), "BTC", 1766000000000, 1766300000000, 10, retry_sleep=sleeps.append
    )
    assert calls["n"] == 2
    assert sleeps == [1.5]
    assert len(rows) == 1 and rows[0]["coin"] == "BTC" and rows[0]["venue"] == "bitfinex"

    class _Always429Client:
        def __enter__(self) -> _Always429Client:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str, params: dict[str, object] | None = None) -> _FakeResp:
            if "bitfinex" in url:
                return _FakeResp(429, headers={"Retry-After": "0.5"})
            return _FakeResp(404)

    monkeypatch.setattr(venues_mod, "make_client", lambda **kw: _Always429Client())
    monkeypatch.setattr(venues_mod, "_fetch_hl_contexts", lambda client, coins: ({"BTC": 100.0}, {"BTC": 0.0}))
    monkeypatch.setattr(
        venues_mod,
        "_fetch_hl_perp_daily",
        lambda client, coins, s, e: pd.DataFrame(columns=["day", "coin", "close", "volume", "quote_vol"]),
    )
    monkeypatch.setattr(venues_mod.time, "sleep", lambda _s: None)

    snap = venues_mod.fetch_market_snapshot(
        tmp_path / "venue_cache.parquet",
        now_utc=datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc),
        coins=("BTC",),
        bitfinex_delay_s=0.0,
    )
    assert snap.venue_health["bitfinex"]["coins_err"] == 1
    assert snap.venue_health["bitfinex"]["last_error"] == "HTTPStatusError(429)"
