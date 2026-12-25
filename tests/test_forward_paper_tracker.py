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
    assert len(body["forward_paper_summary"]["candidates"]) == 127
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
    monkeypatch.setattr(venues_mod, "_fetch_hl_all_contexts", lambda client: ({"BTC": 100.0}, {"BTC": 0.0}, {"BTC": 1e8}))
    monkeypatch.setattr(venues_mod, "fetch_yf_daily_cached", lambda *a, **kw: (pd.DataFrame(), {}, {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "fetch_hl_ext_daily_cached", lambda *a, **kw: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "fetch_hl_ext_4h_cached", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(venues_mod, "fetch_lst_carry_snapshot", lambda *a, **kw: {})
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


def test_carry_rmom_48h_causality_and_dvol_overlay() -> None:
    from hl_quant.alpha.forward_paper import compute_carry_rmom_48h_weights

    _v, perp_df = _make_synthetic_panel(days=45, end_day="2026-12-21")
    coins = sorted(perp_df["coin"].unique())
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    hours = pd.date_range(end=as_of, periods=24 * 5, freq="h")
    hf_rows = []
    for i, c in enumerate(coins):
        fr = (i - len(coins) / 2) * 0.0001
        for h in hours:
            hf_rows.append({"hour_utc": h, "coin": c, "funding_rate": fr, "premium": 0.0})
    hf = pd.DataFrame(hf_rows)

    dvol_days = pd.date_range(end=pd.Timestamp("2026-12-21", tz="UTC"), periods=30, freq="D")
    dvol_calm = pd.DataFrame({"day": dvol_days, "currency": "BTC", "close": 250.0})
    dvol_stress = pd.DataFrame({"day": dvol_days, "currency": "BTC", "close": 5.0})

    w_base = compute_carry_rmom_48h_weights(perp_df, hf, dvol_calm, as_of_utc=as_of, min_coins=8)
    assert w_base is not None and len(w_base) >= 8
    assert abs(sum(w_base.values())) < 1e-4
    gross_base = sum(abs(v) for v in w_base.values())
    assert 0.50 <= gross_base <= 1.00 + 1e-4

    # Stress regime (DVOL < RV21) throttles gross strictly to <= 0.35 * gross_target.
    w_stress = compute_carry_rmom_48h_weights(perp_df, hf, dvol_stress, as_of_utc=as_of, min_coins=8)
    assert w_stress is not None
    gross_stress = sum(abs(v) for v in w_stress.values())
    assert gross_stress <= 0.35 + 1e-4
    assert gross_stress < gross_base

    # Graceful fallback when Deribit DVOL is empty.
    w_nodvol = compute_carry_rmom_48h_weights(perp_df, hf, pd.DataFrame(), as_of_utc=as_of, min_coins=8)
    assert w_nodvol == w_base

    # Strict causality: mutating incomplete current hour/day must NOT alter weights.
    hf_mut = hf.copy()
    hf_mut.loc[hf_mut["hour_utc"] == as_of, "funding_rate"] = 0.5
    perp_mut = perp_df.copy()
    perp_mut.loc[perp_mut["day"] == pd.Timestamp("2026-12-21", tz="UTC"), "close"] *= 5.0
    assert compute_carry_rmom_48h_weights(perp_mut, hf_mut, dvol_calm, as_of_utc=as_of, min_coins=8) == w_base


def test_cascade_absorb_24h_trigger_causality_and_go_flat(tmp_path: Path) -> None:
    from hl_quant.alpha.forward_paper import compute_cascade_absorb_24h_weights

    rng = np.random.default_rng(13)
    bars_idx = pd.date_range(end=pd.Timestamp("2026-12-21T12:00:00Z"), periods=55, freq="4h")
    rows_4h = []
    hf_rows = []
    for coin in ("BTC", "ETH", "SOL", "ARB"):
        for i, ts in enumerate(bars_idx):
            px = 100.0 * (1.0 + float(rng.normal(0.0, 0.005)))
            qv = 1_000_000.0 * (1.0 + float(rng.uniform(-0.05, 0.05)))
            prem = 0.0002
            fr = 0.0001
            # Trigger liquidation cascade on SOL at bar -3 (inside 6-bar = 24h hold window).
            if coin == "SOL" and i == len(bars_idx) - 3:
                px = 82.0
                qv = 5_000_000.0
                prem = -0.0020
                fr = -0.0005
            rows_4h.append({"bar_utc": ts, "coin": coin, "close": px, "volume": qv / px, "quote_vol": qv})
            for h_off in range(4):
                hf_rows.append({"hour_utc": ts + pd.Timedelta(hours=h_off), "coin": coin, "funding_rate": fr, "premium": prem})
    df_4h = pd.DataFrame(rows_4h)
    df_hf = pd.DataFrame(hf_rows)
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")

    w_hit = compute_cascade_absorb_24h_weights(df_4h, df_hf, as_of_utc=as_of)
    assert w_hit == {"SOL": 0.25}

    # Mutating incomplete current 4h bar must NOT change weights.
    df_4h_mut = df_4h.copy()
    df_4h_mut.loc[(df_4h_mut["bar_utc"] == as_of) & (df_4h_mut["coin"] == "ARB"), "close"] = 10.0
    df_4h_mut.loc[(df_4h_mut["bar_utc"] == as_of) & (df_4h_mut["coin"] == "ARB"), "quote_vol"] = 9e8
    assert compute_cascade_absorb_24h_weights(df_4h_mut, df_hf, as_of_utc=as_of) == w_hit

    # Inside tracker: open SOL, then advance 28h with calm bars -> MUST explicitly close to flat!
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    marks = {"BTC": 100.0, "ETH": 100.0, "SOL": 82.0, "ARB": 100.0}
    s0 = run_forward_paper_tick(
        tmp_path,
        now_utc=t0,
        fetcher=lambda _p, _n: MarketSnapshot(
            marks=marks,
            funding_hourly={c: 0.0 for c in marks},
            perp_daily=pd.DataFrame(),
            venue_daily=pd.DataFrame(),
            venue_health={"hyperliquid": {"status": "ok"}},
            hl_funding_hourly=df_hf,
            hl_perp_4h=df_4h,
        ),
    )
    c0 = next(c for c in s0["candidates"] if c["candidate_id"] == "Cascade_absorb_24h")
    assert c0["active_positions"] == 1
    assert c0["rebalance_cycles"] == 1

    later_idx = pd.date_range(end=pd.Timestamp("2026-12-22T16:00:00Z"), periods=55, freq="4h")
    calm_4h = pd.DataFrame(
        [
            {
                "bar_utc": ts,
                "coin": coin,
                "close": 100.0 * (1.0 + float(rng.normal(0.0, 0.005))),
                "volume": 10000.0,
                "quote_vol": 1_000_000.0 * (1.0 + float(rng.uniform(-0.05, 0.05))),
            }
            for coin in marks
            for ts in later_idx
        ]
    )
    calm_hf = pd.DataFrame(
        [{"hour_utc": ts, "coin": coin, "funding_rate": 0.0001, "premium": 0.0002} for coin in marks for ts in later_idx]
    )
    s1 = run_forward_paper_tick(
        tmp_path,
        now_utc=t0 + timedelta(hours=28),
        fetcher=lambda _p, _n: MarketSnapshot(
            marks=marks,
            funding_hourly={c: 0.0 for c in marks},
            perp_daily=pd.DataFrame(),
            venue_daily=pd.DataFrame(),
            venue_health={"hyperliquid": {"status": "ok"}},
            hl_funding_hourly=calm_hf,
            hl_perp_4h=calm_4h,
        ),
    )
    c1 = next(c for c in s1["candidates"] if c["candidate_id"] == "Cascade_absorb_24h")
    assert c1["active_positions"] == 0
    assert c1["gross_exposure_pct"] == 0.0
    assert c1["rebalance_cycles"] == 2


def test_xfund_spread_24h_fades_hl_minus_cex_and_is_causal() -> None:
    from hl_quant.alpha.forward_paper import compute_xfund_spread_24h_weights

    _v, perp_df = _make_synthetic_panel(days=35, end_day="2026-12-21")
    coins = sorted(perp_df["coin"].unique())
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    hours = pd.date_range(end=as_of, periods=12, freq="h")
    hl_rows = []
    cex_rows = []
    for i, c in enumerate(coins):
        # First coins: HL funding << CEX (negative spread -> should go long).
        hl_fr = (i - len(coins) / 2) * 0.00005
        for h in hours:
            hl_rows.append({"hour_utc": h, "coin": c, "funding_rate": hl_fr, "premium": 0.0})
        cex_rows.append({"time_utc": as_of - pd.Timedelta(hours=4), "coin": c, "funding_rate": 0.0001, "venue": "binance"})
    hl_df = pd.DataFrame(hl_rows)
    cex_df = pd.DataFrame(cex_rows)

    w = compute_xfund_spread_24h_weights(perp_df, hl_df, cex_df, as_of_utc=as_of, min_coins=8)
    assert w is not None and len(w) >= 8
    assert abs(sum(w.values())) < 1e-4
    assert max(abs(v) for v in w.values()) <= 0.15 + 1e-6
    assert w[coins[0]] > 0
    assert w[coins[-1]] < 0

    # Mutating current incomplete hour must NOT change weights.
    hl_mut = hl_df.copy()
    hl_mut.loc[hl_mut["hour_utc"] == as_of, "funding_rate"] = 0.99
    assert compute_xfund_spread_24h_weights(perp_df, hl_mut, cex_df, as_of_utc=as_of, min_coins=8) == w


def test_hip3_pead_opt_10d_causality_and_fallbacks(tmp_path: Path) -> None:
    from hl_quant.alpha.forward_paper import compute_hip3_pead_opt_10d_weights

    tickers = ["NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD"]
    hip3_marks = {f"xyz:{t}": 100.0 + i * 10.0 for i, t in enumerate(tickers)}
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")

    earnings_df = pd.DataFrame(
        [
            {"ticker": t, "available_at": "2026-12-18T22:00:00Z", "actual_eps": 1.0 + i * 0.25, "street_mean_est": 1.0}
            for i, t in enumerate(tickers)
        ]
    )
    borrow_df = pd.DataFrame(
        [{"ticker": t, "available_at": "2026-12-20T22:00:00Z", "fee_rate_mean": 0.01 * (len(tickers) - i)} for i, t in enumerate(tickers)]
    )
    opt_df = pd.DataFrame(
        [
            {
                "ticker": t,
                "available_at": "2026-12-20T22:00:00Z",
                "bullish_premium": 1e6 * (i + 1),
                "bearish_premium": 5e5,
            }
            for i, t in enumerate(tickers)
        ]
    )

    # Works with earnings_dates + borrow fallback (matching current live hl_uw_feed/).
    w_fallback = compute_hip3_pead_opt_10d_weights(
        hip3_marks,
        {"earnings_dates": earnings_df, "borrow": borrow_df},
        as_of_utc=as_of,
    )
    assert w_fallback is not None and len(w_fallback) >= 6
    assert all(k.startswith("xyz:") for k in w_fallback)
    assert abs(sum(w_fallback.values())) < 1e-4

    # Works with full options_volume table and ignores future available_at rows.
    future_opt = pd.concat(
        [
            opt_df,
            pd.DataFrame([{"ticker": "NVDA", "available_at": "2026-12-22T00:00:00Z", "bullish_premium": 1e12, "bearish_premium": 0.0}]),
        ],
        ignore_index=True,
    )
    w_full = compute_hip3_pead_opt_10d_weights(
        hip3_marks,
        {"earnings_dates": earnings_df, "options_volume": opt_df},
        as_of_utc=as_of,
    )
    w_future = compute_hip3_pead_opt_10d_weights(
        hip3_marks,
        {"earnings_dates": earnings_df, "options_volume": future_opt},
        as_of_utc=as_of,
    )
    assert w_full is not None and w_full == w_future
    assert w_full["xyz:AMD"] > w_full["xyz:NVDA"]


def test_uw_borrow_tilt_48h_causality_deadband_and_fallback() -> None:
    from hl_quant.alpha.forward_paper import compute_uw_borrow_tilt_48h_weights

    rng = np.random.default_rng(42)
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    days = pd.date_range(end=pd.Timestamp("2026-12-21", tz="UTC"), periods=70, freq="D")
    btc_ret = rng.normal(0.0, 0.02, size=len(days))
    beta_map = {
        "BTC": 1.0,
        "ALT_LOW1": 0.2,
        "ALT_LOW2": 0.35,
        "ALT_MID1": 0.8,
        "ALT_MID2": 1.0,
        "ALT_MID3": 1.2,
        "ALT_MID4": 1.5,
        "ALT_HI1": 2.0,
        "ALT_HI2": 2.25,
        "ALT_HI3": 2.5,
    }
    perp_rows = []
    for coin, beta in beta_map.items():
        px = 100.0
        for i, d in enumerate(days):
            r = btc_ret[i] if coin == "BTC" else beta * btc_ret[i] + float(rng.normal(0.0, 0.002))
            px *= float(np.exp(r))
            perp_rows.append({"day": d, "coin": coin, "close": px, "volume": 1e5, "quote_vol": 1e7})
    perp_df = pd.DataFrame(perp_rows)

    proxy_tickers = ["COIN", "MSTR", "MARA", "RIOT", "CLSK"]
    target_day = pd.Timestamp("2026-12-20", tz="UTC")
    borrow_rows = []
    for tk in proxy_tickers:
        for d in days:
            fee = 0.02 + float(rng.normal(0.0, 0.001))
            if d == target_day:
                fee = 0.12  # Clear positive borrow-fee shock on lagged completed day.
            borrow_rows.append({"ticker": tk, "date": d.strftime("%Y-%m-%d"), "fee_rate_mean": fee})
    borrow_df = pd.DataFrame(borrow_rows)

    w = compute_uw_borrow_tilt_48h_weights(perp_df, borrow_df, as_of_utc=as_of)
    assert w is not None and len(w) >= 6
    assert abs(sum(w.values())) < 1e-4
    assert sum(abs(v) for v in w.values()) <= 0.80 + 1e-4
    assert max(abs(v) for v in w.values()) <= 0.10 + 1e-4
    assert w["ALT_HI3"] > 0.0
    assert w["ALT_LOW1"] < 0.0

    # Strict causality: mutating unlagged as_of_day or adding future rows does not change weights.
    borrow_mut = borrow_df.copy()
    borrow_mut.loc[borrow_mut["date"] == "2026-12-21", "fee_rate_mean"] = 5.0
    borrow_mut = pd.concat(
        [borrow_mut, pd.DataFrame([{"ticker": "COIN", "date": "2026-12-22", "fee_rate_mean": 9.0}])],
        ignore_index=True,
    )
    assert compute_uw_borrow_tilt_48h_weights(perp_df, borrow_mut, as_of_utc=as_of) == w

    # Deadband: flat borrow fees (|z| < 0.20) return explicit flat {}.
    flat_rows = [
        {"ticker": tk, "date": d.strftime("%Y-%m-%d"), "fee_rate_mean": 0.02 + (0.001 if i % 2 == 0 else -0.001)}
        for tk in proxy_tickers
        for i, d in enumerate(days)
    ]
    flat_rows_df = pd.DataFrame(flat_rows)
    flat_rows_df.loc[flat_rows_df["date"] == "2026-12-20", "fee_rate_mean"] = 0.02
    assert compute_uw_borrow_tilt_48h_weights(perp_df, flat_rows_df, as_of_utc=as_of) == {}

    # Missing/empty borrow_df returns None.
    assert compute_uw_borrow_tilt_48h_weights(perp_df, None, as_of_utc=as_of) is None
    assert compute_uw_borrow_tilt_48h_weights(perp_df, pd.DataFrame(), as_of_utc=as_of) is None


def test_mv_carry_48h_causality_direction_and_fallback() -> None:
    from hl_quant.alpha.forward_paper import compute_mv_carry_48h_weights

    venue_df, perp_df = _make_synthetic_panel(days=45, end_day="2026-12-21")
    coins = sorted(perp_df["coin"].unique())
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    hours = pd.date_range(end=as_of, periods=48, freq="h")
    hf_rows = [
        {"hour_utc": h, "coin": c, "funding_rate": (i - len(coins) / 2) * 0.00005, "premium": 0.0}
        for i, c in enumerate(coins)
        for h in hours
    ]
    hf = pd.DataFrame(hf_rows)

    w_base = compute_mv_carry_48h_weights(venue_df, perp_df, hf, as_of_utc=as_of, min_coins=6)
    assert w_base is not None and len(w_base) >= 6
    assert abs(sum(w_base.values())) < 1e-4
    gross = sum(abs(v) for v in w_base.values())
    assert 0.50 <= gross <= 1.00 + 1e-4
    assert max(abs(v) for v in w_base.values()) <= 0.15 + 1e-4

    # Strict causality: mutating incomplete current day/hour must NOT alter weights.
    venue_mut = venue_df.copy()
    venue_mut.loc[(venue_mut["day"] == pd.Timestamp("2026-12-21", tz="UTC")) & (venue_mut["coin"] == "SOL"), "quote_vol"] *= 100.0
    perp_mut = perp_df.copy()
    perp_mut.loc[perp_mut["day"] == pd.Timestamp("2026-12-21", tz="UTC"), "close"] *= 5.0
    hf_mut = hf.copy()
    hf_mut.loc[hf_mut["hour_utc"] == as_of, "funding_rate"] = 0.5
    assert compute_mv_carry_48h_weights(venue_mut, perp_mut, hf_mut, as_of_utc=as_of, min_coins=6) == w_base

    # Directional check: huge spot volume surge on completed prior day + negative HL funding -> SOL rises & > 0.
    venue_sol = venue_df.copy()
    venue_sol.loc[(venue_sol["day"] == pd.Timestamp("2026-12-20", tz="UTC")) & (venue_sol["coin"] == "SOL"), "quote_vol"] *= 100.0
    hf_sol = hf.copy()
    hf_sol.loc[hf_sol["coin"] == "SOL", "funding_rate"] = -0.001
    w_sol = compute_mv_carry_48h_weights(venue_sol, perp_df, hf_sol, as_of_utc=as_of, min_coins=6)
    assert w_sol is not None
    assert w_sol.get("SOL", 0.0) > 0.0
    assert w_sol.get("SOL", 0.0) > w_base.get("SOL", 0.0)

    # Graceful None on empty hl_funding_hourly.
    assert compute_mv_carry_48h_weights(venue_df, perp_df, pd.DataFrame(), as_of_utc=as_of, min_coins=6) is None


def test_goal100_catalog_integrity_and_disjoint_from_core() -> None:
    from hl_quant.alpha.forward_paper.c3_signal import CANDIDATE_SPECS
    from hl_quant.alpha.forward_paper.goal100_catalog import VALID_KERNELS, load_goal100_catalog

    universes, specs = load_goal100_catalog()
    assert len(specs) == 100
    assert len(universes) >= 10
    ids = [s.candidate_id for s in specs]
    assert len(ids) == len(set(ids))
    core_ids = {c.candidate_id for c in CANDIDATE_SPECS}
    assert set(ids).isdisjoint(core_ids)
    assert all(s.kernel in VALID_KERNELS for s in specs)
    assert sum(1 for s in specs if s.tier == "T1_CORE") == 67
    assert sum(1 for s in specs if s.tier == "T2_DIVERSIFIER") == 33


def test_goal100_regime_causality_and_hysteresis() -> None:
    from hl_quant.alpha.forward_paper.regime import build_live_regime_panel, hysteresis_phase

    s = pd.Series(["P1_CALM_TREND", "P1_CALM_TREND", "P3_MACRO_CRISIS", "P1_CALM_TREND", "P3_MACRO_CRISIS", "P3_MACRO_CRISIS", "P3_MACRO_CRISIS"])
    h = hysteresis_phase(s, confirm_days=3)
    assert list(h) == [
        "P1_CALM_TREND",
        "P1_CALM_TREND",
        "P1_CALM_TREND",
        "P1_CALM_TREND",
        "P1_CALM_TREND",
        "P1_CALM_TREND",
        "P3_MACRO_CRISIS",
    ]

    days = pd.date_range("2026-09-01", "2026-12-21", freq="D", tz="UTC")
    yf_rows = []
    for i, d in enumerate(days):
        yf_rows.append({"day": d, "ticker": "^VIX", "open": 16.0, "high": 16.5, "low": 15.5, "close": 16.0, "volume": 0.0})
        yf_rows.append({"day": d, "ticker": "^VIX3M", "open": 18.0, "high": 18.5, "low": 17.5, "close": 18.0, "volume": 0.0})
        yf_rows.append({"day": d, "ticker": "SPY", "open": 500.0 + i * 0.3, "high": 501.0 + i * 0.3, "low": 499.0 + i * 0.3, "close": 500.0 + i * 0.3, "volume": 1e7})
    yf_df = pd.DataFrame(yf_rows)
    _, perp_df = _make_synthetic_panel(days=112, end_day="2026-12-21")
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")

    base = build_live_regime_panel(yf_df, perp_df, None, as_of_utc=as_of)
    assert not base.empty and base.iloc[-1]["phase"] == "P1_CALM_TREND"

    # Mutating incomplete current day must NOT affect regime panel.
    yf_mut = yf_df.copy()
    yf_mut.loc[(yf_mut["day"] == pd.Timestamp("2026-12-21", tz="UTC")) & (yf_mut["ticker"] == "^VIX"), "close"] = 99.0
    mut = build_live_regime_panel(yf_mut, perp_df, None, as_of_utc=as_of)
    assert mut.iloc[-1]["vix"] == base.iloc[-1]["vix"]
    assert mut.iloc[-1]["phase_hyst3"] == base.iloc[-1]["phase_hyst3"]


def test_goal100_all_six_kernels_and_phase_gating() -> None:
    from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
    from hl_quant.alpha.forward_paper.goal100_signals import compute_goal100_target_weights

    _, specs = load_goal100_catalog()
    by_id = {s.candidate_id: s for s in specs}
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    days = pd.date_range("2026-06-01", "2026-12-21", freq="D", tz="UTC")
    rng = np.random.default_rng(7)

    yf_rows = []
    yf_marks = {}
    for tk in ("AAPL", "MSFT", "BIL", "SHY", "BKLN", "UUP", "FLOT", "SPY", "QQQ", "NEE", "DUK", "SO", "AEP", "D", "EXC", "GLD", "SLV", "CPER", "FXY", "UNG"):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(days))))
        for d, p in zip(days, px, strict=True):
            yf_rows.append({"day": d, "ticker": tk, "open": p, "high": p * 1.01, "low": p * 0.99, "close": p, "volume": 1e6})
        yf_marks[f"yf:{tk}"] = float(px[-1])
    yf_df = pd.DataFrame(yf_rows)

    venue_df, perp_df = _make_synthetic_panel(days=120, end_day="2026-12-21")
    perp_df["open"] = perp_df["close"] * 0.998
    perp_df["high"] = perp_df["close"] * 1.01
    perp_df["low"] = perp_df["close"] * 0.99
    bars_4h = pd.date_range(end=as_of - pd.Timedelta(hours=4), periods=120, freq="4h")
    b4_rows = []
    for c in sorted(perp_df["coin"].unique()):
        px = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(bars_4h))))
        for ts, p in zip(bars_4h, px, strict=True):
            b4_rows.append({"bar_utc": ts, "coin": c, "close": float(p), "volume": 1000.0, "quote_vol": float(p * 1000.0)})
    b4_df = pd.DataFrame(b4_rows)

    snap = MarketSnapshot(
        marks={c: 10.0 for c in perp_df["coin"].unique()},
        funding_hourly={c: 0.00001 for c in perp_df["coin"].unique()},
        perp_daily=perp_df,
        venue_daily=venue_df,
        venue_health={},
        hl_perp_4h=b4_df,
        yf_daily=yf_df,
        yf_marks=yf_marks,
    )
    regime_p1 = pd.DataFrame({"phase": ["P1_CALM_TREND"], "phase_hyst3": ["P1_CALM_TREND"], "vix_ts": [0.90]}, index=[as_of.floor("D")])
    regime_p3 = pd.DataFrame({"phase": ["P3_MACRO_CRISIS"], "phase_hyst3": ["P3_MACRO_CRISIS"], "vix_ts": [1.10]}, index=[as_of.floor("D")])

    # 1. Phase-gated vol_hedged_pair (AAPL/MSFT is P4_SPEC_ROTATION -> flat in P1)
    assert compute_goal100_target_weights(by_id["W6_W6_A01__w6_aapl_msft_mom90_p4"], snap, regime_p1, {}, as_of_utc=as_of) == {}
    # 2. Basket carry (ALL phases)
    w_rates = compute_goal100_target_weights(by_id["W1_W1_A08__rates_bil_bkln_carry"], snap, regime_p1, {}, as_of_utc=as_of)
    assert w_rates is not None and len(w_rates) == 3 and all(k.startswith("yf:") for k in w_rates)
    # 3. Phase-gated basket (P1_CALM_TREND -> active in P1, flat in P3)
    w_p1 = compute_goal100_target_weights(by_id["W4_W4_A04__p1_lo_usd_short_rates_iv"], snap, regime_p1, {}, as_of_utc=as_of)
    assert w_p1 is not None and len(w_p1) >= 3
    assert compute_goal100_target_weights(by_id["W4_W4_A04__p1_lo_usd_short_rates_iv"], snap, regime_p3, {}, as_of_utc=as_of) == {}
    # 4. CS equity factor
    w_eq = compute_goal100_target_weights(by_id["W3_W3_A04__cs_amihud_illiq_60d"], snap, regime_p1, {}, as_of_utc=as_of)
    assert w_eq is not None and len(w_eq) >= 5
    # 5. CS crypto 1D factor
    w_c1 = compute_goal100_target_weights(by_id["W1_W1_A03__hm_kurt_qual_hl65"], snap, regime_p1, {}, as_of_utc=as_of)
    assert w_c1 is not None and len(w_c1) >= 5
    # 6. CS crypto 4H factor (P1 specialist -> active in P1, flat in P3)
    w_c4 = compute_goal100_target_weights(by_id["W1_W1_A03__phase_p1_cont_trend_bn4h"], snap, regime_p1, {}, as_of_utc=as_of)
    assert w_c4 is not None and len(w_c4) >= 5
    assert compute_goal100_target_weights(by_id["W1_W1_A03__phase_p1_cont_trend_bn4h"], snap, regime_p3, {}, as_of_utc=as_of) == {}
    # 7. UW/HIP-3 factor gracefully returns None when required UW table is missing.
    assert compute_goal100_target_weights(by_id["W5_W5_A09__skw_rr25_cm60_chg20_bw"], snap, regime_p1, {}, as_of_utc=as_of) is None


def test_super_alpha2_catalog_purity_causality_and_kernels() -> None:
    import ast
    from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
    from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
    from hl_quant.alpha.forward_paper.super_alpha_signals import compute_super_alpha_target_weights

    # 1. Zero forbidden ML frameworks inside forward_paper/
    fp_dir = Path("src/hl_quant/alpha/forward_paper")
    forbidden = {"torch", "mlx", "lightgbm", "xgboost", "catboost"}
    for py_file in fp_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file} imports {node.module}"

    # 2. All 14 specs load cleanly with unique IDs and zero excluded tickers
    universes, specs = load_super_alpha_catalog()
    assert len(specs) == 14
    ids = [s.candidate_id for s in specs]
    assert len(set(ids)) == 14
    assert all(s.group == "super_alpha_2" for s in specs)
    for vals in universes.values():
        assert not ({"CL=F", "CL", "GOLD", "SNDK", "PAXG"} & set(vals))

    # 3. Synthetic snapshot exercising all 14 kernels + strict shift(1) causality
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    rng = np.random.default_rng(42)
    days = pd.date_range("2026-04-01", "2026-12-21", freq="D", tz="UTC")
    g_u, _ = load_goal100_catalog()
    coins = sorted(set(g_u["hl_65"][:14]) | {"BTC", "ETH", "SOL"})
    perp_rows = []
    venue_rows = []
    fr_rows = []
    hfr_rows = []
    for c in coins:
        px = 50.0
        for d in days:
            px *= float(np.exp(rng.normal(0.0, 0.025)))
            vol = float(rng.uniform(1e5, 2e5))
            perp_rows.append({"day": d, "coin": c, "open": px * 0.99, "high": px * 1.03, "low": px * 0.97, "close": px, "volume": vol / px, "quote_vol": vol * 10.0, "num_trades": 500.0})
            for v in ("coinbase", "kraken", "bitfinex"):
                venue_rows.append({"day": d, "venue": v, "coin": c, "volume": 1000.0, "quote_vol": float(1000.0 * px * rng.uniform(0.8, 1.2))})
            fr_rows.append({"time_utc": d, "coin": c, "funding_rate": float(rng.uniform(0.00005, 0.0004)), "venue": "binance"})
            hfr_rows.append({"hour_utc": d, "coin": c, "funding_rate": float(rng.uniform(-0.0001, 0.0005)), "premium": 0.0})
    perp_df = pd.DataFrame(perp_rows)
    venue_df = pd.DataFrame(venue_rows)
    fr_df = pd.DataFrame(fr_rows)
    hfr_df = pd.DataFrame(hfr_rows)
    bars_4h = pd.date_range(end=as_of, periods=120, freq="4h")
    b4_rows = []
    for c in coins:
        px = 20.0
        for ts in bars_4h:
            px *= float(np.exp(rng.normal(0.0, 0.015)))
            b4_rows.append({"bar_utc": ts, "coin": c, "close": px, "volume": 1000.0, "quote_vol": px * 1000.0})
    b4_df = pd.DataFrame(b4_rows)
    yf_tks = sorted({t for vals in universes.values() for t in vals} | {"^VIX", "^VIX3M", "IEF", "UUP", "USO", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL"})
    yf_rows = []
    yf_marks = {}
    for tk in yf_tks:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(days))))
        for d, p in zip(days, px, strict=True):
            yf_rows.append({"day": d, "ticker": tk, "open": float(p), "high": float(p * 1.01), "low": float(p * 0.99), "close": float(p), "volume": 1e6})
        yf_marks[f"yf:{tk}"] = float(px[-1])
    yf_df = pd.DataFrame(yf_rows)
    dvol_df = pd.DataFrame({"day": days, "currency": "BTC", "close": 50.0 + np.cumsum(rng.normal(0.0, 0.8, len(days)))})
    marks = {c: float(perp_df[perp_df["coin"] == c]["close"].iloc[-1]) for c in coins}
    uw_tks = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL"]
    dp_rows = [{"available_at": d, "ticker": tk, "mid_share": float(rng.uniform(0.2, 0.6)), "bid_share": float(rng.uniform(0.1, 0.4)), "ask_share": float(rng.uniform(0.1, 0.4))} for d in days[-70:] for tk in uw_tks]
    gk_rows = [{"available_at": d, "ticker": tk, "charm": float(rng.normal(0.0, 1.0)), "vanna": float(rng.normal(0.0, 1.0))} for d in days[-70:] for tk in uw_tks]
    br_rows = [{"available_at": d, "ticker": tk, "available": float(rng.uniform(1e5, 5e5)), "fee_rate": float(rng.uniform(0.002, 0.02))} for d in days[-70:] for tk in uw_tks]
    uw_tables = {"darkpool": pd.DataFrame(dp_rows), "greek_exposure": pd.DataFrame(gk_rows), "borrow": pd.DataFrame(br_rows)}

    snap = MarketSnapshot(
        marks=marks,
        funding_hourly={c: 0.0001 for c in coins},
        perp_daily=perp_df,
        venue_daily=venue_df,
        venue_health={},
        hl_funding_hourly=hfr_df,
        hl_perp_4h=b4_df,
        cex_funding_8h=fr_df,
        deribit_dvol=dvol_df,
        yf_daily=yf_df,
        yf_marks=yf_marks,
        hl_all_marks=marks,
        hl_all_funding_hourly={c: 0.0001 for c in coins},
    )
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"], "phase_hyst3": ["P1_CALM_TREND"], "vix_ts": [0.92]}, index=[as_of.floor("D")])

    for spec in specs:
        w = compute_super_alpha_target_weights(spec, snap, regime_df, uw_tables, as_of_utc=as_of)
        assert w is not None, f"{spec.candidate_id} returned None on full synthetic snapshot"
        assert sum(abs(v) for v in w.values()) <= 1.0001, f"{spec.candidate_id} exceeded gross 1.0"
        if spec.candidate_id == "SA2_ETF_4F_RMOM_VIX":
            assert len(w) >= 10, f"SA2_ETF_4F_RMOM_VIX produced empty/tiny weights: {w}"

    # Perturbing incomplete current-day bar (2026-12-21) must NOT alter weights (strict shift(1))
    by_id = {s.candidate_id: s for s in specs}
    base_w = compute_super_alpha_target_weights(by_id["SA2_WARD_CLUSTER_RV"], snap, regime_df, uw_tables, as_of_utc=as_of)
    spiked_perp = perp_df.copy()
    spiked_perp.loc[(spiked_perp["day"] == as_of.floor("D")) & (spiked_perp["coin"] == "SOL"), "close"] *= 5.0
    from dataclasses import replace

    snap_spiked = replace(snap, perp_daily=spiked_perp)
    same_w = compute_super_alpha_target_weights(by_id["SA2_WARD_CLUSTER_RV"], snap_spiked, regime_df, uw_tables, as_of_utc=as_of)
    assert same_w == base_w


def test_specs_target_phase_matches_phase_gate() -> None:
    """Every goal100 / SA2 spec must declare a target_phase matching params.phase_gate without underscore joins."""
    from hl_quant.alpha.forward_paper.goal100_catalog import GOAL100_SPECS_PATH
    from hl_quant.alpha.forward_paper.super_alpha_catalog import SUPER_ALPHA_SPECS_PATH

    def _tokens(values: list[str]) -> set[str]:
        out: set[str] = set()
        for val in values:
            up = str(val).upper()
            if up == "ALL":
                out.add("ALL")
            else:
                for code in ("P1", "P2", "P3", "P4"):
                    if up.startswith(code):
                        out.add(code)
        return out or {"ALL"}

    for path in (GOAL100_SPECS_PATH, SUPER_ALPHA_SPECS_PATH):
        raw = json.loads(path.read_text(encoding="utf-8"))
        for item in raw["strategies"]:
            cid = item["candidate_id"]
            tp = str(item.get("target_phase") or "ALL").upper()
            gate = [str(g).upper() for g in ((item.get("params") or {}).get("phase_gate") or ["ALL"])]
            assert tp not in {"P1_P2", "P1_P3", "P1_P4", "P2_P3", "P2_P4", "P3_P4"}, (
                f"{cid}: multi-phase target_phase should use '+' separator, got {tp!r}"
            )
            tp_tokens = {"ALL"} if tp == "ALL" else {tok for tok in ("P1", "P2", "P3", "P4") if tok in tp}
            assert tp_tokens == _tokens(gate), f"{cid}: target_phase={tp!r} != phase_gate={gate!r}"


def test_ranked_slice_labels_name_the_coins_that_are_traded() -> None:
    """``hl_150`` starts at rank 66, and the kernel takes the whole list when a slice begins past its end."""
    from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog

    universes, specs = load_goal100_catalog()
    ranked = [s for s in specs if "rank_lo" in s.params]
    assert ranked
    for spec in ranked:
        name, size = spec.params["universe"], len(universes[spec.params["universe"]])
        lo, hi = spec.params["rank_lo"], min(spec.params["rank_hi"], size)
        if lo >= size:
            lo, hi = 0, size
        first = {"hl_65": 0, "hl_150": 65}[name]
        for label in (spec.label_en, spec.label_ru):
            assert f"HL #{first + lo + 1}–{first + hi}" in label, spec.candidate_id


def test_pending_candidate_does_not_accrue_live_hours() -> None:
    """Candidates with rebalance_cycles == 0 keep first_tick_ms=None and live_hours=0.0 until first rebalance."""
    from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
    from hl_quant.alpha.forward_paper.tracker import _step_goal100_candidate

    _, specs = load_goal100_catalog()
    spec = specs[0]
    snap = MarketSnapshot(
        marks={"BTC": 100_000.0},
        funding_hourly={"BTC": 0.0},
        perp_daily=pd.DataFrame(),
        venue_daily={},
        venue_health={},
    )
    t0 = datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 23, 16, 0, tzinfo=timezone.utc)

    doc0, _ = _step_goal100_candidate(
        spec, {}, snap, pd.DataFrame(), {}, now=t0, now_ms=int(t0.timestamp() * 1000), signal_fn=lambda *a, **kw: None
    )
    assert doc0["status"] == "pending"
    assert doc0["rebalance_cycles"] == 0
    assert doc0["first_tick_ms"] is None
    assert doc0["live_hours"] == 0.0

    doc1, _ = _step_goal100_candidate(
        spec, doc0, snap, pd.DataFrame(), {}, now=t1, now_ms=int(t1.timestamp() * 1000), signal_fn=lambda *a, **kw: None
    )
    assert doc1["status"] == "pending"
    assert doc1["first_tick_ms"] is None
    assert doc1["live_hours"] == 0.0

    # Once first signal applies, clock starts from t2 (live_hours == 0.0 at t2, not 8.0).
    doc2, _ = _step_goal100_candidate(
        spec, doc1, snap, pd.DataFrame(), {}, now=t2, now_ms=int(t2.timestamp() * 1000), signal_fn=lambda *a, **kw: {}
    )
    assert doc2["status"] == "tracking"
    assert doc2["rebalance_cycles"] == 1
    assert doc2["first_tick_ms"] == int(t2.timestamp() * 1000)
    assert doc2["live_hours"] == 0.0


def test_specs_labels_are_complete_and_not_truncated() -> None:
    """Every goal100 and SA2 strategy must have complete non-truncated EN and RU labels."""
    from hl_quant.alpha.forward_paper.goal100_catalog import GOAL100_SPECS_PATH
    from hl_quant.alpha.forward_paper.super_alpha_catalog import SUPER_ALPHA_SPECS_PATH

    for path in (GOAL100_SPECS_PATH, SUPER_ALPHA_SPECS_PATH):
        raw = json.loads(path.read_text(encoding="utf-8"))
        for item in raw["strategies"]:
            cid = item["candidate_id"]
            for key in ("label_en", "label_ru"):
                val = str(item.get(key) or "").strip()
                assert val, f"{cid}: missing {key}"
                assert not val.endswith(("…", "...")), f"{cid}: truncated {key}={val!r}"
