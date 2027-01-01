"""Regressions for the Dec 25 audit: forward paper, Unusual Whales feed, options VRP and the CrowdCent pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper import alpha_hunt_signals as ah
from hl_quant.alpha.forward_paper import goal100_signals as g100
from hl_quant.alpha.forward_paper import market_feeds as mf
from hl_quant.alpha.forward_paper import super_alpha_signals as sa2
from hl_quant.alpha.forward_paper import tracker as fp
from hl_quant.alpha.forward_paper import venues as vn
from hl_quant.alpha.forward_paper.alpha_hunt_catalog import load_alpha_hunt_catalog
from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec, all_required_yf_tickers, load_goal100_catalog
from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.apps.crowdcent import colab_runner, features, macro, v3_pipeline, v6_grandmaster
from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.pipeline import _load_meta_model
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp import engine as vrp
from hl_quant.data import uw_feed
from hl_quant.data.uw_feed_extras import parse_options_vol_rows

HOUR = 3_600_000
DAY = pd.Timestamp("2026-12-24", tz="UTC")
GOAL100 = {s.candidate_id: s for s in load_goal100_catalog()[1]}
AH1 = {s.candidate_id: s for s in load_alpha_hunt_catalog()[1]}


def _snap(**kw: Any) -> MarketSnapshot:
    base: dict[str, Any] = {
        "marks": {}, "funding_hourly": {}, "perp_daily": pd.DataFrame(), "venue_daily": pd.DataFrame(), "venue_health": {},
    }  # fmt: skip
    return MarketSnapshot(**{**base, **kw})


def _utc(text: str) -> datetime:
    return pd.Timestamp(text, tz="UTC").to_pydatetime()


# ------------------------------------------------------------------------------------- candle caches and closed bars
class _Exchange:
    """Hyperliquid and Yahoo with a price that grows every minute: a bar read before its close has another close."""

    def __init__(self) -> None:
        self.now = _utc("2026-12-24 20:50:13")
        self.calls = 0

    def __enter__(self) -> _Exchange:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close_at(self, start: pd.Timestamp, step: pd.Timedelta) -> float:
        end = min(start + step, pd.Timestamp(self.now))
        return 100.0 + (end - pd.Timestamp("2026-01-01", tz="UTC")).total_seconds() / 60.0

    def post(self, _url: str, json: dict[str, Any], **_kw: Any) -> httpx.Response:
        self.calls += 1
        req = json["req"]
        step = pd.Timedelta(days=1) if req["interval"] == "1d" else pd.Timedelta(hours=4)
        first = pd.Timestamp(req["startTime"], unit="ms", tz="UTC").ceil(step)
        bars = pd.date_range(first, pd.Timestamp(self.now), freq=step)
        body = [{"t": int(b.timestamp() * 1000), "c": self.close_at(b, step), "v": 1.0} for b in bars]
        return httpx.Response(200, json=body, request=httpx.Request("POST", "https://x"))

    def get(self, _url: str, params: dict[str, Any], **_kw: Any) -> httpx.Response:
        self.calls += 1
        step = pd.Timedelta(days=1)
        days = 500 if params["range"] == "2y" else 10
        bars = pd.date_range(end=pd.Timestamp(self.now).floor("D"), periods=days, freq="D")
        quote = {"close": [self.close_at(b, step) for b in bars]}
        result = {"timestamp": [int(b.timestamp()) for b in bars], "indicators": {"quote": [quote]}}
        return httpx.Response(200, json={"chart": {"result": [result]}}, request=httpx.Request("GET", "https://x"))


@pytest.mark.parametrize(
    ("fetch", "key", "step", "first", "second"),
    [
        (mf.fetch_hl_ext_daily_cached, "day", "1D", "2026-12-24 20:50:13", "2026-12-25 00:50:11"),
        (mf.fetch_yf_daily_cached, "day", "1D", "2026-12-24 16:50:13", "2026-12-25 00:50:11"),
        (mf.fetch_hl_ext_4h_cached, "bar_utc", "4h", "2026-12-25 12:50:16", "2026-12-25 16:50:04"),
    ],
)
def test_a_cache_is_renewed_once_its_last_bar_has_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch: Callable[..., Any], key: str, step: str, first: str, second: str
) -> None:
    exchange = _Exchange()
    monkeypatch.setattr(mf, "make_client", lambda **_kw: exchange)

    def tick(now: str) -> pd.DataFrame:
        exchange.now = _utc(now)
        out = fetch(tmp_path, ["BTC", "ETH"], now_utc=exchange.now)
        return out[0] if isinstance(out, tuple) else out

    tick(first)
    frame = tick(second)
    closed = pd.Timestamp(exchange.now).floor(step) - pd.Timedelta(step)
    got = frame.loc[pd.to_datetime(frame[key], utc=True) == closed, "close"].unique()
    assert got == pytest.approx([exchange.close_at(closed, pd.Timedelta(step))])  # the finished bar, not the one of the first tick
    calls = exchange.calls
    if step == "1D":  # and no needless download inside the same day
        tick(second.replace(" 00:", " 04:"))
        assert exchange.calls == calls


@pytest.mark.parametrize("failures", [1, 2])
def test_a_coin_lost_to_a_rate_limit_is_loaded_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    """Most coins are enough to call the cache fresh, but the lost one still ends on a bar read before its close."""
    exchange = _Exchange()
    monkeypatch.setattr(mf, "make_client", lambda **_kw: exchange)
    coins = ["BTC", "ETH", "SOL", "XRP", "ZK"]
    answer, asked = exchange.post, []

    def post(url: str, json: dict[str, Any], **kw: Any) -> httpx.Response:
        asked.append(json["req"]["coin"])
        if exchange.now.day == 25 and json["req"]["coin"] == "ZK" and asked.count("ZK") <= failures:
            return httpx.Response(429, request=httpx.Request("POST", url))
        return answer(url, json, **kw)

    def yesterday(now: str) -> dict[str, float]:
        exchange.now = _utc(now)
        frame, _ = mf.fetch_hl_ext_daily_cached(tmp_path, coins, now_utc=exchange.now)
        return frame.loc[frame["day"] == DAY].set_index("coin")["close"].to_dict()

    yesterday("2026-12-24 20:50:13")
    monkeypatch.setattr(exchange, "post", post)
    first = yesterday("2026-12-25 00:50:11")
    closed = exchange.close_at(DAY, pd.Timedelta(days=1))
    assert first["BTC"] == closed
    assert (first["ZK"] == closed) is (failures == 1)  # one lost answer is repeated on the same tick
    asked_before = len(asked)
    assert yesterday("2026-12-25 04:50:05") == dict.fromkeys(coins, closed)
    assert asked[asked_before:] == ["ZK"] * (failures - 1)  # and the next tick asks for the missing coin only


def test_a_ticker_left_behind_is_loaded_before_anything_trades_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exchange = _Exchange()
    monkeypatch.setattr(mf, "make_client", lambda **_kw: exchange)
    tickers = ["AAPL", "MSFT", "SNDK", "SPY"]
    exchange.now = _utc("2026-12-25 00:50:11")
    mf.fetch_yf_daily_cached(tmp_path, tickers, now_utc=exchange.now)
    path = tmp_path / mf.YF_CACHE_NAME
    cache = pd.read_parquet(path)  # SNDK was off the download list for three days
    cache[(cache["ticker"] != "SNDK") | (pd.to_datetime(cache["day"], utc=True) < DAY - pd.Timedelta(days=2))].to_parquet(path)
    exchange.now, exchange.calls = _utc("2026-12-25 04:50:05"), 0
    _, marks, health = mf.fetch_yf_daily_cached(tmp_path, tickers, now_utc=exchange.now)
    assert marks["yf:SNDK"] == exchange.close_at(pd.Timestamp(exchange.now).floor("D"), pd.Timedelta(days=1))
    assert (exchange.calls, health["status"], health["fetched"]) == (1, "ok", 1)  # the others are not asked again


def test_bars_of_this_tick_win_over_the_cached_ones() -> None:
    days = pd.date_range(end=DAY - pd.Timedelta(days=1), periods=5, freq="D")
    ext = pd.DataFrame({"day": days, "coin": "BTC", "open": 1.0, "high": 9.0, "low": 0.5, "close": 5.0, "quote_vol": 7.0, "num_trades": 1.0})
    core = pd.DataFrame({"day": days, "coin": "BTC", "close": 6.0, "volume": 1.0, "quote_vol": 8.0})
    snap = _snap(perp_daily=core, hl_ext_daily=ext)
    close, high, low, open_, qvol = (f["BTC"].iloc[-1] for f in g100._combined_crypto_daily(snap, DAY))
    assert (close, qvol) == (6.0, 8.0)
    assert (high, low, open_) == (9.0, 0.5, 1.0)  # the fresh bars have none, so the cached ones stay
    assert sa2._hl_panel(snap, "close", DAY)["BTC"].iloc[-1] == 6.0
    assert sa2._hl_panel(snap, "high", DAY)["BTC"].iloc[-1] == 9.0


def _patched_fetch(monkeypatch: pytest.MonkeyPatch, **over: Any) -> None:
    empty = pd.DataFrame()
    ok: dict[str, Any] = {"status": "ok"}
    stubs: dict[str, Any] = {
        "_fetch_hl_all_contexts": lambda _c: ({"BTC": 1.0}, {}, {"BTC": 1.0}),
        "_fetch_hl_perp_daily": lambda *_a: empty,
        "_fetch_hl_funding_history": lambda *_a: (empty, ok),
        "_fetch_hl_perp_4h": lambda *_a: (empty, ok),
        "_fetch_hl_hip3_contexts": lambda *_a: ({}, {}, ok),
        "fetch_hl_ext_daily_cached": lambda *_a, **_k: (empty, ok),
        "fetch_hl_ext_4h_cached": lambda *_a, **_k: empty,
        "_fetch_cex_funding_8h": lambda *_a: (empty, ok),
        "_fetch_bybit_perp_snapshot": lambda *_a: ({}, {}, ok),
        "_fetch_deribit_dvol": lambda *_a: (empty, ok),
        "fetch_yf_daily_cached": lambda *_a, **_k: (empty, {}, ok),
        "fetch_lst_carry_snapshot": lambda *_a, **_k: {},
        "C3_4V_VENUES": (),
        **over,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(vn, name, stub)


def test_the_4h_candle_of_this_tick_wins_over_the_cached_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def bar(close: float) -> pd.DataFrame:
        return pd.DataFrame([{"bar_utc": pd.Timestamp("2026-12-25 12:00", tz="UTC"), "coin": "BTC", "close": close, "volume": 1.0, "quote_vol": close}])

    _patched_fetch(
        monkeypatch, _fetch_hl_perp_4h=lambda *_a: (bar(200.0), {"status": "ok"}), fetch_hl_ext_4h_cached=lambda *_a, **_k: bar(100.0)
    )
    snap = vn.fetch_market_snapshot(tmp_path / "venue_cache.parquet", now_utc=_utc("2026-12-25 16:50:04"), coins=("BTC",))
    assert snap.hl_perp_4h["close"].tolist() == [200.0]


# ------------------------------------------------------------------------------------------- days without stock prices
def _stock_history(*, currency_day: bool) -> pd.DataFrame:
    """300 weekdays of the cloud, country and SA2 stocks; currencies also have the holiday after them."""
    rng = np.random.default_rng(3)
    universes, _ = load_goal100_catalog()
    stocks = sorted({*universes["cloud_10"], *universes["country_33"], *(t for v in load_super_alpha_catalog()[0].values() for t in v), "SPY"})
    days = pd.bdate_range(end=DAY - pd.Timedelta(days=2), periods=300, tz="UTC")
    frames = [pd.DataFrame({"day": days, "ticker": t, "close": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), "volume": 1e6}) for t in stocks]
    fx_days = [*days, *pd.date_range(days[0], days[-1], freq="W-SUN"), *([DAY - pd.Timedelta(days=1)] if currency_day else [])]
    frames += [pd.DataFrame({"day": sorted(fx_days), "ticker": t, "close": 1.1, "volume": 0.0}) for t in ("EURUSD=X", "JPY=X")]
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("cid", ["W4_W4_A01__S02_cloud_p2_rev5_bw10", "W5_W5_A10__val_ctry_234y_bn_p1"])
def test_a_day_with_currencies_only_does_not_close_the_stock_book(cid: str) -> None:
    spec = GOAL100[cid]
    full = g100._kernel_cs_equity_factor(spec, _snap(yf_daily=_stock_history(currency_day=False)), DAY)
    holiday = g100._kernel_cs_equity_factor(spec, _snap(yf_daily=_stock_history(currency_day=True)), DAY)
    assert full and holiday == full


def test_missing_stock_prices_keep_the_book_instead_of_closing_it() -> None:
    spec = GOAL100["W4_W4_A01__S02_cloud_p2_rev5_bw10"]
    short = _stock_history(currency_day=False).groupby("ticker").tail(3)  # too short for a 5-day return
    assert g100._kernel_cs_equity_factor(spec, _snap(yf_daily=short), DAY) is None


def test_sa2_stock_returns_skip_currency_only_days() -> None:
    px = sa2._yf_close(_snap(yf_daily=_stock_history(currency_day=True)), DAY)
    assert len(px) == 300 and px["SPY"].notna().all()


# ------------------------------------------------------------------------------------------------------- Alpha Hunt
def _bars_4h(volume_usd_day: dict[str, float], *, end: str) -> pd.DataFrame:
    bars = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=170, freq="4h")
    rng = np.random.default_rng(5)
    return pd.concat(
        [
            pd.DataFrame({"bar_utc": bars, "coin": c, "close": 10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 170))), "volume": 1.0, "quote_vol": v / 6.0})
            for c, v in volume_usd_day.items()
        ],
        ignore_index=True,
    )


def test_c3_trades_only_coins_above_the_stated_daily_turnover() -> None:
    volume = {"BTC": 1e9, "ETH": 1e9, "SOL": 1e8, "XRP": 1e8, "DOGE": 5e6, "THIN": 9.0e5, "OK": 1.1e6}
    bars = _bars_4h(volume, end="2026-12-25 00:00")
    w = ah._ah1_btc_resid_mr(AH1["AH1_C3_BTC_RESID_MR_24H"], _snap(hl_perp_4h=bars), pd.Timestamp("2026-12-25 00:50", tz="UTC"))
    assert w and "THIN" not in w and "OK" in w


def test_c3_reads_closed_bars_only() -> None:
    spec, now = AH1["AH1_C3_BTC_RESID_MR_24H"], pd.Timestamp("2026-12-25 00:50", tz="UTC")
    bars = _bars_4h({c: 1e8 for c in ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA")}, end="2026-12-25 00:00")
    spike = bars.copy()
    spike.loc[(spike["bar_utc"] == now.floor("4h")) & (spike["coin"] == "SOL"), "close"] *= 1.5
    assert ah._ah1_btc_resid_mr(spec, _snap(hl_perp_4h=spike), now) == ah._ah1_btc_resid_mr(spec, _snap(hl_perp_4h=bars), now)


@pytest.mark.parametrize("n_days", [40, 41])
def test_d2_reacts_to_the_last_closed_day(n_days: int) -> None:
    days = pd.date_range(end=DAY - pd.Timedelta(days=1), periods=n_days, freq="D")
    rng = np.random.default_rng(9)
    ov = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "ticker": "COIN", "call_volume": rng.uniform(90, 110, n_days), "put_volume": 100.0})
    spike = ov.copy()
    spike.loc[n_days - 1, "call_volume"] = 500.0
    snap = _snap(marks={c: 1.0 for c in ("BTC", "ETH", "SOL", "DOGE")})

    def btc(frame: pd.DataFrame) -> float:
        w = ah._ah1_uw_callimb_fade(AH1["AH1_D2_UW_CALLIMB_FADE_ALTS"], snap, {"options_volume": frame}, DAY)
        assert w is not None
        return w.get("BTC", 0.0)

    assert btc(spike) > 0.4  # call euphoria of yesterday: long BTC against the alts today
    assert btc(spike) - btc(ov) > 0.1


@pytest.mark.parametrize("missing", ["coinbase", "kraken", "upbit"])
def test_c2_waits_when_an_exchange_has_no_last_day(missing: str) -> None:
    days = pd.date_range(end=DAY - pd.Timedelta(days=1), periods=40, freq="D")
    rng = np.random.default_rng(4)
    rows = pd.DataFrame(
        [{"day": d, "venue": v, "coin": c, "quote_vol": float(rng.uniform(1, 2))} for d in days for v in ("coinbase", "kraken", "upbit") for c in "ABCDEF"]
    )
    spec = AH1["AH1_C2_INST_VS_UPBIT_48H"]
    assert ah._ah1_inst_vs_upbit(spec, _snap(venue_daily=rows), DAY)
    cut = rows[~((rows["venue"] == missing) & (rows["day"] == days[-1]))]
    assert ah._ah1_inst_vs_upbit(spec, _snap(venue_daily=cut), DAY) is None


def test_changed_signals_start_a_new_track() -> None:
    versions = {s.candidate_id: s.signal_version for s in (*AH1.values(), *load_super_alpha_catalog()[1], *GOAL100.values())}
    for cid in (
        "AH1_C3_BTC_RESID_MR_24H", "AH1_D2_UW_CALLIMB_FADE_ALTS",
        "SA2_MACRO_6P_9Y", "SA2_ETF_4F_RMOM_VIX", "SA2_UW_MP4_ORTHO", "W2_W2_A02__cs_downside_beta_prem",
    ):  # fmt: skip
        assert versions[cid] == 2


# --------------------------------------------------------------------------------------------------------- Goal-100
def test_crypto_momentum_pair_keeps_its_position() -> None:
    days = pd.date_range(end=DAY - pd.Timedelta(days=1), periods=200, freq="D")
    steps = np.random.default_rng(1).normal(0.0, 0.02, 200)
    steps[-5:] += 0.05
    closes = pd.concat(
        [pd.DataFrame({"day": days, "coin": "KAS", "close": np.exp(np.cumsum(steps))}), pd.DataFrame({"day": days, "coin": "ALGO", "close": np.exp(0.001 * np.sin(np.arange(200)))})],
        ignore_index=True,
    )
    spec = GOAL100["W6_W6_A03__w6p_kas_algo_hmr120"]
    reversion = g100._kernel_vol_hedged_pair(spec, _snap(perp_daily=closes), DAY)
    momentum = g100._kernel_vol_hedged_pair(replace(spec, params={**spec.params, "mode": "hmom_pair"}), _snap(perp_daily=closes), DAY)
    assert reversion and reversion["KAS"] < 0.0
    assert momentum and momentum["KAS"] > 0.0 > momentum["ALGO"]


def test_every_stock_of_the_goal100_universes_is_downloaded() -> None:
    universes, specs = load_goal100_catalog()
    wanted = {t for s in specs if s.kernel == "cs_equity_factor" for t in universes[s.params["universe"]]}
    assert {"CL", "GOLD", "SNDK"} <= wanted <= set(all_required_yf_tickers())


def _phase(*days: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame({"phase_hyst3": [p for _, p in days]}, index=pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d, _ in days]))


def test_a_book_researched_with_a_daily_phase_check_follows_the_phase_every_day() -> None:
    spec = GOAL100["W4_W4_A04__p1_lo_usd_short_rates_iv"]
    assert spec.rebalance_hours == 480
    snap = _snap(yf_marks={"yf:UUP": 10.0, "yf:SHY": 20.0})

    def signal(s: Goal100Spec, _snapshot: Any, regime: pd.DataFrame, _uw: Any, *, as_of_utc: pd.Timestamp) -> dict[str, float]:
        return {"yf:UUP": 0.5, "yf:SHY": 0.5} if g100._eval_gates(s.params, regime, as_of_utc.floor("D")) else {}

    def step(prev: dict[str, Any], now: str, phase: str, with_spec: Goal100Spec = spec) -> dict[str, Any]:
        t = _utc(now)
        regime = _phase((now[:10], phase))
        return fp._step_goal100_candidate(with_spec, prev, snap, regime, {}, now=t, now_ms=int(t.timestamp() * 1000), signal_fn=signal)[0]

    out = step({}, "2026-12-23 04:50", "P2_HIGHVOL_CHOP")
    assert out["positions"] == {}
    entered = step(out, "2026-12-28 00:50", "P1_CALM_TREND")
    assert set(entered["positions"]) == {"yf:UUP", "yf:SHY"}
    held = step(entered, "2026-12-28 04:50", "P1_CALM_TREND")
    assert held["last_rebalance_ms"] == entered["last_rebalance_ms"]  # inside the phase the step is still 20 days
    assert step(held, "2026-12-29 00:50", "P3_MACRO_CRISIS")["positions"] == {}
    # Other strategies were researched with the phase sampled on the rebalance day and keep doing so.
    other = GOAL100["W5_W5_A06__cr_flot_phase_p4_lf_126"]
    flat = step({}, "2026-12-23 04:50", "P2_HIGHVOL_CHOP", other)
    assert step(flat, "2026-12-28 00:50", "P4_SPEC_ROTATION", other)["positions"] == {}


# ---------------------------------------------------------------------------------------------------------- funding
def test_funding_is_the_sum_of_the_hourly_settlements() -> None:
    spec = GOAL100["W5_W5_A03__pair_init_hemi_tm90"]
    t0, t1 = _utc("2026-12-25 08:50:12"), _utc("2026-12-25 12:50:16")
    prev = {
        **fp._pending_goal100_doc(spec), "positions": {"INIT": -100.0, "HEMI": 50.0}, "last_marks": {"INIT": 1.0, "HEMI": 1.0},
        "last_tick_ms": int(t0.timestamp() * 1000), "last_rebalance_ms": int(t0.timestamp() * 1000), "rebalance_cycles": 1,
    }  # fmt: skip
    hours = pd.date_range("2026-12-25 08:00", periods=5, freq="h", tz="UTC")
    settled = pd.DataFrame({"hour_utc": hours, "coin": "INIT", "funding_rate": [0.9, -0.005, -0.005, -0.0024, -0.0026]})
    part = pd.DataFrame({"hour_utc": hours[-2:], "coin": "HEMI", "funding_rate": 0.5})  # not every hour: the last rate stands in
    snap = _snap(
        marks={"INIT": 1.0, "HEMI": 1.0}, hl_all_funding_hourly={"INIT": -0.0026, "HEMI": 0.0001}, held_funding_hourly=pd.concat([settled, part])
    )
    _, row = fp._step_goal100_candidate(spec, prev, snap, pd.DataFrame(), {}, now=t1, now_ms=int(t1.timestamp() * 1000), signal_fn=lambda *a, **k: None)
    dt_hours = (t1 - t0).total_seconds() / 3600.0
    assert row["funding_pnl_usd"] == pytest.approx(100.0 * -0.015 - 50.0 * 0.0001 * dt_hours, abs=1e-3)


def test_settlements_are_loaded_for_held_coins_with_sharp_funding_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []

    def history(_client: Any, coins: list[str], *_a: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        asked.append(list(coins))
        return pd.DataFrame({"hour_utc": [pd.Timestamp("2026-12-25 12:00", tz="UTC")] * len(coins), "coin": list(coins), "funding_rate": 0.0}), {"status": "ok"}

    rates = {"BTC": 0.001, "INIT": -0.005, "CALM": 1.25e-5, "COOLED": 1.25e-5}
    _patched_fetch(monkeypatch, _fetch_hl_all_contexts=lambda _c: (dict.fromkeys(rates, 1.0), rates, dict.fromkeys(rates, 1.0)), _fetch_hl_funding_history=history)
    snap = vn.fetch_market_snapshot(
        tmp_path / "venue_cache.parquet", now_utc=_utc("2026-12-25 12:50"), coins=("BTC",),
        held_funding={"BTC": 0.001, "INIT": 1.25e-5, "CALM": 1.25e-5, "COOLED": 0.002, "DELISTED": 0.01},
    )  # fmt: skip
    assert asked == [["BTC"], ["INIT", "COOLED"]]
    assert set(snap.held_funding_hourly["coin"]) == {"INIT", "COOLED"}
    assert set(snap.hl_funding_hourly["coin"]) == {"BTC"}  # what the signals read does not depend on the book


# --------------------------------------------------------------------------------------------------- Unusual Whales
def test_empty_skew_table_is_reported_and_starts_nothing(tmp_path: Path) -> None:
    feed = tmp_path / uw_feed.UW_FEED_DIR_NAME
    feed.mkdir()
    empty = pd.DataFrame({"ticker": ["TSLA"], "date": ["2026-12-23"], "rr25_cm30": [None], "rr25_cm60": [None]})
    empty.to_parquet(feed / "skew_cm.parquet")
    state = fp.run_forward_paper_tick(tmp_path, now_utc=_utc("2026-12-24 08:50"), fetcher=lambda *_a: _snap())
    assert state["venue_health"]["uw_skew"] == {"status": "no_data", "rows": 0}
    for cid in ("W4_W4_A09__skew_term_slope_biwk", "W5_W5_A09__skw_rr25_cm60_chg20_bw"):
        assert g100._kernel_uw_hip3_factor(GOAL100[cid], _snap(), {"skew_cm": empty}, DAY) is None


class _UwApi:
    """1 200 dark pool prints of one day; a response holds the newest 500 before ``older_than``."""

    def __init__(self) -> None:
        start = pd.Timestamp("2026-12-24 14:30", tz="UTC")
        self.prints = [
            {
                "tracking_id": i, "executed_at": (start + pd.Timedelta(seconds=10 * (i // 3))).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "size": 1, "premium": "100", "price": "10.0" if i < 900 else "9.0", "nbbo_ask": "10.0", "nbbo_bid": "9.0",
            }
            for i in range(1200)
        ]  # fmt: skip
        self.paths: list[str] = []

    def get(self, url: str, headers: dict[str, str], params: dict[str, Any] | None = None) -> Any:
        self.paths.append(url.split("/api", 1)[1])
        data: list[dict[str, Any]] = []
        if "/darkpool/" in url:
            before = int((params or {}).get("older_than", 1 << 60))
            data = [p for p in reversed(self.prints) if pd.Timestamp(p["executed_at"]).timestamp() * 1000 < before][:500]
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"data": data})


def test_darkpool_row_covers_the_whole_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uw_feed, "resolve_uw_ticker_universe", lambda *_a, **_k: ([], ["TSLA"]))
    api = _UwApi()
    uw_feed.run_uw_feed_sync(tmp_path, now_utc=_utc("2026-12-24 21:45"), pace_sec=0.0, http_client=api, environ={"UW_API_KEY": "test"})
    row = pd.read_parquet(tmp_path / uw_feed.UW_FEED_DIR_NAME / "darkpool.parquet").iloc[0]
    assert (row["n_prints"], row["total_premium"]) == (1200.0, 120_000.0)
    assert row["ask_share"] == pytest.approx(0.75)
    assert not any("interpolated-iv" in p for p in api.paths)  # it has no skew in it


def test_darkpool_paging_stops_at_the_time_budget() -> None:
    api = _UwApi()
    first = api.get("x/api/darkpool/TSLA", {}).json()["data"]
    prints, complete = uw_feed._darkpool_day_prints(lambda *_a: pytest.fail("no time left"), "TSLA", first, deadline=-math.inf, pace_sec=0.0)
    assert len(prints) == 500 and complete is False


def test_infinite_values_of_the_feed_become_missing() -> None:
    row = parse_options_vol_rows("TSLA", [{"date": "2026-12-24", "call_volume": "inf", "put_volume": "-Infinity", "bullish_premium": "5"}], "x")[0]
    assert (row["call_volume"], row["put_volume"], row["bullish_premium"]) == (None, None, 5.0)


# ------------------------------------------------------------------------------------------------------ options VRP
def _vrp_state(path: Path, now: int, *, hedge_qty: float, call_qty: float) -> OptionsVrpConfig:
    cfg = OptionsVrpConfig(underlyings=("BTC",), tier0_idle_apr_pct=0.0)
    call = {
        "coin": "BTC", "underlying": "BTC", "regime": "long_gamma", "structure_id": "s", "instrument_name": "X", "expiry_ms": now + 216 * HOUR,
        "strike": 1.0, "option_type": "C", "qty": call_qty, "entry_price_usd": 99_999.0, "mark_price_usd": 99_999.0, "entry_iv_pct": 50.0, "delta": 1.0,
    }  # fmt: skip
    state = vrp._init_state(cfg, now) | {
        "positions": [call] if call_qty else [], "cash_usd": 50_000.0 - call_qty * 99_999.0,
        "perp_hedges": {"BTC": {"qty": hedge_qty, "mark_px": 100_000.0, "px_src": "hl", "last_funding_ms": now}},
    }  # fmt: skip
    path.mkdir(parents=True, exist_ok=True)
    (path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return cfg


def _vrp_tick(path: Path, cfg: OptionsVrpConfig, now: int, funding: dict[str, float]) -> dict[str, Any]:
    return run_options_vrp_paper_tick(
        None, state_dir=path, cfg=cfg, now_ms=now, chains_by_coin={"BTC": []}, closes_by_coin={"BTC": [100_000.0] * 78}, funding_rates_by_coin=funding
    )["state"]  # fmt: skip


@pytest.mark.parametrize("call_qty", [0.0, 0.5])
def test_options_vrp_pays_due_funding_before_the_hedge_changes(tmp_path: Path, call_qty: float) -> None:
    now = int(_utc("2026-12-18 12:00").timestamp() * 1000)
    cfg = _vrp_state(tmp_path, now, hedge_qty=1.0, call_qty=-1.0)
    first = _vrp_tick(tmp_path, cfg, now + HOUR, {"BTC": 5e-5})
    assert first["cum_hedge_pnl_usd"] == pytest.approx(-5.0)
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    state["positions"] = [{**state["positions"][0], "qty": -call_qty}] if call_qty else []  # the hedge of 1 BTC shrinks or closes
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    second = _vrp_tick(tmp_path, cfg, now + 2 * HOUR, {})  # and this tick has no rate
    assert (second["perp_hedges"].get("BTC") or {"qty": 0.0})["qty"] == pytest.approx(call_qty, abs=1e-3)
    assert second["cum_hedge_pnl_usd"] == pytest.approx(-10.0)
    third = _vrp_tick(tmp_path, cfg, now + 3 * HOUR, {"BTC": 5e-5})
    assert third["cum_hedge_pnl_usd"] == pytest.approx(-10.0 - 5.0 * call_qty, abs=1e-2)  # each hour is paid once


def test_options_vrp_drawdown_includes_the_costs_of_its_own_tick(tmp_path: Path) -> None:
    now = int(_utc("2026-12-18 12:00").timestamp() * 1000)
    cfg = _vrp_state(tmp_path, now, hedge_qty=1.0, call_qty=0.0)
    out = _vrp_tick(tmp_path, cfg, now + HOUR, {"BTC": 0.0})  # the hedge without options is closed for a fee
    assert out["equity_usd"] < 50_000.0
    assert out["max_drawdown_pct"] == pytest.approx((1.0 - out["equity_usd"] / out["hwm_equity_usd"]) * 100.0, abs=1e-3)


# -------------------------------------------------------------------------------------------------------- CrowdCent
def _slot(slot: int, preset: str) -> dict[str, Any]:
    return {
        "slot": slot, "preset": preset, "is_experimental": slot != 1, "neutralization": 0.0, "cross_horizon": 0.15, "hl_weight": 0.0, "notes": f"{preset} CBOE",
    }  # fmt: skip


class _CrowdCent:
    def __init__(self, receipt: dict[str, Any] | None = None) -> None:
        self.receipt = receipt or {"status": "pending", "http_status": 200}
        self.sent: list[int] = []
        self.on_send: Callable[[], None] = lambda: None

    def submit_predictions(self, _path: Path, *, slot: int, **_kw: Any) -> dict[str, Any]:
        self.sent.append(slot)
        self.on_send()
        return {**self.receipt, "slot": slot}

    def resolve_training_download_url(self, _v: str) -> str:
        return "https://x/train"

    def resolve_inference_download_url(self, _p: str) -> tuple[str, str]:
        return "https://x/inf", "current"

    def resolve_meta_model_download_url(self) -> str:
        return "https://x/meta"


def _colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: _CrowdCent, batch: Callable[[int, list[int]], None]) -> dict[str, Any]:
    monkeypatch.setenv("HL_DATA_ROOT", str(tmp_path / "paper"))  # the run mirrors its feed there, not into the repo
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", hypercore_cache_dir=tmp_path / "cc" / "hc")
    monkeypatch.setattr(colab_runner, "_build_src_archive", lambda _r, dest: dest.write_bytes(b"x"))

    def run(*, batch_idx: int, slots: list[dict[str, Any]], **_kw: Any) -> dict[str, Any]:
        numbers = [int(s["slot"]) for s in slots]
        batch(batch_idx, numbers)
        out = []
        for n in numbers:
            path = cfg.cache_dir / f"submission_slot{n}.parquet"
            pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8], "pred_30d": [0.3, 0.7]}).to_parquet(path, index=False)
            out.append({"slot": n, "preset": "x", "is_experimental": n != 1, "notes": "n", "submission_path": str(path)})
        return {
            "session_name": f"hlcc-{batch_idx}", "gpu_tier": "T4", "hardware": {}, "remote_wall_seconds": 1.0, "total_wall_seconds": 1.0, "used_lightgbm": True,
            "inference_date": "2026-12-24", "n_rows": 2, "expected_ids": ["BTC", "ETH"], "slots": out, "macro_refresh_status": {"VIX_History.csv": False},
        }  # fmt: skip

    monkeypatch.setattr(colab_runner, "_run_single_vm_batch", run)
    return colab_runner.run_daily_multi_slot_colab(
        cfg, force=True, runtime=colab_runner.ColabRuntimeConfig(colab_bin="colab"), cc_client=client  # type: ignore[arg-type]
    )


def test_a_ready_batch_is_sent_while_the_other_machine_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    client, first_sent = _CrowdCent(), threading.Event()
    client.on_send = first_sent.set
    waited: list[bool] = []

    def batch(idx: int, _slots: list[int]) -> None:
        if idx == 2:
            waited.append(first_sent.wait(timeout=5.0))

    res = _colab(tmp_path, monkeypatch, client, batch)
    assert waited == [True]
    assert sorted(client.sent) == [1, 2, 3, 4, 5]
    assert res["vm_runs"][0]["macro_refresh_status"] == {"VIX_History.csv": False}


def test_a_submission_after_the_deadline_is_not_a_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    late = _CrowdCent({"status": "queued", "http_status": 202})
    with pytest.raises(RuntimeError, match="period closed before the submission"):
        _colab(tmp_path, monkeypatch, late, lambda *_a: None)
    assert (tmp_path / "cc" / "last_submission_slot1.json").is_file()  # the receipt is kept


def _train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, macro_status: dict[str, bool]) -> dict[str, Any]:
    ids = [f"C{i}" for i in range(6)]
    pred = {f"{h}": np.linspace(0.1, 0.9, 6) for h in ("10d", "30d")}
    monkeypatch.setattr(v3_pipeline, "refresh_macro_caches", lambda: macro_status)
    monkeypatch.setattr(v3_pipeline, "fit_predict_track_a_v4", lambda *_a, **_k: {"pred_10d": pred["10d"], "pred_30d": pred["30d"]})
    monkeypatch.setattr(v3_pipeline, "fit_predict_macro_blend", lambda *_a, **_k: (pred, 8))
    monkeypatch.setattr(v3_pipeline, "fit_predict_crypto_regime", lambda *_a, **_k: pred)
    monkeypatch.setattr(v3_pipeline, "fit_predict_neural_set_and_tabm", lambda *_a, **_k: {"used_torch": False, "device": "none"})
    frame = pd.DataFrame({"id": ids, "date": pd.Timestamp("2026-12-24"), "feature_0": 0.5, "target_10d": 0.5, "target_30d": 0.5})
    frame.to_parquet(tmp_path / "t.parquet")
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", hypercore_cache_dir=tmp_path / "hc")
    specs = [_slot(1, "v6_grandmaster"), _slot(4, "v5_champion"), _slot(5, "v6_max_unique")]
    return v3_pipeline.train_and_predict_slot_specs(cfg, specs, train_path=tmp_path / "t.parquet", meta_path=None, inf_path=tmp_path / "t.parquet")


def test_without_torch_the_fallback_is_named_and_sent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _train(tmp_path, monkeypatch, {"VIX_History.csv": False, "BTC_DVOL_1D.json": True})
    assert [(s["slot"], s["preset"]) for s in out["slots"]] == [(1, "v5_champion")]
    assert "v5 instead of v6_grandmaster" in out["slots"][0]["notes"]
    assert "macro files not refreshed: VIX_History" in out["slots"][0]["notes"]
    assert [s["slot"] for s in out["skipped_slots"]] == [4, 5]


def test_meta_model_is_matched_to_the_day_of_its_features(tmp_path: Path) -> None:
    pd.DataFrame({"id": ["BTC"], "release_date": ["2026-12-24"], "pred_10d": [0.1], "pred_30d": [0.2]}).to_parquet(tmp_path / "m.parquet")
    assert _load_meta_model(tmp_path / "m.parquet")["date"].tolist() == [pd.Timestamp("2026-12-23")]


def test_macro_refresh_reads_the_moved_files_and_the_whole_dvol_history(tmp_path: Path) -> None:
    now = int(pd.Timestamp.now(tz="UTC").floor("D").timestamp() * 1000)
    first = macro._DVOL_START_MS
    bars = [[t, 1.0, 1.0, 1.0, 50.0] for t in range(first, now + 1, 24 * HOUR)]
    asked: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.cboe.com":
            return httpx.Response(307, headers={"Location": str(request.url.copy_with(host="cdn-api.cboe.com"))})
        if request.url.host == "cdn-api.cboe.com":
            return httpx.Response(200, text="DATE,VAL\n12/24/2026,20.0\n")
        start, end = (int(request.url.params[k]) for k in ("start_timestamp", "end_timestamp"))
        asked.append(start)
        rows = [b for b in bars if start <= b[0] <= end]
        page = rows[-1000:]
        more = page[0][0] - 1 if len(rows) > 1000 else None
        return httpx.Response(200, json={"result": {"data": page, "continuation": more}})

    dirs = {"cboe_dir": tmp_path / "cboe", "deribit_dir": tmp_path / "deribit", "max_age_hours": 0.0}
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        assert all(macro.refresh_macro_caches(http_client=http, **dirs).values())  # type: ignore[arg-type]
        stored = json.loads((tmp_path / "deribit" / "BTC_DVOL_1D.json").read_text(encoding="utf-8"))["data"]
        assert [r[0] for r in stored] == [b[0] for b in bars]
        asked.clear()
        macro.refresh_macro_caches(http_client=http, **dirs)  # type: ignore[arg-type]
    assert len(asked) == 2 and min(asked) > first  # later runs ask for the recent part only


def test_a_failed_funding_page_is_not_cached_and_an_old_hole_is_filled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features.time, "sleep", lambda _s: None)
    end = 2_280 * HOUR
    broken_after = [1_000]

    def handler(request: httpx.Request) -> httpx.Response:
        start = json.loads(request.content)["startTime"]
        hour = -(-start // HOUR)
        if hour >= broken_after[0]:
            return httpx.Response(429)
        rows = [{"time": h * HOUR, "fundingRate": "0.0001"} for h in range(max(1, hour), min(hour + 500, 2_281))]
        return httpx.Response(200, json=rows)

    path = tmp_path / "funding" / "BTC.parquet"
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        cut = features.fetch_hypercore_funding_1h(http, "BTC", HOUR, end, cache_dir=tmp_path)
        assert cut.attrs["incomplete"] is True and len(cut) < 2_280 and not path.exists()
        # What the old code left behind: the cut-off head glued to a recent tail.
        path.parent.mkdir(parents=True, exist_ok=True)
        hours = np.r_[1:1_001, 2_200:2_281] * HOUR
        pd.DataFrame({"ts_ms": hours, "funding_rate": 0.0001}).to_parquet(path)
        broken_after[0] = 10**9
        full = features.fetch_hypercore_funding_1h(http, "BTC", HOUR, end, cache_dir=tmp_path)
    assert full.attrs["incomplete"] is False and len(full) == 2_280


class _FakeLgb:
    """Refuses NaN targets and wrong group sizes the way LightGBM does."""

    def __init__(self, **_kw: Any) -> None:
        return None

    def fit(self, x: np.ndarray, y: np.ndarray, group: np.ndarray | None = None) -> None:
        assert np.isfinite(y).all() and len(x) == len(y)
        if group is not None:
            assert int(np.sum(group)) == len(y) and int(np.max(group)) == 5 and y.min() >= 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.arange(len(x), dtype=float)


def test_days_without_an_outcome_do_not_reach_the_models(monkeypatch: pytest.MonkeyPatch) -> None:
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    rng = np.random.default_rng(2)
    train = pd.DataFrame([{"id": f"C{i}", "date": d} for d in dates for i in range(5)])
    cols = [f"feature_{k}" for k in range(40)]
    train[cols] = rng.uniform(size=(len(train), 40))
    train["target_10d"] = rng.uniform(size=len(train))
    train["target_30d"] = train["target_10d"].where(train["date"] < dates[-3])
    meta = train[["id", "date"]].assign(meta_10d=rng.uniform(size=len(train)))
    monkeypatch.setattr(v6_grandmaster, "_has_lightgbm", lambda: True)
    real = v6_grandmaster.importlib.import_module
    fake = SimpleNamespace(LGBMRegressor=_FakeLgb, LGBMRanker=_FakeLgb)
    monkeypatch.setattr(v6_grandmaster.importlib, "import_module", lambda name: fake if name == "lightgbm" else real(name))
    out = v6_grandmaster.fit_predict_uncrowded_drop(train, meta, train.tail(5), cols, CrowdCentConfig())
    assert out["used_uncrowded"] is True and np.isfinite(out["30d"]).all()
    kept = v6_grandmaster._rows_with_both_targets(train)
    assert len(kept) == 57 * 5 and kept["target_30d"].notna().all()
