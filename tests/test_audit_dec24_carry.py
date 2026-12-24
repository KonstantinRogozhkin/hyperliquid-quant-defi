"""Regression tests for the 24 December audit of the carry sleeves (cex_dex, cex_dex_basis, cross_dex, HIP-3, spot_perp)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cex_perp_public as cpp
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.carry_entry import record_signed_spread
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from hl_quant.apps.cex_dex_basis import engine as basis_engine
from hl_quant.apps.cross_dex.market import load_venue_quotes
from hl_quant.data import phemex_public
from hl_quant.hl_position_spread import _hip3_leg_source

H = 3_600_000
M = 60_000


def _ms(*ymd_hm: int) -> int:
    return int(datetime(*ymd_hm, tzinfo=timezone.utc).timestamp() * 1000)  # type: ignore[misc]


WED = _ms(2026, 12, 16, 14, 54)  # regular New York session


def _deep(px: float = 100.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return (
        [(px * (1 - 5e-5) - 0.01 * i, 1000.0) for i in range(10)],
        [(px * (1 + 5e-5) + 0.01 * i, 1000.0) for i in range(10)],
    )


def _q(dex: str, apr: float, *, coin: str = "SOL", px: float = 100.0, raw: str | None = None, **kw: Any) -> cds.DexMarketQuote:
    rate = apr / 100.0 / 8760.0
    base: dict[str, Any] = {
        "dex": dex,
        "coin": coin,
        "raw_symbol": raw or coin,
        "mark_px": px,
        "funding_rate_h": rate,
        "funding_apr_pct": apr,
        "day_vol_usd": 5e7,
        "oi_usd": 5e7,
        "spread_bps": 1.0,
        "oracle_px": px,
        "funding_interval_h": 1.0,
    }
    return cds.DexMarketQuote(**{**base, **kw})


# --------------------------------------------------------------------------- signed spread record, elapsed-time EWMA


def test_spread_ewma_weight_follows_elapsed_time() -> None:
    """``ewma_alpha`` is the weight after 4h: eight 30-minute ticks weigh as much as one 4-hour tick."""
    assert eg.spread_ewma_weight(0.45, prev_ms=WED, now_ms=WED + 4 * H) == pytest.approx(0.45)
    left = 1.0
    for _ in range(8):
        left *= 1.0 - eg.spread_ewma_weight(0.45, prev_ms=WED, now_ms=WED + 30 * M)
    assert left == pytest.approx(0.55)
    assert eg.spread_ewma_weight(0.45, prev_ms=0, now_ms=WED) == 0.45


def test_signed_spread_record_feeds_both_directions() -> None:
    ewma: dict[str, float] = {}
    hist: dict[str, list[list[float]]] = {}

    def step(ts: int, key: str, other: str, apr: float) -> bool:
        return record_signed_spread(
            ewma, hist, key=key, opposite_key=other, apr_pct=apr, ewma_weight=0.5, now_ms=ts, min_spacing_ms=H, window=3
        )

    assert step(0, "a", "b", 40.0) is False
    assert set(ewma) == {"a"}  # the opposite direction is kept only once it was the reported one
    assert step(2 * H, "b", "a", 20.0) is True
    assert ewma == {"a": 10.0, "b": -10.0}
    assert hist["a"] == [[0.0, 40.0], [2.0 * H, -20.0]]
    assert hist["b"] == [[0.0, -40.0], [2.0 * H, 20.0]]
    step(2 * H + 1, "b", "a", 20.0)  # closer than the spacing: only the EWMA moves
    assert len(hist["b"]) == 2 and ewma["b"] == 5.0
    for k in range(3, 6):
        step(k * H, "a", "b", 1.0)
    assert [row[0] for row in hist["b"]] == [3.0 * H, 4.0 * H, 5.0 * H]


def test_one_sided_histories_written_before_the_fix_are_merged() -> None:
    """Prod state holds the positive ticks of each direction only: the first tick must restore the signed series."""
    ewma = {"a": 60.0, "b": 58.0}
    hist = {"a": [[0.0, 60.0], [6.0 * H, 62.0]], "b": [[2.0 * H, 55.0], [4.0 * H, 57.0], [8.0 * H, 59.0]]}
    record_signed_spread(
        ewma, hist, key="a", opposite_key="b", apr_pct=60.0, ewma_weight=0.1, now_ms=10 * H, min_spacing_ms=H, window=48
    )
    assert [v for _, v in hist["a"]] == [60.0, -55.0, -57.0, 62.0, -59.0, 60.0]
    assert hist["b"] == [[ts, -v] for ts, v in hist["a"]]
    # "b" was the direction reported last, so its EWMA is the current one and the +60 of "a" is stale.
    assert ewma["a"] == pytest.approx(0.1 * 60.0 - 0.9 * 58.0) and ewma["b"] == -ewma["a"]


def _cex_tick(state_dir: Path, cfg: cdx.CexDexPaperConfig, ts: int, apr: float, **kw: Any) -> dict[str, Any]:
    return cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=ts,
        hl_quotes={"SOL": _q("hyperliquid", apr)},
        cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0, raw="SOLUSDT", funding_interval_h=8.0)}},
        book_fetcher=lambda *_: ([], []),
        **kw,
    )["state"]


def test_cex_dex_history_keeps_the_sign_of_a_flipping_spread(tmp_path: Path) -> None:
    """3h at +60% then 9h at -60%: the short-HL key must see the negative stretch, not a +60% shelf."""
    cfg = cdx.CexDexPaperConfig(
        entry_apr_pct=1e6, ewma_alpha=0.45, min_streak_spacing_hours=1.35, min_tick_interval_ms=1_200_000,
        idle_cash_lending_apr_pct=10.0,
    )
    state: dict[str, Any] = {}
    for i in range(24 * 6):
        sign = 1.0 if (i // 6) % 4 == 0 else -1.0
        state = _cex_tick(tmp_path, cfg, WED + i * 30 * M, sign * (60.0 + i % 3))
    key = "SOL@bybit:short_hl"
    samples = state["spread_history_by_key"][key]
    assert min(v for _, v in samples) < -59.0 and max(v for _, v in samples) > 59.0
    assert state["ewma_apr_by_key"][key] < 0.0
    assert state["ewma_apr_by_key"][key] == pytest.approx(-state["ewma_apr_by_key"]["SOL@bybit:long_hl"])
    half_life = eg.estimate_carry_half_life_hours(samples, spread_apr=60.0, ewma_apr=60.0, default_half_life_hours=72.0)
    assert half_life < 6.0


def test_cex_dex_ewma_blocks_an_hourly_spike_and_ignores_exit_only_passes(tmp_path: Path) -> None:
    """12h at 5%, then a jump to 100%: with the 4 passes per hour of production the gate used to open in 9 minutes."""
    cfg = cdx.CexDexPaperConfig(
        entry_apr_pct=22.0, ewma_alpha=0.45, require_ewma_6h_spot_ratio=0.55, min_streak_spacing_hours=1.35,
        min_tick_interval_ms=1_200_000, idle_cash_lending_apr_pct=10.0,
    )
    base = WED // H * H
    key = "SOL@bybit:short_hl"
    ewma: dict[int, float] = {}
    for hour in range(15):
        for minute, exit_only in ((12, True), (19, False), (42, True), (49, False)):
            ts = base + hour * H + minute * M
            before = json.loads((tmp_path / "state.json").read_text()) if ewma else None
            state = _cex_tick(tmp_path, cfg, ts, 5.0 if hour < 12 else 100.0, exit_only=exit_only)
            if exit_only and before is not None:
                assert state["ewma_apr_by_key"] == before["ewma_apr_by_key"]
                assert state["spread_history_by_key"] == before["spread_history_by_key"]
            ewma[hour * 60 + minute] = state["ewma_apr_by_key"].get(key, 0.0)
    assert ewma[12 * 60 + 19] < 15.0
    assert ewma[13 * 60 + 19] < 55.0  # one hour later the spike still fails ``ewma >= 0.55 * spot``


def test_cross_dex_does_not_enter_a_pair_that_is_mostly_negative(tmp_path: Path) -> None:
    """2h at +45%, 6h at -45% for days: the EWMA read 45% and the half-life 72h."""
    cfg = xdp.CrossDexPaperConfig(
        entry_apr_pct=22.0, min_streak_spacing_hours=0.85, min_tick_interval_ms=1_200_000,
        idle_cash_lending_apr_pct=6.0, reserve_benchmark_apr_pct=8.0,
    )
    key = "SOL@lighter:Short HL / Long lighter"
    opened: list[int] = []
    state: dict[str, Any] = {}
    for i in range(16 * 5):
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path,
            cfg=replace(cfg, min_persistence_ticks=2 if i >= 16 * 4 else 999),
            now_ms=WED + i * 30 * M,
            hl_quotes={"SOL": _q("hyperliquid", 45.0 if i % 16 < 4 else -45.0)},
            lighter_quotes={"SOL": _q("lighter", 0.0, raw="7")},
            book_fetcher=lambda _dex, _sym: _deep(),
        )
        state = res["state"]
        opened += [i for t in res["trades"] if t["action"] == "OPEN" and t["direction"].startswith("Short HL")]
    assert opened == []
    assert min(v for _, v in state["spread_history_by_key"][key]) == -45.0
    assert state["ewma_apr_by_key"][key] < 0.0


# --------------------------------------------------------------------------- HIP-3


def _hip3_cfg(**kw: Any) -> hp.Hip3PaperConfig:
    """The production CLI flags that decide an entry."""
    base: dict[str, Any] = {
        "max_slots": 6, "slot_notional_usd": 7500.0, "entry_apr_pct": 20.0, "max_oracle_div_bps": 8.5,
        "max_median_oracle_div_bps": 8.5, "oracle_div_allowlist": (), "allowed_dexes": ("xyz", "io", "para", "km"),
        "default_expected_half_life_hours": 36.0, "half_life_min_samples": 16, "shrink_short_half_life": True,
        "max_payback_hours": 24.0, "min_hold_hours_before_soft_exit": 24.0, "credit_entry_basis_in_breakeven": False,
        "funding_mean_reversion_discount": 0.35, "allow_weekend_extreme_carry_entries": True, "require_growth_mode": True,
        "enable_lighter_rwa": True, "payback_funding_only": True, "idle_cash_lending_apr_pct": 6.0,
        "reserve_benchmark_apr_pct": 8.0, "min_streak_spacing_hours": 0.85, "min_tick_interval_ms": 1_200_000,
    }
    return hp.Hip3PaperConfig(**{**base, **kw})


def _mkt(dex: str, apr: float, *, sym: str = "NVDA", px: float = 100.0, **kw: Any) -> hip3.Hip3BuilderMarket:
    base: dict[str, Any] = {
        "dex": dex, "dex_full_name": dex, "full_symbol": f"{dex}:{sym}", "base_symbol": sym, "mark_px": px,
        "oracle_px": px, "basis_vs_oracle_bps": 0.0, "funding_rate_h": apr / 100.0 / 8760.0, "funding_apr_pct": apr,
        "day_vol_usd": 5e6, "oi_usd": 2e7, "only_isolated": False, "max_leverage": 10, "growth_mode": True,
        "est_taker_fee_bps": 0.9, "est_maker_fee_bps": 0.3,
    }
    return hip3.Hip3BuilderMarket(**{**base, **kw})


def _hip3_tick(state_dir: Path, ts: int, markets: list[hip3.Hip3BuilderMarket], **kw: Any) -> dict[str, Any]:
    cfg = kw.pop("cfg", None) or _hip3_cfg()
    return hp.run_hip3_paper_tick(
        None, state_dir=state_dir, cfg=cfg, now_ms=ts, markets=markets, book_fetcher=lambda _s: _deep(),
        net_entry_guard=True, **kw,
    )


def test_hip3_ewma_sees_the_ticks_below_the_entry_apr(tmp_path: Path) -> None:
    """2% almost always with a lone 45% spike every 3h: the EWMA read 45% and the pair opened on the first spike."""
    key = "NVDA:xyz:NVDA->io:NVDA"
    state: dict[str, Any] = {}
    skipped = 0
    for k in range(30):
        res = _hip3_tick(tmp_path, WED + k * 30 * M, [_mkt("xyz", 45.0 if k % 6 == 5 else 2.0), _mkt("io", 0.0)])
        assert res["trades"] == [], k
        skipped += res["gated_stats"]["skipped_ewma"]
        state = res["state"]
    assert skipped > 0
    assert state["ewma_apr_by_key"][key] < 20.0
    assert min(v for _, v in state["apr_history_by_key"][key]) == 2.0


def test_hip3_weekend_gate_needs_an_unbroken_run(tmp_path: Path) -> None:
    """130% for one tick, 3% for 7h, 130% again is not "above 120% for 6 hours"."""
    sat = _ms(2026, 12, 19, 6, 24)
    for k, apr in enumerate([130.0] + [3.0] * 14 + [130.0] * 3):
        res = _hip3_tick(tmp_path, sat + k * 30 * M, [_mkt("xyz", apr), _mkt("io", 0.0)])
        assert res["tick"]["ny_session"] == "US_WEEKEND"
        assert res["trades"] == [], k


@pytest.mark.parametrize(
    "third",
    [
        _mkt("km", 0.0, growth_mode=False, est_maker_fee_bps=3.0, est_taker_fee_bps=9.0),
        _mkt("para", 0.0, oracle_px=100.2),
    ],
    ids=["no growth mode", "oracle 20 bps apart"],
)
def test_hip3_unfit_pair_does_not_hide_a_fit_one(tmp_path: Path, third: hip3.Hip3BuilderMarket) -> None:
    res = _hip3_tick(tmp_path, WED, [_mkt("xyz", 60.0), _mkt("io", 2.0), third])
    assert [(t["short_symbol"], t["long_symbol"]) for t in res["trades"]] == [("xyz:NVDA", "io:NVDA")]


def test_hip3_scan_returns_one_pair_per_symbol_unless_asked_for_all() -> None:
    markets = [_mkt("xyz", 60.0), _mkt("io", 2.0), _mkt("para", 0.0)]
    assert len(hip3.scan_hip3_cross_builder_arb(markets, min_spread_apr_pct=0.0)) == 1
    pairs = hip3.scan_hip3_cross_builder_arb(markets, min_spread_apr_pct=0.0, all_pairs=True)
    assert [(o.short_dex, o.long_dex, o.spread_apr_pct) for o in pairs] == [
        ("xyz", "para", 60.0), ("xyz", "io", 58.0), ("io", "para", 2.0),
    ]


def test_hip3_venue_outage_holds_the_pair_but_a_delisting_closes_it(tmp_path: Path) -> None:
    lighter = _mkt("lighter", 0.0, full_symbol="lighter:7")
    other = _mkt("lighter", 0.0, sym="TSLA", full_symbol="lighter:8")
    opened = _hip3_tick(tmp_path, WED, [_mkt("xyz", 60.0), lighter])
    assert [t["action"] for t in opened["trades"]] == ["OPEN"]
    for k in range(1, 7):  # no Lighter market at all: its feed is down
        res = _hip3_tick(tmp_path, WED + k * H, [_mkt("xyz", 60.0)])
        assert list(res["state"]["positions"]) == ["NVDA"], k
        assert res["state"]["positions"]["NVDA"]["missing_quote_ticks"] == 0
    reasons = []
    for k in range(7, 11):  # Lighter is back without this market
        res = _hip3_tick(tmp_path, WED + k * H, [_mkt("xyz", 60.0), other])
        reasons += [t["exit_reason"] for t in res["trades"] if t["action"] == "CLOSE"]
    assert reasons == ["delisted_or_missing"]


def test_missing_quotes_are_not_counted_twice_in_hours_held(tmp_path: Path) -> None:
    for k, miss in enumerate([False, False, False, True, True, False, False]):
        markets = [_mkt("xyz", 60.0), _mkt("io", 0.0, sym="TSLA", px=300.0)] + ([] if miss else [_mkt("io", 0.0)])
        pos = _hip3_tick(tmp_path / "hip3", WED + k * 30 * M, markets)["state"]["positions"]["NVDA"]
        assert pos["hours_held"] == pytest.approx(0.5 * k), k

    cfg = xdp.CrossDexPaperConfig(min_streak_spacing_hours=0.85, min_tick_interval_ms=1_200_000, idle_cash_lending_apr_pct=6.0)
    held: list[float] = []
    for k, miss in [(0, False), (2, False), (3, False), (4, True), (5, True), (6, False), (7, False)]:
        lighter = {"BTC": _q("lighter", 0.0, coin="BTC", px=9e4)} | ({} if miss else {"SOL": _q("lighter", 0.0, raw="7")})
        state = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path / "cross", cfg=cfg, now_ms=WED + k * 30 * M, hl_quotes={"SOL": _q("hyperliquid", 60.0)},
            lighter_quotes=lighter, book_fetcher=lambda _dex, _sym: _deep(),
        )["state"]
        held += [p["hours_held"] for p in state["positions"].values()]
    assert held == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])


def test_held_hours_without_open_time_adds_the_step() -> None:
    assert lc.held_hours(stored_hours=5.0, opened_ms=0, now_ms=WED, step_hours=0.5) == 5.5
    assert lc.held_hours(stored_hours=5.0, opened_ms=WED - 2 * H, now_ms=WED, step_hours=0.5) == 5.0


@pytest.mark.parametrize("dex", ["variational", "grvt"])
def test_venue_without_candles_is_not_charted_as_a_hyperliquid_coin(dex: str) -> None:
    assert _hip3_leg_source(f"{dex}:XAU-PERP", dex) == (dex, None, None)


# --------------------------------------------------------------------------- cross_dex: open interest and GRVT


def _aster_entry(state_dir: Path, client: httpx.Client | None, quote: cds.DexMarketQuote) -> tuple[list[float], dict[str, Any]]:
    cfg = xdp.CrossDexPaperConfig(
        entry_apr_pct=22.0, min_other_oi_usd=200_000.0, min_streak_spacing_hours=0.85, min_tick_interval_ms=1_200_000,
        idle_cash_lending_apr_pct=6.0,
    )
    clips: list[float] = []
    res: dict[str, Any] = {}
    for k in range(3):
        res = xdp.run_cross_dex_paper_tick(
            client,  # type: ignore[arg-type]
            state_dir=state_dir, cfg=cfg, now_ms=WED + k * H, hl_quotes={"SOL": _q("hyperliquid", 45.0)},
            lighter_quotes={}, aster_quotes={"SOL": quote}, book_fetcher=lambda _dex, _sym: _deep(),
        )
        clips += [t["leg_notional_usd"] for t in res["trades"] if t["action"] == "OPEN"]
    return clips, res


def test_cross_dex_unknown_open_interest_is_read_or_refused(tmp_path: Path) -> None:
    quote = _q("aster", 0.0, raw="SOLUSDT", oi_usd=0.0, oi_missing=True)
    clips, res = _aster_entry(tmp_path / "blind", None, quote)
    assert clips == [] and res["gated_stats"]["skipped_oi"] == 1
    assert res["state"]["recent_gate_rejections"][-1]["detail"] == "other_oi_unknown"

    def client(open_interest: str) -> httpx.Client:
        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/openInterest"):
                assert req.url.params["symbol"] == "SOLUSDT"
                return httpx.Response(200, json={"openInterest": open_interest})
            return httpx.Response(200, json=[])

        return httpx.Client(transport=httpx.MockTransport(handler))

    clips, res = _aster_entry(tmp_path / "thin", client("600"), quote)  # $60k: below the $200k floor
    assert clips == [] and res["state"]["recent_gate_rejections"][-1]["detail"].startswith("min_other_oi_usd:60000<")
    clips, _ = _aster_entry(tmp_path / "ok", client("2500"), quote)  # $250k: allowed, capped at 2.5% of it
    assert clips and clips[0] <= 6_250.0


def _grvt_client(coins: list[str]) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/all_instruments"):
            rows = [{"instrument": f"{c}_USDT_Perp", "base": c, "quote": "USDT", "kind": "PERPETUAL"} for c in coins]
            return httpx.Response(200, json={"result": rows})
        if req.url.path.endswith("/ticker"):
            return httpx.Response(200, json={"result": {"mark_price": "100", "funding_rate_8h_curr": "0.01"}})
        return httpx.Response(503)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_grvt_quotes_the_requested_coins_first_not_the_alphabet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coins = [f"A{i:03d}" for i in range(80)] + ["SOL", "ZEC"]
    quotes = cds.fetch_grvt_quotes(_grvt_client(coins), hl_coins=["ZEC", "SOL", *coins[:-2]])
    assert len(quotes) == 60 and {"SOL", "ZEC", "A000"} <= set(quotes) and "A079" not in quotes

    # The paper tick puts the held GRVT pair first even when it is the smallest coin on Hyperliquid.
    hl_q = {c: _q("hyperliquid", 1.0, coin=c, day_vol_usd=1e9 - i) for i, c in enumerate(coins)}
    hl_q["ZEC"] = _q("hyperliquid", 1.0, coin="ZEC", day_vol_usd=1.0)
    monkeypatch.setattr(cds, "fetch_lighter_quotes", lambda _client: {})
    grvt_q = load_venue_quotes(
        _grvt_client(coins), cfg=xdp.CrossDexPaperConfig(enable_grvt=True), state={"positions": {"ZEC": {"other_dex": "grvt"}}},
        state_dir=tmp_path, ts_ms=WED, hl_quotes=hl_q, lighter_quotes=None, extended_quotes={}, paradex_quotes={},
        dydx_quotes={}, aster_quotes={}, variational_quotes={}, grvt_quotes=None, info_url="https://hl.test/info",
        bus_snapshot=None, bus_data_root=None,
    ).grvt_q
    assert len(grvt_q) == 60 and {"ZEC", "A000", "A058"} <= set(grvt_q) and "A059" not in grvt_q


# --------------------------------------------------------------------------- CEX funding intervals


def _binance(funding_info: httpx.Response) -> dict[str, cds.DexMarketQuote]:
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("premiumIndex"):
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "markPrice": "100", "lastFundingRate": "-0.01"}])
        if path.endswith("fundingInfo"):
            return funding_info
        if path.endswith("24hr"):
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "quoteVolume": "50000000"}])
        if path.endswith("openInterest"):
            return httpx.Response(200, json={"openInterest": "1000000"})
        return httpx.Response(200, json=[])

    cpp._BINANCE_FUNDING_INFO_CACHE.clear()
    cpp._BINANCE_OI_CACHE.clear()
    return cpp.fetch_binance_live_quotes(httpx.Client(transport=httpx.MockTransport(handler)))


def test_binance_without_funding_info_is_not_a_verified_8h(tmp_path: Path) -> None:
    known = _binance(httpx.Response(200, json=[{"symbol": "SOLUSDT", "fundingIntervalHours": 4}]))["SOL"]
    assert (known.funding_interval_h, known.interval_verified, known.oi_missing) == (4.0, True, False)
    # A symbol the endpoint does not list settles every 8h: that is an answer, not a guess.
    default = _binance(httpx.Response(200, json=[]))["SOL"]
    assert (default.funding_interval_h, default.interval_verified) == (8.0, True)
    failed = _binance(httpx.Response(429))["SOL"]
    assert (failed.funding_interval_h, failed.interval_verified) == (8.0, False)

    # A held 4h pair keeps its interval through the failure: same coupon, same APR, no emergency exit.
    def run(state_dir: Path, second: cds.DexMarketQuote) -> dict[str, Any]:
        day = WED // (24 * H) * (24 * H)
        t0 = day + 3 * H + 49 * M
        ntl = 12_000.0
        state_dir.mkdir()
        pos = {
            "coin": "SOL", "cex_venue": "binance", "cex_raw_symbol": "SOLUSDT", "short_hl": True, "hl_sign": -1.0,
            "cex_px_currency": "usdc", "leg_notional_usd": ntl, "hl_notional_usd": ntl, "cex_notional_usd": ntl,
            "hl_margin_usd": ntl / 3, "cex_margin_usd": ntl / 3, "margin_locked_usd": 2 * ntl / 3, "last_hl_px": 100.0,
            "last_cex_px": 100.0, "live_spread_apr_pct": 100.0, "opened_ms": t0 - 30 * H, "last_accrual_ms": t0 - 30 * M,
            "hours_held": 30.0, "cum_cost_usd": 4.0, "discrete_settlement_accrual": True,
        }
        doc = {"starting_capital_usd": 1e5, "equity_usd": 1e5, "last_tick_ms": t0 - 30 * M, "positions": {"SOL": pos}}
        (state_dir / "state.json").write_text(json.dumps(doc), encoding="utf-8")
        cfg = cdx.CexDexPaperConfig(
            min_tick_interval_ms=1_200_000, idle_cash_lending_apr_pct=0.0, use_discrete_settlement_accrual=True
        )
        state: dict[str, Any] = {}
        for i, quote in enumerate((known, second)):
            state = cdx.run_cex_dex_paper_tick(
                state_dir=state_dir, cfg=cfg, now_ms=t0 + i * 30 * M, hl_quotes={"SOL": _q("hyperliquid", -1500.0)},
                cex_quotes_by_venue={"binance": {"SOL": replace(quote, next_funding_ms=day + (4 + 4 * i) * H)}},
                book_fetcher=lambda *_: _deep(), exit_only=False,
            )["state"]
        return state

    good, bad = run(tmp_path / "good", known), run(tmp_path / "bad", failed)
    assert good["positions"]["SOL"]["live_spread_apr_pct"] == pytest.approx(690.0)
    assert bad["cum_funding_usd"] == pytest.approx(good["cum_funding_usd"])
    for field in ("live_spread_apr_pct", "cex_funding_interval_hours"):
        assert bad["positions"]["SOL"][field] == good["positions"]["SOL"][field]


def test_bitget_and_phemex_flag_an_unknown_interval() -> None:
    def quotes(ok: bool) -> tuple[bool, bool]:
        def handler(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            if path.endswith("/current-fund-rate"):
                row = {"symbol": "SOLUSDT", "fundingRate": "0.0002", "fundingRateInterval": "4"}
                return httpx.Response(200, json={"data": [row]}) if ok else httpx.Response(500)
            if path.endswith("/tickers"):
                row = {"symbol": "SOLUSDT", "markPrice": "100", "fundingRate": "0.0002", "usdtVolume": "1"}
                return httpx.Response(200, json={"data": [row]})
            if path.endswith("/public/products"):
                products = {"data": {"perpProductsV2": [{"symbol": "SOLUSDT", "fundingInterval": 14400}]}}
                return httpx.Response(200, json=products) if ok else httpx.Response(500)
            return httpx.Response(200, json={"result": [{"symbol": "SOLUSDT", "markRp": "100", "fundingRateRr": "0.0002"}]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        phemex_public._CACHE.clear()
        return (
            cpp.fetch_bitget_live_quotes(client)["SOL"].interval_verified,
            cpp.fetch_phemex_live_quotes(client)["SOL"].interval_verified,
        )

    assert quotes(True) == (True, True)
    assert quotes(False) == (False, False)


class _LiveMexc:
    """Answers like ``httpx.Client`` on a real transport: only then is the on-disk cycle cache used."""

    def __init__(self, cycle_h: int, symbols: dict[str, float], *, up: bool = True) -> None:
        self._transport = httpx.HTTPTransport()
        self.cycle_h, self.symbols, self.up = cycle_h, symbols, up
        self.asked: list[str] = []

    def get(self, url: str, **_kw: Any) -> httpx.Response:
        req = httpx.Request("GET", url)
        sym = url.rsplit("/", 1)[-1]
        if url.endswith("/detail"):
            return httpx.Response(200, json={"data": []}, request=req)
        if url.endswith("/ticker"):
            rows = [{"symbol": s, "fairPrice": 1.0, "fundingRate": r, "amount24": 2e7} for s, r in self.symbols.items()]
            return httpx.Response(200, json={"data": rows}, request=req)
        self.asked.append(sym)
        if not self.up:
            return httpx.Response(503, request=req)
        data = {"symbol": sym, "collectCycle": self.cycle_h, "nextSettleTime": 4_000_000_000_000, "fundingRate": 0.0002}
        return httpx.Response(200, json={"data": data}, request=req)


def test_mexc_interval_is_read_again_after_its_settlement(tmp_path: Path) -> None:
    cache = tmp_path / "cycles.json"
    now_s = datetime.now(timezone.utc).timestamp()

    def quote(client: _LiveMexc, next_settle_s: float) -> cds.DexMarketQuote:
        entry = {"collect_cycle_h": 8.0, "next_settle_ms": int(next_settle_s * 1000), "saved_at_s": now_s - 3600}
        cache.write_text(json.dumps({"SOL_USDT": entry}), encoding="utf-8")
        cpp._MEXC_FUNDING_META_CACHE.clear()
        return cpp.fetch_mexc_live_quotes(client, cache_path=cache, require_verified_interval=True)["SOL"]  # type: ignore[arg-type]

    try:
        before = _LiveMexc(4, {"SOL_USDT": 0.0002})
        assert quote(before, now_s + 600).funding_interval_h == 8.0 and before.asked == []
        after = _LiveMexc(4, {"SOL_USDT": 0.0002})
        assert quote(after, now_s - 600).funding_interval_h == 4.0 and after.asked == ["SOL_USDT"]
        down = quote(_LiveMexc(4, {"SOL_USDT": 0.0002}, up=False), now_s - 600)
        assert (down.funding_interval_h, down.interval_verified) == (8.0, True)
    finally:
        cpp._MEXC_FUNDING_META_CACHE.clear()


# --------------------------------------------------------------------------- cex_dex_basis


def _bq(px: float, apr: float, **kw: Any) -> dict[str, Any]:
    return {"mark_px": px, "funding_apr_pct": apr, "day_vol_usd": 2e7, "oi_usd": 2e7, **kw}


def _basis(state_dir: Path, cex: dict[str, dict[str, Any]], *, ticks: int = 3, start: int = WED) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for i in range(ticks):
        state = run_cex_dex_basis_paper_tick(
            None, state_dir=state_dir, now_ms=start + i * H, hl_quotes={"SOL": _bq(100.30, 40.0)}, cex_quotes=cex
        )["state"]
    return state


def test_basis_consensus_blocks_a_lone_venue(tmp_path: Path) -> None:
    wrong = {"mexc": {"SOL": _bq(100.0, 5.0)}}
    agree = {v: {"SOL": _bq(100.30, 5.0)} for v in ("bybit", "okx")}
    assert _basis(tmp_path / "all", wrong | agree)["positions"] == []
    alone = _basis(tmp_path / "alone", wrong)  # the other feeds are down: the wrong price used to open a pair
    assert alone["positions"] == [] and alone["basis_snapshot"]["consensus_rejected"] == 1
    two = _basis(tmp_path / "two", {v: {"SOL": _bq(100.0, 5.0)} for v in ("bybit", "okx")})
    assert [p["consensus_venues"] for p in two["positions"]] == [2]


def test_basis_does_not_trade_an_unverified_funding_interval(tmp_path: Path) -> None:
    guess = {"mexc": {"SOL": _bq(100.0, 5.0, interval_verified=False)}}
    sure = {"okx": {"SOL": _bq(100.0, 5.0)}}
    state = _basis(tmp_path / "entry", guess | sure)
    assert [p["cex_venue"] for p in state["positions"]] == ["okx"]  # mexc still counts for the price consensus
    assert state["positions"][0]["consensus_venues"] == 2

    # A held pair keeps the last verified APR while the interval is unknown, the mark stays live.
    d = tmp_path / "held"
    _basis(d, {"mexc": {"SOL": _bq(100.0, 5.0)}, "okx": {"SOL": _bq(100.0, 60.0)}})
    later = _basis(d, {"mexc": {"SOL": _bq(100.05, 2.5, interval_verified=False)}}, ticks=1, start=WED + 3 * H)
    held = later["positions"][0]
    assert (held["cex_venue"], held["cex_apr_pct"], held["quote_stale"]) == ("mexc", 5.0, False)
    assert held["live_basis_bps"] == pytest.approx(25.0, abs=0.1)


def test_basis_asks_mexc_for_the_intervals_it_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    symbols = {f"X{i}_USDT": 0.001 for i in range(60)} | {"SOL_USDT": 0.0002}

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/detail"):
            return httpx.Response(200, json={"data": []})
        if path.endswith("/ticker"):
            rows = [{"symbol": s, "fairPrice": 100.0, "fundingRate": r, "amount24": 2e7} for s, r in symbols.items()]
            return httpx.Response(200, json={"data": rows})
        sym = path.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"data": {"symbol": sym, "collectCycle": 4, "fundingRate": symbols[sym]}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = basis_engine.fetch_cex_quotes_map(client, ("mexc",), hl_coins=["SOL"], held_mexc_coins=["X59"])["mexc"]
    assert rows["SOL"]["interval_verified"] and rows["SOL"]["funding_apr_pct"] == pytest.approx(43.8)
    assert rows["X59"]["interval_verified"]
    assert [r["interval_verified"] for r in rows.values()].count(False) == 21  # 61 symbols, 40 requests a tick

    seen: dict[str, Any] = {}
    monkeypatch.setitem(basis_engine._VENUE_FETCHERS, "mexc", lambda _client, **kw: seen.update(kw) or {})
    cfg = CexDexBasisConfig(enabled_venues=("mexc",))
    run_cex_dex_basis_paper_tick(client, state_dir=tmp_path / "b", cfg=cfg, now_ms=WED, hl_quotes={"SOL": _bq(100.0, 1.0)})
    assert list(seen["hl_coins"]) == ["SOL"]
    assert seen["cache_path"] == tmp_path / "mexc_funding_cycle_cache.json"  # the file cex_dex keeps


# --------------------------------------------------------------------------- maintenance margin, exit profile


def _held_pair(state_dir: Path, **pos_kw: Any) -> None:
    ntl = 12_000.0
    pos = {
        "coin": "SOL", "cex_venue": "bybit", "cex_raw_symbol": "SOLUSDT", "short_hl": True, "hl_sign": -1.0,
        "cex_px_currency": "usdc", "leg_notional_usd": ntl, "hl_notional_usd": ntl, "cex_notional_usd": ntl,
        "hl_margin_usd": ntl / 3, "cex_margin_usd": ntl / 3, "margin_locked_usd": 2 * ntl / 3, "last_hl_px": 100.0,
        "last_cex_px": 100.0, "live_spread_apr_pct": 60.0, "ewma_spread_apr_pct": 60.0, "opened_ms": WED - 30 * H,
        "last_accrual_ms": WED - 30 * M, "hours_held": 30.0, "cum_cost_usd": 4.0,
    }
    state_dir.mkdir(parents=True)
    doc = {"starting_capital_usd": 1e5, "equity_usd": 1e5, "last_tick_ms": WED - 30 * M, "positions": {"SOL": {**pos, **pos_kw}}}
    (state_dir / "state.json").write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize(("max_leverage", "liquidated"), [(3, True), (5, False), (10, False), (None, False)])
def test_cex_dex_hl_leg_is_liquidated_at_half_the_initial_margin(tmp_path: Path, max_leverage: int | None, liquidated: bool) -> None:
    """+15% on a 3x short leaves 15.9% of margin: gone at maxLeverage 3 (16.7%), alive at 5 (10%)."""
    _held_pair(tmp_path / "p")
    res = cdx.run_cex_dex_paper_tick(
        state_dir=tmp_path / "p", now_ms=WED, exit_only=True, book_fetcher=lambda *_: _deep(115.0),
        cfg=cdx.CexDexPaperConfig(idle_cash_lending_apr_pct=0.0, min_tick_interval_ms=1_200_000, max_single_cex_venue_share=0.9),
        hl_quotes={"SOL": _q("hyperliquid", 60.0, px=115.0, max_leverage=max_leverage)},
        cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0, raw="SOLUSDT", px=115.0, funding_interval_h=8.0)}},
    )
    reasons = [t["reason"] for t in res["trades_this_tick"]]
    assert reasons == (["split_margin_leg_liquidation"] if liquidated else [])


def test_cross_dex_hl_pool_uses_the_maintenance_margin_of_its_coins(tmp_path: Path) -> None:
    def liquidated(max_leverage: int) -> bool:
        d = tmp_path / str(max_leverage)
        cfg = xdp.CrossDexPaperConfig(min_tick_interval_ms=1_200_000, idle_cash_lending_apr_pct=0.0)
        pos = {
            "coin": "SOL", "other_dex": "lighter", "direction": "Short HL / Long lighter", "hl_sign": -1.0,
            "leg_notional_usd": 20_000.0, "hl_qty": 200.0,
            "other_qty": 200.0, "entry_hl_px": 100.0, "entry_other_px": 100.0, "last_hl_px": 100.0, "last_other_px": 100.0,
            "opened_ms": WED - H, "last_accrual_ms": WED - H, "live_spread_apr_pct": 60.0, "entry_spread_apr_pct": 60.0,
        }
        d.mkdir()
        doc = {"starting_capital_usd": 1e4, "equity_usd": 1e4, "last_tick_ms": WED - H, "positions": {"SOL": pos}}
        (d / "state.json").write_text(json.dumps(doc), encoding="utf-8")
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=d, cfg=cfg, now_ms=WED, hl_quotes={"SOL": _q("hyperliquid", 60.0, px=110.0, max_leverage=max_leverage)},
            lighter_quotes={"SOL": _q("lighter", 0.0, raw="7", px=110.0)}, book_fetcher=lambda _dex, _sym: _deep(110.0),
        )
        return [t["exit_reason"] for t in res["trades"]] == ["split_margin_leg_liquidation"]

    # Pool 5000 - 2000 = 3000 against 22 000 of notional: 13.6% is below 16.7% (3x) and above 5% (10x).
    assert liquidated(3) and not liquidated(10)


def test_hyperliquid_quotes_carry_the_max_leverage() -> None:
    payload = [{"universe": [{"name": "SOL", "maxLeverage": 20}]}, [{"markPx": "100", "funding": "0", "openInterest": "1"}]]
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)))
    assert cds.fetch_hyperliquid_quotes(client)["SOL"].max_leverage == 20
    assert lc.leg_maintenance_margin_rate(20) == 0.025 and lc.leg_maintenance_margin_rate(None) == 0.025


def test_cex_dex_exit_profile_describes_what_the_exits_do(tmp_path: Path) -> None:
    """The two payback locks of #385 were never wired: an unpaid pair below Tier-0 does close, so the profile says so."""
    assert not lc.CEX_DEX_EXIT.underwater_requires_paid_back and not lc.CEX_DEX_EXIT.soft_min_hold_includes_payback
    _held_pair(tmp_path / "p", live_spread_apr_pct=1.0, ewma_spread_apr_pct=1.0, ewma_12h_apr_pct=1.0)
    cfg = cdx.CexDexPaperConfig(
        min_tick_interval_ms=1_200_000, exit_confirm_ticks=2, min_streak_spacing_hours=0.4, enable_underwater_roe_exit=True,
        reserve_benchmark_apr_pct=10.42, idle_cash_lending_apr_pct=10.42, payback_bleed_exit_cost_ratio=1.0,
    )
    closed: list[dict[str, Any]] = []
    for i in range(3):
        closed += cdx.run_cex_dex_paper_tick(
            state_dir=tmp_path / "p", cfg=cfg, now_ms=WED + i * 30 * M, hl_quotes={"SOL": _q("hyperliquid", 1.0)},
            cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0, raw="SOLUSDT", funding_interval_h=8.0)}},
            book_fetcher=lambda *_: _deep(),
        )["trades_this_tick"]
    assert [(t["paid_back"], t["reason"].split("(")[0]) for t in closed] == [(False, "underwater_roe_exit")]


# --------------------------------------------------------------------------- spot_perp


def _spot_pos(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "base_symbol": "BTC", "spot_pair": "@142", "spot_token": "UBTC", "asset_tier": "Crypto - Large Cap", "qty": 0.1,
        "direction": "forward", "max_leverage": 40, "last_spot_px": 100_000.0, "last_perp_px": 100_000.0,
        "spot_notional_usd": 10_000.0, "spot_collateral_usd": 10_000.0, "perp_notional_usd": 10_000.0,
        "perp_margin_usd": 8_000.0, "rate_mode": "floating", "boros_margin_usd": 0.0, "opened_ms": WED - 48 * H,
        "last_accrual_ms": WED - 30 * M, "hours_held": 47.5, "entry_cost_usd": 5.0, "cum_cost_usd": 5.0,
        "entry_funding_apr_pct": 11.0,
    }
    return {**base, **kw}


def _spot_state(state_dir: Path, pos: dict[str, Any], *, last_tick_ms: int) -> None:
    state_dir.mkdir(parents=True)
    margin = float(pos["perp_margin_usd"]) + float(pos["boros_margin_usd"])
    doc = {
        "starting_capital_usd": 50_000.0, "equity_usd": 50_000.0, "free_cash_usd": 40_000.0 - margin, "hlp_reserve_usd": 0.0,
        "swept_treasury_usd": 0.0, "last_tick_ms": last_tick_ms, "positions": {"BTC": pos},
    }
    (state_dir / "state.json").write_text(json.dumps(doc), encoding="utf-8")


def _spot_cfg(**kw: Any) -> spa.SpotPerpPaperConfig:
    base: dict[str, Any] = {
        "min_tick_interval_ms": 1_200_000, "hlp_reserve_share": 0.0, "max_hlp_reserve_share": 0.0,
        "enable_treasury_auto_sweep": False, "enable_idle_hlp_sweep": False, "enable_yield_bearing_collateral": False,
    }
    return spa.SpotPerpPaperConfig(**{**base, **kw})


def test_spot_perp_cli_reads_the_files_the_worker_jobs_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from hl_quant.scheduler import build_job_specs
    from scripts.analytics import run_hl_spot_perp_paper_tick as cli

    data = tmp_path / "data"
    jobs = {j.name: j.build_command(tmp_path, data, False) for j in build_job_specs()}

    def arg(job: str, flag: str) -> Path:
        return Path(jobs[job][jobs[job].index(flag) + 1])

    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    liq = {"clusters": [{"coin": "BTC", "mark_px": 100.0, "nearest_short_liq_px": 112.9}, {"coin": "ETH", "mark_px": 1.0}]}
    market = {"is_hyperliquid": True, "underlying": "BTC", "best_bid_apr_pct": 18.0, "days_to_maturity": 40}
    yields = {"peg_healthy": True, "inputs": {"khype_apy_pct": 1.9}, "strategies": []}
    for path, doc in (
        (arg("liq_funding_alpha", "--output-dir") / "snapshot.json", liq),
        (arg("boros_paper", "--snapshot-path"), {"observed_at_ms": now, "markets": [market]}),
        (arg("boros_paper", "--snapshot-path").parents[1] / "hl_hyperevm_yield_stack" / "snapshot.json", yields),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), encoding="utf-8")

    seen: dict[str, Any] = {}

    def fake_tick(_client: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"status": "duplicate_hour_skipped"}

    monkeypatch.setattr(cli.spa, "run_spot_perp_paper_tick", fake_tick)
    res = CliRunner().invoke(cli.app, ["--state-dir", str(arg("spot_perp_paper", "--state-dir")), "--exit-only"])
    assert res.exit_code == 0, res.output
    assert spa._extract_upside_squeeze_coins(seen["liq_signals"]) == {"BTC"}
    assert seen["boros_rates"]["BTC"]["fixed_bid_apr_pct"] == 18.0
    assert spa._load_yield_benchmarks(seen["data_root"], seen["cfg"])[2] == yields["inputs"]


@pytest.mark.parametrize("matured", [False, True])
def test_spot_perp_new_boros_lock_returns_the_margin_of_the_matured_one(tmp_path: Path, matured: bool) -> None:
    pos = _spot_pos(
        rate_mode="boros_fixed", boros_locked_apr_pct=15.0, boros_margin_usd=1_000.0,
        boros_maturity_ms=WED - H if matured else WED + 5 * 24 * H,
    )
    _spot_state(tmp_path / "p", pos, last_tick_ms=WED - 30 * M)
    book = ([(99_999.0, 50.0)], [(100_001.0, 50.0)])
    market = {
        "base_symbol": "BTC", "spot_pair": "@142", "spot_token": "UBTC", "quote_token": "USDC", "spot_mid_px": 100_000.0,
        "perp_mark_px": 100_000.0, "perp_oracle_px": 100_000.0, "funding_rate_h": 0.0000125, "spot_day_vol_usd": 5e7,
        "perp_day_vol_usd": 1e9, "perp_oi_usd": 1e9, "max_leverage": 40,
    }
    state = spa.run_spot_perp_paper_tick(
        None, state_dir=tmp_path / "p", cfg=_spot_cfg(), now_ms=WED, markets=[market], book_fetcher=lambda *_: book,
        hlp_summary=(10.0, 1e8), exit_only=True,
        boros_rates={"BTC": {"fixed_bid_apr_pct": 25.0, "maturity_ms": WED + 60 * 24 * H, "days_to_maturity": 60.0}},
    )["state"]
    held = state["positions"]["BTC"]
    assert (held["rate_mode"], held["boros_margin_usd"]) == ("boros_fixed", 1_000.0)
    assert (held["boros_locked_apr_pct"] > 20.0) is matured
    assert state["free_cash_usd"] == pytest.approx(31_000.0, abs=1.0)
    assert state["equity_usd"] == pytest.approx(50_000.0, abs=1.0)


def test_spot_perp_failed_funding_history_still_pays_the_whole_coupon(tmp_path: Path) -> None:
    """Ticks run at :57 and :12: the ``:00`` coupon used to be paid for the 15 minutes between them."""
    settle = WED // H * H + H
    rate = 0.0001

    def handler(req: httpx.Request) -> httpx.Response:
        kind = json.loads(req.content or b"{}").get("type")
        if kind == "metaAndAssetCtxs":
            ctx = {"markPx": "100000", "oraclePx": "100000", "funding": str(rate), "dayNtlVlm": "1e9", "openInterest": "10000"}
            return httpx.Response(200, json=[{"universe": [{"name": "BTC", "maxLeverage": 40}]}, [ctx]])
        if kind == "spotMetaAndAssetCtxs":
            meta = {
                "tokens": [{"index": 0, "name": "USDC"}, {"index": 1, "name": "UBTC"}],
                "universe": [{"name": "@142", "tokens": [1, 0]}],
            }
            return httpx.Response(200, json=[meta, [{"coin": "@142", "midPx": "100000", "dayNtlVlm": "5e7"}]])
        if kind == "l2Book":
            levels = [[{"px": "99999", "sz": "50"}], [{"px": "100001", "sz": "50"}]]
            return httpx.Response(200, json={"levels": levels})
        return httpx.Response(500)  # fundingHistory included

    prev = settle - 3 * M
    _spot_state(tmp_path / "p", _spot_pos(last_accrual_ms=prev, opened_ms=prev - 48 * H, hours_held=48.0), last_tick_ms=prev)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        state = spa.run_spot_perp_paper_tick(
            client, state_dir=tmp_path / "p", cfg=_spot_cfg(enable_boros_fixed_lock=False), now_ms=settle + 12 * M,
            hlp_summary=(10.0, 1e8), boros_rates={}, exit_only=True,
        )["state"]
    held = state["positions"]["BTC"]
    assert held["cum_funding_usd"] == pytest.approx(10_000.0 * rate)
    assert held["hours_held"] == 48.25
