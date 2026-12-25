"""Regression tests for the 25 December audit of HIP-3, Boros, Stat-Arb and the shadow paper books."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_boros_paper as bp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.apps.boros import floating
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from hl_quant.apps.crowding_fade import CrowdingFadeConfig, run_crowding_fade_paper_tick
from hl_quant.apps.hip3_equity_rv import Hip3EquityRvConfig, run_hip3_equity_rv_paper_tick
from hl_quant.apps.hip3_tradfi_mm import Hip3TradfiMmConfig, run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hlp_flow_liq import HlpFlowLiqConfig, run_hlp_flow_liq_paper_tick
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.data.uw_feed import NON_US_EQUITY_COLLISIONS, run_uw_feed_sync
from hl_quant.domain.instruments import (
    HKEX_HOLIDAYS,
    SSE_HOLIDAYS,
    TSE_HOLIDAYS,
    hip3_pair_session_base,
    is_hip3_underlying_off_hours,
)

H = 3_600_000


def _ms(*ymd_hm: int) -> int:
    return int(datetime(*ymd_hm, tzinfo=timezone.utc).timestamp() * 1000)  # type: ignore[misc]


# --------------------------------------------------------------------------- calendars

US_DAY = _ms(2026, 12, 21, 16, 0)  # Mon 11:00 New York, night in Asia
ASIA_DAY = _ms(2026, 12, 22, 1, 40)  # Tue 10:40 Seoul, 09:40 Shanghai, 20:40 New York (daily pause)
SATURDAY = _ms(2026, 12, 19, 16, 0)
CHRISTMAS = _ms(2026, 12, 25, 15, 0)  # 10:00 New York, 23:00 Shanghai


@pytest.mark.parametrize(
    ("ticker", "closed"),
    [
        ("NVDA", {"us": False, "asia": True, "sat": True, "xmas": True}),
        # Nasdaq: SpaceX since 2026-06-12, Anthropic since 2026-11-19, the SK hynix ADS since 2026-07-10.
        ("xyz:SPCX", {"us": False, "asia": True, "sat": True, "xmas": True}),
        ("xyz:ANT", {"us": False, "asia": True, "sat": True, "xmas": True}),
        ("para:ANTH", {"us": False, "asia": True, "sat": True, "xmas": True}),
        ("xyz:SKHY", {"us": False, "asia": True, "sat": True, "xmas": True}),
        # The Seoul share of the same company, and Unitree on the Shanghai STAR market.
        ("xyz:SKHX", {"us": True, "asia": False, "sat": True, "xmas": True}),
        ("para:UNITREE", {"us": True, "asia": False, "sat": True, "xmas": True}),
        # Hong Kong and Tokyo: pairs of these stocks are on the production watch list.
        ("xyz:SHEIN", {"us": True, "asia": False, "sat": True, "xmas": True}),
        ("xyz:MINIMAX", {"us": True, "asia": False, "sat": True, "xmas": True}),
        ("xyz:ZHIPU", {"us": True, "asia": False, "sat": True, "xmas": True}),
        ("xyz:KIOXIA", {"us": True, "asia": False, "sat": True, "xmas": True}),
        # Not listed anywhere yet.
        ("io:OAI", {"us": False, "asia": False, "sat": False, "xmas": False}),
    ],
)
def test_entries_follow_the_exchange_where_the_stock_is_listed(ticker: str, closed: dict[str, bool]) -> None:
    times = {"us": US_DAY, "asia": ASIA_DAY, "sat": SATURDAY, "xmas": CHRISTMAS}
    assert {k: is_hip3_underlying_off_hours(ticker, ts) for k, ts in times.items()} == closed


def test_shanghai_lunch_break_and_the_published_2027_holidays() -> None:
    def shut(*utc: int) -> bool:
        return is_hip3_underlying_off_hours("UNITREE", _ms(*utc))

    assert [shut(2026, 12, 22, 3, 29), shut(2026, 12, 22, 4, 0), shut(2026, 12, 22, 5, 0), shut(2026, 12, 22, 7, 0)] == [
        False, True, False, True,
    ]  # fmt: skip
    # Notice of the three mainland exchanges of 2026-12-23; its weekend days are left out.
    published = [
        "Fri 01-01", "Fri 02-05", "Mon 02-08", "Tue 02-09", "Wed 02-10", "Thu 02-11", "Fri 02-12", "Mon 04-05",
        "Mon 05-03", "Tue 05-04", "Wed 05-05", "Wed 06-09", "Wed 09-15", "Fri 10-01", "Mon 10-04", "Tue 10-05",
        "Wed 10-06", "Thu 10-07",
    ]  # fmt: skip
    assert [d.strftime("%a %m-%d") for d in sorted(SSE_HOLIDAYS)] == published
    assert shut(2027, 2, 8, 2, 0) and not shut(2027, 2, 15, 2, 0)


def test_hong_kong_and_tokyo_sessions() -> None:
    def shut(ticker: str, *utc: int) -> bool:
        return is_hip3_underlying_off_hours(ticker, _ms(*utc))

    # 11:59, 12:30, 13:00 and 16:00 in Hong Kong; 11:29, 12:00, 12:30 and 15:30 in Tokyo.
    hours = [(3, 59), (4, 30), (5, 0), (8, 0)]
    assert [shut("SHEIN", 2026, 12, 22, *t) for t in hours] == [False, True, False, True]
    hours = [(2, 29), (3, 0), (3, 30), (6, 30)]
    assert [shut("KIOXIA", 2026, 12, 22, *t) for t in hours] == [False, True, False, True]
    # The eve of the Lunar New Year is a half day in Hong Kong and an ordinary day in Tokyo.
    assert [shut("SHEIN", 2027, 2, 5, 3, 0), shut("SHEIN", 2027, 2, 5, 6, 0), shut("KIOXIA", 2027, 2, 5, 6, 0)] == [False, True, False]
    # HKEX circular CT/077/26 of 2026-06-01, and the Cabinet Office list of Japan with the year-end closing.
    assert " ".join(d.strftime("%a%m%d") for d in sorted(HKEX_HOLIDAYS) if d.year == 2027) == (
        "Fri0101 Mon0208 Tue0209 Fri0326 Mon0329 Mon0405 Thu0513 Wed0609 Thu0701 Thu0916 Fri1001 Fri1008 Mon1227"
    )
    assert " ".join(d.strftime("%a%m%d") for d in sorted(TSE_HOLIDAYS) if d.year == 2027) == (
        "Fri0101 Mon0111 Thu0211 Tue0223 Mon0322 Thu0429 Mon0503 Tue0504 Wed0505 Mon0719 Wed0811 Mon0920 Thu0923"
        " Mon1011 Wed1103 Tue1123 Fri1231"
    )


# --------------------------------------------------------------------------- HIP-3 book


def _mkt(dex: str, apr: float, *, sym: str = "NVDA", px: float = 100.0, full: str | None = None, lev: int = 10) -> hip3.Hip3BuilderMarket:
    return hip3.Hip3BuilderMarket(
        dex=dex, dex_full_name=dex, full_symbol=full or f"{dex}:{sym}", base_symbol=hip3.canonicalize_hip3_base(sym),
        mark_px=px, oracle_px=px, basis_vs_oracle_bps=0.0, funding_rate_h=apr / 876_000.0, funding_apr_pct=apr,
        day_vol_usd=1e7, oi_usd=5e6, only_isolated=False, max_leverage=lev, growth_mode=True,
        est_taker_fee_bps=0.9, est_maker_fee_bps=0.3,
    )  # fmt: skip


def _deep_book(_sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return [(99.99, 1e5)], [(100.01, 1e5)]


def _hip3(state_dir: Path, now: int, markets: list[hip3.Hip3BuilderMarket], **cfg: Any) -> dict[str, Any]:
    config = hp.Hip3PaperConfig(
        min_clean_streak=1, use_ewma_entry_gate=False, min_half_life_to_breakeven_ratio=0.0, enable_lighter_rwa=True, **cfg
    )
    return hp.run_hip3_paper_tick(
        state_dir=state_dir, cfg=config, now_ms=now, markets=markets, book_fetcher=_deep_book, info_url="http://test.invalid"
    )


@pytest.mark.parametrize("sym", ["SPCX", "ANT", "SKHY"])
def test_hip3_opens_a_nasdaq_stock_in_the_us_session_only(tmp_path: Path, sym: str) -> None:
    pair = [_mkt("xyz", 60.0, sym=sym), _mkt("lighter", 0.0, sym=sym, full="lighter:216")]
    base = hip3.canonicalize_hip3_base(sym)
    for name, ts in (("asia", ASIA_DAY), ("saturday", SATURDAY), ("christmas", CHRISTMAS)):
        shut = _hip3(tmp_path / name, ts, pair)["state"]
        assert shut["positions"] == {}
        assert [r["reason_raw"] for r in shut["recent_gate_rejections"]] == ["off_hours"], name
    assert list(_hip3(tmp_path / "us", US_DAY, pair)["state"]["positions"]) == [base]


def test_the_seoul_share_and_the_nasdaq_ads_keep_their_own_hours(tmp_path: Path) -> None:
    seoul = [_mkt("xyz", 60.0, sym="SKHX"), _mkt("io", 0.0, sym="SKHX")]
    assert _hip3(tmp_path / "us", US_DAY, seoul)["state"]["positions"] == {}
    assert list(_hip3(tmp_path / "asia", ASIA_DAY, seoul)["state"]["positions"]) == ["SKHX"]
    assert hip3_pair_session_base("SKHX", "lighter:216", "variational:SKHY-PERP") == "SKHY"
    assert hip3_pair_session_base("SKHX", "lighter:189", "xyz:SKHX") == "SKHX"


def test_earnings_blackout_reaches_the_2026_listings(tmp_path: Path) -> None:
    def fetch(path: str, _params: dict[str, Any] | None) -> dict[str, Any]:
        tk = path.split("/")[2]
        if path.startswith("/shorts/"):
            return {"data": [{"timestamp": "2026-12-21T15:00:00Z", "fee_rate": "0.5", "short_shares_available": 10}]}
        dates = {"SPCX": "2026-12-22", "SKHY": "2026-12-22"}
        return {"data": [{"report_date": dates[tk]}] if path.startswith("/earnings/") and tk in dates else []}

    snap = run_uw_feed_sync(
        tmp_path, now_utc=datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc), endpoint_fetcher=fetch, pace_sec=0.0
    )
    assert {tk: snap["by_ticker"][tk]["earnings_dates"] for tk in ("SPCX", "ANT", "SKHY")} == {
        "SPCX": ["2026-12-22"], "ANT": [], "SKHY": ["2026-12-22"],
    }  # fmt: skip
    # The same list filters the universe of the forward-paper tracks, which must not change under them.
    assert {"SPCX", "ANT", "SKHY"} <= NON_US_EQUITY_COLLISIONS
    for sym in ("SPCX", "SKHY", "ANT"):
        pair = [_mkt("xyz", 60.0, sym=sym), _mkt("lighter", 0.0, sym=sym, full="lighter:216")]
        state = _hip3(tmp_path / f"hip3_{sym}", US_DAY, pair, enable_uw_earnings_blackout=True)["state"]
        blocked = [r["reason_raw"] for r in state["recent_gate_rejections"]]
        assert (blocked, len(state["positions"])) == (([], 1) if sym == "ANT" else (["earnings_blackout"], 0)), sym


@pytest.mark.parametrize("px", [100.3, 99.7])  # against the short leg, then against the long one
def test_unknown_maximum_leverage_is_not_a_liquidation(tmp_path: Path, px: float) -> None:
    _hip3(tmp_path, US_DAY, [_mkt("xyz", 60.0), _mkt("io", 0.0)])
    moved = _hip3(tmp_path, US_DAY + H, [_mkt("xyz", 60.0, px=px, lev=0), _mkt("io", 0.0, px=px, lev=0)])
    assert list(moved["state"]["positions"]) == ["NVDA"] and moved["trades"] == []


def test_visible_leg_is_marked_and_liquidated_while_the_other_venue_is_silent(tmp_path: Path) -> None:
    lighter = _mkt("lighter", 0.0, full="lighter:7")
    opened = _hip3(tmp_path, US_DAY, [_mkt("xyz", 60.0), lighter])["state"]
    assert opened["positions"]["NVDA"]["short_symbol"] == "xyz:NVDA"
    held = _hip3(tmp_path, US_DAY + H, [_mkt("xyz", 60.0, px=110.0)])["state"]["positions"]["NVDA"]
    held = _hip3(tmp_path, US_DAY + 3 * H, [_mkt("xyz", 60.0, px=110.0)])["state"]["positions"]["NVDA"]
    assert held["venue_silent_hours"] == 2.0 and held["missing_quote_ticks"] == 0
    assert held["last_short_px"] == held["last_long_px"] == pytest.approx(110.0)
    assert held["cum_basis_mtm_usd"] == pytest.approx(0.0, abs=0.01)  # the legs hedge each other

    # The venue answers again with another price: the estimate is replaced by the real marks to the cent.
    fork = tmp_path.with_name(f"{tmp_path.name}_back")
    fork.mkdir()
    for name in ("state.json", "ticks.parquet", "trades.parquet"):
        (fork / name).write_bytes((tmp_path / name).read_bytes())
    back = _hip3(fork, US_DAY + 4 * H, [_mkt("xyz", 60.0, px=112.0), _mkt("lighter", 0.0, px=111.9, full="lighter:7")])
    pos = back["state"]["positions"]["NVDA"]
    assert "venue_silent_hours" not in pos
    assert pos["cum_basis_mtm_usd"] == pytest.approx(pos["long_qty"] * 11.9 - pos["short_qty"] * 12.0, abs=0.01)

    # +60% on a 2x short: its margin is gone, whatever the silent venue would say.
    res = _hip3(tmp_path, US_DAY + 5 * H, [_mkt("xyz", 60.0, px=160.0)], max_tick_nav_jump_pct=0.0)
    assert [t["exit_reason"] for t in res["trades"]] == ["split_margin_leg_liquidation"]
    assert res["state"]["positions"] == {}


# --------------------------------------------------------------------------- a killed or damaged tick


class _Killed(BaseException):
    """Stands for SIGKILL: nothing in the tick may catch it."""


def _kill_before(monkeypatch: pytest.MonkeyPatch, target: Path, run: Callable[[], Any]) -> None:
    replace = os.replace

    def killer(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(dst) == target:
            raise _Killed
        replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", killer)
        with pytest.raises(_Killed):
            run()


def test_hip3_open_and_close_survive_a_tick_killed_before_its_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rich, flipped = [_mkt("xyz", 60.0), _mkt("io", 0.0)], [_mkt("xyz", -80.0), _mkt("io", 0.0)]
    _hip3(tmp_path, US_DAY - 6 * H, [])
    _kill_before(monkeypatch, tmp_path / "state.json", lambda: _hip3(tmp_path, US_DAY, rich))
    state = _hip3(tmp_path, US_DAY + H, rich)["state"]
    assert list(state["positions"]) == ["NVDA"] and state["positions"]["NVDA"]["opened_ms"] == US_DAY
    _kill_before(monkeypatch, tmp_path / "state.json", lambda: _hip3(tmp_path, US_DAY + 2 * H, flipped))
    flat = [_mkt("xyz", 0.0), _mkt("io", 0.0)]
    assert _hip3(tmp_path, US_DAY + 3 * H, flat)["state"]["closed_pairs_count"] == 1
    trades = pd.read_parquet(tmp_path / "trades.parquet")
    assert list(trades["action"]) == ["OPEN", "CLOSE"]


FADE = {
    f"C{i:02d}": {
        "mark_px": 10.0 + i, "oracle_px": 10.0 + i, "prev_day_px": 10.0 + i, "funding_h": (i - 5.5) * 1e-5,
        "funding_apr_pct": (i - 5.5) * 8.76, "day_vol_usd": 5e7, "oi_usd": 5e7,
    }
    for i in range(12)
}  # fmt: skip


def _fade(d: Path, now: int, universe: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    cfg = CrowdingFadeConfig(rebalance_deadband_weight=0.001)
    return run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=now, universe=FADE if universe is None else universe)


def _equity_rv(d: Path, now: int, *, mult: float = 1.0) -> dict[str, Any]:
    names = ("NVDA", "MU", "AAPL", "TSLA", "GOOGL", "META", "SKHX", "SOXL")
    closes = {f"xyz:{s}": [100.0] * 50 + [100.0 + (i - 3.5) * k * 0.03 for k in range(26)] for i, s in enumerate(names)}
    ctx = {
        s: {"mark_px": c[-1] * (mult if s == "xyz:NVDA" else 1.0), "oracle_px": c[-1], "funding_h": 1e-5, "funding_apr_pct": 8.8,
            "day_vol_usd": 1e8, "oi_usd": 1e8}
        for s, c in closes.items()
    }  # fmt: skip
    return run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=Hip3EquityRvConfig(), now_ms=now, market_ctx=ctx, closes_by_sym=closes)


def _hlp(d: Path, now: int, *, regime: str = "CALM") -> dict[str, Any]:
    universe = {c: {"mark_px": px, "funding_apr_pct": 10.0, "day_vol_usd": 5e8, "oi_usd": 2e8} for c, px in (("BTC", 6e4), ("ETH", 3e3))}
    onchain = {
        "observed_at_ms": now, "hlp_mm_pnl": {"mm_pnl_regime": regime},
        "h5_events": [{"coin": "BTC", "hlp_net_usd": 5e6, "hlp_tvl_share_pct": 3.5}, {"coin": "ETH", "hlp_net_usd": -4e6, "hlp_tvl_share_pct": -2.8}],
    }  # fmt: skip
    return run_hlp_flow_liq_paper_tick(None, state_dir=d, cfg=HlpFlowLiqConfig(), now_ms=now, universe_override=universe, onchain_snapshot=onchain)


def _mm(d: Path, now: int) -> dict[str, Any]:
    book = {"levels": [[{"px": "139.9", "sz": "12"}], [{"px": "140.1", "sz": "8"}]]}
    snap = {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 140.0, "day_ntl_vlm": 5e6, "book": book, "traded_range": (138.0, 142.0)}
    return run_hip3_tradfi_mm_paper_tick(None, state_dir=d, cfg=Hip3TradfiMmConfig(), now_ms=now, market_snapshots=[snap])


def _basis(d: Path, now: int, *, hl_px: float = 60_180.0) -> dict[str, Any]:
    quote = {"funding_apr_pct": 12.0, "day_vol_usd": 5e8, "oi_usd": 2e8}
    cfg = CexDexBasisConfig(min_persist_ticks=1, min_aligned_funding_apr_pct=0.0, require_multi_venue_consensus=False)
    return run_cex_dex_basis_paper_tick(
        None, state_dir=d, cfg=cfg, now_ms=now, hl_quotes={"BTC": {"mark_px": hl_px, **quote}},
        cex_quotes={"binance": {"BTC": {"mark_px": 60_000.0, **quote, "funding_apr_pct": 8.0}}},
    )  # fmt: skip


def _vrp(d: Path, now: int, *, call_px: float = 420.0) -> dict[str, Any]:
    from hl_quant.apps.options_vrp.pricing import OptionQuote

    exp = US_DAY + 72 * H
    rows = [
        (50_000.0, "C", 1200.0, 0.50), (50_000.0, "P", 1190.0, -0.50), (52_000.0, "C", call_px, 0.22), (55_000.0, "C", 80.0, 0.05),
        (48_000.0, "P", 410.0, -0.22), (45_000.0, "P", 70.0, -0.05),
    ]  # fmt: skip
    chain = [
        OptionQuote(f"BTC-24DEC26-{k:.0f}-{t}", "BTC", exp, k, t, 50_000.0, 55.0, px, px * 0.98, px * 1.02, 50.0, 3.0, delta)
        for k, t, px, delta in rows
    ]
    return run_options_vrp_paper_tick(
        None, state_dir=d, cfg=OptionsVrpConfig(underlyings=("BTC",)), now_ms=now, chains_by_coin={"BTC": chain},
        closes_by_coin={"BTC": [50_000.0 * (1.001 if i % 2 else 0.999) for i in range(40)]},
    )  # fmt: skip


SHADOW_BOOKS = pytest.mark.parametrize("tick", [_fade, _equity_rv, _hlp, _mm, _basis, _vrp])


@SHADOW_BOOKS
def test_shadow_book_never_restarts_from_the_initial_capital(tmp_path: Path, tick: Callable[..., dict[str, Any]]) -> None:
    tick(tmp_path, US_DAY)
    whole = (tmp_path / "state.json").read_bytes()
    for damaged in (whole[: len(whole) // 2], None):
        (tmp_path / "state.json").unlink() if damaged is None else (tmp_path / "state.json").write_bytes(damaged)
        with pytest.raises(ValueError):
            tick(tmp_path, US_DAY + H)
        assert not (tmp_path / "state.json").exists() if damaged is None else (tmp_path / "state.json").read_bytes() == damaged
    assert len(pd.read_parquet(tmp_path / "ticks.parquet")) == 1


@SHADOW_BOOKS
def test_shadow_book_loses_no_hour_of_history_when_a_tick_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tick: Callable[..., dict[str, Any]]
) -> None:
    tick(tmp_path, US_DAY)
    _kill_before(monkeypatch, tmp_path / "ticks.parquet", lambda: tick(tmp_path, US_DAY + H))
    assert tick(tmp_path, US_DAY + H + 120_000)["status"] == "duplicate_tick_skipped"
    assert list(pd.read_parquet(tmp_path / "ticks.parquet")["tick_ms"]) == [US_DAY, US_DAY + H]
    assert json.loads((tmp_path / "state.json").read_text())["last_tick_ms"] == US_DAY + H


# --------------------------------------------------------------------------- journal of the shadow books


def _journal(directory: Path, state: dict[str, Any]) -> pd.DataFrame:
    trades = pd.read_parquet(directory / "trades.parquet")
    assert trades["cost_usd"].sum() == pytest.approx(state["cum_costs_usd"], abs=0.01)  # no cost outside the journal
    return trades


def test_crowding_fade_journal_explains_the_result_of_each_leg(tmp_path: Path) -> None:
    _fade(tmp_path, US_DAY)
    flipped = {
        c: {**x, "mark_px": x["mark_px"] * 1.01, "funding_h": -x["funding_h"], "funding_apr_pct": -x["funding_apr_pct"]}
        for c, x in FADE.items()
        if c != "C00"
    }
    _fade(tmp_path, US_DAY + 5 * H, flipped)
    crash = {c: {**x, "mark_px": x["mark_px"] * (3.0 if x["funding_h"] > 0 else 1.0)} for c, x in flipped.items()}
    state = _fade(tmp_path, US_DAY + 6 * H, crash)["state"]
    assert state["dd_stop_halted"] and state["positions"] == []
    trades = _journal(tmp_path, state)
    assert set(trades["action"]) == {"OPEN", "REBALANCE", "CLOSE"} and set(trades["reason"]) == {"rebalance", "dd_stop"}
    closed = trades[trades["action"] == "CLOSE"]
    parts = closed["price_pnl_usd"] + closed["funding_pnl_usd"] - closed["round_trip_cost_usd"]
    assert (parts - closed["final_net_pnl_usd"]).abs().max() < 0.01
    earned = state["equity_usd"] - 50_000.0 - state["cum_idle_yield_usd"]
    assert closed["final_net_pnl_usd"].sum() == pytest.approx(earned, abs=0.05)
    assert closed["funding_pnl_usd"].sum() == pytest.approx(state["cum_funding_usd"], abs=0.05)


def test_basis_journal_keeps_both_prices_of_a_pair(tmp_path: Path) -> None:
    _basis(tmp_path, US_DAY)
    _basis(tmp_path, US_DAY + H)
    state = _basis(tmp_path, US_DAY + 2 * H, hl_px=60_010.0)["state"]
    trades = _journal(tmp_path, state)
    close = trades.iloc[-1]
    assert list(trades["action"]) == ["OPEN", "CLOSE"] and close["reason"] == "basis_reverted"
    assert (close["entry_hl_px"], close["entry_cex_px"], close["hl_px"], close["cex_px"]) == (60_180.0, 60_000.0, 60_010.0, 60_000.0)
    assert close["price_pnl_usd"] == pytest.approx(state["cum_basis_pnl_usd"], abs=0.01) and close["hours_held"] == 2.0
    assert close["funding_pnl_usd"] == pytest.approx(state["cum_funding_usd"], abs=0.01)
    assert close["final_net_pnl_usd"] == pytest.approx(state["equity_usd"] - 50_000.0 - state["cum_idle_yield_usd"], abs=0.01)


def test_the_other_shadow_books_write_their_trades(tmp_path: Path) -> None:
    rv = tmp_path / "rv"
    _equity_rv(rv, US_DAY)
    trades = _journal(rv, _equity_rv(rv, US_DAY + 30 * H, mult=1.05)["state"])
    assert set(trades["action"]) >= {"OPEN"} and trades["coin"].str.startswith("xyz:").all()

    hlp = tmp_path / "hlp"
    _hlp(hlp, US_DAY)
    trades = _journal(hlp, _hlp(hlp, US_DAY + H, regime="TOXIC_INFORMED_FLOW")["state"])
    assert list(trades["action"]) == ["OPEN", "OPEN", "CLOSE", "CLOSE"]
    assert set(trades["reason"]) == {"rebalance", "toxic_flow_standdown"}

    mm = tmp_path / "mm"
    _mm(mm, US_DAY)
    trades = _journal(mm, _mm(mm, _ms(2026, 12, 22, 0, 30))["state"])
    assert list(trades["action"]) == ["FILL"] and trades["edge_usd"].iloc[0] > 0.0

    vrp = tmp_path / "vrp"
    opened = _vrp(vrp, US_DAY)["state"]
    assert len(opened["positions"]) == 4
    state = _vrp(vrp, US_DAY + H, call_px=2_400.0)["state"]
    trades = _journal(vrp, state)
    legs = trades[trades["action"] == "CLOSE"]
    assert (trades["action"] == "OPEN").sum() == len(legs) == 4 and set(legs["structure_id"]) == {f"BTC:short_vrp:{US_DAY}"}
    hedges = trades.loc[trades["action"] == "HEDGE", "cost_usd"].sum()
    earned = state["equity_usd"] - 50_000.0 - state["cum_idle_yield_usd"] - state["cum_hedge_pnl_usd"] + hedges
    assert legs["final_net_pnl_usd"].sum() == pytest.approx(earned, abs=0.05)


# --------------------------------------------------------------------------- Boros

T0 = _ms(2026, 12, 21, 7, 20)
MATURITY = _ms(2026, 12, 22, 0, 0)


def _boros_market(now: int, *, venue: str, floating: float, days: float | None = None, maturity: int = MATURITY) -> dict[str, Any]:
    left = (maturity - now) / 86_400_000.0
    return {
        "market_id": 7, "name": f"{venue} ETH", "symbol": f"{venue.upper()}-ETH", "underlying": "ETH", "venue": venue,
        "is_spread_market": False, "is_hyperliquid": venue == "hyperliquid", "is_actionable": True, "collateral_symbol": "USDT0",
        "maturity_ts": maturity // 1000, "days_to_maturity": round(left, 1) if days is None else days,
        "mark_apr_pct": 8.0, "best_bid_apr_pct": 8.0, "best_ask_apr_pct": 8.1, "floating_apr_pct": floating,
    }  # fmt: skip


def _boros_book(
    directory: Path, *, venue: str = "hyperliquid", maturity: int = MATURITY, side: str = "short_yu", opened: int = T0
) -> None:
    """A book that holds one position opened at ``opened``."""
    pos = {
        "market_id": "7", "symbol": f"{venue.upper()}-ETH", "underlying": "ETH", "venue": venue, "side": side, "notional_usd": 25_000.0,
        "entry_fixed_apr_pct": 8.0, "last_floating_apr_pct": 5.0, "last_mark_apr_pct": 8.0, "is_spread_market": False,
        "collateral_posted_usd": 1_000.0, "days_to_maturity": round((maturity - opened) / 86_400_000.0, 3), "maturity_ts": maturity // 1000,
        "opened_ms": opened, "hours_held": 0.0, "cum_funding_usd": 0.0, "cum_cost_usd": 0.0, "mtm_value_usd": 0.0, "settle_fee_apr_pct": 0.0,
    }  # fmt: skip
    directory.mkdir(parents=True, exist_ok=True)
    doc = {"starting_capital_usd": 25_000.0, "equity_usd": 25_000.0, "last_tick_ms": opened, "positions": {"7": pos}}
    (directory / "state.json").write_text(json.dumps(doc), encoding="utf-8")


def _boros(directory: Path, now: int, markets: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    cfg = bp.BorosPaperConfig(hold_to_maturity=True, idle_cash_lending_apr_pct=0.0)
    return bp.run_boros_paper_tick(
        state_dir=directory, cfg=cfg, now_ms=now, snapshot={"observed_at_ms": now, "markets": markets}, exit_only=True, **kwargs
    )


def test_boros_market_matures_by_the_clock(tmp_path: Path) -> None:
    """An 8h venue reports the days left as of its last settlement, so the feed stands still for hours."""
    _boros_book(tmp_path, venue="gate")
    for hour in range(8, 24):
        now = _ms(2026, 12, 21, hour, 20)
        pos = _boros(tmp_path, now, [_boros_market(now, venue="gate", floating=5.0, days=0.7 if hour < 16 else 0.3)])["state"]["positions"]["7"]
        assert pos["days_to_maturity"] == pytest.approx((MATURITY - now) / 86_400_000.0, abs=1e-3)
    done = _boros(tmp_path, _ms(2026, 12, 22, 0, 20), [])  # the market has left the feed
    (row,) = done["trades"]
    assert (row["reason"], row["cost_usd"]) == ("maturity_settlement", 0.0) and done["state"]["positions"] == {}
    hours = (MATURITY - T0) / H
    assert row["hours_held"] == pytest.approx(hours, abs=0.1)
    assert row["funding_pnl_usd"] == pytest.approx(25_000.0 * 0.03 * hours / 8760.0, abs=0.01)


def test_a_maturity_that_contradicts_the_days_left_is_not_used(tmp_path: Path) -> None:
    _boros_book(tmp_path)
    now = T0 + H
    pos = _boros(tmp_path, now, [_boros_market(now, venue="hyperliquid", floating=5.0, days=20.0)])["state"]["positions"]["7"]
    assert pos["days_to_maturity"] == 20.0


def _settlements(monkeypatch: pytest.MonkeyPatch, step_h: int, down: set[int]) -> tuple[list[tuple[int, float]], list[tuple[str, str]]]:
    """Coupons of a venue that settles every ``step_h`` hours, served in the format of each venue, and the host and
    symbol of the requests; requests number ``down`` fail."""
    first = _ms(2026, 12, 20, 0, 0)
    coupons = [(first + k * step_h * H + 61, 6e-6 * step_h * (1 + k % 3)) for k in range(200 // step_h)]
    asked: list[tuple[str, str]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        q: dict[str, Any] = dict(request.url.params) or json.loads(request.content)
        sym = str(q.get("coin") or q.get("contract") or q.get("instId") or q["symbol"])
        asked.append((request.url.host, sym))
        if len(asked) in down:
            return httpx.Response(503)
        if "contract" in q:  # Gate counts in seconds
            return httpx.Response(200, json=[{"t": t // 1000, "r": str(r)} for t, r in coupons if int(q["from"]) <= t // 1000 <= int(q["to"])])
        if "instId" in q:  # OKX: newest first, older than ``after``
            seen = [e for e in reversed(coupons) if e[0] < int(q.get("after") or 10**14)][: int(q.get("limit") or 100)]
            return httpx.Response(200, json={"code": "0", "data": [{"instId": sym, "fundingTime": str(t), "realizedRate": str(r), "fundingRate": str(r)} for t, r in seen]})
        window = [e for e in coupons if int(q["startTime"]) <= e[0] <= int(q["endTime"])]
        if "coin" in q:
            return httpx.Response(200, json=[{"coin": sym, "time": t, "fundingRate": str(r)} for t, r in window])
        if "category" in q:
            rows = [{"symbol": sym, "fundingRateTimestamp": str(t), "fundingRate": str(r)} for t, r in reversed(window)]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        return httpx.Response(200, json=[{"symbol": sym, "fundingTime": t, "fundingRate": str(r)} for t, r in window])

    monkeypatch.setattr(floating, "make_client", lambda **_kw: httpx.Client(transport=httpx.MockTransport(serve)))
    return coupons, asked


@pytest.mark.parametrize(
    ("venue", "step_h", "opened", "down"),
    [
        ("hyperliquid", 1, T0, set()),
        ("gate", 8, T0, set()),
        ("okx", 8, T0, set()),
        ("binance", 8, T0, set()),
        ("bybit", 8, T0, set()),
        # Opened after a coupon: seven ticks pass before the first settlement of the position.
        ("gate", 8, T0 + H, set()),
        # The history is down on the first ticks of the position, then for more than a day.
        ("hyperliquid", 1, T0, {1, 2, 3}),
        ("hyperliquid", 1, T0, set(range(5, 35))),
    ],
)
def test_boros_floating_leg_ends_at_the_settled_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, venue: str, step_h: int, opened: int, down: set[int]
) -> None:
    """The rate seen between settlements is a forecast. After each coupon the book holds what the venue paid."""
    maturity = _ms(2027, 1, 29, 0, 0)
    coupons, asked = _settlements(monkeypatch, step_h, down)
    _boros_book(tmp_path, venue=venue, maturity=maturity, opened=opened)
    ticks = max(25, max(down, default=0) + 2)
    pos: dict[str, Any] = {}
    for k in range(1, ticks + 1):
        now = opened + k * H
        market = _boros_market(now, venue=venue, floating=25.0, maturity=maturity)  # the forecast is far off
        pos = _boros(tmp_path, now, [market], settle_from_venues=True)["state"]["positions"]["7"]
    now, last = opened + ticks * H, max(t for t, _ in coupons if t <= opened + ticks * H)
    settled = sum(rate * min(1.0, (t - opened) / (step_h * H)) for t, rate in coupons if opened < t <= now)
    forecast = 0.25 * (now - last) / H / 8760.0
    fixed = 0.08 * ticks / 8760.0
    assert pos["float_settled_ms"] == pytest.approx(last, abs=1_000)
    assert pos["cum_funding_usd"] == pytest.approx(25_000.0 * (fixed - settled - forecast), abs=0.02)
    assert set(asked) == {
        {
            "hyperliquid": ("api.hyperliquid.xyz", "ETH"),
            "gate": ("api.gateio.ws", "ETH_USDT"),
            "okx": ("www.okx.com", "ETH-USDT-SWAP"),
            "binance": ("fapi.binance.com", "ETHUSDT"),
            "bybit": ("api.bybit.com", "ETHUSDT"),
        }[venue]
    }


def test_boros_settles_only_its_own_forecasts_after_a_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The previous release accrues without the record of forecasts, so the hours it ran stay as it booked them."""
    maturity = _ms(2027, 1, 29, 0, 0)
    coupons, _ = _settlements(monkeypatch, 8, set())
    _boros_book(tmp_path, venue="gate", maturity=maturity, opened=T0 + H)

    def tick(hour: int) -> dict[str, Any]:
        now = T0 + (1 + hour) * H
        market = _boros_market(now, venue="gate", floating=5.0, maturity=maturity)
        return _boros(tmp_path, now, [market], settle_from_venues=True)["state"]["positions"]["7"]

    tick(1)
    record = {k: v for k, v in json.loads((tmp_path / "state.json").read_text())["positions"]["7"].items() if k.startswith("float_")}
    with monkeypatch.context() as patch:
        patch.setattr(bp, "settle_floating", lambda *_a, **_kw: 0.0)
        for hour in range(2, 6):
            kept = tick(hour)
            assert {k: kept[k] for k in record} == record
    for hour in range(6, 9):  # the coupon of 16:00 is seen at 16:20
        pos = tick(hour)
    paid, rate = next(e for e in coupons if e[0] > T0 + 2 * H)
    settled = rate * (paid - (T0 + 6 * H)) / (8 * H)  # since the last tick of the old release
    booked = 0.05 * (5 + (T0 + 9 * H - paid) / H) / 8760.0
    assert pos["cum_funding_usd"] == pytest.approx(25_000.0 * (0.08 * 8 / 8760.0 - settled - booked), abs=0.02)


@pytest.mark.parametrize("history", ["down", "hole"])
def test_boros_keeps_the_current_rate_without_a_full_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, history: str) -> None:
    events = None if history == "down" else [(T0 + 30 * 60_000, 1.0), (T0 + 50 * 60_000, 1.0)]  # nothing before the window
    monkeypatch.setattr(floating, "_fetch_hl_settled_funding_events", lambda *_a: events)
    _boros_book(tmp_path)
    now = T0 + H
    market = _boros_market(now, venue="hyperliquid", floating=5.0)
    pos = _boros(tmp_path, now, [market], settle_from_venues=True)["state"]["positions"]["7"]
    assert pos["cum_funding_usd"] == pytest.approx(25_000.0 * 0.03 / 8760.0, abs=1e-3) and pos["float_settled_ms"] == T0


# --------------------------------------------------------------------------- Stat-Arb


def test_partial_take_profit_scales_the_whole_position(tmp_path: Path) -> None:
    eth = [3000.0 * (1 + 0.004 * ((-1) ** i)) for i in range(58)] + [2955.0, 2961.0]
    btc = [90_000.0] * 60
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0, entry_z=1.5, exit_z=0.10, stop_z=6.0, enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False, require_z_hook_confirmation=False, min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False, enable_cointegration_break_exit=False, enable_vol_jump_exit=False,
        enable_mfe_partial_tp=True, mfe_partial_tp_bps=75.0, mfe_breakeven_stop_bps=10.0,
    )  # fmt: skip

    def tick(now: int, closes: list[float]) -> dict[str, Any]:
        px = closes[-1]
        books = {c: ([(p * 0.9999, 5e4)], [(p * 1.0001, 5e4)]) for c, p in (("ETH", px), ("BTC", 90_000.0))}
        return sa.run_stat_arb_paper_tick(
            None, state_dir=tmp_path, cfg=cfg, now_ms=now, pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": closes, "BTC": btc}, live_marks={"ETH": px, "BTC": 90_000.0}, l2_books=books,
        )  # fmt: skip

    before = tick(US_DAY, eth)["state"]["positions"]["ETH/BTC"]
    doc = json.loads((tmp_path / "state.json").read_text())
    doc["positions"]["ETH/BTC"]["cum_slippage_usd"] = 10.0
    (tmp_path / "state.json").write_text(json.dumps(doc))
    up = 2961.0 * 1.022
    res = tick(US_DAY + H, [up * 1.004] * 59 + [up])
    assert [t["action"] for t in res["trades_this_tick"]] == ["PARTIAL_CLOSE"]
    after = res["state"]["positions"]["ETH/BTC"]
    kept = 1.0 - cfg.mfe_partial_realize_frac
    assert after["cum_slippage_usd"] == pytest.approx(10.0 * kept) and after["vol_scale"] == pytest.approx(before["vol_scale"] * kept)
