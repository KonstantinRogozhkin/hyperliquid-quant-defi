"""Regressions of the 2026-12-23 fund audit: allocator history, Yield Stack exits, live prices, hard stops."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.xsec.intents import build_intents
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.autopilot.portfolios.allocators import (
    VolTargetSharpePolicy,
    _aligned_return_matrix,
    _dated_daily_returns,
)
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.data.market_data_bus import MarketDataBus, MarketDataDaemon
from hl_quant.data.ws_universe import ListedCoins, fetch_listed_perps
from hl_quant.domain.positions import read_positions
from hl_quant.hl_hyperevm_yield_stack import MIN_PENDLE_PT_TTM_DAYS
from hl_quant.hl_live_marks import is_perp_coin, open_position_coins
from hl_quant.live_stop_watch import book_config
from hl_quant.portfolio.yield_stack_mix import InstrumentQuote, YieldStackMix, YieldStackSwitchPolicy, resolve_held_mix

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
T0 = 20_500 * DAY_MS


# --------------------------------------------------------------------------- allocator history


def _write_sleeve(root: Path, folder: str, *, days: int, seed: int, epoch_days: int | None = None) -> None:
    """Hourly ticks up to noon of an open day; the config hash changes ``epoch_days`` before the end."""
    n = days * 24 + 12
    rng = np.random.default_rng(seed)
    equity = 50_000.0 * np.cumprod(1.0 + rng.normal(1e-5, 4e-4, n))
    ts = [T0 + (i + 1) * HOUR_MS for i in range(n)]
    split = n if epoch_days is None else n - epoch_days * 24
    d = root / folder
    d.mkdir(parents=True)
    pd.DataFrame(
        {"tick_ms": ts, "ts_ms": ts, "equity_usd": equity, "config_hash": ["old" if i < split else "new" for i in range(n)]}
    ).to_parquet(d / "ticks.parquet", index=False)
    (d / "state.json").write_text(
        json.dumps({"equity_usd": float(equity[-1]), "starting_capital_usd": 50_000.0, "last_tick_ms": ts[-1],
                    "config_hash": "old" if epoch_days is None else "new", "positions": {}}),
        encoding="utf-8",
    )


def test_config_change_of_one_sleeve_keeps_the_whole_common_history(tmp_path: Path) -> None:
    _write_sleeve(tmp_path, "hl_xs_clv_pressure_paper", days=20, seed=1)
    _write_sleeve(tmp_path, "hl_xs_funding_vr_paper", days=20, seed=2, epoch_days=3)
    metrics = collect_desk_sleeve_metrics(tmp_path)
    names = ["xs_clv_pressure_paper", "xs_funding_vr_paper"]
    # The epoch-cut series is what the allocator used to read: 3-4 days instead of 20.
    assert len(metrics["xs_funding_vr_paper"]["daily_returns"]) <= 4
    for n in names:
        assert len(metrics[n]["full_returns_end_ms"]) == len(metrics[n]["full_returns"])
    dated = {n: _dated_daily_returns(metrics[n]) for n in names}
    open_day = pd.Timestamp(T0 + 20 * DAY_MS, unit="ms").strftime("%Y-%m-%d")
    assert all(open_day not in d for d in dated.values())
    _, n_days = _aligned_return_matrix(names, {}, dated, lookback_days=45, min_days=7)
    assert n_days >= 19

    weights, record = VolTargetSharpePolicy(name="t", min_history_days=7).allocate(
        {n: {**metrics[n], "active": True} for n in names}, dict.fromkeys(names, 0.0), tier0_apr_pct=5.0
    )
    for n in names:
        full_vol = float(np.std(list(dated[n].values()), ddof=1)) * np.sqrt(365.0) * 100.0
        assert record["observed_sleeve_vol_pct"][n] == pytest.approx(full_vol, rel=0.1)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_short_shared_window_falls_back_to_the_full_tracks() -> None:
    tracks = {"a": np.arange(10.0), "b": np.arange(12.0)}
    dated = {"a": {f"2026-01-{d:02d}": 0.0 for d in range(1, 11)}, "b": {f"2026-01-{d:02d}": 0.0 for d in range(8, 20)}}
    _, n = _aligned_return_matrix(["a", "b"], tracks, dated, lookback_days=45, min_days=7)
    assert n == 10  # only 3 shared dates: not enough to size a book on
    assert _dated_daily_returns({"daily_returns": {f"2026-01-{d:02d}": 0.01 for d in range(1, 20)}}) == {}


# --------------------------------------------------------------------------- Yield Stack exits


def _lot(instrument: str, apr: float, ttm_days: float | None, chain: str = "Ethereum") -> dict[str, Any]:
    return {"instrument": instrument, "fixed": ttm_days is not None, "chain": chain,
            "maturity_ms": None if ttm_days is None else int(T0 + ttm_days * DAY_MS),
            "entry_apr_pct": apr, "mark_apr_pct": apr}


def _stack_tick(lots: dict[str, dict[str, Any]], held: dict[str, float], quoted: dict[str, float]) -> YieldStackMix:
    quotes = {
        lots[p]["instrument"]: InstrumentQuote(lots[p]["instrument"], p, apr, lots[p]["fixed"], lots[p]["chain"], 90.0)
        for p, apr in quoted.items()
    }
    return resolve_held_mix(
        target_fractions={"axis": 0.2, "tori": 0.8}, target_apr_pct=11.6, protocol_aprs=quoted, tier0_apr_pct=6.0,
        protocol_cap=lambda _p: 1.0, alloc_weight=0.4, alloc_usd=100_000.0, held_fractions=held,
        policy=YieldStackSwitchPolicy(), quotes=quotes, held_lots=lots, now_ms=T0, prev_ms=T0 - HOUR_MS, accrual_hours=1.0,
    )


def test_pt_that_left_the_scanner_window_is_held_to_maturity() -> None:
    lots = {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 12.6, 90.0), "tori": _lot("Pendle PT-strUSD (Monad)", 11.2, 40.0),
            "infinifi": _lot("Pendle PT-siUSD (Ethereum)", 8.35, MIN_PENDLE_PT_TTM_DAYS - 0.01)}
    held = {"axis": 0.6, "tori": 0.39, "infinifi": 0.01}
    mix = _stack_tick(lots, held, {"axis": 12.6, "tori": 11.2})
    assert mix.reason == "held" and mix.switch_cost_usd == 0.0
    assert mix.fractions == pytest.approx(held, abs=1e-4)
    assert mix.lots["infinifi"]["mark_apr_pct"] == 8.35
    assert YieldStackSwitchPolicy().pt_runoff_days > MIN_PENDLE_PT_TTM_DAYS


@pytest.mark.parametrize(
    "lost",
    [_lot("Pendle PT-siUSD (Ethereum)", 8.35, 60.0), _lot("Pendle PT-siUSD (Ethereum) Loop 2x", 8.35, 10.0)],
    ids=["far from maturity", "levered"],
)
def test_other_lost_quotes_sell_only_their_own_lot(lost: dict[str, Any]) -> None:
    lots = {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 12.6, 90.0), "infinifi": lost}
    mix = _stack_tick(lots, {"axis": 0.99, "infinifi": 0.01}, {"axis": 12.6})
    assert mix.reason == "forced_missing(infinifi)"
    assert mix.fractions == pytest.approx({"axis": 0.99}, abs=1e-4)
    assert mix.switch_cost_usd == pytest.approx(100_000.0 * 0.01 * 25.0 / 1e4, rel=1e-3)


# --------------------------------------------------------------------------- live prices


HIP3_STATE = {
    "positions": {
        "NBIS": {"base_symbol": "NBIS", "short_symbol": "lighter:189", "long_symbol": "io:NBIS", "leg_notional_usd": 1000.0},
        "ANT": {"base_symbol": "ANT", "short_symbol": "para:ANTH", "long_symbol": "variational:ANTH", "leg_notional_usd": 900.0},
    }
}


def test_hip3_pairs_subscribe_to_their_hyperliquid_legs_only(tmp_path: Path) -> None:
    assert read_positions("hip3_paper", HIP3_STATE)[0].coins == ("lighter:189", "io:NBIS")
    assert is_perp_coin("io:NBIS") and is_perp_coin("BTC")
    assert not is_perp_coin("lighter:189") and not is_perp_coin("variational:ANTH")
    d = tmp_path / "hl_hip3_paper"
    d.mkdir()
    (d / "state.json").write_text(json.dumps(HIP3_STATE), encoding="utf-8")
    assert open_position_coins(tmp_path) == ["io:NBIS", "para:ANTH"]


def test_listed_coins_drops_unknown_names_and_fails_open() -> None:
    calls: list[set[str]] = []
    listed = {"": frozenset({"BTC", "HYPE"}), "io": frozenset({"io:NBIS"}), "nope": frozenset()}

    def fetch(dexs: set[str]) -> dict[str, frozenset[str]]:
        calls.append(dexs)
        return {d: listed[d] for d in dexs if d in listed}

    wanted = ["BTC", "NBIS", "io:NBIS", "io:GONE", "nope:X", "xyz:NVDA", "@107", "PURR/USDC"]
    coins = ListedCoins(lambda: wanted, fetch=fetch)
    # The xyz listing could not be read, so its coin stays; spot names are not perps and pass through.
    assert asyncio.run(coins()) == ["BTC", "io:NBIS", "xyz:NVDA", "@107", "PURR/USDC"]
    assert coins.dropped == ("NBIS", "io:GONE", "nope:X")
    asyncio.run(coins())
    assert calls == [{"", "io", "nope", "xyz"}, {"xyz"}]  # known listings are cached, the failed one is retried


def test_fetch_listed_perps_reads_main_and_builder_dexs() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["type"] == "perpDexs":
            return httpx.Response(200, json=[None, {"name": "io"}, {"name": "xyz"}])
        if body.get("dex") == "xyz":
            return httpx.Response(500)
        return httpx.Response(200, json={"universe": [{"name": "io:NBIS" if body.get("dex") else "BTC"}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert fetch_listed_perps(client, {"", "io", "xyz", "nope"}) == {
            "": frozenset({"BTC"}), "io": frozenset({"io:NBIS"}), "nope": frozenset()
        }


@pytest.mark.parametrize("stable_sec,backs_off", [(30.0, True), (0.0, False)])
def test_daemon_backs_off_when_the_socket_keeps_dropping(stable_sec: float, backs_off: bool) -> None:
    connections = 0

    class _DroppingWs:
        sent = False

        async def send(self, _msg: str) -> None:
            pass

        async def recv(self) -> str:
            if self.sent:
                raise ConnectionResetError("closed without a close frame")
            self.sent = True
            return json.dumps({"channel": "allMids", "data": {"mids": {"BTC": "50000"}}})

    @asynccontextmanager
    async def connect(*_a: Any, **_k: Any) -> Any:
        nonlocal connections
        connections += 1
        yield _DroppingWs()

    daemon = MarketDataDaemon(
        MarketDataBus(), ["BTC"], ws_connect_fn=connect, reconnect_base_sec=0.01, reconnect_max_sec=10.0,
        stable_connection_sec=stable_sec,
    )
    asyncio.run(daemon.run(duration_sec=0.5))
    # Doubling from 10 ms fits about six connections into half a second; a reset every time fits dozens.
    assert (connections <= 8) is backs_off


# --------------------------------------------------------------------------- hard stops


def _basket_tick(stopped: set[str]) -> dict[str, float]:
    cfg = replace(book_config("xs_funding_shock_paper"), enable_realistic_alo_fill_model=True, btc_beta_neutralize=False)
    held = {"ONDO": 4_686.0, "SOL": -4_686.0, "ETH": 4_000.0, "HYPE": -4_000.0}
    val = Valuation(
        positions={c: {"signed_notional_usd": v, "btc_beta": 1.0, "net_pnl_usd": 0.0} for c, v in held.items()},
        prev_equity=50_000, prev_swept=0, prev_last_idle_ms=0, eff_idle_apr_pct=0, tick_idle_yield_usd=0, btc_px_now=0,
        tick_price_pnl=0, tick_funding_pnl=0, tick_costs=0, trade_rows=[], closed_returns_bps=[], nav_guard_triggered=False,
        fresh_betas=dict.fromkeys(held, 1.0), mid_equity=50_000, dd_cur=0,
    )
    targets = {**held, "ONDO": 0.0, "SOL": 0.0}
    plan = RebalancePlan(True, False, True, False, 0, {"betas": dict.fromkeys(held, 1.0)}, targets, list(held))
    build_intents(
        ts_ms=1, ctxs={c: {"impact_spread_bps": 8.0, "mark_px": 1.0} for c in held}, cfg=cfg, valuation=val,
        rebalance=plan, stopped=stopped,
    )
    assert plan.exec_planned_targets is not None
    return plan.exec_planned_targets


def test_hard_stop_on_a_scheduled_rebalance_exits_in_full_and_stays_neutral() -> None:
    planned = _basket_tick({"ONDO"})
    assert planned["ONDO"] == 0.0
    assert abs(sum(planned.values())) <= 0.02 * 50_000.0
    # Without a stop the same exit is an ordinary passive rebalance and fills in part.
    ordinary = _basket_tick(set())
    assert 0.0 < ordinary["ONDO"] < 4_686.0
