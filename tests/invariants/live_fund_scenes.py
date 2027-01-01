"""Scenes of the live fund in its normal state, for ``test_primary_policy_golden.py``.

The recorded scenarios next to them have a closed reserve, no Yield Stack and no XS book, which is not how the fund
lives. These run ``primary_policy`` on ``live_fund_config`` from files on disk, the way the hourly job does: books with
30 days of ticks and signed legs, the Yield Stack scan, the peg quote, the breaker. Only the market snapshot is given.
Each scene names what it is there to show, so a regenerated snapshot that lost it fails.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.reserve_guard import QUOTE_FILE
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic
from hl_quant.portfolio.coin_risk import refresh_coin_closes
from tests.invariants.test_autopilot_golden import ROOT_TOKEN, FrozenEnv, snapshot_files
from tests.live_fund import ROOT, live_fund_config, xs_leg
from tests.test_audit_dec25_fund import CASH, CEX, CLV, HOUR_MS, MICRO, RESERVE, SHOCK, STACK, T0, VR, Fund
from tests.test_issuer_depeg_stop import PAR, SAMPLE_INTERVAL_MS, Market, PricedFeeds, _cost, _crash

MIN_MS = 60_000
COINS = {"BTC": 60_000.0, "ETH": 2_500.0, "SOL": 150.0, "HYPE": 40.0, "AVAX": 20.0, "LINK": 12.0}
DAILY_VOL = {"BTC": 0.02, "ETH": 0.03, "SOL": 0.045, "HYPE": 0.06, "AVAX": 0.04, "LINK": 0.04}
# Where the live allocator holds this market once it has settled.
SETTLED = {CEX: 0.135, VR: 0.116, CLV: 0.0735, STACK: 0.40, RESERVE: 0.2755}
LEGS = {  # signed notional per $100k of the book
    SHOCK: {"BTC": 20_000.0, "HYPE": -9_000.0, "LINK": 8_000.0},  # ticks as research, the fund holds none of it
    VR: {"SOL": -30_000.0, "BTC": 20_000.0, "ETH": -15_000.0, "AVAX": 12_000.0},
    CLV: {"HYPE": 9_000.0, "LINK": -8_000.0, "SOL": 6_000.0, "ETH": -6_000.0},
}


def _book(root: Path, name: str, apr: float, vol: float, seed: int, *, equity: float = 100_000.0, hour: int = 0) -> None:
    """A paper book after 30 days of hourly ticks that end at ``equity`` a few minutes before the fund's tick."""
    n = 30 * 24
    x = np.random.default_rng(seed).normal(size=n)
    returns = apr / 100 / 8760 + vol / 100 / np.sqrt(8760) * (x - x.mean()) / x.std()
    path = np.concatenate([[1.0], np.cumprod(1.0 + returns)])
    end = T0 + hour * HOUR_MS - 5 * MIN_MS
    folder = root / f"hl_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    ticks = pd.DataFrame({"tick_ms": [end - (n - i) * HOUR_MS for i in range(n + 1)], "equity_usd": path / path[-1] * equity})
    ticks.to_parquet(folder / "ticks.parquet", index=False)
    positions: dict[str, Any] = {coin: xs_leg(coin, usd, px=COINS[coin]) for coin, usd in LEGS.get(name, {}).items()}
    if name in (CEX, MICRO):
        positions = {"BTC": {"coin": "BTC", "hl_notional_usd": 30_000.0, "cex_notional_usd": 30_000.0, "hl_sign": -1, "margin_locked_usd": 12_000.0}}
    write_json_atomic(folder / "state.json", {
        "equity_usd": equity, "starting_capital_usd": 98_000.0, "last_tick_ms": end, "cum_costs_usd": 120.0, "positions": positions,
    })  # fmt: skip


def _daily_bars(symbols: tuple[str, ...], days: int) -> dict[str, list[dict[str, Any]]]:
    today = datetime.fromtimestamp(T0 / 1000, tz=timezone.utc).date()
    out = {}
    for symbol in symbols:
        moves = np.random.default_rng(sorted(COINS).index(symbol)).normal(size=days) * DAILY_VOL[symbol]
        closes = COINS[symbol] * np.cumprod(1.0 + moves)
        out[symbol] = [{"date": str(today - timedelta(days=days - i)), "close": float(close)} for i, close in enumerate(closes)]
    return out


class LiveFund(Fund):
    """The fund ticking on the files its job reads, instead of on sleeves handed to it."""

    def __init__(self, root: Path, weights: dict[str, float], monkeypatch: pytest.MonkeyPatch, **kw: Any) -> None:
        super().__init__(root, weights, **kw)
        self.monkeypatch, self.feeds = monkeypatch, PricedFeeds()
        refresh_coin_closes(root, COINS, _daily_bars, now_ms=T0)
        self.peg_bps, self.moves, self.equity = 2.0, dict.fromkeys(COINS, 0.0), {CEX: 100_000.0}

    def hour(self, hour: float) -> dict[str, Any]:
        now = T0 + int(hour * HOUR_MS)
        # Tracks that prove a whole weight (CEX x DEX), a part of one (the baskets) and none (Micro-Alpha).
        for i, (name, apr, vol) in enumerate(((CEX, 32.0, 3.0), (MICRO, 8.0, 4.0), (SHOCK, 28.0, 10.0), (VR, 60.0, 10.0), (CLV, 45.0, 9.0))):
            _book(self.root, name, apr, vol, 5 + i, equity=self.equity.get(name, 100_000.0))
        write_json_atomic(self.root / QUOTE_FILE, {"observed_ms": now - MIN_MS, "deviation_bps": self.peg_bps})
        write_json_atomic(self.root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now - 5 * MIN_MS})
        write_json_atomic(self.root / "hl_hyperevm_yield_stack/snapshot.json", self.feeds.scan(now - MIN_MS, self.monkeypatch))
        closes = {coin: [px * (1.0 + 0.02 * np.sin(i / 5.0 + k)) for i in range(75)] for k, (coin, px) in enumerate(COINS.items())}
        market = {
            "closes": closes, "mids": {coin: px * (1.0 + self.moves[coin]) for coin, px in COINS.items()},
            "funding": {"BTC": 8.0, "ETH": 6.0, "SOL": -4.0}, "btc_dvol": 48.0,
        }  # fmt: skip
        with FrozenEnv(now, {}):
            return run_autopilot_tick(
                data_root=self.root, cfg=live_fund_config(), risk_policy=self.policy, now_ms=now, market_snapshot=market, durable=False,
            )["state"]


def _steady(fund: LiveFund) -> dict[str, Any]:
    fund.hour(0)
    fund.moves |= {"BTC": 0.01, "SOL": 0.03, "HYPE": -0.02}
    return fund.hour(1)


def _rebalance(fund: LiveFund) -> dict[str, Any]:
    return fund.hour(0)


def _halted(fund: LiveFund) -> dict[str, Any]:
    fund.hour(0)
    fund.halt()
    fund.moves |= {"BTC": -0.02, "SOL": -0.05}
    return fund.hour(1)


def _loss(fund: LiveFund) -> dict[str, Any]:
    fund.hour(0)
    fund.equity[CEX] = 96_000.0
    return fund.hour(1)


def _broken_reserve(fund: LiveFund) -> dict[str, Any]:
    fund.peg_bps = 80.0
    return fund.hour(0)


def _depeg(fund: LiveFund) -> dict[str, Any]:
    broken = _crash(0.93, start_h=0.2)
    source = Market(broken, PAR, _cost(broken))
    fund.hour(0)
    source.read(fund.root, T0 + 30 * MIN_MS)
    source.read(fund.root, T0 + 30 * MIN_MS + SAMPLE_INTERVAL_MS)
    return fund.hour(0.75)


@dataclass(frozen=True)
class Scene:
    play: Callable[[LiveFund], dict[str, Any]]
    shows: Callable[[dict[str, Any], dict[str, Any]], bool]  # (state, risk telemetry)
    weights: dict[str, float]
    last_rebalance_h: float = 3.0


UNDERINVESTED = {CEX: 0.135, STACK: 0.40, RESERVE: 0.465}
SCENES: dict[str, Scene] = {
    "live_steady": Scene(_steady, lambda s, r: not r["rebalanced_this_tick"] and r["loss_budget"]["max_coin_risk"] == "SOL", SETTLED),
    "live_rebalance": Scene(_rebalance, lambda s, r: r["rebalanced_this_tick"] and r["tick_rebalance_cost_usd"] > 0.1, UNDERINVESTED, 20.0),
    "live_halted": Scene(_halted, lambda s, r: r["circuit_breaker_halted"], SETTLED),
    "live_loss": Scene(_loss, lambda s, r: r["loss_budget"]["mode"] == "freeze", SETTLED),
    "live_broken_reserve": Scene(
        _broken_reserve, lambda s, r: r["reserve_guard"]["reason"] == "peg_deviation" and s["sleeve_allocations_usd"][CASH] > 5_000.0,
        {**SETTLED, VR: 0.14, CLV: 0.10, RESERVE: 0.225},  # over the 20% XS cap: what is sold may not be lent
    ),  # fmt: skip
    "live_depeg": Scene(_depeg, lambda s, r: r["yield_stack_mix"]["reason"] == "forced_depeg(axis)", SETTLED),
}


def play(name: str, root: Path, monkeypatch: pytest.MonkeyPatch, policy: Any = None) -> str:
    """Run a scene and render every file the fund left; the same layout as the recorded scenarios."""
    scene = SCENES[name]
    fund = LiveFund(root, scene.weights, monkeypatch, last_rebalance_h=scene.last_rebalance_h, policy=policy or primary_policy(ROOT / "config"))
    state = scene.play(fund)
    risk = state["risk_telemetry"]
    if policy is None:
        assert scene.shows(state, risk), f"{name} no longer shows what it is there to pin"
    written = ("state.json", "ticks.parquet", "rebalances.parquet", "netting_snapshot.json")
    files = {k: v for k, v in snapshot_files(root).items() if k in {f"hl_autopilot/{name}" for name in written}}
    text = json.dumps({"files_after": files}, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    return text.replace(str(root), ROOT_TOKEN)
