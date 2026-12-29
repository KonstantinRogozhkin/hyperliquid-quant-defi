"""Regressions of the 2026-12-24 fund audit: Yield Stack quotes, allocator guards and the risk watch order."""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_hyperevm_yield_stack as ys
from hl_quant.autopilot import market_data, rebalance_decision, risk_budget, tick as tick_mod
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.evidence_allocation import sleeve_evidence
from hl_quant.autopilot.expected_returns import realized_track_apr_pct
from hl_quant.autopilot.portfolios.runner import read_tick_snapshot, write_tick_snapshot
from hl_quant.autopilot.portfolios.allocators import SleeveSelection
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs, primary_policy
from hl_quant.autopilot.portfolios.worker import watch_paper_risk_once
from hl_quant.autopilot.reserve_guard import QUOTE_FILE, ReserveGuard, reserve_guard
from hl_quant.autopilot.risk_budget import AllocationBudget, PaperRiskPolicy
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.tick_inputs import _resolve_tick_dvol
from hl_quant.common.io import write_json_atomic
from hl_quant.data.borrow_rates_public import evaluate_borrow_gate, fetch_defillama_borrow_rates, fetch_live_borrow_reserves
from hl_quant.data.lst_anchor import next_lst_anchor, previous_lst_anchor
from hl_quant.portfolio.pt_loop import build_limusd_loop_row_kwargs
from hl_quant.portfolio.sleeve_trades import book_sleeve_trades, recent_sleeve_trades, rotation_shift_pct, traded_within
from hl_quant.portfolio.tick_spacing import spaced_ticks
from hl_quant.portfolio.yield_stack_feed import MISSING_CONFIRM_SNAPSHOTS, carry_unquoted_lots
from hl_quant.portfolio.yield_stack_mix import (
    InstrumentQuote,
    PtMark,
    YieldStackMix,
    YieldStackSwitchPolicy,
    parse_instrument_quote,
    resolve_held_mix,
)
from hl_quant.scheduler import JobSpec, WorkerScheduler, build_job_specs

ROOT = Path(__file__).resolve().parents[1]
MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
T0 = 20_500 * DAY_MS + 8 * HOUR_MS
RESERVE, STACK = "tier0_lending_reserve", "hyperevm_yield_stack"
XS_BOOKS = ("xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper")
NAV = 250_000.0
# These tests are about the other rules of the live policy: every sleeve holds its whole weight, whatever its track proves,
# and all three baskets are allowed. Weight by evidence is tested in test_evidence_weight.py.
_LIVE: Any = primary_policy(ROOT / "config")
POLICY = replace(_LIVE, evidence_full_t=0.0, selection=SleeveSelection(allowed=(*_LIVE.selection.allowed, XS_BOOKS[0])))
# The live fund's flags that matter here (config/strategies/autopilot.yaml).
CFG = AutopilotConfig(
    min_rebalance_interval_hours=12, rebalance_deadband_pct=5, rebalance_l1_deadband_pct=10,
    max_rebalance_step_weight=0.12, max_yield_stack_weight=0.55, max_single_protocol_yield_stack_weight=0.2,
    min_tier0_reserve_weight=0.05, min_lookthrough_tier0_weight=0.05, max_tier0_reserve_weight=0.08,
    use_sleeve_maker_rebalance_costs=True, sweep_all_idle_cash=True, reserve_to_alpha_cooldown_hours=4,
    reserve_to_alpha_deadband_pct=3, enable_scoped_cap_remediation=True,
)


# --------------------------------------------------------------------------- one tick of the live policy


def _track(apr: float, vol: float, seed: int, days: int = 30) -> dict[str, Any]:
    n = days * 24
    x = np.random.default_rng(seed).normal(size=n)
    x = (x - x.mean()) / x.std()
    rets = [float(v) for v in apr / 100 / 8760 + vol / 100 / np.sqrt(8760) * x]
    return {"returns": rets, "returns_dt_hours": [1.0] * n, "full_returns": rets, "full_returns_dt_hours": [1.0] * n,
            "full_returns_end_ms": [float(T0 - (n - 1 - i) * HOUR_MS) for i in range(n)]}


def _sleeve(apr: float, vol: float, seed: int, **kw: Any) -> dict[str, Any]:
    return {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions_count": 5,
            "deployed_frac": 0.4, "leverage": 1.2, "days_tracked": 30, "elapsed_days": 30.0, "reserve_apr_pct": 6.0,
            "swept_share": 0.5, **_track(apr, vol, seed), **kw}


def _reserve() -> dict[str, Any]:
    return {"active": True, "apr_pct": 6.0, "yield_stack_healthy": True, "yield_stack_apr_pct": 14.0,
            "yield_stack_protocol_aprs": {"axis": 14.0, "tori": 13.0, "liminal": 12.0}}


class Fund:
    """The live policy ticking on hand-made sleeves in a scratch directory."""

    def __init__(self, root: Path, weights: dict[str, float], *, last_rebalance_h: float = 20.0) -> None:
        self.root = root
        self.policy = POLICY
        self.write_books()
        write_json_atomic(root / "hl_autopilot/state.json", {
            "starting_capital_usd": NAV, "gross_equity_usd": NAV, "net_equity_usd": NAV, "pre_perf_net_equity_usd": NAV,
            "hwm_net_share_price": 1.0, "last_tick_ms": T0 - HOUR_MS,
            "last_rebalance_ms": T0 - int(last_rebalance_h * HOUR_MS),
            "sleeve_allocations_usd": {k: NAV * w for k, w in weights.items()}, "actual_weights": weights,
            "target_weights": {}, "cta_state": {"weights": {}, "last_closes": {}},
            "last_sleeve_equities": {k: 100_000.0 for k in weights if k not in (RESERVE, STACK)},
        })

    def write_books(self, equity: float = 100_000.0, ts_ms: int = T0) -> None:
        for i, name in enumerate(XS_BOOKS):
            legs = {f"C{i}{j}": {"coin": f"C{i}{j}", "signed_notional_usd": (1 if j % 2 else -1) * equity * 0.01} for j in range(10)}
            write_json_atomic(self.root / f"hl_{name}/state.json", {"equity_usd": equity, "last_tick_ms": ts_ms - MIN_MS, "positions": legs})

    def tick(self, hour: float, sleeves: dict[str, dict[str, Any]]) -> dict[str, Any]:
        market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}, "btc_dvol": 50.0}
        return tick_mod.run_autopilot_tick(
            data_root=self.root, cfg=CFG, now_ms=T0 + int(hour * HOUR_MS), risk_policy=self.policy,
            market_snapshot=copy.deepcopy(market), sleeve_snapshot=sleeves, durable=False,
        )["state"]


@pytest.fixture
def healthy_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))


# --------------------------------------------------------------------------- Yield Stack: the scanner's feeds


def _pt(name: str, chain_id: int, implied: float, days: float, now_ms: int, liquidity: float = 8e6) -> dict[str, Any]:
    expiry = datetime.fromtimestamp((now_ms + days * DAY_MS) / 1000, tz=timezone.utc).isoformat()
    return {"name": name, "chainId": chain_id, "expiry": expiry, "details": {"impliedApy": implied, "liquidity": liquidity, "totalTvl": 3e7}}


class Feeds:
    """Mocked DefiLlama, Pendle and HyperCore answers behind the hourly Yield Stack scan."""

    def __init__(self) -> None:
        self.pendle: Callable[[int], httpx.Response] = lambda now: httpx.Response(200, json={"markets": self.pts(now)})
        self.lend_borrow = httpx.Response(200, json=self.LEND_BORROW)
        self.axis_implied = 0.13
        self.axis_liquidity = 8e6

    LEND_BORROW = [
        {"pool": "hl", "apyBaseBorrow": 9.9, "totalSupplyUsd": 2e7, "totalBorrowUsd": 1.2e7},
        {"pool": "fe", "apyBaseBorrow": 7.0, "totalSupplyUsd": 1.3e7, "totalBorrowUsd": 1.0e7},
        {"pool": "lim-debt", "apyBaseBorrow": 7.1, "totalSupplyUsd": 1.2e7, "totalBorrowUsd": 1.0e7},
    ]
    POOLS = [
        ("morpho-blue", "FEUSDCV2", 1.3e7, 5.9, "fe"), ("hyperlend-pooled", "USDC", 2e7, 8.8, "hl"),
        ("liminal-basis", "LIMUSD", 2e7, 9.0, "li"), ("morpho-blue", "LIMUSD", 1.2e7, 0.1, "lim-debt"),
        ("kinetiq-khype", "KHYPE", 5e8, 1.9, "kh"),
    ]

    def pts(self, now_ms: int) -> list[dict[str, Any]]:
        # Maturities are fixed dates, so the days left shrink as the clock moves.
        left = lambda days: days - (now_ms - T0) / DAY_MS  # noqa: E731
        return [
            _pt("sUSDx", 1, self.axis_implied, left(90.0), now_ms, self.axis_liquidity),
            _pt("strUSD", 143, 0.116, left(60.0), now_ms), _pt("sUSDai", 42161, 0.106, left(50.0), now_ms),
        ]

    def scan(self, now_ms: int, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        def handler(req: httpx.Request) -> httpx.Response:
            url = str(req.url)
            if "pendle.finance/core/v1/markets/all" in url:
                return self.pendle(now_ms)
            if "lendBorrow" in url:
                return self.lend_borrow
            if "yields.llama.fi/pools" in url:
                rows = [{"project": p, "symbol": s, "chain": "Hyperliquid L1", "tvlUsd": tvl, "apy": apy, "pool": pid}
                        for p, s, tvl, apy, pid in self.POOLS]
                return httpx.Response(200, json={"data": rows})
            if url.endswith("/info"):
                perps = json.loads(req.content)["type"] == "metaAndAssetCtxs"
                hype = [{"universe": [{"name": "HYPE"}]}, [{"funding": "0.00000342", "markPx": "30"}]]
                return httpx.Response(200, json=hype if perps else [{"universe": [], "tokens": []}, []])
            return httpx.Response(500, json={})

        with monkeypatch.context() as patch, httpx.Client(transport=httpx.MockTransport(handler)) as client:
            patch.setattr(ys.time, "time", lambda: now_ms / 1000)
            return ys.run_hyperevm_yield_stack_scan(client).to_dict()


W_STACK = {"cex_dex_paper": 0.06, "micro_alpha_paper": 0.29, **dict.fromkeys(XS_BOOKS, 0.0633), STACK: 0.40, RESERVE: 0.0601}


def _stack_tick(fund: Fund, feeds: Feeds, hour: float, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    snap = feeds.scan(T0 + int(hour * HOUR_MS) - MIN_MS, monkeypatch)
    write_json_atomic(fund.root / "hl_hyperevm_yield_stack/snapshot.json", snap)
    sleeves = {"cex_dex_paper": _sleeve(3, 8, 1, apr_pct=3.0), "micro_alpha_paper": _sleeve(35, 8, 2)}
    sleeves |= {name: _sleeve(7, 8, 5 + i) for i, name in enumerate(XS_BOOKS)}
    sleeves[RESERVE] = collect_desk_sleeve_metrics(fund.root)[RESERVE]
    return fund.tick(hour, sleeves)


@pytest.mark.parametrize(
    "outage",
    [
        lambda _now: httpx.Response(500, json={}),
        lambda _now: httpx.Response(200, json={"markets": []}),
        lambda _now: httpx.Response(200, text="<html>"),
    ],
    ids=["http 500", "empty list", "not json"],
)
def test_pendle_outage_sells_no_pt_and_keeps_the_stack_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy_reserve: None, outage: Callable[[int], httpx.Response]
) -> None:
    fund, feeds = Fund(tmp_path, W_STACK), Feeds()
    _stack_tick(fund, feeds, 0, monkeypatch)
    before = _stack_tick(fund, feeds, 1, monkeypatch)
    assert {"axis", "tori", "usdai"} <= set(before["yield_stack_held_mix"])
    live, feeds.pendle = feeds.pendle, outage
    for hour in range(2, 8):  # longer than the missing-issuer grace: an outage never counts as missing
        st = _stack_tick(fund, feeds, hour, monkeypatch)
        mix = st["risk_telemetry"]["yield_stack_mix"]
        assert mix["reason"] == "held_unquoted(axis,tori,usdai)" and mix["switch_cost_usd"] == 0.0
        assert mix["period_return_pct"] > 0.0  # a PT keeps accruing the yield it was last marked at
        assert st["yield_stack_held_mix"] == pytest.approx(before["yield_stack_held_mix"], abs=1e-3)
        assert st["target_weights"][STACK] == pytest.approx(before["target_weights"][STACK], abs=1e-3)
    feeds.pendle = live
    after = _stack_tick(fund, feeds, 8, monkeypatch)
    assert after["risk_telemetry"]["yield_stack_mix"]["reason"] == "held"
    assert after["cum_yield_stack_switch_cost_usd"] == 0.0
    assert {p: lot["instrument"] for p, lot in after["yield_stack_held_lots"].items()} == {
        p: lot["instrument"] for p, lot in before["yield_stack_held_lots"].items()
    }


def test_issuer_missing_from_a_live_feed_is_sold_after_three_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy_reserve: None
) -> None:
    fund, feeds = Fund(tmp_path, W_STACK), Feeds()
    _stack_tick(fund, feeds, 0, monkeypatch)
    all_pts = feeds.pts
    feeds.pts = lambda now: [m for m in all_pts(now) if m["name"] != "sUSDai"]  # type: ignore[method-assign]
    reasons = [_stack_tick(fund, feeds, h, monkeypatch)["risk_telemetry"]["yield_stack_mix"]["reason"] for h in (1, 2, 3)]
    assert reasons == ["held_unquoted(usdai)", "held_unquoted(usdai)", "forced_missing(usdai)"]


def _lot(instrument: str, apr: float, days: float | None, **kw: Any) -> dict[str, Any]:
    return {"instrument": instrument, "fixed": days is not None, "chain": "Ethereum", "entry_apr_pct": apr, "mark_apr_pct": apr,
            "maturity_ms": None if days is None else int(T0 + days * DAY_MS), **kw}


def test_missing_snapshots_are_counted_once_each_and_reset_by_a_quote() -> None:
    lots = {"liminal": _lot("Liminal", 10.0, None)}
    held = {"liminal": 1.0}

    def step(quotes_ms: int, aprs: dict[str, float]) -> set[str]:
        nonlocal lots
        carried, lots = carry_unquoted_lots(held, lots, aprs, pt_feed_ok=True, quotes_ms=quotes_ms, now_ms=T0)
        return set(carried)

    # Out-of-cycle ticks read the same snapshot again: one observation, not several.
    assert [step(1, {"axis": 12.0}) for _ in range(5)] == [{"liminal"}] * 5
    assert step(2, {"axis": 12.0}) == {"liminal"}
    assert step(3, {"liminal": 10.0}) == set() and "missing_snapshots" not in lots["liminal"]
    assert [step(q, {"axis": 12.0}) for q in (4, 5, 6)] == [{"liminal"}, {"liminal"}, set()]
    # Snapshots from before the feed flag carry no time either: every tick is an observation.
    lots = {"liminal": _lot("Liminal", 10.0, None)}
    assert [step(0, {}) for _ in range(MISSING_CONFIRM_SNAPSHOTS)] == [{"liminal"}, {"liminal"}, set()]


@pytest.mark.parametrize("drop,implied_floor", [(0.10, 0.5), (0.20, 1.5), (0.55, 20.0)], ids=["-10%", "-20%", "-55%"])
def test_deep_pt_depeg_reaches_the_nav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy_reserve: None, drop: float, implied_floor: float
) -> None:
    fund, feeds = Fund(tmp_path, W_STACK, last_rebalance_h=2.0), Feeds()
    _stack_tick(fund, feeds, 0, monkeypatch)
    before = _stack_tick(fund, feeds, 1, monkeypatch)
    held_usd = before["sleeve_allocations_usd"][STACK] * before["yield_stack_held_mix"]["axis"]
    years = (90.0 - 2 / 24) / 365.0
    feeds.axis_implied = (1.13 ** (-years) * (1.0 - drop)) ** (-1.0 / years) - 1.0
    assert feeds.axis_implied > max(0.45, implied_floor)
    after = _stack_tick(fund, feeds, 2, monkeypatch)
    if held_usd * drop > 0.04 * NAV - 100.0:  # a jump past the NAV guard is booked once the next tick confirms it
        assert after["risk_telemetry"]["nav_guard_triggered"] is True
        after = _stack_tick(fund, feeds, 3, monkeypatch)
    assert before["gross_equity_usd"] - after["gross_equity_usd"] == pytest.approx(held_usd * drop, rel=0.05)
    # Held at its price, neither sold at the old one nor counted as a 70%+ yield to earn.
    mix = after["risk_telemetry"]["yield_stack_mix"]
    assert "missing" not in mix["reason"] and "axis" in mix["held_fractions"] and "axis" not in mix["target_fractions"]
    assert mix["held_apr_pct"] < 13.0


def test_drained_pt_pool_still_prices_the_held_lot_but_is_not_bought() -> None:
    raw = [_pt("sUSDx", 1, 0.30, 90.0, T0, liquidity=1.5e6), _pt("sUSDx", 1, 0.10, 160.0, T0, liquidity=9e6), _pt("USR", 1, 0.2, 90.0, T0)]
    (bought,) = ys.parse_pendle_v2_pt_markets(raw, now_ms=T0)
    assert bought["days_to_maturity"] == 160.0
    assert [m["net_apr_pct"] for m in ys.parse_pendle_v2_pt_marks(raw, now_ms=T0)] == pytest.approx([29.6, 9.6])
    # The lot is matched to its own series, not to the other one with the same name.
    name = "Pendle PT-sUSDx (Ethereum)"
    marks = [PtMark(name, 29.6, T0 + 90 * DAY_MS), PtMark(name, 9.6, T0 + 160 * DAY_MS)]
    mix = _mix({"axis": 1.0}, {"axis": _lot(name, 12.6, 90.4)}, {"axis": 9.6}, [InstrumentQuote(name, "axis", 9.6, True, "Ethereum", 160.0)], marks=marks)
    assert mix.lots["axis"]["mark_apr_pct"] == 29.6
    assert mix.period_return < -0.03


def test_implied_yield_above_500_percent_is_not_read_as_a_small_one() -> None:
    raw = [_pt("sUSDx", 1, 15.64, 90.0, T0)]  # -50%: 1 564% a year, not 15.64%
    assert ys.parse_pendle_v2_pt_markets(raw, now_ms=T0) == []
    assert ys.parse_pendle_v2_pt_marks(raw, now_ms=T0)[0]["net_apr_pct"] == pytest.approx(1563.6)


def _inputs(root: Path) -> dict[str, Any]:
    return json.loads((root / "hl_hyperevm_yield_stack/snapshot.json").read_text(encoding="utf-8"))["inputs"]


def _mix(
    held: dict[str, float], lots: dict[str, dict[str, Any]], aprs: dict[str, float], quotes: list[InstrumentQuote], **kw: Any
) -> YieldStackMix:
    return resolve_held_mix(**{
        "target_fractions": dict(held), "target_apr_pct": max(aprs.values()), "protocol_aprs": aprs, "tier0_apr_pct": 5.9,
        "protocol_cap": lambda _p: 1.0, "alloc_weight": 0.4, "alloc_usd": 100_000.0, "held_fractions": held,
        "policy": YieldStackSwitchPolicy(), "quotes": {q.instrument_id: q for q in quotes}, "held_lots": lots,
        "now_ms": T0, "prev_ms": T0 - HOUR_MS, "accrual_hours": 1.0, **kw,
    })


@pytest.mark.parametrize(
    "answer",
    [httpx.Response(500, json={}), httpx.Response(200, json=[]), httpx.Response(200, json=[{"pool": "hl", "apyBaseBorrow": 9.9}])],
    ids=["feed down", "pool not listed", "no totals"],
)
def test_unknown_utilization_closes_the_lending_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: httpx.Response
) -> None:
    feeds = Feeds()

    def tier0_apr() -> float:
        snap = feeds.scan(T0, monkeypatch)
        write_json_atomic(tmp_path / "hl_hyperevm_yield_stack/snapshot.json", snap)
        return collect_desk_sleeve_metrics(tmp_path)[RESERVE]["apr_pct"]

    assert tier0_apr() == 8.8  # HyperLend USDC at a known 60% utilization
    assert _inputs(tmp_path)["khype_borrow_pool_unavailable"] is False
    feeds.lend_borrow = answer
    assert tier0_apr() == 5.9
    inputs = _inputs(tmp_path)
    assert inputs["hyperlend_usdc_utilization_pct"] is None and inputs["hyperlend_usdc_utilization_gated"] is True
    assert inputs["khype_borrow_pool_unavailable"] is True


# --------------------------------------------------------------------------- Yield Stack: floating instruments


def _limusd(supply: float, borrow: float, **kw: Any) -> list[InstrumentQuote]:
    loop = build_limusd_loop_row_kwargs(liminal_limusd_apy_pct=supply, limusd_borrow_apr_pct=borrow, hlp_apr_pct=0.0, **kw)
    plain = {"name": "Liminal Basis (LIMUSD, Unlevered)", "rate_type": "Floating", "net_deposit_apr_pct": supply, "chain": "HyperEVM"}
    return [parse_instrument_quote(r, "liminal") for r in (plain, loop) if r]


def test_held_limusd_loop_is_marked_at_its_real_carry_and_left_when_the_loan_gets_dear() -> None:
    name = "Liminal Basis (LIMUSD) Loop 2x (HyperEVM)"
    lots = {"liminal": {**_lot(name, 14.65, None), "chain": "HyperEVM"}}
    held = {"liminal": 1.0}
    # Spread under 2 points closes the loop to new money, but it still beats the plain vault by over a point.
    mix = _mix(held, lots, {"liminal": 10.0}, _limusd(10.0, 8.5))
    assert mix.reason == "held" and mix.lots["liminal"]["mark_apr_pct"] == pytest.approx(2 * 10.0 - 8.5 - 0.35)
    # At 20% the loop loses money: it earned exactly that over the hour, and is replaced by the plain vault.
    mix = _mix(held, lots, {"liminal": 10.0}, _limusd(10.0, 20.0))
    assert mix.period_return == pytest.approx((1 - 0.35 / 100) ** (1 / 8760) - 1)
    assert mix.reason == "forced_blocked_loop(liminal)"
    assert mix.lots["liminal"]["instrument"] == "Liminal Basis (LIMUSD, Unlevered)"
    assert mix.switch_cost_usd == pytest.approx(100_000.0 * 2 * 5.0 / 1e4, rel=1e-3)
    # A loan pool above its utilization limit blocks new loops even at a good rate.
    assert [q.tradable for q in _limusd(10.0, 5.0)] == [True, True]
    assert [q.tradable for q in _limusd(10.0, 5.0, borrow_pool_unavailable=True)] == [True, False]


def test_dated_row_names_keep_one_identity_so_the_mark_can_recover() -> None:
    held, lots = {"kinetiq": 1.0}, {"kinetiq": _lot("kHYPE + Short HYPE + Boros Fix (28d)", 9.0, None)}
    for days, apr in ((27, 8.0), (26, 9.5)):
        row = {"name": f"kHYPE + Short HYPE + Boros Fix ({days}d)", "rate_type": "Fixed (Boros)", "net_deposit_apr_pct": apr}
        quote = parse_instrument_quote(row, "kinetiq")
        assert quote.instrument_id == "kHYPE + Short HYPE + Boros Fix" and quote.days_to_maturity is None and not quote.fixed
        mix = _mix(held, lots, {"kinetiq": apr}, [quote])
        lots = mix.lots
        assert lots["kinetiq"]["mark_apr_pct"] == apr
    hedged = parse_instrument_quote({"name": "Pendle PT-kHYPE (45d) + Short HYPE Perp", "rate_type": "Fixed (Pendle PT)"}, "kinetiq")
    assert hedged.instrument_id == "Pendle PT-kHYPE + Short HYPE Perp"


# --------------------------------------------------------------------------- rebalance: risk cuts and the step limit


W_NORMAL = {"cex_dex_paper": 0.30, "micro_alpha_paper": 0.12, **dict.fromkeys(XS_BOOKS, 0.0433), STACK: 0.40, RESERVE: 0.0501}


def _normal_sleeves(equity: float) -> dict[str, dict[str, Any]]:
    out = {RESERVE: _reserve(), "cex_dex_paper": _sleeve(14, 4, 1, apr_pct=14.0), "micro_alpha_paper": _sleeve(8, 4, 2)}
    return out | {name: _sleeve(30, 10, 5 + i, equity_usd=equity) for i, name in enumerate(XS_BOOKS)}


def _xs(state: dict[str, Any]) -> float:
    return sum(state["actual_weights"].get(k, 0.0) for k in XS_BOOKS)


def test_sleeves_cut_by_the_loss_limit_are_not_bought_back_for_six_hours(tmp_path: Path, healthy_reserve: None) -> None:
    fund = Fund(tmp_path, W_NORMAL)
    t = 14.0  # 22:00 UTC; the last planned rebalance is long past, so the portfolio cooldown is no obstacle
    assert _xs(fund.tick(t, _normal_sleeves(100_000.0))) > 0.12
    fund.write_books(92_000.0, T0 + int((t + 1) * HOUR_MS))
    cut = fund.tick(t + 1, _normal_sleeves(92_000.0))
    assert cut["risk_telemetry"]["loss_budget"]["mode"] == "defensive" and _xs(cut) == 0.0
    assert cut["risk_telemetry"]["rebalance_reason"] == "paper_risk_budget"
    # The new UTC day resets the mode. The plan wants the baskets back at once.
    for hour in range(2, 7):
        st = fund.tick(t + hour, _normal_sleeves(92_000.0))
        assert st["risk_telemetry"]["loss_budget"]["mode"] == "normal" and sum(st["target_weights"][k] for k in XS_BOOKS) > 0.05
        assert _xs(st) == 0.0 and st["risk_telemetry"]["rebalanced_this_tick"] is False, hour
    back = fund.tick(t + 7.05, _normal_sleeves(92_000.0))
    assert back["risk_telemetry"]["rebalanced_this_tick"] is True and _xs(back) > 0.05


def test_a_small_risk_cut_neither_forgets_a_paid_stack_purchase_nor_freezes_the_plan() -> None:
    bought = book_sleeve_trades({}, {STACK: 0.10, RESERVE: -0.10}, ts_ms=T0, trim=False)
    cut_ms = T0 + HOUR_MS
    both = book_sleeve_trades(bought, {XS_BOOKS[0]: -0.007, STACK: 0.0, RESERVE: 0.007}, ts_ms=cut_ms, trim=True)
    assert both[STACK] == {"buy": T0} and both[XS_BOOKS[0]] == {"trim": cut_ms}
    # The freed cash is not a purchase of Tier-0: spending it within 6 hours undoes nothing.
    assert both[RESERVE] == {"sell": T0}
    assert traded_within(both[STACK], "buy", T0 + 23 * HOUR_MS, 24.0) and not traded_within(both[STACK], "buy", T0 + 24 * HOUR_MS, 24.0)
    # A checkpoint from before the per-sleeve times has the last deltas and the planned rebalance's clock.
    legacy = {"last_rebalance_deltas": {STACK: 0.40, XS_BOOKS[0]: -0.001}}
    assert recent_sleeve_trades(legacy, last_rebal_ms=T0) == {STACK: {"buy": T0}}


def test_step_limit_cuts_the_purchases_instead_of_draining_the_reserve(tmp_path: Path, healthy_reserve: None) -> None:
    fund = Fund(tmp_path, {"cex_dex_paper": 0.30, "micro_alpha_paper": 0.19, **dict.fromkeys(XS_BOOKS, 0.02), STACK: 0.40, RESERVE: 0.05})
    sleeves = {
        RESERVE: _reserve(),
        "cex_dex_paper": _sleeve(3, 8, 1, apr_pct=3.0),
        "micro_alpha_paper": _sleeve(35, 8, 2, closed_trades_count=100, sharpe_ex_outliers=1.5),
    }
    sleeves |= {name: _sleeve(7, 8, 5 + i) for i, name in enumerate(XS_BOOKS)}
    st = fund.tick(0, sleeves)
    w, target = st["actual_weights"], st["target_weights"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True and target["cex_dex_paper"] < 0.18
    assert w["cex_dex_paper"] == pytest.approx(0.18, abs=2e-3)  # 30% less one 12-point step
    assert w[RESERVE] >= 0.0495 and w[STACK] >= 0.3995
    grown = {k: (w[k] - was) / (target[k] - was) for k, was in (("micro_alpha_paper", 0.19), *((b, 0.02) for b in XS_BOOKS))}
    assert 0.2 < min(grown.values()) and max(grown.values()) < 0.8  # every purchase gives up the same share
    assert max(grown.values()) - min(grown.values()) < 0.03
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-3)


def test_regime_shift_is_measured_from_the_last_rebalance_like_the_journal() -> None:
    state = {"last_target_weights": {"a": 0.30, "b": 0.25, RESERVE: 0.45}, "last_post_rebal_weights": {"a": 0.30, "b": 0.25, RESERVE: 0.45}}
    before, after = {"a": 0.30, "b": 0.26, RESERVE: 0.44}, {"a": 0.20, "b": 0.35, RESERVE: 0.45}
    # The target has already settled at its new value, so the change over the last tick is zero.
    assert rotation_shift_pct(state, before, after, target_jump_pct=0.0, nav_drift_pct=0.0) == (10.0, 1.0)
    assert rotation_shift_pct({}, before, after, target_jump_pct=0.4, nav_drift_pct=None) == (0.4, None)


def test_guard_sees_a_target_shift_that_happened_during_the_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy_reserve: None
) -> None:
    seen: list[str] = []
    gate = rebalance_decision.evaluate_non_protective_regime_shift_gate

    def spy(**kw: Any) -> Any:
        seen.append(kw["trigger_reason"])
        return gate(**kw)

    monkeypatch.setattr(rebalance_decision, "evaluate_non_protective_regime_shift_gate", spy)
    fund = Fund(tmp_path, {"cex_dex_paper": 0.30, "micro_alpha_paper": 0.25, STACK: 0.40, RESERVE: 0.05}, last_rebalance_h=0.0)

    def sleeves(cex: float, micro: float) -> dict[str, dict[str, Any]]:
        return {
            RESERVE: _reserve(),
            "cex_dex_paper": _sleeve(cex, 8, 1, apr_pct=cex),
            "micro_alpha_paper": _sleeve(micro, 8, 2, closed_trades_count=100, sharpe_ex_outliers=1.5),
        }

    for hour in range(3):
        fund.tick(hour, sleeves(40.0, 2.0))
    for hour in range(3, 13):  # the target moves while the 12h cooldown runs and is flat when it ends
        st = fund.tick(hour, sleeves(2.0, 40.0))
    assert seen and set(seen) == {"regime_shift"}
    assert st["last_regime_shift_ms"] > 0


# --------------------------------------------------------------------------- tick inputs and guards


def _write_track(root: Path, folder: str, ts: list[int], equity: list[float], **state: Any) -> None:
    (root / folder).mkdir(parents=True)
    pd.DataFrame({"tick_ms": ts, "ts_ms": ts, "equity_usd": equity, "config_hash": "x"}).to_parquet(root / folder / "ticks.parquet")
    write_json_atomic(root / folder / "state.json", {
        "equity_usd": equity[-1], "starting_capital_usd": equity[0], "last_tick_ms": ts[-1], "config_hash": "x", "positions": {}, **state,
    })


@pytest.mark.parametrize(
    "sleeve,minutes",
    [("micro_alpha_paper", (1, 5, 15, 56.5)), ("cex_dex_paper", (12, 19, 42, 49)), ("xs_clv_pressure_paper", (33,))],
)
def test_ticks_minutes_apart_do_not_stretch_the_track(tmp_path: Path, sleeve: str, minutes: tuple[float, ...]) -> None:
    ts = sorted(int(T0 + h * HOUR_MS + m * MIN_MS) for h in range(20 * 24) for m in minutes)
    hours = np.diff(ts, prepend=ts[0]) / HOUR_MS
    equity = [float(v) for v in 100_000.0 * np.cumprod(1.0 + 0.06 / 8760 * hours)]
    _write_track(tmp_path, f"hl_{sleeve}", ts, equity)
    info = collect_desk_sleeve_metrics(tmp_path)[sleeve]
    real_h = (ts[-1] - ts[0]) / HOUR_MS
    assert sum(info["full_returns_dt_hours"]) == pytest.approx(real_h)
    assert np.prod(1.0 + np.asarray(info["full_returns"])) == pytest.approx(equity[-1] / equity[0])
    assert info["full_returns_end_ms"][-1] == ts[-1]
    track = realized_track_apr_pct(info)
    assert track is not None and track == pytest.approx((6.01, real_h / 24), abs=0.02)
    # 6.0% against 5.9%: at most inconclusive. The stretched clock called both books losing.
    assert sleeve_evidence(info, tier0_apr_pct=5.9)["excess_apr_pct"] == pytest.approx(0.1, abs=0.02)


def test_spaced_ticks_keep_both_ends() -> None:
    at = lambda *m: np.asarray(m, dtype=float) * MIN_MS  # noqa: E731
    assert spaced_ticks(at(0, 60, 120)) == [0, 1, 2]
    assert spaced_ticks(at(0, 5, 10, 15, 20, 25)) == [0, 2, 5]  # the last tick replaces the one it is too close to
    assert spaced_ticks(at(0, 2, 4)) == [0, 2]


def test_recovered_shadow_sleeve_is_not_capped_by_its_worst_drawdown(tmp_path: Path) -> None:
    equity = [float(v) for v in np.concatenate([np.linspace(50_000, 43_400, 200), np.linspace(43_400, 55_000, 400)])]
    ts = [T0 + i * HOUR_MS for i in range(600)]
    _write_track(tmp_path, "hl_crowding_fade_paper", ts, equity, max_drawdown_pct=13.2)
    _write_track(tmp_path, "hl_hlp_flow_liq_paper", ts[:300], equity[:300], max_drawdown_pct=13.2)
    metrics = collect_desk_sleeve_metrics(tmp_path)
    assert metrics["crowding_fade_paper"]["trailing_dd_pct"] == 0.0
    assert metrics["hlp_flow_liq_paper"]["trailing_dd_pct"] == pytest.approx((1 - equity[299] / 50_000) * 100, abs=0.01)


def test_unreadable_ledger_of_a_funded_sleeve_stops_the_tick(tmp_path: Path, healthy_reserve: None) -> None:
    fund = Fund(tmp_path, {**W_NORMAL, "cex_dex_paper": 0.10, "micro_alpha_paper": 0.32}, last_rebalance_h=2.0)
    ledger = tmp_path / "hl_cex_dex_paper/state.json"
    write_json_atomic(ledger, {"equity_usd": 100_000.0})
    assert fund.tick(0, _normal_sleeves(100_000.0))["actual_weights"]["cex_dex_paper"] > 0.09
    before = (tmp_path / "hl_autopilot/state.json").read_bytes()
    unread = {k: v for k, v in _normal_sleeves(100_000.0).items() if k != "cex_dex_paper"}  # what read_json_safe leaves
    ledger.write_text('{"equity_usd": 1000', encoding="utf-8")
    with pytest.raises(ValueError):
        fund.tick(1, dict(unread))
    write_json_atomic(ledger, {"equity_usd": 100_000.0})  # readable again a moment later: still not an empty sleeve
    with pytest.raises(ValueError, match="cex_dex_paper"):
        fund.tick(1, dict(unread))
    assert (tmp_path / "hl_autopilot/state.json").read_bytes() == before
    st = fund.tick(1, _normal_sleeves(100_000.0))
    assert st["actual_weights"]["cex_dex_paper"] > 0.09 and st["cum_rebalance_cost_usd"] == 0.0


def test_nav_jump_is_confirmed_by_an_hourly_tick_that_starts_a_second_early(tmp_path: Path, healthy_reserve: None) -> None:
    fund = Fund(tmp_path, {"cex_dex_paper": 0.30, "micro_alpha_paper": 0.25, STACK: 0.40, RESERVE: 0.05}, last_rebalance_h=2.0)

    def sleeves(equity: float) -> dict[str, dict[str, Any]]:
        return {RESERVE: _reserve(), "cex_dex_paper": _sleeve(14, 4, 1, apr_pct=14.0, equity_usd=equity), "micro_alpha_paper": _sleeve(8, 4, 2)}

    slot = 40 / 60  # the :40 slot
    fund.tick(slot, sleeves(100_000.0))
    assert fund.tick(1 + slot, sleeves(80_000.0))["risk_telemetry"]["nav_guard_triggered"] is True
    st = fund.tick(2 + slot - 1 / 3600, sleeves(80_000.0))
    assert st["risk_telemetry"]["nav_guard_triggered"] is False
    assert st["gross_equity_usd"] == pytest.approx(NAV * 0.94, rel=1e-3)


def _reserve_inputs(root: Path, now_ms: int, deviation: float = 2.0) -> None:
    write_json_atomic(root / QUOTE_FILE, {"observed_ms": now_ms, "deviation_bps": deviation})
    write_json_atomic(root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now_ms})
    write_json_atomic(root / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": now_ms}})


def test_late_portfolio_run_uses_the_reserve_verdict_of_the_fund_tick(tmp_path: Path) -> None:
    market: dict[str, Any] = {}

    def prices(req: httpx.Request) -> httpx.Response:
        kind = json.loads(req.content)["type"]
        candles = [{"t": T0 - d * DAY_MS, "T": T0 - (d - 1) * DAY_MS - 1, "c": "100", "o": "100", "h": "100", "l": "100", "v": "1"} for d in range(80, 0, -1)]
        return httpx.Response(200, json={"candleSnapshot": candles, "allMids": {"BTC": "100"}}.get(kind, []))

    cfg = replace(CFG, cta_universe=("BTC",), enable_cta_hip3_equities=False, enable_cta_regime_gate=False)
    _reserve_inputs(tmp_path, T0)
    policy = primary_policy(ROOT / "config")
    with httpx.Client(transport=httpx.MockTransport(prices)) as client:
        run_autopilot_tick(client, data_root=tmp_path, cfg=cfg, now_ms=T0, risk_policy=policy, market_snapshot=market, sleeve_snapshot={RESERVE: _reserve()})
    assert market["closes"]["BTC"] and market["reserve_guard"]["as_of_ms"] == T0 and market["reserve_guard"]["blocked"] is False
    write_tick_snapshot(tmp_path, ts_ms=T0, market=market, cfg=cfg)
    # 15 minutes on, the sampler has dropped the quotes of :40 and the scans are newer than the snapshot.
    _reserve_inputs(tmp_path, T0 + 15 * MIN_MS)
    assert reserve_guard(tmp_path, T0).reason == "peg_unavailable"
    snapshot = read_tick_snapshot(tmp_path, now_ms=T0 + 15 * MIN_MS)
    assert snapshot is not None
    st = run_autopilot_tick(
        data_root=tmp_path, state_dir=tmp_path / "arm", cfg=cfg, now_ms=T0, risk_policy=policy, market_snapshot=snapshot[1],
        sleeve_snapshot={RESERVE: _reserve()},
    )["state"]
    assert st["risk_telemetry"]["reserve_guard"]["reason"] == "ok"
    # A verdict of another moment is not reused.
    assert ReserveGuard.from_snapshot(snapshot[1], T0 + HOUR_MS) is None


def test_reserve_guard_reads_only_signals_that_exist(tmp_path: Path) -> None:
    _reserve_inputs(tmp_path, T0)
    assert reserve_guard(tmp_path, T0).reason == "ok"
    write_json_atomic(tmp_path / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": T0, "chain": {"usdt0_peg_discount_bps": -80.0}})
    assert reserve_guard(tmp_path, T0).reason == "protocol_alert"
    # Every flag the guard reads is written by some scan (``ltv_breach`` and ``evm_healthy`` never were).
    source = (ROOT / "src/hl_quant/autopilot/reserve_guard.py").read_text(encoding="utf-8")
    assert not {"ltv_breach", "evm_healthy", "peg_healthy"} & set(re.findall(r'\.get\("(\w+)"', source))


def test_local_dvol_from_a_stopped_writer_is_not_used(tmp_path: Path) -> None:
    def write(age_h: float) -> None:
        write_json_atomic(tmp_path / "hl_mm_paper_queue/summary.json", {"btc_dvol": 70, "observed_at_ms": T0 - int(age_h * HOUR_MS)})

    write(1.0)
    assert _resolve_tick_dvol(tmp_path, client=None, now_ms=T0) == 70
    write(30.0)
    assert _resolve_tick_dvol(tmp_path, client=None, now_ms=T0) is None
    write_json_atomic(tmp_path / "hl_xs_session_vol_paper/state.json", {"last_btc_dvol": 65, "last_tick_ms": T0 - HOUR_MS})
    assert _resolve_tick_dvol(tmp_path, client=None, now_ms=T0) == 65


def test_overlay_noise_inside_the_tolerance_is_left_to_the_hourly_tick() -> None:
    policy = PaperRiskPolicy(xs_cap=0.55, coin_cap=0.035, net_delta_cap=0.03, override_config_caps=True)
    held, overlay = {"xs_funding_shock_paper": 0.16, RESERVE: 0.84}, {"xs_funding_shock_paper": 0.12}

    def scales(leg: float) -> tuple[bool, bool]:
        budget = AllocationBudget(policy, {"xs_funding_shock_paper": {"ONDO": -leg, "BTC": leg}}, "normal", 1)
        return budget.overlay_scale(held, overlay) < 1.0, budget.overlay_scale(held, overlay, tolerance=0.02) < 1.0

    at_cap = 0.035 / 0.28
    assert scales(at_cap * 0.99) == (False, False)
    assert scales(at_cap * 1.01) == (True, False)  # the tick still trims it
    assert scales(at_cap * 1.05) == (True, True)


# --------------------------------------------------------------------------- the risk watch


def _worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: Callable[[list[str]], int], urgent: set[str]) -> tuple[WorkerScheduler, JobSpec]:
    specs = {j.name: j for j in build_job_specs()}
    allocator = replace(specs["autopilot_allocator"], retries=0)
    worker = WorkerScheduler(
        data_dir=tmp_path, jobs=[allocator, specs["fund_portfolios"]], telegram_enabled=False, dependency_wait_s={},
        runner=lambda cmd, _env, _timeout: runner(cmd),
    )
    virtual = [s for s in load_portfolio_specs(ROOT / "config") if not s.is_primary][:4]
    monkeypatch.setattr(worker, "_virtual_portfolio_specs", lambda: virtual)
    monkeypatch.setattr(market_data, "fetch_mid_prices", lambda *_a, **_k: {})
    monkeypatch.setattr(risk_budget, "check_paper_book", lambda *_a, portfolio_id="autopilot", **_k: portfolio_id in urgent or "all" in urgent)
    return worker, allocator


def _wait(pred: Callable[[], bool], timeout: float = 20.0) -> bool:
    end = time.monotonic() + timeout
    while not pred() and time.monotonic() < end:
        time.sleep(0.01)
    return pred()


def test_urgent_live_fund_ticks_before_every_virtual_portfolio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def runner(cmd: list[str]) -> int:
        calls.append("fund" if "run_hl_autopilot_tick.py" in cmd[1] else " ".join(cmd[-3:]) if "--only" in cmd else "all portfolios")
        return 0

    worker, allocator = _worker(tmp_path, monkeypatch, runner, {"all"})
    watch_paper_risk_once(worker, allocator, None)
    # The fund first, then one chained run of every portfolio on its snapshot; no queue of single live ticks.
    assert _wait(lambda: len(calls) >= 2)
    assert calls == ["fund", "all portfolios"]


def test_queue_of_urgent_portfolios_does_not_hold_up_the_live_fund(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    release = threading.Event()

    def runner(cmd: list[str]) -> int:
        fund = "run_hl_autopilot_tick.py" in cmd[1]
        calls.append("fund" if fund else "one" if "--only" in cmd else "all portfolios")
        if calls[-1] == "one":
            release.wait(20.0)
        return 0

    urgent = {s.id for s in load_portfolio_specs(ROOT / "config") if not s.is_primary}
    worker, allocator = _worker(tmp_path, monkeypatch, runner, urgent)
    try:
        watch_paper_risk_once(worker, allocator, None)  # only virtual portfolios are urgent; returns at once
        assert _wait(lambda: calls == ["one"])
        urgent.add("autopilot")
        watch_paper_risk_once(worker, allocator, None)  # a minute later the fund is urgent too
        assert calls == ["one", "fund"]
    finally:
        release.set()
    # The rest of the queue gives way to the run on the fund's snapshot, which waited for the tick in progress.
    assert _wait(lambda: "all portfolios" in calls)
    worker.__dict__["_urgent_portfolio_thread"].join(20.0)
    assert calls == ["one", "fund", "all portfolios"]


# --------------------------------------------------------------------------- borrow and LST references


def test_borrow_fallback_ignores_pools_of_other_chains() -> None:
    pools = [
        {"project": "aave-v3", "chain": "Ethereum", "symbol": "LINK", "apyBaseBorrow": 0.4, "totalSupplyUsd": 3e8, "totalBorrowUsd": 1e7},
        {"project": "hyperlend-pooled", "chain": "Hyperliquid L1", "symbol": "HYPE", "apyBaseBorrow": 4.0, "totalSupplyUsd": 3e7, "totalBorrowUsd": 1e7},
    ]
    transport = httpx.MockTransport(lambda r: httpx.Response(503) if r.url.path == "/info" else httpx.Response(200, json={"data": pools}))
    with httpx.Client(transport=transport) as client:
        reserves = fetch_live_borrow_reserves(client, use_cache=False, now_ms=T0)
        assert set(reserves) == {"HYPE"}
        assert evaluate_borrow_gate("LINK", 20_000.0, reserves).blocked is True
        assert set(fetch_defillama_borrow_rates(client, now_ms=T0)) == {"HYPE", "LINK"}


def test_lst_anchor_from_a_one_off_premium_expires() -> None:
    pool = lambda px, anchor: [{"pool_price_in_quote": px, "nav_anchor_price": anchor, "onchain_tvl_usd": 2e6, "slippage_25k_bps": 2.0}]  # noqa: E731
    doc: dict[str, Any] = {"observed_at_ms": T0, "lst_depeg_arb": pool(1.030, 1.045)}  # a snapshot without the anchor's time
    anchor = previous_lst_anchor(doc, T0 + HOUR_MS)
    assert anchor == {"ratio": 1.045, "observed_ms": T0}
    for day in (1, 6):  # a lower price does not renew it: a real depeg still shows as a discount
        anchor = next_lst_anchor(anchor, pool(1.030, 1.045), T0 + day * DAY_MS)
        doc = {"observed_at_ms": T0 + day * DAY_MS, "lst_nav_anchor": anchor, "lst_depeg_arb": pool(1.030, 1.045)}
        anchor = previous_lst_anchor(doc, T0 + day * DAY_MS + HOUR_MS)
        assert anchor == {"ratio": 1.045, "observed_ms": T0}
    assert previous_lst_anchor(doc, T0 + 8 * DAY_MS) is None
    assert next_lst_anchor(None, pool(1.031, 1.031), T0 + 8 * DAY_MS) == {"ratio": 1.031, "observed_ms": T0 + 8 * DAY_MS}
