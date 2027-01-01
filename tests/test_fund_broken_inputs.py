"""What the fund does when a price or a book it holds is wrong, missing or old.

The CEX x DEX book and the Funding Shock basket are written by their own ticks, the live fund by ``run_autopilot_tick``
under ``config/portfolios/autopilot.yaml`` with the reserve guard on, and the virtual portfolios by their runner.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot import overlay_settlement, risk_budget
from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import PortfolioSpec, load_portfolio_specs, primary_policy
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.autopilot.risk_budget import AllocationBudget, FixedTargetPolicy, PaperRiskPolicy, check_paper_book, hold_frozen, loss_budget
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.portfolio.book_ledger import accepted_ms
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics import reconciliation
from hl_quant.diagnostics.data_gaps import find_data_gaps, frozen_book_checks
from hl_quant.domain.strategy_registry import allocator_tick_dirs
from hl_quant.hl_cex_dex_paper import CexDexPaperConfig, run_cex_dex_paper_tick
from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload
from hl_quant.hl_xs_funding_shock_paper import run_xs_funding_shock_paper_tick
from hl_quant.portfolio.issuer_peg import SAMPLE_INTERVAL_MS
from tests.test_audit_dec24_allocator import CFG, HOUR_MS, MIN_MS, NAV, RESERVE, ROOT, W_STACK, _reserve_inputs, _stack_tick
from tests.test_audit_dec24_allocator import T0 as STACK_T0
from tests.test_audit_dec24_allocator import Fund as StackFund
from tests.test_cex_dex_paper import _deep_book, _q
from tests.test_hl_xsec_alpha_paper import _make_synthetic_market
from tests.live_fund import dec30_policy
from tests.test_issuer_depeg_stop import PAR, Market, PricedFeeds, _cost, _crash

T0 = 1_796_256_000_000  # 2026-12-03 00:00 UTC
CEX, SHOCK = "cex_dex_paper", "xs_funding_shock_paper"
XS_MARKET = _make_synthetic_market(
    now_ms=T0,
    shock_last_24h={"SOL": 0.18, "HYPE": 0.14, "SUI": -0.16, "NEAR": -0.12},
    funding_shock_last_8h={"SOL": 1e-4, "HYPE": 8e-5, "SUI": -1e-4, "NEAR": -8e-5},
)
MIDS = {coin: row["mark_px"] for coin, row in XS_MARKET[0].items()}
VIRTUAL = "v5_dec30_control"
FOLDERS = allocator_tick_dirs()


class Desk:
    """Two books and the funds that hold them. Hour ``h``: the books tick at :00, the funds at :01."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.specs = {spec.id: spec for spec in load_portfolio_specs(ROOT / "config")}
        self.specs["autopilot"] = replace(self.specs["autopilot"], policy=dec30_policy())  # it holds both books

    def cex_ledger(self) -> Path:
        return self.root / "hl_cex_dex_paper/state.json"

    def write_cex(self, h: int, *, exit_only: bool = False) -> None:
        eth = {"ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 2500.0, 0.0)}
        run_cex_dex_paper_tick(
            state_dir=self.root / "hl_cex_dex_paper", now_ms=T0 + h * HOUR_MS,
            cfg=CexDexPaperConfig(min_persistence_ticks=1, use_ewma_entry_gate=False, min_half_life_to_breakeven_ratio=0.0, max_payback_hours=72),
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 2500.0, 48.0)},
            cex_quotes_by_venue={"okx": eth, "bybit": {}, "binance": {}}, book_fetcher=lambda *_a: _deep_book(2500.0),
            exit_only=exit_only,
        )

    def write_books(self, h: int) -> None:
        self.write_cex(h)
        ctxs, candles, funding = XS_MARKET
        run_xs_funding_shock_paper_tick(
            state_dir=self.root / "hl_xs_funding_shock_paper", now_ms=T0 + h * HOUR_MS,
            live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding,
        )

    def season(self, days: int = 40) -> None:
        """Earlier days in both ledgers. The model portfolios (``trial_*``) give nothing to a book without a record."""
        for folder in ("hl_cex_dex_paper", "hl_xs_funding_shock_paper"):
            path = self.root / folder / "ticks.parquet"
            ticks = pd.read_parquet(path)
            clock = "tick_ms" if "tick_ms" in ticks else "ts_ms"
            hours = np.arange(days * 24, 0, -1)
            past = ticks.iloc[[0] * len(hours)].assign(**{clock: T0 - hours * HOUR_MS})
            past["equity_usd"] *= 1.0 - 0.14 / 8760 * hours * (1.0 + 0.1 * (hours % 7 - 3))
            pd.concat([past, ticks], ignore_index=True).to_parquet(path, index=False)

    def open(self, pid: str, *holds: str) -> dict[str, Any]:
        """The first hour: both books tick and portfolio ``pid`` buys them, or at least the ones it ``holds``."""
        self.write_books(0)
        if pid.startswith("trial_"):
            self.season()
        state = self.tick(pid, 0)
        assert all(_weight(state, name) > 0.02 for name in holds or (CEX, SHOCK)), state["sleeve_allocations_usd"]
        return state

    def market(self) -> dict[str, Any]:
        return {"closes": {"BTC": [100.0] * 75}, "mids": dict(MIDS), "funding": {}, "btc_dvol": 50.0}

    def tick_fund(self, h: float, **mids: float) -> dict[str, Any]:
        now = T0 + int(h * HOUR_MS) + MIN_MS
        _reserve_inputs(self.root, now)
        market = self.market()
        market["mids"].update(mids)
        return run_autopilot_tick(
            data_root=self.root, cfg=CFG, now_ms=now, risk_policy=self.specs["autopilot"].policy, market_snapshot=market
        )["state"]

    def tick_virtual(self, h: float, *ids: str, **mids: float) -> dict[str, Any]:
        now = T0 + int(h * HOUR_MS) + MIN_MS
        _reserve_inputs(self.root, now)
        market = self.market()
        market["mids"].update(mids)
        specs: list[PortfolioSpec] = [self.specs[pid] for pid in ids]
        return run_portfolio_ticks(self.root, CFG, market, specs, now_ms=now)

    def tick(self, pid: str, h: float, **mids: float) -> dict[str, Any]:
        if pid == "autopilot":
            return self.tick_fund(h, **mids)
        run = self.tick_virtual(h, pid, **mids)[pid]
        state = self.state(pid)
        assert run["status"] == "ok" and run.get("frozen_books", []) == sorted(state["risk_telemetry"].get("frozen_books") or {})
        return state

    def state(self, pid: str = "autopilot") -> dict[str, Any]:
        return read_json_safe(portfolio_store(self.root, pid).state) or {}

    def watch(self, pid: str, h: float, **mids: float) -> dict[str, Any]:
        """One pass of the minute risk watch; ``mids`` replace the true prices."""
        now = T0 + int(h * HOUR_MS)
        _reserve_inputs(self.root, now)
        check_paper_book(self.root, now_ms=now, mids={**MIDS, **mids}, portfolio_id=pid, policy=self.specs[pid].policy)
        return json.loads(portfolio_store(self.root, pid).risk_watch.read_text(encoding="utf-8"))


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def _weight(state: dict[str, Any], name: str) -> float:
    alloc = state["sleeve_allocations_usd"]
    return float(alloc.get(name, 0.0)) / sum(alloc.values())


# --------------------------------------------------------------------------- the peak NAV


@pytest.mark.parametrize("pid", ["autopilot", VIRTUAL])
def test_one_false_minute_does_not_lock_the_fund_in_defensive(desk: Desk, pid: str) -> None:
    desk.write_books(0)
    before = desk.tick(pid, 0)
    assert _weight(before, SHOCK) > 0.02 and _weight(before, CEX) > 0.05
    false = desk.watch(pid, 0.5, HYPE=MIDS["HYPE"] * 20)  # the basket is long HYPE
    assert false["estimated_net_usd"] > 1.03 * NAV and false["budget"]["mode"] == "normal"
    assert false["budget"]["peak_net_usd"] < 1.0001 * NAV and false["budget"]["drawdown_pct"] == 0.0
    small = desk.watch(pid, 0.55, HYPE=MIDS["HYPE"] * 2)  # small enough for a tick to take it as a peak, but no tick saw it
    assert small["estimated_net_usd"] > 1.002 * NAV and small["budget"]["peak_net_usd"] == false["budget"]["peak_net_usd"]
    true = desk.watch(pid, 0.6)
    assert true["budget"]["mode"] == "normal" and true["budget"]["peak_net_usd"] == false["budget"]["peak_net_usd"]
    for h in (1, 2, 25):  # the peak outlives midnight, so a false one would too
        desk.write_books(h)
        budget = desk.tick(pid, h)["risk_telemetry"]["loss_budget"]
        assert budget["mode"] == "normal" and budget["peak_net_usd"] < 1.0005 * NAV, h
    assert _weight(desk.state(pid), SHOCK) == pytest.approx(_weight(before, SHOCK), abs=0.002)


@pytest.mark.parametrize("pid", ["autopilot", VIRTUAL])
def test_a_real_fall_still_turns_the_watch_defensive_in_the_same_minute(desk: Desk, pid: str) -> None:
    desk.write_books(0)
    desk.tick(pid, 0)
    fall = desk.watch(pid, 0.5, HYPE=0.0, BNB=1e-6, NEAR=1e-6, SUI=1e-6, XRP=1e-6)  # every long leg but HYPE to zero
    policy = desk.specs[pid].policy
    assert policy is not None
    assert fall["budget"]["daily_pnl_usd"] < -policy.defensive_loss * NAV and fall["budget"]["mode"] == "defensive"
    assert desk.watch(pid, 0.6)["budget"]["mode"] == "defensive"  # latched until midnight, prices back or not


@pytest.mark.parametrize("pid,times", [("autopilot", 15), ("trial_n", 3.4)])  # drawdown limits of 2.5% and 1%
def test_a_false_price_accepted_by_one_tick_does_not_stay_in_the_peak(desk: Desk, pid: str, times: float) -> None:
    desk.open(pid)
    false = desk.tick(pid, 0.5, HYPE=MIDS["HYPE"] * times)
    jump = false["net_equity_usd"]
    assert jump > 1.025 * NAV and not false["risk_telemetry"]["nav_guard_triggered"]
    for h in (1, 2, 25, 49):
        desk.write_books(int(h))
        budget = desk.tick(pid, h)["risk_telemetry"]["loss_budget"]
        assert budget["peak_net_usd"] < jump - 0.01 * NAV and budget["mode"] == "normal", (h, budget)


def test_a_jump_becomes_the_peak_on_the_second_tick_that_holds_it() -> None:
    policy = primary_policy(ROOT / "config")

    def path(*nets: float, start: float = NAV) -> dict[str, Any]:
        budget: dict[str, Any] = {}
        for k, net in enumerate(nets):
            budget = loss_budget(budget, now_ms=T0 + k * MIN_MS, prev_net=nets[k - 1] if k else start, marked_net=net, policy=policy)
        return budget

    assert path(NAV * 1.004)["peak_net_usd"] == NAV * 1.004  # an ordinary rise counts at once
    assert path(NAV * 1.004, NAV * 1.004 * 0.974)["mode"] == "defensive"
    assert path(NAV * 1.03)["peak_net_usd"] == NAV
    assert path(NAV * 1.03, NAV)["drawdown_pct"] == 0.0  # it was gone on the next tick
    held = path(NAV * 1.03, NAV * 1.028)
    assert held["peak_net_usd"] == pytest.approx(NAV * 1.028)
    assert path(NAV * 1.03, NAV * 1.028, NAV * 1.002)["mode"] == "defensive"  # a real rise given back
    assert path(NAV * 0.99)["mode"] == "defensive" and path(NAV * 0.995)["mode"] == "freeze"  # the loss of the day waits for nothing


def test_drawdown_from_an_accepted_peak_binds_in_the_watch(desk: Desk) -> None:
    desk.write_books(0)
    state = desk.tick_fund(0)
    state["risk_telemetry"]["loss_budget"]["peak_net_usd"] = NAV * 1.0248  # a peak of earlier days
    portfolio_store(desk.root).state.write_text(json.dumps(state), encoding="utf-8")
    assert desk.watch("autopilot", 0.5)["budget"]["mode"] == "normal"
    fall = desk.watch("autopilot", 0.6, HYPE=MIDS["HYPE"] * 0.5)["budget"]
    assert fall["mode"] == "defensive" and fall["daily_pnl_usd"] > -0.004 * NAV and fall["drawdown_pct"] > 2.5


# --------------------------------------------------------------------------- books the limits cannot measure


DEMO = "demo_flat_paper"  # a new sleeve nobody taught ``extract_sleeve_exposures_per_usd`` to read


def _wants(sleeve: str) -> FixedTargetPolicy:
    limits = {f.name: getattr(primary_policy(ROOT / "config"), f.name) for f in fields(PaperRiskPolicy)}
    return FixedTargetPolicy(**limits, targets=((sleeve, 0.30), (RESERVE, 0.70)), name="demo")


def _tick_wanting(desk: Desk, h: int, sleeve: str) -> dict[str, Any]:
    desk.write_books(h)
    now = T0 + h * HOUR_MS + MIN_MS
    _reserve_inputs(desk.root, now)
    sleeves = collect_desk_sleeve_metrics(desk.root)
    sleeves[DEMO] = dict(sleeves[CEX])
    return run_autopilot_tick(
        data_root=desk.root, cfg=CFG, now_ms=now, risk_policy=_wants(sleeve), market_snapshot=desk.market(), sleeve_snapshot=sleeves
    )["state"]


def test_a_book_the_limits_cannot_measure_gets_no_money(desk: Desk) -> None:
    for h in (0, 1, 13):  # the first tick, the hour after it and past the rebalance cooldown
        state = _tick_wanting(desk, h, DEMO)
        assert _weight(state, DEMO) == 0.0 and _weight(state, RESERVE) == pytest.approx(1.0)
        assert state["risk_telemetry"]["loss_budget"]["unmeasured_sleeves"] == [DEMO]


def test_a_measured_book_is_funded_as_before(desk: Desk) -> None:
    state = _tick_wanting(desk, 0, CEX)
    assert _weight(state, CEX) == pytest.approx(0.30, abs=1e-6)
    assert "unmeasured_sleeves" not in state["risk_telemetry"]["loss_budget"]


def test_an_unmeasured_book_that_is_held_is_neither_sold_nor_grown(tmp_path: Path) -> None:
    held, wanted = {DEMO: 0.10, RESERVE: 0.90}, {DEMO: 0.30, RESERVE: 0.70}
    for mode in ("normal", "freeze"):
        budget = AllocationBudget.from_book(_wants(DEMO), tmp_path, {}, mode, 1.0, now_ms=T0, books={DEMO, "boros_paper"})
        assert budget.limit(wanted, held) == pytest.approx(held)
        assert not budget.needs_reduction(held)
    assert budget.unmeasured({DEMO, CEX, RESERVE, "hyperevm_yield_stack", "boros_paper"}) == [CEX, DEMO]  # CEX: no record today


def test_every_policy_leaves_a_book_without_a_record_unfunded(desk: Desk) -> None:
    """An AI portfolio repeats its base weights, and they may name a book that has never ticked."""
    desk.write_books(0)
    state = desk.tick("arena_llm_claude", 0)
    assert state["target_weights"]["micro_alpha_paper"] == 0.0 and _weight(state, "micro_alpha_paper") == 0.0
    assert _weight(state, CEX) > 0.05


# --------------------------------------------------------------------------- the checkpoint of a held book is gone


def _spoil(change: Callable[[dict[str, Any]], Any]) -> Callable[[Path], Any]:
    def write(ledger: Path) -> None:
        doc = json.loads(ledger.read_text(encoding="utf-8"))
        change(doc)
        ledger.write_text(json.dumps(doc), encoding="utf-8")

    return write


LOST: dict[str, tuple[str, Callable[[Path], Any]]] = {
    "gone": ("missing", lambda ledger: ledger.unlink()),
    "cut": ("unreadable", lambda ledger: ledger.write_text(ledger.read_text(encoding="utf-8")[:200], encoding="utf-8")),
    "empty": ("unreadable", lambda ledger: ledger.write_text("{}", encoding="utf-8")),
    "renamed": ("no_equity", _spoil(lambda doc: doc.update(equity=doc.pop("equity_usd")))),
    "nan": ("no_equity", _spoil(lambda doc: doc.update(equity_usd=float("nan")))),
    "null": ("no_equity", _spoil(lambda doc: doc.update(equity_usd=None))),
    "text": ("no_equity", _spoil(lambda doc: doc.update(equity_usd="n/a"))),
}


def _frozen(state: dict[str, Any]) -> dict[str, Any]:
    return state["risk_telemetry"].get("frozen_books") or {}


@pytest.mark.parametrize("pid", ["autopilot", VIRTUAL, "trial_a"])  # trial_a: the control arm without a risk policy
def test_a_lost_book_costs_nothing_and_its_income_comes_back_with_it(tmp_path: Path, pid: str) -> None:
    states = {}
    for name in ("whole", "lossy"):
        desk = Desk(tmp_path / name)
        ledger, aside = desk.cex_ledger(), desk.cex_ledger().with_suffix(".lost")
        for h in range(6):
            if aside.is_file():
                aside.rename(ledger)
            if h == 0:
                state = desk.open(pid)
                held = state["sleeve_allocations_usd"][CEX]
                continue
            desk.write_books(h)
            if gone := name == "lossy" and h <= 4:
                ledger.rename(aside)
            state = desk.tick(pid, h)
            assert not gone or state["sleeve_allocations_usd"][CEX] == held > 0.05 * NAV
            marks = {k: (m["reason"], m["since_ms"], m["hours"], m["paid_to_ms"]) for k, m in _frozen(state).items()}
            assert marks == ({CEX: ("missing", T0 + HOUR_MS + MIN_MS, h - 1.0, T0 + MIN_MS)} if gone else {})
        states[name] = state
    whole, lossy = states["whole"], states["lossy"]
    # The book's own income, the fund's yield on its margin and the management fee: all as if nothing had happened.
    assert lossy["sleeve_cum_pnl_usd"][CEX] == pytest.approx(whole["sleeve_cum_pnl_usd"][CEX], abs=0.001) and lossy["sleeve_cum_pnl_usd"][CEX] > 0.3
    assert lossy["net_equity_usd"] == pytest.approx(whole["net_equity_usd"], abs=0.03)
    assert lossy["cum_rebalance_cost_usd"] == whole["cum_rebalance_cost_usd"]


def test_hours_of_a_lost_book_are_paid_when_the_nav_guard_refuses_the_tick_it_is_back_on(tmp_path: Path) -> None:
    states = {}
    for name in ("whole", "lossy"):
        desk = Desk(tmp_path / name)
        ledger, aside = desk.cex_ledger(), desk.cex_ledger().with_suffix(".lost")
        desk.open("autopilot")
        refused = []
        for h in range(1, 9):
            if aside.is_file():
                aside.rename(ledger)
            desk.write_books(h)
            if h == 5:
                _spoil(lambda doc: doc.update(equity_usd=doc["equity_usd"] * 1.9))(ledger)
            if name == "lossy" and 2 <= h <= 4:
                ledger.rename(aside)
            state = desk.tick("autopilot", h)
            refused += [h] if state["nav_guard_deferred_hours"] > 0.0 else []
        assert refused == [5] and "unpaid_books" not in state["risk_telemetry"], name
        states[name] = state
    whole, lossy = states["whole"], states["lossy"]
    assert lossy["cum_yield_collateral_usd"] == pytest.approx(whole["cum_yield_collateral_usd"], rel=0.002) and whole["cum_yield_collateral_usd"] > 0.0


def test_hours_the_guard_put_off_are_not_paid_twice(tmp_path: Path) -> None:
    """The next tick accrues what a refused one did not, for every book: for a lost one that hour is not extra."""
    held = {"sleeve_allocations_usd": {CEX: 25_000.0}, "last_tick_ms": T0 + HOUR_MS, "nav_guard_deferred_hours": 1.0}
    lost = tick_mod._frozen_books(held, {}, tmp_path, T0 + 2 * HOUR_MS)
    assert lost[CEX]["paid_to_ms"] == T0  # refused an hour before the file went
    back = {CEX: {"ledger_start_ms": T0 - HOUR_MS}}
    for telemetry in ({"frozen_books": lost}, {"unpaid_books": {CEX: {"paid_to_ms": T0}}}):
        for deferred, hours in ((0.0, 4.0), (1.0, 3.0)):
            state = {"last_tick_ms": T0 + 4 * HOUR_MS, "nav_guard_deferred_hours": deferred, "risk_telemetry": telemetry}
            assert tick_mod._unfrozen_hours(state, back, 168.0) == {CEX: hours}


def test_a_lost_book_pays_nothing_for_the_overlay_of_the_others(desk: Desk) -> None:
    others = ("micro_alpha_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper")
    ledger, aside = desk.cex_ledger(), desk.cex_ledger().with_suffix(".lost")
    held: dict[str, Any] = {}
    paid = []
    for h in range(5):
        if aside.is_file():
            aside.rename(ledger)
        desk.write_cex(h)
        if h == 0:
            _spoil(lambda doc: doc.update(equity_usd=doc["equity_usd"] + 600.0))(ledger)  # the overlay wants a book in profit
        now = T0 + h * HOUR_MS
        for i, name in enumerate(others):  # the unfunded overlay needs a book with a record of its own
            path = desk.root / FOLDERS[name]
            path.mkdir(parents=True, exist_ok=True)
            usd = 97_000.0 if i == 0 and h >= 3 else 101_000.0 + 8.0 * h  # in loss, it loses its overlay
            write_json_atomic(path / "state.json", {
                "equity_usd": usd, "starting_capital_usd": 100_000.0, "last_tick_ms": now, "positions": {},
                "margin_locked_usd": 30_000.0, "cum_costs_usd": 10.0, "cum_idle_yield_usd": 50.0 + h,
            })
            pd.DataFrame([{"tick_ms": now - k * HOUR_MS, "equity_usd": usd - 8.0 * k} for k in range(400, -1, -1)]).to_parquet(path / "ticks.parquet", index=False)
        if h >= 2:
            ledger.rename(aside)
        state = desk.tick("funding_mix", h)
        if h >= 2:
            assert _frozen(state).keys() == {CEX} and state["sleeve_allocations_usd"][CEX] == held["sleeve_allocations_usd"][CEX] > 0.02 * NAV
            paid.append(state["cum_rebalance_cost_usd"] - held["cum_rebalance_cost_usd"])
        held = state
    assert max(paid) > 0.0


@pytest.mark.parametrize("pid", ["autopilot", "trial_a", "lab_v3_control"])
def test_the_rest_of_the_fund_trades_while_a_book_is_lost(desk: Desk, pid: str) -> None:
    desk.write_books(0)
    held = desk.tick(pid, 0)
    desk.cex_ledger().unlink()
    path = portfolio_store(desk.root, pid).state
    moved = {**held, "sleeve_allocations_usd": {**held["sleeve_allocations_usd"], RESERVE: held["sleeve_allocations_usd"][RESERVE] - 20_000.0}}
    moved["sleeve_allocations_usd"][SHOCK] += 20_000.0
    path.write_text(json.dumps(moved), encoding="utf-8")
    state = held
    for h in (13, 14, 26):
        state = desk.tick(pid, h)
        assert state["sleeve_allocations_usd"][CEX] == held["sleeve_allocations_usd"][CEX], h
    assert state["rebalances_count"] > held["rebalances_count"]
    assert sum(state["sleeve_allocations_usd"].values()) == pytest.approx(state["gross_equity_usd"], abs=0.02)


def test_a_strategy_off_the_list_waits_for_its_book_before_it_is_sold(desk: Desk) -> None:
    """Leaving the list sells a basket past the payback gate, but not at a price nobody can read: the tick waits."""
    held = desk.open("autopilot")
    desk.specs["autopilot"] = replace(desk.specs["autopilot"], policy=primary_policy(ROOT / "config"))
    ledger = desk.root / "hl_xs_funding_shock_paper/state.json"
    whole = ledger.read_text(encoding="utf-8")
    ledger.unlink()
    with pytest.raises(ValueError, match="Unusable funded basket checkpoint"):
        desk.tick_fund(1)
    assert desk.state()["sleeve_allocations_usd"] == held["sleeve_allocations_usd"]
    ledger.write_text(whole, encoding="utf-8")
    desk.write_books(2)
    assert _weight(desk.tick_fund(2), SHOCK) == 0.0


@pytest.mark.parametrize("kind", LOST)
def test_any_unusable_checkpoint_freezes_the_book_and_names_the_reason(desk: Desk, kind: str) -> None:
    reason, damage = LOST[kind]
    desk.write_books(0)
    before = desk.tick_fund(0)
    desk.write_books(1)
    damage(desk.cex_ledger())
    after = desk.tick_fund(1)
    assert _frozen(after)[CEX]["reason"] == reason
    assert after["sleeve_allocations_usd"][CEX] == pytest.approx(before["sleeve_allocations_usd"][CEX], abs=0.01)
    assert after["last_sleeve_equities"][CEX] == before["last_sleeve_equities"][CEX]
    assert after["cum_rebalance_cost_usd"] == before["cum_rebalance_cost_usd"]


def test_an_unfunded_book_without_equity_is_left_out_and_a_new_one_waits(desk: Desk) -> None:
    desk.write_books(0)
    ledger = desk.cex_ledger()
    LOST["renamed"][1](ledger)
    first = desk.tick_fund(0)
    assert _weight(first, CEX) == 0.0 and _weight(first, SHOCK) > 0.02 and not _frozen(first)
    assert "micro_alpha_paper" not in collect_desk_sleeve_metrics(desk.root)  # never ticked: no file, no record
    shutil.rmtree(ledger.parent)  # the book starts again from its first tick
    desk.write_books(13)
    assert desk.tick_fund(13)["target_weights"][CEX] == pytest.approx(0.05)  # the incubation weight


@pytest.mark.parametrize("name", ["crowding_fade_paper", "options_vrp_paper", CEX])
def test_a_ruined_book_is_a_loss_not_a_lost_file(desk: Desk, name: str) -> None:
    """Zero is a legal equity: the fund books the loss of its share and leaves the book."""
    folder = desk.root / FOLDERS[name]
    write_json_atomic(folder / "state.json", {"equity_usd": 0.0, "last_tick_ms": T0, "positions": [] if name != CEX else {}})
    record = collect_desk_sleeve_metrics(desk.root)[name]
    assert record["equity_usd"] <= 1.0 and record["active"] is (name == CEX)
    if name != CEX:
        desk.write_books(0)
    held = {name: 5_000.0, RESERVE: NAV - 5_000.0}
    write_json_atomic(portfolio_store(desk.root, "v4_ortho_2x").state, {
        "starting_capital_usd": NAV, "gross_equity_usd": NAV, "net_equity_usd": NAV, "last_tick_ms": T0 - HOUR_MS, "last_rebalance_ms": T0,
        "sleeve_allocations_usd": held, "last_sleeve_equities": {name: 50_000.0}, "target_weights": {}, "actual_weights": {},
    })
    state = desk.tick("v4_ortho_2x", 0)
    assert not _frozen(state) and state["sleeve_allocations_usd"][name] < 1.0
    assert state["sleeve_cum_pnl_usd"][name] == pytest.approx(-5_000.0, abs=1.0)
    assert state["net_equity_usd"] == pytest.approx(NAV - 5_000.0, abs=30.0)


@pytest.mark.parametrize("lost", [CEX, "micro_alpha_paper"])  # defensive closes Micro-Alpha, but a lost book cannot be sold
def test_a_crash_still_sells_the_baskets_while_another_book_is_lost(desk: Desk, lost: str) -> None:
    fall = {"HYPE": 0.0, "BNB": 1e-6, "NEAR": 1e-6, "SUI": 1e-6, "XRP": 1e-6}
    desk.write_books(0)
    state = desk.tick_fund(0)
    desk.cex_ledger().unlink()
    alloc = state["sleeve_allocations_usd"]
    alloc |= {lost: 25_000.0, RESERVE: alloc[RESERVE] + alloc[CEX] - 25_000.0} | ({CEX: 0.0} if lost != CEX else {})
    state["last_sleeve_equities"][lost] = 100_000.0
    portfolio_store(desk.root).state.write_text(json.dumps(state), encoding="utf-8")
    assert desk.watch("autopilot", 0.5, **fall)["urgent"]
    state = desk.tick_fund(0.51, **fall)
    assert state["risk_telemetry"]["loss_budget"]["mode"] == "defensive" and set(_frozen(state)) == {lost}
    assert _weight(state, SHOCK) == 0.0 and state["sleeve_allocations_usd"][lost] == 25_000.0
    assert not desk.watch("autopilot", 0.6, **fall)["urgent"]  # nothing is left to do every minute


@pytest.mark.parametrize("lost", ["cex_dex_paper", "micro_alpha_paper"])
def test_a_due_depeg_stop_does_not_wait_for_a_lost_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: str) -> None:
    for module in (tick_mod, risk_budget):
        monkeypatch.setattr(module, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    fund, feeds = StackFund(tmp_path, W_STACK, last_rebalance_h=2.0), PricedFeeds()
    for h in (0, 1):
        held = _stack_tick(fund, feeds, h, monkeypatch)["sleeve_allocations_usd"]
    crash = _crash(0.5, start_h=1.2)
    source, first = Market(crash, PAR, _cost(crash)), STACK_T0 + int(1.5 * HOUR_MS)
    source.read(tmp_path, first)
    now = first + SAMPLE_INTERVAL_MS
    assert source.read(tmp_path, now) == ["axis"]
    for name in {"cex_dex_paper", "micro_alpha_paper"} - {lost}:
        write_json_atomic(tmp_path / f"hl_{name}/state.json", {"equity_usd": 100_000.0, "last_tick_ms": now, "positions": {}})
    assert check_paper_book(tmp_path, now_ms=now, mids={"BTC": 100.0}, policy=fund.policy)
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}, "btc_dvol": 50.0}
    state = run_autopilot_tick(data_root=tmp_path, cfg=CFG, now_ms=now + 1000, risk_policy=fund.policy, market_snapshot=market)["state"]
    assert state["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(axis)" and "axis" not in state["yield_stack_held_mix"]
    assert state["sleeve_allocations_usd"][lost] == pytest.approx(held[lost], rel=1e-3) and set(_frozen(state)) == {lost}


def test_a_halted_fund_does_not_trade_every_hour_because_of_a_lost_book(desk: Desk) -> None:
    desk.write_books(0)
    before = desk.tick_fund(0)
    desk.cex_ledger().unlink()
    halt = {"tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": [{"code": "manual_halt"}], "evaluated_at_ms": T0}
    write_json_atomic(desk.root / "circuit_breaker.json", halt)
    for h in (1, 2):
        state = desk.tick_fund(h)
        assert state["sleeve_allocations_usd"][CEX] == pytest.approx(before["sleeve_allocations_usd"][CEX], rel=1e-3), h
    assert "circuit_breaker_derisk" not in state["risk_telemetry"]["emergency_breach_triggers"]


@pytest.mark.parametrize("pid", ["lab_v3_control", "trial_a"])
def test_the_overlay_on_a_lost_book_stays_as_it_was(tmp_path: Path, pid: str) -> None:
    """The unfunded overlay is a position in the book as well: neither opened, nor changed, nor paid for."""
    final = {}
    for name in ("whole", "lossy"):
        desk = Desk(tmp_path / name)
        ledger, aside = desk.cex_ledger(), desk.cex_ledger().with_suffix(".lost")
        desk.open(pid, CEX)
        for h in range(1, 7):
            if aside.is_file():
                aside.rename(ledger)
            desk.write_books(h)
            _spoil(lambda doc, usd=600.0 if h == 1 else 40.0: doc.update(equity_usd=doc["equity_usd"] + usd))(ledger)
            if gone := name == "lossy" and 2 <= h <= 4:
                ledger.rename(aside)
            state = desk.tick(pid, h)
            if h == 1:
                overlay = state["portable_alpha_overlay_usd"][CEX]
                assert overlay > 0.01 * NAV
            assert not gone or (_frozen(state).keys() == {CEX} and state["portable_alpha_overlay_usd"][CEX] == overlay)
            held, shown = state["portable_alpha_overlay_usd"], state["risk_telemetry"]["portable_alpha"]
            assert shown["active"] and shown["overlay_usd"] == held and shown["overlay_total_usd"] == pytest.approx(sum(held.values()), abs=0.01)
            assert shown["overlay_total_weight_pct"] == pytest.approx(100.0 * sum(held.values()) / state["gross_equity_usd"], abs=0.02)
            assert shown["per_sleeve_overlay_margin_usd"].keys() == held.keys() and shown["per_sleeve_overlay_margin_usd"][CEX] > 0.0
        final[name] = state
    whole, lossy = final["whole"], final["lossy"]
    # Four hours read as one interval compound a little differently on an overlay of a fixed size.
    assert lossy["cum_portable_alpha_net_pnl_usd"] == pytest.approx(whole["cum_portable_alpha_net_pnl_usd"], rel=5e-4)
    assert lossy["cum_portable_alpha_opp_cost_usd"] == pytest.approx(whole["cum_portable_alpha_opp_cost_usd"], rel=0.1)
    assert lossy["cum_rebalance_cost_usd"] == pytest.approx(whole["cum_rebalance_cost_usd"], abs=0.01)
    assert lossy["net_equity_usd"] == pytest.approx(whole["net_equity_usd"], abs=0.05)


def test_no_overlay_is_opened_on_a_book_that_is_lost(desk: Desk) -> None:
    state = desk.open("trial_a")
    assert not state.get("portable_alpha_overlay_usd")
    desk.write_books(1)
    desk.cex_ledger().unlink()
    state = desk.tick("trial_a", 1)
    assert CEX not in (state.get("portable_alpha_overlay_usd") or {}) and _frozen(state).keys() == {CEX}


def test_the_share_of_a_lost_book_is_not_spent_on_the_others() -> None:
    held = {"lost": 0.20, "a": 0.20, "b": 0.10, "c": 0.10, RESERVE: 0.40}
    planned = {"lost": 0.0, "a": 0.35, "b": 0.15, "c": 0.05, RESERVE: 0.45}  # the allocator sees no "lost" book
    weights = hold_frozen(planned, held, {"lost"})
    assert weights == pytest.approx({"lost": 0.20, "a": 0.20, "b": 0.10, "c": 0.05, RESERVE: 0.45})
    assert hold_frozen(weights, held, {"lost"}) == pytest.approx(weights)
    rich = hold_frozen({"lost": 0.0, "a": 0.60, "b": 0.10, "c": 0.10, RESERVE: 0.20}, held, {"lost"})
    assert rich == pytest.approx({"lost": 0.20, "a": 0.40, "b": 0.10, "c": 0.10, RESERVE: 0.20})
    assert hold_frozen(planned, held, frozenset()) is planned


def test_the_doctor_reports_a_frozen_book_and_raises_it_after_three_hours(desk: Desk) -> None:
    desk.write_books(0)
    desk.tick_fund(0)
    LOST["renamed"][1](desk.cex_ledger())
    state = desk.tick_fund(1)
    assert state["risk_telemetry"]["frozen_books"][CEX]["hours"] == 0.0

    def row(h: float) -> dict[str, Any]:
        (check,) = frozen_book_checks(desk.root, None, now_ms=T0 + int(h * HOUR_MS) + MIN_MS)
        return check

    assert row(1.5)["status"] == "WARN" and row(4)["status"] == "CRIT"
    assert row(4)["affected_strategies"] == [CEX] and "no_equity, 3.0h" in row(4)["summary"]
    assert find_data_gaps(desk.root, None, now_ms=T0 + HOUR_MS + 2 * MIN_MS, has_trades=True)[CEX] == "frozen (no_equity)"
    checks = reconciliation.build_doctor_diagnostics_payload(desk.root)["checks"]
    assert [c["status"] for c in checks if c["check_id"] == "FUND_BOOK_FROZEN"] == ["CRIT"]
    with pytest.raises(ValueError):  # the book's own job fails on such a file too
        desk.write_cex(2)
    shutil.rmtree(desk.cex_ledger().parent)
    desk.write_cex(3)
    desk.tick_fund(3)
    assert frozen_book_checks(desk.root, None, now_ms=T0 + 4 * HOUR_MS) == []


def test_the_money_of_a_strategy_removed_from_the_registry_returns_to_the_reserve(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.write_books(0)
    before = desk.tick_fund(0)
    assert _weight(before, CEX) > 0.05
    kept = {name: folder for name, folder in allocator_tick_dirs().items() if name != CEX}
    monkeypatch.setattr(tick_mod, "allocator_tick_dirs", lambda: kept)
    desk.write_books(1)
    shutil.rmtree(desk.cex_ledger().parent)
    after = desk.tick_fund(1)
    assert _weight(after, CEX) == 0.0
    assert _weight(after, RESERVE) == pytest.approx(_weight(before, RESERVE) + _weight(before, CEX), abs=0.001)
    assert after["net_equity_usd"] == pytest.approx(before["net_equity_usd"], abs=30.0)


# --------------------------------------------------------------------------- a book that started again


@pytest.mark.parametrize("pid", ["autopilot", VIRTUAL, "trial_a"])
@pytest.mark.parametrize("missed_ticks", [0, 2])
@pytest.mark.parametrize("name", [CEX, SHOCK])
def test_a_book_started_again_is_a_new_base_not_a_loss(desk: Desk, pid: str, missed_ticks: int, name: str) -> None:
    """The old book had grown by a fifth. Its folder is deleted and it starts from its first capital."""
    if name == SHOCK and missed_ticks and pid != "trial_a":
        pytest.skip("a missing XS basket still stops the tick (marked_xs_book)")
    folder = desk.root / FOLDERS[name]
    grow = _spoil(lambda doc: doc.update(equity_usd=doc["equity_usd"] * 1.2, cum_idle_yield_usd=2_000.0))
    desk.write_books(0)
    if pid == "trial_a":
        desk.season()
    for h in (0, 1):
        if h:
            desk.write_books(h)
        grow(folder / "state.json")
        before = desk.tick(pid, h)
    kept, alloc = folder.with_suffix(".old"), before["sleeve_allocations_usd"][name]
    assert alloc > 0.02 * NAV
    folder.rename(kept)
    for h in range(2, 2 + missed_ticks):
        assert set(_frozen(desk.tick(pid, h))) == {name}
    h = 2 + missed_ticks
    desk.write_books(h)  # its first tick is newer than the fund's last one
    if pid != "trial_a":  # without a policy there are no limits for the watch to check
        watch = desk.watch(pid, h + 0.01)
        assert watch["budget"]["mode"] == "normal" and watch["since_tick_usd"][name] == pytest.approx(0.0, abs=5.0)
    after = desk.tick(pid, h)
    assert pid == "trial_a" or after["risk_telemetry"]["loss_budget"]["mode"] == "normal"
    left = after["sleeve_allocations_usd"][name]
    # The readiness gate of the control arm closes a carry book without a record at once: a sale, not a loss.
    sold = pid == "trial_a" and name == CEX
    assert not _frozen(after) and left == pytest.approx(0.0 if sold else alloc, rel=1e-3)
    assert after["sleeve_cum_pnl_usd"][name] == pytest.approx(before["sleeve_cum_pnl_usd"][name], abs=1.0)
    paid_out = [state["net_equity_usd"] + state["cum_rebalance_cost_usd"] for state in (before, after)]
    assert paid_out[1] == pytest.approx(paid_out[0], abs=8.0)
    assert after["last_sleeve_equities"][name] == pytest.approx(json.loads((folder / "state.json").read_text(encoding="utf-8"))["equity_usd"], abs=5.0)
    if sold:
        return
    legs = after["open_leg_pnl"]["sleeves"][name]["legs"]
    assert all(own is None or abs(own[0]) < 5.0 for _opened, _now, own in legs.values())
    _spoil(lambda doc: doc.update(equity_usd=doc["equity_usd"] + 1_000.0))(folder / "state.json")
    paid = desk.tick(pid, h + 1)  # and from here on it earns as any other book, the unfunded overlay on it included
    share = (left + (after.get("portable_alpha_overlay_usd") or {}).get(name, 0.0)) / after["last_sleeve_equities"][name]
    assert paid["sleeve_cum_pnl_usd"][name] - after["sleeve_cum_pnl_usd"][name] == pytest.approx(share * 1_000.0, rel=0.02)


@pytest.mark.parametrize("pid", ["autopilot", VIRTUAL])
def test_a_book_started_again_while_it_was_frozen_is_a_new_base_too(desk: Desk, pid: str) -> None:
    """Its first tick is older than the fund's last one, but newer than the equity the fund still counts from."""
    ledger = desk.cex_ledger()
    for h in (0, 1):
        desk.write_books(h)
        _spoil(lambda doc: doc.update(equity_usd=doc["equity_usd"] * 1.2, cum_idle_yield_usd=2_000.0))(ledger)
        before = desk.tick(pid, h)
    ledger.parent.rename(ledger.parent.with_suffix(".old"))
    desk.tick(pid, 2)
    desk.write_books(3)
    ledger.rename(ledger.with_suffix(".aside"))  # it ticks again, and the fund cannot read it yet
    assert set(_frozen(desk.tick(pid, 3))) == {CEX}
    ledger.with_suffix(".aside").rename(ledger)
    desk.write_books(4)
    assert desk.watch(pid, 4.01)["since_tick_usd"][CEX] == pytest.approx(0.0, abs=5.0)
    after = desk.tick(pid, 4)
    assert after["sleeve_cum_pnl_usd"][CEX] == pytest.approx(before["sleeve_cum_pnl_usd"][CEX], abs=1.0)
    assert after["risk_telemetry"]["loss_budget"]["mode"] == "normal" and not _frozen(after)


def test_the_last_accepted_equity_is_older_than_a_refused_tick() -> None:
    state = {"last_tick_ms": T0 + 3 * HOUR_MS, "nav_guard_deferred_hours": 2.0}
    assert accepted_ms(state, CEX) == T0 + HOUR_MS
    assert accepted_ms({**state, "risk_telemetry": {"frozen_books": {CEX: {"paid_to_ms": T0}}}}, CEX) == T0


GOES_ON: dict[str, Callable[[dict[str, Any]], Any]] = {
    "a position older than the ledger": lambda doc: None,
    "costs went on growing": lambda doc: doc.update(positions={}, cum_costs_usd=doc["cum_costs_usd"] + 3.0),
    "idle yield went on growing": lambda doc: doc.update(positions={}, cum_idle_yield_usd=doc["cum_idle_yield_usd"] + 0.5),
}


@pytest.mark.parametrize("sign", GOES_ON)
def test_a_loss_is_not_hidden_when_only_the_tick_history_is_lost(desk: Desk, sign: str) -> None:
    """Without ``ticks.parquet`` a working book looks as young as a new one."""
    ledger = desk.cex_ledger()
    for h in (0, 1):
        desk.write_books(h)
        _spoil(lambda doc: doc.update(equity_usd=110_000.0, cum_idle_yield_usd=20.0))(ledger)
        before = desk.tick_fund(h)
    ledger.with_name("ticks.parquet").unlink()
    desk.write_books(2)
    _spoil(lambda doc: (GOES_ON[sign](doc), doc.update(equity_usd=104_500.0)))(ledger)
    lost = 0.05 * before["sleeve_allocations_usd"][CEX]
    assert lost > 1_000.0
    assert desk.watch("autopilot", 2.01)["since_tick_usd"][CEX] == pytest.approx(-lost, rel=0.01)
    after = desk.tick_fund(2)
    assert after["sleeve_cum_pnl_usd"][CEX] - before["sleeve_cum_pnl_usd"][CEX] == pytest.approx(-lost, rel=0.01)
    assert after["risk_telemetry"]["loss_budget"]["mode"] == "freeze"


# --------------------------------------------------------------------------- a book that stopped ticking


def test_a_held_book_that_stopped_ticking_is_marked_and_the_doctor_shows_it(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime.fromtimestamp((T0 + 6 * HOUR_MS + 2 * MIN_MS) / 1000, tz=tz)

    def gaps(h: int, *, overview: dict[str, Any] | None = None) -> dict[str, str]:
        return find_data_gaps(desk.root, overview, now_ms=T0 + h * HOUR_MS + 2 * MIN_MS, has_trades=True)

    for h in range(3):
        desk.write_books(h)
        assert "stale_books" not in desk.tick_fund(h)["risk_telemetry"]
    desk.write_cex(5, exit_only=True)  # the carry risk monitor keeps the file fresh while the book itself is down
    before = desk.state()
    state = desk.tick_fund(6)
    assert state["risk_telemetry"]["stale_books"] == {
        CEX: {"last_tick_ms": T0 + 2 * HOUR_MS, "age_hours": 4.0},
        SHOCK: {"last_tick_ms": T0 + 2 * HOUR_MS, "age_hours": 4.0},
    }
    for name in (CEX, SHOCK):  # a mark, not a decision
        assert _weight(state, name) == pytest.approx(_weight(before, name), abs=1e-4)
    assert {name: gaps(6)[name] for name in (CEX, SHOCK)} == {CEX: "4.0h old", SHOCK: "4.0h old"}
    assert gaps(6, overview=collect_dashboard_payload(desk.root))[CEX] == "4.0h old"
    monkeypatch.setattr(reconciliation, "datetime", Clock)
    row = next(c for c in reconciliation.build_doctor_diagnostics_payload(desk.root)["checks"] if c["check_id"] == "DATA_FRESHNESS")
    assert row["status"] == "WARN" and {CEX, SHOCK} <= set(row["affected_strategies"])
    desk.write_books(7)
    assert not {CEX, SHOCK} & set(gaps(7))  # the books are back before the fund's next tick
    assert "stale_books" not in desk.tick_fund(7)["risk_telemetry"]


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ({"a": 90.0, "b": 60.0}, {"a": 60.0, "b": 40.0, "lost": 50.0}),
        ({"a": 30.0, "b": 20.0, "lost": 0.0}, {"a": 30.0, "b": 20.0, "lost": 50.0}),
    ],
    ids=["over the cap", "inside it"],
)
def test_the_overlay_of_a_lost_book_counts_against_the_cap(target: dict[str, float], expected: dict[str, float]) -> None:
    kept = overlay_settlement._around_frozen(target, {"a": 80.0, "lost": 50.0}, {"lost"}, cap_usd=150.0)
    assert kept == pytest.approx(expected)
    assert overlay_settlement._around_frozen(target, {"a": 80.0, "lost": 50.0}, (), cap_usd=150.0) == target
