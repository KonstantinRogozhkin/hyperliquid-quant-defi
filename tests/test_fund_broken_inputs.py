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

import pytest

from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import PortfolioSpec, load_portfolio_specs, primary_policy
from hl_quant.autopilot.risk_budget import AllocationBudget, FixedTargetPolicy, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics import reconciliation
from hl_quant.diagnostics.data_gaps import find_data_gaps
from hl_quant.domain.strategy_registry import allocator_tick_dirs
from hl_quant.hl_cex_dex_paper import CexDexPaperConfig, run_cex_dex_paper_tick
from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload
from hl_quant.hl_xs_funding_shock_paper import run_xs_funding_shock_paper_tick
from tests.test_audit_dec24_allocator import CFG, HOUR_MS, MIN_MS, NAV, RESERVE, ROOT, _reserve_inputs
from tests.test_cex_dex_paper import _deep_book, _q
from tests.test_hl_xsec_alpha_paper import _make_synthetic_market

T0 = 1_796_256_000_000  # 2026-12-03 00:00 UTC
CEX, SHOCK = "cex_dex_paper", "xs_funding_shock_paper"
XS_MARKET = _make_synthetic_market(
    now_ms=T0,
    shock_last_24h={"SOL": 0.18, "HYPE": 0.14, "SUI": -0.16, "NEAR": -0.12},
    funding_shock_last_8h={"SOL": 1e-4, "HYPE": 8e-5, "SUI": -1e-4, "NEAR": -8e-5},
)
MIDS = {coin: row["mark_px"] for coin, row in XS_MARKET[0].items()}
VIRTUAL = "v5_dec30_control"


class Desk:
    """Two books and the funds that hold them. Hour ``h``: the books tick at :00, the funds at :01."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.specs = {spec.id: spec for spec in load_portfolio_specs(ROOT / "config")}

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

    def market(self) -> dict[str, Any]:
        return {"closes": {"BTC": [100.0] * 75}, "mids": dict(MIDS), "funding": {}, "btc_dvol": 50.0}

    def tick_fund(self, h: int) -> dict[str, Any]:
        now = T0 + h * HOUR_MS + MIN_MS
        _reserve_inputs(self.root, now)
        return run_autopilot_tick(
            data_root=self.root, cfg=CFG, now_ms=now, risk_policy=primary_policy(ROOT / "config"), market_snapshot=self.market()
        )["state"]

    def tick_virtual(self, h: int, *ids: str) -> dict[str, Any]:
        now = T0 + h * HOUR_MS + MIN_MS
        _reserve_inputs(self.root, now)
        specs: list[PortfolioSpec] = [self.specs[pid] for pid in ids]
        return run_portfolio_ticks(self.root, CFG, self.market(), specs, now_ms=now)

    def tick(self, pid: str, h: int) -> dict[str, Any]:
        if pid == "autopilot":
            return self.tick_fund(h)
        assert self.tick_virtual(h, pid)[pid]["status"] == "ok"
        return self.state(pid)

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


# --------------------------------------------------------------------------- the book of a funded sleeve is gone


def _files(root: Path, pid: str) -> dict[str, bytes]:
    store = portfolio_store(root, pid).root
    return {name: (store / name).read_bytes() for name in ("state.json", "ticks.parquet")}


def test_the_fund_does_not_sell_a_book_whose_file_is_missing(desk: Desk) -> None:
    desk.write_books(0)
    held = _weight(desk.tick_fund(0), CEX)
    assert held > 0.05
    before = _files(desk.root, "autopilot")
    desk.write_books(1)
    ledger = desk.cex_ledger()
    ledger.rename(ledger.with_suffix(".lost"))
    with pytest.raises(ValueError, match=CEX):
        desk.tick_fund(1)
    assert _files(desk.root, "autopilot") == before
    ledger.with_suffix(".lost").rename(ledger)
    after = desk.tick_fund(1)
    assert _weight(after, CEX) == pytest.approx(held, abs=1e-4)
    assert after["cum_rebalance_cost_usd"] == json.loads(before["state.json"])["cum_rebalance_cost_usd"]
    assert after["sleeve_cum_pnl_usd"][CEX] > 0.0  # the interval's P&L is kept


def test_a_missing_book_stops_only_the_portfolios_that_hold_it(desk: Desk) -> None:
    """``trial_a`` is the control arm without a risk policy."""
    holders, others = (VIRTUAL, "trial_a"), ("no_cex",)
    spec = desk.specs[VIRTUAL]
    assert isinstance(spec.policy, VolTargetSharpePolicy)
    allowed = tuple(name for name in spec.policy.selection.allowed if name != CEX)
    policy = replace(spec.policy, selection=replace(spec.policy.selection, allowed=allowed))
    desk.specs["no_cex"] = replace(spec, id="no_cex", policy=policy)
    desk.write_books(0)
    assert {r["status"] for r in desk.tick_virtual(0, *holders, *others).values()} == {"ok"}
    held = {pid: _weight(desk.state(pid), CEX) for pid in (*holders, *others)}
    assert all(held[pid] > 0.05 for pid in holders) and all(held[pid] == 0.0 for pid in others)
    before = {pid: _files(desk.root, pid) for pid in holders}
    desk.write_books(1)
    ledger = desk.cex_ledger()
    ledger.rename(ledger.with_suffix(".lost"))
    result = desk.tick_virtual(1, *holders, *others)
    assert {pid: r["status"] for pid, r in result.items()} == {**dict.fromkeys(holders, "failed"), **dict.fromkeys(others, "ok")}
    assert {pid: _files(desk.root, pid) for pid in holders} == before
    ledger.with_suffix(".lost").rename(ledger)
    desk.write_books(2)
    assert {r["status"] for r in desk.tick_virtual(2, *holders, *others).values()} == {"ok"}
    for pid in holders:
        assert _weight(desk.state(pid), CEX) == pytest.approx(held[pid], abs=0.002), pid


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


# --------------------------------------------------------------------------- a book without its own equity


NO_EQUITY: list[Callable[[dict[str, Any]], Any]] = [
    lambda doc: doc.update(equity=doc.pop("equity_usd")),
    lambda doc: doc.update(equity_usd=float("nan")),
    lambda doc: doc.update(equity_usd=None),
    lambda doc: doc.update(equity_usd="n/a"),
]


@pytest.mark.parametrize("spoil", NO_EQUITY, ids=["renamed", "nan", "null", "text"])
def test_a_funded_book_without_equity_stops_the_tick_instead_of_being_worth_100k(
    desk: Desk, spoil: Callable[[dict[str, Any]], Any]
) -> None:
    desk.write_books(0)
    held = _weight(desk.tick_fund(0), CEX)
    before = _files(desk.root, "autopilot")
    desk.write_books(1)
    ledger = desk.cex_ledger()
    written = ledger.read_text(encoding="utf-8")
    doc = json.loads(written)
    spoil(doc)
    ledger.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=CEX):
        desk.tick_fund(1)
    assert _files(desk.root, "autopilot") == before
    ledger.write_text(written, encoding="utf-8")
    assert _weight(desk.tick_fund(1), CEX) == pytest.approx(held, abs=1e-4)


def test_an_unfunded_book_without_equity_is_left_out_and_a_new_one_waits(desk: Desk) -> None:
    desk.write_books(0)
    ledger = desk.cex_ledger()
    doc = json.loads(ledger.read_text(encoding="utf-8"))
    NO_EQUITY[0](doc)
    ledger.write_text(json.dumps(doc), encoding="utf-8")
    first = desk.tick_fund(0)
    assert _weight(first, CEX) == 0.0 and _weight(first, SHOCK) > 0.02
    assert "micro_alpha_paper" not in collect_desk_sleeve_metrics(desk.root)  # never ticked: no file, no record
    shutil.rmtree(ledger.parent)  # the book starts again from its first tick
    desk.write_books(13)
    assert desk.tick_fund(13)["target_weights"][CEX] == pytest.approx(0.05)  # the incubation weight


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
