"""P&L of each Yield Stack lot: kept tick by tick, and rebuilt once from the hourly archive for older lots."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
import shutil
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_allocation_archive
from hl_quant.common.io import write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio import yield_lot_pnl as lots_mod
from hl_quant.portfolio.fund_positions import yield_stack_rows
from hl_quant.portfolio.issuer_peg import IssuerPegs
from hl_quant.portfolio.open_leg_pnl import LEDGER_KEY, accrue_open_leg_pnl
from hl_quant.portfolio.yield_lot_pnl import STACK_KEY, SLEEVE, seed_lot_pnl
from hl_quant.portfolio.yield_stack_mix import (
    MS_PER_DAY,
    InstrumentQuote,
    YieldStackMix,
    YieldStackSwitchPolicy,
    pt_price,
    resolve_held_mix,
)
from tests.test_yield_stack_held_mix import _run, _seed_fund

HOUR_MS = 3_600_000
T0 = 1_797_714_772_251  # 2026-12-19 21:12:52 UTC
PT, PT_SHORT, FLOATING = "Pendle PT-sUSDx (Ethereum)", "Pendle PT-siUSD (Ethereum)", "Liminal Basis (LIMUSD, Unlevered)"
POLICY = YieldStackSwitchPolicy()


def _quotes(now_ms: int, hour: float, extra: dict[str, float] | None = None) -> dict[str, InstrumentQuote]:
    """The market of one hour: yields wander, days to maturity run down."""
    wave = math.sin(hour / 5.0)
    rows = {
        PT: ("axis", 12.6 + 0.8 * wave, True, 95.0),
        PT_SHORT: ("infinifi", 8.0 - 0.6 * wave, True, 18.0),
        FLOATING: ("liminal", 10.2 + 0.3 * wave, False, None),
    }
    rows |= {name: ("tori", apr, True, 45.0) for name, apr in (extra or {}).items()}
    passed = (now_ms - T0) / MS_PER_DAY
    return {  # the scanner names whole days
        name: InstrumentQuote(name, group, apr, fixed, "Ethereum", None if days is None else float(round(days - passed)))
        for name, (group, apr, fixed, days) in rows.items()
    }


class Fund:
    """The live fund reduced to its stack: the real ``resolve_held_mix``, ledger, tick journal and archive."""

    def __init__(self, root: Path, *, usd: float = 100_000.0, keep_ledger: bool = True) -> None:
        self.root = root
        self.dir = portfolio_store(root).root
        self.usd = usd
        self.keep_ledger = keep_ledger
        self.state: dict[str, Any] = {"sleeve_allocations_usd": {SLEEVE: usd}}
        self.ticks: list[dict[str, Any]] = []
        self.prev_ms = 0
        self.now = T0

    def tick(self, target: dict[str, float], *, flow_usd: float = 0.0, archive: bool = True, paused: bool = False, minutes: int = 60, **kw: Any) -> YieldStackMix | None:
        """One fund tick; the next one comes in ``minutes``."""
        now = self.now
        quotes = kw.pop("quotes", None) or _quotes(now, self.hour)
        held = self.state.get("yield_stack_held_mix") or {}
        mix = None
        earned = 0.0
        if paused:
            self.state["risk_telemetry"] = {"yield_stack_mix": None}  # as ``fund_checkpoint`` writes it
        else:
            aprs = {q.group: q.apr_pct for q in quotes.values()}
            mix = resolve_held_mix(
                target_fractions=target, target_apr_pct=11.0, protocol_aprs=aprs, tier0_apr_pct=5.0,
                protocol_cap=kw.pop("cap", lambda _p: 1.0), alloc_weight=0.4, alloc_usd=self.usd, held_fractions=held, policy=POLICY,
                quotes=quotes, held_lots=self.state.get("yield_stack_held_lots"), now_ms=now, prev_ms=self.prev_ms,
                accrual_hours=(now - self.prev_ms) / HOUR_MS if self.prev_ms else 0.0, **kw,
            )
            earned = self.usd * mix.period_return - mix.switch_cost_usd
            self.state["cum_yield_stack_switch_cost_usd"] = self.state.get("cum_yield_stack_switch_cost_usd", 0.0) + mix.switch_cost_usd
            self.state |= {
                "yield_stack_held_mix": dict(mix.fractions), "yield_stack_held_lots": {p: dict(v) for p, v in mix.lots.items()},
                "risk_telemetry": {"yield_stack_mix": mix.diagnostics()},
            }
        self.usd += earned + flow_usd
        self.state |= {"sleeve_allocations_usd": {SLEEVE: self.usd}, "last_tick_ms": now}
        if self.keep_ledger:
            self.state[LEDGER_KEY] = accrue_open_leg_pnl(
                self.state, data_root=self.root, fund_dir=self.dir, prev_ms=self.prev_ms, now_ms=now, stack=mix, stack_policy=POLICY
            )
        self.ticks.append({"tick_ms": now, "equity_usd": 250_000.0, "yield_stack_pnl_usd": round(earned, 6)})
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.dir / "state.json", self.state)
        if archive:
            snap = {"observed_ms": now + 6 * 60_000, "autopilot": {k: self.state[k] for k in hl_allocation_archive.AUTOPILOT_FIELDS if k in self.state}}
            path = self.root / lots_mod.ARCHIVE_DIR / "snapshots" / f"{pd.Timestamp(now, unit='ms').strftime('%Y-%m-%d')}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap) + "\n")
        self.prev_ms, self.now = now, now + minutes * 60_000
        return mix

    @property
    def hour(self) -> float:
        return (self.now - T0) / HOUR_MS

    def journal(self) -> None:
        pd.DataFrame(self.ticks).to_parquet(self.dir / "ticks.parquet")

    @property
    def lots(self) -> dict[str, Any]:
        return self.state[LEDGER_KEY][STACK_KEY]

    def seed(self, now_ms: int | None = None) -> dict[str, Any]:
        """The ledger as a fund without one rebuilds it on its next tick."""
        self.journal()
        return seed_lot_pnl(self.state, data_root=self.root, fund_dir=self.dir, policy=POLICY, now_ms=now_ms or self.prev_ms)


TARGET = {"axis": 0.5, "infinifi": 0.1, "liminal": 0.4}


def test_the_lots_add_up_to_what_the_fund_booked_for_the_sleeve(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    start = fund.usd
    for hour in range(72):
        fund.tick(TARGET, flow_usd=5_000.0 if hour == 30 else -8_000.0 if hour == 50 else 0.0)
    total = sum(entry["pnl"][0] for entry in fund.lots.values())
    assert total == pytest.approx(fund.usd - start + 3_000.0, abs=0.02)  # money the fund moved is not P&L
    assert {g: e["opened_ms"] for g, e in fund.lots.items()} == dict.fromkeys(TARGET, T0)
    # A floating lot has no mark; a PT's mark is what its P&L has on top of the accrual.
    net, carry, cost = fund.lots["liminal"]["pnl"]
    assert net == carry and cost == 0.0
    assert fund.lots["axis"]["pnl"][0] != pytest.approx(fund.lots["axis"]["pnl"][1], abs=1.0)


def test_a_pt_lot_earns_its_price_change_since_the_purchase(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(49):
        fund.tick({"axis": 1.0})
    lot = fund.state["yield_stack_held_lots"]["axis"]
    years = [(lot["maturity_ms"] - ms) / (365.0 * MS_PER_DAY) for ms in (T0, T0 + 48 * HOUR_MS)]
    expected = 100_000.0 * (pt_price(lot["mark_apr_pct"], years[1]) / pt_price(lot["entry_apr_pct"], years[0]) - 1.0)
    assert fund.lots["axis"]["pnl"][0] == pytest.approx(expected, abs=0.05)


def test_the_archive_rebuilds_the_same_ledger_a_running_fund_keeps(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(60):  # crosses two UTC midnights
        fund.tick(TARGET)
    kept = fund.lots
    # The archive has the tick being booked only after it: rebuild as of the last tick, from the 59 before it.
    seeded = fund.seed()
    assert {g: e["opened_ms"] for g, e in seeded.items()} == dict.fromkeys(TARGET, T0)
    for group, entry in seeded.items():
        assert entry["pnl"] == pytest.approx(kept[group]["pnl"], abs=0.02), group


def test_ticks_the_archive_missed_do_not_break_the_rebuild(tmp_path: Path) -> None:
    """The live fund in December: the archive missed the purchase itself and 30 extra ticks between its runs."""
    fund = Fund(tmp_path)
    fund.tick({}, paused=True)  # money is in the stack, and the build of that hour wrote no mix
    fund.tick(TARGET, archive=False, minutes=28)
    bought = fund.prev_ms
    for hour in range(40):
        extra = hour % 5 == 0
        fund.tick(TARGET, archive=not extra, minutes=20 if extra else 60, flow_usd=400.0 if extra else 0.0)
    fund.ticks[2]["yield_stack_pnl_usd"] = None  # the journal had no such column yet
    seeded = fund.seed()
    assert {e["opened_ms"] for e in seeded.values()} == {bought} == {e["opened_ms"] for e in fund.lots.values()}
    for group, entry in seeded.items():
        assert entry["pnl"] == pytest.approx(fund.lots[group]["pnl"], abs=0.1), group


def test_a_trade_the_archive_missed_leaves_the_past_unknown(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for hour in range(30):
        cap = (lambda p: 0.1 if p == "axis" else 1.0) if hour == 12 else (lambda _p: 1.0)
        fund.tick(TARGET, cap=cap, archive=hour != 12, minutes=20 if hour == 12 else 60)
    assert fund.lots["axis"]["pnl"][2] > 25.0
    assert [e["pnl"] for e in fund.seed().values()] == [None] * 3


def test_the_real_archive_line_has_what_the_rebuild_reads(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(3):
        fund.tick(TARGET, archive=False)
        snap = hl_allocation_archive.build_snapshot(tmp_path, now_ms=fund.prev_ms + 6 * 60_000, info=None)
        assert hl_allocation_archive.append_snapshot(tmp_path, snap)
    fund.tick(TARGET, archive=False)
    assert hl_allocation_archive.ARCHIVE_DIR == lots_mod.ARCHIVE_DIR
    seeded = fund.seed()
    assert all(entry["pnl"] is not None for entry in seeded.values())


def _drop_hours(fund: Fund, first: int, last: int) -> None:
    for path in (fund.root / lots_mod.ARCHIVE_DIR / "snapshots").glob("*.jsonl"):
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        kept = [r for r in lines if not first <= (r["autopilot"]["last_tick_ms"] - T0) // HOUR_MS <= last]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept))


def _booked_differently(fund: Fund) -> None:
    for row in fund.ticks[10:]:
        row["yield_stack_pnl_usd"] += 0.5


def _no_booked_column(fund: Fund) -> None:
    for row in fund.ticks:
        del row["yield_stack_pnl_usd"]


@pytest.mark.parametrize(
    "damage",
    [lambda f: _drop_hours(f, 20, 24), lambda f: _drop_hours(f, 0, 0), _booked_differently, _no_booked_column],
    ids=["hole", "starts_after_the_purchase", "disagrees_with_the_fund", "nothing_to_check_against"],
)
def test_a_past_that_cannot_be_checked_stays_unknown(tmp_path: Path, damage: Callable[[Fund], None]) -> None:
    fund = Fund(tmp_path)
    for _hour in range(40):
        fund.tick(TARGET)
    damage(fund)
    assert [entry["pnl"] for entry in fund.seed().values()] == [None, None, None]


def test_an_unknown_lot_stays_unknown_and_the_next_one_is_counted(tmp_path: Path) -> None:
    fund = Fund(tmp_path, keep_ledger=False)
    for _hour in range(5):
        fund.tick({"axis": 0.6, "liminal": 0.4}, archive=False)
    fund.keep_ledger = True
    fund.journal()
    fund.tick({"axis": 0.6, "liminal": 0.4}, archive=False)
    assert fund.lots["axis"]["pnl"] is None
    fund.tick({"axis": 0.6, "liminal": 0.4}, archive=False)
    assert fund.lots["axis"]["pnl"] is None
    fund.state["yield_stack_held_mix"].pop("liminal")  # the lot is gone; its cash buys a new one
    quotes = _quotes(fund.now, fund.hour, {"Pendle PT-strUSD (Monad)": 14.0})
    mix = fund.tick({"axis": 0.6, "tori": 0.4}, archive=False, quotes=quotes)
    assert mix is not None and mix.reason == "cash_entry(tori)"
    net, carry, cost = fund.lots["tori"]["pnl"]
    assert (net, carry, cost) == pytest.approx((-mix.switch_cost_usd, 0.0, mix.switch_cost_usd), abs=1e-3) and cost > 0.0
    assert fund.lots["tori"]["opened_ms"] == fund.prev_ms and fund.lots["axis"]["pnl"] is None


def test_a_cap_trim_is_paid_by_the_lot_it_sells(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(3):
        fund.tick(TARGET)
    before = {g: list(e["pnl"]) for g, e in fund.lots.items()}
    now = fund.now
    quotes = _quotes(now, fund.hour)
    held = dict(fund.state["yield_stack_held_mix"])
    mix = resolve_held_mix(
        target_fractions=TARGET, target_apr_pct=11.0, protocol_aprs={q.group: q.apr_pct for q in quotes.values()}, tier0_apr_pct=5.0,
        protocol_cap=lambda p: 0.1 if p == "axis" else 1.0, alloc_weight=0.4, alloc_usd=fund.usd, held_fractions=held, policy=POLICY,
        quotes=quotes, held_lots=fund.state["yield_stack_held_lots"], now_ms=now, prev_ms=fund.prev_ms, accrual_hours=1.0,
    )
    assert mix.reason == "forced_cap(axis)" and mix.switch_cost_usd > 0.0
    state = fund.state | {"yield_stack_held_mix": dict(mix.fractions), "yield_stack_held_lots": mix.lots}
    after = lots_mod.accrue_lot_pnl(fund.lots, state, mix, policy=POLICY, now_ms=now)
    assert after["axis"]["pnl"][2] == pytest.approx(mix.switch_cost_usd, abs=1e-3)
    assert [after[g]["pnl"][2] for g in ("infinifi", "liminal")] == [0.0, 0.0]
    earned = sum(after[g]["pnl"][0] - before[g][0] for g in before)
    assert earned == pytest.approx(fund.usd * mix.period_return - mix.switch_cost_usd, abs=1e-3)


@pytest.mark.parametrize("trade_hour", [12, 29], ids=["earlier", "on_the_rebuilding_tick"])
def test_the_rebuild_charges_a_lot_for_trades_after_its_purchase(tmp_path: Path, trade_hour: int) -> None:
    """A lot trimmed at a cost before the upgrade: the archive must give the same net as a running ledger."""
    fund = Fund(tmp_path)
    for hour in range(30):
        mix = fund.tick(TARGET, cap=(lambda p: 0.1 if p == "axis" else 1.0) if hour == trade_hour else (lambda _p: 1.0))
        assert mix is not None and (mix.reason == "forced_cap(axis)") == (hour == trade_hour)
    kept = fund.lots
    assert kept["axis"]["pnl"][2] > 25.0 and kept["liminal"]["pnl"][2] == 0.0
    for group, entry in fund.seed().items():
        assert entry["opened_ms"] == T0 and entry["pnl"] == pytest.approx(kept[group]["pnl"], abs=0.05), group


@pytest.mark.parametrize("paused_hour", [12, 28], ids=["earlier", "last_archived"])
def test_a_pause_of_the_reserve_is_not_a_new_purchase(tmp_path: Path, paused_hour: int) -> None:
    """The archive has no mix for a paused tick, but the lots stay: their past is unknown, not cut off there."""
    fund = Fund(tmp_path)
    for hour in range(30):
        fund.tick(TARGET, paused=hour == paused_hour)
    assert {e["opened_ms"] for e in fund.lots.values()} == {T0}
    assert [(e["opened_ms"], e["pnl"]) for e in fund.seed().values()] == [(None, None)] * 3


def test_a_stack_the_fund_had_left_is_a_new_purchase(tmp_path: Path) -> None:
    """The opposite case: an archived tick without money in the stack does end the previous lots."""
    fund = Fund(tmp_path)
    for _hour in range(6):
        fund.tick(TARGET)
    fund.usd = 0.0
    fund.state |= {"yield_stack_held_mix": {}, "yield_stack_held_lots": {}}
    fund.tick(TARGET, paused=True)
    fund.usd = 100_000.0
    for _hour in range(10):
        fund.tick(TARGET)
    bought = {e["opened_ms"] for e in fund.lots.values()}
    assert bought == {T0 + 7 * HOUR_MS}
    for group, entry in fund.seed().items():
        assert entry["opened_ms"] in bought and entry["pnl"] == pytest.approx(fund.lots[group]["pnl"], abs=0.02)


def test_a_reserve_on_hold_earns_nothing_and_keeps_the_ledger(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(3):
        fund.tick(TARGET)
    before = fund.lots
    fund.tick(TARGET, paused=True)
    assert fund.lots == before


def test_a_depeg_is_in_the_lots_pnl(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(3):
        fund.tick(TARGET)
    before = fund.lots["axis"]["pnl"][0]
    fund.tick(TARGET, pegs=IssuerPegs(marks={"axis": 0.98}))
    assert fund.lots["axis"]["pnl"][0] - before == pytest.approx(-0.02 * 50_000.0, abs=60.0)
    assert fund.seed()["axis"]["pnl"][0] == pytest.approx(fund.lots["axis"]["pnl"][0], abs=0.02)


def test_a_virtual_portfolio_does_not_take_the_live_funds_history(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(5):
        fund.tick(TARGET)
    fund.journal()
    virtual = tmp_path / "hl_portfolios" / "evidence"
    virtual.mkdir(parents=True)
    shutil.copy(fund.dir / "ticks.parquet", virtual / "ticks.parquet")  # even when its journal happens to agree
    seeded = seed_lot_pnl(fund.state, data_root=tmp_path, fund_dir=virtual, policy=POLICY, now_ms=fund.prev_ms)
    assert [entry["pnl"] for entry in seeded.values()] == [None, None, None]


def test_the_fund_page_rows_carry_the_lots_pnl(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    for _hour in range(25):
        fund.tick(TARGET)
    kw: dict[str, Any] = {"stack_apr_pct": 11.0, "tier0_apr_pct": 5.0, "exit_cost_bps": 15.0, "blocked": False}
    rows = {r["symbol"]: r for r in yield_stack_rows(fund.state, fund.usd, now_ms=fund.prev_ms, **kw)}
    for group, name in (("axis", PT), ("infinifi", PT_SHORT), ("liminal", FLOATING)):
        net, carry, cost = fund.lots[group]["pnl"]
        row = rows[name]
        assert (row["net_pnl_usd"], row["earned_carry_usd"]) == (net, carry) and row["hours_held"] == 24.0
        assert row["earned_carry_usd"] + row["basis_mtm_usd"] - cost == pytest.approx(row["net_pnl_usd"])
    # A state from before the ledger, or a lot the ledger does not describe: unknown, not zero.
    old = {k: v for k, v in fund.state.items() if k != LEDGER_KEY}
    assert all(r["net_pnl_usd"] is None and r["hours_held"] is None for r in yield_stack_rows(old, fund.usd, now_ms=fund.prev_ms, **kw))
    fund.state["yield_stack_held_lots"]["axis"]["maturity_ms"] += 30 * MS_PER_DAY
    rolled = {r["symbol"]: r["net_pnl_usd"] for r in yield_stack_rows(fund.state, fund.usd, now_ms=fund.prev_ms, **kw)}
    assert rolled[PT] is None and rolled[FLOATING] is not None


def test_the_fund_tick_passes_each_lots_earnings_to_the_ledger(tmp_path: Path) -> None:
    """Through the whole Autopilot tick: the lots' P&L is the P&L the tick books for the sleeve."""
    now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    state_dir = _seed_fund(data_root, now, with_liminal=True)
    first = _run(data_root, state_dir, now)
    # The fund held its lots before the ledger and has no archive: their past is unknown, not zero.
    assert {e["pnl"] is None for e in first[LEDGER_KEY][STACK_KEY].values()} == {True} and len(first[LEDGER_KEY][STACK_KEY]) == 3
    saved = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    for entry in saved[LEDGER_KEY][STACK_KEY].values():
        entry |= {"opened_ms": now, "pnl": [0.0, 0.0, 0.0]}
    write_json_atomic(state_dir / "state.json", saved)

    second = _run(data_root, state_dir, now + HOUR_MS)

    booked = second["sleeve_cum_pnl_usd"][SLEEVE] - first["sleeve_cum_pnl_usd"][SLEEVE]
    assert booked > 0.1
    assert sum(e["pnl"][0] for e in second[LEDGER_KEY][STACK_KEY].values()) == pytest.approx(booked, abs=1e-3)
