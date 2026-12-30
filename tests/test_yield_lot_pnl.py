"""P&L of each Yield Stack lot: kept tick by tick, and rebuilt once from the hourly archive for older lots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_allocation_archive
from hl_quant.autopilot import reserve_guard as guard
from hl_quant.autopilot.risk_budget import PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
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
    pt_loop_apr_pct,
    pt_price,
    resolve_held_mix,
)
from tests.test_yield_stack_held_mix import _cfg, _run, _seed_fund

HOUR_MS = 3_600_000
T0 = 1_797_714_772_251  # 2026-12-19 21:12:52 UTC
PT, PT_SHORT, FLOATING = "Pendle PT-sUSDx (Ethereum)", "Pendle PT-siUSD (Ethereum)", "Liminal Basis (LIMUSD, Unlevered)"
PT_LOOP = "Pendle PT-sUSDx Loop 2x (Ethereum)"
POLICY = YieldStackSwitchPolicy()


def _quotes(now_ms: int, hour: float, extra: dict[str, float] | None = None, *, loop: str = "") -> dict[str, InstrumentQuote]:
    """The market of one hour: yields wander, days to maturity run down.

    ``loop``: the 2x loop on the first PT is ``open`` to new money, or its loan market is ``unverified``.
    """
    wave = math.sin(hour / 5.0)
    rows = {
        PT: ("axis", 12.6 + 0.8 * wave, True, 95.0),
        PT_SHORT: ("infinifi", 8.0 - 0.6 * wave, True, 18.0),
        FLOATING: ("liminal", 10.2 + 0.3 * wave, False, None),
    }
    rows |= {name: ("tori", apr, True, 45.0) for name, apr in (extra or {}).items()}
    passed = (now_ms - T0) / MS_PER_DAY
    quotes = {  # the scanner names whole days
        name: InstrumentQuote(name, group, apr, fixed, "Ethereum", None if days is None else float(round(days - passed)))
        for name, (group, apr, fixed, days) in rows.items()
    }
    if loop:
        quotes[PT_LOOP] = replace(
            quotes[PT], instrument_id=PT_LOOP, apr_pct=pt_loop_apr_pct(quotes[PT].apr_pct, 5.0, 2.0), borrow_apr_pct=5.0,
            tradable=loop == "open", unverified_borrow=loop == "unverified",
        )
    return quotes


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
                self.state, data_root=self.root, fund_dir=self.dir, prev_ms=self.prev_ms, now_ms=now, stack=mix, stack_policy=POLICY, archived=True,
            )
        self.ticks.append({"tick_ms": now, "equity_usd": 250_000.0, "yield_stack_pnl_usd": round(earned, 6)})
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.dir / "state.json", self.state)
        if archive:
            self.archive(self.state)
        self.prev_ms, self.now = now, now + minutes * 60_000
        return mix

    def archive(self, state: dict[str, Any]) -> None:
        now = state["last_tick_ms"]
        snap = {"observed_ms": now + 6 * 60_000, "autopilot": {k: state[k] for k in hl_allocation_archive.AUTOPILOT_FIELDS if k in state}}
        path = self.root / lots_mod.ARCHIVE_DIR / "snapshots" / f"{pd.Timestamp(now, unit='ms').strftime('%Y-%m-%d')}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap) + "\n")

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
        return seed_lot_pnl(self.state, data_root=self.root, fund_dir=self.dir, archived=True, policy=POLICY, now_ms=now_ms or self.prev_ms)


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


def _december(fund: Fund, hours: int = 90, unlevered_at: int = 42, purchase: str = "missed") -> tuple[int, int]:
    """The live fund's first days: a purchase the archive missed, one lot as a 2x loop, then without its leverage.

    ``purchase``: what the archive has of that tick, ``missed``, ``silent`` (money, but no word of the lots) or ``kept``.

    Returns the ticks of the purchase and of the deleverage.
    """
    fund.tick({}, paused=True)  # money is in the stack, and the build of that hour wrote no mix
    fund.tick(TARGET, archive=purchase == "kept", minutes=28, quotes=_quotes(fund.now, fund.hour, loop="open"))
    if purchase == "silent":
        fund.archive({**fund.state, "risk_telemetry": {"yield_stack_mix": None}})
    bought, unlevered = fund.prev_ms, 0
    assert fund.state["yield_stack_held_lots"]["axis"]["instrument"] == PT_LOOP
    for hour in range(hours):
        extra = hour % 9 == 4
        loop = "open" if hour < unlevered_at else "unverified"
        fund.tick(TARGET, archive=not extra, minutes=20 if extra else 60, quotes=_quotes(fund.now, fund.hour, loop=loop))
        if hour == unlevered_at:
            unlevered = fund.prev_ms
            assert fund.state["yield_stack_held_lots"]["axis"]["instrument"] == PT
    for row in fund.ticks[: unlevered_at // 2]:
        row["yield_stack_pnl_usd"] = None  # the journal had no such column yet
    return bought, unlevered


@pytest.mark.parametrize("purchase", ["missed", "silent", "kept"])
def test_a_loop_that_lost_its_leverage_is_counted_from_that_tick(tmp_path: Path, purchase: str) -> None:
    fund = Fund(tmp_path)
    bought, unlevered = _december(fund, purchase=purchase)
    seeded = fund.seed()
    assert {g: e["opened_ms"] for g, e in seeded.items()} == {"axis": unlevered, "infinifi": bought, "liminal": bought}
    for group, entry in seeded.items():
        assert entry["opened_ms"] == fund.lots[group]["opened_ms"], group
        assert entry["pnl"] == pytest.approx(fund.lots[group]["pnl"], abs=0.1), group


def test_a_missed_deleverage_starts_the_lot_at_the_next_archived_tick(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    _bought, unlevered = _december(fund, unlevered_at=40)  # an extra tick between two runs of the archive
    seeded, kept = fund.seed()["axis"], fund.lots["axis"]
    assert kept["opened_ms"] == unlevered and seeded["opened_ms"] == unlevered + 20 * 60_000
    assert seeded["pnl"] == pytest.approx(kept["pnl"], abs=15.0)  # the price moved on that tick, and only it is lost


def test_while_a_loop_is_held_there_is_nothing_to_confirm_the_other_lots_with(tmp_path: Path) -> None:
    """The fund books one figure for the sleeve, and the archive does not price a loop: it may work out later."""
    fund = Fund(tmp_path)
    _december(fund, hours=30)
    assert [(e["pnl"], e["why"]) for e in fund.seed().values()] == [(None, "unconfirmed")] * 3


@pytest.mark.parametrize("loop", ["", "open"], ids=["plain_pt", "loop"])
def test_a_lot_bought_later_with_the_cash_of_another(tmp_path: Path, loop: str) -> None:
    """Its past starts at that tick and carries the cost of the trade; a loop is unknown, and it alone."""
    fund = Fund(tmp_path)
    for _hour in range(10):
        fund.tick({"infinifi": 0.6, "liminal": 0.4})
    fund.state["yield_stack_held_mix"].pop("infinifi")
    bought = fund.now
    for _hour in range(6):
        fund.tick({"axis": 0.6, "liminal": 0.4}, quotes=_quotes(fund.now, fund.hour, loop=loop))
    seeded = fund.seed()
    assert seeded["liminal"]["opened_ms"] == T0
    assert seeded["liminal"]["pnl"] == pytest.approx(fund.lots["liminal"]["pnl"], abs=0.05)
    assert fund.lots["axis"]["opened_ms"] == bought and fund.lots["axis"]["pnl"][2] > 10.0
    if loop:
        assert (seeded["axis"]["instrument"], seeded["axis"]["pnl"], seeded["axis"]["why"]) == (PT_LOOP, None, "pt_loop")
    else:
        assert seeded["axis"]["opened_ms"] == bought
        assert seeded["axis"]["pnl"] == pytest.approx(fund.lots["axis"]["pnl"], abs=0.05)


def _forget(fund: Fund, **why: str) -> None:
    """The ledger as #555 left it on the live fund: no lot is known, and nothing says why."""
    for group, entry in fund.lots.items():
        entry |= {"opened_ms": None, "pnl": None}
        entry |= {"why": why[group]} if group in why else {}


def test_the_next_tick_rebuilds_what_an_earlier_one_could_not(tmp_path: Path) -> None:
    kept, healed = Fund(tmp_path / "kept"), Fund(tmp_path / "healed")
    for fund in (kept, healed):
        _december(fund)
    _forget(healed)
    healed.journal()
    for fund in (kept, healed):
        fund.tick(TARGET)
    for group, entry in healed.lots.items():
        assert entry["opened_ms"] == kept.lots[group]["opened_ms"] and "why" not in entry, group
        assert entry["pnl"] == pytest.approx(kept.lots[group]["pnl"], abs=0.1), group


def test_a_rebuild_is_not_tried_again_where_the_archive_has_no_such_past(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fund = Fund(tmp_path)
    _december(fund)
    _forget(fund, axis="pt_loop", infinifi="older_than_archive", liminal="archive_gap")
    fund.journal()
    monkeypatch.setattr(lots_mod, "_read_points", lambda *_a: pytest.fail("the archive is read on every tick"))
    fund.tick(TARGET)
    assert {g: (e["pnl"], e["why"]) for g, e in fund.lots.items()} == {
        "axis": (None, "pt_loop"), "infinifi": (None, "older_than_archive"), "liminal": (None, "archive_gap"),
    }


def test_a_retry_leaves_the_known_lots_alone(tmp_path: Path) -> None:
    fund = Fund(tmp_path)
    _december(fund)
    fund.lots["liminal"] |= {"opened_ms": None, "pnl": None}
    fund.lots["axis"]["pnl"] = [1_000.0, 900.0, 0.0]
    fund.journal()
    fund.tick(TARGET)
    assert fund.lots["liminal"]["pnl"][0] > 0.0
    assert fund.lots["axis"]["pnl"][0] == pytest.approx(1_000.0, abs=50.0)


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
    ("damage", "why"),
    [
        (lambda f: _drop_hours(f, 20, 24), "archive_gap"),
        (lambda f: _drop_hours(f, 0, 0), "older_than_archive"),
        (lambda f: _drop_hours(f, 0, 99), "no_archive"),
        (_booked_differently, "unconfirmed"),
        (_no_booked_column, "unconfirmed"),
    ],
    ids=["hole", "starts_after_the_purchase", "empty", "disagrees_with_the_fund", "nothing_to_check_against"],
)
def test_a_past_that_cannot_be_checked_stays_unknown(tmp_path: Path, damage: Callable[[Fund], None], why: str) -> None:
    fund = Fund(tmp_path)
    for _hour in range(40):
        fund.tick(TARGET)
    damage(fund)
    assert [(entry["pnl"], entry["opened_ms"], entry["why"]) for entry in fund.seed().values()] == [(None, None, why)] * 3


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
    # Even when its journal happens to agree with the archive of the live fund.
    seeded = seed_lot_pnl(fund.state, data_root=tmp_path, fund_dir=fund.dir, archived=False, policy=POLICY, now_ms=fund.prev_ms)
    assert [(entry["pnl"], entry["why"]) for entry in seeded.values()] == [(None, "not_archived")] * 3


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


def _live_tick(data_root: Path, now: int) -> dict[str, Any]:
    """One tick of the live fund: with a risk policy and a fresh peg, so the journal has the P&L booked for the stack."""
    write_json_atomic(data_root / guard.QUOTE_FILE, {"observed_ms": now, "deviation_bps": 2})
    write_json_atomic(data_root / "hl_hyperevm_defi" / "snapshot.json", {"observed_at_ms": now})
    stack = data_root / "hl_hyperevm_yield_stack" / "snapshot.json"
    doc = json.loads(stack.read_text(encoding="utf-8"))
    doc["inputs"]["observed_at_ms"] = now
    write_json_atomic(stack, doc)
    cfg = _cfg(rebalance_deadband_pct=50.0, rebalance_l1_deadband_pct=90.0, min_rebalance_interval_hours=48.0, min_tick_spacing_min=0.0, max_tier0_reserve_weight=1.0)
    return run_autopilot_tick(data_root=data_root, cfg=cfg, now_ms=now, daily_closes={}, risk_policy=PaperRiskPolicy())["state"]


def test_the_live_fund_rebuilds_its_lots_inside_its_own_tick(tmp_path: Path) -> None:
    """During a tick the fund's files are a staging copy: the rebuild must still know the live fund and read its journal."""
    now = 1_796_650_000_000
    data_root = tmp_path / "paper"
    path = _seed_fund(data_root, now, with_liminal=True) / "state.json"
    fresh = json.loads(path.read_text(encoding="utf-8"))
    del fresh["yield_stack_held_mix"]  # the first tick buys the stack
    write_json_atomic(path, fresh)
    for hour in range(5):
        _live_tick(data_root, now + hour * HOUR_MS)
        snap = hl_allocation_archive.build_snapshot(data_root, now_ms=now + hour * HOUR_MS + 6 * 60_000, info=None)
        assert hl_allocation_archive.append_snapshot(data_root, snap)
    twin = tmp_path / "twin"
    shutil.copytree(data_root, twin)
    saved = json.loads(path.read_text(encoding="utf-8"))
    for entry in saved[LEDGER_KEY][STACK_KEY].values():
        assert entry["opened_ms"] == now
        entry |= {"opened_ms": None, "pnl": None}  # what #555 wrote on the live fund
    write_json_atomic(path, saved)

    rebuilt = _live_tick(data_root, now + 5 * HOUR_MS)[LEDGER_KEY][STACK_KEY]
    kept = _live_tick(twin, now + 5 * HOUR_MS)[LEDGER_KEY][STACK_KEY]

    assert len(rebuilt) == 3 and {e["opened_ms"] for e in rebuilt.values()} == {now}
    for group, entry in rebuilt.items():
        assert entry["pnl"][0] > 0.1 and entry["pnl"] == pytest.approx(kept[group]["pnl"], abs=0.01), group
