"""Defects of the executor and of the paper books that the 2026-12-30 refactoring kept as they were."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback
import shutil
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_testnet_executor as ex
from hl_quant.analytics.exposure import _leverage_history_stats
from hl_quant.apps.nmr_hedge import NmrHedgeConfig, load_paper_status, paper_ledger, run_paper_tick
from hl_quant.diagnostics.activity_sources import leg_reconciliation_text
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcileError
from hl_quant.scheduling.common import _extract_meaningful_stderr
from hl_quant.hl_cex_dex_paper import CexDexPaperConfig, run_cex_dex_paper_tick
from hl_quant.hl_micro_alpha_paper import MicroAlphaPaperConfig, run_micro_alpha_paper_tick
from hl_quant.storage.data_backup import _check_directory
from tests.invariants.executor_replay import run_spec
from tests.test_audit_dec24_execution import META, FakeTestnet, _bbo, _run_live_cli
from tests.test_hl_micro_alpha_paper import _make_micro_row
from tests.test_nmr_hedge import _make_panel

# --------------------------------------------------------------------------- cycle: stranded leg, sibling orders


def _stranded_leg_spec(sibling_orders: list[dict[str, Any]]) -> dict[str, Any]:
    """A short ETH is held, its new hedge BTC may not be opened, and no order of the cycle survives the filters."""
    return {
        "account": {"equity_usd": 10_000.0, "free_margin_usd": 8_000.0, "positions": {"ETH": -0.5}},
        "targets": {"BTC": 0.15, "ETH": -0.15},
        "book": {"BTC": [99_995.0, 100_005.0, 0], "ETH": [2_499.5, 2_500.5, 0]},
        "cycle": {
            "blocked_entry_coins": ["BTC", "ETH"],
            "sleeve_id": "xs",
            "sibling_open_orders_by_subaccount": {"mm": sibling_orders},
        },
    }


def test_stranded_leg_is_unwound_when_a_sibling_subaccount_has_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    far = [{"coin": "SOL", "side": "B", "limitPx": "149.0", "sz": "1"}]
    out = run_spec(_stranded_leg_spec(far), tmp_path / "root", monkeypatch)
    assert "raised" not in out["cycle"], out["cycle"]
    orders = [o["order"] for o in out["cycle"]["orders"]]
    assert orders and all(o["coin"] == "ETH" and o["side"] == "buy" and o["reduce_only"] for o in orders)
    assert any("audit" in name for name in out["files"]), "the cycle left no audit record"


def test_stranded_leg_unwind_still_yields_to_a_crossing_sibling_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crossing = [{"coin": "ETH", "side": "A", "limitPx": "2499.0", "sz": "1"}]
    out = run_spec(_stranded_leg_spec(crossing), tmp_path / "root", monkeypatch)
    assert "raised" not in out["cycle"], out["cycle"]
    assert out["cycle"]["orders"] == []


# --------------------------------------------------------------------------- leg reconciliation: the exchange fails midway


class _FlakyTestnet(FakeTestnet):
    """Fills orders, then drops the connection: the reply to ``lose_reply_at`` or the account read after an order."""

    lose_reply_at = 0
    lose_account_after = 0

    def place_ioc_order(self, order: Any) -> dict[str, Any]:
        reply = super().place_ioc_order(order)
        if len(self.sent) == self.lose_reply_at:
            raise TimeoutError("reply lost")
        return reply

    def account(self) -> ex.AccountSnapshot:
        if self.lose_account_after and len(self.sent) >= self.lose_account_after:
            raise ConnectionError("account read failed")
        return super().account()


def _audit(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "hl_testnet_audit.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("failure", ["lose_account_after", "lose_reply_at"])
@pytest.mark.parametrize("watchdog", [False, True])
def test_orders_of_an_interrupted_leg_reconciliation_reach_the_audit_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, watchdog: bool
) -> None:
    # BTC is held and ETH is not. The watchdog sells BTC; the normal cycle rests an ETH order first, then chases it.
    fake = _FlakyTestnet({"BTC": 0.00234}, resting=() if watchdog else ("ETH",))
    failing_order = 1 if watchdog else 2
    setattr(fake, failure, failing_order)
    with pytest.raises(LegReconcileError):  # the runner stops with an error, as before
        _run_live_cli(tmp_path, monkeypatch, fake, extra=("--watchdog-only",) if watchdog else ())
    assert len(fake.sent) == failing_order, "an order was sent after the failure"
    legs = [r for r in _audit(tmp_path) if r.get("event") == "leg_reconciliation"]
    assert [r["status"] for r in legs] == ["aborted"]
    assert legs[0]["leg_reconciliation"]["status"] == "aborted"
    sent = legs[0]["orders"]
    assert [(o["order"]["coin"], o["order"]["side"]) for o in sent] == [fake.sent[-1][:2]]
    # A lost reply is not a rejection: the order may have filled.
    assert bool(sent[0].get("status_unknown")) is (failure == "lose_reply_at")
    assert (tmp_path / "hl_testnet_watchdog.jsonl").is_file() is watchdog
    lost = failure == "lose_reply_at"
    assert (legs[0]["placed_count"], legs[0]["rejected_count"], legs[0]["unanswered_count"]) == ((0, 0, 1) if lost else (1, 0, 0))
    more = ", orders without an answer: 1" if lost else ""
    assert leg_reconciliation_text(legs[0])[:2] == ("error", f"Executor: the leg check was cut short{more}")


def test_the_worker_status_names_the_cause_of_an_interrupted_leg_reconciliation() -> None:
    """``raise ... from`` prints two tracebacks; the worker keeps the last line of stderr that looks like an error."""
    key = "0x" + "ab" * 32
    try:
        try:
            raise ConnectionError(f"Max retries exceeded with url: /exchange key={key}")
        except ConnectionError as exc:
            raise LegReconcileError({"actions": [{}]}, exc) from exc
    except LegReconcileError as exc:
        boxed = "".join(traceback.format_exception(exc)).replace("Traceback", "╭──── Traceback") + "╰────╯\n"
    shown = _extract_meaningful_stderr(boxed)
    assert "ConnectionError: Max retries exceeded with url: /exchange" in shown and "(after 1 actions)" in shown
    assert key not in shown


def test_interrupted_leg_reconciliation_keeps_its_cause_and_the_orders_it_sent() -> None:
    fake = _FlakyTestnet({"ETH": -0.0586})
    fake.lose_reply_at = 2
    limits = ex.RiskLimits(max_entry_oracle_dev_pct=1, min_entry_top5_depth_usd=0, min_entry_depth_order_mult=0, max_child_usd=50.0)
    with pytest.raises(LegReconcileError) as aborted:
        ex.reconcile_unhedged_leg_imbalance(
            fake, META, {"BTC": 0.2, "ETH": -0.2}, fetch_account_fn=fake.account, fetch_bbo_fn=lambda _c: _bbo(),  # type: ignore[arg-type]
            limits=limits, leg_chase_timeout_s=0.0, max_unhedged_leg_usd=25.0, initial_bbo=_bbo(),
        )
    assert isinstance(aborted.value.__cause__, TimeoutError)
    outcome = aborted.value.outcome
    assert (outcome["status"], outcome["error"]) == ("aborted", "TimeoutError")
    assert [a["action"] for a in outcome["actions"]] == ["chase_ioc", "chase_ioc"] and len(fake.sent) == 2
    assert "status_unknown" not in outcome["actions"][0]["response"] and outcome["actions"][1]["response"]["status_unknown"] is True


# --------------------------------------------------------------------------- micro-alpha: timeline of a rolled-back close

HOUR_MS = 3_600_000


def _micro_tick(state_dir: Path, now_ms: int, mark_px: float, *, oi_usd: float = 50e6, **cfg: Any) -> dict[str, Any]:
    row = asdict(_make_micro_row("ETH", oi_usd=oi_usd, net_capture_5m_bps=8.0, mark_px=mark_px))
    return run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=MicroAlphaPaperConfig(starting_capital_usd=10_000.0, settlement_slot_notional_usd=10_000.0, **cfg),
        now_ms=now_ms,
        snapshot={"observed_at_ms": now_ms, "clusters": [], "funding_micro": [row]},
    )


def test_a_settlement_close_that_the_nav_guard_rolls_back_leaves_no_closed_timeline(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000
    timelines = tmp_path / "trade_timelines.json"
    _micro_tick(tmp_path, t0, 100.0, max_tick_nav_jump_pct=5.0)
    clamped = _micro_tick(tmp_path, t0 + HOUR_MS, 80.0, max_tick_nav_jump_pct=5.0)
    assert clamped["tick"]["nav_guard_triggered"] is True and "ETH" in clamped["state"]["settlement_positions"]
    assert not timelines.is_file(), "the book still holds the trade that the timeline shows as closed"
    held = clamped["state"]["settlement_positions"]["ETH"].get("timeline_snapshots") or []
    assert not [s for s in held if str(s.get("event") or "").startswith("exit:")]

    # The jump goes away: the trade closes for real and its timeline ends with that one exit.
    closed = _micro_tick(tmp_path, t0 + 2 * HOUR_MS, 99.0, max_tick_nav_jump_pct=5.0)
    assert closed["tick"]["settlement_trades"] == 1
    (trade,) = json.loads(timelines.read_text(encoding="utf-8"))["trades"].values()
    exits = [s for s in trade["snapshots"] if str(s.get("event") or "").startswith("exit:")]
    row = next(r for r in closed["trades"] if r["action"] == "SETTLEMENT_CLOSE")
    assert [s["net_pnl_usd"] for s in exits] == [row["final_net_pnl_usd"]] and trade["saved_at_ms"] == t0 + 2 * HOUR_MS


# --------------------------------------------------------------------------- micro-alpha: which open-interest floor let the coin in


@pytest.mark.parametrize(
    ("oi_usd", "cfg", "floor"),
    [
        (50e6, {}, "$10M"),
        (50e6, {"settlement_tier2_min_oi_usd": 5e6, "enable_oi_scaled_clip_gate": True}, "$10M"),
        (50e6, {"settlement_min_oi_usd": 25e6}, "$25M"),
        (7e6, {"settlement_tier2_min_oi_usd": 5e6}, "$5M"),
        (7e6, {"settlement_tier2_min_oi_usd": 5e6, "enable_oi_scaled_clip_gate": True}, "$5M"),
        (3e6, {"settlement_tier2_min_oi_usd": 5e6, "enable_oi_scaled_clip_gate": True}, "$1.5M"),
        (3e6, {"enable_oi_scaled_clip_gate": True}, "$1.5M"),
    ],
)
def test_settlement_entry_names_the_open_interest_floor_it_passed(tmp_path: Path, oi_usd: float, cfg: dict[str, Any], floor: str) -> None:
    out = _micro_tick(tmp_path, 1_700_000_000_000, 100.0, oi_usd=oi_usd, settlement_tier2_min_snr=0.0, **cfg)
    assert [t["reason"] for t in out["trades"]] == [f"signal_oi>={floor}_hist5m(8.00bps)"]


# --------------------------------------------------------------------------- cex_dex: 30-day leverage without clamped ticks


def _quiet_cex_dex_tick(state_dir: Path, now_ms: int) -> dict[str, Any]:
    return run_cex_dex_paper_tick(
        state_dir=state_dir, cfg=CexDexPaperConfig(), now_ms=now_ms, hl_quotes={}, cex_quotes_by_venue={}, book_fetcher=lambda *_a: ([], []),
    )


def test_cex_dex_leverage_history_skips_ticks_clamped_by_the_nav_guard(tmp_path: Path) -> None:
    now = 1_796_600_000_000
    ticks = tmp_path / "ticks.parquet"
    _quiet_cex_dex_tick(tmp_path, now - 4 * HOUR_MS)
    flat = pd.read_parquet(ticks)
    history = [
        flat.assign(tick_ms=now - hours * HOUR_MS, gross_leverage=lev, nav_guard_triggered=clamped)
        for hours, lev, clamped in ((3, 1.0, False), (2, 1.4, False), (1, 9.0, True))
    ]
    pd.concat([flat, *history], ignore_index=True).to_parquet(ticks)
    # The risk table of the desk reads the same ledger and has always skipped the clamped ticks.
    assert _leverage_history_stats(ticks, 0.0, now_ms=now) == (0.8, 1.4)  # (0.0 + 1.0 + 1.4) / 3
    risk = _quiet_cex_dex_tick(tmp_path, now)["state"]["risk_telemetry"]
    assert risk["gross_leverage"] == 0.0
    assert (risk["leverage_30d_avg"], risk["leverage_30d_max"]) == (0.6, 1.4)  # this tick counts too: 2.4 / 4


# --------------------------------------------------------------------------- nmr_hedge: checkpoint and journal of the paper book


def _static_ledger_cfg(cache_dir: Path) -> NmrHedgeConfig:
    return NmrHedgeConfig(
        nmr_total_tokens=112.16, bybit_usdt_capital=1_500.0, hl_usdt_capital=709.0,
        nmr_hedge_mode="static", nmr_base_hedge_ratio=0.75, cache_dir=cache_dir,
    )


def _drop_account(text: str) -> str:
    state = json.loads(text)
    del state["bybit"]
    return json.dumps(state)


def _empty_account(text: str) -> str:
    return json.dumps({**json.loads(text), "bybit": {}})


@pytest.mark.parametrize(
    "damage",
    [lambda text: text[: len(text) // 2], lambda _text: "", lambda _text: "[]", lambda _text: "{}", _drop_account, _empty_account, lambda _text: None],
    ids=["truncated", "empty", "list", "no_fields", "no_account", "empty_account", "deleted"],
)
def test_paper_tick_stops_on_a_damaged_checkpoint(tmp_path: Path, damage: Callable[[str], str | None]) -> None:
    """A checkpoint that cannot be read used to restart the book from its starting capital and the gate from day 0."""
    cfg = _static_ledger_cfg(tmp_path / "hl_nmr_hedge")
    state_path, journal = cfg.cache_dir / "state.json", cfg.cache_dir / "ledger.jsonl"
    nmr = np.linspace(10.0, 9.0, 200)
    run_paper_tick(cfg, panel=_make_panel(194, nmr_prices=nmr[:-6]))
    damaged = damage(state_path.read_text(encoding="utf-8"))
    if damaged is None:
        state_path.unlink()
    else:
        state_path.write_text(damaged, encoding="utf-8")
    before = journal.read_bytes()
    with pytest.raises(ValueError, match="restore state.json"):  # says which directory and what to do
        run_paper_tick(cfg, panel=_make_panel(200, nmr_prices=nmr))
    assert journal.read_bytes() == before
    assert (state_path.read_text(encoding="utf-8") if state_path.is_file() else None) == damaged
    with pytest.raises(ValueError):
        load_paper_status(cfg)


@pytest.mark.parametrize("failing", ["_append_jsonl", "write_json_atomic"])
def test_paper_tick_publishes_state_and_journal_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str) -> None:
    """A tick that dies while writing leaves both files as they were, and the next one repeats it once."""
    cfg = _static_ledger_cfg(tmp_path / "hl_nmr_hedge")
    state_path, journal = cfg.cache_dir / "state.json", cfg.cache_dir / "ledger.jsonl"
    nmr = np.linspace(10.0, 9.0, 200)
    run_paper_tick(cfg, panel=_make_panel(194, nmr_prices=nmr[:-6]))
    before = (state_path.read_bytes(), journal.read_bytes())

    def _disk_full(*_a: object, **_k: object) -> None:
        raise OSError("no space left on device")

    with monkeypatch.context() as mp:
        mp.setattr(paper_ledger, failing, _disk_full)
        with pytest.raises(OSError, match="no space left"):
            run_paper_tick(cfg, panel=_make_panel(200, nmr_prices=nmr))
    assert (state_path.read_bytes(), journal.read_bytes()) == before

    out = run_paper_tick(cfg, panel=_make_panel(200, nmr_prices=nmr))
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert out["bars_processed"] == 6 and [r["bars_processed"] for r in rows] == [1, 6]
    assert rows[-1]["bar_utc"] == json.loads(state_path.read_text(encoding="utf-8"))["last_bar_utc"]
    assert sorted(p.name for p in cfg.cache_dir.iterdir()) == ["ledger.jsonl", "state.json"]


def test_a_paper_tick_killed_between_its_two_files_is_finished_by_the_next_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _static_ledger_cfg(tmp_path / "hl_nmr_hedge")
    state_path, journal = cfg.cache_dir / "state.json", cfg.cache_dir / "ledger.jsonl"
    nmr = np.linspace(10.0, 9.0, 200)
    run_paper_tick(cfg, panel=_make_panel(188, nmr_prices=nmr[:-12]))
    real_replace = os.replace

    def _die_before_state(src: Any, dst: Any) -> None:
        if Path(dst) == state_path:
            raise KeyboardInterrupt
        real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _die_before_state)
        with pytest.raises(KeyboardInterrupt):
            run_paper_tick(cfg, panel=_make_panel(194, nmr_prices=nmr[:-6]))
    # A backup taken now is complete: the decided tick is part of the copy and can be installed.
    copy = tmp_path / "copy"
    shutil.copytree(cfg.cache_dir, copy)
    assert _check_directory(copy, "hl_nmr_hedge") == []
    assert (copy / "state.json").read_bytes() != state_path.read_bytes()

    out = run_paper_tick(cfg, panel=_make_panel(200, nmr_prices=nmr))
    assert out["bars_processed"] == 6
    assert [json.loads(line)["bars_processed"] for line in journal.read_text(encoding="utf-8").splitlines()] == [1, 6, 6]
