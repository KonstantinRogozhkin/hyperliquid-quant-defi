"""Readers that asked a document for a key its writer never had (audit of 2026-12-30).

A test that writes the document by hand only proves that the reader understands the test. Here every document comes
from its writer (``tests/writer_documents.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.autopilot import rebalance_plan
from hl_quant.autopilot.ai_council.council import run_solo
from hl_quant.autopilot.ai_council.packet import build_fund_state_packet
from hl_quant.autopilot.ai_council.providers import LLMCallResult
from hl_quant.autopilot.ai_council.validator import hold_weights, validate_allocation
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.reserve_guard import QUOTE_FILE
from hl_quant.autopilot.risk_budget import RESERVE, PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic
from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics
from hl_quant.diagnostics.reconciliation import build_live_reconciliation_bridge_payload
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from hl_quant.hl_post_trade_attribution import compute_post_trade_attribution
from hl_quant.metrics import build_openmetrics_text
from hl_quant.portfolio.projection import _apply_hlp_lockup_constraint
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path
from hl_quant.telemetry.v2_summary import read_v2_architecture_summary
from tests.writer_documents import low_latency_daemon, read_document, replay_book, replay_fund, session_vol_book

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
T0 = 20_500 * DAY_MS + 8 * HOUR_MS


def test_stat_arb_beta_reaches_the_fund_beta(tmp_path: Path) -> None:
    """Without a measured beta the fund look-through takes the one the book computed for its open pairs."""
    book = read_document(replay_book("run_stat_arb_paper_tick__10", tmp_path) / "paper/hl_stat_arb_paper/state.json")
    assert book["positions"] and book["ex_ante_beta_btc"] != 0.0
    fund = {
        "gross_equity_usd": 100_000.0,
        "sleeves": [{"name": "stat_arb_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 50.0}],
    }
    metrics = _compute_lookthrough_metrics(tmp_path / "paper", ap_st=fund, overview=None, analytics=None)
    assert metrics["net_btc_beta"] == pytest.approx(0.5 * book["ex_ante_beta_btc"], abs=1e-4)


HLP, STACK = "hlp_savings_reserve", "hyperevm_yield_stack"


def test_council_sees_the_hlp_the_executor_cannot_sell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fund holds 15% in HLP: 10% bought five days ago and 5% bought ten hours ago, which the vault still locks."""
    state = replay_fund("run_autopilot_tick__06", tmp_path)
    assert len(state["hlp_tranches"]) == 2 and state["actual_weights"][HLP] == pytest.approx(0.15, abs=1e-4)
    later = state["last_tick_ms"] + HOUR_MS
    packet = build_fund_state_packet(sleeves={}, state=state, cfg=AutopilotConfig(), ts_ms=later)
    row = next(r for r in packet.sleeves if r.sleeve_id == HLP)
    assert row.lockup_hours_remaining == state["risk_telemetry"]["hlp_lockup_remaining_hours"] - 1.0 == 85.0

    # The next tick of the fund itself refuses to sell exactly this much.
    held_back: list[float] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        held_back.append(kwargs["locked_hlp_weight"])
        return _apply_hlp_lockup_constraint(*args, **kwargs)

    monkeypatch.setattr(rebalance_plan, "_apply_hlp_lockup_constraint", spy)
    fund_dir = next(path.parent for path in tmp_path.rglob("state.json") if "autopilot" in path.parent.name)
    run_autopilot_tick(
        data_root=fund_dir.parent, state_dir=fund_dir, now_ms=later, risk_policy=PaperRiskPolicy(), daily_closes={},
        cfg=AutopilotConfig(min_tick_spacing_min=0.0),
    )
    assert row.locked_weight == pytest.approx(held_back[0], abs=1e-5) and row.locked_weight == pytest.approx(0.05, abs=1e-4)

    def lockup_violations(hlp: float) -> list[str]:
        weights = hold_weights(packet)
        weights |= {HLP: hlp, RESERVE: weights[RESERVE] + weights[HLP] - hlp}
        return [v for v in validate_allocation(weights, packet, check_step_limit=False).violations if v.startswith("lockup")]

    assert lockup_violations(row.current_weight) == lockup_violations(0.08) == lockup_violations(0.05) == []
    (violation,) = lockup_violations(0.02)
    assert violation == (
        f"lockup_violation:{HLP}:0.0200<0.0500:set it to at least 0.0500, the vault does not pay that part out for 85h"
    )


class _Model:
    """A model that answers every question, a request to repair its answer included, with the same weights."""

    provider, model = "gemini", "gemini-test"

    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights

    def generate_with_tools(self, **_question: Any) -> LLMCallResult:
        answer = {"action": "REBALANCE", "target_weights": self.weights, "confidence": 0.8}
        return LLMCallResult(provider=self.provider, model=self.model, content="", parsed_json=answer)


@pytest.mark.parametrize(
    ("hlp", "action"), [(0.0874, "REBALANCE"), (0.087, "REBALANCE"), (0.06, "HOLD")], ids=["4 digits", "3 digits", "a sale"]
)
def test_a_rounded_hlp_weight_is_not_a_sale_of_locked_hlp(hlp: float, action: str) -> None:
    """The model repeats 0.087433 as 0.0874 and moves 6% from the Yield Stack to Tier-0."""
    now = T0
    state = {
        "net_equity_usd": 250_000.0, "gross_equity_usd": 250_000.0, "last_tick_ms": now,
        "actual_weights": {HLP: 0.087433, STACK: 0.40, RESERVE: 0.512567},
        "hlp_tranches": [{"ts_ms": now - 10 * HOUR_MS, "amount_usd": 21_858.25}],
        "risk_telemetry": {"hlp_lockup_remaining_hours": 86.0},
    }
    packet = build_fund_state_packet(sleeves={}, state=state, cfg=AutopilotConfig(), ts_ms=now)
    result = run_solo(packet, _Model({HLP: hlp, STACK: 0.34, RESERVE: round(0.66 - hlp, 6)}))
    reason = result.stages[0].fallback_reason or ""
    assert result.final_decision.action == action, reason
    if action == "HOLD":  # the answer the message asks for is accepted
        floor = float(reason.partition("at least ")[2].partition(",")[0])
        assert reason.startswith("safety_violation:lockup_violation") and floor == 0.0875
        assert run_solo(packet, _Model({HLP: floor, STACK: 0.34, RESERVE: round(0.66 - floor, 6)})).final_decision.action == "REBALANCE"


@pytest.mark.parametrize("damage", [{"hlp_tranches": []}, {"hlp_tranches": [{"ts_ms": T0 - 10 * HOUR_MS, "amount_usd": 90.0}]}])
def test_hlp_with_nothing_the_executor_would_hold_back_can_be_sold(damage: dict[str, Any]) -> None:
    """No record of a deposit, or a lock below the executor's own dust limit: the fund sells it, so the model may ask."""
    weight = sum(t["amount_usd"] for t in damage["hlp_tranches"]) / 250_000.0 or 0.05
    state = {
        "net_equity_usd": 250_000.0, "gross_equity_usd": 250_000.0, "last_tick_ms": T0,
        "actual_weights": {HLP: weight, RESERVE: 1.0 - weight}, "risk_telemetry": {"hlp_lockup_remaining_hours": 86.0}, **damage,
    }
    packet = build_fund_state_packet(sleeves={}, state=state, cfg=AutopilotConfig(), ts_ms=T0)
    assert validate_allocation({HLP: 0.0, RESERVE: 1.0}, packet, check_step_limit=False).violations == []


def test_compare_page_counts_positions_not_resting_orders(tmp_path: Path) -> None:
    """Micro-Alpha keeps its unfilled ALO orders next to its positions."""
    book = read_document(replay_book("run_micro_alpha_paper_tick__m02", tmp_path) / "hl_micro_alpha_paper/state.json")
    assert {key: row["status"] for key, row in book["positions"].items()} == {"BTC": "resting_alo"}
    assert len(book["settlement_positions"]) == 1
    analytics = {"leaderboard": [{"id": "micro_alpha_paper", "equity_usd": book["equity_usd"]}]}
    page = build_portfolio_compare_payload(tmp_path, analytics=analytics, portfolio_specs=[])
    (row,) = page["portfolios"]
    ((coin, leg),) = book["settlement_positions"].items()
    assert [p["label"] for p in row["positions"]] == [leg["coin"]] == [coin]
    assert row["positions_count"] == page["summary"]["open_positions"] == 1
    assert row["gross_exposure_usd"] == leg["notional_usd"]


@pytest.mark.parametrize(
    ("mm_age_h", "decided_on"),
    [(1, 60.0), (30, 90.0)],
    ids=["the MM queue is alive: the second source changes nothing", "the MM queue stopped: the XS book's level opens the CTA"],
)
def test_second_dvol_source_decides_only_without_the_first(tmp_path: Path, mm_age_h: int, decided_on: float) -> None:
    def weights(root: Path, *, xs_book: bool) -> dict[str, float]:
        write_json_atomic(root / QUOTE_FILE, {"observed_ms": T0, "deviation_bps": 2.0})
        write_json_atomic(root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": T0})
        write_json_atomic(root / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": T0}})
        write_json_atomic(root / "hl_mm_paper_queue/summary.json", {"btc_dvol": 60.0, "observed_at_ms": T0 - mm_age_h * HOUR_MS})
        if xs_book:
            session_vol_book(root, now_ms=T0 - HOUR_MS, btc_dvol=90.0)
        # BTC rises, so only DVOL above 75 opens the CTA regime gate.
        state = run_autopilot_tick(
            data_root=root, now_ms=T0, risk_policy=PaperRiskPolicy(), daily_closes={"BTC": [160.0 + 0.5 * d for d in range(80)]},
            cfg=AutopilotConfig(
                enable_cta_regime_gate=True, cta_universe=("BTC",), enable_cta_hip3_equities=False, max_directional_weight=0.05,
                enforce_readiness_caps=False,
            ),
            sleeve_snapshot={RESERVE: {"active": True, "apr_pct": 6.0}},
        )["state"]
        assert state["risk_telemetry"]["reserve_guard"]["reason"] == "ok"
        return state["target_weights"]

    alone, with_book = weights(tmp_path / "alone", xs_book=False), weights(tmp_path / "both", xs_book=True)
    assert alone.get("crisis_cta", 0.0) == 0.0
    assert (with_book == alone) is (decided_on == 60.0)
    assert (with_book.get("crisis_cta", 0.0) > 0.0) is (decided_on == 90.0)


def _testnet_week(root: Path, coins: tuple[str, str], *, deposit_usd: float = 0.0) -> dict[str, Any]:
    """A week of the paper book and of the Testnet account that copies it: the attribution report as its writer makes it."""
    for step in range(15):
        session_vol_book(root, now_ms=T0 + (step - 14) * DAY_MS // 2, seed=step)
    own, foreign = coins
    exchange = {
        "observed_at_ms": T0,
        "clearinghouse": {"marginSummary": {"accountValue": str(1000.0 + deposit_usd)}},
        "fills": [
            {"coin": own, "px": 100.0, "sz": 5.0, "side": "B", "fee": 0.5, "closedPnl": 0.0, "time": T0 - DAY_MS, "tid": 1, "oid": 1, "feeToken": "USDC"},
            {"coin": foreign, "px": 10.0, "sz": 5.0, "side": "B", "fee": 0.2, "closedPnl": -1.0, "time": T0 - DAY_MS, "tid": 2, "oid": 2, "feeToken": "USDC"},
        ],
        "funding": [{"time": T0 - DAY_MS, "delta": {"coin": own, "usdc": "0.30"}}],
        "ledger_updates": [
            {"time": T0 - 30 * DAY_MS, "delta": {"type": "deposit", "usdc": "1000"}},
            *([{"time": T0 - 2 * DAY_MS, "delta": {"type": "deposit", "usdc": str(deposit_usd)}}] if deposit_usd else []),
        ],
        "equity_history": [{"ts_ms": T0 - 7 * DAY_MS, "equity_usd": 1010.0, "net_external_flow_usd": 1000.0}],
    }
    report = compute_post_trade_attribution(exchange, paper_dir=root / "hl_xs_session_vol_paper").to_dict()
    report["signal_source"] = "xs_session_vol"
    write_json_atomic(root / "hl_testnet_attribution/attribution.json", report)
    return report


def test_bridge_explains_fees_and_funding_from_the_ledger_of_the_paper_book(tmp_path: Path) -> None:
    report = _testnet_week(tmp_path, ("ETH", "WIF"))
    book = tmp_path / "hl_xs_session_vol_paper"
    ticks, trades = pd.read_parquet(book / "ticks.parquet"), pd.read_parquet(book / "trades.parquet")
    assert {"OPEN", "REBALANCE", "PARTIAL_CLOSE"} <= set(trades["action"])
    start, week = ticks["equity_usd"].iloc[0], ticks.iloc[1:]
    fills = trades[trades["ts_ms"] > ticks["ts_ms"].iloc[0]]
    slippage = sum(
        row["exit_slippage_usd" if row["action"] in ("CLOSE", "PARTIAL_CLOSE") else "entry_slippage_usd"]
        for _, row in fills.iterrows()
    )
    paper_fees_bps = -(week["tick_costs_usd"].sum() - slippage) / start * 1e4
    paper_funding_bps = week["tick_funding_usd"].sum() / start * 1e4
    assert slippage > 0.0 and paper_fees_bps < 0.0 and abs(paper_funding_bps) > 0.1

    bridge = build_live_reconciliation_bridge_payload(tmp_path, window="7d")
    parts = bridge["bridge_components_bps"]
    assert bridge["effective_window"] == "7d" and bridge["data_completeness"]["comparable_sources"] is True
    # WIF is not in the paper book: its $0.20 fee is part of the universe bucket and not counted again as a fee.
    assert parts["universe_mismatch_bps"] == pytest.approx(-1.2 / 1010.0 * 1e4, abs=0.01)
    assert parts["fee_and_rebate_diff_bps"] == pytest.approx(-0.5 / 1010.0 * 1e4 - paper_fees_bps, abs=0.02)
    assert parts["funding_timing_diff_bps"] == pytest.approx(0.30 / 1010.0 * 1e4 - paper_funding_bps, abs=0.02)
    assert bridge["data_completeness"]["fees_and_funding_measured"] is True
    assert sum(parts.values()) == pytest.approx(bridge["total_tracking_diff_bps"], abs=0.01)
    # Nobody measures these two, and the page says so instead of passing 0 for a result.
    assert bridge["not_measured_components"] == ["partial_alo_unhedged_delta_bps", "adverse_markout_vs_paper_fill_bps"]
    assert parts["partial_alo_unhedged_delta_bps"] == parts["adverse_markout_vs_paper_fill_bps"] == 0.0
    assert report["windowed_attribution"]["7d"]["paper_fees_bps"] == pytest.approx(paper_fees_bps, abs=0.01)


def test_a_deposit_inside_the_window_explains_nothing(tmp_path: Path) -> None:
    """Return, fees and funding of the account are all on the equity it started the week with."""
    bridges = []
    for deposit_usd in (0.0, 1_000.0):
        root = tmp_path / str(int(deposit_usd))
        week = _testnet_week(root, ("ETH", "WIF"), deposit_usd=deposit_usd)["windowed_attribution"]["7d"]
        assert week["testnet_start_equity_usd"] == 1010.0
        bridges.append(build_live_reconciliation_bridge_payload(root, window="7d"))
    assert bridges[0]["bridge_components_bps"] == bridges[1]["bridge_components_bps"]
    assert bridges[0]["total_tracking_diff_bps"] == bridges[1]["total_tracking_diff_bps"]


def test_bridge_does_not_pass_unmeasured_costs_for_zero(tmp_path: Path) -> None:
    report = _testnet_week(tmp_path, ("ETH", "WIF"))
    # The lifetime comparison starts in different weeks on the two sides.
    lifetime = build_live_reconciliation_bridge_payload(tmp_path, window="itd")
    costs = {"fee_and_rebate_diff_bps", "funding_timing_diff_bps"}
    assert costs <= set(lifetime["not_measured_components"])
    assert lifetime["data_completeness"]["fees_and_funding_measured"] is False
    # A journal without one of the week's fills cannot say what the fees were; the funding is still known.
    trades = tmp_path / "hl_xs_session_vol_paper/trades.parquet"
    pd.read_parquet(trades).iloc[:-1].to_parquet(trades, index=False)
    exchange_free = compute_post_trade_attribution(
        {"observed_at_ms": T0, "clearinghouse": {"marginSummary": {"accountValue": "1000"}}},
        paper_dir=trades.parent,
    ).to_dict()["windowed_attribution"]["7d"]
    assert exchange_free["paper_fees_bps"] is None
    assert exchange_free["paper_funding_bps"] == report["windowed_attribution"]["7d"]["paper_funding_bps"]


def _order_slo(root: Path) -> dict[str, float]:
    names = ("hl_quant_execution_signal_to_ack_ms", "hl_quant_mm_quote_cancel_ratio", "hl_quant_alo_reject_cancel_ratio")
    lines = (line.rsplit(" ", 1) for line in build_openmetrics_text(root).splitlines() if line.startswith(names))
    return {name: float(value) for name, value in lines}


def test_executor_export_does_not_reset_the_order_timing_of_the_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both write one ledger. The daemon also measures ACK times and cancels, and the executor's export has neither."""
    daemon = low_latency_daemon(tmp_path, monkeypatch)
    before = _order_slo(tmp_path)
    assert before['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == pytest.approx(daemon["signal_to_ack_ms"]["p95"])
    assert before["hl_quant_mm_quote_cancel_ratio"] == daemon["mm_quote_cancel_ratio"] > 0.0
    later = daemon["observed_at_ms"] + HOUR_MS
    with OrderLedger(default_order_ledger_path(tmp_path)) as ledger:
        ledger.export_summary_json(default_order_ledger_path(tmp_path).parent / "summary.json", now_ms=later)
    assert _order_slo(tmp_path) == before
    # What both files hold comes from the later export.
    summary = read_v2_architecture_summary(tmp_path)["order_ledger"]
    assert summary["observed_at_ms"] == later and summary["total_events"] == daemon["total_events"] > 0


@pytest.mark.parametrize(("age_h", "counts"), [(5, True), (7, False), (30 * 24, False)], ids=["5 hours", "7 hours", "30 days"])
def test_a_stopped_daemon_does_not_keep_its_last_order_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age_h: int, counts: bool
) -> None:
    """Its last p95 would hold the latency alert for as long as the file lies there."""
    low_latency_daemon(tmp_path, monkeypatch)
    folder = default_order_ledger_path(tmp_path).parent
    with OrderLedger(folder / "order_ledger.sqlite3") as ledger:
        ledger.export_summary_json(folder / "summary.json")
    shadow = read_document(folder / "shadow_summary.json")
    shadow |= {"observed_at_ms": shadow["observed_at_ms"] - age_h * HOUR_MS, "alo_reject_ratio": 0.6}
    shadow["signal_to_ack_ms"] = {"p50": 700.0, "p95": 900.0, "latest": 900.0}  # both alerts would fire
    write_json_atomic(folder / "shadow_summary.json", shadow)
    seen = _order_slo(tmp_path)
    (folder / "shadow_summary.json").unlink()
    assert (seen == _order_slo(tmp_path)) is not counts
    p95, rejected = seen['hl_quant_execution_signal_to_ack_ms{stat="p95"}'], seen["hl_quant_alo_reject_cancel_ratio"]
    assert (p95, rejected) == (900.0, 0.6) if counts else (p95 < 1.0 and rejected == 0.0)


def test_order_timing_is_read_from_the_file_of_an_older_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = low_latency_daemon(tmp_path, monkeypatch)
    folder = default_order_ledger_path(tmp_path).parent
    (folder / "shadow_summary.json").rename(folder / "summary.json")
    p95 = f'hl_quant_execution_signal_to_ack_ms{{stat="p95"}} {daemon["signal_to_ack_ms"]["p95"]:g}'
    assert p95 in build_openmetrics_text(tmp_path)
    assert read_v2_architecture_summary(tmp_path)["order_ledger"]["total_events"] == daemon["total_events"]
