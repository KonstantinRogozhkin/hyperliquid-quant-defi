"""Readers that asked a document for a key its writer never had (audit of 2026-12-30).

A test that writes the document by hand only proves that the reader understands the test. Here every document comes
from its writer (``tests/writer_documents.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.autopilot.ai_council.packet import build_fund_state_packet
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


def test_council_sees_the_hlp_lockup_of_the_fund(tmp_path: Path) -> None:
    state = replay_fund("run_autopilot_tick__06", tmp_path)
    hlp = "hlp_savings_reserve"
    assert state["risk_telemetry"]["hlp_lockup_active"] and state["actual_weights"][hlp] > 0.0
    packet = build_fund_state_packet(sleeves={}, state=state, cfg=AutopilotConfig(), ts_ms=state["last_tick_ms"])
    row = next(r for r in packet.sleeves if r.sleeve_id == hlp)
    assert row.lockup_hours_remaining == state["risk_telemetry"]["hlp_lockup_remaining_hours"] == 86.0
    # A model may not sell what the vault does not pay out yet.
    held = hold_weights(packet)
    sold = {**held, hlp: 0.0, RESERVE: held[RESERVE] + held[hlp]}
    assert any(v.startswith(f"lockup_violation:{hlp}") for v in validate_allocation(sold, packet, check_step_limit=False).violations)
    assert not any(v.startswith("lockup_violation") for v in validate_allocation(held, packet).violations)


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


def _testnet_week(root: Path, coins: tuple[str, str]) -> dict[str, Any]:
    """A week of the paper book and of the Testnet account that copies it: the attribution report as its writer makes it."""
    for step in range(15):
        session_vol_book(root, now_ms=T0 + (step - 14) * DAY_MS // 2, seed=step)
    own, foreign = coins
    exchange = {
        "observed_at_ms": T0,
        "clearinghouse": {"marginSummary": {"accountValue": "1000"}},
        "fills": [
            {"coin": own, "px": 100.0, "sz": 5.0, "side": "B", "fee": 0.5, "closedPnl": 0.0, "time": T0 - DAY_MS, "tid": 1, "oid": 1, "feeToken": "USDC"},
            {"coin": foreign, "px": 10.0, "sz": 5.0, "side": "B", "fee": 0.2, "closedPnl": -1.0, "time": T0 - DAY_MS, "tid": 2, "oid": 2, "feeToken": "USDC"},
        ],
        "funding": [{"time": T0 - DAY_MS, "delta": {"coin": own, "usdc": "0.30"}}],
        "ledger_updates": [{"time": T0 - 30 * DAY_MS, "delta": {"type": "deposit", "usdc": "1000"}}],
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
    assert parts["universe_mismatch_bps"] == pytest.approx(-1.2 / 1000.0 * 1e4, abs=0.01)
    assert parts["fee_and_rebate_diff_bps"] == pytest.approx(-0.5 / 1000.0 * 1e4 - paper_fees_bps, abs=0.02)
    assert parts["funding_timing_diff_bps"] == pytest.approx(0.30 / 1000.0 * 1e4 - paper_funding_bps, abs=0.02)
    assert bridge["data_completeness"]["fees_and_funding_measured"] is True
    assert sum(parts.values()) == pytest.approx(bridge["total_tracking_diff_bps"], abs=0.01)
    # Nobody measures these two, and the page says so instead of passing 0 for a result.
    assert bridge["not_measured_components"] == ["partial_alo_unhedged_delta_bps", "adverse_markout_vs_paper_fill_bps"]
    assert parts["partial_alo_unhedged_delta_bps"] == parts["adverse_markout_vs_paper_fill_bps"] == 0.0
    assert report["windowed_attribution"]["7d"]["paper_fees_bps"] == pytest.approx(paper_fees_bps, abs=0.01)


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


def test_executor_export_does_not_reset_the_order_timing_of_the_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both write one ledger. The daemon also measures ACK times and cancels, and the executor's export has neither."""

    def slo() -> dict[str, float]:
        names = ("hl_quant_execution_signal_to_ack_ms", "hl_quant_mm_quote_cancel_ratio", "hl_quant_alo_reject_cancel_ratio")
        lines = (line.rsplit(" ", 1) for line in build_openmetrics_text(tmp_path).splitlines() if line.startswith(names))
        return {name: float(value) for name, value in lines}

    daemon = low_latency_daemon(tmp_path, monkeypatch)
    before = slo()
    assert before['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == pytest.approx(daemon["signal_to_ack_ms"]["p95"])
    assert before["hl_quant_mm_quote_cancel_ratio"] == daemon["mm_quote_cancel_ratio"] > 0.0
    later = daemon["observed_at_ms"] + HOUR_MS
    with OrderLedger(default_order_ledger_path(tmp_path)) as ledger:
        ledger.export_summary_json(default_order_ledger_path(tmp_path).parent / "summary.json", now_ms=later)
    assert slo() == before
    # What both files hold comes from the later export.
    summary = read_v2_architecture_summary(tmp_path)["order_ledger"]
    assert summary["observed_at_ms"] == later and summary["total_events"] == daemon["total_events"] > 0


def test_order_timing_is_read_from_the_file_of_an_older_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = low_latency_daemon(tmp_path, monkeypatch)
    folder = default_order_ledger_path(tmp_path).parent
    (folder / "shadow_summary.json").rename(folder / "summary.json")
    p95 = f'hl_quant_execution_signal_to_ack_ms{{stat="p95"}} {daemon["signal_to_ack_ms"]["p95"]:g}'
    assert p95 in build_openmetrics_text(tmp_path)
    assert read_v2_architecture_summary(tmp_path)["order_ledger"]["total_events"] == daemon["total_events"]
