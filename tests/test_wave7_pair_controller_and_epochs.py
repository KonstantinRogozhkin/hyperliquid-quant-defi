"""Unit and regression tests for Wave 7 P0 deliverables:

1. Pair Execution Controller, Execution Shortfall Decomposition & Paired Universe Parity
   in ``hl_quant.hl_testnet_executor``.
2. Post-Deploy Epoch Comparison Engine in ``hl_quant.hl_telemetry_diagnostics`` and
   additive ``deploy_epochs`` wiring in ``hl_quant.hl_diagnostics_doctor``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_diagnostics_doctor as doc
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import hl_testnet_executor as ex


# ---------------------------------------------------------------------------
# Part 1: Pair Execution Controller & Shortfall Attribution
# ---------------------------------------------------------------------------


def test_canonical_pair_id_and_pair_state_validation() -> None:
    # Deterministic regardless of dict insertion order
    assert ex.canonical_pair_id({"ETH": 0.15, "BTC": -0.15}) == "ETH/BTC"
    assert ex.canonical_pair_id({"BTC": -0.15, "ETH": 0.15}) == "ETH/BTC"
    # Direction-sensitive canonical LONG/SHORT ordering
    assert ex.canonical_pair_id({"BTC": 0.15, "ETH": -0.15}) == "BTC/ETH"
    # Unsigned sequence fallback sorts alphabetically
    assert ex.canonical_pair_id(["SOL", "AVAX"]) == "AVAX/SOL"

    # Invalid status is rejected fail-closed
    with pytest.raises(ValueError, match="Invalid PairExecutionState status"):
        ex.PairExecutionState(
            pair_id="ETH/BTC",
            legs=("ETH", "BTC"),
            target_notional_usd=500.0,
            status="bogus_status",
        )


def test_pair_controller_lifecycle_ttl_residual_and_serialization() -> None:
    t0 = 1_796_000_000_000
    bbo_ok = {
        "ETH": (2_999.5, 3_000.5, t0),  # ~3.3 bps spread
        "BTC": (99_995.0, 100_005.0, t0),  # ~1.0 bps spread
    }
    ctrl = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.25, "BTC": -0.25}],
        equity_usd=2_000.0,
        opened_ms=t0,
        unhedged_ttl_s=30.0,
        max_residual_usd=25.0,
    )
    assert list(ctrl.pairs.keys()) == ["ETH/BTC"]
    st = ctrl.pairs["ETH/BTC"]
    assert st.target_notional_usd == pytest.approx(500.0)
    assert st.status == "pending"

    # 1) Flat book stays pending + hold
    ev0 = ctrl.evaluate_pair_states(t0, {}, bbo_ok)
    assert len(ev0) == 1
    assert ev0[0]["status"] == "pending"
    assert ev0[0]["action"] == "hold"
    assert ev0[0]["unhedged_since_ms"] is None

    # 2) First leg fills (+$500 ETH, $0 BTC) -> residual exceeds $25 -> chase_second_leg
    ev1 = ctrl.evaluate_pair_states(t0 + 1_000, {"ETH": 500.0}, bbo_ok)
    assert ev1[0]["status"] == "partial_unhedged"
    assert ev1[0]["action"] == "chase_second_leg"
    assert ev1[0]["residual_usd"] == pytest.approx(500.0)
    assert ev1[0]["unhedged_exposure_usd"] == pytest.approx(500.0)
    assert ev1[0]["unhedged_since_ms"] == t0 + 1_000
    assert ev1[0]["unhedged_age_s"] == pytest.approx(0.0)
    assert ev1[0]["chase_coin"] == "BTC"
    assert ev1[0]["chase_side"] == "sell"
    assert ev1[0]["chase_notional_usd"] == pytest.approx(500.0)

    # 3) Persisted round-trip retains unhedged_since_ms; at +15s still chase_second_leg
    restored = ex.PairExecutionController.from_dict(ctrl.to_dict())
    ev2 = restored.evaluate_pair_states(t0 + 16_000, {"ETH": 500.0}, bbo_ok)
    assert ev2[0]["status"] == "partial_unhedged"
    assert ev2[0]["action"] == "chase_second_leg"
    assert ev2[0]["unhedged_age_s"] == pytest.approx(15.0)

    # 4) At +30s (unhedged_age_s >= unhedged_ttl_s) -> ttl_unwind_first_leg
    ev3 = restored.evaluate_pair_states(t0 + 31_000, {"ETH": 500.0}, bbo_ok)
    assert ev3[0]["status"] == "ttl_expired_unwind"
    assert ev3[0]["action"] == "ttl_unwind_first_leg"
    assert ev3[0]["unhedged_age_s"] == pytest.approx(30.0)
    assert ev3[0]["unwind_coin"] == "ETH"
    assert ev3[0]["unwind_side"] == "sell"
    assert ev3[0]["unwind_notional_usd"] == pytest.approx(500.0)

    # 5) Once second leg fills within max_residual_usd ($10 <= $25) -> hedged + hold, resets TTL
    ev4 = restored.evaluate_pair_states(t0 + 32_000, {"ETH": 500.0, "BTC": -490.0}, bbo_ok)
    assert ev4[0]["status"] == "hedged"
    assert ev4[0]["action"] == "hold"
    assert ev4[0]["unhedged_since_ms"] is None
    assert ev4[0]["unhedged_age_s"] == pytest.approx(0.0)
    assert ev4[0]["unhedged_exposure_usd"] == pytest.approx(10.0)

    # 6) Flattening after being hedged transitions cleanly to closed
    ev5 = restored.evaluate_pair_states(t0 + 40_000, {}, bbo_ok)
    assert ev5[0]["status"] == "closed"
    assert ev5[0]["action"] == "hold"


def test_pair_controller_small_fill_ttl_and_unquoted_or_wide_second_leg() -> None:
    t0 = 1_796_000_000_000

    # Small single-leg fill ($15 <= max_residual_usd=$25): hold before TTL, unwind at TTL
    ctrl_small = ex.PairExecutionController.from_pair_groups(
        [{"SOL": 0.10, "AVAX": -0.10}],
        equity_usd=1_000.0,
        unhedged_ttl_s=20.0,
        max_residual_usd=25.0,
    )
    bbo_both = {"SOL": (99.95, 100.05, t0), "AVAX": (19.99, 20.01, t0)}
    r1 = ctrl_small.evaluate_pair_states(t0, {"SOL": 15.0}, bbo_both)
    assert r1[0]["status"] == "partial_unhedged"
    assert r1[0]["action"] == "hold"
    r2 = ctrl_small.evaluate_pair_states(t0 + 21_000, {"SOL": 15.0}, bbo_both)
    assert r2[0]["status"] == "ttl_expired_unwind"
    assert r2[0]["action"] == "ttl_unwind_first_leg"

    # Unquoted second leg escalates immediately to ttl_unwind_first_leg instead of chasing empty book
    ctrl_unq = ex.PairExecutionController.from_pair_groups(
        [{"SOL": 0.25, "AVAX": -0.25}],
        equity_usd=1_000.0,
        unhedged_ttl_s=30.0,
        max_residual_usd=25.0,
    )
    r_unq = ctrl_unq.evaluate_pair_states(t0, {"SOL": 250.0}, {"SOL": (99.95, 100.05, t0)})
    assert r_unq[0]["status"] == "ttl_expired_unwind"
    assert r_unq[0]["action"] == "ttl_unwind_first_leg"
    assert r_unq[0]["reason"] == "second_leg_unquoted"

    # Wide second-leg spread (> max_chase_spread_bps) escalates to ttl_unwind_first_leg
    ctrl_wide = ex.PairExecutionController.from_pair_groups(
        [{"SOL": 0.25, "AVAX": -0.25}],
        equity_usd=1_000.0,
        unhedged_ttl_s=30.0,
        max_residual_usd=25.0,
        max_chase_spread_bps=10.0,
    )
    r_wide = ctrl_wide.evaluate_pair_states(
        t0,
        {"SOL": 250.0},
        {"SOL": (99.98, 100.02, t0), "AVAX": (19.80, 20.20, t0)},  # 200 bps spread on AVAX
    )
    assert r_wide[0]["action"] == "ttl_unwind_first_leg"
    assert r_wide[0]["reason"] == "second_leg_spread_exceeded"


def test_execution_shortfall_decomposition_exact_sum_and_components() -> None:
    # Equity = $10,000 => $1 USD == 1.0 bps exactly!
    paper_weights = {"BTC": 0.50, "ETH": -0.50}
    live_positions = {"BTC": 5_000.0, "ETH": -5_000.0, "WLFI": 1_000.0}
    pre_mids = {"BTC": 100_000.0, "ETH": 3_000.0, "WLFI": 1.0}
    # BTC bought at 100_020 (+2 bps adverse slippage on $5,000 = -$1.00 = -1.0 bps portfolio)
    # ETH sold at 3_000.30 (+1 bps passive improvement on $5,000 = +$0.50 = +0.5 bps portfolio)
    # => net spread_slippage = -$0.50 = -0.5 bps
    live_fills = [
        {
            "coin": "BTC",
            "side": "buy",
            "notional_usd": 5_000.0,
            "exec_px": 100_020.0,
            "arrival_mid": 100_000.0,
            "markout_5s_bps": -2.0,
            "markout_30s_bps": -4.0,  # -$2.00 on $5,000 => -2.0 bps portfolio
            "fee_bps": 4.5,  # taker vs 1.5 paper => -3.0 bps on $5,000 = -$1.50 = -1.5 bps portfolio
        },
        {
            "coin": "ETH",
            "side": "sell",
            "notional_usd": 5_000.0,
            "exec_px": 3_000.30,
            "arrival_mid": 3_000.0,
            "markout_5s_bps": -1.0,
            "markout_30s_bps": -2.0,  # -$1.00 on $5,000 => -1.0 bps portfolio
            "fee_bps": 1.5,  # matches paper => 0.0 bps
        },
        # Off-universe fill whose PnL is already supplied via universe_mismatch_pnl_usd (must NOT double-count!)
        {
            "coin": "WLFI",
            "side": "buy",
            "notional_usd": 1_000.0,
            "exec_px": 1.05,
            "arrival_mid": 1.0,
            "fee_bps": 4.5,
        },
    ]
    res = ex.compute_execution_shortfall_breakdown(
        paper_weights,
        live_positions,
        pre_mids,
        live_fills=live_fills,
        equity_usd=10_000.0,
        paper_fee_bps=1.5,
        universe_mismatch_pnl_usd={"WLFI": -12.0},  # -12.0 bps
        unhedged_events=[
            # Long $5,000 BTC unhedged while BTC dropped 0.10% (-$5.00 => -5.0 bps)
            {"unhedged_notional_usd": 5_000.0, "start_mid": 100_000.0, "end_mid": 99_900.0},
        ],
    )

    assert res["universe_mismatch_bps"] == pytest.approx(-12.0)
    assert res["spread_slippage_bps"] == pytest.approx(-0.5)
    assert res["partial_fill_drift_bps"] == pytest.approx(-5.0)
    assert res["adverse_markout_bps"] == pytest.approx(-3.0)
    assert res["fee_diff_bps"] == pytest.approx(-1.5)
    assert res["total_shortfall_bps"] == pytest.approx(-22.0)
    # Exact sum invariant
    exact_sum = round(
        res["universe_mismatch_bps"]
        + res["spread_slippage_bps"]
        + res["partial_fill_drift_bps"]
        + res["adverse_markout_bps"]
        + res["fee_diff_bps"],
        4,
    )
    assert res["total_shortfall_bps"] == exact_sum
    assert res["universe_mismatch_coins"] == ["WLFI"]
    assert res["avg_markout_5s_bps"] == pytest.approx(-1.5)
    assert res["avg_markout_30s_bps"] == pytest.approx(-3.0)

    # Dict-only call style (no live_fills) with passive ALO price improvement & maker rebate
    res_dict = ex.compute_execution_shortfall_breakdown(
        {"BTC": 0.5, "ETH": -0.5},
        {"BTC": 5_000.0, "ETH": -5_000.0},
        {"BTC": (99_990.0, 100_010.0, 1), "ETH": (2_999.0, 3_001.0, 1)},
        {"BTC": 99_990.0, "ETH": 3_001.0},  # passive ALO: +1 bps on BTC, +3.3333 bps on ETH
        {"BTC": 1.0, "ETH": -1.0},
        equity_usd=10_000.0,
        paper_fee_bps=1.5,
        live_fee_bps=0.3,  # HIP-3 growth maker fee -> +1.2 bps fee improvement on $10k notional
    )
    assert res_dict["universe_mismatch_bps"] == 0.0
    assert res_dict["spread_slippage_bps"] > 0.0
    assert res_dict["adverse_markout_bps"] == pytest.approx(0.0)
    assert res_dict["fee_diff_bps"] == pytest.approx(1.2)
    assert res_dict["total_shortfall_bps"] == round(
        res_dict["universe_mismatch_bps"]
        + res_dict["spread_slippage_bps"]
        + res_dict["partial_fill_drift_bps"]
        + res_dict["adverse_markout_bps"]
        + res_dict["fee_diff_bps"],
        4,
    )


def test_audit_paired_universe_parity_and_audit_jsonl_attachment(tmp_path: Path) -> None:
    pair_groups = [{"ETH": 0.20, "BTC": -0.20}, {"SOL": 0.15, "AVAX": -0.15}]

    # 1) 100% clean paired parity
    clean = ex.audit_paired_universe_parity(
        {"ETH": 200.0, "BTC": -200.0, "SOL": 150.0, "AVAX": -150.0},
        pair_groups,
    )
    assert clean["orphan_coins"] == []
    assert clean["unpaired_coins"] == []
    assert clean["paired_coverage_ratio"] == 1.0
    assert clean["parity_ok"] is True
    assert clean["active_pair_ids"] == ["ETH/BTC", "SOL/AVAX"]

    # 2) Mixed: ETH/BTC paired, SOL unpaired (missing AVAX), WLFI orphan, HYPE foreign (excluded)
    mixed = ex.audit_paired_universe_parity(
        {"ETH": 200.0, "BTC": -200.0, "SOL": 150.0, "WLFI": 80.0, "HYPE": 300.0},
        pair_groups,
        foreign_coins={"HYPE"},
    )
    assert mixed["orphan_coins"] == ["WLFI"]
    assert mixed["unpaired_coins"] == ["SOL"]
    assert mixed["covered_paired_coins"] == ["BTC", "ETH"]
    assert mixed["paired_coverage_ratio"] == pytest.approx(0.5)
    assert mixed["parity_ok"] is False

    # 3) Integration with execute_rebalance_cycle -> additive pair_controller_summary in audit.jsonl
    t0 = 1_796_000_000_000
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=20),
        "ETH": ex.AssetSpec("ETH", sz_decimals=3, max_leverage=20),
    }
    bbo = {
        "BTC": (99_995.0, 100_005.0, t0),
        "ETH": (2_999.5, 3_000.5, t0),
    }
    acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=900.0,
        positions_sz={"ETH": 0.066},
        position_notional_usd={"ETH": 198.0},
        open_orders=[],
        observed_at_ms=t0,
    )
    audit_path = tmp_path / "audit.jsonl"
    summary = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(max_entry_spread_bps=15.0),
        audit_log_path=audit_path,
        now_ms=t0,
        pair_groups=[{"ETH": 0.20, "BTC": -0.20}],
        paper_universe=["ETH", "BTC"],
    )
    assert "pair_controller_summary" in summary
    pcs = summary["pair_controller_summary"]
    assert pcs["pair_count"] == 1
    assert pcs["pairs"][0]["pair_id"] == "ETH/BTC"
    assert pcs["pairs"][0]["action"] == "chase_second_leg"
    assert pcs["paired_universe_parity"]["unpaired_coins"] == ["ETH"]
    assert pcs["paired_universe_parity"]["orphan_coins"] == []

    # Verify audit.jsonl persisted the additive field
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["pair_controller_summary"]["pair_count"] == 1
    assert rec["pair_controller_summary"]["pairs"][0]["pair_id"] == "ETH/BTC"

    # Legacy call without pair_groups must NOT attach pair_controller_summary
    legacy_summary = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo,
        ex.DryRunAdapter(),
        now_ms=t0,
    )
    assert "pair_controller_summary" not in legacy_summary


def test_security_invariants_remain_hard_pinned() -> None:
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert ex.TESTNET_INFO_URL == "https://api.hyperliquid-testnet.xyz/info"
    with pytest.raises(ValueError, match="hard-pinned"):
        ex.SubAccountRegistry({"s1": "0x" + "1" * 40}, api_url="https://api.hyperliquid.xyz")
    # Pure-ALO guard on DryRunAdapter / HyperliquidTestnetSDKAdapter must reject non-Alo orders
    ioc_ord = ex.PlannedOrder("BTC", "buy", 100_000.0, 0.001, 100.0, tif="Ioc")
    with pytest.raises(ValueError, match="pure ALO"):
        ex.DryRunAdapter().place_bulk_alo_orders([ioc_ord])


def test_pair_controller_shared_coin_proportional_allocation() -> None:
    t0 = 1_796_000_000_000
    # Two pairs share short BTC leg equally (-0.20 each -> total -0.40 BTC, +0.20 ETH, +0.20 SOL)
    ctrl = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.20, "BTC": -0.20}, {"SOL": 0.20, "BTC": -0.20}],
        equity_usd=1_000.0,
        opened_ms=t0,
        unhedged_ttl_s=30.0,
        max_residual_usd=10.0,
    )
    bbo = {
        "BTC": (99_995.0, 100_005.0, t0),
        "ETH": (2_999.5, 3_000.5, t0),
        "SOL": (99.95, 100.05, t0),
    }
    # Both pairs fully hedged -> BTC -$400 splits -$200 each -> zero residual on both pairs
    evals = ctrl.evaluate_pair_states(t0, {"ETH": 200.0, "SOL": 200.0, "BTC": -400.0}, bbo)
    assert len(evals) == 2
    for row in evals:
        assert row["status"] == "hedged"
        assert row["action"] == "hold"
        assert row["filled_notional_by_leg"]["BTC"] == pytest.approx(-200.0)
        assert row["unhedged_exposure_usd"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Part 2: Post-Deploy Epoch Comparison Engine & Doctor Wiring
# ---------------------------------------------------------------------------


def _write_sleeve_artifacts(
    sleeve_dir: Path,
    ticks_rows: list[dict[str, Any]],
    trades_rows: list[dict[str, Any]] | None = None,
    state_doc: dict[str, Any] | None = None,
) -> None:
    sleeve_dir.mkdir(parents=True, exist_ok=True)
    if ticks_rows:
        pd.DataFrame(ticks_rows).to_parquet(sleeve_dir / "ticks.parquet", index=False)
    if trades_rows:
        pd.DataFrame(trades_rows).to_parquet(sleeve_dir / "trades.parquet", index=False)
    if state_doc is not None:
        (sleeve_dir / "state.json").write_text(json.dumps(state_doc), encoding="utf-8")


def test_deploy_epoch_comparison_multi_epoch_deltas_and_portfolio_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "sha_wave7")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # Sleeve 1: spot_perp_paper
    # - Prior epoch ("sha_old", "cfg_v1"): 24h (0..24h), equity drops 100_000 -> 99_400 (-$600, max DD 0.8%)
    # - Short canary epoch ("sha_canary", "cfg_c"): 0.5h (< min_epoch_hours=1.0 -> filtered from prior_epochs!)
    # - Current epoch ("sha_wave7", "cfg_v2"): 26h (25..51h), equity rises 99_400 -> 100_600 (+$1,200, max DD 0.1%)
    sp_ticks: list[dict[str, Any]] = []
    prior_eqs = [100_000.0 - 25.0 * i for i in range(25)]
    prior_eqs[12] = 99_200.0  # 0.8% intraday dip
    for i, eq in enumerate(prior_eqs):
        sp_ticks.append({"ts_ms": t0 + i * h_ms, "equity_usd": eq, "build_sha": "sha_old", "config_hash": "cfg_v1"})
    # Short 30-min canary run (flat at 99_400)
    sp_ticks.append({"ts_ms": t0 + 24 * h_ms + 600_000, "equity_usd": 99_400.0, "build_sha": "sha_canary", "config_hash": "cfg_c"})
    sp_ticks.append({"ts_ms": t0 + 24 * h_ms + 2_400_000, "equity_usd": 99_400.0, "build_sha": "sha_canary", "config_hash": "cfg_c"})
    # Current epoch: 27 hourly ticks spanning 26.0h (>= 24h -> clean sample!)
    for j in range(27):
        eq_cur = 99_400.0 + (1_200.0 * j / 26.0)
        if j == 5:
            eq_cur -= 100.0  # ~0.10% tiny dip
        sp_ticks.append(
            {
                "ts_ms": t0 + (25 + j) * h_ms,
                "equity_usd": round(eq_cur, 4),
                "build_sha": "sha_wave7",
                "config_hash": "cfg_v2",
            }
        )
    sp_trades = [
        # Prior epoch: 2 closed trades with $900 total fees vs -$600 net => gross = +$300 => fee_to_gross = 3.0
        {"ts_ms": t0 + 10 * h_ms, "action": "CLOSE", "fee_usd": 450.0, "net_pnl_usd": -300.0, "build_sha": "sha_old", "config_hash": "cfg_v1"},
        {"ts_ms": t0 + 20 * h_ms, "action": "CLOSE", "fee_usd": 450.0, "net_pnl_usd": -300.0, "build_sha": "sha_old", "config_hash": "cfg_v1"},
        # Current epoch: 3 closed trades with $120 total fees vs +$1,200 net => gross = $1,320 => fee_to_gross = 0.0909
        {"ts_ms": t0 + 30 * h_ms, "action": "CLOSE", "fee_usd": 40.0, "net_pnl_usd": 400.0, "build_sha": "sha_wave7", "config_hash": "cfg_v2"},
        {"ts_ms": t0 + 38 * h_ms, "action": "CLOSE", "fee_usd": 40.0, "net_pnl_usd": 400.0, "build_sha": "sha_wave7", "config_hash": "cfg_v2"},
        {"ts_ms": t0 + 46 * h_ms, "action": "CLOSE", "fee_usd": 40.0, "net_pnl_usd": 400.0, "build_sha": "sha_wave7", "config_hash": "cfg_v2"},
    ]
    _write_sleeve_artifacts(tmp_path / "hl_spot_perp_paper", sp_ticks, sp_trades, {"starting_capital_usd": 100_000.0})

    # Sleeve 2: stat_arb_paper (+$100 prior, +$300 current over 25h)
    sa_ticks = [
        {"ts_ms": t0 + i * h_ms, "equity_usd": 50_000.0 + (100.0 * i / 10.0), "build_sha": "sha_old", "config_hash": "cfg_sa1"}
        for i in range(11)
    ] + [
        {"ts_ms": t0 + (11 + j) * h_ms, "equity_usd": 50_100.0 + (300.0 * j / 25.0), "build_sha": "sha_wave7", "config_hash": "cfg_sa2"}
        for j in range(26)
    ]
    _write_sleeve_artifacts(tmp_path / "hl_stat_arb_paper", sa_ticks, None, {"starting_capital_usd": 50_000.0})

    # Also write hl_autopilot/ticks.parquet -> must NOT double-count into portfolio_summary sleeve sums!
    ap_ticks = [
        {"tick_ms": t0, "net_equity_usd": 250_000.0, "build_sha": "sha_old", "config_hash": "ap1"},
        {"tick_ms": t0 + 10 * h_ms, "net_equity_usd": 249_500.0, "build_sha": "sha_old", "config_hash": "ap1"},
        {"tick_ms": t0 + 11 * h_ms, "net_equity_usd": 249_500.0, "build_sha": "sha_wave7", "config_hash": "ap2"},
        {"tick_ms": t0 + 37 * h_ms, "net_equity_usd": 251_000.0, "build_sha": "sha_wave7", "config_hash": "ap2"},
    ]
    _write_sleeve_artifacts(tmp_path / "hl_autopilot", ap_ticks, None, {"starting_capital_usd": 250_000.0})

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)

    assert res["current_build_sha"] == "sha_wave7"
    assert res["current_epoch_hours"] == pytest.approx(26.0)
    assert res["is_clean_post_deploy_sample"] is True
    # Exact portfolio sums across sleeves: current = 1200 + 300 = 1500; prior = -600 + 100 = -500
    assert res["current_epoch_net_pnl_usd"] == pytest.approx(1_500.0)
    assert res["prior_epochs_net_pnl_usd"] == pytest.approx(-500.0)
    assert res["portfolio_summary"]["current_epoch_net_pnl_usd"] == pytest.approx(1_500.0)
    assert res["portfolio_summary"]["prior_epochs_net_pnl_usd"] == pytest.approx(-500.0)
    assert res["portfolio_summary"]["is_clean_post_deploy_sample"] is True
    assert "autopilot" in res

    sp = res["sleeves"]["spot_perp_paper"]
    assert sp["filtered_short_epochs_count"] == 1  # canary filtered out!
    assert len(sp["prior_epochs"]) == 1
    prior_ep = sp["prior_epochs"][0]
    cur_ep = sp["current_epoch"]
    assert prior_ep["build_sha"] == "sha_old"
    assert prior_ep["config_hash"] == "cfg_v1"
    assert prior_ep["duration_hours"] == pytest.approx(24.0)
    assert prior_ep["net_pnl_usd"] == pytest.approx(-600.0)
    assert prior_ep["trades_count"] == 2
    assert prior_ep["fees_usd"] == pytest.approx(900.0)
    assert prior_ep["fee_to_gross_ratio"] == pytest.approx(3.0)
    assert prior_ep["max_dd_pct"] == pytest.approx(0.8)
    assert prior_ep["annualized_apr_pct"] is not None and prior_ep["annualized_apr_pct"] < 0.0

    assert cur_ep["build_sha"] == "sha_wave7"
    assert cur_ep["config_hash"] == "cfg_v2"
    assert cur_ep["duration_hours"] == pytest.approx(26.0)
    assert cur_ep["net_pnl_usd"] == pytest.approx(1_200.0)
    assert cur_ep["trades_count"] == 3
    assert cur_ep["fees_usd"] == pytest.approx(120.0)
    assert cur_ep["fee_to_gross_ratio"] == pytest.approx(120.0 / 1_320.0, rel=1e-3)
    assert cur_ep["realized_sharpe"] is not None and cur_ep["realized_sharpe"] > 0.0
    assert cur_ep["annualized_apr_pct"] is not None and cur_ep["annualized_apr_pct"] > 0.0

    delta = sp["epoch_delta_vs_prior"]
    assert delta["apr_delta_pct"] is not None and delta["apr_delta_pct"] > 0.0
    assert delta["dd_delta_pct"] < 0.0  # lower drawdown post-deploy
    assert delta["fee_ratio_delta"] is not None and delta["fee_ratio_delta"] < 0.0  # lower fee drag


def test_deploy_epoch_legacy_unknown_fallback_sub24h_and_contiguous_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "sha_live")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # 1) Legacy ticks WITHOUT build_sha / config_hash columns -> fall back to "unknown" in prior_epochs
    legacy_ticks = [
        {"ts_ms": t0 + i * h_ms, "equity_usd": 10_000.0 - 10.0 * i}
        for i in range(10)
    ]
    _write_sleeve_artifacts(tmp_path / "hl_cross_dex_paper", legacy_ticks)

    # 2) Rollback & config-hash change: ("sha_live", "cfg1") -> ("sha_mid", "cfg2") -> ("sha_live", "cfg3") for 12h
    rb_ticks = (
        [{"ts_ms": t0 + i * h_ms, "equity_usd": 20_000.0 + 5.0 * i, "build_sha": "sha_live", "config_hash": "cfg1"} for i in range(4)]
        + [{"ts_ms": t0 + (4 + i) * h_ms, "equity_usd": 20_015.0 - 5.0 * i, "build_sha": "sha_mid", "config_hash": "cfg2"} for i in range(4)]
        + [{"ts_ms": t0 + (8 + i) * h_ms, "equity_usd": 20_000.0 + 20.0 * i, "build_sha": "sha_live", "config_hash": "cfg3"} for i in range(13)]
    )
    _write_sleeve_artifacts(tmp_path / "hl_cex_dex_paper", rb_ticks)

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    assert res["current_epoch_hours"] == pytest.approx(12.0)
    assert res["is_clean_post_deploy_sample"] is False  # < 24h!

    cd = res["sleeves"]["cross_dex_paper"]
    assert cd["current_epoch"] is None
    assert len(cd["prior_epochs"]) == 1
    assert cd["prior_epochs"][0]["build_sha"] == "unknown"
    assert cd["prior_epochs"][0]["config_hash"] == "unknown"
    assert cd["prior_epochs"][0]["net_pnl_usd"] == pytest.approx(-90.0)

    cxd = res["sleeves"]["cex_dex_paper"]
    # Latest contiguous ("sha_live", "cfg3") is current_epoch; earlier two contiguous segments stay separate priors!
    assert cxd["current_epoch"]["build_sha"] == "sha_live"
    assert cxd["current_epoch"]["config_hash"] == "cfg3"
    assert cxd["current_epoch"]["duration_hours"] == pytest.approx(12.0)
    assert len(cxd["prior_epochs"]) == 2
    assert [(p["build_sha"], p["config_hash"]) for p in cxd["prior_epochs"]] == [
        ("sha_live", "cfg1"),
        ("sha_mid", "cfg2"),
    ]


def test_doctor_wiring_adds_deploy_epochs_and_preserves_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "sha_doc_test")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000
    _write_sleeve_artifacts(
        tmp_path / "hl_hip3_paper",
        [
            {"ts_ms": t0, "equity_usd": 50_000.0, "build_sha": "sha_prev", "config_hash": "c0"},
            {"ts_ms": t0 + 12 * h_ms, "equity_usd": 49_900.0, "build_sha": "sha_prev", "config_hash": "c0"},
            {"ts_ms": t0 + 13 * h_ms, "equity_usd": 49_900.0, "build_sha": "sha_doc_test", "config_hash": "c1"},
            {"ts_ms": t0 + 40 * h_ms, "equity_usd": 50_400.0, "build_sha": "sha_doc_test", "config_hash": "c1"},
        ],
    )

    d1 = doc.build_doctor_diagnostics_payload(tmp_path)
    d2 = doc.run_diagnostics_doctor(tmp_path)

    for payload in (d1, d2):
        # All existing doctor fields preserved 100%
        for required_key in (
            "generated_at_utc",
            "window",
            "deploy_epoch",
            "overall_status",
            "summary",
            "checks",
            "invariants_summary",
            "invariants",
            "active_anomalies",
        ):
            assert required_key in payload
        assert len([c for c in payload["checks"] if c["check_id"] != "DATA_FRESHNESS"]) == 10
        # New additive deploy_epochs section present and accurate
        de = payload["deploy_epochs"]
        assert de["current_build_sha"] == "sha_doc_test"
        assert de["current_epoch_hours"] == pytest.approx(27.0)
        assert de["is_clean_post_deploy_sample"] is True
        assert de["current_epoch_net_pnl_usd"] == pytest.approx(500.0)
        assert de["prior_epochs_net_pnl_usd"] == pytest.approx(-100.0)
        assert "hip3_paper" in de["sleeves"]

    # Empty data_root works cleanly without errors
    empty_dir = tmp_path / "empty_root"
    empty_dir.mkdir()
    d_empty = doc.run_diagnostics_doctor(empty_dir)
    assert d_empty["deploy_epochs"]["sleeves"] == {}
    assert d_empty["deploy_epochs"]["is_clean_post_deploy_sample"] is False
    assert d_empty["deploy_epochs"]["current_epoch_net_pnl_usd"] == 0.0


def test_deploy_epoch_trades_only_and_autopilot_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "sha_tr_v2")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # 1) Trades-only sleeve (no ticks.parquet) with negative gross alpha in prior epoch (fee_to_gross_ratio -> None)
    tr_root = tmp_path / "trades_only"
    _write_sleeve_artifacts(
        tr_root / "hl_boros_paper",
        [],
        [
            {"opened_ms": t0, "ts_ms": t0 + 4 * h_ms, "action": "CLOSE", "fee_usd": 20.0, "net_pnl_usd": -100.0, "build_sha": "sha_tr_v1", "config_hash": "b1"},
            {"opened_ms": t0 + 5 * h_ms, "ts_ms": t0 + 30 * h_ms, "action": "CLOSE", "fee_usd": 10.0, "net_pnl_usd": 190.0, "build_sha": "sha_tr_v2", "config_hash": "b2"},
        ],
        {"starting_capital_usd": 20_000.0},
    )
    res_tr = td.compute_deploy_epoch_comparison(tr_root, min_epoch_hours=1.0)
    bp = res_tr["sleeves"]["boros_paper"]
    assert bp["prior_epochs"][0]["net_pnl_usd"] == pytest.approx(-100.0)
    assert bp["prior_epochs"][0]["fee_to_gross_ratio"] is None  # gross = -80 <= 0
    assert bp["current_epoch"]["net_pnl_usd"] == pytest.approx(190.0)
    assert bp["current_epoch"]["fee_to_gross_ratio"] == pytest.approx(10.0 / 200.0)
    assert res_tr["is_clean_post_deploy_sample"] is True

    # 2) Autopilot-only fallback when no individual strategy sleeves exist
    ap_root = tmp_path / "ap_only"
    _write_sleeve_artifacts(
        ap_root / "hl_autopilot",
        [
            {"tick_ms": t0, "net_equity_usd": 100_000.0, "build_sha": "sha_tr_v1", "config_hash": "a1"},
            {"tick_ms": t0 + 5 * h_ms, "net_equity_usd": 99_800.0, "build_sha": "sha_tr_v1", "config_hash": "a1"},
            {"tick_ms": t0 + 6 * h_ms, "net_equity_usd": 99_800.0, "build_sha": "sha_tr_v2", "config_hash": "a2"},
            {"tick_ms": t0 + 30 * h_ms, "net_equity_usd": 100_300.0, "build_sha": "sha_tr_v2", "config_hash": "a2"},
        ],
    )
    res_ap = td.compute_deploy_epoch_comparison(ap_root, min_epoch_hours=1.0)
    assert res_ap["sleeves"] == {}
    assert res_ap["current_epoch_hours"] == pytest.approx(24.0)
    assert res_ap["is_clean_post_deploy_sample"] is True
    assert res_ap["current_epoch_net_pnl_usd"] == pytest.approx(500.0)
    assert res_ap["prior_epochs_net_pnl_usd"] == pytest.approx(-200.0)


def test_real_strategy_writers_stamp_ticks_and_establish_current_deploy_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real carry, stat-arb, listing-short, and MM writers must stamp build_sha & config_hash onto ticks.parquet."""
    import httpx
    import pandas as pd

    from hl_quant import hl_cross_dex_paper as xdp
    from hl_quant import hl_listing_short_paper as lsp
    from hl_quant import hl_mm_avellaneda_stoikov as mm_as
    from hl_quant import hl_stat_arb_paper as sa

    target_sha = "sha_real_writers_wave7"
    monkeypatch.setenv("HL_BUILD_SHA", target_sha)
    h_ms = 3_600_000
    t0 = 1_796_400_000_000

    # 1) Real Cross-DEX carry writer (2 ticks spanning 2h)
    cd_dir = tmp_path / "hl_cross_dex_paper"
    cfg_xd = xdp.CrossDexPaperConfig(starting_capital_usd=50_000.0, min_persistence_ticks=1, use_ewma_entry_gate=False)
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))) as client:
        for step in (0, 2):
            xdp.run_cross_dex_paper_tick(
                client,
                state_dir=cd_dir,
                cfg=cfg_xd,
                now_ms=t0 + step * h_ms,
                hl_quotes={},
                lighter_quotes={},
            )

    # 2) Real Stat-Arb writer (2 ticks spanning 2h)
    sa_dir = tmp_path / "hl_stat_arb_paper"
    n = 72
    flat = [100.0 for _ in range(n)]
    btc_flat = [50_000.0 for _ in range(n)]
    cfg_sa = sa.StatArbPaperConfig(lookback_bars=60, enable_stationarity_filter=False)
    for step in (0, 2):
        sa.run_stat_arb_paper_tick(
            state_dir=sa_dir,
            cfg=cfg_sa,
            now_ms=t0 + step * h_ms,
            pairs=(("AAA", "BBB"),),
            candle_closes={"AAA": flat, "BBB": flat, "BTC": btc_flat},
            live_marks={"AAA": 100.0, "BBB": 100.0, "BTC": 50_000.0},
            funding_rates_h={"AAA": 0.0, "BBB": 0.0, "BTC": 0.0},
        )

    # 3) Real Listing-Short writer (2 ticks spanning 2h)
    ls_dir = tmp_path / "hl_listing_short_paper"
    cfg_ls = lsp.ListingShortConfig(starting_capital_usd=50_000.0)
    meta_payload = [{"universe": [{"name": "BTC"}]}, [{"markPx": "50000.0", "funding": "0.0"}]]
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=meta_payload))) as client:
        for step in (0, 2):
            lsp.run_listing_short_paper_tick(client, state_dir=ls_dir, cfg=cfg_ls, now_ms=t0 + step * h_ms)

    # 4) Real MM state flush writer (2 ticks spanning 2h)
    mm_dir = tmp_path / "hl_mm_paper_queue"
    for step in (0, 2):
        mm_as._flush_mm_paper_state_atomic(
            mm_dir,
            payload={"mode": "paper_queue", "build_sha": target_sha, "config_hash": "mm_cfg_real"},
            tick_ms=t0 + step * h_ms,
            obs_utc="2026-12-06 00:00 UTC",
            equity_usd=10_000.0 + step * 5.0,
            tick_pnl_total=5.0,
        )

    # Verify every ticks.parquet actually persisted real build_sha & config_hash columns
    for folder in ("hl_cross_dex_paper", "hl_stat_arb_paper", "hl_listing_short_paper", "hl_mm_paper_queue"):
        df_t = pd.read_parquet(tmp_path / folder / "ticks.parquet")
        assert "build_sha" in df_t.columns and "config_hash" in df_t.columns
        assert set(df_t["build_sha"].astype(str)) == {target_sha}
        assert all(str(v) and str(v) != "unknown" for v in df_t["config_hash"])

    # Verify compute_deploy_epoch_comparison establishes non-null current_epoch for every real writer!
    ep = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    assert ep["current_build_sha"] == target_sha
    # cross_dex_paper & stat_arb_paper are capital-eligible production sleeves;
    # unallocated listing_short_paper & mm_as stay in sleeves[*] but are excluded from headline portfolio totals!
    assert ep["portfolio_summary"]["active_sleeves_in_current_epoch"] == 2
    assert sorted(ep["portfolio_summary"]["excluded_experimental_sleeves"]) == ["listing_short_paper", "mm_as"]
    for strat_id in ("cross_dex_paper", "stat_arb_paper", "listing_short_paper", "mm_as"):
        cur = ep["sleeves"][strat_id]["current_epoch"]
        assert cur is not None, f"{strat_id} failed to establish current_epoch from real ticks.parquet"
        assert cur["build_sha"] == target_sha
        assert cur["config_hash"] != "unknown"
        assert cur["duration_hours"] == pytest.approx(2.0)

    # Also verify stamp_strategy_tick_artifacts stamps tick_rows directly (shared by spot_perp, cex_dex, hip3, boros, micro_alpha)
    st_mock: dict[str, Any] = {}
    tr_mock: list[dict[str, Any]] = []
    tk_mock: list[dict[str, Any]] = [{"tick_ms": t0, "equity_usd": 50_000.0}]
    td.stamp_strategy_tick_artifacts(st_mock, tr_mock, cfg={"k": 1}, ts_ms=t0, tick_rows=tk_mock)
    assert tk_mock[0]["build_sha"] == target_sha
    assert tk_mock[0]["config_hash"] == st_mock["config_hash"] != "unknown"


def test_pair_controller_reconciles_retired_pairs_on_shared_leg_rotation() -> None:
    """Codex P2: rotating ETH/BTC into SOL/BTC must not allocate SOL/BTC's shared BTC hedge to retired ETH/BTC."""
    t0 = 1_796_400_000_000
    ctrl = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.5, "BTC": -0.5}],
        equity_usd=1_000.0,
        opened_ms=t0,
        unhedged_ttl_s=60.0,
        max_residual_usd=25.0,
    )
    # Rotate to SOL/BTC sharing the BTC short leg
    ctrl.sync_pair_groups([{"SOL": 0.5, "BTC": -0.5}], equity_usd=1_000.0, opened_ms=t0 + 10_000)

    # Fully hedged book for SOL/BTC (ETH flat, SOL=+500, BTC=-500) -> ONLY SOL/BTC hedged, ETH/BTC pruned!
    evals = ctrl.evaluate_pair_states(t0 + 20_000, {"SOL": 500.0, "BTC": -500.0})
    assert len(evals) == 1
    assert evals[0]["pair_id"] == ex.canonical_pair_id({"SOL": 0.5, "BTC": -0.5})
    assert evals[0]["action"] == ex.PAIR_ACTION_HOLD
    assert evals[0]["status"] == ex.PAIR_STATUS_HEDGED
    assert evals[0]["residual_usd"] == pytest.approx(0.0)
    assert len(ctrl.pairs) == 1

    # Also verify a retired pair with genuine leftover non-shared exposure requests unwind (NEVER chase) while active pair stays hedged!
    ctrl2 = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.5, "BTC": -0.5}],
        equity_usd=1_000.0,
        opened_ms=t0,
        unhedged_ttl_s=60.0,
        max_residual_usd=25.0,
    )
    ctrl2.sync_pair_groups([{"SOL": 0.5, "BTC": -0.5}], equity_usd=1_000.0, opened_ms=t0 + 10_000)
    evals2 = ctrl2.evaluate_pair_states(t0 + 20_000, {"SOL": 500.0, "BTC": -500.0, "ETH": 200.0})
    by_id = {e["pair_id"]: e for e in evals2}
    sol_pid = ex.canonical_pair_id({"SOL": 0.5, "BTC": -0.5})
    eth_pid = ex.canonical_pair_id({"ETH": 0.5, "BTC": -0.5})
    assert by_id[sol_pid]["action"] == ex.PAIR_ACTION_HOLD
    assert by_id[sol_pid]["status"] == ex.PAIR_STATUS_HEDGED
    assert by_id[eth_pid]["retired"] is True
    assert by_id[eth_pid]["action"] == ex.PAIR_ACTION_TTL_UNWIND_FIRST_LEG
    assert by_id[eth_pid]["unwind_coin"] == "ETH"
    assert by_id[eth_pid]["chase_coin"] is None


def test_deploy_epoch_listing_short_costs_valuation_apr_and_sandbox_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: verify (1) Listing Short costs_usd trades & cumulative ticks, (2) full valuation-interval APR, (3) Sandbox exclusion & graduation."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_new")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # 1) Codex exact APR example: $100,000 (old SHA, 0h) -> $100,001 (new SHA, 1h) -> $100,002 (new SHA, 2h)
    # 2h valuation span for +0.002% return -> 8.76% APR (NOT 17.52%!)
    _write_sleeve_artifacts(
        tmp_path / "hl_cross_dex_paper",
        [
            {"ts_ms": t0, "equity_usd": 100_000.0, "build_sha": "sha_old", "config_hash": "c0"},
            {"ts_ms": t0 + 1 * h_ms, "equity_usd": 100_001.0, "build_sha": "sha_new", "config_hash": "c1"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 100_002.0, "build_sha": "sha_new", "config_hash": "c1"},
        ],
    )

    # 2) Listing Short persisted costs_usd (both CLOSE_SHORT trade row AND cumulative ticks.parquet)
    _write_sleeve_artifacts(
        tmp_path / "hl_listing_short_paper",
        [
            {"ts_ms": t0, "equity_usd": 50_000.0, "costs_usd": 0.0, "build_sha": "sha_old", "config_hash": "l0"},
            {"ts_ms": t0 + 1 * h_ms, "equity_usd": 50_080.0, "costs_usd": 20.0, "build_sha": "sha_new", "config_hash": "l1"},
            {"ts_ms": t0 + 3 * h_ms, "equity_usd": 50_155.0, "costs_usd": 45.0, "build_sha": "sha_new", "config_hash": "l1"},
        ],
        [
            {
                "ts_ms": t0 + 3 * h_ms,
                "action": "CLOSE_SHORT",
                "coin": "NEW",
                "costs_usd": 45.0,
                "net_pnl_usd": 155.0,
                "build_sha": "sha_new",
                "config_hash": "l1",
            }
        ],
    )

    # 3) Unallocated Sandbox metamodel & mm_as running 30h with big virtual P&L must NOT pollute portfolio totals or cleanliness!
    _write_sleeve_artifacts(
        tmp_path / "hl_metamodel",
        [
            {"tick_hour_ms": t0, "equity_usd": 10_000.0, "build_sha": "sha_new", "config_hash": "m1"},
            {"tick_hour_ms": t0 + 30 * h_ms, "equity_usd": 10_500.0, "build_sha": "sha_new", "config_hash": "m1"},
        ],
    )
    _write_sleeve_artifacts(
        tmp_path / "hl_mm_paper_queue",
        [
            {"tick_ms": t0, "equity_usd": 10_000.0, "build_sha": "sha_new", "config_hash": "q1"},
            {"tick_ms": t0 + 30 * h_ms, "equity_usd": 10_300.0, "build_sha": "sha_new", "config_hash": "q1"},
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)

    # Check (1) APR uses full 2h valuation interval -> 8.76%
    cd_cur = res["sleeves"]["cross_dex_paper"]["current_epoch"]
    assert cd_cur["net_pnl_usd"] == pytest.approx(2.0)
    assert cd_cur["annualized_apr_pct"] == pytest.approx(8.76, abs=0.02)

    # Check (2) Listing Short fees & fee_to_gross_ratio recognized from costs_usd (45 / (155 + 45) = 0.225)
    ls_cur = res["sleeves"]["listing_short_paper"]["current_epoch"]
    assert ls_cur["fees_usd"] == pytest.approx(45.0)
    assert ls_cur["fee_to_gross_ratio"] == pytest.approx(45.0 / 200.0, rel=1e-3)

    # Also verify cumulative tick-cost delta works when trades.parquet is empty!
    (tmp_path / "hl_listing_short_paper" / "trades.parquet").unlink()
    res_ticks_only = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    assert res_ticks_only["sleeves"]["listing_short_paper"]["current_epoch"]["fees_usd"] == pytest.approx(45.0)

    # Check (3) Unallocated Sandbox sleeves visible per-sleeve, excluded from headline portfolio totals & 24h cleanliness
    assert res["sleeves"]["metamodel"]["current_epoch"]["duration_hours"] == pytest.approx(30.0)
    assert res["sleeves"]["mm_as"]["current_epoch"]["duration_hours"] == pytest.approx(30.0)
    assert res["current_epoch_hours"] == pytest.approx(1.0)  # only cross_dex_paper (1h) is eligible!
    assert res["is_clean_post_deploy_sample"] is False
    assert res["current_epoch_net_pnl_usd"] == pytest.approx(2.0)
    assert sorted(res["portfolio_summary"]["excluded_experimental_sleeves"]) == [
        "listing_short_paper",
        "metamodel",
        "mm_as",
    ]

    # Once Autopilot allocates capital to mm_as_sleeve, it graduates into portfolio totals!
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    (ap_dir / "state.json").write_text(
        json.dumps({"sleeve_allocations_usd": {"mm_as_sleeve": 5_000.0}}),
        encoding="utf-8",
    )
    res_grad = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    assert sorted(res_grad["portfolio_summary"]["excluded_experimental_sleeves"]) == [
        "listing_short_paper",
        "metamodel",
    ]
    assert res_grad["current_epoch_hours"] == pytest.approx(30.0)
    assert res_grad["is_clean_post_deploy_sample"] is True
    assert res_grad["current_epoch_net_pnl_usd"] == pytest.approx(302.0)


def test_pair_controller_unwinds_balanced_retired_pair_until_closed() -> None:
    """Codex P2: retiring a fully balanced pair (ETH=500, BTC=-500) must emit closing unwind actions instead of staying hedged/hold."""
    t0 = 1_796_400_000_000
    ctrl = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.5, "BTC": -0.5}],
        equity_usd=1_000.0,
        opened_ms=t0,
        unhedged_ttl_s=60.0,
        max_residual_usd=25.0,
    )
    # Confirm active ETH/BTC is hedged
    e0 = ctrl.evaluate_pair_states(t0 + 5_000, {"ETH": 500.0, "BTC": -500.0})
    assert e0[0]["status"] == ex.PAIR_STATUS_HEDGED
    assert e0[0]["action"] == ex.PAIR_ACTION_HOLD

    # Now rotate completely to disjoint SOL/AVAX while ETH=500, BTC=-500 still sit balanced on the book!
    ctrl.sync_pair_groups([{"SOL": 0.5, "AVAX": -0.5}], equity_usd=1_000.0, opened_ms=t0 + 10_000)
    e1 = ctrl.evaluate_pair_states(t0 + 15_000, {"ETH": 500.0, "BTC": -500.0, "SOL": 500.0, "AVAX": -500.0})
    by_id = {row["pair_id"]: row for row in e1}
    eth_pid = ex.canonical_pair_id({"ETH": 0.5, "BTC": -0.5})
    sol_pid = ex.canonical_pair_id({"SOL": 0.5, "AVAX": -0.5})

    assert by_id[sol_pid]["status"] == ex.PAIR_STATUS_HEDGED
    assert by_id[sol_pid]["action"] == ex.PAIR_ACTION_HOLD
    assert by_id[eth_pid]["retired"] is True
    assert by_id[eth_pid]["action"] == ex.PAIR_ACTION_TTL_UNWIND_FIRST_LEG
    assert by_id[eth_pid]["reason"] == "retired_pair_unwind"
    assert by_id[eth_pid]["unwind_notional_usd"] == pytest.approx(500.0)
    assert len(by_id[eth_pid]["unwind_legs"]) == 2
    assert {u["coin"]: (u["side"], u["notional_usd"]) for u in by_id[eth_pid]["unwind_legs"]} == {
        "ETH": ("sell", 500.0),
        "BTC": ("buy", 500.0),
    }

    # Once both retired legs close, ETH/BTC is pruned cleanly!
    e2 = ctrl.evaluate_pair_states(t0 + 25_000, {"SOL": 500.0, "AVAX": -500.0})
    assert [row["pair_id"] for row in e2] == [sol_pid]


def test_deploy_epoch_preserves_large_boundary_losses_and_assigns_inherited_trades_to_execution_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: (1) >20% genuine loss across deploy boundary is preserved (only explicit capital_reset breaks continuity); (2) inherited XS close rows belong to their execution epoch."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_v2")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # 1) Exact Codex boundary crash: $100,000 (old SHA) -> $75,000 (new SHA) -> $76,000 (new SHA)
    _write_sleeve_artifacts(
        tmp_path / "hl_spot_perp_paper",
        [
            {"ts_ms": t0, "equity_usd": 100_000.0, "build_sha": "sha_v1", "config_hash": "c1"},
            {"ts_ms": t0 + 1 * h_ms, "equity_usd": 75_000.0, "build_sha": "sha_v2", "config_hash": "c2"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 76_000.0, "build_sha": "sha_v2", "config_hash": "c2"},
        ],
    )

    # 2) Exact Codex inherited-position trade event: XS position opened under sha_v1 closes at 8h during sha_v2 with inherited build_sha="sha_v1" and fee_usd=7.0
    _write_sleeve_artifacts(
        tmp_path / "hl_xsec_alpha_paper",
        [
            {"ts_ms": t0 + 0 * h_ms, "equity_usd": 50_000.0, "tick_costs_usd": 0.0, "build_sha": "sha_v1", "config_hash": "x1"},
            {"ts_ms": t0 + 4 * h_ms, "equity_usd": 50_100.0, "tick_costs_usd": 0.0, "build_sha": "sha_v1", "config_hash": "x1"},
            {"ts_ms": t0 + 6 * h_ms, "equity_usd": 50_100.0, "tick_costs_usd": 0.0, "build_sha": "sha_v2", "config_hash": "x2"},
            {"ts_ms": t0 + 8 * h_ms, "equity_usd": 50_193.0, "tick_costs_usd": 7.0, "build_sha": "sha_v2", "config_hash": "x2"},
            {"ts_ms": t0 + 10 * h_ms, "equity_usd": 50_193.0, "tick_costs_usd": 0.0, "build_sha": "sha_v2", "config_hash": "x2"},
        ],
        [
            {
                "ts_ms": t0 + 8 * h_ms,
                "action": "CLOSE",
                "fee_usd": 7.0,
                "net_pnl_usd": 93.0,
                "build_sha": "sha_v1",  # inherited opening metadata!
                "config_hash": "x1",
            }
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)

    # Check (1): -$24,000 net loss and 25% drawdown preserved across deploy boundary!
    sp_cur = res["sleeves"]["spot_perp_paper"]["current_epoch"]
    assert sp_cur["net_pnl_usd"] == pytest.approx(-24_000.0)
    assert sp_cur["max_dd_pct"] == pytest.approx(25.0)

    # Check (2): Inherited CLOSE at 8h is assigned to sha_v2 (execution epoch), NOT double-counted into sha_v1!
    xs = res["sleeves"]["xsec_alpha_paper"]
    xs_prior = xs["prior_epochs"][0]
    xs_cur = xs["current_epoch"]
    assert xs_prior["trades_count"] == 0
    assert xs_prior["fees_usd"] == pytest.approx(0.0)
    assert xs_cur["trades_count"] == 1
    assert xs_cur["fees_usd"] == pytest.approx(7.0)


def test_deploy_epoch_prefers_epoch_local_cum_costs_and_parses_metamodel_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: (1) cross-deploy Listing Short prefers epoch-local cum costs ($10 old / $15 new, not $25 new); (2) metamodel tick_hour_ms + trade_cost_usd + cost_pnl_usd are parsed."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_v2")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # 1) Cross-deploy Listing Short: entry cost $10 in sha_v1, exit cost $15 in sha_v2 (round-trip CLOSE_SHORT.costs_usd=$25)
    _write_sleeve_artifacts(
        tmp_path / "hl_listing_short_paper",
        [
            {"ts_ms": t0 + 0 * h_ms, "equity_usd": 50_000.0, "costs_usd": 0.0, "build_sha": "sha_v1", "config_hash": "l1"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 49_990.0, "costs_usd": 10.0, "build_sha": "sha_v1", "config_hash": "l1"},
            {"ts_ms": t0 + 4 * h_ms, "equity_usd": 50_075.0, "costs_usd": 25.0, "build_sha": "sha_v2", "config_hash": "l2"},
        ],
        [
            {
                "ts_ms": t0 + 4 * h_ms,
                "action": "CLOSE_SHORT",
                "coin": "NEW",
                "costs_usd": 25.0,
                "net_pnl_usd": 75.0,
                "build_sha": "sha_v2",
                "config_hash": "l2",
            }
        ],
    )

    # 2) Real paper_tracker.run_paper_tick schema for hl_metamodel (tick_hour_ms, cost_pnl_usd, trade_cost_usd)
    _write_sleeve_artifacts(
        tmp_path / "hl_metamodel",
        [
            {"tick_hour_ms": t0 + 0 * h_ms, "equity_usd": 10_000.0, "cost_pnl_usd": -2.5, "build_sha": "sha_v1", "config_hash": "m1"},
            {"tick_hour_ms": t0 + 2 * h_ms, "equity_usd": 10_020.0, "cost_pnl_usd": -1.5, "build_sha": "sha_v1", "config_hash": "m1"},
            {"tick_hour_ms": t0 + 3 * h_ms, "equity_usd": 10_050.0, "cost_pnl_usd": -4.0, "build_sha": "sha_v2", "config_hash": "m2"},
            {"tick_hour_ms": t0 + 6 * h_ms, "equity_usd": 10_110.0, "cost_pnl_usd": -6.0, "build_sha": "sha_v2", "config_hash": "m2"},
        ],
        [
            {"tick_hour_ms": t0 + 3 * h_ms, "coin": "ETH", "trade_cost_usd": 4.0, "build_sha": "sha_v2", "config_hash": "m2"},
            {"tick_hour_ms": t0 + 6 * h_ms, "coin": "SOL", "trade_cost_usd": 6.0, "build_sha": "sha_v2", "config_hash": "m2"},
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    ls = res["sleeves"]["listing_short_paper"]
    assert ls["prior_epochs"][0]["fees_usd"] == pytest.approx(10.0)
    assert ls["current_epoch"]["fees_usd"] == pytest.approx(15.0)  # NOT 25.0!

    mm_ep = res["sleeves"]["metamodel"]
    assert mm_ep["prior_epochs"][0]["fees_usd"] == pytest.approx(4.0)  # |-2.5| + |-1.5| from cost_pnl_usd
    assert mm_ep["current_epoch"]["trades_count"] == 2
    assert mm_ep["current_epoch"]["fees_usd"] == pytest.approx(10.0)  # 4.0 + 6.0 from trade_cost_usd


def test_execute_rebalance_cycle_persists_pair_controller_ttl_across_invocations(tmp_path: Path) -> None:
    """Codex P2: scheduled cycles without an in-memory controller must persist unhedged_since_ms so TTL expiry fires 60s later."""
    t0 = 1_796_400_000_000
    audit_path = tmp_path / "audit.jsonl"
    ctrl_state_path = tmp_path / "pair_controller_state.json"

    meta = {
        "ETH": ex.AssetSpec("ETH", sz_decimals=3, max_leverage=20),
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=20),
    }
    bbo = {
        "ETH": (2_000.0, 2_001.0, t0),
        "BTC": (50_000.0, 50_010.0, t0),
    }
    # ETH-only single-leg fill ($500 long ETH, $0 BTC) on $1,000 account
    acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"ETH": 0.25},
        position_notional_usd={"ETH": 500.0},
        open_orders=[],
        observed_at_ms=t0,
    )
    pair_groups = [{"ETH": 0.5, "BTC": -0.5}]

    # Cycle 1 at t0: initializes unhedged_since_ms=t0 -> chase_second_leg (age 0s < 30s default TTL)
    r1 = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.5, "BTC": -0.5},
        meta,
        bbo,
        ex.DryRunAdapter(),
        audit_log_path=audit_path,
        now_ms=t0,
        pair_groups=pair_groups,
        pair_controller_state_path=ctrl_state_path,
    )
    assert ctrl_state_path.is_file()
    p1 = r1["pair_controller_summary"]["pairs"][0]
    assert p1["action"] == ex.PAIR_ACTION_CHASE_SECOND_LEG
    assert p1["unhedged_age_s"] == pytest.approx(0.0)

    # Cycle 2 at t0 + 60s (fresh call, NO pair_controller passed): restores state -> ttl_unwind_first_leg!
    r2 = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.5, "BTC": -0.5},
        meta,
        bbo,
        ex.DryRunAdapter(),
        audit_log_path=audit_path,
        now_ms=t0 + 60_000,
        pair_groups=pair_groups,
        pair_controller_state_path=ctrl_state_path,
    )
    p2 = r2["pair_controller_summary"]["pairs"][0]
    assert p2["action"] == ex.PAIR_ACTION_TTL_UNWIND_FIRST_LEG
    assert p2["reason"] == "unhedged_ttl_expired"
    assert p2["unhedged_age_s"] == pytest.approx(60.0)


def test_deploy_epoch_prefers_autopilot_portfolio_accounting_over_sleeve_sum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: when Autopilot ticks exist, portfolio totals must reflect Autopilot (CTA/Tier-0/HLP/weights), not raw sleeve sum."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_v2")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    # Flat cross-DEX sleeve ($0 P&L)
    _write_sleeve_artifacts(
        tmp_path / "hl_cross_dex_paper",
        [
            {"ts_ms": t0, "equity_usd": 50_000.0, "build_sha": "sha_v2", "config_hash": "c1"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 50_000.0, "build_sha": "sha_v2", "config_hash": "c1"},
        ],
    )
    # Autopilot has -$1,000 net loss (e.g. from Crisis-CTA sleeve)
    _write_sleeve_artifacts(
        tmp_path / "hl_autopilot",
        [
            {"ts_ms": t0, "equity_usd": 250_000.0, "build_sha": "sha_v2", "config_hash": "a1"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 249_000.0, "build_sha": "sha_v2", "config_hash": "a1"},
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    assert res["current_epoch_net_pnl_usd"] == pytest.approx(-1_000.0)
    assert res["portfolio_summary"]["current_epoch_net_pnl_usd"] == pytest.approx(-1_000.0)
    assert res["sleeves"]["cross_dex_paper"]["current_epoch"]["net_pnl_usd"] == pytest.approx(0.0)


def test_deploy_epoch_rollback_does_not_reuse_pre_rollback_segment_as_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: rollback A -> B -> A before any post-rollback tick must NOT promote stale pre-B segment A as current_epoch."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_A")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    _write_sleeve_artifacts(
        tmp_path / "hl_cross_dex_paper",
        [
            {"ts_ms": t0 + 0 * h_ms, "equity_usd": 100_000.0, "build_sha": "sha_A", "config_hash": "ca"},
            {"ts_ms": t0 + 2 * h_ms, "equity_usd": 100_100.0, "build_sha": "sha_A", "config_hash": "ca"},
            {"ts_ms": t0 + 3 * h_ms, "equity_usd": 100_100.0, "build_sha": "sha_B", "config_hash": "cb"},
            {"ts_ms": t0 + 5 * h_ms, "equity_usd": 100_250.0, "build_sha": "sha_B", "config_hash": "cb"},
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    ep = res["sleeves"]["cross_dex_paper"]
    assert ep["current_epoch"] is None
    assert len(ep["prior_epochs"]) == 2
    assert ep["prior_epochs"][0]["build_sha"] == "sha_A"
    assert ep["prior_epochs"][1]["build_sha"] == "sha_B"


def test_pair_controller_accounts_for_offsetting_shared_leg_when_exchange_nets_to_zero() -> None:
    """Codex P2: opposing shared legs (ETH=+500/BTC=-500 & BTC=+500/SOL=-500) netting BTC=0 must evaluate hedged when ETH/SOL are filled, and still flag single-leg when only ETH is filled."""
    t0 = 1_796_400_000_000
    ctrl = ex.PairExecutionController.from_pair_groups(
        [{"ETH": 0.5, "BTC": -0.5}, {"BTC": 0.5, "SOL": -0.5}],
        equity_usd=1_000.0,
        opened_ms=t0,
        unhedged_ttl_s=60.0,
        max_residual_usd=25.0,
    )

    # Case 1: Both ETH=+500 and SOL=-500 are filled; BTC nets to 0 on exchange -> both pairs hedged/hold!
    both_filled = ctrl.evaluate_pair_states(t0 + 5_000, {"ETH": 500.0, "SOL": -500.0})
    assert all(row["status"] == ex.PAIR_STATUS_HEDGED for row in both_filled)
    assert all(row["action"] == ex.PAIR_ACTION_HOLD for row in both_filled)
    assert all(row["residual_usd"] == pytest.approx(0.0) for row in both_filled)

    # Case 2: Only ETH=+500 filled (SOL=0, BTC=0) -> Pair 1 must STILL report unhedged +$500 residual!
    eth_only = ctrl.evaluate_pair_states(t0 + 6_000, {"ETH": 500.0})
    by_id = {row["pair_id"]: row for row in eth_only}
    eth_btc_pid = ex.canonical_pair_id({"ETH": 0.5, "BTC": -0.5})
    assert by_id[eth_btc_pid]["status"] == ex.PAIR_STATUS_PARTIAL_UNHEDGED
    assert by_id[eth_btc_pid]["action"] == ex.PAIR_ACTION_CHASE_SECOND_LEG
    assert by_id[eth_btc_pid]["residual_usd"] == pytest.approx(500.0)

    # Parity audit must also recognize netted shared legs (ETH=500, SOL=-500, BTC=0) as 100% covered!
    parity_both = ex.audit_paired_universe_parity(
        {"ETH": 500.0, "SOL": -500.0},
        [{"ETH": 0.5, "BTC": -0.5}, {"BTC": 0.5, "SOL": -0.5}],
    )
    assert parity_both["parity_ok"] is True
    assert parity_both["paired_coverage_ratio"] == pytest.approx(1.0)
    assert parity_both["unpaired_coins"] == []

    # And when only ETH=500 is held (SOL=0, BTC=0), parity audit still flags ETH as unpaired!
    parity_single = ex.audit_paired_universe_parity(
        {"ETH": 500.0},
        [{"ETH": 0.5, "BTC": -0.5}, {"BTC": 0.5, "SOL": -0.5}],
    )
    assert parity_single["parity_ok"] is False
    assert parity_single["unpaired_coins"] == ["ETH"]


def test_metamodel_config_hash_stable_across_dynamic_alo_throttle_changes(tmp_path: Path) -> None:
    """Codex P2: dynamic live ALO fill-rate throttle scaling must NOT change config_hash across metamodel ticks."""
    import numpy as np
    from hl_quant import alpha_families as af
    from hl_quant import paper_tracker as pt

    t0 = 1_796_000_000_000
    h_ms = 3_600_000
    hours = np.array([t0 + i * h_ms for i in range(48)], dtype="int64")
    idx = pd.Index(hours, name="hour_ms")

    def _df(val: float) -> pd.DataFrame:
        return pd.DataFrame({"ETH": np.full(len(hours), val), "BTC": np.full(len(hours), val)}, index=idx)

    market = af.WideMarket(
        hours=hours,
        coins=["ETH", "BTC"],
        hl_close=_df(2_000.0),
        hl_ret_next=_df(0.0),
        hl_fund_next=_df(0.0001),
        hl_rate_h=_df(0.0001),
        hl_notional=_df(10_000_000.0),
        bybit_close=_df(2_000.0),
        bybit_ret_next=_df(0.0),
        bybit_fund_next=_df(0.0),
        bybit_rate_h=_df(0.0),
        bybit_notional=_df(10_000_000.0),
        binance_close=_df(2_000.0),
        binance_ret_next=_df(0.0),
        binance_fund_next=_df(0.0),
        binance_rate_h=_df(0.0),
        binance_notional=_df(10_000_000.0),
        okx_close=_df(2_000.0),
        okx_ret_next=_df(0.0),
        okx_fund_next=_df(0.0),
        okx_rate_h=_df(0.0),
        okx_notional=_df(10_000_000.0),
    )
    quotes = {
        "ETH": pt.L2Quote(coin="ETH", best_bid=1_999.9, best_ask=2_000.1, mid_px=2_000.0, spread_bps=1.0, top5_bid_usd=100_000.0, top5_ask_usd=100_000.0),
        "BTC": pt.L2Quote(coin="BTC", best_bid=49_999.0, best_ask=50_001.0, mid_px=50_000.0, spread_bps=0.4, top5_bid_usd=200_000.0, top5_ask_usd=200_000.0),
    }

    base_sleeves = pt.scale_high_turnover_sleeves(pt.default_frozen_metamodel(), xs_scale=0.0)
    throttled_80 = pt.apply_alo_fill_rate_throttle(base_sleeves, 80.0)
    throttled_50 = pt.apply_alo_fill_rate_throttle(base_sleeves, 50.0)

    r1 = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "mm1",
        sleeves=throttled_80,
        config_sleeves=base_sleeves,
        static_config_overrides={"apply_testnet_alo_throttle": True, "xs_turnover_scale": 0.0},
    )
    r2 = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "mm2",
        sleeves=throttled_50,
        config_sleeves=base_sleeves,
        static_config_overrides={"apply_testnet_alo_throttle": True, "xs_turnover_scale": 0.0},
    )
    assert r1["status"] == "ok" and r2["status"] == "ok"
    s1 = json.loads((tmp_path / "mm1" / "state.json").read_text())
    s2 = json.loads((tmp_path / "mm2" / "state.json").read_text())
    assert s1["config_hash"] == s2["config_hash"]

    # Changing a static execution setting (e.g. hl_fee_bps) MUST produce a distinct config_hash!
    r3 = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "mm3",
        sleeves=throttled_80,
        hl_fee_bps=2.5,
        config_sleeves=base_sleeves,
        static_config_overrides={"apply_testnet_alo_throttle": True, "xs_turnover_scale": 0.0},
    )
    assert r3["status"] == "ok"
    s3 = json.loads((tmp_path / "mm3" / "state.json").read_text())
    assert s3["config_hash"] != s1["config_hash"]


def test_deploy_epoch_consumes_mm_cum_maker_fees_and_fills_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: hl_mm_paper_queue ticks with cum_maker_fees_usd and fills_count must populate epoch fees_usd and trades_count."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_v2")
    h_ms = 3_600_000
    t0 = 1_796_000_000_000

    _write_sleeve_artifacts(
        tmp_path / "hl_mm_paper_queue",
        [
            {"tick_ms": t0 + 0 * h_ms, "equity_usd": 10_000.0, "cum_maker_fees_usd": 0.0, "fills_count": 0, "build_sha": "sha_v1", "config_hash": "q1"},
            {"tick_ms": t0 + 2 * h_ms, "equity_usd": 10_040.0, "cum_maker_fees_usd": 12.0, "fills_count": 20, "build_sha": "sha_v1", "config_hash": "q1"},
            {"tick_ms": t0 + 3 * h_ms, "equity_usd": 10_070.0, "cum_maker_fees_usd": 20.0, "fills_count": 35, "build_sha": "sha_v2", "config_hash": "q2"},
            {"tick_ms": t0 + 5 * h_ms, "equity_usd": 10_120.0, "cum_maker_fees_usd": 30.0, "fills_count": 55, "build_sha": "sha_v2", "config_hash": "q2"},
        ],
    )

    res = td.compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    mm_ep = res["sleeves"]["mm_as"]
    assert mm_ep["prior_epochs"][0]["fees_usd"] == pytest.approx(12.0)
    assert mm_ep["prior_epochs"][0]["trades_count"] == 20
    assert mm_ep["current_epoch"]["fees_usd"] == pytest.approx(18.0)  # 30.0 - 12.0
    assert mm_ep["current_epoch"]["trades_count"] == 35  # 55 - 20
    assert mm_ep["current_epoch"]["fee_to_gross_ratio"] == pytest.approx(18.0 / (80.0 + 18.0), rel=1e-3)
