"""Focused regression tests for live-data math, accounting, windowing, and diagnostics audit fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import pytest

from hl_quant.analytics import desk_payload, performance
from hl_quant.diagnostics.telemetry import attribution, deploy_epochs, gates, trades
from hl_quant import (
    hl_activity_log,
    hl_payback,
    hl_portfolio_compare,
    hl_position_spread,
    hl_promoted_alpha_pool,
)
from hl_quant.portfolio.promoted_pool_allocation import apply_display_sharpe_floor


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- 1. hl_payback.py


def test_autopilot_payback_no_overlay_double_count_and_cta_zero_alloc(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 10 * 86_400_000, "net_equity_usd": 250_000.0, "rebalance_cost_usd": 0.0},
            {"tick_ms": now_ms, "net_equity_usd": 250_110.0, "rebalance_cost_usd": 0.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    # All three cumulative overlay amounts are ALREADY included inside sleeve_cum_pnl_usd / cum_tier0_lending_yield_usd:
    # - spot_perp_paper: +100 base + 12 yield_collateral + 8 portable_alpha = +120
    # - tier0_lending_reserve: +50 base + 5 margin_netting_recycle = +55
    # - crisis_cta at 0% allocation: net sleeve_cum_pnl = -45 (gross -25 minus cta_cum_cost 20)
    # - rebalance cost = 20 -> total net PnL = 120 + 55 - 45 - 20 = +110 (equity = 250,110)
    ov = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_110.0,
            "net_equity_usd": 250_110.0,
            "cum_rebalance_cost_usd": 20.0,
            "cum_tier0_lending_yield_usd": 55.0,
            "cum_yield_collateral_usd": 12.0,
            "cum_margin_netting_recycle_usd": 5.0,
            "cum_portable_alpha_net_pnl_usd": 8.0,
            "sleeve_cum_pnl_usd": {
                "spot_perp_paper": 120.0,
                "tier0_lending_reserve": 55.0,
                "crisis_cta": -45.0,
            },
            "cta_state": {
                "weights": {},
                "gross_leverage": 0.0,
                "legacy_net_cost_usd": 0.0,
                "cum_turnover_cost_usd": 20.0,
                "cum_cost_usd": 20.0,
            },
            "sleeves": [
                {"name": "spot_perp_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "tier0_lending_reserve", "allocation_usd": 150_110.0, "actual_weight_pct": 60.0},
                {"name": "crisis_cta", "allocation_usd": 0.0, "actual_weight_pct": 0.0},
            ],
            "risk_telemetry": {
                "tier0_lending_apr_pct": 5.0,
                "capital_efficiency": {
                    "yield_bearing_margin_enabled": True,
                    "standing_margin_netting_recycle_enabled": True,
                    "portfolio_incremental_apr_pct": 0.5,
                    "recycled_hc_margin_usd": 10_000.0,
                },
                "portable_alpha": {
                    "enabled": True,
                    "overlay_usd": {"spot_perp_paper": 5_000.0},
                },
            },
        }
    }
    payload = hl_payback.build_payback_payload(tmp_path, overview=ov, now_utc=now)
    ap_row = next(s for s in payload["strategies"] if s["strategy_id"] == "autopilot")
    # Must NOT double-count 12 + 5 + 8 = 25 into earned_carry_usd:
    assert ap_row["earned_carry_usd"] == pytest.approx(175.0, abs=0.01)
    # Grossed-up crisis_cta = -45 + 20 = -25; sunk_entry_fees = 20 (rebal) + 20 (cta) = 40; basis_mtm = 0
    assert ap_row["alpha_price_pnl_by_sleeve_usd"]["crisis_cta"] == pytest.approx(-25.0, abs=0.01)
    assert ap_row["sunk_entry_fees_usd"] == pytest.approx(40.0, abs=0.01)
    assert ap_row["basis_mtm_usd"] == pytest.approx(0.0, abs=0.01)


def test_testnet_payback_uses_live_equity_and_net_external_flow(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    ov = {
        "attribution": {
            "observed_at_ms": now_ms - 60_000,
            "deposited_capital_usd": 1_150.0,
            "net_external_flow_usd": 650.0,  # $500 withdrawn
            "equity_usd": 586.56,
            "funding_pnl_usd": -2.0,
            "fees_usd": -4.0,
            "realized_price_pnl_usd": -50.0,
            "unrealized_price_pnl_usd": -7.44,
            "open_positions_count": 0,
            "per_coin": [],
        },
        "testnet_risk": {
            "observed_at_ms": now_ms,
            "equity_usd": 586.56,
            "open_positions": 0,
            "per_coin": [],
        },
    }
    payload = hl_payback.build_payback_payload(tmp_path, overview=ov, now_utc=now)
    tn_row = next(s for s in payload["strategies"] if s["strategy_id"] == "testnet_alo_live")
    assert tn_row["current_equity_usd"] == pytest.approx(586.56, abs=0.01)
    assert tn_row["starting_capital_usd"] == pytest.approx(650.0, abs=0.01)
    assert tn_row["net_delta_usd"] == pytest.approx(-63.44, abs=0.01)
    # Negative daily carry must suppress fee_to_carry_ratio (not divide by abs(daily_carry)).
    tn_churn = next(c for c in payload["churn_detectors"] if c["strategy_id"] == "testnet_alo_live")
    assert tn_churn["fee_to_carry_ratio"] is None


def test_payback_suppresses_disabled_metamodel_and_reconciles_spot_perp(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    mm_dir = tmp_path / "hl_metamodel"
    mm_dir.mkdir(parents=True)
    _write_json(
        mm_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_500.0,
            "cum_funding_usd": -100.0,
            "cum_costs_usd": 400.0,
            "positions": {"BTC": {"hl_weight": -0.25, "cex_weight": 0.25, "cex_venue": "okx"}},
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 5 * 86_400_000, "equity_usd": 100_000.0, "cost_pnl_usd": 100.0},
            {"tick_ms": now_ms, "equity_usd": 99_500.0, "cost_pnl_usd": 300.0},
        ]
    ).to_parquet(mm_dir / "ticks.parquet", index=False)
    _write_json(
        tmp_path / "hl_worker_status.json",
        {"jobs": [{"name": "metamodel_paper", "enabled": False, "state": "disabled"}]},
    )

    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    _write_json(
        sp_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_940.0,
            "cum_funding_usd": 20.0,
            "cum_basis_mtm_usd": -10.0,
            "cum_collateral_yield_usd": 15.0,
            "cum_costs_usd": 85.0,
            "closed_positions_count": 2,
            "positions": {},
        },
    )
    # One row has final_net_pnl_usd with staking/collateral yield, one legacy row lacks final_net_pnl_usd
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 10_000_000, "action": "OPEN", "base_symbol": "BTC", "cost_usd": 20.0},
            {
                "tick_ms": now_ms - 5_000_000,
                "action": "CLOSE",
                "base_symbol": "BTC",
                "cost_usd": 20.0,
                "round_trip_cost_usd": 40.0,
                "funding_pnl_usd": 10.0,
                "basis_pnl_usd": -5.0,
                "final_net_pnl_usd": -20.0,  # implies +15 collateral yield
                "paid_back": False,
            },
            {"tick_ms": now_ms - 4_000_000, "action": "OPEN", "base_symbol": "ETH", "cost_usd": 22.5},
            {
                "tick_ms": now_ms - 1_000_000,
                "action": "CLOSE",
                "base_symbol": "ETH",
                "cost_usd": 22.5,
                "round_trip_cost_usd": 45.0,
                "funding_pnl_usd": 10.0,
                "basis_pnl_usd": -5.0,
                "final_net_pnl_usd": None,
                "paid_back": False,
            },
        ]
    ).to_parquet(sp_dir / "trades.parquet", index=False)

    pb_payload = hl_payback.build_payback_payload(tmp_path, now_utc=now)
    mm_row = next(s for s in pb_payload["strategies"] if s["strategy_id"] == "metamodel_paper")
    assert mm_row["open_positions_count"] == 0
    assert mm_row["current_net_apr_pct"] == 0.0
    assert not any(p["strategy_id"] == "metamodel_paper" for p in pb_payload["open_positions"])
    mm_churn = next(c for c in pb_payload["churn_detectors"] if c["strategy_id"] == "metamodel_paper")
    assert mm_churn["fee_to_carry_ratio"] is None

    sp_pb_sum = next(s for s in pb_payload["closed_summary"] if s["strategy_id"] == "spot_perp_paper")
    tr_payload = trades.build_trades_payload(tmp_path, strategy="spot_perp_paper", status="closed")
    sp_tr_sum = tr_payload["summary_by_strategy"]["spot_perp_paper"]
    assert sp_pb_sum["realized_net_pnl_usd"] == pytest.approx(sp_tr_sum["realized_net_pnl_usd"], abs=0.01)


# --------------------------------------------------------------------------- 2. Trade PnL identity


def test_trade_pnl_identity_open_pool_boros_and_closed_spot_perp(tmp_path: Path) -> None:
    now_ms = 1_796_000_000_000
    # Open promoted_alpha_pool_paper with price PnL
    pool_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    pool_dir.mkdir(parents=True)
    _write_json(
        pool_dir / "state.json",
        {
            "last_tick_ms": now_ms,
            "positions": {
                "ETH": {
                    "coin": "ETH",
                    "notional_usd": 5_000.0,
                    "opened_ms": now_ms - 10 * 3_600_000,
                    "cum_funding_usd": 2.0,
                    "cum_price_pnl_usd": 35.0,
                    "cum_cost_usd": 4.0,
                    "net_pnl_usd": 33.0,
                }
            },
        },
    )
    # Open boros_paper with YU mtm_value_usd
    boros_dir = tmp_path / "hl_boros_paper"
    boros_dir.mkdir(parents=True)
    _write_json(
        boros_dir / "state.json",
        {
            "last_tick_ms": now_ms,
            "positions": {
                "101": {
                    "market_id": "101",
                    "symbol": "BTC-YU",
                    "notional_usd": 10_000.0,
                    "opened_ms": now_ms - 12 * 3_600_000,
                    "cum_funding_usd": 5.0,
                    "mtm_value_usd": 25.0,
                    "cum_cost_usd": 6.0,
                    "net_pnl_usd": 24.0,
                }
            },
        },
    )
    # Closed spot_perp_paper with staking/collateral yield residual
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    _write_json(sp_dir / "state.json", {"last_tick_ms": now_ms})
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 48 * 3_600_000, "action": "OPEN", "base_symbol": "SOL", "cost_usd": 5.0, "notional_usd": 10_000.0},
            {
                "tick_ms": now_ms - 3_600_000,
                "action": "CLOSE",
                "base_symbol": "SOL",
                "notional_usd": 10_000.0,
                "cost_usd": 5.0,
                "round_trip_cost_usd": 10.0,
                "funding_pnl_usd": 15.0,
                "basis_pnl_usd": -2.0,
                "final_net_pnl_usd": 18.0,  # implies +15.0 collateral/staking yield
                "paid_back": True,
            },
        ]
    ).to_parquet(sp_dir / "trades.parquet", index=False)

    all_trades = trades.build_trades_payload(tmp_path, status="all")["trades"]
    by_strat = {t["strategy"]: t for t in all_trades}
    for sid in ("promoted_alpha_pool_paper", "boros_paper", "spot_perp_paper"):
        row = by_strat[sid]
        assert row["gross_alpha_usd"] - row["round_trip_cost_usd"] == pytest.approx(row["net_pnl_usd"], abs=1e-4)
    assert by_strat["promoted_alpha_pool_paper"]["payback_achieved"] is True
    assert by_strat["promoted_alpha_pool_paper"]["live_health"]["payback_progress_pct"] == 100.0
    assert by_strat["boros_paper"]["payback_achieved"] is True
    assert by_strat["spot_perp_paper"]["collateral_yield_usd"] == pytest.approx(15.0, abs=1e-4)


# --------------------------------------------------------------------------- 3. hl_portfolio_compare.py


def test_portfolio_compare_consistency_cta_mm_metamodel_and_statarb_cash(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 251_000.0,
            "net_equity_usd": 250_500.0,
            "cta_state": {
                "weights": {f"COIN{i}": 0.05 for i in range(22)},
                "cum_pnl_usd": 0.0,
            },
            "sleeve_allocations_usd": {"crisis_cta": 0.0},
            "sleeves": [],
        },
    )
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {"summaries": {f"C{i}": {"coin": f"C{i}", "inventory_usd": 0.0} for i in range(68)}},
    )
    _write_json(
        tmp_path / "hl_metamodel" / "state.json",
        {"starting_capital_usd": 100_000.0, "equity_usd": 99_000.0, "positions": {"BTC": {"last_hl_px": 90_000.0}}},
    )
    _write_json(
        tmp_path / "hl_worker_status.json",
        {"jobs": [{"name": "metamodel_paper", "enabled": False, "state": "disabled"}]},
    )
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 97_726.0,
            "free_cash_usd": 0.0,
            "idle_cash_usd": 0.0,
            "swept_treasury_usd": 0.0,
            "positions": {},
        },
    )
    analytics = {
        "leaderboard": [
            {"id": "autopilot", "name": "Autopilot", "equity_usd": 251_000.0, "net_returns": {"all_time": 0.2}},
            {"id": "crisis_cta", "name": "Crisis CTA", "equity_usd": 0.0, "net_returns": {"all_time": 0.0}},
            {"id": "mm_paper_queue", "name": "MM Queue", "equity_usd": 10_000.0, "net_returns": {"all_time": 0.0}},
            {"id": "metamodel", "name": "Metamodel", "equity_usd": 99_000.0, "net_returns": {"all_time": -1.0}},
            {"id": "stat_arb_paper", "name": "Stat-Arb", "equity_usd": 97_726.0, "net_returns": {"all_time": -2.274}},
        ],
        "curves": {},
    }
    payload = hl_portfolio_compare.build_portfolio_compare_payload(tmp_path, analytics=analytics, portfolio_specs=[])
    by_id = {p["id"]: p for p in payload["portfolios"]}

    ap = by_id["autopilot"]
    assert ap["equity_usd"] == pytest.approx(250_500.0)
    assert ap["net_equity_usd"] == pytest.approx(250_500.0)
    assert ap["gross_equity_usd"] == pytest.approx(251_000.0)
    assert ap["pnl_usd"] == pytest.approx(500.0)
    assert by_id["crisis_cta"]["positions_count"] == 0
    assert by_id["mm_paper_queue"]["positions_count"] == 0
    assert by_id["metamodel"]["status"] == "paused"
    assert by_id["metamodel"]["positions_count"] == 0
    sa = by_id["stat_arb_paper"]
    assert sa["free_cash_usd"] > 0.0 or sa["idle_cash_usd"] > 0.0
    assert sa["idle_cash_usd"] == pytest.approx(97_726.0)


# --------------------------------------------------------------------------- 4. Window slicing & performance warning


def test_performance_datetime_no_userwarning() -> None:
    idx = pd.Index(["2026-12-01", "2026-12-02T00:00:00Z", "2026-12-03"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        mask = performance._consecutive_day_step_mask(idx)
    assert mask is not None and bool(np.all(mask))
    assert not [w for w in caught if "Could not infer format" in str(w.message)]


def test_analytics_and_attribution_window_slicing(tmp_path: Path) -> None:
    now_dt = datetime.now(tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    rows = [
        {
            "tick_ms": int((now_dt - timedelta(days=10 - i)).timestamp() * 1000),
            "equity_usd": 250_000.0 + i * 100.0,
            "gross_equity_usd": 250_000.0 + i * 100.0,
            "net_equity_usd": 250_000.0 + i * 90.0,
            "tier0_lending_apr_pct": 5.0,
            "rebalance_cost_usd": 5.0 if i == 10 else 0.0,
        }
        for i in range(11)
    ]
    pd.DataFrame(rows).to_parquet(ap_dir / "ticks.parquet", index=False)
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 251_000.0,
            "net_equity_usd": 250_900.0,
            "last_tick_ms": rows[-1]["tick_ms"],
            "sleeves": [{"name": "spot_perp_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0}],
        },
    )
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"tick_ms": r["tick_ms"], "equity_usd": 100_000.0 + idx * 50.0}
            for idx, r in enumerate(rows)
        ]
    ).to_parquet(sp_dir / "ticks.parquet", index=False)

    p_itd = desk_payload.build_desk_analytics_payload(tmp_path, window="itd")
    p_7d = desk_payload.build_desk_analytics_payload(tmp_path, window="7d")
    assert p_itd["tier0_benchmark"]["days_observed"] > p_7d["tier0_benchmark"]["days_observed"]
    lb_ap_7d = next(r for r in p_7d["leaderboard"] if r["id"] == "autopilot")
    assert lb_ap_7d["window"] == "7d"
    assert lb_ap_7d["window_return_pct"] is not None

    attr_7d = attribution.build_autopilot_attribution_payload(tmp_path, window="7d", now_ms=rows[-1]["tick_ms"])
    assert attr_7d["reconciliation"]["window"] == "7d"
    sp_sl = next(s for s in attr_7d["sleeves"] if s["sleeve"] == "spot_perp_paper")
    assert sp_sl["pnl_window_usd"] is not None and sp_sl["pnl_window_usd"] > 0.0


# --------------------------------------------------------------------------- 5. Spot+Perp spread history @142


def test_position_spread_history_resolves_spot_pair_index(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "positions": {
                "BTC": {
                    "direction": "forward",
                    "spot_pair": "@142",
                    "entry_spot_px": 90_000.0,
                    "entry_perp_px": 90_050.0,
                    "last_spot_px": 90_100.0,
                    "last_perp_px": 90_140.0,
                }
            }
        },
    )
    info = hl_position_spread.resolve_position(
        json.loads((tmp_path / "hl_spot_perp_paper" / "state.json").read_text(encoding="utf-8")),
        "spot_perp_paper",
        "BTC",
        data_root=tmp_path,
    )
    assert info is not None
    spot_leg = next(lg for lg in info["legs"] if lg["venue"] == "hl_spot")
    assert spot_leg["fetch_venue"] == "hl"
    assert spot_leg["fetch_symbol"] == "@142"

    # Also verify fallback lookup from snapshot.json when state lacks spot_pair.
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"opportunities": [{"base_symbol": "SOL", "spot_pair": "@156"}]},
    )
    info_fb = hl_position_spread.resolve_position(
        {"positions": {"SOL": {"direction": "forward", "entry_spot_px": 150.0, "entry_perp_px": 150.2}}},
        "spot_perp_paper",
        "SOL",
        data_root=tmp_path,
    )
    assert info_fb is not None
    assert next(lg for lg in info_fb["legs"] if lg["venue"] == "hl_spot")["fetch_symbol"] == "@156"


# --------------------------------------------------------------------------- 6. Activity log "· nan"


def test_activity_log_sanitizes_nan_reason(tmp_path: Path) -> None:
    cd_dir = tmp_path / "hl_cross_dex_paper"
    cd_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "ts_ms": 1_796_000_000_000,
                "action": "CLOSE",
                "coin": "ETH",
                "notional_usd": 5_000.0,
                "final_net_pnl_usd": 12.5,
                "exit_reason": float("nan"),
                "reason": "nan",
            }
        ]
    ).to_parquet(cd_dir / "trades.parquet", index=False)
    payload = hl_activity_log.build_activity_log_payload(tmp_path, tail_fn=lambda _p, _n: [])
    ev = payload["events"][0]
    assert "nan" not in ev["detail_en"].lower()
    assert "nan" not in ev["detail_ru"].lower()


# --------------------------------------------------------------------------- 7. deploy_epochs cap & gates fallback


def test_deploy_epochs_caps_prior_list_and_keeps_totals(tmp_path: Path) -> None:
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    base_ms = 1_795_000_000_000
    rows = []
    for i in range(15):
        sha = f"sha_{i:02d}"
        rows.append({"tick_ms": base_ms + (i * 2) * 3_600_000, "equity_usd": 100_000.0 + i * 10.0, "build_sha": sha, "config_hash": "cfg"})
        rows.append({"tick_ms": base_ms + (i * 2 + 1) * 3_600_000, "equity_usd": 100_000.0 + i * 10.0 + 5.0, "build_sha": sha, "config_hash": "cfg"})
    pd.DataFrame(rows).to_parquet(sp_dir / "ticks.parquet", index=False)
    res = deploy_epochs.compute_deploy_epoch_comparison(tmp_path, build_sha="sha_14")
    sp = res["sleeves"]["spot_perp_paper"]
    assert len(sp["prior_epochs"]) == deploy_epochs.MAX_PRIOR_EPOCHS
    assert sp["prior_epochs_truncated_count"] == 4
    assert sp["prior_epochs_total_count"] == 14
    # Portfolio summary prior PnL covers ALL 14 prior epochs (14 * $5 + 13 * $5 = $135, wait: anchor deltas sum = 140 - 5 = 135).
    assert res["prior_epochs_net_pnl_usd"] == pytest.approx(135.0, abs=0.01)


def test_gates_closed_trades_fallback_prevents_zero_evaluated(tmp_path: Path) -> None:
    xs_dir = tmp_path / "hl_xsec_alpha_paper"
    xs_dir.mkdir(parents=True)
    now_ms = 1_796_000_000_000
    _write_json(xs_dir / "state.json", {"last_tick_ms": now_ms})
    pd.DataFrame(
        [
            {
                "tick_ms": now_ms - (i + 1) * 60_000,
                "action": "CLOSE",
                "coin": f"C{i}",
                "final_net_pnl_usd": -1.0,
                "round_trip_cost_usd": 1.0,
                "paid_back": False,
            }
            for i in range(13)
        ]
    ).to_parquet(xs_dir / "trades.parquet", index=False)
    g = gates.build_gates_diagnostics_payload(tmp_path, window="24h")
    xs = g["by_strategy"]["xsec_alpha_paper"]
    assert xs["passed_but_failed_payback_24h"] == 13
    assert xs["total_evaluated"] == 13
    assert xs["passed"] == 13
    assert xs["pass_rate_scope"] == "closed_trades_fallback"


# --------------------------------------------------------------------------- 8. hl_promoted_alpha_pool.py


def test_promoted_pool_count_reconciliation_and_sharpe_floor(tmp_path: Path) -> None:
    models = [
        {"public_id": f"m_act_{i}", "status": "active", "active_signal": True, "quarantined": False, "live_hours": 120.0, "live_sharpe": -18.7}
        for i in range(3)
    ] + [
        {"public_id": "m_cap_0", "status": "active", "active_signal": False, "capacity_excluded": True, "quarantined": False, "live_hours": 0.0, "live_sharpe": None},
        {"public_id": "m_def_0", "status": "active", "active_signal": False, "deferred_reason": "budget", "quarantined": False, "live_hours": 200.0, "live_sharpe": 1.5},
        {"public_id": "m_q_0", "status": "quarantined", "active_signal": False, "quarantined": True, "live_hours": 200.0, "live_sharpe": -2.0},
        {"public_id": "m_ret_0", "status": "retired", "active_signal": False, "quarantined": False, "live_hours": 0.0, "live_sharpe": None},
    ]
    part = hl_promoted_alpha_pool._partition_model_counts(models)
    assert part == {
        "active_models": 3,
        "quarantined_models": 1,
        "retired_models": 1,
        "capacity_excluded_models": 1,
        "deferred_models": 1,
        "inactive_signal_models": 0,
    }
    assert sum(part.values()) == len(models)

    floored = apply_display_sharpe_floor(models, min_hours=hl_promoted_alpha_pool.MIN_DISPLAY_SHARPE_HOURS)
    by_id = {m["public_id"]: m for m in floored}
    assert by_id["m_act_0"]["live_sharpe"] is None  # 120h < 168h
    assert by_id["m_def_0"]["live_sharpe"] == 1.5  # 200h >= 168h

    grad = hl_promoted_alpha_pool.evaluate_promoted_pool_graduation(
        {
            "integrity_errors": [],
            "policy": {"max_single_model_share": 0.25},
            "models": [
                {
                    "public_id": f"m{i}",
                    "status": "active",
                    "quarantined": False,
                    "capacity_excluded": False,
                    "active_signal": True,
                    "effective_tier": "shadow",
                    "ensemble_share": 0.10,
                }
                for i in range(10)
            ],
        },
        {"equity_usd": 52_000.0, "starting_capital_usd": 50_000.0, "positions_count": 5, "net_btc_beta": 0.01, "trailing_dd_pct": 0.5},
        policy=hl_promoted_alpha_pool.PromotedPoolGraduationPolicy(sandbox_min_models=2, min_active_models=2),
    )
    assert grad["concentration_within_limit"] is True
    assert "shadow_models_unisolated" in grad["blocking_reasons"]
