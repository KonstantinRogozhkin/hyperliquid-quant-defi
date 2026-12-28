from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant.api.app import create_app
from hl_quant.diagnostics.doctor import compute_job_phase_sla
from hl_quant.hl_boros_paper import BorosPaperConfig, _evaluate_candidate_full
from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_telemetry_diagnostics import (
    append_trade_timeline_snapshot,
    finalize_closed_position_timeline,
    make_trade_id,
    record_gate_rejection,
)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _seed_anomaly_rich_workspace(tmp_path: Path) -> int:
    """Seed a deterministic workspace reproducing all 12 invariant violations + telemetry edge cases."""
    now_dt = datetime.now(tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    now_ms = int(now_dt.timestamp() * 1000)
    t_start_ms = now_ms - 5 * 86_400_000

    # 1. Autopilot: unattributed PnL -$19.23 (INV-01), 3 ping-pong rebalances in 85m > 50% NAV (INV-02),
    #    HLP dropped from 0.0764 -> 0.0 within 96h lockup (INV-03), residual hyperevm_yield_stack at 3.6%.
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 249_912.16,
            "net_equity_usd": 249_912.16,
            "gross_share_price": 0.999649,
            "net_share_price": 0.999649,
            "hwm_net_share_price": 1.0,
            "cum_mgmt_fee_usd": 35.97,
            "cum_mgmt_fee_on_passive_reserves_usd": 28.56,
            "cum_perf_fee_usd": 0.0,
            "accrued_perf_fee_usd": 0.0,
            "cum_rebalance_cost_usd": 49.24,
            "cum_turnover_usd": 341_273.35,
            "hlp_last_deposit_ts_ms": now_ms - 10 * 3_600_000,
            "last_tick_ms": now_ms,
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_cum_pnl_usd": {
                "spot_perp_paper": 6.60,
                "tier0_lending_reserve": 10.00,
            },
            "sleeves": [
                {
                    "name": "spot_perp_paper",
                    "category": "Market Neutral",
                    "target_weight_pct": 30.0,
                    "actual_weight_pct": 30.0,
                    "drift_pct": 0.0,
                    "allocation_usd": 75_000.0,
                },
                {
                    "name": "hyperevm_yield_stack",
                    "category": "Yield",
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 3.6,
                    "drift_pct": 3.6,
                    "allocation_usd": 9_000.0,
                },
                {
                    "name": "hlp_savings_reserve",
                    "category": "Reserve",
                    "target_weight_pct": 3.6,
                    "actual_weight_pct": 0.0,
                    "drift_pct": -3.6,
                    "allocation_usd": 0.0,
                },
                {
                    "name": "tier0_lending_reserve",
                    "category": "Reserve",
                    "target_weight_pct": 66.4,
                    "actual_weight_pct": 66.4,
                    "drift_pct": 0.0,
                    "allocation_usd": 165_912.16,
                },
            ],
            "sleeve_allocations_usd": {
                "spot_perp_paper": 75_000.0,
                "hyperevm_yield_stack": 9_000.0,
                "hlp_savings_reserve": 0.0,
                "tier0_lending_reserve": 165_912.16,
            },
            "risk_telemetry": {
                "tier0_lending_apr_pct": 11.24,
                "hlp_reserve_apr_pct": 14.0,
                "tier0_reserve_pct": 66.4,
                "hlp_reserve_pct": 0.0,
                "mgmt_fee_base_mult": 1.0,
            },
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t_start_ms, "gross_equity_usd": 250_000.0, "equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "w_hlp_savings_reserve": 0.0764},
            {"tick_ms": now_ms, "gross_equity_usd": 249_912.16, "equity_usd": 249_912.16, "net_equity_usd": 249_912.16, "w_hlp_savings_reserve": 0.0},
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "ticks.parquet", index=False)

    rebal_rows = [
        {
            "tick_ms": now_ms - 85 * 60_000,
            "observed_at_utc": "2026-12-02 14:35 UTC",
            "reason": "deadband_drift(10.00%)",
            "turnover_usd": 115_000.0,
            "cost_usd": 16.40,
            "gross_equity_usd": 250_000.0,
            "optimizer_target_jump_pct": 18.0,
            "market_nav_drift_pct": 0.4,
            "delta_expected_daily_net_carry_usd": 4.20,
            "before_weights_json": json.dumps({"spot_perp_paper": 0.15, "hlp_savings_reserve": 0.0764, "tier0_lending_reserve": 0.7736}),
            "after_weights_json": json.dumps({"spot_perp_paper": 0.45, "hlp_savings_reserve": 0.0764, "tier0_lending_reserve": 0.4736}),
        },
        {
            "tick_ms": now_ms - 40 * 60_000,
            "observed_at_utc": "2026-12-02 15:20 UTC",
            "reason": "deadband_drift(15.00%)",
            "turnover_usd": 120_000.0,
            "cost_usd": 17.10,
            "gross_equity_usd": 249_950.0,
            "optimizer_target_jump_pct": 22.0,
            "market_nav_drift_pct": 0.3,
            "delta_expected_daily_net_carry_usd": 3.50,
            "before_weights_json": json.dumps({"spot_perp_paper": 0.45, "hlp_savings_reserve": 0.0764, "tier0_lending_reserve": 0.4736}),
            "after_weights_json": json.dumps({"spot_perp_paper": 0.20, "hlp_savings_reserve": 0.0, "tier0_lending_reserve": 0.80}),
        },
        {
            "tick_ms": now_ms - 5 * 60_000,
            "observed_at_utc": "2026-12-02 15:55 UTC",
            "reason": "deadband_drift(10.00%)",
            "turnover_usd": 106_273.35,
            "cost_usd": 15.74,
            "gross_equity_usd": 249_912.16,
            "optimizer_target_jump_pct": 14.0,
            "market_nav_drift_pct": 0.2,
            "delta_expected_daily_net_carry_usd": 2.90,
            "before_weights_json": json.dumps({"spot_perp_paper": 0.20, "hlp_savings_reserve": 0.0, "tier0_lending_reserve": 0.80}),
            "after_weights_json": json.dumps({"spot_perp_paper": 0.30, "hlp_savings_reserve": 0.0, "tier0_lending_reserve": 0.70}),
        },
    ]
    pd.DataFrame(rebal_rows).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    # 2. Spot+Perp: open BTC & HYPE earning 7.25% locked ROE vs 11.24% Tier-0 (INV-04) + >20% idle cash (INV-11)
    sp_open_ms = now_ms - 4 * 3_600_000
    sp_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 99_940.07,
        "free_cash_usd": 65_000.0,
        "hlp_reserve_usd": 0.0,
        "cum_funding_usd": 26.20,
        "cum_basis_mtm_usd": 1.07,
        "cum_hlp_yield_usd": 50.72,
        "cum_costs_usd": 141.31,
        "cum_fees_usd": 89.40,
        "cum_slippage_usd": 51.91,
        "last_tick_ms": now_ms,
        "positions": {
            "BTC": {
                "base_symbol": "BTC",
                "direction": "short_perp",
                "opened_ms": sp_open_ms,
                "hours_held": 4.0,
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 4_300.0,
                "margin_locked_usd": 4_300.0,
                "live_funding_apr_pct": 10.37,
                "ewma_24h_apr_pct": 10.12,
                "entry_funding_apr_pct": 10.95,
                "cum_funding_usd": 3.84,
                "cum_cost_usd": 5.0,
                "net_pnl_usd": -1.16,
                "timeline_snapshots": [
                    {
                        "t_plus_h": 0.0,
                        "ts_ms": sp_open_ms,
                        "spot_1h_apr": 10.95,
                        "ewma_24h_apr": 10.2,
                        "cum_funding_usd": 0.0,
                        "cum_fees_usd": -5.0,
                        "net_pnl_usd": -5.0,
                        "event": "open",
                    }
                ],
            },
            "HYPE": {
                "base_symbol": "HYPE",
                "direction": "short_perp",
                "opened_ms": sp_open_ms,
                "hours_held": 4.0,
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 4_300.0,
                "margin_locked_usd": 4_300.0,
                "live_funding_apr_pct": 10.37,
                "ewma_24h_apr_pct": 10.12,
                "entry_funding_apr_pct": 10.95,
                "cum_funding_usd": 3.84,
                "cum_cost_usd": 10.0,
                "net_pnl_usd": -6.16,
            },
        },
    }
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp_state)
    pd.DataFrame(
        [
            {"tick_ms": t_start_ms, "equity_usd": 100_000.0, "share_price": 1.0},
            {"tick_ms": now_ms, "equity_usd": 99_940.07, "share_price": 0.9994007},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "ticks.parquet", index=False)
    pd.DataFrame(
        [
            {
                "ts_ms": sp_open_ms,
                "action": "OPEN",
                "base_symbol": "BTC",
                "notional_usd": 10_000.0,
                "spot_notional_usd": 10_000.0,
                "perp_margin_usd": 4_300.0,
                "spread_apr_pct": 10.95,
                "spot_apr_at_entry": 10.95,
                "ewma_24h_apr_at_entry": 10.2,
                "capital_lock_multiplier": 1.43,
                "locked_roe_at_entry_pct": 7.65,
                "benchmark_tier0_apr_at_entry": 11.24,
                "cost_usd": 10.0,
            }
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "trades.parquet", index=False)

    # 3. Boros: open position with min_payback_h (753h) > 0.6 * ttm_h (535.2h) (INV-05)
    #    AND 5 closed premature trades failing payback (INV-06 + 100% gate leakage!)
    bo_open_ms = now_ms - 3_600_000
    bo_state = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 24_900.0,
        "free_cash_usd": 20_000.0,
        "cum_funding_usd": 0.50,
        "cum_costs_usd": 71.80,
        "last_tick_ms": now_ms,
        "signals_passed_count": 5,
        "positions": {
            "GATE-ETH": {
                "market_id": "GATE-ETH",
                "symbol": "GATE-ETH-25DEC2026",
                "side": "short_yu",
                "opened_ms": bo_open_ms,
                "notional_usd": 5_000.0,
                "collateral_posted_usd": 1_500.0,
                "entry_fixed_apr_pct": 7.43,
                "last_floating_apr_pct": 2.45,
                "ewma_floating_apr_pct": -1.85,
                "days_to_maturity": 22.3,
                "hours_to_maturity_at_entry": 535.2,
                "min_payback_hours_at_entry": 753.0,
                "cum_funding_usd": 0.02,
                "cum_cost_usd": 4.75,
                "net_pnl_usd": -4.73,
            }
        },
    }
    _write_json(tmp_path / "hl_boros_paper" / "state.json", bo_state)
    bo_trades = []
    for i in range(5):
        op_t = now_ms - (12 - i) * 3_600_000
        cl_t = op_t + 3_600_000
        sym_i = f"HYPERLIQUID-ETH-25DEC2026-{i}"
        bo_trades.append(
            {
                "ts_ms": op_t,
                "action": "OPEN",
                "market_id": sym_i,
                "symbol": sym_i,
                "side": "short_yu",
                "notional_usd": 5_000.0,
                "entry_fixed_apr_pct": 7.43,
                "spot_apr_at_entry": 2.45,
                "ewma_24h_apr_at_entry": 8.90,
                "ewma_7d_apr_at_entry": 9.10,
                "hours_to_maturity_at_entry": 535.2,
                "min_payback_hours_at_entry": 753.0,
                "cost_usd": 4.75,
            }
        )
        bo_trades.append(
            {
                "ts_ms": cl_t,
                "action": "CLOSE",
                "market_id": sym_i,
                "symbol": sym_i,
                "side": "short_yu",
                "notional_usd": 5_000.0,
                "hours_held": 1.0,
                "cost_usd": 4.75,
                "round_trip_cost_usd": 9.50,
                "funding_pnl_usd": 0.02,
                "final_net_pnl_usd": -9.48,
                "paid_back": False,
                "exit_reason": "edge_inverted(-3.52%)",
                "spread_apr_pct": 10.95,
            }
        )
    pd.DataFrame(bo_trades).to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)
    # Persist a closed timeline for trade 0
    tr0_pos = {
        "opened_ms": bo_trades[0]["ts_ms"],
        "timeline_snapshots": [
            {
                "t_plus_h": 0.0,
                "ts_ms": bo_trades[0]["ts_ms"],
                "spot_1h_apr": 2.45,
                "ewma_24h_apr": 8.90,
                "fixed_yu_apr": 7.43,
                "cum_funding_usd": 0.0,
                "cum_fees_usd": -4.75,
                "net_pnl_usd": -4.75,
                "event": "open",
            }
        ],
    }
    finalize_closed_position_timeline(
        tmp_path / "hl_boros_paper",
        strategy_id="boros_paper",
        pair="HYPERLIQUID-ETH-25DEC2026-0",
        pos=tr0_pos,
        ts_ms=bo_trades[1]["ts_ms"],
        exit_reason="edge_inverted(-3.52%)",
        spot_1h_apr=10.95,
        ewma_24h_apr=9.10,
        fixed_yu_apr=7.43,
        cum_funding_usd=0.02,
        cum_fees_usd=9.50,
        net_pnl_usd=-9.48,
    )

    # 4. Micro-Alpha: opened +193s after :00 (INV-07) + naked TRUMP/KPEPE positions $12,000 / $25,000 = 48% NAV (INV-08)
    settle_h_ms = now_ms - 7 * 3_600_000
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "free_cash_usd": 13_000.0,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 2.50,
            "last_tick_ms": now_ms,
            "positions": {
                "TRUMP": {"coin": "TRUMP", "side": "long", "notional_usd": 4_000.0, "beta_hedged": False},
                "KPEPE": {"coin": "KPEPE", "side": "long", "notional_usd": 4_000.0, "beta_hedged": False},
            },
            "settlement_positions": {
                "TRUMP": {
                    "coin": "TRUMP",
                    "side": "short",
                    "notional_usd": 4_000.0,
                    "settle_hour_ms": settle_h_ms,
                    "opened_ms": settle_h_ms + 193_000,
                    "opened_lag_sec": 193.0,
                    "beta_hedged": False,
                }
            },
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t_start_ms, "equity_usd": 25_000.0, "share_price": 1.0},
            {"tick_ms": now_ms, "equity_usd": 25_000.0, "share_price": 1.0},
        ]
    ).to_parquet(tmp_path / "hl_micro_alpha_paper" / "ticks.parquet", index=False)
    pd.DataFrame(
        [
            {
                "ts_ms": settle_h_ms + 193_000,
                "action": "SETTLEMENT_OPEN",
                "sleeve": "settlement_00",
                "coin": "TRUMP",
                "notional_usd": 4_000.0,
                "settle_hour_ms": settle_h_ms,
                "opened_lag_sec": 193.0,
                "beta_hedged": False,
                "cost_usd": 1.25,
            },
            {
                "ts_ms": settle_h_ms + 493_000,
                "action": "SETTLEMENT_CLOSE",
                "sleeve": "settlement_00",
                "coin": "TRUMP",
                "notional_usd": 4_000.0,
                "settle_hour_ms": settle_h_ms,
                "opened_lag_sec": 193.0,
                "beta_hedged": False,
                "cost_usd": 1.25,
                "round_trip_cost_usd": 2.50,
                "settlement_capture_usd": 0.0,
                "final_net_pnl_usd": -2.50,
                "paid_back": False,
                "reason": "settlement_exit",
            },
        ]
    ).to_parquet(tmp_path / "hl_micro_alpha_paper" / "trades.parquet", index=False)

    # 5. Stat-Arb trade with "/" in pair name (for URL-path timeline verification)
    sa_op_ms = now_ms - 5 * 3_600_000
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_120.0,
            "last_tick_ms": now_ms,
            "positions": {},
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": sa_op_ms, "action": "OPEN", "pair": "ETH/BTC", "notional_usd": 4_000.0, "cost_usd": 2.0},
            {
                "tick_ms": now_ms - 2 * 3_600_000,
                "action": "CLOSE",
                "pair": "ETH/BTC",
                "notional_usd": 4_000.0,
                "hours_held": 3.0,
                "cost_usd": 2.0,
                "round_trip_cost_usd": 4.0,
                "funding_pnl_usd": 0.40,
                "final_net_pnl_usd": 18.0,
                "paid_back": True,
                "reason": "mean_reverted",
            },
        ]
    ).to_parquet(tmp_path / "hl_stat_arb_paper" / "trades.parquet", index=False)

    # 6. MM paper queue + calibration desync (INV-09) & zero T-KAN signals (INV-10) + HIP-3 vs Core fee tiers
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "BTC": {"kappa_per_bp": 0.4, "calibration_ok": True, "observed_at_ms": now_ms - 30 * 60_000},
            "ETH": {"kappa_per_bp": 0.35, "calibration_ok": True, "observed_at_ms": now_ms - 30 * 60_000},
            "SOL": {"kappa_per_bp": 0.3, "calibration_ok": True, "observed_at_ms": now_ms - 30 * 60_000},
            "HYPE": {"kappa_per_bp": 0.25, "calibration_ok": True, "observed_at_ms": now_ms - 30 * 60_000},
        },
    )
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": now_ms,
            "summaries": {
                "io:NBIS": {
                    "coin": "io:NBIS",
                    "paused": False,
                    "hip3_growth_mode": True,
                    "maker_fee_bps": 0.3,
                    "fills_count": 15,
                    "net_pnl_usd": 0.4483,
                    "vw_markout_60s_bps": 1.82,
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": 0.0,
                    "lead_active": True,
                },
                "io:DRAM": {
                    "coin": "io:DRAM",
                    "paused": False,
                    "hip3_growth_mode": True,
                    "maker_fee_bps": 0.3,
                    "fills_count": 0,
                    "net_pnl_usd": 0.0,
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": 0.0,
                    "lead_active": True,
                },
                "xyz:SOXL": {
                    "coin": "xyz:SOXL",
                    "paused": False,
                    "hip3_growth_mode": True,
                    "maker_fee_bps": 0.3,
                    "fills_count": 0,
                    "net_pnl_usd": 0.0,
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": 0.0,
                    "lead_active": True,
                },
                "BTC": {
                    "coin": "BTC",
                    "paused": True,
                    "halt_reason": "core_fee_unprofitable",
                    "maker_fee_bps": 1.5,
                    "fills_count": 500,
                    "net_pnl_usd": -9.5,
                    "vw_markout_60s_bps": -43.1,
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": 0.0,
                },
                "ETH": {
                    "coin": "ETH",
                    "paused": True,
                    "halt_reason": "core_fee_unprofitable",
                    "maker_fee_bps": 1.5,
                    "fills_count": 524,
                    "net_pnl_usd": -9.6988,
                    "vw_markout_60s_bps": -43.1,
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": 0.0,
                },
                "SOL": {"coin": "SOL", "paused": True, "halt_reason": "core_fee_unprofitable", "maker_fee_bps": 1.5, "fills_count": 0, "net_pnl_usd": 0.0, "tkan_tilt_bps": 0.0},
                "HYPE": {"coin": "HYPE", "paused": True, "halt_reason": "core_fee_unprofitable", "maker_fee_bps": 1.5, "fills_count": 0, "net_pnl_usd": 0.0, "tkan_tilt_bps": 0.0},
            },
        },
    )

    # 7. Testnet ALO enabled, but all $937.56 USDC trapped in Spot -> perps_equity = $0, 0 orders (INV-12)
    _write_json(
        tmp_path / "hl_testnet_risk" / "latest.json",
        {
            "observed_at_ms": now_ms,
            "equity_usd": 937.56,
            "perps_equity_usd": 0.0,
            "free_margin_usd": 0.0,
            "available_spot_usdc_usd": 937.56,
            "spot_to_perp_transfer_needed": True,
        },
    )
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "observed_at_ms": now_ms,
            "equity_usd": 937.56,
            "perps_equity_usd": 0.0,
            "spot_usdc_usd": 937.56,
            "total_fills": 24,
            "net_attributed_pnl_usd": -62.44,
            "illiquid_fills_gt_100bps_drift_count": 4,
            "per_coin": [
                {"coin": "WLFI", "fills_count": 6, "net_pnl_usd": -36.07, "vw_mark_drift_bps": -180.0},
                {"coin": "TRUMP", "fills_count": 8, "net_pnl_usd": -16.37, "vw_mark_drift_bps": -45.0},
                {"coin": "SUI", "fills_count": 10, "net_pnl_usd": -10.00, "vw_mark_drift_bps": -12.0},
            ],
        },
    )

    # 8. Worker status with micro_alpha_paper running at :03:13 (violating HH:56..HH:58:30 domain SLA)
    _write_json(
        tmp_path / "hl_worker_status.json",
        {
            "service": "hl-worker",
            "build_sha": "abc1234",
            "started_at_utc": "2026-12-01 00:00:00 UTC",
            "heartbeat_utc": "2026-12-02 15:59:30 UTC",
            "telegram_enabled": False,
            "testnet_execution_enabled": True,
            "jobs": [
                {
                    "name": "micro_alpha_paper",
                    "description": "Hourly settlement capture",
                    "cron_expr": "56 * * * *",
                    "readonly": False,
                    "enabled": True,
                    "status_reason": "enabled",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 09:03:13 UTC",
                    "last_finished_at_utc": "2026-12-02 09:03:18 UTC",
                    "last_exit_code": 0,
                    "last_duration_s": 5.0,
                    "runs_ok": 35,
                    "runs_failed": 0,
                    "next_run_utc": "2026-12-02 10:56:00 UTC",
                },
                {
                    "name": "testnet_executor",
                    "description": "Live Testnet ALO",
                    "cron_expr": "*/15 * * * *",
                    "readonly": False,
                    "enabled": True,
                    "status_reason": "enabled",
                    "state": "ok",
                    "last_started_at_utc": "2026-12-02 15:45:02 UTC",
                    "last_finished_at_utc": "2026-12-02 15:45:05 UTC",
                    "last_exit_code": 0,
                    "last_duration_s": 3.0,
                    "runs_ok": 100,
                    "runs_failed": 0,
                    "next_run_utc": "2026-12-02 16:00:00 UTC",
                },
            ],
        },
    )

    # 9. CEXxDEX multi-gate rejections (sole blocker vs co-failed with l2_slippage) + counterfactual shadow MTM
    cx_state: dict = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 25_000.0,
        "last_tick_ms": now_ms,
        "signals_passed_count": 2,
        "positions": {},
    }
    rej_ts = now_ms - 25 * 3_600_000
    for _ in range(3):
        record_gate_rejection(
            cx_state,
            ts_ms=now_ms - 60_000,
            symbol="SOL",
            venue="bybit",
            apr_pct=35.0,
            reason="ewma_gate",
            detail="ewma=8%<20%",
            direction="Short HL / Long Bybit",
            short_hl=True,
            failed_gates=["ewma_gate"],
        )
    for _ in range(5):
        record_gate_rejection(
            cx_state,
            ts_ms=now_ms - 30_000,
            symbol="RESOLV",
            venue="bybit",
            apr_pct=165.0,
            reason="ewma_gate",
            detail="ewma=5%<20%",
            direction="Short HL / Long Bybit",
            short_hl=True,
            failed_gates=["ewma_gate", "l2_slippage"],
        )
    record_gate_rejection(
        cx_state,
        ts_ms=rej_ts,
        symbol="RESOLV",
        venue="bybit",
        apr_pct=165.0,
        reason="l2_slippage",
        detail="l2_slip=45bps",
        direction="Short HL / Long Bybit",
        short_hl=True,
        failed_gates=["l2_slippage"],
    )
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", cx_state)
    _write_json(
        tmp_path / "hl_counterfactual" / "latest.json",
        {
            "observed_at_ms": now_ms,
            "post_exit_trades": {},
            "rejected_gates": {
                f"cex_dex_paper|RESOLV|bybit|{rej_ts}": {
                    "strategy_id": "cex_dex_paper",
                    "symbol": "RESOLV",
                    "venue": "bybit",
                    "direction": "short_hl",
                    "ts_ms": rej_ts,
                    "avg_apr_6h_pct": 110.0,
                    "avg_apr_24h_pct": 94.2,
                    "modeled_rt_cost_bps": 12.0,
                    "shadow_net_pnl_24h_bps": 13.81,
                    "would_have_paid_back": True,
                    "verdict": "true_missed_alpha",
                    "evaluated_at_ms": now_ms,
                }
            },
            "pending_gates": {},
        },
    )

    return now_ms


def test_doctor_12_invariants_and_overview_anomalies_and_diagnostics(tmp_path: Path) -> None:
    now_ms = _seed_anomaly_rich_workspace(tmp_path)
    built_str = (datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M UTC")
    app = create_app(data_root=tmp_path, build_sha="test123", built_at=built_str)
    client = TestClient(app)

    # 1. GET /api/v1/diagnostics/doctor — preserves 10 legacy checks AND evaluates all 12 INV-01..INV-12
    r_doc = client.get("/api/v1/diagnostics/doctor?window=24h")
    assert r_doc.status_code == 200
    doc = r_doc.json()
    assert len([c for c in doc["checks"] if c["check_id"] != "DATA_FRESHNESS"]) == 10
    invs = {item["id"]: item for item in doc["invariants"]}
    assert list(invs.keys()) == [f"INV-{i:02d}" for i in range(1, 13)]

    assert invs["INV-01"]["status"] == "FAIL"
    assert invs["INV-02"]["status"] == "FAIL"
    assert invs["INV-03"]["status"] == "FAIL"
    assert invs["INV-04"]["status"] == "FAIL"
    assert invs["INV-05"]["status"] == "FAIL"
    assert invs["INV-06"]["status"] == "FAIL"
    assert invs["INV-07"]["status"] == "FAIL"
    assert invs["INV-08"]["status"] == "FAIL"
    assert invs["INV-09"]["status"] == "FAIL"
    assert invs["INV-10"]["status"] == "FAIL"
    assert invs["INV-11"]["status"] == "WARN"
    assert invs["INV-12"]["status"] == "FAIL"

    inv_sum = doc["invariants_summary"]
    assert inv_sum["total"] == 12
    assert inv_sum["fail"] == 11
    assert inv_sum["warn"] == 1
    assert inv_sum["critical"] >= 1
    assert inv_sum["warning"] >= 1

    # 2. GET /api/v1/overview — active_anomalies, mm_session.feature_health, testnet_alo_live.diagnostics
    r_ov = client.get("/api/v1/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    anom_codes = {a["code"] for a in ov["active_anomalies"]}
    assert "AUTOPILOT_PING_PONG_CHURN" in anom_codes
    assert "NEGATIVE_EXCESS_ROE_OPEN_POS" in anom_codes
    assert "MM_UNIVERSE_CALIBRATION_DESYNC" in anom_codes
    assert "TESTNET_ALO_IDLE_OR_UNFUNDED" in anom_codes

    mm_desync = next(a for a in ov["active_anomalies"] if a["code"] == "MM_UNIVERSE_CALIBRATION_DESYNC")
    assert set(mm_desync["uncalibrated_active"]) == {"io:DRAM", "io:NBIS", "xyz:SOXL"}
    assert set(mm_desync["calibrated_but_halted"]) == {"BTC", "ETH", "HYPE", "SOL"}

    fh = ov["mm_paper_queue"]["feature_health"]
    assert fh["tkan_nonzero_coins_count"] == 0
    assert fh["tkan_status"] == "inactive_cold_start"
    assert fh["lead_lag_active_coins_count"] == 3
    assert fh["calibrated_active_coverage_pct"] == 0.0
    assert fh["fee_tier_breakdown"]["hip3_growth_0_3bps"]["fills"] == 15
    assert fh["fee_tier_breakdown"]["hip3_growth_0_3bps"]["net_pnl_usd"] == 0.4483
    assert fh["fee_tier_breakdown"]["core_standard_1_5bps"]["fills"] == 1024
    assert abs(fh["fee_tier_breakdown"]["core_standard_1_5bps"]["net_pnl_usd"] - (-19.1988)) < 1e-3

    tn_diag = ov["testnet_alo_live"]["diagnostics"]
    assert tn_diag["idle_reason"] == "perps_margin_zero_all_usdc_in_spot"
    assert tn_diag["perps_available_margin_usd"] == 0.0
    assert tn_diag["spot_usdc_trapped_usd"] == 937.56
    assert tn_diag["worst_contributor_coin"] == "WLFI"
    assert abs(tn_diag["worst_contributor_share_of_loss_pct"] - 57.77) < 0.05
    assert tn_diag["illiquid_fills_gt_100bps_drift_count"] == 4

    # Filtered overview stays lean and respects ?include=anomalies
    r_ov_light = client.get("/api/v1/overview?include=summary,scheduler,payback")
    assert r_ov_light.status_code == 200
    assert "testnet_audit_recent" not in r_ov_light.json()
    r_ov_anom = client.get("/api/v1/overview?include=anomalies")
    assert r_ov_anom.status_code == 200
    assert len(r_ov_anom.json()["active_anomalies"]) >= 5


def test_analytics_pnl_bridge_and_neutrality_audit(tmp_path: Path) -> None:
    _seed_anomaly_rich_workspace(tmp_path)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    r_an = client.get("/api/v1/analytics")
    assert r_an.status_code == 200
    lb = {row["id"]: row for row in r_an.json()["leaderboard"] if not row.get("is_benchmark")}

    sp = lb["spot_perp"]
    pb = sp["pnl_bridge"]
    assert pb["gross_funding_usd"] == 26.20
    assert pb["gross_basis_or_pair_mtm_usd"] == 1.07
    assert pb["idle_reserve_yield_usd"] == 50.72
    assert pb["entry_exit_fees_usd"] == -89.40
    assert pb["slippage_impact_usd"] == -51.91
    assert pb["total_execution_costs_usd"] == -141.31
    # Denominator is active alpha (26.20 + 1.07 = 27.27), excluding passive reserve yield -> 141.31 / 27.27 = 5.18
    assert pb["cost_to_gross_alpha_ratio"] == 5.18
    assert sp["neutrality_audit"]["is_hedged_structure"] is True

    ma = lb["micro_alpha_paper"]
    na = ma["neutrality_audit"]
    assert na["is_hedged_structure"] is False
    assert na["max_net_directional_usd_24h"] == 12_000.0
    assert na["max_net_directional_pct_nav"] == 48.0


def test_trades_entry_decision_audit_live_health_and_timeline(tmp_path: Path) -> None:
    now_ms = _seed_anomaly_rich_workspace(tmp_path)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    # 1. Closed Boros trades carry entry_decision_audit with payback_exceeds_maturity=True
    r_tr_bo = client.get("/api/v1/trades?strategy=boros_paper&status=closed")
    assert r_tr_bo.status_code == 200
    bo_tr = r_tr_bo.json()["trades"][0]
    assert bo_tr["trade_id"].startswith("boros_paper:HYPERLIQUID-ETH-25DEC2026")
    eda = bo_tr["entry_decision_audit"]
    assert eda["hours_to_maturity_at_entry"] == 535.2
    assert eda["payback_exceeds_maturity"] is True
    assert eda["spot_apr_at_entry"] == 2.45
    assert eda["ewma_24h_apr_at_entry"] == 8.90

    # 2. Open Spot+Perp trades carry BOTH entry_decision_audit AND live_health
    r_tr_open = client.get("/api/v1/trades?strategy=spot_perp_paper&status=open")
    assert r_tr_open.status_code == 200
    open_btc = next(t for t in r_tr_open.json()["trades"] if t["pair"] == "BTC")
    assert open_btc["entry_decision_audit"]["excess_roe_at_entry_pct"] < 0.0
    lh = open_btc["live_health"]
    assert lh["live_locked_roe_pct"] is not None
    assert lh["live_excess_vs_tier0_pct"] < 0.0
    assert lh["payback_progress_pct"] == 38.4
    assert lh["nearest_exit_rule"] == "reserve_opportunity_cost"

    # 3. Persisted closed trade timeline (Boros)
    tr0_id = make_trade_id("boros_paper", "HYPERLIQUID-ETH-25DEC2026-0", now_ms - 12 * 3_600_000)
    r_tl = client.get(f"/api/v1/trades/{tr0_id}/timeline")
    assert r_tl.status_code == 200
    tl = r_tl.json()
    assert tl["trade_id"] == tr0_id
    assert tl["source"] == "ring_buffer"
    assert len(tl["snapshots"]) == 2
    assert tl["snapshots"][0]["t_plus_h"] == 0.0
    assert tl["snapshots"][1]["event"] == "exit:edge_inverted(-3.52%)"

    # 4. Open position ring-buffer timeline (Spot+Perp BTC)
    r_tl_open = client.get(f"/api/v1/trades/{open_btc['trade_id']}/timeline")
    assert r_tl_open.status_code == 200
    assert r_tl_open.json()["source"] == "ring_buffer"

    # 5. Reconstructed timeline with "/" inside pair (ETH/BTC)
    sa_tid = make_trade_id("stat_arb_paper", "ETH/BTC", now_ms - 5 * 3_600_000)
    r_tl_sa = client.get(f"/api/v1/trades/{sa_tid}/timeline")
    assert r_tl_sa.status_code == 200
    assert r_tl_sa.json()["pair"] == "ETH/BTC"
    assert len(r_tl_sa.json()["snapshots"]) >= 2

    # 6. Unknown trade_id returns 404, traversal returns 400
    assert client.get("/api/v1/trades/boros_paper:NOPE:12345/timeline").status_code == 404
    assert client.get("/api/v1/trades/..%2Fsecret/timeline").status_code == 400


def test_gates_breakdown_shadow_mtm_and_false_positive_audit(tmp_path: Path) -> None:
    _seed_anomaly_rich_workspace(tmp_path)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    r_g = client.get("/api/v1/diagnostics/gates?window=itd&limit=20")
    assert r_g.status_code == 200
    gates = r_g.json()

    cx = gates["by_strategy"]["cex_dex_paper"]
    assert cx["first_hit_rejections"]["ewma_gate"] == 8
    assert cx["gate_breakdown"]["ewma_gate"]["failed_total"] == 8
    assert cx["gate_breakdown"]["ewma_gate"]["sole_blocker_count"] == 3
    assert cx["gate_breakdown"]["ewma_gate"]["co_failed_with_l2_slippage"] == 5
    assert cx["marginal_blocking_rejections"]["ewma_gate"] == 3
    assert cx["marginal_blocking_rejections"]["l2_slippage"] == 1

    # False-Positive Audit on Boros: 5/5 closed trades failed payback -> 100.0% gate leakage
    bo = gates["by_strategy"]["boros_paper"]
    assert bo["passed_but_failed_payback_24h"] == 5
    assert bo["gate_leakage_rate_pct"] == 100.0

    # Shadow MTM outcome surfaced on top_rejected / top_missed_opportunities
    assert len(gates["top_missed_opportunities"]) == len(gates["top_rejected"])
    resolv_items = [e for e in gates["top_rejected"] if e["symbol"] == "RESOLV" and e.get("shadow_outcome_24h")]
    assert resolv_items
    sh = resolv_items[0]["shadow_outcome_24h"]
    assert sh["realized_mean_apr_6h"] == 110.0
    assert sh["realized_mean_apr_24h"] == 94.2
    assert sh["would_have_paid_back"] is True
    assert sh["verdict"] == "true_missed_alpha"
    assert gates["rejected_counterfactual_24h"]["gate_precision_pct"] == 0.0

    # Multi-gate Boros candidate evaluator preserves full co-failure mask
    cfg = BorosPaperConfig()
    cand, first_r, _, failed = _evaluate_candidate_full(
        {
            "market_id": "1",
            "symbol": "HL-ETH-28D",
            "is_actionable": True,
            "days_to_maturity": 22.3,
            "floating_apr_pct": 10.0,
            "best_bid_apr_pct": 11.2,
            "best_ask_apr_pct": 12.0,
        },
        cfg,
        ewma_floating_apr_pct=10.0,
        tier0_apr_pct=11.24,
    )
    assert cand is None
    assert first_r == "ttm_payback_exceeds_maturity"
    assert "locked_roe_below_tier0_hurdle" in failed
    assert "ewma_edge_below_hurdle" in failed


def test_counterfactual_6h_and_24h_verdict_classification(tmp_path: Path) -> None:
    t0_ms = int(datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Seed rate observations for 24h after t0_ms: ETH stays high (true_missed_alpha), DOGE collapses (saved_from_funding_mirage)
    obs_eth = [[t0_ms + h * 3_600_000, 95.0] for h in range(1, 25)]
    obs_doge = [[t0_ms + h * 3_600_000, -5.0] for h in range(1, 25)]
    _write_json(
        tmp_path / "hl_counterfactual" / "rate_observations.json",
        {
            "observed_at_ms": t0_ms + 24 * 3_600_000,
            "series": {
                "spot_perp_paper|ETH|dir:short_perp": obs_eth,
                "spot_perp_paper|DOGE|dir:short_perp": obs_doge,
            },
        },
    )
    sp_st: dict = {"last_tick_ms": t0_ms, "positions": {}}
    record_gate_rejection(sp_st, ts_ms=t0_ms, symbol="ETH", venue="hyperliquid", apr_pct=120.0, reason="l2_slippage", direction="short_perp")
    record_gate_rejection(sp_st, ts_ms=t0_ms, symbol="DOGE", venue="hyperliquid", apr_pct=110.0, reason="ewma_gate", direction="short_perp")
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp_st)

    # At +8h: pending gates acquire 6h intermediate mean APR
    res_8h = evaluate_counterfactuals(tmp_path, now_ms=t0_ms + 8 * 3_600_000)
    assert res_8h["pending_gates_count"] == 2
    eth_p = res_8h["pending_gates"][f"spot_perp_paper|ETH|hyperliquid|{t0_ms}"]
    assert eth_p["avg_apr_6h_pct"] == 95.0

    # At +25h: matured into rejected_gates with would_have_paid_back & verdict
    res_25h = evaluate_counterfactuals(tmp_path, now_ms=t0_ms + 25 * 3_600_000)
    eth_g = res_25h["rejected_gates"][f"spot_perp_paper|ETH|hyperliquid|{t0_ms}"]
    doge_g = res_25h["rejected_gates"][f"spot_perp_paper|DOGE|hyperliquid|{t0_ms}"]
    assert eth_g["would_have_paid_back"] is True
    assert eth_g["verdict"] == "true_missed_alpha"
    assert eth_g["avg_apr_6h_pct"] == 95.0
    assert doge_g["would_have_paid_back"] is False
    assert doge_g["verdict"] == "saved_from_funding_mirage"


def test_autopilot_attribution_reconciliation_constraints_and_rebalance_audit(tmp_path: Path) -> None:
    _seed_anomaly_rich_workspace(tmp_path)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    r_ap = client.get("/api/v1/autopilot/attribution")
    assert r_ap.status_code == 200
    ap = r_ap.json()

    # Legacy field stays untouched (None when not explicitly evidenced)
    assert ap["unattributed_pnl_breakdown_usd"]["timestamp_sync_skew_usd"] is None

    # New reconciliation block
    rec = ap["reconciliation"]
    assert rec["sum_sleeve_pnl_usd"] == 16.60
    assert rec["rebalance_costs_usd"] == -49.24
    assert rec["mgmt_fee_usd"] == -35.97
    assert rec["mgmt_fee_on_passive_reserves_usd"] == -28.56
    assert rec["unattributed_pnl_usd"] == -19.23
    causes = rec["unattributed_causes"]
    assert round(
        causes["sleeve_epoch_reset_skew_usd"] + causes["tick_timestamp_asynchronicity_usd"] + causes["rounding_dust_usd"],
        2,
    ) == rec["unattributed_pnl_usd"]

    # Active weight constraints explain hyperevm_yield_stack 0.036 vs target 0.0 blocking hlp_savings_reserve
    wc = ap["weight_constraints_active"]
    assert len(wc) == 1
    assert wc[0]["sleeve"] == "hyperevm_yield_stack"
    assert wc[0]["target_weight"] == 0.0
    assert wc[0]["actual_weight"] == 0.036
    assert wc[0]["blocked_destination_sleeve"] == "hlp_savings_reserve"

    # Rebalances audit flags ping-pong reversals within 6h & HLP lockup remaining hours
    rebs = ap["rebalances"]
    assert len(rebs) == 3
    assert rebs[0]["trigger_reason"] == "regime_shift"
    assert rebs[0]["expected_daily_carry_uplift_usd"] == 4.20
    assert rebs[0]["estimated_rebalance_payback_days"] == round(16.40 / 4.20, 2)
    assert rebs[0]["reverses_previous_rebalance_within_6h"] is False
    assert rebs[1]["reverses_previous_rebalance_within_6h"] is True
    assert rebs[2]["reverses_previous_rebalance_within_6h"] is True
    assert rebs[1]["hlp_lockup_remaining_hours"] > 0.0


def test_scheduler_domain_sla_and_prometheus_metrics(tmp_path: Path) -> None:
    _seed_anomaly_rich_workspace(tmp_path)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    # 1. GET /api/v1/scheduler/status reports domain_sla_status="violated" for micro_alpha_paper at 09:03:13Z
    r_sc = client.get("/api/v1/scheduler/status")
    assert r_sc.status_code == 200
    jobs = {j["job_id"]: j for j in r_sc.json()["worker_status"]["jobs"]}
    ma_job = jobs["micro_alpha_paper"]
    assert ma_job["process_status"] == "ok"
    assert ma_job["domain_sla_status"] == "violated"
    assert ma_job["expected_cron_window"] == "HH:56:00..HH:58:30 UTC"
    assert ma_job["phase_lag_sec"] > 180.0

    # Verify in-window run passes domain SLA cleanly
    ok_sla = compute_job_phase_sla(
        {
            "name": "micro_alpha_paper",
            "enabled": True,
            "state": "ok",
            "last_started_at_utc": "2026-12-02 08:57:00 UTC",
            "cron_expr": "56 * * * *",
        },
        now_utc=datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc),
    )
    assert ok_sla["domain_sla_status"] == "ok"
    assert ok_sla["phase_lag_sec"] == 0.0

    # 2. GET /api/v1/metrics exports both new Prometheus gauges with non-zero counts
    r_m = client.get("/api/v1/metrics")
    assert r_m.status_code == 200
    txt = r_m.text
    assert 'hl_worker_job_phase_lag_seconds{worker_job="micro_alpha_paper"}' in txt
    assert 'hl_anomaly_invariants_failed_total{severity="critical"}' in txt
    assert 'hl_anomaly_invariants_failed_total{severity="warning"}' in txt
    assert 'hl_anomaly_invariants_failed_total{severity="critical"} 0' not in txt
    assert 'hl_anomaly_invariants_failed_total{severity="warning"} 0' not in txt


def test_append_trade_timeline_snapshot_dedupes_within_hour() -> None:
    pos: dict = {"opened_ms": 1_700_000_000_000}
    append_trade_timeline_snapshot(pos, ts_ms=1_700_000_000_000, spot_1h_apr=5.0, cum_fees_usd=4.0, net_pnl_usd=-4.0, event="open")
    append_trade_timeline_snapshot(pos, ts_ms=1_700_000_600_000, spot_1h_apr=6.0, cum_fees_usd=4.0, net_pnl_usd=-3.5)
    append_trade_timeline_snapshot(pos, ts_ms=1_700_001_200_000, spot_1h_apr=7.0, cum_fees_usd=4.0, net_pnl_usd=-3.0)
    append_trade_timeline_snapshot(pos, ts_ms=1_700_004_000_000, spot_1h_apr=8.0, cum_fees_usd=4.0, net_pnl_usd=-2.0)
    # Event snapshot + 1 deduped hour-0 point + 1 hour-1 point = 3 snapshots
    assert len(pos["timeline_snapshots"]) == 3
    assert pos["timeline_snapshots"][1]["spot_1h_apr"] == 7.0
    assert pos["timeline_snapshots"][2]["t_plus_h"] > 1.0


def test_doctor_12_invariants_clean_passing_state(tmp_path: Path) -> None:
    """Verify all 12 invariants report PASS and 0 failed anomalies in a clean healthy workspace."""
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_480.0,
            "net_equity_usd": 250_450.0,
            "cum_mgmt_fee_usd": 20.0,
            "cum_perf_fee_usd": 0.0,
            "accrued_perf_fee_usd": 0.0,
            "cum_rebalance_cost_usd": 10.0,
            "last_tick_ms": now_ms,
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_cum_pnl_usd": {"spot_perp_paper": 300.0, "tier0_lending_reserve": 180.0},
            "sleeves": [
                {"name": "spot_perp_paper", "target_weight_pct": 50.0, "actual_weight_pct": 50.0, "allocation_usd": 125_240.0},
                {"name": "tier0_lending_reserve", "target_weight_pct": 50.0, "actual_weight_pct": 50.0, "allocation_usd": 125_240.0},
            ],
            "risk_telemetry": {"tier0_lending_apr_pct": 10.0, "tier0_reserve_pct": 50.0, "hlp_reserve_pct": 0.0},
        },
    )
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_300.0,
            "free_cash_usd": 5_000.0,
            "hlp_reserve_usd": 10_000.0,
            "tier0_swept_cash_usd": 65_000.0,
            "last_tick_ms": now_ms,
            "positions": {
                "BTC": {
                    "base_symbol": "BTC",
                    "spot_notional_usd": 10_000.0,
                    "perp_notional_usd": 10_000.0,
                    "perp_margin_usd": 4_000.0,
                    "margin_locked_usd": 4_000.0,
                    "live_funding_apr_pct": 25.0,
                    "cum_funding_usd": 30.0,
                    "cum_cost_usd": 10.0,
                    "net_pnl_usd": 20.0,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {"BTC": {"kappa_per_bp": 0.4, "calibration_ok": True, "observed_at_ms": now_ms - 10 * 60_000}},
    )
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": now_ms,
            "summaries": {
                "BTC": {
                    "coin": "BTC",
                    "paused": False,
                    "maker_fee_bps": 0.3,
                    "fills_count": 10,
                    "net_pnl_usd": 2.0,
                    "tkan_tilt_bps": 0.45,
                    "tkan_alpha_ic": 0.08,
                }
            },
        },
    )
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    doc = client.get("/api/v1/diagnostics/doctor?window=24h").json()
    assert doc["invariants_summary"]["fail"] == 0
    assert doc["invariants_summary"]["warn"] == 0
    assert doc["invariants_summary"]["pass"] == 12
    assert doc["active_anomalies"] == []

    ov = client.get("/api/v1/overview").json()
    assert ov["active_anomalies"] == []

    metrics_txt = client.get("/api/v1/metrics").text
    assert 'hl_anomaly_invariants_failed_total{severity="critical"} 0' in metrics_txt
    assert 'hl_anomaly_invariants_failed_total{severity="warning"} 0' in metrics_txt


def test_metrics_and_doctor_count_only_in_window_hlp_redemptions(tmp_path: Path) -> None:
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
    from hl_quant.diagnostics.telemetry.metrics_bundle import build_metrics_diagnostics_bundle

    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    folder = tmp_path / "hl_autopilot"
    folder.mkdir()

    def rebalance(hours_ago: int, before: float, after: float) -> dict:
        return {
            "tick_ms": now - hours_ago * 3_600_000,
            "before_weights_json": json.dumps({"hlp_savings_reserve": before}),
            "after_weights_json": json.dumps({"hlp_savings_reserve": after}),
        }

    # A pre-window deposit still constrains withdrawals inside the 96-hour lock.
    rows = [rebalance(72, 0, 0.2), rebalance(48, 0.2, 0.1)]
    for active in (False, True):
        if active:
            rows.append(rebalance(1, 0.1, 0))
        pd.DataFrame(rows).to_parquet(folder / "rebalances.parquet", index=False)
        metrics = build_metrics_diagnostics_bundle(tmp_path)
        assert len(metrics["autopilot_attribution"]["rebalances"]) == len(rows)
        for window, expected in (("24h", int(active)), ("7d", len(rows) - 1), ("itd", len(rows) - 1)):
            doc = build_doctor_diagnostics_payload(tmp_path, window=window, include_deploy_epochs=False)
            inv = next(x for x in doc["invariants"] if x["id"] == "INV-03")
            assert inv["metric_value"] == expected
            if window == "24h":
                assert metrics["invariants_summary"] == doc["invariants_summary"]


def test_inv02_ignores_protective_cuts_within_6h_but_flags_ordinary_reversals(tmp_path: Path) -> None:
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
    from hl_quant.diagnostics.telemetry.metrics_bundle import build_metrics_diagnostics_bundle

    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    folder = tmp_path / "hl_autopilot"
    folder.mkdir()
    _write_json(
        folder / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 249_275.0,
            "net_equity_usd": 249_220.0,
            "last_tick_ms": now,
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": now - 12 * 3_600_000, "gross_equity_usd": 249_150.0, "equity_usd": 249_150.0, "net_equity_usd": 249_100.0},
            {"tick_ms": now, "gross_equity_usd": 249_275.0, "equity_usd": 249_275.0, "net_equity_usd": 249_220.0},
        ]
    ).to_parquet(folder / "ticks.parquet", index=False)

    buy_row = {
        "tick_ms": now - 6 * 3_600_000 + 423,
        "observed_at_utc": "2026-12-25 17:40 UTC",
        "reason": "deadband_l1_drift(6.11%)",
        "trigger_reason": "drift_band_breach",
        "turnover_usd": 7_611.54,
        "cost_usd": 1.78,
        "gross_equity_usd": 249_200.0,
        "before_weights_json": json.dumps({"xs_funding_shock_paper": 0.0383, "tier0_lending_reserve": 0.1247}),
        "after_weights_json": json.dumps({"xs_funding_shock_paper": 0.0455, "tier0_lending_reserve": 0.0942}),
    }

    for reason, trigger in (("drawdown_brake", "paper_risk_budget"), ("hard_limit_breach", "hard_limit_breach")):
        cut_row = {
            "tick_ms": now,
            "observed_at_utc": "2026-12-25 23:40 UTC",
            "reason": reason,
            "trigger_reason": trigger,
            "turnover_usd": 5_634.42,
            "cost_usd": 1.09,
            "gross_equity_usd": 249_275.0,
            "before_weights_json": json.dumps({"xs_funding_shock_paper": 0.0454, "tier0_lending_reserve": 0.0941}),
            "after_weights_json": json.dumps({"xs_funding_shock_paper": 0.0228, "tier0_lending_reserve": 0.1165}),
        }
        pd.DataFrame([buy_row, cut_row]).to_parquet(folder / "rebalances.parquet", index=False)
        metrics = build_metrics_diagnostics_bundle(tmp_path)
        rebs = metrics["autopilot_attribution"]["rebalances"]
        assert rebs[1]["reverses_previous_rebalance_within_6h"] is False
        doc = build_doctor_diagnostics_payload(tmp_path, window="24h", include_deploy_epochs=False)
        inv02 = next(x for x in doc["invariants"] if x["id"] == "INV-02")
        assert inv02["status"] == "PASS"

    # An ordinary non-protective reversal within <6h still triggers INV-02 FAIL (critical).
    ordinary_rev = {
        "tick_ms": now,
        "observed_at_utc": "2026-12-25 23:40 UTC",
        "reason": "deadband_l1_drift(6.11%)",
        "trigger_reason": "drift_band_breach",
        "turnover_usd": 5_634.42,
        "cost_usd": 1.09,
        "gross_equity_usd": 249_275.0,
        "before_weights_json": json.dumps({"xs_funding_shock_paper": 0.0454, "tier0_lending_reserve": 0.0941}),
        "after_weights_json": json.dumps({"xs_funding_shock_paper": 0.0228, "tier0_lending_reserve": 0.1165}),
    }
    pd.DataFrame([buy_row, ordinary_rev]).to_parquet(folder / "rebalances.parquet", index=False)
    metrics = build_metrics_diagnostics_bundle(tmp_path)
    assert metrics["autopilot_attribution"]["rebalances"][1]["reverses_previous_rebalance_within_6h"] is True
    doc = build_doctor_diagnostics_payload(tmp_path, window="24h", include_deploy_epochs=False)
    inv02 = next(x for x in doc["invariants"] if x["id"] == "INV-02")
    assert inv02["status"] == "FAIL"
    assert inv02["severity"] == "critical"


@pytest.mark.parametrize(
    ("reason", "trigger", "after", "reverses"),
    [
        # A rebalance started by a risk limit buys Funding VR back 2h after selling it.
        ("paper_risk_budget", "regime_shift", {"xs_funding_vr_paper": 0.08, "cex_dex_paper": 0.17, "tier0_lending_reserve": 0.17}, True),
        ("hard_limit_breach", "hard_limit_breach", {"xs_funding_vr_paper": 0.08, "cex_dex_paper": 0.17, "tier0_lending_reserve": 0.17}, True),
        # The same rebalance only cuts what was bought, and the proceeds go to the reserves.
        ("paper_risk_budget", "regime_shift", {"xs_funding_vr_paper": 0.04, "cex_dex_paper": 0.17, "tier0_lending_reserve": 0.21}, False),
        ("hard_limit_breach", "hard_limit_breach", {"xs_funding_vr_paper": 0.04, "cex_dex_paper": 0.17, "uninvested_cash": 0.03, "tier0_lending_reserve": 0.18}, False),
    ],
)
def test_inv02_counts_a_buyback_inside_a_protective_rebalance(
    tmp_path: Path, reason: str, trigger: str, after: dict[str, float], reverses: bool
) -> None:
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
    from hl_quant.diagnostics.telemetry.metrics_bundle import build_metrics_diagnostics_bundle

    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    folder = tmp_path / "hl_autopilot"
    folder.mkdir()
    _write_json(folder / "state.json", {"starting_capital_usd": 250_000.0, "gross_equity_usd": 249_275.0, "net_equity_usd": 249_220.0, "last_tick_ms": now})
    pd.DataFrame(
        [{"tick_ms": now - h * 3_600_000, "gross_equity_usd": 249_275.0, "equity_usd": 249_275.0, "net_equity_usd": 249_220.0} for h in (12, 0)]
    ).to_parquet(folder / "ticks.parquet", index=False)
    start = {"xs_funding_vr_paper": 0.08, "cex_dex_paper": 0.17, "uninvested_cash": 0.03, "tier0_lending_reserve": 0.14}
    middle = {"xs_funding_vr_paper": 0.04, "cex_dex_paper": 0.20, "tier0_lending_reserve": 0.18}
    pd.DataFrame(
        [
            {
                "tick_ms": now - hours_ago * 3_600_000,
                "reason": why,
                "trigger_reason": trig,
                "turnover_usd": 9_000.0,
                "cost_usd": 2.0,
                "gross_equity_usd": 249_200.0,
                "before_weights_json": json.dumps(before),
                "after_weights_json": json.dumps(then),
            }
            for hours_ago, why, trig, before, then in (
                (2, "deadband_l1_drift(6.11%)", "drift_band_breach", start, middle),
                (0, reason, trigger, middle, after),
            )
        ]
    ).to_parquet(folder / "rebalances.parquet", index=False)

    rebs = build_metrics_diagnostics_bundle(tmp_path)["autopilot_attribution"]["rebalances"]
    assert [r["reverses_previous_rebalance_within_6h"] for r in rebs] == [False, reverses]
    doc = build_doctor_diagnostics_payload(tmp_path, window="24h", include_deploy_epochs=False)
    inv02 = next(x for x in doc["invariants"] if x["id"] == "INV-02")
    assert inv02["status"] == ("FAIL" if reverses else "PASS")
