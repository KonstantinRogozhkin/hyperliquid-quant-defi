"""Hand-written payback golden scenarios: a whole fund on disk, and the ways its files can be missing or broken.

``regular_fund`` writes every book the payback report reads (carry pairs, stat-arb, Metamodel, the extra paper
sleeves, the fund's own reserves and CTA legs, Testnet and the MM queue); the scenarios below take files away, break
them or switch a book's state. The numbers are invented.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from typing import Any

import pandas as pd

from hl_quant.autopilot.portfolios.runner import TICK_SNAPSHOT_VERSION

NOW = datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)
H = 3_600_000
DAY = 24 * H

Files = dict[str, Any]


def _json(doc: Any) -> dict[str, str]:
    return {"__text__": json.dumps(doc)}


def _doc(files: Files, rel: str) -> Any:
    return json.loads(files[rel]["__text__"])


def _frame(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    data = json.loads(df.to_json(orient="values", double_precision=15))
    return {
        "__parquet__": {"columns": list(df.columns), "dtypes": {c: str(t) for c, t in df.dtypes.items()}, "data": data}
    }


def _ticks(days: float, start: float, end: float, *, step_h: float = 6.0, **extra: float) -> dict[str, Any]:
    n = max(2, int(days * 24 / step_h) + 1)
    rows = []
    for i in range(n):
        dip = -0.012 * start if i == n // 2 else 0.0
        rows.append(
            {
                "tick_ms": int(NOW_MS - days * DAY + i * step_h * H),
                "equity_usd": start + (end - start) * i / (n - 1) + dip,
                **{k: v * (4.0 if i == 0 else 1.0 + 0.1 * (i % 5)) for k, v in extra.items()},
            }
        )
    return _frame(rows)


def _pair(sym: str, *, apr: float, funding: float, mtm: float, cost: float, hours: float, **legs: Any) -> dict[str, Any]:
    return {
        "coin": sym,
        "live_spread_apr_pct": apr,
        "entry_spread_apr_pct": 24.0,
        "entry_cost_usd": cost,
        "cum_cost_usd": cost,
        "cum_funding_usd": funding,
        "cum_basis_mtm_usd": mtm,
        "opened_ms": int(NOW_MS - hours * H),
        **legs,
    }


def _book(start: float, equity: float, positions: Any, **extra: Any) -> dict[str, Any]:
    return {
        "starting_capital_usd": start,
        "equity_usd": equity,
        "cum_funding_usd": 210.0,
        "cum_basis_mtm_usd": -35.0,
        "cum_costs_usd": 96.0,
        "swept_treasury_usd": 0.3 * start,
        "cum_idle_yield_usd": 41.0,
        "reserve_apr_pct": 8.2,
        "positions": positions,
        **extra,
    }


def _closed_trades(kind: str) -> dict[str, Any]:
    ts, sym = ("tick_ms", "base_symbol") if kind == "spot" else ("ts_ms", "pair")
    rows: list[dict[str, Any]] = []
    for i, (name, net, reason) in enumerate((("SOL", 12.0, "apr_decay"), ("ENA", -7.5, None), ("ZEC", 3.0, "flip"), ("SUI", 1.5, "nan"))):
        t0 = NOW_MS - (9 - 2 * i) * DAY
        blank = {"round_trip_cost_usd": None, "final_net_pnl_usd": None, "hours_held": None, "reason": None, "exit_reason": None}
        rows.append({ts: t0, sym: name, "action": "OPEN", "cost_usd": 3.0, **blank})
        if kind != "spot" and i == 2:
            rows.append({ts: t0 + 5 * H, sym: name, "action": "PARTIAL_CLOSE", "cost_usd": 1.0, **blank, "final_net_pnl_usd": 0.8})
        rows.append(
            {
                ts: t0 + 30 * H,
                sym: name,
                "action": "CLOSE",
                "cost_usd": 2.5,
                "round_trip_cost_usd": 5.4 if i % 2 else None,
                "final_net_pnl_usd": net,
                "hours_held": 30.0 if i % 2 else None,
                "reason": reason,
                "exit_reason": "take_profit" if i == 3 else None,
            }
        )
    return _frame(rows)


def _worker_status(*, metamodel_enabled: bool = True) -> dict[str, Any]:
    return {
        "jobs": [
            {"name": "autopilot", "state": "ok"},
            {"name": "metamodel_paper", "state": "ok", "enabled": metamodel_enabled},
        ]
    }


def _fund_state() -> dict[str, Any]:
    sleeves = {
        "spot_perp_paper": 30_000.0,
        "cross_dex_paper": 20_000.0,
        "hip3_paper": 10_000.0,
        "cex_dex_paper": 45_000.0,
        "stat_arb_paper": 15_000.0,
        "metamodel_paper": 2_500.0,
        "xsec_alpha_paper": 10_000.0,
        "micro_alpha_paper": 5_000.0,
        "boros_paper": 7_500.0,
        "tier0_lending_reserve": 40_000.0,
        "hlp_savings_reserve": 20_000.0,
        "hyperevm_yield_stack": 25_000.0,
        "crisis_cta": 12_500.0,
        "uninvested_cash": 7_500.0,
        "xs_funding_shock_paper": 0.0,
    }
    return {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 252_900.0,
        "net_equity_usd": 252_600.0,
        "equity_usd": 252_900.0,
        "cum_mgmt_fee_usd": 120.0,
        "cum_perf_fee_usd": 30.0,
        "accrued_perf_fee_usd": 12.0,
        "cum_rebalance_cost_usd": 88.0,
        "net_share_price": 1.0104,
        "hwm_net_share_price": 1.0151,
        "gross_share_price": 1.0116,
        "hwm_gross_share_price": 1.0161,
        "yield_stack_apr_pct": 11.4,
        "yield_stack_held_mix": {"pendle_pt": 0.6, "morpho_loop": 0.25},
        "yield_stack_held_lots": {
            "pendle_pt": {"instrument": "PT-kHYPE", "mark_apr_pct": 12.1, "maturity_ms": NOW_MS + 40 * DAY, "asset_px": 0.998}
        },
        "cum_tier0_lending_yield_usd": 160.0,
        "tier0_lending_first_ts_ms": NOW_MS - 30 * DAY,
        "cum_hlp_savings_yield_usd": 75.0,
        "sleeves": [
            {
                "name": name,
                "allocation_usd": usd,
                "actual_weight_pct": round(usd / 2_500.0, 3),
                "target_weight_pct": round(usd / 2_500.0, 3),
            }
            for name, usd in sleeves.items()
        ],
        "sleeve_allocations_usd": sleeves,
        "sleeve_cum_pnl_usd": {
            "spot_perp_paper": 310.0,
            "cex_dex_paper": 520.0,
            "stat_arb_paper": -140.0,
            "hyperevm_yield_stack": 95.0,
            "crisis_cta": -60.0,
            "xs_funding_shock_paper": -25.0,
        },
        "cta_state": {
            "gross_leverage": 0.55,
            "cum_turnover_cost_usd": 18.0,
            "legacy_net_cost_usd": 4.0,
            "idle_collateral_swept_share": 0.4,
            "weights": {"BTC": -0.3, "ETH": 0.2, "NOFUNDING": 0.05},
            "leg_opened_ms": {"BTC": NOW_MS - 50 * H, "ETH": None},
            "funding_apr_by_coin": {"BTC": 9.0},
        },
        "risk_telemetry": {
            "tier0_lending_apr_pct": 8.4,
            "mgmt_fee_base_mult": 0.7,
            "standing_margin_recycle_apr_pct": 0.4,
            "capital_efficiency": {
                "yield_bearing_margin_enabled": True,
                "portfolio_incremental_apr_pct": 0.35,
                "standing_margin_netting_recycle_enabled": True,
                "recycled_hc_margin_usd": 9_000.0,
            },
            "portable_alpha": {
                "enabled": True,
                "overlay_usd": {"cex_dex_paper": 6_000.0, "xsec_alpha_paper": 2_000.0, "unknown_paper": 500.0},
                "per_sleeve_overlay_margin_usd": {"cex_dex_paper": 1_500.0},
            },
        },
    }


def regular_fund() -> Files:
    spot = {
        "PAXG": {
            "base_symbol": "PAXG", "spot_pair": "@182", "spot_token": "XAUT0", "perp_notional_usd": 9_000.0,
            "spot_notional_usd": 9_050.0, "live_funding_apr_pct": 11.0, "cum_cost_usd": 12.0, "est_exit_cost_usd": 9.0,
            "cum_funding_usd": 40.0, "cum_basis_mtm_usd": 1.0, "opened_ms": NOW_MS - 200 * H, "collateral_apr_pct": 2.0,
            "cum_collateral_yield_usd": 3.0,
        },
        "HYPE": {
            "base_symbol": "HYPE", "spot_pair": "HYPE/USDC", "perp_notional_usd": 7_000.0, "spot_notional_usd": 6_900.0,
            "live_funding_apr_pct": 14.0, "entry_cost_usd": 11.0, "cum_funding_usd": 4.0, "cum_basis_mtm_usd": -6.0,
            "opened_at_utc": "2026-12-19T07:30:00+00:00",
        },
        "BTC": {
            "base_symbol": "BTC", "perp_notional_usd": 5_000.0, "live_funding_apr_pct": -3.0, "rate_mode": "boros_fixed",
            "boros_maturity_ms": NOW_MS + 10 * DAY, "boros_locked_apr_pct": 7.5, "entry_cost_usd": 6.0, "hours_held": 12.0,
        },
        "ETH": {"base_symbol": "ETH", "perp_notional_usd": 4_000.0, "live_funding_apr_pct": -5.0, "cum_cost_usd": 5.0},
    }
    cross = {
        "BNB": _pair("BNB", apr=31.0, funding=22.0, mtm=2.0, cost=8.0, hours=60, hl_notional_usd=6_000.0, other_notional_usd=6_020.0, direction="Long HL / Short lighter", est_exit_cost_usd=4.0),
        "LTC": _pair("LTC", apr=18.0, funding=1.0, mtm=-3.0, cost=7.0, hours=9, leg_notional_usd=5_000.0),
        "XRP": _pair("XRP", apr=-6.0, funding=0.5, mtm=-2.0, cost=6.0, hours=20, leg_notional_usd=4_000.0),
    }
    hip3 = {
        "GOLD": _pair("GOLD", apr=22.0, funding=30.0, mtm=1.0, cost=9.0, hours=70, short_notional_usd=5_000.0, long_notional_usd=5_010.0, short_symbol="xyz:GOLD", long_symbol="flx:GOLD"),
        "TSLA": _pair("TSLA", apr=17.0, funding=0.8, mtm=0.0, cost=9.0, hours=5, leg_notional_usd=4_500.0),
        "NVDA": _pair("NVDA", apr=0.0, funding=0.2, mtm=-1.0, cost=8.0, hours=15, leg_notional_usd=4_000.0, direction="Short xyz / Long km"),
    }
    cex = [
        _pair("DOGE", apr=26.0, funding=35.0, mtm=3.0, cost=10.0, hours=80, hl_notional_usd=9_000.0, cex_notional_usd=9_020.0, ewma_12h_apr_pct=19.0),
        _pair("AVAX", apr=21.0, funding=2.0, mtm=-4.0, cost=9.0, hours=11, leg_notional_usd=8_000.0, direction="Short HL / Long okx"),
        _pair("WIF", apr=-9.0, funding=0.4, mtm=-2.0, cost=8.0, hours=16, leg_notional_usd=6_000.0),
    ]
    stat = {
        "BTC-ETH": {"base_symbol": "BTC-ETH", "notional_a_usd": 6_000.0, "notional_b_usd": 6_100.0, "cum_cost_usd": 7.0, "cum_pair_pnl_usd": 22.0, "opened_ms": NOW_MS - 40 * H, "direction": "Long BTC / Short ETH"},
        "SOL-AVAX": {"base_symbol": "SOL-AVAX", "leg_notional_usd": 5_000.0, "cum_pair_pnl_usd": -3.0, "hours_held": 4.0},
    }
    basket = {
        "BTC": {"coin": "BTC", "side": "LONG", "notional_usd": 3_000.0, "entry_cost_usd": 1.2, "opened_ms": NOW_MS - 30 * H},
        "SOL": {"coin": "SOL", "side": "SHORT", "notional_usd": 2_900.0, "entry_cost_usd": 1.1, "opened_ms": NOW_MS - 30 * H},
    }
    files: Files = {
        "hl_autopilot/state.json": _json(_fund_state()),
        "hl_autopilot/ticks.parquet": _ticks(34, 250_000.0, 252_900.0, net_equity_usd=0.0, rebalance_cost_usd=0.6),
        "hl_autopilot/tick_snapshot.json": _json(
            {
                "version": TICK_SNAPSHOT_VERSION,
                "ts_ms": NOW_MS - 10 * 60_000,
                "market": {"closes": {"BTC": [1.0, 2.0]}, "funding": {"ETH": 6.5, "SOL": 4.0}},
                "cfg": {},
            }
        ),
        "hl_spot_perp_paper/state.json": _json(
            _book(
                100_000.0, 100_260.0, spot, hlp_reserve_usd=12_000.0, hlp_apr_pct=13.2, cum_hlp_yield_usd=55.0,
                cum_collateral_yield_usd=6.0, treasury_lending_apr_pct=8.1, closed_positions_count=5,
                payback_achieved_count=3, cum_tier0_lending_yield_usd=39.0,
            )
        ),
        "hl_spot_perp_paper/ticks.parquet": _ticks(33, 100_000.0, 100_260.0, tick_costs_usd=0.5),
        "hl_spot_perp_paper/trades.parquet": _closed_trades("spot"),
        "hl_cross_dex_paper/state.json": _json(_book(50_000.0, 50_120.0, cross, closed_pairs_count=6, payback_achieved_count=4)),
        "hl_cross_dex_paper/ticks.parquet": _ticks(30, 50_000.0, 50_120.0, tick_costs_usd=0.9),
        "hl_cross_dex_paper/trades.parquet": _closed_trades("pair"),
        "hl_hip3_paper/state.json": _json(_book(50_000.0, 49_890.0, hip3)),
        "hl_hip3_paper/ticks.parquet": _ticks(28, 50_000.0, 49_890.0, tick_costs_usd=0.4),
        "hl_cex_dex_paper/state.json": _json(_book(100_000.0, 100_480.0, cex, reserve_yield_usd=20.0)),
        "hl_cex_dex_paper/ticks.parquet": _ticks(20, 100_000.0, 100_480.0, tick_costs_usd=0.7),
        "hl_cex_dex_paper/trades.parquet": _closed_trades("pair"),
        "hl_stat_arb_paper/state.json": _json(_book(100_000.0, 99_700.0, stat, cum_pair_pnl_usd=-60.0)),
        "hl_stat_arb_paper/ticks.parquet": _ticks(18, 100_000.0, 99_700.0, tick_costs_usd=0.8),
        "hl_stat_arb_paper/trades.parquet": _closed_trades("pair"),
        "hl_metamodel/state.json": _json(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_100.0,
                "positions": {
                    "BTC": {"hl_weight": -0.05, "cex_weight": 0.05, "cex_venue": "okx", "cum_pnl_usd": 12.5},
                    "ETH": {"hl_weight": 0.04, "cum_pnl_usd": -9.0, "l2_spread_bps": 3.0},
                    "SOL": {"cex_weight": -0.03, "cex_venue": "bybit", "cum_pnl_usd": -400.0},
                    "DUST": {"hl_weight": 0.0, "cex_weight": 0.0},
                },
            }
        ),
        "hl_metamodel/ticks.parquet": _ticks(25, 100_000.0, 99_100.0, fund_pnl_usd=1.1, cost_pnl_usd=-2.0),
        "hl_xsec_alpha_paper/state.json": _json(_book(50_000.0, 50_300.0, basket, cum_price_pnl_usd=190.0)),
        "hl_xsec_alpha_paper/ticks.parquet": _ticks(21, 50_000.0, 50_300.0, tick_costs_usd=0.6),
        "hl_micro_alpha_paper/state.json": _json(
            _book(
                25_000.0, 25_040.0,
                {
                    "ETH": {"coin": "ETH", "notional_usd": 1_500.0, "cum_cost_usd": 0.5, "status": "FILLED"},
                    "SOL": {"coin": "SOL", "notional_usd": 900.0, "status": "RESTING", "order_state": "resting"},
                },
                settlement_positions={"BTC": {"coin": "BTC", "notional_usd": 700.0, "cum_cost_usd": 0.2}},
                cum_bounce_pnl_usd=12.0,
            )
        ),
        "hl_boros_paper/state.json": _json(
            _book(50_000.0, 50_090.0, {"BTC-FIX": {"coin": "BTC", "notional_usd": 8_000.0, "live_spread_apr_pct": 6.0, "entry_cost_usd": 3.0}})
        ),
        "hl_boros_paper/ticks.parquet": _ticks(12, 50_000.0, 50_090.0, tick_costs_usd=0.2),
        "hl_testnet_attribution/attribution.json": _json(
            {
                "observed_at_ms": NOW_MS - 2 * H,
                "equity_usd": 940.0,
                "net_external_flow_usd": 1_000.0,
                "funding_pnl_usd": 3.0,
                "fees_usd": -4.5,
                "realized_price_pnl_usd": -50.0,
                "unrealized_price_pnl_usd": -8.5,
                "open_positions_count": 2,
                "per_coin": [
                    {"coin": "BTC", "position_sz": 0.002, "position_usd": 180.0, "fees_usd": 0.4, "funding_pnl_usd": 0.9, "unrealized_pnl_usd": 4.0, "net_pnl_usd": 4.5, "fills_count": 9},
                    {"coin": "kPEPE", "position_sz": -900.0, "position_usd": -90.0, "fees_usd": 0.6, "funding_pnl_usd": -0.2, "unrealized_pnl_usd": -7.0, "net_pnl_usd": -52.0, "fills_count": 30, "leverage_mode": "isolated"},
                    {"coin": "SOL", "position_sz": 0.0, "fees_usd": 1.1, "net_pnl_usd": -6.0, "fills_count": 12},
                    {"coin": "ARB", "position_sz": 0.0, "fees_usd": 0.0, "net_pnl_usd": 0.0},
                    "broken-row",
                ],
            }
        ),
        "hl_testnet_attribution/fills.parquet": _frame(
            [
                {"time_ms": NOW_MS - 90 * H, "coin": "BTC", "side": "B", "sz": 0.001, "startPosition": 0.0, "fee": 0.02},
                {"time_ms": NOW_MS - 80 * H, "coin": "BTC", "side": "B", "sz": 0.001, "startPosition": 0.001, "fee": 0.02},
                {"time_ms": NOW_MS - 70 * H, "coin": "SOL", "side": "A", "sz": 2.0, "startPosition": 2.0, "fee": 0.05},
                {"time_ms": NOW_MS - 60 * H, "coin": "kPEPE", "side": "A", "sz": 900.0, "startPosition": 400.0, "fee": 0.03},
            ]
        ),
        "hl_testnet_risk/latest.json": _json(
            {
                "observed_at_ms": NOW_MS - H,
                "equity_usd": 938.0,
                "open_positions": 2,
                "drawdown_from_peak_pct": 6.4,
                "capital_loss_pct": 6.2,
                "unmanaged_orphan_positions": 1,
                "per_coin": [
                    {"coin": "BTC", "szi": 0.002, "notional_usd": 181.0, "unrealized_pnl_mark_usd": 4.2, "funding_apr_pct": 10.0},
                    {"coin": "kPEPE", "szi": -900.0, "notional_usd": 91.0, "unrealized_pnl_mark_usd": -7.1, "funding_apr_pct": 21.0},
                    {"coin": "ETH", "szi": -0.02, "notional_usd": 60.0, "unrealized_pnl_mark_usd": -0.01},
                    {"coin": "FLAT", "szi": 0.0, "notional_usd": 0.0},
                    None,
                ],
            }
        ),
        "hl_testnet_audit.jsonl": {
            "__text__": "\n".join(
                [
                    json.dumps({"ts_ms": NOW_MS - 6 * DAY, "equity_usd": 1_000.0, "capital_base_usd": 1_000.0}),
                    "",
                    "{broken",
                    json.dumps({"ts_ms": NOW_MS - 5 * DAY, "equity_usd": 999.0, "mode": "dry_run"}),
                    json.dumps({"ts_ms": NOW_MS - 4 * DAY, "equity_usd": 0.0}),
                    json.dumps({"ts_ms": NOW_MS - 3 * DAY, "equity_usd": 970.0}),
                    json.dumps({"ts_ms": NOW_MS - 2 * H, "equity_usd": 941.0, "capital_base_usd": 1_000.0}),
                ]
            )
        },
        "hl_mm_paper_queue/summary.json": _json(
            {
                "starting_capital_usd": 10_000.0,
                "equity_usd": 9_964.0,
                "summaries": {
                    "HYPE": {"inventory_usd": 320.0, "fills_count": 40, "vw_markout_5s_bps": 0.6, "net_pnl_usd": 3.0},
                    "BTC": {"inventory_usd": -210.0, "fills_count": 25, "vw_markout_5s_bps": -1.9, "net_pnl_usd": -39.0},
                    "ETH": {"inventory_usd": 0.0, "fills_count": 3},
                    "bad": 1,
                },
            }
        ),
        "hl_mm_paper_queue/ticks.parquet": _ticks(9, 10_000.0, 9_964.0),
        "hl_hyperevm_yield_stack/snapshot.json": _json(
            {
                "inputs": {
                    "observed_at_ms": NOW_MS - H,
                    "felix_usdc_apy_pct": 8.8,
                    "felix_usdc_tvl_usd": 30_000_000.0,
                    "hyperlend_usdc_apy_pct": 14.0,
                    "hyperlend_usdc_tvl_usd": 9_000_000.0,
                    "hyperlend_usdc_utilization_pct": 93.0,
                    "arb_morpho_gtusdgp_apy_pct": 9.4,
                    "arb_morpho_gtusdgp_tvl_usd": 22_000_000.0,
                },
                "strategies": [{"protocol": "pendle_pt", "net_deposit_apr_pct": 12.0, "rate_type": "fixed"}],
            }
        ),
        "hl_hyperevm_defi/snapshot.json": _json(
            {"observed_at_ms": NOW_MS - H, "vaults": [{"name": "Hyperliquidity Provider (HLP)", "apr_pct": 12.7}]}
        ),
        "hl_worker_status.json": _json(_worker_status()),
    }
    # The fund's ledger has its own net equity column; keep it equal to the gross one less a fee.
    spec = files["hl_autopilot/ticks.parquet"]["__parquet__"]
    eq, net = spec["columns"].index("equity_usd"), spec["columns"].index("net_equity_usd")
    for row in spec["data"]:
        row[net] = row[eq] - 300.0
    return files


def _overview(files: Files, **extra: Any) -> dict[str, Any]:
    """The part of ``/api/v1/overview`` the report reads besides the books' own files."""
    return {
        "autopilot": _doc(files, "hl_autopilot/state.json") if "hl_autopilot/state.json" in files else None,
        "worker_status": _worker_status(),
        "attribution": {
            **_doc(files, "hl_testnet_attribution/attribution.json"),
            "real_alo_fill_rate_pct": 91.0,
            "total_fills": 51,
            "signal_source": "autopilot+metamodel",
            "paper_comparison": {"tracking_diff_pct": -1.2},
        },
        "circuit_breaker": {"tripped": False},
        "reconciliation": {"ok": True},
        "reconciliation_bridge": {
            "total_tracking_diff_bps": -310.0,
            "bridge_components_bps": {"universe_mismatch_bps": -40.0},
            "window_applied": True,
            "data_completeness": {"has_paper_comparison": True, "comparable_sources": True, "has_window_fills": True},
        },
        "testnet_audit_recent": [
            {"mode": "live", "is_agent_wallet": True, "capital_base_usd": 1_000.0, "thin_book_blocked_coins": ["ARB", "OP"]},
            {"mode": "dry_run", "oracle_band_blocked_coins": ["OP", "TIA"]},
        ],
        "boros": {
            "markets": [
                {"market_id": 11, "underlying": "BTC", "is_hyperliquid": True, "best_bid_apr_pct": 8.1, "floating_apr_pct": 6.0, "days_to_maturity": 24.0, "name": "BTC-FIX"},
                {"market_id": 12, "underlying": "DOGE", "best_bid_apr_pct": 9.9, "days_to_maturity": 1.0},
                {"market_id": 13, "underlying": "ETH", "best_bid_apr_pct": 0.4, "days_to_maturity": 30.0},
                {"market_id": 14, "underlying": "SOL", "best_bid_apr_pct": 12.0, "floating_apr_pct": 14.5, "days_to_maturity": 50.0},
                {"is_spread_market": True},
                "broken",
            ]
        },
        "onchain_events": {"active_alert_keys": ["hlp_drawdown", "whale<1>"]},
        **extra,
    }


def _scenario(files: Files, overview: dict[str, Any] | None = None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"now_utc": {"__dt__": NOW.isoformat()}}
    if overview is not None:
        kwargs["overview"] = overview
    return {
        "call": "build_payback_payload",
        "now_ms": NOW_MS,
        "env": {},
        "args": [{"__path__": "."}],
        "kwargs": kwargs,
        "files": files,
    }


def _broken_files(files: Files) -> Files:
    """Every second file is unreadable, each in its own way."""
    texts = ("", "{broken", "[1, 2]", "null", '"text"')
    return {rel: {"__text__": texts[i % 5]} if i % 2 else spec for i, (rel, spec) in enumerate(sorted(files.items()))}


def _wrong_types(value: Any, depth: int = 0) -> Any:
    """Numbers as strings, text and null in place of numbers: what a hand-edited or half-written state looks like."""
    if isinstance(value, dict):
        return {k: _wrong_types(v, depth + i) for i, (k, v) in enumerate(value.items())}
    if isinstance(value, float):
        return (str(value), None, value, "n/a", value)[depth % 5]
    return value


def _blocked_reserve_fund(files: Files) -> Files:
    state = _doc(files, "hl_autopilot/state.json")
    state["risk_telemetry"]["reserve_guard"] = {"blocked": True, "reason": "peg_deviation"}
    return {**files, "hl_autopilot/state.json": _json(state)}


def _older_fund(files: Files) -> Files:
    """State written by older versions: no realized P&L per sleeve, no fee multiplier, the old CTA cost key."""
    state = _doc(files, "hl_autopilot/state.json")
    for key in (
        "sleeve_cum_pnl_usd", "cum_tier0_lending_yield_usd", "cum_hlp_savings_yield_usd", "yield_stack_apr_pct",
        "yield_stack_held_mix", "yield_stack_held_lots", "net_equity_usd", "sleeve_allocations_usd",
    ):
        state.pop(key)
    cta = state["cta_state"]
    cta.pop("cum_turnover_cost_usd"), cta.pop("idle_collateral_swept_share")
    cta["cum_cost_usd"] = 7.0
    telemetry = state["risk_telemetry"]
    telemetry.pop("mgmt_fee_base_mult")
    telemetry["capital_efficiency"].pop("recycled_hc_margin_usd")
    telemetry["capital_efficiency"]["hc_locked_margin_usd"] = 5_000.0
    telemetry["portable_alpha"].pop("per_sleeve_overlay_margin_usd")
    cex = _doc(files, "hl_cex_dex_paper/state.json")
    out = {**files, "hl_autopilot/state.json": _json(state), "hl_cex_dex_paper/state.json": _json(cex)}
    # Without observed ticks the CEX×DEX pace is the projection of the open pairs.
    out.pop("hl_cex_dex_paper/ticks.parquet")
    out.pop("hl_testnet_risk/latest.json")
    return out


def _observed_cex_income(files: Files) -> Files:
    ticks = _ticks(20, 100_000.0, 100_480.0, tick_costs_usd=0.7, tick_funding_usd=1.4, tick_idle_yield_usd=0.3)
    return {**files, "hl_cex_dex_paper/ticks.parquet": ticks}


def _cta_released(files: Files) -> Files:
    """The CTA is at 0% but its past P&L and costs are still on the fund's ledger; nothing went to the reserves."""
    state = _doc(files, "hl_autopilot/state.json")
    keep = ("spot_perp_paper", "cex_dex_paper")
    state["sleeves"] = [s for s in state["sleeves"] if s["name"] in keep]
    state["sleeves"] += [{"name": "crisis_cta", "allocation_usd": 0.0, "target_weight_pct": 0.0}, "broken-row"]
    return {**files, "hl_autopilot/state.json": _json(state)}


def scenarios() -> dict[str, dict[str, Any]]:
    fund = regular_fund()
    only_states = {k: v for k, v in fund.items() if k.endswith("state.json")}
    typed = {k: _json(_wrong_types(json.loads(v["__text__"]))) if k.endswith("state.json") else v for k, v in fund.items()}
    paused = _overview(fund, worker_status=_worker_status(metamodel_enabled=False))
    tripped = _overview(fund, circuit_breaker={"tripped": True}, reconciliation={"ok": False}, reconciliation_bridge=None)
    older = _older_fund(fund)
    older_overview = _overview(older, yield_stack={
        "inputs": {"hlp_apr_pct": 10.5},
        "strategies": [
            {"net_deposit_apr_pct": 11.0, "rate_type": "fixed", "liq_buffer_pct": 35.0},
            {"net_deposit_apr_pct": 44.0, "rate_type": "benchmark"},
            {"net_deposit_apr_pct": 19.0, "rate_type": "loop", "liq_buffer_pct": 8.0},
        ],
    })
    no_sleeves = _doc(fund, "hl_autopilot/state.json")
    no_sleeves.pop("sleeves")
    out = {
        "empty_root": _scenario({}),
        "empty_overview": _scenario({}, {}),
        "regular_fund": _scenario(fund, _overview(fund)),
        "regular_fund_from_disk": _scenario(fund),
        "states_without_ledgers": _scenario(only_states, {}),
        "ledgers_without_states": _scenario({k: v for k, v in fund.items() if not k.endswith("state.json")}, {}),
        "broken_files": _scenario(_broken_files(fund), {}),
        "wrong_types": _scenario(typed, {}),
        "blocked_reserve": _scenario(_blocked_reserve_fund(fund), {}),
        "older_state_format": _scenario(older, older_overview),
        "observed_cex_income": _scenario(_observed_cex_income(fund), {}),
        "metamodel_paused": _scenario(fund, paused),
        "breaker_tripped": _scenario(fund, tripped),
        "cta_released": _scenario(_cta_released(fund), {}),
        "fund_without_sleeves": _scenario({**fund, "hl_autopilot/state.json": _json(no_sleeves)}, {}),
    }
    return copy.deepcopy(out)
