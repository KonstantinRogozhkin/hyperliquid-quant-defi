"""Targeted regression suite for C1, H7, H8, H9, H10, H11, H12, M1, M2, M5, M6 & L2 diagnostics fixes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.diagnostics.doctor import (
    _JOB_ARTIFACT_KEY,
    build_mm_feature_health,
    compute_job_phase_sla,
    evaluate_system_invariants,
)
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
from hl_quant.diagnostics.standards import (
    CANONICAL_STRATEGY_MAP,
    canonical_strategy_id,
    ensure_deploy_epoch_file,
    resolve_deploy_epoch,
)
from hl_quant.hl_telemetry_diagnostics import (
    _compute_venue_margin_headroom,
    build_autopilot_attribution_payload,
    build_gates_diagnostics_payload,
    build_metrics_diagnostics_bundle,
    build_risk_stress_payload,
    build_trade_timeline_payload,
    build_trades_payload,
    compute_deploy_epoch_comparison,
    finalize_closed_position_timeline,
    make_trade_id,
    record_gate_pass,
    record_gate_rejection,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


# ---------------------------------------------------------------------------
# C1: Risk Stress & Venue Margin Headroom
# ---------------------------------------------------------------------------


def test_c1_venue_margin_headroom_autopilot_scaling_proportional_ext_and_hip3_lighter(tmp_path: Path) -> None:
    ts0 = 1_796_000_000_000
    # Autopilot allocates $0 to spot_perp_paper (must NOT inject phantom HL equity),
    # $60k to cross_dex_paper (6 external DEXes), $40k to hip3_paper (HL/Lighter split),
    # $20k to boros_paper, $20k to listing_short_paper, $10k to crisis_cta.
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 150_000.0,
            "gross_equity_usd": 150_000.0,
            "net_equity_usd": 150_000.0,
            "last_tick_ms": ts0,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 0.0,
                "cross_dex_paper": 60_000.0,
                "hip3_paper": 40_000.0,
                "boros_paper": 20_000.0,
                "listing_short_paper": 20_000.0,
                "crisis_cta": 10_000.0,
            },
            "cta_state": {"weights": {"BTC": 0.5}, "cum_pnl_usd": 0.0, "cum_cost_usd": 0.0},
        },
    )
    # 0%-allocated spot_perp_paper with giant standalone equity ($500k) -> must be ignored!
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 500_000.0,
            "positions": {"BTC": {"spot_notional_usd": 50_000.0, "perp_margin_usd": 10_000.0}},
        },
    )
    # cross_dex_paper: standalone $120k scaled by 0.5 -> eff_eq=$60k ($30k HL, $30k split across 6 ext DEXes).
    # Each of 6 DEXes has $10k standalone pos -> leg_m = 5k * 0.5 = 2.5k locked -> total ext locked = 15k -> 50% headroom on EVERY ext DEX!
    ext_dexes = ["paradex", "edgex", "extended", "vest", "pacifica", "grvt"]
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "equity_usd": 120_000.0,
            "positions": {
                f"C{i}@{dex}": {"other_dex": dex, "margin_locked_usd": 10_000.0}
                for i, dex in enumerate(ext_dexes)
            },
        },
    )
    # hip3_paper: standalone $40k (scale=1.0), 1 pos HL(xyz) vs Lighter with $16k total margin -> $8k HL + $8k Lighter,
    # equity split $20k HL + $20k Lighter -> Lighter headroom = 100 - 8/20*100 = 60.0%
    _write_json(
        tmp_path / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 40_000.0,
            "positions": {
                "SILVER": {
                    "base_symbol": "SILVER",
                    "short_dex": "lighter",
                    "long_dex": "xyz",
                    "margin_locked_usd": 16_000.0,
                }
            },
        },
    )
    # boros_paper: $20k equity, collateral_posted_usd=$6k (no margin_locked_usd field)
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 20_000.0,
            "positions": {"m1": {"collateral_posted_usd": 6_000.0, "notional_usd": 24_000.0}},
        },
    )
    # listing_short_paper: $20k equity, $15k gross notional -> $5k locked (3x)
    _write_json(
        tmp_path / "hl_listing_short_paper" / "state.json",
        {
            "equity_usd": 20_000.0,
            "gross_notional_usd": 15_000.0,
            "positions": {
                "NEWCOIN": {
                    "coin": "NEWCOIN",
                    "notional_usd": 6_000.0,
                    "btc_size": 0.1,
                    "last_btc_px": 90_000.0,
                }
            },
        },
    )

    headroom = _compute_venue_margin_headroom(tmp_path, overview=None)
    # Every external DEX has exact 50.0% headroom (NOT 91.67% from 6x equity duplication!)
    for dex in ext_dexes:
        assert headroom[dex] == pytest.approx(50.0, abs=0.01)
    # Lighter leg from hip3_paper gets its own venue key with 60.0% headroom
    assert headroom["lighter"] == pytest.approx(60.0, abs=0.01)
    # Hyperliquid total:
    # eq = 30k (cross_dex HL half) + 20k (hip3 HL half) + 20k (boros) + 20k (listing_short) + 10k (cta) = 100k
    # locked = 15k (cross_dex HL) + 8k (hip3 HL) + 6k (boros) + 5k (listing_short) + 5k (cta 0.5*10k) = 39k
    # headroom = 61.0% (if 0%-allocated $500k spot_perp leaked in, headroom would be ~93%!)
    assert headroom["hyperliquid"] == pytest.approx(61.0, abs=0.01)


def test_c1_spot_perp_includes_spot_notional_in_headroom(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "margin_locked_usd": 20_000.0,  # perp-only top-level field
            "positions": {
                "BTC": {
                    "spot_notional_usd": 60_000.0,
                    "perp_margin_usd": 20_000.0,
                    "margin_locked_usd": 20_000.0,
                }
            },
        },
    )
    headroom = _compute_venue_margin_headroom(tmp_path, overview=None)
    # Total locked = 60k spot + 20k perp = 80k / 100k -> 20.0% headroom (NOT 80.0%!)
    assert headroom["hyperliquid"] == pytest.approx(20.0, abs=0.01)


def test_c1_stress_scenarios_hyperevm_carry_notional_tradfi_filter_and_ex_ante_beta(tmp_path: Path) -> None:
    ts0 = 1_796_000_000_000
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 200_000.0,
            "gross_equity_usd": 200_000.0,
            "net_equity_usd": 200_000.0,
            "last_tick_ms": ts0,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 50_000.0,
                "hyperevm_yield_stack": 30_000.0,
                "spot_perp_paper": 40_000.0,
                "xsec_alpha_paper": 60_000.0,
                "crisis_cta": 20_000.0,
            },
            "cta_state": {
                "weights": {
                    "ETH": 0.5,         # crypto alt -> $10k alt exposure
                    "xyz:NVDA": 0.4,    # TradFi equity -> excluded
                    "PAXG": 0.3,        # gold -> excluded
                    "XAU": 0.2,         # gold -> excluded
                    "EUR": 0.2,         # FX -> excluded
                    "CL": 0.2,          # crude oil -> excluded
                    "SP500": 0.2,       # equity index -> excluded
                    "SILVER": 0.2,      # metal -> excluded
                    "NATGAS": 0.2,      # commodity -> excluded
                },
                "cum_pnl_usd": 0.0,
                "cum_cost_usd": 0.0,
            },
        },
    )
    # spot_perp standalone $80k scaled 0.5 -> $40k alloc; open leg notional $40k -> scaled carry notional = $20k
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 80_000.0,
            "positions": {
                "HYPE": {"spot_notional_usd": 40_000.0, "perp_notional_usd": 40_000.0, "perp_margin_usd": 10_000.0}
            },
        },
    )
    # xsec_alpha_paper has ex-ante net_btc_beta = 0.20 (no analytics.market_exposure OLS beta passed!)
    # Portfolio ex-ante beta = (60k / 200k) * 0.20 = 0.06
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 60_000.0,
            "net_btc_beta": 0.20,
            "positions": {},
        },
    )

    stress = build_risk_stress_payload(tmp_path, analytics=None)
    lt = stress["lookthrough"]
    assert lt["lookthrough_hyperevm_pct"] == pytest.approx(15.0, abs=0.01)
    assert lt["net_btc_beta"] == pytest.approx(0.06, abs=1e-4)

    by_sc = {s["scenario"]: s for s in stress["scenarios"]}
    # usdt0_depeg_neg1: -1% on tier0 ($50k) + hyperevm ($30k) + any swept spot_perp cash (0 here since no sweep fields) = -$800
    assert by_sc["usdt0_depeg_neg1"]["portfolio_pnl_usd"] == pytest.approx(-800.0, abs=0.5)
    # funding_inversion_neg50: -$20k * 0.50 * (7/365) = -$191.78 (NOT -$479.45 from hardcoded 25% of $200k!)
    assert by_sc["funding_inversion_neg50"]["carry_notional_usd"] == pytest.approx(20_000.0, abs=0.01)
    assert by_sc["funding_inversion_neg50"]["portfolio_pnl_usd"] == pytest.approx(-20_000.0 * 0.50 * (7.0 / 365.0), abs=0.02)
    # alts_down_35: only ETH ($10k) * -35% = -$3,500 (all TradFi/FX/commodities excluded!)
    assert by_sc["alts_down_35"]["portfolio_pnl_usd"] == pytest.approx(-3_500.0, abs=0.02)
    # btc_down_20 / btc_up_20 use ex-ante beta = 0.06 -> -$2,400 / +$2,400
    assert by_sc["btc_down_20"]["portfolio_pnl_usd"] == pytest.approx(-2_400.0, abs=0.02)
    assert by_sc["btc_up_20"]["portfolio_pnl_usd"] == pytest.approx(+2_400.0, abs=0.02)


# ---------------------------------------------------------------------------
# H7: XSec REBALANCE trim + add-on + fee breakdown reconciliation
# ---------------------------------------------------------------------------


def test_h7_xsec_rebalance_trims_addons_and_cost_breakdown_identity(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    _write_json(tmp_path / "hl_xsec_alpha_paper" / "state.json", {"equity_usd": 50_020.50, "positions": {}})
    # Lifecycle: OPEN $1000 (cost $0.50 = 0.35 fee + 0.15 slip)
    # -> REBALANCE trim 40% ($400, exit cost $0.20 = 0.14 fee + 0.06 slip, rt_cost $0.40, fund $0.80, basis $8.00, net $8.40)
    # -> REBALANCE add-on +$500 (cost $0.25 = 0.175 fee + 0.075 slip, NO final_net_pnl_usd -> NaN in parquet)
    # -> CLOSE $1100 (cost $0.55 = 0.385 fee + 0.165 slip, scaled entry_fee=0.21, entry_slip=0.09, rt_cost=1.10, fund $1.20, basis $12.00, net $12.10)
    # Total realized net PnL = 8.40 + 12.10 = 20.50 (matches equity delta 50020.50 - 50000.00 = 20.50!)
    # Total RT cost = 0.40 + 1.10 = 1.50 (= 0.50 + 0.20 + 0.25 + 0.55)
    _write_parquet(
        tmp_path / "hl_xsec_alpha_paper" / "trades.parquet",
        [
            {
                "ts_ms": t0,
                "action": "OPEN",
                "coin": "ETH",
                "side": "long",
                "notional_usd": 1000.0,
                "cost_usd": 0.50,
                "entry_fee_usd": 0.35,
                "entry_slippage_usd": 0.15,
                "exit_fee_usd": 0.0,
                "exit_slippage_usd": 0.0,
            },
            {
                "ts_ms": t0 + 3_600_000,
                "action": "REBALANCE",
                "coin": "ETH",
                "side": "long",
                "notional_usd": 400.0,
                "cost_usd": 0.20,
                "entry_fee_usd": 0.0,
                "entry_slippage_usd": 0.0,
                "exit_fee_usd": 0.14,
                "exit_slippage_usd": 0.06,
                "round_trip_cost_usd": 0.40,
                "funding_pnl_usd": 0.80,
                "basis_pnl_usd": 8.00,
                "final_net_pnl_usd": 8.40,
            },
            {
                "ts_ms": t0 + 7_200_000,
                "action": "REBALANCE",
                "coin": "ETH",
                "side": "long",
                "notional_usd": 500.0,
                "cost_usd": 0.25,
                "entry_fee_usd": 0.175,
                "entry_slippage_usd": 0.075,
                "exit_fee_usd": 0.0,
                "exit_slippage_usd": 0.0,
                "final_net_pnl_usd": float("nan"),
            },
            {
                "ts_ms": t0 + 10_800_000,
                "action": "CLOSE",
                "coin": "ETH",
                "side": "long",
                "notional_usd": 1100.0,
                "cost_usd": 0.55,
                "entry_fee_usd": 0.21,
                "entry_slippage_usd": 0.09,
                "exit_fee_usd": 0.385,
                "exit_slippage_usd": 0.165,
                "round_trip_cost_usd": 1.10,
                "funding_pnl_usd": 1.20,
                "basis_pnl_usd": 12.00,
                "final_net_pnl_usd": 12.10,
                "exit_reason": "signal_exit",
            },
        ],
    )

    res = build_trades_payload(tmp_path, strategy="xsec_alpha_paper", status="closed", limit=10)
    assert res["count"] == 1
    tr = res["trades"][0]
    assert tr["net_pnl_usd"] == pytest.approx(20.50, abs=0.01)
    assert tr["funding_pnl_usd"] == pytest.approx(2.00, abs=0.01)
    assert tr["basis_pnl_usd"] == pytest.approx(20.00, abs=0.01)
    assert tr["round_trip_cost_usd"] == pytest.approx(1.50, abs=1e-4)

    cb = tr["costs_breakdown_usd"]
    assert cb["entry_fee"] == pytest.approx(0.35, abs=1e-4)
    assert cb["entry_slippage"] == pytest.approx(0.15, abs=1e-4)
    assert cb["exit_fee"] == pytest.approx(0.525, abs=1e-4)
    assert cb["exit_slippage"] == pytest.approx(0.225, abs=1e-4)
    assert cb["rebalance_or_other_fee"] == pytest.approx(0.25, abs=1e-4)
    assert sum(cb.values()) == pytest.approx(tr["round_trip_cost_usd"], abs=1e-4)

    realized_rt_bps = tr["slippage_audit_bps"]["realized_rt_bps"]
    assert tr["entry_cost_bps"] + tr["exit_cost_bps"] + tr["rebalance_cost_bps"] == pytest.approx(realized_rt_bps, abs=1e-6)


# ---------------------------------------------------------------------------
# H8 & L2: Timelines (leg marks, synthetic open point, non-null live ts)
# ---------------------------------------------------------------------------


def test_h8_l2_timelines_leg_marks_synthetic_open_and_reconstructed_ts(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    t1 = t0 + 4 * 3_600_000

    # 1) finalize_closed_position_timeline records px_long / px_short from extract_leg_marks(pos)
    pos = {
        "opened_ms": t0,
        "last_long_px": 101.25,
        "last_short_px": 101.85,
        "timeline_snapshots": [],
    }
    state_dir = tmp_path / "hl_hip3_paper"
    finalize_closed_position_timeline(
        state_dir,
        strategy_id="hip3_paper",
        pair="GOLD",
        pos=pos,
        ts_ms=t1,
        exit_reason="mean_reverted",
        spot_1h_apr=5.0,
        net_pnl_usd=12.0,
    )
    tid = make_trade_id("hip3_paper", "GOLD", t0)
    tl_closed = build_trade_timeline_payload(tmp_path, tid)
    assert tl_closed is not None
    assert tl_closed["source"] == "ring_buffer"
    # Synthetic open point prepended because ring buffer had only 1 point (exit) and no event == "open"
    assert len(tl_closed["snapshots"]) >= 2
    assert tl_closed["snapshots"][0]["event"] == "open"
    assert tl_closed["snapshots"][0]["t_plus_h"] == 0.0
    assert tl_closed["snapshots"][0]["ts_ms"] == t0
    exit_snap = tl_closed["snapshots"][-1]
    assert exit_snap["px_long"] == pytest.approx(101.25)
    assert exit_snap["px_short"] == pytest.approx(101.85)

    # 2) Reconstructed open position timeline ALWAYS fills ts_ms & observed_at_utc (never None)
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": t1,
            "positions": {
                "ETH": {
                    "base_symbol": "ETH",
                    "opened_ms": t0,
                    "hours_held": 4.0,
                    "spot_notional_usd": 10_000.0,
                    "perp_margin_usd": 2_500.0,
                    "entry_spread_apr_pct": 25.0,
                    "live_spread_apr_pct": 18.0,
                    "cum_funding_usd": 5.0,
                    "cum_cost_usd": 2.0,
                    "net_pnl_usd": 3.0,
                }
            },
        },
    )
    open_tid = make_trade_id("spot_perp_paper", "ETH", t0)
    tl_open = build_trade_timeline_payload(tmp_path, open_tid)
    assert tl_open is not None
    assert tl_open["source"] == "reconstructed"
    assert len(tl_open["snapshots"]) == 2
    live_snap = tl_open["snapshots"][-1]
    assert live_snap["event"] == "live"
    assert live_snap["ts_ms"] == t1
    assert live_snap["observed_at_utc"] is not None


# ---------------------------------------------------------------------------
# H9 & M5: Gates Windowing, MM Universe Filter, Spot+Perp ITD Buckets,
#          Counterfactual Preservation, Safety vs Tunable Classification
# ---------------------------------------------------------------------------


def test_h9_gates_strict_windowing_window_hours_mm_filter_counterfactual_and_gate_class(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    deploy_ms = now_ms - 6 * 3_600_000  # 6h ago
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_h9", now_ms=deploy_ms)

    # Sleeve 1: cross_dex_paper with 7216 lifetime rejections, hourly buckets = 150 in last 6h (ring capped at 100)
    cd_st: dict[str, Any] = {
        "equity_usd": 50_000.0,
        "last_tick_ms": now_ms,
        "started_at_ms": now_ms - 72 * 3_600_000,
        "gate_rejections": {"l2_slippage": 7000, "ewma_gate": 216},
        "gate_hourly_buckets_since_ms": deploy_ms - 3_600_000,
        "gate_hourly_buckets": {},
        "recent_gate_rejections": [],
        "recent_gate_passes": [],
        "positions": {},
    }
    for i in range(150):
        record_gate_rejection(
            cd_st,
            ts_ms=deploy_ms + 60_000 + i * 10_000,
            symbol=f"SYM{i}",
            venue="lighter",
            apr_pct=35.0 if i == 0 else 15.0,
            reason="blacklisted_pair" if i == 0 else "l2_slippage",
            detail="blacklisted_pair" if i == 0 else "slip=8bps",
            failed_gates=["blacklisted_pair"] if i == 0 else ["l2_slippage"],
        )
    record_gate_pass(cd_st, ts_ms=deploy_ms + 3_600_000, symbol="BTC", venue="lighter", apr_pct=20.0)
    _write_json(tmp_path / "hl_cross_dex_paper" / "state.json", cd_st)

    # Sleeve 2: spot_perp_paper with NO signals_passed_count and NO trades.parquet, only gate_hourly_buckets
    h_idx = now_ms // 3_600_000
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": now_ms,
            "gate_rejections": {"ewma_gate": 10},
            "gate_hourly_buckets": {str(h_idx): {"passed": 5, "rejected": 10}},
            "recent_gate_rejections": [
                {
                    "ts_ms": now_ms - 1_800_000,
                    "symbol": "NVDA",
                    "venue": "hyperliquid",
                    "apr_pct": 120.0,
                    "reason": "underlying_cash_closed",
                    "reason_raw": "underlying_cash_closed",
                    "failed_gates": ["timing_gate"],
                },
                {
                    "ts_ms": now_ms - 1_200_000,
                    "symbol": "SOL",
                    "venue": "hyperliquid",
                    "apr_pct": 28.0,
                    "reason": "ewma_gate",
                    "reason_raw": "ewma_below_min",
                    "failed_gates": ["ewma_gate"],
                },
            ],
            "positions": {},
        },
    )

    # Sleeve 3: mm_paper_queue with 2 active coins + 27 retired coins
    mm_summaries: dict[str, Any] = {
        "ETH": {"coin": "ETH", "paused": False, "inventory_usd": 0.0},
        "SOL": {"coin": "SOL", "paused": True, "pause_reason": "high_vol_regime:rv=180bps", "inventory_usd": 0.0},
    }
    for i in range(27):
        mm_summaries[f"RET{i}"] = {
            "coin": f"RET{i}",
            "paused": True,
            "pause_reason": "compressed_book_spread",
            "inventory_usd": 0.0,
        }
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": now_ms,
            "active_universe": ["ETH", "SOL"],
            "summaries": mm_summaries,
        },
    )

    # Matured counterfactual entry carrying original reason / failed_gates / entry_apr_pct
    _write_json(
        tmp_path / "hl_counterfactual" / "latest.json",
        {
            "rejected_gates": {
                f"cex_dex_paper|DOGE|bybit|{deploy_ms + 300_000}": {
                    "strategy_id": "cex_dex_paper",
                    "symbol": "DOGE",
                    "venue": "bybit",
                    "ts_ms": deploy_ms + 300_000,
                    "evaluated_at_ms": now_ms - 60_000,
                    "reason": "l2_slippage",
                    "reason_raw": "l2_slippage_exceeded",
                    "failed_gates": ["l2_slippage", "payback_gate"],
                    "entry_apr_pct": 54.0,
                    "avg_apr_24h_pct": 18.5,
                    "shadow_net_pnl_24h_bps": 11.2,
                }
            }
        },
    )

    g_dep = build_gates_diagnostics_payload(tmp_path, window="since_deploy", limit=10)
    # 1) Actual window_hours == 6.0 (NOT hardcoded 24.0!)
    assert g_dep["window_hours"] == pytest.approx(6.0, abs=0.05)
    assert g_dep["breakdown_window_applied"] is True
    assert g_dep["truncated"] is True
    # 2) NO silent fallback to 7216 lifetime rejections!
    cd_s = g_dep["by_strategy"]["cross_dex_paper"]
    assert cd_s["rejected"] == 150
    assert cd_s["rejected_lifetime"] > 7200
    assert cd_s["truncated"] is True
    assert cd_s["breakdown_window_applied"] is True
    assert sum(cd_s["counts_by_reason"].values()) == 100
    assert g_dep["total_rejections"] < 500  # 150 (cross_dex) + 2 (spot_perp) + 1 (mm active) = 153 (NEVER 7216!)
    # 3) mm_paper_queue excludes all 27 retired coins (only 1 paused active coin SOL)
    mm_s = g_dep["by_strategy"]["mm_paper_queue"]
    assert mm_s["rejected"] == 1
    assert mm_s["passed"] == 1
    # 4) top_rejected tags gate_class; top_missed_opportunities filters out safety gates (underlying_cash_closed, blacklisted_pair)
    top_by_sym = {e["symbol"]: e for e in g_dep["top_rejected"]}
    assert top_by_sym["NVDA"]["gate_class"] == "safety"
    assert top_by_sym["SOL"]["gate_class"] == "tunable"
    missed_syms = {e["symbol"] for e in g_dep["top_missed_opportunities"]}
    assert "NVDA" not in missed_syms
    assert "SYM0" not in missed_syms
    assert "SOL" in missed_syms
    # 5) rejected_counterfactual_24h preserves original reason, reason_raw, failed_gates, entry_apr_pct
    cf_items = g_dep["rejected_counterfactual_24h"]["items"]
    doge_cf = next(it for it in cf_items if it["symbol"] == "DOGE")
    assert doge_cf["reason"] == "l2_slippage"
    assert doge_cf["reason_raw"] == "l2_slippage_exceeded"
    assert doge_cf["failed_gates"] == ["l2_slippage", "payback_gate"]
    assert doge_cf["apr_pct"] == pytest.approx(54.0)
    assert doge_cf["entry_apr_pct"] == pytest.approx(54.0)
    assert doge_cf["realized_24h_apr_pct"] == pytest.approx(18.5)

    # 6) ITD: spot_perp_paper falls back to sum of gate_hourly_buckets passed=5, and window_hours reflects actual span (72h)
    g_itd = build_gates_diagnostics_payload(tmp_path, window="itd")
    assert g_itd["window_hours"] == pytest.approx(72.0, abs=0.5)
    assert g_itd["by_strategy"]["spot_perp_paper"]["passed"] == 5
    assert g_itd["by_strategy"]["spot_perp_paper"]["pass_rate_pct"] == pytest.approx(33.33, abs=0.05)


# ---------------------------------------------------------------------------
# H9, H10 & M5: Autopilot Attribution Windowing, Intraday NAV Move, Idle Cash Sum
# ---------------------------------------------------------------------------


def test_h9_h10_m5_autopilot_attribution_windowing_intraday_nav_move_and_idle_cash_sum(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    deploy_ms = now_ms - 2 * 3_600_000  # 2h ago
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_ap", now_ms=deploy_ms)

    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 102_000.0,
            "net_equity_usd": 101_800.0,
            "last_tick_ms": now_ms,
            "rebalance_reasons": {"weight_drift": 99, "cap_breach": 15},
            "sleeve_allocations_usd": {"spot_perp_paper": 80_000.0, "crisis_cta": 20_000.0},
            "cta_state": {"weights": {"BTC": 0.0}},
            "sleeves": [
                {"name": "spot_perp_paper", "actual_weight_pct": 80.0, "allocation_usd": 80_000.0},
                {"name": "crisis_cta", "actual_weight_pct": 20.0, "allocation_usd": 20_000.0},
            ],
        },
    )
    # spot_perp_paper lacks top-level margin_locked_usd, only has positions with spot_notional + perp_margin
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {"BTC": {"spot_notional_usd": 50_000.0, "perp_margin_usd": 20_000.0}},
        },
    )
    # Day-1 intraday ticks (only 2 ticks 1h apart -> must yield 1.5% NAV move without requiring 3 calendar days!)
    _write_parquet(
        tmp_path / "hl_spot_perp_paper" / "ticks.parquet",
        [
            {"tick_ms": now_ms - 3_600_000, "equity_usd": 100_000.0},
            {"tick_ms": now_ms, "equity_usd": 101_500.0},
        ],
    )
    _write_parquet(
        tmp_path / "hl_autopilot" / "ticks.parquet",
        [
            {"tick_ms": now_ms - 10 * 3_600_000, "net_equity_usd": 100_000.0, "gross_equity_usd": 100_000.0},
            {"tick_ms": deploy_ms - 60_000, "net_equity_usd": 101_000.0, "gross_equity_usd": 101_100.0},
            {"tick_ms": now_ms, "net_equity_usd": 101_800.0, "gross_equity_usd": 102_000.0},
        ],
    )
    # One rebalance 5h ago (before deploy_ms, within 24h) + one rebalance 1h ago (after deploy_ms)
    _write_parquet(
        tmp_path / "hl_autopilot" / "rebalances.parquet",
        [
            {
                "ts_ms": now_ms - 5 * 3_600_000,
                "reason": "cap_breach",
                "turnover_usd": 25_000.0,
                "cost_usd": 12.5,
                "optimizer_target_jump_pct": 18.0,
                "gross_equity_usd": 101_000.0,
            },
            {
                "ts_ms": now_ms - 3_600_000,
                "reason": "weight_drift",
                "turnover_usd": 10_000.0,
                "cost_usd": 5.0,
                "optimizer_target_jump_pct": 4.0,
                "gross_equity_usd": 101_500.0,
            },
        ],
    )

    attr = build_autopilot_attribution_payload(tmp_path, window="since_deploy")
    # H9: ITD ap["rebalance_reasons"] (99 / 15) must NOT pollute windowed rebalance_reasons!
    assert attr["rebalance_reasons"] == {"weight_drift": 1}
    # H9: target_jump_turnover_24h_pct computed BEFORE cutoff_ms filter -> sees both 18.0 + 4.0 = 22.0
    assert attr["target_jump_turnover_24h_pct"] == pytest.approx(22.0, abs=0.01)
    # H9: windowed fields present alongside ITD totals
    assert attr["window_pnl_usd"] == pytest.approx(800.0, abs=0.01)
    assert attr["window_turnover_usd"] == pytest.approx(10_000.0, abs=0.01)
    assert attr["window_rebalance_cost_usd"] == pytest.approx(5.0, abs=0.01)
    assert attr["master_net_pnl_itd_usd"] == pytest.approx(1_800.0, abs=0.01)
    # M5: Day-1 intraday NAV move works with 2 ticks
    assert attr["max_sleeve_nav_move_24h_pct"] == pytest.approx(1.5, abs=0.01)
    # H10: sum(by_sleeve_usd) == total_idle_cash_usd (30% of 80k = 24k + 100% of 20k = 20k -> 44k)
    idle_doc = attr["lookthrough_idle_cash"]
    assert idle_doc["by_sleeve_usd"]["spot_perp_paper"] == pytest.approx(24_000.0, abs=0.01)
    assert idle_doc["by_sleeve_usd"]["crisis_cta"] == pytest.approx(20_000.0, abs=0.01)
    assert sum(idle_doc["by_sleeve_usd"].values()) == pytest.approx(idle_doc["total_idle_cash_usd"], abs=0.01)
    assert idle_doc["total_idle_cash_usd"] == pytest.approx(44_000.0, abs=0.01)


# ---------------------------------------------------------------------------
# H11, H12, M1, M2, M5, M6, L2: Doctor, MM, Reconciliation, Standards
# ---------------------------------------------------------------------------


def test_m6_h11_doctor_artifact_keys_and_cron_expr_priority() -> None:
    for job_name in ("xs_meta_combiner", "carry_risk_monitor"):
        assert _JOB_ARTIFACT_KEY[job_name] == job_name
        res = compute_job_phase_sla(
            {
                "name": job_name,
                "enabled": True,
                "state": "ok",
                "cron_expr": "12,42 * * * *",
                "last_started_at_utc": "2026-12-08T10:12:15Z",
            },
            freshness={job_name: {"is_stale": True}},
        )
        assert res["domain_sla_status"] == "violated"

    # Cron priority: autopilot_allocator overridden to hourly "40 * * * *" (spec default is 4h "40 */4 * * *")
    res_hourly = compute_job_phase_sla(
        {
            "name": "autopilot_allocator",
            "enabled": True,
            "state": "ok",
            "cron_expr": "40 * * * *",
            "last_started_at_utc": "2026-12-08T13:40:10Z",  # odd hour 13 -> would be 3610s lag under 4h spec!
        },
        now_utc=datetime(2026, 12, 8, 13, 45, tzinfo=timezone.utc),
    )
    assert res_hourly["phase_lag_sec"] == pytest.approx(10.0, abs=0.1)
    assert res_hourly["domain_sla_status"] == "ok"

    # Supports ranges + steps + lists: "5-35/15 2-6/2,13 * * *" -> minutes (5, 20, 35), hours (2, 4, 6, 13)
    res_complex = compute_job_phase_sla(
        {
            "name": "custom_job",
            "enabled": True,
            "state": "ok",
            "cron_expr": "5-35/15 2-6/2,13 * * *",
            "last_started_at_utc": "2026-12-08T13:20:05Z",
        },
        now_utc=datetime(2026, 12, 8, 13, 25, tzinfo=timezone.utc),
    )
    assert res_complex["phase_lag_sec"] == pytest.approx(5.0, abs=0.1)
    assert res_complex["domain_sla_status"] == "ok"


def test_h11_inv06_bounded_windows_and_no_truncation(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    old_ms = now_ms - 48 * 3_600_000
    # 5 sleeves each with 6 premature trades 48h ago (outside 24h window!)
    sleeves = [
        ("spot_perp_paper", "hl_spot_perp_paper"),
        ("cross_dex_paper", "hl_cross_dex_paper"),
        ("cex_dex_paper", "hl_cex_dex_paper"),
        ("hip3_paper", "hl_hip3_paper"),
        ("boros_paper", "hl_boros_paper"),
    ]
    for _sid, folder in sleeves:
        _write_parquet(
            tmp_path / folder / "trades.parquet",
            [
                {
                    "action": "CLOSE",
                    "ts_ms": old_ms - i * 60_000,
                    "symbol": f"C{i}",
                    "notional_usd": 5000.0,
                    "hours_held": 0.2,
                    "round_trip_cost_usd": 8.0,
                    "funding_pnl_usd": -2.0,
                    "final_net_pnl_usd": -10.0,
                    "exit_reason": "below_exit_threshold",
                }
                for i in range(6)
            ],
        )

    # On 24h window with 0 active trades: downgraded WARN legacy_itd_fallback_only (preserves Wave-4 contract)
    invs_24h, _, _ = evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv06_24h = next(x for x in invs_24h if x["id"] == "INV-06")
    assert inv06_24h["status"] == "WARN"
    assert inv06_24h["evidence"]["legacy_itd_fallback_only"] is True

    # On 24h window when a sleeve HAS >=5 healthy 24h trades (cost/alpha=0.15x), ITD pnl_bridge must NOT override it!
    healthy_24h_root = tmp_path / "healthy_24h"
    _write_parquet(
        healthy_24h_root / "hl_xs_clv_pressure_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 3_600_000,
                "symbol": f"H{i}",
                "notional_usd": 5000.0,
                "hours_held": 12.0,
                "round_trip_cost_usd": 0.6,
                "basis_pnl_usd": 4.0,
                "funding_pnl_usd": 0.0,
                "final_net_pnl_usd": 3.4,
                "exit_reason": "signal_flip",
            }
            for i in range(6)
        ],
    )
    poisoned_itd_analytics = {
        "leaderboard": [
            {
                "id": "xs_clv_pressure_paper",
                "strategy_id": "xs_clv_pressure_paper",
                "pnl_bridge": {
                    "cost_to_gross_alpha_ratio": None,
                    "total_execution_costs_usd": -40.0,
                    "gross_funding_usd": 0.0,
                    "gross_basis_or_pair_mtm_usd": -200.0,
                },
            }
        ]
    }
    invs_healthy_24h, _, _ = evaluate_system_invariants(
        healthy_24h_root, window="24h", analytics=poisoned_itd_analytics, now_ms=now_ms
    )
    inv06_healthy_24h = next(x for x in invs_healthy_24h if x["id"] == "INV-06")
    assert inv06_healthy_24h["status"] == "PASS"

    # On ITD window: all 5 sleeves breach -> ALL 5 listed in message (no silent [:4] truncation!)
    invs_itd, _, _ = evaluate_system_invariants(tmp_path, window="itd", now_ms=now_ms)
    inv06_itd = next(x for x in invs_itd if x["id"] == "INV-06")
    assert inv06_itd["status"] == "FAIL"
    for sid, _ in sleeves:
        assert sid in inv06_itd["message"]


def test_h11_deploy_epoch_comparison_sha_priority(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    h_ms = 3_600_000
    ensure_deploy_epoch_file(tmp_path, build_sha="worker_sha_999", now_ms=t0)
    _write_parquet(
        tmp_path / "hl_stat_arb_paper" / "ticks.parquet",
        [
            {"ts_ms": t0, "equity_usd": 25_000.0, "build_sha": "worker_sha_999", "config_hash": "cfg1"},
            {"ts_ms": t0 + 3 * h_ms, "equity_usd": 25_200.0, "build_sha": "worker_sha_999", "config_hash": "cfg1"},
        ],
    )
    comp = compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0, build_sha="api_sha_old")
    assert comp["current_build_sha"] == "worker_sha_999"
    assert comp["api_build_sha"] == "api_sha_old"
    assert comp["sleeves"]["stat_arb_paper"]["current_epoch"] is not None
    assert comp["sleeves"]["stat_arb_paper"]["current_epoch"]["net_pnl_usd"] == pytest.approx(200.0)


def test_h12_metrics_bundle_hyperevm_chain_latency_and_funding_micro(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_liq_funding_alpha" / "snapshot.json",
        {
            "funding_micro": [
                {"coin": "BTC", "avg_pre_5m_bps": -1.5, "net_capture_1m_bps": 4.0, "net_capture_5m_bps": 7.5},
                {"coin": "ETH", "avg_pre_5m_bps": -0.5, "net_capture_1m_bps": 2.0, "net_capture_5m_bps": 4.5},
            ]
        },
    )
    bundle = build_metrics_diagnostics_bundle(
        tmp_path,
        overview={"hyperevm": {"chain": {"rpc_latency_ms": 142.3}}},
    )
    assert bundle["hyperevm_rpc_latency_p95_ms"] == pytest.approx(142.3)
    assert bundle["micro_alpha_metrics"]["avg_pre_slip_bps"] == pytest.approx(-1.0)
    assert bundle["micro_alpha_metrics"]["avg_net_capture_1m_bps"] == pytest.approx(3.0)
    assert bundle["micro_alpha_metrics"]["avg_net_capture_5m_bps"] == pytest.approx(6.0)


def test_m1_l2_canonical_map_and_resolve_deploy_epoch_validation(tmp_path: Path) -> None:
    for raw, expected in (
        ("xsec_alpha", "xsec_alpha_paper"),
        ("xs_funding_shock", "xs_funding_shock_paper"),
        ("xs_session_vol", "xs_session_vol_paper"),
        ("xs_clv_pressure", "xs_clv_pressure_paper"),
        ("xs_funding_vr", "xs_funding_vr_paper"),
        ("autopilot_allocator", "autopilot"),
        ("stat_arb_exit_monitor", "stat_arb_paper"),
        ("xs_meta_combiner", "xs_meta_combiner"),
    ):
        assert raw in CANONICAL_STRATEGY_MAP
        assert canonical_strategy_id(raw) == expected

    t1 = 1_796_000_000_000
    t2 = t1 + 86_400_000
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_v1", now_ms=t1)
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_v2", now_ms=t2)

    # Known historical epoch resolves with epoch_found=True
    ep_ok = resolve_deploy_epoch(tmp_path, epoch_id="sha_v1")
    assert ep_ok["epoch_found"] is True
    assert ep_ok["epoch_id"] == "sha_v1"

    # Unknown valid-format epoch_id is NEVER echoed; returns canonical current epoch with epoch_found=False
    ep_unknown = resolve_deploy_epoch(tmp_path, epoch_id="nonexistent_epoch_123")
    assert ep_unknown["epoch_found"] is False
    assert ep_unknown["epoch_id"] == "sha_v2"

    # Malicious / invalid regex string is NEVER echoed
    ep_bad = resolve_deploy_epoch(tmp_path, epoch_id="<script>alert(1)</script>")
    assert ep_bad["epoch_found"] is False
    assert ep_bad["epoch_id"] == "sha_v2"
    assert "<script>" not in ep_bad["epoch_id"]


def test_m2_mm_diagnostics_retired_exclusion_negative_ic_and_live_spreads(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": 1_796_500_000_000,
            "tkan_weights_loaded": True,
            "active_universe": ["ETH", "SOL"],
            "summaries": {
                "ETH": {
                    "coin": "ETH",
                    "paused": True,
                    "halt_reason": "uncalibrated_kappa_fit:ETH",
                    "tkan_tilt_bps": 0.0,
                    "tkan_alpha_ic": -0.1024,
                    "median_book_spread_bps": 6.4,
                    "avg_half_spread_bps": 4.2,
                    "inventory_usd": 0.0,
                },
                "SOL": {
                    "coin": "SOL",
                    "paused": True,
                    "pause_reason": "uncalibrated_kappa_fit:SOL",
                    "tkan_tilt_bps": 2.0,
                    "tkan_alpha_ic": -0.1024,
                    "median_book_spread_bps": 8.0,
                    "avg_half_spread_bps": 5.1,
                    "inventory_usd": 0.0,
                },
                "RETIRED_COIN": {
                    "coin": "RETIRED_COIN",
                    "paused": False,
                    "tkan_tilt_bps": 9.5,
                    "tkan_alpha_ic": 0.45,
                    "lead_active": True,
                    "tkan_warmup_pct": 100.0,
                    "inventory_usd": 0.0,
                },
            },
        },
    )
    # Stale calibration values differ from live csum values
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "coins": {
                "ETH": {"median_book_spread_bps": 1.0, "avg_half_spread_bps": 0.5, "calibration_ok": True},
                "SOL": {"median_book_spread_bps": 1.0, "avg_half_spread_bps": 0.5, "calibration_ok": True},
            }
        },
    )

    # 1) build_mm_feature_health excludes RETIRED_COIN from lead_lag_active & tkan_nonzero, normalizes pause_reason prefix
    fh = build_mm_feature_health(json.loads((tmp_path / "hl_mm_paper_queue" / "summary.json").read_text()))
    assert fh["lead_lag_active_coins_count"] == 0
    assert fh["calibrated_but_halted"] == []  # uncalibrated_kappa_fit:* prefix excluded!

    # 2) build_mm_diagnostics_payload
    mm_d = build_mm_diagnostics_payload(tmp_path)
    th = mm_d["tkan_health"]
    # rolling_ic_1s must be None (NOT copied from 5s/tkan_alpha_ic!)
    assert th["rolling_ic_1s"] is None
    assert th["rolling_ic_5s"] == pytest.approx(-0.1024, abs=1e-4)
    # 0.0 tilt on ETH is included alongside 2.0 on SOL -> std([0.0, 2.0]) = 1.0!
    assert th["tilt_std_bps"] == pytest.approx(1.0, abs=1e-4)
    # pause_reasons_breakdown normalized by prefix before ":"
    assert mm_d["pause_reasons_breakdown"] == {"uncalibrated_kappa_fit": 2}
    assert mm_d["dominant_pause_reason"] == "uncalibrated_kappa_fit"
    # universe_selector_audit uses LIVE csum spreads instead of stale calibration
    by_coin = {r["coin"]: r for r in mm_d["universe_selector_audit"]}
    assert by_coin["ETH"]["median_book_spread_bps"] == pytest.approx(6.4)
    assert by_coin["ETH"]["avg_half_spread_bps"] == pytest.approx(4.2)

    # 3) ML_ALPHA_DORMANT fires WARN on negative IC (-0.1024 <= 0.0)
    doc = build_doctor_diagnostics_payload(tmp_path, window="24h")
    checks = {c["check_id"]: c for c in doc["checks"]}
    assert checks["ML_ALPHA_DORMANT"]["status"] == "WARN"
    assert checks["ML_ALPHA_DORMANT"]["metric_value"] == pytest.approx(-0.1024, abs=1e-4)


def test_m5_inv02_and_allocator_churn_since_deploy_and_overlay_cost(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)  # the Doctor trusts only current states
    deploy_ms = now_ms - 2 * 3_600_000
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_m5", now_ms=deploy_ms)

    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "last_tick_ms": now_ms,
            "sleeves": [{"name": "spot_perp_paper", "actual_weight_pct": 100.0, "allocation_usd": 100_000.0}],
        },
    )
    # Pre-deploy huge rebalance (6h ago) + post-deploy 1 small rebalance (1h ago)
    _write_parquet(
        tmp_path / "hl_autopilot" / "rebalances.parquet",
        [
            {
                "ts_ms": now_ms - 6 * 3_600_000,
                "reason": "weight_drift",
                "turnover_usd": 80_000.0,
                "cost_usd": 100.0,
                "optimizer_target_jump_pct": 45.0,
                "gross_equity_usd": 100_000.0,
            },
            {
                "ts_ms": now_ms - 3_600_000,
                "reason": "weight_drift",
                "turnover_usd": 5_000.0,
                "cost_usd": 2.5,
                "optimizer_target_jump_pct": 3.0,
                "gross_equity_usd": 100_000.0,
            },
        ],
    )
    # Post-deploy tick carries overlay_rebal_cost_usd = $18.0
    _write_parquet(
        tmp_path / "hl_autopilot" / "ticks.parquet",
        [
            {"tick_ms": now_ms - 3_600_000, "net_equity_usd": 100_000.0, "rebalanced": True, "rebalance_cost_usd": 2.5, "overlay_rebal_cost_usd": 0.0},
            {"tick_ms": now_ms, "net_equity_usd": 99_982.0, "rebalanced": False, "rebalance_cost_usd": 18.0, "overlay_rebal_cost_usd": 18.0},
        ],
    )

    doc = build_doctor_diagnostics_payload(tmp_path, window="since_deploy")
    checks = {c["check_id"]: c for c in doc["checks"]}
    invs = {i["id"]: i for i in doc["invariants"]}
    # Pre-deploy 45% jump / $80k turnover excluded on since_deploy!
    assert checks["ALLOCATOR_TARGET_CHURN"]["status"] == "OK"
    assert checks["ALLOCATOR_TARGET_CHURN"]["metric_value"] == pytest.approx(3.0)
    assert invs["INV-02"]["status"] == "PASS"
    assert invs["INV-02"]["metric_value"] == pytest.approx(5_000.0)
    assert invs["INV-02"]["evidence"]["overlay_rebal_cost_24h_usd"] == pytest.approx(18.0)
    assert invs["INV-02"]["evidence"]["rebalance_cost_24h_usd"] == pytest.approx(20.5)
    assert invs["INV-02"]["evidence"]["window_pnl_24h_usd"] == pytest.approx(-18.0)


def test_m5_l2_non_carry_open_trades_and_limit_zero(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": t0 + 3_600_000,
            "positions": {
                "ETH": {"coin": "ETH", "side": "long", "notional_usd": 10_000.0, "opened_ms": t0, "cum_price_pnl_usd": 50.0, "net_pnl_usd": 45.0},
                "SOL": {"coin": "SOL", "side": "short", "notional_usd": 10_000.0, "opened_ms": t0, "cum_price_pnl_usd": 30.0, "net_pnl_usd": 25.0},
            },
        },
    )
    # limit=0 clamps to 1 (NOT 100!)
    res_lim0 = build_trades_payload(tmp_path, strategy="xsec_alpha_paper", status="open", limit=0)
    assert res_lim0["count"] == 1
    tr = res_lim0["trades"][0]
    assert tr["capital_efficiency"] is None
    assert tr["live_health"]["nearest_exit_rule"] is None
    assert tr["live_health"]["distance_to_exit_trigger_apr"] is None


def test_l2_inv08_leg_signs_unified_checks_and_paper_only_alo_drift(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)  # the Doctor trusts only current states
    deploy_ms = now_ms - 3_600_000
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_l2", now_ms=deploy_ms)

    # 1) INV-08 leg signs: two opposite stat_arb pairs whose unhedged legs cancel out when sign_a is respected
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 20_000.0,
            "last_tick_ms": now_ms,
            "positions": {
                "A/B": {"sign_a": 1.0, "notional_a_usd": 6_000.0, "notional_b_usd": 4_000.0},   # +2000
                "C/D": {"sign_a": -1.0, "notional_a_usd": 6_000.0, "notional_b_usd": 4_000.0},  # -2000 -> net 0!
            },
        },
    )
    # 2) Unified CARRY_NEGATIVE_EXCESS_ROE includes boros_paper and -0.5% tolerance matching INV-04
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {"starting_capital_usd": 100_000.0, "gross_equity_usd": 100_000.0, "risk_telemetry": {"tier0_lending_apr_pct": 5.0}},
    )
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 20_000.0,
            "last_tick_ms": now_ms,
            "positions": {
                "m1": {
                    "symbol": "ETH-YU",
                    "notional_usd": 5_000.0,
                    "collateral_posted_usd": 5_000.0,
                    "live_spread_apr_pct": 2.0,  # 2.0% ROE vs 5.0% Tier-0 -> -3.0% < -0.5%
                }
            },
        },
    )
    # 3) No hl_testnet_risk/latest.json -> paper-only mode -> ALO_ASYMMETRIC_LEG_DRIFT metric_value is None
    doc = build_doctor_diagnostics_payload(tmp_path, window="since_deploy")
    checks = {c["check_id"]: c for c in doc["checks"]}
    invs = {i["id"]: i for i in doc["invariants"]}

    assert invs["INV-08"]["status"] == "PASS"
    assert checks["CARRY_NEGATIVE_EXCESS_ROE"]["status"] == "WARN"
    assert "boros_paper" in checks["CARRY_NEGATIVE_EXCESS_ROE"]["affected_strategies"]
    assert checks["CARRY_NEGATIVE_EXCESS_ROE"]["threshold"] == -0.5
    assert invs["INV-04"]["status"] == "FAIL"
    assert checks["EVENT_CRON_PHASE_ERROR"]["threshold"] == "[-300, -5]"
    assert checks["ALO_ASYMMETRIC_LEG_DRIFT"]["status"] == "OK"
    assert checks["ALO_ASYMMETRIC_LEG_DRIFT"]["metric_value"] is None
    assert "paper-only" in checks["ALO_ASYMMETRIC_LEG_DRIFT"]["summary"].lower()
    assert math.isfinite(invs["INV-04"]["metric_value"])


def test_risk_stress_includes_pt_loop_depeg_scenarios(tmp_path: Path) -> None:
    from hl_quant.diagnostics.telemetry.risk_stress import build_risk_stress_payload

    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "sleeve_allocations_usd": {"hyperevm_yield_stack": 100_000.0, "tier0_lending_reserve": 150_000.0},
            "yield_stack_held_mix": {"axis": 0.5, "liminal": 0.5},
            "yield_stack_held_lots": {
                "axis": {"instrument": "Pendle PT-sUSDx Loop 2x (Ethereum)"},
                "liminal": {"instrument": "Liminal Basis (LIMUSD, Unlevered)"},
            },
        },
    )
    payload = build_risk_stress_payload(tmp_path)
    by_id = {s["scenario"]: s for s in payload["scenarios"]}
    assert "pt_loop_depeg_neg5" in by_id and "pt_loop_depeg_neg10" in by_id
    neg5 = by_id["pt_loop_depeg_neg5"]
    assert neg5["loop_equity_usd"] == pytest.approx(50_000.0)
    assert neg5["loop_collateral_usd"] == pytest.approx(100_000.0)
    assert neg5["portfolio_pnl_usd"] == pytest.approx(-5_000.0)
    assert neg5["largest_issuer"] == "axis"


def test_stack_depeg_still_counts_unlevered_pt() -> None:
    from hl_quant.portfolio.yield_stack_mix import loop_depeg_scenarios, stack_depeg_scenarios

    mix = {"axis": 0.6, "liminal": 0.4, "tori": 0.0}
    lots = {"axis": {"instrument": "Pendle PT-sUSDx (Ethereum)"}, "liminal": {"instrument": "Liminal Basis (LIMUSD, Unlevered)"}}
    assert loop_depeg_scenarios(mix, lots, 100_000.0) == []
    neg5, neg10 = stack_depeg_scenarios(mix, lots, 100_000.0)
    assert (neg5["scenario"], neg10["scenario"]) == ("yield_stack_depeg_neg5", "yield_stack_depeg_neg10")
    assert (neg5["portfolio_pnl_usd"], neg10["portfolio_pnl_usd"]) == (-5_000.0, -10_000.0)
    assert (neg10["largest_issuer"], neg10["largest_issuer_pnl_usd"]) == ("axis", -6_000.0)
    # A loop takes the drop on its whole collateral.
    lots["axis"]["instrument"] = "Pendle PT-sUSDx Loop 2x (Ethereum)"
    assert stack_depeg_scenarios(mix, lots, 100_000.0)[0]["portfolio_pnl_usd"] == -8_000.0
    assert stack_depeg_scenarios(mix, lots, 0.0) == [] and stack_depeg_scenarios({}, lots, 100_000.0) == []
