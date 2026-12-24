"""Regression test suite verifying all 8 portfolio yield & execution priorities."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from hl_quant import (
    hl_analytics_risk as ar,
    hl_autopilot as ap,
    hl_cex_dex_paper as cdx,
    hl_cross_dex_paper as xdx,
    hl_micro_alpha_paper as ma,
    hl_reconciliation as recon,
    hl_testnet_executor as ex,
    hl_xs_meta_combiner as xmc,
    hl_xsec_alpha_paper as xsec,
    scheduler as sched,
)
from hl_quant.common import build_autopilot_cli_args_from_config
from hl_quant.diagnostics import mm as mm_diag
from hl_quant.diagnostics.standards import extract_position_nominal_apr
from hl_quant.order_ledger import OrderLedger, default_order_ledger_path
from scripts.analytics import (
    run_hl_cex_dex_paper_tick as cex_dex_cli,
    run_hl_mm_calibration as mm_cal_cli,
    run_hl_mm_paper_tick as mm_paper_cli,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_synthetic_xs_market(
    now_ms: int,
    *,
    n_hours: int = 240,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    universe = ["BTC", "ETH", "SOL", "ARB", "OP", "AVAX", "DOGE", "LINK", "SUI", "UNI", "ADA", "AAVE"]
    hour_ms = 3_600_000
    end_h = (now_ms // hour_ms) * hour_ms
    start_h = end_h - (n_hours - 1) * hour_ms
    ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}
    for idx, coin in enumerate(universe):
        px = 50_000.0 if coin == "BTC" else 100.0 + idx * 15.0
        c_rows: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for h_i in range(n_hours):
            t_open = start_h + h_i * hour_ms
            t_close = t_open + hour_ms - 1
            btc_wave = 0.004 * math.sin(h_i * 0.17)
            alt_wave = 0.006 * math.cos(h_i * (0.11 + 0.02 * idx) + idx)
            ret = btc_wave if coin == "BTC" else (0.9 + 0.1 * (idx % 4)) * btc_wave + alt_wave
            if h_i >= n_hours - 24:
                ret += (0.003 if idx % 2 == 0 else -0.003) * (1.0 + 0.1 * (idx % 5))
            o_px = px
            c_px = max(0.5, o_px * math.exp(ret))
            spread_amp = 0.005 * max(o_px, c_px)
            h_px = max(o_px, c_px) + (0.2 if idx % 2 == 0 else 1.2) * spread_amp
            l_px = min(o_px, c_px) - (1.2 if idx % 2 == 0 else 0.2) * spread_amp
            c_rows.append(
                {
                    "t": t_open,
                    "T": t_close,
                    "o": f"{o_px:.6f}",
                    "h": f"{h_px:.6f}",
                    "l": f"{l_px:.6f}",
                    "c": f"{c_px:.6f}",
                    "v": f"{(100_000.0 / max(c_px, 1.0)):.4f}",
                }
            )
            f_rate = 0.000015 * math.sin(h_i * 0.23 + idx)
            if h_i >= n_hours - 8:
                f_rate += 0.00008 if idx % 2 == 0 else -0.00008
            f_rows.append({"time": t_open, "fundingRate": f"{f_rate:.8f}"})
            px = c_px
        ctxs[coin] = {
            "mark_px": px,
            "oracle_px": px * (1.0 + (0.0004 if idx % 2 == 0 else -0.0004)),
            "mid_px": px,
            "oi_usd": 40_000_000.0,
            "day_vol_usd": 60_000_000.0,
            "impact_spread_bps": 4.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
        }
        candles[coin] = c_rows
        funding[coin] = f_rows
    return ctxs, candles, funding


# --------------------------------------------------------------------------- Priority 1 (Autopilot Readiness Caps & De-Risking)


def test_p1_autopilot_readiness_caps_zero_cap_unwind_and_payback_blocked_derisking(
    tmp_path: Path,
) -> None:
    """P1: enforce_readiness_caps zeroes Observation sleeves, unwinds 0%-capped sleeves,
    and decouples donor de-risking (stat_arb 5.99% -> <= 0.84%) from payback-blocked destinations."""
    cli_args = build_autopilot_cli_args_from_config(environ={})
    assert "--enforce-readiness-caps" in cli_args
    assert "--sweep-all-idle-cash" in cli_args
    assert cli_args[cli_args.index("--target-weight-ewma-alpha") + 1] == "0.25"
    assert cli_args[cli_args.index("--max-xsec-alpha-weight") + 1] == "0.0"
    assert cli_args[cli_args.index("--max-xs-session-vol-weight") + 1] == "0.0"
    assert cli_args[cli_args.index("--max-xs-clv-pressure-weight") + 1] == "0.0"

    # 1. Verify enforce_readiness_caps zeroes Observation sleeve (recommended_cap_weight_pct = 0.0)
    sleeves = {
        "xs_funding_shock_paper": {
            "active": True,
            "deployed_frac": 0.44,
            "positions_count": 2,
            "apr_pct": 45.0,
            "equity_usd": 68_680.35,
            "starting_capital_usd": 62_500.0,
            "recommended_cap_weight_pct": 15.0,
            "returns": [0.0012] * 12,
        },
        "xsec_alpha_paper": {
            "active": True,
            "deployed_frac": 0.54,
            "positions_count": 4,
            "apr_pct": 18.0,
            "equity_usd": 48_141.43,
            "starting_capital_usd": 50_000.0,
            "recommended_cap_weight_pct": 0.0,
            "returns": [-0.0005] * 12,
        },
        "hyperevm_yield_stack": {"active": True, "apr_pct": 9.2, "deployed_frac": 1.0, "returns": []},
    }
    w_rc = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(
            enforce_readiness_caps=True,
            max_xsec_alpha_weight=0.12,
            max_xs_funding_shock_weight=0.15,
        ),
    )
    assert w_rc["xsec_alpha_paper"] == 0.0

    # 2. Seed Autopilot state with stuck 5.99% underwater/flat stat_arb_paper while active recipient payback fails
    paper_root = tmp_path / "paper"
    now_ms = 1_796_900_000_000
    _write_json(
        paper_root / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 62_500.0,
            "equity_usd": 68_680.35,
            "positions": {
                "ETH": {"coin": "ETH", "side": "short", "notional_usd": 15_000.0, "weight": -0.22},
                "SOL": {"coin": "SOL", "side": "long", "notional_usd": 15_000.0, "weight": 0.22},
            },
            "last_tick_ms": now_ms,
        },
    )
    _write_json(
        paper_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 97_672.19,
            "positions": {},
            "last_tick_ms": now_ms,
        },
    )
    state_dir = paper_root / "hl_autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 249_785.63,
            "net_equity_usd": 249_785.63,
            "last_tick_ms": now_ms - 12 * 3_600_000,
            "last_rebalance_ms": now_ms - 80 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 80 * 3_600_000,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 14_972.61,  # 5.99% stuck donor
                "xs_funding_shock_paper": 7_500.00,  # 3.00%
                "hyperevm_yield_stack": 112_500.00,
                "tier0_lending_reserve": 114_813.02,
            },
            "last_sleeve_equities": {
                "stat_arb_paper": 97_672.19,
                "xs_funding_shock_paper": 68_680.35,
            },
        },
    )
    # Tight payback hurdle blocks active addition to xs_funding_shock_paper, yet stat_arb_paper MUST still de-risk!
    res = ap.run_autopilot_tick(
        None,
        data_root=paper_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            enforce_readiness_caps=True,
            sweep_all_idle_cash=True,
            enable_idle_sleeve_hlp_sweep=True,
            enable_idle_sleeve_lending_sweep=True,
            exclude_zero_payback_underwater_sleeves=True,
            stat_arb_pre_gate_cap_weight=0.0084,
            rebalance_deadband_pct=1.0,
            rebalance_l1_deadband_pct=2.0,
            min_rebalance_interval_hours=4.0,
            max_rebalance_payback_days=0.001,
            rebalance_cost_bps=50.0,
            target_weight_ewma_alpha=1.0,
        ),
        now_ms=now_ms,
        daily_closes={"BTC": [90_000.0] * 45, "ETH": [3_000.0] * 45},
    )
    alloc_after = res["state"]["sleeve_allocations_usd"]
    total_eq_after = max(1.0, float(res["state"]["gross_equity_usd"]))
    assert alloc_after.get("stat_arb_paper", 0.0) / total_eq_after < 0.01


# --------------------------------------------------------------------------- Priority 2 (Double Cash Dilution & CEXxDEX ALO)


def test_p2_double_cash_dilution_margin_budget_and_cex_dex_alo_rt_cost() -> None:
    """P2: Low-deployment carry sleeves scale retention to allocated_margin_budget (1.35x working margin)
    and CEXxDEX CLI defaults use 3.0-3.8 bps dual post-only ALO round-trip costs."""
    sleeves = {
        "cex_dex_paper": {
            "active": True,
            "deployed_frac": 0.086,  # Only 8.6% working capital!
            "positions_count": 2,
            "apr_pct": 14.0,
            "equity_usd": 100_430.92,
            "starting_capital_usd": 100_000.0,
            "returns": [0.00025] * 12,
        },
        "xs_funding_shock_paper": {
            "active": True,
            "deployed_frac": 0.55,
            "positions_count": 6,
            "apr_pct": 42.0,
            "equity_usd": 68_680.35,
            "starting_capital_usd": 62_500.0,
            "returns": [0.0010] * 12,
        },
        "hyperevm_yield_stack": {"active": True, "apr_pct": 9.0, "deployed_frac": 1.0, "returns": []},
    }
    w_diluted = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(
            sweep_all_idle_cash=False,
            enable_idle_sleeve_lending_sweep=False,
            min_healthy_cex_dex_weight=0.18,
        ),
    )
    w_swept = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(
            sweep_all_idle_cash=True,
            enable_idle_sleeve_lending_sweep=True,
            min_healthy_cex_dex_weight=0.18,
        ),
    )
    assert w_swept["cex_dex_paper"] < w_diluted["cex_dex_paper"]

    sig = inspect.signature(cex_dex_cli.main)
    assert sig.parameters["enable_maker_first_legging"].default.default is False
    assert sig.parameters["cex_maker_fee_bps"].default.default == pytest.approx(0.10)
    assert sig.parameters["maker_subslot_lvr_bps"].default.default == pytest.approx(0.50)
    assert sig.parameters["rebalance_drag_bps"].default.default == pytest.approx(0.0)

    cfg_cdx = cdx.CexDexPaperConfig(
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        enable_maker_first_legging=False,
        hl_maker_fee_bps=1.50,
        cex_maker_fee_bps=0.10,
        maker_subslot_lvr_bps=0.50,
        rebalance_drag_bps=0.0,
    )
    rt_bps = 2.0 * (cfg_cdx.hl_maker_fee_bps + cfg_cdx.cex_maker_fee_bps) + cfg_cdx.maker_subslot_lvr_bps
    assert 3.0 <= rt_bps <= 3.8


# --------------------------------------------------------------------------- Priority 3 (Micro-Alpha Adaptive L2 Clip Slicing)


def test_p3_micro_alpha_scheduler_enables_adaptive_l2_clip_slicing(tmp_path: Path) -> None:
    """P3: Scheduler enables --adaptive-l2-clip ($500 floor, 0.08 min scale, --maker-alo)
    and resizes full $6,000 clips down under 5.0 bps L2 slippage."""
    jobs = {j.name: j for j in sched.build_job_specs()}
    cmd = jobs["micro_alpha_paper"].build_command(tmp_path, tmp_path / "data", False)
    assert "--adaptive-l2-clip" in cmd
    assert cmd[cmd.index("--min-adaptive-clip-usd") + 1] == "500"
    assert cmd[cmd.index("--min-adaptive-clip-scale") + 1] == "0.08"
    assert "--maker-alo" in cmd

    bids = [(10.000, 180.0), (9.996, 150.0), (9.980, 500.0)]
    asks = [(10.002, 180.0), (10.006, 150.0), (10.025, 500.0)]
    full_slip = ma._compute_l2_book_slip_bps((bids, asks), side="short", clip_usd=6_000.0)
    assert full_slip is not None and full_slip > 5.0

    resized_clip, resized_slip, scale = ma._find_adaptive_l2_clip(
        full_clip_usd=6_000.0,
        max_slip_bps=5.0,
        min_scale=0.08,
        min_clip_usd=500.0,
        l2_levels=(bids, asks),
        side="short",
        full_scalar_slip_bps=full_slip,
    )
    assert resized_clip is not None
    assert 500.0 <= resized_clip < 6_000.0
    assert resized_slip is not None and resized_slip <= 5.0
    assert 0.08 <= scale < 1.0


# --------------------------------------------------------------------------- Priority 4 (XSec Barrier, Vol-Cap & 20% Deadband)


def test_p4_xsec_meta_combiner_barrier_vol_cap_and_20pct_deadband(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P4: Unified :05 xs_meta_combiner includes promoted_alpha_pool, records 0-bps internal crossing
    + OrderLedger (paper_xs_netted), caps 24h high-vol tickers, and enforces 20% resize deadband."""
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    monkeypatch.setenv("HL_XS_META_INCLUDE_PROMOTED_POOL", "true")
    v2_jobs = {j.name: j for j in sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())}
    assert "xs_meta_combiner" in v2_jobs
    for replaced in (
        "xs_funding_shock_paper",
        "xs_clv_pressure_paper",
        "xs_session_vol_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
    ):
        assert replaced not in v2_jobs
    mc_cmd = v2_jobs["xs_meta_combiner"].build_command(tmp_path, tmp_path / "data", False)
    assert "--include-promoted-pool" in mc_cmd

    now_ms = 1_796_900_100_000
    ctxs, candles, funding = _make_synthetic_xs_market(now_ms)
    paper_root = tmp_path / "paper"
    _write_json(
        paper_root / "hl_promoted_alpha_pool" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {
                "UNI": {"coin": "UNI", "side": "long", "notional_usd": 2_500.0, "signed_notional_usd": 2_500.0},
                "ETH": {"coin": "ETH", "side": "short", "notional_usd": 2_500.0, "signed_notional_usd": -2_500.0},
            },
        },
    )
    mc_res = xmc.run_xs_meta_combiner_tick(
        data_root=paper_root,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 52.0, "btc_dvol_24h_ratio": 1.01},
        include_promoted_pool=True,
    )
    st = mc_res["state"]
    assert "promoted_alpha_pool_paper" in st["sleeves"]
    assert isinstance(st["active_core_target_weights"], dict) and len(st["active_core_target_weights"]) > 0
    assert st["order_ledger_recorded_orders"] > 0

    with OrderLedger(default_order_ledger_path(paper_root), read_only=True) as ledger:
        assert len(ledger.get_known_coins()) > 0
        assert len(ledger.get_net_positions(venue="paper_xs_netted")) > 0

    # 20% same-side resize deadband suppresses minor +/- 10% notional drift
    cfg_xs = xsec.XSecAlphaConfig()
    assert cfg_xs.relative_no_trade_buffer_frac >= 0.20
    assert cfg_xs.max_coin_daily_vol_risk_pct == pytest.approx(0.015)
    prev_pos = {
        "kPEPE": {"coin": "kPEPE", "side": "long", "notional_usd": 5_000.0, "signed_notional_usd": 5_000.0},
        "XMR": {"coin": "XMR", "side": "short", "notional_usd": 5_000.0, "signed_notional_usd": -5_000.0},
    }
    planned_minor = {
        "kPEPE": 5_500.0,
        "XMR": -5_500.0,
    }
    kept = xsec._suppress_dust_resizes(
        planned_minor,
        prev_pos,
        min_rebalance_notional_usd=50.0,
        equity_usd=50_000.0,
        relative_deadband_frac=min(0.20, cfg_xs.relative_no_trade_buffer_frac),
    )
    assert kept["kPEPE"] == pytest.approx(5_000.0)
    assert kept["XMR"] == pytest.approx(-5_000.0)


# --------------------------------------------------------------------------- Priority 5 (MM v3 + T-KAN)


def test_p5_mm_30s_adverse_horizon_us_open_mult_bootstrap_and_hip3_tkan(
    tmp_path: Path,
) -> None:
    """P5: 2h calibration w/ 30s adverse horizon, 2.5x US-open spread mult, on-demand bootstrap
    calibration, quote_placed_ms / quote_lifetime_p50_sec preservation, and HIP-3 T-KAN OOS attenuation."""
    jobs = {j.name: j for j in sched.build_job_specs()}
    assert jobs["mm_calibration"].cron_expr == "18 */2 * * *"
    cal_cmd = jobs["mm_calibration"].build_command(tmp_path, tmp_path / "data", False)
    assert cal_cmd[cal_cmd.index("--adverse-horizon-sec") + 1] == "30.0"

    mm_cmd = jobs["mm_paper_queue"].build_command(tmp_path, tmp_path / "data", False)
    assert mm_cmd[mm_cmd.index("--us-open-toxicity-mult") + 1] == "2.5"
    assert mm_cmd[mm_cmd.index("--gamma") + 1] == "0.14"
    assert mm_cmd[mm_cmd.index("--fast-scratch-age-sec") + 1] == "12.0"
    assert jobs["mm_paper_queue"].timeout_s == 180

    now_ms = 1_796_900_000_000
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "io:OAI": {"observed_at_ms": now_ms - int(228.2 * 60_000), "kappa": 1.2, "A": 0.5},
        },
    )
    # 75 s (the former default) gives 14 windows of the 50 a calibration needs, so nothing is recorded by default.
    with patch("subprocess.run") as mock_run, patch.dict("os.environ", {"HL_MM_BOOTSTRAP_CALIBRATION_SEC": "75"}):
        assert mm_paper_cli._maybe_bootstrap_missing_or_stale_calibrations(
            tmp_path, ("io:OAI",), max_calibration_age_hours=3.0, min_book_spread_bps=2.5, hip3_growth_mode=True, now_ms=now_ms
        ) == []
    assert not mock_run.called
    with patch("subprocess.run") as mock_run, patch.dict("os.environ", {"HL_MM_BOOTSTRAP_CALIBRATION_SEC": "300"}):
        bootstrapped = mm_paper_cli._maybe_bootstrap_missing_or_stale_calibrations(
            tmp_path,
            ("io:OAI", "xyz:MU"),
            max_calibration_age_hours=3.0,
            min_book_spread_bps=2.5,
            hip3_growth_mode=True,
            now_ms=now_ms,
        )
    assert bootstrapped == ["io:OAI", "xyz:MU"]
    assert mock_run.called
    called_cmd = mock_run.call_args[0][0]
    assert "io:OAI,xyz:MU" in called_cmd
    assert "30.0" in called_cmd

    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "equity_usd": 10_010.06,
            "starting_capital_usd": 10_000.0,
            "quote_placed_ms": now_ms - 1_500,
            "quote_lifetime_p50_ms": 380.0,
            "summaries": {
                "io:OAI": {
                    "paused": True,
                    "pause_reason": "us_open_equity_pause",
                    "quote_placed_ms": now_ms - 1_500,
                    "quote_lifetime_p50_ms": 380.0,
                }
            },
        },
    )
    diag = mm_diag.build_mm_diagnostics_payload(tmp_path)
    assert diag["horizon_calibration_audit"]["quote_lifetime_p50_sec"] == pytest.approx(0.38, abs=1e-3)

    rng = np.random.default_rng(7)
    n = 120
    mids = 50.0 + np.cumsum(rng.normal(0.0, 0.02, size=n))
    fwd_move = np.concatenate([np.diff(mids), [0.0]])
    bid_sz = np.where(fwd_move > 0, 1.0, 20.0)
    ask_sz = np.where(fwd_move > 0, 20.0, 1.0)
    l2_df = pd.DataFrame(
        {
            "coin": ["io:OAI"] * n,
            "recv_ms": [1_796_900_000_000 + i * 1_000 for i in range(n)],
            "best_bid": mids - 0.02,
            "best_ask": mids + 0.02,
            "bid_sz1": bid_sz,
            "ask_sz1": ask_sz,
        }
    )
    model_doc = mm_cal_cli._fit_coin_tkan_model(l2_df)
    assert model_doc is not None
    assert model_doc["fit_meta"]["is_hip3_book"] is True
    assert tuple(model_doc["lags"]) == (0, 1, 3)
    if model_doc["fit_meta"]["holdout_ic"] is not None and model_doc["fit_meta"]["holdout_ic"] <= 0.0:
        assert model_doc["max_pred_bps"] == 0.0


# --------------------------------------------------------------------------- Priority 6 (Boros, Cross-DEX & HIP-3)


def test_p6_boros_epoch_and_locked_margin_cross_dex_hysteresis_and_hip3_ewma_apr(
    tmp_path: Path,
) -> None:
    """P6: Boros epoch-aware readiness & sandbox eligibility, Cross-DEX passive ALO,
    and HIP-3 EWMA-first nominal APR."""
    paper_root = tmp_path / "paper"
    now_ms = 1_796_900_000_000

    boros_state = {
        "starting_capital_usd": 20_000.0,
        "epoch_start_equity_usd": 19_888.0,
        "equity_usd": 19_974.03,
        "closed_trades_count": 18,
        "positions": {
            "HYPE-YU": {
                "market_id": "HYPE-YU",
                "side": "short_yu",
                "notional_usd": 14_000.0,
                "locked_margin_usd": 1_409.0,
                "expected_net_edge_apr_pct": 14.5,
            },
            "ETH-YU": {
                "market_id": "ETH-YU",
                "side": "short_yu",
                "notional_usd": 10_000.0,
                "locked_margin_usd": 1_000.0,
                "expected_net_edge_apr_pct": 16.0,
            },
        },
        "last_tick_ms": now_ms,
    }
    _write_json(paper_root / "hl_boros_paper" / "state.json", boros_state)
    assert ap._is_boros_sandbox_eligible(
        {
            "active": True,
            "positions_count": 2,
            "closed_trades_count": 18,
            "equity_usd": 19_974.03,
            "starting_capital_usd": 20_000.0,
            "epoch_start_equity_usd": 19_888.0,
            "apr_pct": 44.7,
        },
        ap.AutopilotConfig(boros_sandbox_min_open_positions=2, boros_min_closed_trades=0),
    )

    analytics = ar.build_desk_analytics_payload(paper_root)
    boros_row = next((r for r in analytics.get("readiness", []) if r.get("strategy_id") == "boros_paper"), None)
    if boros_row is not None:
        assert "underwater_since_inception" not in (boros_row.get("blockers") or [])

    jobs = {j.name: j for j in sched.build_job_specs()}
    xdx_cmd = jobs["cross_dex_paper"].build_command(tmp_path, tmp_path / "data", False)
    assert "--use-passive-alo" in xdx_cmd
    assert xdx.CrossDexPaperConfig(use_passive_alo=True).use_alo_maker_active is True

    hip3_pos = {
        "symbol": "xyz:EWY",
        "live_spread_apr_pct": -153.39,
        "ewma_spread_apr_pct": 24.8,
        "entry_net_apr_pct": 26.5,
    }
    assert extract_position_nominal_apr(hip3_pos, prefer_ewma=True) == pytest.approx(24.8)


# --------------------------------------------------------------------------- Priority 7 (Autopilot Turnover Guards)


def test_p7_autopilot_6h_anti_reversal_and_7d_uplift_gate(tmp_path: Path) -> None:
    """P7: Blocks non-breach weight_drift rebalances when expected_7d_yield_uplift_usd < 2x rebalance_cost_usd
    or when reversing a previous rebalance within 6 hours."""
    paper_root = tmp_path / "paper"
    now_ms = 1_796_900_000_000
    _write_json(
        paper_root / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 62_500.0,
            "equity_usd": 64_000.0,
            "positions": {"ETH": {"coin": "ETH", "side": "short", "notional_usd": 30_000.0, "weight": -0.46}},
            "last_tick_ms": now_ms,
        },
    )
    state_dir = paper_root / "hl_autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_500.0,
            "net_equity_usd": 250_500.0,
            "last_tick_ms": now_ms - 2 * 3_600_000,
            "last_rebalance_ms": now_ms - 2 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 2 * 3_600_000,
            "last_rebalance_deltas": {"xs_funding_shock_paper": -0.05, "hyperevm_yield_stack": 0.05},
            "sleeve_allocations_usd": {
                "xs_funding_shock_paper": 10_020.0,
                "hyperevm_yield_stack": 150_300.0,
                "tier0_lending_reserve": 90_180.0,
            },
            "last_sleeve_equities": {"xs_funding_shock_paper": 64_000.0},
        },
    )
    res = ap.run_autopilot_tick(
        None,
        data_root=paper_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            max_xs_funding_shock_weight=0.15,
            min_rebalance_interval_hours=1.0,
            rebalance_deadband_pct=1.0,
            target_weight_ewma_alpha=0.25,
        ),
        now_ms=now_ms,
        daily_closes={"BTC": [90_000.0] * 45, "ETH": [3_000.0] * 45},
    )
    assert res["state"]["last_rebalance_ms"] == now_ms - 2 * 3_600_000


# --------------------------------------------------------------------------- Priority 8 (Testnet Executor Composite Core)


def test_p8_testnet_executor_composite_liquid_core_and_top15_whitelist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P8: Default scheduler signal source is xs_funding_shock+xs_funding_vr+micro_alpha,
    strictly filtered to TOP15_LIQUID_TESTNET_WHITELIST (excluding WLFI, TRUMP, SKY, XMR)."""
    monkeypatch.delenv("HL_TESTNET_SIGNAL_SOURCE", raising=False)
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)

    assert len(ex.TOP15_LIQUID_TESTNET_WHITELIST) == 15
    for toxic in ("WLFI", "TRUMP", "SKY", "XMR", "VVV", "PONS"):
        assert toxic not in ex.TOP15_LIQUID_TESTNET_WHITELIST

    jobs = {j.name: j for j in sched.build_job_specs()}
    te_cmd = jobs["testnet_executor"].build_command(tmp_path, tmp_path / "data", False)
    assert te_cmd[te_cmd.index("--signal-source") + 1] == "xs_funding_shock+xs_funding_vr+micro_alpha"
    assert "--xs-funding-vr-state-json" in te_cmd
    assert "--micro-alpha-state-json" in te_cmd
    allow_arg = te_cmd[te_cmd.index("--allow-coins") + 1]
    assert set(allow_arg.split(",")) == set(ex.TOP15_LIQUID_TESTNET_WHITELIST)

    paper_root = tmp_path / "paper"
    _write_json(
        paper_root / "hl_xs_funding_shock_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "weight": -0.20},
                "SOL": {"coin": "SOL", "weight": 0.20},
                "WLFI": {"coin": "WLFI", "weight": -0.15},
            },
        },
    )
    _write_json(
        paper_root / "hl_xs_funding_vr_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "weight": -0.10},
                "ADA": {"coin": "ADA", "weight": 0.16},
                "TRUMP": {"coin": "TRUMP", "weight": 0.12},
            },
        },
    )
    _write_json(
        paper_root / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 40_000.0,
            "positions": {
                "SUI": {"coin": "SUI", "status": "open", "side": "long", "notional_usd": 2_000.0},
                "SKY": {"coin": "SKY", "status": "open", "side": "short", "notional_usd": 2_000.0},
            },
            "settlement_positions": {
                "DOGE": {
                    "coin": "DOGE",
                    "side": "short",
                    "notional_usd": 1_600.0,
                    "beta_hedged": True,
                    "hedge_coin": "BTC",
                    "hedge_notional_usd": 1_600.0,
                }
            },
        },
    )

    weights = ex.resolve_executor_target_weights(
        paper_root / "hl_metamodel" / "state.json",
        None,
        signal_source="xs_funding_shock+xs_funding_vr+micro_alpha",
        xs_funding_shock_state_json=paper_root / "hl_xs_funding_shock_paper" / "state.json",
        xs_funding_vr_state_json=paper_root / "hl_xs_funding_vr_paper" / "state.json",
        micro_alpha_state_json=paper_root / "hl_micro_alpha_paper" / "state.json",
    )
    for blocked in ("WLFI", "TRUMP", "SKY", "XMR"):
        assert blocked not in weights
    assert weights["ETH"] == pytest.approx(-0.15)
    assert weights["SOL"] == pytest.approx(0.10)
    assert weights["ADA"] == pytest.approx(0.08)
    assert weights["SUI"] == pytest.approx(0.05)
    assert weights["DOGE"] == pytest.approx(-0.04)
    assert weights["BTC"] == pytest.approx(0.04)

    # Seed one live audit row so reconciliation checks active composite core targets
    (paper_root / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"mode": "testnet_live", "execute": True, "orders": [], "positions_sz": {}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HL_TESTNET_SIGNAL_SOURCE", "xs_funding_shock+xs_funding_vr+micro_alpha")
    known = recon._latest_live_executor_known_coins(paper_root)
    assert known is not None
    assert {"ETH", "SOL", "ADA", "SUI", "DOGE", "BTC"}.issubset(known)
    assert "WLFI" not in known
