"""Regression tests for 11h post-release audit bug fixes & 20%+ stable Net APY upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.api.app import create_app
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config, load_strategy_config
from hl_quant.diagnostics import doctor as inv_doc
from hl_quant.scheduler import build_job_specs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- 1. INV-03 FIFO HLP lockup & dust tranches


def test_inv03_fifo_unlocked_withdrawal_passes_while_true_early_redemption_fails(tmp_path: Path) -> None:
    """Withdrawing unlocked >96h HLP tranches while keeping a tiny dust tranche intact must NOT fail INV-03."""
    now_ms = 1_796_800_000_000
    dust_dep_ms = now_ms - 12 * 3_600_000
    old_dep_ms = now_ms - 120 * 3_600_000
    rebal1_ms = now_ms - 8 * 3_600_000  # 4h after dust deposit -> lock_rem = 92.0h
    rebal2_ms = now_ms - 1 * 3_600_000  # 11h after dust deposit -> lock_rem = 85.0h

    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "hlp_last_deposit_ts_ms": dust_dep_ms,
            "hlp_tranches": [
                {"ts_ms": old_dep_ms, "amount_usd": 0.0005},
                {"ts_ms": dust_dep_ms, "amount_usd": 1.7695},
            ],
            "sleeve_allocations_usd": {"tier0_lending_reserve": 249_998.23, "hlp_savings_reserve": 1.77},
            "sleeves": [
                {"name": "tier0_lending_reserve", "actual_weight_pct": 100.0, "allocation_usd": 249_998.23},
                {"name": "hlp_savings_reserve", "actual_weight_pct": 0.0, "allocation_usd": 1.77},
            ],
            "risk_telemetry": {"tier0_lending_apr_pct": 6.7},
        },
    )
    # Case A: legacy rows (without hlp_locked_weight_before) with >=96h unbroken history showing
    # zero material (>0.5%) HLP deposits in the 96h before withdrawal and untouched $1.77 dust tranche
    pd.DataFrame(
        [
            {
                "tick_ms": old_dep_ms,
                "observed_at_utc": "2026-12-04 04:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 54_000.0,
                "cost_usd": 5.4,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 0.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.2165, "tier0_lending_reserve": 0.7835}),
            },
            {
                "tick_ms": rebal1_ms,
                "observed_at_utc": "2026-12-08 20:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 40_000.0,
                "cost_usd": 4.0,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 92.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.2165, "tier0_lending_reserve": 0.7835}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.05, "tier0_lending_reserve": 0.95}),
            },
            {
                "tick_ms": rebal2_ms,
                "observed_at_utc": "2026-12-09 04:40 UTC",
                "reason": "deadband_drift(5.00%)",
                "turnover_usd": 12_500.0,
                "cost_usd": 1.25,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 85.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.0499, "tier0_lending_reserve": 0.9501}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
            },
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    invs_ok, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv03_ok = next(i for i in invs_ok if i["id"] == "INV-03")
    assert inv03_ok["status"] == "PASS"

    # Case B: explicit hlp_locked_weight_before = 0.08, withdrawn down to 0.02 -> MUST FAIL INV-03
    pd.DataFrame(
        [
            {
                "tick_ms": rebal2_ms,
                "observed_at_utc": "2026-12-09 04:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 20_000.0,
                "cost_usd": 2.0,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 72.0,
                "hlp_locked_weight_before": 0.08,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.12, "tier0_lending_reserve": 0.88}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.02, "tier0_lending_reserve": 0.98}),
            }
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    invs_fail, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv03_fail = next(i for i in invs_fail if i["id"] == "INV-03")
    assert inv03_fail["status"] == "FAIL"
    assert inv03_fail["severity"] == "critical"

    # Case C: legacy material deposit (>0.5% NAV) at dust_dep_ms partially redeemed down to $1.77 dust -> MUST STILL FAIL
    pd.DataFrame(
        [
            {
                "tick_ms": dust_dep_ms,
                "observed_at_utc": "2026-12-08 16:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 25_000.0,
                "cost_usd": 2.5,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 0.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.10, "tier0_lending_reserve": 0.90}),
            },
            {
                "tick_ms": rebal2_ms,
                "observed_at_utc": "2026-12-09 04:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 25_000.0,
                "cost_usd": 2.5,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 85.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.10, "tier0_lending_reserve": 0.90}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
            },
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    invs_mat_fail, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv03_mat_fail = next(i for i in invs_mat_fail if i["id"] == "INV-03")
    assert inv03_mat_fail["status"] == "FAIL"

    # Case D: material deposit 48h ago (OUTSIDE 24h attribution window!) partially redeemed 1h ago -> MUST STILL FAIL
    dep_48h_ms = now_ms - 48 * 3_600_000
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "hlp_last_deposit_ts_ms": dep_48h_ms,
            "hlp_tranches": [{"ts_ms": dep_48h_ms, "amount_usd": 1.77}],
            "sleeve_allocations_usd": {"tier0_lending_reserve": 249_998.23, "hlp_savings_reserve": 1.77},
            "sleeves": [
                {"name": "tier0_lending_reserve", "actual_weight_pct": 100.0, "allocation_usd": 249_998.23},
                {"name": "hlp_savings_reserve", "actual_weight_pct": 0.0, "allocation_usd": 1.77},
            ],
            "risk_telemetry": {"tier0_lending_apr_pct": 6.7},
        },
    )
    pd.DataFrame(
        [
            {
                "tick_ms": old_dep_ms,
                "observed_at_utc": "2026-12-04 04:40 UTC",
                "reason": "deadband_drift(5.00%)",
                "turnover_usd": 10_000.0,
                "cost_usd": 1.0,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 0.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
            },
            {
                "tick_ms": dep_48h_ms,
                "observed_at_utc": "2026-12-07 05:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 25_000.0,
                "cost_usd": 2.5,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 0.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.10, "tier0_lending_reserve": 0.90}),
            },
            {
                "tick_ms": rebal2_ms,
                "observed_at_utc": "2026-12-09 04:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 25_000.0,
                "cost_usd": 2.5,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 49.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.10, "tier0_lending_reserve": 0.90}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
            },
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    invs_48h_fail, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv03_48h_fail = next(i for i in invs_48h_fail if i["id"] == "INV-03")
    assert inv03_48h_fail["status"] == "FAIL"

    # Case E: truncated rebalance history (<96h available before withdrawal) -> withhold exemption -> MUST FAIL
    pd.DataFrame(
        [
            {
                "tick_ms": rebal2_ms,
                "observed_at_utc": "2026-12-09 04:40 UTC",
                "reason": "deadband_drift(10.00%)",
                "turnover_usd": 25_000.0,
                "cost_usd": 2.5,
                "gross_equity_usd": 250_000.0,
                "hlp_lockup_remaining_hours": 49.0,
                "before_weights_json": json.dumps({"hlp_savings_reserve": 0.10, "tier0_lending_reserve": 0.90}),
                "after_weights_json": json.dumps({"hlp_savings_reserve": 0.0, "tier0_lending_reserve": 1.0}),
            },
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)

    invs_trunc_fail, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv03_trunc_fail = next(i for i in invs_trunc_fail if i["id"] == "INV-03")
    assert inv03_trunc_fail["status"] == "FAIL"


def test_autopilot_ignores_sub_dust_hlp_drift_when_creating_lockup_tranche(tmp_path: Path) -> None:
    """Sub-0.05% NAV rounding drift in HLP USD must be absorbed without spawning a fresh 96h lockup tranche."""
    data_root = tmp_path / "paper"
    t_old = 1_796_000_000_000
    t_now = t_old + 120 * 3_600_000  # >96h unlocked
    _write_json(
        data_root / "hl_lending_yield" / "snapshot.json",
        {"tier0_lending_apr_pct": 6.5, "hlp_apr_pct": 12.0},
    )
    state_dir = data_root / "hl_autopilot"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 4 * 3_600_000,
            "last_rebalance_ms": t_old,
            "last_rebalance_ts_ms": t_old,
            "hlp_last_deposit_ts_ms": t_old,
            "hlp_tranches": [{"ts_ms": t_old, "amount_usd": 12_498.0}],
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 237_502.0,
                "hlp_savings_reserve": 12_498.0,
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.95,
                "hlp_savings_reserve": 0.05,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.95,
                "hlp_savings_reserve": 0.05,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        hlp_lockup_hours=96.0,
        target_hlp_reserve_weight=0.05,
        max_hlp_reserve_weight=0.05,
        rebalance_deadband_pct=0.01,
        min_rebalance_interval_hours=0.1,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes={"BTC": [100_000.0] * 70},
    )
    st = res["state"]
    # Existing tranche absorbed tiny ~$2 rounding adjustment without creating a brand-new 96h lockup
    assert len(st["hlp_tranches"]) == 1
    assert st["hlp_tranches"][0]["ts_ms"] == t_old
    assert st["risk_telemetry"]["hlp_lockup_remaining_hours"] == 0.0


# --------------------------------------------------------------------------- 2. INV-09 refined deltas_bps & safe toxicity pause


def test_mm_refined_deltas_grid_unblocks_calm_tight_spread_market() -> None:
    """Finer sub-3bps deltas_bps grid gives >=4 fit points on calm HIP-3 Growth markets where coarse 3-point grid failed."""
    n = 600
    t0 = 1_796_800_000_000
    ts = t0 + np.arange(n) * 1000
    # Mean-reverting calm mid oscillating inside +-2.5 bps around 100.0 (1.8 bps spread, ~0 adverse drift):
    # touches 0.5/0.75/1.0/1.5/2.0/2.5 bps cleanly, but rarely reaches 3.0+ bps.
    # Multi-amplitude alternating spikes that mean-revert immediately (zero 5s adverse drift)
    osc_bps = np.zeros(n, dtype=np.float64)
    for i in range(0, n, 6):
        amp = 2.6 if (i % 48 == 0) else (2.1 if (i % 24 == 0) else (1.6 if (i % 12 == 0) else 1.1))
        sign = 1.0 if ((i // 6) % 2 == 0) else -1.0
        osc_bps[i] = sign * amp
    mid = 100.0 * (1.0 + osc_bps * 1e-4)
    half_sp = 100.0 * 0.9e-4  # 1.8 bps book spread
    l2_df = pd.DataFrame(
        {
            "recv_ms": ts,
            "best_bid": mid - half_sp,
            "best_ask": mid + half_sp,
            "bid_sz_1": np.full(n, 50.0),
            "ask_sz_1": np.full(n, 50.0),
        }
    )
    # Old coarse grid hits only 0.5, 1.0, 2.0 -> fit_points == 3 (< 4) -> calibration_ok=False
    res_coarse = mm.calibrate_as_arrival_intensity(
        l2_df,
        coin="xyz:META",
        horizon_sec=5.0,
        window_sec=5.0,
        deltas_bps=(0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0),
        maker_fee_bps=0.3,
        is_growth_mode=True,
    )
    assert res_coarse.fit_points < 4
    assert res_coarse.calibration_ok is False

    # New refined default grid adds 0.75, 1.5, 2.5 -> fit_points >= 5 -> calibration_ok=True
    res = mm.calibrate_as_arrival_intensity(
        l2_df,
        coin="xyz:META",
        horizon_sec=5.0,
        window_sec=5.0,
        maker_fee_bps=0.3,
        is_growth_mode=True,
    )
    assert res.fit_points >= 4
    assert res.r2_fit >= 0.5
    assert res.toxic_at_calibration is False
    assert res.calibration_ok is True


def test_inv09_passes_on_fresh_safe_toxicity_pause_and_fails_when_stale(tmp_path: Path) -> None:
    """Fresh calibration (<300m) rejecting all evaluated markets as toxic is a safe pause (PASS), whereas stale/missing fails."""
    now_ms = 1_796_820_000_000
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": now_ms,
            "active_universe": ["xyz:TSLA"],
            "summaries": {
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "paused": True,
                    "pause_reason": "toxic_at_calibration",
                    "calibration_ok": False,
                    "calibration_age_min": 25.0,
                    "tkan_tilt_bps": 0.02,
                }
            },
        },
    )
    # 1. Fresh calibration explicitly flagged toxic_at_calibration=True -> PASS (safe toxicity pause)
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:TSLA": {
                "coin": "xyz:TSLA",
                "observed_at_ms": now_ms - 25 * 60_000,
                "calibration_ok": False,
                "toxic_at_calibration": True,
            }
        },
    )
    invs_safe, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv09_safe = next(i for i in invs_safe if i["id"] == "INV-09")
    assert inv09_safe["status"] == "PASS"
    assert inv09_safe["evidence"]["safe_toxicity_pause"] is True

    # 2. Stale calibration (>=300m) -> MUST FAIL INV-09
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:TSLA": {
                "coin": "xyz:TSLA",
                "observed_at_ms": now_ms - 600 * 60_000,
                "calibration_ok": False,
                "toxic_at_calibration": True,
            }
        },
    )
    invs_stale, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv09_stale = next(i for i in invs_stale if i["id"] == "INV-09")
    assert inv09_stale["status"] == "FAIL"

    # 3. Mixed paused markets: fresh toxic TSLA (25m) must NOT mask stale toxic META (600m) -> MUST FAIL INV-09
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": now_ms,
            "active_universe": ["xyz:TSLA", "xyz:META"],
            "summaries": {
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "paused": True,
                    "pause_reason": "toxic_at_calibration",
                    "calibration_ok": False,
                    "calibration_age_min": 25.0,
                },
                "xyz:META": {
                    "coin": "xyz:META",
                    "paused": True,
                    "pause_reason": "stale_calibration:600.0m>180m",
                    "calibration_ok": False,
                    "calibration_age_min": 600.0,
                },
            },
        },
    )
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:TSLA": {
                "coin": "xyz:TSLA",
                "observed_at_ms": now_ms - 25 * 60_000,
                "calibration_ok": False,
                "toxic_at_calibration": True,
            },
            "xyz:META": {
                "coin": "xyz:META",
                "observed_at_ms": now_ms - 600 * 60_000,
                "calibration_ok": False,
                "toxic_at_calibration": True,
            },
        },
    )
    invs_mixed, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv09_mixed = next(i for i in invs_mixed if i["id"] == "INV-09")
    assert inv09_mixed["status"] == "FAIL"
    assert inv09_mixed["evidence"]["safe_toxicity_pause"] is False


# --------------------------------------------------------------------------- 3. CEX-DEX parallel venue fetching & exit reasons


def test_cex_dex_parallel_venue_fetch_runs_on_real_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When run_cex_dex_paper_tick uses real httpx.HTTPTransport with multiple venues, it fetches venues concurrently."""
    hl_q = {
        "BTC": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="BTC",
            raw_symbol="BTC",
            mark_px=100_000.0,
            oracle_px=100_000.0,
            funding_rate_h=0.0001,
            funding_apr_pct=8.76,
            day_vol_usd=1_000_000_000.0,
            oi_usd=500_000_000.0,
            spread_bps=1.0,
        )
    }
    seen_venues: list[str] = []

    def _mk_fetcher(vname: str) -> Any:
        def _fn(_client: httpx.Client, **_kw: Any) -> dict[str, cds.DexMarketQuote]:
            seen_venues.append(vname)
            return {
                "BTC": cds.DexMarketQuote(
                    dex=vname,
                    coin="BTC",
                    raw_symbol="BTCUSDT",
                    mark_px=100_000.0,
                    oracle_px=100_000.0,
                    funding_rate_h=0.0001,
                    funding_apr_pct=8.76,
                    day_vol_usd=1_000_000_000.0,
                    oi_usd=500_000_000.0,
                    spread_bps=1.0,
                )
            }

        return _fn

    monkeypatch.setattr(cdp.cex, "fetch_bybit_live_quotes", _mk_fetcher("bybit"))
    monkeypatch.setattr(cdp.cex, "fetch_okx_live_quotes", _mk_fetcher("okx"))
    monkeypatch.setattr(cdp.cex, "fetch_gate_live_quotes", _mk_fetcher("gate"))
    monkeypatch.setattr(
        cdp,
        "fetch_usdt_usdc_fx_rate",
        lambda *_a, **_kw: cdp.UsdtUsdcFxQuote(
            usdt_per_usdc=1.0,
            usdc_per_usdt=1.0,
            peg_deviation_bps=0.0,
            sources={"test": 1.0},
            is_fallback=False,
            ts_ms=1_796_800_000_000,
        ),
    )

    cfg = cdp.CexDexPaperConfig(
        enabled_cex_venues=("bybit", "okx", "gate"),
        min_tick_interval_ms=0,
    )
    with httpx.Client(timeout=5.0) as real_client:
        res = cdp.run_cex_dex_paper_tick(
            real_client,
            state_dir=tmp_path / "hl_cex_dex_paper",
            cfg=cfg,
            hl_quotes=hl_q,
            book_fetcher=lambda _v, _s, _c="": ([(99_995.0, 10.0)], [(100_005.0, 10.0)]),
            now_ms=1_796_800_000_000,
        )
    assert res["status"] == "ok"
    assert set(seen_venues) == {"bybit", "okx", "gate"}


def test_normalize_exit_reason_maps_signal_flip_underwater_roe_and_blacklist() -> None:
    assert td.normalize_exit_reason("signal_flip") == "signal_flip"
    assert td.normalize_exit_reason("underwater_roe_exit(-19.1%<6.7%)") == "below_exit_threshold"
    assert td.normalize_exit_reason("blacklisted_coin") == "risk_filter"
    assert td.normalize_exit_reason("opportunity_switch") == "rebalance"
    assert "signal_flip" in td.CANONICAL_EXIT_REASONS
    assert "risk_filter" in td.CANONICAL_EXIT_REASONS


# --------------------------------------------------------------------------- 4. Portable Alpha, XSec APR, Lookthrough & Dokploy


def test_20pct_apy_upgrades_portable_alpha_xsec_apr_and_lookthrough(tmp_path: Path) -> None:
    """Upgraded XSec APR shrinkage + Portable Alpha caps + lookthrough overlay yield >=20% Net APY under strict risk caps."""
    sleeves: dict[str, dict[str, Any]] = {
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 6.68,
            "deployed_frac": 1.0,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 11.23,
            "yield_stack_protocol_count": 5,
            "yield_stack_protocol_aprs": {"usdai": 13.7, "axis": 12.6, "liminal": 10.5, "tori": 10.2, "felix": 9.8},
        },
        "hlp_savings_reserve": {"active": True, "apr_pct": 8.0, "deployed_frac": 1.0},
        "cex_dex_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "apr_pct": 16.5,
            "deployed_frac": 0.48,
            "swept_share": 0.50,
            "leverage": 2.0,
            "trailing_dd_pct": 0.2,
            "positions_count": 5,
            "closed_pairs_count": 20,
            "payback_achieved_count": 18,
            "returns": [0.0005] * 48,
            "returns_dt_hours": [1.0] * 48,
        },
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 52_100.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.50,
            "swept_share": 0.48,
            "leverage": 1.5,
            "trailing_dd_pct": 0.3,
            "positions_count": 20,
            "closed_trades_count": 25,
            "returns": [0.00085] * 48,
            "returns_dt_hours": [1.0] * 48,
        },
        "xs_funding_vr_paper": {
            "active": True,
            "equity_usd": 50_800.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.50,
            "swept_share": 0.48,
            "leverage": 1.5,
            "trailing_dd_pct": 0.2,
            "positions_count": 20,
            "closed_trades_count": 20,
            "returns": [0.00033] * 48,
            "returns_dt_hours": [1.0] * 48,
        },
        "xsec_alpha_paper": {
            "active": True,
            "equity_usd": 50_900.0,
            "starting_capital_usd": 50_000.0,
            "deployed_frac": 0.50,
            "swept_share": 0.48,
            "leverage": 1.8,
            "trailing_dd_pct": 0.4,
            "positions_count": 24,
            "closed_trades_count": 30,
            "returns": [0.00037] * 48,
            "returns_dt_hours": [1.0] * 48,
        },
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.0,
        min_healthy_cex_dex_weight=0.18,
        min_xs_funding_shock_weight=0.06,
        min_xs_funding_vr_weight=0.10,
        min_xsec_alpha_weight=0.06,
        carry_tilt_strength=2.5,
        max_xs_cluster_weight=0.48,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.35,
        portable_alpha_target_port_vol_pct=7.5,
        portable_alpha_max_single_sleeve_weight=0.12,
        portable_alpha_max_phys_ratio=0.75,
        portable_alpha_min_stressed_mmr_x=8.0,
        portable_alpha_zero_netting_margin_cap=0.45,
    )
    # 1. Proven positive 48h XSec sleeve outranks passive Yield Stack (11.23%) decisively
    est_fs = ap.estimate_sleeve_expected_apr_pct("xs_funding_shock_paper", sleeves, cfg=cfg, tier0_apr_pct=6.68)
    assert est_fs > 25.0

    # 2. Configurable Portable Alpha per-sleeve cap lifts overlay above old 6% cap while enforcing all 4 safety governors
    nav = 250_000.0
    alloc = {
        "tier0_lending_reserve": 62_500.0,
        "hyperevm_yield_stack": 50_000.0,
        "cex_dex_paper": 50_000.0,
        "xs_funding_shock_paper": 43_750.0,
        "xs_funding_vr_paper": 43_750.0,
    }
    cfg_old_caps = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.30,
        portable_alpha_target_port_vol_pct=7.5,
        portable_alpha_max_single_sleeve_weight=0.06,
        portable_alpha_max_phys_ratio=0.50,
    )
    pa_old = ap.compute_portable_alpha_overlay(alloc, sleeves, portfolio_nav_usd=nav, portfolio_dd_pct=0.2, cfg=cfg_old_caps, tier0_apr_pct=6.68)
    pa_new = ap.compute_portable_alpha_overlay(alloc, sleeves, portfolio_nav_usd=nav, portfolio_dd_pct=0.2, cfg=cfg, tier0_apr_pct=6.68)
    assert pa_new["active"] is True
    assert pa_new["overlay_total_weight_pct"] > pa_old["overlay_total_weight_pct"] + 5.0
    assert max(pa_new["overlay_weights"].values()) > 0.06
    assert max(pa_new["overlay_weights"].values()) <= 0.12 + 1e-6
    assert pa_new["zero_netting_margin_util_pct"] <= 45.01
    assert pa_new["zero_netting_stressed_mmr_x"] >= 8.0
    assert pa_new["partition_check_sum_pct"] == pytest.approx(100.0, abs=1e-3)

    # 3. Lookthrough expected_blended_net_apr_pct credits Portable Alpha Overlay net of Tier-0 margin opportunity cost
    data_root = tmp_path / "paper"
    for folder, end_eq in (
        ("hl_xs_funding_shock_paper", 52_100.0),
        ("hl_xs_funding_vr_paper", 50_800.0),
        ("hl_xsec_alpha_paper", 50_900.0),
    ):
        p = data_root / folder
        p.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {"tick_ms": 1_796_000_000_000, "equity_usd": 50_000.0},
                {"tick_ms": 1_796_000_000_000 + 48 * 3_600_000, "equity_usd": end_eq},
            ]
        ).to_parquet(p / "ticks.parquet", index=False)

    ap_st_base = {
        "gross_equity_usd": nav,
        "risk_telemetry": {"tier0_lending_apr_pct": 6.68},
        "sleeves": [
            {"name": "tier0_lending_reserve", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
            {"name": "cex_dex_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
            {"name": "xs_funding_shock_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
            {"name": "xs_funding_vr_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
            {"name": "xsec_alpha_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
        ],
    }
    ov_docs = {
        "cex_dex_paper": {"equity_usd": 100_500.0, "swept_treasury_usd": 50_000.0, "blended_portfolio_apr_pct": 16.5, "positions": {}},
        "xs_funding_shock_paper": {"equity_usd": 52_100.0, "starting_capital_usd": 50_000.0, "swept_treasury_usd": 24_000.0, "positions": {}},
        "xs_funding_vr_paper": {"equity_usd": 50_800.0, "starting_capital_usd": 50_000.0, "swept_treasury_usd": 24_000.0, "positions": {}},
        "xsec_alpha_paper": {"equity_usd": 50_900.0, "starting_capital_usd": 50_000.0, "swept_treasury_usd": 24_000.0, "positions": {}},
    }
    lt_no_pa = td._compute_lookthrough_metrics(data_root, ap_st=ap_st_base, overview=ov_docs, analytics={})
    ap_st_with_pa = {
        **ap_st_base,
        "risk_telemetry": {"tier0_lending_apr_pct": 6.68, "portable_alpha": pa_new},
    }
    lt_with_pa = td._compute_lookthrough_metrics(data_root, ap_st=ap_st_with_pa, overview=ov_docs, analytics={})
    assert lt_with_pa["expected_blended_net_apr_pct"] > lt_no_pa["expected_blended_net_apr_pct"] + 2.0
    assert lt_with_pa["expected_blended_net_apr_pct"] >= 20.0


def test_scheduler_and_dokploy_wire_20pct_apy_defaults_and_v2_shadow_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify scheduler carry/XSec upgrades, YAML flags, API dedup, and Dokploy HL_ENABLE_V2_SHADOW_JOBS."""
    for env_k in (
        "HL_CEX_DEX_SLOT_NOTIONAL_USD",
        "HL_HIP3_MAX_SLOTS",
        "HL_HIP3_SLOT_NOTIONAL_USD",
        "HL_XS_SVOL_REBAL_HOURS",
        "HL_XS_SVOL_EMA_ALPHA",
        "HL_XS_SVOL_DEADBAND_FRAC",
    ):
        monkeypatch.delenv(env_k, raising=False)

    jobs = {j.name: j for j in build_job_specs()}
    cx_cmd = jobs["cex_dex_paper"].build_command(Path("/app"), tmp_path, False)
    assert cx_cmd[cx_cmd.index("--slot-notional-usd") + 1] == "12000"

    hip_cmd = jobs["hip3_paper"].build_command(Path("/app"), tmp_path, False)
    assert hip_cmd[hip_cmd.index("--max-slots") + 1] == "6"
    assert hip_cmd[hip_cmd.index("--slot-notional-usd") + 1] == "7500"

    sv_cmd = jobs["xs_session_vol_paper"].build_command(Path("/app"), tmp_path, False)
    assert sv_cmd[sv_cmd.index("--rebalance-interval-hours") + 1] == "4.0"
    assert sv_cmd[sv_cmd.index("--weight-ema-alpha") + 1] == "0.08"
    assert sv_cmd[sv_cmd.index("--rebalance-deadband-frac") + 1] == "0.05"

    ap_yaml = load_strategy_config("autopilot")
    assert ap_yaml["value_flags"]["portable-alpha-max-single-sleeve-weight"]["default"] == "0.12"
    assert ap_yaml["value_flags"]["portable-alpha-max-phys-ratio"]["default"] == "0.75"
    cli_args = build_autopilot_cli_args_from_config(environ={})
    assert cli_args[cli_args.index("--portable-alpha-max-single-sleeve-weight") + 1] == "0.12"
    assert cli_args[cli_args.index("--portable-alpha-max-phys-ratio") + 1] == "0.75"

    dok = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    assert dok["services"]["worker"]["environment"]["HL_ENABLE_V2_SHADOW_JOBS"] == "${HL_ENABLE_V2_SHADOW_JOBS:-true}"
    assert any(str(v).endswith(":ro") for v in dok["services"]["backend"]["volumes"])
    assert dok["services"]["worker"]["environment"]["HL_ENABLE_TESTNET_EXECUTION"] == "${HL_ENABLE_TESTNET_EXECUTION:-false}"

    # Verify API overview skips duplicate build_mm_feature_health when mm_session == mm_paper_queue
    from fastapi.testclient import TestClient
    import hl_quant.api.app as app_mod

    now_ms = 1_796_820_000_000
    mm_doc = {"observed_at_ms": now_ms, "summaries": {"xyz:META": {"coin": "xyz:META", "paused": False, "calibration_age_min": 10.0}}}
    _write_json(tmp_path / "hl_mm_paper_queue" / "summary.json", mm_doc)
    calls = {"n": 0}
    orig_fn = app_mod.build_mm_feature_health

    def _counting_fh(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["n"] += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(app_mod, "build_mm_feature_health", _counting_fh)
    client = TestClient(create_app(data_root=tmp_path))
    r = client.get("/api/v1/overview?include=summary,mm_paper_queue")
    assert r.status_code == 200
    assert calls["n"] == 1
