"""Tier 1 opaque-box E2E tests covering Yield Improvements F1-F20 (108 Category-Partition tests)."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_builder_arb as hip3_arb
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm_as
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as te
from hl_quant import scheduler as sched
from tests.e2e_yield import helpers as h

HOUR_MS = 3_600_000
DAY_MS = 86_400_000


def _unwrap_default(val: Any) -> Any:
    return getattr(val, "default", val)


def _make_vol_jump_candles(
    *,
    n_bars: int = 90,
    calm_bars: int = 75,
    base_a: float = 20.0,
    base_b: float = 15.0,
    calm_std: float = 0.002,
    jump_std: float = 0.015,
    shock_z: float = 2.4,
    seed: int = 99,
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    b_rets = rng.normal(0.0, 0.003, size=n_bars)
    log_b = math.log(base_b) + np.cumsum(b_rets)
    spread = np.zeros(n_bars, dtype=float)
    for i in range(1, n_bars - 1):
        std = calm_std if i < calm_bars else jump_std
        spread[i] = 0.75 * spread[i - 1] + float(rng.normal(0.0, std))
    hist_sd = float(np.std(spread[:-1], ddof=1)) or jump_std
    spread[-1] = float(np.mean(spread[:-1])) + shock_z * hist_sd
    log_a = math.log(base_a) + (log_b - math.log(base_b)) + spread
    return [round(float(math.exp(x)), 6) for x in log_a], [round(float(math.exp(x)), 6) for x in log_b]


def _make_tkan_forecaster(seed: int = 11) -> tuple[tkan.TemporalKANSplineForecaster, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(80, 12))
    y = 0.8 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(0.0, 0.2, size=80)
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fc.fit(X, y)
    return fc, X


def _make_mm_discovery_client() -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        req_type = body.get("type")
        if req_type == "perpDexs":
            return httpx.Response(200, json=[{"name": "xyz", "fullName": "TradeXYZ"}])
        if req_type == "metaAndAssetCtxs" and body.get("dex") == "xyz":
            return httpx.Response(
                200,
                json=[
                    {
                        "universe": [
                            {"name": "xyz:NVDA", "szDecimals": 2, "maxLeverage": 10, "growthMode": "enabled"},
                            {"name": "xyz:STD", "szDecimals": 2, "maxLeverage": 10, "growthMode": "disabled"},
                            {"name": "xyz:BTC", "szDecimals": 4, "maxLeverage": 20, "growthMode": "enabled"},
                        ]
                    },
                    [
                        {"markPx": "140.0", "oraclePx": "140.0", "dayNtlVlm": "5000000", "openInterest": "20000", "funding": "0.0"},
                        {"markPx": "50.0", "oraclePx": "50.0", "dayNtlVlm": "9000000", "openInterest": "20000", "funding": "0.0"},
                        {"markPx": "90000.0", "oraclePx": "90000.0", "dayNtlVlm": "9000000", "openInterest": "100", "funding": "0.0"},
                    ],
                ],
            )
        if req_type == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {
                        "universe": [
                            {"name": "BTC", "szDecimals": 4, "maxLeverage": 40},
                            {"name": "ETH", "szDecimals": 3, "maxLeverage": 25},
                            {"name": "SOL", "szDecimals": 2, "maxLeverage": 20},
                            {"name": "HYPE", "szDecimals": 2, "maxLeverage": 10},
                            {"name": "PENDLE", "szDecimals": 1, "maxLeverage": 10},
                            {"name": "ENA", "szDecimals": 0, "maxLeverage": 10},
                            {"name": "TIGHTALT", "szDecimals": 0, "maxLeverage": 10},
                        ]
                    },
                    [
                        {"markPx": "90000.0", "dayNtlVlm": "500000000", "openInterest": "10000", "funding": "0.0", "impactPxs": ["89993.25", "90006.75"]},
                        {"markPx": "2500.0", "dayNtlVlm": "300000000", "openInterest": "50000", "funding": "0.0", "impactPxs": ["2499.8", "2500.2"]},
                        {"markPx": "150.0", "dayNtlVlm": "100000000", "openInterest": "200000", "funding": "0.0", "impactPxs": ["149.988", "150.012"]},
                        {"markPx": "20.0", "dayNtlVlm": "80000000", "openInterest": "1000000", "funding": "0.0", "impactPxs": ["19.9985", "20.0015"]},
                        {"markPx": "5.0", "dayNtlVlm": "2000000", "openInterest": "400000", "funding": "0.0", "impactPxs": ["4.998", "5.002"]},
                        {"markPx": "1.0", "dayNtlVlm": "1500000", "openInterest": "1000000", "funding": "0.0", "impactPxs": ["0.9995", "1.0005"]},
                        {"markPx": "2.0", "dayNtlVlm": "2000000", "openInterest": "500000", "funding": "0.0", "impactPxs": ["1.9997", "2.0003"]},
                    ],
                ],
            )
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(_handler), timeout=5.0)


# ===========================================================================
# F1: Autopilot Correlation Shrinkage (6 tests)
# ===========================================================================


def test_f1_shrinkage_n_lt_7_freezes_offdiag_zero() -> None:
    dates = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    s1 = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01], index=dates)
    s2 = pd.Series([0.008, -0.016, 0.012, 0.004, -0.008], index=dates)

    res = ar.compute_shrunk_correlation_matrix({"s1": s1, "s2": s2})
    assert res["global_overlap_days"] == 5
    assert res["global_lambda"] == pytest.approx(1.0)
    assert res["lambda_matrix"][1][0] == pytest.approx(1.0)
    assert res["corr_matrix"][0][0] == pytest.approx(1.0)
    assert res["corr_matrix"][1][0] == 0.0
    assert res["corr_matrix"][0][1] == 0.0


def test_f1_shrinkage_n_7_to_14_uses_linear_lambda() -> None:
    rng = np.random.default_rng(101)
    dates = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    x1 = rng.normal(0.001, 0.01, size=12)
    x2 = 0.8 * x1 + rng.normal(0.0, 0.003, size=12)
    rho_sample = float(np.corrcoef(x1, x2)[0, 1])
    assert rho_sample > 0.7

    res = ar.compute_shrunk_correlation_matrix(
        {"s1": pd.Series(x1, index=dates), "s2": pd.Series(x2, index=dates)}
    )
    assert res["global_overlap_days"] == 12
    assert res["global_lambda"] == pytest.approx(0.6, abs=1e-6)
    assert res["lambda_matrix"][1][0] == pytest.approx(0.6, abs=1e-6)
    assert res["corr_matrix"][1][0] == pytest.approx(0.4 * rho_sample, abs=1e-4)


def test_f1_shrinkage_n_15_to_20_floors_lambda_at_half() -> None:
    rng = np.random.default_rng(102)
    dates = pd.date_range("2026-01-01", periods=18, freq="D", tz="UTC")
    x1 = rng.normal(0.001, 0.01, size=18)
    x2 = 0.85 * x1 + rng.normal(0.0, 0.003, size=18)
    rho_sample = float(np.corrcoef(x1, x2)[0, 1])

    res = ar.compute_shrunk_correlation_matrix(
        {"s1": pd.Series(x1, index=dates), "s2": pd.Series(x2, index=dates)}
    )
    assert res["global_overlap_days"] == 18
    assert res["global_lambda"] == pytest.approx(0.5, abs=1e-6)
    assert res["corr_matrix"][1][0] == pytest.approx(0.5 * rho_sample, abs=1e-4)


def test_f1_shrinkage_n_ge_21_uses_full_sample_corr() -> None:
    rng = np.random.default_rng(103)
    dates = pd.date_range("2026-01-01", periods=25, freq="D", tz="UTC")
    x1 = rng.normal(0.001, 0.01, size=25)
    x2 = 0.9 * x1 + rng.normal(0.0, 0.0025, size=25)
    rho_sample = float(np.corrcoef(x1, x2)[0, 1])

    res = ar.compute_shrunk_correlation_matrix(
        {"s1": pd.Series(x1, index=dates), "s2": pd.Series(x2, index=dates)}
    )
    assert res["global_overlap_days"] == 25
    assert res["global_lambda"] == pytest.approx(0.0, abs=1e-6)
    assert res["lambda_matrix"][1][0] == pytest.approx(0.0, abs=1e-6)
    assert res["corr_matrix"][1][0] == pytest.approx(rho_sample, abs=1e-3)


def test_f1_autopilot_erc_weights_reflect_shrinkage_regime() -> None:
    rng = np.random.default_rng(7)
    z1 = rng.normal(0.0, 0.01, 25)
    z2 = rng.normal(0.0, 0.01, 25)
    z1 = (z1 - np.mean(z1)) / np.std(z1) * 0.01 + 0.001
    z2 = (z2 - np.mean(z2)) / np.std(z2) * 0.01 + 0.001
    z_corr = 0.95 * z1 + math.sqrt(1.0 - 0.95**2) * z2
    z_corr = (z_corr - np.mean(z_corr)) / np.std(z_corr) * 0.01 + 0.001

    dates_25 = [f"2026-11-{d + 1:02d}" for d in range(25)]
    dr_25 = {
        "spot_perp_paper": dict(zip(dates_25, z1.tolist(), strict=True)),
        "cross_dex_paper": dict(zip(dates_25, z_corr.tolist(), strict=True)),
        "hip3_paper": dict(zip(dates_25, z2.tolist(), strict=True)),
    }
    dr_5 = {k: dict(list(v.items())[:5]) for k, v in dr_25.items()}
    tick_rets = [0.001, 0.002, 0.0005, 0.0015, 0.001, 0.002]
    sleeves = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets},
        "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets},
        "hip3_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(
        max_single_sleeve_weight=0.50,
        min_history_ticks_for_opt=3,
        min_risk_parity_days=0.0,
        enable_idle_sleeve_hlp_sweep=False,
    )
    w_5 = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg, daily_returns=dr_5)
    w_25 = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg, daily_returns=dr_25)

    assert w_25["hip3_paper"] > w_5["hip3_paper"] + 0.02
    assert (w_25["spot_perp_paper"] + w_25["cross_dex_paper"]) < (
        w_5["spot_perp_paper"] + w_5["cross_dex_paper"]
    ) - 0.02
    assert sum(w_5.values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(w_25.values()) == pytest.approx(1.0, abs=1e-4)


def test_f1_heterogeneous_pairwise_overlap_preserves_psd() -> None:
    rng = np.random.default_rng(104)
    dates = pd.date_range("2026-03-01", periods=32, freq="D", tz="UTC")
    base = rng.normal(0.001, 0.01, size=32)
    sa = pd.Series(base[:24], index=dates[:24])
    sb = pd.Series(base[20:32], index=dates[20:32])  # overlaps A on 4d (<7)
    sc = pd.Series(base[:32], index=dates[:32])  # overlaps A on 24d, B on 12d

    res = ar.compute_shrunk_correlation_matrix({"a": sa, "b": sb, "c": sc})
    mat = np.asarray(res["corr_matrix"], dtype=float)
    assert mat.shape == (3, 3)
    assert np.allclose(mat, mat.T, atol=1e-8)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-8)
    assert res["lambda_matrix"][0][1] == pytest.approx(1.0)
    assert abs(mat[0, 1]) < 0.05
    assert float(np.min(np.linalg.eigvalsh(mat))) > 0.0


# ===========================================================================
# F2: Autopilot EWMA, Deadband, Cooldown & hard_limit_breach Bypass (5 tests)
# ===========================================================================


def test_f2_ewma_smooths_target_weights_0_2_new_0_8_prev(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        positions={"ETH": {"notional": 80_000.0}},
        tick_returns=[0.0020, 0.0022, 0.0019, 0.0021, 0.0020, 0.0022, 0.0021, 0.0020],
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        positions={"ETH": {"leg_notional_usd": 20_000.0, "margin_locked_usd": 20_000.0}},
        tick_returns=[0.0005, -0.0002, 0.0008, -0.0001, 0.0006, 0.0002, 0.0004, 0.0003],
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "hip3_paper",
        equity_usd=50_000.0,
        positions={"NVDA": {"leg_notional_usd": 20_000.0, "margin_locked_usd": 20_000.0}},
        tick_returns=[0.0004, 0.0001, 0.0005, 0.0002, 0.0003, 0.0001, 0.0004, 0.0002],
        base_ts_ms=e2e_base_now_ms,
    )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.2,
        min_rebalance_interval_hours=48.0,
        min_tick_spacing_min=0.0,
    )
    w_raw = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    prev_targets = {
        "spot_perp_paper": max(0.05, round(w_raw["spot_perp_paper"] - 0.15, 4)),
        "cross_dex_paper": round(w_raw["cross_dex_paper"] + 0.10, 4),
        "hip3_paper": round(w_raw["hip3_paper"] + 0.05, 4),
        "tier0_lending_reserve": round(w_raw["tier0_lending_reserve"], 4),
        "hlp_savings_reserve": round(w_raw["hlp_savings_reserve"], 4),
        "crisis_cta": round(w_raw["crisis_cta"], 4),
    }
    h.seed_autopilot_history(
        e2e_data_root,
        start_ts_ms=e2e_base_now_ms - 19 * DAY_MS,
        last_rebalance_ms=e2e_base_now_ms,
        target_weights=prev_targets,
        actual_weights=prev_targets,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 72 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    tw = res["state"]["target_weights"]
    sp_new = tw["spot_perp_paper"]
    sp_prev = prev_targets["spot_perp_paper"]
    sp_raw = w_raw["spot_perp_paper"]
    assert min(sp_prev, sp_raw) < sp_new < max(sp_prev, sp_raw)
    expected_ewma = 0.2 * sp_raw + 0.8 * sp_prev
    assert abs(sp_new - expected_ewma) <= 0.02


def test_f2_drift_below_3pct_sleeve_and_8pct_l1_holds_position(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        positions={"ETH": {"notional": 80_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        positions={"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "hip3_paper",
        equity_usd=50_000.0,
        positions={"NVDA": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    cfg = ap.AutopilotConfig(target_weight_ewma_alpha=1.0, min_tick_spacing_min=0.0)
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    targets = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    drifted = dict(targets)
    drifted["spot_perp_paper"] = round(targets["spot_perp_paper"] + 0.012, 4)
    drifted["cross_dex_paper"] = round(targets["cross_dex_paper"] - 0.012, 4)
    h.seed_autopilot_history(
        e2e_data_root,
        start_ts_ms=e2e_base_now_ms - 19 * DAY_MS,
        last_rebalance_ms=e2e_base_now_ms,
        target_weights=targets,
        actual_weights=drifted,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 73 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    state = h.read_state_json(e2e_data_root / "hl_autopilot" / "state.json")
    assert state["rebalances_count"] == 1
    assert state.get("cum_rebalance_cost_usd", 0.0) == 0.0
    assert res["state"]["risk_telemetry"]["rebalanced_this_tick"] is False


def test_f2_l1_drift_ge_8pct_triggers_rebalance_when_max_sleeve_lt_3pct(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    for s_name, pos in (
        ("spot_perp_paper", {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("cex_dex_paper", {"SOL": {"notional": 60_000.0}}),
        ("hip3_paper", {"NVDA": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            s_name,
            equity_usd=100_000.0 if "spot" in s_name or "cex" in s_name else 50_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=[0.001] * 8,
            base_ts_ms=e2e_base_now_ms,
        )
    cfg = ap.AutopilotConfig(target_weight_ewma_alpha=1.0, min_tick_spacing_min=0.0)
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    targets = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    drifted = dict(targets)
    drifted["spot_perp_paper"] = round(targets["spot_perp_paper"] + 0.023, 4)
    drifted["cross_dex_paper"] = round(targets["cross_dex_paper"] + 0.023, 4)
    drifted["cex_dex_paper"] = round(targets["cex_dex_paper"] - 0.023, 4)
    drifted["hip3_paper"] = round(targets["hip3_paper"] - 0.023, 4)
    h.seed_autopilot_history(
        e2e_data_root,
        start_ts_ms=e2e_base_now_ms - 19 * DAY_MS,
        last_rebalance_ms=e2e_base_now_ms,
        target_weights=targets,
        actual_weights=drifted,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 73 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    state = res["state"]
    assert state["rebalances_count"] == 2
    assert state["last_rebalance_ms"] == e2e_base_now_ms + 73 * HOUR_MS
    assert state["rebalance_reasons"].get("weight_drift", 0) >= 1


def test_f2_cooldown_48_to_72h_blocks_scheduled_rebalance_until_elapsed(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        positions={"ETH": {"notional": 80_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        positions={"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    cfg = ap.AutopilotConfig(target_weight_ewma_alpha=1.0, min_tick_spacing_min=0.0)
    targets = ap.compute_autopilot_target_weights(ap.collect_desk_sleeve_metrics(e2e_data_root), cta_active=True, cfg=cfg)
    drifted = dict(targets)
    drifted["spot_perp_paper"] = round(targets["spot_perp_paper"] + 0.10, 4)
    drifted["cross_dex_paper"] = round(max(0.01, targets["cross_dex_paper"] - 0.10), 4)
    h.seed_autopilot_history(
        e2e_data_root,
        start_ts_ms=e2e_base_now_ms - 19 * DAY_MS,
        last_rebalance_ms=e2e_base_now_ms,
        target_weights=targets,
        actual_weights=drifted,
    )

    r1 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=e2e_base_now_ms + 24 * HOUR_MS, daily_closes=e2e_daily_closes)
    assert r1["state"]["rebalances_count"] == 1
    r2 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=e2e_base_now_ms + 47 * HOUR_MS, daily_closes=e2e_daily_closes)
    assert r2["state"]["rebalances_count"] == 1
    r3 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=e2e_base_now_ms + 73 * HOUR_MS, daily_closes=e2e_daily_closes)
    assert r3["state"]["rebalances_count"] == 2
    assert r3["state"]["last_rebalance_ms"] == e2e_base_now_ms + 73 * HOUR_MS


def test_f2_hard_limit_breach_bypasses_cooldown_and_ewma(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        positions={"ETH": {"notional": 80_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        positions={"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}},
        tick_returns=[0.001] * 8,
        base_ts_ms=e2e_base_now_ms,
    )
    cfg = ap.AutopilotConfig(min_tick_spacing_min=0.0)
    targets = ap.compute_autopilot_target_weights(ap.collect_desk_sleeve_metrics(e2e_data_root), cta_active=True, cfg=cfg)
    breached = dict(targets)
    breached["crisis_cta"] = 0.09
    breached["spot_perp_paper"] = round(max(0.0, breached["spot_perp_paper"] - 0.04), 4)
    h.seed_autopilot_history(
        e2e_data_root,
        start_ts_ms=e2e_base_now_ms - 19 * DAY_MS,
        last_rebalance_ms=e2e_base_now_ms,
        target_weights=targets,
        actual_weights=breached,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 2 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    state = res["state"]
    assert state["rebalances_count"] == 2
    assert state["actual_weights"]["crisis_cta"] <= 0.05 + 1e-6
    assert state["rebalance_reasons"].get("cap_breach", 0) >= 1


# ===========================================================================
# F3: HLP Reserve Activation (5 tests)
# ===========================================================================


def test_f3_active_sleeves_allocate_hlp_8_to_10pct_and_tier0_above_floor(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    rets = [0.0008 + (i % 3) * 0.0002 for i in range(15)]
    for name, pos in (
        ("spot_perp_paper", {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("stat_arb_paper", {"ETH/BTC": {"notional_a_usd": 30_000.0, "notional_b_usd": 30_000.0}}),
        ("hip3_paper", {"NVDA": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("boros_paper", {"HL-ETH": {"notional_usd": 20_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=rets,
            base_ts_ms=e2e_base_now_ms,
        )
    w = ap.compute_autopilot_target_weights(ap.collect_desk_sleeve_metrics(e2e_data_root), cfg=ap.AutopilotConfig())
    assert 0.08 <= w["hlp_savings_reserve"] <= 0.10
    assert 0.10 <= w["tier0_lending_reserve"] <= 0.35
    assert abs(sum(w.values()) - 1.0) < 1e-3


def test_f3_lookthrough_hlp_does_not_squeeze_direct_hlp_to_zero(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    rets = [0.001] * 10
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=10_000.0,
        positions={"ETH": {"notional": 70_000.0}},
        tick_returns=rets,
        base_ts_ms=e2e_base_now_ms,
    )
    for name, pos in (
        ("cross_dex_paper", {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("hip3_paper", {"NVDA": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("stat_arb_paper", {"ETH/BTC": {"notional_a_usd": 30_000.0, "notional_b_usd": 30_000.0}}),
    ):
        h.seed_sleeve_state(e2e_data_root, name, equity_usd=100_000.0, positions=pos, tick_returns=rets, base_ts_ms=e2e_base_now_ms)

    w = ap.compute_autopilot_target_weights(ap.collect_desk_sleeve_metrics(e2e_data_root), cfg=ap.AutopilotConfig())
    assert w["hlp_savings_reserve"] >= 0.05
    assert w["hlp_savings_reserve"] + w["spot_perp_paper"] * 0.10 <= 0.10 + 1e-4


def test_f3_partial_idle_sweep_keeps_tier0_in_30_35pct_band(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    rets = [0.001] * 10
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        free_cash_usd=65_000.0,
        positions={"ETH": {"notional": 35_000.0}},
        tick_returns=rets,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        free_cash_usd=35_000.0,
        positions={"ETH": {"leg_notional_usd": 15_000.0, "margin_locked_usd": 15_000.0}},
        tick_returns=rets,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "hip3_paper",
        equity_usd=50_000.0,
        free_cash_usd=26_000.0,
        positions={"NVDA": {"leg_notional_usd": 24_000.0, "margin_locked_usd": 24_000.0}},
        tick_returns=rets,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=100_000.0,
        free_cash_usd=51_000.0,
        positions={"ETH/BTC": {"notional_a_usd": 24_500.0, "notional_b_usd": 24_500.0}},
        tick_returns=rets,
        base_ts_ms=e2e_base_now_ms,
    )
    cfg = ap.AutopilotConfig(enable_idle_sleeve_lending_sweep=True)
    w = ap.compute_autopilot_target_weights(ap.collect_desk_sleeve_metrics(e2e_data_root), cfg=cfg)
    assert 0.08 <= w["hlp_savings_reserve"] <= 0.10
    assert 0.30 <= w["tier0_lending_reserve"] <= 0.35
    assert abs(sum(w.values()) - 1.0) < 1e-4


def test_f3_inactive_sleeves_cap_hlp_at_10pct_and_park_rest_in_tier0(e2e_data_root: Path) -> None:
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=ap.AutopilotConfig())
    assert 0.08 <= w["hlp_savings_reserve"] <= 0.10
    assert abs(w["tier0_lending_reserve"] - (1.0 - w["hlp_savings_reserve"])) < 1e-4


def test_f3_autopilot_tick_persists_hlp_allocation_and_accrues_yield(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    for name, pos in (
        ("spot_perp_paper", {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", {"ETH": {"leg_notional_usd": 40_000.0, "margin_locked_usd": 40_000.0}}),
        ("hip3_paper", {"NVDA": {"leg_notional_usd": 40_000.0, "margin_locked_usd": 40_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=[0.001] * 8,
            base_ts_ms=e2e_base_now_ms,
        )
    cfg = ap.AutopilotConfig(default_hlp_apr_pct=12.0, min_tick_spacing_min=0.0)
    ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=e2e_daily_closes)
    ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    state = h.read_state_json(e2e_data_root / "hl_autopilot" / "state.json")
    assert 0.08 <= state["target_weights"]["hlp_savings_reserve"] <= 0.10
    assert state["sleeve_allocations_usd"]["hlp_savings_reserve"] > 0.0
    assert state["sleeve_cum_pnl_usd"]["hlp_savings_reserve"] > 0.0


# ===========================================================================
# F4: Unified Free-Cash Auto-Sweep & 0-Position Centralized Treasury Pool (6 tests)
# ===========================================================================


def test_f4_zero_positions_cross_dex_and_cex_dex_sweep_to_treasury(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=2.0)}
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=0.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=0.0)}}

    xdp_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        idle_cash_lending_apr_pct=5.5,
        enable_extended=False,
    )
    cdp_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        idle_cash_lending_apr_pct=5.5,
    )

    for ts in (e2e_base_now_ms, e2e_base_now_ms + 24 * HOUR_MS):
        xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
            cfg=xdp_cfg,
            now_ms=ts,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
        cdp.run_cex_dex_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
            cfg=cdp_cfg,
            now_ms=ts,
            hl_quotes=hl_q,
            cex_quotes_by_venue=cex_q,
            book_fetcher=e2e_book_fetcher,
        )

    for folder in ("hl_cross_dex_paper", "hl_cex_dex_paper"):
        st = h.read_state_json(e2e_sleeve_dirs[folder] / "state.json")
        assert len(st["positions"]) == 0
        assert st.get("in_centralized_treasury") is True
        assert st.get("swept_treasury_usd", 0.0) > 0.85 * st["starting_capital_usd"]
        assert st.get("pooled_treasury_usd") == st.get("swept_treasury_usd")
        assert st.get("free_cash_usd", st["equity_usd"]) <= 0.10 * st["equity_usd"]
        assert st.get("cum_idle_yield_usd", 0.0) > 0.0


def test_f4_zero_positions_hip3_and_stat_arb_sweep_to_treasury(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    short_m, long_m = h.make_hip3_market_pair("NVDA", short_apr_pct=2.0, long_apr_pct=0.0, oracle_div_bps=1.0)
    h3_cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        idle_cash_lending_apr_pct=5.5,
        block_off_hours_entries=False,
    )
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        idle_cash_lending_apr_pct=5.5,
        enable_treasury_auto_sweep=True,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=0.1, seed=17)
    candles = {"ETH": c_a, "BTC": c_b}
    marks = {"ETH": c_a[-1], "BTC": c_b[-1]}

    for ts in (e2e_base_now_ms, e2e_base_now_ms + 24 * HOUR_MS):
        h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=h3_cfg,
            now_ms=ts,
            markets=[short_m, long_m],
            book_fetcher=e2e_book_fetcher,
        )
        sa.run_stat_arb_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
            cfg=sa_cfg,
            now_ms=ts,
            pairs=(("ETH", "BTC"),),
            candle_closes=candles,
            live_marks=marks,
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )

    for folder in ("hl_hip3_paper", "hl_stat_arb_paper"):
        st = h.read_state_json(e2e_sleeve_dirs[folder] / "state.json")
        assert len(st["positions"]) == 0
        assert st.get("in_centralized_treasury") is True
        assert st.get("swept_treasury_usd", 0.0) > 0.85 * st["starting_capital_usd"]
        assert st.get("free_cash_usd", st["equity_usd"]) <= 0.10 * st["equity_usd"]
        assert st.get("cum_idle_yield_usd", 0.0) > 0.0


def test_f4_open_positions_cap_free_cash_at_10pct_and_sweep_excess(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    sp_mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=35.0)]
    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        tier0_lending_apr_pct=5.5,
        enable_treasury_auto_sweep=True,
    )
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)}
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    xdp_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        idle_cash_lending_apr_pct=5.5,
    )

    for ts in (e2e_base_now_ms, e2e_base_now_ms + 24 * HOUR_MS):
        spa.run_spot_perp_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
            cfg=sp_cfg,
            now_ms=ts,
            markets=sp_mkts,
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(8.0, 100_000_000.0),
        )
        xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
            cfg=xdp_cfg,
            now_ms=ts,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )

    for folder in ("hl_spot_perp_paper", "hl_cross_dex_paper"):
        st = h.read_state_json(e2e_sleeve_dirs[folder] / "state.json")
        assert len(st["positions"]) == 1
        assert st["free_cash_usd"] <= 0.10 * st["equity_usd"] + 1.0
        assert st.get("swept_treasury_usd", 0.0) > 0.40 * st["equity_usd"]
        assert st.get("in_centralized_treasury") is False
        assert st.get("cum_idle_yield_usd", 0.0) > 0.0


def test_f4_signal_pullback_from_centralized_treasury_funds_entry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        idle_cash_lending_apr_pct=5.5,
    )
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=0.0)}
    r1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=2.0)},
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    st1 = r1["state"]
    assert st1.get("in_centralized_treasury") is True
    swept_1 = st1.get("swept_treasury_usd", 0.0)
    assert swept_1 > 45_000.0

    r2 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    st2 = r2["state"]
    assert "ETH" in st2["positions"]
    assert st2.get("swept_treasury_usd", swept_1) < swept_1
    assert st2.get("capital_pullback_on_signal") is True
    assert st2.get("in_centralized_treasury") is False


def test_f4_exit_to_zero_positions_sweeps_capital_back_to_treasury(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        enable_treasury_auto_sweep=True,
        idle_cash_lending_apr_pct=5.5,
        exit_z=0.10,
        min_tp_cost_mult=0.0,
    )
    c_open_a, c_open_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=21)
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_open_a, "BTC": c_open_b},
        live_marks={"ETH": c_open_a[-1], "BTC": c_open_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    st1 = r1["state"]
    assert len(st1["positions"]) == 1
    assert st1.get("in_centralized_treasury") is False
    swept_1 = st1.get("swept_treasury_usd", 0.0)

    c_flat_a, c_flat_b = h.make_cointegrated_candles(n_bars=90, shock_z=0.0, seed=21)
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_flat_a, "BTC": c_flat_b},
        live_marks={"ETH": c_flat_a[-1], "BTC": c_flat_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    st2 = r2["state"]
    assert len(st2["positions"]) == 0
    assert st2.get("in_centralized_treasury") is True
    assert st2.get("swept_treasury_usd", 0.0) > swept_1
    assert st2["free_cash_usd"] <= 0.10 * st2["equity_usd"]


def test_f4_autopilot_reads_swept_treasury_without_double_counting_yield(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "cross_dex_paper",
        equity_usd=50_000.0,
        starting_capital_usd=50_000.0,
        positions={},
        free_cash_usd=0.0,
        swept_treasury_usd=50_000.0,
        pooled_treasury_usd=50_000.0,
        in_centralized_treasury=True,
        cum_idle_yield_usd=25.0,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        starting_capital_usd=100_000.0,
        positions={"ETH": {"notional": 30_000.0}},
        free_cash_usd=10_000.0,
        swept_treasury_usd=60_000.0,
        pooled_treasury_usd=60_000.0,
        in_centralized_treasury=False,
        cum_idle_yield_usd=40.0,
        base_ts_ms=e2e_base_now_ms,
    )
    metrics = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert metrics["cross_dex_paper"]["equity_usd"] == 50_000.0
    assert metrics["cross_dex_paper"]["in_centralized_treasury"] is True

    cfg = ap.AutopilotConfig(min_tick_spacing_min=0.0)
    ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=e2e_daily_closes)
    r2 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * HOUR_MS,
        daily_closes=e2e_daily_closes,
    )
    st = r2["state"]
    assert abs(st["gross_equity_usd"] - st["starting_capital_usd"]) < 0.02 * st["starting_capital_usd"]


# ===========================================================================
# F5: Boros TTM & Spread Gate + Hold-to-Expiry (5 tests)
# ===========================================================================


def test_f5_qualifying_ttm_and_wide_spread_opens_short_yu(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=201,
                days_to_maturity=28.0,
                best_bid_apr_pct=18.0,
                best_ask_apr_pct=18.5,
                floating_apr_pct=6.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res = bp.run_boros_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_boros_paper"],
        now_ms=e2e_base_now_ms,
        snapshot=snap,
    )
    st = res["state"]
    assert len(st["positions"]) == 1
    pos = next(iter(st["positions"].values()))
    assert pos["side"] == "short_yu"
    assert pos["entry_fixed_apr_pct"] == 18.0


def test_f5_breakeven_exceeding_25pct_ttm_is_rejected(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    # 14d TTM: hurdle = 5.484%, edge = 16.0 - 8.0 = 8.0% (>= hurdle and >= 4.0% spread),
    # while breakeven_days = (19 bps / 100 / 8.0%) * 365 = 8.67d > 0.25 * 14.0 = 3.5d.
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=202,
                days_to_maturity=14.0,
                best_bid_apr_pct=16.0,
                best_ask_apr_pct=16.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    cfg = h.build_config_if_supported(
        bp.BorosPaperConfig,
        max_breakeven_ttm_ratio=0.25,
    )
    res = bp.run_boros_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_boros_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        snapshot=snap,
    )
    assert len(res["state"]["positions"]) == 0
    assert res["tick"]["opened_count"] == 0


def test_f5_spread_below_4pct_is_rejected_even_on_long_ttm(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=203,
                days_to_maturity=90.0,
                best_bid_apr_pct=11.5,
                best_ask_apr_pct=12.0,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res = bp.run_boros_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_boros_paper"],
        now_ms=e2e_base_now_ms,
        snapshot=snap,
    )
    assert len(res["state"]["positions"]) == 0
    assert res["tick"]["opened_count"] == 0


def test_f5_long_yu_qualifies_with_float_minus_ask_ge_4pct(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=204,
                days_to_maturity=42.0,
                best_bid_apr_pct=3.5,
                best_ask_apr_pct=4.0,
                floating_apr_pct=16.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res = bp.run_boros_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_boros_paper"],
        now_ms=e2e_base_now_ms,
        snapshot=snap,
    )
    st = res["state"]
    assert len(st["positions"]) == 1
    pos = next(iter(st["positions"].values()))
    assert pos["side"] == "long_yu"
    assert pos["entry_fixed_apr_pct"] == 4.0


def test_f5_hold_locked_yu_through_transient_float_spike_to_expiry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    s_dir = e2e_sleeve_dirs["hl_boros_paper"]
    snap1 = h.make_boros_snapshot(
        [h.make_boros_market(market_id=205, days_to_maturity=28.0, best_bid_apr_pct=18.0, best_ask_apr_pct=18.5, floating_apr_pct=6.0)],
        observed_at_ms=e2e_base_now_ms,
    )
    r1 = bp.run_boros_paper_tick(state_dir=s_dir, now_ms=e2e_base_now_ms, snapshot=snap1)
    assert len(r1["state"]["positions"]) == 1

    for idx, ttm in ((1, 27.8), (2, 27.6)):
        ts = e2e_base_now_ms + idx * 4 * HOUR_MS
        snap_spike = h.make_boros_snapshot(
            [h.make_boros_market(market_id=205, days_to_maturity=ttm, best_bid_apr_pct=18.0, best_ask_apr_pct=18.5, floating_apr_pct=20.5)],
            observed_at_ms=ts,
        )
        r_hold = bp.run_boros_paper_tick(state_dir=s_dir, now_ms=ts, snapshot=snap_spike)
        assert len(r_hold["state"]["positions"]) == 1

    ts_exp = e2e_base_now_ms + 12 * HOUR_MS
    snap_exp = h.make_boros_snapshot(
        [h.make_boros_market(market_id=205, days_to_maturity=0.0, best_bid_apr_pct=18.0, best_ask_apr_pct=18.5, floating_apr_pct=6.0)],
        observed_at_ms=ts_exp,
    )
    r_exp = bp.run_boros_paper_tick(state_dir=s_dir, now_ms=ts_exp, snapshot=snap_exp)
    assert len(r_exp["state"]["positions"]) == 0
    assert r_exp["state"]["closed_trades_count"] == 1


# ===========================================================================
# F6: HIP-3 Oracle Divergence Block (> 5.0 bps, exempting SKHX/AAOI/UNITREE/TTWO) (6 tests)
# ===========================================================================


def test_f6_non_exempt_pair_with_oracle_div_le_5bps_enters(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    short_m, long_m = h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, oracle_div_bps=3.0, growth_mode=True)
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h in (0, 1):
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[short_m, long_m],
            book_fetcher=e2e_book_fetcher,
        )
    assert "NVDA" in res["state"]["positions"]
    assert res["tick"]["opened_count"] == 1


def test_f6_non_exempt_pair_with_oracle_div_gt_5bps_is_blocked(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    short_m, long_m = h.make_hip3_market_pair("NVDA", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=8.0, growth_mode=True)
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h in (0, 1):
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[short_m, long_m],
            book_fetcher=e2e_book_fetcher,
        )
    assert "NVDA" not in res["state"]["positions"]
    assert len(res["state"]["positions"]) == 0


def test_f6_exempt_skhx_with_oracle_div_gt_5bps_is_allowed(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    short_m, long_m = h.make_hip3_market_pair("SKHX", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=9.5, growth_mode=True)
    bf = h.make_book_fetcher({"xyz:SKHX": h.make_l2_book(120.0, spread_bps=2.0), "io:SKHX": h.make_l2_book(120.0, spread_bps=2.0)})
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h in (0, 1):
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[short_m, long_m],
            book_fetcher=bf,
        )
    assert "SKHX" in res["state"]["positions"]


def test_f6_exempt_aaoi_unitree_ttwo_with_oracle_div_gt_5bps_allowed(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    markets: list[hip3_arb.Hip3BuilderMarket] = []
    books: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    for sym in ("AAOI", "UNITREE", "TTWO"):
        sm, lm = h.make_hip3_market_pair(sym, short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=8.5, growth_mode=True)
        markets.extend([sm, lm])
        books[f"xyz:{sym}"] = h.make_l2_book(120.0, spread_bps=2.0)
        books[f"io:{sym}"] = h.make_l2_book(120.0, spread_bps=2.0)
    bf = h.make_book_fetcher(books)
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h in (0, 1):
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=markets,
            book_fetcher=bf,
        )
    assert {"AAOI", "UNITREE", "TTWO"}.issubset(res["state"]["positions"].keys())


def test_f6_mixed_universe_blocks_non_exempt_and_opens_exempt_only(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    nv_s, nv_l = h.make_hip3_market_pair("NVDA", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=7.5, growth_mode=True)
    ap_s, ap_l = h.make_hip3_market_pair("AAPL", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=6.5, growth_mode=True)
    tt_s, tt_l = h.make_hip3_market_pair("TTWO", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=8.0, growth_mode=True)
    bf = h.make_book_fetcher(
        {
            f"{dex}:{sym}": h.make_l2_book(120.0, spread_bps=2.0)
            for sym in ("NVDA", "AAPL", "TTWO")
            for dex in ("xyz", "io")
        }
    )
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h in (0, 1):
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[nv_s, nv_l, ap_s, ap_l, tt_s, tt_l],
            book_fetcher=bf,
        )
    assert "TTWO" in res["state"]["positions"]
    assert "NVDA" not in res["state"]["positions"]
    assert "AAPL" not in res["state"]["positions"]


def test_f6_median_oracle_div_gt_5bps_across_ticks_blocks_entry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5, block_off_hours_entries=False)
    for dt_h, div_bps in ((0, 9.0), (1, 9.0), (2, 4.5), (3, 4.5)):
        sm, lm = h.make_hip3_market_pair("NVDA", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=div_bps, growth_mode=True)
        res = h3p.run_hip3_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[sm, lm],
            book_fetcher=e2e_book_fetcher,
        )
    assert "NVDA" not in res["state"]["positions"]
    recent = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "NVDA" and r.get("reason_raw") == "oracle_div_median" for r in recent)


# ===========================================================================
# F7: Carry Asymmetric Exit Hysteresis (6 tests)
# ===========================================================================


def test_f7_spot_perp_holds_through_zero_and_minus_5pct_apr(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        min_hold_hours_before_soft_exit=16.0,
    )
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    for dt_h, apr in ((24, 0.0), (28, -5.0)):
        res = spa.run_spot_perp_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=apr)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
        assert "ETH" in res["state"]["positions"]
        assert res["state"]["closed_positions_count"] == 0


def test_f7_cross_dex_holds_mild_negative_when_hold_loss_lt_exit_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        min_hold_hours_before_soft_exit=12.0,
    )
    s_dir = e2e_sleeve_dirs["hl_cross_dex_paper"]
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)},
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    for dt_h in (16, 20):
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=1.0)},
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
        assert "ETH" in res["state"]["positions"]
        assert res["state"]["closed_pairs_count"] == 0


def test_f7_cex_dex_exits_when_ewma_6_12h_breaches_minus_15_to_25pct(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        min_hold_hours_before_soft_exit=8.0,
    )
    s_dir = e2e_sleeve_dirs["hl_cex_dex_paper"]
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    cdp.run_cex_dex_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=125.0)},
        cex_quotes_by_venue=cex_q,
        book_fetcher=e2e_book_fetcher,
    )
    all_trades: list[dict[str, Any]] = []
    for dt_h in (12, 16, 20):
        res = cdp.run_cex_dex_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-20.0)},
            cex_quotes_by_venue=cex_q,
            book_fetcher=e2e_book_fetcher,
        )
        all_trades.extend(res["trades_this_tick"])
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["closed_pairs_count"] >= 1
    assert any(tr.get("action") == "CLOSE" for tr in all_trades)


def test_f7_hip3_single_tick_minus_25pct_does_not_hard_flip_exit(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        min_clean_streak=2,
        min_streak_spacing_hours=0.5,
        block_off_hours_entries=False,
    )
    s_dir = e2e_sleeve_dirs["hl_hip3_paper"]
    sm_pos, lm_pos = h.make_hip3_market_pair("NVDA", short_apr_pct=55.0, long_apr_pct=5.0, oracle_div_bps=1.0, growth_mode=True)
    h3p.run_hip3_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=[sm_pos, lm_pos], book_fetcher=e2e_book_fetcher)
    r_open = h3p.run_hip3_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + HOUR_MS, markets=[sm_pos, lm_pos], book_fetcher=e2e_book_fetcher)
    assert "NVDA" in r_open["state"]["positions"]

    sm_neg, lm_neg = h.make_hip3_market_pair("NVDA", short_apr_pct=5.0, long_apr_pct=30.0, oracle_div_bps=1.0, growth_mode=True)
    r_flip = h3p.run_hip3_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 5 * HOUR_MS,
        markets=[sm_neg, lm_neg],
        book_fetcher=e2e_book_fetcher,
    )
    assert "NVDA" in r_flip["state"]["positions"]
    assert r_flip["state"]["closed_pairs_count"] == 0


def test_f7_spot_perp_exits_on_consecutive_lt_minus_20pct_or_extreme_hard_flip(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(spa.SpotPerpPaperConfig, min_clean_streak=1, enforce_settlement_window=False)
    dir_a = e2e_sleeve_dirs["hl_spot_perp_paper"] / "subcase_a"
    dir_b = e2e_sleeve_dirs["hl_spot_perp_paper"] / "subcase_b"

    spa.run_spot_perp_paper_tick(
        state_dir=dir_a,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    for dt_h in (4, 8, 12):
        res_a = spa.run_spot_perp_paper_tick(
            state_dir=dir_a,
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-25.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
    assert "ETH" not in res_a["state"]["positions"]
    assert res_a["state"]["closed_positions_count"] == 1

    spa.run_spot_perp_paper_tick(
        state_dir=dir_b,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    res_b = spa.run_spot_perp_paper_tick(
        state_dir=dir_b,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-65.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in res_b["state"]["positions"]
    assert res_b["state"]["closed_positions_count"] == 1


def test_f7_cost_aware_exit_fires_when_expected_hold_loss_exceeds_exit_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_maker_fees=True,
        min_hold_hours_before_soft_exit=4.0,
        payback_bleed_exit_cost_ratio=1.0,
    )
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    # -6.0% APR: 24h expected holding loss (~1.64 bps) < ALO exit cost (~3.0 bps) -> holds
    res_hold = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 6 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-6.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" in res_hold["state"]["positions"]
    assert res_hold["state"]["closed_positions_count"] == 0

    # -12.0% APR (strictly above hard_flip=-20% and ewma_exit=-20%):
    # 24h expected holding loss (~3.29 bps) > ALO exit cost (~3.0 bps) -> funding_decay exit
    for dt_h in (10, 14):
        res = spa.run_spot_perp_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + dt_h * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-12.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["closed_positions_count"] == 1
    assert any(
        tr.get("action") == "CLOSE" and str(tr.get("reason", "")).startswith("funding_decay(")
        for tr in res["trades_this_tick"]
    )


# ===========================================================================
# F8: Carry Half-Life / Breakeven Gate (Expected_Half_Life / Breakeven_Hours >= 2.5) (5 tests)
# ===========================================================================


def test_f8_spot_perp_persistent_spread_ratio_ge_2_5_enters(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(spa.SpotPerpPaperConfig, min_clean_streak=2, enforce_settlement_window=False)
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    for idx in range(4):
        res = spa.run_spot_perp_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=40.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
    assert "ETH" in res["state"]["positions"]


def test_f8_spot_perp_fast_decaying_spread_ratio_lt_2_5_rejected(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=8.0),
            "@151": h.make_l2_book(2500.0, spread_bps=8.0),
        }
    )
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
    )
    # 12-hour decaying funding history (~3h half-life) with 8 bps book -> ratio < 2.5
    fast_decay_hist = [60.0 * (0.5 ** (i / 3.0)) / 100.0 / 8760.0 for i in range(12)]
    mkt = h.make_spot_perp_market("ETH", funding_apr_pct=18.0)
    mkt["funding_history"] = fast_decay_hist
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[mkt],
        book_fetcher=bf,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]


def test_f8_cross_dex_ratio_ge_2_5_enters_while_low_ratio_rejected(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "SOL": h.make_l2_book(150.0, spread_bps=2.0),
        }
    )
    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=6,
        enable_extended=False,
        min_half_life_to_breakeven_ratio=2.5,
    )
    s_dir = e2e_sleeve_dirs["hl_cross_dex_paper"]
    for idx, sol_apr in enumerate((130.0, 95.0, 72.0, 56.0, 44.0, 38.0)):
        hl_q = {
            "ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=53.0),
            "SOL": h.make_dex_quote("hyperliquid", "SOL", mark_px=150.0, funding_apr_pct=sol_apr),
        }
        lt_q = {
            "ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0),
            "SOL": h.make_dex_quote("lighter", "SOL", mark_px=150.0, funding_apr_pct=5.0),
        }
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=bf,
        )
    assert "ETH" in res["state"]["positions"]
    assert "SOL" not in res["state"]["positions"]
    recent = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "SOL" and r.get("reason_raw") == "half_life_gate" for r in recent)
    assert "l2_slippage" not in (res["state"].get("gate_rejections") or {})


def test_f8_cex_dex_short_half_life_high_breakeven_rejected(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0)})
    cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=6,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        min_half_life_to_breakeven_ratio=2.5,
    )
    s_dir = e2e_sleeve_dirs["hl_cex_dex_paper"]
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    for idx, hl_apr in enumerate((250.0, 185.0, 140.0, 112.0, 94.0, 85.0)):
        res = cdp.run_cex_dex_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=hl_apr)},
            cex_quotes_by_venue=cex_q,
            book_fetcher=bf,
        )
    assert "ETH" not in res["state"]["positions"]
    recent = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "ETH" and r.get("reason_raw") == "half_life_gate" for r in recent)
    assert "l2_slippage" not in (res["state"].get("gate_rejections") or {})


def test_f8_hip3_growth_mode_low_breakeven_passes_ratio_gate(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    sm, lm = h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, oracle_div_bps=1.0, growth_mode=True)
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        min_clean_streak=2,
        block_off_hours_entries=False,
        use_taker_fees=False,
    )
    s_dir = e2e_sleeve_dirs["hl_hip3_paper"]
    for idx in range(3):
        res = h3p.run_hip3_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            markets=[sm, lm],
            book_fetcher=e2e_book_fetcher,
        )
    assert "NVDA" in res["state"]["positions"]


# ===========================================================================
# F9: Cross-DEX / CEX-DEX Entry APR (>= 20-25%) & Breakeven Gate (5 tests)
# ===========================================================================


def test_f9_cross_dex_blocks_entry_apr_16pct_below_20_25pct_gate(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = xdp.CrossDexPaperConfig(enable_extended=False)
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=21.0)}
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    for idx in range(2):
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
    assert "ETH" not in res["state"]["positions"]


def test_f9_cex_dex_blocks_entry_apr_16pct_below_20_25pct_gate(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = cdp.CexDexPaperConfig()
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=21.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    for idx in range(2):
        res = cdp.run_cex_dex_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes=hl_q,
            cex_quotes_by_venue=cex_q,
            book_fetcher=e2e_book_fetcher,
        )
    assert "ETH" not in res["state"]["positions"]


def test_f9_cross_dex_maker_blocks_breakeven_gt_24h(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0)})
    cfg = xdp.CrossDexPaperConfig(
        use_hl_maker_fee=True,
        use_passive_alo=True,
        enable_extended=True,
        streak_relaxed_max_breakeven_hours=24.0,
    )
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=38.0)}
    ext_q = {"ETH": h.make_dex_quote("extended", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    for idx in range(2):
        res = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes=hl_q,
            lighter_quotes={},
            extended_quotes=ext_q,
            book_fetcher=bf,
        )
    assert "ETH" not in res["state"]["positions"]
    recent = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "ETH" and r.get("reason_raw") == "payback_gate" for r in recent)
    assert "basis_gate" not in (res["state"].get("gate_rejections") or {})


def test_f9_cex_dex_taker_blocks_breakeven_gt_36h(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0)})
    cfg = cdp.CexDexPaperConfig(use_maker_fees=False, use_hl_maker_fee=False, use_passive_alo=False)
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    for idx in range(2):
        res = cdp.run_cex_dex_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * 4 * HOUR_MS,
            hl_quotes=hl_q,
            cex_quotes_by_venue=cex_q,
            book_fetcher=bf,
        )
    assert "ETH" not in res["state"]["positions"]
    recent = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "ETH" and r.get("reason_raw") == "payback_gate" for r in recent)
    assert "basis_gate" not in (res["state"].get("gate_rejections") or {})


def test_f9_cross_dex_and_cex_dex_enter_when_apr_ge_25pct_and_be_le_24h(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    hl_q_xdp = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=43.0)}
    hl_q_cdp = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=125.0)}
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    xdp_cfg = xdp.CrossDexPaperConfig(use_hl_maker_fee=True, enable_extended=False)
    cdp_cfg = cdp.CexDexPaperConfig()

    for idx in range(2):
        ts = e2e_base_now_ms + idx * 4 * HOUR_MS
        r_xdp = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
            cfg=xdp_cfg,
            now_ms=ts,
            hl_quotes=hl_q_xdp,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
        r_cdp = cdp.run_cex_dex_paper_tick(
            state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
            cfg=cdp_cfg,
            now_ms=ts,
            hl_quotes=hl_q_cdp,
            cex_quotes_by_venue=cex_q,
            book_fetcher=e2e_book_fetcher,
        )
    assert "ETH" in r_xdp["state"]["positions"]
    assert "ETH" in r_cdp["state"]["positions"]


# ===========================================================================
# F10: Spot+Perp Pre-Settlement EWMA Filter (< 45 min before :00) (5 tests)
# ===========================================================================


def test_f10_post_settlement_whipsaw_minute_05_is_blocked(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    ts_ms = e2e_base_now_ms - 10 * 60_000  # :05 UTC
    cfg = spa.SpotPerpPaperConfig(enforce_settlement_window=True, min_clean_streak=1)
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=ts_ms,
        markets=h.make_spot_perp_markets(),
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]
    assert len(res["state"]["positions"]) == 0


def test_f10_exact_45m_before_settlement_minute_15_allows_entry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enforce_settlement_window=True, min_clean_streak=1)
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=h.make_spot_perp_markets(),
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" in res["state"]["positions"]
    assert len(res["state"]["positions"]) >= 1


def test_f10_lt_45m_before_settlement_without_ewma_blocks_fresh_spike(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    ts_ms = e2e_base_now_ms + 20 * 60_000  # :35 UTC (25m before :00)
    cfg = spa.SpotPerpPaperConfig(enforce_settlement_window=True, min_clean_streak=1)
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=ts_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]
    assert len(res["state"]["positions"]) == 0


def test_f10_lt_45m_before_settlement_with_confirmed_4_6h_ewma_allows_entry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(
        enforce_settlement_window=True,
        min_clean_streak=2,
        min_streak_spacing_hours=0.5,
    )
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    base_50 = e2e_base_now_ms + 35 * 60_000  # :50 UTC (10m before :00)
    for idx in range(5):
        res = spa.run_spot_perp_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=base_50 + idx * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=32.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
    assert "ETH" in res["state"]["positions"]


def test_f10_lt_45m_before_settlement_with_unconfirmed_ewma_blocks_entry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enforce_settlement_window=True, min_clean_streak=1)
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    for idx in range(4):
        spa.run_spot_perp_paper_tick(
            state_dir=s_dir,
            cfg=cfg,
            now_ms=e2e_base_now_ms + idx * HOUR_MS,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=2.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(12.0, 100_000_000.0),
        )
    res = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS + 25 * 60_000,  # :40 UTC (20m before :00)
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=20.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]


# ===========================================================================
# F11: Carry Post-Only Maker (ALO) Execution Pricing & Routing (6 tests)
# ===========================================================================


def test_f11_passive_execution_quote_alo_non_crossing_buy_and_sell() -> None:
    book = h.make_l2_book(2500.0, spread_bps=4.0)
    best_bid = book[0][0][0]
    best_ask = book[1][0][0]
    spec = h.make_asset_spec("ETH", sz_decimals=3)

    q_buy = mm_as.compute_passive_execution_quote(
        "ETH", "buy", l2_book=book, spec=spec, notional_usd=5_000.0, urgency=0.5
    )
    q_sell = mm_as.compute_passive_execution_quote(
        "ETH", "sell", l2_book=book, spec=spec, notional_usd=5_000.0, urgency=0.5
    )

    for q in (q_buy, q_sell):
        assert isinstance(q, mm_as.PassiveLegExecutionQuote)
        assert q.tif == "Alo"
        assert q.post_only_safe is True
        assert q.used_fallback is False
        assert q.effective_cost_bps <= q.maker_fee_bps + 1e-6
        assert q.sz > 0.0
    assert q_buy.limit_px < best_ask
    assert q_sell.limit_px > best_bid


def test_f11_spot_perp_carry_alo_maker_entry_and_exit_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    maker_dir = e2e_sleeve_dirs["hl_spot_perp_paper"] / "maker"
    taker_dir = e2e_sleeve_dirs["hl_spot_perp_paper"] / "taker"
    cfg_m = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_maker_fees=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
        emergency_flip_apr_pct=-40.0,
        use_alo_maker_execution=True,
    )
    cfg_t = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_maker_fees=False,
        min_clean_streak=1,
        enforce_settlement_window=False,
        emergency_flip_apr_pct=-40.0,
        use_alo_maker_execution=False,
    )

    r_m1 = spa.run_spot_perp_paper_tick(
        state_dir=maker_dir,
        cfg=cfg_m,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=32.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    r_t1 = spa.run_spot_perp_paper_tick(
        state_dir=taker_dir,
        cfg=cfg_t,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=32.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" in r_m1["state"]["positions"]
    assert "ETH" in r_t1["state"]["positions"]
    m_pos = r_m1["state"]["positions"]["ETH"]
    assert m_pos["execution_mode"] == "ALO"
    assert m_pos["tif"] == "Alo"
    assert m_pos["alo_post_only_safe"] is True
    assert r_t1["state"]["positions"]["ETH"]["tif"] == "Ioc"
    assert r_m1["trades_this_tick"][0]["tif"] == "Alo"
    assert r_m1["trades_this_tick"][0]["alo_post_only_safe"] is True
    assert m_pos["entry_cost_usd"] < r_t1["state"]["positions"]["ETH"]["entry_cost_usd"]

    r_m2 = spa.run_spot_perp_paper_tick(
        state_dir=maker_dir,
        cfg=cfg_m,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    r_t2 = spa.run_spot_perp_paper_tick(
        state_dir=taker_dir,
        cfg=cfg_t,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in r_m2["state"]["positions"]
    assert r_m2["state"]["closed_positions_count"] == 1
    assert r_m2["trades_this_tick"][0]["tif"] == "Alo"
    assert r_m2["trades_this_tick"][0]["alo_post_only_safe"] is True
    assert r_m2["state"]["cum_costs_usd"] < r_t2["state"]["cum_costs_usd"]


def test_f11_cross_dex_carry_hl_alo_maker_routing(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    maker_dir = e2e_sleeve_dirs["hl_cross_dex_paper"] / "maker"
    taker_dir = e2e_sleeve_dirs["hl_cross_dex_paper"] / "taker"
    cfg_m = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        use_hl_maker_fee=True,
        min_persistence_ticks=1,
        enable_extended=False,
        entry_apr_pct=30.0,
        use_passive_alo=True,
    )
    cfg_t = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        use_hl_maker_fee=False,
        min_persistence_ticks=1,
        enable_extended=False,
        entry_apr_pct=30.0,
        use_passive_alo=False,
    )
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    hl_open = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)}
    hl_close = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-65.0)}

    r_m1 = xdp.run_cross_dex_paper_tick(
        None, state_dir=maker_dir, cfg=cfg_m, now_ms=e2e_base_now_ms, hl_quotes=hl_open, lighter_quotes=lt_q, extended_quotes={}, book_fetcher=e2e_book_fetcher  # type: ignore[arg-type]
    )
    r_t1 = xdp.run_cross_dex_paper_tick(
        None, state_dir=taker_dir, cfg=cfg_t, now_ms=e2e_base_now_ms, hl_quotes=hl_open, lighter_quotes=lt_q, extended_quotes={}, book_fetcher=e2e_book_fetcher  # type: ignore[arg-type]
    )
    assert r_m1["state"]["positions"]["ETH"]["execution_tif"] == "Alo"
    assert r_m1["state"]["positions"]["ETH"]["post_only_safe"] is True
    assert r_t1["state"]["positions"]["ETH"]["execution_tif"] == "Ioc"
    assert r_m1["trades"][0]["execution_tif"] == "Alo"
    assert r_m1["trades"][0]["post_only_safe"] is True
    assert r_m1["state"]["positions"]["ETH"]["entry_cost_usd"] < r_t1["state"]["positions"]["ETH"]["entry_cost_usd"]

    r_m2 = xdp.run_cross_dex_paper_tick(
        None, state_dir=maker_dir, cfg=cfg_m, now_ms=e2e_base_now_ms + 4 * HOUR_MS, hl_quotes=hl_close, lighter_quotes=lt_q, extended_quotes={}, book_fetcher=e2e_book_fetcher  # type: ignore[arg-type]
    )
    assert "ETH" not in r_m2["state"]["positions"]
    assert r_m2["state"]["closed_pairs_count"] == 1
    assert r_m2["trades"][0]["execution_tif"] == "Alo"
    assert r_m2["trades"][0]["post_only_safe"] is True


def test_f11_cex_dex_carry_hl_alo_maker_with_cex_hedge(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    maker_dir = e2e_sleeve_dirs["hl_cex_dex_paper"] / "maker"
    taker_dir = e2e_sleeve_dirs["hl_cex_dex_paper"] / "taker"
    cfg_m = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        use_hl_maker_fee=True,
        min_persistence_ticks=1,
        entry_apr_pct=25.0,
        use_passive_alo=True,
    )
    cfg_t = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        use_hl_maker_fee=False,
        min_persistence_ticks=1,
        entry_apr_pct=25.0,
        use_passive_alo=False,
    )
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=155.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}

    r_m = cdp.run_cex_dex_paper_tick(
        state_dir=maker_dir, cfg=cfg_m, now_ms=e2e_base_now_ms, hl_quotes=hl_q, cex_quotes_by_venue=cex_q, book_fetcher=e2e_book_fetcher
    )
    r_t = cdp.run_cex_dex_paper_tick(
        state_dir=taker_dir, cfg=cfg_t, now_ms=e2e_base_now_ms, hl_quotes=hl_q, cex_quotes_by_venue=cex_q, book_fetcher=e2e_book_fetcher
    )
    assert "ETH" in r_m["state"]["positions"]
    assert "ETH" in r_t["state"]["positions"]
    assert r_m["state"]["positions"]["ETH"]["execution_tif"] == "Alo"
    assert r_m["state"]["positions"]["ETH"]["post_only_safe"] is True
    assert r_t["state"]["positions"]["ETH"]["execution_tif"] == "Ioc"
    assert r_m["trades_this_tick"][0]["execution_tif"] == "Alo"
    assert r_m["trades_this_tick"][0]["post_only_safe"] is True
    assert r_m["state"]["cum_costs_usd"] < r_t["state"]["cum_costs_usd"]


def test_f11_hip3_growth_mode_alo_maker_routing(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    maker_dir = e2e_sleeve_dirs["hl_hip3_paper"] / "maker"
    taker_dir = e2e_sleeve_dirs["hl_hip3_paper"] / "taker"
    sm, lm = h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, oracle_div_bps=1.0, growth_mode=True)
    cfg_m = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        use_taker_fees=False,
        use_passive_alo=True,
        require_growth_mode=True,
        min_clean_streak=1,
        block_off_hours_entries=False,
        entry_apr_pct=30.0,
    )
    cfg_t = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        use_taker_fees=True,
        use_passive_alo=False,
        require_growth_mode=True,
        min_clean_streak=1,
        block_off_hours_entries=False,
        entry_apr_pct=30.0,
    )
    r_m = h3p.run_hip3_paper_tick(
        state_dir=maker_dir, cfg=cfg_m, now_ms=e2e_base_now_ms, markets=[sm, lm], book_fetcher=e2e_book_fetcher
    )
    r_t = h3p.run_hip3_paper_tick(
        state_dir=taker_dir, cfg=cfg_t, now_ms=e2e_base_now_ms, markets=[sm, lm], book_fetcher=e2e_book_fetcher
    )
    assert "NVDA" in r_m["state"]["positions"]
    assert r_m["state"]["positions"]["NVDA"]["both_growth_mode"] is True
    assert r_m["state"]["positions"]["NVDA"]["execution_tif"] == "Alo"
    assert r_m["state"]["positions"]["NVDA"]["post_only_safe"] is True
    assert r_t["state"]["positions"]["NVDA"]["execution_tif"] == "Ioc"
    assert r_m["trades"][0]["execution_tif"] == "Alo"
    assert r_m["trades"][0]["post_only_safe"] is True
    assert r_m["state"]["positions"]["NVDA"]["entry_cost_usd"] < r_t["state"]["positions"]["NVDA"]["entry_cost_usd"]
    assert r_m["state"]["equity_usd"] > 0.0


def test_f11_passive_quote_l2_fallback_for_carry_legs() -> None:
    q = mm_as.compute_passive_execution_quote("ETH", "sell", mid_px=2500.0, notional_usd=5_000.0, growth_mode=False)
    assert q.used_fallback is True
    assert q.fallback_reason == "mid_px_fallback_no_l2"
    assert q.tif == "Alo"
    assert q.post_only_safe is True
    assert q.limit_px > 2500.0
    assert math.isfinite(q.sz) and q.sz > 0.0


# ===========================================================================
# F12: Stat-Arb ALO Maker, stop_z=3.0-3.2 + Filters, Vol-Sizing, TP |z|<=0.15 (6 tests)
# ===========================================================================


def test_f12_stat_arb_alo_maker_entry_and_cli_defaults(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    mod = h.load_script_module("run_hl_stat_arb_paper_tick")
    sig = inspect.signature(mod.main)
    assert float(_unwrap_default(sig.parameters["stop_z"].default)) <= 3.2
    assert float(_unwrap_default(sig.parameters["one_way_cost_bps"].default)) <= 2.0
    if "exit_z" in sig.parameters:
        assert float(_unwrap_default(sig.parameters["exit_z"].default)) <= 0.15

    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        one_way_cost_bps=1.5,
        use_alo_maker=True,
        stop_z=3.1,
        exit_z=0.10,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    res = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in res["state"]["positions"]
    pos = res["state"]["positions"]["ETH/BTC"]
    max_expected_cost = (pos["notional_a_usd"] + pos["notional_b_usd"]) * (2.0 / 1e4) + 1e-6
    assert res["state"]["cum_costs_usd"] <= max_expected_cost


def test_f12_stat_arb_tightened_stop_z_3_0_to_3_2(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        stop_z=3.1,
        exit_z=0.10,
        one_way_cost_bps=1.5,
        max_tick_nav_jump_pct=15.0,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=32)
    s_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    sa.run_stat_arb_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    c_stop_a, c_stop_b = h.make_cointegrated_candles(n_bars=90, shock_z=3.22, seed=32)
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + HOUR_MS,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_stop_a, "BTC": c_stop_b},
        live_marks={"ETH": c_stop_a[-1], "BTC": c_stop_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" not in res2["state"]["positions"]
    assert res2["state"]["closed_pairs_count"] == 1
    assert res2["trades_this_tick"][0]["reason"].startswith("stop_z")


def test_f12_stat_arb_cointegration_break_filter(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        enable_stationarity_filter=True,
        max_adf_tstat=-2.86,
        max_hurst=0.45,
        stationarity_min_reversion_prob=0.50,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    d_a, d_b = h.make_divergent_candles(n_bars=90, drift_per_bar=0.008, seed=42)
    d_a[-1] = round(d_a[-1] * 1.15, 6)
    res = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"), ("SOL", "SUI")),
        candle_closes={"ETH": c_a, "BTC": c_b, "SOL": d_a, "SUI": d_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1], "SOL": d_a[-1], "SUI": d_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0, "SOL": 0.0, "SUI": 0.0},
    )
    assert "ETH/BTC" in res["state"]["positions"]
    assert "SOL/SUI" not in res["state"]["positions"]
    recent_syms = {r.get("symbol") for r in (res["state"].get("recent_gate_rejections") or [])}
    assert "SOL/SUI" in recent_syms or bool(res["state"].get("gate_rejections"))


def test_f12_stat_arb_rolling_vol_jump_filter(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        enable_stationarity_filter=True,
        stationarity_min_reversion_prob=0.50,
        enable_vol_jump_exit=True,
        vol_jump_exit_mult=2.5,
        one_way_cost_bps=1.5,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    v_a, v_b = _make_vol_jump_candles(n_bars=90, shock_z=2.4, seed=99)
    res = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"), ("AVAX", "LINK")),
        candle_closes={"ETH": c_a, "BTC": c_b, "AVAX": v_a, "LINK": v_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1], "AVAX": v_a[-1], "LINK": v_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0, "AVAX": 0.0, "LINK": 0.0},
    )
    assert "ETH/BTC" in res["state"]["positions"]
    assert "AVAX/LINK" not in res["state"]["positions"]


def test_f12_stat_arb_volatility_scaled_sizing(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        enable_vol_scaled_sizing=True,
        slot_equity_frac=0.12,
        one_way_cost_bps=1.5,
    )
    low_a, low_b = _make_vol_jump_candles(n_bars=90, calm_bars=89, calm_std=0.002, jump_std=0.002, shock_z=2.3, seed=41)
    high_a, high_b = _make_vol_jump_candles(n_bars=90, calm_bars=89, calm_std=0.015, jump_std=0.015, shock_z=2.3, seed=41)

    r_low = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"] / "low_vol",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": low_a, "BTC": low_b},
        live_marks={"ETH": low_a[-1], "BTC": low_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    r_high = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"] / "high_vol",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": high_a, "BTC": high_b},
        live_marks={"ETH": high_a[-1], "BTC": high_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    p_low = r_low["state"]["positions"]["ETH/BTC"]
    p_high = r_high["state"]["positions"]["ETH/BTC"]
    gross_low = p_low["notional_a_usd"] + p_low["notional_b_usd"]
    gross_high = p_high["notional_a_usd"] + p_high["notional_b_usd"]
    assert gross_high < gross_low


def test_f12_stat_arb_tp_near_zero_and_gross_gt_2x_rt_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        exit_z=0.10,
        stop_z=3.1,
        one_way_cost_bps=1.5,
        min_tp_cost_mult=2.0,
    )
    s_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    c1_a, c1_b = h.make_cointegrated_candles(n_bars=90, shock_z=-2.3, seed=55)
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c1_a, "BTC": c1_b},
        live_marks={"ETH": c1_a[-1], "BTC": c1_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r1["state"]["positions"]

    c2_a, c2_b = h.make_cointegrated_candles(n_bars=90, shock_z=-0.35, seed=55)
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + HOUR_MS,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c2_a, "BTC": c2_b},
        live_marks={"ETH": c2_a[-1], "BTC": c2_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r2["state"]["positions"]

    c3_a, c3_b = h.make_cointegrated_candles(n_bars=90, shock_z=-0.05, seed=55)
    r3 = sa.run_stat_arb_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 2 * HOUR_MS,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c3_a, "BTC": c3_b},
        live_marks={"ETH": c3_a[-1], "BTC": c3_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" not in r3["state"]["positions"]
    assert r3["trades_this_tick"][0]["reason"].startswith("mean_reverted")
    assert r3["trades_this_tick"][0]["paid_back"] is True


# ===========================================================================
# F13: Testnet Executor Routing, -1.5% NAV Per-Coin SL, Whitelist & Security (6 tests)
# ===========================================================================


def test_f13_executor_routes_stat_arb_state_to_alo_orders(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    sa_path = h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=100_000.0,
        positions={"ETH/BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": 15_000.0, "notional_b_usd": 15_000.0}},
        base_ts_ms=e2e_base_now_ms,
    )
    weights = te.resolve_executor_target_weights(
        None, None, signal_source="stat_arb", stat_arb_state_json=sa_path
    )
    assert weights == pytest.approx({"ETH": 0.15, "BTC": -0.15})

    account = h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms)
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    res = te.execute_rebalance_cycle(
        account,
        weights,
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
        data_root=e2e_data_root,
        audit_log_path=e2e_data_root / "hl_testnet_audit.jsonl",
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
    )
    assert res["status"] == "ok"
    assert res["placed_count"] >= 2
    assert all(o["tif"] == "Alo" for o in res["orders"])
    assert abs(sum(weights.values())) < 1e-6


def test_f13_executor_routes_spot_perp_paper_default_path(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sp_path = h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={"ETH": {"base_symbol": "ETH", "perp_notional_usd": 20_000.0, "direction": "forward"}},
        base_ts_ms=e2e_base_now_ms,
    )
    assert not (e2e_data_root / "hl_spot_perp_arb").exists()

    weights = te.spot_perp_state_to_target_weights(sp_path)
    assert weights == pytest.approx({"ETH": -0.2})

    monkeypatch.delenv("HL_DATA_ROOT", raising=False)
    monkeypatch.delenv("HL_DATA_DIR", raising=False)
    now_ms = int(time.time() * 1000)

    def _testnet_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        rt = body.get("type")
        if rt in ("meta", "metaAndAssetCtxs"):
            meta_obj = {"universe": [{"name": "ETH", "szDecimals": 3, "maxLeverage": 25}]}
            if rt == "meta":
                return httpx.Response(200, json=meta_obj)
            return httpx.Response(
                200,
                json=[
                    meta_obj,
                    [
                        {
                            "markPx": "2500.0",
                            "midPx": "2500.0",
                            "oraclePx": "2500.0",
                            "funding": "0.00003",
                            "premium": "0.0",
                            "openInterest": "20000",
                            "dayNtlVlm": "150000000",
                        }
                    ],
                ],
            )
        if rt == "l2Book":
            coin = body.get("coin", "ETH")
            mid = 2500.0
            return httpx.Response(
                200,
                json={
                    "coin": coin,
                    "time": now_ms,
                    "levels": [
                        [{"px": str(mid * (1.0 - 0.0002 - i * 0.0002)), "sz": str(25_000.0 / mid), "n": 2} for i in range(5)],
                        [{"px": str(mid * (1.0 + 0.0002 + i * 0.0002)), "sz": str(25_000.0 / mid), "n": 2} for i in range(5)],
                    ],
                },
            )
        return httpx.Response(200, json={})

    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: orig_client(*args, **{**kwargs, "transport": httpx.MockTransport(_testnet_handler)}),
    )

    # The CLI enables the 59:30-00:30 UTC settlement ALO blackout (covered by its own tests in
    # test_yield_audit_p0_p2.py); pin it off so this routing test does not flake near the top of the hour.
    monkeypatch.setattr("hl_quant.hl_testnet_executor.is_funding_settlement_blackout", lambda *_a, **_k: False)
    r_exec = h.invoke_script_app(
        "run_hl_testnet_executor",
        ["--signal-source", "spot_perp"],
        monkeypatch=monkeypatch,
        root_dir=e2e_data_root.parent.parent,
    )
    assert r_exec.exit_code == 0, r_exec.output
    assert "hl_spot_perp_arb" not in r_exec.output
    payload = json.loads(r_exec.output)
    assert payload["mode"] == "testnet_dry_run"
    assert payload["status"] == "ok"
    assert payload["valid_target_coins"] == 1
    assert payload["target_weights"] == pytest.approx({"ETH": -0.2})
    assert payload["placed_count"] >= 1
    assert payload["sample_orders"]
    assert all(o["coin"] == "ETH" and o["side"] == "sell" and o["tif"] == "Alo" for o in payload["sample_orders"])

    monkeypatch.setenv("COLUMNS", "200")
    ex_mod = h.load_script_module("run_hl_testnet_executor")
    ex_sig = inspect.signature(ex_mod.main)
    assert "spot_perp_state_json" in ex_sig.parameters
    r_ex_help = h.invoke_script_app("run_hl_testnet_executor", ["--help"])
    assert r_ex_help.exit_code == 0
    assert "--spot-perp-state-json" in h.strip_ansi(r_ex_help.output)

    rp_mod = h.load_script_module("run_hl_testnet_risk_probe")
    rp_sig = inspect.signature(rp_mod.main)
    r_help = h.invoke_script_app("run_hl_testnet_risk_probe", ["--help"])
    assert r_help.exit_code == 0
    assert "hwm_state" in rp_sig.parameters
    assert "metamodel_state" in rp_sig.parameters


def test_f13_executor_composite_stat_arb_plus_spot_perp_routing(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    sp_path = h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={"ETH": {"base_symbol": "ETH", "perp_notional_usd": 20_000.0, "direction": "forward"}},
        base_ts_ms=e2e_base_now_ms,
    )
    sa_path = h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=100_000.0,
        positions={"ETH/BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": 15_000.0, "notional_b_usd": 15_000.0}},
        base_ts_ms=e2e_base_now_ms,
    )
    weights = te.resolve_executor_target_weights(
        None,
        None,
        signal_source="spot_perp+stat_arb",
        stat_arb_state_json=sa_path,
        spot_perp_state_json=sp_path,
    )
    assert weights == pytest.approx({"ETH": -0.05, "BTC": -0.15})

    account = h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms)
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    res = te.execute_rebalance_cycle(
        account,
        weights,
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(),
        data_root=e2e_data_root,
        audit_log_path=e2e_data_root / "hl_testnet_audit.jsonl",
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
    )
    assert res["status"] == "ok"
    assert all(o["tif"] == "Alo" for o in res["orders"])


def test_f13_executor_per_coin_stop_loss_1_5_pct_nav(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    account = h.make_account_snapshot(
        equity_usd=10_000.0,
        free_margin_usd=7_000.0,
        positions_sz={"ETH": 2.0, "BTC": -0.05},
        position_notional_usd={"ETH": 5_000.0, "BTC": 4_000.0},
        position_unrealized_pnl_usd={"ETH": -180.0, "BTC": 15.0},
        observed_at_ms=e2e_base_now_ms,
    )
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    res = te.execute_rebalance_cycle(
        account,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
        data_root=e2e_data_root,
        audit_log_path=e2e_data_root / "hl_testnet_audit.jsonl",
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
    )
    assert "ETH" in res["coin_stop_loss_triggered"]
    assert "BTC" not in res["coin_stop_loss_triggered"]
    eth_orders = [o for o in res["orders"] if o["coin"] == "ETH"]
    assert eth_orders and eth_orders[0]["side"] == "sell" and eth_orders[0]["reduce_only"] is True


def test_f13_executor_24h_vol_and_l2_depth_whitelist(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    account = h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms)
    meta = {
        "ETH": h.make_asset_spec("ETH", sz_decimals=3),
        "BTC": h.make_asset_spec("BTC", sz_decimals=4),
        "THINALT": h.make_asset_spec("THINALT", sz_decimals=1),
    }
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0, "THINALT": 5.0}, observed_ms=e2e_base_now_ms)
    depths = {"ETH": (50_000.0, 50_000.0), "BTC": (50_000.0, 50_000.0), "THINALT": (400.0, 400.0)}
    ctxs = {
        "ETH": {"day_ntl_vlm_usd": 150_000_000.0},
        "BTC": {"day_ntl_vlm_usd": 200_000_000.0},
        "THINALT": {"day_ntl_vlm_usd": 500_000.0},
    }
    limits = te.RiskLimits(
        min_entry_day_vol_usd=10_000_000.0,
        min_entry_top5_depth_usd=5_000.0,
        min_entry_depth_order_mult=2.0,
    )
    res = te.execute_rebalance_cycle(
        account,
        {"ETH": 0.15, "BTC": -0.15, "THINALT": 0.10},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=limits,
        data_root=e2e_data_root,
        audit_log_path=e2e_data_root / "hl_testnet_audit.jsonl",
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
        asset_ctxs=ctxs,
    )
    placed_coins = {o["coin"] for o in res["orders"]}
    assert "ETH" in placed_coins
    assert "BTC" in placed_coins
    assert "THINALT" not in placed_coins
    assert "THINALT" in res["thin_book_blocked_coins"]
    assert "THINALT" in res["toxic_asset_blocked_coins"]


def test_f13_executor_testnet_hard_pinning_and_circuit_breaker(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    assert cb.CircuitBreakerConfig().halt_on_autopilot_nav_guard is True
    h.assert_testnet_hard_pinned()
    h.assert_circuit_breaker_latches(e2e_data_root, now_ms=e2e_base_now_ms)
    with pytest.raises(ValueError):
        te.HyperliquidTestnetSDKAdapter(
            "0x" + "11" * 32,
            "0x19E7E376E7C213B7E7e7e46cc70A5dD086DAff2A",
            require_agent_wallet=True,
        )


# ===========================================================================
# F14: Spot+Perp Capital-Adjusted Hurdle Rate (5 tests)
# ===========================================================================


def test_f14_spot_perp_hurdle_accepts_above_reserve_plus_amortized_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=True,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=24.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert "ETH" in res["state"]["positions"]
    assert res["scan"]["opportunities"][0]["net_deposit_apr_pct"] == pytest.approx(16.0, abs=0.2)


def test_f14_spot_perp_hurdle_rejects_below_tier0_plus_amortized_cost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        entry_apr_pct=8.0,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=9.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.0, 100_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["gate_rejections"]


def test_f14_spot_perp_hurdle_uses_max_of_tier0_and_yield_stack_apr(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    h.write_state_json(
        e2e_data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "strategies": [
                {"strategy_id": "khype_loop", "net_deposit_apr_pct": 9.5, "liq_buffer_pct": 25.0}
            ],
        },
    )
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[
            h.make_spot_perp_market("SOL", funding_apr_pct=13.5),
            h.make_spot_perp_market("ETH", funding_apr_pct=27.0),
        ],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.0, 100_000_000.0),
        data_root=e2e_data_root,
    )
    assert "ETH" in res["state"]["positions"]
    assert "SOL" not in res["state"]["positions"]


def test_f14_spot_perp_higher_leverage_unlocks_borderline_hurdle(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=12.0)]
    cfg_1x = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=1.0,
        liquid_pair_perp_leverage=1.0,
        target_perp_leverage=1.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    cfg_35x = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        liquid_pair_perp_leverage=3.5,
        max_perp_leverage=4.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    r_1x = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "lev1",
        cfg=cfg_1x,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.79, 100_000_000.0),
    )
    r_35x = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "lev35",
        cfg=cfg_35x,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.79, 100_000_000.0),
    )
    assert "ETH" not in r_1x["state"]["positions"]
    assert "ETH" in r_35x["state"]["positions"]


def test_f14_spot_perp_amortized_rt_cost_maker_vs_taker_hurdle(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=12.0)]
    cfg_m = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_maker_fees=True,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    cfg_t = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_maker_fees=False,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_capital_adjusted_hurdle=True,
    )
    r_m = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "maker",
        cfg=cfg_m,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.79, 100_000_000.0),
    )
    r_t = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "taker",
        cfg=cfg_t,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(5.79, 100_000_000.0),
    )
    assert "ETH" in r_m["state"]["positions"]
    assert r_t["scan"]["opportunities"][0]["payback_hours"] > r_m["scan"]["opportunities"][0]["payback_hours"]


# ===========================================================================
# F15: Spot+Perp 3.5x-4.0x Leverage on BTC/ETH/SOL/HYPE + Auto Top-Up (5 tests)
# ===========================================================================


def test_f15_spot_perp_large_cap_3_5x_to_4_0x_leverage_deployment(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "BTC": h.make_l2_book(80_000.0, spread_bps=2.0),
            "@142": h.make_l2_book(80_000.0, spread_bps=2.0),
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "SOL": h.make_l2_book(150.0, spread_bps=2.0),
            "@156": h.make_l2_book(150.0, spread_bps=2.0),
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
            "ZEC": h.make_l2_book(40.0, spread_bps=2.0),
            "@ZEC": h.make_l2_book(40.0, spread_bps=2.0),
        }
    )
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.8,
        max_perp_leverage=4.0,
        mid_cap_perp_leverage=1.5,
        min_clean_streak=1,
        enforce_settlement_window=False,
        min_liq_distance_pct=15.0,
    )
    mkts = [
        h.make_spot_perp_market("BTC", spot_mid_px=80_000.0, perp_mark_px=80_010.0, perp_oracle_px=80_000.0, funding_apr_pct=30.0, max_leverage=25),
        h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.5, perp_oracle_px=2500.0, funding_apr_pct=30.0, max_leverage=25),
        h.make_spot_perp_market("SOL", spot_mid_px=150.0, perp_mark_px=150.03, perp_oracle_px=150.0, funding_apr_pct=30.0, max_leverage=25),
        h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.005, perp_oracle_px=20.0, funding_apr_pct=30.0, max_leverage=25),
        h.make_spot_perp_market("ZEC", spot_mid_px=40.0, perp_mark_px=40.01, perp_oracle_px=40.0, funding_apr_pct=30.0, max_leverage=10),
    ]
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=bf,
        hlp_summary=(12.0, 100_000_000.0),
    )
    pos = res["state"]["positions"]
    for major in ("BTC", "ETH", "SOL", "HYPE"):
        assert 3.5 <= pos[major]["effective_perp_leverage"] <= 4.1
    assert pos["ZEC"]["effective_perp_leverage"] < 2.0


def test_f15_spot_perp_safe_liq_buffer_preserved_at_high_leverage(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=4.0,
        max_perp_leverage=4.0,
        min_liq_distance_pct=15.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    mkts = [
        h.make_spot_perp_market("BTC", spot_mid_px=80_000.0, perp_mark_px=80_010.0, perp_oracle_px=80_000.0, funding_apr_pct=35.0, max_leverage=25),
        h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.5, perp_oracle_px=2500.0, funding_apr_pct=35.0, max_leverage=25),
    ]
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    for coin in ("BTC", "ETH"):
        p = res["state"]["positions"][coin]
        assert p["perp_liq_distance_pct"] >= 15.0
        assert p["effective_perp_leverage"] <= 4.1


def test_f15_spot_perp_auto_margin_top_up_on_perp_rally(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        max_perp_leverage=4.0,
        min_liq_distance_pct=20.0,
        max_tick_nav_jump_pct=15.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    bf1 = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0), "@151": h.make_l2_book(2500.0, spread_bps=2.0)})
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=35.0)],
        book_fetcher=bf1,
        hlp_summary=(12.0, 100_000_000.0),
    )
    liquid_before = r1["state"]["free_cash_usd"] + r1["state"].get("swept_treasury_usd", 0.0)

    bf2 = h.make_book_fetcher({"ETH": h.make_l2_book(2800.0, spread_bps=2.0), "@151": h.make_l2_book(2800.0, spread_bps=2.0)})
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2800.0, perp_mark_px=2800.0, perp_oracle_px=2800.0, funding_apr_pct=35.0)],
        book_fetcher=bf2,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" in r2["state"]["positions"]
    assert any(tr.get("action") == "MARGIN_TOPUP" for tr in r2["trades_this_tick"])
    liquid_after = r2["state"]["free_cash_usd"] + r2["state"].get("swept_treasury_usd", 0.0)
    assert liquid_after < liquid_before
    assert r2["state"]["rebalances_count"] >= 1
    assert r2["state"]["positions"]["ETH"]["perp_liq_distance_pct"] >= 20.0


def test_f15_spot_perp_auto_deleverage_when_free_cash_insufficient(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        starting_capital_usd=25_000.0,
        slot_equity_usd=21_000.0,
        min_cash_buffer_share=0.05,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        liquid_pair_perp_leverage=3.5,
        max_perp_leverage=4.0,
        min_liq_distance_pct=20.0,
        liquid_pair_min_liq_distance_pct=20.0,
        max_tick_nav_jump_pct=45.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    bf1 = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0), "@151": h.make_l2_book(2500.0, spread_bps=2.0)})
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=35.0)],
        book_fetcher=bf1,
        hlp_summary=(12.0, 100_000_000.0),
    )
    ntl_before = r1["state"]["positions"]["ETH"]["perp_notional_usd"]

    bf2 = h.make_book_fetcher({"ETH": h.make_l2_book(3000.0, spread_bps=2.0), "@151": h.make_l2_book(3000.0, spread_bps=2.0)})
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=3000.0, perp_mark_px=3000.0, perp_oracle_px=3000.0, funding_apr_pct=35.0)],
        book_fetcher=bf2,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert any(tr.get("action") == "DELEVERAGE" for tr in r2["trades_this_tick"])
    assert r2["state"]["positions"]["ETH"]["perp_notional_usd"] < ntl_before
    assert r2["state"]["positions"]["ETH"]["perp_liq_distance_pct"] >= 20.0


def test_f15_spot_perp_exchange_max_leverage_cap_respected() -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=4.0,
        max_perp_leverage=4.0,
    )
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=25) == pytest.approx(4.0)
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=3) == pytest.approx(3.0)


# ===========================================================================
# F16: Spot+Perp Yield-Bearing Spot Collateral (kHYPE, UETH/UBTC) & Portfolio Margin (5 tests)
# ===========================================================================


def test_f16_spot_perp_khype_yield_collateral_accrual(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    h.write_state_json(
        e2e_data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"khype_apy_pct": 4.5}},
    )
    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=2.5,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    mkts = [h.make_spot_perp_market("HYPE", spot_pair="@107", spot_token="kHYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0)]
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    r1 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(12.0, 100_000_000.0), data_root=e2e_data_root)
    r2 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * HOUR_MS, markets=mkts, book_fetcher=bf, hlp_summary=(12.0, 100_000_000.0), data_root=e2e_data_root)

    pos = r2["state"]["positions"]["HYPE"]
    assert pos["collateral_apr_pct"] >= 4.5
    assert pos["cum_collateral_yield_usd"] > 0.0
    assert r2["state"]["equity_usd"] > r1["state"]["equity_usd"]


def test_f16_spot_perp_ueth_ubtc_yield_collateral_accrual(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    h.write_state_json(
        e2e_data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"ueth_apy_pct": 3.2, "ubtc_apy_pct": 1.8}},
    )
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=2.5,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    mkts = [
        h.make_spot_perp_market("ETH", spot_token="UETH", funding_apr_pct=30.0),
        h.make_spot_perp_market("BTC", spot_token="UBTC", spot_mid_px=80_000.0, perp_mark_px=80_010.0, perp_oracle_px=80_000.0, funding_apr_pct=30.0),
    ]
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=e2e_book_fetcher, hlp_summary=(12.0, 100_000_000.0), data_root=e2e_data_root)
    r2 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * HOUR_MS, markets=mkts, book_fetcher=e2e_book_fetcher, hlp_summary=(12.0, 100_000_000.0), data_root=e2e_data_root)

    for coin in ("ETH", "BTC"):
        pos = r2["state"]["positions"][coin]
        assert pos["collateral_apr_pct"] > 0.0
        assert pos["cum_collateral_yield_usd"] > 0.0


def test_f16_spot_perp_yield_collateral_lifts_hurdle_and_payback(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=4.0,
        require_hlp_hurdle=True,
        target_perp_leverage=2.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    mkts = [h.make_spot_perp_market("HYPE", spot_pair="@107", spot_token="kHYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=14.0)]
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(11.5, 100_000_000.0), data_root=e2e_data_root)
    r2 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 48 * HOUR_MS, markets=mkts, book_fetcher=bf, hlp_summary=(11.5, 100_000_000.0), data_root=e2e_data_root)
    assert "HYPE" in r2["state"]["positions"]
    assert r2["state"]["positions"]["HYPE"]["cum_collateral_yield_usd"] > 0.0


def test_f16_spot_perp_portfolio_margin_accounting(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    mkts = [
        h.make_spot_perp_market("ETH", spot_token="UETH", funding_apr_pct=30.0),
        h.make_spot_perp_market("BTC", spot_token="UBTC", spot_mid_px=80_000.0, perp_mark_px=80_010.0, perp_oracle_px=80_000.0, funding_apr_pct=30.0),
    ]
    cfg_pm = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        enable_portfolio_margin=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    cfg_seg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        enable_portfolio_margin=False,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    r_pm = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "pm",
        cfg=cfg_pm,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    r_seg = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"] / "seg",
        cfg=cfg_seg,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    st_pm = r_pm["state"]
    assert st_pm["positions"]["BTC"]["portfolio_margin"] is True
    assert st_pm["positions"]["BTC"]["pm_collateral_credit_usd"] > 0.0
    assert st_pm["positions"]["BTC"]["perp_margin_usd"] < r_seg["state"]["positions"]["BTC"]["perp_margin_usd"]
    assert st_pm["positions"]["ETH"]["portfolio_margin"] is False  # HyperCore does not take UETH as collateral


def test_f16_spot_perp_yield_collateral_disabled_control(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
        }
    )
    cfg = spa.SpotPerpPaperConfig(enable_yield_bearing_collateral=False, min_clean_streak=1, enforce_settlement_window=False)
    mkts = [
        h.make_spot_perp_market("HYPE", spot_pair="@107", spot_token="kHYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", funding_apr_pct=30.0),
    ]
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(12.0, 100_000_000.0))
    r2 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * HOUR_MS, markets=mkts, book_fetcher=bf, hlp_summary=(12.0, 100_000_000.0))
    for pos in r2["state"]["positions"].values():
        assert pos.get("collateral_apr_pct", 0.0) == 0.0
        assert pos.get("cum_collateral_yield_usd", 0.0) == 0.0


# ===========================================================================
# F17: Spot+Perp Reverse Carry (Negative Funding) (5 tests)
# ===========================================================================


def test_f17_reverse_carry_scan_detects_negative_funding_net_of_borrow(
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=True, default_spot_borrow_apr_pct=5.0, entry_apr_pct=8.0)
    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
        now_ms=e2e_base_now_ms,
    )
    opp = snap.opportunities[0]
    assert opp.direction == "reverse"
    assert opp.borrow_apr_pct == pytest.approx(5.0)
    assert opp.eligible is True
    assert opp.net_deposit_apr_pct == pytest.approx(30.0 * (2.0 / 3.0), abs=0.2)


def test_f17_reverse_carry_entry_and_funding_plus_borrow_accrual(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=True, default_spot_borrow_apr_pct=5.0, min_clean_streak=1, enforce_settlement_window=False)
    mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)]
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=e2e_book_fetcher, hlp_summary=(12.0, 100_000_000.0))
    r2 = spa.run_spot_perp_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * HOUR_MS, markets=mkts, book_fetcher=e2e_book_fetcher, hlp_summary=(12.0, 100_000_000.0))
    pos = r2["state"]["positions"]["ETH"]
    assert pos["direction"] == "reverse"
    assert pos["cum_funding_usd"] > 0.0
    assert pos["cum_borrow_usd"] > 0.0
    assert pos["cum_funding_usd"] > pos["cum_borrow_usd"]


def test_f17_reverse_carry_delta_neutral_mtm_on_price_rally(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=True, min_clean_streak=1, enforce_settlement_window=False, max_tick_nav_jump_pct=15.0)
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    bf1 = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=2.0), "@151": h.make_l2_book(2500.0, spread_bps=2.0)})
    spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=-35.0)],
        book_fetcher=bf1,
        hlp_summary=(12.0, 100_000_000.0),
    )
    bf2 = h.make_book_fetcher({"ETH": h.make_l2_book(2625.0, spread_bps=2.0), "@151": h.make_l2_book(2625.0, spread_bps=2.0)})
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2625.0, perp_mark_px=2625.0, perp_oracle_px=2625.0, funding_apr_pct=-35.0)],
        book_fetcher=bf2,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert abs(r2["state"]["positions"]["ETH"]["cum_basis_mtm_usd"]) <= 5.0


def test_f17_reverse_carry_exits_on_funding_flip_to_positive(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=True, emergency_flip_apr_pct=-40.0, min_clean_streak=1, enforce_settlement_window=False)
    s_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    liquid_open = r1["state"]["free_cash_usd"] + r1["state"].get("swept_treasury_usd", 0.0)
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * HOUR_MS,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert "ETH" not in r2["state"]["positions"]
    assert r2["state"]["closed_positions_count"] == 1
    liquid_close = r2["state"]["free_cash_usd"] + r2["state"].get("swept_treasury_usd", 0.0)
    assert liquid_close > liquid_open


def test_f17_reverse_carry_long_hl_short_cex_cross_venue(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = cdp.CexDexPaperConfig(min_persistence_ticks=1, entry_apr_pct=20.0)
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-125.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    s_dir = e2e_sleeve_dirs["hl_cex_dex_paper"]
    cdp.run_cex_dex_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms, hl_quotes=hl_q, cex_quotes_by_venue=cex_q, book_fetcher=e2e_book_fetcher)
    r2 = cdp.run_cex_dex_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * HOUR_MS, hl_quotes=hl_q, cex_quotes_by_venue=cex_q, book_fetcher=e2e_book_fetcher)
    pos = r2["state"]["positions"]["ETH"]
    assert pos["hl_sign"] == 1.0
    assert pos["cum_funding_usd"] > 0.0


# ===========================================================================
# F18: HyperEVM Chain 999 Configurable Fast/Local RPC (< 50-100 ms), Zero Secrets (5 tests)
# ===========================================================================


def test_f18_hyperevm_rpc_races_and_selects_fastest_local_endpoint() -> None:
    with h.make_hyperevm_rpc_client(
        rpc_latencies_ms={"https://slow-public.local/evm": 35.0, "http://127.0.0.1:8545": 0.0}
    ) as client:
        best_url, lat_ms = evm.resolve_hyperevm_rpc_url(
            client,
            primary_url="https://slow-public.local/evm",
            candidate_urls=("https://slow-public.local/evm", "http://127.0.0.1:8545"),
        )
    assert best_url == "http://127.0.0.1:8545"
    assert lat_ms < 50.0


def test_f18_hyperevm_rpc_env_var_hl_hyperevm_rpc_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_HYPEREVM_RPC_URLS", "https://slow.local/evm,http://127.0.0.1:8545")
    with h.make_hyperevm_rpc_client(
        rpc_latencies_ms={"https://slow.local/evm": 35.0, "http://127.0.0.1:8545": 0.0}
    ) as client:
        snap = evm.run_hyperevm_defi_scan(
            client=client,
            rpc_url="https://slow.local/evm",
            info_url="https://mock-core.local/info",
        )
    assert snap.chain.chain_id == 999
    assert snap.chain.rpc_latency_ms < 100.0
    assert snap.spot_arb_skipped_reason is None


def test_f18_hyperevm_rpc_failover_from_unavailable_primary() -> None:
    with h.make_hyperevm_rpc_client(
        failing_urls={"https://broken.local/evm"},
        rpc_latencies_ms={"http://dedicated.local/evm": 2.0},
    ) as client:
        snap = evm.run_hyperevm_defi_scan(
            client=client,
            rpc_url="https://broken.local/evm",
            info_url="https://mock-core.local/info",
            candidate_urls=("https://broken.local/evm", "http://dedicated.local/evm"),
        )
    assert snap.chain.block_number == 123_456
    assert len(snap.l1_read_oracles) == 4
    assert len(snap.evm_arb) > 0


def test_f18_hyperevm_rpc_cli_flags_and_latency_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    r_help = h.invoke_script_app("run_hl_hyperevm_defi_scan", ["--help"])
    assert r_help.exit_code == 0
    plain_help = h.strip_ansi(r_help.output)
    assert "--rpc-urls" in plain_help
    assert "--max-spot-arb-rpc-latency-ms" in plain_help

    with h.make_hyperevm_rpc_client(rpc_latencies_ms={"https://slow.local/evm": 35.0}) as client:
        snap = evm.run_hyperevm_defi_scan(
            client=client,
            rpc_url="https://slow.local/evm",
            info_url="https://mock-core.local/info",
            candidate_urls=("https://slow.local/evm",),
            max_spot_arb_rpc_latency_ms=20.0,
        )
    assert snap.spot_arb_skipped_reason == "high_rpc_latency"
    assert snap.evm_arb == []


def test_f18_hyperevm_zero_committed_secrets_in_code_and_outputs(e2e_hyperevm_client: httpx.Client) -> None:
    snap = evm.run_hyperevm_defi_scan(
        client=e2e_hyperevm_client,
        rpc_url="https://mock-rpc.local/evm",
        info_url="https://mock-core.local/info",
        candidate_urls=("https://mock-rpc.local/evm",),
    )
    src_evm = (h.REPO_WORKTREE_ROOT / "src" / "hl_quant" / "hl_hyperevm_defi.py").read_text(encoding="utf-8")
    src_cli = (h.REPO_WORKTREE_ROOT / "scripts" / "analytics" / "run_hl_hyperevm_defi_scan.py").read_text(encoding="utf-8")
    for text in (
        src_evm,
        src_cli,
        evm.HYPEREVM_RPC_URL,
        json.dumps(snap.to_dict()),
        evm.format_hyperevm_defi_markdown(snap),
    ):
        h.assert_no_secrets_in_text(text)


# ===========================================================================
# F19: 14-Day Mainnet Go-Live Gate Scaling (5 tests)
# ===========================================================================


def test_f19_pre_gate_caps_stat_arb_and_micro_alpha(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    for name, days, pos in (
        ("spot_perp_paper", 15, {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", 15, {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("stat_arb_paper", 5, {"ETH/BTC": {"notional_a_usd": 20_000.0, "notional_b_usd": 20_000.0}}),
        ("micro_alpha_paper", 5, {"BTC": {"status": "open", "notional_usd": 10_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=[0.001] * (days - 1),
            tick_dt_hours=24.0,
            base_ts_ms=e2e_base_now_ms,
        )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    cfg = ap.AutopilotConfig(enable_go_live_gate_scaling=True, go_live_gate_min_days=14)
    w = ap.compute_autopilot_target_weights(sleeves, cfg=cfg)
    assert w["stat_arb_paper"] <= 0.08 + 1e-6
    assert w["micro_alpha_paper"] <= 0.02 + 1e-6


def test_f19_post_14d_gate_scales_into_target_bands(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    for name, days, pos in (
        ("spot_perp_paper", 15, {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", 15, {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("stat_arb_paper", 16, {"ETH/BTC": {"notional_a_usd": 20_000.0, "notional_b_usd": 20_000.0}}),
        ("micro_alpha_paper", 16, {"BTC": {"status": "open", "notional_usd": 10_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=[0.001] * (days - 1),
            tick_dt_hours=24.0,
            base_ts_ms=e2e_base_now_ms,
        )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    sleeves["stat_arb_paper"]["go_live_gate_passed"] = True
    sleeves["micro_alpha_paper"]["go_live_gate_passed"] = True
    cfg = ap.AutopilotConfig(enable_go_live_gate_scaling=True, go_live_gate_min_days=14)
    w = ap.compute_autopilot_target_weights(sleeves, cfg=cfg)
    assert 0.12 <= w["stat_arb_paper"] <= 0.18 + 1e-6
    assert 0.03 <= w["micro_alpha_paper"] <= 0.05 + 1e-6


def test_f19_payback_go_live_gate_and_autopilot_tick_integration(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    for name, pos in (
        ("spot_perp_paper", {"ETH": {"notional": 80_000.0}}),
        ("cross_dex_paper", {"ETH": {"leg_notional_usd": 30_000.0, "margin_locked_usd": 30_000.0}}),
        ("stat_arb_paper", {"ETH/BTC": {"notional_a_usd": 20_000.0, "notional_b_usd": 20_000.0}}),
        ("micro_alpha_paper", {"BTC": {"status": "open", "notional_usd": 10_000.0}}),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            hlp_reserve_usd=0.0,
            positions=pos,
            tick_returns=[0.001] * 15,
            tick_dt_hours=24.0,
            base_ts_ms=e2e_base_now_ms,
        )
    h.seed_autopilot_history(
        e2e_data_root,
        n_ticks=16,
        start_ts_ms=e2e_base_now_ms - 15 * DAY_MS,
        dt_hours=24.0,
    )
    cfg = ap.AutopilotConfig(
        enable_go_live_gate_scaling=True,
        target_weight_ewma_alpha=1.0,
        min_rebalance_interval_hours=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms + DAY_MS,
        daily_closes=e2e_daily_closes,
    )
    tw = res["state"]["target_weights"]
    assert 0.12 <= tw["stat_arb_paper"] <= 0.18 + 1e-6
    assert 0.03 <= tw["micro_alpha_paper"] <= 0.05 + 1e-6

    payback = pb.build_payback_payload(e2e_data_root)
    assert isinstance(payback["go_live_gate"]["criteria"], list)
    assert len(payback["go_live_gate"]["criteria"]) > 0


def test_f19_drawdown_brake_overrides_14d_gate_scaling(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        hlp_reserve_usd=0.0,
        positions={"ETH": {"notional": 80_000.0}},
        tick_returns=[0.001] * 15,
        tick_dt_hours=24.0,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=100_000.0,
        positions={"ETH/BTC": {"notional_a_usd": 20_000.0, "notional_b_usd": 20_000.0}},
        tick_returns=[0.001] * 19,
        tick_dt_hours=24.0,
        base_ts_ms=e2e_base_now_ms,
    )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    sleeves["stat_arb_paper"]["days_tracked"] = 20
    sleeves["stat_arb_paper"]["go_live_gate_passed"] = True
    sleeves["stat_arb_paper"]["trailing_dd_pct"] = 4.5
    cfg = ap.AutopilotConfig(enable_go_live_gate_scaling=True, enable_sleeve_dd_brake=True)
    w = ap.compute_autopilot_target_weights(sleeves, cfg=cfg)
    assert w["stat_arb_paper"] == 0.0


def test_f19_cli_run_hl_autopilot_tick_exposes_go_live_gate_flags() -> None:
    r_help = h.invoke_script_app("run_hl_autopilot_tick", ["--help"])
    assert r_help.exit_code == 0

    mod = h.load_script_module("run_hl_autopilot_tick")
    sig = inspect.signature(mod.main)
    assert _unwrap_default(sig.parameters["enable_go_live_gate_scaling"].default) is True
    assert _unwrap_default(sig.parameters["go_live_gate_min_days"].default) == 14
    assert _unwrap_default(sig.parameters["stat_arb_post_gate_cap_weight"].default) == pytest.approx(0.25)
    assert _unwrap_default(sig.parameters["micro_alpha_post_gate_cap_weight"].default) == pytest.approx(0.05)


# ===========================================================================
# F20: A-S MM v3 + T-KAN Retargeting & Passive Execution Layer (6 tests; zero R4 telemetry)
# ===========================================================================


def test_f20_retargeted_hip3_growth_excludes_majors_and_sets_0_30_bps() -> None:
    params = mm_as.ASParams.retargeted_hip3_growth()
    assert params.effective_maker_fee_bps() == pytest.approx(0.30)

    for major, mid, sp_bps in (("BTC", 90_000.0, 2.0), ("ETH", 2500.0, 2.5)):
        book = h.make_as_l2_snapshot(major, mid_px=mid, spread_bps=sp_bps)
        spec = h.make_asset_spec(major, sz_decimals=3)
        dec = mm_as.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
        assert dec.halt_reason is not None and dec.halt_reason.startswith("compressed_major_excluded")
        assert dec.bid_px is None and dec.ask_px is None

    nvda_book = h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=8.0)
    nvda_spec = h.make_asset_spec("xyz:NVDA", sz_decimals=2, growth_mode=True)
    dec_nvda = mm_as.compute_as_quotes(nvda_book, nvda_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
    assert dec_nvda.halt_reason is None
    assert dec_nvda.bid_px is not None and dec_nvda.ask_px is not None
    assert dec_nvda.bid_px <= nvda_book.best_bid
    assert dec_nvda.ask_px >= nvda_book.best_ask


def test_f20_discover_mm_target_coins_prefers_hip3_growth_and_mid_liq_alts() -> None:
    with _make_mm_discovery_client() as client:
        found = mm_as.discover_mm_target_coins(
            client,
            min_book_spread_bps=5.0,
            min_day_vol_usd=100_000.0,
            max_coins=6,
        )
    for major in ("BTC", "ETH", "SOL", "HYPE"):
        assert major not in found
    assert "xyz:NVDA" in found
    assert "PENDLE" in found or "ENA" in found


def test_f20_tkan_forecaster_and_decay_monitor_wired_into_mm_tick(e2e_data_root: Path) -> None:
    fc, X = _make_tkan_forecaster(seed=11)
    mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    for i in range(15):
        pred = fc.predict_one(X[i])
        mon.update(pred, pred)

    summary = mm_as.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("xyz:NVDA",),
        snapshots={"xyz:NVDA": h.make_l2_book(120.0, spread_bps=8.0)},
        params=mm_as.ASParams.retargeted_hip3_growth(),
        tkan_forecasters={"xyz:NVDA": fc},
        alpha_decay_monitors={"xyz:NVDA": mon},
    )
    nvda = summary["summaries"]["xyz:NVDA"]
    assert nvda["hip3_growth_mode"] is True
    assert "tkan_tilt_bps" in nvda
    assert "tkan_state" in nvda


def test_f20_tkan_alpha_decay_halts_mm_and_zeros_passive_tilt() -> None:
    mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    for i in range(15):
        p = float((i % 5) - 2)
        snap = mon.update(p, -p)
    assert snap.decayed is True

    book = h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=8.0)
    spec = h.make_asset_spec("xyz:NVDA", sz_decimals=2, growth_mode=True)
    dec = mm_as.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        params=mm_as.ASParams(tkan_halt_on_decay=True),
        tkan_tilt_bps=4.0,
        tkan_decayed=True,
    )
    assert dec.halt_reason == "tkan_alpha_decayed"
    assert dec.bid_px is None

    l2_raw = h.make_l2_book(120.0, spread_bps=8.0)
    q = mm_as.compute_passive_execution_quote(
        "xyz:NVDA",
        "buy",
        l2_book=l2_raw,
        spec=spec,
        notional_usd=5_000.0,
        alpha_decay_monitor=mon,
        tkan_tilt_bps=4.0,
    )
    assert q.tkan_tilt_bps == pytest.approx(0.0)
    assert q.post_only_safe is True


def test_f20_passive_execution_layer_for_stat_arb_and_carry_legs() -> None:
    fc, X = _make_tkan_forecaster(seed=19)
    q_sa = mm_as.compute_passive_execution_quote(
        "ETH",
        "buy",
        l2_book=h.make_l2_book(2500.0, spread_bps=4.0),
        spec=h.make_asset_spec("ETH", sz_decimals=3),
        notional_usd=10_000.0,
        tkan_forecaster=fc,
        tkan_feature_row=X[-1],
    )
    q_hip3 = mm_as.compute_passive_execution_quote(
        "xyz:NVDA",
        "sell",
        l2_book=h.make_l2_book(120.0, spread_bps=8.0),
        spec=h.make_asset_spec("xyz:NVDA", sz_decimals=2, growth_mode=True),
        notional_usd=5_000.0,
        growth_mode=True,
    )
    assert q_sa.tif == "Alo"
    assert q_sa.post_only_safe is True
    assert q_sa.sz > 0.0
    assert q_sa.maker_fee_bps == pytest.approx(1.5)

    assert q_hip3.tif == "Alo"
    assert q_hip3.post_only_safe is True
    assert q_hip3.sz > 0.0
    assert q_hip3.maker_fee_bps == pytest.approx(0.30)


def test_f20_mm_scheduler_and_cli_defaults_retargeted() -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    mm_job = jobs["mm_paper_queue"]
    assert mm_job.is_enabled()[0] is True
    assert mm_job.readonly is True

    r_paper_help = h.invoke_script_app("run_hl_mm_paper_tick", ["--help"])
    assert r_paper_help.exit_code == 0
    paper_mod = h.load_script_module("run_hl_mm_paper_tick")
    paper_sig = inspect.signature(paper_mod.main)
    assert _unwrap_default(paper_sig.parameters["coins"].default) == "AUTO"
    assert _unwrap_default(paper_sig.parameters["hip3_growth_mode"].default) is True
    assert _unwrap_default(paper_sig.parameters["min_book_spread_bps"].default) == pytest.approx(2.5)

    r_tn_help = h.invoke_script_app("run_hl_mm_testnet", ["--help"])
    assert r_tn_help.exit_code == 0
    tn_mod = h.load_script_module("run_hl_mm_testnet")
    tn_sig = inspect.signature(tn_mod.main)
    assert _unwrap_default(tn_sig.parameters["coin"].default) == "PENDLE"
    assert _unwrap_default(tn_sig.parameters["execute_testnet"].default) is False
