"""Tier 2 Opaque-Box Boundary Value Analysis (BVA), Corner Case & Negative Rejection Suite (F1–F20).

Derived strictly from ``ORIGINAL_REQUEST.md``, ``PROJECT.md``, ``TEST_INFRA.md``,
and ``public_contracts.md``. Interacts exclusively through public APIs, config
dataclasses, ``tests/e2e_yield/helpers.py``, ``tests/e2e_yield/conftest.py``,
and persisted public JSON/Parquet artifacts. Zero private ``_`` symbols or
``src/hl_quant/`` internals are imported or patched.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

from eth_account import Account
import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_fixed_funding as boros_ff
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
from hl_quant.cross_usdc_micro_execution import MicroExecutionError, require_mainnet_execution_opt_in
from tests.e2e_yield import helpers as h


def _trade_reason(trade: dict[str, Any]) -> str:
    return str(trade.get("reason") or trade.get("exit_reason") or "")


def _build_correlated_daily_returns(n_days: int, *, seed: int = 11) -> tuple[dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.001, 0.01, size=n_days)
    noise = rng.normal(0.0, 0.002, size=n_days)
    dates = [f"2026-11-{i + 1:02d}" for i in range(n_days)]
    s1 = {d: float(base[i]) for i, d in enumerate(dates)}
    s2 = {d: float(0.95 * base[i] + 0.05 * noise[i]) for i, d in enumerate(dates)}
    return s1, s2


def _seed_five_active_sleeves(data_root: Path, *, deployed_frac: float = 1.0, now_ms: int = 1_700_000_100_000) -> None:
    rets = [0.001, 0.0015, 0.0008, 0.0012, 0.0011, 0.0014]
    specs = [
        ("spot_perp_paper", 100_000.0, {"ETH": {"notional_usd": 90_000.0 * deployed_frac}}, 0.0),
        ("cross_dex_paper", 50_000.0, {"ETH": {"leg_notional_usd": 45_000.0 * deployed_frac, "margin_locked_usd": 45_000.0 * deployed_frac}}, None),
        ("cex_dex_paper", 100_000.0, {"SOL": {"notional_usd": 90_000.0 * deployed_frac}}, None),
        ("hip3_paper", 50_000.0, {"NVDA": {"leg_notional_usd": 45_000.0 * deployed_frac, "margin_locked_usd": 45_000.0 * deployed_frac}}, None),
        ("stat_arb_paper", 100_000.0, {"ETH/BTC": {"notional_a_usd": 45_000.0 * deployed_frac, "notional_b_usd": 45_000.0 * deployed_frac}}, None),
    ]
    for name, eq, pos, hlp_res in specs:
        free = eq * (1.0 - deployed_frac)
        h.seed_sleeve_state(
            data_root,
            name,
            equity_usd=eq,
            starting_capital_usd=eq,
            positions=pos,
            free_cash_usd=free,
            hlp_reserve_usd=hlp_res,
            tick_returns=rets,
            base_ts_ms=now_ms,
        )


def _flat_cta_closes() -> dict[str, list[float]]:
    return {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}


# === F1: Autopilot Correlation Shrinkage ===


def test_f1_bva_n6_below_threshold_freezes_off_diag_zero() -> None:
    s1, s2 = _build_correlated_daily_returns(6, seed=101)
    rho_raw = float(np.corrcoef(list(s1.values()), list(s2.values()))[0, 1])
    assert rho_raw > 0.90

    res = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": s1, "cross_dex_paper": s2})
    assert res["global_overlap_days"] == 6
    assert res["global_lambda"] == pytest.approx(1.0)
    assert res["lambda_matrix"][0][1] == pytest.approx(1.0)
    assert res["corr_matrix"][0][1] == 0.0
    assert res["corr_matrix"][1][0] == 0.0
    assert res["corr_matrix"][0][0] == pytest.approx(1.0)
    assert res["corr_matrix"][1][1] == pytest.approx(1.0)


def test_f1_bva_n7_exact_threshold_applies_shrinkage_lambda() -> None:
    s1, s2 = _build_correlated_daily_returns(7, seed=101)
    rho_7 = float(np.corrcoef(list(s1.values()), list(s2.values()))[0, 1])
    rho_capped = max(-0.999, min(0.999, rho_7))
    expected_lam = 23.0 / 30.0

    res = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": s1, "cross_dex_paper": s2})
    assert res["global_overlap_days"] == 7
    assert res["global_lambda"] == pytest.approx(expected_lam, abs=1e-5)
    assert res["corr_matrix"][0][1] == pytest.approx((1.0 - expected_lam) * rho_capped, abs=1e-4)
    assert res["corr_matrix"][1][0] == pytest.approx((1.0 - expected_lam) * rho_capped, abs=1e-4)


def test_f1_bva_n15_and_n20_lambda_floor_clamp_05() -> None:
    for n_days in (15, 20):
        s1, s2 = _build_correlated_daily_returns(n_days, seed=101)
        rho_n = float(np.corrcoef(list(s1.values()), list(s2.values()))[0, 1])
        rho_capped = max(-0.999, min(0.999, rho_n))
        res = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": s1, "cross_dex_paper": s2})
        assert res["global_overlap_days"] == n_days
        assert res["global_lambda"] == pytest.approx(0.5, abs=1e-5)
        assert res["corr_matrix"][0][1] == pytest.approx(0.5 * rho_capped, abs=1e-4)


def test_f1_bva_n21_exact_full_sample_unshrunk() -> None:
    rng = np.random.default_rng(7)
    z1 = rng.normal(0.0, 0.01, 21)
    z2 = rng.normal(0.0, 0.01, 21)
    z1 = (z1 - np.mean(z1)) / np.std(z1) * 0.01 + 0.001
    z2 = (z2 - np.mean(z2)) / np.std(z2) * 0.01 + 0.001
    z_corr = 0.95 * z1 + math.sqrt(1.0 - 0.95**2) * z2
    z_corr = (z_corr - np.mean(z_corr)) / np.std(z_corr) * 0.01 + 0.001
    dates_21 = [f"2026-11-{i + 1:02d}" for i in range(21)]

    s1 = dict(zip(dates_21, z1.tolist(), strict=True))
    s_corr = dict(zip(dates_21, z_corr.tolist(), strict=True))
    s_orth = dict(zip(dates_21, z2.tolist(), strict=True))
    rho_21 = float(np.corrcoef(z1, z_corr)[0, 1])

    res = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": s1, "cross_dex_paper": s_corr})
    assert res["global_overlap_days"] == 21
    assert res["global_lambda"] == pytest.approx(0.0, abs=1e-6)
    assert res["corr_matrix"][0][1] == pytest.approx(min(0.999, rho_21), abs=1e-4)

    tick_rets = [0.001, 0.002, 0.0005, 0.0015, 0.001, 0.002]
    sleeves_21 = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": s1},
        "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": s_corr},
        "hip3_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": s_orth},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    sleeves_6 = {
        k: ({**v, "daily_returns": dict(list(v["daily_returns"].items())[:6])} if "daily_returns" in v else dict(v))
        for k, v in sleeves_21.items()
    }
    cfg = h.build_config_if_supported(ap.AutopilotConfig, min_risk_parity_days=0.0, enable_idle_sleeve_hlp_sweep=False)
    w_21 = ap.compute_autopilot_target_weights(sleeves_21, cta_active=False, cfg=cfg)
    w_6 = ap.compute_autopilot_target_weights(sleeves_6, cta_active=False, cfg=cfg)
    assert w_21["hip3_paper"] > w_6["hip3_paper"]


def test_f1_corner_empty_and_single_asset_series() -> None:
    empty_res = ar.compute_shrunk_correlation_matrix({})
    assert empty_res["ids"] == []
    assert empty_res["corr_matrix"] == []
    assert empty_res["global_overlap_days"] == 0
    assert empty_res["global_lambda"] == pytest.approx(1.0)

    single_series = {f"2026-11-{i + 1:02d}": 0.001 * (i + 1) for i in range(10)}
    single_res = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": single_series})
    assert single_res["ids"] == ["spot_perp_paper"]
    assert single_res["corr_matrix"] == [[1.0]]
    assert single_res["global_overlap_days"] == 10


def test_f1_negative_nan_inf_and_constant_zero_variance_series() -> None:
    s1_full, s2_full = _build_correlated_daily_returns(21, seed=101)
    dates = list(s1_full.keys())
    s2_bad = dict(s2_full)
    for i, d in enumerate(dates[:15]):
        s2_bad[d] = float("nan") if i % 2 == 0 else float("inf")
    res_a = ar.compute_shrunk_correlation_matrix({"a": s1_full, "b": s2_bad})
    assert res_a["global_overlap_days"] == 6
    assert res_a["corr_matrix"][0][1] == 0.0
    assert res_a["global_lambda"] == pytest.approx(1.0)

    dates_25 = [f"2026-10-{i + 1:02d}" for i in range(25)]
    const_s = {d: 0.001 for d in dates_25}
    var_s = {d: 0.001 * ((i % 5) - 2) for i, d in enumerate(dates_25)}
    res_b = ar.compute_shrunk_correlation_matrix({"const": const_s, "var": var_s})
    assert res_b["corr_matrix"][0][1] == 0.0
    assert res_b["lambda_matrix"][0][1] == pytest.approx(1.0)
    assert res_b["corr_matrix"][0][0] == pytest.approx(1.0)
    assert res_b["corr_matrix"][1][1] == pytest.approx(1.0)
    assert all(math.isfinite(float(x)) for row in res_b["corr_matrix"] for x in row)

    idx = pd.Index(dates_25[:-1] + [dates_25[-2], dates_25[-1]])
    ser_dup = pd.Series([0.001 + 0.0002 * (i % 4) for i in range(25)] + [float("nan")], index=idx)
    ser_clean = pd.Series([0.001 + 0.0003 * (i % 3) for i in range(25)], index=pd.Index(dates_25))
    res_c = ar.compute_shrunk_correlation_matrix({"dup": ser_dup, "clean": ser_clean})
    assert res_c["global_overlap_days"] == 24


# === F2: Autopilot EWMA, Deadband, Cooldown & Hard-Limit Bypass ===


def test_f2_bva_sleeve_deadband_2_99_vs_3_00_pct(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    cfg = h.build_config_if_supported(
        ap.AutopilotConfig,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        default_hlp_apr_pct=0.0,
        default_tier0_lending_apr_pct=0.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=0.0,
        cta_funding_cost_apr_pct=0.0,
        cta_turnover_cost_bps=0.0,
    )
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)

    st = h.read_state_json(ap_dir / "state.json")
    tw = dict(st["target_weights"])
    gross = sum(float(v) for v in st["sleeve_allocations_usd"].values())
    alloc_299 = {k: round(gross * w, 4) for k, w in tw.items()}
    alloc_299["spot_perp_paper"] += 0.0299 * gross
    alloc_299["cross_dex_paper"] -= 0.0299 * gross
    st["sleeve_allocations_usd"] = alloc_299
    h.write_state_json(ap_dir / "state.json", st)

    r_sub = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        daily_closes=closes,
    )
    assert r_sub["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_sub["state"]["rebalances_count"] == 0

    st2 = h.read_state_json(ap_dir / "state.json")
    tw2 = dict(st2["target_weights"])
    gross2 = sum(float(v) for v in st2["sleeve_allocations_usd"].values())
    alloc_300 = {k: round(gross2 * w, 4) for k, w in tw2.items()}
    alloc_300["spot_perp_paper"] += 0.0300 * gross2
    alloc_300["cross_dex_paper"] -= 0.0300 * gross2
    st2["sleeve_allocations_usd"] = alloc_300
    h.write_state_json(ap_dir / "state.json", st2)

    r_hit = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 8 * 3_600_000,
        daily_closes=closes,
    )
    assert r_hit["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_hit["state"]["rebalances_count"] == 1
    assert r_hit["state"]["risk_telemetry"]["rebalance_reason"].startswith("deadband_drift(")


def test_f2_bva_l1_deadband_7_99_vs_8_00_pct(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    cfg = h.build_config_if_supported(
        ap.AutopilotConfig,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        default_hlp_apr_pct=0.0,
        default_tier0_lending_apr_pct=0.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=0.0,
        cta_funding_cost_apr_pct=0.0,
        cta_turnover_cost_bps=0.0,
    )
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)

    st = h.read_state_json(ap_dir / "state.json")
    tw = dict(st["target_weights"])
    gross = sum(float(v) for v in st["sleeve_allocations_usd"].values())
    alloc_sub = {k: round(gross * w, 4) for k, w in tw.items()}
    alloc_sub["spot_perp_paper"] += 0.0199 * gross
    alloc_sub["cross_dex_paper"] += 0.0199 * gross
    alloc_sub["cex_dex_paper"] -= 0.0199 * gross
    alloc_sub["hip3_paper"] -= 0.0199 * gross
    st["sleeve_allocations_usd"] = alloc_sub
    h.write_state_json(ap_dir / "state.json", st)

    r_sub = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        daily_closes=closes,
    )
    assert r_sub["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_sub["state"]["rebalances_count"] == 0

    st2 = h.read_state_json(ap_dir / "state.json")
    tw2 = dict(st2["target_weights"])
    gross2 = sum(float(v) for v in st2["sleeve_allocations_usd"].values())
    alloc_hit = {k: round(gross2 * w, 4) for k, w in tw2.items()}
    alloc_hit["spot_perp_paper"] += 0.02005 * gross2
    alloc_hit["cross_dex_paper"] += 0.02005 * gross2
    alloc_hit["cex_dex_paper"] -= 0.02005 * gross2
    alloc_hit["hip3_paper"] -= 0.02005 * gross2
    st2["sleeve_allocations_usd"] = alloc_hit
    h.write_state_json(ap_dir / "state.json", st2)

    r_hit = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 8 * 3_600_000,
        daily_closes=closes,
    )
    assert r_hit["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_hit["state"]["rebalances_count"] == 1
    assert r_hit["state"]["risk_telemetry"]["rebalance_reason"].startswith("deadband_l1_drift(")
    assert r_hit["state"]["risk_telemetry"]["pre_rebalance_l1_drift_pct"] >= 8.0


def test_f2_bva_cooldown_47_9h_blocked_vs_48_0h_allowed(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    cfg = h.build_config_if_supported(
        ap.AutopilotConfig,
        min_rebalance_interval_hours=48.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        default_hlp_apr_pct=0.0,
        default_tier0_lending_apr_pct=0.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=0.0,
        cta_funding_cost_apr_pct=0.0,
        cta_turnover_cost_bps=0.0,
    )
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)

    t_rebal = e2e_base_now_ms + 4 * 3_600_000
    st = h.read_state_json(ap_dir / "state.json")
    gross = sum(float(v) for v in st["sleeve_allocations_usd"].values())
    st["sleeve_allocations_usd"]["spot_perp_paper"] += 0.04 * gross
    st["sleeve_allocations_usd"]["cross_dex_paper"] -= 0.04 * gross
    h.write_state_json(ap_dir / "state.json", st)
    r1 = ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=t_rebal, daily_closes=closes)
    assert r1["state"]["rebalances_count"] == 1

    st_blk = h.read_state_json(ap_dir / "state.json")
    gross_blk = sum(float(v) for v in st_blk["sleeve_allocations_usd"].values())
    st_blk["sleeve_allocations_usd"]["spot_perp_paper"] += 0.04 * gross_blk
    st_blk["sleeve_allocations_usd"]["cross_dex_paper"] -= 0.04 * gross_blk
    h.write_state_json(ap_dir / "state.json", st_blk)
    r_blk = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t_rebal + int(47.9 * 3_600_000),
        daily_closes=closes,
    )
    assert r_blk["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_blk["state"]["rebalances_count"] == 1

    r_ok = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t_rebal + 48 * 3_600_000,
        daily_closes=closes,
    )
    assert r_ok["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_ok["state"]["rebalances_count"] == 2


def test_f2_bva_hard_limit_breach_bypasses_cooldown_and_ewma(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    cfg = h.build_config_if_supported(
        ap.AutopilotConfig,
        min_rebalance_interval_hours=72.0,
        target_weight_ewma_alpha=0.2,
        min_tick_spacing_min=0.0,
        default_hlp_apr_pct=0.0,
        default_tier0_lending_apr_pct=0.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=0.0,
        cta_funding_cost_apr_pct=0.0,
        cta_turnover_cost_bps=0.0,
    )
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)

    t_rebal = e2e_base_now_ms + 2 * 3_600_000
    st = h.read_state_json(ap_dir / "state.json")
    st["last_rebalance_ms"] = t_rebal
    tw = dict(st["target_weights"])
    gross = sum(float(v) for v in st["sleeve_allocations_usd"].values())
    alloc_safe = {k: round(gross * w, 2) for k, w in tw.items()}
    delta_safe = 0.0549 * gross - alloc_safe["crisis_cta"]
    alloc_safe["crisis_cta"] += delta_safe
    alloc_safe["spot_perp_paper"] -= delta_safe
    st["sleeve_allocations_usd"] = alloc_safe
    st["target_weights"]["cross_dex_paper"] = 0.40
    h.write_state_json(ap_dir / "state.json", st)

    r_safe = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t_rebal + 3_600_000,
        daily_closes=closes,
    )
    assert r_safe["state"]["risk_telemetry"]["rebalanced_this_tick"] is False

    # Case A: crisis_cta = 5.51% (> max_directional_weight 5.0% + 0.5% = 5.5%) -> hard_limit_breach
    st_a = h.read_state_json(ap_dir / "state.json")
    gross_a = sum(float(v) for v in st_a["sleeve_allocations_usd"].values())
    alloc_a = dict(st_a["sleeve_allocations_usd"])
    delta_a = 0.0551 * gross_a - alloc_a["crisis_cta"]
    alloc_a["crisis_cta"] += delta_a
    alloc_a["spot_perp_paper"] -= delta_a
    st_a["sleeve_allocations_usd"] = alloc_a
    st_a["target_weights"]["cross_dex_paper"] = 0.40
    h.write_state_json(ap_dir / "state.json", st_a)

    r_cta = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t_rebal + 2 * 3_600_000,
        daily_closes=closes,
    )
    assert r_cta["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_cta["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"
    assert r_cta["state"]["target_weights"]["cross_dex_paper"] < 0.25

    # Case B: tier0_lending_reserve = 7.9% (< 10% - 2% = 8.0%) -> hard_limit_breach
    st_b = h.read_state_json(ap_dir / "state.json")
    gross_b = sum(float(v) for v in st_b["sleeve_allocations_usd"].values())
    alloc_b = dict(st_b["sleeve_allocations_usd"])
    delta_b = alloc_b["tier0_lending_reserve"] - 0.079 * gross_b
    alloc_b["tier0_lending_reserve"] -= delta_b
    alloc_b["spot_perp_paper"] += delta_b
    st_b["sleeve_allocations_usd"] = alloc_b
    st_b["target_weights"]["cross_dex_paper"] = 0.40
    h.write_state_json(ap_dir / "state.json", st_b)

    r_t0 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t_rebal + 3 * 3_600_000,
        daily_closes=closes,
    )
    assert r_t0["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_t0["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"
    assert r_t0["state"]["target_weights"]["cross_dex_paper"] < 0.25


def test_f2_bva_ewma_alpha_02_smoothing_exact(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    default_cfg = ap.AutopilotConfig()
    assert default_cfg.target_weight_ewma_alpha == pytest.approx(0.2)
    assert default_cfg.rebalance_deadband_pct == pytest.approx(3.0)
    assert default_cfg.rebalance_l1_deadband_pct == pytest.approx(8.0)
    assert 48.0 <= default_cfg.min_rebalance_interval_hours <= 72.0

    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    ap_raw_dir = e2e_data_root / "hl_autopilot_raw"
    cfg = h.build_config_if_supported(ap.AutopilotConfig, min_tick_spacing_min=0.0)
    cfg_raw = h.build_config_if_supported(
        ap.AutopilotConfig,
        min_tick_spacing_min=0.0,
        target_weight_ewma_alpha=1.0,
    )
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_raw_dir, cfg=cfg_raw, now_ms=e2e_base_now_ms, daily_closes=closes)

    for d in (ap_dir, ap_raw_dir):
        st = h.read_state_json(d / "state.json")
        st["target_weights"]["cross_dex_paper"] = 0.40
        st["target_weights"]["spot_perp_paper"] = 0.05
        st["target_weights"]["cex_dex_paper"] = max(
            0.0,
            1.0 - sum(v for k, v in st["target_weights"].items() if k != "cex_dex_paper"),
        )
        h.write_state_json(d / "state.json", st)

    r_raw = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_raw_dir,
        cfg=cfg_raw,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        daily_closes=closes,
    )
    r2 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        daily_closes=closes,
    )
    w_raw = r_raw["state"]["target_weights"]["cross_dex_paper"]
    w_next = r2["state"]["target_weights"]
    assert w_next["cross_dex_paper"] == pytest.approx(0.2 * w_raw + 0.8 * 0.40, abs=0.01)
    assert sum(w_next.values()) == pytest.approx(1.0, abs=1e-4)


def test_f2_negative_zero_and_negative_weight_clamping(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    ap_dir = e2e_data_root / "hl_autopilot"
    cfg = h.build_config_if_supported(ap.AutopilotConfig, min_tick_spacing_min=0.0)
    closes = _flat_cta_closes()
    ap.run_autopilot_tick(data_root=e2e_data_root, state_dir=ap_dir, cfg=cfg, now_ms=e2e_base_now_ms, daily_closes=closes)

    st = h.read_state_json(ap_dir / "state.json")
    st["target_weights"] = {"hip3_paper": -0.20, "spot_perp_paper": 1.20}
    h.write_state_json(ap_dir / "state.json", st)

    r2 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        daily_closes=closes,
    )
    tw = r2["state"]["target_weights"]
    assert all(math.isfinite(float(w)) and 0.0 <= float(w) <= 1.0 for w in tw.values())
    assert sum(tw.values()) == pytest.approx(1.0, abs=1e-4)
    assert r2["state"]["gross_equity_usd"] > 0.0

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    sleeves["zero_eq_sleeve"] = {"active": True, "equity_usd": 0.0, "positions_count": 0, "returns": []}
    sleeves["hip3_paper"]["equity_usd"] = 0.0
    sleeves["hip3_paper"]["returns"] = []
    w_direct = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert all(math.isfinite(float(w)) and 0.0 <= float(w) <= 1.0 for w in w_direct.values())
    assert sum(w_direct.values()) == pytest.approx(1.0, abs=1e-4)


# === F3: HLP Reserve Activation & Look-Through Squeeze ===


def test_f3_bva_hlp_reserve_8_to_10_pct_bounds(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    for target_hlp, expected in ((0.08, 0.08), (0.09, 0.09), (0.10, 0.10)):
        cfg = h.build_config_if_supported(
            ap.AutopilotConfig,
            target_hlp_reserve_weight=target_hlp,
            target_reserve_weight=0.10 + target_hlp,
        )
        w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
        assert w["hlp_savings_reserve"] == pytest.approx(expected, abs=1e-4)

    cfg_over = h.build_config_if_supported(
        ap.AutopilotConfig,
        target_hlp_reserve_weight=0.15,
        target_reserve_weight=0.25,
    )
    res_over = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg_over,
        now_ms=e2e_base_now_ms,
        daily_closes=_flat_cta_closes(),
    )
    assert res_over["state"]["target_weights"]["hlp_savings_reserve"] <= 0.10 + 1e-4


def test_f3_bva_tier0_lending_reserve_30_to_35_pct_active_sleeves(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    _seed_five_active_sleeves(e2e_data_root, deployed_frac=0.73, now_ms=e2e_base_now_ms)
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    cfg_sweep = h.build_config_if_supported(
        ap.AutopilotConfig,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
    )
    w_sweep = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg_sweep)
    assert 0.08 - 1e-4 <= w_sweep["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert 0.30 - 1e-4 <= w_sweep["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert sum(w_sweep.values()) == pytest.approx(1.0, abs=1e-4)

    _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
    sleeves_full = ap.collect_desk_sleeve_metrics(e2e_data_root)
    cfg_res = h.build_config_if_supported(ap.AutopilotConfig, target_reserve_weight=0.39)
    w_res = ap.compute_autopilot_target_weights(sleeves_full, cta_active=True, cfg=cfg_res)
    assert 0.08 - 1e-4 <= w_res["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert 0.30 - 1e-4 <= w_res["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert sum(w_res.values()) == pytest.approx(1.0, abs=1e-4)


def test_f3_bva_look_through_hlp_squeeze_boundary(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    for share in (0.25, 0.50, 1.00):
        _seed_five_active_sleeves(e2e_data_root, deployed_frac=1.0, now_ms=e2e_base_now_ms)
        h.seed_sleeve_state(
            e2e_data_root,
            "spot_perp_paper",
            equity_usd=100_000.0,
            positions={"ETH": {"notional_usd": (1.0 - share) * 90_000.0}},
            free_cash_usd=0.0,
            hlp_reserve_usd=100_000.0 * share,
            tick_returns=[0.001] * 6,
            base_ts_ms=e2e_base_now_ms,
        )
        sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
        w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=ap.AutopilotConfig())
        assert w["hlp_savings_reserve"] >= 0.0
        assert w["hlp_savings_reserve"] + w["spot_perp_paper"] * share <= 0.10 + 1e-4
        assert w["spot_perp_paper"] <= (0.10 / share) + 1e-4
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


def test_f3_corner_zero_active_sleeves_fallback() -> None:
    reserves_only = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    w_cta = ap.compute_autopilot_target_weights(reserves_only, cta_active=True, cfg=ap.AutopilotConfig())
    assert w_cta["hlp_savings_reserve"] == pytest.approx(0.09, abs=1e-4)
    assert w_cta["tier0_lending_reserve"] == pytest.approx(0.86, abs=1e-4)
    assert w_cta["crisis_cta"] == pytest.approx(0.05, abs=1e-4)
    for mn_key in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "stat_arb_paper"):
        assert w_cta[mn_key] == 0.0

    w_no_cta = ap.compute_autopilot_target_weights(reserves_only, cta_active=False, cfg=ap.AutopilotConfig())
    assert w_no_cta["hlp_savings_reserve"] == pytest.approx(0.09, abs=1e-4)
    assert w_no_cta["tier0_lending_reserve"] == pytest.approx(0.91, abs=1e-4)
    assert w_no_cta["crisis_cta"] == 0.0


def test_f3_negative_corrupt_negative_or_excess_hlp_reserve_clamped(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    for bad_hlp in (-10_000.0, 150_000.0):
        h.seed_sleeve_state(
            e2e_data_root,
            "spot_perp_paper",
            equity_usd=100_000.0,
            positions={"ETH": {"notional_usd": 50_000.0}},
            free_cash_usd=10_000.0,
            hlp_reserve_usd=bad_hlp,
            tick_returns=[0.001] * 6,
            base_ts_ms=e2e_base_now_ms,
        )
        sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
        share = sleeves["spot_perp_paper"]["internal_hlp_share"]
        assert 0.0 <= share <= 1.0
        w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=ap.AutopilotConfig())
        assert 0.0 <= w["hlp_savings_reserve"] <= 0.10 + 1e-4
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in w.values())
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


# === F4: Unified Free-Cash Auto-Sweep & 0-Position Treasury Pool ===


def test_f4_bva_margin_buffer_10pct_boundary_exact() -> None:
    r_at = ap.compute_treasury_auto_sweep(100_000.0, 90_000.0, 1, margin_buffer_share=0.10)
    assert r_at.free_cash_usd == pytest.approx(10_000.0)
    assert r_at.swept_treasury_usd == 0.0

    r_above = ap.compute_treasury_auto_sweep(100_000.0, 89_990.0, 1, margin_buffer_share=0.10)
    assert r_above.free_cash_usd == pytest.approx(10_000.0)
    assert r_above.swept_treasury_usd == pytest.approx(10.0)

    r_below = ap.compute_treasury_auto_sweep(100_000.0, 95_000.0, 1, margin_buffer_share=0.10)
    assert r_below.free_cash_usd == pytest.approx(5_000.0)
    assert r_below.swept_treasury_usd == 0.0


def test_f4_bva_zero_pos_centralized_treasury_and_signal_pullback() -> None:
    step1 = ap.compute_treasury_auto_sweep(100_000.0, 0.0, 0, lending_apr_pct=5.5, dt_hours=24.0)
    assert step1.margin_buffer_usd == 0.0
    assert step1.free_cash_usd == 0.0
    assert step1.swept_treasury_usd == pytest.approx(100_000.0)
    assert step1.in_centralized_treasury is True
    assert step1.tick_idle_yield_usd > 0.0

    st: dict[str, Any] = {"equity_usd": 100_000.0, "positions": {}}
    ap.apply_treasury_auto_sweep_to_state(st, step1)
    assert st["in_centralized_treasury"] is True
    assert st["swept_treasury_usd"] == pytest.approx(100_000.0)

    step2 = ap.compute_treasury_auto_sweep(
        100_000.0,
        30_000.0,
        1,
        prev_swept_treasury_usd=step1.swept_treasury_usd,
        lending_apr_pct=5.5,
        dt_hours=24.0,
        signal_triggered=True,
    )
    assert step2.free_cash_usd == pytest.approx(10_000.0)
    assert step2.swept_treasury_usd == pytest.approx(60_000.0)
    assert step2.capital_pulled_back_usd == pytest.approx(40_000.0)
    assert step2.capital_pullback_on_signal is True
    assert step2.in_centralized_treasury is False


def test_f4_bva_all_five_sleeves_0pos_treasury_and_zero_double_count(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    for name, eq in (
        ("spot_perp_paper", 100_000.0),
        ("cross_dex_paper", 50_000.0),
        ("cex_dex_paper", 100_000.0),
        ("hip3_paper", 50_000.0),
        ("stat_arb_paper", 100_000.0),
    ):
        sweep = ap.compute_treasury_auto_sweep(eq, 0.0, 0, lending_apr_pct=5.5, dt_hours=24.0)
        st: dict[str, Any] = {"equity_usd": eq, "starting_capital_usd": eq, "positions": {}}
        ap.apply_treasury_auto_sweep_to_state(st, sweep)
        st["cum_idle_yield_usd"] = 250.0
        st["last_tick_ms"] = e2e_base_now_ms
        dir_name = f"hl_{name}"
        h.write_state_json(e2e_data_root / dir_name / "state.json", st)

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    for name in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "stat_arb_paper"):
        assert sleeves[name]["in_centralized_treasury"] is True
        assert sleeves[name]["swept_treasury_usd"] > 0.0

    cfg = h.build_config_if_supported(
        ap.AutopilotConfig,
        starting_capital_usd=250_000.0,
        mgmt_fee_annual_pct=0.0,
        rebalance_cost_bps=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        daily_closes=_flat_cta_closes(),
    )
    assert res["state"]["gross_equity_usd"] == pytest.approx(250_000.0, abs=1.0)
    assert len(res["state"]["treasury_pool"]["sleeve_in_centralized_treasury"]) == 5


def test_f4_e2e_five_sleeve_runners_idle_sweep_and_pullback_contract(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    t1 = t0 + 4 * 3_600_000
    t2 = t0 + 8 * 3_600_000

    # 1. stat_arb_paper: 0 pos -> 0 pos (+4h yield) -> open pos (+8h pullback)
    flat_a = [2500.0] * 90
    flat_b = [50_000.0] * 90
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=7)
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        idle_cash_lending_apr_pct=5.5,
        treasury_margin_buffer_share=0.10,
    )
    sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=sa_cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": flat_a, "BTC": flat_b},
        live_marks={"ETH": 2500.0, "BTC": 50_000.0},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    sa_r1 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=sa_cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": flat_a, "BTC": flat_b},
        live_marks={"ETH": 2500.0, "BTC": 50_000.0},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert sa_r1["state"]["in_centralized_treasury"] is True
    assert sa_r1["state"]["swept_treasury_usd"] > 0.0
    assert sa_r1["state"]["free_cash_usd"] <= 1e-2
    sa_r2 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=sa_cfg,
        now_ms=t2,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(sa_r2["state"]["positions"]) >= 1
    assert sa_r2["state"]["in_centralized_treasury"] is False
    assert sa_r2["state"]["capital_pullback_on_signal"] is True
    assert sa_r2["state"]["free_cash_usd"] <= 0.10 * sa_r2["state"]["equity_usd"] + 1e-2

    # 2. spot_perp_paper
    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        tier0_lending_apr_pct=5.5,
        treasury_margin_buffer_share=0.10,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
    )
    spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=sp_cfg,
        now_ms=t0,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=0.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    sp_r1 = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=sp_cfg,
        now_ms=t1,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=0.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert sp_r1["state"]["in_centralized_treasury"] is True
    assert sp_r1["state"]["swept_treasury_usd"] > 0.0
    assert sp_r1["state"]["free_cash_usd"] <= 1e-2
    sp_r2 = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=sp_cfg,
        now_ms=t2,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(sp_r2["state"]["positions"]) >= 1
    assert sp_r2["state"]["in_centralized_treasury"] is False
    assert sp_r2["state"]["capital_pullback_on_signal"] is True
    assert sp_r2["state"]["free_cash_usd"] <= 0.10 * sp_r2["state"]["equity_usd"] + 1e-2

    # 3. cross_dex_paper
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        idle_cash_lending_apr_pct=5.5,
        margin_buffer_share=0.10,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
    )
    xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=xd_cfg,
        now_ms=t0,
        hl_quotes={},
        lighter_quotes={},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    xd_r1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=xd_cfg,
        now_ms=t1,
        hl_quotes={},
        lighter_quotes={},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert xd_r1["state"]["in_centralized_treasury"] is True
    assert xd_r1["state"]["swept_treasury_usd"] > 0.0
    assert xd_r1["state"]["free_cash_usd"] <= 1e-2
    xd_r2 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=xd_cfg,
        now_ms=t2,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert len(xd_r2["state"]["positions"]) >= 1
    assert xd_r2["state"]["in_centralized_treasury"] is False
    assert xd_r2["state"]["capital_pullback_on_signal"] is True
    assert xd_r2["state"]["free_cash_usd"] <= 0.10 * xd_r2["state"]["equity_usd"] + 1e-2

    # 4. cex_dex_paper
    cd_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        idle_cash_lending_apr_pct=5.5,
        min_cash_buffer_share=0.10,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=True,
    )
    cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cd_cfg,
        now_ms=t0,
        hl_quotes={},
        cex_quotes_by_venue={},
        book_fetcher=e2e_book_fetcher,
    )
    cd_r1 = cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cd_cfg,
        now_ms=t1,
        hl_quotes={},
        cex_quotes_by_venue={},
        book_fetcher=e2e_book_fetcher,
    )
    assert cd_r1["state"]["in_centralized_treasury"] is True
    assert cd_r1["state"]["swept_treasury_usd"] > 0.0
    assert cd_r1["state"]["free_cash_usd"] <= 1e-2
    cd_r2 = cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cd_cfg,
        now_ms=t2,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert len(cd_r2["state"]["positions"]) >= 1
    assert cd_r2["state"]["in_centralized_treasury"] is False
    assert cd_r2["state"]["capital_pullback_on_signal"] is True
    assert cd_r2["state"]["free_cash_usd"] <= 0.10 * cd_r2["state"]["equity_usd"] + 1e-2

    # 5. hip3_paper
    h3_cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        idle_cash_lending_apr_pct=5.5,
        margin_buffer_share=0.10,
        min_clean_streak=1,
        block_off_hours_entries=False,
        use_ewma_entry_gate=False,
    )
    h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=h3_cfg,
        now_ms=t0,
        markets=[],
        book_fetcher=e2e_book_fetcher,
    )
    h3_r1 = h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=h3_cfg,
        now_ms=t1,
        markets=[],
        book_fetcher=e2e_book_fetcher,
    )
    assert h3_r1["state"]["in_centralized_treasury"] is True
    assert h3_r1["state"]["swept_treasury_usd"] > 0.0
    assert h3_r1["state"]["free_cash_usd"] <= 1e-2
    h3_r2 = h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=h3_cfg,
        now_ms=t2,
        markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)),
        book_fetcher=e2e_book_fetcher,
    )
    assert len(h3_r2["state"]["positions"]) >= 1
    assert h3_r2["state"]["in_centralized_treasury"] is False
    assert h3_r2["state"]["capital_pullback_on_signal"] is True
    assert h3_r2["state"]["free_cash_usd"] <= 0.10 * h3_r2["state"]["equity_usd"] + 1e-2


def test_f4_bva_margin_buffer_share_above_10pct_clamped() -> None:
    res = ap.compute_treasury_auto_sweep(100_000.0, 40_000.0, 2, margin_buffer_share=0.25)
    assert res.margin_buffer_usd == pytest.approx(10_000.0)
    assert res.free_cash_usd == pytest.approx(10_000.0)
    assert res.swept_treasury_usd == pytest.approx(50_000.0)


def test_f4_negative_zero_equity_and_overlocked_margin() -> None:
    res_a = ap.compute_treasury_auto_sweep(0.0, 0.0, 0)
    assert res_a.free_cash_usd == 0.0
    assert res_a.swept_treasury_usd == 0.0
    assert res_a.in_centralized_treasury is False

    res_b = ap.compute_treasury_auto_sweep(100_000.0, 120_000.0, 1, lending_apr_pct=-5.0, dt_hours=24.0)
    assert res_b.free_cash_usd == 0.0
    assert res_b.swept_treasury_usd == 0.0
    assert res_b.tick_idle_yield_usd == 0.0
    assert ap.accrue_treasury_yield(100_000.0, -5.0, 24.0) == 0.0


# === F5: Boros TTM & Spread Gate + Hold-to-Expiry ===


def test_f5_bva_breakeven_ttm_ratio_024_025_026(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    # At TTM=28d, 0.25*TTM = 7.0d. With edge=10.0%, breakeven_days = rt_bps * 0.365.
    cases = [
        ("r024", 8.41, 1),   # 18.41 * 0.365 = 6.72d (0.24 * TTM)
        ("r025", 9.17, 1),   # 19.17 * 0.365 = 7.00d (0.25 * TTM)
        ("r026", 9.95, 0),   # 19.95 * 0.365 = 7.28d (0.26 * TTM)
    ]
    for label, perp_rt_bps, expected_cnt in cases:
        cfg = h.build_config_if_supported(
            bp.BorosPaperConfig,
            perp_round_trip_cost_bps=perp_rt_bps,
            boros_fee_bps=10.0,
            max_breakeven_ttm_ratio=0.25,
        )
        snap = h.make_boros_snapshot(
            [
                h.make_boros_market(
                    market_id=501,
                    days_to_maturity=28.0,
                    best_bid_apr_pct=18.0,
                    best_ask_apr_pct=18.5,
                    floating_apr_pct=8.0,
                )
            ],
            observed_at_ms=e2e_base_now_ms,
        )
        res = bp.run_boros_paper_tick(state_dir=tmp_path / label, cfg=cfg, now_ms=e2e_base_now_ms, snapshot=snap)
        assert len(res["state"]["positions"]) == expected_cnt


def test_f5_bva_abs_spread_3_99_vs_4_00_pct(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        bp.BorosPaperConfig,
        min_spread_apr_pct=4.0,
    )
    # TTM=72d so 0.25*TTM = 18.0d > 17.34d breakeven at 4.00% edge
    snap_short_reject = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=502,
                days_to_maturity=72.0,
                best_bid_apr_pct=11.99,
                best_ask_apr_pct=12.50,
                floating_apr_pct=8.00,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res_rej_short = bp.run_boros_paper_tick(
        state_dir=tmp_path / "rej_short", cfg=cfg, now_ms=e2e_base_now_ms, snapshot=snap_short_reject
    )
    assert len(res_rej_short["state"]["positions"]) == 0

    snap_long_reject = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=503,
                days_to_maturity=72.0,
                best_bid_apr_pct=3.50,
                best_ask_apr_pct=4.01,
                floating_apr_pct=8.00,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res_rej_long = bp.run_boros_paper_tick(
        state_dir=tmp_path / "rej_long", cfg=cfg, now_ms=e2e_base_now_ms, snapshot=snap_long_reject
    )
    assert len(res_rej_long["state"]["positions"]) == 0

    snap_accept = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=504,
                days_to_maturity=72.0,
                best_bid_apr_pct=12.00,
                best_ask_apr_pct=12.50,
                floating_apr_pct=8.00,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res_acc = bp.run_boros_paper_tick(
        state_dir=tmp_path / "acc", cfg=cfg, now_ms=e2e_base_now_ms, snapshot=snap_accept
    )
    assert len(res_acc["state"]["positions"]) == 1


def test_f5_bva_ttm_below_and_at_min_days_to_maturity(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    snap_below = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=505,
                days_to_maturity=6.99,
                best_bid_apr_pct=48.0,
                best_ask_apr_pct=48.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res_below = bp.run_boros_paper_tick(state_dir=tmp_path / "below", now_ms=e2e_base_now_ms, snapshot=snap_below)
    assert len(res_below["state"]["positions"]) == 0

    snap_at = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=506,
                days_to_maturity=7.00,
                best_bid_apr_pct=48.0,
                best_ask_apr_pct=48.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res_at = bp.run_boros_paper_tick(state_dir=tmp_path / "at", now_ms=e2e_base_now_ms, snapshot=snap_at)
    assert len(res_at["state"]["positions"]) == 1


def test_f5_bva_hold_locked_yu_to_expiry_rejects_churn_on_minor_dip(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    d = e2e_sleeve_dirs["hl_boros_paper"]
    snap1 = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=507,
                days_to_maturity=28.0,
                best_bid_apr_pct=18.0,
                best_ask_apr_pct=18.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res1 = bp.run_boros_paper_tick(state_dir=d, now_ms=e2e_base_now_ms, snapshot=snap1)
    assert len(res1["state"]["positions"]) == 1

    # Minor negative dip (-2.5% vs entry fixed) well before expiry must NOT churn closed
    snap2 = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=507,
                days_to_maturity=27.0,
                best_bid_apr_pct=18.0,
                best_ask_apr_pct=18.5,
                floating_apr_pct=20.5,
            )
        ],
        observed_at_ms=e2e_base_now_ms + 24 * 3_600_000,
    )
    res2 = bp.run_boros_paper_tick(state_dir=d, now_ms=e2e_base_now_ms + 24 * 3_600_000, snapshot=snap2)
    assert len(res2["state"]["positions"]) == 1
    assert not any(t.get("action") == "CLOSE" for t in res2["trades"])

    # Expiry settlement closes cleanly at maturity (days_to_maturity == 0.0)
    snap3 = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=507,
                days_to_maturity=0.0,
                best_bid_apr_pct=18.0,
                best_ask_apr_pct=18.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms + 48 * 3_600_000,
    )
    res3 = bp.run_boros_paper_tick(state_dir=d, now_ms=e2e_base_now_ms + 48 * 3_600_000, snapshot=snap3)
    assert len(res3["state"]["positions"]) == 0
    assert res3["state"]["closed_trades_count"] == 1


def test_f5_negative_zero_and_negative_ttm_rejected(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    assert boros_ff.compute_boros_ttm_lock_hurdle_apr(0.0) == pytest.approx(999.0)
    assert boros_ff.compute_boros_ttm_lock_hurdle_apr(-2.5) == pytest.approx(999.0)

    for idx, ttm in enumerate((0.0, -2.5)):
        snap = h.make_boros_snapshot(
            [
                h.make_boros_market(
                    market_id=510 + idx,
                    days_to_maturity=ttm,
                    best_bid_apr_pct=30.0,
                    best_ask_apr_pct=30.5,
                    floating_apr_pct=5.0,
                )
            ],
            observed_at_ms=e2e_base_now_ms,
        )
        res = bp.run_boros_paper_tick(state_dir=tmp_path / f"ttm_{idx}", now_ms=e2e_base_now_ms, snapshot=snap)
        assert len(res["state"]["positions"]) == 0
        assert res["state"]["equity_usd"] == pytest.approx(res["state"]["starting_capital_usd"])


def test_f5_negative_missing_quotes_and_non_actionable_rejected(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    snap_missing = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=520,
                days_to_maturity=28.0,
                best_bid_apr_pct=None,
                best_ask_apr_pct=None,
                floating_apr_pct=5.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    r_miss = bp.run_boros_paper_tick(state_dir=tmp_path / "miss", now_ms=e2e_base_now_ms, snapshot=snap_missing)
    assert len(r_miss["state"]["positions"]) == 0

    snap_inactive = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=521,
                days_to_maturity=28.0,
                best_bid_apr_pct=25.0,
                best_ask_apr_pct=25.5,
                floating_apr_pct=5.0,
                is_actionable=False,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    r_inact = bp.run_boros_paper_tick(state_dir=tmp_path / "inact", now_ms=e2e_base_now_ms, snapshot=snap_inactive)
    assert len(r_inact["state"]["positions"]) == 0


# === F6: HIP-3 Oracle Divergence Block & Exemptions ===


def test_f6_bva_oracle_div_5_00_allowed_vs_5_01_blocked(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    # Default Hip3PaperConfig must enforce median_oracle_div_bps <= 5.0 for non-exempt symbols
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        min_clean_streak=1,
        block_off_hours_entries=False,
        use_ewma_entry_gate=False,
    )
    pair_ok = h.make_hip3_market_pair("NVDA", oracle_div_bps=5.00, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    r_ok = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "div_500",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=list(pair_ok),
        book_fetcher=e2e_book_fetcher,
    )
    assert "NVDA" in r_ok["state"]["positions"]

    pair_blk = h.make_hip3_market_pair("NVDA", oracle_div_bps=5.01, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    r_blk = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "div_501",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=list(pair_blk),
        book_fetcher=e2e_book_fetcher,
    )
    assert "NVDA" not in r_blk["state"]["positions"]
    assert len(r_blk["state"]["positions"]) == 0


def test_f6_bva_all_four_exempt_symbols_pass_above_5bps(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    exempt = ("SKHX", "AAOI", "UNITREE", "TTWO")
    books = {}
    for sym in exempt:
        books[f"xyz:{sym}"] = h.make_l2_book(120.0, spread_bps=2.0)
        books[f"io:{sym}"] = h.make_l2_book(120.0, spread_bps=2.0)
    bf = h.make_book_fetcher(books)
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        max_median_oracle_div_bps=5.0,
        min_clean_streak=1,
        block_off_hours_entries=False,
        use_ewma_entry_gate=False,
    )
    for sym in exempt:
        pair = h.make_hip3_market_pair(sym, oracle_div_bps=8.5, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
        res = h3p.run_hip3_paper_tick(
            state_dir=tmp_path / f"ex_{sym}",
            cfg=cfg,
            now_ms=e2e_base_now_ms,
            markets=list(pair),
            book_fetcher=bf,
        )
        assert sym in res["state"]["positions"], f"Exempt symbol {sym} must bypass 5.0 bps oracle block"


def test_f6_bva_exempt_vs_non_exempt_filtering_same_tick(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "xyz:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "io:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "xyz:TTWO": h.make_l2_book(120.0, spread_bps=2.0),
            "io:TTWO": h.make_l2_book(120.0, spread_bps=2.0),
        }
    )
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        max_median_oracle_div_bps=5.0,
        min_clean_streak=1,
        block_off_hours_entries=False,
        use_ewma_entry_gate=False,
    )
    nvda_s, nvda_l = h.make_hip3_market_pair("NVDA", oracle_div_bps=5.5, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    ttwo_s, ttwo_l = h.make_hip3_market_pair("TTWO", oracle_div_bps=5.5, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    res = h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[nvda_s, nvda_l, ttwo_s, ttwo_l],
        book_fetcher=bf,
    )
    assert "TTWO" in res["state"]["positions"]
    assert "NVDA" not in res["state"]["positions"]


def test_f6_bva_live_oracle_div_exit_35_00_vs_35_01(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        min_clean_streak=1,
        exit_oracle_div_bps=35.0,
        oracle_div_confirm_ticks=1,
        block_off_hours_entries=False,
        use_ewma_entry_gate=False,
    )
    d = e2e_sleeve_dirs["hl_hip3_paper"]
    p1 = h.make_hip3_market_pair("NVDA", oracle_div_bps=1.0, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    r1 = h3p.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=list(p1), book_fetcher=e2e_book_fetcher)
    assert "NVDA" in r1["state"]["positions"]

    p2 = h.make_hip3_market_pair("NVDA", oracle_div_bps=35.00, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    r2 = h3p.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 3_600_000, markets=list(p2), book_fetcher=e2e_book_fetcher)
    assert "NVDA" in r2["state"]["positions"]

    p3 = h.make_hip3_market_pair("NVDA", oracle_div_bps=35.01, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    r3 = h3p.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 2 * 3_600_000, markets=list(p3), book_fetcher=e2e_book_fetcher)
    assert "NVDA" not in r3["state"]["positions"]
    assert r3["trades"][-1]["exit_reason"] == "oracle_divergence"


def test_f6_negative_zero_and_negative_oracle_px_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(h3p.Hip3PaperConfig, min_clean_streak=1, block_off_hours_entries=False, use_ewma_entry_gate=False)
    for idx, bad_ora in enumerate((0.0, -120.0)):
        s_mkt, l_mkt = h.make_hip3_market_pair("NVDA", oracle_div_bps=1.0, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
        bad_s = hip3_arb.Hip3BuilderMarket(**{**s_mkt.to_dict(), "oracle_px": bad_ora})
        res = h3p.run_hip3_paper_tick(
            state_dir=tmp_path / f"ora_{idx}",
            cfg=cfg,
            now_ms=e2e_base_now_ms,
            markets=[bad_s, l_mkt],
            book_fetcher=e2e_book_fetcher,
        )
        assert len(res["state"]["positions"]) == 0
        assert res["state"]["equity_usd"] == pytest.approx(res["state"]["starting_capital_usd"])


def test_f6_negative_nan_oracle_px_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(h3p.Hip3PaperConfig, min_clean_streak=1, block_off_hours_entries=False, use_ewma_entry_gate=False)
    s_mkt, l_mkt = h.make_hip3_market_pair("NVDA", oracle_div_bps=1.0, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)
    nan_s = hip3_arb.Hip3BuilderMarket(**{**s_mkt.to_dict(), "oracle_px": float("nan"), "basis_vs_oracle_bps": float("nan")})
    res = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "ora_nan",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[nan_s, l_mkt],
        book_fetcher=e2e_book_fetcher,
    )
    assert len(res["state"]["positions"]) == 0
    assert math.isfinite(float(res["state"]["equity_usd"]))


# === F7: Carry Asymmetric Exit Hysteresis ===


def test_f7_bva_small_negative_apr_minus_5pct_held_across_carry_sleeves(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    t1 = t0 + 16 * 3_600_000
    t2 = t0 + 20 * 3_600_000

    # 1. hip3_paper (default exit thresholds must NOT exit at -5% APR)
    h3_cfg = h.build_config_if_supported(h3p.Hip3PaperConfig, min_clean_streak=1, block_off_hours_entries=False, use_ewma_entry_gate=False)
    h3_d = tmp_path / "h3"
    h3p.run_hip3_paper_tick(state_dir=h3_d, cfg=h3_cfg, now_ms=t0, markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=40.0, long_apr_pct=5.0, growth_mode=True)), book_fetcher=e2e_book_fetcher)
    h3_r = h3p.run_hip3_paper_tick(state_dir=h3_d, cfg=h3_cfg, now_ms=t1, markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=0.0, long_apr_pct=5.0, growth_mode=True)), book_fetcher=e2e_book_fetcher)
    assert len(h3_r["state"]["positions"]) == 1

    # 2. cross_dex_paper
    xd_cfg = h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False)
    xd_d = tmp_path / "xd"
    xdp.run_cross_dex_paper_tick(
        None, state_dir=xd_d, cfg=xd_cfg, now_ms=t0,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=40.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    xd_r = xdp.run_cross_dex_paper_tick(
        None, state_dir=xd_d, cfg=xd_cfg, now_ms=t1,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=0.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert len(xd_r["state"]["positions"]) == 1

    # 3. cex_dex_paper
    cd_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=True,
    )
    cd_d = tmp_path / "cd"
    cdp.run_cex_dex_paper_tick(
        state_dir=cd_d, cfg=cd_cfg, now_ms=t0,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    cd_r = cdp.run_cex_dex_paper_tick(
        state_dir=cd_d, cfg=cd_cfg, now_ms=t1,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=0.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert len(cd_r["state"]["positions"]) == 1

    # 4. spot_perp_paper
    sp_cfg = h.build_config_if_supported(spa.SpotPerpPaperConfig, min_clean_streak=1, enforce_settlement_window=False, require_hlp_hurdle=False)
    sp_d = tmp_path / "sp"
    spa.run_spot_perp_paper_tick(state_dir=sp_d, cfg=sp_cfg, now_ms=t0, markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)], book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    sp_r1 = spa.run_spot_perp_paper_tick(state_dir=sp_d, cfg=sp_cfg, now_ms=t1, markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-5.0)], book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    sp_r2 = spa.run_spot_perp_paper_tick(state_dir=sp_d, cfg=sp_cfg, now_ms=t2, markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-5.0)], book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    assert len(sp_r1["state"]["positions"]) == 1
    assert len(sp_r2["state"]["positions"]) == 1


def test_f7_bva_ewma_6_to_12h_exit_threshold_boundary(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    # Use exit_review_window_hours=4.0 to isolate EWMA(-18%) boundary without tripping 12h bleed ratio:
    # Case A: -14.0% APR for 3x4h ticks -> EWMA stays above -18% -> HELD
    # Case B: -20.5% APR for 3x4h ticks -> EWMA breaches -18% -> EXITS (without |spread| >= 22% triggering reverse entry)
    for sleeve, apr_val, should_hold in (
        ("xd_hold", -14.0, True),
        ("xd_exit", -20.5, False),
    ):
        cfg = h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            exit_review_window_hours=4.0,
        )
        d = tmp_path / sleeve
        xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=cfg, now_ms=t0,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=35.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        res = None
        for step in (1, 2, 3):
            res = xdp.run_cross_dex_paper_tick(
                None, state_dir=d, cfg=cfg, now_ms=t0 + step * 4 * 3_600_000,  # type: ignore[arg-type]
                hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=apr_val + 5.0)},
                lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
                extended_quotes={}, book_fetcher=e2e_book_fetcher,
            )
        assert res is not None
        if should_hold:
            assert len(res["state"]["positions"]) == 1
        else:
            assert len(res["state"]["positions"]) == 0
            assert res["state"]["closed_pairs_count"] == 1


def test_f7_bva_hard_flip_minus_40_to_60_immediate_vs_confirm(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    t1 = t0 + 4 * 3_600_000
    for label, apr_shock, expect_open in (("minus_39_9", -39.9, True), ("minus_60_1", -60.1, False)):
        xd_cfg = h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            hard_flip_apr_pct=-20.0,
            hard_flip_confirm_ticks=2,
            emergency_flip_apr_pct=-50.0,
        )
        d = tmp_path / f"xd_{label}"
        xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=xd_cfg, now_ms=t0,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=40.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        r = xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=xd_cfg, now_ms=t1,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=apr_shock + 5.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        assert (len(r["state"]["positions"]) == 1) is expect_open

        sp_cfg = h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            min_clean_streak=1,
            enforce_settlement_window=False,
            require_hlp_hurdle=False,
            hard_flip_apr_pct=-20.0,
            hard_flip_confirm_ticks=2,
            emergency_flip_apr_pct=-50.0,
        )
        d_sp = tmp_path / f"sp_{label}"
        spa.run_spot_perp_paper_tick(state_dir=d_sp, cfg=sp_cfg, now_ms=t0, markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)], book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
        r_sp = spa.run_spot_perp_paper_tick(state_dir=d_sp, cfg=sp_cfg, now_ms=t1, markets=[h.make_spot_perp_market("ETH", funding_apr_pct=apr_shock)], book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
        assert (len(r_sp["state"]["positions"]) == 1) is expect_open


def test_f7_bva_consecutive_ticks_below_minus_20_confirmation(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        hard_flip_apr_pct=-20.0,
        hard_flip_confirm_ticks=3,
        emergency_flip_apr_pct=-50.0,
        min_streak_spacing_hours=3.5,
    )
    d = tmp_path / "xd_3ticks"
    xdp.run_cross_dex_paper_tick(
        None, state_dir=d, cfg=xd_cfg, now_ms=t0,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=40.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    for step in (1, 2):
        r_hold = xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=xd_cfg, now_ms=t0 + step * 4 * 3_600_000,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-17.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        assert len(r_hold["state"]["positions"]) == 1

    r_exit = xdp.run_cross_dex_paper_tick(
        None, state_dir=d, cfg=xd_cfg, now_ms=t0 + 3 * 4 * 3_600_000,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-17.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert len(r_exit["state"]["positions"]) == 0


def test_f7_bva_expected_holding_loss_le_vs_gt_exit_cost(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    t1 = t0 + 4 * 3_600_000
    # -3% APR over 8h = ~0.27 bps bleed << ~10 bps exit cost -> HELD
    # -150% APR over 8h = ~13.7 bps bleed > ~10 bps exit cost -> EXITS
    for label, neg_apr, expect_open in (("bleed_le", -3.0, True), ("bleed_gt", -150.0, False)):
        cfg = h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            payback_bleed_exit_cost_ratio=1.0,
            exit_cost_bleed_ratio=1.0,
            exit_review_window_hours=8.0,
            min_hold_hours_before_soft_exit=0.0,
            min_negative_exit_ticks=1,
            exit_apr_pct=-2.0,
            hard_flip_apr_pct=-40.0,
            hard_flip_confirm_ticks=1,
            emergency_flip_apr_pct=-200.0,
        )
        d = tmp_path / label
        xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=cfg, now_ms=t0,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=40.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        r = xdp.run_cross_dex_paper_tick(
            None, state_dir=d, cfg=cfg, now_ms=t1,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=neg_apr + 5.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        assert (len(r["state"]["positions"]) == 1) is expect_open


def test_f7_negative_missing_quotes_do_not_immediate_close(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    t0 = e2e_base_now_ms
    t1 = t0 + 4 * 3_600_000
    xd_cfg = h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False)
    xd_d = tmp_path / "xd"
    xdp.run_cross_dex_paper_tick(
        None, state_dir=xd_d, cfg=xd_cfg, now_ms=t0,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=40.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    r_xd = xdp.run_cross_dex_paper_tick(
        None, state_dir=xd_d, cfg=xd_cfg, now_ms=t1,  # type: ignore[arg-type]
        hl_quotes={"BTC": h.make_dex_quote("hyperliquid", "BTC", mark_px=80_000.0, funding_apr_pct=5.0)},
        lighter_quotes={"BTC": h.make_dex_quote("lighter", "BTC", mark_px=80_000.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert len(r_xd["state"]["positions"]) == 1


# === F8: Carry Half-Life / Breakeven Entry Gate ===


def test_f8_bva_half_life_breakeven_ratio_2_49_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
            "@151": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
        }
    )
    # Cross-DEX: maker rt = 4.5 bps -> at spread=39.42% APR, be_hours = 10.0h.
    # With default_expected_half_life_hours = 24.89 -> ratio = 2.489 < 2.5 -> MUST reject.
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        hl_maker_fee_bps=1.5,
        lighter_fee_bps=0.0,
        bridge_drag_bps=1.5,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.0,
        min_half_life_to_breakeven_ratio=2.5,
        default_expected_half_life_hours=24.89,
    )
    r_xd = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=44.42)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    assert len(r_xd["state"]["positions"]) == 0

    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
    )
    sp_mkt_249 = h.make_spot_perp_market("ETH", funding_apr_pct=96.36)
    sp_mkt_249["expected_half_life_hours"] = 24.89  # breakeven=10.0h -> ratio=2.49 < 2.5
    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=sp_cfg,
        now_ms=e2e_base_now_ms,
        markets=[sp_mkt_249],
        book_fetcher=bf_zero,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_sp["state"]["positions"]) == 0
    assert "half_life_ratio<" in r_sp["scan"]["opportunities"][0]["reject_reason"]
    assert "half_life_missing" not in r_sp["scan"]["opportunities"][0]["reject_reason"]


def test_f8_bva_half_life_breakeven_ratio_2_50_accepted(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
            "@151": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
        }
    )
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        hl_maker_fee_bps=1.5,
        lighter_fee_bps=0.0,
        bridge_drag_bps=1.5,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.0,
        min_half_life_to_breakeven_ratio=2.5,
        default_expected_half_life_hours=25.01,
    )
    r_xd = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=44.42)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    assert len(r_xd["state"]["positions"]) == 1
    assert hasattr(xd_cfg, "min_half_life_to_breakeven_ratio")

    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
    )
    sp_mkt_250 = h.make_spot_perp_market("ETH", funding_apr_pct=96.36)
    sp_mkt_250["expected_half_life_hours"] = 25.01  # breakeven=10.0h -> ratio=2.50 >= 2.5
    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=sp_cfg,
        now_ms=e2e_base_now_ms,
        markets=[sp_mkt_250],
        book_fetcher=bf_zero,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_sp["state"]["positions"]) == 1
    assert r_sp["scan"]["opportunities"][0]["half_life_breakeven_ratio"] == pytest.approx(2.5, abs=0.01)


def test_f8_bva_half_life_breakeven_ratio_2_51_accepted(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
            "@151": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0),
        }
    )
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        hl_maker_fee_bps=1.5,
        lighter_fee_bps=0.0,
        bridge_drag_bps=1.5,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.0,
        min_half_life_to_breakeven_ratio=2.5,
        default_expected_half_life_hours=25.1,
    )
    r_xd = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=44.42)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    assert len(r_xd["state"]["positions"]) == 1
    assert hasattr(xd_cfg, "min_half_life_to_breakeven_ratio")

    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        require_hlp_hurdle=False,
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
    )
    sp_mkt_251 = h.make_spot_perp_market("ETH", funding_apr_pct=96.36)
    sp_mkt_251["expected_half_life_hours"] = 25.10  # breakeven=10.0h -> ratio=2.51 >= 2.5
    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=sp_cfg,
        now_ms=e2e_base_now_ms,
        markets=[sp_mkt_251],
        book_fetcher=bf_zero,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_sp["state"]["positions"]) == 1
    assert r_sp["scan"]["opportunities"][0]["half_life_breakeven_ratio"] == pytest.approx(2.51, abs=0.01)


def test_f8_negative_zero_or_negative_half_life_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    for idx, hl_h in enumerate((0.0, -5.0)):
        xd_cfg = h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            min_half_life_to_breakeven_ratio=2.5,
            default_expected_half_life_hours=hl_h,
        )
        r_xd = xdp.run_cross_dex_paper_tick(
            None, state_dir=tmp_path / f"xd_{idx}", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        assert len(r_xd["state"]["positions"]) == 0


def test_f8_negative_zero_or_negative_spread_infinite_breakeven_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    for idx, sp_apr in enumerate((0.0, -10.0)):
        r_xd = xdp.run_cross_dex_paper_tick(
            None, state_dir=tmp_path / f"xd_{idx}",  # type: ignore[arg-type]
            cfg=h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False),
            now_ms=e2e_base_now_ms,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=5.0 + sp_apr)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={}, book_fetcher=e2e_book_fetcher,
        )
        assert len(r_xd["state"]["positions"]) == 0
        r_sp = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path / f"sp_{idx}",
            cfg=h.build_config_if_supported(spa.SpotPerpPaperConfig, min_clean_streak=1, enforce_settlement_window=False, require_hlp_hurdle=False),
            now_ms=e2e_base_now_ms,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=sp_apr)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(8.0, 1e8),
        )
        assert len(r_sp["state"]["positions"]) == 0


# === F9: Cross-DEX & CEX-DEX Entry APR & Breakeven Gates ===


def test_f9_bva_entry_apr_19_9_rejected_vs_25_0_accepted_cross_dex(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    # Default CrossDexPaperConfig must forbid entry at < 20-25% APR
    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
    )
    r_low = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "low", cfg=cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=24.9)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" not in r_low["state"]["positions"]

    r_ok = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "ok", cfg=cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=30.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r_ok["state"]["positions"]


def test_f9_bva_entry_apr_19_9_rejected_vs_25_0_accepted_cex_dex(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0)})
    # Default entry_apr_pct (>= 20-25% APR) with low maker fees (rt=6.0 bps -> 21.0h payback @ 25%)
    cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=True,
        hl_maker_fee_bps=1.0,
        cex_maker_fee_bps=1.5,
        rebalance_drag_bps=0.5,
    )
    r_low = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "low", cfg=cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=24.9)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" not in r_low["state"]["positions"]

    r_219 = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "apr_219", cfg=cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=26.9)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" not in r_219["state"]["positions"]

    r_220 = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "apr_220", cfg=cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=27.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" in r_220["state"]["positions"]

    r_ok = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "ok", cfg=cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=30.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" in r_ok["state"]["positions"]


def test_f9_bva_maker_breakeven_24_0h_accepted_vs_24_1h_rejected(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=0.002, depth_per_level_usd=50_000.0)})
    # Maker mode: use_hl_maker_fee=True, hl_maker_fee_bps=1.5, bridge_drag_bps=1.5 -> rt = 4.5 bps.
    # For spread = 25% APR: 4.5 bps takes 4.5 / (0.25/8760*1e4) = 15.77h.
    # Use hl_maker_fee_bps=3.0 + bridge_drag_bps=2.5 (rt=8.5 bps) -> at spread=31.025% APR -> 24.0h, vs 30.896% -> 24.1h.
    cfg_xd = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        hl_maker_fee_bps=3.0,
        lighter_fee_bps=0.0,
        bridge_drag_bps=2.5,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.0,
    )
    r_xd_ok = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_240", cfg=cfg_xd, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=36.03)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    r_xd_rej = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_241", cfg=cfg_xd, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=35.89)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    assert "ETH" in r_xd_ok["state"]["positions"]
    assert "ETH" not in r_xd_rej["state"]["positions"]

    # CexDexPaperConfig maker mode: rt = 2 * (1.5 + 2.0 + 1.0) = 9.0 bps -> 24.0h at 32.85% vs 24.1h at 32.71%
    cfg_cd = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        hl_maker_fee_bps=1.5,
        cex_maker_fee_bps=2.0,
        rebalance_drag_bps=1.0,
        credit_entry_basis_in_breakeven=False,
    )
    r_cd_ok = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_240",
        cfg=cfg_cd,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=37.85)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    r_cd_rej = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_241",
        cfg=cfg_cd,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=37.71)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" in r_cd_ok["state"]["positions"]
    assert "ETH" not in r_cd_rej["state"]["positions"]


def test_f9_bva_taker_breakeven_36_0h_accepted_vs_36_1h_rejected(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_zero = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=0.0, depth_per_level_usd=50_000.0)})
    # Taker mode: default hl_fee_bps=4.5, lighter=0.0, bridge_drag_bps=1.5 -> rt = 10.5 bps.
    # At rt = 10.5 bps -> 36.0h requires spread = 10.5 / 36.0 * 8760 / 100 = 25.55% APR (>= 25% APR).
    # 36.1h corresponds to spread = 25.479% APR.
    cfg_xd = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=False,
        use_passive_alo=False,
        use_other_maker_alo=False,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.0,
        default_expected_half_life_hours=100.0,
    )
    r_xd_ok = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_360", cfg=cfg_xd, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=30.56)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    r_xd_rej = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_361", cfg=cfg_xd, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=30.47)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=bf_zero,
    )
    assert "ETH" in r_xd_ok["state"]["positions"]
    assert "ETH" not in r_xd_rej["state"]["positions"]

    # CexDexPaperConfig taker mode: rt = 2 * (4.5 + 5.0 + 1.0) = 21.0 bps -> 36.0h at 51.10% vs 36.1h at 50.95%
    cfg_cd = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=False,
        use_hl_maker_fee=False,
        use_passive_alo=False,
        credit_entry_basis_in_breakeven=False,
        default_expected_half_life_hours=100.0,
    )
    r_cd_ok = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_360",
        cfg=cfg_cd,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=56.10)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    r_cd_rej = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_361",
        cfg=cfg_cd,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=55.95)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=bf_zero,
    )
    assert "ETH" in r_cd_ok["state"]["positions"]
    assert "ETH" not in r_cd_rej["state"]["positions"]


def test_f9_negative_zero_and_negative_spread_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    r_xd = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd",  # type: ignore[arg-type]
        cfg=h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=10.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=10.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    assert len(r_xd["state"]["positions"]) == 0

    r_cd = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd",
        cfg=h.build_config_if_supported(cdp.CexDexPaperConfig, min_persistence_ticks=1, use_ewma_entry_gate=False),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert len(r_cd["state"]["positions"]) == 0


def test_f9_negative_zero_volume_and_empty_l2_book_rejected(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    xd_cfg = h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False)
    cd_cfg = h.build_config_if_supported(cdp.CexDexPaperConfig, min_persistence_ticks=1, use_ewma_entry_gate=False)
    empty_bf = lambda *args: ([], [])  # noqa: E731

    r_xd_vol = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_vol", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0, day_vol_usd=0.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0, day_vol_usd=0.0)},
        extended_quotes={}, book_fetcher=e2e_book_fetcher,
    )
    r_xd_l2 = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_l2", cfg=xd_cfg, now_ms=e2e_base_now_ms,  # type: ignore[arg-type]
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=empty_bf,
    )
    assert len(r_xd_vol["state"]["positions"]) == 0
    assert len(r_xd_l2["state"]["positions"]) == 0

    r_cd_vol = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_vol", cfg=cd_cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0, day_vol_usd=0.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0, day_vol_usd=0.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    r_cd_l2 = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_l2", cfg=cd_cfg, now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=empty_bf,
    )
    assert len(r_cd_vol["state"]["positions"]) == 0
    assert len(r_cd_l2["state"]["positions"]) == 0


# === F10: Spot+Perp Pre-Settlement EWMA Filter ===


def test_f10_bva_minute_14_and_15_utc_ge_45m_before_settlement_allowed(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    for label, ts_ms in (
        ("m14", e2e_base_now_ms - 60_000),  # :14 UTC (46m before :00)
        ("m15", e2e_base_now_ms),           # :15 UTC (45m before :00)
    ):
        res = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path / label,
            cfg=cfg,
            now_ms=ts_ms,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(8.0, 1e8),
        )
        assert len(res["state"]["positions"]) >= 1


def test_f10_bva_minute_16_utc_lt_45m_without_ewma_forbidden(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    # :16 UTC = 44m before :00 (< 45m) with fresh state (no 4-6h EWMA confirmation)
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "m16_no_ewma",
        cfg=cfg,
        now_ms=e2e_base_now_ms + 60_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(res["state"]["positions"]) == 0


def test_f10_bva_minute_16_utc_lt_45m_with_confirmed_4_to_6h_ewma_allowed(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    # Seed 5 hourly ticks at :05..:05 (blocked by :00..:10 whipsaw) so 4-6h positive EWMA builds without opening,
    # then evaluate at :16 UTC (44m before :00) -> confirmed 4-6h EWMA allows entry.
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    d = e2e_sleeve_dirs["hl_spot_perp_paper"]
    base_05 = e2e_base_now_ms - 10 * 60_000
    for h_back in (5, 4, 3, 2, 1):
        spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=base_05 - h_back * 3_600_000,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(8.0, 1e8),
        )
    res_16 = spa.run_spot_perp_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 60_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(res_16["state"]["positions"]) >= 1


def test_f10_bva_minute_59_vs_00_utc_wraparound(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    ts_59 = e2e_base_now_ms + 44 * 60_000
    ts_00 = e2e_base_now_ms + 45 * 60_000
    assert datetime.fromtimestamp(ts_59 / 1000.0, tz=timezone.utc).minute == 59
    assert datetime.fromtimestamp(ts_00 / 1000.0, tz=timezone.utc).minute == 0

    r_59 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "m59",
        cfg=cfg,
        now_ms=ts_59,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_59["state"]["positions"]) == 0

    assert spa.is_good_settlement_entry_window(ts_00) is False
    r_00 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "m00",
        cfg=cfg,
        now_ms=ts_00,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_00["state"]["positions"]) == 0


def test_f10_bva_minute_10_vs_11_post_settlement_whipsaw_boundary(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    ts_10 = e2e_base_now_ms - 5 * 60_000
    ts_11 = e2e_base_now_ms - 4 * 60_000
    assert spa.is_good_settlement_entry_window(ts_10) is False
    assert spa.is_good_settlement_entry_window(ts_11) is True

    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    r_10 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "m10",
        cfg=cfg,
        now_ms=ts_10,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    r_11 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "m11",
        cfg=cfg,
        now_ms=ts_11,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_10["state"]["positions"]) == 0
    assert len(r_11["state"]["positions"]) >= 1


def test_f10_negative_unconfirmed_spike_after_negative_ewma_at_minute_45(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enforce_settlement_window=True,
        min_clean_streak=1,
        require_hlp_hurdle=False,
    )
    d = e2e_sleeve_dirs["hl_spot_perp_paper"]
    for h_back in (5, 4, 3, 2, 1):
        spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=e2e_base_now_ms - h_back * 3_600_000,
            markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-5.0)],
            book_fetcher=e2e_book_fetcher,
            hlp_summary=(8.0, 1e8),
        )
    ts_45 = e2e_base_now_ms + 30 * 60_000
    assert datetime.fromtimestamp(ts_45 / 1000.0, tz=timezone.utc).minute == 45
    res_spike = spa.run_spot_perp_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=ts_45,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(res_spike["state"]["positions"]) == 0


# === F11: Carry Post-Only Maker (ALO) Execution ===


def test_f11_passive_alo_tight_1tick_and_wide_l2_non_crossing() -> None:
    tight_book = ([(2500.0, 5.0)], [(2500.1, 5.0)])
    spec_eth = h.make_asset_spec("ETH", sz_decimals=3)
    for side in ("buy", "sell"):
        for urg in (0.0, 1.0):
            q = mm_as.compute_passive_execution_quote(
                "ETH",
                side,
                l2_book=tight_book,
                spec=spec_eth,
                notional_usd=1000.0,
                urgency=urg,
            )
            assert q.tif == "Alo"
            assert q.post_only_safe is True
            assert q.halt_reason is None
            if side == "buy":
                assert q.limit_px < q.best_ask
            else:
                assert q.limit_px > q.best_bid

    wide_snap = h.make_as_l2_snapshot("PENDLE", mid_px=100.0, spread_bps=60.0, bid_sz1=5.0, ask_sz1=5.0)
    spec_alt = h.make_asset_spec("PENDLE", sz_decimals=2)
    for side in ("buy", "sell"):
        q = mm_as.compute_passive_execution_quote(
            "PENDLE",
            side,
            book=wide_snap,
            spec=spec_alt,
            notional_usd=1000.0,
        )
        assert q.post_only_safe is True
        assert q.expected_spread_capture_bps > 0.0
        assert q.used_fallback is False
        if side == "buy":
            assert q.limit_px < q.best_ask
        else:
            assert q.limit_px > q.best_bid


def test_f11_passive_alo_locked_and_crossed_l2_book_boundary() -> None:
    locked_book = ([(2500.0, 5.0)], [(2500.0, 5.0)])
    spec_eth = h.make_asset_spec("ETH", sz_decimals=3)
    q_buy = mm_as.compute_passive_execution_quote("ETH", "buy", l2_book=locked_book, spec=spec_eth, notional_usd=1000.0)
    assert q_buy.post_only_safe is True
    assert q_buy.limit_px < q_buy.best_ask

    q_sell = mm_as.compute_passive_execution_quote("ETH", "sell", l2_book=locked_book, spec=spec_eth, notional_usd=1000.0)
    assert q_sell.post_only_safe is True
    assert q_sell.limit_px > q_sell.best_bid

    floor_book = ([(0.1, 50.0)], [(0.1, 50.0)])
    spec_floor = h.make_asset_spec("TINY", sz_decimals=5)
    q_floor = mm_as.compute_passive_execution_quote("TINY", "buy", l2_book=floor_book, spec=spec_floor, notional_usd=100.0)
    assert q_floor.post_only_safe is False
    assert q_floor.halt_reason == "one_tick_floor_no_post_only_buy"

    for q_crossed in (
        mm_as.compute_passive_execution_quote(
            "ETH",
            "buy",
            l2_book=([(101.0, 5.0)], [(100.0, 5.0)]),
            notional_usd=1000.0,
        ),
        mm_as.compute_passive_execution_quote(
            "ETH",
            "sell",
            l2_book=([(101.0, 5.0)], [(100.0, 5.0)]),
            mid_px=100.5,
            notional_usd=1000.0,
        ),
        mm_as.compute_passive_execution_quote(
            "ETH",
            "buy",
            best_bid=101.0,
            best_ask=100.0,
            mid_px=100.5,
            spec=spec_eth,
            notional_usd=1000.0,
        ),
    ):
        assert q_crossed.halt_reason == "crossed_book"
        assert q_crossed.post_only_safe is False
        assert q_crossed.sz == 0.0
        assert q_crossed.notional_usd == 0.0
        assert q_crossed.used_l2_fallback is False
        assert math.isfinite(q_crossed.limit_px) and q_crossed.limit_px > 0.0

    crossed_snap = mm_as.L2BookSnapshot(
        coin="ETH",
        observed_ms=1_700_000_000_000,
        best_bid=101.0,
        best_ask=100.0,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=100.5,
        microprice=100.5,
        book_spread_bps=-100.0,
    )
    with pytest.raises(ValueError):
        mm_as.compute_passive_execution_quote("ETH", "buy", book=crossed_snap, notional_usd=1000.0)


def test_f11_passive_alo_unavailable_l2_fallback_vs_missing_all_refs_rejected() -> None:
    q_mid = mm_as.compute_passive_execution_quote(
        "ETH",
        "buy",
        l2_book=([], []),
        best_bid=None,
        best_ask=None,
        mid_px=2500.0,
        notional_usd=500.0,
    )
    assert q_mid.used_fallback is True
    assert q_mid.used_l2_fallback is True
    assert q_mid.fallback_reason == "mid_px_fallback_no_l2"
    assert q_mid.tif == "Alo"
    assert q_mid.post_only_safe is True
    assert q_mid.limit_px < q_mid.best_ask

    q_bbo = mm_as.compute_passive_execution_quote(
        "ETH",
        "sell",
        l2_book=None,
        best_bid=2499.5,
        best_ask=2500.5,
        notional_usd=500.0,
    )
    assert q_bbo.used_fallback is True
    assert q_bbo.fallback_reason == "bbo_only_no_l2_depth"
    assert q_bbo.limit_px > q_bbo.best_bid

    for bad_mid in (None, 0.0, -10.0, float("nan")):
        with pytest.raises(ValueError):
            mm_as.compute_passive_execution_quote(
                "ETH",
                "buy",
                l2_book=([], []),
                mid_px=bad_mid,
                reference_px=None,
                notional_usd=500.0,
            )


def test_f11_passive_alo_invalid_side_and_non_finite_size_or_notional_rejected() -> None:
    snap = h.make_as_l2_snapshot("ETH", mid_px=2500.0, spread_bps=8.0)
    for bad_side in ("", "hold", "flat"):
        with pytest.raises(ValueError):
            mm_as.compute_passive_execution_quote("ETH", bad_side, book=snap, notional_usd=500.0)

    bad_kwargs_list: list[dict[str, Any]] = [
        {"notional_usd": float("nan")},
        {"notional_usd": float("inf")},
        {"sz": float("nan")},
        {"notional_usd": 500.0, "maker_fee_bps": float("inf")},
        {"notional_usd": 500.0, "sigma_tau_bps": float("nan")},
    ]
    for kw in bad_kwargs_list:
        with pytest.raises(ValueError):
            mm_as.compute_passive_execution_quote("ETH", "buy", book=snap, **kw)


def test_f11_passive_alo_sz_decimals_tick_rounding_and_sub_unit_size_floor() -> None:
    snap = h.make_as_l2_snapshot("ALT", mid_px=5.0025, spread_bps=10.0)
    q_zero = mm_as.compute_passive_execution_quote("ALT", "buy", book=snap, sz_decimals=0, notional_usd=4.0)
    assert q_zero.sz == 0.0
    assert q_zero.notional_usd == 0.0

    q_one = mm_as.compute_passive_execution_quote("ALT", "buy", book=snap, sz_decimals=0, notional_usd=6.0)
    assert q_one.sz == 1.0

    for bad_px in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            te.round_hl_price(bad_px, 2)

    assert te.round_hl_price(100_000.4, 5, side="buy") == pytest.approx(100_000.0)
    assert te.round_hl_price(100_000.4, 5, side="sell") == pytest.approx(100_001.0)


def test_f11_carry_sleeves_alo_maker_mode_and_empty_l2_rejection(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    empty_bf = lambda *args: ([], [])  # noqa: E731
    tight_bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=1.0),
            "@151": h.make_l2_book(2500.0, spread_bps=1.0),
            "xyz:NVDA": h.make_l2_book(120.0, spread_bps=1.0),
            "io:NVDA": h.make_l2_book(120.0, spread_bps=1.0),
        }
    )

    # 1. Empty L2 book must reject entries across all 4 carry sleeves
    r_sp_empty = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_empty",
        cfg=h.build_config_if_supported(spa.SpotPerpPaperConfig, min_clean_streak=1, enforce_settlement_window=False, require_hlp_hurdle=False),
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=empty_bf,
        hlp_summary=(8.0, 1e8),
    )
    assert len(r_sp_empty["state"]["positions"]) == 0
    assert any("thin_l2_book" in o["reject_reason"] for o in r_sp_empty["scan"]["opportunities"])

    r_xd_empty = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_empty",  # type: ignore[arg-type]
        cfg=h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, use_ewma_entry_gate=False),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=empty_bf,
    )
    r_cd_empty = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_empty",
        cfg=h.build_config_if_supported(cdp.CexDexPaperConfig, min_persistence_ticks=1, use_ewma_entry_gate=False),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=empty_bf,
    )
    r_h3_empty = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "h3_empty",
        cfg=h.build_config_if_supported(h3p.Hip3PaperConfig, min_clean_streak=1, block_off_hours_entries=False, use_ewma_entry_gate=False),
        now_ms=e2e_base_now_ms,
        markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)),
        book_fetcher=empty_bf,
    )
    assert len(r_xd_empty["state"]["positions"]) == 0
    assert len(r_cd_empty["state"]["positions"]) == 0
    assert len(r_h3_empty["state"]["positions"]) == 0

    # 2. ALO Maker mode: lower cost than Taker and emits explicit ALO execution metadata
    sp_maker = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_maker",
        cfg=h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            min_clean_streak=1,
            enforce_settlement_window=False,
            require_hlp_hurdle=False,
            use_maker_fees=True,
            use_alo_maker_execution=True,
        ),
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=tight_bf,
        hlp_summary=(8.0, 1e8),
    )
    sp_taker = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_taker",
        cfg=h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            min_clean_streak=1,
            enforce_settlement_window=False,
            require_hlp_hurdle=False,
            use_maker_fees=False,
            use_alo_maker_execution=False,
        ),
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=tight_bf,
        hlp_summary=(8.0, 1e8),
    )
    assert sp_maker["state"]["cum_costs_usd"] < sp_taker["state"]["cum_costs_usd"]
    sp_pos = sp_maker["state"]["positions"]["ETH"]
    assert sp_pos.get("execution_tif") == "Alo" or sp_pos.get("entry_tif") == "Alo" or sp_pos.get("tif") == "Alo"

    xd_maker = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_maker",  # type: ignore[arg-type]
        cfg=h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            use_hl_maker_fee=True,
            use_passive_alo=True,
            use_other_maker_alo=True,
        ),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=tight_bf,
    )
    xd_taker = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path / "xd_taker",  # type: ignore[arg-type]
        cfg=h.build_config_if_supported(
            xdp.CrossDexPaperConfig,
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            use_hl_maker_fee=False,
            use_passive_alo=False,
            use_other_maker_alo=False,
        ),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=50.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={}, book_fetcher=tight_bf,
    )
    assert xd_maker["state"]["cum_costs_usd"] < xd_taker["state"]["cum_costs_usd"]
    xd_pos = xd_maker["state"]["positions"]["ETH"]
    assert xd_pos.get("execution_tif") == "Alo" or xd_pos.get("entry_tif") == "Alo" or xd_pos.get("tif") == "Alo"

    cd_maker = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_maker",
        cfg=h.build_config_if_supported(
            cdp.CexDexPaperConfig,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            funding_mean_reversion_discount=0.0,
            use_maker_fees=True,
            use_hl_maker_fee=True,
            use_passive_alo=True,
        ),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=tight_bf,
    )
    cd_taker = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_taker",
        cfg=h.build_config_if_supported(
            cdp.CexDexPaperConfig,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            funding_mean_reversion_discount=0.0,
            use_maker_fees=False,
            use_hl_maker_fee=False,
            use_passive_alo=False,
            default_expected_half_life_hours=100.0,
        ),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=65.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=tight_bf,
    )
    assert cd_maker["state"]["cum_costs_usd"] < cd_taker["state"]["cum_costs_usd"]
    assert cd_maker["state"]["positions"]["ETH"]["execution_tif"] == "Alo"
    assert cd_taker["state"]["positions"]["ETH"]["execution_tif"] == "Ioc"

    h3_maker = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "h3_maker",
        cfg=h.build_config_if_supported(
            h3p.Hip3PaperConfig,
            min_clean_streak=1,
            block_off_hours_entries=False,
            use_ewma_entry_gate=False,
            use_taker_fees=False,
            use_passive_alo=True,
        ),
        now_ms=e2e_base_now_ms,
        markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)),
        book_fetcher=tight_bf,
    )
    h3_taker = h3p.run_hip3_paper_tick(
        state_dir=tmp_path / "h3_taker",
        cfg=h.build_config_if_supported(
            h3p.Hip3PaperConfig,
            min_clean_streak=1,
            block_off_hours_entries=False,
            use_ewma_entry_gate=False,
            use_taker_fees=True,
            use_passive_alo=False,
        ),
        now_ms=e2e_base_now_ms,
        markets=list(h.make_hip3_market_pair("NVDA", short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)),
        book_fetcher=tight_bf,
    )
    assert h3_maker["state"]["cum_costs_usd"] < h3_taker["state"]["cum_costs_usd"]
    assert h3_maker["state"]["positions"]["NVDA"]["execution_tif"] == "Alo"
    assert h3_taker["state"]["positions"]["NVDA"]["execution_tif"] == "Ioc"


# === F12: Stat-Arb ALO, SL, Vol-Sizing & TP ===


def test_f12_stat_arb_stop_z_boundary_hold_vs_trigger(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    default_cfg = sa.StatArbPaperConfig()
    assert 3.0 <= default_cfg.stop_z <= 3.2

    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=7)
    _, mu, sd = sa.compute_pair_zscore(c_a, c_b, lookback=60, hedge_beta=1.0)
    assert sd > 0.0
    mark_hold = round(math.exp(math.log(c_b[-1]) + mu + 2.95 * sd), 6)
    mark_stop = round(math.exp(math.log(c_b[-1]) + mu + 3.25 * sd), 6)

    cfg = h.build_config_if_supported(sa.StatArbPaperConfig, max_tick_nav_jump_pct=0.0)
    for label, mark_2, expect_open in (("hold_295", mark_hold, True), ("stop_325", mark_stop, False)):
        d = tmp_path / label
        r1 = sa.run_stat_arb_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=e2e_base_now_ms,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": c_a, "BTC": c_b},
            live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        assert "ETH/BTC" in r1["state"]["positions"]
        r2 = sa.run_stat_arb_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=e2e_base_now_ms + 3_600_000,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": c_a, "BTC": c_b},
            live_marks={"ETH": mark_2, "BTC": c_b[-1]},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        if expect_open:
            assert "ETH/BTC" in r2["state"]["positions"]
            assert not any(t.get("action") == "CLOSE" for t in r2["trades_this_tick"])
        else:
            assert "ETH/BTC" not in r2["state"]["positions"]
            assert r2["trades_this_tick"][0]["action"] == "CLOSE"
            assert _trade_reason(r2["trades_this_tick"][0]).startswith("stop_z(")


def test_f12_stat_arb_tp_z_and_rt_cost_gate_boundary(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    default_cfg = sa.StatArbPaperConfig()
    assert 0.0 <= default_cfg.exit_z <= 0.15

    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=-2.4, seed=7)
    _, mu, sd = sa.compute_pair_zscore(c_a, c_b, lookback=60, hedge_beta=1.0)
    mark_outside = round(math.exp(math.log(c_b[-1]) + mu - 0.20 * sd), 6)
    mark_inside = round(math.exp(math.log(c_b[-1]) + mu - 0.05 * sd), 6)

    cfg = h.build_config_if_supported(sa.StatArbPaperConfig, max_tick_nav_jump_pct=0.0)
    for label, mark_2, expect_open in (("tp_hold_020", mark_outside, True), ("tp_close_005", mark_inside, False)):
        d = tmp_path / label
        sa.run_stat_arb_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=e2e_base_now_ms,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": c_a, "BTC": c_b},
            live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        r2 = sa.run_stat_arb_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=e2e_base_now_ms + 3_600_000,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": c_a, "BTC": c_b},
            live_marks={"ETH": mark_2, "BTC": c_b[-1]},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        if expect_open:
            assert "ETH/BTC" in r2["state"]["positions"]
        else:
            assert "ETH/BTC" not in r2["state"]["positions"]
            assert _trade_reason(r2["trades_this_tick"][0]).startswith("mean_reverted(")

    # Subcase C: even inside TP z-band, must hold if gross PnL <= 2 * rt_cost
    cfg_cost_open = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        one_way_cost_bps=1.5,
        maker_fee_bps=1.5,
        max_tick_nav_jump_pct=0.0,
        min_tp_cost_mult=2.0,
    )
    cfg_cost_hold = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        one_way_cost_bps=250.0,
        maker_fee_bps=250.0,
        max_tick_nav_jump_pct=0.0,
        min_tp_cost_mult=2.0,
    )
    d_cost = tmp_path / "tp_cost_gate"
    sa.run_stat_arb_paper_tick(
        state_dir=d_cost,
        cfg=cfg_cost_open,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    r_cost = sa.run_stat_arb_paper_tick(
        state_dir=d_cost,
        cfg=cfg_cost_hold,
        now_ms=e2e_base_now_ms + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": mark_inside, "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r_cost["state"]["positions"]


def test_f12_stat_arb_cointegration_break_adf_hurst_and_vol_jump_rejection(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        enable_stationarity_filter=True,
        max_adf_tstat=-2.86,
        max_hurst=0.45,
        stationarity_min_reversion_prob=0.50,
        vol_jump_exit_mult=2.5,
    )
    div_a, div_b = h.make_divergent_candles(n_bars=90, seed=1)
    r_div = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "div",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": div_a, "BTC": div_b},
        live_marks={"ETH": div_a[-1] * 1.15, "BTC": div_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(r_div["state"]["positions"]) == 0
    assert r_div["state"]["gate_rejections"].get("persistence", 0) >= 1

    stat_a, stat_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.5, seed=7)
    r_stat = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "stat",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": stat_a, "BTC": stat_b},
        live_marks={"ETH": stat_a[-1], "BTC": stat_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r_stat["state"]["positions"]

    # Rolling vol-jump exit: induce 6% oscillation in final 11 bars while keeping z=1.8 in (exit_z, stop_z)
    vj_a = list(stat_a)
    vj_b = list(stat_b)
    for idx in range(78, 89):
        vj_a[idx] = vj_a[idx] * (1.06 if idx % 2 == 0 else 0.94)
    hb = float(r_stat["state"]["positions"]["ETH/BTC"]["entry_hedge_beta"])
    _, mu, sd = sa.compute_pair_zscore(vj_a, vj_b, lookback=cfg.lookback_bars, hedge_beta=hb)
    vj_a[-1] = float(np.exp(hb * np.log(vj_b[-1]) + mu + 1.8 * sd))
    r_vj = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "stat",
        cfg=cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": vj_a, "BTC": vj_b},
        live_marks={"ETH": float(vj_a[-1]), "BTC": float(vj_b[-1])},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(r_vj["state"]["positions"]) == 0
    assert r_vj["state"]["closed_pairs_count"] == 1
    assert r_vj["signals"][0]["vol_jump_ratio"] >= 2.5


def test_f12_stat_arb_vol_scaled_sizing_extremes(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    flat_a = [2500.0] * 90
    flat_b = [50_000.0] * 90
    z_flat, _, sd_flat = sa.compute_pair_zscore(flat_a, flat_b, lookback=60)
    assert z_flat is None and sd_flat == 0.0

    r_flat = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "flat",
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": flat_a, "BTC": flat_b},
        live_marks={"ETH": 2550.0, "BTC": 50_000.0},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(r_flat["state"]["positions"]) == 0
    assert r_flat["state"]["equity_usd"] == pytest.approx(r_flat["state"]["starting_capital_usd"])

    # Low-vol vs high-vol cointegrated spread sizing
    rng = np.random.default_rng(17)
    b_series = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=90)))
    notional_by_vol: dict[str, float] = {}
    for label, eps_std in (("low_vol", 0.0008), ("high_vol", 0.04)):
        sp = np.zeros(90)
        for i in range(1, 89):
            sp[i] = 0.7 * sp[i - 1] + rng.normal(0.0, eps_std)
        sp[89] = float(np.mean(sp[30:89])) + 2.4 * float(np.std(sp[30:89], ddof=1))
        a_series = 2500.0 * np.exp(np.log(b_series / 50_000.0) + sp)
        cfg_v = h.build_config_if_supported(sa.StatArbPaperConfig, slot_notional_usd=10_000.0, enable_vol_scaled_sizing=True)
        res_v = sa.run_stat_arb_paper_tick(
            state_dir=tmp_path / label,
            cfg=cfg_v,
            now_ms=e2e_base_now_ms,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": a_series.tolist(), "BTC": b_series.tolist()},
            live_marks={"ETH": float(a_series[-1]), "BTC": float(b_series[-1])},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        pos = res_v["state"]["positions"]["ETH/BTC"]
        assert math.isfinite(pos["notional_a_usd"]) and pos["notional_a_usd"] > 0.0
        assert math.isfinite(pos["margin_locked_usd"])
        assert pos["margin_locked_usd"] <= res_v["state"]["starting_capital_usd"] * (1.0 - cfg_v.min_cash_buffer_share)
        notional_by_vol[label] = float(pos["notional_a_usd"])

        cfg_flat = h.build_config_if_supported(sa.StatArbPaperConfig, slot_notional_usd=10_000.0, enable_vol_scaled_sizing=False)
        res_flat = sa.run_stat_arb_paper_tick(
            state_dir=tmp_path / f"{label}_flat",
            cfg=cfg_flat,
            now_ms=e2e_base_now_ms,
            pairs=(("ETH", "BTC"),),
            candle_closes={"ETH": a_series.tolist(), "BTC": b_series.tolist()},
            live_marks={"ETH": float(a_series[-1]), "BTC": float(b_series[-1])},
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        assert res_flat["state"]["positions"]["ETH/BTC"]["notional_a_usd"] == pytest.approx(10_000.0)
    assert notional_by_vol["high_vol"] < notional_by_vol["low_vol"]


def test_f12_stat_arb_duplicate_hour_and_60s_skip_boundary(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    d = e2e_sleeve_dirs["hl_stat_arb_paper"]
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=7)
    candles = {"ETH": c_a, "BTC": c_b}
    marks = {"ETH": c_a[-1], "BTC": c_b[-1]}

    r1 = sa.run_stat_arb_paper_tick(
        state_dir=d,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles,
        live_marks=marks,
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r1["status"] == "ok"
    eq1 = r1["state"]["equity_usd"]

    for dt_ms in (59_999, 2_699_999, -1_000):
        dup = sa.run_stat_arb_paper_tick(
            state_dir=d,
            now_ms=e2e_base_now_ms + dt_ms,
            pairs=(("ETH", "BTC"),),
            candle_closes=candles,
            live_marks=marks,
            funding_rates_h={"ETH": 0.0, "BTC": 0.0},
        )
        assert dup["status"] == "duplicate_hour_skipped"
        assert dup["trades_this_tick"] == []
        assert dup["state"]["last_tick_ms"] == e2e_base_now_ms
        assert dup["state"]["equity_usd"] == pytest.approx(eq1)

    r3 = sa.run_stat_arb_paper_tick(
        state_dir=d,
        now_ms=e2e_base_now_ms + 2_700_000,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles,
        live_marks=marks,
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r3["status"] == "ok"
    assert r3["state"]["last_tick_ms"] == e2e_base_now_ms + 2_700_000


def test_f12_stat_arb_alo_maker_cost_and_negative_inputs(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=7)
    r_short = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "short_bars",
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a[:19], "BTC": c_b[:19]},
        live_marks={"ETH": c_a[18], "BTC": c_b[18]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(r_short["state"]["positions"]) == 0
    assert r_short["state"]["equity_usd"] == pytest.approx(r_short["state"]["starting_capital_usd"])

    r_bad_marks = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "bad_marks",
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": [0.0] * 90, "BTC": [-100.0] * 90},
        live_marks={"ETH": 0.0, "BTC": -100.0},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert len(r_bad_marks["state"]["positions"]) == 0

    r_maker = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "maker",
        cfg=h.build_config_if_supported(
            sa.StatArbPaperConfig,
            one_way_cost_bps=4.5,
            maker_fee_bps=1.5,
            use_alo_maker=True,
        ),
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    r_taker = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "taker",
        cfg=h.build_config_if_supported(
            sa.StatArbPaperConfig,
            one_way_cost_bps=4.5,
            maker_fee_bps=1.5,
            use_alo_maker=False,
        ),
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r_maker["state"]["cum_costs_usd"] < r_taker["state"]["cum_costs_usd"]
    pos_m = r_maker["state"]["positions"]["ETH/BTC"]
    pos_t = r_taker["state"]["positions"]["ETH/BTC"]
    assert pos_m["tif"] == "Alo" and pos_m["execution_mode"] == "ALO"
    assert pos_t["tif"] == "Ioc" and pos_t["execution_mode"] == "TAKER"


# === F13: Testnet Executor Routing, SL, Whitelist & Security ===


def test_f13_per_coin_stop_loss_boundary_149_vs_151_pct(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    limits = te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5, min_entry_day_vol_usd=0.0)

    for upnl, expect_triggered in ((-149.0, False), (-150.0, True), (-151.0, True)):
        acct = h.make_account_snapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"ETH": 0.6, "BTC": -0.01875},
            observed_at_ms=e2e_base_now_ms,
            position_unrealized_pnl_usd={"ETH": upnl, "BTC": 0.0},
        )
        res = te.execute_rebalance_cycle(
            acct,
            {"ETH": 0.15, "BTC": -0.15},
            meta,
            bbo,
            te.DryRunAdapter(),
            limits=limits,
            data_root=e2e_data_root,
            now_ms=e2e_base_now_ms,
            book_depth_usd=depths,
        )
        if not expect_triggered:
            assert res["coin_stop_loss_triggered"] == []
            assert res["target_weights"]["ETH"] == pytest.approx(0.15)
        else:
            assert res["coin_stop_loss_triggered"] == ["ETH"]
            assert res["target_weights"].get("ETH", 0.0) == 0.0
            assert res["placed_count"] >= 1
            eth_orders = [o for o in res["orders"] if o["coin"] == "ETH"]
            assert eth_orders and eth_orders[0]["reduce_only"] is True and eth_orders[0]["side"] == "sell" and eth_orders[0]["tif"] == "Alo"


def test_f13_whitelist_24h_vol_and_top5_depth_boundary(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    limits = te.RiskLimits(
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_depth_order_mult=5.0,
        max_post_trade_net_delta_pct=3.0,
    )
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    asset_ctxs = {"ETH": {"day_ntl_vlm_usd": 49_999_999.0}, "BTC": {"day_ntl_vlm_usd": 50_000_000.0}}
    blocked_vol = te.toxic_asset_blocked_coins(["ETH", "BTC"], asset_ctxs, limits)
    assert "ETH" in blocked_vol and "BTC" not in blocked_vol

    assert "ETH" in te.thin_book_blocked_coins(
        bbo, limits, book_depth_usd={"ETH": (999.99, 50_000.0), "BTC": (50_000.0, 50_000.0)}
    )
    assert "ETH" in te.thin_book_blocked_coins(
        bbo,
        limits,
        book_depth_usd={"ETH": (7_499.0, 7_499.0), "BTC": (50_000.0, 50_000.0)},
        order_notional_by_coin={"ETH": 1500.0, "BTC": 1500.0},
    )
    assert "ETH" not in te.thin_book_blocked_coins(
        bbo,
        limits,
        book_depth_usd={"ETH": (7_500.0, 7_500.0), "BTC": (50_000.0, 50_000.0)},
        order_notional_by_coin={"ETH": 1500.0, "BTC": 1500.0},
    )

    acct = h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms)
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    res = te.execute_rebalance_cycle(
        acct,
        {"ETH": 0.15, "BTC": -0.15},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=limits,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms,
        book_depth_usd={"ETH": (999.99, 50_000.0), "BTC": (50_000.0, 50_000.0)},
        asset_ctxs=asset_ctxs,
    )
    assert "ETH" in res["toxic_asset_blocked_coins"]
    assert "ETH" in res["thin_book_blocked_coins"]
    assert not any(o["coin"] == "ETH" for o in res["orders"])


def test_f13_subaccount_registry_rejects_mainnet_invalid_and_duplicate_addrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    addr1 = "0x1111111111111111111111111111111111111111"
    addr2 = "0x2222222222222222222222222222222222222222"
    reg = te.SubAccountRegistry({"stat_arb": addr1, "spot_perp": addr2}, api_url=te.TESTNET_API_URL)
    assert reg.api_url == "https://api.hyperliquid-testnet.xyz"

    for bad_url in ("https://api.hyperliquid.xyz", "https://api.hyperliquid-testnet.xyz/"):
        with pytest.raises(ValueError):
            te.SubAccountRegistry({"stat_arb": addr1}, api_url=bad_url)

    for bad_addr in ("0x1234", "11" * 20, "0x" + "g" * 40, ""):
        with pytest.raises(ValueError):
            te.SubAccountRegistry({"stat_arb": bad_addr}, api_url=te.TESTNET_API_URL)

    with pytest.raises(ValueError):
        te.SubAccountRegistry({"s1": addr1.lower(), "s2": addr1.upper()}, api_url=te.TESTNET_API_URL)

    monkeypatch.setenv("HL_TESTNET_SUBACCOUNTS_JSON", "[]")
    with pytest.raises(ValueError):
        te.SubAccountRegistry.from_env("HL_TESTNET_SUBACCOUNTS_JSON")

    monkeypatch.delenv("HL_ALLOW_MAINNET_MICRO_EXECUTION", raising=False)
    with pytest.raises(MicroExecutionError):
        require_mainnet_execution_opt_in()
    monkeypatch.setenv("HL_ALLOW_MAINNET_MICRO_EXECUTION", "WRONG")
    with pytest.raises(MicroExecutionError):
        require_mainnet_execution_opt_in()


def test_f13_sdk_adapter_rejects_master_wallet_when_require_agent_wallet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hyperliquid.exchange as hl_exchange

    captured_calls: list[dict[str, Any]] = []

    class _StubExchange:
        def __init__(self, wallet: Any, **kwargs: Any) -> None:
            captured_calls.append({"wallet_address": str(wallet.address).lower(), **kwargs})

    monkeypatch.setattr(hl_exchange, "Exchange", _StubExchange)

    master_acct = Account.create()
    agent_acct = Account.create()
    for addr in (master_acct.address, master_acct.address.lower()):
        with pytest.raises(ValueError, match="(?i)agent"):
            te.HyperliquidTestnetSDKAdapter(master_acct.key.hex(), addr, require_agent_wallet=True)
    assert captured_calls == []

    adapter = te.HyperliquidTestnetSDKAdapter(agent_acct.key.hex(), master_acct.address, require_agent_wallet=True)
    assert adapter.is_agent_wallet is True
    assert adapter.signer_address.lower() != adapter.account_address.lower()
    assert adapter.signer_address.lower() == agent_acct.address.lower()
    assert adapter.account_address.lower() == master_acct.address.lower()
    assert len(captured_calls) == 1
    assert captured_calls[0]["base_url"] == te.TESTNET_API_URL
    assert captured_calls[0]["base_url"] == "https://api.hyperliquid-testnet.xyz"
    assert str(captured_calls[0]["account_address"]).lower() == master_acct.address.lower()
    assert captured_calls[0]["wallet_address"] == agent_acct.address.lower()
    h.assert_testnet_hard_pinned()


def test_f13_circuit_breaker_corrupt_fail_closed_and_manual_clear_latch(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    cb_path = e2e_data_root / "circuit_breaker.json"
    for bad_text in ("{corrupt", "", "[]"):
        cb_path.write_text(bad_text, encoding="utf-8")
        halted, reason = cb.is_entries_halted(e2e_data_root, now_ms=e2e_base_now_ms)
        assert halted is True
        assert reason == "corrupt_circuit_breaker_state"

    cb_path.unlink()
    h.write_state_json(e2e_data_root / "hl_testnet_risk" / "latest.json", {"drawdown_pct": 12.0, "kill_switch_drawdown_pct": 10.0})
    cb.evaluate_global_circuit_breaker(e2e_data_root, now_ms=e2e_base_now_ms)
    h.write_state_json(e2e_data_root / "hl_testnet_risk" / "latest.json", {"drawdown_pct": 0.0, "kill_switch_drawdown_pct": 10.0})
    cb.evaluate_global_circuit_breaker(e2e_data_root, now_ms=e2e_base_now_ms + 1_000)
    assert cb.is_entries_halted(e2e_data_root, now_ms=e2e_base_now_ms + 2_000)[0] is True

    acct = h.make_account_snapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"ETH": 0.4},
        observed_at_ms=e2e_base_now_ms + 3_000,
    )
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms + 3_000)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    res = te.execute_rebalance_cycle(
        acct,
        {"ETH": 0.0, "BTC": -0.15},
        meta,
        bbo,
        e2e_dry_run_adapter,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms + 3_000,
        book_depth_usd=depths,
    )
    assert any(str(v).startswith("global_circuit_breaker:") for v in res["violations"])
    assert any(o["coin"] == "ETH" and o["reduce_only"] is True for o in res["orders"])
    assert not any(o["coin"] == "BTC" for o in res["orders"])

    cb.clear_circuit_breaker(e2e_data_root, reason="operator_ack", now_ms=e2e_base_now_ms + 60_000)
    assert cb.is_entries_halted(e2e_data_root, now_ms=e2e_base_now_ms + 61_000)[0] is False


def test_f13_spot_perp_paper_state_routing_and_cli_fallback(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    sp_path = h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={
            "ETH": {"direction": "forward", "perp_notional_usd": 20_000.0},
            "SOL": {"direction": "reverse", "perp_notional_usd": 10_000.0},
        },
        base_ts_ms=e2e_base_now_ms,
    )
    w = te.resolve_executor_target_weights(None, None, signal_source="spot_perp", spot_perp_state_json=sp_path)
    assert w["ETH"] == pytest.approx(-0.20)
    assert w["SOL"] == pytest.approx(0.10)

    assert te.spot_perp_state_to_target_weights(e2e_data_root / "missing_state.json") == {}
    zero_eq_path = h.write_state_json(e2e_data_root / "zero_eq.json", {"equity_usd": 0.0, "positions": {"ETH": {"perp_notional_usd": 1000.0}}})
    assert te.spot_perp_state_to_target_weights(zero_eq_path) == {}

    with pytest.raises(ValueError):
        te.resolve_executor_target_weights(None, None, signal_source="spot_perp", spot_perp_state_json=None)

    r_help = h.invoke_script_app("run_hl_testnet_executor", ["--help"])
    assert r_help.exit_code == 0

    # The executor CLI delegates to hl_quant.apps.testnet_executor; scan the script and its app package.
    exec_src = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (
            h.SCRIPTS_ANALYTICS_DIR / "run_hl_testnet_executor.py",
            *sorted((h.REPO_WORKTREE_ROOT / "src" / "hl_quant" / "apps" / "testnet_executor").glob("*.py")),
        )
    )
    probe_src = (h.SCRIPTS_ANALYTICS_DIR / "run_hl_testnet_risk_probe.py").read_text(encoding="utf-8")
    assert "hl_spot_perp_paper/state.json" in exec_src
    assert "hl_spot_perp_arb" not in exec_src
    assert re.search(r'hl_spot_perp_paper(?:/state\.json|["\']\s*/\s*["\']state\.json)', probe_src)
    assert "hl_spot_perp_arb" not in probe_src


# === F14: Spot+Perp Capital-Adjusted Hurdle Rate ===


def test_f14_capital_adjusted_hurdle_just_below_vs_above(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=9.0,
        min_clean_streak=1,
        require_hlp_hurdle=True,
        enable_idle_hlp_sweep=False,
        enforce_settlement_window=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
        hurdle_amortization_days=36500.0,
    )
    # cap_eff = 2/3; reserve hurdle = 9.0%.
    # 13.2 * 2/3 = 8.80% < 9.0% (rejected); 14.1 * 2/3 = 9.40% > 9.0% (accepted).
    r_below = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "below",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=13.2)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(9.0, 1e8),
    )
    assert "SOL" not in r_below["state"]["positions"]
    assert r_below["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1

    r_above = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "above",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=14.1)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(9.0, 1e8),
    )
    assert "SOL" in r_above["state"]["positions"]


def test_f14_leverage_sensitivity_1x_rejected_vs_4x_accepted(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    mkt = [h.make_spot_perp_market("SOL", funding_apr_pct=15.0)]
    cfg_1x = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=1.0,
        tier0_lending_apr_pct=10.0,
        require_hlp_hurdle=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    r_1x = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "lev1x",
        cfg=cfg_1x,
        now_ms=e2e_base_now_ms,
        markets=mkt,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" not in r_1x["state"]["positions"]

    cfg_4x = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=4.0,
        max_perp_leverage=4.5,
        min_liq_distance_pct=18.0,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=4.0,
        liquid_pair_perp_leverage=3.75,
        tier0_lending_apr_pct=10.0,
        require_hlp_hurdle=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    r_4x = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "lev4x",
        cfg=cfg_4x,
        now_ms=e2e_base_now_ms,
        markets=mkt,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" in r_4x["state"]["positions"]
    assert 3.5 <= r_4x["state"]["positions"]["SOL"]["effective_perp_leverage"] <= 4.1


def test_f14_zero_and_negative_funding_rejected_forward(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=False, min_clean_streak=1, enforce_settlement_window=False)
    mkts = [
        h.make_spot_perp_market("ETH", funding_apr_pct=0.0),
        h.make_spot_perp_market("SOL", funding_apr_pct=-12.0),
    ]
    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    for opp in snap.opportunities:
        assert opp.eligible is False
        assert "apr<" in opp.reject_reason

    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert res["state"]["positions"] == {}


def test_f14_yield_stack_apr_exceeding_tier0_raises_hurdle(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    ys_payload = {
        "strategies": [{"rate_type": "strategy", "net_deposit_apr_pct": 12.0, "liq_buffer_pct": 25.0}],
        "inputs": {"khype_apy_pct": 12.0},
    }
    root_low = tmp_path / "ys_low"
    h.write_state_json(root_low / "hl_hyperevm_yield_stack" / "snapshot.json", ys_payload)
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=5.79,
        default_yield_stack_apr_pct=12.0,
        require_hlp_hurdle=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    # 15.0 * 2/3 = 10.0% > tier0 (5.79%) & hlp (8.0%), but <= yield_stack_apr (12.0%) -> MUST reject
    r_low = spa.run_spot_perp_paper_tick(
        state_dir=root_low / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=15.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        data_root=root_low,
    )
    assert "SOL" not in r_low["state"]["positions"]

    # 21.0 * 2/3 = 14.0% > 12.0% + amortized_rt_cost -> accepted
    root_high = tmp_path / "ys_high"
    h.write_state_json(root_high / "hl_hyperevm_yield_stack" / "snapshot.json", ys_payload)
    r_high = spa.run_spot_perp_paper_tick(
        state_dir=root_high / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=21.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        data_root=root_high,
    )
    assert "SOL" in r_high["state"]["positions"]


def test_f14_amortized_rt_cost_flips_marginal_entry(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf_tight = h.make_book_fetcher(
        {
            "SOL": h.make_l2_book(150.0, spread_bps=1.0),
            "@156": h.make_l2_book(150.0, spread_bps=1.0),
        }
    )
    bf_wide = h.make_book_fetcher(
        {
            "SOL": h.make_l2_book(150.0, spread_bps=12.0),
            "@156": h.make_l2_book(150.0, spread_bps=12.0),
        }
    )
    # 12.6 * 2/3 = 8.4% -> only +0.4% above tier0/hlp (8.0%), which is BELOW amortized RT cost over 7d
    cfg_marginal = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        target_perp_leverage=2.0,
        tier0_lending_apr_pct=8.0,
        require_hlp_hurdle=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_maker_fees=True,
        hurdle_amortization_days=7.0,
    )
    r_marginal = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "marginal",
        cfg=cfg_marginal,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=12.6)],
        book_fetcher=bf_tight,
        hlp_summary=(8.0, 1e8),
    )
    assert "SOL" not in r_marginal["state"]["positions"]

    r_taker_wide = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "taker_wide",
        cfg=h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            target_perp_leverage=2.0,
            tier0_lending_apr_pct=8.0,
            require_hlp_hurdle=True,
            min_clean_streak=1,
            enforce_settlement_window=False,
            use_maker_fees=False,
        ),
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=15.0)],
        book_fetcher=bf_wide,
        hlp_summary=(8.0, 1e8),
    )
    assert "SOL" not in r_taker_wide["state"]["positions"]


# === F15: Spot+Perp 3.5x–4.0x Leverage & Auto Margin Top-Up ===


def test_f15_tier_classification_and_35x_40x_leverage_vs_midcap_and_mkt_cap() -> None:
    for coin in ("BTC", "ETH", "SOL", "HYPE"):
        assert spa.classify_asset_tier(coin) == "Crypto - Large Cap"
    assert spa.classify_asset_tier("AAVE") == "Crypto - Mid Cap"
    assert spa.classify_asset_tier("UNI") == "Crypto - Mid Cap"
    assert spa.classify_asset_tier("PAXG") == "Gold RWA"
    assert spa.classify_asset_tier("WIF") == "Crypto - Small/Meme"

    # Default SpotPerpPaperConfig (with tier-based leverage enabled) targets 3.5x-4.0x on liquid majors
    default_cfg = spa.SpotPerpPaperConfig(use_tier_based_leverage=True)
    for coin in ("BTC", "ETH", "SOL", "HYPE"):
        lev_def = spa.resolve_tier_perp_leverage(
            spa.classify_asset_tier(coin), default_cfg, max_leverage=25, base_symbol=coin
        )
        assert 3.5 <= lev_def <= 4.0

    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        liquid_pair_perp_leverage=3.8,
        large_cap_perp_leverage=3.8,
        mid_cap_perp_leverage=1.5,
        small_meme_perp_leverage=1.25,
        max_perp_leverage=4.5,
    )
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=25, base_symbol="ETH") == pytest.approx(3.8)
    assert spa.resolve_tier_perp_leverage("Crypto - Mid Cap", cfg, max_leverage=25, base_symbol="AAVE") == pytest.approx(1.5)
    assert spa.resolve_tier_perp_leverage("Crypto - Small/Meme", cfg, max_leverage=25, base_symbol="WIF") == pytest.approx(1.25)
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=3, base_symbol="ETH") == pytest.approx(3.0)
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=1, base_symbol="ETH") == pytest.approx(1.0)


def test_f15_large_cap_4x_open_within_safe_liq_buffer_no_spurious_topup(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=4.0,
        max_perp_leverage=4.5,
        min_liq_distance_pct=18.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    d = e2e_sleeve_dirs["hl_spot_perp_paper"]
    mkt = [h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=32.0, max_leverage=25)]
    r1 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkt, book_fetcher=e2e_book_fetcher, hlp_summary=(10.0, 1e8))
    pos1 = r1["state"]["positions"]["ETH"]
    assert 3.5 <= pos1["effective_perp_leverage"] <= 4.2
    assert pos1["perp_liq_distance_pct"] >= 18.0

    r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 3_600_000, markets=mkt, book_fetcher=e2e_book_fetcher, hlp_summary=(10.0, 1e8))
    assert r2["trades_this_tick"] == []


def test_f15_auto_margin_topup_triggered_just_below_liq_buffer_or_max_lev(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
        }
    )
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=4.0,
        max_perp_leverage=4.5,
        min_liq_distance_pct=18.0,
        max_tick_nav_jump_pct=20.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    d = e2e_sleeve_dirs["hl_spot_perp_paper"]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=32.0, max_leverage=25)],
        book_fetcher=bf,
        hlp_summary=(10.0, 1e8),
    )
    free_before = r1["state"]["free_cash_usd"] + r1["state"].get("swept_treasury_usd", 0.0)

    bf_rally = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2700.0, spread_bps=2.0),
            "@151": h.make_l2_book(2700.0, spread_bps=2.0),
        }
    )
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2700.0, perp_mark_px=2700.0, perp_oracle_px=2700.0, funding_apr_pct=32.0, max_leverage=25)],
        book_fetcher=bf_rally,
        hlp_summary=(10.0, 1e8),
    )
    assert any(t["action"] == "MARGIN_TOPUP" for t in r2["trades_this_tick"])
    assert r2["state"]["positions"]["ETH"]["perp_liq_distance_pct"] >= 18.0
    free_after = r2["state"]["free_cash_usd"] + r2["state"].get("swept_treasury_usd", 0.0)
    assert free_after < free_before


def test_f15_auto_margin_topup_insufficient_free_cash_triggers_deleverage(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=12_510.0,
        starting_capital_usd=12_510.0,
        free_cash_usd=10.0,
        hlp_reserve_usd=0.0,
        positions={
            "ETH": {
                "base_symbol": "ETH",
                "spot_pair": "@151",
                "spot_token": "UETH",
                "asset_tier": "Crypto - Large Cap",
                "qty": 4.0,
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 2_500.0,
                "max_leverage": 25,
                "last_spot_px": 2500.0,
                "last_perp_px": 2500.0,
                "effective_perp_leverage": 4.0,
                "perp_liq_distance_pct": 22.5,
                "entry_cost_usd": 5.0,
                "cum_cost_usd": 5.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
            }
        },
        base_ts_ms=e2e_base_now_ms,
    )
    bf = h.make_book_fetcher({"ETH": h.make_l2_book(2700.0, spread_bps=2.0), "@151": h.make_l2_book(2700.0, spread_bps=2.0)})
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_liq_distance_pct=20.0,
        max_tick_nav_jump_pct=20.0,
        hlp_reserve_share=0.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_data_root / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2700.0, perp_mark_px=2700.0, perp_oracle_px=2700.0, funding_apr_pct=32.0, max_leverage=25)],
        book_fetcher=bf,
        hlp_summary=(8.0, 1e8),
    )
    assert any(t["action"] == "DELEVERAGE" for t in res["trades_this_tick"])
    pos = res["state"]["positions"]["ETH"]
    assert pos["qty"] < 4.0
    assert pos["perp_notional_usd"] < 10_800.0
    assert pos["perp_liq_distance_pct"] >= 19.9


def test_f15_already_below_maintenance_margin_liquidates_not_rescued(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=62_500.0,
        starting_capital_usd=62_500.0,
        free_cash_usd=50_000.0,
        hlp_reserve_usd=0.0,
        positions={
            "ETH": {
                "base_symbol": "ETH",
                "spot_pair": "@151",
                "spot_token": "UETH",
                "asset_tier": "Crypto - Large Cap",
                "qty": 4.0,
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 2_500.0,
                "max_leverage": 25,
                "last_spot_px": 2500.0,
                "last_perp_px": 2500.0,
                "effective_perp_leverage": 4.0,
                "perp_liq_distance_pct": 22.5,
                "entry_cost_usd": 5.0,
                "cum_cost_usd": 5.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
            }
        },
        base_ts_ms=e2e_base_now_ms,
    )
    bf = h.make_book_fetcher({"ETH": h.make_l2_book(3125.0, spread_bps=2.0), "@151": h.make_l2_book(3125.0, spread_bps=2.0)})
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        max_tick_nav_jump_pct=50.0,
        hlp_reserve_share=0.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_data_root / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=3125.0, perp_mark_px=3125.0, perp_oracle_px=3125.0, funding_apr_pct=32.0, max_leverage=25)],
        book_fetcher=bf,
        hlp_summary=(8.0, 1e8),
    )
    assert not any(t["action"] == "MARGIN_TOPUP" for t in res["trades_this_tick"])
    assert "ETH" not in res["state"]["positions"]
    close_trades = [t for t in res["trades_this_tick"] if t["action"] == "CLOSE"]
    assert close_trades and _trade_reason(close_trades[0]) == "perp_margin_liquidation"


# === F16: Spot+Perp Yield Collateral (kHYPE/UETH/UBTC) & Portfolio Margin ===


def test_f16_yield_collateral_enabled_vs_disabled_flag_hype_ueth_ubtc(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher(
        {
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "BTC": h.make_l2_book(80_000.0, spread_bps=2.0),
            "@142": h.make_l2_book(80_000.0, spread_bps=2.0),
        }
    )
    mkts = [
        h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0),
        h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=30.0),
        h.make_spot_perp_market("BTC", spot_mid_px=80_000.0, perp_mark_px=80_000.0, perp_oracle_px=80_000.0, funding_apr_pct=30.0),
    ]
    for enabled in (False, True):
        cfg = h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            enable_yield_bearing_collateral=enabled,
            default_lst_collateral_apr_pct=4.0,
            default_ueth_collateral_apr_pct=4.0,
            default_ubtc_collateral_apr_pct=4.0,
            min_clean_streak=1,
            enforce_settlement_window=False,
        )
        d = tmp_path / f"col_{enabled}"
        spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8))
        r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8))
        for sym in ("HYPE", "ETH", "BTC"):
            pos = r2["state"]["positions"][sym]
            if not enabled:
                assert pos.get("cum_collateral_yield_usd", 0.0) == 0.0
                assert pos.get("collateral_apr_pct", 0.0) == 0.0
            else:
                assert pos.get("cum_collateral_yield_usd", 0.0) > 0.0
                assert pos.get("collateral_apr_pct", 0.0) == pytest.approx(4.0)


def test_f16_yield_collateral_zero_and_negative_lst_apr_floored(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    mkts = [h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0)]

    for label, lst_apr in (("zero", 0.0), ("neg", -2.0)):
        root = tmp_path / label
        h.write_state_json(root / "hl_hyperevm_yield_stack" / "snapshot.json", {"inputs": {"khype_apy_pct": -5.0, "sthype_apy_pct": -3.0}})
        cfg = h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            enable_yield_bearing_collateral=True,
            default_lst_collateral_apr_pct=lst_apr,
            min_clean_streak=1,
            enforce_settlement_window=False,
        )
        d = root / "hl_spot_perp_paper"
        spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=root)
        r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=root)
        pos = r2["state"]["positions"]["HYPE"]
        assert math.isfinite(r2["state"]["equity_usd"])
        assert math.isfinite(r2["state"]["free_cash_usd"])
        assert pos.get("cum_collateral_yield_usd", 0.0) >= 0.0


def test_f16_yield_collateral_snapshot_overrides_default_when_higher(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    h.write_state_json(
        e2e_data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"khype_apy_pct": 6.5, "sthype_apy_pct": 4.2}},
    )
    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    mkts = [h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0)]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=2.5,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    d = e2e_data_root / "hl_spot_perp_paper"
    spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=e2e_data_root)
    r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=e2e_data_root)
    pos = r2["state"]["positions"]["HYPE"]
    assert pos["collateral_apr_pct"] == pytest.approx(6.5)
    assert pos["cum_collateral_yield_usd"] == pytest.approx(pos["spot_notional_usd"] * 0.065 * (4.0 / 8760.0), rel=1e-3)


def test_f16_portfolio_margin_haircut_boundary_and_excess_haircut(
    tmp_path: Path,
    e2e_base_now_ms: int,
) -> None:
    assert h.has_config_fields(spa.SpotPerpPaperConfig, "enable_portfolio_margin", "portfolio_margin_collateral_haircut")
    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    mkts = [h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0)]
    credits: list[float] = []
    for label, haircut in (("hc_10", 0.10), ("hc_100", 1.0), ("hc_150", 1.5)):
        cfg = h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            enable_yield_bearing_collateral=True,
            enable_portfolio_margin=True,
            portfolio_margin_collateral_haircut=haircut,
            min_clean_streak=1,
            enforce_settlement_window=False,
        )
        res = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path / label,
            cfg=cfg,
            now_ms=e2e_base_now_ms,
            markets=mkts,
            book_fetcher=bf,
            hlp_summary=(8.0, 1e8),
        )
        pos = res["state"]["positions"]["HYPE"]
        assert math.isfinite(res["state"]["equity_usd"]) and res["state"]["equity_usd"] > 0.0
        assert math.isfinite(pos["effective_perp_leverage"])
        assert pos["perp_liq_distance_pct"] > 0.0
        credit = float(pos.get("pm_collateral_credit_usd", 0.0))
        assert credit >= 0.0
        credits.append(credit)
    assert credits[1] < credits[0]
    assert credits[2] == pytest.approx(credits[1])


def test_f16_yield_collateral_corrupt_yield_stack_json_safe_fallback(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    ys_path = e2e_data_root / "hl_hyperevm_yield_stack" / "snapshot.json"
    ys_path.parent.mkdir(parents=True, exist_ok=True)
    ys_path.write_text("{bad_json", encoding="utf-8")

    bf = h.make_book_fetcher({"HYPE": h.make_l2_book(20.0, spread_bps=2.0), "@107": h.make_l2_book(20.0, spread_bps=2.0)})
    mkts = [h.make_spot_perp_market("HYPE", spot_mid_px=20.0, perp_mark_px=20.0, perp_oracle_px=20.0, funding_apr_pct=30.0)]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=2.5,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    d = e2e_data_root / "hl_spot_perp_paper"
    spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=e2e_data_root)
    r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 1e8), data_root=e2e_data_root)
    assert r2["status"] == "ok"
    pos = r2["state"]["positions"]["HYPE"]
    assert pos["collateral_apr_pct"] == pytest.approx(2.5)
    assert pos["cum_collateral_yield_usd"] > 0.0


# === F17: Spot+Perp Reverse Carry ===


def test_f17_reverse_carry_disabled_flag_rejects_negative_funding(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = spa.SpotPerpPaperConfig(enable_reverse_carry=False, min_clean_streak=1, enforce_settlement_window=False)
    mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)]
    snap = spa.scan_spot_perp_opportunities(cfg=cfg, markets=mkts, book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8), now_ms=e2e_base_now_ms)
    opp = snap.opportunities[0]
    assert opp.eligible is False
    assert opp.direction == "forward"
    assert "apr<" in opp.reject_reason

    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert len(res["state"]["positions"]) == 0


def test_f17_reverse_carry_borrow_cost_and_entry_apr_boundary(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg_no_hlp = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        entry_apr_pct=8.0,
        require_hlp_hurdle=False,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    snap_a = spa.scan_spot_perp_opportunities(
        cfg=cfg_no_hlp,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-12.9)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    assert snap_a.opportunities[0].eligible is False
    assert "apr<8.0%" in snap_a.opportunities[0].reject_reason

    snap_b = spa.scan_spot_perp_opportunities(
        cfg=cfg_no_hlp,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-15.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    assert snap_b.opportunities[0].eligible is True
    assert snap_b.opportunities[0].direction == "reverse"
    assert snap_b.opportunities[0].borrow_apr_pct == pytest.approx(5.0)
    r_b = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "rev_b",
        cfg=cfg_no_hlp,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-15.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert r_b["state"]["positions"]["ETH"]["direction"] == "reverse"

    # Case C: HLP hurdle at 2x leverage (cap_eff = 2/3) on non-core SOL
    cfg_hlp = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        entry_apr_pct=8.0,
        target_perp_leverage=2.0,
        require_hlp_hurdle=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    r_c_rej = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "rev_c_rej",
        cfg=cfg_hlp,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=-22.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 1e8),
    )
    r_c_acc = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "rev_c_acc",
        cfg=cfg_hlp,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("SOL", funding_apr_pct=-24.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 1e8),
    )
    assert "SOL" not in r_c_rej["state"]["positions"]
    assert "SOL" in r_c_acc["state"]["positions"]


def test_f17_reverse_carry_pnl_borrow_accrual_and_positive_flip_exit(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        hard_flip_apr_pct=-15.0,
        emergency_flip_apr_pct=-40.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    d = e2e_sleeve_dirs["hl_spot_perp_paper"]
    mkt_neg = [h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=-35.0)]
    r1 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkt_neg, book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    entry_cost = r1["state"]["positions"]["ETH"]["cum_cost_usd"]

    r2 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkt_neg, book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    pos2 = r2["state"]["positions"]["ETH"]
    assert pos2["cum_funding_usd"] > 0.0
    assert pos2["cum_borrow_usd"] > 0.0
    assert pos2["cum_cost_usd"] > entry_cost

    mkt_flip = [h.make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2500.0, perp_oracle_px=2500.0, funding_apr_pct=36.0)]
    r3 = spa.run_spot_perp_paper_tick(state_dir=d, cfg=cfg, now_ms=e2e_base_now_ms + 8 * 3_600_000, markets=mkt_flip, book_fetcher=e2e_book_fetcher, hlp_summary=(8.0, 1e8))
    assert "ETH" not in r3["state"]["positions"]
    close_t = [t for t in r3["trades_this_tick"] if t["action"] == "CLOSE"]
    assert close_t and _trade_reason(close_t[0]).startswith("hard_funding_flip(")


def test_f17_reverse_carry_zero_or_excessive_borrow_apr_rejection(
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    cfg_hi_borrow = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=30.0,
        entry_apr_pct=8.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    snap_hi = spa.scan_spot_perp_opportunities(
        cfg=cfg_hi_borrow,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-25.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    assert snap_hi.opportunities[0].eligible is False
    assert snap_hi.opportunities[0].payback_hours is None

    cfg_zero_borrow = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=0.0,
        entry_apr_pct=8.0,
        require_hlp_hurdle=False,
        max_payback_hours=500.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
    )
    snap_79 = spa.scan_spot_perp_opportunities(
        cfg=cfg_zero_borrow,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-7.9)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    snap_81 = spa.scan_spot_perp_opportunities(
        cfg=cfg_zero_borrow,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-8.1)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
        now_ms=e2e_base_now_ms,
    )
    assert snap_79.opportunities[0].eligible is False
    assert snap_81.opportunities[0].eligible is True


def test_f17_reverse_carry_long_hl_short_cex_perp_leg_constraint(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    # 1. CEXxDEX enforces Long HL / Short BINANCE and <= 25% venue share cap
    hl_q = {
        c: h.make_dex_quote("hyperliquid", c, mark_px=px, funding_apr_pct=-65.0)
        for c, px in (("ETH", 2500.0), ("SOL", 150.0), ("BTC", 80_000.0))
    }
    cex_q = {
        "binance": {
            c: h.make_dex_quote("binance", c, raw_symbol=f"{c}USDT", mark_px=px, funding_apr_pct=5.0)
            for c, px in (("ETH", 2500.0), ("SOL", 150.0), ("BTC", 80_000.0))
        }
    }
    cd_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        starting_capital_usd=100_000.0,
        slot_notional_usd=30_000.0,
        per_leg_leverage=2.0,
        max_single_cex_venue_share=0.25,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        funding_mean_reversion_discount=0.0,
        use_maker_fees=True,
    )
    r_cd = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cd_rev",
        cfg=cd_cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r_cd["state"]["positions"] or len(r_cd["state"]["positions"]) >= 1
    for pos in r_cd["state"]["positions"].values():
        assert "Long HL" in str(pos.get("direction", "")) or pos.get("hl_side") == "long"
    bin_margin = sum(float(p.get("cex_margin_usd", 0.0)) for p in r_cd["state"]["positions"].values())
    assert bin_margin <= r_cd["state"]["equity_usd"] * 0.25 + 1e-6

    # 2. Spot+Perp Reverse Carry opens direction='reverse' (short spot borrow + long perp)
    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_rev",
        cfg=h.build_config_if_supported(
            spa.SpotPerpPaperConfig,
            enable_reverse_carry=True,
            default_spot_borrow_apr_pct=5.0,
            min_clean_streak=1,
            enforce_settlement_window=False,
        ),
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 1e8),
    )
    assert r_sp["state"]["positions"]["ETH"]["direction"] == "reverse"


# === F18: HyperEVM Chain 999 Fast RPC ===


def test_f18_fast_rpc_selection_and_healthy_latency_under_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast_url = "https://local-rpc.internal/evm"
    slow_url = "https://slow-rpc.internal/evm"
    client = h.make_hyperevm_rpc_client(rpc_latencies_ms={fast_url: 0.0, slow_url: 35.0})
    try:
        monkeypatch.setenv("HL_HYPEREVM_RPC_URLS", f"{slow_url},{fast_url}")
        monkeypatch.setenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", "100")
        best_url, best_lat = evm.resolve_hyperevm_rpc_url(client, primary_url=slow_url)
        assert best_url == fast_url
        assert best_lat < 50.0

        snap = evm.run_hyperevm_defi_scan(client=client, rpc_url=slow_url, info_url="https://mock-core.local/info")
        assert snap.chain.chain_id == 999
        assert snap.chain.rpc_latency_ms < 100.0
        assert snap.spot_arb_skipped_reason is None
        assert len(snap.evm_arb) > 0
    finally:
        client.close()


def test_f18_slow_rpc_above_max_latency_env_skips_spot_arb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slow_url = "https://slow-rpc.internal/evm"
    client = h.make_hyperevm_rpc_client(rpc_latencies_ms={slow_url: 25.0})
    try:
        monkeypatch.setenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", "10")
        snap_skip = evm.run_hyperevm_defi_scan(client=client, rpc_url=slow_url, info_url="https://mock-core.local/info")
        assert snap_skip.spot_arb_skipped_reason == "high_rpc_latency"
        assert snap_skip.evm_arb == []
        assert snap_skip.chain.block_number == 123_456
        assert len(snap_skip.spot_perp_basis) > 0

        snap_ok = evm.run_hyperevm_defi_scan(
            client=client,
            rpc_url=slow_url,
            info_url="https://mock-core.local/info",
            max_spot_arb_rpc_latency_ms=500.0,
        )
        assert snap_ok.spot_arb_skipped_reason is None
        assert len(snap_ok.evm_arb) > 0
    finally:
        client.close()


def test_f18_rpc_timeout_and_503_failover_vs_total_outage_raises() -> None:
    def _transport_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "timeout" in url:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if "503" in url:
            return httpx.Response(503, json={"error": "down"})
        body = json.loads(request.content.decode("utf-8"))
        method = str(body.get("method") or "")
        if method == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(999)})
        if method == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(123_456)})
        if method == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": hex(100_000_000)})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

    with httpx.Client(transport=httpx.MockTransport(_transport_handler)) as client:
        best_url, best_lat = evm.resolve_hyperevm_rpc_url(
            client,
            primary_url="https://dead-timeout.local/evm",
            candidate_urls=(
                "https://dead-timeout.local/evm",
                "https://http-503.local/evm",
                "https://healthy.local/evm",
            ),
        )
        assert best_url == "https://healthy.local/evm"
        assert math.isfinite(best_lat)

        _, dead_lat = evm.resolve_hyperevm_rpc_url(
            client,
            primary_url="https://dead-timeout.local/evm",
            candidate_urls=("https://dead-timeout.local/evm", "https://http-503.local/evm"),
        )
        assert dead_lat == float("inf")
        with pytest.raises(httpx.HTTPError):
            evm.fetch_hyperevm_chain_health(client, rpc_url="https://http-503.local/evm")


def test_f18_malformed_jsonrpc_and_wrong_chain_id_rejection() -> None:
    def _bad_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "rpc-err" in url:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "internal error"}})
        if "html" in url:
            return httpx.Response(200, content=b"<html>502</html>", headers={"content-type": "text/html"})
        if "bad-hex" in url:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "not_hex"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x1"})

    with httpx.Client(transport=httpx.MockTransport(_bad_handler)) as client:
        with pytest.raises(RuntimeError):
            evm.rpc_call(client, "eth_chainId", [], rpc_url="https://rpc-err.local/evm")
        with pytest.raises(ValueError):
            evm.rpc_call(client, "eth_chainId", [], rpc_url="https://html.local/evm")
        with pytest.raises(ValueError):
            evm.fetch_hyperevm_chain_health(client, rpc_url="https://bad-hex.local/evm")

        chain = evm.fetch_hyperevm_chain_health(client, rpc_url="https://wrong-chain.local/evm")
        assert chain.chain_id == 1


def test_f18_zero_secrets_in_hyperevm_outputs_and_cli_help(e2e_hyperevm_client) -> None:
    snap = evm.run_hyperevm_defi_scan(
        client=e2e_hyperevm_client,
        rpc_url="https://mock-rpc.local/evm",
        info_url="https://mock-core.local/info",
    )
    h.assert_no_secrets_in_text(evm.format_hyperevm_defi_markdown(snap))
    h.assert_no_secrets_in_text(json.dumps(snap.to_dict()))

    for rel in ("src/hl_quant/hl_hyperevm_defi.py", "scripts/analytics/run_hl_hyperevm_defi_scan.py"):
        h.assert_no_secrets_in_text((h.REPO_WORKTREE_ROOT / rel).read_text(encoding="utf-8"))

    with pytest.raises(AssertionError):
        h.assert_no_secrets_in_text("https://rpc.example.com/v2/secretAlchemyKey1234567890")
    with pytest.raises(AssertionError):
        h.assert_no_secrets_in_text("https://rpc.example.com/evm?api_key=secretRpcKey1234567890")

    r_help = h.invoke_script_app("run_hl_hyperevm_defi_scan", ["--help"])
    assert r_help.exit_code == 0
    plain_help = h.strip_ansi(r_help.output)
    assert "--rpc-urls" in plain_help
    assert "HyperEVM JSON-RPC" in plain_help


# === F19: 14-Day Go-Live Gate Scaling ===


def test_f19_go_live_gate_13_9_vs_14_0_days_weight_scaling_boundary() -> None:
    rets = [0.002] * 20

    def _make_sleeves(days_val: float) -> dict[str, dict[str, Any]]:
        return {
            "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
            "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
            "cex_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
            "hip3_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
            "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets, "days_tracked": days_val},
            "micro_alpha_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets, "days_tracked": days_val},
            "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
            "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
        }

    cfg = ap.AutopilotConfig()
    w_pre = ap.compute_autopilot_target_weights(
        _make_sleeves(13.9),
        cta_active=True,
        cfg=cfg,
        go_live_gate={"ready_for_mainnet": False},
    )
    assert w_pre["stat_arb_paper"] <= 0.08 + 1e-4
    assert w_pre["micro_alpha_paper"] <= 0.02 + 1e-4

    w_post = ap.compute_autopilot_target_weights(
        _make_sleeves(14.0),
        cta_active=True,
        cfg=cfg,
        go_live_gate={"ready_for_mainnet": True},
    )
    assert 0.12 - 1e-4 <= w_post["stat_arb_paper"] <= 0.18 + 1e-4
    assert 0.03 - 1e-4 <= w_post["micro_alpha_paper"] <= 0.05 + 1e-4
    assert sum(w_post.values()) == pytest.approx(1.0, abs=1e-3)


def test_f19_go_live_gate_zero_and_missing_observation_days_fallback(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    rets = [0.002] * 20
    sleeves = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
        "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
        "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets, "days_tracked": 0.0},
        "micro_alpha_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=ap.AutopilotConfig())
    assert w["stat_arb_paper"] <= 0.08 + 1e-4
    assert w["micro_alpha_paper"] <= 0.02 + 1e-4

    h.seed_sleeve_state(e2e_data_root, "stat_arb_paper", equity_usd=100_000.0, positions={"ETH/BTC": {"notional_a_usd": 10_000.0}}, tick_returns=rets, base_ts_ms=e2e_base_now_ms)
    h.seed_sleeve_state(e2e_data_root, "micro_alpha_paper", equity_usd=100_000.0, positions={"ETH": {"notional_usd": 10_000.0}}, tick_returns=rets, base_ts_ms=e2e_base_now_ms)
    r_tick = ap.run_autopilot_tick(data_root=e2e_data_root, now_ms=e2e_base_now_ms, daily_closes=_flat_cta_closes())
    assert r_tick["state"]["target_weights"]["stat_arb_paper"] <= 0.08 + 1e-4
    assert r_tick["state"]["target_weights"]["micro_alpha_paper"] <= 0.02 + 1e-4


def test_f19_go_live_gate_payback_payload_13_9_vs_14_0_days_criterion(tmp_path: Path) -> None:
    def _obs_crit(payload: dict[str, Any]) -> dict[str, Any]:
        for c in payload["go_live_gate"]["criteria"]:
            if c["id"] == "observation_days":
                return c
        raise AssertionError("observation_days criterion missing")

    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    c_empty = _obs_crit(pb.build_payback_payload(d_empty))
    assert c_empty["passed"] is False
    assert c_empty["progress_pct"] < 10.0

    d_pre = tmp_path / "pre_13_88"
    h.seed_autopilot_history(d_pre, n_ticks=15, dt_hours=23.8)
    p_pre = pb.build_payback_payload(d_pre)
    assert _obs_crit(p_pre)["passed"] is False
    assert p_pre["go_live_gate"]["ready_for_mainnet"] is False

    d_pass = tmp_path / "pass_14_0"
    h.seed_autopilot_history(d_pass, n_ticks=15, dt_hours=24.0)
    assert _obs_crit(pb.build_payback_payload(d_pass))["passed"] is True


def test_f19_go_live_gate_degenerate_drawdown_and_negative_sharpe_blocks_scaling_at_30d() -> None:
    neg_rets = [-0.005] * 20

    def _sleeves(dd_pct: float) -> dict[str, dict[str, Any]]:
        return {
            "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": [0.002] * 20},
            "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": [0.002] * 20},
            "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": neg_rets, "days_tracked": 30.0, "trailing_dd_pct": dd_pct},
            "micro_alpha_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": neg_rets, "days_tracked": 30.0, "trailing_dd_pct": dd_pct},
            "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
            "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
        }

    cfg = ap.AutopilotConfig(sleeve_dd_warn_pct=2.0, sleeve_dd_stop_pct=4.0)
    w_warn = ap.compute_autopilot_target_weights(_sleeves(3.99), cta_active=True, cfg=cfg, go_live_gate={"ready_for_mainnet": True})
    assert w_warn["stat_arb_paper"] <= 0.09 + 1e-4

    w_stop = ap.compute_autopilot_target_weights(_sleeves(4.00), cta_active=True, cfg=cfg, go_live_gate={"ready_for_mainnet": True})
    assert w_stop["stat_arb_paper"] == 0.0
    assert w_stop["micro_alpha_paper"] == 0.0


def test_f19_go_live_gate_observation_tier_and_ready_false_override_blocks_scaling() -> None:
    rets = [0.002] * 20
    sleeves_obs = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
        "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets},
        "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets, "days_tracked": 21.0, "readiness_tier": "observation"},
        "micro_alpha_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": rets, "days_tracked": 21.0, "readiness_tier": "observation"},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    w_obs = ap.compute_autopilot_target_weights(
        sleeves_obs, cta_active=True, cfg=ap.AutopilotConfig(enforce_readiness_caps=True)
    )
    assert w_obs["stat_arb_paper"] <= 0.08 + 1e-4
    assert w_obs["micro_alpha_paper"] <= 0.02 + 1e-4

    sleeves_ready = {
        k: ({**v, "readiness_tier": "live"} if k in ("stat_arb_paper", "micro_alpha_paper") else v)
        for k, v in sleeves_obs.items()
    }
    w_override = ap.compute_autopilot_target_weights(
        sleeves_ready,
        cta_active=True,
        cfg=ap.AutopilotConfig(),
        go_live_gate={"ready_for_mainnet": False},
    )
    assert w_override["stat_arb_paper"] <= 0.08 + 1e-4
    assert w_override["micro_alpha_paper"] <= 0.02 + 1e-4


# === F20: A-S MM v3 + T-KAN Retargeting & Passive Layer ===


def test_f20_compressed_majors_disabled_and_hip3_growth_030bps_fee() -> None:
    assert mm_as.HIP3_GROWTH_MAKER_FEE_BPS == pytest.approx(0.30)
    params = mm_as.ASParams.retargeted_hip3_growth()
    assert params.effective_maker_fee_bps() == pytest.approx(0.30)
    assert mm_as.ASParams(hip3_growth_mode=False).effective_maker_fee_bps() == pytest.approx(1.50)

    for major in ("BTC", "ETH", "SOL", "HYPE"):
        book = h.make_as_l2_snapshot(major, mid_px=1000.0, spread_bps=4.99)
        spec = h.make_asset_spec(major, sz_decimals=3)
        dec = mm_as.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
        assert dec.halt_reason is not None and dec.halt_reason.startswith("compressed_major_excluded:")
        assert dec.bid_px is None and dec.ask_px is None
        assert dec.bid_sz == 0.0 and dec.ask_sz == 0.0

    nvda_book = h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=8.0)
    nvda_spec = h.make_asset_spec("xyz:NVDA", sz_decimals=2, growth_mode=True)
    dec_nvda = mm_as.compute_as_quotes(nvda_book, nvda_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
    assert dec_nvda.halt_reason is None
    assert dec_nvda.bid_px is not None and dec_nvda.ask_px is not None
    assert dec_nvda.bid_px < nvda_book.best_ask
    assert dec_nvda.ask_px > nvda_book.best_bid

    targets = mm_as.discover_mm_target_coins(None)
    assert not any(c in {"BTC", "ETH", "SOL", "HYPE"} for c in targets)


def test_f20_mid_liq_alt_spread_5bps_boundary_halt_vs_quote() -> None:
    params = mm_as.ASParams.retargeted_hip3_growth(max_quoting_half_spread_bps=25.0)
    spec = h.make_asset_spec("PENDLE", sz_decimals=1)

    b_below = h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=4.99)
    d_below = mm_as.compute_as_quotes(b_below, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
    assert d_below.halt_reason is not None and d_below.halt_reason.startswith("compressed_book_spread:")
    assert d_below.bid_px is None and d_below.ask_px is None

    for sp_bps in (5.00, 5.01):
        b_ok = h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=sp_bps)
        d_ok = mm_as.compute_as_quotes(b_ok, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
        assert d_ok.halt_reason is None
        assert d_ok.bid_px is not None and d_ok.ask_px is not None
        assert d_ok.bid_px <= b_ok.best_bid < b_ok.best_ask <= d_ok.ask_px

    b_wide = h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=25.01)
    d_wide = mm_as.compute_as_quotes(b_wide, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params)
    assert d_wide.halt_reason is not None
    assert d_wide.bid_px is None and d_wide.ask_px is None


def test_f20_tkan_forecaster_tilt_bounds_unfitted_and_nan_safety() -> None:
    unfitted = tkan.TemporalKANSplineForecaster(max_pred_bps=10.0)
    assert unfitted.predict_one([1.0] * 12) == 0.0
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.predict_batch(np.ones((3, 12)))

    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(60, 12))
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0.0, 0.2, size=60)
    fitted = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4), max_pred_bps=6.0)
    fitted.fit(X, y)

    p_hi = fitted.predict_one([1e9] * 12)
    p_lo = fitted.predict_one([-1e9] * 12)
    assert -6.0 <= p_hi <= 6.0
    assert -6.0 <= p_lo <= 6.0
    assert fitted.predict_one([float("nan")] * 12) == 0.0
    assert fitted.predict_one([1.0, 2.0]) == 0.0

    book = h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=8.0)
    spec = h.make_asset_spec("PENDLE", sz_decimals=2)
    params = mm_as.ASParams(max_lead_shift_bps=3.0)
    dec_hi = mm_as.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params, tkan_tilt_bps=100.0)
    assert dec_hi.fair_px == pytest.approx(book.microprice * (1.0 + 3.0 / 1e4), rel=1e-6)

    dec_nan = mm_as.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=params, tkan_tilt_bps=float("nan"))
    assert dec_nan.fair_px == pytest.approx(book.microprice, rel=1e-9)
    assert dec_nan.bid_px is not None and math.isfinite(dec_nan.bid_px)


def test_f20_alpha_decay_monitor_empty_constant_and_negative_ic_halt() -> None:
    mon = tkan.RollingAlphaDecayMonitor(
        window_size=20,
        min_samples=10,
        full_ic_threshold=0.08,
        zero_ic_threshold=0.0,
        cold_start_scale=0.5,
    )
    snap0 = mon.snapshot()
    assert snap0.samples == 0 and snap0.decayed is False and snap0.rolling_ic == 0.0 and snap0.confidence_scale == 0.5

    snap_bad = mon.update(float("nan"), 1.0)
    assert snap_bad.samples == 0
    mon.update(float("inf"), 1.0)
    assert mon.snapshot().samples == 0

    for i in range(9):
        mon.update(float(i), float(i))
    s9 = mon.snapshot()
    assert s9.samples == 9 and s9.decayed is False and s9.rolling_ic == 0.0 and s9.confidence_scale == 0.5

    mon_const = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10, cold_start_scale=0.5)
    for _ in range(10):
        mon_const.update(1.0, 1.0)
    sc = mon_const.snapshot()
    assert sc.rolling_ic == 0.0 and sc.confidence_scale == 0.0 and sc.decayed is True

    mon_neg = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10, cold_start_scale=0.5)
    for i in range(12):
        mon_neg.update(float(i), float(-i))
    sn = mon_neg.snapshot()
    assert sn.rolling_ic < 0.0 and sn.confidence_scale == 0.0 and sn.decayed is True

    book = h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=8.0)
    spec = h.make_asset_spec("PENDLE", sz_decimals=2)
    dec_halt = mm_as.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        params=mm_as.ASParams(tkan_halt_on_decay=True),
        tkan_decayed=True,
    )
    assert dec_halt.halt_reason == "tkan_alpha_decayed"

    dec_pass = mm_as.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        params=mm_as.ASParams(tkan_halt_on_decay=False),
        tkan_decayed=True,
    )
    assert dec_pass.halt_reason is None


def test_f20_passive_alo_helper_growth_mode_decay_and_major_leg_override() -> None:
    q_btc = mm_as.compute_passive_execution_quote(
        "BTC",
        "buy",
        book=h.make_as_l2_snapshot("BTC", mid_px=80_000.0, spread_bps=1.0),
        params=mm_as.ASParams.retargeted_hip3_growth(),
        notional_usd=0.0,
    )
    assert q_btc.halt_reason is None
    assert q_btc.post_only_safe is True
    assert q_btc.tif == "Alo"
    assert q_btc.sz == 0.0

    rng = np.random.default_rng(5)
    X = rng.normal(0.0, 1.0, size=(60, 12))
    y = 0.9 * X[:, 0] + rng.normal(0.0, 0.2, size=60)
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fc.fit(X, y)

    decayed_mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    for i in range(12):
        decayed_mon.update(float(i), float(-i))

    q_nvda = mm_as.compute_passive_execution_quote(
        "xyz:NVDA",
        "sell",
        book=h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=8.0),
        growth_mode=True,
        tkan_forecaster=fc,
        alpha_decay_monitor=decayed_mon,
        tkan_feature_row=X[-1],
        notional_usd=1000.0,
    )
    assert q_nvda.maker_fee_bps == pytest.approx(0.30)
    assert q_nvda.tkan_tilt_bps == 0.0
    assert q_nvda.post_only_safe is True


def test_f20_mm_paper_queue_tick_tkan_integration_and_retargeted_discovery(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
) -> None:
    rng = np.random.default_rng(23)
    X = rng.normal(0.0, 1.0, size=(60, 12))
    y = 0.8 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.2, size=60)
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fc.fit(X, y)

    healthy_mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    for i in range(12):
        healthy_mon.update(float(i), float(i) + 0.1)

    snaps = {
        "xyz:NVDA": h.make_l2_book(120.0, spread_bps=8.0),
        "BTC": h.make_l2_book(80_000.0, spread_bps=2.0),
    }
    params = mm_as.ASParams.retargeted_hip3_growth(tkan_halt_on_decay=True)
    mm_as.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("xyz:NVDA", "BTC"),
        snapshots=snaps,
        params=params,
        now_ms=e2e_base_now_ms,
        out_subdir="hl_mm_paper_queue",
        tkan_forecasters={"xyz:NVDA": fc},
        alpha_decay_monitors={"xyz:NVDA": healthy_mon},
    )
    summ1 = h.read_state_json(e2e_data_root / "hl_mm_paper_queue" / "summary.json")
    assert summ1["summaries"]["BTC"]["halt_reason"].startswith("compressed_major_excluded:")
    nvda1 = summ1["summaries"]["xyz:NVDA"]
    for key in ("tkan_tilt_bps", "tkan_alpha_ic", "tkan_confidence_scale", "tkan_decayed", "tkan_state"):
        assert key in nvda1
    assert nvda1["tkan_decayed"] is False

    decayed_mon = tkan.RollingAlphaDecayMonitor(window_size=20, min_samples=10)
    for i in range(12):
        decayed_mon.update(float(i), float(-i))
    mm_as.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("xyz:NVDA", "BTC"),
        snapshots=snaps,
        params=params,
        now_ms=e2e_base_now_ms + 60_000,
        out_subdir="hl_mm_paper_queue",
        tkan_forecasters={"xyz:NVDA": fc},
        alpha_decay_monitors={"xyz:NVDA": decayed_mon},
    )
    summ2 = h.read_state_json(e2e_data_root / "hl_mm_paper_queue" / "summary.json")
    assert summ2["summaries"]["xyz:NVDA"]["tkan_decayed"] is True
    assert summ2["summaries"]["xyz:NVDA"]["halt_reason"] == "tkan_alpha_decayed"
