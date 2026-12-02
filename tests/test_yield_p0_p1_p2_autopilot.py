"""Comprehensive M1 regression tests for Yield Improvements P0/P1/P2 (F1, F2, F3, F4-central, F19)."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_ticks(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _flat_closes() -> dict[str, list[float]]:
    return {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}


def _seed_five_sleeves(data_root: Path, *, deployed: bool = True) -> None:
    if deployed:
        _write_json(
            data_root / "hl_spot_perp_paper" / "state.json",
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 10_000.0,
                "hlp_reserve_usd": 0.0,
                "blended_portfolio_apr_pct": 14.0,
                "positions": {"BTC": {"notional_usd": 90_000.0}},
                "risk_telemetry": {"gross_leverage": 1.8, "net_delta_pct": 0.0},
            },
        )
        _write_json(
            data_root / "hl_cross_dex_paper" / "state.json",
            {
                "equity_usd": 50_000.0,
                "starting_capital_usd": 50_000.0,
                "positions": {"ETH": {"leg_notional_usd": 45_000.0, "margin_locked_usd": 45_000.0}},
            },
        )
        _write_json(
            data_root / "hl_cex_dex_paper" / "state.json",
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 10_000.0,
                "positions": {"SOL": {"notional_usd": 90_000.0}},
                "risk_telemetry": {"gross_leverage": 1.8},
            },
        )
        _write_json(
            data_root / "hl_hip3_paper" / "state.json",
            {
                "equity_usd": 50_000.0,
                "starting_capital_usd": 50_000.0,
                "positions": {"NVDA": {"leg_notional_usd": 45_000.0, "margin_locked_usd": 45_000.0}},
            },
        )
        _write_json(
            data_root / "hl_stat_arb_paper" / "state.json",
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 10_000.0,
                "positions": {"ETH/BTC": {"notional_a_usd": 45_000.0, "notional_b_usd": 45_000.0}},
                "risk_telemetry": {"gross_leverage": 1.8},
            },
        )
    else:
        for folder, eq in (
            ("hl_spot_perp_paper", 100_000.0),
            ("hl_cross_dex_paper", 50_000.0),
            ("hl_cex_dex_paper", 100_000.0),
            ("hl_hip3_paper", 50_000.0),
            ("hl_stat_arb_paper", 100_000.0),
        ):
            sweep = ap.compute_treasury_auto_sweep(eq, 0.0, 0, lending_apr_pct=5.5, dt_hours=24.0)
            st = {"equity_usd": eq, "starting_capital_usd": eq, "positions": {}}
            ap.apply_treasury_auto_sweep_to_state(st, sweep)
            _write_json(data_root / folder / "state.json", st)


# --------------------------------------------------------------------------- F1


def test_f1_shrunk_correlation_matrix_regimes_and_psd() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0.001, 0.01, 25)
    dates = [f"2026-11-{d + 1:02d}" for d in range(25)]
    s1_full = {d: float(v) for d, v in zip(dates, base, strict=True)}
    s2_full = {d: float(0.9 * v + 0.1 * n) for d, v, n in zip(dates, base, rng.normal(0.0, 0.005, 25), strict=True)}

    # 1. N < 7 -> freeze off-diagonals to 0.0 (identity)
    r5 = ar.compute_shrunk_correlation_matrix({"a": dict(list(s1_full.items())[:5]), "b": dict(list(s2_full.items())[:5])})
    assert r5["global_overlap_days"] == 5
    assert r5["global_lambda"] == pytest.approx(1.0)
    assert r5["corr_matrix"][0][1] == 0.0
    assert r5["corr_matrix"][1][0] == 0.0

    # 2. N = 10 (7 <= N < 21) -> lambda = max(0.5, 1 - 10/30) = 0.6667
    s1_10 = dict(list(s1_full.items())[:10])
    s2_10 = dict(list(s2_full.items())[:10])
    rho_10 = float(np.corrcoef(list(s1_10.values()), list(s2_10.values()))[0, 1])
    r10 = ar.compute_shrunk_correlation_matrix({"a": s1_10, "b": s2_10})
    lam_10 = 1.0 - 10.0 / 30.0
    assert r10["global_lambda"] == pytest.approx(lam_10, abs=1e-4)
    assert r10["corr_matrix"][0][1] == pytest.approx((1.0 - lam_10) * rho_10, abs=1e-4)

    # 3. N = 18 (7 <= N < 21) -> lambda clamped at max(0.5, 1 - 18/30) = 0.5
    s1_18 = dict(list(s1_full.items())[:18])
    s2_18 = dict(list(s2_full.items())[:18])
    rho_18 = float(np.corrcoef(list(s1_18.values()), list(s2_18.values()))[0, 1])
    r18 = ar.compute_shrunk_correlation_matrix({"a": s1_18, "b": s2_18})
    assert r18["global_lambda"] == pytest.approx(0.5, abs=1e-4)
    assert r18["corr_matrix"][0][1] == pytest.approx(0.5 * rho_18, abs=1e-4)

    # 4. N >= 21 -> lambda = 0.0 (full sample correlation)
    rho_25 = float(np.corrcoef(list(s1_full.values()), list(s2_full.values()))[0, 1])
    r25 = ar.compute_shrunk_correlation_matrix({"a": s1_full, "b": s2_full})
    assert r25["global_lambda"] == pytest.approx(0.0, abs=1e-6)
    assert r25["corr_matrix"][0][1] == pytest.approx(rho_25, abs=1e-4)

    # 5. Heterogeneous overlap PSD safeguard: A-B overlap 25d (+0.95), B-C overlap 25d (+0.95), A-C overlap 3d (0.0)
    dates_het = [f"2026-10-{d + 1:02d}" for d in range(28)]
    vec = rng.normal(0.001, 0.01, 28)
    s_a = {dates_het[i]: float(vec[i]) for i in range(25)}
    s_b = {dates_het[i]: float(vec[i]) for i in range(28)}
    s_c = {dates_het[i]: float(vec[i]) for i in range(22, 28)}  # overlaps A on 3 days (22..24), B on 6 days -> try 7 days for B-C
    s_b2 = {dates_het[i]: float(vec[i]) for i in range(28)}
    s_a2 = {dates_het[i]: float(vec[i]) for i in range(25)}
    s_c2 = {dates_het[i]: float(vec[i]) for i in range(21, 28)}  # overlaps A on 4d (<7 -> 0.0), B on 7d (lambda=0.7667)
    r_het = ar.compute_shrunk_correlation_matrix({"a": s_a2, "b": s_b2, "c": s_c2})
    eigvals = np.linalg.eigvalsh(np.asarray(r_het["corr_matrix"], dtype=float))
    assert float(np.min(eigvals)) > 0.0
    assert r_het["corr_matrix"][0][0] == pytest.approx(1.0)
    assert len(s_a) == 25 and len(s_b) == 28 and len(s_c) == 6


def test_f1_autopilot_erc_penalizes_correlated_sleeves_and_preserves_backward_compat() -> None:
    rng = np.random.default_rng(7)
    # Build 25 daily returns where spot_perp and cross_dex are ~0.95 correlated while hip3 is orthogonal,
    # all with identical volatility and Sharpe.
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

    def _make_sleeves(rets_map: dict[str, dict[str, float]]) -> dict[str, dict]:
        # Keep tick-level Sharpe/vol identical across all 3 sleeves so only correlation drives weight shift
        tick_rets = [0.001, 0.002, 0.0005, 0.0015, 0.001, 0.002]
        return {
            "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": rets_map["spot_perp_paper"]},
            "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": rets_map["cross_dex_paper"]},
            "hip3_paper": {"active": True, "positions_count": 2, "deployed_frac": 1.0, "returns": tick_rets, "daily_returns": rets_map["hip3_paper"]},
            "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
            "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
        }

    cfg = ap.AutopilotConfig(min_risk_parity_days=0.0, enable_idle_sleeve_hlp_sweep=False)
    w_5 = ap.compute_autopilot_target_weights(_make_sleeves(dr_5), cta_active=False, cfg=cfg)
    w_25 = ap.compute_autopilot_target_weights(_make_sleeves(dr_25), cta_active=False, cfg=cfg)
    # With N >= 21 and rho ~ 0.95 between spot_perp & cross_dex, uncorrelated hip3 receives higher weight
    assert w_25["hip3_paper"] > w_5["hip3_paper"]
    assert (w_25["spot_perp_paper"] + w_25["cross_dex_paper"]) < (w_5["spot_perp_paper"] + w_5["cross_dex_paper"])

    # Backward compatibility: calling without daily_returns reduces identically to R = I (N < 7)
    sleeves_no_dr = _make_sleeves(dr_5)
    for k in ("spot_perp_paper", "cross_dex_paper", "hip3_paper"):
        sleeves_no_dr[k].pop("daily_returns")
    w_compat = ap.compute_autopilot_target_weights(sleeves_no_dr, cta_active=False, cfg=cfg)
    assert w_compat == w_5


# --------------------------------------------------------------------------- F2


def test_f2_ewma_alpha_02_and_hard_limit_breach_bypass(tmp_path: Path) -> None:
    cfg_default = ap.AutopilotConfig()
    assert cfg_default.target_weight_ewma_alpha == pytest.approx(0.2)
    assert cfg_default.rebalance_deadband_pct == pytest.approx(3.0)
    assert cfg_default.rebalance_l1_deadband_pct == pytest.approx(8.0)
    assert cfg_default.min_rebalance_interval_hours == pytest.approx(72.0)

    _seed_five_sleeves(tmp_path, deployed=True)
    ap_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(min_tick_spacing_min=0.0)
    t0 = 1_796_000_000_000
    r1 = ap.run_autopilot_tick(data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())
    w1 = dict(r1["state"]["target_weights"])

    # On tick 2, close hip3_paper (readiness cap -> 0 or remove state) and shift raw target for spot_perp via readiness cap
    _write_json(
        tmp_path / "hl_hip3_paper" / "state.json",
        {"equity_usd": 50_000.0, "starting_capital_usd": 50_000.0, "positions": {}},
    )
    # Give spot_perp_paper a 15-day track & simulate prev_targets perturbation to verify exact 0.2 * new + 0.8 * prev
    st1 = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    st1["target_weights"]["cross_dex_paper"] = 0.40
    st1["target_weights"]["spot_perp_paper"] = 0.05
    _write_json(ap_dir / "state.json", st1)

    r2 = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=_flat_closes()
    )
    w2 = r2["state"]["target_weights"]
    # With alpha=0.2, cross_dex_paper moves only 20% of the way from 0.40 toward raw (~0.18), staying > 0.30
    assert 0.30 < w2["cross_dex_paper"] < 0.40
    assert w1["cross_dex_paper"] < w2["cross_dex_paper"]

    # Hard breach (tier0 reserve < min_tier0_reserve_weight - 0.02) bypasses EWMA immediately
    st2 = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    st2["sleeve_allocations_usd"]["tier0_lending_reserve"] = 0.0
    _write_json(ap_dir / "state.json", st2)
    r3 = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 8 * 3_600_000, daily_closes=_flat_closes()
    )
    assert r3["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r3["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"
    assert r3["state"]["target_weights"]["cross_dex_paper"] < 0.25


def test_f2_l1_deadband_8pct_and_single_sleeve_3pct_and_cooldown_72h(tmp_path: Path) -> None:
    _seed_five_sleeves(tmp_path, deployed=True)
    ap_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(target_weight_ewma_alpha=1.0, min_tick_spacing_min=0.0)
    t0 = 1_796_000_000_000
    ap.run_autopilot_tick(data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())

    # 1. Small multi-sleeve drift: 4 sleeves each drift ~1.5% -> max_drift < 3.0% AND L1 = 6.0% < 8.0% -> NO rebalance
    st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    gross = sum(st["sleeve_allocations_usd"].values())
    st["sleeve_allocations_usd"]["spot_perp_paper"] += 0.015 * gross
    st["sleeve_allocations_usd"]["cross_dex_paper"] += 0.015 * gross
    st["sleeve_allocations_usd"]["cex_dex_paper"] -= 0.015 * gross
    st["sleeve_allocations_usd"]["hip3_paper"] -= 0.015 * gross
    _write_json(ap_dir / "state.json", st)
    r_sub = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=_flat_closes()
    )
    assert r_sub["state"]["rebalances_count"] == 0
    assert r_sub["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_sub["state"]["risk_telemetry"]["l1_weight_drift_pct"] == pytest.approx(6.0, abs=0.4)

    # 2. L1 deadband trigger: 4 sleeves each drift ~2.2% -> max_drift = 2.2% < 3.0%, L1 = 8.8% >= 8.0% -> REBALANCES!
    st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    tw = st["target_weights"]
    gross = sum(st["sleeve_allocations_usd"].values())
    alloc = {k: round(gross * w, 2) for k, w in tw.items()}
    alloc["spot_perp_paper"] += 0.022 * gross
    alloc["cross_dex_paper"] += 0.022 * gross
    alloc["cex_dex_paper"] -= 0.022 * gross
    alloc["hip3_paper"] -= 0.022 * gross
    st["sleeve_allocations_usd"] = alloc
    _write_json(ap_dir / "state.json", st)
    r_l1 = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 8 * 3_600_000, daily_closes=_flat_closes()
    )
    assert r_l1["state"]["rebalances_count"] == 1
    assert r_l1["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_l1["state"]["risk_telemetry"]["rebalance_reason"].startswith("deadband_l1_drift(")
    assert r_l1["state"]["risk_telemetry"]["pre_rebalance_l1_drift_pct"] >= 8.0
    assert r_l1["state"]["risk_telemetry"]["l1_weight_drift_pct"] < 1.0

    # 3. Cooldown 72h: at +24h and +48h after rebalance at t0+8h, 4% single-sleeve drift is blocked
    for h_delta in (24, 48):
        st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
        gross = sum(st["sleeve_allocations_usd"].values())
        st["sleeve_allocations_usd"]["spot_perp_paper"] += 0.04 * gross
        st["sleeve_allocations_usd"]["cross_dex_paper"] -= 0.04 * gross
        _write_json(ap_dir / "state.json", st)
        r_blk = ap.run_autopilot_tick(
            data_root=tmp_path,
            state_dir=ap_dir,
            cfg=cfg,
            now_ms=t0 + (8 + h_delta) * 3_600_000,
            daily_closes=_flat_closes(),
        )
        assert r_blk["state"]["rebalances_count"] == 1
        assert r_blk["state"]["risk_telemetry"]["rebalanced_this_tick"] is False

    # 4. At +72h after rebalance (t0 + 80h), scheduled rebalance succeeds
    r_ok = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 80 * 3_600_000, daily_closes=_flat_closes()
    )
    assert r_ok["state"]["rebalances_count"] == 2
    assert r_ok["state"]["risk_telemetry"]["rebalance_reason"].startswith("deadband_drift(")

    # 5. Only 4h later (t0 + 84h), hard_limit_breach (CTA > 5.5%) bypasses 72h cooldown immediately
    st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    gross = sum(st["sleeve_allocations_usd"].values())
    st["sleeve_allocations_usd"]["crisis_cta"] = 0.08 * gross
    st["sleeve_allocations_usd"]["spot_perp_paper"] = max(0.0, st["sleeve_allocations_usd"]["spot_perp_paper"] - 0.08 * gross)
    _write_json(ap_dir / "state.json", st)
    r_hb = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 84 * 3_600_000, daily_closes=_flat_closes()
    )
    assert r_hb["state"]["rebalances_count"] == 3
    assert r_hb["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"


# --------------------------------------------------------------------------- F3


def test_f3_hlp_reserve_8_to_10_pct_and_lower_tier0_on_active_sleeves(tmp_path: Path) -> None:
    _seed_five_sleeves(tmp_path, deployed=True)
    # Give spot_perp_paper internal HLP share (0.15 and 0.40) while hl_hlp_hedge is missing (eff_max_hlp = 0.10)
    for internal_hlp in (0.15, 0.40):
        sp_path = tmp_path / "hl_spot_perp_paper" / "state.json"
        sp_doc = json.loads(sp_path.read_text(encoding="utf-8"))
        sp_doc["hlp_reserve_usd"] = round(100_000.0 * internal_hlp, 2)
        _write_json(sp_path, sp_doc)

        sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
        cfg = ap.AutopilotConfig(
            max_hlp_reserve_weight=0.10,
            enable_idle_sleeve_hlp_sweep=True,
            enable_idle_sleeve_lending_sweep=True,
            sweep_all_idle_cash=True,
            max_idle_reserve_weight=0.80,
        )
        w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
        assert 0.08 - 1e-4 <= w["hlp_savings_reserve"] <= 0.10 + 1e-4
        look_through = w["hlp_savings_reserve"] + w["spot_perp_paper"] * internal_hlp
        assert look_through <= 0.10 + 1e-4
        # With active 90%-deployed sleeves, tier0_lending_reserve stays near ~18-35%, not ~48.65%
        assert 0.10 <= w["tier0_lending_reserve"] <= 0.35
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- F4-central


def test_f4_central_treasury_auto_sweep_contract() -> None:
    # 1. Open positions -> retains <= 10% margin buffer, sweeps excess
    sw_open = ap.compute_treasury_auto_sweep(
        equity_usd=100_000.0,
        locked_capital_usd=40_000.0,
        open_positions_count=2,
        margin_buffer_share=0.10,
        lending_apr_pct=6.0,
        dt_hours=24.0,
    )
    assert sw_open.margin_buffer_usd == pytest.approx(10_000.0)
    assert sw_open.free_cash_usd == pytest.approx(10_000.0)
    assert sw_open.swept_treasury_usd == pytest.approx(50_000.0)
    assert sw_open.in_centralized_treasury is False
    assert sw_open.tick_idle_yield_usd == pytest.approx(50_000.0 * (0.06 / 8760.0) * 24.0, rel=1e-4)

    # 2. Zero positions -> 0% buffer, 100% in centralized Treasury pool
    sw_flat = ap.compute_treasury_auto_sweep(
        equity_usd=100_000.0,
        locked_capital_usd=0.0,
        open_positions_count=0,
        lending_apr_pct=5.5,
        dt_hours=12.0,
    )
    assert sw_flat.margin_buffer_usd == 0.0
    assert sw_flat.free_cash_usd == 0.0
    assert sw_flat.swept_treasury_usd == pytest.approx(100_000.0)
    assert sw_flat.in_centralized_treasury is True

    # 3. Signal opens position -> pulls capital back from centralized pool
    sw_pullback = ap.compute_treasury_auto_sweep(
        equity_usd=100_000.0,
        locked_capital_usd=30_000.0,
        open_positions_count=1,
        prev_swept_treasury_usd=sw_flat.swept_treasury_usd,
        signal_triggered=True,
    )
    assert sw_pullback.free_cash_usd == pytest.approx(10_000.0)
    assert sw_pullback.swept_treasury_usd == pytest.approx(60_000.0)
    assert sw_pullback.capital_pulled_back_usd == pytest.approx(40_000.0)
    assert sw_pullback.capital_pullback_on_signal is True

    st = ap.apply_treasury_auto_sweep_to_state({}, sw_pullback)
    assert st["free_cash_usd"] == pytest.approx(10_000.0)
    assert st["swept_treasury_usd"] == pytest.approx(60_000.0)
    assert st["pooled_treasury_usd"] == pytest.approx(60_000.0)
    assert st["capital_pullback_on_signal"] is True
    assert st["capital_pulled_back_usd"] == pytest.approx(40_000.0)


def test_f4_central_no_circular_import_and_zero_double_counting(tmp_path: Path) -> None:
    # Reload hl_autopilot cleanly to verify it never imports hl_spot_perp_arb at module import time
    sys.modules.pop("hl_quant.hl_autopilot", None)
    ap_fresh = importlib.import_module("hl_quant.hl_autopilot")
    assert "spa" not in vars(ap_fresh)
    for mod in (
        "hl_quant.hl_spot_perp_arb",
        "hl_quant.hl_cross_dex_paper",
        "hl_quant.hl_cex_dex_paper",
        "hl_quant.hl_hip3_paper",
        "hl_quant.hl_stat_arb_paper",
    ):
        importlib.import_module(mod)

    # Seed all 5 sleeves at 0 open positions with 100% swept_treasury_usd and pre-existing cum_idle_yield_usd
    _seed_five_sleeves(tmp_path, deployed=False)
    for folder in ("hl_spot_perp_paper", "hl_cross_dex_paper", "hl_cex_dex_paper", "hl_hip3_paper", "hl_stat_arb_paper"):
        p = tmp_path / folder / "state.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["cum_idle_yield_usd"] = 250.0
        _write_json(p, doc)

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    for name in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "stat_arb_paper"):
        assert sleeves[name]["deployed_frac"] == 0.0
        assert sleeves[name]["in_centralized_treasury"] is True
        assert sleeves[name]["swept_treasury_usd"] > 0.0

    t0 = 1_796_000_000_000
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
        rebalance_cost_bps=0.0,
        mgmt_fee_annual_pct=0.0,
        perf_fee_pct=0.0,
    )
    res = ap.run_autopilot_tick(data_root=tmp_path, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())
    st = res["state"]
    # Zero double-counting: initial equity stays 250,000.0 (not inflated by sleeve swept_treasury_usd or cum_idle_yield_usd)
    assert st["gross_equity_usd"] == pytest.approx(250_000.0, abs=1.0)
    assert st["cum_tier0_lending_yield_usd"] == 0.0
    assert st["treasury_pool"]["sleeve_swept_treasury_usd"] == pytest.approx(400_000.0)
    assert len(st["treasury_pool"]["sleeve_in_centralized_treasury"]) == 5


# --------------------------------------------------------------------------- F19


def test_f19_stat_arb_in_ticks_by_sleeve_and_14d_go_live_gate_scaling(tmp_path: Path) -> None:
    assert ap.DEFAULT_BASE_WEIGHTS["stat_arb_paper"] == pytest.approx(0.22)
    assert ap.DEFAULT_BASE_WEIGHTS["micro_alpha_paper"] == pytest.approx(0.04)

    _seed_five_sleeves(tmp_path, deployed=True)
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "gross_notional_usd": 60_000.0,
            "positions": {"BTC": {"status": "open", "notional_usd": 60_000.0}},
        },
    )
    t0 = 1_794_000_000_000
    sa_rows = [
        {"tick_ms": t0 + i * 86_400_000, "equity_usd": 100_000.0 + i * 100.0}
        for i in range(14)
    ] + [{"tick_ms": t0 + 14 * 86_400_000, "equity_usd": 98_000.0}]  # 15 unique calendar days + ~3.2% trailing DD
    _write_ticks(tmp_path / "hl_stat_arb_paper" / "ticks.parquet", sa_rows)

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert sleeves["stat_arb_paper"]["days_tracked"] == 15
    assert len(sleeves["stat_arb_paper"]["daily_returns"]) == 14
    assert sleeves["stat_arb_paper"]["trailing_dd_pct"] > 3.0

    # Pre-14d (< 14 days tracked): conservative pre-gate caps (<= 8% stat_arb, <= 2% micro_alpha)
    pre_sleeves = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.9, "returns": [0.001] * 8},
        "cross_dex_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.9, "returns": [0.001] * 8},
        "hip3_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.9, "returns": [0.001] * 8},
        "stat_arb_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.9, "days_tracked": 5, "returns": [0.001] * 8},
        "micro_alpha_paper": {"active": True, "positions_count": 1, "deployed_frac": 0.9, "days_tracked": 5, "returns": [0.001] * 8},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    w_pre = ap.compute_autopilot_target_weights(pre_sleeves, cta_active=True)
    assert 0.0 < w_pre["stat_arb_paper"] <= 0.08 + 1e-6
    assert 0.0 < w_pre["micro_alpha_paper"] <= 0.02 + 1e-6

    # Post-14d with Go-Live Gate failing -> still capped at pre-gate
    post_sleeves = {
        k: ({**v, "days_tracked": 15} if k in ("stat_arb_paper", "micro_alpha_paper") else dict(v))
        for k, v in pre_sleeves.items()
    }
    w_blocked = ap.compute_autopilot_target_weights(
        post_sleeves, cta_active=True, go_live_gate={"ready_for_mainnet": False}
    )
    assert w_blocked["stat_arb_paper"] <= 0.08 + 1e-6
    assert w_blocked["micro_alpha_paper"] <= 0.02 + 1e-6

    # Post-14d confirmed -> scales into [12%, 18%] for stat_arb_paper and [3%, 5%] for micro_alpha_paper
    w_post = ap.compute_autopilot_target_weights(
        post_sleeves, cta_active=True, go_live_gate={"ready_for_mainnet": True}
    )
    assert 0.12 <= w_post["stat_arb_paper"] <= 0.18 + 1e-6
    assert 0.03 <= w_post["micro_alpha_paper"] <= 0.05 + 1e-6
    assert math.isclose(sum(w_post.values()), 1.0, abs_tol=1e-4)


def test_f2_post_ewma_hard_cap_enforcement_lookthrough_hlp_and_pre_gate(tmp_path: Path) -> None:
    # 1. Look-through HLP cap cannot be breached by post-EWMA blending when actual_weights has no hard_breach
    _seed_five_sleeves(tmp_path, deployed=True)
    ap_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(min_tick_spacing_min=0.0, target_weight_ewma_alpha=0.2, max_hlp_reserve_weight=0.10)
    t0 = 1_796_000_000_000
    ap.run_autopilot_tick(data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())

    st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    gross = sum(st["sleeve_allocations_usd"].values())
    st["sleeve_allocations_usd"]["spot_perp_paper"] = 0.02 * gross
    st["sleeve_allocations_usd"]["tier0_lending_reserve"] += 0.25 * gross
    st["target_weights"]["stat_arb_paper"] = 0.16  # stale higher pre-gate target
    _write_json(ap_dir / "state.json", st)

    sp = json.loads((tmp_path / "hl_spot_perp_paper" / "state.json").read_text(encoding="utf-8"))
    sp["hlp_reserve_usd"] = 40_000.0  # internal_hlp_share = 0.40
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp)

    r2 = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=_flat_closes()
    )
    st2 = r2["state"]
    assert st2["look_through_hlp_weight_pct"] <= 10.0
    assert st2["target_weights"]["spot_perp_paper"] <= 0.05 + 1e-6
    assert st2["target_weights"]["hlp_savings_reserve"] <= 0.08 + 1e-6
    assert st2["target_weights"]["stat_arb_paper"] <= 0.08 + 1e-6
    assert math.isclose(sum(st2["target_weights"].values()), 1.0, abs_tol=1e-4)

    # 2. Direct helper test: normalization uplift (exited sleeve -> b_tot < 1.0) & DD-stop/CTA caps
    clamped = ap._enforce_post_ewma_hard_caps(
        {
            "spot_perp_paper": 0.20,
            "stat_arb_paper": 0.14,
            "hip3_paper": 0.20,
            "crisis_cta": 0.08,
            "hlp_savings_reserve": 0.09,
            "tier0_lending_reserve": 0.29,
        },
        {
            "spot_perp_paper": {"internal_hlp_share": 0.40},
            "stat_arb_paper": {"days_tracked": 0},
            "hip3_paper": {"trailing_dd_pct": 5.0},
        },
        cfg=cfg,
        internal_hlp_share=0.40,
    )
    assert clamped["spot_perp_paper"] <= 0.05 + 1e-6
    assert clamped["stat_arb_paper"] <= 0.08 + 1e-6
    assert clamped["hip3_paper"] == 0.0
    assert clamped["crisis_cta"] <= 0.05 + 1e-6
    assert clamped["hlp_savings_reserve"] + clamped["spot_perp_paper"] * 0.40 <= 0.10 + 1e-6
    assert math.isclose(sum(clamped.values()), 1.0, abs_tol=1e-4)


def test_f19_is_14d_track_confirmed_disqualifiers_and_explicit_zero_days() -> None:
    cfg = ap.AutopilotConfig(enforce_readiness_caps=True)
    gate_ok = {"ready_for_mainnet": True}

    # Explicit days_tracked < 14 (including 0) must NOT pass even when ready_for_mainnet=True
    assert ap._is_14d_track_confirmed("stat_arb_paper", {"days_tracked": 0}, cfg=cfg, go_live_gate=gate_ok) is False
    assert ap._is_14d_track_confirmed("stat_arb_paper", {"confirmed_track_days": 0}, cfg=cfg, go_live_gate=gate_ok) is False
    assert ap._is_14d_track_confirmed("stat_arb_paper", {"days_tracked": 5}, cfg=cfg, go_live_gate=gate_ok) is False

    # Safety disqualifiers (Observation tier, DD stop) override go_live_gate & go_live_gate_passed
    assert (
        ap._is_14d_track_confirmed(
            "micro_alpha_paper",
            {"days_tracked": 20, "readiness_tier": "Observation", "go_live_gate_passed": True},
            cfg=cfg,
            go_live_gate=gate_ok,
        )
        is False
    )
    assert (
        ap._is_14d_track_confirmed(
            "stat_arb_paper",
            {"days_tracked": 20, "trailing_dd_pct": 5.0, "go_live_gate_passed": True},
            cfg=cfg,
            go_live_gate=gate_ok,
        )
        is False
    )

    # Missing explicit days with ready_for_mainnet=True OR explicit days >= 14 with no disqualifiers -> True
    assert ap._is_14d_track_confirmed("stat_arb_paper", {}, cfg=cfg, go_live_gate=gate_ok) is True
    assert ap._is_14d_track_confirmed("stat_arb_paper", {"days_tracked": 14}, cfg=cfg, go_live_gate=gate_ok) is True


def test_f1_shrunk_corr_duplicate_date_latest_nan_drops_stale_value() -> None:
    dates = [f"2026-11-{d + 1:02d}" for d in range(25)]
    vals = [0.01 * ((i % 3) + 1) for i in range(25)]
    s_a = pd.Series(vals + [float("nan")], index=dates + [dates[-1]])
    s_b = pd.Series(vals, index=dates)
    res = ar.compute_shrunk_correlation_matrix({"a": s_a, "b": s_b})
    assert res["global_overlap_days"] == 24
    assert res["overlap_matrix"][0][1] == 24


def test_tier5_unaligned_datetime_corr_zero_pandas4warning_and_np_bool_guard() -> None:
    import warnings

    idx1 = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
    idx2 = pd.date_range("2026-01-03", periods=10, freq="D", tz="UTC")
    s1 = pd.Series([0.01 * (i % 3) for i in range(10)], index=idx1)
    s2 = pd.Series([0.01 * ((i + 1) % 3) for i in range(10)], index=idx2)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = ar.compute_shrunk_correlation_matrix({"A": s1, "B": s2}, min_corr_days=5)
        assert res["global_overlap_days"] == 8
        assert not [w for w in wrec if "Pandas4Warning" in w.category.__name__ or "Sorting by default" in str(w.message)]
    assert ap._f(True, -1.0) == -1.0
    assert ap._f(np.bool_(True), -1.0) == -1.0


def test_r3_1_autopilot_corrupt_nested_cta_state_and_positions(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000
    closes = _flat_closes()

    for case in ("non_dict", "bad_str_val", "nan_zero_alloc"):
        root = tmp_path / case
        _seed_five_sleeves(root, deployed=True)
        ap_dir = root / "hl_autopilot"
        ap.run_autopilot_tick(data_root=root, state_dir=ap_dir, now_ms=t0, daily_closes=closes)
        st = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
        if case == "non_dict":
            st["cta_state"]["weights"] = "bad"
            st["cta_state"]["last_closes"] = "bad"
        elif case == "bad_str_val":
            st["cta_state"]["weights"] = {"BTC": "bad"}
        else:
            st["sleeve_allocations_usd"]["crisis_cta"] = 0.0
            st["cta_state"]["weights"] = {"BTC": float("nan")}
            st["cta_state"]["last_closes"] = {"BTC": 100.0}
        (ap_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")
        res = ap.run_autopilot_tick(data_root=root, state_dir=ap_dir, now_ms=t1, daily_closes=closes)
        assert math.isfinite(float(res["state"]["net_equity_usd"]))
        json.dumps(res["state"], allow_nan=False)

    # Case D: hl_spot_perp_paper/state.json with "positions": "bad" on tick 0 (collect_desk_sleeve_metrics + liquidity_ladder)
    root_d = tmp_path / "bad_sp_pos"
    _seed_five_sleeves(root_d, deployed=True)
    sp_p = root_d / "hl_spot_perp_paper" / "state.json"
    sp_st = json.loads(sp_p.read_text(encoding="utf-8"))
    sp_st["positions"] = "bad"
    _write_json(sp_p, sp_st)
    metrics_d = ap.collect_desk_sleeve_metrics(root_d)
    assert metrics_d["spot_perp_paper"]["positions_count"] == 0
    res_d = ap.run_autopilot_tick(data_root=root_d, state_dir=root_d / "hl_autopilot", now_ms=t0, daily_closes=closes)
    assert math.isfinite(float(res_d["state"]["net_equity_usd"]))
    json.dumps(res_d["state"], allow_nan=False)


def test_r4_micro_alpha_and_paper_tracker_corrupt_state_recovery(tmp_path: Path) -> None:
    from hl_quant import alpha_families as af
    from hl_quant import funding_arb as fa
    from hl_quant import hl_micro_alpha_paper as ma
    from hl_quant import paper_tracker as pt

    t0 = 1_796_000_000_000
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    _write_json(
        ma_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "last_tick_ms": "bad",
            "nav_guard_triggers": "bad",
            "nav_guard_pending_ret_pct": "bad",
            "positions": "bad",
            "settlement_positions": "bad",
        },
    )
    r_ma = ma.run_micro_alpha_paper_tick(state_dir=ma_dir, now_ms=t0, snapshot={"observed_at_ms": t0, "clusters": [], "funding_micro": []})
    assert r_ma["status"] == "ok"
    assert math.isfinite(float(r_ma["state"]["equity_usd"]))
    json.dumps(r_ma["state"], allow_nan=False)

    hour_ms = fa.HOUR_MS
    t_h = t0 - (t0 % hour_ms)
    rng = np.random.default_rng(23)
    hours = t_h + np.arange(200, dtype="int64") * hour_ms
    rows = []
    quotes: dict[str, pt.L2Quote] = {}
    for i, coin in enumerate(("BTC", "ETH", "SOL")):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, 200)))
        rate = np.full(200, 2e-4 if i == 0 else 0.0)
        rows.append(
            pd.DataFrame(
                {
                    "hour_ms": hours,
                    "coin": coin,
                    "hl_close": px,
                    "hl_ret": pd.Series(px).pct_change().to_numpy(),
                    "hl_notional_usd": np.full(200, 500_000.0),
                    "hl_fund_next": rate,
                    "hl_rate_h": rate,
                    "bybit_close": px,
                    "bybit_ret": pd.Series(px).pct_change().to_numpy(),
                    "bybit_notional_usd": np.full(200, 500_000.0),
                    "bybit_fund_next": np.zeros(200),
                    "bybit_rate_h": np.zeros(200),
                    "binance_close": px,
                    "binance_ret": pd.Series(px).pct_change().to_numpy(),
                    "binance_notional_usd": np.full(200, 500_000.0),
                    "binance_fund_next": np.zeros(200),
                    "binance_rate_h": np.zeros(200),
                    "okx_close": px,
                    "okx_ret": pd.Series(px).pct_change().to_numpy(),
                    "okx_notional_usd": np.full(200, 500_000.0),
                    "okx_fund_next": np.zeros(200),
                    "okx_rate_h": np.zeros(200),
                }
            )
        )
        quotes[coin] = pt.L2Quote(coin=coin, best_bid=float(px[-1]) * 0.999, best_ask=float(px[-1]) * 1.001, mid_px=float(px[-1]), spread_bps=20.0, top5_bid_usd=500_000.0, top5_ask_usd=500_000.0)
    mkt = af.build_wide_market(pd.concat(rows, ignore_index=True))
    pt_dir = tmp_path / "hl_metamodel"
    _write_json(
        pt_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "last_tick_hour_ms": "bad",
            "nav_guard_triggers": "bad",
            "nav_guard_pending_ret_pct": "bad",
            "positions": "bad",
        },
    )
    r_pt = pt.run_paper_tick(mkt, quotes, state_dir=pt_dir, starting_capital_usd=100_000.0)
    assert r_pt["status"] == "ok"
    assert math.isfinite(float(r_pt["equity_usd"]))
    json.dumps(json.loads((pt_dir / "state.json").read_text(encoding="utf-8")), allow_nan=False)


