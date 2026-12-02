"""Tier 3 Cross-Feature Pairwise E2E tests (24 tests covering F1–F20).

Strictly opaque-box: exercises only public ``src/hl_quant/`` APIs, Typer CLI runners via
``helpers.invoke_script_app``, and persisted JSON/Parquet state under temporary ``tmp_path`` roots.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as te
from hl_quant import hl_testnet_risk as tr
from tests.e2e_yield import helpers as h


def _build_correlated_and_orthogonal_returns(
    n_days: int = 25,
    *,
    seed: int = 19,
) -> tuple[list[float], list[float], list[float]]:
    """Build deterministic daily returns: two ~0.95 correlated sleeves and one orthogonal sleeve."""
    rng = np.random.default_rng(seed)
    f_common = rng.normal(0.0, 0.004, size=n_days)
    eps_1 = rng.normal(0.0, 0.0012, size=n_days)
    eps_2 = rng.normal(0.0, 0.0012, size=n_days)
    orth = rng.normal(0.0, 0.0042, size=n_days)

    def _norm_vol(arr: np.ndarray, target_sd: float = 0.004, target_mean: float = 0.0008) -> list[float]:
        centered = arr - float(np.mean(arr))
        sd = float(np.std(centered, ddof=1)) or 1.0
        scaled = centered * (target_sd / sd) + target_mean
        return [round(float(x), 6) for x in scaled]

    r_sp = _norm_vol(f_common + eps_1)
    r_xd = _norm_vol(f_common + eps_2)
    # Orthogonalize third series against f_common so sample correlation stays near 0
    orth_c = orth - (np.dot(orth - np.mean(orth), f_common - np.mean(f_common)) / max(np.var(f_common) * (n_days - 1), 1e-12)) * (f_common - np.mean(f_common))
    r_h3 = _norm_vol(orth_c)
    return r_sp, r_xd, r_h3


def _build_tkan_model(seed: int = 11) -> tuple[tkan.TemporalKANSplineForecaster, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_mat = rng.normal(0.0, 1.0, size=(80, 12))
    y_vec = 0.85 * x_mat[:, 0] - 0.45 * x_mat[:, 1] + 0.25 * np.sin(x_mat[:, 2]) + rng.normal(0.0, 0.15, size=80)
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fc.fit(x_mat, y_vec)
    return fc, x_mat, y_vec


# ===========================================================================
# Group A: Autopilot Shrinkage, Rebalance Controls, Reserves & 14d Gate
# ===========================================================================


def test_pair_f1_f2_shrinkage_regimes_interact_with_ewma_and_deadband(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#1 (F1 x F2): N=5 zero-correlation -> N=25 sample correlation with EWMA 0.2 dampening & deadband hold."""
    r_sp, r_xd, r_h3 = _build_correlated_and_orthogonal_returns(n_days=25, seed=19)

    shrunk_5 = ar.compute_shrunk_correlation_matrix(
        {"spot_perp_paper": r_sp[:5], "cross_dex_paper": r_xd[:5], "hip3_paper": r_h3[:5]}
    )
    assert shrunk_5["global_overlap_days"] == 5
    assert shrunk_5["global_lambda"] == pytest.approx(1.0)
    assert shrunk_5["corr_matrix"][0][1] == pytest.approx(0.0)

    shrunk_25 = ar.compute_shrunk_correlation_matrix(
        {"spot_perp_paper": r_sp, "cross_dex_paper": r_xd, "hip3_paper": r_h3}
    )
    assert shrunk_25["global_overlap_days"] == 25
    assert shrunk_25["global_lambda"] == pytest.approx(0.0)
    assert shrunk_25["corr_matrix"][0][1] > 0.75
    assert abs(shrunk_25["corr_matrix"][0][2]) < 0.35

    t0 = e2e_base_now_ms
    for name in ("spot_perp_paper", "cross_dex_paper", "hip3_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=80_000.0,
            positions={"ETH": {"notional": 30_000.0}},
            free_cash_usd=20_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=[0.0008] * 5,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )

    ewma_cfg = ap.AutopilotConfig(
        min_tick_spacing_min=0.0,
        target_weight_ewma_alpha=0.2,
        rebalance_deadband_pct=3.0,
        rebalance_l1_deadband_pct=8.0,
        min_risk_parity_days=0.0,
        min_history_ticks_for_opt=5,
        cta_max_leverage=0.0,
    )
    res1 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ewma_cfg,
        now_ms=t0,
        daily_closes=e2e_daily_closes,
    )
    w1_hip3 = float(res1["state"]["target_weights"]["hip3_paper"])
    assert res1["state"]["rebalances_count"] == 0

    # Extend sleeve histories to 25 correlated vs orthogonal daily returns before tick 2
    t1 = t0 + 4 * 3_600_000
    for name, rets in (("spot_perp_paper", r_sp), ("cross_dex_paper", r_xd), ("hip3_paper", r_h3)):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=80_000.0,
            positions={"ETH": {"notional": 30_000.0}},
            free_cash_usd=20_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=rets,
            base_ts_ms=t1,
            tick_dt_hours=24.0,
        )

    # Compare raw target (alpha=1.0) in a separate copy vs EWMA-smoothed target (alpha=0.2)
    raw_dir = e2e_data_root / "_raw_probe"
    raw_dir.mkdir(parents=True, exist_ok=True)
    h.write_state_json(raw_dir / "state.json", h.read_state_json(e2e_data_root / "hl_autopilot" / "state.json"))
    raw_cfg = ap.AutopilotConfig(
        min_tick_spacing_min=0.0,
        target_weight_ewma_alpha=1.0,
        rebalance_deadband_pct=3.0,
        rebalance_l1_deadband_pct=8.0,
        min_risk_parity_days=0.0,
        min_history_ticks_for_opt=5,
        cta_max_leverage=0.0,
    )
    res_raw = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        state_dir=raw_dir,
        cfg=raw_cfg,
        now_ms=t1,
        daily_closes=e2e_daily_closes,
    )
    w_raw_hip3 = float(res_raw["state"]["target_weights"]["hip3_paper"])

    res2 = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ewma_cfg,
        now_ms=t1,
        daily_closes=e2e_daily_closes,
    )
    w2_hip3 = float(res2["state"]["target_weights"]["hip3_paper"])
    assert w_raw_hip3 > w1_hip3
    assert w2_hip3 > w1_hip3
    assert abs(w2_hip3 - w1_hip3) < abs(w_raw_hip3 - w1_hip3)
    # Verify deadband suppresses rebalance when max/L1 drift stay under threshold
    if res2["state"]["risk_telemetry"]["pre_rebalance_max_drift_pct"] < 3.0 and res2["state"]["risk_telemetry"]["pre_rebalance_l1_drift_pct"] < 8.0:
        assert res2["state"]["rebalances_count"] == 0
        assert res2["state"]["risk_telemetry"]["rebalanced_this_tick"] is False


def test_pair_f1_f2_intermediate_shrinkage_cooldown_and_hard_limit_bypass(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#2 (F1 x F2): N=12 intermediate shrinkage (lambda=0.6), 72h cooldown block, and hard_limit_breach bypass."""
    r_sp, r_xd, r_h3 = _build_correlated_and_orthogonal_returns(n_days=25, seed=23)
    res_12 = ar.compute_shrunk_correlation_matrix(
        {"spot_perp_paper": r_sp[:12], "cross_dex_paper": r_xd[:12], "hip3_paper": r_h3[:12]}
    )
    assert res_12["global_overlap_days"] == 12
    assert res_12["global_lambda"] == pytest.approx(1.0 - 12.0 / 30.0, abs=1e-6)
    sample_12 = np.corrcoef(r_sp[:12], r_xd[:12])[0, 1]
    assert res_12["corr_matrix"][0][1] == pytest.approx((1.0 - 0.6) * sample_12, abs=1e-3)

    t0 = e2e_base_now_ms
    for name, rets in (
        ("spot_perp_paper", r_sp[:12]),
        ("cross_dex_paper", r_xd[:12]),
        ("hip3_paper", r_h3[:12]),
        ("cex_dex_paper", [0.0007] * 12),
        ("boros_paper", [0.0005] * 12),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=50_000.0,
            positions={"ETH": {"notional": 20_000.0}},
            free_cash_usd=15_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=rets,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )

    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=72.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        rebalance_deadband_pct=3.0,
        rebalance_l1_deadband_pct=8.0,
        cta_max_leverage=0.0,
    )
    ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0, daily_closes=e2e_daily_closes)

    # Inject a 4.5% drift on spot_perp_paper vs hip3_paper at +73h (after initial cooldown) to trigger rebalance #1
    ap_state_path = e2e_data_root / "hl_autopilot" / "state.json"
    st = h.read_state_json(ap_state_path)
    gross = float(st["gross_equity_usd"])
    st["sleeve_allocations_usd"]["spot_perp_paper"] = float(st["sleeve_allocations_usd"]["spot_perp_paper"]) + 0.045 * gross
    st["sleeve_allocations_usd"]["hip3_paper"] = max(0.0, float(st["sleeve_allocations_usd"]["hip3_paper"]) - 0.045 * gross)
    h.write_state_json(ap_state_path, st)

    t1 = t0 + 73 * 3_600_000
    r1 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t1, daily_closes=e2e_daily_closes)
    assert r1["state"]["rebalances_count"] == 1
    assert r1["state"]["risk_telemetry"]["rebalanced_this_tick"] is True

    # At +24h inside 72h cooldown, inject another 4.5% drift -> blocked by cooldown
    st2 = h.read_state_json(ap_state_path)
    gross2 = float(st2["gross_equity_usd"])
    st2["sleeve_allocations_usd"]["spot_perp_paper"] = float(st2["sleeve_allocations_usd"]["spot_perp_paper"]) + 0.045 * gross2
    st2["sleeve_allocations_usd"]["hip3_paper"] = max(0.0, float(st2["sleeve_allocations_usd"]["hip3_paper"]) - 0.045 * gross2)
    h.write_state_json(ap_state_path, st2)

    t2 = t1 + 24 * 3_600_000
    r2 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t2, daily_closes=e2e_daily_closes)
    assert r2["state"]["rebalances_count"] == 1
    assert r2["state"]["risk_telemetry"]["rebalanced_this_tick"] is False

    # At +28h inside cooldown, inject hard_limit_breach (CTA 8% > 5% cap + 0.5% tolerance) -> bypasses cooldown
    st3 = h.read_state_json(ap_state_path)
    gross3 = float(st3["gross_equity_usd"])
    st3["sleeve_allocations_usd"]["crisis_cta"] = 0.08 * gross3
    st3["sleeve_allocations_usd"]["spot_perp_paper"] = max(0.0, float(st3["sleeve_allocations_usd"]["spot_perp_paper"]) - 0.08 * gross3)
    h.write_state_json(ap_state_path, st3)

    t3 = t1 + 28 * 3_600_000
    r3 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t3, daily_closes=e2e_daily_closes)
    assert r3["state"]["rebalances_count"] == 2
    assert r3["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r3["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"


def test_pair_f3_f4_hlp_reserve_lookthrough_and_idle_treasury_sweep(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#3 (F3 x F4): HLP reserve 8-10%, look-through cap <= 10%, Tier-0 10-35%, zero double-counting."""
    t0 = e2e_base_now_ms
    # spot_perp_paper with 15% internal HLP reserve + 10% free cash (75% deployed)
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=50_000.0,
        positions={"ETH": {"notional": 37_500.0}},
        free_cash_usd=5_000.0,
        hlp_reserve_usd=7_500.0,
        tick_returns=[0.0008] * 15,
        base_ts_ms=t0,
        tick_dt_hours=24.0,
    )
    for name in ("cross_dex_paper", "cex_dex_paper", "hip3_paper", "stat_arb_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=50_000.0,
            positions={"ETH": {"notional": 45_000.0}},
            free_cash_usd=5_000.0,
            tick_returns=[0.0007] * 15,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_hlp_reserve_weight=0.10,
        target_hlp_reserve_weight=0.09,
        enable_idle_sleeve_hlp_sweep=False,
        enable_idle_sleeve_lending_sweep=False,
        min_tick_spacing_min=0.0,
    )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    w = ap.compute_autopilot_target_weights(sleeves, cfg=cfg)
    assert 0.08 - 1e-4 <= w["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert 0.10 - 1e-4 <= w["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert abs(sum(w.values()) - 1.0) < 1e-4

    # Also verify idle-cash auto-sweep caps total reserves safely without double-counting equity
    sweep_cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_hlp_reserve_weight=0.10,
        target_hlp_reserve_weight=0.09,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
        min_tick_spacing_min=0.0,
        rebalance_cost_bps=0.0,
        cta_turnover_cost_bps=0.0,
        mgmt_fee_annual_pct=0.0,
    )
    res = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=sweep_cfg, now_ms=t0, daily_closes=e2e_daily_closes)
    st = res["state"]
    assert st["look_through_hlp_weight_pct"] <= 10.0 + 1e-3
    assert 0.08 - 1e-4 <= st["target_weights"]["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert st["gross_equity_usd"] == pytest.approx(sweep_cfg.starting_capital_usd, abs=1.0)


def test_pair_f3_f4_f19_zero_pos_treasury_and_14d_go_live_gate_cli(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4 (F3 x F4 x F19): 0-pos centralized Treasury + 14-day Go-Live Gate scaling + Autopilot CLI."""
    now_wall_ms = int(time.time() * 1000)
    anchor_ms = (now_wall_ms // 3_600_000) * 3_600_000 - 45 * 60_000

    for zero_name in ("cross_dex_paper", "hip3_paper"):
        sp_path = h.seed_sleeve_state(
            e2e_data_root,
            zero_name,
            equity_usd=50_000.0,
            positions={},
            free_cash_usd=50_000.0,
            tick_returns=[0.0004] * 15,
            base_ts_ms=anchor_ms,
            tick_dt_hours=24.0,
        )
        raw_st = h.read_state_json(sp_path)
        sweep = ap.compute_treasury_auto_sweep(50_000.0, 0.0, 0, lending_apr_pct=5.5)
        assert sweep.in_centralized_treasury is True
        assert sweep.swept_treasury_usd == pytest.approx(50_000.0)
        ap.apply_treasury_auto_sweep_to_state(raw_st, sweep)
        h.write_state_json(sp_path, raw_st)

    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={"ETH": {"notional": 60_000.0}},
        free_cash_usd=10_000.0,
        hlp_reserve_usd=0.0,
        tick_returns=[0.0008] * 15,
        base_ts_ms=anchor_ms,
        tick_dt_hours=24.0,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=50_000.0,
        positions={"ETH/BTC": {"notional": 25_000.0}},
        free_cash_usd=15_000.0,
        tick_returns=[0.0009] * 15,
        base_ts_ms=anchor_ms,
        tick_dt_hours=24.0,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "micro_alpha_paper",
        equity_usd=25_000.0,
        positions={"SOL": {"notional": 10_000.0}},
        free_cash_usd=10_000.0,
        tick_returns=[0.0010] * 15,
        base_ts_ms=anchor_ms,
        tick_dt_hours=24.0,
    )

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves["cross_dex_paper"]["in_centralized_treasury"] is True
    assert sleeves["hip3_paper"]["in_centralized_treasury"] is True

    cfg = ap.AutopilotConfig(
        enable_go_live_gate_scaling=True,
        go_live_gate_min_days=14,
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
    )
    w_pre = ap.compute_autopilot_target_weights(sleeves, cfg=cfg, go_live_gate={"ready_for_mainnet": False})
    assert w_pre["stat_arb_paper"] <= 0.08 + 1e-6
    assert w_pre["micro_alpha_paper"] <= 0.02 + 1e-6

    w_post = ap.compute_autopilot_target_weights(sleeves, cfg=cfg, go_live_gate={"ready_for_mainnet": True})
    assert 0.12 <= w_post["stat_arb_paper"] <= 0.18 + 1e-6
    assert 0.03 <= w_post["micro_alpha_paper"] <= 0.05 + 1e-6
    assert 0.08 - 1e-4 <= w_post["hlp_savings_reserve"] <= 0.10 + 1e-4

    daily = h.make_daily_closes()
    orig_client_cls = httpx.Client

    def _build_offline_client(*_args: Any, **_kwargs: Any) -> httpx.Client:
        day_ms = 86_400_000
        today_open = (now_wall_ms // day_ms) * day_ms
        n_days = max((len(v) for v in daily.values()), default=65)
        start_open = today_open - n_days * day_ms
        mids_map = {c: str(vals[-1]) for c, vals in daily.items() if vals}
        universe = [{"name": c, "szDecimals": 2, "maxLeverage": 25} for c in daily]
        ctxs = [
            {
                "markPx": str(vals[-1]),
                "midPx": str(vals[-1]),
                "oraclePx": str(vals[-1]),
                "funding": "0.000015",
                "premium": "0.0001",
                "openInterest": "25000000",
                "dayNtlVlm": "50000000",
            }
            for vals in daily.values()
        ]

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            req_type = body.get("type")
            if req_type == "candleSnapshot":
                req = body.get("req") or {}
                coin = str(req.get("coin") or "BTC")
                vals = daily.get(coin, [100.0] * 65)
                bars = []
                offset = n_days - len(vals)
                for idx, px in enumerate(vals):
                    t0 = start_open + (offset + idx) * day_ms
                    bars.append({"t": t0, "T": t0 + day_ms - 1, "c": str(px)})
                return httpx.Response(200, json=bars)
            if req_type == "allMids":
                return httpx.Response(200, json=mids_map)
            if req_type == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": universe}, ctxs])
            if req_type == "vaultDetails":
                return httpx.Response(
                    200,
                    json={
                        "name": "HLP",
                        "apr": 0.12,
                        "portfolio": [["allTime", {"accountValueHistory": [[now_wall_ms, "100000000"]]}]],
                        "relationship": {"data": {"childAddresses": []}},
                    },
                )
            return httpx.Response(200, json={})

        return orig_client_cls(transport=httpx.MockTransport(_handler), timeout=5.0)

    monkeypatch.setattr(httpx, "Client", _build_offline_client)
    cli_res = h.invoke_script_app(
        "run_hl_autopilot_tick",
        ["--data-root", str(e2e_data_root)],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_ap",
    )
    assert cli_res.exit_code == 0, cli_res.output
    ap_dir = e2e_data_root / "hl_autopilot"
    assert (ap_dir / "state.json").is_file()
    assert (ap_dir / "report.md").is_file()
    ap_st = h.read_state_json(ap_dir / "state.json")
    assert "cross_dex_paper" in ap_st["treasury_pool"]["sleeve_in_centralized_treasury"]
    assert "hip3_paper" in ap_st["treasury_pool"]["sleeve_in_centralized_treasury"]


def test_pair_f2_f19_ewma_post_cap_clamps_pre_gate_and_dd_stop(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#5 (F2 x F19): Post-EWMA hard caps immediately clamp pre-gate stat_arb & micro_alpha weights."""
    t0 = e2e_base_now_ms
    for name in ("spot_perp_paper", "cross_dex_paper", "hip3_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=70_000.0,
            positions={"ETH": {"notional": 40_000.0}},
            free_cash_usd=10_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=[0.0008] * 16,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )
    # Only 3 calendar days (< 14 days required by Go-Live Gate)
    for young_name in ("stat_arb_paper", "micro_alpha_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            young_name,
            equity_usd=30_000.0,
            positions={"BTC": {"notional": 10_000.0}},
            free_cash_usd=10_000.0,
            tick_returns=[0.0009] * 2,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )

    h.seed_autopilot_history(
        e2e_data_root,
        n_ticks=10,
        start_ts_ms=t0 - 10 * 86_400_000,
        target_weights={
            "tier0_lending_reserve": 0.25,
            "hlp_savings_reserve": 0.09,
            "spot_perp_paper": 0.25,
            "cross_dex_paper": 0.11,
            "hip3_paper": 0.095,
            "stat_arb_paper": 0.16,
            "micro_alpha_paper": 0.045,
        },
    )
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.2,
        min_tick_spacing_min=0.0,
        enable_go_live_gate_scaling=True,
        go_live_gate_min_days=14,
    )
    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        daily_closes=e2e_daily_closes,
    )
    tw = res["state"]["target_weights"]
    assert tw["stat_arb_paper"] <= 0.08 + 1e-6
    assert tw["micro_alpha_paper"] <= 0.02 + 1e-6
    assert sum(tw.values()) == pytest.approx(1.0, abs=1e-4)


# ===========================================================================
# Group B: Carry Gates, ALO Maker, Treasury Auto-Sweep, Boros & HIP-3
# ===========================================================================


def test_pair_f4_f9_cross_dex_apr_breakeven_gate_and_zero_pos_treasury_pullback(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    """#6 (F4 x F9): Cross-DEX weak APR stays 0-pos in Treasury; strong APR pulls capital back."""
    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        entry_apr_pct=22.0,
        max_breakeven_hours=24.0,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        min_persistence_ticks=1,
        enable_extended=False,
        idle_cash_lending_apr_pct=5.5,
    )
    xd_dir = e2e_sleeve_dirs["hl_cross_dex_paper"]

    # Tick 1: weak 10% spread (< 22%) -> 0 positions, idle capital in centralized Treasury
    r1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=14.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=4.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert r1["state"]["positions"] == {}
    assert r1["state"]["in_centralized_treasury"] is True
    assert r1["state"]["swept_treasury_usd"] > 0.0
    sleeves_1 = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves_1["cross_dex_paper"]["in_centralized_treasury"] is True

    # Tick 2 (+4h): actionable 40% spread (45% HL vs 5% Lighter) -> pulls back and opens ETH
    r2 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r2["state"]["positions"]
    pos = r2["state"]["positions"]["ETH"]
    assert pos["entry_spread_apr_pct"] >= 22.0
    assert pos["entry_breakeven_hours"] <= 24.0
    sleeves_2 = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves_2["cross_dex_paper"]["positions_count"] == 1
    assert sleeves_2["cross_dex_paper"]["deployed_frac"] > 0.0


def test_pair_f4_f9_cex_dex_maker_vs_taker_breakeven_and_treasury_sweep(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
    tmp_path: Path,
) -> None:
    """#7 (F4 x F9): CEX-DEX entry APR gate, maker < taker cost, and autopilot sleeve aggregation."""
    maker_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        entry_apr_pct=22.0,
        max_payback_hours=24.0,
        max_payback_hours_maker=24.0,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        min_persistence_ticks=1,
        default_expected_half_life_hours=72.0,
        idle_cash_lending_apr_pct=5.5,
    )
    taker_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        entry_apr_pct=22.0,
        max_payback_hours=60.0,
        max_payback_hours_taker=60.0,
        use_maker_fees=False,
        use_hl_maker_fee=False,
        use_ewma_entry_gate=False,
        min_persistence_ticks=1,
        default_expected_half_life_hours=120.0,
        idle_cash_lending_apr_pct=5.5,
    )
    cd_dir = e2e_sleeve_dirs["hl_cex_dex_paper"]
    taker_dir = tmp_path / "cex_dex_taker"

    # Tick 1: 16% spread (< 22% threshold) -> rejected
    r1 = cdp.run_cex_dex_paper_tick(
        state_dir=cd_dir,
        cfg=maker_cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=20.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert r1["state"]["positions"] == {}

    # Tick 2 (+4h): 140% spread (payback <= 24h in maker & hl/be >= 2.5) -> opens in both maker and taker
    t2 = e2e_base_now_ms + 4 * 3_600_000
    hl_strong = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=144.0)}
    cex_strong = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}}

    r_maker = cdp.run_cex_dex_paper_tick(
        state_dir=cd_dir,
        cfg=maker_cfg,
        now_ms=t2,
        hl_quotes=hl_strong,
        cex_quotes_by_venue=cex_strong,
        book_fetcher=e2e_book_fetcher,
    )
    r_taker = cdp.run_cex_dex_paper_tick(
        state_dir=taker_dir,
        cfg=taker_cfg,
        now_ms=t2,
        hl_quotes=hl_strong,
        cex_quotes_by_venue=cex_strong,
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r_maker["state"]["positions"]
    assert "ETH" in r_taker["state"]["positions"]
    assert r_maker["state"]["cum_costs_usd"] < r_taker["state"]["cum_costs_usd"]
    assert r_maker["state"]["swept_treasury_usd"] > 0.0

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves["cex_dex_paper"]["active"] is True
    assert sleeves["cex_dex_paper"]["positions_count"] == 1


def test_pair_f7_f8_f11_carry_half_life_gate_alo_pricing_and_exit_hysteresis(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
    tmp_path: Path,
) -> None:
    """#8 (F7 x F8 x F11): Passive ALO leg pricing, half-life/breakeven gate, mild-dip hold & hard-flip exit."""
    quote = mm.compute_passive_execution_quote(
        "ETH",
        "short",
        l2_book=e2e_book_fetcher("ETH"),
        notional_usd=5_000.0,
    )
    assert quote.tif == "Alo"
    assert quote.post_only_safe is True
    assert quote.effective_cost_bps < 4.5
    assert quote.limit_px > quote.best_bid

    assert h.has_config_fields(xdp.CrossDexPaperConfig, "min_half_life_to_breakeven_ratio", "default_expected_half_life_hours")
    short_hl_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_hl_maker_fee=True,
        min_half_life_to_breakeven_ratio=2.5,
        default_expected_half_life_hours=4.0,
    )
    r_short_hl = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "short_hl_xd",
        cfg=short_hl_cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=35.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert r_short_hl["state"]["positions"] == {}

    cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        min_persistence_ticks=1,
        enable_extended=False,
        use_hl_maker_fee=True,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-40.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
        min_half_life_to_breakeven_ratio=2.5,
        default_expected_half_life_hours=72.0,
    )
    xd_dir = e2e_sleeve_dirs["hl_cross_dex_paper"]

    # Tick 1: Open at +40% spread
    r1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r1["state"]["positions"]

    # Tick 2 (+4h): mild negative spread (-4%) -> held under asymmetric hysteresis
    r2 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 4 * 3_600_000,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-3.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=1.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" in r2["state"]["positions"]

    # Tick 3 (+8h): deep hard flip (-55%) -> closes
    r3 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 8 * 3_600_000,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-45.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=10.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert "ETH" not in r3["state"]["positions"]
    assert r3["state"]["closed_pairs_count"] == 1


def test_pair_f7_f11_f20_tkan_passive_alo_cost_reduces_carry_breakeven_and_protects_exit(
    tmp_path: Path,
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    """#9 (F7 x F11 x F20): T-KAN tilted passive ALO leg quotes + maker vs taker CEX-DEX carry lifecycle."""
    fc, x_mat, _ = _build_tkan_model(seed=11)
    q_short = mm.compute_passive_execution_quote(
        "ETH",
        "short",
        l2_book=e2e_book_fetcher("ETH"),
        tkan_forecaster=fc,
        tkan_feature_row=x_mat[-1],
        notional_usd=8_000.0,
    )
    q_long = mm.compute_passive_execution_quote(
        "ETH",
        "long",
        l2_book=e2e_book_fetcher("ETH"),
        tkan_forecaster=fc,
        tkan_feature_row=x_mat[-1],
        notional_usd=8_000.0,
    )
    for q in (q_short, q_long):
        assert q.tif == "Alo"
        assert q.post_only_safe is True
        assert math.isfinite(q.expected_net_edge_bps)
        assert q.effective_cost_bps < 4.5
    assert q_long.limit_px < q_long.best_ask
    assert q_short.limit_px > q_short.best_bid

    maker_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        max_payback_hours_maker=24.0,
        default_expected_half_life_hours=72.0,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-45.0,
        emergency_flip_apr_pct=-45.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )
    taker_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        min_persistence_ticks=1,
        use_maker_fees=False,
        use_hl_maker_fee=False,
        max_payback_hours=60.0,
        max_payback_hours_taker=60.0,
        default_expected_half_life_hours=120.0,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-45.0,
        emergency_flip_apr_pct=-45.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )

    maker_dir = tmp_path / "cd_maker"
    taker_dir = tmp_path / "cd_taker"

    def _step(hl_apr: float, bin_apr: float, ts: int) -> tuple[dict[str, Any], dict[str, Any]]:
        hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=hl_apr)}
        cx_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=bin_apr)}}
        rm = cdp.run_cex_dex_paper_tick(state_dir=maker_dir, cfg=maker_cfg, now_ms=ts, hl_quotes=hl_q, cex_quotes_by_venue=cx_q, book_fetcher=e2e_book_fetcher)
        rt = cdp.run_cex_dex_paper_tick(state_dir=taker_dir, cfg=taker_cfg, now_ms=ts, hl_quotes=hl_q, cex_quotes_by_venue=cx_q, book_fetcher=e2e_book_fetcher)
        return rm, rt

    rm1, rt1 = _step(144.0, 4.0, e2e_base_now_ms)
    assert "ETH" in rm1["state"]["positions"]
    assert "ETH" in rt1["state"]["positions"]
    assert rm1["state"]["cum_costs_usd"] < rt1["state"]["cum_costs_usd"]

    rm2, rt2 = _step(-1.0, 4.0, e2e_base_now_ms + 4 * 3_600_000)
    assert "ETH" in rm2["state"]["positions"]
    assert "ETH" in rt2["state"]["positions"]

    rm3, rt3 = _step(-46.0, 4.0, e2e_base_now_ms + 8 * 3_600_000)
    assert "ETH" not in rm3["state"]["positions"]
    assert "ETH" not in rt3["state"]["positions"]


def test_pair_f5_f7_boros_ttm_spread_gate_and_hold_to_expiry_hysteresis(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """#10 (F5 x F7): Boros TTM/spread qualification + inverted-edge hold-to-maturity + maturity settlement."""
    cfg = h.build_config_if_supported(
        bp.BorosPaperConfig,
        max_slots=4,
        min_days_to_maturity=7.0,
        exit_days_to_maturity=1.0,
        exit_edge_apr_pct=-2.0,
        exit_confirm_ticks=1,
        min_spread_apr_pct=4.0,
        max_breakeven_ttm_ratio=0.25,
        hold_to_maturity=True,
    )
    b_dir = e2e_sleeve_dirs["hl_boros_paper"]

    # 90d TTM hurdle = 3.52%:
    # - m_tight (101): 3.8% >= 3.52% hurdle and breakeven 18.25d <= 0.25*90d=22.5d, rejected ONLY by min_spread_apr_pct=4.0
    m_tight = h.make_boros_market(
        101,
        days_to_maturity=90.0,
        best_bid_apr_pct=11.8,
        best_ask_apr_pct=12.3,
        floating_apr_pct=8.0,
        is_actionable=True,
    )
    # - m_short (102): 4d < min_days_to_maturity=7.0
    m_short = h.make_boros_market(
        102,
        days_to_maturity=4.0,
        best_bid_apr_pct=25.0,
        best_ask_apr_pct=25.5,
        floating_apr_pct=8.0,
        is_actionable=True,
    )
    # - m_long_be (104): 5.0% >= 4.0% & hurdle, but breakeven_days = (0.19/5.0)*365 = 13.87d > 0.25*28d = 7.0d
    m_long_be = h.make_boros_market(
        104,
        days_to_maturity=28.0,
        best_bid_apr_pct=13.0,
        best_ask_apr_pct=13.5,
        floating_apr_pct=8.0,
        is_actionable=True,
    )
    # - m_good (103): 16.0% >= 4.0% & hurdle, breakeven_days = 4.33d <= 7.0d -> qualifies
    m_good = h.make_boros_market(
        103,
        days_to_maturity=28.0,
        best_bid_apr_pct=24.0,
        best_ask_apr_pct=24.5,
        floating_apr_pct=8.0,
        is_actionable=True,
    )

    r1 = bp.run_boros_paper_tick(
        state_dir=b_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        snapshot=h.make_boros_snapshot([m_tight, m_short, m_long_be, m_good], observed_at_ms=e2e_base_now_ms),
    )
    assert list(r1["state"]["positions"].keys()) == ["103"]

    # Tick 2 (+12h): floating moves to 30.0% (-6.0% edge < -2.0% exit_edge_apr_pct) -> STILL HELD when hold_to_maturity=True
    t2 = e2e_base_now_ms + 12 * 3_600_000
    m_good_dip = h.make_boros_market(
        103,
        days_to_maturity=27.5,
        best_bid_apr_pct=24.0,
        best_ask_apr_pct=24.5,
        floating_apr_pct=30.0,
        is_actionable=False,
    )
    r2 = bp.run_boros_paper_tick(
        state_dir=b_dir,
        cfg=cfg,
        now_ms=t2,
        snapshot=h.make_boros_snapshot([m_good_dip], observed_at_ms=t2),
    )
    assert "103" in r2["state"]["positions"]
    assert r2["state"]["closed_trades_count"] == 0

    # Tick 3 (+24h): TTM reaches 0.0d (expiry) -> settles/closes (maturity_settlement)
    t3 = e2e_base_now_ms + 24 * 3_600_000
    m_good_mat = h.make_boros_market(
        103,
        days_to_maturity=0.0,
        best_bid_apr_pct=24.0,
        best_ask_apr_pct=24.5,
        floating_apr_pct=25.5,
        is_actionable=False,
    )
    r3 = bp.run_boros_paper_tick(
        state_dir=b_dir,
        cfg=cfg,
        now_ms=t3,
        snapshot=h.make_boros_snapshot([m_good_mat], observed_at_ms=t3),
    )
    assert r3["state"]["positions"] == {}
    assert r3["state"]["closed_trades_count"] >= 1


def test_pair_f5_f3_f4_boros_locked_capital_into_autopilot_reserves(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#11 (F5 x F3 x F4): Boros YU collateral utilization feeds cleanly into Autopilot reserve & equity accounting."""
    t0 = e2e_base_now_ms
    b_dir = e2e_sleeve_dirs["hl_boros_paper"]
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                103,
                days_to_maturity=28.0,
                best_bid_apr_pct=24.0,
                best_ask_apr_pct=24.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=t0,
    )
    b_cfg = bp.BorosPaperConfig(starting_capital_usd=25_000.0, slot_notional_usd=5_000.0, collateral_margin_ratio=0.25)
    bp.run_boros_paper_tick(state_dir=b_dir, cfg=b_cfg, now_ms=t0, snapshot=snap)

    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={"ETH": {"notional": 80_000.0}},
        free_cash_usd=20_000.0,
        hlp_reserve_usd=0.0,
        tick_returns=[0.0007] * 12,
        base_ts_ms=t0,
        tick_dt_hours=24.0,
    )
    h3_path = h.seed_sleeve_state(
        e2e_data_root,
        "hip3_paper",
        equity_usd=50_000.0,
        positions={},
        free_cash_usd=50_000.0,
        tick_returns=[0.0005] * 12,
        base_ts_ms=t0,
        tick_dt_hours=24.0,
    )
    h3_st = h.read_state_json(h3_path)
    ap.apply_treasury_auto_sweep_to_state(h3_st, ap.compute_treasury_auto_sweep(50_000.0, 0.0, 0))
    h.write_state_json(h3_path, h3_st)

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves["boros_paper"]["active"] is True
    assert sleeves["boros_paper"]["positions_count"] == 1
    assert 0.0 < sleeves["boros_paper"]["deployed_frac"] < 0.25

    ap_cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_idle_sleeve_hlp_sweep=False,
        enable_idle_sleeve_lending_sweep=False,
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
        rebalance_cost_bps=0.0,
        cta_turnover_cost_bps=0.0,
        mgmt_fee_annual_pct=0.0,
    )
    res = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=ap_cfg, now_ms=t0, daily_closes=e2e_daily_closes)
    tw = res["state"]["target_weights"]
    assert 0.08 - 1e-4 <= tw["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert tw["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert res["state"]["gross_equity_usd"] == pytest.approx(ap_cfg.starting_capital_usd, abs=25.0)


def test_pair_f6_f7_f20_hip3_oracle_div_block_exemptions_and_growth_mode_mm(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """#12 (F6 x F7 x F20): HIP-3 >5 bps oracle div blocks NVDA, allows MU (and exempt SKHX when F6 lands), 0.30 bps Growth Mode."""
    # 15:15 UTC = 10:15 ET (valid US equity RTH on :15 UTC)
    rth_now_ms = e2e_base_now_ms - 7 * 3_600_000

    q_gm = mm.compute_passive_execution_quote(
        "xyz:SKHX",
        "short",
        best_bid=119.95,
        best_ask=120.05,
        growth_mode=True,
        notional_usd=5_000.0,
    )
    assert q_gm.maker_fee_bps == pytest.approx(mm.HIP3_GROWTH_MAKER_FEE_BPS)
    assert q_gm.tif == "Alo"

    nvda_s, nvda_l = h.make_hip3_market_pair("NVDA", oracle_div_bps=8.0, short_apr_pct=60.0, long_apr_pct=5.0, growth_mode=True)
    skhx_s, skhx_l = h.make_hip3_market_pair("SKHX", oracle_div_bps=8.0, short_apr_pct=55.0, long_apr_pct=5.0, growth_mode=True)
    mu_s, mu_l = h.make_hip3_market_pair("MU", oracle_div_bps=1.0, short_apr_pct=50.0, long_apr_pct=5.0, growth_mode=True)

    bf = h.make_book_fetcher(
        {
            "xyz:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "io:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "xyz:SKHX": h.make_l2_book(120.0, spread_bps=2.0),
            "io:SKHX": h.make_l2_book(120.0, spread_bps=2.0),
            "xyz:MU": h.make_l2_book(120.0, spread_bps=2.0),
            "io:MU": h.make_l2_book(120.0, spread_bps=2.0),
        }
    )

    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        min_clean_streak=1,
        max_median_oracle_div_bps=5.0,
        require_growth_mode=True,
        use_taker_fees=False,
        block_off_hours_entries=False,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-40.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )
    h3_dir = e2e_sleeve_dirs["hl_hip3_paper"]

    r1 = h3p.run_hip3_paper_tick(
        state_dir=h3_dir,
        cfg=cfg,
        now_ms=rth_now_ms,
        markets=[nvda_s, nvda_l, skhx_s, skhx_l, mu_s, mu_l],
        book_fetcher=bf,
    )
    pos1 = r1["state"]["positions"]
    assert "NVDA" not in pos1
    assert "MU" in pos1
    assert pos1["MU"]["both_growth_mode"] is True
    assert pos1["MU"]["entry_fee_bps"] <= 1.0
    assert h.has_config_fields(h3p.Hip3PaperConfig, "oracle_div_allowlist")
    assert "SKHX" in pos1

    # Tick 2 (+4h): mild negative -4% APR -> MU stays open under exit hysteresis
    mu_s_dip, mu_l_dip = h.make_hip3_market_pair("MU", oracle_div_bps=1.0, short_apr_pct=-3.0, long_apr_pct=1.0, growth_mode=True)
    skhx_s_dip, skhx_l_dip = h.make_hip3_market_pair("SKHX", oracle_div_bps=1.0, short_apr_pct=-3.0, long_apr_pct=1.0, growth_mode=True)
    r2 = h3p.run_hip3_paper_tick(
        state_dir=h3_dir,
        cfg=cfg,
        now_ms=rth_now_ms + 4 * 3_600_000,
        markets=[mu_s_dip, mu_l_dip, skhx_s_dip, skhx_l_dip],
        book_fetcher=bf,
    )
    assert "MU" in r2["state"]["positions"]

    # Tick 3 (+8h): deep -50% hard flip -> closes
    mu_s_flip, mu_l_flip = h.make_hip3_market_pair("MU", oracle_div_bps=1.0, short_apr_pct=-45.0, long_apr_pct=5.0, growth_mode=True)
    skhx_s_flip, skhx_l_flip = h.make_hip3_market_pair("SKHX", oracle_div_bps=1.0, short_apr_pct=-45.0, long_apr_pct=5.0, growth_mode=True)
    r3 = h3p.run_hip3_paper_tick(
        state_dir=h3_dir,
        cfg=cfg,
        now_ms=rth_now_ms + 8 * 3_600_000,
        markets=[mu_s_flip, mu_l_flip, skhx_s_flip, skhx_l_flip],
        book_fetcher=bf,
    )
    assert "MU" not in r3["state"]["positions"]


def test_pair_f6_f20_hip3_growth_mode_retargeting_and_as_quoting(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """#13 (F6 x F20): A-S MM v3 Growth Mode retargeting aligns with HIP-3 require_growth_mode=True."""
    rt = mm.ASParams.retargeted_hip3_growth()
    assert rt.effective_maker_fee_bps() == pytest.approx(0.30)
    assert rt.exclude_compressed_majors is True

    btc_book = h.make_as_l2_snapshot("BTC", mid_px=80_000.0, spread_bps=1.5)
    btc_spec = h.make_asset_spec("BTC", sz_decimals=4, max_leverage=25, growth_mode=False)
    dec_btc = mm.compute_as_quotes(btc_book, btc_spec, inventory_sz=0.0, sigma_tau_bps=8.0, params=rt)
    assert dec_btc.halt_reason is not None and "compressed_major_excluded" in dec_btc.halt_reason

    nvda_book = h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=7.0)
    nvda_spec = h.make_asset_spec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True)
    dec_nvda = mm.compute_as_quotes(nvda_book, nvda_spec, inventory_sz=0.0, sigma_tau_bps=10.0, params=rt)
    assert dec_nvda.halt_reason is None
    assert dec_nvda.bid_px is not None and dec_nvda.ask_px is not None

    targets = mm.discover_mm_target_coins(None)
    for major in ("BTC", "ETH", "SOL", "HYPE"):
        assert major not in targets

    rth_now_ms = e2e_base_now_ms - 7 * 3_600_000
    nvda_std_s, nvda_std_l = h.make_hip3_market_pair("NVDA", oracle_div_bps=1.0, short_apr_pct=55.0, growth_mode=False)
    mu_gm_s, mu_gm_l = h.make_hip3_market_pair("MU", oracle_div_bps=1.0, short_apr_pct=55.0, growth_mode=True)
    bf = h.make_book_fetcher(
        {
            "xyz:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "io:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "xyz:MU": h.make_l2_book(120.0, spread_bps=2.0),
            "io:MU": h.make_l2_book(120.0, spread_bps=2.0),
        }
    )
    cfg = h3p.Hip3PaperConfig(min_clean_streak=1, require_growth_mode=True, block_off_hours_entries=False, use_taker_fees=False)
    res = h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=cfg,
        now_ms=rth_now_ms,
        markets=[nvda_std_s, nvda_std_l, mu_gm_s, mu_gm_l],
        book_fetcher=bf,
    )
    assert "NVDA" not in res["state"]["positions"]
    assert "MU" in res["state"]["positions"]
    assert res["state"]["positions"]["MU"]["both_growth_mode"] is True


# ===========================================================================
# Group C: Spot+Perp Economics, Timing, Leverage, Collateral & Reverse Carry
# ===========================================================================


def test_pair_f10_f14_spot_perp_pre_settlement_ewma_and_capital_hurdle(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
    tmp_path: Path,
) -> None:
    """#14 (F10 x F14): Settlement window + capital-adjusted ROE hurdle act as joint entry filters."""
    ts_05 = e2e_base_now_ms - 10 * 60_000  # :05 UTC
    ts_15 = e2e_base_now_ms  # :15 UTC
    ts_50 = e2e_base_now_ms + 35 * 60_000  # :50 UTC (10 min before :00)

    assert spa.is_good_settlement_entry_window(ts_05) is False
    assert spa.is_good_settlement_entry_window(ts_15) is True

    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=True,
        require_hlp_hurdle=True,
        tier0_lending_apr_pct=5.79,
        min_roe_excess_over_reserve_apr_pct=1.0,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        default_hlp_apr_pct=4.0,
    )
    strong_mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=35.0)]
    weak_mkts = [h.make_spot_perp_market("ETH", funding_apr_pct=8.0)]

    # Run A (:05 UTC, strong 35% APR) -> blocked by settlement window
    r_a = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "run_a",
        cfg=cfg,
        now_ms=ts_05,
        markets=strong_mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(4.0, 100_000_000.0),
    )
    assert r_a["state"]["positions"] == {}

    # Run B (:15 UTC, weak 8% APR -> ROE 8/(1+1/3.5)=6.22% < 5.79+1.0) -> blocked by capital hurdle
    r_b = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "run_b",
        cfg=cfg,
        now_ms=ts_15,
        markets=weak_mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(4.0, 100_000_000.0),
    )
    assert r_b["state"]["positions"] == {}

    # Run C (:15 UTC, strong 35% APR) -> passes both
    r_c = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=ts_15,
        markets=strong_mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(4.0, 100_000_000.0),
    )
    assert "ETH" in r_c["state"]["positions"]

    assert h.has_config_fields(spa.SpotPerpPaperConfig, "enforce_pre_settlement_ewma_filter", "pre_settlement_block_minutes")
    r_d = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "run_d",
        cfg=cfg,
        now_ms=ts_50,
        markets=strong_mkts,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(4.0, 100_000_000.0),
    )
    assert r_d["state"]["positions"] == {}


def test_pair_f14_f15_f16_leverage_35x_yield_collateral_and_hurdle_boost(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """#15 (F14 x F15 x F16): 3.5x large-cap tier leverage, liquidation buffer, and kHYPE/UETH yield collateral."""
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        max_perp_leverage=4.0,
        min_liq_distance_pct=40.0,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=3.0,
        require_hlp_hurdle=True,
        tier0_lending_apr_pct=5.79,
    )
    assert spa.resolve_tier_perp_leverage("Crypto - Large Cap", cfg, max_leverage=25) == pytest.approx(3.5)

    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
        }
    )
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    mkts_1 = [
        h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.0, perp_mark_px=20.01, perp_oracle_px=20.0, funding_apr_pct=32.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=2500.0, perp_mark_px=2501.0, perp_oracle_px=2500.0, funding_apr_pct=32.0),
    ]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=mkts_1,
        book_fetcher=bf,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert "HYPE" in r1["state"]["positions"]
    assert "ETH" in r1["state"]["positions"]
    for coin in ("HYPE", "ETH"):
        pos = r1["state"]["positions"][coin]
        assert 3.3 <= pos["effective_perp_leverage"] <= 4.0
        assert pos["perp_liq_distance_pct"] >= 15.0

    # Tick 2 (+24h) with mild price move so collateral yield accrues and liq buffer holds
    mkts_2 = [
        h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.4, perp_mark_px=20.41, perp_oracle_px=20.4, funding_apr_pct=32.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=2550.0, perp_mark_px=2551.0, perp_oracle_px=2550.0, funding_apr_pct=32.0),
    ]
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * 3_600_000,
        markets=mkts_2,
        book_fetcher=h.make_book_fetcher(
            {
                "ETH": h.make_l2_book(2550.0, spread_bps=2.0),
                "@151": h.make_l2_book(2550.0, spread_bps=2.0),
                "HYPE": h.make_l2_book(20.4, spread_bps=2.0),
                "@107": h.make_l2_book(20.4, spread_bps=2.0),
            }
        ),
        hlp_summary=(8.0, 100_000_000.0),
    )
    hype_pos = r2["state"]["positions"]["HYPE"]
    assert hype_pos["collateral_apr_pct"] > 0.0
    assert hype_pos["cum_collateral_yield_usd"] > 0.0
    assert h.has_config_fields(spa.SpotPerpPaperConfig, "default_ueth_collateral_apr_pct")
    assert r2["state"]["positions"]["ETH"]["collateral_apr_pct"] > 0.0
    assert r2["state"]["positions"]["ETH"]["cum_collateral_yield_usd"] > 0.0
    assert r2["state"]["positions"]["ETH"]["perp_liq_distance_pct"] >= 15.0


def test_pair_f15_f17_reverse_carry_at_high_leverage_and_regime_flip(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    """#16 (F15 x F17): Forward -> Reverse Carry regime flip at 3.5x flips executor weight sign - to +."""
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        hard_flip_apr_pct=-15.0,
        emergency_flip_apr_pct=-30.0,
        hard_flip_confirm_ticks=1,
    )
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    sp_state_path = sp_dir / "state.json"

    r1 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=32.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r1["state"]["positions"]["ETH"]["direction"] == "forward"
    assert r1["state"]["positions"]["ETH"]["effective_perp_leverage"] >= 3.3
    w_fwd = te.spot_perp_state_to_target_weights(sp_state_path)
    assert w_fwd["ETH"] < 0.0

    # Tick 2 & Tick 3: sustained negative funding closes forward and opens reverse carry
    spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    r3 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 48 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r3["state"]["positions"]["ETH"]["direction"] == "reverse"
    assert r3["state"]["positions"]["ETH"]["borrow_apr_pct"] > 0.0
    assert r3["state"]["positions"]["ETH"]["effective_perp_leverage"] >= 3.3
    w_rev = te.spot_perp_state_to_target_weights(sp_state_path)
    assert w_rev["ETH"] > 0.0


def test_pair_f4_f16_f17_spot_perp_auto_sweep_reverse_carry_and_autopilot(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#17 (F4 x F16 x F17): Simultaneous forward kHYPE + reverse ETH in Spot+Perp with idle sweep & Autopilot."""
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        starting_capital_usd=100_000.0,
        slot_equity_usd=10_000.0,
        enable_idle_hlp_sweep=True,
        enable_yield_bearing_collateral=True,
        enable_reverse_carry=True,
        min_clean_streak=1,
        enforce_settlement_window=False,
        default_lst_collateral_apr_pct=3.0,
        default_spot_borrow_apr_pct=5.0,
    )
    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
        }
    )
    mkts = [
        h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.0, perp_mark_px=20.01, perp_oracle_px=20.0, funding_apr_pct=32.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=2500.0, perp_mark_px=2501.0, perp_oracle_px=2500.0, funding_apr_pct=-35.0),
    ]
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    spa.run_spot_perp_paper_tick(state_dir=sp_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 100_000_000.0))
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * 3_600_000,
        markets=mkts,
        book_fetcher=bf,
        hlp_summary=(8.0, 100_000_000.0),
    )
    st2 = r2["state"]
    assert st2["positions"]["HYPE"]["direction"] == "forward"
    assert st2["positions"]["HYPE"]["cum_collateral_yield_usd"] > 0.0
    assert st2["positions"]["ETH"]["direction"] == "reverse"
    assert st2["hlp_reserve_usd"] > 0.0 or st2.get("swept_treasury_usd", 0.0) > 0.0

    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert sleeves["spot_perp_paper"]["active"] is True
    assert sleeves["spot_perp_paper"]["positions_count"] == 2

    ap_res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ap.AutopilotConfig(
            starting_capital_usd=250_000.0,
            target_hlp_reserve_weight=0.09,
            max_hlp_reserve_weight=0.10,
            rebalance_cost_bps=0.0,
            cta_turnover_cost_bps=0.0,
            mgmt_fee_annual_pct=0.0,
        ),
        now_ms=e2e_base_now_ms + 24 * 3_600_000,
        daily_closes=e2e_daily_closes,
    )
    assert ap_res["state"]["gross_equity_usd"] == pytest.approx(250_000.0, abs=1.0)


# ===========================================================================
# Group D: Stat-Arb, Testnet Executor, HyperEVM Chain 999 & Security
# ===========================================================================


def test_pair_f12_f13_stat_arb_alo_vol_sizing_to_testnet_executor_and_sl(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_dry_run_adapter: te.DryRunAdapter,
) -> None:
    """#18 (F12 x F13): Stat-Arb ALO/beta-neutral weights route to Testnet ALO and trigger -1.5% NAV per-coin SL."""
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=7)
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        stop_z=3.1,
        exit_z=0.15,
        use_beta_neutral_sizing=True,
        use_alo_maker=True,
        enable_vol_scaled_sizing=True,
    )
    sa_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    w = te.resolve_executor_target_weights(
        None,
        None,
        signal_source="stat_arb",
        stat_arb_state_json=sa_dir / "state.json",
    )
    assert set(w.keys()) == {"ETH", "BTC"}
    assert w["ETH"] * w["BTC"] < 0.0
    assert abs(sum(w.values())) < 0.05

    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": c_a[-1], "BTC": c_b[-1]}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    limits = te.RiskLimits(
        max_coin_unrealized_loss_pct_equity=1.5,
        min_entry_day_vol_usd=1_000_000.0,
        min_entry_top5_depth_usd=1_000.0,
    )
    ctxs = {
        "ETH": tr.AssetCtx(mark_px=c_a[-1], oracle_px=c_a[-1], funding_apr_pct=0.0, day_ntl_vlm_usd=100_000_000.0, open_interest_usd=50_000_000.0),
        "BTC": tr.AssetCtx(mark_px=c_b[-1], oracle_px=c_b[-1], funding_apr_pct=0.0, day_ntl_vlm_usd=200_000_000.0, open_interest_usd=100_000_000.0),
    }

    res1 = te.execute_rebalance_cycle(
        h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms),
        w,
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=limits,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
        asset_ctxs=ctxs,
    )
    assert res1["placed_count"] >= 2
    assert all(o["tif"] == "Alo" for o in res1["orders"])

    # Simulate -2.0% NAV unrealized loss on open ETH position -> -1.5% NAV per-coin SL triggers reduce_only unwind
    losing_acct = h.make_account_snapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_500.0,
        positions_sz={"ETH": 1.0, "BTC": -0.04},
        position_unrealized_pnl_usd={"ETH": -200.0, "BTC": 5.0},
        observed_at_ms=e2e_base_now_ms + 60_000,
    )
    bbo_sl = h.make_testnet_bbo({"ETH": c_a[-1], "BTC": c_b[-1]}, observed_ms=e2e_base_now_ms + 60_000)
    res_sl = te.execute_rebalance_cycle(
        losing_acct,
        w,
        meta,
        bbo_sl,
        e2e_dry_run_adapter,
        limits=limits,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms + 60_000,
        book_depth_usd=depths,
        asset_ctxs=ctxs,
    )
    assert "ETH" in res_sl["coin_stop_loss_triggered"]
    eth_orders = [o for o in res_sl["orders"] if o["coin"] == "ETH"]
    assert eth_orders and all(o["reduce_only"] is True for o in eth_orders)
    h.assert_testnet_hard_pinned()


def test_pair_f12_f13_stop_z_and_stationarity_propagate_to_executor_flatten_and_cb(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_dry_run_adapter: te.DryRunAdapter,
) -> None:
    """#19 (F12 x F13): Stat-Arb stop_z propagates to Testnet orphan flatten, then circuit breaker halts new entries."""
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    sa_cfg = h.build_config_if_supported(sa.StatArbPaperConfig, stop_z=3.1, exit_z=0.15, max_tick_nav_jump_pct=15.0)
    sa_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r1["state"]["positions"]

    # Tick 2 (+1h cadence): shock_z=3.8 > stop_z=3.1 -> closes ETH/BTC
    s_a, s_b = h.make_cointegrated_candles(n_bars=90, shock_z=3.8, seed=7)
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": s_a, "BTC": s_b},
        live_marks={"ETH": s_a[-1], "BTC": s_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r2["state"]["positions"] == {}
    w2 = te.stat_arb_state_to_target_weights(sa_dir / "state.json")
    assert w2 == {}

    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": s_a[-1], "BTC": s_b[-1]}, observed_ms=e2e_base_now_ms + 3_600_000)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    acct_open = h.make_account_snapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 0.8, "BTC": -0.025},
        observed_at_ms=e2e_base_now_ms + 3_600_000,
    )
    res_flat = te.execute_rebalance_cycle(
        acct_open,
        w2,
        meta,
        bbo,
        e2e_dry_run_adapter,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms + 3_600_000,
        book_depth_usd=depths,
    )
    assert res_flat["placed_count"] >= 2
    assert res_flat["orders"] and all(o["reduce_only"] is True for o in res_flat["orders"])

    # Trigger global circuit breaker -> blocks new entries while permitting reduce-only closes
    h.write_state_json(e2e_data_root / "hl_testnet_risk" / "latest.json", {"drawdown_pct": 12.0, "kill_switch_drawdown_pct": 10.0})
    cb.evaluate_global_circuit_breaker(e2e_data_root, now_ms=e2e_base_now_ms + 3_660_000)
    bbo_cb = h.make_testnet_bbo({"ETH": s_a[-1], "BTC": s_b[-1]}, observed_ms=e2e_base_now_ms + 3_660_000)
    res_halted = te.execute_rebalance_cycle(
        h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms + 3_660_000),
        {"ETH": 0.15, "BTC": -0.15},
        meta,
        bbo_cb,
        e2e_dry_run_adapter,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms + 3_660_000,
        book_depth_usd=depths,
    )
    assert any(v.startswith("global_circuit_breaker:") for v in res_halted["violations"])
    h.assert_circuit_breaker_latches(e2e_data_root, now_ms=e2e_base_now_ms)


def test_pair_f4_f12_stat_arb_zero_pos_treasury_and_tp_pullback_cycle(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """#20 (F4 x F12): Stat-Arb 0-pos Treasury -> signal pullback -> mean-reversion TP return to Treasury."""
    sa_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        exit_z=0.15,
        stop_z=3.1,
        enable_treasury_auto_sweep=True,
        min_tp_cost_mult=0.0,
    )

    # Tick 1: flat z=0.25 -> 0 positions, swept to centralized Treasury
    c_flat_a, c_flat_b = h.make_cointegrated_candles(n_bars=90, shock_z=0.25, seed=13)
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_flat_a, "BTC": c_flat_b},
        live_marks={"ETH": c_flat_a[-1], "BTC": c_flat_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r1["state"]["positions"] == {}
    assert r1["state"]["in_centralized_treasury"] is True
    assert r1["state"]["swept_treasury_usd"] > 0.0
    m1 = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert m1["stat_arb_paper"]["in_centralized_treasury"] is True

    # Tick 2 (+1h): shock_z=2.4 -> ETH/BTC opens, capital pulls back
    c_open_a, c_open_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.4, seed=13)
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_open_a, "BTC": c_open_b},
        live_marks={"ETH": c_open_a[-1], "BTC": c_open_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r2["state"]["positions"]
    assert r2["state"]["in_centralized_treasury"] is False
    m2 = ap.collect_desk_sleeve_metrics(e2e_data_root)
    assert m2["stat_arb_paper"]["deployed_frac"] > 0.0

    # Tick 3 (+2h): mean-reverted shock_z=0.05 -> closes and returns capital to Treasury
    c_tp_a, c_tp_b = h.make_cointegrated_candles(n_bars=90, shock_z=0.05, seed=13)
    r3 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms + 2 * 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_tp_a, "BTC": c_tp_b},
        live_marks={"ETH": c_tp_a[-1], "BTC": c_tp_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r3["state"]["positions"] == {}
    assert r3["state"]["closed_pairs_count"] == 1
    assert r3["state"]["in_centralized_treasury"] is True

    ap_res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ap.AutopilotConfig(enable_idle_sleeve_lending_sweep=True, sweep_all_idle_cash=True, max_idle_reserve_weight=0.80),
        now_ms=e2e_base_now_ms + 2 * 3_600_000,
        daily_closes=e2e_daily_closes,
    )
    assert "stat_arb_paper" in ap_res["state"]["treasury_pool"]["sleeve_in_centralized_treasury"]


def test_pair_f13_f15_f17_spot_perp_state_to_testnet_executor_cli_and_whitelist(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_dry_run_adapter: te.DryRunAdapter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#21 (F13 x F15 x F17): Spot+Perp forward/reverse 3.5x -> Testnet ALO + liquidity whitelist + CLI dry-run."""
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        enable_reverse_carry=True,
        min_spot_vol_usd=100_000.0,
        min_perp_vol_usd=100_000.0,
    )
    bf = h.make_book_fetcher(
        {
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "THIN": h.make_l2_book(5.0, spread_bps=2.0),
            "@THIN": h.make_l2_book(5.0, spread_bps=2.0),
        }
    )
    mkts = [
        h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.0, perp_mark_px=20.01, perp_oracle_px=20.0, funding_apr_pct=35.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=2500.0, perp_mark_px=2501.0, perp_oracle_px=2500.0, funding_apr_pct=-35.0),
        h.make_spot_perp_market("THIN", spot_token="UTHIN", spot_pair="@THIN", spot_mid_px=5.0, perp_mark_px=5.001, perp_oracle_px=5.0, funding_apr_pct=45.0, spot_day_vol_usd=250_000.0, perp_day_vol_usd=1_500_000.0),
    ]
    spa.run_spot_perp_paper_tick(state_dir=sp_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts, book_fetcher=bf, hlp_summary=(8.0, 100_000_000.0))

    raw_w = te.resolve_executor_target_weights(None, None, signal_source="spot_perp", spot_perp_state_json=sp_dir / "state.json")
    assert raw_w["HYPE"] < 0.0
    assert raw_w["ETH"] > 0.0

    meta = {
        "HYPE": h.make_asset_spec("HYPE", sz_decimals=2),
        "ETH": h.make_asset_spec("ETH", sz_decimals=3),
        "THIN": h.make_asset_spec("THIN", sz_decimals=1),
    }
    bbo = h.make_testnet_bbo({"HYPE": 20.0, "ETH": 2500.0, "THIN": 5.0}, observed_ms=e2e_base_now_ms)
    depths = {"HYPE": (50_000.0, 50_000.0), "ETH": (50_000.0, 50_000.0), "THIN": (100.0, 100.0)}
    ctxs = {
        "HYPE": tr.AssetCtx(mark_px=20.0, oracle_px=20.0, funding_apr_pct=35.0, day_ntl_vlm_usd=40_000_000.0, open_interest_usd=25_000_000.0),
        "ETH": tr.AssetCtx(mark_px=2500.0, oracle_px=2500.0, funding_apr_pct=-35.0, day_ntl_vlm_usd=120_000_000.0, open_interest_usd=60_000_000.0),
        "THIN": tr.AssetCtx(mark_px=5.0, oracle_px=5.0, funding_apr_pct=45.0, day_ntl_vlm_usd=1_500_000.0, open_interest_usd=2_000_000.0),
    }
    res_exec = te.execute_rebalance_cycle(
        h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms),
        {"HYPE": raw_w["HYPE"], "ETH": raw_w["ETH"], "THIN": -0.05},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(min_entry_day_vol_usd=10_000_000.0, min_entry_top5_depth_usd=5_000.0),
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
        asset_ctxs=ctxs,
    )
    assert "THIN" in res_exec["thin_book_blocked_coins"] or "THIN" in res_exec["toxic_asset_blocked_coins"]
    placed_coins = {o["coin"] for o in res_exec["orders"]}
    assert "THIN" not in placed_coins
    assert placed_coins & {"HYPE", "ETH"}
    assert all(o["tif"] == "Alo" for o in res_exec["orders"])

    # CLI dry-run test with offline MockTransport for Testnet meta, l2Book, metaAndAssetCtxs
    now_ms_cli = int(time.time() * 1000)

    def _tn_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        rt = body.get("type")
        if rt == "meta":
            return httpx.Response(200, json={"universe": [
                {"name": "ETH", "szDecimals": 3, "maxLeverage": 25},
                {"name": "HYPE", "szDecimals": 2, "maxLeverage": 25},
            ]})
        if rt == "l2Book":
            coin = str(body.get("coin") or "ETH")
            mid = 2500.0 if coin == "ETH" else 20.0
            return httpx.Response(200, json={
                "coin": coin,
                "time": now_ms_cli,
                "levels": [
                    [{"px": str(round(mid * 0.9998, 4)), "sz": "100", "n": 2}],
                    [{"px": str(round(mid * 1.0002, 4)), "sz": "100", "n": 2}],
                ],
            })
        if rt == "metaAndAssetCtxs":
            return httpx.Response(200, json=[
                {"universe": [{"name": "ETH", "szDecimals": 3, "maxLeverage": 25}, {"name": "HYPE", "szDecimals": 2, "maxLeverage": 25}]},
                [
                    {"markPx": "2500.0", "oraclePx": "2500.0", "funding": "0.00001", "premium": "0.0", "openInterest": "60000000", "dayNtlVlm": "120000000"},
                    {"markPx": "20.0", "oraclePx": "20.0", "funding": "0.00001", "premium": "0.0", "openInterest": "25000000", "dayNtlVlm": "40000000"},
                ],
            ])
        return httpx.Response(200, json={})

    orig_client_cls = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_client_cls(transport=httpx.MockTransport(_tn_handler), timeout=5.0))
    cli_res = h.invoke_script_app(
        "run_hl_testnet_executor",
        [
            "--signal-source", "spot_perp",
            "--spot-perp-state-json", str(sp_dir / "state.json"),
            "--allow-coins", "BTC,ETH,SOL,HYPE",
            "--min-entry-day-vol-usd", "10000000",
            "--min-entry-oi-usd", "10000000",
            "--hwm-state", str(tmp_path / "hwm.json"),
            "--mm-audit-log", str(tmp_path / "mm_audit.jsonl"),
            "--onchain-events-json", str(tmp_path / "onchain.json"),
        ],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_exec",
    )
    assert cli_res.exit_code == 0, cli_res.output
    payload = json.loads(cli_res.output)
    assert payload["testnet_url"] == te.TESTNET_API_URL
    assert payload["mode"] == "testnet_dry_run"


def test_pair_f18_f13_hyperevm_fast_rpc_racing_and_testnet_security_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#22 (F18 x F13): HyperEVM fast RPC beats dead/slow candidates with zero secrets & Testnet hard-pinned."""
    candidates = (
        "https://dead-rpc.local/evm",
        "https://slow-rpc.local/evm",
        "https://fast-rpc.local/evm",
    )
    monkeypatch.setenv("HL_HYPEREVM_RPC_URLS", ",".join(candidates))
    client = h.make_hyperevm_rpc_client(
        failing_urls={"https://dead-rpc.local/evm"},
        rpc_latencies_ms={"https://slow-rpc.local/evm": 80.0, "https://fast-rpc.local/evm": 2.0},
    )
    try:
        winner_url, lat_ms = evm.resolve_hyperevm_rpc_url(client, primary_url="https://dead-rpc.local/evm")
        assert winner_url == "https://fast-rpc.local/evm"
        assert lat_ms < 50.0

        snap = evm.run_hyperevm_defi_scan(
            client=client,
            rpc_url=winner_url,
            info_url="https://mock-core.local/info",
            candidate_urls=candidates,
        )
        assert snap.chain.chain_id == 999
        assert len(snap.evm_arb) > 0
        h.assert_no_secrets_in_text(json.dumps(snap.to_dict()))
        h.assert_no_secrets_in_text(evm.format_hyperevm_defi_markdown(snap))
        h.assert_testnet_hard_pinned()
    finally:
        client.close()


def test_pair_f18_f3_f4_hyperevm_yield_and_autopilot_reserves_integration(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_hyperevm_client: httpx.Client,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    """#23 (F18 x F3 x F4): HyperEVM DeFi snapshot feeds Autopilot reserves & Yield Stack without secret leakage."""
    snap = evm.run_hyperevm_defi_scan(
        client=e2e_hyperevm_client,
        rpc_url="https://mock-rpc.local/evm",
        info_url="https://mock-core.local/info",
    )
    h.write_state_json(e2e_sleeve_dirs["hl_hyperevm_defi"] / "snapshot.json", snap.to_dict())

    for name, has_pos in (("spot_perp_paper", True), ("cross_dex_paper", True), ("hip3_paper", False)):
        p = h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=60_000.0,
            positions={"ETH": {"notional": 40_000.0}} if has_pos else {},
            free_cash_usd=10_000.0 if has_pos else 60_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=[0.0007] * 14,
            base_ts_ms=e2e_base_now_ms,
            tick_dt_hours=24.0,
        )
        if not has_pos:
            st = h.read_state_json(p)
            ap.apply_treasury_auto_sweep_to_state(st, ap.compute_treasury_auto_sweep(60_000.0, 0.0, 0))
            h.write_state_json(p, st)

    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ap.AutopilotConfig(
            max_yield_stack_weight=0.15,
            enable_idle_sleeve_hlp_sweep=False,
            enable_idle_sleeve_lending_sweep=False,
            target_hlp_reserve_weight=0.09,
            max_hlp_reserve_weight=0.10,
        ),
        now_ms=e2e_base_now_ms,
        daily_closes=e2e_daily_closes,
    )
    tw = res["state"]["target_weights"]
    assert 0.08 - 1e-4 <= tw["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert tw["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert sum(tw.values()) == pytest.approx(1.0, abs=1e-4)
    h.assert_no_secrets_in_text((e2e_data_root / "hl_autopilot" / "state.json").read_text(encoding="utf-8"))
    h.assert_no_secrets_in_text(json.dumps(snap.to_dict()))


# ===========================================================================
# Group E: A-S MM v3 + T-KAN + Passive Execution Layer + STP Isolation
# ===========================================================================


def test_pair_f20_f12_f13_as_tkan_passive_alo_and_stp_foreign_coins_isolation(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_dry_run_adapter: te.DryRunAdapter,
) -> None:
    """#24 (F20 x F12 x F13): T-KAN MM excludes BTC, quotes PENDLE, generates passive ALO Stat-Arb legs, STP + foreign_coins isolate MM."""
    fc, x_mat, _ = _build_tkan_model(seed=17)
    h.write_state_json(e2e_sleeve_dirs["hl_mm_calibration"] / "tkan_models.json", {"PENDLE": fc.to_dict()})

    mm_res = mm.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("BTC", "PENDLE"),
        snapshots={
            "BTC": h.make_l2_book(80_000.0, spread_bps=1.5),
            "PENDLE": h.make_l2_book(5.0, spread_bps=8.0),
        },
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=e2e_base_now_ms,
    )
    assert mm_res["summaries"]["BTC"]["halt_reason"] is not None
    assert "compressed_major_excluded" in mm_res["summaries"]["BTC"]["halt_reason"]
    assert mm_res["summaries"]["PENDLE"]["halt_reason"] is None
    assert "tkan_tilt_bps" in mm_res["summaries"]["PENDLE"]

    q_eth = mm.compute_passive_execution_quote(
        "ETH",
        "buy",
        l2_book=h.make_l2_book(2500.0, spread_bps=4.0),
        tkan_forecaster=fc,
        tkan_feature_row=x_mat[-1],
        notional_usd=2_000.0,
    )
    q_btc = mm.compute_passive_execution_quote(
        "BTC",
        "sell",
        l2_book=h.make_l2_book(80_000.0, spread_bps=4.0),
        tkan_forecaster=fc,
        tkan_feature_row=x_mat[-1],
        notional_usd=2_000.0,
    )
    assert q_eth.tif == "Alo" and q_eth.post_only_safe is True and q_eth.limit_px < q_eth.best_ask
    assert q_btc.tif == "Alo" and q_btc.post_only_safe is True and q_btc.limit_px > q_btc.best_bid

    reg = te.SubAccountRegistry(
        {
            "stat_arb": "0x1111111111111111111111111111111111111111",
            "mm_as": "0x2222222222222222222222222222222222222222",
        }
    )
    meta = {
        "ETH": h.make_asset_spec("ETH", sz_decimals=3),
        "BTC": h.make_asset_spec("BTC", sz_decimals=4),
        "PENDLE": h.make_asset_spec("PENDLE", sz_decimals=0),
    }
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0, "PENDLE": 5.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC", "PENDLE"], depth_usd=50_000.0)
    acct = h.make_account_snapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_500.0,
        positions_sz={"PENDLE": 100.0},
        observed_at_ms=e2e_base_now_ms,
    )
    res = te.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo,
        e2e_dry_run_adapter,
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
        foreign_coins={"PENDLE"},
        sleeve_id="stat_arb",
        subaccount_address=reg.address_for("stat_arb"),
        sibling_open_orders_by_subaccount={
            reg.address_for("mm_as"): [{"coin": "ETH", "side": "A", "limitPx": 2490.0}],
        },
    )
    assert "PENDLE" in res["foreign_coins"]
    assert "PENDLE" not in res["orphan_positions"]
    assert len(res["stp_conflicts"]) >= 1
    assert res["orders"] == []
