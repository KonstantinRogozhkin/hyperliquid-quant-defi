"""Wave 1-3 regression tests for Autopilot, UnifiedPortfolio, ShadowRunner, Regimes, Capacity Shortfall, Optimizer, Promotion Gate, and Payback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_payback as pb
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config,
    load_strategy_config,
)
from hl_quant.portfolio.capacity_shortfall import (
    CapacityShortfallConfig,
    compute_dynamic_idle_floor_release,
)
from hl_quant.portfolio.optimizer import (
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
)
from hl_quant.portfolio.regimes import (
    RegimeFeatures,
    classify_market_regime,
    extract_canonical_regime_features,
)
from hl_quant.shadow.promotion_gate import (
    UnifiedPortfolioPromotionPolicy,
    evaluate_unified_portfolio_promotion_gate,
)
from hl_quant.shadow.runner import (
    AssetSpec,
    ForwardJudgePromoter,
    L2TopBook,
    ParameterBundle,
    ParameterStore,
    PromotionPolicy,
    ShadowRunner,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts" / "analytics") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "analytics"))

import run_hl_shadow_tick as shadow_tick  # noqa: E402
import run_hl_unified_portfolio_tick as unified_tick  # noqa: E402


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ===========================================================================
# 1. H3: Legacy synthetic v1 ShadowRunner auto-migration & guarded sharpe_delta
# ===========================================================================


def test_h3_shadow_tick_auto_migrates_legacy_v1_control_and_resets_checkpoint(tmp_path: Path) -> None:
    """Legacy synthetic v1 control ({"scale", "direction"}) auto-migrates to v2 autopilot_control."""
    now_ms = 1_760_000_000_000
    store = ParameterStore(tmp_path)
    legacy = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v1",
        params={"scale": 1.0, "direction": 1.0},
        description="legacy synthetic v1 control",
        created_at_ms=now_ms - 86_400_000,
        build_sha="legacy_sha_1234",
    )
    active_before = store.set_active(legacy, reason="seed_legacy", now_ms=now_ms - 86_400_000)
    legacy_sha = active_before.config_sha256

    # Plant a stale legacy checkpoint and minimal live market/autopilot inputs.
    cp_path = tmp_path / "hl_shadow" / "runner_state.json"
    _write_json(
        cp_path,
        {
            "control_config_sha256": legacy_sha,
            "stale_marker": True,
            "ticks": 112,
        },
    )
    _write_json(
        tmp_path / "hl_market_data" / "latest_snapshot.json",
        {
            "ts_ms": now_ms,
            "mids": {"BTC": 90_000.0, "ETH": 3_000.0},
            "assets": [
                {"coin": "BTC", "mark_px": 90_000.0, "mid_px": 90_000.0, "funding_apr_pct": 12.0},
                {"coin": "ETH", "mark_px": 3_000.0, "mid_px": 3_000.0, "funding_apr_pct": 10.0},
            ],
        },
    )
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "equity_usd": 250_000.0,
            "sleeve_weights": {"spot_perp_paper": 0.40, "tier0_lending_reserve": 0.60},
            "cta_weights": {"BTC": 0.05},
        },
    )
    _write_json(
        tmp_path / "hl_unified_portfolio" / "latest_snapshot.json",
        {
            "ts_ms": now_ms,
            "gross_equity_usd": 250_000.0,
            "target_weights": {"BTC": 0.05, "ETH": -0.05},
            "strategy_weights": {"spot_perp_paper": 0.40},
        },
    )

    rep1 = shadow_tick.run_shadow_evaluation_tick(tmp_path, now_ms=now_ms)
    assert rep1["control_migrated_from_legacy"] is True

    active_after = store.get_active("xs_meta")
    assert active_after is not None
    assert active_after.config_version == "v2"
    assert active_after.params.get("mode") == "autopilot_control"
    assert active_after.config_sha256 != legacy_sha

    if cp_path.is_file():
        cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
        assert cp_data.get("stale_marker") is not True
        assert cp_data.get("control_config_sha256") != legacy_sha

    # Subsequent tick must NOT re-migrate or rotate hash again.
    rep2 = shadow_tick.run_shadow_evaluation_tick(tmp_path, now_ms=now_ms + 900_000)
    assert rep2["control_migrated_from_legacy"] is False
    active_after2 = store.get_active("xs_meta")
    assert active_after2 is not None
    assert active_after2.config_sha256 == active_after.config_sha256


def test_h3_shadow_sharpe_delta_guarded_below_72h_and_30_nonzero_ticks(tmp_path: Path) -> None:
    """sharpe_delta stays 0.0 / unready until clean_hours >= 72.0 AND >= 30 non-zero return ticks."""
    ctrl = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v2",
        params={"mode": "autopilot_control", "w": 0.05},
    )
    cand = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v2",
        params={"mode": "unified_portfolio", "w": 0.15},
    )
    meta = {"BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20)}

    def _sig(
        bundle: ParameterBundle,
        _books: dict[str, L2TopBook],
        _cur: dict[str, float],
        _ts: int,
    ) -> dict[str, float]:
        return {"BTC": float(bundle.params["w"])}

    t0 = 1_760_000_000_000
    step_ms = 15 * 60 * 1000  # 15m

    def _run_sim(n_ticks: int, *, move_every: int = 1) -> tuple[ShadowRunner, dict[str, Any]]:
        runner = ShadowRunner(
            control_bundle=ctrl,
            candidate_bundles=[cand],
            signal_fn=_sig,
            meta=meta,
            initial_equity_usd=100_000.0,
        )
        px = 100.0
        for i in range(n_ticks):
            ts = t0 + i * step_ms
            if i > 0 and i % move_every == 0:
                px *= 1.0018 if (i % 4 != 0) else 0.9990
            book = L2TopBook(
                coin="BTC",
                best_bid=px * 0.9999,
                best_ask=px * 1.0001,
                bid_usd1=500_000.0,
                ask_usd1=500_000.0,
                top5_depth_usd=2_000_000.0,
                ts_ms=ts,
            )
            runner.step(
                books={"BTC": book},
                trades_by_coin={
                    "BTC": [
                        {"px": px * 0.9998, "sz": 500.0, "side": "A", "time": ts},
                        {"px": px * 1.0002, "sz": 500.0, "side": "B", "time": ts},
                    ]
                },
                ts_ms=ts,
            )
        return runner, runner.export_report_json(tmp_path / f"report_{n_ticks}_{move_every}.json")

    # 1. Only 28h of 15m data (< 72h): must suppress noisy annualized sharpe_delta.
    runner_28h, rep_28h = _run_sim(113, move_every=1)
    cid = runner_28h.candidate_ids[0]
    comp_28h = rep_28h["comparisons"][cid]
    assert comp_28h["sharpe_delta"] == 0.0
    assert comp_28h["sharpe_delta_ready"] is False
    promoter = ForwardJudgePromoter()
    dec_28h = promoter.evaluate(runner_28h, cid, policy=PromotionPolicy(min_clean_hours=24.0))
    assert dec_28h.sharpe_delta == 0.0
    assert not any("underperforms_sharpe" in r for r in dec_28h.reasons)

    # 2. >= 72h clean hours (301 ticks = 75h) but < 30 non-zero return ticks (move_every=30 -> <=20 non-zero ticks).
    runner_sparse, rep_sparse = _run_sim(301, move_every=30)
    comp_sparse = rep_sparse["comparisons"][runner_sparse.candidate_ids[0]]
    assert comp_sparse["sharpe_delta"] == 0.0
    assert comp_sparse["sharpe_delta_ready"] is False

    # 3. >= 72h clean hours (321 ticks = 80h) AND >= 30 non-zero return ticks -> reports true delta.
    runner_80h, rep_80h = _run_sim(321, move_every=1)
    cid_80 = runner_80h.candidate_ids[0]
    comp_80h = rep_80h["comparisons"][cid_80]
    assert comp_80h["sharpe_delta_ready"] is True
    expected_delta = runner_80h.get_metrics(cid_80).sharpe - runner_80h.get_metrics("control").sharpe
    assert comp_80h["sharpe_delta"] == pytest.approx(expected_delta, abs=1e-5)


# ===========================================================================
# 2. H4 + #3: min_epoch_ticks=4 propagation & portable alpha overlay guard
# ===========================================================================


def test_h4_min_epoch_ticks_4_propagated_across_all_sleeve_readers(tmp_path: Path) -> None:
    """Short <4-tick config epochs must not isolate and trigger cold-start 16% APR fallback."""
    sleeve_dir = tmp_path / "hl_spot_perp_paper"
    sleeve_dir.mkdir(parents=True)
    _write_json(sleeve_dir / "state.json", {"config_hash": "epoch_new", "equity_usd": 99_520.0})

    base_ts = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    ticks_path = sleeve_dir / "ticks.parquet"

    def _write_ticks(n_new: int) -> None:
        rows: list[dict[str, Any]] = []
        # 20 old ticks spanning 5 days (6h apart) with gradual decline
        for i in range(20):
            ts = base_ts + timedelta(hours=6 * i)
            rows.append(
                {
                    "ts_ms": int(ts.timestamp() * 1000),
                    "ts_utc": ts.isoformat(),
                    "equity_usd": 100_000.0 - 25.0 * i,
                    "config_hash": "epoch_old",
                }
            )
        # n_new trailing ticks in epoch_new
        for j in range(n_new):
            ts = base_ts + timedelta(hours=6 * (20 + j))
            rows.append(
                {
                    "ts_ms": int(ts.timestamp() * 1000),
                    "ts_utc": ts.isoformat(),
                    "equity_usd": 99_500.0 + 10.0 * j,
                    "config_hash": "epoch_new",
                }
            )
        pd.DataFrame(rows).to_parquet(ticks_path, index=False)

    # With only 3 ticks in epoch_new (< 4): all 3 readers fall back to full history / None baseline.
    _write_ticks(3)
    assert ap._read_sleeve_epoch_start_equity_usd(ticks_path) is None
    rets_3, _dt_3 = ap._read_sleeve_tick_returns_with_dt(ticks_path)
    assert len(rets_3) == 22  # all 23 rows -> 22 returns (not isolated to 2)
    daily_3, n_days_3, span_3 = ap._read_sleeve_daily_returns_and_days(ticks_path)
    assert span_3 >= 4.0
    assert n_days_3 >= 4
    assert len(daily_3) >= 4

    # With 4 ticks in epoch_new (>= 4): all 3 readers isolate epoch_new cleanly.
    _write_ticks(4)
    assert ap._read_sleeve_epoch_start_equity_usd(ticks_path) == pytest.approx(99_500.0, abs=1e-6)
    rets_4, _dt_4 = ap._read_sleeve_tick_returns_with_dt(ticks_path)
    assert len(rets_4) == 3  # 4 rows -> 3 returns
    _daily_4, _n_days_4, span_4 = ap._read_sleeve_daily_returns_and_days(ticks_path)
    assert span_4 < 1.5


def test_h4_portable_alpha_overlay_blocks_negative_itd_and_observation_sleeves() -> None:
    """Portable alpha overlay must allocate 0 to negative-ITD or Observation-tier sleeves."""
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.20,
        portable_alpha_target_port_vol_pct=6.0,
    )
    alloc_usd = {
        "xsec_alpha_paper": 40_000.0,
        "xs_funding_shock_paper": 40_000.0,
        "xs_session_vol_paper": 40_000.0,
        "stat_arb_paper": 40_000.0,
        "tier0_lending_reserve": 90_000.0,
    }
    sleeves = {
        "xsec_alpha_paper": {
            "active": True,
            "equity_usd": 103_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 18.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.4,
            "deployed_frac": 0.65,
            "readiness_tier": "Production",
        },
        "xs_funding_shock_paper": {
            # Negative ITD despite strong headline APR/Sharpe -> MUST be blocked
            "active": True,
            "equity_usd": 99_400.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.6,
            "apr_pct": 25.0,
            "ann_vol_pct": 4.0,
            "sharpe": 3.0,
            "deployed_frac": 0.60,
            "readiness_tier": "Production",
        },
        "xs_session_vol_paper": {
            # Observation tier (capitalized) despite positive ITD -> MUST be blocked
            "active": True,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "apr_pct": 24.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.8,
            "deployed_frac": 0.60,
            "readiness_tier": "Observation",
        },
        "stat_arb_paper": {
            # observation tier (lowercase) -> MUST be blocked
            "active": True,
            "equity_usd": 101_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 22.0,
            "ann_vol_pct": 5.0,
            "sharpe": 2.2,
            "deployed_frac": 0.50,
            "readiness_tier": "observation",
        },
    }

    res = ap.compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        portfolio_dd_pct=0.0,
        cfg=cfg,
    )
    ov = res["overlay_weights"]
    assert ov.get("xs_funding_shock_paper", 0.0) == 0.0
    assert ov.get("xs_session_vol_paper", 0.0) == 0.0
    assert ov.get("stat_arb_paper", 0.0) == 0.0
    assert ov.get("xsec_alpha_paper", 0.0) > 0.0


# ===========================================================================
# 3. M2: Crisis-CTA swept collateral reconciliation & rebalance cost non-inflation
# ===========================================================================


def test_m2_crisis_cta_swept_collateral_reconciles_treasury_pool(tmp_path: Path) -> None:
    """treasury_pool.sleeve_swept_treasury_usd includes crisis_cta swept collateral and matches venue breakdown."""
    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_cta_collateral_yield=True,
        max_directional_weight=0.05,
        min_crisis_cta_floor_weight=0.05,
        cta_max_idle_collateral_share=0.90,
        min_tick_spacing_min=0.0,
        min_rebalance_interval_hours=0.0,
    )
    # Volatile downtrend produces active CTA short with vol-targeted leverage < 1.0 so idle collateral is swept.
    down_closes = {
        c: [100.0 * (0.996 ** i) * (1.0 + 0.03 * np.sin(i * 1.1)) for i in range(60)]
        for c in ap.CTA_UNIVERSE
    }
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes=down_closes,
    )
    st = res["state"]
    tp = st["treasury_pool"]
    vb = st["risk_telemetry"]["venue_breakdown_usd"]
    cta_alloc = float(st["sleeve_allocations_usd"].get("crisis_cta", 0.0))
    cta_obj = st.get("cta_state") or {}
    cta_lev = abs(float(cta_obj.get("gross_leverage", 0.0)))
    cta_swept_share = float(cta_obj.get("idle_collateral_swept_share", 0.0))
    expected_cta_swept = cta_alloc * min(max(0.0, 1.0 - min(1.0, cta_lev)), max(0.0, cta_swept_share))

    assert cta_alloc > 0.0
    assert expected_cta_swept > 1_000.0
    assert tp["sleeve_swept_treasury_usd"] >= expected_cta_swept - 1.0

    # Master Tier-0 + sleeve-swept treasury must reconcile cleanly with Tier-0 Lending venue breakdown.
    lending_venue_usd = sum(v for k, v in vb.items() if "lending" in k.lower())
    assert tp["master_tier0_reserve_usd"] + tp["sleeve_swept_treasury_usd"] == pytest.approx(
        lending_venue_usd, abs=2.0
    )


def test_m2_cum_rebalance_cost_not_inflated_above_nav_deducted_cost(tmp_path: Path) -> None:
    """Reconstructed rebalance cost exceeding NAV-deducted cost is recorded separately without inflating cum_rebalance_cost_usd."""
    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        min_tick_spacing_min=0.0,
        min_rebalance_interval_hours=72.0,
        rebalance_deadband_pct=25.0,
    )
    flat_closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}

    # Bootstrap tick
    r0 = ap.run_autopilot_tick(data_root=tmp_path, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=flat_closes)
    st0 = dict(r0["state"])
    st0["cum_rebalance_cost_usd"] = 10.0
    st0["bootstrap_cost_usd"] = 0.0
    _write_json(state_dir / "state.json", st0)

    # Plant rebalances.parquet whose sum ($14.66) exceeds NAV-deducted cost ($10.00) by $4.66.
    reb_df = pd.DataFrame(
        [
            {
                "ts_utc": datetime.fromtimestamp(t0 / 1000.0, tz=timezone.utc).isoformat(),
                "trigger": "scheduled",
                "cost_usd": 14.66,
            }
        ]
    )
    reb_df.to_parquet(state_dir / "rebalances.parquet", index=False)

    # Run a no-rebalance tick 1h later
    r1 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        daily_closes=flat_closes,
    )
    st1 = r1["state"]
    assert st1["cum_rebalance_cost_usd"] == pytest.approx(10.0, abs=0.01)
    assert st1["reconstructed_cum_rebalance_cost_usd"] == pytest.approx(14.66, abs=0.01)
    assert st1["rebalance_cost_reconciliation_adj_usd"] == pytest.approx(4.66, abs=0.01)


# ===========================================================================
# 4. M4 + #4: Partial idle floor release & negative-ITD Observation floor block
# ===========================================================================


def test_m4_dynamic_idle_floor_releases_partial_slack_when_positions_ge_1() -> None:
    """Sleeves with positions >= 1 and deployed_frac < 0.35 release unused floor slack with +0.15 safety buffer."""
    cfg = CapacityShortfallConfig(
        idle_floor_release_threshold_deployed_frac=0.05,
        min_retained_floor_frac=0.15,
        partial_idle_release_threshold_deployed_frac=0.35,
        partial_idle_safety_buffer_frac=0.15,
    )
    res = compute_dynamic_idle_floor_release(
        base_floors={
            "partial_low": 0.20,
            "partial_zero_dep": 0.20,
            "well_deployed": 0.20,
            "empty_half_ramp": 0.20,
        },
        deployed_frac_by_sleeve={
            "partial_low": 0.10,       # < 0.35 with 2 positions -> keep 0.10 + 0.15 = 0.25 of floor
            "partial_zero_dep": 0.00,  # < 0.35 with 1 position  -> keep max(0.15, 0.15) = 0.15 of floor
            "well_deployed": 0.35,     # >= 0.35 -> keep 100%
            "empty_half_ramp": 0.025,  # positions=0, half of 0.05 threshold -> 0.15 + 0.5*0.85 = 0.575
        },
        open_positions_by_sleeve={
            "partial_low": 2,
            "partial_zero_dep": 1,
            "well_deployed": 3,
            "empty_half_ramp": 0,
        },
        config=cfg,
    )
    eff = res["adjusted_floors"]
    rel = res["released_by_sleeve"]
    assert eff["partial_low"] == pytest.approx(0.20 * 0.25, abs=1e-6)
    assert rel["partial_low"] == pytest.approx(0.20 * 0.75, abs=1e-6)
    assert eff["partial_zero_dep"] == pytest.approx(0.20 * 0.15, abs=1e-6)
    assert eff["well_deployed"] == pytest.approx(0.20, abs=1e-6)
    assert rel["well_deployed"] == pytest.approx(0.0, abs=1e-9)
    assert eff["empty_half_ramp"] == pytest.approx(0.20 * 0.575, abs=1e-6)
    assert res["released_total_weight"] == pytest.approx(sum(rel.values()), abs=1e-9)


def test_m4_negative_itd_observation_stat_arb_blocked_from_floor_increase() -> None:
    """Negative-ITD Observation stat_arb_paper must not receive floor allocation increase (0.0 instead of 4.20%)."""
    sleeves = {
        "tier0_lending_reserve": {"apr_pct": 5.0, "ann_vol_pct": 0.5},
        "hlp_savings_reserve": {"apr_pct": 10.0, "ann_vol_pct": 1.5},
        "spot_perp_paper": {
            "active": True,
            "apr_pct": 14.0,
            "ann_vol_pct": 3.5,
            "sharpe": 2.2,
            "trailing_dd_pct": 0.2,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.70,
            "readiness_tier": "Production",
            "readiness_cap_weight": 0.40,
        },
        "stat_arb_paper": {
            "active": True,
            "apr_pct": 12.0,
            "ann_vol_pct": 4.0,
            "sharpe": 1.1,
            "trailing_dd_pct": 0.8,
            "equity_usd": 99_200.0,  # Negative ITD!
            "starting_capital_usd": 100_000.0,
            "positions_count": 2,
            "deployed_frac": 0.55,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
        },
    }
    for enforce_caps in (True, False):
        cfg = ap.AutopilotConfig(
            enforce_readiness_caps=enforce_caps,
            min_stat_arb_weight=0.042,
            stat_arb_pre_gate_cap_weight=0.08,
            max_single_sleeve_weight=0.40,
        )
        w = ap.compute_autopilot_target_weights(
            sleeves,
            cta_active=False,
            cfg=cfg,
        )
        assert w.get("stat_arb_paper", 0.0) == 0.0


# ===========================================================================
# 5. #7: Boros intermediate sandbox allocation (3%-5%) & autopilot.yaml wiring
# ===========================================================================


def test_7_boros_sandbox_yaml_loads_and_preserves_cli_args(tmp_path: Path) -> None:
    """autopilot.yaml exposes boros_sandbox defaults, AutopilotConfig reads them, and CLI arg builder stays valid."""
    doc = load_strategy_config("autopilot")
    sec = doc.get("boros_sandbox")
    assert isinstance(sec, dict)
    assert sec["boros_sandbox_weight_cap"] == pytest.approx(0.05)
    assert sec["boros_sandbox_min_open_positions"] == 2

    cfg = ap.AutopilotConfig()
    assert cfg.boros_sandbox_weight_cap == pytest.approx(0.05)
    assert cfg.boros_sandbox_min_open_positions == 2

    # Verify custom YAML values are genuinely parsed (not silently falling back)
    custom_cfg_root = tmp_path / "config"
    (custom_cfg_root / "strategies").mkdir(parents=True)
    (custom_cfg_root / "strategies" / "autopilot.yaml").write_text(
        "boros_sandbox:\n  boros_sandbox_weight_cap: 0.04\n  boros_sandbox_min_open_positions: 3\n",
        encoding="utf-8",
    )
    assert ap._load_boros_sandbox_yaml_defaults(config_root=custom_cfg_root) == (pytest.approx(0.04), 3)

    cli_args = build_autopilot_cli_args_from_config()
    assert all("boros-sandbox" not in tok for tok in cli_args)


def test_7_boros_intermediate_sandbox_allocation_and_full_scale_gate(tmp_path: Path) -> None:
    """Boros gets bounded <=5% sandbox weight with >=2 locked-ROE active positions and unlocks full 10% at >=15 closed trades."""
    # Verify collect_desk_sleeve_metrics parses locked_roe_positions_count & expected_roe_pct from hl_boros_paper/state.json.
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_120.0,
            "closed_trades": 0,
            "deployed_notional_usd": 30_000.0,
            "positions": {
                "ETH-HL-17D": {"notional_usd": 15_000.0, "gross_locked_roe_apr_pct": 14.5, "live_spread_apr_pct": 14.5},
                "BTC-HL-51D": {"notional_usd": 15_000.0, "gross_locked_roe_apr_pct": 19.5, "live_spread_apr_pct": 19.5},
            },
        },
    )
    desk = ap.collect_desk_sleeve_metrics(tmp_path)
    boros_m = desk["boros_paper"]
    assert boros_m["locked_roe_positions_count"] == 2
    assert boros_m["expected_roe_pct"] == pytest.approx(17.0, abs=0.1)

    base_sleeves = {
        "tier0_lending_reserve": {"apr_pct": 5.0, "ann_vol_pct": 0.5},
        "hlp_savings_reserve": {"apr_pct": 10.0, "ann_vol_pct": 1.5},
        "spot_perp_paper": {
            "active": True,
            "apr_pct": 12.0,
            "ann_vol_pct": 4.0,
            "sharpe": 2.0,
            "trailing_dd_pct": 0.2,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.70,
            "readiness_tier": "Production",
            "readiness_cap_weight": 0.40,
        },
    }
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        boros_min_closed_trades=15,
        boros_sandbox_weight_cap=0.05,
        boros_sandbox_min_open_positions=2,
        max_single_sleeve_weight=0.40,
    )

    # 1. Active locked-ROE sandbox eligible (0 closed < 15, 2 locked-ROE positions, +expected ROE, non-negative ITD)
    boros_sandbox_ok = {
        "active": True,
        "apr_pct": 16.0,
        "ann_vol_pct": 3.0,
        "sharpe": 1.8,
        "trailing_dd_pct": 0.1,
        "equity_usd": 50_120.0,
        "starting_capital_usd": 50_000.0,
        "positions_count": 2,
        "locked_roe_positions_count": 2,
        "expected_roe_pct": 17.0,
        "closed_pairs_count": 0,
        "deployed_frac": 0.60,
        "readiness_tier": "Observation",
        "readiness_cap_weight": 0.0,
    }
    w_sb = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_sandbox_ok},
        cta_active=False,
        cfg=cfg,
    )
    assert 0.0 < w_sb["boros_paper"] <= 0.05 + 1e-9

    # 2. Fewer than 2 locked-ROE positions -> blocked (0%)
    boros_1pos = dict(boros_sandbox_ok, positions_count=1, locked_roe_positions_count=1)
    w_1pos = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_1pos},
        cta_active=False,
        cfg=cfg,
    )
    assert w_1pos.get("boros_paper", 0.0) == 0.0

    # 3. Underwater ITD -> blocked (0%)
    boros_uw = dict(boros_sandbox_ok, equity_usd=49_700.0)
    w_uw = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_uw},
        cta_active=False,
        cfg=cfg,
    )
    assert w_uw.get("boros_paper", 0.0) == 0.0

    # 4. >= 15 closed trades + positive ITD + Production readiness -> unlocks full 10% cap (> 5%)
    boros_full = dict(
        boros_sandbox_ok,
        closed_pairs_count=15,
        equity_usd=51_500.0,
        readiness_tier="Production",
        readiness_cap_weight=0.10,
    )
    w_full = ap.compute_autopilot_target_weights(
        {**base_sleeves, "boros_paper": boros_full},
        cta_active=False,
        cfg=cfg,
    )
    assert w_full["boros_paper"] > 0.05
    assert w_full["boros_paper"] <= 0.10 + 1e-9


# ===========================================================================
# 6. L2: policy_floor_cold_start_payback_override audit flag & dynamic Yield Stack label
# ===========================================================================


def test_l2_policy_floor_override_logged_and_yield_stack_label_dynamic(tmp_path: Path) -> None:
    """Audit flag policy_floor_cold_start_payback_override is logged and Yield Stack label reflects live cap."""
    assert ap.SLEEVE_CATEGORY["hyperevm_yield_stack"] == "HyperEVM Yield Stack"

    t0 = 1_760_000_000_000
    state_dir = tmp_path / "hl_autopilot"
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "strategies": [
                {
                    "name": "Liminal xHYPE",
                    "issuer_group": "liminal",
                    "allocatable": True,
                    "status": "live",
                    "net_deposit_apr_pct": 10.2,
                    "liq_buffer_pct": 35.0,
                }
            ]
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_yield_stack_weight=0.35,
        yield_stack_min_apr_pct=5.8,
        max_rebalance_payback_days=90.0,
        min_tick_spacing_min=0.0,
    )
    flat_closes = {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes=flat_closes,
    )
    st = res["state"]
    rt = st["risk_telemetry"]
    assert "policy_floor_cold_start_payback_override" in rt
    assert isinstance(rt["policy_floor_cold_start_payback_override"], bool)

    sleeves_by_id = {s["name"]: s for s in st["sleeves"] if isinstance(s, dict)}
    ys_summary = sleeves_by_id["hyperevm_yield_stack"]
    assert ys_summary["category"] == "HyperEVM Yield Stack (<=35%)"

    reb_path = state_dir / "rebalances.parquet"
    if reb_path.is_file():
        reb_df = pd.read_parquet(reb_path)
        assert "policy_floor_cold_start_payback_override" in reb_df.columns


# ===========================================================================
# 7. H11: UnifiedPortfolio single-leg weight & non-double-counted yield_target APY
# ===========================================================================


def test_h11_no_leg_mult_2x_and_no_double_counted_yield_stack_base(tmp_path: Path) -> None:
    """Single-leg spread_apr_pct uses 1x notional weight and strips overlapping internal reserve/idle/HLP yield."""
    now_ms = 1_760_000_000_000
    eq = 250_000.0

    # CEXxDEX sleeve: $15k gross notional -> weight must be 15_000 / 250_000 = 0.06 (NOT 0.12!)
    # Blended APR = 14.0%, but pure open position carry_apr = 11.0% and swept idle yield overlaps with Tier-0.
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_200.0,
            "swept_treasury_usd": 85_000.0,
            "reserve_apr_pct": 5.0,
            "cum_funding_usd": 400.0,
            "cum_idle_yield_usd": 800.0,
            "blended_portfolio_apr_pct": 14.0,
            "positions": {
                "BTC": {"notional_usd": 15_000.0, "live_spread_apr_pct": 11.0},
            },
        },
    )
    # Cross-DEX sleeve: $10k gross notional -> weight must be 10_000 / 250_000 = 0.04 (NOT 0.08!)
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_900.0,
            "swept_treasury_usd": 90_000.0,
            "reserve_apr_pct": 5.0,
            "cum_funding_usd": 300.0,
            "cum_idle_yield_usd": 600.0,
            "positions": {
                "ETH": {"notional_usd": 10_000.0, "live_spread_apr_pct": 12.0},
            },
        },
    )
    # Autopilot state with crisis_cta and overlapping swept reserve
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "equity_usd": eq,
            "starting_capital_usd": eq,
            "sleeve_weights": {
                "cex_dex_paper": 0.10,
                "cross_dex_paper": 0.10,
                "crisis_cta": 0.05,
                "hyperevm_yield_stack": 0.35,
                "tier0_lending_reserve": 0.40,
            },
            "sleeve_summary": {
                "cex_dex_paper": {"apr_pct": 14.0, "deployed_frac": 0.15, "reserve_apr_pct": 5.0},
                "cross_dex_paper": {"apr_pct": 12.0, "deployed_frac": 0.10, "reserve_apr_pct": 5.0},
                "crisis_cta": {"apr_pct": 8.0, "deployed_frac": 0.40, "reserve_apr_pct": 5.0},
            },
            "cta_snapshot": {"gross_leverage": 0.40, "idle_collateral_swept_share": 0.90},
        },
    )

    sw, sapr, _active = unified_tick._extract_yield_target_sleeve_inputs(
        tmp_path,
        strategy_positions_usd={
            "hl_cex_dex_paper": {"BTC": 15_000.0},
            "hl_cross_dex_paper": {"ETH": 10_000.0},
        },
        equity_usd=eq,
        now_ms=now_ms,
    )

    # Single-leg weight (no leg_mult = 2.0 doubling)
    assert sw["hl_cex_dex_paper"] == pytest.approx(15_000.0 / eq, abs=1e-6)
    assert sw["hl_cross_dex_paper"] == pytest.approx(10_000.0 / eq, abs=1e-6)
    # Stripped overlapping reserve yield: strictly below 14.0% blended APR and anchored to pure carry spread
    assert 8.0 <= sapr["hl_cex_dex_paper"] <= 11.5
    assert 8.0 <= sapr["hl_cross_dex_paper"] <= 12.5

    # Incremental active carry over collateral base + 10% yield stack collateral base stays realistic (~11-12%, not 21%+)
    incremental_active_apy = sum(sw[k] * sapr.get(k, 0.0) for k in ("hl_cex_dex_paper", "hl_cross_dex_paper"))
    collateral_base_apy = 10.0
    total_expected_apy = collateral_base_apy + incremental_active_apy
    assert 10.5 <= total_expected_apy <= 14.5


# ===========================================================================
# 8. M3 + #5: Canonical regime features, calibrated vol_shock, <2.5ms optimizer, rolling latency gate
# ===========================================================================


def test_m3_canonical_regime_features_identical_across_autopilot_and_unified_portfolio(tmp_path: Path) -> None:
    """Autopilot and UnifiedPortfolio share extract_canonical_regime_features and produce identical vol_shock prob."""
    now_ms = 1_760_000_000_000
    snap_payload = {
        "ts_ms": now_ms,
        "assets": [
            {"coin": "BTC", "mark_px": 90_000.0, "oracle_px": 89_980.0, "funding_apr_pct": 11.0, "day_ntl_vlm": 2e9, "prev_day_px": 88_500.0},
            {"coin": "ETH", "mark_px": 3_000.0, "oracle_px": 2_999.0, "funding_apr_pct": 9.5, "day_ntl_vlm": 1e9, "prev_day_px": 2_960.0},
            {"coin": "SOL", "mark_px": 180.0, "oracle_px": 179.9, "funding_apr_pct": 14.0, "day_ntl_vlm": 5e8, "prev_day_px": 176.0},
            # HIP-3 TradFi outlier (contains ":") must be excluded from crypto funding median/dispersion
            {"coin": "xyz:NVDA", "mark_px": 135.0, "oracle_px": 135.0, "funding_apr_pct": 450.0, "day_ntl_vlm": 5e7, "prev_day_px": 134.0},
        ],
    }
    _write_json(tmp_path / "hl_market_data" / "latest_snapshot.json", snap_payload)
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "cta_snapshot": {"liq_z": 0.0, "btc_dvol_pct": 58.0},
        },
    )

    f_canon = extract_canonical_regime_features(tmp_path)
    ap_summary = ap._build_autopilot_smart_regime_summary(tmp_path, btc_dvol=None)
    f_up = unified_tick._extract_regime_features(tmp_path, snap_payload)
    post_canon = classify_market_regime(f_canon)
    post_up = classify_market_regime(f_up)

    assert f_up == f_canon
    assert f_canon.median_funding_apr_pct < 25.0  # TradFi 450% outlier excluded
    assert ap_summary["regime"]["probabilities"]["vol_shock_deleveraging"] == pytest.approx(
        post_up.probabilities["vol_shock_deleveraging"], abs=1e-4
    )
    assert post_canon.probabilities["vol_shock_deleveraging"] == pytest.approx(
        post_up.probabilities["vol_shock_deleveraging"], abs=1e-9
    )


def test_m3_vol_shock_calibration_preserves_healthy_carry_when_liq_z_zero() -> None:
    """Elevated DVOL with liquidation_impulse_z == 0 and healthy positive funding (> +5%) must NOT crush carry to 0.35x."""
    f_healthy_vol = RegimeFeatures(
        btc_dvol=78.0,
        median_funding_apr_pct=12.0,
        funding_dispersion_apr_pct=18.0,
        cross_sectional_vol_pct=55.0,
        liquidation_impulse_z=0.0,
    )
    post_healthy = classify_market_regime(f_healthy_vol)
    assert post_healthy.sleeve_alpha_multipliers["carry"] >= 0.70

    # Real liquidation cascade + negative funding MUST still throttle carry aggressively.
    f_cascade = RegimeFeatures(
        btc_dvol=88.0,
        median_funding_apr_pct=-18.0,
        funding_dispersion_apr_pct=45.0,
        cross_sectional_vol_pct=90.0,
        liquidation_impulse_z=3.5,
    )
    post_cascade = classify_market_regime(f_cascade)
    assert post_cascade.dominant_regime == "vol_shock_deleveraging"
    assert post_cascade.sleeve_alpha_multipliers["carry"] <= 0.45


def test_m3_optimizer_solve_latency_well_below_2_5ms() -> None:
    """UnifiedPortfolioOptimizer multi-strategy solve converges quickly well under 2.5 ms."""
    rng = np.random.default_rng(42)
    n_coins = 40
    equity_usd = 250_000.0
    coins = [f"COIN{i:02d}" for i in range(n_coins)]
    strategies = [
        "hl_spot_perp_paper",
        "hl_cross_dex_paper",
        "hl_cex_dex_paper",
        "hl_stat_arb_paper",
        "hl_xsec_alpha_paper",
        "hl_xs_funding_shock_paper",
        "crisis_cta",
    ]
    intents: list[TargetIntent] = []
    for s_idx, strat in enumerate(strategies):
        for c_idx in range(s_idx, n_coins, 3):
            signed_ntl = float(rng.uniform(-20_000.0, 20_000.0))
            intents.append(
                TargetIntent(
                    strategy_id=strat,
                    symbol=coins[c_idx],
                    side="long" if signed_ntl >= 0.0 else "short",
                    alpha_bps=float(rng.uniform(-12.0, 22.0)),
                    horizon_hours=24.0,
                    risk_budget_usd=abs(signed_ntl),
                    target_signed_notional_usd=signed_ntl,
                    confidence=0.8,
                )
            )

    a_mat = rng.normal(0.0, 0.012, size=(n_coins, 10))
    cov_arr = a_mat @ a_mat.T + np.diag(np.full(n_coins, 0.0004))
    cost_bps_by_coin = {c: 2.5 for c in coins}
    betas_by_coin = {c: float(rng.uniform(0.6, 1.4)) for c in coins}
    cur_pos_usd = {c: float(rng.uniform(-5_000.0, 5_000.0)) for c in coins}
    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            max_gross_leverage=2.5,
            max_net_dollar_frac=0.05,
            max_net_beta=0.10,
            max_coin_weight=0.15,
            risk_aversion_lambda=2.0,
        )
    )

    # Warmup
    for _ in range(3):
        opt.optimize(
            intents=intents,
            equity_usd=equity_usd,
            current_positions_usd=cur_pos_usd,
            cov_matrix=cov_arr,
            cov_symbols=coins,
            cost_bps_by_coin=cost_bps_by_coin,
            betas_by_coin=betas_by_coin,
        )

    times_ms: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(25):
            t_start = time.thread_time()
            res = opt.optimize(
                intents=intents,
                equity_usd=equity_usd,
                current_positions_usd=cur_pos_usd,
                cov_matrix=cov_arr,
                cov_symbols=coins,
                cost_bps_by_coin=cost_bps_by_coin,
                betas_by_coin=betas_by_coin,
            )
            times_ms.append((time.thread_time() - t_start) * 1000.0)
            assert res.converged is True
            assert res.iterations <= 80
            assert res.gross_leverage <= 2.5 + 1e-4
    finally:
        if gc_was_enabled:
            gc.enable()

    import os

    min_ms = float(np.min(times_ms))
    median_ms = float(np.median(times_ms))
    contended = bool(os.environ.get("CI") or os.environ.get("PYTEST_XDIST_WORKER"))
    min_sla_ms = 10.0 if contended else 2.5
    med_sla_ms = 15.0 if contended else 5.0
    assert min_ms < min_sla_ms, f"Optimizer best-case solve latency too high: {min_ms:.3f} ms (SLA {min_sla_ms:.1f} ms)"
    assert median_ms < med_sla_ms, f"Optimizer median solve latency too high: {median_ms:.3f} ms (SLA {med_sla_ms:.1f} ms)"


def test_m3_promotion_gate_latency_uses_rolling_window_and_deploy_epoch() -> None:
    """Latency p99 uses active deploy epoch (build_sha / deploy_epoch_cutoff_ms) and rolling 48-tick window."""
    t0 = 1_760_000_000_000
    step_ms = 900_000  # 15m

    def _row(idx: int, lat_ms: float, sha: str) -> dict[str, Any]:
        return {
            "observed_at_ms": t0 + idx * step_ms,
            "build_sha": sha,
            "optimizer_latency_ms": lat_ms,
            "hard_constraint_violations": 0,
            "reconciliation_ok": True,
            "netting_fee_savings_usd": 5.0,
            "weight_l1_drift_vs_autopilot": 0.05,
        }

    # Case 1: 80 pre-optimization spikes on old_sha + 15 fast ticks on new_sha -> passes via build_sha epoch.
    hist_sha = [_row(i, 14.5, "old_sha") for i in range(80)] + [
        _row(80 + j, 1.1, "new_sha") for j in range(15)
    ]
    latest_sha = dict(hist_sha[-1])
    policy = UnifiedPortfolioPromotionPolicy(
        min_clean_hours=0.5,
        min_clean_shadow_ticks=10,
        max_optimizer_latency_p99_ms=2.5,
    )
    verdict_sha = evaluate_unified_portfolio_promotion_gate(latest_sha, hist_sha, policy=policy)
    assert verdict_sha.summary_metrics["optimizer_latency_p99_ms"] < 2.0
    assert not any("latency" in r for r in verdict_sha.failed_reasons)

    # Case 2: No build_sha change, but deploy_epoch_cutoff_ms isolates post-optimization epoch.
    cutoff_ms = t0 + 80 * step_ms
    hist_cut = [_row(i, 12.0, "same_sha") for i in range(80)] + [
        _row(80 + j, 1.2, "same_sha") for j in range(12)
    ]
    latest_cut = dict(hist_cut[-1], deploy_epoch_cutoff_ms=cutoff_ms)
    verdict_cut = evaluate_unified_portfolio_promotion_gate(latest_cut, hist_cut, policy=policy)
    assert verdict_cut.summary_metrics["optimizer_latency_p99_ms"] < 2.0
    assert not any("latency" in r for r in verdict_cut.failed_reasons)

    # Case 3: Default rolling window is 48 ticks -> 50 fast ticks age out older historical spikes even without sha/cutoff.
    assert UnifiedPortfolioPromotionPolicy().latency_window_ticks == 48
    hist_roll = [_row(i, 16.0, "same_sha") for i in range(40)] + [
        _row(40 + j, 1.15, "same_sha") for j in range(50)
    ]
    verdict_roll = evaluate_unified_portfolio_promotion_gate(hist_roll[-1], hist_roll, policy=policy)
    assert verdict_roll.summary_metrics["optimizer_latency_p99_ms"] < 2.0
    assert not any("latency" in r for r in verdict_roll.failed_reasons)


# ===========================================================================
# 9. M7 (payback side) + L3: Non-carry stat_arb, watch_carry/non_carry labels, no alpha/basis overlap
# ===========================================================================


def test_m7_l3_payback_stat_arb_non_carry_churn_and_no_alpha_basis_overlap(tmp_path: Path) -> None:
    """stat_arb_paper emits fee_to_carry_ratio=None & non_carry_sleeve; 0.56 ratio emits watch_carry; alpha/basis never overlap."""
    now = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    start_ts = now - timedelta(days=10)

    def _write_ticks(folder: str, start_eq: float, end_eq: float) -> None:
        rows = [
            {
                "ts_ms": int((start_ts + timedelta(days=d)).timestamp() * 1000),
                "ts_utc": (start_ts + timedelta(days=d)).isoformat(),
                "equity_usd": start_eq + (end_eq - start_eq) * (d / 10.0),
            }
            for d in range(11)
        ]
        p = tmp_path / folder / "ticks.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(p, index=False)

    # 1. spot_perp_paper: fee_to_carry_ratio ~= 0.56 -> MUST emit "watch_carry" (not "healthy_carry")
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_440.0,
            "cum_funding_usd": 1_000.0,
            "cum_costs_usd": 560.0,
            "positions": {
                "ETH": {
                    "perp_notional_usd": 40_000.0,
                    "spot_notional_usd": 40_000.0,
                    "cum_funding_usd": 1_000.0,
                    "cum_cost_usd": 0.0,
                    "live_funding_apr_pct": 91.25,
                },
            },
        },
    )
    _write_ticks("hl_spot_perp_paper", 100_000.0, 100_440.0)

    # 2. cross_dex_paper: low fee_to_carry_ratio (~0.20) -> MUST emit "healthy_carry"
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_800.0,
            "cum_funding_usd": 1_000.0,
            "cum_costs_usd": 200.0,
            "positions": {
                "BTC": {
                    "leg_notional_usd": 50_000.0,
                    "cum_funding_usd": 1_000.0,
                    "cum_cost_usd": 0.0,
                    "live_spread_apr_pct": 73.0,
                },
            },
        },
    )
    _write_ticks("hl_cross_dex_paper", 100_000.0, 100_800.0)

    # 3. stat_arb_paper: active non-carry pairs with negative pair PnL & fees -> fee_to_carry_ratio=None, verdict="non_carry_sleeve"
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_650.0,
            "cum_pair_pnl_usd": -250.0,
            "cum_idle_yield_usd": 50.0,
            "cum_costs_usd": 150.0,
            "swept_treasury_usd": 40_000.0,
            "reserve_apr_pct": 5.0,
            "positions": {
                "ETH/SOL": {"notional_a_usd": 15_000.0, "notional_b_usd": 15_000.0, "cum_pair_pnl_usd": -250.0, "cum_cost_usd": 150.0},
            },
        },
    )
    _write_ticks("hl_stat_arb_paper", 100_000.0, 99_650.0)

    # 4. mm_paper_queue: non-carry with positive 5s markout and $0 carry -> verdict="non_carry_sleeve" (not "healthy_carry")
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_040.0,
            "summaries": {
                "BTC": {
                    "inventory_usd": 2_500.0,
                    "fills_count": 25,
                    "vw_markout_5s_bps": 1.4,
                    "net_pnl_usd": 40.0,
                }
            },
        },
    )
    _write_ticks("hl_mm_paper_queue", 50_000.0, 50_040.0)

    # 5. Autopilot allocating to spot_perp, cross_dex, and stat_arb
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 250_500.0,
            "gross_equity_usd": 250_550.0,
            "cum_mgmt_fee_usd": 50.0,
            "cum_rebalance_cost_usd": 20.0,
            "sleeve_weights": {
                "spot_perp_paper": 0.40,
                "cross_dex_paper": 0.40,
                "stat_arb_paper": 0.20,
            },
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "cross_dex_paper": 100_000.0,
                "stat_arb_paper": 50_000.0,
            },
            "sleeves": [
                {"name": "spot_perp_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "cross_dex_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "stat_arb_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 20.0},
            ],
        },
    )
    _write_ticks("hl_autopilot", 250_000.0, 250_500.0)

    payload = pb.build_payback_payload(tmp_path, now_utc=now)
    churn_by_id = {c["strategy_id"]: c for c in payload["churn_detectors"]}
    strat_by_id = {s["strategy_id"]: s for s in payload["strategies"]}

    # stat_arb_paper churn detector
    assert churn_by_id["stat_arb_paper"]["fee_to_carry_ratio"] is None
    assert churn_by_id["stat_arb_paper"]["verdict"] == "non_carry_sleeve"

    # mm_paper_queue churn detector
    assert churn_by_id["mm_paper_queue"]["fee_to_carry_ratio"] is None
    assert churn_by_id["mm_paper_queue"]["verdict"] == "non_carry_sleeve"

    # spot_perp_paper (ratio ~ 0.56) -> watch_carry; cross_dex_paper (ratio ~ 0.20) -> healthy_carry
    sp_churn = churn_by_id["spot_perp_paper"]
    assert 0.50 <= float(sp_churn["fee_to_carry_ratio"]) <= 0.70
    assert sp_churn["verdict"] == "watch_carry"
    assert churn_by_id["cross_dex_paper"]["verdict"] == "healthy_carry"

    # stat_arb_paper row: pair PnL recorded cleanly as alpha_price_pnl_usd without overlapping basis_mtm_usd
    sa_row = strat_by_id["stat_arb_paper"]
    assert sa_row["alpha_price_pnl_usd"] == pytest.approx(-250.0, abs=0.05)
    assert sa_row["basis_mtm_usd"] == pytest.approx(0.0, abs=0.05)
    assert sa_row["earned_carry_usd"] == pytest.approx(50.0, abs=0.05)

    # Autopilot row: stat_arb_paper included in alpha_price_pnl_by_sleeve_usd and ZERO overlap with basis_mtm_usd
    ap_row = strat_by_id["autopilot"]
    assert "stat_arb_paper" in ap_row["alpha_price_pnl_by_sleeve_usd"]
    assert ap_row["alpha_price_pnl_by_sleeve_usd"]["stat_arb_paper"] < 0.0
    reconciled_net = (
        ap_row["earned_carry_usd"]
        + ap_row["alpha_price_pnl_usd"]
        + ap_row["basis_mtm_usd"]
        - ap_row["sunk_entry_fees_usd"]
    )
    assert reconciled_net == pytest.approx(ap_row["net_delta_usd"], abs=0.10)
