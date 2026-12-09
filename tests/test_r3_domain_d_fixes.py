"""Black-box acceptance & regression tests for R3 Domain D (D-A1..D-A10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_listing_short_paper as ls
from hl_quant.apps import inprocess_worker as ipw
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.domain.contracts import TargetIntent
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import InstrumentRegistry
from hl_quant.execution.adapters.paper_l2 import AssetSpec, L2TopBook
from hl_quant.portfolio.optimizer import PortfolioOptimizerConfig, UnifiedPortfolioOptimizer
from hl_quant.portfolio.smart_coordinator import (
    SmartAutopilotConfig,
    transform_intents_with_smart_autopilot,
)
from hl_quant.portfolio.stress_intents import DEFAULT_SHADOW_BLACKLIST, load_stress_alpha_intents
from hl_quant.scheduler import WorkerScheduler
from hl_quant.shadow.runner import ParameterBundle, ShadowRunner
from scripts.analytics import run_hl_shadow_tick as sh_cli
from scripts.analytics import run_hl_unified_portfolio_tick as up_cli


def _make_sleeves(
    *,
    sa_z: list[float] | None = None,
    ma_last_tick_ms: int | None = None,
    cex_eq: float = 100_000.0,
) -> dict[str, dict[str, Any]]:
    return {
        "cex_dex_paper": {
            "active": True,
            "positions_count": 3,
            "deployed_frac": 0.9,
            "equity_usd": cex_eq,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 18.0,
            "returns": [0.001, 0.0005] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "xs_funding_vr_paper": {
            "active": True,
            "positions_count": 4,
            "deployed_frac": 0.85,
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 14.0,
            "returns": [0.0008, 0.0004] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 1,
            "deployed_frac": 0.5,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.5,
            "expected_apr_pct": 10.0,
            "standardized_returns": sa_z if sa_z is not None else [0.2, 0.3] * 10,
            "returns": [0.0002, 0.0001] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "micro_alpha_paper": {
            "active": True,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "equity_usd": 25_000.0,
            "starting_capital_usd": 25_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 12.0,
            "last_tick_ms": ma_last_tick_ms or 0,
            "returns": [0.0005, 0.0002] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }


def test_d_a1_post_ewma_hard_caps_preserves_healthy_floors_and_cusum_caps() -> None:
    """D-A1: _enforce_post_ewma_hard_caps preserves healthy floors & CUSUM caps, deducting rounding only from headroom."""
    cfg = ap.AutopilotConfig(
        min_healthy_cex_dex_weight=0.24,
        min_xs_funding_vr_weight=0.12,
        min_tier0_reserve_weight=0.10,
        max_hlp_reserve_weight=0.10,
        max_single_sleeve_weight=0.40,
        enable_cusum_alpha_brake=True,
    )
    sleeves = _make_sleeves()
    # Suppose post-EWMA weights had cex_dex below floor (0.18 < 0.24), xs_funding_vr below floor (0.08 < 0.12),
    # stat_arb_paper CUSUM-capped (scale=0.0 -> cap 0.0), and excess tier0_lending_reserve.
    raw_w = {
        "cex_dex_paper": 0.18,
        "xs_funding_vr_paper": 0.08,
        "stat_arb_paper": 0.19,
        "tier0_lending_reserve": 0.45,
        "hlp_savings_reserve": 0.10,
    }
    floors = {"cex_dex_paper": 0.24, "xs_funding_vr_paper": 0.12}
    cusum_scales = {"stat_arb_paper": 0.0}

    out = ap._enforce_post_ewma_hard_caps(
        raw_w,
        sleeves,
        cfg=cfg,
        internal_hlp_share=0.0,
        floors=floors,
        cusum_budget_scales=cusum_scales,
    )
    assert out["cex_dex_paper"] >= 0.24 - 1e-4
    assert out["xs_funding_vr_paper"] >= 0.12 - 1e-4
    assert out["stat_arb_paper"] == pytest.approx(0.0, abs=1e-6)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("scoped_remediation", [False, True])
def test_d_a2_cusum_quarantine_breach_unwinds_despite_payback_hurdle_and_ewma(
    tmp_path: Path, scoped_remediation: bool
) -> None:
    """D-A2: cusum_quarantine_breach bypasses payback_hurdle_failed & EWMA pull-up, unwinding quarantined bleeder."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000  # 1h (< 72h min_rebalance_interval_hours)
    data_root = tmp_path / f"paper_{scoped_remediation}"
    data_root.mkdir(parents=True, exist_ok=True)

    # Seed healthy sleeves + severely declining stat_arb_paper ticks.parquet so CUSUM triggers quarantine
    (data_root / "hl_stat_arb_paper").mkdir(parents=True)
    (data_root / "hl_stat_arb_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 97_600.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 50_000.0,
                "positions": {"BTC/BNB": {"notional_a_usd": 10_000.0}},
                "trailing_dd_pct": 1.0,  # below sleeve_dd_stop_pct=4.0, so ONLY CUSUM quarantine triggers!
            }
        ),
        encoding="utf-8",
    )
    sa_rows = [{"ts_ms": t0 - (24 - i) * 3_600_000, "equity_usd": 100_000.0 - i * 100.0} for i in range(25)]
    pd.DataFrame(sa_rows).to_parquet(data_root / "hl_stat_arb_paper" / "ticks.parquet", index=False)
    (data_root / "hl_cex_dex_paper").mkdir(parents=True)
    (data_root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 10_000.0,
                "positions": {"ETH": {}},
                "expected_apr_pct": 12.0,
                "trailing_dd_pct": 0.0,
            }
        ),
        encoding="utf-8",
    )

    # Pre-seed autopilot state holding stat_arb_paper at 20% while cooldown/payback hurdle would normally block rebalance
    ap_dir = data_root / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    seed_ap = {
        "starting_capital_usd": 250_000.0,
        "equity_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0,  # only 1h ago -> cooldown active
        "rebalances_count": 1,
        "actual_weights": {
            "stat_arb_paper": 0.20,
            "cex_dex_paper": 0.50,
            "tier0_lending_reserve": 0.30,
        },
        "target_weights": {
            "stat_arb_paper": 0.20,  # high prev_target must NOT pull CUSUM-quarantined sleeve back up via EWMA!
            "cex_dex_paper": 0.50,
            "tier0_lending_reserve": 0.30,
        },
        "sleeve_allocations_usd": {
            "stat_arb_paper": 50_000.0,
            "cex_dex_paper": 125_000.0,
            "tier0_lending_reserve": 75_000.0,
        },
    }
    (ap_dir / "state.json").write_text(json.dumps(seed_ap), encoding="utf-8")

    cfg = ap.AutopilotConfig(
        enable_cusum_alpha_brake=True,
        enable_scoped_cap_remediation=scoped_remediation,
        min_rebalance_interval_hours=72.0,
        max_rebalance_payback_days=1.0,  # strict payback hurdle
        min_rebalance_gain_to_cost_ratio=10.0,
        target_weight_ewma_alpha=0.20,
        min_healthy_cex_dex_weight=0.24,
        enable_go_live_gate_scaling=False,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [100.0 + i * 0.1 for i in range(45)]},
    )
    st = res["state"]
    assert st["target_weights"]["stat_arb_paper"] <= 0.04 + 1e-4
    assert st["actual_weights"]["stat_arb_paper"] <= st["target_weights"]["stat_arb_paper"] + 0.005
    assert st["rebalances_count"] >= 2
    rb_df = pd.read_parquet(data_root / "hl_autopilot" / "rebalances.parquet")
    assert not rb_df.empty
    assert str(rb_df.iloc[-1]["reason"]) == "hard_limit_breach"
    cusum_diag = (st.get("risk_telemetry") or {}).get("cusum_decay_brake") or {}
    assert "stat_arb_paper" in (cusum_diag.get("quarantined_sleeves") or [])


def test_d_a3_micro_alpha_exempt_from_dynamic_idle_floor_release_across_autopilot_and_coordinator(
    tmp_path: Path,
) -> None:
    """D-A3: Healthy recently-ticked micro_alpha_paper (<=2h) is exempt from dynamic idle-floor release."""
    t_now = 1_700_000_000_000
    t_recent = t_now - 30 * 60_000  # 30m ago (<= 2h)

    # 1. Autopilot target weights preserve min_micro_alpha_weight even when deployed_frac=0, positions_count=0
    sleeves = _make_sleeves(ma_last_tick_ms=t_recent)
    cfg = ap.AutopilotConfig(
        min_micro_alpha_weight=0.04,
        enable_dynamic_idle_floor_release=True,
        enable_go_live_gate_scaling=False,
    )
    w = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=False,
        cfg=cfg,
        now_ms=t_now,
        enable_dynamic_idle_floor_release=True,
    )
    assert w["micro_alpha_paper"] >= 0.04 - 1e-4

    # 2. SmartCoordinator keeps adjusted_floors["hl_micro_alpha_paper"] == base_floor & released == 0.0
    intents = [
        TargetIntent(
            strategy_id="hl_cex_dex_paper",
            symbol="ETH",
            side="long",
            alpha_bps=15.0,
            horizon_hours=24.0,
            risk_budget_usd=5_000.0,
            target_signed_notional_usd=5_000.0,
            confidence=0.9,
            urgency="passive",
            max_slip_bps=5.0,
            ts_ms=t_now,
        )
    ]
    _, _, eval_res = transform_intents_with_smart_autopilot(
        intents,
        base_floors={"hl_micro_alpha_paper": 0.04, "hl_cex_dex_paper": 0.24},
        deployed_frac_by_sleeve={"hl_micro_alpha_paper": 0.0, "hl_cex_dex_paper": 0.9},
        open_positions_by_sleeve={"hl_micro_alpha_paper": 0, "hl_cex_dex_paper": 3},
        idle_floor_exempt_sleeves=("hl_micro_alpha_paper", "micro_alpha_paper"),
        config=SmartAutopilotConfig(),
    )
    rel = eval_res.idle_floor_release
    assert rel["adjusted_floors"]["hl_micro_alpha_paper"] == pytest.approx(0.04)
    assert rel["released_by_sleeve"]["hl_micro_alpha_paper"] == pytest.approx(0.0)

    # 3. run_hl_unified_portfolio_tick._resolve_idle_floor_exempt_sleeves detects healthy recent micro_alpha
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True)
    (ma_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 25_000.0,
                "starting_capital_usd": 25_000.0,
                "trailing_dd_pct": 0.5,
                "last_tick_ms": t_recent,
                "positions": {},
            }
        ),
        encoding="utf-8",
    )
    exempt = up_cli._resolve_idle_floor_exempt_sleeves(tmp_path, now_ms=t_now)
    assert "hl_micro_alpha_paper" in exempt


def test_d_a4_cta_state_gross_and_net_zeroed_when_final_cta_usd_is_zero(tmp_path: Path) -> None:
    """D-A4: cta_state['gross_leverage'] == 0.0 and net_exposure == 0.0 when final_cta_usd <= 0."""
    t0 = 1_700_000_000_000
    data_root = tmp_path / "paper_cta"
    (data_root / "hl_cex_dex_paper").mkdir(parents=True)
    (data_root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {"ETH": {}}}),
        encoding="utf-8",
    )
    # Uptrend -> crisis CTA is flat, OR max_directional_weight=0.0 -> final_cta_usd = 0.0
    # Even if daily_closes are strongly down (so cta_snap has nonzero theoretical weights), max_directional_weight=0.0 forces final_cta_usd=0.0!
    down_closes = [100.0 * (0.985 ** i) for i in range(45)]
    res = ap.run_autopilot_tick(
        data_root=data_root,
        cfg=ap.AutopilotConfig(max_directional_weight=0.0),
        now_ms=t0,
        daily_closes={"BTC": down_closes},
    )
    cta_st = res["state"]["cta_state"]
    assert cta_st["gross_leverage"] == pytest.approx(0.0)
    assert cta_st["net_exposure"] == pytest.approx(0.0)


def test_d_a5_optimizer_dust_filter_never_fails_open_on_directional_or_box_constraints() -> None:
    """D-A5: optimizer dust-trade filter enforces directional cap & feasibility even with enforce_neutrality=False or <2 traded legs."""
    cfg = PortfolioOptimizerConfig(
        max_gross_leverage=1.0,
        max_coin_weight=0.25,
        max_directional_sleeve_weight=0.05,
        max_net_dollar_frac=0.02,
        min_trade_notional_usd=1_500.0,
        tc_aversion_gamma=0.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)
    # Case 1: n == 1 (enforce_neutrality=False) with directional overweight exceeding 5% by a dust amount (< $1,500)
    res_single = opt.optimize(
        [
            TargetIntent(
                strategy_id="crisis_cta",
                symbol="BTC",
                side="short",
                alpha_bps=50.0,
                horizon_hours=24.0,
                risk_budget_usd=20_000.0,
                target_signed_notional_usd=-20_000.0,
                confidence=1.0,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            )
        ],
        equity_usd=100_000.0,
        current_positions_usd={"BTC": -6_000.0},
    )
    assert abs(res_single.target_weights.get("BTC", 0.0)) <= 0.05 + 1e-6

    # Case 2: n == 3 (enforce_neutrality=True) where dust drop leaves < 2 traded legs while net dollar > 2%
    res_multi = opt.optimize(
        [
            TargetIntent(
                strategy_id="hl_xsec_alpha_paper",
                symbol="ETH",
                side="long",
                alpha_bps=30.0,
                horizon_hours=24.0,
                risk_budget_usd=15_000.0,
                target_signed_notional_usd=15_000.0,
                confidence=0.9,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
            TargetIntent(
                strategy_id="hl_xsec_alpha_paper",
                symbol="SOL",
                side="short",
                alpha_bps=30.0,
                horizon_hours=24.0,
                risk_budget_usd=15_000.0,
                target_signed_notional_usd=-15_000.0,
                confidence=0.9,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
            TargetIntent(
                strategy_id="hl_xsec_alpha_paper",
                symbol="AVAX",
                side="long",
                alpha_bps=5.0,
                horizon_hours=24.0,
                risk_budget_usd=500.0,
                target_signed_notional_usd=500.0,
                confidence=0.5,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
        ],
        equity_usd=100_000.0,
        current_positions_usd={"ETH": 14_000.0, "SOL": -10_000.0, "AVAX": 0.0},
    )
    assert abs(sum(res_multi.target_weights.values())) <= 0.02 + 1e-5
    assert sum(abs(v) for v in res_multi.target_weights.values()) <= 1.0 + 1e-5


@pytest.mark.parametrize("min_trade_notional_usd", [0.0, 1_500.0])
def test_d_a5_optimizer_multi_directional_cap_preserved_after_projection(
    min_trade_notional_usd: float,
) -> None:
    """D-A5 regression: _project_all must not breach max_directional_sleeve_weight across >=2 directional coins."""
    cfg = PortfolioOptimizerConfig(
        max_gross_leverage=1.0,
        max_coin_weight=0.25,
        max_directional_sleeve_weight=0.05,
        max_net_dollar_frac=0.01,
        max_net_beta=0.05,
        min_trade_notional_usd=min_trade_notional_usd,
        tc_aversion_gamma=0.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)
    res = opt.optimize(
        [
            TargetIntent(
                strategy_id="crisis_cta",
                symbol="BTC",
                side="short",
                alpha_bps=80.0,
                horizon_hours=24.0,
                risk_budget_usd=20_000.0,
                target_signed_notional_usd=-20_000.0,
                confidence=1.0,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
            TargetIntent(
                strategy_id="crisis_cta",
                symbol="SOL",
                side="short",
                alpha_bps=80.0,
                horizon_hours=24.0,
                risk_budget_usd=20_000.0,
                target_signed_notional_usd=-20_000.0,
                confidence=1.0,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
            TargetIntent(
                strategy_id="hl_xsec_alpha_paper",
                symbol="ETH",
                side="long",
                alpha_bps=5.0,
                horizon_hours=24.0,
                risk_budget_usd=20_000.0,
                target_signed_notional_usd=20_000.0,
                confidence=1.0,
                urgency="passive",
                max_slip_bps=5.0,
                ts_ms=1_700_000_000_000,
            ),
        ],
        equity_usd=100_000.0,
        current_positions_usd={"BTC": -3_000.0, "SOL": -3_000.0, "ETH": 19_500.0},
    )
    dir_gross = abs(res.target_weights.get("BTC", 0.0)) + abs(res.target_weights.get("SOL", 0.0))
    assert dir_gross <= 0.05 + 1e-6
    assert abs(sum(res.target_weights.values())) <= 0.01 + 1e-5


def test_d_a6_to_d_a9_unified_portfolio_and_shadow_runner_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-A6..D-A9: counterfactual history fallback, HL_AP_MIN_* env, blacklist strip, crisis_cta+non-double-CUSUM autopilot_weights, non-bus marks, combined_target_weights, sub-hour Sharpe clamp."""
    root = tmp_path / "paper"
    root.mkdir(parents=True)
    t0 = 1_700_000_000_000

    # D-A6.1: _extract_counterfactual_series falls back to history.jsonl equity deltas when counterfactual_bps absent
    hist_path = root / "hl_unified_portfolio" / "history.jsonl"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_rows = [
        {"observed_at_ms": t0, "equity_usd": 100_000.0, "shadow_execution": {"equity_usd": 100_000.0, "fees_paid_usd": 0.0}},
        {"observed_at_ms": t0 + 3_600_000, "equity_usd": 100_100.0, "shadow_execution": {"equity_usd": 100_100.0, "fees_paid_usd": 5.0}},
        {"observed_at_ms": t0 + 7_200_000, "equity_usd": 100_250.0, "shadow_execution": {"equity_usd": 100_250.0, "fees_paid_usd": 8.0}},
    ]
    hist_path.write_text("\n".join(json.dumps(r) for r in hist_rows) + "\n", encoding="utf-8")
    cf = up_cli._extract_counterfactual_series(root, hist_path)
    assert len(cf["active_net_returns_bps"]) == 2
    assert cf["active_net_returns_bps"][0] == pytest.approx(10.0, abs=1e-3)

    # D-A6.2: _extract_sleeve_smart_inputs honors HL_AP_MIN_* env overrides
    (root / "hl_cex_dex_paper").mkdir(parents=True, exist_ok=True)
    (root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "positions": {"ETH": {"notional_usd": 8_000.0}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HL_AP_MIN_CEX_DEX_WEIGHT", "0.33")
    _sm, _sf, base_floors, _df, _op = up_cli._extract_sleeve_smart_inputs(root)
    assert base_floors["hl_cex_dex_paper"] == pytest.approx(0.33)

    # D-A6.3: DEFAULT_SHADOW_BLACKLIST ("WLFI") stripped from stress_bundle
    (root / "hl_liq_funding_alpha").mkdir(parents=True, exist_ok=True)
    (root / "hl_liq_funding_alpha" / "snapshot.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0,
                "funding_micro": [
                    {
                        "coin": "WLFI",
                        "receiver_side": "short",
                        "settlements_measured": 10,
                        "open_interest_usd": 50_000_000.0,
                        "net_capture_5m_bps": 25.0,
                        "funding_hourly_bps": 5.0,
                    },
                    {
                        "coin": "ETH",
                        "receiver_side": "short",
                        "settlements_measured": 10,
                        "open_interest_usd": 50_000_000.0,
                        "net_capture_5m_bps": 25.0,
                        "funding_hourly_bps": 5.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    bundle = load_stress_alpha_intents(root, equity_usd=100_000.0, blacklist=DEFAULT_SHADOW_BLACKLIST)
    syms = {it.symbol for it in bundle.intents}
    assert "WLFI" not in syms
    assert "ETH" in syms

    # D-A7: _load_autopilot_coin_weights includes crisis_cta weights & avoids double-CUSUM scaling
    (root / "hl_autopilot").mkdir(parents=True, exist_ok=True)
    (root / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "target_weights": {"crisis_cta": 0.05, "stat_arb_paper": 0.05},
                "sleeve_allocations_usd": {"crisis_cta": 5_000.0, "stat_arb_paper": 5_000.0},
                "cta_state": {"weights": {"BTC": -0.5}},
                "risk_telemetry": {
                    "cusum_decay_brake": {"enabled": True, "budget_scales": {"stat_arb_paper": 0.5}}
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "hl_autopilot" / "netting_snapshot.json").write_text(
        json.dumps(
            {
                # Note: sleeve_targets_usd["stat_arb_paper"] already matches target_weights*eq (5_000) -> no double CUSUM scaling!
                # And crisis_cta is omitted from netting_snapshot -> must be added from cta_state!
                "sleeve_targets_usd": {"stat_arb_paper": {"ETH": 5_000.0}},
            }
        ),
        encoding="utf-8",
    )
    ap_w = up_cli._load_autopilot_coin_weights(
        root,
        equity_usd=100_000.0,
        strategy_positions_usd={},
    )
    assert ap_w is not None
    assert ap_w["BTC"] == pytest.approx(-0.025, abs=1e-5)  # 0.05 * (-0.5)
    assert ap_w["ETH"] == pytest.approx(0.05, abs=1e-5)    # NOT double-scaled to 0.025!

    # D-A9: _simulate_shadow_paper_execution retains/marks non-bus coins via cached marks/registry instead of dropping
    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        [
            {"universe": [{"name": "BTC", "szDecimals": 4, "maxLeverage": 50}, {"name": "AVAX", "szDecimals": 2, "maxLeverage": 20}]},
            [
                {"markPx": "100000.0", "oraclePx": "100000.0", "openInterest": "500.0", "dayNtlVlm": "50000000.0", "impactPxs": ["99990.0", "100010.0"]},
                {"markPx": "30.0", "oraclePx": "30.0", "openInterest": "500000.0", "dayNtlVlm": "20000000.0", "impactPxs": ["29.99", "30.01"]},
            ],
        ],
        ts_ms=t0,
    )
    # Only BTC is in live_books; AVAX is non-bus!
    snap_bus = MarketDataSnapshot(
        seq=1,
        ts_ms=t0,
        bbo_by_coin={"BTC": (99_990.0, 100_010.0, t0)},
        books_by_coin={
            "BTC": BookSnapshot("BTC", 99_990.0, 100_010.0, 10.0, 10.0, 1e6, 1e6, 2e6, 100_000.0, 2.0, 0.0, t0)
        },
        recent_trades_by_coin={},
        oracle_by_coin={"BTC": 100_000.0, "AVAX": 30.0},
        funding_by_coin={"BTC": 0.0, "AVAX": 0.0},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )

    class _MockOptRes:
        target_weights = {"BTC": 0.05, "AVAX": 0.05}
        target_notionals_usd = {"BTC": 5_000.0, "AVAX": 5_000.0}

    sim_res = up_cli._simulate_shadow_paper_execution(
        opt_res=_MockOptRes(),
        snap=snap_bus,
        registry=reg,
        factor_store=FactorStore(),
        equity_usd=100_000.0,
        now_ms=t0,
        state_path=root / "hl_unified_portfolio" / "shadow_exec.json",
        data_root=root,
    )
    assert sim_res["marked_non_bus_coins_count"] == 1
    assert sim_res["orders_planned"] >= 2

    # D-A8a: run_hl_shadow_tick consumes combined_target_weights from hl_xs_meta_combiner/state.json
    (root / "hl_xs_meta_combiner").mkdir(parents=True, exist_ok=True)
    (root / "hl_xs_meta_combiner" / "state.json").write_text(
        json.dumps(
            {
                "tick_count": 3,
                "combined_target_weights": {"ETH": 0.08, "SOL": -0.08},
                "allocations": [{"coin": "BTC", "external_net_delta_usd": 1000.0}],
            }
        ),
        encoding="utf-8",
    )
    _bundles, live_stats = sh_cli.discover_live_shadow_candidates(
        root, strategy_id="xs_meta_combiner", ts_ms=t0, build_sha="sha"
    )
    assert live_stats["xs_meta_netted_v2"]["live_target_weights"] == {"ETH": 0.08, "SOL": -0.08}

    # D-A8b: ShadowRunner.get_metrics clamps sub-hour Sharpe annualization (returns 0.0 when clean_hours < 1.0)
    ctrl_b = ParameterBundle("s1", "ctrl", {}, "ctrl", t0, "sha")
    cand_b = ParameterBundle("s1", "cand", {}, "cand", t0, "sha")
    meta = {"ETH": AssetSpec("ETH", sz_decimals=4, max_leverage=20)}
    sr = ShadowRunner(
        control_bundle=ctrl_b,
        candidate_bundles=[cand_b],
        signal_fn=lambda *_args, **_kwargs: {"ETH": 0.1},
        meta=meta,
        initial_equity_usd=100_000.0,
    )
    b_eth1 = L2TopBook("ETH", 1999.0, 2001.0, 200_000.0, 200_000.0, 500_000.0, t0)
    b_eth2 = L2TopBook("ETH", 2009.0, 2011.0, 200_000.0, 200_000.0, 500_000.0, t0 + 60_000)
    sr.step({"ETH": b_eth1}, ts_ms=t0)
    sr.step({"ETH": b_eth2}, ts_ms=t0 + 60_000)
    m = sr.get_metrics("control")
    assert m.clean_hours < 1.0
    assert m.sharpe == pytest.approx(0.0)
    assert m.sortino == pytest.approx(0.0)


def test_d_a10_scheduler_deps_listing_short_retry_and_bus_health_probe_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-A10: autopilot_allocator dependencies include xs_meta_combiner/boros_paper/frontier_persistence; _info retries TransportError; bus_health_probe survives transient JSON parse race."""
    deps, _wait = WorkerScheduler.DEFAULT_JOB_DEPENDENCIES["autopilot_allocator"]
    for req_job in ("xs_meta_combiner", "boros_paper", "frontier_persistence"):
        assert req_job in deps

    # hl_listing_short_paper._info retries transient TransportError
    attempts = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("transient", request=request)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(ls.time, "sleep", lambda _s: None)
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        out = ls._info(client, {"type": "metaAndAssetCtxs"}, "https://api.hyperliquid.xyz/info")
    assert out == {"ok": True}
    assert attempts["n"] == 3

    # bus_health_probe survives a single transient JSON parse / stale read race
    bus_dir = tmp_path / "data"
    snap_path = ipw.default_market_snapshot_path(bus_dir)
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text('{"ts_ms": 0}', encoding="utf-8")

    real_loader = ipw.load_fresh_bus_snapshot
    calls = {"n": 0}

    def _flaky_loader(d: Path, *, max_age_s: float = 30.0, now_ms: int | None = None) -> dict[str, Any] | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return None  # simulate transient parse race on first read
        return {
            "ts_ms": int(now_ms or 0),
            "seq": 42,
            "ws_connected": True,
            "books_by_coin": {"BTC": {}},
        }

    _ = real_loader
    monkeypatch.setattr(ipw, "load_fresh_bus_snapshot", _flaky_loader)
    monkeypatch.setattr(ipw.time, "sleep", lambda _s: None)
    probe = ipw.bus_health_probe(bus_dir, max_age_s=30.0)
    assert probe["ok"] is True
    assert probe["fresh"] is True
    assert probe["seq"] == 42
    assert calls["n"] == 2
