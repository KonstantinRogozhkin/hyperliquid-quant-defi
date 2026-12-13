from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant import hl_spot_perp_arb as spa
from hl_quant.scheduler import CARRY_SLEEVE_NAMES, build_carry_sleeve_cmd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _flat_closes() -> dict[str, list[float]]:
    return {"BTC": [50_000.0] * 45, "ETH": [3_000.0] * 45}


def test_fee_churn_cex_dex_and_post_deploy_xs_continuity_pass_payback_gate(tmp_path: Path) -> None:
    """Reproduces the 13h payback_hurdle_failed deadlock:
    - cex_dex_paper has positive cumulative equity ($100,455) from old basis MTM, but burns $17.8/d fees vs $11.4/d carry.
    - xs_funding_shock_paper (+$1,921 over 14d) & xs_funding_vr_paper (+$737 over 14d) have only 11 hourly ticks in a
      freshly deployed config_hash epoch.
    Verifies Autopilot deducts churn fee drag on cex_dex, preserves 14d track maturity on profitable XS sleeves,
    and clears the payback hurdle cleanly.
    """
    data_root = tmp_path / "paper"
    t0 = 1_795_700_000_000
    hour_ms = 3_600_000

    # 1. Seed cex_dex_paper: 12 days (288 hourly ticks), $11.4/d carry vs $17.8/d post-bootstrap rotation fees
    cx_dir = data_root / "hl_cex_dex_paper"
    cx_rows = []
    for i in range(289):
        cx_rows.append(
            {
                "tick_ms": t0 + i * hour_ms,
                "equity_usd": 100_000.0 + 455.0 * (i / 288.0),
                "tick_costs_usd": 12.0 if i == 0 else (17.81 * 12.0 + 3.0) / 288.0,
                "config_hash": f"dyn_{i % 5}",
            }
        )
    cx_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cx_rows).to_parquet(cx_dir / "ticks.parquet", index=False)
    _write_json(
        cx_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_455.0,
            "free_cash_usd": 1_000.0,
            "swept_treasury_usd": 75_000.0,
            "reserve_apr_pct": 6.78,
            "cum_funding_usd": 366.56,  # High week-1 historical carry must NOT mask current $11.4/d live carry < $17.8/d fees!
            "cum_idle_yield_usd": 44.68,
            "cum_costs_usd": 228.72,
            "config_hash": "dyn_3",
            "positions": {
                "DOGE": {
                    "hl_notional_usd": 16_000.0,
                    "live_net_spread_apr_pct": 4.5,
                    "opened_ms": t0 + 270 * hour_ms,
                    "entry_cost_usd": 3.0,
                }
            },
        },
    )

    # 2. Seed xs_funding_shock_paper (+$1,921 over 14d, last 11h on new config_hash)
    for xs_dir_name, gain_usd, ep_last_drift in (
        ("hl_xs_funding_shock_paper", 1_921.0, 45.0),
        ("hl_xs_funding_vr_paper", 737.0, -1.75),
    ):
        xs_dir = data_root / xs_dir_name
        xs_dir.mkdir(parents=True, exist_ok=True)
        n_ticks = 336
        xs_rows = []
        for i in range(n_ticks + 1):
            is_new_ep = i >= (n_ticks - 11)
            if not is_new_ep:
                eq_v = 50_000.0 + (gain_usd - ep_last_drift) * (i / max(1, n_ticks - 11))
            else:
                frac_ep = (i - (n_ticks - 11)) / 11.0
                eq_v = 50_000.0 + (gain_usd - ep_last_drift) + ep_last_drift * frac_ep
            xs_rows.append(
                {
                    "tick_ms": t0 + i * hour_ms,
                    "equity_usd": eq_v,
                    "config_hash": "alo_v2" if is_new_ep else "alo_v1",
                }
            )
        pd.DataFrame(xs_rows).to_parquet(xs_dir / "ticks.parquet", index=False)
        _write_json(
            xs_dir / "state.json",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0 + gain_usd,
                "margin_locked_usd": 23_000.0,
                "swept_treasury_usd": 25_000.0,
                "reserve_apr_pct": 6.78,
                "config_hash": "alo_v2",
                "positions": {"BTC": {"notional_usd": 5_000.0}, "ETH": {"notional_usd": -5_000.0}},
            },
        )

    sleeves = ap.collect_desk_sleeve_metrics(data_root, default_tier0_lending_apr_pct=6.78)
    assert sleeves["cex_dex_paper"]["fee_churn_warning"] is True
    assert sleeves["cex_dex_paper"]["daily_fee_burn_usd"] > sleeves["cex_dex_paper"]["daily_carry_usd"]
    assert sleeves["xs_funding_vr_paper"]["cusum_z_from_ticks"] is True
    cs_vr = ap._evaluate_sleeve_cusum_for_autopilot("xs_funding_vr_paper", sleeves["xs_funding_vr_paper"])
    assert cs_vr.status == "healthy"
    assert cs_vr.budget_scale == pytest.approx(1.0)

    obs_fs, _ = ap.estimate_sleeve_obs_days_and_vol_pct("xs_funding_shock_paper", sleeves)
    obs_vr, _ = ap.estimate_sleeve_obs_days_and_vol_pct("xs_funding_vr_paper", sleeves)
    assert obs_fs >= 13.5
    assert obs_vr >= 13.5

    cfg = ap.AutopilotConfig(enable_uncertainty_adjusted_payback=True, payback_min_eff_days=14.0)
    actual_w = {
        "cex_dex_paper": 0.1585,
        "xs_funding_shock_paper": 0.0871,
        "xs_funding_vr_paper": 0.0605,
        "tier0_lending_reserve": 0.6939,
    }
    planned_w = {
        "cex_dex_paper": 0.0985,
        "xs_funding_shock_paper": 0.0968,
        "xs_funding_vr_paper": 0.0854,
        "tier0_lending_reserve": 0.7193,
    }
    uplift_d, diag = ap.compute_rebalance_expected_daily_carry_usd(
        actual_w,
        planned_w,
        sleeves,
        gross_equity_usd=250_588.0,
        cfg=cfg,
        tier0_apr_pct=6.78,
    )
    assert uplift_d > 3.0, f"Expected strongly positive daily carry uplift, got {uplift_d} ({diag})"


def test_derisk_blocked_payback_trims_positive_equity_fee_churn_donor(tmp_path: Path) -> None:
    """When payback_hurdle_failed blocks a destination rebalance, an over-target sleeve in fee_churn_warning
    must still be de-risked into Central Treasury reserves even if its cumulative equity is > starting_capital.
    """
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    t0 = 1_795_700_000_000
    hour_ms = 3_600_000

    cx_dir = data_root / "hl_cex_dex_paper"
    cx_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "tick_ms": t0 + i * hour_ms,
                "equity_usd": 100_300.0,
                "tick_costs_usd": 0.0 if i == 0 else 2.0,
            }
            for i in range(96)
        ]
    ).to_parquet(cx_dir / "ticks.parquet", index=False)
    _write_json(
        cx_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_300.0,
            "free_cash_usd": 20_000.0,
            "swept_treasury_usd": 55_000.0,
            "reserve_apr_pct": 6.78,
            "cum_funding_usd": 15.0,
            "cum_idle_yield_usd": 10.0,
            "positions": {"SOL": {"hl_notional_usd": 25_000.0, "live_net_spread_apr_pct": 7.5}},
        },
    )
    for nm in ("hl_xs_funding_shock_paper", "hl_xs_funding_vr_paper", "hl_hip3_paper"):
        _write_json(
            data_root / nm / "state.json",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 52_000.0,
                "margin_locked_usd": 20_000.0,
                "positions": {"BTC": {"notional_usd": 5_000.0, "margin_locked_usd": 20_000.0}},
            },
        )

    t_now = t0 + 96 * hour_ms
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 4 * hour_ms,
            "last_rebalance_ms": t_now - 24 * hour_ms,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "cex_dex_paper": 40_000.0,
                "xs_funding_shock_paper": 12_500.0,
                "xs_funding_vr_paper": 12_500.0,
                "hip3_paper": 0.0,
                "tier0_lending_reserve": 185_000.0,
            },
            "actual_weights": {
                "cex_dex_paper": 0.16,
                "xs_funding_shock_paper": 0.05,
                "xs_funding_vr_paper": 0.05,
                "hip3_paper": 0.0,
                "tier0_lending_reserve": 0.74,
            },
            "target_weights": {
                "cex_dex_paper": 0.0528,
                "xs_funding_shock_paper": 0.0704,
                "xs_funding_vr_paper": 0.0563,
                "hip3_paper": 0.0704,
                "tier0_lending_reserve": 0.7501,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_directional_weight=0.0,
        max_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
        target_reserve_weight=0.75,
        min_healthy_cex_dex_weight=0.04,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=12.0,
        max_rebalance_step_weight=0.06,
        max_rebalance_payback_days=0.01,  # Force payback_hurdle_failed so only derisk_blocked_payback can act
        min_rebalance_gain_to_cost_ratio=500.0,
        target_weight_ewma_alpha=1.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True
    assert st["risk_telemetry"]["rebalance_payback_ok"] is False
    assert "cex_dex_paper" in st["risk_telemetry"]["rebalance_derisk_donors"]
    assert st["actual_weights"]["cex_dex_paper"] <= 0.105


def test_hip3_graduation_and_offcycle_tail_sweep_do_not_wipe_active_7pct_sleeve(tmp_path: Path) -> None:
    """Reproduces the 00:40 UTC hip3_paper 7.21% -> 0% wipeout:
    1. A -1bp post-deploy MTM wiggle ($50,111 vs $50,115 epoch_start, > $50,000 starting_capital) must NOT revoke
       hip3_min_closed_trades graduation.
    2. Even if hip3 target transiently dips to 0% during cooldown 4h after a +6% buy (7.21% actual weight, 6 open
       positions), off-cycle zero_target_tail_sweep must NOT liquidate hip3_paper into tier0_lending_reserve.
    """
    # Part 1: Graduation baseline immunity against post-deploy HWM ratcheting
    h3_info = {
        "active": True,
        "starting_capital_usd": 50_000.0,
        "epoch_start_equity_usd": 50_115.0,
        "equity_usd": 50_111.0,
        "closed_pairs_count": 12,
        "positions_count": 6,
        "deployed_frac": 0.48,
        "apr_pct": 28.7,
        "returns": [0.0005] * 20,
        "returns_dt_hours": [4.0] * 20,
    }
    grad_base = ap._sleeve_graduation_baseline_equity_usd(h3_info, 50_000.0)
    assert grad_base == 50_000.0
    tw = ap.compute_autopilot_target_weights(
        {
            "hip3_paper": h3_info,
            "tier0_lending_reserve": {"active": True, "apr_pct": 6.78, "deployed_frac": 1.0, "returns": []},
            "hlp_savings_reserve": {"active": True, "apr_pct": 4.31, "deployed_frac": 1.0, "returns": []},
        },
        cta_active=False,
        cfg=ap.AutopilotConfig(hip3_min_closed_trades=5, max_hip3_weight=0.10),
    )
    assert tw["hip3_paper"] > 0.02

    # Part 2: Off-cycle cooldown tick 4h after +6% buy must NOT dust-sweep active 7.21% hip3_paper
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    h3_dir = data_root / "hl_hip3_paper"
    _write_json(
        h3_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_112.0,
            "closed_pairs_count": 2,  # Below hip3_min_closed_trades=10 -> target_weights["hip3_paper"] == 0.0
            "positions": {f"xyz:P{i}": {"margin_locked_usd": 4_000.0, "short_notional_usd": 8_000.0} for i in range(6)},
        },
    )
    t_now = 1_796_949_600_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 4 * 3_600_000,
            "last_rebalance_ms": t_now - 4 * 3_600_000,
            "rebalances_count": 1,
            "last_rebalance_deltas": {"hip3_paper": 0.06, "cex_dex_paper": -0.06},
            "sleeve_allocations_usd": {
                "hip3_paper": 18_025.0,  # 7.21%
                "tier0_lending_reserve": 231_975.0,
            },
            "actual_weights": {
                "hip3_paper": 0.0721,
                "tier0_lending_reserve": 0.9279,
            },
            "target_weights": {
                "hip3_paper": 0.0721,
                "tier0_lending_reserve": 0.9279,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_directional_weight=0.0,
        max_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
        hip3_min_closed_trades=10,
        max_hip3_weight=0.10,
        dust_unwind_full_threshold_weight=0.08,
        max_rebalance_step_weight=0.06,
        min_rebalance_interval_hours=12.0,
        rebalance_deadband_pct=5.0,
        target_weight_ewma_alpha=1.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["tail_sweep_usd"] == 0.0
    assert st["sleeve_allocations_usd"]["hip3_paper"] == pytest.approx(18_025.0, rel=1e-2)
    assert st["actual_weights"]["hip3_paper"] == pytest.approx(0.0721, abs=0.002)
    assert st["rebalance_cost_reconciliation_adj_usd"] == pytest.approx(0.0, abs=1e-4)


def test_spot_perp_baseline_floor_carry_passes_30d_roe_hurdle_at_10_95_apr(tmp_path: Path) -> None:
    """Reproduces live BTC/ETH at HyperCore's +10.95% baseline funding floor (ewma24=10.79%, mult=1.10x,
    Tier-0=6.78%, HLP=4.31%, 11 bps ALO RT cost):
    - allow_baseline_floor_carry=True unblocks half_life_ratio<2.5 in scan_spot_perp_opportunities.
    - hurdle_amortization_days=30.0 & locked_roe_buffer_apr_pct=0.75 lowers req_nom to ~9.76% < 10.79%,
      admitting BTC/ETH while still blocking sub-9.5% coins.
    """
    t0 = 1_796_990_000_000
    hour_ms = 3_600_000
    # Stationary +10.95% floor with fast-decaying AR(1) spikes -> demeaned half-life ~ 2.0h (< 2.5x 80h payback)
    floor_r = 10.95 / (spa.HOURS_PER_YEAR * 100.0)
    fh_rates = [floor_r * (1.0 + 0.08 * (0.5 ** (i % 12))) for i in range(168)]
    markets = [
        {
            "base_symbol": "BTC",
            "spot_pair": "@142",
            "spot_token": "UBTC",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 40,
            "spot_mid_px": 46_859.5,
            "perp_mark_px": 46_863.0,
            "perp_oracle_px": 46_883.0,
            "funding_rate_h": floor_r,
            "spot_day_vol_usd": 43_800_000.0,
            "perp_day_vol_usd": 2_724_000_000.0,
            "perp_oi_usd": 1_935_000_000.0,
            "expected_half_life_hours": 3.79,
            "funding_history": fh_rates,
        }
    ]

    def _book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        mid = 46_859.5 if coin_key == "@142" else 46_863.0
        return ([(mid * 0.99995, 50.0)], [(mid * 1.00005, 50.0)])

    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=2,
        min_streak_spacing_hours=0.85,
        hlp_reserve_share=0.0,
        max_hlp_reserve_share=0.05,
        idle_sweep_max_hlp_share=0.0,
        enable_idle_hlp_sweep=True,
        enable_treasury_auto_sweep=True,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.75,
        enable_portfolio_margin=True,
        default_ubtc_collateral_apr_pct=0.0,
        tier0_lending_apr_pct=6.78,
        use_alo_maker_execution=True,
        enforce_alo_maker_fee_floor=True,
        require_capital_adjusted_hurdle=True,
        use_24h_ewma_roe_hurdle=True,
        hurdle_amortization_days=30.0,
        locked_roe_buffer_apr_pct=0.75,
        max_payback_hours=360.0,
        allow_baseline_floor_carry=True,
        enforce_settlement_window=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
    )
    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(4.31, 139_000_000.0),
        now_ms=t0,
    )
    assert len(snap.opportunities) == 1
    assert snap.opportunities[0].eligible is True
    assert snap.opportunities[0].baseline_floor_carry_override is True

    sp_dir = tmp_path / "paper" / "hl_spot_perp_paper"
    spa.run_spot_perp_paper_tick(
        None,
        state_dir=sp_dir,
        cfg=cfg,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(4.31, 139_000_000.0),
        now_ms=t0,
    )
    res2 = spa.run_spot_perp_paper_tick(
        None,
        state_dir=sp_dir,
        cfg=cfg,
        markets=markets,
        book_fetcher=_book,
        hlp_summary=(4.31, 139_000_000.0),
        now_ms=t0 + int(1.0 * hour_ms),
    )
    st2 = res2["state"]
    assert "BTC" in st2["positions"], f"Expected BTC open, rejections={st2.get('recent_gate_rejections')}"
    assert st2["gate_rejections"].get("roe_hurdle", 0) == 0


def test_scheduler_and_dokploy_compose_wire_spot_perp_baseline_carry_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (
        "HL_SPOT_PERP_HURDLE_AMORT_DAYS",
        "HL_SPOT_PERP_LOCKED_ROE_BUFFER_APR",
        "HL_SPOT_PERP_ALLOW_BASELINE_CARRY",
    ):
        monkeypatch.delenv(k, raising=False)

    sp_cmd = build_carry_sleeve_cmd("spot_perp_paper", REPO_ROOT, tmp_path / "paper", python_exe=sys.executable)
    assert sp_cmd[sp_cmd.index("--hurdle-amortization-days") + 1] == "30.0"
    assert sp_cmd[sp_cmd.index("--locked-roe-buffer-apr-pct") + 1] == "0.75"
    assert "--allow-baseline-floor-carry" in sp_cmd
    assert all(s in CARRY_SLEEVE_NAMES for s in ("spot_perp_paper", "cex_dex_paper"))

    dok = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    w_env = dok["services"]["worker"]["environment"]
    assert w_env["HL_SPOT_PERP_ALLOW_BASELINE_CARRY"] == "${HL_SPOT_PERP_ALLOW_BASELINE_CARRY:-true}"
    assert w_env["HL_SPOT_PERP_HLP_RESERVE_SHARE"] == "${HL_SPOT_PERP_HLP_RESERVE_SHARE:-0.0}"
    assert w_env["HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE"] == "${HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE:-0.0}"
    assert w_env["HL_ENABLE_TESTNET_EXECUTION"] == "${HL_ENABLE_TESTNET_EXECUTION:-false}"
    assert any(str(v).endswith(":ro") for v in dok["services"]["backend"]["volumes"])
