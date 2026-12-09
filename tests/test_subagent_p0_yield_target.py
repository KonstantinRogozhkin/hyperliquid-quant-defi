"""Regression tests for P0 XSec universe, Autopilot cold-start ramp, epoch churn guard, and honest yield_target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_autopilot as ap
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.portfolio.bayes_cusum import extract_ticks_parquet_sharpe_stats
from scripts.analytics import run_hl_unified_portfolio_tick as upt
from scripts.analytics import run_hl_xsec_alpha_paper_tick as xsec_cli


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


# --------------------------------------------------------------------------- 1. XSec CLI & Epoch Rebalance


def test_xsec_cli_rl_ensemble_preserves_5m_15bps_defaults_and_honors_explicit_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[xsec.XSecAlphaConfig] = []

    def _fake_run_tick(_client: Any, *, state_dir: Path, cfg: xsec.XSecAlphaConfig, **_kw: Any) -> dict[str, Any]:
        captured.append(cfg)
        return {
            "skipped": False,
            "summary": {
                "equity_usd": 50_000.0,
                "return_pct": 0.0,
                "net_pnl_usd": 0.0,
                "open_positions": 0,
                "gross_leverage": 0.0,
                "net_btc_beta": 0.0,
                "funding_pnl_usd": 0.0,
                "price_pnl_usd": 0.0,
                "costs_usd": 0.0,
                "reserve_yield_usd": 0.0,
                "max_dd_pct": 0.0,
                "rebalance_count": 0,
                "closed_trades_count": 0,
                "win_rate_pct": 0.0,
            },
        }

    monkeypatch.setattr(xsec, "run_xsec_alpha_paper_tick", _fake_run_tick)
    runner = CliRunner()

    # Without explicit --min-oi-usd / --min-day-vol-usd / --max-impact-spread-bps -> keeps 5M / 5M / 15bps
    res_def = runner.invoke(
        xsec_cli.app,
        ["--state-dir", str(tmp_path / "rl_def"), "--rl-ensemble"],
    )
    assert res_def.exit_code == 0, res_def.output
    cfg_def = captured[-1]
    assert cfg_def.use_rl_alpha_ensemble is True
    assert cfg_def.min_oi_usd == pytest.approx(5_000_000.0)
    assert cfg_def.min_day_vol_usd == pytest.approx(5_000_000.0)
    assert cfg_def.max_impact_spread_bps == pytest.approx(15.0)
    assert cfg_def.rebalance_interval_hours == pytest.approx(6.0)
    assert cfg_def.target_gross_leverage == pytest.approx(1.8)

    # Explicit CLI overrides still win cleanly
    res_ov = runner.invoke(
        xsec_cli.app,
        [
            "--state-dir",
            str(tmp_path / "rl_ov"),
            "--rl-ensemble",
            "--min-oi-usd",
            "8000000",
            "--min-day-vol-usd",
            "7000000",
            "--max-impact-spread-bps",
            "18.0",
        ],
    )
    assert res_ov.exit_code == 0, res_ov.output
    cfg_ov = captured[-1]
    assert cfg_ov.min_oi_usd == pytest.approx(8_000_000.0)
    assert cfg_ov.min_day_vol_usd == pytest.approx(7_000_000.0)
    assert cfg_ov.max_impact_spread_bps == pytest.approx(18.0)


def test_xsec_config_hash_upgrade_clears_stale_cooldowns_and_triggers_rebalance(tmp_path: Path) -> None:
    now_ms = 1_796_700_000_000
    state_dir = tmp_path / "hl_xsec_alpha_paper"

    # Seed state with an OLD config_hash, recent last_rebalance_ms (only 1h ago < 6h interval),
    # and a stale stop-loss cooldown on ETH.
    _write_json(
        state_dir / "state.json",
        {
            "schema_version": 1,
            "strategy": "xsec_alpha_paper",
            "starting_capital_usd": 50_000.0,
            "equity_usd": 49_500.0,
            "hwm_equity_usd": 50_000.0,
            "last_tick_ms": now_ms - 3_600_000,
            "last_rebalance_ms": now_ms - 3_600_000,
            "last_idle_accrual_ms": now_ms - 3_600_000,
            "rebalance_count": 3,
            "config_hash": "legacy_10m_hash",
            "stop_loss_cooldowns": {"ETH": now_ms + 4 * 3_600_000},
            "positions": {},
        },
    )

    coins = ["BTC", "ETH", "SOL", "DOGE", "XRP", "NEAR", "ADA", "AVAX", "LINK", "AAVE"]
    live_ctxs = {
        c: {
            "mark_px": 100.0 + idx * 5.0,
            "oracle_px": 100.0 + idx * 5.0,
            "oi_usd": 8_000_000.0,  # passes 5M, would fail 10M
            "day_vol_usd": 8_000_000.0,
            "impact_spread_bps": 13.5,  # passes 15bp, would fail 12bp
            "funding_h": 0.00001 * (1 if idx % 2 == 0 else -1),
        }
        for idx, c in enumerate(coins)
    }
    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}
    n_bars = 200
    for idx, c in enumerate(coins):
        base = 100.0 + idx * 5.0
        bars = []
        funds = []
        for i in range(n_bars):
            t_open = now_ms - (n_bars - i) * 3_600_000
            drift = 1.0 + 0.002 * ((i % 7) - 3) * (1 if idx % 2 == 0 else -1) + 0.0005 * (idx - 5) * (i / n_bars)
            px = base * drift
            bars.append(
                {
                    "t": t_open,
                    "T": t_open + 3_599_999,
                    "o": str(px),
                    "h": str(px * 1.005),
                    "l": str(px * 0.995),
                    "c": str(px),
                    "v": "500000",
                }
            )
            funds.append({"time": t_open, "fundingRate": str(0.00001 * ((i + idx) % 5 - 2))})
        candles_by_coin[c] = bars
        funding_by_coin[c] = funds

    cfg = xsec.XSecAlphaConfig(
        min_oi_usd=5_000_000.0,
        min_day_vol_usd=5_000_000.0,
        max_impact_spread_bps=15.0,
        rebalance_interval_hours=6.0,
        min_active_coins=6,
    )
    res = xsec.run_xsec_alpha_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=live_ctxs,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
    )
    st = res["state"]
    assert res["skipped"] is False
    # Stale cooldown from legacy_10m_hash MUST have been cleared
    assert "ETH" not in (st.get("stop_loss_cooldowns") or {})
    # Config epoch change MUST trigger rebalance immediately despite only 1h elapsed since last_rebalance_ms
    assert int(st["rebalance_count"]) == 4
    assert int(st["last_rebalance_ms"]) == now_ms
    assert int((st.get("last_signal_meta") or {}).get("eligible_count", 0)) == len(coins)


# --------------------------------------------------------------------------- 2. Hash Churn vs Discrete Epoch


def test_epoch_slicer_ignores_per_tick_hash_churn_and_isolates_discrete_upgrade(tmp_path: Path) -> None:
    base_ms = 1_796_600_000_000

    # A. Churning carry sleeve (config_hash flips every tick due to live borrow/FX rates)
    carry_dir = tmp_path / "hl_cex_dex_paper"
    carry_dir.mkdir(parents=True)
    churn_rows = [
        {
            "tick_ms": base_ms + i * 1_800_000,
            "equity_usd": 100_000.0 + i * 2.5,
            "config_hash": f"live_fx_hash_{i % 7}",
        }
        for i in range(30)
    ]
    pd.DataFrame(churn_rows).to_parquet(carry_dir / "ticks.parquet", index=False)
    _write_json(
        carry_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": churn_rows[-1]["equity_usd"],
            "config_hash": churn_rows[-1]["config_hash"],
        },
    )

    df_in = pd.read_parquet(carry_dir / "ticks.parquet")
    sliced = ap._slice_current_config_epoch(df_in, carry_dir)
    assert len(sliced) == 30  # full history preserved!

    sh_carry, n_carry = extract_ticks_parquet_sharpe_stats(carry_dir / "ticks.parquet")
    assert sh_carry is not None and sh_carry > 0.0
    assert n_carry >= 10.0

    # B. Discrete upgrade sleeve (10 old ticks + 1 new tick + 10 losing old trades in trades.parquet)
    xs_dir = tmp_path / "hl_xsec_alpha_paper"
    xs_dir.mkdir(parents=True)
    up_rows = [
        {"ts_ms": base_ms + i * 3_600_000, "equity_usd": 50_000.0 - i * 150.0, "config_hash": "old_rev_hash"}
        for i in range(10)
    ] + [
        {"ts_ms": base_ms + 10 * 3_600_000, "equity_usd": 48_500.0, "config_hash": "new_rl_hash"}
    ]
    pd.DataFrame(up_rows).to_parquet(xs_dir / "ticks.parquet", index=False)
    pd.DataFrame(
        [{"ts_ms": base_ms + i * 3_600_000, "ret_bps": -80.0} for i in range(10)]
    ).to_parquet(xs_dir / "trades.parquet", index=False)
    _write_json(
        xs_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 48_500.0,
            "config_hash": "new_rl_hash",
            "closed_trades_count": 10,
        },
    )

    sliced_xs = ap._slice_current_config_epoch(pd.read_parquet(xs_dir / "ticks.parquet"), xs_dir)
    assert len(sliced_xs) == 1  # discrete epoch isolated cleanly

    # Must NOT leak old pre-RL trades or pre-RL equity drawdown into EB Sharpe
    sh_xs, n_xs = extract_ticks_parquet_sharpe_stats(xs_dir / "ticks.parquet")
    assert sh_xs is None
    assert n_xs == 0.0


# --------------------------------------------------------------------------- 3. Autopilot Cold-Start Ramp & Scoped Cooldown


def test_autopilot_cold_start_policy_floor_ramp_and_scoped_remediation_cooldown(tmp_path: Path) -> None:
    now_ms = 1_796_700_000_000
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"

    # Healthy Yield Stack at 12.5% APR (above Tier-0 6.5%)
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"hyperlend_usdc_apy_pct": 6.5, "hyperlend_usdc_tvl_usd": 20_000_000.0},
            "strategies": [
                {
                    "name": "Liminal Basis (LIMUSD, Unlevered)",
                    "rate_type": "Floating",
                    "net_deposit_apr_pct": 12.5,
                    "liq_buffer_pct": 100.0,
                    "allocatable": True,
                },
                {
                    "name": "Felix feUSD Stability",
                    "rate_type": "Floating",
                    "net_deposit_apr_pct": 12.5,
                    "liq_buffer_pct": 100.0,
                    "allocatable": True,
                },
            ],
        },
    )
    # Healthy active cex_dex_paper with churning live config_hash (30 ticks)
    cxd_rows = [
        {"tick_ms": now_ms - (30 - i) * 3_600_000, "equity_usd": 100_000.0 + i * 15.0, "config_hash": f"fx_{i}"}
        for i in range(30)
    ]
    (data_root / "hl_cex_dex_paper").mkdir(parents=True)
    pd.DataFrame(cxd_rows).to_parquet(data_root / "hl_cex_dex_paper" / "ticks.parquet", index=False)
    _write_json(
        data_root / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": cxd_rows[-1]["equity_usd"],
            "config_hash": cxd_rows[-1]["config_hash"],
            "positions": {"BTC": {"hl_notional_usd": 45_000.0, "live_spread_apr_pct": 42.0}},
            "closed_pairs_count": 15,
            "payback_achieved_count": 14,
        },
    )
    # Freshly upgraded xsec_alpha_paper (new config_hash epoch with 1 tick, healthy, active positions)
    (data_root / "hl_xsec_alpha_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 3 * 3_600_000, "equity_usd": 50_000.0, "config_hash": "old_h"},
            {"ts_ms": now_ms - 3_600_000, "equity_usd": 48_500.0, "config_hash": "old_h"},
            {"ts_ms": now_ms - 600_000, "equity_usd": 48_500.0, "config_hash": "new_rl_h"},
        ]
    ).to_parquet(data_root / "hl_xsec_alpha_paper" / "ticks.parquet", index=False)
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 48_500.0,
            "margin_locked_usd": 28_000.0,
            "swept_treasury_usd": 20_500.0,
            "gross_notional_usd": 84_000.0,
            "gross_leverage": 1.73,
            "config_hash": "new_rl_h",
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 15_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -15_000.0},
            },
        },
    )

    # Seed Autopilot state with xsec_alpha_paper stuck at 0.0% actual while target is 18.0%
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": now_ms - 3_600_000,
            "last_rebalance_ms": now_ms - 8 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 8 * 3_600_000,
            "rebalances_count": 1,
            "actual_weights": {
                "cex_dex_paper": 0.19,
                "xsec_alpha_paper": 0.0,
                "hyperevm_yield_stack": 0.40,
                "tier0_lending_reserve": 0.41,
            },
            "target_weights": {
                "cex_dex_paper": 0.24,
                "xsec_alpha_paper": 0.18,
                "hyperevm_yield_stack": 0.40,
                "tier0_lending_reserve": 0.18,
            },
            "sleeve_allocations_usd": {
                "cex_dex_paper": 47_500.0,
                "xsec_alpha_paper": 0.0,
                "hyperevm_yield_stack": 100_000.0,
                "tier0_lending_reserve": 102_500.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )

    cfg = ap.AutopilotConfig(
        max_directional_weight=0.0,
        min_rebalance_interval_hours=6.0,
        max_rebalance_step_weight=0.10,
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=10.0,
        target_weight_ewma_alpha=0.45,
        min_healthy_cex_dex_weight=0.24,
        min_xsec_alpha_weight=0.18,
        max_xsec_alpha_weight=0.25,
        max_yield_stack_weight=0.50,
        max_single_protocol_yield_stack_weight=0.25,
        max_tier0_reserve_weight=0.15,
        min_lookthrough_tier0_weight=0.15,
        min_tier0_lockup_floor_weight=0.05,
        enable_uncertainty_adjusted_payback=True,
        enable_policy_floor_fast_path=True,
        enable_scoped_cap_remediation=True,
        use_sleeve_maker_rebalance_costs=True,
        min_rebalance_gain_to_cost_ratio=3.0,
    )
    res = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=now_ms,
        daily_closes={},
    )
    st = res["state"]
    rt = st["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is True
    assert rt["rebalance_payback_ok"] is True
    # Controlled ramp: moves off 0.0% up to step cap (10%), NOT stuck at 0.0%
    assert st["actual_weights"]["xsec_alpha_paper"] == pytest.approx(0.10, abs=0.005)
    assert st["actual_weights"]["cex_dex_paper"] >= 0.23

    # Now test scoped soft_cap_breach remediation during cooldown preserves last_rebalance_ms
    ap_dir_sc = tmp_path / "ap_scoped"
    t_prev_rebal = now_ms - 2 * 3_600_000  # 2h ago (< 6h cooldown)
    _write_json(
        ap_dir_sc / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": now_ms - 1_800_000,
            "last_rebalance_ms": t_prev_rebal,
            "last_rebalance_ts_ms": t_prev_rebal,
            "rebalances_count": 2,
            "actual_weights": {
                "crisis_cta": 0.12,  # breaches 0.05 cap -> triggers scoped soft_cap_breach
                "cex_dex_paper": 0.24,
                "xsec_alpha_paper": 0.0,
                "tier0_lending_reserve": 0.64,
            },
            "target_weights": {
                "crisis_cta": 0.05,
                "cex_dex_paper": 0.24,
                "xsec_alpha_paper": 0.18,
                "tier0_lending_reserve": 0.53,
            },
            "sleeve_allocations_usd": {
                "crisis_cta": 30_000.0,
                "cex_dex_paper": 60_000.0,
                "xsec_alpha_paper": 0.0,
                "tier0_lending_reserve": 160_000.0,
            },
            "cta_state": {"weights": {"BTC": -0.5}, "last_closes": {"BTC": 90_000.0}},
        },
    )
    cfg_sc = ap.AutopilotConfig(
        max_directional_weight=0.05,
        min_rebalance_interval_hours=6.0,
        enable_scoped_cap_remediation=True,
        min_xsec_alpha_weight=0.18,
        min_healthy_cex_dex_weight=0.24,
        max_tier0_reserve_weight=0.50,
        min_lookthrough_tier0_weight=0.15,
    )
    res_sc = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=ap_dir_sc,
        cfg=cfg_sc,
        now_ms=now_ms,
        daily_closes={"BTC": [90_000.0] * 45},
    )
    st_sc = res_sc["state"]
    assert st_sc["rebalances_count"] == 3
    assert st_sc["actual_weights"]["crisis_cta"] <= 0.05 + 1e-4
    # Scoped single-sleeve cap cut MUST preserve last_rebalance_ms so cooldown isn't reset for unrelated sleeves!
    assert st_sc["last_rebalance_ms"] == t_prev_rebal


# --------------------------------------------------------------------------- 4. UnifiedPortfolio Yield Target & Signals


def test_unified_portfolio_yield_target_epoch_signal_apr_subday_guard_and_margin_yield(tmp_path: Path) -> None:
    now_ms = 1_796_700_000_000
    paper = tmp_path / "paper"

    # 1. Freshly upgraded xsec_alpha_paper (1 tick in new RL epoch, live alpha_bps_by_coin)
    (paper / "hl_xsec_alpha_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 3 * 3_600_000, "equity_usd": 50_000.0, "config_hash": "old_h"},
            {"ts_ms": now_ms - 3_600_000, "equity_usd": 48_300.0, "config_hash": "old_h"},
            {"ts_ms": now_ms - 600_000, "equity_usd": 48_300.0, "config_hash": "new_rl_h"},
        ]
    ).to_parquet(paper / "hl_xsec_alpha_paper" / "ticks.parquet", index=False)
    _write_json(
        paper / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 48_300.0,
            "config_hash": "new_rl_h",
            "closed_trades_count": 10,
            "last_signal_meta": {
                "used_rl_alpha_ensemble": True,
                "alpha_bps_by_coin": {"ETH": 28.0, "SOL": -26.0},
            },
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 20_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -20_000.0},
            },
        },
    )

    # 2. Overall-profitable XS sleeve with a 6h sub-day intraday dip after a minor config_hash update
    (paper / "hl_xs_funding_vr_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 24 * 3_600_000, "equity_usd": 50_000.0, "config_hash": "h_prev"},
            {"ts_ms": now_ms - 6 * 3_600_000, "equity_usd": 50_400.0, "config_hash": "h_cur"},
            {"ts_ms": now_ms - 3_600_000, "equity_usd": 50_220.0, "config_hash": "h_cur"},
        ]
    ).to_parquet(paper / "hl_xs_funding_vr_paper" / "ticks.parquet", index=False)
    _write_json(
        paper / "hl_xs_funding_vr_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_220.0,
            "config_hash": "h_cur",
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 12_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -12_000.0},
            },
        },
    )

    # 3. Genuinely losing XS sleeve (underwater both overall and in new epoch) -> MUST stay negative!
    (paper / "hl_xs_clv_pressure_paper").mkdir(parents=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 24 * 3_600_000, "equity_usd": 50_000.0, "config_hash": "clv_old"},
            {"ts_ms": now_ms - 6 * 3_600_000, "equity_usd": 49_900.0, "config_hash": "clv_cur"},
            {"ts_ms": now_ms - 3_600_000, "equity_usd": 49_400.0, "config_hash": "clv_cur"},
        ]
    ).to_parquet(paper / "hl_xs_clv_pressure_paper" / "ticks.parquet", index=False)
    _write_json(
        paper / "hl_xs_clv_pressure_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 49_400.0,
            "config_hash": "clv_cur",
            "positions": {"ETH": {"coin": "ETH", "signed_notional_usd": 5_000.0}},
        },
    )

    # 4. Autopilot state with profitable Crisis-CTA history & yield-bearing margin collateral enabled
    _write_json(
        paper / "hl_autopilot" / "state.json",
        {
            "equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "sleeve_allocations_usd": {
                "xsec_alpha_paper": 25_000.0,
                "xs_funding_vr_paper": 30_000.0,
                "xs_clv_pressure_paper": 1_000.0,
                "crisis_cta": 10_000.0,
            },
            "target_weights": {
                "xsec_alpha_paper": 0.18,
                "xs_funding_vr_paper": 0.12,
                "xs_clv_pressure_paper": 0.004,
                "crisis_cta": 0.04,
            },
            "cta_state": {
                "return_history": [
                    {"dt_h": 12.0, "ret": 0.004},
                    {"dt_h": 12.0, "ret": 0.003},
                ]
            },
            "risk_telemetry": {
                "capital_efficiency": {
                    "yield_bearing_margin_enabled": True,
                    "blended_margin_yield_apr_pct": 4.2,
                }
            },
        },
    )

    # Check intent extraction picks up real alpha_bps_by_coin & 6h horizon
    raw_intents = upt.collect_strategy_target_intents(paper, now_ms=now_ms)
    xs_eth = [it for it in raw_intents if it.strategy_id == "hl_xsec_alpha_paper" and it.symbol == "ETH"][0]
    assert xs_eth.alpha_bps == pytest.approx(28.0)
    assert xs_eth.horizon_hours == pytest.approx(6.0)

    # Check yield_target sleeve inputs
    sw, sapr, neg = upt._extract_yield_target_sleeve_inputs(
        paper,
        {
            "hl_xsec_alpha_paper": {"ETH": 10_000.0, "SOL": -10_000.0},
            "hl_xs_funding_vr_paper": {"ETH": 7_200.0, "SOL": -7_200.0},
            "hl_xs_clv_pressure_paper": {"ETH": 100.0},
        },
        250_000.0,
        now_ms=now_ms,
    )
    assert "hl_xsec_alpha_paper" not in neg
    assert sapr["hl_xsec_alpha_paper"] > 10.0  # calibrated from alpha_bps_by_coin, NOT 0.0%
    assert "hl_xs_funding_vr_paper" not in neg
    assert sapr["hl_xs_funding_vr_paper"] > 0.0  # overall profitable, NOT -4.5% sub-day noise
    assert "hl_xs_clv_pressure_paper" in neg
    assert sapr["hl_xs_clv_pressure_paper"] < 0.0  # genuinely underwater -> stays negative!
    assert sapr["crisis_cta"] > 0.0  # realized from cta_state.return_history

    # End-to-end UnifiedPortfolio tick preserves exact additive bridge & neutral EB prior for new RL epoch
    state = upt.run_unified_portfolio_tick(paper, equity_usd=250_000.0, now_ms=now_ms)
    eb_xs = state["smart_autopilot"]["empirical_bayes"]["hl_xsec_alpha_paper"]
    assert eb_xs["n_eff_trades"] == 0.0
    assert eb_xs["confidence_scale"] == pytest.approx(1.0)

    yt = state["yield_target"]
    additive = (
        yt["baseline_sleeve_apy_pct"]
        + yt["yield_stack_contribution_apy_pct"]
        + yt["idle_floor_reallocation_gain_apy_pct"]
        + yt["cross_sleeve_netting_savings_apy_pct"]
        + yt["stress_alpha_gain_apy_pct"]
    )
    assert yt["current_expected_net_apy_pct"] == pytest.approx(additive, abs=1e-3)
