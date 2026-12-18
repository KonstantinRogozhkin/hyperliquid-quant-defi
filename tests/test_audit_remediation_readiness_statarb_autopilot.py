from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

from hl_quant import hl_analytics_risk as risk
from hl_quant import hl_autopilot as ap
from hl_quant import hl_portfolio_netting as netting
from hl_quant import hl_stat_arb_paper as sa

SCRIPTS_ANALYTICS = Path(__file__).resolve().parents[1] / "scripts" / "analytics"
if str(SCRIPTS_ANALYTICS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ANALYTICS))

import run_hl_stat_arb_paper_tick as sa_cli  # noqa: E402


# ---------------------------------------------------------------------------
# Problem #2: Readiness Scoring (Payback, Neutrality, Boros/MicroAlpha)
# ---------------------------------------------------------------------------


def test_readiness_stat_arb_payback_and_neutrality_from_positions(tmp_path: Path) -> None:
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "cum_pair_pnl_usd": 600.0,
                "cum_funding_usd": 50.0,
                "cum_idle_yield_usd": 150.0,
                "cum_costs_usd": 200.0,  # gross_gain = 800 -> 4.0x coverage -> payback=100, cyr=0.25 (no exec penalty)
                "positions": {
                    "ETH/BTC": {
                        "coin_a": "ETH",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 12_000.0,
                        "notional_b_usd": 12_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    row = {
        "id": "stat_arb_paper",
        "days_tracked": 10,
        "sharpe_net": 1.2,
        "max_dd_net_pct": 1.5,
        "share_price_net": 1.006,
    }
    rd, _ = risk.compute_strategy_readiness_and_capacity(tmp_path, row)
    assert rd["axes"]["payback"] == 100.0
    assert rd["axes"]["execution"] == 100.0
    assert rd["axes"]["neutrality"] == 100.0

    # Regression (PR #99 review Finding 4): cum_funding_usd is already inside cum_pair_pnl_usd
    # and MUST NOT be counted a second time (100 / 100 = 1.0x -> payback 50.0, not 100.0).
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "cum_pair_pnl_usd": 100.0,
                "cum_funding_usd": 200.0,
                "cum_idle_yield_usd": 0.0,
                "cum_costs_usd": 100.0,
                "positions": {},
            }
        ),
        encoding="utf-8",
    )
    rd_no_double, _ = risk.compute_strategy_readiness_and_capacity(tmp_path, row)
    assert rd_no_double["axes"]["payback"] == 50.0


def test_stat_arb_runner_reads_lending_rate_from_yield_stack_snapshot(tmp_path: Path) -> None:
    (tmp_path / "hl_hyperevm_defi").mkdir(parents=True)
    (tmp_path / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"observed_at_ms": 1_700_000_000_000, "vaults": []}),
        encoding="utf-8",
    )
    (tmp_path / "hl_hyperevm_yield_stack").mkdir(parents=True)
    (tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "morpho_feusd_apy_pct": 9.45,
                    "morpho_feusd_tvl_usd": 2_500_000.0,
                    "hyperlend_usdc_apy_pct": 8.10,
                    "hyperlend_usdc_tvl_usd": 3_000_000.0,
                }
            }
        ),
        encoding="utf-8",
    )
    assert sa_cli._resolve_live_tier0_apr_pct(tmp_path) == pytest.approx(9.45)


def test_readiness_stat_arb_blends_ex_ante_beta_btc(tmp_path: Path) -> None:
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "ex_ante_beta_btc": 0.25,  # _linear_score(0.25, 0.10, 0.40, invert=True) == 50.0
                "positions": {},
            }
        ),
        encoding="utf-8",
    )
    row = {"id": "stat_arb_paper", "days_tracked": 5, "sharpe_net": None, "max_dd_net_pct": 0.5}
    rd, _ = risk.compute_strategy_readiness_and_capacity(tmp_path, row)
    assert rd["axes"]["neutrality"] == 50.0


def test_readiness_boros_and_micro_alpha_state_map_payback(tmp_path: Path) -> None:
    (tmp_path / "hl_boros_paper").mkdir(parents=True)
    (tmp_path / "hl_boros_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "cum_funding_usd": 300.0,
                "cum_mtm_usd": 150.0,
                "cum_costs_usd": 150.0,  # 3.0x > 1.5 -> payback=100.0
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_micro_alpha_paper").mkdir(parents=True)
    (tmp_path / "hl_micro_alpha_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "cum_funding_usd": 100.0,
                "cum_bounce_pnl_usd": 200.0,
                "cum_costs_usd": 100.0,  # 3.0x > 1.5 -> payback=100.0
            }
        ),
        encoding="utf-8",
    )
    rd_b, _ = risk.compute_strategy_readiness_and_capacity(
        tmp_path, {"id": "boros_paper", "days_tracked": 7, "sharpe_net": 1.0, "max_dd_net_pct": 1.0}
    )
    rd_m, _ = risk.compute_strategy_readiness_and_capacity(
        tmp_path, {"id": "micro_alpha_paper", "days_tracked": 7, "sharpe_net": 1.0, "max_dd_net_pct": 1.0}
    )
    assert rd_b["axes"]["payback"] == 100.0
    assert rd_m["axes"]["payback"] == 100.0


# ---------------------------------------------------------------------------
# Problem #2: Stat-Arb Universe, Drift Filter, Telemetry & Live Tier-0 APR
# ---------------------------------------------------------------------------


def test_stat_arb_default_pairs_excludes_hype_sol() -> None:
    assert ("HYPE", "SOL") not in sa.DEFAULT_PAIRS
    assert ("SOL", "HYPE") not in sa.DEFAULT_PAIRS


def test_stat_arb_drift_divergence_filter_and_telemetry(tmp_path: Path) -> None:
    # 72 hourly bars: leg A rallies +30% over 71h (~3700% ann), leg B flat -> drift divergence >> 50%
    n = 72
    a_series = [100.0 * math.exp(0.003 * i) for i in range(n - 1)] + [100.0 * math.exp(0.003 * (n - 1)) * 1.08]
    b_series = [100.0 for _ in range(n)]
    btc_series = [50_000.0 * (1.0 + 0.0005 * (i % 5)) for i in range(n)]

    cfg = sa.StatArbPaperConfig(
        lookback_bars=60,
        entry_z=1.5,
        max_entry_z=0.0,
        max_drift_divergence_ann_pct=50.0,
        enable_stationarity_filter=False,
        min_tp_cost_mult=0.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa",
        cfg=cfg,
        now_ms=1_700_000_000_000,
        pairs=(("AAA", "BBB"),),
        candle_closes={"AAA": a_series, "BBB": b_series, "BTC": btc_series},
        live_marks={"AAA": a_series[-1], "BBB": b_series[-1], "BTC": btc_series[-1]},
        funding_rates_h={"AAA": 0.0, "BBB": 0.0, "BTC": 0.0},
    )
    st = res["state"]
    assert len(st["positions"]) == 0
    assert any("drift_diff=" in str(r.get("detail") or "") for r in st.get("recent_gate_rejections") or [])
    assert "net_delta_pct" in st and "ex_ante_beta_btc" in st
    assert st["net_delta_pct"] == 0.0
    assert st["ex_ante_beta_btc"] == 0.0
    assert st["risk_telemetry"]["net_delta_pct"] == 0.0
    assert st["risk_telemetry"]["ex_ante_beta_btc"] == 0.0


def test_stat_arb_cli_live_tier0_apr_resolution(tmp_path: Path) -> None:
    assert sa_cli._resolve_live_tier0_apr_pct(tmp_path, fallback=11.24) == 11.24
    defi_dir = tmp_path / "hl_hyperevm_defi"
    defi_dir.mkdir(parents=True)
    (defi_dir / "snapshot.json").write_text(
        json.dumps({"inputs": {"morpho_feusd_apy_pct": 9.85, "hyperlend_usdc_apy_pct": 12.40}}),
        encoding="utf-8",
    )
    assert sa_cli._resolve_live_tier0_apr_pct(tmp_path, fallback=11.24) == 12.4


# ---------------------------------------------------------------------------
# Problems #5 & #8: Autopilot Tail Sweep, Mgmt Fee, CTA Yield, HLP 15%, Netting
# ---------------------------------------------------------------------------


def _seed_minimal_autopilot_data(data_root: Path, *, tier0_apr: float = 10.0, hlp_apr: float = 8.0) -> None:
    ys_dir = data_root / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True, exist_ok=True)
    (ys_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "hlp_apr_pct": hlp_apr,
                    "morpho_feusd_apy_pct": tier0_apr,
                    "morpho_feusd_tvl_usd": 5_000_000.0,
                },
                "strategies": [],
            }
        ),
        encoding="utf-8",
    )


def test_autopilot_zero_target_tail_sweep_bypasses_deadband(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    state_dir.mkdir(parents=True, exist_ok=True)
    _seed_minimal_autopilot_data(data_root, tier0_apr=10.0, hlp_apr=12.0)

    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    # Seed prior state with 1.5% in hyperevm_yield_stack (under 10% deadband, >= 0.5% tail threshold)
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "pre_perf_net_equity_usd": 100_000.0,
                "hwm_net_share_price": 1.0,
                "last_tick_ms": t0,
                "last_rebalance_ms": t0,
                "sleeve_allocations_usd": {
                    "tier0_lending_reserve": 98_500.0,
                    "hyperevm_yield_stack": 1_500.0,
                },
                "actual_weights": {
                    "tier0_lending_reserve": 0.985,
                    "hyperevm_yield_stack": 0.015,
                },
                "target_weights": {
                    "tier0_lending_reserve": 1.0,
                    "hyperevm_yield_stack": 0.0,
                },
                "cta_state": {},
            }
        ),
        encoding="utf-8",
    )

    cfg = ap.AutopilotConfig(
        yield_stack_rebalance_cost_bps=0.0,  # legacy free stack leg: this test pins other rebalance logic
        starting_capital_usd=100_000.0,
        max_yield_stack_weight=0.0,
        rebalance_deadband_pct=10.0,
        rebalance_l1_deadband_pct=10.0,
        min_rebalance_interval_hours=72.0,
        target_weight_ewma_alpha=1.0,
    )
    closes = {"BTC": [50_000.0] * 40, "ETH": [3_000.0] * 40}
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes=closes,
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is False
    assert st["risk_telemetry"]["tail_sweep_usd"] == pytest.approx(1_500.0, abs=1.0)
    assert st["sleeve_allocations_usd"]["hyperevm_yield_stack"] == 0.0
    assert st["actual_weights"]["hyperevm_yield_stack"] == 0.0
    assert st["cum_rebalance_cost_usd"] == 0.0


def test_autopilot_mgmt_fee_excludes_passive_reserves_when_disabled(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_minimal_autopilot_data(data_root, tier0_apr=0.0)
    t0 = 1_700_000_000_000
    t1 = t0 + 24 * 3_600_000  # 24h accrual

    for flag, expected_fee_positive in ((True, True), (False, False)):
        sdir = data_root / f"ap_{flag}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 100_000.0,
                    "gross_equity_usd": 100_000.0,
                    "net_equity_usd": 100_000.0,
                    "pre_perf_net_equity_usd": 100_000.0,
                    "hwm_net_share_price": 1.0,
                    "last_tick_ms": t0,
                    "last_rebalance_ms": t0,
                    "sleeve_allocations_usd": {
                        "tier0_lending_reserve": 90_000.0,
                        "hlp_savings_reserve": 10_000.0,
                    },
                    "actual_weights": {
                        "tier0_lending_reserve": 0.90,
                        "hlp_savings_reserve": 0.10,
                    },
                    "cta_state": {},
                }
            ),
            encoding="utf-8",
        )
        cfg = ap.AutopilotConfig(
            starting_capital_usd=100_000.0,
            default_hlp_apr_pct=0.0,
            default_tier0_lending_apr_pct=0.0,
            mgmt_fee_annual_pct=1.0,
            charge_mgmt_fee_on_passive_reserves=flag,
            rebalance_deadband_pct=99.0,
            rebalance_l1_deadband_pct=99.0,
        )
        res = ap.run_autopilot_tick(
            data_root=data_root,
            state_dir=sdir,
            cfg=cfg,
            now_ms=t1,
            daily_closes={"BTC": [50_000.0] * 40},
        )
        fee = res["state"]["cum_mgmt_fee_usd"]
        if expected_fee_positive:
            assert fee > 0.0
        else:
            assert fee == 0.0


def test_autopilot_cta_collateral_yield_and_hlp_15_cap(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    state_dir.mkdir(parents=True, exist_ok=True)
    _seed_minimal_autopilot_data(data_root, tier0_apr=10.0, hlp_apr=12.0)

    t0 = 1_700_000_000_000
    t1 = t0 + 24 * 3_600_000
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "pre_perf_net_equity_usd": 100_000.0,
                "hwm_net_share_price": 1.0,
                "last_tick_ms": t0,
                "last_rebalance_ms": t0,
                "sleeve_allocations_usd": {
                    "tier0_lending_reserve": 95_000.0,
                    "crisis_cta": 5_000.0,
                },
                "actual_weights": {
                    "tier0_lending_reserve": 0.95,
                    "crisis_cta": 0.05,
                },
                "cta_state": {
                    "weights": {"BTC": 0.5},  # 0.5x gross -> 0.5 * 0.20 = 0.10 margin -> 0.90 idle share
                    "positions_qty": {"BTC": 0.05},
                    "last_closes": {"BTC": 50_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        enable_cta_collateral_yield=True,
        cta_margin_requirement_ratio=0.20,
        cta_max_idle_collateral_share=0.90,
        unhedged_hlp_reserve_cap=0.15,
        max_hlp_reserve_weight=0.20,
        target_hlp_reserve_weight=0.15,
        rebalance_deadband_pct=99.0,
        rebalance_l1_deadband_pct=99.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [50_000.0] * 40},
    )
    st = res["state"]
    # CTA collateral yield: 5000 * 0.90 * (10% / 8760) * 24 ~= 1.2329 USD
    assert st["cta_state"]["cum_collateral_yield_usd"] == pytest.approx(1.2329, abs=0.05)
    # Unhedged HLP cap raised to 15% even without hl_hlp_hedge/snapshot.json
    assert st["target_weights"]["hlp_savings_reserve"] <= 0.15 + 1e-4
    assert st["target_weights"]["hlp_savings_reserve"] > 0.10


def test_portfolio_netting_extracts_all_six_sleeves_with_canon_coin(tmp_path: Path) -> None:
    for d in ("hl_spot_perp_paper", "hl_cross_dex_paper", "hl_cex_dex_paper", "hl_stat_arb_paper", "hl_micro_alpha_paper"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100.0, "positions": {"kPEPE": {"perp_notional_usd": 50.0}}}), encoding="utf-8"
    )
    (tmp_path / "hl_cross_dex_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100.0, "positions": {"eth": {"direction": "long hl", "hl_notional_usd": 40.0}}}),
        encoding="utf-8",
    )
    (tmp_path / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100.0, "positions": {"btc": {"direction": "short hl", "hl_notional_usd": 30.0}}}),
        encoding="utf-8",
    )
    (tmp_path / "hl_stat_arb_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100.0,
                "positions": {
                    "ETH/BTC": {"coin_a": "eth", "coin_b": "btc", "sign_a": 1.0, "notional_a_usd": 20.0, "notional_b_usd": 20.0}
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_micro_alpha_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100.0, "positions": {"kPEPE": {"coin": "kPEPE", "side": "long", "notional_usd": 25.0}}}),
        encoding="utf-8",
    )
    ap_state = {
        "sleeve_allocations_usd": {
            "crisis_cta": 200.0,
            "spot_perp_paper": 200.0,
            "cross_dex_paper": 200.0,
            "cex_dex_paper": 200.0,
            "stat_arb_paper": 200.0,
            "micro_alpha_paper": 200.0,
        },
        "cta_state": {"weights": {"btc": 0.25}},
    }
    snap = netting.build_autopilot_netting_snapshot(tmp_path, ap_state, now_ms=1_700_000_000_000)
    by_coin = {r["coin"]: r for r in snap["per_coin"]}
    assert by_coin["BTC"]["sleeves"] == {
        "crisis_cta": 50.0,
        "cex_dex_paper": -60.0,
        "stat_arb_paper": -40.0,
    }
    assert by_coin["ETH"]["sleeves"] == {"cross_dex_paper": 80.0, "stat_arb_paper": 40.0}
    assert by_coin["kPEPE"]["sleeves"] == {"spot_perp_paper": -100.0, "micro_alpha_paper": 50.0}
