"""Regression tests for PR #126: Crisis-CTA v2, HLP TVL denominator, Autopilot carry & fee fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant import hl_hlp_delta_hedge as hdh
from hl_quant import hl_payback as pb
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_autopilot_tick as ap_cli


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_hlp_delta_hedge_uses_vault_tvl_denominator(tmp_path: Path) -> None:
    """vaultDetails TVL ($150M) must be used instead of 3x-smaller clearinghouse equity ($50M)."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {"sleeve_allocations_usd": {"hlp_savings_reserve": 30_000.0}},
    )
    child_a = "0x" + "1" * 40

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "vaultDetails":
            return httpx.Response(
                200,
                json={
                    "relationship": {"type": "parent", "data": {"childAddresses": [child_a]}},
                    "portfolio": [
                        ["day", {"accountValueHistory": [[1_796_000_000_000, "150000000.0"]]}],
                        ["allTime", {"accountValueHistory": [[1_796_000_000_000, "150000000.0"]]}],
                    ],
                },
            )
        if body.get("type") == "clearinghouseState":
            if body.get("user") == hdh.HLP_VAULT_ADDRESS:
                return httpx.Response(200, json={"marginSummary": {"accountValue": "10000000"}, "assetPositions": []})
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": "40000000"},
                    "assetPositions": [
                        {"position": {"coin": "BTC", "szi": "50", "positionValue": "4500000", "entryPx": "90000"}}
                    ],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = hdh.run_hlp_delta_hedge_tick(client, data_root=tmp_path, now_ms=1_796_500_000_000)

    assert rep["hlp_clearinghouse_equity_usd"] == pytest.approx(50_000_000.0)
    assert rep["hlp_vault_tvl_usd"] == pytest.approx(150_000_000.0)
    assert rep["hlp_equity_usd"] == pytest.approx(150_000_000.0)
    # $4.5M / $150M = 3.0% (NOT $4.5M / $50M = 9.0% which falsely tripped Autopilot's 5% HLP clamp!)
    assert rep["hlp_net_directional_pct"] == pytest.approx(3.0, abs=0.01)


def test_cta_v2_cov_vol_target_donchian_chandelier_and_paxg_exemption() -> None:
    rng = np.random.default_rng(7)
    n = 60
    # 1. Low-vol downtrend (~15% ann vol): PAXG exempt from cta_short_min_ann_vol=0.35, BTC rejected
    paxg_down = [2500.0 * (0.996 ** i) * (1.0 + 0.005 * ((-1) ** i)) for i in range(n)]
    btc_low_down = [90_000.0 * (0.996 ** i) * (1.0 + 0.005 * ((-1) ** i)) for i in range(n)]
    cfg_ex = ap.AutopilotConfig(
        cta_short_min_ann_vol=0.35,
        cta_short_confirm_z=-0.5,
        enable_cta_donchian_blend=True,
    )
    snap_ex = ap.compute_crisis_cta_weights({"PAXG": paxg_down, "BTC": btc_low_down}, cfg=cfg_ex)
    assert snap_ex["assets"]["BTC"]["short_unconfirmed"] is True
    assert snap_ex["weights"].get("BTC", 0.0) == 0.0
    assert snap_ex["assets"]["PAXG"]["short_unconfirmed"] is False
    assert snap_ex["weights"].get("PAXG", 0.0) < 0.0
    assert snap_ex["assets"]["PAXG"]["donchian_signal"] == pytest.approx(-1.0)

    # 2. Covariance-adjusted vol-targeting on correlated multi-coin downtrend
    common_sh = rng.normal(-0.008, 0.025, size=n)
    closes_multi: dict[str, list[float]] = {}
    for _idx, coin in enumerate(("BTC", "ETH", "SOL", "HYPE", "LINK", "AAVE")):
        idio = rng.normal(0.0, 0.008, size=n)
        rets = common_sh + idio
        closes_multi[coin] = list(100.0 * np.exp(np.cumsum(rets)))
    cfg_vt = ap.AutopilotConfig(
        cta_target_ann_vol=0.15,
        enable_cta_cov_vol_target=True,
        enable_cta_donchian_blend=True,
        cta_chandelier_atr_mult=3.0,
    )
    snap_vt = ap.compute_crisis_cta_weights(closes_multi, cfg=cfg_vt)
    assert snap_vt["cov_vol_target_applied"] is True
    assert snap_vt["ex_ante_port_ann_vol_pct"] is not None
    assert snap_vt["gross_leverage"] <= cfg_vt.cta_max_leverage + 1e-6

    # 3. Symmetric Chandelier ATR stop exits BOTH reversing longs (from long_peaks) and reversing shorts (from short_troughs)
    up_series = [100.0 * (1.007 ** i) for i in range(n)]
    down_series = [100.0 * (0.993 ** i) for i in range(n)]
    snap_stop = ap.compute_crisis_cta_weights(
        {"ETH": up_series, "SOL": down_series},
        prev_weights={"ETH": 0.25, "SOL": -0.25},
        cfg=ap.AutopilotConfig(cta_chandelier_atr_mult=3.0, cta_short_trailing_stop_pct=0.0),
        live_marks={"ETH": up_series[-1] * 0.90, "SOL": down_series[-1] * 1.12},
        long_peaks={"ETH": up_series[-1]},
        short_troughs={"SOL": down_series[-1]},
    )
    assert snap_stop["assets"]["ETH"]["chandelier_stop_guard_active"] is True
    assert snap_stop["assets"]["SOL"]["chandelier_stop_guard_active"] is True
    assert snap_stop["weights"].get("ETH", 0.0) == 0.0
    assert snap_stop["weights"].get("SOL", 0.0) == 0.0

    # Verify long_peaks updates monotonically while long stays open
    snap_long_open = ap.compute_crisis_cta_weights(
        {"ETH": up_series},
        prev_weights={"ETH": 0.25},
        cfg=ap.AutopilotConfig(cta_chandelier_atr_mult=3.0),
        live_marks={"ETH": up_series[-1] * 1.02},
        long_peaks={"ETH": up_series[-1]},
    )
    assert snap_long_open["weights"].get("ETH", 0.0) > 0.0
    assert snap_long_open["long_peaks"]["ETH"] == pytest.approx(up_series[-1] * 1.02, rel=1e-4)


def test_collect_desk_sleeve_metrics_live_apr_and_mm_paper_queue_gate(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "swept_treasury_usd": 50_000.0,
            "reserve_apr_pct": 6.0,
            "positions": {
                "ETH": {"hl_notional_usd": 40_000.0, "live_net_spread_apr_pct": 30.0},
            },
        },
    )
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "positions": {},
        },
    )
    # Seed BOTH hl_mm_paper_queue (negative 60s markout & underwater) and hl_mm_testnet (profitable):
    # hl_mm_paper_queue must win AND be gated to 0% because 60s markout < 0 and equity < starting capital!
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "starting_capital_usd": 10_000.0,
            "equity_usd": 9_950.0,
            "summaries": {
                "BTC": {"fills_count": 40, "vw_markout_5s_bps": 1.2, "vw_markout_60s_bps": -0.8, "net_pnl_usd": -50.0}
            },
        },
    )
    _write_json(
        tmp_path / "hl_mm_testnet" / "summary.json",
        {
            "starting_capital_usd": 10_000.0,
            "equity_usd": 10_500.0,
            "summaries": {
                "BTC": {"fills_count": 40, "vw_markout_5s_bps": 4.0, "net_pnl_usd": 500.0}
            },
        },
    )

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    # CEXxDEX: 40k * 30% + 50k * 6% = $15,000 / $100k = 15.0%
    assert sleeves["cex_dex_paper"]["apr_pct"] == pytest.approx(15.0, abs=0.01)
    # Flat Cross-DEX omits live apr_pct
    assert "apr_pct" not in sleeves["cross_dex_paper"]
    # mm_as_sleeve reads hl_mm_paper_queue first and is excluded by 60s markout + equity gate
    assert sleeves["mm_as_sleeve"]["avg_markout_60s_bps"] == pytest.approx(-0.8, abs=1e-3)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=ap.AutopilotConfig(min_mm_fills_for_alloc=10))
    assert w.get("mm_as_sleeve", 0.0) == 0.0


def test_cta_valuation_payback_and_six_fee_leak_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = 1_796_500_000_000
    t1 = t0 + 24 * 3_600_000

    # 1. estimate_sleeve_expected_apr_pct values upgraded CTA v2 ABOVE Tier-0 (not negative carry)
    cfg_v2 = ap.AutopilotConfig(
        enable_cta_collateral_yield=True,
        enable_cta_cov_vol_target=True,
        enable_cta_donchian_blend=True,
        cta_max_idle_collateral_share=0.90,
    )
    est_cta = ap.estimate_sleeve_expected_apr_pct(
        "crisis_cta",
        {"crisis_cta": {"idle_collateral_swept_share": 0.80}},
        cfg=cfg_v2,
        tier0_apr_pct=6.0,
    )
    assert est_cta > 6.0  # 0.80 * 6% + 6% prior = 10.8%

    # 2. Payback uses real idle collateral yield + live signed funding on CTA shorts (not hardcoded -2.0%)
    _write_json(
        data_root / "hl_spot_perp_paper" / "snapshot.json",
        {"opportunities": [{"base_symbol": "BTC", "funding_apr_pct": 10.0}]},
    )
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"hyperlend_usdc_apy_pct": 6.0, "hyperlend_usdc_tvl_usd": 5_000_000.0, "hlp_apr_pct": 9.0}, "strategies": []},
    )
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 100_000.0,
                "hyperevm_yield_stack": 50_000.0,
                "crisis_cta": 50_000.0,
                "stat_arb_paper": 50_000.0,
            },
            "sleeves": [
                {"name": "crisis_cta", "allocation_usd": 50_000.0, "actual_weight_pct": 20.0},
                {"name": "tier0_lending_reserve", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                {"name": "hyperevm_yield_stack", "allocation_usd": 50_000.0, "actual_weight_pct": 20.0},
                {"name": "stat_arb_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 20.0},
            ],
            "risk_telemetry": {"tier0_lending_apr_pct": 6.0},
            "actual_weights": {
                "tier0_lending_reserve": 0.40,
                "hyperevm_yield_stack": 0.20,
                "crisis_cta": 0.20,
                "stat_arb_paper": 0.20,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.40,
                "hyperevm_yield_stack": 0.20,
                "crisis_cta": 0.20,
                "stat_arb_paper": 0.20,
            },
            "cta_state": {
                "weights": {"BTC": -0.5},
                "gross_leverage": 0.5,
                "collateral_yield_enabled": True,
                "idle_collateral_swept_share": 0.90,
                "last_closes": {"BTC": 80_000.0},
            },
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "free_cash_usd": 25_000.0,  # 50% unswept idle cash
            "swept_treasury_usd": 25_000.0,  # 50% swept cash -> 100% passive
            "positions": {},
        },
    )

    pb_doc = pb.build_payback_payload(data_root)
    cta_rows = [r for r in pb_doc.get("open_positions", []) if "(CTA)" in str(r.get("symbol"))]
    assert len(cta_rows) == 1
    assert cta_rows[0]["live_apr_pct"] == pytest.approx(10.0, abs=0.01)  # Short BTC receives +10% funding!
    assert cta_rows[0]["carry_per_day_usd"] > 0.0

    # 3. Management fee excludes hyperevm_yield_stack, CTA idle collateral, AND child free_cash_usd
    cfg_fee = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        charge_mgmt_fee_on_passive_reserves=False,
        enable_cta_collateral_yield=True,
        rebalance_deadband_pct=99.0,
        rebalance_l1_deadband_pct=99.0,
        max_directional_weight=0.20,
        cta_funding_cost_apr_pct=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg_fee,
        now_ms=t1,
        daily_closes={"BTC": [80_000.0] * 45},
    )
    # Active capital = only 10% margin on the 20% crisis_cta sleeve = 2% of NAV!
    # So 24h 1% mgmt fee must be <= 250k * 0.02 * 0.01 / 365 + epsilon (~$0.14), NOT $4+!
    assert res["state"]["cum_mgmt_fee_usd"] < 0.25

    # 4. Bootstrap scaled by deployed_frac=0 & per-sleeve maker ALO costs
    boot_dir = tmp_path / "boot_ap"
    cfg_boot = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        scale_bootstrap_by_deployed_frac=True,
        use_sleeve_maker_rebalance_costs=True,
    )
    r_boot = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=boot_dir,
        cfg=cfg_boot,
        now_ms=t0,
        daily_closes={"BTC": [80_000.0] * 45},
    )
    assert r_boot["state"]["cum_rebalance_cost_usd"] == pytest.approx(0.0, abs=1e-6)

    # 5. Scheduler wires user-authorized <=10% directional cap, CTA v3 (13 Crypto + 9 HIP-3 GrowthMacro9) & fee-leak flags
    jobs = {j.name: j for j in build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--max-directional-weight" in ap_cmd and "0.10" in ap_cmd
    assert "--min-crisis-cta-floor-weight" in ap_cmd and "0.08" in ap_cmd
    assert "--enable-cta-cov-vol-target" in ap_cmd
    assert "--no-cta-donchian-blend" in ap_cmd
    assert "--enable-cta-funding-carry-tilt" in ap_cmd
    assert "--no-cta-hip3-equities" in ap_cmd
    assert "--cta-chandelier-atr-mult" in ap_cmd and "0.0" in ap_cmd
    assert "--scale-bootstrap-by-deployed-frac" in ap_cmd
    assert "--use-sleeve-maker-rebalance-costs" in ap_cmd

    captured: dict[str, Any] = {}

    def fake_run(_client: Any, *, data_root: Path, state_dir: Path, cfg: ap.AutopilotConfig, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["risk_policy"] == primary_policy()
        captured["cfg"] = cfg
        return {"status": "duplicate_tick_skipped", "state": {"last_tick_ms": 1}}

    monkeypatch.setattr(ap, "run_autopilot_tick", fake_run)
    runner = CliRunner()
    cli_args = ap_cmd[2:]  # strip python & script path
    cli_res = runner.invoke(ap_cli.app, cli_args)
    assert cli_res.exit_code == 0, cli_res.output
    parsed_cfg: ap.AutopilotConfig = captured["cfg"]
    assert parsed_cfg.max_directional_weight == pytest.approx(0.05)
    assert parsed_cfg.min_crisis_cta_floor_weight == pytest.approx(0.0)
    assert len(parsed_cfg.cta_universe) == 22
    assert parsed_cfg.cta_tsmom_horizons == (10, 20, 40, 60)
    assert parsed_cfg.cta_hip3_tsmom_horizons == (10, 20, 40, 60)
    assert parsed_cfg.cta_hip3_macro_bucket_share == pytest.approx(0.30)
    assert parsed_cfg.cta_bucket_split_mode == "risk_budget"
    assert parsed_cfg.enable_cta_funding_carry_tilt is True
    assert parsed_cfg.cta_carry_tilt_mode == "symmetric"
    assert parsed_cfg.enable_cta_hip3_equities is False
    assert parsed_cfg.cta_turnover_cost_bps == pytest.approx(1.5)
    assert parsed_cfg.enable_cta_cov_vol_target is True
    assert parsed_cfg.enable_cta_donchian_blend is False
    assert parsed_cfg.cta_chandelier_atr_mult == pytest.approx(0.0)
    assert parsed_cfg.cta_short_trailing_stop_pct == pytest.approx(0.0)
    assert parsed_cfg.scale_bootstrap_by_deployed_frac is True
    assert parsed_cfg.use_sleeve_maker_rebalance_costs is True
    assert parsed_cfg.perf_fee_hurdle_tier0 is True


def test_mm_ledger_source_migration_rebases_without_phantom_return(tmp_path: Path) -> None:
    """Switching mm_as_sleeve from hl_mm_testnet ($10k) to hl_mm_paper_queue ($12k) must rebase, not book +20%."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = 1_796_500_000_000
    t1 = t0 + 4 * 3_600_000

    _write_json(
        data_root / "hl_mm_paper_queue" / "summary.json",
        {
            "starting_capital_usd": 12_000.0,
            "equity_usd": 12_000.0,
            "summaries": {"BTC": {"fills_count": 20, "vw_markout_5s_bps": 2.0, "vw_markout_60s_bps": 1.0, "net_pnl_usd": 0.0}},
        },
    )
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "sleeve_allocations_usd": {"mm_as_sleeve": 10_000.0, "tier0_lending_reserve": 90_000.0},
            "actual_weights": {"mm_as_sleeve": 0.10, "tier0_lending_reserve": 0.90},
            "target_weights": {"mm_as_sleeve": 0.10, "tier0_lending_reserve": 0.90},
            "last_sleeve_equities": {"mm_as_sleeve": 10_000.0},
            "last_sleeve_sources": {"mm_as_sleeve": "hl_mm_testnet"},
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=100_000.0,
        default_tier0_lending_apr_pct=0.0,
        default_hlp_apr_pct=0.0,
        rebalance_deadband_pct=99.0,
        rebalance_l1_deadband_pct=99.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [80_000.0] * 45},
    )
    # Must rebase cleanly: zero phantom return booked on mm_as_sleeve and baseline updated to $12k + hl_mm_paper_queue
    assert res["state"]["gross_equity_usd"] == pytest.approx(100_000.0, abs=0.5)
    assert res["state"]["last_sleeve_equities"]["mm_as_sleeve"] == pytest.approx(12_000.0)
    assert res["state"]["last_sleeve_sources"]["mm_as_sleeve"] == "hl_mm_paper_queue"


def test_cta_realized_return_history_and_payback_unknown_funding_fallback(tmp_path: Path) -> None:
    """Losing CTA return history shrinks expected APR downward, and unknown-rate CTA legs keep conservative funding drag."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = 1_796_500_000_000
    t1 = t0 + 4 * 3_600_000

    # 1. Seed a long losing CTA return_history (30 days of negative returns) -> shrinks expected APR below prior
    losing_hist = [{"dt_h": 24.0, "ret": -0.0008} for _ in range(30)]
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "sleeve_allocations_usd": {"crisis_cta": 5_000.0, "tier0_lending_reserve": 95_000.0},
            "actual_weights": {"crisis_cta": 0.05, "tier0_lending_reserve": 0.95},
            "target_weights": {"crisis_cta": 0.05, "tier0_lending_reserve": 0.95},
            "sleeves": [
                {"name": "crisis_cta", "allocation_usd": 5_000.0, "actual_weight_pct": 5.0},
                {"name": "tier0_lending_reserve", "allocation_usd": 95_000.0, "actual_weight_pct": 95.0},
            ],
            "risk_telemetry": {"tier0_lending_apr_pct": 6.0},
            "cta_state": {
                "weights": {"TAO": -0.4},
                "gross_leverage": 0.4,
                "collateral_yield_enabled": True,
                "idle_collateral_swept_share": 0.90,
                "last_closes": {"TAO": 300.0},
                "return_history": losing_hist,
                "funding_cost_fallback_apr_pct": 10.0,
            },
        },
    )

    # Payback on TAO (absent from local snapshots and funding_apr_by_coin) must apply conservative -10% fallback!
    pb_unknown = pb.build_payback_payload(data_root)
    tao_row = next(r for r in pb_unknown.get("open_positions", []) if "TAO (CTA)" in str(r.get("symbol")))
    assert tao_row["live_apr_pct"] == pytest.approx(-10.0, abs=0.01)
    assert tao_row["carry_per_day_usd"] < 0.0

    # Verify estimate_sleeve_expected_apr_pct shrinks below prior when losing history is supplied by run_autopilot_tick
    cfg_v2 = ap.AutopilotConfig(
        enable_cta_collateral_yield=True,
        enable_cta_cov_vol_target=True,
        enable_cta_donchian_blend=True,
        cta_max_idle_collateral_share=0.90,
        rebalance_deadband_pct=99.0,
        rebalance_l1_deadband_pct=99.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg_v2,
        now_ms=t1,
        daily_closes={"TAO": [300.0] * 45},
    )
    hist_after = res["state"]["cta_state"]["return_history"]
    assert len(hist_after) == 31
    shrunk_apr = ap.estimate_sleeve_expected_apr_pct(
        "crisis_cta",
        {
            "crisis_cta": {
                "idle_collateral_swept_share": 0.90,
                "returns": [x["ret"] for x in hist_after],
                "returns_dt_hours": [x["dt_h"] for x in hist_after],
            }
        },
        cfg=cfg_v2,
        tier0_apr_pct=6.0,
    )
    prior_only_apr = ap.estimate_sleeve_expected_apr_pct(
        "crisis_cta",
        {"crisis_cta": {"idle_collateral_swept_share": 0.90}},
        cfg=cfg_v2,
        tier0_apr_pct=6.0,
    )
    assert shrunk_apr < prior_only_apr - 5.0
