"""Regression tests for PR #1 P0/P1 audit & invariant fixes (INV-01, INV-09, INV-12, cooldown jitter, CTA)."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import hl_testnet_executor as ex
from hl_quant.diagnostics.doctor import build_testnet_alo_diagnostics, evaluate_system_invariants


def _load_script(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flat_closes() -> dict[str, list[float]]:
    return {c: [100.0] * 60 for c in ("BTC", "ETH", "SOL", "HYPE", "PAXG")}


def _seed_reserves(data_root: Path, *, tier0_apr: float = 12.69, hlp_apr: float = 11.73) -> None:
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {
                "morpho_usdt0_apy_pct": tier0_apr,
                "morpho_usdt0_tvl_usd": 20_000_000.0,
            },
            "strategies": [
                {"name": "YieldStack", "rate_type": "Variable", "net_deposit_apr_pct": 4.32, "liq_buffer_pct": 35.0}
            ],
        },
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "hlp_apr_pct": hlp_apr,
            "hlp_reserve_usd": 20_000.0,
            "free_cash_usd": 4_000.0,
            "positions": {},
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_518.0,
            "free_cash_usd": 0.0,
            "positions": {},
            "risk_telemetry": {"swept_treasury_usd": 100_518.0, "idle_cash_usd": 0.0},
        },
    )


def test_autopilot_rebalance_cooldown_cron_jitter_allowance(tmp_path: Path) -> None:
    """23.9979h (7.6s short of 24h) satisfies 24h cooldown with default 5m jitter, while 23.5h stays blocked."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root)

    t0 = 1_796_229_609_485  # 2026-12-02 16:40:09.485 UTC
    base_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0,
        "pre_perf_net_equity_usd": 250_000.0,
        "hwm_net_share_price": 1.0,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0,
        "last_rebalance_ts_ms": t0,
        "rebalances_count": 1,
        "sleeve_pnl_backfill_v1": True,
        "sleeve_pnl_backfill_v2": True,
        "sleeve_allocations_usd": {
            "spot_perp_paper": 25_000.0,
            "stat_arb_paper": 5_000.0,
            "tier0_lending_reserve": 220_000.0,
        },
        "actual_weights": {
            "spot_perp_paper": 0.10,
            "stat_arb_paper": 0.02,
            "tier0_lending_reserve": 0.88,
        },
        "target_weights": {
            "spot_perp_paper": 0.10,
            "stat_arb_paper": 0.18,
            "tier0_lending_reserve": 0.72,
        },
        "cta_state": {},
    }
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=24.0,
        rebalance_cooldown_jitter_minutes=5.0,
        rebalance_deadband_pct=5.0,
        min_stat_arb_weight=0.18,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
    )

    # 1. 23.5h -> still blocked by cooldown
    _write_json(state_dir / "state.json", base_state)
    r_blk = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + int(23.5 * 3_600_000),
        daily_closes=_flat_closes(),
    )
    assert r_blk["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_blk["state"]["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"

    # 2. 23.9979h (7.63s shy of 24h) -> passes with 5m jitter tolerance
    _write_json(state_dir / "state.json", base_state)
    r_ok = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000 - 7_633,
        daily_closes=_flat_closes(),
    )
    assert r_ok["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_ok["state"]["rebalances_count"] == 2

    # 3. With jitter=0.0 -> strictly blocked at 23.9979h
    _write_json(state_dir / "state.json", base_state)
    cfg_strict = ap.AutopilotConfig(
        min_rebalance_interval_hours=24.0,
        rebalance_cooldown_jitter_minutes=0.0,
        rebalance_deadband_pct=5.0,
        min_stat_arb_weight=0.18,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
    )
    r_strict = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg_strict,
        now_ms=t0 + 24 * 3_600_000 - 7_633,
        daily_closes=_flat_closes(),
    )
    assert r_strict["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_strict["state"]["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"


def test_inv01_autopilot_legacy_day0_bootstrap_and_authoritative_cta_reconciliation(tmp_path: Path) -> None:
    """INV-01 reconciles Day-0 bootstrap cost, null-weight legacy rebalances, and authoritative CTA/Tier-0 PnL."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = int(datetime(2026, 11, 27, 14, 30, tzinfo=timezone.utc).timestamp() * 1000)
    t_reb1 = t0 + 10 * 3_600_000
    t_reb2 = t0 + 120 * 3_600_000
    t_now = t_reb2 + 24 * 3_600_000

    # Day-0 tick dropped from $250,000 -> $249,943 ($57 Day-0 bootstrap cost) with rebalanced=True
    ap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0, "gross_equity_usd": 249_943.0, "equity_usd": 249_943.0, "rebalanced": True, "rebalance_cost_usd": 0.0},
            {"tick_ms": t_reb2, "gross_equity_usd": 250_020.0, "equity_usd": 250_020.0, "rebalanced": True, "rebalance_cost_usd": 49.24},
            {"tick_ms": t_now, "gross_equity_usd": 250_088.52, "equity_usd": 250_088.52, "rebalanced": False, "rebalance_cost_usd": 0.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    # First rebalance has legacy null weights; second rebalance carries real before/after weights
    pd.DataFrame(
        [
            {
                "ts_ms": t_reb1,
                "reason": "deadband_drift(6.4%)",
                "turnover_usd": 16_043.32,
                "cost_usd": 43.83,
                "gross_equity_usd": 249_950.0,
                "before_weights_json": None,
                "after_weights_json": None,
            },
            {
                "ts_ms": t_reb2,
                "reason": "deadband_drift(23.1%)",
                "turnover_usd": 76_858.77,
                "cost_usd": 5.41,
                "gross_equity_usd": 250_020.0,
                "before_weights_json": json.dumps({"tier0_lending_reserve": 0.50, "stat_arb_paper": 0.05, "crisis_cta": 0.05, "spot_perp_paper": 0.40}),
                "after_weights_json": json.dumps({"tier0_lending_reserve": 0.75, "stat_arb_paper": 0.02, "crisis_cta": 0.05, "spot_perp_paper": 0.18}),
            },
        ]
    ).to_parquet(ap_dir / "rebalances.parquet", index=False)

    # Seed stat_arb ticks so historical interval reconstruction sees its full 6-day move
    sa_dir = data_root / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0, "equity_usd": 100_000.0},
            {"tick_ms": t_reb2, "equity_usd": 100_180.0},
            {"tick_ms": t_now, "equity_usd": 100_518.0},
        ]
    ).to_parquet(sa_dir / "ticks.parquet", index=False)

    # Legacy pre-v2 state mirroring live desk: stale sleeve_cum_pnl_usd["crisis_cta"]=75.20 vs true 32.63
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_088.52,
            "net_equity_usd": 250_046.39,
            "equity_usd": 250_088.52,
            "cum_mgmt_fee_usd": 36.94,
            "cum_perf_fee_usd": 0.0,
            "accrued_perf_fee_usd": 5.15,
            "cum_rebalance_cost_usd": 49.24,
            "bootstrap_cost_usd": 0.0,
            "cum_tier0_lending_yield_usd": 120.94,
            "cum_hlp_savings_yield_usd": 3.93,
            "last_tick_ms": t_now,
            "sleeve_pnl_backfill_v1": True,
            "sleeve_cum_pnl_usd": {
                "crisis_cta": 75.20,
                "tier0_lending_reserve": 93.51,
                "hlp_savings_reserve": 5.97,
                "stat_arb_paper": 24.67,
                "spot_perp_paper": -2.31,
                "hyperevm_yield_stack": 7.77,
            },
            "cta_state": {
                "weights": {},
                "cum_pnl_usd": 37.63,
                "cum_cost_usd": 8.35,
                "cum_collateral_yield_usd": 3.34,
                "collateral_yield_enabled": True,
                "idle_collateral_swept_share": 0.90,
            },
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 188_421.24,
                "hlp_savings_reserve": 19_101.53,
                "crisis_cta": 12_562.01,
                "stat_arb_paper": 5_006.52,
                "spot_perp_paper": 24_997.22,
            },
            "sleeves": [
                {"name": "tier0_lending_reserve", "target_weight_pct": 66.17, "actual_weight_pct": 75.34, "allocation_usd": 188_421.24},
                {"name": "hlp_savings_reserve", "target_weight_pct": 4.98, "actual_weight_pct": 7.64, "allocation_usd": 19_101.53},
                {"name": "crisis_cta", "target_weight_pct": 0.0, "actual_weight_pct": 5.02, "allocation_usd": 12_562.01},
                {"name": "stat_arb_paper", "target_weight_pct": 15.56, "actual_weight_pct": 2.0, "allocation_usd": 5_006.52},
                {"name": "spot_perp_paper", "target_weight_pct": 8.66, "actual_weight_pct": 10.0, "allocation_usd": 24_997.22},
            ],
            "risk_telemetry": {
                "tier0_lending_apr_pct": 12.69,
                "hlp_reserve_apr_pct": 11.73,
                "rebalance_skip_reason": "cooldown_active",
            },
        },
    )

    attr = td.build_autopilot_attribution_payload(data_root)
    assert attr["bootstrap_cost_usd"] == pytest.approx(57.0, abs=0.01)
    by_s = {s["sleeve"]: s["pnl_itd_usd"] for s in attr["sleeves"]}
    assert by_s["tier0_lending_reserve"] == pytest.approx(120.94, abs=0.02)
    assert by_s["hlp_savings_reserve"] == pytest.approx(3.93, abs=0.02)
    assert by_s["crisis_cta"] == pytest.approx(32.62, abs=0.02)

    invariants, _, _ = evaluate_system_invariants(data_root, now_ms=t_now)
    inv01 = next(inv for inv in invariants if inv["id"] == "INV-01")
    assert inv01["status"] == "PASS", f"Expected INV-01 PASS, got {inv01}"

    # Verify cooldown_active takes precedence over stale max_single_step_unwind_70pct in weight_constraints_active
    wc_cta = next(w for w in attr["weight_constraints_active"] if w["sleeve"] == "crisis_cta")
    assert wc_cta["clamp_reason"] == "cooldown_active"


def test_crisis_cta_collateral_yield_lookthrough_readiness_and_dust_unwind(tmp_path: Path) -> None:
    """CTA swept collateral reduces lookthrough idle cash, readiness avoids state_file_unavailable, and 5.02% unwinds."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = int(datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0 + d * 86_400_000, "gross_equity_usd": 250_000.0 + d * 15.0, "equity_usd": 250_000.0 + d * 15.0}
            for d in range(7)
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "free_cash_usd": 4_000.0,
            "hlp_reserve_usd": 25_000.0,
            "swept_treasury_usd": 71_000.0,
            "positions": {},
        },
    )
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_090.0,
            "net_equity_usd": 250_050.0,
            "last_tick_ms": t0 + 6 * 86_400_000,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 212_500.0,
                "spot_perp_paper": 25_000.0,
                "crisis_cta": 12_590.0,
            },
            "sleeves": [
                {"name": "tier0_lending_reserve", "actual_weight_pct": 84.97, "target_weight_pct": 85.0, "allocation_usd": 212_500.0},
                {"name": "spot_perp_paper", "actual_weight_pct": 10.0, "target_weight_pct": 10.0, "allocation_usd": 25_000.0},
                {"name": "crisis_cta", "actual_weight_pct": 5.03, "target_weight_pct": 0.0, "allocation_usd": 12_590.0},
            ],
            "cta_state": {
                "weights": {},
                "cum_pnl_usd": 37.63,
                "cum_cost_usd": 8.35,
                "cum_collateral_yield_usd": 3.34,
                "collateral_yield_enabled": True,
                "idle_collateral_swept_share": 0.90,
            },
            "risk_telemetry": {"tier0_lending_apr_pct": 12.69, "hlp_reserve_apr_pct": 11.73},
        },
    )

    attr = td.build_autopilot_attribution_payload(data_root)
    # Only 10% of $12,590 CTA ($1,259) + 4% of $25,000 spot_perp ($1,000) = $2,259 (0.90% NAV), NOT 5.43%!
    assert attr["lookthrough"]["lookthrough_idle_cash_pct"] == pytest.approx(0.90, abs=0.05)
    assert attr["lookthrough_idle_cash"]["by_sleeve_usd"]["crisis_cta"] == pytest.approx(1259.0, abs=1.0)
    assert attr["lookthrough_idle_cash"]["by_sleeve_usd"]["spot_perp_paper"] == pytest.approx(1000.0, abs=1.0)

    # Embedded CTA readiness computes real payback & multi-day history instead of state_file_unavailable / 1 day
    analytics = ar.build_desk_analytics_payload(data_root)
    cta_rd = next(r for r in analytics["strategy_readiness"] if r["strategy_id"] == "crisis_cta")
    assert cta_rd["axes_explain"]["payback"]["formula"] == "cta_pnl_over_cost"
    assert cta_rd["axes_explain"]["payback"]["is_fallback"] is False
    assert cta_rd["axes"]["payback"] == 100.0
    assert cta_rd["axes_explain"]["track_record"]["raw_value"] == 7
    assert cta_rd["tier"] != "Observation"

    # Dust unwind at 5.02% with threshold 0.055 unwinds 100% cleanly in one step
    eff_w, dust = ap._apply_single_step_unwind_cap(
        {"crisis_cta": 0.0, "tier0_lending_reserve": 1.0},
        {"crisis_cta": 0.0502, "tier0_lending_reserve": 0.9498},
        max_single_step_unwind_frac=0.70,
        dust_unwind_full_threshold_weight=0.055,
    )
    assert eff_w["crisis_cta"] == 0.0
    assert "crisis_cta" in dust


def test_inv09_mm_calibration_hard_gate_relative_wide_spread_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncalibrated/stale MM symbols are hard-gated; relative wide-spread cap unpauses wider HIP-3 synthetics."""
    now_ms = int(datetime(2026, 12, 3, 18, 30, tzinfo=timezone.utc).timestamp() * 1000)

    # 1. Relative wide_spread_adverse_pause in compute_as_quotes
    rel_params = mm.ASParams(
        hip3_growth_mode=True,
        max_quoting_half_spread_bps=8.0,
        max_quoting_half_spread_book_mult=6.0,
        max_quoting_half_spread_hard_cap_bps=20.0,
    )
    # io:DRAM: median book half-spread = 1.70 bps -> rel cap = 10.2 bps; base half spread ~9.5 bps passes!
    assert rel_params.effective_max_quoting_half_spread_bps(1.70) == pytest.approx(10.2, abs=1e-6)
    # BTC: median book half-spread = 0.50 bps -> stays at 8.0 bps floor
    assert rel_params.effective_max_quoting_half_spread_bps(0.50) == pytest.approx(8.0, abs=1e-6)
    # Very wide book: capped at hard ceiling 20.0 bps
    assert rel_params.effective_max_quoting_half_spread_bps(5.0) == pytest.approx(20.0, abs=1e-6)

    dram_book = mm.L2BookSnapshot(
        coin="io:DRAM",
        observed_ms=now_ms,
        best_bid=99.983,
        best_ask=100.017,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=3.4,
    )
    dec_dram = mm.compute_as_quotes(
        dram_book,
        mm.AssetSpec(coin="io:DRAM", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=rel_params,
        calibrated_min_half_spread_bps=9.5,
        rolling_median_half_spread_bps=1.70,
    )
    assert dec_dram.halt_reason is None
    assert dec_dram.bid_px is not None and dec_dram.ask_px is not None

    # 2. Hard-gate on missing & stale calibration in run_mm_paper_queue_tick
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "io:DRAM": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 18 * 60_000,
                "implied_min_half_spread_bps": 9.0,
                "adverse_term_bps": 2.0,
                "empirical_sigma_tau_bps": 4.0,
                "arrival_a_non_adverse_per_sec": 0.2,
                "kappa_non_adverse_per_bp": 0.15,
            },
            "io:STALE": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 400 * 60_000,
                "implied_min_half_spread_bps": 3.0,
                "adverse_term_bps": 1.0,
            },
        },
    )

    class _FakeResp:
        def __init__(self, payload: object) -> None:
            self.status_code = 200
            self._payload = payload

        def json(self) -> object:
            return self._payload

    class _FakeClient:
        def post(self, _url: str, json: dict, timeout: float = 5.0):
            coin = json.get("coin")
            if coin == "io:DRAM":
                return _FakeResp({"levels": [[{"px": "99.983", "sz": "100"}], [{"px": "100.017", "sz": "100"}]]})
            return _FakeResp({"levels": [[{"px": "99.98", "sz": "100"}], [{"px": "100.02", "sz": "100"}]]})

    tick_params = mm.ASParams(
        hip3_growth_mode=True,
        hip3_growth_only=True,
        max_quoting_half_spread_bps=8.0,
        max_quoting_half_spread_book_mult=6.0,
        max_quoting_half_spread_hard_cap_bps=20.0,
        require_fresh_calibration=True,
        min_book_spread_bps=1.0,
    )
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        client=_FakeClient(),  # type: ignore[arg-type]
        coins=("io:DRAM", "xyz:INTC", "io:STALE"),
        params=tick_params,
        now_ms=now_ms,
        max_calibration_age_hours=3.0,
    )
    sums = res["summaries"]
    assert sums["io:DRAM"]["paused"] is False
    assert sums["xyz:INTC"]["paused"] is True
    assert sums["xyz:INTC"]["halt_reason"] == "missing_calibration"
    assert sums["io:STALE"]["paused"] is True
    assert str(sums["io:STALE"]["halt_reason"]).startswith("stale_calibration:")

    # INV-09 must PASS because no uncalibrated symbol is actively quoting
    invariants_mm, _, _ = evaluate_system_invariants(tmp_path, now_ms=now_ms)
    inv09 = next(inv for inv in invariants_mm if inv["id"] == "INV-09")
    assert inv09["status"] == "PASS", f"Expected INV-09 PASS, got {inv09}"

    # 3. Calibration universe sync: _prioritize_calibrated_coins puts fresh calibrated symbols first
    mm_tick_mod = _load_script("scripts/analytics/run_hl_mm_paper_tick.py", "run_hl_mm_paper_tick_pr1_test")
    ordered = mm_tick_mod._prioritize_calibrated_coins(
        tmp_path,
        ("xyz:INTC", "xyz:NET", "io:DRAM"),
        hip3_growth_mode=True,
        max_calibration_age_hours=3.0,
        now_ms=now_ms,
    )
    assert ordered[0] == "io:DRAM"

    # 4. Calibration runner never truncates active_paper coins below len(active_paper)
    mm_cal_mod = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_calibration_pr1_test")
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "active_universe": [
                "io:SKHX",
                "io:DRAM",
                "io:NBIS",
                "io:OAI",
                "xyz:INTC",
                "xyz:NET",
                "xyz:SNXX",
            ]
        },
    )
    monkeypatch.setattr(mm_cal_mod.mm, "discover_mm_target_coins", lambda *_a, **_kw: ())
    cal_coins = mm_cal_mod.resolve_calibration_coins(
        "AUTO",
        capture_dir=tmp_path / "hl_mm_calibration",
        hip3_growth_mode=True,
        sync_paper_universe=True,
        max_coins=4,
    )
    assert len(cal_coins) >= 7
    assert {"io:DRAM", "xyz:INTC", "xyz:NET", "xyz:SNXX"}.issubset(set(cal_coins))


def test_inv12_testnet_small_equity_depth_scaling_and_honest_doctor_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small Testnet equity scales default top-5 depth safely while preserving RiskLimits; doctor separates benign flat vs blocked."""
    # 1. Small Testnet equity ($937.56) scales un-overridden $5k depth floor to $1,875.12 (while preserving 0.15% oracle dev & 10bps spread)
    runner_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_exec_pr1_test")
    for k in (
        "HL_TESTNET_MIN_TOP5_DEPTH_USD",
        "HL_TESTNET_MAX_ORACLE_DEV_PCT",
        "HL_TESTNET_MAX_ENTRY_SPREAD_BPS",
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_PRIVATE_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(runner_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {"BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=20, only_isolated=False)},
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, _coins, open_orders=None: ({"BTC": (90_000.0, 90_005.0, 1000)}, {"BTC": (2_500.0, 2_500.0)}),
    )
    monkeypatch.setattr(runner_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})
    captured: dict[str, object] = {}

    def _cap_exec(*_a, **kwargs):
        captured["limits"] = kwargs["limits"]
        return {"status": "ok", "placed_count": 0, "orders": []}

    monkeypatch.setattr(ex, "execute_rebalance_cycle", _cap_exec)
    res = CliRunner().invoke(
        runner_mod.app,
        [
            "--targets",
            "BTC=0.10",
            "--simulated-equity-usd",
            "937.56",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "oc.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    lim = captured["limits"]
    assert isinstance(lim, ex.RiskLimits)
    assert lim.min_entry_top5_depth_usd == pytest.approx(1875.12, abs=0.01)
    assert lim.max_entry_oracle_dev_pct == pytest.approx(0.15)
    assert lim.max_entry_spread_bps == pytest.approx(10.0)

    # 2. Doctor INV-12: funded + fresh flat cycles -> PASS (no_active_signals_flat_24h)
    now_ms = int(datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
    flat_dir = tmp_path / "flat_case"
    _write_json(flat_dir / "hl_worker_status.json", {"testnet_execution_enabled": True, "jobs": [{"name": "testnet_executor", "enabled": True}]})
    _write_json(flat_dir / "hl_testnet_risk" / "latest.json", {"perps_equity_usd": 937.56, "equity_usd": 937.56, "free_margin_usd": 937.56, "available_spot_usdc_usd": 0.0})
    (flat_dir / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"ts_ms": now_ms - 3_600_000, "mode": "testnet_live", "status": "ok", "placed_count": 0, "target_weights": {}, "oracle_band_blocked_coins": [], "thin_book_blocked_coins": [], "violations": []}) + "\n",
        encoding="utf-8",
    )
    diag_flat = build_testnet_alo_diagnostics(flat_dir, now_ms=now_ms)
    assert diag_flat["idle_reason"] == "no_active_signals_flat_24h"
    assert diag_flat["zero_orders_benign"] is True
    invs_flat, _, _ = evaluate_system_invariants(flat_dir, now_ms=now_ms)
    inv12_flat = next(inv for inv in invs_flat if inv["id"] == "INV-12")
    assert inv12_flat["status"] == "PASS"

    # 3. Doctor INV-12: funded + fresh cycles blocked by thin book/oracle -> WARN (not critical unfunded)
    blk_dir = tmp_path / "blk_case"
    _write_json(blk_dir / "hl_worker_status.json", {"testnet_execution_enabled": True, "jobs": [{"name": "testnet_executor", "enabled": True}]})
    _write_json(blk_dir / "hl_testnet_risk" / "latest.json", {"perps_equity_usd": 937.56, "equity_usd": 937.56, "free_margin_usd": 937.56, "available_spot_usdc_usd": 0.0})
    (blk_dir / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"ts_ms": now_ms - 3_600_000, "mode": "testnet_live", "status": "ok", "placed_count": 0, "target_weights": {}, "oracle_band_blocked_coins": ["AVAX"], "thin_book_blocked_coins": ["AVAX"], "violations": []}) + "\n",
        encoding="utf-8",
    )
    invs_blk, _, _ = evaluate_system_invariants(blk_dir, now_ms=now_ms)
    inv12_blk = next(inv for inv in invs_blk if inv["id"] == "INV-12")
    assert inv12_blk["status"] == "WARN"
    assert inv12_blk["evidence"]["idle_reason"] == "testnet_book_or_oracle_blocked_24h"


def test_dry_run_cycles_are_not_counted_as_testnet_trading(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
    _write_json(tmp_path / "hl_worker_status.json", {"testnet_execution_enabled": True, "jobs": [{"name": "testnet_executor", "enabled": True}]})
    _write_json(tmp_path / "hl_testnet_risk" / "latest.json", {"perps_equity_usd": 900.0, "equity_usd": 900.0, "free_margin_usd": 900.0})
    cycle = {"ts_ms": now_ms - 3_600_000, "status": "ok", "placed_count": 3, "target_weights": {"BTC": 0.1}}
    (tmp_path / "hl_testnet_audit.jsonl").write_text(json.dumps({**cycle, "mode": "dry_run"}) + "\n", encoding="utf-8")
    dry = build_testnet_alo_diagnostics(tmp_path, now_ms=now_ms)
    assert (dry["orders_24h"], dry["live_cycles_24h"], dry["idle_reason"]) == (0, 0, "no_orders_placed_24h")
    (tmp_path / "hl_testnet_audit.jsonl").write_text(json.dumps({**cycle, "mode": "testnet_live"}) + "\n", encoding="utf-8")
    live = build_testnet_alo_diagnostics(tmp_path, now_ms=now_ms)
    assert (live["orders_24h"], live["live_cycles_24h"], live["idle_reason"]) == (3, 1, None)
