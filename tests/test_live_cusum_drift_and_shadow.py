"""Tests for live CUSUM from ticks.parquet, opt-in Autopilot CUSUM brake,
promotion_gate unit-gross drift normalization, and auto-populated live ShadowRunner candidates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant.api.app import create_app
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.portfolio import evaluate_cusum_alpha_decay
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from hl_quant.shadow import evaluate_unified_portfolio_promotion_gate

from scripts.analytics import run_hl_shadow_tick as shadow_cli
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_bleeding_ticks_parquet(
    path: Path,
    *,
    start_equity: float = 50_000.0,
    total_drop_frac: float = 0.034,
    n_ticks: int = 16,
    base_ts_ms: int = 1_796_600_000_000,
    use_share_price_net: bool = False,
) -> None:
    """Write a realistic declining hourly ``ticks.parquet`` (~-3.4% drawdown over ``n_ticks``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mildly noisy steady bleed (similar to live hl_xsec_alpha_paper -$1,700 drop)
    step_drop = total_drop_frac / max(1, n_ticks - 1)
    jitter = [0.0, -0.0008, 0.0004, -0.0005, -0.0009, -0.0006, 0.0003, -0.0007]
    rows: list[dict[str, Any]] = []
    eq = float(start_equity)
    for i in range(n_ticks):
        if i > 0:
            r = -step_drop + jitter[i % len(jitter)] * 0.5
            eq = eq * (1.0 + r)
        row: dict[str, Any] = {
            "ts_ms": base_ts_ms + i * 3_600_000,
            "equity_usd": round(eq, 4),
        }
        if use_share_price_net:
            row["share_price_net"] = round(eq / start_equity, 6)
        rows.append(row)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_flat_carry_ticks_parquet(
    path: Path,
    *,
    start_equity: float = 100_000.0,
    n_ticks: int = 24,
    base_ts_ms: int = 1_796_600_000_000,
) -> None:
    """Write flat positive carry ticks (~+0.0002% per tick) to test vol_floor protection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "tick_ms": base_ts_ms + i * 900_000,
            "equity_usd": round(start_equity + i * 0.2, 4),
        }
        for i in range(n_ticks)
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def _publish_snapshot(data_root: Path, *, ts_ms: int) -> None:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    bus.ws_connected = True
    for coin, bid, ask in (
        ("BTC", 95_000.0, 95_010.0),
        ("ETH", 3_200.0, 3_200.6),
        ("SOL", 180.0, 180.05),
        ("BNB", 650.0, 650.2),
    ):
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(bid * 0.999), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(ask * 1.001), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    assert bus.flush_to_store(now_ms=ts_ms) is not None


# =========================================================================== 1. Live CUSUM from ticks.parquet


def test_cusum_reads_declining_ticks_parquet_and_protects_flat_carry(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    now_ms = 1_796_700_000_000

    # Bleeding XS sleeve (-3.4% over 16 hourly ticks), NO standardized_returns in state.json
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 48_300.0,
            "betas": {"ETH": 1.05, "SOL": 1.25, "BTC": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 15_000.0, "alpha_bps": 20.0, "btc_beta": 1.05},
                "SOL": {"coin": "SOL", "signed_notional_usd": -15_000.0, "alpha_bps": -20.0, "btc_beta": 1.25},
            },
        },
    )
    _write_bleeding_ticks_parquet(
        data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
        start_equity=50_000.0,
        total_drop_frac=0.034,
        n_ticks=16,
        use_share_price_net=True,
    )

    # Flat positive carry sleeve (near-zero variance -> vol_floor 0.001 prevents div-by-0)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_004.8,
            "positions": {
                "BTC": {"base_symbol": "BTC", "direction": "forward", "perp_notional_usd": 20_000.0},
            },
        },
    )
    _write_flat_carry_ticks_parquet(data_root / "hl_spot_perp_paper" / "ticks.parquet")

    # Direct helper verification
    z_bleed = ap.extract_ticks_parquet_z_returns(data_root / "hl_xsec_alpha_paper" / "ticks.parquet")
    assert len(z_bleed) == 15
    cs_bleed = evaluate_cusum_alpha_decay("hl_xsec_alpha_paper", z_bleed)
    assert cs_bleed.observations == 15
    assert cs_bleed.status in {"warn", "quarantine"}
    assert cs_bleed.budget_scale < 1.0

    z_carry = ap.extract_ticks_parquet_z_returns(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    assert len(z_carry) == 23
    cs_carry = evaluate_cusum_alpha_decay("hl_spot_perp_paper", z_carry)
    assert cs_carry.observations == 23
    assert cs_carry.status == "healthy"
    assert cs_carry.budget_scale == pytest.approx(1.0)

    # End-to-end Unified Portfolio tick populates smart_autopilot.cusum_decay from ticks.parquet
    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.50,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
        ),
    )
    cusum_map = state["smart_autopilot"]["cusum_decay"]
    assert cusum_map["hl_xsec_alpha_paper"]["observations"] == 15
    assert cusum_map["hl_xsec_alpha_paper"]["status"] in {"warn", "quarantine"}
    assert cusum_map["hl_xsec_alpha_paper"]["budget_scale"] < 1.0
    assert cusum_map["hl_spot_perp_paper"]["observations"] == 23
    assert cusum_map["hl_spot_perp_paper"]["status"] == "healthy"
    assert cusum_map["hl_spot_perp_paper"]["budget_scale"] == pytest.approx(1.0)


# =========================================================================== 2. Opt-in Autopilot CUSUM Brake


def test_hl_autopilot_opt_in_cusum_brake_scales_bleeding_sleeve_and_preserves_default_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_AP_ENABLE_CUSUM_BRAKE", raising=False)
    monkeypatch.delenv("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", raising=False)

    data_root = tmp_path / "paper"
    now_ms = 1_796_700_000_000

    # Healthy carry sleeve + bleeding XS sleeve (with real declining ticks.parquet)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "locked_capital_usd": 70_000.0,
            "positions": {
                "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 40_000.0, "funding_apr_pct": 14.0}
            },
        },
    )
    _write_flat_carry_ticks_parquet(data_root / "hl_spot_perp_paper" / "ticks.parquet")

    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 48_300.0,
            "starting_capital_usd": 50_000.0,
            "locked_capital_usd": 30_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 15_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -15_000.0},
            },
        },
    )
    _write_bleeding_ticks_parquet(
        data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
        start_equity=50_000.0,
        total_drop_frac=0.034,
        n_ticks=16,
    )

    cfg_default = ap.AutopilotConfig(
        min_xsec_alpha_weight=0.08,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.45,
    )

    # 1. Default (enable_cusum_alpha_brake=False): bleeding sleeve untouched
    res_off = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_off",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
    )
    w_off = res_off["state"]["target_weights"]
    rt_off = res_off["state"]["risk_telemetry"]
    assert rt_off["cusum_decay_brake"]["enabled"] is False
    assert rt_off["cusum_decay_brake"]["braked_sleeves"] == []

    # 2. Opt-in via AutopilotConfig(enable_cusum_alpha_brake=True): bleeding sleeve sharply reduced
    cfg_on = ap.AutopilotConfig(
        min_xsec_alpha_weight=0.08,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.45,
        enable_cusum_alpha_brake=True,
    )
    res_on = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_on",
        cfg=cfg_on,
        now_ms=now_ms,
        daily_closes={},
    )
    w_on = res_on["state"]["target_weights"]
    rt_on = res_on["state"]["risk_telemetry"]
    brake = rt_on["cusum_decay_brake"]
    assert brake["enabled"] is True
    assert "xsec_alpha_paper" in brake["braked_sleeves"]
    assert brake["sleeves"]["xsec_alpha_paper"]["observations"] == 15
    assert brake["sleeves"]["xsec_alpha_paper"]["status"] in {"warn", "quarantine"}
    assert brake["sleeves"]["xsec_alpha_paper"]["budget_scale"] < 1.0
    assert w_on["xsec_alpha_paper"] < w_off["xsec_alpha_paper"] * 0.5
    assert sum(w_on.values()) == pytest.approx(1.0, abs=1e-4)

    # 3. Opt-in via env HL_AP_ENABLE_CUSUM_BRAKE=true, and explicit False overrides env
    monkeypatch.setenv("HL_AP_ENABLE_CUSUM_BRAKE", "true")
    res_env = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_env",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
    )
    assert res_env["state"]["target_weights"]["xsec_alpha_paper"] == pytest.approx(
        w_on["xsec_alpha_paper"], abs=1e-4
    )
    res_override_false = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_override_false",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
        enable_cusum_alpha_brake=False,
    )
    assert res_override_false["state"]["target_weights"]["xsec_alpha_paper"] == pytest.approx(
        w_off["xsec_alpha_paper"], abs=1e-4
    )

    # 4. docker-compose.v2-dev.yml enables HL_AP_ENABLE_CUSUM_BRAKE safely on both workers
    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    for svc in ("worker-exec", "worker-batch"):
        env = compose["services"][svc]["environment"]
        assert env["HL_AP_ENABLE_CUSUM_BRAKE"] == "true"
        assert env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
        assert env["HL_TELEGRAM_ENABLED"] == "false"


# =========================================================================== 3. Promotion Gate Drift Normalization


def _make_clean_row(ts_ms: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "equity_usd": 250_000.0,
        "gross_intent_flow_usd": 80_000.0,
        "pretrade_netting_efficiency_pct": 18.0,
        "estimated_fee_savings_usd": 10.0,
        "net_dollar_frac": 0.002,
        "net_btc_beta": 0.005,
        "gross_leverage": 1.50,
        "solve_ms": 1.5,
        "converged": True,
        "treasury": {
            "required_margin_usd": 50_000.0,
            "free_collateral_usd": 200_000.0,
            "tier0_lending_usd": 192_500.0,
            "yield_stack_usd": 0.0,
            "hlp_vault_usd": 7_500.0,
            "unswept_cash_pct": 0.0,
            "hlp_weight": 0.03,
        },
    }
    row.update(overrides)
    return row


def test_promotion_gate_unit_gross_normalization_avoids_scale_false_block_but_blocks_directional_divergence() -> None:
    base_ms = 1_796_000_000_000
    history = [_make_clean_row(base_ms + i * 3_600_000) for i in range(169)]

    # 1. Material gross leverage mismatch (1.50 vs 0.35, ratio 4.29 > 1.25) with SAME directional weights:
    #    Raw L1 would be 1.15 (> 0.35), but the common-scale L1 is 0.00 -> READY (not falsely BLOCKED!)
    aligned_snap = _make_clean_row(
        base_ms + 168 * 3_600_000,
        target_weights={"BTC": -0.75, "BNB": 0.75},
        autopilot_weights={"BTC": -0.175, "BNB": 0.175},
    )
    verdict_ok = evaluate_unified_portfolio_promotion_gate(
        aligned_snap,
        history_rows=history[:-1] + [aligned_snap],
    )
    assert verdict_ok.status == "READY"
    assert verdict_ok.eligible_for_cutover is True
    assert verdict_ok.summary_metrics["weight_l1_drift_vs_autopilot"] == pytest.approx(0.0, abs=1e-6)

    # 2. Genuine directional divergence under gross leverage mismatch (flipped signs) -> STILL BLOCKED!
    diverged_snap = _make_clean_row(
        base_ms + 168 * 3_600_000,
        target_weights={"BTC": 0.75, "BNB": -0.75},
        autopilot_weights={"BTC": -0.175, "BNB": 0.175},
    )
    verdict_block = evaluate_unified_portfolio_promotion_gate(
        diverged_snap,
        history_rows=history[:-1] + [diverged_snap],
    )
    assert verdict_block.status == "BLOCKED"
    assert verdict_block.eligible_for_cutover is False
    # Flipped 0.35x book: the whole common-scale book (2 x 0.35 NAV) diverges.
    assert verdict_block.summary_metrics["weight_l1_drift_vs_autopilot"] == pytest.approx(0.70, abs=1e-6)
    assert any("weight_l1_drift_breach" in r for r in verdict_block.failed_reasons)

    # 3. Comparable gross leverages (ratio <= 1.25) retain exact raw L1 distance
    comparable_snap = _make_clean_row(
        base_ms + 168 * 3_600_000,
        target_weights={"BTC": 0.25, "ETH": -0.25},
        autopilot_weights={"BTC": 0.20, "ETH": -0.25},
    )
    verdict_raw = evaluate_unified_portfolio_promotion_gate(
        comparable_snap,
        history_rows=history[:-1] + [comparable_snap],
    )
    assert verdict_raw.status == "READY"
    assert verdict_raw.summary_metrics["weight_l1_drift_vs_autopilot"] == pytest.approx(0.05, abs=1e-6)


def test_unified_portfolio_tick_scales_intents_to_autopilot_budget_without_double_scaling(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    now_ms = 1_796_700_000_000

    # Standalone $50k sandbox with 1.0x gross ($25k ETH long / $25k SOL short),
    # while Autopilot allocates $25k (10% of $250k desk -> 0.5x sandbox scale)
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "betas": {"ETH": 1.0, "SOL": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 25_000.0, "alpha_bps": 25.0, "btc_beta": 1.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -25_000.0, "alpha_bps": -25.0, "btc_beta": 1.0},
            },
        },
    )
    _write_json(
        data_root / "hl_autopilot" / "state.json",
        {
            "equity_usd": 250_000.0,
            "sleeve_allocations_usd": {"xsec_alpha_paper": 25_000.0},
            "target_weights": {"xsec_alpha_paper": 0.10},
            "last_sleeve_equities": {"xsec_alpha_paper": 50_000.0},
        },
    )

    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.50,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
        ),
    )
    # Autopilot coin weights should be +/-0.05 (NOT double-scaled to +/-0.025)
    ap_w = state["autopilot_weights"]
    assert abs(ap_w["ETH"]) == pytest.approx(0.05, abs=0.01)
    assert abs(ap_w["SOL"]) == pytest.approx(0.05, abs=0.01)
    # Promotion gate should NOT be BLOCKED on weight_l1_drift_vs_autopilot
    assert state["promotion_gate"]["status"] != "BLOCKED"
    assert state["promotion_gate"]["summary_metrics"]["weight_l1_drift_vs_autopilot"] <= 0.35


# =========================================================================== 4. Live Shadow Candidates Auto-Discovery


def test_run_hl_shadow_tick_auto_populates_live_candidates_and_surfaces_in_v2_api(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_700_000_000
    _publish_snapshot(data_root, ts_ms=now_ms)

    # 1. With no live artifacts yet -> candidates_count == 0 (backward-compatible)
    rep_empty = shadow_cli.run_shadow_evaluation_tick(
        data_root,
        strategy_id="xs_meta",
        now_ms=now_ms,
    )
    assert rep_empty["candidates_count"] == 0
    assert rep_empty["auto_discovered_candidates"] is False

    # 2. Seed live hl_unified_portfolio/history.jsonl + state.json + hl_autopilot/ticks.parquet
    #    and hl_xs_meta_combiner/state.json
    hist_path = data_root / "hl_unified_portfolio" / "history.jsonl"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_rows = [
        {
            "observed_at_ms": now_ms - 7_200_000,
            "equity_usd": 250_000.0,
            "pretrade_netting_efficiency_pct": 24.0,
            "estimated_fee_savings_usd": 14.5,
            "gross_leverage": 0.42,
        },
        {
            "observed_at_ms": now_ms,
            "equity_usd": 250_000.0,
            "pretrade_netting_efficiency_pct": 28.0,
            "estimated_fee_savings_usd": 19.5,
            "gross_leverage": 0.44,
        },
    ]
    hist_path.write_text("\n".join(json.dumps(r) for r in hist_rows) + "\n", encoding="utf-8")
    _write_json(
        data_root / "hl_unified_portfolio" / "state.json",
        {
            "observed_at_ms": now_ms,
            "equity_usd": 250_000.0,
            "gross_leverage": 0.44,
            "target_weights": {"BTC": -0.10, "ETH": 0.10, "BNB": 0.08, "SOL": -0.08},
        },
    )
    (data_root / "hl_autopilot").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 7_200_000, "equity_usd": 250_000.0, "net_equity_usd": 250_000.0},
            {"tick_ms": now_ms, "equity_usd": 250_450.0, "net_equity_usd": 250_420.0},
        ]
    ).to_parquet(data_root / "hl_autopilot" / "ticks.parquet", index=False)

    _write_json(
        data_root / "hl_xs_meta_combiner" / "state.json",
        {
            "ts_ms": now_ms,
            "tick_count": 15,
            "pretrade_netting_efficiency_pct": 27.5,
            "cum_fee_savings_usd": 11.2,
            "cum_gross_flow_usd": 250_000.0,
            "cum_net_flow_usd": 185_000.0,
            "sleeve_results": {
                "xsec_alpha_paper": {"equity_usd": 50_000.0},
                "xs_funding_shock_paper": {"equity_usd": 50_000.0},
            },
            "allocations": [
                {"coin": "ETH", "external_net_delta_usd": 5_000.0},
                {"coin": "SOL", "external_net_delta_usd": -5_000.0},
            ],
        },
    )

    rep_live = shadow_cli.run_shadow_evaluation_tick(
        data_root,
        strategy_id="xs_meta",
        now_ms=now_ms + 1_000,
    )
    assert rep_live["candidates_count"] == 2
    assert rep_live["auto_discovered_candidates"] is True
    assert rep_live["snapshot_used"] is True
    decision_ids = {d["candidate_id"] for d in rep_live["decisions"]}
    assert decision_ids == {"unified_portfolio_smart_v2", "xs_meta_netted_v2"}
    assert "unified_portfolio_smart_v2" in rep_live["live_candidate_stats"]
    assert "xs_meta_netted_v2" in rep_live["live_candidate_stats"]
    assert rep_live["live_candidate_stats"]["unified_portfolio_smart_v2"]["history_ticks"] == 2
    assert rep_live["live_candidate_stats"]["unified_portfolio_smart_v2"]["autopilot_ticks"] == 2
    assert rep_live["live_candidate_stats"]["xs_meta_netted_v2"]["tick_count"] == 15

    # 3. Verify /api/v1/v2/architecture surfaces candidates_count >= 2 & live decisions
    api_app = create_app(data_root=data_root, build_sha="shadow-live-dev", warmup=False)
    client = TestClient(api_app)
    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    sh_block = resp.json()["shadow_runner"]
    assert sh_block["present"] is True
    assert sh_block["candidates_count"] >= 2
    assert {d["candidate_id"] for d in sh_block["decisions"]} == {
        "unified_portfolio_smart_v2",
        "xs_meta_netted_v2",
    }


def test_promotion_gate_l1_drift_stays_in_nav_units_for_books_below_1x() -> None:
    """Prod 2026-12-16: 14.5% vs 10.8% NAV coin books. Unit gross alone reported ~0.94."""
    base_ms = 1_796_000_000_000
    history = [_make_clean_row(base_ms + i * 3_600_000) for i in range(169)]

    def drift(target: dict[str, float], autopilot: dict[str, float]) -> float:
        snap = _make_clean_row(base_ms + 168 * 3_600_000, target_weights=target, autopilot_weights=autopilot)
        verdict = evaluate_unified_portfolio_promotion_gate(snap, history_rows=history[:-1] + [snap])
        return verdict.summary_metrics["weight_l1_drift_vs_autopilot"]

    # Ratio 1.34 > 1.25. Half of each book is different coins: unit-gross L1 1.0 x common scale 0.108.
    up = {"BTC": -0.03625, "ETH": 0.03625, "SOL": -0.03625, "BNB": 0.03625}
    ap = {"BTC": -0.027, "ETH": 0.027, "DOGE": -0.027, "AVAX": 0.027}
    assert drift(up, ap) == pytest.approx(0.108, abs=1e-6)
    # Just below the mismatch ratio the raw branch gives the same order of magnitude, not a jump.
    assert drift({k: v * 0.108 / 0.1450 * 1.2 for k, v in up.items()}, ap) < 0.35
    # Fully flipped levered books still block at any scale above 0.175x.
    assert drift({"BTC": 0.6, "ETH": -0.6}, {"BTC": -0.2, "ETH": 0.2}) == pytest.approx(0.8, abs=1e-6)
