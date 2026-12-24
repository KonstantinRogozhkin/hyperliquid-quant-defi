from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_hyperevm_yield_stack as hys
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import hl_testnet_executor as tex
from hl_quant import scheduler as sched
from hl_quant.diagnostics.doctor import compute_job_phase_sla
from hl_quant.hl_diagnostics_doctor import build_doctor_diagnostics_payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_wave3_autopilot_unstarves_xs_sleeves_yield_stack_priority_and_micro_alpha_zero() -> None:
    """BUG-01 + Yield-Stack starvation: XS sleeves & Yield Stack reach healthy targets without being raided by floors or idle sweep."""
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_693.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.4,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "returns": [],
        },
        "cex_dex_paper": {
            "active": True,
            "equity_usd": 100_050.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 0.06,
            "positions_count": 3,
            "returns": [],
        },
        "xsec_alpha_paper": {
            "active": True,
            "equity_usd": 50_565.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.2,
            "deployed_frac": 0.48,
            "positions_count": 18,
            "returns": [],
        },
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 50_885.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.2,
            "deployed_frac": 0.48,
            "positions_count": 21,
            "returns": [],
        },
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.0,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "internal_hlp_share": 0.25,
            "returns": [],
        },
        "micro_alpha_paper": {
            "active": True,
            "equity_usd": 25_114.0,
            "starting_capital_usd": 25_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "returns": [],
        },
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 5.94,
            "yield_stack_apr_pct": 10.51,
            "yield_stack_healthy": True,
            "yield_stack_protocol_count": 1,  # single Liminal issuer -> must respect 0.15 cap
            "yield_stack_protocol_aprs": {"liminal": 10.51},
        },
        "hlp_savings_reserve": {
            "active": True,
            "apr_pct": 8.66,
        },
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.22,
        stat_arb_pre_gate_cap_weight=0.28,
        stat_arb_post_gate_target_weight=0.28,
        stat_arb_post_gate_cap_weight=0.30,
        min_micro_alpha_weight=0.0,
        micro_alpha_pre_gate_cap_weight=0.0,
        micro_alpha_post_gate_target_weight=0.0,
        micro_alpha_post_gate_cap_weight=0.0,
        micro_alpha_unproven_cap_weight=0.0,
        min_healthy_cex_dex_weight=0.10,
        min_xs_funding_shock_weight=0.12,
        min_xsec_alpha_weight=0.08,
        max_tier0_reserve_weight=0.18,
        target_hlp_reserve_weight=0.18,
        max_hlp_reserve_weight=0.25,
        max_yield_stack_weight=0.20,
        max_single_protocol_yield_stack_weight=0.15,
        enable_yield_stack_priority_sweep=True,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        idle_sleeve_max_deployed_frac=0.30,
        sweep_all_idle_cash=False,
        max_idle_reserve_weight=0.80,
        max_directional_weight=0.10,
        min_crisis_cta_floor_weight=0.08,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)

    assert sum(w.values()) == pytest.approx(1.0, abs=0.002)
    assert w["micro_alpha_paper"] == pytest.approx(0.0, abs=1e-4)
    assert w["xs_funding_shock_paper"] >= 0.12 - 1e-4
    assert w["xsec_alpha_paper"] >= 0.08 - 1e-4
    assert w["stat_arb_paper"] >= 0.22 - 1e-4
    assert w["cex_dex_paper"] >= 0.10 - 1e-4
    # Single-protocol Liminal Yield Stack prioritized over 8.66% HLP and hard-capped at <= 0.15
    assert 0.10 <= w.get("hyperevm_yield_stack", 0.0) <= 0.15 + 1e-4
    assert w["tier0_lending_reserve"] >= 0.10 - 1e-4

    # A second protocol below Tier-0 (e.g. 5.0% <= 5.94%) MUST NOT lift the 0.15 single-issuer cap
    sleeves["tier0_lending_reserve"]["yield_stack_protocol_count"] = 2
    sleeves["tier0_lending_reserve"]["yield_stack_protocol_aprs"] = {"liminal": 10.51, "low_yield": 5.0}
    w_low = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w_low.get("hyperevm_yield_stack", 0.0) <= 0.15 + 1e-4

    # When >= 2 independent protocols qualify above Tier-0, Yield Stack can scale up to 0.20 with exact issuer-capped blended APR
    sleeves["tier0_lending_reserve"]["yield_stack_protocol_aprs"] = {"liminal": 10.51, "valantis": 8.50}
    w2 = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w2.get("hyperevm_yield_stack", 0.0) <= 0.20 + 1e-4
    assert w2.get("hyperevm_yield_stack", 0.0) >= w.get("hyperevm_yield_stack", 0.0)
    # Excess-APR-weighted allocation spreads across both qualifying issuers while respecting single_cap <= 0.15
    blended_20, proto_w = ap._compute_yield_stack_blended_apr(cfg, sleeves["tier0_lending_reserve"], 0.20)
    assert set(proto_w.keys()) == {"liminal", "valantis"}
    assert sum(proto_w.values()) == pytest.approx(0.20, abs=1e-4)
    assert proto_w["liminal"] > proto_w["valantis"] > 0.0
    assert proto_w["liminal"] <= 0.15 + 1e-6
    expected_blended = (proto_w["liminal"] * 10.51 + proto_w["valantis"] * 8.50) / 0.20
    assert blended_20 == pytest.approx(expected_blended, abs=1e-3)

    # Without explicit per-protocol APRs, retain strict 0.15 single-issuer cap even if protocol_count >= 2
    sleeves_no_map = dict(sleeves["tier0_lending_reserve"])
    sleeves_no_map.pop("yield_stack_protocol_aprs", None)
    assert ap._effective_yield_stack_cap(cfg, sleeves_no_map) == pytest.approx(0.15)


def test_wave3_autopilot_policy_floor_fast_path_and_anti_ping_pong(tmp_path: Path) -> None:
    """BUG-07: Safe >=6h non-reversing high-payback fast-path unlocks under-floor CTA & new XS sleeves without allowing <6h reversals."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 6.0, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0},
            "strategies": [
                {"name": "Liminal Basis (LIMUSD, Unlevered)", "rate_type": "Floating", "net_deposit_apr_pct": 10.5, "liq_buffer_pct": 100.0, "allocatable": True}
            ],
        },
    )
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 51_000.0,
            "starting_capital_usd": 50_000.0,
            "margin_locked_usd": 24_000.0,
            "swept_treasury_usd": 26_000.0,
            "cum_price_pnl_usd": 1_000.0,
            "cum_costs_usd": 40.0,
            "positions": {"BTC": {"notional_usd": 20_000.0, "side": "long"}},
            "ticks": 24,
        },
    )
    t0 = 1_796_000_000_000
    closes = {c: [100.0 * (0.99 ** i) for i in range(60)] for c in ap.CTA_UNIVERSE}

    cfg = ap.AutopilotConfig(
        yield_stack_rebalance_cost_bps=0.0,  # legacy free stack leg: this test pins other rebalance logic
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=8.0,
        rebalance_l1_deadband_pct=10.0,
        max_rebalance_payback_days=2.8,
        min_rebalance_gain_to_cost_ratio=2.0,
        target_weight_ewma_alpha=0.3,
        max_directional_weight=0.10,
        min_crisis_cta_floor_weight=0.08,
        min_xsec_alpha_weight=0.12,
        max_yield_stack_weight=0.15,
        max_single_protocol_yield_stack_weight=0.15,
        enable_yield_stack_priority_sweep=True,
        enable_policy_floor_fast_path=True,
        use_sleeve_maker_rebalance_costs=True,
        min_tick_spacing_min=5.0,
    )
    # Seed state with last rebalance 4h ago (must stay blocked <6h), xsec=0%, cta=5%
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "hwm_share_price": 1.0,
            "shares": 250_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "last_rebalance_deltas": {"tier0_lending_reserve": -0.10, "crisis_cta": 0.05, "xsec_alpha_paper": 0.0},
            "target_weights": {"tier0_lending_reserve": 0.95, "crisis_cta": 0.05, "xsec_alpha_paper": 0.0},
            "sleeve_allocations_usd": {"tier0_lending_reserve": 237_500.0, "crisis_cta": 12_500.0, "xsec_alpha_paper": 0.0},
            "cta_state": {"weights": {"BTC": -0.4}, "cum_cost_usd": 0.0},
        },
    )

    # At +4h (< 6h floor): fast-path MUST remain blocked!
    r_4h = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=closes)
    assert r_4h["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_4h["state"]["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"
    # EWMA accelerated ramp moved xsec_alpha_paper up cleanly (>= 0.75 * target)
    assert r_4h["state"]["target_weights"]["xsec_alpha_paper"] >= 0.08

    # At +8h (>= 6h, non-reversing, high payback): fast-path MUST unlock deployment!
    r_8h = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0 + 8 * 3_600_000, daily_closes=closes)
    assert r_8h["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_8h["state"]["actual_weights"]["xsec_alpha_paper"] >= 0.08
    assert isinstance(r_8h["state"].get("last_rebalance_deltas"), dict)


def test_wave3_yield_stack_30d_smoothing_tvl_gate_and_valantis_cooldown() -> None:
    """DeFiLlama apyMean30d clamps 1-day spikes; TVL < $2M filtered; Valantis 14d cooldown gated unless >= LIMUSD + 2%."""
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            return httpx.Response(200, json=[{"universe": [{"name": "HYPE"}]}, [{"markPx": "50.0", "funding": "0.0000125"}]])
        if "lendBorrow" in url:
            return httpx.Response(200, json=[])
        if "yields.llama.fi/pools" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"pool": "p-lim", "chain": "Hyperliquid L1", "project": "liminal-basis", "symbol": "LIMUSD", "tvlUsd": 9_500_000, "apy": 10.55, "apyMean30d": 10.51},
                        {"pool": "p-lim-tiny", "chain": "Hyperliquid L1", "project": "liminal-basis", "symbol": "LIMUSD", "tvlUsd": 500_000, "apy": 45.0, "apyMean30d": 45.0},
                        {"pool": "p-morpho", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "FEUSDCV2", "tvlUsd": 12_000_000, "apy": 11.46, "apyMean30d": 5.94},
                        {"pool": "p-val", "chain": "Hyperliquid L1", "project": "valantis-sthype-restaking", "symbol": "STHYPE", "tvlUsd": 7_000_000, "apy": 9.0, "apyMean30d": 5.16},
                        {"pool": "p-hlp", "chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 150_000_000, "apy": 8.71, "apyMean30d": 16.75},
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)

    assert inp.morpho_feusd_apy_pct == pytest.approx(5.94)  # 1-day 11.46% spike clamped to 30d mean 5.94%
    assert inp.liminal_limusd_apy_pct == pytest.approx(10.51)  # tiny $500k 45% pool rejected by $2M TVL gate
    assert inp.valantis_sthype_apy_pct == pytest.approx(5.16)
    assert inp.hlp_apr_pct == pytest.approx(8.71)  # min(live 8.71, 30d 16.75) = 8.71% conservative

    strats = hys.build_hyperevm_yield_strategies(inp, perp_leverage=2.0)
    val_row = next(s for s in strats if "Valantis stHYPE" in s.name)
    # (5.16 + 10.95) * (2/3) = 10.74% < LIMUSD 10.51% + 2.0% cooldown edge -> gated
    assert val_row.allocatable is False
    assert "Cooldown-Gated" in val_row.rate_type


def test_wave3_doctor_inv02_inv04_micro_alpha_bridge_and_sla(tmp_path: Path) -> None:
    """BUG-04 (INV-02), BUG-05 (micro_alpha PnL bridge & :01/:05 SLA), BUG-10 (INV-04 EWMA alignment)."""
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)

    # 1. micro_alpha SLA accepts :01:05 and :05:10 when scheduled as 1,5,15,56, but still violates :03:13
    s01 = compute_job_phase_sla({"name": "micro_alpha_paper", "enabled": True, "state": "ok", "cron_expr": "1,5,15,56 * * * *", "last_started_at_utc": "2026-12-05 14:01:05 UTC"}, now_utc=datetime(2026, 12, 5, 14, 10, tzinfo=timezone.utc))
    s05 = compute_job_phase_sla({"name": "micro_alpha_paper", "enabled": True, "state": "ok", "cron_expr": "1,5,15,56 * * * *", "last_started_at_utc": "2026-12-05 14:05:10 UTC"}, now_utc=datetime(2026, 12, 5, 14, 10, tzinfo=timezone.utc))
    s03 = compute_job_phase_sla({"name": "micro_alpha_paper", "enabled": True, "state": "ok", "cron_expr": "1,5,15,56 * * * *", "last_started_at_utc": "2026-12-05 14:03:13 UTC"}, now_utc=datetime(2026, 12, 5, 14, 10, tzinfo=timezone.utc))
    assert s01["domain_sla_status"] == "ok"
    assert s05["domain_sla_status"] == "ok"
    assert s03["domain_sla_status"] == "violated"

    # 2. Seed workspace: 1 one-way low-cost Tier-0 deploy ($135.4k, cost $1.58), CEXxDEX VVV held 24h (spot 0.36%, EWMA 26.66%),
    #    micro_alpha with cum_settlement_price_pnl_usd = +111.83 vs costs = 14.56
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_691.0,
            "net_equity_usd": 250_590.0,
            "cum_rebalance_cost_usd": 1.58,
            "last_tick_ms": now_ms,
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_cum_pnl_usd": {"cex_dex_paper": 691.0},
            "sleeves": [{"name": "cex_dex_paper", "actual_weight_pct": 100.0, "allocation_usd": 250_691.0}],
            "risk_telemetry": {"tier0_lending_apr_pct": 7.12, "tier0_reserve_pct": 12.0, "hlp_reserve_pct": 20.0},
        },
    )
    pd.DataFrame(
        [
            {
                "ts_ms": now_ms - 3_600_000,
                "turnover_usd": 135_375.9,
                "cost_usd": 1.58,
                "before_weights_json": json.dumps({"tier0_lending_reserve": 0.62, "hlp_savings_reserve": 0.38}),
                "after_weights_json": json.dumps({"tier0_lending_reserve": 0.12, "hlp_savings_reserve": 0.88}),
            }
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet", index=False)
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_050.0,
            "last_tick_ms": now_ms,
            "positions": {
                "VVV": {
                    "coin": "VVV",
                    "cex_venue": "bybit",
                    "short_hl": True,
                    "notional_usd": 8_000.0,
                    "margin_locked_usd": 4_000.0,
                    "hours_held": 24.9,
                    "live_spread_apr_pct": 0.36,
                    "ewma_spread_apr_pct": 26.66,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_114.66,
            "cum_funding_usd": 2.48,
            "cum_settlement_capture_usd": 2.48,
            "cum_settlement_price_pnl_usd": 111.83,
            "cum_idle_yield_usd": 14.91,
            "cum_costs_usd": 14.56,
            "last_tick_ms": now_ms,
            "positions": {},
        },
    )
    doc = build_doctor_diagnostics_payload(tmp_path)
    invs = {i["id"]: i for i in doc["invariants"]}
    assert invs["INV-02"]["status"] == "PASS"
    assert invs["INV-04"]["status"] == "PASS"

    # Direct PnL bridge verification for micro_alpha_paper (0.127x, NOT 5.87x!)
    bridge = ar._compute_row_pnl_bridge(
        tmp_path,
        "micro_alpha_paper",
        {"id": "micro_alpha_paper", "equity_usd": 25_114.66},
        tier0_apr=7.12,
        parquet_cache={},
    )
    assert bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(111.83, abs=0.05)
    assert bridge["cost_to_gross_alpha_ratio"] < 0.20


def test_wave3_trades_schema_additive_symbol_venue_direction_and_payback_xs(tmp_path: Path) -> None:
    """BUG-09 (/api/v1/trades additive symbol/venue/direction) + hl_payback XS sleeve inclusion."""
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_706.0,
            "swept_treasury_usd": 25_000.0,
            "cum_price_pnl_usd": 750.0,
            "cum_costs_usd": 44.0,
            "last_tick_ms": now_ms,
            "positions": {
                "SOL": {"coin": "SOL", "side": "long", "notional_usd": 5_000.0, "opened_ms": now_ms - 3_600_000, "hours_held": 1.0}
            },
        },
    )
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {"starting_capital_usd": 100_000.0, "equity_usd": 100_500.0, "last_tick_ms": now_ms, "positions": {}},
    )
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 7_200_000, "action": "OPEN", "pair_id": "ETH/BTC", "sign_a": 1.0, "notional_usd": 10_000.0, "cost_usd": 2.0},
            {"ts_ms": now_ms - 3_600_000, "action": "CLOSE", "pair_id": "ETH/BTC", "sign_a": 1.0, "notional_usd": 10_000.0, "hold_hours": 1.0, "cost_usd": 2.0, "net_pnl_usd": 40.0, "paid_back": True, "reason": "mean_reverted"},
        ]
    ).to_parquet(tmp_path / "hl_stat_arb_paper" / "trades.parquet", index=False)

    payload = td.build_trades_payload(tmp_path, status="all", limit=50)
    by_strat = {t["strategy"]: t for t in payload["trades"]}
    assert by_strat["xsec_alpha_paper"]["symbol"] == "SOL"
    assert by_strat["xsec_alpha_paper"]["venue"] == "hyperliquid"
    assert by_strat["xsec_alpha_paper"]["direction"] == "long"
    assert by_strat["xsec_alpha_paper"]["pair"] == "SOL"  # legacy field preserved
    assert by_strat["stat_arb_paper"]["symbol"] == "ETH/BTC"
    assert by_strat["stat_arb_paper"]["venue"] == "hyperliquid"
    assert by_strat["stat_arb_paper"]["direction"] == "long_a_short_b"

    # hl_payback includes xsec_alpha_paper inside Autopilot daily carry
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_500.0,
            "net_equity_usd": 250_500.0,
            "last_tick_ms": now_ms,
            "sleeves": [{"name": "xsec_alpha_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_000.0}],
            "risk_telemetry": {"tier0_lending_apr_pct": 7.0},
        },
    )
    pb_out = pb.build_payback_payload(tmp_path)
    ap_pb = next(s for s in pb_out["strategies"] if s["strategy_id"] == "autopilot")
    assert ap_pb["gross_carry_per_day_usd"] > 5.0


def test_wave3_spot_perp_zero_phantom_collateral_and_whipsaw_guard(tmp_path: Path) -> None:
    """Zero phantom UETH/UBTC collateral APR + underwater_roe_passive_exit does NOT whipsaw-close when live funding > Tier0 + 2%."""
    # Production CLI / scheduler passes 0.0% for Unit-bridged UETH/UBTC (no phantom collateral yield)
    import inspect
    from scripts.analytics import run_hl_spot_perp_paper_tick as sp_cli

    sp_sig = inspect.signature(sp_cli.main)
    assert sp_sig.parameters["default_ueth_collateral_apr_pct"].default.default == 0.0
    assert sp_sig.parameters["default_ubtc_collateral_apr_pct"].default.default == 0.0
    cfg_zero_phantom = spa.SpotPerpPaperConfig(
        default_ueth_collateral_apr_pct=0.0,
        default_ubtc_collateral_apr_pct=0.0,
    )
    assert spa._resolve_spot_collateral_apr_pct("ETH", "UETH", {}, cfg_zero_phantom) == 0.0
    assert spa._resolve_spot_collateral_apr_pct("BTC", "UBTC", {}, cfg_zero_phantom) == 0.0

    # Seed open HYPE position with lagging EWMA (5.98%) while live funding bounced to +23.8% vs Tier-0 11.0% -> MUST HOLD!
    sp_dir = tmp_path / "hl_spot_perp_paper"
    t0 = 1_796_000_000_000
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"morpho_feusd_apy_pct": 11.0, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 10.0}},
    )
    _write_json(
        sp_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "hlp_reserve_usd": 25_000.0,
            "free_cash_usd": 60_000.0,
            "swept_treasury_usd": 0.0,
            "last_tick_ms": t0,
            "ewma_24h_apr_by_symbol": {"HYPE": {"val": 5.98, "last_ms": t0, "samples": 24}},
            "positions": {
                "HYPE": {
                    "base_symbol": "HYPE",
                    "spot_pair": "@107",
                    "spot_token": "HYPE",
                    "asset_tier": "Crypto - Large Cap",
                    "direction": "forward",
                    "qty": 500.0,
                    "entry_spot_px": 20.0,
                    "entry_perp_px": 20.0,
                    "last_spot_px": 20.0,
                    "last_perp_px": 20.0,
                    "spot_notional_usd": 10_000.0,
                    "spot_collateral_usd": 10_000.0,
                    "perp_notional_usd": 10_000.0,
                    "perp_margin_usd": 4_000.0,
                    "max_leverage": 10,
                    "hours_held": 60.0,
                    "opened_ms": t0 - 60 * 3_600_000,
                    "last_accrual_ms": t0,
                    "entry_cost_usd": 5.0,
                    "cum_cost_usd": 5.0,
                    "cum_funding_usd": 25.0,
                    "cum_basis_mtm_usd": 0.0,
                    "payback_achieved": True,
                }
            },
        },
    )
    hype_mkt = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 20.0,
            "perp_mark_px": 20.0,
            "perp_oracle_px": 20.0,
            "funding_rate_h": 23.8 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 50_000_000.0,
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 100_000_000.0,
        }
    ]
    cfg = spa.SpotPerpPaperConfig(
        enable_passive_underwater_roe_exit=True,
        require_capital_adjusted_hurdle=True,
        exit_confirm_ticks=1,
        min_streak_spacing_hours=0.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_yield_bearing_collateral=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        markets=hype_mkt,
        book_fetcher=lambda _k: ([(19.998, 5000.0)], [(20.002, 5000.0)]),
        hlp_summary=(10.0, 150_000_000.0),
    )
    assert "HYPE" in res["state"]["positions"]


def test_wave3_hyperevm_structural_usdt0_peg_and_khype_algebra_depeg(monkeypatch: pytest.MonkeyPatch) -> None:
    """USDT0 -10 bps structural equilibrium is NOT flagged as dislocation; Nest Algebra kHYPE depeg >= 25 bps triggers cleanly."""
    monkeypatch.setattr(evm, "rpc_call", lambda client, method, params, rpc_url="": "0x3e7" if method == "eth_chainId" else "0x10")
    monkeypatch.setattr(evm, "eth_call", lambda client, to, data, rpc_url="": "0x")
    monkeypatch.setattr(evm, "fetch_stable_peg_usdt0_per_usdc", lambda client, rpc_url="": (1.00105, 1.0, "mock"))
    with httpx.Client() as client:
        h_eq = evm.fetch_hyperevm_chain_health(client)
    assert h_eq.usdt0_peg_discount_bps == pytest.approx(10.5)
    assert h_eq.usdt0_dislocation_bps == pytest.approx(0.5)
    assert h_eq.usdt0_dislocation_actionable is False

    monkeypatch.setattr(evm, "fetch_stable_peg_usdt0_per_usdc", lambda client, rpc_url="": (1.0026, 1.0, "mock"))
    with httpx.Client() as client:
        h_dis = evm.fetch_hyperevm_chain_health(client)
    assert h_dis.usdt0_dislocation_bps == pytest.approx(16.0)
    assert h_dis.usdt0_dislocation_actionable is True

    # Test Nest Algebra globalState() + ERC-20 balanceOf real TVL check for kHYPE/WHYPE
    whype_addr = evm.HYPEREVM_TOKENS["WHYPE"][0].lower()
    khype_addr = "0xfd739d4e423301ce9385c1fb88505bc9d61c15dc"
    # kHYPE = 1.0240 WHYPE (~41 bps discount vs 1.0282 NAV anchor)
    # token0 = WHYPE, token1 = kHYPE => sqrtPriceX96 = sqrt(1 / 1.0240) * 2^96
    import math

    sq_nest = int(math.sqrt(1.0 / 1.0240) * (2**96))
    sq_hex = "0x" + hex(sq_nest)[2:].rjust(64, "0")
    liq_hex = "0x" + hex(int(5e24))[2:].rjust(64, "0")
    bal_hex = "0x" + hex(int(40_000 * 1e18))[2:].rjust(64, "0")

    def fake_eth_call(_client: httpx.Client, to: str, data: str, rpc_url: str = "") -> str:
        if data == evm.SEL_TOKEN0:
            return "0x" + whype_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_TOKEN1:
            return "0x" + khype_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_GLOBAL_STATE:
            return sq_hex
        if data == evm.SEL_SLOT0:
            return sq_hex
        if data == evm.SEL_LIQUIDITY:
            return liq_hex
        if data.startswith(evm.SEL_BALANCE_OF):
            return bal_hex
        return "0x0"

    monkeypatch.setattr(evm, "eth_call", fake_eth_call)
    with httpx.Client() as client:
        opps = evm.scan_lst_depeg_opportunities(client, hype_usd=50.0, nav_anchor_ratio=1.0282)
    assert len(opps) == 2
    assert opps[0].onchain_tvl_usd > 3_000_000.0
    assert opps[0].nav_discount_bps == pytest.approx(40.85, abs=0.5)
    assert opps[0].dex_reversion_actionable is True
    assert opps[0].unstake_hedge_actionable is False

    # Regression (Codex P2): thin $102 pool quoting 1.04 must NOT override explicit 1.0282 NAV anchor OR unqualified fallback
    nest_addr = evm.LST_DEPEG_POOLS[0][1].lower()
    sq_at_nav = "0x" + hex(int(math.sqrt(1.0 / 1.0282) * (2**96)))[2:].rjust(64, "0")
    sq_thin_hi = "0x" + hex(int(math.sqrt(1.0 / 1.0400) * (2**96)))[2:].rjust(64, "0")
    bal_healthy = "0x" + hex(int(40_000 * 1e18))[2:].rjust(64, "0")
    bal_thin = "0x" + hex(int(1 * 1e18))[2:].rjust(64, "0")  # ~$102 TVL at $50 HYPE

    def fake_eth_call_mixed(_client: httpx.Client, to: str, data: str, rpc_url: str = "") -> str:
        if data == evm.SEL_TOKEN0:
            return "0x" + whype_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_TOKEN1:
            return "0x" + khype_addr.replace("0x", "").rjust(64, "0")
        if data in (evm.SEL_GLOBAL_STATE, evm.SEL_SLOT0):
            return sq_at_nav if to.lower() == nest_addr else sq_thin_hi
        if data == evm.SEL_LIQUIDITY:
            return liq_hex
        if data.startswith(evm.SEL_BALANCE_OF):
            holder = "0x" + data[-40:].lower()
            return bal_healthy if holder == nest_addr else bal_thin
        return "0x0"

    monkeypatch.setattr(evm, "eth_call", fake_eth_call_mixed)
    with httpx.Client() as client:
        opps_auth = evm.scan_lst_depeg_opportunities(client, hype_usd=50.0, nav_anchor_ratio=1.0282)
        opps_fallback = evm.scan_lst_depeg_opportunities(client, hype_usd=50.0, nav_anchor_ratio=None)
    nest_auth = next(o for o in opps_auth if o.pool_address.lower() == nest_addr)
    assert nest_auth.nav_anchor_price == pytest.approx(1.0282, abs=1e-5)
    assert abs(nest_auth.nav_discount_bps) < 0.5
    assert nest_auth.unstake_hedge_actionable is False
    nest_fb = next(o for o in opps_fallback if o.pool_address.lower() == nest_addr)
    assert nest_fb.nav_anchor_price == pytest.approx(1.0282, abs=1e-4)
    assert nest_fb.unstake_hedge_actionable is False

    # Regression (Codex P2): verified zero ERC-20 balances must report onchain_tvl_usd=0.0 and FAIL the $50k TVL gate
    usdc_addr = evm.HYPEREVM_TOKENS["USDC"][0].lower()
    usdt0_addr = evm.HYPEREVM_TOKENS["USDT0"][0].lower()
    sq_usdt0_1003 = "0x" + hex(int(math.sqrt(1.003) * (2**96)))[2:].rjust(64, "0")
    liq_stable_hex = "0x" + hex(int(1e15))[2:].rjust(64, "0")

    def fake_eth_call_zero_bal(_client: httpx.Client, to: str, data: str, rpc_url: str = "") -> str:
        if data == evm.SEL_TOKEN0:
            return "0x" + usdc_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_TOKEN1:
            return "0x" + usdt0_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_SLOT0:
            return sq_usdt0_1003
        if data == evm.SEL_LIQUIDITY:
            return liq_stable_hex
        if data.startswith(evm.SEL_BALANCE_OF):
            return "0x" + ("0" * 64)
        return "0x0"

    monkeypatch.setattr(evm, "eth_call", fake_eth_call_zero_bal)
    with httpx.Client() as client:
        stable_opps = evm.scan_stable_peg_sweep_opportunities(client)
    assert stable_opps
    assert stable_opps[0].onchain_tvl_usd == pytest.approx(0.0)
    assert stable_opps[0].dislocation_executable is False


def test_wave3_scheduler_wave3_pra_flags_and_testnet_audit_target_weights(tmp_path: Path) -> None:
    """Verify scheduler wires Wave-3 PR A flags cleanly and testnet executor persists target_weights in audit JSONL."""
    jobs = {j.name: j for j in sched.build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("."), tmp_path, False)
    assert "--min-xs-funding-shock-weight" in ap_cmd
    assert "--min-xsec-alpha-weight" in ap_cmd
    assert "--max-single-protocol-yield-stack-weight" in ap_cmd
    assert "--enable-yield-stack-priority-sweep" in ap_cmd
    assert "--enable-policy-floor-fast-path" in ap_cmd
    assert "--sweep-all-idle-cash" in ap_cmd

    sa_cmd = jobs["stat_arb_paper"].build_command(Path("."), tmp_path, False)
    assert "--max-entry-z-accel" in sa_cmd
    assert "--max-adverse-funding-apr-pct" in sa_cmd
    assert "--allow-negative-funding" in sa_cmd

    sp_cmd = jobs["spot_perp_paper"].build_command(Path("."), tmp_path, False)
    assert "--hurdle-amortization-days" in sp_cmd
    assert "--default-ueth-collateral-apr-pct" in sp_cmd
    assert "--min-hold-hours-before-passive-uw-exit" in sp_cmd

    # Testnet audit log persists target_weights even in dry_run cycle
    audit_path = tmp_path / "hl_testnet_audit.jsonl"
    account = tex.AccountSnapshot(
        equity_usd=950.0,
        free_margin_usd=950.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    meta = {
        "BTC": tex.AssetSpec(coin="BTC", sz_decimals=4, max_leverage=40),
        "ETH": tex.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25),
    }
    bbo = {
        "BTC": (50_000.0, 50_002.0, 1_796_000_000_000),
        "ETH": (3_000.0, 3_000.5, 1_796_000_000_000),
    }
    summary = tex.execute_rebalance_cycle(
        account,
        {"BTC": 0.20, "ETH": -0.20},
        meta,
        bbo,
        tex.DryRunAdapter(),
        limits=tex.RiskLimits.strict_testnet_alo(),
        audit_log_path=audit_path,
        data_root=tmp_path,
        now_ms=1_796_000_000_000,
    )
    assert "target_weights" in summary
    rec = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["target_weights"]["BTC"] == pytest.approx(0.20)
    assert rec["target_weights"]["ETH"] == pytest.approx(-0.20)
