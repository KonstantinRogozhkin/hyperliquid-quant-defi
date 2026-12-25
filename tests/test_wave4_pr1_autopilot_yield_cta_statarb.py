"""Regression test suite for Wave-4 PR 1 (Autopilot lockup/churn/netting, Yield Stack v2, CTA v4, Stat-Arb v4, Telemetry/Doctor/API)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as risk
from hl_quant import hl_autopilot as ap
from hl_quant import hl_diagnostics_doctor as doc_mod
from hl_quant import hl_hyperevm_yield_stack as hys
from hl_quant import hl_payback as pb
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.api import app as api_app
from hl_quant.diagnostics import doctor as inv_doc


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_khype_borrow_ignores_sub_2m_dust_pool() -> None:
    """A $20k 46.37% Morpho dust pool must not poison khype_borrow_apr_pct over a $2.93M 6.80% liquid pool."""

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            body = json.loads(req.content.decode()) if req.content else {}
            if body.get("type") == "fundingHistory":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[{"universe": [{"name": "HYPE"}]}, [{"markPx": "57.5", "funding": "0.0000125"}]],
            )
        if "yields.llama.fi/pools" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"pool": "p-khype", "chain": "Hyperliquid L1", "project": "kinetiq-khype", "symbol": "KHYPE", "tvlUsd": 500_000_000, "apy": 1.97},
                        {"pool": "p-dust", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "KHYPE", "tvlUsd": 20_000, "apy": 0.0},
                        {"pool": "p-liquid-usdt0", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "KHYPE-USDT0", "tvlUsd": 2_930_000, "apy": 5.5},
                        {"pool": "p-felix-whype", "chain": "Hyperliquid L1", "project": "felix-cdp", "symbol": "WHYPE", "tvlUsd": 12_800_000, "apy": 0.0},
                        {"pool": "p-hlp", "chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 148_000_000, "apy": 9.04},
                        # Cross-chain vetted pools & trap exclusions
                        {"pool": "p-gtusdgp", "chain": "Arbitrum", "project": "morpho-blue", "symbol": "GTUSDGP", "tvlUsd": 52_000_000, "apy": 9.74, "apyMean30d": 8.02, "apyBase": 5.5, "ilRisk": "no"},
                        {"pool": "p-fluid", "chain": "Ethereum", "project": "fluid-lite", "symbol": "USDC", "tvlUsd": 32_000_000, "apy": 9.24, "apyMean30d": 7.71, "apyBase": 9.24, "ilRisk": "no"},
                        {"pool": "p-axis", "chain": "Ethereum", "project": "axis-finance", "symbol": "SUSDX", "tvlUsd": 36_600_000, "apy": 13.45, "apyMean30d": 13.04, "apyBase": 13.45, "ilRisk": "no"},
                        {"pool": "p-trap-sky", "chain": "Ethereum", "project": "sky-lending", "symbol": "STUSDS", "tvlUsd": 140_000_000, "apy": 19.04, "apyBase": 19.04, "ilRisk": "no"},
                        {"pool": "p-trap-3jane", "chain": "Ethereum", "project": "3jane-lending", "symbol": "USD3", "tvlUsd": 20_000_000, "apy": 22.0, "apyBase": 22.0, "ilRisk": "no"},
                    ]
                },
            )
        if "lendBorrow" in url:
            return httpx.Response(
                200,
                json=[
                    {"pool": "p-dust", "apyBaseBorrow": 46.37, "apyRewardBorrow": 0.0, "totalSupplyUsd": 20_000, "totalBorrowUsd": 19_000},
                    {"pool": "p-liquid-usdt0", "apyBaseBorrow": 6.80, "apyRewardBorrow": 0.0, "totalSupplyUsd": 2_930_000, "totalBorrowUsd": 2_100_000},
                    {"pool": "p-felix-whype", "apyBaseBorrow": 3.85, "apyRewardBorrow": 0.0, "totalSupplyUsd": 12_800_000, "totalBorrowUsd": 6_000_000},
                ],
            )
        if "ethena.fi" in url:
            return httpx.Response(200, json={"avg30dSusdeYield": {"value": 4.83}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)

    # The 46% dust pool is ignored, and so is Felix WHYPE at 3.85%: that loan is not against kHYPE.
    assert inp.khype_borrow_apr_pct == pytest.approx(6.80)
    assert inp.susde_live_apr_pct == pytest.approx(4.83)
    assert inp.arb_morpho_gtusdgp_apy_pct == pytest.approx(8.02)
    assert inp.eth_fluid_lite_usdc_apy_pct == pytest.approx(7.71)
    assert inp.axis_susdx_apy_pct == pytest.approx(13.04)


def test_pendle_v2_pt_parser_filters_excluded_traps_and_illiquid() -> None:
    """Rejects trap assets, illiquid PTs (<$2M), and <14d/>120d TTM while admitting vetted liquid PTs."""
    now_ms = 1_796_490_000_000  # 2026-12-05
    day_ms = 86_400_000
    raw = [
        {"chainId": 42161, "name": "sUSDai", "expiry": now_ms + 81 * day_ms, "details": {"impliedApy": 0.1422, "liquidity": {"usd": 2_440_000}, "totalTvl": {"usd": 24_000_000}}},
        {"chainId": 1, "name": "strUSD", "expiry": now_ms + 81 * day_ms, "details": {"impliedApy": 0.1063, "liquidity": {"usd": 3_340_000}}},
        {"chainId": 1, "name": "sUSDx", "expiry": now_ms + 109 * day_ms, "details": {"impliedApy": 0.1053, "liquidity": {"usd": 2_650_000}}},
        {"chainId": 1, "name": "siUSD", "expiry": now_ms + 32 * day_ms, "details": {"impliedApy": 0.0831, "liquidity": {"usd": 18_390_000}}},
        {"chainId": 999, "name": "kHYPE", "expiry": now_ms + 109 * day_ms, "details": {"impliedApy": 0.0358, "liquidity": {"usd": 860_000}}},
        # Must be rejected:
        {"chainId": 1, "name": "sUSDfr", "expiry": now_ms + 60 * day_ms, "details": {"impliedApy": 0.2346, "liquidity": {"usd": 5_000_000}}},
        {"chainId": 1, "name": "USD3", "expiry": now_ms + 60 * day_ms, "details": {"impliedApy": 0.20, "liquidity": {"usd": 5_000_000}}},
        {"chainId": 1, "name": "apyUSD", "expiry": now_ms + 60 * day_ms, "details": {"impliedApy": 0.157, "liquidity": {"usd": 5_000_000}}},
        {"chainId": 1, "name": "stUSDS", "expiry": now_ms + 60 * day_ms, "details": {"impliedApy": 0.19, "liquidity": {"usd": 50_000_000}}},
        {"chainId": 1, "name": "sUSDai", "expiry": now_ms + 81 * day_ms, "details": {"impliedApy": 0.18, "liquidity": {"usd": 900_000}}},  # < $2M liq
        {"chainId": 1, "name": "siUSD", "expiry": now_ms + 7 * day_ms, "details": {"impliedApy": 0.12, "liquidity": {"usd": 10_000_000}}},  # < 14d TTM
    ]
    parsed = hys.parse_pendle_v2_pt_markets(raw, now_ms=now_ms)
    groups = {m["issuer_group"] for m in parsed}
    assert groups == {"usdai", "tori", "axis", "infinifi", "kinetiq"}
    by_g = {m["issuer_group"]: m for m in parsed}
    assert by_g["usdai"]["net_deposit_apr_pct"] == pytest.approx(13.72, abs=0.01)
    assert by_g["tori"]["net_deposit_apr_pct"] == pytest.approx(10.23, abs=0.01)
    assert by_g["infinifi"]["net_deposit_apr_pct"] == pytest.approx(7.91, abs=0.01)


def test_yield_stack_issuer_group_aliasing_and_diversified_weights(tmp_path: Path) -> None:
    """LIMUSD/xHYPE/roxLIM share ONE liminal cap <= 0.05; 12.36% spreads across >= 3 issuers; sub-Tier0 gets 0%."""
    data_root = tmp_path / "paper"
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 12_500_000.0, "hlp_apr_pct": 9.04},
            "strategies": [
                {"name": "Liminal Basis (LIMUSD, Unlevered)", "rate_type": "Floating", "net_deposit_apr_pct": 10.48, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"},
                {"name": "Morpho roxLIM Vault", "rate_type": "Floating", "net_deposit_apr_pct": 10.20, "liq_buffer_pct": 100.0, "allocatable": True},
                {"name": "Pendle PT-sUSDai (Arbitrum, 81d)", "rate_type": "Fixed (Pendle PT)", "net_deposit_apr_pct": 13.72, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "usdai"},
                {"name": "Axis sUSDx", "rate_type": "Floating", "net_deposit_apr_pct": 12.64, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "axis"},
                {"name": "Pendle PT-strUSD (Ethereum, 81d)", "rate_type": "Fixed (Pendle PT)", "net_deposit_apr_pct": 10.23, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "tori"},
                {"name": "Low Yield Vault", "rate_type": "Floating", "net_deposit_apr_pct": 5.00, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "low_issuer"},
            ],
        },
    )
    sleeves = ap.collect_desk_sleeve_metrics(data_root)
    t0_info = sleeves["tier0_lending_reserve"]
    assert "roxlim" not in t0_info["yield_stack_protocol_aprs"]
    assert t0_info["yield_stack_protocol_aprs"]["liminal"] == pytest.approx(10.48)

    cfg = ap.AutopilotConfig(
        max_yield_stack_weight=0.20,
        max_single_protocol_yield_stack_weight=0.05,
        yield_stack_min_apr_pct=5.8,
    )
    blended, proto_w = ap._compute_yield_stack_blended_apr(cfg, t0_info, 0.1236)
    assert len(proto_w) >= 3
    assert "low_issuer" not in proto_w
    assert all(w <= 0.05 + 1e-6 for w in proto_w.values())
    assert sum(proto_w.values()) == pytest.approx(0.1236, abs=1e-4)
    assert blended > 10.5


def test_hlp_lockup_priority_absorbs_yield_stack_before_xs_alpha_and_preserves_tier0_floor() -> None:
    """Ascending-APR lockup waterfall slashes passive Yield Stack before 20%+ XS sleeves and preserves >=5% Tier-0 floor."""
    target = {
        "hlp_savings_reserve": 0.0,
        "tier0_lending_reserve": 0.10,
        "hyperevm_yield_stack": 0.20,
        "stat_arb_paper": 0.22,
        "xs_funding_shock_paper": 0.12,
        "xs_session_vol_paper": 0.10,
        "xsec_alpha_paper": 0.08,
        "cex_dex_paper": 0.10,
        "crisis_cta": 0.08,
    }
    actual = {
        "hlp_savings_reserve": 0.31,
        "tier0_lending_reserve": 0.00,
        "hyperevm_yield_stack": 0.02,
        "stat_arb_paper": 0.22,
        "xs_funding_shock_paper": 0.06,
        "xs_session_vol_paper": 0.06,
        "xsec_alpha_paper": 0.05,
        "cex_dex_paper": 0.20,
        "crisis_cta": 0.08,
    }
    expected_apr = {
        "tier0_lending_reserve": 6.55,
        "hyperevm_yield_stack": 10.48,
        "cex_dex_paper": 12.0,
        "stat_arb_paper": 24.0,
        "xs_session_vol_paper": 25.0,
        "xsec_alpha_paper": 26.0,
        "xs_funding_shock_paper": 28.0,
        "crisis_cta": 15.0,
    }
    constrained, blocked = ap._apply_hlp_lockup_constraint(
        target,
        actual,
        hlp_lockup_active=True,
        locked_hlp_weight=0.31,
        min_crisis_cta_floor_weight=0.08,
        cta_active=True,
        sleeve_expected_apr=expected_apr,
        zero_position_sleeves=set(),
        min_tier0_floor_under_lockup=0.05,
    )
    assert blocked == pytest.approx(0.31, abs=1e-4)
    assert sum(constrained.values()) == pytest.approx(1.0, abs=1e-4)
    # Tier-0 retains 5% lockup floor while passive Yield Stack absorbs the cut and high-APR XS sleeves stay at full target!
    assert constrained["tier0_lending_reserve"] >= 0.0499
    assert constrained["hyperevm_yield_stack"] == pytest.approx(0.0, abs=1e-4)
    # Highest-APR alpha sleeve (xs_funding_shock 28%) stays untouched at full 0.12 target!
    assert constrained["xs_funding_shock_paper"] == pytest.approx(0.12, abs=1e-4)
    # Lower-APR alpha increase (xs_session_vol 25%) absorbs the remaining 0.04 before xsec_alpha (26%)
    assert constrained["xsec_alpha_paper"] == pytest.approx(0.06, abs=1e-4)
    assert constrained["xs_session_vol_paper"] == pytest.approx(0.06, abs=1e-4)


def test_reserve_floor_breach_does_not_loop_while_hlp_locked(tmp_path: Path) -> None:
    """When HLP 96h lockup keeps tier0_lending_reserve at 0%, subsequent ticks must NOT loop hard_breach."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    now_ms = 1_796_490_000_000
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 10_000_000.0, "hlp_apr_pct": 9.0},
            "strategies": [
                {"name": "Liminal Basis (LIMUSD, Unlevered)", "rate_type": "Floating", "net_deposit_apr_pct": 10.48, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
            ],
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {"equity_usd": 100_500.0, "starting_capital_usd": 100_000.0, "positions": {"A/B": {"notional_a_usd": 10_000.0, "notional_b_usd": 10_000.0}}, "swept_treasury_usd": 80_000.0},
    )
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_500.0,
            "net_equity_usd": 250_500.0,
            "equity_usd": 250_500.0,
            "last_tick_ms": now_ms - 4 * 3_600_000,
            "last_rebalance_ms": now_ms - 4 * 3_600_000,
            "last_rebalance_ts_ms": now_ms - 4 * 3_600_000,
            "hlp_last_deposit_ts_ms": now_ms - 20 * 3_600_000,
            "hlp_tranches": [{"ts_ms": now_ms - 20 * 3_600_000, "amount_usd": 80_000.0}],
            "sleeve_allocations_usd": {
                "hlp_savings_reserve": 80_000.0,
                "tier0_lending_reserve": 0.0,
                "stat_arb_paper": 170_500.0,
            },
            "actual_weights": {
                "hlp_savings_reserve": 0.3194,
                "tier0_lending_reserve": 0.0,
                "stat_arb_paper": 0.6806,
            },
            "target_weights": {
                "hlp_savings_reserve": 0.0,
                "tier0_lending_reserve": 0.10,
                "stat_arb_paper": 0.90,
            },
            "last_sleeve_equities": {"stat_arb_paper": 100_500.0},
            "cta_state": {"weights": {}},
        },
    )
    cfg = ap.AutopilotConfig(
        min_tier0_reserve_weight=0.10,
        min_reserve_weight=0.10,
        min_lookthrough_tier0_weight=0.25,
        min_tier0_lockup_floor_weight=0.0,
        max_hlp_reserve_weight=0.15,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=8.0,
        rebalance_l1_deadband_pct=10.0,
        hlp_lockup_hours=96.0,
        enable_yield_stack_priority_sweep=True,
        max_yield_stack_weight=0.20,
        max_single_protocol_yield_stack_weight=0.05,
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        res = ap.run_autopilot_tick(
            client,
            data_root=data_root,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=now_ms,
            daily_closes={"BTC": [80_000.0] * 45},
        )
    assert "reserve_floor" not in (res["state"].get("risk_telemetry", {}).get("emergency_breach_triggers") or [])


def test_floor_specs_draws_from_yield_stack_when_floors_exceed_100pct() -> None:
    """When MN + CTA + Tier-0 + YS floors exceed 100%, passive Yield Stack donates so XS/CEXxDEX floors are never starved."""
    sleeves = {
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 6.55,
            "yield_stack_apr_pct": 11.5,
            "yield_stack_healthy": True,
            "yield_stack_protocol_count": 4,
            "yield_stack_protocol_aprs": {"usdai": 13.7, "axis": 12.6, "liminal": 10.5, "tori": 10.2},
            "deployed_frac": 1.0,
        },
        "hlp_savings_reserve": {"active": True, "apr_pct": 9.0, "deployed_frac": 1.0},
        "stat_arb_paper": {"active": True, "equity_usd": 100_500.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.2, "deployed_frac": 0.5, "positions_count": 3},
        "cex_dex_paper": {"active": True, "equity_usd": 100_100.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.1, "deployed_frac": 0.3, "positions_count": 3},
        "xs_funding_shock_paper": {"active": True, "equity_usd": 51_300.0, "starting_capital_usd": 50_000.0, "trailing_dd_pct": 0.5, "deployed_frac": 0.5, "positions_count": 24},
        "xs_session_vol_paper": {"active": True, "equity_usd": 50_100.0, "starting_capital_usd": 50_000.0, "trailing_dd_pct": 0.1, "deployed_frac": 0.5, "positions_count": 30},
        "xsec_alpha_paper": {"active": True, "equity_usd": 50_200.0, "starting_capital_usd": 50_000.0, "trailing_dd_pct": 0.3, "deployed_frac": 0.5, "positions_count": 19},
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.0, "deployed_frac": 0.0, "positions_count": 0},
        "hip3_paper": {"active": True, "equity_usd": 50_000.0, "starting_capital_usd": 50_000.0, "trailing_dd_pct": 0.0, "deployed_frac": 0.0, "positions_count": 0},
    }
    cfg = ap.AutopilotConfig(
        max_directional_weight=0.10,
        min_crisis_cta_floor_weight=0.08,
        min_tier0_reserve_weight=0.10,
        min_stat_arb_weight=0.22,
        min_healthy_cex_dex_weight=0.10,
        min_xs_funding_shock_weight=0.12,
        min_xs_session_vol_weight=0.10,
        min_xsec_alpha_weight=0.08,
        max_yield_stack_weight=0.20,
        max_single_protocol_yield_stack_weight=0.05,
        enable_yield_stack_priority_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    assert w["xs_funding_shock_paper"] >= 0.12 - 1e-4
    assert w["cex_dex_paper"] >= 0.10 - 1e-4
    assert w["xs_session_vol_paper"] >= 0.10 - 1e-4
    assert w["xsec_alpha_paper"] >= 0.08 - 1e-4
    assert w["spot_perp_paper"] == pytest.approx(0.0, abs=1e-4)
    assert w["hip3_paper"] == pytest.approx(0.0, abs=1e-4)


def test_standing_freed_margin_exact_two_sided_hypercore_netting(tmp_path: Path) -> None:
    """Long +$10k / Short -$10k at 3x frees $6,666.67 (not $3,333.33), and telemetry reports one-way matched volume."""
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {"ETH/SOL": {"coin_a": "ETH", "coin_b": "SOL", "sign_a": 1.0, "notional_a_usd": 10_000.0, "notional_b_usd": 0.0}}},
    )
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {"ETH": {"signed_notional_usd": -10_000.0}}},
    )
    ap_state = {
        "gross_equity_usd": 100_000.0,
        "sleeve_allocations_usd": {"stat_arb_paper": 50_000.0, "xsec_alpha_paper": 50_000.0},
        "cta_state": {"weights": {}},
    }
    snap = pn.build_autopilot_netting_snapshot(
        tmp_path, ap_state, now_ms=1_796_000_000_000, avg_perp_leverage=3.0, tier0_apr_pct=6.55
    )
    assert snap["netted_offset_usd"] == pytest.approx(20_000.0)
    assert snap["matched_internal_volume_usd"] == pytest.approx(10_000.0)
    assert snap["standing_freed_margin_usd"] == pytest.approx(6_666.67, abs=0.02)

    _write_json(tmp_path / "hl_autopilot" / "state.json", ap_state)
    _write_json(tmp_path / "hl_autopilot" / "netting_snapshot.json", snap)
    attr = td.build_autopilot_attribution_payload(tmp_path)
    assert attr["netting_diagnostics"]["matched_internal_volume_usd"] == pytest.approx(10_000.0)
    assert attr["netting_diagnostics"]["net_portfolio_deltas_usd"] == pytest.approx(0.0)


def test_cta_v4_22coin_risk_budget_split_and_symmetric_carry_tilt() -> None:
    """CTA v4 risk_budget 70/30 split balances low-vol FX vs high-vol Crypto; symmetric tilt boosts negative-funding longs."""
    assert ap.AutopilotConfig().max_directional_weight == pytest.approx(0.05)

    rng = np.random.default_rng(42)
    n_days = 75
    closes: dict[str, list[float]] = {
        "BTC": [100.0 * math.exp(0.004 * i + 0.035 * float(rng.standard_normal())) for i in range(n_days)],
        "ETH": [100.0 * math.exp(-0.004 * i + 0.035 * float(rng.standard_normal())) for i in range(n_days)],
        "xyz:EUR": [1.10 * math.exp(0.0012 * i + 0.003 * float(rng.standard_normal())) for i in range(n_days)],
        "xyz:CL": [70.0 * math.exp(0.003 * i + 0.015 * float(rng.standard_normal())) for i in range(n_days)],
    }
    cfg = ap.AutopilotConfig(
        cta_tsmom_horizons=(10, 20, 40, 60),
        cta_hip3_tsmom_horizons=(10, 20, 40, 60),
        cta_hip3_macro_bucket_share=0.30,
        cta_bucket_split_mode="risk_budget",
        enable_cta_funding_carry_tilt=True,
        cta_carry_tilt_mode="symmetric",
        cta_min_open_weight=0.004,
        cta_weight_deadband=0.015,
        cta_max_asset_weight=0.60,
        cta_max_leverage=1.5,
    )
    fund_map = {"BTC": -25.0, "ETH": -40.0, "xyz:EUR": 0.0, "xyz:CL": 0.0}
    res = ap.compute_crisis_cta_weights(closes, cfg=cfg, funding_apr_by_coin=fund_map)
    assert res["assets"]["BTC"]["carry_tilt_mult"] == pytest.approx(1.25)
    assert res["assets"]["ETH"]["carry_tilt_mult"] == pytest.approx(0.60)
    w = res["weights"]
    c_risk = sum(abs(v) * (res["assets"][k]["ann_vol_pct"] / 100.0) for k, v in w.items() if ":" not in k)
    h_risk = sum(abs(v) * (res["assets"][k]["ann_vol_pct"] / 100.0) for k, v in w.items() if ":" in k)
    assert h_risk / (c_risk + h_risk) == pytest.approx(0.30, abs=0.04)


def test_stat_arb_v4_adaptive_hl_exit_and_hl_none_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adaptive HL exit linearly relaxes exit_z from 0.10 -> 0.40 over [1.5x HL, 2.5x HL], exiting at z=-0.35."""
    state_dir = tmp_path / "hl_stat_arb_paper"
    now_ms = 1_796_490_000_000
    entry_hl = 10.0
    # Balanced alternating series (exact zero mean) with final log-ratio = -0.25 * sd => zscore ~ -0.25
    alt = [0.01 if i % 2 == 0 else -0.01 for i in range(58)] + [0.0]
    sd_est = float(sum(x * x for x in alt) / 58) ** 0.5
    sa_s = [100.0 * math.exp(x) for x in alt] + [100.0 * math.exp(-0.25 * sd_est)]
    sb_s = [100.0] * 60
    # Held 25h = 2.5x entry_hl => eff_exit_z relaxes to 0.40, so z=-0.25 triggers mean_reverted (while exit_z=0.10 holds)!
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "free_cash_usd": 90_000.0,
            "swept_treasury_usd": 0.0,
            "last_tick_ms": now_ms - 3_600_000,
            "positions": {
                "ETH/SOL": {
                    "pair_id": "ETH/SOL",
                    "coin_a": "ETH",
                    "coin_b": "SOL",
                    "sign_a": 1.0,
                    "notional_a_usd": 10_000.0,
                    "notional_b_usd": 10_000.0,
                    "entry_px_a": sa_s[-1],
                    "entry_px_b": 100.0,
                    "last_px_a": sa_s[-1],
                    "last_px_b": 100.0,
                    "margin_locked_usd": 6_666.67,
                    "opened_ms": now_ms - int(25.0 * 3_600_000),
                    "hours_held": 24.0,
                    "entry_half_life_hours": entry_hl,
                    "cum_cost_usd": 2.0,
                    "cum_pair_pnl_usd": 160.0,
                }
            },
        },
    )
    cfg_off = sa.StatArbPaperConfig(
        exit_z=0.10,
        time_stop_half_life_mult=3.5,
        enable_adaptive_hl_exit=False,
        accrue_funding=False,
        use_alo_maker=False,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    cfg = sa.StatArbPaperConfig(
        exit_z=0.10,
        time_stop_half_life_mult=3.5,
        enable_adaptive_hl_exit=True,
        adaptive_hl_decay_start_mult=1.5,
        adaptive_hl_max_exit_z=0.40,
        accrue_funding=False,
        use_alo_maker=False,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        res_off = sa._run_stat_arb_paper_tick_locked(
            client=client,
            state_dir=state_dir,
            cfg=cfg_off,
            now_ms=now_ms,
            pairs=(("ETH", "SOL"),),
            candle_closes={"ETH": sa_s, "SOL": sb_s},
            live_marks={"ETH": sa_s[-1], "SOL": 100.0},
            exit_only=True,
        )
        assert "ETH/SOL" in res_off["state"]["positions"]
        res = sa._run_stat_arb_paper_tick_locked(
            client=client,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=now_ms + 3_600_000,
            pairs=(("ETH", "SOL"),),
            candle_closes={"ETH": sa_s, "SOL": sb_s},
            live_marks={"ETH": sa_s[-1], "SOL": 100.0},
            exit_only=True,
        )
    assert "ETH/SOL" not in res["state"]["positions"]
    assert any(t["action"] == "CLOSE" and str(t["reason"]).startswith("mean_reverted") for t in res["trades_this_tick"])


def test_payback_spot_perp_treasury_and_disjoint_collateral_netting_yield(tmp_path: Path) -> None:
    """Spot+Perp payback includes $75k swept Tier-0 Treasury; Autopilot payback & lookthrough include collateral+recycle and exempt YS from 1% fee."""
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "inputs": {"morpho_feusd_apy_pct": 6.55, "morpho_feusd_tvl_usd": 12_500_000.0, "hlp_apr_pct": 9.07},
            "strategies": [
                {"name": "Liminal Basis (LIMUSD, Unlevered)", "rate_type": "Floating", "net_deposit_apr_pct": 10.48, "liq_buffer_pct": 100.0, "allocatable": True}
            ],
        },
    )
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_002.24,
            "hlp_reserve_usd": 25_007.62,
            "hlp_apr_pct": 9.07,
            "swept_treasury_usd": 74_994.61,
            "treasury_lending_apr_pct": 6.55,
            "cum_funding_usd": 28.62,
            "cum_hlp_yield_usd": 71.45,
            "cum_collateral_yield_usd": 1.04,
            "cum_tier0_lending_yield_usd": 47.20,
            "cum_basis_mtm_usd": 3.79,
            "cum_costs_usd": 149.88,
            "positions": {},
        },
    )
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_500.0,
            "net_equity_usd": 250_500.0,
            "yield_stack_apr_pct": 11.40,
            "cum_yield_collateral_usd": 12.50,
            "cum_margin_netting_recycle_usd": 5.25,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 50_000.0,
                "hyperevm_yield_stack": 50_000.0,
                "tier0_lending_reserve": 150_500.0,
            },
            "sleeves": [
                {"name": "spot_perp_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 19.96},
                {"name": "hyperevm_yield_stack", "allocation_usd": 50_000.0, "actual_weight_pct": 19.96},
                {"name": "tier0_lending_reserve", "allocation_usd": 150_500.0, "actual_weight_pct": 60.08},
            ],
            "risk_telemetry": {
                "tier0_lending_apr_pct": 6.55,
                "mgmt_fee_base_mult": 0.0,
                "standing_margin_recycle_apr_pct": 0.40,
                "capital_efficiency": {
                    "yield_bearing_margin_enabled": True,
                    "standing_margin_netting_recycle_enabled": True,
                    "portfolio_incremental_apr_pct": 0.60,
                },
            },
        },
    )
    pb_doc = pb.build_payback_payload(tmp_path)
    by_id = {s["strategy_id"]: s for s in pb_doc["strategies"]}
    sp_pb = by_id["spot_perp_paper"]
    assert sp_pb["reserve_notional_usd"] == pytest.approx(100_002.23, abs=0.1)
    assert sp_pb["current_net_apr_pct"] == pytest.approx(7.18, abs=0.05)
    assert sp_pb["gross_carry_per_day_usd"] == pytest.approx(19.67, abs=0.05)
    assert sp_pb["fees_recovered_pct"] >= 98.0

    # Autopilot payback includes collateral (+0.60%) + netting recycle (+0.40%) = +1.00% APR (~+$6.86/day)
    ap_pb = by_id["autopilot"]
    assert ap_pb["current_net_apr_pct"] > 8.4

    # Lookthrough exempts hyperevm_yield_stack from 1% active mgmt fee and adds collateral+recycle APR
    lt = td.build_autopilot_attribution_payload(tmp_path)["lookthrough"]
    assert lt["expected_blended_net_apr_pct"] > 8.4


def test_micro_alpha_payback_neutrality_doctor_check10_inv06_and_disabled_freshness(tmp_path: Path) -> None:
    """Covers Bug 2A (micro_alpha payback/neutrality), Check #10 warmup filter, INV-06 Nonex fix, INV-02 WARN, and disabled freshness."""
    # 1. min_oi maps cleanly to liquidity_gate (away from both l2_slippage and other)
    assert td.normalize_gate_reason("min_oi") == "liquidity_gate"
    assert "liquidity_gate" in td.CANONICAL_GATE_REASONS

    # 2. micro_alpha_paper payback & neutrality fallback
    now_ms = 1_796_490_000_000
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 25_115.28,
            "starting_capital_usd": 25_000.0,
            "cum_funding_usd": 2.48,
            "cum_bounce_pnl_usd": 0.0,
            "cum_settlement_price_pnl_usd": 111.83,
            "cum_idle_yield_usd": 15.53,
            "cum_costs_usd": 14.56,
            "open_unhedged_beta_usd": 0.0,
            "positions": {},
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": now_ms - 5 * 86_400_000, "equity_usd": 25_000.0},
            {"tick_ms": now_ms, "equity_usd": 25_115.28},
        ]
    ).to_parquet(tmp_path / "hl_micro_alpha_paper" / "ticks.parquet", index=False)
    an_doc = risk.build_desk_analytics_payload(tmp_path)
    ma_rd = next(r for r in an_doc["strategy_readiness"] if r.get("strategy_id") == "micro_alpha_paper")
    assert ma_rd["axes_explain"]["payback"]["score"] == pytest.approx(100.0)
    assert ma_rd["axes_explain"]["neutrality"]["score"] == pytest.approx(100.0)
    assert ma_rd["tier"] != "Observation"

    # 3. Check #10 ignores expected <14d warmup fallbacks on healthy Sandbox sleeve
    tr_rows = [
        {"action": "OPEN", "ts_ms": now_ms - 3_600_000, "coin": f"C{i}", "notional_usd": 2000.0, "cost_usd": 1.0}
        for i in range(7)
    ] + [
        {"action": "CLOSE", "ts_ms": now_ms - 1_800_000, "coin": f"C{i}", "notional_usd": 2000.0, "hours_held": 1.0, "cost_usd": 1.0, "round_trip_cost_usd": 2.0, "net_pnl_usd": 25.0}
        for i in range(7)
    ]
    (tmp_path / "hl_xs_funding_shock_paper").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tr_rows).to_parquet(tmp_path / "hl_xs_funding_shock_paper" / "trades.parquet", index=False)
    fake_an = {
        "leaderboard": [{"id": "xs_funding_shock_paper", "strategy_id": "xs_funding_shock_paper", "share_price_net": 1.027}],
        "strategy_readiness": [
            {
                "id": "xs_funding_shock_paper",
                "strategy_id": "xs_funding_shock_paper",
                "tier": "Sandbox",
                "axes_explain": {
                    "sharpe": {"score": 50.0, "is_fallback": True, "fallback_reason": "days_tracked(0.5) < min_required(14)"},
                    "neutrality": {"score": 90.0, "is_fallback": True, "fallback_reason": "daily_bars_count(1) < min_required(14)"},
                    "payback": {"score": 100.0, "is_fallback": False},
                },
            }
        ],
    }
    doc = doc_mod.build_doctor_diagnostics_payload(tmp_path, analytics=fake_an)
    chk10 = next(c for c in doc["checks"] if c["check_id"] == "READINESS_FALLBACK_LOCK")
    assert chk10["status"] == "OK"

    # 4. INV-06 never renders literal "Nonex" when gross_alpha <= 0
    (tmp_path / "hl_boros_paper").mkdir(parents=True, exist_ok=True)
    b_rows = [
        {"action": "CLOSE", "ts_ms": now_ms - i * 1000, "market_id": f"m{i}", "symbol": f"B{i}", "notional_usd": 5000.0, "hours_held": 0.5, "round_trip_cost_usd": 5.0, "funding_pnl_usd": -2.0, "final_net_pnl_usd": -7.0, "exit_reason": "below_exit_threshold"}
        for i in range(6)
    ]
    pd.DataFrame(b_rows).to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)
    invs, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h")
    inv06 = next(x for x in invs if x["id"] == "INV-06")
    assert "Nonex" not in inv06["message"]

    # 5. Disabled job (metamodel_paper) is not flagged is_stale=True when reading ARTIFACT_FILES["worker_status"] (hl_worker_status.json)
    _write_json(
        tmp_path / api_app.ARTIFACT_FILES["worker_status"],
        {"jobs": [{"name": "metamodel_paper", "enabled": False, "state": "disabled"}]},
    )
    fresh = api_app.collect_artifact_freshness(tmp_path)
    assert fresh["metamodel_paper"]["is_stale"] is False
    assert fresh["metamodel_paper"].get("disabled") is True


def test_khype_borrow_loop_blocked_when_all_debt_pools_rejected() -> None:
    """When every discovered kHYPE debt pool fails utilization/TVL gates, loop stays blocked and preserves live borrow APR."""

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            body = json.loads(req.content.decode()) if req.content else {}
            if body.get("type") == "fundingHistory":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[{"universe": [{"name": "HYPE"}]}, [{"markPx": "57.5", "funding": "0.00001"}]],
            )
        if "yields.llama.fi/pools" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"pool": "p-khype", "chain": "Hyperliquid L1", "project": "kinetiq-khype", "symbol": "KHYPE", "tvlUsd": 500_000_000, "apy": 2.0},
                        {"pool": "p-stressed", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "KHYPE-USDT0", "tvlUsd": 5_000_000, "apy": 5.0},
                        {"pool": "p-hlp", "chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 148_000_000, "apy": 9.0},
                    ]
                },
            )
        if "lendBorrow" in url:
            return httpx.Response(
                200,
                json=[
                    {"pool": "p-stressed", "apyBaseBorrow": 30.0, "apyRewardBorrow": 0.0, "totalSupplyUsd": 5_000_000, "totalBorrowUsd": 4_750_000},
                ],
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)

    assert inp.khype_borrow_pool_unavailable is True
    assert inp.khype_borrow_apr_pct == pytest.approx(30.0)
    rows = hys.build_hyperevm_yield_strategies(inp)
    loop_row = next(r for r in rows if r.name.startswith("Composable Loop:"))
    assert loop_row.allocatable is False
    assert hys.is_allocatable_yield_stack_strategy(loop_row) is False
    assert loop_row.net_deposit_apr_pct == pytest.approx(-4.24, abs=0.05)


def test_payback_and_lookthrough_cap_recycle_income_to_recycled_hc_margin_usd(tmp_path: Path) -> None:
    """Projected recycle APR uses capped recycled_hc_margin_usd (50% of locked), never uncapped standing_margin_recycle_apr_pct."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "sleeve_allocations_usd": {"tier0_lending_reserve": 100_000.0},
            "sleeves": [{"name": "tier0_lending_reserve", "allocation_usd": 100_000.0, "actual_weight_pct": 100.0}],
            "risk_telemetry": {
                "tier0_lending_apr_pct": 5.5,
                "mgmt_fee_base_mult": 0.0,
                # Uncapped APR would imply $100k * 5.5% = +5.50% (+11.0% total); capped principal is $50k => +2.75% (+8.25% total)
                "standing_margin_recycle_apr_pct": 5.5,
                "capital_efficiency": {
                    "yield_bearing_margin_enabled": False,
                    "standing_margin_netting_recycle_enabled": True,
                    "hc_locked_margin_usd": 100_000.0,
                    "recycled_hc_margin_usd": 50_000.0,
                },
            },
        },
    )
    pb_doc = pb.build_payback_payload(tmp_path)
    ap_pb = next(s for s in pb_doc["strategies"] if s["strategy_id"] == "autopilot")
    assert ap_pb["current_net_apr_pct"] == pytest.approx(8.25, abs=0.05)

    lt = td.build_autopilot_attribution_payload(tmp_path)["lookthrough"]
    assert lt["expected_blended_net_apr_pct"] == pytest.approx(8.25, abs=0.05)


def test_lookthrough_tier0_floor_recomputed_after_floor_specs_trims_swept_child() -> None:
    """If protected floors trim a child sleeve that contributed swept Tier-0 cash, master Tier-0 floor is restored."""
    sleeves = {
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 6.55,
            "yield_stack_apr_pct": 11.5,
            "yield_stack_healthy": True,
            "yield_stack_protocol_count": 4,
            "yield_stack_protocol_aprs": {"usdai": 13.7, "axis": 12.6, "liminal": 10.5, "tori": 10.2},
            "deployed_frac": 1.0,
        },
        "hlp_savings_reserve": {"active": True, "apr_pct": 9.0, "deployed_frac": 1.0},
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.0,
            "deployed_frac": 0.20,
            "swept_share": 0.80,
            "positions_count": 2,
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 1.0,
            "swept_share": 0.0,
            "positions_count": 3,
        },
        "cex_dex_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 1.0,
            "swept_share": 0.0,
            "positions_count": 3,
        },
    }
    cfg = ap.AutopilotConfig(
        min_tier0_reserve_weight=0.10,
        min_lookthrough_tier0_weight=0.25,
        min_stat_arb_weight=0.40,
        min_healthy_cex_dex_weight=0.40,
        max_yield_stack_weight=0.20,
        max_single_protocol_yield_stack_weight=0.05,
        enable_yield_stack_priority_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        max_single_sleeve_weight=0.45,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    child_swept = w["spot_perp_paper"] * 0.80
    expected_min_master = max(0.0, min(0.10, 0.25 - child_swept))
    assert w["tier0_lending_reserve"] >= expected_min_master - 1e-4
    assert w["tier0_lending_reserve"] >= 0.09
    assert w["stat_arb_paper"] >= 0.40 - 1e-4
    assert w["cex_dex_paper"] >= 0.40 - 1e-4


def test_pendle_khype_pt_deducts_bridge_roll_drag() -> None:
    """Hedged Pendle kHYPE PT must deduct configured bridge_roll_drag_pct before scaling by cap_eff."""
    inp = hys.HyperEvmYieldInputs(
        observed_at_ms=1_796_490_000_000,
        hype_mark_px=57.5,
        hype_funding_apr_pct=0.0,
        boros_hype_market_name="NONE",
        boros_hype_fixed_bid_apr_pct=None,
        boros_hype_days_to_maturity=0.0,
        khype_apy_pct=2.0,
        khype_tvl_usd=500_000_000.0,
        sthype_apy_pct=2.0,
        sthype_tvl_usd=50_000_000.0,
        morpho_feusd_apy_pct=6.55,
        morpho_feusd_tvl_usd=12_000_000.0,
        hyperlend_khype_tvl_usd=50_000_000.0,
        felix_whype_tvl_usd=12_000_000.0,
        liminal_xhype_apy_pct=10.0,
        hlp_apr_pct=9.0,
        hlp_tvl_usd=150_000_000.0,
        pendle_feed_ok=True,
        pendle_pt_markets=(
            {
                "symbol": "PT-kHYPE",
                "name": "kHYPE",
                "chain": "HyperEVM",
                "issuer_group": "kinetiq",
                "implied_apy_pct": 12.0,
                "bridge_roll_drag_pct": 0.40,
                "days_to_maturity": 90.0,
                "liquidity_usd": 1_000_000.0,
                "is_hype_lst": True,
            },
        ),
    )
    rows = hys.build_hyperevm_yield_strategies(inp, perp_leverage=2.0)
    pt_row = next(r for r in rows if r.name.startswith("Pendle PT-kHYPE"))
    # (12.0 - 0.40 + 0.0) * (2 / 3) = 7.7333 -> 7.73 (NOT 8.00)
    assert pt_row.net_deposit_apr_pct == pytest.approx(7.73, abs=0.01)


def test_hype_30d_funding_smoothing_applies_to_negative_and_zero_history() -> None:
    """Valid negative or zero 30d HYPE funding must not be bypassed by a positive instantaneous funding spike."""
    for hist_val in (-5.0, 0.0):
        inp = hys.HyperEvmYieldInputs(
            observed_at_ms=1_796_490_000_000,
            hype_mark_px=57.5,
            hype_funding_apr_pct=10.0,
            hype_funding_30d_apr_pct=hist_val,
            hype_funding_30d_available=True,
            boros_hype_market_name="NONE",
            boros_hype_fixed_bid_apr_pct=None,
            boros_hype_days_to_maturity=0.0,
            khype_apy_pct=2.0,
            khype_tvl_usd=500_000_000.0,
            sthype_apy_pct=2.0,
            sthype_tvl_usd=50_000_000.0,
            morpho_feusd_apy_pct=0.0,
            morpho_feusd_tvl_usd=12_000_000.0,
            hyperlend_khype_tvl_usd=50_000_000.0,
            felix_whype_tvl_usd=12_000_000.0,
            liminal_xhype_apy_pct=10.0,
            hlp_apr_pct=9.0,
            hlp_tvl_usd=150_000_000.0,
        )
        rows = hys.build_hyperevm_yield_strategies(inp, perp_leverage=2.0)
        flt_row = next(r for r in rows if r.name == "kHYPE + Short HYPE Perp (Floating)")
        loop_row = next(r for r in rows if r.name.startswith("Composable Loop:"))
        if hist_val < 0.0:
            # (2.0 + (-5.0 - 0.40)) * (2/3) = -2.27%, NOT +8.00%
            assert flt_row.net_deposit_apr_pct < 0.0
            assert loop_row.allocatable is False
            assert loop_row.net_deposit_apr_pct < 0.0
        else:
            # (2.0 + (0.0 - 0.40)) * (2/3) = +1.07%, NOT +8.00%
            assert flt_row.net_deposit_apr_pct == pytest.approx(1.07, abs=0.02)
            assert loop_row.allocatable is False


def test_inv06_legacy_itd_vs_24h_clarity_inv12_all_time_dd_and_api_etag_304(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-06 marks legacy-only 24h fallback as WARN with [itd_fallback], INV-12 surfaces all-time DD, and heavy routes support ETag/304."""
    from fastapi.testclient import TestClient

    now_ms = 1_796_498_000_000
    old_ms = now_ms - 48 * 3_600_000  # 48h ago (outside 24h window!)
    (tmp_path / "hl_boros_paper").mkdir(parents=True, exist_ok=True)
    b_rows = [
        {
            "action": "CLOSE",
            "ts_ms": old_ms - i * 60_000,
            "market_id": f"m{i}",
            "symbol": f"B{i}",
            "notional_usd": 5000.0,
            "hours_held": 0.5,
            "round_trip_cost_usd": 5.0,
            "funding_pnl_usd": -2.0,
            "final_net_pnl_usd": -7.0,
            "exit_reason": "below_exit_threshold",
        }
        for i in range(6)
    ]
    pd.DataFrame(b_rows).to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)
    _write_json(
        tmp_path / "hl_testnet_risk" / "latest.json",
        {
            "equity_usd": 937.56,
            "perps_equity_usd": 937.55,
            "spot_usdc_usd": 0.01,
            "free_margin_usd": 937.55,
            "drawdown_pct": 1.40,
            "drawdown_from_peak_pct": 6.85,
            "max_drawdown_pct": 7.00,
            "capital_loss_pct": 6.24,
        },
    )
    _write_json(
        tmp_path / "hl_worker_status.json",
        {"testnet_execution_enabled": True, "jobs": [{"name": "testnet_executor", "enabled": True, "state": "ok"}]},
    )
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps(
            {
                "ts_ms": now_ms - 3_600_000,
                "mode": "testnet_live",
                "status": "ok",
                "placed_count": 0,
                "oracle_band_blocked_coins": ["AVAX"],
                "thin_book_blocked_coins": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    invs_24h, _, _ = inv_doc.evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv06 = next(x for x in invs_24h if x["id"] == "INV-06")
    assert inv06["status"] == "WARN"
    assert inv06["severity"] == "warning"
    assert inv06["code"] == "LEGACY_ITD_CHURN_OR_COST_BURN"
    assert "[itd_fallback]" in inv06["message"]
    assert "0 active breaches in 24h window" in inv06["message"]
    assert inv06["evidence"]["legacy_itd_fallback_only"] is True

    inv12 = next(x for x in invs_24h if x["id"] == "INV-12")
    assert "all_time_dd=6.85%" in inv12["message"]
    assert "hwm_dd=1.40%" in inv12["message"]
    assert "cap_loss=6.24%" in inv12["message"]
    assert inv12["evidence"]["drawdown_from_peak_pct"] == pytest.approx(6.85)

    # ETag + If-None-Match -> 304 Not Modified while preserving Cache-Control: no-store.
    # ETags include TTL time buckets: freeze the API clocks (and skip the background warmup) so a bucket
    # boundary between the two requests on a slow CI runner cannot turn the 304 into a 200.
    import importlib
    import time as _real_time
    import types

    frozen = types.SimpleNamespace(**{k: getattr(_real_time, k) for k in dir(_real_time) if not k.startswith("_")})
    frozen.time = lambda: 1_800_000_000.0
    frozen.monotonic = lambda: 100_000.0
    for mod_name in ("hl_quant.api.app", "hl_quant.api.context", "hl_quant.api.freshness",
                     "hl_quant.api.analytics_cache", "hl_quant.api.subroute_cache", "hl_quant.api.routers.overview"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if getattr(mod, "time", None) is _real_time:
            monkeypatch.setattr(mod, "time", frozen)
    app = api_app.create_app(data_root=tmp_path, build_sha="testsha", warmup=False)
    client = TestClient(app)
    for ep in ("/api/v1/overview", "/api/v1/analytics", "/api/v1/diagnostics/doctor", "/api/v1/autopilot/attribution"):
        r1 = client.get(ep)
        assert r1.status_code == 200
        assert r1.headers.get("cache-control") == "no-store"
        etag = r1.headers.get("etag")
        assert etag and etag.startswith('W/"')
        r2 = client.get(ep, headers={"If-None-Match": etag})
        assert r2.status_code == 304
        assert r2.headers.get("etag") == etag
        assert r2.headers.get("cache-control") == "no-store"

    # Mutating a backing file immediately invalidates ETag -> 200 with a fresh ETag
    r_ov_before = client.get("/api/v1/overview")
    old_etag = r_ov_before.headers["etag"]
    _write_json(tmp_path / "hl_autopilot" / "state.json", {"equity_usd": 251_000.0, "starting_capital_usd": 250_000.0})
    r_ov_after = client.get("/api/v1/overview", headers={"If-None-Match": old_etag})
    assert r_ov_after.status_code == 200
    assert r_ov_after.headers["etag"] != old_etag
