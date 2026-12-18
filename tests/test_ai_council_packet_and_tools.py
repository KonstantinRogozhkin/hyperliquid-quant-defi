"""Tests for FundStatePacket, anonymization anti-leakage gate, QuantToolset, and hard risk validator."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant.autopilot.ai_council import (
    QuantToolset,
    anonymize_packet,
    assert_anonymized_clean,
    build_fund_state_packet,
    record_episode_snapshot,
    validate_allocation,
)
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import NEUTRAL
from hl_quant.common.io import read_json_safe


def _sample_sleeves() -> dict[str, dict]:
    return {
        "hyperevm_yield_stack": {
            "apr_pct": 14.2,
            "full_returns": [0.0004] * 35,
            "full_returns_dt_hours": [24.0] * 35,
            "yield_stack_protocol_aprs": {"pendle_pt": 15.0, "hyperlend": 8.0},
            "issuer_shares": {"pendle_pt": 0.6, "hyperlend": 0.4},
            "issuer_exposures": {"pendle_pt": 0.6},
        },
        "tier0_lending_reserve": {
            "apr_pct": 4.5,
            "full_returns": [0.00012] * 35,
            "full_returns_dt_hours": [24.0] * 35,
        },
        "cex_dex_paper": {
            "apr_pct": 16.0,
            "cum_costs_usd": 120.0,
            "cum_funding_usd": 650.0,
            "full_returns": [0.0005 if i % 2 == 0 else 0.0002 for i in range(35)],
            "full_returns_dt_hours": [24.0] * 35,
            "coin_exposures": {"BTC": 0.02, "ETH": -0.01},
        },
        "promoted_alpha_pool_paper": {
            "apr_pct": 22.0,
            "cum_costs_usd": 90.0,
            "cum_funding_usd": 800.0,
            "full_returns": [0.0012 if i % 3 else -0.0004 for i in range(35)],
            "full_returns_dt_hours": [24.0] * 35,
            "coin_exposures": {"SOL": 0.015},
        },
        "micro_alpha_paper": {
            "apr_pct": 9.0,
            "full_returns": [0.0003 if i % 4 else -0.0002 for i in range(35)],
            "full_returns_dt_hours": [24.0] * 35,
            "coin_exposures": {"HYPE": 0.01},
        },
    }


def _sample_state() -> dict:
    return {
        "net_equity_usd": 250_000.0,
        "net_share_price": 1.01,
        "hwm_net_share_price": 1.015,
        "last_rebalance_ms": 1_765_000_000_000,
        "actual_weights": {
            "hyperevm_yield_stack": 0.45,
            "tier0_lending_reserve": 0.15,
            "cex_dex_paper": 0.15,
            "promoted_alpha_pool_paper": 0.20,
            "micro_alpha_paper": 0.05,
        },
    }


def test_packet_builder_is_deterministic_and_offline() -> None:
    kwargs = dict(
        sleeves=_sample_sleeves(),
        state=_sample_state(),
        cfg=AutopilotConfig(),
        policy=NEUTRAL,
        ts_ms=1_765_021_600_000,
        step_index=3,
        relative_hour=18.0,
    )
    p1 = build_fund_state_packet(**kwargs)
    p2 = build_fund_state_packet(**kwargs)
    assert p1.packet_hash == p2.packet_hash
    assert p1.hours_since_last_rebal == pytest.approx(6.0, abs=0.01)
    assert p1.cross_structure.effective_bets_n_eff >= 1.0
    assert p1.current_drawdown_pct > 0.0


def test_anonymize_packet_strips_all_identifying_tokens() -> None:
    pkt = build_fund_state_packet(
        sleeves=_sample_sleeves(),
        state=_sample_state(),
        cfg=AutopilotConfig(),
        policy=NEUTRAL,
        ts_ms=1_765_021_600_000,
    )
    with pytest.raises(ValueError, match="Anonymization leak"):
        assert_anonymized_clean(pkt)

    anon, sleeve_map = anonymize_packet(pkt)
    assert anon.anonymized is True
    assert anon.ts_ms is None
    assert len(sleeve_map) == len(pkt.sleeves)
    assert_anonymized_clean(anon)


def test_unix_ms_regex_ignores_fractional_float_digits() -> None:
    from hl_quant.autopilot.ai_council.packet import _UNIX_MS_RE

    assert _UNIX_MS_RE.search("26.1707711826743") is None
    assert _UNIX_MS_RE.search("1765021600000") is not None


def test_record_episode_snapshot_writes_both_versions_without_reverse_map(tmp_path: Path) -> None:
    pkt = build_fund_state_packet(
        sleeves=_sample_sleeves(),
        state=_sample_state(),
        cfg=AutopilotConfig(),
        policy=NEUTRAL,
        ts_ms=1_765_021_600_000,
    )
    path = record_episode_snapshot(tmp_path, pkt, ts_ms=1_765_021_600_000)
    assert path.is_file()
    doc = read_json_safe(path)
    assert isinstance(doc, dict)
    assert "anonymized_packet" in doc
    assert "sleeve_map" not in doc
    assert_anonymized_clean(doc["anonymized_packet"])


def test_quant_toolset_and_hard_validator_enforce_limits() -> None:
    pkt = build_fund_state_packet(
        sleeves=_sample_sleeves(),
        state=_sample_state(),
        cfg=AutopilotConfig(max_yield_stack_weight=0.45),
        policy=NEUTRAL,
        ts_ms=1_765_021_600_000,
    )
    ts = QuantToolset(pkt)
    hist = ts.inspect_sleeve_history("cex_dex_paper", 30)
    assert hist["window"] == "30d"
    assert hist["fee_drag_ratio"] > 0.0

    corr = ts.compute_correlation_matrix(["cex_dex_paper", "promoted_alpha_pool_paper", "micro_alpha_paper"], 30)
    assert corr["effective_bets_n_eff"] >= 1.0

    cur = {s.sleeve_id: s.current_weight for s in pkt.sleeves}
    sim = ts.simulate_allocation(cur)
    assert sim["valid"] is True
    assert sim["rebalance_cost_usd"] == 0.0

    # Violate min tier0 and step limit
    bad = dict(cur)
    bad["tier0_lending_reserve"] = 0.0
    bad["promoted_alpha_pool_paper"] = 0.35
    res = validate_allocation(bad, pkt)
    assert res.valid is False
    assert any("min_tier0_violated" in v for v in res.violations)

    stress = ts.stress_test_portfolio(cur, "funding_flip_negative")
    assert stress["estimated_pnl_bps"] < 0.0
    assert stress["estimated_stress_dd_pct"] > 0.0
