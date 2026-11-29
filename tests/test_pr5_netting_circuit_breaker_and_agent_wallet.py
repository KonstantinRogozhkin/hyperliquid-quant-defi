"""PR 5 tests: Cross-sleeve Portfolio Netting, Global Circuit Breaker, Agent Wallet Guard, and Go-Live Gate."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from eth_account import Account
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_payback as pb
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_testnet_executor as ex
from hl_quant import metrics as met


def test_portfolio_netting_computes_offset_and_fee_savings(tmp_path: Path):
    # spot_perp shorts -$10k ETH; crisis_cta longs +$4k ETH -> gross $14k, net $6k, offset $8k
    rep = pn.compute_netted_portfolio_targets(
        {
            "spot_perp_paper": {"ETH": -10_000.0, "BTC": -5_000.0},
            "crisis_cta": {"ETH": 4_000.0},
        },
        est_fee_bps=5.0,
    )
    assert rep["gross_order_notional_usd"] == pytest.approx(19_000.0, abs=0.01)
    assert rep["net_order_notional_usd"] == pytest.approx(11_000.0, abs=0.01)
    assert rep["netted_offset_usd"] == pytest.approx(8_000.0, abs=0.01)
    assert rep["estimated_fee_savings_usd"] == pytest.approx(4.0, abs=0.01)
    assert rep["netting_efficiency_pct"] == pytest.approx(42.11, abs=0.05)


def test_global_circuit_breaker_trip_cooldown_clear_and_executor_block(tmp_path: Path):
    t0 = 1_795_700_000_000
    (tmp_path / "hl_testnet_risk").mkdir(parents=True, exist_ok=True)
    # 1. Degraded trigger (mark-oracle div >= 5%)
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"drawdown_pct": 1.0, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 6.5}),
        encoding="utf-8",
    )
    st1 = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert st1["tripped"] is True
    assert st1["severity"] == "degraded"
    halted, reason = cb.is_entries_halted(tmp_path, now_ms=t0 + 60_000)
    assert halted is True
    assert "mark_oracle_divergence" in reason

    # Wall-clock cooldown alone never auto-releases is_entries_halted until re-evaluated on clean signals
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"drawdown_pct": 1.0, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 0.5}),
        encoding="utf-8",
    )
    still_halted, _ = cb.is_entries_halted(tmp_path, now_ms=t0 + 120 * 60_000)
    assert still_halted is True
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 120 * 60_000)
    halted_after, _ = cb.is_entries_halted(tmp_path, now_ms=t0 + 120 * 60_000)
    assert halted_after is False

    # 2. Halted trigger (drawdown >= kill switch) latches until manual clear
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"drawdown_pct": 12.0, "kill_switch_drawdown_pct": 10.0, "max_mark_oracle_dev_pct": 0.5}),
        encoding="utf-8",
    )
    st2 = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 130 * 60_000)
    assert st2["tripped"] is True
    assert st2["severity"] == "halted"
    assert st2["manual_ack_required"] is True

    # Executor blocks new risk-increasing entries while allowing reduce_only
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 0.5},
        position_notional_usd={"ETH": 1_500.0},
        open_orders=[],
        observed_at_ms=t0 + 130 * 60_000,
    )
    meta = {
        "ETH": ex.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20, only_isolated=False),
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40, only_isolated=False),
    }
    bbo = {
        "ETH": (2999.0, 3001.0, t0 + 130 * 60_000),
        "BTC": (89990.0, 90010.0, t0 + 130 * 60_000),
    }
    adapter = ex.DryRunAdapter()
    summary = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.0, "BTC": 0.20},  # reduce ETH (allowed) + open BTC (blocked by circuit breaker)
        meta,
        bbo,
        adapter,
        high_water_mark_usd=10_000.0,
        data_root=tmp_path,
        now_ms=t0 + 130 * 60_000,
    )
    assert any("global_circuit_breaker:" in v for v in summary["violations"])
    assert len(summary["orders"]) >= 1
    assert all(o.get("reduce_only") is True for o in summary["orders"])
    assert not any(o.get("coin") == "BTC" for o in summary["orders"])

    # Manual clear resets breaker
    cleared = cb.clear_circuit_breaker(tmp_path, reason="operator_ok", now_ms=t0 + 140 * 60_000)
    assert cleared["tripped"] is False


def test_agent_wallet_guard_and_go_live_gate_and_metrics(tmp_path: Path):
    acct_master = Account.create()
    acct_agent = Account.create()

    with patch("hyperliquid.exchange.Exchange", return_value=object()):
        # Same key == master wallet -> is_agent_wallet False; require_agent_wallet=True raises
        master_adapter = ex.HyperliquidTestnetSDKAdapter(acct_master.key.hex(), acct_master.address)
        assert master_adapter.is_agent_wallet is False
        with pytest.raises(ValueError, match="trade-only Hyperliquid API/Agent Wallet"):
            ex.HyperliquidTestnetSDKAdapter(acct_master.key.hex(), acct_master.address, require_agent_wallet=True)

        # Distinct agent key -> is_agent_wallet True even with require_agent_wallet=True
        agent_adapter = ex.HyperliquidTestnetSDKAdapter(
            acct_agent.key.hex(), acct_master.address, require_agent_wallet=True
        )
        assert agent_adapter.is_agent_wallet is True

    # Autopilot writes netting_snapshot.json and Prometheus emits breaker + netting gauges
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "positions": {"ETH": {"perp_notional_usd": 15_000.0}}}),
        encoding="utf-8",
    )
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        now_ms=1_795_700_000_000,
        daily_closes={c: [100.0] * 50 for c in ap.CTA_UNIVERSE},
    )
    assert (tmp_path / "hl_autopilot" / "netting_snapshot.json").is_file()

    ov = {
        "autopilot": res["state"],
        "circuit_breaker": {"tripped": True, "severity": "degraded"},
        "testnet_audit": [{"mode": "testnet_live", "is_agent_wallet": True}],
        "artifacts": {},
    }
    prom = met.render_prometheus_metrics(ov)
    assert "hl_global_circuit_breaker_tripped 1" in prom
    assert "hl_portfolio_netting_savings_usd" in prom

    gate = pb._build_go_live_gate([], [], [], ov)
    crit_ids = {c["id"]: c["passed"] for c in gate["criteria"]}
    assert crit_ids["agent_wallet_verified"] is True
    assert crit_ids["global_circuit_breaker_clear"] is False
