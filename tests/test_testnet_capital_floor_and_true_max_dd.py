"""Testnet capital-floor kill-switch and never-re-anchored all-time max drawdown (2026-11-28 review).

Observed live: two drawdown flattens (5.69% / 5.66% below a $1006.55 HWM), then the HWM was
re-anchored to $949.60 after the 4h cooldown and trading resumed, while
``hl_strategy_max_dd_pct{strategy="testnet_alo_live"}`` reported 0.165%.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.metrics import render_prometheus_metrics

NOW = 1_795_800_000_000


def _acct(equity: float, *, positions: dict[str, float] | None = None, notional: dict[str, float] | None = None):
    return ex.AccountSnapshot(
        equity_usd=equity,
        free_margin_usd=equity * 0.9,
        positions_sz=positions or {},
        open_orders=[],
        observed_at_ms=NOW,
        position_notional_usd=notional or {},
    )


def _meta(*coins: str) -> dict[str, ex.AssetSpec]:
    return {c: ex.AssetSpec(c, sz_decimals=2, max_leverage=10) for c in coins}


# ----------------------------------------------------------------- 1. capital-floor kill-switch


def test_capital_floor_trips_on_cumulative_loss_vs_net_deposits_even_at_fresh_hwm():
    limits = ex.RiskLimits()
    # HWM was just re-anchored to current equity: the drawdown gate is silent ...
    acct = _acct(895.0)
    common = {"high_water_mark_usd": 895.0, "now_ms": NOW}
    assert ex.check_kill_switch(acct, {}, {}, limits, **common) == []
    # ... but a 10.5% loss vs $1000 of net deposits trips the never-re-anchored floor.
    v = ex.check_kill_switch(acct, {}, {}, limits, capital_base_usd=1_000.0, **common)
    assert v == ["capital_floor:10.50%>=10.00%"]
    assert ex.classify_violations(v)[1] is True  # account-risk -> derisk, cancel everything
    # Within the floor, unknown base, or floor disabled: no violation.
    assert ex.check_kill_switch(_acct(948.0), {}, {}, limits, capital_base_usd=1_000.0, high_water_mark_usd=948.0) == []
    assert ex.check_kill_switch(acct, {}, {}, limits, capital_base_usd=None, **common) == []
    assert ex.check_kill_switch(acct, {}, {}, limits, capital_base_usd=0.0, **common) == []
    off = ex.RiskLimits(max_capital_loss_pct=0.0)
    assert ex.check_kill_switch(acct, {}, {}, off, capital_base_usd=1_000.0, **common) == []


def test_capital_floor_uses_conservative_oracle_equity():
    v = ex.check_kill_switch(
        _acct(905.0), {}, {}, ex.RiskLimits(), high_water_mark_usd=905.0, capital_base_usd=1_000.0, oracle_equity_usd=899.0
    )
    assert v == ["capital_floor:10.10%>=10.00%"]


def test_capital_floor_flattens_and_logs_capital_fields():
    acct = _acct(880.0, positions={"SOL": 1.0, "ETH": -0.02}, notional={"SOL": 100.0, "ETH": -40.0})
    bbo = {"SOL": (100.0, 100.1, NOW), "ETH": (2_000.0, 2_001.0, NOW)}
    adapter = ex.DryRunAdapter()
    res = ex.execute_rebalance_cycle(
        acct,
        {"SOL": 0.10, "ETH": -0.04},
        _meta("SOL", "ETH"),
        bbo,
        adapter,
        high_water_mark_usd=880.0,  # freshly re-anchored: no drawdown_limit
        now_ms=NOW,
        capital_base_usd=1_000.0,
    )
    assert res["status"] == "kill_switch_triggered"
    assert res["violations"] == ["capital_floor:12.00%>=10.00%"]
    assert res["derisk_mode"] == "flatten"
    assert {(o["coin"], o["side"]) for o in adapter.placed} == {("SOL", "sell"), ("ETH", "buy")}
    assert all(o["reduce_only"] for o in adapter.placed)
    assert res["capital_base_usd"] == pytest.approx(1_000.0)
    assert res["capital_loss_pct"] == pytest.approx(12.0)


def test_capital_floor_survives_hwm_reanchor_after_flatten_cooldown(tmp_path: Path):
    hwm_path = tmp_path / "hwm.json"
    audit = tmp_path / "audit.jsonl"
    hwm_path.write_text(json.dumps({"high_water_mark_usd": 1_000.0}))
    flatten_rec = {
        "ts_ms": NOW - 5 * 3_600_000,
        "mode": "testnet_live",
        "status": "kill_switch_triggered",
        "derisk_mode": "flatten",
        "violations": ["drawdown_limit:11.00%>=5.00%", "capital_floor:11.00%>=10.00%"],
    }
    audit.write_text(json.dumps(flatten_rec) + "\n")
    new_hwm, did = ex.reanchor_hwm_after_flatten(
        hwm_path, audit, stored_hwm=1_000.0, oracle_equity_usd=890.0, gross_notional_usd=0.0, now_ms=NOW
    )
    assert did and new_hwm == pytest.approx(890.0)
    # The HWM gate is re-armed, the capital floor is not.
    v = ex.check_kill_switch(_acct(890.0), {}, {}, ex.RiskLimits(), high_water_mark_usd=new_hwm, capital_base_usd=1_000.0)
    assert v == ["capital_floor:11.00%>=10.00%"]


def test_risk_probe_capital_floor_fields():
    out = risk.capital_floor_fields(948.0, 1_000.0)
    assert out == {
        "capital_base_usd": 1_000.0,
        "capital_floor_base_usd": 1_000.0,
        "capital_loss_pct": 5.2,
        "capital_floor_loss_pct": 10.0,
        "capital_floor_headroom_pct": 4.8,
    }
    assert risk.capital_floor_fields(948.0, None) == {}


# ----------------------------------------------------------------- 2. all-time drawdown tracker


def _audit_line(dd: float, *, mode: str = "testnet_live") -> str:
    return json.dumps({"ts_ms": NOW, "mode": mode, "status": "ok", "drawdown_pct": dd})


def test_max_audit_drawdown_pct_ignores_dry_run_and_bad_rows(tmp_path: Path):
    audit = tmp_path / "audit.jsonl"
    audit.write_text("\n".join([_audit_line(1.07), _audit_line(5.69), _audit_line(9.9, mode="dry_run"), "{bad", ""]))
    assert risk.max_audit_drawdown_pct(audit) == pytest.approx(5.69)
    assert risk.max_audit_drawdown_pct(tmp_path / "missing.jsonl") == 0.0


def test_tracker_seeds_from_pre_reanchor_peak_and_never_reanchors(tmp_path: Path):
    path = tmp_path / "dd.json"
    # Live state: pre-re-anchor HWM $1006.55, re-anchored HWM $949.60, equity $948.03.
    first = risk.update_drawdown_tracker(
        path, equity_usd=948.03, cur_net_flow_usd=1_000.0, seed_peak_usd=1_006.55, seed_max_drawdown_pct=5.69, now_ms=NOW
    )
    assert first["peak_equity_usd"] == pytest.approx(1_006.55)
    assert first["drawdown_from_peak_pct"] == pytest.approx(5.8139, abs=1e-3)
    assert first["max_drawdown_pct"] == pytest.approx(5.8139, abs=1e-3)
    # Partial recovery: current drawdown shrinks, the historical maximum stays.
    second = risk.update_drawdown_tracker(path, equity_usd=990.0, cur_net_flow_usd=1_000.0, seed_peak_usd=990.0)
    assert second["peak_equity_usd"] == pytest.approx(1_006.55)
    assert second["drawdown_from_peak_pct"] == pytest.approx(1.6446, abs=1e-3)
    assert second["max_drawdown_pct"] == pytest.approx(5.8139, abs=1e-3)
    # New peak ratchets.
    third = risk.update_drawdown_tracker(path, equity_usd=1_010.0, cur_net_flow_usd=1_000.0)
    assert third["peak_equity_usd"] == pytest.approx(1_010.0)
    assert third["drawdown_from_peak_pct"] == 0.0
    assert third["max_drawdown_pct"] == pytest.approx(5.8139, abs=1e-3)


def test_tracker_is_flow_adjusted_and_skips_ratchet_on_ledger_outage(tmp_path: Path):
    path = tmp_path / "dd.json"
    risk.update_drawdown_tracker(path, equity_usd=1_000.0, cur_net_flow_usd=1_000.0)
    # $500 deposit is not profit: peak shifts with it, no drawdown and no new max.
    dep = risk.update_drawdown_tracker(path, equity_usd=1_500.0, cur_net_flow_usd=1_500.0)
    assert dep["peak_equity_usd"] == pytest.approx(1_500.0)
    assert dep["max_drawdown_pct"] == 0.0
    # $750 withdrawal is not a drawdown either (multiplicative scaling).
    wd = risk.update_drawdown_tracker(path, equity_usd=750.0, cur_net_flow_usd=750.0)
    assert wd["peak_equity_usd"] == pytest.approx(750.0)
    assert wd["max_drawdown_pct"] == 0.0
    before = json.loads(path.read_text())
    # Ledger unreadable while tracking flows: an unseen withdrawal must not register as drawdown.
    out = risk.update_drawdown_tracker(path, equity_usd=500.0, cur_net_flow_usd=None)
    assert out["max_drawdown_pct"] == 0.0
    assert json.loads(path.read_text()) == before


# ----------------------------------------------------------------- 3. /metrics


def _overview(*, violations: list[str], risk_extra: dict) -> dict:
    return {
        "attribution": {
            "observed_at_ms": NOW,
            "equity_usd": 949.6,
            "deposited_capital_usd": 1_000.0,
            "liq_warnings": [],
            "adl_warnings": [],
        },
        "testnet_audit_recent": [
            {
                "ts_ms": NOW + 1_000,
                "mode": "testnet_live",
                "status": "kill_switch_triggered",
                "derisk_mode": "flatten",
                "violations": violations,
                "high_water_mark_usd": 1_006.55,
                "placed_count": 0,
            }
        ],
        "testnet_risk": {
            "observed_at_ms": NOW + 900_000,
            "equity_usd": 948.03,
            "high_water_mark_usd": 949.6,  # re-anchored after the flatten cooldown
            "hwm_reanchored_at_ms": NOW + 600_000,
            "gross_leverage": 0.0,
            "unmanaged_orphan_positions": 0,
            "drawdown_pct": 0.165,
            "kill_switch_drawdown_pct": 5.0,
            **risk_extra,
        },
    }


_LBL = '{strategy="testnet_alo_live",category="Live Testnet",mode="testnet"}'


def test_metrics_report_all_time_testnet_max_drawdown_not_reanchored_one():
    txt = render_prometheus_metrics(
        _overview(
            violations=["drawdown_limit:5.66%>=5.00%"],
            risk_extra={
                "peak_equity_usd": 1_006.55,
                "drawdown_from_peak_pct": 5.8139,
                "max_drawdown_pct": 5.8139,
                "capital_loss_pct": 5.197,
                "capital_floor_headroom_pct": 4.803,
            },
        ),
        now_utc=datetime(2026, 11, 28, 19, 0, tzinfo=timezone.utc),
    )
    assert f"hl_strategy_max_dd_pct{_LBL} 5.8139" in txt
    assert f"hl_strategy_current_dd_pct{_LBL} 5.8139" in txt
    assert "hl_testnet_drawdown_pct 0.165" in txt  # kill-switch view (vs re-anchored HWM) unchanged
    assert "hl_testnet_max_drawdown_pct 5.8139" in txt
    assert "hl_testnet_peak_equity_usd 1006.55" in txt
    assert "hl_testnet_capital_floor_headroom_pct 4.803" in txt
    assert "hl_testnet_last_cycle_ok 1" in txt  # completed drawdown flatten + re-anchor -> recovered


def test_metrics_keep_capital_floor_flatten_latched_after_reanchor():
    txt = render_prometheus_metrics(
        _overview(violations=["drawdown_limit:11.00%>=5.00%", "capital_floor:11.00%>=10.00%"], risk_extra={}),
        now_utc=datetime(2026, 11, 28, 19, 0, tzinfo=timezone.utc),
    )
    assert "hl_testnet_last_cycle_ok 0" in txt
    # Without tracker fields the legacy (HWM-based) drawdown is still reported.
    assert f"hl_strategy_max_dd_pct{_LBL} 0.165" in txt
