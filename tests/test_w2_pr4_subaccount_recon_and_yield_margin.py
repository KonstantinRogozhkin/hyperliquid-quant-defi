"""Offline unit tests for Wave 2 PR #4: SubAccountRegistry, Reconciliation & Yield-Bearing Margin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_payback as pb
from hl_quant import hl_reconciliation as rec
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_testnet_executor as ex
from hl_quant import metrics as m


def test_w2_pr4_subaccount_registry_validation_and_env(monkeypatch):
    a1 = "0x" + "a" * 40
    a2 = "0x" + "b" * 40
    reg = ex.SubAccountRegistry({"spot_perp": a1, "cta": a2})
    assert reg.address_for("spot_perp") == a1
    assert reg.address_for("unknown") is None

    with pytest.raises(ValueError, match="Duplicate"):
        ex.SubAccountRegistry({"spot_perp": a1, "cta": "0x" + "A" * 40})

    with pytest.raises(ValueError, match="Invalid EVM"):
        ex.SubAccountRegistry({"spot_perp": "not_an_address"})

    monkeypatch.setenv("HL_TESTNET_SUBACCOUNTS_JSON", json.dumps({"spot_perp": a1, "hip3": a2}))
    reg_env = ex.SubAccountRegistry.from_env()
    assert reg_env.address_for("hip3") == a2


def test_w2_pr4_reconciliation_drift_trips_cb_golive_and_metrics(tmp_path: Path):
    t0 = 1_795_900_000_000
    clean_ch = {
        "marginSummary": {"accountValue": "10000"},
        "assetPositions": [{"position": {"coin": "ETH", "szi": "1.0", "positionValue": "3000", "entryPx": "3000"}}],
    }
    rep_ok = rec.run_reconciliation_tick(
        data_root=tmp_path,
        now_ms=t0,
        clearinghouse_state=clean_ch,
        local_positions={"ETH": 3000.0},
        local_equity_usd=10_000.0,
    )
    assert rep_ok["ok"] is True
    assert rep_ok["total_pos_drift_usd"] == 0.0

    # Also test reading real hl_testnet_risk/latest.json with list per_coin schema
    tr_dir = tmp_path / "hl_testnet_risk"
    tr_dir.mkdir(parents=True, exist_ok=True)
    (tr_dir / "latest.json").write_text(
        json.dumps({"equity_usd": 10_000.0, "per_coin": [{"coin": "ETH", "notional_usd": 3000.0}]}),
        encoding="utf-8",
    )
    rep_from_risk = rec.run_reconciliation_tick(data_root=tmp_path, now_ms=t0, clearinghouse_state=clean_ch)
    assert rep_from_risk["ok"] is True
    assert rep_from_risk["total_pos_drift_usd"] == 0.0

    # Now inject a $500 position drift -> breaches $25 threshold, trips CB & Go-Live Gate
    rep_bad = rec.run_reconciliation_tick(
        data_root=tmp_path,
        now_ms=t0 + 60_000,
        clearinghouse_state=clean_ch,
        local_positions={"ETH": 2500.0},
        local_equity_usd=10_000.0,
    )
    assert rep_bad["ok"] is False
    assert rep_bad["total_pos_drift_usd"] == pytest.approx(500.0)

    cb_st = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 60_000)
    assert cb_st["tripped"] is True
    assert any(r["code"] == "reconciliation_drift" for r in cb_st["reasons"])

    gate = pb._build_go_live_gate([], [], [], {"reconciliation": rep_bad, "circuit_breaker": cb_st})
    rc_crit = next(c for c in gate["criteria"] if c["id"] == "reconciliation_clean")
    assert rc_crit["passed"] is False

    prom = m.render_prometheus_metrics({"reconciliation": rep_bad})
    assert "hl_reconciliation_ok 0" in prom
    assert "hl_reconciliation_drift_usd 500" in prom


def test_w2_pr4_spot_perp_yield_bearing_collateral(tmp_path: Path):
    t0 = 1_795_900_000_000
    t1 = t0 + 24 * 3_600_000
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True, exist_ok=True)
    (ys_dir / "snapshot.json").write_text(
        json.dumps({"inputs": {"khype_apy_pct": 3.65, "sthype_apy_pct": 2.5}}),
        encoding="utf-8",
    )
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 70_000.0,
                "hlp_reserve_usd": 10_000.0,
                "last_tick_ms": t0,
                "positions": {
                    "HYPE": {
                        "base_symbol": "HYPE",
                        "spot_pair": "@336",
                        "spot_token": "KHYPE",
                        "qty": 500.0,
                        "last_spot_px": 20.0,
                        "last_perp_px": 20.0,
                        "spot_notional_usd": 10_000.0,
                        "perp_margin_usd": 10_000.0,
                        "entry_cost_usd": 0.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_basis_mtm_usd": 0.0,
                        "hours_held": 0.0,
                        "last_accrual_ms": t0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    markets = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@336",
            "spot_token": "KHYPE",
            "quote_token": "USDC",
            "spot_mid_px": 20.0,
            "perp_mark_px": 20.0,
            "perp_oracle_px": 20.0,
            "funding_rate_h": 0.00001,
            "spot_day_vol_usd": 10_000_000.0,
            "perp_day_vol_usd": 50_000_000.0,
            "perp_oi_usd": 20_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
        }
    ]
    cfg = spa.SpotPerpPaperConfig(enable_yield_bearing_collateral=True)
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t1,
        markets=markets,
        book_fetcher=lambda _coin: ([(20.0, 10_000.0)], [(20.0, 10_000.0)]),
        hlp_summary=(10.0, 150_000_000.0),
    )
    st = res["state"]
    assert st["cum_collateral_yield_usd"] == pytest.approx(1.0, abs=0.05)  # 10,000 * 3.65% / 365 = $1/day
    assert st["positions"]["HYPE"]["cum_collateral_yield_usd"] == pytest.approx(1.0, abs=0.05)
