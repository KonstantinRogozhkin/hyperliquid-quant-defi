"""Wave 2 tests: CTA -3.0 sigma squeeze guard, dying-alt filter, subslot LVR stress, STP & surveillance audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import execution_stress as es
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_testnet_executor as ex
from hl_quant import universe_selection as us


def test_cta_crowded_short_squeeze_guard_haircuts_stretched_shorts() -> None:
    # Construct a steady -1.5%/day crash over 45 days -> z-score well below -3.0
    closes_crash = [float(100.0 * np.exp(-0.015 * i)) for i in range(46)]
    sig, _, mean_z = ap.compute_tsmom_signal_with_zscore(closes_crash)
    assert sig < -0.9
    assert mean_z <= -3.0

    cfg = ap.AutopilotConfig(
        enable_cta_squeeze_guard=True,
        cta_squeeze_z_threshold=-3.0,
        cta_squeeze_funding_apr_threshold=-25.0,
        cta_squeeze_short_haircut=0.50,
    )
    snap_normal = ap.compute_crisis_cta_weights(
        {"BTC": closes_crash},
        cfg=cfg,
        funding_apr_by_coin={"BTC": +5.0},  # positive funding -> not crowded short
    )
    snap_crowded = ap.compute_crisis_cta_weights(
        {"BTC": closes_crash},
        cfg=cfg,
        funding_apr_by_coin={"BTC": -45.0},  # crowded short funding <= -25% APR
    )
    assert snap_normal["assets"]["BTC"]["squeeze_guard_active"] is False
    assert snap_crowded["assets"]["BTC"]["squeeze_guard_active"] is True
    assert abs(snap_crowded["weights"]["BTC"]) == pytest.approx(0.50 * abs(snap_normal["weights"]["BTC"]), abs=1e-3)


def test_universe_selection_rejects_dying_alt_tail_without_lookahead() -> None:
    t0 = 1_790_000_000_000
    n_train = 28 * 24
    n_test = 7 * 24
    idx = pd.Index([t0 + i * 3_600_000 for i in range(n_train + n_test)], name="hour_ms")
    split_ms = t0 + n_train * 3_600_000

    # Prior 21d has $10M/day HL volume; recent 7d of train collapses to $1.5M/day (retention = 0.15 < 0.35);
    # Test period has $100M/day spike which MUST NOT leak into train_liquidity_stats!
    hl_hourly = np.concatenate(
        [
            np.full(21 * 24, 10_000_000.0 / 24.0),
            np.full(7 * 24, 1_500_000.0 / 24.0),
            np.full(n_test, 100_000_000.0 / 24.0),
        ]
    )
    panel = pd.DataFrame(
        {
            "hl_close": 10.0,
            "cex_close": 10.0,
            "hl_notional_usd": hl_hourly,
            "cex_notional_usd": np.full(len(idx), 12_000_000.0 / 24.0),
        },
        index=idx,
    )
    st_legacy = us.train_liquidity_stats(
        "DEADALT", panel, split_hour_ms=split_ms, expected_train_hours=n_train, reject_dying_alt_tail=False
    )
    st_strict = us.train_liquidity_stats(
        "DEADALT", panel, split_hour_ms=split_ms, expected_train_hours=n_train, reject_dying_alt_tail=True
    )
    assert st_legacy.eligible is True
    assert st_strict.hl_vol_retention_ratio == pytest.approx(0.15, abs=0.01)
    assert st_strict.eligible is False
    assert "dying_alt_vol_decay" in st_strict.reject_reason


def test_subsecond_lvr_stress_and_cex_dex_maker_drag() -> None:
    lvr_fast = es.estimate_subslot_maker_lvr_bps(4.0, slot_sec=0.20, hedge_rtt_sec=0.05)
    lvr_slow = es.estimate_subslot_maker_lvr_bps(4.0, slot_sec=1.00, hedge_rtt_sec=0.20)
    assert 0.0 < lvr_fast < lvr_slow

    idx = pd.Index([1_796_000_000_000 + i * 3_600_000 for i in range(200)], name="hour_ms")
    r_base = pd.Series(np.full(200, 0.0002), index=idx)
    dw = pd.Series(np.where(np.arange(200) % 4 == 0, 0.5, 0.0), index=idx)
    lv = pd.Series(np.full(200, 0.004), index=idx)

    sc_clean = es.StressScenario("clean", 0.0, 0.0, 0.0, 0.0, subsecond_adverse_prob=0.0, subsecond_lvr_bps=0.0)
    sc_lvr = es.StressScenario("lvr_only", 0.0, 0.0, 0.0, 0.0, subsecond_adverse_prob=0.50, subsecond_lvr_bps=3.0)
    res = es.run_execution_monte_carlo(r_base, dw, lv, scenarios=(sc_clean, sc_lvr), n_paths=100, seed=11)
    assert res[1].median_apr < res[0].median_apr

    cfg_maker = cxd.CexDexPaperConfig(use_hl_maker_fee=True, hl_maker_fee_bps=1.5, maker_subslot_lvr_bps=1.2)
    cfg_taker = cxd.CexDexPaperConfig(use_hl_maker_fee=False, hl_taker_fee_bps=4.5, maker_subslot_lvr_bps=1.2)
    assert cfg_maker.one_way_hl_bps == pytest.approx(2.7)
    assert cfg_taker.one_way_hl_bps == pytest.approx(4.5)


def test_cross_subaccount_stp_and_surveillance_audit_trail(tmp_path: Path) -> None:
    # Sibling MM subaccount rests an ETH ask at 2499.5 (which our buy at 2499.8 would cross!)
    sibling_orders = {
        "0x" + "2" * 40: [
            {"coin": "ETH", "side": "A", "limitPx": "2499.5"},
            {"coin": "BTC", "side": "A", "limitPx": "101000.0"},
        ]
    }
    cands = [
        ex.PlannedOrder(coin="ETH", side="buy", limit_px=2499.8, sz=0.1, notional_usd=249.98),
        ex.PlannedOrder(coin="BTC", side="buy", limit_px=99990.0, sz=0.01, notional_usd=999.90),
    ]
    allowed, conflicts = pn.check_subaccount_stp_conflicts(cands, sibling_orders, own_subaccount="0x" + "1" * 40)
    assert [o.coin for o in allowed] == ["BTC"]
    assert len(conflicts) == 1 and conflicts[0]["coin"] == "ETH"

    # Full rebalance cycle writes surveillance_meta & stp_prevented_coins into audit.jsonl
    now_ms = 1_796_000_000_000
    account = ex.AccountSnapshot(
        observed_at_ms=now_ms,
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
    )
    meta = {
        "ETH": ex.AssetSpec("ETH", sz_decimals=3, max_leverage=25),
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=40),
    }
    bbo = {
        "ETH": (2499.8, 2500.2, now_ms),
        "BTC": (99_990.0, 100_010.0, now_ms),
    }
    audit_path = tmp_path / "audit.jsonl"
    adapter = ex.DryRunAdapter()
    summary = ex.execute_rebalance_cycle(
        account,
        {"ETH": 0.10, "BTC": 0.10},
        meta,
        bbo,
        adapter,
        audit_log_path=audit_path,
        now_ms=now_ms,
        sleeve_id="stat_arb_paper",
        subaccount_address="0x" + "1" * 40,
        sibling_open_orders_by_subaccount=sibling_orders,
    )
    surv = summary["surveillance_meta"]
    assert surv["algo_id"] == "stat_arb_paper"
    assert surv["stp_prevented_coins"] == ["ETH"]
    assert "ETH" in surv["pre_trade_bbo"] and "BTC" in surv["pre_trade_bbo"]
    assert len(surv["risk_snapshot_sha256"]) == 16

    logged = json.loads(audit_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert logged["surveillance_meta"]["stp_prevented_coins"] == ["ETH"]
    assert [(o.get("coin") or o["order"]["coin"]) for o in summary["orders"]] == ["BTC"]
