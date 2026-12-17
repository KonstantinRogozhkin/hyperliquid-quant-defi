"""Testnet entry depth floor: $500 lets real Testnet BTC/ETH books trade, the 5x-order check still guards size."""

from __future__ import annotations

import pytest

from hl_quant import scheduler as sched
from hl_quant.risk.violations import RiskLimits, evaluate_testnet_l2_liquidity_filters

# Testnet books measured 2026-12-17 00:05 UTC: (best bid, best ask, levels), top-5 USD depth (bid, ask).
BBO = {"BTC": (44_373.0, 44_406.0, 5), "ETH": (1_361.6, 1_362.3, 5), "HYPE": (57.31, 60.73, 5)}
DEPTH = {"BTC": (955.0, 2_276.0), "ETH": (964.0, 837.0), "HYPE": (2_434.0, 71.0)}


def _limits(floor_usd: float) -> RiskLimits:
    return RiskLimits(max_entry_spread_bps=15.0, min_entry_top5_depth_usd=floor_usd, min_entry_depth_order_mult=5.0)


def test_old_5k_floor_blocks_every_testnet_major() -> None:
    reasons = evaluate_testnet_l2_liquidity_filters(
        BBO, _limits(5_000.0), book_depth_usd=DEPTH, order_notional_by_coin={"BTC": 60.0, "ETH": 60.0}
    )
    assert "testnet_l2_depth_insufficient" in reasons["BTC"]
    assert "testnet_l2_depth_insufficient" in reasons["ETH"]


def test_500_floor_admits_small_orders_on_liquid_books_only() -> None:
    reasons = evaluate_testnet_l2_liquidity_filters(
        BBO, _limits(500.0), book_depth_usd=DEPTH, order_notional_by_coin={"BTC": 60.0, "ETH": 60.0, "HYPE": 10.0}
    )
    assert "BTC" not in reasons
    assert "ETH" not in reasons
    # A 580 bps wide, one-sided book stays blocked on both counts.
    assert set(reasons["HYPE"]) == {"testnet_l2_spread_exceeded", "testnet_l2_depth_insufficient"}


def test_5x_order_check_still_blocks_orders_too_big_for_the_book() -> None:
    reasons = evaluate_testnet_l2_liquidity_filters(
        BBO, _limits(500.0), book_depth_usd=DEPTH, order_notional_by_coin={"ETH": 200.0}
    )
    assert "testnet_l2_depth_insufficient" in reasons["ETH"]  # needs 5 x $200 = $1,000 > $837


@pytest.mark.parametrize(("env", "expected"), [(None, "500"), ("1200", "1200")])
def test_worker_passes_depth_floor_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path, env, expected) -> None:
    if env is None:
        monkeypatch.delenv("HL_TESTNET_MIN_TOP5_DEPTH_USD", raising=False)
    else:
        monkeypatch.setenv("HL_TESTNET_MIN_TOP5_DEPTH_USD", env)
    for name in ("testnet_executor", "testnet_orphan_watchdog"):
        job = next(j for j in sched.build_job_specs() if j.name == name)
        cmd = job.build_command(tmp_path, tmp_path, False)
        assert cmd[cmd.index("--min-entry-top5-depth-usd") + 1] == expected
