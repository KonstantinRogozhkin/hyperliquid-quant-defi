from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk


def _meta_map(*coins: str) -> dict[str, ex.AssetSpec]:
    return {c: ex.AssetSpec(coin=c, sz_decimals=4, max_leverage=20) for c in coins}


def test_asset_spec_growth_mode_and_fetch_testnet_meta() -> None:
    spec_default = ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40)
    assert spec_default.growth_mode is False

    payload = {
        "universe": [
            {"name": "BTC", "szDecimals": 5, "maxLeverage": 40},
            {"name": "XYZ", "szDecimals": 2, "maxLeverage": 10, "growthMode": "enabled"},
            {"name": "ABC", "szDecimals": 2, "maxLeverage": 5, "growthMode": True},
        ]
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    with httpx.Client(transport=transport) as client:
        meta = ex.fetch_testnet_meta(client)

    assert meta["BTC"].growth_mode is False
    assert meta["XYZ"].growth_mode is True
    assert meta["ABC"].growth_mode is True


def test_parse_asset_ctxs_and_toxic_asset_filter_blocks_new_entries_only() -> None:
    payload = [
        {"universe": [{"name": "BTC"}, {"name": "WLFI"}, {"name": "OLD"}]},
        [
            {
                "markPx": "100000.0",
                "oraclePx": "100000.0",
                "funding": "0.00001",
                "premium": "0.0002",
                "dayNtlVlm": "500000000.0",
                "openInterest": "2000.0",
            },
            {
                "markPx": "0.20",
                "oraclePx": "0.20",
                "funding": "0.0005",  # 438% APR
                "premium": "0.0040",  # 40 bps
                "dayNtlVlm": "1000000.0",
                "openInterest": "500000.0",  # $100k OI
            },
            {"markPx": "10.0", "oraclePx": "10.0"},
        ],
    ]
    ctxs = risk.parse_asset_ctxs(payload)
    assert ctxs["BTC"].premium_bps == pytest.approx(2.0)
    assert ctxs["BTC"].day_ntl_vlm_usd == pytest.approx(500_000_000.0)
    assert ctxs["BTC"].open_interest_usd == pytest.approx(200_000_000.0)
    assert ctxs["OLD"].premium_bps == 0.0
    assert ctxs["OLD"].day_ntl_vlm_usd == 0.0
    assert ctxs["OLD"].open_interest_usd == 0.0

    limits = ex.RiskLimits(
        max_abs_funding_apr_pct=150.0,
        max_abs_premium_bps=25.0,
        min_entry_day_vol_usd=15_000_000.0,
        min_entry_oi_usd=15_000_000.0,
        max_entry_oracle_dev_pct=0.0,
        min_entry_top5_depth_usd=0.0,
    )
    blocked = ex.toxic_asset_blocked_coins(["BTC", "WLFI"], ctxs, limits)
    assert blocked == {"WLFI"}

    # WLFI new entry is blocked, but existing WLFI position with target=0 still emits reduce_only close.
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"WLFI": 1000.0},
        position_notional_usd={"WLFI": 200.0},
        position_leverage={"BTC": ("cross", 3), "WLFI": ("cross", 3)},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    bbo = {
        "BTC": (99_990.0, 100_010.0, 1_000_000),
        "WLFI": (0.199, 0.201, 1_000_000),
    }
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.20, "WLFI": 0.0},
        _meta_map("BTC", "WLFI"),
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=1_000_000,
        asset_ctxs=ctxs,
    )
    assert res["toxic_asset_blocked_coins"] == ["WLFI"]
    placed_orders = res["orders"]
    assert any(o["coin"] == "WLFI" and o["reduce_only"] is True and o["side"] == "sell" for o in placed_orders)

    # New entry on WLFI is blocked.
    acct_flat = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        position_leverage={"WLFI": ("cross", 3)},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    res_entry = ex.execute_rebalance_cycle(
        acct_flat,
        {"WLFI": 0.20},
        _meta_map("WLFI"),
        {"WLFI": (0.199, 0.201, 1_000_000)},
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=1_000_000,
        asset_ctxs=ctxs,
    )
    assert res_entry["toxic_asset_blocked_coins"] == ["WLFI"]
    assert res_entry["placed_count"] == 0


def test_per_coin_stop_loss_forces_reduce_only_close_and_logs(tmp_path: Path) -> None:
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 1.0, "BTC": -0.02},
        position_notional_usd={"ETH": 2_000.0, "BTC": -2_000.0},
        position_unrealized_pnl_usd={"ETH": -150.0, "BTC": 20.0},
        position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3)},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    limits = ex.RiskLimits(max_coin_unrealized_loss_pct_equity=1.0, min_entry_top5_depth_usd=0.0)
    audit_path = tmp_path / "audit.jsonl"
    res = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20},
        _meta_map("ETH", "BTC"),
        {"ETH": (1999.0, 2001.0, 1_000_000), "BTC": (99_990.0, 100_010.0, 1_000_000)},
        ex.DryRunAdapter(),
        limits=limits,
        audit_log_path=audit_path,
        now_ms=1_000_000,
    )
    assert res["coin_stop_loss_triggered"] == ["ETH"]
    assert res["target_weights"].get("ETH") is None
    orders = res["orders"]
    eth_orders = [o for o in orders if o["coin"] == "ETH"]
    assert len(eth_orders) >= 1
    assert all(o["reduce_only"] is True and o["side"] == "sell" for o in eth_orders)
    audit_row = json.loads(audit_path.read_text(encoding="utf-8").strip())
    assert audit_row["coin_stop_loss_triggered"] == ["ETH"]


def test_reconcile_unhedged_leg_imbalance_refetches_account_after_cancel() -> None:
    class _Adapter(ex.DryRunAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.cancelled_calls = 0
            self.ioc_calls = 0

        def cancel_all_open_orders(
            self, open_orders: list[dict[str, Any]], *, fast: bool = False
        ) -> list[dict[str, Any]]:
            self.cancelled_calls += 1
            return super().cancel_all_open_orders(open_orders, fast=fast)

        def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            self.ioc_calls += 1
            return {"order": order.to_dict(), "status": "ok"}

    # Initial poll: BTC long filled (+1000), ETH short still open (0), elapsed >= timeout.
    stale_acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"BTC": 0.01},
        position_notional_usd={"BTC": 1_000.0},
        open_orders=[{"coin": "ETH", "oid": 42, "side": "A", "sz": "0.5"}],
        observed_at_ms=1_000_000,
    )
    # Right after cancel_all_open_orders, ETH short actually filled!
    fresh_acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"BTC": 0.01, "ETH": -0.5},
        position_notional_usd={"BTC": 1_000.0, "ETH": -1_000.0},
        open_orders=[],
        observed_at_ms=1_001_000,
    )
    calls = iter([stale_acct, fresh_acct])
    ticks = iter([0.0, 35.0])  # immediately hit timeout on first check
    adapter = _Adapter()
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        _meta_map("BTC", "ETH"),
        {"BTC": 0.10, "ETH": -0.10},
        fetch_account_fn=lambda: next(calls),
        fetch_bbo_fn=lambda cs: {"BTC": (99_990.0, 100_010.0, 1_000_000), "ETH": (1999.0, 2001.0, 1_000_000)},
        leg_chase_timeout_s=30.0,
        max_unhedged_leg_usd=25.0,
        sleep_fn=lambda _s: None,
        monotonic_fn=lambda: next(ticks),
    )
    assert adapter.cancelled_calls == 1
    assert adapter.ioc_calls == 0
    assert res["status"] == "hedged"
    assert res["imbalance_usd"] == 0.0


def test_exec10_tight_post_trade_net_delta_pct() -> None:
    # 10,000 equity: BTC=+0.08 (+800), ETH=-0.08 (-800).
    # ETH is blocked by toxic filter, leaving +800 net (8% of equity).
    # At max_post_trade_net_delta_pct=10.0 (1000 > 800), BTC is NOT scaled down.
    # At max_post_trade_net_delta_pct=3.0 (300 < 800), BTC IS scaled down to 0.
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        position_leverage={"BTC": ("cross", 3), "ETH": ("cross", 3)},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    bbo = {"BTC": (99_990.0, 100_010.0, 1_000_000), "ETH": (1999.0, 2001.0, 1_000_000)}
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 100_000_000.0, 100_000_000.0),
        "ETH": risk.AssetCtx(2_000.0, 2_000.0, 300.0, 1.0, 100_000_000.0, 100_000_000.0),
    }
    res_loose = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.08, "ETH": -0.08},
        _meta_map("BTC", "ETH"),
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(max_abs_funding_apr_pct=150.0, max_post_trade_net_delta_pct=10.0, min_entry_top5_depth_usd=0.0),
        now_ms=1_000_000,
        asset_ctxs=ctxs,
    )
    assert res_loose["placed_count"] == 1

    res_tight = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.08, "ETH": -0.08},
        _meta_map("BTC", "ETH"),
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(max_abs_funding_apr_pct=150.0, max_post_trade_net_delta_pct=3.0, min_entry_top5_depth_usd=0.0),
        now_ms=1_000_000,
        asset_ctxs=ctxs,
    )
    assert res_tight["placed_count"] == 0


def test_spot_perp_and_composite_signal_source(tmp_path: Path) -> None:
    sp_path = tmp_path / "spot_perp.json"
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "perp_notional_usd": 1_500.0},
                    "SOL": {"base_symbol": "SOL", "perp_notional_usd": 500.0},
                },
            }
        ),
        encoding="utf-8",
    )
    sa_path = tmp_path / "stat_arb.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "BTC_ETH": {
                        "coin_a": "BTC",
                        "coin_b": "ETH",
                        "sign_a": 1.0,
                        "notional_a_usd": 2_000.0,
                        "notional_b_usd": 2_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    w_sp = ex.resolve_executor_target_weights(
        None, None, signal_source="spot_perp", spot_perp_state_json=sp_path
    )
    assert w_sp == {"ETH": pytest.approx(-0.15), "SOL": pytest.approx(-0.05)}

    w_comp = ex.resolve_executor_target_weights(
        None,
        None,
        signal_source="spot_perp+stat_arb",
        stat_arb_state_json=sa_path,
        spot_perp_state_json=sp_path,
    )
    assert w_comp == {
        "BTC": pytest.approx(0.20),
        "ETH": pytest.approx(-0.35),
        "SOL": pytest.approx(-0.05),
    }

    # Reverse carry position has a long perp leg (+perp_notional / equity)
    rev_path = tmp_path / "spot_perp_rev.json"
    rev_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "direction": "reverse", "perp_notional_usd": 3_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    w_rev = ex.resolve_executor_target_weights(
        None,
        None,
        signal_source="spot_perp+stat_arb",
        stat_arb_state_json=sa_path,
        spot_perp_state_json=rev_path,
    )
    assert w_rev == {"BTC": pytest.approx(0.20), "ETH": pytest.approx(0.10)}


def test_hyperevm_usdt0_actionable_and_reverse_carry_net_apr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evm, "rpc_call", lambda client, method, params, rpc_url="": "0x3e7" if method == "eth_chainId" else "0x10")
    monkeypatch.setattr(evm, "eth_call", lambda client, to, data, rpc_url="": "0x")
    monkeypatch.setattr(evm, "fetch_stable_peg_usdt0_per_usdc", lambda client, rpc_url="": (1.0006, 0, "mock"))
    with httpx.Client() as client:
        h_act = evm.fetch_hyperevm_chain_health(client)
    assert h_act.usdt0_peg_discount_bps == pytest.approx(6.0)
    assert h_act.usdt0_discount_actionable is True

    monkeypatch.setattr(evm, "fetch_stable_peg_usdt0_per_usdc", lambda client, rpc_url="": (1.0004, 0, "mock"))
    with httpx.Client() as client:
        h_inact = evm.fetch_hyperevm_chain_health(client)
    assert h_inact.usdt0_peg_discount_bps == pytest.approx(4.0)
    assert h_inact.usdt0_discount_actionable is False

    # Reverse carry row enrichment
    hourly_neg = -0.25 / (24.0 * 365.0)  # -25.0% APR
    hourly_pos = 0.20 / (24.0 * 365.0)  # +20.0% APR
    perps = {
        "HYPE": {"mark_px": 20.0, "funding_hourly": hourly_neg, "oi_usd": 50_000_000.0},
        "BTC": {"mark_px": 100_000.0, "funding_hourly": hourly_pos, "oi_usd": 500_000_000.0},
    }
    spots = {
        "HYPE": {"mid_px": 20.0, "day_vol_usd": 2_000_000.0},
        "UBTC": {"mid_px": 100_000.0, "day_vol_usd": 5_000_000.0},
    }
    rows = {r.perp_coin: r for r in evm.compute_spot_perp_basis(perps, spots)}
    assert rows["HYPE"].strategy_hint == evm.HINT_REVERSE_CARRY
    assert rows["HYPE"].est_reverse_carry_net_apr_pct == pytest.approx(20.0)
    assert rows["BTC"].strategy_hint == evm.HINT_CASH_CARRY
    assert rows["BTC"].est_reverse_carry_net_apr_pct is None
