from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from unittest.mock import patch

from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from scripts.analytics import run_hl_testnet_executor as runner


def _spec(coin: str, sz_decimals: int = 3) -> ex.AssetSpec:
    return ex.AssetSpec(coin=coin, sz_decimals=sz_decimals, max_leverage=10)


class _RecordingAdapter:
    def __init__(self) -> None:
        self.alo_batches: list[list[ex.PlannedOrder]] = []
        self.alo_orders: list[ex.PlannedOrder] = []
        self.ioc_orders: list[ex.PlannedOrder] = []
        self.cancelled: list[dict] = []

    def place_alo_order(self, order: ex.PlannedOrder) -> dict:
        self.alo_orders.append(order)
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 1}}]}}}

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict]:
        for o in orders:
            if o.tif != "Alo":
                raise ValueError("place_bulk_alo_orders requires a pure ALO batch")
        self.alo_batches.append(list(orders))
        return [{"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": i + 1}}]}}} for i in range(len(orders))]

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict:
        self.ioc_orders.append(order)
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": str(order.sz)}}]}}}

    def cancel_all_open_orders(self, open_orders: list[dict], *, fast: bool = False) -> list[dict]:
        self.cancelled.extend(open_orders)
        return []

    def set_leverage(self, coin: str, leverage: int, is_cross: bool) -> dict:
        return {"status": "ok"}


def test_security_invariants_preserved() -> None:
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert ex.HARD_DATA_VIOLATIONS == ("non_finite", "zero_or_negative_equity", "stale_feed")
    assert ex.ACCOUNT_RISK_VIOLATIONS == (
        "drawdown_limit",
        "capital_floor",
        "low_free_margin",
        "gross_leverage",
        "coin_cap",
    )
    assert ex.FLATTEN_VIOLATIONS == ("drawdown_limit", "capital_floor")
    assert ex.RiskLimits().max_capital_loss_pct == 10.0
    assert ex.RiskLimits().max_active_coins == 0

    sdk_adapter = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    non_alo = ex.PlannedOrder(
        coin="BTC",
        side="buy",
        limit_px=50000.0,
        sz=0.01,
        notional_usd=500.0,
        tif="Ioc",
        reduce_only=False,
    )
    try:
        sdk_adapter.place_bulk_alo_orders([non_alo])
        raise AssertionError("Expected ValueError for non-ALO order in place_bulk_alo_orders")
    except ValueError:
        pass


def test_cap_targets_to_top_liquid_coins_single_and_paired() -> None:
    targets = {f"C{i}": (0.05 if i % 2 == 0 else -0.05) for i in range(15)}
    ctxs = {
        f"C{i}": {"day_ntl_vlm_usd": float((i + 1) * 1_000_000), "open_interest_usd": float((i + 1) * 500_000)}
        for i in range(15)
    }

    unchanged, dropped_none = ex.cap_targets_to_top_liquid_coins(targets, max_active_coins=0, asset_ctxs=ctxs)
    assert unchanged == targets
    assert dropped_none == []

    capped, dropped = ex.cap_targets_to_top_liquid_coins(targets, max_active_coins=10, asset_ctxs=ctxs)
    assert len(capped) == 10
    assert set(capped.keys()) == {f"C{i}" for i in range(5, 15)}
    assert dropped == sorted(f"C{i}" for i in range(5))

    # Pair-aware capping: must never split a pair, and must rank by minimum leg liquidity.
    pair_groups = [
        {"BTC": 0.10, "ILLIQ": -0.10},  # min vol = 100k (dropped despite BTC having 500M)
        {"ETH": 0.10, "SOL": -0.10},    # min vol = 200M (kept)
        {"ARB": 0.05, "OP": -0.05},     # min vol = 50M (kept if max_active_coins=4)
    ]
    pair_targets = {"BTC": 0.10, "ILLIQ": -0.10, "ETH": 0.10, "SOL": -0.10, "ARB": 0.05, "OP": -0.05}
    pair_ctxs = {
        "BTC": {"day_ntl_vlm_usd": 500_000_000.0, "open_interest_usd": 100_000_000.0},
        "ILLIQ": {"day_ntl_vlm_usd": 100_000.0, "open_interest_usd": 50_000.0},
        "ETH": {"day_ntl_vlm_usd": 300_000_000.0, "open_interest_usd": 80_000_000.0},
        "SOL": {"day_ntl_vlm_usd": 200_000_000.0, "open_interest_usd": 60_000_000.0},
        "ARB": {"day_ntl_vlm_usd": 60_000_000.0, "open_interest_usd": 20_000_000.0},
        "OP": {"day_ntl_vlm_usd": 50_000_000.0, "open_interest_usd": 15_000_000.0},
    }
    capped_pairs, dropped_pairs = ex.cap_targets_to_top_liquid_coins(
        pair_targets,
        max_active_coins=4,
        asset_ctxs=pair_ctxs,
        pair_groups=pair_groups,
    )
    assert set(capped_pairs.keys()) == {"ETH", "SOL", "ARB", "OP"}
    assert dropped_pairs == ["BTC", "ILLIQ"]
    assert abs(sum(capped_pairs.values())) < 1e-9


def test_reconcile_residual_delta_fallback_ioc_btc_then_eth() -> None:
    meta = {"ALT": _spec("ALT", 2), "ALT2": _spec("ALT2", 2), "BTC": _spec("BTC", 4), "ETH": _spec("ETH", 3)}
    # Target is paired: +0.20 ALT, -0.20 ALT2 on $10,000 equity -> ALT filled $2,000 long, ALT2 unfilled.
    # Both ALT and ALT2 have wide spreads (50 bps > 10 bps max_entry_spread_bps), so Step 1 IOC chase skips ALT2
    # and Step 2 reduce-only unwind on ALT uses passive ALO (does not immediately reduce imbalance_usd).
    # Step 3 residual delta catch-up (> 2.5% NAV = $250) must short BTC via separate place_ioc_order.
    targets = {"ALT": 0.20, "ALT2": -0.20}
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ALT": 200.0},
        position_notional_usd={"ALT": 2_000.0},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    bbo = {
        "ALT": (9.975, 10.025, 1_000_000),   # 50 bps spread
        "ALT2": (9.975, 10.025, 1_000_000),  # 50 bps spread
        "BTC": (50_000.0, 50_010.0, 1_000_000),  # 2 bps spread
        "ETH": (3_000.0, 3_001.0, 1_000_000),
    }
    ref_px = {"ALT": 10.0, "ALT2": 10.0, "BTC": 50_005.0, "ETH": 3_000.5}
    limits = ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.5, max_child_usd=1_000.0)
    adapter = _RecordingAdapter()

    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        targets,
        fetch_account_fn=lambda: acct,
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: ref_px,
        limits=limits,
        leg_chase_timeout_s=90.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "hedged_fallback_ioc"
    assert len(adapter.ioc_orders) == 1
    fb_order = adapter.ioc_orders[0]
    assert fb_order.coin == "BTC"
    assert fb_order.side == "sell"
    assert fb_order.tif == "Ioc"
    assert fb_order.notional_usd <= 1_000.0
    assert adapter.alo_batches == []

    # If BTC is foreign (owned by MM), Step 3 falls back to ETH.
    adapter_eth = _RecordingAdapter()
    res_eth = ex.reconcile_unhedged_leg_imbalance(
        adapter_eth,
        meta,
        targets,
        fetch_account_fn=lambda: acct,
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: ref_px,
        limits=limits,
        leg_chase_timeout_s=90.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        foreign_coins={"BTC"},
        sleep_fn=lambda _: None,
    )
    assert res_eth["status"] == "hedged_fallback_ioc"
    assert adapter_eth.ioc_orders[0].coin == "ETH"
    assert adapter_eth.ioc_orders[0].side == "sell"


def test_runner_defaults_and_wiring(tmp_path: Path) -> None:
    sig = inspect.signature(runner.main)
    assert sig.parameters["leg_chase_timeout_s"].default.default == 90.0
    assert sig.parameters["max_active_coins"].default.default is None
    assert sig.parameters["max_residual_delta_pct_nav"].default.default is None

    # Smoke test CLI dry-run: default blocked_coins includes WLFI,SKY,PONS,VVV and equity <= 10k caps to 10 coins.
    cli = CliRunner()
    coins = ["BTC", "ETH", "SOL", "ARB", "OP", "AVAX", "DOGE", "LINK", "SUI", "APT", "TIA", "SEI", "WLFI", "SKY", "PONS", "VVV"]
    meta = {c: _spec(c, 3) for c in coins}
    now_ms = int(time.time() * 1000)
    bbo = {c: (99.98, 100.02, now_ms) for c in coins}
    book_tops = {c: (99.98, 100.02, now_ms) for c in coins}
    depth = {c: (100_000.0, 100_000.0) for c in coins}
    ctxs = {
        c: type(
            "Ctx",
            (),
            {
                "oracle_px": 100.0,
                "mark_px": 100.0,
                "premium_bps": 1.0,
                "day_ntl_vlm_usd": float((len(coins) - idx) * 100_000_000),
                "open_interest_usd": float((len(coins) - idx) * 50_000_000),
            },
        )()
        for idx, c in enumerate(coins)
    }
    target_str = ",".join(f"{c}={'0.05' if i % 2 == 0 else '-0.05'}" for i, c in enumerate(coins))

    with (
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={c: 5.0 for c in coins}),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
    ):
        res = cli.invoke(
            runner.app,
            [
                "--targets",
                target_str,
                "--simulated-equity-usd",
                "10000",
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--onchain-events-json",
                str(tmp_path / "missing_onchain.json"),
            ],
        )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["mode"] == "testnet_dry_run"
    assert payload["testnet_url"] == "https://api.hyperliquid-testnet.xyz"
    assert payload["valid_target_coins"] <= 10
    assert len(payload["capped_active_coins_dropped"]) == 6
    for thin_coin in ("WLFI", "SKY", "PONS", "VVV"):
        assert thin_coin in payload["capped_active_coins_dropped"]
        assert thin_coin not in payload["target_weights"]

    # Also verify default blocked_coins blocks WLFI,SKY,PONS,VVV even when max_active_coins=0
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=meta),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(book_tops, depth)),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={c: 5.0 for c in coins}),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
    ):
        res_blk = cli.invoke(
            runner.app,
            [
                "--targets",
                "WLFI=0.05,SKY=-0.05,PONS=0.05,VVV=-0.05,BTC=0.05,ETH=-0.05",
                "--max-active-coins",
                "0",
                "--simulated-equity-usd",
                "10000",
                "--hwm-state",
                str(tmp_path / "hwm2.json"),
                "--onchain-events-json",
                str(tmp_path / "missing_onchain.json"),
            ],
        )
    assert res_blk.exit_code == 0, res_blk.output
    payload_blk = json.loads(res_blk.output)
    assert payload_blk["placed_count"] == 2
    for thin_coin in ("WLFI", "SKY", "PONS", "VVV"):
        assert thin_coin in payload_blk["toxic_asset_blocked_coins"]
    assert {o["coin"] for o in payload_blk["sample_orders"]} == {"BTC", "ETH"}
