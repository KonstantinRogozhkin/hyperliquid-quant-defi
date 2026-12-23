from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from scripts.analytics import run_hl_testnet_executor as runner


def _spec(coin: str, sz_decimals: int = 3) -> ex.AssetSpec:
    return ex.AssetSpec(coin=coin, sz_decimals=sz_decimals, max_leverage=10)


class _RecordingAdapter:
    def __init__(self, *, api_url: str | None = None) -> None:
        self.api_url = api_url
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

    def _run_stateful_fallback(*, foreign_coins: set[str] | None = None):
        pos_sz = dict(acct.positions_sz)
        pos_ntl = dict(acct.position_notional_usd)

        class _StatefulAdapter(_RecordingAdapter):
            def place_ioc_order(self, order: ex.PlannedOrder) -> dict:
                rec = super().place_ioc_order(order)
                delta_sz = order.sz if order.side == "buy" else -order.sz
                pos_sz[order.coin] = pos_sz.get(order.coin, 0.0) + delta_sz
                mid = 0.5 * (bbo[order.coin][0] + bbo[order.coin][1])
                pos_ntl[order.coin] = pos_sz[order.coin] * mid
                return rec

        def _fetch_acct() -> ex.AccountSnapshot:
            return ex.AccountSnapshot(
                equity_usd=10_000.0,
                free_margin_usd=8_000.0,
                positions_sz=dict(pos_sz),
                open_orders=[],
                observed_at_ms=1_700_000_001_000,
                position_notional_usd=dict(pos_ntl),
            )

        adp = _StatefulAdapter()
        result = ex.reconcile_unhedged_leg_imbalance(
            adp,
            meta,
            targets,
            fetch_account_fn=_fetch_acct,
            fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
            fetch_reference_px_fn=lambda: ref_px,
            limits=limits,
            leg_chase_timeout_s=90.0,
            max_unhedged_leg_usd=0.0,
            max_residual_delta_pct_nav=2.5,
            enable_beta_hedge_fallback=True,
            foreign_coins=foreign_coins,
            sleep_fn=lambda _: None,
        )
        return adp, result

    adapter, res = _run_stateful_fallback()
    assert res["status"] == "hedged_fallback_ioc"
    assert abs(res["imbalance_usd"]) <= 250.0
    assert len(adapter.ioc_orders) == 2
    for fb_order in adapter.ioc_orders:
        assert fb_order.coin == "BTC"
        assert fb_order.side == "sell"
        assert fb_order.tif == "Ioc"
        assert fb_order.notional_usd <= 1_000.0
    assert adapter.alo_batches == []

    # Stateless/unfilled IOC leaves residual > tolerance -> must return partial_fallback_ioc, never hedged_fallback_ioc.
    adapter_partial = _RecordingAdapter()
    res_partial = ex.reconcile_unhedged_leg_imbalance(
        adapter_partial,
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
    assert res_partial["status"] == "partial_fallback_ioc"
    assert abs(res_partial["imbalance_usd"]) > 250.0

    # If BTC is foreign (owned by MM), Step 3 falls back to ETH.
    adapter_eth, res_eth = _run_stateful_fallback(foreign_coins={"BTC"})
    assert res_eth["status"] == "hedged_fallback_ioc"
    assert abs(res_eth["imbalance_usd"]) <= 250.0
    assert adapter_eth.ioc_orders[0].coin == "ETH"
    assert adapter_eth.ioc_orders[0].side == "sell"


def test_reconcile_cancels_resting_alo_unwind_before_fallback_and_respects_allow_entry_orders() -> None:
    meta = {"ALT": _spec("ALT", 2), "ALT2": _spec("ALT2", 2), "BTC": _spec("BTC", 4)}
    targets = {"ALT": 0.2, "ALT2": -0.2}
    # ALT has wide spread (50 bps > 10 bps) -> Step 2 places resting reduce-only ALO unwind.
    bbo = {
        "ALT": (9.975, 10.025, 1_000_000),
        "ALT2": (9.975, 10.025, 1_000_000),
        "BTC": (50_000.0, 50_005.0, 1_000_000),
    }
    ref_px = {"ALT": 10.0, "ALT2": 10.0, "BTC": 50_002.5}
    limits = ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.5, max_child_usd=2_500.0)

    # Case A: Cancellation cannot be confirmed -> Step 3 MUST NOT place fallback IOC!
    open_orders_sticky = [{"coin": "ALT", "oid": 9001}]

    class _CancelStickyAdapter(_RecordingAdapter):
        def cancel_all_open_orders(self, open_orders: list[dict], *, fast: bool = False) -> list[dict]:
            self.cancelled.append(list(open_orders))
            return []

    sticky_adp = _CancelStickyAdapter()
    acct_sticky = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ALT": 200.0},
        open_orders=open_orders_sticky,
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"ALT": 2_000.0},
    )
    res_sticky = ex.reconcile_unhedged_leg_imbalance(
        sticky_adp,
        meta,
        targets,
        fetch_account_fn=lambda: acct_sticky,
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: ref_px,
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_sticky["status"] == "unwound_alo_cancel_unconfirmed"
    assert sticky_adp.ioc_orders == []

    # Case B: allow_entry_orders=False skips Step 1 & Step 3 non-reduce-only orders.
    ro_adp = _RecordingAdapter()
    acct_ro = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ALT": 200.0},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"ALT": 2_000.0},
    )
    res_ro = ex.reconcile_unhedged_leg_imbalance(
        ro_adp,
        meta,
        targets,
        fetch_account_fn=lambda: acct_ro,
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: ref_px,
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        allow_entry_orders=False,
        sleep_fn=lambda _: None,
    )
    assert res_ro["status"] == "unwound_alo"
    assert len(ro_adp.alo_orders) == 1
    assert all(o.reduce_only for o in ro_adp.alo_orders)
    assert ro_adp.ioc_orders == []

    # Case C (PR #101 review finding): when BTC/ETH fail fallback eligibility (wide spread),
    # Step 2's resting ALO unwind MUST NOT be cancelled.
    bbo_wide_fb = {
        "ALT": (9.975, 10.025, 1_000_000),
        "ALT2": (9.975, 10.025, 1_000_000),
        "BTC": (49_950.0, 50_050.0, 1_000_000),  # 20 bps > 10 bps cap
    }
    preserve_adp = _RecordingAdapter()
    res_preserve = ex.reconcile_unhedged_leg_imbalance(
        preserve_adp,
        meta,
        targets,
        fetch_account_fn=lambda: acct_ro,
        fetch_bbo_fn=lambda cs: {c: bbo_wide_fb[c] for c in cs if c in bbo_wide_fb},
        fetch_reference_px_fn=lambda: ref_px,
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_preserve["status"] == "unwound_alo"
    assert preserve_adp.cancelled == []
    assert preserve_adp.ioc_orders == []
    assert len(preserve_adp.alo_orders) == 1
    assert preserve_adp.alo_orders[0].reduce_only is True

    # Case D: BTC IOC rejected -> falls through to ETH IOC; if both BTC & ETH IOC rejected after
    # cancelling Step 2's ALO unwind, Step 3 restores the reduce-only ALO unwind.
    meta_fb = {**meta, "ETH": _spec("ETH", 3)}
    bbo_fb = {**bbo, "ETH": (3_000.0, 3_001.0, 1_000_000)}
    ref_fb = {**ref_px, "ETH": 3_000.5}

    class _BtcRejectEthFillAdapter(_RecordingAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.pos_sz = {"ALT": 200.0}
            self.pos_ntl = {"ALT": 2_000.0}
            self.open_orders: list[dict] = []

        def place_alo_order(self, order: ex.PlannedOrder) -> dict:
            rec = super().place_alo_order(order)
            self.open_orders.append({"coin": order.coin, "oid": len(self.alo_orders)})
            return rec

        def cancel_all_open_orders(self, open_orders: list[dict], *, fast: bool = False) -> list[dict]:
            self.cancelled.extend(open_orders)
            c_coins = {o["coin"] for o in open_orders}
            self.open_orders = [o for o in self.open_orders if o["coin"] not in c_coins]
            return []

        def place_ioc_order(self, order: ex.PlannedOrder) -> dict:
            self.ioc_orders.append(order)
            if order.coin == "BTC":
                return {"status": "err", "response": "rejected"}
            delta = order.sz if order.side == "buy" else -order.sz
            self.pos_sz[order.coin] = self.pos_sz.get(order.coin, 0.0) + delta
            mid = 0.5 * (bbo_fb[order.coin][0] + bbo_fb[order.coin][1])
            self.pos_ntl[order.coin] = self.pos_sz[order.coin] * mid
            return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": str(order.sz)}}]}}}

    eth_fallthrough_adp = _BtcRejectEthFillAdapter()
    res_eth_fall = ex.reconcile_unhedged_leg_imbalance(
        eth_fallthrough_adp,
        meta_fb,
        targets,
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_000.0,
            positions_sz=dict(eth_fallthrough_adp.pos_sz),
            open_orders=list(eth_fallthrough_adp.open_orders),
            observed_at_ms=1_700_000_000_000,
            position_notional_usd=dict(eth_fallthrough_adp.pos_ntl),
        ),
        fetch_bbo_fn=lambda cs: {c: bbo_fb[c] for c in cs if c in bbo_fb},
        fetch_reference_px_fn=lambda: ref_fb,
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_eth_fall["status"] == "hedged_fallback_ioc"
    assert [o.coin for o in eth_fallthrough_adp.ioc_orders] == ["BTC", "ETH"]

    class _AllIocRejectAdapter(_BtcRejectEthFillAdapter):
        def place_ioc_order(self, order: ex.PlannedOrder) -> dict:
            self.ioc_orders.append(order)
            return {"status": "err", "response": "rejected"}

    restore_adp = _AllIocRejectAdapter()
    res_restore = ex.reconcile_unhedged_leg_imbalance(
        restore_adp,
        meta_fb,
        targets,
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_000.0,
            positions_sz=dict(restore_adp.pos_sz),
            open_orders=list(restore_adp.open_orders),
            observed_at_ms=1_700_000_000_000,
            position_notional_usd=dict(restore_adp.pos_ntl),
        ),
        fetch_bbo_fn=lambda cs: {c: bbo_fb[c] for c in cs if c in bbo_fb},
        fetch_reference_px_fn=lambda: ref_fb,
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_restore["status"] == "unwound_alo"
    assert len(restore_adp.alo_orders) == 2
    assert all(o.reduce_only for o in restore_adp.alo_orders)

    # Case E (PR #101 df5c706 Codex finding): partial fallback IOC ($500 fill, then subsequent IOCs rejected)
    # MUST restore a resized reduce-only ALO unwind for the remaining $1,500 imbalance.
    class _PartialFillThenRejectAdapter(_BtcRejectEthFillAdapter):
        def place_ioc_order(self, order: ex.PlannedOrder) -> dict:
            self.ioc_orders.append(order)
            if len(self.ioc_orders) == 1:
                delta = order.sz if order.side == "buy" else -order.sz
                self.pos_sz[order.coin] = self.pos_sz.get(order.coin, 0.0) + delta
                mid = 0.5 * (bbo_fb[order.coin][0] + bbo_fb[order.coin][1])
                self.pos_ntl[order.coin] = self.pos_sz[order.coin] * mid
                return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": str(order.sz)}}]}}}
            return {"status": "err", "response": "rejected"}

    partial_adp = _PartialFillThenRejectAdapter()
    limits_500 = ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.5, max_child_usd=500.0)
    res_part_restore = ex.reconcile_unhedged_leg_imbalance(
        partial_adp,
        meta_fb,
        targets,
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_000.0,
            positions_sz=dict(partial_adp.pos_sz),
            open_orders=list(partial_adp.open_orders),
            observed_at_ms=1_700_000_000_000,
            position_notional_usd=dict(partial_adp.pos_ntl),
        ),
        fetch_bbo_fn=lambda cs: {c: bbo_fb[c] for c in cs if c in bbo_fb},
        fetch_reference_px_fn=lambda: ref_fb,
        limits=limits_500,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_part_restore["status"] == "partial_fallback_ioc"
    assert len(partial_adp.alo_orders) == 2
    assert partial_adp.alo_orders[-1].coin == "ALT"
    assert partial_adp.alo_orders[-1].reduce_only is True
    assert partial_adp.alo_orders[-1].notional_usd <= 1_550.0

    # Case F (PR #101 558bf04 Codex finding): confirmed BTC IOC fill with delayed/stale account snapshot
    # MUST NOT switch to ETH and double-hedge the already-neutralized exposure.
    stale_adp = _RecordingAdapter()
    stale_acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ALT": 200.0},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"ALT": 2_000.0},
    )
    res_stale = ex.reconcile_unhedged_leg_imbalance(
        stale_adp,
        meta_fb,
        targets,
        fetch_account_fn=lambda: stale_acct,
        fetch_bbo_fn=lambda cs: {c: bbo_fb[c] for c in cs if c in bbo_fb},
        fetch_reference_px_fn=lambda: ref_fb,
        limits=ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.5, max_child_usd=2_500.0),
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=0.0,
        max_residual_delta_pct_nav=2.5,
        enable_beta_hedge_fallback=True,
        sleep_fn=lambda _: None,
    )
    assert res_stale["status"] == "hedged_fallback_ioc"
    assert [o.coin for o in stale_adp.ioc_orders] == ["BTC"]


def test_runner_skips_reconciliation_on_kill_switch_or_flat_account(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cli = CliRunner()
    meta = {"BTC": _spec("BTC", 4), "ETH": _spec("ETH", 3)}
    now_ms = int(time.time() * 1000)
    bbo = {"BTC": (50_000.0, 50_010.0, now_ms), "ETH": (3_000.0, 3_001.0, now_ms)}
    book_tops = {"BTC": (50_000.0, 50_010.0, now_ms), "ETH": (3_000.0, 3_001.0, now_ms)}
    depth = {"BTC": (100_000.0, 100_000.0), "ETH": (100_000.0, 100_000.0)}
    flat_acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=now_ms,
    )
    reconcile_calls: list[dict] = []

    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0x" + "1" * 64)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(ex, "fetch_testnet_meta", lambda _c: meta)
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda _c, _a: flat_acct)
    monkeypatch.setattr(ex, "fetch_testnet_book_tops_and_depth", lambda _c, _cs, open_orders=None: (book_tops, depth))
    monkeypatch.setattr(ex, "two_sided_bbo", lambda _bt: bbo)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {"BTC": 5.0, "ETH": 5.0})
    monkeypatch.setattr(runner.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(runner.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_kw: _RecordingAdapter(api_url=ex.TESTNET_API_URL))
    monkeypatch.setattr(
        ex,
        "execute_rebalance_cycle",
        lambda *_a, **_kw: {
            "status": "kill_switch_triggered",
            "derisk_mode": "flatten",
            "violations": ["drawdown_limit"],
            "placed_count": 0,
            "target_weights": {"BTC": 0.25},
            "orders": [],
            "results": [],
        },
    )
    monkeypatch.setattr(
        ex,
        "reconcile_unhedged_leg_imbalance",
        lambda *_a, **kw: reconcile_calls.append(kw) or {"status": "unexpected"},
    )

    res = cli.invoke(
        runner.app,
        [
            "--targets",
            "BTC=0.25",
            "--execute-testnet",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--onchain-events-json",
            str(tmp_path / "missing_onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert reconcile_calls == []
    payload = json.loads(res.output)
    assert payload["leg_reconciliation"] is None


def test_runner_defaults_and_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    sig = inspect.signature(runner.main)
    assert sig.parameters["leg_chase_timeout_s"].default.default == 20.0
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
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=ctxs),
    ):
        res = cli.invoke(
            runner.app,
            [
                "--targets",
                target_str,
                "--allow-coins",
                "*",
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
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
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
