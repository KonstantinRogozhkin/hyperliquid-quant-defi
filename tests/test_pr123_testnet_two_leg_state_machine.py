"""Regression & security tests for PR #123: Testnet two-leg sequential state machine,
IOC fill verification + slippage collar, orphan watchdog, and Go-Live Gate Testnet hygiene.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_payback as pb
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler
from scripts.analytics import run_hl_testnet_executor as runner


def _spec(coin: str, sz_decimals: int = 3) -> ex.AssetSpec:
    return ex.AssetSpec(coin=coin, sz_decimals=sz_decimals, max_leverage=20)


class _StatefulSeqAdapter:
    """Stateful non-DryRun adapter simulating Hyperliquid Testnet ALO/IOC responses & fills."""

    def __init__(
        self,
        *,
        fill_ratio_by_coin: dict[str, float] | None = None,
        ioc_fill_ratio_by_coin: dict[str, float] | None = None,
        wrap_sdk_response: bool = True,
    ) -> None:
        self.fill_ratio_by_coin = dict(fill_ratio_by_coin or {})
        self.ioc_fill_ratio_by_coin = dict(ioc_fill_ratio_by_coin or {})
        self.wrap_sdk_response = wrap_sdk_response
        self.batches: list[list[ex.PlannedOrder]] = []
        self.alo_orders: list[ex.PlannedOrder] = []
        self.ioc_orders: list[ex.PlannedOrder] = []
        self.cancelled: list[dict[str, Any]] = []
        self.positions_sz: dict[str, float] = {}
        self.open_orders: list[dict[str, Any]] = []
        self._next_oid = 5000

    def _wrap(self, order: ex.PlannedOrder, statuses: list[dict[str, Any]]) -> dict[str, Any]:
        sdk_resp = {"status": "ok", "response": {"type": "order", "data": {"statuses": statuses}}}
        if self.wrap_sdk_response:
            return {"mode": "testnet_live", "order": order.to_dict(), "response": sdk_resp}
        return sdk_resp

    def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        if order.tif != "Alo":
            raise ValueError("place_alo_order requires Alo")
        self.alo_orders.append(order)
        fr = float(self.fill_ratio_by_coin.get(order.coin, 0.0))
        signed = order.sz if order.side == "buy" else -order.sz
        if fr > 0.0:
            self.positions_sz[order.coin] = self.positions_sz.get(order.coin, 0.0) + signed * fr
        rem = order.sz * max(0.0, 1.0 - fr)
        self._next_oid += 1
        if rem > 1e-9:
            self.open_orders.append(
                {
                    "coin": order.coin,
                    "oid": self._next_oid,
                    "side": "B" if order.side == "buy" else "A",
                    "sz": str(round(rem, 6)),
                    "reduceOnly": bool(order.reduce_only),
                }
            )
            return self._wrap(order, [{"resting": {"oid": self._next_oid}}])
        return self._wrap(order, [{"filled": {"totalSz": str(order.sz)}}])

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch")
        self.batches.append(list(orders))
        return [self.place_alo_order(o) for o in orders]

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.ioc_orders.append(order)
        fr = float(self.ioc_fill_ratio_by_coin.get(order.coin, 1.0))
        filled_sz = round(order.sz * max(0.0, min(1.0, fr)), 6)
        if filled_sz > 0.0:
            signed = filled_sz if order.side == "buy" else -filled_sz
            self.positions_sz[order.coin] = self.positions_sz.get(order.coin, 0.0) + signed
            return self._wrap(order, [{"filled": {"totalSz": str(filled_sz)}}])
        return self._wrap(order, [{"error": "Order could not immediately match"}])

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        oids = {o.get("oid") for o in open_orders}
        self.cancelled.extend(open_orders)
        self.open_orders = [o for o in self.open_orders if o.get("oid") not in oids]
        return [{"status": "ok", "fast": fast, "count": len(open_orders)}]

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        return {"status": "ok", "coin": coin, "leverage": leverage, "is_cross": is_cross}

    def snapshot(self, bbo: dict[str, tuple[float, float, int]], equity_usd: float = 1_000.0) -> ex.AccountSnapshot:
        pos_ntl = {
            c: sz * 0.5 * (bbo[c][0] + bbo[c][1])
            for c, sz in self.positions_sz.items()
            if abs(sz) > 1e-12 and c in bbo
        }
        return ex.AccountSnapshot(
            equity_usd=equity_usd,
            free_margin_usd=equity_usd * 0.8,
            positions_sz=dict(self.positions_sz),
            position_notional_usd=pos_ntl,
            open_orders=list(self.open_orders),
            observed_at_ms=1_700_000_000_000,
        )


def test_pr123_security_invariants_and_scheduler_watchdog_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Watchdog and sequential mode preserve Testnet hard-pin, opt-in gating, and shared lock."""
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)

    jobs = {j.name: j for j in scheduler.build_job_specs()}
    assert "testnet_executor" in jobs
    assert "testnet_orphan_watchdog" in jobs

    exec_job = jobs["testnet_executor"]
    wd_job = jobs["testnet_orphan_watchdog"]
    assert exec_job.ledger_lock_name == "testnet_executor"
    assert wd_job.ledger_lock_name == "testnet_executor"
    assert wd_job.readonly is False
    assert wd_job.bootstrap_eligible is False
    assert wd_job.is_enabled()[0] is False
    assert wd_job.minutes == (7, 22, 37, 52)

    exec_cmd = exec_job.build_command(tmp_path, tmp_path / "data", False)
    wd_cmd = wd_job.build_command(tmp_path, tmp_path / "data", False)
    assert "--two-leg-sequential" in exec_cmd
    assert "--watchdog-only" in wd_cmd
    assert "--telegram" not in wd_cmd


def test_pr123_two_leg_sequential_unfilled_first_leg_skips_second_leg() -> None:
    """When less-liquid ALO leg never fills, it is cancelled and liquid leg is NEVER placed."""
    meta = {"BTC": _spec("BTC", 4), "WIF": _spec("WIF", 0)}
    bbo = {"BTC": (99_990.0, 100_010.0, 1_700_000_000_000), "WIF": (1.999, 2.001, 1_700_000_000_000)}
    depth = {"BTC": (500_000.0, 500_000.0), "WIF": (15_000.0, 15_000.0)}
    adapter = _StatefulSeqAdapter(fill_ratio_by_coin={"WIF": 0.0, "BTC": 1.0})
    t_now = [0.0]

    limits = ex.RiskLimits(
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=10.0,
    )
    res = ex.execute_rebalance_cycle(
        adapter.snapshot(bbo, equity_usd=1_000.0),
        {"BTC": 0.25, "WIF": -0.25},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=[{"BTC": 0.25, "WIF": -0.25}],
        now_ms=1_700_000_000_000,
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        two_leg_poll_interval_s=5.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    assert res["status"] == "ok"
    assert [o.coin for o in adapter.alo_orders] == ["WIF"]
    assert len(adapter.cancelled) == 1
    assert adapter.cancelled[0]["coin"] == "WIF"
    assert adapter.positions_sz == {}
    assert res["two_leg_sequential"]["events"][0]["phase"] == "first_leg_unfilled_cancelled"


def test_pr123_two_leg_sequential_partial_fill_scales_second_leg_proportionally() -> None:
    """When less-liquid ALO leg fills 50%, remaining first-leg order cancels and liquid leg scales to 50%."""
    meta = {"BTC": _spec("BTC", 4), "WIF": _spec("WIF", 0)}
    bbo = {"BTC": (99_990.0, 100_010.0, 1_700_000_000_000), "WIF": (1.999, 2.001, 1_700_000_000_000)}
    depth = {"BTC": (500_000.0, 500_000.0), "WIF": (15_000.0, 15_000.0)}
    adapter = _StatefulSeqAdapter(fill_ratio_by_coin={"WIF": 0.5, "BTC": 1.0})
    t_now = [0.0]

    limits = ex.RiskLimits(
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=6.0,
    )
    res = ex.execute_rebalance_cycle(
        adapter.snapshot(bbo, equity_usd=1_000.0),
        {"BTC": 0.20, "WIF": -0.20},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=[{"BTC": 0.20, "WIF": -0.20}],
        now_ms=1_700_000_000_000,
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        two_leg_poll_interval_s=3.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    assert res["status"] == "ok"
    assert [o.coin for o in adapter.alo_orders] == ["WIF", "BTC"]
    # WIF planned $200, filled 50% ($100) -> BTC scaled to ~$100 (0.0010 BTC) instead of $200 (0.0020 BTC).
    btc_ord = adapter.alo_orders[1]
    assert btc_ord.coin == "BTC"
    assert 85.0 <= btc_ord.notional_usd <= 115.0
    assert res["two_leg_sequential"]["events"][0]["phase"] == "second_leg_submitted"
    assert res["two_leg_sequential"]["events"][0]["fill_ratio"] == pytest.approx(0.5, abs=0.05)


def test_pr123_reconcile_verifies_wrapped_ioc_partial_and_zero_fills_with_collar() -> None:
    """Adapter-wrapped IOC partial fills do NOT falsely claim hedged; slippage collar crosses BBO."""
    meta = {"BTC": _spec("BTC", 4), "ETH": _spec("ETH", 3)}
    bbo = {
        "BTC": (99_995.0, 100_005.0, 1_700_000_000_000),
        "ETH": (2_999.5, 3_000.5, 1_700_000_000_000),
    }
    # Verify _extract_ioc_filled_sz unwraps HyperliquidTestnetSDKAdapter nested response shape.
    wrapped_partial = {
        "mode": "testnet_live",
        "order": {"coin": "ETH", "sz": 0.2},
        "response": {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": "0.08"}}]}}},
    }
    sz, has_st = ex._extract_ioc_filled_sz(wrapped_partial)
    assert has_st is True
    assert sz == pytest.approx(0.08)

    # ETH chase IOC fills ONLY 40% ($200 of $500) -> imbalance drops from +$500 to +$300 (> $25) ->
    # must NOT return "chased_ioc"; must fall through to Step 2 reduce-only unwind on BTC!
    adapter = _StatefulSeqAdapter(ioc_fill_ratio_by_coin={"ETH": 0.4, "BTC": 1.0}, wrap_sdk_response=True)
    adapter.positions_sz = {"BTC": 0.005}  # +$500 long BTC, 0 ETH
    limits = ex.RiskLimits(
        max_entry_spread_bps=10.0,
        max_entry_oracle_dev_pct=0.25,
        ioc_chase_slippage_bps=5.0,
    )
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {"BTC": 0.05, "ETH": -0.05},
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=10_000.0),
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=limits,
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=25.0,
        initial_bbo=bbo,
    )
    assert res["status"] == "unwound_ioc"
    assert abs(res["imbalance_usd"]) <= 25.0
    # First IOC was ETH sell chase with 5 bps collar below bid (2999.5 -> <= 2999.5)
    eth_ioc = next(o for o in adapter.ioc_orders if o.coin == "ETH")
    assert eth_ioc.side == "sell"
    assert eth_ioc.limit_px < bbo["ETH"][0]
    # Second IOC unwound the remaining $300 BTC exposure reduce_only=True
    btc_ioc = next(o for o in adapter.ioc_orders if o.coin == "BTC")
    assert btc_ioc.reduce_only is True
    assert btc_ioc.side == "sell"


def test_pr123_reconcile_pair_scoped_cancels_and_initial_bbo_mid_shift() -> None:
    """Balanced pairs preserve resting ALO orders while imbalanced pair cancels; initial_bbo catches instant shift."""
    meta = {c: _spec(c, 3) for c in ("ETH", "SOL", "BTC", "AVAX")}
    bbo_init = {
        "ETH": (2_999.5, 3_000.5, 1_700_000_000_000),
        "SOL": (99.98, 100.02, 1_700_000_000_000),
        "BTC": (99_995.0, 100_005.0, 1_700_000_000_000),
        "AVAX": (24.99, 25.01, 1_700_000_000_000),
    }
    # SOL shifted +10 bps right after submission (before reconcile loop starts polling!).
    bbo_shifted = {**bbo_init, "SOL": (100.08, 100.12, 1_700_000_001_000)}

    adapter = _StatefulSeqAdapter(ioc_fill_ratio_by_coin={"SOL": 1.0})
    adapter.positions_sz = {"ETH": 0.1}  # +$300 ETH long, SOL short unfilled; BTC/AVAX balanced (0/0)
    adapter.open_orders = [
        {"coin": "SOL", "oid": 101, "side": "A", "sz": "3.0"},
        {"coin": "BTC", "oid": 201, "side": "B", "sz": "0.003"},
        {"coin": "AVAX", "oid": 202, "side": "A", "sz": "12.0"},
    ]
    t_now = [0.0]
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {"ETH": 0.30, "SOL": -0.30, "BTC": 0.30, "AVAX": -0.30},
        fetch_account_fn=lambda: adapter.snapshot(bbo_shifted, equity_usd=1_000.0),
        fetch_bbo_fn=lambda cs: {c: bbo_shifted[c] for c in cs if c in bbo_shifted},
        fetch_reference_px_fn=lambda: {"ETH": 3_000.0, "SOL": 100.10, "BTC": 100_000.0, "AVAX": 25.0},
        limits=ex.RiskLimits(max_entry_spread_bps=15.0, max_entry_oracle_dev_pct=0.25),
        leg_chase_timeout_s=20.0,
        leg_chase_mid_shift_bps=4.0,
        max_unhedged_leg_usd=25.0,
        poll_interval_s=2.0,
        initial_bbo=bbo_init,
        pair_groups=[{"ETH": 0.30, "SOL": -0.30}, {"BTC": 0.30, "AVAX": -0.30}],
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    # Exited on first poll due to initial_bbo mid shift (well before 20s timeout)
    assert t_now[0] <= 2.5
    assert res["status"] == "chased_ioc"
    # Only SOL was cancelled and chased; BTC and AVAX resting orders were preserved and NEVER chased!
    assert [o["coin"] for o in adapter.cancelled] == ["SOL"]
    assert [o.coin for o in adapter.ioc_orders] == ["SOL"]
    assert sorted(o["coin"] for o in adapter.open_orders) == ["AVAX", "BTC"]


def test_pr123_watchdog_only_never_opens_entries_and_unwinds_naked_position(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--watchdog-only is strictly reduce-only: flat exits cleanly, unhedged position unwinds with allow_entry_orders=False."""
    cli = CliRunner()
    now_ms = int(time.time() * 1000)
    meta = {"BTC": _spec("BTC", 4), "ETH": _spec("ETH", 3)}
    bbo = {"BTC": (50_000.0, 50_010.0, now_ms), "ETH": (3_000.0, 3_001.0, now_ms)}
    book_tops = {"BTC": (50_000.0, 50_010.0, now_ms), "ETH": (3_000.0, 3_001.0, now_ms)}
    depth = {"BTC": (200_000.0, 200_000.0), "ETH": (200_000.0, 200_000.0)}

    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0x" + "1" * 64)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(ex, "fetch_testnet_meta", lambda _c: meta)
    monkeypatch.setattr(ex, "fetch_testnet_book_tops_and_depth", lambda _c, _cs, open_orders=None: (book_tops, depth))
    monkeypatch.setattr(ex, "two_sided_bbo", lambda _bt: bbo)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {"BTC": 5.0, "ETH": 5.0})
    monkeypatch.setattr(runner.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(runner.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])

    # Case 1: Flat account with active targets -> watchdog_flat, ZERO orders placed!
    flat_acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=1_000.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=now_ms,
    )
    adp1 = _StatefulSeqAdapter()
    adp1.api_url = ex.TESTNET_API_URL  # leg unwinds go through the ledger adapter, which refuses anything unpinned
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda _c, _a: flat_acct)
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_kw: adp1)
    res1 = cli.invoke(
        runner.app,
        [
            "--targets",
            "BTC=0.20,ETH=-0.20",
            "--execute-testnet",
            "--watchdog-only",
            "--hwm-state",
            str(tmp_path / "hwm1.json"),
            "--onchain-events-json",
            str(tmp_path / "missing_onchain.json"),
        ],
    )
    assert res1.exit_code == 0, res1.output
    p1 = json.loads(res1.output)
    assert p1["status"] == "watchdog_flat"
    assert adp1.alo_orders == []
    assert adp1.ioc_orders == []

    # Case 2: Unhedged naked BTC position (+$300 on $1000 NAV = 30% > 2.5%) -> strictly reduce-only unwind!
    naked_acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"BTC": 0.006},
        position_notional_usd={"BTC": 300.0},
        open_orders=[],
        observed_at_ms=now_ms,
    )
    captured_rec: dict[str, Any] = {}
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda _c, _a: naked_acct)

    def _capture_rec(*_a: Any, **kw: Any) -> dict[str, Any]:
        captured_rec.update(kw)
        return {"status": "unwound_ioc", "imbalance_usd": 0.0, "actions": [{"action": "unwind_ioc"}]}

    with patch.object(ex, "reconcile_unhedged_leg_imbalance", side_effect=_capture_rec):
        res2 = cli.invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.20,ETH=-0.20",
                "--execute-testnet",
                "--watchdog-only",
                "--hwm-state",
                str(tmp_path / "hwm2.json"),
                "--audit-log",
                str(tmp_path / "hl_testnet_audit.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "missing_onchain.json"),
            ],
        )
    assert res2.exit_code == 0, res2.output
    assert captured_rec["allow_entry_orders"] is False
    assert captured_rec["enable_beta_hedge_fallback"] is False
    assert captured_rec["force_residual_unwind"] is True
    assert captured_rec["leg_chase_timeout_s"] == 0.0
    assert callable(captured_rec["fetch_book_depth_fn"])
    assert captured_rec["initial_bbo"] == bbo
    assert (tmp_path / "hl_testnet_watchdog.jsonl").is_file()

    # Case 3: Drawdown kill-switch breach in --watchdog-only flattens reduce-only and does NOT cancel fresh flatten orders!
    hwm3 = tmp_path / "hwm3.json"
    ex.save_high_water_mark(hwm3, 1_200.0, net_external_flow_usd=0.0, last_equity_usd=1_200.0)
    adp3 = _StatefulSeqAdapter()
    adp3.api_url = ex.TESTNET_API_URL
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_kw: adp3)
    rec_calls_3: list[dict[str, Any]] = []
    with patch.object(ex, "reconcile_unhedged_leg_imbalance", side_effect=lambda *_a, **kw: rec_calls_3.append(kw) or {}):
        res3 = cli.invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.20,ETH=-0.20",
                "--execute-testnet",
                "--watchdog-only",
                "--hwm-state",
                str(hwm3),
                "--audit-log",
                str(tmp_path / "hl_testnet_audit3.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "missing_onchain.json"),
            ],
        )
    assert res3.exit_code == 0, res3.output
    p3 = json.loads(res3.output)
    assert p3["status"] == "kill_switch_triggered"
    assert p3["derisk_mode"] == "flatten"
    assert all(o.reduce_only for o in adp3.alo_orders)
    assert rec_calls_3 == []


def test_pr123_go_live_gate_fails_on_testnet_drawdown_or_orphans_preserving_9_gates(tmp_path: Path) -> None:
    """Go-Live Gate keeps total_count == 9 while failing Gate #5 on Testnet DD >= 5% or active orphans."""
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    t0_ms = 1_794_000_000_000
    now = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    pd.DataFrame(
        [
            {"tick_ms": t0_ms, "net_equity_usd": 250_000.0, "rebalance_cost_usd": 0.0},
            {"tick_ms": t0_ms + 15 * 86_400_000, "net_equity_usd": 251_250.0, "rebalance_cost_usd": 12.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "tick_ms": t0_ms + (i + 12) * 86_400_000,  # within 14 days of ``now``
                "observed_at_utc": "2026-11-28 12:00 UTC",
                "action": "CLOSE",
                "base_symbol": f"COIN{i}",
                "spot_pair": "@107",
                "notional_usd": 10_000.0,
                "cost_usd": 6.0,
                "round_trip_cost_usd": 12.0,
                "hours_held": 36.0,
                "final_net_pnl_usd": 15.0,
                "paid_back": True,
                "reason": "funding_decay",
            }
            for i in range(6)
        ]
    ).to_parquet(sp_dir / "trades.parquet", index=False)

    base_ov: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 251_250.0,
            "cum_mgmt_fees_usd": 50.0,
            "cum_rebalance_costs_usd": 12.0,
            "weights": {"hlp_savings_reserve": 0.35, "spot_perp_paper": 0.45},
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_600.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 14.6,
            "closed_positions_count": 6,
            "payback_achieved_count": 6,
            "positions": {},
        },
        "attribution": {"equity_usd": 937.56, "real_alo_fill_rate_pct": 92.0, "total_fills": 50, "per_coin": []},
        "worker_status": {"jobs": [{"name": "spot_perp_paper", "state": "ok"}]},
        "testnet_audit": [{"mode": "testnet_live", "is_agent_wallet": True}],
        "circuit_breaker": {"tripped": False, "severity": "ok"},
        "reconciliation": {"ok": True, "total_pos_drift_usd": 0.0},
        "reconciliation_bridge": {
            "window_applied": True, "total_tracking_diff_bps": 5,
            "data_completeness": {"has_paper_comparison": True, "comparable_sources": True, "has_window_fills": True},
        },
    }

    # Testnet DD 6.24% -> Gate #5 fails, total_count stays 9!
    ov_dd = {**base_ov, "testnet_risk": {"drawdown_from_peak_pct": 6.24, "capital_loss_pct": 6.24, "unmanaged_orphan_positions": 0}}
    g_dd = pb.build_payback_payload(tmp_path, overview=ov_dd, now_utc=now)["go_live_gate"]
    assert g_dd["total_count"] == 9
    assert g_dd["ready_for_mainnet"] is False
    c5_dd = next(c for c in g_dd["criteria"] if c["id"] == "testnet_alo_quality")
    assert c5_dd["passed"] is False
    assert "DD 6.2%" in c5_dd["actual_en"]

    # Active unmanaged orphan -> Gate #5 fails!
    ov_orph = {**base_ov, "testnet_risk": {"drawdown_from_peak_pct": 1.2, "capital_loss_pct": 1.2, "unmanaged_orphan_positions": 2}}
    g_orph = pb.build_payback_payload(tmp_path, overview=ov_orph, now_utc=now)["go_live_gate"]
    c5_orph = next(c for c in g_orph["criteria"] if c["id"] == "testnet_alo_quality")
    assert c5_orph["passed"] is False
    assert "2 orphan(s)" in c5_orph["actual_en"]

    # Clean Testnet risk (<5% DD, 0 orphans) -> all 9 gates pass!
    ov_ok = {**base_ov, "testnet_risk": {"drawdown_from_peak_pct": 1.2, "capital_loss_pct": 1.2, "unmanaged_orphan_positions": 0}}
    g_ok = pb.build_payback_payload(tmp_path, overview=ov_ok, now_utc=now)["go_live_gate"]
    assert g_ok["total_count"] == 9
    assert g_ok["passed_count"] == 9
    assert g_ok["ready_for_mainnet"] is True


def test_pr123_codex_p2_rejected_zero_fill_ioc_unwind_falls_back_to_passive_alo() -> None:
    """When reduce-only IOC unwind returns an exchange no-match error in watchdog mode, fallback ALO rests."""
    meta = {"BTC": _spec("BTC", 4), "ETH": _spec("ETH", 3)}
    bbo = {
        "BTC": (99_995.0, 100_005.0, 1_700_000_000_000),
        "ETH": (2_999.5, 3_000.5, 1_700_000_000_000),
    }
    # IOC fill ratio 0.0 -> returns {"statuses": [{"error": "Order could not immediately match"}]}
    adapter = _StatefulSeqAdapter(ioc_fill_ratio_by_coin={"BTC": 0.0}, wrap_sdk_response=True)
    adapter.positions_sz = {"BTC": 0.005}  # +$500 naked long BTC
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {},
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(max_entry_spread_bps=10.0, max_exit_oracle_collar_pct=3.0),
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=25.0,
        allow_entry_orders=False,
        enable_beta_hedge_fallback=False,
        force_residual_unwind=True,
    )
    assert res["status"] == "unwound_alo"
    assert len(adapter.ioc_orders) == 1
    assert adapter.ioc_orders[0].reduce_only is True
    assert len(adapter.alo_orders) == 1
    assert adapter.alo_orders[0].coin == "BTC"
    assert adapter.alo_orders[0].side == "sell"
    assert adapter.alo_orders[0].reduce_only is True
    assert any(a["action"] == "unwind_alo_after_unfilled_ioc" for a in res["actions"])


def test_pr123_codex_p1_sign_reversal_close_fill_not_counted_as_entry_fill() -> None:
    """Sign-reversing reduce-only close fills must NOT count as first-leg entry fills."""
    meta = {"BTC": _spec("BTC", 4), "WIF": _spec("WIF", 0)}
    now_ms = 1_700_000_000_000
    bbo = {"BTC": (99_990.0, 100_010.0, now_ms), "WIF": (1.999, 2.001, now_ms)}
    depth = {"BTC": (500_000.0, 500_000.0), "WIF": (15_000.0, 15_000.0)}

    class _ReversalAdapter(_StatefulSeqAdapter):
        def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            # Reduce-only closes fill 100% immediately; new entry orders rest unfilled (0% fill)!
            self.alo_orders.append(order)
            if order.reduce_only:
                signed = order.sz if order.side == "buy" else -order.sz
                self.positions_sz[order.coin] = self.positions_sz.get(order.coin, 0.0) + signed
                return self._wrap(order, [{"filled": {"totalSz": str(order.sz)}}])
            self._next_oid += 1
            self.open_orders.append(
                {
                    "coin": order.coin,
                    "oid": self._next_oid,
                    "side": "B" if order.side == "buy" else "A",
                    "sz": str(order.sz),
                    "reduceOnly": False,
                }
            )
            return self._wrap(order, [{"resting": {"oid": self._next_oid}}])

    adapter = _ReversalAdapter()
    # Start LONG WIF (+100 = +$200) and SHORT BTC (-0.002 = -$200); reverse to SHORT WIF / LONG BTC!
    adapter.positions_sz = {"WIF": 100.0, "BTC": -0.002}
    t_now = [0.0]
    limits = ex.RiskLimits(
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=6.0,
    )
    res = ex.execute_rebalance_cycle(
        adapter.snapshot(bbo, equity_usd=1_000.0),
        {"WIF": -0.20, "BTC": 0.20},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=[{"WIF": -0.20, "BTC": 0.20}],
        now_ms=now_ms,
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        two_leg_poll_interval_s=3.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    assert res["status"] == "ok"
    # Reduce-only closes ran on WIF and BTC, then ONLY WIF entry was attempted (unfilled -> cancelled),
    # and BTC entry was NEVER submitted!
    non_ro_entries = [o for o in adapter.alo_orders if not o.reduce_only]
    assert [o.coin for o in non_ro_entries] == ["WIF"]
    assert res["two_leg_sequential"]["events"][0]["phase"] == "first_leg_unfilled_cancelled"
    assert res["two_leg_sequential"]["events"][0]["fill_ratio"] == 0.0


def test_pr123_codex_p1_sequential_units_revalidate_quote_freshness_and_refresh_bbo() -> None:
    """Later sequential units MUST abort when quotes exceed max_stale_feed_sec, and re-price when refreshed."""
    coins = ("A1", "B1", "A2", "B2", "A3", "B3", "A4", "B4")
    meta = {c: _spec(c, 2) for c in coins}
    now_ms = 1_700_000_000_000
    bbo = {c: (99.99, 100.01, now_ms) for c in coins}
    depth = {c: (10_000.0 if c.startswith("A") else 500_000.0, 10_000.0 if c.startswith("A") else 500_000.0) for c in coins}
    pairs = [
        {"A1": 0.10, "B1": -0.10},
        {"A2": 0.10, "B2": -0.10},
        {"A3": 0.10, "B3": -0.10},
        {"A4": 0.10, "B4": -0.10},
    ]
    targets = {c: w for pw in pairs for c, w in pw.items()}
    limits = ex.RiskLimits(
        max_stale_feed_sec=30.0,
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=12.0,
    )

    # Case A: No BBO refresh -> unit 4 at t=36s (> 30s max_stale_feed_sec) MUST be skipped!
    adapter_stale = _StatefulSeqAdapter(fill_ratio_by_coin={c: 0.0 for c in coins})
    t_stale = [0.0]
    res_stale = ex.execute_rebalance_cycle(
        adapter_stale.snapshot(bbo, equity_usd=1_000.0),
        targets,
        meta,
        bbo,
        adapter_stale,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=pairs,
        now_ms=now_ms,
        fetch_account_fn=lambda: adapter_stale.snapshot(bbo, equity_usd=1_000.0),
        two_leg_poll_interval_s=6.0,
        sleep_fn=lambda dt: t_stale.__setitem__(0, t_stale[0] + dt),
        monotonic_fn=lambda: t_stale[0],
    )
    events_stale = res_stale["two_leg_sequential"]["events"]
    assert len(events_stale) == 4
    assert events_stale[3]["phase"] == "skipped_stale_or_dislocated_market"
    assert any("stale_feed" in r for r in events_stale[3]["reasons"])
    assert "A4" not in [o.coin for o in adapter_stale.alo_orders]

    # Case B: Fresh BBO refresh updates price + timestamp at t=36s -> unit 4 executes at refreshed BBO!
    adapter_fresh = _StatefulSeqAdapter(fill_ratio_by_coin={c: 0.0 for c in coins})
    t_fresh = [0.0]

    def _fresh_bbo(cs: list[str]) -> dict[str, tuple[float, float, int]]:
        ts_cur = now_ms + int(t_fresh[0] * 1000)
        return {c: (101.00, 101.02, ts_cur) for c in cs}

    res_fresh = ex.execute_rebalance_cycle(
        adapter_fresh.snapshot(bbo, equity_usd=1_000.0),
        targets,
        meta,
        bbo,
        adapter_fresh,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=pairs,
        now_ms=now_ms,
        fetch_account_fn=lambda: adapter_fresh.snapshot(bbo, equity_usd=1_000.0),
        fetch_bbo_fn=_fresh_bbo,
        fetch_book_depth_fn=lambda cs: {c: depth[c] for c in cs if c in depth},
        two_leg_poll_interval_s=6.0,
        sleep_fn=lambda dt: t_fresh.__setitem__(0, t_fresh[0] + dt),
        monotonic_fn=lambda: t_fresh[0],
    )
    events_fresh = res_fresh["two_leg_sequential"]["events"]
    assert all(ev["phase"] == "first_leg_unfilled_cancelled" for ev in events_fresh)
    a4_order = next(o for o in adapter_fresh.alo_orders if o.coin == "A4")
    assert a4_order.limit_px == pytest.approx(101.00)


def test_pr123_codex_r2_unconfirmed_first_leg_cancel_skips_partial_second_leg_and_reconcile_retries() -> None:
    """When partial first-leg cancel fails/remains unconfirmed, second leg is skipped and reconcile retries cancel."""
    meta = {"BTC": _spec("BTC", 4), "WIF": _spec("WIF", 0)}
    now_ms = 1_700_000_000_000
    bbo = {"BTC": (99_990.0, 100_010.0, now_ms), "WIF": (1.999, 2.001, now_ms)}
    depth = {"BTC": (500_000.0, 500_000.0), "WIF": (15_000.0, 15_000.0)}

    class _StickyCancelAdapter(_StatefulSeqAdapter):
        def __init__(self) -> None:
            super().__init__(fill_ratio_by_coin={"WIF": 0.5, "BTC": 1.0})
            self.cancel_attempts = 0

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            self.cancel_attempts += 1
            self.cancelled.extend(open_orders)
            # First cancel fails to clear open_orders (unconfirmed!); second attempt (in reconcile) succeeds.
            if self.cancel_attempts >= 2:
                oids = {o.get("oid") for o in open_orders}
                self.open_orders = [o for o in self.open_orders if o.get("oid") not in oids]
            return [{"status": "ok", "fast": fast}]

    adapter = _StickyCancelAdapter()
    t_now = [0.0]
    limits = ex.RiskLimits(
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=4.0,
    )
    res = ex.execute_rebalance_cycle(
        adapter.snapshot(bbo, equity_usd=1_000.0),
        {"BTC": 0.20, "WIF": -0.20},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=[{"BTC": 0.20, "WIF": -0.20}],
        now_ms=now_ms,
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        two_leg_poll_interval_s=2.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    # BTC second leg MUST NOT be submitted while WIF remainder is still resting uncancelled!
    assert [o.coin for o in adapter.alo_orders] == ["WIF"]
    ev = res["two_leg_sequential"]["events"][0]
    assert ev["phase"] == "first_leg_cancel_unconfirmed_skip_second"
    assert ev["first_leg_cancel_unconfirmed"] is True

    # Reconcile retries cancelling unconfirmed WIF order even if imbalance is later 0!
    adapter.positions_sz = {}
    rec = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {"BTC": 0.20, "WIF": -0.20},
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        limits=limits,
        leg_chase_timeout_s=0.0,
        cancel_unconfirmed_coins={"WIF"},
    )
    assert rec["status"] == "hedged"
    assert any(a["action"] == "retry_cancel_unconfirmed_first_leg" for a in rec["actions"])
    assert adapter.open_orders == []


def test_pr123_codex_r2_subsequent_unit_rechecks_account_risk_and_circuit_breaker(tmp_path: Path) -> None:
    """Subsequent sequential entry units abort if free margin breaches kill-switch or circuit breaker trips."""
    coins = ("A1", "B1", "A2", "B2")
    meta = {c: _spec(c, 2) for c in coins}
    now_ms = 1_700_000_000_000
    bbo = {c: (99.99, 100.01, now_ms) for c in coins}
    depth = {c: (10_000.0 if c.startswith("A") else 500_000.0, 10_000.0 if c.startswith("A") else 500_000.0) for c in coins}
    pairs = [{"A1": 0.15, "B1": -0.15}, {"A2": 0.15, "B2": -0.15}]
    targets = {c: w for pw in pairs for c, w in pw.items()}
    limits = ex.RiskLimits(
        max_stale_feed_sec=30.0,
        min_free_margin_pct=20.0,
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=4.0,
    )
    adapter = _StatefulSeqAdapter(fill_ratio_by_coin={c: 0.0 for c in coins})
    t_now = [0.0]

    def _acct_degrading() -> ex.AccountSnapshot:
        snap = adapter.snapshot(bbo, equity_usd=1_000.0)
        # Once unit 1 finishes polling (t >= 4s), free margin collapses to 0% (< 20% limit)!
        if t_now[0] >= 4.0:
            return ex.AccountSnapshot(
                equity_usd=1_000.0,
                free_margin_usd=0.0,
                positions_sz=snap.positions_sz,
                position_notional_usd=snap.position_notional_usd,
                open_orders=snap.open_orders,
                observed_at_ms=now_ms + int(t_now[0] * 1000),
            )
        return snap

    res = ex.execute_rebalance_cycle(
        adapter.snapshot(bbo, equity_usd=1_000.0),
        targets,
        meta,
        bbo,
        adapter,
        limits=limits,
        high_water_mark_usd=1_000.0,
        data_root=tmp_path,
        book_depth_usd=depth,
        pair_groups=pairs,
        now_ms=now_ms,
        fetch_account_fn=_acct_degrading,
        fetch_bbo_fn=lambda cs: {c: (99.99, 100.01, now_ms + int(t_now[0] * 1000)) for c in cs},
        fetch_book_depth_fn=lambda cs: {c: depth[c] for c in cs if c in depth},
        two_leg_poll_interval_s=2.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    evs = res["two_leg_sequential"]["events"]
    assert len(evs) == 2
    assert evs[0]["phase"] == "first_leg_unfilled_cancelled"
    assert evs[1]["phase"] == "skipped_account_risk_or_circuit_breaker"
    assert any("low_free_margin" in r for r in evs[1]["reasons"])
    assert "A2" not in [o.coin for o in adapter.alo_orders]


def test_pr123_codex_r2_repriced_orders_reslice_to_max_child_usd() -> None:
    """When refreshed BBO prices rise on a delayed full-fill second leg, orders re-slice <= max_child_usd."""
    meta = {"BTC": _spec("BTC", 4), "WIF": _spec("WIF", 0)}
    now_ms = 1_700_000_000_000
    bbo = {"BTC": (99_995.0, 100_005.0, now_ms), "WIF": (1.999, 2.001, now_ms)}
    depth = {"BTC": (500_000.0, 500_000.0), "WIF": (15_000.0, 15_000.0)}

    class _DelayedFillAdapter(_StatefulSeqAdapter):
        def __init__(self) -> None:
            super().__init__(fill_ratio_by_coin={"WIF": 0.0, "BTC": 1.0})
            self._polls = 0

        def snapshot(self, bbo_m: dict[str, tuple[float, float, int]], equity_usd: float = 1_000.0) -> ex.AccountSnapshot:
            self._polls += 1
            # Fill WIF 100% on the 2nd poll (after 2s wait) so delayed BTC second leg triggers refresh+reprice!
            if self._polls >= 2 and self.open_orders:
                self.positions_sz["WIF"] = -125.0
                self.open_orders = []
            return super().snapshot(bbo_m, equity_usd=equity_usd)

    adapter = _DelayedFillAdapter()
    t_now = [0.0]
    limits = ex.RiskLimits(
        max_child_usd=250.0,
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=1_000.0,
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=6.0,
    )

    def _higher_bbo(cs: list[str]) -> dict[str, tuple[float, float, int]]:
        ts_c = now_ms + int(t_now[0] * 1000)
        # BTC jumps +10% to $110,000 -> original 0.0025 BTC ($250) becomes $275 (> $250 max_child_usd!)
        return {
            c: (109_995.0, 110_005.0, ts_c) if c == "BTC" else (1.999, 2.001, ts_c)
            for c in cs
        }

    res = ex.execute_rebalance_cycle(
        ex.AccountSnapshot(1_000.0, 1_000.0, {}, [], now_ms),
        {"BTC": 0.25, "WIF": -0.25},
        meta,
        bbo,
        adapter,
        limits=limits,
        book_depth_usd=depth,
        pair_groups=[{"BTC": 0.25, "WIF": -0.25}],
        now_ms=now_ms,
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        fetch_bbo_fn=_higher_bbo,
        fetch_book_depth_fn=lambda cs: {c: depth[c] for c in cs if c in depth},
        two_leg_poll_interval_s=2.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    assert res["status"] == "ok"
    btc_orders = [o for o in adapter.alo_orders if o.coin == "BTC"]
    assert len(btc_orders) >= 2
    assert all(o.notional_usd <= 250.0 + 1e-6 for o in btc_orders)


def test_pr123_codex_r2_partial_watchdog_ioc_leaves_passive_alo_on_residual() -> None:
    """In watchdog mode, a 40% partial IOC unwind leaves a resting reduce-only ALO protecting the 60% residual."""
    meta = {"BTC": _spec("BTC", 4)}
    bbo = {"BTC": (99_995.0, 100_005.0, 1_700_000_000_000)}
    adapter = _StatefulSeqAdapter(ioc_fill_ratio_by_coin={"BTC": 0.4}, wrap_sdk_response=True)
    adapter.positions_sz = {"BTC": 0.005}  # +$500 naked long BTC -> 40% IOC fills $200, $300 remains!
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {},
        fetch_account_fn=lambda: adapter.snapshot(bbo, equity_usd=1_000.0),
        fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0},
        limits=ex.RiskLimits(max_entry_spread_bps=10.0, max_exit_oracle_collar_pct=3.0),
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=25.0,
        allow_entry_orders=False,
        enable_beta_hedge_fallback=False,
        force_residual_unwind=True,
    )
    assert res["status"] == "unwound_alo"
    assert len(adapter.ioc_orders) == 1
    assert len(adapter.alo_orders) == 1
    alo_res = adapter.alo_orders[0]
    assert alo_res.coin == "BTC"
    assert alo_res.side == "sell"
    assert alo_res.reduce_only is True
    assert 280.0 <= alo_res.notional_usd <= 320.0


def test_pr123_codex_r2_watchdog_entry_filtering_runs_before_exec10_rotation_guard() -> None:
    """In watchdog_reduce_only mode, stripping a replacement entry defers its paired rotation close (no naked ETH)."""
    meta = {c: _spec(c, 3) for c in ("SOL", "ETH", "BTC", "DOGE")}
    now_ms = 1_700_000_000_000
    bbo = {
        "SOL": (99.99, 100.01, now_ms),
        "ETH": (2_999.5, 3_000.5, now_ms),
        "BTC": (99_995.0, 100_005.0, now_ms),
        "DOGE": (0.1999, 0.2001, now_ms),
    }
    # Held: +$300 SOL long hedging -$300 ETH short, PLUS -$50 DOGE short that hit per-coin stop-loss (-$25 >= 1.5% of $1000).
    # Targets rotate SOL -> BTC (+0.30 BTC, -0.30 ETH).
    acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"SOL": 3.0, "ETH": -0.1, "DOGE": -250.0},
        position_notional_usd={"SOL": 300.0, "ETH": -300.0, "DOGE": -50.0},
        position_unrealized_pnl_usd={"SOL": 0.0, "ETH": 0.0, "DOGE": -25.0},
        open_orders=[],
        observed_at_ms=now_ms,
    )
    adapter = ex.DryRunAdapter()
    limits = ex.RiskLimits(
        max_single_coin_weight=0.35,
        max_coin_unrealized_loss_pct_equity=1.5,
        max_post_trade_net_delta_pct=3.0,
        max_entry_spread_bps=25.0,
        min_entry_top5_depth_usd=0.0,
        min_entry_depth_order_mult=0.0,
    )
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.30, "ETH": -0.30, "DOGE": -0.05},
        meta,
        bbo,
        adapter,
        limits=limits,
        now_ms=now_ms,
        watchdog_reduce_only=True,
    )
    assert res["status"] == "ok"
    assert "DOGE" in res["coin_stop_loss_triggered"]
    # Zero non-reduce-only orders (BTC buy stripped), DOGE stop-loss close MUST execute,
    # and SOL rotation close MUST be deferred/trimmed so ETH is NOT stranded -$300 naked!
    assert all(o["reduce_only"] is True for o in adapter.placed)
    placed_by_coin = {o["coin"]: o["notional_usd"] for o in adapter.placed}
    assert "BTC" not in placed_by_coin
    assert "DOGE" in placed_by_coin
    assert placed_by_coin.get("SOL", 0.0) < 100.0
