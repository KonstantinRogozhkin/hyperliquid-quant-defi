"""Regression tests for P0 #1: Live Testnet Executor & Attribution Hardening."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex


def _load_run_executor_module():
    path = Path(__file__).resolve().parents[1] / "scripts/analytics/run_hl_testnet_executor.py"
    spec = importlib.util.spec_from_file_location("run_hl_testnet_executor", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _meta() -> dict[str, ex.AssetSpec]:
    return {
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40),
        "ETH": ex.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25),
        "SOL": ex.AssetSpec(coin="SOL", sz_decimals=2, max_leverage=20),
        "HYPE": ex.AssetSpec(coin="HYPE", sz_decimals=2, max_leverage=10),
        "WLFI": ex.AssetSpec(coin="WLFI", sz_decimals=0, max_leverage=5),
    }


def test_risk_limits_defaults_backward_compatible_and_blocked_coins() -> None:
    limits = ex.RiskLimits()
    assert limits.max_entry_oracle_dev_pct == 1.0
    assert limits.max_entry_spread_bps == ex.DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS == 15.0
    assert limits.min_entry_top5_depth_usd == ex.DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD == 5_000.0
    assert limits.blocked_coins == ()


def test_blocked_coins_blocks_new_entry_but_allows_reduce_only_unwind() -> None:
    meta = _meta()
    bbo = {
        "BTC": (100_000.0, 100_010.0, 1000),
        "ETH": (3_000.0, 3_001.0, 1000),
        "WLFI": (1.000, 1.001, 1000),
    }
    # 1) filter_unquoted_targets drops blocked_coins without tripping outage kill switch
    filtered, missing = ex.filter_unquoted_targets(
        {"BTC": 0.2, "ETH": -0.2, "WLFI": 0.1},
        bbo,
        blocked_coins=("WLFI",),
    )
    assert "WLFI" not in filtered
    assert filtered == {"BTC": 0.2, "ETH": -0.2}
    assert missing == []

    # 2) plan_rebalance_orders never opens WLFI, but unwinds an existing WLFI orphan position
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"WLFI": 100.0},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"WLFI": 100.0},
    )
    limits = ex.RiskLimits(blocked_coins=("WLFI",))
    orders = ex.plan_rebalance_orders(
        acct,
        {"BTC": 0.2, "ETH": -0.2, "WLFI": 0.15},
        meta,
        bbo,
        limits,
        now_ms=1_700_000_000_000,
    )
    wlfi_orders = [o for o in orders if o.coin == "WLFI"]
    assert len(wlfi_orders) == 1
    assert wlfi_orders[0].reduce_only is True
    assert wlfi_orders[0].side == "sell"
    assert wlfi_orders[0].sz == 100.0


def test_cli_defaults_strict_allowlist_and_tight_gates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _load_run_executor_module()
    captured: dict[str, Any] = {}

    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "positions": {
                    "BTC": {"hl_weight": 0.25},
                    "ETH": {"hl_weight": -0.25},
                    "WLFI": {"hl_weight": 0.20},
                    "TRUMP": {"hl_weight": -0.20},
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_MAX_ORACLE_DEV_PCT", raising=False)
    monkeypatch.delenv("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)

    monkeypatch.setattr(mod.ex, "fetch_testnet_meta", lambda client: _meta())
    monkeypatch.setattr(
        mod.ex,
        "fetch_testnet_book_tops_and_depth",
        lambda client, coins, open_orders=None: (
            {c: (100.0, 100.05, 1_700_000_000_000) for c in coins},
            {c: (50_000.0, 50_000.0) for c in coins},
        ),
    )
    monkeypatch.setattr(mod.ex, "fetch_testnet_funding_apr", lambda client: {})
    monkeypatch.setattr(mod.risk, "fetch_testnet_asset_ctxs", lambda client: {})

    def _fake_exec(account, valid_targets, meta, bbo, adapter, *, limits, **kwargs):
        captured["valid_targets"] = dict(valid_targets)
        captured["limits"] = limits
        return {"mode": "testnet_dry_run", "status": "ok", "placed_count": 0, "orders": []}

    monkeypatch.setattr(mod.ex, "execute_rebalance_cycle", _fake_exec)

    runner = CliRunner()
    res1 = runner.invoke(
        mod.app,
        [
            "--state-json",
            str(state_file),
            "--signal-source",
            "metamodel",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert set(captured["valid_targets"].keys()) == {"BTC", "ETH"}
    assert captured["limits"].max_entry_oracle_dev_pct == pytest.approx(0.15)
    assert captured["limits"].max_entry_spread_bps == pytest.approx(10.0)

    # Explicit "*" opts out of default allowlist
    res2 = runner.invoke(
        mod.app,
        [
            "--state-json",
            str(state_file),
            "--signal-source",
            "metamodel",
            "--allow-coins",
            "*",
            "--blocked-coins",
            "NONE",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "WLFI" in captured["valid_targets"]


def test_place_bulk_alo_remains_pure_and_leg_reconcile_chases_ioc() -> None:
    adapter = ex.DryRunAdapter()
    # Verify SDK adapter still rejects IOC in place_bulk_alo_orders (pure ALO contract)
    ioc_order = ex.PlannedOrder(coin="ETH", side="sell", limit_px=3000.0, sz=0.1, notional_usd=300.0, tif="Ioc")
    with pytest.raises(ValueError, match="pure ALO"):
        ex.HyperliquidTestnetSDKAdapter.place_bulk_alo_orders(adapter, [ioc_order])  # type: ignore[arg-type]

    # Paired trade: BTC long filled ($500), ETH short resting unfilled -> chase ETH with separate IOC
    t_now = [0.0]

    def _mono() -> float:
        return t_now[0]

    def _sleep(dt: float) -> None:
        t_now[0] += dt

    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"BTC": 0.005},
        open_orders=[{"coin": "ETH", "oid": 999, "side": "A", "sz": "0.1666"}],
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"BTC": 500.0},
    )
    bbo = {
        "BTC": (99_995.0, 100_005.0, 1000),  # 1 bps spread
        "ETH": (2_999.5, 3_000.5, 1000),  # 3.3 bps spread
    }
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        _meta(),
        {"BTC": 0.05, "ETH": -0.05},
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=acct.equity_usd,
            free_margin_usd=acct.free_margin_usd,
            positions_sz=dict(acct.positions_sz),
            open_orders=[] if adapter.cancelled else list(acct.open_orders),
            observed_at_ms=acct.observed_at_ms,
            position_notional_usd=dict(acct.position_notional_usd),
        ),
        fetch_bbo_fn=lambda cs: bbo,
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.15),
        leg_chase_timeout_s=30.0,
        max_unhedged_leg_usd=25.0,
        poll_interval_s=10.0,
        sleep_fn=_sleep,
        monotonic_fn=_mono,
    )
    assert res["status"] == "chased_ioc"
    assert len(adapter.cancelled) == 1
    assert any(o.get("tif") == "Ioc" and o.get("coin") == "ETH" and o.get("side") == "sell" for o in adapter.placed)


def test_leg_reconcile_unwinds_filled_leg_when_opposing_spread_wide() -> None:
    adapter = ex.DryRunAdapter()
    t_now = [0.0]
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"BTC": 0.005},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
        position_notional_usd={"BTC": 500.0},
    )
    # ETH spread is 50 bps (> 10 bps gate) -> cannot chase ETH; must unwind BTC reduce_only via IOC (BTC spread is 1 bps)
    bbo = {
        "BTC": (99_995.0, 100_005.0, 1000),
        "ETH": (2_990.0, 3_005.0, 1000),
    }
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        _meta(),
        {"BTC": 0.05, "ETH": -0.05},
        fetch_account_fn=lambda: ex.AccountSnapshot(
            equity_usd=acct.equity_usd,
            free_margin_usd=acct.free_margin_usd,
            positions_sz=dict(acct.positions_sz),
            open_orders=[] if adapter.cancelled else list(acct.open_orders),
            observed_at_ms=acct.observed_at_ms,
            position_notional_usd=dict(acct.position_notional_usd),
        ),
        fetch_bbo_fn=lambda cs: bbo,
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(max_entry_spread_bps=10.0, max_entry_oracle_dev_pct=0.15),
        leg_chase_timeout_s=30.0,
        max_unhedged_leg_usd=25.0,
        sleep_fn=lambda dt: t_now.__setitem__(0, t_now[0] + dt),
        monotonic_fn=lambda: t_now[0],
    )
    assert res["status"] == "unwound_ioc"
    assert any(
        o.get("coin") == "BTC" and o.get("side") == "sell" and o.get("reduce_only") is True and o.get("tif") == "Ioc"
        for o in adapter.placed
    )


def test_fetch_markout_series_retries_429_and_covers_all_perp_coins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda *_a: None)
    end_ms = 1_795_708_000_000
    fill_t = end_ms - 180_000
    fills = [
        {"coin": "BTC", "px": "100000", "sz": "0.01", "side": "B", "time": fill_t, "tid": 1, "oid": 1, "fee": "0.1"},
        {"coin": "ETH", "px": "3000", "sz": "0.1", "side": "A", "time": fill_t, "tid": 2, "oid": 2, "fee": "0.1"},
        {"coin": "SOL", "px": "150", "sz": "1.0", "side": "B", "time": fill_t, "tid": 3, "oid": 3, "fee": "0.1"},
    ]
    attempts: dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        coin = body["req"]["coin"]
        attempts[coin] = attempts.get(coin, 0) + 1
        # Simulate transient 429 on first SOL request
        if coin == "SOL" and attempts[coin] == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        px_map = {"BTC": 100_100.0, "ETH": 2_997.0, "SOL": 150.3}
        base_px = px_map[coin]
        candles = [
            {"T": fill_t - 60_000, "c": str(base_px * 0.999)},
            {"T": fill_t, "c": str(base_px * 0.9995)},
            {"T": fill_t + 60_000, "c": str(base_px)},
        ]
        return httpx.Response(200, json=candles)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        series = pta.fetch_markout_series(client, fills, now_ms=end_ms, include_btc_benchmark=True)

    assert set(series.keys()) == {"BTC", "ETH", "SOL"}
    assert attempts["SOL"] == 2

    # Compute attribution when all 3 coins are flat (closed positions) -> all 3 still get markout coverage
    snap = {
        "account_address": "0xTEST",
        "observed_at_ms": end_ms,
        "fills": fills,
        "funding": [],
        "clearinghouse": {"marginSummary": {"accountValue": "1000.0"}, "assetPositions": []},
        "spot": {"balances": []},
        "open_orders": [],
        "all_mids": {"BTC": 100_100.0, "ETH": 2_997.0, "SOL": 150.3},
        "markout_series": series,
    }
    attr = pta.compute_post_trade_attribution(snap)
    assert attr.markout_fills_used == 3
    for row in attr.per_coin:
        assert row.markout_fills_used == 1
        assert row.vw_markout_bps is not None
        assert row.vw_deconfounded_markout_bps is not None
        assert row.adl_rank_score is None  # flat position -> None


def test_adl_rank_score_zero_for_underwater_open_position() -> None:
    snap = {
        "account_address": "0xADL0",
        "observed_at_ms": 1_795_708_000_000,
        "fills": [],
        "funding": [],
        "clearinghouse": {
            "marginSummary": {"accountValue": "1000.0"},
            "assetPositions": [
                {
                    "position": {
                        "coin": "ETH",
                        "szi": "0.5",
                        "entryPx": "3000.0",
                        "positionValue": "1450.0",
                        "unrealizedPnl": "-50.0",
                        "liquidationPx": "1000.0",
                        "leverage": {"type": "cross", "value": 3},
                    }
                }
            ],
        },
        "spot": {"balances": []},
        "open_orders": [],
        "all_mids": {"ETH": 2900.0},
    }
    attr = pta.compute_post_trade_attribution(snap)
    eth = next(c for c in attr.per_coin if c.coin == "ETH")
    assert eth.adl_rank_score == 0.0
    assert attr.adl_warnings == []
