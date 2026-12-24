"""Cutover tests for wiring Architecture v2.1 ExecutionCore, OrderLedger, and InstrumentRegistry
into ``scripts/analytics/run_hl_testnet_executor.py`` (ADR-001).
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.execution_core import make_hl_status_envelope
from hl_quant.order_ledger import OrderEventType, OrderLedger, OrderState, default_order_ledger_path, generate_cloid
from scripts.analytics import run_hl_testnet_executor as runner

NOW_MS = 1_796_000_000_000


def _sample_meta() -> dict[str, ex.AssetSpec]:
    return {
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40, only_isolated=False),
        "ETH": ex.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25, only_isolated=False),
        "WLFI": ex.AssetSpec(coin="WLFI", sz_decimals=1, max_leverage=5, only_isolated=False),
        "THIN": ex.AssetSpec(coin="THIN", sz_decimals=1, max_leverage=5, only_isolated=False),
    }


def _sample_bbo(now_ms: int = NOW_MS) -> dict[str, tuple[float, float, int]]:
    return {
        "BTC": (99_990.0, 100_010.0, now_ms),
        "ETH": (2_999.5, 3_000.5, now_ms),
        "WLFI": (0.2000, 0.2002, now_ms),
        "THIN": (10.00, 10.005, now_ms),
    }


def _sample_depth() -> dict[str, tuple[float, float]]:
    return {
        "BTC": (500_000.0, 500_000.0),
        "ETH": (400_000.0, 400_000.0),
        "WLFI": (50_000.0, 50_000.0),
        "THIN": (50_000.0, 50_000.0),
    }


def _sample_ctxs() -> dict[str, risk.AssetCtx]:
    return {
        "BTC": risk.AssetCtx(
            mark_px=100_000.0,
            oracle_px=100_000.0,
            funding_apr_pct=5.0,
            premium_bps=1.0,
            day_ntl_vlm_usd=900_000_000.0,
            open_interest_usd=500_000_000.0,
        ),
        "ETH": risk.AssetCtx(
            mark_px=3_000.0,
            oracle_px=3_000.0,
            funding_apr_pct=5.0,
            premium_bps=1.0,
            day_ntl_vlm_usd=600_000_000.0,
            open_interest_usd=300_000_000.0,
        ),
        "WLFI": risk.AssetCtx(
            mark_px=0.2001,
            oracle_px=0.2001,
            funding_apr_pct=5.0,
            premium_bps=1.0,
            day_ntl_vlm_usd=800_000.0,
            open_interest_usd=1_500_000.0,
        ),
        "THIN": risk.AssetCtx(
            mark_px=10.0025,
            oracle_px=10.0025,
            funding_apr_pct=5.0,
            premium_bps=1.0,
            day_ntl_vlm_usd=2_000_000.0,
            open_interest_usd=1_000_000.0,
        ),
    }


def _sample_account(
    *,
    equity_usd: float = 10_000.0,
    free_margin_usd: float = 9_500.0,
    positions_sz: dict[str, float] | None = None,
    position_notional_usd: dict[str, float] | None = None,
    open_orders: list[dict[str, Any]] | None = None,
    now_ms: int = NOW_MS,
) -> ex.AccountSnapshot:
    return ex.AccountSnapshot(
        equity_usd=equity_usd,
        free_margin_usd=free_margin_usd,
        positions_sz=dict(positions_sz or {}),
        position_notional_usd=dict(position_notional_usd or {}),
        open_orders=list(open_orders or []),
        observed_at_ms=now_ms,
        perps_equity_usd=equity_usd,
        is_unified=True,
    )


class _FakeTestnetSDKAdapter:
    """In-memory mock matching ``HyperliquidTestnetSDKAdapter`` contract (hard-pinned to Testnet)."""

    def __init__(
        self,
        private_key: str = "0x" + "1" * 64,
        account_address: str = "0x" + "2" * 40,
        *,
        api_url: str = ex.TESTNET_API_URL,
        is_agent_wallet: bool = True,
    ) -> None:
        self.private_key = private_key
        self.account_address = account_address
        self.api_url = api_url
        self.is_agent_wallet = is_agent_wallet
        self._exchange = type("_FakeExch", (), {"base_url": api_url})()
        self.placed_alo: list[ex.PlannedOrder] = []
        self.placed_ioc: list[ex.PlannedOrder] = []
        self.modified: list[tuple[int, ex.PlannedOrder]] = []
        self.cancelled: list[dict[str, Any]] = []
        self.leverage_calls: list[tuple[str, int, bool]] = []
        self._next_oid = 7_000

    def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        if str(order.tif) != "Alo":
            raise ValueError("place_alo_order requires Alo")
        self.placed_alo.append(order)
        self._next_oid += 1
        return make_hl_status_envelope("testnet_live", order, {"resting": {"oid": self._next_oid}})

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch")
        return [self.place_alo_order(o) for o in orders]

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, ex.PlannedOrder]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for old_oid, order in modifications:
            self.modified.append((old_oid, order))
            self._next_oid += 1
            env = make_hl_status_envelope("testnet_live", order, {"resting": {"oid": self._next_oid}})
            env["prev_oid"] = old_oid
            out.append(env)
        return out

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.placed_ioc.append(order)
        self._next_oid += 1
        return make_hl_status_envelope(
            "testnet_live",
            replace(order, tif="Ioc"),
            {"filled": {"totalSz": str(order.sz), "avgPx": str(order.limit_px), "oid": self._next_oid}},
        )

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancelled.extend(open_orders)
        reqs = [{"coin": o.get("coin"), "oid": o.get("oid")} for o in open_orders]
        return [
            {
                "mode": "testnet_live",
                "fast": bool(fast),
                "bulk_count": len(reqs),
                "requests": reqs,
                "response": {"status": "ok", "response": {"data": {"statuses": ["success"] * len(reqs)}}},
            }
        ]

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        self.leverage_calls.append((coin, int(leverage), bool(is_cross)))
        return {"mode": "testnet_live", "status": "ok", "coin": coin, "leverage": int(leverage), "is_cross": is_cross}


# --------------------------------------------------------------------------- 1. Dry-run path


def test_dry_run_v2_core_creates_sqlite_ledger_and_atomic_summary_json(tmp_path: Path) -> None:
    adapter = ex.DryRunAdapter()
    limits = ex.RiskLimits(
        max_entry_spread_bps=15.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
    )
    res = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter,
        limits=limits,
        data_root=tmp_path,
        execute_testnet=False,
        strategy_id="stat_arb",
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )

    assert res["status"] == "ok"
    assert res["placed_count"] == 2
    assert res["execution_core"]["mode"] == "dry_run"
    assert res["execution_core"]["strategy_id"] == "stat_arb"
    assert res["execution_core"]["registry_enabled"] is True
    assert res["execution_core"]["boot_reconciled"] is False

    ledger_path = default_order_ledger_path(tmp_path)
    summary_path = tmp_path / "hl_order_ledger" / "summary.json"
    assert ledger_path.is_file()
    assert summary_path.is_file()

    summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_doc["observed_at_ms"] == NOW_MS
    assert summary_doc["total_events"] == 0
    assert summary_doc["open_orders_count"] == 0
    assert summary_doc["net_positions"] == {}


def test_cli_dry_run_default_uses_v2_core_and_preserves_dry_run_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_USE_EXECUTION_CORE", raising=False)
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(runner.time, "time", lambda: NOW_MS / 1000.0)

    bbo = _sample_bbo()
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=_sample_meta()),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(bbo, _sample_depth())),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=_sample_ctxs()),
    ):
        res = CliRunner().invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.08,ETH=-0.08",
                "--simulated-equity-usd",
                "10000",
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )

    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["mode"] == "testnet_dry_run"
    assert payload["testnet_url"] == ex.TESTNET_API_URL
    assert payload["placed_count"] == 2
    assert payload["execution_core"]["mode"] == "dry_run"
    assert default_order_ledger_path(tmp_path).is_file()
    assert (tmp_path / "hl_order_ledger" / "summary.json").is_file()


# --------------------------------------------------------------------------- 2. Live Testnet adapter & cloid ledger


def test_live_testnet_adapter_wrapped_in_venue_adapter_records_deterministic_cloids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdk_adapter = _FakeTestnetSDKAdapter()
    audit_path = tmp_path / "hl_testnet_audit.jsonl"
    limits = ex.RiskLimits(
        max_entry_spread_bps=15.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
    )
    res = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=sdk_adapter,
        limits=limits,
        data_root=tmp_path,
        execute_testnet=True,
        strategy_id="stat_arb",
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        audit_log_path=audit_path,
        cycle_id="cycle_42",
        now_ms=NOW_MS,
    )

    assert res["status"] == "ok"
    assert res["placed_count"] == 2
    assert res["execution_core"]["mode"] == "testnet_live"
    assert res["execution_core"]["boot_reconciled"] is True
    assert res["execution_core"]["boot_halted"] is False
    assert res["execution_core"]["ledger_open_orders_count"] == 2
    assert len(sdk_adapter.placed_alo) == 2

    # Deterministic 128-bit hex cloids stamped on every placed order
    for placed_order in sdk_adapter.placed_alo:
        assert placed_order.cloid is not None
        assert placed_order.cloid.startswith("0x")
        assert len(placed_order.cloid) == 34
        expected_cloid = generate_cloid("hl_v21", "stat_arb", placed_order.coin, placed_order.side, "cycle_42", 0)
        assert placed_order.cloid == expected_cloid

    # OrderLedger persisted ORDER_SUBMITTED + ORDER_ACK_RESTING for both orders
    with OrderLedger(default_order_ledger_path(tmp_path), read_only=True) as ledger:
        open_orders = ledger.get_open_orders(venue="testnet_live")
        assert len(open_orders) == 2
        assert {o.coin for o in open_orders} == {"BTC", "ETH"}
        assert all(o.state == OrderState.OPEN and o.oid is not None for o in open_orders)

    # Atomic summary.json reflects open orders & reconciliation run for :ro backend
    summary_doc = json.loads((tmp_path / "hl_order_ledger" / "summary.json").read_text(encoding="utf-8"))
    assert summary_doc["open_orders_count"] == 2
    assert summary_doc["total_events"] >= 4
    assert summary_doc["last_reconciliation"]["ok"] is True

    # Audit log remains intact
    assert audit_path.is_file()
    audit_lines = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(audit_lines) == 1
    assert audit_lines[0]["mode"] == "testnet_live"

    # Security invariant: live adapter pointing away from TESTNET_API_URL MUST fail closed
    bad_adapter = _FakeTestnetSDKAdapter(api_url="https://api.hyperliquid.xyz")
    with pytest.raises(ValueError, match="hard-pinned"):
        runner.run_executor_with_v2_core(
            account=_sample_account(),
            target_weights={"BTC": 0.10},
            meta=_sample_meta(),
            bbo=_sample_bbo(),
            adapter=bad_adapter,
            limits=limits,
            data_root=tmp_path / "bad_url",
            execute_testnet=True,
            strategy_id="stat_arb",
            asset_ctxs=_sample_ctxs(),
            book_depth_usd=_sample_depth(),
            now_ms=NOW_MS,
        )


# --------------------------------------------------------------------------- 3. reconcile_on_boot() fail-closed


def test_reconcile_on_boot_fails_closed_on_lost_in_flight_order(tmp_path: Path) -> None:
    ledger_path = default_order_ledger_path(tmp_path)
    lost_cloid = generate_cloid("hl_v21", "stat_arb", "BTC", "buy", "prev_cycle", 0)
    with OrderLedger(ledger_path) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=lost_cloid,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="BTC",
            side="buy",
            tif="Alo",
            oid=9001,
            limit_px=99_990.0,
            order_sz=0.01,
            ts_ms=NOW_MS - 60_000,
        )
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=lost_cloid,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="BTC",
            side="buy",
            tif="Alo",
            oid=9001,
            limit_px=99_990.0,
            order_sz=0.01,
            ts_ms=NOW_MS - 59_000,
        )

    sdk_adapter = _FakeTestnetSDKAdapter()
    limits = ex.RiskLimits(
        max_entry_spread_bps=15.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
    )
    # Exchange reports zero open orders -> oid 9001 vanished (LOST_IN_FLIGHT)!
    res = runner.run_executor_with_v2_core(
        account=_sample_account(open_orders=[], positions_sz={}),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=sdk_adapter,
        limits=limits,
        data_root=tmp_path,
        execute_testnet=True,
        strategy_id="stat_arb",
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )

    assert res["boot_reconciliation_halted"] is True
    assert res["execution_core"]["boot_halted"] is True
    assert lost_cloid in res["execution_core"]["boot_reconciliation"]["lost_in_flight"]
    assert res["placed_count"] == 0
    assert sdk_adapter.placed_alo == []

    with OrderLedger(ledger_path, read_only=True) as ledger:
        rec = ledger.get_order(lost_cloid)
        assert rec is not None and rec.state == OrderState.LOST_IN_FLIGHT

    summary_doc = json.loads((tmp_path / "hl_order_ledger" / "summary.json").read_text(encoding="utf-8"))
    assert summary_doc["last_reconciliation"]["ok"] is False
    assert any("lost_in_flight" in b for b in summary_doc["last_reconciliation"]["breaches"])


def test_reconcile_on_boot_fails_closed_on_position_drift_but_allows_cold_start_and_foreign_mm(
    tmp_path: Path,
) -> None:
    # Part A: Tracked ledger position (+0.01 BTC = $1,000) vs exchange (+0.05 BTC = $5,000) -> $4,000 drift!
    drift_root = tmp_path / "drift"
    fill_cloid = generate_cloid("hl_v21", "stat_arb", "BTC", "buy", "fill_cycle", 0)
    with OrderLedger(default_order_ledger_path(drift_root)) as ledger:
        ledger.record_fill(
            cloid=fill_cloid,
            venue="testnet_live",
            strategy_id="stat_arb",
            coin="BTC",
            side="buy",
            fill_sz=0.01,
            fill_px=100_000.0,
            oid=9100,
            tid="t-9100",
            is_complete=True,
            ts_ms=NOW_MS - 30_000,
        )

    sdk_drift = _FakeTestnetSDKAdapter()
    limits = ex.RiskLimits(
        max_entry_spread_bps=15.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
    )
    # Target asks for NEW ETH short (-0.10) and holding BTC; boot_halted MUST block new ETH entry!
    res_drift = runner.run_executor_with_v2_core(
        account=_sample_account(
            positions_sz={"BTC": 0.05},
            position_notional_usd={"BTC": 5_000.0},
        ),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=sdk_drift,
        limits=limits,
        data_root=drift_root,
        execute_testnet=True,
        strategy_id="stat_arb",
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )

    assert res_drift["boot_reconciliation_halted"] is True
    assert any("boot_position_drift:BTC" in b for b in res_drift["execution_core"]["boot_reconciliation"]["breaches"])
    # No new ETH entry is allowed while boot-halted; any order placed on BTC must be strictly reduce-only!
    assert all(o.coin != "ETH" for o in sdk_drift.placed_alo)
    assert all(o.reduce_only is True for o in sdk_drift.placed_alo)

    # Part B: Brand-new empty ledger cold-start with pre-existing exchange position does NOT spuriously halt migration,
    # and foreign MM coins/order OIDs stay isolated.
    cold_root = tmp_path / "cold_start"
    sdk_cold = _FakeTestnetSDKAdapter()
    res_cold = runner.run_executor_with_v2_core(
        account=_sample_account(
            positions_sz={"BTC": 0.01, "ETH": -0.33},
            position_notional_usd={"BTC": 1_000.0, "ETH": -990.0},
            open_orders=[{"coin": "BTC", "oid": 555, "side": "B", "sz": "0.001"}],
        ),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=sdk_cold,
        limits=limits,
        data_root=cold_root,
        execute_testnet=True,
        strategy_id="stat_arb",
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        foreign_coins={"BTC"},
        foreign_order_oids={555},
        now_ms=NOW_MS,
    )
    assert not res_cold.get("boot_reconciliation_halted")
    assert res_cold["execution_core"]["boot_halted"] is False
    # MM order 555 on foreign coin BTC must never be cancelled
    assert all(o.get("oid") != 555 for o in sdk_cold.cancelled)


# --------------------------------------------------------------------------- 4. InstrumentRegistry gating


def test_instrument_registry_blocks_ineligible_coins_and_falls_back_when_ctxs_empty(tmp_path: Path) -> None:
    limits = ex.RiskLimits(
        max_entry_spread_bps=10.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
        blocked_coins=(),
    )

    # Case A: Thin OI/vol coin (WLFI) and explicit missing impact spread coin (THIN) are blocked by InstrumentRegistry
    ctxs_with_impact = {
        "BTC": {
            "mark_px": 100_000.0,
            "open_interest_usd": 500_000_000.0,
            "day_ntl_vlm_usd": 900_000_000.0,
            "impact_spread_bps": 2.0,
        },
        "ETH": {
            "mark_px": 3_000.0,
            "open_interest_usd": 300_000_000.0,
            "day_ntl_vlm_usd": 600_000_000.0,
            "impact_spread_bps": 3.0,
        },
        "WLFI": {
            "mark_px": 0.2001,
            "open_interest_usd": 1_500_000.0,
            "day_ntl_vlm_usd": 800_000.0,
            "impact_spread_bps": 4.0,
        },
        "THIN": {
            "mark_px": 10.0,
            "open_interest_usd": 50_000_000.0,
            "day_ntl_vlm_usd": 80_000_000.0,
            "impact_spread_bps": None,
        },
    }
    adapter_a = ex.DryRunAdapter()
    res_a = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10, "WLFI": 0.05, "THIN": -0.05},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter_a,
        limits=limits,
        data_root=tmp_path / "reg_block",
        execute_testnet=False,
        asset_ctxs=ctxs_with_impact,
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )
    rejected = res_a["execution_core"]["registry_rejected"]
    assert "WLFI" in rejected
    assert "THIN" in rejected
    assert rejected["THIN"] == "missing_impact_spread"
    placed_coins_a = {o["coin"] for o in adapter_a.placed}
    assert placed_coins_a == {"BTC", "ETH"}
    assert "WLFI" not in placed_coins_a
    assert "THIN" not in placed_coins_a

    # Case B: Already-held WLFI below the OI / volume entry floors is kept: neither increased nor closed
    adapter_b = ex.DryRunAdapter()
    res_b = runner.run_executor_with_v2_core(
        account=_sample_account(positions_sz={"WLFI": 500.0}, position_notional_usd={"WLFI": 100.0}),
        target_weights={"BTC": 0.10, "ETH": -0.10, "WLFI": 0.05},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter_b,
        limits=limits,
        data_root=tmp_path / "reg_unwind",
        execute_testnet=False,
        asset_ctxs=ctxs_with_impact,
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )
    assert "WLFI" in res_b["execution_core"]["registry_rejected"]
    assert [o for o in adapter_b.placed if o["coin"] == "WLFI"] == []

    # Case B2: the same WLFI on the denylist is unwound (reduce-only sell -> target 0.0)
    adapter_b2 = ex.DryRunAdapter()
    runner.run_executor_with_v2_core(
        account=_sample_account(positions_sz={"WLFI": 500.0}, position_notional_usd={"WLFI": 100.0}),
        target_weights={"BTC": 0.10, "ETH": -0.10, "WLFI": 0.05},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter_b2,
        limits=replace(limits, blocked_coins=("WLFI",)),
        data_root=tmp_path / "reg_denylist",
        execute_testnet=False,
        asset_ctxs=ctxs_with_impact,
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )
    wlfi_orders = [o for o in adapter_b2.placed if o["coin"] == "WLFI"]
    assert len(wlfi_orders) == 1
    assert wlfi_orders[0]["reduce_only"] is True
    assert wlfi_orders[0]["side"] == "sell"

    # Case C: Absent/empty asset_ctxs falls back cleanly in InstrumentRegistry without spurious registry rejections
    adapter_c = ex.DryRunAdapter()
    res_c = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter_c,
        limits=limits,
        data_root=tmp_path / "reg_none",
        execute_testnet=False,
        asset_ctxs=None,
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )
    assert res_c["execution_core"]["registry_enabled"] is False
    assert res_c["execution_core"]["registry_rejected"] == {}
    assert {o["coin"] for o in adapter_c.placed} == {"BTC", "ETH"}

    adapter_empty = ex.DryRunAdapter()
    res_empty = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=adapter_empty,
        limits=replace(limits, min_entry_day_vol_usd=0.0, min_entry_oi_usd=0.0),
        data_root=tmp_path / "reg_empty",
        execute_testnet=False,
        asset_ctxs={},
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )
    assert res_empty["execution_core"]["registry_enabled"] is False
    assert res_empty["execution_core"]["registry_rejected"] == {}
    assert {o["coin"] for o in adapter_empty.placed} == {"BTC", "ETH"}


# --------------------------------------------------------------------------- 5. Legacy fallback & circuit breaker


def test_cli_no_use_execution_core_and_env_override_use_legacy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_USE_EXECUTION_CORE", raising=False)
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(runner.time, "time", lambda: NOW_MS / 1000.0)

    bbo = _sample_bbo()
    cli = CliRunner()

    # 1) Explicit --no-use-execution-core skips OrderLedger / ExecutionCore completely
    cli_dir = tmp_path / "flag_off"
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=_sample_meta()),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(bbo, _sample_depth())),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=_sample_ctxs()),
    ):
        res_flag = cli.invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.08,ETH=-0.08",
                "--no-use-execution-core",
                "--hwm-state",
                str(cli_dir / "hwm.json"),
                "--mm-audit-log",
                str(cli_dir / "mm.jsonl"),
                "--onchain-events-json",
                str(cli_dir / "onchain.json"),
            ],
        )

    assert res_flag.exit_code == 0, res_flag.output
    out_flag = json.loads(res_flag.output)
    assert out_flag["mode"] == "testnet_dry_run"
    assert out_flag["placed_count"] == 2
    assert "execution_core" not in out_flag
    assert not default_order_ledger_path(cli_dir).exists()
    assert not (cli_dir / "hl_order_ledger" / "summary.json").exists()

    # 2) HL_USE_EXECUTION_CORE=false env override also routes to legacy fallback
    env_dir = tmp_path / "env_off"
    monkeypatch.setenv("HL_USE_EXECUTION_CORE", "false")
    with (
        patch.object(ex, "fetch_testnet_meta", return_value=_sample_meta()),
        patch.object(ex, "fetch_testnet_book_tops_and_depth", return_value=(bbo, _sample_depth())),
        patch.object(ex, "two_sided_bbo", return_value=bbo),
        patch.object(ex, "fetch_testnet_funding_apr", return_value={"BTC": 5.0, "ETH": 5.0}),
        patch.object(ex, "is_funding_settlement_blackout", return_value=False),
        patch.object(runner.risk, "fetch_testnet_asset_ctxs", return_value=_sample_ctxs()),
    ):
        res_env = cli.invoke(
            runner.app,
            [
                "--targets",
                "BTC=0.08,ETH=-0.08",
                "--hwm-state",
                str(env_dir / "hwm.json"),
                "--mm-audit-log",
                str(env_dir / "mm.jsonl"),
                "--onchain-events-json",
                str(env_dir / "onchain.json"),
            ],
        )

    assert res_env.exit_code == 0, res_env.output
    out_env = json.loads(res_env.output)
    assert out_env["placed_count"] == 2
    assert "execution_core" not in out_env
    assert not default_order_ledger_path(env_dir).exists()


def test_v2_core_preserves_circuit_breaker_fail_closed_gate(tmp_path: Path) -> None:
    cb_path = tmp_path / "circuit_breaker.json"
    cb_path.write_text(
        json.dumps(
            {
                "tripped": True,
                "severity": "halted",
                "manual_ack_required": True,
                "reasons": [{"source": "test", "code": "manual_emergency_halt", "detail": "test halt"}],
                "tripped_at_ms": NOW_MS,
            }
        ),
        encoding="utf-8",
    )
    sdk_adapter = _FakeTestnetSDKAdapter()
    limits = ex.RiskLimits(
        max_entry_spread_bps=15.0,
        min_entry_top5_depth_usd=1_000.0,
        min_entry_day_vol_usd=50_000_000.0,
        min_entry_oi_usd=15_000_000.0,
    )
    res = runner.run_executor_with_v2_core(
        account=_sample_account(),
        target_weights={"BTC": 0.10, "ETH": -0.10},
        meta=_sample_meta(),
        bbo=_sample_bbo(),
        adapter=sdk_adapter,
        limits=limits,
        data_root=tmp_path,
        circuit_breaker_data_root=tmp_path,
        execute_testnet=True,
        asset_ctxs=_sample_ctxs(),
        book_depth_usd=_sample_depth(),
        now_ms=NOW_MS,
    )

    assert res["placed_count"] == 0
    assert sdk_adapter.placed_alo == []
    assert (tmp_path / "hl_order_ledger" / "summary.json").is_file()
