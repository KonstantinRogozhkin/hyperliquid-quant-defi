"""End-to-end integration test for Architecture v2.1 + v2.2 stack.

Exercises the complete institutional pipeline without live network calls:
  MarketDataBus (WS ingest + SharedMarketSnapshotStore)
    -> InstrumentRegistry + FactorStore (SSOT eligibility, Growth Mode, rolling betas)
    -> TargetIntent -> UnifiedPortfolioOptimizer (TC-aware L1 deadband + beta/dollar neutrality)
    -> CentralTreasuryEngine (single pool, HIP-3 isolated margin, HLP <= 5% cap)
    -> ExecutionCore (PaperL2QueueAdapter + append-only SQLite WAL OrderLedger + reconcile_on_boot)
    -> backup_hl_data (online sqlite3.Connection.backup() hot snapshot inside .tar.gz)
    -> LowLatencyExecutionRunner (HIP-3 Growth Mode MM + BTC DVOL TradFi isolation + sub-2s refresh + circuit breaker)
    -> ShadowRunner + ParameterStore + ForwardJudgePromoter (config/code decoupling + atomic promote/rollback)
"""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path
from typing import Any

import pytest

from hl_quant.central_treasury import CentralTreasuryConfig, CentralTreasuryEngine
from hl_quant.execution_core import ExecutionCore, L2TopBook, PaperL2QueueAdapter
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits
from hl_quant.instrument_registry import (
    EligibilityPolicy,
    FactorStore,
    InstrumentRegistry,
)
from hl_quant.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.order_ledger import OrderLedger, default_order_ledger_path
from hl_quant.portfolio_optimizer import (
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    to_execution_target_weights,
)
from hl_quant.shadow_runner import (
    ForwardJudgePromoter,
    ParameterBundle,
    ParameterStore,
    PromotionPolicy,
    ShadowRunner,
)


def test_v2_1_and_v2_2_full_pipeline_end_to_end(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True, exist_ok=True)
    now_ms = 1_796_600_000_000  # deterministic UTC timestamp

    # 1. SSOT InstrumentRegistry + FactorStore
    registry = InstrumentRegistry()
    policy = EligibilityPolicy(
        min_oi_usd=10_000_000.0,
        min_day_vol_usd=10_000_000.0,
        max_impact_spread_bps=12.0,
        require_impact_spread=True,
    )
    registry.ingest_hypercore_ctxs(
        {
            "ETH": {"oi_usd": 120_000_000.0, "day_vol_usd": 250_000_000.0, "impact_spread_bps": 2.1, "sz_decimals": 3},
            "SOL": {"oi_usd": 90_000_000.0, "day_vol_usd": 180_000_000.0, "impact_spread_bps": 2.8, "sz_decimals": 2},
            "AVAX": {"oi_usd": 40_000_000.0, "day_vol_usd": 55_000_000.0, "impact_spread_bps": 4.0, "sz_decimals": 2},
            # Illiquid WLFI-like coin: MUST be blocked identically across Optimizer, Paper, and Testnet!
            "WLFI": {"oi_usd": 800_000.0, "day_vol_usd": 900_000.0, "impact_spread_bps": None, "sz_decimals": 1},
        },
        policy=policy,
        ts_ms=now_ms,
    )
    registry.ingest_hip3_markets(
        [
            {
                "dex": "xyz",
                "symbol": "xyz:NVDA",
                "base_symbol": "NVDA",
                "growth_mode": True,
                "deployer_fee_scale": 1.0,
                "only_isolated": True,
                "oi_usd": 25_000_000.0,
                "day_vol_usd": 35_000_000.0,
                "impact_spread_bps": 3.5,
                "sz_decimals": 2,
            }
        ],
        policy=policy,
        ts_ms=now_ms,
    )

    factor_store = FactorStore()
    factor_store.update("ETH", ts_ms=now_ms, rolling_beta_btc=1.05, sigma_1s_bps=1.8)
    factor_store.update("SOL", ts_ms=now_ms, rolling_beta_btc=1.35, sigma_1s_bps=2.4)
    factor_store.update("AVAX", ts_ms=now_ms, rolling_beta_btc=1.15, sigma_1s_bps=2.2)
    factor_store.update("xyz:NVDA", ts_ms=now_ms, rolling_beta_btc=0.25, sigma_1s_bps=1.2)

    # 2. Shared Async WS MarketDataBus + Atomic IPC Snapshot Store
    snap_store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(factor_store=factor_store, snapshot_store=snap_store, max_stale_ms=10_000)
    bus.ws_connected = True

    for coin, bid, ask in [
        ("ETH", 3000.0, 3000.6),
        ("SOL", 150.0, 150.06),
        ("AVAX", 35.0, 35.02),
        ("xyz:NVDA", 140.0, 140.14),
    ]:
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": now_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(bid * 0.999), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(ask * 1.001), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=now_ms,
        )

    flushed_path = bus.flush_to_store(now_ms=now_ms)
    assert flushed_path is not None and flushed_path.is_file()
    ipc_snap = snap_store.read_latest(max_age_ms=10_000, now_ms=now_ms)
    assert ipc_snap is not None
    assert "ETH" in ipc_snap.books_by_coin and "xyz:NVDA" in ipc_snap.books_by_coin
    assert ipc_snap.stale_coins == ()

    # 3. Signals -> UnifiedPortfolioOptimizer (netting opposing intents + rejecting WLFI + beta/dollar neutral)
    optimizer = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.0,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            min_trade_notional_usd=25.0,
        ),
        registry=registry,
        factor_store=factor_store,
        eligibility_policy=policy,
    )
    intents = [
        TargetIntent("xs_alpha", "ETH", "long", alpha_bps=22.0, horizon_hours=12.0, risk_budget_usd=10_000.0, target_signed_notional_usd=12_000.0),
        TargetIntent("xs_funding", "ETH", "short", alpha_bps=-10.0, horizon_hours=12.0, risk_budget_usd=6_000.0, target_signed_notional_usd=-6_000.0),
        TargetIntent("xs_alpha", "SOL", "short", alpha_bps=-20.0, horizon_hours=12.0, risk_budget_usd=10_000.0, target_signed_notional_usd=-10_000.0),
        TargetIntent("xs_clv", "AVAX", "long", alpha_bps=14.0, horizon_hours=12.0, risk_budget_usd=5_000.0, target_signed_notional_usd=5_000.0),
        # Ineligible coin WLFI must be rejected cleanly
        TargetIntent("xs_alpha", "WLFI", "long", alpha_bps=35.0, horizon_hours=12.0, risk_budget_usd=5_000.0, target_signed_notional_usd=5_000.0),
    ]
    opt_res = optimizer.optimize(intents, equity_usd=100_000.0, current_positions_usd={}, ts_ms=now_ms)
    # Check exact feasibility & netting (regardless of tiny AL boundary polish)
    assert "WLFI" in opt_res.rejected_intents
    assert "WLFI" not in opt_res.target_weights
    assert abs(opt_res.net_dollar_frac) <= 0.02 + 1e-6
    assert abs(opt_res.net_btc_beta) <= 0.03 + 1e-6
    assert opt_res.pretrade_netting_efficiency_pct > 0.0

    # 4. CentralTreasuryEngine (single pool across cross + HIP-3 isolated margin, HLP <= 5%, unswept == 0%)
    treasury = CentralTreasuryEngine(cfg=CentralTreasuryConfig(max_hlp_weight=0.05), registry=registry)
    net_pos_with_hip3 = {**opt_res.target_notionals_usd, "xyz:NVDA": 4_000.0}
    alloc = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd=net_pos_with_hip3,
        tier0_apr_pct=6.85,
        yield_stack_apr_pct=10.5,
        yield_stack_liq_buffer_pct=35.0,
        hlp_apr_pct=12.0,
        now_ms=now_ms,
    )
    assert alloc.margin_breakdown.hip3_isolated_margin_usd == pytest.approx(2_000.0)
    assert alloc.weights["hlp_vault"] <= 0.05 + 1e-9
    assert alloc.unswept_cash_pct == pytest.approx(0.0)
    assert alloc.tier0_lending_usd + alloc.yield_stack_usd + alloc.hlp_vault_usd == pytest.approx(
        alloc.free_collateral_usd, rel=1e-4
    )

    # 5. ExecutionCore + PaperL2QueueAdapter + SQLite WAL OrderLedger + reconcile_on_boot + Online Hot Backup
    ledger_path = default_order_ledger_path(data_root)
    meta = {
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20),
        "SOL": AssetSpec(coin="SOL", sz_decimals=2, max_leverage=20),
        "AVAX": AssetSpec(coin="AVAX", sz_decimals=2, max_leverage=20),
        "xyz:NVDA": AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=10),
    }

    with OrderLedger(ledger_path) as ledger:
        paper_adapter = PaperL2QueueAdapter(
            initial_equity_usd=100_000.0,
            meta=meta,
            ledger=ledger,
            strategy_id="v22_e2e",
        )
        bus.sync_paper_adapter(paper_adapter)

        core = ExecutionCore(
            adapter=paper_adapter,
            registry=registry,
            factor_store=factor_store,
            ledger=ledger,
            eligibility_policy=policy,
            strategy_id="v22_e2e",
        )
        target_weights = to_execution_target_weights(opt_res)
        # Inject WLFI again to prove ExecutionCore ALSO blocks it independently
        target_weights["WLFI"] = 0.05
        summary = core.execute_rebalance(
            account=paper_adapter.fetch_account(ts_ms=now_ms),
            target_weights=target_weights,
            meta=meta,
            bbo=paper_adapter.fetch_bbo(),
            limits=RiskLimits(max_child_usd=20_000.0, min_order_usd=15.0, two_leg_sequential_mode=False),
            cycle_id="e2e-cycle-1",
            now_ms=now_ms,
            summary_json_path=data_root / "hl_order_ledger" / "summary.json",
        )
        assert "WLFI" in summary["execution_core"]["registry_rejected"]
        assert (data_root / "hl_order_ledger" / "summary.json").is_file()

        # Reconcile boot against adapter's own open orders -> OK!
        open_orders_exch = paper_adapter.fetch_account(ts_ms=now_ms).open_orders
        boot_ok = core.reconcile_on_boot(
            exchange_open_orders=open_orders_exch,
            exchange_positions={},
            now_ms=now_ms + 1_000,
        )
        assert boot_ok.ok is True
        assert core.boot_halted is False

        # Verify online SQLite hot backup via backup_hl_data.py while WAL DB is open!
        from scripts.ops.backup_hl_data import create_data_backup

        bkp = create_data_backup(data_root, backup_dir=tmp_path / "backups")
        assert bkp["status"] == "ok"
        archive = Path(str(bkp["archive_path"]))
        with tarfile.open(archive, "r:gz") as tf:
            names = tf.getnames()
            assert "hl_order_ledger/order_ledger.sqlite3" in names
            assert not any(n.endswith(("-wal", "-shm")) for n in names)
            extract_dir = tmp_path / "restored"
            tf.extractall(extract_dir, filter="data")
        conn = sqlite3.connect(extract_dir / "hl_order_ledger" / "order_ledger.sqlite3")
        try:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            conn.close()

        # 6. LowLatencyExecutionRunner: TradFi HIP-3 xyz:NVDA quotes even at BTC DVOL=85, then halts on circuit breaker
        runner = LowLatencyExecutionRunner(
            config=LowLatencyRunnerConfig(max_quote_age_ms=1_500.0, hip3_growth_only=True, dry_run=True),
            data_root=data_root,
            registry=registry,
            factor_store=factor_store,
            mm_coins=("xyz:NVDA",),
            btc_dvol=85.0,  # > 75 crypto halt threshold; must NOT halt xyz:NVDA!
        )
        tick1 = runner.on_snapshot(ipc_snap, now_ms=now_ms)
        assert tick1.halted is False
        assert tick1.mm_quotes_refreshed == 1
        assert "xyz:NVDA" in runner.active_quotes

        # Trip circuit breaker -> runner fails closed and cancels resting quotes immediately
        (data_root / "circuit_breaker.json").write_text(
            json.dumps({"tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": ["test_halt"]}),
            encoding="utf-8",
        )
        tick2 = runner.on_snapshot(ipc_snap, now_ms=now_ms + 500)
        assert tick2.halted is True
        assert tick2.stale_quotes_cancelled == 1
        assert runner.active_quotes == {}

    # 7. ShadowRunner + ParameterStore + ForwardJudgePromoter (config decoupled from build_sha)
    param_store = ParameterStore(data_root)
    ctrl_bundle = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v1",
        params={"direction": -1.0, "scale": 0.04},
        build_sha="d9a77f6",
        created_at_ms=now_ms,
    )
    cand_bundle = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v2",
        params={"direction": 1.0, "scale": 0.04},
        build_sha="d9a77f6",
        created_at_ms=now_ms,
    )
    param_store.set_active(ctrl_bundle, reason="baseline", now_ms=now_ms)

    # Security guard: parameter bundles can NEVER override TESTNET_API_URL or execution flags
    with pytest.raises(ValueError, match="security_protected_parameter"):
        ParameterBundle(strategy_id="xs_meta", config_version="bad", params={"TESTNET_API_URL": "https://evil.example"})

    def shadow_signal(bundle: ParameterBundle, books: dict[str, L2TopBook], _pos: dict[str, float], _ts: int) -> dict[str, float]:
        sc = float(bundle.params["scale"]) * float(bundle.params["direction"])
        return {"ETH": sc, "SOL": -sc} if "ETH" in books and "SOL" in books else {}

    runner_shadow = ShadowRunner(
        control_bundle=ctrl_bundle,
        candidate_bundles=[cand_bundle],
        signal_fn=shadow_signal,
        meta=meta,
        initial_equity_usd=100_000.0,
        registry=registry,
        eligibility_policy=policy,
    )
    # Tick 0 places resting ALO orders; Tick 1 fills BOTH control and candidate via two-way sweep; Ticks 2..5 trend ETH up / SOL down
    eth_px, sol_px = 3000.0, 150.0
    for i in range(6):
        t_i = now_ms + i * 3_600_000
        books_i = {
            "ETH": L2TopBook("ETH", eth_px, eth_px + 0.3, 1_000.0, 1_000.0, 100_000.0, ts_ms=t_i),
            "SOL": L2TopBook("SOL", sol_px, sol_px + 0.03, 1_000.0, 1_000.0, 100_000.0, ts_ms=t_i),
        }
        trades_i: dict[str, list[dict[str, Any]]] | None = None
        if i == 1:
            trades_i = {
                "ETH": [
                    {"px": 2999.0, "sz": 50.0, "side": "A", "time": t_i},
                    {"px": 3001.0, "sz": 50.0, "side": "B", "time": t_i + 1},
                ],
                "SOL": [
                    {"px": 149.5, "sz": 500.0, "side": "A", "time": t_i},
                    {"px": 150.5, "sz": 500.0, "side": "B", "time": t_i + 1},
                ],
            }
        runner_shadow.step(books_i, trades_by_coin=trades_i, ts_ms=t_i)
        if i >= 1:
            eth_px *= 1.015
            sol_px *= 0.985

    promoter = ForwardJudgePromoter()
    decision = promoter.promote_if_approved(
        runner_shadow,
        "v2",
        param_store,
        policy=PromotionPolicy(min_clean_hours=2.0, min_closed_trades=0, min_sharpe_delta=0.0, min_paired_tstat=0.5),
        now_ms=now_ms + 6 * 3_600_000,
    )
    assert decision.approved is True
    assert decision.verdict == "PROMOTE"
    active = param_store.get_active("xs_meta")
    assert active is not None and active.config_version == "v2" and active.build_sha == "d9a77f6"
    rolled = param_store.rollback("xs_meta", reason="operator_check", now_ms=now_ms + 7 * 3_600_000)
    assert rolled.config_version == "v1" and rolled.build_sha == "d9a77f6"
