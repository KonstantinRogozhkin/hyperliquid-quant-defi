import httpx
import pytest

from hl_quant.autopilot import reserve_guard as guard
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import RESERVE, XS, AllocationBudget, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.portfolio.projection import _allocate_exact_usd
from hl_quant.scheduler import WorkerScheduler, build_job_specs

T = 1_797_159_600_000
HOUR = 3_600_000
STACK = "hyperevm_yield_stack"


def healthy(root, now):
    write_json_atomic(root / guard.QUOTE_FILE, {"observed_ms": now, "deviation_bps": 2})
    write_json_atomic(root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now})
    write_json_atomic(root / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": now}})


def test_guard_refuses_stale_future_and_protocol_alerts(tmp_path):
    assert guard.reserve_guard(tmp_path, T).blocked
    healthy(tmp_path, T)
    assert guard.reserve_guard(tmp_path, T - 1).blocked
    assert not guard.reserve_guard(tmp_path, T).blocked
    assert guard.reserve_guard(tmp_path, T + guard.PEG_TTL_MS + 1).blocked
    write_json_atomic(
        tmp_path / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": T, "chain": {"usdt0_peg_discount_bps": 60.0}}
    )
    assert guard.reserve_guard(tmp_path, T).reason == "protocol_alert"
    now = T + guard.SNAPSHOT_TTL_MS + 1
    write_json_atomic(tmp_path / guard.QUOTE_FILE, {"observed_ms": now, "deviation_bps": 2})
    assert guard.reserve_guard(tmp_path, now).reason == "protocol_data_stale"


def test_rpc_fallback_never_clears_alert_and_recovery_needs_two_samples(tmp_path, monkeypatch):
    healthy(tmp_path, T)
    quotes = iter([(0.92, 1, "pool"), (1, 1, "fallback_1.0"), (1, 1, "pool"), (1.001, 1, "pool")])

    def quote(client, *, include_dislocated):
        assert include_dislocated
        return next(quotes)

    monkeypatch.setattr(guard, "fetch_stable_peg_usdt0_per_usdc", quote)
    with httpx.Client() as client:
        for i, reason in enumerate(("peg_deviation", "peg_deviation", "confirm_recovery", "ok")):
            stamp = T + i * 60_000
            guard.sample_peg(tmp_path, client, stamp)
            result = guard.reserve_guard(tmp_path, stamp)
            assert result.reason == reason
            assert result.observed_ms == (T if i == 1 else stamp)


def test_defensive_reduction_keeps_principal_and_uses_cash():
    budget = AllocationBudget(PaperRiskPolicy(), {}, "defensive", 1, reserve_blocked=True)
    held = {XS[1]: 0.1, RESERVE: 0.4, STACK: 0.5}
    target = budget.limit({XS[1]: 0.1, RESERVE: 0.3, STACK: 0.6}, held)
    assert target[STACK] == held[STACK]
    assert target[RESERVE] == held[RESERVE]
    assert target[guard.CASH] == pytest.approx(0.1)
    assert sum(target.values()) == pytest.approx(1)
    assert not budget.needs_reduction(target)


def test_cent_residual_does_not_reopen_tier_zero():
    amounts = _allocate_exact_usd(100, {RESERVE: 0, "a": 1 / 3, "b": 1 / 3, guard.CASH: 1 / 3})
    assert amounts[guard.CASH] == 33.34 and amounts[RESERVE] == 0


def test_cash_ledger_and_recovery_do_not_backfill_interest(tmp_path):
    def tick(i):
        state = run_autopilot_tick(
            data_root=tmp_path,
            risk_policy=PaperRiskPolicy(),
            now_ms=T + i * HOUR,
            daily_closes={},
            cfg=AutopilotConfig(max_directional_weight=0, enforce_readiness_caps=False),
        )["state"]
        assert sum(state["sleeve_allocations_usd"].values()) == pytest.approx(state["gross_equity_usd"], abs=0.03)
        assert state["risk_telemetry"]["mgmt_fee_base_mult"] == 0
        return state

    first = tick(0)
    cash = first["sleeve_allocations_usd"][guard.CASH]
    assert cash > 0 and not first["sleeve_allocations_usd"].get(RESERVE)
    assert tick(1)["sleeve_allocations_usd"][guard.CASH] == cash
    healthy(tmp_path, T + 2 * HOUR)
    assert check_paper_book(tmp_path, now_ms=T + 2 * HOUR, mids={})
    reopened = tick(2)
    assert reopened["sleeve_allocations_usd"][RESERVE] == cash
    assert not reopened["risk_telemetry"]["reserve_guard"]["blocked"]
    paused = tick(3)
    assert paused["sleeve_allocations_usd"][RESERVE] == cash
    healthy(tmp_path, T + 4 * HOUR)
    assert tick(4)["sleeve_allocations_usd"][RESERVE] == cash
    healthy(tmp_path, T + 5 * HOUR)
    assert tick(5)["sleeve_allocations_usd"][RESERVE] > cash


def test_worker_samples_outside_allocator_and_handles_rpc_failure(tmp_path, monkeypatch):
    allocator = next(job for job in build_job_specs() if job.name == "autopilot_allocator")
    worker = WorkerScheduler(data_dir=tmp_path, jobs=[allocator], telegram_enabled=False)

    def missing(client, **kwargs):
        worker._stop_event.set()
        return 1.0, 1.0, "fallback_1.0"

    monkeypatch.setattr(guard, "fetch_stable_peg_usdt0_per_usdc", missing)
    worker._watch_reserve_peg(allocator)
    assert read_json_safe(worker.paper_dir / guard.QUOTE_FILE) == {"observed_ms": 0}


def test_lookthrough_excludes_cash_and_does_not_predict_blocked_reserve_interest(tmp_path):
    from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics

    state = {
        "gross_equity_usd": 100000,
        "net_equity_usd": 100000,
        "yield_stack_apr_pct": 20,
        "sleeve_allocations_usd": {guard.CASH: 30000, RESERVE: 40000, STACK: 30000},
        "risk_telemetry": {"reserve_guard": {"blocked": True}, "tier0_lending_apr_pct": 10},
    }
    summary = _compute_lookthrough_metrics(tmp_path, ap_st=state, overview={}, analytics={})
    assert summary["lookthrough_idle_cash_pct"] == 30
    assert summary["lookthrough_tier0_pct"] == 40
    assert summary["expected_blended_net_apr_pct"] == 0


def test_allocator_and_desk_use_same_upside_cap_and_honor_losses(tmp_path):
    from hl_quant.autopilot.sleeve_metrics import _weighted_positions_carry_apr_pct
    from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics

    positions = {
        "XMR": {"hl_notional_usd": 10000, "live_spread_apr_pct": 200, "ewma_12h_apr_pct": 90},
        "SOL": {"hl_notional_usd": 10000, "live_spread_apr_pct": -10, "ewma_12h_apr_pct": 20},
    }
    value = _weighted_positions_carry_apr_pct(
        positions,
        equity_usd=100000,
        swept_usd=0,
        reserve_apr_pct=0,
        project_cex_spread=True,
        notional_keys=("hl_notional_usd",),
        apr_keys=("live_spread_apr_pct",),
    )
    assert value == 8
    state = {"gross_equity_usd": 100000, "sleeve_allocations_usd": {"cex_dex_paper": 100000}}
    ov = {"cex_dex_paper": {"equity_usd": 100000, "positions": positions}}
    summary = _compute_lookthrough_metrics(tmp_path, ap_st=state, overview=ov, analytics={})
    assert summary["expected_blended_net_apr_pct"] == 7  # 1% active management fee


def test_fixed_v3_yield_stack_principal_is_preserved_when_reserve_guard_blocks(tmp_path, monkeypatch):
    """Transient peg_unavailable / peg_deviation must pause accrual and block inflows, never liquidate held Yield Stack."""
    from hl_quant.autopilot.risk_budget import FixedTargetPolicy

    policy = FixedTargetPolicy(
        xs_cap=0.45,
        cta_cap=0.02,
        coin_cap=0.035,
        freeze_loss=0.003,
        defensive_loss=0.006,
        defensive_drawdown=0.02,
        sleeve_dd_scale=2.5,
        override_config_caps=True,
        net_delta_cap=0.03,
        cta_below_reserve_exit=True,
        portable_alpha_overlay_cap=0.15,
        targets=(
            (STACK, 0.40),
            (RESERVE, 0.05),
            ("cex_dex_paper", 0.15),
            ("micro_alpha_paper", 0.05),
            ("promoted_alpha_pool_paper", 0.35),
        ),
        name="fixed_v3",
    )
    cfg = AutopilotConfig(
        max_yield_stack_weight=0.55,
        max_single_protocol_yield_stack_weight=0.18,
        yield_stack_rebalance_cost_bps=15.0,
        yield_stack_min_apr_pct=8.0,
        enable_dynamic_reserve_yield_floor=True,
    )
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    sleeves = {
        RESERVE: {
            "active": True,
            "apr_pct": 7.21,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 16.35,
            "yield_stack_protocol_aprs": {"axis": 18.0, "tori": 16.0, "liminal": 15.0},
        },
        "cex_dex_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
        "micro_alpha_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
        "promoted_alpha_pool_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
    }

    def run_at(hour_idx: int) -> dict:
        import json

        return run_autopilot_tick(
            data_root=tmp_path,
            cfg=cfg,
            now_ms=T + hour_idx * HOUR,
            risk_policy=policy,
            market_snapshot=market,
            sleeve_snapshot=json.loads(json.dumps(sleeves)),
        )["state"]

    # Tick 0: healthy -> allocates 40% to Yield Stack.
    write_json_atomic(
        tmp_path / "hl_promoted_alpha_pool_paper/state.json",
        {"equity_usd": 100_000.0, "positions": {}, "last_tick_ms": T},
    )
    healthy(tmp_path, T)
    s0 = run_at(0)
    assert s0["actual_weights"][STACK] == pytest.approx(0.40, abs=1e-3)
    ys_usd_0 = s0["sleeve_allocations_usd"][STACK]
    assert ys_usd_0 > 95_000.0

    # Tick 1: peg quote stale -> peg_unavailable. Principal stays held, 0 cash, 0 rebal cost, 0 APR.
    s1 = run_at(1)
    assert s1["risk_telemetry"]["reserve_guard"]["blocked"] is True
    assert s1["risk_telemetry"]["reserve_guard"]["reason"] == "peg_unavailable"
    assert s1["actual_weights"][STACK] == pytest.approx(0.40, abs=1e-3)
    assert s1["actual_weights"].get(guard.CASH, 0.0) == 0.0
    assert s1["cum_rebalance_cost_usd"] == pytest.approx(s0["cum_rebalance_cost_usd"], abs=1e-6)
    assert s1["yield_stack_apr_pct"] == 0.0
    assert s1["yield_stack_protocol_weights"] == {}
    assert s1["sleeve_allocations_usd"][STACK] == pytest.approx(ys_usd_0, abs=0.05)

    # Tick 2: peg deviation > 50 bps -> still blocked, still preserves 40% Yield Stack with 0 churn.
    t2 = T + 2 * HOUR
    write_json_atomic(tmp_path / guard.QUOTE_FILE, {"observed_ms": t2, "deviation_bps": 75.0})
    write_json_atomic(tmp_path / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": t2})
    write_json_atomic(tmp_path / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": t2}})
    s2 = run_at(2)
    assert s2["risk_telemetry"]["reserve_guard"]["reason"] == "peg_deviation"
    assert s2["actual_weights"][STACK] == pytest.approx(0.40, abs=1e-3)
    assert s2["actual_weights"].get(guard.CASH, 0.0) == 0.0
    assert s2["cum_rebalance_cost_usd"] == pytest.approx(s0["cum_rebalance_cost_usd"], abs=1e-6)

    # Tick 3: recovered -> unblocked, principal preserved with 0 churn (no backfilled interest).
    healthy(tmp_path, T + 3 * HOUR)
    s3 = run_at(3)
    assert s3["risk_telemetry"]["reserve_guard"]["blocked"] is False
    assert s3["actual_weights"][STACK] == pytest.approx(0.40, abs=1e-3)
    assert s3["cum_rebalance_cost_usd"] == pytest.approx(s0["cum_rebalance_cost_usd"], abs=1e-6)
    assert s3["sleeve_allocations_usd"][STACK] == pytest.approx(ys_usd_0, abs=0.05)

    # Tick 4: second healthy tick -> stays at 40% with zero rebalance cost and resumes accrual.
    healthy(tmp_path, T + 4 * HOUR)
    s4 = run_at(4)
    assert s4["risk_telemetry"]["reserve_guard"]["blocked"] is False
    assert s4["actual_weights"][STACK] == pytest.approx(0.40, abs=1e-3)
    assert s4["cum_rebalance_cost_usd"] == pytest.approx(s0["cum_rebalance_cost_usd"], abs=1e-6)
    assert s4["yield_stack_apr_pct"] > 0.0
    assert s4["sleeve_allocations_usd"][STACK] > ys_usd_0

    import pandas as pd

    ticks = pd.read_parquet(tmp_path / "hl_autopilot/ticks.parquet")
    assert ticks["reserve_guard_reason"].tolist() == ["ok", "peg_unavailable", "peg_deviation", "ok", "ok"]
    assert ticks["reserve_accrual_paused"].tolist() == [False, True, True, True, False]
    assert ticks["yield_stack_pnl_usd"].iloc[1:4].eq(0).all()
    assert ticks["yield_stack_pnl_usd"].iloc[-1] > 0


def test_quote_refresh_during_tick_preserves_as_of_alerts_and_ttl(tmp_path, monkeypatch):
    healthy(tmp_path, T)
    quotes = iter([1.000628, 1.01, 1.0, 1.0])
    monkeypatch.setattr(guard, "fetch_stable_peg_usdt0_per_usdc", lambda *a, **kw: (next(quotes), 1, "pool"))
    with httpx.Client() as client:
        for i in range(1, 5):
            guard.sample_peg(tmp_path, client, T + i * 60_000)
    # The sampler moved on while the tick was reading its inputs.
    prior = guard.reserve_guard(tmp_path, T + 120_000 - 2_856)
    assert prior.observed_ms == T + 60_000 and prior.deviation_bps == pytest.approx(6.28)
    assert not prior.blocked
    assert guard.reserve_guard(tmp_path, T + 120_000).reason == "peg_deviation"
    assert guard.reserve_guard(tmp_path, T + 180_000).reason == "confirm_recovery"
    assert not guard.reserve_guard(tmp_path, T + 240_000).blocked
    assert guard.reserve_guard(tmp_path, T - 1).blocked
    doc = read_json_safe(tmp_path / guard.QUOTE_FILE)
    assert all("history" not in row for row in doc["history"])
    doc["observed_ms"] = T + 20 * 60_000
    write_json_atomic(tmp_path / guard.QUOTE_FILE, doc)
    assert guard.reserve_guard(tmp_path, T + 10 * 60_000).reason == "peg_unavailable"


def test_completed_rpc_timestamp_and_duplicate_cannot_clear_depeg(tmp_path, monkeypatch):
    healthy(tmp_path, T)
    samples = iter([0.99, 1.0])
    monkeypatch.setattr(guard, "fetch_stable_peg_usdt0_per_usdc", lambda *a, **kw: (next(samples), 1, "pool"))
    with httpx.Client() as client:
        monkeypatch.setattr(guard.time, "time", lambda: (T + 60_000) / 1000)
        guard.sample_peg(tmp_path, client)
        guard.sample_peg(tmp_path, client)
    assert guard.reserve_guard(tmp_path, T + 59_999).observed_ms == T
    assert guard.reserve_guard(tmp_path, T + 60_000).reason == "peg_deviation"
