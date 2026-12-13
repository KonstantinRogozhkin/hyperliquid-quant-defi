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
    write_json_atomic(tmp_path / "hl_frontier_history/latest_summary.json", {"ltv_breach": True})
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
