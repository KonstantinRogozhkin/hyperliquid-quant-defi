from datetime import datetime, timezone

import pandas as pd
import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import (
    DAY_MS,
    DOUBLE_RISK,
    NEUTRAL,
    QUARANTINE,
    RESERVE,
    V1_TARGETS,
    XS,
    AllocationBudget,
    FixedTargetPolicy,
    PaperRiskPolicy,
    check_paper_book,
    coin_weights,
    loss_budget,
    next_loss_buffer,
    read_watch,
)
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.diagnostics.reconciliation import build_live_reconciliation_bridge_payload
from hl_quant.diagnostics.telemetry.risk_stress import _compute_venue_margin_headroom
from hl_quant.hl_cex_dex_paper import CexDexPaperConfig
from hl_quant.hl_payback import _build_go_live_gate, build_payback_payload

T0 = 20500 * DAY_MS + 3_600_000
# The approved V1 preset (kept for V1 invariant tests; live fund file now runs fixed_v2).
V1 = FixedTargetPolicy(**vars(NEUTRAL), targets=V1_TARGETS, name="fixed_v1")


def test_loss_latch_uses_utc_open_not_high_of_day():
    def mark(previous, net, at=T0):
        return loss_budget(previous, now_ms=at, prev_net=250000.0, marked_net=net)

    watch = mark({}, 249750.0)
    assert watch["mode"] == "freeze"
    assert mark(watch, 250010.0)["mode"] == "freeze"
    watch = mark(watch, 249500.0)
    assert watch["mode"] == "defensive"
    assert mark(watch, 250000.0)["mode"] == "defensive"
    assert mark(watch, 250000.0, T0 + DAY_MS)["mode"] == "normal"
    high = mark(mark({}, 250600.0), 251200.0)  # ordinary rises: each is a peak at once
    assert high["peak_net_usd"] == 251200.0 and mark(high, 249900.0, T0 + DAY_MS)["mode"] == "defensive"


def test_budget_protects_paired_hedges_and_limits_net_coin(tmp_path):
    write_json_atomic(
        tmp_path / "hl_cex_dex_paper/state.json",
        {
            "equity_usd": 100000,
            "positions": {
                "BTC": {
                    "hl_notional_usd": 80000,
                    "cex_notional_usd": 80000,
                    "hl_sign": -1,
                }
            },
        },
    )
    for name, sign in zip(XS[:2], (1, -1), strict=True):
        write_json_atomic(
            tmp_path / f"hl_{name}/state.json",
            {
                "equity_usd": 50000,
                "positions": {"BTC": {"signed_notional_usd": sign * 20000}},
            },
        )
    budget = AllocationBudget.from_book(PaperRiskPolicy(), tmp_path, {"weights": {"ETH": 0.4}}, "normal", 0.9, now_ms=T0)
    w = {XS[0]: 0.17, XS[1]: 0.03, "crisis_cta": 0.10, "cex_dex_paper": 0.30, "stat_arb_paper": 0.20, RESERVE: 0.20}
    result = budget.limit(w, w)
    assert result["cex_dex_paper"] == 0.30
    assert result["stat_arb_paper"] == 0
    assert sum(result.values()) == pytest.approx(1.0)
    assert sum(result.get(k, 0.0) for k in XS) <= 0.15
    # 1% of the net equity, which is 90% of the gross the weights are shares of. The 1% headroom alone would give 0.0099.
    assert max(map(abs, coin_weights(result, budget.exposures).values())) <= 0.009
    assert not budget.needs_reduction(result)
    assert budget.limit({XS[0]: 0.05, XS[1]: 0.05}, {})[XS[0]] == 0.05


def test_freeze_disallows_growth_and_defensive_is_idempotent():
    proposed = {**dict.fromkeys(QUARANTINE, 0.01), XS[1]: 0.14, "crisis_cta": 0.05, "cex_dex_paper": 0.30}
    held = {XS[1]: 0.10, "crisis_cta": 0.025, "cex_dex_paper": 0.20, RESERVE: 0.675}
    freeze = AllocationBudget(PaperRiskPolicy(), {}, "freeze", 1)
    defensive = AllocationBudget(PaperRiskPolicy(), {}, "defensive", 1)
    capped = freeze.limit(proposed, held)
    assert all(capped[k] == 0 for k in QUARANTINE)
    assert capped[XS[1]] == 0.10
    reduced = defensive.limit(proposed, held)
    assert reduced[XS[1]] == 0
    assert reduced["crisis_cta"] == 0.025
    assert reduced["cex_dex_paper"] == 0.20
    assert reduced == defensive.limit(reduced, reduced)


def test_minute_watch_triggers_inside_spacing_without_rebooking_loss(tmp_path):
    directory = tmp_path / "hl_autopilot"
    child = {"equity_usd": 50000, "positions": {"BTC": {"qty": 100, "last_mark_px": 100}}}
    write_json_atomic(tmp_path / f"hl_{XS[0]}/state.json", child)
    write_json_atomic(
        directory / "state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )
    assert check_paper_book(tmp_path, now_ms=T0 + 60_000, mids={"BTC": 76}, policy=V1)
    watch = read_watch(directory, T0, T0 + 60_001)
    # -0.48% of NAV: past the production defensive limit (0.4% under profile F).
    assert watch["estimated_net_usd"] == 248800
    assert watch["budget"]["mode"] == "defensive"
    assert not read_watch(directory, T0 + 1, T0 + 60_001)
    assert not read_watch(directory, T0, T0 + DAY_MS)
    args = dict(data_root=tmp_path, risk_policy=V1, cfg=AutopilotConfig(min_tick_spacing_min=10))
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 76.0}, "funding": {}}
    result = run_autopilot_tick(**args, now_ms=T0 + 61_000, market_snapshot=market)
    state = result["state"]
    assert state["last_tick_ms"] == T0 + 61_000
    assert state["risk_telemetry"]["loss_budget"]["mode"] == "defensive"
    assert state["sleeve_allocations_usd"][XS[0]] == 0.0
    assert state["net_equity_usd"] == pytest.approx(248800, abs=25)
    assert run_autopilot_tick(**args, now_ms=T0 + 62_000)["status"] == "duplicate_tick_skipped"
    child.update(equity_usd=47600, positions={})
    write_json_atomic(tmp_path / f"hl_{XS[0]}/state.json", child)
    again = run_autopilot_tick(**args, now_ms=T0 + 3_600_000, market_snapshot=market)["state"]
    assert again["net_equity_usd"] == pytest.approx(248800, abs=30)


def test_minute_watch_scales_the_loss_to_the_net_equity(tmp_path):
    """Fees owed make the net smaller than the gross the sleeves add up to; both lose the same share."""
    child = {"equity_usd": 50000, "positions": {"BTC": {"qty": 100, "last_mark_px": 100}}}
    write_json_atomic(tmp_path / f"hl_{XS[0]}/state.json", child)
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "net_equity_usd": 200000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )
    check_paper_book(tmp_path, now_ms=T0 + 60_000, mids={"BTC": 76}, policy=V1)
    # The basket lost 4.8% of $25,000, that is $1,200 or 0.48% of the gross.
    assert read_watch(tmp_path / "hl_autopilot", T0, T0 + 60_001)["estimated_net_usd"] == pytest.approx(200000 * (1 - 0.0048))


def test_venue_limit_distinct_from_margin_and_checked_before_switch(tmp_path):
    cfg = CexDexPaperConfig(max_venue_notional_to_equity=0.35)
    positions = {
        "BTC": {
            "cex_venue": "Bybit",
            "cex_notional_usd": 30000,
            "margin_locked_usd": 20000,
            "hl_margin_usd": 8000,
            "cex_margin_usd": 12000,
        }
    }
    assert not cfg.within_venue_budget(positions, "bybit", 8000, 100000)
    assert cfg.within_venue_budget(positions, "bybit", 8000, 100000, replacing="BTC")
    assert cfg.within_venue_budget(positions, "okx", 8000, 100000)
    write_json_atomic(tmp_path / "hl_cex_dex_paper/state.json", {"equity_usd": 100000, "positions": positions})
    margins = _compute_venue_margin_headroom(tmp_path, {})
    assert margins["bybit"] == 76
    assert margins["hyperliquid"] == 84


def test_bridge_tracks_real_source_and_does_not_invent_alo_fills(tmp_path):
    paper = f"hl_{XS[0]}"
    write_json_atomic(tmp_path / paper / "state.json", {"positions": {"SOL": {}}})
    write_json_atomic(tmp_path / "hl_metamodel/state.json", {"positions": {"BTC": {}}})
    report = {
        "signal_source": "xs_funding_shock",
        "equity_usd": 10000,
        "paper_comparison": {"paper_source": paper, "paper_return_pct": 1, "testnet_return_pct": 0.5},
        "total_fills": 0,
        "per_coin": [{"coin": "SOL", "net_pnl_usd": -50}],
        "vw_markout_bps": -100,
    }
    for signal, fills, passes in [("xs_funding_shock", 0, False), ("xs_core", 4, False), ("xs_funding_shock", 4, True)]:
        report.update(signal_source=signal, total_fills=fills)
        write_json_atomic(tmp_path / "hl_testnet_attribution/attribution.json", report)
        bridge = build_live_reconciliation_bridge_payload(tmp_path, window="itd")
        components = bridge["bridge_components_bps"]
        assert bridge["paper_source"] == XS[0]
        assert components["universe_mismatch_bps"] == components["partial_alo_unhedged_delta_bps"] == 0
        assert components["unattributed_bps"] == sum(components.values()) == -50
        gate = _build_go_live_gate([], [], [], {"reconciliation": {"ok": True}}, reconciliation_bridge=bridge)
        assert next(c for c in gate["criteria"] if c["id"] == "reconciliation_clean")["passed"] is passes


def test_negative_funding_and_turnover_are_not_hidden_by_price_gains(tmp_path):
    ap = {
        "starting_capital_usd": 250000,
        "net_equity_usd": 249800,
        "gross_equity_usd": 249800,
        "sleeves": [{"name": XS[0], "allocation_usd": 50000, "actual_weight_pct": 20}],
    }
    child = tmp_path / f"hl_{XS[0]}"
    write_json_atomic(
        child / "state.json",
        {
            "equity_usd": 50000,
            "cum_price_pnl_usd": 9000,
            "cum_funding_usd": -70,
            "cum_costs_usd": 120,
        },
    )
    directory = tmp_path / "hl_autopilot"
    directory.mkdir()
    for folder in (directory, child):
        pd.DataFrame({"tick_ms": [T0, T0 + 2 * DAY_MS], "tick_costs_usd": [100, 20]}).to_parquet(
            folder / "ticks.parquet"
        )
    payload = build_payback_payload(tmp_path, overview={"autopilot": ap})
    row = next(r for r in payload["strategies"] if r["strategy_id"] == "autopilot")
    assert row["gross_carry_per_day_usd"] == -10
    assert row["sleeve_rotation_per_day_usd"] == 10
    assert row["observed_net_pnl_per_day_usd"] == -100
    assert row["net_carry_per_day_usd"] == pytest.approx(-20 - row["mgmt_fee_per_day_usd"], abs=0.01)


def test_midday_deploy_keeps_prior_intraday_breach(tmp_path):
    from hl_quant.autopilot.risk_budget import opening_budget

    pd.DataFrame(
        {
            "tick_ms": [T0 - DAY_MS, T0 - 1800000, T0 - 900000],
            "net_equity_usd": [250000, 249400, 250005],
        }
    ).to_parquet(tmp_path / "ticks.parquet")
    watch = opening_budget(tmp_path, T0, 250005)
    assert watch["mode"] == "defensive"
    assert watch["opening_net_usd"] == 250000
    assert watch["daily_pnl_usd"] == 5


def test_forward_gate_requires_a_month_and_positive_stress():
    from hl_quant.autopilot.portfolios.excess import score_excess as score_trial

    args = dict(max_drawdown_pct=0.45, stressed_excess=10)
    assert not score_trial([5] * 29, **args)["evidence_sufficient"]
    assert not score_trial([-1] * 29 + [500], **args)["evidence_sufficient"]
    assert not score_trial([5] * 30, max_drawdown_pct=0.8, stressed_excess=1)["evidence_sufficient"]
    assert not score_trial([5] * 30, max_drawdown_pct=0.2, stressed_excess=-1)["evidence_sufficient"]
    assert score_trial([5] * 30, **args)["evidence_sufficient"]


def test_scheduler_watch_only_runs_paper_allocator_without_notifications(tmp_path, monkeypatch):
    import httpx
    from hl_quant.autopilot import risk_budget
    from hl_quant.scheduler import WorkerScheduler, build_job_specs

    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    scheduler = WorkerScheduler(data_dir=tmp_path, jobs=[allocator], telegram_enabled=True)
    calls = []
    write_json_atomic(scheduler.paper_dir / "hl_autopilot/state.json", {
        "cta_state": {"positions_qty": {"xyz:CL": 1, "xyz:EUR": -3, "io:IDLE": 0}},
    })
    requests = []

    def fake_post(self, url, **kwargs):
        requests.append(kwargs["json"])
        result = {"xyz:CL": "67", "BTC": "1"} if kwargs["json"].get("dex") else {"BTC": "88"}
        return httpx.Response(200, json=result, request=httpx.Request("POST", url))

    def record(job, **kwargs):
        calls.append((job.name, kwargs))
        scheduler._stop_event.set()
        scheduler._risk_wakeup.set()

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    received = []

    def check(root, *, now_ms, mids):
        received.append(mids)
        return True

    monkeypatch.setattr(risk_budget, "check_paper_book", check)
    monkeypatch.setattr(scheduler, "run_job", record)
    scheduler._watch_paper_risk(allocator)
    assert calls == [("autopilot_allocator", {"quiet": True, "trigger": "risk_watch"})]
    assert requests == [{"type": "allMids"}, {"type": "allMids", "dex": "xyz"}]
    assert received == [{"BTC": 88, "xyz:CL": 67}]


def test_favorable_price_move_can_breach_coin_limit_before_child_tick(tmp_path):
    from hl_quant.api.app import collect_artifact_freshness
    from hl_quant.metrics import render_prometheus_metrics

    write_json_atomic(
        tmp_path / f"hl_{XS[0]}/state.json",
        {
            "equity_usd": 50000,
            # 1.92% of NAV in SOL; +10% crosses the production 2% coin limit (profile F).
            "positions": {"SOL": {"qty": 96, "last_mark_px": 100, "signed_notional_usd": 9600}},
        },
    )
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "last_tick_ms": T0,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "risk_telemetry": {"loss_budget": {"mode": "normal"}},
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )
    assert not check_paper_book(tmp_path, now_ms=T0 + 60000, mids={"SOL": 100}, policy=V1)
    assert check_paper_book(tmp_path, now_ms=T0 + 120000, mids={"SOL": 110}, policy=V1)
    metrics = render_prometheus_metrics(
        {}, data_root=tmp_path, now_utc=datetime.fromtimestamp((T0 + 120000) / 1000, tz=timezone.utc),
    )
    assert "hl_autopilot_daily_pnl_estimate_usd 480" in metrics
    assert "hl_autopilot_watch_has_mids 1" in metrics
    assert collect_artifact_freshness(tmp_path)["autopilot_watch"]["expected_sla_minutes"] == 5


def test_missing_mid_preserves_accepted_xs_valuation_and_rebases_on_new_child(tmp_path):
    directory = tmp_path / "hl_autopilot"
    path = tmp_path / f"hl_{XS[0]}/state.json"
    child = {
        "equity_usd": 50000,
        "last_tick_ms": T0,
        "positions": {
            "BTC": {"qty": 100, "last_mark_px": 100},
            "SOL": {"qty": 10, "last_mark_px": 10},
        },
    }
    write_json_atomic(path, child)
    write_json_atomic(
        directory / "state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 10000, RESERVE: 240000},
        },
    )

    def advance(hour, mids):
        market = {"closes": {"BTC": [100.0] * 75}, "mids": mids, "funding": {}}
        return run_autopilot_tick(
            data_root=tmp_path,
            now_ms=T0 + hour * 3600000,
            market_snapshot=market,
            risk_policy=PaperRiskPolicy(),
        )["state"]

    first = advance(1, {"BTC": 99})
    assert first["last_sleeve_equities"][XS[0]] == 49900
    check_paper_book(tmp_path, now_ms=T0 + 3700000, mids={})
    assert read_json_safe(directory / "risk_watch.json")["estimated_net_usd"] == pytest.approx(first["net_equity_usd"])
    assert advance(2, {})["last_sleeve_equities"][XS[0]] == 49900
    assert advance(3, {"SOL": 11})["last_sleeve_equities"][XS[0]] == 49910
    child.update(equity_usd=49810, last_tick_ms=T0 + 4 * 3600000)
    child["positions"]["BTC"]["last_mark_px"] = 98
    child["positions"]["SOL"]["last_mark_px"] = 11
    write_json_atomic(path, child)
    assert advance(4, {})["last_sleeve_equities"][XS[0]] == 49810
    assert advance(5, {"BTC": 98})["last_sleeve_equities"][XS[0]] == 49810


@pytest.mark.parametrize(("equity", "mode"), [(49300, "freeze"), (48800, "defensive")])
def test_scheduled_breach_blocks_new_cta_orders_before_turnover(tmp_path, monkeypatch, equity, mode):
    from hl_quant.autopilot import cta_tick

    original = cta_tick.compute_crisis_cta_weights

    def signal(*args, **kwargs):
        result = original(*args, **kwargs)
        result.update(
            weights={"BTC": 0.2, "SOL": 0.1},
            per_coin_turnover={"BTC": 0.1, "SOL": 0.1},
            turnover=0.2,
            gross_leverage=0.3,
            net_exposure=0.3,
            unchanged_coins=[],
        )
        return result

    monkeypatch.setattr(cta_tick, "compute_crisis_cta_weights", signal)
    write_json_atomic(tmp_path / f"hl_{XS[0]}/state.json", {"equity_usd": equity, "positions": {}})
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "sleeve_allocations_usd": {XS[0]: 25000, "crisis_cta": 10000, RESERVE: 215000},
            "last_sleeve_equities": {XS[0]: 50000},
            "cta_state": {"weights": {"BTC": 0.1}, "positions_qty": {"BTC": 10}, "last_closes": {"BTC": 100}},
        },
    )
    state = run_autopilot_tick(
        data_root=tmp_path,
        cfg=AutopilotConfig(cta_funding_cost_apr_pct=0.0, min_rebalance_interval_hours=48),
        now_ms=T0 + 3600000,
        risk_policy=PaperRiskPolicy(),
        market_snapshot={
            "closes": {"BTC": [100.0] * 75, "SOL": [10.0] * 75},
            "mids": {"BTC": 100.0, "SOL": 10.0},
            "funding": {},
        },
    )["state"]
    assert state["risk_telemetry"]["loss_budget"]["mode"] == mode
    cta = state["cta_state"]
    assert set(cta["positions_qty"]) == {"BTC"}
    assert 0 < cta["positions_qty"]["BTC"] <= 10
    assert cta["cum_turnover_cost_usd"] == 0.0


def test_risk_combines_builders_but_execution_preserves_contracts(tmp_path):
    from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd

    write_json_atomic(
        tmp_path / "hl_hip3_paper/state.json",
        {
            "equity_usd": 100000,
            "positions": {
                "NVDA": {
                    "short_symbol": "flx:NVDA",
                    "long_symbol": "xyz:NVDA",
                    "short_notional_usd": 10000,
                    "long_notional_usd": 10300,
                }
            },
        },
    )
    cta = {"weights": {"xyz:NVDA": 0.245}}
    held = {"crisis_cta": 0.04, "hip3_paper": 0.1, RESERVE: 0.86}
    budget = AllocationBudget.from_book(PaperRiskPolicy(), tmp_path, cta, "normal", 1, now_ms=T0)
    assert coin_weights(held, budget.exposures) == pytest.approx({"NVDA": 0.0101})
    assert budget.needs_reduction(held)
    assert coin_weights(budget.limit(held, held), budget.exposures)["NVDA"] <= 0.01
    execution, _ = extract_sleeve_exposures_per_usd(tmp_path, cta_state=cta)
    assert execution["crisis_cta"] == cta["weights"]
    assert execution["hip3_paper"] == pytest.approx({"flx:NVDA": -0.1, "xyz:NVDA": 0.103})


@pytest.mark.parametrize("historical_net_cost", [100.0, -25.0])
def test_legacy_cta_cost_survives_upgrade_without_counting_new_funding_as_fees(tmp_path, historical_net_cost):
    previous = {
        "weights": {"BTC": 0.1},
        "positions_qty": {"BTC": 10},
        "last_closes": {"BTC": 100},
        "cum_cost_usd": historical_net_cost,
    }
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "sleeve_allocations_usd": {"crisis_cta": 10000, RESERVE: 240000},
            "cta_state": previous,
        },
    )

    def payback_cost(cta):
        ap = {"cta_state": cta, "starting_capital_usd": 250000, "net_equity_usd": 250000}
        rows = build_payback_payload(tmp_path, overview={"autopilot": ap})["strategies"]
        return next(row["sunk_entry_fees_usd"] for row in rows if row["strategy_id"] == "autopilot")

    initial = payback_cost(previous)
    assert initial == max(0.0, historical_net_cost)
    for hour in (1, 2):
        state = run_autopilot_tick(
            data_root=tmp_path,
            cfg=AutopilotConfig(cta_turnover_cost_bps=5.0),
            now_ms=T0 + hour * 3600000,
            risk_policy=PaperRiskPolicy(),
            market_snapshot={"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {"BTC": 87.6}},
        )["state"]
        # Close a $1,000 leg once at 5 bps after $0.10 of funding.
        cta = state["cta_state"]
        assert cta["cum_turnover_cost_usd"] == pytest.approx(0.50)
        assert cta["cum_cost_usd"] == pytest.approx(historical_net_cost + 0.60)
        assert payback_cost(cta) == initial + 0.50
        assert cta["legacy_net_cost_usd"] == historical_net_cost


def test_watch_keeps_venue_prices_when_core_fails():
    import httpx
    from hl_quant.autopilot.market_data import fetch_mid_prices

    def respond(request):
        import json

        dex = json.loads(request.content).get("dex")
        if not dex:
            raise httpx.TimeoutException("simulated")
        if dex == "io":
            return httpx.Response(200, text="invalid")
        return httpx.Response(200, json={"xyz:CL": "61", "BTC": "9", "xyz:X": "NaN", "xyz:Y": -5})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        mids = fetch_mid_prices(client, "https://example.org/info", ["io", "xyz"], max_attempts=1)
    assert mids == {"xyz:CL": 61}


def test_minute_watch_carries_missing_prices_only_for_the_same_book(tmp_path):
    from hl_quant.metrics import render_prometheus_metrics

    directory = tmp_path / "hl_autopilot"
    path = tmp_path / f"hl_{XS[0]}/state.json"
    child = {"last_tick_ms": T0, "equity_usd": 50000, "positions": {"BTC": {"qty": 40, "last_mark_px": 100}}}
    state = {
        "last_tick_ms": T0, "net_equity_usd": 250000, "gross_equity_usd": 250000,
        "last_sleeve_equities": {XS[0]: 50000},
        "sleeve_allocations_usd": {XS[0]: 25000, "crisis_cta": 5000, RESERVE: 220000},
        "cta_state": {"positions_qty": {"xyz:CL": -20, "BTC": 2}, "last_closes": {"xyz:CL": 100, "BTC": 100}},
        "risk_telemetry": {"loss_budget": {"mode": "normal"}},
    }
    write_json_atomic(directory / "state.json", state)
    write_json_atomic(path, child)

    def observe(minute, mids):
        stamp = T0 + minute * 60000
        check_paper_book(tmp_path, now_ms=stamp, mids=mids, policy=V1)
        return read_watch(directory, state["last_tick_ms"], stamp)

    first = observe(1, {"BTC": 90, "xyz:CL": 115})
    assert first["quotes_received"] == first["quotes_required"] == 2
    # -0.208% of NAV: past the production freeze limit (0.2% under profile F).
    assert first["since_tick_usd"] == {XS[0]: -200, "crisis_cta": -320}
    assert first["budget"]["mode"] == "freeze"
    assert first["next_loss_buffer_usd"] == 480
    second = observe(2, {"ETH": 35})
    assert second["estimated_net_usd"] == first["estimated_net_usd"] == 249480
    assert second["quotes_received"] == 0
    assert second["urgent"]
    assert "hl_autopilot_watch_quotes_received 0" in render_prometheus_metrics(
        {}, data_root=tmp_path, now_utc=datetime.fromtimestamp((T0 + 120000) / 1000, tz=timezone.utc),
    )
    assert read_json_safe(directory / "state.json") == state
    child["last_tick_ms"] += 1
    write_json_atomic(path, child)
    third = observe(3, {})
    assert third["since_tick_usd"] == {XS[0]: 0, "crisis_cta": -320}
    state["last_tick_ms"] += 190000
    write_json_atomic(directory / "state.json", state)
    assert observe(4, {})["estimated_net_usd"] == 250000


def test_drawdown_can_bind_before_the_daily_limit():
    from hl_quant.autopilot.risk_budget import next_loss_buffer

    budget = loss_budget({"peak_net_usd": 251200}, now_ms=T0, prev_net=250000, marked_net=250000)
    assert next_loss_buffer(budget, 250000) == 56
    defensive = loss_budget(budget, now_ms=T0 + 1, prev_net=250000, marked_net=249940)
    assert next_loss_buffer(defensive, 249940) is None


def test_risk_budget_trim_does_not_restart_planned_rebalance_cooldown(tmp_path):
    # A favorable SOL move pushes the XS basket past the 1% NAV coin limit between planned rebalances.
    write_json_atomic(
        tmp_path / f"hl_{XS[0]}/state.json",
        {"equity_usd": 50000, "positions": {"SOL": {"qty": 48, "last_mark_px": 110, "signed_notional_usd": 5280}}},
    )
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "last_rebalance_ts_ms": T0,
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )
    state = run_autopilot_tick(
        data_root=tmp_path,
        cfg=AutopilotConfig(min_rebalance_interval_hours=12),
        now_ms=T0 + 3_600_000,
        risk_policy=PaperRiskPolicy(),
        market_snapshot={"closes": {"SOL": [110.0] * 75}, "mids": {"SOL": 110.0}, "funding": {}},
    )["state"]
    assert state["risk_telemetry"]["rebalance_reason"] == "paper_risk_budget"
    assert state["sleeve_allocations_usd"][XS[0]] < 25000
    assert state["last_rebalance_ms"] == T0
    assert state["last_rebalance_ts_ms"] == T0


def test_profile_f_doubles_every_binding_limit_of_b_together():
    """The owner approved twice B's risk on 2026-12-16. Caps without the loss budget would self-cancel."""
    b, f = PaperRiskPolicy(), DOUBLE_RISK
    for field in ("xs_cap", "cta_cap", "coin_cap", "freeze_loss", "defensive_loss", "defensive_drawdown"):
        assert getattr(f, field) == pytest.approx(2 * getattr(b, field)), field

    cfg = AutopilotConfig(max_directional_weight=0.05, max_xs_cluster_weight=0.15, sleeve_dd_warn_pct=2.0, sleeve_dd_stop_pct=4.0)
    # B can only tighten the allocator's own limits; F raises them to its caps.
    tight, wide = b.configure(cfg), f.configure(cfg)
    assert (tight.max_directional_weight, tight.max_xs_cluster_weight) == (0.05, 0.15)
    assert (wide.max_directional_weight, wide.max_xs_cluster_weight) == (0.10, 0.30)
    assert (tight.sleeve_dd_warn_pct, tight.sleeve_dd_stop_pct) == (2.0, 4.0)
    assert (wide.sleeve_dd_warn_pct, wide.sleeve_dd_stop_pct) == (4.0, 8.0)
    assert not wide.enable_portable_alpha_overlay

    # A -0.24% day (2026-12-07 was -0.21%, 12-10 -0.32%): defensive under B, only a freeze under F.
    def mode(policy: PaperRiskPolicy, net: float, peak: float = 250_000.0) -> str:
        return loss_budget({"peak_net_usd": peak}, now_ms=T0, prev_net=250_000.0, marked_net=net, policy=policy)["mode"]

    assert mode(b, 249_400) == "defensive"
    assert mode(f, 249_400) == "freeze"
    assert mode(f, 248_900) == "defensive"  # -0.44% intraday
    assert mode(f, 249_900, peak=252_700) == "defensive"  # 1.1% under the peak
    assert mode(f, 250_000, peak=252_200) == "normal"  # 0.87%: B would be defensive
    assert mode(b, 250_000, peak=252_200) == "defensive"
    budget = loss_budget({}, now_ms=T0, prev_net=250_000.0, marked_net=250_000.0, policy=f)
    assert next_loss_buffer(budget, 250_000.0, f) == pytest.approx(500.0)
    assert next_loss_buffer(budget, 250_000.0) == pytest.approx(250.0)


def test_profile_f_admits_twice_the_coin_delta_of_b():
    exposures = {XS[0]: {"BTC": 0.30}, XS[1]: {"ETH": 0.30}}
    proposed = {XS[0]: 0.10, XS[1]: 0.10, "crisis_cta": 0.12, RESERVE: 0.68}
    b = AllocationBudget(PaperRiskPolicy(), exposures, "normal", 1).limit(proposed, {})
    f = AllocationBudget(DOUBLE_RISK, exposures, "normal", 1).limit(proposed, {})
    assert coin_weights(b, exposures)["BTC"] == pytest.approx(0.0099)
    assert coin_weights(f, exposures)["BTC"] == pytest.approx(0.0198)
    assert f["crisis_cta"] == pytest.approx(0.099)
    assert b["crisis_cta"] == pytest.approx(0.0495)
    assert sum(f.values()) == pytest.approx(1.0)


def test_profile_n_keeps_the_neutral_book_of_f_and_drops_its_directional_risk():
    """2026-12-17: the owner wants a market-neutral fund. Crisis-CTA at 10% NAV held ~-4.6% NAV net short."""
    f, n = DOUBLE_RISK, NEUTRAL
    for field in ("xs_cap", "coin_cap", "freeze_loss", "defensive_loss", "defensive_drawdown", "sleeve_dd_scale"):
        assert getattr(n, field) == getattr(f, field), field
    assert (n.cta_cap, n.net_delta_cap, n.cta_below_reserve_exit) == (0.02, 0.02, True)
    # Every other profile keeps its behaviour: no net-delta limit, no CTA exit.
    assert (f.net_delta_cap, f.cta_below_reserve_exit) == (0.0, False)
    assert (PaperRiskPolicy().net_delta_cap, PaperRiskPolicy().cta_below_reserve_exit) == (0.0, False)
    cfg = n.configure(AutopilotConfig(max_directional_weight=0.05, min_crisis_cta_floor_weight=0.03, max_xs_cluster_weight=0.15))
    assert (cfg.max_directional_weight, cfg.min_crisis_cta_floor_weight, cfg.max_xs_cluster_weight) == (0.02, 0.02, 0.30)
    proposed = {"crisis_cta": 0.10, RESERVE: 0.90}
    assert AllocationBudget(n, {}, "normal", 1).limit(proposed, {})["crisis_cta"] == pytest.approx(0.0198)


def test_net_delta_limit_cuts_only_the_sleeves_that_add_to_it():
    # A short CTA within every coin limit still adds up to a -3.6% NAV market bet.
    exposures = {"crisis_cta": {"BTC": -0.6, "ETH": -0.6, "SOL": -0.6}, XS[1]: {"DOGE": 0.05}}
    proposed = {"crisis_cta": 0.02, XS[1]: 0.10, RESERVE: 0.88}
    f = AllocationBudget(DOUBLE_RISK, exposures, "normal", 1)
    n = AllocationBudget(NEUTRAL, exposures, "normal", 1)
    assert f.net_delta(f.limit(proposed, {})) == pytest.approx(-0.031)
    limited = n.limit(proposed, {})
    assert n.net_delta(limited) == pytest.approx(-0.0198)
    # The long basket offsets the net delta, so it keeps its weight; the reserve takes the cut.
    assert limited[XS[1]] == pytest.approx(0.10)
    assert limited["crisis_cta"] == pytest.approx(0.02 * (1 - (0.031 - 0.0198) / 0.036))
    assert sum(limited.values()) == pytest.approx(1.0)
    assert n.needs_reduction(proposed) and not n.needs_reduction(limited)
    # The limit follows the share of NAV the book runs on, like the coin limit.
    half = AllocationBudget(NEUTRAL, exposures, "normal", 0.5)
    assert half.net_delta(half.limit(proposed, {})) == pytest.approx(-0.0099)


def test_net_delta_and_coin_limits_hold_together():
    # Cutting the short CTA uncovers XS's long BTC; both limits must hold after the last pass.
    exposures = {"crisis_cta": {"BTC": -1.0, "ETH": -1.0}, XS[0]: {"BTC": 0.3, "SOL": -0.1}}
    proposed = {"crisis_cta": 0.02, XS[0]: 0.10, RESERVE: 0.88}
    budget = AllocationBudget(NEUTRAL, exposures, "normal", 1)
    limited = budget.limit(proposed, {})
    delta = coin_weights(limited, exposures)
    assert max(map(abs, delta.values())) <= 0.02 + 1e-9
    assert abs(budget.net_delta(limited)) <= 0.02 + 1e-9
    assert sum(limited.values()) == pytest.approx(1.0)


def test_crisis_cta_below_tier0_gets_the_carry_below_reserve_cap():
    from hl_quant.autopilot.caps import below_reserve_directional_cap

    cfg = AutopilotConfig(below_reserve_min_track_days=10.0, below_reserve_weight_cap=0.01)

    def sleeves(daily_ret: float, days: int = 20, **tier0) -> dict:
        return {
            "tier0_lending_reserve": {"apr_pct": 7.0, **tier0},
            "crisis_cta": {"returns": [daily_ret] * days, "returns_dt_hours": [24.0] * days},
        }

    assert below_reserve_directional_cap(sleeves(-0.001), cfg=cfg) == 0.01
    # A track above Tier-0, a short track or a blocked reserve leave the cap alone.
    assert below_reserve_directional_cap(sleeves(0.001), cfg=cfg) is None
    assert below_reserve_directional_cap(sleeves(-0.001, days=5), cfg=cfg) is None
    assert below_reserve_directional_cap(sleeves(-0.001, reserve_blocked=True), cfg=cfg) is None
    assert below_reserve_directional_cap(sleeves(-0.001), cfg=AutopilotConfig(below_reserve_min_track_days=0.0)) is None


@pytest.mark.parametrize("exit_on", [True, False])
def test_cta_below_reserve_exit_reaches_the_breach_check_and_the_book(tmp_path, monkeypatch, exit_on):
    """One effective directional cap for targets, the CTA breach check and execution."""
    from dataclasses import replace

    import hl_quant.autopilot.allocation_targets as targets

    monkeypatch.setattr(targets, "below_reserve_directional_cap", lambda sleeves, *, cfg: 0.01)
    directory = tmp_path / "hl_autopilot"
    write_json_atomic(
        directory / "state.json",
        {
            "starting_capital_usd": 100_000.0, "gross_equity_usd": 100_000.0, "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0, "hwm_net_share_price": 1.0,
            "last_tick_ms": T0, "last_rebalance_ms": T0,
            "sleeve_allocations_usd": {"crisis_cta": 2_000.0, RESERVE: 98_000.0},
            "actual_weights": {"crisis_cta": 0.02, RESERVE: 0.98},
            "target_weights": {"crisis_cta": 0.02, RESERVE: 0.98},
            "cta_state": {"weights": {"TAO": -0.4}, "last_closes": {"TAO": 300.0}},
        },
    )
    state = run_autopilot_tick(
        data_root=tmp_path,
        cfg=AutopilotConfig(),
        now_ms=T0 + 4 * 3_600_000,
        risk_policy=replace(NEUTRAL, cta_below_reserve_exit=exit_on),
        market_snapshot={"closes": {"TAO": [300.0] * 75}, "mids": {"TAO": 300.0}, "funding": {}},
    )["state"]
    budget = state["risk_telemetry"]["loss_budget"]
    assert budget["net_delta_limit_pct"] == 2.0
    if exit_on:
        assert budget["cta_limit_pct"] == 1.0
        assert state["sleeve_allocations_usd"]["crisis_cta"] <= 1_000.0
    else:
        assert budget["cta_limit_pct"] == 2.0
        assert state["sleeve_allocations_usd"]["crisis_cta"] == pytest.approx(2_000.0, abs=5.0)


# Portfolio V1 (2026-12-17): the owner moved the fund to fixed weights for a neutral book and steady income.
V1_WEIGHTS = {
    "hyperevm_yield_stack": 0.45,
    RESERVE: 0.15,
    "cex_dex_paper": 0.20,
    "micro_alpha_paper": 0.05,
    "xs_funding_vr_paper": 0.07,
    "xs_funding_shock_paper": 0.04,
    "xs_clv_pressure_paper": 0.04,
}


def test_v1_is_the_live_policy_and_keeps_every_limit_of_n():
    # Live fund file (config/portfolios/autopilot.yaml) runs graduation-gated v5_live_graduated; V1 preset keeps N's limits.
    from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy

    live = primary_policy()
    assert isinstance(live, VolTargetSharpePolicy) and live.name == "v5_live_graduated"
    assert dict(live.core) == {"hyperevm_yield_stack": 0.40}
    assert live.reserve_floor == pytest.approx(0.05)
    assert live.active_budget == pytest.approx(0.55)
    assert live.allow_shadow_sleeves is False
    assert live.portable_alpha_overlay_cap == 0.0
    assert V1.portable_alpha_overlay_cap == 0.0
    assert isinstance(V1, FixedTargetPolicy) and V1.name == "fixed_v1"
    assert V1.target_map() == V1_WEIGHTS
    assert sum(V1_WEIGHTS.values()) == pytest.approx(1.0)
    assert V1_WEIGHTS[RESERVE] + V1_WEIGHTS["hyperevm_yield_stack"] == pytest.approx(0.60)
    assert sum(V1_WEIGHTS.get(k, 0.0) for k in XS) == pytest.approx(0.15)
    # CLV and promoted_alpha_pool_paper are admitted XS sleeves: marked, limited by xs_cap, cut in defensive mode.
    assert "xs_clv_pressure_paper" in XS and "xs_clv_pressure_paper" not in QUARANTINE
    assert "promoted_alpha_pool_paper" in XS and "promoted_alpha_pool_paper" not in QUARANTINE
    for field in vars(NEUTRAL):
        assert getattr(V1, field) == getattr(NEUTRAL, field), field


def test_v1_configure_fixes_the_sleeve_caps_and_drops_the_model_smoothing():
    base = AutopilotConfig(
        target_weight_ewma_alpha=0.25,
        max_rebalance_payback_days=2.8,
        min_rebalance_gain_to_cost_ratio=2.0,
        max_yield_stack_weight=0.50,
        max_directional_weight=0.05,
        max_xs_cluster_weight=0.15,
    )
    cfg = V1.configure(base)
    assert dict(cfg.fixed_sleeve_caps) == {
        k: v for k, v in V1_WEIGHTS.items() if k not in (RESERVE, "hyperevm_yield_stack")
    }
    assert (cfg.target_weight_ewma_alpha, cfg.max_rebalance_payback_days, cfg.min_rebalance_gain_to_cost_ratio) == (
        1.0, 0.0, 0.0,
    )
    assert cfg.max_yield_stack_weight == 0.45
    # N's limits still reach the allocator.
    assert (cfg.max_directional_weight, cfg.max_xs_cluster_weight) == (0.02, 0.30)
    # A stack switched off by the deployment stays off.
    assert V1.configure(AutopilotConfig(max_yield_stack_weight=0.0)).max_yield_stack_weight == 0.0


def test_fixed_caps_replace_model_caps_but_the_drawdown_brake_still_cuts():
    from hl_quant.autopilot.caps import _compute_sleeve_hard_cap, _enforce_post_ewma_hard_caps

    cfg = V1.configure(AutopilotConfig(enforce_readiness_caps=True, micro_alpha_unproven_cap_weight=0.03))

    def cap(name: str, **info) -> float:
        return _compute_sleeve_hard_cap(
            name, {name: info}, cfg=cfg, internal_hlp_share=0.0, sa_confirmed=False, ma_confirmed=False
        )

    # Observation readiness and the unproven Micro-Alpha cap would zero or trim these under N.
    assert cap("xs_clv_pressure_paper", readiness_tier="observation") == 0.04
    assert cap("micro_alpha_paper") == 0.05
    warn, stop = cfg.sleeve_dd_warn_pct, cfg.sleeve_dd_stop_pct
    assert cap("cex_dex_paper", trailing_dd_pct=warn) == pytest.approx(0.10)
    assert cap("cex_dex_paper", trailing_dd_pct=stop) == 0.0
    # Sleeves outside V1 keep the model's own caps.
    assert cap("xs_session_vol_paper", readiness_tier="observation") == 0.0
    # The CUSUM brake no longer scales a V1 sleeve; the excess of a sleeve above its cap goes to Tier-0.
    out = _enforce_post_ewma_hard_caps(
        {"xs_funding_shock_paper": 0.04, "xs_session_vol_paper": 0.02, RESERVE: 0.94},
        {"xs_session_vol_paper": {"readiness_tier": "observation"}},
        cfg=cfg,
        internal_hlp_share=0.0,
        cusum_budget_scales={"xs_funding_shock_paper": 0.1, "xs_session_vol_paper": 0.5},
    )
    assert out["xs_funding_shock_paper"] == 0.04
    assert out["xs_session_vol_paper"] == 0.0
    assert out[RESERVE] == pytest.approx(0.96)


def test_fixed_policy_zeroes_other_sleeves_and_parks_a_missing_book_in_tier0():
    policy = FixedTargetPolicy(targets=(("cex_dex_paper", 0.2), ("micro_alpha_paper", 0.05), (RESERVE, 0.75)))
    base = {"cex_dex_paper": 0.1, "crisis_cta": 0.05, "hip3_paper": 0.02, RESERVE: 0.83}
    weights, record = policy.allocate({"cex_dex_paper": {"active": True}}, base, tier0_apr_pct=7.0)
    assert weights == {"cex_dex_paper": 0.2, "micro_alpha_paper": 0.0, "crisis_cta": 0.0, "hip3_paper": 0.0, RESERVE: 0.8}
    assert record["inactive_to_tier0"] == ["micro_alpha_paper"]


def _v1_sleeves() -> dict:
    def book(equity: float, daily: float = 0.0001, **extra) -> dict:
        return {
            "active": True, "equity_usd": equity, "starting_capital_usd": equity, "apr_pct": 5.0,
            "returns": [daily] * 30, "returns_dt_hours": [24.0] * 30, "trailing_dd_pct": 0.0, **extra,
        }

    return {
        RESERVE: {
            "active": True, "apr_pct": 7.12, "yield_stack_healthy": True, "yield_stack_apr_pct": 11.43,
            "yield_stack_protocol_aprs": {"felix": 12.0, "hyperlend": 11.5, "hypurrfi": 11.2, "morpho": 10.8},
        },
        "cex_dex_paper": book(100_000.0),
        "micro_alpha_paper": book(100_000.0),
        "hip3_paper": book(100_000.0),
        "xs_funding_vr_paper": book(50_000.0),
        # Funding-Shock bleeds into CUSUM quarantine and CLV is still in observation: V1 funds both anyway.
        "xs_funding_shock_paper": book(50_000.0, daily=-0.002),
        "xs_clv_pressure_paper": book(50_000.0, readiness_tier="observation"),
    }


def test_v1_reaches_its_weights_from_the_live_book_in_two_rebalances(tmp_path, monkeypatch):
    """From the 2026-12-17 book under N: one step-clamped rebalance, then the rest after the cooldown."""
    import json

    import hl_quant.autopilot.tick as tick
    from hl_quant.autopilot.reserve_guard import ReserveGuard

    monkeypatch.setattr(tick, "reserve_guard", lambda root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    hour = 3_600_000
    nav = 250_000.0
    held = {
        "hyperevm_yield_stack": 0.50, RESERVE: 0.3010, "xs_funding_vr_paper": 0.0876, "cex_dex_paper": 0.0815,
        "xs_funding_shock_paper": 0.0053, "micro_alpha_paper": 0.0047, "hip3_paper": 0.01, "crisis_cta": 0.01,
    }
    for name in XS:
        write_json_atomic(tmp_path / f"hl_{name}/state.json", {"equity_usd": 50_000, "positions": {}, "last_tick_ms": T0})
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "starting_capital_usd": nav, "gross_equity_usd": nav, "net_equity_usd": nav,
            "pre_perf_net_equity_usd": nav, "hwm_net_share_price": 1.0,
            "last_tick_ms": T0, "last_rebalance_ms": T0 - 6 * hour,
            "sleeve_allocations_usd": {k: v * nav for k, v in held.items()},
            "actual_weights": held, "target_weights": held,
            "last_sleeve_equities": {
                "cex_dex_paper": 100_000.0, "micro_alpha_paper": 100_000.0, "hip3_paper": 100_000.0,
                "xs_funding_vr_paper": 50_000.0, "xs_funding_shock_paper": 50_000.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    # The production limits on rebalancing (config/strategies/autopilot.yaml).
    cfg = AutopilotConfig(
        rebalance_deadband_pct=5.0, rebalance_l1_deadband_pct=10.0, min_rebalance_interval_hours=12.0,
        max_rebalance_step_weight=0.06, reserve_to_alpha_deadband_pct=3.0, target_weight_ewma_alpha=0.25,
        max_tier0_reserve_weight=0.15, max_yield_stack_weight=0.50, max_single_protocol_yield_stack_weight=0.15,
        min_lookthrough_tier0_weight=0.15, max_xs_clv_pressure_weight=0.0, micro_alpha_unproven_cap_weight=0.03,
        max_xs_cluster_weight=0.15, enable_cusum_alpha_brake=True, enforce_readiness_caps=True,
        min_rebalance_gain_to_cost_ratio=2.0, max_rebalance_payback_days=2.8, cta_funding_cost_apr_pct=0.0,
    )
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}

    def tick_at(hours: int) -> dict:
        state = run_autopilot_tick(
            data_root=tmp_path, cfg=cfg, now_ms=T0 + hours * hour, risk_policy=V1,
            market_snapshot=market, sleeve_snapshot=json.loads(json.dumps(_v1_sleeves())),
        )["state"]
        total = sum(state["sleeve_allocations_usd"].values())
        return {k: v / total for k, v in state["sleeve_allocations_usd"].items() if v > 1.0} | {"_state": state}

    first = tick_at(12)
    state = first.pop("_state")
    assert state["rebalances_count"] == 1
    # CEX x DEX moves one 6% step; every other sleeve reaches V1 at once, HIP-3 and Crisis-CTA close.
    assert first["cex_dex_paper"] == pytest.approx(0.1415, abs=1e-3)
    for key in ("hyperevm_yield_stack", "micro_alpha_paper", *XS):
        assert first.get(key, 0.0) == pytest.approx(V1_WEIGHTS.get(key, 0.0), abs=1e-3), key
    assert "hip3_paper" not in first and "crisis_cta" not in first
    assert first[RESERVE] == pytest.approx(0.2085, abs=1e-3)
    assert state["risk_telemetry"]["cusum_decay_brake"]["released_by_fixed_profile"] == {"xs_funding_shock_paper": 0.1}
    # Inside the 12h cooldown nothing moves; after it the second rebalance completes V1.
    assert tick_at(18).pop("_state")["rebalances_count"] == 1
    second = tick_at(25)
    assert second.pop("_state")["rebalances_count"] == 2
    assert second == pytest.approx(V1_WEIGHTS, abs=1e-3)


def test_check_paper_book_overlay_urgency_respects_policy_cap(tmp_path):
    """V3 overlay inside its cap in normal mode must not trigger urgent ticks every minute."""
    from hl_quant.autopilot.reserve_guard import QUOTE_FILE

    nav = 250_000.0
    v3 = FixedTargetPolicy(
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
            ("hyperevm_yield_stack", 0.40),
            (RESERVE, 0.05),
            ("cex_dex_paper", 0.15),
            ("micro_alpha_paper", 0.05),
            ("promoted_alpha_pool_paper", 0.35),
        ),
        name="fixed_v3",
    )
    now = T0 + 60_000
    write_json_atomic(tmp_path / QUOTE_FILE, {"observed_ms": now, "deviation_bps": 2.0})
    write_json_atomic(tmp_path / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now})
    write_json_atomic(tmp_path / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": now}})

    def write_state(overlay_usd: float, mode: str = "normal", sleeve: str = "cex_dex_paper") -> None:
        write_json_atomic(
            tmp_path / "hl_autopilot/state.json",
            {
                "last_tick_ms": T0,
                "gross_equity_usd": nav,
                "net_equity_usd": nav,
                "sleeve_allocations_usd": {
                    "hyperevm_yield_stack": nav * 0.40,
                    RESERVE: nav * 0.05,
                    "cex_dex_paper": nav * 0.15,
                    "micro_alpha_paper": nav * 0.05,
                    "promoted_alpha_pool_paper": nav * 0.35,
                },
                "last_sleeve_equities": {},
                "portable_alpha_overlay_usd": {sleeve: overlay_usd} if overlay_usd > 0 else {},
                "risk_telemetry": {
                    "loss_budget": {
                        "day_utc": T0 // DAY_MS,
                        "opening_net_usd": nav,
                        "peak_net_usd": nav,
                        "daily_pnl_usd": 0.0,
                        "drawdown_pct": 0.0,
                        "mode": mode,
                    },
                    "reserve_guard": {"blocked": False, "reason": "ok"},
                },
            },
        )

    # Normal mode, ~11% overlay (< 15% cap) -> NOT urgent.
    write_state(28_000.0, mode="normal")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=v3) is False

    # Normal mode, ~18% overlay (> 15% cap) -> urgent.
    write_state(45_000.0, mode="normal")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=v3) is True

    # A tick sizes the overlay to 99% of a limit, so noise crosses it: 45.5% of XS under a 45% cap waits for the hour, 46.5% not.
    write_state(nav * 0.105, sleeve="promoted_alpha_pool_paper")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=v3) is False
    write_state(nav * 0.115, sleeve="promoted_alpha_pool_paper")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=v3) is True

    # Freeze/defensive mode with active overlay -> urgent.
    write_state(28_000.0, mode="freeze")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=v3) is True

    # Policy disallowing overlay (cap=0) with active overlay -> urgent.
    write_state(28_000.0, mode="normal")
    assert check_paper_book(tmp_path, now_ms=now, mids={}, policy=V1) is True


def test_paid_yield_stack_non_policy_exit_blocked_by_payback_guard(tmp_path, monkeypatch):
    """FixedTargetPolicy still blocks paid non-policy Yield Stack exits with negative/long payback,
    while allowing explicit policy target cuts."""
    import json

    import hl_quant.autopilot.tick as tick
    from hl_quant.autopilot.reserve_guard import ReserveGuard

    monkeypatch.setattr(tick, "reserve_guard", lambda root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    hour = 3_600_000
    nav = 250_000.0
    v3 = FixedTargetPolicy(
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
            ("hyperevm_yield_stack", 0.40),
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
        yield_stack_switch_payback_days=14.0,
        yield_stack_min_apr_pct=8.0,
        enable_dynamic_reserve_yield_floor=True,
        min_rebalance_interval_hours=2.0,
        max_rebalance_step_weight=0.20,
    )
    held = {
        "hyperevm_yield_stack": 0.40,
        RESERVE: 0.05,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.35,
    }
    write_json_atomic(
        tmp_path / "hl_promoted_alpha_pool_paper/state.json",
        {"equity_usd": 100_000.0, "positions": {}, "last_tick_ms": T0},
    )
    write_json_atomic(
        tmp_path / "hl_autopilot/state.json",
        {
            "starting_capital_usd": nav,
            "gross_equity_usd": nav,
            "net_equity_usd": nav,
            "pre_perf_net_equity_usd": nav,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0 - 48 * hour,
            "sleeve_allocations_usd": {k: v * nav for k, v in held.items()},
            "actual_weights": held,
            "target_weights": held,
            "last_sleeve_equities": {
                "cex_dex_paper": 100_000.0,
                "micro_alpha_paper": 100_000.0,
                "promoted_alpha_pool_paper": 100_000.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    unhealthy_ys = {
        RESERVE: {
            "active": True,
            "apr_pct": 7.21,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 7.0,
            "yield_stack_protocol_aprs": {"axis": 7.0},
        },
        "cex_dex_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
        "micro_alpha_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
        "promoted_alpha_pool_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "apr_pct": 12.0},
    }

    # Transient unhealthy YS tries to liquidate 0.40 -> 0.0 into Tier-0 (negative/long payback) -> blocked!
    s_blocked = run_autopilot_tick(
        data_root=tmp_path,
        cfg=cfg,
        now_ms=T0 + 4 * hour,
        risk_policy=v3,
        market_snapshot=market,
        sleeve_snapshot=json.loads(json.dumps(unhealthy_ys)),
    )["state"]
    assert s_blocked["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.40, abs=1e-3)
    assert s_blocked["risk_telemetry"]["rebalance_skip_reason"] == "payback_hurdle_failed"
    assert s_blocked["cum_rebalance_cost_usd"] == 0.0

    # Explicit policy cut (target 0.40 -> 0.0) executes immediately.
    cut_policy = FixedTargetPolicy(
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
            (RESERVE, 0.45),
            ("cex_dex_paper", 0.15),
            ("micro_alpha_paper", 0.05),
            ("promoted_alpha_pool_paper", 0.35),
        ),
        name="fixed_cut_ys",
    )
    s_cut = run_autopilot_tick(
        data_root=tmp_path,
        cfg=cfg,
        now_ms=T0 + 5 * hour,
        risk_policy=cut_policy,
        market_snapshot=market,
        sleeve_snapshot=json.loads(json.dumps(unhealthy_ys)),
    )["state"]
    assert s_cut["actual_weights"]["hyperevm_yield_stack"] == 0.0
    assert s_cut["cum_rebalance_cost_usd"] > 0.0


def test_yield_stack_24h_anti_ping_pong_blocks_buy_then_sell_but_allows_reentry_after_6h(tmp_path, monkeypatch):
    """After buying Yield Stack, a paid sale is blocked for 24h; after selling, re-entry is allowed after 6h."""
    import json

    import hl_quant.autopilot.tick as tick
    from hl_quant.autopilot.reserve_guard import ReserveGuard

    monkeypatch.setattr(tick, "reserve_guard", lambda root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    hour = 3_600_000
    nav = 250_000.0
    cfg = AutopilotConfig(
        max_yield_stack_weight=0.55,
        max_single_protocol_yield_stack_weight=0.18,
        min_tier0_reserve_weight=0.05,
        min_lookthrough_tier0_weight=0.05,
        yield_stack_rebalance_cost_bps=15.0,
        min_rebalance_interval_hours=2.0,
        max_rebalance_step_weight=0.20,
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
    buy_policy = FixedTargetPolicy(
        xs_cap=0.45, cta_cap=0.02, coin_cap=0.035, override_config_caps=True, portable_alpha_overlay_cap=0.15,
        targets=(("hyperevm_yield_stack", 0.40), (RESERVE, 0.05), ("cex_dex_paper", 0.15), ("micro_alpha_paper", 0.05), ("promoted_alpha_pool_paper", 0.35)),
        name="fixed_v3",
    )
    sell_policy = FixedTargetPolicy(
        xs_cap=0.45, cta_cap=0.02, coin_cap=0.035, override_config_caps=True, portable_alpha_overlay_cap=0.15,
        targets=((RESERVE, 0.45), ("cex_dex_paper", 0.15), ("micro_alpha_paper", 0.05), ("promoted_alpha_pool_paper", 0.35)),
        name="fixed_no_ys",
    )

    # Case A: bought Yield Stack 8h ago -> reversing to sell is blocked until 24h.
    d_sell = tmp_path / "buy_then_sell"
    write_json_atomic(
        d_sell / "hl_promoted_alpha_pool_paper/state.json",
        {"equity_usd": 100_000.0, "positions": {}, "last_tick_ms": T0 + 7 * hour},
    )
    write_json_atomic(
        d_sell / "hl_autopilot/state.json",
        {
            "starting_capital_usd": nav, "gross_equity_usd": nav, "net_equity_usd": nav,
            "pre_perf_net_equity_usd": nav, "hwm_net_share_price": 1.0,
            "last_tick_ms": T0 + 7 * hour, "last_rebalance_ms": T0,
            "last_rebalance_deltas": {"hyperevm_yield_stack": 0.40, RESERVE: -0.40},
            "sleeve_allocations_usd": {
                "hyperevm_yield_stack": nav * 0.40, RESERVE: nav * 0.05,
                "cex_dex_paper": nav * 0.15, "micro_alpha_paper": nav * 0.05, "promoted_alpha_pool_paper": nav * 0.35,
            },
            "actual_weights": {
                "hyperevm_yield_stack": 0.40, RESERVE: 0.05,
                "cex_dex_paper": 0.15, "micro_alpha_paper": 0.05, "promoted_alpha_pool_paper": 0.35,
            },
            "target_weights": {
                "hyperevm_yield_stack": 0.40, RESERVE: 0.05,
                "cex_dex_paper": 0.15, "micro_alpha_paper": 0.05, "promoted_alpha_pool_paper": 0.35,
            },
            "last_sleeve_equities": {"cex_dex_paper": 100_000.0, "micro_alpha_paper": 100_000.0, "promoted_alpha_pool_paper": 100_000.0},
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    s_blocked = run_autopilot_tick(
        data_root=d_sell, cfg=cfg, now_ms=T0 + 8 * hour, risk_policy=sell_policy,
        market_snapshot=market, sleeve_snapshot=json.loads(json.dumps(sleeves)),
    )["state"]
    assert s_blocked["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"
    assert s_blocked["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.40, abs=1e-3)

    # Case B: sold Yield Stack 7h ago -> re-entering Yield Stack is allowed after 6h.
    d_buy = tmp_path / "sell_then_buy"
    write_json_atomic(
        d_buy / "hl_promoted_alpha_pool_paper/state.json",
        {"equity_usd": 100_000.0, "positions": {}, "last_tick_ms": T0 + 6 * hour},
    )
    write_json_atomic(
        d_buy / "hl_autopilot/state.json",
        {
            "starting_capital_usd": nav, "gross_equity_usd": nav, "net_equity_usd": nav,
            "pre_perf_net_equity_usd": nav, "hwm_net_share_price": 1.0,
            "last_tick_ms": T0 + 6 * hour, "last_rebalance_ms": T0,
            "last_rebalance_deltas": {"hyperevm_yield_stack": -0.40, RESERVE: 0.40},
            "sleeve_allocations_usd": {
                "hyperevm_yield_stack": 0.0, RESERVE: nav * 0.45,
                "cex_dex_paper": nav * 0.15, "micro_alpha_paper": nav * 0.05, "promoted_alpha_pool_paper": nav * 0.35,
            },
            "actual_weights": {
                "hyperevm_yield_stack": 0.0, RESERVE: 0.45,
                "cex_dex_paper": 0.15, "micro_alpha_paper": 0.05, "promoted_alpha_pool_paper": 0.35,
            },
            "target_weights": {
                "hyperevm_yield_stack": 0.0, RESERVE: 0.45,
                "cex_dex_paper": 0.15, "micro_alpha_paper": 0.05, "promoted_alpha_pool_paper": 0.35,
            },
            "last_sleeve_equities": {"cex_dex_paper": 100_000.0, "micro_alpha_paper": 100_000.0, "promoted_alpha_pool_paper": 100_000.0},
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    s_reenter = run_autopilot_tick(
        data_root=d_buy, cfg=cfg, now_ms=T0 + 7 * hour, risk_policy=buy_policy,
        market_snapshot=market, sleeve_snapshot=json.loads(json.dumps(sleeves)),
    )["state"]
    assert s_reenter["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.40, abs=1e-3)


def test_overlay_scale_counts_the_overlay_in_coin_net_delta_and_xs_limits():
    policy = PaperRiskPolicy(xs_cap=0.55, coin_cap=0.035, net_delta_cap=0.03, override_config_caps=True)
    exposures = {
        "xs_funding_shock_paper": {"ONDO": -0.12, "BTC": 0.12},
        "xs_funding_vr_paper": {"ONDO": -0.08, "ETH": 0.08},
    }
    budget = AllocationBudget(policy, exposures, "normal", 1)
    held = {"xs_funding_shock_paper": 0.16, "xs_funding_vr_paper": 0.14, RESERVE: 0.70}
    overlay = {"xs_funding_shock_paper": 0.12, "xs_funding_vr_paper": 0.12}
    assert budget.limit(held, held) == pytest.approx(held)  # the funded book alone is inside every limit

    scale = budget.overlay_scale(held, overlay)
    assert 0.0 < scale < 1.0
    both = {k: held.get(k, 0.0) + scale * overlay.get(k, 0.0) for k in held}
    ondo = sum(both[k] * legs["ONDO"] for k, legs in exposures.items())
    assert 0.99 * 0.035 - 1e-3 < abs(ondo) <= 0.035

    # Inside the limits the overlay is left alone; an overlay leg that offsets the book is not cut.
    assert budget.overlay_scale(held, {"xs_funding_shock_paper": 0.01}) == 1.0
    offset = AllocationBudget(policy, {"cex_dex_paper": {"ONDO": 0.12, "BTC": -0.12}, **exposures}, "normal", 1)
    assert offset.overlay_scale(held, {"cex_dex_paper": 0.10}) == 1.0
    # No room left on the coin: no overlay at all.
    full = {"xs_funding_shock_paper": 0.30, RESERVE: 0.70}
    assert budget.overlay_scale(full, {"xs_funding_shock_paper": 0.05}) == 0.0
    # The XS cluster cap covers funded and overlay weight together.
    flat = AllocationBudget(policy, {}, "normal", 1)
    assert flat.overlay_scale({"xs_funding_vr_paper": 0.50}, {"xs_funding_vr_paper": 0.10}) == pytest.approx(0.495)
    # Net delta: many small same-sign legs, each inside the coin cap.
    many = {"cex_dex_paper": {f"C{i}": 0.02 for i in range(10)}}
    net = AllocationBudget(policy, many, "normal", 1)
    assert net.overlay_scale({"cex_dex_paper": 0.10}, {"cex_dex_paper": 0.10}) == pytest.approx(0.495)


def test_coin_cap_headroom_095_leaves_buffer_against_small_moves():
    from dataclasses import replace

    policy = replace(NEUTRAL, coin_cap=0.035, coin_cap_headroom=0.95)
    exposures = {"xs_funding_shock_paper": {"ONDO": 0.40, "BTC": -0.40}}
    budget = AllocationBudget(policy, exposures, "normal", 1.0)
    proposed = {"xs_funding_shock_paper": 0.10, RESERVE: 0.90}
    trimmed = budget.limit(proposed, {})
    assert coin_weights(trimmed, exposures)["ONDO"] == pytest.approx(0.95 * 0.035)
    # A subsequent +3% move on the coin still fits inside the cap without triggering another trim.
    drifted_exposures = {"xs_funding_shock_paper": {"ONDO": 0.40 * 1.03, "BTC": -0.40}}
    assert not AllocationBudget(policy, drifted_exposures, "normal", 1.0).needs_reduction(trimmed)
    # Default 0.99 headroom stays omitted from epoch_fields so existing profiles keep their config hash.
    assert "coin_cap_headroom" not in NEUTRAL.epoch_fields()
    assert policy.epoch_fields()["coin_cap_headroom"] == 0.95


def test_xs_payback_alignment_uses_full_returns_shrunk_mean():
    from hl_quant.autopilot.expected_returns import compute_rebalance_expected_daily_carry_usd

    cfg = AutopilotConfig(payback_mean_shrink_days=21.0, payback_xs_lookback_days=45)
    sleeves = {
        "xs_funding_shock_paper": {
            # Short negative current epoch vs strong full track
            "returns": [-0.002] * 5,
            "returns_dt_hours": [24.0] * 5,
            "full_returns": [0.005] * 20,
            "full_returns_dt_hours": [24.0] * 20,
            "reserve_apr_pct": 7.0,
        },
        RESERVE: {"apr_pct": 7.0},
    }
    daily, _diag = compute_rebalance_expected_daily_carry_usd(
        {RESERVE: 1.0, "xs_funding_shock_paper": 0.0},
        {RESERVE: 0.9, "xs_funding_shock_paper": 0.1},
        sleeves,
        gross_equity_usd=100_000.0,
        cfg=cfg,
        tier0_apr_pct=7.0,
    )
    assert daily > 0.0


def test_xs_to_xs_rotation_symmetric_uncertainty_and_telemetry_match():
    from hl_quant.autopilot.expected_returns import (
        compute_rebalance_expected_daily_carry_usd,
        explain_sleeve_expected_apr_pct,
    )

    cfg = AutopilotConfig(
        payback_mean_shrink_days=21.0,
        payback_xs_lookback_days=45,
        enable_uncertainty_adjusted_payback=True,
        payback_uncertainty_z=1.0,
        payback_min_eff_days=14.0,
    )
    # Both sleeves exceed 45% raw mean, but CLV has much lower vol than funding_shock.
    # Alternating returns give realistic annualized vols: ~38% vs ~11%.
    shock_r = [0.024, -0.014] * 10
    clv_r = [0.008, -0.002] * 10
    sleeves = {
        "xs_funding_shock_paper": {
            "returns": [-0.002] * 5,
            "returns_dt_hours": [24.0] * 5,
            "full_returns": shock_r,
            "full_returns_dt_hours": [24.0] * 20,
            "reserve_apr_pct": 7.0,
        },
        "xs_clv_pressure_paper": {
            "returns": [0.002] * 5,
            "returns_dt_hours": [24.0] * 5,
            "full_returns": clv_r,
            "full_returns_dt_hours": [24.0] * 20,
            "reserve_apr_pct": 7.0,
        },
        RESERVE: {"apr_pct": 7.0},
    }
    daily, diag = compute_rebalance_expected_daily_carry_usd(
        {"xs_funding_shock_paper": 0.10, "xs_clv_pressure_paper": 0.10, RESERVE: 0.80},
        {"xs_funding_shock_paper": 0.07, "xs_clv_pressure_paper": 0.13, RESERVE: 0.80},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg,
        tier0_apr_pct=7.0,
    )
    # Telemetry breakdown stays capped at 45% (for Tier-0 entry & golden parity), while pure
    # XS<->XS rotations compare uncapped shrunk APRs so two strong XS books do not tie at 45%.
    for k in ("xs_funding_shock_paper", "xs_clv_pressure_paper"):
        exp = explain_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=7.0)
        assert exp["source"] == "aligned_xs_shrunk"
        assert exp["expected_apr_pct"] == pytest.approx(45.0, abs=1e-3)
        assert diag["contributions"][k]["net_apr_pct"] > exp["expected_apr_pct"]
    # Both legs receive symmetric uncertainty adjustment; higher uncapped shrunk APR leads.
    assert diag["contributions"]["xs_funding_shock_paper"]["adjusted_apr_pct"] > diag["contributions"]["xs_clv_pressure_paper"]["adjusted_apr_pct"]
    assert daily < 0.0

    # Rotating in the opposite direction (CLV -> funding_shock) yields strictly positive uplift.
    rev_daily, _ = compute_rebalance_expected_daily_carry_usd(
        {"xs_funding_shock_paper": 0.07, "xs_clv_pressure_paper": 0.13, RESERVE: 0.80},
        {"xs_funding_shock_paper": 0.10, "xs_clv_pressure_paper": 0.10, RESERVE: 0.80},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg,
        tier0_apr_pct=7.0,
    )
    assert rev_daily > 0.0


def test_frozen_fund_may_swap_directional_weight_into_hedged_carry():
    from dataclasses import replace

    live = primary_policy()
    held = {"promoted_alpha_pool_paper": 0.20, "cex_dex_paper": 0.10, "hyperevm_yield_stack": 0.40, RESERVE: 0.30}
    want = {
        "promoted_alpha_pool_paper": 0.14, "cex_dex_paper": 0.25, "hyperevm_yield_stack": 0.45,
        "xs_funding_vr_paper": 0.10, RESERVE: 0.06,
    }
    freeze = AllocationBudget(live, {}, "freeze", 1).limit(want, held)
    # Carry grows by exactly what the pool gave up; XS and the stack do not grow; the reserve keeps the rest.
    assert freeze["cex_dex_paper"] == pytest.approx(0.16)
    assert freeze["promoted_alpha_pool_paper"] == pytest.approx(0.14)
    assert freeze["xs_funding_vr_paper"] == 0.0 and freeze["hyperevm_yield_stack"] == pytest.approx(0.40)
    assert freeze[RESERVE] == pytest.approx(0.30)
    # Nothing given up, nothing swapped; and never in defensive mode or without the opt-in.
    idle = {**want, "promoted_alpha_pool_paper": 0.20}
    assert AllocationBudget(live, {}, "freeze", 1).limit(idle, held)["cex_dex_paper"] == pytest.approx(0.10)
    assert AllocationBudget(live, {}, "defensive", 1).limit(want, held)["cex_dex_paper"] == pytest.approx(0.10)
    off = replace(live, freeze_allows_carry_swaps=False)
    assert AllocationBudget(off, {}, "freeze", 1).limit(want, held)["cex_dex_paper"] == pytest.approx(0.10)
    assert "freeze_allows_carry_swaps" not in off.epoch_fields() and "freeze_allows_carry_swaps" in live.epoch_fields()


def test_v5_micro_alpha_unproven_cap_keeps_other_sleeve_caps_v1_and_arena_unchanged():
    from pathlib import Path
    from hl_quant.autopilot.caps import _compute_sleeve_hard_cap, _enforce_post_ewma_hard_caps
    from hl_quant.autopilot.portfolios.spec import load_portfolio_specs

    repo_cfg = Path(__file__).resolve().parents[1] / "config"
    live = primary_policy(repo_cfg)
    cfg = live.configure(
        AutopilotConfig(
            enforce_readiness_caps=True,
            max_xs_clv_pressure_weight=0.0,
            enable_cusum_alpha_brake=True,
            micro_alpha_unproven_cap_weight=0.03,
        )
    )

    def cap(name: str, **info) -> float:
        return _compute_sleeve_hard_cap(
            name, {name: info}, cfg=cfg, internal_hlp_share=0.0, sa_confirmed=False, ma_confirmed=False
        )

    # Unproven Micro-Alpha (<100 closed trades or ex-outlier Sharpe < 0.50) is capped at 3% in V5.
    assert cap("micro_alpha_paper", closed_trades_count=13, sharpe_ex_outliers=3.68) == pytest.approx(0.03)
    assert cap("micro_alpha_paper", closed_trades_count=120, sharpe_ex_outliers=0.49) == pytest.approx(0.03)
    assert cap("micro_alpha_paper", closed_trades_count=13, trailing_dd_pct=cfg.sleeve_dd_warn_pct) == pytest.approx(0.015)
    assert cap("micro_alpha_paper", closed_trades_count=100, sharpe_ex_outliers=0.50) == pytest.approx(0.30)

    # V5 allocate() also enforces the 3% unproven cap without touching other sleeves' caps.
    sleeves = {
        "cex_dex_paper": {"active": True, "full_returns": [0.0004, 0.0002] * 10, "full_returns_dt_hours": [24.0] * 20},
        "micro_alpha_paper": {
            "active": True,
            "closed_trades_count": 13,
            "sharpe_ex_outliers": 3.68,
            "full_returns": [0.0003, 0.0003] * 10,
            "full_returns_dt_hours": [24.0] * 20,
        },
        "xs_clv_pressure_paper": {"active": True, "readiness_tier": "observation", "full_returns": [0.005, -0.003] * 10, "full_returns_dt_hours": [24.0] * 20},
        "xs_funding_shock_paper": {"active": True, "full_returns": [0.005, -0.003] * 10, "full_returns_dt_hours": [24.0] * 20},
        "xs_funding_vr_paper": {"active": True, "full_returns": [0.005, -0.003] * 10, "full_returns_dt_hours": [24.0] * 20},
        RESERVE: {"active": True, "apr_pct": 5.37},
    }
    base = {**dict.fromkeys(sleeves, 0.0), "hyperevm_yield_stack": 0.40}
    alloc_unproven, _ = live.allocate(sleeves, base, tier0_apr_pct=5.37, min_tier0_weight=0.05)
    assert alloc_unproven["micro_alpha_paper"] == pytest.approx(0.03)
    sleeves_proven = {
        **sleeves,
        "micro_alpha_paper": {**sleeves["micro_alpha_paper"], "closed_trades_count": 100, "sharpe_ex_outliers": 0.50},
    }
    alloc_proven, _ = live.allocate(sleeves_proven, base, tier0_apr_pct=5.37, min_tier0_weight=0.05)
    assert alloc_proven["micro_alpha_paper"] > 0.05

    # CLV, Funding VR, Funding Shock and CEX x DEX keep fixed_sleeve_caps = 0.30 and CUSUM exemption.
    for other in ("xs_clv_pressure_paper", "xs_funding_vr_paper", "xs_funding_shock_paper", "cex_dex_paper"):
        assert cap(other, readiness_tier="observation") == pytest.approx(0.30)
    post = _enforce_post_ewma_hard_caps(
        {
            "micro_alpha_paper": 0.0942,
            "xs_clv_pressure_paper": 0.0584,
            "xs_funding_vr_paper": 0.0938,
            "xs_funding_shock_paper": 0.0378,
            "cex_dex_paper": 0.2010,
            RESERVE: 0.5148,
        },
        sleeves,
        cfg=cfg,
        internal_hlp_share=0.0,
        cusum_budget_scales={"xs_funding_shock_paper": 0.1},
    )
    assert post["micro_alpha_paper"] == pytest.approx(0.03)
    assert post["xs_clv_pressure_paper"] == pytest.approx(0.0584)
    assert post["xs_funding_vr_paper"] == pytest.approx(0.0938)
    assert post["xs_funding_shock_paper"] == pytest.approx(0.0378)
    assert post["cex_dex_paper"] == pytest.approx(0.2010)
    assert post[RESERVE] == pytest.approx(0.5148 + (0.0942 - 0.03))

    # V1 and all AI Arena portfolios remain completely unchanged.
    v1_cfg = V1.configure(AutopilotConfig(enforce_readiness_caps=True, micro_alpha_unproven_cap_weight=0.03))
    assert v1_cfg.policy_micro_alpha_unproven_cap_weight is None
    assert _compute_sleeve_hard_cap(
        "micro_alpha_paper",
        {"micro_alpha_paper": {"closed_trades_count": 13}},
        cfg=v1_cfg,
        internal_hlp_share=0.0,
        sa_confirmed=False,
        ma_confirmed=False,
    ) == pytest.approx(0.05)
    for spec in load_portfolio_specs(repo_cfg):
        if spec.cohort == "ai_arena" and spec.policy is not None:
            arena_cfg = spec.policy.configure(AutopilotConfig())
            assert arena_cfg.policy_micro_alpha_unproven_cap_weight is None
