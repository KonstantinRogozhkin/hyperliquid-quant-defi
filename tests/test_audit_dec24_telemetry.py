"""Regression tests for the 2026-12-24 audit: live prices, metrics, doctor, SLA and activity feed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

import pytest
import yaml

from hl_quant.hl_live_marks import build_live_overlay
from hl_quant.metrics import read_v2_architecture_summary, render_prometheus_metrics, render_realtime_v2_metrics

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000
MIN_MS = 60_000


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _samples(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


# --------------------------------------------------------------------------- live NAV of the fund


def _seed_fund(
    root: Path, *, now: int, book_equity: float, mark: float, book_tick: int, fund_tick: int, **fund_extra: Any
) -> dict[str, Any]:
    """One long 1000 HYPE XS book ($50k) held by a $250k fund that accepted it at $50 000."""
    _write(
        root / "hl_xs_funding_vr_paper" / "state.json",
        {
            "equity_usd": book_equity,
            "last_tick_ms": book_tick,
            "positions": {
                "HYPE": {
                    "coin": "HYPE", "side": "long", "qty": 1_000.0, "entry_px": 50.0, "last_mark_px": mark,
                    "opened_ms": 1, "notional_usd": 1_000.0 * mark, "signed_notional_usd": 1_000.0 * mark,
                    "net_pnl_usd": 0.0,
                }
            },
        },
    )
    _write(
        root / "hl_autopilot" / "state.json",
        {
            "net_equity_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "last_tick_ms": fund_tick,
            "sleeve_allocations_usd": {"xs_funding_vr_paper": 50_000.0},
            "last_sleeve_equities": {"xs_funding_vr_paper": 50_000.0},
            **fund_extra,
        },
    )
    return {
        "portfolios": [
            {"id": "autopilot", "equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "pnl_usd": 0.0, "return_pct": 0.0},
            {"id": "xs_funding_vr_paper", "equity_usd": book_equity, "pnl_usd": 0.0, "open_pnl_usd": 0.0, "return_pct": 0.0},
        ]
    }


def _live_prices(root: Path, now: int, **mids: float) -> None:
    _write(
        root / "hl_live_marks" / "snapshot.json",
        {"ts_ms": now - 500, "ws_connected": True, "oracle_by_coin": {"BTC": 1e5, **mids}, "books_by_coin": {}},
    )


def test_fund_live_nav_does_not_jump_when_the_book_ticks_between_fund_ticks(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _live_prices(tmp_path, now, HYPE=48.0)
    # :04 - the book still holds its marks from before the fund tick; :06 - it has booked the same move.
    before = _seed_fund(
        tmp_path, now=now, book_equity=50_000.0, mark=50.0, book_tick=now - HOUR_MS, fund_tick=now - 24 * MIN_MS
    )
    nav_before = build_live_overlay(tmp_path, before, now_ms=now)["portfolios"]["autopilot"]["net_equity_usd"]
    after = _seed_fund(
        tmp_path, now=now, book_equity=48_000.0, mark=48.0, book_tick=now - MIN_MS, fund_tick=now - 26 * MIN_MS
    )
    nav_after = build_live_overlay(tmp_path, after, now_ms=now)["portfolios"]["autopilot"]["net_equity_usd"]
    assert nav_before == nav_after == 248_000.0


def test_fund_live_nav_does_not_count_the_move_before_its_own_tick_twice(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    book_tick = now - 40 * MIN_MS
    # The book ticked at 50, the fund valued it at 52 five minutes ago, the price is still 52.
    accepted = {"HYPE": {"identity": [book_tick, 1, 50.0, 1_000.0], "price": 52.0}}
    base = _seed_fund(
        tmp_path, now=now, book_equity=50_000.0, mark=50.0, book_tick=book_tick, fund_tick=now - 5 * MIN_MS,
        last_sleeve_equities={"xs_funding_vr_paper": 52_000.0}, xs_valuation_marks={"xs_funding_vr_paper": accepted},
    )
    _live_prices(tmp_path, now, HYPE=52.0)
    assert build_live_overlay(tmp_path, base, now_ms=now)["portfolios"]["autopilot"]["delta_usd"] == 0.0
    # The coin loses its feed: the fund keeps its own accepted mark instead of undoing the move.
    _live_prices(tmp_path, now)
    assert build_live_overlay(tmp_path, base, now_ms=now)["portfolios"]["autopilot"]["delta_usd"] == 0.0


def test_fund_live_nav_includes_carry_books_ticked_since_and_the_overlay(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    base = _seed_fund(
        tmp_path, now=now, book_equity=50_000.0, mark=50.0, book_tick=now - HOUR_MS, fund_tick=now - 24 * MIN_MS,
        sleeve_allocations_usd={"xs_funding_vr_paper": 50_000.0, "cex_dex_paper": 20_000.0},
        portable_alpha_overlay_usd={"xs_funding_vr_paper": 25_000.0},
        last_sleeve_equities={"xs_funding_vr_paper": 50_000.0, "cex_dex_paper": 100_000.0},
    )
    _write(tmp_path / "hl_cex_dex_paper" / "state.json", {"equity_usd": 100_500.0, "last_tick_ms": now - MIN_MS})
    _live_prices(tmp_path, now, HYPE=49.0)
    fund = build_live_overlay(tmp_path, base, now_ms=now)["portfolios"]["autopilot"]
    assert fund["pnl_basis"] == "estimate"
    # XS -2% on 50k + 25k of overlay, CEX x DEX +0.5% on 20k.
    assert fund["delta_usd"] == pytest.approx(-1_500.0 + 100.0)


# --------------------------------------------------------------------------- live price feed


def _healthcheck_exit(tmp_path: Path, doc: dict[str, Any]) -> int:
    compose = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    script = compose["services"]["market-data"]["healthcheck"]["test"][3]
    snap = tmp_path / "snapshot.json"
    _write(snap, doc)
    with pytest.raises(SystemExit) as exc:
        exec(compile(script.replace("/app/data/paper/hl_live_marks/snapshot.json", str(snap)), "<hc>", "exec"), {})  # noqa: S102
    return int(exc.value.code or 0)


def test_market_data_healthcheck_fails_when_the_socket_stays_closed(tmp_path: Path) -> None:
    now = int(time.time() * 1000)

    def doc(*, ws: bool, book_age_ms: int) -> dict[str, Any]:
        return {"ts_ms": now, "ws_connected": ws, "books_by_coin": {"BTC": {"ts_ms": now - book_age_ms}}}

    assert _healthcheck_exit(tmp_path, doc(ws=True, book_age_ms=1_000)) == 0
    # A reconnect is normal; ten minutes without the exchange is not, although ts_ms is fresh.
    assert _healthcheck_exit(tmp_path, doc(ws=False, book_age_ms=30_000)) == 0
    assert _healthcheck_exit(tmp_path, doc(ws=False, book_age_ms=10 * MIN_MS)) == 1
    assert _healthcheck_exit(tmp_path, {"ts_ms": now, "ws_connected": False, "books_by_coin": {}}) == 1


def test_ws_metric_reads_the_snapshot_production_writes(tmp_path: Path) -> None:
    _write(
        tmp_path / "hl_live_marks" / "snapshot.json",
        {"ts_ms": 1_798_000_000_000, "ws_connected": True, "books_by_coin": {"BTC": {}}, "dropped_messages": 3},
    )
    summary = read_v2_architecture_summary(tmp_path)["market_data_bus"]
    assert summary["present"] is True and summary["ws_connected"] is True
    samples = _samples(render_realtime_v2_metrics(None, data_root=tmp_path))
    assert samples["hl_v2_market_data_ws_connected"] == 1.0
    assert samples["hl_v2_market_data_dropped_messages"] == 3.0
    assert samples["hl_v2_market_data_snapshot_timestamp_seconds"] == 1_798_000_000.0
    # A stale file of the other store never hides the live one.
    _write(tmp_path / "hl_market_data_bus" / "snapshot.json", {"ts_ms": 1_797_000_000_000, "ws_connected": False})
    assert read_v2_architecture_summary(tmp_path)["market_data_bus"]["ws_connected"] is True


def test_closed_ws_feed_has_an_alert_in_both_rule_files() -> None:
    prom = (ROOT / "docs/grafana/prometheus_alerts.yml").read_text(encoding="utf-8")
    graf = (ROOT / "docs/grafana/grafana_alert_rules.yml").read_text(encoding="utf-8")
    for text in (prom, graf):
        assert "hl_v2_market_data_ws_connected ==" in text
        assert "hl_v2_market_data_snapshot_timestamp_seconds" in text


# --------------------------------------------------------------------------- NAV guard, fund APR, shortfall


@pytest.mark.parametrize(
    ("book", "flags"),
    [
        ("cex_dex_paper", {"nav_guard_triggered": True, "nav_guard_triggers": 2}),
        ("stat_arb_paper", {"nav_guard_pending_ms": 1_798_000_000_000, "nav_guard_triggers": 1}),
        ("boros_paper", {"nav_guard_triggered": True, "nav_guard_triggers": 1}),
        ("micro_alpha_paper", {"nav_guard_triggered": True, "nav_guard_triggers": 1}),
        ("xs_funding_vr_paper", {"nav_guard_pending_ms": 1_798_000_000_000, "nav_guard_triggers": 1}),
        ("promoted_alpha_pool_paper", {"nav_guard_pending_ms": 1_798_000_000_000, "nav_guard_triggers": 1}),
    ],
)
def test_nav_guard_of_every_book_reaches_the_desk_metric(book: str, flags: dict[str, Any]) -> None:
    calm = {"equity_usd": 50_000.0, "starting_capital_usd": 50_000.0, "positions": {}}
    quiet = _samples(render_prometheus_metrics({book: calm}))
    assert quiet["hl_desk_nav_guard_active"] == 0.0
    samples = _samples(render_prometheus_metrics({book: {**calm, **flags}}))
    assert samples["hl_desk_nav_guard_active"] == 1.0
    assert samples["hl_desk_nav_guard_triggers_total"] == flags["nav_guard_triggers"]
    status = [v for k, v in samples.items() if k.startswith(f'hl_strategy_status_ok{{strategy="{book}"')]
    assert status == [0.0]


def test_fund_live_apr_uses_the_real_rates_of_its_sleeves() -> None:
    cex = {
        "equity_usd": 100_000.0,
        "starting_capital_usd": 100_000.0,
        "positions": {"ENA": {"leg_notional_usd": 50_000.0, "live_spread_apr_pct": 20.0}},
    }
    fund = {
        "gross_equity_usd": 250_000.0,
        "starting_capital_usd": 250_000.0,
        "yield_stack_apr_pct": 12.0,
        "risk_telemetry": {"tier0_lending_apr_pct": 5.0},
        "sleeves": [
            {"name": "cex_dex_paper", "allocation_usd": 50_000, "actual_weight_pct": 20.0},
            {"name": "hyperevm_yield_stack", "allocation_usd": 100_000, "actual_weight_pct": 40.0},
            {"name": "tier0_lending_reserve", "allocation_usd": 75_000, "actual_weight_pct": 30.0},
            {"name": "xs_funding_vr_paper", "allocation_usd": 25_000, "actual_weight_pct": 10.0},
        ],
    }
    samples = _samples(render_prometheus_metrics({"cex_dex_paper": cex, "autopilot": fund}))
    apr = {k.split('"')[1]: v for k, v in samples.items() if k.startswith("hl_strategy_live_apr_pct")}
    assert apr["cex_dex_paper"] == 10.0
    assert apr["neutral_autopilot"] == pytest.approx(0.2 * 10.0 + 0.4 * 12.0 + 0.3 * 5.0)
    assert samples["hl_autopilot_live_apr_uncovered_weight_pct"] == 10.0


def test_shortfall_metric_only_compares_a_book_with_its_own_live_copy(tmp_path: Path) -> None:
    attribution = {
        "equity_usd": 900.0,
        "paper_comparison": {"paper_return_pct": 0.8, "testnet_return_pct": -6.5, "paper_source": "hl_xs_funding_shock_paper"},
    }
    name = "hl_quant_paper_vs_live_shortfall_bps"

    def render(*, comparable: bool, window_applied: bool = True) -> dict[str, float]:
        bridge = {
            "total_tracking_diff_bps": -12.0,
            "window_applied": window_applied,
            "data_completeness": {"has_attribution": True, "comparable_sources": comparable},
        }
        return _samples(render_prometheus_metrics({"attribution": attribution}, diagnostics={"reconciliation_bridge": bridge}))

    assert render(comparable=True)[name] == -12.0
    assert name not in render(comparable=False)
    assert name not in render(comparable=True, window_applied=False)


def test_metrics_bundle_carries_the_windowed_bridge(tmp_path: Path) -> None:
    from hl_quant.hl_telemetry_diagnostics import build_metrics_diagnostics_bundle

    bridge = build_metrics_diagnostics_bundle(tmp_path)["reconciliation_bridge"]
    assert bridge["data_completeness"]["comparable_sources"] is False


def test_event_driven_books_are_in_the_dashboard_tables() -> None:
    dash = (ROOT / "docs/grafana/hyperliquid_quant_defi_dashboard.json").read_text(encoding="utf-8")
    for metric in ("hl_strategy_live_apr_pct", "hl_strategy_share_price", "hl_strategy_return_pct"):
        exprs = [e for e in dash.split(metric)[1:] if "Event Driven" in e[:140]]
        assert exprs, metric


# --------------------------------------------------------------------------- doctor


def _doctor(root: Path, **kwargs: Any) -> dict[str, Any]:
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload

    return build_doctor_diagnostics_payload(root, include_deploy_epochs=False, **kwargs)


def _boros_round_trips(root: Path, exit_reason: str, **close_fields: Any) -> None:
    """Five Boros deals closed after 30 minutes with the market rate unchanged."""
    import pandas as pd

    now = int(time.time() * 1000)
    rows: list[dict[str, Any]] = []
    for i in range(5):
        opened = now - HOUR_MS * (5 + i)
        deal = {
            "opened_ms": opened, "market_id": str(i), "symbol": f"M{i}", "side": "long_yu", "notional_usd": 10_000.0,
            "entry_spread_apr_pct": 4.0, "exit_mark_apr_pct": 5.0, "min_payback_hours_at_entry": 200.0, "cost_usd": 10.0,
        }
        rows.append({**deal, "ts_ms": opened, "action": "OPEN"})
        rows.append(
            {
                **deal, "ts_ms": opened + 30 * MIN_MS, "action": "CLOSE", "round_trip_cost_usd": 20.0,
                "final_net_pnl_usd": -25.0, "funding_pnl_usd": -5.0, "exit_reason": exit_reason, "hours_held": 0.5,
                **close_fields,
            }
        )
    (root / "hl_boros_paper").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "hl_boros_paper" / "trades.parquet")
    _write(root / "hl_boros_paper" / "state.json", {"equity_usd": 25_000.0, "last_tick_ms": now})


@pytest.mark.parametrize("reason", ["edge_inverted(-3.10%)", "hard_flip(-25.0%)", "hard_funding_flip(-25.0%)"])
def test_sign_conflict_check_reads_the_reasons_the_engines_write(tmp_path: Path, reason: str) -> None:
    _boros_round_trips(tmp_path, reason)
    check = next(c for c in _doctor(tmp_path)["checks"] if c["check_id"] == "SIGNAL_EXIT_SIGN_CONFLICT")
    assert (check["status"], check["metric_value"]) == ("CRIT", 5)


def test_sign_conflict_check_needs_both_rates(tmp_path: Path) -> None:
    _boros_round_trips(tmp_path, "edge_inverted(-3.10%)", exit_mark_apr_pct=None)
    check = next(c for c in _doctor(tmp_path)["checks"] if c["check_id"] == "SIGNAL_EXIT_SIGN_CONFLICT")
    assert check["status"] == "OK"


@pytest.mark.parametrize(
    "reason",
    [
        "catastrophic_htm_stop(-1300.00<-1250.00)", "vol_jump_stop(z=4.1)", "mfe_breakeven_stop(+2.0bps<=+3.0bps)",
        "cointegration_break(adf=-1.20,hurst=0.61)", "dd_halt(13.1%)",
    ],
)
def test_protective_exits_are_stop_losses_not_premature_churn(tmp_path: Path, reason: str) -> None:
    from hl_quant.hl_telemetry_diagnostics import normalize_exit_reason

    assert normalize_exit_reason(reason) == "stop_loss"
    _boros_round_trips(tmp_path, reason)
    check = next(c for c in _doctor(tmp_path)["checks"] if c["check_id"] == "PREMATURE_EXIT_CHURN")
    assert (check["status"], check["metric_value"]) == ("OK", 0)


def test_other_exit_reasons_keep_their_labels() -> None:
    from hl_quant.hl_telemetry_diagnostics import normalize_exit_reason

    assert normalize_exit_reason("time_stop(48h)") == "time_stop"
    assert normalize_exit_reason("basis_stop_guard") == "basis_blowout"
    assert normalize_exit_reason("apr_decay") == "below_exit_threshold"


def test_doctor_is_not_green_without_data(tmp_path: Path) -> None:
    doc = _doctor(tmp_path)
    assert doc["overall_status"] == "WARN"
    fresh = next(c for c in doc["checks"] if c["check_id"] == "DATA_FRESHNESS")
    assert fresh["status"] == "WARN" and set(fresh["evidence"]["data_gaps"]) == {"autopilot", "paper_books"}
    status = {i["id"]: i["status"] for i in doc["invariants"]}
    assert all(status[f"INV-{n:02d}"] == "UNKNOWN" for n in (1, 2, 3, 4, 5, 6, 7, 8, 11))
    assert doc["invariants_summary"]["unknown"] == 9


def _seed_current_desk(root: Path, *, now: int, book_age_ms: int = 0, risk_age_ms: int = 0) -> None:
    _write(
        root / "hl_autopilot" / "state.json",
        {
            "gross_equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "starting_capital_usd": 250_000.0,
            "last_tick_ms": now - book_age_ms, "sleeve_allocations_usd": {"xs_clv_pressure_paper": 25_000.0},
        },
    )
    _write(
        root / "hl_xs_clv_pressure_paper" / "state.json",
        {"equity_usd": 25_000.0, "last_tick_ms": now - book_age_ms, "free_cash_usd": 0.0, "margin_locked_usd": 25_000.0},
    )
    _write(
        root / "hl_testnet_risk" / "latest.json",
        {"observed_at_ms": now - risk_age_ms, "equity_usd": 900.0, "net_delta_pct": 0.1},
    )


def test_doctor_stays_green_on_current_data(tmp_path: Path) -> None:
    _seed_current_desk(tmp_path, now=int(time.time() * 1000))
    doc = _doctor(tmp_path)
    assert all(c["check_id"] != "DATA_FRESHNESS" for c in doc["checks"])
    assert "UNKNOWN" not in {i["status"] for i in doc["invariants"]}
    assert "unknown" not in doc["invariants_summary"]


def test_doctor_reports_states_five_days_old(tmp_path: Path) -> None:
    old = 5 * 24 * HOUR_MS
    _seed_current_desk(tmp_path, now=int(time.time() * 1000), book_age_ms=old, risk_age_ms=old)
    doc = _doctor(tmp_path)
    assert doc["overall_status"] == "WARN"
    checks = {c["check_id"]: c for c in doc["checks"]}
    assert set(checks["DATA_FRESHNESS"]["evidence"]["data_gaps"]) == {"autopilot", "xs_clv_pressure_paper", "testnet_risk"}
    assert checks["ALO_ASYMMETRIC_LEG_DRIFT"]["status"] == "WARN"
    status = {i["id"]: i["status"] for i in doc["invariants"]}
    assert status["INV-02"] == status["INV-08"] == status["INV-11"] == "UNKNOWN"


# --------------------------------------------------------------------------- scheduler SLA


def _job(cron: str, last_started: str, **extra: Any) -> dict[str, Any]:
    return {
        "name": "autopilot_allocator", "cron_expr": cron, "enabled": True, "state": "ok", "last_trigger": "cron",
        "last_started_at_utc": last_started, **extra,
    }


@pytest.mark.parametrize(
    ("cron", "last_started", "now", "violated"),
    [
        ("40 * * * *", "2026-12-24 15:40:00 UTC", "2026-12-24 16:39:00", False),
        # One lost slot is tolerated until the next one; the second is a stopped job.
        ("40 * * * *", "2026-12-24 14:40:00 UTC", "2026-12-24 16:41:00", False),
        ("40 * * * *", "2026-12-24 14:40:00 UTC", "2026-12-24 16:50:00", True),
        ("40 * * * *", "2026-12-19 14:40:00 UTC", "2026-12-24 16:00:00", True),
        ("22,52 * * * *", "2026-12-24 15:52:00 UTC", "2026-12-24 16:50:00", False),
        ("22,52 * * * *", "2026-12-24 15:52:00 UTC", "2026-12-24 17:00:00", True),
        ("10 */4 * * *", "2026-12-24 16:10:00 UTC", "2026-12-24 20:09:00", False),
        ("10 */4 * * *", "2026-12-24 16:10:00 UTC", "2026-12-24 21:20:00", True),
        ("45 21 * * *", "2026-12-23 21:45:00 UTC", "2026-12-24 21:44:00", False),
    ],
)
def test_job_sla_sees_a_job_that_stopped_starting(cron: str, last_started: str, now: str, violated: bool) -> None:
    from hl_quant.diagnostics.health_sla import compute_job_phase_sla

    now_dt = datetime.strptime(now, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    res = compute_job_phase_sla(_job(cron, last_started), now_utc=now_dt)
    assert res["domain_sla_status"] == ("violated" if violated else "ok")
    assert (res["missed_run_overdue_sec"] is not None) is violated
    if violated:
        # HLWorkerJobPhaseLagViolated reads this gauge.
        assert res["phase_lag_sec"] == res["missed_run_overdue_sec"] > 120.0


def test_missed_runs_do_not_apply_to_disabled_or_running_jobs() -> None:
    from hl_quant.diagnostics.health_sla import compute_job_phase_sla

    now = datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc)
    old = "2026-12-19 14:40:00 UTC"
    assert compute_job_phase_sla(_job("40 * * * *", old, enabled=False), now_utc=now)["domain_sla_status"] == "disabled"
    assert compute_job_phase_sla(_job("40 * * * *", old, state="running"), now_utc=now)["missed_run_overdue_sec"] is None


def test_stopped_job_reaches_the_alert_metric_even_after_an_off_slot_run() -> None:
    status = {"heartbeat_utc": "2026-12-24 16:00:00 UTC", "jobs": [_job("40 * * * *", "2026-12-19 14:09:00 UTC", last_trigger="risk_watch")]}
    now = datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc)
    samples = _samples(render_prometheus_metrics({"worker_status": status}, now_utc=now))
    assert samples['hl_worker_job_phase_lag_seconds{worker_job="autopilot_allocator"}'] > 120.0


def test_runs_that_leave_the_artifact_untouched_are_counted_as_noop() -> None:
    from hl_quant.diagnostics.health_sla import compute_job_phase_sla

    now = datetime(2026, 12, 24, 16, 17, tzinfo=timezone.utc)
    job = _job("20,50 * * * *", "2026-12-24 15:50:00 UTC", name="frontier_persistence")

    def noop(age_minutes: float) -> int:
        fresh = {"frontier_history": {"exists": True, "age_minutes": age_minutes, "is_stale": False}}
        return compute_job_phase_sla(job, freshness=fresh, now_utc=now)["noop_consecutive_runs"]

    assert noop(26.8) == 0  # written by the 15:50 run
    assert noop(56.8) == 1  # last written at 15:20, the 15:50 run skipped
    assert noop(116.8) == 3


# --------------------------------------------------------------------------- activity log, gates, trades


def test_activity_log_keeps_old_stops_and_admits_it_was_cut(tmp_path: Path) -> None:
    import pandas as pd

    from hl_quant.hl_activity_log import build_activity_log_payload

    now = int(time.time() * 1000)
    stop = {"ts_ms": now - 3 * HOUR_MS, "action": "CLOSE", "coin": "ZEC", "exit_reason": "stop_loss_bps(-260)", "notional_usd": 900.0}
    rows = [stop] + [
        {"ts_ms": now - 3 * HOUR_MS + i * MIN_MS, "action": "REBALANCE", "coin": f"C{i}", "exit_reason": None, "notional_usd": 100.0}
        for i in range(1, 170)
    ]
    (tmp_path / "hl_xs_funding_vr_paper").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "hl_xs_funding_vr_paper" / "trades.parquet")
    payload = build_activity_log_payload(tmp_path, tail_fn=lambda _p, _n: [], now_ms=now)
    assert any(e["context"].get("symbol") == "ZEC" for e in payload["events"])
    assert len(payload["events"]) == 61
    assert payload["total_available"] == 170 and payload["truncated"] is True


@pytest.mark.parametrize(
    ("reason", "detail", "canonical"),
    [
        ("earnings_blackout", "NVDA earnings 2026-12-25", "timing_gate"),
        ("uw_hard_to_borrow", "borrow_fee=45.00%>=20.0%", "hedge_gate"),
    ],
)
def test_hip3_protective_gates_are_safety_not_tunable(tmp_path: Path, reason: str, detail: str, canonical: str) -> None:
    from hl_quant.diagnostics.counterfactual_gates import _is_safety_gate_event
    from hl_quant.hl_telemetry_diagnostics import build_gates_diagnostics_payload, record_gate_rejection

    now = int(time.time() * 1000)
    state: dict[str, Any] = {"last_tick_ms": now, "equity_usd": 25_000.0}
    record_gate_rejection(state, ts_ms=now, symbol="NVDA", venue="hip3", apr_pct=80.0, reason=reason, detail=detail)
    event = state["recent_gate_rejections"][0]
    assert event["reason"] == canonical and _is_safety_gate_event(event)
    _write(tmp_path / "hl_hip3_paper" / "state.json", state)
    assert build_gates_diagnostics_payload(tmp_path)["top_missed_opportunities"] == []


@pytest.mark.parametrize(
    ("strategy", "folder", "venue"),
    [("cex_dex_paper", "hl_cex_dex_paper", {"cex_venue": "okx"}), ("cross_dex_paper", "hl_cross_dex_paper", {"other_dex": "lighter"})],
)
def test_trade_id_survives_the_close(tmp_path: Path, strategy: str, folder: str, venue: dict[str, str]) -> None:
    import pandas as pd

    from hl_quant.hl_telemetry_diagnostics import build_trade_timeline_payload, build_trades_payload

    now = int(time.time() * 1000)
    opened = now - 10 * HOUR_MS
    deal = {"coin": "BTC", "notional_usd": 1_000.0, "leg_notional_usd": 1_000.0, **venue}
    rows = [{**deal, "tick_ms": opened, "action": "OPEN", "cost_usd": 1.0, "entry_spread_apr_pct": 10.0}]
    snaps = [{"ts_ms": opened, "t_plus_h": 0.0, "event": "open"}, {"ts_ms": now, "t_plus_h": 10.0}]
    state = {"last_tick_ms": now, "equity_usd": 25_000.0}
    (tmp_path / folder).mkdir()
    ledger = tmp_path / folder / "trades.parquet"
    pd.DataFrame(rows).to_parquet(ledger)
    position = {**deal, "opened_ms": opened, "cum_cost_usd": 1.0, "net_pnl_usd": 0.0, "hours_held": 10.0, "timeline_snapshots": snaps}
    _write(tmp_path / folder / "state.json", {**state, "positions": {"BTC": position}})

    def trade_id(status: str) -> str:
        trades = build_trades_payload(tmp_path, strategy=strategy, status=status)["trades"]
        return str(next(t for t in trades if t["status"] == status)["trade_id"])

    open_id = trade_id("open")
    assert build_trade_timeline_payload(tmp_path, open_id) is not None
    legacy = open_id.replace(f"@{next(iter(venue.values()))}", "")
    assert legacy != open_id and build_trade_timeline_payload(tmp_path, legacy) is not None

    rows.append(
        {**deal, "tick_ms": now, "action": "CLOSE", "cost_usd": 1.0, "round_trip_cost_usd": 2.0, "final_net_pnl_usd": 3.0,
         "funding_pnl_usd": 5.0, "hours_held": 10.0, "reason": "apr_decay"}
    )
    pd.DataFrame(rows).to_parquet(ledger)
    _write(tmp_path / folder / "state.json", {**state, "positions": {}})
    assert trade_id("closed") == open_id


# --------------------------------------------------------------------------- allocation and execution diagnostics


def test_allocator_churn_ignores_sleeves_outside_the_fund(tmp_path: Path) -> None:
    import pandas as pd

    from hl_quant.hl_telemetry_diagnostics import build_autopilot_attribution_payload

    now = int(time.time() * 1000)
    _write(
        tmp_path / "hl_autopilot" / "state.json",
        {"gross_equity_usd": 250_000.0, "starting_capital_usd": 250_000.0, "last_tick_ms": now,
         "sleeve_allocations_usd": {"cex_dex_paper": 50_000.0, "listing_short_paper": 0.0}},
    )
    for folder, last in (("hl_cex_dex_paper", 100_100.0), ("hl_listing_short_paper", 103_000.0)):
        (tmp_path / folder).mkdir()
        pd.DataFrame(
            [{"ts_ms": now - (12 - i) * HOUR_MS, "equity_usd": 100_000.0 + (last - 100_000.0) * i / 12} for i in range(13)]
        ).to_parquet(tmp_path / folder / "ticks.parquet")
    move = build_autopilot_attribution_payload(tmp_path)["max_sleeve_nav_move_24h_pct"]
    assert 0.0 < move < 0.5


def test_lookthrough_covers_the_promoted_pool(tmp_path: Path) -> None:
    from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics

    def look(sleeve: str) -> dict[str, Any]:
        root = tmp_path / sleeve
        _write(root / f"hl_{sleeve}" / "state.json", {"equity_usd": 50_000.0, "free_cash_usd": 40_000.0, "margin_locked_usd": 10_000.0})
        fund = {
            "gross_equity_usd": 100_000.0,
            "sleeves": [{"name": sleeve, "allocation_usd": 15_000.0, "actual_weight_pct": 15.0}],
            "risk_telemetry": {"expected_apr_breakdown": {sleeve: {"expected_apr_pct": 20.0}}},
        }
        analytics = {"leaderboard": [{"id": sleeve, "beta_btc": 0.2}]}
        return _compute_lookthrough_metrics(root, ap_st=fund, overview=None, analytics=analytics)

    pool, xs = look("promoted_alpha_pool_paper"), look("xs_funding_vr_paper")
    for key in ("expected_blended_net_apr_pct", "lookthrough_idle_cash_pct", "net_btc_beta"):
        assert pool[key] == xs[key] != 0.0, key


def test_deploy_epoch_counts_only_closed_deals(tmp_path: Path) -> None:
    import pandas as pd

    from hl_quant.diagnostics.telemetry.deploy_epochs import compute_deploy_epoch_comparison

    now = int(time.time() * 1000)

    def count(actions: list[str]) -> int:
        root = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        folder = root / "hl_micro_alpha_paper"
        folder.mkdir(parents=True)
        start = now - 30 * HOUR_MS
        pd.DataFrame(
            [{"ts_ms": start + i * HOUR_MS, "equity_usd": 25_000.0 + i, "build_sha": "a"} for i in range(30)]
        ).to_parquet(folder / "ticks.parquet")
        pd.DataFrame(
            [{"ts_ms": start + (i + 1) * MIN_MS, "action": a, "coin": "BTC", "build_sha": "a", "cost_usd": 1.0} for i, a in enumerate(actions)]
        ).to_parquet(folder / "trades.parquet")
        _write(folder / "state.json", {"equity_usd": 25_029.0, "starting_capital_usd": 25_000.0, "last_tick_ms": now})
        res = compute_deploy_epoch_comparison(root, build_sha="a")
        return int(res["sleeves"]["micro_alpha_paper"]["current_epoch"]["trades_count"])

    assert count(["REBALANCE"] * 25) == 0
    assert count(["REBALANCE"] * 25 + ["CLOSE"]) == 1
    assert count(["FILL", "CLOSE"]) == 1


def test_execution_funnel_uses_one_week_for_orders_and_fills(tmp_path: Path) -> None:
    from hl_quant.hl_telemetry_diagnostics import compute_execution_funnel_and_te

    now = int(time.time() * 1000)
    week_ago = now - 7 * 24 * HOUR_MS

    def record(ts_ms: int, placed: int, **extra: Any) -> dict[str, Any]:
        return {"ts_ms": ts_ms, "mode": "testnet_live", "status": "ok", "placed_count": placed, "rejected_count": 2, "cancelled_count": 1, **extra}

    rows = [record(week_ago - HOUR_MS, 100), record(now - 48 * HOUR_MS, 8), record(now - HOUR_MS, 50, mode="dry_run")]
    rows += [record(now - 40 * HOUR_MS + i * MIN_MS, 0, status="watchdog_flat", rejected_count=0, cancelled_count=0) for i in range(600)]
    (tmp_path / "hl_testnet_audit.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    _write(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {"total_fills": 640, "equity_usd": 900.0, "windowed_attribution": {"7d": {"cutoff_ms": week_ago, "fills_count": 6}}},
    )
    orders = compute_execution_funnel_and_te(tmp_path)["exec_orders_total"]["hl_testnet"]
    assert orders == {"submitted": 10, "alo_rejected_cross": 2, "canceled_stale": 1, "filled_full": 6}


def test_bridge_says_which_components_were_not_measured(tmp_path: Path) -> None:
    from hl_quant.diagnostics.reconciliation import build_live_reconciliation_bridge_payload

    _write(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {"equity_usd": 1_000.0, "fees_usd": -3.0, "paper_comparison": {"paper_return_pct": 0.0, "testnet_return_pct": -0.3}},
    )
    flags = build_live_reconciliation_bridge_payload(tmp_path, window="itd")["data_completeness"]
    assert flags["fees_and_funding_measured"] is flags["adverse_markout_measured"] is flags["partial_alo_measured"] is False


# --------------------------------------------------------------------------- UW feed, Telegram texts


def test_failed_uw_sync_does_not_refresh_old_borrow_rates(tmp_path: Path) -> None:
    from hl_quant.data.uw_feed import get_borrow_fee_pct, load_uw_snapshot, run_uw_feed_sync

    start = datetime(2026, 11, 20, 5, 34, tzinfo=timezone.utc)

    def ok(path: str, _params: Any) -> dict[str, Any]:
        if path.startswith("/shorts/NVDA"):
            return {"data": [{"timestamp": "2026-11-20T01:00:00Z", "fee_rate": "25.0", "short_shares_available": 100}]}
        return {"data": []}

    def failing(_path: str, _params: Any) -> dict[str, Any]:
        raise RuntimeError("401")

    def ms(days: float) -> int:
        return int((start + timedelta(days=days)).timestamp() * 1000)

    run_uw_feed_sync(tmp_path, now_utc=start, endpoint_fetcher=ok)
    for day in range(1, 6):
        status = run_uw_feed_sync(tmp_path, now_utc=start + timedelta(days=day), endpoint_fetcher=failing)["status"]
        assert status == "error"
    assert get_borrow_fee_pct(load_uw_snapshot(tmp_path, now_ms=ms(3.9)), "NVDA") == 25.0
    assert load_uw_snapshot(tmp_path, now_ms=ms(5.1)) is None


def test_borrow_fee_of_a_ticker_that_stopped_updating_is_not_used() -> None:
    from hl_quant.data.uw_feed import get_borrow_fee_pct

    def snapshot(borrow_date: str) -> dict[str, Any]:
        return {"updated_at_utc": "2026-12-20 05:34:00 UTC", "by_ticker": {"NVDA": {"fee_rate_pct": 25.0, "borrow_date": borrow_date}}}

    assert get_borrow_fee_pct(snapshot("2026-12-18"), "NVDA") == 25.0
    assert get_borrow_fee_pct(snapshot("2026-11-20"), "NVDA") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("спред >30 bps", "спред >0.3%"),
        ("0.5–2 bps", "0.01%–0.02%"),
        ("Net -22.4 б.п.", "Net -0.22%"),
        ("Net −22.4 б.п.", "Net -0.22%"),
        ("PnL:14.2$", "PnL:$14"),
        ("$49.5M", "$49.5M"),
    ],
)
def test_telegram_units_are_not_lost(text: str, expected: str) -> None:
    from hl_quant.telegram_ai_explainer import convert_bps_in_text

    assert convert_bps_in_text(text) == expected


def test_telegram_book_stress_row_has_a_readable_gap() -> None:
    from hl_quant.telegram_ai_explainer import _describe_h6_row

    _coin, text = _describe_h6_row("WIF (BOOK_STRESS)", "Mid–Mark +45.0 · Mark–Orc -12.3 б.п.")
    assert "**+0.45%**" in text and "Mark" not in text
