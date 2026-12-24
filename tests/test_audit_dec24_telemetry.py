"""Regression tests for the 2026-12-24 audit: live prices, metrics, doctor, SLA and activity feed."""

from __future__ import annotations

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
