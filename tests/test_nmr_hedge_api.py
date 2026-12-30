"""Regression tests for read-only ``GET /api/v1/nmr-hedge``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hl_quant.api.app import create_app


def test_nmr_hedge_missing_state_returns_awaiting_first_tick(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    resp = client.get("/api/v1/nmr-hedge")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["available"] is False
    assert body["status"] == "awaiting_first_tick"
    assert body["forward_gate_days"] == 30
    assert body["history"] == []
    assert body["history_count"] == 0


def test_nmr_hedge_valid_state_and_malformed_ledger_line(tmp_path: Path) -> None:
    folder = tmp_path / "hl_nmr_hedge"
    folder.mkdir(parents=True)
    state = {
        "updated_at_utc": "2026-12-30T16:08:56Z",
        "config_fingerprint": "48e7938956339ee5",
        "started_at_ms": 1798617600000,
        "last_bar_ms": 1798632000000,
        "last_bar_utc": "2026-12-30T12:00:00Z",
        "days_tracked": 4.5,
        "forward_gate_days": 30,
        "gate_ready": False,
        "nmr_total_tokens": 112.16,
        "nmr_eq_usd": 782.43,
        "bybit": {
            "venue": "bybit",
            "equity_usd": 1500.41,
            "positions_qty": {"NMR": -84.1, "BTC": 0.0},
            "liquidated_bars": 0,
            "deleverage_events": 0,
            "min_equity_usd": 1499.71,
            "max_mmr_util_pct": 0.59,
            "min_headroom_usd": 1485.97,
            "total_fees_usd": 0.29,
            "total_funding_usd": 0.03,
            "total_price_pnl_usd": 0.67,
            "total_earn_usd": 0.0,
            "total_turnover_usd": 587.35,
        },
        "hyperliquid": {
            "venue": "hyperliquid",
            "equity_usd": 709.21,
            "positions_qty": {"BTC": -0.0029, "SOL": -2.37},
            "liquidated_bars": 0,
            "deleverage_events": 0,
            "min_equity_usd": 708.86,
            "max_mmr_util_pct": 0.76,
            "min_headroom_usd": 700.48,
            "total_fees_usd": 0.14,
            "total_funding_usd": 0.01,
            "total_price_pnl_usd": 0.34,
            "total_earn_usd": 0.0,
            "total_turnover_usd": 286.08,
        },
        "last_decision": {
            "as_of_ms": 1798632000000,
            "as_of_utc": "2026-12-30T12:00:00Z",
            "nmr_hedge_mode": "funding_gated_proxy",
            "nmr_mark_price": 6.976,
            "nmr_target_short_qty": 84.1,
            "nmr_target_notional_usd": 586.68,
            "nmr_target_ratio": 0.75,
            "nmr_raw_ratio": 0.75,
            "nmr_capped_by_headroom": False,
            "nmr_squeeze_throttled": False,
            "nmr_proxy_active": False,
            "nmr_proxy_targets_short_qty": {"BTC": 0.0},
            "nmr_proxy_targets_notional_usd": {"BTC": 0.0},
            "nmr_funding_24h_apr_pct": 10.95,
            "nmr_ema20": 7.924,
            "nmr_liq_price_usd": 24.45,
            "nmr_squeeze_mult_to_liq": 3.5,
            "bear_cta_mode": "structural_crisis",
            "bear_cta_venue": "hyperliquid",
            "bear_regime": "CRISIS_SHORT",
            "bear_breadth_count": 2,
            "bear_rv30": 0.8209,
            "bear_tsmom_avg": 0.3119,
            "bear_targets_short_qty": {"BTC": 0.0029, "SOL": 2.37},
            "bear_targets_notional_usd": {"BTC": 141.72, "SOL": 142.06},
        },
    }
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (folder / "ledger.jsonl").write_text(
        "\n".join(
            [
                "{not-valid-json",
                json.dumps(
                    {
                        "bar_utc": "2026-12-30T12:00:00Z",
                        "tick_utc": "2026-12-30T16:08:56Z",
                        "nmr_eq_usd": 782.43,
                        "bybit_eq_usd": 1500.41,
                        "hl_eq_usd": 709.21,
                        "nmr_short_qty": 84.1,
                        "bybit_max_mmr_util_pct": 0.59,
                        "liquidated_bars_total": 0,
                        "bars_processed": 1,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    client = TestClient(create_app(data_root=tmp_path))
    resp = client.get("/api/v1/nmr-hedge?max_history=10")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert body["status"] == "paper_tracking"
    assert body["days_tracked"] == 4.5
    assert body["total_equity_usd"] == 2992.05
    assert body["history_count"] == 1
    assert body["history"][0]["total_eq_usd"] == 2992.05
    assert body["last_decision"]["bear_regime"] == "CRISIS_SHORT"


@pytest.mark.parametrize("state", ["{broken", "[]", "{}", None], ids=["broken", "list", "no_fields", "lost"])
def test_nmr_hedge_malformed_state_returns_degraded_payload(tmp_path: Path, state: str | None) -> None:
    """The next tick refuses to start such a book over, so the card must not promise that it will."""
    folder = tmp_path / "hl_nmr_hedge"
    folder.mkdir(parents=True)
    (folder / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
    if state is not None:
        (folder / "state.json").write_text(state, encoding="utf-8")

    client = TestClient(create_app(data_root=tmp_path))
    resp = client.get("/api/v1/nmr-hedge")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is False
    assert body["status"] == "malformed_state"


def test_nmr_hedge_health_sla_mapping() -> None:
    from hl_quant.diagnostics import health_sla

    assert health_sla._JOB_ARTIFACT_KEY["nmr_hedge_paper"] == "nmr_hedge_paper"


def test_nmr_hedge_integrated_in_analytics_and_strategy_detail(tmp_path: Path) -> None:
    folder = tmp_path / "hl_nmr_hedge"
    folder.mkdir(parents=True)
    state = {
        "updated_at_utc": "2026-12-30T16:08:56Z",
        "config_fingerprint": "48e7938956339ee5",
        "started_at_ms": 1798545600000,
        "last_bar_ms": 1798632000000,
        "last_bar_utc": "2026-12-30T12:00:00Z",
        "days_tracked": 1.0,
        "forward_gate_days": 30,
        "gate_ready": False,
        "nmr_total_tokens": 112.16,
        "nmr_eq_usd": 782.43,
        "bybit": {
            "venue": "bybit",
            "equity_usd": 1500.41,
            "positions_qty": {"NMR": -84.1},
            "liquidated_bars": 0,
            "deleverage_events": 0,
            "min_equity_usd": 1499.71,
            "max_mmr_util_pct": 0.59,
            "min_headroom_usd": 1485.97,
            "total_fees_usd": 0.29,
            "total_funding_usd": 0.15,
            "total_price_pnl_usd": 0.67,
            "total_earn_usd": 0.10,
            "total_turnover_usd": 587.35,
        },
        "hyperliquid": {
            "venue": "hyperliquid",
            "equity_usd": 709.21,
            "positions_qty": {"BTC": -0.0029, "SOL": -2.37},
            "liquidated_bars": 0,
            "deleverage_events": 0,
            "min_equity_usd": 708.86,
            "max_mmr_util_pct": 0.76,
            "min_headroom_usd": 700.48,
            "total_fees_usd": 0.14,
            "total_funding_usd": 0.05,
            "total_price_pnl_usd": 0.34,
            "total_earn_usd": 0.0,
            "total_turnover_usd": 286.08,
        },
        "last_decision": {
            "as_of_ms": 1798632000000,
            "as_of_utc": "2026-12-30T12:00:00Z",
            "nmr_hedge_mode": "funding_gated_proxy",
            "nmr_mark_price": 6.976,
            "nmr_target_short_qty": 84.1,
            "nmr_target_notional_usd": 586.68,
            "nmr_target_ratio": 0.75,
            "nmr_raw_ratio": 0.75,
            "nmr_capped_by_headroom": False,
            "nmr_squeeze_throttled": False,
            "nmr_proxy_active": False,
            "nmr_proxy_targets_short_qty": {},
            "nmr_proxy_targets_notional_usd": {},
            "nmr_funding_24h_apr_pct": 10.95,
            "bear_cta_mode": "structural_crisis",
            "bear_cta_venue": "hyperliquid",
            "bear_regime": "CRISIS_SHORT",
            "bear_breadth_count": 2,
            "bear_targets_short_qty": {"BTC": 0.0029, "SOL": 2.37},
            "bear_targets_notional_usd": {"BTC": 141.72, "SOL": 142.06},
        },
    }
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (folder / "ledger.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "bar_utc": "2026-12-29T12:00:00Z",
                        "nmr_eq_usd": 790.0,
                        "bybit_eq_usd": 1500.0,
                        "hl_eq_usd": 709.0,
                        "nmr_short_qty": 84.1,
                        "bybit_max_mmr_util_pct": 0.55,
                    }
                ),
                json.dumps(
                    {
                        "bar_utc": "2026-12-30T12:00:00Z",
                        "nmr_eq_usd": 782.43,
                        "bybit_eq_usd": 1500.41,
                        "hl_eq_usd": 709.21,
                        "nmr_short_qty": 84.1,
                        "bybit_max_mmr_util_pct": 0.59,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    client = TestClient(create_app(data_root=tmp_path))

    an_resp = client.get("/api/v1/analytics")
    assert an_resp.status_code == 200
    an = an_resp.json()
    lb_ids = [r["id"] for r in an["leaderboard"]]
    assert "nmr_hedge_paper" in lb_ids
    row = next(r for r in an["leaderboard"] if r["id"] == "nmr_hedge_paper")
    assert row["category"] == "Tail Hedge"
    assert row["is_experimental"] is False
    assert row["pnl_bridge"]["net_total_pnl_usd"] == -6.69
    assert "nmr_hedge_paper" in an["curves"]

    detail_resp = client.get("/api/v1/strategies/nmr_hedge_paper")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == "nmr_hedge_paper"
    assert len(detail["positions"]) == 4  # Numerai NMR + Bybit NMR + HL BTC + HL SOL
    assert {p["venue"] for p in detail["positions"]} == {"Numerai", "Bybit UTA", "Hyperliquid"}
    assert len(detail["series"]) >= 2

    alias_resp = client.get("/api/v1/strategies/nmr_hedge")
    assert alias_resp.status_code == 200
    assert alias_resp.json()["id"] == "nmr_hedge_paper"

    csv_resp = client.get("/api/v1/strategies/nmr_hedge_paper/export.csv")
    assert csv_resp.status_code == 200
    assert "gross_share_price" in csv_resp.text


def test_nmr_hedge_excluded_from_autopilot_capacity_and_values_held_qty(tmp_path: Path) -> None:
    """Regression tests for PR #556 Codex P2 findings (capacity isolation, held qty valuation, liquidation capital)."""
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    (ap_dir / "state.json").write_text(
        json.dumps({"equity_usd": 250000.0, "starting_capital_usd": 250000.0, "sleeve_allocations_usd": {}}),
        encoding="utf-8",
    )

    folder = tmp_path / "hl_nmr_hedge"
    folder.mkdir(parents=True)
    state = {
        "updated_at_utc": "2026-12-30T16:08:56Z",
        "started_at_ms": 1798545600000,
        "last_bar_ms": 1798632000000,
        "last_bar_utc": "2026-12-30T12:00:00Z",
        "nmr_total_tokens": 112.16,
        "nmr_eq_usd": 780.0,
        "bybit": {
            "venue": "bybit",
            "equity_usd": 1400.0,
            "positions_qty": {"NMR": -10.0},
            "liquidated_bars": 1,
            "total_fees_usd": 5.0,
            "total_funding_usd": 0.0,
            "total_price_pnl_usd": -50.0,
            "total_earn_usd": 0.0,
        },
        "hyperliquid": {
            "venue": "hyperliquid",
            "equity_usd": 700.0,
            "positions_qty": {"BTC": -0.01},
            "liquidated_bars": 0,
            "total_fees_usd": 0.0,
            "total_funding_usd": 0.0,
            "total_price_pnl_usd": 0.0,
            "total_earn_usd": 0.0,
        },
        "last_decision": {
            "nmr_mark_price": 7.0,
            "bear_targets_short_qty": {"BTC": 0.02},
            "bear_targets_notional_usd": {"BTC": 1000.0},
        },
    }
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (folder / "ledger.jsonl").write_text(
        json.dumps(
            {
                "bar_utc": "2026-12-29T12:00:00Z",
                "nmr_eq_usd": 780.0,
                "bybit_eq_usd": 1500.0,
                "hl_eq_usd": 700.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    client = TestClient(create_app(data_root=tmp_path))
    an = client.get("/api/v1/analytics").json()
    row = next(r for r in an["leaderboard"] if r["id"] == "nmr_hedge_paper")
    # Excluded from Autopilot capacity allocation despite is_experimental=False
    assert row["capacity"]["allocated_usd"] == 0.0
    # Liquidation residual (-45 USD beyond recorded -50 price - 5 fees) preserved in PnL bridge
    assert row["pnl_bridge"]["net_total_pnl_usd"] == -100.0

    detail = client.get("/api/v1/strategies/nmr_hedge_paper").json()
    btc = next(p for p in detail["positions"] if p["coin"] == "BTC")
    # Implied market price = 1000 / 0.02 = 50000; held 0.01 BTC short = $500 (not $1000 target)
    assert btc["mark_px"] == 50000.0
    assert btc["notional_usd"] == 500.0


def test_nmr_hedge_values_bybit_bear_cta_positions_from_bear_targets(tmp_path: Path) -> None:
    """When ``bear_cta_venue='bybit'`` holds non-NMR shorts without proxy targets, fall back to bear target maps."""
    from hl_quant.portfolio.nmr_hedge_desk import compute_nmr_hedge_exposure

    folder = tmp_path / "hl_nmr_hedge"
    folder.mkdir(parents=True)
    state = {
        "updated_at_utc": "2026-12-30T16:08:56Z",
        "last_bar_ms": 1798632000000,
        "last_bar_utc": "2026-12-30T12:00:00Z",
        "nmr_total_tokens": 112.16,
        "nmr_eq_usd": 1000.0,
        "bybit": {"venue": "bybit", "equity_usd": 1500.0, "positions_qty": {"BTC": -0.01}},
        "hyperliquid": {"venue": "hyperliquid", "equity_usd": 700.0, "positions_qty": {}},
        "last_decision": {
            "nmr_mark_price": 7.0,
            "nmr_proxy_targets_short_qty": {},
            "nmr_proxy_targets_notional_usd": {},
            "bear_cta_venue": "bybit",
            "bear_targets_short_qty": {"BTC": 0.02},
            "bear_targets_notional_usd": {"BTC": 1000.0},
        },
    }
    (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")

    _lev, net_pct = compute_nmr_hedge_exposure(state)
    # (1000 - 500) / 3200 * 100 = 15.625 -> 15.62%
    assert net_pct == pytest.approx(15.62, abs=0.01)

    client = TestClient(create_app(data_root=tmp_path))
    detail = client.get("/api/v1/strategies/nmr_hedge_paper").json()
    btc = next(p for p in detail["positions"] if p["coin"] == "BTC")
    assert btc["venue"] == "Bybit UTA"
    assert btc["mark_px"] == 50000.0
    assert btc["notional_usd"] == 500.0
