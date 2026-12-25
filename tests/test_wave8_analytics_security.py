"""Wave 8 regression tests for analytics pnl_bridge, trades/reconciliation-bridge,
doctor READINESS_FALLBACK_LOCK, disabled metamodel_paper filtering, and API security.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant.api.app import create_app
from hl_quant.hl_analytics_risk import _compute_row_pnl_bridge
from hl_quant.hl_diagnostics_doctor import (
    build_doctor_diagnostics_payload,
    build_live_reconciliation_bridge_payload,
)
from hl_quant.hl_telemetry_diagnostics import build_trades_payload
from hl_quant.live_desk import SessionClaims, SiweAuthManager
from hl_quant.metrics import render_prometheus_metrics


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. hl_analytics_risk.py: pnl_bridge accounting
# ---------------------------------------------------------------------------


def test_autopilot_pnl_bridge_exposes_fee_and_rebalance_breakdown(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 252_000.0,
            "net_equity_usd": 251_600.0,
            "cum_rebalance_cost_usd": 120.5,
            "cum_mgmt_fee_usd": 150.25,
            "cum_perf_fee_usd": 80.0,
            "accrued_perf_fee_usd": 49.25,
            "cum_tier0_lending_yield_usd": 400.0,
            "cum_hlp_savings_yield_usd": 100.0,
            "cta_state": {"cum_pnl_usd": 200.0},
        },
    )
    bridge = _compute_row_pnl_bridge(tmp_path, "autopilot", {}, tier0_apr=4.5)
    assert bridge["mgmt_fee_usd"] == -150.25
    assert bridge["perf_fee_usd"] == -129.25
    assert bridge["rebalance_cost_usd"] == -120.5
    assert bridge["entry_exit_fees_usd"] == -400.0
    assert bridge["net_total_pnl_usd"] == 1600.0
    assert bridge["gross_basis_or_pair_mtm_usd"] == 200.0


def test_xs_pnl_bridge_attributes_price_dispersion_to_basis_mtm(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_400.0,
            "cum_funding_usd": 10.0,
            "cum_price_pnl_usd": 420.0,
            "cum_costs_usd": 30.0,
        },
    )
    bridge = _compute_row_pnl_bridge(tmp_path, "xs_funding_shock_paper", {}, tier0_apr=0.0)
    assert bridge["gross_funding_usd"] == 10.0
    assert bridge["gross_basis_or_pair_mtm_usd"] == 420.0

    # When cum_price_pnl_usd is omitted, residual price/dispersion PnL still goes to gross_basis_or_pair_mtm_usd
    _write_json(
        tmp_path / "hl_xs_funding_vr_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 49_200.0,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 50.0,
        },
    )
    bridge_vr = _compute_row_pnl_bridge(tmp_path, "xs_funding_vr_paper", {}, tier0_apr=0.0)
    assert bridge_vr["gross_funding_usd"] == 0.0
    assert bridge_vr["gross_basis_or_pair_mtm_usd"] == -750.0


# ---------------------------------------------------------------------------
# 2. hl_telemetry_diagnostics.py: /trades cost reconciliation, signal_source, MAE/MFE
# ---------------------------------------------------------------------------


def test_trades_reconciles_costs_xs_signal_source_and_excursions(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    xs_dir = tmp_path / "hl_xs_funding_vr_paper"
    xs_dir.mkdir(parents=True, exist_ok=True)
    _write_json(xs_dir / "state.json", {"starting_capital_usd": 50_000.0, "equity_usd": 49_500.0, "positions": {}})
    pd.DataFrame(
        [
            {
                "action": "OPEN",
                "ts_ms": now_ms - 7_200_000,
                "coin": "ETH",
                "notional_usd": 10_000.0,
                "entry_cost_usd": 3.5,
                "cost_usd": 3.5,
                "mae_bps": -18.5,
                "mfe_bps": 42.0,
            },
            {
                "action": "CLOSE",
                "ts_ms": now_ms - 60_000,
                "coin": "ETH",
                "notional_usd": 10_000.0,
                "hours_held": 2.0,
                "cost_usd": 3.5,
                "round_trip_cost_usd": 11.25,
                "price_pnl_usd": 25.0,
                "funding_pnl_usd": 0.0,
                "final_net_pnl_usd": 13.75,
                "exit_reason": "rebalance_flip",
            },
        ]
    ).to_parquet(xs_dir / "trades.parquet", index=False)

    payload = build_trades_payload(tmp_path, strategy="xs_funding_vr_paper", status="closed")
    assert payload["count"] == 1
    tr = payload["trades"][0]
    cb = tr["costs_breakdown_usd"]
    assert cb["rebalance_or_other_fee"] == pytest.approx(4.25, abs=1e-4)
    assert sum(cb.values()) == pytest.approx(tr["round_trip_cost_usd"], abs=1e-4)
    assert tr["entry_decision_audit"]["signal_source"] == "xs_nfrc_30d_var_ratio_14d"
    assert tr["max_adverse_excursion_bps"] == -18.5
    assert tr["max_favorable_excursion_bps"] == 42.0


# ---------------------------------------------------------------------------
# 3. hl_diagnostics_doctor.py: reconciliation-bridge windowing & READINESS_FALLBACK_LOCK
# ---------------------------------------------------------------------------


def test_reconciliation_bridge_window_filtering_from_timestamped_records(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "equity_usd": 1050.0,
            "paper_comparison": {"paper_source": "hl_stat_arb_paper", "paper_return_pct": 1.0, "testnet_return_pct": 5.0},
            "windowed_attribution": {"24h": {"fills_count": 4, "paper_return_pct": None}},
            "per_coin": [{"coin": "BTC", "net_pnl_usd": 10.0}],
        },
    )
    _write_json(tmp_path / "hl_testnet_risk" / "latest.json", {"equity_usd": 1050.0})
    _write_json(tmp_path / "hl_stat_arb_paper" / "state.json", {"positions": {"BTC/ETH": {"coin_a": "BTC", "coin_b": "ETH"}}})

    # Timestamped equity_history + paper ticks spanning 24h
    (tmp_path / "hl_testnet_attribution").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 25 * 3_600_000, "equity_usd": 1000.0, "net_external_flow_usd": 0.0},
            {"ts_ms": now_ms - 12 * 3_600_000, "equity_usd": 1020.0, "net_external_flow_usd": 0.0},
            {"ts_ms": now_ms - 60_000, "equity_usd": 1050.0, "net_external_flow_usd": 0.0},
        ]
    ).to_parquet(tmp_path / "hl_testnet_attribution" / "equity_history.parquet", index=False)
    (tmp_path / "hl_stat_arb_paper").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 20 * 3_600_000, "net_equity_usd": 10_000.0},
            {"ts_ms": now_ms - 60_000, "net_equity_usd": 10_100.0},
        ]
    ).to_parquet(tmp_path / "hl_stat_arb_paper" / "ticks.parquet", index=False)

    br_24h = build_live_reconciliation_bridge_payload(tmp_path, window="24h")
    assert br_24h["window_applied"] is True
    assert br_24h["effective_window"] == "24h"
    assert br_24h["data_completeness"]["has_window_fills"] is True
    assert br_24h["paper_return_bps"] == pytest.approx(100.0, abs=0.5)
    assert br_24h["live_return_bps"] == pytest.approx(500.0, abs=0.5)

    # 7d has no equity point <= now - 7d -> cleanly falls back to ITD
    br_7d = build_live_reconciliation_bridge_payload(tmp_path, window="7d")
    assert br_7d["window_applied"] is False
    assert br_7d["effective_window"] == "itd"
    assert br_7d["window_note"] is not None


def test_readiness_fallback_lock_uses_total_mtm_net_pnl(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    vr_dir = tmp_path / "hl_xs_funding_vr_paper"
    vr_dir.mkdir(parents=True, exist_ok=True)
    # Realized closed trades are positive (+60), but equity_usd < starting_capital_usd (unrealized loss -> net MTM -1500)
    _write_json(
        vr_dir / "state.json",
        {"starting_capital_usd": 50_000.0, "equity_usd": 48_500.0, "positions": {}},
    )
    pd.DataFrame(
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 60_000,
                "coin": f"C{i}",
                "notional_usd": 5000.0,
                "hours_held": 2.0,
                "round_trip_cost_usd": 2.0,
                "final_net_pnl_usd": 10.0,
            }
            for i in range(6)
        ]
    ).to_parquet(vr_dir / "trades.parquet", index=False)

    fake_analytics = {
        "leaderboard": [{"id": "xs_funding_vr_paper", "strategy_id": "xs_funding_vr_paper", "share_price_net": 0.97}],
        "strategy_readiness": [
            {
                "id": "xs_funding_vr_paper",
                "strategy_id": "xs_funding_vr_paper",
                "tier": "Observation",
                "axes_explain": {"payback": {"score": 0.0, "is_fallback": True, "fallback_reason": "negative_mtm"}},
            }
        ],
    }
    doc = build_doctor_diagnostics_payload(tmp_path, analytics=fake_analytics)
    chk10 = next(c for c in doc["checks"] if c["check_id"] == "READINESS_FALLBACK_LOCK")
    assert chk10["status"] == "OK"
    assert chk10["affected_strategies"] == []


# ---------------------------------------------------------------------------
# 4. api/app.py & metrics.py: disabled metamodel_paper filtering
# ---------------------------------------------------------------------------


def test_disabled_metamodel_paper_filtered_in_overview_and_metrics(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_metamodel" / "state.json",
        {
            "equity_usd": 99_500.0,
            "starting_capital_usd": 100_000.0,
            "return_pct": -0.5,
            "active_positions": 4,
            "ticks": 120,
            "nav_guard_triggered": True,
            "positions": {"BTC": {"notional_usd": 5000.0}, "ETH": {"notional_usd": 5000.0}},
        },
    )
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    pd.DataFrame(
        [
            {"ts_ms": now_ms - 3_600_000, "equity_usd": 100_000.0, "active_positions": 4},
            {"ts_ms": now_ms - 60_000, "equity_usd": 99_500.0, "active_positions": 4},
        ]
    ).to_parquet(tmp_path / "hl_metamodel" / "ticks.parquet", index=False)
    _write_json(
        tmp_path / "hl_worker_status.json",
        {
            "heartbeat_utc": datetime.now(tz=timezone.utc).isoformat(),
            "jobs": [{"name": "metamodel_paper", "enabled": False, "state": "disabled"}],
        },
    )
    app = create_app(data_root=tmp_path, warmup=False)
    client = TestClient(app)

    ov = client.get("/api/v1/overview").json()
    assert ov["paper_positions"] == []
    assert ov["paper"]["disabled"] is True
    assert ov["paper"]["active_positions"] == 0
    assert ov["paper"]["nav_guard_triggered"] is False
    assert ov["paper"]["equity_usd"] == 99_500.0

    metrics_txt = client.get("/metrics").text
    assert "hl_metamodel_paper_active_positions 0" in metrics_txt
    assert 'strategy="metamodel_5bps"' in metrics_txt
    # Direct render_prometheus_metrics check
    rendered = render_prometheus_metrics(ov, analytics=None)
    assert "hl_metamodel_paper_active_positions 0" in rendered


# ---------------------------------------------------------------------------
# 5. live_desk.py & api/app.py: jti revocation, arb-spreads/depth force & rate-limit, public SPA
# ---------------------------------------------------------------------------


def test_revoked_api_token_jti_rejected_with_401(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_SESSION_SECRET", "test-secret-key-for-wave8-revocation")
    auth = SiweAuthManager()
    claims = SessionClaims(
        address="0x1111111111111111111111111111111111111111",
        issued_at_s=1_700_000_000.0,
        expires_at_s=1_800_000_000.0,
        is_admin=False,
        admin_lock_enabled=False,
    )
    api_claims, raw_tok = auth.mint_api_token(claims, ttl_days=7)

    app = create_app(data_root=tmp_path, auth_manager=auth, warmup=False)
    client = TestClient(app)

    ok_res = client.get("/api/v1/auth/api-token/verify", headers={"Authorization": f"Bearer {raw_tok}"})
    assert ok_res.status_code == 200
    assert ok_res.json()["valid"] is True

    monkeypatch.setenv("HL_REVOKED_API_TOKEN_JTIS", f"other_jti, {api_claims.jti}")
    rev_res = client.get("/api/v1/auth/api-token/verify", headers={"Authorization": f"Bearer {raw_tok}"})
    assert rev_res.status_code == 401
    acct_res = client.get("/api/v1/live/account", headers={"Authorization": f"Bearer {raw_tok}"})
    assert acct_res.status_code == 401


def test_arb_endpoints_ignore_anon_force_rate_limit_and_preserve_public_spa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_SESSION_SECRET", "test-secret-key-for-wave8-arb")
    monkeypatch.setenv("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "3")
    auth = SiweAuthManager()
    claims = SessionClaims(
        address="0x1111111111111111111111111111111111111111",
        issued_at_s=1_700_000_000.0,
        expires_at_s=1_800_000_000.0,
        is_admin=False,
        admin_lock_enabled=False,
    )
    _, raw_tok = auth.mint_api_token(claims, ttl_days=7)

    observed_spread_forces: list[bool] = []
    observed_depth_forces: list[bool] = []

    class _StubLiveDesk:
        def get_live_arb_spreads(self, **kwargs: Any) -> dict[str, Any]:
            observed_spread_forces.append(bool(kwargs.get("force")))
            return {"cache_hit": False, "rows": []}

        def get_live_arb_depth(self, coin: str, venue: str, **kwargs: Any) -> dict[str, Any]:
            observed_depth_forces.append(bool(kwargs.get("force")))
            return {"coin": coin, "venue": venue}

    app = create_app(data_root=tmp_path, auth_manager=auth, live_service=_StubLiveDesk(), warmup=False)  # type: ignore[arg-type]
    client = TestClient(app)

    # 1. Anonymous force=true is ignored
    r1 = client.get("/api/v1/live/arb-spreads?force=true")
    assert r1.status_code == 200
    assert observed_spread_forces[-1] is False

    # 2. Authenticated force=true is honored
    r2 = client.get("/api/v1/live/arb-spreads?force=true", headers={"Authorization": f"Bearer {raw_tok}"})
    assert r2.status_code == 200
    assert observed_spread_forces[-1] is True

    # 3. Anonymous arb-depth force=true is ignored (3rd request within limit=3)
    r3 = client.get("/api/v1/live/arb-depth?coin=BTC&venue=binance&force=true")
    assert r3.status_code == 200
    assert observed_depth_forces[-1] is False

    # 4. 4th request exceeds per-IP limit=3 -> 429
    r4 = client.get("/api/v1/live/arb-spreads")
    assert r4.status_code == 429

    # 5. Public SPA endpoints remain unaffected without auth
    for ep in ("/api/v1/overview", "/api/v1/analytics", "/api/v1/trades", "/api/v1/payback"):
        resp = client.get(ep)
        assert resp.status_code == 200, f"{ep} returned {resp.status_code}"
