from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_hlp_delta_hedge as hlp
from hl_quant import hl_payback as pb
from hl_quant import hl_portfolio_netting as pn
from hl_quant import metrics as m
from hl_quant.api.app import ARTIFACT_FILES, create_app


def test_payback_dampens_short_window_stat_arb_mtm(tmp_path: Path) -> None:
    """4.2h of unrealized stat_arb MTM must not extrapolate into 36%+ APR."""
    now = datetime(2026, 11, 29, 23, 0, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    ov: dict[str, Any] = {
        "stat_arb_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_074.98,
            "cum_pair_pnl_usd": 98.98,
            "cum_costs_usd": 24.0,
            "positions": {
                "HYPE/SOL": {
                    "pair": "HYPE/SOL",
                    "direction": "Short HYPE / Long SOL",
                    "notional_a_usd": 9_628.14,
                    "notional_b_usd": 9_687.75,
                    "cum_cost_usd": 8.0,
                    "cum_pair_pnl_usd": 59.61,
                    "net_pnl_usd": 51.61,
                    "opened_ms": now_ms - int(4.2 * 3_600_000),
                }
            },
        }
    }
    res = pb.build_payback_payload(tmp_path, overview=ov, now_utc=now)
    sa = next(s for s in res["strategies"] if s["strategy_id"] == "stat_arb_paper")
    # 98.98 / 7.0 ~= 14.14 USD/day -> ~5.16% APR (well below the 25% short-window cap)
    assert 0.0 < sa["net_carry_per_day_usd"] <= 15.0
    assert sa["current_net_apr_pct"] <= 6.0


def test_portfolio_netting_includes_stat_arb_pairs(tmp_path: Path) -> None:
    """stat_arb_paper legs must be included and netted across pairs & with crisis_cta."""
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True, exist_ok=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "HYPE/SOL": {
                        "coin_a": "HYPE",
                        "coin_b": "SOL",
                        "sign_a": -1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                    "SOL/SUI": {
                        "coin_a": "SOL",
                        "coin_b": "SUI",
                        "sign_a": -1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ap_state = {
        "sleeve_allocations_usd": {
            "stat_arb_paper": 50_000.0,
            "crisis_cta": 20_000.0,
        },
        "cta_state": {
            "weights": {
                "HYPE": 0.25,  # +$5,000 long HYPE vs -$5,000 short HYPE from stat_arb
            }
        },
    }
    report = pn.build_autopilot_netting_snapshot(tmp_path, ap_state, now_ms=1_795_993_000_000)
    hype_row = next(r for r in report["per_coin"] if r["coin"] == "HYPE")
    assert hype_row["sleeves"]["stat_arb_paper"] == -5000.0
    assert hype_row["sleeves"]["crisis_cta"] == 5000.0
    assert hype_row["netted_offset_usd"] == 10000.0
    assert report["netting_efficiency_pct"] > 0.0
    # SOL cancels internally (+5000 from HYPE/SOL and -5000 from SOL/SUI)
    assert all(r["coin"] != "SOL" for r in report["per_coin"])


def test_risk_exposure_look_through_and_leverage_for_new_sleeves(tmp_path: Path) -> None:
    """stat_arb_paper & cex_dex_paper must appear in leverage_by_strategy and look-through venues."""
    (tmp_path / "hl_autopilot").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "net_equity_usd": 250_000.0,
                "sleeve_allocations_usd": {
                    "stat_arb_paper": 30_000.0,
                    "tier0_lending_reserve": 70_000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_stat_arb_paper").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_stat_arb_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "HYPE/SOL": {
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "sign_a": -1.0,
                        "margin_locked_usd": 10_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_cex_dex_paper").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "kPEPE": {
                        "hl_sign": 1.0,
                        "hl_notional_usd": 8_000.0,
                        "cex_notional_usd": 8_000.0,
                        "leg_notional_usd": 8_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    exp = ar.build_consolidated_risk_exposure(tmp_path)
    lev_ids = {r["id"] for r in exp["leverage_by_strategy"]}
    assert "stat_arb_paper" in lev_ids
    assert "cex_dex_paper" in lev_ids

    venue_labels = {r["label"]: r["usd"] for r in exp["venue_concentration"]}
    assert "stat_arb_paper" not in venue_labels
    assert venue_labels["HyperCore Perp (Stat-Arb)"] == 3_000.0
    assert venue_labels["Cash / USDC"] == 27_000.0


def test_metrics_emits_cex_dex_and_stat_arb_strategy_rows() -> None:
    """Prometheus output must include hl_strategy_* gauges for cex_dex_paper and stat_arb_paper."""
    ov = {
        "cex_dex_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_989.26,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 10.74,
            "positions": {
                "kPEPE": {"leg_notional_usd": 8_000.0, "live_spread_apr_pct": 22.36},
            },
        },
        "stat_arb_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_074.98,
            "cum_pair_pnl_usd": 98.98,
            "cum_costs_usd": 24.0,
            "positions": {
                "HYPE/SOL": {"notional_a_usd": 9_628.0, "notional_b_usd": 9_688.0},
            },
        },
    }
    text = m.render_prometheus_metrics(ov)
    assert 'hl_strategy_return_pct{strategy="cex_dex_paper",category="Market Neutral",mode="paper"}' in text
    assert 'hl_strategy_return_pct{strategy="stat_arb_paper",category="Market Neutral",mode="paper"}' in text
    assert 'hl_strategy_share_price{strategy="stat_arb_paper",category="Market Neutral",mode="paper"}' in text


def test_api_artifact_paths_and_mm_paper_queue_fallback(tmp_path: Path) -> None:
    """ARTIFACT_FILES tracks new sleeves and /attribution falls back to hl_mm_paper_queue."""
    for key in ("stat_arb_paper", "mm_paper_queue", "hlp_hedge", "reconciliation"):
        assert key in ARTIFACT_FILES

    mm_q_dir = tmp_path / "hl_mm_paper_queue"
    mm_q_dir.mkdir(parents=True, exist_ok=True)
    (mm_q_dir / "summary.json").write_text(json.dumps({"equity_usd": 10_000.0, "coin": "BTC"}), encoding="utf-8")

    client = TestClient(create_app(data_root=tmp_path))
    resp = client.get("/api/v1/attribution")
    assert resp.status_code == 200
    body = resp.json()
    assert body["mm_session"]["equity_usd"] == 10_000.0


def test_hlp_delta_hedge_marks_sub_minimum_hedges_not_executable() -> None:
    """Hedges smaller than min_hedge_notional_usd are flagged executable=False and excluded from drag."""
    ch = {
        "marginSummary": {"accountValue": "50000000"},
        "assetPositions": [
            {"position": {"coin": "BTC", "szi": "100", "positionValue": "6000000"}},  # scaled to 12.5k -> $1500 (exec)
            {"position": {"coin": "kLUNC", "szi": "-100", "positionValue": "9000"}},  # scaled to 12.5k -> $2.25 (too small)
        ],
    }
    rep = hlp.analyze_hlp_vault_delta(ch, autopilot_hlp_alloc_usd=12_500.0, min_hedge_notional_usd=10.0)
    btc = next(h for h in rep["recommended_hedges"] if h["coin"] == "BTC")
    klunc = next(h for h in rep["recommended_hedges"] if h["coin"] == "kLUNC")
    assert btc["executable"] is True
    assert klunc["executable"] is False
    assert rep["executable_hedges_count"] == 1
