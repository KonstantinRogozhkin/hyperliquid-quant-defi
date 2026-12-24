"""Wave 1-3 regression tests for Telemetry Diagnostics, Doctor, Risk Stress, Counterfactuals & Updates.

Covers:
  - H7: XSec open-position partial trim reconciliation (zero drift), strict <=120s open event
        & ring-buffer t+0h guard, closed XSec partial-trim timeline reconciliation without
        double-counting Stat-Arb.
  - H10: Gate reason normalization priority (wide_spread_hard_cap != margin_cap, detail recovery),
         safety gate classification excluded from tunable missed opportunities, and
         hl_counterfactual safety filtering + fair per-strategy/per-symbol pending_gates quota.
  - H12: Canonical compute_position_excess_roe_vs_tier0 / iter_open_positions_excess_roe
         (prefer_ewma >= 6h, includes boros_paper) shared by Doctor INV-04 & metrics bundle;
         INV-06 directional/XSec zero-churn low-cost WARN calibration preserving LEGACY_ITD fallback.
  - M7: Execution order funnel fallback to hl_order_ledger/summary.json (venue="hl_shadow_ledger")
        and missed_fills baseline when live/testnet order logs are empty.
  - M1: Venue margin headroom without algebraic v_l/v_l cancellation, crisis_cta net BTC short
        in ex-ante net_btc_beta, and dedicated xsec_statarb_dispersion_shock scenario.
  - M5: deploy_epochs.portfolio_summary aggregates active_sleeves/trades/hours from eligible sleeves
        while keeping authoritative PnL/fees from autopilot_ep.
  - M9: /api/v1/trades opened_at & closed_at formatted in canonical UTC Z ISO-8601.
  - L5: /api/v1/updates canonicalizes legacy short aliases (spot_perp -> spot_perp_paper, etc.).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import pytest

from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_diagnostics_doctor import ensure_deploy_epoch_file
from hl_quant.hl_strategy_updates import build_strategy_updates_feed, canonicalize_updates_strategy_id
from hl_quant.hl_telemetry_diagnostics import (
    _compute_venue_margin_headroom,
    build_gates_diagnostics_payload,
    build_metrics_diagnostics_bundle,
    build_risk_stress_payload,
    build_trade_timeline_payload,
    build_trades_payload,
    compute_deploy_epoch_comparison,
    compute_execution_funnel_and_te,
    compute_position_excess_roe_vs_tier0,
    finalize_closed_position_timeline,
    iter_open_positions_excess_roe,
    make_trade_id,
    normalize_gate_reason,
    persist_closed_trade_timeline,
    record_gate_rejection,
    stamp_strategy_tick_artifacts,
)

_ISO_Z_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


# ---------------------------------------------------------------------------
# H7: XSec open partial trim reconciliation & 3 timeline bugs
# ---------------------------------------------------------------------------


def test_h7_open_xsec_position_folds_partial_trims_zero_drift(tmp_path: Path) -> None:
    """Still-open XSec positions with PARTIAL_CLOSE trims must include trim PnL/fees/funding in open_rows."""
    t0 = 1_796_000_000_000
    h = 3_600_000

    # Open HYPE position had 2 realized PARTIAL_CLOSE trims totaling +$108.33 net (+$112.00 price, +$1.33 funding, -$5.00 RT cost)
    # Remaining open slice has +$41.67 net (+$45.00 price, +$0.67 funding, -$4.00 cost)
    # Closed SOL position had +$25.00 net
    # Total equity delta = 108.33 + 41.67 + 25.00 = +$175.00 -> equity_usd = $25,175.00
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_175.0,
            "last_tick_ms": t0 + 12 * h,
            "positions": {
                "HYPE": {
                    "coin": "HYPE",
                    "side": "long",
                    "notional_usd": 5_000.0,
                    "signed_notional_usd": 5_000.0,
                    "opened_ms": t0,
                    "hours_held": 12.0,
                    "cum_price_pnl_usd": 45.0,
                    "cum_funding_usd": 0.67,
                    "cum_cost_usd": 4.0,
                    "net_pnl_usd": 41.67,
                }
            },
        },
    )
    _write_parquet(
        tmp_path / "hl_xsec_alpha_paper" / "trades.parquet",
        [
            {"ts_ms": t0, "action": "OPEN", "coin": "HYPE", "side": "long", "notional_usd": 10_000.0, "cost_usd": 8.0},
            {
                "ts_ms": t0 + 4 * h,
                "action": "PARTIAL_CLOSE",
                "coin": "HYPE",
                "side": "long",
                "notional_usd": 3_000.0,
                "cost_usd": 1.5,
                "round_trip_cost_usd": 3.0,
                "funding_pnl_usd": 0.83,
                "basis_pnl_usd": 67.17,
                "final_net_pnl_usd": 65.00,
            },
            {
                "ts_ms": t0 + 8 * h,
                "action": "PARTIAL_CLOSE",
                "coin": "HYPE",
                "side": "long",
                "notional_usd": 2_000.0,
                "cost_usd": 1.0,
                "round_trip_cost_usd": 2.0,
                "funding_pnl_usd": 0.50,
                "basis_pnl_usd": 44.83,
                "final_net_pnl_usd": 43.33,
            },
            {"ts_ms": t0, "action": "OPEN", "coin": "SOL", "side": "short", "notional_usd": 4_000.0, "cost_usd": 2.0},
            {
                "ts_ms": t0 + 6 * h,
                "action": "CLOSE",
                "coin": "SOL",
                "side": "short",
                "notional_usd": 4_000.0,
                "hours_held": 6.0,
                "cost_usd": 2.0,
                "round_trip_cost_usd": 4.0,
                "funding_pnl_usd": 1.0,
                "basis_pnl_usd": 28.0,
                "final_net_pnl_usd": 25.0,
                "exit_reason": "signal_flip",
            },
        ],
    )

    payload = build_trades_payload(tmp_path, strategy="xsec_alpha_paper", status="all", limit=50)
    rows = payload["trades"]
    open_hype = next(r for r in rows if r["status"] == "open" and r["pair"] == "HYPE")
    closed_sol = next(r for r in rows if r["status"] == "closed" and r["pair"] == "SOL")

    assert open_hype["net_pnl_usd"] == pytest.approx(150.0, abs=1e-3)
    assert open_hype["funding_pnl_usd"] == pytest.approx(2.0, abs=1e-3)
    assert open_hype["basis_pnl_usd"] == pytest.approx(157.0, abs=1e-3)
    assert open_hype["round_trip_cost_usd"] == pytest.approx(9.0, abs=1e-3)
    assert open_hype["net_pnl_usd"] + closed_sol["net_pnl_usd"] == pytest.approx(175.0, abs=1e-3)

    # Also verify NO double-counting when state.json pos ALSO has partial_realized_* fields
    st_path = tmp_path / "hl_xsec_alpha_paper" / "state.json"
    st_doc = json.loads(st_path.read_text(encoding="utf-8"))
    st_doc["positions"]["HYPE"]["partial_realized_pnl_usd"] = 108.33
    st_doc["positions"]["HYPE"]["partial_realized_funding_usd"] = 1.33
    st_doc["positions"]["HYPE"]["partial_realized_fees_usd"] = 5.0
    st_doc["positions"]["HYPE"]["partial_realized_cost_usd"] = 5.0
    st_doc["positions"]["HYPE"]["partial_realized_gross_pnl_usd"] = 113.33
    _write_json(st_path, st_doc)

    payload2 = build_trades_payload(tmp_path, strategy="xsec_alpha_paper", status="open", limit=50)
    open_hype2 = payload2["trades"][0]
    assert open_hype2["net_pnl_usd"] == pytest.approx(150.0, abs=1e-3)


def test_h7_timeline_open_event_strict_120s_and_ring_buffer_t_plus_h_guard(tmp_path: Path) -> None:
    """event='open' must only emit when |eff_ts - open_ms| <= 120s; legacy t+8.0h open labels are stripped."""
    t0 = 1_796_000_000_000
    h = 3_600_000

    # 1. stamp_strategy_tick_artifacts: fresh position at t0 + 60s -> emits event="open";
    #    8h-old position with empty timeline_snapshots -> must NOT emit event="open"
    st: dict[str, Any] = {
        "positions": {
            "FRESH": {"coin": "FRESH", "opened_ms": t0, "cum_cost_usd": 2.0, "net_pnl_usd": -2.0},
            "STALE": {"coin": "STALE", "opened_ms": t0 - 8 * h, "cum_cost_usd": 2.0, "net_pnl_usd": 15.0},
        }
    }
    stamp_strategy_tick_artifacts(st, [], build_sha="sha_h7", ts_ms=t0 + 60_000)

    fresh_snaps = st["positions"]["FRESH"]["timeline_snapshots"]
    stale_snaps = st["positions"]["STALE"]["timeline_snapshots"]
    assert len(fresh_snaps) == 1 and fresh_snaps[0].get("event") == "open"
    assert len(stale_snaps) == 1 and stale_snaps[0].get("event") is None

    # 2. _ensure_ring_buffer_open: persisted legacy snapshot at t+8.0h mislabeled event="open"
    tid = make_trade_id("xsec_alpha_paper", "DOGE", t0)
    persist_closed_trade_timeline(
        tmp_path / "hl_xsec_alpha_paper",
        trade_id=tid,
        strategy_id="xsec_alpha_paper",
        pair="DOGE",
        snapshots=[
            {
                "t_plus_h": 8.0,
                "ts_ms": t0 + 8 * h,
                "cum_funding_usd": 1.0,
                "cum_fees_usd": -2.0,
                "net_pnl_usd": 12.0,
                "event": "open",
            },
            {
                "t_plus_h": 12.0,
                "ts_ms": t0 + 12 * h,
                "cum_funding_usd": 1.5,
                "cum_fees_usd": -4.0,
                "net_pnl_usd": 20.0,
                "event": "exit:signal_flip",
            },
        ],
    )
    tl = build_trade_timeline_payload(tmp_path, tid)
    assert tl is not None
    snaps = tl["snapshots"]
    assert len(snaps) == 3
    assert snaps[0]["event"] == "open"
    assert snaps[0]["t_plus_h"] == 0.0
    assert snaps[1]["t_plus_h"] == 8.0
    assert snaps[1].get("event") is None  # bogus open stripped!
    assert snaps[2]["event"] == "exit:signal_flip"


def test_h7_closed_xsec_timeline_reconciles_partial_trims_without_double_counting_statarb(tmp_path: Path) -> None:
    """Closed XSec timeline with PARTIAL_CLOSE reconciles kPEPE ($127.54 -> $222.40); Stat-Arb is not double-counted."""
    t0 = 1_796_000_000_000
    h = 3_600_000

    # kPEPE: OPEN -> PARTIAL_CLOSE (+$94.86 net, $1.20 funding, $2.50 RT cost) -> CLOSE (+$127.54 net, $1.80 funding, $3.50 RT cost)
    # Whole trade in /api/v1/trades = +$222.40 net, +$3.00 funding, $6.00 RT cost
    _write_parquet(
        tmp_path / "hl_xsec_alpha_paper" / "trades.parquet",
        [
            {"ts_ms": t0, "action": "OPEN", "coin": "kPEPE", "side": "long", "notional_usd": 10_000.0, "cost_usd": 3.0},
            {
                "ts_ms": t0 + 5 * h,
                "action": "PARTIAL_CLOSE",
                "coin": "kPEPE",
                "side": "long",
                "notional_usd": 4_000.0,
                "cost_usd": 1.3,
                "round_trip_cost_usd": 2.5,
                "funding_pnl_usd": 1.2,
                "basis_pnl_usd": 96.16,
                "final_net_pnl_usd": 94.86,
            },
            {
                "ts_ms": t0 + 10 * h,
                "action": "CLOSE",
                "coin": "kPEPE",
                "side": "long",
                "notional_usd": 6_000.0,
                "hours_held": 10.0,
                "cost_usd": 1.7,
                "round_trip_cost_usd": 3.5,
                "funding_pnl_usd": 1.8,
                "basis_pnl_usd": 129.24,
                "final_net_pnl_usd": 127.54,
                "exit_reason": "signal_flip",
            },
        ],
    )
    tid = make_trade_id("xsec_alpha_paper", "kPEPE", t0)
    # Legacy persisted closed timeline only recorded remaining slice ($127.54)
    persist_closed_trade_timeline(
        tmp_path / "hl_xsec_alpha_paper",
        trade_id=tid,
        strategy_id="xsec_alpha_paper",
        pair="kPEPE",
        snapshots=[
            {"t_plus_h": 0.0, "ts_ms": t0, "cum_funding_usd": 0.0, "cum_fees_usd": -3.0, "net_pnl_usd": -3.0, "event": "open"},
            {"t_plus_h": 6.0, "ts_ms": t0 + 6 * h, "cum_funding_usd": 0.9, "cum_fees_usd": -1.8, "net_pnl_usd": 80.0},
            {"t_plus_h": 10.0, "ts_ms": t0 + 10 * h, "cum_funding_usd": 1.8, "cum_fees_usd": -3.5, "net_pnl_usd": 127.54, "event": "exit:signal_flip"},
        ],
    )

    tr_doc = build_trades_payload(tmp_path, strategy="xsec_alpha_paper", status="closed", limit=20)
    kpepe_tr = next(r for r in tr_doc["trades"] if r["pair"] == "kPEPE")
    assert kpepe_tr["net_pnl_usd"] == pytest.approx(222.40, abs=1e-2)

    tl = build_trade_timeline_payload(tmp_path, tid)
    assert tl is not None
    assert tl["snapshots"][-1]["net_pnl_usd"] == pytest.approx(222.40, abs=1e-2)
    assert tl["snapshots"][-1]["cum_funding_usd"] == pytest.approx(3.0, abs=1e-2)
    assert tl["snapshots"][-1]["cum_fees_usd"] == pytest.approx(-6.0, abs=1e-2)
    # Intermediate snapshot after t+5h partial trim also reconciled (+94.86)
    assert tl["snapshots"][1]["net_pnl_usd"] == pytest.approx(174.86, abs=1e-2)

    # Stat-Arb already passes whole_net_pnl to finalize_closed_position_timeline -> must NOT double-count!
    _write_parquet(
        tmp_path / "hl_stat_arb_paper" / "trades.parquet",
        [
            {"ts_ms": t0, "action": "OPEN", "pair": "ETH-SOL", "notional_usd": 10_000.0, "cost_usd": 4.0},
            {
                "ts_ms": t0 + 3 * h,
                "action": "PARTIAL_CLOSE",
                "pair": "ETH-SOL",
                "notional_usd": 5_000.0,
                "cost_usd": 2.0,
                "round_trip_cost_usd": 4.0,
                "funding_pnl_usd": 1.0,
                "final_net_pnl_usd": 50.0,
            },
            {
                "ts_ms": t0 + 6 * h,
                "action": "CLOSE",
                "pair": "ETH-SOL",
                "notional_usd": 5_000.0,
                "hours_held": 6.0,
                "cost_usd": 2.0,
                "round_trip_cost_usd": 4.0,
                "funding_pnl_usd": 1.0,
                "final_net_pnl_usd": 30.0,
                "exit_reason": "mean_reverted",
            },
        ],
    )
    sa_pos: dict[str, Any] = {
        "pair": "ETH-SOL",
        "opened_ms": t0,
        "partial_realized_gross_pnl_usd": 54.0,
        "partial_realized_funding_usd": 1.0,
        "partial_realized_cost_usd": 4.0,
        "timeline_snapshots": [
            {"t_plus_h": 0.0, "ts_ms": t0, "cum_funding_usd": 0.0, "cum_fees_usd": -4.0, "net_pnl_usd": -4.0, "event": "open"},
        ],
    }
    finalize_closed_position_timeline(
        tmp_path / "hl_stat_arb_paper",
        strategy_id="stat_arb_paper",
        pair="ETH-SOL",
        pos=sa_pos,
        ts_ms=t0 + 6 * h,
        exit_reason="mean_reverted",
        cum_funding_usd=2.0,
        cum_fees_usd=8.0,
        net_pnl_usd=80.0,
    )
    sa_tid = make_trade_id("stat_arb_paper", "ETH-SOL", t0)
    sa_tl = build_trade_timeline_payload(tmp_path, sa_tid)
    assert sa_tl is not None
    assert sa_tl["snapshots"][-1]["net_pnl_usd"] == pytest.approx(80.0, abs=1e-2)


# ---------------------------------------------------------------------------
# H10: Gate reason classification & counterfactual pending_gates anti-starvation
# ---------------------------------------------------------------------------


def test_h10_normalize_gate_reason_priority_and_detail_recovery() -> None:
    """wide_spread_hard_cap must map to wide_spread (NOT margin_cap); detail recovers 'other' reasons."""
    assert normalize_gate_reason("wide_spread_hard_cap") == "wide_spread"
    assert normalize_gate_reason("wide_spread") == "wide_spread"
    assert normalize_gate_reason("missing_bbo_spread") == "wide_spread"
    assert normalize_gate_reason("illiquid") == "liquidity_gate"
    assert normalize_gate_reason("min_other_oi") == "liquidity_gate"
    assert normalize_gate_reason("min_oi") == "liquidity_gate"
    assert normalize_gate_reason("blacklisted") == "cooldown"
    assert normalize_gate_reason("interval_mismatch_squeeze") == "timing_gate"
    assert normalize_gate_reason("margin_cap") == "margin_cap"

    # Detail recovery when reason == "other"
    assert normalize_gate_reason("other", detail="wide_spread_hard_cap: 145bps > 80bps") == "wide_spread"
    assert normalize_gate_reason("other", detail="min_other_oi=$400k < $2.0M") == "liquidity_gate"
    assert normalize_gate_reason("other", detail="interval_mismatch_squeeze 1h vs 8h") == "timing_gate"
    assert normalize_gate_reason("other", detail="blacklisted toxic coin") == "cooldown"


def test_h10_safety_gate_classification_excludes_from_tunable_missed_opportunities(tmp_path: Path) -> None:
    """Safety rejections (wide_spread_hard_cap, min_other_oi, illiquid, blacklisted, interval_mismatch_squeeze)
    must classify as gate_class='safety' and stay out of top_missed_opportunities."""
    now_ms = 1_796_050_000_000
    st: dict[str, Any] = {"equity_usd": 50_000.0, "last_tick_ms": now_ms, "positions": {}}
    safety_cases = [
        ("ZETA", "wide_spread_hard_cap", "wide_spread_hard_cap 210bps", 4500.0),
        ("AZTEC", "min_other_oi", "min_other_oi < $1M", 3200.0),
        ("TINY", "illiquid", "illiquid order book", 1800.0),
        ("TRUMP", "blacklisted", "blacklisted coin", 900.0),
        ("SQZ", "interval_mismatch_squeeze", "interval_mismatch_squeeze 1h/8h", 750.0),
        ("REC", "other", "wide_spread_hard_cap 180bps", 600.0),
    ]
    for idx, (sym, rsn, det, apr) in enumerate(safety_cases):
        record_gate_rejection(
            st,
            ts_ms=now_ms - (idx + 1) * 60_000,
            symbol=sym,
            venue="mexc",
            apr_pct=apr,
            reason=rsn,
            detail=det,
        )
    # Plus one genuine tunable rejection
    record_gate_rejection(
        st,
        ts_ms=now_ms - 30_000,
        symbol="ETH",
        venue="bybit",
        apr_pct=42.0,
        reason="l2_slippage",
        detail="slip=7.5bps > 5.0bps",
    )
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", st)

    doc = build_gates_diagnostics_payload(tmp_path, window="24h")
    cx_row = doc["by_strategy"]["cex_dex_paper"]
    assert cx_row["pass_rate_scope"] != "cumulative_counter"
    assert "wide_spread" in cx_row["counts_by_reason"]
    assert "margin_cap" not in cx_row["counts_by_reason"]
    assert "liquidity_gate" in cx_row["counts_by_reason"]

    top_missed = doc["top_missed_opportunities"]
    assert [m["symbol"] for m in top_missed] == ["ETH"]
    assert all(m["gate_class"] == "tunable" for m in top_missed)

    top_safety = [m for m in doc["top_rejected"] if m.get("gate_class") == "safety"]
    safety_syms = {m["symbol"] for m in top_safety}
    assert {"ZETA", "AZTEC", "TINY", "TRUMP", "SQZ", "REC"}.issubset(safety_syms)
    assert all(m["gate_class"] == "safety" for m in top_safety)


def test_h10_counterfactual_filters_safety_and_prevents_mirage_starvation(tmp_path: Path) -> None:
    """Counterfactual pending_gates must exclude safety rejections and enforce fair per-strategy round-robin quota."""
    t0 = 1_796_000_000_000

    # Pre-seed a stale safety rejection in latest.json to verify pruning too
    _write_json(
        tmp_path / "hl_counterfactual" / "latest.json",
        {
            "post_exit_trades": {},
            "rejected_gates": {},
            "pending_gates": {
                f"cex_dex_paper|OLD_SAFE|mexc|{t0}": {
                    "strategy_id": "cex_dex_paper",
                    "symbol": "OLD_SAFE",
                    "venue": "mexc",
                    "apr_pct": 9999.0,
                    "reason": "wide_spread",
                    "reason_raw": "wide_spread_hard_cap",
                    "ts_ms": t0,
                }
            },
        },
    )

    # Seed cex_dex_paper with safety rejections AND 80 tunable mirage rows (ZETA/AZTEC @ 5000% APR) + 10 ETH @ 45% APR
    cx_rejs: list[dict[str, Any]] = []
    for i in range(10):
        cx_rejs.append(
            {
                "ts_ms": t0 + i * 1_000,
                "symbol": f"SAFE{i}",
                "venue": "mexc",
                "apr_pct": 8000.0,
                "reason": "wide_spread_hard_cap" if i % 2 == 0 else "min_other_oi",
                "reason_raw": "wide_spread_hard_cap" if i % 2 == 0 else "min_other_oi",
            }
        )
    for i in range(80):
        cx_rejs.append(
            {
                "ts_ms": t0 + 100_000 + i * 1_000,
                "symbol": "ZETA" if i % 2 == 0 else "AZTEC",
                "venue": "mexc",
                "apr_pct": 5000.0 - i,
                "reason": "l2_slippage",
                "reason_raw": "l2_slippage",
                "direction": "short_hl",
            }
        )
    for i in range(10):
        cx_rejs.append(
            {
                "ts_ms": t0 + 200_000 + i * 1_000,
                "symbol": "ETH",
                "venue": "bybit",
                "apr_pct": 45.0,
                "reason": "persistence",
                "reason_raw": "persistence",
                "direction": "short_hl",
            }
        )
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", {"equity_usd": 50_000.0, "recent_gate_rejections": cx_rejs})

    # Seed 4 other strategies with 15 tunable rejections each (lower APR than ZETA/AZTEC)
    other_sleeves = [
        ("hl_spot_perp_paper", "spot_perp_paper", "hyperliquid"),
        ("hl_cross_dex_paper", "cross_dex_paper", "extended"),
        ("hl_hip3_paper", "hip3_paper", "hip3"),
        ("hl_boros_paper", "boros_paper", "boros"),
    ]
    # Also pre-populate pending_gates with 220 entries across strategies to exercise the >200 quota cap directly
    pre_pending: dict[str, dict[str, Any]] = {}
    for i in range(160):
        ts_i = t0 + 500_000 + i * 1_000
        pre_pending[f"cex_dex_paper|ZETA|mexc|{ts_i}"] = {
            "strategy_id": "cex_dex_paper",
            "symbol": "ZETA",
            "venue": "mexc",
            "apr_pct": 6000.0 - i,
            "reason": "l2_slippage",
            "reason_raw": "l2_slippage",
            "ts_ms": ts_i,
        }
    for folder, sid, ven in other_sleeves:
        rejs = []
        for i in range(15):
            ts_i = t0 + 300_000 + i * 1_000
            rejs.append(
                {
                    "ts_ms": ts_i,
                    "symbol": f"TOK{i}",
                    "venue": ven,
                    "apr_pct": 30.0 + i * 0.5,
                    "reason": "ewma_gate",
                    "reason_raw": "ewma_gate",
                }
            )
            pre_pending[f"{sid}|PRE{i}|{ven}|{ts_i + 900_000}"] = {
                "strategy_id": sid,
                "symbol": f"PRE{i}",
                "venue": ven,
                "apr_pct": 25.0 + i * 0.5,
                "reason": "ewma_gate",
                "reason_raw": "ewma_gate",
                "ts_ms": ts_i + 900_000,
            }
        _write_json(tmp_path / folder / "state.json", {"equity_usd": 50_000.0, "recent_gate_rejections": rejs})

    latest_path = tmp_path / "hl_counterfactual" / "latest.json"
    cur_latest = json.loads(latest_path.read_text(encoding="utf-8"))
    cur_latest["pending_gates"].update(pre_pending)
    _write_json(latest_path, cur_latest)

    res = evaluate_counterfactuals(tmp_path, now_ms=t0 + 3_600_000)
    pending = res["pending_gates"]
    assert len(pending) == 200

    # No safety rejections survived (neither ingested nor pre-existing OLD_SAFE)
    assert all(p.get("symbol") != "OLD_SAFE" for p in pending.values())
    assert all(not str(p.get("symbol") or "").startswith("SAFE") for p in pending.values())

    # Fair per-strategy quota: NONE of the 4 lower-APR strategies were starved!
    counts_by_strat: dict[str, int] = {}
    for p in pending.values():
        s = str(p["strategy_id"])
        counts_by_strat[s] = counts_by_strat.get(s, 0) + 1
    for _folder, sid, _ven in other_sleeves:
        assert counts_by_strat.get(sid, 0) >= 20, f"{sid} starved: {counts_by_strat}"
    assert counts_by_strat["cex_dex_paper"] < 120  # ZETA could not monopolize all 200 slots
    # Non-mirage ETH in cex_dex_paper also preserved alongside ZETA/AZTEC
    cx_syms = {p["symbol"] for p in pending.values() if p["strategy_id"] == "cex_dex_paper"}
    assert "ETH" in cx_syms


# ---------------------------------------------------------------------------
# H12 & M7: Canonical excess_roe helper, INV-06 calibration & shadow ledger fallback
# ---------------------------------------------------------------------------


def test_h12_canonical_excess_roe_includes_boros_and_matches_doctor_and_metrics_bundle(tmp_path: Path) -> None:
    """Doctor INV-04 and build_metrics_diagnostics_bundle must produce identical excess ROE (incl. boros_paper & EWMA)."""
    tier0_apr = 6.0
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "gross_equity_usd": 100_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": tier0_apr},
            "sleeves": [],
        },
    )
    # 1. Spot+Perp held 12h (>=6h -> prefer_ewma=True!): spot APR=+15% (would look fine) but EWMA APR=+2% -> ROE on locked < tier0!
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {
                "ETH": {
                    "coin": "ETH",
                    "hours_held": 12.0,
                    "spot_notional_usd": 10_000.0,
                    "perp_notional_usd": 10_000.0,
                    "perp_margin_usd": 5_000.0,
                    "live_spread_apr_pct": 15.0,
                    "ewma_spread_apr_pct": 2.0,
                }
            },
        },
    )
    # 2. Boros position held 10h with collateral_posted_usd -> must be included in BOTH Doctor INV-04 & metrics bundle!
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 20_000.0,
            "positions": {
                "m_btc": {
                    "symbol": "BTC-YU-JUN",
                    "hours_held": 10.0,
                    "notional_usd": 20_000.0,
                    "collateral_posted_usd": 5_000.0,
                    "live_spread_apr_pct": 1.0,
                    "ewma_spread_apr_pct": 1.0,
                }
            },
        },
    )

    # Direct helper check
    ce_eth = compute_position_excess_roe_vs_tier0(
        {
            "hours_held": 12.0,
            "spot_notional_usd": 10_000.0,
            "perp_notional_usd": 10_000.0,
            "perp_margin_usd": 5_000.0,
            "live_spread_apr_pct": 15.0,
            "ewma_spread_apr_pct": 2.0,
        },
        tier0_apr_pct=tier0_apr,
    )
    assert ce_eth is not None
    # EWMA 2.0% * (10k / 15k) = 1.33% locked ROE - 6.0% Tier-0 = -4.67%
    assert ce_eth["excess_roe_vs_tier0_pct"] == pytest.approx(-4.67, abs=0.05)

    canonical_rows = iter_open_positions_excess_roe(tmp_path, tier0_apr_pct=tier0_apr)
    by_key = {(r["strategy"], r["coin"]): r["excess_roe_pct"] for r in canonical_rows}
    assert ("spot_perp_paper", "ETH") in by_key
    assert ("boros_paper", "BTC-YU-JUN") in by_key
    # Boros: 1.0% * (20k / 5k) = 4.0% locked ROE - 6.0% Tier-0 = -2.0%
    assert by_key[("boros_paper", "BTC-YU-JUN")] == pytest.approx(-2.0, abs=0.05)

    # Compare Doctor INV-04 vs build_metrics_diagnostics_bundle -> zero divergence!
    invs, _, _ = evaluate_system_invariants(tmp_path, window="24h")
    inv04 = next(x for x in invs if x["id"] == "INV-04")
    assert inv04["status"] == "FAIL"
    doc_map = {(p["strategy_id"], p["pair"]): p["excess_roe_vs_tier0_pct"] for p in inv04["evidence"]["positions"]}

    bundle = build_metrics_diagnostics_bundle(tmp_path)
    met_map = {(p["strategy"], p["coin"]): p["excess_roe_pct"] for p in bundle["position_excess_roe_vs_tier0"]}

    assert doc_map == met_map == by_key


def test_h12_inv06_directional_zero_churn_low_cost_downgraded_to_warn_preserving_legacy_and_churn(tmp_path: Path) -> None:
    """INV-06 downgrades zero-churn low-cost directional/XSec down days to WARN while keeping FAIL for churn/high-cost/carry."""
    now_ms = 1_796_050_000_000

    # Case 1: xsec_alpha_paper has 6 closed trades in 24h, 0% premature exits, negative gross PnL, low fee (10 bps of notional) -> WARN (NOT critical!)
    ws1 = tmp_path / "ws_soft_warn"
    _write_parquet(
        ws1 / "hl_xsec_alpha_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 3_600_000,
                "coin": f"ALT{i}",
                "notional_usd": 5_000.0,
                "hours_held": 18.0,
                "round_trip_cost_usd": 5.0,  # 10 bps of $5k notional (< 30 bps threshold)
                "funding_pnl_usd": 0.5,
                "basis_pnl_usd": -25.0,
                "final_net_pnl_usd": -29.5,
                "exit_reason": "signal_flip",
            }
            for i in range(6)
        ],
    )
    invs1, _, _ = evaluate_system_invariants(ws1, window="24h", now_ms=now_ms)
    inv06_1 = next(x for x in invs1 if x["id"] == "INV-06")
    assert inv06_1["status"] == "WARN"
    assert inv06_1["severity"] == "warning"
    assert inv06_1["evidence"]["directional_zero_churn_soft_only"] is True
    assert inv06_1["evidence"]["offenders"][0]["soft_warning"] is True

    # Case 2: Same xsec_alpha_paper with excessive fees (>=30 bps of notional) -> STILL FAIL / critical!
    ws2 = tmp_path / "ws_high_cost"
    _write_parquet(
        ws2 / "hl_xsec_alpha_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 3_600_000,
                "coin": f"ALT{i}",
                "notional_usd": 5_000.0,
                "hours_held": 18.0,
                "round_trip_cost_usd": 20.0,  # 40 bps of $5k notional (>= 30 bps -> real fee burn!)
                "funding_pnl_usd": 0.0,
                "basis_pnl_usd": -10.0,
                "final_net_pnl_usd": -30.0,
                "exit_reason": "signal_flip",
            }
            for i in range(6)
        ],
    )
    invs2, _, _ = evaluate_system_invariants(ws2, window="24h", now_ms=now_ms)
    inv06_2 = next(x for x in invs2 if x["id"] == "INV-06")
    assert inv06_2["status"] == "FAIL"
    assert inv06_2["severity"] == "critical"

    # Case 3: Carry sleeve (spot_perp_paper) with 0% premature exits and gross <= 0 -> STILL FAIL / critical!
    ws3 = tmp_path / "ws_carry_burn"
    _write_parquet(
        ws3 / "hl_spot_perp_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 3_600_000,
                "base_symbol": f"C{i}",
                "notional_usd": 10_000.0,
                "hours_held": 24.0,
                "round_trip_cost_usd": 8.0,
                "funding_pnl_usd": -5.0,
                "final_net_pnl_usd": -13.0,
                "exit_reason": "spread_inverted",
            }
            for i in range(6)
        ],
    )
    invs3, _, _ = evaluate_system_invariants(ws3, window="24h", now_ms=now_ms)
    inv06_3 = next(x for x in invs3 if x["id"] == "INV-06")
    assert inv06_3["status"] == "FAIL"
    assert inv06_3["severity"] == "critical"

    # Case 4: Legacy ITD fallback on 24h window preserves LEGACY_ITD_CHURN_OR_COST_BURN code
    ws4 = tmp_path / "ws_legacy_itd"
    old_ms = now_ms - 5 * 86_400_000
    _write_parquet(
        ws4 / "hl_spot_perp_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": old_ms - i * 60_000,
                "base_symbol": f"L{i}",
                "notional_usd": 5_000.0,
                "hours_held": 0.2,
                "round_trip_cost_usd": 8.0,
                "funding_pnl_usd": -2.0,
                "final_net_pnl_usd": -10.0,
                "exit_reason": "below_exit_threshold",
            }
            for i in range(6)
        ],
    )
    invs4, _, _ = evaluate_system_invariants(ws4, window="24h", now_ms=now_ms)
    inv06_4 = next(x for x in invs4 if x["id"] == "INV-06")
    assert inv06_4["status"] == "WARN"
    assert inv06_4["code"] == "LEGACY_ITD_CHURN_OR_COST_BURN"
    assert inv06_4["evidence"]["legacy_itd_fallback_only"] is True


def test_m7_exec_orders_total_shadow_ledger_fallback_and_missed_fills(tmp_path: Path) -> None:
    """When live/testnet order logs are empty, compute_execution_funnel_and_te falls back to hl_order_ledger/summary.json."""
    _write_json(
        tmp_path / "hl_order_ledger" / "summary.json",
        {
            "alo_submitted_count": 42,
            "alo_rejected_count": 3,
            "alo_cancelled_count": 11,
            "filled_count": 28,
            "signal_to_ack_ms": {"p50": 18.0, "p95": 44.5, "latest": 21.0},
        },
    )

    out = compute_execution_funnel_and_te(tmp_path)
    assert "hl_shadow_ledger" in out["exec_orders_total"]
    assert out["exec_orders_total"]["hl_shadow_ledger"] == {
        "submitted": 42,
        "alo_rejected_cross": 3,
        "canceled_stale": 11,
        "filled_full": 28,
    }
    assert out["ack_latency_p95_ms"]["hl_shadow_ledger"] == pytest.approx(44.5)
    assert out["tracking_error_components_bps"]["missed_fills"] == 0.0

    # Also verified via build_metrics_diagnostics_bundle (consumed by /metrics -> Panels #95 & #100)
    bundle = build_metrics_diagnostics_bundle(tmp_path)
    assert bundle["exec_orders_total"]["hl_shadow_ledger"]["submitted"] == 42
    assert "missed_fills" in bundle["tracking_error_components_bps"]

    # When live testnet orders ARE present, hl_testnet is reported and shadow fallback does not override
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"placed_count": 5, "rejected_count": 1, "cancelled_count": 0, "filled_count": 4, "ack_latency_ms": 30.0}) + "\n",
        encoding="utf-8",
    )
    out_live = compute_execution_funnel_and_te(tmp_path)
    assert "hl_testnet" in out_live["exec_orders_total"]
    assert out_live["exec_orders_total"]["hl_testnet"]["submitted"] == 6  # 5 accepted + 1 rejected
    assert "hl_shadow_ledger" not in out_live["exec_orders_total"]


# ---------------------------------------------------------------------------
# M1: Risk Stress headroom cancellation, crisis_cta net_btc_beta & dispersion shock
# ---------------------------------------------------------------------------


def test_m1_venue_margin_headroom_no_algebraic_cancellation(tmp_path: Path) -> None:
    """CEX venue headroom must reflect true per-venue exposure/caps instead of identical v_l/v_l cancellation."""
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 100_000.0,  # $50k HL, $50k external CEX pool split by cap weights (5*0.25 + 0.15 = 1.40)
            "positions": {
                "BTC@bybit": {"cex_venue": "bybit", "margin_locked_usd": 14_000.0},   # $7k ext locked on ~$8,928.57 eq -> ~21.6%
                "ETH@binance": {"cex_venue": "binance", "margin_locked_usd": 8_000.0},  # $4k ext locked -> ~55.2%
                "SOL@okx": {"cex_venue": "okx", "margin_locked_usd": 4_000.0},         # $2k ext locked -> ~77.6%
                "ARB@bitget": {"cex_venue": "bitget", "margin_locked_usd": 2_000.0},   # $1k ext locked -> ~88.8%
                "OP@gate": {"cex_venue": "gate", "margin_locked_usd": 1_000.0},        # $500 ext locked -> ~94.4%
                "DOGE@mexc": {"cex_venue": "mexc", "margin_locked_usd": 8_000.0},      # $4k ext locked on ~$5,357.14 eq (0.15 cap) -> ~25.3%
            },
        },
    )
    hr = _compute_venue_margin_headroom(tmp_path, overview=None)
    cex_vals = [hr[v] for v in ("bybit", "binance", "okx", "bitget", "gate", "mexc")]
    # Strictly distinct headroom across venues (NOT all identical!)
    assert len(set(cex_vals)) == 6
    assert hr["bybit"] < hr["binance"] < hr["okx"] < hr["bitget"] < hr["gate"]
    # MEXC has same $4k ext locked as Binance, yet tighter 0.15 cap -> strictly lower headroom than Binance!
    assert hr["mexc"] < hr["binance"]
    assert hr["bybit"] == pytest.approx(21.6, abs=0.1)
    assert hr["mexc"] == pytest.approx(25.33, abs=0.1)


def test_m1_crisis_cta_net_btc_short_feeds_ex_ante_beta(tmp_path: Path) -> None:
    """crisis_cta net BTC short (-$2,442) must flow into ex-ante net_btc_beta & BTC spot shock scenarios."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 225_000.0,
                "crisis_cta": 25_000.0,
            },
            "cta_state": {
                "positions_qty": {"BTC": -0.036},
                "last_closes": {"BTC": 67_833.33333333333},  # -$2,442.00 net BTC short
                "weights": {},
            },
        },
    )
    stress = build_risk_stress_payload(tmp_path, analytics=None)
    lt = stress["lookthrough"]
    # -$2,442 / $250,000 = -0.009768 -> rounded to -0.0098
    assert lt["net_btc_beta"] == pytest.approx(-0.0098, abs=1e-4)
    by_sc = {s["scenario"]: s for s in stress["scenarios"]}
    # Net short BTC profits on BTC -20% and loses on BTC +20%
    assert by_sc["btc_down_20"]["portfolio_pnl_usd"] > 450.0
    assert by_sc["btc_up_20"]["portfolio_pnl_usd"] < -450.0


def test_m1_xsec_statarb_dispersion_shock_scenario(tmp_path: Path) -> None:
    """Stress payload adds dedicated xsec_statarb_dispersion_shock hurting XSec + Stat-Arb legs simultaneously."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 200_000.0,
            "gross_equity_usd": 200_000.0,
            "net_equity_usd": 200_000.0,
            "sleeve_allocations_usd": {
                "xsec_alpha_paper": 50_000.0,
                "stat_arb_paper": 30_000.0,
                "tier0_lending_reserve": 120_000.0,
            },
        },
    )
    # xsec standalone $50k (scale=1.0), gross notional $60k
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {
                "SOL": {"coin": "SOL", "signed_notional_usd": 30_000.0, "notional_usd": 30_000.0},
                "DOGE": {"coin": "DOGE", "signed_notional_usd": -30_000.0, "notional_usd": 30_000.0},
            },
        },
    )
    # stat_arb standalone $60k (scale=0.5 for $30k alloc), 1 pair with $20k per leg ($40k gross -> $20k scaled gross)
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 60_000.0,
            "positions": {
                "ETH-SOL": {"pair": "ETH-SOL", "leg_notional_usd": 20_000.0},
            },
        },
    )

    stress = build_risk_stress_payload(tmp_path, analytics=None)
    by_sc = {s["scenario"]: s for s in stress["scenarios"]}
    assert "xsec_statarb_dispersion_shock" in by_sc
    disp = by_sc["xsec_statarb_dispersion_shock"]
    # Total scaled gross notional = $60k + $20k = $80k -> -5% shock = -$4,000.00 (-2.0% of $200k)
    assert disp["dispersion_gross_notional_usd"] == pytest.approx(80_000.0, abs=0.01)
    assert disp["portfolio_pnl_usd"] == pytest.approx(-4_000.0, abs=0.01)
    assert disp["portfolio_pnl_pct"] == pytest.approx(-2.0, abs=0.01)


# ---------------------------------------------------------------------------
# M5, M9, L5: Deploy epochs summary, UTC Z ISO-8601 trades, Updates canonical IDs
# ---------------------------------------------------------------------------


def test_m5_deploy_epochs_portfolio_summary_aggregates_sleeves_activity_with_autopilot_pnl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """deploy_epochs.portfolio_summary keeps PnL/fees from autopilot_ep while aggregating sleeves/trades/hours."""
    monkeypatch.setenv("HL_BUILD_SHA", "sha_m5")
    t0 = 1_796_000_000_000
    h = 3_600_000
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_m5", now_ms=t0)

    # Autopilot has only 1 tick in current epoch (duration_hours=0.0, trades=0) with authoritative portfolio PnL & fees
    _write_parquet(
        tmp_path / "hl_autopilot" / "ticks.parquet",
        [
            {"ts_ms": t0 - 2 * h, "equity_usd": 250_000.0, "rebalance_cost_usd": 10.0, "build_sha": "sha_old", "config_hash": "a0"},
            {"ts_ms": t0, "equity_usd": 249_957.50, "rebalance_cost_usd": 6.25, "build_sha": "sha_m5", "config_hash": "a1"},
        ],
    )
    # 3 eligible sleeves have active ticks spanning 14.5h and 7 closed trades in sha_m5
    for folder, n_tr, dur_h in (
        ("hl_spot_perp_paper", 2, 10.0),
        ("hl_cex_dex_paper", 3, 14.5),
        ("hl_xsec_alpha_paper", 2, 12.0),
    ):
        _write_parquet(
            tmp_path / folder / "ticks.parquet",
            [
                {"ts_ms": t0, "equity_usd": 50_000.0, "build_sha": "sha_m5", "config_hash": "c1"},
                {"ts_ms": t0 + int(dur_h * h), "equity_usd": 50_100.0, "build_sha": "sha_m5", "config_hash": "c1"},
            ],
        )
        _write_parquet(
            tmp_path / folder / "trades.parquet",
            [
                {
                    "ts_ms": t0 + (i + 1) * h,
                    "action": "CLOSE",
                    "coin": f"T{i}",
                    "notional_usd": 5_000.0,
                    "final_net_pnl_usd": 10.0,
                    "round_trip_cost_usd": 1.0,
                    "build_sha": "sha_m5",
                    "config_hash": "c1",
                }
                for i in range(n_tr)
            ],
        )

    res = compute_deploy_epoch_comparison(tmp_path, min_epoch_hours=1.0)
    ps = res["portfolio_summary"]
    assert ps["current_epoch_net_pnl_usd"] == pytest.approx(-42.50, abs=1e-2)
    assert ps["current_epoch_fees_usd"] == pytest.approx(6.25, abs=1e-2)
    assert ps["active_sleeves_in_current_epoch"] == 3
    assert ps["current_epoch_trades_count"] == 7
    assert ps["current_epoch_hours"] == pytest.approx(14.5, abs=0.05)


def test_m9_trades_opened_at_and_closed_at_canonical_utc_z_iso8601(tmp_path: Path) -> None:
    """All /api/v1/trades records must emit canonical UTC Z ISO-8601 opened_at and closed_at timestamps."""
    t0 = 1_796_000_000_000
    h = 3_600_000
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": t0 + 4 * h,
            "positions": {
                "ETH": {
                    "base_symbol": "ETH",
                    "opened_ms": t0,
                    "opened_at_utc": "2026-11-30 14:13 UTC",  # legacy space-separated format
                    "spot_notional_usd": 5_000.0,
                    "perp_notional_usd": 5_000.0,
                    "perp_margin_usd": 2_500.0,
                    "cum_funding_usd": 3.0,
                    "cum_cost_usd": 1.0,
                    "net_pnl_usd": 2.0,
                }
            },
        },
    )
    _write_parquet(
        tmp_path / "hl_spot_perp_paper" / "trades.parquet",
        [
            {"ts_ms": t0, "observed_at_utc": "2026-11-30 14:13 UTC", "action": "OPEN", "base_symbol": "BTC", "notional_usd": 5_000.0, "cost_usd": 1.0},
            {
                "ts_ms": t0 + 3 * h,
                "observed_at_utc": "2026-11-30 17:13 UTC",
                "action": "CLOSE",
                "base_symbol": "BTC",
                "notional_usd": 5_000.0,
                "hours_held": 3.0,
                "cost_usd": 1.0,
                "round_trip_cost_usd": 2.0,
                "funding_pnl_usd": 5.0,
                "final_net_pnl_usd": 3.0,
                "exit_reason": "below_exit_threshold",
            },
        ],
    )
    payload = build_trades_payload(tmp_path, strategy="spot_perp_paper", status="all", limit=20)
    for row in payload["trades"]:
        assert _ISO_Z_RE.match(str(row["opened_at"])), f"non-canonical opened_at: {row['opened_at']}"
        if row["status"] == "closed":
            assert _ISO_Z_RE.match(str(row["closed_at"])), f"non-canonical closed_at: {row['closed_at']}"


def test_l5_strategy_updates_canonicalizes_legacy_short_aliases(tmp_path: Path) -> None:
    """/api/v1/updates must emit canonical strategy IDs (spot_perp_paper, cross_dex_paper) while accepting alias filters."""
    t0 = 1_796_000_000_000
    assert canonicalize_updates_strategy_id("spot_perp") == "spot_perp_paper"
    assert canonicalize_updates_strategy_id("cross_dex") == "cross_dex_paper"
    assert canonicalize_updates_strategy_id("spot_perp_paper") == "spot_perp_paper"

    _write_parquet(
        tmp_path / "hl_spot_perp_paper" / "trades.parquet",
        [{"tick_ms": t0, "action": "OPEN", "base_symbol": "HYPE", "reason": "streak=2"}],
    )
    _write_parquet(
        tmp_path / "hl_cross_dex_paper" / "trades.parquet",
        [{"tick_ms": t0 + 60_000, "action": "OPEN", "coin": "ETH", "reason": "spread=35%"}],
    )

    all_events = build_strategy_updates_feed(tmp_path, limit=20)
    sids = {e["strategy_id"] for e in all_events}
    assert sids == {"spot_perp_paper", "cross_dex_paper"}
    assert "spot_perp" not in sids
    assert "cross_dex" not in sids

    # Filtering accepts both legacy short aliases and canonical IDs
    sp_short = build_strategy_updates_feed(tmp_path, strategy_id="spot_perp", limit=20)
    sp_canon = build_strategy_updates_feed(tmp_path, strategy_id="spot_perp_paper", limit=20)
    assert len(sp_short) == 1 and sp_short[0]["strategy_id"] == "spot_perp_paper"
    assert sp_canon == sp_short

    cd_short = build_strategy_updates_feed(tmp_path, strategy_id="cross_dex", limit=20)
    cd_canon = build_strategy_updates_feed(tmp_path, strategy_id="cross_dex_paper", limit=20)
    assert len(cd_short) == 1 and cd_short[0]["strategy_id"] == "cross_dex_paper"
    assert cd_canon == cd_short
