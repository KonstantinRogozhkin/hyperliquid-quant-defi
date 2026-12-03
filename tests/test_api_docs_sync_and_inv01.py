"""Regression tests for API Docs <-> FastAPI route parity and honest legacy INV-01 reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.api.app import create_app
from hl_quant.diagnostics.doctor import evaluate_system_invariants

# Interactive SIWE browser session routes intentionally omitted from read-only API reference table
_INTERNAL_SIWE_SESSION_GET_ROUTES = frozenset(
    {
        "/api/v1/auth/nonce",
        "/api/v1/auth/session",
    }
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _normalize_fastapi_path(path: str) -> str:
    """Normalize FastAPI converter annotations like ``{trade_id:path}`` -> ``{trade_id}``."""
    return re.sub(r"\{([A-Za-z0-9_]+):[^}]+\}", r"{\1}", path)


def test_api_workspace_docs_cover_all_public_v1_get_routes() -> None:
    """CI parity guard: every public/bearer GET /api/v1/* route in app.py must be documented in ApiWorkspace.tsx."""
    root = Path(__file__).resolve().parents[1]
    tsx_path = root / "frontend" / "src" / "components" / "ApiWorkspace.tsx"
    tsx_src = tsx_path.read_text(encoding="utf-8")

    # Extract paths declared inside `API_ENDPOINTS: EndpointDoc[] = [ ... ];`
    m_block = re.search(
        r"export\s+const\s+API_ENDPOINTS\s*:\s*EndpointDoc\[\]\s*=\s*\[(?P<body>.*?)\n\];",
        tsx_src,
        flags=re.DOTALL,
    )
    assert m_block is not None, "Could not locate exported API_ENDPOINTS array in ApiWorkspace.tsx"
    documented_paths = set(re.findall(r'path:\s*"([^"]+)"', m_block.group("body")))

    app = create_app()
    backend_get_paths: set[str] = set()
    for route in app.routes:
        raw_path = str(getattr(route, "path", "") or "")
        methods = set(getattr(route, "methods", set()) or set())
        if not raw_path.startswith("/api/v1/") or "GET" not in methods:
            continue
        norm_path = _normalize_fastapi_path(raw_path)
        if norm_path in _INTERNAL_SIWE_SESSION_GET_ROUTES:
            continue
        backend_get_paths.add(norm_path)

    missing_in_docs = sorted(backend_get_paths - documented_paths)
    stale_in_docs = sorted(documented_paths - backend_get_paths)
    assert not missing_in_docs, f"Routes in app.py missing from ApiWorkspace.tsx API_ENDPOINTS: {missing_in_docs}"
    assert not stale_in_docs, f"Stale paths in ApiWorkspace.tsx not present in app.py: {stale_in_docs}"
    assert "/api/v1/diagnostics/doctor" in documented_paths
    assert "/api/v1/mm/diagnostics" in documented_paths
    assert "/api/v1/live/reconciliation-bridge" in documented_paths
    assert "/api/v1/trades/{trade_id}/timeline" in documented_paths


def test_inv01_legacy_null_weight_rebalances_reconciles_honestly_and_detects_future_drift(
    tmp_path: Path,
) -> None:
    """Live prod case: null-weight legacy rebalances freeze into legacy_pre_schema_sleeves once without masking future drift."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)

    t0 = int(datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_reb_null = int(datetime(2026, 11, 28, 0, 37, tzinfo=timezone.utc).timestamp() * 1000)
    t_reb_w1 = int(datetime(2026, 12, 2, 16, 40, tzinfo=timezone.utc).timestamp() * 1000)
    t_reb_w2 = int(datetime(2026, 12, 3, 20, 40, tzinfo=timezone.utc).timestamp() * 1000)

    # Autopilot ticks starting clean at $250,000 (bootstrap_cost_usd=0.0, matching prod)
    pd.DataFrame(
        [
            {"tick_ms": t0, "equity_usd": 250_000.0, "gross_equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "rebalanced": False, "rebalance_cost_usd": 0.0},
            {"tick_ms": t_reb_w1, "equity_usd": 249_948.25, "gross_equity_usd": 249_948.25, "net_equity_usd": 249_912.25, "rebalanced": True, "rebalance_cost_usd": 5.41},
            {"tick_ms": t_reb_w2, "equity_usd": 250_098.51, "gross_equity_usd": 250_098.51, "net_equity_usd": 250_055.21, "rebalanced": True, "rebalance_cost_usd": 0.68},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    # Rebalances mirror live prod: early rows have null weights, then Dec 2 & Dec 3 carry real weights
    pd.DataFrame(
        [
            {
                "ts_ms": t_reb_null,
                "reason": "deadband_drift(6.40%)",
                "turnover_usd": 16_043.32,
                "cost_usd": 43.83,
                "gross_equity_usd": 249_950.0,
                "before_weights_json": None,
                "after_weights_json": None,
            },
            {
                "ts_ms": t_reb_w1,
                "reason": "deadband_drift(23.11%)",
                "turnover_usd": 76_858.77,
                "cost_usd": 5.41,
                "gross_equity_usd": 249_948.25,
                "before_weights_json": json.dumps({"tier0_lending_reserve": 0.4865, "stat_arb_paper": 0.0444, "hyperevm_yield_stack": 0.12, "crisis_cta": 0.05, "spot_perp_paper": 0.2991}),
                "after_weights_json": json.dumps({"tier0_lending_reserve": 0.7176, "stat_arb_paper": 0.02, "hyperevm_yield_stack": 0.036, "crisis_cta": 0.05, "spot_perp_paper": 0.1764}),
            },
            {
                "ts_ms": t_reb_w2,
                "reason": "deadband_drift(14.17%)",
                "turnover_usd": 48_806.86,
                "cost_usd": 0.68,
                "gross_equity_usd": 250_098.51,
                "before_weights_json": json.dumps({"tier0_lending_reserve": 0.7534, "stat_arb_paper": 0.02, "hyperevm_yield_stack": 0.0, "crisis_cta": 0.0502, "spot_perp_paper": 0.1764}),
                "after_weights_json": json.dumps({"tier0_lending_reserve": 0.6226, "stat_arb_paper": 0.1617, "hyperevm_yield_stack": 0.0, "crisis_cta": 0.0125, "spot_perp_paper": 0.2032}),
            },
        ]
    ).to_parquet(ap_dir / "rebalances.parquet", index=False)

    # Seed stat_arb ticks: big rally BEFORE Dec 2 (when its weight was unlogged), tiny +$100 (+0.1%) between Dec 2 and Dec 3
    sa_dir = data_root / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": t0, "equity_usd": 100_000.0},
            {"tick_ms": t_reb_w1, "equity_usd": 100_400.0},
            {"tick_ms": t_reb_w2, "equity_usd": 100_500.0},
        ]
    ).to_parquet(sa_dir / "ticks.parquet", index=False)
    _write_json(sa_dir / "state.json", {"starting_capital_usd": 100_000.0, "equity_usd": 100_500.0, "positions": {}})

    # Live prod state right after PR #109 (sleeve_pnl_backfill_v2=True inflated sum to +$215.84 -> unattributed=-$67.44)
    prod_like_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 250_098.51,
        "net_equity_usd": 250_055.21,
        "pre_perf_net_equity_usd": 250_061.34,
        "hwm_net_share_price": 1.000221,
        "cum_mgmt_fee_usd": 37.14,
        "cum_perf_fee_usd": 0.0,
        "accrued_perf_fee_usd": 6.13,
        "cum_rebalance_cost_usd": 49.92,
        "bootstrap_cost_usd": 0.0,
        "cum_tier0_lending_yield_usd": 130.59,
        "cum_hlp_savings_yield_usd": 4.97,
        "last_tick_ms": t_reb_w2,
        "sleeve_pnl_backfill_v1": True,
        "sleeve_pnl_backfill_v2": True,
        "sleeve_cum_pnl_usd": {
            "tier0_lending_reserve": 130.59,
            "hlp_savings_reserve": 4.97,
            "crisis_cta": 32.46,
            "stat_arb_paper": 49.62,
            "hyperevm_yield_stack": 19.12,
            "spot_perp_paper": -12.43,
            "cross_dex_paper": -6.41,
            "hip3_paper": -1.76,
            "cex_dex_paper": -0.32,
        },
        "cta_state": {
            "weights": {},
            "cum_pnl_usd": 37.63,
            "cum_cost_usd": 9.10,
            "cum_collateral_yield_usd": 3.93,
            "collateral_yield_enabled": True,
            "idle_collateral_swept_share": 0.90,
        },
        "sleeve_allocations_usd": {
            "tier0_lending_reserve": 155_711.33,
            "hlp_savings_reserve": 21_308.39,
            "crisis_cta": 3_126.23,
            "stat_arb_paper": 40_440.93,
            "spot_perp_paper": 29_511.63,
        },
        "actual_weights": {
            "tier0_lending_reserve": 0.6226,
            "hlp_savings_reserve": 0.0852,
            "crisis_cta": 0.0125,
            "stat_arb_paper": 0.1617,
            "spot_perp_paper": 0.1180,
        },
        "sleeves": [
            {"name": "tier0_lending_reserve", "target_weight_pct": 62.26, "actual_weight_pct": 62.26, "allocation_usd": 155_711.33},
            {"name": "hlp_savings_reserve", "target_weight_pct": 8.52, "actual_weight_pct": 8.52, "allocation_usd": 21_308.39},
            {"name": "crisis_cta", "target_weight_pct": 1.25, "actual_weight_pct": 1.25, "allocation_usd": 3_126.23},
            {"name": "stat_arb_paper", "target_weight_pct": 16.17, "actual_weight_pct": 16.17, "allocation_usd": 40_440.93},
            {"name": "spot_perp_paper", "target_weight_pct": 11.80, "actual_weight_pct": 11.80, "allocation_usd": 29_511.63},
        ],
        "risk_telemetry": {"tier0_lending_apr_pct": 11.21, "hlp_reserve_apr_pct": 11.65},
    }
    _write_json(ap_dir / "state.json", prod_like_state)

    # 1. Read-time attribution immediately reconciles legacy pre-schema state & passes INV-01
    attr = td.build_autopilot_attribution_payload(data_root)
    assert abs(attr["unattributed_pnl_usd"]) <= 0.05
    by_s = {s["sleeve"]: s for s in attr["sleeves"]}
    assert td.LEGACY_PRE_SCHEMA_SLEEVE_KEY in by_s
    assert by_s[td.LEGACY_PRE_SCHEMA_SLEEVE_KEY]["label"] == td.LEGACY_PRE_SCHEMA_SLEEVE_LABEL
    # stat_arb_paper reflects only logged-weight interval (~+$5.00), NOT fabricated +$49.62!
    assert by_s["stat_arb_paper"]["pnl_itd_usd"] == pytest.approx(4.98, abs=0.5)
    assert by_s["tier0_lending_reserve"]["pnl_itd_usd"] == pytest.approx(130.59, abs=0.02)
    assert by_s["crisis_cta"]["pnl_itd_usd"] == pytest.approx(32.46, abs=0.02)

    invs, _, _ = evaluate_system_invariants(data_root, now_ms=t_reb_w2)
    inv01 = next(inv for inv in invs if inv["id"] == "INV-01")
    assert inv01["status"] == "PASS", inv01

    # 2. First autopilot tick persists sleeve_pnl_backfill_v3=True and freezes legacy_pre_schema_sleeves
    res_tick = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=ap_dir,
        cfg=ap.AutopilotConfig(min_tick_spacing_min=0.0, min_rebalance_interval_hours=24.0),
        now_ms=t_reb_w2 + 4 * 3_600_000,
        daily_closes={c: [100.0] * 60 for c in ("BTC", "ETH", "SOL", "HYPE", "PAXG")},
    )
    st_after = res_tick["state"]
    assert st_after["sleeve_pnl_backfill_v3"] is True
    frozen_legacy = st_after["sleeve_cum_pnl_usd"][td.LEGACY_PRE_SCHEMA_SLEEVE_KEY]
    assert frozen_legacy < 0.0

    # 3. Anti-fudge integrity test: inject a -$35.00 future accounting bug AFTER v3 migration -> INV-01 MUST FAIL!
    corrupted = dict(st_after)
    corrupted["net_equity_usd"] = round(corrupted["net_equity_usd"] - 35.0, 2)
    corrupted["gross_equity_usd"] = round(corrupted["gross_equity_usd"] - 35.0, 2)
    _write_json(ap_dir / "state.json", corrupted)
    attr_bad = td.build_autopilot_attribution_payload(data_root)
    assert attr_bad["unattributed_pnl_usd"] <= -30.0
    invs_bad, _, _ = evaluate_system_invariants(data_root, now_ms=t_reb_w2 + 4 * 3_600_000)
    inv01_bad = next(inv for inv in invs_bad if inv["id"] == "INV-01")
    assert inv01_bad["status"] == "FAIL"

    # 4. Clean modern state (all rebalances carry weights -> first_w_idx == 0) must NEVER create legacy bucket!
    clean_root = tmp_path / "clean_paper"
    clean_ap = clean_root / "hl_autopilot"
    clean_ap.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "ts_ms": t_reb_w1,
                "reason": "deadband_drift(15%)",
                "turnover_usd": 20_000.0,
                "cost_usd": 5.0,
                "gross_equity_usd": 250_000.0,
                "before_weights_json": json.dumps({"tier0_lending_reserve": 1.0}),
                "after_weights_json": json.dumps({"tier0_lending_reserve": 1.0}),
            }
        ]
    ).to_parquet(clean_ap / "rebalances.parquet", index=False)
    assert (
        td._reconstruct_legacy_null_weight_attribution(
            clean_root,
            prod_like_state,
            pd.read_parquet(clean_ap / "rebalances.parquet"),
            target_gross_sleeve_usd=148.43,
        )
        is None
    )
