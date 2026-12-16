"""Track C Part 1 tests: Silent-Degradation SLO Metrics, Alert Parity & Diagnostics Unification."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import pytest
import yaml

from hl_quant import diagnostics as diag_pkg
from hl_quant import hl_diagnostics_doctor as legacy_doctor
from hl_quant.diagnostics import mm as diag_mm
from hl_quant.diagnostics import reconciliation as diag_recon
from hl_quant.diagnostics import standards as diag_std
from hl_quant.metrics import build_openmetrics_text, render_prometheus_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
DASH_PATH = REPO_ROOT / "docs" / "grafana" / "hyperliquid_quant_defi_dashboard.json"
PROM_ALERTS_PATH = REPO_ROOT / "docs" / "grafana" / "prometheus_alerts.yml"
GRAFANA_ALERTS_PATH = REPO_ROOT / "docs" / "grafana" / "grafana_alert_rules.yml"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_samples(prom_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        series, _, raw_val = line.rpartition(" ")
        val = float(raw_val)
        assert math.isfinite(val), f"Non-finite OpenMetrics sample: {line}"
        out[series] = val
    return out


def _assert_valid_openmetrics_structure(prom_text: str) -> None:
    seen_families: set[str] = set()
    current_family: str | None = None
    for line in prom_text.splitlines():
        if not line:
            continue
        if line.startswith("# TYPE "):
            _, _, rest = line.partition("# TYPE ")
            fam, mtype = rest.split(" ", 1)
            assert fam not in seen_families, f"Duplicate/interleaved TYPE header for {fam}"
            seen_families.add(fam)
            current_family = fam
            if mtype == "counter":
                assert fam.endswith("_total"), f"Counter {fam} must end with _total"
            else:
                assert not fam.endswith("_total"), f"Non-counter {fam} ({mtype}) must not end with _total"
        elif not line.startswith("#"):
            fam = line.split("{", 1)[0].split(" ", 1)[0]
            assert fam == current_family, f"Sample {fam} interleaved outside {current_family}"


def test_slo_metrics_empty_data_root_defaults_are_finite_and_valid(tmp_path: Path) -> None:
    text = build_openmetrics_text(tmp_path)
    _assert_valid_openmetrics_structure(text)
    samples = _parse_samples(text)

    assert samples["hl_quant_paper_vs_live_shortfall_bps"] == 0.0
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p50"}'] == 0.0
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == 0.0
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="latest"}'] == 0.0
    assert samples["hl_quant_alo_reject_cancel_ratio"] == 0.0
    assert samples["hl_quant_unified_portfolio_promotion_ready"] == 0.0


def test_slo_metrics_populated_artifacts_values_and_cutover_toggle(tmp_path: Path) -> None:
    # 1. Paper-vs-Live shortfall from attribution paper_comparison: (0.82 - 1.05) * 100 = -23.0 bps
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "equity_usd": 10_000.0,
            "paper_comparison": {
                "paper_return_pct": 1.05,
                "testnet_return_pct": 0.82,
            },
        },
    )

    # 2. Execution signal-to-ACK latencies & ALO reject/cancel counts in OrderLedger summary
    _write_json(
        tmp_path / "hl_order_ledger" / "summary.json",
        {
            "observed_at_ms": 1_796_200_000_000,
            "total_events": 40,
            "open_orders_count": 2,
            "signal_to_ack_latencies_ms": [100.0, 200.0, 300.0, 400.0, 620.0],
            "alo_submitted_count": 20,
            "alo_rejected_count": 5,
            "alo_cancelled_count": 3,
            "filled_count": 12,
        },
    )

    # 3. Unified portfolio shadow promotion gate = True
    _write_json(
        tmp_path / "hl_unified_portfolio_shadow" / "latest.json",
        {
            "observed_at_ms": 1_796_200_000_000,
            "promotion_gate": {
                "eligible_for_cutover": True,
                "reasons": ["all_criteria_passed"],
            },
        },
    )

    text = build_openmetrics_text(tmp_path)
    _assert_valid_openmetrics_structure(text)
    samples = _parse_samples(text)

    assert samples["hl_quant_paper_vs_live_shortfall_bps"] == pytest.approx(-23.0, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p50"}'] == pytest.approx(300.0, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == pytest.approx(576.0, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="latest"}'] == pytest.approx(620.0, abs=1e-6)
    assert samples["hl_quant_alo_reject_cancel_ratio"] == pytest.approx(0.25, abs=1e-6)
    assert samples["hl_quant_mm_quote_cancel_ratio"] == pytest.approx(0.15, abs=1e-6)
    assert 0.0 <= samples["hl_quant_alo_reject_cancel_ratio"] <= 1.0
    assert samples["hl_quant_unified_portfolio_promotion_ready"] == 1.0

    # Flip eligible_for_cutover -> False and verify gauge flips to 0
    _write_json(
        tmp_path / "hl_unified_portfolio_shadow" / "latest.json",
        {"promotion_gate": {"eligible_for_cutover": False}},
    )
    samples_false = _parse_samples(render_prometheus_metrics({}, data_root=tmp_path))
    assert samples_false["hl_quant_unified_portfolio_promotion_ready"] == 0.0


def test_slo_metrics_fallback_sources_mm_queue_and_low_latency_runner(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_live_reconciliation" / "bridge.json",
        {"total_tracking_diff_bps": 18.75},
    )
    _write_json(
        tmp_path / "hl_low_latency_runner" / "state.json",
        {"cycle_latency_us": 2500.0, "signal_to_ack_ms": {"p50": 42.5, "p95": 115.0, "latest": 38.0}},
    )
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "summaries": {
                "BTC": {"quotes_placed": 100, "rejected_count": 10, "cancelled_count": 15, "fills_count": 75},
            }
        },
    )

    samples = _parse_samples(build_openmetrics_text(tmp_path))
    assert samples["hl_quant_paper_vs_live_shortfall_bps"] == pytest.approx(18.75, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p50"}'] == pytest.approx(42.5, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == pytest.approx(115.0, abs=1e-6)
    assert samples['hl_quant_execution_signal_to_ack_ms{stat="latest"}'] == pytest.approx(38.0, abs=1e-6)
    assert samples["hl_quant_alo_reject_cancel_ratio"] == pytest.approx(0.10, abs=1e-6)
    assert samples["hl_quant_mm_quote_cancel_ratio"] == pytest.approx(0.15, abs=1e-6)
    assert samples["hl_quant_unified_portfolio_promotion_ready"] == 0.0


def test_prometheus_and_grafana_silent_degradation_alert_and_dashboard_parity(tmp_path: Path) -> None:
    emitted_text = build_openmetrics_text(tmp_path)
    emitted_names = {
        line.split("{", 1)[0].split(" ", 1)[0]
        for line in emitted_text.splitlines()
        if line and not line.startswith("#")
    }
    expected_slo_metrics = {
        "hl_quant_paper_vs_live_shortfall_bps",
        "hl_quant_execution_signal_to_ack_ms",
        "hl_quant_alo_reject_cancel_ratio",
        "hl_quant_unified_portfolio_promotion_ready",
    }
    assert expected_slo_metrics.issubset(emitted_names)

    prom = yaml.safe_load(PROM_ALERTS_PATH.read_text(encoding="utf-8"))
    prom_by_name = {r["alert"]: r for grp in prom["groups"] for r in grp["rules"]}
    assert "HLQuantPaperVsLiveShortfallHigh" in prom_by_name
    assert "HLQuantSignalToAckLatencyHigh" in prom_by_name
    assert "HLQuantAloRejectCancelRatioHigh" in prom_by_name

    assert "abs(hl_quant_paper_vs_live_shortfall_bps) > 15" in prom_by_name["HLQuantPaperVsLiveShortfallHigh"]["expr"]
    assert 'hl_quant_execution_signal_to_ack_ms{stat="p95"} > 500' in prom_by_name["HLQuantSignalToAckLatencyHigh"]["expr"]
    assert "hl_quant_alo_reject_cancel_ratio > 0.35" in prom_by_name["HLQuantAloRejectCancelRatioHigh"]["expr"]

    graf = yaml.safe_load(GRAFANA_ALERTS_PATH.read_text(encoding="utf-8"))
    graf_by_uid = {r["uid"]: r for grp in graf["groups"] for r in grp["rules"]}
    assert graf_by_uid["hl-warn-paper-vs-live-shortfall"]["data"][0]["model"]["expr"] == "abs(hl_quant_paper_vs_live_shortfall_bps)"
    assert graf_by_uid["hl-warn-paper-vs-live-shortfall"]["data"][1]["model"]["conditions"][0]["evaluator"]["params"] == [15]
    assert graf_by_uid["hl-warn-signal-to-ack-latency"]["data"][0]["model"]["expr"] == 'hl_quant_execution_signal_to_ack_ms{stat="p95"}'
    assert graf_by_uid["hl-warn-signal-to-ack-latency"]["data"][1]["model"]["conditions"][0]["evaluator"]["params"] == [500]
    assert graf_by_uid["hl-warn-alo-reject-cancel-ratio"]["data"][0]["model"]["expr"] == "hl_quant_alo_reject_cancel_ratio"
    assert graf_by_uid["hl-warn-alo-reject-cancel-ratio"]["data"][1]["model"]["conditions"][0]["evaluator"]["params"] == [0.35]

    dash = json.loads(DASH_PATH.read_text(encoding="utf-8"))
    metric_re = re.compile(r"\b(hl_[a-z0-9_]+)\b")
    dash_metrics = {
        m
        for p in dash["panels"]
        for t in (p.get("targets") or [])
        for m in metric_re.findall(str(t.get("expr") or ""))
    }
    assert expected_slo_metrics.issubset(dash_metrics)


def test_diagnostics_package_unification_and_legacy_facade_identity(tmp_path: Path) -> None:
    # Standards symbols share exact object identity across standards, package __init__, and legacy facade
    standards_symbols = (
        "CANONICAL_STRATEGY_MAP",
        "STRATEGY_MODE_MAP",
        "canonical_strategy_id",
        "canonicalize_strategy_id",
        "strategy_mode",
        "current_build_sha",
        "compute_config_hash",
        "stamp_epoch_metadata",
        "ensure_deploy_epoch_file",
        "resolve_deploy_epoch",
        "resolve_window_cutoff_ms",
        "resolve_tier0_benchmark_apr",
        "extract_position_nominal_apr",
        "extract_testnet_net_delta_pct",
        "compute_capital_efficiency",
    )
    for name in standards_symbols:
        obj = getattr(diag_std, name)
        assert getattr(diag_pkg, name) is obj, f"diagnostics.__init__.{name} identity mismatch"
        assert getattr(legacy_doctor, name) is obj, f"hl_diagnostics_doctor.{name} identity mismatch"

    # Private helpers also preserved with exact identity on legacy facade
    for priv in ("_f", "_opt_f", "_read_json", "_parse_utc_to_ms", "_fmt_utc", "_make_check"):
        assert getattr(legacy_doctor, priv) is getattr(diag_std, priv)

    assert diag_std.canonicalize_strategy_id is diag_std.canonical_strategy_id
    assert diag_std.canonicalize_strategy_id("spot_perp") == "spot_perp_paper"

    # MM & Reconciliation symbols share exact identity
    assert legacy_doctor.build_mm_diagnostics_payload is diag_mm.build_mm_diagnostics_payload
    assert diag_pkg.build_mm_diagnostics_payload is diag_mm.build_mm_diagnostics_payload

    for name in (
        "build_live_reconciliation_bridge_payload",
        "build_doctor_diagnostics_payload",
        "run_diagnostics_doctor",
    ):
        obj = getattr(diag_recon, name)
        assert getattr(diag_pkg, name) is obj
        assert getattr(legacy_doctor, name) is obj

    # Line budget verification: all new submodules <= 1,000 lines, legacy facade thin
    for rel, max_lines in (
        ("src/hl_quant/diagnostics/standards.py", 1000),
        ("src/hl_quant/diagnostics/mm.py", 1000),
        ("src/hl_quant/diagnostics/reconciliation.py", 1000),
        ("src/hl_quant/hl_diagnostics_doctor.py", 120),
    ):
        line_count = len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{rel} has {line_count} lines (limit {max_lines})"

    # Behavioral smoke check on empty tmp_path
    mm_res = diag_mm.build_mm_diagnostics_payload(tmp_path)
    assert mm_res["strategy_id"] == "mm_as"
    bridge_res = diag_recon.build_live_reconciliation_bridge_payload(tmp_path)
    assert bridge_res["strategy_id"] == "testnet_alo"
    doc_res = diag_recon.run_diagnostics_doctor(tmp_path)
    assert doc_res["overall_status"] in {"OK", "WARN", "CRIT"}


def test_inv04_judges_held_spot_perp_on_its_own_ewma_not_one_live_print() -> None:
    """Spot+Perp stores ewma_12h/ewma_funding, not ewma_spread (prod HYPE, 2026-12-16)."""
    from hl_quant.diagnostics.telemetry.metrics_bundle import compute_position_excess_roe_vs_tier0

    hype = {
        "notional_usd": 3_570.0,
        "spot_notional_usd": 3_570.0,
        "hours_held": 115.5,
        "live_funding_apr_pct": -6.93,
        "ewma_funding_apr_pct": 6.95,
        "ewma_12h_apr_pct": 6.9636,
    }
    assert diag_std.extract_position_nominal_apr(hype, prefer_ewma=True) == pytest.approx(6.9636)
    # A fresh position (< 6h) is still judged on the live print.
    assert diag_std.extract_position_nominal_apr(hype, prefer_ewma=False) == pytest.approx(-6.93)
    held = compute_position_excess_roe_vs_tier0(hype, tier0_apr_pct=7.31)
    fresh = compute_position_excess_roe_vs_tier0({**hype, "hours_held": 1.0}, tier0_apr_pct=7.31)
    assert held is not None and fresh is not None
    assert held["excess_roe_vs_tier0_pct"] > fresh["excess_roe_vs_tier0_pct"]
