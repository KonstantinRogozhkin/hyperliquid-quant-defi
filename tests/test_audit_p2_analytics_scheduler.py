from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_hyperevm_defi as defi
from hl_quant.scheduler import CARRY_SLEEVE_NAMES, build_job_specs


def _daily_dates(n_days: int) -> list[str]:
    base = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    return [(base + timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_days)]


def test_sharpe_14d_floor_and_psr(tmp_path: Path):
    # 10 days (< 14d floor) -> Sharpe/Sortino/PSR must be None
    dates_short = _daily_dates(10)
    shares_short = [1.0 + 0.002 * i for i in range(10)]
    row_short = ar.compute_series_performance(
        strategy_id="short_strat",
        name="Short",
        category="Market Neutral",
        dates=dates_short,
        gross_shares=shares_short,
        inception_share=1.0,
    )
    assert row_short["sharpe_gross"] is None
    assert row_short["sortino_gross"] is None
    assert row_short["sharpe_net"] is None
    assert row_short["sortino_net"] is None
    assert row_short["psr_gross_pct"] is None
    assert row_short["psr_net_pct"] is None

    # 20 days (>= 14d floor) with positive drift + small noise -> Sharpe & PSR > 50%
    dates_long = _daily_dates(20)
    shares_long = [1.0]
    for i in range(1, 20):
        step = 0.0025 if i % 4 != 0 else -0.0005
        shares_long.append(round(shares_long[-1] * (1.0 + step), 6))
    row_long = ar.compute_series_performance(
        strategy_id="long_strat",
        name="Long",
        category="Market Neutral",
        dates=dates_long,
        gross_shares=shares_long,
        inception_share=1.0,
    )
    assert row_long["sharpe_gross"] is not None and row_long["sharpe_gross"] > 0
    assert row_long["psr_gross_pct"] is not None and 50.0 < row_long["psr_gross_pct"] <= 100.0
    assert row_long["psr_net_pct"] is not None and 0.0 <= row_long["psr_net_pct"] <= 100.0

    # Metadata exposes sharpe_min_elapsed_days == 14
    payload = ar.build_desk_analytics_payload(tmp_path)
    assert payload["methodology"]["sharpe_min_elapsed_days"] == ar.MIN_SHARPE_DAYS == 14


def test_readiness_paradox_fix_neutrality_and_execution_penalties(tmp_path: Path):
    # 3-day losing mm_paper_queue must NOT get free 25/50 fallback points
    rd_mm, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {
            "id": "mm_paper_queue",
            "days_tracked": 3,
            "sharpe_net": None,
            "max_dd_net_pct": 1.2,
            "share_price_net": 0.985,
            "net_delta_pct": 10.0,
            "costs_to_gross_yield_ratio": 1.2,
        },
    )
    assert rd_mm["axes"]["sharpe"] == 0.0
    assert rd_mm["axes"]["payback"] == 0.0
    assert rd_mm["axes"]["neutrality"] == pytest.approx(80.0)
    assert rd_mm["axes"]["execution"] < 100.0
    assert rd_mm["tier"] == "Observation"

    # Healthy spot_perp outscores 3-day losing mm_paper_queue
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps({"equity_usd": 105_000.0, "cum_funding_usd": 6_000.0, "cum_costs_usd": 1_000.0}),
        encoding="utf-8",
    )
    rd_sp, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {
            "id": "spot_perp",
            "days_tracked": 21,
            "sharpe_net": 2.1,
            "max_dd_net_pct": 1.0,
            "share_price_net": 1.05,
        },
        btc_exposure={"beta": 0.02, "r2_pct": 1.0},
    )
    assert rd_sp["score_pct"] > rd_mm["score_pct"]

    # Execution penalties for negative markout and negative tracking diff
    att_dir = tmp_path / "hl_testnet_attribution"
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "attribution.json").write_text(
        json.dumps(
            {
                "real_alo_fill_rate_pct": 80.0,
                "vw_deconfounded_markout_bps": -4.0,
                "tracking_diff_pct": -2.5,
            }
        ),
        encoding="utf-8",
    )
    rd_alo_pen, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {"id": "testnet_alo_live", "days_tracked": 15, "sharpe_net": 1.0, "max_dd_net_pct": 1.0},
    )
    assert rd_alo_pen["axes"]["execution"] == pytest.approx(50.0)


def test_carry_risk_monitor_isolated_errors_and_scheduler_order(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analytics"))
    import run_hl_carry_risk_monitor as crm  # noqa: E402

    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kwargs):
        calls.append(cmd)
        if "cross_dex" in cmd[1]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
        if "hip3" in cmd[1]:
            return SimpleNamespace(returncode=2, stdout="", stderr="boom")
        return SimpleNamespace(returncode=0, stdout='{"status":"ok"}', stderr="")

    payload = crm.run_carry_risk_monitor(data_root=tmp_path, timeout_s=10.0, runner=fake_runner)
    assert len(calls) == len(CARRY_SLEEVE_NAMES) >= 4
    assert all("--exit-only" in c for c in calls)
    assert payload["errors_count"] == 2
    assert payload["status"] == "partial_error"
    assert (tmp_path / "hl_carry_risk_monitor/latest.json").is_file()

    jobs = {j.name: j for j in build_job_specs()}
    assert "xs_funding_shock_paper" in jobs
    assert "xs_session_vol_paper" in jobs
    assert "xs_clv_pressure_paper" in jobs
    assert "xs_funding_vr_paper" in jobs
    assert jobs["autopilot_allocator"].minutes[0] > jobs["liq_funding_alpha"].minutes[0]
    assert jobs["mm_calibration"].cron_expr == "18 */2 * * *"


def test_hyperevm_skips_spot_arb_on_high_rpc_latency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        defi,
        "fetch_hyperevm_chain_health",
        lambda *_a, **_kw: defi.HyperEVMChainHealth(
            chain_id=999,
            block_number=100,
            gas_price_gwei=0.1,
            rpc_latency_ms=450.0,
            l1_block_number=200,
            usdt0_per_usdc=1.0,
            usdt0_peg_discount_bps=0.0,
        ),
    )
    monkeypatch.setattr(defi, "fetch_cex_usdc_usdt_equilibrium_bps", lambda *_a, **_kw: (0.0, "mock_cex"))
    monkeypatch.setattr(defi, "fetch_hypercore_markets", lambda *_a, **_kw: ({}, {}))
    monkeypatch.setattr(defi, "fetch_hyperevm_l1_read_precompiles", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        defi,
        "scan_hyperevm_vs_hypercore_arb",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should skip spot arb when RPC latency > 300ms")),
    )
    monkeypatch.setattr(defi, "compute_spot_perp_basis", lambda *_a, **_kw: [])
    monkeypatch.setattr(defi, "fetch_hl_vault_intelligence", lambda *_a, **_kw: [])
    monkeypatch.setattr(defi, "extract_extreme_funding_markets", lambda *_a, **_kw: [])
    monkeypatch.setattr(defi, "scan_stable_peg_sweep_opportunities", lambda *_a, **_kw: [])

    snap = defi.run_hyperevm_defi_scan(max_spot_arb_rpc_latency_ms=300.0)
    assert snap.spot_arb_skipped_reason == "high_rpc_latency"
    assert snap.evm_arb == []
    assert snap.to_dict()["spot_arb_skipped_reason"] == "high_rpc_latency"


def test_onchain_event_study_cli(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analytics"))
    import run_hl_onchain_event_study as oes  # noqa: E402

    pd.DataFrame(
        [
            {"weighted_near_usd": 1e6, "alert": True, "ret_15m_bps": 10.0, "ret_1h_bps": 20.0, "ret_4h_bps": 30.0},
            {"weighted_near_usd": 2e6, "alert": True, "ret_15m_bps": 20.0, "ret_1h_bps": 40.0, "ret_4h_bps": 60.0},
            {"weighted_near_usd": 3e6, "alert": False, "ret_15m_bps": 30.0, "ret_1h_bps": 60.0, "ret_4h_bps": 90.0},
        ]
    ).to_parquet(tmp_path / "h2_liq_events.parquet", index=False)

    summary = oes.run_onchain_event_study(events_dir=tmp_path)
    h2 = summary["families"]["H2"]
    assert h2["total_events"] == 3
    assert h2["alerts_count"] == 2
    assert h2["horizons"]["15m"]["count"] == 3
    assert h2["horizons"]["15m"]["hit_rate_pct"] == pytest.approx(100.0)
    assert h2["horizons"]["15m"]["mean_ret_bps"] == pytest.approx(20.0)
    assert h2["horizons"]["15m"]["ic"] == pytest.approx(1.0)
    assert summary["families"]["H4"]["total_events"] == 0
    assert (tmp_path / "event_study_summary.json").is_file()
