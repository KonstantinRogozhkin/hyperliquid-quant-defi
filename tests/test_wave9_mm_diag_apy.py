"""Wave-9 regression tests: MM empty AUTO, calibration preservation, scheduler stderr/defaults, windowed gates & INV-08."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import scheduler as sched
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app

_RUNNER = CliRunner()


def test_extract_meaningful_stderr_strips_rich_box_and_ansi() -> None:
    raw = (
        "\x1b[31m╭─ Error ─────────────────────────────────────────────────────────────────────╮\x1b[0m\n"
        "\x1b[31m│ Invalid value: coins must be non-empty                                      │\x1b[0m\n"
        "\x1b[31m╰─────────────────────────────────────────────────────────────────────────────╯\x1b[0m\n"
    )
    out = sched._extract_meaningful_stderr(raw, max_len=240)
    assert "╰" not in out
    assert "\x1b" not in out
    assert "Invalid value: coins must be non-empty" in out


def test_autopilot_cmd_defaults_zero_xs_clv_and_5pct_directional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_AP_MIN_XS_CLV_PRESSURE_WEIGHT", raising=False)
    monkeypatch.delenv("HL_AP_MAX_DIRECTIONAL_WEIGHT", raising=False)
    monkeypatch.delenv("HL_AP_TARGET_HLP_WEIGHT", raising=False)
    monkeypatch.delenv("HL_AP_MAX_HLP_WEIGHT", raising=False)
    monkeypatch.delenv("HL_AP_UNHEDGED_HLP_CAP", raising=False)
    ap_job = next(j for j in sched.build_job_specs() if j.name == "autopilot_allocator")
    cmd = ap_job.build_command(tmp_path, tmp_path, False)
    idx_clv = cmd.index("--min-xs-clv-pressure-weight")
    idx_dir = cmd.index("--max-directional-weight")
    idx_hlp_t = cmd.index("--target-hlp-reserve-weight")
    idx_hlp_m = cmd.index("--max-hlp-reserve-weight")
    idx_hlp_u = cmd.index("--unhedged-hlp-reserve-cap")
    assert cmd[idx_clv + 1] == "0.0"
    assert cmd[idx_dir + 1] == "0.05"
    assert cmd[idx_hlp_t + 1] == "0.0"
    assert cmd[idx_hlp_m + 1] == "0.05"
    assert cmd[idx_hlp_u + 1] == "0.05"


def test_mm_paper_tick_empty_auto_universe_exits_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.analytics.run_hl_mm_paper_tick as mm_tick

    (tmp_path / "hl_mm_paper_queue").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_mm_paper_queue" / "summary.json").write_text(
        json.dumps({"equity_usd": 9977.81}), encoding="utf-8"
    )

    monkeypatch.setattr(mm_paper_tick_app, "_fetch_hip3_markets_safe", lambda _client: [])
    monkeypatch.setattr(mm_tick.mm, "discover_mm_target_coins", lambda *_a, **_kw: ())
    monkeypatch.setattr(mm_tick.onchain, "load_h2_liq_wall_biases", lambda _d: {})
    monkeypatch.setattr(mm_tick.onchain, "load_h6_mark_oracle_biases", lambda _d: {})
    monkeypatch.setattr(mm_paper_tick_app, "load_liq_cascade_biases", lambda _d: {})

    # Should exit 0 when --coins AUTO discovers no eligible markets
    res_auto = _RUNNER.invoke(mm_tick.app, ["--data-root", str(tmp_path), "--coins", "AUTO"])
    assert res_auto.exit_code == 0, res_auto.output
    payload = json.loads(res_auto.stdout.strip())
    assert payload["coins"] == 0
    assert payload["equity_usd"] == pytest.approx(9977.81)
    assert payload["status"] == "no_eligible_coins"

    # Explicit empty --coins must still fail with exit code 2 (BadParameter)
    res_bad = _RUNNER.invoke(mm_tick.app, ["--data-root", str(tmp_path), "--coins", " , "])
    assert res_bad.exit_code == 2


def test_mm_calibration_preserves_prior_when_empty_capture(tmp_path: Path) -> None:
    import scripts.analytics.run_hl_mm_calibration as mm_cal

    cap_dir = tmp_path / "hl_mm_calibration"
    cap_dir.mkdir(parents=True, exist_ok=True)
    prior_obs_ms = int(time.time() * 1000) - 3_600_000
    prior_doc = {
        "io:SNDK": {
            "coin": "io:SNDK",
            "l2_ticks": 120,
            "observed_at_ms": prior_obs_ms,
            "implied_min_half_spread_bps": 1.2,
            "empirical_sigma_1s_bps": 0.5,
        }
    }
    (cap_dir / "calibration.json").write_text(json.dumps(prior_doc), encoding="utf-8")
    pd.DataFrame(columns=["coin", "best_bid", "best_ask"]).to_parquet(cap_dir / "l2_ticks.parquet", index=False)

    res = _RUNNER.invoke(
        mm_cal.app,
        ["--coins", "BTC", "--capture-dir", str(cap_dir), "--reuse-existing", "--no-sync-paper-universe"],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads((cap_dir / "calibration.json").read_text(encoding="utf-8"))
    assert "io:SNDK" in saved
    assert saved["io:SNDK"]["l2_ticks"] == 120


def test_gates_diagnostics_since_deploy_uses_windowed_counts_by_reason(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - 600_000
    (tmp_path / "deploy_epoch.json").write_text(
        json.dumps({"build_sha": "abc123", "epoch_id": "abc123", "cutoff_ms": cutoff_ms}),
        encoding="utf-8",
    )
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "last_tick_ms": now_ms,
                "signals_passed_count": 0,
                "gate_rejections": {"persistence": 58, "ewma_gate": 5, "roe_hurdle": 42},
                "recent_gate_rejections": [
                    {"ts_ms": cutoff_ms - 3_600_000, "symbol": "BTC", "reason": "persistence"},
                    {"ts_ms": cutoff_ms + 60_000, "symbol": "ETH", "reason": "roe_hurdle"},
                ],
                "recent_gate_passes": [{"ts_ms": cutoff_ms + 30_000, "symbol": "SOL"}],
            }
        ),
        encoding="utf-8",
    )
    gates = td.build_gates_diagnostics_payload(tmp_path, window="since_deploy", build_sha="abc123")
    sp = gates["by_strategy"]["spot_perp_paper"]
    assert sp["rejected"] == 1
    assert sp["rejected_lifetime"] == 105
    assert sp["counts_by_reason"] == {"roe_hurdle": 1}


def test_doctor_inv08_since_deploy_ignores_pre_deploy_24h_peak(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - 600_000
    (tmp_path / "deploy_epoch.json").write_text(
        json.dumps({"build_sha": "abc123", "epoch_id": "abc123", "cutoff_ms": cutoff_ms}),
        encoding="utf-8",
    )
    xs_dir = tmp_path / "hl_xs_funding_shock_paper"
    xs_dir.mkdir(parents=True, exist_ok=True)
    (xs_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 53_000.0,
                "last_tick_ms": now_ms,
                "positions": {
                    "BTC": {"side": "long", "notional_usd": 5_000.0, "signed_notional_usd": 5_000.0},
                    "ETH": {"side": "short", "notional_usd": 5_200.0, "signed_notional_usd": -5_200.0},
                },
            }
        ),
        encoding="utf-8",
    )
    analytics_payload = {
        "leaderboard": [
            {
                "id": "xs_funding_shock_paper",
                "is_benchmark": False,
                "neutrality_audit": {
                    "is_hedged_structure": True,
                    "max_net_directional_pct_nav": 8.5,
                    "max_net_directional_usd_24h": 4508.0,
                },
            }
        ]
    }
    invariants, _, _ = evaluate_system_invariants(
        tmp_path,
        analytics=analytics_payload,
        window="since_deploy",
        now_ms=now_ms,
        build_sha="abc123",
    )
    inv08 = next(x for x in invariants if x["id"] == "INV-08")
    assert inv08["status"] == "PASS"
    assert inv08["metric_value"] < 5.0


def test_doctor_inv08_since_deploy_catches_paired_carry_imbalance(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - 600_000
    (tmp_path / "deploy_epoch.json").write_text(
        json.dumps({"build_sha": "abc123", "epoch_id": "abc123", "cutoff_ms": cutoff_ms}),
        encoding="utf-8",
    )
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 25_000.0,
                "last_tick_ms": now_ms,
                "positions": {
                    "ETH": {"spot_notional_usd": 12_000.0, "perp_notional_usd": 10_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    invariants, _, _ = evaluate_system_invariants(
        tmp_path,
        window="since_deploy",
        now_ms=now_ms,
        build_sha="abc123",
    )
    inv08 = next(x for x in invariants if x["id"] == "INV-08")
    assert inv08["status"] == "FAIL"
    assert inv08["metric_value"] == pytest.approx(8.0)


def test_doctor_inv08_since_deploy_cross_dex_other_notional_balanced(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - 600_000
    (tmp_path / "deploy_epoch.json").write_text(
        json.dumps({"build_sha": "abc123", "epoch_id": "abc123", "cutoff_ms": cutoff_ms}),
        encoding="utf-8",
    )
    xd_dir = tmp_path / "hl_cross_dex_paper"
    xd_dir.mkdir(parents=True, exist_ok=True)
    (xd_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 25_000.0,
                "last_tick_ms": now_ms,
                "positions": {
                    "ETH": {"hl_notional_usd": 10_000.0, "other_notional_usd": 10_000.0, "hl_sign": -1},
                },
            }
        ),
        encoding="utf-8",
    )
    invariants, _, _ = evaluate_system_invariants(
        tmp_path,
        window="since_deploy",
        now_ms=now_ms,
        build_sha="abc123",
    )
    inv08 = next(x for x in invariants if x["id"] == "INV-08")
    assert inv08["status"] == "PASS"
    assert inv08["metric_value"] == pytest.approx(0.0)
