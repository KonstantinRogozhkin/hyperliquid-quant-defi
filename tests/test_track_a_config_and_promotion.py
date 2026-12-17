"""Tests for Track A: Declarative YAML Config Cutover & Unified Portfolio Promotion Gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import typer.main

from hl_quant.common import (
    ALLOWED_STRATEGY_CONFIGS,
    ConfigSecurityError,
    build_autopilot_cli_args_from_config,
    load_strategy_config,
)
from hl_quant.scheduler import WorkerScheduler, build_job_specs


REPO_ROOT = Path(__file__).resolve().parents[1]


# =========================================================================== 1. Autopilot YAML & Scheduler


def test_autopilot_yaml_cli_args_exactness_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "autopilot" in ALLOWED_STRATEGY_CONFIGS
    doc = load_strategy_config("autopilot")
    assert len(doc["value_flags"]) == 80
    assert len(doc["bool_flags"]) == 25

    # Baseline (clean env)
    base_args = build_autopilot_cli_args_from_config(environ={})
    assert "--min-stat-arb-weight" in base_args
    assert base_args[base_args.index("--min-stat-arb-weight") + 1] == "0.0"
    assert "--max-hlp-reserve-weight" in base_args
    assert base_args[base_args.index("--max-hlp-reserve-weight") + 1] == "0.05"
    assert "--uncertainty-adjusted-payback" in base_args
    assert "--no-alpha-ewma-accelerator" in base_args
    assert "--enable-cta-cov-vol-target" in base_args
    assert "--enforce-readiness-caps" in base_args
    assert "--sweep-all-idle-cash" in base_args
    assert "--perf-fee-hurdle-tier0" in base_args
    assert "--enable-dynamic-idle-floor-release" in base_args
    assert "--enable-cusum-alpha-brake" in base_args

    # Env override precedence (value flag + dual bool flags + true-only bool flag)
    override_env = {
        "HL_AP_MIN_STAT_ARB_WEIGHT": "0.21",
        "HL_AP_CTA_UNIVERSE": "BTC,ETH,SOL",
        "HL_AP_UNCERTAINTY_ADJUSTED_PAYBACK": "false",
        "HL_AP_ENABLE_ALPHA_EWMA_ACCELERATOR": "true",
        "HL_AP_CTA_COV_VOL_TARGET": "0",
        "HL_AUTOPILOT_ENFORCE_READINESS_CAPS": "no",
        "HL_AP_PERF_FEE_HURDLE_TIER0": "off",
        "HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE": "0",
        "HL_AP_ENABLE_CUSUM_BRAKE": "false",
    }
    ov_args = build_autopilot_cli_args_from_config(environ=override_env)
    assert ov_args[ov_args.index("--min-stat-arb-weight") + 1] == "0.21"
    assert ov_args[ov_args.index("--cta-universe") + 1] == "BTC,ETH,SOL"
    assert "--no-uncertainty-adjusted-payback" in ov_args
    assert "--uncertainty-adjusted-payback" not in ov_args
    assert "--enable-alpha-ewma-accelerator" in ov_args
    assert "--no-alpha-ewma-accelerator" not in ov_args
    assert "--enable-cta-cov-vol-target" not in ov_args  # false_flag is null
    assert "--no-enforce-readiness-caps" in ov_args
    assert "--no-perf-fee-hurdle-tier0" in ov_args
    assert "--no-dynamic-idle-floor-release" in ov_args
    assert "--enable-dynamic-idle-floor-release" not in ov_args
    assert "--no-cusum-alpha-brake" in ov_args
    assert "--enable-cusum-alpha-brake" not in ov_args

    # Scheduler _autopilot_cmd uses YAML + os.environ + --telegram cleanly
    monkeypatch.setenv("HL_AP_MIN_STAT_ARB_WEIGHT", "0.22")
    monkeypatch.setenv("HL_AP_SWEEP_ALL_IDLE_CASH", "true")
    job = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    cmd = job.build_command(Path("/fake-root"), Path("/tmp/data"), True)
    assert cmd[1] == "/fake-root/scripts/analytics/run_hl_autopilot_tick.py"
    assert cmd[2:4] == ["--data-root", "/tmp/data/paper"]
    assert cmd[cmd.index("--min-stat-arb-weight") + 1] == "0.22"
    assert "--sweep-all-idle-cash" in cmd
    assert cmd[-1] == "--telegram"


def test_autopilot_yaml_flags_match_target_typer_cli() -> None:
    """Every emitted flag (default and flipped booleans) must exist on run_hl_autopilot_tick.py."""
    script = REPO_ROOT / "scripts" / "analytics" / "run_hl_autopilot_tick.py"
    spec = importlib.util.spec_from_file_location("autopilot_cli_verify", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    click_cmd = typer.main.get_command(mod.app)
    valid_opts: set[str] = set()
    for p in getattr(click_cmd, "params", []):
        valid_opts.update(getattr(p, "opts", []))
        valid_opts.update(getattr(p, "secondary_opts", []))

    doc = load_strategy_config("autopilot")
    flipped_env = {
        str(meta["env"]): ("false" if meta["default"] else "true")
        for meta in doc["bool_flags"].values()
        if meta.get("env")
    }
    for args in (
        build_autopilot_cli_args_from_config(environ={}),
        build_autopilot_cli_args_from_config(environ=flipped_env),
    ):
        emitted_flags = [tok.split("=")[0] for tok in args if tok.startswith("--")]
        unknown = [f for f in emitted_flags if f not in valid_opts]
        assert unknown == [], f"Unknown autopilot CLI flags: {unknown}"


def test_scheduler_optional_env_profile_never_weakens_testnet_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_ENV_PROFILE", raising=False)
    monkeypatch.delenv("HL_WORKER_PLANE", raising=False)
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)

    sched_default = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False)
    assert sched_default.env_profile_name is None
    assert sched_default.plane == "all"

    # Setting HL_ENV_PROFILE=testnet selects worker_plane="execution" from config/envs/testnet.yaml
    # while keeping testnet_executor strictly DISABLED without HL_ENABLE_TESTNET_EXECUTION=true.
    monkeypatch.setenv("HL_ENV_PROFILE", "testnet")
    sched_testnet = WorkerScheduler(data_dir=tmp_path / "tn", telegram_enabled=False)
    assert sched_testnet.env_profile_name == "testnet"
    assert sched_testnet.plane == "execution"
    status = sched_testnet.publish_status()
    assert status["env_profile"] == "testnet"
    assert status["testnet_execution_enabled"] is False
    tn_job = next(j for j in sched_testnet.jobs if j.name == "testnet_executor")
    assert tn_job.is_enabled()[0] is False

    # Explicit HL_WORKER_PLANE overrides env profile plane
    monkeypatch.setenv("HL_WORKER_PLANE", "batch")
    sched_override = WorkerScheduler(data_dir=tmp_path / "ov", telegram_enabled=False)
    assert sched_override.env_profile_name == "testnet"
    assert sched_override.plane == "batch"


# =========================================================================== 2. Security Guard Rejection


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "version: '2.2.0'\nenable_testnet_execution: true\nvalue_flags: {}\nbool_flags: {}\n",
        "version: '2.2.0'\nenable_mainnet_execution: true\nvalue_flags: {}\nbool_flags: {}\n",
        "version: '2.2.0'\nvalue_flags:\n  private_key:\n    default: 'abc'\nbool_flags: {}\n",
    ],
)
def test_autopilot_config_rejects_execution_toggles_and_secrets(
    tmp_path: Path,
    bad_yaml: str,
) -> None:
    strat_dir = tmp_path / "strategies"
    strat_dir.mkdir(parents=True)
    (strat_dir / "autopilot.yaml").write_text(bad_yaml, encoding="utf-8")
    with pytest.raises(ConfigSecurityError):
        build_autopilot_cli_args_from_config(environ={}, config_root=tmp_path)


# =========================================================================== 3. v2 Runner Config Helpers


# =========================================================================== 4. Unified Portfolio Promotion Gate


def _make_clean_tick(
    ts_ms: int,
    *,
    solve_ms: float = 1.2,
    netting_pct: float = 18.0,
    fee_savings_usd: float = 12.5,
    equity_usd: float = 250_000.0,
    hlp_weight: float = 0.03,
    weight_l1_drift: float = 0.12,
    converged: bool = True,
) -> dict[str, Any]:
    req_margin = 50_000.0
    free_collat = equity_usd - req_margin
    hlp_usd = round(equity_usd * hlp_weight, 2)
    tier0_usd = round(free_collat - hlp_usd, 2)
    return {
        "observed_at_ms": ts_ms,
        "equity_usd": equity_usd,
        "gross_intent_flow_usd": 100_000.0,
        "pretrade_netting_efficiency_pct": netting_pct,
        "estimated_fee_savings_usd": fee_savings_usd,
        "net_dollar_frac": 0.004,
        "net_btc_beta": 0.01,
        "gross_leverage": 1.1,
        "solve_ms": solve_ms,
        "converged": converged,
        "weight_l1_drift_vs_autopilot": weight_l1_drift,
        "treasury": {
            "required_margin_usd": req_margin,
            "free_collateral_usd": free_collat,
            "tier0_lending_usd": tier0_usd,
            "yield_stack_usd": 0.0,
            "hlp_vault_usd": hlp_usd,
            "unswept_cash_pct": 0.0,
            "hlp_weight": hlp_weight,
        },
    }


