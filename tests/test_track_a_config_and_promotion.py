"""Tests for Track A: Declarative YAML Config Cutover & Unified Portfolio Promotion Gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import typer.main

from hl_quant.common import (
    ALLOWED_STRATEGY_CONFIGS,
    ConfigSecurityError,
    build_autopilot_cli_args_from_config,
    build_unified_portfolio_promotion_policy_from_config,
    load_strategy_config,
)
from hl_quant.low_latency_runner import LowLatencyRunnerConfig
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.shadow import (
    UnifiedPortfolioPromotionPolicy,
    UnifiedPortfolioPromotionVerdict,
    evaluate_unified_portfolio_promotion_gate,
)

from scripts.analytics import run_hl_shadow_tick as shadow_cli
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli
from scripts.ops import run_hl_low_latency_runner as ll_cli
from scripts.ops import run_hl_market_data_daemon as mdd_cli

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


def test_v2_runner_config_loading_helpers(tmp_path: Path) -> None:
    # Unified portfolio promotion policy builder
    policy = build_unified_portfolio_promotion_policy_from_config()
    assert isinstance(policy, UnifiedPortfolioPromotionPolicy)
    assert policy.min_clean_shadow_ticks == 168
    assert policy.min_clean_hours == pytest.approx(168.0)
    assert policy.min_pretrade_netting_efficiency_pct == pytest.approx(5.0)
    assert policy.min_cumulative_fee_savings_usd == pytest.approx(0.0)
    assert policy.max_optimizer_latency_p99_ms == pytest.approx(5.0)
    assert policy.max_weight_l1_drift_vs_autopilot == pytest.approx(0.35)
    assert policy.require_zero_hard_violations is True
    assert policy.require_reconciliation_parity is True

    # LowLatency runner YAML defaults (always dry_run=True)
    ll_cfg = ll_cli.load_low_latency_config_from_yaml()
    assert isinstance(ll_cfg, LowLatencyRunnerConfig)
    assert ll_cfg.max_quote_age_ms == pytest.approx(1500.0)
    assert ll_cfg.max_feed_stale_ms == pytest.approx(5000.0)
    assert ll_cfg.hip3_growth_only is True
    assert ll_cfg.settlement_window_start_s == 300
    assert ll_cfg.settlement_window_end_s == 5
    assert ll_cfg.dry_run is True

    # MarketDataDaemon YAML defaults
    mdd_defaults = mdd_cli.load_market_data_daemon_defaults()
    assert mdd_defaults["max_stale_ms"] == 5000
    default_coins = set(str(mdd_defaults["default_coins"]).split(","))
    assert "BTC" in default_coins
    assert default_coins.isdisjoint({"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"})

    # Shadow runner evaluation tick loads YAML PromotionPolicy cleanly when policy=None
    shadow_root = tmp_path / "shadow_paper"
    shadow_root.mkdir(parents=True)
    shadow_rep = shadow_cli.run_shadow_evaluation_tick(
        shadow_root,
        strategy_id="xs_meta",
        now_ms=1_796_600_000_000,
    )
    assert shadow_rep["active_config_version"] == "v1"

    # Unified portfolio tick loads YAML defaults and persists promotion_gate block
    up_root = tmp_path / "up_paper"
    up_root.mkdir(parents=True)
    state = unified_cli.run_unified_portfolio_tick(
        up_root,
        equity_usd=100_000.0,
        now_ms=1_796_600_000_000,
    )
    assert "promotion_gate" in state
    pg = state["promotion_gate"]
    assert pg["status"] == "NOT_READY"
    assert pg["eligible_for_cutover"] is False
    assert pg["summary_metrics"]["clean_shadow_ticks"] == 1
    assert (up_root / "hl_unified_portfolio" / "history.jsonl").is_file()
    persisted = json.loads((up_root / "hl_unified_portfolio" / "state.json").read_text(encoding="utf-8"))
    assert persisted["promotion_gate"] == pg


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


def test_promotion_gate_ready_verdict() -> None:
    base_ms = 1_796_000_000_000
    # 169 hourly ticks -> 168.0 exact clean hours and 169 clean ticks
    rows = [_make_clean_tick(base_ms + i * 3_600_000) for i in range(169)]
    verdict = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)

    assert isinstance(verdict, UnifiedPortfolioPromotionVerdict)
    assert verdict.status == "READY"
    assert verdict.eligible_for_cutover is True
    assert verdict.failed_reasons == []
    assert all(chk["passed"] for chk in verdict.checks)
    assert verdict.summary_metrics["clean_shadow_ticks"] == 169
    assert verdict.summary_metrics["clean_hours"] == pytest.approx(168.0)
    assert verdict.summary_metrics["avg_pretrade_netting_efficiency_pct"] == pytest.approx(18.0)
    assert verdict.summary_metrics["cumulative_fee_savings_usd"] == pytest.approx(169 * 12.5)
    assert verdict.summary_metrics["optimizer_latency_p99_ms"] <= 5.0
    assert verdict.summary_metrics["hard_violations_count"] == 0
    assert verdict.summary_metrics["reconciliation_parity"] is True

    # Strict JSON round-trip (no NaN/Inf)
    encoded = json.dumps(verdict.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["status"] == "READY"
    assert decoded["eligible_for_cutover"] is True
    assert decoded["evaluated_at_utc"].endswith("Z")


def test_promotion_gate_not_ready_for_insufficient_history() -> None:
    base_ms = 1_796_000_000_000
    rows = [_make_clean_tick(base_ms + i * 3_600_000) for i in range(24)]
    verdict = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)

    assert verdict.status == "NOT_READY"
    assert verdict.eligible_for_cutover is False
    assert any("insufficient_clean_shadow_ticks" in r for r in verdict.failed_reasons)
    assert any("insufficient_clean_hours" in r for r in verdict.failed_reasons)


def test_promotion_gate_blocked_on_hard_violation_latency_drift_and_parity() -> None:
    base_ms = 1_796_000_000_000
    clean_rows = [_make_clean_tick(base_ms + i * 3_600_000) for i in range(169)]

    # 1. Hard violation (optimizer failed to converge)
    bad_conv = list(clean_rows)
    bad_conv[-1] = _make_clean_tick(base_ms + 168 * 3_600_000, converged=False)
    v_conv = evaluate_unified_portfolio_promotion_gate(bad_conv[-1], history_rows=bad_conv)
    assert v_conv.status == "BLOCKED"
    assert v_conv.eligible_for_cutover is False
    assert any("hard_violations_detected" in r for r in v_conv.failed_reasons)

    # 2. Hard violation (HLP weight > 5% cap)
    bad_hlp = list(clean_rows)
    bad_hlp[-1] = _make_clean_tick(base_ms + 168 * 3_600_000, hlp_weight=0.07)
    v_hlp = evaluate_unified_portfolio_promotion_gate(bad_hlp[-1], history_rows=bad_hlp)
    assert v_hlp.status == "BLOCKED"
    assert v_hlp.summary_metrics["hard_violations_count"] >= 1

    # 3. Latency p99 breach (> 5.0 ms)
    slow_rows = [_make_clean_tick(base_ms + i * 3_600_000, solve_ms=1.0) for i in range(165)] + [
        _make_clean_tick(base_ms + (165 + j) * 3_600_000, solve_ms=14.5) for j in range(4)
    ]
    v_lat = evaluate_unified_portfolio_promotion_gate(slow_rows[-1], history_rows=slow_rows)
    assert v_lat.status == "BLOCKED"
    assert any("optimizer_latency_p99_breach" in r for r in v_lat.failed_reasons)

    # 4. Weight L1 drift breach (computed from target_weights vs autopilot_weights)
    drift_snap = dict(clean_rows[-1])
    drift_snap.pop("weight_l1_drift_vs_autopilot", None)
    drift_snap["target_weights"] = {"BTC": 0.25, "ETH": -0.25}
    drift_snap["autopilot_weights"] = {"BTC": 0.0, "ETH": 0.0}
    v_drift = evaluate_unified_portfolio_promotion_gate(drift_snap, history_rows=clean_rows[:-1] + [drift_snap])
    assert v_drift.status == "BLOCKED"
    assert v_drift.summary_metrics["weight_l1_drift_vs_autopilot"] == pytest.approx(0.50)
    assert any("weight_l1_drift_breach" in r for r in v_drift.failed_reasons)

    # 5. Reconciliation parity breach (treasury accounting conservation mismatch)
    bad_rec = dict(clean_rows[-1])
    bad_rec["treasury"] = dict(bad_rec["treasury"], tier0_lending_usd=10_000.0)
    v_rec = evaluate_unified_portfolio_promotion_gate(bad_rec, history_rows=clean_rows[:-1] + [bad_rec])
    assert v_rec.status == "BLOCKED"
    assert v_rec.summary_metrics["reconciliation_parity"] is False
    assert "reconciliation_parity_failed" in v_rec.failed_reasons


def test_promotion_gate_latency_tolerates_one_spike_in_short_post_deploy_window() -> None:
    """A fresh deploy leaves 10-48 solves. One CPU spike must not become the p99, two must."""
    base_ms = 1_796_000_000_000
    rows = [_make_clean_tick(base_ms + i * 3_600_000) for i in range(169)]
    for row in rows:
        row["build_sha"] = "old"
    # The latency window restarts on the new build: 12 solves, one container spike.
    for j, row in enumerate(rows[-12:]):
        row["build_sha"] = "new"
        row["solve_ms"] = 7.39 if j == 5 else 1.47
    one = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)
    assert one.summary_metrics["optimizer_latency_p99_ms"] == pytest.approx(1.47)
    assert not any("optimizer_latency_p99" in r for r in one.failed_reasons)

    rows[-3]["solve_ms"] = 7.39
    two = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)
    assert two.status == "BLOCKED"
    assert any("optimizer_latency_p99_breach:7.390ms" in r for r in two.failed_reasons)
