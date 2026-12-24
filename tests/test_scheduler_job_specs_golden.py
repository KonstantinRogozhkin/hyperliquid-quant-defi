"""Golden snapshot of the full scheduler job table (``build_job_specs`` + opt-in v2 jobs).

Freezes, for a fixed set of environments, every ``JobSpec`` field, the exact argv of each
job (with and without Telegram), the enable/credential gate verdicts, and the per-plane
job lists. Any refactoring of ``hl_quant.scheduler`` (e.g. moving parameter defaults to
YAML) must keep this snapshot byte-identical.

Machine-specific values are normalized: ``sys.executable`` -> ``<PYTHON>``, repository
root -> ``<ROOT>``, data dir -> ``<DATA>``.

Regenerate only for an intentional behaviour change::

    SCHEDULER_GOLDEN_UPDATE=1 .venv/bin/pytest -q tests/test_scheduler_job_specs_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest

from hl_quant import scheduler as sched

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "scheduler_job_specs_golden.json"
FAKE_DATA_DIR = Path("/__hl_golden_data__")

# Placeholders only: the gates check non-emptiness, values never reach any argv.
_FAKE_KEY = "golden-placeholder-private-key"
_FAKE_ADDR = "golden-placeholder-account"

SCENARIOS: dict[str, dict[str, str]] = {
    # 1. No HL_* variables at all: pure code/YAML defaults.
    "empty_env": {},
    # 2. Every opt-in switch that adds/removes/reshapes jobs is turned on.
    "all_optional_jobs_enabled": {
        "HL_ENABLE_METAMODEL_PAPER": "true",
        "HL_ENABLE_TESTNET_EXECUTION": "true",
        "HL_TESTNET_PRIVATE_KEY": _FAKE_KEY,
        "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDR,
        "HL_AUTOPILOT_HOURLY": "true",
        "HL_STRESS_SCANNERS_HOURLY": "true",
        "HL_USE_XS_META_COMBINER": "true",
        "HL_ENABLE_V2_SHADOW_JOBS": "true",
    },
    # 3. Meta-combiner without the promoted pool, testnet address only (attribution gates).
    "xs_meta_combiner_without_promoted_pool": {
        "HL_USE_XS_META_COMBINER": "true",
        "HL_XS_META_INCLUDE_PROMOTED_POOL": "false",
        "HL_XS_REALISTIC_ALO_FILL": "false",
        "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDR,
    },
    # 4. Point overrides of value parameters + optional "append if set" parameters.
    "param_overrides": {
        "HL_SNAPSHOT_COINS": "BTC,ETH",
        "HL_PAPER_MAX_COINS": "12",
        "HL_TESTNET_SIGNAL_SOURCE": "Stat_Arb",
        "HL_TESTNET_ALLOW_COINS": "BTC,ETH,SOL",
        "HL_TESTNET_MAX_CHILD_USD": "100",
        "HL_TESTNET_MAX_ENTRY_SPREAD_BPS": "9.5",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD": "750",
        "HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT": "0.2",
        "HL_TESTNET_SECOND_LEG_TIMEOUT_S": "7",
        "HL_TESTNET_MAX_IOC_SLIPPAGE_BPS": "11",
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT": "4.5",
        "HL_LIQ_TOP_WHALES": "30",
        "HL_LIQ_TOP_FUNDING_COINS": "5",
        "HL_MM_CALIBRATION_COINS": "BTC,xyz:GOLD",
        "HL_MM_CALIBRATION_SEC": "900",
        "HL_MM_CALIBRATION_HORIZON_SEC": "3",
        "HL_MM_MIN_BOOK_SPREAD_BPS": "2.5",
        "HL_MM_COINS": "BTC,ETH",
        "HL_MM_GAMMA": "0.2",
        "HL_SETTLEMENT_INTERVAL": "5m",
        "HL_SETTLEMENT_MAX_COINS": "10",
        "HL_STAT_ARB_ENTRY_Z": "2.5",
        "HL_STAT_ARB_BLACKLISTED_PAIRS": "A/B",
        "HL_STAT_ARB_EXTRA_PAIRS": "BTC/ETH",
        "HL_STAT_ARB_STATIONARITY_MIN_REV_PROB": "0.6",
        "HL_STAT_ARB_MAX_LOSS_BPS": "120",
        "HL_STAT_ARB_MAX_LOSS_VOL_MULT": "2.5",
        "HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS": "300",
        "HL_BOROS_MAX_SLOTS": "2",
        "HL_BOROS_CHILD_CLIP_USD": "1000",
        "HL_MICRO_ALPHA_SLOT_USD": "3000",
        "HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_USD": "250",
        "HL_XSEC_ALPHA_GROSS_LEV": "1.2",
        "HL_XSEC_ALPHA_MIN_OI_USD": "7000000",
        "HL_XS_MARGIN_BUFFER_SHARE": "0.05",
        "HL_XS_FSHOCK_EMA_ALPHA": "0.1",
        "HL_XS_SVOL_REBAL_HOURS": "2.0",
        "HL_XS_CLV_DEADBAND_FRAC": "0.1",
        "HL_XS_FVR_GROSS_LEV": "1.1",
        "HL_LISTING_SHORT_MAX_SLOTS": "3",
        "HL_PROMOTED_POOL_GROSS_LEV": "1.0",
        "HL_PROMOTED_ALPHAS_DIR": "/srv/promoted",
        "HL_HIP3_MAX_SLOTS": "3",
        "HL_CEX_DEX_SLOT_NOTIONAL_USD": "8000",
        "HL_CROSS_DEX_MAX_SLOTS": "5",
        "HL_SPOT_PERP_HLP_RESERVE_SHARE": "0.1",
        "HL_AP_STAT_ARB_PRE_CAP": "0.1",
    },
    # 5. Every boolean behaviour toggle flipped away from its default.
    "boolean_toggles_flipped": {
        "HL_TESTNET_TWO_LEG_SEQUENTIAL": "false",
        "HL_MM_HIP3_GROWTH_MODE": "false",
        "HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE": "false",
        "HL_STAT_ARB_VOL_ADAPTIVE_ENTRY_Z": "false",
        "HL_STAT_ARB_ENABLE_ADAPTIVE_HL_EXIT": "false",
        "HL_STAT_ARB_USE_V3_UNIVERSE": "false",
        "HL_STAT_ARB_ENABLE_MFE_PARTIAL_TP": "true",
        "HL_STAT_ARB_ENABLE_PROB_MODEL": "false",
        "HL_STAT_ARB_ENABLE_HIP3_GROWTH": "true",
        "HL_STAT_ARB_REQUIRE_NON_NEG_FUNDING": "true",
        "HL_MM_V31_HIP3_GROWTH": "false",
        "HL_MM_PAUSE_US_OPEN_EQUITIES": "false",
        "HL_MM_PAUSE_WEEKEND_EQUITIES": "true",
        "HL_MM_REQUIRE_BOOK_HALF_GE_CAL": "true",
        "HL_BOROS_ALLOW_SPREAD_MARKETS": "true",
        "HL_MICRO_ALPHA_OI_SCALED_CLIP_GATE": "false",
        "HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP": "false",
        "HL_MICRO_ALPHA_ECONOMIC_SPREAD_GATE": "false",
        "HL_MICRO_ALPHA_POSITIVE_ONLY": "true",
        "HL_MICRO_ALPHA_H2_BOUNCE_ENABLED": "true",
        "HL_XSEC_USE_RL_ENSEMBLE": "false",
        "HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP": "false",
        "HL_LISTING_SHORT_IDLE_SWEEP": "true",
        "HL_SPOT_PERP_PORTFOLIO_MARGIN": "false",
        "HL_SPOT_PERP_ALLOW_BASELINE_CARRY": "false",
        "HL_CROSS_DEX_REQUIRE_7D_STABILITY": "true",
        "HL_CROSS_DEX_ENABLE_PARADEX": "true",
        "HL_CROSS_DEX_ENABLE_DYDX": "true",
        "HL_CROSS_DEX_ENABLE_ASTER": "false",
        "HL_CROSS_DEX_ENABLE_VARIATIONAL": "false",
        "HL_CROSS_DEX_ENABLE_GRVT": "false",
        "HL_HIP3_UNDERWATER_ROE_EXIT": "false",
        "HL_HIP3_CONCAVE_CHILD_SLICING": "false",
        "HL_HIP3_ALLOW_US_OVERNIGHT": "false",
        "HL_HIP3_ENABLE_LIGHTER_RWA": "false",
        "HL_HIP3_ENABLE_VARIATIONAL_RWA": "false",
        "HL_HIP3_ALLOW_WEEKEND_EXTREME_CARRY": "false",
        "HL_CEX_DEX_STREAK_DECAY_HYSTERESIS": "false",
        "HL_CEX_DEX_DISCRETE_SETTLEMENT": "false",
        "HL_CEX_DEX_REALISTIC_ALO": "false",
    },
    # 6. Explicitly empty values: ``os.environ.get(name, default)`` returns "" (NOT the
    #    default) — the precedence "explicit env > default" must survive refactoring.
    "blank_values": {
        "HL_PAPER_MAX_COINS": "",
        "HL_SNAPSHOT_COINS": "",
        "HL_TESTNET_SIGNAL_SOURCE": "   ",
        "HL_TESTNET_ALLOW_COINS": "",
        "HL_TESTNET_MAX_CHILD_USD": "",
        "HL_MM_CALIBRATION_COINS": "  ",
        "HL_MM_CALIBRATION_SEC": "",
        "HL_STAT_ARB_EXTRA_PAIRS": "",
        "HL_STAT_ARB_MAX_LOSS_BPS": "  ",
        "HL_XS_FSHOCK_GROSS_LEV": "",
        "HL_CEX_DEX_SLOT_NOTIONAL_USD": "",
        "HL_MM_COINS": "",
        "HL_PROMOTED_ALPHAS_DIR": " ",
    },
    # 7..10. Signal-source routing branches (testnet executor / watchdog / attribution).
    "signal_source_xs_funding_vr": {"HL_TESTNET_SIGNAL_SOURCE": "xs_funding_vr", "HL_MM_CALIBRATION_SEC": "abc"},
    "signal_source_micro_alpha": {"HL_TESTNET_SIGNAL_SOURCE": "micro_alpha", "HL_MM_CALIBRATION_SEC": "60"},
    "signal_source_shock_plus_stat_arb": {"HL_TESTNET_SIGNAL_SOURCE": "xs_funding_shock+stat_arb"},
    "signal_source_metamodel": {"HL_TESTNET_SIGNAL_SOURCE": "metamodel"},
    "signal_source_xs_core": {"HL_TESTNET_SIGNAL_SOURCE": "xs_core"},
}


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        if value == sys.executable:
            return "<PYTHON>"
        root = str(sched.ROOT_DIR)
        data = str(FAKE_DATA_DIR)
        if value.startswith(root):
            return "<ROOT>" + value[len(root) :]
        if value.startswith(data):
            return "<DATA>" + value[len(data) :]
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def _job_payload(job: sched.JobSpec) -> dict[str, Any]:
    cmd = _normalize(job.build_command(sched.ROOT_DIR, FAKE_DATA_DIR, False))
    cmd_tg = _normalize(job.build_command(sched.ROOT_DIR, FAKE_DATA_DIR, True))
    enabled, enabled_reason = job.is_enabled()
    creds_ok, creds_reason = job.has_required_credentials()
    return {
        "name": job.name,
        "description": job.description,
        "cron_expr": job.cron_expr,
        "minutes": list(job.minutes),
        "hours": None if job.hours is None else list(job.hours),
        "timeout_s": job.timeout_s,
        "readonly": job.readonly,
        "bootstrap_eligible": job.bootstrap_eligible,
        "retries": job.retries,
        "minute_seconds": [list(p) for p in job.minute_seconds],
        "minute_max_catchup_lag_s": [list(p) for p in job.minute_max_catchup_lag_s],
        "ledger_lock_name": job.ledger_lock_name,
        "plane": job.plane,
        "is_enabled": [enabled, enabled_reason],
        "has_required_credentials": [creds_ok, creds_reason],
        "command": cmd,
        # Only stored when Telegram changes the argv, to keep the snapshot reviewable.
        "command_telegram": cmd_tg if cmd_tg != cmd else None,
    }


def _snapshot_scenario(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> dict[str, Any]:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    base = sched.build_job_specs()
    jobs = sched._apply_optional_v2_scheduler_jobs(base)
    return {
        "env": dict(sorted(env.items())),
        "build_job_specs_names": [j.name for j in base],
        "planes": {
            plane: [j.name for j in sched.filter_jobs_by_plane(jobs, plane)]
            for plane in sched.VALID_WORKER_PLANES
        },
        "jobs": [_job_payload(j) for j in jobs],
    }


BASELINE = "empty_env"


def _build_snapshot(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Full snapshot; non-baseline jobs identical to the baseline are folded into a marker.

    The folding is lossless: ``{"name": X, "same_as_baseline": true}`` means the job payload is
    byte-identical to the ``empty_env`` payload, and the comparison below expands it back.
    """
    raw: dict[str, Any] = {}
    for name, env in SCENARIOS.items():
        with monkeypatch.context() as mp:
            raw[name] = _snapshot_scenario(mp, env)
    base_jobs = {j["name"]: j for j in raw[BASELINE]["jobs"]}
    for name, scenario in raw.items():
        if name == BASELINE:
            continue
        scenario["jobs"] = [
            {"name": j["name"], "same_as_baseline": True} if base_jobs.get(j["name"]) == j else j
            for j in scenario["jobs"]
        ]
    return raw


def _expand(snapshot: dict[str, Any]) -> dict[str, Any]:
    base_jobs = {j["name"]: j for j in snapshot[BASELINE]["jobs"]}
    out: dict[str, Any] = {}
    for name, scenario in snapshot.items():
        jobs = [base_jobs[j["name"]] if j.get("same_as_baseline") else j for j in scenario["jobs"]]
        out[name] = {**scenario, "jobs": jobs}
    return out


def _render(value: Any, indent: int = 0) -> str:
    """Deterministic JSON: objects one key per line, scalar lists (argv) inline."""
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict) and value:
        items = [f"{inner}{json.dumps(k)}: {_render(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and value and any(isinstance(v, (dict, list)) for v in value):
        items = [f"{inner}{_render(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


def test_scheduler_job_specs_match_golden_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = _build_snapshot(monkeypatch)
    rendered = _render(snapshot) + "\n"
    if os.environ.get("SCHEDULER_GOLDEN_UPDATE") == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(rendered, encoding="utf-8")
    assert GOLDEN_PATH.is_file(), f"missing golden snapshot {GOLDEN_PATH}; run with SCHEDULER_GOLDEN_UPDATE=1"
    expected = _expand(json.loads(GOLDEN_PATH.read_text(encoding="utf-8")))
    got_full = _expand(snapshot)
    assert list(got_full) == list(expected), "scenario set drifted"
    for scenario in expected:
        exp, got = expected[scenario], got_full[scenario]
        assert got["env"] == exp["env"], scenario
        assert got["build_job_specs_names"] == exp["build_job_specs_names"], scenario
        assert got["planes"] == exp["planes"], scenario
        exp_jobs = {j["name"]: j for j in exp["jobs"]}
        got_jobs = {j["name"]: j for j in got["jobs"]}
        assert list(got_jobs) == list(exp_jobs), scenario
        for job_name, exp_job in exp_jobs.items():
            assert got_jobs[job_name] == exp_job, f"{scenario}:{job_name}"
    assert rendered == GOLDEN_PATH.read_text(encoding="utf-8")


def test_golden_snapshot_is_portable_and_secret_free() -> None:
    text = GOLDEN_PATH.read_text(encoding="utf-8")
    assert str(sched.ROOT_DIR) not in text
    assert sys.executable not in text
    snapshot = _expand(json.loads(text))
    assert len(snapshot[BASELINE]["jobs"]) == 47
    for scenario in snapshot.values():
        for job in scenario["jobs"]:
            for token in job["command"] + (job["command_telegram"] or []):
                assert _FAKE_KEY not in token and _FAKE_ADDR not in token


def test_executor_side_mm_audit_never_points_at_the_live_mm_account(tmp_path: Path) -> None:
    """``--mm-audit-log`` marks MM orders that share the *executor's* address (foreign oids/coins).

    The live MM (``mm_testnet_live``) quotes on its own wallet or sub-account. Pointing an executor-side
    job at its audit would drop the MM coins (BTC/ETH) from the executor's targets and count them as
    known on an account where they never trade.
    """
    jobs = {j.name: j for j in sched.build_job_specs()}
    live_cmd = jobs["mm_testnet_live"].build_command(Path("/repo"), tmp_path, False)
    live_dir = live_cmd[live_cmd.index("--output-dir") + 1]
    assert live_dir == str(tmp_path / "paper/hl_mm_testnet_live")
    checked = 0
    for job in jobs.values():
        cmd = job.build_command(Path("/repo"), tmp_path, False)
        if "--mm-audit-log" not in cmd:
            continue
        checked += 1
        mm_log = cmd[cmd.index("--mm-audit-log") + 1]
        assert not mm_log.startswith(live_dir), (job.name, mm_log)
        assert mm_log == str(tmp_path / "paper/hl_mm_testnet/mm_audit.jsonl"), job.name
    assert checked >= 3  # testnet_executor, testnet_orphan_watchdog, testnet_attribution
