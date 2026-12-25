"""``config/strategies/scheduler_defaults.yaml``: loader guards, precedence and code/YAML parity."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re

import pytest

from hl_quant import scheduler as sched
from hl_quant.common.config_loader import (
    SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS,
    SECURITY_PROTECTED_CONFIG_KEYS,
    ConfigSecurityError,
    default_config_root,
    load_scheduler_param_defaults,
    load_strategy_config,
)

_PARAM_HELPERS = {"_param", "_param_nonblank", "_param_flags"}
_ENV_RE = re.compile(r"^HL_[A-Z0-9_]+$")


def _write_profile(root: Path, body: str) -> Path:
    strategies = root / "strategies"
    strategies.mkdir(parents=True, exist_ok=True)
    (strategies / "scheduler_defaults.yaml").write_text(body, encoding="utf-8")
    return root


def _profile(params: str, *, extra_top: str = "") -> str:
    return f'version: "1.0.0"\nstrategy_id: "scheduler_defaults"\n{extra_top}jobs:\n  sample:\n{params}'


def _clear_hl_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)


def _scheduler_param_names_in_code() -> set[str]:
    """Static set of env names the scheduler resolves through the YAML-backed helpers."""
    # The facade re-exports; the helpers are called in the ``hl_quant.scheduling`` package.
    pkg_dir = Path(sched.__file__).with_name("scheduling")
    trees = [ast.parse(p.read_text(encoding="utf-8")) for p in sorted(pkg_dir.glob("*.py"))]
    names: set[str] = set()
    for node in (n for tree in trees for n in ast.walk(tree)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _PARAM_HELPERS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and _ENV_RE.match(sub.value):
                    names.add(sub.value)
    return names


def test_repository_profile_loads_as_flat_string_map() -> None:
    defaults = load_scheduler_param_defaults()
    assert len(defaults) == 118
    assert all(isinstance(v, str) for v in defaults.values())
    # Textual values survive verbatim (no YAML float coercion).
    assert defaults["HL_LISTING_SHORT_SLOT_FRAC"] == "0.10"
    assert defaults["HL_PROMOTED_POOL_GROSS_LEV"] == "2.25"
    assert defaults["HL_STAT_ARB_EXTRA_PAIRS"] == ""
    doc = load_strategy_config("scheduler_defaults")
    assert doc["strategy_id"] == "scheduler_defaults"


def test_yaml_keys_match_scheduler_code_exactly() -> None:
    """No YAML default is dead, and every helper lookup has a YAML default."""
    assert _scheduler_param_names_in_code() == set(load_scheduler_param_defaults())


def test_repository_profile_contains_no_protected_env_names() -> None:
    for name in load_scheduler_param_defaults():
        low = name.lower()
        assert not any(tok in low for tok in SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS), name
        assert not any(tok in low for tok in SECURITY_PROTECTED_CONFIG_KEYS), name
        assert not name.startswith(("HL_TESTNET_", "HL_ENABLE_", "HL_USE_", "HL_ALLOW_")), name


@pytest.mark.parametrize(
    "env_name",
    [
        "HL_ENABLE_TESTNET_EXECUTION",
        "HL_ENABLE_METAMODEL_PAPER",
        "HL_USE_XS_META_COMBINER",
        "HL_ALLOW_MAINNET_MICRO_EXECUTION",
        "HL_TESTNET_PRIVATE_KEY",
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_MAX_CHILD_USD",
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT",
        "HL_TESTNET_API_URL",
        "HL_MAINNET_API_URL",
        "HL_KILL_SWITCH",
        "HL_CIRCUIT_BREAKER_PATH",
        "HL_AUTH_SECRET",
        "HL_ADMIN_WALLETS",
        "HL_METRICS_BEARER_TOKEN",
        "HL_TELEGRAM_ENABLED",
        "HL_DATA_DIR",
        "HL_WORKER_PLANE",
        "HL_ENV_PROFILE",
    ],
)
def test_protected_env_names_are_rejected(tmp_path: Path, env_name: str) -> None:
    root = _write_profile(tmp_path, _profile(f'    {env_name}: "1"\n'))
    with pytest.raises(ConfigSecurityError):
        load_scheduler_param_defaults(config_root=root)


@pytest.mark.parametrize(
    "params",
    [
        '    testnet_api_url: "https://api.hyperliquid.xyz"\n',
        "    enable_testnet_execution: true\n",
        '    HL_SNAPSHOT_COINS: "0x' + "ab" * 32 + '"\n',
    ],
)
def test_generic_security_guards_still_apply(tmp_path: Path, params: str) -> None:
    root = _write_profile(tmp_path, _profile(params))
    with pytest.raises(ConfigSecurityError):
        load_scheduler_param_defaults(config_root=root)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (_profile("    HL_PAPER_MAX_COINS: 35\n"), "scheduler_default_must_be_string"),
        (_profile("    HL_LISTING_SHORT_SLOT_FRAC: 0.10\n"), "scheduler_default_must_be_string"),
        (_profile('    hl_paper_max_coins: "35"\n'), "invalid_scheduler_env_name"),
        (_profile('    PAPER_MAX_COINS: "35"\n'), "invalid_scheduler_env_name"),
        (
            _profile('    HL_PAPER_MAX_COINS: "35"\n  other:\n    HL_PAPER_MAX_COINS: "40"\n'),
            "duplicate_scheduler_default",
        ),
        (_profile('    HL_PAPER_MAX_COINS: "35"\n', extra_top="overrides: {}\n"), "unknown_scheduler_defaults_keys"),
        ('version: "1"\nstrategy_id: "autopilot"\njobs:\n  s:\n    HL_X: "1"\n', "strategy_id_mismatch"),
    ],
)
def test_malformed_profiles_are_rejected(tmp_path: Path, body: str, match: str) -> None:
    root = _write_profile(tmp_path, body)
    with pytest.raises(ValueError, match=match):
        load_scheduler_param_defaults(config_root=root)


def test_build_job_specs_fails_closed_on_protected_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _write_profile(tmp_path, _profile('    HL_TESTNET_MAX_CHILD_USD: "100000"\n'))
    monkeypatch.setattr(sched, "load_scheduler_param_defaults", lambda: load_scheduler_param_defaults(config_root=root))
    with pytest.raises(ConfigSecurityError):
        sched.build_job_specs()


def _stat_arb_entry_z(tmp_path: Path) -> str:
    cmd = {j.name: j for j in sched.build_job_specs()}["stat_arb_paper"].build_command(Path("/app"), tmp_path, False)
    return cmd[cmd.index("--entry-z") + 1]


def test_precedence_env_over_yaml_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hl_env(monkeypatch)
    assert _stat_arb_entry_z(tmp_path) == load_scheduler_param_defaults()["HL_STAT_ARB_ENTRY_Z"]

    custom = dict(load_scheduler_param_defaults(), HL_STAT_ARB_ENTRY_Z="9.9")
    monkeypatch.setattr(sched, "load_scheduler_param_defaults", lambda: dict(custom))
    assert _stat_arb_entry_z(tmp_path) == "9.9"  # YAML is the source of the default

    monkeypatch.setenv("HL_STAT_ARB_ENTRY_Z", "3.1")
    assert _stat_arb_entry_z(tmp_path) == "3.1"  # explicit env wins

    monkeypatch.setenv("HL_STAT_ARB_ENTRY_Z", "")
    assert _stat_arb_entry_z(tmp_path) == ""  # even an explicitly empty env wins


def test_missing_yaml_default_raises_named_key_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hl_env(monkeypatch)
    partial = {k: v for k, v in load_scheduler_param_defaults().items() if k != "HL_BOROS_MAX_SLOTS"}
    monkeypatch.setattr(sched, "load_scheduler_param_defaults", lambda: dict(partial))
    jobs = {j.name: j for j in sched.build_job_specs()}
    with pytest.raises(KeyError, match="scheduler_param_default_missing:HL_BOROS_MAX_SLOTS"):
        jobs["boros_paper"].build_command(Path("/app"), tmp_path, False)


def test_default_config_root_ships_profile() -> None:
    assert (default_config_root() / "strategies" / "scheduler_defaults.yaml").is_file()
