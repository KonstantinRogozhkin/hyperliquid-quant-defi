"""``hl_quant.common.env``: canonical parsing, strict execution flags and registry defaults."""

from __future__ import annotations

import json

import pytest

from hl_quant.common import env

NAME = "HL_TEST_COMMON_ENV_VAR"

TRUTHY_RAW = ("1", "true", "yes", "on", "TRUE", "True", "YES", "On", " on ", "\ttrue\n", "TRUE ")
FALSY_RAW = ("0", "false", "no", "off", "FALSE", "False", "NO", "Off", " off ", "\tno\n", "0 ")
BLANK_RAW = ("", " ", "\t", "\n  ")
GARBAGE_RAW = ("2", "-1", "y", "n", "t", "f", "enable", "disabled", "ON!", "tru", "yes please", "nan", "1.0", "０")


def _legacy_env_flag(raw: str | None, default: bool) -> bool:
    """Verbatim body of the pre-refactor ``_env_flag`` helpers (scheduler, executor, shadow ledger)."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _set(monkeypatch: pytest.MonkeyPatch, name: str, raw: str | None) -> None:
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)


# --------------------------------------------------------------------------- env_bool


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("raw", TRUTHY_RAW)
def test_env_bool_truthy(monkeypatch: pytest.MonkeyPatch, raw: str, default: bool) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_bool(NAME, default) is True


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("raw", FALSY_RAW)
def test_env_bool_falsy(monkeypatch: pytest.MonkeyPatch, raw: str, default: bool) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_bool(NAME, default) is False


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("raw", (None, *BLANK_RAW, *GARBAGE_RAW))
def test_env_bool_unset_blank_and_garbage_return_default(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, default: bool
) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_bool(NAME, default) is default


def test_env_bool_default_is_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NAME, raising=False)
    assert env.env_bool(NAME) is False


def test_canonical_token_sets() -> None:
    assert env.TRUTHY == {"1", "true", "yes", "on"}
    assert env.FALSY == {"0", "false", "no", "off"}
    assert not env.TRUTHY & env.FALSY


# --------------------------------------------------------------------------- strict flags


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("raw", (None, *TRUTHY_RAW, *FALSY_RAW, *BLANK_RAW, *GARBAGE_RAW))
def test_env_bool_strict_is_byte_for_byte_the_legacy_helper(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, default: bool
) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_bool_strict(NAME, default) is _legacy_env_flag(raw, default)


@pytest.mark.parametrize("raw", GARBAGE_RAW)
def test_env_bool_strict_garbage_never_enables_a_default_on_flag(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_bool_strict(NAME, True) is False
    assert env.env_bool(NAME, True) is True  # the lenient parser would keep it on: never use it for gates


@pytest.mark.parametrize("raw", (None, *TRUTHY_RAW, *FALSY_RAW, *BLANK_RAW, *GARBAGE_RAW))
def test_testnet_execution_opt_in_keeps_its_exact_semantics(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    _set(monkeypatch, "HL_ENABLE_TESTNET_EXECUTION", raw)
    assert env.testnet_execution_enabled() is _legacy_env_flag(raw, False)


@pytest.mark.parametrize("raw", (None, *FALSY_RAW, *BLANK_RAW, *GARBAGE_RAW))
def test_testnet_execution_stays_off_for_anything_but_a_truthy_token(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    _set(monkeypatch, "HL_ENABLE_TESTNET_EXECUTION", raw)
    assert env.testnet_execution_enabled() is False


@pytest.mark.parametrize("raw", (None, *TRUTHY_RAW, *FALSY_RAW, *BLANK_RAW, *GARBAGE_RAW))
def test_scheduler_execution_gates_keep_legacy_parsing(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    from hl_quant.scheduling import commands, specs

    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0x" + "1" * 64)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    _set(monkeypatch, "HL_ENABLE_TESTNET_EXECUTION", raw)
    assert specs._testnet_exec_enabled()[0] is _legacy_env_flag(raw, False)

    _set(monkeypatch, "HL_TESTNET_TWO_LEG_SEQUENTIAL", raw)
    on = _legacy_env_flag(raw, True)
    assert commands._env_toggle("HL_TESTNET_TWO_LEG_SEQUENTIAL", True, "--on", "--off", strict=True) == (
        ["--on"] if on else ["--off"]
    )

    _set(monkeypatch, "HL_MM_TESTNET_LIVE", raw)
    monkeypatch.setattr(specs, "_mm_testnet_live_creds", lambda: (True, "credentials_ok"))
    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    assert specs._mm_testnet_live_enabled()[0] is _legacy_env_flag(raw, True)


@pytest.mark.parametrize("raw", (None, *TRUTHY_RAW, *FALSY_RAW, *BLANK_RAW, *GARBAGE_RAW))
def test_testnet_executor_flag_helper_keeps_legacy_parsing(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    from hl_quant.apps.testnet_executor import config

    _set(monkeypatch, NAME, raw)
    for default in (False, True):
        assert config._env_flag(NAME, default) is _legacy_env_flag(raw, default)


def test_mainnet_micro_execution_ack_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant import cross_usdc_micro_execution as micro

    for raw in ("on", "yes", "true", "1", "TRUE ", "i_understand_real_money"):
        monkeypatch.setenv(micro.MAINNET_EXECUTION_ACK_ENV, raw)
        with pytest.raises(micro.MicroExecutionError, match="mainnet_execution_disabled"):
            micro.require_mainnet_execution_opt_in()
    monkeypatch.setenv(micro.MAINNET_EXECUTION_ACK_ENV, micro.MAINNET_EXECUTION_ACK_VALUE)
    micro.require_mainnet_execution_opt_in()


# --------------------------------------------------------------------------- numbers and strings


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 7.5),
        ("", 7.5),
        ("  ", 7.5),
        ("abc", 7.5),
        ("nan", 7.5),
        ("inf", 7.5),
        ("-inf", 7.5),
        ("3", 3.0),
        (" 2.25 ", 2.25),
        ("-4", -4.0),
        ("1e3", 1000.0),
    ],
)
def test_env_float(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_float(NAME, 7.5) == expected


def test_env_float_clamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NAME, "-4")
    assert env.env_float(NAME, 1.0, min=0.0) == 0.0
    monkeypatch.setenv(NAME, "99")
    assert env.env_float(NAME, 1.0, min=0.0, max=10.0) == 10.0
    monkeypatch.setenv(NAME, "junk")
    assert env.env_float(NAME, 50.0, min=0.0, max=10.0) == 50.0  # the default itself is not clamped


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 5), ("", 5), ("x", 5), ("2.5", 5), ("12", 12), (" -3 ", -3), ("+4", 4)],
)
def test_env_int(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_int(NAME, 5) == expected


def test_env_int_clamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NAME, "-3")
    assert env.env_int(NAME, 5, min=0) == 0
    monkeypatch.setenv(NAME, "300")
    assert env.env_int(NAME, 5, min=0, max=100) == 100


@pytest.mark.parametrize(("raw", "expected"), [(None, "dflt"), ("", "dflt"), ("  ", "dflt"), (" val ", "val")])
def test_env_str(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: str) -> None:
    _set(monkeypatch, NAME, raw)
    assert env.env_str(NAME, "dflt") == expected


# --------------------------------------------------------------------------- registry

_BOOL_ACCESSORS = {
    "HL_EXPOSE_ACCOUNT_ADDRESS": (env.expose_account_address, False),
    "HL_MARKET_DATA_BUS_ENABLED": (env.market_data_bus_enabled, False),
    "HL_ENABLE_SOFT_PERSISTENCE_ENTRY": (env.soft_persistence_entry_enabled, False),
    "HL_XSEC_USE_RL_ENSEMBLE": (env.xsec_use_rl_ensemble, True),
    "HL_XS_META_INCLUDE_PROMOTED_POOL": (env.xs_meta_include_promoted_pool, True),
    "HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP": (env.micro_alpha_adaptive_l2_clip, False),
    "HL_SPOT_PERP_ALLOW_BASELINE_CARRY": (env.spot_perp_allow_baseline_carry, False),
    "HL_MM_LIQUID_FALLBACK_ENABLED": (env.mm_liquid_fallback_enabled, False),
    "HL_MM_UNIFIED_UNIVERSE": (env.mm_unified_universe, False),
    "HL_ENABLE_TESTNET_EXECUTION": (env.testnet_execution_enabled, False),
}


@pytest.fixture
def clean_registry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in env.REGISTRY:
        monkeypatch.delenv(var.name, raising=False)


@pytest.mark.usefixtures("clean_registry_env")
def test_registry_accessor_defaults() -> None:
    for name, (accessor, default) in _BOOL_ACCESSORS.items():
        assert accessor() is default, name
    assert env.build_sha() == "dev"
    assert env.build_sha("") == ""
    assert env.data_root() is None
    assert env.data_dir() is None
    assert env.worker_plane() == ""
    assert env.mm_fast_scratch_sec() == 0.0
    assert env.mm_min_book_spread_bps() is None
    assert env.order_ledger_max_db_mb(123.0) == 123.0


@pytest.mark.usefixtures("clean_registry_env")
def test_registry_entries_match_accessor_defaults() -> None:
    by_name = {v.name: v for v in env.REGISTRY}
    assert len(by_name) == len(env.REGISTRY)
    for name, (_, default) in _BOOL_ACCESSORS.items():
        assert by_name[name].kind == "bool"
        assert by_name[name].default == ("true" if default else "false"), name
    assert by_name["HL_BUILD_SHA"].default == "dev"
    assert [v.name for v in env.REGISTRY if v.strict] == ["HL_ENABLE_TESTNET_EXECUTION"]
    assert all(v.doc.strip() for v in env.REGISTRY)


@pytest.mark.usefixtures("clean_registry_env")
def test_registry_accessors_parse_set_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_BUILD_SHA", "  abc123 ")
    monkeypatch.setenv("HL_DATA_ROOT", " /srv/paper ")
    monkeypatch.setenv("HL_DATA_DIR", " ")
    monkeypatch.setenv("HL_WORKER_PLANE", " Execution ")
    monkeypatch.setenv("HL_EXPOSE_ACCOUNT_ADDRESS", "On")
    monkeypatch.setenv("HL_XSEC_USE_RL_ENSEMBLE", "garbage")
    monkeypatch.setenv("HL_MM_FAST_SCRATCH_SEC", "-3")
    monkeypatch.setenv("HL_MM_MIN_BOOK_SPREAD_BPS", "-2")
    monkeypatch.setenv("HL_ORDER_LEDGER_MAX_MB", "bad")
    monkeypatch.setenv("HL_LEDGER_MAX_DB_MB", "64")
    assert env.build_sha() == "abc123"
    assert env.data_root() == "/srv/paper"
    assert env.data_dir() is None
    assert env.worker_plane() == "execution"
    assert env.expose_account_address() is True
    assert env.xsec_use_rl_ensemble() is True
    assert env.mm_fast_scratch_sec() == 0.0
    assert env.mm_min_book_spread_bps() == -2.0
    assert env.order_ledger_max_db_mb(123.0) == 64.0
    monkeypatch.setenv("HL_ORDER_LEDGER_MAX_MB", "0")
    assert env.order_ledger_max_db_mb(123.0) == 0.0


def test_registry_introspection_never_returns_values(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "s3cr3t-sentinel-0123456789abcdef"
    for var in env.REGISTRY:
        monkeypatch.setenv(var.name, secret)
    described = env.describe_registry()
    assert {d["name"] for d in described} == {v.name for v in env.REGISTRY}
    assert secret not in json.dumps(described)
    assert secret not in repr(env.REGISTRY)


# Scheduler toggles that gate execution or a risk stop/exit/pause keep the legacy strict parsing.
_STRICT_SCHEDULER_FLAGS = (
    "HL_ENABLE_TESTNET_EXECUTION",
    "HL_MM_TESTNET_LIVE",
    "HL_TESTNET_TWO_LEG_SEQUENTIAL",
    "HL_TELEGRAM_ENABLED",
    "HL_HIP3_UNDERWATER_ROE_EXIT",
    "HL_MM_PAUSE_US_OPEN_EQUITIES",
    "HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP",
)


def test_scheduler_strict_flags_never_use_the_lenient_parser() -> None:
    import ast
    from pathlib import Path

    import hl_quant.scheduling as pkg

    found: dict[str, list[bool]] = {name: [] for name in _STRICT_SCHEDULER_FLAGS}
    for path in Path(pkg.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)):
                continue
            name = node.args[0].value
            if name not in found:
                continue
            callee = ast.unparse(node.func)
            strict_kw = any(k.arg == "strict" and getattr(k.value, "value", None) is True for k in node.keywords)
            found[name].append(callee == "env_bool_strict" or (callee in {"env_toggle", "_env_toggle"} and strict_kw))
    assert found.pop("HL_ENABLE_TESTNET_EXECUTION") == []  # only via testnet_execution_enabled()
    for name, sites in found.items():
        assert sites and all(sites), name
