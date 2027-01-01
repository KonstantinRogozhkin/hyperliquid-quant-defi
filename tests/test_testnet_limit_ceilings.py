"""Testnet risk limits read from the environment stay within ceilings in code.

Every case goes the production way: the worker's environment -> the scheduler's argv -> the real CLI -> the
``RiskLimits`` the executor works with (or the limit the probe and the market maker measure against).
"""

from __future__ import annotations

from collections.abc import Callable
import importlib.util
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner
import yaml

from hl_quant import hl_testnet_executor as ex
from hl_quant import mm_testnet_ledger as mtl
from hl_quant import scheduler as sched
from hl_quant.apps.testnet_executor import plan as plan_mod
from hl_quant.execution import mm_testnet_halted
from hl_quant.scheduling.common import _extract_meaningful_stderr
from tests.invariants import script_apps_golden as sag

ROOT = Path(__file__).resolve().parents[1]
EXECUTOR = "run_hl_testnet_executor"
PROBE = "run_hl_testnet_risk_probe"
MM = "run_hl_mm_testnet"
_VAR = re.compile(r"^\$\{(HL_[A-Z0-9_]+):-(.*)\}$")


class _Stop(Exception):
    """Ends the command once the limit under test is known, before any network call."""


def _cli(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"limits_{name}", ROOT / "scripts" / "analytics" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def compose_worker_defaults() -> dict[str, str]:
    """``HL_*`` of the production worker when nothing is set in Dokploy (``${NAME:-default}``)."""
    env = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))["services"]["worker"]["environment"]
    out = {}
    for name, value in env.items():
        match = _VAR.match(str(value))
        if match:
            assert match.group(1) == name
            out[name] = match.group(2)
    return out


@pytest.fixture
def worker_env(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """The production worker's environment, plus the values a case changes."""
    for key in [k for k in os.environ if k.startswith("HL_") and k != "HL_DISABLE_DOTENV"]:
        monkeypatch.delenv(key)

    def _set(**changed: str) -> None:
        for key, value in {**compose_worker_defaults(), **changed}.items():
            monkeypatch.setenv(key, value)

    return _set


def _argv(job: str, tmp_path: Path) -> list[str]:
    cmd = {j.name: j for j in sched.build_job_specs()}[job].build_command(ROOT, tmp_path, False)
    script = next(i for i, part in enumerate(cmd) if part.endswith(".py"))
    return cmd[script + 1 :]


def _executor_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, job: str) -> ex.RiskLimits | None:
    """``RiskLimits`` of the job's cycle, or ``None`` when the cycle refuses to start."""
    seen: list[ex.RiskLimits] = []
    real = ex.RiskLimits

    def _record(**kwargs: Any) -> ex.RiskLimits:
        seen.append(real(**kwargs))
        raise _Stop

    monkeypatch.setattr(plan_mod.ex, "RiskLimits", _record)
    try:
        res = CliRunner().invoke(_cli(EXECUTOR).app, _argv(job, tmp_path))
    finally:
        monkeypatch.setattr(plan_mod.ex, "RiskLimits", real)
    if isinstance(res.exception, _Stop):
        return seen[0]
    assert res.exit_code == 2, res.output  # a usage error: the job fails and the operator is told
    return None


def _probe_floor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> float:
    """The capital-loss limit the read-only probe reports headroom against."""
    cli = _cli(PROBE)
    seen: list[float] = []

    class _Client:
        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _fields(*_a: Any, max_capital_loss_pct: float, **_k: Any) -> dict[str, float]:
        seen.append(max_capital_loss_pct)
        raise _Stop

    now = 1_800_000_000_000
    account = ex.AccountSnapshot(equity_usd=700.0, free_margin_usd=700.0, positions_sz={}, open_orders=[], observed_at_ms=now)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "11" * 20)
    monkeypatch.setattr(cli, "refresh_circuit_breaker", lambda *_a, **_k: None)
    monkeypatch.setattr(cli.httpx, "Client", lambda *_a, **_k: _Client())
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: account)
    monkeypatch.setattr(ex, "fetch_testnet_meta", lambda *_a, **_k: {})
    monkeypatch.setattr(cli.risk, "fetch_testnet_asset_ctxs", lambda *_a, **_k: {})
    monkeypatch.setattr(cli.risk, "fetch_book_sides", lambda *_a, **_k: {})
    monkeypatch.setattr(cli.pta, "fetch_all_user_ledger_updates", lambda *_a, **_k: [])
    monkeypatch.setattr(cli.pta, "net_external_usdc_flow_usd", lambda *_a, **_k: 1_000.0)
    monkeypatch.setattr(cli.risk, "capital_floor_fields", _fields)
    res = CliRunner().invoke(cli.app, _argv("testnet_risk_probe", tmp_path))
    assert isinstance(res.exception, _Stop), res.output
    return seen[0]


def _mm_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, halted: bool) -> dict[str, Any]:
    """The live market maker's job on an account with leftovers of a cut-off session.

    ``closed``: the leftovers were closed; ``quoted``: a session started; ``stop``: the drawdown stop in use.
    """
    cli = _cli(MM)
    seen: dict[str, Any] = {"closed": False, "quoted": False, "stop": None}

    def _close(_address: str, _make_adapter: Any, _log: Path) -> bool:
        seen["closed"] = True
        return True

    def _ledger(_out: Path, *, address: str, now_ms: int, max_drawdown_pct: float) -> dict[str, Any]:
        seen["stop"] = max_drawdown_pct
        return {}

    async def _session(_coins: list[str], **_k: Any) -> dict[str, Any]:
        seen["quoted"] = True
        return {"summaries": {}, "fills_df": pd.DataFrame(), "quotes_df": pd.DataFrame()}

    account = SimpleNamespace(address="0x" + "22" * 20, key_env="HL_X", vault_address=None)
    monkeypatch.setattr(mtl, "resolve_mm_testnet_account", lambda: (account, ""))
    monkeypatch.setattr(mtl, "is_halted", lambda _out: (halted, "test"))
    monkeypatch.setattr(mtl, "update_mm_testnet_ledger", _ledger)
    monkeypatch.setattr(mm_testnet_halted, "close_leftovers", _close)
    monkeypatch.setattr(cli.mm, "run_multi_coin_mm_ws_session", _session)
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_k: object())
    res = CliRunner().invoke(cli.app, _argv("mm_testnet_live", tmp_path))
    assert res.exit_code in (0, 2), res.output
    return {**seen, "exit": res.exit_code, "last_error": _extract_meaningful_stderr(res.stderr), "log": res.stderr}


# ----------------------------------------------------------------- today's production values


def test_compose_values_reach_every_consumer_unchanged(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_env()
    for job in ("testnet_executor", "testnet_orphan_watchdog"):
        limits = _executor_limits(monkeypatch, tmp_path, job)
        assert limits is not None
        assert (limits.max_child_usd, limits.max_capital_loss_pct, limits.max_alt_coin_weight) == (250.0, 10.0, 0.08)
    assert _probe_floor(monkeypatch, tmp_path) == 10.0
    assert _mm_run(monkeypatch, tmp_path, halted=False)["stop"] == 5.0


def test_a_value_within_the_ceiling_is_used_as_written(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_env(HL_TESTNET_MAX_CHILD_USD="1000", HL_TESTNET_MAX_CAPITAL_LOSS_PCT="18.5", HL_MM_TESTNET_MAX_DD_PCT="0.5")
    limits = _executor_limits(monkeypatch, tmp_path, "testnet_executor")
    assert limits is not None and (limits.max_child_usd, limits.max_capital_loss_pct) == (1_000.0, 18.5)
    assert _probe_floor(monkeypatch, tmp_path) == 18.5
    assert _mm_run(monkeypatch, tmp_path, halted=False)["stop"] == 0.5


# ----------------------------------------------------------------- above the ceiling


@pytest.mark.parametrize("value", ["1000", "20.01", "0", "-10"])
def test_the_capital_floor_cannot_be_raised_above_its_ceiling_or_switched_off(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    worker_env(HL_TESTNET_MAX_CAPITAL_LOSS_PCT=value)
    for job in ("testnet_executor", "testnet_orphan_watchdog"):
        limits = _executor_limits(monkeypatch, tmp_path, job)
        assert limits is not None and limits.max_capital_loss_pct == 20.0
        account = ex.AccountSnapshot(
            equity_usd=700.0, free_margin_usd=700.0, positions_sz={}, open_orders=[], observed_at_ms=1
        )
        assert ex.check_kill_switch(account, {}, {}, limits, high_water_mark_usd=700.0, now_ms=1, capital_base_usd=1_000.0) == [
            "capital_floor:30.00%>=20.00%"
        ]
    assert _probe_floor(monkeypatch, tmp_path) == 20.0


def test_the_child_order_size_stops_at_its_ceiling(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_env(HL_TESTNET_MAX_CHILD_USD="25000")
    for job in ("testnet_executor", "testnet_orphan_watchdog"):
        limits = _executor_limits(monkeypatch, tmp_path, job)
        assert limits is not None and limits.max_child_usd == 1_000.0


def test_the_market_maker_stop_stays_within_its_ceiling(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for value, used in {"500": 20.0, "0": 0.0, "-5": 0.0}.items():
        worker_env(HL_MM_TESTNET_MAX_DD_PCT=value)
        run = _mm_run(monkeypatch, tmp_path, halted=False)
        assert (run["stop"], run["quoted"], run["exit"]) == (used, True, 0), value


@pytest.mark.parametrize("name", ["HL_MM_TESTNET_MAX_DD_PCT", "HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS"])
@pytest.mark.parametrize("value", ["5%", "nan", "inf"])
def test_an_unreadable_market_maker_setting_stops_the_quotes_and_never_the_cleanup(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    worker_env(**{name: value})
    halted = _mm_run(monkeypatch, tmp_path, halted=True)
    assert (halted["closed"], halted["quoted"], halted["stop"], halted["exit"]) == (True, False, 5.0, 0)
    # Not halted: it would have quoted. Leftovers are closed here too, then the job fails and the operator is told.
    refused = _mm_run(monkeypatch, tmp_path, halted=False)
    assert (refused["closed"], refused["quoted"], refused["stop"], refused["exit"]) == (True, False, 5.0, 2)
    assert "cannot be read" in refused["last_error"] and "HL_MM" not in refused["last_error"]
    assert name in refused["log"]


# ----------------------------------------------------------------- unreadable values


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HL_TESTNET_MAX_CHILD_USD", "250 USD"),
        ("HL_TESTNET_MAX_CHILD_USD", "nan"),
        ("HL_TESTNET_MAX_CHILD_USD", "0"),
        ("HL_TESTNET_MAX_CHILD_USD", "-250"),
        ("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "10%"),
        ("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "nan"),
        ("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "inf"),
    ],
)
def test_an_unreadable_limit_stops_new_entries_but_not_the_reduce_only_jobs(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    worker_env(**{name: value})
    assert _executor_limits(monkeypatch, tmp_path, "testnet_executor") is None
    watchdog = _executor_limits(monkeypatch, tmp_path, "testnet_orphan_watchdog")
    assert watchdog is not None and (watchdog.max_child_usd, watchdog.max_capital_loss_pct) == (250.0, 10.0)
    assert _probe_floor(monkeypatch, tmp_path) == 10.0


def test_the_refusal_names_the_setting_and_never_its_value(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_env(HL_TESTNET_MAX_CHILD_USD="pasted-by-mistake")
    res = CliRunner().invoke(_cli(EXECUTOR).app, _argv("testnet_executor", tmp_path))
    plain = " ".join(re.sub(r"\x1b\[[0-9;]*m|[─-╿]", " ", res.output).split())
    assert res.exit_code == 2 and "HL_TESTNET_MAX_CHILD_USD" in plain and "pasted-by-mistake" not in plain
    # The worker keeps one line of it as the job's ``last_error``, which the API shows: the name stays in the log.
    assert "HL_TESTNET" not in _extract_meaningful_stderr(res.stderr)
    assert "cannot be read" in _extract_meaningful_stderr(res.stderr)


# ----------------------------------------------------------------- entry filters

ENTRY_FILTERS = (
    "HL_TESTNET_MAX_ENTRY_SPREAD_BPS",
    "HL_TESTNET_MIN_TOP5_DEPTH_USD",
    "HL_TESTNET_MAX_ORACLE_DEV_PCT",
    "HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT",
    "HL_TESTNET_MAX_ALT_WEIGHT",
    "HL_TESTNET_MAX_ABS_FUNDING_APR_PCT",
    "HL_TESTNET_MAX_ABS_PREMIUM_BPS",
    "HL_TESTNET_MIN_ENTRY_DAY_VOL_USD",
    "HL_TESTNET_MIN_ENTRY_OI_USD",
    "HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT",
    "HL_TESTNET_MAX_ACTIVE_COINS",
)
NOT_FILTERS = (
    "HL_TESTNET_MAX_CHILD_USD",
    "HL_TESTNET_MAX_CAPITAL_LOSS_PCT",
    "HL_TESTNET_MAX_EXIT_COLLAR_PCT",
    "HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY",
    "HL_TESTNET_COIN_SL_COOLDOWN_HOURS",
    "HL_TESTNET_IOC_SLIPPAGE_BPS",
    "HL_TESTNET_MAX_IOC_SLIPPAGE_BPS",
    "HL_TESTNET_SECOND_LEG_TIMEOUT_S",
    "HL_TESTNET_MIN_PERPS_EQUITY_USD",
    "HL_TESTNET_SPOT_USDC_BUFFER_USD",
    "HL_TESTNET_MAX_RESIDUAL_DELTA_PCT_NAV",
)


def test_every_number_the_executor_reads_is_in_one_of_the_lists() -> None:
    sources = ("src/hl_quant/apps/testnet_executor/plan.py", "src/hl_quant/scheduling/jobs/testnet.py")
    names = {n for f in sources for n in re.findall(r'"(HL_TESTNET_[A-Z0-9_]+)"', (ROOT / f).read_text(encoding="utf-8"))}
    not_numbers = {
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_ALLOW_COINS",
        "HL_TESTNET_AUTO_TRANSFER_SPOT_USDC",
        "HL_TESTNET_BLOCKED_COINS",
        "HL_TESTNET_PRIVATE_KEY",
        "HL_TESTNET_SIGNAL_SOURCE",
        "HL_TESTNET_TWO_LEG_SEQUENTIAL",
    }
    assert names - not_numbers == {*ENTRY_FILTERS, *NOT_FILTERS}


def _live_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, job: str) -> tuple[int, list[Any]]:
    """The job's real argv against a fake Testnet whose account lost 30% of its deposits: ``(exit code, orders)``."""
    for key, value in {"HL_TESTNET_ACCOUNT_ADDRESS": sag._FAKE_ADDRESS, "HL_TESTNET_PRIVATE_KEY": sag._FAKE_KEY}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(time, "time", lambda: sag._EXEC_NOW / 1000.0)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    account = sag._acct(positions_sz={"ETH": 0.4, "SOL": -2.0}, position_notional_usd={"ETH": 1_000.0, "SOL": -300.0})
    sag._exec_market(monkeypatch, accounts=[account], calls=[], net_flow_usd=10_000.0 / 0.7)
    sag.offline_http(monkeypatch)
    sag._FakeLiveAdapter.log = []
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", sag._FakeLiveAdapter)
    res = CliRunner().invoke(_cli(EXECUTOR).app, _argv(job, tmp_path))
    return res.exit_code, [call[1:] for call in sag._FakeLiveAdapter.log if call[0] == "place_alo_order"]


@pytest.mark.parametrize("value", ["500 USD", "nan", "inf"])
def test_the_watchdog_reduces_risk_whatever_the_settings_hold(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    worker_env()
    code, clean = _live_run(monkeypatch, tmp_path / "clean", "testnet_orphan_watchdog")
    assert code == 0 and {(coin, side, reduce_only) for coin, side, _sz, _px, reduce_only in clean} == {
        ("ETH", "sell", True),
        ("SOL", "buy", True),
    }
    for name in (*ENTRY_FILTERS, *NOT_FILTERS):
        worker_env(**{name: value})
        assert _live_run(monkeypatch, tmp_path / name, "testnet_orphan_watchdog") == (0, clean), name
        monkeypatch.delenv(name)


@pytest.mark.parametrize("name", ENTRY_FILTERS)
def test_the_executor_opens_nothing_with_an_unreadable_entry_filter(
    worker_env: Callable[..., None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    for value in ("500 USD", "nan", "inf"):
        worker_env(**{name: value})
        assert _live_run(monkeypatch, tmp_path / value, "testnet_executor") == (2, []), value
