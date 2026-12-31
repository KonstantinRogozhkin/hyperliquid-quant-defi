"""The economic revision must see every file that can move the P&L of a trial arm.

It is a hand-written list, so code that moves out of a listed package leaves it silently: a change of the Yield Stack's
rates or of the yield on locked margin was never logged. Here every module a listed file imports must be listed too,
or be named below as code that moves no money.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

import hl_quant
from hl_quant.autopilot import trial_inputs

PACKAGE = Path(hl_quant.__file__).resolve().parent

MOVES_NO_MONEY: dict[str, tuple[str, ...]] = {
    "files, logs, environment and process plumbing": (
        "common/__init__.py",
        "common/build_info.py",
        "common/cron.py",
        "common/degradation.py",
        "common/dotenv.py",
        "common/env.py",
        "common/forward_provenance.py",
        "common/frames.py",
        "common/http.py",
        "common/io.py",
        "common/job_schedule.py",
        "common/jsonl_log.py",
        "common/kernel_jail.py",
        "common/parquet.py",
        "common/portfolio_store.py",
        "common/redaction.py",
        "common/run_triggers.py",
        "common/sealed_files.py",
        "common/state_format.py",
        "common/state_io.py",
        "common/strategy_guard.py",
        "hyperliquid.py",
        "log_safety.py",
        "scheduling/argv.py",
    ),
    "ledgers: they store the numbers a book computed": (
        "order_ledger.py",
        "storage/fund_ledger.py",
        "storage/ledger_baseline.py",
        "storage/ledger_sqlite.py",
        "storage/order_ledger.py",
        "storage/paper_ledger.py",
        "storage/tick_commit.py",
    ),
    "reports, telemetry and messages": (
        "diagnostics/telemetry/recording.py",
        "hl_diagnostics_doctor.py",
        "hl_portfolio_compare.py",
        "hl_portfolio_dashboard.py",
        "hl_telemetry_diagnostics.py",
        "storage/leverage_history.py",
        "telegram_ai_explainer.py",
    ),
    "the Testnet account, which no portfolio holds": (
        "hl_post_trade_attribution.py",
        "hl_testnet_risk.py",
        "mm_testnet_ledger.py",
    ),
    "recorder of raw market data and a re-export of hl_quant.domain": ("hl_microstructure.py", "instrument_registry.py"),
}


def _module_file(module: str) -> str | None:
    path = PACKAGE.joinpath(*module.split(".")[1:])
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if module.startswith("hl_quant.") and candidate.is_file():
            return str(candidate.relative_to(PACKAGE))
    return None


def _imports_outside_the_revision() -> dict[str, set[str]]:
    listed = trial_inputs.economic_files()
    outside: dict[str, set[str]] = defaultdict(set)
    for name, path in listed.items():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            for file in filter(None, map(_module_file, modules)):
                if file not in listed:
                    outside[file].add(name)
    return outside


def test_a_module_the_books_import_is_in_the_revision_or_moves_no_money() -> None:
    exempt = {file for files in MOVES_NO_MONEY.values() for file in files}
    outside = _imports_outside_the_revision()
    missing = {file: sorted(users)[:3] for file, users in sorted(outside.items()) if file not in exempt}
    assert not missing, f"add to trial_inputs._ECONOMIC_FILES, or to MOVES_NO_MONEY with a reason: {missing}"
    assert not exempt - outside.keys(), f"no longer imported by the books, drop from MOVES_NO_MONEY: {sorted(exempt - outside.keys())}"


@pytest.mark.parametrize("pattern", trial_inputs._ECONOMIC_FILES)
def test_every_pattern_still_finds_a_file(pattern: str) -> None:
    assert list(PACKAGE.glob(pattern))


def test_the_revision_follows_a_listed_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code = tmp_path / "hl_capital_efficiency.py"
    code.write_text("HARD_MAX = 0.15\n", encoding="utf-8")
    monkeypatch.setattr(trial_inputs, "economic_files", lambda: {"hl_capital_efficiency.py": code})
    revision = trial_inputs.economic_revision.__wrapped__
    before = revision()
    assert revision() == before
    code.write_text("HARD_MAX = 0.20\n", encoding="utf-8")
    assert revision() != before
