"""Regression: the test suite never loads a developer's local ``.env`` into ``os.environ``.

CLI entrypoints in ``scripts/`` call ``_load_dotenv(ROOT / ".env")`` from ``main()``. Tests drive them
through ``typer.testing.CliRunner`` in-process, so before ``HL_DISABLE_DOTENV`` every value of the
real ``.env`` (``HL_TESTNET_PRIVATE_KEY`` included) stayed in the pytest worker environment for the
rest of the run, where env snapshots (e.g. autopilot golden scenarios) could capture it.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

from hl_quant import paper_tracker as pt
from hl_quant import telegram_ai_explainer as tae
from hl_quant.common import dotenv as hl_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Obviously fake, low-entropy placeholders: never real key material.
_FAKE_PRIVATE_KEY = "0x" + "ab" * 32
_FAKE_ACCOUNT = "0x" + "cd" * 20
_CANARY_KEYS = ("HL_TESTNET_PRIVATE_KEY", "HL_TESTNET_ACCOUNT_ADDRESS", "HL_DOTENV_CANARY")


def _write_fake_dotenv(root: Path) -> Path:
    path = root / ".env"
    path.write_text(
        "\n".join(
            [
                "# fake developer .env",
                f"HL_TESTNET_PRIVATE_KEY={_FAKE_PRIVATE_KEY}",
                f'export HL_TESTNET_ACCOUNT_ADDRESS="{_FAKE_ACCOUNT}"',
                "HL_DOTENV_CANARY=leaked  # inline comment",
                "TELEGRAM_BOT_TOKEN=fake-token",
                "TELEGRAM_CHAT_ID=-100",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _load_script(rel_path: str, mod_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def clean_canaries() -> Iterator[None]:
    """Start without the canary keys and drop anything a (deliberately enabled) load put there."""
    saved = {k: os.environ.pop(k) for k in _CANARY_KEYS if k in os.environ}
    try:
        yield
    finally:
        for k in _CANARY_KEYS:
            os.environ.pop(k, None)
        os.environ.update(saved)


@pytest.fixture
def tear_sheet_cli(tmp_path: Path) -> tuple[ModuleType, list[str]]:
    mod = _load_script("analytics/build_hl_tear_sheet.py", "build_hl_tear_sheet_dotenv_iso")
    args = ["--data-root", str(tmp_path / "data"), "--report-path", str(tmp_path / "report.md")]
    return mod, args


def test_pytest_session_forces_dotenv_off() -> None:
    assert os.environ.get(hl_dotenv.DOTENV_DISABLE_ENV) == "1"
    assert hl_dotenv.dotenv_disabled() is True


def test_cli_does_not_leak_fake_dotenv_into_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_canaries: None,
    tear_sheet_cli: tuple[ModuleType, list[str]],
) -> None:
    mod, args = tear_sheet_cli
    _write_fake_dotenv(tmp_path)
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    result = CliRunner().invoke(mod.app, args)

    assert result.exit_code == 0, result.output
    for key in _CANARY_KEYS:
        assert key not in os.environ
    assert _FAKE_PRIVATE_KEY not in os.environ.values()


def test_cli_would_load_fake_dotenv_without_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_canaries: None,
    tear_sheet_cli: tuple[ModuleType, list[str]],
) -> None:
    """Control: the same CLI call does read ``ROOT/.env`` once the guard is off, so the test above is not vacuous."""
    mod, args = tear_sheet_cli
    _write_fake_dotenv(tmp_path)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.delenv(hl_dotenv.DOTENV_DISABLE_ENV)

    result = CliRunner().invoke(mod.app, args)

    assert result.exit_code == 0, result.output
    assert os.environ.get("HL_TESTNET_PRIVATE_KEY") == _FAKE_PRIVATE_KEY
    assert os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS") == _FAKE_ACCOUNT
    assert os.environ.get("HL_DOTENV_CANARY") == "leaked"


def test_cli_never_opens_repo_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tear_sheet_cli: tuple[ModuleType, list[str]],
) -> None:
    mod, args = tear_sheet_cli
    assert mod.ROOT == REPO_ROOT
    touched: list[Path] = []
    real_is_file = Path.is_file
    real_read_text = Path.read_text

    def _spy_is_file(self: Path) -> bool:
        if self.name == ".env":
            touched.append(self)
        return real_is_file(self)

    def _spy_read_text(self: Path, *a: object, **kw: object) -> str:
        if self.name == ".env":
            touched.append(self)
        return real_read_text(self, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "is_file", _spy_is_file)
    monkeypatch.setattr(Path, "read_text", _spy_read_text)

    result = CliRunner().invoke(mod.app, args)

    assert result.exit_code == 0, result.output
    assert touched == []


def test_telegram_env_file_fallbacks_skip_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _write_fake_dotenv(tmp_path)
    for key in ("TELEGRAM_SIGNAL_BOT_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_SIGNAL_CHAT_ID", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    assert pt.load_telegram_credentials((env_path,)) == ("", "", None)
    env_map = tae._read_env_map((env_path,))
    assert "HL_DOTENV_CANARY" not in env_map
    assert env_map.get("HL_TESTNET_PRIVATE_KEY") != _FAKE_PRIVATE_KEY


def test_no_script_carries_its_own_dotenv_loader() -> None:
    """Every CLI must use ``hl_quant.common.dotenv`` so the test-session guard covers all of them."""
    offenders: list[str] = []
    importers: list[str] = []
    for path in sorted(SCRIPTS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = str(path.relative_to(REPO_ROOT))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and "dotenv" in node.name.lower():
                offenders.append(f"{rel}:{node.lineno} def {node.name}")
            if isinstance(node, ast.ImportFrom) and node.module == "hl_quant.common.dotenv":
                importers.append(rel)
            if isinstance(node, ast.ImportFrom) and node.module == "dotenv":
                offenders.append(f"{rel}:{node.lineno} from dotenv import ...")
    assert offenders == []
    assert len(importers) >= 15


def test_load_dotenv_contract_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Production semantics of the shared loader (kept identical to the per-script copies it replaced)."""
    keys = ("DE_PLAIN", "DE_EXPORT", "DE_DQ", "DE_SQ", "DE_COMMENT", "DE_QUOTED_HASH", "DE_DUP", "DE_KEEP", "DE_EMPTY")
    for key in keys:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setenv("DE_KEEP", "from-shell")
    monkeypatch.setenv("DE_EMPTY", "")
    monkeypatch.delenv(hl_dotenv.DOTENV_DISABLE_ENV)
    path = tmp_path / ".env"
    path.write_text(
        "\n".join(
            [
                "# comment",
                "",
                "not a pair",
                "DE_PLAIN = plain ",
                "export DE_EXPORT=exported",
                'DE_DQ="double quoted"',
                "DE_SQ='single quoted'",
                "DE_COMMENT=value  # trailing comment",
                'DE_QUOTED_HASH="a # b"',
                "DE_DUP=",
                "DE_DUP=second",
                "DE_DUP=third",
                "DE_KEEP=from-file",
                "DE_EMPTY=filled",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    hl_dotenv.load_dotenv(path)

    assert os.environ["DE_PLAIN"] == "plain"
    assert os.environ["DE_EXPORT"] == "exported"
    assert os.environ["DE_DQ"] == "double quoted"
    assert os.environ["DE_SQ"] == "single quoted"
    assert os.environ["DE_COMMENT"] == "value"
    assert os.environ["DE_QUOTED_HASH"] == "a # b"
    assert os.environ["DE_DUP"] == "second"
    assert os.environ["DE_KEEP"] == "from-shell"
    assert os.environ["DE_EMPTY"] == "filled"
    hl_dotenv.load_dotenv(tmp_path / "missing.env")


def test_read_dotenv_does_not_open_file_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_fake_dotenv(tmp_path)

    def _boom(self: Path, *a: object, **kw: object) -> str:
        raise AssertionError(f"{self} must not be read under HL_DISABLE_DOTENV")

    monkeypatch.setattr(Path, "read_text", _boom)
    assert hl_dotenv.read_dotenv(path) == {}
