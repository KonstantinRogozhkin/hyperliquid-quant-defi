"""``hl_quant.live_desk`` stays a thin facade over ``api/siwe_auth.py`` and the live account service."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from hl_quant import live_desk as ld
from hl_quant.api import live_account_service, live_arb_service, live_service_base, siwe_auth
import hl_quant.api.app as api_app


def test_facade_re_exports_the_same_objects() -> None:
    for name in siwe_auth.__all__:
        assert getattr(ld, name) is getattr(siwe_auth, name), name
    assert ld.LiveDeskService is live_account_service.LiveDeskService
    assert issubclass(ld.LiveDeskService, live_arb_service.LiveArbService)
    assert ld.live_cache_ttl_s is live_service_base.live_cache_ttl_s
    assert ld.VENUE_LABELS is live_service_base.VENUE_LABELS
    # The app and the routers use the very same classes (isinstance / monkeypatch parity).
    assert api_app.SiweAuthManager is ld.SiweAuthManager
    assert api_app.LiveDeskService is ld.LiveDeskService
    assert api_app.SessionClaims is ld.SessionClaims
    for name in ld.__all__:
        assert hasattr(ld, name), name


def test_facade_holds_no_logic() -> None:
    tree = ast.parse(Path(ld.__file__).read_text(encoding="utf-8"))
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert defs == []


def test_live_cache_ttl_patch_point_on_the_facade_still_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_LIVE_CACHE_TTL_S", "9")
    assert live_service_base.cache_ttl_s() == 9.0
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 2.5)
    assert live_service_base.cache_ttl_s() == 2.5


def test_siwe_and_live_modules_keep_the_historical_logger_name() -> None:
    assert siwe_auth.logger.name == "hl_quant.live_desk"
    assert live_service_base.logger.name == "hl_quant.live_desk"
    assert ld.logger is live_service_base.logger
