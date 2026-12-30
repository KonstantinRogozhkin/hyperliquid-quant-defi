"""A background rebuild of one test must not run with the patches of the next one.

``AnalyticsCache`` builds a second time when its version changed during the build, and the version includes the patched
builder. A rebuild that outlived its test therefore called the builder of the next test with a foreign data root. The
two tests below are such neighbours; ``_api_threads_end_with_their_test`` in ``conftest.py`` separates them.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api import app


def test_a_rebuild_is_still_running_when_its_test_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []
    release = threading.Event()

    def build(data_root: Path) -> dict[str, Any]:
        calls.append(data_root)
        if len(calls) == 2:
            assert release.wait(20.0)
        return {"generation": len(calls)}

    monkeypatch.setattr(app, "build_desk_analytics_payload", build)
    client = TestClient(app.create_app(data_root=tmp_path, warmup=True))  # server mode; no lifespan without ``with``
    assert client.get("/api/v1/analytics").json() == {"generation": 1}
    (tmp_path / "deploy_epoch.json").write_text("{}", encoding="utf-8")
    assert client.get("/api/v1/analytics").json() == {"generation": 1}
    assert any(t.name == "hl-api-an-swr" for t in threading.enumerate())
    threading.Timer(0.5, release.set).start()


def test_the_next_test_gets_only_its_own_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []
    monkeypatch.setattr(app, "build_desk_analytics_payload", lambda root: calls.append(root) or {})
    threading.Event().wait(1.0)
    assert calls == []
