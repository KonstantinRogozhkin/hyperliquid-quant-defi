"""The hourly production-drift check: which commit production must run, and when lagging is an error."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("check_prod_drift", ROOT / "scripts" / "ops" / "check_prod_drift.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_release_paths_are_read_from_the_release_workflow() -> None:
    mod = _load()
    paths = mod.release_paths((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    assert {"src/**", "scripts/**", "config/**", "frontend/**", "docker-compose.dokploy.yml"} <= set(paths)
    assert "docs/**" not in paths  # docs-only merges are not deployed and must not count as drift


def test_production_on_the_expected_commit_is_ok() -> None:
    v = _load().judge(prod_sha="abc123", expected_sha="abc123", expected_ts=0, now_ts=10_000_000, grace_min=45)
    assert v.ok


def test_a_fresh_merge_is_given_time_to_deploy() -> None:
    v = _load().judge(prod_sha="old", expected_sha="new", expected_ts=1_000, now_ts=1_000 + 30 * 60, grace_min=45)
    assert v.ok and "may still be running" in v.message


def test_lagging_past_the_grace_period_fails() -> None:
    v = _load().judge(prod_sha="old0000", expected_sha="new1111", expected_ts=1_000, now_ts=1_000 + 50 * 60, grace_min=45)
    assert not v.ok
    assert "old0000" in v.message and "new1111" in v.message


def test_unknown_production_build_fails_after_grace() -> None:
    v = _load().judge(prod_sha=None, expected_sha="new1111", expected_ts=0, now_ts=3600, grace_min=45)
    assert not v.ok and "unknown" in v.message
