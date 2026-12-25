"""Regression tests for infra, Compose, Nginx, CI/CD workflow, and ops script audit fixes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import tarfile
import time
from datetime import datetime, timezone

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_ops_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_compose_env_forwarding_and_least_privilege() -> None:
    dok = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    loc = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    backend_vars = ("HL_REVOKED_API_TOKEN_JTIS", "HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN")
    crowdcent_vars = ("HL_ENABLE_CROWDCENT_DAILY", "CROWDCENT_API_KEY", "HL_CROWDCENT_SLOT")

    for doc in (dok, loc):
        be_env = doc["services"]["backend"]["environment"]
        for var in backend_vars:
            assert be_env.get(var) == f"${{{var}:-}}", var

    dok_worker_env = dok["services"]["worker"]["environment"]
    assert dok_worker_env["HL_ENABLE_CROWDCENT_DAILY"] == "${HL_ENABLE_CROWDCENT_DAILY:-false}"
    assert dok_worker_env["CROWDCENT_API_KEY"] == "${CROWDCENT_API_KEY:-}"
    assert dok_worker_env["HL_CROWDCENT_SLOT"] == "${HL_CROWDCENT_SLOT:-1}"

    # CrowdCent key/flags must never be forwarded into backend, frontend, or market-data.
    for svc_name in ("backend", "frontend", "market-data"):
        svc_env = dok["services"][svc_name].get("environment") or {}
        for var in crowdcent_vars:
            assert var not in svc_env, (svc_name, var)

    for var in (*backend_vars, *crowdcent_vars):
        assert f"{var}=" in env_example, var


def test_compose_daemon_healthchecks_match_output_files(tmp_path: Path) -> None:
    dok = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    loc = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))

    checks = [
        (dok["services"]["market-data"], "/app/data/paper/hl_live_marks/snapshot.json", "ts_ms"),
        (loc["services"]["market-data"], "/app/data/paper/hl_market_data_bus/snapshot.json", "ts_ms"),
        (loc["services"]["low-latency-runner"], "/app/data/paper/hl_low_latency_runner/state.json", "observed_at_ms"),
    ]
    for svc, expected_path, ts_key in checks:
        hc = svc.get("healthcheck")
        assert isinstance(hc, dict), f"missing healthcheck on {svc}"
        cmd = hc["test"]
        assert cmd[:3] == ["CMD", "python", "-c"]
        assert expected_path in cmd[3]
        assert ts_key in cmd[3]

        # Sanity-check the embedded healthcheck expression logic against fresh and stale JSON.
        sample = tmp_path / "sample.json"
        script = cmd[3].replace(expected_path, str(sample))
        now_ms = int(time.time() * 1000)

        sample.write_text(json.dumps({ts_key: now_ms}), encoding="utf-8")
        ns_fresh: dict[str, object] = {}
        with pytest.raises(SystemExit) as fresh_exc:
            exec(compile(script, "<hc>", "exec"), ns_fresh)  # noqa: S102
        assert fresh_exc.value.code == 0

        sample.write_text(json.dumps({ts_key: now_ms - 120_000}), encoding="utf-8")
        ns_stale: dict[str, object] = {}
        with pytest.raises(SystemExit) as stale_exc:
            exec(compile(script, "<hc>", "exec"), ns_stale)  # noqa: S102
        assert stale_exc.value.code == 1


def test_dockerignore_uses_recursive_anchored_secret_and_cache_patterns() -> None:
    lines = [
        ln.strip()
        for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    for required in ("**/__pycache__", "**/*.pyc", "**/.DS_Store", "**/.env", "**/.env.*", "!.env.example"):
        assert required in lines, required
    for unanchored in ("__pycache__/", "*.pyc", ".DS_Store", ".env"):
        assert unanchored not in lines, unanchored


def test_nginx_conf_removes_dead_map_and_sets_forwarded_host_on_proxied_locations() -> None:
    nginx_conf = (ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "map $http_x_forwarded_host $forwarded_host" not in nginx_conf

    for loc in (
        "location = /healthz",
        "location = /metrics",
        "location ~ ^/api/docs(/oauth2-redirect)?$",
        "location /api/",
    ):
        _, sep, after = nginx_conf.partition(loc)
        assert sep, f"Missing location block: {loc}"
        block = after.split("}", 1)[0]
        assert "proxy_set_header X-Forwarded-Host $http_host;" in block, loc


def test_ci_release_and_prod_drift_workflows_hardened() -> None:
    ci_raw = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    rel_raw = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    drift_raw = (ROOT / ".github/workflows/prod-drift.yml").read_text(encoding="utf-8")
    action_raw = (ROOT / ".github/actions/setup-python-dev/action.yml").read_text(encoding="utf-8")

    ci = yaml.safe_load(ci_raw)
    rel = yaml.safe_load(rel_raw)
    drift = yaml.safe_load(drift_raw)

    assert ".github/actions/**" in (ci.get("on") or ci.get(True))["push"]["paths"]
    assert ".github/actions/**" in (rel.get("on") or rel.get(True))["push"]["paths"]

    step = next(s for s in ci["jobs"]["changes"]["steps"] if s.get("id") == "changes")
    lines = step["run"].splitlines()
    run_py_pat = re.search(r"grep -Eq '([^']+)'", next(ln for ln in lines if "src/" in ln and "tests/" in ln))
    run_docker_pat = re.search(
        r"grep -Eq '([^']+)'",
        next(ln for ln in lines if "EVENT_NAME" in ln and "docker-compose" in ln),
    )
    assert run_py_pat and run_docker_pat
    run_py_re = re.compile(run_py_pat.group(1))
    run_docker_re = re.compile(run_docker_pat.group(1))

    assert run_py_re.search(".github/actions/setup-python-dev/action.yml")
    for p in ("pyproject.toml", "uv.lock", "frontend/package.json", "frontend/package-lock.json"):
        assert run_docker_re.search(p), p
    assert not run_docker_re.search("frontend/package.json.bak")

    # A cancelled job would leave a half-finished rollback: deploy, wait for a stuck one, rollback and its checks fit.
    assert rel["jobs"]["deploy-dokploy"]["timeout-minutes"] == 30

    drift_steps = drift["jobs"]["drift"]["steps"]
    assert drift_steps[0]["with"]["persist-credentials"] is False
    assert "DOKPLOY_PUBLIC_URL" in drift_steps[1]["env"]
    assert "https://hl.rogozhkin.com" in drift_steps[1]["env"]["DOKPLOY_PUBLIC_URL"]
    assert "--url" in drift_steps[1]["run"]
    assert "${{" not in drift_steps[1]["run"]

    # Every third-party action reference in our workflows/actions is pinned to a 40-char commit SHA.
    for name, raw in (
        ("ci.yml", ci_raw),
        ("release.yml", rel_raw),
        ("prod-drift.yml", drift_raw),
        ("setup-python-dev/action.yml", action_raw),
    ):
        for ref in re.findall(r"uses:\s*([^\s#]+)", raw):
            if ref.startswith("./"):
                continue
            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", ref), f"{name}: unpinned action {ref}"


def test_backup_hl_data_tolerates_vanished_file_during_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.storage import data_backup as backup_mod

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    keep_file = data_dir / "state.json"
    gone_file = data_dir / "rotated.jsonl"
    keep_file.write_text('{"ok": true}', encoding="utf-8")
    gone_file.write_text('{"line": 1}\n', encoding="utf-8")

    orig_copy = backup_mod.shutil.copy2

    def flaky_copy(src: Path, dst: Path) -> None:
        if Path(src) == gone_file:
            gone_file.unlink(missing_ok=True)
        orig_copy(src, dst)

    monkeypatch.setattr(backup_mod.shutil, "copy2", flaky_copy)
    res = backup_mod.create_data_backup(
        data_dir,
        backup_dir=tmp_path / "backups",
        now_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
        max_total_bytes=10**9,
        min_free_bytes=0,
    )
    assert res["status"] == "ok"
    assert res["files_count"] == 1
    with tarfile.open(tmp_path / "backups" / res["archive"], "r:gz") as tf:
        assert tf.getnames() == ["state.json"]


def test_deploy_dokploy_redact_snippet_covers_all_token_shapes() -> None:
    deploy_mod = _load_ops_module("deploy_dokploy_audit", "scripts/ops/deploy_dokploy.py")
    secrets = [
        "bot123456:ABCDEF_ghijkl-mnopqrstuv123456",
        "0x" + "ab" * 32,
        "sk-ant-api03-abcdefghijklmnop",
        "AIzaSyDummyGoogleApiKey123456",
        "hlro_payload123.sig_456-789",
    ]
    sample = " | ".join(secrets) + " | Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig"
    redacted = deploy_mod._redact_snippet(sample)
    for sec in secrets:
        assert sec not in redacted, sec
    assert "eyJhbGciOiJIUzI1NiJ9.secret.sig" not in redacted


def test_colab_fleet_bundle_includes_common_package() -> None:
    script = (ROOT / "scripts" / "ops" / "run_hl_colab_fleet.sh").read_text(encoding="utf-8")
    assert "src/hl_quant/common" in script
