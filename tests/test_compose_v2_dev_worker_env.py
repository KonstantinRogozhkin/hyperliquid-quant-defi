"""The two worker planes of the v2 dev stack share one environment (the ``x-worker-env`` anchor)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The only keys a plane may set differently from the other.
PLANE_ONLY = {"HL_WORKER_PLANE", "HL_WORKER_STARTUP_CATCHUP_MIN", "HL_SCHEDULER_INPROCESS_FAST_JOBS", "HL_USE_XS_META_COMBINER"}


def test_worker_planes_differ_only_in_plane_keys() -> None:
    doc = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    shared = doc["x-worker-env"]
    exec_env = doc["services"]["worker-exec"]["environment"]
    batch_env = doc["services"]["worker-batch"]["environment"]
    assert exec_env["HL_WORKER_PLANE"] == "execution" and batch_env["HL_WORKER_PLANE"] == "batch"
    for env in (exec_env, batch_env):
        assert {k: v for k, v in env.items() if k in shared} == shared
        assert set(env) - set(shared) <= PLANE_ONLY
    # Execution stays off in the dev stack.
    assert str(shared.get("HL_ENABLE_TESTNET_EXECUTION", "false")).lower() == "false"
