"""The backend and worker images carry the bytecode of ``hl_quant``: a job must not compile the package at every start."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

DOCKERFILE = Path(__file__).resolve().parents[1] / "docker" / "backend.Dockerfile"


def _stage(name: str) -> str:
    text = DOCKERFILE.read_text(encoding="utf-8")
    return re.split(r"^FROM ", text.partition(f"FROM base AS {name}\n")[2], flags=re.M)[0]


@pytest.mark.parametrize("stage", ["backend", "worker"])
def test_image_starts_from_bytecode_and_not_from_source(stage: str, tmp_path: Path) -> None:
    """Run the command of the stage on a small package, then import it the way the container does."""
    lines = _stage(stage).splitlines()
    (compile_at,) = [i for i, line in enumerate(lines) if line.startswith("RUN python -m compileall ")]
    assert lines.index("COPY --chown=appuser:appuser src ./src") < compile_at < lines.index("ARG BUILD_SHA=dev")

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(tmp_path / "src")}  # as the base stage sets it
    module = tmp_path / "src" / "hl_image_probe" / "__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text("ANSWER = 1\n", encoding="utf-8")
    argv = shlex.split(lines[compile_at].removeprefix("RUN python "))
    subprocess.run([sys.executable, *argv], cwd=tmp_path, env=env, check=True)
    os.utime(module, (1, 1))  # a layer may keep other file times than the build saw

    def _import() -> tuple[str, bool]:
        done = subprocess.run(
            [sys.executable, "-v", "-c", "import hl_image_probe; print(hl_image_probe.ANSWER)"],
            cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
        )
        return done.stdout.strip(), bool(re.search(r"code object from '\S*hl_image_probe/__pycache__/\S+\.pyc'", done.stderr))

    module.parent.chmod(0o500)  # the container may be read-only
    try:
        assert _import() == ("1", True)
    finally:
        module.parent.chmod(0o700)
    module.write_text("ANSWER = 2\n", encoding="utf-8")  # a fix made inside a running container
    os.utime(module, (1, 1))
    assert _import() == ("2", False)
