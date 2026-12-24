"""Kernel limits of the strategy sandbox child: seccomp program, Landlock and rlimits."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import strategy_sandbox as ss
from hl_quant.common import kernel_jail

ROOT = Path(__file__).resolve().parents[1]
ALLOW, KILL = 0x7FFF0000, 0x80000000
EPERM, ENOSYS = 0x00050001, 0x00050026
AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="kernel layers exist on Linux only")


def _run_filter(prog: list[tuple[int, int, int, int]], *, arch: int, nr: int, arg0: int = 0) -> int:
    """Interpret the five BPF instructions the filter is made of."""
    data = {0: nr, 4: arch, 16: arg0}
    acc = pc = 0
    while True:
        code, jt, jf, k = prog[pc]
        pc += 1
        if code == 0x06:
            return k
        if code == 0x20:
            acc = data[k]
        else:
            taken = {0x15: acc == k, 0x35: acc >= k, 0x45: bool(acc & k)}[code]
            pc += jt if taken else jf


@pytest.mark.parametrize(
    ("machine", "denied", "allowed", "clone"),
    [
        # socket, execve, fork, kill, ptrace, process_vm_readv, io_uring_setup | read, openat, mmap, futex, exit_group
        ("x86_64", (41, 59, 57, 62, 101, 310, 425), (0, 257, 9, 202, 231), 56),
        ("aarch64", (198, 221, 129, 117, 270, 425), (63, 56, 222, 98, 94), 220),
    ],
)
def test_seccomp_program_decides_by_syscall(machine: str, denied: tuple[int, ...], allowed: tuple[int, ...], clone: int) -> None:
    prog = kernel_jail.seccomp_program(machine)
    assert prog is not None
    arch = AUDIT_ARCH[machine]
    assert {_run_filter(prog, arch=arch, nr=nr) for nr in denied} == {EPERM}
    assert {_run_filter(prog, arch=arch, nr=nr) for nr in allowed} == {ALLOW}
    # Threads stay possible, processes do not; clone3 hides its flags, so libc is sent back to clone.
    assert _run_filter(prog, arch=arch, nr=clone, arg0=0x3D0F00) == ALLOW
    assert _run_filter(prog, arch=arch, nr=clone, arg0=17) == EPERM
    assert _run_filter(prog, arch=arch, nr=435) == ENOSYS
    # Another ABI has other numbers and would walk around the list.
    assert _run_filter(prog, arch=0x40000003, nr=0) == KILL
    if machine == "x86_64":
        assert _run_filter(prog, arch=arch, nr=0x40000000 | 41) == EPERM


def test_unknown_machine_has_no_program() -> None:
    assert kernel_jail.seccomp_program("riscv64") is None


def test_missing_layer_is_reported_once(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(kernel_jail.sys, "platform", "linux")
    monkeypatch.setattr(kernel_jail, "_WARNED", set())
    with caplog.at_level(logging.WARNING, logger=kernel_jail.__name__):
        kernel_jail.warn_missing_layers(("landlock", "seccomp"))
        assert not caplog.records
        kernel_jail.warn_missing_layers(["seccomp"])
        kernel_jail.warn_missing_layers(["seccomp"])
    assert [r.getMessage().split(":")[0] for r in caplog.records] == ["degraded common.kernel_jail.missing_landlock"]


@linux_only
def test_kernel_stops_what_the_python_guard_does_not_see(tmp_path: Path) -> None:
    """No audit hook here: these are the calls native library code could make on its own."""
    secret = tmp_path / "secret"
    secret.write_text("key", encoding="utf-8")
    files = {
        "parent environ": f"open('/proc/{os.getpid()}/environ', 'rb').read()",
        "read": f"open({str(secret)!r}).read()",
        "list": f"os.listdir({str(tmp_path)!r})",
        "write": f"open({str(tmp_path / 'new')!r}, 'w')",
        "remove": f"os.remove({str(secret)!r})",
    }
    calls = {
        "socket": "socket.socket()",
        "unix socket": "socket.socket(socket.AF_UNIX)",
        "fork": "os.fork() or os._exit(0)",
        "spawn": "subprocess.run(['/bin/true'])",
        "kill": f"os.kill({os.getpid()}, 0)",
        "chmod": f"os.chmod({str(tmp_path)!r}, 0o777)",
        "memory": "np.ones(2**27)",
    }
    code = (
        "import os, socket, subprocess, sys, threading\nimport numpy as np\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "from hl_quant.common import kernel_jail, strategy_guard\n"
        "print('layers', *kernel_jail.confine_process(strategy_guard._library_roots(), cpu_seconds=60, "
        "extra_memory_bytes=2**28, file_bytes=2**20))\n"
        f"for name, src in {files | calls!r}.items():\n"
        "    try:\n        exec(src)\n        print(name, '= allowed')\n"
        "    except (OSError, MemoryError):\n        print(name, '= denied')\n"
        "t = threading.Thread(target=print, args=('thread runs',))\nt.start()\nt.join()\n"
        "import scipy.stats\nprint('lazy import', scipy.stats.rankdata([2, 1]).tolist())\n"
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True, env=env).stdout
    layers = out.splitlines()[0].split()[1:]
    assert "seccomp" in layers
    expected = [*(files if "landlock" in layers else ()), *calls]
    assert [name for name in expected if f"{name} = denied" not in out] == []
    assert "thread runs" in out and "lazy import [2.0, 1.0]" in out
    assert secret.is_file()


@linux_only
def test_runaway_model_is_stopped_and_an_honest_one_is_not(caplog: pytest.LogCaptureFixture) -> None:
    hours = 60
    frames = [
        pd.DataFrame(
            {"hour_ms": 1_790_000_000_000 // 3_600_000 * 3_600_000 + np.arange(hours) * 3_600_000, "coin": c, "hl_close": 100.0,
             "hl_open": 100.0, "hl_high": 100.0, "hl_low": 100.0, "hl_notional_usd": 1e7, "hl_rate_h": 0.0, "hl_fund_next": 0.0}
        )
        for c in ("BTC", "ETH", "SOL")
    ]  # fmt: skip
    market = af.build_wide_market(pd.concat(frames))
    body = "import numpy as np\ndef generate_weights(view, config):\n    {}\n    return view.hl_close * 0.0\n"
    with pytest.raises(ss.StrategySandboxError, match="Unable to allocate"):
        ss.run_strategy_on_wide_market(body.format("np.ones((2**14, 2**14))"), market)
    with caplog.at_level(logging.WARNING, logger=kernel_jail.__name__):
        weights, _ = ss.run_strategy_on_wide_market(body.format("np.ones((2**10, 2**10))"), market)
    assert weights.shape == market.hl_close.shape
    assert "seccomp" not in caplog.text
