"""Kernel-enforced confinement of the current process on Linux, without root and without a container.

The runtime guard of :mod:`hl_quant.common.strategy_guard` sees only what goes through the Python interpreter.
These limits also hold for the native code of numpy, scipy or pandas and cannot be lifted afterwards:

* Landlock: files outside the given roots cannot be opened, created or removed, ``/proc/<pid>/environ`` of the
  worker (its keys) included.
* seccomp: no sockets, no new programs or processes, no access to other processes.
* rlimits: CPU time, memory allocated from here on, size of a written file.

Files that are already open stay usable. Other systems get the rlimits only.
"""

from __future__ import annotations

from collections.abc import Iterable
import ctypes
import os
import platform
import struct
import sys

from hl_quant.common.degradation import note_degraded, warn_degraded

LAYERS: tuple[str, ...] = ("landlock", "seccomp")

_PR_SET_NO_NEW_PRIVS = 38

# ------------------------------------------------------------------ Landlock (same syscall numbers on every arch)
_LANDLOCK_CREATE_RULESET, _LANDLOCK_ADD_RULE, _LANDLOCK_RESTRICT_SELF = 444, 445, 446
_LANDLOCK_RULE_PATH_BENEATH = 1
_FS_EXECUTE, _FS_READ_FILE, _FS_READ_DIR = 1 << 0, 1 << 2, 1 << 3
_FS_RIGHTS_BY_ABI = {1: 13, 2: 14, 3: 15, 4: 15, 5: 16}  # number of file rights the kernel knows; all are handled
_NET_BIND_CONNECT_TCP = 0b11  # ABI 4
_SCOPE_UNIX_SOCKET_AND_SIGNAL = 0b11  # ABI 6
# Shared libraries that lazy imports still load. They hold no data of ours.
_SYSTEM_LIBRARY_PATHS: tuple[str, ...] = ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib", "/etc/ld.so.cache")

# ------------------------------------------------------------------------------------------------------- seccomp
_SECCOMP_SET_MODE_FILTER, _SECCOMP_FILTER_FLAG_TSYNC = 1, 1
_RET_ALLOW, _RET_KILL_PROCESS, _RET_ERRNO = 0x7FFF0000, 0x80000000, 0x00050000
_EPERM, _ENOSYS = 1, 38
_LD_ABS, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06
_OFF_NR, _OFF_ARCH, _OFF_ARG0 = 0, 4, 16
_CLONE_THREAD = 0x00010000
_X32_SYSCALL_BIT = 0x40000000
_CLONE3 = 435
# Numbers from 424 up are shared by all architectures: pidfd_*, io_uring_*, process_madvise, fchmodat2.
_DENIED_COMMON: tuple[int, ...] = (424, 425, 426, 427, 434, 438, 440, 452)
# machine -> (AUDIT_ARCH, seccomp, clone, denied)
_ARCH: dict[str, tuple[int, int, int, tuple[int, ...]]] = {
    "x86_64": (
        0xC000003E, 317, 56,
        (
            41, 53,  # socket, socketpair
            57, 58, 59, 322,  # fork, vfork, execve, execveat
            62, 200, 234, 129, 297,  # kill, tkill, tgkill, rt_sigqueueinfo, rt_tgsigqueueinfo
            101, 310, 311,  # ptrace, process_vm_readv, process_vm_writev
            90, 91, 268, 92, 93, 94, 260,  # chmod, fchmod, fchmodat, chown, fchown, lchown, fchownat
            188, 189, 190,  # setxattr, lsetxattr, fsetxattr
            248, 249, 250,  # add_key, request_key, keyctl
            272, 308, 304, 298, 321, 323,  # unshare, setns, open_by_handle_at, perf_event_open, bpf, userfaultfd
        ),
    ),
    "aarch64": (
        0xC00000B7, 277, 220,
        (
            198, 199,
            221, 281,  # execve, execveat (no fork and vfork here)
            129, 130, 131, 138, 240,
            117, 270, 271,
            52, 53, 55, 54,  # fchmod, fchmodat, fchown, fchownat
            5, 6, 7,
            217, 218, 219,
            97, 268, 265, 241, 280, 282,
        ),
    ),
}  # fmt: skip


def seccomp_program(machine: str) -> list[tuple[int, int, int, int]] | None:
    """BPF filter ``(code, jt, jf, k)`` of ``machine``, or None when its syscall numbers are unknown."""
    if machine not in _ARCH:
        return None
    audit_arch, _, clone, denied = _ARCH[machine]
    deny = (_RET, 0, 0, _RET_ERRNO | _EPERM)
    prog = [(_LD_ABS, 0, 0, _OFF_ARCH), (_JEQ, 1, 0, audit_arch), (_RET, 0, 0, _RET_KILL_PROCESS), (_LD_ABS, 0, 0, _OFF_NR)]
    if machine == "x86_64":
        prog += [(_JGE, 0, 1, _X32_SYSCALL_BIT), deny]
    for nr in (*denied, *_DENIED_COMMON):
        prog += [(_JEQ, 0, 1, nr), deny]
    # The flags of clone3 sit behind a pointer: without it libc falls back to clone, where they can be checked.
    prog += [(_JEQ, 0, 1, _CLONE3), (_RET, 0, 0, _RET_ERRNO | _ENOSYS)]
    prog += [(_JEQ, 0, 3, clone), (_LD_ABS, 0, 0, _OFF_ARG0), (_JSET, 1, 0, _CLONE_THREAD), deny]
    return [*prog, (_RET, 0, 0, _RET_ALLOW)]


def _syscall(libc: ctypes.CDLL, nr: int, *args: object) -> int:
    result = int(libc.syscall(ctypes.c_long(nr), *args))
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


def _apply_landlock(libc: ctypes.CDLL, read_roots: Iterable[str]) -> None:
    abi = _syscall(libc, _LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint(1))
    handled = (1 << _FS_RIGHTS_BY_ABI.get(abi, 16)) - 1
    fields = [handled]
    if abi >= 4:
        fields.append(_NET_BIND_CONNECT_TCP)
    if abi >= 6:
        fields.append(_SCOPE_UNIX_SOCKET_AND_SIGNAL)
    attr = struct.pack(f"={len(fields)}Q", *fields)
    ruleset = _syscall(libc, _LANDLOCK_CREATE_RULESET, attr, ctypes.c_size_t(len(attr)), ctypes.c_uint(0))
    try:
        for path in dict.fromkeys((*read_roots, *_SYSTEM_LIBRARY_PATHS)):
            if not os.path.exists(path):
                continue
            fd = os.open(path, getattr(os, "O_PATH", 0) | os.O_CLOEXEC)
            try:
                access = _FS_EXECUTE | _FS_READ_FILE | (_FS_READ_DIR if os.path.isdir(path) else 0)
                rule = struct.pack("=Qi", access, fd)
                _syscall(
                    libc, _LANDLOCK_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH), rule, ctypes.c_uint(0)
                )
            finally:
                os.close(fd)
        _syscall(libc, _LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint(0))
    finally:
        os.close(ruleset)


def _apply_seccomp(libc: ctypes.CDLL) -> None:
    machine = platform.machine()
    prog = seccomp_program(machine)
    if prog is None:
        raise OSError(_ENOSYS, f"no syscall table for {machine}")
    filters = ctypes.create_string_buffer(b"".join(struct.pack("=HBBI", *ins) for ins in prog))
    fprog = struct.pack("@HP", len(prog), ctypes.addressof(filters))
    _syscall(
        libc, _ARCH[machine][1], ctypes.c_uint(_SECCOMP_SET_MODE_FILTER), ctypes.c_uint(_SECCOMP_FILTER_FLAG_TSYNC), fprog
    )


def _data_bytes_in_use() -> int | None:
    """Private writable memory of this process as RLIMIT_DATA counts it; None where /proc does not exist."""
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return int(fh.read().split()[5]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _limit_resources(cpu_seconds: int, extra_memory_bytes: int, file_bytes: int) -> None:
    try:
        import resource
    except ImportError:
        return
    limits = [(resource.RLIMIT_CPU, cpu_seconds), (resource.RLIMIT_FSIZE, file_bytes), (resource.RLIMIT_CORE, 0)]
    # Not RLIMIT_AS: allocators reserve gigabytes of address space they never touch (mimalloc of pyarrow: 1 GiB).
    if (in_use := _data_bytes_in_use()) is not None:
        limits.append((resource.RLIMIT_DATA, in_use + extra_memory_bytes))
    for limit, value in limits:
        try:
            hard = resource.getrlimit(limit)[1]
            value = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(limit, (value, value))
        except (OSError, ValueError) as exc:
            note_degraded(__name__, "limit_resources", exc)


def confine_process(
    read_roots: Iterable[str], *, cpu_seconds: int, extra_memory_bytes: int, file_bytes: int
) -> tuple[str, ...]:
    """Confine this process for good and return the kernel layers now in force (a subset of :data:`LAYERS`).

    A kernel without one of them keeps the rest: the caller decides whether that is worth a warning.
    """
    _limit_resources(cpu_seconds, extra_memory_bytes, file_bytes)
    if not sys.platform.startswith("linux"):
        return ()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    active: list[str] = []
    try:
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    except OSError as exc:
        note_degraded(__name__, "no_new_privs", exc)
        return ()
    for name, apply in (("landlock", lambda: _apply_landlock(libc, read_roots)), ("seccomp", lambda: _apply_seccomp(libc))):
        try:
            apply()
            active.append(name)
        except OSError as exc:
            note_degraded(__name__, name, exc)
    return tuple(active)


_WARNED: set[tuple[str, ...]] = set()


def warn_missing_layers(active: Iterable[str]) -> None:
    """Tell the operator once per process that a Linux child ran without a kernel layer."""
    missing = tuple(name for name in LAYERS if name not in set(active))
    if missing and missing not in _WARNED and sys.platform.startswith("linux"):
        _WARNED.add(missing)
        warn_degraded(__name__, f"missing_{'_'.join(missing)}")
