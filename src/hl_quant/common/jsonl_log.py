"""Size-bounded, ``flock``-protected append-only JSONL logs (ADR-003 ``common`` layer).

Stdlib-only. Generalises the scheduler's ``hl_worker_runs.jsonl`` approach (cross-process
``flock`` + a size cap) for the audit logs that used to grow without bound and were read whole
on every cycle (executor ``hl_testnet_audit.jsonl``, MM ``mm_audit.jsonl``, gate counterfactual
signal audit).

Writing - :func:`append_jsonl`
    All lines of one call are written with a single ``O_APPEND`` write while an exclusive
    ``flock`` is held on the sidecar ``<log>.lock`` file, so concurrent writers (threads or
    processes) never interleave or tear lines. **Before** writing, if the current file is not
    empty and the write would push it past ``max_bytes``, the file is rotated: ``<log>.{keep-1}``
    -> ``<log>.{keep}`` ... ``<log>`` -> ``<log>.1`` (the oldest generation is dropped). The live
    file therefore always holds the newest record, which keeps readers that only look at
    ``<log>`` (Prometheus tails, the activity feed) working. ``max_bytes <= 0`` disables rotation.
    ``fsync=True`` flushes the data to disk before the lock is released (use it for low-rate,
    risk-relevant ledgers; leave it off for high-rate logs). Where ``flock`` is unavailable
    (non-POSIX, read-only lock directory) the append still happens, unlocked - the same
    best-effort policy as the scheduler's runs ledger.

:func:`jsonl_lock`
    The same exclusive lock as a context manager, for read-check-append sequences (e.g. dedupe)
    that must be atomic against other writers. It is re-entrant within a thread, so
    :func:`append_jsonl` may be called while it is held.

Reading - :func:`iter_jsonl_reverse` / :func:`read_jsonl_tail`
    Read only the end of the log: blocks are read backwards from EOF of ``<log>``, then of
    ``<log>.1``, ``<log>.2`` ... until the caller stops, the byte budget is spent or the
    generations run out. Only JSON-object lines are yielded; blank, torn or malformed lines are
    skipped (the old ``read_text().splitlines()`` readers skipped them too). Readers take no lock:
    every generation is opened up front and generations sharing an inode (a rotation that
    happened between two opens) are read once, so a concurrent rotation can only drop the
    generation the writer deletes anyway - never a record that is still on disk.

Audit-log policies
    :data:`EXECUTOR_AUDIT_LOG`, :data:`MM_AUDIT_LOG` and :data:`GATE_SIGNAL_AUDIT_LOG` pin the cap,
    generation count and env override of each bounded log in one place.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Mapping
import contextlib
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

__all__ = [
    "EXECUTOR_AUDIT_LOG",
    "GATE_SIGNAL_AUDIT_LOG",
    "MM_AUDIT_LOG",
    "JsonlLogPolicy",
    "append_jsonl",
    "env_mb_bytes",
    "iter_jsonl_reverse",
    "has_torn_tail",
    "jsonl_generations",
    "jsonl_lock",
    "read_jsonl_tail",
]

_MIB = 1024 * 1024
_READ_BLOCK = 64 * 1024
# Hard ceiling on rotated generations a reader will look at (writers keep far fewer).
_MAX_GENERATIONS = 64

_REGISTRY_GUARD = threading.Lock()
_PATH_RLOCKS: dict[str, threading.RLock] = {}
_HELD = threading.local()


def env_mb_bytes(name: str, default_mb: float) -> int:
    """Bytes from a megabyte env var (``HL_..._MAX_MB``); blank/invalid/negative -> ``default_mb``.

    ``0`` is honoured and means "no limit" to the caller (rotation disabled / unbounded scan).
    """
    raw = str(os.environ.get(name, "")).strip()
    val = float(default_mb)
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = -1.0
        if math.isfinite(parsed) and parsed >= 0.0:
            val = parsed
    return max(0, int(val * _MIB))


def jsonl_generations(path: str | os.PathLike[str]) -> list[Path]:
    """``[<log>, <log>.1, <log>.2, ...]`` - existing files only, newest first.

    The live file may be absent (e.g. a writer died between rotating and appending); rotated
    generations are contiguous, so the scan stops at the first missing ``<log>.N``.
    """
    base = Path(path)
    out = [base] if base.is_file() else []
    for gen in range(1, _MAX_GENERATIONS + 1):
        cand = base.with_name(f"{base.name}.{gen}")
        if not cand.is_file():
            break
        out.append(cand)
    return out


def _lock_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.lock")


def _held_depths() -> dict[str, int]:
    depths = getattr(_HELD, "depths", None)
    if depths is None:
        depths = {}
        _HELD.depths = depths
    return depths


def _path_rlock(key: str) -> threading.RLock:
    with _REGISTRY_GUARD:
        lock = _PATH_RLOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_RLOCKS[key] = lock
        return lock


def _flock_exclusive(lock_path: Path) -> int:
    """Blocking exclusive ``flock`` on ``lock_path``; ``-1`` where flock is unavailable."""
    try:
        import fcntl

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    except (ImportError, OSError):
        return -1
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd
    except OSError:
        os.close(fd)
        return -1


def _flock_release(fd: int) -> None:
    if fd < 0:
        return
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


@contextlib.contextmanager
def jsonl_lock(path: str | os.PathLike[str]) -> Iterator[None]:
    """Hold the log's exclusive writer lock (in-process ``RLock`` + cross-process ``flock``).

    Re-entrant within one thread: nested ``jsonl_lock`` / :func:`append_jsonl` calls on the same
    log reuse the outer lock instead of deadlocking on a second ``flock``.
    """
    target = Path(path)
    key = str(target.absolute())
    rlock = _path_rlock(key)
    with rlock:
        depths = _held_depths()
        depth = depths.get(key, 0)
        fd = _flock_exclusive(_lock_path(target)) if depth == 0 else -1
        depths[key] = depth + 1
        try:
            yield
        finally:
            if depths.get(key, 1) <= 1:
                depths.pop(key, None)
            else:
                depths[key] -= 1
            _flock_release(fd)


def _encode_lines(records: Iterable[Mapping[str, Any] | str]) -> bytes:
    parts: list[str] = []
    for rec in records:
        if isinstance(rec, str):
            line = rec.rstrip("\r\n")
            if "\n" in line or "\r" in line:
                raise ValueError("pre-serialised JSONL record must be a single line")
        else:
            line = json.dumps(rec, default=str)
        parts.append(line + "\n")
    return "".join(parts).encode("utf-8")


def _rotate(path: Path, keep: int) -> None:
    """Shift ``<log>`` -> ``<log>.1`` -> ... -> ``<log>.{keep}`` (the oldest is overwritten)."""
    if keep <= 0:
        path.unlink(missing_ok=True)
        return
    for gen in range(keep, 0, -1):
        src = path if gen == 1 else path.with_name(f"{path.name}.{gen - 1}")
        if src.is_file():
            os.replace(src, path.with_name(f"{path.name}.{gen}"))


def has_torn_tail(path: str | os.PathLike[str]) -> bool:
    """Whether the log's last write was cut short (disk full): its last byte is not a newline.

    The next writer must start a new line first, or its record is glued to the fragment and lost too.
    """
    try:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"
    except OSError:  # missing or empty
        return False


def append_jsonl(
    path: str | os.PathLike[str],
    records: Iterable[Mapping[str, Any] | str],
    *,
    max_bytes: int,
    keep: int = 1,
    fsync: bool = False,
) -> int:
    """Append ``records`` (dicts, or already-serialised single-line JSON strings) to ``path``.

    Returns the number of lines written. Dicts are serialised with ``json.dumps(default=str)``;
    pass strings to control the format (e.g. ``sort_keys``). See the module docstring for the
    locking, rotation (``max_bytes`` / ``keep``) and ``fsync`` semantics. ``OSError`` from the
    write itself propagates, exactly like the plain ``open("a")`` it replaces.
    """
    target = Path(path)
    data = _encode_lines(records)
    if not data:
        return 0
    n_lines = data.count(b"\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_lock(target):
        if max_bytes > 0:
            try:
                cur = target.stat().st_size
            except OSError:
                cur = 0
            if cur > 0 and cur + len(data) > max_bytes:
                _rotate(target, int(keep))
        if has_torn_tail(target):
            data = b"\n" + data
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            if fsync:
                os.fsync(fd)
        finally:
            os.close(fd)
    return n_lines


def _open_generations(path: Path, *, include_rotated: bool) -> list[tuple[int, int]]:
    """Open every generation up front -> ``[(fd, size)]`` newest first, one entry per inode."""
    opened: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    gen_paths = jsonl_generations(path) if include_rotated else ([path] if path.is_file() else [])
    for gen_path in gen_paths:
        try:
            fd = os.open(gen_path, os.O_RDONLY)
        except OSError:
            continue
        try:
            st = os.fstat(fd)
        except OSError:
            os.close(fd)
            continue
        ident = (st.st_dev, st.st_ino)
        if ident in seen:
            os.close(fd)
            continue
        seen.add(ident)
        opened.append((fd, st.st_size))
    return opened


def _parse(raw: bytes) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def iter_jsonl_reverse(
    path: str | os.PathLike[str] | None,
    *,
    max_bytes: int | None = None,
    include_rotated: bool = True,
) -> Generator[dict[str, Any], None, None]:
    """Yield the log's JSON-object records newest first, reading backwards from EOF.

    ``max_bytes`` caps the bytes read across all generations (``None``/``<= 0``: everything still
    on disk); a line cut by the budget is dropped, never half-parsed. ``include_rotated=False``
    reads only the live file. Stop iterating early to read less - the cost is proportional to the
    window the caller actually consumes, not to the file size.
    """
    if path is None:
        return
    base = Path(path)
    fds = _open_generations(base, include_rotated=include_rotated)
    budget = max_bytes if (max_bytes is not None and max_bytes > 0) else None
    try:
        for fd, size in fds:
            pos = size
            carry = b""
            while pos > 0:
                step = min(_READ_BLOCK, pos)
                if budget is not None:
                    if budget <= 0:
                        return
                    step = min(step, budget)
                pos -= step
                block = os.pread(fd, step, pos)
                if budget is not None:
                    budget -= len(block)
                if len(block) < step:  # file shrank under us (truncate): treat as start of file
                    pos = 0
                buf = block + carry
                lines = buf.split(b"\n")
                carry = lines[0]
                for raw in reversed(lines[1:]):
                    rec = _parse(raw)
                    if rec is not None:
                        yield rec
                if budget is not None and budget <= 0 and pos > 0:
                    return  # ``carry`` is a partial line: drop it
            rec = _parse(carry)
            if rec is not None:
                yield rec
    finally:
        for fd, _ in fds:
            try:
                os.close(fd)
            except OSError:
                pass


def read_jsonl_tail(
    path: str | os.PathLike[str] | None,
    *,
    max_bytes: int | None = None,
    max_lines: int | None = None,
    include_rotated: bool = True,
) -> list[dict[str, Any]]:
    """The newest records of the log, **oldest first** (file order).

    Bounded by ``max_bytes`` (bytes read from the end, across rotated generations) and/or
    ``max_lines`` (records returned); with neither, every record still on disk is returned.
    """
    out: list[dict[str, Any]] = []
    with contextlib.closing(iter_jsonl_reverse(path, max_bytes=max_bytes, include_rotated=include_rotated)) as it:
        for rec in it:
            out.append(rec)
            if max_lines is not None and max_lines > 0 and len(out) >= max_lines:
                break
    out.reverse()
    return out


@dataclass(frozen=True)
class JsonlLogPolicy:
    """Cap / generations / fsync / read-window policy of one bounded audit log."""

    max_mb_env: str
    default_max_mb: float
    keep: int
    fsync: bool = False
    scan_mb_env: str | None = None
    default_scan_mb: float = 0.0

    def max_bytes(self) -> int:
        """Rotation threshold in bytes (``0`` = rotation disabled), env-overridable."""
        return env_mb_bytes(self.max_mb_env, self.default_max_mb)

    def scan_bytes(self) -> int | None:
        """Reader byte budget (``None`` = whole retained history), env-overridable."""
        if self.scan_mb_env is None:
            return None
        return env_mb_bytes(self.scan_mb_env, self.default_scan_mb) or None

    def append(self, path: str | os.PathLike[str], records: Iterable[Mapping[str, Any] | str]) -> int:
        """:func:`append_jsonl` with this policy's cap, generation count and fsync flag."""
        return append_jsonl(path, records, max_bytes=self.max_bytes(), keep=self.keep, fsync=self.fsync)


# Executor ``hl_testnet_audit.jsonl``: Tier-1 risk ledger (threat model), ~2.3 KB per cycle record,
# ~5 MB/year on prod. 64 MiB is a decade of cycles, so whole-history readers outside this module
# (capital-floor replay, all-time drawdown, attribution) keep their full window in practice while a
# runaway writer can no longer fill the disk. Two rotated generations are retained; fsync per cycle.
EXECUTOR_AUDIT_LOG = JsonlLogPolicy(
    max_mb_env="HL_EXECUTOR_AUDIT_MAX_MB",
    default_max_mb=64.0,
    keep=2,
    fsync=True,
)

# MM ``mm_audit.jsonl``: ~350 B per order event, ~10.8 MB/day on prod (2026-12-17). 32 MiB live +
# one rotated generation keeps 3-6 days on disk. ``scan_bytes`` is the order-id window of
# ``load_logged_order_oids`` (16 MiB ~ 1.5 days of MM events at the prod rate).
MM_AUDIT_LOG = JsonlLogPolicy(
    max_mb_env="HL_MM_AUDIT_MAX_MB",
    default_max_mb=32.0,
    keep=1,
    scan_mb_env="HL_AUDIT_OID_SCAN_MB",
    default_scan_mb=16.0,
)

# Gate counterfactual signal audit: one record per (sleeve, symbol, direction, hour) candidate.
# ``scan_bytes`` is the dedupe horizon of ``append_signal_audit_record(s)``.
GATE_SIGNAL_AUDIT_LOG = JsonlLogPolicy(
    max_mb_env="HL_GATE_SIGNAL_AUDIT_MAX_MB",
    default_max_mb=64.0,
    keep=2,
    scan_mb_env="HL_GATE_SIGNAL_DEDUPE_MB",
    default_scan_mb=8.0,
)
