"""Verified daily copies of the paper ledgers, kept in a directory outside the data volume.

A copy survives a deleted or damaged data volume. It stays on the same server, so it does not survive the
loss of the server or of its disk.

- **Consistency.** Every directory is copied under a shared lock that its writers take exclusively
  (``exclusive_directory``, ``.ledger.lock``), so a book is never caught in the middle of a tick. Books
  without that lock are copied while quiet and again if a file changed meanwhile.
- **Verification.** The new archive is unpacked and read back before it gets its final name.
- **History.** Files that are written once and then only kept (``_WRITE_ONCE``: compressed closed days, daily market data
  and feed vintages) are not packed again every day. They lie next to the archives in ``history/``, one file per
  content, named by its SHA-256, and an archive lists the ones that belong to it. Every run compares them with the live
  files and replaces a damaged one, or reports it when the live file is gone; one that no archive lists any more is
  removed.
- **Disk.** The copy stops before it would leave less than the free-space reserve: a full disk stops the fund.
- **Lost history.** Once the fund's data is gone or shorter than in a kept copy, every later copy stays ``partial``
  and that kept copy is never rotated out, until the history is restored or an operator accepts the loss.
- **Secrets.** Key files and files that contain the value of a secret environment variable stay out. Every run searches
  all of the history again, because a key can be new to this process while the file is old. A year of it takes minutes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import logging
import lzma
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tarfile
import tempfile
import time
from typing import IO, Any
import zlib

import pyarrow.parquet as pq

from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import PRIMARY_DIR
from hl_quant.common.sealed_files import SEALED_SUFFIX
from hl_quant.common.state_io import read_state
from hl_quant.storage.fund_ledger import _FILES as FUND_FILES
from hl_quant.storage.paper_ledger import _FILES as BOOK_FILES
from hl_quant.storage.tick_commit import recover_tick

logger = logging.getLogger(__name__)

DAILY_KEEP = 7
WEEKLY_KEEP = 4
# The scheduled job's artifact, below the paper data root. Written only after a complete, verified copy.
STATUS_FILE = "hl_data_backup/latest.json"

# How long the copy waits for books that are ticking right now.
LOCK_WAIT_S = 180.0
# A book written without a lock counts as quiet this long after its last write.
QUIET_S = 2.0
_SETTLE_ATTEMPTS = 6
_SETTLE_PAUSE_S = 0.5

# Written by ``--accept-history-loss``: copies up to the named one no longer say how much history there must be.
_ACCEPTED_FILE = "history_accepted.json"

# Files that never change once they are there. A copy in ``HISTORY_DIR`` serves every archive that lists it.
HISTORY_DIR = "history"
_WRITE_ONCE = re.compile(
    r"hl_ai_council/episodes/[\d-]+/\d+\.json\.xz"
    r"|hl_allocation_archive/snapshots/[\d-]+\.jsonl\.xz"
    r"|hl_allocation_archive/market/[\d-]+/\w+\.parquet"
    r"|hl_(?:uw|finzdata)_feed/vintage/\w+/[\d-]+\.(?:parquet|json)"
)

_SHA256 = re.compile(r"[0-9a-f]{64}")

_PENDING_TICK = ".pending-tick"
_LEDGER_LOCK = ".ledger.lock"
_WORK_PREFIX = ".tmp_"
_ARCHIVE_NAME = re.compile(r"hl_data_\d{8}_\d{6}\.tar\.gz")
_SQLITE_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
_EXCLUDED_TOP_DIRS = frozenset({"backups", "logs"})
_EXCLUDED_ENDINGS = (".tmp", ".tmp.json", ".tmp.parquet", ".lock", ".flock", ".log", ".tar.gz", "-wal", "-shm", "-journal")
_SECRET_ENDINGS = (".env", ".pem", ".key", ".p12", ".pfx", "credentials.json", "oauth_creds.json")
_SECRET_ENV_NAME = re.compile(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSPHRASE)$")
_MIN_SECRET_LEN = 12
_CHUNK = 1 << 20
_GB = 1e9


class BackupError(RuntimeError):
    """The copy was refused or is unusable; the message is meant for the operator."""


class _LedgerBusy(Exception):
    """A writer holds the directory; try it again later."""


@dataclass
class _Copy:
    """Outcome of one pass over the data directory."""

    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    shared: list[str] = field(default_factory=list)  # those of ``files`` that lie in the history store
    skipped: list[str] = field(default_factory=list)  # could not be read or stayed locked
    withheld: list[str] = field(default_factory=list)  # look like key files
    leaking: list[str] = field(default_factory=list)  # contain a secret of this process
    unsettled: list[str] = field(default_factory=list)  # directories that never stopped changing


def _is_excluded(rel_path: Path) -> bool:
    """Temp, lock and log files, SQLite sidecars and the backups themselves."""
    parts = rel_path.parts
    if not parts or parts[0] in _EXCLUDED_TOP_DIRS:
        return True
    # ``.pending-tick`` is a decided tick whose files are not all installed yet: without it the book is torn.
    if any(part.startswith(".") and part != _PENDING_TICK for part in parts):
        return True
    return rel_path.name.endswith(_EXCLUDED_ENDINGS)


def _directories(root: Path) -> list[Path]:
    """Relative ledger directories. ``os.walk`` tolerates the scratch directories a tick creates and removes."""
    out: list[Path] = []
    for current, names, _files in os.walk(root):
        rel = Path(current).relative_to(root)
        names[:] = [n for n in names if not n.startswith(".") and not _is_excluded(rel / n)]
        out.append(rel)
    return sorted(out)


def _names(directory: Path) -> list[str]:
    try:
        return sorted(os.listdir(directory))
    except FileNotFoundError:
        return []


def _list_files(root: Path, directory: Path) -> list[Path]:
    """Files of one ledger directory with its pending tick, relative to ``root``. Links are not followed."""
    out: list[Path] = []
    for sub in (directory, directory / _PENDING_TICK):
        for name in _names(root / sub):
            rel = sub / name
            path = root / rel
            if not _is_excluded(rel) and path.is_file() and not path.is_symlink():
                out.append(rel)
    return out


def _is_sqlite(rel: Path) -> bool:
    return rel.suffix.lower() in _SQLITE_SUFFIXES


def _stat_key(path: Path) -> tuple[int, int, int]:
    try:
        st = path.stat()
    except FileNotFoundError:
        return (0, 0, 0)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _signature(root: Path, files: list[Path]) -> dict[Path, tuple[int, int, int]]:
    """Identity of every plain file; a live SQLite file is copied through its own backup API."""
    return {rel: _stat_key(root / rel) for rel in files if not _is_sqlite(rel)}


def _is_quiet(signature: dict[Path, tuple[int, int, int]]) -> bool:
    newest_s = max((mtime_ns for mtime_ns, _size, _ino in signature.values()), default=0) / 1e9
    return not 0.0 <= time.time() - newest_s < QUIET_S


def _open_existing(path: Path, flags: int) -> int | None:
    try:
        return os.open(path, flags)
    except FileNotFoundError:
        return None


@contextmanager
def _shared_lock(directory: Path) -> Iterator[None]:
    """Hold off the writers of one ledger. Never waits, so it cannot deadlock with a multi-book tick."""
    fds: list[int] = []
    try:
        for path, flags in ((directory / _LEDGER_LOCK, os.O_RDONLY), (directory, os.O_RDONLY | os.O_DIRECTORY)):
            fd = _open_existing(path, flags)
            if fd is None:
                continue
            fds.append(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise _LedgerBusy from exc
        yield
    finally:
        for fd in fds:
            os.close(fd)


def _hot_copy_sqlite(src: Path, dst: Path, *, timeout: float = 5.0) -> None:
    # Closing a read-write connection would checkpoint an existing WAL into the live ledger, and a read-only one
    # would leave new sidecar files next to a ledger that has none.
    mode = "ro" if src.with_name(f"{src.name}-wal").exists() else "rw"
    source = sqlite3.connect(f"{src.resolve().as_uri()}?mode={mode}", uri=True, timeout=timeout)
    try:
        target = sqlite3.connect(str(dst), timeout=timeout)
        try:
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE;")
            target.commit()
        finally:
            target.close()
    finally:
        source.close()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _is_sqlite(src):
        _hot_copy_sqlite(src, dst)
        return
    try:
        shutil.copy2(src, dst)
    except FileNotFoundError:
        raise
    except OSError:
        time.sleep(0.2)
        shutil.copy2(src, dst)


def _require_space(directory: Path, need_bytes: int, min_free_bytes: int) -> None:
    free = shutil.disk_usage(directory).free
    if free - need_bytes < min_free_bytes:
        raise BackupError(
            f"not enough disk space for a backup: {free / _GB:.1f} GB free, {need_bytes / _GB:.1f} GB needed now, "
            f"{min_free_bytes / _GB:.1f} GB must stay free (HL_BACKUP_MIN_FREE_GB)"
        )


def _require_size(archive: Path, copy: _Copy, max_bytes: int) -> None:
    stored = {copy.files[name]["sha256"]: int(copy.files[name]["bytes"]) for name in copy.shared}  # equal files lie there once
    if archive.stat().st_size + sum(stored.values()) > max_bytes:
        raise BackupError(
            f"one backup is larger than the {max_bytes / _GB:.1f} GB allowed for all of them (HL_BACKUP_MAX_TOTAL_GB)"
        )


def _copy_directory(
    root: Path, directory: Path, stage: Path, out: _Copy, *, history: Path, min_free_bytes: int
) -> tuple[list[Path], dict[Path, dict[str, Any]]]:
    """Copy one ledger directory to ``stage`` as of one moment. Returns the copied files.

    Those the ``history`` store already has are not copied: they are the second result, with size and checksum.
    """
    for attempt in range(1, _SETTLE_ATTEMPTS + 1):
        last = attempt == _SETTLE_ATTEMPTS
        with _shared_lock(root / directory):
            files = _list_files(root, directory)
            before = _signature(root, files)
            if last or _is_quiet(before):
                stored = {rel: info for rel in files if (info := _find_stored(root, rel, history)) is not None}
                size = sum(_stat_key(root / rel)[1] for rel in files if rel not in stored)
                # The staged copy plus an archive that does not compress at all.
                _require_space(stage.parent, 2 * size, min_free_bytes)
                shutil.rmtree(stage, ignore_errors=True)
                copied: list[Path] = []
                skipped: list[str] = []
                for rel in files:
                    if rel in stored:
                        continue
                    try:
                        _copy_file(root / rel, stage / rel)
                    except FileNotFoundError as exc:
                        logger.warning("backup skipped vanished file %s: %s", rel, exc)
                    except (OSError, sqlite3.Error) as exc:
                        logger.warning("backup could not read %s: %s", rel, exc)
                        skipped.append(rel.as_posix())
                    else:
                        copied.append(rel)
                settled = _signature(root, _list_files(root, directory)) == before
                if settled or last:
                    out.skipped.extend(skipped)
                    if not settled:
                        out.unsettled.append(directory.as_posix())
                    return copied, stored
        time.sleep(_SETTLE_PAUSE_S)
    raise AssertionError("unreachable")


def _secret_values() -> list[bytes]:
    """Values this process must not archive: every environment variable named like a key or a token."""
    values: set[bytes] = set()
    for name, raw in os.environ.items():
        value = raw.strip()
        if _SECRET_ENV_NAME.search(name.upper()) and len(value) >= _MIN_SECRET_LEN:
            bare = value[2:] if value.lower().startswith("0x") else value
            values.update(v.encode() for v in (bare, bare.lower(), bare.upper()))
    return sorted(values)


def _open_content(path: Path, name: str) -> IO[bytes]:
    """What is in the file ``name``, kept at ``path``: a file of the history store has no suffix of its own."""
    return lzma.open(path, "rb") if name.endswith(SEALED_SUFFIX) else path.open("rb")


def _contains_any(path: Path, name: str, needles: list[bytes]) -> bool:
    if not needles:
        return False
    overlap = max(map(len, needles)) - 1
    tail = b""
    try:
        with _open_content(path, name) as stream:
            while chunk := stream.read(_CHUNK):
                block = tail + chunk
                if any(needle in block for needle in needles):
                    return True
                tail = block[-overlap:]
    except (lzma.LZMAError, EOFError) as exc:  # nothing more can be read of it, now or later
        logger.warning("backup found a damaged file %s: %s", name, exc)
    return False


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_intact(stored: Path) -> bool:
    try:
        return _digest(stored) == stored.name
    except OSError:
        return False


def _find_stored(root: Path, rel: Path, history: Path) -> dict[str, Any] | None:
    """Size and checksum of a write-once file that ``history`` has undamaged."""
    if _WRITE_ONCE.fullmatch(rel.as_posix()) is None:
        return None
    try:
        info = {"bytes": (root / rel).stat().st_size, "sha256": _digest(root / rel)}
    except OSError:  # the copy that follows reports it
        return None
    return info if _is_intact(history / info["sha256"]) else None


def _store(path: Path, digest: str, history: Path) -> None:
    """Move a staged file into ``history``. Killed before the archive is there, it leaves a file the next run reuses."""
    if not history.is_dir():
        history.mkdir(mode=0o700)
        _fsync(history.parent)
    path.chmod(0o400)
    _fsync(path)
    os.replace(path, history / digest)


def _write_archive(root: Path, archive: Path, *, history: Path, max_bytes: int, min_free_bytes: int) -> _Copy:
    """Pack every ledger directory, one at a time, so a book is locked only while its own files are copied."""
    out = _Copy()
    secrets = _secret_values()
    stage = archive.parent / "stage"
    deadline = time.monotonic() + LOCK_WAIT_S
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        waiting = _directories(root)
        while waiting:
            busy: list[Path] = []
            for directory in waiting:
                try:
                    copied, stored = _copy_directory(root, directory, stage, out, history=history, min_free_bytes=min_free_bytes)
                except _LedgerBusy:
                    busy.append(directory)
                    continue
                for rel, info in stored.items():
                    name = rel.as_posix()
                    if _contains_any(history / info["sha256"], name, secrets):
                        out.leaking.append(name)
                    else:
                        out.files[name] = info
                        out.shared.append(name)
                for rel in copied:
                    name, path = rel.as_posix(), stage / rel
                    if rel.name.endswith(_SECRET_ENDINGS):
                        out.withheld.append(name)
                    elif _contains_any(path, name, secrets):
                        out.leaking.append(name)
                    else:
                        out.files[name] = {"bytes": path.stat().st_size, "sha256": _digest(path)}
                        if _WRITE_ONCE.fullmatch(name) and not _check_file(path, name):
                            _store(path, out.files[name]["sha256"], history)
                            out.shared.append(name)
                        else:
                            tar.add(path, arcname=name, recursive=False)
                shutil.rmtree(stage, ignore_errors=True)
                _require_size(archive, out, max_bytes)
            if busy and time.monotonic() >= deadline:
                out.skipped.extend(f"{directory.as_posix()}/ (locked)" for directory in busy)
                break
            if busy:
                time.sleep(1.0)
            waiting = busy
    _require_size(archive, out, max_bytes)  # with the last buffered block
    if out.shared:
        _fsync(history)
    return out


# --------------------------------------------------------------------------- reading a copy back


def _problems_of(label: str, read: Callable[[], object]) -> list[str]:
    try:
        read()
    except Exception as exc:  # noqa: BLE001 - every failure means the same: this file cannot be restored
        return [f"{label}: {type(exc).__name__}: {exc}"[:200]]
    return []


def _check_file(path: Path, label: str) -> list[str]:
    if path.name == "state.json":
        return _problems_of(label, lambda: read_state(path))
    if path.suffix == ".parquet":
        return _problems_of(label, lambda: _read_parquet(path))
    if path.suffix == SEALED_SUFFIX:
        return _problems_of(label, lambda: _read_sealed(path))
    if _is_sqlite(path):
        return _problems_of(label, lambda: _check_sqlite(path))
    return []


def _check_directory(directory: Path, name: str) -> list[str]:
    """Read one unpacked ledger directory the way the fund does. Returns what is wrong with it."""
    problems: list[str] = []
    if (directory / _PENDING_TICK).is_dir():
        fund_only = set(FUND_FILES) - set(BOOK_FILES)
        is_fund = any((base / name).exists() for base in (directory, directory / _PENDING_TICK) for name in fund_only)
        # ``ledger.jsonl`` is the journal of the NMR hedge book, published the same way.
        files = FUND_FILES if is_fund else ("ledger.jsonl", *BOOK_FILES)
        problems += _problems_of(f"{name}/{_PENDING_TICK}", lambda: recover_tick(directory, files))
    for path in sorted(directory.iterdir()):
        problems += _check_file(path, f"{name}/{path.name}")
    return problems


def _read_sealed(path: Path) -> None:
    with _open_content(path, path.name) as stream:
        while stream.read(_CHUNK):
            pass


def _read_parquet(path: Path) -> int:
    with pq.ParquetFile(path) as frame:
        return sum(batch.num_rows for batch in frame.iter_batches())


def _check_sqlite(path: Path) -> None:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()
        if result is None or result[0] != "ok":
            raise ValueError(f"integrity_check: {result[0] if result else 'no result'}")
    finally:
        conn.close()


def _tick_times(directory: Path) -> list[int]:
    ticks = directory / "ticks.parquet"
    if not ticks.is_file():
        return []
    with pq.ParquetFile(ticks) as frame:
        return [int(ms) for ms in frame.read(columns=["tick_ms"]).column("tick_ms").to_pylist() if ms is not None]


def _read_fund(directory: Path) -> dict[str, Any]:
    """What the copy says about the fund: enough to see that it is the right fund and how old it is."""
    state = read_state(directory / "state.json")
    if state is None:
        raise ValueError("state.json is missing")
    equity = state.get("net_equity_usd", state.get("equity_usd"))
    ticks = directory / "ticks.parquet"
    return {
        "equity_usd": equity,
        "last_tick_ms": state.get("last_tick_ms"),
        "ticks": _read_parquet(ticks) if ticks.is_file() else 0,
    }


def _longest_lost_history(times: list[int], older: dict[str, dict[str, Any]]) -> tuple[str | None, int, int]:
    """The longest history of the ``older`` copies that is not all in ``times``: its copy, its ticks, how many are left.

    Counted up to the last tick of the older copy: new ticks must not make up for lost ones.
    """
    lost: list[tuple[int, str, int]] = []
    for name, fund in older.items():
        had, last_ms = int(fund["ticks"]), int(fund.get("last_tick_ms") or 0)
        left = sum(ms <= last_ms for ms in times) if last_ms else len(times)
        if left < had:
            lost.append((had, name, left))
    if not lost:
        return None, 0, 0
    had, name, left = max(lost)
    return name, had, left


def verify_archive(
    archive: Path, *, history: Path | None = None, scratch: Path | None = None, min_free_bytes: int = 0,
    older: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unpack ``archive`` directory by directory into a temporary place and read every ledger back.

    Raises ``BackupError`` when the archive itself is damaged. ``problems`` lists ledgers that were copied
    faithfully but cannot be read, which means the live file is damaged too, and what the copy was missing from the
    start (its manifest says so). ``lost_history`` names the longest of the
    ``older`` copies (see ``_fund_histories``) whose fund history is not in this one any more. ``shared`` are the files
    that come from ``history``, by default the store next to the archive. What is missing or damaged there is a problem
    and not in ``files``: the rest of the copy can still be restored.
    """
    manifest = read_json_safe(_sidecar(archive)) or {}
    expected = manifest.get("files")
    problems: list[str] = []
    seen: dict[str, dict[str, Any]] = {}
    fund: dict[str, Any] | None = None
    times: list[int] = []
    with tempfile.TemporaryDirectory(prefix="hl_backup_check_", dir=scratch) as tmp:
        root = Path(tmp)

        def _finish(directory: Path) -> None:
            nonlocal fund, times
            problems.extend(_check_directory(root / directory, directory.as_posix()))
            if directory.as_posix() == PRIMARY_DIR:
                try:
                    fund = _read_fund(root / directory)
                    times = _tick_times(root / directory) if older else []
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"fund state cannot be read: {type(exc).__name__}: {exc}"[:200])
            shutil.rmtree(root / directory, ignore_errors=True)
            root.mkdir(exist_ok=True)  # the files at the top of the data directory are a directory of their own

        current: Path | None = None
        try:
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar:
                    if not member.isreg():
                        raise BackupError(f"{archive.name}: unexpected entry {member.name!r}")
                    parent = Path(member.name).parent
                    directory = parent.parent if parent.name == _PENDING_TICK else parent
                    if current is not None and directory != current:
                        _finish(current)
                    current = directory
                    _require_space(root, member.size, min_free_bytes)
                    tar.extract(member, root, filter="data")
                    path = root / member.name
                    seen[member.name] = {"bytes": path.stat().st_size, "sha256": _digest(path)}
        except (tarfile.TarError, zlib.error, EOFError, OSError) as exc:
            raise BackupError(f"{archive.name} is damaged: {type(exc).__name__}: {exc}") from exc
        if current is not None:
            _finish(current)
    listed, store = _shared_files(archive, manifest), history or archive.parent / HISTORY_DIR
    shared = {name: info for name, info in sorted(listed.items()) if _is_intact(store / info["sha256"])}
    seen |= shared
    if lost := [name for name in sorted(listed) if name not in shared]:
        problems.append(f"{len(lost)} files missing or damaged in {HISTORY_DIR}/ next to the archive: {', '.join(lost[:5])}")
    if isinstance(expected, dict):
        changed = sorted(name for name in {*expected, *seen}.difference(lost) if expected.get(name) != seen.get(name))
        if changed:
            raise BackupError(f"{archive.name} does not match its checksums: {', '.join(changed[:5])}")
    lost_history, had, left = _longest_lost_history(times, older or {})
    if lost_history and fund is None:
        problems.append(f"the fund is gone from the data directory, {lost_history} still has it")
    elif lost_history:
        problems.append(f"the fund history shrank from {had} to {left} ticks since {lost_history}")
    # What was already missing when the copy was made: the files that are there cannot show it.
    if not isinstance(expected, dict):
        problems.append(f"no {_sidecar(archive).name} next to the archive: it says what the copy was missing from the start")
    recorded = manifest.get("problems")
    problems.extend(str(p) for p in (recorded if isinstance(recorded, list) else []) if str(p) not in problems)
    return {
        "files": seen,
        "shared": list(shared),
        "fund": fund,
        "problems": problems,
        "lost_history": lost_history,
        "checksums_known": isinstance(expected, dict),
    }


# --------------------------------------------------------------------------- the backup directory


def _sidecar(archive: Path) -> Path:
    return archive.with_name(archive.name.removesuffix(".tar.gz") + ".json")


def _shared_files(archive: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The files of a copy that lie in the history store, by name. A copy made before the store has none.

    ``BackupError`` when the list names something this build does not keep there: a newer build made the copy.
    """
    files, out = manifest.get("files") or {}, {}
    for name in manifest.get("shared") or []:
        info = files.get(name) or {}
        # Both become paths.
        known = _WRITE_ONCE.fullmatch(str(name)) and _SHA256.fullmatch(str(info.get("sha256")))
        if not known or not isinstance(info.get("bytes"), int):
            raise BackupError(f"{_sidecar(archive).name}: unexpected history file {name!r}")
        out[name] = info
    return out


def _shared_by_copy(info: dict[Path, dict[str, Any]]) -> dict[Path, dict[str, dict[str, Any]]]:
    """``_shared_files`` of each copy, but not of a copy whose list this build does not know."""
    out: dict[Path, dict[str, dict[str, Any]]] = {}
    for archive, manifest in info.items():
        try:
            out[archive] = _shared_files(archive, manifest)
        except (BackupError, AttributeError, TypeError) as exc:
            logger.warning("backup keeps %s and all of %s/: %s", archive.name, HISTORY_DIR, exc)
    return out


def _copies_bytes(archives: Iterable[Path], shared: dict[Path, dict[str, dict[str, Any]]]) -> int:
    """Disk space of these copies: what they share counts once."""
    kept = list(archives)
    stored = {f["sha256"]: int(f["bytes"]) for archive in kept for f in shared.get(archive, {}).values()}
    return sum(a.stat().st_size for a in kept) + sum(stored.values())


def _lost_for_good(shared: dict[Path, dict[str, dict[str, Any]]], history: Path, *, checked: set[str]) -> list[str]:
    """History files of the older copies that are missing or damaged and that no live file can replace any more.

    Usually there are none to read: the data directory still has everything the older copies list (``checked``).
    """
    others = {f["sha256"]: name for files in shared.values() for name, f in files.items() if f["sha256"] not in checked}
    lost = {digest: name for digest, name in others.items() if not _is_intact(history / digest)}
    if not lost:
        return []
    copies = sorted(a.name for a, files in shared.items() if any(f["sha256"] in lost for f in files.values()))
    return [
        f"the new copy is complete, but {len(copies)} older ones cannot be restored in full ({', '.join(copies[:3])}): missing or "
        f"damaged in {HISTORY_DIR}/ and gone from the data directory: {', '.join(sorted(lost.values())[:5])}"
    ]


def list_archives(backup_dir: Path) -> list[Path]:
    """Archives, newest first."""
    found = (p for p in backup_dir.glob("hl_data_*.tar.gz") if _ARCHIVE_NAME.fullmatch(p.name))
    return sorted(found, key=lambda p: p.name, reverse=True)


def _is_complete(archive: Path) -> bool:
    return (read_json_safe(_sidecar(archive)) or {}).get("status") == "ok"


def _fund_histories(backup_dir: Path) -> dict[str, dict[str, Any]]:
    """The fund by archive name, as every good copy has it: what the next copy must still contain.

    Not only the newest one: a wiped or reset data volume copies cleanly too, and next to that copy the following
    one would look fine while rotation drops the good ones. Copies made after a loss do not count (a restore drops
    their ticks), nor do copies whose loss an operator accepted.
    """
    accepted = str((read_json_safe(backup_dir / _ACCEPTED_FILE) or {}).get("archive") or "")
    out: dict[str, dict[str, Any]] = {}
    for archive in list_archives(backup_dir):
        info = read_json_safe(_sidecar(archive)) or {}
        fund = info.get("fund")
        if archive.name > accepted and not info.get("lost_history") and isinstance(fund, dict) and fund.get("ticks"):
            out[archive.name] = fund
    return out


def _stamp(archive: Path) -> datetime:
    return datetime.strptime(archive.name, "hl_data_%Y%m%d_%H%M%S.tar.gz").replace(tzinfo=timezone.utc)


def _drop_unlisted_history(backup_dir: Path, info: dict[Path, dict[str, Any]], shared: dict[Path, dict[str, Any]]) -> None:
    """Remove the history files that none of these copies lists. ``info`` is what is known of every copy there is."""
    if not all(known.get("status") and archive in shared for archive, known in info.items()):
        return  # without its list, a copy may need any of them
    needed = {f["sha256"] for archive in info for f in shared[archive].values()}
    for name in _names(backup_dir / HISTORY_DIR):
        if _SHA256.fullmatch(name) and name not in needed:
            (backup_dir / HISTORY_DIR / name).unlink()


@contextmanager
def _nothing_left_of_a_rejected_copy(backup_dir: Path) -> Iterator[None]:
    """A copy that was refused has already put its new files into the history store: they would stay for good."""
    try:
        yield
    except Exception:
        info = {a: read_json_safe(_sidecar(a)) or {} for a in list_archives(backup_dir)}
        _drop_unlisted_history(backup_dir, info, _shared_by_copy(info))
        raise


def prune_archives(backup_dir: Path, *, max_total_bytes: int) -> list[str]:
    """Keep one copy a day for a week and one a week for a month, within ``max_total_bytes``.

    A complete copy beats a partial one of the same day or week. The newest copy and the newest complete copy always
    stay, and so do the copy whose fund history the newest one lacks and the copy with the longest history until then.
    History files that no remaining copy lists go too. A copy with a list this build does not know stays with all of
    the history until a newer build rotates it.
    """
    archives = list_archives(backup_dir)
    # Read once: a copy whose list cannot be read must not look like one that needs no history.
    info = {a: read_json_safe(_sidecar(a)) or {} for a in archives}
    complete = {a for a in archives if info[a].get("status") == "ok"}
    keep: set[Path] = set()
    for bucket, count in (("%Y-%m-%d", DAILY_KEEP), ("%G-%V", WEEKLY_KEEP)):
        best: dict[str, Path] = {}
        for archive in archives:  # newest first
            key = _stamp(archive).strftime(bucket)
            if key not in best or (archive in complete and best[key] not in complete):
                best[key] = archive
        keep.update(best[key] for key in sorted(best, reverse=True)[:count])
    lost_history = next((info[a].get("lost_history") for a in archives[:1]), None)
    protected = {*archives[:1], *[a for a in archives if a in complete][:1]}
    if lost_history:
        protected.update(a for a in archives if a.name == lost_history)
        # A second loss while the first one is still open: the copies in between have more ticks than that one.
        protected.add(max(archives, key=lambda a: int((info[a].get("fund") or {}).get("ticks") or 0)))
    shared = _shared_by_copy(info)
    protected.update(a for a in archives if a not in shared)
    keep |= protected
    for archive in sorted(keep - protected):  # oldest first
        if _copies_bytes(keep, shared) <= max_total_bytes:
            break
        keep.remove(archive)
    pruned = [a for a in archives if a not in keep]
    for archive in pruned:
        archive.unlink(missing_ok=True)
        _sidecar(archive).unlink(missing_ok=True)
    _drop_unlisted_history(backup_dir, {a: info[a] for a in keep}, shared)
    return [a.name for a in pruned]


@contextmanager
def _writable(backup_dir: Path) -> Iterator[None]:
    """One backup at a time. Between runs the directory is read-only, so a stray cleanup in another job of the
    same container cannot remove or overwrite the copies."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(backup_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BackupError(f"another backup is writing to {backup_dir}") from exc
        _chmod(backup_dir, 0o700)
        try:
            yield
        finally:
            _chmod(backup_dir, 0o500)
    finally:
        os.close(fd)


def _chmod(backup_dir: Path, mode: int) -> None:
    for path in filter(Path.is_dir, (backup_dir, backup_dir / HISTORY_DIR)):
        try:
            path.chmod(mode)
        except PermissionError:  # a directory owned by someone else but writable for us still works
            logger.warning("cannot change the mode of %s", path)


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _largest_directories(files: dict[str, dict[str, Any]], count: int = 5) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for name, info in files.items():
        top = name.split("/", 1)[0] if "/" in name else "."
        sizes[top] = sizes.get(top, 0) + int(info["bytes"])
    return dict(sorted(sizes.items(), key=lambda item: -item[1])[:count])


def create_data_backup(
    data_root: Path,
    backup_dir: Path,
    *,
    max_total_bytes: int,
    min_free_bytes: int,
    now_utc: datetime | None = None,
    accept_history_loss: bool = False,
) -> dict[str, Any]:
    """Write, verify and publish ``hl_data_<stamp>.tar.gz``, then rotate the older copies.

    Status ``partial`` means the archive exists but something is missing or unreadable (see ``problems``).
    ``accept_history_loss`` is the operator's word that the fund was reset on purpose: the older copies rotate out.
    """
    root, dest = Path(data_root).resolve(), Path(backup_dir).resolve()
    if dest == root or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise BackupError(f"the backup directory {dest} must be outside the data directory {root}")
    if not root.is_dir():
        raise BackupError(f"no data directory at {root}")
    now = now_utc or datetime.now(tz=timezone.utc)
    final = dest / f"hl_data_{now.strftime('%Y%m%d_%H%M%S')}.tar.gz"
    started = time.monotonic()
    with _writable(dest):
        for stale in dest.glob(f"{_WORK_PREFIX}*"):  # left by a killed run; we hold the only writer lock
            shutil.rmtree(stale, ignore_errors=True)
        if accept_history_loss and (kept := list_archives(dest)):
            write_json_atomic(dest / _ACCEPTED_FILE, {"archive": kept[0].name, "at_ms": int(now.timestamp() * 1000)})
        with _nothing_left_of_a_rejected_copy(dest), tempfile.TemporaryDirectory(prefix=_WORK_PREFIX, dir=dest) as tmp:
            archive = Path(tmp) / final.name
            history = dest / HISTORY_DIR
            copy = _write_archive(root, archive, history=history, max_bytes=max_total_bytes, min_free_bytes=min_free_bytes)
            listed = {"files": copy.files, "shared": sorted(copy.shared)}
            write_json_atomic(_sidecar(archive), listed)
            older = _fund_histories(dest)
            check = verify_archive(archive, history=history, scratch=Path(tmp), min_free_bytes=min_free_bytes, older=older)
            problems = [
                *(f"not copied: {name}" for name in copy.skipped),
                *(f"kept changing while it was copied, its files may be of different ticks: {name}" for name in copy.unsettled),
                *(f"kept out, contains a secret of the worker: {name}" for name in copy.leaking),
                *check["problems"],
            ]
            report: dict[str, Any] = {
                "status": "partial" if problems else "ok",
                "archive": final.name,
                "created_at_ms": int(now.timestamp() * 1000),
                "created_at_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "files_count": len(copy.files),
                "bytes": archive.stat().st_size,
                "source_bytes": sum(int(info["bytes"]) for info in copy.files.values()),
                "history_files": len(copy.shared),
                "history_bytes": sum(int(copy.files[name]["bytes"]) for name in copy.shared),
                "largest_directories": _largest_directories(copy.files),
                "fund": check["fund"],
                "problems": problems,
                "lost_history": check["lost_history"],
                "withheld": copy.withheld,
                "unsettled": copy.unsettled,
            }
            write_json_atomic(_sidecar(archive), {**report, **listed})
            for path, target in ((_sidecar(archive), _sidecar(final)), (archive, final)):
                path.chmod(0o400)
                _fsync(path)
                os.replace(path, target)
            _fsync(dest)
        report["pruned"] = prune_archives(dest, max_total_bytes=max_total_bytes)
        kept = list_archives(dest)
        report["copies_kept"] = len(kept)
        shared = _shared_by_copy({a: read_json_safe(_sidecar(a)) or {} for a in kept})
        report["copies_bytes"] = _copies_bytes(kept, shared)
        # Not in the new copy's own list of problems: it is as good as any.
        checked = {copy.files[name]["sha256"] for name in copy.shared}
        report["problems"] = [*problems, *_lost_for_good(shared, history, checked=checked)]
        report["free_bytes"] = shutil.disk_usage(dest).free
    report["duration_s"] = round(time.monotonic() - started, 1)
    return report


def restore_archive(archive: Path, target: Path, *, allow_partial: bool = False) -> dict[str, Any]:
    """Verify ``archive`` and unpack it into ``target``, which must not contain any file.

    An incomplete copy, or one without the ``.json`` that says whether it is complete, is refused unless the operator
    accepts it with ``allow_partial``: the fund would start with a book missing or torn.
    """
    if target.exists() and any(p.is_file() or p.is_symlink() for p in target.rglob("*")):
        raise BackupError(f"{target} is not empty: restore into a new directory and swap it in afterwards")
    check = verify_archive(archive)
    if check["problems"] and not allow_partial:
        raise BackupError(
            f"{archive.name} is incomplete ({'; '.join(check['problems'][:5])}): choose another copy with --archive, "
            "or restore what it has with --allow-partial"
        )
    target.mkdir(parents=True, exist_ok=True)
    _require_space(target, sum(int(info["bytes"]) for info in check["files"].values()), 0)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target, filter="data")
    for name in check["shared"]:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive.parent / HISTORY_DIR / check["files"][name]["sha256"], target / name)
    return check


def newest_archive(backup_dir: Path) -> Path:
    """The newest complete copy, or the newest partial one when there is no complete copy."""
    archives = list_archives(backup_dir)
    if not archives:
        raise BackupError(f"no backup in {backup_dir}")
    return next((a for a in archives if _is_complete(a)), archives[0])


def write_status(data_root: Path, report: dict[str, Any]) -> None:
    """Publish the last complete copy for the API. A partial one leaves the file alone, so it goes stale."""
    if report["status"] == "ok":
        write_json_atomic(Path(data_root) / STATUS_FILE, report)
