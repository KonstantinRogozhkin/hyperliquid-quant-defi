"""Read-only V6 views. Missing research inputs never fall back to the original child."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import PORTFOLIOS_DIR
from hl_quant.common.v6_books import BASIS, BOOKS, VR


def _freeze_book(root: Path, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        paths = [root / name for name in ("state.json", "ticks.parquet", "trades.parquet")]
        before = {p: p.stat() for p in paths if p.is_file()}
        for path in before:
            shutil.copy2(path, tmp)
        if any(
            path.exists() != (path in before)
            or (
                path in before
                and (path.stat().st_ino, path.stat().st_mtime_ns) != (before[path].st_ino, before[path].st_mtime_ns)
            )
            for path in paths
        ):
            raise RuntimeError("V6 input changed during snapshot")
        Path(tmp).rename(target)


@contextmanager
def arm_inputs(root: Path, frozen: Path, pid: str) -> Iterator[Path]:
    books = BOOKS.get(pid)
    if not books:
        yield frozen
        return
    if root == frozen:
        raise ValueError("V6 requires private inputs")
    base = root / PORTFOLIOS_DIR
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base, prefix=".v6-view-") as tmp:
        view = Path(tmp)
        for path in frozen.iterdir():
            if path.name not in {PORTFOLIOS_DIR, ".v6-inputs"} and path.name.removeprefix("hl_") not in books:
                (view / path.name).symlink_to(path.absolute())
        for key, rel in books.items():
            src = frozen / ".v6-inputs" / rel.name
            _freeze_book(root / rel, src)
            (view / f"hl_{key}").symlink_to(src.absolute())
        yield view


def prepare_sleeves(
    view: Path, pid: str, now_ms: int, sleeves: dict[str, Any], portfolio: dict[str, Any]
) -> dict[str, Any]:
    if as_int(portfolio.get("last_tick_ms")) >= now_ms:
        return sleeves  # The runner will skip it. Child books may have advanced since that tick.
    for key in BOOKS[pid]:
        state = read_json_safe(view / f"hl_{key}/state.json") or {}
        age = now_ms - as_int(state.get("last_tick_ms"))
        ready = 0 <= age <= 3 * 3_600_000 and as_float(state.get("equity_usd")) > 0
        if not ready and as_float((portfolio.get("sleeve_allocations_usd") or {}).get(key)) > 0:
            raise ValueError(f"Missing or stale funded V6 input {key}")
        if key == BASIS:
            if pid == "v6_multi_alpha":
                earned = as_float(state.get("cum_basis_pnl_usd")) + as_float(state.get("cum_funding_usd"))
                ready &= as_int(state.get("closed_pairs_count")) >= 30 and earned > 2 * as_float(
                    state.get("cum_costs_usd")
                )
        elif key != VR:
            ready &= state.get("admitted") is True and bool(state.get("positions"))
        if not ready and key in sleeves:
            sleeves[key]["active"] = False
    return sleeves
