"""Which epoch a trade belongs to: the search by time gives what a scan of all epochs gives, without the scan."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import random
import sys
from types import FrameType
from typing import Any

import pandas as pd

from hl_quant.diagnostics.telemetry import deploy_epochs

HOUR = 3_600_000
START = 1_798_000_000_000


def _scan(segments: list[dict[str, Any]], t_ms: int, key: tuple[str, str]) -> int | None:
    """The rule written as a plain scan of every epoch (the code before the search by time)."""
    keys = [(s["build_sha"], s["config_hash"]) for s in segments]
    inside = [i for i, s in enumerate(segments) if s["start_ms"] <= t_ms <= s["end_ms"]]
    if inside:
        return ([i for i in inside if keys[i] == key] or inside)[-1]
    for i in range(1, len(segments)):
        if segments[i - 1]["end_ms"] < t_ms < segments[i]["start_ms"]:
            return i - 1 if keys[i] != key and keys[i - 1] == key else i
    same = [i for i, k in enumerate(keys) if k == key]
    if not same and (key == ("unknown", "unknown") or all(k == ("unknown", "unknown") for k in keys)):
        same = list(range(len(segments)))
    if not same:
        return None
    return min(same, key=lambda i: min(abs(t_ms - segments[i]["start_ms"]), abs(t_ms - segments[i]["end_ms"])))


def test_every_trade_goes_to_the_epoch_a_full_scan_finds() -> None:
    rng = random.Random(7)
    checked = 0
    for case in range(300):
        builds = ["unknown"] if case % 10 == 0 else ["a", "b", "c", "unknown"]
        # Few distinct times, so that epochs share ticks and touch each other.
        times = sorted(rng.randrange(5, 40) for _ in range(rng.randrange(1, 25)))
        segments: list[dict[str, Any]] = []
        for ms in times:
            key = (rng.choice(builds), "unknown" if len(builds) == 1 else rng.choice(["x", "unknown"]))
            if segments and (segments[-1]["build_sha"], segments[-1]["config_hash"]) == key:
                segments[-1]["end_ms"] = ms
            else:
                segments.append({"build_sha": key[0], "config_hash": key[1], "start_ms": ms, "end_ms": ms})
        find = deploy_epochs._segment_finder(segments)
        for t_ms in range(1, 45):
            for key in ((b, c) for b in (*builds, "gone") for c in ("x", "unknown")):
                want = _scan(segments, t_ms, key)
                assert find(t_ms, key) is (None if want is None else segments[want]), (case, t_ms, key)
                checked += 1
    assert checked > 50_000


def _lines_run(tmp_path: Path, deploys: int) -> int:
    """Lines of ``deploy_epochs.py`` executed for a book with ``deploys`` builds and four trades under each."""
    folder = tmp_path / str(deploys) / "hl_stat_arb_paper"
    folder.mkdir(parents=True)
    ticks = [{"ts_ms": START + h * HOUR, "equity_usd": 1e5 + h, "build_sha": f"sha{h // 4}"} for h in range(4 * deploys)]
    pd.DataFrame(ticks).to_parquet(folder / "ticks.parquet")
    trades = [{"ts_ms": t["ts_ms"] + 60_000, "action": "CLOSE", "fee_usd": 1.0, "build_sha": t["build_sha"]} for t in ticks]
    pd.DataFrame(trades).to_parquet(folder / "trades.parquet")
    lines = 0

    def _trace(frame: FrameType, event: str, _arg: object) -> Callable[..., Any] | None:
        nonlocal lines
        lines += event == "line"
        return _trace if frame.f_code.co_filename == deploy_epochs.__file__ else None

    before = sys.gettrace()
    sys.settrace(_trace)
    try:
        report = deploy_epochs.compute_deploy_epoch_comparison(tmp_path / str(deploys), min_epoch_hours=0.0)
    finally:
        sys.settrace(before)
    assert report["sleeves"]
    return lines


def test_work_grows_with_the_history_and_not_with_its_square(tmp_path: Path) -> None:
    small, large = _lines_run(tmp_path, 50), _lines_run(tmp_path, 200)
    assert large < 5 * small, (small, large)  # a scan of every epoch for every trade: about 8 times
