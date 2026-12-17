"""Golden snapshot of every payload built from the paper books' open positions.

``/api/v1/portfolios`` and ``/api/v1/portfolios/live`` reduce each book's position rows to one
shared schema, and ``/api/v1/strategies/{id}`` returns the raw rows themselves. All three are
pinned here on one data dir that holds a position-bearing artifact for every book on the compare
page: trimmed public rows of the running books (xs baskets, carry, Boros, metamodel, MM queue,
Crisis-CTA ledger, Autopilot sleeves) and writer-shaped rows for the books that were flat when the
fixture was recorded (stat-arb pairs, micro-alpha bounce and settlement legs, listing short,
Testnet risk probe), plus one virtual fund portfolio.

A refactoring of how positions are read must keep the snapshot identical: key order byte for
byte, numbers within a 1e-9 relative tolerance (Linux and macOS libm differ in the last ulp).

Regenerate only for an intentional payload change::

    POSITION_GOLDEN_UPDATE=1 .venv/bin/pytest -q -p no:xdist tests/invariants/test_position_contract_golden.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_portfolio_compare as pc
from hl_quant.autopilot.portfolios.spec import PortfolioSpec
from hl_quant.autopilot.risk_budget import PaperRiskPolicy
from hl_quant.hl_live_marks import LiveMarks, build_live_overlay
from hl_quant.hl_strategy_updates import read_strategy_positions

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "position_contract"
BOOKS = FIXTURE_DIR / "books.json"
GOLDEN = FIXTURE_DIR / "golden.json"
UPDATE = os.environ.get("POSITION_GOLDEN_UPDATE", "").strip() == "1"
REL_TOL = 1e-9


def _seed(root: Path) -> dict[str, Any]:
    doc = json.loads(BOOKS.read_text(encoding="utf-8"))
    for rel, body in doc["files"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
    for rel, records in doc["parquet"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_parquet(path, index=False)
    for rel, ms in doc["mtimes_ms"].items():
        os.utime(root / rel, (ms / 1000.0, ms / 1000.0))
    return doc


def _specs() -> list[PortfolioSpec]:
    return [
        PortfolioSpec(id="autopilot", name="Autopilot", runner="primary", allocator="evidence", policy=PaperRiskPolicy(),
                      description="The live fund."),
        PortfolioSpec(id="evidence", name="Evidence", runner="virtual", allocator="evidence", policy=PaperRiskPolicy(),
                      description="Evidence engine on the shared books."),
    ]


def _marks(doc: dict[str, Any]) -> LiveMarks:
    raw = doc["marks"]
    return LiveMarks(
        now_ms=int(raw["now_ms"]),
        snapshot_ts_ms=int(raw["snapshot_ts_ms"]),
        ws_connected=bool(raw["ws_connected"]),
        source=str(raw["source"]),
        book_mid={c: (float(v[0]), int(v[1])) for c, v in raw["book_mid"].items()},
        mids={c: float(v) for c, v in raw["mids"].items()},
    )


def build_payloads(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    doc = _seed(root)
    now_ms = int(doc["now_ms"])

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return datetime.fromtimestamp(now_ms / 1000.0, tz=tz or timezone.utc)

    monkeypatch.setattr(pc, "datetime", _FrozenDatetime)
    compare = pc.build_portfolio_compare_payload(root, analytics=doc["analytics"], now_ms=now_ms, portfolio_specs=_specs())
    live = build_live_overlay(root, compare, marks=_marks(doc), now_ms=now_ms)
    strategy_positions = {}
    for row in compare["portfolios"]:
        pid = row["id"]
        if pid.startswith(pc.VIRTUAL_PREFIX):
            continue
        rows, _state, ladder = read_strategy_positions(root, pid)
        strategy_positions[pid] = {"positions": rows, "liquidity_ladder": ladder}
    return {"portfolios": compare, "portfolios_live": live, "strategy_positions": strategy_positions}


def first_mismatch(got: Any, want: Any, path: str = "$") -> str | None:
    """First structural difference: key order, types, lengths, or a number beyond ``REL_TOL``."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return f"{path}: expected object, got {type(got).__name__}"
        if list(got) != list(want):
            return f"{path}: keys {list(got)} != {list(want)}"
        for key in want:
            diff = first_mismatch(got[key], want[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return f"{path}: expected list of {len(want)}, got {got!r:.200}"
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            diff = first_mismatch(g, w, f"{path}[{i}]")
            if diff:
                return diff
        return None
    if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        if type(got) is not type(want) or not math.isclose(got, want, rel_tol=REL_TOL, abs_tol=0.0):
            return f"{path}: {got!r} != {want!r}"
        return None
    if type(got) is not type(want) or got != want:
        return f"{path}: {got!r} != {want!r}"
    return None


def test_position_payloads_match_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    got = json.loads(json.dumps(build_payloads(tmp_path, monkeypatch)))
    rendered = json.dumps(got, indent=1, ensure_ascii=False) + "\n"
    if UPDATE or not GOLDEN.exists():
        GOLDEN.write_text(rendered, encoding="utf-8")
        pytest.skip("golden written")
    want_text = GOLDEN.read_text(encoding="utf-8")
    if rendered == want_text:
        return
    diff = first_mismatch(got, json.loads(want_text))
    assert diff is None, f"position payloads drifted from {GOLDEN.name}: {diff}"


def test_fixture_covers_every_book_on_the_compare_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = build_payloads(tmp_path, monkeypatch)
    by_id = {p["id"]: p for p in payloads["portfolios"]["portfolios"]}
    empty = sorted(pid for pid, row in by_id.items() if not row["positions"])
    assert not empty, f"books without positions in the fixture: {empty}"
    live = payloads["portfolios_live"]["portfolios"]
    assert any(p["live"] for p in live["xs_funding_vr_paper"]["positions"])
    assert live["crisis_cta"]["pnl_basis"] in {"live", "partial"}
