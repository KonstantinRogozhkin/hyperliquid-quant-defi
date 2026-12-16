#!/usr/bin/env python3
"""Relabel legacy XS paper trims in trades.parquet so the log replays to state.json positions.

Dry-run by default: prints the reconciliation before and after the repair. ``--apply`` rewrites
``trades.parquet`` under the paper ledger lock after saving ``trades.parquet.bak-<ts_ms>``, and
only when the repaired log reconciles with the held positions.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.xsec.ledger_replay import reconcile_positions, repair_legacy_resize_rows  # noqa: E402
from hl_quant.storage.paper_ledger import paper_ledger_lock  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _repair(state_dir: Path, *, apply: bool) -> dict[str, object]:
    trades_path = state_dir / "trades.parquet"
    rows = [{str(k): v for k, v in r.items()} for r in pd.read_parquet(trades_path).to_dict("records")]
    positions = json.loads((state_dir / "state.json").read_text(encoding="utf-8")).get("positions") or {}
    before = reconcile_positions(rows, positions)
    fixed, report = repair_legacy_resize_rows(rows, positions)
    after = reconcile_positions(fixed, positions)
    changed = report.relabelled_by_fees + report.inferred
    out: dict[str, object] = {
        "state_dir": str(state_dir),
        "rows": len(rows),
        "relabelled_by_fees": report.relabelled_by_fees,
        "inferred": report.inferred,
        "unresolved": report.unresolved,
        "mismatches_before": [m.coin for m in before],
        "mismatches_after": [m.coin for m in after],
        "applied": False,
    }
    if apply and changed and not after:
        backup = trades_path.with_name(f"trades.parquet.bak-{int(time.time() * 1000)}")
        shutil.copy2(trades_path, backup)
        tmp = trades_path.with_suffix(".tmp.parquet")
        pd.DataFrame(fixed).to_parquet(tmp, index=False)
        tmp.replace(trades_path)
        out.update(applied=True, backup=str(backup))
    return out


@app.command()
def main(
    state_dir: list[Path] = typer.Option(..., help="XS paper ledger directory (repeatable)"),
    apply: bool = typer.Option(False, "--apply/--dry-run", help="Rewrite trades.parquet (default: dry-run)"),
) -> None:
    for directory in state_dir:
        with paper_ledger_lock(directory, legacy_lock=True):
            typer.echo(json.dumps(_repair(directory, apply=apply), indent=2, default=str))


if __name__ == "__main__":
    app()
