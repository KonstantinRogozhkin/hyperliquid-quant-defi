#!/usr/bin/env python3
"""Export anonymized QuantAllocBench episodes (live-recorded + synthetic) to JSONL."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hl_quant.autopilot.ai_council.episodes import (  # noqa: E402
    build_diagnostic_episodes,
    build_sequential_episodes,
    load_recorded_anonymized_packets,
)
from hl_quant.autopilot.ai_council.packet import assert_anonymized_clean  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    output_dir: Path = typer.Option(ROOT / "data" / "quant_alloc_bench_export", "--output-dir"),
    episodes_dir: Path = typer.Option(ROOT / "data" / "paper" / "hl_ai_council" / "episodes", "--episodes-dir"),
    episodes_per_regime: int = typer.Option(25, "--episodes-per-regime"),
    sequential_count: int = typer.Option(12, "--sequential-count"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    diag = build_diagnostic_episodes(episodes_per_regime=episodes_per_regime)
    seq = build_sequential_episodes(count=sequential_count)
    recorded = load_recorded_anonymized_packets(episodes_dir)

    diag_path = output_dir / "track_a_diagnostic.jsonl"
    with diag_path.open("w", encoding="utf-8") as fh:
        for ep in diag:
            row = ep.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")

    seq_path = output_dir / "track_b_sequential.jsonl"
    with seq_path.open("w", encoding="utf-8") as fh:
        for ep in seq:
            row = ep.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")

    rec_path = output_dir / "live_recorded_packets.jsonl"
    with rec_path.open("w", encoding="utf-8") as fh:
        for pkt in recorded:
            row = pkt.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")

    typer.echo(
        json.dumps(
            {
                "status": "ok",
                "track_a_count": len(diag),
                "track_b_count": len(seq),
                "live_recorded_count": len(recorded),
                "output_dir": str(output_dir),
            }
        )
    )


if __name__ == "__main__":
    app()
