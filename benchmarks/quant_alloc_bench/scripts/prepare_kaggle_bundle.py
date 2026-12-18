#!/usr/bin/env python3
"""Prepare an anonymized, upload-ready Kaggle Dataset bundle for QuantAllocBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from quant_alloc_bench.dataset import build_track_a, build_track_b  # noqa: E402
from quant_alloc_bench.run_llm_pilot import format_markdown_report, run_pilot  # noqa: E402
from quant_alloc_bench.schemas import FundStatePacket, assert_anonymized_clean  # noqa: E402


def prepare_bundle(
    output_dir: Path,
    *,
    episodes_per_regime: int = 25,
    sequential_episodes: int = 12,
    live_episodes_dir: Path | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    track_a = build_track_a(episodes_per_regime=episodes_per_regime)
    track_b = build_track_b(count=sequential_episodes)

    track_a_path = output_dir / "track_a_diagnostic.jsonl"
    with track_a_path.open("w", encoding="utf-8") as fh:
        for ep in track_a:
            row = ep.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")

    track_b_path = output_dir / "track_b_sequential.jsonl"
    with track_b_path.open("w", encoding="utf-8") as fh:
        for ep in track_b:
            row = ep.model_dump(mode="json")
            assert_anonymized_clean(row)
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")

    live_count = 0
    if live_episodes_dir is not None and live_episodes_dir.is_dir():
        live_out = output_dir / "live_recorded_packets.jsonl"
        with live_out.open("w", encoding="utf-8") as fh:
            for path in sorted(live_episodes_dir.rglob("*.json")):
                doc = json.loads(path.read_text(encoding="utf-8"))
                anon = doc.get("anonymized_packet") if isinstance(doc, dict) else None
                if isinstance(anon, dict):
                    pkt = FundStatePacket.model_validate(anon)
                    assert_anonymized_clean(pkt)
                    fh.write(pkt.model_dump_json() + "\n")
                    live_count += 1

    meta_src = BENCH_ROOT / "dataset-metadata.json"
    if meta_src.is_file():
        shutil.copy2(meta_src, output_dir / "dataset-metadata.json")

    report = run_pilot(episodes_per_regime=episodes_per_regime, sequential_episodes=sequential_episodes)
    (output_dir / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "pilot_report.md").write_text(format_markdown_report(report), encoding="utf-8")

    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "track_a_count": len(track_a),
        "track_b_count": len(track_b),
        "live_recorded_count": live_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build upload-ready Kaggle Dataset bundle for QuantAllocBench.")
    parser.add_argument("--output-dir", type=Path, default=Path("kaggle_bundle"))
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    parser.add_argument("--live-episodes-dir", type=Path, default=None)
    args = parser.parse_args()

    result = prepare_bundle(
        args.output_dir,
        episodes_per_regime=args.episodes_per_regime,
        sequential_episodes=args.sequential_episodes,
        live_episodes_dir=args.live_episodes_dir,
    )
    print(json.dumps(result, indent=2))
    print(f"\nNext step: edit {args.output_dir}/dataset-metadata.json and run:\n  kaggle datasets create -p {args.output_dir}")


if __name__ == "__main__":
    main()
