#!/usr/bin/env python3
"""Prepare an anonymized, upload-ready Kaggle Dataset bundle for QuantAllocBench v2.0."""

from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path
import shutil
import sys

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from quant_alloc_bench.dataset import build_counterfactual_pairs, build_track_a, build_track_b  # noqa: E402
from quant_alloc_bench.run_llm_pilot import format_markdown_report, run_pilot  # noqa: E402
from quant_alloc_bench.schemas import FundStatePacket, assert_anonymized_clean  # noqa: E402
from quant_alloc_bench.scoring import render_html_leaderboard  # noqa: E402


def _recorded_episodes(root: Path) -> list[Path]:
    """Every episode under its plain name. The desk compresses closed days one by one (``<ts>.json.xz``), also right now:
    one scan sees each episode in one form or the other, two scans could miss it in both."""
    names = {p.with_name(p.name.removesuffix(".xz")) for p in root.rglob("*.json*") if not p.name.startswith(".")}
    return sorted(p for p in names if p.suffix == ".json")


def _read_episode(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return lzma.decompress(path.with_name(f"{path.name}.xz").read_bytes())


def prepare_bundle(
    output_dir: Path,
    *,
    episodes_per_regime: int = 25,
    sequential_episodes: int = 12,
    counterfactual_pairs: int = 4,
    live_episodes_dir: Path | None = None,
    real_episodes_path: Path | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    track_a = build_track_a(episodes_per_regime=episodes_per_regime)
    track_b = build_track_b(count=sequential_episodes)
    track_c = build_counterfactual_pairs(pairs_per_type=counterfactual_pairs)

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

    track_c_path = output_dir / "track_c_counterfactuals.jsonl"
    with track_c_path.open("w", encoding="utf-8") as fh:
        for pair in track_c:
            assert_anonymized_clean(pair)
            fh.write(json.dumps(pair, ensure_ascii=True, separators=(",", ":")) + "\n")

    real_count = 0
    if real_episodes_path is not None and real_episodes_path.is_file():
        dst = output_dir / "track_r_real_anonymized.jsonl"
        if real_episodes_path.resolve() != dst.resolve():
            shutil.copy2(real_episodes_path, dst)
        with dst.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    assert_anonymized_clean(json.loads(line))
                    real_count += 1

    live_count = 0
    if live_episodes_dir is not None and live_episodes_dir.is_dir():
        live_out = output_dir / "live_recorded_packets.jsonl"
        with live_out.open("w", encoding="utf-8") as fh:
            for path in _recorded_episodes(live_episodes_dir):
                doc = json.loads(_read_episode(path))
                anon = doc.get("anonymized_packet") if isinstance(doc, dict) else None
                if isinstance(anon, dict):
                    pkt = FundStatePacket.model_validate(anon)
                    assert_anonymized_clean(pkt)
                    fh.write(pkt.model_dump_json() + "\n")
                    live_count += 1

    meta_src = BENCH_ROOT / "dataset-metadata.json"
    if meta_src.is_file():
        shutil.copy2(meta_src, output_dir / "dataset-metadata.json")

    report = run_pilot(
        episodes_per_regime=episodes_per_regime,
        sequential_episodes=sequential_episodes,
        include_counterfactuals=True,
        counterfactual_pairs_per_type=counterfactual_pairs,
        real_episodes_path=output_dir / "track_r_real_anonymized.jsonl" if real_count else None,
    )
    (output_dir / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "pilot_report.md").write_text(format_markdown_report(report), encoding="utf-8")
    (output_dir / "leaderboard.html").write_text(render_html_leaderboard(report), encoding="utf-8")

    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "track_a_count": len(track_a),
        "track_b_count": len(track_b),
        "track_c_pairs": len(track_c),
        "track_r_real_count": real_count,
        "live_recorded_count": live_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build upload-ready Kaggle Dataset bundle for QuantAllocBench v2.0.")
    parser.add_argument("--output-dir", type=Path, default=Path("kaggle_bundle"))
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    parser.add_argument("--counterfactual-pairs", type=int, default=4)
    parser.add_argument("--live-episodes-dir", type=Path, default=None)
    parser.add_argument("--real-episodes", type=Path, default=None)
    args = parser.parse_args()

    result = prepare_bundle(
        args.output_dir,
        episodes_per_regime=args.episodes_per_regime,
        sequential_episodes=args.sequential_episodes,
        counterfactual_pairs=args.counterfactual_pairs,
        live_episodes_dir=args.live_episodes_dir,
        real_episodes_path=args.real_episodes,
    )
    print(json.dumps(result, indent=2))
    print(f"\nNext step: edit {args.output_dir}/dataset-metadata.json and run:\n  kaggle datasets version -p {args.output_dir} -m 'QuantAllocBench v2.0'")


if __name__ == "__main__":
    main()
