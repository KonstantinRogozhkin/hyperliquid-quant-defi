"""Collect public, timestamped market data into a new directory. No credentials required."""
import argparse
import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hl_quant.data.flow_capture import capture  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", default=600, type=int)
    parser.add_argument("--bar-ms", default=5000, type=int)
    parser.add_argument("--bars-only", action="store_true", help="No raw ticks, up to 6h with bars >=5s")
    args = parser.parse_args()
    asyncio.run(capture(args.out, args.seconds, args.bar_ms, bars_only=args.bars_only))
