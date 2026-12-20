#!/usr/bin/env python3
"""Print six isolated event studies as JSON. No network, registry or ledger access.

Input parquet bars are available at ts_ms, with no backfill. Flow rows contain
coin, ts_ms, venue (HL plus two external venues), close, buy_usd, sell_usd.
External sides refer to takers. Events contain coin, ts_ms, close (HL),
open_interest (native), liq_buy_usd, liq_sell_usd (forced trade sides).
Only use zeroes for confirmed absence. Missing intervals should be omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hl_quant.alpha.flow_research import study_bars, study_sweeps  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=Path("data/paper/hl_micro_daytime_utc"))
    parser.add_argument("--flow", type=Path)
    parser.add_argument("--bar-ms", type=int, default=5000)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--event-bar-ms", type=int, default=60_000)
    parser.add_argument(
        "--sweep-hold-ms", type=int, default=5000, help="Default 5s smoke. 300000 to 1800000 for 5–30m."
    )
    parser.add_argument("--event-hold-bars", type=int, default=3, help="Default 3 bars. 30 to 240 for 30m–4h at 1m.")
    parser.add_argument("--flow-hold-bars", type=int, default=3)
    args = parser.parse_args()
    books, trades = (args.recording / f"{name}.parquet" for name in ("l2_ticks", "trades"))
    report = {
        **study_sweeps(
            pd.read_parquet(books) if books.exists() else None,
            pd.read_parquet(trades) if trades.exists() else None,
            hold_ms=args.sweep_hold_ms,
        ),
        **study_bars(
            pd.read_parquet(args.events) if args.events else None,
            flow=False,
            bar_ms=args.event_bar_ms,
            hold_bars=args.event_hold_bars,
        ),
        **study_bars(
            pd.read_parquet(args.flow) if args.flow else None,
            flow=True,
            bar_ms=args.bar_ms,
            hold_bars=args.flow_hold_bars,
        ),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
