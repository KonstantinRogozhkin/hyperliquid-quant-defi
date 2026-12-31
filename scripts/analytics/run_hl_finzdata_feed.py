"""Thin CLI wrapper: run one daily FinzData REST sync with immutable vintage archive."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hl_quant.data.finzdata_feed import run_finzdata_feed_sync  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Paper data root (e.g. data/paper)")
    parser.add_argument("--max-tickers", type=int, default=40, help="Max equity/ETF tickers to sync")
    parser.add_argument("--request-delay", type=float, default=1.05, help="Delay between REST calls in seconds")
    args = parser.parse_args()
    snap = run_finzdata_feed_sync(
        args.data_root,
        now_utc=datetime.now(timezone.utc),
        max_tickers=max(10, int(args.max_tickers)),
        request_delay_s=max(0.0, float(args.request_delay)),
    )
    print(
        f"finzdata_feed {snap.get('status')}: tickers={snap.get('tickers_fetched', 0)} "
        f"errors={snap.get('errors_count', 0)} vintage_written={snap.get('vintage_files_written', 0)} "
        f"at {snap.get('updated_at_utc')}"
    )
    if snap.get("status") == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
