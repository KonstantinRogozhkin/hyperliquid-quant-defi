"""Thin CLI wrapper: run one isolated 4h forward-paper OOS tick (0% capital)."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hl_quant.apps.forward_paper import run_forward_paper_ledger_tick  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Paper data root (e.g. data/paper)")
    args = parser.parse_args()
    state = run_forward_paper_ledger_tick(args.data_root, now_utc=datetime.now(timezone.utc))
    print(f"forward_paper ok: {len(state['candidates'])} candidates updated at {state['updated_at_utc']}")


if __name__ == "__main__":
    main()
