"""Keep V6 research and public quote failures independent from the fund job."""

from pathlib import Path
from typing import Any


def update_research_books(root: Path, market: dict[str, Any], ts_ms: int) -> None:
    from hl_quant.autopilot.config import logger

    try:
        from hl_quant.apps.v6_signals import advance_inputs

        advance_inputs(root, market, ts_ms)
    except Exception as exc:  # noqa: BLE001 - isolated inputs cannot fail another portfolio's tick
        logger.warning("V6 research inputs unavailable (%s)", type(exc).__name__)
