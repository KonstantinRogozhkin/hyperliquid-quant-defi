"""Keep a broken paper book from stopping the books the fund holds."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from hl_quant.portfolio.xs_netting import ACTIVE_V5_CORE_XS_SLEEVES


@contextmanager
def isolate_book(sleeve_id: str, failed: dict[str, str]) -> Iterator[None]:
    """A book the fund does not hold keeps its error to itself (``failed``); a book of the fund stops the batch."""
    try:
        yield
    except Exception as exc:
        if sleeve_id in ACTIVE_V5_CORE_XS_SLEEVES:
            raise
        failed[sleeve_id] = f"{type(exc).__name__}: {exc}"[:200]
