from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

from hl_quant.alpha.carry.spot_perp.models import (
    BorrowQuote,
    SpotPerpOpportunity,
    SpotPerpPaperConfig,
    SpotPerpScanSnapshot,
)
from hl_quant.data.borrow_rates_public import BorrowReserveState


@dataclass(frozen=True, slots=True)
class SpotTick:
    state_dir: Path
    state: dict[str, Any]
    ts_ms: int
    prev_ms: int
    prev_risk_ms: int
    obs_utc: str
    cfg: SpotPerpPaperConfig
    ticks_path: Path
    exit_only: bool
    squeeze_coins: set[str]
    entries_halted: bool = False


@dataclass(frozen=True, slots=True)
class SpotSources:
    http_client: httpx.Client | None
    book_fetcher: Callable[[str], object] | None
    hlp_summary: tuple[float, float] | None
    markets: list[dict[str, Any]] | None
    boros_rates: dict[str, dict[str, Any]] | None
    info_url: str
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None
    quote_alo: Callable[..., dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SpotMarket:
    scan: SpotPerpScanSnapshot
    by_base: dict[str, SpotPerpOpportunity]
    fh_cache: dict[str, list[float]]
    raw_m_hist_by_base: dict[str, list[float]]
    eff_data_root: Path
    eff_use_live_borrow: bool
    eff_borrow_reserves: Mapping[str, BorrowReserveState] | None
    tier0_apr_eff: float
    yield_stack_apr_eff: float
    ys_inputs: dict[str, Any]
    live_hlp_apr: float
    get_book: Callable[[str], object]
