from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.cex_dex.models import CexDexPaperConfig
from hl_quant.apps.cex_dex.margin_tiers import CexMarginTiers
from hl_quant.data.fx_usdt_usdc import UsdtUsdcFxQuote
from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote


@dataclass(frozen=True, slots=True)
class PairTick:
    state_dir: Path
    state: dict[str, Any]
    ts_ms: int
    prev_ms: int
    prev_risk_ms: int
    obs_utc: str
    cfg: CexDexPaperConfig
    ticks_path: Path
    snap_path: Path
    exit_only: bool
    eff_soft_persist_enabled: bool
    eff_soft_persist_hurdle_mult: float
    eff_soft_persist_scale: float


@dataclass(frozen=True, slots=True)
class PairMarket:
    http_client: httpx.Client | None
    hl_quotes: dict[str, cds.DexMarketQuote] | None
    active_cex_venues: tuple[str, ...]
    hl_map: dict[str, cds.DexMarketQuote]
    cex_maps: dict[str, dict[str, cds.DexMarketQuote]]
    get_book: Callable[..., object]
    normalize_price: Callable[[str, float], float]
    normalize_book: Callable[[str, Any, Any], tuple[Any, Any]]
    split_book: Callable[[object], tuple[Any, Any]]
    compute_passive_execution_quote: Callable[..., PassiveLegExecutionQuote]
    fx_quote: UsdtUsdcFxQuote
    margin_tiers: CexMarginTiers


@dataclass(frozen=True, slots=True)
class EntryBudget:
    min_free_cash: float
    per_cex_locked: dict[str, float]
    stability_cache: dict[str, tuple[float, float] | None]
    tier0_bench_rot: float
    is_underwater: Callable[[dict[str, Any]], bool]
    effective_blacklist: set[str] | frozenset[str]
