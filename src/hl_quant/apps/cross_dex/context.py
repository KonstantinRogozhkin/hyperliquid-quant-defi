"""State handed between the phases of one cross-DEX paper tick (formerly locals of one function)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig

if TYPE_CHECKING:  # the MM module is heavy and imported lazily per tick (see tick.py)
    from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote


@dataclass(frozen=True, slots=True)
class VenueQuotes:
    hl_q: dict[str, cds.DexMarketQuote]
    lt_q: dict[str, cds.DexMarketQuote]
    ext_q: dict[str, cds.DexMarketQuote]
    pdx_q: dict[str, cds.DexMarketQuote]
    dydx_q: dict[str, cds.DexMarketQuote]
    aster_q: dict[str, cds.DexMarketQuote]
    var_q: dict[str, cds.DexMarketQuote]
    grvt_q: dict[str, cds.DexMarketQuote]
    venue_quotes: dict[str, dict[str, cds.DexMarketQuote]]


@dataclass(slots=True)
class CrossDexTick:
    """Inputs of the tick plus the accumulators every phase updates in place (same order as before the split)."""

    client: httpx.Client
    cfg: CrossDexPaperConfig
    state_dir: Path
    state: dict[str, Any]
    ts_ms: int
    prev_ms: int
    prev_risk_ms: int
    exit_only: bool
    eff_soft_persist_enabled: bool
    eff_soft_persist_scale: float
    eff_soft_persist_hurdle_mult: float
    compute_passive_execution_quote: Callable[..., PassiveLegExecutionQuote]
    hl_q: dict[str, cds.DexMarketQuote]
    venue_quotes: dict[str, dict[str, cds.DexMarketQuote]]
    get_book: Callable[[str, str], Any]
    dt_cap_h: float
    dt_hours: float
    # Rebound to the pre-MTM backup when the NAV guard clamps the tick.
    positions: dict[str, dict[str, Any]]
    eff_idle_apr_pct: float
    tick_idle_yield_usd: float
    tick_funding_usd: float = 0.0
    tick_basis_mtm_usd: float = 0.0
    tick_costs_usd: float = 0.0
    trade_rows: list[dict[str, Any]] = field(default_factory=list)
    venue_relief_by_coin: dict[str, float] = field(default_factory=dict)
    closed_this_tick: set[str] = field(default_factory=set)
    nav_guard_triggered: bool = False
    nav_guard_reason: str = ""
    nav_guard_pending: int | None = None
    nav_guard_pending_ret: float | None = None


@dataclass(frozen=True, slots=True)
class SpreadBook:
    ewma_apr_by_key: dict[str, float]
    spread_hist_by_key: dict[str, list[list[float]]]
    new_streaks: dict[str, Any]
    combo_streaks: dict[str, Any]


@dataclass(frozen=True, slots=True)
class EntrySignal:
    """A scanned pair that passed the pre-book gates (``candidates.screen_candidate``)."""

    r: Any
    coin: str
    other_dex: str
    direction: str
    short_hl: bool
    spread_apr: float
    h: cds.DexMarketQuote
    oth: cds.DexMarketQuote
    streak_key: str
    ewma_apr: float
    streak: int
    combo_streak: int
    mark_basis_dir: float
    combo_persist_ok: bool
    passes_persist: bool
    starter_roe_floor_pct: float
    soft_persistence_starter_used: bool


@dataclass(frozen=True, slots=True)
class EntrySizing:
    """Books and the clip chosen for an ``EntrySignal`` (``sizing.size_entry``)."""

    raw_hl_book: Any
    raw_oth_book: Any
    hb: Any
    ha: Any
    ob: Any
    oa: Any
    eff_clip_usd: float
    alo_order_clip_usd: float
    maker_first_leg: str
    concave_slice_count: int
    concave_child_clip_usd: float
    concave_exec_sec: float
    exec_basis: float | None
    l2_slip: float | None
    full_ok: bool
    use_alo_entry: bool
    other_alo_allowed: bool
    oth_fee: float
    oth_maker_fee: float
    lvr_v: float
    eff_l2_slip_cap: float


@dataclass(frozen=True, slots=True)
class EntryPlan:
    """An admitted entry (``admission.admit_entry``): execution, costs and payback figures for ``entries.open_pair``."""

    sig: EntrySignal
    sz: EntrySizing
    l2_slip: float
    exec_basis: float
    book_mid_basis: float
    credited_basis: float
    one_way_fee: float
    is_h1_combo: bool
    entry_tif: str
    entry_hl_limit_px: float | None
    entry_other_limit_px: float | None
    entry_alo_post_only_safe: bool
    entry_alo_fill_prob: float | None
    exec_slip_bps: float
    entry_cost_bps: float
    disc: float
    be_hours: float
    expected_hl_h: float
    hl_to_be_ratio: float
