"""State handed between the phases of one HIP-3 paper tick (formerly locals of one function)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant.apps.hip3.config import Hip3PaperConfig


class Flow(Enum):
    """Outcome of one candidate step: go on, skip the candidate (``continue``) or end the scan (``break``)."""

    NEXT = "next"
    SKIP = "skip"
    STOP = "stop"


@dataclass(slots=True)
class Hip3Tick:
    """Variables shared by the phases of one tick (formerly locals of ``run_hip3_paper_tick``).

    The first group is set before the phases run; the rest is bound by the phase that
    computes it (``None`` until then)."""

    by_symbol: dict[str, hip3.Hip3BuilderMarket]
    cfg: Hip3PaperConfig
    compute_passive_execution_quote: Callable[..., Any]
    dt_cap_h: float
    dt_hours: float
    eff_hip3_data_root: Path
    eff_idle_apr_pct: float
    eff_soft_persist_enabled: bool
    eff_soft_persist_hurdle_mult: float
    eff_soft_persist_scale: float
    enable_soft_persistence_entry: bool | None
    exit_only: bool
    frontier_summary_path: Path | None
    get_book: Callable[[str], Any]
    http_client: httpx.Client | None
    info_url: str
    last_idle_ms: int
    live_markets: list[hip3.Hip3BuilderMarket]
    markets: list[hip3.Hip3BuilderMarket] | None
    net_entry_guard: bool
    ny_session: str
    own_client: Any
    positions: dict[str, dict[str, Any]]
    positions_backup: dict[str, dict[str, Any]]
    prev_ms: int
    prev_risk_ms: int
    prev_swept: float
    state: dict[str, Any]
    state_dir: Path
    tick_basis_mtm_usd: float
    tick_costs_usd: float
    tick_funding_usd: float
    tick_idle_yield_usd: float
    trade_rows: list[dict[str, Any]]
    ts_ms: int

    admission: Any = None
    apr_hist_by_key: Any = None
    closed_this_tick: Any = None
    ewma_apr_by_key: Any = None
    external_streaks: Any = None
    gated_stats: Any = None
    has_paid_back_slot: Any = None
    hip3_online: Any = None
    max_margin_usd: Any = None
    med_ora_by_key: Any = None
    nav_guard_pending: int | None = None
    nav_guard_pending_ret: float | None = None
    nav_guard_reason: Any = None
    nav_guard_triggered: Any = None
    new_streaks: Any = None
    opened_symbols: Any = None
    opps: list[hip3.Hip3CrossBuilderOpp] = field(default_factory=list)
    protective_until: Any = None
    ranked_opps: list[hip3.Hip3CrossBuilderOpp] = field(default_factory=list)
    reentry_pending: Any = None
    used_margin: Any = None
    uw_snapshot: dict[str, Any] | None = None
    finzdata_snapshot: dict[str, Any] | None = None


@dataclass(slots=True)
class Hip3Candidate:
    """Values one candidate carries between its entry steps (formerly loop-body locals)."""

    allow_us_wknd: Any = None
    be_hours: Any = None
    chosen_soft_scale: Any = None
    credited_basis: Any = None
    disc: Any = None
    eff_slot_scale: Any = None
    eff_streak: Any = None
    entry_alo_fill_prob: float | None = None
    entry_alo_post_only_safe: Any = None
    entry_fee_bps: Any = None
    entry_long_limit_px: float | None = None
    entry_short_limit_px: float | None = None
    entry_tif: Any = None
    ewma_apr: Any = None
    exec_basis: Any = None
    exec_slip_bps: Any = None
    expected_hl_h: Any = None
    high_apr_carry: Any = None
    hl_to_be_ratio: Any = None
    key: Any = None
    l2_eval_clip: Any = None
    l2_slip: Any = None
    l_is_rfq: Any = None
    l_mkt: Any = None
    l_q_pre: Any = None
    leg_notional: Any = None
    need_switch: Any = None
    opp_dir: Any = None
    pair_margin: Any = None
    persistent_apr: Any = None
    raw_l_book: Any = None
    raw_s_book: Any = None
    s_is_rfq: Any = None
    s_mkt: Any = None
    s_q_pre: Any = None
    soft_persistence_starter_used: Any = None
    use_alo_entry: Any = None
