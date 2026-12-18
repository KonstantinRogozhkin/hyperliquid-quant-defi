"""State handed between the phases of one stat-arb paper tick (formerly locals of one function)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hl_quant.apps.stat_arb.config import StatArbPaperConfig


class Flow(Enum):
    """Outcome of one loop step: go on, skip the item (``continue``) or end the loop (``break``)."""

    NEXT = "next"
    SKIP = "skip"
    STOP = "stop"


@dataclass(slots=True)
class StatArbTick:
    """Variables shared by the phases of one tick (formerly locals of ``_run_stat_arb_paper_tick_locked``).

    The first group is set before the phases run; the rest is bound by the phase that
    computes it (``None`` until then)."""

    book_fetcher: Any
    btc_vol_regime: Any
    cfg: StatArbPaperConfig
    closes_by_ts: dict[str, dict[int, float]] | None
    closes_map: dict[str, list[float]]
    eff_tier0_apr: float
    exit_only: bool
    hl_q: dict[str, Any]
    http_client: Any
    info_url: str
    l2_books: Any
    live_marks: Any
    maker_fee_bps_by_coin: dict[str, float]
    marks: dict[str, float]
    obs_utc: str
    own_client: Any
    prev_idle_ms: int
    prev_ms: int
    prev_risk_ms: int
    rates_h: dict[str, float]
    retired_open_pair_ids: set[str]
    signal_pairs: list[tuple[str, str]]
    snap_path: Any
    state: dict[str, Any]
    state_dir: Path
    ts_ms: int

    blacklisted_set: Any = None
    closed_this_tick: Any = None
    cur_eq: Any = None
    eff_entry_z: Any = None
    free_cash: Any = None
    idle_dt_hours: Any = None
    l2_cache: Any = None
    median_uni_vol: Any = None
    min_free: Any = None
    nav_guard_pending: int | None = None
    nav_guard_pending_ret: float | None = None
    nav_guard_reason: Any = None
    nav_guard_triggered: Any = None
    opened_this_tick: Any = None
    pair_cooldowns_ms: Any = None
    positions: Any = None
    positions_backup: Any = None
    prev_equity: Any = None
    prev_swept: Any = None
    ranked: Any = None
    sig_by_pair: Any = None
    signals: Any = None
    tick_costs_usd: Any = None
    tick_funding_usd: Any = None
    tick_idle_yield: Any = None
    tick_mtm_usd: Any = None
    tick_slippage_usd: Any = None
    trade_rows: Any = None
    vol_stats_by_pair: Any = None


@dataclass(slots=True)
class StatArbCandidate:
    """Values one loop iteration carries between its steps (formerly loop-body locals)."""

    adf_val: Any = None
    base_slot_ntl: Any = None
    cand_cluster: Any = None
    eff_slot_ntl: Any = None
    entry_conf_scale: Any = None
    entry_reversion_prob: float | None = None
    hedge_beta: Any = None
    hl_val: Any = None
    hook_extended_entry: Any = None
    hurst_v: Any = None
    notional_a: Any = None
    notional_b: Any = None
    pair_id: Any = None
    pair_margin: Any = None
    sign_a: Any = None
    spread_vol: Any = None
    vol_scale: Any = None
    z: Any = None
    z_hook_partial_probe: Any = None
    z_hook_probe_frac: Any = None
