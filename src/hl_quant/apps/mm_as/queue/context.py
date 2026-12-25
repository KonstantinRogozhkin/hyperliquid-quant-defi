"""State handed between the phases of one MM paper queue tick (formerly locals of one function)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from hl_quant.alpha.mm.quoting import ASParams
from hl_quant.hl_lob_tkan import RollingAlphaDecayMonitor


class Flow(Enum):
    """Outcome of one loop step: go on, skip the item (``continue``) or end the loop (``break``)."""

    NEXT = "next"
    SKIP = "skip"
    STOP = "stop"


@dataclass(slots=True)
class QueueTick:
    """Variables shared by the phases of one tick (formerly locals of ``run_mm_paper_queue_tick``).

    The first group is set before the phases run; the rest is bound by the phase that
    computes it (``None`` until then)."""

    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None
    btc_dvol: float | None
    btc_dvol_24h_ratio: float | None
    bus_raw_trades_by_coin: dict[str, list[Any]]
    bus_trades_cache: dict[str, list[tuple[int, float]]]
    cal_map: dict[str, dict[str, Any]]
    cex_mids: dict[str, float] | None
    coins: tuple[str, ...] | None
    compute_config_hash: Any
    cur_build_sha: str
    data_root: Path
    deployer_fee_scale_by_coin: Mapping[str, float] | None
    funding_apr_by_coin: dict[str, float] | None
    growth_mode_by_coin: Mapping[str, bool] | None
    h6_stress_biases: Mapping[str, float] | None
    horizon_s: float
    http_client: httpx.Client | None
    info_url: str
    liq_cascade_biases: dict[str, float] | None
    max_calibration_age_hours: float
    monitors_to_save: dict[str, RollingAlphaDecayMonitor]
    obs_utc: str
    out_dir: Path
    own_client: bool
    params: ASParams
    persisted_monitors: Any
    prev_doc: dict[str, Any]
    prev_obs_ms: int
    price_history_by_coin: Mapping[str, Sequence[Any]] | None
    quote_refresh_ms: float | None
    signed_vpin_by_coin: Mapping[str, float] | None
    snapshots: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None
    starting_capital_usd: float
    strict_adverse_fills: bool
    summaries: dict[str, dict[str, Any]]
    tick_fill_samples: list[tuple[str, int, float, float]]
    tick_pnl_total: float
    tick_session_bucket: str
    tkan_map: Any
    tkan_warmup_map: Any
    toxic_evicted_coins: dict[str, str]
    toxic_eviction_enabled: bool
    ts_ms: int

    backfilled_liquid_fallbacks: Any = None
    cached_fallback_books: Any = None
    dropped_set: Any = None
    eff_coins_list: Any = None
    eval_queue: Any = None
    evaluated_canon: Any = None
    fallback_cursor: Any = None
    idx: Any = None
    min_active_mm_coins: Any = None
    uni: Any = None


@dataclass(slots=True)
class CoinQuote:
    """Values one loop iteration carries between its steps (formerly loop-body locals)."""

    _upd_mk: Any = None
    adv_sel_delta: Any = None
    adv_should_pause: Any = None
    adverse_cost_bps: Any = None
    adverse_fills_delta: Any = None
    ask_fill_d: Any = None
    ask_quote_dist_bps: Any = None
    asks: Any = None
    base_15s: Any = None
    base_1s: Any = None
    base_30s: Any = None
    base_60s: Any = None
    base_min_half: Any = None
    best_ask: Any = None
    best_bid: Any = None
    bid_fill_d: Any = None
    bid_quote_dist_bps: Any = None
    bids: Any = None
    book_half_sp_bps: Any = None
    cal_adverse_cap: Any = None
    cal_age_min: float | None = None
    cal_coin: Any = None
    cal_ok: Any = None
    cal_stale: Any = None
    coin: Any = None
    coin_funding_1h_bps: Any = None
    coin_funding_apr: Any = None
    coin_funding_overlay_bps: Any = None
    coin_h6_bias: Any = None
    coin_hip3_growth: Any = None
    coin_liq_bias: Any = None
    coin_params: Any = None
    coin_prev_obs_ms: Any = None
    coin_sigma_tau: Any = None
    coin_signed_vpin: Any = None
    dec: Any = None
    depth_tox_bps: Any = None
    eff_cal_floor: Any = None
    eff_maker_fee: Any = None
    eff_max_quote_half: Any = None
    eff_prev_ewma_mk: Any = None
    eff_tox_mult: Any = None
    fill_half_sp_bps: Any = None
    fill_side: str | None = None
    fills_delta: Any = None
    floor_half_sp_bps: Any = None
    funding_pnl: Any = None
    half_sp_bps: Any = None
    hist_inf_us: Any = None
    hist_lifetimes: Any = None
    inv_age_sec: Any = None
    inv_mtm_pnl: Any = None
    is_dropped: Any = None
    is_liquid_fallback: Any = None
    l2_snap: Any = None
    lead_active: Any = None
    lead_impulse_bps: Any = None
    lead_pulled: Any = None
    lead_pulls_delta: Any = None
    lead_ref_moved: Any = None
    lead_ref_px: Any = None
    maker_fee_delta: Any = None
    micro_px: Any = None
    mid: Any = None
    mk_15s: Any = None
    mk_1s: Any = None
    mk_30s: Any = None
    mk_60s: Any = None
    move_bps: Any = None
    new_ask_fills: Any = None
    new_bid_fills: Any = None
    new_ewma_k: Any = None
    new_ewma_mk: Any = None
    new_ewma_sig_1s: Any = None
    new_fills: Any = None
    new_inv_usd: Any = None
    new_lead_basis_bps: float | None = None
    new_mk: Any = None
    new_progress: Any = None
    new_saved_bps: Any = None
    next_adv_pause_since_ms: Any = None
    next_adv_recovery_until: Any = None
    next_fund_wm_q: Any = None
    next_quote_placed_ms: int | None = None
    non_adverse_fills_delta: Any = None
    pause_reason: str | None = None
    prev_adv_fills: Any = None
    prev_as: Any = None
    prev_ask_q: Any = None
    prev_basis_ms: Any = None
    prev_bid_q: Any = None
    prev_fills_for_widen: Any = None
    prev_fn: Any = None
    prev_im: Any = None
    prev_inv_open_ms: Any = None
    prev_inv_usd: Any = None
    prev_mf: Any = None
    prev_mk: Any = None
    prev_mk_for_widen: Any = None
    prev_net: Any = None
    prev_non_adv_fills: Any = None
    prev_s: Any = None
    prev_sc: Any = None
    price_jump: Any = None
    quote_lifetime_p50_ms: Any = None
    realized_markout_bps: Any = None
    ref_med_half_bps: Any = None
    sess_vol_mult: Any = None
    sess_vol_pause: Any = None
    spread_cap_delta: Any = None
    tick_coin_pnl: Any = None
    ticks_active_c: Any = None
    ticks_total_c: Any = None
    tkan_alpha_ic: Any = None
    tkan_confidence_scale: Any = None
    tkan_decayed: Any = None
    tkan_fc: Any = None
    tkan_loaded_c: Any = None
    tkan_state_out: dict[str, Any] | None = None
    tkan_tilt_bps: Any = None
    tkan_warmup_pct: Any = None
    tkan_warmup_pct_c: float | None = None
    uptime_pct_c: Any = None
