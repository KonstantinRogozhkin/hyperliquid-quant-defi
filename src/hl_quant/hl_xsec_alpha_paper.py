"""Ultra-Liquid Cross-Sectional 24h BTC-Residual Reversal + Dislocation Paper Sleeve (HyperCore).

Single-venue unified cross-margin market-neutral alpha sleeve empirically validated on 100d real
Hyperliquid hourly candles and funding history (Train +119.6% Sh 4.19 -> Crash OOS +70.7% Sh 3.08
under dynamic per-coin impact-spread slippage; near-zero correlation to BTC (+0.05) and Stat-Arb
(+0.04..+0.08)).

Design invariants:
- Ultra-liquid universe only (OI >= $10M, 24h vol >= $10M, live impact spread <= 12 bps) to prevent
  microcap manipulation / slippage decay.
- Strictly causal signal: 80% 24h BTC-residual return reversal (168h rolling OLS beta) + 10%
  funding-rate shock (8h - 168h mean) + 10% mark-oracle premium dislocation (4h - 72h mean).
  Never uses raw funding levels or raw premium levels (which failed OOS).
- Dollar-neutral and BTC-beta-neutral via Gram-Schmidt projection + inverse-volatility scaling,
  EMA weight smoothing, and turnover deadbands.
- Hourly mark-to-market + exact integer-hour funding settlement with zero rebalance churn between
  scheduled 12h (or 8h) rebalances; idle cash swept to Tier-0 lending reserve.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx as httpx

from hl_quant.apps.xsec.market import StopFunding, funding_fetch_requirements

from hl_quant.alpha.xsec.config import DEFAULT_XS_BLACKLISTED_COINS as DEFAULT_XS_BLACKLISTED_COINS
from hl_quant.alpha.xsec.config import DEFAULT_XSEC_CACHE_FRESH_TTL_MS as DEFAULT_XSEC_CACHE_FRESH_TTL_MS
from hl_quant.alpha.xsec.config import HL_INFO_URL as HL_INFO_URL
from hl_quant.alpha.xsec.config import MS_PER_HOUR as MS_PER_HOUR
from hl_quant.alpha.xsec.config import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.alpha.xsec.config import XSecAlphaConfig as XSecAlphaConfig
from hl_quant.alpha.xsec.config import _fmt_iso_utc as _fmt_iso_utc
from hl_quant.alpha.xsec.config import _fmt_utc as _fmt_utc
from hl_quant.alpha.xsec.config import _int_safe as _int_safe
from hl_quant.alpha.xsec.config import default_rl_alpha_ensemble_config as default_rl_alpha_ensemble_config
from hl_quant.alpha.xsec.features import _compute_coin_btc_betas as _compute_coin_btc_betas
from hl_quant.alpha.xsec.features import _compute_coin_liquidity_cap as _compute_coin_liquidity_cap
from hl_quant.alpha.xsec.features import _compute_one_way_cost_bps as _compute_one_way_cost_bps
from hl_quant.alpha.xsec.features import _compute_realized_funding_rate_sum as _compute_realized_funding_rate_sum
from hl_quant.alpha.xsec.features import _cross_sectional_rank_scores as _cross_sectional_rank_scores
from hl_quant.alpha.xsec.features import _extract_closed_hourly_closes as _extract_closed_hourly_closes
from hl_quant.alpha.xsec.features import _extract_closed_hourly_ohlc as _extract_closed_hourly_ohlc
from hl_quant.alpha.xsec.features import _extract_closed_hourly_volumes as _extract_closed_hourly_volumes
from hl_quant.alpha.xsec.features import _extract_funding_by_hour as _extract_funding_by_hour
from hl_quant.alpha.xsec.features import _extract_funding_series as _extract_funding_series
from hl_quant.alpha.xsec.features import _pos_margin_locked_usd as _pos_margin_locked_usd
from hl_quant.alpha.xsec.features import _winsorized_zscores as _winsorized_zscores
from hl_quant.alpha.xsec.features import estimate_passive_alo_fill_probability as estimate_passive_alo_fill_probability
from hl_quant.alpha.xsec.projection import _clamp_directional_exposure_targets as _clamp_directional_exposure_targets
from hl_quant.alpha.xsec.projection import _compute_alt_index_betas as _compute_alt_index_betas
from hl_quant.alpha.xsec.projection import _project_dollar_and_beta_neutral as _project_dollar_and_beta_neutral
from hl_quant.alpha.xsec.projection import (
    _project_dollar_and_beta_neutral_core as _project_dollar_and_beta_neutral_core,
)
from hl_quant.alpha.xsec.risk import _apply_opposite_leg_neutrality_trim as _apply_opposite_leg_neutrality_trim
from hl_quant.alpha.xsec.risk import _estimate_coin_horizon_sigma_bps as _estimate_coin_horizon_sigma_bps
from hl_quant.alpha.xsec.risk import _normalize_dvol_snapshot as _normalize_dvol_snapshot
from hl_quant.alpha.xsec.risk import _project_post_deadband_targets as _project_post_deadband_targets
from hl_quant.alpha.xsec.risk import _suppress_dust_resizes as _suppress_dust_resizes
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.xsec.intents import build_intents
from hl_quant.apps.xsec.market import _candle_row_ts_ms as _candle_row_ts_ms
from hl_quant.apps.xsec.market import _fetch_paginated_funding_history as _fetch_paginated_funding_history
from hl_quant.apps.xsec.market import _funding_row_ts_ms as _funding_row_ts_ms
from hl_quant.apps.xsec.market import _load_ts_cache as _load_ts_cache
from hl_quant.apps.xsec.market import _parse_meta_and_asset_ctxs as _parse_meta_and_asset_ctxs
from hl_quant.apps.xsec.market import _safe_cache_coin_name as _safe_cache_coin_name
from hl_quant.apps.xsec.market import _write_ts_cache_atomic as _write_ts_cache_atomic
from hl_quant.apps.xsec.market import fetch_hypercore_candles_cached as fetch_hypercore_candles_cached
from hl_quant.apps.xsec.market import (
    fetch_hypercore_funding_history_paginated as fetch_hypercore_funding_history_paginated,
)
from hl_quant.apps.xsec.market import fetch_hypercore_xsec_panel as fetch_hypercore_xsec_panel
from hl_quant.apps.xsec.market import fetch_xsec_live_inputs as fetch_xsec_live_inputs
from hl_quant.apps.xsec.neutrality import recenter_drift, trim_after_stops
from hl_quant.apps.xsec.rebalance import plan_targets, schedule_rebalance
from hl_quant.apps.xsec.settlement import apply_xsec_alpha_fills as apply_xsec_alpha_fills
from hl_quant.apps.xsec.signals import compute_xsec_target_weights as compute_xsec_target_weights
from hl_quant.apps.xsec.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.xsec.state import build_summary as build_summary
from hl_quant.apps.xsec.stops import evaluate_stops
from hl_quant.apps.xsec.valuation import mark_portfolio
from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha
from hl_quant.instrument_registry import compute_rolling_btc_betas as compute_rolling_btc_betas
from hl_quant.storage.paper_ledger import checkpoint_version, paper_ledger_lock, serialized_tick

_DEFAULT_CONFIG = XSecAlphaConfig()


@serialized_tick
def plan_xsec_alpha_tick_intents(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: XSecAlphaConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    btc_dvol_snap: dict[str, Any] | tuple[float | None, float | None] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    info_url: str = HL_INFO_URL,
    precomputed_betas: dict[str, float] | None = None,
    stop_funding: StopFunding | None = None,
) -> dict[str, Any]:
    """Plan one idempotent HyperCore Cross-Sectional Alpha tick and return target intents."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"

    state = _load_or_init_state(state_path, cfg)
    prev_ms = int(state.get("last_tick_ms") or 0)
    if (
        prev_ms > 0
        and cfg.min_tick_interval_ms > 0
        and (ts_ms - prev_ms) < cfg.min_tick_interval_ms
        and not force_rebalance
    ):
        skip = {"skipped": True, "reason": "min_tick_interval", "summary": build_summary(state)}
        return {**skip, "state": state, "tick": None, "trades": [], "intents": []}

    if live_ctxs is None or candles_by_coin is None:
        stop_funding = StopFunding(ts_ms)
        open_pos_coins, retries = funding_fetch_requirements(state, state_dir, cfg, stop_funding=stop_funding)
        req_lookback_h = 192
        if cfg.us_session_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.us_session_lookback_hours) + 48)
        if cfg.clv_pressure_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.clv_lookback_hours) + 48)
        if cfg.var_ratio_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.var_ratio_lookback_hours) + 48)
        if cfg.nfrc_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.nfrc_lookback_hours) + 48)
        if cfg.use_rl_alpha_ensemble or cfg.use_promoted_alpha_pool:
            req_lookback_h = max(req_lookback_h, int(cfg.rl_ensemble_lookback_hours) + 24 + 168)  # + a week: the pool history starts on a UTC week boundary
        f_cache_dir = state_dir.parent / "xsec_funding_cache"
        c_cache_dir = state_dir.parent / "xsec_candle_cache"
        f_ctxs, f_candles, f_fund = fetch_xsec_live_inputs(
            client,
            now_ms=ts_ms,
            cfg=cfg,
            info_url=info_url,
            lookback_hours=req_lookback_h,
            extra_coins=open_pos_coins,
            funding_retry_ms=retries,
            stop_funding=stop_funding,
            funding_cache_dir=f_cache_dir,
            candle_cache_dir=c_cache_dir,
        )
        ctxs = live_ctxs if live_ctxs is not None else f_ctxs
        candles = candles_by_coin if candles_by_coin is not None else f_candles
        fund_hist = funding_by_coin if funding_by_coin is not None else f_fund
    else:
        ctxs = live_ctxs
        candles = candles_by_coin
        fund_hist = funding_by_coin or {}

    build_sha = current_build_sha()
    prev_cfg_hash = str(state.get("config_hash") or "").strip()
    cfg_hash = compute_config_hash(asdict(cfg))
    config_epoch_changed = bool(prev_cfg_hash and prev_cfg_hash != cfg_hash)
    state["build_sha"] = build_sha
    state["config_hash"] = cfg_hash

    # A halted basket keeps its legs: buying is barred, and selling alone would tilt it. Stops, trims and the
    # drawdown exit still run, and drift is re-centred by reductions only.
    entries_halted = stop_entries(state, state_dir, ts_ms)
    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    valuation = mark_portfolio(
        ts_ms=ts_ms,
        prev_ms=prev_ms,
        state_dir=state_dir,
        state=state,
        ctxs=ctxs,
        dt_cap_h=dt_cap_h,
        cfg=cfg,
        candles=candles,
        fund_hist=fund_hist,
        precomputed_betas=precomputed_betas,
    )
    stops = evaluate_stops(
        ts_ms=ts_ms,
        state=state,
        ctxs=ctxs,
        cfg=cfg,
        candles=candles,
        config_epoch_changed=config_epoch_changed,
        valuation=valuation,
    )
    rebalance = schedule_rebalance(
        ts_ms=ts_ms,
        state=state,
        exit_only=exit_only,
        entries_halted=entries_halted,
        cfg=cfg,
        candles=candles,
        config_epoch_changed=config_epoch_changed,
        force_rebalance=force_rebalance,
        valuation=valuation,
    )
    plan_targets(
        ts_ms=ts_ms,
        state_dir=state_dir,
        state=state,
        ctxs=ctxs,
        client=client,
        cfg=cfg,
        btc_dvol_snap=btc_dvol_snap,
        live_ctxs=live_ctxs,
        candles=candles,
        fund_hist=fund_hist,
        precomputed_betas=precomputed_betas,
        weight_model=compute_xsec_target_weights,
        valuation=valuation,
        stops=stops,
        rebalance=rebalance,
    )
    reduce_only = exit_only or entries_halted
    trim_after_stops(ctxs=ctxs, exit_only=reduce_only, cfg=cfg, valuation=valuation, stops=stops, rebalance=rebalance)
    recenter_drift(ctxs=ctxs, reduce_only=reduce_only, cfg=cfg, valuation=valuation, rebalance=rebalance)
    intents = build_intents(ts_ms=ts_ms, ctxs=ctxs, cfg=cfg, valuation=valuation, rebalance=rebalance, stopped=stops.stopped_coins, soft_trimmed=stops.soft_trimmed_coins)

    return {
        "skipped": False,
        "ts_ms": ts_ms,
        "state_dir": state_dir,
        "state_path": state_path,
        "checkpoint_version": checkpoint_version(state_dir),
        "ticks_path": ticks_path,
        "trades_path": trades_path,
        "cfg": cfg,
        "state": state,
        "positions": valuation.positions,
        "ctxs": ctxs,
        "sig_meta": rebalance.sig_meta,
        "fresh_betas": valuation.fresh_betas,
        "exec_planned_targets": rebalance.exec_planned_targets,
        "exec_valid_coins": rebalance.exec_valid_coins,
        "did_rebalance": rebalance.did_rebalance,
        "did_drift_recenter": rebalance.did_drift_recenter,
        "dd_cur": valuation.dd_cur,
        "dt_hours": dt_hours,
        "prev_equity": valuation.prev_equity,
        "prev_swept": valuation.prev_swept,
        "prev_last_idle_ms": valuation.prev_last_idle_ms,
        "eff_idle_apr_pct": valuation.eff_idle_apr_pct,
        "tick_price_pnl": valuation.tick_price_pnl,
        "tick_funding_pnl": valuation.tick_funding_pnl,
        "tick_idle_yield_usd": valuation.tick_idle_yield_usd,
        "tick_costs": valuation.tick_costs,
        "rebal_turnover_usd": rebalance.rebal_turnover_usd,
        "trade_rows": valuation.trade_rows,
        "closed_returns_bps": valuation.closed_returns_bps,
        "nav_guard_triggered": valuation.nav_guard_triggered,
        "build_sha": build_sha,
        "cfg_hash": cfg_hash,
        "stopped_coins": stops.stopped_coins,
        "stop_forward_funding": {
            item["coin"]: fund_hist.get(item["coin"]) or (stop_funding.rows.get(item["coin"]) if stop_funding else [])
            for item in state.get("stop_forward_pending") or []
        },
        "soft_trimmed_coins": stops.soft_trimmed_coins,
        "stop_neutrality_trimmed_coins": sorted(stops.stop_neutrality_trimmed_coins),
        "btc_px_now": valuation.btc_px_now,
        "intents": intents,
    }


def run_xsec_alpha_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: XSecAlphaConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    btc_dvol_snap: dict[str, Any] | tuple[float | None, float | None] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    info_url: str = HL_INFO_URL,
    precomputed_betas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one idempotent HyperCore Cross-Sectional Alpha paper tick."""
    with paper_ledger_lock(state_dir, legacy_lock=True):
        plan = plan_xsec_alpha_tick_intents(
            client,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=now_ms,
            live_ctxs=live_ctxs,
            candles_by_coin=candles_by_coin,
            funding_by_coin=funding_by_coin,
            btc_dvol_snap=btc_dvol_snap,
            force_rebalance=force_rebalance,
            exit_only=exit_only,
            info_url=info_url,
            precomputed_betas=precomputed_betas,
        )
        return apply_xsec_alpha_fills(plan)
