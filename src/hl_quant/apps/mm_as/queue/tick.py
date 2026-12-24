"""One passive MM paper queue tick: universe -> per-coin quote, simulated fills and accounting -> publish."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.alpha.mm.quoting import ASParams
from hl_quant.apps.mm_as.paper_markouts import _restart_incomparable_60s_markouts
from hl_quant.apps.mm_as.paper_state import _classify_mm_session_bucket, _reset_legacy_quote_lifetimes_on_build_change
from hl_quant.apps.mm_as.queue.accounting import (
    track_quote_lifetime,
    update_inventory,
    update_markout_curve,
    update_online_estimates,
)
from hl_quant.apps.mm_as.queue.coin_row import commit_coin
from hl_quant.apps.mm_as.queue.coins import backfill_fallback, select_universe, take_next_coin
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick
from hl_quant.apps.mm_as.queue.publish import publish_tick
from hl_quant.apps.mm_as.queue.quoting import quote_coin, resolve_pause, simulate_fills
from hl_quant.apps.mm_as.queue.signals import assess_risk, compute_floors, update_tkan
from hl_quant.common.env import env_bool, mm_fast_scratch_sec
from hl_quant.common.http import make_client
from hl_quant.hl_lob_tkan import (
    load_alpha_decay_monitors,
    load_tkan_models,
    RollingAlphaDecayMonitor,
    TemporalKANSplineForecaster,
)
from hl_quant.mm_paper_corrections import apply_mm_paper_corrections


def quote_universe(tk: QueueTick) -> None:
    """Evaluate the queue coin by coin; the queue may grow with fallbacks."""
    while True:
        cand = CoinQuote()
        flow = Flow.NEXT
        for step in STEPS:
            flow = step(tk, cand)
            if flow is not Flow.NEXT:
                break
        if flow is Flow.STOP:
            break


# Former body of the loop, in order; each step returns ``Flow``.
STEPS = (backfill_fallback, take_next_coin, compute_floors, update_tkan, assess_risk, quote_coin, resolve_pause, simulate_fills, update_inventory, update_markout_curve, update_online_estimates, track_quote_lifetime, commit_coin,)


def run_mm_paper_queue_tick(
    data_root: Path,
    *,
    client: httpx.Client | None = None,
    coins: tuple[str, ...] | None = None,
    snapshots: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None = None,
    params: ASParams | None = None,
    starting_capital_usd: float = 10_000.0,
    now_ms: int | None = None,
    out_subdir: str = "hl_mm_testnet",
    info_url: str = "https://api.hyperliquid.xyz/info",
    strict_adverse_fills: bool = True,
    cex_mids: dict[str, float] | None = None,
    liq_cascade_biases: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    max_calibration_age_hours: float = 6.0,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    quote_refresh_ms: float | None = None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
    h6_stress_biases: Mapping[str, float] | None = None,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    price_history_by_coin: Mapping[str, Sequence[Any]] | None = None,
    signed_vpin_by_coin: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run one passive Avellaneda-Stoikov paper MM queue tick and persist ``<out_subdir>/summary.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_mm_paper_corrections(out_dir)
    summary_path = out_dir / "summary.json"

    if params is None:
        params = (
            ASParams.retargeted_hip3_growth(hip3_growth_only=True)
            if (coins is None and snapshots is None)
            else ASParams()
        )

    toxic_eviction_enabled = env_bool("HL_MM_TOXIC_EVICTION_ENABLED")
    env_fast_scratch_sec = mm_fast_scratch_sec()
    if env_fast_scratch_sec > 0.0 and params.fast_scratch_age_sec <= 0.0:
        params = replace(params, fast_scratch_age_sec=env_fast_scratch_sec)
    toxic_evicted_coins: dict[str, str] = {}

    prev_doc: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_doc = loaded
        except Exception:
            prev_doc = {}

    cal_map: dict[str, dict[str, Any]] = {}
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_loaded, dict):
                cal_map = cal_loaded
        except Exception:
            cal_map = {}

    tkan_map, tkan_warmup_map = load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json")
    )
    if tkan_forecasters:
        for tm_coin, fc_obj in tkan_forecasters.items():
            if fc_obj is not None and fc_obj.is_fitted:
                tkan_map[str(tm_coin)] = fc_obj
    persisted_monitors = load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    monitors_to_save: dict[str, RollingAlphaDecayMonitor] = {}

    from hl_quant.diagnostics.standards import compute_config_hash, current_build_sha

    cur_build_sha = current_build_sha()
    tick_session_bucket = _classify_mm_session_bucket(ts_ms)
    summaries: dict[str, dict[str, Any]] = dict(prev_doc.get("summaries") or {})
    _reset_legacy_quote_lifetimes_on_build_change(
        summaries,
        prev_build_sha=str(prev_doc.get("build_sha") or "").strip(),
        cur_build_sha=cur_build_sha,
        had_prev_doc=bool(prev_doc),
    )
    _restart_incomparable_60s_markouts(summaries, now_ms=ts_ms)
    prev_obs_ms = int(prev_doc.get("observed_at_ms") or 0)
    horizon_s = max(3.0, float(params.horizon_sec))
    own_client = client is None and snapshots is None
    http_client = client or (make_client(timeout=15.0, retries=2) if own_client else None)
    tick_pnl_total = 0.0
    tick_fill_samples: list[tuple[str, int, float, float]] = []
    bus_trades_cache: dict[str, list[tuple[int, float]]] = {}
    bus_raw_trades_by_coin: dict[str, list[Any]] = {}
    bus_snap_path = data_root / "hl_market_data_bus" / "snapshot.json"
    if bus_snap_path.is_file():
        try:
            bus_snap_doc = json.loads(bus_snap_path.read_text(encoding="utf-8"))
            raw_tmap = bus_snap_doc.get("recent_trades_by_coin") if isinstance(bus_snap_doc, dict) else None
            if isinstance(raw_tmap, dict):
                bus_raw_trades_by_coin = {
                    str(c_k): tr_l for c_k, tr_l in raw_tmap.items() if isinstance(tr_l, list)
                }
        except Exception:
            bus_raw_trades_by_coin = {}

    tk = QueueTick(
        alpha_decay_monitors=alpha_decay_monitors,
        btc_dvol=btc_dvol,
        btc_dvol_24h_ratio=btc_dvol_24h_ratio,
        bus_raw_trades_by_coin=bus_raw_trades_by_coin,
        bus_trades_cache=bus_trades_cache,
        cal_map=cal_map,
        cex_mids=cex_mids,
        coins=coins,
        compute_config_hash=compute_config_hash,
        cur_build_sha=cur_build_sha,
        data_root=data_root,
        deployer_fee_scale_by_coin=deployer_fee_scale_by_coin,
        funding_apr_by_coin=funding_apr_by_coin,
        growth_mode_by_coin=growth_mode_by_coin,
        h6_stress_biases=h6_stress_biases,
        horizon_s=horizon_s,
        http_client=http_client,
        info_url=info_url,
        liq_cascade_biases=liq_cascade_biases,
        max_calibration_age_hours=max_calibration_age_hours,
        monitors_to_save=monitors_to_save,
        obs_utc=obs_utc,
        out_dir=out_dir,
        own_client=own_client,
        params=params,
        persisted_monitors=persisted_monitors,
        prev_doc=prev_doc,
        prev_obs_ms=prev_obs_ms,
        price_history_by_coin=price_history_by_coin,
        quote_refresh_ms=quote_refresh_ms,
        signed_vpin_by_coin=signed_vpin_by_coin,
        snapshots=snapshots,
        starting_capital_usd=starting_capital_usd,
        strict_adverse_fills=strict_adverse_fills,
        summaries=summaries,
        tick_fill_samples=tick_fill_samples,
        tick_pnl_total=tick_pnl_total,
        tick_session_bucket=tick_session_bucket,
        tkan_map=tkan_map,
        tkan_warmup_map=tkan_warmup_map,
        toxic_evicted_coins=toxic_evicted_coins,
        toxic_eviction_enabled=toxic_eviction_enabled,
        ts_ms=ts_ms,
    )
    try:
        select_universe(tk)
        quote_universe(tk)
    finally:
        if own_client and http_client is not None:
            http_client.close()
    return publish_tick(tk)
