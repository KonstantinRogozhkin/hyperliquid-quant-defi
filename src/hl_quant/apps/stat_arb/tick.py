"""One idempotent stat-arb pairs paper tick: candles -> signals -> MTM -> NAV guard -> exits -> entries -> settle."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.stat_arb.config import (
    DEFAULT_PAIRS,
    HIP3_GROWTH_PAIRS,
    HL_INFO_URL,
    STAT_ARB_V3_ULTRA_LIQ_PAIRS,
    StatArbPaperConfig,
)
from hl_quant.apps.stat_arb.context import StatArbTick
from hl_quant.apps.stat_arb.entries import allocate_pairs
from hl_quant.apps.stat_arb.exits import evaluate_exits
from hl_quant.apps.stat_arb.market import _fetch_hourly_closes_by_ts
from hl_quant.apps.stat_arb.models import compute_btc_vol_regime
from hl_quant.apps.stat_arb.settlement import settle_tick
from hl_quant.apps.stat_arb.signals import build_signals
from hl_quant.apps.stat_arb.state import _load_or_init_state
from hl_quant.apps.stat_arb.valuation import apply_nav_guard, mark_positions
from hl_quant.common.http import make_client
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_xsec_alpha_paper import DEFAULT_XSEC_CACHE_FRESH_TTL_MS
from hl_quant.storage.paper_ledger import paper_ledger_lock


def run_stat_arb_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    data_root: Path | None = None,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
    funding_rates_h: dict[str, float] | None = None,
    info_url: str = HL_INFO_URL,
    l2_books: dict[str, Any] | None = None,
    book_fetcher: Callable[[str], Any] | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent hourly (or intrahour ``exit_only``) tick of the HyperCore Stat-Arb Pairs Paper sleeve."""
    with paper_ledger_lock(state_dir, legacy_lock=True):
        return _run_stat_arb_paper_tick_locked(
            client=client,
            state_dir=state_dir,
            data_root=data_root,
            cfg=cfg,
            now_ms=now_ms,
            pairs=pairs,
            candle_closes=candle_closes,
            live_marks=live_marks,
            funding_rates_h=funding_rates_h,
            info_url=info_url,
            l2_books=l2_books,
            book_fetcher=book_fetcher,
            exit_only=exit_only,
        )


def _run_stat_arb_paper_tick_locked(
    *,
    client: httpx.Client | None = None,
    state_dir: Path,
    data_root: Path | None = None,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
    funding_rates_h: dict[str, float] | None = None,
    info_url: str = HL_INFO_URL,
    l2_books: dict[str, Any] | None = None,
    book_fetcher: Callable[[str], Any] | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Locked implementation of :func:`run_stat_arb_paper_tick`."""
    if cfg.use_v3_ultra_liq_universe and pairs == DEFAULT_PAIRS:
        pairs = STAT_ARB_V3_ULTRA_LIQ_PAIRS
    if cfg.enable_hip3_growth_pairs:
        seen_p = {tuple(p) for p in pairs}
        pairs = tuple(pairs) + tuple(p for p in HIP3_GROWTH_PAIRS if tuple(p) not in seen_p)
    if cfg.extra_pairs:
        seen_p = {tuple(p) for p in pairs}
        pairs = tuple(pairs) + tuple(p for p in cfg.extra_pairs if tuple(p) not in seen_p)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    snap_path = state_dir / "snapshot.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    prev_idle_ms = max(prev_ms, prev_risk_ms, as_int(state.get("last_idle_accrual_ms"), 0))
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if exit_only:
        same_prev = (
            (prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000))
            or (prev_ms > 0 and ts_ms <= prev_ms)
        )
        same_clamped = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
        if same_prev or same_clamped:
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": [], "exit_only": True}
    else:
        if prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms // 3_600_000) == (prev_ms // 3_600_000) or (ts_ms - prev_ms) < 60_000):
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}
        if bool(state.get("nav_guard_pending_ms")) and last_clamped_ms > 0 and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000):
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}

    eff_data_root = data_root if data_root is not None else state_dir.parent
    from hl_quant.autopilot.reserve_yield import reserve_yield_blocked, resolve_live_reserve_benchmark_apr

    if reserve_yield_blocked(eff_data_root, ts_ms):
        eff_tier0_apr = 0.0
    elif cfg.idle_cash_lending_apr_pct is not None:
        eff_tier0_apr = max(0.0, as_float(cfg.idle_cash_lending_apr_pct, 0.0))
    else:
        t0_apr_live, _hlp_apr_live, _bench_apr_live = resolve_live_reserve_benchmark_apr(
            eff_data_root,
            default_tier0_apr_pct=5.5,
        )
        eff_tier0_apr = max(0.0, round(as_float(t0_apr_live, 5.5), 4))

    # Preserve candle fetches and exit-signal computation (stop_z, mean_reverted,
    # cointegration_break, vol_jump_stop) for any open ledger pair retired from `pairs`
    # whenever pair signal scanning is active (`pairs` non-empty).
    # In ``exit_only`` mode, restrict scanning exclusively to currently open positions so
    # intrahour 15m risk/TP checks remain lightweight and never fetch idle-universe candles.
    configured_pair_ids = {f"{a}/{b}" for a, b in pairs}
    signal_pairs: list[tuple[str, str]] = [] if exit_only else list(pairs)
    retired_open_pair_ids: set[str] = set()
    open_seen_exit_only: set[str] = set()
    if exit_only or pairs:
        for pid, open_pos in (state.get("positions") or {}).items():
            if not isinstance(open_pos, dict):
                continue
            ca_open = str(open_pos.get("coin_a") or "").strip()
            cb_open = str(open_pos.get("coin_b") or "").strip()
            if (not ca_open or not cb_open) and "/" in str(pid):
                parts = str(pid).split("/", 1)
                ca_open, cb_open = parts[0].strip(), parts[1].strip()
            if ca_open and cb_open:
                open_pid = f"{ca_open}/{cb_open}"
                if exit_only:
                    if open_pid not in open_seen_exit_only:
                        signal_pairs.append((ca_open, cb_open))
                        open_seen_exit_only.add(open_pid)
                elif open_pid not in configured_pair_ids and open_pid not in retired_open_pair_ids:
                    signal_pairs.append((ca_open, cb_open))
                    retired_open_pair_ids.add(open_pid)

    has_open_positions = bool(state.get("positions"))
    need_coins = ({c for a, b in signal_pairs for c in (a, b)} | {"BTC"}) if (signal_pairs or not exit_only) else set()
    need_network_fetch = (not exit_only) or has_open_positions
    own_client = need_network_fetch and client is None and live_marks is None
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    candle_cache_dir = state_dir.parent / "xsec_candle_cache"
    closes_by_ts: dict[str, dict[int, float]] | None = None
    hl_q: dict[str, Any] = {}
    try:
        if candle_closes is None:
            if not need_network_fetch or not need_coins:
                closes_map: dict[str, list[float]] = {}
            else:
                need_drift_fetch = (not exit_only) and (
                    cfg.max_drift_divergence_ann_pct > 0.0
                    or (cfg.enable_vol_normalized_drift_filter and cfg.max_drift_divergence_z > 0.0)
                    or cfg.enable_reversion_prob_model
                    or cfg.enable_stationarity_filter
                )
                eff_fetch_bars = max(
                    cfg.lookback_bars,
                    cfg.vol_parity_lookback_bars
                    if (cfg.enable_vol_parity_sizing or cfg.enable_reversion_prob_model or cfg.enable_stationarity_filter)
                    else cfg.lookback_bars,
                    1440 if need_drift_fetch else cfg.lookback_bars,
                    max(0, int(cfg.stationarity_lookback_bars)),
                )
                closes_by_ts = _fetch_hourly_closes_by_ts(
                    client,
                    need_coins,
                    lookback_bars=eff_fetch_bars,
                    now_ms=ts_ms,
                    info_url=info_url,
                    candle_cache_dir=candle_cache_dir,
                    fresh_ttl_ms=DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
                )
                closes_map = {
                    coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in closes_by_ts.items()
                }
        else:
            closes_map = {str(k): list(v) for k, v in candle_closes.items()}

        rates_h: dict[str, float] = {str(k): as_float(v, 0.0) for k, v in (funding_rates_h or {}).items()}
        maker_fee_bps_by_coin: dict[str, float] = {}
        if live_marks is None:
            if not need_network_fetch:
                marks: dict[str, float] = {}
            else:
                assert http_client is not None
                hl_q = cds.fetch_hyperliquid_quotes(http_client, info_url=info_url)
                marks = {c: q.mark_px for c, q in hl_q.items() if math.isfinite(q.mark_px) and q.mark_px > 0.0}
                if funding_rates_h is None:
                    rates_h = {c: as_float(q.funding_rate_h, 0.0) for c, q in hl_q.items()}
                builder_coins = {c for a, b in signal_pairs for c in (a, b) if ":" in c}
                for _p in (state.get("positions") or {}).values():
                    if isinstance(_p, dict):
                        for _ck in ("coin_a", "coin_b"):
                            _cv = str(_p.get(_ck) or "").strip()
                            if ":" in _cv:
                                builder_coins.add(_cv)
                builder_dexes = tuple(sorted({c.split(":", 1)[0] for c in builder_coins if ":" in c}))
                if builder_dexes:
                    from hl_quant import hl_hip3_builder_arb as hip3_arb

                    _, builder_mkts = hip3_arb.fetch_hip3_builders_and_markets(
                        http_client, dex_names=builder_dexes, info_url=info_url
                    )
                    for bm in builder_mkts:
                        if math.isfinite(bm.mark_px) and bm.mark_px > 0.0:
                            marks[bm.full_symbol] = float(bm.mark_px)
                        if funding_rates_h is None and math.isfinite(bm.funding_rate_h):
                            rates_h[bm.full_symbol] = float(bm.funding_rate_h)
                        est_fee = float(getattr(bm, "est_maker_fee_bps", 0.0) or 0.0)
                        if bool(getattr(bm, "growth_mode", False)):
                            maker_fee_bps_by_coin[bm.full_symbol] = max(float(cfg.hip3_growth_maker_fee_bps), est_fee)
                        else:
                            maker_fee_bps_by_coin[bm.full_symbol] = max(float(cfg.maker_fee_bps), est_fee)
        else:
            marks = {str(k): as_float(v, 0.0) for k, v in live_marks.items() if as_float(v, 0.0) > 0.0}

        for c, vals in closes_map.items():
            if c not in marks and vals:
                last_c = as_float(vals[-1], 0.0)
                if last_c > 0.0:
                    marks[c] = last_c

        # Compute causal BTC volatility regime ratio (24h RV / 14d RV) for MeanReversionProbabilityModel
        btc_series = list(closes_map.get("BTC") or [])
        if marks.get("BTC", 0.0) > 0.0 and btc_series:
            if closes_by_ts is not None:
                btc_series = btc_series + [marks["BTC"]]
            else:
                btc_series = btc_series[:-1] + [marks["BTC"]]
        btc_vol_regime = compute_btc_vol_regime(btc_series)


        tk = StatArbTick(
            book_fetcher=book_fetcher,
            btc_vol_regime=btc_vol_regime,
            cfg=cfg,
            closes_by_ts=closes_by_ts,
            closes_map=closes_map,
            eff_tier0_apr=eff_tier0_apr,
            exit_only=exit_only,
            hl_q=hl_q,
            http_client=http_client,
            info_url=info_url,
            l2_books=l2_books,
            live_marks=live_marks,
            maker_fee_bps_by_coin=maker_fee_bps_by_coin,
            marks=marks,
            obs_utc=obs_utc,
            own_client=own_client,
            prev_idle_ms=prev_idle_ms,
            prev_ms=prev_ms,
            prev_risk_ms=prev_risk_ms,
            rates_h=rates_h,
            retired_open_pair_ids=retired_open_pair_ids,
            signal_pairs=signal_pairs,
            snap_path=snap_path,
            state=state,
            state_dir=state_dir,
            ts_ms=ts_ms,
        )
        build_signals(tk)
        mark_positions(tk)
        apply_nav_guard(tk)
        if not tk.nav_guard_triggered:
            evaluate_exits(tk)
            allocate_pairs(tk)
    finally:
        if own_client and http_client is not None:
            http_client.close()

    return settle_tick(tk)
