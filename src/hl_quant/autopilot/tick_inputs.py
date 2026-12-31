"""Load prior history and collect market inputs for a single portfolio tick."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from hl_quant.common.http import make_client
import pandas as pd

from hl_quant.autopilot.tick_history import _numeric_column
from hl_quant.alpha.cta.crisis_cta import CTA_UNIVERSE
from hl_quant.autopilot.config import (
    HOURS_PER_YEAR,
    AutopilotConfig,
    logger,
)
from hl_quant.autopilot.market_data import (
    _post_info_with_retry,
    builder_venues,
    fetch_hypercore_daily_closes_with_dates,
    fetch_mid_prices,
)
from hl_quant.autopilot.risk_budget import (
    XS,
    PaperRiskPolicy,
    held_cta_symbols,
    marked_xs_book,
)
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, strategy_ids_by_engine
from hl_quant.log_safety import safe_exc_summary
from hl_quant.portfolio.coin_risk import CoinRisk, _last_day, held_symbols, load_coin_risk, refresh_coin_closes
from hl_quant.portfolio.sleeve_trades import without_tail_sweeps

# Time the daily candles of the CTA and of the coin limits may take within one tick (the job has 180 s in all).
CANDLES_BUDGET_S = 30.0
# Stored closes older than this do not stand in for a coin whose candles were not read.
STORED_CLOSES_MAX_AGE_DAYS = 3

# Registry order also defines the stable order of floating-point sums in the rebalance plan.
_ALPHA_SLEEVES = (
    *strategy_ids_by_engine("carry", "pairs", "fixed_rate", "event", "xsec"),
    "mm_as_sleeve",
    "metamodel_paper",
)
_TRADING_SLEEVES = (*_ALPHA_SLEEVES, "crisis_cta")
_ACCELERATED_SLEEVES = frozenset((*strategy_ids_by_engine("pairs", "event", "xsec"), "cross_dex_paper"))
_READINESS_SLEEVES = {
    spec.analytics_id: ("metamodel_paper" if spec.id == "metamodel" else spec.id)
    for spec in STRATEGY_REGISTRY
    if spec.analytics_id and (spec.id in _ALPHA_SLEEVES or spec.id == "metamodel")
}


def _backfill_tick_history(
    state: dict[str, Any],
    cfg: AutopilotConfig,
    data_root: Path,
    ticks_path: Path,
    rebal_path: Path,
) -> None:
    """Reconstruct legacy counters and attribution once, without moving the accepted tick."""
    if rebal_path.is_file() and (
        as_float(state.get("cum_turnover_usd")) <= 0.0
        or as_int(state.get("last_rebalance_ms"), 0) <= 0
        or (
            as_int(state.get("hlp_last_deposit_ts_ms"), 0) <= 0
            and as_float((state.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve")) > 1.0
        )
    ):
        try:
            _rdf = without_tail_sweeps(pd.read_parquet(rebal_path))
            if not _rdf.empty:
                _recs = _rdf.to_dict(orient="records")
                if as_float(state.get("cum_turnover_usd")) <= 0.0:
                    _t_sum = 0.0
                    for _rec in _recs:
                        _tu = _rec.get("turnover_usd")
                        if _tu is not None and math.isfinite(as_float(_tu, float("nan"))):
                            _t_sum += max(0.0, as_float(_tu))
                        else:
                            _t_sum += max(
                                0.0,
                                (as_float(_rec.get("turnover_pct")) / 100.0) * as_float(_rec.get("gross_equity_usd")),
                            )
                    if _t_sum > 0.0:
                        state["cum_turnover_usd"] = round(_t_sum, 2)
                if as_int(state.get("last_rebalance_ms"), 0) <= 0:
                    _ts_col = next((c for c in ("tick_ms", "ts_ms") if c in _rdf.columns), None)
                    if _ts_col is not None:
                        _max_reb_ts = as_int(_numeric_column(_rdf, _ts_col).dropna().max(), 0)
                        if _max_reb_ts > 0:
                            state["last_rebalance_ms"] = _max_reb_ts
                            state["last_rebalance_ts_ms"] = _max_reb_ts
                if (
                    as_int(state.get("hlp_last_deposit_ts_ms"), 0) <= 0
                    and as_float((state.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve")) > 1.0
                ):
                    for _rec in reversed(_recs):
                        _rts = as_int(_rec.get("tick_ms", _rec.get("ts_ms")), 0)
                        _bw_raw = _rec.get("before_weights_json")
                        _aw_raw = _rec.get("after_weights_json")
                        if _rts <= 0 or not isinstance(_bw_raw, str) or not isinstance(_aw_raw, str):
                            continue
                        try:
                            _bw_obj = json.loads(_bw_raw)
                            _aw_obj = json.loads(_aw_raw)
                        except (TypeError, ValueError) as exc:
                            logger.warning(
                                "autopilot_rebalance_weights_json_invalid tick_ms=%d: %s",
                                _rts,
                                safe_exc_summary(exc),
                            )
                            continue
                        if isinstance(_bw_obj, dict) and isinstance(_aw_obj, dict):
                            _hlp_delta = as_float(_aw_obj.get("hlp_savings_reserve")) - as_float(
                                _bw_obj.get("hlp_savings_reserve")
                            )
                            if _hlp_delta >= cfg.hlp_deposit_min_delta_weight:
                                state["hlp_last_deposit_ts_ms"] = _rts
                                break
        except Exception as exc:
            # Intentional broad catch: best-effort legacy state backfill (pandas/pyarrow errors) must not abort the tick.
            logger.warning("autopilot_rebalance_state_backfill_failed path=%s: %s", rebal_path, safe_exc_summary(exc))
    last_ms = as_int(state.get("last_tick_ms"), 0)
    if last_ms <= 0:
        state["sleeve_pnl_backfill_v1"] = True
        state["sleeve_pnl_backfill_v2"] = True
        state["sleeve_pnl_backfill_v3"] = True
    elif not state.get("sleeve_pnl_backfill_v3"):
        try:
            from hl_quant.hl_telemetry_diagnostics import (
                _detect_day0_bootstrap_cost_usd,
                _reconstruct_historical_sleeve_pnl,
                _reconstruct_legacy_null_weight_attribution,
            )

            _reb_df = pd.read_parquet(rebal_path) if rebal_path.is_file() else None
            _ap_ticks_df = pd.read_parquet(ticks_path) if ticks_path.is_file() else None
            _sc_bf = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)
            if as_float(state.get("bootstrap_cost_usd")) <= 0.0 and _ap_ticks_df is not None and not _ap_ticks_df.empty:
                _det_boot = _detect_day0_bootstrap_cost_usd(_ap_ticks_df, _reb_df, starting_capital_usd=_sc_bf)
                if _det_boot > 0.0:
                    state["bootstrap_cost_usd"] = round(_det_boot, 4)

            _gross_eq_bf = as_float(state.get("gross_equity_usd"), as_float(state.get("equity_usd"), _sc_bf))
            _reb_cost_col = (
                "cost_usd"
                if (_reb_df is not None and not _reb_df.empty and "cost_usd" in _reb_df.columns)
                else (
                    "rebalance_cost_usd"
                    if (_reb_df is not None and not _reb_df.empty and "rebalance_cost_usd" in _reb_df.columns)
                    else None
                )
            )
            _rebal_sum_bf = (
                float(_numeric_column(_reb_df, _reb_cost_col).fillna(0.0).abs().sum())
                if (_reb_df is not None and _reb_cost_col is not None)
                else 0.0
            )
            _ap_cum_reb_bf = as_float(state.get("cum_rebalance_cost_usd"))
            _boot_bf = as_float(state.get("bootstrap_cost_usd"))
            if _boot_bf > 0.0 and _ap_cum_reb_bf <= _rebal_sum_bf + _boot_bf * 0.5:
                _eff_reb_bf = max(_ap_cum_reb_bf, _rebal_sum_bf) + _boot_bf
            else:
                _eff_reb_bf = max(_ap_cum_reb_bf, _rebal_sum_bf + _boot_bf)
            _target_gross_sleeve = (_gross_eq_bf - _sc_bf) + _eff_reb_bf

            _cur_spnl = dict(state.get("sleeve_cum_pnl_usd") or {})
            if not state.get("sleeve_pnl_backfill_v2"):
                _hist_pnl = _reconstruct_historical_sleeve_pnl(data_root, state, _reb_df)
                if not state.get("sleeve_pnl_backfill_v1"):
                    for _sk, _sv in _hist_pnl.items():
                        if abs(as_float(_cur_spnl.get(_sk))) < 1e-6 and abs(_sv) >= 1e-6:
                            _cur_spnl[_sk] = round(_sv, 4)
                if _hist_pnl:
                    _merged_spnl = dict(_cur_spnl)
                    for _sk, _sv in _hist_pnl.items():
                        if _sk in _merged_spnl or abs(_sv) >= 0.01:
                            _merged_spnl[_sk] = round(_sv, 4)
                    _cur_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _cur_spnl.values()))
                    _rec_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _merged_spnl.values()))
                    if _rec_gap + 1e-6 < _cur_gap:
                        _cur_spnl = _merged_spnl

            # One-time honest migration for legacy states with early null-weight rebalances:
            # freeze the unlogged pre-schema external-sleeve remainder once instead of extrapolating
            # post-upgrade weights backward across 8+ unlogged rebalances.
            _cur_gap_v3 = abs(_target_gross_sleeve - sum(as_float(v) for v in _cur_spnl.values()))
            if _cur_gap_v3 > 0.50:
                _legacy_v3 = _reconstruct_legacy_null_weight_attribution(
                    data_root,
                    state,
                    _reb_df,
                    target_gross_sleeve_usd=_target_gross_sleeve,
                )
                if _legacy_v3:
                    _v3_gap = abs(_target_gross_sleeve - sum(as_float(v) for v in _legacy_v3.values()))
                    if _v3_gap + 1e-6 < _cur_gap_v3:
                        _cur_spnl = {
                            _sk: round(as_float(_legacy_v3.get(_sk), 0.0), 4)
                            for _sk in (set(_cur_spnl) | set(_legacy_v3))
                        }

            state["sleeve_cum_pnl_usd"] = _cur_spnl
            state["sleeve_pnl_backfill_v1"] = True
            state["sleeve_pnl_backfill_v2"] = True
            state["sleeve_pnl_backfill_v3"] = True
        except Exception as exc:
            # Intentional broad catch: best-effort sleeve PnL backfill across telemetry helpers must not abort the tick.
            logger.warning("autopilot_sleeve_pnl_backfill_failed: %s", safe_exc_summary(exc))


def _read_tick_sleeves(
    data_root: Path,
    cfg: AutopilotConfig,
) -> dict[str, dict[str, Any]]:
    """Attach the readiness caps of the registered model sleeves."""
    if cfg.default_tier0_lending_apr_pct == 5.0 and cfg.tier0_lending_min_tvl_usd == 1_000_000.0:
        sleeves = collect_desk_sleeve_metrics(data_root, default_hlp_apr_pct=cfg.default_hlp_apr_pct)
        if cfg.default_hlp_apr_pct == 0.0 and not (data_root / "hl_hyperevm_yield_stack" / "snapshot.json").is_file():
            if "tier0_lending_reserve" in sleeves:
                sleeves["tier0_lending_reserve"]["apr_pct"] = 0.0
    else:
        sleeves = collect_desk_sleeve_metrics(
            data_root,
            default_hlp_apr_pct=cfg.default_hlp_apr_pct,
            default_tier0_lending_apr_pct=cfg.default_tier0_lending_apr_pct,
            tier0_lending_min_tvl_usd=cfg.tier0_lending_min_tvl_usd,
        )

    if cfg.enforce_readiness_caps:
        try:
            from hl_quant.analytics import desk_payload as _desk_payload

            analytics_payload = _desk_payload.build_desk_analytics_payload(data_root)
            for s_row in (
                analytics_payload.get("leaderboard")
                or analytics_payload.get("strategy_readiness")
                or analytics_payload.get("strategies")
                or []
            ):
                if not isinstance(s_row, dict):
                    continue
                sl_name = _READINESS_SLEEVES.get(str(s_row.get("id") or ""))
                rd = s_row.get("readiness") if isinstance(s_row.get("readiness"), dict) else s_row
                if sl_name and sl_name in sleeves and isinstance(rd, dict):
                    if rd.get("recommended_cap_weight_pct") is not None:
                        sleeves[sl_name]["readiness_cap_weight"] = max(
                            0.0, as_float(rd["recommended_cap_weight_pct"], 0.0) / 100.0
                        )
                    if rd.get("tier") is not None:
                        sleeves[sl_name]["readiness_tier"] = str(rd["tier"])
                    if s_row.get("days_tracked") is not None:
                        sleeves[sl_name]["days_tracked"] = max(
                            int(as_float(sleeves[sl_name].get("days_tracked"), 0.0)),
                            int(as_float(s_row.get("days_tracked"), 0.0)),
                        )
        except Exception as exc:
            # Intentional broad catch: best-effort readiness overlay from the analytics builder must not abort the tick.
            logger.warning("autopilot_readiness_overlay_failed: %s", safe_exc_summary(exc))
    return sleeves


def _resolve_tick_dvol(
    data_root: Path,
    *,
    client: httpx.Client | None,
    now_ms: int,
) -> float | None:
    """The MM queue's level, else Deribit's own (a live price collection only), else the last one the XS book measured."""

    def measured(path: str, section: str | None = None) -> float | None:
        doc = read_json_safe(data_root / path) or {}
        # Each writer stamps the level itself: the XS book also ticks (stops only) without measuring DVOL.
        source = dict_or_empty(doc.get(section)) if section else doc
        level = as_float(source.get("btc_dvol"))
        # A writer that stopped leaves a frozen level, and a frozen level is not a level.
        return level if level > 0 and abs(now_ms - as_int(source.get("observed_at_ms"))) <= 6 * 3_600_000 else None

    level = measured("hl_mm_paper_queue/summary.json")
    if level is None and client is not None:
        from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

        # One shared market snapshot covers all trial profiles. Never reuse a cached
        # value from another clock (for example a historical run in the same worker).
        level, _ratio = fetch_deribit_btc_dvol(client, now_ms=now_ms, cache_ttl_s=0.0, timeout_s=3.0)
    if level is not None and math.isfinite(level) and level > 0:
        return level
    return measured("hl_xs_session_vol_paper/state.json", "dvol_guard")


@dataclass(frozen=True, slots=True)
class TickMarket:
    """Price inputs shared by trials and identity-checked marks for the funded book."""

    closes_map: dict[str, list[float]]
    live_marks: dict[str, float]
    live_funding_map: dict[str, float]
    btc_dvol: float | None
    xs_exposures: dict[str, dict[str, float]] | None
    coin_risk: CoinRisk
    xs_marks: dict[str, Any] | None
    # Legs without a price an ordinary tick accepts (only when ``stop_due``).
    prices_expired: bool = False


def _cta_universe_coins(data_root: Path, cfg: AutopilotConfig) -> list[str]:
    """The CTA symbols the tick collects daily closes for: the universe plus resolved HIP-3 equities."""
    cta_coins: list[str] = list(cfg.cta_universe or CTA_UNIVERSE)
    if cfg.enable_cta_hip3_equities and cfg.cta_hip3_equity_symbols:
        h3_snap = (
            read_json_safe(data_root / "hl_hip3_arb" / "snapshot.json")
            or read_json_safe(data_root / "hl_hip3" / "snapshot.json")
            or {}
        )
        h3_opps = (
            (h3_snap.get("cross_builder_opps") or h3_snap.get("opportunities"))
            if isinstance(h3_snap, dict)
            else None
        )
        want_eq = {s.upper() for s in cfg.cta_hip3_equity_symbols}
        found_eq: set[str] = set()
        if isinstance(h3_opps, list):
            for o in h3_opps:
                if not isinstance(o, dict):
                    continue
                bs = str(o.get("base_symbol") or "").upper()
                ss = str(o.get("short_symbol") or "")
                if bs in want_eq and ss and ss not in cta_coins:
                    cta_coins.append(ss)
                    found_eq.add(bs)
        missing_eq = want_eq - found_eq
        if missing_eq and isinstance(h3_snap, dict):
            top_tradfi = h3_snap.get("top_tradfi_markets")
            if isinstance(top_tradfi, list):
                for m in top_tradfi:
                    if not isinstance(m, dict):
                        continue
                    bs = str(m.get("base_symbol") or "").upper()
                    fs = str(m.get("full_symbol") or "")
                    if bs in missing_eq and fs and fs not in cta_coins:
                        cta_coins.append(fs)
                        missing_eq.discard(bs)
    return cta_coins


def _load_tick_market(
    client: httpx.Client | None,
    *,
    cfg: AutopilotConfig,
    data_root: Path,
    info_url: str,
    daily_closes: dict[str, list[float]] | None,
    market_snapshot: dict[str, Any] | None,
    obs_utc: str,
    ts_ms: int,
    state: dict[str, Any],
    risk_policy: PaperRiskPolicy | None,
    watch_marks: dict[str, Any],
    sleeves: dict[str, dict[str, Any]],
    btc_dvol: float | None,
    stop_due: bool = False,
    hl_down: bool = False,
) -> TickMarket:
    """Prices of one tick. ``stop_due``: a broken issuer waits to be sold, and its PT does not trade on Hyperliquid, so
    old prices of the other legs do not hold the tick back. ``hl_down``: do not even wait for Hyperliquid's answer."""
    live = daily_closes is None and not market_snapshot and not hl_down
    own_client = client is None and live
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    live_marks: dict[str, float] = {}
    try:
        if market_snapshot and daily_closes is None:
            closes_map = market_snapshot["closes"]
            live_marks = market_snapshot["mids"]
            live_funding_map = market_snapshot["funding"]
        elif daily_closes is None and hl_down:
            # The closes stored by the last tick keep the CTA signals in the state; no leg is traded on them.
            stored = dict_or_empty((read_json_safe(data_root / "hl_benchmarks" / "daily_closes.json") or {}).get("benchmarks"))
            cta_coins = _cta_universe_coins(data_root, cfg)
            closes_map = {c: [float(p["close"]) for p in stored[c][-75:]] for c in cta_coins if stored.get(c)}
            live_funding_map = {}
        elif daily_closes is None:
            assert http_client is not None
            cta_coins = _cta_universe_coins(data_root, cfg)
            builder_dexes = builder_venues(cta_coins)
            live_marks = fetch_mid_prices(http_client, info_url, builder_dexes)
            # Fetch live HyperCore + HIP-3 builder perp funding rates so CTA shorts/longs accrue exact signed funding
            live_funding_map: dict[str, float] = {}
            try:
                mc_resp = _post_info_with_retry(http_client, info_url, {"type": "metaAndAssetCtxs"})
                if mc_resp is not None and mc_resp.status_code == 200:
                    mc_body = mc_resp.json()
                    if (
                        isinstance(mc_body, list)
                        and len(mc_body) >= 2
                        and isinstance(mc_body[0], dict)
                        and isinstance(mc_body[1], list)
                    ):
                        for u_item, ctx_item in zip(mc_body[0].get("universe") or [], mc_body[1], strict=False):
                            if isinstance(u_item, dict) and isinstance(ctx_item, dict):
                                cname = str(u_item.get("name") or "").strip().upper()
                                f_hr = as_float(ctx_item.get("funding"), float("nan"))
                                if cname and math.isfinite(f_hr):
                                    live_funding_map[cname] = f_hr * HOURS_PER_YEAR * 100.0
                for bdex in builder_dexes:
                    bmc_resp = _post_info_with_retry(http_client, info_url, {"type": "metaAndAssetCtxs", "dex": bdex})
                    if bmc_resp is not None and bmc_resp.status_code == 200:
                        bmc_body = bmc_resp.json()
                        if (
                            isinstance(bmc_body, list)
                            and len(bmc_body) >= 2
                            and isinstance(bmc_body[0], dict)
                            and isinstance(bmc_body[1], list)
                        ):
                            for u_item, ctx_item in zip(bmc_body[0].get("universe") or [], bmc_body[1], strict=False):
                                if isinstance(u_item, dict) and isinstance(ctx_item, dict):
                                    raw_cname = str(u_item.get("name") or "").strip()
                                    f_hr = as_float(ctx_item.get("funding"), float("nan"))
                                    if raw_cname and math.isfinite(f_hr):
                                        f_apr = f_hr * HOURS_PER_YEAR * 100.0
                                        full_cname = raw_cname if ":" in raw_cname else f"{bdex}:{raw_cname}"
                                        live_funding_map[full_cname] = f_apr
                                        base_part = full_cname.split(":", 1)[-1].upper()
                                        live_funding_map[f"{bdex.lower()}:{base_part}"] = f_apr
            except Exception as exc:
                # Intentional broad catch: best-effort paper-tick enrichment; an injected httpx client/transport may raise anything.
                logger.warning("autopilot_live_funding_fetch_failed: %s", safe_exc_summary(exc))
            # Fetch >=370 completed UTC days so `hl_benchmarks/daily_closes.json` covers full YTD & 1Y,
            # while CTA TSMOM slices the trailing 60 completed daily closes below.
            # NAV, risk cuts and PT stops need prices, not candles, and the job is killed after 180 s: the candles
            # come last and stop at their own deadline. A coin that was not read keeps its stored days.
            candles_deadline = time.monotonic() + CANDLES_BUDGET_S
            dated_bars = fetch_hypercore_daily_closes_with_dates(
                http_client, tuple(cta_coins), lookback_days=370, now_ms=ts_ms, info_url=info_url,
                deadline_s=candles_deadline,
            )
            bench_path = data_root / "hl_benchmarks" / "daily_closes.json"
            existing_benchmarks = dict_or_empty((read_json_safe(bench_path) or {}).get("benchmarks"))
            if dated_bars:
                merged_benchmarks = {**existing_benchmarks, **dated_bars}
                write_json_atomic(
                    bench_path,
                    {"updated_at_utc": obs_utc, "benchmarks": merged_benchmarks},
                )
            oldest = datetime.fromtimestamp(ts_ms / 1000.0 - STORED_CLOSES_MAX_AGE_DAYS * 86_400, tz=timezone.utc)
            for coin in cta_coins:
                if coin not in dated_bars and _last_day(existing_benchmarks.get(coin)) >= oldest.strftime("%Y-%m-%d"):
                    dated_bars[coin] = existing_benchmarks[coin]
            closes_map = {c: [float(p["close"]) for p in pts[-75:]] for c, pts in dated_bars.items() if pts}
            if risk_policy is not None and risk_policy.needs_coin_risk():
                funded = dict_or_empty(state.get("sleeve_allocations_usd"))
                # The promoted pool holds dozens of coins; read them only once the fund owns a share of it.
                books = [k for k in XS if k != "promoted_alpha_pool_paper" or as_float(funded.get(k)) > 0.0]
                # The coin limit covers every sleeve with a net coin delta, Micro-Alpha included.
                symbols = held_symbols(data_root, [f"hl_{name}" for name in (*books, "micro_alpha_paper")])
                refresh_coin_closes(
                    data_root,
                    symbols,
                    lambda coins, days: fetch_hypercore_daily_closes_with_dates(
                        http_client, coins, lookback_days=days, now_ms=ts_ms, info_url=info_url,
                        deadline_s=candles_deadline,
                    ),
                    now_ms=ts_ms,
                )
        else:
            closes_map = dict(daily_closes)
            live_funding_map = {}
        if cfg.enable_cta_regime_gate and btc_dvol is None:
            if daily_closes is None and market_snapshot and "btc_dvol" in market_snapshot:
                # A missing level is also a replay result. Do not fetch a newer one.
                supplied = as_float(market_snapshot["btc_dvol"])
                btc_dvol = supplied if supplied > 0 else None
            else:
                btc_dvol = _resolve_tick_dvol(data_root, client=http_client if live else None, now_ms=ts_ms)
    finally:
        if own_client and http_client is not None:
            http_client.close()

    if market_snapshot is not None and not market_snapshot and not hl_down:
        market_snapshot.update(closes=closes_map, mids=live_marks, funding=live_funding_map)
        if cfg.enable_cta_regime_gate or btc_dvol is not None:
            market_snapshot["btc_dvol"] = btc_dvol
    xs_exposures = None
    xs_marks = None
    if risk_policy or market_snapshot is not None:
        # Mark the same quantities used by the minute watch. Persist the adjusted
        # baseline so the next child ledger update cannot double-book this move.
        marked, xs_exposures, xs_marks = marked_xs_book(
            data_root,
            live_marks,
            state.get("xs_valuation_marks"),
            watch_marks=watch_marks,
            now_ms=ts_ms,
            allocations=state.get("sleeve_allocations_usd") if risk_policy else None,
            stop_only=stop_due,
        )
        for name, equity in marked.items():
            if name in sleeves:
                sleeves[name]["equity_usd"] = equity
    unquoted_cta = stop_due and daily_closes is None and any(
        as_float(live_marks.get(coin)) <= 0.0 for coin in held_cta_symbols(state)
    )
    return TickMarket(
        closes_map=closes_map,
        live_marks=live_marks,
        live_funding_map=live_funding_map,
        btc_dvol=btc_dvol,
        xs_exposures=xs_exposures,
        coin_risk=(
            load_coin_risk(data_root, ts_ms) if risk_policy is not None and risk_policy.needs_coin_risk() else CoinRisk()
        ),
        xs_marks=xs_marks,
        prices_expired=unquoted_cta
        or any(mark.get("expired") for legs in (xs_marks or {}).values() for mark in legs.values()),
    )


@dataclass(frozen=True, slots=True)
class TickContext:
    """Inputs fixed at the start of a tick. Only the staged state and sleeve records are mutable."""

    data_root: Path
    out_dir: Path
    cfg: AutopilotConfig
    epoch_config: AutopilotConfig | dict[str, Any]
    risk_policy: PaperRiskPolicy | None
    ts_ms: int
    obs_utc: str
    ticks_path: Path
    rebal_path: Path
    state: dict[str, Any]
    sleeves: dict[str, dict[str, Any]]
    previous_budget: dict[str, Any]
    prev_ms: int
    prior_deferred_hours: float
    accrual_hours: float
    prev_gross: float
    prev_net: float
    start_cap: float
    cb_halted: bool
    cb_halt_reason: str
    reserve_blocked: bool = False
    # No fresh prices, and a broken issuer to sell: every other position stays as it is.
    stop_only: bool = False
    # Held books without a usable checkpoint, with what is still known of them: marked at their last accepted equity
    # and not traded.
    frozen_books: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    # Hours a book that is back was frozen for: the fund's yield on its margin is still due for them.
    unfrozen_hours: Mapping[str, float] = field(default_factory=dict)

    @property
    def pause_reserve_accrual(self) -> bool:
        previous = dict_or_empty(self.state.get("risk_telemetry"))
        return self.reserve_blocked or bool(dict_or_empty(previous.get("reserve_guard")).get("blocked"))
