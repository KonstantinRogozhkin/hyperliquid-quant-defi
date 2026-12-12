"""``run_autopilot_tick``: one Autopilot allocation/rebalance tick.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any
import httpx

import numpy as np
import pandas as pd

from hl_quant.log_safety import safe_exc_summary
from hl_quant.alpha.cta.crisis_cta import (
    CTA_HIP3_STANDARD_FEE_COINS as CTA_HIP3_STANDARD_FEE_COINS,
    CTA_UNIVERSE as CTA_UNIVERSE,
    _is_cta_regime_active as _is_cta_regime_active,
    compute_crisis_cta_weights as compute_crisis_cta_weights,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS as SLEEVE_RISK_CLUSTERS,
    _allocate_exact_usd as _allocate_exact_usd,
    _apply_hlp_lockup_constraint as _apply_hlp_lockup_constraint,
    _apply_single_step_unwind_cap as _apply_single_step_unwind_cap,
    _enforce_xs_cluster_cap_on_weights as _enforce_xs_cluster_cap_on_weights,
    _project_capped_simplex_weights as _project_capped_simplex_weights,
)
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.storage.fund_ledger import fund_tick
from hl_quant.autopilot.risk_budget import (
    AllocationBudget, PaperRiskPolicy, _position_mark, coin_weights, loss_budget, marked_xs_book, opening_budget, read_watch,
)
from hl_quant.autopilot.config import (
    AutopilotConfig,
    HL_INFO_URL,
    HOURS_PER_YEAR,
    NAV_GUARD_CONFIRM_MS,
    PORTABLE_ALPHA_ELIGIBLE_SLEEVES,
    SLEEVE_CATEGORY,
    SLEEVE_REBALANCE_COST_BPS,
    _append_parquet,
    logger,
)
from hl_quant.autopilot.sleeve_quality import (
    _build_autopilot_smart_regime_summary,
    _clamp_bleeding_sleeve_increases,
    _compute_shrunk_sleeve_quality_scores,
    _sleeve_health_baseline_equity_usd,
)
from hl_quant.autopilot.market_data import (
    _load_local_funding_apr_map,
    _post_info_with_retry,
    builder_venues,
    fetch_mid_prices,
    fetch_hypercore_daily_closes_with_dates,
)
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics, compute_liquidity_ladder
from hl_quant.autopilot.caps import _enforce_post_ewma_hard_caps, _evaluate_promoted_pool_for_autopilot
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap
from hl_quant.autopilot.portable_alpha import (
    _compute_realized_portfolio_ann_vol_pct,
    _evaluate_portable_alpha_overlay_metrics,
    compute_portable_alpha_overlay,
)
from hl_quant.autopilot.expected_returns import (
    compute_rebalance_expected_daily_carry_usd,
    estimate_sleeve_expected_apr_pct,
)
from hl_quant.autopilot.weights import _build_projection_caps, compute_autopilot_target_weights
from hl_quant.autopilot.state import (
    _fee_period_key,
    _heal_legacy_single_period_perf_fee,
    _load_or_init_autopilot_state,
)

# Sleeves `_apply_symmetric_step_clamp` never clamps: Tier-0 absorbs the clamped residual instead.
_STEP_CLAMP_EXEMPT_SLEEVES = frozenset({"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"})


def _rebalance_step_limit_reason(
    sleeve: str,
    *,
    pre_rebal_weight: float,
    target_weight: float,
    max_single_step_unwind_frac: float,
    max_rebalance_step_weight: float,
) -> str | None:
    """Name the per-rebalance limit that kept ``sleeve`` above target on an executed rebalance.

    Two limits can stop a decrease short of target: the fractional single-step unwind cap
    (``max_single_step_unwind_frac < 1``) and the absolute symmetric step clamp
    (``max_rebalance_step_weight > 0``, 0.06 in prod). When both apply, the one that allows the
    smaller decrease is the binding one. Returns ``None`` when neither limit applies.
    """
    excess = max(0.0, pre_rebal_weight) - max(0.0, target_weight)
    allowed_drops: list[tuple[float, str]] = []
    if max_single_step_unwind_frac < 1.0:
        allowed_drops.append(
            (excess * max(0.0, max_single_step_unwind_frac), f"max_single_step_unwind_{int(round(max_single_step_unwind_frac * 100))}pct")
        )
    if max_rebalance_step_weight > 0.0 and sleeve not in _STEP_CLAMP_EXEMPT_SLEEVES:
        step_cap = max(0.005, float(max_rebalance_step_weight))
        if excess > step_cap + 1e-9:
            allowed_drops.append((step_cap, f"max_rebalance_step_{int(round(step_cap * 100))}pct"))
    if not allowed_drops:
        return None
    return min(allowed_drops, key=lambda drop: drop[0])[1]


def run_autopilot_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    state_dir: Path | None = None,
    cfg: AutopilotConfig = AutopilotConfig(),
    now_ms: int | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    info_url: str = HL_INFO_URL,
    btc_dvol: float | None = None,
    enable_dynamic_idle_floor_release: bool | None = None,
    enable_cusum_alpha_brake: bool | None = None,
    risk_policy: PaperRiskPolicy | None = None,
    market_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one idempotent Neutral-Autopilot multi-strategy portfolio tick with deadband rebalancing."""
    directory = state_dir or (data_root / "hl_autopilot")
    with fund_tick(directory) as stage:
        return _run_autopilot_tick_locked(
            client, data_root=data_root, directory=directory, out_dir=stage, cfg=cfg, now_ms=now_ms,
            daily_closes=daily_closes, info_url=info_url, btc_dvol=btc_dvol,
            enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
            enable_cusum_alpha_brake=enable_cusum_alpha_brake, risk_policy=risk_policy, market_snapshot=market_snapshot,
        )


def _run_autopilot_tick_locked(
    client: httpx.Client | None,
    *,
    data_root: Path,
    directory: Path,
    out_dir: Path,
    cfg: AutopilotConfig,
    now_ms: int | None,
    daily_closes: dict[str, list[float]] | None,
    info_url: str,
    btc_dvol: float | None,
    enable_dynamic_idle_floor_release: bool | None,
    enable_cusum_alpha_brake: bool | None,
    risk_policy: PaperRiskPolicy | None,
    market_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_path = out_dir / "state.json"
    ticks_path = out_dir / "ticks.parquet"
    rebal_path = out_dir / "rebalances.parquet"

    if risk_policy:
        cfg = risk_policy.configure(cfg)
    epoch_config = {**cfg.to_dict(), "paper_risk": vars(risk_policy)} if risk_policy else cfg
    state = _load_or_init_autopilot_state(directory / "state.json", cfg, offline=daily_closes is not None)
    _heal_legacy_single_period_perf_fee(state, ticks_path=ticks_path, state_path=state_path, cfg=cfg)
    if rebal_path.is_file() and (
        as_float(state.get("cum_turnover_usd")) <= 0.0
        or as_int(state.get("last_rebalance_ms"), 0) <= 0
        or (
            as_int(state.get("hlp_last_deposit_ts_ms"), 0) <= 0
            and as_float((state.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve")) > 1.0
        )
    ):
        try:
            _rdf = pd.read_parquet(rebal_path)
            if not _rdf.empty:
                _recs = _rdf.to_dict(orient="records")
                if as_float(state.get("cum_turnover_usd")) <= 0.0:
                    _t_sum = 0.0
                    for _rec in _recs:
                        _tu = _rec.get("turnover_usd")
                        if _tu is not None and math.isfinite(as_float(_tu, float("nan"))):
                            _t_sum += max(0.0, as_float(_tu))
                        else:
                            _t_sum += max(0.0, (as_float(_rec.get("turnover_pct")) / 100.0) * as_float(_rec.get("gross_equity_usd")))
                    if _t_sum > 0.0:
                        state["cum_turnover_usd"] = round(_t_sum, 2)
                if as_int(state.get("last_rebalance_ms"), 0) <= 0:
                    _ts_col = next((c for c in ("tick_ms", "ts_ms") if c in _rdf.columns), None)
                    if _ts_col is not None:
                        _max_reb_ts = as_int(pd.to_numeric(_rdf[_ts_col], errors="coerce").dropna().max(), 0)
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
                            _hlp_delta = as_float(_aw_obj.get("hlp_savings_reserve")) - as_float(_bw_obj.get("hlp_savings_reserve"))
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
                float(_reb_df[_reb_cost_col].fillna(0.0).abs().sum())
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
    previous_budget = (state.get("risk_telemetry") or {}).get("loss_budget") or {}
    watch = read_watch(directory, last_ms, ts_ms) if risk_policy else {}
    if watch:
        previous_budget = watch["budget"]
    elif risk_policy and not previous_budget and last_ms:
        previous_budget = opening_budget(out_dir, ts_ms, as_float(state.get("net_equity_usd")))
    urgent = bool(watch.get("urgent"))
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if last_ms > 0 and (
        ts_ms <= last_ms
        or (not urgent and cfg.min_tick_spacing_min > 0 and (ts_ms - last_ms) < cfg.min_tick_spacing_min * 60_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    if (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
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
            from hl_quant import hl_analytics_risk as _ar

            analytics_payload = _ar.build_desk_analytics_payload(data_root)
            _id_to_sleeve = {
                "spot_perp": "spot_perp_paper",
                "cross_dex": "cross_dex_paper",
                "cex_dex_paper": "cex_dex_paper",
                "stat_arb_paper": "stat_arb_paper",
                "hip3_paper": "hip3_paper",
                "boros_paper": "boros_paper",
                "micro_alpha_paper": "micro_alpha_paper",
                "xsec_alpha_paper": "xsec_alpha_paper",
                "xs_funding_shock_paper": "xs_funding_shock_paper",
                "xs_session_vol_paper": "xs_session_vol_paper",
                "xs_clv_pressure_paper": "xs_clv_pressure_paper",
                "xs_funding_vr_paper": "xs_funding_vr_paper",
                "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
                "metamodel": "metamodel_paper",
            }
            for s_row in (
                analytics_payload.get("leaderboard")
                or analytics_payload.get("strategy_readiness")
                or analytics_payload.get("strategies")
                or []
            ):
                if not isinstance(s_row, dict):
                    continue
                sl_name = _id_to_sleeve.get(str(s_row.get("id") or ""))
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

    own_client = client is None and daily_closes is None
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    live_marks: dict[str, float] = {}
    try:
        if market_snapshot and daily_closes is None:
            closes_map = market_snapshot["closes"]
            live_marks = market_snapshot["mids"]
            live_funding_map = market_snapshot["funding"]
        elif daily_closes is None:
            assert http_client is not None
            # Fetch >=370 completed UTC days so `hl_benchmarks/daily_closes.json` covers full YTD & 1Y,
            # while CTA TSMOM slices the trailing 60 completed daily closes below.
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
            dated_bars = fetch_hypercore_daily_closes_with_dates(
                http_client, tuple(cta_coins), lookback_days=370, now_ms=ts_ms, info_url=info_url
            )
            if dated_bars:
                bench_path = data_root / "hl_benchmarks" / "daily_closes.json"
                existing_bench_doc = read_json_safe(bench_path) or {}
                existing_benchmarks = (
                    existing_bench_doc.get("benchmarks")
                    if isinstance(existing_bench_doc.get("benchmarks"), dict)
                    else {}
                )
                merged_benchmarks = {**existing_benchmarks, **dated_bars}
                write_json_atomic(
                    bench_path,
                    {"updated_at_utc": obs_utc, "benchmarks": merged_benchmarks},
                )
            closes_map = {c: [float(p["close"]) for p in pts[-75:]] for c, pts in dated_bars.items() if pts}
            builder_dexes = builder_venues(cta_coins)
            live_marks = fetch_mid_prices(http_client, info_url, builder_dexes)
            # Fetch live HyperCore + HIP-3 builder perp funding rates so CTA shorts/longs accrue exact signed funding
            live_funding_map: dict[str, float] = {}
            try:
                mc_resp = _post_info_with_retry(http_client, info_url, {"type": "metaAndAssetCtxs"})
                if mc_resp is not None and mc_resp.status_code == 200:
                    mc_body = mc_resp.json()
                    if isinstance(mc_body, list) and len(mc_body) >= 2 and isinstance(mc_body[0], dict) and isinstance(mc_body[1], list):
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
                        if isinstance(bmc_body, list) and len(bmc_body) >= 2 and isinstance(bmc_body[0], dict) and isinstance(bmc_body[1], list):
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
        else:
            closes_map = dict(daily_closes)
            live_funding_map = {}
    finally:
        if own_client and http_client is not None:
            http_client.close()

    if market_snapshot is not None and not market_snapshot:
        market_snapshot.update(closes=closes_map, mids=live_marks, funding=live_funding_map)
    watch_marks = watch.get("price_checkpoints") or {}
    xs_exposures = None
    xs_marks = None
    if risk_policy or market_snapshot is not None:
        # Mark the same quantities used by the minute watch. Persist the adjusted
        # baseline so the next child ledger update cannot double-book this move.
        marked, xs_exposures, xs_marks = marked_xs_book(
            data_root, live_marks, state.get("xs_valuation_marks"),
            watch_marks=watch_marks, now_ms=ts_ms,
            allocations=state.get("sleeve_allocations_usd") if risk_policy else None,
        )
        for name, equity in marked.items():
            if name in sleeves:
                sleeves[name]["equity_usd"] = equity
    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prior_deferred_hours = max(0.0, as_float(state.get("nav_guard_deferred_hours")))
    dt_hours = max(0.0, min(cfg.max_accrual_hours, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    # Time-based accruals (HLP reserve yield, CTA perp carry, mgmt fee) skipped by a NAV-guard clamp
    # are carried forward and applied on the next accepted tick instead of being lost.
    accrual_hours = min(cfg.max_accrual_hours, dt_hours + prior_deferred_hours)
    prev_gross = as_float(state.get("gross_equity_usd"), cfg.starting_capital_usd)
    prev_net = as_float(state.get("net_equity_usd"), cfg.starting_capital_usd)
    start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)

    from hl_quant.hl_circuit_breaker import is_entries_halted
    from hl_quant.hl_portfolio_netting import (
        build_autopilot_netting_snapshot,
        compute_rebalance_flow_netting,
    )

    cb_halted, cb_halt_reason = is_entries_halted(data_root, now_ms=ts_ms)

    # 1. Update Crisis-Alpha CTA sleeve MTM & target weights
    raw_cta_st = state.get("cta_state")
    cta_state = dict(raw_cta_st) if isinstance(raw_cta_st, dict) else {}
    prior_cta_net_cost = as_float(cta_state.get("cum_cost_usd"))
    raw_cta_w = cta_state.get("weights")
    prev_cta_w: dict[str, float] = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_cta_w.items()
            if math.isfinite(as_float(v, float("nan")))
        }
        if isinstance(raw_cta_w, dict)
        else {}
    )
    raw_cta_px = cta_state.get("last_closes")
    prev_cta_px: dict[str, float] = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_cta_px.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_cta_px, dict)
        else {}
    )
    cta_state["weights"] = prev_cta_w
    cta_state["last_closes"] = prev_cta_px
    raw_prev_qty = cta_state.get("positions_qty")
    prev_cta_qty: dict[str, float] = (
        {str(k): as_float(v) for k, v in raw_prev_qty.items()} if isinstance(raw_prev_qty, dict) else {}
    )
    alloc_map_prev = state.get("sleeve_allocations_usd")
    cta_alloc_prev = max(0.0, as_float((alloc_map_prev if isinstance(alloc_map_prev, dict) else {}).get("crisis_cta")))

    # Mark with the live mid; if it is unavailable this tick, hold the previous mark (zero return)
    # instead of falling back to a daily close that differs from the live mark the last tick used
    # (which booked a phantom PnL that reversed on the next tick).
    offline_closes = daily_closes is not None
    # A watch belongs to this portfolio only. Keep shared trial inputs and trading signals untouched.
    cta_quotes = dict(live_marks)
    if not offline_closes:
        for coin, qty in prev_cta_qty.items():
            last = prev_cta_px.get(coin, 0.0)
            if qty and last > 0:
                cta_quotes[coin] = _position_mark(
                    as_float(live_marks.get(coin)), last, [last_ms, last, qty],
                    (watch_marks.get("crisis_cta") or {}).get(coin), now_ms=ts_ms, monitoring=False,
                )["price"]
    cta_mark_map: dict[str, float] = {}
    for c, vals in closes_map.items():
        if not vals:
            continue
        raw_last = as_float(vals[-1], 0.0)
        cand_px = (
            raw_last
            if offline_closes  # explicit closes supplied (simulation / backfill): mark with them
            else (as_float(cta_quotes.get(c)) or (as_float(prev_cta_px.get(c)) if as_float(prev_cta_px.get(c)) > 0 else raw_last))
        )
        if math.isfinite(cand_px) and cand_px > 0.0:
            cta_mark_map[c] = cand_px
    for coin in set(prev_cta_w) | set(prev_cta_qty):
        if coin not in cta_mark_map:
            px_live = as_float(cta_quotes.get(coin)) or as_float(prev_cta_px.get(coin))
            if px_live > 0:
                cta_mark_map[coin] = float(px_live)

    cta_tick_ret = 0.0
    cta_px_pnl_usd = 0.0
    eff_prev_cta_qty: dict[str, float] = {}
    drifted_cta_w: dict[str, float] = {}
    if prev_ms > 0 and (prev_cta_w or prev_cta_qty):
        for coin in sorted(set(prev_cta_w) | set(prev_cta_qty)):
            p0 = as_float(prev_cta_px.get(coin))
            p1 = as_float(cta_mark_map.get(coin)) or p0
            if coin in prev_cta_qty:
                q_c = prev_cta_qty[coin]
            elif cta_alloc_prev > 0 and p0 > 0:
                q_c = (cta_alloc_prev * as_float(prev_cta_w.get(coin))) / p0
            else:
                q_c = 0.0
            eff_prev_cta_qty[coin] = q_c
            if cta_alloc_prev > 0 and p1 > 0 and p0 > 0:
                cta_px_pnl_usd += q_c * (p1 - p0)
        if cta_alloc_prev > 0:
            cta_tick_ret = cta_px_pnl_usd / cta_alloc_prev
            cta_mtm_val = max(cta_alloc_prev + cta_px_pnl_usd, 1e-9)
            for coin, q_c in eff_prev_cta_qty.items():
                p1 = as_float(cta_mark_map.get(coin)) or as_float(prev_cta_px.get(coin))
                if abs(q_c) > 1e-12 and p1 > 0:
                    drifted_cta_w[coin] = (q_c * p1) / cta_mtm_val
        else:
            for coin, w in prev_cta_w.items():
                p1 = as_float(cta_mark_map.get(coin), 0.0)
                p0 = as_float(prev_cta_px.get(coin))
                if p1 > 0 and p0 > 0:
                    cta_tick_ret += as_float(w, 0.0) * ((p1 - p0) / p0)

    cta_prev_ref = drifted_cta_w if (prev_ms > 0 and drifted_cta_w) else prev_cta_w
    cta_funding_map = {**_load_local_funding_apr_map(data_root), **live_funding_map}
    raw_short_troughs = cta_state.get("short_troughs")
    prev_short_troughs = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_short_troughs.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_short_troughs, dict)
        else {}
    )
    raw_long_peaks = cta_state.get("long_peaks")
    prev_long_peaks = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_long_peaks.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_long_peaks, dict)
        else {}
    )
    cta_snap = compute_crisis_cta_weights(
        closes_map,
        prev_weights=cta_prev_ref,
        cfg=cfg,
        funding_apr_by_coin=cta_funding_map,
        live_marks=live_marks,
        short_troughs=prev_short_troughs,
        long_peaks=prev_long_peaks,
    )

    def _restrict_cta_to_reductions() -> None:
        clamped_w: dict[str, float] = {}
        unchanged_cb = set(cta_snap.get("unchanged_coins") or [])
        for coin in sorted(set(cta_snap["weights"]) | set(cta_prev_ref)):
            pw = as_float(cta_prev_ref.get(coin), 0.0)
            tw = as_float(cta_snap["weights"].get(coin), 0.0)
            if abs(pw) <= 1e-12:
                nw = 0.0
            elif pw * tw < 0.0:
                nw = 0.0
            elif abs(tw) > abs(pw):
                nw = pw
                unchanged_cb.add(coin)
            else:
                nw = tw
            if abs(nw) > 1e-12:
                clamped_w[coin] = round(nw, 6)
        cta_snap["weights"] = clamped_w
        cb_per_coin_turn = {
            c: round(abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)), 6)
            for c in set(clamped_w) | set(cta_prev_ref)
            if abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)) > 1e-9
        }
        cta_snap["per_coin_turnover"] = cb_per_coin_turn
        cta_snap["turnover"] = round(sum(cb_per_coin_turn.values()), 6)
        cta_snap["gross_leverage"] = round(sum(abs(v) for v in clamped_w.values()), 6)
        cta_snap["net_exposure"] = round(sum(clamped_w.values()), 6)
        cta_snap["unchanged_coins"] = sorted(unchanged_cb)

    def _cta_turnover_rate() -> float:
        per_coin_turn_map = cta_snap.get("per_coin_turnover")
        if cfg.use_sleeve_maker_rebalance_costs and isinstance(per_coin_turn_map, dict) and per_coin_turn_map:
            rate = 0.0
            for c_turn, dw_turn in per_coin_turn_map.items():
                is_gm = ":" in str(c_turn) and str(c_turn) not in CTA_HIP3_STANDARD_FEE_COINS
                bps_c = float(cfg.cta_hip3_growth_turnover_cost_bps) if is_gm else float(cfg.cta_turnover_cost_bps)
                rate += max(0.0, as_float(dw_turn)) * (bps_c / 1e4)
            return rate
        return cta_snap["turnover"] * (cfg.cta_turnover_cost_bps / 1e4)

    cta_reduce_only = cb_halted or (
        risk_policy is not None and previous_budget.get("mode", "normal") != "normal"
        and previous_budget.get("day_utc") == ts_ms // 86_400_000
    )
    if cta_reduce_only:
        _restrict_cta_to_reductions()
    cta_turnover_cost_ret = _cta_turnover_rate()
    # Signed perp carry on the exposure held over the elapsed interval:
    # on Hyperliquid, a long (w > 0) pays positive funding (+w * apr), while a short (w < 0) receives
    # positive funding (+w * apr < 0 cost = positive carry). Fall back to conservative gross cost only
    # when live funding is unavailable for that coin.
    signed_prev_w: dict[str, float] = {}
    if eff_prev_cta_qty and cta_alloc_prev > 0:
        for c, q in eff_prev_cta_qty.items():
            signed_prev_w[c] = (q * as_float(prev_cta_px.get(c))) / cta_alloc_prev
    else:
        for c, w in prev_cta_w.items():
            signed_prev_w[c] = as_float(w, 0.0)
    cta_funding_ret = 0.0
    for c, sw in signed_prev_w.items():
        if abs(sw) <= 1e-12:
            continue
        base_c = c.split(":", 1)[-1].upper()
        if ":" in c:
            dex_pref = c.split(":", 1)[0].lower()
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(f"{dex_pref}:{base_c}"))
        else:
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(base_c))
        if f_apr_found is not None:
            cta_funding_ret += sw * (as_float(f_apr_found, 0.0) / 100.0 / HOURS_PER_YEAR) * accrual_hours
        else:
            cta_funding_ret += abs(sw) * (cfg.cta_funding_cost_apr_pct / 100.0 / HOURS_PER_YEAR) * accrual_hours
    cta_cost_ret = cta_turnover_cost_ret + cta_funding_ret
    tier0_apr_cta = as_float(
        (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
        cfg.default_tier0_lending_apr_pct,
    )
    cta_collateral_yield_ret = 0.0
    cta_idle_share_live = 0.0
    if cfg.enable_cta_collateral_yield:
        cta_gross_lev_prev = sum(abs(sw) for sw in signed_prev_w.values())
        cta_margin_used = cta_gross_lev_prev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_idle_share_live = max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used))
        if accrual_hours > 0.0 and tier0_apr_cta > 0.0:
            cta_collateral_yield_ret = cta_idle_share_live * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
    cta_hist_raw = cta_state.get("return_history")
    cta_hist_rets: list[float] = []
    cta_hist_dts: list[float] = []
    if isinstance(cta_hist_raw, list):
        for rec in cta_hist_raw:
            if not isinstance(rec, dict):
                continue
            r_v = as_float(rec.get("ret"), float("nan"))
            dt_v = as_float(rec.get("dt_h"), float("nan"))
            if math.isfinite(r_v) and math.isfinite(dt_v) and dt_v > 0.0:
                cta_hist_rets.append(r_v)
                cta_hist_dts.append(dt_v)
    eff_btc_dvol = btc_dvol
    if cfg.enable_cta_regime_gate and eff_btc_dvol is None:
        mm_sum = read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json") or {}
        raw_dvol = mm_sum.get("btc_dvol")
        if raw_dvol is None:
            xs_sv_st = read_json_safe(data_root / "hl_xs_session_vol_paper" / "state.json") or {}
            raw_dvol = xs_sv_st.get("btc_dvol") or xs_sv_st.get("last_btc_dvol")
        if raw_dvol is None and daily_closes is None:
            try:
                from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

                raw_dvol = fetch_deribit_btc_dvol(timeout_s=3.0)
            except Exception:
                raw_dvol = None
        if raw_dvol is not None:
            cand_dv = as_float(raw_dvol, float("nan"))
            if math.isfinite(cand_dv) and cand_dv > 0.0:
                eff_btc_dvol = cand_dv
    cta_regime_active = _is_cta_regime_active(closes_map, cfg=cfg, btc_dvol=eff_btc_dvol)
    cta_active_tick = any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values()) and cta_regime_active
    sleeves["crisis_cta"] = {
        "active": cta_active_tick,
        "idle_collateral_swept_share": round(cta_idle_share_live, 4),
        "returns": cta_hist_rets,
        "returns_dt_hours": cta_hist_dts,
    }
    cta_net_ret = cta_tick_ret - cta_cost_ret + cta_collateral_yield_ret
    new_last_closes = dict(cta_mark_map)
    for coin, w in prev_cta_w.items():
        if abs(as_float(w, 0.0)) > 1e-9 and coin not in new_last_closes:
            preserved_px = as_float(live_marks.get(coin)) or as_float(prev_cta_px.get(coin))
            if preserved_px > 0:
                new_last_closes[coin] = preserved_px
    for coin, a_det in cta_snap["assets"].items():
        sig_close = as_float(a_det.get("last_close")) or as_float(prev_cta_px.get(coin)) or as_float(new_last_closes.get(coin))
        if as_float(a_det.get("last_close")) <= 0 and sig_close > 0:
            a_det["last_close"] = round(sig_close, 6)
        mark_val = as_float(cta_mark_map.get(coin)) or as_float(new_last_closes.get(coin)) or sig_close
        a_det["mark_px"] = round(mark_val, 6)

    # 2. Compute target master weights (hedge-gate HLP cap > unhedged_hlp_reserve_cap via hl_hlp_hedge/snapshot.json)
    eff_max_hlp_weight = cfg.max_hlp_reserve_weight
    if eff_max_hlp_weight > cfg.unhedged_hlp_reserve_cap:
        hlp_hedge_snap = read_json_safe(data_root / "hl_hlp_hedge" / "snapshot.json")
        nd_raw = (
            hlp_hedge_snap.get("hlp_net_directional_pct", hlp_hedge_snap.get("net_delta_pct"))
            if isinstance(hlp_hedge_snap, dict)
            else None
        )
        if nd_raw is None or abs(as_float(nd_raw, 999.0)) > 5.0:
            eff_max_hlp_weight = cfg.unhedged_hlp_reserve_cap
    eff_cfg = (
        cfg
        if eff_max_hlp_weight == cfg.max_hlp_reserve_weight
        else replace(cfg, max_hlp_reserve_weight=eff_max_hlp_weight)
    )
    prev_alloc_for_hlp = alloc_map_prev if isinstance(alloc_map_prev, dict) else {}
    prev_alloc_tot_hlp = sum(max(0.0, as_float(v)) for v in prev_alloc_for_hlp.values())
    prev_hlp_w = (
        max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve"))) / prev_alloc_tot_hlp
        if prev_alloc_tot_hlp > 0.0
        else max(0.0, as_float((state.get("actual_weights") or {}).get("hlp_savings_reserve")))
    )
    _pre_hlp_lockup_ms = int(round(max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0))
    _pre_raw_tranches = state.get("hlp_tranches")
    _pre_locked_hlp_usd = 0.0
    _pre_is_initial = not (isinstance(alloc_map_prev, dict) and bool(alloc_map_prev))
    if not _pre_is_initial and _pre_hlp_lockup_ms > 0 and prev_hlp_w > 1e-6:
        if isinstance(_pre_raw_tranches, list) and _pre_raw_tranches:
            _pre_locked_hlp_usd = sum(
                max(0.0, as_float(t.get("amount_usd")))
                for t in _pre_raw_tranches
                if isinstance(t, dict)
                and as_int(t.get("ts_ms"), 0) > 0
                and (ts_ms - as_int(t.get("ts_ms"), 0)) < _pre_hlp_lockup_ms
            )
        elif as_int(state.get("hlp_last_deposit_ts_ms"), 0) > 0 and (
            ts_ms - as_int(state.get("hlp_last_deposit_ts_ms"), 0)
        ) < _pre_hlp_lockup_ms:
            _pre_locked_hlp_usd = max(0.0, as_float(prev_alloc_for_hlp.get("hlp_savings_reserve")))
    _pre_locked_hlp_w = (
        round(min(prev_hlp_w, _pre_locked_hlp_usd / max(prev_alloc_tot_hlp, 1.0)), 4)
        if prev_alloc_tot_hlp > 0.0 and _pre_locked_hlp_usd > 1e-2
        else 0.0
    )
    _pre_hlp_lockup_active = bool((not _pre_is_initial) and _pre_locked_hlp_w > 1e-6)
    smart_autopilot_regime_summary = _build_autopilot_smart_regime_summary(
        data_root,
        btc_dvol=eff_btc_dvol,
        cta_snap=cta_snap,
        closes_map=closes_map,
    )
    dynamic_idle_floor_telemetry: dict[str, Any] = {}
    cusum_decay_telemetry: dict[str, Any] = {}
    post_ewma_floors: dict[str, float] = {}
    target_weights = compute_autopilot_target_weights(
        sleeves,
        cta_active=cta_active_tick,
        cfg=eff_cfg,
        prev_hlp_weight=prev_hlp_w,
        hlp_lockup_active=_pre_hlp_lockup_active,
        locked_hlp_weight=_pre_locked_hlp_w,
        btc_dvol=eff_btc_dvol,
        daily_closes=closes_map,
        enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
        idle_floor_release_telemetry_out=dynamic_idle_floor_telemetry,
        enable_cusum_alpha_brake=enable_cusum_alpha_brake,
        cusum_decay_telemetry_out=cusum_decay_telemetry,
        now_ms=ts_ms,
        protected_floors_out=post_ewma_floors,
    )

    alloc_usd: dict[str, float] = dict(state.get("sleeve_allocations_usd") or {})
    last_eq_map: dict[str, float] = dict(state.get("last_sleeve_equities") or {})
    raw_last_sources = state.get("last_sleeve_sources")
    last_sleeve_sources: dict[str, str] = (
        {str(k): str(v) for k, v in raw_last_sources.items() if str(v).strip()}
        if isinstance(raw_last_sources, dict)
        else {}
    )
    raw_last_dep = state.get("last_sleeve_deployed_fracs")
    last_sleeve_deployed_fracs: dict[str, float] = (
        {str(k): max(0.0, min(1.0, as_float(v))) for k, v in raw_last_dep.items()}
        if isinstance(raw_last_dep, dict)
        else {}
    )
    raw_last_idle_yield = state.get("last_sleeve_idle_yield_usd")
    last_sleeve_idle_yield_usd: dict[str, float] = (
        {str(k): max(0.0, as_float(v)) for k, v in raw_last_idle_yield.items()}
        if isinstance(raw_last_idle_yield, dict)
        else {}
    )
    raw_prev_overlay = state.get("portable_alpha_overlay_usd")
    prev_overlay_usd: dict[str, float] = (
        {
            str(k): max(0.0, as_float(v))
            for k, v in raw_prev_overlay.items()
            if str(k) in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and as_float(v) > 1e-2
        }
        if isinstance(raw_prev_overlay, dict)
        else {}
    )
    is_initial = prev_ms == 0 or not alloc_usd

    sleeve_tick_pnl: dict[str, float] = {}
    nav_guard_triggered = False
    nav_guard_reason = ""
    tick_yield_collateral_usd = 0.0
    tick_margin_netting_recycle_usd = 0.0
    tick_portable_alpha_net_pnl_usd = 0.0
    tick_portable_alpha_opp_cost_usd = 0.0

    from hl_quant.hl_capital_efficiency import (
        HARD_MAX_SUSDE_NAV_SHARE,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    cta_gross_lev_for_collat = sum(abs(sw) for sw in signed_prev_w.values())
    cta_locked_share_for_collat = min(1.0, cta_gross_lev_for_collat * max(0.05, cfg.cta_margin_requirement_ratio))
    eff_cta_idle_for_collat = max(cta_idle_share_live, 1.0 - cta_locked_share_for_collat)
    t0_info_collat = sleeves.get("tier0_lending_reserve") or {}
    live_usdh_collat_apr = as_float(t0_info_collat.get("live_hyperliquid_earn_usdc_apy_pct"), 0.0)
    live_susde_collat_apr = as_float(t0_info_collat.get("live_susde_apr_pct"), 0.0)
    yield_collat_cfg = YieldCollateralConfig(
        usdh_tbill_apr_pct=live_usdh_collat_apr if live_usdh_collat_apr > 0.0 else cfg.yield_collateral_usdh_apr_pct,
        susde_apr_pct=live_susde_collat_apr if live_susde_collat_apr > 0.0 else cfg.yield_collateral_susde_apr_pct,
        cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
        max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
    )
    # Use strictly causal prior-interval deployed_frac (persisted at tick t-1) for elapsed interval accrual
    # so mid-interval opens/closes never retroactively earn or erase collateral yield over accrual_hours.
    prior_sleeves_for_collat: dict[str, dict[str, Any]] = {}
    for s_k, s_info in sleeves.items():
        if not isinstance(s_info, dict):
            continue
        prior_dep = last_sleeve_deployed_fracs.get(s_k, 0.0)
        prior_sleeves_for_collat[s_k] = {**s_info, "deployed_frac": prior_dep}
    prev_rt_net = state.get("risk_telemetry") if isinstance(state.get("risk_telemetry"), dict) else {}
    prev_freed_margin_causal = (
        max(0.0, as_float(prev_rt_net.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_prev_alloc_usd: dict[str, float] = {
        k: max(0.0, as_float(alloc_usd.get(k))) + prev_overlay_usd.get(k, 0.0)
        for k in (set(alloc_usd) | set(prev_overlay_usd))
    }
    cap_eff_pre = compute_yield_collateral_layer(
        effective_prev_alloc_usd,
        prior_sleeves_for_collat,
        portfolio_nav_usd=prev_gross,
        cta_idle_collateral_share=eff_cta_idle_for_collat,
        cta_gross_leverage=cta_gross_lev_for_collat,
        freed_hc_margin_usd=prev_freed_margin_causal,
        cfg=yield_collat_cfg,
    )

    if is_initial and risk_policy:
        initial_budget = AllocationBudget.from_book(risk_policy, data_root, cta_snap, "normal", 1.0, xs_exposures)
        target_weights = initial_budget.limit(target_weights, {})
    cta_entry_cost = 0.0
    if is_initial:
        if cb_halted:
            alloc_usd = {
                k: (round(prev_gross, 2) if k == "tier0_lending_reserve" else 0.0)
                for k in target_weights
            }
        else:
            alloc_usd = {k: round(prev_gross * w, 2) for k, w in target_weights.items()}
            # Opening the CTA book is not free: charge its entry turnover cost on the bootstrap tick.
            cta_entry_cost = round(alloc_usd.get("crisis_cta", 0.0) * cta_turnover_cost_ret, 4)
            if cta_entry_cost > 0:
                alloc_usd["crisis_cta"] = round(alloc_usd["crisis_cta"] - cta_entry_cost, 4)
                cta_state["cum_cost_usd"] = round(as_float(cta_state.get("cum_cost_usd"), 0.0) + cta_entry_cost, 4)
                sleeve_tick_pnl["crisis_cta"] = round(-cta_entry_cost, 4)
        for name, info_s in sleeves.items():
            if name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta") and "equity_usd" in info_s:
                last_eq_map[name] = as_float(info_s.get("equity_usd"), 0.0)
                if info_s.get("ledger_source"):
                    last_sleeve_sources[name] = str(info_s["ledger_source"])
            if isinstance(info_s, dict) and "deployed_frac" in info_s:
                last_sleeve_deployed_fracs[name] = max(0.0, min(1.0, as_float(info_s.get("deployed_frac"), 0.0)))
            if isinstance(info_s, dict) and "cum_idle_yield_usd" in info_s:
                last_sleeve_idle_yield_usd[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
    else:
        # Accrue sleeve-level returns onto existing allocations
        raw_pnl_total = 0.0
        provisional_alloc = dict(alloc_usd)
        provisional_last_eq_map = dict(last_eq_map)
        provisional_last_sources = dict(last_sleeve_sources)
        provisional_last_idle_yield = dict(last_sleeve_idle_yield_usd)
        for name, cur_alloc in alloc_usd.items():
            ov_prev_u = prev_overlay_usd.get(name, 0.0)
            if cur_alloc <= 0 and ov_prev_u <= 0.0:
                sleeve_tick_pnl[name] = 0.0
                continue
            r = 0.0
            r_idle_sleeve = 0.0
            ov_eligible_step = False
            if name == "tier0_lending_reserve":
                tier0_apr = as_float(
                    (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
                    cfg.default_tier0_lending_apr_pct,
                )
                r = (tier0_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hlp_savings_reserve":
                hlp_apr = as_float(sleeves["hlp_savings_reserve"].get("apr_pct"), cfg.default_hlp_apr_pct)
                r = (hlp_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hyperevm_yield_stack":
                ys_alloc_w = cur_alloc / max(prev_gross, 1.0)
                ys_apr, _ = _compute_yield_stack_blended_apr(
                    eff_cfg,
                    sleeves.get("tier0_lending_reserve") or {},
                    ys_alloc_w,
                )
                r = (ys_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "crisis_cta":
                r = cta_net_ret
            elif name in sleeves:
                prev_s_eq = as_float(last_eq_map.get(name), 0.0)
                cur_eq = as_float(sleeves[name].get("equity_usd"), prev_s_eq)
                cur_src = str(sleeves[name].get("ledger_source") or "").strip()
                prev_src = str(last_sleeve_sources.get(name) or "").strip()
                cur_idle_y = max(0.0, as_float(sleeves[name].get("cum_idle_yield_usd"), 0.0))
                prev_idle_y = last_sleeve_idle_yield_usd.get(name)
                source_changed = bool(
                    cur_src
                    and (
                        (prev_src and cur_src != prev_src)
                        or (not prev_src and name == "mm_as_sleeve" and cur_src == "hl_mm_paper_queue" and name in last_eq_map)
                    )
                )
                if source_changed or prev_s_eq <= 0.0:
                    # Rebase equity baseline on ledger source migration (e.g. hl_mm_testnet -> hl_mm_paper_queue)
                    # so cross-portfolio equity differences are never booked as phantom returns.
                    prev_s_eq = cur_eq
                    r = 0.0
                else:
                    r = (cur_eq - prev_s_eq) / prev_s_eq
                    ov_eligible_step = bool(ov_prev_u > 0.0 and name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES)
                    if ov_eligible_step:
                        if prev_idle_y is not None and cur_idle_y >= prev_idle_y - 1e-9:
                            r_idle_sleeve = max(0.0, cur_idle_y - prev_idle_y) / prev_s_eq
                        else:
                            # Conservative fallback when upgrading from state without last_sleeve_idle_yield_usd
                            prior_dep_fb = last_sleeve_deployed_fracs.get(name, 0.0)
                            sw_fb = max(0.0, min(1.0, as_float(sleeves[name].get("swept_share"), max(0.0, 1.0 - prior_dep_fb - 0.02))))
                            r_idle_sleeve = sw_fb * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                provisional_last_eq_map[name] = cur_eq
                provisional_last_idle_yield[name] = cur_idle_y
                if cur_src:
                    provisional_last_sources[name] = cur_src
            pnl = cur_alloc * r
            if ov_eligible_step and ov_prev_u > 0.0:
                # Invariant 2: Unfunded overlay earns PURE excess trading alpha (r - r_idle) ONLY,
                # minus the exact Tier-0 opportunity cost of the incremental margin pulled into HyperCore.
                r_excess_alpha = r - r_idle_sleeve
                ov_margin_prev = ov_prev_u * last_sleeve_deployed_fracs.get(name, 0.0)
                ov_opp_cost_u = ov_margin_prev * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                ov_net_step_u = ov_prev_u * r_excess_alpha - ov_opp_cost_u
                if math.isfinite(ov_net_step_u):
                    pnl += ov_net_step_u
                    tick_portable_alpha_net_pnl_usd += ov_net_step_u
                    tick_portable_alpha_opp_cost_usd += ov_opp_cost_u
            if cfg.enable_yield_bearing_margin_collateral and accrual_hours > 0.0:
                inc_collat_apr = as_float(cap_eff_pre.per_sleeve_incremental_apr_pct.get(name), 0.0)
                if inc_collat_apr > 0.0:
                    eff_collat_base = cur_alloc + (ov_prev_u if ov_eligible_step else 0.0)
                    collat_step_usd = eff_collat_base * (inc_collat_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
                    if math.isfinite(collat_step_usd) and collat_step_usd > 0.0:
                        pnl += collat_step_usd
                        tick_yield_collateral_usd += collat_step_usd
            sleeve_tick_pnl[name] = round(pnl, 4) if math.isfinite(pnl) else 0.0
            provisional_alloc[name] = max(0.0, cur_alloc + pnl) if math.isfinite(pnl) else cur_alloc
            raw_pnl_total += pnl

        # Causal standing cross-sleeve margin netting recycle: accrue Tier-0 yield ONLY on the exact
        # recycled_hc_margin_usd already deducted from cap_eff_pre so no dollar earns both yields.
        if cfg.enable_standing_margin_netting_recycle and accrual_hours > 0.0 and tier0_apr_cta > 0.0:
            recycled_principal = max(0.0, as_float(cap_eff_pre.recycled_hc_margin_usd, 0.0))
            if recycled_principal > 1e-2:
                netting_recycle_usd = recycled_principal * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * accrual_hours
                if math.isfinite(netting_recycle_usd) and netting_recycle_usd > 0.0:
                    tick_margin_netting_recycle_usd = netting_recycle_usd
                    sleeve_tick_pnl["tier0_lending_reserve"] = round(
                        as_float(sleeve_tick_pnl.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd, 4
                    )
                    provisional_alloc["tier0_lending_reserve"] = (
                        as_float(provisional_alloc.get("tier0_lending_reserve"), 0.0) + netting_recycle_usd
                    )
                    raw_pnl_total += netting_recycle_usd

        # The scheduler can see a loss before the minute watcher. Check the
        # marked fund before committing CTA turnover, quantities or history.
        if risk_policy and not cta_reduce_only and cta_alloc_prev > 0:
            proposed_nav = prev_net * sum(provisional_alloc.values()) / max(prev_gross, 1.0)
            decision = loss_budget(previous_budget, now_ms=ts_ms, prev_net=prev_net, marked_net=proposed_nav)
            if decision["mode"] != "normal":
                cta_reduce_only = True
                _restrict_cta_to_reductions()
                sleeves["crisis_cta"]["active"] = bool(cta_snap["weights"]) and cta_regime_active
                reduced_rate = _cta_turnover_rate()
                # Undo the estimated cost of orders which will no longer execute.
                saved_fees = (cta_turnover_cost_ret - reduced_rate) * cta_alloc_prev
                cta_turnover_cost_ret = reduced_rate
                cta_cost_ret = reduced_rate + cta_funding_ret
                cta_net_ret = cta_tick_ret - cta_cost_ret + cta_collateral_yield_ret
                provisional_alloc["crisis_cta"] = max(0.0, provisional_alloc["crisis_cta"] + saved_fees)
                sleeve_tick_pnl["crisis_cta"] = round(sleeve_tick_pnl["crisis_cta"] + saved_fees, 4)
                raw_pnl_total += saved_fees

        # Keep equity baselines fresh for zero-allocated sleeves too, so a later allocation
        # into them does not credit Autopilot with returns earned before it held the sleeve.
        for name, info_s in sleeves.items():
            if (
                name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
                and "equity_usd" in info_s
                and as_float(alloc_usd.get(name)) <= 0
            ):
                eq_s_val = as_float(info_s.get("equity_usd"), as_float(provisional_last_eq_map.get(name), 0.0))
                if eq_s_val > 0.0:
                    provisional_last_eq_map[name] = eq_s_val
                if "cum_idle_yield_usd" in info_s:
                    provisional_last_idle_yield[name] = max(0.0, as_float(info_s.get("cum_idle_yield_usd"), 0.0))
                if info_s.get("ledger_source"):
                    provisional_last_sources[name] = str(info_s["ledger_source"])
        # Bounded NAV Sanity Guard: clamp a jump once; if it persists on a tick >= 1h later, accept it.
        # Baselines (sleeve equities, CTA closes) are not advanced on a clamp, so the accepting tick
        # credits the full move; without confirmation a genuine jump froze NAV and rebalancing forever.
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        raw_ret_pct = (raw_pnl_total / prev_gross * 100.0) if prev_gross > 0 else 0.0
        jump_exceeded = (
            prev_gross > 0
            and (
                (not math.isfinite(raw_ret_pct))
                or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
            )
        )
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = math.isfinite(raw_ret_pct) and (
                nav_guard_pending_ret is None
                or (
                    (raw_ret_pct * nav_guard_pending_ret) > 0.0
                    and abs(raw_ret_pct - nav_guard_pending_ret)
                    <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
                )
            )
            if confirmed:
                nav_guard_reason = (
                    f"Master NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                    "accepted as genuine"
                )
                jump_exceeded = False
                nav_guard_pending = None
                nav_guard_pending_ret = None
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        state["nav_guard_pending_ms"] = nav_guard_pending if jump_exceeded else None
        state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret if jump_exceeded else None
        state["last_clamped_ms"] = ts_ms if jump_exceeded else 0
        state["nav_guard_deferred_hours"] = round(accrual_hours, 6) if jump_exceeded else 0.0
        if jump_exceeded:
            nav_guard_triggered = True
            nav_guard_reason = (
                "Master NAV jump non-finite; skipping MTM & rebalance"
                if not math.isfinite(raw_ret_pct)
                else (
                    f"Master NAV jump {raw_ret_pct:+.2f}% exceeded "
                    f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; skipping MTM & rebalance"
                )
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            sleeve_tick_pnl = {k: 0.0 for k in alloc_usd}
        else:
            alloc_usd = provisional_alloc
            last_eq_map = provisional_last_eq_map
            last_sleeve_sources = provisional_last_sources
            last_sleeve_idle_yield_usd = provisional_last_idle_yield
            last_sleeve_deployed_fracs = {
                str(sn): max(0.0, min(1.0, as_float(si.get("deployed_frac"), 0.0)))
                for sn, si in sleeves.items()
                if isinstance(si, dict) and "deployed_frac" in si
            }
            cta_state["cum_pnl_usd"] = round(as_float(cta_state.get("cum_pnl_usd"), 0.0) + cta_alloc_prev * cta_tick_ret, 4)
            cta_state["cum_cost_usd"] = round(as_float(cta_state.get("cum_cost_usd"), 0.0) + cta_alloc_prev * cta_cost_ret, 4)
            if accrual_hours > 0.0 and math.isfinite(cta_net_ret):
                hist_list = list(cta_state.get("return_history") or []) if isinstance(cta_state.get("return_history"), list) else []
                hist_list.append({"dt_h": round(accrual_hours, 4), "ret": round(cta_net_ret, 8)})
                cta_state["return_history"] = hist_list[-500:]
                cta_hist_rets.append(round(cta_net_ret, 8))
                cta_hist_dts.append(round(accrual_hours, 4))
                sleeves["crisis_cta"]["returns"] = cta_hist_rets[-500:]
                sleeves["crisis_cta"]["returns_dt_hours"] = cta_hist_dts[-500:]

    # 3. Deadband Rebalance check
    gross_before_rebal = sum(alloc_usd.values())
    # Preserve any currently held non-zero sleeve in target_weights (with target 0.0) so actual_weights,
    # drift checks, turnover math, and <5% dust unwinds never silently drop retired sleeves.
    for held_k, held_v in alloc_usd.items():
        if as_float(held_v) > 1.0 and held_k not in target_weights:
            target_weights[held_k] = 0.0

    actual_weights = {
        k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
    }
    pre_rebal_actual_weights = dict(actual_weights)
    prev_actual_w_snap = state.get("actual_weights") if isinstance(state.get("actual_weights"), dict) else {}
    market_nav_drift_pct = (
        round(
            0.5
            * sum(
                abs(actual_weights.get(k, 0.0) - as_float(prev_actual_w_snap.get(k), 0.0))
                for k in (set(actual_weights) | set(prev_actual_w_snap))
            )
            * 100.0,
            2,
        )
        if not is_initial and prev_actual_w_snap
        else 0.0
    )

    internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    total_res_w = (
        actual_weights.get("tier0_lending_reserve", 0.0)
        + actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("hyperevm_yield_stack", 0.0)
    )
    actual_look_through_hlp = (
        actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
    )

    cta_active_now = any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values())
    hlp_last_deposit_ts_ms = as_int(state.get("hlp_last_deposit_ts_ms"), 0)
    pre_rebal_hlp_deposit_ts_ms = hlp_last_deposit_ts_ms
    hlp_lockup_ms = int(round(max(0.0, cfg.hlp_lockup_hours) * 3_600_000.0))
    cur_hlp_usd_pre = max(0.0, as_float(alloc_usd.get("hlp_savings_reserve"), 0.0))
    raw_tranches = state.get("hlp_tranches")
    hlp_tranches: list[dict[str, Any]] = (
        [
            {"ts_ms": as_int(t.get("ts_ms"), 0), "amount_usd": round(as_float(t.get("amount_usd")), 4)}
            for t in raw_tranches
            if isinstance(t, dict) and as_int(t.get("ts_ms"), 0) > 0 and as_float(t.get("amount_usd")) > 1e-6
        ]
        if isinstance(raw_tranches, list)
        else []
    )
    if cur_hlp_usd_pre <= 1e-6:
        hlp_tranches = []
    elif not hlp_tranches and hlp_last_deposit_ts_ms > 0:
        hlp_tranches = [{"ts_ms": hlp_last_deposit_ts_ms, "amount_usd": round(cur_hlp_usd_pre, 4)}]
    elif hlp_tranches:
        tr_sum = sum(t["amount_usd"] for t in hlp_tranches)
        if tr_sum > 1e-6 and abs(cur_hlp_usd_pre - tr_sum) > 1e-4:
            scale_tr = cur_hlp_usd_pre / tr_sum
            hlp_tranches = [
                {"ts_ms": t["ts_ms"], "amount_usd": round(t["amount_usd"] * scale_tr, 4)}
                for t in hlp_tranches
                if t["amount_usd"] * scale_tr > 1e-6
            ]
    hlp_dust_usd = max(10.0, 0.0005 * gross_before_rebal)
    locked_tranches_pre = [
        t for t in hlp_tranches if hlp_lockup_ms > 0 and (ts_ms - t["ts_ms"]) < hlp_lockup_ms and t["amount_usd"] > 1e-6
    ]
    locked_hlp_usd = sum(t["amount_usd"] for t in locked_tranches_pre)
    locked_hlp_weight = round(
        min(actual_weights.get("hlp_savings_reserve", 0.0), locked_hlp_usd / max(gross_before_rebal, 1.0)),
        6,
    )
    hlp_lockup_active = bool(
        (not is_initial)
        and hlp_lockup_ms > 0
        and locked_hlp_usd >= hlp_dust_usd
        and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6
    )
    newest_locked_ts_ms = max((t["ts_ms"] for t in locked_tranches_pre), default=pre_rebal_hlp_deposit_ts_ms)
    pre_rebal_hlp_lockup_remaining_h = (
        round(max(0.0, (hlp_lockup_ms - max(0, ts_ms - newest_locked_ts_ms)) / 3_600_000.0), 2)
        if hlp_lockup_active
        else 0.0
    )

    _trading_sleeve_keys = (
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
        "crisis_cta",
    )
    # Build expected-APR map & 0-position set for lockup priority waterfall and feasibility check
    t0_info_lock = sleeves.get("tier0_lending_reserve") or {}
    t0_apr_lock = as_float(t0_info_lock.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
    lockup_expected_apr: dict[str, float] = {}
    lockup_zero_pos: set[str] = set()
    for sk in set(target_weights) | set(actual_weights):
        if sk == "hyperevm_yield_stack":
            ys_b_apr, _ = _compute_yield_stack_blended_apr(
                eff_cfg, t0_info_lock, max(target_weights.get(sk, 0.0), actual_weights.get(sk, 0.0), 0.05)
            )
            lockup_expected_apr[sk] = ys_b_apr
        elif sk in ("tier0_lending_reserve", "hlp_savings_reserve"):
            lockup_expected_apr[sk] = as_float((sleeves.get(sk) or {}).get("apr_pct"), t0_apr_lock)
        else:
            lockup_expected_apr[sk] = estimate_sleeve_expected_apr_pct(
                sk, sleeves, cfg=eff_cfg, tier0_apr_pct=t0_apr_lock
            )
            if sk != "crisis_cta" and int(as_float((sleeves.get(sk) or {}).get("positions_count"), 0.0)) == 0:
                lockup_zero_pos.add(sk)
    eff_min_master_t0_breach = float(eff_cfg.min_tier0_reserve_weight)
    if eff_cfg.min_lookthrough_tier0_weight > 0.0:
        child_swept_t0_act = sum(
            max(0.0, actual_weights.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
            for sk in actual_weights
            if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        eff_min_master_t0_breach = max(
            0.0,
            min(eff_cfg.min_tier0_reserve_weight, eff_cfg.min_lookthrough_tier0_weight - child_swept_t0_act),
        )
    lockup_t0_floor = (
        min(eff_cfg.min_tier0_lockup_floor_weight, eff_min_master_t0_breach)
        if eff_cfg.min_tier0_lockup_floor_weight > 0.0
        else 0.0
    )
    preview_locked_w, _ = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=hlp_lockup_active,
        max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=internal_hlp_share,
        locked_hlp_weight=locked_hlp_weight,
        min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
        cta_active=cta_active_now,
        sleeve_expected_apr=lockup_expected_apr,
        zero_position_sleeves=lockup_zero_pos,
        min_tier0_floor_under_lockup=lockup_t0_floor,
    )
    cta_cap_breach = actual_weights.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight + 0.005
    tier0_floor_shortfall = actual_weights.get("tier0_lending_reserve", 0.0) < eff_min_master_t0_breach - 0.02
    # Prevent perpetual 4h hard_breach churn loop while HLP 96h lockup makes raising tier0 infeasible
    tier0_floor_reducible = (not hlp_lockup_active) or (
        preview_locked_w.get("tier0_lending_reserve", 0.0) >= actual_weights.get("tier0_lending_reserve", 0.0) + 0.01
    )
    reserve_floor_breach = (
        total_res_w < eff_cfg.min_reserve_weight - 0.02
        or (tier0_floor_shortfall and tier0_floor_reducible)
    )
    hlp_cap_excess = actual_look_through_hlp - (eff_cfg.max_hlp_reserve_weight + 0.005)
    unlocked_hlp_excess = max(0.0, actual_weights.get("hlp_savings_reserve", 0.0) - locked_hlp_weight)
    hlp_cap_reducible = (
        (not hlp_lockup_active)
        or (unlocked_hlp_excess > 0.005)
        or (actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share > 0.005)
    )
    hlp_cap_breach = (hlp_cap_excess > 0.0) and hlp_cap_reducible
    actual_xs_cluster_w = sum(
        max(0.0, as_float(actual_weights.get(k), 0.0))
        for k in actual_weights
        if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster"
    )
    xs_cluster_cap_breach = bool(
        eff_cfg.max_xs_cluster_weight > 0.0
        and actual_xs_cluster_w > eff_cfg.max_xs_cluster_weight + 0.005
    )
    pap_grad_tick = _evaluate_promoted_pool_for_autopilot(sleeves.get("promoted_alpha_pool_paper"), eff_cfg)
    pap_grad_cap_tick = float(pap_grad_tick["cap_weight"])
    promoted_pool_cap_breach = bool(
        actual_weights.get("promoted_alpha_pool_paper", 0.0) > pap_grad_cap_tick + 0.005
    )
    dd_stop_breach = bool(
        cfg.enable_sleeve_dd_brake
        and any(
            actual_weights.get(s_name, 0.0) > 0.005
            and as_float((sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
            for s_name in sleeves
            if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
    )
    quarantined_sleeves_set = (
        set(cusum_decay_telemetry.get("quarantined_sleeves") or [])
        if cusum_decay_telemetry.get("enabled")
        else set()
    )
    cusum_budget_scales_tick = (
        dict(cusum_decay_telemetry.get("budget_scales") or {})
        if cusum_decay_telemetry.get("enabled")
        else {}
    )
    cusum_quarantine_breach = bool(
        quarantined_sleeves_set
        and any(
            actual_weights.get(sk, 0.0) > 0.005
            and actual_weights.get(sk, 0.0) > max(0.0, as_float(target_weights.get(sk), 0.0)) + 0.005
            for sk in quarantined_sleeves_set
        )
    )
    _tick_hard_caps = _build_projection_caps(
        {**target_weights, **actual_weights},
        sleeves,
        cfg=eff_cfg,
        internal_hlp_share=internal_hlp_share,
        cusum_budget_scales=cusum_budget_scales_tick,
    )
    zero_cap_breach_sleeves = {
        sk
        for sk in actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        and sk in sleeves
        and actual_weights.get(sk, 0.0) > 0.005
        and as_float(_tick_hard_caps.get(sk), 1.0) <= 1e-6
    }
    readiness_zero_cap_breach = bool(zero_cap_breach_sleeves)
    cb_derisk_breach = bool(
        cb_halted
        and not is_initial
        and any(
            actual_weights.get(tk, 0.0) - target_weights.get(tk, 0.0) > 0.005
            for tk in _trading_sleeve_keys
        )
    )
    emergency_breach_triggers: list[str] = []
    if cta_cap_breach:
        emergency_breach_triggers.append("cta_cap")
    if reserve_floor_breach:
        emergency_breach_triggers.append("reserve_floor")
    if hlp_cap_breach:
        emergency_breach_triggers.append("hlp_cap")
    if xs_cluster_cap_breach:
        emergency_breach_triggers.append("xs_cluster_cap")
    if promoted_pool_cap_breach:
        emergency_breach_triggers.append("promoted_pool_cap")
    if dd_stop_breach:
        emergency_breach_triggers.append("sleeve_dd_stop")
    if cusum_quarantine_breach:
        emergency_breach_triggers.append("cusum_quarantine")
    if readiness_zero_cap_breach:
        emergency_breach_triggers.append("readiness_zero_cap")
    if cb_derisk_breach:
        emergency_breach_triggers.append("circuit_breaker_derisk")
    hard_breach = bool(emergency_breach_triggers)
    risk_emergency_breach = (
        bool(cb_derisk_breach or reserve_floor_breach)
        if cfg.enable_scoped_cap_remediation
        else hard_breach
    )
    soft_cap_breach = bool(
        cfg.enable_scoped_cap_remediation
        and (
            cta_cap_breach
            or hlp_cap_breach
            or xs_cluster_cap_breach
            or promoted_pool_cap_breach
            or dd_stop_breach
            or cusum_quarantine_breach
            or readiness_zero_cap_breach
        )
        and not risk_emergency_breach
    )

    prev_targets = state.get("target_weights")
    if (
        isinstance(prev_targets, dict)
        and prev_targets
        and 0.0 < cfg.target_weight_ewma_alpha < 1.0
        and not is_initial
        and not risk_emergency_breach
    ):
        alpha = cfg.target_weight_ewma_alpha
        all_keys = list(dict.fromkeys([*target_weights.keys(), *prev_targets.keys()]))
        hlp_apr_ewma = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), 0.0)
        tier0_apr_ewma = as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 0.0)
        base_blended: dict[str, float] = {}
        accel_want: dict[str, float] = {}
        for k in all_keys:
            tgt_v = as_float(target_weights.get(k), 0.0)
            prev_v = as_float(prev_targets.get(k), 0.0)
            if tgt_v <= 0.0:
                base_blended[k] = 0.0
                continue
            base_v = alpha * tgt_v + (1.0 - alpha) * prev_v
            if k in cusum_budget_scales_tick and prev_v > tgt_v:
                # Never pull CUSUM-quarantined/warned sleeves back above their CUSUM-capped target via prev_targets
                base_v = tgt_v
            base_blended[k] = base_v
            if k in cusum_budget_scales_tick:
                continue
            if k == "crisis_cta" and tgt_v > prev_v + 1e-6:
                # Reactivating or scaling Crisis-CTA upward in a confirmed bear regime must not
                # be choked down by EWMA (e.g. 1.25% -> 2.19% instead of 5.0%).
                accel_want[k] = max(0.0, tgt_v - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hlp_savings_reserve"
                and tgt_v > prev_v
                and hlp_apr_ewma > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and k == "hyperevm_yield_stack"
                and tgt_v > prev_v + 1e-6
                and as_float((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0) > tier0_apr_ewma + 0.50
            ):
                eff_alpha = max(alpha, 0.75)
                accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)
            elif (
                cfg.enable_alpha_ewma_accelerator
                and (
                    k
                    in (
                        "stat_arb_paper",
                        "micro_alpha_paper",
                        "xsec_alpha_paper",
                        "xs_funding_shock_paper",
                        "xs_session_vol_paper",
                        "xs_clv_pressure_paper",
                        "xs_funding_vr_paper",
                        "promoted_alpha_pool_paper",
                        "cross_dex_paper",
                    )
                    or (k == "cex_dex_paper" and cfg.min_healthy_cex_dex_weight > 0.0)
                )
                and tgt_v > prev_v + 1e-6
            ):
                s_info_ew = sleeves.get(k) or {}
                s_healthy_ew = as_float(s_info_ew.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
                    as_float(s_info_ew.get("equity_usd"), 1.0) >= as_float(s_info_ew.get("starting_capital_usd"), 1.0) * 0.98
                )
                if s_healthy_ew:
                    eff_alpha = max(alpha, 0.75)
                    accel_want[k] = max(0.0, (eff_alpha * tgt_v + (1.0 - eff_alpha) * prev_v) - base_v)

        blended = dict(base_blended)
        if accel_want:
            # Fund accelerated EWMA increases strictly from Tier-0 headroom above min_tier0_reserve_weight
            # plus downward-moving sleeves (never pushing any sleeve past its target), keeping sum(blended)
            # invariant so normalization never dilutes Tier-0 below its floor.
            t0_room = (
                max(0.0, blended["tier0_lending_reserve"] - cfg.min_tier0_reserve_weight)
                if "tier0_lending_reserve" in blended
                else 0.0
            )
            down_rooms: dict[str, float] = {}
            for dk, dv in blended.items():
                if dk == "tier0_lending_reserve" or dk in accel_want:
                    continue
                tgt_d = as_float(target_weights.get(dk), 0.0)
                if dv > tgt_d + 1e-9:
                    down_rooms[dk] = dv - tgt_d
            tot_down_room = sum(down_rooms.values())
            tot_want = sum(accel_want.values())
            funded_total = min(tot_want, t0_room + tot_down_room)
            if funded_total > 1e-9 and tot_want > 1e-9:
                scale = funded_total / tot_want
                for ak, aw in accel_want.items():
                    blended[ak] = blended.get(ak, 0.0) + aw * scale
                t0_take = min(funded_total, t0_room)
                if t0_take > 1e-9 and "tier0_lending_reserve" in blended:
                    blended["tier0_lending_reserve"] -= t0_take
                rem_draw = funded_total - t0_take
                if rem_draw > 1e-9 and tot_down_room > 1e-9:
                    for dk, droom in down_rooms.items():
                        blended[dk] -= rem_draw * (droom / tot_down_room)
        b_tot = sum(blended.values())
        if b_tot > 0.0:
            normed_blended = {k: v / b_tot for k, v in blended.items()}
            cta_floor_target = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
            if (
                cta_floor_target > 0.0
                and target_weights.get("crisis_cta", 0.0) >= cta_floor_target - 1e-6
                and normed_blended.get("crisis_cta", 0.0) < cta_floor_target - 1e-6
            ):
                cta_need = cta_floor_target - normed_blended.get("crisis_cta", 0.0)
                t0_avail = max(
                    0.0,
                    normed_blended.get("tier0_lending_reserve", 0.0) - cfg.min_tier0_reserve_weight,
                )
                take_t0 = min(cta_need, t0_avail)
                if take_t0 > 1e-9:
                    normed_blended["tier0_lending_reserve"] -= take_t0
                    normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_t0
                    cta_need -= take_t0
                if cta_need > 1e-9:
                    donors = [
                        dk
                        for dk in normed_blended
                        if dk not in ("crisis_cta", "tier0_lending_reserve") and normed_blended[dk] > 0.01
                    ]
                    donor_tot = sum(normed_blended[dk] - 0.01 for dk in donors)
                    if donor_tot > 1e-9:
                        take_d = min(cta_need, donor_tot)
                        for dk in donors:
                            normed_blended[dk] -= take_d * ((normed_blended[dk] - 0.01) / donor_tot)
                        normed_blended["crisis_cta"] = normed_blended.get("crisis_cta", 0.0) + take_d
            target_weights = _enforce_post_ewma_hard_caps(
                normed_blended,
                sleeves,
                cfg=eff_cfg,
                internal_hlp_share=internal_hlp_share,
                floors=post_ewma_floors,
                cusum_budget_scales=cusum_budget_scales_tick,
            )
            for held_k, held_v in alloc_usd.items():
                if as_float(held_v) > 1.0 and held_k not in target_weights:
                    target_weights[held_k] = 0.0
            actual_weights = {
                k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
            }
            pre_rebal_actual_weights = dict(actual_weights)

    bleeding_scaleup_blocks: dict[str, dict[str, Any]] = {}
    if not is_initial and cusum_decay_telemetry.get("enabled"):
        target_weights, bleeding_scaleup_blocks = _clamp_bleeding_sleeve_increases(
            target_weights,
            actual_weights,
            sleeves,
            cfg=eff_cfg,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        if bleeding_scaleup_blocks:
            for k_bl in target_weights:
                if k_bl not in actual_weights:
                    actual_weights[k_bl] = round(alloc_usd.get(k_bl, 0.0) / max(gross_before_rebal, 1.0), 4)
            pre_rebal_actual_weights = dict(actual_weights)

    budget = None
    budget_state = previous_budget
    budget_breach = False
    if risk_policy and not nav_guard_triggered:
        marked_net = prev_net * gross_before_rebal / max(prev_gross, 1.0)
        budget_state = loss_budget(previous_budget, now_ms=ts_ms, prev_net=prev_net, marked_net=marked_net)
        budget = AllocationBudget.from_book(
            risk_policy, data_root, cta_snap, budget_state["mode"], marked_net / max(1.0, gross_before_rebal), xs_exposures,
        )
        # Use exact weights for enforcement. Four-decimal UI weights can hide cap breaches.
        held = {k: as_float(alloc_usd.get(k)) / max(gross_before_rebal, 1.0) for k in target_weights}
        budget_breach = not is_initial and budget.needs_reduction(held)
        target_weights = budget.limit(target_weights, held)

    optimizer_target_jump_pct = (
        round(
            0.5
            * sum(
                abs(target_weights.get(k, 0.0) - as_float(prev_targets.get(k), 0.0))
                for k in (set(target_weights) | set(prev_targets))
            )
            * 100.0,
            2,
        )
        if isinstance(prev_targets, dict) and prev_targets and not is_initial
        else 0.0
    )

    # Apply 96h HLP vault lockup on executable rebalance target (preserving unconstrained model target_weights)
    exec_target_weights, hlp_lockup_blocked_w = _apply_hlp_lockup_constraint(
        target_weights,
        actual_weights,
        hlp_lockup_active=hlp_lockup_active,
        max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
        internal_hlp_share=internal_hlp_share,
        locked_hlp_weight=locked_hlp_weight,
        min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
        cta_active=cta_active_now,
        sleeve_expected_apr=lockup_expected_apr,
        zero_position_sleeves=lockup_zero_pos,
        min_tier0_floor_under_lockup=lockup_t0_floor,
    )

    if budget:
        exec_target_weights = budget.limit(exec_target_weights, held)
    model_max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - target_weights[k]) * 100.0 for k in target_weights), default=0.0), 3
    )
    model_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - target_weights[k]) for k in target_weights) * 100.0, 3
    )
    max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) * 100.0 for k in exec_target_weights), default=0.0),
        3,
    )
    l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) for k in exec_target_weights) * 100.0, 3
    )
    _alpha_sleeve_keys = (
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    )
    _deploy_target_keys = (
        _alpha_sleeve_keys
        + ("hlp_savings_reserve", "hyperevm_yield_stack")
        + (("crisis_cta",) if cta_active_now else ())
    )
    t0_outflow = max(0.0, actual_weights.get("tier0_lending_reserve", 0.0) - exec_target_weights.get("tier0_lending_reserve", 0.0))
    deploy_increases = sum(max(0.0, exec_target_weights.get(k, 0.0) - actual_weights.get(k, 0.0)) for k in _deploy_target_keys)
    alpha_decreases = sum(
        max(0.0, actual_weights.get(k, 0.0) - exec_target_weights.get(k, 0.0))
        for k in _alpha_sleeve_keys
        if SLEEVE_CATEGORY.get(k) != "ED"
        and not (
            exec_target_weights.get(k, 0.0) <= 1e-6
            and int(as_float((sleeves.get(k) or {}).get("positions_count"), 0.0)) == 0
        )
    )
    _t0_deadband_w = (
        max(0.005, float(cfg.reserve_to_alpha_deadband_pct) / 100.0)
        if cfg.reserve_to_alpha_deadband_pct > 0.0
        else 0.005
    )
    t0_over_cap = (
        cfg.max_tier0_reserve_weight < 0.999
        and actual_weights.get("tier0_lending_reserve", 0.0) > (cfg.max_tier0_reserve_weight + _t0_deadband_w)
    )
    is_reserve_to_alpha = (
        (not is_initial)
        and (t0_outflow >= _t0_deadband_w)
        and (deploy_increases > 0.005)
        and (
            alpha_decreases <= 0.005
            or (
                t0_over_cap
                and t0_outflow >= max(0.10, 3.0 * alpha_decreases)
                and deploy_increases >= 2.0 * alpha_decreases
            )
        )
    )
    eff_deadband_pct = (
        cfg.reserve_to_alpha_deadband_pct
        if is_reserve_to_alpha and cfg.reserve_to_alpha_deadband_pct > 0.0
        else cfg.rebalance_deadband_pct
    )
    eff_l1_deadband_pct = (
        max(cfg.rebalance_l1_deadband_pct, eff_deadband_pct)
        if cfg.rebalance_l1_deadband_pct > 0.0
        else 0.0
    )
    model_deadband_triggered = (model_max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and model_l1_drift_pct >= eff_l1_deadband_pct
    )
    deadband_triggered = (max_drift_pct >= eff_deadband_pct) or (
        eff_l1_deadband_pct > 0.0 and l1_drift_pct >= eff_l1_deadband_pct
    )
    last_rebal_ms = max(as_int(state.get("last_rebalance_ms"), 0), as_int(state.get("last_rebalance_ts_ms"), 0))
    hours_since_last_rebal = (
        round(max(0.0, (ts_ms - last_rebal_ms) / 3_600_000.0), 2) if last_rebal_ms > 0 else None
    )
    eff_interval_h = (
        min(float(cfg.min_rebalance_interval_hours), float(cfg.reserve_to_alpha_cooldown_hours))
        if is_reserve_to_alpha and cfg.min_rebalance_interval_hours > 0.0 and cfg.reserve_to_alpha_cooldown_hours > 0.0
        else float(cfg.min_rebalance_interval_hours)
    )
    eff_jitter_h = (
        min(
            max(0.0, float(cfg.rebalance_cooldown_jitter_minutes)) / 60.0,
            0.25 * eff_interval_h,
        )
        if eff_interval_h > 0.0
        else 0.0
    )
    eff_cooldown_h = max(0.0, eff_interval_h - eff_jitter_h)
    rebal_cooldown_ok = (
        eff_interval_h <= 0.0
        or last_rebal_ms <= 0
        or ((ts_ms - last_rebal_ms) / 3_600_000.0) >= eff_cooldown_h
    )

    # Finalize the non-breach executable target (including single-step unwind & symmetric step clamp)
    # BEFORE flow-netting, cost estimation, and carry/payback gating so a step-clamped rotation with
    # negative carry uplift is rejected before execution instead of slipping past the payback check.
    def _apply_symmetric_step_clamp(
        cand_weights: dict[str, float],
        *,
        exempt_decrease_keys: set[str] | frozenset[str] = frozenset(),
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, float]:
        if cfg.max_rebalance_step_weight <= 0.0:
            return dict(cand_weights)
        step_cap = max(0.005, float(cfg.max_rebalance_step_weight))
        clamped = dict(cand_weights)
        step_delta_sum = 0.0
        any_step_clamped = False
        for k_st in list(clamped.keys()):
            if k_st in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                continue
            if k_st in skip_keys:
                continue
            act_st = max(0.0, as_float(actual_weights.get(k_st), 0.0))
            tgt_st = max(0.0, as_float(clamped.get(k_st), 0.0))
            if k_st in exempt_decrease_keys and tgt_st < act_st:
                continue
            if abs(tgt_st - act_st) > step_cap + 1e-9:
                new_st = act_st + (step_cap if tgt_st > act_st else -step_cap)
                step_delta_sum += tgt_st - new_st
                clamped[k_st] = max(0.0, new_st)
                any_step_clamped = True
        if not any_step_clamped:
            return clamped
        if abs(step_delta_sum) > 1e-9:
            t0_new = clamped.get("tier0_lending_reserve", 0.0) + step_delta_sum
            if t0_new >= 0.0:
                clamped["tier0_lending_reserve"] = t0_new
            else:
                clamped["tier0_lending_reserve"] = 0.0
                rem_def = -t0_new
                ys_avail_st = clamped.get("hyperevm_yield_stack", 0.0)
                take_ys_st = min(rem_def, ys_avail_st)
                clamped["hyperevm_yield_stack"] = max(0.0, ys_avail_st - take_ys_st)
                rem_def -= take_ys_st
                if rem_def > 1e-9:
                    inc_st = {
                        k_i: max(0.0, clamped[k_i] - as_float(actual_weights.get(k_i), 0.0))
                        for k_i in clamped
                        if k_i not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                    }
                    inc_st_tot = sum(inc_st.values())
                    if inc_st_tot > 1e-9:
                        sc_i = min(1.0, rem_def / inc_st_tot)
                        for k_i, d_i in inc_st.items():
                            clamped[k_i] = max(0.0, clamped[k_i] - d_i * sc_i)
        s_cl = sum(clamped.values()) or 1.0
        out_cl = {k_c: round(v_c / s_cl, 4) for k_c, v_c in clamped.items()}
        diff_cl = round(1.0 - sum(out_cl.values()), 4)
        if abs(diff_cl) > 0.0:
            out_cl["tier0_lending_reserve"] = round(
                max(0.0, out_cl.get("tier0_lending_reserve", 0.0) + diff_cl), 4
            )
        if hlp_lockup_active:
            out_cl, _ = _apply_hlp_lockup_constraint(
                out_cl,
                actual_weights,
                hlp_lockup_active=hlp_lockup_active,
                max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
                internal_hlp_share=internal_hlp_share,
                locked_hlp_weight=locked_hlp_weight,
                min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
                cta_active=cta_active_now,
                sleeve_expected_apr=lockup_expected_apr,
                zero_position_sleeves=lockup_zero_pos,
                min_tier0_floor_under_lockup=lockup_t0_floor,
            )
        return out_cl

    eff_dust_unwind_threshold = max(
        0.005,
        float(cfg.dust_unwind_full_threshold_weight),
        (float(cfg.max_rebalance_step_weight) + 0.015) if float(cfg.max_rebalance_step_weight) > 0.0 else 0.0,
    )
    planned_exec_weights = dict(exec_target_weights)
    planned_dust_unwinds: list[str] = []
    if not is_initial and not risk_emergency_breach:
        xs_exempt_keys = (
            {k_xs for k_xs, cl_name in SLEEVE_RISK_CLUSTERS.items() if cl_name == "xs_momentum_cluster"}
            if xs_cluster_cap_breach
            else set()
        )
        dd_exempt_keys = (
            {
                s_name
                for s_name in sleeves
                if s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(s_name, 0.0) > 0.005
                and as_float((sleeves.get(s_name) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
            }
            if dd_stop_breach
            else set()
        )
        cusum_exempt_keys = (
            {
                sk
                for sk in quarantined_sleeves_set
                if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                and actual_weights.get(sk, 0.0) > 0.005
                and actual_weights.get(sk, 0.0) > max(0.0, as_float(target_weights.get(sk), 0.0)) + 0.005
            }
            if cusum_quarantine_breach
            else set()
        )
        cap_exempt_keys = frozenset(
            {
                k_ex
                for k_ex, breached in (
                    ("crisis_cta", cta_cap_breach),
                    ("hlp_savings_reserve", hlp_cap_breach),
                    ("spot_perp_paper", hlp_cap_breach),
                    ("promoted_alpha_pool_paper", promoted_pool_cap_breach),
                )
                if breached
            }
            | xs_exempt_keys
            | dd_exempt_keys
            | cusum_exempt_keys
            | zero_cap_breach_sleeves
        )
        planned_exec_weights, planned_dust_unwinds = _apply_single_step_unwind_cap(
            planned_exec_weights,
            actual_weights,
            max_single_step_unwind_frac=cfg.max_single_step_unwind_frac,
            dust_unwind_full_threshold_weight=eff_dust_unwind_threshold,
            hlp_lockup_active=hlp_lockup_active,
            locked_floor_weights={"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None,
            exempt_keys=cap_exempt_keys,
        )
        if cfg.max_rebalance_step_weight > 0.0:
            planned_exec_weights = _apply_symmetric_step_clamp(
                planned_exec_weights,
                exempt_decrease_keys=cap_exempt_keys,
                skip_keys=set(planned_dust_unwinds),
            )

    # Compute genuine current-rebalance cross-sleeve coin flow netting (never from stale prior-holdings overlap)
    flow_netting: dict[str, Any] = {
        "gross_flow_notional_usd": 0.0,
        "net_flow_notional_usd": 0.0,
        "matched_one_way_notional_usd": 0.0,
        "netted_offset_usd": 0.0,
        "netted_notional_usd": 0.0,
        "netting_efficiency_pct": 0.0,
        "estimated_fee_savings_usd": 0.0,
        "per_coin": [],
    }
    if not is_initial and gross_before_rebal > 0.0:
        try:
            cand_target_alloc = {k: gross_before_rebal * w for k, w in planned_exec_weights.items()}
            flow_netting = compute_rebalance_flow_netting(
                data_root,
                prev_alloc_usd=alloc_usd,
                target_alloc_usd=cand_target_alloc,
                cta_state={"weights": cta_snap["weights"]},
                prev_cta_state=cta_state,
                est_fee_bps=cfg.rebalance_cost_bps,
            )
        except Exception as exc:
            # Intentional broad catch: flow netting is an optional cost optimization; the un-netted plan stays in force.
            logger.warning("autopilot_rebalance_flow_netting_failed: %s", safe_exc_summary(exc))

    def _sleeve_rebal_bps(k_name: str) -> float:
        if cfg.use_sleeve_maker_rebalance_costs:
            return min(cfg.rebalance_cost_bps, SLEEVE_REBALANCE_COST_BPS.get(k_name, cfg.rebalance_cost_bps))
        return cfg.rebalance_cost_bps

    _reserve_leg_keys = ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
    _min_cost_dep = max(0.0, min(1.0, float(cfg.min_rebalance_cost_deployed_frac)))

    def _eff_traded_dep_frac(k_name: str, tgt_v: float, act_v: float) -> float:
        dep_raw = max(0.0, min(1.0, as_float((sleeves.get(k_name) or {}).get("deployed_frac"), 1.0)))
        if cfg.sweep_all_idle_cash and tgt_v < act_v - 1e-9:
            return dep_raw
        return max(_min_cost_dep, dep_raw)

    def _compute_netting_savings_on_cost_basis(
        *,
        naive_cost_usd: float,
        tgt_w: dict[str, float],
        act_w: dict[str, float],
        netting_doc: dict[str, Any],
    ) -> float:
        """Normalize exposure-based netting savings onto the allocation-based cost basis.

        When sleeves hold >1 HyperCore leg per $1 of allocation (e.g. Stat-Arb 2 legs vs CEXxDEX 1 leg),
        subtracting raw flow savings from allocation-based naive cost could zero out fees even while
        residual unnetted orders remain. Scaling the cap by ``part_cost_usd * (netted_offset / gross_flow)``
        guarantees partial netting leaves proportional fees on residual trades.
        """
        raw_savings = max(0.0, as_float(netting_doc.get("estimated_fee_savings_usd")))
        if naive_cost_usd <= 0.0 or raw_savings <= 0.0:
            return 0.0
        gross_flow = max(0.0, as_float(netting_doc.get("gross_flow_notional_usd")))
        netted_offset = max(0.0, as_float(netting_doc.get("netted_offset_usd")))
        if gross_flow <= 1e-6 or netted_offset <= 1e-6:
            return 0.0
        eff_frac = max(0.0, min(1.0, netted_offset / gross_flow))
        part_raw = netting_doc.get("participating_sleeves")
        if isinstance(part_raw, list) and part_raw:
            part_set = {str(s) for s in part_raw}
            part_cost_raw = 0.5 * sum(
                gross_before_rebal
                * abs(tgt_w.get(k, 0.0) - act_w.get(k, 0.0))
                * _eff_traded_dep_frac(k, tgt_w.get(k, 0.0), act_w.get(k, 0.0))
                * (_sleeve_rebal_bps(k) / 1e4)
                for k in set(tgt_w) | set(act_w)
                if k in part_set
                and k not in _reserve_leg_keys
            )
            part_cost_usd = min(naive_cost_usd, part_cost_raw)
        else:
            part_cost_usd = naive_cost_usd
        return round(min(raw_savings, part_cost_usd * eff_frac), 4)

    est_naive_cost_usd = (
        0.5
        * sum(
            gross_before_rebal
            * abs(planned_exec_weights[k] - actual_weights.get(k, 0.0))
            * _eff_traded_dep_frac(k, planned_exec_weights[k], actual_weights.get(k, 0.0))
            * (_sleeve_rebal_bps(k) / 1e4)
            for k in planned_exec_weights
            if k not in _reserve_leg_keys
        )
        if not is_initial
        else 0.0
    )
    est_flow_netting_savings_usd = _compute_netting_savings_on_cost_basis(
        naive_cost_usd=est_naive_cost_usd,
        tgt_w=planned_exec_weights,
        act_w=actual_weights,
        netting_doc=flow_netting,
    )
    est_rebal_cost_usd = max(0.0, est_naive_cost_usd - est_flow_netting_savings_usd)

    delta_expected_daily_net_carry_usd = 0.0
    payback_uncertainty_diag: dict[str, Any] = {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": 0.0,
        "adjusted_delta_daily_usd": 0.0,
        "increased_sleeve_adjustments": {},
    }
    if not is_initial and gross_before_rebal > 0.0:
        delta_expected_daily_net_carry_usd, payback_uncertainty_diag = compute_rebalance_expected_daily_carry_usd(
            actual_weights,
            planned_exec_weights,
            sleeves,
            gross_equity_usd=gross_before_rebal,
            cfg=cfg,
            tier0_apr_pct=tier0_apr_cta,
        )
    expected_7d_yield_uplift_usd = round(delta_expected_daily_net_carry_usd * 7.0, 4)
    rebalance_payback_days_est = (
        round(est_rebal_cost_usd / delta_expected_daily_net_carry_usd, 2)
        if (est_rebal_cost_usd > 0.01 and delta_expected_daily_net_carry_usd > 1e-9)
        else None
    )

    rebal_payback_ok = True
    policy_floor_cold_start_payback_override = False
    point_delta_expected_daily_net_carry_usd = as_float(
        payback_uncertainty_diag.get("point_delta_daily_usd"),
        delta_expected_daily_net_carry_usd,
    )
    if (
        not is_initial
        and not risk_emergency_breach
        and (cfg.max_rebalance_payback_days > 0.0 or cfg.min_rebalance_gain_to_cost_ratio > 0.0)
        and deadband_triggered
    ):
        if est_rebal_cost_usd > 0.01:
            uplift_d = delta_expected_daily_net_carry_usd
            gain_horizon_d = (
                max(1.0, float(cfg.rebalance_gain_horizon_days), float(cfg.reserve_to_alpha_gain_horizon_days))
                if (is_reserve_to_alpha and cfg.reserve_to_alpha_gain_horizon_days > 0.0)
                else max(1.0, float(cfg.rebalance_gain_horizon_days))
            )
            eff_max_payback_d = (
                max(
                    float(cfg.max_rebalance_payback_days),
                    gain_horizon_d / max(float(cfg.min_rebalance_gain_to_cost_ratio), 1.0),
                )
                if (
                    is_reserve_to_alpha
                    and cfg.reserve_to_alpha_gain_horizon_days > 0.0
                    and cfg.max_rebalance_payback_days > 0.0
                )
                else float(cfg.max_rebalance_payback_days)
            )
            payback_ok = (
                (uplift_d > 0.0 and (est_rebal_cost_usd / uplift_d) < eff_max_payback_d)
                if eff_max_payback_d > 0.0
                else True
            )
            gain_ratio_ok = (
                (gain_horizon_d * uplift_d >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd)
                if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                else True
            )
            min_7d_uplift_ok = (7.0 * uplift_d >= 2.0 * est_rebal_cost_usd)
            rebal_payback_ok = payback_ok and gain_ratio_ok and min_7d_uplift_ok
            # Break the brand-new-epoch / cold-start policy-floor deadlock: when an explicit
            # policy-floor alpha sleeve sits at ~0% actual weight (e.g. freshly upgraded RL ensemble
            # with obs_days <= 1 whose uncertainty LCB collapses to Tier-0 < Yield Stack APR), allow
            # controlled step-clamped entry if the honest point-estimate carry uplift strictly
            # clears BOTH the payback-days and gain-to-cost hurdles and the sleeve is healthy.
            if (
                not rebal_payback_ok
                and cfg.enable_policy_floor_fast_path
                and cfg.enable_uncertainty_adjusted_payback
                and point_delta_expected_daily_net_carry_usd > 1e-9
            ):
                has_cold_start_policy_floor_sleeve = any(
                    post_ewma_floors.get(k, 0.0) >= 0.03
                    and (post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                    and actual_weights.get(k, 0.0) < 0.5 * post_ewma_floors.get(k, 0.0)
                    and planned_exec_weights.get(k, 0.0) >= 0.03
                    and k not in quarantined_sleeves_set
                    and as_float(cusum_budget_scales_tick.get(k), 1.0) >= 0.75
                    and int(as_float((sleeves.get(k) or {}).get("positions_count"), 0.0)) > 0
                    and as_float((sleeves.get(k) or {}).get("trailing_dd_pct"), 0.0) < cfg.sleeve_dd_stop_pct
                    and as_float((sleeves.get(k) or {}).get("equity_usd"), 0.0)
                    >= _sleeve_health_baseline_equity_usd(sleeves.get(k) or {}, 0.0) * 0.995
                    for k in _alpha_sleeve_keys
                )
                if has_cold_start_policy_floor_sleeve:
                    pt_payback_ok = (
                        (est_rebal_cost_usd / point_delta_expected_daily_net_carry_usd) < eff_max_payback_d
                        if eff_max_payback_d > 0.0
                        else True
                    )
                    pt_gain_ratio_ok = (
                        (gain_horizon_d * point_delta_expected_daily_net_carry_usd >= cfg.min_rebalance_gain_to_cost_ratio * est_rebal_cost_usd)
                        if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                        else True
                    )
                    if pt_payback_ok and pt_gain_ratio_ok:
                        rebal_payback_ok = True
                        policy_floor_cold_start_payback_override = True
        else:
            # Close the zero-cost negative-carry loophole: even a 0-fee transfer must not
            # degrade expected daily carry (except activating an under-floor Crisis-CTA hedge).
            cta_floor_eff_pb = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
            cta_floor_funding = bool(
                cta_active_now
                and cta_floor_eff_pb > 0.0
                and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff_pb - 0.005
                and exec_target_weights.get("crisis_cta", 0.0) > actual_weights.get("crisis_cta", 0.0) + 0.005
            )
            rebal_payback_ok = (delta_expected_daily_net_carry_usd > 1e-9) or cta_floor_funding

    is_zero_cost_carry_uplift = (
        (not is_initial)
        and est_rebal_cost_usd <= 0.01
        and delta_expected_daily_net_carry_usd > 0.0
        and cfg.zero_cost_rebalance_min_interval_hours > 0.0
    )
    eff_rebal_cooldown_ok = rebal_cooldown_ok
    eff_deadband_triggered = deadband_triggered
    if is_zero_cost_carry_uplift:
        zc_eff_h = max(0.0, float(cfg.zero_cost_rebalance_min_interval_hours) - min(eff_jitter_h, 0.25 * float(cfg.zero_cost_rebalance_min_interval_hours)))
        eff_rebal_cooldown_ok = last_rebal_ms <= 0 or ((ts_ms - last_rebal_ms) / 3_600_000.0) >= zc_eff_h
        if cfg.zero_cost_rebalance_deadband_pct > 0.0:
            eff_deadband_triggered = deadband_triggered or (max_drift_pct >= cfg.zero_cost_rebalance_deadband_pct)

    # Safe asymmetric policy-floor / newly activated sleeve fast-path (>=6h, non-reversing within 12h, <=1d payback, >=5x 7d gain/cost)
    eff_fp_uplift_d = (
        point_delta_expected_daily_net_carry_usd
        if policy_floor_cold_start_payback_override
        else delta_expected_daily_net_carry_usd
    )
    eff_fp_payback_d = (
        round(est_rebal_cost_usd / eff_fp_uplift_d, 2)
        if (est_rebal_cost_usd > 0.01 and eff_fp_uplift_d > 1e-9)
        else rebalance_payback_days_est
    )
    if (
        cfg.enable_policy_floor_fast_path
        and not is_initial
        and not hard_breach
        and not eff_rebal_cooldown_ok
        and eff_deadband_triggered
        and rebal_payback_ok
        and (hours_since_last_rebal is None or hours_since_last_rebal >= 6.0)
        and eff_fp_uplift_d > 0.0
    ):
        fp_cost_ok = est_rebal_cost_usd <= 0.01 or (
            eff_fp_payback_d is not None
            and eff_fp_payback_d <= 1.0
            and (7.0 * eff_fp_uplift_d) >= (5.0 * est_rebal_cost_usd)
        )
        prev_deltas = state.get("last_rebalance_deltas") if isinstance(state.get("last_rebalance_deltas"), dict) else {}
        if not prev_deltas and hours_since_last_rebal is not None and hours_since_last_rebal < 12.0:
            rebal_pq_fp = rebal_path
            if rebal_pq_fp.is_file():
                try:
                    _rb_df = pd.read_parquet(rebal_pq_fp)
                    if not _rb_df.empty:
                        _last_rb = _rb_df.iloc[-1]
                        _bw = json.loads(str(_last_rb.get("before_weights_json") or "{}"))
                        _aw = json.loads(str(_last_rb.get("after_weights_json") or "{}"))
                        if isinstance(_bw, dict) and isinstance(_aw, dict):
                            prev_deltas = {
                                k: as_float(_aw.get(k), 0.0) - as_float(_bw.get(k), 0.0)
                                for k in (set(_bw) | set(_aw))
                            }
                except Exception:
                    prev_deltas = {}
        reverses_recent = False
        if hours_since_last_rebal is not None and hours_since_last_rebal < 12.0 and prev_deltas:
            for dk in set(exec_target_weights) | set(actual_weights):
                cur_d = exec_target_weights.get(dk, 0.0) - actual_weights.get(dk, 0.0)
                prev_d = as_float(prev_deltas.get(dk), 0.0)
                if abs(cur_d) >= 0.005 and abs(prev_d) >= 0.005 and (cur_d * prev_d) < 0.0:
                    reverses_recent = True
                    break
        cta_floor_eff = min(cfg.min_crisis_cta_floor_weight, cfg.max_directional_weight)
        cta_under_floor = (
            cta_active_now
            and cta_floor_eff > 0.0
            and actual_weights.get("crisis_cta", 0.0) < cta_floor_eff - 0.01
            and exec_target_weights.get("crisis_cta", 0.0) >= actual_weights.get("crisis_cta", 0.0) + 0.01
        )
        new_alpha_deploy = any(
            (
                actual_weights.get(k, 0.0) <= 0.005
                and exec_target_weights.get(k, 0.0) >= 0.03
            )
            or (
                policy_floor_cold_start_payback_override
                and (post_ewma_floors.get(k, 0.0) - actual_weights.get(k, 0.0)) >= 0.03
                and actual_weights.get(k, 0.0) < 0.5 * post_ewma_floors.get(k, 0.0)
                and exec_target_weights.get(k, 0.0) >= actual_weights.get(k, 0.0) + 0.03
            )
            for k in _alpha_sleeve_keys
        )
        if fp_cost_ok and (not reverses_recent) and (cta_under_floor or new_alpha_deploy):
            eff_rebal_cooldown_ok = True

    # Universal <6h anti-ping-pong reversal guard: never reverse a prior rebalance delta within 6h on weight_drift
    _prev_deltas_guard = state.get("last_rebalance_deltas") if isinstance(state.get("last_rebalance_deltas"), dict) else {}
    if not _prev_deltas_guard and not is_initial and hours_since_last_rebal is not None and hours_since_last_rebal < 12.0:
        _rebal_pq_fp_g = rebal_path
        if _rebal_pq_fp_g.is_file():
            try:
                _rb_df_g = pd.read_parquet(_rebal_pq_fp_g)
                if not _rb_df_g.empty:
                    _last_rb_g = _rb_df_g.iloc[-1]
                    _bw_g = json.loads(str(_last_rb_g.get("before_weights_json") or "{}"))
                    _aw_g = json.loads(str(_last_rb_g.get("after_weights_json") or "{}"))
                    if isinstance(_bw_g, dict) and isinstance(_aw_g, dict):
                        _prev_deltas_guard = {
                            k: as_float(_aw_g.get(k), 0.0) - as_float(_bw_g.get(k), 0.0)
                            for k in (set(_bw_g) | set(_aw_g))
                        }
            except Exception:
                _prev_deltas_guard = {}
    reverses_within_6h = False
    if not is_initial and hours_since_last_rebal is not None and hours_since_last_rebal < 6.0 and _prev_deltas_guard:
        for dk in set(planned_exec_weights) | set(actual_weights):
            cur_d = planned_exec_weights.get(dk, 0.0) - actual_weights.get(dk, 0.0)
            prev_d = as_float(_prev_deltas_guard.get(dk), 0.0)
            if abs(cur_d) >= 0.005 and abs(prev_d) >= 0.005 and (cur_d * prev_d) < 0.0:
                reverses_within_6h = True
                break
    if reverses_within_6h and not hard_breach:
        eff_rebal_cooldown_ok = False

    normal_rebal_due = (not cb_halted) and eff_rebal_cooldown_ok and rebal_payback_ok and eff_deadband_triggered

    # Priority 1: Decouple de-risking from blocked re-investment ("clamp deadlock" fix).
    # When an active destination sleeve fails payback_hurdle_failed, unconditionally de-risk
    # over-target underwater / bleeding / zero-capped donor sleeves into Central Treasury reserves.
    derisk_blocked_payback_donors: set[str] = set()
    if (
        not is_initial
        and not nav_guard_triggered
        and not cb_halted
        and not hard_breach
        and not normal_rebal_due
        and eff_deadband_triggered
        and eff_rebal_cooldown_ok
        and not rebal_payback_ok
    ):
        has_blocked_alpha_dest = any(
            planned_exec_weights.get(dk, 0.0) > actual_weights.get(dk, 0.0) + 0.005
            for dk in _alpha_sleeve_keys
        )
        has_fee_churn_donor = any(
            bool((sleeves.get(sk) or {}).get("fee_churn_warning", False))
            and max(0.0, as_float(actual_weights.get(sk), 0.0)) > max(0.0, as_float(planned_exec_weights.get(sk), 0.0)) + 0.005
            for sk in _alpha_sleeve_keys
        )
        if has_blocked_alpha_dest or has_fee_churn_donor:
            for sk in _alpha_sleeve_keys:
                act_sk = max(0.0, as_float(actual_weights.get(sk), 0.0))
                tgt_sk = max(0.0, as_float(planned_exec_weights.get(sk), 0.0))
                if act_sk <= tgt_sk + 0.005 or sk not in sleeves:
                    continue
                s_inf_dr = sleeves.get(sk) or {}
                base_eq_dr = _sleeve_health_baseline_equity_usd(
                    s_inf_dr, as_float(s_inf_dr.get("starting_capital_usd"), 0.0)
                )
                eq_dr = as_float(s_inf_dr.get("equity_usd"), base_eq_dr)
                underwater_dr = base_eq_dr > 0.0 and eq_dr < base_eq_dr * 0.999
                flat_idle_dr = (
                    as_int(s_inf_dr.get("positions_count"), 0) == 0
                    and as_float(s_inf_dr.get("deployed_frac"), 0.0) <= 1e-6
                )
                fee_churn_dr = bool(s_inf_dr.get("fee_churn_warning", False))
                is_degraded_donor = (
                    tgt_sk <= 1e-6
                    or as_float(_tick_hard_caps.get(sk), 1.0) <= 1e-6
                    or sk in quarantined_sleeves_set
                    or as_float(cusum_budget_scales_tick.get(sk), 1.0) < 1.0 - 1e-6
                    or sk in bleeding_scaleup_blocks
                    or underwater_dr
                    or flat_idle_dr
                    or fee_churn_dr
                )
                if is_degraded_donor:
                    derisk_blocked_payback_donors.add(sk)
    derisk_blocked_payback_only = bool(derisk_blocked_payback_donors)

    should_rebalance = (not nav_guard_triggered) and (
        (is_initial and not cb_halted)
        or normal_rebal_due
        or hard_breach
        or derisk_blocked_payback_only
        or budget_breach
    )

    rebalance_skip_reason = ""
    if not should_rebalance and not is_initial:
        if nav_guard_triggered:
            rebalance_skip_reason = "nav_guard_triggered"
        elif hlp_lockup_blocked_w > 1e-6 and model_deadband_triggered and not eff_deadband_triggered:
            rebalance_skip_reason = "hlp_lockup_active"
        elif eff_deadband_triggered and cb_halted and not hard_breach:
            rebalance_skip_reason = "circuit_breaker_halted"
        elif eff_deadband_triggered and not eff_rebal_cooldown_ok and not hard_breach:
            rebalance_skip_reason = "cooldown_active"
        elif eff_deadband_triggered and eff_rebal_cooldown_ok and not rebal_payback_ok and not hard_breach:
            rebalance_skip_reason = "payback_hurdle_failed"
    if rebalance_skip_reason:
        skip_counts_map = dict(state.get("rebalance_skip_counts") or {})
        skip_counts_map[rebalance_skip_reason] = as_int(skip_counts_map.get(rebalance_skip_reason), 0) + 1
        state["rebalance_skip_counts"] = skip_counts_map

    rebal_cost_usd = 0.0
    rebal_turnover = 0.0
    rebal_reason = ""
    tail_sweep_usd = 0.0
    dust_unwound_sleeves: list[str] = []
    actual_flow_netting: dict[str, Any] = flow_netting
    rebal_flow_netting_savings_usd = est_flow_netting_savings_usd
    scoped_cap_remediation_only = False
    if should_rebalance:
        eff_target_weights = dict(exec_target_weights)
        if (soft_cap_breach or derisk_blocked_payback_only) and not normal_rebal_due and not is_initial:
            scoped_cap_remediation_only = True
            # Scope non-emergency single-sleeve cap excesses or decoupled de-risking trims strictly
            # to the breaching/degraded sleeve(s) instead of snapping unrelated alpha sleeves.
            scoped = {k: max(0.0, as_float(actual_weights.get(k), 0.0)) for k in set(exec_target_weights) | set(actual_weights)}
            freed_w = 0.0
            if cta_cap_breach and scoped.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight:
                cta_cut = scoped["crisis_cta"] - eff_cfg.max_directional_weight
                scoped["crisis_cta"] = eff_cfg.max_directional_weight
                freed_w += cta_cut
            if hlp_cap_breach:
                cur_lt_hlp = scoped.get("hlp_savings_reserve", 0.0) + scoped.get("spot_perp_paper", 0.0) * internal_hlp_share
                excess_hlp = max(0.0, cur_lt_hlp - eff_cfg.max_hlp_reserve_weight)
                if excess_hlp > 1e-6:
                    hlp_floor_sc = locked_hlp_weight if hlp_lockup_active else 0.0
                    hlp_avail_sc = max(0.0, scoped.get("hlp_savings_reserve", 0.0) - hlp_floor_sc)
                    take_hlp_sc = min(excess_hlp, hlp_avail_sc)
                    if take_hlp_sc > 1e-6:
                        scoped["hlp_savings_reserve"] -= take_hlp_sc
                        freed_w += take_hlp_sc
                        excess_hlp -= take_hlp_sc
                if excess_hlp > 1e-6 and internal_hlp_share > 1e-6 and scoped.get("spot_perp_paper", 0.0) > 1e-6:
                    sp_cut = min(scoped["spot_perp_paper"], excess_hlp / internal_hlp_share)
                    scoped["spot_perp_paper"] -= sp_cut
                    freed_w += sp_cut
            if xs_cluster_cap_breach and eff_cfg.max_xs_cluster_weight > 0.0:
                xs_cut = _enforce_xs_cluster_cap_on_weights(
                    scoped,
                    max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight,
                    quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves),
                )
                freed_w += xs_cut
            if promoted_pool_cap_breach:
                cur_pap = max(0.0, as_float(scoped.get("promoted_alpha_pool_paper"), 0.0))
                if cur_pap > pap_grad_cap_tick + 1e-6:
                    scoped["promoted_alpha_pool_paper"] = pap_grad_cap_tick
                    freed_w += cur_pap - pap_grad_cap_tick
            if dd_stop_breach:
                for sk in list(scoped.keys()):
                    if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        continue
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    if cur_sk > 0.005 and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct:
                        tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                        if cur_sk > tgt_sk + 1e-6:
                            scoped[sk] = tgt_sk
                            freed_w += cur_sk - tgt_sk
            if cusum_quarantine_breach:
                for sk in sorted(quarantined_sleeves_set):
                    if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        continue
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    tgt_sk = min(cur_sk, max(0.0, as_float(exec_target_weights.get(sk), 0.0)))
                    if cur_sk > 0.005 and cur_sk > tgt_sk + 0.005:
                        scoped[sk] = tgt_sk
                        freed_w += cur_sk - tgt_sk
            if readiness_zero_cap_breach:
                for sk in sorted(zero_cap_breach_sleeves):
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    if cur_sk > 1e-6:
                        scoped[sk] = 0.0
                        freed_w += cur_sk
            if derisk_blocked_payback_only:
                for sk in sorted(derisk_blocked_payback_donors):
                    cur_sk = max(0.0, as_float(scoped.get(sk), 0.0))
                    tgt_sk = min(cur_sk, max(0.0, as_float(planned_exec_weights.get(sk), 0.0)))
                    if cur_sk > tgt_sk + 1e-6:
                        scoped[sk] = tgt_sk
                        freed_w += cur_sk - tgt_sk
            if freed_w > 1e-6:
                t0_info_sc = sleeves.get("tier0_lending_reserve") or {}
                eff_ys_cap_sc = _effective_yield_stack_cap(eff_cfg, t0_info_sc)
                ys_cur_sc = scoped.get("hyperevm_yield_stack", 0.0)
                ys_apr_sc, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_sc, max(eff_ys_cap_sc, ys_cur_sc, 0.05))
                if (
                    eff_ys_cap_sc > ys_cur_sc + 1e-6
                    and bool(t0_info_sc.get("yield_stack_healthy", False))
                    and ys_apr_sc > max(eff_cfg.yield_stack_min_apr_pct, tier0_apr_cta)
                ):
                    add_ys_sc = min(freed_w, eff_ys_cap_sc - ys_cur_sc)
                    scoped["hyperevm_yield_stack"] = ys_cur_sc + add_ys_sc
                    freed_w -= add_ys_sc
                if freed_w > 1e-6:
                    scoped["tier0_lending_reserve"] = scoped.get("tier0_lending_reserve", 0.0) + freed_w
            t0_info_sc_p = sleeves.get("tier0_lending_reserve") or {}
            sc_caps = {
                "crisis_cta": max(0.0, float(eff_cfg.max_directional_weight)),
                "hyperevm_yield_stack": _effective_yield_stack_cap(eff_cfg, t0_info_sc_p),
            }
            if promoted_pool_cap_breach:
                sc_caps["promoted_alpha_pool_paper"] = pap_grad_cap_tick
            if cusum_quarantine_breach:
                for qk in quarantined_sleeves_set:
                    if qk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                        sc_caps[qk] = min(
                            max(0.0, as_float(scoped.get(qk), 0.0)),
                            max(0.0, as_float(exec_target_weights.get(qk), 0.0)),
                        )
            if readiness_zero_cap_breach:
                for zk in zero_cap_breach_sleeves:
                    sc_caps[zk] = 0.0
            if derisk_blocked_payback_only:
                for dk in derisk_blocked_payback_donors:
                    sc_caps[dk] = min(
                        max(0.0, as_float(scoped.get(dk), 0.0)),
                        max(0.0, as_float(planned_exec_weights.get(dk), 0.0)),
                    )
            sc_floors = {"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None
            eff_target_weights = _project_capped_simplex_weights(
                scoped,
                caps=sc_caps,
                floors=sc_floors,
                max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight if xs_cluster_cap_breach else 0.0,
                xs_quality_scores=_compute_shrunk_sleeve_quality_scores(sleeves) if xs_cluster_cap_breach else None,
            )
        if cb_halted and hard_breach and not is_initial:
            # Never increase trading-sleeve allocations while circuit breaker is halted
            for tk in _trading_sleeve_keys:
                eff_target_weights[tk] = min(eff_target_weights.get(tk, 0.0), actual_weights.get(tk, 0.0))
            hlp_cap_cb = max(
                0.0, eff_cfg.max_hlp_reserve_weight - eff_target_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
            )
            hlp_min_cb = actual_weights.get("hlp_savings_reserve", 0.0) if hlp_lockup_active else 0.0
            eff_target_weights["hlp_savings_reserve"] = max(
                hlp_min_cb, min(eff_target_weights.get("hlp_savings_reserve", 0.0), hlp_cap_cb)
            )
            other_sum = sum(v for k, v in eff_target_weights.items() if k != "tier0_lending_reserve")
            eff_target_weights["tier0_lending_reserve"] = round(max(0.0, 1.0 - other_sum), 4)
            eff_target_weights, _ = _apply_hlp_lockup_constraint(
                eff_target_weights,
                actual_weights,
                hlp_lockup_active=hlp_lockup_active,
                max_hlp_reserve_weight=eff_cfg.max_hlp_reserve_weight,
                internal_hlp_share=internal_hlp_share,
                locked_hlp_weight=locked_hlp_weight,
                min_crisis_cta_floor_weight=eff_cfg.min_crisis_cta_floor_weight,
                cta_active=cta_active_now,
            )
        if not is_initial:
            if (not hard_breach and not derisk_blocked_payback_only) or (soft_cap_breach and normal_rebal_due):
                eff_target_weights = dict(planned_exec_weights)
                dust_unwound_sleeves = list(planned_dust_unwinds)
            else:
                eff_target_weights, dust_unwound_sleeves = _apply_single_step_unwind_cap(
                    eff_target_weights,
                    actual_weights,
                    max_single_step_unwind_frac=1.0,
                    dust_unwind_full_threshold_weight=eff_dust_unwind_threshold,
                    hlp_lockup_active=hlp_lockup_active,
                    locked_floor_weights={"hlp_savings_reserve": locked_hlp_weight} if hlp_lockup_active else None,
                )
                if cfg.max_rebalance_step_weight > 0.0 and not (cb_halted or reserve_floor_breach):
                    breach_exempt_dec = {
                        sk
                        for sk in eff_target_weights
                        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
                        and (
                            (sk == "crisis_cta" and cta_cap_breach)
                            or (sk == "spot_perp_paper" and hlp_cap_breach)
                            or (SLEEVE_RISK_CLUSTERS.get(sk) == "xs_momentum_cluster" and xs_cluster_cap_breach)
                            or (
                                cfg.enable_sleeve_dd_brake
                                and as_float((sleeves.get(sk) or {}).get("trailing_dd_pct")) >= cfg.sleeve_dd_stop_pct
                            )
                            or (cusum_quarantine_breach and sk in quarantined_sleeves_set)
                            or (readiness_zero_cap_breach and sk in zero_cap_breach_sleeves)
                        )
                    }
                    eff_target_weights = _apply_symmetric_step_clamp(
                        eff_target_weights,
                        exempt_decrease_keys=breach_exempt_dec,
                        skip_keys=set(dust_unwound_sleeves),
                    )
            # Cap any single-step HLP inflow strictly to <= target_hlp_reserve_weight and 24h rolling inflow cap
            cur_hlp_w_rebal = max(0.0, as_float(actual_weights.get("hlp_savings_reserve"), 0.0))
            tgt_hlp_w_rebal = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
            if tgt_hlp_w_rebal > cur_hlp_w_rebal + 1e-9:
                sp_hlp_used = max(0.0, as_float(eff_target_weights.get("spot_perp_paper"), 0.0)) * internal_hlp_share
                max_hlp_target_inflow = max(
                    cur_hlp_w_rebal,
                    min(
                        eff_cfg.target_hlp_reserve_weight,
                        max(0.0, eff_cfg.max_hlp_reserve_weight - sp_hlp_used),
                    ),
                )
                daily_capped_hlp_w = tgt_hlp_w_rebal
                if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                    recent_24h_hlp_usd = sum(
                        max(0.0, as_float(t.get("amount_usd")))
                        for t in hlp_tranches
                        if isinstance(t, dict)
                        and as_int(t.get("ts_ms"), 0) > 0
                        and (ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                    )
                    rem_daily_hlp_usd = max(
                        0.0,
                        eff_cfg.max_daily_hlp_inflow_weight * max(gross_before_rebal, 1.0) - recent_24h_hlp_usd,
                    )
                    daily_capped_hlp_w = cur_hlp_w_rebal + rem_daily_hlp_usd / max(gross_before_rebal, 1.0)
                capped_hlp_w = min(
                    tgt_hlp_w_rebal,
                    cur_hlp_w_rebal + max(0.0, eff_cfg.target_hlp_reserve_weight),
                    max_hlp_target_inflow,
                    daily_capped_hlp_w,
                )
                if tgt_hlp_w_rebal > capped_hlp_w + 1e-9:
                    hlp_overflow_w = round(tgt_hlp_w_rebal - capped_hlp_w, 4)
                    eff_target_weights["hlp_savings_reserve"] = round(capped_hlp_w, 4)
                    eff_target_weights["tier0_lending_reserve"] = round(
                        eff_target_weights.get("tier0_lending_reserve", 0.0) + hlp_overflow_w, 4
                    )
        elif eff_cfg.max_daily_hlp_inflow_weight > 0.0:
            init_hlp_w = max(0.0, as_float(eff_target_weights.get("hlp_savings_reserve"), 0.0))
            if init_hlp_w > eff_cfg.max_daily_hlp_inflow_weight + 1e-9:
                init_cap_w = round(eff_cfg.max_daily_hlp_inflow_weight, 4)
                eff_target_weights["hlp_savings_reserve"] = init_cap_w
                eff_target_weights["tier0_lending_reserve"] = round(
                    eff_target_weights.get("tier0_lending_reserve", 0.0) + (init_hlp_w - init_cap_w), 4
                )
        if budget:
            # An emergency cut alone must never finance unrelated buys.
            if budget_breach and not (normal_rebal_due or hard_breach or derisk_blocked_payback_only):
                eff_target_weights = dict(held)
                dust_unwound_sleeves = []
            eff_target_weights = budget.limit(eff_target_weights, held)
        rebal_turnover = 0.5 * sum(abs(eff_target_weights[k] - actual_weights.get(k, 0.0)) for k in eff_target_weights)
        if is_initial:
            # Bootstrap turnover into trading sleeves (sized off full initial gross capital; optionally
            # scaled by deployed_frac in prod so flat sleeves do not pay phantom entry fees).
            # HLP, Yield Stack & Tier-0 lending are vault/lending deposits; CTA entry cost was charged above.
            boot_cost = sum(
                prev_gross
                * w
                * (
                    max(_min_cost_dep, min(1.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
                    if cfg.scale_bootstrap_by_deployed_frac
                    else 1.0
                )
                * (_sleeve_rebal_bps(k) / 1e4)
                for k, w in eff_target_weights.items()
                if k not in _reserve_leg_keys
            )
            rebal_cost_usd = round(boot_cost, 4)
            rebal_flow_netting_savings_usd = 0.0
        else:
            # HLP/lending transfers and undeployed flat-sleeve cash carry 0 bps trading fee;
            # CTA turnover is already charged separately via cta_cost_ret.
            raw_rebal_cost = 0.5 * sum(
                gross_before_rebal
                * abs(eff_target_weights[k] - actual_weights.get(k, 0.0))
                * _eff_traded_dep_frac(k, eff_target_weights[k], actual_weights.get(k, 0.0))
                * (_sleeve_rebal_bps(k) / 1e4)
                for k in eff_target_weights
                if k not in _reserve_leg_keys
            )
            try:
                eff_target_alloc = {k: gross_before_rebal * w for k, w in eff_target_weights.items()}
                actual_flow_netting = compute_rebalance_flow_netting(
                    data_root,
                    prev_alloc_usd=alloc_usd,
                    target_alloc_usd=eff_target_alloc,
                    cta_state={"weights": cta_snap["weights"]},
                    prev_cta_state=cta_state,
                    est_fee_bps=cfg.rebalance_cost_bps,
                )
            except Exception:
                actual_flow_netting = flow_netting
            rebal_flow_netting_savings_usd = _compute_netting_savings_on_cost_basis(
                naive_cost_usd=raw_rebal_cost,
                tgt_w=eff_target_weights,
                act_w=actual_weights,
                netting_doc=actual_flow_netting,
            )
            rebal_cost_usd = round(max(0.0, raw_rebal_cost - rebal_flow_netting_savings_usd), 4)
        prev_hlp_usd_before_rebal = as_float(alloc_usd.get("hlp_savings_reserve"))
        if is_initial:
            base_eq = max(prev_gross - rebal_cost_usd, 1.0)
            alloc_usd = _allocate_exact_usd(base_eq, eff_target_weights)
            if cta_entry_cost > 0 and "crisis_cta" in alloc_usd:
                alloc_usd["crisis_cta"] = round(max(0.0, alloc_usd["crisis_cta"] - cta_entry_cost), 4)
            post_eq = sum(alloc_usd.values())
            hlp_dep_init = as_float(alloc_usd.get("hlp_savings_reserve"))
            if hlp_dep_init > 1e-6:
                hlp_last_deposit_ts_ms = ts_ms
                hlp_tranches = [{"ts_ms": ts_ms, "amount_usd": round(hlp_dep_init, 4)}]
        else:
            post_eq = max(gross_before_rebal - rebal_cost_usd, 1.0)
            def _allocate_with_pinned_hlp(pinned_usd: float) -> tuple[dict[str, float], dict[str, float]]:
                pinned_w = min(1.0, max(0.0, pinned_usd / max(post_eq, 1.0)))
                rem_eq = max(0.0, post_eq - pinned_usd)
                proj_caps = _build_projection_caps(
                    eff_target_weights,
                    sleeves,
                    cfg=eff_cfg,
                    internal_hlp_share=internal_hlp_share,
                    cusum_budget_scales=cusum_budget_scales_tick,
                )
                proj_w = _project_capped_simplex_weights(
                    {**eff_target_weights, "hlp_savings_reserve": pinned_w},
                    caps=proj_caps,
                    floors={"hlp_savings_reserve": pinned_w},
                    fixed_keys={"hlp_savings_reserve"},
                    max_xs_cluster_weight=eff_cfg.max_xs_cluster_weight,
                )
                if budget:
                    proj_w = budget.limit(proj_w, {**held, "hlp_savings_reserve": pinned_w})
                other_w = {k: max(0.0, float(v)) for k, v in proj_w.items() if k != "hlp_savings_reserve"}
                other_sum = sum(other_w.values())
                if rem_eq > 0.0 and other_sum > 0.0:
                    norm_other = {k: v / other_sum for k, v in other_w.items()}
                    out_usd = _allocate_exact_usd(rem_eq, norm_other)
                else:
                    out_usd = {k: 0.0 for k in other_w}
                out_usd["hlp_savings_reserve"] = pinned_usd
                return out_usd, proj_w

            if (
                hlp_lockup_active
                and as_float(target_weights.get("hlp_savings_reserve")) < actual_weights.get("hlp_savings_reserve", 0.0)
                and locked_hlp_usd >= prev_hlp_usd_before_rebal - 1e-2
            ):
                # Hold locked HLP at its exact pre-rebalance USD balance so 4dp weight rounding
                # never synthesizes a tiny deposit that would falsely restart the 96h vault lockup.
                pinned_hlp_usd = round(min(post_eq, max(0.0, prev_hlp_usd_before_rebal)), 2)
                alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
            else:
                alloc_usd = _allocate_exact_usd(post_eq, eff_target_weights)
                if hlp_lockup_active and locked_hlp_usd > 0.0:
                    locked_floor_usd = min(post_eq, locked_hlp_usd)
                    if as_float(alloc_usd.get("hlp_savings_reserve")) < locked_floor_usd - 1e-4:
                        pinned_hlp_usd = round(min(post_eq, max(locked_floor_usd, 0.0)), 2)
                        alloc_usd, eff_target_weights = _allocate_with_pinned_hlp(pinned_hlp_usd)
        before_weights_snap = dict(actual_weights)
        actual_weights = dict(eff_target_weights)
        prev_target_snap = state.get("last_target_weights") if isinstance(state.get("last_target_weights"), dict) else None
        prev_post_rebal_snap = (
            state.get("last_post_rebal_weights") if isinstance(state.get("last_post_rebal_weights"), dict) else None
        )
        state["last_target_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
        state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
        if not is_initial:
            new_hlp_usd = as_float(alloc_usd.get("hlp_savings_reserve"))
            if new_hlp_usd > prev_hlp_usd_before_rebal + hlp_dust_usd:
                added_hlp_usd = round(new_hlp_usd - prev_hlp_usd_before_rebal, 4)
                hlp_tranches.append({"ts_ms": ts_ms, "amount_usd": added_hlp_usd})
                hlp_last_deposit_ts_ms = ts_ms
            elif new_hlp_usd > prev_hlp_usd_before_rebal + 1e-2 and hlp_tranches:
                # Absorb sub-0.05% NAV rounding dust into the oldest tranche without starting a false 96h lockup
                oldest_tr_idx = min(range(len(hlp_tranches)), key=lambda i: hlp_tranches[i]["ts_ms"])
                hlp_tranches[oldest_tr_idx]["amount_usd"] = round(
                    hlp_tranches[oldest_tr_idx]["amount_usd"] + (new_hlp_usd - prev_hlp_usd_before_rebal),
                    4,
                )
            elif new_hlp_usd < prev_hlp_usd_before_rebal - 1e-2:
                withdraw_rem = prev_hlp_usd_before_rebal - new_hlp_usd
                # FIFO withdrawal: unlocked tranches first (oldest-first), then oldest locked if forced
                unlocked_idx = [
                    i for i, t in enumerate(hlp_tranches)
                    if hlp_lockup_ms <= 0 or (ts_ms - t["ts_ms"]) >= hlp_lockup_ms
                ]
                locked_idx = [i for i in range(len(hlp_tranches)) if i not in unlocked_idx]
                for idx in unlocked_idx + locked_idx:
                    if withdraw_rem <= 1e-6:
                        break
                    take_tr = min(withdraw_rem, hlp_tranches[idx]["amount_usd"])
                    hlp_tranches[idx]["amount_usd"] = round(hlp_tranches[idx]["amount_usd"] - take_tr, 4)
                    withdraw_rem -= take_tr
                hlp_tranches = [t for t in hlp_tranches if t["amount_usd"] > 1e-4]
                if not hlp_tranches:
                    hlp_last_deposit_ts_ms = 0
            state["rebalances_count"] = as_int(state.get("rebalances_count"), 0) + 1
            # A scoped single-sleeve cap cut (e.g. CUSUM quarantine) leaves all unrelated sleeves
            # untouched, so preserve the existing portfolio-wide cooldown clock instead of locking
            # out normal portfolio rebalances for another cooldown window.
            if not (scoped_cap_remediation_only and last_rebal_ms > 0):
                state["last_rebalance_ms"] = ts_ms
                state["last_rebalance_ts_ms"] = ts_ms
            state["last_rebalance_deltas"] = {
                k: round(eff_target_weights.get(k, 0.0) - before_weights_snap.get(k, 0.0), 6)
                for k in (set(eff_target_weights) | set(before_weights_snap))
            }
            if budget_breach:
                rebal_reason = "paper_risk_budget"
            elif hard_breach:
                rebal_reason = "hard_limit_breach"
            elif max_drift_pct >= cfg.rebalance_deadband_pct:
                rebal_reason = f"deadband_drift({max_drift_pct:.2f}%)"
            else:
                rebal_reason = f"deadband_l1_drift({l1_drift_pct:.2f}%)"
            canon_rebal_reason = "cap_breach" if hard_breach or budget_breach else "weight_drift"
            rebal_reasons_map = dict(state.get("rebalance_reasons") or {})
            rebal_reasons_map[canon_rebal_reason] = as_int(rebal_reasons_map.get(canon_rebal_reason), 0) + 1
            state["rebalance_reasons"] = rebal_reasons_map
            turnover_usd = round(gross_before_rebal * rebal_turnover, 2)
            state["cum_turnover_usd"] = round(as_float(state.get("cum_turnover_usd")) + turnover_usd, 2)

            all_w_keys = set(before_weights_snap) | set(eff_target_weights)
            rebal_market_nav_drift_pct: float | None = market_nav_drift_pct
            if prev_post_rebal_snap:
                mk_keys = all_w_keys | set(prev_post_rebal_snap)
                rebal_market_nav_drift_pct = round(
                    0.5 * sum(abs(before_weights_snap.get(k, 0.0) - as_float(prev_post_rebal_snap.get(k))) for k in mk_keys) * 100.0,
                    2,
                )
            rebal_optimizer_target_jump_pct: float | None = optimizer_target_jump_pct
            if prev_target_snap:
                tj_keys = all_w_keys | set(prev_target_snap)
                rebal_optimizer_target_jump_pct = round(
                    0.5 * sum(abs(eff_target_weights.get(k, 0.0) - as_float(prev_target_snap.get(k))) for k in tj_keys) * 100.0,
                    2,
                )
            rebal_delta_daily_exp, _ = compute_rebalance_expected_daily_carry_usd(
                before_weights_snap,
                eff_target_weights,
                sleeves,
                gross_equity_usd=gross_before_rebal,
                cfg=cfg,
                tier0_apr_pct=tier0_apr_cta,
            )
            rebal_expected_7d_uplift_usd = round(rebal_delta_daily_exp * 7.0, 4)

            from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

            ap_sha = current_build_sha()
            ap_cfg_hash = compute_config_hash(epoch_config)
            if hard_breach:
                rebal_trigger_reason = "hard_limit_breach"
            elif (
                rebal_optimizer_target_jump_pct is not None
                and rebal_optimizer_target_jump_pct >= cfg.rebalance_deadband_pct
                and (
                    rebal_market_nav_drift_pct is None
                    or rebal_optimizer_target_jump_pct > rebal_market_nav_drift_pct * 1.25
                )
            ):
                rebal_trigger_reason = "regime_shift"
            else:
                rebal_trigger_reason = "drift_band_breach"
            _append_parquet(
                rebal_path,
                [
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "reason": rebal_reason,
                        "trigger_reason": rebal_trigger_reason,
                        "max_drift_pct": max_drift_pct,
                        "market_nav_drift_pct": rebal_market_nav_drift_pct,
                        "optimizer_target_jump_pct": rebal_optimizer_target_jump_pct,
                        "expected_7d_yield_uplift_usd": rebal_expected_7d_uplift_usd,
                        "delta_expected_daily_net_carry_usd": round(delta_expected_daily_net_carry_usd, 4),
                        "rebalance_payback_days_est": rebalance_payback_days_est,
                        "policy_floor_cold_start_payback_override": bool(policy_floor_cold_start_payback_override),
                        "hlp_lockup_remaining_hours": pre_rebal_hlp_lockup_remaining_h,
                        "hlp_locked_weight_before": round(locked_hlp_weight, 6),
                        "netting_fee_savings_usd": round(rebal_flow_netting_savings_usd, 4),
                        "turnover_pct": round(rebal_turnover * 100.0, 2),
                        "turnover_usd": turnover_usd,
                        "cost_usd": rebal_cost_usd,
                        "gross_equity_usd": round(post_eq, 2),
                        "build_sha": ap_sha,
                        "config_hash": ap_cfg_hash,
                        "before_weights_json": json.dumps(before_weights_snap, sort_keys=True),
                        "after_weights_json": json.dumps(actual_weights, sort_keys=True),
                    }
                ],
            )
    elif not nav_guard_triggered and not is_initial and (not budget or budget.mode == "normal"):
        # Unwind genuine zero-target residual dust sleeves (including <=8% zero-capped/underwater/flat residuals)
        # in a single step while NEVER ping-pong liquidating a healthy active sleeve with open positions (e.g. hip3)
        # that was recently bought or sits at >2.5% weight during a skipped/cooldown tick.
        dust_keys: list[tuple[str, float]] = []
        for dk, dv in list(alloc_usd.items()):
            dv_f = max(0.0, as_float(dv))
            if dv_f <= 1.0 or dk == "tier0_lending_reserve":
                continue
            if dk == "hlp_savings_reserve" and hlp_lockup_active:
                continue
            tgt_d = as_float(target_weights.get(dk), 0.0)
            act_d = dv_f / max(gross_before_rebal, 1.0)
            if tgt_d > 1e-6 or act_d <= 0.001:
                continue
            s_inf_dk = sleeves.get(dk) or {}
            is_zero_capped_dk = (
                as_float(_tick_hard_caps.get(dk), 1.0) <= 1e-6
                or dk in quarantined_sleeves_set
                or dk in zero_cap_breach_sleeves
            )
            if (
                not is_zero_capped_dk
                and hours_since_last_rebal is not None
                and hours_since_last_rebal < 12.0
                and as_float(_prev_deltas_guard.get(dk), 0.0) >= 0.005
            ):
                continue
            base_eq_dk = _sleeve_health_baseline_equity_usd(
                s_inf_dk, as_float(s_inf_dk.get("starting_capital_usd"), 0.0)
            )
            underwater_dk = base_eq_dk > 0.0 and as_float(s_inf_dk.get("equity_usd"), base_eq_dk) < base_eq_dk * 0.999
            flat_dk = as_int(s_inf_dk.get("positions_count"), 0) == 0
            eff_offcycle_dust_thresh = (
                eff_dust_unwind_threshold
                if (is_zero_capped_dk or underwater_dk or flat_dk)
                else min(eff_dust_unwind_threshold, 0.025)
            )
            if act_d < eff_offcycle_dust_thresh:
                dust_keys.append((dk, dv_f))
        if dust_keys:
            hlp_apr_t = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
            direct_hlp_cap_t = min(
                eff_cfg.target_hlp_reserve_weight,
                max(
                    0.0,
                    eff_cfg.max_hlp_reserve_weight - actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share,
                ),
            )
            hlp_room_usd = max(
                0.0,
                (direct_hlp_cap_t - actual_weights.get("hlp_savings_reserve", 0.0)) * gross_before_rebal,
            )
            swept_total_usd = 0.0
            dust_exit_cost_usd = 0.0
            for dk, dv_f in dust_keys:
                if dk not in _reserve_leg_keys:
                    dep_d = max(_min_cost_dep, min(1.0, as_float((sleeves.get(dk) or {}).get("deployed_frac"), 1.0)))
                    exit_cost_d = round(dv_f * dep_d * (_sleeve_rebal_bps(dk) / 1e4), 4)
                else:
                    exit_cost_d = 0.0
                dust_exit_cost_usd += exit_cost_d
                net_proceeds = max(0.0, dv_f - exit_cost_d)
                alloc_usd[dk] = 0.0
                swept_total_usd += net_proceeds
                dust_unwound_sleeves.append(dk)
            rebal_cost_usd = round(dust_exit_cost_usd, 4)
            rem_sweep_usd = swept_total_usd
            to_ys_tail = 0.0
            to_hlp = 0.0
            t0_info_tail = sleeves.get("tier0_lending_reserve") or {}
            eff_ys_cap_tail = _effective_yield_stack_cap(eff_cfg, t0_info_tail)
            ys_apr_tail, _ = _compute_yield_stack_blended_apr(eff_cfg, t0_info_tail, max(eff_ys_cap_tail, 0.05))
            ys_room_usd = max(
                0.0,
                (eff_ys_cap_tail - actual_weights.get("hyperevm_yield_stack", 0.0)) * gross_before_rebal,
            )
            ys_can_receive_tail = (
                cfg.enable_yield_stack_priority_sweep
                and (not cb_halted)
                and ("hyperevm_yield_stack" not in dust_unwound_sleeves)
                and bool(t0_info_tail.get("yield_stack_healthy", False))
                and ys_apr_tail > max(eff_cfg.yield_stack_min_apr_pct, tier0_apr_cta)
                and ys_room_usd > 1e-2
            )
            if ys_can_receive_tail and rem_sweep_usd > 1e-6:
                to_ys_tail = min(rem_sweep_usd, ys_room_usd)
                rem_sweep_usd -= to_ys_tail
            # Never deposit tail dust into HLP while 96h lockup is active (would restart lockup)
            # or when Yield Stack priority sweep is enabled with Yield Stack out-yielding HLP.
            if eff_cfg.max_daily_hlp_inflow_weight > 0.0:
                recent_24h_tail_usd = sum(
                    max(0.0, as_float(t.get("amount_usd")))
                    for t in hlp_tranches
                    if isinstance(t, dict)
                    and as_int(t.get("ts_ms"), 0) > 0
                    and (ts_ms - as_int(t.get("ts_ms"), 0)) < 86_400_000
                )
                rem_daily_tail_usd = max(
                    0.0,
                    eff_cfg.max_daily_hlp_inflow_weight * max(gross_before_rebal, 1.0) - recent_24h_tail_usd,
                )
                hlp_room_usd = min(hlp_room_usd, rem_daily_tail_usd)
            hlp_can_receive = (
                (not cb_halted)
                and (not hlp_lockup_active)
                and ("hlp_savings_reserve" not in dust_unwound_sleeves)
                and hlp_apr_t > tier0_apr_cta
                and hlp_room_usd > 1e-2
                and (not (cfg.enable_yield_stack_priority_sweep and ys_can_receive_tail and ys_apr_tail >= hlp_apr_t))
            )
            if hlp_can_receive and rem_sweep_usd > 1e-6:
                cand_to_hlp = min(rem_sweep_usd, hlp_room_usd)
                if (cand_to_hlp / max(gross_before_rebal, 1.0)) >= cfg.hlp_deposit_min_delta_weight:
                    to_hlp = cand_to_hlp
                    rem_sweep_usd -= to_hlp
            to_tier0 = max(0.0, rem_sweep_usd)
            if to_ys_tail > 1e-6:
                alloc_usd["hyperevm_yield_stack"] = round(as_float(alloc_usd.get("hyperevm_yield_stack")) + to_ys_tail, 2)
            if to_hlp > 1e-6:
                alloc_usd["hlp_savings_reserve"] = round(as_float(alloc_usd.get("hlp_savings_reserve")) + to_hlp, 2)
                hlp_tranches.append({"ts_ms": ts_ms, "amount_usd": round(to_hlp, 4)})
                hlp_last_deposit_ts_ms = ts_ms
            if to_tier0 > 0.0:
                alloc_usd["tier0_lending_reserve"] = round(as_float(alloc_usd.get("tier0_lending_reserve")) + to_tier0, 2)
            tot_after_tail = sum(max(0.0, as_float(v)) for v in alloc_usd.values())
            if tot_after_tail > 0.0:
                actual_weights = {
                    k: round(max(0.0, as_float(v)) / tot_after_tail, 4) for k, v in alloc_usd.items()
                }
            tail_sweep_usd = round(swept_total_usd, 2)
            rebal_reason = "zero_target_tail_sweep"

    # Compute post-tick Portable Alpha Overlay BEFORE finalizing NAV & fee accounting so
    # entry, governor-driven resizing, and exit costs are priced and deducted from NAV and churn.
    pre_ov_gross = max(sum(alloc_usd.values()), 1.0)
    pa_cta_gross_lev = float(cta_snap["gross_leverage"])
    pa_cta_idle_share = max(
        as_float(cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, pa_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    pre_ov_gross_share = (pre_ov_gross / start_cap) if start_cap > 0 else 1.0
    hwm_gross_share_pa = max(as_float(state.get("hwm_gross_share_price"), 1.0), pre_ov_gross_share)
    hwm_net_share_pa = as_float(state.get("hwm_net_share_price"), 1.0)
    est_net_share_pa = (
        (prev_net * (pre_ov_gross / prev_gross) / start_cap)
        if (prev_gross > 0 and start_cap > 0)
        else pre_ov_gross_share
    )
    port_dd_for_pa = max(
        0.0,
        (hwm_net_share_pa - est_net_share_pa) / max(hwm_net_share_pa, 1e-6) * 100.0,
        (hwm_gross_share_pa - pre_ov_gross_share) / max(hwm_gross_share_pa, 1e-6) * 100.0,
    )
    realized_port_vol_pct = _compute_realized_portfolio_ann_vol_pct(ticks_path, pre_ov_gross, ts_ms)
    if nav_guard_triggered:
        pa_post_overlay_usd = dict(prev_overlay_usd)
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=prev_freed_margin_causal,
            cb_halted=cb_halted,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        pa_telemetry["overlay_usd"] = pa_post_overlay_usd
        pa_telemetry["overlay_total_usd"] = round(sum(pa_post_overlay_usd.values()), 2)
        pa_telemetry["overlay_total_weight_pct"] = round(
            sum(pa_post_overlay_usd.values()) / max(pre_ov_gross, 1.0) * 100.0, 2
        )
        pa_telemetry["reason"] = "nav_guard_preserved"
    else:
        pa_telemetry = compute_portable_alpha_overlay(
            alloc_usd,
            sleeves,
            portfolio_nav_usd=pre_ov_gross,
            portfolio_dd_pct=port_dd_for_pa,
            portfolio_ann_vol_pct=realized_port_vol_pct,
            cfg=eff_cfg,
            yield_collat_cfg=yield_collat_cfg,
            cta_idle_collateral_share=pa_cta_idle_share,
            cta_gross_leverage=pa_cta_gross_lev,
            freed_hc_margin_usd=0.0,
            cb_halted=cb_halted,
            cusum_budget_scales=cusum_budget_scales_tick,
            tier0_apr_pct=tier0_apr_cta,
        )
        pa_post_overlay_usd = dict(pa_telemetry.get("overlay_usd") or {})
        # Suppress 4h Portable Alpha Overlay micro-churn when L1 overlay drift stays inside deadband,
        # while NEVER suppressing any safety-driven reduction (CB halt, forced exit, or tightening of
        # vol / DD / zero-netting margin / stressed-MMR governors).
        _any_gov_tight = min(
            as_float(pa_telemetry.get("vol_governor_mult"), 1.0),
            as_float(pa_telemetry.get("dd_brake_mult"), 1.0),
            as_float(pa_telemetry.get("zero_netting_margin_mult"), 1.0),
            as_float(pa_telemetry.get("mmr_guard_mult"), 1.0),
        ) < (1.0 - 1e-9)
        _has_safety_reduction = _any_gov_tight and (
            sum(pa_post_overlay_usd.values()) < sum(prev_overlay_usd.values()) - 1e-2
            or any(
                as_float(pa_post_overlay_usd.get(k_p)) < as_float(prev_overlay_usd.get(k_p)) - 1e-2
                for k_p in prev_overlay_usd
            )
        )
        _prev_ov_tot = sum(as_float(v) for v in prev_overlay_usd.values())
        _max_ov_cap_eff = min(0.35, max(0.0, float(eff_cfg.max_portable_alpha_overlay_weight)))
        _max_single_ov_eff = max(0.01, min(0.20, float(eff_cfg.portable_alpha_max_single_sleeve_weight)))
        _max_phys_ratio_eff = max(0.10, min(1.0, float(eff_cfg.portable_alpha_max_phys_ratio)))
        _prev_exceeds_cap = _prev_ov_tot > (_max_ov_cap_eff * max(pre_ov_gross, 1.0) + 1e-2)
        _prev_exceeds_per_sleeve_cap = any(
            as_float(prev_overlay_usd.get(k_p))
            > min(_max_phys_ratio_eff * max(0.0, as_float(alloc_usd.get(k_p))), _max_single_ov_eff * max(pre_ov_gross, 1.0)) + 1e-2
            for k_p in prev_overlay_usd
            if as_float(prev_overlay_usd.get(k_p)) > 1.0
        )
        if (
            cfg.portable_alpha_rebal_deadband_pct > 0.0
            and prev_overlay_usd
            and not cb_halted
            and port_dd_for_pa < cfg.portable_alpha_dd_brake_start_pct
            and not _has_safety_reduction
            and not _prev_exceeds_cap
            and not _prev_exceeds_per_sleeve_cap
            and not any(
                as_float(prev_overlay_usd.get(k_p)) > 1.0 and as_float(pa_post_overlay_usd.get(k_p)) <= 1.0
                for k_p in prev_overlay_usd
            )
        ):
            ov_l1_usd = sum(
                abs(as_float(pa_post_overlay_usd.get(k_d)) - as_float(prev_overlay_usd.get(k_d)))
                for k_d in (set(pa_post_overlay_usd) | set(prev_overlay_usd))
            )
            ov_l1_pct = (ov_l1_usd / max(pre_ov_gross, 1.0)) * 100.0
            if ov_l1_pct < float(cfg.portable_alpha_rebal_deadband_pct):
                held_metrics = _evaluate_portable_alpha_overlay_metrics(
                    alloc_usd,
                    sleeves,
                    overlay_usd=prev_overlay_usd,
                    portfolio_nav_usd=pre_ov_gross,
                    cfg=eff_cfg,
                    yield_collat_cfg=yield_collat_cfg,
                    cta_idle_collateral_share=pa_cta_idle_share,
                    cta_gross_leverage=pa_cta_gross_lev,
                    freed_hc_margin_usd=0.0,
                )
                pa_post_overlay_usd = dict(held_metrics["overlay_usd"])
                pa_telemetry.update(held_metrics)
                pa_telemetry["deadband_held"] = True
    pa_telemetry["realized_port_vol_pct"] = realized_port_vol_pct

    overlay_rebal_cost_usd = 0.0
    overlay_turnover_usd = 0.0
    overlay_exec_notional_usd = 0.0
    if not nav_guard_triggered and (pa_post_overlay_usd or prev_overlay_usd):
        ov_keys = sorted(set(pa_post_overlay_usd) | set(prev_overlay_usd))
        ov_deltas = {k: pa_post_overlay_usd.get(k, 0.0) - prev_overlay_usd.get(k, 0.0) for k in ov_keys}
        overlay_turnover_usd = round(sum(abs(d) for d in ov_deltas.values()), 2)
        if overlay_turnover_usd > 1e-2:
            naive_ov_notional = 0.0
            naive_ov_cost = 0.0
            for k_ov, d_ov in ov_deltas.items():
                if abs(d_ov) <= 1e-2:
                    continue
                s_info_ov = sleeves.get(k_ov) if isinstance(sleeves.get(k_ov), dict) else {}
                dep_ov = max(0.0, min(1.0, as_float(s_info_ov.get("deployed_frac"), 0.0)))
                lev_ov = max(dep_ov, as_float(s_info_ov.get("leverage"), dep_ov)) if dep_ov > 0.0 else 0.0
                exec_n_ov = abs(d_ov) * lev_ov
                naive_ov_notional += exec_n_ov
                naive_ov_cost += exec_n_ov * (_sleeve_rebal_bps(k_ov) / 1e4)
            ov_flow_net: dict[str, Any] = {}
            try:
                ov_flow_net = compute_rebalance_flow_netting(
                    data_root,
                    prev_alloc_usd=prev_overlay_usd,
                    target_alloc_usd=pa_post_overlay_usd,
                    est_fee_bps=cfg.rebalance_cost_bps,
                )
            except Exception:
                ov_flow_net = {}
            gross_ov_flow = max(0.0, as_float(ov_flow_net.get("gross_flow_notional_usd"), 0.0))
            net_ov_flow = max(0.0, as_float(ov_flow_net.get("net_flow_notional_usd"), 0.0))
            if gross_ov_flow > 1e-2:
                part_ov = [k_ov for k_ov, d_ov in ov_deltas.items() if abs(d_ov) > 1e-2]
                wt_bps_num = sum(abs(ov_deltas[k_ov]) * _sleeve_rebal_bps(k_ov) for k_ov in part_ov)
                wt_bps_den = sum(abs(ov_deltas[k_ov]) for k_ov in part_ov)
                eff_ov_bps = (wt_bps_num / wt_bps_den) if wt_bps_den > 1e-9 else cfg.rebalance_cost_bps
                overlay_exec_notional_usd = round(net_ov_flow, 2)
                overlay_rebal_cost_usd = round(net_ov_flow * (eff_ov_bps / 1e4), 4)
            else:
                overlay_exec_notional_usd = round(naive_ov_notional, 2)
                overlay_rebal_cost_usd = round(naive_ov_cost, 4)

    physical_rebal_cost_usd = rebal_cost_usd
    if overlay_rebal_cost_usd > 0.0:
        rebal_cost_usd = round(rebal_cost_usd + overlay_rebal_cost_usd, 4)
        state["cum_turnover_usd"] = round(as_float(state.get("cum_turnover_usd")) + overlay_turnover_usd, 2)
        lock_hlp_floor = locked_hlp_usd if hlp_lockup_active else 0.0
        headroom_map = {
            k_a: (
                max(0.0, as_float(v_a) - lock_hlp_floor)
                if k_a == "hlp_savings_reserve"
                else max(0.0, as_float(v_a))
            )
            for k_a, v_a in alloc_usd.items()
        }
        tot_headroom = sum(headroom_map.values())
        if tot_headroom > overlay_rebal_cost_usd + 1.0:
            ded_rem = overlay_rebal_cost_usd
            top_k = max(headroom_map, key=lambda k_h: headroom_map[k_h])
            for k_a, hr_a in headroom_map.items():
                if hr_a <= 0.0 or k_a == top_k:
                    continue
                cut_a = round(overlay_rebal_cost_usd * (hr_a / tot_headroom), 4)
                alloc_usd[k_a] = round(max(0.0, as_float(alloc_usd.get(k_a)) - cut_a), 4)
                ded_rem -= cut_a
            alloc_usd[top_k] = round(max(0.0, as_float(alloc_usd.get(top_k)) - ded_rem), 4)
        else:
            tot_pos = sum(max(0.0, as_float(v_a)) for v_a in alloc_usd.values())
            if tot_pos > 1.0:
                scale_ov = max(1.0, tot_pos - overlay_rebal_cost_usd) / tot_pos
                alloc_usd = {k_a: round(max(0.0, as_float(v_a)) * scale_ov, 4) for k_a, v_a in alloc_usd.items()}
        tot_after_ov = sum(max(0.0, as_float(v_a)) for v_a in alloc_usd.values())
        if tot_after_ov > 0.0:
            actual_weights = {k_a: round(max(0.0, as_float(v_a)) / tot_after_ov, 4) for k_a, v_a in alloc_usd.items()}

    gross_equity = round(sum(alloc_usd.values()), 2)
    gross_share = round(gross_equity / start_cap, 6) if start_cap > 0 else 1.0
    gross_ret_pct = round((gross_share - 1.0) * 100.0, 4)
    if pa_post_overlay_usd:
        pa_telemetry["overlay_total_weight_pct"] = round(
            sum(pa_post_overlay_usd.values()) / max(gross_equity, 1.0) * 100.0, 2
        )
    # ``max_drift_pct`` above is the PRE-rebalance drift that drove the decision; telemetry and the
    # HLAutopilotRiskLimitBreach alert must see the drift that remains AFTER this tick's rebalance.
    pre_rebalance_drift_pct = max_drift_pct
    pre_rebalance_l1_drift_pct = l1_drift_pct
    post_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) * 100.0 for k in exec_target_weights), default=0.0),
        3,
    )
    post_l1_drift_pct = round(
        sum(abs(actual_weights.get(k, 0.0) - exec_target_weights[k]) for k in exec_target_weights) * 100.0, 3
    )

    # 4. Gross vs Net-of-Fee HWM Share Price Accounting
    # ``pre_perf_net`` = net NAV after management fees but before the (accrued) performance fee.
    # The perf fee accrues as a reversible liability each tick and is crystallized (paid, HWM reset)
    # only at the first tick of a new fee period. If the prior tick was NAV-guard clamped
    # (``prior_deferred_hours > 0``), apply the confirmed ``tick_gross_ret`` BEFORE crystallizing!
    tick_gross_ret = (gross_equity / prev_gross - 1.0) if prev_gross > 0 else 0.0
    hwm_share = as_float(state.get("hwm_net_share_price"), 1.0)
    hwm_hurdle_share = max(hwm_share, as_float(state.get("hwm_hurdle_share_price"), hwm_share))
    prev_accrued = as_float(state.get("accrued_perf_fee_usd"), 0.0)
    prev_pre_perf = as_float(state.get("pre_perf_net_equity_usd"), prev_net + prev_accrued)
    period_key = _fee_period_key(ts_ms, cfg.perf_fee_crystallization)
    prev_period = str(state.get("perf_fee_period") or period_key)
    eff_period_key = prev_period if nav_guard_triggered else period_key
    perf_fee_usd = 0.0  # crystallized this tick
    mgmt_hours = 0.0 if nav_guard_triggered else accrual_hours
    tier0_hurdle_growth = (
        1.0 + (max(0.0, float(tier0_apr_cta)) / 100.0) * (mgmt_hours / HOURS_PER_YEAR)
        if (cfg.perf_fee_hurdle_tier0 and mgmt_hours > 0.0)
        else 1.0
    )
    def _child_idle_reserve_frac(s_info: dict[str, Any]) -> float:
        s_eq_f = as_float(s_info.get("equity_usd"), 0.0)
        # Operational margin buffer (free_cash_usd) on an active sleeve with open positions is active risk capital;
        # unswept free_cash_usd on a completely flat sleeve (positions_count == 0) is idle passive cash.
        is_flat_sleeve = int(as_float(s_info.get("positions_count"), 0.0)) == 0
        free_f = (
            (max(0.0, as_float(s_info.get("free_cash_usd"), 0.0)) / s_eq_f)
            if (is_flat_sleeve and s_eq_f > 0.0 and s_info.get("free_cash_usd") is not None)
            else 0.0
        )
        return min(
            1.0,
            max(0.0, as_float(s_info.get("swept_share"), 0.0))
            + max(0.0, as_float(s_info.get("internal_hlp_share"), 0.0))
            + free_f,
        )

    child_passive_reserve_share = sum(
        max(0.0, pre_rebal_actual_weights.get(sk, 0.0)) * _child_idle_reserve_frac(sleeves.get(sk) or {})
        for sk in pre_rebal_actual_weights
        if sk not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
    )
    cta_gross_lev_fee = sum(abs(sw) for sw in signed_prev_w.values())
    cta_idle_fee_share = (
        max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_gross_lev_fee * max(0.0, cfg.cta_margin_requirement_ratio)))
        if cfg.enable_cta_collateral_yield
        else 0.0
    )
    passive_reserve_share = max(
        0.0,
        min(
            1.0,
            pre_rebal_actual_weights.get("tier0_lending_reserve", 0.0)
            + pre_rebal_actual_weights.get("hlp_savings_reserve", 0.0)
            + pre_rebal_actual_weights.get("hyperevm_yield_stack", 0.0)
            + pre_rebal_actual_weights.get("crisis_cta", 0.0) * cta_idle_fee_share
            + child_passive_reserve_share,
        ),
    )
    mgmt_fee_base_mult = 1.0 if cfg.charge_mgmt_fee_on_passive_reserves else max(0.0, 1.0 - passive_reserve_share)

    if nav_guard_triggered:
        mgmt_fee_usd = 0.0
        pre_perf_net = max(prev_pre_perf, 1.0)
        accrued_perf_fee_usd = round(prev_accrued, 4)
    elif prev_period != period_key and prior_deferred_hours > 0.0:
        # Prior tick in the old period was NAV-guard clamped: apply confirmed return BEFORE crystallizing!
        if cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
        eff_hwm_cryst = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
        mgmt_fee_usd = (
            round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
            if mgmt_hours > 0
            else 0.0
        )
        pre_perf_after_move = max(pre_fee - mgmt_fee_usd, 1.0)
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share_cryst = pre_perf_after_move / start_cap
            if cand_share_cryst > eff_hwm_cryst:
                perf_fee_usd = round((cand_share_cryst - eff_hwm_cryst) * start_cap * (cfg.perf_fee_pct / 100.0), 4)
        pre_perf_net = max(pre_perf_after_move - perf_fee_usd, 1.0)
        if perf_fee_usd > 0 and start_cap > 0:
            hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
            hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        accrued_perf_fee_usd = 0.0
    else:
        cryst_clamped_by_loss = False
        if prev_period != period_key and prev_accrued > 0 and start_cap > 0:
            # Cap crystallized prior-period fee by post-boundary-move HWM excess so a boundary loss
            # never locks in a phantom performance fee, while new-period gains accrue in the new period.
            # Because ``post_move_net`` already includes ``mgmt_hours`` of benchmark growth, advance
            # the Tier-0 hurdle by ``tier0_hurdle_growth`` on this boundary check too.
            hurdle_at_tick_end = (
                max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
                if cfg.perf_fee_hurdle_tier0
                else hwm_share
            )
            post_move_fee_base = prev_pre_perf * (1.0 + tick_gross_ret)
            est_mgmt = (
                round(
                    post_move_fee_base
                    * mgmt_fee_base_mult
                    * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR)
                    * mgmt_hours,
                    4,
                )
                if mgmt_hours > 0
                else 0.0
            )
            post_move_net = max(post_move_fee_base - est_mgmt, 1.0)
            max_cryst = max(
                0.0,
                round((post_move_net / start_cap - hurdle_at_tick_end) * start_cap * (cfg.perf_fee_pct / 100.0), 4),
            )
            accrued_r = round(prev_accrued, 4)
            perf_fee_usd = min(accrued_r, max_cryst)
            if perf_fee_usd > 0:
                if max_cryst < accrued_r:
                    # Boundary tick eroded part of prior-period gain: deduct capped fee from post-move net
                    # and ratchet HWM strictly to the post-loss net share (never the pre-loss peak!).
                    # Persist the elapsed Tier-0 benchmark growth consistently on this boundary path too.
                    cryst_clamped_by_loss = True
                    mgmt_fee_usd = est_mgmt
                    pre_perf_net = max(post_move_net - perf_fee_usd, 1.0)
                    hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
                    hwm_hurdle_share = max(hurdle_at_tick_end, hwm_share)
                else:
                    prev_pre_perf = prev_pre_perf - perf_fee_usd
                    hwm_share = max(hwm_share, round(prev_pre_perf / start_cap, 6))
                    hwm_hurdle_share = max(hwm_hurdle_share, hwm_share)
        if not cryst_clamped_by_loss:
            pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
            mgmt_fee_usd = (
                round(pre_fee * mgmt_fee_base_mult * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
                if mgmt_hours > 0
                else 0.0
            )
            pre_perf_net = max(pre_fee - mgmt_fee_usd, 1.0)
            if cfg.perf_fee_hurdle_tier0:
                hwm_hurdle_share = max(hwm_share, hwm_hurdle_share * tier0_hurdle_growth)
            else:
                hwm_hurdle_share = hwm_share
        elif not cfg.perf_fee_hurdle_tier0:
            hwm_hurdle_share = hwm_share
        eff_hwm_accrue = max(hwm_share, hwm_hurdle_share) if cfg.perf_fee_hurdle_tier0 else hwm_share
        accrued_perf_fee_usd = 0.0
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share = pre_perf_net / start_cap
            if cand_share > eff_hwm_accrue:
                accrued_perf_fee_usd = round((cand_share - eff_hwm_accrue) * start_cap * (cfg.perf_fee_pct / 100.0), 4)

    net_equity = round(pre_perf_net - accrued_perf_fee_usd, 2)
    net_share = round(net_equity / start_cap, 6) if start_cap > 0 else 1.0
    net_ret_pct = round((net_share - 1.0) * 100.0, 4)
    tick_net_delta_actual = net_equity - prev_net
    tick_net_delta_additive = (
        sum(sleeve_tick_pnl.values())
        - rebal_cost_usd
        - mgmt_fee_usd
        - perf_fee_usd
        - (accrued_perf_fee_usd - prev_accrued)
    )
    tick_fee_accrual_rounding = (tick_net_delta_actual - tick_net_delta_additive) if not nav_guard_triggered else 0.0
    cum_fee_accrual_rounding = round(
        as_float(state.get("cum_fee_accrual_rounding_usd")) + tick_fee_accrual_rounding,
        4,
    )

    # Update live CTA coin quantities & drifted MTM weights when not clamped
    unchanged_cta_set = set(cta_snap.get("unchanged_coins") or [])
    final_cta_usd = max(0.0, as_float(alloc_usd.get("crisis_cta")))
    live_cta_gross_lev = float(cta_snap["gross_leverage"])
    live_cta_net_exp = float(cta_snap["net_exposure"])
    if not nav_guard_triggered:
        new_cta_qty: dict[str, float] = {}
        new_cta_weights: dict[str, float] = {}
        for coin, fw in cta_snap["weights"].items():
            px_c = as_float(new_last_closes.get(coin)) or as_float(prev_cta_px.get(coin))
            if abs(float(fw)) <= 1e-12 or px_c <= 0 or final_cta_usd <= 0:
                continue
            if not is_initial and not should_rebalance and coin in unchanged_cta_set and coin in eff_prev_cta_qty:
                q_c = eff_prev_cta_qty[coin]
            else:
                q_c = (final_cta_usd * float(fw)) / px_c
            if cta_reduce_only and risk_policy:
                old_qty = eff_prev_cta_qty.get(coin, 0.0)
                if q_c * old_qty <= 0.0:
                    continue
                if abs(q_c) > abs(old_qty):
                    q_c = old_qty
            new_cta_qty[coin] = q_c
            new_cta_weights[coin] = round((q_c * px_c) / final_cta_usd, 6)
        if final_cta_usd > 0 and new_cta_qty:
            live_cta_gross_lev = round(
                sum(abs(q * (as_float(new_last_closes.get(c)) or as_float(prev_cta_px.get(c)))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
            live_cta_net_exp = round(
                sum(q * (as_float(new_last_closes.get(c)) or as_float(prev_cta_px.get(c))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
        elif final_cta_usd <= 0.0:
            live_cta_gross_lev = 0.0
            live_cta_net_exp = 0.0
        prev_leg_opened = cta_state.get("leg_opened_ms") if isinstance(cta_state.get("leg_opened_ms"), dict) else {}
        new_leg_opened: dict[str, int] = {}
        for coin, new_w in new_cta_weights.items():
            if abs(new_w) < 1e-4:
                continue
            old_w = as_float(prev_cta_w.get(coin), 0.0)
            if abs(old_w) < 1e-4 or (old_w * new_w < 0):
                new_leg_opened[coin] = ts_ms
            elif coin in prev_leg_opened and as_int(prev_leg_opened[coin], 0) > 0:
                new_leg_opened[coin] = as_int(prev_leg_opened[coin], ts_ms)
            else:
                new_leg_opened[coin] = ts_ms
        cta_state["positions_qty"] = {c: round(q, 10) for c, q in new_cta_qty.items()}
        cta_state["weights"] = new_cta_weights
        cta_state["leg_opened_ms"] = new_leg_opened
        cta_state["last_closes"] = new_last_closes
        cta_state["gross_leverage"] = live_cta_gross_lev
        cta_state["net_exposure"] = live_cta_net_exp
        cta_state["short_troughs"] = cta_snap.get("short_troughs") or {}
        cta_state["long_peaks"] = cta_snap.get("long_peaks") or {}
        cta_state["cov_vol_target_applied"] = bool(cta_snap.get("cov_vol_target_applied", False))
        cta_state["ex_ante_port_ann_vol_pct"] = cta_snap.get("ex_ante_port_ann_vol_pct")
        cta_state["funding_apr_by_coin"] = {
            c: round(as_float(f_val), 4)
            for c in sorted(set(new_cta_weights.keys()) | set((cta_snap.get("assets") or {}).keys()))
            for f_val in [cta_funding_map.get(c, cta_funding_map.get(c.split(":", 1)[-1].upper()))]
            if f_val is not None and math.isfinite(as_float(f_val, float("nan")))
        }
        cta_state["funding_cost_fallback_apr_pct"] = round(float(cfg.cta_funding_cost_apr_pct), 4)
        cta_state["assets"] = cta_snap["assets"]
        cta_margin_used_live = live_cta_gross_lev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_state["collateral_yield_enabled"] = bool(cfg.enable_cta_collateral_yield)
        cta_state["idle_collateral_swept_share"] = (
            round(max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used_live)), 4)
            if cfg.enable_cta_collateral_yield
            else 0.0
        )
        if not is_initial and cta_alloc_prev > 0.0 and cta_collateral_yield_ret > 0.0:
            cta_state["cum_collateral_yield_usd"] = round(
                as_float(cta_state.get("cum_collateral_yield_usd"), 0.0) + cta_alloc_prev * cta_collateral_yield_ret,
                4,
            )

    # 5. Consolidated Risk Telemetry (weighted leverage, 30D avg/max, look-through venue breakdown)
    from hl_quant import hl_spot_perp_arb as spa

    prev_rt = state.get("risk_telemetry") if isinstance(state.get("risk_telemetry"), dict) else None
    if nav_guard_triggered and prev_rt:
        weighted_lev = round(as_float(prev_rt.get("gross_leverage")), 3)
        raw_prev_vb = prev_rt.get("venue_breakdown_usd")
        venue_breakdown = {
            str(k): round(as_float(v), 2)
            for k, v in (raw_prev_vb.items() if isinstance(raw_prev_vb, dict) else ())
            if as_float(v) > 0
        }
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_dir_pct = round(as_float(prev_rt.get("cta_directional_exposure_pct")), 3)
        net_dir_pct = round(as_float(prev_rt.get("net_directional_exposure_pct")), 3)
    else:
        weighted_lev = 0.0
        venue_breakdown = {}

        tier0_lending_venue = str(
            (sleeves.get("tier0_lending_reserve") or {}).get("venue")
            or "HyperEVM + Multi-Chain Lending (Morpho/Fluid)"
        )

        def _add_venue(label: str, amount_usd: float) -> None:
            if amount_usd <= 0:
                return
            if label in ("Free USDC Reserve", "Free USDC Buffer", "Idle USDC Buffer"):
                canon = "Cash / USDC"
            elif label == "HyperEVM Lending (Morpho/Felix)":
                canon = tier0_lending_venue
            else:
                canon = label
            venue_breakdown[canon] = round(venue_breakdown.get(canon, 0.0) + amount_usd, 2)

        for k, usd in alloc_usd.items():
            if usd <= 0:
                continue
            w = usd / max(gross_equity, 1.0)
            if k == "crisis_cta":
                lev_k = as_float(cta_state.get("gross_leverage"), live_cta_gross_lev)
                dep_frac = min(1.0, max(0.0, lev_k))
                _add_venue("HyperCore Perp (CTA)", usd * dep_frac)
                rem_frac_cta = max(0.0, 1.0 - dep_frac)
                cta_swept_sh = min(rem_frac_cta, max(0.0, as_float(cta_state.get("idle_collateral_swept_share"), 0.0)))
                _add_venue(tier0_lending_venue, usd * cta_swept_sh)
                _add_venue("Cash / USDC", usd * max(0.0, rem_frac_cta - cta_swept_sh))
            elif k == "hyperevm_yield_stack":
                lev_k = 1.0
                _add_venue("HyperEVM Yield Stack", usd)
            elif k in sleeves:
                s_info = sleeves[k] if isinstance(sleeves[k], dict) else {}
                lev_k = as_float(s_info.get("leverage"), 1.0)
                venue_k = str(s_info.get("venue", "HyperCore"))
                sub_venues = s_info.get("venue_breakdown_usd")
                s_eq = as_float(s_info.get("equity_usd"))
                if k in ("spot_perp_paper", "cex_dex_paper") and isinstance(sub_venues, dict) and sub_venues and s_eq > 0:
                    pos_items = [
                        (str(sv_lbl), max(0.0, as_float(sv_amt)))
                        for sv_lbl, sv_amt in sub_venues.items()
                        if as_float(sv_amt) > 0.0
                    ]
                    pos_sum = sum(amt for _, amt in pos_items)
                    scale = usd / max(s_eq, pos_sum)
                    used = 0.0
                    sub_has_lending = False
                    for sv_lbl, sv_amt in pos_items:
                        part = sv_amt * scale
                        used += part
                        if "lending" in sv_lbl.lower():
                            sub_has_lending = True
                        _add_venue(sv_lbl, part)
                    rem_sub = max(0.0, usd - used)
                    if rem_sub > 0.0:
                        if not sub_has_lending:
                            sw_sub = min(rem_sub, usd * max(0.0, min(1.0, as_float(s_info.get("swept_share"), 0.0))))
                            _add_venue(tier0_lending_venue, sw_sub)
                            _add_venue("Cash / USDC", max(0.0, rem_sub - sw_sub))
                        else:
                            _add_venue("Cash / USDC", rem_sub)
                else:
                    dep_frac = min(1.0, max(0.0, as_float(s_info.get("deployed_frac"), 1.0)))
                    _add_venue(venue_k, usd * dep_frac)
                    rem_frac = max(0.0, 1.0 - dep_frac)
                    if rem_frac > 0.0:
                        sw_sh = min(rem_frac, max(0.0, as_float(s_info.get("swept_share"), 0.0)))
                        _add_venue(tier0_lending_venue, usd * sw_sh)
                        _add_venue("Cash / USDC", usd * max(0.0, rem_frac - sw_sh))
            else:
                lev_k = 1.0
                _add_venue("HyperCore", usd)
            weighted_lev += w * lev_k

        weighted_lev = round(weighted_lev, 3)
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_net_for_dir = as_float(cta_state.get("net_exposure"), live_cta_net_exp)
        cta_dir_pct = round(actual_weights.get("crisis_cta", 0.0) * cta_net_for_dir * 100.0, 3)
        # Residual delta of the "neutral" sleeves (e.g. spot_perp spot-vs-perp drift) is directional too.
        sleeve_dir_pct = sum(
            actual_weights.get(k, 0.0) * as_float(sleeves[k].get("net_exposure_frac"))
            for k in sleeves
            if k not in ("crisis_cta", "tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        ) * 100.0
        net_dir_pct = round(cta_dir_pct + sleeve_dir_pct, 3)

    _ys_t0_info_lbl = sleeves.get("tier0_lending_reserve") or {}
    _ys_cap_lbl = _effective_yield_stack_cap(eff_cfg, _ys_t0_info_lbl)
    sleeve_summary = []
    for k in target_weights:
        cat_k = SLEEVE_CATEGORY.get(k, "Other")
        if k == "hyperevm_yield_stack" and _ys_cap_lbl > 0.0:
            cat_k = f"HyperEVM Yield Stack (<={int(round(_ys_cap_lbl * 100.0))}%)"
        sleeve_summary.append(
            {
                "name": k,
                "category": cat_k,
                "target_weight_pct": round(target_weights[k] * 100.0, 2),
                "actual_weight_pct": round(actual_weights.get(k, 0.0) * 100.0, 2),
                "drift_pct": round((actual_weights.get(k, 0.0) - target_weights[k]) * 100.0, 2),
                "allocation_usd": round(alloc_usd.get(k, 0.0), 2),
                "tick_pnl_usd": round(sleeve_tick_pnl.get(k, 0.0), 4),
            }
        )

    cum_tier0_yield = as_float(state.get("cum_tier0_lending_yield_usd"))
    cum_hlp_yield = as_float(state.get("cum_hlp_savings_yield_usd"))
    if (not is_initial) and (not nav_guard_triggered):
        cum_tier0_yield = round(cum_tier0_yield + max(0.0, as_float(sleeve_tick_pnl.get("tier0_lending_reserve"))), 4)
        cum_hlp_yield = round(cum_hlp_yield + max(0.0, as_float(sleeve_tick_pnl.get("hlp_savings_reserve"))), 4)
    tier0_first_ms = as_int(state.get("tier0_lending_first_ts_ms"), 0)
    if tier0_first_ms <= 0 and as_float(alloc_usd.get("tier0_lending_reserve")) > 0.0:
        tier0_first_ms = ts_ms

    sp_state_for_ll = read_json_safe(data_root / "hl_spot_perp_paper" / "state.json") or {}
    sp_eq_for_ll = max(as_float(sp_state_for_ll.get("equity_usd"), 100_000.0), 1.0)
    sp_alloc_scale = max(0.0, as_float(alloc_usd.get("spot_perp_paper"))) / sp_eq_for_ll
    sp_positions_ll = sp_state_for_ll.get("positions")
    boros_locked_usd = (
        sum(
            max(0.0, as_float(p.get("boros_margin_usd")))
            for p in (sp_positions_ll.values() if isinstance(sp_positions_ll, dict) else ())
            if isinstance(p, dict) and (p.get("rate_mode") == "boros_fixed" or p.get("boros_locked"))
        )
        * sp_alloc_scale
    )
    liquidity_ladder = compute_liquidity_ladder(
        alloc_usd,
        sleeves,
        boros_locked_usd=boros_locked_usd,
        cta_gross_leverage=as_float(cta_state.get("gross_leverage"), live_cta_gross_lev),
    )
    dd_brake_actions: dict[str, str] = {}
    if cfg.enable_sleeve_dd_brake:
        for s_name, s_info in sleeves.items():
            if s_name in ("tier0_lending_reserve", "hlp_savings_reserve"):
                continue
            dd_val = as_float(s_info.get("trailing_dd_pct"))
            if dd_val >= cfg.sleeve_dd_stop_pct:
                dd_brake_actions[s_name] = f"stop({dd_val:.2f}%>={cfg.sleeve_dd_stop_pct:.1f}%)"
            elif dd_val >= cfg.sleeve_dd_warn_pct:
                dd_brake_actions[s_name] = f"halve({dd_val:.2f}%>={cfg.sleeve_dd_warn_pct:.1f}%)"

    look_through_hlp_weight_pct = round(
        (actual_weights.get("hlp_savings_reserve", 0.0) + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share)
        * 100.0,
        2,
    )
    yield_stack_weight = round(actual_weights.get("hyperevm_yield_stack", 0.0), 4)
    _ys_t0_info = sleeves.get("tier0_lending_reserve") or {}
    _ys_ref_w = yield_stack_weight if yield_stack_weight > 0.0 else _effective_yield_stack_cap(eff_cfg, _ys_t0_info)
    _ys_blended_apr, _ys_proto_weights = _compute_yield_stack_blended_apr(eff_cfg, _ys_t0_info, _ys_ref_w)
    yield_stack_apr_pct = round(_ys_blended_apr, 2)
    cta_alloc_swept_usd = 0.0
    cta_alloc_cur = max(0.0, as_float(alloc_usd.get("crisis_cta")))
    if cta_alloc_cur > 0.0:
        cta_lev_cur = as_float(cta_state.get("gross_leverage"), live_cta_gross_lev)
        cta_rem_frac = max(0.0, 1.0 - min(1.0, max(0.0, cta_lev_cur)))
        cta_swept_sh_cur = min(cta_rem_frac, max(0.0, as_float(cta_state.get("idle_collateral_swept_share"), 0.0)))
        cta_alloc_swept_usd = cta_alloc_cur * cta_swept_sh_cur
    scaled_sleeve_swept_usd = (
        sum(
            max(0.0, as_float(alloc_usd.get(k))) * max(0.0, min(1.0, as_float(s.get("swept_share"), 0.0)))
            for k, s in sleeves.items()
            if isinstance(s, dict)
            and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        + cta_alloc_swept_usd
    )
    standalone_sleeves_swept_usd = sum(
        max(0.0, as_float(s.get("swept_treasury_usd"), 0.0))
        for s in sleeves.values()
        if isinstance(s, dict)
    )
    treasury_pool_summary = {
        "master_tier0_reserve_usd": round(as_float(alloc_usd.get("tier0_lending_reserve")), 2),
        "sleeve_swept_treasury_usd": round(scaled_sleeve_swept_usd, 2),
        "standalone_sleeves_swept_usd": round(standalone_sleeves_swept_usd, 2),
        "sleeve_in_centralized_treasury": sorted(
            k for k, s in sleeves.items() if bool(s.get("in_centralized_treasury"))
        ),
        "pullback_active_sleeves": sorted(
            k for k, s in sleeves.items() if bool(s.get("capital_pullback_on_signal"))
        ),
    }

    hist_rebal_sum = 0.0
    if rebal_path.is_file():
        try:
            _rdf = pd.read_parquet(rebal_path)
            if not _rdf.empty and "cost_usd" in _rdf.columns:
                hist_rebal_sum = float(_rdf["cost_usd"].fillna(0.0).abs().sum())
        except Exception:
            hist_rebal_sum = 0.0
    tick_overlay_rebal_cost = 0.0 if nav_guard_triggered else overlay_rebal_cost_usd
    eff_cum_pa_rebal_cost = round(
        as_float(state.get("cum_portable_alpha_rebal_cost_usd"), 0.0) + tick_overlay_rebal_cost,
        4,
    )
    hist_bootstrap_cost = as_float(state.get("bootstrap_cost_usd"), 0.0)
    if is_initial:
        hist_bootstrap_cost = round(physical_rebal_cost_usd, 4)
    elif hist_bootstrap_cost <= 0.0 and ticks_path.is_file():
        try:
            _tdf = pd.read_parquet(ticks_path)
            if not _tdf.empty:
                r0 = _tdf.iloc[0]
                r0_reb = abs(as_float(r0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in _tdf.columns else 0.0
                r0_ov = abs(as_float(r0.get("overlay_rebal_cost_usd"), 0.0)) if "overlay_rebal_cost_usd" in _tdf.columns else 0.0
                r0_phys = max(0.0, r0_reb - r0_ov)
                if r0_phys > 0.0 and not bool(r0.get("rebalanced", False)):
                    hist_bootstrap_cost = round(r0_phys, 4)
                elif "equity_usd" in _tdf.columns and not bool(r0.get("rebalanced", False)):
                    gap0 = start_cap - as_float(r0.get("equity_usd"), start_cap) - r0_ov
                    if 0.0 < gap0 <= start_cap * 0.002:
                        hist_bootstrap_cost = round(gap0, 4)
        except Exception as exc:
            # Intentional broad catch: best-effort historical bootstrap-cost detection (pandas/pyarrow errors).
            logger.warning("autopilot_bootstrap_cost_detect_failed path=%s: %s", ticks_path, safe_exc_summary(exc))
    tick_nav_rebal_cost = 0.0 if nav_guard_triggered else rebal_cost_usd
    nav_deducted_cum_rebal_cost = round(
        as_float(state.get("cum_rebalance_cost_usd"), 0.0) + tick_nav_rebal_cost,
        4,
    )
    hist_tail_sweep_cost = 0.0
    if ticks_path.is_file():
        try:
            _tdf_ts = pd.read_parquet(ticks_path)
            if len(_tdf_ts) >= 2 and "rebalance_cost_usd" in _tdf_ts.columns and "rebalanced" in _tdf_ts.columns:
                _sub_ts = _tdf_ts.iloc[1:]
                _reb_mask = _sub_ts["rebalanced"].fillna(False).astype(bool)
                _non_reb = _sub_ts[~_reb_mask]
                if not _non_reb.empty:
                    _nr_reb = pd.to_numeric(_non_reb["rebalance_cost_usd"], errors="coerce").fillna(0.0).abs()
                    _nr_ov = (
                        pd.to_numeric(_non_reb["overlay_rebal_cost_usd"], errors="coerce").fillna(0.0).abs()
                        if "overlay_rebal_cost_usd" in _non_reb.columns
                        else 0.0
                    )
                    hist_tail_sweep_cost = float(np.maximum(0.0, _nr_reb - _nr_ov).sum())
        except Exception:
            hist_tail_sweep_cost = 0.0
    cur_tail_sweep_cost = tick_nav_rebal_cost if (not is_initial and not should_rebalance) else 0.0
    reconstructed_cum_rebal_cost = round(
        hist_bootstrap_cost + hist_rebal_sum + eff_cum_pa_rebal_cost + hist_tail_sweep_cost + cur_tail_sweep_cost,
        4,
    )
    rebal_cost_reconciliation_adj_usd = round(
        reconstructed_cum_rebal_cost - nav_deducted_cum_rebal_cost,
        4,
    )
    eff_cum_rebal_cost = nav_deducted_cum_rebal_cost

    eff_last_rebal_ms = max(as_int(state.get("last_rebalance_ms"), 0), as_int(state.get("last_rebalance_ts_ms"), 0))
    post_locked_tranches = [
        t for t in hlp_tranches if hlp_lockup_ms > 0 and (ts_ms - t["ts_ms"]) < hlp_lockup_ms and t["amount_usd"] > 1e-4
    ]
    post_hlp_lockup_active = bool(post_locked_tranches and actual_weights.get("hlp_savings_reserve", 0.0) > 1e-6)
    if post_hlp_lockup_active:
        post_newest_ts = max(t["ts_ms"] for t in post_locked_tranches)
        if ts_ms < post_newest_ts:
            post_hlp_lockup_remaining_h = round(max(0.0, cfg.hlp_lockup_hours), 2)
        else:
            post_hlp_lockup_remaining_h = round(
                max(0.0, (hlp_lockup_ms - (ts_ms - post_newest_ts)) / 3_600_000.0), 2
            )
    else:
        post_hlp_lockup_remaining_h = 0.0
    active_flow_netting = actual_flow_netting if (should_rebalance and not is_initial) else flow_netting

    tick_mgmt_fee_passive_usd = (
        round(mgmt_fee_usd * passive_reserve_share, 4)
        if (cfg.charge_mgmt_fee_on_passive_reserves and mgmt_fee_usd > 0.0)
        else 0.0
    )
    weight_constraints_active: list[dict[str, Any]] = []
    all_wc_keys = sorted(set(target_weights) | set(actual_weights))
    deficits = [
        (k_d, as_float(target_weights.get(k_d)) - as_float(actual_weights.get(k_d)))
        for k_d in all_wc_keys
        if as_float(target_weights.get(k_d)) - as_float(actual_weights.get(k_d)) > 0.002
    ]
    deficits.sort(key=lambda kv: -kv[1])
    top_blocked_dest = deficits[0][0] if deficits else None
    for k_wc in all_wc_keys:
        tw_wc = round(as_float(target_weights.get(k_wc)), 4)
        aw_wc = round(as_float(actual_weights.get(k_wc)), 4)
        if abs(aw_wc - tw_wc) <= 0.002:
            continue
        if aw_wc > tw_wc:
            step_limit_reason = (
                _rebalance_step_limit_reason(
                    k_wc,
                    pre_rebal_weight=as_float(pre_rebal_actual_weights.get(k_wc)),
                    target_weight=tw_wc,
                    max_single_step_unwind_frac=cfg.max_single_step_unwind_frac,
                    max_rebalance_step_weight=cfg.max_rebalance_step_weight,
                )
                if should_rebalance and not is_initial
                else None
            )
            if k_wc == "hlp_savings_reserve" and post_hlp_lockup_active:
                c_reason = "hlp_96h_lockup_active"
            elif step_limit_reason:
                c_reason = step_limit_reason
            elif rebalance_skip_reason:
                c_reason = rebalance_skip_reason
            elif cb_halted:
                c_reason = "circuit_breaker_halted"
            else:
                c_reason = "deadband_or_step_constraint"
            weight_constraints_active.append(
                {
                    "sleeve": k_wc,
                    "target_weight": tw_wc,
                    "actual_weight": aw_wc,
                    "clamp_reason": c_reason,
                    "blocked_destination_sleeve": top_blocked_dest if top_blocked_dest != k_wc else None,
                }
            )

    state.update(
        {
            "gross_equity_usd": gross_equity,
            "equity_usd": gross_equity,  # Standard key for downstream analytics readers
            "net_equity_usd": net_equity,
            "gross_share_price": gross_share,
            "net_share_price": net_share,
            "hwm_net_share_price": hwm_share,
            "hwm_hurdle_share_price": round(hwm_hurdle_share, 8),
            "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
            "pre_perf_net_equity_usd": round(pre_perf_net, 4),
            "accrued_perf_fee_usd": accrued_perf_fee_usd,
            "perf_fee_period": eff_period_key,
            "perf_fee_crystallization": cfg.perf_fee_crystallization,
            "gross_return_pct": gross_ret_pct,
            "net_return_pct": net_ret_pct,
            "cum_mgmt_fee_usd": round(as_float(state.get("cum_mgmt_fee_usd"), 0.0) + mgmt_fee_usd, 4),
            "cum_mgmt_fee_on_passive_reserves_usd": round(
                as_float(state.get("cum_mgmt_fee_on_passive_reserves_usd"), 0.0) + tick_mgmt_fee_passive_usd, 4
            ),
            "cum_perf_fee_usd": round(as_float(state.get("cum_perf_fee_usd"), 0.0) + perf_fee_usd, 4),
            "weight_constraints_active": weight_constraints_active,
            "cum_rebalance_cost_usd": eff_cum_rebal_cost,
            "reconstructed_cum_rebalance_cost_usd": reconstructed_cum_rebal_cost,
            "rebalance_cost_reconciliation_adj_usd": rebal_cost_reconciliation_adj_usd,
            "bootstrap_cost_usd": round(hist_bootstrap_cost, 4),
            "cum_tier0_lending_yield_usd": cum_tier0_yield,
            "cum_hlp_savings_yield_usd": cum_hlp_yield,
            "cum_yield_collateral_usd": round(
                as_float(state.get("cum_yield_collateral_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_yield_collateral_usd),
                4,
            ),
            "cum_margin_netting_recycle_usd": round(
                as_float(state.get("cum_margin_netting_recycle_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_margin_netting_recycle_usd),
                4,
            ),
            "cum_portable_alpha_net_pnl_usd": round(
                as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_portable_alpha_net_pnl_usd),
                4,
            ),
            "cum_portable_alpha_opp_cost_usd": round(
                as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0)
                + (0.0 if nav_guard_triggered else tick_portable_alpha_opp_cost_usd),
                4,
            ),
            "cum_portable_alpha_rebal_cost_usd": eff_cum_pa_rebal_cost,
            "cum_fee_accrual_rounding_usd": cum_fee_accrual_rounding,
            "unattributed_pnl_breakdown_usd": {
                "fee_accrual_rounding_usd": round(cum_fee_accrual_rounding, 2),
            },
            "tier0_lending_first_ts_ms": tier0_first_ms,
            "last_tick_ms": ts_ms,
            "last_rebalance_ms": eff_last_rebal_ms,
            "last_rebalance_ts_ms": eff_last_rebal_ms,
            "hlp_last_deposit_ts_ms": hlp_last_deposit_ts_ms,
            "hlp_tranches": hlp_tranches,
            "cta_marks_ts_ms": (as_int(state.get("cta_marks_ts_ms"), 0) or prev_ms) if nav_guard_triggered else ts_ms,
            "observed_at_utc": obs_utc,
            "target_weights": target_weights,
            "actual_weights": actual_weights,
            "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
            "yield_stack_weight": yield_stack_weight,
            "yield_stack_apr_pct": yield_stack_apr_pct,
            "yield_stack_protocol_weights": _ys_proto_weights,
            "treasury_pool": treasury_pool_summary,
            "sleeve_allocations_usd": alloc_usd,
            "last_sleeve_equities": last_eq_map,
            "last_sleeve_sources": last_sleeve_sources,
            "last_sleeve_deployed_fracs": last_sleeve_deployed_fracs,
            "last_sleeve_idle_yield_usd": last_sleeve_idle_yield_usd,
            "sleeve_cum_pnl_usd": {
                k: round(as_float((state.get("sleeve_cum_pnl_usd") or {}).get(k)) + as_float(sleeve_tick_pnl.get(k)), 4)
                for k in (set(state.get("sleeve_cum_pnl_usd") or {}) | set(sleeve_tick_pnl) | set(alloc_usd))
            },
            "sleeve_pnl_backfill_v1": True,
            "sleeve_pnl_backfill_v2": True,
            "sleeve_pnl_backfill_v3": True,
            "rebalance_reasons": dict(state.get("rebalance_reasons") or {}),
            "rebalance_skip_counts": dict(state.get("rebalance_skip_counts") or {}),
            "cum_turnover_usd": round(as_float(state.get("cum_turnover_usd")), 2),
            "sleeves": sleeve_summary,
            "cta_state": cta_state,
            "risk_telemetry": {
                "gross_leverage": weighted_lev,
                "leverage_30d_avg": lev_30d_avg,
                "leverage_30d_max": lev_30d_max,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "cta_net_ret_pct": round(cta_net_ret * 100.0, 4) if (not nav_guard_triggered and math.isfinite(cta_net_ret)) else 0.0,
                "directional_sleeve_pct": round(actual_weights.get("crisis_cta", 0.0) * 100.0, 2),
                "tier0_reserve_pct": round(actual_weights.get("tier0_lending_reserve", 0.0) * 100.0, 2),
                "hlp_reserve_pct": round(actual_weights.get("hlp_savings_reserve", 0.0) * 100.0, 2),
                "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
                "yield_stack_weight": yield_stack_weight,
                "yield_stack_apr_pct": yield_stack_apr_pct,
                "reserve_sleeve_pct": round(
                    (
                        actual_weights.get("tier0_lending_reserve", 0.0)
                        + actual_weights.get("hlp_savings_reserve", 0.0)
                        + actual_weights.get("hyperevm_yield_stack", 0.0)
                    )
                    * 100.0,
                    2,
                ),
                "tier0_lending_apr_pct": round(
                    as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), cfg.default_tier0_lending_apr_pct),
                    2,
                ),
                "hlp_reserve_apr_pct": round(
                    as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct),
                    2,
                ),
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "l1_weight_drift_pct": post_l1_drift_pct,
                "pre_rebalance_l1_drift_pct": pre_rebalance_l1_drift_pct,
                "rebalanced_this_tick": bool(should_rebalance and not is_initial),
                "rebalance_reason": rebal_reason,
                "rebalance_skip_reason": rebalance_skip_reason,
                "emergency_breach_triggers": emergency_breach_triggers,
                "hours_since_last_rebalance": hours_since_last_rebal,
                "min_rebalance_interval_hours": cfg.min_rebalance_interval_hours,
                "est_rebalance_cost_usd": round(est_rebal_cost_usd, 4),
                "est_rebalance_cost_before_netting_usd": round(est_naive_cost_usd, 4),
                "delta_expected_daily_net_carry_usd": round(delta_expected_daily_net_carry_usd, 4),
                "point_delta_expected_daily_net_carry_usd": round(
                    as_float(payback_uncertainty_diag.get("point_delta_daily_usd"), delta_expected_daily_net_carry_usd), 4
                ),
                "uncertainty_adjusted_payback_active": bool(cfg.enable_uncertainty_adjusted_payback),
                "expected_7d_yield_uplift_usd": expected_7d_yield_uplift_usd,
                "rebalance_payback_days_est": rebalance_payback_days_est,
                "rebalance_payback_ok": bool(rebal_payback_ok),
                "policy_floor_cold_start_payback_override": bool(policy_floor_cold_start_payback_override),
                "hlp_lockup_active": post_hlp_lockup_active,
                "hlp_lockup_remaining_hours": post_hlp_lockup_remaining_h,
                "hlp_lockup_blocked_weight_pct": round(hlp_lockup_blocked_w * 100.0, 2),
                "dust_unwound_sleeves": dust_unwound_sleeves,
                "tail_sweep_usd": tail_sweep_usd,
                "mgmt_fee_base_mult": round(mgmt_fee_base_mult, 4),
                "hwm_hurdle_share_price": round(hwm_hurdle_share, 8),
                "perf_fee_hurdle_tier0": bool(cfg.perf_fee_hurdle_tier0),
                "venue_breakdown_usd": venue_breakdown,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
                "circuit_breaker_halted": cb_halted,
                "circuit_breaker_reason": cb_halt_reason,
                "liquidity_ladder": liquidity_ladder,
                "dd_brake_actions": dd_brake_actions,
                "bleeding_scaleup_blocks": bleeding_scaleup_blocks,
                "dynamic_idle_floor_release": dynamic_idle_floor_telemetry,
                "cusum_decay_brake": cusum_decay_telemetry,
                "smart_autopilot": smart_autopilot_regime_summary,
            },
        }
    )

    # Persist post-tick Portable Alpha Overlay (computed & cost-deducted above before NAV/fees)
    cta_idle_post_for_pa = max(
        as_float(cta_state.get("idle_collateral_swept_share"), 0.0),
        1.0 - min(1.0, live_cta_gross_lev * max(0.05, cfg.cta_margin_requirement_ratio)),
    )
    hwm_gross_share_pa = max(as_float(state.get("hwm_gross_share_price"), 1.0), gross_share)
    state["hwm_gross_share_price"] = round(hwm_gross_share_pa, 6)
    state["portable_alpha_overlay_usd"] = pa_post_overlay_usd
    if pa_post_overlay_usd and not nav_guard_triggered:
        ov_extra_lev = sum(
            (ov_u / max(gross_equity, 1.0)) * as_float((sleeves.get(ov_k) or {}).get("leverage"), 1.5)
            for ov_k, ov_u in pa_post_overlay_usd.items()
        )
        weighted_lev = round(weighted_lev + ov_extra_lev, 3)
        state["risk_telemetry"]["gross_leverage"] = weighted_lev

    try:
        netting_report = build_autopilot_netting_snapshot(
            data_root,
            state,
            state_dir=out_dir,
            now_ms=ts_ms,
            est_fee_bps=cfg.rebalance_cost_bps,
            rebalance_flow_netting=active_flow_netting,
            tier0_apr_pct=tier0_apr_cta,
            overlay_alloc_usd=pa_post_overlay_usd or None,
        )
    except AttributeError:
        # Defense-in-depth when a sleeve state.json on disk has malformed non-dict positions
        netting_report = {}
    post_freed_margin = (
        max(0.0, as_float(netting_report.get("standing_freed_margin_usd"), 0.0))
        if cfg.enable_standing_margin_netting_recycle
        else 0.0
    )
    effective_post_alloc_usd = {
        k: max(0.0, as_float(alloc_usd.get(k))) + pa_post_overlay_usd.get(k, 0.0)
        for k in (set(alloc_usd) | set(pa_post_overlay_usd))
    }
    cap_eff_post = compute_yield_collateral_layer(
        effective_post_alloc_usd,
        sleeves,
        portfolio_nav_usd=gross_equity,
        cta_idle_collateral_share=cta_idle_post_for_pa,
        cta_gross_leverage=live_cta_gross_lev,
        freed_hc_margin_usd=post_freed_margin,
        cfg=yield_collat_cfg,
    )
    if cfg.enable_portable_alpha_overlay:
        # Refresh partition check with live post_freed_margin while keeping overlay weights fixed
        pa_telemetry["recycled_hc_margin_usd"] = round(cap_eff_post.recycled_hc_margin_usd, 2)
        pa_telemetry["net_margin_util_pct"] = round(cap_eff_post.margin_utilization_pct, 2)
        pa_telemetry["net_stressed_mmr_x"] = round(cap_eff_post.stressed_mmr_coverage_x, 2)
    pa_telemetry["tick_overlay_net_pnl_usd"] = round(0.0 if nav_guard_triggered else tick_portable_alpha_net_pnl_usd, 4)
    pa_telemetry["tick_overlay_opp_cost_usd"] = round(0.0 if nav_guard_triggered else tick_portable_alpha_opp_cost_usd, 4)
    pa_telemetry["tick_overlay_rebal_cost_usd"] = round(0.0 if nav_guard_triggered else overlay_rebal_cost_usd, 4)
    pa_telemetry["tick_overlay_turnover_usd"] = round(0.0 if nav_guard_triggered else overlay_turnover_usd, 2)
    pa_telemetry["tick_overlay_exec_notional_usd"] = round(0.0 if nav_guard_triggered else overlay_exec_notional_usd, 2)
    pa_telemetry["cum_overlay_net_pnl_usd"] = round(as_float(state.get("cum_portable_alpha_net_pnl_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_opp_cost_usd"] = round(as_float(state.get("cum_portable_alpha_opp_cost_usd"), 0.0), 4)
    pa_telemetry["cum_overlay_rebal_cost_usd"] = round(as_float(state.get("cum_portable_alpha_rebal_cost_usd"), 0.0), 4)
    # Persist live valuation checkpoints only for the guarded fund and forward trials.
    if not nav_guard_triggered and xs_marks is not None:
        state["xs_valuation_marks"] = xs_marks
        # The earlier ledger blended fees and signed funding. Freeze that
        # balance before the first accepted tick, outside the turnover stress.
        if "cum_turnover_cost_usd" not in cta_state:
            cta_state["legacy_net_cost_usd"] = prior_cta_net_cost
        turnover_fee = cta_entry_cost if is_initial else cta_alloc_prev * cta_turnover_cost_ret
        cta_state["cum_turnover_cost_usd"] = round(as_float(cta_state.get("cum_turnover_cost_usd")) + turnover_fee, 6)
    if risk_policy:
        if budget:
            budget_state = loss_budget(budget_state, now_ms=ts_ms, prev_net=prev_net, marked_net=net_equity)
            final_weights = {key: usd / max(net_equity, 1.0) for key, usd in alloc_usd.items()}
            net_coins = coin_weights(final_weights, budget.exposures)
            budget_state["max_coin_pct"] = round(100 * max(map(abs, net_coins.values()), default=0.0), 6)
            budget_state["forced_reduction"] = budget_breach
            budget_state["coin_limit_pct"] = 100 * risk_policy.coin_cap
            budget_state["xs_limit_pct"] = 100 * risk_policy.xs_cap
        state["risk_telemetry"]["loss_budget"] = budget_state
    state["risk_telemetry"]["portable_alpha"] = pa_telemetry
    state["risk_telemetry"]["promoted_alpha_pool_graduation"] = {
        **pap_grad_tick,
        "autopilot_actual_weight_pct": round(actual_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
        "autopilot_target_weight_pct": round(target_weights.get("promoted_alpha_pool_paper", 0.0) * 100.0, 2),
    }
    state["risk_telemetry"]["capital_efficiency"] = {
        **cap_eff_post.to_dict(),
        "yield_bearing_margin_enabled": bool(cfg.enable_yield_bearing_margin_collateral),
        "standing_margin_netting_recycle_enabled": bool(cfg.enable_standing_margin_netting_recycle),
        "tick_yield_collateral_usd": round(0.0 if nav_guard_triggered else tick_yield_collateral_usd, 4),
        "tick_margin_netting_recycle_usd": round(0.0 if nav_guard_triggered else tick_margin_netting_recycle_usd, 4),
    }
    state["risk_telemetry"]["netting_efficiency_pct"] = netting_report.get("netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["netted_notional_usd"] = netting_report.get("netted_notional_usd", 0.0)
    state["risk_telemetry"]["matched_internal_volume_usd"] = netting_report.get("matched_internal_volume_usd", 0.0)
    state["risk_telemetry"]["net_delta_vector"] = netting_report.get("net_delta_vector", {})
    state["risk_telemetry"]["netting_fee_savings_usd"] = netting_report.get("estimated_fee_savings_usd", 0.0)
    state["risk_telemetry"]["pretrade_netting_efficiency_pct"] = netting_report.get("pretrade_netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["pretrade_estimated_fee_savings_usd"] = netting_report.get("pretrade_estimated_fee_savings_usd", 0.0)
    state["risk_telemetry"]["standing_freed_margin_usd"] = netting_report.get("standing_freed_margin_usd", 0.0)
    state["risk_telemetry"]["standing_margin_recycle_apr_pct"] = netting_report.get("standing_margin_recycle_apr_pct", 0.0)
    state["risk_telemetry"]["rebalance_flow_netting_efficiency_pct"] = round(
        as_float(active_flow_netting.get("netting_efficiency_pct")), 2
    )
    state["risk_telemetry"]["rebalance_flow_netted_notional_usd"] = round(
        as_float(active_flow_netting.get("netted_notional_usd")), 2
    )
    state["risk_telemetry"]["rebalance_flow_matched_internal_volume_usd"] = round(
        as_float(
            active_flow_netting.get("matched_internal_volume_usd"),
            as_float(active_flow_netting.get("matched_one_way_notional_usd")),
        ),
        2,
    )
    state["risk_telemetry"]["rebalance_flow_netting_fee_savings_usd"] = round(rebal_flow_netting_savings_usd, 4)

    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    state["build_sha"] = current_build_sha()
    state["config_hash"] = compute_config_hash(epoch_config)
    # Retain last_target_weights baseline across deferred ticks until a rebalance executes;
    # only initialize once for legacy states that lack the baseline.
    if not isinstance(state.get("last_target_weights"), dict):
        state["last_target_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}
    if not isinstance(state.get("last_post_rebal_weights"), dict):
        state["last_post_rebal_weights"] = {k: round(float(v), 6) for k, v in actual_weights.items()}

    # Both the journal and the checkpoint remain private until the fund commit.
    _append_parquet(
        ticks_path,
        [
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": gross_equity,
                "net_equity_usd": net_equity,
                "gross_share_price": gross_share,
                "net_share_price": net_share,
                "gross_return_pct": gross_ret_pct,
                "net_return_pct": net_ret_pct,
                "gross_leverage": weighted_lev,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "cta_net_ret_pct": round(cta_net_ret * 100.0, 4) if (not nav_guard_triggered and math.isfinite(cta_net_ret)) else 0.0,
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "rebalanced": bool(should_rebalance and not is_initial),
                "rebalance_cost_usd": rebal_cost_usd,
                "overlay_rebal_cost_usd": round(tick_overlay_rebal_cost, 4),
                "tier0_lending_apr_pct": round(tier0_apr_cta, 4),
                "nav_guard_triggered": nav_guard_triggered,
                "build_sha": state["build_sha"],
                "config_hash": state["config_hash"],
            }
        ],
    )
    write_json_atomic(state_path, state)
    return {"state": state}
