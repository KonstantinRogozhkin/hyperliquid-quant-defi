"""``compute_strategy_readiness_and_capacity``: readiness scores and capacity estimates.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.num import as_float as _f
from hl_quant.portfolio.capacity_shortfall import venue_capped_total
from hl_quant.domain.strategy_registry import (
    analytics_artifact_dirs,
    engine_of,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.analytics._shared import (
    EXPERIMENTAL_ANALYTICS_IDS,
    MIN_SHARPE_DAYS,
    _read_json,
)


def _clamp_0_100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def _linear_score(val: float, low: float, high: float, *, invert: bool = False) -> float:
    if high == low:
        return 50.0
    frac = (val - low) / (high - low)
    frac = max(0.0, min(1.0, frac))
    if invert:
        frac = 1.0 - frac
    return round(frac * 100.0, 1)


def _estimate_strategy_capacity(
    data_root: Path,
    strategy_id: str,
    allocated_usd: float,
    *,
    deployed_notional_usd: float | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
    child_caps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Estimate realistic L2-executable capacity ($) without exceeding <=5-6 bps slippage."""
    cap_usd: float | None = None
    note = ""
    if strategy_id == "spot_perp":
        snap = _read_json(data_root / "hl_spot_perp_paper" / "snapshot.json") or _read_json(
            data_root / "hl_spot_perp_arb" / "snapshot.json"
        )
        opps = (snap or {}).get("opportunities") if isinstance(snap, dict) else None
        if isinstance(opps, list) and opps:
            total = 0.0
            for o in opps:
                if not isinstance(o, dict) or not o.get("eligible"):
                    continue
                min_vol = min(_f(o.get("spot_day_vol_usd")), _f(o.get("perp_day_vol_usd")))
                slip = _f(o.get("entry_l2_slip_bps"), 5.0)
                slip_scale = 1.0 if slip <= 5.0 else max(0.25, 5.0 / max(slip, 1.0))
                total += min(250_000.0, max(10_000.0, 0.02 * min_vol * slip_scale))
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "2% min(spot,perp) vol & <=5 bps L2 slip"
        if cap_usd is None:
            cap_usd = 250_000.0
            note = "Default HyperCore Spot+Perp cap"
    elif strategy_id == "cross_dex":
        df = _read_parquet_cached(data_root / "hl_cross_dex_v2" / "opportunities.parquet", parquet_cache)
        if df is not None and not df.empty:
            total = 0.0
            pairs = 0
            for _, r in df.iterrows():
                slip10 = _f(r.get("l2_slip_10k_bps"), 99.0)
                if slip10 > 5.0:
                    continue
                pairs += 1
                slip50 = _f(r.get("l2_slip_50k_bps"), 99.0)
                total += 50_000.0 if (bool(r.get("depth_50k_ok")) and slip50 <= 5.0) else 10_000.0
                if pairs >= 10:
                    break
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "HL x Lighter/Extended L2 <=5 bps"
        if cap_usd is None:
            cap_usd = 150_000.0
            note = "Default Cross-DEX L2 cap"
    elif strategy_id == "cex_dex_paper":
        snap = _read_json(data_root / "hl_cex_dex_paper" / "snapshot.json")
        cands = (snap or {}).get("candidates") if isinstance(snap, dict) else None
        if isinstance(cands, list) and cands:
            by_venue: dict[str, float] = {}
            seen_coins: set[str] = set()
            pairs = 0
            for c in cands:
                if not isinstance(c, dict) or _f(c.get("spread_apr_pct")) <= 0.0:
                    continue
                coin = str(c.get("coin") or "")
                venue = str(c.get("cex_venue") or "").lower()
                if not coin or not venue or coin in seen_coins:
                    continue
                min_vol = min(_f(c.get("hl_vol_usd")), _f(c.get("cex_vol_usd")))
                if min_vol <= 0.0:
                    continue
                pair_cap = min(250_000.0, max(25_000.0, 0.015 * min_vol))
                by_venue[venue] = by_venue.get(venue, 0.0) + pair_cap
                seen_coins.add(coin)
                pairs += 1
                if pairs >= 8:
                    break
            if by_venue:
                cap_usd = round(max(25_000.0, venue_capped_total(list(by_venue.values()))), 2)
                note = (
                    f"HL x {len(by_venue)} CEX L2 (<=25%/CEX)"
                    if len(by_venue) >= 4
                    # Three venues at 25% each cannot hold the whole book, so the figure above is the depth alone.
                    else f"HL x {len(by_venue)} CEX: L2 depth only, <=25%/CEX needs 4+ venues"
                )
        if cap_usd is None:
            cap_usd = 250_000.0
            note = "Default CEX x DEX multi-venue cap"
    elif strategy_id == "stat_arb_paper":
        cap_usd = 150_000.0
        note = "HyperCore Pairs Stat-Arb L2 cap"
    elif strategy_id == "hip3_paper":
        snap = _read_json(data_root / "hl_hip3_arb" / "snapshot.json")
        opps = ((snap or {}).get("cross_builder_opps") or (snap or {}).get("opportunities")) if isinstance(snap, dict) else None
        if isinstance(opps, list) and opps:
            total = 0.0
            pairs = 0
            for o in opps:
                if not isinstance(o, dict) or o.get("oracle_risk_warning"):
                    continue
                slip5 = _f(o.get("l2_slip_5k_bps"), 99.0)
                if slip5 <= 6.0:
                    pairs += 1
                    total += 25_000.0
                if pairs >= 8:
                    break
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "Clean HIP-3 pairs (<=6 bps L2 slip)"
        if cap_usd is None:
            cap_usd = 100_000.0
            note = "Default HIP-3 split-margin cap"
    elif strategy_id == "metamodel":
        cap_usd = 100_000.0
        note = "Observation-only shadow cap"
    elif strategy_id == "testnet_alo_live":
        cap_usd = 50_000.0
        note = "Testnet ALO thin-book cap"
    elif strategy_id == "autopilot":
        # Sum of child sleeve capacities + $2M reserve capacity (morpho/HLP)
        child_sum = sum(v for v in (child_caps or {}).values() if v > 0.0)
        cap_usd = round(child_sum + 2_000_000.0, 2) if child_sum > 0.0 else 1_000_000.0
        note = "Child sleeves L2 + Tier-0/HLP reserve"
    else:
        cap_usd = 100_000.0
        note = "Standard sleeve cap"

    util_pct = round(min(999.9, max(0.0, allocated_usd / cap_usd * 100.0)), 1) if cap_usd > 0 else 0.0
    dep_usd = round(max(0.0, float(deployed_notional_usd or 0.0)), 2)
    dep_util_pct = round(min(999.9, max(0.0, dep_usd / cap_usd * 100.0)), 1) if cap_usd > 0 else 0.0
    return {
        "capacity_cap_usd": cap_usd,
        "allocated_usd": round(max(0.0, allocated_usd), 2),
        "utilization_pct": util_pct,
        "deployed_notional_usd": dep_usd,
        "deployed_utilization_pct": dep_util_pct,
        "bottleneck_note": note,
    }


def compute_strategy_readiness_and_capacity(
    data_root: Path,
    row: dict[str, Any],
    *,
    btc_exposure: dict[str, Any] | None = None,
    nav_guard_triggers: int = 0,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
    child_caps: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Neutral-style 6-axis Readiness Score (0-100%) and L2 Capacity Cap ($)."""
    sid = str(row.get("id") or "")
    days = int(_f(row.get("days_tracked")))
    sh = row["sharpe_net"] if row.get("sharpe_net") is not None else row.get("sharpe_gross")
    dd = row["max_dd_net_pct"] if row.get("max_dd_net_pct") is not None else row.get("max_dd_gross_pct")
    net_share_raw = row.get("share_price_net")
    net_share = float(net_share_raw) if (net_share_raw is not None and math.isfinite(_f(net_share_raw, float("nan")))) else None
    net_ret_all = ((row.get("net_returns") or {}).get("all_time") if isinstance(row.get("net_returns"), dict) else None)
    underwater_since_inception = (
        (net_share is not None and net_share < 1.0 - 1e-6)
        or (net_ret_all is not None and _f(net_ret_all) < -1e-6)
    )

    # Registry-derived: allocator + carry / fixed-rate / pairs / event / xsec sleeves + metamodel
    # (the listing sleeve keeps its own readiness path without a state.json read).
    state_map = {
        aid: data_root / folder / "state.json"
        for aid, folder in analytics_artifact_dirs(
            "allocator", "carry", "fixed_rate", "pairs", "event", "xsec", "metamodel"
        ).items()
    }
    st = _read_json(state_map[sid]) if sid in state_map else None
    if underwater_since_inception and sid in state_map and isinstance(st, dict):
        try:
            raw_ep_eq = _f(st.get("epoch_start_equity_usd"), 0.0)
            ep_start_eq: float | None = raw_ep_eq if raw_ep_eq > 0.0 else None
            if ep_start_eq is None:
                epoch_cfg_doc = _read_json(state_map[sid].parent / "config_epoch.json")
                ep_ts = int(
                    _f(
                        (epoch_cfg_doc or {}).get("epoch_started_ms"),
                        _f(st.get("config_epoch_started_ms"), 0.0),
                    )
                )
                if ep_ts > 0:
                    t_df = _read_parquet_cached(state_map[sid].parent / "ticks.parquet", parquet_cache)
                    if t_df is not None and not t_df.empty:
                        ts_col_ep = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in t_df.columns), None)
                        eq_col_ep = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in t_df.columns), None)
                        if ts_col_ep is not None and eq_col_ep is not None:
                            sub_ep = t_df[pd.to_numeric(t_df[ts_col_ep], errors="coerce") >= ep_ts]
                            if len(sub_ep) >= 4:
                                s_vals = pd.to_numeric(sub_ep[eq_col_ep], errors="coerce").dropna()
                                if not s_vals.empty and float(s_vals.iloc[0]) > 0.0:
                                    ep_start_eq = float(s_vals.iloc[0])
            cur_eq_ep = _f(st.get("equity_usd"), _f(st.get("net_equity_usd"), 0.0))
            if ep_start_eq is not None and ep_start_eq > 0.0 and cur_eq_ep >= ep_start_eq * 0.9999:
                underwater_since_inception = False
        except Exception:
            pass

    # A listing book that never traded only collects the reserve rate: that is no evidence of a strategy.
    listing = (_read_json(data_root / analytics_artifact_dirs("listing")[sid] / "state.json") or {}) if engine_of(sid) == "listing" else None
    no_trades = (
        listing is not None
        and _f(listing.get("closed_trades_count")) <= 0.0
        and not listing.get("positions")
        and _f(listing.get("gross_notional_usd")) <= 0.0
    )

    # 1. Risk-Adjusted Return (25%) — never award free points when Sharpe is unavailable (<14d)
    sharpe_is_fallback = sh is None
    sharpe_score = _linear_score(float(sh), 0.0, 2.0) if sh is not None else 0.0
    # Name the gate that actually withheld Sharpe: performance._ratios needs MIN_SHARPE_DAYS calendar
    # days *and* MIN_SHARPE_DAYS elapsed days, so on the 14th calendar day (~13 elapsed) the calendar-day
    # text alone would read "days_tracked(14) < min_required(14)".
    sharpe_fallback_reason: str | None = None
    if sharpe_is_fallback:
        elapsed_days = _f(row.get("elapsed_days"), float("nan"))
        if days < MIN_SHARPE_DAYS:
            sharpe_fallback_reason = f"days_tracked({days}) < min_required({MIN_SHARPE_DAYS})"
        elif math.isfinite(elapsed_days) and elapsed_days < float(MIN_SHARPE_DAYS):
            sharpe_fallback_reason = f"elapsed_days({round(elapsed_days, 2):g}) < min_required({MIN_SHARPE_DAYS})"
        else:
            sharpe_fallback_reason = "sharpe_unavailable"
    if underwater_since_inception and days < 90:
        sharpe_score = min(sharpe_score, 25.0)

    # 2. Drawdown Discipline (20%)
    dd_val = float(dd) if dd is not None else 0.0
    drawdown_score = _linear_score(dd_val, 2.0, 15.0, invert=True)

    # 3. Market Neutrality (15%) — use OLS beta when >=14d available, else |net_delta_pct|, else 50.0
    neutrality_score = 50.0
    neutrality_is_fallback = False
    neutrality_fallback_reason: str | None = None
    live_ex_ante_beta: float | None = None
    live_net_delta_pct: float | None = None
    if isinstance(btc_exposure, dict) and btc_exposure.get("beta") is not None:
        live_ex_ante_beta = round(_f(btc_exposure.get("beta")), 4)
        abs_beta = abs(live_ex_ante_beta)
        r2_pct = _f(btc_exposure.get("r2_pct"))
        beta_limit = 0.25 if sid == "autopilot" else 0.10
        beta_pts = _linear_score(abs_beta, beta_limit, beta_limit * 4.0, invert=True)
        r2_pts = _linear_score(r2_pct, 10.0, 50.0, invert=True)
        neutrality_score = round(0.6 * beta_pts + 0.4 * r2_pts, 1)
    else:
        neutrality_is_fallback = True
        neutrality_fallback_reason = f"daily_bars_count({days}) < min_required(14)"
        raw_nd = row.get("net_delta_pct", row.get("net_exposure_pct"))
        rt_nd = (st["risk_telemetry"] if isinstance(st, dict) and isinstance(st.get("risk_telemetry"), dict) else {})
        if raw_nd is None and isinstance(st, dict):
            raw_nd = st.get("net_delta_pct", rt_nd.get("net_delta_pct", rt_nd.get("net_directional_exposure_pct")))
        if raw_nd is None and sid == "stat_arb_paper" and isinstance(st, dict):
            sa_positions = dict_or_empty(st.get("positions"))
            eq_usd = max(_f(st.get("equity_usd")), 1.0)
            net_ntl = sum(
                _f(p.get("sign_a"), 1.0) * (_f(p.get("notional_a_usd")) - _f(p.get("notional_b_usd")))
                for p in sa_positions.values()
                if isinstance(p, dict)
            )
            raw_nd = abs(net_ntl) / eq_usd * 100.0
        elif raw_nd is None and sid == "micro_alpha_paper" and isinstance(st, dict):
            eq_usd = max(_f(st.get("equity_usd")), 1.0)
            unhedged_beta = st.get("open_unhedged_beta_usd")
            if unhedged_beta is not None:
                raw_nd = abs(_f(unhedged_beta)) / eq_usd * 100.0
        if raw_nd is not None and math.isfinite(_f(raw_nd, float("nan"))):
            live_net_delta_pct = round(float(raw_nd), 2)
            na_row = dict_or_empty(row.get("neutrality_audit"))
            max_dir_24h = na_row.get("max_net_directional_pct_nav")
            eff_delta = (
                max(abs(float(raw_nd)), abs(float(max_dir_24h)))
                if max_dir_24h is not None and math.isfinite(_f(max_dir_24h, float("nan")))
                else abs(float(raw_nd))
            )
            delta_pts = max(0.0, min(100.0, 100.0 - eff_delta * 2.0))
            ex_ante_beta = st.get("ex_ante_beta_btc", rt_nd.get("ex_ante_beta_btc")) if isinstance(st, dict) else None
            if ex_ante_beta is not None and math.isfinite(_f(ex_ante_beta, float("nan"))):
                live_ex_ante_beta = round(float(ex_ante_beta), 4)
                beta_pts = _linear_score(abs(float(ex_ante_beta)), 0.10, 0.40, invert=True)
                neutrality_score = round(min(delta_pts, beta_pts), 1)
            else:
                neutrality_score = round(delta_pts, 1)

    # 4. Execution & Slippage Hygiene (15%)
    exec_score = max(0.0, 100.0 - 20.0 * max(0, int(nav_guard_triggers)))
    attr_exec: dict[str, Any] = {}
    if sid == "testnet_alo_live":
        attr_exec = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        fill_rate = _f(attr_exec.get("real_alo_fill_rate_pct", attr_exec.get("alo_fill_rate_pct")), -1.0)
        if fill_rate >= 0.0:
            exec_score = round(0.5 * exec_score + 0.5 * _clamp_0_100(fill_rate), 1)
    elif sid == "metamodel":
        exec_score = min(exec_score, 40.0)  # 5.0 bps BBO audit drag keeps metamodel capped

    raw_dmk = row.get("vw_deconfounded_markout_bps")
    if raw_dmk is None and attr_exec:
        raw_dmk = attr_exec.get("vw_deconfounded_markout_bps")
    if raw_dmk is not None and math.isfinite(_f(raw_dmk, float("nan"))) and float(raw_dmk) < 0.0:
        exec_score = max(0.0, exec_score - min(40.0, abs(float(raw_dmk)) * 5.0))

    raw_td = row.get("tracking_diff_pct")
    if raw_td is None and attr_exec:
        pc_exec = dict_or_empty(attr_exec.get("paper_comparison"))
        raw_td = attr_exec.get("tracking_diff_pct", pc_exec.get("tracking_diff_pct"))
    if raw_td is not None and math.isfinite(_f(raw_td, float("nan"))) and float(raw_td) < -0.5:
        exec_score = max(0.0, exec_score - min(40.0, (abs(float(raw_td)) - 0.5) * 10.0))

    # 5. Payback & Cost Efficiency (15%) — 0.0 when payback tracker is absent
    payback_score = 0.0
    payback_formula = "none"
    payback_raw_value: float | None = None
    payback_is_fallback = False
    payback_fallback_reason: str | None = None
    gross_over_cost_ratio: float | None = None
    alt_trade_payback_pct: float | None = None
    cost_yield_ratio: float | None = None
    raw_cyr = row.get("costs_to_gross_yield_ratio")
    if raw_cyr is None and isinstance(st, dict):
        raw_cyr = st.get("costs_to_gross_yield_ratio")
    if raw_cyr is not None and math.isfinite(_f(raw_cyr, float("nan"))):
        cost_yield_ratio = float(raw_cyr)

    if isinstance(st, dict):
        closed_cnt = _f(st.get("closed_pairs_count"), _f(st.get("closed_trades_count")))
        paid_cnt = _f(st.get("payback_achieved_count"))
        if closed_cnt > 0.0:
            alt_trade_payback_pct = round((paid_cnt / closed_cnt) * 100.0, 1)
        if sid == "autopilot":
            payback_formula = "autopilot_gain_over_costs"
            reb_cost = abs(_f(st.get("cum_rebalance_cost_usd")))
            costs = abs(reb_cost + _f(st.get("cum_mgmt_fee_usd")) + _f(st.get("cum_perf_fee_usd")))
            gross_eq = _f(st.get("gross_equity_usd"), _f(st.get("equity_usd")))
            start_cap = _f(st.get("starting_capital_usd"), 250_000.0)
            realized_gross_gain = (
                (gross_eq - start_cap) + reb_cost
                if gross_eq > 0.0
                else _f(st.get("cum_tier0_lending_yield_usd"))
            )
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / realized_gross_gain if realized_gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, realized_gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _linear_score(max(0.0, realized_gross_gain) / costs, 0.25, 1.5)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif sid == "stat_arb_paper":
            payback_formula = "stat_arb_gross_gain_over_costs"
            gross_gain = (
                _f(st.get("cum_pair_pnl_usd"))
                + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
            )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / gross_gain if gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _clamp_0_100((max(0.0, gross_gain) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif _uses_xsec_engine(sid):
            payback_formula = f"{sid.removesuffix('_paper')}_gross_gain_over_costs"
            gross_gain = (
                _f(st.get("cum_price_pnl_usd"))
                + _f(st.get("cum_funding_usd"))
                + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
            )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / gross_gain if gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _clamp_0_100((max(0.0, gross_gain) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif sid in ("cex_dex_paper", "hip3_paper"):
            payback_formula = "funding_plus_basis_mtm_over_costs"
            realized_basis_mtm = _f(
                st.get("cum_basis_mtm_usd"),
                _f(st.get("realized_basis_mtm_usd"), _f(st.get("cum_mtm_usd"))),
            )
            carry = (
                _f(st.get("cum_funding_usd"))
                + realized_basis_mtm
                + _f(st.get("cum_collateral_yield_usd"))
                + _f(st.get("cum_hlp_yield_usd"))
            )
            total_gross = carry + _f(st.get("cum_pair_pnl_usd")) + _f(st.get("cum_bounce_pnl_usd"))
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / carry if carry > 0.0 else 2.0
            if costs > 0.0:
                payback_raw_value = round(max(0.0, carry) / costs, 2)
                gross_over_cost_ratio = round(max(0.0, total_gross) / costs, 2)
                payback_score = _clamp_0_100((max(0.0, carry) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_formula = "cum_funding_over_costs"
            if sid == "boros_paper":
                carry = _f(st.get("cum_funding_usd")) + _f(st.get("cum_mtm_usd"))
                total_gross = carry
            elif sid == "micro_alpha_paper":
                carry = (
                    _f(st.get("cum_funding_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_settlement_price_pnl_usd"))
                    + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
                )
                total_gross = carry
            else:
                carry = (
                    _f(st.get("cum_funding_usd"))
                    + _f(st.get("cum_hlp_yield_usd"))
                    + _f(st.get("cum_collateral_yield_usd"))
                    + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
                    + _f(st.get("cum_basis_mtm_usd"))
                )
                total_gross = (
                    carry
                    + _f(st.get("cum_pair_pnl_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_mtm_usd"))
                )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / carry if carry > 0.0 else 2.0
            if costs > 0.0:
                payback_raw_value = round(carry / costs, 2)
                gross_over_cost_ratio = round(max(0.0, total_gross) / costs, 2)
                payback_score = _linear_score(carry / costs, 0.25, 1.5)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
    elif sid == "crisis_cta":
        payback_formula = "cta_pnl_over_cost"
        ap_st_cta = _read_json(portfolio_store(data_root).state) or {}
        cta_st = dict_or_empty(ap_st_cta.get("cta_state"))
        if cta_st:
            cta_pnl = _f(cta_st.get("cum_pnl_usd"))
            cta_collat_y = _f(cta_st.get("cum_collateral_yield_usd"))
            cta_cost = abs(_f(cta_st.get("cum_cost_usd")))
            cta_gross = cta_pnl + cta_collat_y
            if cta_cost > 0.0:
                ratio = cta_gross / cta_cost
                gross_over_cost_ratio = round(max(0.0, cta_gross) / cta_cost, 2)
                payback_raw_value = round(ratio, 2)
                payback_score = _linear_score(ratio, 0.25, 1.5)
                if cost_yield_ratio is None:
                    cost_yield_ratio = cta_cost / cta_gross if cta_gross > 0.0 else 2.0
            elif cta_gross >= 0.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_is_fallback = True
            payback_fallback_reason = "state_file_unavailable"
    elif sid == "mm_paper_queue":
        payback_formula = "mm_gross_pnl_over_fees"
        mm_doc = (
            _read_json(data_root / "hl_mm_paper_queue" / "summary.json")
            or _read_json(data_root / "hl_mm_testnet" / "summary.json")
            or {}
        )
        mm_sums = dict_or_empty(mm_doc.get("summaries"))
        if mm_sums:
            signed_fees = sum(_f(v.get("cum_maker_fees_usd")) for v in mm_sums.values() if isinstance(v, dict))
            mm_paid_fees = sum(max(0.0, -_f(v.get("cum_maker_fees_usd"))) for v in mm_sums.values() if isinstance(v, dict))
            mm_rebates = sum(max(0.0, _f(v.get("cum_maker_fees_usd"))) for v in mm_sums.values() if isinstance(v, dict))
            mm_net = sum(_f(v.get("net_pnl_usd")) for v in mm_sums.values() if isinstance(v, dict))
            # cum_maker_fees_usd is negative for paid maker fees and positive for VIP maker rebates.
            mm_gross = mm_net - signed_fees
            if mm_paid_fees > 0.0:
                ratio = mm_gross / mm_paid_fees
                gross_over_cost_ratio = round(max(0.0, mm_gross) / mm_paid_fees, 2)
                payback_raw_value = round(ratio, 2)
                payback_score = _linear_score(ratio, 0.25, 1.5)
                if cost_yield_ratio is None:
                    cost_yield_ratio = mm_paid_fees / mm_gross if mm_gross > 0.0 else 2.0
            elif mm_rebates > 0.0:
                if mm_net > 0.0:
                    gross_over_cost_ratio = round(mm_net / mm_rebates, 2)
                    payback_raw_value = round(mm_gross / mm_rebates, 2)
                    payback_score = 100.0 if mm_gross >= 0.0 else _linear_score(mm_net / mm_rebates, 0.0, 1.0)
                    if cost_yield_ratio is None:
                        cost_yield_ratio = 0.0
                else:
                    gross_over_cost_ratio = 0.0
                    payback_raw_value = 0.0
                    payback_score = 0.0
                    if cost_yield_ratio is None:
                        cost_yield_ratio = 2.0
            elif mm_net >= 0.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_is_fallback = True
            payback_fallback_reason = "state_file_unavailable"
    elif sid == "testnet_alo_live":
        payback_formula = "testnet_net_pnl_over_fees"
        attr = attr_exec or _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        if attr:
            net_pnl = _f(attr.get("net_attributed_pnl_usd"))
            fees = abs(_f(attr.get("fees_usd")))
            total_vol = _f(attr.get("total_volume_usd"))
            if net_pnl <= 0.0 and (fees > 0.0 or total_vol > 0.0):
                payback_score = 0.0
                payback_raw_value = 0.0
            elif fees > 0.0 and net_pnl > 0.0:
                gross_over_cost_ratio = round(net_pnl / fees, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _linear_score(net_pnl / fees, 0.25, 1.5)
    else:
        payback_is_fallback = True
        payback_fallback_reason = "no_closed_trades" if no_trades else ("not_scored" if listing else "state_file_unavailable")

    if no_trades:
        sharpe_score = drawdown_score = neutrality_score = 0.0
    if cost_yield_ratio is not None and cost_yield_ratio > 0.5:
        exec_score = max(0.0, exec_score - min(50.0, (cost_yield_ratio - 0.5) * 50.0))

    # 6. Track Record & Data Hygiene (10%)
    track_record_score = _clamp_0_100(days / 14.0 * 100.0)

    axes = {
        "sharpe": sharpe_score,
        "drawdown": drawdown_score,
        "neutrality": neutrality_score,
        "execution": round(exec_score, 1),
        "payback": payback_score,
        "track_record": track_record_score,
    }
    binding_constraints: list[str] = []
    if sharpe_is_fallback:
        binding_constraints.append("sharpe_warmup_lt_14d")
    if neutrality_is_fallback:
        binding_constraints.append("neutrality_warmup_fallback")
    if payback_score == 0.0 and ((alt_trade_payback_pct or 0.0) > 0.0 or (gross_over_cost_ratio or 0.0) > 1.0):
        binding_constraints.append("payback_formula_mismatch")
    elif payback_score == 0.0:
        binding_constraints.append("payback_zero")
    if underwater_since_inception:
        binding_constraints.append("underwater_since_inception")
    if no_trades:
        binding_constraints.append("no_trading_activity")

    axes_explain: dict[str, dict[str, Any]] = {
        "sharpe": {
            "score": round(sharpe_score, 1),
            "raw_value": round(float(sh), 3) if sh is not None else None,
            "formula": "linear_0_to_2",
            "is_fallback": sharpe_is_fallback,
            "fallback_reason": sharpe_fallback_reason,
        },
        "drawdown": {
            "score": round(drawdown_score, 1),
            "raw_value": round(dd_val, 2),
            "formula": "linear_inv_2_to_15",
            "is_fallback": dd is None,
            "fallback_reason": "no_drawdown_history" if dd is None else None,
        },
        "neutrality": {
            "score": round(neutrality_score, 1),
            "raw_value": live_ex_ante_beta if not neutrality_is_fallback else live_net_delta_pct,
            "formula": "ols_beta_and_r2" if not neutrality_is_fallback else "net_delta_pct_fallback",
            "live_net_delta_pct": live_net_delta_pct,
            "live_ex_ante_btc_beta": live_ex_ante_beta,
            "is_fallback": neutrality_is_fallback,
            "fallback_reason": neutrality_fallback_reason,
        },
        "execution": {
            "score": round(exec_score, 1),
            "raw_value": int(nav_guard_triggers),
            "formula": "nav_guards_and_cost_drag",
            "is_fallback": False,
            "fallback_reason": None,
        },
        "payback": {
            "score": round(payback_score, 1),
            "raw_value": payback_raw_value,
            "formula": payback_formula,
            "alt_trade_payback_pct": alt_trade_payback_pct,
            "gross_over_cost_ratio": gross_over_cost_ratio,
            "is_fallback": payback_is_fallback,
            "fallback_reason": payback_fallback_reason,
        },
        "track_record": {
            "score": round(track_record_score, 1),
            "raw_value": days,
            "formula": "days_over_14",
            "is_fallback": False,
            "fallback_reason": None,
        },
    }
    score_pct = round(
        0.25 * sharpe_score
        + 0.20 * drawdown_score
        + 0.15 * neutrality_score
        + 0.15 * exec_score
        + 0.15 * payback_score
        + 0.10 * track_record_score,
        1,
    )
    if sid in ("metamodel", "mm_paper_queue"):
        # Observation/Experiments-only until live positive OOS Sharpe >= 0.50 and positive cumulative net return are proven
        tier = (
            "Observation"
            if (
                sh is None
                or float(sh) < 0.50
                or score_pct < 45.0
                or sid == "mm_paper_queue"
                or underwater_since_inception
            )
            else "Sandbox"
        )
    elif no_trades:
        tier = "Observation"
    elif score_pct >= 70.0 and days >= 14:
        tier = "Curated Core"
    elif score_pct >= 45.0:
        tier = "Sandbox"
    else:
        tier = "Observation"

    cap_w = 35.0 if tier == "Curated Core" else 10.0 if tier == "Sandbox" else 0.0
    readiness = {
        "score_pct": score_pct,
        "tier": tier,
        "recommended_cap_weight_pct": cap_w,
        "binding_constraints": binding_constraints,
        "axes": axes,
        "axes_explain": axes_explain,
    }
    deployed_ntl = 0.0
    if isinstance(st, dict):
        rt_s = dict_or_empty(st.get("risk_telemetry"))
        eq_s = _f(st.get("equity_usd"), _f(st.get("gross_equity_usd"), _f(row.get("equity_usd"))))
        lev_s = _f(st.get("gross_leverage"), _f(rt_s.get("gross_leverage")))
        if lev_s > 0.0 and eq_s > 0.0:
            deployed_ntl = eq_s * lev_s
        elif _f(st.get("gross_notional_usd")) > 0.0:
            deployed_ntl = _f(st.get("gross_notional_usd"))
        elif sid == "metamodel" and eq_s > 0.0:
            mm_lev = 0.0
            mm_ticks = _read_parquet_cached(data_root / "hl_metamodel" / "ticks.parquet", parquet_cache)
            if mm_ticks is not None and not mm_ticks.empty:
                last_mm = mm_ticks.iloc[-1]
                mm_lev = _f(last_mm.get("gross_hl")) + _f(last_mm.get("gross_cex"))
            if mm_lev <= 0.0 and isinstance(st.get("positions"), dict):
                mm_lev = sum(
                    abs(_f(p.get("hl_weight"))) + abs(_f(p.get("cex_weight")))
                    for p in st["positions"].values()
                    if isinstance(p, dict)
                )
            if mm_lev <= 0.0:
                mm_lev = _f(st.get("gross_hl")) + _f(st.get("gross_cex"))
            if mm_lev > 0.0:
                deployed_ntl = eq_s * mm_lev
    elif sid == "crisis_cta":
        ap_st_cta = _read_json(portfolio_store(data_root).state) or {}
        cta_st = dict_or_empty(ap_st_cta.get("cta_state"))
        cta_alloc_u = _f((ap_st_cta.get("sleeve_allocations_usd") or {}).get("crisis_cta"), _f(row.get("equity_usd")))
        cta_w = dict_or_empty(cta_st.get("weights"))
        cta_gross_lev = sum(abs(_f(w)) for w in cta_w.values())
        deployed_ntl = max(0.0, cta_alloc_u * cta_gross_lev)
    elif sid == "mm_paper_queue":
        mm_doc_cap = (
            _read_json(data_root / "hl_mm_paper_queue" / "summary.json")
            or _read_json(data_root / "hl_mm_testnet" / "summary.json")
            or {}
        )
        mm_sums_cap = dict_or_empty(mm_doc_cap.get("summaries"))
        deployed_ntl = sum(abs(_f(v.get("inventory_usd"))) for v in mm_sums_cap.values() if isinstance(v, dict))
    elif sid == "testnet_alo_live":
        tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        deployed_ntl = max(0.0, _f(tn_risk.get("gross_notional_usd")))
        if deployed_ntl <= 0.0:
            attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
            per_coin = attr["per_coin"] if isinstance(attr.get("per_coin"), list) else []
            deployed_ntl = sum(abs(_f(c.get("position_usd"))) for c in per_coin if isinstance(c, dict))
    standalone_eq = _f(row.get("equity_usd"))
    cap_alloc_usd = standalone_eq
    _analytics_to_ap_sleeve = {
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
        "mm_paper_queue": "mm_as_sleeve",
        "mm_as": "mm_as_sleeve",
        "metamodel": "metamodel_paper",
        "listing_short_paper": "listing_short_paper",
        "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
    }
    ap_sleeve_key = _analytics_to_ap_sleeve.get(sid)
    ap_st = _read_json(portfolio_store(data_root).state)
    has_ap_state = isinstance(ap_st, dict)
    alloc_map = ap_st.get("sleeve_allocations_usd") if has_ap_state else None
    if ap_sleeve_key and isinstance(alloc_map, dict) and ap_sleeve_key in alloc_map and alloc_map[ap_sleeve_key] is not None:
        cap_alloc_usd = max(0.0, _f(alloc_map.get(ap_sleeve_key)))
        deployed_ntl = deployed_ntl * (cap_alloc_usd / standalone_eq) if standalone_eq > 0.0 else 0.0
    elif has_ap_state and (sid in EXPERIMENTAL_ANALYTICS_IDS or sid == "mm_as" or bool(row.get("is_experimental"))):
        cap_alloc_usd = 0.0
        deployed_ntl = 0.0

    capacity = _estimate_strategy_capacity(
        data_root,
        sid,
        cap_alloc_usd,
        deployed_notional_usd=deployed_ntl,
        parquet_cache=parquet_cache,
        child_caps=child_caps,
    )
    return readiness, capacity



def _uses_xsec_engine(rid: str) -> bool:
    """True for sleeves whose state.json is written by ``hl_xsec_alpha_paper`` (registry ``engine == "xsec"``).

    ``promoted_alpha_pool_paper`` runs ``run_xsec_alpha_paper_tick`` under the hood; a name-prefix check
    missed it and its bridge fell through to the generic carry branch with 0 price P&L.
    """
    return engine_of(rid) == "xsec"
