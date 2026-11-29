"""Historical 60-90d hourly funding replay & A/B backtest for Spot+Perp + HLP protections."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from .hl_spot_perp_arb import HL_INFO_URL, HOURS_PER_YEAR, _f


@dataclass(frozen=True, slots=True)
class SpotPerpBacktestConfig:
    starting_capital_usd: float = 100_000.0
    slot_equity_usd: float = 15_000.0
    target_perp_leverage: float = 2.0
    max_slots: int = 4
    hlp_reserve_share: float = 0.10
    min_cash_buffer_share: float = 0.15
    one_way_fee_bps: float = 3.5
    slip_bps: float = 3.0
    entry_apr_pct: float = 8.0
    exit_apr_pct: float = 2.0
    hard_flip_apr_pct: float = -15.0
    min_hold_hours: float = 8.0
    require_7d_stability: bool = True
    min_7d_median_apr_pct: float = 3.0
    min_7d_positive_share_pct: float = 60.0
    enable_idle_hlp_sweep: bool = True
    idle_sweep_hot_cash_share: float = 0.25
    idle_sweep_max_hlp_share: float = 0.45
    fast_payback_hours: float = 36.0
    slow_payback_slot_scale: float = 0.60


def fetch_historical_funding_series(
    client: httpx.Client,
    coins: list[str] | tuple[str, ...],
    *,
    lookback_days: int = 60,
    end_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[tuple[int, float]]]:
    """Fetch paginated hourly ``fundingHistory`` ``(ts_ms, funding_rate_h)`` per coin."""
    end_t = int(end_ms if end_ms is not None else time.time() * 1000)
    start_t = end_t - int(max(1, lookback_days) * 24 * 3_600_000)
    out: dict[str, list[tuple[int, float]]] = {}
    for coin in sorted({str(c).strip() for c in coins if str(c).strip()}):
        cursor = start_t
        pts: dict[int, float] = {}
        for _ in range(10):
            try:
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_t},
                )
                if resp.status_code != 200:
                    break
                rows = resp.json()
                if not isinstance(rows, list) or not rows:
                    break
                max_t = cursor
                for item in rows:
                    if not isinstance(item, dict) or "fundingRate" not in item:
                        continue
                    t_ms = int(_f(item.get("time"), -1))
                    if start_t <= t_ms <= end_t:
                        pts[t_ms] = _f(item.get("fundingRate"), 0.0)
                    if t_ms > max_t:
                        max_t = t_ms
                if len(rows) < 500 or max_t <= cursor or max_t >= end_t:
                    break
                cursor = max_t + 1
            except Exception:
                break
        if pts:
            out[coin] = sorted(pts.items(), key=lambda kv: kv[0])
    return out


def _trailing_7d_stats(history: list[float]) -> tuple[float, float] | None:
    if len(history) < 24:
        return None
    window = history[-168:]
    arr = sorted(window)
    mid = len(arr) // 2
    med_h = arr[mid] if len(arr) % 2 == 1 else 0.5 * (arr[mid - 1] + arr[mid])
    med_apr = med_h * HOURS_PER_YEAR * 100.0
    pos_share = sum(1 for r in arr if r > 0.0) / len(arr) * 100.0
    return med_apr, pos_share


def simulate_spot_perp_funding_replay(
    funding_series_by_coin: dict[str, list[tuple[int, float]]],
    *,
    cfg: SpotPerpBacktestConfig = SpotPerpBacktestConfig(),
    hlp_apr_pct: float = 14.6,
) -> dict[str, Any]:
    """Replay hourly funding settlements on Spot+Perp + HLP reserve with realistic entry/exit costs."""
    all_ts = sorted({ts for rows in funding_series_by_coin.values() for ts, _ in rows})
    if len(all_ts) < 2:
        return {
            "hours_simulated": 0,
            "starting_capital_usd": cfg.starting_capital_usd,
            "ending_equity_usd": cfg.starting_capital_usd,
            "total_return_pct": 0.0,
            "ann_apr_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "closed_trades": 0,
            "paid_back_trades": 0,
            "payback_hit_rate_pct": 0.0,
            "total_fees_usd": 0.0,
            "hlp_yield_usd": 0.0,
            "funding_pnl_usd": 0.0,
            "avg_hold_hours": 0.0,
            "avg_hlp_share_pct": round(cfg.hlp_reserve_share * 100.0, 1),
        }

    rate_maps = {c: dict(rows) for c, rows in funding_series_by_coin.items()}
    hist_rates: dict[str, list[float]] = {c: [] for c in funding_series_by_coin}

    hlp_usd = cfg.starting_capital_usd * cfg.hlp_reserve_share
    free_cash = cfg.starting_capital_usd - hlp_usd
    positions: dict[str, dict[str, float]] = {}

    cap_eff = cfg.target_perp_leverage / (cfg.target_perp_leverage + 1.0)
    one_way_cost_rate = (cfg.one_way_fee_bps + cfg.slip_bps) / 1e4

    total_fees = 0.0
    total_hlp_yield = 0.0
    total_funding = 0.0
    closed_trades = 0
    paid_back_trades = 0
    hold_hours_list: list[float] = []
    hlp_shares: list[float] = []
    eq_curve: list[float] = []

    prev_ts = all_ts[0]
    for idx, ts in enumerate(all_ts):
        dt_h = max(0.0, min(24.0, (ts - prev_ts) / 3_600_000.0)) if idx > 0 else 0.0
        prev_ts = ts

        for coin, rmap in rate_maps.items():
            if ts in rmap:
                hist_rates[coin].append(rmap[ts])

        # 1. Accrue HLP & open-position hourly funding
        if dt_h > 0:
            hlp_y = hlp_usd * (hlp_apr_pct / 100.0) * (dt_h / HOURS_PER_YEAR)
            hlp_usd += hlp_y
            total_hlp_yield += hlp_y

            for coin, pos in positions.items():
                rate_h = rate_maps.get(coin, {}).get(ts)
                if rate_h is None:
                    rate_h = hist_rates[coin][-1] if hist_rates[coin] else 0.0
                f_usd = pos["notional"] * rate_h
                pos["cum_funding"] += f_usd
                pos["hours_held"] += dt_h
                free_cash += f_usd
                total_funding += f_usd

        # 2. Check exits
        for coin in list(positions.keys()):
            pos = positions[coin]
            rate_h = rate_maps.get(coin, {}).get(ts)
            if rate_h is None:
                continue
            apr_now = rate_h * HOURS_PER_YEAR * 100.0
            should_exit = False
            if apr_now <= cfg.hard_flip_apr_pct:
                should_exit = True
            elif apr_now < cfg.exit_apr_pct and pos["hours_held"] >= cfg.min_hold_hours:
                should_exit = True

            if should_exit:
                exit_cost = pos["notional"] * one_way_cost_rate
                total_fees += exit_cost
                free_cash += pos["slot_eq"] - exit_cost
                rt_cost = pos["entry_cost"] + exit_cost
                if pos["cum_funding"] >= rt_cost:
                    paid_back_trades += 1
                closed_trades += 1
                hold_hours_list.append(pos["hours_held"])
                del positions[coin]

        # 3. Evaluate entries every 4h cadence (matches production 4h tick)
        if idx % 4 == 0:
            deployed_eq = sum(p["slot_eq"] for p in positions.values())
            cur_eq = deployed_eq + hlp_usd + free_cash
            base_hlp = cur_eq * cfg.hlp_reserve_share
            min_buf = cur_eq * cfg.min_cash_buffer_share

            # Rank qualifying candidates by current funding APR
            cands: list[tuple[float, str, float]] = []
            for coin, rmap in rate_maps.items():
                if coin in positions or ts not in rmap:
                    continue
                apr_now = rmap[ts] * HOURS_PER_YEAR * 100.0
                if apr_now < cfg.entry_apr_pct:
                    continue
                if cfg.require_7d_stability:
                    stab = _trailing_7d_stats(hist_rates[coin])
                    if stab is None:
                        continue
                    med_7d, pos_7d = stab
                    if med_7d < cfg.min_7d_median_apr_pct or pos_7d < cfg.min_7d_positive_share_pct:
                        continue
                cands.append((apr_now, coin, rmap[ts]))
            cands.sort(reverse=True)

            if cfg.enable_idle_hlp_sweep and cands and len(positions) < cfg.max_slots and hlp_usd > base_hlp:
                hot_pre = cur_eq * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                need = hot_pre + min(cfg.max_slots - len(positions), len(cands)) * cfg.slot_equity_usd
                if free_cash < need:
                    rel = min(hlp_usd - base_hlp, need - free_cash)
                    if rel > 0:
                        hlp_usd -= rel
                        free_cash += rel

            for apr_now, coin, _ in cands:
                if len(positions) >= cfg.max_slots:
                    break
                slot_eq = cfg.slot_equity_usd
                # Payback-tiered slot scaling for slower carry pairs
                rt_bps = 2.0 * (cfg.one_way_fee_bps + cfg.slip_bps)
                est_pb_h = (rt_bps / 1e4) / max((apr_now / 100.0) / HOURS_PER_YEAR, 1e-9)
                if cfg.slow_payback_slot_scale < 1.0 and est_pb_h > cfg.fast_payback_hours:
                    slot_eq *= max(0.25, cfg.slow_payback_slot_scale)
                avail = max(0.0, free_cash - min_buf)
                if avail < slot_eq * 0.5:
                    break
                alloc_eq = min(slot_eq, avail)
                ntl = alloc_eq * cap_eff
                entry_cost = ntl * one_way_cost_rate
                total_fees += entry_cost
                free_cash -= alloc_eq
                positions[coin] = {
                    "slot_eq": alloc_eq - entry_cost,
                    "notional": ntl,
                    "entry_cost": entry_cost,
                    "cum_funding": 0.0,
                    "hours_held": 0.0,
                }

            # Idle-cash HLP auto-sweep
            post_dep = sum(p["slot_eq"] for p in positions.values())
            post_eq = post_dep + hlp_usd + free_cash
            if cfg.enable_idle_hlp_sweep:
                hot_buf = post_eq * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                des_hlp = min(
                    post_eq * cfg.idle_sweep_max_hlp_share,
                    max(post_eq * cfg.hlp_reserve_share, post_eq - post_dep - hot_buf),
                )
            else:
                des_hlp = post_eq * cfg.hlp_reserve_share
            if abs(des_hlp - hlp_usd) / max(post_eq, 1.0) > 0.02:
                delta = des_hlp - hlp_usd
                if delta > 0 and free_cash - delta >= post_eq * cfg.min_cash_buffer_share:
                    hlp_usd += delta
                    free_cash -= delta
                elif delta < 0:
                    hlp_usd += delta
                    free_cash -= delta

        cur_eq_end = sum(p["slot_eq"] for p in positions.values()) + hlp_usd + free_cash
        eq_curve.append(cur_eq_end)
        hlp_shares.append(hlp_usd / max(cur_eq_end, 1.0) * 100.0)

    ending_eq = eq_curve[-1]
    hours_sim = max(1.0, (all_ts[-1] - all_ts[0]) / 3_600_000.0)
    tot_ret_pct = (ending_eq / cfg.starting_capital_usd - 1.0) * 100.0
    ann_apr = tot_ret_pct * (HOURS_PER_YEAR / hours_sim)

    # Hourly returns Sharpe & MaxDD
    rets = [
        (eq_curve[i] / eq_curve[i - 1] - 1.0)
        for i in range(1, len(eq_curve))
        if eq_curve[i - 1] > 0
    ]
    sharpe = 0.0
    if len(rets) >= 3:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
        std_r = math.sqrt(var_r)
        if std_r > 1e-12:
            sharpe = (mean_r / std_r) * math.sqrt(HOURS_PER_YEAR)

    peak = eq_curve[0]
    max_dd = 0.0
    for eq in eq_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / max(peak, 1.0) * 100.0
        if dd > max_dd:
            max_dd = dd

    return {
        "hours_simulated": round(hours_sim, 1),
        "days_simulated": round(hours_sim / 24.0, 1),
        "starting_capital_usd": round(cfg.starting_capital_usd, 2),
        "ending_equity_usd": round(ending_eq, 2),
        "total_return_pct": round(tot_ret_pct, 3),
        "ann_apr_pct": round(ann_apr, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd, 3),
        "closed_trades": closed_trades,
        "paid_back_trades": paid_back_trades,
        "payback_hit_rate_pct": round((paid_back_trades / closed_trades) * 100.0, 1) if closed_trades > 0 else 0.0,
        "total_fees_usd": round(total_fees, 2),
        "hlp_yield_usd": round(total_hlp_yield, 2),
        "funding_pnl_usd": round(total_funding, 2),
        "avg_hold_hours": round(sum(hold_hours_list) / len(hold_hours_list), 1) if hold_hours_list else 0.0,
        "avg_hlp_share_pct": round(sum(hlp_shares) / len(hlp_shares), 1) if hlp_shares else 10.0,
    }


def compare_baseline_vs_wave7(
    funding_series_by_coin: dict[str, list[tuple[int, float]]],
    *,
    hlp_apr_pct: float = 14.6,
) -> dict[str, Any]:
    """Compare unfiltered Baseline vs Wave 7 (7d stability + 0.6x slow payback + 45% HLP sweep + 8h hold)."""
    base_cfg = SpotPerpBacktestConfig(
        min_hold_hours=0.0,
        require_7d_stability=False,
        enable_idle_hlp_sweep=False,
        slow_payback_slot_scale=1.0,
    )
    w7_cfg = SpotPerpBacktestConfig(
        min_hold_hours=8.0,
        require_7d_stability=True,
        enable_idle_hlp_sweep=True,
        slow_payback_slot_scale=0.60,
    )
    baseline = simulate_spot_perp_funding_replay(funding_series_by_coin, cfg=base_cfg, hlp_apr_pct=hlp_apr_pct)
    wave7 = simulate_spot_perp_funding_replay(funding_series_by_coin, cfg=w7_cfg, hlp_apr_pct=hlp_apr_pct)
    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "coins": sorted(funding_series_by_coin.keys()),
        "hlp_apr_pct": hlp_apr_pct,
        "baseline_config": asdict(base_cfg),
        "wave7_config": asdict(w7_cfg),
        "baseline": baseline,
        "wave7": wave7,
        "deltas": {
            "return_pct_diff": round(wave7["total_return_pct"] - baseline["total_return_pct"], 3),
            "ann_apr_diff_pct": round(wave7["ann_apr_pct"] - baseline["ann_apr_pct"], 2),
            "payback_hit_rate_diff_pct": round(wave7["payback_hit_rate_pct"] - baseline["payback_hit_rate_pct"], 1),
            "fee_savings_usd": round(baseline["total_fees_usd"] - wave7["total_fees_usd"], 2),
            "hlp_yield_gain_usd": round(wave7["hlp_yield_usd"] - baseline["hlp_yield_usd"], 2),
        },
    }
