"""Which coins the tick evaluates: the active universe, held leftovers and liquid fallbacks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import logging

import httpx

from hl_quant.alpha.mm.toxicity import evaluate_toxic_coin_eviction, is_calibration_entry_healthy
from hl_quant.apps.mm_as.discovery import discover_mm_target_coins
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick
from hl_quant.apps.mm_as.universe import resolve_mm_universe
from hl_quant.domain.instruments import canonicalize_coin as _canonicalize_coin
from hl_quant.domain.instruments import HIP3_GROWTH_MAKER_FEE_BPS, is_hip3_growth_market
from hl_quant.domain.mm_universe import DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)


def select_universe(tk: QueueTick) -> None:
    """Discover or take the requested coins and resolve the active MM universe."""
    cal_map = tk.cal_map
    coins = tk.coins
    data_root = tk.data_root
    growth_mode_by_coin = tk.growth_mode_by_coin
    http_client = tk.http_client
    max_calibration_age_hours = tk.max_calibration_age_hours
    params = tk.params
    snapshots = tk.snapshots
    summaries = tk.summaries
    ts_ms = tk.ts_ms
    if coins is not None:
        base_coins = tuple(coins)
    elif snapshots is not None:
        base_coins = tuple(snapshots.keys())
    else:
        adv_share_map = {
            c: float(cm["adverse_fill_share"])
            for c, cm in cal_map.items()
            if isinstance(cm, dict) and cm.get("adverse_fill_share") is not None
        }
        toxic_cal_coins = {
            c
            for c, cm in cal_map.items()
            if isinstance(cm, dict)
            and (cm.get("toxic_at_calibration") is True or (cm.get("calibration_ok") is True and not is_calibration_entry_healthy(cm)))
        }
        if params.hip3_growth_mode and params.maker_fee_bps > 0.0:
            eff_sp_floor = max(2.5, float(params.min_book_spread_bps))
            tkan_ic_map = {
                c: float(s.get("tkan_alpha_ic") or 0.0)
                for c, s in summaries.items()
                if isinstance(s, dict) and s.get("tkan_alpha_ic") is not None
            }
            as_min_map = {
                c: float(cm.get("implied_min_half_spread_bps") or 0.0)
                for c, cm in cal_map.items()
                if isinstance(cm, dict) and is_calibration_entry_healthy(cm)
            }
            r2_fit_map = {
                c: float(cm["r2_fit"] if cm.get("r2_fit") is not None else 0.0)
                for c, cm in cal_map.items()
                if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
            }
            base_coins = discover_mm_target_coins(
                http_client,
                include_hip3_growth=True,
                include_mid_liq_alts=False,
                min_book_spread_bps=eff_sp_floor,
                hip3_min_book_spread_bps=eff_sp_floor,
                tkan_ic_by_coin=tkan_ic_map or None,
                as_min_half_spread_by_coin=as_min_map or None,
                r2_fit_by_coin=r2_fit_map or None,
                min_r2_ok=0.5,
                adverse_fill_share_by_coin=adv_share_map or None,
                toxic_coins=toxic_cal_coins or None,
            )
        else:
            r2_fit_map = {
                c: float(cm["r2_fit"] if cm.get("r2_fit") is not None else 0.0)
                for c, cm in cal_map.items()
                if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
            }
            base_coins = discover_mm_target_coins(
                http_client,
                r2_fit_by_coin=r2_fit_map or None,
                min_r2_ok=0.5,
                adverse_fill_share_by_coin=adv_share_map or None,
                toxic_coins=toxic_cal_coins or None,
            )
    uni = resolve_mm_universe(
        data_root=data_root,
        requested_coins=base_coins if coins is not None else None,
        discovered_coins=base_coins if coins is None else (),
        cal_map=cal_map,
        summaries=summaries,
        hip3_growth_mode=params.hip3_growth_mode,
        hip3_growth_only=params.hip3_growth_only,
        maker_fee_bps=params.maker_fee_bps,
        require_fresh_calibration=params.require_fresh_calibration,
        max_calibration_age_hours=max_calibration_age_hours,
        growth_mode_by_coin=growth_mode_by_coin,
        now_ms=ts_ms,
        allow_fresh_fallback=(snapshots is None),
        persist=True,
    )
    tk.uni = uni
    eff_coins_list: list[str] = list(uni["active_coins"])
    tk.eff_coins_list = eff_coins_list
    held_dropped = tuple(
        c
        for c, s in summaries.items()
        if c not in eff_coins_list
        and isinstance(s, dict)
        and abs(float(s.get("inventory_usd") or 0.0)) > 1e-6
    )
    dropped_set = set(held_dropped)
    tk.dropped_set = dropped_set
    eval_queue: list[str] = [*eff_coins_list, *held_dropped]
    tk.eval_queue = eval_queue
    evaluated_canon: set[str] = set()
    tk.evaluated_canon = evaluated_canon
    backfilled_liquid_fallbacks: set[str] = set()
    tk.backfilled_liquid_fallbacks = backfilled_liquid_fallbacks
    cached_fallback_books: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    tk.cached_fallback_books = cached_fallback_books
    tk.fallback_cursor = 0
    min_active_mm_coins = 2
    tk.min_active_mm_coins = min_active_mm_coins
    tk.idx = 0


def backfill_fallback(tk: QueueTick, cand: CoinQuote) -> Flow:
    """End of the queue: stop, or add one healthy liquid fallback when too few coins still quote."""
    backfilled_liquid_fallbacks = tk.backfilled_liquid_fallbacks
    cached_fallback_books = tk.cached_fallback_books
    cal_map = tk.cal_map
    eff_coins_list = tk.eff_coins_list
    eval_queue = tk.eval_queue
    evaluated_canon = tk.evaluated_canon
    growth_mode_by_coin = tk.growth_mode_by_coin
    http_client = tk.http_client
    info_url = tk.info_url
    min_active_mm_coins = tk.min_active_mm_coins
    params = tk.params
    snapshots = tk.snapshots
    summaries = tk.summaries
    toxic_evicted_coins = tk.toxic_evicted_coins
    toxic_eviction_enabled = tk.toxic_eviction_enabled
    if tk.idx >= len(eval_queue):
        if not toxic_eviction_enabled:
            return Flow.STOP
        healthy_active_count = sum(
            1
            for c in eff_coins_list
            if c not in toxic_evicted_coins
            and isinstance(summaries.get(c), dict)
            and not bool(summaries[c].get("paused"))
        )
        if healthy_active_count >= min_active_mm_coins:
            return Flow.STOP
        if tk.fallback_cursor >= len(DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS):
            return Flow.STOP
        blocked_toxic_canon: set[str] = {_canonicalize_coin(c).upper() for c in toxic_evicted_coins}
        for prev_c, prev_row in summaries.items():
            if not isinstance(prev_row, Mapping):
                continue
            prev_name = str(prev_row.get("coin") or prev_c).strip()
            if not prev_name:
                continue
            prev_mk60 = prev_row.get("vw_markout_60s_bps")
            if prev_mk60 is None:
                prev_mk60 = prev_row.get("realized_vw_markout_60s_bps")
            prev_tox = evaluate_toxic_coin_eviction(
                prev_name,
                vw_markout_60s_bps=float(prev_mk60) if prev_mk60 is not None else 0.0,
                vw_markout_1s_bps=float(prev_row.get("vw_markout_1s_bps") or 0.0),
                fills=int(prev_row.get("fills_count") or 0),
                adverse_fills=int(prev_row.get("adverse_fills_count") or 0),
            )
            if prev_tox.evicted:
                blocked_toxic_canon.add(_canonicalize_coin(prev_name).upper())
        for cal_c, cal_row in cal_map.items():
            if isinstance(cal_row, Mapping) and (
                cal_row.get("toxic_at_calibration") is True
                or cal_row.get("calibration_ok") is False
                or not is_calibration_entry_healthy(cal_row)
            ):
                blocked_toxic_canon.add(_canonicalize_coin(str(cal_c)).upper())
        added_fb = False
        while tk.fallback_cursor < len(DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS):
            fb_coin = DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS[tk.fallback_cursor]
            tk.fallback_cursor += 1
            fb_key = _canonicalize_coin(fb_coin).upper()
            if not fb_key or fb_key in evaluated_canon or fb_key in blocked_toxic_canon:
                continue
            fb_live_gm = growth_mode_by_coin.get(fb_coin) if growth_mode_by_coin is not None else None
            if not is_hip3_growth_market(fb_coin, growth_mode=fb_live_gm):
                continue
            if snapshots is not None:
                if fb_coin not in snapshots:
                    continue
                fb_bids, fb_asks = snapshots[fb_coin]
            else:
                if http_client is None:
                    continue
                try:
                    fb_resp = http_client.post(info_url, json={"type": "l2Book", "coin": fb_coin})
                    if fb_resp.status_code != 200 or not isinstance(fb_resp.json(), dict):
                        continue
                    fb_levels = fb_resp.json().get("levels") or [[], []]
                    fb_bids = [
                        (float(lv["px"]), float(lv["sz"]))
                        for lv in (fb_levels[0] or [])[:5]
                        if float(lv.get("px", 0)) > 0
                    ]
                    fb_asks = [
                        (float(lv["px"]), float(lv["sz"]))
                        for lv in (fb_levels[1] or [])[:5]
                        if float(lv.get("px", 0)) > 0
                    ]
                except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                    logger.warning(
                        "mm_fallback_l2book_fetch_failed coin=%s: %s",
                        fb_coin,
                        safe_exc_summary(exc),
                    )
                    continue
            if not fb_bids or not fb_asks:
                continue
            fb_bid, fb_ask = fb_bids[0][0], fb_asks[0][0]
            fb_mid = 0.5 * (fb_bid + fb_ask)
            if fb_mid <= 0.0 or fb_ask <= fb_bid:
                continue
            fb_spread_bps = (fb_ask - fb_bid) / fb_mid * 1e4
            fb_half_sp_bps = 0.5 * fb_spread_bps
            fb_maker_fee = (
                params.effective_maker_fee_bps() if params.hip3_growth_mode else HIP3_GROWTH_MAKER_FEE_BPS
            )
            min_healthy_spread_bps = max(0.8, 2.0 * fb_maker_fee + 0.5)
            max_healthy_half_bps = max(25.0, float(params.max_quoting_half_spread_hard_cap_bps or 20.0))
            if fb_spread_bps < min_healthy_spread_bps or fb_half_sp_bps > max_healthy_half_bps:
                continue
            cached_fallback_books[fb_coin] = (fb_bids, fb_asks)
            backfilled_liquid_fallbacks.add(fb_coin)
            if fb_coin not in eff_coins_list:
                eff_coins_list.append(fb_coin)
            eval_queue.append(fb_coin)
            added_fb = True
            break
        if not added_fb:
            return Flow.STOP
    return Flow.NEXT


def take_next_coin(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Take the next coin, its fee-adjusted parameters and its book."""
    backfilled_liquid_fallbacks = tk.backfilled_liquid_fallbacks
    cached_fallback_books = tk.cached_fallback_books
    deployer_fee_scale_by_coin = tk.deployer_fee_scale_by_coin
    dropped_set = tk.dropped_set
    eval_queue = tk.eval_queue
    evaluated_canon = tk.evaluated_canon
    growth_mode_by_coin = tk.growth_mode_by_coin
    http_client = tk.http_client
    info_url = tk.info_url
    params = tk.params
    snapshots = tk.snapshots
    cand.coin = eval_queue[tk.idx]
    tk.idx += 1
    evaluated_canon.add(_canonicalize_coin(cand.coin).upper())
    cand.is_liquid_fallback = cand.coin in backfilled_liquid_fallbacks
    cand.is_dropped = cand.coin in dropped_set
    coin_live_gm = growth_mode_by_coin.get(cand.coin) if growth_mode_by_coin is not None else None
    cand.coin_hip3_growth = bool(
        (params.hip3_growth_mode or cand.is_liquid_fallback)
        and is_hip3_growth_market(cand.coin, growth_mode=coin_live_gm)
    )
    coin_dfs = (
        float(deployer_fee_scale_by_coin[cand.coin])
        if (deployer_fee_scale_by_coin is not None and cand.coin in deployer_fee_scale_by_coin)
        else params.deployer_fee_scale
    )
    cand.coin_params = (
        params
        if (cand.coin_hip3_growth == params.hip3_growth_mode and coin_dfs == params.deployer_fee_scale)
        else replace(params, hip3_growth_mode=cand.coin_hip3_growth, deployer_fee_scale=coin_dfs)
    )
    cand.eff_maker_fee = cand.coin_params.effective_maker_fee_bps()
    eff_fee_floor = cand.eff_maker_fee + cand.coin_params.min_edge_bps
    cand.base_min_half = (
        eff_fee_floor
        if (cand.coin_hip3_growth and eff_fee_floor <= cand.coin_params.min_half_spread_bps)
        else max(cand.coin_params.min_half_spread_bps, eff_fee_floor)
    )
    if cand.coin in cached_fallback_books:
        cand.bids, cand.asks = cached_fallback_books[cand.coin]
    elif snapshots is not None:
        if cand.coin not in snapshots:
            return Flow.SKIP
        cand.bids, cand.asks = snapshots[cand.coin]
    else:
        assert http_client is not None
        resp = http_client.post(info_url, json={"type": "l2Book", "coin": cand.coin})
        if resp.status_code != 200 or not isinstance(resp.json(), dict):
            return Flow.SKIP
        levels = resp.json().get("levels") or [[], []]
        cand.bids = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[0] or [])[:5] if float(lv.get("px", 0)) > 0]
        cand.asks = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[1] or [])[:5] if float(lv.get("px", 0)) > 0]
    if not cand.bids or not cand.asks:
        return Flow.SKIP
    cand.best_bid, cand.best_ask = cand.bids[0][0], cand.asks[0][0]
    cand.mid = 0.5 * (cand.best_bid + cand.best_ask)
    if cand.mid <= 0.0:
        return Flow.SKIP
    return Flow.NEXT
