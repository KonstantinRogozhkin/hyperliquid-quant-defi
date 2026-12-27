"""Live cross-exchange arbitrage spreads, depth and history (on-demand, short TTL cache).

Moved verbatim from ``hl_quant.live_desk`` (a re-export facade): concurrent public mark/funding
snapshots across Hyperliquid vs Binance, Bybit, OKX, Lighter, Extended, dYdX v4, Paradex and more.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, wait
import math
import time
from typing import Any, Callable

import httpx

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_live_arb_history as arb_hist
from hl_quant.api.live_service_base import (
    LIVE_ARB_RT_COST_BPS,
    VENUE_LABELS,
    VENUE_TYPES,
    LiveDeskServiceBase,
    MarketNotFoundError,
    _fmt_utc_sec,
    cache_ttl_s,
    logger,
)
from hl_quant.common.hl_weight import HyperliquidWeightExceeded, weight_exceeded


# Must exceed the pairs of one "all pairs" scan: a smaller cap evicts each pair before its next tick.
MAX_SPREAD_HISTORY_PAIRS = 10_000
# Prices of one coin this far apart (log) are shown with the PRICE_GAP flag. Beyond the shared 15% parity limit
# (``cds.is_mark_price_parity_ok``) the pair is taken for two tokens with one ticker and only counted.
PRICE_GAP_LOG = 0.05


class LiveArbService(LiveDeskServiceBase):
    """Cross-venue live arb spreads, depth and history on top of the shared pools and cache."""

    def _record_spread_tick(
        self,
        coin: str,
        venue_key: str,
        short_hl: bool,
        abs_apr: float,
        *,
        basis_bps: float | None = None,
        ts_ms: int | None = None,
        legs: tuple[object, object] | None = None,
    ) -> tuple[int, float]:
        """Add one observation of the pair and return ``(streak, average APR)``.

        ``legs`` are the two quotes it is built of. Both tables share one read of the venues, and a failed venue is
        served from its last one: with either quote seen before, there is nothing new to count.
        """
        key = (coin, venue_key)
        tick_ts = int(ts_ms if ts_ms is not None else time.time() * 1000)
        with self._history_lock:
            dq = self._spread_history.pop(key, None)
            if dq is None:
                if len(self._spread_history) >= MAX_SPREAD_HISTORY_PAIRS:
                    oldest_key = next(iter(self._spread_history))
                    self._spread_history.pop(oldest_key, None)
                    self._spread_legs.pop(oldest_key, None)
                dq = deque(maxlen=60)
            self._spread_history[key] = dq  # re-inserted last: eviction drops the least recently seen pair
            seen = self._spread_legs.get(key)
            if not dq or legs is None or seen is None or (legs[0] is not seen[0] and legs[1] is not seen[1]):
                dq.append((short_hl, abs_apr, tick_ts, basis_bps))
                if legs is not None:
                    self._spread_legs[key] = legs
            streak = 0
            for prev_short, prev_apr, _, _ in reversed(dq):
                if prev_short == short_hl and prev_apr >= 10.0:
                    streak += 1
                else:
                    break
            avg_apr = round(sum(item[1] for item in dq) / len(dq), 2)
        return streak, avg_apr

    def _get_live_ticks(self, coin: str, venue_key: str, short_hl: bool) -> list[dict[str, Any]]:
        with self._history_lock:
            dq = self._spread_history.get((coin, venue_key))
            if not dq:
                return []
            return [
                {
                    "ts_ms": t_ms,
                    "spread_apr_pct": round(apr if s_hl == short_hl else -apr, 2),
                    "basis_bps": (
                        round(b_bps if s_hl == short_hl else -b_bps, 2) + 0.0
                        if b_bps is not None
                        else None
                    ),
                }
                for s_hl, apr, t_ms, b_bps in dq
            ]

    def _build_arb_row(
        self,
        *,
        coin: str,
        q_a: cds.DexMarketQuote,
        q_b: cds.DexMarketQuote,
        leg_a_venue: str,
        leg_a_label: str,
        leg_a_type: str,
        leg_b_venue: str,
        leg_b_label: str,
        leg_b_type: str,
        venue_key: str,
        venue_label: str,
        venue_type: str,
        rt_cost_bps: float,
    ) -> dict[str, Any]:
        diff_apr = q_a.funding_apr_pct - q_b.funding_apr_pct
        abs_apr = abs(diff_apr)
        short_a = diff_apr >= 0.0
        if short_a:
            direction = f"Short {leg_a_label} / Long {leg_b_label}"
            favorable_basis_bps = (q_a.mark_px - q_b.mark_px) / q_b.mark_px * 1e4
        else:
            direction = f"Long {leg_a_label} / Short {leg_b_label}"
            favorable_basis_bps = (q_b.mark_px - q_a.mark_px) / q_a.mark_px * 1e4

        hourly_spread_bps = abs(q_a.funding_rate_h - q_b.funding_rate_h) * 1e4
        be_h = (rt_cost_bps / hourly_spread_bps) if hourly_spread_bps > 1e-9 else None

        hl_oracle_dev_bps = (
            round((q_a.mark_px - q_a.oracle_px) / q_a.oracle_px * 1e4, 2)
            if (q_a.oracle_px is not None and q_a.oracle_px > 0.0)
            else None
        )
        est_bbo_slip_bps = (
            round(0.5 * (q_a.spread_bps or 0.0) + 0.5 * (q_b.spread_bps or 0.0), 2)
            if (q_a.spread_bps is not None or q_b.spread_bps is not None)
            else None
        )
        eff_be_raw = (
            (rt_cost_bps + (est_bbo_slip_bps or 0.0) + max(0.0, -favorable_basis_bps)) / hourly_spread_bps
            if hourly_spread_bps > 1e-9
            else None
        )
        effective_breakeven_hours = round(eff_be_raw, 1) if (eff_be_raw is not None and eff_be_raw < 9999.0) else None

        a_oi_missing = bool(getattr(q_a, "oi_missing", False))
        b_oi_missing = bool(getattr(q_b, "oi_missing", False))
        risk_flags: list[str] = []
        if favorable_basis_bps < -25.0:
            risk_flags.append("ADVERSE_BASIS")
        if hl_oracle_dev_bps is not None and abs(hl_oracle_dev_bps) > 50.0:
            risk_flags.append("ORACLE_DECOUPLING")
        if ((not a_oi_missing) and q_a.oi_usd > 0.0 and q_a.oi_usd < 500_000.0) or (
            (not b_oi_missing) and q_b.oi_usd > 0.0 and q_b.oi_usd < 500_000.0
        ):
            risk_flags.append("LOW_OI")
        iv_a = float(q_a.funding_interval_h or 1.0)
        iv_b = float(q_b.funding_interval_h or 1.0)
        if abs(iv_a - iv_b) >= 1.0 and max(iv_a, iv_b) >= 4.0 and abs_apr >= 100.0:
            risk_flags.append("INTERVAL_MISMATCH")
        if (est_bbo_slip_bps or 0.0) > 15.0:
            risk_flags.append("WIDE_BBO")
        if abs(math.log(q_a.mark_px / q_b.mark_px)) > PRICE_GAP_LOG:
            risk_flags.append("PRICE_GAP")

        score = 100
        if "ADVERSE_BASIS" in risk_flags:
            score -= 35
        if "ORACLE_DECOUPLING" in risk_flags:
            score -= 30
        if "PRICE_GAP" in risk_flags:
            score -= 30
        if "LOW_OI" in risk_flags:
            score -= 20
        if "INTERVAL_MISMATCH" in risk_flags:
            score -= 10
        if "WIDE_BBO" in risk_flags:
            score -= 15
        if effective_breakeven_hours is None or effective_breakeven_hours > 24.0:
            score -= 10
        quality_score = max(0, min(100, score))
        if quality_score >= 80:
            quality_grade = "A"
        elif quality_score >= 60:
            quality_grade = "B"
        elif quality_score >= 40:
            quality_grade = "C"
        else:
            quality_grade = "D"

        streak_ticks, avg_spread_apr_pct = self._record_spread_tick(
            coin,
            venue_key,
            short_a,
            abs_apr,
            basis_bps=round(favorable_basis_bps, 2),
            legs=(q_a, q_b),
        )

        return {
            "coin": coin,
            "venue": venue_key,
            "venue_label": venue_label,
            "venue_type": venue_type,
            "leg_a_venue": leg_a_venue,
            "leg_a_label": leg_a_label,
            "leg_a_type": leg_a_type,
            "leg_b_venue": leg_b_venue,
            "leg_b_label": leg_b_label,
            "leg_b_type": leg_b_type,
            "direction": direction,
            "short_hl": short_a,
            "leg_a_mark_px": q_a.mark_px,
            "hl_mark_px": q_a.mark_px,
            "venue_mark_px": q_b.mark_px,
            "favorable_basis_bps": round(favorable_basis_bps, 2),
            "leg_a_apr_pct": round(q_a.funding_apr_pct, 2),
            "hl_apr_pct": round(q_a.funding_apr_pct, 2),
            "venue_apr_pct": round(q_b.funding_apr_pct, 2),
            "spread_apr_pct": round(abs_apr, 2),
            "rt_cost_bps": rt_cost_bps,
            "breakeven_hours": round(be_h, 1) if (be_h is not None and be_h < 9999.0) else None,
            "effective_breakeven_hours": effective_breakeven_hours,
            "hl_oracle_dev_bps": hl_oracle_dev_bps,
            "est_bbo_slip_bps": est_bbo_slip_bps,
            "hl_funding_interval_h": q_a.funding_interval_h,
            "venue_funding_interval_h": q_b.funding_interval_h,
            "next_venue_funding_ms": q_b.next_funding_ms,
            "risk_flags": risk_flags,
            "quality_score": quality_score,
            "quality_grade": quality_grade,
            "streak_ticks": streak_ticks,
            "avg_spread_apr_pct": avg_spread_apr_pct,
            "hl_vol_m": round(q_a.day_vol_usd / 1e6, 2),
            "venue_vol_m": round(q_b.day_vol_usd / 1e6, 2),
            "hl_oi_m": round(q_a.oi_usd / 1e6, 2),
            "venue_oi_m": round(q_b.oi_usd / 1e6, 2),
            "hl_oi_missing": a_oi_missing,
            "venue_oi_missing": b_oi_missing,
            "hl_open_interest_usd": None if a_oi_missing else round(float(q_a.oi_usd), 2),
            "venue_open_interest_usd": None if b_oi_missing else round(float(q_b.oi_usd), 2),
            "_hl_vol_usd": float(q_a.day_vol_usd),
            "_venue_vol_usd": float(q_b.day_vol_usd),
            "_leg_a_vol_missing": bool(q_a.vol_missing),
            "_venue_vol_missing": bool(q_b.vol_missing),
            "_hl_oi_usd": float(q_a.oi_usd),
            "_venue_oi_usd": float(q_b.oi_usd),
            "_leg_a_oi_missing": a_oi_missing,
            "_venue_oi_missing": b_oi_missing,
        }

    def get_live_arb_spreads(
        self,
        *,
        min_day_vol_usd: float = 250_000.0,
        min_oi_usd: float = 0.0,
        limit: int = 80,
        include_cross_venue: bool = False,
        coin: str = "",
        venue: str = "",
        min_spread_apr_pct: float = 0.0,
        force: bool = False,
        now_s: float | None = None,
        background: bool = False,
    ) -> dict[str, Any]:
        """Fetch live Hyperliquid vs CEX + 5-DEX funding & basis spreads (cached 4–5s under single universe key).

        ``coin`` (part of a ticker), ``venue`` (either leg) and ``min_spread_apr_pct`` narrow the rows before
        ``limit`` cuts the list, highest APR first; ``total_candidates`` counts the pairs that passed.

        ``background`` marks the SWR refresh: it bypasses the cache like ``force`` but does not wait for venues
        on their slow-venue cooldown, otherwise one slow venue delays every refresh by the full deadline.
        """
        ttl_s = max(4.0, cache_ttl_s())
        eff_ttl = min(2.0, ttl_s) if force else ttl_s
        now_mono = time.monotonic()
        raw_vol = float(min_day_vol_usd)
        raw_oi = float(min_oi_usd)
        if not math.isfinite(raw_vol):
            raise ValueError("min_day_vol_usd must be finite")
        if not math.isfinite(raw_oi):
            raise ValueError("min_oi_usd must be finite")
        vol_floor = max(0.0, raw_vol)
        oi_floor = max(0.0, raw_oi)
        lim_n = max(1, int(limit))
        coin_part = coin.strip().upper()
        venue_id = venue.strip().lower()
        cache_key = f"arb_spreads:{'cross' if include_cross_venue else 'hl'}"

        def _filter_and_slice(all_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
            filtered: list[dict[str, Any]] = []
            for r in all_rows:
                if r["spread_apr_pct"] < min_spread_apr_pct or coin_part not in str(r["coin"]).upper():
                    continue
                if venue_id and venue_id not in (r["leg_a_venue"], r["leg_b_venue"]):
                    continue
                if not bool(r.get("_leg_a_vol_missing", False)) and float(r.get("_hl_vol_usd", 0.0)) < vol_floor:
                    continue
                if not bool(r.get("_venue_vol_missing", False)) and float(r.get("_venue_vol_usd", 0.0)) < vol_floor:
                    continue
                if oi_floor > 0.0:
                    hl_oi = float(r.get("_hl_oi_usd", 0.0))
                    ven_oi = float(r.get("_venue_oi_usd", 0.0))
                    if not bool(r.get("_leg_a_oi_missing", False)) and hl_oi > 0.0 and hl_oi < oi_floor:
                        continue
                    if not bool(r.get("_venue_oi_missing", False)) and ven_oi > 0.0 and ven_oi < oi_floor:
                        continue
                filtered.append({k: v for k, v in r.items() if not k.startswith("_")})
            return filtered[:lim_n], len(filtered)

        ok, cached, age_s = self._cache_get(cache_key, eff_ttl, now_mono)
        if not ok and (not force) and (self._injected_client is None):
            # Serve a recent snapshot immediately (SWR up to 25s) while refreshing asynchronously
            # so live UI polls never stall behind upstream exchange tail latency.
            swr_ok, swr_cached, swr_age = self._cache_get(cache_key, max(25.0, ttl_s * 5.0), now_mono)
            if swr_ok and isinstance(swr_cached, dict):
                with self._inflight_lock:
                    already_bg = self._arb_bg_refreshing.get(cache_key, False)
                    if not already_bg:
                        self._arb_bg_refreshing[cache_key] = True
                if not already_bg:
                    def _bg_refresh_spreads() -> None:
                        try:
                            self.get_live_arb_spreads(
                                min_day_vol_usd=min_day_vol_usd,
                                min_oi_usd=min_oi_usd,
                                limit=limit,
                                include_cross_venue=include_cross_venue,
                                force=True,
                                background=True,
                            )
                        except Exception:
                            logger.debug("background arb_spreads SWR refresh failed", exc_info=True)
                        finally:
                            with self._inflight_lock:
                                self._arb_bg_refreshing[cache_key] = False

                    # Dedicated executor: the refresh waits on venue futures in _arb_pool, so running it inside
                    # that same pool would hold a worker hostage (nested wait -> starvation/deadlock under load).
                    try:
                        self._bg_pool.submit(_bg_refresh_spreads)
                    except RuntimeError:  # executor shut down
                        with self._inflight_lock:
                            self._arb_bg_refreshing[cache_key] = False
                ok, cached, age_s = True, swr_cached, swr_age

        if ok and isinstance(cached, dict):
            rows_sliced, tot_cands = _filter_and_slice(list(cached.get("_all_rows") or []))
            return {
                "observed_at_utc": cached["observed_at_utc"],
                "observed_at_ms": cached["observed_at_ms"],
                "cache_hit": True,
                "cache_age_s": round(age_s, 2),
                "cache_ttl_s": ttl_s,
                "hl_markets_count": cached["hl_markets_count"],
                "venues_ok": cached["venues_ok"],
                "venues_failed": cached["venues_failed"],
                "venues_stale": cached.get("venues_stale", {}),
                "price_mismatch_count": cached.get("price_mismatch_count", 0),
                "total_candidates": tot_cands,
                "rows": rows_sliced,
                "count": len(rows_sliced),
            }

        wall_now = float(now_s if now_s is not None else time.time())
        client = self._client()
        venue_fetchers = self._venue_fetchers()

        bundle_key = "arb_spreads:venues_bundle"
        # The two tables (Hyperliquid pairs, all pairs) share one read of the venues per ``ttl_s``: refreshed in turns
        # on their own 2s, they would double the Hyperliquid weight.
        bundle_ok, cached_bundle, _ = self._cache_get(bundle_key, ttl_s if background else eff_ttl, now_mono)
        if bundle_ok and isinstance(cached_bundle, dict):
            quotes_by_venue = {
                str(v_k): dict(v_q)
                for v_k, v_q in (cached_bundle.get("quotes_by_venue") or {}).items()
            }
            venues_ok = list(cached_bundle.get("venues_ok") or [])
            venues_failed = dict(cached_bundle.get("venues_failed") or {})
            venues_stale = dict(cached_bundle.get("venues_stale") or {})
            bundle_ts = float(cached_bundle.get("captured_mono") or 0.0)
            # Upgrade any previously failed/stale venue if a late-completing callback populated _venue_cache
            with self._cache_lock:
                vc_snap = dict(self._venue_cache)
            for v_name in venue_fetchers:
                hit = vc_snap.get(v_name)
                if hit is None:
                    continue
                hit_ts, hit_quotes = hit
                if hit_quotes and (
                    (v_name in venues_failed or v_name in venues_stale or not quotes_by_venue.get(v_name))
                    and (hit_ts >= bundle_ts or (now_mono - hit_ts) <= eff_ttl)
                ):
                    quotes_by_venue[v_name] = hit_quotes
                    venues_failed.pop(v_name, None)
                    venues_stale.pop(v_name, None)
                    if v_name not in venues_ok:
                        venues_ok.append(v_name)
        else:
            quotes_by_venue = {}
            venues_ok = []
            venues_failed = {}
            venues_stale = {}

            # Deduplicate per-venue in-flight futures so stalled upstream venues cannot pile up across polls.
            # Attach a completion callback that populates _venue_cache even if a venue finishes after arb_deadline_s.
            # Venues that recently timed out are refreshed asynchronously without blocking wait() for 4.5s.
            future_map: dict[Future[dict[str, cds.DexMarketQuote]], str] = {}
            cooldown_reasons: dict[str, str] = {}
            with self._inflight_lock:
                for v_name, fn in venue_fetchers.items():
                    skip_cooldown = (force and not background) or v_name == "hyperliquid"
                    slow_entry = None if skip_cooldown else self._venue_slow_until.get(v_name)
                    in_cooldown = slow_entry is not None and slow_entry[0] > now_mono
                    existing = self._inflight_venues.get(v_name)
                    if existing is not None and not existing.done():
                        if in_cooldown and slow_entry is not None:
                            cooldown_reasons[v_name] = slow_entry[1]
                        else:
                            future_map[existing] = v_name
                        continue
                    started_box: list[float] = []

                    def _timed_fetch(
                        fetch_fn: Callable[[httpx.Client], dict[str, cds.DexMarketQuote]] = fn,
                        box: list[float] = started_box,
                    ) -> dict[str, cds.DexMarketQuote]:
                        box.append(time.monotonic())
                        return fetch_fn(client)

                    fut = self._arb_pool.submit(_timed_fetch)
                    self._inflight_venues[v_name] = fut
                    self._venue_fetch_started[fut] = started_box

                    def _on_venue_done(
                        done_fut: Future[dict[str, cds.DexMarketQuote]],
                        name: str = v_name,
                    ) -> None:
                        with self._inflight_lock:
                            if self._inflight_venues.get(name) is done_fut:
                                self._inflight_venues.pop(name, None)
                            started = self._venue_fetch_started.pop(done_fut, None)
                        if done_fut.cancelled():
                            return
                        try:
                            late_quotes = done_fut.result()
                        except Exception:
                            return
                        if late_quotes:
                            fin_mono = time.monotonic()
                            # A fetch that outlasted the poll deadline proves the venue is still slow: only an
                            # answer within the deadline ends the cooldown early.
                            if started and fin_mono - started[0] <= self._arb_deadline_s:
                                with self._inflight_lock:
                                    self._venue_slow_until.pop(name, None)
                            with self._cache_lock:
                                prev_hit = self._venue_cache.get(name)
                                if prev_hit is None or fin_mono >= prev_hit[0]:
                                    self._venue_cache[name] = (fin_mono, late_quotes)

                    fut.add_done_callback(_on_venue_done)
                    if in_cooldown and slow_entry is not None:
                        cooldown_reasons[v_name] = slow_entry[1]
                    else:
                        future_map[fut] = v_name

            done_futs, not_done_futs = wait(future_map.keys(), timeout=self._arb_deadline_s)
            done_mono = time.monotonic()
            failed_reasons: dict[str, str] = dict(cooldown_reasons)
            for fut in done_futs:
                v_name = future_map[fut]
                try:
                    q_map = fut.result()
                    if q_map:
                        quotes_by_venue[v_name] = q_map
                        venues_ok.append(v_name)
                        with self._inflight_lock:
                            self._venue_slow_until.pop(v_name, None)
                        with self._cache_lock:
                            self._venue_cache[v_name] = (done_mono, q_map)
                    else:
                        failed_reasons[v_name] = "empty_response"
                except Exception as exc:
                    failed_reasons[v_name] = type(exc).__name__

            # Only a fetch that actually ran for at least half the poll budget and is still pending earns the 45s
            # slow-venue cooldown; futures still queued (or started late) behind a busy pool are not penalized.
            slow_run_s = 0.5 * self._arb_deadline_s
            for fut in not_done_futs:
                v_name = future_map[fut]
                failed_reasons[v_name] = "TimeoutError"
                if v_name != "hyperliquid" and self._injected_client is None:
                    with self._inflight_lock:
                        started = self._venue_fetch_started.get(fut)
                        started_mono = started[0] if started else None
                        if started_mono is not None and (done_mono - started_mono) >= slow_run_s:
                            self._venue_slow_until[v_name] = (done_mono + 45.0, "TimeoutError")

            for v_name, err_name in failed_reasons.items():
                with self._cache_lock:
                    stale_hit = self._venue_cache.get(v_name)
                if stale_hit is not None:
                    stale_ts, stale_quotes = stale_hit
                    stale_age = max(0.0, done_mono - stale_ts)
                    if stale_age <= 30.0 and stale_quotes:
                        quotes_by_venue[v_name] = stale_quotes
                        venues_stale[v_name] = round(stale_age, 1)
                        continue
                quotes_by_venue[v_name] = {}
                venues_failed[v_name] = err_name

            if quotes_by_venue.get("hyperliquid"):
                self._cache_put(
                    bundle_key,
                    {
                        "captured_mono": done_mono,
                        "quotes_by_venue": quotes_by_venue,
                        "venues_ok": list(venues_ok),
                        "venues_failed": dict(venues_failed),
                        "venues_stale": dict(venues_stale),
                    },
                    done_mono,
                )

        hl_quotes = quotes_by_venue.get("hyperliquid") or {}
        all_rows: list[dict[str, Any]] = []
        price_mismatch_count = 0
        venue_order = (
            "binance",
            "bybit",
            "okx",
            "gate",
            "bitget",
            "mexc",
            "kraken_futures",
            "deribit_usdc",
            "phemex",
            "lighter",
            "extended",
            "aster",
            "dydx",
            "paradex",
            "variational",
            "grvt",
        )

        for venue in venue_order:
            other_quotes = quotes_by_venue.get(venue) or {}
            if not other_quotes or not hl_quotes:
                continue
            rt_cost_bps = LIVE_ARB_RT_COST_BPS.get(venue, 15.0)
            v_label = VENUE_LABELS.get(venue, venue)
            v_type = VENUE_TYPES.get(venue, "DEX")

            for coin in set(hl_quotes.keys()) & set(other_quotes.keys()):
                h = hl_quotes[coin]
                o = other_quotes[coin]
                if not getattr(o, "interval_verified", True):
                    continue
                if h.mark_px <= 0 or o.mark_px <= 0:
                    continue
                # Guard against symbol collisions (e.g. different tokens sharing a ticker)
                if not cds.is_mark_price_parity_ok(h.mark_px, o.mark_px):
                    price_mismatch_count += 1
                    continue
                all_rows.append(
                    self._build_arb_row(
                        coin=coin,
                        q_a=h,
                        q_b=o,
                        leg_a_venue="hyperliquid",
                        leg_a_label="HL",
                        leg_a_type="DEX",
                        leg_b_venue=venue,
                        leg_b_label=v_label,
                        leg_b_type=v_type,
                        venue_key=venue,
                        venue_label=v_label,
                        venue_type=v_type,
                        rt_cost_bps=rt_cost_bps,
                    )
                )

        if include_cross_venue:
            for idx, v1 in enumerate(venue_order):
                q1_map = quotes_by_venue.get(v1) or {}
                if not q1_map:
                    continue
                l1 = VENUE_LABELS.get(v1, v1)
                t1 = VENUE_TYPES.get(v1, "DEX")
                for v2 in venue_order[idx + 1 :]:
                    q2_map = quotes_by_venue.get(v2) or {}
                    if not q2_map:
                        continue
                    l2 = VENUE_LABELS.get(v2, v2)
                    t2 = VENUE_TYPES.get(v2, "DEX")
                    rt_cost = max(LIVE_ARB_RT_COST_BPS.get(v1, 15.0), LIVE_ARB_RT_COST_BPS.get(v2, 15.0))
                    for coin in set(q1_map.keys()) & set(q2_map.keys()):
                        q1 = q1_map[coin]
                        q2 = q2_map[coin]
                        if (not getattr(q1, "interval_verified", True)) or (not getattr(q2, "interval_verified", True)):
                            continue
                        if q1.mark_px <= 0 or q2.mark_px <= 0:
                            continue
                        if abs(q1.funding_apr_pct - q2.funding_apr_pct) < 15.0:
                            continue
                        if not cds.is_mark_price_parity_ok(q1.mark_px, q2.mark_px):
                            price_mismatch_count += 1
                            continue
                        all_rows.append(
                            self._build_arb_row(
                                coin=coin,
                                q_a=q1,
                                q_b=q2,
                                leg_a_venue=v1,
                                leg_a_label=l1,
                                leg_a_type=t1,
                                leg_b_venue=v2,
                                leg_b_label=l2,
                                leg_b_type=t2,
                                venue_key=f"{v1}:{v2}",
                                venue_label=f"{l1} ↔ {l2}",
                                venue_type=f"{t1}×{t2}",
                                rt_cost_bps=rt_cost,
                            )
                        )

        all_rows.sort(key=lambda r: (-float(r["spread_apr_pct"]), -float(r["favorable_basis_bps"])))
        cache_payload: dict[str, Any] = {
            "observed_at_utc": _fmt_utc_sec(wall_now),
            "observed_at_ms": int(wall_now * 1000),
            "hl_markets_count": len(hl_quotes),
            "venues_ok": sorted(venues_ok),
            "venues_failed": venues_failed,
            "venues_stale": venues_stale,
            "price_mismatch_count": price_mismatch_count,
            "_all_rows": all_rows,
        }
        if hl_quotes:
            done_mono = time.monotonic()
            self._cache_put(cache_key, cache_payload, done_mono)
        sliced, tot_cands = _filter_and_slice(all_rows)
        return {
            "observed_at_utc": cache_payload["observed_at_utc"],
            "observed_at_ms": cache_payload["observed_at_ms"],
            "cache_hit": False,
            "cache_age_s": 0.0,
            "cache_ttl_s": ttl_s,
            "hl_markets_count": cache_payload["hl_markets_count"],
            "venues_ok": cache_payload["venues_ok"],
            "venues_failed": cache_payload["venues_failed"],
            "venues_stale": cache_payload["venues_stale"],
            "price_mismatch_count": cache_payload["price_mismatch_count"],
            "total_candidates": tot_cands,
            "rows": sliced,
            "count": len(sliced),
        }

    def get_live_arb_depth(
        self,
        coin: str,
        venue: str,
        *,
        clip_usd: float = 10_000.0,
        short_hl: bool = True,
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch L2 orderbooks for HL vs target venue OR cross-venue ``v1:v2`` and evaluate multi-clip executable basis (2s TTL).

        Raw L2 orderbooks are cached per ``(coin, venue)`` separately from ``clip_usd`` so varying clip
        sizes share one singleflight/book cache entry and never evict ``arb_spreads`` or ``meta`` keys.
        """
        clean_coin = str(coin).strip()
        clean_venue = str(venue).strip().lower()
        raw_clip = float(clip_usd)
        if not math.isfinite(raw_clip) or raw_clip <= 0.0:
            raise ValueError("clip_usd must be a finite positive number")
        eff_clip = round(raw_clip, 2)
        book_key = f"{clean_coin}:{clean_venue}"

        eff_ttl = 0.0 if force else 2.0
        ok, book_bundle = self._depth_book_cache_get(book_key, eff_ttl, time.monotonic())
        if not ok or not isinstance(book_bundle, dict):
            book_bundle = self._singleflight(
                f"arb_depth_book:{book_key}",
                lambda: self._fetch_depth_book_bundle(clean_coin, clean_venue, force=force, now_s=now_s),
            )
        return self._evaluate_depth_clips(
            clean_coin,
            clean_venue,
            book_bundle,
            eff_clip=eff_clip,
            short_hl=bool(short_hl),
        )

    def _fetch_depth_book_bundle(
        self,
        clean_coin: str,
        clean_venue: str,
        *,
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        book_key = f"{clean_coin}:{clean_venue}"
        eff_ttl = 0.0 if force else 2.0
        ok, cached = self._depth_book_cache_get(book_key, eff_ttl, time.monotonic())
        if ok and isinstance(cached, dict):
            return cached

        client = self._client()
        venue_fetchers = self._venue_fetchers()
        if ":" in clean_venue:
            parts = [p.strip() for p in clean_venue.split(":")]
            if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1]:
                raise MarketNotFoundError(f"Unsupported venue pair for depth check: {clean_venue}")
            leg_a_venue, leg_b_venue = parts[0], parts[1]
            if leg_a_venue not in venue_fetchers or leg_b_venue not in venue_fetchers:
                raise MarketNotFoundError(f"Unsupported venue pair for depth check: {clean_venue}")
            leg_a_label = VENUE_LABELS.get(leg_a_venue, leg_a_venue)
            leg_b_label = VENUE_LABELS.get(leg_b_venue, leg_b_venue)
            venue_label = f"{leg_a_label} ↔ {leg_b_label}"
            taker_rt_bps = max(
                LIVE_ARB_RT_COST_BPS.get(leg_a_venue, 15.0),
                LIVE_ARB_RT_COST_BPS.get(leg_b_venue, 15.0),
            )
        else:
            if clean_venue not in venue_fetchers or clean_venue == "hyperliquid":
                raise MarketNotFoundError(f"Unsupported venue for depth check: {clean_venue}")
            leg_a_venue, leg_b_venue = "hyperliquid", clean_venue
            leg_a_label = "HL"
            leg_b_label = VENUE_LABELS.get(clean_venue, clean_venue)
            venue_label = leg_b_label
            taker_rt_bps = LIVE_ARB_RT_COST_BPS.get(clean_venue, 15.0)

        def _get_venue_quotes(v_name: str) -> dict[str, cds.DexMarketQuote]:
            with self._cache_lock:
                hit = self._venue_cache.get(v_name)
            if hit is not None and (time.monotonic() - hit[0]) <= 30.0 and hit[1]:
                return hit[1]
            q_map = venue_fetchers[v_name](client) or {}
            if q_map:
                done_v_mono = time.monotonic()
                with self._cache_lock:
                    self._venue_cache[v_name] = (done_v_mono, q_map)
            return q_map

        fut_qa = self._arb_pool.submit(_get_venue_quotes, leg_a_venue)
        fut_qb = self._arb_pool.submit(_get_venue_quotes, leg_b_venue)
        q_a_map = fut_qa.result(timeout=self._arb_deadline_s)
        q_b_map = fut_qb.result(timeout=self._arb_deadline_s)
        q_a = q_a_map.get(clean_coin)
        q_b = q_b_map.get(clean_coin)
        if q_a is None or q_b is None or min(q_a.mark_px, q_b.mark_px) <= 0.0:
            raise MarketNotFoundError(f"Market {clean_coin} not found on {leg_a_venue} and {leg_b_venue}")

        def _fetch_leg_book(
            v_name: str, q_obj: cds.DexMarketQuote
        ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            if v_name in cex.ALL_CEX_VENUES:
                return cex.fetch_cex_l2_book(client, v_name, q_obj.raw_symbol, hl_coin=clean_coin)
            return cds.fetch_dex_l2_book(client, v_name, q_obj.raw_symbol)

        fut_a = self._arb_pool.submit(_fetch_leg_book, leg_a_venue, q_a)
        fut_b = self._arb_pool.submit(_fetch_leg_book, leg_b_venue, q_b)
        a_bids, a_asks = fut_a.result(timeout=self._arb_deadline_s)
        b_bids, b_asks = fut_b.result(timeout=self._arb_deadline_s)

        wall_now = float(now_s if now_s is not None else time.time())
        bundle: dict[str, Any] = {
            "leg_a_venue": leg_a_venue,
            "leg_b_venue": leg_b_venue,
            "leg_a_label": leg_a_label,
            "leg_b_label": leg_b_label,
            "venue_label": venue_label,
            "taker_rt_bps": taker_rt_bps,
            "q_a": q_a,
            "q_b": q_b,
            "a_bids": a_bids,
            "a_asks": a_asks,
            "b_bids": b_bids,
            "b_asks": b_asks,
            "observed_at_utc": _fmt_utc_sec(wall_now),
        }
        self._depth_book_cache_put(book_key, bundle, time.monotonic())
        return bundle

    @staticmethod
    def _evaluate_depth_clips(
        clean_coin: str,
        clean_venue: str,
        bundle: dict[str, Any],
        *,
        eff_clip: float,
        short_hl: bool,
    ) -> dict[str, Any]:
        leg_a_venue = bundle["leg_a_venue"]
        leg_b_venue = bundle["leg_b_venue"]
        leg_a_label = bundle["leg_a_label"]
        leg_b_label = bundle["leg_b_label"]
        venue_label = bundle["venue_label"]
        taker_rt_bps = bundle["taker_rt_bps"]
        q_a = bundle["q_a"]
        q_b = bundle["q_b"]
        a_bids, a_asks = bundle["a_bids"], bundle["a_asks"]
        b_bids, b_asks = bundle["b_bids"], bundle["b_asks"]

        short_a = bool(short_hl)
        book_mid_basis_bps = cds.compute_book_mid_basis_bps(
            a_bids, a_asks, b_bids, b_asks, short_hl=short_a
        )
        if short_a:
            mark_basis_bps = round((q_a.mark_px - q_b.mark_px) / q_b.mark_px * 1e4, 2)
            direction = f"Short {leg_a_label} / Long {leg_b_label}"
        else:
            mark_basis_bps = round((q_b.mark_px - q_a.mark_px) / q_a.mark_px * 1e4, 2)
            direction = f"Long {leg_a_label} / Short {leg_b_label}"

        leg_a_spread_apr = round(q_a.funding_apr_pct, 2)
        leg_b_spread_apr = round(q_b.funding_apr_pct, 2)
        if short_a:
            dir_spread_apr = q_a.funding_apr_pct - q_b.funding_apr_pct
            hourly_spread_bps = (q_a.funding_rate_h - q_b.funding_rate_h) * 1e4
        else:
            dir_spread_apr = q_b.funding_apr_pct - q_a.funding_apr_pct
            hourly_spread_bps = (q_b.funding_rate_h - q_a.funding_rate_h) * 1e4
        spread_apr = round(dir_spread_apr, 2)
        maker_rt_bps = round(max(0.0, taker_rt_bps - 4.0), 2)

        clip_sizes = sorted({5_000.0, eff_clip, 25_000.0, 50_000.0})
        clips: list[dict[str, Any]] = []
        for c_usd in clip_sizes:
            exec_bps, l2_slip_bps, full_fill_ok = cds.compute_executable_cross_dex_entry_bps(
                a_bids,
                a_asks,
                b_bids,
                b_asks,
                short_hl=short_a,
                clip_usd=c_usd,
            )
            credited_bps = round(cds.credited_entry_basis_bps(exec_bps, mark_basis_bps), 2)
            # Beyond the depth of the book the basis is that of the filled part: no payback for the whole clip.
            if hourly_spread_bps > 1e-9 and full_fill_ok:
                mk_h = max(0.0, maker_rt_bps - credited_bps) / hourly_spread_bps
                tk_h = max(0.0, taker_rt_bps - credited_bps) / hourly_spread_bps
                net_payback_maker_h = round(mk_h, 1) if mk_h < 9999.0 else None
                net_payback_taker_h = round(tk_h, 1) if tk_h < 9999.0 else None
            else:
                net_payback_maker_h = None
                net_payback_taker_h = None
            clips.append(
                {
                    "clip_usd": c_usd,
                    "exec_basis_bps": exec_bps,
                    "l2_slip_bps": l2_slip_bps,
                    "full_fill_ok": full_fill_ok,
                    "credited_basis_bps": credited_bps,
                    "net_payback_maker_h": net_payback_maker_h,
                    "net_payback_taker_h": net_payback_taker_h,
                }
            )

        return {
            "coin": clean_coin,
            "venue": clean_venue,
            "venue_label": venue_label,
            "leg_a_venue": leg_a_venue,
            "leg_a_label": leg_a_label,
            "leg_b_venue": leg_b_venue,
            "leg_b_label": leg_b_label,
            "direction": direction,
            "short_hl": short_a,
            "clip_usd": eff_clip,
            "observed_at_utc": bundle["observed_at_utc"],
            "book_mid_basis_bps": book_mid_basis_bps,
            "mark_basis_bps": mark_basis_bps,
            "hl_spread_apr_pct": leg_a_spread_apr,
            "venue_spread_apr_pct": leg_b_spread_apr,
            "leg_a_spread_apr_pct": leg_a_spread_apr,
            "leg_b_spread_apr_pct": leg_b_spread_apr,
            "spread_apr_pct": spread_apr,
            "maker_rt_bps": maker_rt_bps,
            "taker_rt_bps": taker_rt_bps,
            "clips": clips,
        }

    def get_live_arb_history(
        self,
        coin: str,
        venue: str,
        *,
        short_hl: bool = True,
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch 7-day price basis & realized funding spread history for a live arb pair (120s TTL).

        Concurrent identical requests share one upstream computation (singleflight).
        """
        sf_key = f"arb_history:{str(coin).strip()}:{str(venue).strip().lower()}:{int(bool(short_hl))}"
        return self._singleflight(
            sf_key,
            lambda: self._fetch_live_arb_history(coin, venue, short_hl=short_hl, force=force, now_s=now_s),
        )

    def _fetch_live_arb_history(
        self,
        coin: str,
        venue: str,
        *,
        short_hl: bool = True,
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        now_mono = time.monotonic()
        clean_coin = str(coin).strip()
        clean_venue = str(venue).strip().lower()
        cache_key = f"arb_history:{clean_coin}:{clean_venue}:{int(bool(short_hl))}"
        eff_ttl = 2.0 if force else 120.0
        ok, cached, _ = self._cache_get(cache_key, eff_ttl, now_mono)
        if ok and isinstance(cached, dict):
            return cached

        venue_fetchers = self._venue_fetchers()

        if ":" in clean_venue:
            parts = clean_venue.split(":")
            if len(parts) != 2 or parts[0] == parts[1]:
                raise MarketNotFoundError(f"Unsupported venue pair for spread history: {clean_venue}")
            leg_a_venue, leg_b_venue = parts[0], parts[1]
            if leg_a_venue not in venue_fetchers or leg_b_venue not in venue_fetchers:
                raise MarketNotFoundError(f"Unsupported venue pair for spread history: {clean_venue}")
            leg_a_label = VENUE_LABELS.get(leg_a_venue, leg_a_venue)
            leg_b_label = VENUE_LABELS.get(leg_b_venue, leg_b_venue)
        else:
            if clean_venue not in venue_fetchers or clean_venue == "hyperliquid":
                raise MarketNotFoundError(f"Unsupported venue for spread history: {clean_venue}")
            leg_a_venue, leg_b_venue = "hyperliquid", clean_venue
            leg_a_label = "HL"
            leg_b_label = VENUE_LABELS.get(clean_venue, clean_venue)

        client = self._client()

        def _get_venue_quotes(v_name: str) -> dict[str, cds.DexMarketQuote]:
            with self._cache_lock:
                hit = self._venue_cache.get(v_name)
            if hit is not None and (time.monotonic() - hit[0]) <= 60.0 and hit[1]:
                return hit[1]
            q_map = venue_fetchers[v_name](client) or {}
            if q_map:
                done_v_mono = time.monotonic()
                with self._cache_lock:
                    self._venue_cache[v_name] = (done_v_mono, q_map)
            return q_map

        fut_a = self._arb_pool.submit(_get_venue_quotes, leg_a_venue)
        fut_b = self._arb_pool.submit(_get_venue_quotes, leg_b_venue)
        q_a_map = fut_a.result(timeout=self._arb_deadline_s)
        q_b_map = fut_b.result(timeout=self._arb_deadline_s)
        q_a = q_a_map.get(clean_coin)
        q_b = q_b_map.get(clean_coin)
        if q_a is None or q_b is None:
            raise MarketNotFoundError(f"Market {clean_coin} not found on {leg_a_venue} and {leg_b_venue}")

        wall_now = float(now_s if now_s is not None else time.time())
        live_ticks = self._get_live_ticks(clean_coin, clean_venue, bool(short_hl))
        result = arb_hist.build_live_arb_history_payload(
            coin=clean_coin,
            venue_key=clean_venue,
            leg_a_venue=leg_a_venue,
            leg_a_label=leg_a_label,
            leg_a_quote=q_a,
            leg_b_venue=leg_b_venue,
            leg_b_label=leg_b_label,
            leg_b_quote=q_b,
            short_a=bool(short_hl),
            live_ticks=live_ticks,
            now_ms=int(wall_now * 1000),
        )
        done_mono = time.monotonic()
        if weight_exceeded(result.get("warnings")):
            ok, older, _ = self._cache_get(cache_key, 3600.0, done_mono)
            if ok and isinstance(older, dict):
                return older
            raise HyperliquidWeightExceeded("live arb history")
        self._cache_put(cache_key, result, done_mono)
        return result
