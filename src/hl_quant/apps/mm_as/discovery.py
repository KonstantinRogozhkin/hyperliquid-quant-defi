"""Discovery and ranking of MM target coins (HIP-3 Growth Mode markets and mid-liquidity alts)."""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Mapping, Sequence

import httpx

from hl_quant.alpha.mm.quoting import _DEFAULT_COMPRESSED_MAJORS
from hl_quant.domain.instruments import HIP3_GROWTH_MAKER_FEE_BPS
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)

DEFAULT_MM_RETARGET_COINS: tuple[str, ...] = (
    "xyz:NVDA",
    "xyz:TSLA",
    "PENDLE",
    "ENA",
    "WIF",
)
_DEFAULT_COMPRESSED_HIP3_INDICES: tuple[str, ...] = ("SP500", "XYZ100", "USTECH", "US500")


def _fetch_l2_bbo_spread_bps(client: Any, coin: str, *, info_url: str) -> float | None:
    """Fetch top-of-book L2 BBO spread in bps (returns None if unavailable/malformed)."""
    try:
        resp = client.post(info_url, json={"type": "l2Book", "coin": coin})
        if getattr(resp, "status_code", 0) != 200:
            return None
        doc = resp.json()
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    levels = doc.get("levels")
    if not isinstance(levels, list) or len(levels) < 2:
        return None
    bids, asks = levels[0], levels[1]
    if not (isinstance(bids, list) and isinstance(asks, list) and bids and asks):
        return None
    try:
        best_bid = float(bids[0]["px"] if isinstance(bids[0], dict) else bids[0][0])
        best_ask = float(asks[0]["px"] if isinstance(asks[0], dict) else asks[0][0])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if not (math.isfinite(best_bid) and math.isfinite(best_ask) and best_bid > 0.0 and best_ask > best_bid):
        return None
    mid = 0.5 * (best_bid + best_ask)
    return ((best_ask - best_bid) / mid) * 1e4


def _mm_universe_score_key(
    coin: str,
    *,
    book_spread_bps: float | None,
    day_vol_usd: float,
    only_isolated: bool = False,
    tkan_ic_by_coin: Mapping[str, float] | None = None,
    as_min_half_spread_by_coin: Mapping[str, float] | None = None,
    book_spread_by_coin: Mapping[str, float] | None = None,
) -> tuple[int, int, float, int, float]:
    """Rank MM candidates by T-KAN +5s IC and book-vs-calibrated spread margin."""
    ic = float((tkan_ic_by_coin or {}).get(coin, 0.0) or 0.0)
    if not math.isfinite(ic):
        ic = 0.0
    as_min_half = float((as_min_half_spread_by_coin or {}).get(coin, 0.0) or 0.0)
    if not math.isfinite(as_min_half):
        as_min_half = 0.0
    eff_sp = book_spread_bps
    if eff_sp is None and book_spread_by_coin is not None:
        eff_sp = book_spread_by_coin.get(coin)
    book_half = 0.5 * float(eff_sp) if (eff_sp is not None and math.isfinite(float(eff_sp))) else 0.0
    margin_bps = book_half - as_min_half
    pos_ic_tier = 2 if ic > 0.05 else (1 if ic >= 0.03 else (0 if ic >= 0.0 else -1))
    pos_margin_tier = 1 if margin_bps >= 0.0 else 0
    composite = ic * 50.0 + margin_bps
    return (pos_ic_tier, pos_margin_tier, composite, 0 if only_isolated else 1, float(day_vol_usd))


def discover_mm_target_coins(
    client: httpx.Client | None = None,
    *,
    include_hip3_growth: bool = True,
    include_mid_liq_alts: bool = True,
    min_book_spread_bps: float = 5.0,
    hip3_min_book_spread_bps: float | None = None,
    min_day_vol_usd: float = 100_000.0,
    max_coins: int = 8,
    info_url: str = "https://api.hyperliquid.xyz/info",
    excluded_coins: tuple[str, ...] = _DEFAULT_COMPRESSED_MAJORS,
    hip3_markets: Sequence[Any] | None = None,
    tkan_ic_by_coin: Mapping[str, float] | None = None,
    as_min_half_spread_by_coin: Mapping[str, float] | None = None,
    book_spread_by_coin: Mapping[str, float] | None = None,
    sigma_1s_by_coin: Mapping[str, float] | None = None,
    maker_fee_by_coin: Mapping[str, float] | None = None,
    min_spread_to_vol_ratio: float | None = None,
    min_tkan_ic: float | None = None,
    r2_fit_by_coin: Mapping[str, float] | None = None,
    min_r2_ok: float = 0.5,
    adverse_fill_share_by_coin: Mapping[str, float] | None = None,
    max_adverse_fill_share: float = 0.62,
    toxic_coins: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Discover HIP-3 Growth Mode (0.30 bps maker) + mid-liq alt MM targets excluding compressed majors."""
    limit = max(0, int(max_coins))
    if limit == 0:
        return ()
    excluded = {c.strip().upper() for c in excluded_coins if c.strip()}
    if toxic_coins is not None:
        excluded |= {str(c).strip().upper() for c in toxic_coins if str(c).strip()}
    hip3_excluded = excluded | (
        set(_DEFAULT_COMPRESSED_HIP3_INDICES) if hip3_min_book_spread_bps is not None else set()
    )
    use_alpha_scoring = (
        tkan_ic_by_coin is not None
        or as_min_half_spread_by_coin is not None
        or sigma_1s_by_coin is not None
        or min_spread_to_vol_ratio is not None
        or min_tkan_ic is not None
        or r2_fit_by_coin is not None
    )

    def _passes_v4_quality_gates(sym: str, eff_full_sp_bps: float | None) -> bool:
        if adverse_fill_share_by_coin is not None and sym in adverse_fill_share_by_coin:
            try:
                adv_v = float(adverse_fill_share_by_coin[sym])
            except (TypeError, ValueError):
                adv_v = 0.0
            if math.isfinite(adv_v) and adv_v > float(max_adverse_fill_share):
                return False
        if r2_fit_by_coin is not None and sym in r2_fit_by_coin:
            raw_r2 = r2_fit_by_coin[sym]
            try:
                r2_v = float(raw_r2) if raw_r2 is not None else float("nan")
            except (TypeError, ValueError):
                r2_v = float("nan")
            if not math.isfinite(r2_v) or r2_v < float(min_r2_ok):
                return False
        if min_tkan_ic is not None and tkan_ic_by_coin is not None and sym in tkan_ic_by_coin:
            ic_v = float(tkan_ic_by_coin[sym])
            if math.isfinite(ic_v) and ic_v < float(min_tkan_ic):
                return False
        if min_spread_to_vol_ratio is not None and sigma_1s_by_coin is not None and sym in sigma_1s_by_coin:
            sig_v = float(sigma_1s_by_coin[sym])
            sp_v = eff_full_sp_bps if eff_full_sp_bps is not None else (book_spread_by_coin or {}).get(sym)
            if sp_v is not None and math.isfinite(float(sp_v)) and math.isfinite(sig_v) and sig_v > 0.0:
                coin_fee = (
                    float(maker_fee_by_coin[sym])
                    if (maker_fee_by_coin is not None and sym in maker_fee_by_coin)
                    else (HIP3_GROWTH_MAKER_FEE_BPS if ":" in sym else 1.5)
                )
                stv = (0.5 * float(sp_v) - coin_fee) / max(sig_v, 0.10)
                if stv < float(min_spread_to_vol_ratio):
                    return False
        return True

    def _fallback() -> tuple[str, ...]:
        fb: list[str] = []
        for c in DEFAULT_MM_RETARGET_COINS:
            is_hip3 = ":" in c
            base = c.split(":", 1)[-1].upper()
            if c.upper() in excluded or base in excluded:
                continue
            if is_hip3 and (c.upper() in hip3_excluded or base in hip3_excluded):
                continue
            if is_hip3 and not include_hip3_growth:
                continue
            if not is_hip3 and not include_mid_liq_alts:
                continue
            if not _passes_v4_quality_gates(c, (book_spread_by_coin or {}).get(c)):
                continue
            fb.append(c)
        if fb:
            if use_alpha_scoring:
                fb.sort(
                    key=lambda sym: _mm_universe_score_key(
                        sym,
                        book_spread_bps=(book_spread_by_coin or {}).get(sym),
                        day_vol_usd=0.0,
                        tkan_ic_by_coin=tkan_ic_by_coin,
                        as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                        book_spread_by_coin=book_spread_by_coin,
                    ),
                    reverse=True,
                )
            return tuple(fb[:limit])
        return ()

    if client is None:
        return _fallback()

    hip3_candidates: list[str] = []
    alt_candidates: list[str] = []
    scored_pool: list[tuple[tuple[int, int, float, int, float], str]] = []

    if include_hip3_growth:
        try:
            min_vol = max(0.0, float(min_day_vol_usd))
            if hip3_markets is not None:
                markets = [m for m in hip3_markets if float(getattr(m, "day_vol_usd", 0.0)) >= min_vol]
            else:
                from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

                _, markets = fetch_hip3_builders_and_markets(
                    client,
                    info_url=info_url,
                    min_day_vol_usd=min_vol,
                )
            gm_markets = [
                m
                for m in markets
                if m.growth_mode
                and m.full_symbol.upper() not in hip3_excluded
                and m.base_symbol.upper() not in hip3_excluded
            ]
            gm_markets.sort(key=lambda m: (not m.only_isolated, m.day_vol_usd), reverse=True)
            if hip3_min_book_spread_bps is not None:
                min_hip3_sp = float(hip3_min_book_spread_bps)
                for m in gm_markets[: max(limit * 4, 24)]:
                    bbo_sp = _fetch_l2_bbo_spread_bps(client, m.full_symbol, info_url=info_url)
                    if bbo_sp is not None and bbo_sp > min_hip3_sp and _passes_v4_quality_gates(m.full_symbol, bbo_sp):
                        if m.full_symbol not in hip3_candidates:
                            hip3_candidates.append(m.full_symbol)
                            if use_alpha_scoring:
                                scored_pool.append(
                                    (
                                        _mm_universe_score_key(
                                            m.full_symbol,
                                            book_spread_bps=bbo_sp,
                                            day_vol_usd=float(getattr(m, "day_vol_usd", 0.0) or 0.0),
                                            only_isolated=bool(getattr(m, "only_isolated", False)),
                                            tkan_ic_by_coin=tkan_ic_by_coin,
                                            as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                            book_spread_by_coin=book_spread_by_coin,
                                        ),
                                        m.full_symbol,
                                    )
                                )
                            if not use_alpha_scoring and len(hip3_candidates) >= limit:
                                break
            else:
                for m in gm_markets:
                    if not _passes_v4_quality_gates(m.full_symbol, None):
                        continue
                    if m.full_symbol not in hip3_candidates:
                        hip3_candidates.append(m.full_symbol)
                        if use_alpha_scoring:
                            scored_pool.append(
                                (
                                    _mm_universe_score_key(
                                        m.full_symbol,
                                        book_spread_bps=None,
                                        day_vol_usd=float(getattr(m, "day_vol_usd", 0.0) or 0.0),
                                        only_isolated=bool(getattr(m, "only_isolated", False)),
                                        tkan_ic_by_coin=tkan_ic_by_coin,
                                        as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                        book_spread_by_coin=book_spread_by_coin,
                                    ),
                                    m.full_symbol,
                                )
                            )
        except Exception as exc:
            # Intentional broad catch: best-effort universe discovery must not abort the MM tick.
            logger.warning("mm_universe_hip3_discovery_failed: %s", safe_exc_summary(exc))

    if include_mid_liq_alts:
        try:
            from hl_quant.cross_dex_scanner import fetch_hyperliquid_quotes

            quotes = fetch_hyperliquid_quotes(client, info_url=info_url)
            pre_alts = [
                q
                for q in quotes.values()
                if q.coin.upper() not in excluded
                and q.raw_symbol.upper() not in excluded
                and q.day_vol_usd >= max(0.0, float(min_day_vol_usd))
            ]
            pre_alts.sort(key=lambda q: q.day_vol_usd, reverse=True)
            scored_alts: list[tuple[float, float, str]] = []
            for q in pre_alts[: max(limit * 4, 24)]:
                bbo_sp = _fetch_l2_bbo_spread_bps(client, q.raw_symbol, info_url=info_url)
                eff_sp = bbo_sp if bbo_sp is not None else q.spread_bps
                if eff_sp is not None and eff_sp > float(min_book_spread_bps) and _passes_v4_quality_gates(q.raw_symbol, float(eff_sp)):
                    scored_alts.append((q.day_vol_usd, float(eff_sp), q.raw_symbol))
                    if use_alpha_scoring:
                        scored_pool.append(
                            (
                                _mm_universe_score_key(
                                    q.raw_symbol,
                                    book_spread_bps=float(eff_sp),
                                    day_vol_usd=float(q.day_vol_usd),
                                    tkan_ic_by_coin=tkan_ic_by_coin,
                                    as_min_half_spread_by_coin=as_min_half_spread_by_coin,
                                    book_spread_by_coin=book_spread_by_coin,
                                ),
                                q.raw_symbol,
                            )
                        )
            scored_alts.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, raw_sym in scored_alts:
                if raw_sym not in alt_candidates:
                    alt_candidates.append(raw_sym)
        except Exception as exc:
            # Intentional broad catch: best-effort universe discovery must not abort the MM tick.
            logger.warning("mm_universe_alt_discovery_failed: %s", safe_exc_summary(exc))

    if use_alpha_scoring and scored_pool:
        scored_pool.sort(key=lambda item: item[0], reverse=True)
        ranked_out: list[str] = []
        seen_ranked: set[str] = set()
        for _, sym in scored_pool:
            if sym not in seen_ranked:
                seen_ranked.add(sym)
                ranked_out.append(sym)
                if len(ranked_out) >= limit:
                    break
        if ranked_out:
            return tuple(ranked_out)

    combined: list[str] = []
    seen: set[str] = set()
    i = 0
    while len(combined) < limit and (i < len(hip3_candidates) or i < len(alt_candidates)):
        if i < len(hip3_candidates):
            sym = hip3_candidates[i]
            if sym not in seen:
                seen.add(sym)
                combined.append(sym)
                if len(combined) >= limit:
                    break
        if i < len(alt_candidates):
            sym = alt_candidates[i]
            if sym not in seen:
                seen.add(sym)
                combined.append(sym)
        i += 1

    if not combined:
        return _fallback()
    return tuple(combined[:limit])
