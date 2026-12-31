"""Live market inputs of the micro-alpha CLI tick: read-only HyperCore ``/info`` calls and the shared market data bus.

Every fetch is best effort: a failure leaves its map empty or shorter, the tick then fails closed on the missing
input, and ``note_degraded`` counts it. The helpers call each other through this module, so tests stub them with
``tests.micro_alpha_patching.patch_micro_alpha``.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant import hl_liquidation_and_funding_alpha as lfa
from hl_quant import hl_spot_perp_arb as sparb
from hl_quant.apps.micro_alpha.snapshot import default_snapshot_candidates
from hl_quant.apps.micro_alpha.volatility import compute_beta_and_residual_vol_18m_bps
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
_API_NAMES: dict[str, str] = {}  # ledger key (upper case) -> listed name: the API is case-sensitive (``kPEPE``)


def _fetch_live_hl_market_context() -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Fetch live HyperCore markPx, hourly funding (bps), OI ($), and impactPxs spread (bps) via metaAndAssetCtxs.

    Note: ``impactPxs`` reflects $50k-$100k market impact width (5-10x wider than L1 BBO) and is kept as a
    diagnostic/fallback metric rather than treated directly as top-of-book L1 BBO spread.
    """
    marks: dict[str, float] = {}
    funding_bps: dict[str, float] = {}
    oi_usd: dict[str, float] = {}
    impact_spread_bps: dict[str, float] = {}
    try:
        with make_client(timeout=8.0, retries=2) as client:
            resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
            if resp.status_code == 200 and isinstance(resp.json(), list) and len(resp.json()) >= 2:
                meta, ctxs = resp.json()[0], resp.json()[1]
                for u, ctx in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
                    if not isinstance(u, dict) or not isinstance(ctx, dict) or u.get("isDelisted"):
                        continue
                    coin = str(u.get("name") or "").strip().upper()
                    if not coin:
                        continue
                    _API_NAMES[coin] = str(u["name"]).strip()
                    mk = 0.0
                    try:
                        mk = float(ctx.get("markPx") or 0.0)
                        if mk > 0.0:
                            marks[coin] = mk
                    except (TypeError, ValueError) as exc:
                        note_degraded(__name__, "mark_px", exc)
                    try:
                        if ctx.get("funding") is not None:
                            fh = float(ctx["funding"])
                            funding_bps[coin] = fh * 1e4
                    except (TypeError, ValueError) as exc:
                        note_degraded(__name__, "funding", exc)
                    try:
                        raw_oi = float(ctx.get("openInterest") or 0.0)
                        if raw_oi > 0.0 and mk > 0.0:
                            oi_usd[coin] = raw_oi * mk
                    except (TypeError, ValueError) as exc:
                        note_degraded(__name__, "open_interest", exc)
                    try:
                        imp = ctx.get("impactPxs")
                        if isinstance(imp, list) and len(imp) >= 2 and mk > 0.0:
                            ib, ia = float(imp[0] or 0.0), float(imp[1] or 0.0)
                            if ib > 0.0 and ia >= ib:
                                impact_spread_bps[coin] = round((ia - ib) / mk * 1e4, 2)
                    except (TypeError, ValueError) as exc:
                        note_degraded(__name__, "impact_px", exc)
                if marks:
                    return marks, funding_bps, oi_usd, impact_spread_bps

            resp_mids = client.post(HL_INFO_URL, json={"type": "allMids"})
            if resp_mids.status_code == 200 and isinstance(resp_mids.json(), dict):
                for k, v in resp_mids.json().items():
                    try:
                        fv = float(v)
                        if fv > 0.0:
                            marks[str(k).strip().upper()] = fv
                    except (TypeError, ValueError) as exc:
                        note_degraded(__name__, "mid_px", exc)
                        continue
    except Exception as exc:
        note_degraded(__name__, "market_context", exc)
    return marks, funding_bps, oi_usd, impact_spread_bps


def _extract_l1_bbo_spread_bps_from_l2_book(payload: Any) -> float | None:
    """Compute real L1 top-of-book spread (bps) from a Hyperliquid ``l2Book`` JSON payload."""
    if not isinstance(payload, dict):
        return None
    levels = payload.get("levels")
    if not isinstance(levels, (list, tuple)) or len(levels) < 2:
        return None
    bids, asks = levels[0], levels[1]
    if not isinstance(bids, list) or not isinstance(asks, list) or not bids or not asks:
        return None
    try:
        top_bid = bids[0]
        top_ask = asks[0]
        bb = float(top_bid["px"] if isinstance(top_bid, dict) else top_bid[0])
        ba = float(top_ask["px"] if isinstance(top_ask, dict) else top_ask[0])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if not (math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba >= bb):
        return None
    mid = 0.5 * (bb + ba)
    if mid <= 0.0:
        return None
    return round(((ba - bb) / mid) * 1e4, 2)


def _load_bus_l1_bbo_spreads(
    data_root: Path,
    *,
    now_ms: int | None = None,
    max_age_ms: int = 120_000,
) -> dict[str, float]:
    """Read fresh zero-network L1 BBO spreads (bps) from ``hl_market_data_bus/snapshot.json``."""
    out: dict[str, float] = {}
    try:
        from hl_quant.data.market_data_bus import SharedMarketSnapshotStore, default_market_snapshot_path

        snap = SharedMarketSnapshotStore(default_market_snapshot_path(data_root)).read_latest(
            max_age_ms=max_age_ms,
            now_ms=now_ms,
        )
        if snap is None:
            return out
        for raw_coin, bbo_tup in (snap.bbo_by_coin or {}).items():
            coin = str(raw_coin or "").strip().upper()
            if not coin or not isinstance(bbo_tup, (tuple, list)) or len(bbo_tup) < 2:
                continue
            try:
                bb, ba = float(bbo_tup[0]), float(bbo_tup[1])
            except (TypeError, ValueError) as exc:
                note_degraded(__name__, "bus_bbo", exc)
                continue
            if math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba >= bb:
                mid = 0.5 * (bb + ba)
                out[coin] = round(((ba - bb) / mid) * 1e4, 2)
        for raw_coin, bk in (snap.books_by_coin or {}).items():
            coin = str(raw_coin or "").strip().upper()
            if not coin or coin in out:
                continue
            sp = float(getattr(bk, "spread_bps", float("nan")))
            if math.isfinite(sp) and sp >= 0.0:
                out[coin] = round(sp, 2)
    except Exception:
        return out
    return out


def _resolve_live_l1_bbo_spreads(
    *,
    data_root: Path,
    live_funding_bps: dict[str, float],
    live_oi_usd: dict[str, float],
    impact_spread_bps: dict[str, float],
    cand_coins: list[str] | set[str] | None = None,
    now_ms: int | None = None,
    min_abs_apr_pct: float = 50.0,
    allow_network_l2: bool = True,
    max_l2_fetches: int = 12,
    bus_max_age_ms: int = 120_000,
    l2_timeout_sec: float = 2.5,
    l2_budget_sec: float = 5.0,
    http_client: httpx.Client | None = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, Any]]:
    """Resolve real L1 BBO spread (bps) for top funding candidates.

    Resolution order:
    1. Fresh local ``hl_market_data_bus/snapshot.json`` (zero network).
    2. Capped Hyperliquid ``l2Book`` REST calls for qualifying candidates missing from the bus.
    3. Explicit ``impact_fallback`` from ``metaAndAssetCtxs.impactPxs`` only when L1 BBO is unavailable.
    """
    resolved_bbo: dict[str, float] = {}
    bbo_source: dict[str, str] = {}
    l2_books: dict[str, Any] = {}

    bus_spreads = _load_bus_l1_bbo_spreads(
        data_root,
        now_ms=now_ms,
        max_age_ms=bus_max_age_ms,
    )
    for coin, sp in bus_spreads.items():
        resolved_bbo[coin] = sp
        bbo_source[coin] = "market_data_bus"

    if allow_network_l2 and live_funding_bps and max_l2_fetches > 0:
        eff_apr_floor = 50.0 if float(min_abs_apr_pct) <= 0.0 else min(50.0, max(15.0, float(min_abs_apr_pct)))
        cand_set = {str(c or "").strip().upper() for c in (cand_coins or ()) if str(c or "").strip()}
        ranked_missing: list[tuple[float, float, str]] = []
        for raw_coin, f_bps in live_funding_bps.items():
            coin = str(raw_coin or "").strip().upper()
            if not coin or coin in resolved_bbo:
                continue
            abs_apr = abs(float(f_bps) * 87.6)
            if abs_apr >= eff_apr_floor or coin in cand_set:
                ranked_missing.append((abs_apr, float(live_oi_usd.get(coin, 0.0)), coin))
        ranked_missing.sort(key=lambda item: (-item[0], -item[1], item[2]))
        fetch_coins = [c for _apr, _oi, c in ranked_missing[: max(1, int(max_l2_fetches))]]
        if fetch_coins:
            deadline = time.monotonic() + max(0.5, float(l2_budget_sec))
            own_client = http_client is None
            try:
                client = http_client if http_client is not None else make_client(timeout=max(0.5, float(l2_timeout_sec)))
                try:
                    for coin in fetch_coins:
                        if time.monotonic() >= deadline:
                            break
                        try:
                            resp = client.post(
                                HL_INFO_URL,
                                json={"type": "l2Book", "coin": _API_NAMES.get(coin, coin)},
                            )
                            if resp.status_code != 200:
                                continue
                            payload = resp.json()
                            l1_sp = _extract_l1_bbo_spread_bps_from_l2_book(payload)
                            if l1_sp is not None:
                                resolved_bbo[coin] = l1_sp
                                bbo_source[coin] = "l2_book"
                                l2_books[coin] = payload
                        except Exception as exc:
                            note_degraded(__name__, "l2_book", exc)
                            continue
                finally:
                    if own_client:
                        client.close()
            except Exception as exc:
                note_degraded(__name__, "l2_books", exc)

    for raw_coin, raw_imp in (impact_spread_bps or {}).items():
        coin = str(raw_coin or "").strip().upper()
        if not coin or coin in resolved_bbo:
            continue
        try:
            imp_v = float(raw_imp)
        except (TypeError, ValueError) as exc:
            note_degraded(__name__, "impact_spread", exc)
            continue
        if math.isfinite(imp_v) and imp_v >= 0.0:
            resolved_bbo[coin] = round(imp_v, 2)
            bbo_source[coin] = "impact_fallback"

    return resolved_bbo, bbo_source, l2_books


def _fetch_live_hl_marks_and_funding() -> tuple[dict[str, float], dict[str, float]]:
    """Fetch live HyperCore markPx and hourly funding (bps) via metaAndAssetCtxs, with allMids mark-only fallback."""
    marks, funding_bps, _oi, _sp = _fetch_live_hl_market_context()
    return marks, funding_bps


def _fetch_live_settlement_micro_rows(
    live_marks: dict[str, float],
    live_funding_bps: dict[str, float],
    live_oi_usd: dict[str, float],
    *,
    now_ms: int,
    min_abs_apr_pct: float,
    min_oi_usd: float,
    min_pos_apr_pct: float = 0.0,
    round_trip_maker_bps: float = 3.0,
    max_coins: int = 20,
    lookback_hours: int = 36,
    budget_sec: float = 10.0,
) -> list[dict[str, Any]]:
    """Run causal live :00 settlement microstructure scan on top qualifying HyperCore coins every hour."""
    if not live_funding_bps or not live_marks:
        return []
    ranked: list[tuple[float, str, float, float, float]] = []
    eff_min_apr = max(25.0, float(min_abs_apr_pct))
    eff_min_pos_apr = (
        max(15.0, min(eff_min_apr, float(min_pos_apr_pct)))
        if float(min_pos_apr_pct) > 0.0
        else eff_min_apr
    )
    for coin, f_bps in live_funding_bps.items():
        apr_signed = float(f_bps) * 87.6
        apr_abs = abs(apr_signed)
        req_apr = eff_min_pos_apr if apr_signed > 0.0 else eff_min_apr
        oi = float(live_oi_usd.get(coin, 0.0))
        mk = float(live_marks.get(coin, 0.0))
        if apr_abs >= req_apr and oi >= max(0.0, float(min_oi_usd)) and mk > 0.0:
            ranked.append((apr_abs, coin, float(f_bps) / 1e4, mk, oi))
    if not ranked:
        return []
    ranked.sort(key=lambda item: -item[0])
    start_ms = now_ms - max(12, int(lookback_hours)) * 3_600_000
    deadline = time.monotonic() + max(2.0, float(budget_sec))
    out: list[dict[str, Any]] = []
    try:
        with make_client(timeout=4.5) as client:
            for _apr_abs, coin, fund_h, mk, oi in ranked[: max(1, int(max_coins))]:
                if time.monotonic() >= deadline:
                    break
                try:
                    c_resp = client.post(
                        HL_INFO_URL,
                        json={
                            "type": "candleSnapshot",
                            "req": {"coin": _API_NAMES.get(coin, coin), "interval": "1m", "startTime": start_ms, "endTime": now_ms},
                        },
                    )
                    if c_resp.status_code != 200 or not isinstance(c_resp.json(), list):
                        continue
                    candles_1m = c_resp.json()
                    f_resp = client.post(
                        HL_INFO_URL,
                        json={"type": "fundingHistory", "coin": _API_NAMES.get(coin, coin), "startTime": start_ms, "endTime": now_ms},
                    )
                    if f_resp.status_code != 200 or not isinstance(f_resp.json(), list):
                        continue
                    f_hist = lfa.parse_funding_history(f_resp.json())
                    if not f_hist:
                        continue
                    row = lfa.compute_hourly_settlement_microstructure(
                        candles_1m,
                        coin=coin,
                        mark_px=mk,
                        open_interest_usd=oi,
                        funding_hourly=fund_h,
                        round_trip_maker_bps=round_trip_maker_bps,
                        funding_history=f_hist,
                        require_prior_hour=True,
                    )
                    if row is not None and row.settlements_measured >= 3:
                        row_d = asdict(row)
                        row_d["round_trip_maker_bps"] = float(round_trip_maker_bps)
                        out.append(row_d)
                except Exception as exc:
                    note_degraded(__name__, "settlement_scan", exc)
                    continue
    except Exception:
        return out
    return out


def _fetch_settled_funding_bps_for_open_positions(
    state_dir: Path,
    now_ms: int,
    default_hedge_coin: str = "BTC",
) -> dict[str, float]:
    """Sum realized HyperCore ``fundingHistory`` rates (in bps) settled after entry (stamped a few ms past ``:00``)."""
    state_path = state_dir / "state.json"
    if not state_path.is_file():
        return {}
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw_spos = st.get("settlement_positions") if isinstance(st, dict) else None
    if not isinstance(raw_spos, dict) or not raw_spos:
        return {}
    coins_by_start_ms: dict[int, set[str]] = {}
    now_hour = now_ms // 3_600_000
    for coin_k, spos in raw_spos.items():
        if not isinstance(spos, dict):
            continue
        opened_ms = int(spos.get("opened_ms") or 0)
        if opened_ms <= 0 or now_hour <= (opened_ms // 3_600_000):
            continue
        c_u = str(spos.get("coin") or coin_k).strip().upper()
        if c_u:
            coins_by_start_ms.setdefault(opened_ms + 1, set()).add(c_u)
        if bool(spos.get("beta_hedged", False)):
            h_u = str(spos.get("hedge_coin") or default_hedge_coin).strip().upper()
            if h_u:
                coins_by_start_ms.setdefault(opened_ms + 1, set()).add(h_u)
    if not coins_by_start_ms:
        return {}
    settled_bps: dict[str, float] = {}
    try:
        with make_client(timeout=8.0, retries=2) as client:
            for start_ms, coins in coins_by_start_ms.items():
                rates = sparb.fetch_settled_funding_sum(client, {_API_NAMES.get(c, c) for c in coins}, start_ms, now_ms)
                settled_bps.update({str(c).strip().upper(): float(rate) * 1e4 for c, rate in rates.items()})
    except Exception as exc:
        note_degraded(__name__, "settled_funding", exc)
    return settled_bps


def _extract_snapshot_coins(state_dir: Path, snapshot_path: Path | None) -> list[str]:
    candidates = [snapshot_path] if snapshot_path is not None else list(default_snapshot_candidates(state_dir))
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                rows = (doc.get("funding_micro") or doc.get("funding_micro_alpha")) if isinstance(doc, dict) else None
                if isinstance(rows, list):
                    coins = [str(r.get("coin") or "").strip().upper() for r in rows if isinstance(r, dict)]
                    return sorted({c for c in coins if c})
            except Exception as exc:
                note_degraded(__name__, "snapshot_coins", exc)
                continue
    return []


def _fetch_candle_returns(client: httpx.Client, coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
    resp = client.post(
        HL_INFO_URL,
        json={"type": "candleSnapshot", "req": {"coin": _API_NAMES.get(coin, coin), "interval": "1h", "startTime": start_ms, "endTime": end_ms}},
    )
    if resp.status_code != 200 or not isinstance(resp.json(), list):
        return {}
    closes: list[tuple[int, float]] = []
    for bar in resp.json():
        if not isinstance(bar, dict):
            continue
        try:
            t_ms = int(bar.get("t") or 0)
            c_px = float(bar.get("c") or 0.0)
        except (TypeError, ValueError) as exc:
            note_degraded(__name__, "candle", exc)
            continue
        if t_ms > 0 and c_px > 0.0:
            closes.append((t_ms, c_px))
    closes.sort(key=lambda x: x[0])
    rets: dict[int, float] = {}
    for i in range(1, len(closes)):
        prev_c = closes[i - 1][1]
        if prev_c > 0.0:
            rets[closes[i][0]] = (closes[i][1] - prev_c) / prev_c
    return rets


def _fetch_live_betas(
    coins: list[str],
    *,
    now_ms: int,
    hedge_coin: str = "BTC",
    lookback_hours: int = 168,
    out_residual_vol_18m_bps: dict[str, float] | None = None,
    hedged: bool = True,
) -> dict[str, float]:
    """Compute empirical 24h/7d hourly return betas (and optional 18m exposure vol bps) vs ``hedge_coin``."""
    if not coins:
        return {}
    betas: dict[str, float] = {}
    rvols_local: dict[str, float] = {}
    start_ms = now_ms - max(24, lookback_hours) * 3_600_000
    h_u = hedge_coin.strip().upper() or "BTC"
    try:
        with make_client(timeout=5.0, retries=2) as client:
            hedge_rets_cache: dict[str, dict[int, float]] = {}
            if hedged:
                hedge_rets_cache[h_u] = _fetch_candle_returns(client, h_u, start_ms, now_ms)
                if "BTC" in coins and "ETH" not in hedge_rets_cache:
                    hedge_rets_cache["ETH"] = _fetch_candle_returns(client, "ETH", start_ms, now_ms)

            for coin in coins:
                target_h = "ETH" if coin == "BTC" else h_u
                h_rets = hedge_rets_cache.get(target_h) or {}
                if hedged and len(h_rets) < 24:
                    continue
                if hedged and coin == target_h:
                    betas[coin] = 1.0
                    continue
                try:
                    c_rets = _fetch_candle_returns(client, coin, start_ms, now_ms)
                except Exception as exc:
                    note_degraded(__name__, "candle_returns", exc)
                    continue
                beta_v, vol_18m_bps = compute_beta_and_residual_vol_18m_bps(
                    c_rets,
                    h_rets,
                    bar_minutes=60.0,
                    horizon_minutes=18.0,
                    min_samples=24,
                    hedged=hedged,
                )
                if beta_v is not None:
                    betas[coin] = beta_v
                if vol_18m_bps is not None and vol_18m_bps > 0.0 and ((not hedged) or (coin in betas)):
                    rvols_local[coin] = vol_18m_bps
    except Exception:
        return {}
    if out_residual_vol_18m_bps is not None:
        out_residual_vol_18m_bps.update(rvols_local)
    return betas


def _fetch_resting_bounce_candle_ranges(
    state_dir: Path,
    *,
    now_ms: int,
    max_lookback_minutes: int = 60,
) -> dict[str, tuple[float, float]]:
    """Fetch 1m candle high/low ranges for coins with resting or open H2 bounce orders."""
    state_path = state_dir / "state.json"
    if not state_path.is_file():
        return {}
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(st, dict):
        return {}
    raw_pos = st.get("positions")
    if not isinstance(raw_pos, dict) or not raw_pos:
        return {}
    last_tick_ms = int(st.get("last_tick_ms") or 0)
    watch_coins: list[tuple[str, int]] = []
    for k, p in raw_pos.items():
        if not isinstance(p, dict):
            continue
        status = str(p.get("status") or "")
        if status not in {"resting_alo", "open"}:
            continue
        coin = str(p.get("coin") or k).strip()
        if not coin:
            continue
        opened_ms = int(p.get("opened_ms") or 0)
        filled_ms = int(p.get("filled_ms") or 0)
        anchor_ms = filled_ms if (status == "open" and filled_ms > 0) else opened_ms
        start_ms = max(last_tick_ms, anchor_ms, now_ms - max(5, int(max_lookback_minutes)) * 60_000)
        if start_ms < now_ms:
            watch_coins.append((coin, start_ms))
    if not watch_coins:
        return {}
    out: dict[str, tuple[float, float]] = {}
    try:
        with make_client(timeout=8.0, retries=2) as client:
            for coin, start_ms in watch_coins:
                try:
                    resp = client.post(
                        HL_INFO_URL,
                        json={
                            "type": "candleSnapshot",
                            "req": {"coin": _API_NAMES.get(coin.upper(), coin), "interval": "1m", "startTime": start_ms, "endTime": now_ms},
                        },
                    )
                    if resp.status_code != 200:
                        continue
                    rows = resp.json()
                    if not isinstance(rows, list) or not rows:
                        continue
                    lows: list[float] = []
                    highs: list[float] = []
                    strict_after_start = (now_ms - start_ms) >= 60_000
                    for bar in rows:
                        if not isinstance(bar, dict):
                            continue
                        bar_t = int(bar.get("t") or 0)
                        if strict_after_start and bar_t > 0 and bar_t < start_ms:
                            continue
                        lo_v = float(bar.get("l") or 0.0)
                        hi_v = float(bar.get("h") or 0.0)
                        if math.isfinite(lo_v) and math.isfinite(hi_v) and lo_v > 0.0 and hi_v >= lo_v:
                            lows.append(lo_v)
                            highs.append(hi_v)
                    if lows and highs:
                        out[coin.upper()] = (min(lows), max(highs))
                except Exception as exc:
                    note_degraded(__name__, "bounce_candles", exc)
                    continue
    except Exception:
        return {}
    return out
