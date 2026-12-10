#!/usr/bin/env python3
"""Run one read-only Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce) tick."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_liquidation_and_funding_alpha as lfa  # noqa: E402
from hl_quant import hl_micro_alpha_paper as mapaper  # noqa: E402
from hl_quant import hl_payback as pb  # noqa: E402
from hl_quant import hl_spot_perp_arb as sparb  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = v.strip().strip('"').strip("'")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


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
        with httpx.Client(timeout=8.0) as client:
            resp = client.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"})
            if resp.status_code == 200 and isinstance(resp.json(), list) and len(resp.json()) >= 2:
                meta, ctxs = resp.json()[0], resp.json()[1]
                for u, ctx in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
                    if not isinstance(u, dict) or not isinstance(ctx, dict) or u.get("isDelisted"):
                        continue
                    coin = str(u.get("name") or "").strip().upper()
                    if not coin:
                        continue
                    mk = 0.0
                    try:
                        mk = float(ctx.get("markPx") or 0.0)
                        if mk > 0.0:
                            marks[coin] = mk
                    except (TypeError, ValueError):
                        pass
                    try:
                        if ctx.get("funding") is not None:
                            fh = float(ctx["funding"])
                            funding_bps[coin] = fh * 1e4
                    except (TypeError, ValueError):
                        pass
                    try:
                        raw_oi = float(ctx.get("openInterest") or 0.0)
                        if raw_oi > 0.0 and mk > 0.0:
                            oi_usd[coin] = raw_oi * mk
                    except (TypeError, ValueError):
                        pass
                    try:
                        imp = ctx.get("impactPxs")
                        if isinstance(imp, list) and len(imp) >= 2 and mk > 0.0:
                            ib, ia = float(imp[0] or 0.0), float(imp[1] or 0.0)
                            if ib > 0.0 and ia >= ib:
                                impact_spread_bps[coin] = round((ia - ib) / mk * 1e4, 2)
                    except (TypeError, ValueError):
                        pass
                if marks:
                    return marks, funding_bps, oi_usd, impact_spread_bps

            resp_mids = client.post("https://api.hyperliquid.xyz/info", json={"type": "allMids"})
            if resp_mids.status_code == 200 and isinstance(resp_mids.json(), dict):
                for k, v in resp_mids.json().items():
                    try:
                        fv = float(v)
                        if fv > 0.0:
                            marks[str(k).strip().upper()] = fv
                    except (TypeError, ValueError):
                        continue
    except Exception:
        pass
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
        from hl_quant.data.market_data_bus import (
            SharedMarketSnapshotStore,
            default_market_snapshot_path,
        )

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
            except (TypeError, ValueError):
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
                client = http_client if http_client is not None else httpx.Client(timeout=max(0.5, float(l2_timeout_sec)))
                try:
                    for coin in fetch_coins:
                        if time.monotonic() >= deadline:
                            break
                        try:
                            resp = client.post(
                                "https://api.hyperliquid.xyz/info",
                                json={"type": "l2Book", "coin": coin},
                            )
                            if resp.status_code != 200:
                                continue
                            payload = resp.json()
                            l1_sp = _extract_l1_bbo_spread_bps_from_l2_book(payload)
                            if l1_sp is not None:
                                resolved_bbo[coin] = l1_sp
                                bbo_source[coin] = "l2_book"
                                l2_books[coin] = payload
                        except Exception:
                            continue
                finally:
                    if own_client:
                        client.close()
            except Exception:
                pass

    for raw_coin, raw_imp in (impact_spread_bps or {}).items():
        coin = str(raw_coin or "").strip().upper()
        if not coin or coin in resolved_bbo:
            continue
        try:
            imp_v = float(raw_imp)
        except (TypeError, ValueError):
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
    max_coins: int = 8,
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
        with httpx.Client(timeout=4.5) as client:
            for _apr_abs, coin, fund_h, mk, oi in ranked[: max(1, int(max_coins))]:
                if time.monotonic() >= deadline:
                    break
                try:
                    c_resp = client.post(
                        "https://api.hyperliquid.xyz/info",
                        json={
                            "type": "candleSnapshot",
                            "req": {"coin": coin, "interval": "1m", "startTime": start_ms, "endTime": now_ms},
                        },
                    )
                    if c_resp.status_code != 200 or not isinstance(c_resp.json(), list):
                        continue
                    candles_1m = c_resp.json()
                    f_resp = client.post(
                        "https://api.hyperliquid.xyz/info",
                        json={"type": "fundingHistory", "coin": coin, "startTime": start_ms, "endTime": now_ms},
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
                except Exception:
                    continue
    except Exception:
        return out
    return out


def _fetch_settled_funding_bps_for_open_positions(
    state_dir: Path,
    now_ms: int,
    default_hedge_coin: str = "BTC",
) -> dict[str, float]:
    """Fetch realized HyperCore ``fundingHistory`` rate sums (in bps) across crossed ``:00`` boundaries."""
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
        start_bucket_ms = ((opened_ms // 3_600_000) * 3_600_000) + 1
        c_u = str(spos.get("coin") or coin_k).strip().upper()
        if c_u:
            coins_by_start_ms.setdefault(start_bucket_ms, set()).add(c_u)
        if bool(spos.get("beta_hedged", False)):
            h_u = str(spos.get("hedge_coin") or default_hedge_coin).strip().upper()
            if h_u:
                coins_by_start_ms.setdefault(start_bucket_ms, set()).add(h_u)
    if not coins_by_start_ms:
        return {}
    settled_bps: dict[str, float] = {}
    try:
        with httpx.Client(timeout=8.0) as client:
            for start_ms, coins in coins_by_start_ms.items():
                rates = sparb.fetch_settled_funding_sum(client, sorted(coins), start_ms, now_ms)
                for c_sym, rate_dec in rates.items():
                    settled_bps[str(c_sym).strip().upper()] = float(rate_dec) * 1e4
    except Exception:
        pass
    return settled_bps


def _extract_snapshot_coins(state_dir: Path, snapshot_path: Path | None) -> list[str]:
    candidates = [snapshot_path] if snapshot_path is not None else list(mapaper.default_snapshot_candidates(state_dir))
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                rows = (doc.get("funding_micro") or doc.get("funding_micro_alpha")) if isinstance(doc, dict) else None
                if isinstance(rows, list):
                    coins = [str(r.get("coin") or "").strip().upper() for r in rows if isinstance(r, dict)]
                    return sorted({c for c in coins if c})
            except Exception:
                continue
    return []


def _fetch_candle_returns(client: httpx.Client, coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
    resp = client.post(
        "https://api.hyperliquid.xyz/info",
        json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": end_ms}},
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
        except (TypeError, ValueError):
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
        with httpx.Client(timeout=5.0) as client:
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
                except Exception:
                    continue
                beta_v, vol_18m_bps = mapaper.compute_beta_and_residual_vol_18m_bps(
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
        with httpx.Client(timeout=8.0) as client:
            for coin, start_ms in watch_coins:
                try:
                    resp = client.post(
                        "https://api.hyperliquid.xyz/info",
                        json={
                            "type": "candleSnapshot",
                            "req": {"coin": coin, "interval": "1m", "startTime": start_ms, "endTime": now_ms},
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
                except Exception:
                    continue
    except Exception:
        return {}
    return out


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_micro_alpha_paper", help="Append-only paper ledger directory"),
    snapshot_path: Path | None = typer.Option(None, help="Optional hl_liq_funding/latest.json or snapshot.json path"),
    max_slots: int = typer.Option(6, help="Max concurrent H2 bounce orders / settlement slots"),
    settlement_slot_notional_usd: float = typer.Option(4_000.0, help="Per-slot notional USD for :00 settlement capture"),
    settlement_min_oi_usd: float = typer.Option(10_000_000.0, help="Min OI ($) for :00 settlement capture"),
    settlement_min_capture_1m_bps: float = typer.Option(5.0, help="Min 1m net capture (bps) for :00 settlement"),
    settlement_min_capture_5m_bps: float = typer.Option(5.0, help="Min 5m net capture (bps) for :00 settlement"),
    settlement_min_abs_apr_pct: float = typer.Option(50.0, help="Min |funding APR| (%) for Maker ALO pre-settlement capture"),
    settlement_min_pos_apr_pct: float = typer.Option(0.0, help="Asymmetric lower min positive funding APR (%) for short-perp :00 capture (0 = use settlement_min_abs_apr_pct)"),
    settlement_use_maker_alo: bool = typer.Option(True, "--maker-alo/--taker", help="Use Maker ALO limit entry assumption for :00 settlement"),
    h2_min_wall_usd: float = typer.Option(25_000_000.0, help="Min liquidation wall ($) within max distance of mark"),
    h2_max_wall_dist_pct: float = typer.Option(5.0, help="Max liquidation wall distance (% of mark) for H2 bounce"),
    onchain_snapshot_path: Path | None = typer.Option(None, help="Optional hl_onchain_events/latest_snapshot.json path for fresh 15m H2 walls"),
    settlement_max_hold_minutes: float = typer.Option(25.0, help="Hard timeout (<=30m) for :00 settlement holds (:56:30 -> :15:00)"),
    settlement_post_hour_max_minutes: float = typer.Option(20.0, help="Max post-:00 minutes (10-20m) allowed before mandatory settlement exit"),
    settlement_min_post_hour_close_minutes: float = typer.Option(10.0, help="Min post-:00 minutes before auto-closing :00 settlement position"),
    min_tick_interval_ms: int = typer.Option(120_000, help="Minimum sub-hourly spacing (ms) between :56:30 entry and :15:00 exit ticks"),
    enforce_settlement_entry_window: bool = typer.Option(True, "--enforce-entry-window/--no-enforce-entry-window", help="Restrict :00 settlement opens strictly to pre-settlement UTC :54:00..:59:45"),
    settlement_beta_hedge: bool = typer.Option(True, "--beta-hedge/--no-beta-hedge", help="Hedge :00 settlement directional beta via BTC/ETH perp (fail-closed)"),
    settlement_enable_residual_vol_sizing: bool = typer.Option(
        True,
        "--residual-vol-sizing/--no-residual-vol-sizing",
        help="Scale :00 settlement notional inversely to 18m hedged residual volatility vs BTC/ETH",
    ),
    settlement_target_residual_vol_18m_bps: float = typer.Option(
        35.0,
        help="Target 18m hedged residual volatility (bps) receiving 1.0x settlement slot size",
    ),
    settlement_min_vol_scale: float = typer.Option(0.25, help="Lower clamp for inverse residual-vol settlement sizing"),
    settlement_max_vol_scale: float = typer.Option(1.0, help="Upper clamp for inverse residual-vol settlement sizing"),
    settlement_min_snr: float = typer.Option(
        0.15,
        help="Minimum SNR (expected_net_capture_bps / residual_vol_18m_bps) required to open :00 settlement",
    ),
    settlement_fail_closed_missing_residual_vol: bool = typer.Option(
        True,
        "--fail-closed-missing-rvol/--allow-missing-rvol",
        help="Reject :00 settlement entries lacking 24h empirical residual volatility when SNR gate is active",
    ),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Override Tier-0 USDC reserve sweep APR (%) on idle cash (None = resolve live benchmark)"),
    reserve_sweep_enabled: bool = typer.Option(True, "--reserve-sweep/--no-reserve-sweep", help="Sweep unallocated cash into Tier-0 reserve yield every tick"),
    margin_buffer_share: float = typer.Option(0.04, help="Operational hot-cash margin buffer share retained before Tier-0 sweep"),
    settlement_tier2_min_oi_usd: float = typer.Option(5_000_000.0, help="Tier-2 mid-cap OI floor ($) sized at reduced slot scale & stricter SNR"),
    settlement_tier2_slot_scale: float = typer.Option(0.45, help="Slot notional scale for Tier-2 ($5M-$10M OI) settlement trades"),
    settlement_tier2_min_snr: float = typer.Option(0.18, help="Minimum SNR required for Tier-2 mid-cap settlement trades"),
    settlement_tier2_max_spread_bps: float = typer.Option(10.0, help="Max impact/BBO spread (bps) for Tier-2 mid-cap settlement trades"),
    enable_oi_scaled_clip_gate: bool = typer.Option(
        False,
        "--oi-scaled-clip-gate/--no-oi-scaled-clip-gate",
        help="Opt-in: lower :00 settlement OI floor to $1.5M, cap clip <= 0.25% OI, and enforce BBO/L2 slip <= 5 bps",
    ),
    enable_adaptive_l2_clip: bool = typer.Option(
        True,
        "--adaptive-l2-clip/--no-adaptive-l2-clip",
        help="Dynamically scale :00 settlement clip to max notional under 5.0 bps L2 VWAP slippage",
    ),
    min_adaptive_clip_usd: float = typer.Option(
        500.0,
        help="Minimum USD notional floor ($500) for adaptive L2 clip downsizing",
    ),
    min_adaptive_clip_scale: float = typer.Option(
        0.08,
        help="Minimum fraction of full slot clip for adaptive L2 downsizing",
    ),
    settlement_oi_scaled_min_oi_usd: float = typer.Option(1_500_000.0, help="Min OI ($) when clip-scaled OI gate is enabled"),
    settlement_max_clip_oi_share: float = typer.Option(0.0025, help="Max clip notional as share of coin OI when clip-scaled OI gate is enabled"),
    settlement_oi_scaled_max_slippage_bps: float = typer.Option(5.0, help="Max BBO/L2 slippage (bps) when clip-scaled OI gate is enabled"),
    enable_economic_spread_gate: bool = typer.Option(
        True,
        "--economic-spread-gate/--no-economic-spread-gate",
        help="Enforce universal BBO/impact spread cap & EV hurdle (|funding| >= mult*(spread + RT cost)) on both Tier-1 and Tier-2",
    ),
    settlement_max_spread_bps: float = typer.Option(25.0, help="Hard upper BBO/impact spread cap (bps) under universal economic spread gate"),
    settlement_spread_ev_mult: float = typer.Option(2.0, help="Required |hourly funding| / (spread + RT cost) EV multiple under economic spread gate"),
    settlement_wide_spread_scale_bps: float = typer.Option(10.0, help="Scale slot size when live spread exceeds N bps"),
    settlement_wide_spread_slot_scale: float = typer.Option(0.50, help="Slot scale factor for wide-spread (10..25 bps) entries"),
    enable_live_settlement_scan: bool = typer.Option(True, "--live-settlement-scan/--no-live-settlement-scan", help="Run causal live hourly :00 settlement microstructure scan on top HyperCore coins during pre-settlement window"),
    settlement_alo_rt_cost_bps: float = typer.Option(0.0, help="Maker ALO round-trip cost bps (e.g. 1.75)"),
    settlement_min_net_funding_bps: float = typer.Option(0.0, help="Min net funding bps above RT cost for :00 settlement"),
    settlement_stop_loss_rvol_mult: float = typer.Option(0.0, help="Dynamic stop-loss multiplier on 18m residual vol"),
    losing_coin_cooldown_hours: float = typer.Option(
        4.0,
        "--losing-coin-cooldown-hours",
        help="Per-coin cooldown (hours) after a losing :00 settlement close",
    ),
    settlement_short_positive_funding_only: bool = typer.Option(
        False,
        "--settlement-short-positive-funding-only/--allow-negative-funding-settlement",
        help="Restrict :00 settlement entries strictly to SHORT on positive funding (eliminates negative-expectancy LONG drag)",
    ),
    h2_bounce_enabled: bool = typer.Option(
        True,
        "--h2-bounce-enabled/--no-h2-bounce-enabled",
        help="Enable placing new H2 liquidation-wall passive bounce limit orders (disable to keep H2 strictly as MM shield)",
    ),
    exit_only: bool = typer.Option(False, "--exit-only", help="Manage open orders/positions without new entries"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
) -> None:
    _load_dotenv(ROOT / ".env")
    eff_max_hold_min = min(30.0, max(1.0, float(settlement_max_hold_minutes)))
    eff_post_hour_max_min = min(20.0, max(1.0, float(settlement_post_hour_max_minutes)))
    eff_tier0_apr = (
        float(idle_cash_lending_apr_pct)
        if idle_cash_lending_apr_pct is not None
        else float(pb.resolve_live_reserve_benchmark_apr(state_dir.parent, default_tier0_apr_pct=10.42)[0])
    )
    cfg = mapaper.MicroAlphaPaperConfig(
        max_slots=max_slots,
        settlement_slot_notional_usd=settlement_slot_notional_usd,
        settlement_min_oi_usd=settlement_min_oi_usd,
        settlement_min_capture_1m_bps=settlement_min_capture_1m_bps,
        settlement_min_capture_5m_bps=settlement_min_capture_5m_bps,
        settlement_min_abs_apr_pct=settlement_min_abs_apr_pct,
        settlement_min_pos_apr_pct=settlement_min_pos_apr_pct,
        settlement_use_maker_alo=settlement_use_maker_alo,
        settlement_max_hold_minutes=eff_max_hold_min,
        settlement_post_hour_max_minutes=eff_post_hour_max_min,
        settlement_min_post_hour_close_minutes=settlement_min_post_hour_close_minutes,
        min_tick_interval_ms=min_tick_interval_ms,
        enforce_settlement_entry_window=enforce_settlement_entry_window,
        settlement_beta_hedge=settlement_beta_hedge,
        settlement_enable_residual_vol_sizing=settlement_enable_residual_vol_sizing,
        settlement_target_residual_vol_18m_bps=settlement_target_residual_vol_18m_bps,
        settlement_min_vol_scale=settlement_min_vol_scale,
        settlement_max_vol_scale=settlement_max_vol_scale,
        settlement_min_snr=settlement_min_snr,
        settlement_fail_closed_missing_residual_vol=settlement_fail_closed_missing_residual_vol,
        h2_min_wall_usd=h2_min_wall_usd,
        h2_max_wall_dist_pct=h2_max_wall_dist_pct,
        idle_cash_lending_apr_pct=round(max(0.0, eff_tier0_apr), 4),
        reserve_sweep_enabled=reserve_sweep_enabled,
        use_live_reserve_benchmark=(idle_cash_lending_apr_pct is None),
        margin_buffer_share=margin_buffer_share,
        settlement_tier2_min_oi_usd=settlement_tier2_min_oi_usd,
        settlement_tier2_slot_scale=settlement_tier2_slot_scale,
        settlement_tier2_min_snr=settlement_tier2_min_snr,
        settlement_tier2_max_spread_bps=settlement_tier2_max_spread_bps,
        enable_oi_scaled_clip_gate=enable_oi_scaled_clip_gate,
        enable_adaptive_l2_clip=bool(enable_adaptive_l2_clip),
        min_adaptive_clip_usd=max(50.0, float(min_adaptive_clip_usd)),
        min_adaptive_clip_scale=max(0.05, min(1.0, float(min_adaptive_clip_scale))),
        settlement_oi_scaled_min_oi_usd=max(0.0, float(settlement_oi_scaled_min_oi_usd)),
        settlement_max_clip_oi_share=max(0.0, float(settlement_max_clip_oi_share)),
        settlement_oi_scaled_max_slippage_bps=max(0.0, float(settlement_oi_scaled_max_slippage_bps)),
        enable_economic_spread_gate=bool(enable_economic_spread_gate),
        settlement_max_spread_bps=max(0.0, float(settlement_max_spread_bps)),
        settlement_spread_ev_mult=max(0.0, float(settlement_spread_ev_mult)),
        settlement_wide_spread_scale_bps=max(0.0, float(settlement_wide_spread_scale_bps)),
        settlement_wide_spread_slot_scale=max(0.10, min(1.0, float(settlement_wide_spread_slot_scale))),
        settlement_alo_rt_cost_bps=settlement_alo_rt_cost_bps,
        settlement_min_net_funding_bps=settlement_min_net_funding_bps,
        settlement_stop_loss_rvol_mult=settlement_stop_loss_rvol_mult,
        losing_coin_cooldown_hours=losing_coin_cooldown_hours,
        settlement_short_positive_funding_only=settlement_short_positive_funding_only,
        h2_bounce_enabled=h2_bounce_enabled,
    )
    now_ms = int(time.time() * 1000)
    live_marks, live_funding_bps, live_oi_usd, live_impact_spread_bps = _fetch_live_hl_market_context()
    settled_funding_bps = _fetch_settled_funding_bps_for_open_positions(
        state_dir,
        now_ms=now_ms,
        default_hedge_coin=cfg.settlement_hedge_coin,
    )
    dt_utc = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    sec_in_hour = dt_utc.minute * 60 + dt_utc.second
    in_entry_window = (not cfg.enforce_settlement_entry_window) or (
        cfg.settlement_entry_window_start_sec <= sec_in_hour <= cfg.settlement_entry_window_end_sec
    )
    eff_min_oi_scan = (
        cfg.settlement_tier2_min_oi_usd
        if (0.0 < cfg.settlement_tier2_min_oi_usd < cfg.settlement_min_oi_usd)
        else cfg.settlement_min_oi_usd
    )
    if cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_min_oi_usd > 0.0:
        eff_min_oi_scan = min(eff_min_oi_scan, float(cfg.settlement_oi_scaled_min_oi_usd))
    live_micro_rows: list[dict[str, Any]] = []
    if enable_live_settlement_scan and not exit_only and in_entry_window:
        live_micro_rows = _fetch_live_settlement_micro_rows(
            live_marks,
            live_funding_bps,
            live_oi_usd,
            now_ms=now_ms,
            min_abs_apr_pct=cfg.settlement_min_abs_apr_pct,
            min_pos_apr_pct=cfg.settlement_min_pos_apr_pct,
            min_oi_usd=eff_min_oi_scan,
            round_trip_maker_bps=cfg.effective_settlement_rt_cost_bps,
        )
    cand_coins = sorted(
        set(_extract_snapshot_coins(state_dir, snapshot_path))
        | {str(r.get("coin") or "").strip().upper() for r in live_micro_rows if r.get("coin")}
    )
    live_bbo_spread_bps, live_bbo_source_by_coin, live_l2_books = _resolve_live_l1_bbo_spreads(
        data_root=state_dir.parent,
        live_funding_bps=live_funding_bps,
        live_oi_usd=live_oi_usd,
        impact_spread_bps=live_impact_spread_bps,
        cand_coins=cand_coins,
        now_ms=now_ms,
        min_abs_apr_pct=min(
            x
            for x in (cfg.settlement_min_abs_apr_pct, cfg.settlement_min_pos_apr_pct)
            if x > 0.0
        )
        if (cfg.settlement_min_abs_apr_pct > 0.0 or cfg.settlement_min_pos_apr_pct > 0.0)
        else 50.0,
        allow_network_l2=(not exit_only and in_entry_window),
    )
    live_residual_vols: dict[str, float] = {}
    live_betas = _fetch_live_betas(
        cand_coins,
        now_ms=now_ms,
        hedge_coin=cfg.settlement_hedge_coin,
        out_residual_vol_18m_bps=live_residual_vols,
        hedged=cfg.settlement_beta_hedge,
    )
    live_candle_ranges = _fetch_resting_bounce_candle_ranges(state_dir, now_ms=now_ms)
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        snapshot_path=snapshot_path,
        live_marks=live_marks or None,
        live_funding_hourly_bps=live_funding_bps or None,
        settled_funding_hourly_bps=settled_funding_bps or None,
        live_betas=live_betas or None,
        live_residual_vol_18m_bps=live_residual_vols or None,
        live_funding_micro_rows=live_micro_rows or None,
        live_oi_usd=live_oi_usd or None,
        live_bbo_spread_bps=live_bbo_spread_bps or None,
        live_impact_spread_bps=live_impact_spread_bps or None,
        live_bbo_source_by_coin=live_bbo_source_by_coin or None,
        onchain_snapshot_path=onchain_snapshot_path,
        live_candle_ranges=live_candle_ranges or None,
        live_l2_books=live_l2_books or None,
        exit_only=exit_only,
    )
    if res.get("status") == "duplicate_hour_skipped":
        typer.echo(json.dumps({"status": "duplicate_hour_skipped", "ts_ms": res["tick"]["ts_ms"]}))
        return

    md = mapaper.format_micro_alpha_paper_markdown(res)
    _write_text_atomic(state_dir / "report.md", md)
    if report_path is not None:
        _write_text_atomic(report_path, md)

    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials((ROOT / ".env",))
        if token and chat_id:
            try:
                rich = mapaper.format_micro_alpha_paper_telegram_rich_html(res)
                tg = pt.send_telegram_rich_message(rich, bot_token=token, chat_id=chat_id, thread_id=thread_id)
                typer.echo(f"telegram={json.dumps(tg)}", err=True)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)

    typer.echo(md)


if __name__ == "__main__":
    app()
