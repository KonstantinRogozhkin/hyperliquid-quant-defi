"""Calibration universe and tick capture: fresh market-data-bus books, live-BBO prefilter, bus-snapshot recording,
and the coin list synced with the paper MM queue.

Moved verbatim from ``scripts/analytics/run_hl_mm_calibration.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client
import pandas as pd
import typer
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.mm_calibration.fitting import (
    _atomic_write_text,
    _safe_float,
    _safe_int,
)


def load_fresh_bus_books(
    data_root: Path,
    *,
    max_age_sec: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Load fresh order-book snapshots from ``hl_market_data_bus/snapshot.json`` (and ``hot_snapshot.json``)."""
    eff_now = int(now_ms if now_ms is not None else time.time() * 1000)
    max_age_ms = max(0, int(round(max(0.0, float(max_age_sec)) * 1000.0)))
    bus_dir = Path(data_root) / "hl_market_data_bus"
    merged: dict[str, dict[str, Any]] = {}
    for fname in ("snapshot.json", "hot_snapshot.json"):
        path = bus_dir / fname
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, Mapping) or doc.get("ws_connected") is False:
            continue
        snap_ts = _safe_int(doc.get("ts_ms"), 0)
        if snap_ts <= 0 or (eff_now - snap_ts) > max_age_ms:
            continue
        books = doc.get("books_by_coin")
        if isinstance(books, Mapping):
            for raw_coin, raw_bk in books.items():
                if not isinstance(raw_bk, Mapping):
                    continue
                coin = str(raw_bk.get("coin") or raw_coin).strip()
                bb = _safe_float(raw_bk.get("best_bid"), 0.0)
                ba = _safe_float(raw_bk.get("best_ask"), 0.0)
                if not coin or bb <= 0.0 or ba <= bb:
                    continue
                mid = _safe_float(raw_bk.get("mid_px"), 0.5 * (bb + ba))
                sp = _safe_float(raw_bk.get("spread_bps"), ((ba - bb) / max(mid, 1e-12)) * 1e4)
                bk_ts = _safe_int(raw_bk.get("ts_ms"), snap_ts) or snap_ts
                if (eff_now - bk_ts) > max_age_ms:
                    continue
                prev = merged.get(coin)
                if prev is not None and _safe_int(prev.get("ts_ms"), 0) > bk_ts:
                    continue
                merged[coin] = {
                    "coin": coin,
                    "best_bid": bb,
                    "best_ask": ba,
                    "mid_px": mid,
                    "spread_bps": sp,
                    "bid_sz1": _safe_float(raw_bk.get("bid_sz1"), 1.0),
                    "ask_sz1": _safe_float(raw_bk.get("ask_sz1"), 1.0),
                    "imbalance5": _safe_float(raw_bk.get("imbalance5"), 0.0),
                    "ts_ms": bk_ts,
                }
        bbo_map = doc.get("bbo_by_coin")
        if isinstance(bbo_map, Mapping):
            for raw_coin, raw_bbo in bbo_map.items():
                coin = str(raw_coin).strip()
                if not coin or coin in merged or not isinstance(raw_bbo, (list, tuple)) or len(raw_bbo) < 2:
                    continue
                bb = _safe_float(raw_bbo[0], 0.0)
                ba = _safe_float(raw_bbo[1], 0.0)
                if bb <= 0.0 or ba <= bb:
                    continue
                bk_ts = _safe_int(raw_bbo[2], snap_ts) if len(raw_bbo) >= 3 else snap_ts
                if (eff_now - bk_ts) > max_age_ms:
                    continue
                mid = 0.5 * (bb + ba)
                merged[coin] = {
                    "coin": coin,
                    "best_bid": bb,
                    "best_ask": ba,
                    "mid_px": mid,
                    "spread_bps": ((ba - bb) / mid) * 1e4,
                    "bid_sz1": 1.0,
                    "ask_sz1": 1.0,
                    "imbalance5": 0.0,
                    "ts_ms": bk_ts,
                }
    return merged


def prefilter_candidates_by_live_bbo(
    coins: list[str],
    *,
    min_bbo_bps: float = 1.4,
    bus_books: Mapping[str, Mapping[str, Any]] | None = None,
    client: httpx.Client | None = None,
    info_url: str = "https://api.hyperliquid.xyz/info",
) -> tuple[list[str], dict[str, float]]:
    """Filter out compressed calibration candidates with live BBO spread ``< min_bbo_bps``.

    Reuses ``bus_books`` (from ``hl_market_data_bus/snapshot.json``) first to avoid redundant
    REST calls, falling back to public ``l2Book`` only for coins missing from the bus.
    Fails open for coins whose live BBO cannot be fetched.
    """
    eff_min = max(0.0, _safe_float(min_bbo_bps, 0.0))
    if eff_min <= 0.0 or not coins:
        return list(coins), {}
    kept: list[str] = []
    skipped: dict[str, float] = {}
    books_src = bus_books or {}
    for coin in coins:
        live_sp: float | None = None
        bk = books_src.get(coin)
        if isinstance(bk, Mapping):
            sp_val = _safe_float(bk.get("spread_bps"), -1.0)
            if sp_val >= 0.0:
                live_sp = sp_val
            else:
                bb = _safe_float(bk.get("best_bid"), 0.0)
                ba = _safe_float(bk.get("best_ask"), 0.0)
                if bb > 0.0 and ba > bb:
                    live_sp = ((ba - bb) / (0.5 * (bb + ba))) * 1e4
        if live_sp is None and client is not None:
            try:
                resp = client.post(info_url, json={"type": "l2Book", "coin": coin})
                if resp.status_code == 200 and isinstance(resp.json(), dict):
                    levels = resp.json().get("levels") or [[], []]
                    bids = levels[0] or []
                    asks = levels[1] or []
                    if bids and asks:
                        bb = _safe_float(bids[0].get("px"), 0.0)
                        ba = _safe_float(asks[0].get("px"), 0.0)
                        if bb > 0.0 and ba > bb:
                            live_sp = ((ba - bb) / (0.5 * (bb + ba))) * 1e4
            except Exception:
                live_sp = None
        if live_sp is not None and live_sp < eff_min:
            skipped[coin] = round(live_sp, 3)
            continue
        kept.append(coin)
    return kept, skipped


def record_from_bus_snapshots(
    coins: list[str],
    *,
    data_root: Path,
    duration_sec: float,
    output_dir: Path,
    poll_interval_sec: float = 0.25,
    max_stale_sec: float = 10.0,
) -> dict[str, Any] | None:
    """Capture calibration ticks by reusing fresh ``hl_market_data_bus`` snapshots (zero duplicate WS).

    Returns recording metadata dict when fresh bus snapshots cover all ``coins`` and produce
    valid ticks; returns ``None`` so callers seamlessly fall back to direct WS recording.
    """
    if not coins:
        return None
    bus_dir = Path(data_root) / "hl_market_data_bus"
    snap_paths = [p for p in (bus_dir / "hot_snapshot.json", bus_dir / "snapshot.json") if p.is_file()]
    if not snap_paths:
        return None
    initial_books = load_fresh_bus_books(data_root, max_age_sec=max_stale_sec)
    if not all(c in initial_books for c in coins):
        return None

    target_set = set(coins)
    l2_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    last_book_sig: dict[str, tuple[int, float, float]] = {}
    seen_trades: set[tuple[str, str]] = set()
    stat_cache: dict[Path, tuple[int, int]] = {}
    started = time.monotonic()
    deadline = started + max(0.0, float(duration_sec))
    poll_s = max(0.05, float(poll_interval_sec))
    max_stale_ms = max(1_000, int(round(max(1.0, float(max_stale_sec)) * 1000.0)))

    def _ingest_doc(doc: Mapping[str, Any], recv_ms: int) -> bool:
        if doc.get("ws_connected") is False:
            return False
        snap_ts = _safe_int(doc.get("ts_ms"), 0)
        if snap_ts <= 0 or (recv_ms - snap_ts) > max_stale_ms:
            return False
        books = doc.get("books_by_coin")
        if isinstance(books, Mapping):
            for c in coins:
                bk = books.get(c)
                if not isinstance(bk, Mapping):
                    continue
                bb = _safe_float(bk.get("best_bid"), 0.0)
                ba = _safe_float(bk.get("best_ask"), 0.0)
                if bb <= 0.0 or ba <= bb:
                    continue
                bk_ts = _safe_int(bk.get("ts_ms"), snap_ts) or snap_ts
                sig = (bk_ts, bb, ba)
                if last_book_sig.get(c) == sig:
                    continue
                last_book_sig[c] = sig
                mid = _safe_float(bk.get("mid_px"), 0.5 * (bb + ba))
                sp = _safe_float(bk.get("spread_bps"), ((ba - bb) / max(mid, 1e-12)) * 1e4)
                l2_rows.append(
                    {
                        "coin": c,
                        "recv_ms": recv_ms,
                        "book_time_ms": bk_ts,
                        "best_bid": bb,
                        "best_ask": ba,
                        "bid_sz1": _safe_float(bk.get("bid_sz1"), 1.0),
                        "ask_sz1": _safe_float(bk.get("ask_sz1"), 1.0),
                        "imbalance5": _safe_float(bk.get("imbalance5"), 0.0),
                        "mid_px": mid,
                        "spread_bps": sp,
                        "source": "bbo",
                    }
                )
        trades_map = doc.get("recent_trades_by_coin")
        if isinstance(trades_map, Mapping):
            for c, tlist in trades_map.items():
                if c not in target_set or not isinstance(tlist, list):
                    continue
                for tr in tlist:
                    if not isinstance(tr, Mapping):
                        continue
                    px = _safe_float(tr.get("px"), 0.0)
                    sz = abs(_safe_float(tr.get("sz"), 0.0))
                    t_ms = _safe_int(tr.get("time", tr.get("trade_time_ms")), 0)
                    if px <= 0.0 or sz <= 0.0 or t_ms <= 0:
                        continue
                    tid = str(tr.get("tid") or "")
                    side_raw = str(tr.get("side") or "").strip().upper()
                    side = "buy" if side_raw in {"B", "BUY"} else ("sell" if side_raw in {"A", "S", "SELL"} else side_raw.lower())
                    dedup = (c, tid if tid else f"{t_ms}:{side}:{px}:{sz}")
                    if dedup in seen_trades:
                        continue
                    seen_trades.add(dedup)
                    trade_rows.append(
                        {
                            "coin": c,
                            "recv_ms": recv_ms,
                            "trade_time_ms": t_ms,
                            "px": px,
                            "sz": sz,
                            "side": side,
                            "tid": tid,
                        }
                    )
        return True

    while True:
        recv_ms = int(time.time() * 1000)
        any_fresh = False
        for sp_path in snap_paths:
            try:
                st = sp_path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
            if stat_cache.get(sp_path) == sig and l2_rows:
                any_fresh = True
                continue
            stat_cache[sp_path] = sig
            try:
                doc = json.loads(sp_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(doc, Mapping) and _ingest_doc(doc, recv_ms):
                any_fresh = True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        if not any_fresh and (time.monotonic() - started) >= min(5.0, max(1.0, float(duration_sec) * 0.5)):
            return None
        time.sleep(min(poll_s, remaining))

    if not l2_rows:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    l2_df = pd.DataFrame(l2_rows)
    trades_df = pd.DataFrame(trade_rows)
    l2_path = output_dir / "l2_ticks.parquet"
    l2_tmp = l2_path.with_suffix(".parquet.tmp")
    l2_df.to_parquet(l2_tmp, index=False)
    l2_tmp.replace(l2_path)
    trades_path = output_dir / "trades.parquet"
    trades_tmp = trades_path.with_suffix(".parquet.tmp")
    trades_df.to_parquet(trades_tmp, index=False)
    trades_tmp.replace(trades_path)
    meta = {
        "source": "market_data_bus",
        "coins": list(coins),
        "duration_sec": round(time.monotonic() - started, 2),
        "l2_rows": len(l2_df),
        "trade_rows": len(trades_df),
        "output_dir": str(output_dir),
    }
    _atomic_write_text(output_dir / "recording_meta.json", json.dumps(meta, indent=2))
    return meta


def load_active_paper_mm_coins(
    capture_dir: Path,
    *,
    hip3_growth_mode: bool = True,
) -> list[str]:
    """Read active non-dropped coins from ``hl_mm_universe.json`` and ``hl_mm_paper_queue/summary.json``."""
    active: list[str] = []
    seen: set[str] = set()
    uni_path = capture_dir.parent / "hl_mm_universe.json"
    if uni_path.is_file():
        try:
            udoc = json.loads(uni_path.read_text(encoding="utf-8"))
            if isinstance(udoc, dict):
                for key in ("active_coins", "active_paper_coins", "candidate_coins"):
                    raw_list = udoc.get(key)
                    if not isinstance(raw_list, list):
                        continue
                    for raw_c in raw_list:
                        coin = str(raw_c or "").strip()
                        if not coin or coin in seen:
                            continue
                        if hip3_growth_mode and (
                            not mm.is_hip3_growth_market(coin)
                            or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                        ):
                            continue
                        seen.add(coin)
                        active.append(coin)
        except Exception:
            pass
    candidates = (
        capture_dir.parent / "hl_mm_paper_queue" / "summary.json",
        capture_dir.parent / "hl_mm_testnet" / "summary.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        raw_universe = doc.get("active_universe")
        has_active_universe = isinstance(raw_universe, list)
        if has_active_universe:
            for raw_c in raw_universe:
                coin = str(raw_c or "").strip()
                if not coin or coin in seen:
                    continue
                if hip3_growth_mode and (
                    not mm.is_hip3_growth_market(coin)
                    or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ):
                    continue
                seen.add(coin)
                active.append(coin)
        summaries = doc.get("summaries")
        if isinstance(summaries, dict):
            for coin_k, c_sum in summaries.items():
                if not isinstance(c_sum, dict):
                    continue
                coin = str(c_sum.get("coin") or coin_k).strip()
                if not coin or coin in seen:
                    continue
                halt_reason = str(c_sum.get("halt_reason") or "").strip()
                if halt_reason == "dropped_from_universe_unwind" or halt_reason.startswith("non_hip3_growth_fee_excluded:"):
                    continue
                if has_active_universe:
                    try:
                        inv_usd = abs(float(c_sum.get("inventory_usd") or 0.0))
                    except (TypeError, ValueError):
                        inv_usd = 0.0
                    if inv_usd <= 1e-6:
                        continue
                if hip3_growth_mode and (
                    not mm.is_hip3_growth_market(coin)
                    or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ):
                    continue
                seen.add(coin)
                active.append(coin)
        if active:
            break
    return active


def resolve_calibration_coins(
    raw_coins: str,
    *,
    capture_dir: Path,
    hip3_growth_mode: bool = True,
    sync_paper_universe: bool = True,
    max_coins: int = 16,
    min_book_spread_bps: float = 2.5,
) -> list[str]:
    """Resolve calibration coins synced to active HIP-3 Growth Mode markets (never wasted on dropped majors)."""
    cleaned = raw_coins.strip()
    if not cleaned:
        raise typer.BadParameter("coins must be non-empty")

    active_paper = load_active_paper_mm_coins(capture_dir, hip3_growth_mode=hip3_growth_mode) if sync_paper_universe else []
    parsed = [c.strip() for c in cleaned.split(",") if c.strip()]
    legacy_majors = {c.upper() for c in mm._DEFAULT_COMPRESSED_MAJORS}
    is_legacy_majors_only = bool(
        hip3_growth_mode
        and sync_paper_universe
        and parsed
        and all(c.upper() in legacy_majors for c in parsed)
    )

    if cleaned.upper() == "AUTO" or is_legacy_majors_only:
        discovered: list[str] = []
        eff_min_sp = max(0.0, float(min_book_spread_bps))
        try:
            with make_client(timeout=10.0, retries=2) as client:
                if hip3_growth_mode:
                    discovered = list(
                        mm.discover_mm_target_coins(
                            client,
                            include_hip3_growth=True,
                            include_mid_liq_alts=False,
                            min_book_spread_bps=eff_min_sp,
                            hip3_min_book_spread_bps=eff_min_sp,
                        )
                    )
                else:
                    discovered = list(
                        mm.discover_mm_target_coins(
                            client,
                            min_book_spread_bps=eff_min_sp,
                            hip3_min_book_spread_bps=eff_min_sp,
                        )
                    )
        except Exception:
            if hip3_growth_mode:
                discovered = [
                    c
                    for c in mm.DEFAULT_MM_RETARGET_COINS
                    if mm.is_hip3_growth_market(c)
                    and c.split(":", 1)[-1].upper() not in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ]
            else:
                discovered = list(mm.DEFAULT_MM_RETARGET_COINS)
        uni = mm.resolve_mm_universe(
            data_root=capture_dir.parent,
            requested_coins=active_paper or None,
            discovered_coins=discovered,
            hip3_growth_mode=hip3_growth_mode,
            hip3_growth_only=hip3_growth_mode,
            max_coins=max_coins,
            allow_fresh_fallback=False,
        )
        merged: list[str] = []
        seen: set[str] = set()
        for c in (*active_paper, *uni["candidate_coins"], *discovered):
            if hip3_growth_mode and not mm.is_hip3_growth_market(c):
                continue
            if c not in seen:
                seen.add(c)
                merged.append(c)
        eff_max = max(1, int(max_coins), len(active_paper))
        return merged[:eff_max]

    return parsed
