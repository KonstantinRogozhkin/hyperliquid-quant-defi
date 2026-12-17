#!/usr/bin/env python3
"""Run one read-only passive Avellaneda-Stoikov MM paper queue tick."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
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

from hl_quant import hl_lob_tkan as tkan  # noqa: E402
from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402
from hl_quant import hl_onchain_event_alpha as onchain  # noqa: E402
from hl_quant.mm_paper_corrections import apply_mm_paper_corrections  # noqa: E402
from hl_quant.common.io import write_json_atomic  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)

BINANCE_BOOK_TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/bookTicker"
BINANCE_VISION_BOOK_TICKER_URL = "https://data-api.binance.vision/api/v3/ticker/bookTicker"
BYBIT_LINEAR_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
OKX_SWAP_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
CEX_REF_REFRESH_SEC = 2.0
HIP3_REF_REFRESH_SEC = 10.0
CEX_REF_MAX_AGE_SEC = 5.0
HIP3_REF_MAX_AGE_SEC = 15.0
POST_WARMUP_REF_BUDGET_SEC = 6.0


def _merge_and_prune_ref_mids(
    cached_mids: dict[str, float],
    cached_ts: dict[str, float],
    fresh_mids: dict[str, float] | None,
    *,
    now_mono: float,
    max_age_s: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Merge fresh lead-reference mids with per-coin timestamps and expire stale entries."""
    next_mids = dict(cached_mids)
    next_ts = dict(cached_ts)
    if fresh_mids:
        for coin, px in fresh_mids.items():
            next_mids[coin] = px
            next_ts[coin] = now_mono
    kept_mids: dict[str, float] = {}
    kept_ts: dict[str, float] = {}
    for coin, px in next_mids.items():
        ts = next_ts.get(coin)
        if ts is not None and (now_mono - ts) <= max_age_s:
            kept_mids[coin] = px
            kept_ts[coin] = ts
    return kept_mids, kept_ts


def _remaining_timeout(deadline_mono: float | None, default_s: float = 4.0) -> float | None:
    if deadline_mono is None:
        return default_s
    rem = deadline_mono - time.monotonic()
    if rem <= 0.05:
        return None
    return min(default_s, rem)


def fetch_cex_bbo_mids(
    client: httpx.Client,
    coins: tuple[str, ...] = mm.DEFAULT_MM_RETARGET_COINS,
    *,
    deadline_mono: float | None = None,
) -> dict[str, float]:
    """Fetch live CEX BBO mids via Binance Futures -> Binance Vision CDN -> Bybit Linear -> OKX Swap fallback chain."""
    sym_to_coin = {sym: c for c in coins if (sym := mm.binance_futures_symbol(c)) is not None}
    vision_to_coin = {f"{c.upper()}USDT": c for c in coins if ":" not in c}
    for url, mapping in (
        (BINANCE_BOOK_TICKER_URL, sym_to_coin),
        (BINANCE_VISION_BOOK_TICKER_URL, {**vision_to_coin, **sym_to_coin}),
    ):
        if not mapping:
            continue
        req_timeout = _remaining_timeout(deadline_mono, 4.0)
        if req_timeout is None:
            return {}
        try:
            resp = client.get(url, timeout=req_timeout)
            if resp.status_code == 200 and isinstance(resp.json(), list):
                out: dict[str, float] = {}
                for row in resp.json():
                    if not isinstance(row, dict):
                        continue
                    coin = mapping.get(str(row.get("symbol") or ""))
                    if not coin:
                        continue
                    bid = float(row.get("bidPrice") or 0.0)
                    ask = float(row.get("askPrice") or 0.0)
                    if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                        out[coin] = 0.5 * (bid + ask)
                if out:
                    return out
        except Exception:
            pass

    bybit_to_coin = {**vision_to_coin, **sym_to_coin}
    if bybit_to_coin:
        req_timeout = _remaining_timeout(deadline_mono, 4.0)
        if req_timeout is None:
            return {}
        try:
            resp = client.get(BYBIT_LINEAR_TICKERS_URL, timeout=req_timeout)
            if resp.status_code == 200 and isinstance(resp.json(), dict):
                rows = (resp.json().get("result") or {}).get("list") or []
                out = {}
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    coin = bybit_to_coin.get(str(row.get("symbol") or ""))
                    if not coin:
                        continue
                    bid = float(row.get("bid1Price") or 0.0)
                    ask = float(row.get("ask1Price") or 0.0)
                    if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                        out[coin] = 0.5 * (bid + ask)
                if out:
                    return out
        except Exception:
            pass

    okx_to_coin = {f"{c.upper()}-USDT-SWAP": c for c in coins if ":" not in c}
    if not okx_to_coin:
        return {}
    req_timeout = _remaining_timeout(deadline_mono, 4.0)
    if req_timeout is None:
        return {}
    try:
        resp = client.get(OKX_SWAP_TICKERS_URL, timeout=req_timeout)
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            rows = resp.json().get("data") or []
            out = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                coin = okx_to_coin.get(str(row.get("instId") or ""))
                if not coin:
                    continue
                bid = float(row.get("bidPx") or 0.0)
                ask = float(row.get("askPx") or 0.0)
                if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                    out[coin] = 0.5 * (bid + ask)
            return out
    except Exception:
        pass
    return {}


def _fetch_hip3_markets_safe(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    dex_names: Sequence[str] | None = None,
    deadline_mono: float | None = None,
) -> list[Any] | None:
    """Fetch HIP-3 builder markets once, returning ``None`` on network/API failure."""
    try:
        from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

        _, markets = fetch_hip3_builders_and_markets(
            client,
            info_url=info_url,
            min_day_vol_usd=0.0,
            dex_names=dex_names,
            deadline_mono=deadline_mono,
        )
        return markets
    except Exception:
        return None


def resolve_relevant_hip3_dexes(
    coins: tuple[str, ...],
    hip3_markets: Sequence[Any] | None,
) -> tuple[str, ...] | None:
    """Return the minimal sorted HIP-3 builder DEX set hosting ``coins`` and their cross-builder siblings."""
    hip3_coins = [c for c in coins if ":" in c]
    if not hip3_coins:
        return ()
    if not hip3_markets:
        return None
    hip3_bases = {c.split(":", 1)[-1].upper() for c in hip3_coins}
    dexes = {c.split(":", 1)[0].strip() for c in hip3_coins if c.split(":", 1)[0].strip()}
    for m in hip3_markets:
        base = str(getattr(m, "base_symbol", "") or "").upper()
        dex = str(getattr(m, "dex", "") or "").strip()
        if dex and base in hip3_bases:
            dexes.add(dex)
    return tuple(sorted(dexes)) if dexes else None


def fetch_hip3_lead_reference_mids(
    client: httpx.Client,
    coins: tuple[str, ...],
    *,
    info_url: str = HL_INFO_URL,
    hip3_markets: Sequence[Any] | None = None,
    dex_names: Sequence[str] | None = None,
    deadline_mono: float | None = None,
    min_sibling_day_vol_usd: float = 1_000_000.0,
) -> dict[str, float]:
    """Resolve live liquid cross-builder lead-lag reference mids for HIP-3 markets (``xyz:*``, ``km:*``).

    Never substitutes frozen ``oracle_px`` as a synthetic lead-lag reference (frozen cash-close
    oracles produce spurious basis drift inside ``LeadLagEstimator``).
    """
    hip3_coins = [c for c in coins if ":" in c]
    if not hip3_coins:
        return {}
    if hip3_markets is not None:
        markets = list(hip3_markets)
    else:
        fetched = _fetch_hip3_markets_safe(
            client,
            info_url=info_url,
            dex_names=dex_names,
            deadline_mono=deadline_mono,
        )
        if fetched is None:
            return {}
        markets = fetched
    by_base: dict[str, list] = {}
    for m in markets:
        by_base.setdefault(m.base_symbol.upper(), []).append(m)
    min_sib_vol = max(0.0, float(min_sibling_day_vol_usd))
    out: dict[str, float] = {}
    for coin in hip3_coins:
        base = coin.split(":", 1)[-1].upper()
        siblings = [
            s
            for s in by_base.get(base, [])
            if s.full_symbol != coin
            and s.mark_px > 0
            and math.isfinite(s.mark_px)
            and float(getattr(s, "day_vol_usd", 0.0) or 0.0) >= min_sib_vol
        ]
        if siblings:
            siblings.sort(key=lambda s: s.day_vol_usd, reverse=True)
            out[coin] = float(siblings[0].mark_px)
    return out


def fetch_mm_funding_apr_by_coin(
    client: httpx.Client,
    coins: tuple[str, ...],
    *,
    info_url: str = HL_INFO_URL,
    hip3_markets: Sequence[Any] | None = None,
    dex_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Fetch live annualized funding APR (%) for HyperCore and HIP-3 MM target coins."""
    if not coins:
        return {}
    out: dict[str, float] = {}
    need_native = any(":" not in c for c in coins)
    need_hip3 = any(":" in c for c in coins)

    if need_native:
        try:
            resp = client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=5.0)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, list) and len(body) >= 2 and isinstance(body[0], dict) and isinstance(body[1], list):
                    universe = body[0].get("universe") or []
                    ctxs = body[1]
                    for u_row, ctx in zip(universe, ctxs, strict=False):
                        if not isinstance(u_row, dict) or not isinstance(ctx, dict):
                            continue
                        name = str(u_row.get("name") or "").strip()
                        if not name:
                            continue
                        try:
                            f_h = float(ctx.get("funding") or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(f_h):
                            out[name] = round(f_h * 8760.0 * 100.0, 4)
        except Exception:
            pass

    if need_hip3:
        markets = (
            list(hip3_markets)
            if hip3_markets is not None
            else (_fetch_hip3_markets_safe(client, info_url=info_url, dex_names=dex_names) or [])
        )
        for m in markets:
            if math.isfinite(m.funding_apr_pct):
                out[m.full_symbol] = float(m.funding_apr_pct)

    return out


def warm_up_tkan_micro_burst(
    data_root: Path,
    client: httpx.Client,
    *,
    coins: tuple[str, ...],
    out_subdir: str = "hl_mm_paper_queue",
    steps: int = 10,
    step_sleep_s: float = 1.0,
    info_url: str = HL_INFO_URL,
) -> int:
    """Warm up ``OnlineTKANEngine`` lag buffer & ``+5s`` IC monitor via a uniform 1s L2 burst.

    ``mm_paper_queue`` executes on a 15m scheduler cadence, whereas T-KAN predicts ``+5s`` microprice
    returns over ``lags=(0, 1, 4)``. Sampling uniformly spaced 1s snapshots populates all lag slots
    without any uneven step-5 jump discontinuity and resolves ``+5s`` IC pairs right before
    ``run_mm_paper_queue_tick`` evaluates live quotes.
    """
    out_dir = data_root / out_subdir
    tkan_map, tkan_warmup_map = tkan.load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json"),
        coins=coins,
    )
    if not tkan_map or steps < 2:
        return 0

    summary_path = out_dir / "summary.json"
    prev_doc: dict = {}
    if summary_path.is_file():
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                prev_doc = raw
        except Exception:
            prev_doc = {}
    summaries = dict(prev_doc.get("summaries") or {})
    persisted_monitors = tkan.load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    engines: dict[str, tkan.OnlineTKANEngine] = {}
    for coin, fc in tkan_map.items():
        eng = tkan.OnlineTKANEngine(fc)
        prev_state = (summaries.get(coin) or {}).get("tkan_state")
        if isinstance(prev_state, dict):
            try:
                eng.load_state_dict(prev_state)
            except Exception:
                pass
        if (
            not eng.state_reset_for_new_model
            and coin in persisted_monitors
            and len(persisted_monitors[coin]._pairs) > len(eng.monitor._pairs)
        ):
            p_mon = persisted_monitors[coin]
            p_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
            if not p_hash or not eng.model_hash or p_hash == eng.model_hash:
                eng.monitor = p_mon
                if eng.model_hash and not eng.monitor.model_hash:
                    eng.monitor.model_hash = eng.model_hash
                eng._last_decay_snap = eng.monitor.snapshot()
        if eng.model_hash:
            eng.monitor.model_hash = eng.model_hash
        warmup_pairs = tkan_warmup_map.get(coin)
        if warmup_pairs and len(eng.monitor._pairs) < eng.monitor.min_samples:
            for p_val, r_val in warmup_pairs:
                eng.monitor.update(p_val, r_val)
            eng._last_decay_snap = eng.monitor.snapshot()
        # Reset stale >20s gap cleanly before feeding the fresh 1s micro-burst (never wipe eng.monitor._pairs)
        eng._pending.clear()
        eng._lag_buf.clear()
        engines[coin] = eng

    updated = 0
    # Uniform time-bucketed lag sampling matching calibration (no 5.05s step-5 discontinuity):
    # default steps=10 gives uniform 1,000 ms steps (0..9s), resolving +5s IC on lag-primed step 4->9.
    step_ms = 1_000 if steps >= 10 else max(1_000, int(math.ceil(5_000.0 / max(1, steps - 5))))
    sim_offsets_ms = [i * step_ms for i in range(steps)]
    base_ms = int(time.time() * 1000) - sim_offsets_ms[-1]
    for step_idx in range(steps):
        if step_idx > 0 and step_sleep_s > 0.0:
            wait_s = min(step_ms / 1000.0, float(step_sleep_s))
            time.sleep(wait_s)
        sample_ms = (
            int(time.time() * 1000)
            if step_sleep_s >= 0.9
            else (base_ms + sim_offsets_ms[step_idx])
        )
        for coin, eng in engines.items():
            try:
                resp = client.post(info_url, json={"type": "l2Book", "coin": coin}, timeout=3.0)
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    continue
                snap = mm.parse_l2_snapshot(coin, resp.json(), now_ms=sample_ms)
                if snap is None:
                    continue
                target_ms = max(sample_ms, snap.observed_ms)
                if eng._last_tick_ms >= target_ms:
                    target_ms = eng._last_tick_ms + step_ms
                if target_ms != snap.observed_ms:
                    snap = mm.L2BookSnapshot(
                        coin=snap.coin,
                        observed_ms=target_ms,
                        best_bid=snap.best_bid,
                        best_ask=snap.best_ask,
                        bid_sz1=snap.bid_sz1,
                        ask_sz1=snap.ask_sz1,
                        imbalance5=snap.imbalance5,
                        mid_px=snap.mid_px,
                        microprice=snap.microprice,
                        book_spread_bps=snap.book_spread_bps,
                    )
                eng.on_tick(snap, ts_ms=snap.observed_ms, mid_px=snap.mid_px)
                updated += 1
            except Exception:
                continue

    if updated <= 0:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    now_obs_ms = max(int(eng._last_tick_ms) for eng in engines.values() if eng._last_tick_ms > 0)
    for coin, eng in engines.items():
        if eng._last_tick_ms <= 0:
            continue
        c_sum = dict(summaries.get(coin) or {})
        # Persist T-KAN observation clock separately so paper accounting coin_dt_s / last_mid_px stays intact!
        c_sum["tkan_observed_at_ms"] = int(eng._last_tick_ms)
        c_sum["tkan_state"] = eng.to_dict()
        summaries[coin] = c_sum
    prev_doc["tkan_observed_at_ms"] = now_obs_ms
    prev_doc["summaries"] = summaries
    tmp_path = out_dir / "summary.json.tmp"
    tmp_path.write_text(json.dumps(prev_doc, indent=2), encoding="utf-8")
    tmp_path.replace(summary_path)
    tkan.save_alpha_decay_monitors_atomic(
        out_dir / "tkan_monitor_state.json",
        {c: eng.monitor for c, eng in engines.items() if eng._last_tick_ms > 0},
    )
    tkan.save_tkan_models_atomic(
        out_dir / "tkan_models.json",
        tkan_map,
        warmup_pairs_by_coin=tkan_warmup_map,
    )
    return updated


def load_liq_cascade_biases(data_root: Path) -> dict[str, float]:
    """Read H2 liquidation cluster walls from ``hl_liq_funding/latest.json`` (or ``hl_liq_funding_alpha/snapshot.json``)."""
    candidates = [
        data_root / "hl_liq_funding" / "latest.json",
        data_root / "hl_liq_funding_alpha" / "snapshot.json",
    ]
    doc: dict | None = None
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    doc = loaded
                    break
            except Exception:
                continue
    if not doc:
        return {}
    clusters = doc.get("clusters") or []
    out: dict[str, float] = {}
    for c in clusters:
        if not isinstance(c, dict):
            continue
        coin = str(c.get("coin") or "").strip()
        if not coin:
            continue
        if c.get("liq_cascade_bias") is not None:
            try:
                val = float(c["liq_cascade_bias"])
                if math.isfinite(val):
                    out[coin] = max(-1.0, min(1.0, val))
                    continue
            except (TypeError, ValueError):
                pass
        bias_str = str(c.get("cascade_bias") or "balanced")
        long_0_2 = float(c.get("long_liq_0_2_usd") or 0.0)
        short_0_2 = float(c.get("short_liq_0_2_usd") or 0.0)
        tot_0_2 = long_0_2 + short_0_2
        if bias_str == "downside_cascade":
            strength = (long_0_2 / tot_0_2) if tot_0_2 > 0.0 else 1.0
            out[coin] = -max(0.25, min(1.0, strength))
        elif bias_str == "upside_squeeze":
            strength = (short_0_2 / tot_0_2) if tot_0_2 > 0.0 else 1.0
            out[coin] = max(0.25, min(1.0, strength))
    return out


def _prioritize_calibrated_coins(
    data_root: Path,
    discovered: Sequence[str],
    *,
    hip3_growth_mode: bool,
    max_calibration_age_hours: float,
    now_ms: int | None = None,
    require_fresh_calibration: bool = False,
) -> tuple[str, ...]:
    """Order freshly calibrated coins ahead of newly discovered uncalibrated ones to keep MM universe synced."""
    if not discovered:
        return ()
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if not cal_path.is_file():
        return tuple(discovered)
    try:
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return tuple(discovered)
    if not isinstance(cal_doc, dict) or not cal_doc:
        return tuple(discovered)
    eff_now = int(now_ms if now_ms and now_ms > 0 else time.time() * 1000.0)
    uni = mm.resolve_mm_universe(
        data_root=data_root,
        discovered_coins=discovered,
        cal_map=cal_doc,
        hip3_growth_mode=hip3_growth_mode,
        hip3_growth_only=hip3_growth_mode,
        max_calibration_age_hours=max_calibration_age_hours,
        require_fresh_calibration=require_fresh_calibration,
        now_ms=eff_now,
        allow_fresh_fallback=False,
    )
    fresh_calibrated = list(uni["fresh_calibrated_coins"])
    if not fresh_calibrated:
        return tuple(discovered)
    # Load T-KAN IC & calibration spread/vol metrics BEFORE slicing [:len(discovered)]
    # so compressed or negative-IC coins (<-0.02) are demoted/evicted ahead of the cutoff.
    ic_by_coin: dict[str, float] = {}
    sum_path = data_root / "hl_mm_paper_queue" / "summary.json"
    if sum_path.is_file():
        try:
            sum_doc = json.loads(sum_path.read_text(encoding="utf-8"))
            if isinstance(sum_doc, dict):
                summaries = sum_doc.get("summaries") or {}
                if isinstance(summaries, dict):
                    for k_c, s_c in summaries.items():
                        if not isinstance(s_c, dict):
                            continue
                        ic_raw = s_c["tkan_alpha_ic"] if s_c.get("tkan_alpha_ic") is not None else s_c.get("tkan_ic_5s")
                        if ic_raw is not None:
                            ic_by_coin[str(k_c)] = float(ic_raw)
        except Exception:
            ic_by_coin = {}

    def _is_toxic_or_compressed(coin_name: str) -> bool:
        ic_v = ic_by_coin.get(coin_name)
        if ic_v is not None and math.isfinite(ic_v) and ic_v < -0.02:
            return True
        c_row = cal_doc.get(coin_name)
        if isinstance(c_row, dict):
            sp_bps = float(c_row.get("median_book_spread_bps") or 0.0)
            sig_1s = float(c_row.get("empirical_sigma_1s_bps") or 0.0)
            fee_bps = float(c_row.get("maker_fee_bps") or (mm.HIP3_GROWTH_MAKER_FEE_BPS if ":" in coin_name else 1.5))
            if sp_bps > 0.0 and sig_1s > 0.0:
                stv = (0.5 * sp_bps - fee_bps) / max(sig_1s, 0.10)
                if stv < 1.5:
                    return True
        return False

    fresh_set = set(fresh_calibrated)
    pool: list[str] = []
    seen: set[str] = set()
    # 1. Discovered coins that already have fresh calibration (highest priority)
    for c in discovered:
        if c in fresh_set and c not in seen:
            seen.add(c)
            pool.append(c)
    # 2. Remaining freshly calibrated coins
    for c in fresh_calibrated:
        if c not in seen:
            seen.add(c)
            pool.append(c)
    # 3. Remaining newly discovered coins
    for c in discovered:
        if c not in seen:
            seen.add(c)
            pool.append(c)

    def _ic_and_quality_key(coin_name: str) -> tuple[int, int, int]:
        bad_tier = 1 if _is_toxic_or_compressed(coin_name) else 0
        uncal_tier = 0 if coin_name in fresh_set else 1
        ic_v = ic_by_coin.get(coin_name)
        if ic_v is None:
            ic_tier = 1
        elif ic_v >= 0.05:
            ic_tier = 0
        elif ic_v < -0.02:
            ic_tier = 2
        else:
            ic_tier = 1
        return (uncal_tier, bad_tier, ic_tier)

    ordered = sorted(pool, key=_ic_and_quality_key)
    eff_limit = max(len(discovered), len(fresh_set))
    return tuple(ordered[:eff_limit])


def _maybe_bootstrap_missing_or_stale_calibrations(
    data_root: Path,
    coins: Sequence[str],
    *,
    max_calibration_age_hours: float,
    min_book_spread_bps: float,
    hip3_growth_mode: bool,
    now_ms: int | None = None,
) -> list[str]:
    """Run on-demand bootstrap WS calibration for newly rotated or stale active_universe coins."""
    if not coins:
        return []
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_doc: dict[str, Any] = {}
    if cal_path.is_file():
        try:
            raw = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cal_doc = raw
        except Exception:
            cal_doc = {}
    eff_now = int(now_ms if now_ms and now_ms > 0 else time.time() * 1000)
    max_age_ms = max(0.25, float(max_calibration_age_hours)) * 3_600_000.0
    need_bootstrap: list[str] = []
    for coin in coins:
        c_s = str(coin or "").strip()
        if not c_s:
            continue
        row = cal_doc.get(c_s)
        obs_ms = int(row.get("observed_at_ms") or 0) if isinstance(row, dict) else 0
        if not isinstance(row, dict) or obs_ms <= 0 or (eff_now - obs_ms) > max_age_ms:
            need_bootstrap.append(c_s)
    if not need_bootstrap:
        return []
    import subprocess

    cal_script = ROOT / "scripts" / "analytics" / "run_hl_mm_calibration.py"
    if not cal_script.is_file():
        return []
    dur_sec = os.environ.get("HL_MM_BOOTSTRAP_CALIBRATION_SEC", "75").strip() or "75"
    adv_sec = os.environ.get("HL_MM_CALIBRATION_ADVERSE_HORIZON_SEC", "30.0").strip() or "30.0"
    cmd = [
        sys.executable,
        str(cal_script),
        "--coins",
        ",".join(need_bootstrap[:4]),
        "--duration-sec",
        dur_sec,
        "--horizon-sec",
        "5.0",
        "--adverse-horizon-sec",
        adv_sec,
        "--ws-network",
        "mainnet",
        "--min-book-spread-bps",
        str(max(0.0, float(min_book_spread_bps))),
        "--capture-dir",
        str(data_root / "hl_mm_calibration"),
        "--hip3-growth-mode" if hip3_growth_mode else "--no-hip3-growth-mode",
        "--no-sync-paper-universe",
    ]
    try:
        subprocess.run(cmd, timeout=110, check=False, capture_output=True, text=True)
    except Exception:
        return []
    return need_bootstrap[:4]


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    out_subdir: str = typer.Option("hl_mm_paper_queue", help="Output subdirectory under data_root"),
    coins: str = typer.Option(
        "AUTO",
        "--coins",
        envvar="HL_MM_COINS",
        help="Comma-separated Hyperliquid coins (or 'AUTO' for HIP-3 Growth Mode + mid-liq alt discovery)",
    ),
    hip3_growth_mode: bool = typer.Option(
        True,
        "--hip3-growth-mode/--no-hip3-growth-mode",
        envvar="HL_MM_HIP3_GROWTH_MODE",
        help="Enable HIP-3 Growth Mode 0.30 bps maker fee tier for HIP-3 markets (native HyperCore perps use Tier-0 1.5 bps)",
    ),
    maker_fee_bps: float = typer.Option(
        1.5,
        "--maker-fee-bps",
        envvar="HL_MM_MAKER_FEE_BPS",
        help="Standard HyperCore maker fee tier in bps (set <= 0.0 for zero/rebate VIP tiers to allow standard perps)",
    ),
    hip3_growth_only: bool | None = typer.Option(
        None,
        "--hip3-growth-only/--allow-standard-hypercore",
        envvar="HL_MM_HIP3_GROWTH_ONLY",
        help="Restrict quoting strictly to HIP-3 Growth Mode (0.30 bps) unless standard maker_fee_bps <= 0.0",
    ),
    min_book_spread_bps: float = typer.Option(
        2.5,
        "--min-book-spread-bps",
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum L2 book spread in bps to quote (0 disables)",
    ),
    exclude_compressed_majors: bool | None = typer.Option(
        None,
        "--exclude-compressed-majors/--allow-compressed-majors",
        envvar="HL_MM_EXCLUDE_COMPRESSED_MAJORS",
        help="Exclude compressed-spread majors (BTC/ETH/SOL/HYPE); defaults to True when --coins=AUTO, False when explicit --coins passed",
    ),
    max_calibration_age_hours: float = typer.Option(
        3.0,
        "--max-calibration-age-hours",
        envvar="HL_MM_MAX_CALIBRATION_AGE_HOURS",
        help="Maximum calibration.json age in hours before marking calibration_stale",
    ),
    require_fresh_calibration: bool = typer.Option(
        True,
        "--require-fresh-calibration/--allow-uncalibrated",
        envvar="HL_MM_REQUIRE_FRESH_CALIBRATION",
        help="Hard-gate quoting whenever calibration_age_min is None, stale, or calibration_ok is False",
    ),
    max_quoting_half_spread_book_mult: float = typer.Option(
        6.0,
        "--max-quoting-half-spread-book-mult",
        envvar="HL_MM_MAX_QUOTING_HALF_SPREAD_BOOK_MULT",
        help="Scale wide_spread_adverse_pause cap to mult * rolling_median_half_spread_bps for wider HIP-3 books",
    ),
    max_quoting_half_spread_hard_cap_bps: float = typer.Option(
        20.0,
        "--max-quoting-half-spread-hard-cap-bps",
        envvar="HL_MM_MAX_QUOTING_HALF_SPREAD_HARD_CAP_BPS",
        help="Absolute upper cap (bps) for relative wide_spread_adverse_pause ceiling",
    ),
    refresh_cycles: int = typer.Option(
        4,
        "--refresh-cycles",
        min=1,
        envvar="HL_MM_REFRESH_CYCLES",
        help="Number of sub-second quote-refresh cycles per invocation (default: 4 @ 0.35s)",
    ),
    refresh_interval_sec: float = typer.Option(
        0.35,
        "--refresh-interval-sec",
        min=0.05,
        envvar="HL_MM_REFRESH_INTERVAL_SEC",
        help="Sleep interval in seconds between sub-second quote-refresh cycles (default: 0.35s = 350ms)",
    ),
    persistent_ws: bool = typer.Option(
        False,
        "--persistent-ws/--no-persistent-ws",
        envvar="HL_MM_PERSISTENT_WS",
        help="Run persistent read-only WebSocket sub-second paper MM loop with CrossVenueLeadLagGuard and periodic atomic flushes",
    ),
    ws_duration_sec: float = typer.Option(
        60.0,
        "--ws-duration-sec",
        min=0.0,
        envvar="HL_MM_WS_DURATION_SEC",
        help="Duration in seconds for --persistent-ws mode (0 = run continuously until terminated)",
    ),
    quote_refresh_ms: float = typer.Option(
        350.0,
        "--quote-refresh-ms",
        min=50.0,
        max=500.0,
        envvar="HL_MM_QUOTE_REFRESH_MS",
        help="Target sub-second quote refresh cadence in milliseconds (50..500 ms)",
    ),
    state_flush_sec: float = typer.Option(
        5.0,
        "--state-flush-sec",
        min=0.5,
        envvar="HL_MM_STATE_FLUSH_SEC",
        help="Atomic state flush interval in seconds for --persistent-ws mode",
    ),
    adverse_pause_cooldown_min: float = typer.Option(
        60.0,
        "--adverse-pause-cooldown-min",
        min=0.0,
        envvar="HL_MM_ADVERSE_PAUSE_COOLDOWN_MIN",
        help="Auto-recovery cooldown (minutes) after adverse_markout_pause before probing at 0.5x size with wider spread",
    ),
    us_open_toxicity_mult: float | None = typer.Option(
        None,
        "--us-open-toxicity-mult",
        min=1.0,
        envvar="HL_MM_US_OPEN_TOXICITY_MULT",
        help="Spread toxicity multiplier during weekday US equity open (13:30-14:30 UTC) for HIP-3 markets (default: 1.8 in MM v3.1)",
    ),
    mm_v31_hip3_growth: bool = typer.Option(
        True,
        "--mm-v31-hip3-growth/--no-mm-v31-hip3-growth",
        envvar="HL_MM_V31_HIP3_GROWTH",
        help="Use ASParams.mm_v31_hip3_growth() preset (5s horizon, gamma=0.08, 1.8x vol/US-open throttle, book half-spread >= calibrated floor)",
    ),
    pause_on_us_open_equities: bool = typer.Option(
        True,
        "--pause-on-us-open-equities/--no-pause-on-us-open-equities",
        help="Pause US equity HIP-3 tickers during 09:30-10:30 America/New_York cash open adverse-selection window",
    ),
    pause_on_weekend_equities: bool = typer.Option(
        False,
        "--pause-on-weekend-equities/--no-pause-on-weekend-equities",
        envvar="HL_MM_PAUSE_WEEKEND_EQUITIES",
        help="Pause non-crypto HIP-3 TradFi tickers during Saturday/Sunday NY weekend illiquidity window",
    ),
    require_book_half_spread_ge_calibrated: bool = typer.Option(
        True,
        "--require-book-half-spread-ge-calibrated/--no-require-book-half-spread-ge-calibrated",
        envvar="HL_MM_REQUIRE_BOOK_HALF_GE_CAL",
        help="Halt when rolling median book half-spread is narrower than calibrated min half-spread (disable on HIP-3 Growth Mode to quote passive fee-viable floors without starving fills)",
    ),
    enable_btc_dvol_guard: bool = typer.Option(
        True,
        "--enable-btc-dvol-guard/--no-enable-btc-dvol-guard",
        envvar="HL_MM_ENABLE_BTC_DVOL_GUARD",
        help="Apply fail-open Deribit BTC DVOL regime guard (MM-only: widen 2x & 0.25x inv cap above 60, halt above 75)",
    ),
    asset_vol_warn_sigma_1s_bps: float = typer.Option(
        0.0,
        "--asset-vol-warn-sigma-1s-bps",
        min=0.0,
        envvar="HL_MM_ASSET_VOL_WARN_SIGMA_1S_BPS",
        help="Non-crypto HIP-3 1s vol warn threshold (bps) -> 2.0x spread + 0.25x inv cap (0 = disabled)",
    ),
    asset_vol_halt_sigma_1s_bps: float = typer.Option(
        0.0,
        "--asset-vol-halt-sigma-1s-bps",
        min=0.0,
        envvar="HL_MM_ASSET_VOL_HALT_SIGMA_1S_BPS",
        help="Non-crypto HIP-3 1s vol halt threshold (bps) -> asset_vol_halt (0 = disabled)",
    ),
    asia_toxicity_mult: float = typer.Option(
        1.0,
        "--asia-toxicity-mult",
        min=1.0,
        envvar="HL_MM_ASIA_TOXICITY_MULT",
        help="Spread toxicity multiplier during Asia session (00:00-08:00 UTC)",
    ),
    weekend_spread_mult: float = typer.Option(
        1.0,
        "--weekend-spread-mult",
        min=1.0,
        envvar="HL_MM_WEEKEND_SPREAD_MULT",
        help="Spread multiplier during weekend session",
    ),
    max_quote_age_sec: float = typer.Option(
        0.0,
        "--max-quote-age-sec",
        min=0.0,
        envvar="HL_MM_MAX_QUOTE_AGE_SEC",
        help="Maximum quote age ceiling in seconds (clamped <= 2.0s when > 0)",
    ),
    bootstrap_missing_calibration: bool | None = typer.Option(
        None,
        "--bootstrap-missing-calibration/--no-bootstrap-missing-calibration",
        envvar="HL_MM_BOOTSTRAP_MISSING_CALIBRATION",
        help="Run on-demand bootstrap WS calibration when an active_universe coin is missing or stale in calibration.json",
    ),
    gamma: float | None = typer.Option(
        None,
        "--gamma",
        min=0.001,
        envvar="HL_MM_GAMMA",
        help="Optional Avellaneda-Stoikov inventory risk-aversion override (default: preset gamma)",
    ),
    fast_scratch_age_sec: float | None = typer.Option(
        None,
        "--fast-scratch-age-sec",
        min=1.0,
        envvar="HL_MM_FAST_SCRATCH_AGE_SEC",
        help="Optional inventory age threshold (sec) before fast-scratch unloading skew engages",
    ),
) -> None:
    eff_bootstrap_cal = (
        bool(bootstrap_missing_calibration)
        if bootstrap_missing_calibration is not None
        else ("PYTEST_CURRENT_TEST" not in os.environ)
    )
    raw_coins = coins.strip()
    if not raw_coins:
        raise typer.BadParameter("coins must be non-empty")
    is_auto = raw_coins.upper() == "AUTO"
    eff_min_spread = max(0.0, float(min_book_spread_bps))
    eff_maker_fee = float(maker_fee_bps)
    eff_exclude_majors = is_auto if exclude_compressed_majors is None else bool(exclude_compressed_majors)
    eff_hip3_only = (
        bool(hip3_growth_mode and eff_maker_fee > 0.0)
        if hip3_growth_only is None
        else bool(hip3_growth_only)
    )
    eff_max_quote_age_sec = min(2.0, float(max_quote_age_sec)) if max_quote_age_sec > 0.0 else 0.0
    eff_refresh_ms = max(50.0, min(500.0, float(quote_refresh_ms)))
    if eff_max_quote_age_sec > 0.0:
        eff_refresh_ms = min(eff_refresh_ms, eff_max_quote_age_sec * 1000.0)
    eff_us_open_mult = (
        max(1.0, float(us_open_toxicity_mult))
        if us_open_toxicity_mult is not None
        else (1.8 if mm_v31_hip3_growth else 1.5)
    )
    extra_as_overrides: dict[str, Any] = {}
    if gamma is not None:
        extra_as_overrides["gamma"] = max(0.001, float(gamma))
    if fast_scratch_age_sec is not None:
        extra_as_overrides["fast_scratch_age_sec"] = max(1.0, float(fast_scratch_age_sec))
        extra_as_overrides["fast_scratch_skew_mult"] = 2.5
    common_param_kwargs: dict[str, Any] = {
        "maker_fee_bps": eff_maker_fee,
        "hip3_growth_mode": hip3_growth_mode,
        "hip3_growth_only": eff_hip3_only,
        "quote_refresh_ms": eff_refresh_ms,
        "min_book_spread_bps": eff_min_spread,
        "exclude_compressed_majors": eff_exclude_majors,
        "max_quoting_half_spread_bps": 8.0,
        "max_quoting_half_spread_book_mult": max(0.0, float(max_quoting_half_spread_book_mult)),
        "max_quoting_half_spread_hard_cap_bps": max(0.0, float(max_quoting_half_spread_hard_cap_bps)),
        "require_fresh_calibration": bool(require_fresh_calibration),
        "paper_adverse_pause_bps": -5.0,
        "paper_adverse_pause_cooldown_min": max(0.0, float(adverse_pause_cooldown_min)),
        "us_open_toxicity_mult": eff_us_open_mult,
        "pause_on_us_open_equities": bool(pause_on_us_open_equities),
        "pause_on_weekend_equities": bool(pause_on_weekend_equities),
        "lead_pull_bps": 1.0,
        "fee_scale_min_book_spread": True,
        "tighten_unloading_quote_on_inventory": True,
        "continuous_funding_skew_beta": 0.50,
        "require_book_half_spread_ge_calibrated": bool(require_book_half_spread_ge_calibrated),
        "asset_vol_warn_sigma_1s_bps": max(0.0, float(asset_vol_warn_sigma_1s_bps)),
        "asset_vol_halt_sigma_1s_bps": max(0.0, float(asset_vol_halt_sigma_1s_bps)),
        "asia_toxicity_mult": max(1.0, float(asia_toxicity_mult)),
        "weekend_spread_mult": max(1.0, float(weekend_spread_mult)),
        "max_quote_age_sec": eff_max_quote_age_sec,
        **extra_as_overrides,
    }
    params = (
        mm.ASParams.mm_v31_hip3_growth(**common_param_kwargs)
        if mm_v31_hip3_growth
        else mm.ASParams(**common_param_kwargs)
    )
    liq_biases = load_liq_cascade_biases(data_root)
    h2_wall_biases = onchain.load_h2_liq_wall_biases(data_root)
    for h2_coin, h2_bias in h2_wall_biases.items():
        prev_bias = liq_biases.get(h2_coin)
        if prev_bias is None or abs(h2_bias) > abs(prev_bias):
            liq_biases[h2_coin] = h2_bias
    h6_biases = onchain.load_h6_mark_oracle_biases(data_root)
    with httpx.Client(timeout=httpx.Timeout(10.0, connect=5.0)) as client:
        hip3_markets: list[Any] | None = None
        hip3_snapshot_mono: float | None = None
        hip3_fetch_attempted = False
        if is_auto:
            hip3_snapshot_mono = time.monotonic()
            hip3_markets = _fetch_hip3_markets_safe(client)
            hip3_fetch_attempted = True
            shared_hip3_markets: Sequence[Any] = hip3_markets if hip3_markets is not None else ()
            cal_ic_map: dict[str, float] = {}
            cal_min_half_map: dict[str, float] = {}
            cal_sig1s_map: dict[str, float] = {}
            cal_fee_map: dict[str, float] = {
                str(getattr(m, "full_symbol", "")): float(getattr(m, "est_maker_fee_bps", mm.HIP3_GROWTH_MAKER_FEE_BPS))
                for m in shared_hip3_markets
                if str(getattr(m, "full_symbol", ""))
            }
            cal_p = data_root / "hl_mm_calibration" / "calibration.json"
            if cal_p.is_file():
                try:
                    c_doc = json.loads(cal_p.read_text(encoding="utf-8"))
                    if isinstance(c_doc, dict):
                        for ck, cv in c_doc.items():
                            if not isinstance(cv, dict):
                                continue
                            if cv.get("implied_min_half_spread_bps") is not None:
                                cal_min_half_map[str(ck)] = float(cv["implied_min_half_spread_bps"])
                            if cv.get("empirical_sigma_1s_bps") is not None:
                                cal_sig1s_map[str(ck)] = float(cv["empirical_sigma_1s_bps"])
                except Exception:
                    pass
            sum_p = data_root / out_subdir / "summary.json"
            if sum_p.is_file():
                try:
                    s_doc = json.loads(sum_p.read_text(encoding="utf-8"))
                    if isinstance(s_doc, dict) and isinstance(s_doc.get("summaries"), dict):
                        for sk, sv in s_doc["summaries"].items():
                            if isinstance(sv, dict):
                                raw_ic = sv["tkan_alpha_ic"] if sv.get("tkan_alpha_ic") is not None else sv.get("tkan_ic_5s")
                                if raw_ic is not None:
                                    cal_ic_map[str(sk)] = float(raw_ic)
                except Exception:
                    pass
            if hip3_growth_mode and eff_maker_fee > 0.0:
                coin_tuple = mm.discover_mm_target_coins(
                    client,
                    include_hip3_growth=True,
                    include_mid_liq_alts=False,
                    min_book_spread_bps=eff_min_spread,
                    hip3_min_book_spread_bps=eff_min_spread,
                    hip3_markets=shared_hip3_markets,
                    tkan_ic_by_coin=cal_ic_map or None,
                    as_min_half_spread_by_coin=cal_min_half_map or None,
                    sigma_1s_by_coin=cal_sig1s_map or None,
                    maker_fee_by_coin=cal_fee_map or None,
                    min_spread_to_vol_ratio=1.5 if cal_sig1s_map else None,
                    min_tkan_ic=-0.02 if cal_ic_map else None,
                )
            else:
                coin_tuple = mm.discover_mm_target_coins(
                    client,
                    min_book_spread_bps=eff_min_spread,
                    hip3_markets=shared_hip3_markets,
                    tkan_ic_by_coin=cal_ic_map or None,
                    as_min_half_spread_by_coin=cal_min_half_map or None,
                    sigma_1s_by_coin=cal_sig1s_map or None,
                    maker_fee_by_coin=cal_fee_map or None,
                    min_spread_to_vol_ratio=1.5 if cal_sig1s_map else None,
                    min_tkan_ic=-0.02 if cal_ic_map else None,
                )
            if eff_bootstrap_cal and coin_tuple:
                _maybe_bootstrap_missing_or_stale_calibrations(
                    data_root,
                    coin_tuple[:6],
                    max_calibration_age_hours=max_calibration_age_hours,
                    min_book_spread_bps=eff_min_spread,
                    hip3_growth_mode=bool(hip3_growth_mode),
                )
            coin_tuple = _prioritize_calibrated_coins(
                data_root,
                coin_tuple,
                hip3_growth_mode=bool(hip3_growth_mode and eff_maker_fee > 0.0),
                max_calibration_age_hours=max_calibration_age_hours,
                require_fresh_calibration=bool(require_fresh_calibration),
            )
        else:
            req_coins = tuple(c.strip() for c in raw_coins.split(",") if c.strip())
            if eff_bootstrap_cal and req_coins:
                _maybe_bootstrap_missing_or_stale_calibrations(
                    data_root,
                    req_coins,
                    max_calibration_age_hours=max_calibration_age_hours,
                    min_book_spread_bps=eff_min_spread,
                    hip3_growth_mode=bool(hip3_growth_mode),
                )
            if require_fresh_calibration and req_coins:
                uni_cli = mm.resolve_mm_universe(
                    data_root=data_root,
                    requested_coins=req_coins,
                    hip3_growth_mode=hip3_growth_mode,
                    hip3_growth_only=eff_hip3_only,
                    maker_fee_bps=eff_maker_fee,
                    require_fresh_calibration=True,
                    max_calibration_age_hours=max_calibration_age_hours,
                    persist=True,
                )
                coin_tuple = tuple(uni_cli["active_coins"])
            else:
                coin_tuple = req_coins
        if not coin_tuple:
            if not is_auto:
                raise typer.BadParameter("coins must be non-empty")
            # Restate known phantom history even when no coin is quoted: the MM tick functions that
            # also call this are never reached on this path.
            apply_mm_paper_corrections(data_root / out_subdir)
            prev_eq = 10_000.0
            sum_path = data_root / out_subdir / "summary.json"
            if sum_path.is_file():
                try:
                    prev_doc = json.loads(sum_path.read_text(encoding="utf-8"))
                    if isinstance(prev_doc, dict) and prev_doc.get("equity_usd") is not None:
                        prev_eq = float(prev_doc["equity_usd"])
                    if isinstance(prev_doc, dict):
                        # Idle on purpose (every market failed the quality gates): say so and refresh the
                        # artifact, otherwise freshness SLA reports a stalled MM. The next real tick rebuilds
                        # the payload from scratch, which drops these keys again.
                        idle_ms = int(time.time() * 1000)
                        prev_doc["idle_reason"] = "no_eligible_coins"
                        prev_doc["idle_checked_at_ms"] = idle_ms
                        prev_doc["idle_checked_at_utc"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(idle_ms / 1000))
                        write_json_atomic(sum_path, prev_doc)
                except Exception:
                    pass
            typer.echo(json.dumps({"equity_usd": prev_eq, "coins": 0, "status": "no_eligible_coins"}))
            return
        has_hip3_coins = any(":" in c for c in coin_tuple)
        if has_hip3_coins and not hip3_fetch_attempted:
            hip3_snapshot_mono = time.monotonic()
            hip3_markets = _fetch_hip3_markets_safe(client)
            hip3_fetch_attempted = True
        shared_hip3_for_helpers: Sequence[Any] | None = (
            (hip3_markets if hip3_markets is not None else ())
            if hip3_fetch_attempted
            else None
        )
        relevant_hip3_dexes = resolve_relevant_hip3_dexes(coin_tuple, hip3_markets)
        coin_hip3_dexes = tuple(
            sorted({c.split(":", 1)[0].strip() for c in coin_tuple if ":" in c and c.split(":", 1)[0].strip()})
        )
        cex_mids = fetch_cex_bbo_mids(client, coins=coin_tuple)
        cex_fetch_mono = time.monotonic()
        cex_mid_ts = {c: cex_fetch_mono for c in cex_mids}
        hip3_mids = fetch_hip3_lead_reference_mids(
            client,
            coins=coin_tuple,
            hip3_markets=shared_hip3_for_helpers,
        )
        # Preserve actual acquisition time of the pre-discovery HIP-3 snapshot so L2 probing
        # never masks an aged reference behind a freshly stamped post-discovery timestamp.
        hip3_fetch_mono = hip3_snapshot_mono if hip3_snapshot_mono is not None else time.monotonic()
        hip3_mid_ts = {c: hip3_fetch_mono for c in hip3_mids}
        merged_lead_mids = {**hip3_mids, **cex_mids}
        funding_aprs = fetch_mm_funding_apr_by_coin(
            client,
            coins=coin_tuple,
            hip3_markets=shared_hip3_for_helpers,
        )
        btc_dvol, btc_dvol_24h_ratio = (
            mm.fetch_deribit_btc_dvol(client) if enable_btc_dvol_guard else (None, None)
        )
        live_growth_mode_map: dict[str, bool] = {
            str(getattr(m, "full_symbol", "")): bool(getattr(m, "growth_mode", False))
            for m in (hip3_markets or ())
            if str(getattr(m, "full_symbol", ""))
        }
        live_fee_scale_map: dict[str, float] = {
            str(getattr(m, "full_symbol", "")): float(getattr(m, "deployer_fee_scale", 1.0))
            for m in (hip3_markets or ())
            if str(getattr(m, "full_symbol", "")) and getattr(m, "deployer_fee_scale", None) is not None
        }
        if persistent_ws:
            guard = mm.CrossVenueLeadLagGuard(pull_threshold_bps=params.lead_pull_bps)
            now_ms = int(time.time() * 1000)
            for ref_c, ref_px in merged_lead_mids.items():
                guard.update_reference(ref_c, now_ms, ref_px)

            def _refresh_lead_mids() -> dict[str, float]:
                with httpx.Client(timeout=3.0) as ref_client:
                    c_m = fetch_cex_bbo_mids(ref_client, coins=coin_tuple)
                    h_m = fetch_hip3_lead_reference_mids(
                        ref_client,
                        coins=coin_tuple,
                        dex_names=relevant_hip3_dexes,
                    )
                    return {**h_m, **c_m}

            def _refresh_funding_aprs() -> dict[str, float]:
                with httpx.Client(timeout=5.0) as fund_client:
                    return fetch_mm_funding_apr_by_coin(
                        fund_client,
                        coins=coin_tuple,
                        dex_names=coin_hip3_dexes or None,
                    )

            def _refresh_btc_dvol() -> tuple[float | None, float | None]:
                with httpx.Client(timeout=3.0) as dvol_client:
                    return mm.fetch_deribit_btc_dvol(dvol_client)

            res = asyncio.run(
                mm.run_mm_paper_ws_loop(
                    data_root,
                    coins=coin_tuple,
                    params=params,
                    out_subdir=out_subdir,
                    duration_sec=ws_duration_sec,
                    quote_refresh_ms=eff_refresh_ms,
                    state_flush_sec=state_flush_sec,
                    cex_mids=merged_lead_mids or None,
                    cex_mids_observed_ms=now_ms,
                    cex_mids_refresher=_refresh_lead_mids,
                    lead_lag_guard=guard,
                    liq_cascade_biases=liq_biases or None,
                    h6_stress_biases=h6_biases or None,
                    funding_apr_by_coin=funding_aprs or None,
                    funding_apr_refresher=_refresh_funding_aprs,
                    max_calibration_age_hours=max_calibration_age_hours,
                    growth_mode_by_coin=live_growth_mode_map or None,
                    deployer_fee_scale_by_coin=live_fee_scale_map or None,
                    btc_dvol=btc_dvol,
                    btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                    btc_dvol_refresher=(_refresh_btc_dvol if enable_btc_dvol_guard else None),
                )
            )
        else:
            warmed = warm_up_tkan_micro_burst(
                data_root,
                client,
                coins=coin_tuple,
                out_subdir=out_subdir,
            )
            cycles = max(1, int(refresh_cycles))
            interval_s = max(0.05, float(refresh_interval_sec))
            burst_refresh_ms = min(500.0, max(50.0, interval_s * 1000.0))
            if warmed > 0:
                # Bound post-warmup refresh strictly below OnlineTKANEngine.max_horizon_ms (20s)
                # so slow reference endpoints never expire the freshly primed T-KAN lag buffer.
                post_deadline = time.monotonic() + POST_WARMUP_REF_BUDGET_SEC
                with httpx.Client(timeout=httpx.Timeout(2.5, connect=1.5)) as post_ref_client:
                    new_cex = (
                        fetch_cex_bbo_mids(post_ref_client, coins=coin_tuple, deadline_mono=post_deadline)
                        if time.monotonic() < post_deadline
                        else {}
                    )
                    cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                        cex_mids,
                        cex_mid_ts,
                        new_cex,
                        now_mono=time.monotonic(),
                        max_age_s=CEX_REF_MAX_AGE_SEC,
                    )
                    new_hip3 = (
                        fetch_hip3_lead_reference_mids(
                            post_ref_client,
                            coins=coin_tuple,
                            dex_names=relevant_hip3_dexes,
                            deadline_mono=post_deadline,
                        )
                        if time.monotonic() < post_deadline
                        else {}
                    )
                    hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                        hip3_mids,
                        hip3_mid_ts,
                        new_hip3,
                        now_mono=time.monotonic(),
                        max_age_s=HIP3_REF_MAX_AGE_SEC,
                    )
                last_cex_ref_mono = time.monotonic()
                last_hip3_ref_mono = last_cex_ref_mono
            else:
                last_cex_ref_mono = cex_fetch_mono
                last_hip3_ref_mono = hip3_fetch_mono
                if has_hip3_coins and (time.monotonic() - last_hip3_ref_mono) >= HIP3_REF_REFRESH_SEC:
                    new_hip3 = fetch_hip3_lead_reference_mids(
                        client,
                        coins=coin_tuple,
                        dex_names=relevant_hip3_dexes,
                    )
                    last_hip3_ref_mono = time.monotonic()
                    hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                        hip3_mids,
                        hip3_mid_ts,
                        new_hip3,
                        now_mono=last_hip3_ref_mono,
                        max_age_s=HIP3_REF_MAX_AGE_SEC,
                    )
            res = {}
            for cycle_idx in range(cycles):
                if cycle_idx > 0:
                    time.sleep(interval_s)
                    now_mono = time.monotonic()
                    if now_mono - last_cex_ref_mono >= CEX_REF_REFRESH_SEC:
                        new_cex = fetch_cex_bbo_mids(client, coins=coin_tuple)
                        last_cex_ref_mono = time.monotonic()
                        cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                            cex_mids,
                            cex_mid_ts,
                            new_cex,
                            now_mono=last_cex_ref_mono,
                            max_age_s=CEX_REF_MAX_AGE_SEC,
                        )
                    if now_mono - last_hip3_ref_mono >= HIP3_REF_REFRESH_SEC:
                        new_hip3 = fetch_hip3_lead_reference_mids(
                            client,
                            coins=coin_tuple,
                            dex_names=relevant_hip3_dexes,
                        )
                        last_hip3_ref_mono = time.monotonic()
                        hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                            hip3_mids,
                            hip3_mid_ts,
                            new_hip3,
                            now_mono=last_hip3_ref_mono,
                            max_age_s=HIP3_REF_MAX_AGE_SEC,
                        )
                tick_now_mono = time.monotonic()
                cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                    cex_mids,
                    cex_mid_ts,
                    None,
                    now_mono=tick_now_mono,
                    max_age_s=CEX_REF_MAX_AGE_SEC,
                )
                hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                    hip3_mids,
                    hip3_mid_ts,
                    None,
                    now_mono=tick_now_mono,
                    max_age_s=HIP3_REF_MAX_AGE_SEC,
                )
                merged_lead_mids = {**hip3_mids, **cex_mids}
                res = mm.run_mm_paper_queue_tick(
                    data_root,
                    client=client,
                    coins=coin_tuple,
                    out_subdir=out_subdir,
                    params=params,
                    cex_mids=merged_lead_mids or None,
                    liq_cascade_biases=liq_biases or None,
                    funding_apr_by_coin=funding_aprs or None,
                    max_calibration_age_hours=max_calibration_age_hours,
                    quote_refresh_ms=burst_refresh_ms,
                    growth_mode_by_coin=live_growth_mode_map or None,
                    deployer_fee_scale_by_coin=live_fee_scale_map or None,
                    h6_stress_biases=h6_biases or None,
                    btc_dvol=btc_dvol,
                    btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                )
    typer.echo(json.dumps({"equity_usd": res.get("equity_usd"), "coins": len(res.get("summaries") or {})}))


if __name__ == "__main__":
    app()
