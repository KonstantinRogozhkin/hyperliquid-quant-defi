"""Hyperliquid WebSocket L2 + Trades recorder and passive ALO fill / markout analyzer.

Read-only public market data (``wss://api.hyperliquid.xyz/ws``); zero auth, zero orders.
Measures real tick-by-tick microstructure:
* bid-ask spread, top-of-book & top-5 liquidity, update frequency, OBI predictability;
* queue-aware passive ``ALO`` (post-only) limit-order fill rate;
* post-fill signed markout at +5s / +30s / +60s (adverse selection);
* net effective execution cost of passive ``ALO`` (with taker fallback on timeout) vs pure taker.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

MAINNET_WS_URL = "wss://api.hyperliquid.xyz/ws"
TESTNET_WS_URL = "wss://api.hyperliquid-testnet.xyz/ws"
SIDE_MAP = {"B": "buy", "A": "sell"}


# --------------------------------------------------------------------------- message parsers


def parse_l2_message(data: dict[str, Any], recv_ms: int) -> dict[str, Any] | None:
    """Parse one Hyperliquid ``l2Book`` WebSocket payload into a flat tick row."""
    coin = data.get("coin")
    levels = data.get("levels")
    if not coin or not (isinstance(levels, list) and len(levels) == 2 and levels[0] and levels[1]):
        return None
    bids, asks = levels[0][:5], levels[1][:5]
    best_bid = float(bids[0]["px"])
    best_ask = float(asks[0]["px"])
    if best_bid <= 0 or best_ask <= 0 or best_ask < best_bid:
        return None
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = (best_ask - best_bid) / mid * 1e4
    bid_sz1 = float(bids[0]["sz"])
    ask_sz1 = float(asks[0]["sz"])
    bid_usd1 = best_bid * bid_sz1
    ask_usd1 = best_ask * ask_sz1
    bid_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in bids)
    ask_usd5 = sum(float(lv["px"]) * float(lv["sz"]) for lv in asks)
    tot1 = bid_sz1 + ask_sz1
    tot5 = bid_usd5 + ask_usd5
    return {
        "recv_ms": int(recv_ms),
        "book_time_ms": int(data.get("time", recv_ms)),
        "coin": str(coin),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_px": mid,
        "spread_bps": spread_bps,
        "bid_sz1": bid_sz1,
        "ask_sz1": ask_sz1,
        "bid_usd1": bid_usd1,
        "ask_usd1": ask_usd1,
        "bid_usd5": bid_usd5,
        "ask_usd5": ask_usd5,
        "imbalance1": (bid_sz1 - ask_sz1) / tot1 if tot1 > 0 else 0.0,
        "imbalance5": (bid_usd5 - ask_usd5) / tot5 if tot5 > 0 else 0.0,
    }


def parse_bbo_message(data: dict[str, Any], recv_ms: int, depth: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Parse one ``bbo`` WebSocket payload into the same flat tick row as :func:`parse_l2_message`.

    Hyperliquid pushes ``bbo`` on every block where the top of book changes, while the public
    ``l2Book`` feed arrives only every several seconds. Top-of-book price and queue size come from
    ``bbo``; 5-level depth and imbalance are carried from the latest ``l2Book`` row (``depth``).
    """
    coin = data.get("coin")
    bbo = data.get("bbo")
    if not coin or not (isinstance(bbo, list) and len(bbo) == 2 and bbo[0] and bbo[1]):
        return None
    best_bid = float(bbo[0]["px"])
    best_ask = float(bbo[1]["px"])
    if best_bid <= 0 or best_ask <= 0 or best_ask < best_bid:
        return None
    bid_sz1 = float(bbo[0]["sz"])
    ask_sz1 = float(bbo[1]["sz"])
    mid = 0.5 * (best_bid + best_ask)
    tot1 = bid_sz1 + ask_sz1
    depth = depth or {}
    bid_usd1 = best_bid * bid_sz1
    ask_usd1 = best_ask * ask_sz1
    raw_bid5 = float(depth.get("bid_usd5", float("nan")))
    raw_ask5 = float(depth.get("ask_usd5", float("nan")))
    return {
        "recv_ms": int(recv_ms),
        "book_time_ms": int(data.get("time", recv_ms)),
        "coin": str(coin),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_px": mid,
        "spread_bps": (best_ask - best_bid) / mid * 1e4,
        "bid_sz1": bid_sz1,
        "ask_sz1": ask_sz1,
        "bid_usd1": bid_usd1,
        "ask_usd1": ask_usd1,
        "bid_usd5": max(bid_usd1, raw_bid5) if math.isfinite(raw_bid5) else float("nan"),
        "ask_usd5": max(ask_usd1, raw_ask5) if math.isfinite(raw_ask5) else float("nan"),
        "imbalance1": (bid_sz1 - ask_sz1) / tot1 if tot1 > 0 else 0.0,
        "imbalance5": float(depth.get("imbalance5", 0.0)),
        "source": "bbo",
    }


def parse_trades_message(items: list[dict[str, Any]], recv_ms: int) -> list[dict[str, Any]]:
    """Parse one Hyperliquid ``trades`` WebSocket payload into normalized trade rows."""
    out: list[dict[str, Any]] = []
    for item in items:
        coin = item.get("coin")
        if not coin:
            continue
        px = float(item["px"])
        sz = float(item["sz"])
        out.append(
            {
                "recv_ms": int(recv_ms),
                "trade_time_ms": int(item.get("time", recv_ms)),
                "coin": str(coin),
                "side": SIDE_MAP.get(str(item.get("side", "")), str(item.get("side", ""))),
                "px": px,
                "sz": sz,
                "notional_usd": px * sz,
                "tid": int(item.get("tid", 0)),
            }
        )
    return out


# --------------------------------------------------------------------------- WebSocket recorder


async def record_hl_microstructure(
    coins: list[str],
    *,
    duration_sec: float = 180.0,
    output_dir: Path,
    ws_url: str = MAINNET_WS_URL,
) -> dict[str, Any]:
    """Subscribe to public HL ``bbo``, ``l2Book`` and ``trades`` feeds for ``duration_sec`` and save parquet.

    ``l2_ticks.parquet`` holds top-of-book ticks from ``bbo`` (``source="bbo"``) enriched with the
    latest 5-level depth; the sparse ``l2Book`` snapshots themselves are kept with ``source="l2Book"``.
    """
    import websockets

    l2_rows: list[dict[str, Any]] = []
    last_depth: dict[str, dict[str, Any]] = {}
    trade_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    deadline = started + duration_sec
    last_ping = started

    async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024) as ws:
        for coin in coins:
            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "bbo", "coin": coin}}))
            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": coin}}))
            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}))

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            now_mono = time.monotonic()
            if now_mono - last_ping >= 25.0:
                await ws.send(json.dumps({"method": "ping"}))
                last_ping = now_mono
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(2.0, remaining))
            except asyncio.TimeoutError:
                continue
            recv_ms = int(time.time() * 1000)
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            channel = msg.get("channel")
            data = msg.get("data")
            if channel == "bbo" and isinstance(data, dict):
                row = parse_bbo_message(data, recv_ms, last_depth.get(str(data.get("coin"))))
                if row is not None:
                    l2_rows.append(row)
            elif channel == "l2Book" and isinstance(data, dict):
                row = parse_l2_message(data, recv_ms)
                if row is not None:
                    last_depth[row["coin"]] = row
                    l2_rows.append({**row, "source": "l2Book"})
            elif channel == "trades" and isinstance(data, list):
                trade_rows.extend(parse_trades_message(data, recv_ms))

    output_dir.mkdir(parents=True, exist_ok=True)
    l2_df = pd.DataFrame(l2_rows)
    trades_df = pd.DataFrame(trade_rows)
    if not trades_df.empty and "tid" in trades_df.columns:
        trades_df = trades_df.drop_duplicates(subset=["coin", "tid", "trade_time_ms"]).reset_index(drop=True)
    l2_path = output_dir / "l2_ticks.parquet"
    l2_tmp = l2_path.with_suffix(".parquet.tmp")
    l2_df.to_parquet(l2_tmp, index=False)
    l2_tmp.replace(l2_path)

    trades_path = output_dir / "trades.parquet"
    trades_tmp = trades_path.with_suffix(".parquet.tmp")
    trades_df.to_parquet(trades_tmp, index=False)
    trades_tmp.replace(trades_path)

    meta = {
        "coins": coins,
        "duration_sec": round(time.monotonic() - started, 2),
        "l2_rows": len(l2_df),
        "trade_rows": len(trades_df),
        "output_dir": str(output_dir),
    }
    meta_path = output_dir / "recording_meta.json"
    meta_tmp = meta_path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_tmp.replace(meta_path)
    return meta


# --------------------------------------------------------------------------- ALO fill & markout analyzer


@dataclass(frozen=True, slots=True)
class CoinMicrostructureReport:
    coin: str
    l2_updates: int
    trades_count: int
    duration_sec: float
    median_spread_bps: float
    p90_spread_bps: float
    median_top1_usd: float
    median_top5_usd: float
    obi5_corr_5s: float
    alo_trials: int
    alo_fill_rate: float
    alo_median_fill_sec: float
    markout_5s_bps: float
    markout_30s_bps: float
    markout_60s_bps: float
    maker_eff_cost_bps: float  # effective cost (negative = cost, positive = edge) including maker fee & timeout fallback
    taker_eff_cost_bps: float  # pure taker cost (-0.5*spread - taker_fee)
    alo_savings_bps: float
    replenishment_half_life_sec: float = 0.0
    concave_impact_eta: float = 0.5
    concave_impact_coeff_bps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_book_replenishment_and_concave_impact(
    l2_coin: pd.DataFrame,
    trades_coin: pd.DataFrame,
    *,
    impact_horizon_ms: int = 5_000,
    max_recovery_ms: int = 15_000,
) -> dict[str, float]:
    """Estimate order-book replenishment half-life and concave price-impact exponent (De Carvalho et al., 2026).

    Fits:
    1. ``replenishment_half_life_sec``: median time for top-5 L2 liquidity to recover 50% of its drop
       following large aggressive trade impulses (``>= p90`` trade notional).
    2. ``|Delta mid_{5s}| (bps) = coeff * (Q_usd / top5_usd) ** eta`` via log-log OLS with ``eta``
       clamped to ``[0.35, 0.85]`` (classic square-root concave impact ``eta = 0.5`` fallback).
    """
    if l2_coin.empty or trades_coin.empty or len(l2_coin) < 5 or len(trades_coin) < 5:
        return {"replenishment_half_life_sec": 2.0, "concave_impact_eta": 0.5, "concave_impact_coeff_bps": 0.0}

    l2 = l2_coin.sort_values("recv_ms").reset_index(drop=True)
    tr = trades_coin.sort_values("recv_ms").reset_index(drop=True)
    times = l2["recv_ms"].to_numpy(dtype="int64")
    mids = l2["mid_px"].to_numpy(dtype=float)
    b1 = l2["bid_usd1"].to_numpy(dtype=float)
    a1 = l2["ask_usd1"].to_numpy(dtype=float)
    raw_b5 = l2["bid_usd5"].to_numpy(dtype=float) if "bid_usd5" in l2.columns else b1
    raw_a5 = l2["ask_usd5"].to_numpy(dtype=float) if "ask_usd5" in l2.columns else a1
    b5 = np.where(np.isfinite(raw_b5) & (raw_b5 > 0), raw_b5, b1)
    a5 = np.where(np.isfinite(raw_a5) & (raw_a5 > 0), raw_a5, a1)
    depth5 = np.minimum(b5, a5)

    tr_times = tr["recv_ms"].to_numpy(dtype="int64")
    tr_usd = tr["notional_usd"].to_numpy(dtype=float)
    valid_tr = tr_usd[np.isfinite(tr_usd) & (tr_usd > 0)]
    if len(valid_tr) < 5:
        return {"replenishment_half_life_sec": 2.0, "concave_impact_eta": 0.5, "concave_impact_coeff_bps": 0.0}

    # 1. Replenishment half-life after >= p90 trade impulses
    p90_usd = float(np.percentile(valid_tr, 90))
    half_lives: list[float] = []
    for t_ms, q_usd in zip(tr_times, tr_usd, strict=False):
        if not math.isfinite(q_usd) or q_usd < p90_usd:
            continue
        i0 = int(np.searchsorted(times, int(t_ms), side="right")) - 1
        if i0 < 0 or i0 >= len(times) - 2:
            continue
        d0 = float(depth5[i0])
        if d0 <= 0:
            continue
        i_drop_end = int(np.searchsorted(times, int(t_ms) + 1_500, side="right"))
        sl_drop = depth5[i0 : max(i0 + 2, i_drop_end)]
        min_rel = int(np.argmin(sl_drop))
        d_min = float(sl_drop[min_rel])
        drop_amt = d0 - d_min
        if drop_amt <= 0.05 * d0:
            continue
        i_min = i0 + min_rel
        t_min = int(times[i_min])
        target_rec = d_min + 0.5 * drop_amt
        i_rec_end = int(np.searchsorted(times, t_min + max_recovery_ms, side="right"))
        for k in range(i_min + 1, min(len(times), i_rec_end)):
            if float(depth5[k]) >= target_rec:
                hl_s = max(0.05, (int(times[k]) - t_min) / 1000.0)
                half_lives.append(hl_s)
                break

    rep_hl_sec = float(np.median(half_lives)) if half_lives else 2.0

    # 2. Concave price-impact fit |r_5s| ~ coeff * (Q / depth5) ** eta
    log_x: list[float] = []
    log_y: list[float] = []
    for t_ms, q_usd in zip(tr_times, tr_usd, strict=False):
        if not math.isfinite(q_usd) or q_usd <= 0:
            continue
        i0 = int(np.searchsorted(times, int(t_ms), side="right")) - 1
        if i0 < 0 or int(t_ms) + impact_horizon_ms > int(times[-1]):
            continue
        m0 = float(mids[i0])
        d0 = float(depth5[i0])
        m_fwd = _lookup_mid_at(times, mids, int(t_ms) + impact_horizon_ms)
        if m0 <= 0 or d0 <= 0 or not math.isfinite(m_fwd):
            continue
        abs_ret_bps = abs(m_fwd - m0) / m0 * 1e4
        ratio = q_usd / d0
        if abs_ret_bps >= 0.05 and ratio > 1e-6:
            log_x.append(math.log(ratio))
            log_y.append(math.log(abs_ret_bps))

    if len(log_x) >= 8 and float(np.std(log_x)) > 1e-6:
        lx = np.asarray(log_x, dtype=float)
        ly = np.asarray(log_y, dtype=float)
        xm = float(np.mean(lx))
        ym = float(np.mean(ly))
        denom = float(np.sum((lx - xm) ** 2))
        raw_eta = float(np.sum((lx - xm) * (ly - ym)) / denom) if denom > 1e-12 else 0.5
        eta = min(0.85, max(0.35, raw_eta))
        intercept = ym - eta * xm
        coeff_bps = min(250.0, max(0.1, math.exp(min(6.0, max(-4.0, intercept)))))
    else:
        eta = 0.5
        coeff_bps = float(np.median([ math.exp(y - 0.5 * x) for x, y in zip(log_x, log_y, strict=False) ])) if log_x else 0.0
        coeff_bps = min(250.0, max(0.0, coeff_bps))

    return {
        "replenishment_half_life_sec": round(rep_hl_sec, 3),
        "concave_impact_eta": round(eta, 4),
        "concave_impact_coeff_bps": round(coeff_bps, 3),
    }


def _lookup_mid_at(times: np.ndarray, mids: np.ndarray, target_ms: int) -> float:
    idx = int(np.searchsorted(times, target_ms, side="right")) - 1
    if idx < 0 or idx >= len(mids):
        return float("nan")
    return float(mids[idx])


def simulate_passive_alo_coin(
    l2_coin: pd.DataFrame,
    trades_coin: pd.DataFrame,
    *,
    order_usd: float = 5_000.0,
    sample_interval_sec: float = 5.0,
    timeout_sec: float = 60.0,
    hl_maker_fee_bps: float = 1.5,
    hl_taker_fee_bps: float = 4.5,
) -> CoinMicrostructureReport:
    """Simulate queue-aware passive ``ALO`` limit orders and measure +5s/+30s/+60s markout."""
    l2 = l2_coin.sort_values("recv_ms").reset_index(drop=True)
    first_book_recv_ms = int(l2["recv_ms"].iloc[0]) if not l2.empty else 0
    first_book_time_ms = (
        int(l2["book_time_ms"].min()) if ("book_time_ms" in l2.columns and not l2.empty) else first_book_recv_ms
    )
    if not trades_coin.empty:
        tr = trades_coin.sort_values("recv_ms").reset_index(drop=True)
        keep_tr = tr["recv_ms"] >= first_book_recv_ms
        if "trade_time_ms" in tr.columns:
            keep_tr = keep_tr & (tr["trade_time_ms"] >= first_book_time_ms - 1_000)
        tr = tr[keep_tr].reset_index(drop=True)
    else:
        tr = pd.DataFrame()
    coin = str(l2["coin"].iloc[0])

    times = l2["recv_ms"].to_numpy(dtype="int64")
    mids = l2["mid_px"].to_numpy(dtype=float)
    bids = l2["best_bid"].to_numpy(dtype=float)
    asks = l2["best_ask"].to_numpy(dtype=float)
    bid_usd1 = l2["bid_usd1"].to_numpy(dtype=float)
    ask_usd1 = l2["ask_usd1"].to_numpy(dtype=float)
    imb5 = l2["imbalance5"].to_numpy(dtype=float)
    duration_sec = max(1.0, (times[-1] - times[0]) / 1000.0) if len(times) > 1 else 1.0

    # OBI5 predictive correlation with 5-second forward mid return
    fwd5_rets, imb_vals = [], []
    for i in range(0, len(times), max(1, len(times) // 500)):
        t_fwd = int(times[i]) + 5_000
        if t_fwd > int(times[-1]):
            break
        m_fwd = _lookup_mid_at(times, mids, t_fwd)
        if math.isfinite(m_fwd) and mids[i] > 0:
            fwd5_rets.append((m_fwd / mids[i] - 1.0) * 1e4)
            imb_vals.append(float(imb5[i]))
    if len(fwd5_rets) >= 10 and np.std(imb_vals) > 1e-9 and np.std(fwd5_rets) > 1e-9:
        obi_corr = float(np.corrcoef(imb_vals, fwd5_rets)[0, 1])
    else:
        obi_corr = 0.0

    tr_times = tr["recv_ms"].to_numpy(dtype="int64") if not tr.empty else np.empty(0, dtype="int64")
    tr_px = tr["px"].to_numpy(dtype=float) if not tr.empty else np.empty(0, dtype=float)
    tr_side = tr["side"].to_numpy(dtype=object) if not tr.empty else np.empty(0, dtype=object)
    tr_usd = tr["notional_usd"].to_numpy(dtype=float) if not tr.empty else np.empty(0, dtype=float)

    # Sample passive ALO trials across the recording (leave 60s tail for +60s markout if possible)
    max_markout_ms = 60_000
    last_start_ms = int(times[-1]) - min(int(timeout_sec * 1000), max(10_000, int(duration_sec * 1000 // 3)))
    step_ms = int(sample_interval_sec * 1000)

    fill_times_sec: list[float] = []
    fill_arrival_improvements: list[float] = []
    mk5, mk30, mk60 = [], [], []
    timeout_drifts: list[float] = []
    trials = 0
    fills = 0

    t_cursor = int(times[0])
    while t_cursor <= last_start_ms:
        l2_idx = int(np.searchsorted(times, t_cursor, side="right")) - 1
        if l2_idx < 0:
            t_cursor += step_ms
            continue
        t_end = t_cursor + int(timeout_sec * 1000)
        tr_lo = int(np.searchsorted(tr_times, t_cursor, side="left"))
        tr_hi = int(np.searchsorted(tr_times, t_end, side="right"))
        m_start = float(mids[l2_idx])

        # Test both a passive buy at best_bid and a passive sell at best_ask
        for side in ("buy", "sell"):
            trials += 1
            limit_px = float(bids[l2_idx]) if side == "buy" else float(asks[l2_idx])
            tol = max(1e-12, 1e-9 * abs(limit_px))
            queue_ahead_usd = float(bid_usd1[l2_idx]) if side == "buy" else float(ask_usd1[l2_idx])
            needed_usd = queue_ahead_usd + order_usd
            consumed_usd = 0.0
            fill_ms: int | None = None
            sgn = 1.0 if side == "buy" else -1.0

            for k in range(tr_lo, tr_hi):
                px = float(tr_px[k])
                if side == "buy":
                    if px < limit_px - tol:
                        fill_ms = int(tr_times[k])
                        break
                    if abs(px - limit_px) <= tol and tr_side[k] == "sell":
                        consumed_usd += float(tr_usd[k])
                        if consumed_usd >= needed_usd:
                            fill_ms = int(tr_times[k])
                            break
                else:
                    if px > limit_px + tol:
                        fill_ms = int(tr_times[k])
                        break
                    if abs(px - limit_px) <= tol and tr_side[k] == "buy":
                        consumed_usd += float(tr_usd[k])
                        if consumed_usd >= needed_usd:
                            fill_ms = int(tr_times[k])
                            break

            if fill_ms is not None:
                fills += 1
                fill_times_sec.append((fill_ms - t_cursor) / 1000.0)
                if m_start > 0:
                    fill_arrival_improvements.append(sgn * (m_start - limit_px) / m_start * 1e4)
                for horizon_ms, bucket in ((5_000, mk5), (30_000, mk30), (max_markout_ms, mk60)):
                    if fill_ms + horizon_ms <= int(times[-1]):
                        m_after = _lookup_mid_at(times, mids, fill_ms + horizon_ms)
                        if math.isfinite(m_after):
                            bucket.append(sgn * (m_after - limit_px) / limit_px * 1e4)
            elif m_start > 0:
                m_timeout = _lookup_mid_at(times, mids, min(t_end, int(times[-1])))
                if math.isfinite(m_timeout):
                    # Unfilled ALO order must chase as taker at t_end: if price ran away in sgn direction,
                    # -sgn * (m_timeout - m_start) / m_start * 1e4 < 0 is adverse chase drift vs arrival mid.
                    timeout_drifts.append(-sgn * (m_timeout - m_start) / m_start * 1e4)

        t_cursor += step_ms

    med_sp = float(l2["spread_bps"].median())
    p90_sp = float(l2["spread_bps"].quantile(0.90))
    med_top1 = float(np.median(np.minimum(bid_usd1, ask_usd1)))
    top5 = np.minimum(l2["bid_usd5"].to_numpy(dtype=float), l2["ask_usd5"].to_numpy(dtype=float))
    med_top5 = float(np.nanmedian(top5)) if np.isfinite(top5).any() else float("nan")
    fill_rate = float(fills / trials) if trials > 0 else 0.0
    med_fill_s = float(np.median(fill_times_sec)) if fill_times_sec else float("nan")
    m5 = float(np.mean(mk5)) if mk5 else float("nan")
    m30 = float(np.mean(mk30)) if mk30 else float("nan")
    m60 = float(np.mean(mk60)) if mk60 else float("nan")

    # Perold (1988) Implementation Shortfall vs single arrival mid m_start (negative = cost):
    # Filled ALO orders capture half-spread (sgn * (m_start - limit_px) / m_start) minus maker fee,
    # while unfilled orders suffer timeout chase drift vs m_start + cross spread as taker.
    # (Adding post-fill markout mk30 AND unfilled timeout_drift would double-count adverse selection by 2x.)
    taker_cost = -0.5 * med_sp - hl_taker_fee_bps
    fill_capture_bps = float(np.mean(fill_arrival_improvements)) if fill_arrival_improvements else (0.5 * med_sp)
    timeout_drift_pnl = float(np.mean(timeout_drifts)) if timeout_drifts else 0.0
    maker_eff = fill_rate * (fill_capture_bps - hl_maker_fee_bps) + (1.0 - fill_rate) * (taker_cost + timeout_drift_pnl)
    savings = maker_eff - taker_cost
    resilience = estimate_book_replenishment_and_concave_impact(l2, tr)

    return CoinMicrostructureReport(
        coin=coin,
        l2_updates=len(l2),
        trades_count=len(tr),
        duration_sec=round(duration_sec, 1),
        median_spread_bps=med_sp,
        p90_spread_bps=p90_sp,
        median_top1_usd=med_top1,
        median_top5_usd=med_top5,
        obi5_corr_5s=obi_corr,
        alo_trials=trials,
        alo_fill_rate=fill_rate,
        alo_median_fill_sec=med_fill_s,
        markout_5s_bps=m5,
        markout_30s_bps=m30,
        markout_60s_bps=m60,
        maker_eff_cost_bps=maker_eff,
        taker_eff_cost_bps=taker_cost,
        alo_savings_bps=savings,
        replenishment_half_life_sec=resilience["replenishment_half_life_sec"],
        concave_impact_eta=resilience["concave_impact_eta"],
        concave_impact_coeff_bps=resilience["concave_impact_coeff_bps"],
    )


def analyze_recording(
    recording_dir: Path,
    *,
    order_usd: float = 5_000.0,
    sample_interval_sec: float = 5.0,
    timeout_sec: float = 60.0,
) -> list[CoinMicrostructureReport]:
    """Analyze all recorded coins in ``recording_dir``."""
    l2_df = pd.read_parquet(recording_dir / "l2_ticks.parquet")
    trades_path = recording_dir / "trades.parquet"
    trades_df = pd.read_parquet(trades_path) if trades_path.exists() else pd.DataFrame()
    reports: list[CoinMicrostructureReport] = []
    if l2_df.empty or "coin" not in l2_df.columns:
        return reports
    for coin in sorted(l2_df["coin"].unique().tolist()):
        l2_c = l2_df[l2_df["coin"] == coin]
        if "source" in l2_c.columns and (l2_c["source"] == "bbo").any():
            # Top-of-book state from the per-block bbo feed; sparse l2Book snapshots would make
            # the simulated limit price and queue several seconds stale.
            l2_c = l2_c[l2_c["source"] == "bbo"]
        tr_c = trades_df[trades_df["coin"] == coin] if not trades_df.empty and "coin" in trades_df.columns else pd.DataFrame()
        if not tr_c.empty:
            # Drop WS trade replay prints received before the first book tick or stamped before recording start.
            first_recv_ms = int(l2_c["recv_ms"].min())
            keep_mask = tr_c["recv_ms"] >= first_recv_ms
            if "trade_time_ms" in tr_c.columns:
                ts_ref_col = "book_time_ms" if "book_time_ms" in l2_c.columns else "recv_ms"
                keep_mask = keep_mask & (tr_c["trade_time_ms"] >= int(l2_c[ts_ref_col].min()) - 1_000)
            tr_c = tr_c[keep_mask]
        reports.append(
            simulate_passive_alo_coin(
                l2_c,
                tr_c,
                order_usd=order_usd,
                sample_interval_sec=sample_interval_sec,
                timeout_sec=timeout_sec,
            )
        )
    return reports
