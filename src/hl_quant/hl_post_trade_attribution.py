"""Post-trade PnL attribution, maker fill-rate, markout & liquidation-risk audit for Hyperliquid.

Read-only analytics over ``userFills``, ``userFunding``, ``clearinghouseState``,
``spotClearinghouseState``, ``openOrders``, live ``l2Book`` mids, and the local
``hl_testnet_audit.jsonl`` order log. Never places or cancels orders.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from hl_quant.domain.instruments import canonicalize_coin, is_hip3_growth_market
from hl_quant.hl_testnet_executor import extract_hl_order_statuses, load_logged_order_oids

TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"


@dataclass(frozen=True, slots=True)
class CoinAttribution:
    coin: str
    position_sz: float
    position_usd: float
    entry_px: float | None  # None for flat coins (no open position)
    current_mid: float | None  # None when allMids has no price for the coin
    leverage_mode: str
    liq_px: float | None
    liq_distance_pct: float | None
    fills_count: int
    fill_volume_usd: float
    maker_share_pct: float
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    funding_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    vw_markout_bps: float | None  # true post-fill markout at MARKOUT_HORIZON_MS (None if no series)
    adl_rank_score: float | None = None
    vw_mark_drift_bps: float | None = None  # fill px vs CURRENT mid (directional drift, not execution quality)
    markout_fills_used: int = 0
    vw_deconfounded_markout_bps: float | None = None
    vw_market_confounding_bps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PostTradeAttribution:
    account_address: str
    observed_at_ms: int
    equity_usd: float
    perps_equity_usd: float
    spot_usdc_usd: float
    open_positions_count: int
    open_orders_count: int
    total_fills: int
    total_volume_usd: float
    maker_volume_share_pct: float
    effective_fee_bps: float
    audit_orders_placed: int
    audit_orders_filled: int
    audit_orders_resting: int
    real_alo_fill_rate_pct: float | None
    realized_price_pnl_usd: float
    unrealized_price_pnl_usd: float
    funding_pnl_usd: float
    fees_usd: float
    net_attributed_pnl_usd: float
    vw_markout_bps: float | None
    min_liq_distance_pct: float | None
    liq_warnings: list[str]
    per_coin: list[CoinAttribution]
    paper_comparison: dict[str, Any] | None
    adl_warnings: list[str] = field(default_factory=list)
    api_reqs_per_usd_vol: float | None = None
    api_quota_health: str = "OK"
    vw_mark_drift_bps: float | None = None
    markout_horizon_s: int = 60
    markout_fills_used: int = 0
    audit_actions_count: int = 0  # placements (incl. rejected ALO) + cancels from the audit log
    audit_fill_volume_usd: float = 0.0  # volume of fills belonging to audited orders only
    mixed_account_warning: str = ""
    withdrawable_usd: float = 0.0
    deposited_capital_usd: float = 0.0
    net_external_flow_usd: float | None = None
    account_return_pct: float = 0.0
    vw_deconfounded_markout_bps: float | None = None
    vw_market_confounding_bps: float | None = None
    illiquid_fills_gt_100bps_drift_count: int = 0
    windowed_attribution: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        obs_utc = (
            datetime.fromtimestamp(self.observed_at_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if self.observed_at_ms > 0
            else None
        )
        return {
            **{k: v for k, v in asdict(self).items() if k != "per_coin"},
            "observed_at_utc": obs_utc,
            "per_coin": [c.to_dict() for c in self.per_coin],
        }


MARKOUT_HORIZON_MS = 60_000
MARKOUT_LOOKBACK_MS = 72 * 3_600_000  # 4,320 1m bars, safely inside HL candleSnapshot's 5,000-bar cap
MARKOUT_CACHE_MAX_ENTRIES = 10_000


def _is_spot_fill_coin(coin: str) -> bool:
    """True for Hyperliquid Spot fill symbols (e.g. ``@107`` or ``PURR/USDC``)."""
    return coin.startswith("@") or ("/" in coin)


def _parse_growth_mode_flag(raw: Any) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    tok = str(raw).strip().lower()
    if tok in {"enabled", "true", "1", "yes", "on", "growth"}:
        return True
    if tok in {"disabled", "false", "0", "no", "off", "standard"}:
        return False
    return None


def _build_growth_lookup(
    raw: Iterable[str] | Mapping[str, Any] | None,
) -> tuple[dict[str, bool], set[str]]:
    flag_map: dict[str, bool] = {}
    coin_set: set[str] = set()
    if raw is None:
        return flag_map, coin_set
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            parsed = _parse_growth_mode_flag(v)
            if parsed is None:
                continue
            k_str = str(k or "").strip()
            if not k_str:
                continue
            flag_map[k_str] = parsed
            flag_map[k_str.upper()] = parsed
            ck = canonicalize_coin(k_str).upper()
            if ck:
                flag_map[ck] = parsed
    elif not isinstance(raw, (str, bytes)):
        for item in raw:
            k_str = str(item or "").strip()
            if not k_str:
                continue
            coin_set.add(k_str)
            coin_set.add(k_str.upper())
            ck = canonicalize_coin(k_str).upper()
            if ck:
                coin_set.add(ck)
    return flag_map, coin_set


def is_fill_growth_mode(
    fill: Mapping[str, Any] | None,
    coin: str,
    *,
    is_growth_mode: bool = False,
    growth_mode_by_coin: Mapping[str, Any] | None = None,
    growth_mode_coins: Iterable[str] | Mapping[str, Any] | None = None,
) -> bool:
    """Determine whether a fill/coin carries HIP-3 Growth Mode (-90% API volume weight: 0.1x vs 1.0x)."""
    if is_growth_mode:
        return True
    if isinstance(fill, Mapping):
        for key in ("growthMode", "is_growth_mode", "hip3_growth_mode"):
            if key in fill and fill.get(key) is not None:
                parsed = _parse_growth_mode_flag(fill.get(key))
                if parsed is not None:
                    return parsed
    c_clean = str(coin or "").strip()
    if not c_clean:
        return False
    c_upper = c_clean.upper()
    c_canon = canonicalize_coin(c_clean).upper()

    explicit_map, explicit_set = _build_growth_lookup(growth_mode_coins)
    for k in (c_clean, c_upper, c_canon):
        if k and k in explicit_map:
            return explicit_map[k]
    if explicit_set and any(k in explicit_set for k in (c_clean, c_upper, c_canon) if k):
        return True

    meta_map, _ = _build_growth_lookup(growth_mode_by_coin)
    for k in (c_clean, c_upper, c_canon):
        if k and k in meta_map:
            val = meta_map[k]
            return is_hip3_growth_market(c_clean, growth_mode=val) if ":" in c_clean else val

    return is_hip3_growth_market(c_clean)


def _markout_cache_key(fl: dict[str, Any]) -> str:
    """Stable per-fill cache key deduplicated by ``(coin, tid)`` when ``tid`` is present."""
    coin = str(fl.get("coin") or "").strip()
    tid = fl.get("tid")
    if tid not in (None, ""):
        return f"{coin}:tid:{tid}"
    return (
        f"{coin}:fill:{int(_f(fl.get('time')))}:{fl.get('oid') or ''}:"
        f"{fl.get('side') or ''}:{fl.get('sz') or ''}:{fl.get('px') or ''}"
    )


def load_markout_cache(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load persisted per-fill 60s markout cache ``{cache_key: {mk_bps, dmk_bps, conf_bps, ts_ms}}``."""
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        pass
    return {}


def _save_markout_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    """Atomically persist bounded per-fill 60s markout cache."""
    if len(cache) > MARKOUT_CACHE_MAX_ENTRIES:
        kept = sorted(cache.items(), key=lambda kv: int(_f(kv[1].get("ts_ms"))))[-MARKOUT_CACHE_MAX_ENTRIES:]
        cache = dict(kept)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def fetch_markout_series(
    client: httpx.Client,
    fills: list[dict[str, Any]],
    *,
    info_url: str = TESTNET_INFO_URL,
    now_ms: int | None = None,
    lookback_ms: int = MARKOUT_LOOKBACK_MS,
    include_btc_benchmark: bool = False,
    skip_fill_keys: set[str] | None = None,
) -> dict[str, list[tuple[int, float]]]:
    """Fetch 1m candle closes ``[(close_time_ms, close)]`` per coin covering recent uncached fills."""
    end_ms = int(now_ms if now_ms is not None else datetime.now(tz=timezone.utc).timestamp() * 1000)
    start_floor = end_ms - lookback_ms
    first_by_coin: dict[str, int] = {}
    for fl in fills:
        if skip_fill_keys and _markout_cache_key(fl) in skip_fill_keys:
            continue
        coin = str(fl.get("coin") or "").strip()
        t = int(_f(fl.get("time")))
        if coin and not _is_spot_fill_coin(coin) and t >= start_floor:
            first_by_coin[coin] = min(first_by_coin.get(coin, t), t)
    if include_btc_benchmark and first_by_coin:
        if any(c.upper() != "BTC" for c in first_by_coin):
            min_t0 = min(first_by_coin.values())
            first_by_coin["BTC"] = min(first_by_coin.get("BTC", min_t0), min_t0)
    chunk_ms = 4_000 * 60_000  # stay safely under HL candleSnapshot's 5,000-bar cap per request
    out: dict[str, list[tuple[int, float]]] = {}
    for coin, t0 in first_by_coin.items():
        pts_by_t: dict[int, float] = {}
        cur_start = max(0, t0 - 60_000)
        for _ in range(20):
            if cur_start >= end_ms:
                break
            cur_end = min(end_ms, cur_start + chunk_ms)
            try:
                r = _post_info_with_retry(
                    client,
                    info_url,
                    {
                        "type": "candleSnapshot",
                        "req": {"coin": coin, "interval": "1m", "startTime": cur_start, "endTime": cur_end},
                    },
                    max_attempts=4,
                    retry_delay_s=0.35,
                )
                rows = r.json()
                if not isinstance(rows, list):
                    break
                # Drop the still-forming candle (scheduled close T in the future): its price is not a
                # completed post-horizon close and would change on the next run.
                for b in rows:
                    if not isinstance(b, dict):
                        continue
                    t_close = int(_f(b.get("T")))
                    close_px = _f(b.get("c"))
                    if close_px > 0 and 0 < t_close < end_ms:
                        pts_by_t[t_close] = close_px
            except Exception:
                break
            if cur_end >= end_ms:
                break
            cur_start = cur_end
        if pts_by_t:
            out[coin] = sorted(pts_by_t.items())
    return out


def _markout_at_horizon_bps(
    series: list[tuple[int, float]] | None, fill_ms: int, px: float, side: str, horizon_ms: int
) -> float | None:
    """Signed markout (bps) using the first 1m close at/after ``fill_ms + horizon_ms``."""
    if not series or px <= 0 or fill_ms <= 0:
        return None
    target = fill_ms + horizon_ms
    lo, hi = 0, len(series)
    while lo < hi:
        mid = (lo + hi) // 2
        if series[mid][0] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(series):
        return None
    t_close, fut = series[lo]
    if fut <= 0 or t_close - target > 120_000:  # gap in candle data -> do not guess
        return None
    sgn = 1.0 if side == "B" else -1.0
    return sgn * (fut - px) / px * 1e4


def _lookup_benchmark_return_bps(
    series: list[tuple[int, float]] | None,
    fill_ms: int,
    horizon_ms: int,
) -> float | None:
    """Unsigned benchmark return (bps) over ``[fill_ms, fill_ms + horizon_ms]`` from 1m closes."""
    if not series or fill_ms <= 0:
        return None
    # Anchor p0 to the latest completed close at/before fill_ms (or first close within 60s after fill_ms)
    lo0, hi0 = 0, len(series)
    while lo0 < hi0:
        mid = (lo0 + hi0) // 2
        if series[mid][0] <= fill_ms:
            lo0 = mid + 1
        else:
            hi0 = mid
    idx0 = lo0 - 1
    if idx0 >= 0 and fill_ms - series[idx0][0] <= 120_000:
        p0 = series[idx0][1]
    elif lo0 < len(series) and series[lo0][0] - fill_ms <= 60_000:
        p0 = series[lo0][1]
    else:
        return None

    target = fill_ms + horizon_ms
    lo1, hi1 = 0, len(series)
    while lo1 < hi1:
        mid = (lo1 + hi1) // 2
        if series[mid][0] < target:
            lo1 = mid + 1
        else:
            hi1 = mid
    if lo1 >= len(series):
        return None
    t1, p1 = series[lo1]
    if p0 <= 0 or p1 <= 0 or t1 - target > 120_000:
        return None
    return (p1 - p0) / p0 * 1e4


def _estimate_coin_btc_beta(
    coin_series: list[tuple[int, float]] | None,
    btc_series: list[tuple[int, float]] | None,
) -> float:
    """Estimate rolling 1m return beta of ``coin`` onto ``BTC`` (clamped to ``[0.0, 2.5]``)."""
    if not coin_series or not btc_series or len(coin_series) < 6 or len(btc_series) < 6:
        return 1.0
    btc_map = {t: px for t, px in btc_series if px > 0}
    c_rets: list[float] = []
    b_rets: list[float] = []
    for k in range(1, len(coin_series)):
        t_prev, c0 = coin_series[k - 1]
        t_cur, c1 = coin_series[k]
        b0 = btc_map.get(t_prev)
        b1 = btc_map.get(t_cur)
        if b0 and b1 and c0 > 0 and c1 > 0 and 0 < (t_cur - t_prev) <= 120_000:
            c_rets.append((c1 - c0) / c0)
            b_rets.append((b1 - b0) / b0)
    if len(b_rets) < 5:
        return 1.0
    b_mean = sum(b_rets) / len(b_rets)
    c_mean = sum(c_rets) / len(c_rets)
    var_b = sum((x - b_mean) ** 2 for x in b_rets)
    if var_b <= 1e-14:
        return 1.0
    cov_cb = sum((c - c_mean) * (b - b_mean) for c, b in zip(c_rets, b_rets, strict=False))
    beta = cov_cb / var_b
    return max(0.0, min(2.5, beta)) if math.isfinite(beta) else 1.0


def count_audit_actions(audit_log_path: Path | None, *, min_ts_ms: int | None = None) -> int:
    """Count API actions recorded by the executor: placements, cancels (incl. failed), and leverage updates."""
    if audit_log_path is None or not audit_log_path.is_file():
        return 0
    n = 0
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        if min_ts_ms is not None:
            rec_ts = int(rec.get("ts_ms") or 0)
            if 0 < rec_ts < min_ts_ms:
                continue
        live_orders = [
            o for o in (rec.get("orders") or []) if isinstance(o, dict) and o.get("mode") != "dry_run"
        ]
        lev_actions = len(rec.get("leverage_updates") or []) if isinstance(rec.get("leverage_updates"), list) else 0
        failed_cancels = len(rec.get("cancel_failed_coins") or []) if isinstance(rec.get("cancel_failed_coins"), list) else 0
        n += len(live_orders) + int(rec.get("cancelled_count") or 0) + lev_actions + failed_cancels
    return n


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


USER_FUNDING_PAGE_CAP = 500
USER_LEDGER_PAGE_CAP = 500
USER_FILLS_PAGE_CAP = 2_000
USER_FILLS_RETENTION_CAP = 9_950


def _post_info_with_retry(
    client: httpx.Client,
    info_url: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    retry_delay_s: float = 0.25,
) -> httpx.Response:
    """POST to Hyperliquid `/info` with bounded retry on HTTP 429 / 5xx / transient transport errors."""
    import time

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(info_url, json=payload)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < max_attempts:
                    time.sleep(retry_delay_s * attempt)
                    continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                raise
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(retry_delay_s * attempt)
    assert last_exc is not None
    raise last_exc


def fetch_all_user_funding(
    client: httpx.Client,
    account_address: str,
    *,
    info_url: str = TESTNET_INFO_URL,
    start_time_ms: int = 0,
    page_cap: int = USER_FUNDING_PAGE_CAP,
    max_pages: int = 50,
) -> list[dict[str, Any]]:
    """Paginate Hyperliquid `userFunding` forward by `startTime` so >500 funding events are never truncated."""
    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    cursor_ms = int(start_time_ms)
    for _ in range(max_pages):
        resp = _post_info_with_retry(
            client,
            info_url,
            {"type": "userFunding", "user": account_address, "startTime": cursor_ms},
        )
        page = resp.json()
        if not isinstance(page, list) or not page:
            break
        max_time = cursor_ms
        new_in_page = 0
        for item in page:
            if not isinstance(item, dict):
                continue
            t = int(_f(item.get("time")))
            delta = item.get("delta") if isinstance(item.get("delta"), dict) else {}
            dedup_key = (
                t,
                str(delta.get("coin") or item.get("coin") or ""),
                str(delta.get("usdc") or item.get("usdc") or ""),
                str(item.get("hash") or ""),
            )
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_rows.append(item)
                new_in_page += 1
            if t > max_time:
                max_time = t
        if len(page) < page_cap or max_time < cursor_ms:
            break
        if max_time > cursor_ms:
            cursor_ms = max_time
        elif new_in_page > 0:
            cursor_ms = max_time + 1
        else:
            break
    return all_rows


def fetch_all_user_ledger_updates(
    client: httpx.Client,
    account_address: str,
    *,
    info_url: str = TESTNET_INFO_URL,
    start_time_ms: int = 0,
    page_cap: int = USER_LEDGER_PAGE_CAP,
    max_pages: int = 50,
) -> list[dict[str, Any]]:
    """Paginate ``userNonFundingLedgerUpdates`` forward by ``startTime`` so deposits/transfers never truncate."""
    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    cursor_ms = int(start_time_ms)
    for _ in range(max_pages):
        resp = _post_info_with_retry(
            client,
            info_url,
            {"type": "userNonFundingLedgerUpdates", "user": account_address, "startTime": cursor_ms},
        )
        page = resp.json()
        if not isinstance(page, list) or not page:
            break
        max_time = cursor_ms
        new_in_page = 0
        for item in page:
            if not isinstance(item, dict):
                continue
            t = int(_f(item.get("time")))
            delta = item.get("delta") if isinstance(item.get("delta"), dict) else {}
            dedup_key = (
                t,
                str(item.get("hash") or ""),
                str(delta.get("type") or ""),
                str(delta.get("usdc") or delta.get("amount") or ""),
            )
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_rows.append(item)
                new_in_page += 1
            if t > max_time:
                max_time = t
        if len(page) < page_cap or max_time < cursor_ms:
            break
        if max_time > cursor_ms:
            cursor_ms = max_time
        elif new_in_page > 0:
            cursor_ms = max_time + 1
        else:
            break
    return all_rows


def _fill_row_key(fl: dict[str, Any]) -> tuple[Any, ...]:
    tid = fl.get("tid")
    if tid not in (None, ""):
        return ("tid", str(tid))
    return (
        "fill",
        int(_f(fl.get("time"))),
        str(fl.get("coin") or ""),
        str(fl.get("oid") or ""),
        str(fl.get("side") or ""),
        str(fl.get("sz") or ""),
        str(fl.get("px") or ""),
        str(fl.get("hash") or ""),
    )


def fetch_all_user_fills(
    client: httpx.Client,
    account_address: str,
    *,
    info_url: str = TESTNET_INFO_URL,
    start_time_ms: int = 0,
    page_cap: int = USER_FILLS_PAGE_CAP,
    max_pages: int = 50,
) -> tuple[list[dict[str, Any]], bool]:
    """Fetch ``userFills`` and paginate ``userFillsByTime`` when ``>= page_cap`` fills exist."""
    raw = _post_info_with_retry(client, info_url, {"type": "userFills", "user": account_address}).json()
    initial = [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []
    if len(initial) < page_cap:
        filtered_init = (
            [r for r in initial if int(_f(r.get("time"))) >= start_time_ms]
            if start_time_ms > 0
            else initial
        )
        return filtered_init, (start_time_ms == 0)

    filtered_fallback = (
        [r for r in initial if int(_f(r.get("time"))) >= start_time_ms]
        if start_time_ms > 0
        else initial
    )
    try:
        all_rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, ...]] = set()
        cursor_ms = int(start_time_ms)
        completed_all_pages = False
        for _ in range(max_pages):
            resp = _post_info_with_retry(
                client,
                info_url,
                {"type": "userFillsByTime", "user": account_address, "startTime": cursor_ms},
            )
            page = resp.json()
            if not isinstance(page, list) or not page:
                if all_rows:
                    completed_all_pages = True
                break
            max_time = cursor_ms
            new_in_page = 0
            for item in page:
                if not isinstance(item, dict):
                    continue
                t = int(_f(item.get("time")))
                if t < start_time_ms:
                    continue
                key = _fill_row_key(item)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_rows.append(item)
                    new_in_page += 1
                if t > max_time:
                    max_time = t
            if len(page) < page_cap:
                completed_all_pages = True
                break
            if max_time < cursor_ms:
                break
            if max_time > cursor_ms:
                cursor_ms = max_time
            elif new_in_page > 0:
                cursor_ms = max_time + 1
            else:
                break
        if not all_rows:
            return filtered_fallback, False
        for item in initial:
            t = int(_f(item.get("time")))
            if t < start_time_ms:
                continue
            key = _fill_row_key(item)
            if key not in seen_keys:
                seen_keys.add(key)
                all_rows.append(item)
        all_rows.sort(key=lambda r: int(_f(r.get("time"))))
        fills_complete = bool(
            completed_all_pages
            and start_time_ms == 0
            and len(all_rows) < USER_FILLS_RETENTION_CAP
        )
        return all_rows, fills_complete
    except Exception:
        return filtered_fallback, False


def fetch_post_trade_snapshot(
    client: httpx.Client,
    account_address: str,
    *,
    info_url: str = TESTNET_INFO_URL,
    start_time_ms: int = 0,
    markout_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch all read-only post-trade endpoints from Hyperliquid for ``account_address``."""
    fills_list, fills_complete = fetch_all_user_fills(
        client, account_address, info_url=info_url, start_time_ms=start_time_ms
    )
    funding = fetch_all_user_funding(client, account_address, info_url=info_url, start_time_ms=start_time_ms)
    ch = _post_info_with_retry(client, info_url, {"type": "clearinghouseState", "user": account_address}).json()
    spot = _post_info_with_retry(client, info_url, {"type": "spotClearinghouseState", "user": account_address}).json()
    open_orders = _post_info_with_retry(client, info_url, {"type": "openOrders", "user": account_address}).json()
    mids_raw = _post_info_with_retry(client, info_url, {"type": "allMids"}).json()
    mids = {str(k): _f(v) for k, v in (mids_raw or {}).items()} if isinstance(mids_raw, dict) else {}

    mark_prices: dict[str, float] = {}
    growth_mode_by_coin: dict[str, bool] = {}
    try:
        mc_raw = _post_info_with_retry(client, info_url, {"type": "metaAndAssetCtxs"}).json()
        if isinstance(mc_raw, list) and len(mc_raw) == 2 and isinstance(mc_raw[0], dict) and isinstance(mc_raw[1], list):
            for u, ctx in zip(mc_raw[0].get("universe") or [], mc_raw[1], strict=False):
                if isinstance(u, dict) and isinstance(ctx, dict):
                    cname = str(u.get("name") or "").strip()
                    mpx = _f(ctx.get("markPx"))
                    if cname and mpx > 0:
                        mark_prices[cname] = mpx
                    if cname and u.get("growthMode") is not None:
                        gm_flag = _parse_growth_mode_flag(u.get("growthMode"))
                        if gm_flag is not None:
                            growth_mode_by_coin[cname] = gm_flag
    except Exception:
        mark_prices = {}
        growth_mode_by_coin = {}

    spot_prices: dict[str, float] = {}
    has_non_usdc_spot = any(
        isinstance(b, dict)
        and str(b.get("coin") or "").strip() not in {"", "USDC"}
        and _f(b.get("total")) > 1e-12
        for b in ((spot.get("balances") if isinstance(spot, dict) else None) or [])
    )
    if has_non_usdc_spot:
        try:
            sm_raw = _post_info_with_retry(client, info_url, {"type": "spotMetaAndAssetCtxs"}).json()
            if isinstance(sm_raw, list) and len(sm_raw) == 2 and isinstance(sm_raw[0], dict) and isinstance(sm_raw[1], list):
                tok_idx = {
                    int(t["index"]): str(t.get("name") or "").strip()
                    for t in (sm_raw[0].get("tokens") or [])
                    if isinstance(t, dict) and t.get("index") is not None
                }
                ctx_by_coin = {
                    str(c.get("coin") or "").strip(): c
                    for c in sm_raw[1]
                    if isinstance(c, dict) and str(c.get("coin") or "").strip()
                }
                for pu in sm_raw[0].get("universe") or []:
                    if not isinstance(pu, dict):
                        continue
                    s_ctx = ctx_by_coin.get(str(pu.get("name") or "").strip())
                    ptoks = pu.get("tokens") or []
                    if isinstance(s_ctx, dict) and len(ptoks) == 2 and int(ptoks[1]) == 0:
                        bname = tok_idx.get(int(ptoks[0]), "")
                        s_px = _f(s_ctx.get("midPx")) or _f(s_ctx.get("markPx"))
                        if bname and s_px > 0:
                            spot_prices[bname] = s_px
        except Exception:
            spot_prices = {}

    user_abstraction = ""
    try:
        ua_r = _post_info_with_retry(client, info_url, {"type": "userAbstraction", "user": account_address})
        if isinstance(ua_r.json(), str):
            user_abstraction = str(ua_r.json())
    except Exception:
        user_abstraction = ""

    try:
        cached_mk = load_markout_cache(markout_cache_path)
        complete_keys = {
            k
            for k, v in cached_mk.items()
            if v.get("mk_bps") is not None and v.get("dmk_bps") is not None
        }
        markout_series = fetch_markout_series(
            client,
            fills_list,
            info_url=info_url,
            include_btc_benchmark=True,
            skip_fill_keys=complete_keys or None,
        )
    except Exception:
        markout_series = {}

    ledger_updates: list[dict[str, Any]] = []
    ledger_complete = True
    try:
        ledger_updates = fetch_all_user_ledger_updates(
            client, account_address, info_url=info_url, start_time_ms=int(start_time_ms)
        )
    except Exception:
        ledger_updates = []
        ledger_complete = False

    return {
        "account_address": account_address,
        "observed_at_ms": int(datetime.now(tz=timezone.utc).timestamp() * 1000),
        "markout_series": markout_series,
        "user_abstraction": user_abstraction,
        "ledger_updates": ledger_updates,
        "ledger_complete": ledger_complete,
        "fills": fills_list,
        "fills_complete": fills_complete,
        "funding": funding if isinstance(funding, list) else [],
        "clearinghouse": ch if isinstance(ch, dict) else {},
        "spot": spot if isinstance(spot, dict) else {},
        "open_orders": open_orders if isinstance(open_orders, list) else [],
        "all_mids": mids,
        "mark_prices": mark_prices,
        "spot_prices": spot_prices,
        "growth_mode_by_coin": growth_mode_by_coin,
    }


def earliest_audit_timestamp_ms(audit_log_path: Path | None) -> int | None:
    """Return the earliest positive ``ts_ms`` of a live record in ``hl_testnet_audit.jsonl``."""
    if audit_log_path is None or not audit_log_path.is_file():
        return None
    earliest: int | None = None
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        rec_ts = int(_f(rec.get("ts_ms")))
        if rec_ts > 0 and (earliest is None or rec_ts < earliest):
            earliest = rec_ts
    return earliest


def extract_audit_oids(audit_log_path: Path | None, *, min_ts_ms: int | None = None) -> set[int]:
    """Extract all resting/filled order IDs submitted by our executor from ``hl_testnet_audit.jsonl``.

    When ``min_ts_ms`` is supplied (e.g. oldest timestamp covered by Hyperliquid's 2000-fill
    ``userFills`` cap), older audit records outside the exchange fill window are excluded so
    evicted fills cannot artificially depress ``real_alo_fill_rate_pct``.
    """
    oids: set[int] = set()
    if audit_log_path is None or not audit_log_path.is_file():
        return oids
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        if min_ts_ms is not None:
            rec_ts = int(rec.get("ts_ms") or 0)
            if rec_ts > 0 and rec_ts < min_ts_ms:
                continue
        for ord_rec in rec.get("orders") or []:
            if not isinstance(ord_rec, dict) or ord_rec.get("mode") == "dry_run":
                continue
            resp = ord_rec.get("response") or {}
            statuses, err_msg = extract_hl_order_statuses(resp)
            if err_msg is not None:
                continue
            for st in statuses:
                if not isinstance(st, dict):
                    continue
                for key in ("resting", "filled"):
                    if key in st and isinstance(st[key], dict) and "oid" in st[key]:
                        oids.add(int(st[key]["oid"]))
    return oids


def _evaluate_audit_alo_fill_rate(
    audit_log_path: Path | None,
    *,
    filled_oids: set[int],
    resting_oids: set[int],
    fill_by_oid_vol: dict[int, float],
    observed_at_ms: int = 0,
    min_ts_ms: int | None = None,
    resting_grace_ms: int = 3_600_000,
) -> float | None:
    """Compute true ALO fill rate excluding fresh still-resting orders and passive orphan-unwind cycles.

    * Orders placed within ``resting_grace_ms`` of ``observed_at_ms`` that are still resting on the
      book have not completed their execution window yet (e.g. ``:22`` attribution running 10m after
      ``:10`` rebalance) and are excluded from the denominator.
    * Passive ``orphan_unwind_only`` cycles on empty/1-sided Testnet books are excluded.
    * Rejected ALO orders carrying ``order.tif == 'Alo'`` count in the denominator as unfilled attempts.
    * When ``order.notional_usd > 0`` is logged, partial fills receive proportional credit ``<= 1.0``.
    """
    if audit_log_path is None or not audit_log_path.is_file():
        return None
    oid_meta: dict[int, tuple[int, float]] = {}  # oid -> (rec_ts_ms, target_notional_usd)
    rejected_alo = 0
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        rec_ts = int(rec.get("ts_ms") or 0)
        if min_ts_ms is not None and 0 < rec_ts < min_ts_ms:
            continue
        if rec.get("derisk_mode") == "orphan_unwind_only":
            continue
        orphan_coins = set((rec.get("orphan_positions") or {}).keys()) if isinstance(rec.get("orphan_positions"), dict) else set()
        skipped_unquoted = {str(c) for c in (rec.get("skipped_unquoted_coins") or []) if c}
        for ord_rec in rec.get("orders") or []:
            if not isinstance(ord_rec, dict) or ord_rec.get("mode") == "dry_run":
                continue
            ord_info = ord_rec.get("order") if isinstance(ord_rec.get("order"), dict) else {}
            ord_coin = str(ord_info.get("coin") or "")
            if ord_coin and (ord_coin in orphan_coins or ord_coin in skipped_unquoted) and bool(ord_info.get("reduce_only")):
                continue
            target_ntl = _f(ord_info.get("notional_usd"))
            is_alo = str(ord_info.get("tif") or "Alo").lower() == "alo"
            resp = ord_rec.get("response") or {}
            statuses, err_msg = extract_hl_order_statuses(resp)
            if err_msg is not None:
                if ord_info and is_alo:
                    rejected_alo += 1
                continue
            for st in statuses:
                if not isinstance(st, dict):
                    continue
                if st.get("error"):
                    if ord_info and is_alo:
                        rejected_alo += 1
                    continue
                for key in ("resting", "filled"):
                    if key in st and isinstance(st[key], dict) and "oid" in st[key]:
                        oid = int(st[key]["oid"])
                        oid_meta[oid] = (rec_ts, target_ntl)

    denom = float(rejected_alo)
    numer = 0.0
    for oid, (rec_ts, target_ntl) in oid_meta.items():
        is_fresh_resting = (
            oid in resting_oids
            and oid not in filled_oids
            and rec_ts > 0
            and observed_at_ms > 0
            and 0 <= (observed_at_ms - rec_ts) < resting_grace_ms
        )
        if is_fresh_resting:
            continue
        denom += 1.0
        if oid in filled_oids:
            if target_ntl > 0.0 and oid in fill_by_oid_vol:
                numer += min(1.0, max(0.0, fill_by_oid_vol[oid] / target_ntl))
            else:
                numer += 1.0
    if denom <= 0.0:
        return None
    return numer / denom * 100.0


def compute_net_deposited_capital_usd(
    ledger_updates: list[dict[str, Any]] | None,
    account_address: str,
) -> float | None:
    """Compute true external net USDC capital deposited into ``account_address`` from L1 ledger updates.

    Internal ``accountClassTransfer`` events (Spot <-> Perp within the same wallet) are intentionally
    ignored because ``total_eq`` already consolidates Perp + Spot equity.
    Returns ``None`` when no external USDC ledger flows exist so offline callers fall back cleanly.
    """
    net_flow = net_external_usdc_flow_usd(ledger_updates, account_address)
    if net_flow is None or net_flow <= 0.0:
        return None
    return net_flow


def _first_pos_abs(*values: object) -> float:
    for v in values:
        amt = abs(_f(v))
        if amt > 0.0:
            return amt
    return 0.0


def compute_gross_deposited_capital_usd(
    ledger_updates: list[dict[str, Any]] | None,
    account_address: str,
) -> float | None:
    """Cumulative positive external USDC inflows (external L1 deposits and incoming transfers).

    Excludes ``vaultWithdraw`` / ``vaultDistribution`` because ``vaultDeposit`` moved internal
    account capital into a vault; counting vault returns as fresh external deposits would inflate
    the return denominator on every vault round-trip.
    """
    if not ledger_updates:
        return None
    me = account_address.strip().lower()
    gross_in = 0.0
    found = False
    for row in ledger_updates:
        if not isinstance(row, dict):
            continue
        delta = row.get("delta") if isinstance(row.get("delta"), dict) else row
        dtype = str(delta.get("type") or "").strip()
        if dtype == "deposit":
            amt = abs(_f(delta.get("usdc")))
            if amt > 0:
                gross_in += amt
                found = True
        elif dtype in {"internalTransfer", "subAccountTransfer", "spotTransfer", "send"}:
            tok = str(delta.get("token") or "USDC").split(":", 1)[0].strip().upper()
            if tok != "USDC":
                continue
            amt = _first_pos_abs(delta.get("usdc"), delta.get("amount"))
            src = str(delta.get("user") or "").strip().lower()
            dst = str(delta.get("destination") or "").strip().lower()
            if amt > 0 and me and dst == me and src != me:
                gross_in += amt
                found = True
    if not found or gross_in <= 0.0:
        return None
    return round(gross_in, 4)


def net_external_usdc_flow_usd(
    ledger_updates: list[dict[str, Any]] | None,
    account_address: str,
) -> float | None:
    """Signed cumulative external USDC flow (deposits/incoming minus withdrawals/outgoing + fees).

    Includes ``vaultDeposit`` (USDC leaving Perp clearinghouse into a Hyperliquid Vault) and
    ``vaultWithdraw`` / ``vaultDistribution`` (USDC returning from a Vault to Perp clearinghouse).
    ``None`` when the ledger holds no external USDC flow at all.
    """
    if not ledger_updates:
        return None
    me = account_address.strip().lower()
    net_flow = 0.0
    found = False
    for row in ledger_updates:
        if not isinstance(row, dict):
            continue
        delta = row.get("delta") if isinstance(row.get("delta"), dict) else row
        dtype = str(delta.get("type") or "").strip()
        if dtype in {"", "accountClassTransfer"}:
            continue
        if dtype == "deposit":
            amt = abs(_f(delta.get("usdc")))
            if amt > 0:
                net_flow += amt
                found = True
        elif dtype == "withdraw":
            amt = abs(_f(delta.get("usdc")))
            fee = abs(_f(delta.get("fee")))
            if amt > 0 or fee > 0:
                net_flow -= amt + fee
                found = True
        elif dtype == "vaultDeposit":
            amt = abs(_f(delta.get("usdc")))
            if amt > 0:
                net_flow -= amt
                found = True
        elif dtype in {"vaultWithdraw", "vaultDistribution"}:
            amt = _first_pos_abs(delta.get("netWithdrawnUsd"), delta.get("usdc"))
            if amt > 0:
                net_flow += amt
                found = True
        elif dtype in {"internalTransfer", "subAccountTransfer", "spotTransfer", "send"}:
            tok = str(delta.get("token") or "USDC").split(":", 1)[0].strip().upper()
            if tok != "USDC":
                continue
            amt = _first_pos_abs(delta.get("usdc"), delta.get("amount"))
            fee = abs(_f(delta.get("fee")))
            src = str(delta.get("user") or "").strip().lower()
            dst = str(delta.get("destination") or "").strip().lower()
            if amt <= 0:
                continue
            if me and dst == me and src != me:
                net_flow += amt
                found = True
            elif me and src == me and dst != me:
                net_flow -= amt + fee
                found = True
    if not found:
        return None
    return round(net_flow, 4)


def load_paper_comparison(
    paper_dir: Path | None,
    testnet_net_pnl_usd: float,
    testnet_equity_usd: float,
    *,
    deposited_capital_usd: float | None = None,
    gross_deposited_usd: float | None = None,
    net_flow_usd: float | None = None,
) -> dict[str, Any] | None:
    """Compare live Testnet cumulative return against the parallel Paper L2 ledger."""
    if paper_dir is None:
        return None
    ticks_path = paper_dir / "ticks.parquet"
    state_path = paper_dir / "state.json"
    if not (ticks_path.is_file() and state_path.is_file()):
        return None
    ticks = pd.read_parquet(ticks_path)
    state = json.loads(state_path.read_text())
    if ticks.empty:
        return None
    start_cap = float(state.get("starting_capital_usd", 100_000.0))
    paper_eq = float(ticks["equity_usd"].iloc[-1])
    paper_ret_pct = (paper_eq / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    base_cap = max(float(deposited_capital_usd or 0.0), float(gross_deposited_usd or 0.0))
    if base_cap > 0.0:
        testnet_start = base_cap
        attributed_ret_pct = (testnet_net_pnl_usd / testnet_start) * 100.0
        eff_flow = (
            float(net_flow_usd)
            if net_flow_usd is not None
            else (float(deposited_capital_usd) if deposited_capital_usd is not None else base_cap)
        )
        testnet_ret_pct = ((testnet_equity_usd - eff_flow) / testnet_start) * 100.0
    else:
        implied_start = testnet_equity_usd - testnet_net_pnl_usd
        testnet_start = implied_start if implied_start > 1.0 else max(1.0, abs(testnet_equity_usd))
        attributed_ret_pct = (testnet_net_pnl_usd / testnet_start) * 100.0
        testnet_ret_pct = attributed_ret_pct
    return {
        "paper_source": paper_dir.name,
        "paper_ticks": int(len(ticks)),
        "paper_equity_usd": round(paper_eq, 2),
        "paper_return_pct": round(paper_ret_pct, 4),
        "testnet_deposited_usd": round(testnet_start, 2),
        "testnet_return_pct": round(testnet_ret_pct, 4),
        "attributed_return_pct": round(attributed_ret_pct, 4),
        "tracking_diff_pct": round(testnet_ret_pct - paper_ret_pct, 4),
    }


def compute_post_trade_attribution(
    snapshot: dict[str, Any],
    *,
    audit_log_path: Path | None = None,
    mm_audit_log_path: Path | None = None,
    paper_dir: Path | None = None,
    liq_warn_threshold_pct: float = 15.0,
    adl_warn_threshold: float = 2.0,
    is_growth_mode: bool = False,
    growth_mode_coins: Iterable[str] | Mapping[str, bool] | None = None,
    markout_cache_path: Path | None = None,
    equity_history_path: Path | None = None,
) -> PostTradeAttribution:
    """Compute complete post-trade attribution, real ALO fill rate, markout & liquidation audit."""
    fills: list[dict[str, Any]] = snapshot.get("fills") or []
    funding: list[dict[str, Any]] = snapshot.get("funding") or []
    ch: dict[str, Any] = snapshot.get("clearinghouse") or {}
    spot: dict[str, Any] = snapshot.get("spot") or {}
    open_orders: list[dict[str, Any]] = snapshot.get("open_orders") or []
    mids: dict[str, float] = snapshot.get("all_mids") or {}
    spot_prices: dict[str, float] = {
        str(k): _f(v) for k, v in (snapshot.get("spot_prices") or {}).items() if _f(v) > 0
    }
    mark_prices: dict[str, float] = {
        str(k): _f(v) for k, v in (snapshot.get("mark_prices") or {}).items() if _f(v) > 0
    }
    markout_series: dict[str, list[tuple[int, float]]] = {
        str(k): [(int(t), float(c)) for t, c in v] for k, v in (snapshot.get("markout_series") or {}).items()
    }

    perps_eq = _f((ch.get("marginSummary") or {}).get("accountValue"))
    withdrawable = _f(ch.get("withdrawable"))
    spot_usdc = 0.0
    spot_hold = 0.0
    non_usdc_spot_usd = 0.0
    usd_spot_stables = {"USDH", "USDE", "USDT", "USDT0"}
    for bal in spot.get("balances") or []:
        c_b = str(bal.get("coin") or "").strip()
        if c_b == "USDC":
            spot_usdc = _f(bal.get("total"))
            spot_hold = _f(bal.get("hold"))
        elif c_b:
            tot_b = _f(bal.get("total"))
            px_b = spot_prices.get(c_b, mids.get(c_b, 1.0 if c_b.upper() in usd_spot_stables else 0.0))
            if tot_b > 0 and px_b > 0:
                non_usdc_spot_usd += tot_b * px_b

    # Map open positions
    pos_map: dict[str, dict[str, Any]] = {}
    for entry in ch.get("assetPositions") or []:
        p = entry.get("position") or {}
        coin = str(p.get("coin") or "").strip()
        if coin and abs(_f(p.get("szi"))) > 1e-12:
            pos_map[coin] = p

    abstraction = str(snapshot.get("user_abstraction") or "")
    if abstraction:
        is_unified = abstraction in {"unifiedAccount", "portfolioMargin"}
    else:
        is_unified = (
            (spot_usdc > 0 or non_usdc_spot_usd > 0)
            and withdrawable <= 0.0
            and (
                (perps_eq <= 0.0 and (spot_hold > 0.0 or bool(pos_map)))
                or (spot_hold > 0.0 and perps_eq > 0.0 and spot_hold >= 0.9 * perps_eq)
            )
        )
    if is_unified and (spot_usdc > 0 or non_usdc_spot_usd > 0):
        # Verified against HL ``portfolio`` API: Unified Account ``spot.USDC.total``
        # already reflects locked perp margin and live unrealized PnL; add non-USDC Spot holdings.
        total_eq = max(0.0, spot_usdc) + non_usdc_spot_usd
        eff_withdrawable = max(0.0, spot_usdc - spot_hold)
    else:
        total_eq = perps_eq + max(0.0, spot_usdc) + non_usdc_spot_usd
        eff_withdrawable = withdrawable

    # Aggregate fills by coin
    fill_stats: dict[str, dict[str, float]] = {}
    filled_oids: set[int] = set()
    tot_vol = 0.0
    maker_vol = 0.0
    tot_fees = 0.0
    tot_realized = 0.0
    tot_mk_num = 0.0
    tot_mk_den = 0.0
    tot_dmk_num = 0.0
    tot_dmk_den = 0.0
    tot_conf_num = 0.0
    tot_dr_num = 0.0
    tot_dr_den = 0.0
    mk_fills_used = 0
    illiquid_gt_100bps_count = 0
    perp_fills_count = 0
    fill_by_oid_vol: dict[int, float] = {}
    fill_by_oid_eff_vol: dict[int, float] = {}
    growth_filled_oids: set[int] = set()
    any_growth_fill = False
    snap_gm_by_coin = snapshot.get("growth_mode_by_coin") if isinstance(snapshot.get("growth_mode_by_coin"), Mapping) else None
    snap_gm_coins = snapshot.get("growth_mode_coins")
    eff_growth_mode_coins: Iterable[str] | Mapping[str, Any] | None = (
        growth_mode_coins if growth_mode_coins is not None else snap_gm_coins
    )
    btc_bench_series = markout_series.get("BTC")
    beta_cache: dict[str, float] = {}
    mk_cache = load_markout_cache(markout_cache_path)
    mk_cache_dirty = False
    usd_fee_tokens = {"", "USDC", "USD", "USDT", "USDT0", "USDH", "USDE"}

    def _normalize_fill_fee_usd(fl_row: dict[str, Any], fl_coin: str, fl_px: float) -> float:
        raw_fee_v = _f(fl_row.get("fee"))
        builder_fee_v = _f(fl_row.get("builderFee"))
        fee_tok_v = str(fl_row.get("feeToken") or "USDC").strip().upper()
        if fee_tok_v in usd_fee_tokens:
            return raw_fee_v + builder_fee_v
        if fee_tok_v == fl_coin.upper() and fl_px > 0:
            return raw_fee_v * fl_px + builder_fee_v
        if mids.get(fee_tok_v, 0.0) > 0:
            return raw_fee_v * mids[fee_tok_v] + builder_fee_v
        return builder_fee_v

    for fl in fills:
        coin = str(fl.get("coin") or "").strip()
        if not coin or _is_spot_fill_coin(coin):
            continue
        perp_fills_count += 1
        px = _f(fl.get("px"))
        sz = abs(_f(fl.get("sz")))
        notional = px * sz
        fee = _normalize_fill_fee_usd(fl, coin, px)
        closed_pnl = _f(fl.get("closedPnl"))
        crossed = bool(fl.get("crossed", False))
        if "oid" in fl and fl["oid"] is not None:
            filled_oids.add(int(fl["oid"]))

        st = fill_stats.setdefault(
            coin,
            {
                "count": 0.0, "vol": 0.0, "maker_vol": 0.0, "fees": 0.0, "realized": 0.0,
                "mk_num": 0.0, "mk_den": 0.0, "dr_num": 0.0, "dr_den": 0.0, "mk_n": 0.0,
                "dmk_num": 0.0, "dmk_den": 0.0, "conf_num": 0.0,
            },
        )
        fl_is_gm = is_fill_growth_mode(
            fl,
            coin,
            is_growth_mode=is_growth_mode,
            growth_mode_by_coin=snap_gm_by_coin,
            growth_mode_coins=eff_growth_mode_coins,
        )
        if fl_is_gm:
            any_growth_fill = True
        if "oid" in fl and fl["oid"] is not None:
            f_oid_i = int(fl["oid"])
            fill_by_oid_vol[f_oid_i] = fill_by_oid_vol.get(f_oid_i, 0.0) + notional
            fl_vol_weight = 0.1 if fl_is_gm else 1.0
            fill_by_oid_eff_vol[f_oid_i] = fill_by_oid_eff_vol.get(f_oid_i, 0.0) + (notional * fl_vol_weight)
            if fl_is_gm:
                growth_filled_oids.add(f_oid_i)
        st["count"] += 1.0
        st["vol"] += notional
        if not crossed:
            st["maker_vol"] += notional
            maker_vol += notional
        st["fees"] += fee
        st["realized"] += closed_pnl

        tot_vol += notional
        tot_fees += fee
        tot_realized += closed_pnl

        side = str(fl.get("side", ""))
        sgn = 1.0 if side == "B" else -1.0
        # (a) Directional drift vs CURRENT mid (hours/days after fill) -- NOT execution quality.
        mid = mids.get(coin, 0.0)
        if mid > 0 and px > 0 and notional > 0:
            dr_bps = sgn * (mid - px) / px * 1e4
            st["dr_num"] += dr_bps * notional
            st["dr_den"] += notional
            tot_dr_num += dr_bps * notional
            tot_dr_den += notional
        # (b) True adverse-selection markout at a fixed horizon after the fill timestamp
        # (with persistent per-fill cache fallback once fills age past the 1m candle retention window).
        if notional > 0:
            f_ms = int(_f(fl.get("time")))
            c_key = _markout_cache_key(fl)
            cached_entry = mk_cache.get(c_key) if mk_cache else None
            mk_bps = _markout_at_horizon_bps(
                markout_series.get(coin), f_ms, px, side, MARKOUT_HORIZON_MS
            )
            dmk_bps: float | None = None
            conf_bps: float | None = None
            if mk_bps is not None:
                # (c) Causal market-deconfounded markout subtracting synchronous beta * BTC return
                if btc_bench_series:
                    if coin.upper() == "BTC":
                        conf_bps = 0.0
                    else:
                        if coin not in beta_cache:
                            beta_cache[coin] = _estimate_coin_btc_beta(markout_series.get(coin), btc_bench_series)
                        btc_ret = _lookup_benchmark_return_bps(btc_bench_series, f_ms, MARKOUT_HORIZON_MS)
                        conf_bps = (sgn * beta_cache[coin] * btc_ret) if btc_ret is not None else None
                    if conf_bps is not None:
                        dmk_bps = mk_bps - conf_bps
                elif cached_entry and cached_entry.get("dmk_bps") is not None and cached_entry.get("conf_bps") is not None:
                    dmk_bps = float(cached_entry["dmk_bps"])
                    conf_bps = float(cached_entry["conf_bps"])
                if markout_cache_path is not None:
                    new_entry = {
                        "mk_bps": round(mk_bps, 4),
                        "dmk_bps": round(dmk_bps, 4) if dmk_bps is not None else None,
                        "conf_bps": round(conf_bps, 4) if conf_bps is not None else None,
                        "ts_ms": f_ms,
                    }
                    if cached_entry != new_entry:
                        mk_cache[c_key] = new_entry
                        mk_cache_dirty = True
            elif cached_entry and cached_entry.get("mk_bps") is not None:
                mk_bps = float(cached_entry["mk_bps"])
                if cached_entry.get("dmk_bps") is not None and cached_entry.get("conf_bps") is not None:
                    dmk_bps = float(cached_entry["dmk_bps"])
                    conf_bps = float(cached_entry["conf_bps"])

            if mk_bps is not None:
                st["mk_num"] += mk_bps * notional
                st["mk_den"] += notional
                st["mk_n"] += 1.0
                tot_mk_num += mk_bps * notional
                tot_mk_den += notional
                mk_fills_used += 1
                if dmk_bps is not None and conf_bps is not None:
                    st["dmk_num"] += dmk_bps * notional
                    st["dmk_den"] += notional
                    st["conf_num"] += conf_bps * notional
                    tot_dmk_num += dmk_bps * notional
                    tot_dmk_den += notional
                    tot_conf_num += conf_bps * notional
            # Only count true fixed-horizon execution markout outliers (>100 bps);
            # never conflate multi-day directional drift vs today's mid with execution slippage.
            if mk_bps is not None and abs(mk_bps) > 100.0:
                illiquid_gt_100bps_count += 1

    if markout_cache_path is not None and mk_cache_dirty:
        try:
            _save_markout_cache(markout_cache_path, mk_cache)
        except OSError:
            pass

    # Audit ALO order fill rate against local executor audit trail (window-aligned when userFills is truncated)
    audit_min_ts_ms: int | None = None
    if (len(fills) >= 1900 or snapshot.get("fills_complete") is False) and not snapshot.get("fills_complete"):
        fill_times = [
            int(_f(fl.get("time")))
            for fl in fills
            if fl.get("time") is not None
            and int(_f(fl.get("time"))) > 0
            and not _is_spot_fill_coin(str(fl.get("coin") or "").strip())
        ]
        if fill_times:
            audit_min_ts_ms = min(fill_times)

    # Aggregate funding payments by coin (window-aligned to audit_min_ts_ms when userFills is truncated)
    fund_by_coin: dict[str, float] = {}
    tot_funding = 0.0
    for item in funding:
        f_time = int(_f(item.get("time")))
        if audit_min_ts_ms is not None and snapshot.get("fills_complete") is False and 0 < f_time < audit_min_ts_ms:
            continue
        delta = item.get("delta") if isinstance(item.get("delta"), dict) else item
        coin = str(delta.get("coin") or "").strip()
        usdc = _f(delta.get("usdc"))
        if coin:
            fund_by_coin[coin] = fund_by_coin.get(coin, 0.0) + usdc
        tot_funding += usdc

    audit_oids = extract_audit_oids(audit_log_path, min_ts_ms=audit_min_ts_ms)
    # Fill OWNERSHIP must use every audited order: an order placed before the userFills window
    # boundary can still fill inside it. The window filter applies only to rate/count metrics.
    all_audit_oids = extract_audit_oids(audit_log_path) if audit_min_ts_ms is not None else audit_oids
    resting_oids = {int(o["oid"]) for o in open_orders if isinstance(o, dict) and o.get("oid") is not None}
    audit_filled = len(audit_oids & filled_oids)
    audit_resting = len(audit_oids & resting_oids)
    real_alo_fill_rate = _evaluate_audit_alo_fill_rate(
        audit_log_path,
        filled_oids=filled_oids,
        resting_oids=resting_oids,
        fill_by_oid_vol=fill_by_oid_vol,
        observed_at_ms=int(snapshot.get("observed_at_ms") or 0),
        min_ts_ms=audit_min_ts_ms,
    )

    # Build per-coin rows & liquidation audit
    all_coins = sorted(set(pos_map.keys()) | set(fill_stats.keys()) | set(fund_by_coin.keys()))
    per_coin: list[CoinAttribution] = []
    tot_unrealized = 0.0
    liq_warnings: list[str] = []
    adl_warnings: list[str] = []
    liq_dists: list[float] = []

    for coin in all_coins:
        p = pos_map.get(coin, {})
        szi = _f(p.get("szi"))
        entry_px = _f(p.get("entryPx"))
        pos_usd = abs(_f(p.get("positionValue")))
        unreal = _f(p.get("unrealizedPnl"))
        tot_unrealized += unreal
        lev_info = p.get("leverage") if isinstance(p.get("leverage"), dict) else {}
        lev_mode = f"{lev_info.get('type', 'none')}:{lev_info.get('value', '')}" if lev_info else "flat"
        liq_raw = p.get("liquidationPx")
        liq_px = _f(liq_raw) if liq_raw is not None and _f(liq_raw) > 0 else None
        mark_px = mark_prices.get(coin) or mids.get(coin) or entry_px

        liq_dist: float | None = None
        if liq_px is not None and mark_px > 0 and abs(szi) > 1e-12:
            if szi > 0:
                liq_dist = max(0.0, (mark_px - liq_px) / mark_px * 100.0)
            else:
                liq_dist = max(0.0, (liq_px - mark_px) / mark_px * 100.0)
            liq_dists.append(liq_dist)
            if liq_dist < liq_warn_threshold_pct:
                liq_warnings.append(f"{coin} ({lev_mode}): до ликв. {liq_dist:.1f}% (mark {mark_px:g}, liq {liq_px:g})")

        # Hyperliquid ADL Queue Priority Monitor:
        # ADL Rank ≈ (Mark/Entry for long, Entry/Mark for short) × (Notional / Denominator)
        # Strictly profitable positions (unreal > 0) can be auto-deleveraged.
        # Denominator scope: isolated positions use their isolated `marginUsed` (not whole account!);
        # cross positions use Perps collateral (`total_eq` on Unified Account, `perps_eq` on Standard Account).
        adl_rank: float | None = 0.0 if abs(szi) > 1e-12 else None
        if abs(szi) > 1e-12 and unreal > 0.0 and entry_px > 0.0 and mark_px > 0.0:
            lev_type = str(lev_info.get("type") or "cross").lower()
            lev_val = max(1.0, _f(lev_info.get("value"), 1.0))
            if lev_type == "isolated":
                iso_margin = _f(p.get("marginUsed"))
                denom = iso_margin if iso_margin > 0.0 else (pos_usd / lev_val)
            else:
                denom = total_eq if (is_unified and (spot_usdc > 0 or non_usdc_spot_usd > 0)) else perps_eq
            if denom > 0.0:
                pnl_ratio = (mark_px / entry_px) if szi > 0 else (entry_px / mark_px)
                eff_lev = pos_usd / denom
                adl_rank = round(max(1.0, pnl_ratio) * eff_lev, 3)
                upnl_pct = unreal / max(pos_usd, 1.0) * 100.0
                if lev_type == "isolated":
                    # Low-leverage isolated positions (e.g. 2x) start at adl_rank ~= 2.0 on $0.01 gain;
                    # require > 1.25 * lev_val (capped at 5.0 so high-leverage >=5x isolated still warns).
                    eff_adl_thr = max(adl_warn_threshold, min(lev_val * 1.25, 5.0))
                    adl_triggered = adl_rank > eff_adl_thr
                else:
                    adl_triggered = adl_rank >= adl_warn_threshold or (szi < 0 and upnl_pct >= 10.0 and eff_lev >= 1.0)
                if adl_triggered:
                    side_lbl = "SHORT" if szi < 0 else "LONG"
                    scope_lbl = "isolated margin" if lev_type == "isolated" else "cross equity"
                    adl_warnings.append(
                        f"{coin} {side_lbl} ({scope_lbl}): ADL Rank {adl_rank:.2f} (uPnL +{upnl_pct:.1f}%, eff.lev {eff_lev:.1f}x) — "
                        "ротируйте/кристаллизуйте PnL для сброса очереди автоделевериджа"
                    )

        fs = fill_stats.get(coin, {})
        c_vol = float(fs.get("vol", 0.0))
        c_maker_pct = (float(fs.get("maker_vol", 0.0)) / c_vol * 100.0) if c_vol > 0 else 0.0
        c_real = float(fs.get("realized", 0.0))
        c_fees = -float(fs.get("fees", 0.0))
        c_fund = float(fund_by_coin.get(coin, 0.0))
        c_net = c_real + unreal + c_fund + c_fees
        c_mk = (float(fs["mk_num"]) / float(fs["mk_den"])) if fs.get("mk_den", 0.0) > 0 else None
        c_dmk = (float(fs["dmk_num"]) / float(fs["dmk_den"])) if fs.get("dmk_den", 0.0) > 0 else None
        c_conf = (float(fs["conf_num"]) / float(fs["dmk_den"])) if fs.get("dmk_den", 0.0) > 0 else None
        c_dr = (float(fs["dr_num"]) / float(fs["dr_den"])) if fs.get("dr_den", 0.0) > 0 else None

        per_coin.append(
            CoinAttribution(
                coin=coin,
                position_sz=szi,
                position_usd=round(pos_usd, 2),
                entry_px=entry_px if (abs(szi) > 1e-12 and entry_px > 0) else None,
                current_mid=mids.get(coin),
                leverage_mode=lev_mode,
                liq_px=liq_px,
                liq_distance_pct=round(liq_dist, 2) if liq_dist is not None else None,
                fills_count=int(fs.get("count", 0)),
                fill_volume_usd=round(c_vol, 2),
                maker_share_pct=round(c_maker_pct, 1),
                realized_pnl_usd=round(c_real, 4),
                unrealized_pnl_usd=round(unreal, 4),
                funding_pnl_usd=round(c_fund, 4),
                fees_usd=round(c_fees, 4),
                net_pnl_usd=round(c_net, 4),
                vw_markout_bps=round(c_mk, 2) if c_mk is not None else None,
                adl_rank_score=adl_rank,
                vw_mark_drift_bps=round(c_dr, 2) if c_dr is not None else None,
                markout_fills_used=int(fs.get("mk_n", 0)),
                vw_deconfounded_markout_bps=round(c_dmk, 2) if c_dmk is not None else None,
                vw_market_confounding_bps=round(c_conf, 2) if c_conf is not None else None,
            )
        )

    per_coin.sort(key=lambda c: (-c.position_usd, -c.fill_volume_usd, c.coin))
    net_attr = tot_realized + tot_unrealized + tot_funding - tot_fees
    acct_addr_str = str(snapshot.get("account_address", ""))
    ledger_rows = snapshot.get("ledger_updates")
    net_flow = net_external_usdc_flow_usd(ledger_rows, acct_addr_str)
    dep_cap = compute_net_deposited_capital_usd(ledger_rows, acct_addr_str)
    gross_dep = compute_gross_deposited_capital_usd(ledger_rows, acct_addr_str)
    base_dep_cap = max(float(dep_cap or 0.0), float(gross_dep or 0.0))
    if base_dep_cap > 0.0:
        # Anchor return denominator to max(net_deposited, gross_deposited) so partial withdrawals
        # approaching 0+ net_flow (e.g. withdrawing $999 of $1,000) transition smoothly to
        # house-money accounts without a +50,000% singularity at net_flow -> 0+.
        eff_dep_cap = base_dep_cap
        eff_flow = (
            float(net_flow)
            if net_flow is not None
            else (float(dep_cap) if dep_cap is not None else base_dep_cap)
        )
        acct_ret_pct = ((total_eq - eff_flow) / eff_dep_cap) * 100.0
        persisted_net_flow: float | None = round(eff_flow, 4)
    else:
        persisted_net_flow = round(float(net_flow), 4) if net_flow is not None else None
        implied_cap = total_eq - net_attr
        if implied_cap > 1.0:
            eff_dep_cap = implied_cap
            acct_ret_pct = (net_attr / eff_dep_cap) * 100.0
        elif total_eq > 0.0:
            eff_dep_cap = total_eq
            acct_ret_pct = 0.0
        else:
            eff_dep_cap = 1.0
            acct_ret_pct = 0.0
    paper_cmp = load_paper_comparison(
        paper_dir,
        net_attr,
        total_eq,
        deposited_capital_usd=dep_cap,
        gross_deposited_usd=gross_dep,
        net_flow_usd=net_flow,
    )

    # Address API Rate-Limit Health:
    # Standard HyperCore grants 1 request per 1 USDC traded (+10k initial buffer).
    # HIP-3 Growth Mode applies -90% volume weighting (0.1 req per 1 USDC = 1 req / 10 USDC).
    # Safe fill-rate threshold scales inversely with average order size (1% at $100, 0.05% at $2,000).
    # Numerator = every API action we sent (placements incl. rejected ALO + cancels) in the audit
    # window; denominator = volume of fills of OUR audited orders only (not the whole account's
    # history, which may include MM/manual fills outside the executor).
    api_reqs_per_usd: float | None = None
    api_quota_health = "OK"
    audit_actions = count_audit_actions(audit_log_path, min_ts_ms=audit_min_ts_ms)
    audit_vol = sum(v for oid, v in fill_by_oid_vol.items() if oid in all_audit_oids)
    audit_eff_vol = sum(v for oid, v in fill_by_oid_eff_vol.items() if oid in all_audit_oids)
    audit_filled_oids_count = sum(1 for oid in all_audit_oids if oid in fill_by_oid_vol)
    has_growth_quota = bool(
        is_growth_mode
        or bool(growth_filled_oids & all_audit_oids)
        or (audit_vol <= 0.0 and any_growth_fill)
    )
    if len(audit_oids) > 0 or audit_actions > 0:
        if audit_vol > 0.0:
            eff_vol = max(audit_eff_vol, 1.0)
            vol_weight = max(0.1, min(1.0, audit_eff_vol / audit_vol))
        else:
            vol_weight = 0.1 if has_growth_quota else 1.0
            eff_vol = max(audit_vol * vol_weight, 1.0)
        api_reqs_per_usd = round(max(audit_actions, len(audit_oids)) / eff_vol, 4)
        if all_audit_oids and audit_vol > 0:
            avg_order_usd = audit_vol / max(audit_filled_oids_count, 1)
        else:
            avg_order_usd = (tot_vol / max(perp_fills_count, 1)) if tot_vol > 0 else 100.0
        safe_fill_pct = min(100.0, (100.0 / max(avg_order_usd * vol_weight, 1.0)))
        low_fill_risk = (
            real_alo_fill_rate is not None
            and real_alo_fill_rate < safe_fill_pct
            and len(audit_oids) >= 20
        )
        if api_reqs_per_usd > 1.0 or low_fill_risk:
            gm_tag = " [Growth 0.1x]" if has_growth_quota else ""
            api_quota_health = f"THROTTLE_RISK (>1 req/eff.${gm_tag} or fill<{safe_fill_pct:.2f}%)"
        elif api_reqs_per_usd > 0.5:
            gm_tag = " [Growth 0.1x]" if has_growth_quota else ""
            api_quota_health = f"WATCH (>0.5 req/eff.${gm_tag})"

    # Account hygiene: fills within the active audit coverage window that do not belong to audited
    # executor orders mean the address is concurrently shared with MM / manual trading. Historical
    # exchange fills from before the local audit log began (`time < earliest_audit_ts - 60_000`) are
    # pre-log account history, not active contamination.
    earliest_audit_ts = earliest_audit_timestamp_ms(audit_log_path)
    mm_oids = (load_logged_order_oids(mm_audit_log_path) - all_audit_oids) if mm_audit_log_path is not None else set()
    window_tot_vol = 0.0
    window_exec_vol = 0.0
    window_mm_vol = 0.0
    for fl in fills:
        fl_coin = str(fl.get("coin") or "").strip()
        if not fl_coin or _is_spot_fill_coin(fl_coin):
            continue
        px = _f(fl.get("px"))
        sz = abs(_f(fl.get("sz")))
        ntl = px * sz
        if ntl <= 0:
            continue
        f_time = int(_f(fl.get("time")))
        if earliest_audit_ts is not None and f_time > 0 and f_time < earliest_audit_ts - 60_000:
            continue
        window_tot_vol += ntl
        f_oid = int(fl["oid"]) if ("oid" in fl and fl["oid"] is not None) else -1
        if f_oid in all_audit_oids:
            window_exec_vol += ntl
        elif f_oid in mm_oids:
            window_mm_vol += ntl

    foreign_fill_vol = max(0.0, window_tot_vol - window_exec_vol) if all_audit_oids else 0.0
    mixed_warning = ""
    if all_audit_oids and window_tot_vol > 0 and foreign_fill_vol / window_tot_vol > 0.05:
        unknown_vol = max(0.0, foreign_fill_vol - window_mm_vol)
        if window_mm_vol > 0 and unknown_vol / window_tot_vol <= 0.05:
            mixed_warning = (
                f"{window_mm_vol / window_tot_vol * 100.0:.0f}% concurrent fill volume is from MM orders sharing this address "
                "— attribution includes MM fills"
            )
        else:
            mixed_warning = (
                f"{foreign_fill_vol / window_tot_vol * 100.0:.0f}% fill volume is not from audited executor orders "
                "(MM/manual fills share this address) — attribution is contaminated"
            )
    # Unified Account (`unifiedAccount` / `portfolioMargin`) is natively supported above (`total_eq = spot_usdc`);
    # only warn if an undocumented non-standard abstraction mode appears.
    if abstraction and abstraction not in {"disabled", "default", "standard", "unifiedAccount", "portfolioMargin"}:
        mixed_warning = (mixed_warning + "; " if mixed_warning else "") + f"unrecognized userAbstraction={abstraction}"

    # Period-bounded attribution slices (24h, 7d) using MTM flow-adjusted equity history when available
    # so Reconciliation Bridge never compares realized-only live PnL against MTM paper equity.
    obs_ms_eff = int(snapshot.get("observed_at_ms", 0))
    if obs_ms_eff <= 0:
        obs_ms_eff = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    windowed_attr: dict[str, dict[str, Any]] = {}
    eq_hist_pts: list[tuple[int, float, float | None]] = []
    raw_eq_hist = snapshot.get("equity_history")
    if isinstance(raw_eq_hist, list):
        for er in raw_eq_hist:
            if isinstance(er, dict):
                e_ts = int(_f(er.get("ts_ms"), _f(er.get("observed_at_ms"), 0.0)))
                e_val = _f(er.get("equity_usd"), 0.0)
                ef_raw = er.get("net_external_flow_usd")
                ef_val = _f(ef_raw) if (ef_raw is not None and math.isfinite(_f(ef_raw, float("nan")))) else None
                if e_ts > 0 and e_val > 0.0:
                    eq_hist_pts.append((e_ts, e_val, ef_val))
    if equity_history_path is not None and equity_history_path.is_file():
        try:
            eh_df = pd.read_parquet(equity_history_path)
            if not eh_df.empty and "equity_usd" in eh_df.columns:
                ts_c_eh = "ts_ms" if "ts_ms" in eh_df.columns else ("observed_at_ms" if "observed_at_ms" in eh_df.columns else None)
                if ts_c_eh:
                    for er in eh_df.to_dict(orient="records"):
                        e_ts = int(_f(er.get(ts_c_eh), 0.0))
                        e_val = _f(er.get("equity_usd"), 0.0)
                        ef_raw = er.get("net_external_flow_usd")
                        ef_val = _f(ef_raw) if (ef_raw is not None and not pd.isna(ef_raw) and math.isfinite(_f(ef_raw, float("nan")))) else None
                        if e_ts > 0 and e_val > 0.0:
                            eq_hist_pts.append((e_ts, e_val, ef_val))
        except Exception:
            pass
    eq_hist_pts.sort(key=lambda x: x[0])

    paper_ticks_df: pd.DataFrame | None = None
    if paper_dir is not None and (paper_dir / "ticks.parquet").is_file():
        try:
            paper_ticks_df = pd.read_parquet(paper_dir / "ticks.parquet")
        except Exception:
            paper_ticks_df = None
    has_non_usdc_spot_bal = any(
        isinstance(b, dict)
        and str(b.get("coin") or "").strip().upper() not in {"", "USDC"}
        and _f(b.get("total")) > 1e-12
        for b in ((spot.get("balances") if isinstance(spot, dict) else None) or [])
    )
    has_any_spot_fills = any(
        _is_spot_fill_coin(str(fl.get("coin") or "").strip())
        for fl in fills
    )

    for w_label, w_ms in (("24h", 86_400_000), ("7d", 7 * 86_400_000)):
        w_cut = obs_ms_eff - w_ms
        w_coin: dict[str, dict[str, float]] = {}
        w_fills_cnt = 0
        has_pre_cutoff_perp_fills = False
        w_vol = 0.0
        w_fees = 0.0
        w_real = 0.0
        w_mk_num = 0.0
        w_mk_den = 0.0
        w_dmk_num = 0.0
        w_dmk_den = 0.0
        for fl in fills:
            c_fl = str(fl.get("coin") or "").strip()
            if not c_fl or _is_spot_fill_coin(c_fl):
                continue
            f_ms = int(_f(fl.get("time")))
            if f_ms > 0 and f_ms < w_cut:
                has_pre_cutoff_perp_fills = True
                continue
            px_f = _f(fl.get("px"))
            sz_f = abs(_f(fl.get("sz")))
            ntl_f = px_f * sz_f
            fee_f = _normalize_fill_fee_usd(fl, c_fl, px_f)
            cpnl_f = _f(fl.get("closedPnl"))
            w_fills_cnt += 1
            w_vol += ntl_f
            w_fees += fee_f
            w_real += cpnl_f
            wc = w_coin.setdefault(c_fl, {"realized": 0.0, "fees": 0.0, "funding": 0.0, "vol": 0.0, "fills": 0.0})
            wc["realized"] += cpnl_f
            wc["fees"] += fee_f
            wc["vol"] += ntl_f
            wc["fills"] += 1.0
            if ntl_f > 0.0:
                ck_w = _markout_cache_key(fl)
                ce_w = mk_cache.get(ck_w) if mk_cache else None
                raw_mk_w = ce_w.get("mk_bps") if isinstance(ce_w, dict) else None
                raw_dmk_w = ce_w.get("dmk_bps") if isinstance(ce_w, dict) else None
                mk_w = _f(raw_mk_w) if (raw_mk_w is not None and math.isfinite(_f(raw_mk_w, float("nan")))) else None
                dmk_w = _f(raw_dmk_w) if (raw_dmk_w is not None and math.isfinite(_f(raw_dmk_w, float("nan")))) else None
                if mk_w is not None:
                    w_mk_num += mk_w * ntl_f
                    w_mk_den += ntl_f
                if dmk_w is not None:
                    w_dmk_num += dmk_w * ntl_f
                    w_dmk_den += ntl_f
        w_fund_tot = 0.0
        for item in funding:
            ft_w = int(_f(item.get("time")))
            if ft_w > 0 and ft_w < w_cut:
                continue
            d_w = item.get("delta") if isinstance(item.get("delta"), dict) else item
            c_fw = str(d_w.get("coin") or "").strip()
            u_fw = _f(d_w.get("usdc"))
            w_fund_tot += u_fw
            if c_fw:
                wc = w_coin.setdefault(c_fw, {"realized": 0.0, "fees": 0.0, "funding": 0.0, "vol": 0.0, "fills": 0.0})
                wc["funding"] += u_fw
        w_net_pnl = w_real + w_fund_tot - w_fees
        # Resolve tightly-aligned MTM boundary equity for flow-adjusted live return (includes unrealized PnL delta).
        # Require baseline within +/- max_align_ms (<= 6h) of w_cut so live and paper windows measure the same horizon.
        max_align_ms = min(6 * 3_600_000, w_ms // 4)
        base_pt: tuple[int, float, float | None] | None = None
        best_dist: int | None = None
        for pt_e in eq_hist_pts:
            if pt_e[0] >= obs_ms_eff:
                continue
            dist = abs(pt_e[0] - w_cut)
            if dist <= max_align_ms and (best_dist is None or dist < best_dist):
                best_dist = dist
                base_pt = pt_e
        mtm_boundary_available = False
        w_live_ret_pct: float | None = None
        ledger_complete_flag = bool(snapshot.get("ledger_complete", ledger_rows is not None))
        if base_pt is not None and base_pt[1] > 0.0:
            b_ts, b_eq, b_flow = base_pt
            flow_known = False
            win_ext_flow = 0.0
            if b_flow is not None and persisted_net_flow is not None:
                win_ext_flow = persisted_net_flow - b_flow
                flow_known = True
            elif ledger_complete_flag:
                win_ledger = [
                    r
                    for r in (ledger_rows or [])
                    if isinstance(r, dict) and b_ts < int(_f(r.get("time"), 0.0)) <= obs_ms_eff
                ]
                win_ext_flow = float(net_external_usdc_flow_usd(win_ledger, acct_addr_str) or 0.0)
                flow_known = True
            if flow_known:
                mtm_pnl = (total_eq - b_eq) - win_ext_flow
                w_live_ret_pct = round((mtm_pnl / b_eq) * 100.0, 4)
                w_net_pnl = mtm_pnl
                mtm_boundary_available = True
        elif (
            ledger_complete_flag
            and bool(snapshot.get("fills_complete", True))
            and len(pos_map) == 0
            and abs(tot_unrealized) <= 1e-6
            and not has_pre_cutoff_perp_fills
            and not has_non_usdc_spot_bal
            and not has_any_spot_fills
        ):
            # Flat account with complete ledger and zero pre-cutoff fills: reconstruct starting equity before window P&L & flows
            win_ledger_fb = [
                r
                for r in (ledger_rows or [])
                if isinstance(r, dict) and w_cut < int(_f(r.get("time"), 0.0)) <= obs_ms_eff
            ]
            win_flow_fb = float(net_external_usdc_flow_usd(win_ledger_fb, acct_addr_str) or 0.0)
            start_eq_fb = total_eq - w_net_pnl - win_flow_fb
            if start_eq_fb > 1.0:
                w_live_ret_pct = round((w_net_pnl / start_eq_fb) * 100.0, 4)
                mtm_boundary_available = True
        w_paper_ret_pct: float | None = None
        if paper_ticks_df is not None and not paper_ticks_df.empty and "equity_usd" in paper_ticks_df.columns:
            ts_col_w = "tick_ms" if "tick_ms" in paper_ticks_df.columns else ("ts_ms" if "ts_ms" in paper_ticks_df.columns else None)
            if ts_col_w:
                df_p_sorted = paper_ticks_df.sort_values(ts_col_w)
                p_ts_arr = df_p_sorted[ts_col_w].astype(float).tolist()
                p_eq_arr = df_p_sorted["equity_usd"].astype(float).tolist()
                # Find paper start & end ticks tightly aligned within +/- max_align_ms of w_cut and obs_ms_eff
                p0_idx: int | None = None
                p0_best_dist: int | None = None
                p1_idx: int | None = None
                p1_best_dist: int | None = None
                for idx_p, pt_ms in enumerate(p_ts_arr):
                    pt_i = int(pt_ms)
                    if pt_i < obs_ms_eff:
                        dist_p0 = abs(pt_i - w_cut)
                        if dist_p0 <= max_align_ms and (p0_best_dist is None or dist_p0 < p0_best_dist):
                            p0_best_dist = dist_p0
                            p0_idx = idx_p
                    dist_p1 = abs(pt_i - obs_ms_eff)
                    if pt_i <= obs_ms_eff + max_align_ms and dist_p1 <= max_align_ms and (p1_best_dist is None or dist_p1 < p1_best_dist):
                        p1_best_dist = dist_p1
                        p1_idx = idx_p
                if p0_idx is not None and p1_idx is not None and p1_idx > p0_idx:
                    p0 = _f(p_eq_arr[p0_idx])
                    p1 = _f(p_eq_arr[p1_idx])
                    if p0 > 0.0 and p_ts_arr[p1_idx] > p_ts_arr[p0_idx]:
                        w_paper_ret_pct = round((p1 / p0 - 1.0) * 100.0, 4)
        w_per_coin = [
            {
                "coin": ck,
                "fills_count": int(cv["fills"]),
                "fill_volume_usd": round(cv["vol"], 2),
                "realized_pnl_usd": round(cv["realized"], 4),
                "funding_pnl_usd": round(cv["funding"], 4),
                "fees_usd": round(-cv["fees"], 4),
                "net_pnl_usd": round(cv["realized"] + cv["funding"] - cv["fees"], 4),
            }
            for ck, cv in sorted(w_coin.items(), key=lambda kv: -kv[1]["vol"])
        ]
        windowed_attr[w_label] = {
            "window": w_label,
            "cutoff_ms": w_cut,
            "mtm_boundary_available": mtm_boundary_available,
            "fills_count": w_fills_cnt,
            "total_volume_usd": round(w_vol, 2),
            "realized_price_pnl_usd": round(w_real, 4),
            "funding_pnl_usd": round(w_fund_tot, 4),
            "fees_usd": round(-w_fees, 4),
            "net_pnl_usd": round(w_net_pnl, 4),
            "testnet_return_pct": w_live_ret_pct,
            "paper_return_pct": w_paper_ret_pct,
            "vw_markout_bps": round(w_mk_num / w_mk_den, 2) if w_mk_den > 0 else None,
            "vw_deconfounded_markout_bps": round(w_dmk_num / w_dmk_den, 2) if w_dmk_den > 0 else None,
            "per_coin": w_per_coin,
        }

    return PostTradeAttribution(
        account_address=str(snapshot.get("account_address", "")),
        observed_at_ms=int(snapshot.get("observed_at_ms", 0)),
        equity_usd=round(total_eq, 4),
        perps_equity_usd=round(perps_eq, 4),
        spot_usdc_usd=round(spot_usdc, 4),
        open_positions_count=len(pos_map),
        open_orders_count=len(open_orders),
        total_fills=perp_fills_count,
        total_volume_usd=round(tot_vol, 2),
        maker_volume_share_pct=round((maker_vol / tot_vol * 100.0) if tot_vol > 0 else 0.0, 2),
        effective_fee_bps=round((tot_fees / tot_vol * 1e4) if tot_vol > 0 else 0.0, 3),
        audit_orders_placed=len(audit_oids),
        audit_orders_filled=audit_filled,
        audit_orders_resting=audit_resting,
        real_alo_fill_rate_pct=round(real_alo_fill_rate, 1) if real_alo_fill_rate is not None else None,
        realized_price_pnl_usd=round(tot_realized, 4),
        unrealized_price_pnl_usd=round(tot_unrealized, 4),
        funding_pnl_usd=round(tot_funding, 4),
        fees_usd=round(-tot_fees, 4),
        net_attributed_pnl_usd=round(net_attr, 4),
        vw_markout_bps=round(tot_mk_num / tot_mk_den, 2) if tot_mk_den > 0 else None,
        min_liq_distance_pct=round(min(liq_dists), 2) if liq_dists else None,
        liq_warnings=liq_warnings,
        per_coin=per_coin,
        paper_comparison=paper_cmp,
        adl_warnings=adl_warnings,
        api_reqs_per_usd_vol=api_reqs_per_usd,
        api_quota_health=api_quota_health,
        vw_mark_drift_bps=round(tot_dr_num / tot_dr_den, 2) if tot_dr_den > 0 else None,
        markout_horizon_s=MARKOUT_HORIZON_MS // 1000,
        markout_fills_used=mk_fills_used,
        audit_actions_count=audit_actions,
        audit_fill_volume_usd=round(audit_vol, 2),
        mixed_account_warning=mixed_warning,
        withdrawable_usd=round(eff_withdrawable, 4),
        deposited_capital_usd=round(eff_dep_cap, 4),
        net_external_flow_usd=persisted_net_flow,
        account_return_pct=round(acct_ret_pct, 4),
        vw_deconfounded_markout_bps=round(tot_dmk_num / tot_dmk_den, 2) if tot_dmk_den > 0 else None,
        vw_market_confounding_bps=round(tot_conf_num / tot_dmk_den, 2) if tot_dmk_den > 0 else None,
        illiquid_fills_gt_100bps_drift_count=illiquid_gt_100bps_count,
        windowed_attribution=windowed_attr,
    )


def format_attribution_markdown(attr: PostTradeAttribution) -> str:
    ts = datetime.fromtimestamp(attr.observed_at_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fill_rate_txt = f"{attr.real_alo_fill_rate_pct:.1f}% ({attr.audit_orders_filled}/{attr.audit_orders_placed})" if attr.real_alo_fill_rate_pct is not None else "—"
    mk_txt = f"{attr.vw_markout_bps:+.2f} б.п." if attr.vw_markout_bps is not None else "—"
    if attr.vw_deconfounded_markout_bps is not None:
        mk_txt = f"{mk_txt} (очищ. от BTC: {attr.vw_deconfounded_markout_bps:+.2f} б.п.)"
    min_liq_txt = f"{attr.min_liq_distance_pct:.1f}%" if attr.min_liq_distance_pct is not None else "нет (cross/flat)"

    lines = [
        f"# Пост-трейд атрибуция Hyperliquid Testnet ({ts})",
        "",
        f"- Адрес: `{attr.account_address}` · Баланс: **${attr.equity_usd:,.2f}** (Spot USDC ${attr.spot_usdc_usd:,.2f} · маржа Perps ${attr.perps_equity_usd:,.2f})",
        f"- **Атрибуция PnL:** всего **{attr.net_attributed_pnl_usd:+,.2f}$** = Realized {attr.realized_price_pnl_usd:+,.2f}$ + Unrealized {attr.unrealized_price_pnl_usd:+,.2f}$ + Funding {attr.funding_pnl_usd:+,.2f}$ + Fees {attr.fees_usd:+,.2f}$",
        f"- **Качество исполнения:** сделок {attr.total_fills}, оборот ${attr.total_volume_usd:,.2f}, **Maker доля {attr.maker_volume_share_pct:.1f}%**, факт. комиссия **{attr.effective_fee_bps:.2f} б.п.**, реальный **ALO Fill Rate {fill_rate_txt}**, VW Markout **{mk_txt}**",
        f"- **Риск маржи & API Rate-Limit:** открыто {attr.open_positions_count} поз. / {attr.open_orders_count} ордеров · мин. дистанция до ликвидации: **{min_liq_txt}** · API quota: **`{attr.api_quota_health}`** ({f'{attr.api_reqs_per_usd_vol:.3f} req/$' if attr.api_reqs_per_usd_vol is not None else '—'})",
    ]
    if attr.paper_comparison:
        pc = attr.paper_comparison
        lines.append(
            f"- **Сверка Testnet vs Paper L2:** Testnet `{pc['testnet_return_pct']:+.3f}%` vs Paper `{pc['paper_return_pct']:+.3f}%` "
            f"(расхождение `{pc['tracking_diff_pct']:+.3f}%`, Paper тиков: {pc['paper_ticks']})"
        )
    if attr.liq_warnings:
        lines += ["", "> ⚠️ **Предупреждения по ликвидации (< 15%):**", *[f"> - {w}" for w in attr.liq_warnings]]
    if attr.adl_warnings:
        lines += ["", "> 🚨 **Предупреждения по ADL-очереди (автоделеверидж):**", *[f"> - {w}" for w in attr.adl_warnings]]

    lines += [
        "",
        "## Разрез по монетам",
        "",
        "| Монета | Позиция ($) | Режим | Филлов | Maker % | Net PnL | Markout | До ликв. | ADL Rank |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in attr.per_coin:
        side = "Лонг" if c.position_sz > 0 else ("Шорт" if c.position_sz < 0 else "Закрыта")
        pos_txt = f"{side} ${c.position_usd:,.1f}" if c.position_usd > 0 else "Закрыта"
        mk = f"{c.vw_markout_bps:+.1f} б.п." if c.vw_markout_bps is not None else "—"
        lq = f"{c.liq_distance_pct:.1f}%" if c.liq_distance_pct is not None else "—"
        adl_t = f"{c.adl_rank_score:.2f}" if c.adl_rank_score is not None else "—"
        lines.append(
            f"| **{c.coin}** | {pos_txt} | `{c.leverage_mode}` | {c.fills_count} | {c.maker_share_pct:.0f}% | "
            f"{c.net_pnl_usd:+,.2f}$ | {mk} | {lq} | {adl_t} |"
        )
    return "\n".join(lines) + "\n"


def format_attribution_telegram_rich_html(attr: PostTradeAttribution, *, max_rows: int = 12) -> str:
    """Plain-Russian Telegram Rich HTML table (``sendRichMessage``) for post-trade attribution."""
    dt = datetime.fromtimestamp(attr.observed_at_ms / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    pnl_dot = "🟢" if attr.net_attributed_pnl_usd >= 0 else "🔴"
    fill_txt = f"{attr.real_alo_fill_rate_pct:.0f}% ({attr.audit_orders_filled}/{attr.audit_orders_placed})" if attr.real_alo_fill_rate_pct is not None else "—"
    mk_txt = f"{attr.vw_markout_bps:+.1f} б.п." if attr.vw_markout_bps is not None else "—"
    if attr.vw_deconfounded_markout_bps is not None:
        mk_txt = f"{mk_txt} (ex-BTC {attr.vw_deconfounded_markout_bps:+.1f} б.п.)"

    parts = [
        f"<h1>🧾 Атрибуция сделок Testnet · {html.escape(date_str)}</h1>",
        (
            f"<p>{pnl_dot} <b>Итого PnL:</b> {attr.net_attributed_pnl_usd:+,.2f}$ "
            f"(цена {attr.realized_price_pnl_usd + attr.unrealized_price_pnl_usd:+,.2f}$, "
            f"фандинг {attr.funding_pnl_usd:+,.2f}$, комиссии {attr.fees_usd:+,.2f}$)<br>"
            f"<b>Исполнение ({html.escape(time_str)}):</b> Maker <b>{attr.maker_volume_share_pct:.0f}%</b> · "
            f"комиссия {attr.effective_fee_bps:.2f} б.п. · ALO Fill {html.escape(fill_txt)} · Markout {html.escape(mk_txt)} · "
            f"API: <b>{html.escape(attr.api_quota_health)}</b></p>"
        ),
    ]
    if attr.liq_warnings:
        parts.append(f"<p>⚠️ <b>Риск ликвидации:</b> {html.escape('; '.join(attr.liq_warnings))}</p>")
    if attr.adl_warnings:
        parts.append(f"<p>🚨 <b>Риск ADL (автоделеверидж):</b> {html.escape('; '.join(attr.adl_warnings))}</p>")

    if attr.per_coin:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Позиция</th>'
            '<th align="right">PnL</th>'
            '<th align="right">Markout</th>'
            '<th align="right">До ликв.</th>'
            "</tr>"
        ]
        for c in attr.per_coin[:max_rows]:
            if c.position_sz > 0:
                pos_txt = f"🟢 Лонг ${c.position_usd:,.0f}"
            elif c.position_sz < 0:
                pos_txt = f"🔴 Шорт ${c.position_usd:,.0f}"
            else:
                pos_txt = "⚪ Закрыта"
            c_dot = "🟢" if c.net_pnl_usd > 0.01 else ("🔴" if c.net_pnl_usd < -0.01 else "⚪")
            mk = f"{c.vw_markout_bps:+.1f}" if c.vw_markout_bps is not None else "—"
            lq = f"{c.liq_distance_pct:.1f}%" if c.liq_distance_pct is not None else "—"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(c.coin)}</b></td>'
                f'<td align="left">{html.escape(pos_txt)}</td>'
                f'<td align="right">{c_dot} {c.net_pnl_usd:+,.2f}$</td>'
                f'<td align="right">{html.escape(mk)}</td>'
                f'<td align="right">{html.escape(lq)}</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Пост-трейд аудит Hyperliquid Testnet (userFills + userFunding + L2 markout)</footer>")
    return "".join(parts)
