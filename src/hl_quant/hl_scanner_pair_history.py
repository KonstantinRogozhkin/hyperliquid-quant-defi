"""History behind a Market Radar scanner row (HIP-3 cross-builder pair or HyperCore spot+perp carry).

The legs are always resolved from the scanner's own artifacts (never from request input), then enriched with:

* hourly closes of both legs (Hyperliquid ``candleSnapshot``; spot pairs use their ``@index`` coin) and the
  basis between them in bps;
* hourly realized funding of every perp leg (``fundingHistory``) and the net carry the pair would have collected;
* the scanner's own 30-minute history for HIP-3 (``hl_frontier_history/hip3_history.parquet``).

All network calls are public, read-only market data and cached in-process.
"""

from __future__ import annotations

import json
import math
import statistics
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from hl_quant.common.hl_weight import spend_info_weight
from hl_quant.common.http import make_client
from hl_quant.hl_position_spread import HL_INFO_URL, HOUR_MS, HTTP_TIMEOUT_S, _hour, fetch_hourly_closes

LOOKBACK_MS = 7 * 24 * HOUR_MS
HOURS_PER_YEAR = 24 * 365
FUNDING_CACHE_TTL_S = 300.0
SCANNER_HISTORY_COLUMNS = (
    "spread_apr_pct",
    "oracle_divergence_bps",
    "exec_basis_5k_bps",
    "l2_slip_5k_bps",
    "payback_hours_5k",
)

FetchCloses = Callable[[str, str, int, int], dict[int, float]]
FetchFunding = Callable[[str, int, int], dict[int, float]]


def _f(v: Any) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


# --------------------------------------------------------------------------- funding

_funding_lock = threading.Lock()
_funding_cache: dict[tuple[str, int], tuple[float, dict[int, float]]] = {}


def fetch_hourly_funding(coin: str, start_ms: int, end_ms: int) -> dict[int, float]:
    """Hourly funding *rate* (per hour, fraction) keyed by the settlement hour; cached for a few minutes."""
    key = (coin, _hour(start_ms))
    now_s = time.monotonic()
    with _funding_lock:
        hit = _funding_cache.get(key)
        if hit is not None and hit[0] > now_s:
            return dict(hit[1])
    out: dict[int, float] = {}
    cursor = start_ms
    with make_client(timeout=HTTP_TIMEOUT_S, retries=2) as client:
        for _ in range(4):  # 500 rows per page; 7d = 168 rows
            spend_info_weight(min(500, (end_ms - cursor) // HOUR_MS), 20)
            r = client.post(HL_INFO_URL, json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms})
            r.raise_for_status()
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                break
            for row in rows:
                ts, rate = _f(row.get("time")), _f(row.get("fundingRate"))
                if ts is not None and rate is not None:
                    out[_hour(int(ts))] = rate
            last_ts = max(int(_f(row.get("time")) or 0) for row in rows)
            if len(rows) < 500 or last_ts <= cursor:
                break
            cursor = last_ts + 1
    with _funding_lock:
        if len(_funding_cache) > 256:
            _funding_cache.clear()
        _funding_cache[key] = (now_s + FUNDING_CACHE_TTL_S, out)
    return dict(out)


def clear_funding_cache() -> None:
    with _funding_lock:
        _funding_cache.clear()


# --------------------------------------------------------------------------- leg resolution


def _latest_hip3_legs(
    data_root: Path,
    base: str,
    *,
    short: str | None = None,
    long: str | None = None,
    prefer_live: bool = False,
) -> dict[str, Any] | None:
    """Short/long legs the HIP-3 scanner saw for ``base``.

    When the clicked row names its legs (``short``/``long``), only an artifact row with exactly that pair is
    accepted, so a live-scan row whose builders or direction changed never resolves to the older persistence pair.
    Without explicit legs the preferred artifact (persistence, or live scan with ``prefer_live``) wins.
    """
    summary = _read_json(data_root / "hl_frontier_history" / "latest_summary.json") or {}
    persistence = [r for r in summary.get("hip3_persistence") or [] if isinstance(r, dict)]
    snap = _read_json(data_root / "hl_hip3_arb" / "snapshot.json") or {}
    live = [r for r in snap.get("cross_builder_opps") or [] if isinstance(r, dict)]
    sources = [live, persistence] if prefer_live else [persistence, live]

    def _match(row: dict[str, Any]) -> bool:
        if row.get("base_symbol") != base or not row.get("short_symbol") or not row.get("long_symbol"):
            return False
        if short is not None and long is not None:
            return row["short_symbol"] == short and row["long_symbol"] == long
        return True

    for rows in sources:
        for row in rows:
            if _match(row):
                return {"short": str(row["short_symbol"]), "long": str(row["long_symbol"]), "row": row}
    hist = _hip3_history_frame(data_root)
    if hist is not None and not hist.empty:
        sub = hist[hist["base_symbol"] == base]
        if short is not None and long is not None and "short_symbol" in sub.columns and "long_symbol" in sub.columns:
            sub = sub[(sub["short_symbol"] == short) & (sub["long_symbol"] == long)]
        if not sub.empty:
            last = sub.sort_values("ts_ms").iloc[-1]
            return {"short": str(last["short_symbol"]), "long": str(last["long_symbol"]), "row": {}}
    return None


def _hip3_history_frame(data_root: Path) -> Any:
    path = data_root / "hl_frontier_history" / "hip3_history.parquet"
    if not path.exists():
        return None
    try:
        from hl_quant.hl_analytics_risk import _read_parquet_cached

        return _read_parquet_cached(path)
    except Exception:  # noqa: BLE001 - corrupt/partial parquet degrades to "no scanner history"
        return None


def _scanner_history(data_root: Path, base: str, short: str, long: str, start_ms: int) -> list[dict[str, Any]]:
    df = _hip3_history_frame(data_root)
    if df is None or df.empty or "base_symbol" not in df.columns:
        return []
    sub = df[(df["base_symbol"] == base) & (df["ts_ms"] >= start_ms)]
    if "short_symbol" in sub.columns and "long_symbol" in sub.columns:
        sub = sub[(sub["short_symbol"] == short) & (sub["long_symbol"] == long)]
    out: list[dict[str, Any]] = []
    for rec in sub.sort_values("ts_ms").to_dict("records"):
        pt: dict[str, Any] = {"ts_ms": int(rec["ts_ms"])}
        for col in SCANNER_HISTORY_COLUMNS:
            v = _f(rec.get(col))
            pt[col] = round(v, 4) if v is not None else None
        out.append(pt)
    return out


def _spot_perp_opportunity(data_root: Path, base: str) -> dict[str, Any] | None:
    """Same artifact fallback as the overview: paper engine snapshot, else the standalone scanner's snapshot."""
    for rel in ("hl_spot_perp_paper/snapshot.json", "hl_spot_perp_arb/snapshot.json"):
        snap = _read_json(data_root / rel)
        if not snap:
            continue
        for opp in snap.get("opportunities") or []:
            if isinstance(opp, dict) and opp.get("base_symbol") == base:
                return opp
    return None


# --------------------------------------------------------------------------- payload


def _stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return round(mean, 3), round(std, 3)


def build_scanner_pair_payload(
    data_root: Path,
    kind: str,
    base: str,
    *,
    short: str | None = None,
    long: str | None = None,
    source: str | None = None,
    now_ms: int | None = None,
    fetch_closes: FetchCloses | None = None,
    fetch_funding: FetchFunding | None = None,
) -> dict[str, Any] | None:
    """Payload for the scanner-row modal; ``None`` when the scanner has never seen ``base`` for ``kind``."""
    data_root = Path(data_root)
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = _hour(now - LOOKBACK_MS)
    closes_fn = fetch_closes or fetch_hourly_closes
    funding_fn = fetch_funding or fetch_hourly_funding

    if kind == "hip3":
        found = _latest_hip3_legs(data_root, base, short=short, long=long, prefer_live=source == "live")
        if found is None:
            return None
        legs = [
            {"side": "long", "venue": found["long"].partition(":")[0] if ":" in found["long"] else "hl",
             "symbol": found["long"], "coin": found["long"], "perp": True},
            {"side": "short", "venue": found["short"].partition(":")[0] if ":" in found["short"] else "hl",
             "symbol": found["short"], "coin": found["short"], "perp": True},
        ]
        snapshot: dict[str, Any] = {k: v for k, v in (found.get("row") or {}).items() if not isinstance(v, (dict, list))}
        scanner = _scanner_history(data_root, base, found["short"], found["long"], start_ms)
        direction = f"Short {found['short']} / Long {found['long']}"
    elif kind == "spot_perp":
        opp = _spot_perp_opportunity(data_root, base)
        if opp is None or not opp.get("spot_pair"):
            return None
        spot_coin = str(opp["spot_pair"])
        # forward = long spot / short perp (earns positive funding); reverse = short (borrowed) spot / long perp
        # (earns negative funding).
        if str(opp.get("direction") or "forward") == "reverse":
            legs = [
                {"side": "long", "venue": "hl", "symbol": base, "coin": base, "perp": True},
                {"side": "short", "venue": "hl_spot", "symbol": spot_coin, "coin": spot_coin, "perp": False},
            ]
            direction = f"Short {spot_coin} / Long {base}"
        else:
            legs = [
                {"side": "long", "venue": "hl_spot", "symbol": spot_coin, "coin": spot_coin, "perp": False},
                {"side": "short", "venue": "hl", "symbol": base, "coin": base, "perp": True},
            ]
            direction = f"Long {spot_coin} / Short {base}"
        snapshot = {k: v for k, v in opp.items() if not isinstance(v, (dict, list))}
        scanner = []
    else:
        return None

    warnings: list[str] = []

    def _closes(leg: dict[str, Any]) -> dict[int, float]:
        try:
            return closes_fn("hl", leg["coin"], start_ms, now)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{leg['coin']}: candles unavailable ({type(exc).__name__})")
            return {}

    def _funding(leg: dict[str, Any]) -> dict[int, float]:
        if not leg["perp"]:
            return {}
        try:
            return funding_fn(leg["coin"], start_ms, now)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{leg['coin']}: funding history unavailable ({type(exc).__name__})")
            return {}

    with ThreadPoolExecutor(max_workers=4) as pool:
        close_maps = list(pool.map(_closes, legs))
        funding_maps = list(pool.map(_funding, legs))

    long_c, short_c = close_maps
    points: list[dict[str, Any]] = []
    basis_vals: list[float] = []
    for t in sorted(set(long_c) & set(short_c)):
        lp, sp = long_c[t], short_c[t]
        basis = (sp - lp) / lp * 1e4 if lp > 0 else None
        if basis is not None:
            basis_vals.append(basis)
        points.append({"ts_ms": t, "long_px": round(lp, 8), "short_px": round(sp, 8),
                       "spread_bps": round(basis, 3) if basis is not None else None})

    # Net carry per hour: a short perp leg receives positive funding, a long perp leg pays it. A spot leg has
    # no funding, so only the perp side(s) count (reverse spot+perp earns when funding is negative).
    long_f, short_f = funding_maps
    long_perp, short_perp = bool(legs[0]["perp"]), bool(legs[1]["perp"])
    funding: list[dict[str, Any]] = []
    hours = sorted(set(long_f) | set(short_f))
    for t in hours:
        s_rate = short_f.get(t) if short_perp else 0.0
        l_rate = long_f.get(t) if long_perp else 0.0
        if s_rate is None or l_rate is None:
            continue
        net = s_rate - l_rate
        funding.append({
            "ts_ms": t,
            "short_apr_pct": round(s_rate * HOURS_PER_YEAR * 100, 3) if short_perp else None,
            "long_apr_pct": round(l_rate * HOURS_PER_YEAR * 100, 3) if long_perp else None,
            "net_apr_pct": round(net * HOURS_PER_YEAR * 100, 3),
        })

    def _realized(window_h: int) -> float | None:
        recent = [p["net_apr_pct"] for p in funding if p["ts_ms"] >= now - window_h * HOUR_MS]
        return round(statistics.fmean(recent), 2) if recent else None

    basis_mean, basis_std = _stats(basis_vals)
    positive_share = (
        round(100.0 * sum(1 for p in funding if p["net_apr_pct"] > 0) / len(funding), 1) if funding else None
    )
    return {
        "kind": kind,
        "base_symbol": base,
        "direction": direction,
        "observed_at_ms": now,
        "window_start_ms": start_ms,
        "legs": [{k: lg[k] for k in ("side", "venue", "symbol")} | {"has_history": bool(close_maps[i])}
                 for i, lg in enumerate(legs)],
        "points": points,
        "funding": funding,
        "scanner_history": scanner,
        "snapshot": snapshot,
        "stats": {
            "basis_now_bps": round(basis_vals[-1], 3) if basis_vals else None,
            "basis_mean_bps": basis_mean,
            "basis_std_bps": basis_std,
            "realized_net_apr_24h_pct": _realized(24),
            "realized_net_apr_7d_pct": _realized(7 * 24),
            "funding_positive_share_pct": positive_share,
            "funding_hours": len(funding),
        },
        "warnings": warnings,
    }
