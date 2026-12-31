"""Standalone FinzData daily REST feed with immutable write-once vintage archive.

Reads ``FINZDATA_API_KEY`` strictly from environment variables and sends it only in the
``X-API-Key`` HTTP header (never in query strings, logs, or serialized snapshots).

Stores compact artifacts under ``<data_root>/hl_finzdata_feed/``:
- ``model_latest.json``: canonical Quantitative Macro Model snapshot (quadrant, stress prob, risk-off count).
- ``crypto_flows.parquet``: spot BTC/ETH ETF net flows and stablecoin supply vintages.
- ``index_daily.parquet``: VIX/VIX3M/VIX9D/SKEW/SPX/NDX/DXY daily OHLC bars.
- ``gex_daily.parquet``: point-in-time dealer gamma exposure (GEX) for SPX, ETFs, crypto proxies & HIP-3 equities.
- ``short_interest.parquet``: short interest for crypto proxies & HIP-3 equities.
- ``cot_positioning.parquet``: weekly CFTC Commitments of Traders positioning.
- ``futures_daily.parquet``: continuous daily futures bars for macro/commodity/crypto roots.
- ``macro_vintages.parquet``: point-in-time macro series (WALCL, WTREGEN, RRPONTSYD, NFCI, CFNAIMA3, PCEPILFE).
- ``vintage/<dataset>/<YYYY-MM-DD>.(parquet|json)``: immutable write-once snapshots + SHA-256 ``manifest.json``.
- ``snapshot.json``: compact read-only summary consumed by ``finzdata_macro_filter`` and diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import finzdata_api_key
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.parquet import write_parquet_atomic
from hl_quant.common.redaction import redact_secrets
from hl_quant.data.uw_feed import CRYPTO_PROXY_TICKERS, DEFAULT_HIP3_US_EQUITIES

logger = logging.getLogger("hl_quant.data.finzdata_feed")

FINZDATA_BASE_URL = "https://api.finzdata.com"
FINZDATA_MCP_URL = "https://api.finzdata.com/mcp"
FINZDATA_FEED_SCHEMA = "hl_finzdata_feed_v1"
FINZDATA_FEED_DIR_NAME = "hl_finzdata_feed"
DEFAULT_REQUEST_DELAY_S = 1.05

DEFAULT_INDEX_SYMBOLS: tuple[str, ...] = ("VIX", "VIX3M", "VIX9D", "SKEW", "SPX", "NDX", "DXY")
DEFAULT_FUTURES_ROOTS: tuple[str, ...] = ("ES", "NQ", "GC", "CL", "SI", "ZN", "BTC", "MET")
DEFAULT_COT_MARKETS: tuple[str, ...] = ("BITCOIN", "ETHER", "GOLD", "CRUDE_OIL", "SILVER", "SP500", "NASDAQ")
DEFAULT_MACRO_SERIES: tuple[str, ...] = ("WALCL", "WTREGEN", "RRPONTSYD", "NFCI", "CFNAIMA3", "PCEPILFE")

YF_TO_FINZDATA_INDEX: dict[str, str] = {
    "^VIX": "VIX",
    "^VIX3M": "VIX3M",
    "^VIX9D": "VIX9D",
    "^SKEW": "SKEW",
    "^GSPC": "SPX",
    "^NDX": "NDX",
    "DX-Y.NYB": "DXY",
}
_YF_COLS = ["day", "ticker", "open", "high", "low", "close", "volume"]


def _dedup(items: Sequence[str], limit: int | None = None) -> tuple[str, ...]:
    out = tuple(dict.fromkeys(str(x).strip().upper() for x in items if str(x).strip()))
    return out[: max(1, int(limit))] if limit is not None else out


DEFAULT_GEX_TICKERS: tuple[str, ...] = _dedup(
    ("SPX", "SPY", "QQQ", "IBIT", "ETHA") + CRYPTO_PROXY_TICKERS + DEFAULT_HIP3_US_EQUITIES
)
DEFAULT_SHORT_INTEREST_TICKERS: tuple[str, ...] = _dedup(CRYPTO_PROXY_TICKERS + DEFAULT_HIP3_US_EQUITIES)


class FinzDataApiError(RuntimeError):
    """Typed HTTP/plan error with redacted message and optional status classification."""

    def __init__(self, message: str, *, status_code: int | None = None, kind: str = "error") -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code
        self.kind = kind


def _classify_http_status(code: int) -> str:
    if code == 401:
        return "unauthorized"
    if code == 403:
        return "plan_restricted"
    if code == 429:
        return "rate_limited"
    return "error"


def _make_default_fetcher(
    api_key: str,
    *,
    client: Any,
    request_delay_s: float = DEFAULT_REQUEST_DELAY_S,
) -> Callable[[str, dict[str, Any]], Any]:
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    delay = max(0.0, min(5.0, float(request_delay_s)))
    last_call: list[float] = []

    def _fetch(path: str, params: dict[str, Any]) -> Any:
        if delay > 0.0 and last_call:
            elapsed = time.monotonic() - last_call[0]
            if elapsed < delay:
                time.sleep(delay - elapsed)
        last_call[:] = [time.monotonic()]
        url = f"{FINZDATA_BASE_URL}{path}"
        resp = client.get(url, params=params, headers=headers)
        if resp.status_code >= 400:
            raise FinzDataApiError(
                f"FinzData HTTP {resp.status_code} on {path}",
                status_code=int(resp.status_code),
                kind=_classify_http_status(int(resp.status_code)),
            )
        return resp.json()

    return _fetch


def _fetch_model_via_mcp(client: Any, api_key: str) -> dict[str, Any]:
    """Fetch ``get_quant_model`` via FinzData MCP when REST ``/v1/model/latest`` returns HTTP 403."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {api_key}",
    }
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "get_quant_model", "arguments": {}},
    }
    resp = client.post(FINZDATA_MCP_URL, json=body, headers=headers)
    if resp.status_code >= 400:
        raise FinzDataApiError(
            f"FinzData MCP HTTP {resp.status_code} calling get_quant_model",
            status_code=int(resp.status_code),
            kind=_classify_http_status(int(resp.status_code)),
        )
    rpc = resp.json()
    result = rpc.get("result") if isinstance(rpc, Mapping) else None
    contents = result.get("content") if isinstance(result, Mapping) else None
    if isinstance(contents, list):
        for item in reversed(contents):
            if not isinstance(item, Mapping):
                continue
            text = str(item.get("text") or "").strip()
            if not text.startswith("{"):
                continue
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                note_degraded(__name__, "parse_mcp_model_block", exc)
                continue
            if isinstance(parsed, Mapping) and isinstance(parsed.get("result"), Mapping):
                return dict(parsed["result"])
            if isinstance(parsed, Mapping) and parsed.get("ok") is False:
                raise FinzDataApiError(f"FinzData MCP get_quant_model error: {parsed.get('error')}")
    raise FinzDataApiError("FinzData MCP get_quant_model returned no JSON payload")


def _rows_from_payload(payload: Any) -> list[dict[str, Any]]:
    """Normalize dict/list/tabular JSON payloads from FinzData REST endpoints into list-of-dicts."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("rows", "data", "results", "bars", "items", "series"):
        val = payload.get(key)
        if isinstance(val, list):
            if val and isinstance(val[0], dict):
                return val
            cols = payload.get("columns")
            if isinstance(cols, list) and val and isinstance(val[0], (list, tuple)):
                return [dict(zip(cols, row, strict=False)) for row in val]
            if not val:
                return []
    return []


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _compute_risk_off_from_labels(
    labels: Mapping[str, Any],
    *,
    stress_prob: float | None = None,
) -> int | None:
    """Count canonical FinzData risk-off signals from published regime labels and stress prob (0..7)."""
    if (not isinstance(labels, Mapping) or not labels) and stress_prob is None:
        return None
    checks = {
        "fincond_direction": {"TIGHTENING"},
        "credit_direction": {"TIGHTENING"},
        "liquidity_direction": {"CONTRACTING"},
        "credit_stress": {"ELEVATED", "STRESSED", "SEVERE", "HIGH"},
        "growth_level": {"BELOW_TREND"},
        "inflation_direction": {"RISING"},
        "market_stress": {"STRESSED", "HIGH_VOL", "HIGH"},
    }
    found = 0
    count = 0
    has_stress_label = False
    for key, bad_vals in checks.items():
        entry = labels.get(key) if isinstance(labels, Mapping) else None
        raw = entry.get("label") if isinstance(entry, Mapping) else entry
        if raw is None:
            continue
        found += 1
        if key == "market_stress":
            has_stress_label = True
        if str(raw).strip().upper() in bad_vals:
            count += 1
    if found == 0:
        return None
    if not has_stress_label and stress_prob is not None:
        found += 1
        if stress_prob > 0.50:
            count += 1
    return count


def _parse_stress_prob(payload: Mapping[str, Any], labels: Mapping[str, Any]) -> float | None:
    """Extract normalized market stress probability in ``[0, 1]`` from ``/v1/model/latest`` or MCP."""
    candidates: list[Any] = [
        payload.get("market_stress_prob"),
        payload.get("stress_prob"),
        payload.get("prob_stressed"),
        payload.get("p_high_vol"),
    ]
    stress_obj = payload.get("market_stress") or payload.get("stress")
    if isinstance(stress_obj, Mapping):
        candidates.extend(
            [
                stress_obj.get("prob_stressed"),
                stress_obj.get("probability"),
                stress_obj.get("prob"),
                stress_obj.get("value"),
            ]
        )
    elif stress_obj is not None:
        candidates.append(stress_obj)
    lbl_entry = labels.get("market_stress")
    if isinstance(lbl_entry, Mapping):
        candidates.extend([lbl_entry.get("probability"), lbl_entry.get("prob"), lbl_entry.get("value")])
    for raw in candidates:
        val = _to_float(raw)
        if val is None:
            continue
        if 1.0 < val <= 100.0:
            val /= 100.0
        if 0.0 <= val <= 1.0:
            return round(val, 6)
    return None


def _extract_model_summary(payload: Any, *, fallback_date: str) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"as_of_date": fallback_date, "macro_quadrant": None, "market_stress_prob": None, "risk_off_count": None, "labels": {}, "nowcast": {}}
    raw_labels = payload.get("labels")
    labels: dict[str, Any] = dict(raw_labels) if isinstance(raw_labels, Mapping) else {}
    quad_entry = labels.get("macro_quadrant") or payload.get("macro_quadrant")
    quad = str(quad_entry.get("label") if isinstance(quad_entry, Mapping) else quad_entry) if quad_entry else None
    stress_prob = _parse_stress_prob(payload, labels)
    raw_scorecard = payload.get("risk_off_count")
    if raw_scorecard is None and isinstance(payload.get("risk_off_scorecard"), Mapping):
        raw_scorecard = payload["risk_off_scorecard"].get("count")
    risk_off = (
        int(raw_scorecard)
        if isinstance(raw_scorecard, (int, float)) and not isinstance(raw_scorecard, bool)
        else _compute_risk_off_from_labels(labels, stress_prob=stress_prob)
    )
    if risk_off is not None:
        risk_off = max(0, min(7, int(risk_off)))
    prov = payload.get("provenance")
    prov_as_of = prov.get("as_of") if isinstance(prov, Mapping) else None
    stress_obj = payload.get("stress")
    stress_as_of = stress_obj.get("asof") if isinstance(stress_obj, Mapping) else None
    as_of = str(
        payload.get("as_of_date")
        or payload.get("asof")
        or payload.get("date")
        or prov_as_of
        or stress_as_of
        or fallback_date
    )[:10]
    raw_nowcast = payload.get("nowcast")
    nowcast: dict[str, Any] = dict(raw_nowcast) if isinstance(raw_nowcast, Mapping) else {}
    return {
        "as_of_date": as_of,
        "macro_quadrant": quad,
        "market_stress_prob": stress_prob,
        "risk_off_count": risk_off,
        "labels": labels,
        "nowcast": nowcast,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _write_vintage_parquet(vintage_dir: Path, dataset: str, day_str: str, df: pd.DataFrame, manifest: dict[str, Any]) -> bool:
    if df.empty:
        return False
    target = vintage_dir / dataset / f"{day_str}.parquet"
    if target.exists():
        return False
    write_parquet_atomic(target, df)
    manifest.setdefault("files", {})[f"{dataset}/{day_str}.parquet"] = {
        "sha256": _sha256_file(target),
        "rows": int(len(df)),
    }
    return True


def _write_vintage_json(vintage_dir: Path, dataset: str, day_str: str, doc: dict[str, Any], manifest: dict[str, Any]) -> bool:
    target = vintage_dir / dataset / f"{day_str}.json"
    if target.exists():
        return False
    write_json_atomic(target, doc)
    manifest.setdefault("files", {})[f"{dataset}/{day_str}.json"] = {
        "sha256": _sha256_file(target),
        "rows": 1,
    }
    return True


def _summarize_crypto_flows(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    out: dict[str, Any] = {"rows": int(len(df))}
    date_col = next((c for c in ("date", "day", "as_of") if c in df.columns), None)
    if date_col:
        out["as_of_date"] = str(df[date_col].dropna().astype(str).max())[:10]
    for src, dst in (
        ("btc_etf_7d_usd_m", "btc_etf_7d_usd_m"),
        ("btc_net_flow", "btc_last_flow_usd_m"),
        ("eth_etf_7d_usd_m", "eth_etf_7d_usd_m"),
        ("eth_net_flow", "eth_last_flow_usd_m"),
        ("stablecoin_supply_bn", "stablecoin_supply_bn"),
        ("stablecoin_7d_chg_bn", "stablecoin_7d_chg_bn"),
    ):
        if src in df.columns:
            val = _to_float(df[src].dropna().iloc[-1]) if not df[src].dropna().empty else None
            if val is not None:
                out[dst] = round(val, 4)
    return out


def _summarize_gex(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"rows": 0, "tickers_covered": 0}
    tk_col = "ticker" if "ticker" in df.columns else None
    tickers = sorted(df[tk_col].dropna().astype(str).unique().tolist()) if tk_col else []
    summary: dict[str, Any] = {"rows": int(len(df)), "tickers_covered": len(tickers)}
    if tk_col and "SPX" in tickers:
        spx = df[df[tk_col] == "SPX"].sort_values("date" if "date" in df.columns else df.columns[0]).iloc[-1]
        for k in ("net_gex_bn", "flip", "call_wall", "put_wall"):
            v = _to_float(spx.get(k))
            if v is not None:
                summary[f"spx_{k}"] = round(v, 4)
    return summary


def _summarize_short_interest(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"rows": 0, "tickers_covered": 0, "high_si_tickers": []}
    tk_col = "ticker" if "ticker" in df.columns else None
    tickers = sorted(df[tk_col].dropna().astype(str).unique().tolist()) if tk_col else []
    high: list[str] = []
    si_col = next((c for c in ("short_pct_float", "short_interest_pct", "days_to_cover") if c in df.columns), None)
    if tk_col and si_col:
        thr = 15.0 if "pct" in si_col else 5.0
        dcol = next((c for c in ("settlement_date", "date", "ts", "day") if c in df.columns), df.columns[0])
        latest = df.sort_values(dcol).groupby(tk_col)[si_col].last()
        high = sorted(str(tk) for tk, val in latest.items() if (_to_float(val) or 0.0) >= thr)
    return {"rows": int(len(df)), "tickers_covered": len(tickers), "high_si_tickers": high[:20]}


def _fetch_multi_rows(
    fetcher: Callable[[str, dict[str, Any]], Any],
    path: str,
    param_name: str,
    items: Sequence[str],
    extra_params: dict[str, Any],
) -> tuple[pd.DataFrame, str, str | None]:
    rows: list[dict[str, Any]] = []
    statuses: list[str] = []
    last_err: str | None = None
    for item in items:
        try:
            payload = fetcher(path, {param_name: item, **extra_params})
            got = _rows_from_payload(payload)
            for row in got:
                row.setdefault(param_name, item)
            rows.extend(got)
            statuses.append("ok")
        except FinzDataApiError as exc:
            statuses.append(exc.kind)
            last_err = str(exc)
            if exc.kind in ("rate_limited", "unauthorized"):
                break
        except Exception as exc:
            statuses.append("error")
            last_err = redact_secrets(f"{type(exc).__name__}: {exc}")
            note_degraded(__name__, f"fetch_{path}:{item}", exc)
    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if rows and all(s == "ok" for s in statuses):
        return df, "ok", None
    if rows:
        return df, "partial", last_err
    for special in ("unauthorized", "plan_restricted", "rate_limited"):
        if special in statuses:
            return df, special, last_err
    return df, "empty" if all(s == "ok" for s in statuses) else "error", last_err


def _run_sync_with_fetcher(
    data_root: Path,
    *,
    now_utc: datetime,
    max_tickers: int,
    fetcher: Callable[[str, dict[str, Any]], Any],
    mcp_model_fetcher: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    feed_dir = Path(data_root) / FINZDATA_FEED_DIR_NAME
    vintage_dir = feed_dir / "vintage"
    feed_dir.mkdir(parents=True, exist_ok=True)
    day_str = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
    start_180 = (now_utc.astimezone(timezone.utc) - timedelta(days=180)).strftime("%Y-%m-%d")
    start_90 = (now_utc.astimezone(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
    start_365 = (now_utc.astimezone(timezone.utc) - timedelta(days=365)).strftime("%Y-%m-%d")
    manifest_path = vintage_dir / "manifest.json"
    manifest = read_json_safe(manifest_path)
    if not isinstance(manifest, dict):
        manifest = {"schema": FINZDATA_FEED_SCHEMA, "files": {}}

    datasets_status: dict[str, dict[str, Any]] = {}
    vintage_written = 0
    errors_count = 0

    # 1. Quantitative Macro Model latest
    model_summary: dict[str, Any] = {}
    try:
        model_raw = fetcher("/v1/model/latest", {})
        model_summary = _extract_model_summary(model_raw, fallback_date=day_str)
        if model_summary.get("market_stress_prob") is None:
            try:
                stress_rows = _rows_from_payload(fetcher("/v1/model/stress", {"start": start_90, "end": day_str}))
                if stress_rows:
                    sp = _parse_stress_prob(stress_rows[-1], {})
                    if sp is not None:
                        model_summary["market_stress_prob"] = sp
            except FinzDataApiError as exc:
                note_degraded(__name__, "fetch_model_stress_fallback", exc)
        write_json_atomic(feed_dir / "model_latest.json", model_summary)
        vintage_written += int(_write_vintage_json(vintage_dir, "model_latest", day_str, model_summary, manifest))
        datasets_status["model_latest"] = {"status": "ok", "rows": 1, "error": None}
    except FinzDataApiError as exc:
        if exc.kind == "plan_restricted" and mcp_model_fetcher is not None:
            try:
                model_summary = _extract_model_summary(mcp_model_fetcher(), fallback_date=day_str)
                write_json_atomic(feed_dir / "model_latest.json", model_summary)
                vintage_written += int(_write_vintage_json(vintage_dir, "model_latest", day_str, model_summary, manifest))
                datasets_status["model_latest"] = {"status": "ok", "rows": 1, "error": None, "source": "mcp"}
            except Exception as mcp_exc:
                note_degraded(__name__, "fetch_model_latest_mcp_fallback", mcp_exc)
                datasets_status["model_latest"] = {"status": exc.kind, "rows": 0, "error": str(exc)}
        else:
            datasets_status["model_latest"] = {"status": exc.kind, "rows": 0, "error": str(exc)}
            errors_count += int(exc.kind not in ("plan_restricted", "rate_limited"))
    except Exception as exc:
        err = redact_secrets(f"{type(exc).__name__}: {exc}")
        datasets_status["model_latest"] = {"status": "error", "rows": 0, "error": err}
        errors_count += 1
        note_degraded(__name__, "fetch_model_latest", exc)

    # 2. Crypto ETF flows & stablecoin supply
    flows_df = pd.DataFrame()
    try:
        flows_raw = fetcher("/v1/crypto/flows", {"start": start_180, "as_of": day_str})
        flows_df = pd.DataFrame(_rows_from_payload(flows_raw))
        if not flows_df.empty:
            write_parquet_atomic(feed_dir / "crypto_flows.parquet", flows_df)
            vintage_written += int(_write_vintage_parquet(vintage_dir, "crypto_flows", day_str, flows_df, manifest))
        datasets_status["crypto_flows"] = {"status": "ok" if not flows_df.empty else "empty", "rows": int(len(flows_df)), "error": None}
    except FinzDataApiError as exc:
        datasets_status["crypto_flows"] = {"status": exc.kind, "rows": 0, "error": str(exc)}
        errors_count += int(exc.kind not in ("plan_restricted", "rate_limited"))
    except Exception as exc:
        datasets_status["crypto_flows"] = {"status": "error", "rows": 0, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
        errors_count += 1
        note_degraded(__name__, "fetch_crypto_flows", exc)

    # 3-8. Small datasets first so Free-tier per-minute budgets populate macro/index/COT/futures before wide scans.
    jobs: list[tuple[str, str, str, tuple[str, ...], dict[str, Any]]] = [
        ("index_daily", "/v1/index/bars", "symbol", DEFAULT_INDEX_SYMBOLS, {"interval": "1day", "start": start_180, "end": day_str}),
        ("cot_positioning", "/v1/cot", "market", DEFAULT_COT_MARKETS, {"start": start_365, "end": day_str}),
        ("futures_daily", "/v1/futures/bars", "root", DEFAULT_FUTURES_ROOTS, {"continuous": "true", "interval": "1day", "start": start_180, "end": day_str}),
        ("macro_vintages", "/v1/macro", "series", DEFAULT_MACRO_SERIES, {"start": start_365, "as_of": day_str}),
        ("gex_daily", "/v1/gex/daily", "ticker", DEFAULT_GEX_TICKERS[:max_tickers], {"start": start_90, "end": day_str, "as_of": day_str}),
        ("short_interest", "/v1/short_interest", "ticker", DEFAULT_SHORT_INTEREST_TICKERS[:max_tickers], {"start": start_180, "end": day_str}),
    ]
    frames: dict[str, pd.DataFrame] = {}
    for name, path, param, items, extra in jobs:
        df, st, err = _fetch_multi_rows(fetcher, path, param, items, extra)
        frames[name] = df
        if not df.empty:
            write_parquet_atomic(feed_dir / f"{name}.parquet", df)
            vintage_written += int(_write_vintage_parquet(vintage_dir, name, day_str, df, manifest))
        datasets_status[name] = {"status": st, "rows": int(len(df)), "error": err}
        if st == "error":
            errors_count += 1

    write_json_atomic(manifest_path, manifest)

    index_latest: dict[str, float] = {}
    idx_df = frames.get("index_daily", pd.DataFrame())
    if not idx_df.empty and "symbol" in idx_df.columns and "close" in idx_df.columns:
        dcol = next((c for c in ("date", "ts", "day") if c in idx_df.columns), None)
        if dcol is not None:
            for sym, grp in idx_df.sort_values(dcol).groupby("symbol"):
                val = _to_float(grp["close"].dropna().iloc[-1]) if not grp["close"].dropna().empty else None
                if val is not None:
                    index_latest[str(sym)] = round(val, 4)

    ok_sets = sum(1 for v in datasets_status.values() if v["status"] in ("ok", "partial"))
    if ok_sets == len(datasets_status):
        overall = "ok"
    elif ok_sets > 0:
        overall = "partial"
    else:
        overall = "error"

    snapshot: dict[str, Any] = {
        "schema": FINZDATA_FEED_SCHEMA,
        "status": overall,
        "updated_at_utc": now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_date": str(model_summary.get("as_of_date") or day_str)[:10],
        "macro_model": model_summary,
        "crypto_flows_summary": _summarize_crypto_flows(flows_df),
        "index_latest": index_latest,
        "gex_summary": _summarize_gex(frames.get("gex_daily", pd.DataFrame())),
        "short_interest_summary": _summarize_short_interest(frames.get("short_interest", pd.DataFrame())),
        "datasets_status": datasets_status,
        "errors_count": errors_count,
        "vintage_files_written": vintage_written,
        "tickers_fetched": int(len(DEFAULT_GEX_TICKERS[:max_tickers])),
    }
    write_json_atomic(feed_dir / "snapshot.json", snapshot)
    return snapshot


def run_finzdata_feed_sync(
    data_root: Path,
    *,
    now_utc: datetime | None = None,
    max_tickers: int = 40,
    endpoint_fetcher: Callable[[str, dict[str, Any]], Any] | None = None,
    mcp_model_fetcher: Callable[[], Any] | None = None,
    environ: Mapping[str, str] | None = None,
    timeout_s: float = 20.0,
    request_delay_s: float | None = None,
) -> dict[str, Any]:
    """Run one daily FinzData sync with immutable write-once vintage archive.

    Returns ``{"status": "skipped_no_key", ...}`` without writing ``snapshot.json`` when
    ``FINZDATA_API_KEY`` is unset.
    """
    now = now_utc or datetime.now(timezone.utc)
    api_key = finzdata_api_key(environ)
    if not api_key and endpoint_fetcher is None:
        return {
            "schema": FINZDATA_FEED_SCHEMA,
            "status": "skipped_no_key",
            "updated_at_utc": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "errors_count": 0,
            "vintage_files_written": 0,
        }
    cap = max(10, min(200, int(max_tickers)))
    if endpoint_fetcher is not None:
        return _run_sync_with_fetcher(
            data_root,
            now_utc=now,
            max_tickers=cap,
            fetcher=endpoint_fetcher,
            mcp_model_fetcher=mcp_model_fetcher,
        )
    delay = DEFAULT_REQUEST_DELAY_S if request_delay_s is None else float(request_delay_s)
    with make_client(timeout=timeout_s, retries=1) as client:
        fetcher = _make_default_fetcher(api_key, client=client, request_delay_s=delay)
        mcp_fb = mcp_model_fetcher or (lambda: _fetch_model_via_mcp(client, api_key))
        return _run_sync_with_fetcher(
            data_root,
            now_utc=now,
            max_tickers=cap,
            fetcher=fetcher,
            mcp_model_fetcher=mcp_fb,
        )


def fetch_finzdata_daily_bars_for_yf_tickers(
    tickers: Sequence[str],
    *,
    start_date: str,
    end_date: str,
    api_key: str,
    client: Any | None = None,
    endpoint_fetcher: Callable[[str, dict[str, Any]], Any] | None = None,
    timeout_s: float = 15.0,
    max_total_s: float | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars from FinzData keyed by the original Yahoo Finance ticker names.

    Supports mapped indices (``^VIX``, ``^VIX3M``, ``^VIX9D``, ``^SKEW``, ``^GSPC``, ``^NDX``,
    ``DX-Y.NYB``) and plain US equity/ETF tickers. Unsupported tickers (FX ``=X``, futures ``=F``)
    or tickers remaining after ``max_total_s`` are skipped so callers fall back seamlessly to Yahoo Finance.
    """
    if not api_key and endpoint_fetcher is None:
        return pd.DataFrame(columns=_YF_COLS)

    deadline = (time.monotonic() + max(0.1, float(max_total_s))) if max_total_s is not None else None

    def _collect(fetcher: Callable[[str, dict[str, Any]], Any]) -> pd.DataFrame:
        out_rows: list[dict[str, Any]] = []
        for tk in tickers:
            if deadline is not None and time.monotonic() >= deadline:
                break
            raw_tk = str(tk or "").strip()
            if not raw_tk:
                continue
            if raw_tk in YF_TO_FINZDATA_INDEX:
                path = "/v1/index/bars"
                params = {"symbol": YF_TO_FINZDATA_INDEX[raw_tk], "interval": "1day", "start": start_date, "end": end_date}
            elif any(ch in raw_tk for ch in ("^", "=", "-")):
                continue
            else:
                path = "/v1/prices/daily"
                params = {"symbol": raw_tk, "adjust": "all", "start": start_date, "end": end_date}
            try:
                rows = _rows_from_payload(fetcher(path, params))
            except Exception as exc:
                note_degraded(__name__, f"finzdata_yf_bar:{raw_tk}", exc)
                continue
            for r in rows:
                day_val = r.get("date") or r.get("ts") or r.get("day")
                close_v = _to_float(r.get("close"))
                if not day_val or close_v is None or close_v <= 0.0:
                    continue
                day_ts = pd.to_datetime(str(day_val)[:10], utc=True, errors="coerce")
                if pd.isna(day_ts):
                    continue
                out_rows.append(
                    {
                        "day": day_ts,
                        "ticker": raw_tk,
                        "open": _to_float(r.get("open")) or close_v,
                        "high": _to_float(r.get("high")) or close_v,
                        "low": _to_float(r.get("low")) or close_v,
                        "close": close_v,
                        "volume": _to_float(r.get("volume")) or 0.0,
                    }
                )
        return pd.DataFrame(out_rows, columns=_YF_COLS) if out_rows else pd.DataFrame(columns=_YF_COLS)

    if endpoint_fetcher is not None:
        return _collect(endpoint_fetcher)
    if client is not None:
        return _collect(_make_default_fetcher(api_key, client=client))
    with make_client(timeout=timeout_s, retries=1) as own_client:
        return _collect(_make_default_fetcher(api_key, client=own_client))


def load_finzdata_snapshot(data_root: Path | None) -> dict[str, Any] | None:
    if data_root is None:
        return None
    doc = read_json_safe(Path(data_root) / FINZDATA_FEED_DIR_NAME / "snapshot.json")
    return doc if isinstance(doc, dict) else None


def build_finzdata_feed_view(data_root: Path | None, *, now_utc: datetime | None = None) -> dict[str, Any]:
    """Read-only API/diagnostic summary for ``hl_finzdata_feed``."""
    snap = load_finzdata_snapshot(data_root)
    if not snap:
        return {"status": "unavailable", "schema": FINZDATA_FEED_SCHEMA}
    now = now_utc or datetime.now(timezone.utc)
    updated = str(snap.get("updated_at_utc") or "")
    age_h: float | None = None
    if updated:
        try:
            dt = pd.Timestamp(updated)
            dt = dt.tz_localize("UTC") if dt.tzinfo is None else dt.tz_convert("UTC")
            age_h = round((pd.Timestamp(now).tz_convert("UTC") - dt).total_seconds() / 3600.0, 2)
        except ValueError as exc:
            note_degraded(__name__, "parse_finzdata_updated_at", exc)
    return {
        "schema": FINZDATA_FEED_SCHEMA,
        "status": snap.get("status", "unknown"),
        "updated_at_utc": updated or None,
        "as_of_date": snap.get("as_of_date"),
        "age_hours": age_h,
        "macro_model": snap.get("macro_model") or {},
        "crypto_flows_summary": snap.get("crypto_flows_summary") or {},
        "index_latest": snap.get("index_latest") or {},
        "gex_summary": snap.get("gex_summary") or {},
        "short_interest_summary": snap.get("short_interest_summary") or {},
        "datasets_status": snap.get("datasets_status") or {},
        "errors_count": int(snap.get("errors_count") or 0),
    }


def is_high_short_interest_symbol(
    snapshot: Mapping[str, Any] | None,
    symbol: str,
    *,
    now_ms: int | None = None,
    max_age_hours: float = 96.0,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if ``symbol`` is flagged high short-interest in a fresh snapshot.

    Fails open (``(False, "")``) when ``snapshot`` is missing, invalid, or older than ``max_age_hours``.
    """
    if not isinstance(snapshot, Mapping):
        return False, ""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return False, ""
    if now_ms is not None:
        updated = str(snapshot.get("updated_at_utc") or "").strip()
        if not updated:
            return False, ""
        try:
            dt = pd.Timestamp(updated)
            dt = dt.tz_localize("UTC") if dt.tzinfo is None else dt.tz_convert("UTC")
            age_h = (pd.Timestamp(int(now_ms), unit="ms", tz="UTC") - dt).total_seconds() / 3600.0
            if age_h > float(max_age_hours):
                return False, ""
        except (TypeError, ValueError):
            return False, ""
    si_sum = snapshot.get("short_interest_summary")
    if not isinstance(si_sum, Mapping):
        return False, ""
    high_raw = si_sum.get("high_si_tickers")
    if not isinstance(high_raw, list):
        return False, ""
    flagged = {str(x).strip().upper() for x in high_raw if str(x).strip()}
    if sym in flagged:
        return True, "finzdata_high_si"
    return False, ""


__all__ = [
    "DEFAULT_COT_MARKETS",
    "DEFAULT_FUTURES_ROOTS",
    "DEFAULT_GEX_TICKERS",
    "DEFAULT_INDEX_SYMBOLS",
    "DEFAULT_MACRO_SERIES",
    "DEFAULT_SHORT_INTEREST_TICKERS",
    "FINZDATA_BASE_URL",
    "FINZDATA_FEED_DIR_NAME",
    "FINZDATA_FEED_SCHEMA",
    "FinzDataApiError",
    "YF_TO_FINZDATA_INDEX",
    "build_finzdata_feed_view",
    "fetch_finzdata_daily_bars_for_yf_tickers",
    "is_high_short_interest_symbol",
    "load_finzdata_snapshot",
    "run_finzdata_feed_sync",
]
