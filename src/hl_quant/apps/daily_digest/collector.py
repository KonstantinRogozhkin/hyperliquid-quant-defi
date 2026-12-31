"""Read-only collector for the unified 4-system daily Telegram digest.

Covers:
1. Counter-NMR Hedge forward-paper ledger (`hl_nmr_hedge/state.json`);
2. Allora 15m Volatility on-chain counts via public Cosmos REST (`build_allora_status_payload`);
3. CrowdCent `hyperliquid-ranking` submissions/scores (never exposes presigned URLs or API keys);
4. Numerai Classic (`tournament=8`) & Crypto (`tournament=12`) public GraphQL profiles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError, wait as futures_wait
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable

import httpx

from hl_quant import paper_tracker as pt
from hl_quant.apps.allora.config import DEFAULT_VOL_TOPICS, AlloraVolConfig
from hl_quant.apps.allora.onchain import query_onchain_submissions
from hl_quant.apps.crowdcent.client import CrowdCentAPIError, CrowdCentAuthError, CrowdCentClient
from hl_quant.apps.daily_digest.formatter import format_daily_digest_html
from hl_quant.apps.nmr_hedge import NmrHedgeConfig, load_paper_status
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import (
    allora_network,
    allora_rest_url,
    allora_watch_addresses,
    digest_allora_window_hours,
    digest_numerai_classic_models,
    digest_numerai_crypto_models,
)
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.data.finzdata_feed import FINZDATA_FEED_DIR_NAME, build_finzdata_feed_view
from hl_quant.portfolio.finzdata_macro_filter import evaluate_finzdata_macro_scale

_ALLORA_ADDR_RE = re.compile(r"^allo1[a-z0-9]{8,80}$")

NUMERAI_GRAPHQL_URL = "https://api-tournament.numer.ai"
_NUMERAI_PROFILE_QUERY = """
query($modelName: String!, $tournament: Int!) {
  v3UserProfile(modelName: $modelName, tournament: $tournament) {
    username
    isActive
    roundModelPerformances {
      roundNumber
      corr
      corr20V2
      mmc
      neutralBmc
      tc
      roundResolved
      selectedStakeValue
      payout
    }
  }
}
"""


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def collect_nmr_hedge_section(data_root: Path) -> dict[str, Any]:
    """Read the isolated Counter-NMR forward-paper ledger state (zero network calls)."""
    try:
        st = load_paper_status(NmrHedgeConfig(cache_dir=data_root / "hl_nmr_hedge"))
    except (ValueError, OSError) as exc:
        note_degraded(__name__, "digest_nmr_hedge", exc)
        return {"status": "degraded", "error": str(exc)[:160]}
    if not st.get("initialized"):
        return {
            "status": "uninitialized",
            "days_tracked": 0.0,
            "forward_gate_days": int(st.get("forward_gate_days") or 30),
            "gate_ready": False,
        }
    dec_raw = st.get("last_decision")
    dec: dict[str, Any] = dec_raw if isinstance(dec_raw, dict) else {}
    bb_raw = st.get("bybit")
    bb: dict[str, Any] = bb_raw if isinstance(bb_raw, dict) else {}
    hl_raw = st.get("hyperliquid")
    hl: dict[str, Any] = hl_raw if isinstance(hl_raw, dict) else {}
    bear_notionals = dec.get("bear_targets_notional_usd")
    bear_notional_usd = (
        sum(float(v or 0.0) for v in bear_notionals.values())
        if isinstance(bear_notionals, dict)
        else 0.0
    )
    proxy_qty_raw = dec.get("nmr_proxy_targets_short_qty")
    proxy_qty = proxy_qty_raw if isinstance(proxy_qty_raw, dict) else {}
    return {
        "status": "ok",
        "days_tracked": round(float(st.get("days_tracked") or 0.0), 2),
        "forward_gate_days": int(st.get("forward_gate_days") or 30),
        "gate_ready": bool(st.get("gate_ready", False)),
        "last_bar_utc": str(st.get("last_bar_utc") or ""),
        "nmr_eq_usd": round(float(st.get("nmr_eq_usd") or 0.0), 2),
        "bybit_eq_usd": round(float(bb.get("equity_usd") or 0.0), 2),
        "hl_eq_usd": round(float(hl.get("equity_usd") or 0.0), 2),
        "nmr_hedge_mode": str(dec.get("nmr_hedge_mode") or "unknown"),
        "nmr_proxy_active": bool(dec.get("nmr_proxy_active", False)),
        "nmr_target_short_qty": round(float(dec.get("nmr_target_short_qty") or 0.0), 2),
        "nmr_proxy_targets_short_qty": {str(k): float(v or 0.0) for k, v in proxy_qty.items()},
        "nmr_funding_24h_apr_pct": round(float(dec.get("nmr_funding_24h_apr_pct") or 0.0), 2),
        "nmr_liq_price_usd": _opt_float(dec.get("nmr_liq_price_usd")),
        "nmr_squeeze_mult_to_liq": _opt_float(dec.get("nmr_squeeze_mult_to_liq")),
        "bear_regime": str(dec.get("bear_regime") or "OFF"),
        "bear_breadth_count": int(dec.get("bear_breadth_count") or 0),
        "bear_notional_usd": round(bear_notional_usd, 2),
        "liquidated_bars_total": int(bb.get("liquidated_bars") or 0) + int(hl.get("liquidated_bars") or 0),
    }


def _parse_allora_watch(raw: str) -> tuple[dict[str, str], str | None]:
    text = raw.strip()
    if not text:
        return {}, None
    per_topic: dict[str, str] = {}
    default_addr: str | None = None
    by_key: dict[str, str] = {}
    for spec in DEFAULT_VOL_TOPICS:
        by_key[spec.name] = spec.name
        by_key[spec.asset] = spec.name
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            note_degraded(__name__, "digest_allora_watch_json", exc)
            return {}, None
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                addr = str(v).strip().lower() if isinstance(v, str) else ""
                if not _ALLORA_ADDR_RE.fullmatch(addr):
                    continue
                key = str(k).strip().upper()
                if key in {"DEFAULT", "*"}:
                    default_addr = addr
                elif key in by_key:
                    per_topic[by_key[key]] = addr
                elif default_addr is None:
                    default_addr = addr
        return per_topic, default_addr
    for token in text.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" in item:
            k_raw, v_raw = item.split("=", 1)
            addr = v_raw.strip().lower()
            if not _ALLORA_ADDR_RE.fullmatch(addr):
                continue
            key = k_raw.strip().upper()
            if key in {"DEFAULT", "*"}:
                default_addr = addr
            elif key in by_key:
                per_topic[by_key[key]] = addr
            elif default_addr is None:
                default_addr = addr
        else:
            addr = item.lower()
            if _ALLORA_ADDR_RE.fullmatch(addr) and default_addr is None:
                default_addr = addr
    return per_topic, default_addr


def collect_allora_section(
    data_root: Path,
    *,
    window_hours: float = 24.0,
    budget_s: float = 30.0,
) -> dict[str, Any]:
    """Query public Allora Cosmos REST directly via ``apps.allora.onchain`` (zero ``api`` import)."""
    eff_hours = max(1.0, min(float(window_hours), 72.0))
    net = allora_network()
    if net not in ("testnet", "mainnet"):
        net = "testnet"
    per_topic, default_addr = _parse_allora_watch(allora_watch_addresses())
    state_raw = read_json_safe(data_root / "hl_allora" / "state.json")
    state = state_raw if isinstance(state_raw, dict) else {}
    raw_addrs = state.get("worker_addresses")
    if isinstance(raw_addrs, dict):
        for k, v in raw_addrs.items():
            if str(k) not in per_topic and isinstance(v, str):
                cand = v.strip().lower()
                if _ALLORA_ADDR_RE.fullmatch(cand):
                    per_topic[str(k)] = cand
    if default_addr is None and isinstance(state.get("worker_address"), str):
        cand = str(state["worker_address"]).strip().lower()
        if _ALLORA_ADDR_RE.fullmatch(cand):
            default_addr = cand

    if not per_topic and not default_addr:
        return {
            "status": "unconfigured",
            "network": net,
            "window_hours": eff_hours,
            "topics_watched": 0,
            "topics_active": 0,
            "confirmed_unique_nonces": 0,
            "failed_txs": 0,
            "confirmed_per_hour": 0.0,
            "truncated": False,
            "topics": [],
        }

    cfg = AlloraVolConfig(network=net, cache_dir=data_root / "hl_allora", rest_url=allora_rest_url().strip() or None)
    max_pages = max(3, min(10, math.ceil(eff_hours / 8.0) + 1))
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        query_onchain_submissions,
        cfg,
        DEFAULT_VOL_TOPICS,
        hours=eff_hours,
        worker_addresses=per_topic,
        default_address=default_addr,
        max_pages=max_pages,
        timeout_s=5.0,
        retries=0,
    )
    try:
        res = future.result(timeout=max(1.0, float(budget_s)))
    except FutureTimeoutError as exc:
        future.cancel()
        note_degraded(__name__, "digest_allora_budget_exceeded", exc)
        return {
            "status": "degraded",
            "network": net,
            "window_hours": eff_hours,
            "truncated": False,
            "error": "collection_budget_exceeded",
            "topics": [],
        }
    except Exception as exc:  # noqa: BLE001
        note_degraded(__name__, "digest_allora", exc)
        return {
            "status": "degraded",
            "network": net,
            "window_hours": eff_hours,
            "truncated": False,
            "error": str(exc)[:160],
            "topics": [],
        }
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    topics_out: list[dict[str, Any]] = []
    total_nonces = 0
    total_failed = 0
    topics_watched = 0
    topics_active = 0
    topics_err = 0
    for row in res.get("topics") or []:
        if not isinstance(row, dict):
            continue
        cnt = int(row.get("confirmed_unique_nonces") or 0)
        failed = int(row.get("failed_txs") or 0)
        qerr = str(row.get("query_error"))[:120] if row.get("query_error") else None
        if row.get("worker_address"):
            topics_watched += 1
        if cnt > 0:
            topics_active += 1
        if qerr is not None:
            topics_err += 1
        total_nonces += cnt
        total_failed += failed
        topics_out.append(
            {
                "asset": str(row.get("asset") or ""),
                "confirmed_unique_nonces": cnt,
                "failed_txs": failed,
                "truncated": bool(row.get("truncated", False)),
                "error": qerr,
            }
        )
    any_truncated = any(bool(t.get("truncated")) for t in topics_out)
    if topics_err > 0:
        status = "degraded"
    elif any_truncated:
        status = "partial"
    else:
        status = "ok"
    return {
        "status": status,
        "network": net,
        "window_hours": eff_hours,
        "topics_watched": topics_watched,
        "topics_active": topics_active,
        "confirmed_unique_nonces": total_nonces,
        "failed_txs": total_failed,
        "confirmed_per_hour": round(total_nonces / eff_hours, 2),
        "truncated": any_truncated,
        "topics": topics_out,
    }


def _extract_crowdcent_local(data_root: Path) -> dict[str, Any]:
    cc_dir = data_root / "hl_crowdcent"
    if not cc_dir.is_dir():
        return {"status": "unconfigured"}
    latest_release = ""
    for meta_path in sorted(cc_dir.glob("slot*_meta.json")):
        doc = read_json_safe(meta_path)
        if not isinstance(doc, dict):
            continue
        rel = str(
            doc.get("release_date")
            or doc.get("inference_data_release_date")
            or doc.get("inference_date")
            or ""
        )[:10]
        if rel > latest_release:
            latest_release = rel
    if not latest_release:
        return {"status": "unconfigured"}
    return {
        "status": "local_only",
        "latest_release_date": latest_release,
    }


def collect_crowdcent_section(
    data_root: Path,
    *,
    client: CrowdCentClient | None = None,
) -> dict[str, Any]:
    """Summarize CrowdCent submissions without exposing credentials or presigned URLs."""
    owns = client is None
    cc: CrowdCentClient | None = client
    try:
        if cc is None:
            cc = CrowdCentClient(timeout=15.0, max_retries=0)
        subs = cc.list_submissions()
    except CrowdCentAuthError:
        return _extract_crowdcent_local(data_root)
    except (CrowdCentAPIError, httpx.HTTPError, ValueError) as exc:
        note_degraded(__name__, "digest_crowdcent", exc)
        return {"status": "degraded", "error": str(exc)[:160]}
    finally:
        if owns and cc is not None:
            cc.close()

    pending_count = 0
    scored_count = 0
    completed_count = 0
    username = ""
    latest_release_date = ""
    latest_submitted_at = ""
    scored_rows: list[dict[str, Any]] = []

    for row in subs:
        if not isinstance(row, dict):
            continue
        st = str(row.get("status") or "").lower()
        if st in ("pending", "queued"):
            pending_count += 1
        elif st:
            completed_count += 1
        if not username and isinstance(row.get("username"), str):
            username = str(row["username"])
        rel = str(row.get("inference_data_release_date") or "")[:10]
        sub_at = str(row.get("submitted_at") or "")
        if rel > latest_release_date:
            latest_release_date = rel
        if sub_at > latest_submitted_at:
            latest_submitted_at = sub_at

        scores_raw = row.get("score_details")
        scores: dict[str, Any] = scores_raw if isinstance(scores_raw, dict) else {}
        pcts_raw = row.get("percentile_details")
        pcts: dict[str, Any] = pcts_raw if isinstance(pcts_raw, dict) else {}
        if scores or pcts:
            scored_count += 1
            scored_rows.append(
                {
                    "slot": _opt_int(row.get("slot")),
                    "release_date": rel,
                    "is_experimental": bool(row.get("is_experimental", False)),
                    "composite_percentile": _opt_float(pcts.get("composite_percentile")),
                    "unique_composite_percentile": _opt_float(pcts.get("unique_composite_percentile")),
                    "spearman_10d": _opt_float(scores.get("spearman_10d")),
                    "unique_spearman_10d": _opt_float(scores.get("unique_spearman_10d")),
                    "submitted_at": sub_at,
                }
            )

    best_scored: dict[str, Any] | None = None
    if scored_rows:
        latest_rel = max(str(r.get("release_date") or "") for r in scored_rows)
        latest_rows = [r for r in scored_rows if str(r.get("release_date") or "") == latest_rel]
        best_row = max(
            latest_rows,
            key=lambda r: (
                r["composite_percentile"] if r.get("composite_percentile") is not None else float("-inf"),
                r["unique_composite_percentile"] if r.get("unique_composite_percentile") is not None else float("-inf"),
                r["spearman_10d"] if r.get("spearman_10d") is not None else float("-inf"),
                str(r.get("submitted_at") or ""),
            ),
        )
        best_scored = {k: v for k, v in best_row.items() if k != "submitted_at"}

    return {
        "status": "ok",
        "username": username,
        "total_submissions": len(subs),
        "pending_count": pending_count,
        "completed_count": completed_count,
        "scored_count": scored_count,
        "latest_release_date": latest_release_date,
        "latest_submitted_at": latest_submitted_at[:19],
        "best_scored": best_scored,
    }


def _fetch_numerai_model_summary(
    http: httpx.Client,
    model_name: str,
    tournament: int,
) -> dict[str, Any]:
    resp = http.post(
        NUMERAI_GRAPHQL_URL,
        json={"query": _NUMERAI_PROFILE_QUERY, "variables": {"modelName": model_name, "tournament": tournament}},
        headers={"Content-Type": "application/json"},
    )
    resp.raise_for_status()
    body = resp.json()
    if not isinstance(body, dict):
        raise ValueError("Numerai GraphQL returned non-object payload")
    if body.get("errors"):
        raise ValueError(str(body["errors"][0].get("message") or "GraphQL error"))
    profile = ((body.get("data") or {}).get("v3UserProfile")) or {}
    if not isinstance(profile, dict):
        return {
            "name": model_name,
            "tournament": tournament,
            "status": "not_found",
            "active": False,
            "staked_nmr": 0.0,
        }
    perfs = [p for p in (profile.get("roundModelPerformances") or []) if isinstance(p, dict)]
    latest_round = _opt_int(perfs[0].get("roundNumber")) if perfs else None
    staked_nmr = 0.0
    for p in perfs:
        sv = _opt_float(p.get("selectedStakeValue"))
        if sv is not None:
            staked_nmr = sv
            break
    scored_row: dict[str, Any] | None = None
    for p in perfs:
        if any(_opt_float(p.get(k)) is not None for k in ("corr20V2", "corr", "mmc", "neutralBmc")):
            scored_row = p
            break
    resolved_recent = sum(1 for p in perfs[:10] if bool(p.get("roundResolved")))
    return {
        "name": model_name,
        "tournament": tournament,
        "status": "ok",
        "active": bool(profile.get("isActive", False)),
        "latest_round": latest_round,
        "staked_nmr": round(staked_nmr, 4),
        "latest_scored_round": _opt_int(scored_row.get("roundNumber")) if scored_row is not None else None,
        "corr": (
            _opt_float(scored_row.get("corr20V2") if scored_row.get("corr20V2") is not None else scored_row.get("corr"))
            if scored_row is not None
            else None
        ),
        "mmc": _opt_float(scored_row.get("mmc")) if scored_row is not None else None,
        "bmc": _opt_float(scored_row.get("neutralBmc")) if scored_row is not None else None,
        "resolved_recent": resolved_recent,
    }


def _numerai_error_row(name: str, tournament: int, status: str, error: str) -> dict[str, Any]:
    return {
        "name": name,
        "tournament": tournament,
        "status": status,
        "active": False,
        "staked_nmr": 0.0,
        "error": error[:120],
    }


def _fetch_numerai_single(name: str, tournament: int) -> dict[str, Any]:
    http = make_client(timeout=8.0, retries=0, user_agent="hl-quant-daily-digest/1.0")
    try:
        return _fetch_numerai_model_summary(http, name, tournament)
    finally:
        http.close()


def collect_numerai_section(
    classic_models: tuple[str, ...],
    crypto_models: tuple[str, ...],
    *,
    http_client: httpx.Client | None = None,
    budget_s: float = 30.0,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Fetch public unauthenticated Numerai Classic & Crypto model statuses within a deadline."""
    if not classic_models and not crypto_models:
        return {"status": "unconfigured", "classic": [], "crypto": [], "total_staked_nmr": 0.0}

    jobs: list[tuple[int, str]] = [(8, name) for name in classic_models] + [(12, name) for name in crypto_models]
    deadline = time.monotonic() + max(0.01, float(budget_s))
    results: list[dict[str, Any]] = []
    errors = 0

    if http_client is not None:
        for tournament, name in jobs:
            if time.monotonic() >= deadline:
                errors += 1
                results.append(_numerai_error_row(name, tournament, "timeout", "collection_budget_exceeded"))
                continue
            try:
                results.append(_fetch_numerai_model_summary(http_client, name, tournament))
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                errors += 1
                note_degraded(__name__, f"digest_numerai:{name}", exc)
                results.append(_numerai_error_row(name, tournament, "error", str(exc)))
    else:
        worker_count = max(1, min(max_workers, len(jobs)))
        executor = ThreadPoolExecutor(max_workers=worker_count)
        fut_to_idx = {
            executor.submit(_fetch_numerai_single, name, tournament): idx
            for idx, (tournament, name) in enumerate(jobs)
        }
        try:
            remaining = max(0.1, deadline - time.monotonic())
            done, not_done = futures_wait(fut_to_idx.keys(), timeout=remaining)
            ordered: list[dict[str, Any] | None] = [None] * len(jobs)
            for fut in done:
                idx = fut_to_idx[fut]
                tournament, name = jobs[idx]
                try:
                    ordered[idx] = fut.result()
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    errors += 1
                    note_degraded(__name__, f"digest_numerai:{name}", exc)
                    ordered[idx] = _numerai_error_row(name, tournament, "error", str(exc))
            for fut in not_done:
                idx = fut_to_idx[fut]
                tournament, name = jobs[idx]
                fut.cancel()
                errors += 1
                ordered[idx] = _numerai_error_row(name, tournament, "timeout", "collection_budget_exceeded")
            results = [r for r in ordered if r is not None]
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    classic_rows = [r for r in results if int(r.get("tournament") or 0) == 8]
    crypto_rows = [r for r in results if int(r.get("tournament") or 0) == 12]
    total_staked = sum(float(r.get("staked_nmr") or 0.0) for r in results)
    total_count = len(results)
    if total_count > 0 and errors == total_count:
        status = "degraded"
    elif errors > 0:
        status = "partial"
    else:
        status = "ok"
    return {
        "status": status,
        "classic": classic_rows,
        "crypto": crypto_rows,
        "total_staked_nmr": round(total_staked, 4),
    }


def _count_json_list_entries(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return sum(1 for r in doc if isinstance(r, dict)) if isinstance(doc, list) else 0
    except (OSError, ValueError) as exc:
        note_degraded(__name__, f"digest_finzdata_list_{path.name}", exc)
        return 0


def collect_finzdata_section(data_root: Path) -> dict[str, Any]:
    """Read FinzData macro/GEX/SI snapshot and Verified/Hub counts (zero network calls)."""
    view = build_finzdata_feed_view(data_root)
    feed_dir = data_root / FINZDATA_FEED_DIR_NAME
    pub_count = _count_json_list_entries(feed_dir / "published_strategies.json")
    ver_count = _count_json_list_entries(feed_dir / "verified_records.json")
    if view.get("status") == "unavailable" and pub_count == 0 and ver_count == 0:
        return {"status": "unavailable"}
    macro_raw = view.get("macro_model")
    macro: dict[str, Any] = macro_raw if isinstance(macro_raw, dict) else {}
    gex_raw = view.get("gex_summary")
    gex: dict[str, Any] = gex_raw if isinstance(gex_raw, dict) else {}
    idx_raw = view.get("index_latest")
    idx: dict[str, Any] = idx_raw if isinstance(idx_raw, dict) else {}
    si_raw = view.get("short_interest_summary")
    si: dict[str, Any] = si_raw if isinstance(si_raw, dict) else {}
    filt = evaluate_finzdata_macro_scale(macro_snapshot=macro or None)
    high_si_raw = si.get("high_si_tickers")
    high_si = [str(t) for t in high_si_raw[:10]] if isinstance(high_si_raw, list) else []
    return {
        "status": str(view.get("status") or "unavailable"),
        "as_of_date": view.get("as_of_date"),
        "age_hours": view.get("age_hours"),
        "macro_quadrant": macro.get("macro_quadrant"),
        "market_stress_prob": _opt_float(macro.get("market_stress_prob")),
        "risk_off_count": _opt_int(macro.get("risk_off_count")),
        "macro_filter_triggered": bool(filt.get("triggered", False)),
        "macro_filter_scale": _opt_float(filt.get("scale")),
        "spx_net_gex_bn": _opt_float(gex.get("spx_net_gex_bn")),
        "skew": _opt_float(idx.get("SKEW")),
        "high_si_tickers": high_si,
        "published_count": pub_count,
        "verified_count": ver_count,
    }


def run_daily_digest(
    *,
    data_root: Path,
    window_hours: float | None = None,
    classic_models: tuple[str, ...] | None = None,
    crypto_models: tuple[str, ...] | None = None,
    notify: bool = False,
    alert_sender: Callable[[str], None] | None = None,
    crowdcent_client: CrowdCentClient | None = None,
    numerai_http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Build, persist, and optionally send the unified 4-system daily Telegram digest."""
    eff_hours = float(window_hours) if window_hours is not None else digest_allora_window_hours(24.0)
    eff_classic = digest_numerai_classic_models() if classic_models is None else classic_models
    eff_crypto = digest_numerai_crypto_models() if crypto_models is None else crypto_models
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_snapshot: dict[str, Any] = {
        "generated_at_utc": generated_at,
        "nmr_hedge": collect_nmr_hedge_section(data_root),
        "allora": collect_allora_section(data_root, window_hours=eff_hours),
        "crowdcent": collect_crowdcent_section(data_root, client=crowdcent_client),
        "numerai": collect_numerai_section(
            eff_classic,
            eff_crypto,
            http_client=numerai_http_client,
        ),
    }
    fz_sec = collect_finzdata_section(data_root)
    if fz_sec.get("status") != "unavailable":
        raw_snapshot["finzdata"] = fz_sec
    snapshot = raw_snapshot
    write_json_atomic(data_root / "hl_daily_digest" / "state.json", snapshot)
    rich_html = format_daily_digest_html(snapshot)

    sent = False
    if notify:
        try:
            if alert_sender is not None:
                alert_sender(rich_html)
                sent = True
            else:
                token, chat_id, thread_id = pt.load_telegram_credentials((Path.cwd() / ".env",))
                if token and chat_id:
                    pt.send_telegram_rich_message(
                        rich_html,
                        bot_token=token,
                        chat_id=chat_id,
                        thread_id=thread_id,
                        humanize=False,
                    )
                    sent = True
        except Exception as exc:  # noqa: BLE001
            note_degraded(__name__, "daily_digest_telegram", exc)

    return {"sent": sent, "snapshot": snapshot, "html": rich_html}
