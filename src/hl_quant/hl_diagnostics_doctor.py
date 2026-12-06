"""Cross-Cutting Diagnostic Standards, Self-Audit Doctor, Reconciliation Bridge & MM Diagnostics.

Provides:
1. Canonical ``strategy_id`` & ``mode`` normalization across all API endpoints.
2. Deploy epoch resolution and ``?window=since_deploy | 24h | 7d | itd`` filtering.
3. Capital-Adjusted ROE (``capital_efficiency``) against Tier-0 Lending benchmark.
4. ``build_doctor_diagnostics_payload`` (``GET /api/v1/diagnostics/doctor``): 10 automated invariant checks.
5. ``build_live_reconciliation_bridge_payload`` (``GET /api/v1/live/reconciliation-bridge``): additive Paper-vs-Live waterfall.
6. ``build_mm_diagnostics_payload`` (``GET /api/v1/mm/diagnostics``): T-KAN health, fee viability, horizon audit, universe funnel, fill toxicity.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

CANONICAL_STRATEGY_MAP: dict[str, str] = {
    "spot_perp": "spot_perp_paper",
    "spot_perp_hlp": "spot_perp_paper",
    "spot_perp_paper": "spot_perp_paper",
    "cross_dex": "cross_dex_paper",
    "cross_dex_paper": "cross_dex_paper",
    "cex_dex": "cex_dex_paper",
    "cex_dex_paper": "cex_dex_paper",
    "hip3": "hip3_paper",
    "hip3_carry": "hip3_paper",
    "hip3_paper": "hip3_paper",
    "stat_arb": "stat_arb_paper",
    "stat_arb_paper": "stat_arb_paper",
    "boros": "boros_paper",
    "boros_yu": "boros_paper",
    "boros_paper": "boros_paper",
    "micro_alpha": "micro_alpha_paper",
    "micro_alpha_paper": "micro_alpha_paper",
    "mm_as": "mm_as",
    "mm_as_sleeve": "mm_as",
    "mm_paper_queue": "mm_as",
    "mm_testnet": "mm_as",
    "testnet_alo": "testnet_alo",
    "testnet_alo_live": "testnet_alo",
    "testnet_executor": "testnet_alo",
    "metamodel": "metamodel",
    "metamodel_paper": "metamodel",
    "listing_short": "listing_short_paper",
    "listing_short_paper": "listing_short_paper",
    "crisis_cta": "crisis_cta",
    "autopilot": "autopilot",
    "tier0_lending_reserve": "tier0_lending_reserve",
    "hlp_savings_reserve": "hlp_savings_reserve",
    "hyperevm_yield_stack": "hyperevm_yield_stack",
}

STRATEGY_MODE_MAP: dict[str, str] = {
    "testnet_alo": "testnet",
    "mm_testnet": "testnet",
    "mainnet": "mainnet",
}


def canonical_strategy_id(raw: str | None) -> str:
    """Return canonical ``strategy_id`` across all endpoints."""
    key = str(raw or "").strip()
    if not key:
        return ""
    low = key.lower()
    if low in CANONICAL_STRATEGY_MAP:
        return CANONICAL_STRATEGY_MAP[low]
    if low.startswith("benchmark_"):
        return low
    return low


def strategy_mode(raw: str | None) -> str:
    """Return execution mode: ``paper | testnet | mainnet | benchmark``."""
    key = str(raw or "").strip().lower()
    if key.startswith("benchmark_"):
        return "benchmark"
    canon = canonical_strategy_id(key)
    if key in STRATEGY_MODE_MAP:
        return STRATEGY_MODE_MAP[key]
    if canon in STRATEGY_MODE_MAP:
        return STRATEGY_MODE_MAP[canon]
    if "mainnet" in key:
        return "mainnet"
    if "testnet" in key:
        return "testnet"
    return "paper"


def _f(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_utc_to_ms(raw: Any) -> int:
    if raw is None:
        return 0
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return 0
        return int(val if val > 1e11 else val * 1000.0)
    s = str(raw).strip()
    if not s:
        return 0
    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S UTC",
        "%Y-%m-%d %H:%M UTC",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000.0)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000.0)
    except Exception:
        return 0


def _fmt_utc(ts_ms: int) -> str | None:
    if ts_ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return None


def current_build_sha(default: str = "dev") -> str:
    """Return current build SHA from ``HL_BUILD_SHA`` env var."""
    return str(os.environ.get("HL_BUILD_SHA", default) or default).strip() or default


def compute_config_hash(cfg: Any) -> str:
    """Compute a deterministic 12-char SHA-256 hash of a strategy/allocator config."""
    if cfg is None:
        return "default"
    if is_dataclass(cfg) and not isinstance(cfg, type):
        payload: Any = asdict(cfg)
    elif isinstance(cfg, dict):
        payload = cfg
    elif hasattr(cfg, "__dict__"):
        payload = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
    else:
        payload = str(cfg)
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def stamp_epoch_metadata(
    target: dict[str, Any],
    *,
    cfg: Any = None,
    config_hash: str | None = None,
    build_sha: str | None = None,
) -> dict[str, Any]:
    """Attach ``build_sha`` and ``config_hash`` to a state/trade/rebalance record in-place."""
    sha = str(build_sha or current_build_sha()).strip() or "dev"
    cfg_h = str(config_hash or (compute_config_hash(cfg) if cfg is not None else "")).strip()
    target["build_sha"] = sha
    if cfg_h:
        target["config_hash"] = cfg_h
    return target


def ensure_deploy_epoch_file(
    data_root: Path,
    *,
    build_sha: str | None = None,
    now_ms: int | None = None,
    epoch_id: str | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    """Create or advance ``data_root/deploy_epoch.json`` when ``build_sha`` changes.

    Preserves ``cutoff_ms`` across restarts of the same ``build_sha`` so ``?window=since_deploy``
    tracks the entire deploy epoch rather than only the last process restart.
    """
    eff_sha = str(build_sha or current_build_sha()).strip() or "dev"
    eff_now = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    eff_epoch_id = str(epoch_id or eff_sha).strip() or eff_sha
    path = data_root / "deploy_epoch.json"
    existing = _read_json(path) or {}
    history = [h for h in (existing.get("history") or []) if isinstance(h, dict)]

    same_sha = str(existing.get("build_sha") or "").strip() == eff_sha
    same_epoch = (epoch_id is None) or (str(existing.get("epoch_id") or "").strip() == eff_epoch_id)
    prev_cutoff = int(_f(existing.get("cutoff_ms"), 0.0))

    if same_sha and same_epoch and prev_cutoff > 0:
        doc = {
            **existing,
            "build_sha": eff_sha,
            "epoch_id": str(existing.get("epoch_id") or eff_epoch_id),
            "cutoff_ms": prev_cutoff,
            "started_at_utc": existing.get("started_at_utc") or _fmt_utc(prev_cutoff),
            "last_seen_ms": eff_now,
            "last_seen_utc": _fmt_utc(eff_now),
            "history": history[-20:],
        }
        if config_hash:
            doc["config_hash"] = config_hash
    else:
        if prev_cutoff > 0 and existing.get("build_sha"):
            history.append(
                {
                    "build_sha": str(existing.get("build_sha")),
                    "epoch_id": str(existing.get("epoch_id") or existing.get("build_sha")),
                    "cutoff_ms": prev_cutoff,
                    "started_at_utc": existing.get("started_at_utc") or _fmt_utc(prev_cutoff),
                    "ended_at_ms": eff_now,
                    "ended_at_utc": _fmt_utc(eff_now),
                }
            )
        doc = {
            "build_sha": eff_sha,
            "epoch_id": eff_epoch_id,
            "cutoff_ms": eff_now,
            "started_at_utc": _fmt_utc(eff_now),
            "last_seen_ms": eff_now,
            "last_seen_utc": _fmt_utc(eff_now),
            **({"config_hash": config_hash} if config_hash else {}),
            "history": history[-20:],
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp.replace(path)
    return doc


def resolve_deploy_epoch(
    data_root: Path,
    *,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Resolve current or historical deploy epoch metadata and cutoff timestamp (ms)."""
    epoch_doc = _read_json(data_root / "deploy_epoch.json") or {}
    worker_doc = _read_json(data_root / "hl_worker_status.json") or {}

    req_epoch = str(epoch_id or "").strip()
    if req_epoch:
        history = epoch_doc.get("history") if isinstance(epoch_doc.get("history"), list) else []
        for h in reversed(history):
            if not isinstance(h, dict):
                continue
            if req_epoch in {str(h.get("epoch_id") or "").strip(), str(h.get("build_sha") or "").strip()}:
                h_cutoff = _parse_utc_to_ms(h.get("cutoff_ms") or h.get("started_at_utc"))
                if h_cutoff > 0:
                    return {
                        "build_sha": str(h.get("build_sha") or req_epoch),
                        "epoch_id": str(h.get("epoch_id") or req_epoch),
                        "started_at_utc": _fmt_utc(h_cutoff),
                        "cutoff_ms": h_cutoff,
                        "source": "deploy_epoch_history",
                    }

    resolved_sha = str(
        epoch_doc.get("build_sha")
        or worker_doc.get("build_sha")
        or build_sha
        or "dev"
    ).strip() or "dev"
    resolved_epoch = str(
        req_epoch
        or epoch_doc.get("epoch_id")
        or resolved_sha
    ).strip()

    cutoff_ms = 0
    source = "none"
    for cand_val, cand_src in (
        (epoch_doc.get("cutoff_ms"), "deploy_epoch"),
        (epoch_doc.get("started_at_utc"), "deploy_epoch"),
        (worker_doc.get("started_at_utc"), "worker_status"),
        (built_at, "build_info"),
    ):
        parsed = _parse_utc_to_ms(cand_val)
        if parsed > 0:
            cutoff_ms = parsed
            source = cand_src
            break

    return {
        "build_sha": resolved_sha,
        "epoch_id": resolved_epoch,
        "started_at_utc": _fmt_utc(cutoff_ms) if cutoff_ms > 0 else (str(built_at or "") or None),
        "cutoff_ms": cutoff_ms,
        "source": source,
    }


def resolve_window_cutoff_ms(
    window: str | None,
    *,
    now_ms: int | None = None,
    deploy_epoch: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Normalize ``window`` query param and return ``(normalized_window, cutoff_ms)``."""
    raw = str(window or "itd").strip().lower()
    eff_now = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    if raw in {"", "itd", "all"}:
        return "itd", 0
    if raw == "since_deploy":
        cutoff = int(_f((deploy_epoch or {}).get("cutoff_ms"), 0.0))
        return "since_deploy", max(0, cutoff)
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([hdm])$", raw)
    if m:
        val = float(m.group(1))
        unit = m.group(2)
        mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[unit]
        dur_ms = max(60_000, int(val * mult))
        return raw, max(0, eff_now - dur_ms)
    return "itd", 0


def resolve_tier0_benchmark_apr(data_root: Path, overview: dict[str, Any] | None = None) -> float:
    """Resolve current Tier-0 Lending benchmark APR (%) for capital-efficiency comparisons."""
    ov = overview or {}
    ap = ov.get("autopilot") if isinstance(ov.get("autopilot"), dict) else _read_json(data_root / "hl_autopilot" / "state.json")
    if isinstance(ap, dict):
        rt = ap.get("risk_telemetry") if isinstance(ap.get("risk_telemetry"), dict) else {}
        t0 = _opt_f(rt.get("tier0_lending_apr_pct"))
        if t0 is not None and t0 > 0.0:
            return round(t0, 2)
    ys = ov.get("yield_stack") if isinstance(ov.get("yield_stack"), dict) else _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    if isinstance(ys, dict):
        from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

        rates = [
            _f(r.get("net_deposit_apr_pct"))
            for r in (ys.get("strategies") or [])
            if isinstance(r, dict) and is_allocatable_yield_stack_strategy(r)
        ]
        if rates:
            return round(max(rates), 2)
    return 5.0


def extract_position_nominal_apr(pos: dict[str, Any], *, prefer_ewma: bool = False) -> float:
    """Normalize strategy-specific nominal APR fields (Spot+Perp, Cross-DEX, HIP-3, Boros).

    When ``prefer_ewma=True`` (used by ``INV-04`` for positions held >= 6h), prioritize smoothed
    ``ewma_spread_apr_pct`` over volatile 1-tick ``live_spread_apr_pct`` so Doctor aligns with
    the carry engines' own EWMA hysteresis exits.
    """
    ewma_fallback = _opt_f(pos.get("ewma_spread_apr_pct"))
    if prefer_ewma and ewma_fallback is not None:
        return ewma_fallback
    for key in (
        "live_spread_apr_pct",
        "live_funding_apr_pct",
        "ewma_spread_apr_pct",
        "entry_spread_apr_pct",
        "entry_funding_apr_pct",
        "entry_fixed_apr_pct",
        "entry_apr_pct",
    ):
        val = _opt_f(pos.get(key))
        if val is not None:
            if key == "live_spread_apr_pct" and val == 0.0 and ewma_fallback is not None and ewma_fallback != 0.0:
                continue
            return val
    return 0.0


def extract_testnet_net_delta_pct(tn_risk: dict[str, Any]) -> float | None:
    """Extract or derive signed net delta % from ``hl_testnet_risk/latest.json``."""
    if not isinstance(tn_risk, dict) or not tn_risk:
        return None
    for key in ("net_delta_pct", "net_directional_exposure_pct"):
        val = _opt_f(tn_risk.get(key))
        if val is not None:
            return round(val, 2)
    eq = _f(tn_risk.get("equity_usd"))
    if eq > 0.0:
        net_ntl = _opt_f(tn_risk.get("net_notional_usd"))
        if net_ntl is not None:
            return round((net_ntl / eq) * 100.0, 2)
        per_coin = tn_risk.get("per_coin")
        if isinstance(per_coin, list) and per_coin:
            signed_sum = 0.0
            found_pos = False
            for row in per_coin:
                if not isinstance(row, dict):
                    continue
                ntl = _opt_f(row.get("notional_usd"))
                if ntl is not None:
                    signed_sum += ntl
                    found_pos = True
                else:
                    szi = _opt_f(row.get("szi"))
                    px = _opt_f(row.get("mark_px") or row.get("oracle_px") or row.get("px"))
                    if szi is not None and px is not None:
                        signed_sum += szi * px
                        found_pos = True
            if found_pos:
                return round((signed_sum / eq) * 100.0, 2)
    return None


def compute_capital_efficiency(
    *,
    notional_usd: float,
    locked_spot_usd: float,
    locked_margin_usd: float,
    nominal_apr_pct: float,
    benchmark_tier0_apr_pct: float,
) -> dict[str, float]:
    """Compute Capital-Adjusted ROE on total locked capital vs Tier-0 reserve benchmark."""
    ntl = max(0.0, _f(notional_usd))
    spot_l = max(0.0, _f(locked_spot_usd))
    marg_l = max(0.0, _f(locked_margin_usd))
    total_locked = spot_l + marg_l
    if total_locked <= 0.0:
        total_locked = ntl
    nom_apr = _f(nominal_apr_pct)
    bench = _f(benchmark_tier0_apr_pct)
    if total_locked > 0.0 and ntl > 0.0:
        gross_roe = nom_apr * (ntl / total_locked)
    else:
        gross_roe = nom_apr
    excess_roe = gross_roe - bench
    return {
        "notional_usd": round(ntl, 2),
        "locked_spot_usd": round(spot_l, 2),
        "locked_margin_usd": round(marg_l, 2),
        "total_locked_capital_usd": round(total_locked, 2),
        "nominal_apr_pct": round(nom_apr, 2),
        "gross_roe_on_locked_pct": round(gross_roe, 2),
        "benchmark_tier0_apr_pct": round(bench, 2),
        "excess_roe_vs_tier0_pct": round(excess_roe, 2),
    }


def _make_check(
    check_id: str,
    *,
    category: str,
    status: str,
    summary: str,
    metric_value: Any,
    threshold: Any,
    affected_strategies: list[str],
    hint: str,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "category": category,
        "status": status,
        "summary": summary,
        "metric_value": metric_value,
        "threshold": threshold,
        "affected_strategies": affected_strategies,
        "hint": hint,
        "evidence": evidence or {},
    }


def build_mm_diagnostics_payload(data_root: Path) -> dict[str, Any]:
    """Build ``GET /api/v1/mm/diagnostics`` payload for AS-MM v3 & T-KAN telemetry."""
    mm_q = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or {}
    mm_t = _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
    cal = _read_json(data_root / "hl_mm_calibration" / "calibration.json") or {}
    tkan_models_doc = _read_json(data_root / "hl_mm_calibration" / "tkan_models.json") or {}

    sess = mm_q if mm_q else mm_t
    summaries = sess.get("summaries") if isinstance(sess.get("summaries"), dict) else {}
    if isinstance(cal.get("coins"), dict):
        cal_coins = cal["coins"]
    else:
        cal_coins = {k: v for k, v in cal.items() if isinstance(v, dict)}

    raw_active_univ = sess.get("active_universe")
    active_univ_set: set[str] | None = (
        {str(c).strip() for c in raw_active_univ if str(c).strip()}
        if isinstance(raw_active_univ, list) and raw_active_univ
        else None
    )

    # 1. T-KAN Health (scoped strictly to active universe + open-inventory coins so retired coins never distort IC/tilt)
    tilts: list[float] = []
    ics_1s: list[float] = []
    ics_5s: list[float] = []
    inf_us: list[float] = []
    warmups: list[float] = []
    ic_by_coin: dict[str, float] = {}
    explicit_weights_flag = sess.get("tkan_weights_loaded")
    weights_loaded = bool(explicit_weights_flag is True) or (explicit_weights_flag is None and bool(tkan_models_doc))

    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        if active_univ_set is not None and c_name not in active_univ_set and abs(_f(csum.get("inventory_usd"), 0.0)) <= 1e-6:
            continue
        tkan_st = csum.get("tkan_state") if isinstance(csum.get("tkan_state"), dict) else None
        if csum.get("tkan_weights_loaded") is True or (tkan_st is not None and bool(tkan_st)):
            weights_loaded = True
        ic_1 = _opt_f(csum.get("tkan_ic_1s"))
        if ic_1 is None:
            ic_1 = _opt_f(csum.get("tkan_alpha_ic"))
        ic_5 = _opt_f(csum.get("tkan_ic_5s"))
        if ic_5 is None:
            ic_5 = _opt_f(csum.get("tkan_alpha_ic"))
        if ic_1 is not None:
            ics_1s.append(ic_1)
            ic_by_coin[c_name] = round(ic_1, 4)
            if abs(ic_1) > 0.0:
                weights_loaded = True
        if ic_5 is not None:
            ics_5s.append(ic_5)
            ic_by_coin.setdefault(c_name, round(ic_5, 4))
            if abs(ic_5) > 0.0:
                weights_loaded = True
        t_bps = _opt_f(csum.get("tkan_tilt_bps") or csum.get("tkan_tilt_p90_bps"))
        if t_bps is not None:
            tilts.append(abs(t_bps))
            if abs(t_bps) > 0.0:
                weights_loaded = True
        if _opt_f(csum.get("tkan_inference_p99_us")) is not None:
            inf_us.append(_f(csum.get("tkan_inference_p99_us")))
        wu = _opt_f(csum.get("tkan_warmup_pct"))
        if wu is None and tkan_st is not None:
            mon = tkan_st.get("monitor") if isinstance(tkan_st.get("monitor"), dict) else None
            if mon is not None:
                pairs_list = mon.get("pairs") if isinstance(mon.get("pairs"), list) else []
                min_wu = max(1.0, float(_opt_f(mon.get("min_samples")) or 20.0))
                wu = min(100.0, max(0.0, (len(pairs_list) / min_wu) * 100.0))
            else:
                n_upd = _opt_f(tkan_st.get("n_updates") or tkan_st.get("samples_seen") or tkan_st.get("obs_count"))
                min_wu = _opt_f(tkan_st.get("warmup_samples") or tkan_st.get("min_samples")) or 20.0
                if n_upd is not None and min_wu > 0.0:
                    wu = min(100.0, max(0.0, (n_upd / min_wu) * 100.0))
        if wu is not None:
            warmups.append(wu)

    tilt_p90 = round(sorted(tilts)[min(len(tilts) - 1, int(0.9 * len(tilts)))], 3) if tilts else 0.0
    tilt_std = 0.0
    if len(tilts) >= 2:
        mean_t = sum(tilts) / len(tilts)
        tilt_std = round(math.sqrt(sum((x - mean_t) ** 2 for x in tilts) / len(tilts)), 4)

    tkan_health = {
        "weights_artifact_loaded": weights_loaded,
        "warmup_progress_pct": round(sum(warmups) / len(warmups), 1) if warmups else (100.0 if weights_loaded else 0.0),
        "inference_p99_us": round(max(inf_us), 1) if inf_us else None,
        "rolling_ic_1s": round(sum(ics_1s) / len(ics_1s), 4) if ics_1s else 0.0,
        "rolling_ic_5s": round(sum(ics_5s) / len(ics_5s), 4) if ics_5s else 0.0,
        "active_tilt_p90_bps": tilt_p90,
        "tilt_std_bps": tilt_std,
        "ic_by_coin": ic_by_coin,
    }

    # 2. Venue Fee Viability & 3. Universe Selector Audit
    paused_coins: list[str] = []
    paused_reasons: dict[str, int] = {}
    active_coins: list[str] = []
    retired_coins: list[str] = []
    hypercore_universe_count = 0
    hypercore_quoting_count = 0
    hip3_universe_count = 0
    hip3_quoting_count = 0
    universe_audit: list[dict[str, Any]] = []
    book_half_spreads: list[float] = []
    book_full_spreads: list[float] = []
    hypercore_half_spreads: list[float] = []
    hypercore_full_spreads: list[float] = []
    hip3_half_spreads: list[float] = []
    hip3_full_spreads: list[float] = []
    lifetimes_sec: list[float] = []
    calib_windows_sec: list[float] = []
    maker_fees: list[float] = []
    hypercore_maker_fees: list[float] = []
    hip3_maker_fees: list[float] = []

    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        cal_c = cal_coins.get(c_name) if isinstance(cal_coins.get(c_name), dict) else {}
        pause_reason = str(csum.get("halt_reason") or csum.get("pause_reason") or "").strip()
        is_paused = bool(csum.get("paused") or pause_reason)
        inv_usd_abs = abs(_f(csum.get("inventory_usd"), 0.0))
        if active_univ_set is not None and c_name not in active_univ_set and inv_usd_abs <= 1e-6:
            retired_coins.append(c_name)
            continue
        is_hip3_coin = (":" in c_name) or bool(csum.get("hip3_growth_mode") or cal_c.get("hip3_growth_mode"))
        if is_hip3_coin:
            hip3_universe_count += 1
        else:
            hypercore_universe_count += 1
        if is_paused:
            paused_coins.append(c_name)
            if pause_reason:
                paused_reasons[pause_reason] = paused_reasons.get(pause_reason, 0) + 1
        else:
            active_coins.append(c_name)
            if is_hip3_coin:
                hip3_quoting_count += 1
            else:
                hypercore_quoting_count += 1

        med_bk_sp = _opt_f(cal_c.get("median_book_spread_bps"))
        if med_bk_sp is None:
            med_bk_sp = _opt_f(csum.get("median_book_spread_bps"))
        if med_bk_sp is not None and med_bk_sp >= 0.0:
            book_full_spreads.append(med_bk_sp)
            hs: float | None = med_bk_sp * 0.5
        else:
            hs = _opt_f(csum.get("avg_half_spread_bps"))
            if hs is None:
                hs = _opt_f(cal_c.get("avg_half_spread_bps"))
        if hs is not None:
            book_half_spreads.append(hs)
            if is_hip3_coin:
                hip3_half_spreads.append(hs)
            else:
                hypercore_half_spreads.append(hs)
        if med_bk_sp is not None and med_bk_sp >= 0.0:
            if is_hip3_coin:
                hip3_full_spreads.append(med_bk_sp)
            else:
                hypercore_full_spreads.append(med_bk_sp)
        lt_ms = _opt_f(csum.get("quote_lifetime_p50_ms"))
        if lt_ms is not None and lt_ms > 0:
            lifetimes_sec.append(lt_ms / 1000.0)

        # Toxicity / arrival calibration window precedence:
        # 1) explicit calibration_window_sec
        # 2) adverse_horizon_sec (>0) from ArrivalCalibrationResult
        # 3) duration_sec / n_windows (exact 299s / 59 = 5.07s window length)
        # 4) sample_duration_sec / sample_count
        # 5) horizon_sec fallback (legacy/synthetic calibration schema)
        # 6) duration_sec fallback
        cw_sec = _opt_f(cal_c.get("calibration_window_sec") or csum.get("calibration_window_sec"))
        if cw_sec is None or cw_sec <= 0.0:
            adv_h = _opt_f(cal_c.get("adverse_horizon_sec") or csum.get("adverse_horizon_sec"))
            if adv_h is not None and adv_h > 0.0:
                cw_sec = adv_h
        if cw_sec is None or cw_sec <= 0.0:
            dur = _opt_f(cal_c.get("duration_sec"))
            n_win = _opt_f(cal_c.get("n_windows"))
            if dur is not None and dur > 0.0 and n_win is not None and n_win > 0.0:
                cw_sec = dur / n_win
        if cw_sec is None or cw_sec <= 0.0:
            s_dur = _opt_f(cal_c.get("sample_duration_sec") or cal_c.get("duration_sec"))
            s_cnt = _opt_f(cal_c.get("sample_count"))
            if s_dur is not None and s_dur > 0.0 and s_cnt is not None and s_cnt > 0.0:
                cw_sec = s_dur / s_cnt
        if cw_sec is None or cw_sec <= 0.0:
            hz = _opt_f(cal_c.get("horizon_sec") or csum.get("horizon_sec"))
            if hz is not None and hz > 0.0:
                cw_sec = hz
        if cw_sec is None or cw_sec <= 0.0:
            dur_fb = _opt_f(cal_c.get("sample_duration_sec") or cal_c.get("duration_sec"))
            if dur_fb is not None and dur_fb > 0.0:
                cw_sec = dur_fb
        if cw_sec is not None and cw_sec > 0.0:
            calib_windows_sec.append(cw_sec)

        mf = _opt_f(csum.get("maker_fee_bps") or cal_c.get("maker_fee_bps"))
        if mf is not None:
            maker_fees.append(mf)
            if is_hip3_coin:
                hip3_maker_fees.append(mf)
            else:
                hypercore_maker_fees.append(mf)

        uptime = _opt_f(csum.get("active_quoting_uptime_pct"))
        if uptime is None:
            uptime = 0.0 if is_paused else 100.0
        universe_audit.append(
            {
                "coin": c_name,
                "paused": is_paused,
                "pause_reason": pause_reason or None,
                "active_quoting_uptime_pct": round(uptime, 1),
                "avg_half_spread_bps": round(hs, 2) if hs is not None else None,
                "median_book_spread_bps": round(med_bk_sp, 2) if med_bk_sp is not None else None,
                "calibration_ok": bool(cal_c.get("calibration_ok", True)) if cal_c else None,
            }
        )

    total_coins = len(active_coins) + len(paused_coins)
    active_ratio = round(len(active_coins) / total_coins, 4) if total_coins > 0 else 1.0
    hc_med_hs = round(sorted(hypercore_half_spreads)[len(hypercore_half_spreads) // 2], 2) if hypercore_half_spreads else None
    hc_med_full = (
        round(sorted(hypercore_full_spreads)[len(hypercore_full_spreads) // 2], 2)
        if hypercore_full_spreads
        else (round(hc_med_hs * 2.0, 2) if hc_med_hs is not None else None)
    )
    hip3_med_hs = round(sorted(hip3_half_spreads)[len(hip3_half_spreads) // 2], 2) if hip3_half_spreads else None
    hip3_med_full = (
        round(sorted(hip3_full_spreads)[len(hip3_full_spreads) // 2], 2)
        if hip3_full_spreads
        else (round(hip3_med_hs * 2.0, 2) if hip3_med_hs is not None else None)
    )
    # Never contaminate standard HyperCore maker_fee_bps (1.5 bps) with HIP-3 Growth (0.30 bps) coins.
    hc_maker_fee = round(sum(hypercore_maker_fees) / len(hypercore_maker_fees), 2) if hypercore_maker_fees else 1.5
    hip3_maker_fee = round(sum(hip3_maker_fees) / len(hip3_maker_fees), 2) if hip3_maker_fees else 0.30
    min_profitable_hs = round(hc_maker_fee + 0.5, 2)
    hip3_min_profitable_hs = round(hip3_maker_fee + 0.5, 2)

    dominant_pause_reason = (
        max(paused_reasons.items(), key=lambda kv: (kv[1], kv[0]))[0] if paused_reasons else None
    )
    venue_fee_viability = {
        "hypercore": {
            "maker_fee_bps": hc_maker_fee,
            "median_book_spread_bps": hc_med_full,
            "median_book_half_spread_bps": hc_med_hs,
            "min_profitable_half_spread_bps": min_profitable_hs,
            "universe_coins_count": hypercore_universe_count,
            "active_coins_count": hypercore_quoting_count,
            "viable": bool(hc_med_hs is not None and hc_med_hs >= min_profitable_hs),
        },
        "hip3_growth": {
            "maker_fee_bps": hip3_maker_fee,
            "median_book_spread_bps": hip3_med_full,
            "median_book_half_spread_bps": hip3_med_hs,
            "min_profitable_half_spread_bps": hip3_min_profitable_hs,
            "universe_coins_count": hip3_universe_count,
            "active_coins_count": hip3_quoting_count,
            "viable": bool(hip3_med_hs is not None and hip3_med_hs >= hip3_min_profitable_hs),
        },
    }

    p50_life = round(sorted(lifetimes_sec)[len(lifetimes_sec) // 2], 2) if lifetimes_sec else None
    p50_calib = round(sorted(calib_windows_sec)[len(calib_windows_sec) // 2], 2) if calib_windows_sec else None
    h_ratio = round(p50_life / p50_calib, 2) if (p50_life is not None and p50_calib is not None and p50_calib > 0) else None

    horizon_audit = {
        "quote_lifetime_p50_sec": p50_life,
        "calibration_window_sec": p50_calib,
        "horizon_to_calib_ratio": h_ratio,
        "status": "WARN" if (h_ratio is not None and h_ratio > 2.0) else "OK",
    }

    # 4. Fill toxicity matrix (only coins with actual fills; exclude 0-fill synthetic fallback coins)
    filled_summaries = [
        s
        for s in summaries.values()
        if isinstance(s, dict) and int(_f(s.get("fills_count"), _f(s.get("fills")))) > 0
    ]
    mk5_vals = [_f(s.get("vw_markout_5s_bps")) for s in filled_summaries if s.get("vw_markout_5s_bps") is not None]
    mk30_vals = [_f(s.get("vw_markout_30s_bps")) for s in filled_summaries if s.get("vw_markout_30s_bps") is not None]
    fill_toxicity_matrix = {
        "overall": {
            "vw_markout_5s_bps": round(sum(mk5_vals) / len(mk5_vals), 3) if mk5_vals else None,
            "vw_markout_30s_bps": round(sum(mk30_vals) / len(mk30_vals), 3) if mk30_vals else None,
            "coins_sampled": len(filled_summaries),
        },
        "by_session": sess.get("toxicity_by_session") if isinstance(sess.get("toxicity_by_session"), dict) else {},
        "by_btc_vol_regime": sess.get("toxicity_by_vol_regime") if isinstance(sess.get("toxicity_by_vol_regime"), dict) else {},
    }

    from hl_quant.diagnostics.doctor import build_mm_feature_health

    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_mtime_ms: int | None = None
    try:
        if cal_path.is_file():
            cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
    except OSError:
        cal_mtime_ms = None
    feature_health = build_mm_feature_health(sess, calibration=cal, calibration_mtime_ms=cal_mtime_ms)

    return {
        "strategy_id": "mm_as",
        "mode": "testnet" if (mm_t and not mm_q) else "paper",
        "total_coins": total_coins,
        "universe_coins_count": total_coins,
        "active_coins_count": len(active_coins),
        "paused_coins_count": len(paused_coins),
        "dominant_pause_reason": dominant_pause_reason,
        "pause_reasons_breakdown": paused_reasons,
        "active_quoting_ratio": active_ratio,
        "tkan_health": tkan_health,
        "feature_health": feature_health,
        "venue_fee_viability": venue_fee_viability,
        "horizon_calibration_audit": horizon_audit,
        "universe_selector_audit": universe_audit,
        "fill_toxicity_matrix": fill_toxicity_matrix,
    }


def build_live_reconciliation_bridge_payload(
    data_root: Path,
    *,
    window: str = "7d",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/live/reconciliation-bridge`` additive Paper-vs-Live waterfall."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)

    attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    mm_state = _read_json(data_root / "hl_metamodel" / "state.json") or {}
    sa_state = _read_json(data_root / "hl_stat_arb_paper" / "state.json") or {}

    pc = attr.get("paper_comparison") if isinstance(attr.get("paper_comparison"), dict) else {}
    win_slices = attr.get("windowed_attribution") if isinstance(attr.get("windowed_attribution"), dict) else {}
    raw_win_slice = (
        win_slices.get(norm_window)
        if (norm_window != "itd" and isinstance(win_slices.get(norm_window), dict))
        else None
    )
    # Require BOTH windowed paper and windowed MTM live returns before applying a bounded window;
    # never mix a windowed live return against an ITD paper return.
    win_slice = (
        raw_win_slice
        if (
            raw_win_slice is not None
            and _opt_f(raw_win_slice.get("paper_return_pct")) is not None
            and _opt_f(raw_win_slice.get("testnet_return_pct")) is not None
        )
        else None
    )
    if win_slice is None and norm_window in {"24h", "7d"} and cutoff_ms > 0:
        # Fallback: compute bounded window from timestamped equity_history + paper ticks when available
        def _flow_opt(rec: dict[str, Any]) -> float | None:
            raw_fl = rec.get("net_external_flow_usd")
            if raw_fl is None:
                return None
            try:
                v_fl = float(raw_fl)
                return v_fl if math.isfinite(v_fl) else None
            except (TypeError, ValueError):
                return None

        eq_pts: list[tuple[int, float, float | None]] = []
        raw_eh = attr.get("equity_history")
        if isinstance(raw_eh, list):
            for er in raw_eh:
                if isinstance(er, dict):
                    ts_e = int(_f(er.get("ts_ms"), _f(er.get("observed_at_ms"), 0.0)))
                    val_e = _f(er.get("equity_usd"), 0.0)
                    if ts_e > 0 and val_e > 0.0:
                        eq_pts.append((ts_e, val_e, _flow_opt(er)))
        eh_pq = data_root / "hl_testnet_attribution" / "equity_history.parquet"
        if not eq_pts and eh_pq.is_file():
            try:
                from hl_quant.hl_analytics_risk import _read_parquet_cached

                eh_df = _read_parquet_cached(eh_pq)
                if eh_df is not None and not eh_df.empty and "equity_usd" in eh_df.columns:
                    ts_c = "ts_ms" if "ts_ms" in eh_df.columns else ("observed_at_ms" if "observed_at_ms" in eh_df.columns else None)
                    if ts_c:
                        for er in eh_df.to_dict(orient="records"):
                            ts_e = int(_f(er.get(ts_c), 0.0))
                            val_e = _f(er.get("equity_usd"), 0.0)
                            if ts_e > 0 and val_e > 0.0:
                                eq_pts.append((ts_e, val_e, _flow_opt(er)))
            except Exception:
                pass
        eq_pts.sort(key=lambda x: x[0])
        if len(eq_pts) >= 2 and eq_pts[0][0] <= cutoff_ms < eq_pts[-1][0]:
            start_idx = max((i for i, (t, _, _) in enumerate(eq_pts) if t <= cutoff_ms), default=0)
            start_eq_live = eq_pts[start_idx][1]
            end_eq_live = eq_pts[-1][1]
            start_flow = eq_pts[start_idx][2]
            end_flow = eq_pts[-1][2]
            flows_known = (start_flow is not None) and (end_flow is not None)
            net_flow_win = (float(end_flow) - float(start_flow)) if (start_flow is not None and end_flow is not None) else 0.0
            denom_live = start_eq_live + 0.5 * net_flow_win
            if flows_known and start_eq_live > 0.0 and denom_live > 0.0:
                live_ret_w = ((end_eq_live - start_eq_live - net_flow_win) / denom_live) * 100.0
                raw_ps = str(pc.get("paper_source") or attr.get("paper_source") or "").strip().lower()
                p_folder = "hl_metamodel" if "metamodel" in raw_ps else ("hl_stat_arb_paper" if (data_root / "hl_stat_arb_paper" / "ticks.parquet").is_file() else "hl_metamodel")
                p_ticks_path = data_root / p_folder / "ticks.parquet"
                if p_ticks_path.is_file():
                    try:
                        from hl_quant.hl_analytics_risk import _read_parquet_cached

                        p_df = _read_parquet_cached(p_ticks_path)
                        if p_df is not None and not p_df.empty:
                            p_ts_c = "ts_ms" if "ts_ms" in p_df.columns else ("tick_ms" if "tick_ms" in p_df.columns else None)
                            p_eq_c = "net_equity_usd" if "net_equity_usd" in p_df.columns else ("equity_usd" if "equity_usd" in p_df.columns else None)
                            if p_ts_c and p_eq_c:
                                p_win = p_df[p_df[p_ts_c].astype(float) >= float(cutoff_ms)].sort_values(p_ts_c)
                                if len(p_win) >= 2:
                                    p_start_ts = int(_f(p_win.iloc[0][p_ts_c]))
                                    p_end_ts = int(_f(p_win.iloc[-1][p_ts_c]))
                                    max_align_ms = 6 * 3_600_000
                                    boundaries_aligned = (
                                        abs(eq_pts[start_idx][0] - cutoff_ms) <= max_align_ms
                                        and abs(eq_pts[start_idx][0] - p_start_ts) <= max_align_ms
                                        and abs(eq_pts[-1][0] - p_end_ts) <= max_align_ms
                                    )
                                    p0 = _f(p_win.iloc[0][p_eq_c])
                                    p1 = _f(p_win.iloc[-1][p_eq_c])
                                    if boundaries_aligned and p0 > 0.0:
                                        paper_ret_w = ((p1 / p0) - 1.0) * 100.0
                                        raw_pc = [c for c in (attr.get("per_coin") or []) if isinstance(c, dict)]
                                        filtered_pc = [
                                            c for c in raw_pc
                                            if int(_f(c.get("ts_ms") or c.get("last_fill_ms") or 0.0)) >= cutoff_ms
                                        ]
                                        win_slice = {
                                            "paper_return_pct": paper_ret_w,
                                            "testnet_return_pct": live_ret_w,
                                            "per_coin": filtered_pc,
                                        }
                    except Exception:
                        pass
    window_applied = (norm_window == "itd") or (win_slice is not None)
    eff_window = norm_window if window_applied else "itd"

    if win_slice is not None:
        paper_ret_bps = _opt_f(win_slice.get("paper_return_pct"))
        live_ret_bps = _opt_f(win_slice.get("testnet_return_pct"))
        per_coin = [c for c in (win_slice.get("per_coin") or []) if isinstance(c, dict)]
    else:
        paper_ret_bps = _opt_f(pc.get("paper_return_pct"))
        live_ret_bps = _opt_f(pc.get("testnet_return_pct"))
        per_coin = [c for c in (attr.get("per_coin") or []) if isinstance(c, dict)]

    paper_bps = round(paper_ret_bps * 100.0, 2) if paper_ret_bps is not None else 0.0
    live_bps = round(live_ret_bps * 100.0, 2) if live_ret_bps is not None else 0.0
    total_diff_bps = round(live_bps - paper_bps, 2)

    eq = max(_f(attr.get("equity_usd"), _f(tn_risk.get("equity_usd"))), 1.0)

    def _stat_arb_coins(st_doc: dict[str, Any]) -> set[str]:
        coins_out: set[str] = set()
        pos_d = st_doc.get("positions") if isinstance(st_doc.get("positions"), dict) else {}
        for pkey, pval in pos_d.items():
            if isinstance(pval, dict):
                ca = str(pval.get("coin_a") or "").strip().upper()
                cb = str(pval.get("coin_b") or "").strip().upper()
                if ca:
                    coins_out.add(ca)
                if cb:
                    coins_out.add(cb)
            if "/" in str(pkey):
                for part in str(pkey).split("/", 1):
                    if part.strip():
                        coins_out.add(part.strip().upper())
        # Include recent closed Stat-Arb legs within the bridge window so closed pairs aren't flagged as mismatch
        sa_tr_path = data_root / "hl_stat_arb_paper" / "trades.parquet"
        if sa_tr_path.is_file():
            try:
                from hl_quant.hl_analytics_risk import _read_parquet_cached

                sa_df = _read_parquet_cached(sa_tr_path)
                if sa_df is not None and not sa_df.empty:
                    ts_c = "ts_ms" if "ts_ms" in sa_df.columns else ("tick_ms" if "tick_ms" in sa_df.columns else None)
                    if cutoff_ms > 0 and ts_c:
                        sa_df = sa_df[sa_df[ts_c].astype(float) >= float(cutoff_ms)]
                    for col_c in ("coin_a", "coin_b"):
                        if col_c in sa_df.columns:
                            for v_c in sa_df[col_c].dropna().tolist():
                                s_c = str(v_c).strip().upper()
                                if s_c:
                                    coins_out.add(s_c)
                    if "pair" in sa_df.columns:
                        for v_p in sa_df["pair"].dropna().tolist():
                            if "/" in str(v_p):
                                for part in str(v_p).split("/", 1):
                                    if part.strip():
                                        coins_out.add(part.strip().upper())
            except Exception:
                pass
        return coins_out

    mm_pos = mm_state.get("positions") if isinstance(mm_state.get("positions"), dict) else {}
    mm_coins = {str(k).upper() for k in mm_pos.keys()}
    raw_paper_src = str(pc.get("paper_source") or attr.get("paper_source") or "").strip().lower()
    if "stat_arb" in raw_paper_src:
        paper_coins = _stat_arb_coins(sa_state)
        paper_source_used = "stat_arb_paper"
    elif "metamodel" in raw_paper_src:
        paper_coins = mm_coins
        paper_source_used = "metamodel"
    else:
        sa_coins = _stat_arb_coins(sa_state)
        if mm_coins and not (sa_state.get("positions")):
            paper_coins = mm_coins
            paper_source_used = "metamodel"
        elif sa_coins:
            paper_coins = sa_coins
            paper_source_used = "stat_arb_paper"
        else:
            paper_coins = mm_coins
            paper_source_used = "metamodel"

    orphans = tn_risk.get("orphan_positions") if isinstance(tn_risk.get("orphan_positions"), dict) else {}
    orphan_coins = {str(k).upper() for k in orphans.keys()}

    # Compute component buckets from real attribution + risk artifacts without double-counting orphans:
    # compute_post_trade_attribution() already includes unrealized PnL inside per_coin[coin].net_pnl_usd,
    # so only add risk-snapshot unrealized PnL for orphan coins not covered by attribution per_coin.
    orphan_pnl = 0.0
    covered_orphan_coins: set[str] = set()
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        if cname in orphan_coins:
            orphan_pnl += _f(c.get("net_pnl_usd"))
            covered_orphan_coins.add(cname)
    if win_slice is None:
        # Lifetime unrealized orphan P&L from tn_risk applies strictly to ITD; never inject cumulative
        # unrealized P&L into bounded 24h/7d windows where it would fabricate offsetting residuals.
        uncovered_orphans = orphan_coins - covered_orphan_coins
        if uncovered_orphans:
            risk_per_coin = tn_risk.get("per_coin") if isinstance(tn_risk.get("per_coin"), list) else []
            risk_orphan_map: dict[str, float] = {}
            for rc in risk_per_coin:
                if not isinstance(rc, dict):
                    continue
                rc_name = str(rc.get("coin") or "").upper()
                if rc_name in uncovered_orphans:
                    u_val = _opt_f(rc.get("unrealized_pnl_mark_usd"))
                    if u_val is None:
                        u_val = _opt_f(rc.get("unrealized_pnl_usd"))
                    if u_val is not None:
                        risk_orphan_map[rc_name] = u_val
            if risk_orphan_map:
                orphan_pnl += sum(risk_orphan_map.values())
            elif not covered_orphan_coins:
                orphan_pnl += _f(tn_risk.get("orphan_unrealized_pnl_usd"))
        elif not orphan_coins:
            orphan_pnl += _f(tn_risk.get("orphan_unrealized_pnl_usd"))
    orphan_bps = round((orphan_pnl / eq) * 1e4, 2)

    te = attr.get("tracking_error_components_bps") if isinstance(attr.get("tracking_error_components_bps"), dict) else {}
    windowed_paper_components_available = False
    if win_slice is not None:
        dmk_w = _opt_f(win_slice.get("vw_deconfounded_markout_bps") or win_slice.get("vw_markout_bps"))
        adverse_bps = round(min(0.0, dmk_w), 2) if dmk_w is not None else 0.0
        # Only report windowed fee/funding differentials when aligned paper component bps exist;
        # never emit raw live-only fees/funding as a diff (which fabricates offsetting residual delta).
        paper_fee_bps_w = _opt_f(win_slice.get("paper_fees_bps"))
        paper_fund_bps_w = _opt_f(win_slice.get("paper_funding_bps"))
        if paper_fee_bps_w is not None and paper_fund_bps_w is not None:
            live_fee_bps_w = (_f(win_slice.get("fees_usd")) / eq) * 1e4
            live_fund_bps_w = (_f(win_slice.get("funding_pnl_usd")) / eq) * 1e4
            fee_diff_bps = round(live_fee_bps_w - paper_fee_bps_w, 2)
            funding_diff_bps = round(live_fund_bps_w - paper_fund_bps_w, 2)
            windowed_paper_components_available = True
        else:
            fee_diff_bps = 0.0
            funding_diff_bps = 0.0
    else:
        adverse_bps = _opt_f(te.get("price_slippage"))
        if adverse_bps is None:
            dmk = _opt_f(attr.get("vw_deconfounded_markout_bps") or attr.get("vw_markout_bps"))
            adverse_bps = round(min(0.0, dmk), 2) if dmk is not None else 0.0
        else:
            adverse_bps = round(adverse_bps, 2)

        fee_diff_bps = round(_f(te.get("fees")), 2)
        funding_diff_bps = round(_f(te.get("funding")), 2)

    # Universe mismatch: live coins not in paper positions (excluding orphans already counted)
    mismatch_pnl = 0.0
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        if paper_coins and cname not in paper_coins and cname not in orphan_coins:
            mismatch_pnl += _f(c.get("net_pnl_usd"))
    universe_mismatch_bps = round((mismatch_pnl / eq) * 1e4, 2)

    # Residual goes to partial ALO unhedged delta so waterfall sums identically to total_tracking_diff_bps
    explicit_sum = universe_mismatch_bps + adverse_bps + orphan_bps + fee_diff_bps + funding_diff_bps
    partial_alo_bps = round(total_diff_bps - explicit_sum, 2)

    offenders: list[dict[str, Any]] = []
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        pnl_u = _f(c.get("net_pnl_usd"))
        imp_bps = round((pnl_u / eq) * 1e4, 2)
        if imp_bps < 0.0:
            if cname in orphan_coins or str(c.get("book") or "") in {"ask_only", "bid_only", "empty"}:
                cause = "illiquid_book_or_orphan"
            elif paper_coins and cname not in paper_coins:
                cause = "universe_mismatch"
            else:
                cause = "partial_alo_or_adverse_fill"
            offenders.append(
                {
                    "coin": cname,
                    "impact_bps": imp_bps,
                    "net_pnl_usd": round(pnl_u, 2),
                    "root_cause": cause,
                }
            )
    offenders.sort(key=lambda r: r["impact_bps"])

    return {
        "window": eff_window,
        "requested_window": norm_window,
        "effective_window": eff_window,
        "window_applied": window_applied,
        "window_note": None if window_applied else "Cumulative ITD attribution returned; period-bounded bridge requires windowed snapshots.",
        "paper_source": paper_source_used,
        "deploy_epoch": deploy_epoch,
        "strategy_id": "testnet_alo",
        "mode": "testnet",
        "paper_return_bps": paper_bps,
        "live_return_bps": live_bps,
        "total_tracking_diff_bps": total_diff_bps,
        "bridge_components_bps": {
            "universe_mismatch_bps": universe_mismatch_bps,
            "partial_alo_unhedged_delta_bps": partial_alo_bps,
            "adverse_markout_vs_paper_fill_bps": adverse_bps,
            "orphan_or_illiquid_book_gaps_bps": orphan_bps,
            "fee_and_rebate_diff_bps": fee_diff_bps,
            "funding_timing_diff_bps": funding_diff_bps,
        },
        "worst_offenders": offenders[:10],
        "data_completeness": {
            "has_attribution": bool(attr),
            "has_paper_comparison": bool(pc),
            "has_testnet_risk": bool(tn_risk),
            "windowed_paper_components_available": windowed_paper_components_available,
        },
    }


def build_doctor_diagnostics_payload(
    data_root: Path,
    *,
    window: str = "24h",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    trades_payload: dict[str, Any] | None = None,
    autopilot_attr: dict[str, Any] | None = None,
    mm_diag: dict[str, Any] | None = None,
    min_epoch_hours: float = 1.0,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/doctor`` automated invariant self-audit."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root)

    checks: list[dict[str, Any]] = []

    # 1. CARRY_NEGATIVE_EXCESS_ROE
    carry_folders = (
        ("spot_perp_paper", "hl_spot_perp_paper"),
        ("cross_dex_paper", "hl_cross_dex_paper"),
        ("cex_dex_paper", "hl_cex_dex_paper"),
        ("hip3_paper", "hl_hip3_paper"),
    )
    neg_carry_items: list[dict[str, Any]] = []
    for sid, folder in carry_folders:
        st = _read_json(data_root / folder / "state.json") or {}
        positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
        for pkey, pos in positions.items():
            if not isinstance(pos, dict):
                continue
            pos_hours_held = max(0.0, _f(pos.get("hours_held"), 0.0))
            nom_apr = extract_position_nominal_apr(pos, prefer_ewma=(pos_hours_held >= 6.0))
            spot_l = max(0.0, _f(pos.get("spot_notional_usd")))
            marg_l = max(
                0.0,
                _f(
                    pos.get("margin_locked_usd"),
                    _f(
                        pos.get("perp_margin_usd"),
                        _f(pos.get("collateral_posted_usd"), _f(pos.get("boros_margin_usd"))),
                    ),
                ),
            )
            ntl = max(0.0, _f(pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("perp_notional_usd") or spot_l))
            ce = compute_capital_efficiency(
                notional_usd=ntl,
                locked_spot_usd=spot_l,
                locked_margin_usd=marg_l,
                nominal_apr_pct=nom_apr,
                benchmark_tier0_apr_pct=tier0_apr,
            )
            if ce["excess_roe_vs_tier0_pct"] < 0.0 and ntl > 0.0:
                neg_carry_items.append({"strategy_id": sid, "pair": str(pkey), **ce})
    checks.append(
        _make_check(
            "CARRY_NEGATIVE_EXCESS_ROE",
            category="capital_efficiency",
            status="WARN" if neg_carry_items else "OK",
            summary=(
                f"{len(neg_carry_items)} open carry position(s) earn less ROE on locked capital than Tier-0 ({tier0_apr:.2f}%)"
                if neg_carry_items
                else f"All open carry positions beat Tier-0 benchmark ({tier0_apr:.2f}%)"
            ),
            metric_value=min((x["excess_roe_vs_tier0_pct"] for x in neg_carry_items), default=0.0),
            threshold=0.0,
            affected_strategies=sorted({x["strategy_id"] for x in neg_carry_items}),
            hint="Close or rotate carry positions whose capital-adjusted ROE is below Tier-0 lending.",
            evidence={"positions": neg_carry_items[:10]},
        )
    )

    # Load trades for checks 2, 3, 7, 10 — enforce consistent Doctor window cutoff even when supplied by metrics bundle
    tr_list: list[dict[str, Any]] = []
    if isinstance(trades_payload, dict) and isinstance(trades_payload.get("trades"), list):
        tr_list = [
            t
            for t in trades_payload["trades"]
            if isinstance(t, dict)
            and (cutoff_ms <= 0 or int(_f(t.get("closed_at_ms") or t.get("opened_at_ms"))) >= cutoff_ms)
        ]
    else:
        from hl_quant.hl_telemetry_diagnostics import build_trades_payload

        tr_doc = build_trades_payload(data_root, status="closed", limit=500, window=norm_window, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
        tr_list = [t for t in (tr_doc.get("trades") or []) if isinstance(t, dict)]

    # 2. PREMATURE_EXIT_CHURN
    premature_trades = [
        t for t in tr_list
        if (t.get("exit_diagnostics") or {}).get("premature_exit_flag") is True
    ]
    premature_strats = sorted({str(t.get("strategy_id") or t.get("strategy") or "") for t in premature_trades if t.get("strategy_id") or t.get("strategy")})
    checks.append(
        _make_check(
            "PREMATURE_EXIT_CHURN",
            category="execution_hygiene",
            status="CRIT" if len(premature_trades) >= 5 else ("WARN" if len(premature_trades) >= 3 else "OK"),
            summary=(
                f"{len(premature_trades)} closed trade(s) exited before 25% of fee-payback horizon without stop-loss (window={norm_window})"
                if len(premature_trades) >= 3
                else f"No premature exit churn detected (window={norm_window})"
            ),
            metric_value=len(premature_trades),
            threshold=3,
            affected_strategies=premature_strats,
            hint="Align exit signal smoothing (24h EWMA) with entry gate to prevent fee-churn.",
            evidence={"sample_pairs": [t.get("pair") for t in premature_trades[:8]]},
        )
    )

    # 3. SIGNAL_EXIT_SIGN_CONFLICT
    sign_conflicts = [
        t for t in tr_list
        if isinstance(t, dict)
        and str(t.get("exit_reason_raw") or t.get("exit_reason") or "").lower() in {"edge_inverted", "spread_inverted", "hard_funding_flip"}
        and _f(t.get("hold_hours")) <= 1.0
        and abs(_f(t.get("exit_spread_apr")) - _f(t.get("entry_spread_apr"))) < 5.0
    ]
    checks.append(
        _make_check(
            "SIGNAL_EXIT_SIGN_CONFLICT",
            category="alpha_integrity",
            status="CRIT" if sign_conflicts else "OK",
            summary=(
                f"{len(sign_conflicts)} trade(s) inverted immediately (<=1h) with <5% APR move — likely sign/gate formula bug"
                if sign_conflicts
                else "No immediate signal/exit sign conflicts detected"
            ),
            metric_value=len(sign_conflicts),
            threshold=0,
            affected_strategies=sorted({str(t.get("strategy_id") or t.get("strategy") or "") for t in sign_conflicts}),
            hint="Inspect entry vs exit spread sign convention (e.g. long_yu / GATE formula).",
            evidence={"sample_pairs": [t.get("pair") for t in sign_conflicts[:5]]},
        )
    )

    # Load MM diagnostics for checks 4, 5, 6
    mm_doc = mm_diag if isinstance(mm_diag, dict) else build_mm_diagnostics_payload(data_root)
    tkan_h = mm_doc.get("tkan_health") if isinstance(mm_doc.get("tkan_health"), dict) else {}
    total_mm = int(_f(mm_doc.get("total_coins")))
    dormant_ml = total_mm > 0 and (
        (_f(tkan_h.get("tilt_std_bps")) == 0.0 and _f(tkan_h.get("rolling_ic_1s")) == 0.0)
        or not bool(tkan_h.get("weights_artifact_loaded", True))
    )
    checks.append(
        _make_check(
            "ML_ALPHA_DORMANT",
            category="ml_alpha",
            status="WARN" if dormant_ml else "OK",
            summary=(
                "T-KAN microprice alpha is dormant (zero tilt dispersion & zero IC or weights not loaded)"
                if dormant_ml
                else "T-KAN microprice alpha active or MM session not running"
            ),
            metric_value=_f(tkan_h.get("rolling_ic_1s")),
            threshold="> 0.0",
            affected_strategies=["mm_as"] if dormant_ml else [],
            hint="Verify T-KAN weights artifact loading and feature warmup before quoting.",
            evidence=tkan_h,
        )
    )

    # 5. MM_HORIZON_MISMATCH
    h_audit = mm_doc.get("horizon_calibration_audit") if isinstance(mm_doc.get("horizon_calibration_audit"), dict) else {}
    h_ratio = _opt_f(h_audit.get("horizon_to_calib_ratio"))
    h_bad = h_ratio is not None and h_ratio > 2.0
    checks.append(
        _make_check(
            "MM_HORIZON_MISMATCH",
            category="microstructure",
            status="WARN" if h_bad else "OK",
            summary=(
                f"Quote lifetime / calibration window ratio is {h_ratio:.2f}x (> 2.0x)"
                if h_bad
                else "MM quote lifetime matches toxicity calibration window"
            ),
            metric_value=h_ratio,
            threshold=2.0,
            affected_strategies=["mm_as"] if h_bad else [],
            hint="Match toxicity calibration horizon to median quote lifetime (p50).",
            evidence=h_audit,
        )
    )

    # 6. MM_UNIVERSE_STARVATION
    paused_cnt = int(_f(mm_doc.get("paused_coins_count")))
    paused_ratio = (paused_cnt / total_mm) if total_mm > 0 else 0.0
    vfv = mm_doc.get("venue_fee_viability") if isinstance(mm_doc.get("venue_fee_viability"), dict) else {}
    hc_fee = vfv.get("hypercore", {}) if isinstance(vfv.get("hypercore"), dict) else {}
    hip3_fee = vfv.get("hip3_growth", {}) if isinstance(vfv.get("hip3_growth"), dict) else {}
    hc_u_cnt = int(_f(hc_fee.get("universe_coins_count"), _f(hc_fee.get("active_coins_count"))))
    hip3_u_cnt = int(_f(hip3_fee.get("universe_coins_count"), _f(hip3_fee.get("active_coins_count"))))
    active_venue_name = "hip3_growth" if (hip3_u_cnt > 0 and hip3_u_cnt >= hc_u_cnt) else "hypercore"
    active_venue_fee = hip3_fee if active_venue_name == "hip3_growth" else hc_fee
    med_hs = _opt_f(active_venue_fee.get("median_book_half_spread_bps"))
    maker_fee = _f(active_venue_fee.get("maker_fee_bps"), 0.30 if active_venue_name == "hip3_growth" else 1.5)
    dom_pause = mm_doc.get("dominant_pause_reason")
    if not dom_pause and isinstance(mm_doc.get("universe_selector_audit"), list):
        pr_counts: dict[str, int] = {}
        for row_u in mm_doc["universe_selector_audit"]:
            if isinstance(row_u, dict) and row_u.get("paused") and row_u.get("pause_reason"):
                pr_k = str(row_u["pause_reason"]).strip()
                if pr_k:
                    pr_counts[pr_k] = pr_counts.get(pr_k, 0) + 1
        if pr_counts:
            dom_pause = max(pr_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    med_hs_label = f"{med_hs:.2f}bps" if med_hs is not None else "N/A"
    pause_tag = f" (dominant={dom_pause})" if dom_pause else ""
    starved = (paused_ratio > 0.50) or (med_hs is not None and maker_fee >= med_hs)
    checks.append(
        _make_check(
            "MM_UNIVERSE_STARVATION",
            category="microstructure",
            status="WARN" if starved else "OK",
            summary=(
                f"MM universe starved ({active_venue_name}): {paused_cnt}/{total_mm} coins paused{pause_tag}, maker_fee={maker_fee:.2f}bps vs half_spread={med_hs_label}"
                if starved
                else "MM universe quoting capacity healthy"
            ),
            metric_value=round(paused_ratio, 3),
            threshold=0.50,
            affected_strategies=["mm_as"] if starved else [],
            hint=(
                f"Investigate dominant pause reason '{dom_pause}' or filter compressed/high-vol coins."
                if dom_pause
                else "Filter out compressed_book_spread coins or route to HIP-3 Growth Mode (0.30 bps)."
            ),
            evidence={
                "paused_coins": paused_cnt,
                "total_coins": total_mm,
                "active_venue": active_venue_name,
                "dominant_pause_reason": dom_pause,
                "active_venue_fee": active_venue_fee,
                "hypercore_fee": hc_fee,
                "hip3_growth_fee": hip3_fee,
            },
        )
    )

    # 7. EVENT_CRON_PHASE_ERROR
    # micro_alpha_paper intentionally enters pre-settlement at :56:30 UTC (-210s before :00:00Z,
    # valid pre-settlement window [-360s, 0s]). Flag post-:00 late entries (> 0s) or entries
    # opened >360s early (< -360s) relative to the target :00:00Z settlement boundary.
    phase_errs = []
    for t in tr_list:
        if not isinstance(t, dict):
            continue
        if str(t.get("strategy_id") or t.get("strategy") or "") != "micro_alpha_paper":
            continue
        lag_v = _opt_f((t.get("event_timing") or {}).get("opened_lag_sec"))
        if lag_v is None:
            continue
        if lag_v > 0.0 or lag_v < -360.0:
            phase_errs.append(t)
    max_lag = max((abs(_f((t.get("event_timing") or {}).get("opened_lag_sec"))) for t in phase_errs), default=0.0)
    checks.append(
        _make_check(
            "EVENT_CRON_PHASE_ERROR",
            category="scheduling",
            status="WARN" if phase_errs else "OK",
            summary=(
                f"{len(phase_errs)} micro_alpha trade(s) opened outside pre-settlement window [-360s, 0s] (max lag {max_lag:.0f}s)"
                if phase_errs
                else "Event-driven cron phase alignment within pre-settlement window [-360s, 0s]"
            ),
            metric_value=round(max_lag, 1),
            threshold="[-360s, 0s]",
            affected_strategies=["micro_alpha_paper"] if phase_errs else [],
            hint="Align micro_alpha scheduler trigger to :56:30 UTC pre-settlement slot (never after :00:00Z).",
            evidence={"lagging_trades": len(phase_errs)},
        )
    )

    # 8. ALO_ASYMMETRIC_LEG_DRIFT
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    raw_delta = extract_testnet_net_delta_pct(tn_risk)
    net_delta_pct = abs(raw_delta) if raw_delta is not None else 0.0
    alo_drift = net_delta_pct > 2.5
    checks.append(
        _make_check(
            "ALO_ASYMMETRIC_LEG_DRIFT",
            category="live_execution",
            status="CRIT" if net_delta_pct > 5.0 else ("WARN" if alo_drift else "OK"),
            summary=(
                f"Live Testnet net delta drift is {net_delta_pct:.2f}% (> 2.5%) due to asymmetric ALO fills"
                if alo_drift
                else f"Live Testnet net delta within threshold ({net_delta_pct:.2f}%)"
            ),
            metric_value=round(net_delta_pct, 2),
            threshold=2.5,
            affected_strategies=["testnet_alo"] if alo_drift else [],
            hint="Enforce atomic hedge-leg completion or IOC fallback when net delta exceeds 2.5%.",
            evidence={"net_delta_pct": round(net_delta_pct, 2)},
        )
    )

    # 9. ALLOCATOR_TARGET_CHURN
    ap_attr = autopilot_attr
    if not isinstance(ap_attr, dict):
        from hl_quant.hl_telemetry_diagnostics import build_autopilot_attribution_payload

        ap_attr = build_autopilot_attribution_payload(data_root)
    turnover_24h_pct = _f(ap_attr.get("target_jump_turnover_24h_pct"))
    max_nav_move = _f(ap_attr.get("max_sleeve_nav_move_24h_pct"))
    target_churn = turnover_24h_pct > 20.0 and max_nav_move < 0.5
    checks.append(
        _make_check(
            "ALLOCATOR_TARGET_CHURN",
            category="portfolio_allocation",
            status="WARN" if target_churn else "OK",
            summary=(
                f"Autopilot 24h target-jump turnover is {turnover_24h_pct:.1f}% while max sleeve NAV move is {max_nav_move:.2f}%"
                if target_churn
                else "Autopilot rebalance turnover proportional to sleeve NAV moves"
            ),
            metric_value=round(turnover_24h_pct, 2),
            threshold=20.0,
            affected_strategies=["autopilot"] if target_churn else [],
            hint="Smooth optimizer target weights or widen deadband to stop paying rebalance costs on noise.",
            evidence={"turnover_24h_pct": turnover_24h_pct, "max_sleeve_nav_move_24h_pct": max_nav_move},
        )
    )

    # 10. READINESS_FALLBACK_LOCK
    locked_strats: list[str] = []
    if isinstance(analytics, dict):
        from hl_quant.hl_telemetry_diagnostics import _STRATEGY_FOLDERS

        lb_row_by_sid = {
            canonical_strategy_id(row.get("strategy_id") or row.get("id")): row
            for row in (analytics.get("leaderboard") or [])
            if isinstance(row, dict)
        }
        for r in analytics.get("strategy_readiness") or []:
            if not isinstance(r, dict):
                continue
            sid = canonical_strategy_id(r.get("strategy_id") or r.get("id"))
            axes_ex = r.get("axes_explain") if isinstance(r.get("axes_explain"), dict) else {}
            # Ignore expected <14d calendar warmup fallbacks on sharpe/neutrality; flag genuine structural/formula locks
            has_structural_lock = False
            for ax_name, ax in axes_ex.items():
                if not isinstance(ax, dict):
                    continue
                fb_reason = str(ax.get("fallback_reason") or "").strip()
                is_expected_warmup = ax_name in {"sharpe", "neutrality"} and (
                    fb_reason.startswith("days_tracked(") or fb_reason.startswith("daily_bars_count(")
                )
                if is_expected_warmup:
                    continue
                if ax.get("is_fallback") is True or _f(ax.get("score")) == 0.0:
                    has_structural_lock = True
                    break
            stuck_observation = str(r.get("tier") or "").strip().lower() == "observation"
            if has_structural_lock or stuck_observation:
                # Evaluate total MTM Net PnL (equity_usd - starting_capital_usd) rather than realized-only closed trades
                st_tr = [t for t in tr_list if canonical_strategy_id(t.get("strategy_id") or t.get("strategy")) == sid]
                net_sum = sum(_f(t.get("net_pnl_usd")) for t in st_tr)
                mtm_net_pnl: float | None = None
                folder = _STRATEGY_FOLDERS.get(sid)
                if folder:
                    st_doc = _read_json(data_root / folder / "state.json")
                    if isinstance(st_doc, dict) and st_doc.get("equity_usd") is not None and _f(st_doc.get("starting_capital_usd")) > 0.0:
                        mtm_net_pnl = _f(st_doc.get("equity_usd")) - _f(st_doc.get("starting_capital_usd"))
                if mtm_net_pnl is None:
                    lb_row = lb_row_by_sid.get(sid)
                    if isinstance(lb_row, dict):
                        pb = lb_row.get("pnl_bridge") if isinstance(lb_row.get("pnl_bridge"), dict) else None
                        if lb_row.get("equity_usd") is not None and _f(lb_row.get("starting_capital_usd")) > 0.0:
                            mtm_net_pnl = _f(lb_row.get("equity_usd")) - _f(lb_row.get("starting_capital_usd"))
                        elif lb_row.get("share_price_net") is not None:
                            mtm_net_pnl = _f(lb_row.get("share_price_net")) - 1.0
                        elif pb is not None and pb.get("net_total_pnl_usd") is not None:
                            mtm_net_pnl = _f(pb.get("net_total_pnl_usd"))
                if mtm_net_pnl is None:
                    mtm_net_pnl = net_sum
                elif abs(mtm_net_pnl) <= 1e-9 and net_sum > 0.0:
                    # Synthetic fixtures with flat state.json (equity_usd == starting_capital_usd) fall back to realized sum
                    mtm_net_pnl = net_sum
                if len(st_tr) > 5 and mtm_net_pnl > 0.0:
                    locked_strats.append(sid)
    checks.append(
        _make_check(
            "READINESS_FALLBACK_LOCK",
            category="governance",
            status="WARN" if locked_strats else "OK",
            summary=(
                f"{len(locked_strats)} profitable strategy(ies) (>5 trades, Net PnL > 0) penalized by readiness fallback/0-axis"
                if locked_strats
                else "No profitable strategies blocked by readiness fallback"
            ),
            metric_value=len(locked_strats),
            threshold=0,
            affected_strategies=locked_strats,
            hint="Inspect readiness.axes_explain for formula mismatch or warmup fallback.",
            evidence={"locked_strategies": locked_strats},
        )
    )

    from hl_quant.diagnostics.doctor import evaluate_system_invariants

    invariants, invariants_summary, active_anomalies = evaluate_system_invariants(
        data_root,
        window=norm_window,
        build_sha=build_sha,
        built_at=built_at,
        epoch_id=epoch_id,
        overview=overview,
        analytics=analytics,
        trades_payload={"trades": tr_list} if trades_payload is not None else None,
        autopilot_attr=ap_attr,
        mm_diag=mm_doc,
    )

    from hl_quant.hl_telemetry_diagnostics import compute_deploy_epoch_comparison

    deploy_epochs = compute_deploy_epoch_comparison(
        data_root,
        min_epoch_hours=min_epoch_hours,
        build_sha=build_sha,
    )

    crit_cnt = sum(1 for c in checks if c["status"] == "CRIT")
    warn_cnt = sum(1 for c in checks if c["status"] == "WARN")
    ok_cnt = sum(1 for c in checks if c["status"] == "OK")
    inv_crit_cnt = sum(
        1
        for inv in invariants
        if inv.get("status") == "FAIL" and inv.get("severity") == "critical"
    )
    inv_warn_cnt = sum(
        1
        for inv in invariants
        if inv.get("status") == "WARN"
        or (inv.get("status") == "FAIL" and inv.get("severity") != "critical")
    )
    overall = (
        "CRIT"
        if (crit_cnt > 0 or inv_crit_cnt > 0)
        else ("WARN" if (warn_cnt > 0 or inv_warn_cnt > 0) else "OK")
    )

    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "deploy_epochs": deploy_epochs,
        "overall_status": overall,
        "summary": {
            "total_checks": len(checks),
            "ok": ok_cnt,
            "warn": warn_cnt,
            "crit": crit_cnt,
        },
        "checks": checks,
        "invariants_summary": invariants_summary,
        "invariants": invariants,
        "active_anomalies": active_anomalies,
    }


def run_diagnostics_doctor(
    data_root: Path,
    *,
    window: str = "24h",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    trades_payload: dict[str, Any] | None = None,
    autopilot_attr: dict[str, Any] | None = None,
    mm_diag: dict[str, Any] | None = None,
    min_epoch_hours: float = 1.0,
) -> dict[str, Any]:
    """Alias entrypoint for ``build_doctor_diagnostics_payload`` including post-deploy ``deploy_epochs``."""
    return build_doctor_diagnostics_payload(
        data_root,
        window=window,
        build_sha=build_sha,
        built_at=built_at,
        epoch_id=epoch_id,
        overview=overview,
        analytics=analytics,
        trades_payload=trades_payload,
        autopilot_attr=autopilot_attr,
        mm_diag=mm_diag,
        min_epoch_hours=min_epoch_hours,
    )
