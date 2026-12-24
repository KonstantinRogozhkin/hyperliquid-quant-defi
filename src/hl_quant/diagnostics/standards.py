"""Cross-cutting diagnostic standards, canonical strategy normalization, deploy epochs & capital efficiency."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from hl_quant.common.env import build_sha as env_build_sha
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.domain.strategy_registry import strategy_mode_overrides
from hl_quant.common.portfolio_store import portfolio_store

# Legacy private aliases kept for backward-compatible re-exports
# (canonical implementations live in ``hl_quant.common``).
_read_json = read_json_safe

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
    "xsec_alpha": "xsec_alpha_paper",
    "xsec_alpha_paper": "xsec_alpha_paper",
    "xs_funding_shock": "xs_funding_shock_paper",
    "xs_funding_shock_paper": "xs_funding_shock_paper",
    "xs_session_vol": "xs_session_vol_paper",
    "xs_session_vol_paper": "xs_session_vol_paper",
    "xs_clv_pressure": "xs_clv_pressure_paper",
    "xs_clv_pressure_paper": "xs_clv_pressure_paper",
    "xs_funding_vr": "xs_funding_vr_paper",
    "xs_funding_vr_paper": "xs_funding_vr_paper",
    "xs_meta_combiner": "xs_meta_combiner",
    "stat_arb_exit_monitor": "stat_arb_paper",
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
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
    "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
    "crisis_cta": "crisis_cta",
    "autopilot": "autopilot",
    "autopilot_allocator": "autopilot",
    "tier0_lending_reserve": "tier0_lending_reserve",
    "hlp_savings_reserve": "hlp_savings_reserve",
    "hyperevm_yield_stack": "hyperevm_yield_stack",
}

# Strategy modes come from the strategy registry; ``mainnet`` is a raw pseudo-key, not a strategy.
STRATEGY_MODE_MAP: dict[str, str] = {**strategy_mode_overrides(), "mainnet": "mainnet"}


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


canonicalize_strategy_id = canonical_strategy_id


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
    return env_build_sha(default)


_DYNAMIC_RATE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "idle_cash_lending_apr_pct",
        "reserve_benchmark_apr_pct",
        "reserve_tier0_apr_pct",
        "live_tier0_apr_pct",
        "default_tier0_lending_apr_pct",
        "default_hlp_apr_pct",
        "usdt_usdc_fx_rate",
        "live_borrow_apr_pct",
    }
)


def compute_config_hash(cfg: Any) -> str:
    """Compute a deterministic 12-char SHA-256 hash of a strategy/allocator config.

    Excludes ephemeral live market-rate fields (e.g. ``idle_cash_lending_apr_pct``,
    ``reserve_benchmark_apr_pct``) so hourly rate drift does not churn ``config_hash``
    every tick and fragment epoch tracking.
    """
    if cfg is None:
        return "default"
    if is_dataclass(cfg) and not isinstance(cfg, type):
        payload: Any = asdict(cfg)
    elif isinstance(cfg, dict):
        payload = dict(cfg)
    elif hasattr(cfg, "__dict__"):
        payload = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
    else:
        payload = str(cfg)
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k not in _DYNAMIC_RATE_CONFIG_KEYS}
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
    existing = read_json_safe(path) or {}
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


_EPOCH_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")


def resolve_deploy_epoch(
    data_root: Path,
    *,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Resolve current or historical deploy epoch metadata and cutoff timestamp (ms)."""
    epoch_doc = read_json_safe(data_root / "deploy_epoch.json") or {}
    worker_doc = read_json_safe(data_root / "hl_worker_status.json") or {}

    resolved_sha = str(
        epoch_doc.get("build_sha")
        or worker_doc.get("build_sha")
        or build_sha
        or "dev"
    ).strip() or "dev"
    canonical_current_epoch = str(
        epoch_doc.get("epoch_id")
        or resolved_sha
    ).strip() or resolved_sha

    req_epoch = str(epoch_id or "").strip()
    epoch_found = True
    if req_epoch:
        if not _EPOCH_ID_RE.match(req_epoch):
            epoch_found = False
        elif req_epoch in {canonical_current_epoch, resolved_sha}:
            epoch_found = True
        else:
            history = epoch_doc["history"] if isinstance(epoch_doc.get("history"), list) else []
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
                            "epoch_found": True,
                        }
            # Never reflect arbitrary/unmatched epoch_id strings back in response payload
            epoch_found = False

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
        "epoch_id": canonical_current_epoch,
        "started_at_utc": _fmt_utc(cutoff_ms) if cutoff_ms > 0 else (str(built_at or "") or None),
        "cutoff_ms": cutoff_ms,
        "source": source,
        "epoch_found": epoch_found,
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
    ap = ov["autopilot"] if isinstance(ov.get("autopilot"), dict) else read_json_safe(portfolio_store(data_root).state)
    if isinstance(ap, dict):
        rt = dict_or_empty(ap.get("risk_telemetry"))
        t0 = _opt_f(rt.get("tier0_lending_apr_pct"))
        if t0 is not None and t0 > 0.0:
            return round(t0, 2)
    ys = ov["yield_stack"] if isinstance(ov.get("yield_stack"), dict) else read_json_safe(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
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
    # Spot+Perp keeps its smoothed carry under its own keys: the direction-adjusted 12h EWMA
    # that drives its exits, then the raw funding EWMA. Without them a held position would be
    # judged on one live funding print.
    ewma_fallback = next(
        (
            v
            for key in ("ewma_spread_apr_pct", "ewma_12h_apr_pct", "ewma_funding_apr_pct")
            if (v := _opt_f(pos.get(key))) is not None
        ),
        None,
    )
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


def open_trade_id_pair(pos: dict[str, Any], pair: str) -> str:
    """The pair a CEX x DEX or cross-DEX trade carries in its closed ID (``ENA@bitget``), so the ID survives the close."""
    venue = str(pos.get("cex_venue") or pos.get("other_dex") or "").strip()
    return f"{pair}@{venue}" if venue and "@" not in pair else pair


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


__all__ = [
    "open_trade_id_pair",
    "CANONICAL_STRATEGY_MAP",
    "STRATEGY_MODE_MAP",
    "canonical_strategy_id",
    "canonicalize_strategy_id",
    "strategy_mode",
    "current_build_sha",
    "compute_config_hash",
    "stamp_epoch_metadata",
    "ensure_deploy_epoch_file",
    "resolve_deploy_epoch",
    "resolve_window_cutoff_ms",
    "resolve_tier0_benchmark_apr",
    "extract_position_nominal_apr",
    "extract_testnet_net_delta_pct",
    "compute_capital_efficiency",
]
