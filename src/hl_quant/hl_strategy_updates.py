"""Strategy Detail Cards, Updates Feed, and RFC-4180 CSV Export (Neutral Trade style)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
from typing import Any

from hl_quant import hl_analytics_risk as ar
from hl_quant.common.io import dict_or_empty
from hl_quant.domain.strategy_registry import (
    PAPER_SLEEVE_ENGINES,
    STRATEGY_REGISTRY,
    strategy_mandates,
    updates_route_aliases,
)
from hl_quant.common.portfolio_store import portfolio_store

# Mandate cards and legacy route aliases are derived from the strategy registry SSOT
# (``hl_quant.domain.strategy_registry``); names, contents and key order are unchanged.
STRATEGY_MANDATES: dict[str, dict[str, Any]] = strategy_mandates()

STRATEGY_ID_ALIASES: dict[str, str] = updates_route_aliases()

UPDATES_CANONICAL_STRATEGY_ALIASES: dict[str, str] = {
    "spot_perp": "spot_perp_paper",
    "spot_perp_hlp": "spot_perp_paper",
    "cross_dex": "cross_dex_paper",
    "cex_dex": "cex_dex_paper",
    "stat_arb": "stat_arb_paper",
    "hip3": "hip3_paper",
    "boros": "boros_paper",
    "micro_alpha": "micro_alpha_paper",
    "xsec_alpha": "xsec_alpha_paper",
    "xs_funding_shock": "xs_funding_shock_paper",
    "xs_session_vol": "xs_session_vol_paper",
    "xs_clv_pressure": "xs_clv_pressure_paper",
    "xs_funding_vr": "xs_funding_vr_paper",
    "listing_short": "listing_short_paper",
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
    "metamodel_paper": "metamodel",
    "mm_as_sleeve": "mm_paper_queue",
    "mm_as": "mm_paper_queue",
    "testnet_alo": "testnet_alo_live",
    "testnet_executor": "testnet_alo_live",
    "autopilot_allocator": "autopilot",
}


def canonicalize_updates_strategy_id(strategy_id: str) -> str:
    """Normalize legacy short strategy aliases to canonical ``/api/v1/updates`` IDs."""
    key = str(strategy_id or "").strip().lower()
    return UPDATES_CANONICAL_STRATEGY_ALIASES.get(key, str(strategy_id or "").strip())


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _fmt_utc(ts_ms: int) -> str:
    if ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def build_strategy_updates_feed(
    data_root: Path,
    *,
    strategy_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Aggregate chronological bilingual updates from circuit breaker, rebalances, and trades."""
    events: list[dict[str, Any]] = []

    selected = canonicalize_updates_strategy_id(strategy_id) if strategy_id else None
    include_fund = selected in (None, "autopilot")
    cb = _read_json(data_root / "circuit_breaker.json") if include_fund else None
    if isinstance(cb, dict) and cb.get("evaluated_at_ms"):
        tripped = bool(cb.get("tripped"))
        reasons = ", ".join(str(r.get("code") or "") for r in (cb.get("reasons") or []) if isinstance(r, dict))
        events.append(
            {
                "ts_ms": int(_f(cb.get("evaluated_at_ms"))),
                "observed_at_utc": str(cb.get("evaluated_at_utc") or _fmt_utc(int(_f(cb.get("evaluated_at_ms"))))),
                "strategy_id": "autopilot",
                "category": "risk",
                "title_en": f"Circuit Breaker: {'TRIPPED (' + reasons + ')' if tripped else 'Clear'}",
                "title_ru": f"Стоп-кран: {'СРАБОТАЛ (' + reasons + ')' if tripped else 'Чисто'}",
            }
        )

    rebal_p = portfolio_store(data_root).rebalances
    rebalances = ar._read_parquet_cached(rebal_p) if include_fund else None
    if rebalances is not None:
        try:
            for _, r in rebalances.tail(30).iterrows():
                ts_ms = int(_f(r.get("tick_ms")))
                reason = str(r.get("reason") or "rebalance")
                turn = _f(r.get("turnover_pct"))
                events.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": str(r.get("observed_at_utc") or _fmt_utc(ts_ms)),
                        "strategy_id": "autopilot",
                        "category": "rebalance",
                        "title_en": f"Autopilot Rebalance ({reason}, turnover {turn:.1f}%)",
                        "title_ru": f"Ребаланс Автопилота ({reason}, оборот {turn:.1f}%)",
                    }
                )
        except Exception:
            pass

    for spec in STRATEGY_REGISTRY:
        if spec.engine not in PAPER_SLEEVE_ENGINES or not spec.artifact_dir:
            continue
        sid = spec.id
        if selected is not None and selected != sid:
            continue
        trades = ar._read_parquet_cached(data_root / spec.artifact_dir / "trades.parquet")
        if trades is None:
            continue
        try:
            for _, r in trades.tail(25).iterrows():
                ts_ms = int(_f(r.get("tick_ms")) or _f(r.get("ts_ms")))
                act = str(r.get("action") or "TRADE")
                sym = str(
                    r.get("pair")
                    or r.get("coin")
                    or r.get("base_symbol")
                    or r.get("spot_pair")
                    or r.get("symbol")
                    or r.get("market_id")
                    or ""
                )
                rsn = str(r.get("reason") or r.get("exit_reason") or "")
                events.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": str(r.get("observed_at_utc") or _fmt_utc(ts_ms)),
                        "strategy_id": sid,
                        "category": "trade",
                        "title_en": f"{act} {sym} ({rsn})".strip() if rsn else f"{act} {sym}".strip(),
                        "title_ru": f"{act} {sym} ({rsn})".strip() if rsn else f"{act} {sym}".strip(),
                    }
                )
        except Exception:
            continue

    mm_pq = None
    if selected in (None, "mm_paper_queue"):
        mm_pq = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(
            data_root / "hl_mm_testnet" / "summary.json"
        )
    if isinstance(mm_pq, dict) and mm_pq.get("observed_at_ms"):
        mm_ts = int(_f(mm_pq.get("observed_at_ms")))
        mm_eq = _f(mm_pq.get("equity_usd"), 10_000.0)
        mm_fills = sum(
            int(_f(v.get("fills_count")))
            for v in (mm_pq.get("summaries") or {}).values()
            if isinstance(v, dict)
        )
        events.append(
            {
                "ts_ms": mm_ts,
                "observed_at_utc": str(mm_pq.get("observed_at_utc") or _fmt_utc(mm_ts)),
                "strategy_id": "mm_paper_queue",
                "category": "mm",
                "title_en": f"Paper MM Queue Tick (${mm_eq:,.2f} NAV, {mm_fills} total fills)",
                "title_ru": f"Тик Paper MM Queue (${mm_eq:,.2f} NAV, {mm_fills} сделок)",
            }
        )

    risk = None
    if selected in (None, "testnet_alo_live"):
        risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    if isinstance(risk, dict) and risk.get("observed_at_ms"):
        ts_ms = int(_f(risk.get("observed_at_ms")))
        dd = _f(risk.get("drawdown_pct"))
        events.append(
            {
                "ts_ms": ts_ms,
                "observed_at_utc": str(risk.get("observed_at_utc") or _fmt_utc(ts_ms)),
                "strategy_id": "testnet_alo_live",
                "category": "regime",
                "title_en": f"Testnet Risk Probe (DD {dd:.2f}%)",
                "title_ru": f"Риск-проба Testnet (DD {dd:.2f}%)",
            }
        )

    events.sort(key=lambda e: -int(e.get("ts_ms") or 0))
    return events[: max(1, int(limit))]


def _strategy_series(analytics: dict[str, Any], strategy_id: str) -> list[dict[str, Any]]:
    """Project only the daily curve shared by the detail view and its CSV download."""
    curve = (analytics.get("curves") or {}).get(strategy_id) or {}
    dates = list(curve.get("dates") or [])
    gross_sp = list(curve.get("gross_shares") or curve.get("gross_share_price") or [])
    net_sp = list(curve.get("net_shares") or curve.get("net_share_price") or [])
    phase = "live" if strategy_id == "testnet_alo_live" else "paper"
    return [
        {
            "date": d,
            "gross_share_price": gross_sp[i] if i < len(gross_sp) else None,
            "net_share_price": net_sp[i] if i < len(net_sp) else None,
            "phase": phase,
        }
        for i, d in enumerate(dates)
    ]


def crisis_cta_positions(fund_state: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Crisis-CTA legs held inside one fund's ``state.json`` (the primary fund or a virtual portfolio)."""
    st = dict_or_empty(fund_state)
    cta_st = dict_or_empty(st.get("cta_state"))
    cta_alloc = max(0.0, _f((st.get("sleeve_allocations_usd") or {}).get("crisis_cta")))
    pos_qty = dict_or_empty(cta_st.get("positions_qty"))
    weights = dict_or_empty(cta_st.get("weights"))
    assets = dict_or_empty(cta_st.get("assets"))
    last_closes = dict_or_empty(cta_st.get("last_closes"))
    leg_opened = dict_or_empty(cta_st.get("leg_opened_ms"))
    positions: list[dict[str, Any]] = []
    for coin in sorted(set(pos_qty.keys()) | set(weights.keys()) | set(assets.keys())):
        qty = _f(pos_qty.get(coin), 0.0)
        a_info = dict_or_empty(assets.get(coin))
        w = _f(weights.get(coin), _f(a_info.get("weight"), 0.0))
        if abs(qty) <= 1e-12 and abs(w) <= 1e-6:
            continue
        mark_px = _f(a_info.get("mark_px"), _f(last_closes.get(coin), _f(a_info.get("last_close"), 0.0)))
        signed_ntl = (qty * mark_px) if (abs(qty) > 1e-12 and mark_px > 0.0) else (w * cta_alloc)
        side = "long" if (qty > 0.0 or (abs(qty) <= 1e-12 and w > 0.0)) else "short"
        row_pos: dict[str, Any] = {
            **{k: v for k, v in a_info.items() if k != "key"},
            "key": str(coin),
            "coin": str(coin),
            "side": side,
            "qty": qty,
            "weight": round(w, 4),
            "mark_px": mark_px,
            "notional_usd": round(abs(signed_ntl), 2),
            "signed_notional_usd": round(signed_ntl, 2),
        }
        if coin in leg_opened and int(_f(leg_opened.get(coin))) > 0:
            row_pos["opened_ms"] = int(_f(leg_opened.get(coin)))
        positions.append(row_pos)
    return positions


def read_strategy_positions(
    data_root: Path, strategy_id: str
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Open positions of one strategy as the detail page shows them.

    Returns ``(positions, state, liquidity_ladder)``: the raw position rows, the strategy's
    ``state.json`` (``None`` for the MM book / missing file) and the Autopilot liquidity ladder.
    """
    state_id = "autopilot" if strategy_id == "crisis_cta" else strategy_id
    spec = STRATEGY_REGISTRY.by_analytics_id(state_id)
    st = _read_json(data_root / spec.state_file) if spec and spec.state_file and spec.engine != "mm" else None
    positions: list[dict[str, Any]] = []
    liquidity_ladder: dict[str, Any] | None = None
    if strategy_id == "testnet_alo_live":
        risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        per_coin = risk.get("per_coin")
        if isinstance(per_coin, dict):
            positions = [dict(v, key=k) for k, v in per_coin.items() if isinstance(v, dict)]
        elif isinstance(per_coin, list):
            positions = [dict(v) for v in per_coin if isinstance(v, dict)]
    elif strategy_id == "mm_paper_queue":
        mm_st = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(
            data_root / "hl_mm_testnet" / "summary.json"
        )
        if isinstance(mm_st, dict) and isinstance(mm_st.get("summaries"), dict):
            positions = [dict(v, key=k) for k, v in mm_st["summaries"].items() if isinstance(v, dict)]
    elif isinstance(st, dict):
        if strategy_id == "autopilot":
            positions = list(st.get("sleeves") or [])
            liquidity_ladder = (st.get("risk_telemetry") or {}).get("liquidity_ladder")
        elif strategy_id == "crisis_cta":
            positions = crisis_cta_positions(st)
        elif strategy_id == "micro_alpha_paper":
            if isinstance(st.get("positions"), dict):
                positions.extend(dict(v, key=k) for k, v in st["positions"].items() if isinstance(v, dict))
            if isinstance(st.get("settlement_positions"), dict):
                positions.extend(
                    dict(v, key=f"{k}:settlement_00")
                    for k, v in st["settlement_positions"].items()
                    if isinstance(v, dict)
                )
        elif isinstance(st.get("positions"), dict):
            positions = [dict(v, key=k) for k, v in st["positions"].items() if isinstance(v, dict)]

    return positions, (st if isinstance(st, dict) else None), liquidity_ladder


def build_strategy_detail_payload(
    data_root: Path, strategy_id: str, *, analytics: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Assemble Neutral-Trade-style detail payload for one strategy, or ``None`` if unknown."""
    strategy_id = STRATEGY_ID_ALIASES.get(strategy_id, strategy_id)
    if strategy_id not in ar.STRATEGY_NAMES:
        return None
    if analytics is None:
        analytics = ar.build_desk_analytics_payload(data_root)
    summary = next((r for r in (analytics.get("leaderboard") or []) if r.get("id") == strategy_id), None)
    if summary is None:
        summary = {"id": strategy_id, "name": ar.STRATEGY_NAMES[strategy_id], "category": "Strategy"}

    positions, st, liquidity_ladder = read_strategy_positions(data_root, strategy_id)

    return {
        "id": strategy_id,
        "name": ar.STRATEGY_NAMES[strategy_id],
        "summary": summary,
        "mandate": STRATEGY_MANDATES.get(strategy_id, {}),
        "series": _strategy_series(analytics, strategy_id),
        "positions": positions,
        "liquidity_ladder": liquidity_ladder,
        **{key: st[key] for key in ("carry_forward", "stop_forward", "reserve_guard_reason")
           if isinstance(st, dict) and key in st},
        "updates": build_strategy_updates_feed(data_root, strategy_id=strategy_id, limit=25),
    }


def render_strategy_csv(
    data_root: Path, strategy_id: str, *, analytics: dict[str, Any] | None = None
) -> str | None:
    """Render RFC-4180 CSV of daily share prices and returns for a strategy."""
    strategy_id = STRATEGY_ID_ALIASES.get(strategy_id, strategy_id)
    if strategy_id not in ar.STRATEGY_NAMES:
        return None
    if analytics is None:
        analytics = ar.build_desk_analytics_payload(data_root)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(["date", "gross_share_price", "net_share_price", "gross_return_pct", "net_return_pct", "phase"])
    for row in _strategy_series(analytics, strategy_id):
        g_sp = row.get("gross_share_price")
        n_sp = row.get("net_share_price")
        g_ret = round((float(g_sp) - 1.0) * 100.0, 4) if isinstance(g_sp, (int, float)) else ""
        n_ret = round((float(n_sp) - 1.0) * 100.0, 4) if isinstance(n_sp, (int, float)) else ""
        writer.writerow([row.get("date", ""), g_sp if g_sp is not None else "", n_sp if n_sp is not None else "", g_ret, n_ret, row.get("phase", "paper")])
    return buf.getvalue()
