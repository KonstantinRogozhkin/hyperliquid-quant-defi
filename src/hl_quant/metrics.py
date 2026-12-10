"""Zero-dependency Prometheus text exposition exporter for ``hl-backend``.

Converts the live atomic telemetry artifacts under ``/app/data/paper`` (plus unified
``hl_analytics_risk`` leaderboard / risk outputs) into valid Prometheus
``text/plain; version=0.0.4`` gauges and counters so Prometheus or VictoriaMetrics can
scrape ``GET /api/v1/metrics`` (or internal ``GET /metrics``) and power institutional
Grafana dashboards and critical alerting rules.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _escape_label(value: object) -> str:
    s = str(value)
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(labels: dict[str, object] | None) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label(v)}"' for k, v in labels.items())
    return "{" + inner + "}"


def _fmt_value(value: float) -> str:
    if abs(value) < 5e-7:
        return "0"
    if float(int(value)) == value and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _parse_utc_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(" UTC"):
        text = text[:-4] + "+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int_opt(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


V2_ARCHITECTURE_ARTIFACT_PATHS: dict[str, str] = {
    "order_ledger": "hl_order_ledger/summary.json",
    "market_data_bus": "hl_market_data_bus/snapshot.json",
    "low_latency_runner": "hl_low_latency_runner/state.json",
    "unified_portfolio": "hl_unified_portfolio/state.json",
    "shadow_runner": "hl_shadow/report.json",
}


def read_v2_architecture_summary(
    data_root: Path | str,
    *,
    json_reader: Callable[[Path], dict[str, Any] | None] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Read compact Architecture v2.1/v2.2 summaries strictly from worker-exported atomic JSON files.

    Never imports or opens SQLite files so ``backend`` remains strictly safe on ``/app/data:ro``.
    """
    root = Path(data_root)
    reader = json_reader or _read_optional_json
    now = now_utc or datetime.now(tz=timezone.utc)

    # 1. OrderLedger atomic JSON summary (never open .sqlite3!)
    ledger_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["order_ledger"])
    if isinstance(ledger_doc, dict):
        open_orders_cnt = _int_opt(ledger_doc.get("open_orders_count"))
        if open_orders_cnt is None:
            raw_oo = ledger_doc.get("open_orders")
            open_orders_cnt = len(raw_oo) if isinstance(raw_oo, list) else 0
        net_pos_cnt = _int_opt(ledger_doc.get("net_positions_count"))
        if net_pos_cnt is None:
            raw_np = ledger_doc.get("net_positions")
            net_pos_cnt = len(raw_np) if isinstance(raw_np, dict) else 0
        last_rec = ledger_doc.get("last_reconciliation")
        if isinstance(last_rec, dict):
            raw_ok = last_rec.get("ok")
            last_recon_ok: bool | None = bool(raw_ok) if isinstance(raw_ok, bool) else None
            raw_breaches = last_rec.get("breaches")
            if isinstance(raw_breaches, list):
                breaches_cnt = len(raw_breaches)
            else:
                breaches_cnt = _int_opt(last_rec.get("breaches_count")) or 0
        else:
            raw_ok = ledger_doc.get("last_reconciliation_ok")
            last_recon_ok = bool(raw_ok) if isinstance(raw_ok, bool) else None
            breaches_cnt = _int_opt(ledger_doc.get("last_reconciliation_breaches_count")) or 0
        order_ledger_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": _int_opt(ledger_doc.get("observed_at_ms")),
            "total_events": _int_opt(ledger_doc.get("total_events")) or 0,
            "open_orders_count": open_orders_cnt,
            "net_positions_count": net_pos_cnt,
            "last_reconciliation_ok": last_recon_ok,
            "last_reconciliation_breaches_count": breaches_cnt,
        }
    else:
        order_ledger_summary = {
            "present": False,
            "observed_at_ms": None,
            "total_events": 0,
            "open_orders_count": 0,
            "net_positions_count": 0,
            "last_reconciliation_ok": None,
            "last_reconciliation_breaches_count": 0,
        }

    # 2. MarketDataBus snapshot (compact summary only; never dump raw trade arrays or books)
    md_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["market_data_bus"])
    if isinstance(md_doc, dict):
        coins_cnt = _int_opt(md_doc.get("coins_count"))
        if coins_cnt is None:
            coins_set: set[str] = set()
            for map_key in ("books_by_coin", "bbo_by_coin", "oracle_by_coin"):
                m = md_doc.get(map_key)
                if isinstance(m, dict):
                    coins_set.update(str(k) for k in m.keys())
            coins_cnt = len(coins_set)
        raw_stale = md_doc.get("stale_coins")
        stale_list = [str(c) for c in raw_stale if c is not None] if isinstance(raw_stale, list) else []
        stale_cnt = _int_opt(md_doc.get("stale_coins_count"))
        if stale_cnt is None:
            stale_cnt = len(stale_list)
        ts_ms_val = _int_opt(md_doc.get("ts_ms"))
        if ts_ms_val is None:
            ts_ms_val = _int_opt(md_doc.get("observed_at_ms"))
        market_data_summary: dict[str, Any] = {
            "present": True,
            "seq": _int_opt(md_doc.get("seq")) or 0,
            "ts_ms": ts_ms_val,
            "ws_connected": bool(md_doc.get("ws_connected", False)),
            "reconnect_count": _int_opt(md_doc.get("reconnect_count")) or 0,
            "dropped_messages": _int_opt(md_doc.get("dropped_messages")) or 0,
            "coins_count": coins_cnt,
            "stale_coins_count": stale_cnt,
            "stale_coins": stale_list,
        }
    else:
        market_data_summary = {
            "present": False,
            "seq": 0,
            "ts_ms": None,
            "ws_connected": False,
            "reconnect_count": 0,
            "dropped_messages": 0,
            "coins_count": 0,
            "stale_coins_count": 0,
            "stale_coins": [],
        }

    # 3. LowLatencyExecutionRunner state
    ll_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["low_latency_runner"])
    if isinstance(ll_doc, dict):
        tick_doc = (
            ll_doc.get("last_tick")
            if isinstance(ll_doc.get("last_tick"), dict)
            else (ll_doc.get("last_report") if isinstance(ll_doc.get("last_report"), dict) else {})
        )
        ll_obs_ms = _int_opt(ll_doc.get("observed_at_ms"))
        if ll_obs_ms is None:
            ll_obs_ms = _int_opt(ll_doc.get("ts_ms"))
        if ll_obs_ms is None:
            ll_obs_ms = _int_opt(tick_doc.get("ts_ms"))
        halted = bool(ll_doc["halted"]) if "halted" in ll_doc else bool(tick_doc.get("halted", False))
        raw_halt_reason = ll_doc.get("halt_reason")
        if raw_halt_reason is None:
            raw_halt_reason = tick_doc.get("halt_reason")
        halt_reason = str(raw_halt_reason) if raw_halt_reason is not None else None
        raw_status = ll_doc.get("status")
        status_str = str(raw_status) if raw_status is not None else ("halted" if halted else "ok")
        mm_ref = _int_opt(ll_doc.get("mm_quotes_refreshed"))
        if mm_ref is None:
            mm_ref = _int_opt(tick_doc.get("mm_quotes_refreshed")) or 0
        stale_canc = _int_opt(ll_doc.get("stale_quotes_cancelled"))
        if stale_canc is None:
            stale_canc = _int_opt(tick_doc.get("stale_quotes_cancelled")) or 0
        cyc_lat = _num(ll_doc.get("cycle_latency_us"))
        if cyc_lat is None:
            cyc_lat = _num(tick_doc.get("cycle_latency_us"))
        aq_cnt = _int_opt(ll_doc.get("active_quotes_count"))
        if aq_cnt is None:
            raw_aq = ll_doc.get("active_quotes")
            aq_cnt = len(raw_aq) if isinstance(raw_aq, (dict, list)) else 0
        low_latency_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": ll_obs_ms,
            "status": status_str,
            "halted": halted,
            "halt_reason": halt_reason,
            "mm_quotes_refreshed": mm_ref,
            "stale_quotes_cancelled": stale_canc,
            "cycle_latency_us": cyc_lat,
            "active_quotes_count": aq_cnt,
        }
    else:
        low_latency_summary = {
            "present": False,
            "observed_at_ms": None,
            "status": None,
            "halted": False,
            "halt_reason": None,
            "mm_quotes_refreshed": 0,
            "stale_quotes_cancelled": 0,
            "cycle_latency_us": None,
            "active_quotes_count": 0,
        }

    # 4. UnifiedPortfolioOptimizer & CentralTreasury state
    up_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["unified_portfolio"])
    if isinstance(up_doc, dict):
        opt_doc = (
            up_doc.get("optimization")
            if isinstance(up_doc.get("optimization"), dict)
            else (up_doc.get("optimizer") if isinstance(up_doc.get("optimizer"), dict) else {})
        )
        tr_doc = (
            up_doc.get("treasury")
            if isinstance(up_doc.get("treasury"), dict)
            else (up_doc.get("treasury_plan") if isinstance(up_doc.get("treasury_plan"), dict) else {})
        )
        tr_weights = tr_doc.get("weights") if isinstance(tr_doc.get("weights"), dict) else {}

        def _first_num(*vals: Any) -> float | None:
            for v in vals:
                n = _num(v)
                if n is not None:
                    return n
            return None

        up_obs_ms = _int_opt(up_doc.get("observed_at_ms"))
        if up_obs_ms is None:
            up_obs_ms = _int_opt(up_doc.get("ts_ms"))
        if up_obs_ms is None:
            up_obs_ms = _int_opt(tr_doc.get("ts_ms"))

        intents_cnt = _int_opt(up_doc.get("intents_count"))
        if intents_cnt is None:
            raw_intents = up_doc.get("intents")
            if isinstance(raw_intents, list):
                intents_cnt = len(raw_intents)
            else:
                intents_cnt = _int_opt(opt_doc.get("intents_count")) or 0

        raw_conv = up_doc.get("converged") if "converged" in up_doc else opt_doc.get("converged")
        converged: bool | None = bool(raw_conv) if isinstance(raw_conv, bool) else None

        unified_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": up_obs_ms,
            "equity_usd": _first_num(up_doc.get("equity_usd"), opt_doc.get("equity_usd"), tr_doc.get("equity_usd")),
            "intents_count": intents_cnt,
            "pretrade_netting_efficiency_pct": _first_num(
                up_doc.get("pretrade_netting_efficiency_pct"),
                up_doc.get("netting_efficiency_pct"),
                opt_doc.get("pretrade_netting_efficiency_pct"),
                opt_doc.get("netting_efficiency_pct"),
            ),
            "estimated_fee_savings_usd": _first_num(
                up_doc.get("estimated_fee_savings_usd"),
                opt_doc.get("estimated_fee_savings_usd"),
            ),
            "net_dollar_frac": _first_num(up_doc.get("net_dollar_frac"), opt_doc.get("net_dollar_frac")),
            "net_btc_beta": _first_num(up_doc.get("net_btc_beta"), opt_doc.get("net_btc_beta")),
            "gross_leverage": _first_num(up_doc.get("gross_leverage"), opt_doc.get("gross_leverage")),
            "solve_ms": _first_num(up_doc.get("solve_ms"), opt_doc.get("solve_ms")),
            "converged": converged,
            "treasury": {
                "hlp_weight": _first_num(
                    tr_doc.get("hlp_weight"),
                    tr_weights.get("hlp_vault"),
                    tr_weights.get("hlp"),
                    up_doc.get("hlp_weight"),
                ),
                "unswept_cash_pct": _first_num(tr_doc.get("unswept_cash_pct"), up_doc.get("unswept_cash_pct")),
                "blended_idle_apr_pct": _first_num(
                    tr_doc.get("blended_idle_apr_pct"),
                    up_doc.get("blended_idle_apr_pct"),
                ),
                "free_collateral_usd": _first_num(
                    tr_doc.get("free_collateral_usd"),
                    up_doc.get("free_collateral_usd"),
                ),
            },
        }
    else:
        unified_summary = {
            "present": False,
            "observed_at_ms": None,
            "equity_usd": None,
            "intents_count": 0,
            "pretrade_netting_efficiency_pct": None,
            "estimated_fee_savings_usd": None,
            "net_dollar_frac": None,
            "net_btc_beta": None,
            "gross_leverage": None,
            "solve_ms": None,
            "converged": None,
            "treasury": {
                "hlp_weight": None,
                "unswept_cash_pct": None,
                "blended_idle_apr_pct": None,
                "free_collateral_usd": None,
            },
        }

    # 5. ShadowRunner & ForwardJudgePromoter report
    sh_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["shadow_runner"])
    if isinstance(sh_doc, dict):
        active_bundle = sh_doc.get("active_bundle") if isinstance(sh_doc.get("active_bundle"), dict) else {}
        variants_map = sh_doc.get("variants") if isinstance(sh_doc.get("variants"), dict) else {}
        ctrl_id = str(sh_doc.get("control_variant_id") or "control")
        ctrl_var = variants_map.get(ctrl_id) if isinstance(variants_map.get(ctrl_id), dict) else {}

        active_ver = sh_doc.get("active_config_version")
        if active_ver is None:
            active_ver = active_bundle.get("config_version")
        if active_ver is None:
            active_ver = ctrl_var.get("config_version")

        active_sha = sh_doc.get("active_config_sha256")
        if active_sha is None:
            active_sha = active_bundle.get("config_sha256")
        if active_sha is None:
            active_sha = ctrl_var.get("config_sha256")

        raw_decisions = sh_doc.get("decisions")
        decisions_list: list[dict[str, Any]] = []
        if isinstance(raw_decisions, list):
            decisions_list = [dict(d) for d in raw_decisions if isinstance(d, dict)]
        elif isinstance(raw_decisions, dict):
            for cid_k, d in raw_decisions.items():
                if isinstance(d, dict):
                    item = dict(d)
                    item.setdefault("candidate_id", str(cid_k))
                    decisions_list.append(item)

        cand_cnt = _int_opt(sh_doc.get("candidates_count"))
        if cand_cnt is None:
            raw_cids = sh_doc.get("candidate_ids")
            cand_cnt = len(raw_cids) if isinstance(raw_cids, list) else len(decisions_list)

        approved_cnt = _int_opt(sh_doc.get("approved_count"))
        if approved_cnt is None:
            approved_cnt = sum(
                1
                for d in decisions_list
                if d.get("approved") is True or str(d.get("verdict") or "").strip().upper() == "PROMOTE"
            )

        raw_sid = sh_doc.get("strategy_id")
        raw_sha = sh_doc.get("build_sha")
        shadow_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": _int_opt(sh_doc.get("observed_at_ms")),
            "strategy_id": str(raw_sid) if raw_sid is not None else None,
            "active_config_version": str(active_ver) if active_ver is not None else None,
            "active_config_sha256": str(active_sha) if active_sha is not None else None,
            "build_sha": str(raw_sha) if raw_sha is not None else None,
            "candidates_count": cand_cnt,
            "approved_count": approved_cnt,
            "decisions": decisions_list,
        }
    else:
        shadow_summary = {
            "present": False,
            "observed_at_ms": None,
            "strategy_id": None,
            "active_config_version": None,
            "active_config_sha256": None,
            "build_sha": None,
            "candidates_count": 0,
            "approved_count": 0,
            "decisions": [],
        }

    return {
        "observed_at_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "order_ledger": order_ledger_summary,
        "market_data_bus": market_data_summary,
        "low_latency_runner": low_latency_summary,
        "unified_portfolio": unified_summary,
        "shadow_runner": shadow_summary,
    }


def _emit_v2_architecture_metrics(b: _PromBuilder, v2_arch: dict[str, Any] | None) -> None:
    """Emit additive Architecture v2.1/v2.2 OpenMetrics gauges with safe finite defaults."""
    arch = v2_arch if isinstance(v2_arch, dict) else {}
    ledger = arch.get("order_ledger") if isinstance(arch.get("order_ledger"), dict) else {}
    md = arch.get("market_data_bus") if isinstance(arch.get("market_data_bus"), dict) else {}
    up = arch.get("unified_portfolio") if isinstance(arch.get("unified_portfolio"), dict) else {}
    tr = up.get("treasury") if isinstance(up.get("treasury"), dict) else {}
    sh = arch.get("shadow_runner") if isinstance(arch.get("shadow_runner"), dict) else {}

    open_orders = _num(ledger.get("open_orders_count"))
    total_events = _num(ledger.get("total_events"))
    recon_ok = 1.0 if (ledger.get("last_reconciliation_ok") is True and ledger.get("present", True) is not False) else 0.0

    ws_connected = 1.0 if (bool(md.get("ws_connected", False)) and md.get("present", True) is not False) else 0.0
    stale_coins = _num(md.get("stale_coins_count"))
    if stale_coins is None and isinstance(md.get("stale_coins"), list):
        stale_coins = float(len(md["stale_coins"]))
    dropped_msgs = _num(md.get("dropped_messages"))

    netting_eff = _num(up.get("pretrade_netting_efficiency_pct"))
    unswept_pct = _num(tr.get("unswept_cash_pct"))
    if unswept_pct is None:
        unswept_pct = _num(up.get("unswept_cash_pct"))
    hlp_weight = _num(tr.get("hlp_weight"))
    if hlp_weight is None:
        hlp_weight = _num(up.get("hlp_weight"))

    cand_cnt = _num(sh.get("candidates_count"))
    approved_cnt = _num(sh.get("approved_count"))

    b.emit(
        "hl_v2_order_ledger_open_orders",
        open_orders if open_orders is not None else 0.0,
        help_text="Architecture v2.1 OrderLedger currently open non-terminal orders",
    )
    b.emit(
        "hl_v2_order_ledger_total_events",
        total_events if total_events is not None else 0.0,
        help_text="Architecture v2.1 OrderLedger total persisted append-only events",
    )
    b.emit(
        "hl_v2_order_ledger_last_recon_ok",
        recon_ok,
        help_text="1 if latest Architecture v2.1 OrderLedger boot reconciliation passed else 0",
    )
    b.emit(
        "hl_v2_market_data_ws_connected",
        ws_connected,
        help_text="1 if Architecture v2.2 MarketDataBus WebSocket feed is connected else 0",
    )
    b.emit(
        "hl_v2_market_data_stale_coins",
        stale_coins if stale_coins is not None else 0.0,
        help_text="Architecture v2.2 MarketDataBus stale coins count exceeding freshness threshold",
    )
    b.emit(
        "hl_v2_market_data_dropped_messages",
        dropped_msgs if dropped_msgs is not None else 0.0,
        help_text="Architecture v2.2 MarketDataBus dropped subscriber queue messages",
    )
    b.emit(
        "hl_v2_unified_netting_efficiency_pct",
        netting_eff if netting_eff is not None else 0.0,
        help_text="Architecture v2.2 UnifiedPortfolioOptimizer pre-trade netting efficiency %",
    )
    b.emit(
        "hl_v2_unified_unswept_cash_pct",
        unswept_pct if unswept_pct is not None else 0.0,
        help_text="Architecture v2.2 CentralTreasury unswept 0%-yield cash share %",
    )
    b.emit(
        "hl_v2_unified_hlp_weight",
        hlp_weight if hlp_weight is not None else 0.0,
        help_text="Architecture v2.2 CentralTreasury HLP vault collateral weight (0..1)",
    )
    b.emit(
        "hl_v2_shadow_candidates_count",
        cand_cnt if cand_cnt is not None else 0.0,
        help_text="Architecture v2.2 ShadowRunner active candidate parameter bundles count",
    )
    b.emit(
        "hl_v2_shadow_approved_count",
        approved_cnt if approved_cnt is not None else 0.0,
        help_text="Architecture v2.2 ShadowRunner Forward Judge approved promotion candidates count",
    )


def _compute_order_ledger_dir_size_mb(data_root: Path | str | None) -> float:
    """Return total read-only disk footprint (MB) of ``hl_order_ledger/`` (sqlite, WAL/SHM, archives, corrupt backups)."""
    if data_root is None:
        return 0.0
    ledger_dir = Path(data_root) / "hl_order_ledger"
    if not ledger_dir.is_dir():
        return 0.0
    total_bytes = 0
    try:
        for p in ledger_dir.rglob("*"):
            try:
                if p.is_file():
                    total_bytes += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0.0
    return round(total_bytes / 1_000_000.0, 4)


def _emit_realtime_v2_metrics(
    b: _PromBuilder,
    v2_architecture: dict[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    api_http_metrics: dict[str, Any] | None = None,
) -> None:
    """Emit fast realtime Architecture v2, ledger directory size, and optional API HTTP metrics."""
    _emit_v2_architecture_metrics(b, v2_architecture)
    b.emit(
        "hl_order_ledger_dir_size_mb",
        _compute_order_ledger_dir_size_mb(data_root),
        help_text="Total disk footprint in megabytes of hl_order_ledger/ including SQLite, WAL, SHM, archives, and corrupt backups",
    )
    if isinstance(api_http_metrics, dict):
        req_tot = _num(api_http_metrics.get("requests_total"))
        if req_tot is not None:
            b.emit(
                "hl_api_requests_total",
                max(0.0, req_tot),
                metric_type="counter",
                help_text="Total HTTP requests served by hl-backend API",
            )
        err_5xx = _num(api_http_metrics.get("errors_5xx_total"))
        if err_5xx is not None:
            b.emit(
                "hl_api_errors_5xx_total",
                max(0.0, err_5xx),
                metric_type="counter",
                help_text="Total HTTP 5xx error responses returned by hl-backend API",
            )
        lat_p95 = _num(api_http_metrics.get("latency_p95_ms"))
        if lat_p95 is not None:
            b.emit(
                "hl_api_request_latency_p95_ms",
                max(0.0, lat_p95),
                help_text="Rolling p95 HTTP request latency in milliseconds for hl-backend API",
            )
        metrics_lat_p95 = _num(api_http_metrics.get("metrics_latency_p95_ms"))
        if metrics_lat_p95 is not None:
            b.emit(
                "hl_api_metrics_latency_p95_ms",
                max(0.0, metrics_lat_p95),
                help_text="Rolling p95 /metrics render latency in milliseconds for hl-backend API",
            )


def render_realtime_v2_metrics(
    v2_architecture: dict[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Render fast realtime Architecture v2, ledger directory footprint, and API HTTP Prometheus metrics.

    Designed for split-cache concatenation with ``render_prometheus_metrics(..., include_v2_architecture=False)``
    with zero duplicate ``# HELP`` / ``# TYPE`` families.
    """
    resolved_v2 = v2_architecture
    if resolved_v2 is None and data_root is not None:
        resolved_v2 = read_v2_architecture_summary(Path(data_root))
    b = _PromBuilder()
    _emit_realtime_v2_metrics(
        b,
        resolved_v2,
        data_root=data_root,
        api_http_metrics=api_http_metrics,
    )
    return b.render()


def _compute_boros_live_apr_and_utilization(
    boros_st: dict[str, Any] | None,
    *,
    capacity_cap_usd: float | None = None,
) -> tuple[float, float]:
    """Compute equity-weighted live portfolio APR % and L2 capacity utilization % for ``boros_paper``."""
    if not isinstance(boros_st, dict):
        return 0.0, 0.0
    es = boros_st.get("summary") if isinstance(boros_st.get("summary"), dict) else boros_st
    eq = max(_num(es.get("equity_usd")) or _num(boros_st.get("equity_usd")) or 0.0, 1.0)
    positions = boros_st.get("positions") if isinstance(boros_st.get("positions"), dict) else {}

    annual_carry_pct_usd = 0.0
    gross_ntl = 0.0
    collat_used = 0.0
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        ntl = max(0.0, _num(pos.get("notional_usd")) or 0.0)
        collat = max(
            0.0,
            _num(pos.get("collateral_posted_usd"))
            or _num(pos.get("margin_locked_usd"))
            or _num(pos.get("boros_margin_usd"))
            or 0.0,
        )
        gross_ntl += ntl
        collat_used += collat

        pos_h = max(0.0, _num(pos.get("hours_held")) or 0.0)
        ewma_apr = _num(pos.get("ewma_spread_apr_pct"))
        nom_apr: float | None = ewma_apr if (pos_h >= 6.0 and ewma_apr is not None) else None
        if nom_apr is None:
            for k in (
                "live_spread_apr_pct",
                "spread_apr_pct",
                "entry_edge_apr_pct",
                "entry_spread_apr_pct",
                "ewma_spread_apr_pct",
                "entry_fixed_apr_pct",
            ):
                v = _num(pos.get(k))
                if v is not None:
                    nom_apr = v
                    break
        locked_roe = _num(pos.get("gross_locked_roe_apr_pct"))
        if locked_roe is None:
            locked_roe = _num(pos.get("locked_roe_at_entry_pct"))

        if nom_apr is not None and nom_apr != 0.0 and ntl > 0.0:
            annual_carry_pct_usd += ntl * nom_apr
        elif locked_roe is not None and collat > 0.0:
            annual_carry_pct_usd += collat * locked_roe
        elif nom_apr is not None and ntl > 0.0:
            annual_carry_pct_usd += ntl * nom_apr

    swept_usd = max(
        0.0,
        _num(boros_st.get("swept_treasury_usd"))
        or _num(es.get("swept_treasury_usd"))
        or 0.0,
    )
    res_apr = max(
        0.0,
        _num(boros_st.get("reserve_apr_pct"))
        or _num(es.get("reserve_apr_pct"))
        or 0.0,
    )
    if swept_usd > 0.0 and res_apr > 0.0:
        annual_carry_pct_usd += swept_usd * res_apr

    if positions or (swept_usd > 0.0 and res_apr > 0.0):
        live_apr = round(annual_carry_pct_usd / eq, 2)
    else:
        live_apr = 0.0
    if live_apr == 0.0:
        explicit_apr = _num(es.get("live_apr_pct"))
        if explicit_apr is None:
            explicit_apr = _num(boros_st.get("blended_portfolio_apr_pct"))
        if explicit_apr is not None and explicit_apr != 0.0:
            live_apr = round(explicit_apr, 2)

    if gross_ntl <= 0.0:
        gross_ntl = max(0.0, _num(boros_st.get("gross_notional_usd")) or 0.0)
    if collat_used <= 0.0:
        collat_used = max(0.0, _num(boros_st.get("collateral_used_usd")) or 0.0)
    eff_cap = capacity_cap_usd if (capacity_cap_usd is not None and capacity_cap_usd > 0.0) else 100_000.0
    if gross_ntl > 0.0:
        util_pct = round(min(999.9, max(0.0, (gross_ntl / eff_cap) * 100.0)), 1)
    elif collat_used > 0.0:
        util_pct = round(min(999.9, max(0.0, (collat_used / eq) * 100.0)), 1)
    else:
        util_pct = 0.0
    return live_apr, util_pct


def _percentile_sorted(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, int(math.ceil(pos)))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _read_optional_jsonl_tail(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
    except Exception:
        return []
    return out


def _extract_shortfall_from_attribution(attr: dict[str, Any] | None) -> float | None:
    if not isinstance(attr, dict) or not attr:
        return None
    pc = attr.get("paper_comparison") if isinstance(attr.get("paper_comparison"), dict) else {}
    for key in ("shortfall_bps", "implementation_shortfall_bps", "tracking_error_bps", "total_tracking_diff_bps"):
        val = _num(pc.get(key))
        if val is not None:
            return val
    live_ret = _num(pc.get("testnet_return_pct"))
    paper_ret = _num(pc.get("paper_return_pct"))
    if live_ret is not None and paper_ret is not None:
        return round((live_ret - paper_ret) * 100.0, 4)
    for key in ("implementation_shortfall_bps", "shortfall_bps", "tracking_error_bps", "total_tracking_diff_bps"):
        val = _num(attr.get(key))
        if val is not None:
            return val
    te = attr.get("tracking_error_components_bps")
    if isinstance(te, dict):
        vals = [v for v in (_num(x) for x in te.values()) if v is not None]
        if vals:
            return round(sum(vals), 4)
    return None


def _collect_signal_to_ack_from_doc(
    doc: dict[str, Any] | None,
    samples: list[float],
    stats: dict[str, float],
) -> None:
    if not isinstance(doc, dict) or not doc:
        return
    raw_s2a = doc.get("signal_to_ack_ms")
    if isinstance(raw_s2a, dict):
        for k in ("p50", "p95", "latest"):
            v = _num(raw_s2a.get(k))
            if v is not None and v >= 0.0 and k not in stats:
                stats[k] = v
    elif isinstance(raw_s2a, list):
        for item in raw_s2a:
            v = _num(item)
            if v is not None and v >= 0.0:
                samples.append(v)
    else:
        v = _num(raw_s2a)
        if v is not None and v >= 0.0:
            samples.append(v)

    for list_key in ("signal_to_ack_latencies_ms", "ack_latencies_ms"):
        raw_list = doc.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list:
                v = _num(item)
                if v is not None and v >= 0.0:
                    samples.append(v)

    for stat_k, field_names in (
        ("p50", ("signal_to_ack_p50_ms", "ack_latency_p50_ms")),
        ("p95", ("signal_to_ack_p95_ms", "ack_latency_p95_ms")),
        ("latest", ("signal_to_ack_latest_ms", "ack_latency_latest_ms", "ack_latency_ms")),
    ):
        if stat_k in stats:
            continue
        for fname in field_names:
            v = _num(doc.get(fname))
            if v is not None and v >= 0.0:
                stats[stat_k] = v
                break


def _first_num(doc: dict[str, Any], *keys: str) -> float:
    for k in keys:
        v = _num(doc.get(k))
        if v is not None:
            return v
    return 0.0


def _accumulate_alo_counts_from_doc(doc: dict[str, Any] | None) -> tuple[float, float, float]:
    """Return ``(rejected, cancelled, total_attempted)`` extracted from a summary/state doc."""
    if not isinstance(doc, dict) or not doc:
        return 0.0, 0.0, 0.0
    rej = _first_num(doc, "alo_rejected_count", "alo_rejected_cross", "rejected_count")
    canc = _first_num(
        doc,
        "alo_cancelled_count",
        "alo_canceled_count",
        "cancelled_count",
        "canceled_count",
        "canceled_stale",
    )
    sub = _first_num(
        doc,
        "alo_submitted_count",
        "submitted_count",
        "total_orders",
        "quotes_placed",
        "placed_count",
    )
    filled = _first_num(doc, "filled_count", "fills_count", "filled_full")

    status_map = doc.get("order_status_counts") or doc.get("status_counts")
    if isinstance(status_map, dict) and rej == 0.0 and canc == 0.0 and sub == 0.0:
        rej = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("rejected", "alo_rejected", "alo_rejected_cross")
        )
        canc = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("cancelled", "canceled", "canceled_stale", "alo_cancelled", "alo_canceled")
        )
        filled = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("filled", "filled_full", "partial_fill")
        )
        sub = max(
            _num(status_map.get("submitted")) or 0.0,
            sum(max(0.0, _num(v) or 0.0) for v in status_map.values()),
        )

    rej_c = max(0.0, rej)
    canc_c = max(0.0, canc)
    total = max(sub, filled + rej_c + canc_c, rej_c + canc_c)
    return rej_c, canc_c, total


def _emit_silent_degradation_slo_metrics(
    b: _PromBuilder,
    *,
    overview: dict[str, Any],
    diagnostics: dict[str, Any],
    v2_architecture: dict[str, Any] | None,
    data_root: Path | str | None,
) -> None:
    """Emit the 4 Silent-Degradation SLO OpenMetrics gauges with safe finite defaults.

    Strictly read-only JSON/JSONL reads when ``data_root`` is supplied (zero sqlite3 imports).
    """
    root = Path(data_root) if data_root is not None else None
    ledger_doc = _read_optional_json(root / "hl_order_ledger" / "summary.json") if root is not None else None
    ll_doc = _read_optional_json(root / "hl_low_latency_runner" / "state.json") if root is not None else None
    exec_doc: dict[str, Any] | None = None
    if root is not None:
        for rel in ("hl_testnet_exec/state.json", "hl_testnet_exec/summary.json", "hl_testnet_exec/latest.json"):
            exec_doc = _read_optional_json(root / rel)
            if exec_doc is not None:
                break
    audit_rows = _read_optional_jsonl_tail(root / "hl_testnet_audit.jsonl") if root is not None else []
    mm_q_doc = (
        _read_optional_json(root / "hl_mm_paper_queue" / "summary.json")
        if root is not None
        else (overview.get("mm_paper_queue") if isinstance(overview.get("mm_paper_queue"), dict) else None)
    )
    if mm_q_doc is None and isinstance(overview.get("mm_paper_queue"), dict):
        mm_q_doc = overview["mm_paper_queue"]

    # 1. hl_quant_paper_vs_live_shortfall_bps
    shortfall_bps: float | None = _num(diagnostics.get("paper_vs_live_shortfall_bps"))
    if shortfall_bps is None:
        rb = diagnostics.get("reconciliation_bridge")
        if isinstance(rb, dict):
            shortfall_bps = _num(rb.get("total_tracking_diff_bps"))
    if shortfall_bps is None:
        shortfall_bps = _num(overview.get("paper_vs_live_shortfall_bps"))
    if shortfall_bps is None:
        ov_rb = overview.get("reconciliation_bridge")
        if isinstance(ov_rb, dict):
            shortfall_bps = _num(ov_rb.get("total_tracking_diff_bps"))
    if shortfall_bps is None and root is not None:
        for rel in (
            "hl_live_reconciliation/bridge.json",
            "hl_reconciliation/bridge.json",
            "hl_reconciliation/latest.json",
        ):
            rdoc = _read_optional_json(root / rel)
            if isinstance(rdoc, dict):
                for key in ("total_tracking_diff_bps", "implementation_shortfall_bps", "shortfall_bps", "paper_vs_live_shortfall_bps"):
                    v = _num(rdoc.get(key))
                    if v is not None:
                        shortfall_bps = v
                        break
            if shortfall_bps is not None:
                break
    if shortfall_bps is None and root is not None:
        shortfall_bps = _extract_shortfall_from_attribution(
            _read_optional_json(root / "hl_testnet_attribution" / "attribution.json")
        )
    if shortfall_bps is None:
        shortfall_bps = _extract_shortfall_from_attribution(
            overview.get("attribution") if isinstance(overview.get("attribution"), dict) else None
        )
    if shortfall_bps is None:
        shortfall_bps = _extract_shortfall_from_attribution(
            overview.get("testnet_attribution") if isinstance(overview.get("testnet_attribution"), dict) else None
        )
    if shortfall_bps is None:
        diag_te = diagnostics.get("tracking_error_components_bps")
        if isinstance(diag_te, dict):
            vals = [v for v in (_num(x) for x in diag_te.values()) if v is not None]
            if vals:
                shortfall_bps = round(sum(vals), 4)

    b.emit(
        "hl_quant_paper_vs_live_shortfall_bps",
        shortfall_bps if shortfall_bps is not None else 0.0,
        help_text="Paper-vs-Live implementation shortfall gap in bps (signed; alert on abs > 15 bps)",
    )

    # 2. hl_quant_execution_signal_to_ack_ms{stat="p50"|"p95"|"latest"}
    lat_samples: list[float] = []
    lat_stats: dict[str, float] = {}
    for src_doc in (ledger_doc, exec_doc, ll_doc):
        _collect_signal_to_ack_from_doc(src_doc, lat_samples, lat_stats)
    if isinstance(ll_doc, dict):
        for sub_k in ("last_tick", "last_report"):
            if isinstance(ll_doc.get(sub_k), dict):
                _collect_signal_to_ack_from_doc(ll_doc[sub_k], lat_samples, lat_stats)
    for rec in audit_rows:
        v = _num(rec.get("signal_to_ack_ms"))
        if v is None:
            v = _num(rec.get("ack_latency_ms"))
        if v is not None and v >= 0.0:
            lat_samples.append(v)
    if not audit_rows and isinstance(overview.get("testnet_audit_recent"), list):
        for rec in overview["testnet_audit_recent"]:
            if not isinstance(rec, dict):
                continue
            v = _num(rec.get("signal_to_ack_ms"))
            if v is None:
                v = _num(rec.get("ack_latency_ms"))
            if v is not None and v >= 0.0:
                lat_samples.append(v)
    _collect_signal_to_ack_from_doc(diagnostics, lat_samples, lat_stats)
    if "p95" not in lat_stats and isinstance(diagnostics.get("ack_latency_p95_ms"), dict):
        p95_vals = [v for v in (_num(x) for x in diagnostics["ack_latency_p95_ms"].values()) if v is not None and v >= 0.0]
        if p95_vals:
            lat_stats["p95"] = max(p95_vals)

    if lat_samples:
        sorted_lats = sorted(lat_samples)
        s2a_p50 = lat_stats.get("p50", round(_percentile_sorted(sorted_lats, 0.50), 3))
        s2a_p95 = lat_stats.get("p95", round(_percentile_sorted(sorted_lats, 0.95), 3))
        s2a_latest = lat_stats.get("latest", round(lat_samples[-1], 3))
    elif lat_stats:
        fallback_lat = lat_stats.get("latest", lat_stats.get("p50", lat_stats.get("p95", 0.0)))
        s2a_p50 = lat_stats.get("p50", fallback_lat)
        s2a_p95 = lat_stats.get("p95", max(s2a_p50, fallback_lat))
        s2a_latest = lat_stats.get("latest", s2a_p50)
    else:
        # Optional last-resort fallback from low-latency runner cycle_latency_us -> ms
        ll_v2 = (
            v2_architecture.get("low_latency_runner")
            if isinstance(v2_architecture, dict) and isinstance(v2_architecture.get("low_latency_runner"), dict)
            else {}
        )
        cyc_us = _num(ll_v2.get("cycle_latency_us"))
        if cyc_us is None and isinstance(ll_doc, dict):
            cyc_us = _num(ll_doc.get("cycle_latency_us"))
        cyc_ms = round(max(0.0, cyc_us) / 1000.0, 4) if (cyc_us is not None and cyc_us >= 0.0) else 0.0
        s2a_p50 = cyc_ms
        s2a_p95 = cyc_ms
        s2a_latest = cyc_ms

    for stat_name, stat_val in (("p50", s2a_p50), ("p95", s2a_p95), ("latest", s2a_latest)):
        b.emit(
            "hl_quant_execution_signal_to_ack_ms",
            max(0.0, float(stat_val)),
            help_text="Execution signal-to-exchange-ACK latency in milliseconds (p50, p95, latest)",
            labels={"stat": stat_name},
        )

    # 3. hl_quant_alo_reject_cancel_ratio (real ALO reject ratio) & hl_quant_mm_quote_cancel_ratio
    total_rej = 0.0
    total_canc = 0.0
    total_att = 0.0
    for src_doc in (ledger_doc, exec_doc):
        r_i, c_i, att_i = _accumulate_alo_counts_from_doc(src_doc)
        total_rej += r_i
        total_canc += c_i
        total_att += att_i
    if audit_rows:
        a_rej = 0.0
        a_canc = 0.0
        a_placed = 0.0
        a_filled = 0.0
        for rec in audit_rows:
            a_rej += max(0.0, _num(rec.get("rejected_count")) or 0.0)
            a_canc += max(0.0, _num(rec.get("cancelled_count")) or _num(rec.get("canceled_count")) or 0.0)
            a_placed += max(0.0, _num(rec.get("placed_count")) or 0.0)
            a_filled += max(0.0, _num(rec.get("filled_count")) or 0.0)
        total_rej += a_rej
        total_canc += a_canc
        total_att += max(a_placed + a_rej, a_filled + a_rej + a_canc, a_rej + a_canc)
    elif isinstance(diagnostics.get("exec_orders_total"), dict):
        for st_map in diagnostics["exec_orders_total"].values():
            if not isinstance(st_map, dict):
                continue
            d_rej = max(0.0, _num(st_map.get("alo_rejected_cross")) or 0.0) + max(0.0, _num(st_map.get("rejected")) or 0.0)
            d_canc = (
                max(0.0, _num(st_map.get("canceled_stale")) or 0.0)
                + max(0.0, _num(st_map.get("cancelled")) or 0.0)
                + max(0.0, _num(st_map.get("canceled")) or 0.0)
            )
            d_sub = max(0.0, _num(st_map.get("submitted")) or 0.0)
            d_fill = max(0.0, _num(st_map.get("filled_full")) or 0.0) + max(0.0, _num(st_map.get("filled")) or 0.0)
            total_rej += d_rej
            total_canc += d_canc
            total_att += max(d_sub, d_fill + d_rej + d_canc, d_rej + d_canc)
    elif isinstance(overview.get("testnet_audit_recent"), list):
        r_rej = 0.0
        r_canc = 0.0
        r_placed = 0.0
        r_filled = 0.0
        for rec in overview["testnet_audit_recent"]:
            if not isinstance(rec, dict):
                continue
            r_rej += max(0.0, _num(rec.get("rejected_count")) or 0.0)
            r_canc += max(0.0, _num(rec.get("cancelled_count")) or _num(rec.get("canceled_count")) or 0.0)
            r_placed += max(0.0, _num(rec.get("placed_count")) or 0.0)
            r_filled += max(0.0, _num(rec.get("filled_count")) or 0.0)
        total_rej += r_rej
        total_canc += r_canc
        total_att += max(r_placed + r_rej, r_filled + r_rej + r_canc, r_rej + r_canc)
    if isinstance(mm_q_doc, dict):
        m_rej, m_canc, m_att = _accumulate_alo_counts_from_doc(mm_q_doc)
        if m_att > 0.0:
            total_rej += m_rej
            total_canc += m_canc
            total_att += m_att
        elif isinstance(mm_q_doc.get("summaries"), dict):
            for csum in mm_q_doc["summaries"].values():
                if isinstance(csum, dict):
                    cr, cc, ca = _accumulate_alo_counts_from_doc(csum)
                    total_rej += cr
                    total_canc += cc
                    total_att += ca

    alo_ratio: float | None = None
    for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
        if isinstance(cand_doc, dict):
            v = _num(cand_doc.get("alo_reject_ratio"))
            if v is not None:
                alo_ratio = round(max(0.0, min(1.0, v)), 6)
                break
    if alo_ratio is None:
        if total_att > 0.0:
            alo_ratio = round(max(0.0, min(1.0, total_rej / total_att)), 6)
        else:
            for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
                if isinstance(cand_doc, dict):
                    v = _num(cand_doc.get("alo_reject_cancel_ratio"))
                    if v is not None:
                        alo_ratio = round(max(0.0, min(1.0, v)), 6)
                        break
    if alo_ratio is None:
        alo_ratio = 0.0

    mm_cancel_ratio: float | None = None
    for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
        if isinstance(cand_doc, dict):
            v = _num(cand_doc.get("mm_quote_cancel_ratio"))
            if v is None:
                v = _num(cand_doc.get("quote_cancel_ratio"))
            if v is not None:
                mm_cancel_ratio = round(max(0.0, min(1.0, v)), 6)
                break
    if mm_cancel_ratio is None:
        mm_cancel_ratio = round(max(0.0, min(1.0, total_canc / total_att)), 6) if total_att > 0.0 else 0.0

    b.emit(
        "hl_quant_alo_reject_cancel_ratio",
        alo_ratio,
        help_text="Ratio [0, 1] of rejected ALO post-only orders across execution telemetry (excludes routine MM quote cancels)",
    )
    b.emit(
        "hl_quant_mm_quote_cancel_ratio",
        mm_cancel_ratio,
        help_text="Ratio [0, 1] of routine MM quote cancellations/refreshes across execution telemetry",
    )

    # 4. hl_quant_unified_portfolio_promotion_ready (1.0 if eligible_for_cutover else 0.0)
    up_shadow_doc: dict[str, Any] | None = None
    if root is not None:
        for rel_candidate in (
            ("hl_unified_portfolio", "state.json"),
            ("paper", "hl_unified_portfolio", "state.json"),
            ("hl_unified_portfolio_shadow", "latest.json"),
        ):
            up_shadow_doc = _read_optional_json(root.joinpath(*rel_candidate))
            if isinstance(up_shadow_doc, dict) and isinstance(up_shadow_doc.get("promotion_gate"), dict):
                break
    if up_shadow_doc is None and isinstance(overview.get("unified_portfolio_shadow"), dict):
        up_shadow_doc = overview["unified_portfolio_shadow"]
    if up_shadow_doc is None and isinstance(diagnostics.get("unified_portfolio_shadow"), dict):
        up_shadow_doc = diagnostics["unified_portfolio_shadow"]
    promo_gate = (
        up_shadow_doc.get("promotion_gate")
        if isinstance(up_shadow_doc, dict) and isinstance(up_shadow_doc.get("promotion_gate"), dict)
        else {}
    )
    promo_ready = 1.0 if promo_gate.get("eligible_for_cutover") is True else 0.0
    b.emit(
        "hl_quant_unified_portfolio_promotion_ready",
        promo_ready,
        help_text="1 if unified portfolio shadow promotion_gate.eligible_for_cutover is true else 0",
    )


def _obs_ms(payload: dict[str, Any] | None) -> float | None:
    if not isinstance(payload, dict):
        return None
    ms = _num(payload.get("observed_at_ms"))
    if ms is not None and ms > 0:
        return ms
    dt = _parse_utc_timestamp(payload.get("observed_at_utc"))
    return dt.timestamp() * 1000.0 if dt is not None else None


def _metamodel_position_gross(pos: dict[str, Any]) -> float:
    hl_w = abs(_num(pos.get("hl_weight")) or 0.0)
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_w = sum(abs(_num(v) or 0.0) for v in legs.values())
    else:
        cex_w = abs(_num(pos.get("cex_weight")) or 0.0)
    return hl_w + cex_w


class _PromBuilder:
    """Minimal Prometheus text-format builder.

    Samples are grouped per metric family (insertion-ordered) and rendered with a single
    ``# HELP``/``# TYPE`` header followed by all of that family's samples, so families are never
    interleaved even when call sites emit them coin-by-coin in loops. Duplicate label sets within
    a family are dropped (first sample wins) instead of producing an invalid exposition.
    """

    def __init__(self) -> None:
        self._families: dict[str, dict[str, Any]] = {}
        self.duplicates_dropped: int = 0

    def emit(
        self,
        name: str,
        value: Any,
        *,
        metric_type: str = "gauge",
        help_text: str = "",
        labels: dict[str, object] | None = None,
    ) -> None:
        num = float(value) if isinstance(value, bool) else _num(value)
        if num is None:
            return
        fam = self._families.get(name)
        if fam is None:
            fam = {"help": help_text, "type": metric_type, "samples": [], "seen": set()}
            self._families[name] = fam
        elif help_text and not fam["help"]:
            fam["help"] = help_text
        label_str = _fmt_labels(labels)
        if label_str in fam["seen"]:
            self.duplicates_dropped += 1
            return
        fam["seen"].add(label_str)
        fam["samples"].append(f"{name}{label_str} {_fmt_value(num)}")

    def emit_histogram(
        self,
        name: str,
        values: list[float],
        buckets: tuple[float, ...],
        *,
        help_text: str = "",
        labels: dict[str, object] | None = None,
    ) -> None:
        clean_vals = [float(v) for v in values if _num(v) is not None]
        if not clean_vals:
            return
        fam = self._families.get(name)
        if fam is None:
            fam = {"help": help_text, "type": "histogram", "samples": [], "seen": set()}
            self._families[name] = fam
        elif help_text and not fam["help"]:
            fam["help"] = help_text
        base_labels = dict(labels or {})
        base_key = _fmt_labels(base_labels)
        if base_key in fam["seen"]:
            self.duplicates_dropped += 1
            return
        fam["seen"].add(base_key)
        for le in buckets:
            cnt = sum(1 for v in clean_vals if v <= le)
            b_lbl = {**base_labels, "le": _fmt_value(le)}
            fam["samples"].append(f"{name}_bucket{_fmt_labels(b_lbl)} {cnt}")
        inf_lbl = {**base_labels, "le": "+Inf"}
        fam["samples"].append(f"{name}_bucket{_fmt_labels(inf_lbl)} {len(clean_vals)}")
        fam["samples"].append(f"{name}_sum{base_key} {_fmt_value(sum(clean_vals))}")
        fam["samples"].append(f"{name}_count{base_key} {len(clean_vals)}")

    def render(self) -> str:
        lines: list[str] = []
        for name, fam in self._families.items():
            if fam["help"]:
                lines.append(f"# HELP {name} {fam['help']}")
            lines.append(f"# TYPE {name} {fam['type']}")
            lines.extend(fam["samples"])
        return ("\n".join(lines) + "\n") if lines else ""


def _emit_strategy_row(
    b: _PromBuilder,
    *,
    strategy: str,
    category: str,
    mode: str,
    status_ok: bool,
    equity_usd: Any,
    starting_capital_usd: Any,
    return_pct: Any,
    net_return_pct: Any,
    net_pnl_usd: Any,
    funding_pnl_usd: Any,
    costs_usd: Any,
    live_apr_pct: Any,
    open_positions: Any,
    leverage: Any,
    max_dd_pct: Any,
    share_price: Any,
    sharpe_90d: Any = None,
    beta_btc: Any = None,
    current_dd_pct: Any = None,
) -> None:
    """Emit standardized unified strategy-leaderboard gauges sharing identical labels."""
    lbl = {"strategy": strategy, "category": category, "mode": mode}
    b.emit("hl_strategy_status_ok", status_ok, help_text="1 if strategy is healthy, 0 on kill-switch/guard", labels=lbl)
    b.emit("hl_strategy_equity_usd", equity_usd, help_text="Current strategy equity USD", labels=lbl)
    b.emit("hl_strategy_starting_capital_usd", starting_capital_usd, help_text="Initial strategy capital USD", labels=lbl)
    b.emit("hl_strategy_return_pct", return_pct, help_text="Cumulative gross return %", labels=lbl)
    b.emit("hl_strategy_net_return_pct", net_return_pct, help_text="Cumulative net HWM return %", labels=lbl)
    b.emit("hl_strategy_net_pnl_usd", net_pnl_usd, help_text="Cumulative net PnL USD", labels=lbl)
    b.emit("hl_strategy_funding_pnl_usd", funding_pnl_usd, help_text="Cumulative funding / yield PnL USD", labels=lbl)
    b.emit("hl_strategy_costs_usd", costs_usd, help_text="Cumulative trading fees and slippage USD", labels=lbl)
    b.emit("hl_strategy_live_apr_pct", live_apr_pct, help_text="Live weighted portfolio carry/yield APR %", labels=lbl)
    b.emit("hl_strategy_open_positions", open_positions, help_text="Currently open positions or pairs", labels=lbl)
    b.emit("hl_strategy_leverage", leverage, help_text="Current gross leverage multiple", labels=lbl)
    b.emit("hl_strategy_max_dd_pct", max_dd_pct, help_text="Maximum historical drawdown %", labels=lbl)
    if current_dd_pct is not None:
        b.emit(
            "hl_strategy_current_dd_pct",
            current_dd_pct,
            help_text="Current drawdown below the running share-price peak % (0 at a high-water mark)",
            labels=lbl,
        )
    b.emit("hl_strategy_share_price", share_price, help_text="Normalized NAV share price ($1.00 inception)", labels=lbl)
    if sharpe_90d is not None:
        b.emit("hl_strategy_sharpe_90d", sharpe_90d, help_text="Trailing 90D Sharpe ratio (>=5 calendar days)", labels=lbl)
    if beta_btc is not None:
        b.emit("hl_strategy_beta_btc", beta_btc, help_text="OLS beta against BTC daily simple returns", labels=lbl)


def render_prometheus_metrics(
    overview: dict[str, Any],
    *,
    analytics: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    v2_architecture: dict[str, Any] | None = None,
    data_root: Path | str | None = None,
    now_utc: datetime | None = None,
    include_v2_architecture: bool = True,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Render full ``/api/v1/overview`` (+ optional ``/api/v1/analytics`` & diagnostics) as Prometheus exposition text."""
    now = now_utc or datetime.now(tz=timezone.utc)
    b = _PromBuilder()

    build = overview.get("build_info") or {}
    if isinstance(build, dict):
        b.emit(
            "hl_build_info",
            1.0,
            help_text="Build metadata for hl-backend",
            labels={
                "service": build.get("service", "hl-backend"),
                "sha": str(build.get("sha", "dev"))[:12],
            },
        )

    # 1. Worker scheduler health & jobs
    ws = overview.get("worker_status")
    testnet_frozen_disabled = False
    job_enabled_map: dict[str, bool] = {}
    if isinstance(ws, dict):
        raw_planes = ws.get("planes")
        plane_items = (
            [(str(pk), pv) for pk, pv in sorted(raw_planes.items()) if isinstance(pv, dict)]
            if isinstance(raw_planes, dict)
            else []
        )
        if plane_items:
            plane_ages: list[float] = []
            any_plane_missing_hb = False
            for plane_name, pmeta in plane_items:
                p_hb_dt = _parse_utc_timestamp(pmeta.get("heartbeat_utc"))
                p_sha = str(pmeta.get("build_sha") or ws.get("build_sha") or "dev")[:12]
                b.emit(
                    "hl_worker_build_info",
                    1.0,
                    help_text="Build metadata for hl-worker plane",
                    labels={"plane": plane_name, "sha": p_sha},
                )
                if p_hb_dt is not None:
                    p_age = max(0.0, (now - p_hb_dt).total_seconds())
                    plane_ages.append(p_age)
                    b.emit(
                        "hl_worker_plane_heartbeat_age_seconds",
                        p_age,
                        help_text="Seconds since last hl-worker plane heartbeat",
                        labels={"plane": plane_name},
                    )
                    b.emit(
                        "hl_worker_plane_up",
                        1.0 if p_age <= 300.0 else 0.0,
                        help_text="1 if hl-worker plane heartbeat <= 300s",
                        labels={"plane": plane_name},
                    )
                else:
                    any_plane_missing_hb = True
                    b.emit(
                        "hl_worker_plane_up",
                        0.0,
                        help_text="1 if hl-worker plane heartbeat <= 300s",
                        labels={"plane": plane_name},
                    )
            if plane_ages:
                agg_hb_age = max(plane_ages)
                b.emit(
                    "hl_worker_heartbeat_age_seconds",
                    agg_hb_age,
                    help_text="Seconds since last hl-worker heartbeat (worst plane when multi-plane)",
                )
                b.emit(
                    "hl_worker_up",
                    0.0 if any_plane_missing_hb else (1.0 if agg_hb_age <= 300.0 else 0.0),
                    help_text="1 if hl-worker heartbeat <= 300s across all active planes",
                )
            else:
                b.emit("hl_worker_up", 0.0, help_text="1 if hl-worker heartbeat <= 300s across all active planes")
        else:
            eff_plane = str(ws.get("plane") or "all").strip().lower() or "all"
            w_sha = str(ws.get("build_sha") or "dev")[:12]
            b.emit(
                "hl_worker_build_info",
                1.0,
                help_text="Build metadata for hl-worker plane",
                labels={"plane": eff_plane, "sha": w_sha},
            )
            hb_dt = _parse_utc_timestamp(ws.get("heartbeat_utc"))
            if hb_dt is not None:
                hb_age = max(0.0, (now - hb_dt).total_seconds())
                b.emit("hl_worker_heartbeat_age_seconds", hb_age, help_text="Seconds since last hl-worker heartbeat")
                b.emit("hl_worker_up", 1.0 if hb_age <= 300.0 else 0.0, help_text="1 if hl-worker heartbeat <= 300s")
                b.emit(
                    "hl_worker_plane_heartbeat_age_seconds",
                    hb_age,
                    help_text="Seconds since last hl-worker plane heartbeat",
                    labels={"plane": eff_plane},
                )
                b.emit(
                    "hl_worker_plane_up",
                    1.0 if hb_age <= 300.0 else 0.0,
                    help_text="1 if hl-worker plane heartbeat <= 300s",
                    labels={"plane": eff_plane},
                )
            else:
                b.emit("hl_worker_up", 0.0, help_text="1 if hl-worker heartbeat <= 300s")
                b.emit(
                    "hl_worker_plane_up",
                    0.0,
                    help_text="1 if hl-worker plane heartbeat <= 300s",
                    labels={"plane": eff_plane},
                )
        b.emit("hl_worker_telegram_enabled", bool(ws.get("telegram_enabled")), help_text="1 if worker Telegram alerts enabled")
        testnet_exec_enabled = bool(ws.get("testnet_execution_enabled"))
        b.emit(
            "hl_worker_testnet_execution_enabled",
            testnet_exec_enabled,
            help_text="1 if live Testnet ALO execution enabled in worker",
        )
        jobs = [j for j in (ws.get("jobs") or []) if isinstance(j, dict) and j.get("name")]
        for j in jobs:
            jn = str(j["name"])
            job_enabled_map[jn] = bool(j.get("enabled", True)) and str(j.get("state") or "").strip().lower() != "disabled"
        if not testnet_exec_enabled:
            probe_job = next((j for j in jobs if str(j.get("name") or "") == "testnet_risk_probe"), None)
            if probe_job is None or not bool(probe_job.get("enabled")):
                testnet_frozen_disabled = True
        enabled_jobs = [j for j in jobs if bool(j.get("enabled"))]
        healthy_jobs = [
            j for j in enabled_jobs if str(j.get("state") or "idle") not in {"failed", "interrupted"}
        ]
        b.emit("hl_worker_jobs_configured", len(jobs), help_text="Configured scheduled worker jobs")
        raw_flock_skips = _num(ws.get("flock_skips_total"))
        if raw_flock_skips is None and plane_items:
            raw_flock_skips = sum(
                max(0.0, _num(pmeta.get("flock_skips_total")) or 0.0)
                for _, pmeta in plane_items
            )
        b.emit(
            "hl_scheduler_flock_skips_total",
            max(0.0, raw_flock_skips if raw_flock_skips is not None else 0.0),
            metric_type="counter",
            help_text="Cumulative scheduler job skips caused by busy cross-process flock locks",
        )
        if enabled_jobs:
            b.emit(
                "hl_worker_jobs_healthy_ratio",
                round(len(healthy_jobs) / len(enabled_jobs), 4),
                help_text="Fraction of enabled worker jobs not in failed or interrupted state",
            )
        for job in jobs:
            jname = str(job["name"])
            state = str(job.get("state") or "idle")
            # `job` is the Prometheus target label (renamed to `exported_job` on scrape); use `worker_job` only.
            lbl = {"worker_job": jname}
            b.emit("hl_worker_job_enabled", bool(job.get("enabled")), help_text="1 if job is enabled", labels=lbl)
            job_ok = state == "ok" or (
                state == "running" and int(job.get("runs_ok") or 0) > 0 and not job.get("last_error")
            )
            b.emit("hl_worker_job_ok", job_ok, help_text="1 if job last state is ok", labels=lbl)
            b.emit("hl_worker_job_failed", state == "failed", help_text="1 if job last state is failed", labels=lbl)
            b.emit("hl_worker_job_interrupted", state == "interrupted", help_text="1 if job last state is interrupted", labels=lbl)
            b.emit(
                "hl_worker_job_runs_ok_total",
                job.get("runs_ok"),
                metric_type="counter",
                help_text="Cumulative successful runs per job",
                labels=lbl,
            )
            b.emit(
                "hl_worker_job_runs_failed_total",
                job.get("runs_failed"),
                metric_type="counter",
                help_text="Cumulative failed runs per job",
                labels=lbl,
            )
            b.emit(
                "hl_worker_job_last_duration_seconds",
                job.get("last_duration_s"),
                help_text="Last run duration in seconds",
                labels=lbl,
            )
            from hl_quant.diagnostics.doctor import compute_job_phase_sla

            freshness_map = overview.get("artifact_freshness") if isinstance(overview.get("artifact_freshness"), dict) else None
            phase_sla = compute_job_phase_sla(job, freshness=freshness_map, now_utc=now)
            if phase_sla.get("phase_lag_sec") is not None:
                b.emit(
                    "hl_worker_job_phase_lag_seconds",
                    phase_sla["phase_lag_sec"],
                    help_text="Worker job execution phase lag in seconds relative to its target market cron window",
                    labels=lbl,
                )

    # 2. Artifact freshness
    _artifact_producer_jobs: dict[str, tuple[str, ...]] = {
        "metamodel_paper": ("metamodel_paper",),
        "reconciliation": ("testnet_reconciliation",),
        "circuit_breaker": ("testnet_risk_probe", "testnet_reconciliation"),
        "testnet_risk": ("testnet_risk_probe",),
        "testnet_attribution": ("testnet_attribution",),
        "testnet_audit": ("testnet_executor",),
    }
    freshness = overview.get("artifact_freshness")
    if isinstance(freshness, dict):
        for key, info in freshness.items():
            if not isinstance(info, dict):
                continue
            lbl = {"artifact": key}
            if bool(info.get("disabled")) or info.get("enabled") is False:
                art_enabled = False
            elif key in _artifact_producer_jobs:
                present_producers = [p for p in _artifact_producer_jobs[key] if p in job_enabled_map]
                art_enabled = any(job_enabled_map[p] for p in present_producers) if present_producers else True
            elif key in job_enabled_map:
                art_enabled = job_enabled_map[key]
            else:
                art_enabled = True
            b.emit("hl_artifact_exists", bool(info.get("exists")), help_text="1 if telemetry artifact exists", labels=lbl)
            b.emit("hl_artifact_age_minutes", info.get("age_minutes"), help_text="Artifact age in minutes", labels=lbl)
            b.emit(
                "hl_artifact_enabled",
                1.0 if art_enabled else 0.0,
                help_text="1 if telemetry artifact producer job is enabled, 0 if disabled",
                labels=lbl,
            )

    # 3. Testnet ALO execution & post-trade attribution (+ per-coin risk)
    attr = overview.get("attribution")
    testnet_last_ok = True
    if isinstance(attr, dict):
        b.emit("hl_testnet_equity_usd", attr.get("equity_usd"), help_text="Live Testnet Unified Account equity USD")
        b.emit("hl_testnet_perps_equity_usd", attr.get("perps_equity_usd"), help_text="Testnet Perps sub-account value USD")
        b.emit("hl_testnet_net_pnl_usd", attr.get("net_attributed_pnl_usd"), help_text="Net attributed Testnet PnL USD")
        b.emit("hl_testnet_realized_pnl_usd", attr.get("realized_price_pnl_usd"), help_text="Realized price PnL USD")
        b.emit("hl_testnet_unrealized_pnl_usd", attr.get("unrealized_price_pnl_usd"), help_text="Unrealized price PnL USD")
        b.emit("hl_testnet_funding_pnl_usd", attr.get("funding_pnl_usd"), help_text="Cumulative Testnet funding PnL USD")
        b.emit("hl_testnet_fees_usd", attr.get("fees_usd"), help_text="Cumulative Testnet fees USD")
        b.emit("hl_testnet_open_positions", attr.get("open_positions_count"), help_text="Open Testnet perp positions")
        # Hyperliquid `userFills` is a rolling <=2,000-fill window, so count/volume can decrease as old fills age out -> gauge.
        b.emit("hl_testnet_total_fills", attr.get("total_fills"), help_text="Tracked Testnet fills in active userFills window")
        b.emit("hl_testnet_volume_usd", attr.get("total_volume_usd"), help_text="Tracked Testnet fill volume USD in active userFills window")
        b.emit("hl_testnet_perps_withdrawable_usd", attr.get("withdrawable_usd"), help_text="Testnet account withdrawable USDC")
        b.emit("hl_testnet_maker_share_pct", attr.get("maker_volume_share_pct"), help_text="Maker volume share percentage")
        b.emit("hl_testnet_alo_fill_rate_pct", attr.get("real_alo_fill_rate_pct"), help_text="Real ALO post-only fill rate percentage")
        b.emit("hl_testnet_effective_fee_bps", attr.get("effective_fee_bps"), help_text="Effective fee in bps")
        b.emit("hl_testnet_vw_markout_bps", attr.get("vw_markout_bps"), help_text="Volume-weighted markout in bps")
        b.emit("hl_testnet_min_liq_distance_pct", attr.get("min_liq_distance_pct"), help_text="Minimum liquidation distance percentage")
        b.emit("hl_testnet_api_reqs_per_usd_vol", attr.get("api_reqs_per_usd_vol"), help_text="API requests per USD volume")
        b.emit("hl_testnet_liq_warnings", len(attr.get("liq_warnings") or []), help_text="Active liquidation warnings")
        b.emit("hl_testnet_adl_warnings", len(attr.get("adl_warnings") or []), help_text="Active ADL rank warnings")

        for crow in attr.get("per_coin") or []:
            if not isinstance(crow, dict) or not crow.get("coin"):
                continue
            if abs(_num(crow.get("position_sz")) or 0.0) <= 1e-12 and (_num(crow.get("position_usd")) or 0.0) <= 0.0:
                continue
            clbl = {"coin": str(crow["coin"]), "leverage_mode": str(crow.get("leverage_mode") or "cross")}
            b.emit("hl_testnet_position_usd", crow.get("position_usd"), help_text="Testnet open position notional USD", labels=clbl)
            b.emit("hl_testnet_position_net_pnl_usd", crow.get("net_pnl_usd"), help_text="Testnet per-coin net PnL USD", labels=clbl)
            b.emit("hl_testnet_position_liq_distance_pct", crow.get("liq_distance_pct"), help_text="Testnet per-coin liquidation distance %", labels=clbl)
            b.emit("hl_testnet_position_adl_rank", crow.get("adl_rank_score"), help_text="Testnet per-coin ADL rank score", labels=clbl)
            b.emit("hl_testnet_position_maker_share_pct", crow.get("maker_share_pct"), help_text="Testnet per-coin maker fill share %", labels=clbl)

    testnet_hwm_val: float | None = None
    audit_recent = overview.get("testnet_audit_recent")
    if isinstance(audit_recent, list) and audit_recent:
        dict_audits = [rec for rec in audit_recent if isinstance(rec, dict)]
        latest_audit = (
            next((rec for rec in dict_audits if str(rec.get("mode") or "") != "dry_run"), dict_audits[0])
            if dict_audits
            else None
        )
        if isinstance(latest_audit, dict):
            raw_status = str(latest_audit.get("status") or "")
            testnet_last_ok = raw_status == "ok"
            testnet_hwm_val = _num(latest_audit.get("high_water_mark_usd"))
            if not testnet_last_ok and raw_status == "kill_switch_triggered":
                viols = [str(v) for v in (latest_audit.get("violations") or [])]
                only_missing_quote = bool(viols) and all(v.startswith("missing_quote:") for v in viols)
                derisk_mode = str(latest_audit.get("derisk_mode") or "")
                risk_snap = overview.get("testnet_risk")
                audit_ms = _num(latest_audit.get("ts_ms")) or 0.0
                probe_ms = _obs_ms(risk_snap) if isinstance(risk_snap, dict) else None
                if (
                    only_missing_quote
                    and derisk_mode == "orphan_unwind_only"
                    and isinstance(risk_snap, dict)
                    and probe_ms is not None
                    and probe_ms > audit_ms
                    and int(_num(risk_snap.get("unknown_books")) or 0) == 0
                    and int(_num(risk_snap.get("unmanaged_orphan_positions")) or 0) == 0
                    and (_num(risk_snap.get("drawdown_pct")) or 0.0)
                    < (
                        _num(risk_snap.get("kill_switch_drawdown_pct"))
                        if _num(risk_snap.get("kill_switch_drawdown_pct")) is not None
                        else 5.0
                    )
                ):
                    testnet_last_ok = True
                elif (
                    derisk_mode == "flatten"
                    # A capital-floor flatten stays latched across HWM re-anchors (operator re-arm).
                    and not any(v.startswith("capital_floor") for v in viols)
                    and isinstance(risk_snap, dict)
                    and probe_ms is not None
                    and probe_ms > audit_ms
                    and _num(risk_snap.get("gross_leverage")) is not None
                    and (_num(risk_snap.get("gross_leverage")) or 0.0) <= 0.01
                    and int(_num(risk_snap.get("unmanaged_orphan_positions")) or 0) == 0
                    and (_num(risk_snap.get("drawdown_pct")) or 0.0)
                    < (
                        _num(risk_snap.get("kill_switch_drawdown_pct"))
                        if _num(risk_snap.get("kill_switch_drawdown_pct")) is not None
                        else 5.0
                    )
                    and (
                        (_num(risk_snap.get("hwm_reanchored_at_ms")) or 0.0) > audit_ms
                        or (
                            _num(risk_snap.get("high_water_mark_usd")) is not None
                            and testnet_hwm_val is not None
                            and (_num(risk_snap.get("high_water_mark_usd")) or 0.0) < testnet_hwm_val - 1e-6
                        )
                    )
                ):
                    testnet_last_ok = True
                    testnet_hwm_val = _num(risk_snap.get("high_water_mark_usd")) or testnet_hwm_val
            b.emit("hl_testnet_hwm_usd", testnet_hwm_val, help_text="Testnet equity high-water mark USD")
            b.emit(
                "hl_testnet_last_cycle_ok",
                testnet_last_ok,
                help_text="1 if latest Testnet rebalance cycle succeeded",
            )
            b.emit("hl_testnet_last_cycle_placed", latest_audit.get("placed_count"), help_text="ALO orders placed in latest cycle")
            b.emit(
                "hl_testnet_last_cycle_skipped_unquoted",
                len(latest_audit.get("skipped_unquoted_coins") or []),
                help_text="Unquoted Testnet coins skipped in latest cycle",
            )
            orphans = latest_audit.get("orphan_positions")
            if isinstance(orphans, dict):
                b.emit(
                    "hl_testnet_orphan_positions",
                    len(orphans),
                    help_text="Open Testnet positions currently unquoted and unmanaged",
                )

    # 3b. Read-only 15m live Testnet risk probe (equity vs HWM, orphans, mark-vs-oracle)
    risk = overview.get("testnet_risk")
    if isinstance(risk, dict):
        b.emit("hl_testnet_live_equity_usd", risk.get("equity_usd"), help_text="Live Testnet equity USD from 15m risk probe")
        b.emit("hl_testnet_live_free_margin_usd", risk.get("free_margin_usd"), help_text="Live Testnet free margin USD from 15m risk probe")
        b.emit("hl_testnet_drawdown_pct", risk.get("drawdown_pct"), help_text="Live Testnet drawdown below equity HWM, percent")
        b.emit(
            "hl_testnet_drawdown_headroom_pct",
            risk.get("drawdown_headroom_pct"),
            help_text="Percentage points left before the executor drawdown kill-switch",
        )
        b.emit("hl_testnet_gross_leverage", risk.get("gross_leverage"), help_text="Live Testnet gross notional / equity")
        b.emit("hl_testnet_live_open_positions", risk.get("open_positions"), help_text="Live Testnet open perp positions")
        b.emit(
            "hl_testnet_unrealized_pnl_mark_usd",
            risk.get("unrealized_pnl_mark_usd"),
            help_text="Live Testnet unrealized PnL at exchange mark price USD",
        )
        b.emit(
            "hl_testnet_unrealized_pnl_oracle_usd",
            risk.get("unrealized_pnl_oracle_usd"),
            help_text="Live Testnet unrealized PnL re-priced at oracle USD",
        )
        b.emit(
            "hl_testnet_mark_oracle_pnl_gap_pct",
            risk.get("mark_oracle_pnl_gap_pct"),
            help_text="Abs(mark uPnL - oracle uPnL) as percent of Testnet equity",
        )
        b.emit(
            "hl_testnet_mark_oracle_max_dev_pct",
            risk.get("max_mark_oracle_dev_pct"),
            help_text="Largest signed mark/oracle - 1 deviation across open Testnet positions, percent",
        )
        r_orphans = risk.get("orphan_positions")
        if isinstance(r_orphans, dict):
            b.emit(
                "hl_testnet_live_orphan_positions",
                len(r_orphans),
                help_text="Live Testnet positions without a two-sided book (unmanageable by ALO planner)",
            )
            unmanaged = _num(risk.get("unmanaged_orphan_positions"))
            b.emit(
                "hl_testnet_unmanaged_orphan_positions",
                int(unmanaged) if unmanaged is not None else len(r_orphans),
                help_text="Non-dust live Testnet orphan positions not retained in target weights and without a resting unwind order",
            )
        b.emit("hl_testnet_live_orphan_notional_usd", risk.get("orphan_notional_usd"), help_text="Gross USD notional of live Testnet orphan positions")
        b.emit(
            "hl_testnet_live_orphan_unrealized_pnl_usd",
            risk.get("orphan_unrealized_pnl_usd"),
            help_text="Mark-based unrealized PnL of live Testnet orphan positions USD",
        )
        b.emit(
            "hl_testnet_peak_equity_usd",
            risk.get("peak_equity_usd"),
            help_text="All-time flow-adjusted Testnet peak equity USD (never re-anchored)",
        )
        b.emit(
            "hl_testnet_drawdown_from_peak_pct",
            risk.get("drawdown_from_peak_pct"),
            help_text="Live Testnet drawdown below the all-time peak equity, percent",
        )
        b.emit(
            "hl_testnet_max_drawdown_pct",
            risk.get("max_drawdown_pct"),
            help_text="All-time maximum Testnet drawdown below peak equity, percent (survives HWM re-anchors)",
        )
        b.emit(
            "hl_testnet_capital_loss_pct",
            risk.get("capital_loss_pct"),
            help_text="Live Testnet loss versus net deposited capital, percent",
        )
        b.emit(
            "hl_testnet_capital_floor_headroom_pct",
            risk.get("capital_floor_headroom_pct"),
            help_text="Percentage points left before the executor capital-floor kill-switch",
        )
        obs_ms = _num(risk.get("observed_at_ms"))
        if obs_ms is not None and obs_ms > 0:
            b.emit("hl_testnet_risk_observed_ts_seconds", obs_ms / 1000.0, help_text="Unix time of the latest Testnet risk probe")
        for crow in risk.get("per_coin") or []:
            if not isinstance(crow, dict) or not crow.get("coin"):
                continue
            rl = {"coin": str(crow["coin"]), "book": str(crow.get("book") or "unknown")}
            b.emit("hl_testnet_live_position_usd", crow.get("notional_usd"), help_text="Live Testnet signed position notional USD", labels=rl)
            b.emit(
                "hl_testnet_live_position_upnl_mark_usd",
                crow.get("unrealized_pnl_mark_usd"),
                help_text="Live Testnet per-coin unrealized PnL at mark USD",
                labels=rl,
            )
            b.emit(
                "hl_testnet_live_position_upnl_oracle_usd",
                crow.get("unrealized_pnl_oracle_usd"),
                help_text="Live Testnet per-coin unrealized PnL at oracle USD",
                labels=rl,
            )
            b.emit(
                "hl_testnet_live_position_mark_oracle_dev_pct",
                crow.get("mark_oracle_dev_pct"),
                help_text="Live Testnet per-coin mark/oracle - 1 deviation, percent",
                labels=rl,
            )
            b.emit("hl_testnet_live_position_orphan", bool(crow.get("orphan")), help_text="1 if the live Testnet position is an orphan", labels=rl)

    # 4. HIP-3 Split-Margin Paper Ledger & Persistence
    hp = overview.get("hip3_paper")
    if isinstance(hp, dict):
        b.emit("hl_hip3_paper_equity_usd", hp.get("equity_usd"), help_text="HIP-3 split-margin paper equity USD")
        b.emit("hl_hip3_paper_return_pct", hp.get("return_pct"), help_text="HIP-3 paper cumulative return percentage")
        b.emit("hl_hip3_paper_margin_locked_usd", hp.get("margin_locked_usd"), help_text="HIP-3 independent split-margin locked USD")
        b.emit(
            "hl_hip3_paper_margin_utilization_pct",
            hp.get("margin_utilization_pct"),
            help_text="HIP-3 split-margin utilization percentage",
        )
        b.emit("hl_hip3_paper_funding_usd", hp.get("cum_funding_usd"), help_text="HIP-3 cumulative paper funding PnL USD")
        b.emit("hl_hip3_paper_basis_mtm_usd", hp.get("cum_basis_mtm_usd"), help_text="HIP-3 cumulative paper basis MTM USD")
        b.emit("hl_hip3_paper_costs_usd", hp.get("cum_costs_usd"), help_text="HIP-3 cumulative paper fees & slippage USD")
        positions = hp.get("positions") or {}
        if isinstance(positions, dict):
            b.emit("hl_hip3_paper_open_pairs", len(positions), help_text="Active HIP-3 paper pairs")
            hp_pair_aprs = [
                _num(p.get("live_spread_apr_pct"))
                for p in positions.values()
                if isinstance(p, dict) and _num(p.get("live_spread_apr_pct")) is not None
            ]
            b.emit(
                "hl_hip3_paper_avg_pair_apr_pct",
                round(sum(x for x in hp_pair_aprs if x is not None) / len(hp_pair_aprs), 2) if hp_pair_aprs else 0.0,
                help_text="Unweighted average live spread APR % across open HIP-3 pairs",
            )
            for sym, pos in positions.items():
                if not isinstance(pos, dict):
                    continue
                plbl = {
                    "symbol": sym,
                    "short_dex": pos.get("short_dex", ""),
                    "long_dex": pos.get("long_dex", ""),
                    "margin_mode": pos.get("margin_mode", "cross"),
                }
                b.emit("hl_hip3_paper_pair_live_apr_pct", pos.get("live_spread_apr_pct"), help_text="Live HIP-3 pair spread APR %", labels=plbl)
                b.emit("hl_hip3_paper_pair_oracle_div_bps", pos.get("live_oracle_div_bps"), help_text="Live HIP-3 pair oracle divergence bps", labels=plbl)
                b.emit("hl_hip3_paper_pair_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Live HIP-3 pair net PnL USD", labels=plbl)
                b.emit("hl_hip3_paper_pair_notional_usd", pos.get("leg_notional_usd"), help_text="Live HIP-3 pair per-leg notional USD", labels=plbl)
        b.emit(
            "hl_hip3_paper_closed_pairs_total",
            hp.get("closed_pairs_count"),
            metric_type="counter",
            help_text="Closed HIP-3 paper pairs",
        )
        b.emit(
            "hl_hip3_paper_payback_achieved_total",
            hp.get("payback_achieved_count"),
            metric_type="counter",
            help_text="Closed HIP-3 pairs that achieved entry fee payback",
        )

    hip3_snap = overview.get("hip3")
    if isinstance(hip3_snap, dict):
        b.emit("hl_hip3_day_volume_usd", hip3_snap.get("total_hip3_day_vol_usd"), help_text="Total 24h volume across HIP-3 builders USD")
        b.emit("hl_hip3_active_markets", hip3_snap.get("active_markets_count"), help_text="Active HIP-3 builder markets")

    fh = overview.get("frontier_history")
    hlp_apr_val: float | None = None
    if isinstance(fh, dict):
        hlp_apr_val = _num(fh.get("hlp_apr_pct"))
        b.emit("hl_hlp_apr_pct", hlp_apr_val, help_text="HLP Vault benchmark APR %")
        best_ys = fh.get("best_yield_strategy")
        if isinstance(best_ys, dict):
            b.emit("hl_yield_stack_best_net_apr_pct", best_ys.get("net_apr_pct"), help_text="Best composable HyperEVM yield stack net APR %")
        for row in (fh.get("hip3_persistence") or [])[:10]:
            if not isinstance(row, dict) or not row.get("base_symbol"):
                continue
            rlbl = {"symbol": row["base_symbol"]}
            b.emit("hl_hip3_persistence_clean_streak", row.get("clean_streak"), help_text="Consecutive clean HIP-3 ticks", labels=rlbl)
            b.emit("hl_hip3_persistence_latest_apr_pct", row.get("latest_apr_pct"), help_text="Latest HIP-3 cross-builder APR %", labels=rlbl)
            b.emit(
                "hl_hip3_persistence_oracle_div_bps",
                row.get("median_oracle_div_bps"),
                help_text="Median HIP-3 builder oracle divergence bps",
                labels=rlbl,
            )

    # 5. Cross-DEX Paper v2 & 5-DEX Scanner
    cdp = overview.get("cross_dex_paper")
    if isinstance(cdp, dict):
        b.emit("hl_cross_dex_paper_equity_usd", cdp.get("equity_usd"), help_text="Cross-DEX Paper v2 equity USD")
        b.emit("hl_cross_dex_paper_funding_usd", cdp.get("cum_funding_usd"), help_text="Cross-DEX cumulative funding PnL USD")
        b.emit("hl_cross_dex_paper_basis_mtm_usd", cdp.get("cum_basis_mtm_usd"), help_text="Cross-DEX cumulative basis MTM USD")
        b.emit("hl_cross_dex_paper_costs_usd", cdp.get("cum_costs_usd"), help_text="Cross-DEX cumulative fees & slippage USD")
        cpos = cdp.get("positions") or {}
        if isinstance(cpos, dict):
            b.emit("hl_cross_dex_paper_open_pairs", len(cpos), help_text="Active Cross-DEX paper pairs")
            cd_pair_aprs = [
                _num(p.get("live_spread_apr_pct"))
                for p in cpos.values()
                if isinstance(p, dict) and _num(p.get("live_spread_apr_pct")) is not None
            ]
            b.emit(
                "hl_cross_dex_paper_avg_pair_apr_pct",
                round(sum(x for x in cd_pair_aprs if x is not None) / len(cd_pair_aprs), 2) if cd_pair_aprs else 0.0,
                help_text="Unweighted average live spread APR % across open Cross-DEX pairs",
            )
            for coin, pos in cpos.items():
                if not isinstance(pos, dict):
                    continue
                clbl = {"coin": coin, "other_dex": pos.get("other_dex", "lighter")}
                b.emit("hl_cross_dex_paper_pair_live_apr_pct", pos.get("live_spread_apr_pct"), help_text="Live Cross-DEX pair spread APR %", labels=clbl)
                b.emit("hl_cross_dex_paper_pair_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Live Cross-DEX pair net PnL USD", labels=clbl)
                b.emit("hl_cross_dex_paper_pair_notional_usd", pos.get("leg_notional_usd"), help_text="Live Cross-DEX pair leg notional USD", labels=clbl)
        b.emit(
            "hl_cross_dex_paper_closed_pairs_total",
            cdp.get("closed_pairs_count"),
            metric_type="counter",
            help_text="Closed Cross-DEX paper pairs",
        )

    cxdp = overview.get("cex_dex_paper")
    if isinstance(cxdp, dict):
        b.emit("hl_cex_dex_paper_equity_usd", cxdp.get("equity_usd"), help_text="CEXxDEX Multi-Venue Paper equity USD")
        b.emit("hl_cex_dex_paper_funding_usd", cxdp.get("cum_funding_usd"), help_text="CEXxDEX cumulative funding PnL USD")
        b.emit("hl_cex_dex_paper_costs_usd", cxdp.get("cum_costs_usd"), help_text="CEXxDEX cumulative fees & slippage USD")
        cxpos = cxdp.get("positions") or {}
        if isinstance(cxpos, dict):
            b.emit("hl_cex_dex_paper_open_pairs", len(cxpos), help_text="Active CEXxDEX paper pairs")

    sap = overview.get("stat_arb_paper")
    if isinstance(sap, dict):
        b.emit("hl_stat_arb_paper_equity_usd", sap.get("equity_usd"), help_text="Zero-Beta Stat-Arb Paper equity USD")
        b.emit("hl_stat_arb_paper_pnl_usd", sap.get("cum_pair_pnl_usd"), help_text="Stat-Arb cumulative pair PnL USD")
        sapos = sap.get("positions") or {}
        if isinstance(sapos, dict):
            b.emit("hl_stat_arb_paper_open_pairs", len(sapos), help_text="Active Stat-Arb paper pairs")

    hh = overview.get("hlp_hedge")
    if isinstance(hh, dict):
        b.emit("hl_hlp_net_directional_pct", hh.get("hlp_net_directional_pct"), help_text="HLP vault net directional exposure %")

    rec = overview.get("reconciliation")
    rec_ok = 1.0 if (not isinstance(rec, dict) or rec.get("ok") is not False) else 0.0
    rec_drift = _num(rec.get("total_pos_drift_usd")) if isinstance(rec, dict) else 0.0
    b.emit("hl_reconciliation_ok", rec_ok, help_text="1 if local ledger matches exchange clearinghouse within tolerance else 0")
    b.emit("hl_reconciliation_drift_usd", rec_drift if rec_drift is not None else 0.0, help_text="Total absolute position drift USD vs exchange")

    cd_all = overview.get("cross_dex_all")
    if isinstance(cd_all, list) and cd_all:
        aprs = [_num(r.get("spread_apr_pct")) for r in cd_all if isinstance(r, dict)]
        valid_aprs = [x for x in aprs if x is not None]
        b.emit("hl_cross_dex_scan_opportunities_count", len(cd_all), help_text="Top 5-DEX scan opportunities count")
        if valid_aprs:
            b.emit("hl_cross_dex_scan_top_apr_pct", max(valid_aprs), help_text="Top 5-DEX live funding spread APR %")

    # 6. Metamodel Observation Paper (5 bps)
    paper = overview.get("paper")
    mm_job = next(
        (j for j in ((ws.get("jobs") or []) if isinstance(ws, dict) else []) if isinstance(j, dict) and str(j.get("name") or "") == "metamodel_paper"),
        None,
    )
    mm_fresh = freshness.get("metamodel_paper") if isinstance(freshness, dict) and isinstance(freshness.get("metamodel_paper"), dict) else {}
    metamodel_disabled = bool(
        (isinstance(paper, dict) and paper.get("disabled") is True)
        or (mm_fresh.get("disabled") is True)
        or (
            isinstance(mm_job, dict)
            and (mm_job.get("enabled") is False or str(mm_job.get("state") or "").strip().lower() == "disabled")
        )
    )
    if isinstance(paper, dict):
        b.emit("hl_metamodel_paper_equity_usd", paper.get("equity_usd"), help_text="Metamodel observation paper equity USD (5 bps)")
        b.emit("hl_metamodel_paper_return_pct", paper.get("return_pct"), help_text="Metamodel observation paper return %")
        b.emit(
            "hl_metamodel_paper_active_positions",
            0 if metamodel_disabled else paper.get("active_positions"),
            help_text="Active metamodel paper positions",
        )
        b.emit("hl_metamodel_paper_ticks_total", paper.get("ticks"), metric_type="counter", help_text="Total metamodel paper ticks")
        if _num(paper.get("nav_guard_triggers")) is not None:
            b.emit(
                "hl_metamodel_nav_guard_triggers_total",
                paper.get("nav_guard_triggers"),
                metric_type="counter",
                help_text="Metamodel paper bounded NAV sanity guard triggers",
            )

    # 7. On-Chain Events (H2/H4/H5/H6), HLP Vault, Boros Fixed Funding & HyperEVM Chain 999
    ev = overview.get("onchain_events")
    hlp_tvl_val: float | None = None
    if isinstance(ev, dict):
        hlp_tvl_val = _num(ev.get("hlp_tvl_usd"))
        b.emit("hl_hlp_tvl_usd", hlp_tvl_val, help_text="HLP Vault TVL USD")
        mm_pnl = ev.get("hlp_mm_pnl")
        if isinstance(mm_pnl, dict):
            b.emit("hl_hlp_cum_pnl_usd", mm_pnl.get("hlp_cum_pnl_usd"), help_text="Deposit-clean HLP cumulative all-time PnL USD")
            b.emit("hl_hlp_pnl_delta_usd", mm_pnl.get("hlp_pnl_delta_usd"), help_text="HLP PnL delta since previous 15m tick USD")
        alerts_cnt = ev.get("alerts_count")
        if isinstance(alerts_cnt, dict):
            for hyp, cnt in alerts_cnt.items():
                b.emit("hl_onchain_alerts_active", cnt, help_text="Active on-chain alerts by hypothesis", labels={"hypothesis": hyp})
        tot_logged = ev.get("total_logged")
        if isinstance(tot_logged, dict):
            for hyp, cnt in tot_logged.items():
                b.emit(
                    "hl_onchain_events_logged_total",
                    cnt,
                    metric_type="counter",
                    help_text="Total logged on-chain events by hypothesis",
                    labels={"hypothesis": hyp},
                )
        for row in ev.get("h2_events") or []:
            if not isinstance(row, dict) or not row.get("coin"):
                continue
            hlbl = {"coin": row["coin"]}
            b.emit("hl_onchain_h2_liq_0_5_usd", row.get("total_0_5_usd"), help_text="Whale liquidation wall 0-5% from mark USD", labels=hlbl)
            b.emit("hl_onchain_h2_liq_0_10_usd", row.get("total_0_10_usd"), help_text="Whale liquidation wall 0-10% from mark USD", labels=hlbl)
            b.emit("hl_onchain_h2_nearest_wall_pct", row.get("nearest_wall_pct"), help_text="Distance to nearest whale liquidation wall %", labels=hlbl)

    boros = overview.get("boros")
    if isinstance(boros, dict):
        b.emit("hl_boros_active_markets", boros.get("active_markets_count"), help_text="Active Pendle Boros fixed-funding markets")
        b.emit("hl_boros_hl_spread_markets", boros.get("hl_and_spread_count"), help_text="Active Hyperliquid & Spread Boros markets")
        boros_markets = [m for m in (boros.get("markets") or []) if isinstance(m, dict) and m.get("symbol")]
        # Stable series set across scrapes: order by market_id before capping the cardinality.
        boros_markets.sort(key=lambda m: (str(m.get("underlying") or ""), int(_num(m.get("market_id")) or 0)))
        for m in boros_markets[:24]:
            # Several Boros markets share `symbol` (e.g. different collateral); `market_id` keeps them distinct.
            blbl = {
                "market_id": str(int(_num(m.get("market_id")) or 0)),
                "symbol": str(m["symbol"]),
                "underlying": str(m.get("underlying") or ""),
            }
            b.emit("hl_boros_fixed_bid_apr_pct", m.get("best_bid_apr_pct"), help_text="Pendle Boros fixed-funding bid APR %", labels=blbl)
            b.emit("hl_boros_fixed_minus_float_pct", m.get("fixed_minus_float_bid_pct"), help_text="Pendle Boros fixed minus floating APR spread %", labels=blbl)
            b.emit("hl_boros_days_to_maturity", m.get("days_to_maturity"), help_text="Pendle Boros days to maturity", labels=blbl)

    hevm = overview.get("hyperevm")
    if isinstance(hevm, dict):
        ch = hevm.get("chain") or {}
        if isinstance(ch, dict):
            b.emit("hl_hyperevm_block_number", ch.get("block_number"), help_text="Latest HyperEVM Chain 999 block number")
            b.emit("hl_hyperevm_usdt0_peg_discount_bps", ch.get("usdt0_peg_discount_bps"), help_text="HyperEVM USDT0/USDC peg discount bps")
        l1_oracles = [x for x in (hevm.get("l1_read_oracles") or []) if isinstance(x, dict)]
        drifts = [abs(_num(x.get("drift_bps")) or 0.0) for x in l1_oracles if _num(x.get("drift_bps")) is not None]
        if drifts:
            b.emit("hl_hyperevm_l1_read_max_drift_bps", max(drifts), help_text="Max L1Read precompile vs HyperCore mark drift bps")
        evm_arbs = [x for x in (hevm.get("evm_arb") or []) if isinstance(x, dict)]
        b.emit(
            "hl_hyperevm_executable_arbs",
            sum(1 for x in evm_arbs if bool(x.get("executable"))),
            help_text="Executable peg-adjusted HyperEVM vs HyperCore arbs",
        )

    # 8. Avellaneda-Stoikov MM Calibration & Hot-Path Latency
    mm_cal = overview.get("mm_calibration")
    if isinstance(mm_cal, dict):
        for coin, cal in mm_cal.items():
            if not isinstance(cal, dict):
                continue
            mlbl = {"coin": coin}
            b.emit("hl_mm_calibration_kappa", cal.get("kappa_per_bp"), help_text="Empirical Poisson fill-intensity kappa per bp", labels=mlbl)
            b.emit("hl_mm_calibration_r2", cal.get("r2_fit"), help_text="Empirical kappa fit R^2", labels=mlbl)
            b.emit(
                "hl_mm_calibration_min_half_spread_bps",
                cal.get("implied_min_half_spread_bps"),
                help_text="Implied Avellaneda-Stoikov minimum half-spread bps",
                labels=mlbl,
            )
            b.emit("hl_mm_calibration_sigma_1s_bps", cal.get("empirical_sigma_1s_bps"), help_text="Empirical 1s volatility bps", labels=mlbl)
            d_curve = cal.get("depth_curve")
            if isinstance(d_curve, list) and d_curve:
                nz_depths = [
                    _num(pt.get("delta_bps")) or 0.0
                    for pt in d_curve
                    if isinstance(pt, dict) and ((_num(pt.get("hits")) or 0.0) > 0.0 or (_num(pt.get("fill_prob")) or 0.0) > 0.0)
                ]
                b.emit(
                    "hl_mm_calibration_nonzero_max_depth_bps",
                    max(nz_depths) if nz_depths else 0.0,
                    help_text="Maximum depth_curve delta_bps with non-zero empirical fills (0 catches calibration failure)",
                    labels=mlbl,
                )

    lat = overview.get("latency_bench")
    if isinstance(lat, dict):
        b.emit("hl_mm_tick_to_quote_p50_us", lat.get("p50_us"), help_text="Avellaneda-Stoikov hot-path tick-to-quote p50 microseconds")
        b.emit("hl_mm_tick_to_quote_p99_us", lat.get("p99_us"), help_text="Avellaneda-Stoikov hot-path tick-to-quote p99 microseconds")
        b.emit("hl_mm_throughput_ticks_per_sec", lat.get("throughput_ticks_per_sec"), help_text="Avellaneda-Stoikov hot-path throughput ticks/sec")

    # 9. HyperCore Spot+Perp (+10% HLP) & Neutral Autopilot Master Vault (Deep Metrics)
    sp = overview.get("spot_perp_paper")
    sp_nav_guards = 0
    if isinstance(sp, dict):
        sp_nav_guards = int(sp.get("nav_guard_triggers", 0) or 0)
        b.emit("hl_spot_perp_equity_usd", sp.get("equity_usd"), help_text="HyperCore Spot+Perp paper equity USD")
        b.emit("hl_spot_perp_return_pct", sp.get("return_pct"), help_text="HyperCore Spot+Perp paper return %")
        b.emit("hl_spot_perp_blended_apr_pct", sp.get("blended_portfolio_apr_pct"), help_text="Spot+Perp + 10% HLP blended portfolio APR %")
        b.emit("hl_spot_perp_hlp_reserve_usd", sp.get("hlp_reserve_usd"), help_text="Spot+Perp HLP reserve allocation USD")
        b.emit("hl_spot_perp_hlp_reserve_share_pct", sp.get("hlp_reserve_share_pct"), help_text="Spot+Perp HLP reserve share %")
        b.emit("hl_spot_perp_free_cash_usd", sp.get("free_cash_usd"), help_text="Spot+Perp free USDC cash buffer USD")
        b.emit("hl_spot_perp_funding_usd", sp.get("cum_funding_usd"), help_text="Spot+Perp cumulative funding PnL USD")
        b.emit("hl_spot_perp_hlp_yield_usd", sp.get("cum_hlp_yield_usd"), help_text="Spot+Perp cumulative HLP reserve yield USD")
        b.emit("hl_spot_perp_basis_mtm_usd", sp.get("cum_basis_mtm_usd"), help_text="Spot+Perp cumulative basis MTM USD")
        b.emit("hl_spot_perp_costs_usd", sp.get("cum_costs_usd"), help_text="Spot+Perp cumulative fees & slippage USD")
        b.emit(
            "hl_spot_perp_nav_guard_triggers_total",
            sp_nav_guards,
            metric_type="counter",
            help_text="Spot+Perp bounded NAV sanity guard triggers",
        )
        sp_pos = sp.get("positions") or {}
        if isinstance(sp_pos, dict):
            b.emit("hl_spot_perp_open_positions", len(sp_pos), help_text="Open HyperCore Spot+Perp pairs")
            for sym, pos in sp_pos.items():
                if not isinstance(pos, dict):
                    continue
                raw_sp_pair = str(pos.get("spot_pair") or "").strip()
                sp_tok = str(pos.get("spot_token") or "").strip()
                sp_pair_lbl = f"{sp_tok or sym}/USDC ({raw_sp_pair})" if raw_sp_pair.startswith("@") else (raw_sp_pair or f"{sp_tok or sym}/USDC")
                slbl = {
                    "symbol": sym,
                    "spot_pair": sp_pair_lbl,
                    "tier": str(pos.get("asset_tier") or ""),
                }
                b.emit("hl_spot_perp_position_notional_usd", pos.get("perp_notional_usd"), help_text="Open Spot+Perp hedged notional USD", labels=slbl)
                b.emit("hl_spot_perp_position_live_apr_pct", pos.get("live_funding_apr_pct"), help_text="Open Spot+Perp live funding APR %", labels=slbl)
                b.emit("hl_spot_perp_position_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Open Spot+Perp net PnL USD", labels=slbl)
                b.emit("hl_spot_perp_position_perp_lev", pos.get("effective_perp_leverage"), help_text="Open Spot+Perp effective perp leverage", labels=slbl)
        sp_rt = sp.get("risk_telemetry")
        if isinstance(sp_rt, dict):
            b.emit("hl_spot_perp_gross_leverage", sp_rt.get("gross_leverage"), help_text="Spot+Perp current gross leverage")
            b.emit("hl_spot_perp_leverage_30d_max", sp_rt.get("leverage_30d_max"), help_text="Spot+Perp 30D max gross leverage")
            b.emit("hl_spot_perp_net_delta_pct", sp_rt.get("net_delta_pct"), help_text="Spot+Perp net delta % of equity")
            b.emit("hl_spot_perp_min_perp_liq_distance_pct", sp_rt.get("min_perp_liq_distance_pct"), help_text="Spot+Perp minimum short-perp liquidation distance %")

    sp_scan = overview.get("spot_perp_scan")
    if isinstance(sp_scan, dict):
        opps = [o for o in (sp_scan.get("opportunities") or []) if isinstance(o, dict)]
        elig = [o for o in opps if bool(o.get("eligible"))]
        b.emit("hl_spot_perp_scan_eligible_pairs", len(elig), help_text="L2-eligible HyperCore Spot+Perp carry pairs")
        if elig:
            top_apr = max(_num(o.get("funding_apr_pct")) or 0.0 for o in elig)
            b.emit("hl_spot_perp_scan_top_apr_pct", top_apr, help_text="Top L2-eligible HyperCore Spot+Perp funding APR %")

    raw_ap_st = overview.get("autopilot")
    cb = overview.get("circuit_breaker")
    cb_tripped = 1.0 if (isinstance(cb, dict) and bool(cb.get("tripped"))) else 0.0
    b.emit("hl_global_circuit_breaker_tripped", cb_tripped, help_text="1 if Global Emergency Circuit Breaker is tripped, 0 otherwise")
    ap_st = normalize_autopilot_state(raw_ap_st) if isinstance(raw_ap_st, dict) else raw_ap_st
    ap_nav_guards = 0
    if isinstance(ap_st, dict):
        ap_nav_guards = int(ap_st.get("nav_guard_triggers", 0) or 0)
        b.emit("hl_autopilot_gross_equity_usd", ap_st.get("gross_equity_usd"), help_text="Neutral Autopilot master gross equity USD")
        b.emit("hl_autopilot_net_equity_usd", ap_st.get("net_equity_usd"), help_text="Neutral Autopilot master net HWM equity USD")
        b.emit("hl_autopilot_gross_return_pct", ap_st.get("gross_return_pct"), help_text="Neutral Autopilot gross return %")
        b.emit("hl_autopilot_net_return_pct", ap_st.get("net_return_pct"), help_text="Neutral Autopilot net HWM return %")
        b.emit("hl_autopilot_gross_share_price", ap_st.get("gross_share_price"), help_text="Neutral Autopilot gross NAV share price")
        b.emit("hl_autopilot_net_share_price", ap_st.get("net_share_price"), help_text="Neutral Autopilot net HWM share price")
        b.emit("hl_autopilot_hwm_share_price", ap_st.get("hwm_net_share_price"), help_text="Neutral Autopilot high-water mark share price")
        b.emit("hl_autopilot_cum_mgmt_fee_usd", ap_st.get("cum_mgmt_fee_usd"), help_text="Neutral Autopilot cumulative management fee USD")
        b.emit("hl_autopilot_cum_perf_fee_usd", ap_st.get("cum_perf_fee_usd"), help_text="Neutral Autopilot cumulative HWM perf fee USD")
        b.emit("hl_autopilot_cum_rebalance_cost_usd", ap_st.get("cum_rebalance_cost_usd"), help_text="Neutral Autopilot cumulative rebalance cost USD")
        b.emit("hl_autopilot_rebalances_total", ap_st.get("rebalances_count"), metric_type="counter", help_text="Neutral Autopilot deadband rebalances executed")
        b.emit(
            "hl_autopilot_nav_guard_triggers_total",
            ap_nav_guards,
            metric_type="counter",
            help_text="Neutral Autopilot bounded NAV guard triggers",
        )
        ap_rt = ap_st.get("risk_telemetry")
        if isinstance(ap_rt, dict):
            ap_sleeves_raw = ap_st.get("sleeves")
            if (
                "pre_rebalance_max_drift_pct" not in ap_rt
                and isinstance(ap_sleeves_raw, list)
                and ap_sleeves_raw
            ):
                eff_drift: Any = round(
                    max(
                        (abs(_num(s.get("drift_pct")) or 0.0) for s in ap_sleeves_raw if isinstance(s, dict)),
                        default=0.0,
                    ),
                    3,
                )
            else:
                eff_drift = ap_rt.get("max_weight_drift_pct")
            b.emit("hl_autopilot_gross_leverage", ap_rt.get("gross_leverage"), help_text="Neutral Autopilot weighted gross leverage")
            b.emit("hl_autopilot_leverage_30d_max", ap_rt.get("leverage_30d_max"), help_text="Neutral Autopilot 30D max weighted leverage")
            b.emit("hl_autopilot_max_drift_pct", eff_drift, help_text="Neutral Autopilot max sleeve drift vs target %")
            b.emit("hl_autopilot_directional_exposure_pct", ap_rt.get("net_directional_exposure_pct"), help_text="Neutral Autopilot net directional exposure %")
            b.emit("hl_autopilot_directional_sleeve_pct", ap_rt.get("directional_sleeve_pct"), help_text="Neutral Autopilot Crisis-CTA sleeve weight %")
            b.emit("hl_autopilot_reserve_sleeve_pct", ap_rt.get("reserve_sleeve_pct"), help_text="Neutral Autopilot total reserve (Tier-0 + HLP) weight %")
            b.emit("hl_autopilot_tier0_reserve_pct", ap_rt.get("tier0_reserve_pct"), help_text="Neutral Autopilot Tier-0 HyperEVM stable lending reserve weight %")
            b.emit("hl_autopilot_hlp_reserve_pct", ap_rt.get("hlp_reserve_pct"), help_text="Neutral Autopilot HLP reserve weight % (capped <= 10%)")
            if ap_rt.get("tier0_lending_apr_pct") is not None:
                b.emit("hl_autopilot_tier0_lending_apr_pct", ap_rt.get("tier0_lending_apr_pct"), help_text="Live Tier-0 stable lending reserve APR %")
            if ap_rt.get("netting_fee_savings_usd") is not None:
                b.emit("hl_portfolio_netting_savings_usd", ap_rt.get("netting_fee_savings_usd"), help_text="Estimated cross-sleeve portfolio netting fee savings USD")
            if ap_rt.get("netting_efficiency_pct") is not None:
                b.emit("hl_portfolio_netting_efficiency_pct", ap_rt.get("netting_efficiency_pct"), help_text="Cross-sleeve portfolio netting efficiency %")
        for sl in ap_st.get("sleeves") or []:
            if not isinstance(sl, dict) or not sl.get("name"):
                continue
            s_lbl = {"sleeve": str(sl["name"]), "category": str(sl.get("category") or "")}
            b.emit("hl_autopilot_sleeve_target_pct", sl.get("target_weight_pct"), help_text="Autopilot sleeve target weight %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_actual_pct", sl.get("actual_weight_pct"), help_text="Autopilot sleeve actual weight %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_drift_pct", sl.get("drift_pct"), help_text="Autopilot sleeve weight drift %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_allocation_usd", sl.get("allocation_usd"), help_text="Autopilot sleeve allocation USD", labels=s_lbl)
        cta_assets = (ap_st.get("cta_state") or {}).get("assets") or {}
        if isinstance(cta_assets, dict):
            for coin, ainfo in cta_assets.items():
                if not isinstance(ainfo, dict):
                    continue
                clbl = {"coin": str(coin)}
                b.emit("hl_autopilot_cta_signal", ainfo.get("tsmom_signal"), help_text="Crisis-CTA multi-horizon TSMOM signal [-1..+1]", labels=clbl)
                b.emit("hl_autopilot_cta_weight", ainfo.get("weight"), help_text="Crisis-CTA asset weight inside CTA sleeve", labels=clbl)
                b.emit("hl_autopilot_cta_ann_vol_pct", ainfo.get("ann_vol_pct"), help_text="Crisis-CTA 20d realized annualized volatility %", labels=clbl)

    ap_rt_global = (ap_st.get("risk_telemetry") or {}) if isinstance(ap_st, dict) else {}
    ap_ll_global = (ap_rt_global.get("liquidity_ladder") or {}) if isinstance(ap_rt_global, dict) else {}
    b.emit(
        "hl_autopilot_liquidity_t0_pct",
        ap_ll_global.get("t0_instant_pct") if ap_ll_global.get("t0_instant_pct") is not None else 0.0,
        help_text="Autopilot T+0 instant liquidity share (% of gross equity)",
    )
    b.emit(
        "hl_autopilot_liquidity_t4d_pct",
        ap_ll_global.get("t4d_locked_pct") if ap_ll_global.get("t4d_locked_pct") is not None else 0.0,
        help_text="Autopilot T+4d locked liquidity share (% of gross equity)",
    )

    # 10. Unified Strategy Leaderboard Table Metrics (hl_strategy_* + Benchmarks + Desk Totals)
    lb_by_id: dict[str, dict[str, Any]] = {}
    btc_beta_by_id: dict[str, float] = {}
    if isinstance(analytics, dict):
        for row in analytics.get("leaderboard") or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            rid = str(row["id"])
            lb_by_id[rid] = row
            if bool(row.get("is_benchmark")):
                asset = rid.removeprefix("bench_").upper()
                blbl = {"asset": asset}
                b.emit("hl_benchmark_price_usd", row.get("spot_price_usd"), help_text="Live benchmark spot price USD", labels=blbl)
                b.emit("hl_benchmark_return_pct", (row.get("gross_returns") or {}).get("all_time"), help_text="Benchmark trailing 1Y (370D) cumulative return %", labels=blbl)
                b.emit("hl_benchmark_max_dd_pct", row.get("max_dd_gross_pct"), help_text="Benchmark trailing 1Y (370D) max drawdown %", labels=blbl)
            else:
                rd = row.get("readiness")
                if isinstance(rd, dict) and rd.get("score_pct") is not None:
                    b.emit(
                        "hl_strategy_readiness_score_pct",
                        rd.get("score_pct"),
                        help_text="6-axis Strategy Readiness Score (0-100%)",
                        labels={"strategy": rid, "tier": str(rd.get("tier") or "Observation")},
                    )
                cap = row.get("capacity")
                if isinstance(cap, dict) and cap.get("utilization_pct") is not None:
                    cap_util_val = _num(cap.get("utilization_pct"))
                    if rid == "boros_paper" and (cap_util_val is None or cap_util_val <= 0.0):
                        _, boros_pos_util = _compute_boros_live_apr_and_utilization(
                            overview.get("boros_paper") if isinstance(overview.get("boros_paper"), dict) else None,
                            capacity_cap_usd=_num(cap.get("capacity_cap_usd")),
                        )
                        if boros_pos_util > 0.0:
                            cap_util_val = boros_pos_util
                    b.emit(
                        "hl_strategy_capacity_utilization_pct",
                        cap_util_val if cap_util_val is not None else cap.get("utilization_pct"),
                        help_text="Strategy L2 Capacity Utilization %",
                        labels={"strategy": rid},
                    )
        btc_exp = (analytics.get("market_exposure") or {}).get("BTC") or {}
        for erow in btc_exp.get("rows") or []:
            if isinstance(erow, dict) and erow.get("id") and _num(erow.get("beta")) is not None:
                btc_beta_by_id[str(erow["id"])] = float(erow["beta"])

    total_paper_eq = 0.0
    total_open_pos = 0
    exp_open_pos = 0

    def _lb_fields(lb_id: str, fallback_ret: float) -> tuple[float, float, float | None, float | None]:
        row = lb_by_id.get(lb_id) or {}
        net_r = _num((row.get("net_returns") or {}).get("all_time"))
        max_dd = _num(row.get("max_dd_gross_pct"))
        sh90 = _num(row.get("sharpe_gross"))
        beta = btc_beta_by_id.get(lb_id)
        return (
            net_r if net_r is not None else fallback_ret,
            max_dd if max_dd is not None else 0.0,
            sh90,
            beta,
        )

    def _lb_current_dd(lb_id: str) -> float | None:
        return _num((lb_by_id.get(lb_id) or {}).get("current_dd_gross_pct"))

    def _lb_net_pnl_usd(lb_id: str, sc_val: float, eq_val: float) -> float:
        row = lb_by_id.get(lb_id)
        if isinstance(row, dict) and sc_val > 0.0:
            sp_net = _num(row.get("share_price_net"))
            if sp_net is not None:
                return round(sc_val * (sp_net - 1.0), 2)
            nr = _num((row.get("net_returns") or {}).get("all_time"))
            if nr is not None:
                return round(sc_val * (nr / 100.0), 2)
        return round(eq_val - sc_val, 2)

    s_meta = overview.get("settlement_last_attempt") or overview.get("settlement_meta")
    if isinstance(s_meta, dict):
        degraded_val: bool | None = None
        if "degraded" in s_meta and s_meta.get("degraded") is not None:
            degraded_val = bool(s_meta.get("degraded"))
        req_c = _num(s_meta.get("coins_requested"))
        col_c = _num(s_meta.get("coins_collected"))
        if req_c is not None and req_c > 0 and col_c is not None:
            ratio_degraded = bool(int(col_c) < math.ceil(0.8 * int(req_c)))
            degraded_val = bool(degraded_val or ratio_degraded) if degraded_val is not None else ratio_degraded
        if degraded_val is not None:
            b.emit(
                "hl_settlement_study_degraded",
                degraded_val,
                help_text="1 if latest settlement study run collected <80% of requested coins",
            )

    def _cross_dex_pair_gross(pos: dict[str, Any]) -> float:
        hl_n = _num(pos.get("hl_notional_usd"))
        oth_n = _num(pos.get("other_notional_usd"))
        if hl_n is not None and oth_n is not None and hl_n > 0.0 and oth_n > 0.0:
            return hl_n + oth_n
        return 2.0 * (_num(pos.get("leg_notional_usd")) or 0.0)

    def _hip3_pair_gross(pos: dict[str, Any]) -> float:
        s_n = _num(pos.get("short_notional_usd"))
        l_n = _num(pos.get("long_notional_usd"))
        if s_n is not None and l_n is not None and s_n > 0.0 and l_n > 0.0:
            return s_n + l_n
        return 2.0 * (_num(pos.get("leg_notional_usd")) or 0.0)

    # Pre-compute per-sleeve live APRs so Neutral Autopilot reports its true allocation-weighted APR
    sp_live_apr = (_num(sp.get("blended_portfolio_apr_pct")) or 0.0) if isinstance(sp, dict) else 0.0
    cd_live_apr = 0.0
    if isinstance(cdp, dict):
        cd_eq_tmp = max(_num(cdp.get("equity_usd")) or 0.0, 1.0)
        cpos_tmp = cdp.get("positions") or {}
        if isinstance(cpos_tmp, dict):
            cd_live_apr = round(
                sum(
                    (0.5 * _cross_dex_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0)
                    for p in cpos_tmp.values()
                    if isinstance(p, dict)
                )
                / cd_eq_tmp,
                2,
            )
    hp_live_apr = 0.0
    if isinstance(hp, dict):
        hp_eq_tmp = max(_num(hp.get("equity_usd")) or 0.0, 1.0)
        hpos_tmp = hp.get("positions") or {}
        if isinstance(hpos_tmp, dict):
            hp_live_apr = round(
                sum(
                    (0.5 * _hip3_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0)
                    for p in hpos_tmp.values()
                    if isinstance(p, dict)
                )
                / hp_eq_tmp,
                2,
            )
    hlp_live_apr = (
        hlp_apr_val
        if hlp_apr_val is not None
        else ((_num(sp.get("hlp_apr_pct")) or 0.0) if isinstance(sp, dict) else 0.0)
    )
    tier0_live_apr = 5.0
    if isinstance(ap_st, dict) and isinstance(ap_st.get("risk_telemetry"), dict):
        t0_val = _num(ap_st["risk_telemetry"].get("tier0_lending_apr_pct"))
        if t0_val is not None and t0_val > 0.0:
            tier0_live_apr = t0_val
    boros_live_apr, boros_util_pct = _compute_boros_live_apr_and_utilization(
        overview.get("boros_paper") if isinstance(overview.get("boros_paper"), dict) else None,
        capacity_cap_usd=_num(((lb_by_id.get("boros_paper") or {}).get("capacity") or {}).get("capacity_cap_usd")),
    )
    sleeve_apr_map = {
        "spot_perp_paper": sp_live_apr,
        "cross_dex_paper": cd_live_apr,
        "cex_dex_paper": 0.0,
        "hip3_paper": hp_live_apr,
        "boros_paper": boros_live_apr,
        "tier0_lending_reserve": tier0_live_apr,
        "hlp_savings_reserve": hlp_live_apr,
        "metamodel_paper": 0.0,
        "crisis_cta": 0.0,
    }

    if isinstance(ap_st, dict):
        eq = _num(ap_st.get("gross_equity_usd")) or 0.0
        sc = _num(ap_st.get("starting_capital_usd")) or 250_000.0
        ret = _num(ap_st.get("gross_return_pct")) or 0.0
        net_r_st = _num(ap_st.get("net_return_pct"))
        net_r, max_dd, sh90, beta = _lb_fields("autopilot", ret)
        ap_rt = ap_st.get("risk_telemetry") or {}
        sleeves_list = [s for s in (ap_st.get("sleeves") or []) if isinstance(s, dict)]
        active_sleeves = sum(1 for s in sleeves_list if (_num(s.get("allocation_usd")) or 0.0) > 1.0)
        if sleeves_list:
            ap_live_apr = round(
                sum(
                    ((_num(s.get("actual_weight_pct")) or 0.0) / 100.0)
                    * sleeve_apr_map.get(str(s.get("name") or ""), 0.0)
                    for s in sleeves_list
                ),
                2,
            )
        else:
            ap_live_apr = sp_live_apr
        _emit_strategy_row(
            b,
            strategy="neutral_autopilot",
            category="Master Vault",
            mode="paper",
            status_ok=not (bool(ap_st.get("nav_guard_triggered")) or bool(ap_rt.get("nav_guard_triggered"))),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r_st if net_r_st is not None else net_r,
            net_pnl_usd=round(
                (_num(ap_st.get("net_equity_usd")) if _num(ap_st.get("net_equity_usd")) is not None else eq) - sc,
                2,
            ),
            funding_pnl_usd=0.0,
            costs_usd=round(
                (_num(ap_st.get("cum_mgmt_fee_usd")) or 0.0)
                + (_num(ap_st.get("cum_perf_fee_usd")) or 0.0)
                + (_num(ap_st.get("accrued_perf_fee_usd")) or 0.0)
                + (_num(ap_st.get("cum_rebalance_cost_usd")) or 0.0)
                + (_num((ap_st.get("cta_state") or {}).get("cum_cost_usd")) or 0.0),
                4,
            ),
            live_apr_pct=ap_live_apr,
            open_positions=active_sleeves,
            leverage=_num(ap_rt.get("gross_leverage")) or 0.0,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("autopilot"),
            share_price=_num(ap_st.get("gross_share_price")) or (eq / sc if sc > 0 else 1.0),
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    if isinstance(sp, dict):
        eq = _num(sp.get("equity_usd")) or 0.0
        sc = _num(sp.get("starting_capital_usd")) or 100_000.0
        ret = _num(sp.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("spot_perp", ret)
        sp_rt = sp.get("risk_telemetry") or {}
        pos_cnt = len(sp.get("positions") or {}) if isinstance(sp.get("positions"), dict) else 0
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="spot_perp_hlp",
            category="Market Neutral",
            mode="paper",
            status_ok=not (bool(sp.get("nav_guard_triggered")) or bool(sp_rt.get("nav_guard_triggered"))),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("spot_perp", sc, eq),
            funding_pnl_usd=round(
                (_num(sp.get("cum_funding_usd")) or 0.0)
                + (_num(sp.get("cum_hlp_yield_usd")) or 0.0)
                + (_num(sp.get("cum_collateral_yield_usd")) or 0.0),
                4,
            ),
            costs_usd=_num(sp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=_num(sp.get("blended_portfolio_apr_pct")) or 0.0,
            open_positions=pos_cnt,
            leverage=_num(sp_rt.get("gross_leverage")) or 0.0,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("spot_perp"),
            share_price=_num(sp.get("share_price")) or (eq / sc if sc > 0 else 1.0),
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    if isinstance(cdp, dict):
        eq = _num(cdp.get("equity_usd")) or 0.0
        sc = _num(cdp.get("starting_capital_usd")) or 50_000.0
        ret = round((eq / sc - 1.0) * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("cross_dex", ret)
        cpos = cdp.get("positions") or {}
        pos_cnt = len(cpos) if isinstance(cpos, dict) else 0
        gross_ntl = sum(_cross_dex_pair_gross(p) for p in cpos.values() if isinstance(p, dict)) if isinstance(cpos, dict) else 0.0
        weighted_apr = (
            sum((0.5 * _cross_dex_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0) for p in cpos.values() if isinstance(p, dict))
            / max(eq, 1.0)
            if isinstance(cpos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="cross_dex_v2",
            category="Market Neutral",
            mode="paper",
            status_ok=not bool(cdp.get("nav_guard_triggered")),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("cross_dex", sc, eq),
            funding_pnl_usd=_num(cdp.get("cum_funding_usd")) or 0.0,
            costs_usd=_num(cdp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=round(weighted_apr, 2),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("cross_dex"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    if isinstance(hp, dict):
        eq = _num(hp.get("equity_usd")) or 0.0
        sc = _num(hp.get("starting_capital_usd")) or 50_000.0
        ret = _num(hp.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("hip3_paper", ret)
        hpos = hp.get("positions") or {}
        pos_cnt = len(hpos) if isinstance(hpos, dict) else 0
        gross_ntl = sum(_hip3_pair_gross(p) for p in hpos.values() if isinstance(p, dict)) if isinstance(hpos, dict) else 0.0
        weighted_apr = (
            sum((0.5 * _hip3_pair_gross(p)) * (_num(p.get("live_spread_apr_pct")) or 0.0) for p in hpos.values() if isinstance(p, dict))
            / max(eq, 1.0)
            if isinstance(hpos, dict)
            else 0.0
        )
        max_ora_div = max((_num(p.get("live_oracle_div_bps")) or 0.0 for p in hpos.values() if isinstance(p, dict)), default=0.0) if isinstance(hpos, dict) else 0.0
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="hip3_split_margin",
            category="Market Neutral",
            mode="paper",
            status_ok=(max_ora_div <= 30.0) and (not bool(hp.get("nav_guard_triggered"))),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("hip3_paper", sc, eq),
            funding_pnl_usd=_num(hp.get("cum_funding_usd")) or 0.0,
            costs_usd=_num(hp.get("cum_costs_usd")) or 0.0,
            live_apr_pct=round(weighted_apr, 2),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("hip3_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    cxd = overview.get("cex_dex_paper")
    if isinstance(cxd, dict):
        eq = _num(cxd.get("equity_usd")) or 0.0
        sc = _num(cxd.get("starting_capital_usd")) or 100_000.0
        ret = round((eq - sc) / sc * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("cex_dex_paper", ret)
        cxd_pos = cxd.get("positions") or {}
        pos_cnt = len(cxd_pos) if isinstance(cxd_pos, dict) else 0
        gross_ntl = (
            sum(
                (_num(p.get("hl_notional_usd")) or _num(p.get("leg_notional_usd")) or 0.0)
                + (_num(p.get("cex_notional_usd")) or _num(p.get("leg_notional_usd")) or 0.0)
                for p in cxd_pos.values()
                if isinstance(p, dict)
            )
            if isinstance(cxd_pos, dict)
            else 0.0
        )
        weighted_apr = (
            sum(
                (_num(p.get("leg_notional_usd")) or 0.0) * (_num(p.get("live_spread_apr_pct")) or 0.0)
                for p in cxd_pos.values()
                if isinstance(p, dict)
            )
            / max(eq, 1.0)
            if isinstance(cxd_pos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="cex_dex_paper",
            category="Market Neutral",
            mode="paper",
            status_ok=not bool(cxd.get("nav_guard_triggered")),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("cex_dex_paper", sc, eq),
            funding_pnl_usd=_num(cxd.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(cxd.get("cum_costs_usd")) or 0.0),
            live_apr_pct=round(weighted_apr, 2),
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("cex_dex_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    sa = overview.get("stat_arb_paper")
    if isinstance(sa, dict):
        eq = _num(sa.get("equity_usd")) or 0.0
        sc = _num(sa.get("starting_capital_usd")) or 100_000.0
        ret = round((eq - sc) / sc * 100.0, 4) if sc > 0 else 0.0
        net_r, max_dd, sh90, beta = _lb_fields("stat_arb_paper", ret)
        sa_pos = sa.get("positions") or {}
        pos_cnt = len(sa_pos) if isinstance(sa_pos, dict) else 0
        gross_ntl = (
            sum(
                abs(_num(p.get("notional_a_usd")) or 0.0) + abs(_num(p.get("notional_b_usd")) or 0.0)
                for p in sa_pos.values()
                if isinstance(p, dict)
            )
            if isinstance(sa_pos, dict)
            else 0.0
        )
        total_paper_eq += eq
        total_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="stat_arb_paper",
            category="Market Neutral",
            mode="paper",
            status_ok=not bool(sa.get("nav_guard_triggered")),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("stat_arb_paper", sc, eq),
            funding_pnl_usd=_num(sa.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(sa.get("cum_costs_usd")) or 0.0),
            live_apr_pct=0.0,
            open_positions=pos_cnt,
            leverage=round(gross_ntl / max(eq, 1.0), 3),
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("stat_arb_paper"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    if isinstance(paper, dict):
        eq = _num(paper.get("equity_usd")) or 0.0
        sc = _num(paper.get("starting_capital_usd")) or 100_000.0
        ret = _num(paper.get("return_pct")) or 0.0
        net_r, max_dd, sh90, beta = _lb_fields("metamodel", ret)
        pos_cnt = 0 if metamodel_disabled else int(_num(paper.get("active_positions")) or 0)
        paper_positions = [] if metamodel_disabled else overview.get("paper_positions")
        raw_paper_pos = {} if metamodel_disabled else paper.get("positions")
        if metamodel_disabled:
            mm_lev = 0.0
        elif _num(paper.get("gross_hl")) is not None or _num(paper.get("gross_cex")) is not None:
            mm_lev = round((_num(paper.get("gross_hl")) or 0.0) + (_num(paper.get("gross_cex")) or 0.0), 4)
        elif isinstance(paper_positions, list) and paper_positions:
            mm_lev = round(sum(_metamodel_position_gross(p) for p in paper_positions if isinstance(p, dict)), 4)
        elif isinstance(raw_paper_pos, dict) and raw_paper_pos:
            mm_lev = round(sum(_metamodel_position_gross(p) for p in raw_paper_pos.values() if isinstance(p, dict)), 4)
        else:
            mm_lev = 1.0 if pos_cnt > 0 else 0.0
        total_paper_eq += eq
        mm_allocated = False
        if isinstance(ap_st, dict):
            ap_alloc_map = ap_st.get("sleeve_allocations_usd")
            if isinstance(ap_alloc_map, dict) and (_num(ap_alloc_map.get("metamodel_paper")) or 0.0) > 1.0:
                mm_allocated = True
            for sl_r in ap_st.get("sleeves") or []:
                if isinstance(sl_r, dict) and sl_r.get("name") == "metamodel_paper" and (
                    (_num(sl_r.get("allocation_usd")) or 0.0) > 1.0
                    or (_num(sl_r.get("actual_weight_pct")) or 0.0) > 0.01
                    or (_num(sl_r.get("target_weight_pct")) or 0.0) > 0.01
                ):
                    mm_allocated = True
        if mm_allocated:
            total_open_pos += pos_cnt
        else:
            exp_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="metamodel_5bps",
            category="Observation",
            mode="paper",
            status_ok=True if metamodel_disabled else (not bool(paper.get("nav_guard_triggered"))),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r,
            net_pnl_usd=_lb_net_pnl_usd("metamodel", sc, eq),
            funding_pnl_usd=_num(paper.get("cum_funding_usd")) or 0.0,
            costs_usd=abs(_num(paper.get("cum_costs_usd")) or 0.0),
            live_apr_pct=0.0,
            open_positions=pos_cnt,
            leverage=mm_lev,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("metamodel"),
            share_price=round(eq / sc, 6) if sc > 0 else 1.0,
            sharpe_90d=sh90,
            beta_btc=beta,
        )

    if isinstance(attr, dict) or isinstance(risk, dict):
        attr_d = attr if isinstance(attr, dict) else {}
        attr_ms = _obs_ms(attr_d) if attr_d else None
        risk_ms = _obs_ms(risk) if isinstance(risk, dict) else None
        risk_newer = isinstance(risk, dict) and (
            not attr_d
            or (risk_ms is not None and (attr_ms is None or risk_ms > attr_ms))
            or (risk_ms is None and attr_ms is None)
        )
        eq_risk = _num(risk.get("equity_usd")) if (risk_newer and isinstance(risk, dict)) else None
        eq = eq_risk if eq_risk is not None else (_num(attr_d.get("equity_usd")) or 0.0)
        attr_net_pnl = _num(attr_d.get("net_attributed_pnl_usd")) or 0.0
        dep_sc = _num(attr_d.get("deposited_capital_usd"))
        if (dep_sc is None or dep_sc <= 0.0) and isinstance(risk, dict):
            dep_sc = _num(risk.get("capital_base_usd"))
        net_flow_attr = _num(attr_d.get("net_external_flow_usd"))
        if net_flow_attr is None and isinstance(risk, dict) and _num(risk.get("capital_base_usd")) is not None:
            net_flow_attr = _num(risk.get("capital_base_usd"))
        acct_ret = _num(attr_d.get("account_return_pct"))
        if dep_sc is not None and dep_sc > 0.0:
            sc = round(dep_sc, 4)
            if net_flow_attr is not None:
                net_pnl = round(eq - net_flow_attr, 4)
            elif acct_ret is not None and not risk_newer:
                net_pnl = round(sc * (acct_ret / 100.0), 4)
            elif acct_ret is not None and _num(attr_d.get("equity_usd")) is not None:
                implied_flow = (_num(attr_d.get("equity_usd")) or 0.0) - sc * (acct_ret / 100.0)
                net_pnl = round(eq - implied_flow, 4)
            else:
                net_pnl = round(eq - sc, 4)
            ret = round(net_pnl / sc * 100.0, 4) if (risk_newer or acct_ret is None) else round(acct_ret, 4)
        else:
            attr_eq = _num(attr_d.get("equity_usd"))
            base_eq = attr_eq if attr_eq is not None else eq
            sc = round(max(base_eq - attr_net_pnl, 1.0), 4)
            net_pnl = round(eq - sc, 4) if risk_newer else attr_net_pnl
            ret = round(net_pnl / sc * 100.0, 4) if (risk_newer or acct_ret is None) else round(acct_ret, 4)
        pos_cnt = (
            int(_num(risk.get("open_positions")) or 0)
            if (risk_newer and isinstance(risk, dict) and _num(risk.get("open_positions")) is not None)
            else int(_num(attr_d.get("open_positions_count")) or 0)
        )
        tot_notional = sum(abs(_num(c.get("position_usd")) or 0.0) for c in (attr_d.get("per_coin") or []) if isinstance(c, dict))
        lev_risk = _num(risk.get("gross_leverage")) if (risk_newer and isinstance(risk, dict)) else None
        lev_val = round(lev_risk, 4) if lev_risk is not None else (round(tot_notional / max(eq, 1.0), 3) if eq > 0 else 0.0)
        liq_w = len(attr_d.get("liq_warnings") or [])
        adl_w = len(attr_d.get("adl_warnings") or [])
        dd_risk = _num(risk.get("drawdown_pct")) if (risk_newer and isinstance(risk, dict)) else None
        if eq <= 0.0 and testnet_hwm_val is not None and testnet_hwm_val > 0.0:
            testnet_dd = 100.0
        elif dd_risk is not None:
            testnet_dd = round(max(0.0, dd_risk), 4)
        elif testnet_hwm_val is not None and testnet_hwm_val > 0.0:
            testnet_dd = round(max(0.0, (1.0 - eq / testnet_hwm_val) * 100.0), 4)
        else:
            testnet_dd = 0.0
        # The executor HWM is re-anchored after a drawdown flatten, so ``testnet_dd`` alone would
        # understate the historical maximum: prefer the probe's never-re-anchored peak tracker.
        peak_dd = _num(risk.get("drawdown_from_peak_pct")) if isinstance(risk, dict) else None
        all_time_dd = _num(risk.get("max_drawdown_pct")) if isinstance(risk, dict) else None
        testnet_cur_dd = round(max(testnet_dd, peak_dd), 4) if (peak_dd is not None and risk_newer) else testnet_dd
        testnet_max_dd = round(max(testnet_dd, testnet_cur_dd, all_time_dd or 0.0), 4)
        _, _, tn_sh90, tn_beta = _lb_fields("testnet_alo_live", ret)
        tn_share = (
            max(0.0, round(1.0 + ret / 100.0, 6))
            if (net_flow_attr is not None and dep_sc is not None and dep_sc > 0.0 and abs(net_flow_attr - dep_sc) > 1e-6)
            else (round(eq / sc, 6) if sc > 0 else 1.0)
        )
        tn_live_apr = 0.0
        if isinstance(risk, dict) and eq > 0:
            tn_carry_sum = 0.0
            for rc_item in risk.get("per_coin") or []:
                if not isinstance(rc_item, dict) or rc_item.get("funding_apr_pct") is None:
                    continue
                rc_szi = _num(rc_item.get("szi")) or 0.0
                rc_ntl = abs(_num(rc_item.get("notional_usd")) or 0.0)
                if abs(rc_szi) > 1e-12 and rc_ntl > 0:
                    dir_f = (-1.0 if rc_szi > 0 else 1.0) * (_num(rc_item.get("funding_apr_pct")) or 0.0)
                    tn_carry_sum += rc_ntl * dir_f
            tn_live_apr = round(tn_carry_sum / max(eq, 1.0), 2)
        exp_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="testnet_alo_live",
            category="Live Testnet",
            mode="testnet",
            status_ok=bool(testnet_last_ok and liq_w == 0 and adl_w == 0),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=ret,
            net_pnl_usd=net_pnl,
            funding_pnl_usd=_num(attr_d.get("funding_pnl_usd")) or 0.0,
            costs_usd=abs(_num(attr_d.get("fees_usd")) or 0.0),
            live_apr_pct=tn_live_apr,
            open_positions=pos_cnt,
            leverage=lev_val,
            max_dd_pct=testnet_max_dd,
            share_price=tn_share,
            current_dd_pct=0.0 if testnet_frozen_disabled else testnet_cur_dd,
            sharpe_90d=tn_sh90,
            beta_btc=tn_beta,
        )

    mm_sess_doc = overview.get("mm_paper_queue") if isinstance(overview.get("mm_paper_queue"), dict) else overview.get("mm_session")
    if isinstance(mm_sess_doc, dict) and _num(mm_sess_doc.get("equity_usd")) is not None:
        mm_q_eq = _num(mm_sess_doc.get("equity_usd")) or 0.0
        mm_q_sc = _num(mm_sess_doc.get("starting_capital_usd")) or 10_000.0
        mm_q_ret = round((mm_q_eq - mm_q_sc) / mm_q_sc * 100.0, 4) if mm_q_sc > 0 else 0.0
        mm_q_net_r, mm_q_dd, mm_q_sh, mm_q_beta = _lb_fields("mm_paper_queue", mm_q_ret)
        mm_q_sums = mm_sess_doc.get("summaries") if isinstance(mm_sess_doc.get("summaries"), dict) else {}
        mm_q_pos = sum(1 for v in mm_q_sums.values() if isinstance(v, dict) and abs(_num(v.get("inventory_usd")) or 0.0) > 0.01)
        mm_q_inv = sum(abs(_num(v.get("inventory_usd")) or 0.0) for v in mm_q_sums.values() if isinstance(v, dict))
        mm_q_allocated = False
        if isinstance(ap_st, dict):
            ap_alloc_map = ap_st.get("sleeve_allocations_usd")
            if isinstance(ap_alloc_map, dict) and (
                (_num(ap_alloc_map.get("mm_as_sleeve")) or 0.0) > 1.0
                or (_num(ap_alloc_map.get("mm_paper_queue")) or 0.0) > 1.0
            ):
                mm_q_allocated = True
            for sl_r in ap_st.get("sleeves") or []:
                if isinstance(sl_r, dict) and sl_r.get("name") in ("mm_as_sleeve", "mm_paper_queue") and (
                    (_num(sl_r.get("allocation_usd")) or 0.0) > 1.0
                    or (_num(sl_r.get("actual_weight_pct")) or 0.0) > 0.01
                    or (_num(sl_r.get("target_weight_pct")) or 0.0) > 0.01
                ):
                    mm_q_allocated = True
        if mm_q_allocated:
            total_open_pos += mm_q_pos
        else:
            exp_open_pos += mm_q_pos
        _emit_strategy_row(
            b,
            strategy="mm_paper_queue",
            category="Experiments",
            mode="paper",
            status_ok=True,
            equity_usd=mm_q_eq,
            starting_capital_usd=mm_q_sc,
            return_pct=mm_q_ret,
            net_return_pct=mm_q_net_r,
            net_pnl_usd=round(mm_q_eq - mm_q_sc, 2),
            funding_pnl_usd=0.0,
            costs_usd=0.0,
            live_apr_pct=0.0,
            open_positions=mm_q_pos,
            leverage=round(mm_q_inv / max(mm_q_eq, 1.0), 3),
            max_dd_pct=mm_q_dd,
            current_dd_pct=_lb_current_dd("mm_paper_queue"),
            share_price=round(mm_q_eq / mm_q_sc, 6) if mm_q_sc > 0 else 1.0,
            sharpe_90d=mm_q_sh,
            beta_btc=mm_q_beta,
        )

    for extra_key, extra_cat in (
        ("boros_paper", "Rates"),
        ("micro_alpha_paper", "MicroAlpha"),
        ("xsec_alpha_paper", "Market Neutral"),
        ("xs_funding_shock_paper", "Market Neutral"),
        ("xs_session_vol_paper", "Market Neutral"),
        ("xs_clv_pressure_paper", "Market Neutral"),
        ("xs_funding_vr_paper", "Market Neutral"),
        ("listing_short_paper", "Event Driven"),
        ("promoted_alpha_pool_paper", "Market Neutral"),
    ):
        extra_st = overview.get(extra_key)
        if isinstance(extra_st, dict):
            es = extra_st.get("summary") if isinstance(extra_st.get("summary"), dict) else extra_st
            es_eq = _num(es.get("equity_usd"))
            if es_eq is None:
                continue
            es_sc = _num(es.get("starting_capital_usd")) or 50_000.0
            es_ret = _num(es.get("return_pct"))
            if es_ret is None:
                es_ret = round((es_eq - es_sc) / es_sc * 100.0, 4) if es_sc > 0 else 0.0
            es_pos = es.get("open_positions")
            if es_pos is None:
                es_pos = len(extra_st.get("positions") or {})
            es_lev = _num(es.get("leverage"))
            if es_lev is None:
                es_lev = _num(extra_st.get("gross_leverage")) or 0.0
            es_live_apr = boros_live_apr if extra_key == "boros_paper" else 0.0
            _emit_strategy_row(
                b,
                strategy=extra_key,
                category=extra_cat,
                mode="paper",
                status_ok=True,
                equity_usd=es_eq,
                starting_capital_usd=es_sc,
                return_pct=es_ret,
                net_return_pct=es_ret,
                net_pnl_usd=_num(es.get("net_pnl_usd")) if _num(es.get("net_pnl_usd")) is not None else round(es_eq - es_sc, 2),
                funding_pnl_usd=_num(es.get("funding_pnl_usd")) if _num(es.get("funding_pnl_usd")) is not None else (_num(extra_st.get("cum_funding_usd")) or 0.0),
                costs_usd=_num(es.get("costs_usd")) if _num(es.get("costs_usd")) is not None else (_num(extra_st.get("cum_costs_usd")) or 0.0),
                live_apr_pct=es_live_apr,
                open_positions=int(es_pos),
                leverage=es_lev,
                max_dd_pct=_num(es.get("max_dd_pct")) or 0.0,
                current_dd_pct=_num(es.get("current_dd_pct")),
                share_price=_num(es.get("share_price")) or (round(es_eq / es_sc, 6) if es_sc > 0 else 1.0),
            )
            if extra_key == "boros_paper" and boros_util_pct > 0.0:
                b.emit(
                    "hl_strategy_capacity_utilization_pct",
                    boros_util_pct,
                    help_text="Strategy L2 Capacity Utilization %",
                    labels={"strategy": "boros_paper"},
                )

    if hlp_apr_val is not None or hlp_tvl_val is not None:
        _emit_strategy_row(
            b,
            strategy="hlp_benchmark",
            category="Benchmark",
            mode="mainnet",
            status_ok=True,
            equity_usd=hlp_tvl_val or 0.0,
            starting_capital_usd=hlp_tvl_val or 0.0,
            return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_usd=0.0,
            funding_pnl_usd=0.0,
            costs_usd=0.0,
            live_apr_pct=hlp_apr_val or 0.0,
            open_positions=1,
            leverage=1.0,
            max_dd_pct=0.0,
            share_price=1.0,
        )

    analytics_nav_guards = (
        int(((analytics.get("risk_exposure") or {}).get("total_nav_guard_triggers") or 0))
        if isinstance(analytics, dict)
        else 0
    )
    cdp_nav_guards = int((cdp.get("nav_guard_triggers") or 0)) if isinstance(cdp, dict) else 0
    hp_nav_guards = int((hp.get("nav_guard_triggers") or 0)) if isinstance(hp, dict) else 0
    mm_nav_guards = int((paper.get("nav_guard_triggers") or 0)) if isinstance(paper, dict) else 0
    total_nav_guards = max(
        sp_nav_guards + ap_nav_guards + cdp_nav_guards + hp_nav_guards + mm_nav_guards,
        analytics_nav_guards,
    )
    nav_guard_active = any(
        isinstance(ledger, dict)
        and (
            bool(ledger.get("nav_guard_triggered"))
            or bool((ledger.get("risk_telemetry") or {}).get("nav_guard_triggered"))
        )
        for ledger in (sp, ap_st, cdp, hp, paper)
    )

    pb_doc = overview.get("payback")
    if isinstance(pb_doc, dict):
        for pb_st in pb_doc.get("strategies") or []:
            if not isinstance(pb_st, dict) or not pb_st.get("strategy_id"):
                continue
            pb_lbl = {"strategy": str(pb_st["strategy_id"])}
            b.emit(
                "hl_payback_breakeven_required_usd",
                pb_st.get("breakeven_required_usd"),
                help_text="USD required to reach breakeven including estimated exit fees",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_net_carry_per_day_usd",
                pb_st.get("net_carry_per_day_usd"),
                help_text="Net daily carry velocity USD/day after fees",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_fees_recovered_pct",
                pb_st.get("fees_recovered_pct"),
                help_text="Percentage of total fee budget recovered by earned carry (0-100)",
                labels=pb_lbl,
            )
            b.emit(
                "hl_payback_reserve_notional_usd",
                pb_st.get("reserve_notional_usd"),
                help_text="Idle capital swept into HLP reserve USD for strategy",
                labels=pb_lbl,
            )
            if pb_st.get("eta_breakeven_days") is not None:
                b.emit(
                    "hl_payback_eta_days",
                    pb_st.get("eta_breakeven_days"),
                    help_text="Estimated days to breakeven at current net carry pace",
                    labels=pb_lbl,
                )
        for ch_row in pb_doc.get("churn_detectors") or []:
            if isinstance(ch_row, dict) and ch_row.get("strategy_id") and ch_row.get("fee_to_carry_ratio") is not None:
                b.emit(
                    "hl_payback_fee_to_carry_ratio",
                    ch_row.get("fee_to_carry_ratio"),
                    help_text="Fee burn to gross carry ratio for strategy",
                    labels={"strategy": str(ch_row["strategy_id"])},
                )
        for cs_row in pb_doc.get("closed_summary") or []:
            if isinstance(cs_row, dict) and cs_row.get("strategy_id") and cs_row.get("payback_hit_rate_pct") is not None:
                b.emit(
                    "hl_payback_closed_hit_rate_pct",
                    cs_row.get("payback_hit_rate_pct"),
                    help_text="Share of closed round-trips that covered entry + exit fees (%)",
                    labels={"strategy": str(cs_row["strategy_id"])},
                )
        gl_gate = pb_doc.get("go_live_gate")
        if isinstance(gl_gate, dict) and gl_gate.get("readiness_pct") is not None:
            b.emit(
                "hl_payback_golive_readiness_pct",
                gl_gate.get("readiness_pct"),
                help_text="Mainnet Go-Live Gate readiness percentage across objective criteria (0-100)",
            )

    b.emit("hl_desk_total_paper_equity_usd", round(total_paper_eq, 2), help_text="Sum of standalone paper sleeve equities USD (excludes Master Vault wrapper)")
    b.emit("hl_desk_total_open_positions", total_open_pos, help_text="Total open positions across core portfolio strategies (excludes 0%-weight experiments)")
    b.emit("hl_desk_experimental_open_positions", exp_open_pos, help_text="Total open positions across experimental / sandbox strategies (metamodel, testnet, mm_paper_queue)")
    b.emit(
        "hl_desk_nav_guard_active",
        nav_guard_active,
        help_text="1 if any desk strategy ledger currently has Bounded NAV Sanity Guard active",
    )
    b.emit(
        "hl_desk_nav_guard_triggers_total",
        total_nav_guards,
        metric_type="counter",
        help_text="Total Bounded NAV Sanity Guard triggers across desk ledgers",
    )

    # 13. Extended Observability: Signal Funnel, P&L Bridges, Look-Through, MM Decomposition & Execution Funnel
    diag = diagnostics if isinstance(diagnostics, dict) else {}

    # 13a. Strategy gate rejections, trade exits, hold_hours histogram, and payback/cost ratios
    for strat, reasons_map in (diag.get("gate_rejections") or {}).items():
        if not isinstance(reasons_map, dict):
            continue
        for reason, cnt in reasons_map.items():
            b.emit(
                "hl_strategy_gate_rejections_total",
                cnt,
                metric_type="counter",
                help_text="Total entry candidates rejected by strategy gate",
                labels={"strategy": strat, "reason": reason},
            )
    for strat, exits_map in (diag.get("trade_exits") or {}).items():
        if not isinstance(exits_map, dict):
            continue
        for reason, cnt in exits_map.items():
            b.emit(
                "hl_strategy_trade_exits_total",
                cnt,
                metric_type="counter",
                help_text="Total closed trades by exit reason",
                labels={"strategy": strat, "reason": reason},
            )
    for strat, hold_vals in (diag.get("hold_hours_by_strategy") or {}).items():
        if isinstance(hold_vals, list) and hold_vals:
            b.emit_histogram(
                "hl_strategy_hold_hours",
                hold_vals,
                (1.0, 3.0, 6.0, 12.0, 24.0, 72.0, 168.0),
                help_text="Closed trade holding duration distribution in hours",
                labels={"strategy": strat},
            )
    for strat, ratios in (diag.get("strategy_ratios") or {}).items():
        if not isinstance(ratios, dict):
            continue
        slbl = {"strategy": strat}
        if ratios.get("cost_to_alpha_ratio") is not None:
            b.emit("hl_strategy_cost_to_alpha_ratio", ratios["cost_to_alpha_ratio"], help_text="Cumulative costs to gross alpha ratio", labels=slbl)
        if ratios.get("realized_payback_rate_pct") is not None:
            b.emit("hl_strategy_realized_payback_rate_pct", ratios["realized_payback_rate_pct"], help_text="Share of closed trades that achieved fee payback %", labels=slbl)
    if isinstance(pb_doc, dict):
        for pb_st in pb_doc.get("strategies") or []:
            if isinstance(pb_st, dict) and pb_st.get("strategy_id") and pb_st.get("eta_breakeven_days") is not None:
                b.emit(
                    "hl_strategy_expected_payback_hours",
                    round((_num(pb_st.get("eta_breakeven_days")) or 0.0) * 24.0, 2),
                    help_text="Expected hours to fee payback at current carry velocity",
                    labels={"strategy": str(pb_st["strategy_id"])},
                )

    # 13b. Autopilot P&L Bridge, Rebalance Reasons, Turnover & Look-Through Allocation
    ap_attr = diag.get("autopilot_attribution") if isinstance(diag.get("autopilot_attribution"), dict) else {}
    for s_row in ap_attr.get("sleeves") or []:
        if not isinstance(s_row, dict) or not s_row.get("sleeve"):
            continue
        slbl = {"sleeve": str(s_row["sleeve"])}
        b.emit("hl_autopilot_sleeve_pnl_usd", s_row.get("pnl_itd_usd"), help_text="Autopilot sleeve ITD PnL contribution USD", labels=slbl)
        b.emit("hl_autopilot_actual_weight_pct", s_row.get("actual_weight_pct"), help_text="Autopilot actual sleeve weight %", labels=slbl)
    if isinstance(ap_st, dict) and not ap_attr.get("sleeves"):
        for s_row in ap_st.get("sleeves") or []:
            if isinstance(s_row, dict) and s_row.get("name"):
                b.emit(
                    "hl_autopilot_actual_weight_pct",
                    s_row.get("actual_weight_pct"),
                    help_text="Autopilot actual sleeve weight %",
                    labels={"sleeve": str(s_row["name"])},
                )
    for r_reason, r_cnt in (ap_attr.get("rebalance_reasons") or {}).items():
        b.emit(
            "hl_autopilot_rebalance_reason_total",
            r_cnt,
            metric_type="counter",
            help_text="Autopilot rebalance count by reason",
            labels={"reason": r_reason},
        )
    if ap_attr.get("cum_turnover_usd") is not None:
        b.emit("hl_autopilot_cum_turnover_usd", ap_attr.get("cum_turnover_usd"), help_text="Autopilot cumulative rebalance turnover USD")
    lt = ap_attr.get("lookthrough") if isinstance(ap_attr.get("lookthrough"), dict) else {}
    if lt.get("lookthrough_idle_cash_pct") is not None:
        b.emit("hl_portfolio_lookthrough_idle_cash_pct", lt.get("lookthrough_idle_cash_pct"), help_text="Look-through portfolio idle cash at 0% yield (%)")
    if lt.get("lookthrough_hlp_pct") is not None:
        b.emit("hl_portfolio_lookthrough_hlp_pct", lt.get("lookthrough_hlp_pct"), help_text="Look-through total HLP allocation across master and child sleeves (%)")
    if lt.get("expected_blended_net_apr_pct") is not None:
        b.emit("hl_portfolio_expected_blended_net_apr_pct", lt.get("expected_blended_net_apr_pct"), help_text="Look-through weighted expected net APR %")
    if lt.get("net_btc_beta") is not None:
        b.emit("hl_portfolio_net_btc_beta", lt.get("net_btc_beta"), help_text="Portfolio look-through net BTC beta")

    # 13c. A-S MM v3 Decomposition & Multi-Horizon Markout
    if isinstance(mm_sess_doc, dict) and isinstance(mm_sess_doc.get("summaries"), dict):
        for coin_k, csum in mm_sess_doc["summaries"].items():
            if not isinstance(csum, dict):
                continue
            c_name = str(csum.get("coin") or coin_k)
            for comp_name, field_name in (
                ("spread_capture", "cum_spread_capture_usd"),
                ("adverse_selection", "cum_adverse_selection_usd"),
                ("inventory_mtm", "cum_inventory_mtm_usd"),
                ("maker_fees", "cum_maker_fees_usd"),
                ("funding", "cum_funding_usd"),
            ):
                if csum.get(field_name) is not None:
                    b.emit(
                        "hl_mm_pnl_component_usd",
                        csum.get(field_name),
                        help_text="Market-maker cumulative PnL decomposition USD",
                        labels={"coin": c_name, "component": comp_name},
                    )
            for hz, mk_field in (
                ("1s", "vw_markout_1s_bps"),
                ("5s", "vw_markout_5s_bps"),
                ("15s", "vw_markout_15s_bps"),
                ("30s", "vw_markout_30s_bps"),
                ("60s", "vw_markout_60s_bps"),
            ):
                if csum.get(mk_field) is not None:
                    b.emit(
                        "hl_mm_markout_bps",
                        csum.get(mk_field),
                        help_text="Volume-weighted MM post-fill markout bps by horizon",
                        labels={"coin": c_name, "horizon": hz},
                    )
            if csum.get("quote_lifetime_p50_ms") is not None:
                b.emit("hl_mm_quote_lifetime_p50_ms", csum.get("quote_lifetime_p50_ms"), help_text="MM median quote lifetime ms", labels={"coin": c_name})
            if csum.get("fill_ratio_bid_pct") is not None:
                b.emit("hl_mm_fill_ratio_pct", csum.get("fill_ratio_bid_pct"), help_text="MM quote fill ratio % by side", labels={"coin": c_name, "side": "bid"})
            if csum.get("fill_ratio_ask_pct") is not None:
                b.emit("hl_mm_fill_ratio_pct", csum.get("fill_ratio_ask_pct"), help_text="MM quote fill ratio % by side", labels={"coin": c_name, "side": "ask"})
            if csum.get("lead_pull_saved_bps") is not None:
                b.emit("hl_mm_lead_pull_saved_bps", csum.get("lead_pull_saved_bps"), help_text="Estimated markout saved on lead-lag quote pulls bps", labels={"coin": c_name})

    # 13d. Unified Sleeve Metrics (boros, micro_alpha, crisis_cta, hlp_delta_hedge, hyperevm_yield_stack)
    for sl_name, st_vals in (diag.get("sleeve_stats") or {}).items():
        if not isinstance(st_vals, dict):
            continue
        slbl = {"sleeve": sl_name}
        b.emit("hl_sleeve_equity_usd", st_vals.get("equity_usd"), help_text="Sleeve current equity USD", labels=slbl)
        b.emit("hl_sleeve_cum_costs_usd", st_vals.get("cum_costs_usd"), help_text="Sleeve cumulative costs USD", labels=slbl)
        b.emit("hl_sleeve_deployed_notional_usd", st_vals.get("deployed_notional_usd"), help_text="Sleeve deployed notional/margin USD", labels=slbl)
        b.emit("hl_sleeve_idle_cash_usd", st_vals.get("idle_cash_usd"), help_text="Sleeve undeployed idle cash USD", labels=slbl)
        if st_vals.get("win_rate_pct") is not None:
            b.emit("hl_sleeve_win_rate_pct", st_vals.get("win_rate_pct"), help_text="Sleeve closed-trade win rate %", labels=slbl)
        if st_vals.get("profit_factor") is not None:
            b.emit("hl_sleeve_profit_factor", st_vals.get("profit_factor"), help_text="Sleeve closed-trade profit factor", labels=slbl)

    if isinstance(ap_st, dict):
        cta_st = ap_st.get("cta_state") if isinstance(ap_st.get("cta_state"), dict) else {}
        cta_alloc = _num((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta")) or 0.0
        cta_pnl = _num(cta_st.get("cum_pnl_usd")) or 0.0
        if cta_alloc > 0.0 or cta_pnl != 0.0:
            cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
            cta_base = max(cta_alloc - cta_pnl, 1.0) if cta_alloc > 0.0 else max(cta_eq, 1.0)
            cta_ret = round((cta_pnl / cta_base) * 100.0, 4) if cta_alloc > 0.0 else 0.0
            cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
            _emit_strategy_row(
                b,
                strategy="crisis_cta",
                category="Directional CTA",
                mode="paper",
                status_ok=True,
                equity_usd=cta_eq,
                starting_capital_usd=round(cta_base, 2),
                return_pct=cta_ret,
                net_return_pct=cta_ret,
                net_pnl_usd=round(cta_pnl, 2),
                funding_pnl_usd=0.0,
                costs_usd=_num(cta_st.get("cum_cost_usd")) or 0.0,
                live_apr_pct=0.0,
                open_positions=sum(1 for v in cta_w.values() if abs(_num(v) or 0.0) > 1e-6),
                leverage=round(sum(abs(_num(v) or 0.0) for v in cta_w.values()), 3),
                max_dd_pct=0.0,
                share_price=round(1.0 + cta_ret / 100.0, 6),
            )

    ma_m = dict(diag.get("micro_alpha_metrics")) if isinstance(diag.get("micro_alpha_metrics"), dict) else {}
    if any(ma_m.get(k) is None for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps")):
        ma_ov = overview.get("micro_alpha_paper") if isinstance(overview.get("micro_alpha_paper"), dict) else None
        if isinstance(ma_ov, dict):
            msum = ma_ov.get("summary") if isinstance(ma_ov.get("summary"), dict) else ma_ov
            for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps"):
                if ma_m.get(k) is None and _num(msum.get(k)) is not None:
                    ma_m[k] = _num(msum.get(k))
    if any(ma_m.get(k) is None for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps")):
        liq_doc = (
            overview.get("liq_funding")
            if isinstance(overview.get("liq_funding"), dict)
            else overview.get("liq_funding_alpha")
        )
        if not isinstance(liq_doc, dict) and data_root is not None:
            liq_doc = _read_optional_json(Path(data_root) / "hl_liq_funding_alpha" / "snapshot.json")
        if isinstance(liq_doc, dict):
            raw_rows = liq_doc.get("funding_micro") or liq_doc.get("hourly_funding_micro") or []
            rows = [r for r in raw_rows if isinstance(r, dict)]
            if rows:
                if ma_m.get("avg_pre_slip_bps") is None:
                    pre_vals = [
                        v
                        for r in rows
                        if (
                            v := (
                                _num(r.get("pre_slip_bps"))
                                if _num(r.get("pre_slip_bps")) is not None
                                else _num(r.get("avg_pre_5m_bps"))
                            )
                        )
                        is not None
                    ]
                    if pre_vals:
                        ma_m["avg_pre_slip_bps"] = round(sum(pre_vals) / len(pre_vals), 3)
                if ma_m.get("avg_net_capture_1m_bps") is None:
                    c1_vals = [v for r in rows if (v := _num(r.get("net_capture_1m_bps"))) is not None]
                    if c1_vals:
                        ma_m["avg_net_capture_1m_bps"] = round(sum(c1_vals) / len(c1_vals), 3)
                if ma_m.get("avg_net_capture_5m_bps") is None:
                    c5_vals = [v for r in rows if (v := _num(r.get("net_capture_5m_bps"))) is not None]
                    if c5_vals:
                        ma_m["avg_net_capture_5m_bps"] = round(sum(c5_vals) / len(c5_vals), 3)
    if ma_m.get("avg_pre_slip_bps") is not None:
        b.emit("hl_micro_alpha_avg_pre_slip_bps", ma_m.get("avg_pre_slip_bps"), help_text="Micro-alpha :00 settlement average pre-settlement slippage bps")
    if ma_m.get("avg_net_capture_1m_bps") is not None:
        b.emit("hl_micro_alpha_avg_net_capture_bps", ma_m.get("avg_net_capture_1m_bps"), help_text="Micro-alpha :00 settlement net capture bps", labels={"horizon": "1m"})
    if ma_m.get("avg_net_capture_5m_bps") is not None:
        b.emit("hl_micro_alpha_avg_net_capture_bps", ma_m.get("avg_net_capture_5m_bps"), help_text="Micro-alpha :00 settlement net capture bps", labels={"horizon": "5m"})

    hh_m = diag.get("hlp_hedge_metrics") if isinstance(diag.get("hlp_hedge_metrics"), dict) else {}
    if hh_m.get("hedge_ratio_pct") is not None:
        b.emit("hl_hlp_hedge_ratio_pct", hh_m.get("hedge_ratio_pct"), help_text="HLP delta-hedge effective coverage ratio %")
    if hh_m.get("cum_cost_usd") is not None:
        b.emit("hl_hlp_hedge_cum_cost_usd", hh_m.get("cum_cost_usd"), help_text="HLP delta-hedge cumulative/estimated daily cost USD")
    if hh_m.get("residual_delta_usd") is not None:
        b.emit("hl_hlp_residual_delta_usd", hh_m.get("residual_delta_usd"), help_text="HLP delta-hedge residual directional delta USD")

    ys_doc = overview.get("yield_stack")
    if isinstance(ys_doc, dict):
        for ys_row in ys_doc.get("strategies") or []:
            if isinstance(ys_row, dict) and ys_row.get("name"):
                b.emit(
                    "hl_hyperevm_yield_stack_net_apr_pct",
                    ys_row.get("net_deposit_apr_pct"),
                    help_text="HyperEVM yield stack net deposit APR % by protocol/pool",
                    labels={"strategy": str(ys_row["name"]), "rate_type": str(ys_row.get("rate_type") or "Floating")},
                )

    # 13e. Execution Funnel, Tracking Error Decomposition & Cross-Venue Margin Risk
    exec_orders_map = diag.get("exec_orders_total") if isinstance(diag.get("exec_orders_total"), dict) else {}
    ack_p95_map = diag.get("ack_latency_p95_ms") if isinstance(diag.get("ack_latency_p95_ms"), dict) else {}
    te_comp_map = (
        diag.get("tracking_error_components_bps")
        if isinstance(diag.get("tracking_error_components_bps"), dict)
        else {}
    )
    if not exec_orders_map and data_root is not None:
        try:
            from hl_quant.hl_telemetry_diagnostics import compute_execution_funnel_and_te

            fallback_exec_te = compute_execution_funnel_and_te(Path(data_root), overview=overview)
            if isinstance(fallback_exec_te.get("exec_orders_total"), dict):
                exec_orders_map = fallback_exec_te["exec_orders_total"]
            if not ack_p95_map and isinstance(fallback_exec_te.get("ack_latency_p95_ms"), dict):
                ack_p95_map = fallback_exec_te["ack_latency_p95_ms"]
            if not te_comp_map and isinstance(fallback_exec_te.get("tracking_error_components_bps"), dict):
                te_comp_map = fallback_exec_te["tracking_error_components_bps"]
        except Exception:
            pass
    for venue_k, st_map in exec_orders_map.items():
        if not isinstance(st_map, dict):
            continue
        for st_name, cnt in st_map.items():
            b.emit(
                "hl_exec_orders_total",
                cnt,
                metric_type="counter",
                help_text="Execution order funnel counts by venue and status",
                labels={"venue": venue_k, "status": st_name},
            )
    for venue_k, f_lats in (diag.get("fill_latencies_ms") or {}).items():
        if isinstance(f_lats, list) and f_lats:
            b.emit_histogram(
                "hl_exec_time_to_fill_ms",
                f_lats,
                (50.0, 200.0, 1000.0, 5000.0, 30000.0),
                help_text="Order time-to-fill latency distribution ms",
                labels={"venue": venue_k},
            )
    for venue_k, ack_p95 in ack_p95_map.items():
        b.emit("hl_exec_order_ack_latency_p95_ms", ack_p95, help_text="Order acknowledgement p95 latency ms", labels={"venue": venue_k})
    for te_comp, te_bps in te_comp_map.items():
        b.emit(
            "hl_exec_tracking_error_component_bps",
            te_bps,
            help_text="Paper-vs-Live tracking error decomposition bps",
            labels={"component": te_comp},
        )
    for venue_k, hr_pct in (diag.get("venue_margin_headroom_pct") or {}).items():
        b.emit("hl_venue_margin_headroom_pct", hr_pct, help_text="Available margin headroom % per venue", labels={"venue": venue_k})
    for venue_k, disc_cnt in (diag.get("venue_ws_disconnects_total") or {}).items():
        b.emit("hl_venue_ws_disconnects_total", disc_cnt, metric_type="counter", help_text="WebSocket disconnect count by venue", labels={"venue": venue_k})
    evm_doc = overview.get("hyperevm") if isinstance(overview.get("hyperevm"), dict) else overview.get("hyperevm_defi")
    if not isinstance(evm_doc, dict) and data_root is not None:
        evm_doc = _read_optional_json(Path(data_root) / "hl_hyperevm_defi" / "snapshot.json")
    rpc_p95 = _num(diag.get("hyperevm_rpc_latency_p95_ms"))
    if rpc_p95 is None and isinstance(evm_doc, dict):
        rpc_p95 = _num(evm_doc.get("rpc_latency_p95_ms"))
        if rpc_p95 is None:
            chain_doc = evm_doc.get("chain")
            if isinstance(chain_doc, dict):
                rpc_p95 = _num(chain_doc.get("rpc_latency_p95_ms"))
                if rpc_p95 is None:
                    rpc_p95 = _num(chain_doc.get("rpc_latency_ms"))
    if rpc_p95 is not None:
        b.emit("hl_hyperevm_rpc_latency_p95_ms", rpc_p95, help_text="HyperEVM RPC p95 latency ms")

    # 13f. Doctor Invariants, Capital-Adjusted ROE, Idle Cash, Premature Exits & Gate Pass Rates
    doc_sum = diag.get("doctor_summary") if isinstance(diag.get("doctor_summary"), dict) else {}
    if doc_sum:
        b.emit("hl_doctor_critical_checks_total", doc_sum.get("crit", 0), help_text="Number of CRITICAL invariant checks from /diagnostics/doctor")
        b.emit("hl_doctor_warning_checks_total", doc_sum.get("warn", 0), help_text="Number of WARNING invariant checks from /diagnostics/doctor")

    inv_sum = diag.get("invariants_summary") if isinstance(diag.get("invariants_summary"), dict) else {}
    if inv_sum or isinstance(overview.get("active_anomalies"), list):
        crit_inv = inv_sum.get("critical") if inv_sum.get("critical") is not None else inv_sum.get("critical_failed")
        warn_inv = inv_sum.get("warning") if inv_sum.get("warning") is not None else inv_sum.get("warning_failed")
        if crit_inv is None or warn_inv is None:
            anoms = overview.get("active_anomalies") or []
            crit_inv = sum(
                1 for a in anoms if isinstance(a, dict) and str(a.get("severity") or "").lower() == "critical"
            )
            warn_inv = sum(
                1 for a in anoms if isinstance(a, dict) and str(a.get("severity") or "").lower() == "warning"
            )
        b.emit(
            "hl_anomaly_invariants_failed_total",
            crit_inv,
            help_text="Count of failed quantitative system invariants (INV-01..INV-12) by severity",
            labels={"severity": "critical"},
        )
        b.emit(
            "hl_anomaly_invariants_failed_total",
            warn_inv,
            help_text="Count of failed quantitative system invariants (INV-01..INV-12) by severity",
            labels={"severity": "warning"},
        )

    pos_excess_roe_rows = diag.get("position_excess_roe_vs_tier0")
    if pos_excess_roe_rows is None and (
        data_root is not None
        or any(
            isinstance(overview.get(s), dict) and isinstance(overview[s].get("positions"), dict) and overview[s]["positions"]
            for s in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper")
        )
    ):
        try:
            from hl_quant.hl_telemetry_diagnostics import iter_open_positions_excess_roe

            pos_excess_roe_rows = iter_open_positions_excess_roe(
                Path(data_root) if data_root is not None else Path("__no_data_root__"),
                overview=overview,
            )
        except Exception:
            pos_excess_roe_rows = []
    for roe_item in pos_excess_roe_rows or []:
        if isinstance(roe_item, dict) and roe_item.get("strategy") and roe_item.get("coin"):
            b.emit(
                "hl_position_excess_roe_vs_tier0_pct",
                roe_item.get("excess_roe_pct"),
                help_text="Open carry position ROE on locked capital minus Tier-0 lending benchmark %",
                labels={"strategy": str(roe_item["strategy"]), "coin": str(roe_item["coin"])},
            )

    for s_id, idle_u in (diag.get("sleeve_idle_uninvested_cash_usd") or {}).items():
        b.emit(
            "hl_sleeve_idle_uninvested_cash_usd",
            idle_u,
            help_text="Uninvested 0%-yield cash inside strategy sleeve USD",
            labels={"strategy": str(s_id)},
        )

    for s_id, prem_cnt in (diag.get("trade_premature_exits_24h") or {}).items():
        b.emit(
            "hl_trade_premature_exits_24h_total",
            prem_cnt,
            help_text="Closed trades in last 24h exiting before 25% of fee-payback horizon without stop-loss",
            labels={"strategy": str(s_id)},
        )

    mm_dm = diag.get("mm_diagnostics_metrics") if isinstance(diag.get("mm_diagnostics_metrics"), dict) else {}
    for coin_k, ic_v in (mm_dm.get("tkan_active_ic_by_coin") or {}).items():
        b.emit("hl_mm_tkan_active_ic", ic_v, help_text="Active T-KAN microprice IC by coin", labels={"coin": str(coin_k)})
    if mm_dm.get("active_quoting_ratio") is not None:
        b.emit("hl_mm_active_quoting_ratio", mm_dm.get("active_quoting_ratio"), help_text="Share of MM universe coins actively quoting (not paused)")
    if mm_dm.get("horizon_to_calib_ratio") is not None:
        b.emit("hl_mm_horizon_to_calib_ratio", mm_dm.get("horizon_to_calib_ratio"), help_text="Ratio of median quote lifetime to toxicity calibration window")

    if diag.get("autopilot_target_jump_turnover_24h_pct") is not None:
        b.emit("hl_autopilot_target_jump_turnover_24h_pct", diag.get("autopilot_target_jump_turnover_24h_pct"), help_text="Autopilot 24h rebalance turnover % driven by optimizer target jumps")
    if diag.get("autopilot_unattributed_pnl_abs_usd") is not None:
        b.emit("hl_autopilot_unattributed_pnl_abs_usd", diag.get("autopilot_unattributed_pnl_abs_usd"), help_text="Absolute unattributed master vault PnL USD")

    ap_max_nav_move = _num(diag.get("autopilot_max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None:
        ap_max_nav_move = _num(ap_attr.get("max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None and isinstance(ap_st, dict):
        ap_rt_mv = ap_st.get("risk_telemetry") if isinstance(ap_st.get("risk_telemetry"), dict) else {}
        ap_max_nav_move = _num(ap_st.get("max_sleeve_nav_move_24h_pct"))
        if ap_max_nav_move is None:
            ap_max_nav_move = _num(ap_rt_mv.get("max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None and (
        isinstance(ap_st, dict) or bool(ap_attr) or diag.get("autopilot_target_jump_turnover_24h_pct") is not None
    ):
        ap_max_nav_move = 0.0
    if ap_max_nav_move is not None:
        b.emit(
            "hl_autopilot_max_sleeve_nav_move_24h_pct",
            max(0.0, ap_max_nav_move),
            help_text="Maximum 24h sleeve NAV percentage move used to gate Autopilot target-jump churn alerts",
        )

    ap_unattr_thresh = _num(diag.get("autopilot_unattributed_pnl_threshold_usd"))
    if ap_unattr_thresh is None and (
        isinstance(ap_st, dict) or bool(ap_attr) or diag.get("autopilot_unattributed_pnl_abs_usd") is not None
    ):
        ap_recon = ap_attr.get("reconciliation") if isinstance(ap_attr.get("reconciliation"), dict) else {}
        sum_sl_pnl = _num(ap_recon.get("sum_sleeve_pnl_usd"))
        if sum_sl_pnl is None and isinstance(ap_attr.get("sleeves"), list) and ap_attr["sleeves"]:
            sum_sl_pnl = sum(
                _num(s.get("pnl_itd_usd")) or 0.0 for s in ap_attr["sleeves"] if isinstance(s, dict)
            )
        if sum_sl_pnl is None and isinstance(ap_st, dict):
            ap_ge = _num(ap_st.get("gross_equity_usd"))
            ap_sc = _num(ap_st.get("starting_capital_usd"))
            if ap_ge is not None and ap_sc is not None:
                sum_sl_pnl = ap_ge - ap_sc
        ap_unattr_thresh = round(0.02 * abs(sum_sl_pnl or 0.0) + 5.0, 2)
    if ap_unattr_thresh is not None:
        b.emit(
            "hl_autopilot_unattributed_pnl_threshold_usd",
            max(5.0, ap_unattr_thresh),
            help_text="Dynamic Doctor INV-01 tolerance threshold (0.02 * |gross_sleeve_pnl| + $5) for Autopilot unattributed PnL USD",
        )

    for acct_k, delta_pct in (diag.get("live_unhedged_residual_delta_pct") or {}).items():
        b.emit(
            "hl_live_unhedged_residual_delta_pct",
            delta_pct,
            help_text="Live account net residual delta % from asymmetric ALO fills",
            labels={"account": str(acct_k)},
        )

    for s_id, pr_pct in (diag.get("gate_pass_rate_24h_pct") or {}).items():
        b.emit(
            "hl_gate_pass_rate_24h_pct",
            pr_pct,
            help_text="Strategy signal gate pass rate % over 24h",
            labels={"strategy": str(s_id)},
        )

    # 14. Architecture v2.1/v2.2 Read-Only JSON Telemetry Gauges (strictly :ro safe, zero sqlite3)
    resolved_v2: dict[str, Any] | None = None
    if include_v2_architecture:
        if isinstance(v2_architecture, dict):
            resolved_v2 = v2_architecture
        elif isinstance(overview.get("v2_architecture"), dict):
            resolved_v2 = overview["v2_architecture"]
        elif data_root is not None:
            resolved_v2 = read_v2_architecture_summary(Path(data_root), now_utc=now)
        _emit_realtime_v2_metrics(
            b,
            resolved_v2,
            data_root=data_root,
            api_http_metrics=api_http_metrics,
        )

    # 15. Silent-Degradation SLO Gauges (always emitted with safe finite defaults)
    _emit_silent_degradation_slo_metrics(
        b,
        overview=overview,
        diagnostics=diag,
        v2_architecture=resolved_v2,
        data_root=data_root,
    )

    # 16. RL Ensemble, MM Fresh Calibration, Autopilot Idle Capital & OrderLedger Size Gauges (read-only safe)
    _emit_live_health_and_rl_metrics(b, data_root=data_root)

    return b.render()


def _emit_live_health_and_rl_metrics(
    b: Any,
    *,
    data_root: Path | str | None = None,
) -> None:
    """Emit read-only gauges for RL ensemble status, fresh MM calibration, idle capital, and ledger size."""
    root = Path(data_root) if data_root is not None else None
    rl_components = 0.0
    rl_netting_pct = 0.0
    rl_coins_active = 0.0
    promoted_total = 0.0
    promoted_active = 0.0
    promoted_quarantined = 0.0
    promoted_netting_pct = 0.0
    promoted_grad_stage = 0.0
    promoted_grad_cap_pct = 0.0
    mm_fresh_cal = 0.0
    ap_idle_weight = 0.0
    ledger_mb = 0.0

    if root is not None:
        xs_doc = _read_optional_json(root / "hl_xsec_alpha_paper" / "state.json")
        if isinstance(xs_doc, dict):
            xs_meta = (
                xs_doc.get("last_signal_meta")
                if isinstance(xs_doc.get("last_signal_meta"), dict)
                else (xs_doc.get("last_meta") if isinstance(xs_doc.get("last_meta"), dict) else {})
            )
            rl_components = float(_num(xs_meta.get("rl_ensemble_active_components")) or 0.0)
            rl_netting_pct = float(_num(xs_meta.get("rl_ensemble_internal_netting_pct")) or 0.0)
            xs_pos = xs_doc.get("positions")
            if isinstance(xs_pos, dict):
                rl_coins_active = float(len(xs_pos))

        mm_uni = _read_optional_json(root / "hl_mm_universe.json")
        if isinstance(mm_uni, dict) and isinstance(mm_uni.get("fresh_calibrated_coins"), list):
            mm_fresh_cal = float(len(mm_uni["fresh_calibrated_coins"]))

        from hl_quant.hl_promoted_alpha_pool import build_promoted_alphas_view

        pool_doc = build_promoted_alphas_view(root)
        if isinstance(pool_doc, dict):
            promoted_total = float(_num(pool_doc.get("total_models")) or 0.0)
            promoted_active = float(_num(pool_doc.get("active_models")) or 0.0)
            promoted_quarantined = float(_num(pool_doc.get("quarantined_models")) or 0.0)
            promoted_netting_pct = float(_num(pool_doc.get("internal_netting_pct")) or 0.0)
            grad_doc = pool_doc.get("graduation") if isinstance(pool_doc.get("graduation"), dict) else {}
            promoted_grad_stage = float(_num(grad_doc.get("stage_code")) or 0.0)
            promoted_grad_cap_pct = float(_num(grad_doc.get("cap_weight_pct")) or 0.0)

        ap_doc = _read_optional_json(root / "hl_autopilot" / "state.json")
        if isinstance(ap_doc, dict):
            act_w = ap_doc.get("actual_weights") if isinstance(ap_doc.get("actual_weights"), dict) else {}
            dep_f = (
                ap_doc.get("last_sleeve_deployed_fracs")
                if isinstance(ap_doc.get("last_sleeve_deployed_fracs"), dict)
                else {}
            )
            reserve_keys = {"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta"}
            for s_key, w_val in act_w.items():
                if str(s_key) in reserve_keys:
                    continue
                w_num = float(_num(w_val) or 0.0)
                if w_num <= 0.0:
                    continue
                d_num = float(_num(dep_f.get(s_key)) or 0.0)
                if d_num <= 1e-6:
                    ap_idle_weight += w_num

        for ledger_name in ("order_ledger.sqlite3", "ledger.sqlite3"):
            ledger_path = root / "hl_order_ledger" / ledger_name
            try:
                if ledger_path.is_file():
                    ledger_mb = round(ledger_path.stat().st_size / 1_000_000.0, 4)
                    break
            except OSError:
                ledger_mb = 0.0

    b.emit(
        "hl_rl_ensemble_active_components",
        rl_components,
        help_text="Number of active orthogonal RL alpha components in xsec_alpha_paper (target 4)",
    )
    b.emit(
        "hl_rl_ensemble_internal_netting_pct",
        rl_netting_pct,
        help_text="Internal cross-component netting efficiency (%) inside the 4-champion RL alpha ensemble",
    )
    b.emit(
        "hl_rl_ensemble_coins_active",
        rl_coins_active,
        help_text="Number of active coin positions held by the RL alpha ensemble sleeve",
    )
    b.emit(
        "hl_promoted_alpha_pool_models_count",
        promoted_total,
        help_text="Total verified participant neutral alpha models registered in the promoted alpha pool",
    )
    b.emit(
        "hl_promoted_alpha_pool_active_models",
        promoted_active,
        help_text="Number of active non-quarantined promoted alpha models contributing live signals",
    )
    b.emit(
        "hl_promoted_alpha_pool_quarantined_models",
        promoted_quarantined,
        help_text="Number of promoted alpha models currently quarantined by live drawdown/Sharpe/beta guards",
    )
    b.emit(
        "hl_promoted_alpha_pool_internal_netting_pct",
        promoted_netting_pct,
        help_text="Internal cross-model netting efficiency (%) inside the promoted neutral alpha pool",
    )
    b.emit(
        "hl_promoted_alpha_pool_graduation_stage",
        promoted_grad_stage,
        help_text="Autopilot graduation stage of promoted_alpha_pool_paper (0=shadow, 1=sandbox, 2=core)",
    )
    b.emit(
        "hl_promoted_alpha_pool_autopilot_cap_pct",
        promoted_grad_cap_pct,
        help_text="Effective Autopilot capital allocation cap (%) unlocked for promoted_alpha_pool_paper",
    )
    b.emit(
        "hl_mm_fresh_calibrated_coins",
        mm_fresh_cal,
        help_text="Count of freshly calibrated non-toxic MM coins in hl_mm_universe.json",
    )
    b.emit(
        "hl_autopilot_idle_capital_weight",
        round(ap_idle_weight, 6),
        help_text="Fraction of Autopilot NAV sitting in trading sleeves with zero active deployment",
    )
    b.emit(
        "hl_order_ledger_db_size_mb",
        ledger_mb,
        help_text="Current SQLite OrderLedger database file size in megabytes",
    )


def build_openmetrics_text(
    data_root: Path | str | None = None,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    v2_architecture: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
    include_v2_architecture: bool = True,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Convenience OpenMetrics text entrypoint delegating to :func:`render_prometheus_metrics`."""
    return render_prometheus_metrics(
        overview if isinstance(overview, dict) else {},
        analytics=analytics,
        diagnostics=diagnostics,
        v2_architecture=v2_architecture,
        data_root=data_root,
        now_utc=now_utc,
        include_v2_architecture=include_v2_architecture,
        api_http_metrics=api_http_metrics,
    )
