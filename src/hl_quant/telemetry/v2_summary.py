"""Architecture v2.1/v2.2 compact summaries read strictly from worker-exported atomic JSON files."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.telemetry.core import _int_opt, _num, _read_optional_json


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
