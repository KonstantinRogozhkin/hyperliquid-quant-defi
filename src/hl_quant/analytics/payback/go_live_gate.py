"""Go-Live gate: the objective readiness criteria before Mainnet real-capital execution."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from hl_quant.analytics.payback.rows import SANDBOX_PAPER_STRATEGY_IDS, _fmt_signed_usd
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import lenient_float as _sf
from hl_quant.portfolio.payback_bridge import gate_fee_ratio


class _FundRecord(NamedTuple):
    days: float
    start: float
    eq: float
    net_pct: float
    dd_pct: float
    pace: float
    fee_ratio: float | None
    one_off_en: str
    one_off_ru: str


class _ClosedDeals(NamedTuple):
    closed: int
    paid: int
    all_closed: int
    all_paid: int
    hit_rate_pct: float


def _fund_max_drawdown_pct(
    ap: dict[str, Any], ov: dict[str, Any], *, ap_start: float, ap_net_pct: float, autopilot_max_dd_pct: float | None
) -> float:
    """True peak-to-trough MaxDD including the starting capital in the running peak (parity with ``/analytics``)."""
    ap_dd_candidates: list[float] = [abs(min(0.0, ap_net_pct))]
    ap_hist = ap["history"] if isinstance(ap.get("history"), list) else []
    if ap_hist and ap_start > 0.0:
        h_peak = float(ap_start)
        h_max_dd = 0.0
        for h_pt in ap_hist:
            if not isinstance(h_pt, dict):
                continue
            h_eq = _sf(h_pt.get("equity_usd"), 0.0)
            if h_eq <= 0.0:
                continue
            if h_eq > h_peak:
                h_peak = h_eq
            elif h_peak > 0.0:
                h_max_dd = max(h_max_dd, (h_peak - h_eq) / h_peak * 100.0)
        if h_max_dd > 0.0:
            ap_dd_candidates.append(h_max_dd)
    if autopilot_max_dd_pct is not None and math.isfinite(float(autopilot_max_dd_pct)):
        ap_dd_candidates.append(max(0.0, float(autopilot_max_dd_pct)))
    if ap.get("max_drawdown_pct") is not None:
        ap_dd_candidates.append(max(0.0, _sf(ap.get("max_drawdown_pct"), 0.0)))
    ap_ov_st = dict_or_empty(ov.get("autopilot"))
    hwm_sp = max(1.0, _sf(ap_ov_st.get("hwm_net_share_price"), 0.0))
    cur_sp = _sf(ap_ov_st.get("net_share_price"), 0.0)
    if cur_sp > 0.0 and hwm_sp > cur_sp:
        ap_dd_candidates.append((hwm_sp - cur_sp) / hwm_sp * 100.0)
    hwm_g_sp = max(1.0, _sf(ap_ov_st.get("hwm_gross_share_price"), 0.0))
    cur_g_sp = _sf(ap_ov_st.get("gross_share_price"), 0.0)
    if cur_g_sp > 0.0 and hwm_g_sp > cur_g_sp:
        ap_dd_candidates.append((hwm_g_sp - cur_g_sp) / hwm_g_sp * 100.0)
    return round(max(ap_dd_candidates), 2)


def _fund_record(
    strategies: list[dict[str, Any]],
    churn_detectors: list[dict[str, Any]],
    ov: dict[str, Any],
    autopilot_max_dd_pct: float | None,
) -> _FundRecord:
    ap_churn = next((c for c in churn_detectors if c.get("strategy_id") == "autopilot"), None) or {}
    ap = next((s for s in strategies if s.get("strategy_id") == "autopilot"), strategies[0] if strategies else {})
    ap_days = _sf(ap_churn.get("days_observed"), _sf(ap.get("days_observed"), 0.0))
    ap_start = _sf(ap.get("starting_capital_usd"), 250_000.0)
    ap_eq = _sf(ap.get("current_equity_usd"), ap_start)
    ap_net_pct = _sf(ap.get("net_delta_pct"), 0.0)
    ap_dd_pct = _fund_max_drawdown_pct(
        ap, ov, ap_start=ap_start, ap_net_pct=ap_net_pct, autopilot_max_dd_pct=autopilot_max_dd_pct
    )
    ap_pace = _sf(ap.get("net_carry_per_day_usd"), 0.0)
    f2c_val, ap_pace, one_off_en, one_off_ru = gate_fee_ratio(ap_churn, ap_pace)
    return _FundRecord(ap_days, ap_start, ap_eq, ap_net_pct, ap_dd_pct, ap_pace, f2c_val, one_off_en, one_off_ru)


def _closed_deals(
    closed_summary: list[dict[str, Any]],
    *,
    rolling_paper_deals: list[dict[str, Any]] | None,
    rolling_window_days: float,
    rolling_max_deals: int,
    now_ms: int | None,
    excluded_strategy_ids: set[str] | frozenset[str] | None,
    cohort_cutoff_ms: int,
) -> _ClosedDeals:
    """Closed paper deals of the rolling window (without a journal: of all time) and how many paid their costs back."""
    excl = set(excluded_strategy_ids) if excluded_strategy_ids is not None else set(SANDBOX_PAPER_STRATEGY_IDS)
    excl.add("testnet_alo_live")
    paper_closed = [c for c in closed_summary if str(c.get("strategy_id") or "") not in excl]
    all_closed = sum(int(_sf(c.get("closed_count"), 0.0)) for c in paper_closed)
    all_paid = sum(int(_sf(c.get("paid_back_count"), 0.0)) for c in paper_closed)

    if rolling_paper_deals:
        eligible_deals = [
            r
            for r in rolling_paper_deals
            if str(r.get("strategy_id") or "") not in excl
            and (cohort_cutoff_ms <= 0 or int(r.get("_ts_ms") or 0) >= cohort_cutoff_ms)
        ]
        ordered_deals = sorted(
            eligible_deals,
            # Of deals closed at the same instant, the losing ones come first: the cut must not favour a pass.
            key=lambda r: (int(r.get("_ts_ms") or 0), 0 if r.get("paid_back") else 1),
            reverse=True,
        )
        max_deal_ts = max((int(r.get("_ts_ms") or 0) for r in ordered_deals), default=0)
        if max_deal_ts > 0 and rolling_window_days > 0.0:
            window_end_ms = max_deal_ts if now_ms is None else now_ms
            cutoff_ms = window_end_ms - int(rolling_window_days * 86_400_000)
            window_deals = [r for r in ordered_deals if int(r.get("_ts_ms") or 0) >= cutoff_ms][: max(1, rolling_max_deals)]
        else:
            window_deals = ordered_deals[: max(1, rolling_max_deals)]
        tot_closed = len(window_deals)
        tot_paid = sum(1 for r in window_deals if bool(r.get("paid_back")))
        if cohort_cutoff_ms <= 0 and all_closed > 0 and not eligible_deals:
            tot_closed, tot_paid = all_closed, all_paid
    else:
        tot_closed = all_closed
        tot_paid = all_paid

    hit_rate_pct = (tot_paid / tot_closed * 100.0) if tot_closed > 0 else 0.0
    return _ClosedDeals(tot_closed, tot_paid, all_closed, all_paid, hit_rate_pct)


def _fund_criteria(fund: _FundRecord, deals: _ClosedDeals) -> list[dict[str, Any]]:
    c1_pass = fund.days >= 14.0
    c2_pass = deals.closed >= 5 and deals.hit_rate_pct >= 60.0
    c3_pass = fund.eq >= fund.start and fund.dd_pct < 3.0
    c4_pass = fund.fee_ratio is not None and fund.fee_ratio <= 0.50 and fund.pace > 0.0
    return [
        {
            "id": "observation_days",
            "label_en": "Continuous Observation Window",
            "label_ru": "Непрерывное наблюдение",
            "target_en": ">= 14 days",
            "target_ru": ">= 14 дней",
            "actual_en": f"{fund.days:.1f} days",
            "actual_ru": f"{fund.days:.1f} дн.",
            "passed": c1_pass,
            "progress_pct": round(min(100.0, max(0.0, fund.days / 14.0 * 100.0)), 1),
        },
        {
            "id": "closed_hit_rate",
            "label_en": "Closed-Deal Payback Hit-Rate (14d / last 20)",
            "label_ru": "Окупаемость закрытых сделок (14 дн. / посл. 20)",
            "target_en": ">= 60% (>= 5 deals)",
            "target_ru": ">= 60% (>= 5 сделок)",
            "actual_en": (
                f"{deals.paid}/{deals.closed} ({deals.hit_rate_pct:.0f}%)"
                + (f" [all: {deals.all_paid}/{deals.all_closed}]" if deals.all_closed > deals.closed else "")
                if deals.closed > 0
                else "0/0 deals"
            ),
            "actual_ru": (
                f"{deals.paid}/{deals.closed} ({deals.hit_rate_pct:.0f}%)"
                + (f" [всего: {deals.all_paid}/{deals.all_closed}]" if deals.all_closed > deals.closed else "")
                if deals.closed > 0
                else "0/0 сделок"
            ),
            "all_time_closed": deals.all_closed,
            "all_time_paid": deals.all_paid,
            "window_closed": deals.closed,
            "window_paid": deals.paid,
            "passed": c2_pass,
            "progress_pct": round(
                min(100.0, max(0.0, (min(deals.closed, 5) / 5.0 * 40.0) + (min(deals.hit_rate_pct, 60.0) / 60.0 * 60.0)))
                if deals.closed > 0
                else 0.0,
                1,
            ),
        },
        {
            "id": "autopilot_surplus_dd",
            "label_en": "Autopilot Net Surplus & MaxDD",
            "label_ru": "Плюс Автопилота и просадка",
            "target_en": f">= ${fund.start:,.0f} & DD < 3%",
            "target_ru": f">= ${fund.start:,.0f} и DD < 3%",
            "actual_en": f"${fund.eq:,.2f} ({fund.net_pct:+.2f}%, MaxDD {fund.dd_pct:.2f}%)",
            "actual_ru": f"${fund.eq:,.2f} ({fund.net_pct:+.2f}%, MaxDD {fund.dd_pct:.2f}%)",
            "max_drawdown_pct": round(fund.dd_pct, 2),
            "passed": c3_pass,
            "progress_pct": (
                100.0
                if c3_pass
                else round(
                    max(
                        0.0,
                        min(
                            75.0 if fund.dd_pct >= 3.0 else 95.0,
                            (fund.eq / max(fund.start, 1.0)) * (75.0 if fund.dd_pct >= 3.0 else 95.0),
                        ),
                    ),
                    1,
                )
            ),
        },
        {
            "id": "fee_to_carry",
            "label_en": "Fee Churn vs Carry Ratio",
            "label_ru": "Комиссии к доходу кэри",
            "target_en": "<= 0.50x & +carry",
            "target_ru": "<= 0.50x и +кэри",
            "actual_en": (
                f"{fund.fee_ratio:.2f}x ({_fmt_signed_usd(fund.pace)}/d){fund.one_off_en}" if fund.fee_ratio is not None else f"No carry ({_fmt_signed_usd(fund.pace)}/d)"
            ),
            "actual_ru": (
                f"{fund.fee_ratio:.2f}x ({_fmt_signed_usd(fund.pace)}/дн){fund.one_off_ru}" if fund.fee_ratio is not None else f"Нет кэри ({_fmt_signed_usd(fund.pace)}/дн)"
            ),
            "passed": c4_pass,
            "progress_pct": (
                100.0
                if c4_pass
                else (round(min(90.0, max(10.0, 0.50 / max(fund.fee_ratio, 0.50) * 100.0)), 1) if (fund.fee_ratio is not None and fund.pace > 0) else 0.0)
            ),
        },
    ]


def _testnet_criterion(ov: dict[str, Any], testnet_risk: dict[str, Any] | None) -> dict[str, Any]:
    attr = dict_or_empty(ov.get("attribution"))
    alo_fill = _sf(attr.get("real_alo_fill_rate_pct"), 0.0)
    total_fills = int(_sf(attr.get("total_fills"), 0.0))
    tn_risk = testnet_risk if isinstance(testnet_risk, dict) else dict_or_empty(ov.get("testnet_risk"))
    tn_risk_present = bool(
        isinstance(tn_risk, dict)
        and any(
            k in tn_risk and tn_risk.get(k) is not None
            for k in (
                "drawdown_from_peak_pct",
                "drawdown_pct",
                "capital_loss_pct",
                "unmanaged_orphan_positions",
                "equity_usd",
            )
        )
    )
    tn_dd_pct = _sf(tn_risk.get("drawdown_from_peak_pct"), _sf(tn_risk.get("drawdown_pct"), 0.0)) if tn_risk_present else 0.0
    tn_cap_loss_pct = _sf(tn_risk.get("capital_loss_pct"), 0.0) if tn_risk_present else 0.0
    tn_unmanaged_orphans = int(_sf(tn_risk.get("unmanaged_orphan_positions"), 0.0)) if tn_risk_present else 0
    tn_max_dd_gate = 5.0
    tn_worst_dd_pct = max(tn_dd_pct, tn_cap_loss_pct)
    tn_dd_breached = tn_risk_present and tn_worst_dd_pct >= tn_max_dd_gate
    tn_orphans_active = tn_risk_present and tn_unmanaged_orphans > 0
    c5_pass = alo_fill >= 85.0 and total_fills >= 20 and tn_risk_present and not tn_dd_breached and not tn_orphans_active
    return {
        "id": "testnet_alo_quality",
        "label_en": "Testnet ALO Fill Quality & Risk Hygiene",
        "label_ru": "Качество ALO и гигиена риска Testnet",
        "target_en": ">= 85% (>= 20 fills), DD < 5%, 0 orphans",
        "target_ru": ">= 85% (>= 20 сделок), DD < 5%, 0 сирот",
        "actual_en": (
            f"{alo_fill:.1f}% ({total_fills} fills)"
            + (" · No risk telemetry" if not tn_risk_present else "")
            + (f" · {'capital loss' if tn_cap_loss_pct > tn_dd_pct else 'DD'} {tn_worst_dd_pct:.1f}%" if tn_dd_breached else "")
            + (f" · {tn_unmanaged_orphans} orphan(s)" if tn_orphans_active else "")
        ),
        "actual_ru": (
            f"{alo_fill:.1f}% ({total_fills} филл.)"
            + (" · Нет данных риска" if not tn_risk_present else "")
            + (f" · {'потеря капитала' if tn_cap_loss_pct > tn_dd_pct else 'DD'} {tn_worst_dd_pct:.1f}%" if tn_dd_breached else "")
            + (f" · {tn_unmanaged_orphans} сирот" if tn_orphans_active else "")
        ),
        "testnet_risk_telemetry_present": tn_risk_present,
        "testnet_drawdown_pct": round(tn_dd_pct, 2),
        "testnet_capital_loss_pct": round(tn_cap_loss_pct, 2),
        "testnet_unmanaged_orphans": tn_unmanaged_orphans,
        "passed": c5_pass,
        "progress_pct": round(
            (
                min(75.0, max(0.0, alo_fill / 85.0 * 75.0))
                if ((not tn_risk_present) or tn_dd_breached or tn_orphans_active)
                else min(100.0, max(0.0, alo_fill / 85.0 * 100.0))
            )
            if total_fills > 0
            else 0.0,
            1,
        ),
    }


def _operations_criteria(ov: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker, trade-only wallet and the fail-closed global circuit breaker."""
    ws = dict_or_empty(ov.get("worker_status"))
    jobs = [j for j in (ws.get("jobs") or []) if isinstance(j, dict)]
    failed_jobs = sum(1 for j in jobs if str(j.get("state") or "").lower() in ("failed", "error"))
    c6_pass = len(jobs) >= 1 and failed_jobs == 0
    verified = any(
        isinstance(r, dict) and r.get("mode") != "dry_run" and r.get("is_agent_wallet") is True
        for r in (ov.get("testnet_audit_recent") or ov.get("testnet_audit") or [])
    )
    cb_doc = ov["circuit_breaker"] if isinstance(ov.get("circuit_breaker"), dict) else None
    cb_present = cb_doc is not None and ("tripped" in cb_doc)
    cb_tripped = bool(cb_doc.get("tripped")) if cb_doc is not None and cb_present else False
    cb_pass = cb_present and (not cb_tripped)
    return [
        {
            "id": "worker_reliability",
            "label_en": "Worker & Pipeline Reliability",
            "label_ru": "Стабильность воркера",
            "target_en": "0 failed jobs",
            "target_ru": "0 упавших задач",
            "actual_en": f"{failed_jobs}/{len(jobs)} failed" if jobs else "No worker telemetry",
            "actual_ru": f"{failed_jobs}/{len(jobs)} ошибок" if jobs else "Нет телеметрии воркера",
            "passed": c6_pass,
            "progress_pct": 100.0 if c6_pass else 0.0,
        },
        {
            "id": "agent_wallet_verified",
            "label_en": "Trade-Only Agent Wallet",
            "label_ru": "Торговый Agent-кошелёк",
            "target_en": "is_agent_wallet == true",
            "target_ru": "is_agent_wallet == true",
            "actual_en": "Verified (trade-only)" if verified else "Not verified yet",
            "actual_ru": "Подтверждён (trade-only)" if verified else "Не подтверждён",
            "passed": verified,
            "progress_pct": 100.0 if verified else 0.0,
        },
        {
            "id": "global_circuit_breaker_clear",
            "label_en": "Global Circuit Breaker Clear",
            "label_ru": "Глобальный стоп-кран снят",
            "target_en": "tripped == false",
            "target_ru": "tripped == false",
            "actual_en": "Tripped" if cb_tripped else ("Clear" if cb_present else "No telemetry"),
            "actual_ru": "Сработал" if cb_tripped else ("Чисто" if cb_present else "Нет данных"),
            "passed": cb_pass,
            "progress_pct": 100.0 if cb_pass else 0.0,
        },
    ]


def _reconciliation_criterion(ov: dict[str, Any], reconciliation_bridge: dict[str, Any] | None) -> dict[str, Any]:
    """Fail-closed exchange reconciliation plus the Paper<->Live bridge tracking difference."""
    attr = dict_or_empty(ov.get("attribution"))
    recon_doc = ov["reconciliation"] if isinstance(ov.get("reconciliation"), dict) else None
    recon_present = recon_doc is not None and isinstance(recon_doc.get("ok"), bool)
    recon_ok = bool(recon_doc.get("ok")) if recon_doc is not None and recon_present else False
    bridge_doc = (
        reconciliation_bridge
        if isinstance(reconciliation_bridge, dict)
        else (ov["reconciliation_bridge"] if isinstance(ov.get("reconciliation_bridge"), dict) else None)
    )
    bridge_diff_bps: float | None = None
    bridge_univ_bps: float | None = None
    if isinstance(bridge_doc, dict):
        raw_td = bridge_doc.get("total_tracking_diff_bps")
        if raw_td is not None and math.isfinite(_sf(raw_td, float("nan"))):
            bridge_diff_bps = round(_sf(raw_td, 0.0), 2)
        bridge_comp = dict_or_empty(bridge_doc.get("bridge_components_bps"))
        raw_um = bridge_doc.get("universe_mismatch_bps")
        if raw_um is None:
            raw_um = bridge_comp.get("universe_mismatch_bps")
        if raw_um is not None and math.isfinite(_sf(raw_um, float("nan"))):
            bridge_univ_bps = round(_sf(raw_um, 0.0), 2)
    elif isinstance(attr.get("paper_comparison"), dict):
        pc_td_pct = attr["paper_comparison"].get("tracking_diff_pct")
        if pc_td_pct is not None and math.isfinite(_sf(pc_td_pct, float("nan"))):
            bridge_diff_bps = round(_sf(pc_td_pct, 0.0) * 100.0, 2)
    bridge_max_diff_bps = 250.0
    bridge_breached = bridge_diff_bps is not None and abs(bridge_diff_bps) > bridge_max_diff_bps
    completeness = (bridge_doc or {}).get("data_completeness")
    comparable = (
        bridge_diff_bps is not None
        and (bridge_doc or {}).get("window_applied") is True
        and isinstance(completeness, dict)
        and all(completeness.get(k) is True for k in ("has_paper_comparison", "comparable_sources", "has_window_fills"))
    )
    recon_pass = recon_present and recon_ok and comparable and not bridge_breached
    not_comparable = ("Insufficient matched fills or returns", "Нет сопоставимых исполнений или доходностей")
    if "+" in str(attr.get("signal_source") or ""):  # the bridge compares with one book, see its ``comparable``
        not_comparable = ("Nothing to compare with: the signal mixes several books", "Сравнивать не с чем: сигнал собран из нескольких книг")
    return {
        "id": "reconciliation_clean",
        "label_en": "Exchange Reconciliation Clean",
        "label_ru": "Сверка с биржей без расхождений",
        "target_en": "ok == true & |bridge diff| <= 250 bps",
        "target_ru": "ok == true и |мост| <= 250 б.п.",
        "actual_en": (
            "No telemetry"
            if not recon_present
            else (
                "Drift Detected"
                if not recon_ok
                else (
                    f"Bridge diff {bridge_diff_bps:+.0f} bps"
                    if (comparable and bridge_breached and bridge_diff_bps is not None)
                    else ("Clean" if comparable else not_comparable[0])
                )
            )
        ),
        "actual_ru": (
            "Нет данных"
            if not recon_present
            else (
                "Расхождение"
                if not recon_ok
                else (
                    f"Мост {bridge_diff_bps:+.0f} б.п."
                    if (comparable and bridge_breached and bridge_diff_bps is not None)
                    else ("Чисто" if comparable else not_comparable[1])
                )
            )
        ),
        "bridge_tracking_diff_bps": bridge_diff_bps,
        "bridge_universe_mismatch_bps": bridge_univ_bps,
        "passed": recon_pass,
        "progress_pct": 100.0 if recon_pass else 0.0,
    }


def _build_go_live_gate(
    strategies: list[dict[str, Any]],
    closed_summary: list[dict[str, Any]],
    churn_detectors: list[dict[str, Any]],
    ov: dict[str, Any],
    *,
    rolling_paper_deals: list[dict[str, Any]] | None = None,
    rolling_window_days: float = 14.0,
    rolling_max_deals: int = 20,
    now_ms: int | None = None,
    excluded_strategy_ids: set[str] | frozenset[str] | None = None,
    cohort_cutoff_ms: int = 0,
    testnet_risk: dict[str, Any] | None = None,
    autopilot_max_dd_pct: float | None = None,
    reconciliation_bridge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate objective readiness gates before enabling Mainnet real-capital execution.

    The rolling window of closed deals ends at ``now_ms`` (at the newest deal when no time is given).
    """
    fund = _fund_record(strategies, churn_detectors, ov, autopilot_max_dd_pct)
    deals = _closed_deals(
        closed_summary,
        rolling_paper_deals=rolling_paper_deals,
        rolling_window_days=rolling_window_days,
        rolling_max_deals=rolling_max_deals,
        now_ms=now_ms,
        excluded_strategy_ids=excluded_strategy_ids,
        cohort_cutoff_ms=cohort_cutoff_ms,
    )
    criteria = [
        *_fund_criteria(fund, deals),
        _testnet_criterion(ov, testnet_risk),
        *_operations_criteria(ov),
        _reconciliation_criterion(ov, reconciliation_bridge),
    ]

    passed_count = sum(1 for c in criteria if c["passed"])
    total_count = len(criteria)
    ready = passed_count == total_count
    readiness_pct = round((passed_count / max(total_count, 1)) * 100.0, 1)
    return {
        "ready_for_mainnet": ready,
        "passed_count": passed_count,
        "total_count": total_count,
        "readiness_pct": readiness_pct,
        "summary_en": (
            f"All {total_count} Mainnet Go-Live gates passed — ready for supervised Mainnet review."
            if ready
            else f"{passed_count}/{total_count} gates passed — keep accumulating paper & Testnet evidence before Mainnet."
        ),
        "summary_ru": (
            f"Все {total_count} критериев допуска пройдены — система готова к проверке перед запуском на Mainnet."
            if ready
            else f"Пройдено {passed_count} из {total_count} критериев — продолжаем набор статистики на Paper и Testnet."
        ),
        "criteria": criteria,
    }
