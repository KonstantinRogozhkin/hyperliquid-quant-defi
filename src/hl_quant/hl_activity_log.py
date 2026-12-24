"""Unified, read-only system activity log for the Live Desk "Activity Log" workspace.

Aggregates every action the system records on disk into one chronological, bilingual feed:
testnet executor cycles, MM testnet order audit, circuit breaker state, testnet risk probes,
scheduler job runs, Autopilot rebalances, paper-strategy trades and the running build.

Every event shares one shape (see ``ActivityEvent`` in ``frontend/src/types.ts``)::

    {id, ts_ms, observed_at_utc, level, category, strategy_id, mode,
     title_en, title_ru, detail_en, detail_ru, source, context}

The builder never writes to ``data_root``; redaction of error text and addresses is applied by the
API layer (``sanitize_json``) because free-form error strings only travel inside ``context``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import clean_text
from hl_quant.hl_analytics_risk import _read_parquet_cached, is_dry_run_audit_rec
from hl_quant.hl_diagnostics_doctor import CANONICAL_STRATEGY_MAP, canonical_strategy_id
from hl_quant.common.portfolio_store import portfolio_store

LEVELS: tuple[str, ...] = ("error", "warn", "success", "info")
CATEGORIES: tuple[str, ...] = ("execution", "mm", "risk", "scheduler", "trade", "rebalance", "deploy")
MODES: tuple[str, ...] = ("testnet", "paper", "dry_run", "system")

WORKER_RUNS_FILE = "hl_worker_runs.jsonl"
TESTNET_AUDIT_FILE = "hl_testnet_audit.jsonl"
# ``hl_mm_testnet/``: an MM sharing the executor's address (executor-side jobs read it for foreign orders).
# ``hl_mm_testnet_live/``: the scheduled live MM on its own account; only this operator feed reads it.
MM_AUDIT_FILE = "hl_mm_testnet/mm_audit.jsonl"
MM_LIVE_AUDIT_FILE = "hl_mm_testnet_live/mm_audit.jsonl"

DEFAULT_LIMIT = 500
MAX_LIMIT = 2000
_PER_SOURCE_TAIL = 300
_WORKER_RUNS_SCAN_LIMIT = 5_000
_WORKER_RUNS_NON_OK_CAP = 100
_TRADES_TAIL = 60
_LIST_CAP = 12

TRADE_LEDGERS: tuple[tuple[str, str], ...] = (
    ("spot_perp", "hl_spot_perp_paper/trades.parquet"),
    ("cross_dex", "hl_cross_dex_paper/trades.parquet"),
    ("cex_dex_paper", "hl_cex_dex_paper/trades.parquet"),
    ("stat_arb_paper", "hl_stat_arb_paper/trades.parquet"),
    ("hip3_paper", "hl_hip3_paper/trades.parquet"),
    ("micro_alpha_paper", "hl_micro_alpha_paper/trades.parquet"),
    ("xsec_alpha_paper", "hl_xsec_alpha_paper/trades.parquet"),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper/trades.parquet"),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper/trades.parquet"),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper/trades.parquet"),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper/trades.parquet"),
    ("listing_short_paper", "hl_listing_short_paper/trades.parquet"),
    ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper/trades.parquet"),
    ("boros_paper", "hl_boros_paper/trades.parquet"),
)

_BLOCK_LISTS: tuple[tuple[str, str, str], ...] = (
    ("thin_book_blocked_coins", "thin book", "тонкий стакан"),
    ("oracle_band_blocked_coins", "oracle band", "oracle-band"),
    ("cancel_failed_coins", "cancel failed", "отмена не прошла"),
    ("blocked_isolated_coins", "isolated margin", "isolated-маржа"),
    ("blocked_leverage_coins", "leverage", "плечо"),
    ("allowlist_blocked_coins", "allowlist", "allowlist"),
    ("toxic_asset_blocked_coins", "toxic asset", "токсичный актив"),
)

TailFn = Callable[[Path, int], list[str]]

_MM_DEFINITE_OK: frozenset[str] = frozenset({"resting", "filled", "ok", "success"})


def _f(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _i(value: Any) -> int:
    return int(_f(value))


def _fmt_utc(ts_ms: int) -> str:
    if ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_utc_ms(raw: Any) -> int:
    """Parse ``YYYY-MM-DD HH:MM[:SS][ UTC]`` / ISO-8601 strings into epoch milliseconds (0 on failure)."""
    s = str(raw or "").strip().replace(" UTC", "").replace("Z", "")
    if not s:
        return 0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            return int(datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _tail_records(tail_fn: TailFn, path: Path, limit: int) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(raw_line, record)`` pairs; the raw line is the record's stable identity key."""
    out: list[tuple[str, dict[str, Any]]] = []
    for line in tail_fn(path, limit):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append((line, rec))
    return out


def _row_key(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, default=str)


def _codes(items: Any) -> list[str]:
    """Normalize violation / reason entries (strings or ``{code: ...}`` dicts) to short code strings."""
    if not isinstance(items, (list, tuple)):
        return []
    out: list[str] = []
    for it in items:
        if isinstance(it, dict):
            code = it.get("code") or it.get("type") or it.get("reason")
            if code:
                out.append(str(code)[:80])
        elif isinstance(it, str) and it.strip():
            out.append(it.strip()[:80])
    return out[:_LIST_CAP]


def _str_list(items: Any) -> list[str]:
    if not isinstance(items, (list, tuple)):
        return []
    return [str(x)[:40] for x in items if x is not None][:_LIST_CAP]


def _event(
    *,
    source: str,
    key: str,
    ts_ms: int,
    level: str,
    category: str,
    mode: str,
    title_en: str,
    title_ru: str,
    detail_en: str = "",
    detail_ru: str = "",
    strategy_id: str | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        # Content-derived identity: stable across refreshes even as tail windows slide (inspector keeps selection).
        "id": f"{source}:{ts_ms}:{hashlib.sha1(key.encode('utf-8', 'replace')).hexdigest()[:12]}",
        "ts_ms": int(ts_ms),
        "observed_at_utc": _fmt_utc(int(ts_ms)),
        "level": level if level in LEVELS else "info",
        "category": category,
        # One id per sleeve across sources (e.g. trades ``spot_perp`` and job ``spot_perp`` -> ``spot_perp_paper``)
        # so the strategy facet returns a sleeve's complete activity.
        "strategy_id": canonical_strategy_id(strategy_id) or None,
        "mode": mode if mode in MODES else "system",
        "title_en": title_en,
        "title_ru": title_ru,
        "detail_en": detail_en,
        "detail_ru": detail_ru,
        "source": source,
        "context": context or {},
    }


# --------------------------------------------------------------------------- executor audit


def _audit_tail(
    tail_fn: TailFn, data_root: Path, rel_path: str, hidden: Counter[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Newest ``_PER_SOURCE_TAIL`` records; one more is read to learn that older ones were cut."""
    records = _tail_records(tail_fn, data_root / rel_path, _PER_SOURCE_TAIL + 1)
    hidden[rel_path] += max(0, len(records) - _PER_SOURCE_TAIL)
    return records[-_PER_SOURCE_TAIL:]


def _testnet_audit_events(data_root: Path, tail_fn: TailFn, hidden: Counter[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw, rec in _audit_tail(tail_fn, data_root, TESTNET_AUDIT_FILE, hidden):
        ts_ms = _i(rec.get("ts_ms"))
        if ts_ms <= 0:
            continue
        mode = "dry_run" if is_dry_run_audit_rec(rec) else "testnet"
        status = str(rec.get("status") or "unknown")
        placed = _i(rec.get("placed_count"))
        cancelled = _i(rec.get("cancelled_count"))
        rejected = _i(rec.get("rejected_count"))
        orphans = _i(rec.get("orphan_unwind_count"))
        notional = _f(rec.get("total_notional_usd"))
        violations = _codes(rec.get("violations"))
        blocked = {key: _str_list(rec.get(key)) for key, _, _ in _BLOCK_LISTS}
        blocked = {k: v for k, v in blocked.items() if v}
        counts_en = f"placed {placed} · cancelled {cancelled} · rejected {rejected} · ${notional:,.0f}"
        counts_ru = f"выставлено {placed} · отменено {cancelled} · отклонено {rejected} · ${notional:,.0f}"

        if status == "kill_switch_triggered":
            level = "error"
            title_en, title_ru = "Kill-switch triggered", "Сработал kill-switch"
            derisk = str(rec.get("derisk_mode") or "")
            extra = f" · {', '.join(violations)}" if violations else ""
            detail_en = f"de-risk {derisk or 'n/a'}{extra} · {counts_en}"
            detail_ru = f"de-risk {derisk or 'n/a'}{extra} · {counts_ru}"
        elif status == "order_rejected":
            level = "error"
            title_en, title_ru = f"{rejected} orders rejected", f"Отклонено ордеров: {rejected}"
            reasons = rec.get("rejection_reasons")
            reason_keys = ", ".join(list(reasons.keys())[:5]) if isinstance(reasons, dict) else ""
            detail_en = f"{reason_keys or 'exchange rejected all orders'} · {counts_en}"
            detail_ru = f"{reason_keys or 'биржа отклонила все ордера'} · {counts_ru}"
        elif status == "ok":
            issues_en: list[str] = []
            issues_ru: list[str] = []
            for key, en, ru in _BLOCK_LISTS:
                if key in blocked:
                    coins = ", ".join(blocked[key][:4])
                    issues_en.append(f"{en}: {coins}")
                    issues_ru.append(f"{ru}: {coins}")
            if rejected:
                # Partial rejection: the executor only reports ``order_rejected`` when *every* order fails.
                issues_en.append(f"rejected {rejected}")
                issues_ru.append(f"отклонено {rejected}")
            if orphans:
                issues_en.append(f"orphan unwinds {orphans}")
                issues_ru.append(f"закрытие сирот {orphans}")
            if violations:
                issues_en.append("violations " + ", ".join(violations[:4]))
                issues_ru.append("нарушения " + ", ".join(violations[:4]))
            if issues_en:
                level = "warn"
                title_en, title_ru = (
                    ("Executor cycle with rejections", "Цикл исполнителя с отказами")
                    if rejected
                    else ("Executor cycle with blocks", "Цикл исполнителя с блокировками")
                )
                detail_en = " · ".join(issues_en) + f" · {counts_en}"
                detail_ru = " · ".join(issues_ru) + f" · {counts_ru}"
            elif placed or cancelled:
                level = "success"
                title_en, title_ru = "Executor cycle: orders updated", "Цикл исполнителя: ордера обновлены"
                detail_en, detail_ru = counts_en, counts_ru
            else:
                level = "info"
                title_en, title_ru = "Executor cycle: no changes", "Цикл исполнителя без изменений"
                detail_en, detail_ru = counts_en, counts_ru
        else:
            low = status.lower()
            if "fail" in low or "err" in low:
                level = "error"
            elif any(k in low for k in ("skip", "block", "halt", "noop")):
                level = "warn" if "noop" not in low else "info"
            else:
                level = "info"
            title_en, title_ru = f"Executor: {status}", f"Исполнитель: {status}"
            detail_en, detail_ru = counts_en, counts_ru

        sleeve = canonical_strategy_id(str(rec.get("sleeve_id") or "")) or "testnet_alo"
        context: dict[str, Any] = {
            "status": status,
            "placed_count": placed,
            "cancelled_count": cancelled,
            "rejected_count": rejected,
            "orphan_unwind_count": orphans,
            "total_notional_usd": round(notional, 2),
            "derisk_mode": rec.get("derisk_mode"),
            "violations": violations,
            **blocked,
        }
        for key in ("equity_usd", "free_margin_usd", "drawdown_pct"):
            if rec.get(key) is not None:
                context[key] = round(_f(rec.get(key)), 4)
        events.append(
            _event(
                source=TESTNET_AUDIT_FILE,
                key=raw,
                ts_ms=ts_ms,
                level=level,
                category="execution",
                mode=mode,
                strategy_id=sleeve,
                title_en=title_en,
                title_ru=title_ru,
                detail_en=detail_en,
                detail_ru=detail_ru,
                context=context,
            )
        )
    return events


def _mm_audit_events(
    data_root: Path, tail_fn: TailFn, hidden: Counter[str], rel_path: str = MM_AUDIT_FILE
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw, rec in _audit_tail(tail_fn, data_root, rel_path, hidden):
        ts_ms = _i(rec.get("ts_ms"))
        if ts_ms <= 0:
            continue
        raw_mode = str(rec.get("mode") or "")
        mode = "dry_run" if raw_mode == "dry_run" else "testnet"
        raw_status = str(rec.get("status") or rec.get("action") or "order")
        # Exchange errors arrive as "error:<message>": keep the short status in the title and move the
        # free-form message into ``context.error`` where the API's error-text redaction applies.
        status, _, err_msg = raw_status.partition(":")
        status = status.strip()[:32] or "order"
        err_msg = err_msg.strip()[:200]
        # MM writers persist order attributes under ``rec["order"]`` (PlannedOrder.to_dict); keep flat fallback.
        order = dict_or_empty(rec.get("order"))
        coin = str(rec.get("coin") or order.get("coin") or "?")[:24]
        low = status.lower()
        # Success only for definite acceptance / simulation (mirrors MM ``_is_ambiguous_order_status``):
        # ambiguous_exception:*, invalid_response, unknown etc. mean acceptance is unknown -> warn.
        if low in _MM_DEFINITE_OK or low.startswith("simulated"):
            level = "success"
        elif "err" in low or "reject" in low or "fail" in low:
            level = "error"
        else:
            level = "warn"
        side = order.get("side", rec.get("side"))
        px = next((v for v in (order.get("limit_px"), order.get("px"), rec.get("limit_px"), rec.get("px")) if v is not None), None)
        sz = next((v for v in (order.get("sz"), rec.get("sz")) if v is not None), None)
        reduce_only = order.get("reduce_only", rec.get("reduce_only"))
        parts = [p for p in (str(side) if side is not None else "", f"px {px}" if px is not None else "", f"sz {sz}" if sz is not None else "") if p]
        detail = " · ".join(([err_msg[:120]] if err_msg else []) + parts)
        events.append(
            _event(
                source=rel_path,
                key=raw,
                ts_ms=ts_ms,
                level=level,
                category="mm",
                mode=mode,
                strategy_id="mm_as",
                title_en=f"MM order {status}: {coin}",
                title_ru=f"Ордер MM {status}: {coin}",
                detail_en=detail,
                detail_ru=detail,
                context={
                    "status": status, "error": err_msg or None, "coin": coin, "side": side, "limit_px": px, "sz": sz,
                    "reduce_only": reduce_only, "raw_mode": raw_mode, "oid": rec.get("oid"),
                },
            )
        )
    return events


# --------------------------------------------------------------------------- risk


def _risk_events(data_root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    cb = _read_json(data_root / "circuit_breaker.json")
    if cb is not None:
        reasons = _codes(cb.get("reasons"))
        severity = str(cb.get("severity") or "")
        if cb.get("tripped"):
            ts_ms = _i(cb.get("tripped_at_ms")) or _i(cb.get("evaluated_at_ms"))
            joined = ", ".join(reasons) or "n/a"
            ack = bool(cb.get("manual_ack_required"))
            events.append(
                _event(
                    source="circuit_breaker.json",
                    key=f"tripped:{ts_ms}:{severity}:{','.join(reasons)}",
                    ts_ms=ts_ms,
                    level="error",
                    category="risk",
                    mode="system",
                    strategy_id="autopilot",
                    title_en="Circuit breaker tripped",
                    title_ru="Стоп-кран сработал",
                    detail_en=f"{severity or 'tripped'} · {joined}" + (" · manual ack required" if ack else ""),
                    detail_ru=f"{severity or 'сработал'} · {joined}" + (" · нужен ручной сброс" if ack else ""),
                    context={"severity": severity, "reasons": reasons, "manual_ack_required": ack},
                )
            )
        elif _i(cb.get("evaluated_at_ms")) > 0:
            events.append(
                _event(
                    source="circuit_breaker.json",
                    key=f"clear:{_i(cb.get('evaluated_at_ms'))}",
                    ts_ms=_i(cb.get("evaluated_at_ms")),
                    level="success",
                    category="risk",
                    mode="system",
                    strategy_id="autopilot",
                    title_en="Circuit breaker clear",
                    title_ru="Стоп-кран: чисто",
                    detail_en="all risk checks passed",
                    detail_ru="все риск-проверки пройдены",
                    context={"severity": severity or "ok"},
                )
            )

    risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    if risk is not None and _i(risk.get("observed_at_ms")) > 0:
        dd = _f(risk.get("drawdown_pct"))
        events.append(
            _event(
                source="hl_testnet_risk/latest.json",
                key=f"probe:{_i(risk.get('observed_at_ms'))}",
                ts_ms=_i(risk.get("observed_at_ms")),
                level="warn" if dd >= 3.0 else "info",
                category="risk",
                mode="testnet",
                strategy_id="testnet_alo",
                title_en="Testnet risk probe",
                title_ru="Риск-проба Testnet",
                detail_en=f"drawdown {dd:.2f}%",
                detail_ru=f"просадка {dd:.2f}%",
                context={"drawdown_pct": round(dd, 4), "equity_usd": risk.get("equity_usd")},
            )
        )
    return events


# --------------------------------------------------------------------------- scheduler


_JOB_STRATEGY_OVERRIDES: dict[str, str] = {
    "autopilot_allocator": "autopilot",
    "stat_arb_exit_monitor": "stat_arb_paper",
    "xs_meta_combiner": "xs_meta_combiner",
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
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
    "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
}


def _job_strategy(job: str) -> str | None:
    key = job.strip().lower()
    return _JOB_STRATEGY_OVERRIDES.get(key) or CANONICAL_STRATEGY_MAP.get(key)


def _job_level(state: str) -> str:
    if state == "ok":
        return "success"
    if state == "failed":
        return "error"
    if state in ("interrupted", "degraded"):
        return "warn"
    return "info"


def _scheduler_events(data_root: Path, tail_fn: TailFn, hidden: Counter[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    all_runs = _tail_records(tail_fn, data_root / WORKER_RUNS_FILE, _WORKER_RUNS_SCAN_LIMIT)
    if all_runs:
        if len(all_runs) > _PER_SOURCE_TAIL:
            older_runs = all_runs[:-_PER_SOURCE_TAIL]
            recent_tail = all_runs[-_PER_SOURCE_TAIL:]
            preserved_non_ok = [
                item
                for item in older_runs
                if str(item[1].get("state") or "unknown").strip().lower() != "ok"
            ][-_WORKER_RUNS_NON_OK_CAP:]
            runs = preserved_non_ok + recent_tail
        else:
            runs = all_runs
        hidden[WORKER_RUNS_FILE] += len(all_runs) - len(runs)
    else:
        runs = []
    if runs:
        for raw, rec in runs:
            ts_ms = _i(rec.get("ts_ms"))
            if ts_ms <= 0:
                continue
            job = str(rec.get("job") or "?")[:64]
            state = str(rec.get("state") or "unknown")
            dur = _f(rec.get("duration_s"))
            code = rec.get("exit_code")
            attempts = _i(rec.get("attempts")) or 1
            events.append(
                _event(
                    source=WORKER_RUNS_FILE,
                    key=raw,
                    ts_ms=ts_ms,
                    level=_job_level(state),
                    category="scheduler",
                    mode="system",
                    strategy_id=_job_strategy(job),
                    title_en=f"Job {job}: {state}",
                    title_ru=f"Job {job}: {_STATE_RU.get(state, state)}",
                    detail_en=f"{dur:.1f} s · exit {code} · attempts {attempts}",
                    detail_ru=f"{dur:.1f} с · exit {code} · попыток {attempts}",
                    context={
                        "job": job,
                        "state": state,
                        "exit_code": code,
                        "duration_s": round(dur, 2),
                        "attempts": attempts,
                        "last_error": rec.get("last_error"),
                    },
                )
            )
        return events

    # Fallback for workers that predate the runs ledger: one event per job's last finished run.
    status = _read_json(data_root / "hl_worker_status.json")
    jobs = status.get("jobs") if isinstance(status, dict) else None
    if not isinstance(jobs, list):
        return events
    for job in jobs:
        if not isinstance(job, dict):
            continue
        ts_ms = _parse_utc_ms(job.get("last_finished_at_utc"))
        if ts_ms <= 0:
            continue
        name = str(job.get("name") or "?")[:64]
        state = str(job.get("state") or "unknown")
        events.append(
            _event(
                source="hl_worker_status.json",
                key=f"{job.get('name')}:{job.get('last_finished_at_utc')}",
                ts_ms=ts_ms,
                level=_job_level(state),
                category="scheduler",
                mode="system",
                strategy_id=_job_strategy(name),
                title_en=f"Job {name}: {state}",
                title_ru=f"Job {name}: {_STATE_RU.get(state, state)}",
                detail_en=f"{_f(job.get('last_duration_s')):.1f} s · exit {job.get('last_exit_code')}",
                detail_ru=f"{_f(job.get('last_duration_s')):.1f} с · exit {job.get('last_exit_code')}",
                context={
                    "job": name,
                    "state": state,
                    "exit_code": job.get("last_exit_code"),
                    "duration_s": job.get("last_duration_s"),
                    "runs_ok": job.get("runs_ok"),
                    "runs_failed": job.get("runs_failed"),
                    "last_error": job.get("last_error"),
                },
            )
        )
    return events


_STATE_RU: dict[str, str] = {
    "ok": "успешно",
    "failed": "ошибка",
    "interrupted": "прерван",
    "degraded": "деградация",
    "running": "выполняется",
}


# --------------------------------------------------------------------------- paper ledgers


def _row_ts(row: dict[str, Any]) -> int:
    return _i(row.get("ts_ms")) or _i(row.get("tick_ms"))


def _rebalance_events(data_root: Path, hidden: Counter[str]) -> list[dict[str, Any]]:
    df = _read_parquet_cached(portfolio_store(data_root).rebalances)
    if df is None or df.empty:
        return []
    events: list[dict[str, Any]] = []
    hidden["hl_autopilot/rebalances.parquet"] += max(0, len(df) - _TRADES_TAIL)
    for row in string_records(df.tail(_TRADES_TAIL)):
        ts_ms = _row_ts(row)
        if ts_ms <= 0:
            continue
        reason = clean_text(row.get("reason"), "rebalance")[:60]
        turnover = _f(row.get("turnover_pct"))
        events.append(
            _event(
                source="hl_autopilot/rebalances.parquet",
                key=_row_key(row),
                ts_ms=ts_ms,
                level="success",
                category="rebalance",
                mode="paper",
                strategy_id="autopilot",
                title_en="Autopilot rebalance",
                title_ru="Ребаланс Автопилота",
                detail_en=f"reason {reason} · turnover {turnover:.1f}%",
                detail_ru=f"причина {reason} · оборот {turnover:.1f}%",
                context={"turnover_pct": round(turnover, 2), "rebalance_reason": reason},
            )
        )
    return events


def _recent_trade_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The newest rows plus the newest closes and stops: hourly rebalance rows must not push a stop out."""
    closing = pd.Series(False, index=range(len(df)))
    if "action" in df.columns:
        actions = df["action"].astype(str).str.upper().reset_index(drop=True)
        closing |= actions.str.startswith(("CLOSE", "SETTLEMENT_CLOSE", "EXIT", "UNWIND"))
    for col in ("exit_reason", "reason"):
        if col in df.columns:
            closing |= df[col].astype(str).str.lower().str.contains("stop", regex=False).reset_index(drop=True)
    keep = set(range(max(0, len(df) - _TRADES_TAIL), len(df))) | set(closing.index[closing][-_TRADES_TAIL:])
    return df.iloc[sorted(keep)]


def _trade_events(data_root: Path, hidden: Counter[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for sid, rel in TRADE_LEDGERS:
        df = _read_parquet_cached(data_root / rel)
        if df is None or df.empty:
            continue
        recent = _recent_trade_rows(df)
        hidden[rel] += len(df) - len(recent)
        for row in string_records(recent):
            ts_ms = _row_ts(row)
            if ts_ms <= 0:
                continue
            action = clean_text(row.get("action"), "TRADE").upper()[:32]
            sym = next((t for k in ("pair", "coin", "base_symbol", "spot_pair", "symbol") if (t := clean_text(row.get(k)))), "")[:40]
            pnl = row.get("final_net_pnl_usd")
            pnl_val = _f(pnl, float("nan"))
            pnl_finite = pnl is not None and math.isfinite(pnl_val)
            notional = row.get("leg_notional_usd") if math.isfinite(_f(row.get("leg_notional_usd"), float("nan"))) else row.get("notional_usd")
            notional_val = _f(notional, 0.0)
            parts_en = ([f"PnL {pnl_val:+,.2f} $"] if pnl_finite else []) + ([f"notional ${notional_val:,.0f}"] if notional is not None and notional_val > 0 else [])
            parts_ru = ([f"PnL {pnl_val:+,.2f} $"] if pnl_finite else []) + ([f"объём ${notional_val:,.0f}"] if notional is not None and notional_val > 0 else [])
            why = next((t for k in ("exit_reason", "reason", "entry_type") if (t := clean_text(row.get(k)))), "")[:60]
            if why:
                parts_en.append(why)
                parts_ru.append(why)
            is_close = action.startswith("CLOSE") or action in ("EXIT", "UNWIND")
            events.append(
                _event(
                    source=rel,
                    key=_row_key(row),
                    ts_ms=ts_ms,
                    level="success" if is_close else "info",
                    category="trade",
                    mode="paper",
                    strategy_id=sid,
                    title_en=f"{action} {sym}".strip(),
                    title_ru=f"{action} {sym}".strip(),
                    detail_en=" · ".join(parts_en),
                    detail_ru=" · ".join(parts_ru),
                    context={
                        "action": action,
                        "symbol": sym,
                        "final_net_pnl_usd": round(pnl_val, 4) if pnl_finite else None,
                    },
                )
            )
    return events


def _deploy_events(build_info: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(build_info, dict):
        return []
    ts_ms = _parse_utc_ms(build_info.get("built_at") or build_info.get("built_at_utc"))
    if ts_ms <= 0:
        return []
    sha = str(build_info.get("sha") or build_info.get("git_sha") or "unknown")[:12]
    return [
        _event(
            source="build-info.json",
            key=sha,
            ts_ms=ts_ms,
            level="info",
            category="deploy",
            mode="system",
            title_en=f"Build {sha} deployed",
            title_ru=f"Развёрнута сборка {sha}",
            detail_en="backend + frontend image",
            detail_ru="образ backend + frontend",
            context={"sha": sha},
        )
    ]


# --------------------------------------------------------------------------- public builder


def build_activity_log_payload(
    data_root: Path,
    *,
    tail_fn: TailFn,
    limit: int = DEFAULT_LIMIT,
    build_info: dict[str, Any] | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Return the newest ``limit`` system events (all sources merged, newest first) plus facet counts."""
    eff_limit = min(max(int(limit or DEFAULT_LIMIT), 1), MAX_LIMIT)
    hidden: Counter[str] = Counter()  # records each source holds beyond its own tail
    collectors: list[tuple[str, str, Callable[[], list[dict[str, Any]]]]] = [
        (TESTNET_AUDIT_FILE, "execution", lambda: _testnet_audit_events(data_root, tail_fn, hidden)),
        (MM_AUDIT_FILE, "mm", lambda: _mm_audit_events(data_root, tail_fn, hidden)),
        (MM_LIVE_AUDIT_FILE, "mm", lambda: _mm_audit_events(data_root, tail_fn, hidden, MM_LIVE_AUDIT_FILE)),
        ("circuit_breaker.json + hl_testnet_risk", "risk", lambda: _risk_events(data_root)),
        (WORKER_RUNS_FILE, "scheduler", lambda: _scheduler_events(data_root, tail_fn, hidden)),
        ("hl_autopilot/rebalances.parquet", "rebalance", lambda: _rebalance_events(data_root, hidden)),
        ("paper trades.parquet", "trade", lambda: _trade_events(data_root, hidden)),
        ("build-info.json", "deploy", lambda: _deploy_events(build_info)),
    ]
    events: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for name, category, collect in collectors:
        try:
            got = collect()
            ok = True
        except Exception:  # one corrupt artifact must never blank the whole log
            got, ok = [], False
        events.extend(got)
        sources.append({"source": name, "category": category, "ok": ok, "events": len(got)})

    events.sort(key=lambda e: (-int(e["ts_ms"]), e["id"]))
    try:
        breaker = _circuit_breaker_state(data_root)
    except Exception:
        breaker = None
    seen: Counter[str] = Counter()
    for e in events:  # byte-identical duplicate records still get distinct, deterministic ids
        seen[e["id"]] += 1
        if seen[e["id"]] > 1:
            e["id"] = f"{e['id']}#{seen[e['id']]}"
    total = len(events) + sum(hidden.values())
    events = events[:eff_limit]
    return {
        "generated_at_ms": int(now_ms if now_ms is not None else datetime.now(tz=timezone.utc).timestamp() * 1000),
        "limit": eff_limit,
        "total_available": total,
        "truncated": total > len(events),
        "events": events,
        "counts": {
            "level": dict(Counter(e["level"] for e in events)),
            "category": dict(Counter(e["category"] for e in events)),
            "mode": dict(Counter(e["mode"] for e in events)),
        },
        "sources": sources,
        # Current breaker state, independent of the bounded/truncated history above.
        "circuit_breaker": breaker,
    }


def _circuit_breaker_state(data_root: Path) -> dict[str, Any] | None:
    cb = _read_json(data_root / "circuit_breaker.json")
    if cb is None:
        return None
    return {
        "tripped": bool(cb.get("tripped")),
        "severity": str(cb.get("severity") or ("halted" if cb.get("tripped") else "ok")),
        "manual_ack_required": bool(cb.get("manual_ack_required")),
        "reasons": _codes(cb.get("reasons")),
        "tripped_at_ms": _i(cb.get("tripped_at_ms")) or None,
        "evaluated_at_ms": _i(cb.get("evaluated_at_ms")) or None,
    }
