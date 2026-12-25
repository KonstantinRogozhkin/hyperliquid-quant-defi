"""Realized cumulative P&L attribution and pace helpers for Autopilot payback cards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.domain.strategy_registry import strategy_ids_by_engine
from hl_quant.portfolio.sleeve_ledger_costs import _TS_COL_CANDIDATES, _observed_rotation, _post_bootstrap_cost_usd

_RESERVE_SLEEVES = frozenset(
    {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
    }
)


def observed_daily_income(ticks: pd.DataFrame | None, columns: tuple[str, ...], days: float) -> float | None:
    """A book's income per day over the same ticks and span as its rotation cost; ``None`` where that is not observed."""
    if ticks is None or _observed_rotation(ticks, 1.0) == 0.0 or not set(columns) <= set(ticks.columns):
        return None
    ordered = ticks.sort_values(next(c for c in _TS_COL_CANDIDATES if c in ticks.columns)).iloc[1:]
    return float(sum(pd.to_numeric(ordered[c], errors="coerce").fillna(0.0).sum() for c in columns)) / max(days, 1.0)


def recurring_daily_cost(ticks: pd.DataFrame, cost_col: str, span_days: float) -> tuple[float, float]:
    """``(recurring cost per day, one-off cost)`` of a window of the fund's ticks.

    One-off are the days, two at most, that cost over five times the average of the remaining ones: a burst that has
    ended says nothing about the days ahead. A window of less than a week is too short to tell them apart, and so is one
    whose other days cost nothing: a rebalance every ten days is a recurring cost too.
    """
    days = pd.to_datetime(pd.to_numeric(ticks["tick_ms"], errors="coerce"), unit="ms", utc=True).dt.date
    costs = pd.to_numeric(ticks[cost_col], errors="coerce").fillna(0.0).abs()
    daily = sorted((float(v) for v in costs.groupby(days).sum()), reverse=True)
    rest = daily[2:]
    one_off = [d for d in daily[:2] if d > 5.0 * sum(rest) / len(rest)] if len(daily) >= 7 and sum(rest) > 0.0 else []
    return (sum(daily) - sum(one_off)) / max(span_days - len(one_off), 1.0), sum(one_off)


def rebalance_pace(ticks: pd.DataFrame | None, days: float) -> tuple[float, float, float]:
    """``(recurring cost per day, one-off cost, cost per day with the one-off days)`` of the fund's rebalances.

    Over its last 14 days, the first build excluded.
    """
    column = "rebalance_cost_usd"
    if ticks is None or len(ticks) <= 2 or not {column, "tick_ms"} <= set(ticks.columns):
        daily = _post_bootstrap_cost_usd(ticks, column, 0.0) / max(days, 1.0)
        return daily, 0.0, daily
    after_build = ticks.sort_values("tick_ms").iloc[1:]
    end_ms = as_float(after_build["tick_ms"].max())
    window = after_build[after_build["tick_ms"] >= end_ms - 14 * 86_400_000]
    span_days = (end_ms - as_float(window["tick_ms"].min(), end_ms)) / 86_400_000.0
    span_days = max(min(days, 14.0), span_days, 1.0)
    recurring, one_off = recurring_daily_cost(window, column, span_days)
    total = float(pd.to_numeric(window[column], errors="coerce").fillna(0.0).abs().sum())
    return recurring, one_off, total / span_days


def gate_fee_ratio(churn: Mapping[str, Any], pace: float) -> tuple[float | None, float, str, str]:
    """``(costs / carry, carry less costs per day, note EN, note RU)`` of the fund for the Go-Live gate.

    The forecast leaves one-off rebalances out; the gate to real money counts every cost of the window.
    """
    ratio = opt_finite_float(churn.get("fee_to_carry_ratio"))
    costs = opt_finite_float(churn.get("daily_fee_burn_all_costs_usd"))
    if costs is None or costs <= as_float(churn.get("daily_fee_burn_usd")) + 0.005:
        return ratio, pace, "", ""
    carry = as_float(churn.get("daily_carry_usd"))
    ratio = costs / carry if carry > 0.01 else None
    return ratio, carry - costs, ", one-off costs included", ", с разовыми издержками"


def paid_back_count(closed: Sequence[Mapping[str, Any]], closed_count: int, state: Mapping[str, Any] | None) -> int:
    """Closed trades that ended ahead; the book's own counter is used only for closes the journal misses."""
    paid = sum(1 for row in closed if row["paid_back"])
    return paid if len(closed) >= closed_count else max(paid, int(as_float((state or {}).get("payback_achieved_count"))))


def is_realized_carry_sleeve(sleeve_name: str) -> bool:
    """Return True for delta-neutral carry sleeves whose realized PnL belongs in earned carry."""
    return sleeve_name in strategy_ids_by_engine("carry")


def resolve_hlp_reserve_earned_usd(
    autopilot: Mapping[str, Any] | None,
    sleeve_cum_pnl: Mapping[str, Any],
    fallback_earned_usd: float,
) -> float:
    """Prefer realized HLP savings yield from the Autopilot ledger over linear extrapolation."""
    if isinstance(autopilot, Mapping) and "cum_hlp_savings_yield_usd" in autopilot:
        return max(0.0, as_float(autopilot.get("cum_hlp_savings_yield_usd"), 0.0))
    if "hlp_savings_reserve" in sleeve_cum_pnl:
        return max(0.0, as_float(sleeve_cum_pnl.get("hlp_savings_reserve"), 0.0))
    return fallback_earned_usd


def attribute_active_sleeve_pnl(
    s_name: str,
    *,
    sleeve_cum_pnl: Mapping[str, Any],
    attributed: set[str],
    alpha_by_sleeve: dict[str, float],
    sleeve_alpha_price_pnl: Mapping[str, float],
    b_carry: float,
    b_costs: float,
    b_open_c: float,
    live_ratio: float,
    hist_overlap: float,
) -> tuple[float, float, float]:
    """Return ``(earned_carry_delta, alpha_price_pnl_delta, sunk_fees_delta)`` for an active sleeve."""
    if s_name in sleeve_cum_pnl:
        realized = as_float(sleeve_cum_pnl.get(s_name), 0.0)
        attributed.add(s_name)
        if is_realized_carry_sleeve(s_name):
            return realized, 0.0, 0.0
        alpha_by_sleeve[s_name] = round(alpha_by_sleeve.get(s_name, 0.0) + realized, 2)
        return 0.0, realized, 0.0
    alpha_delta = 0.0
    if s_name in sleeve_alpha_price_pnl:
        alpha_delta = float(sleeve_alpha_price_pnl[s_name]) * live_ratio * hist_overlap
        alpha_by_sleeve[s_name] = round(alpha_by_sleeve.get(s_name, 0.0) + alpha_delta, 2)
    carry_delta = b_carry * live_ratio * hist_overlap
    sunk_delta = max(b_open_c * live_ratio, b_costs * live_ratio * hist_overlap)
    return carry_delta, alpha_delta, sunk_delta


def attribute_remaining_autopilot_pnl(
    autopilot: Mapping[str, Any] | None,
    sleeve_cum_pnl: Mapping[str, Any],
    attributed: set[str],
    alpha_by_sleeve: dict[str, float],
) -> tuple[float, float]:
    """Attribute realized cumulative PnL from sleeves currently at 0% weight.

    Returns ``(extra_earned_carry_usd, extra_alpha_price_pnl_usd)``.
    """
    extra_carry = 0.0
    extra_alpha = 0.0
    ap = autopilot if isinstance(autopilot, Mapping) else {}
    for reserve_key, cum_key in (
        ("tier0_lending_reserve", "cum_tier0_lending_yield_usd"),
        ("hlp_savings_reserve", "cum_hlp_savings_yield_usd"),
    ):
        if reserve_key not in attributed and cum_key in ap:
            extra_carry += max(0.0, as_float(ap.get(cum_key), 0.0))
            attributed.add(reserve_key)
    carry_ids = strategy_ids_by_engine("carry")
    for rem_s, rem_v in sorted(sleeve_cum_pnl.items()):
        if rem_s in attributed:
            continue
        rem_pnl = as_float(rem_v, 0.0)
        if abs(rem_pnl) <= 1e-6:
            continue
        if rem_s in carry_ids or rem_s in _RESERVE_SLEEVES:
            extra_carry += rem_pnl
        else:
            extra_alpha += rem_pnl
            alpha_by_sleeve[rem_s] = round(alpha_by_sleeve.get(rem_s, 0.0) + rem_pnl, 2)
    return extra_carry, extra_alpha


def is_metamodel_disabled(
    mm_state: Mapping[str, Any] | None,
    mm_paper: Mapping[str, Any] | None,
    worker_status: Mapping[str, Any] | None,
) -> bool:
    """Return True when the Metamodel paper job is paused/disabled in state or worker status."""
    jobs = (worker_status or {}).get("jobs") or []
    job = next((j for j in jobs if isinstance(j, Mapping) and j.get("name") == "metamodel_paper"), None)
    return (
        bool((mm_state or {}).get("disabled"))
        or bool((mm_paper or {}).get("disabled"))
        or bool(job and (job.get("enabled") is False or str(job.get("state") or "").strip().lower() == "disabled"))
    )


def metamodel_churn_row(
    *,
    mm_tag: str,
    mm_days: float,
    mm_daily_carry: float,
    mm_daily_fee_burn: float,
    mm_disabled: bool,
    fmt_signed_usd: Any,
) -> dict[str, Any]:
    """Build the churn-detector card for Paper Metamodel HL+CEX."""
    churning = mm_daily_fee_burn > max(0.0, mm_daily_carry)
    return {
        "strategy_id": "metamodel_paper",
        "label_en": f"Paper Metamodel HL+CEX ({mm_tag})",
        "label_ru": f"Метамодель HL+CEX ({mm_tag})",
        "days_observed": round(mm_days, 1),
        "daily_carry_usd": round(mm_daily_carry, 2),
        "daily_fee_burn_usd": round(mm_daily_fee_burn, 2),
        "fee_to_carry_ratio": round(mm_daily_fee_burn / max(mm_daily_carry, 0.01), 2)
        if (not mm_disabled and mm_daily_carry > 0.01)
        else None,
        "verdict": "idle_cash" if mm_disabled else ("fee_churn_warning" if churning else "healthy_carry"),
        "note_en": (
            "Paused/disabled — stale positions and fee-burn projections suppressed."
            if mm_disabled
            else (
                f"Fee burn (-${mm_daily_fee_burn:.2f}/d) > funding carry ({fmt_signed_usd(mm_daily_carry)}/d) — inter-boundary XS freeze, 0.35x XS scale & 2.5% deadband active."
                if churning
                else f"Funding carry ({fmt_signed_usd(mm_daily_carry)}/d) covers rebalance fees (-${mm_daily_fee_burn:.2f}/d)."
            )
        ),
        "note_ru": (
            "На паузе / отключена — устаревшие позиции и прогноз комиссий скрыты."
            if mm_disabled
            else (
                f"Комиссии ребаланса (-${mm_daily_fee_burn:.2f}/дн) выше фандинга ({fmt_signed_usd(mm_daily_carry)}/дн) — включены заморозка XS между ребалансами, масштаб 0.35x и порог 2.5%."
                if churning
                else f"Фандинг ({fmt_signed_usd(mm_daily_carry)}/дн) перекрывает комиссии ротации (-${mm_daily_fee_burn:.2f}/дн)."
            )
        ),
        "worst_coin": None,
        "worst_coin_pnl_usd": None,
        "worst_coin_share_pct": None,
        "best_coin": None,
        "best_coin_pnl_usd": None,
        "recovery_days_at_15pct_apr": None,
        "thin_book_guards_active": False,
        "recent_blocked_coins": [],
    }
