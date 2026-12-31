"""Labels, per-deal numbers and the strategy card shared by every book of the payback report."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from hl_quant.analytics.payback.history import _build_forecast_fan
from hl_quant.common.num import lenient_float as _sf
from hl_quant.domain.strategy_registry import strategy_ids_by_engine
from hl_quant.portfolio.sleeve_ledger_costs import _parse_utc_ms

EXPERIMENTAL_STRATEGY_IDS: frozenset[str] = frozenset(
    {"metamodel_paper", "testnet_alo_live", "mm_paper_queue"}
)
# Books whose closed deals do not count towards the go-live gate while the fund holds none of them.
SANDBOX_PAPER_STRATEGY_IDS: frozenset[str] = frozenset(
    {"metamodel_paper", "promoted_alpha_pool_paper", *strategy_ids_by_engine("fixed_rate", "event")}
)


def estimate_concave_impact_bps(
    order_usd: float,
    top5_depth_usd: float,
    *,
    sigma_bps: float = 15.0,
    eta: float = 0.5,
) -> float:
    """Estimate nonlinear concave exit/entry price impact ``sigma_bps * (Q / depth5) ** eta`` (bps)."""
    q = max(0.0, _sf(order_usd, 0.0))
    d = max(0.0, _sf(top5_depth_usd, 0.0))
    if q <= 0.0 or d <= 0.0:
        return 0.0
    eff_eta = min(0.85, max(0.35, _sf(eta, 0.5)))
    sig = max(0.0, _sf(sigma_bps, 15.0))
    return round(min(500.0, sig * ((q / d) ** eff_eta)), 3)


def _fmt_cap_tag(cap: float) -> str:
    c = max(0.0, float(cap))
    if c >= 1_000.0 and abs(c - round(c / 1_000.0) * 1_000.0) <= 25.0:
        return f"${int(round(c / 1_000.0))}k"
    if c >= 1_000.0 and abs(c - round(c / 500.0) * 500.0) <= 10.0:
        return f"${c / 1_000.0:.1f}k"
    return f"${c:,.0f}"


def _fmt_signed_usd(val: float) -> str:
    if val >= 0.005:
        return f"+${val:,.2f}"
    if val <= -0.005:
        return f"-${abs(val):,.2f}"
    return "$0.00"


def format_spot_leg_label(sym: str, pos: dict[str, Any]) -> str:
    raw_pair = str(pos.get("spot_pair") or "").strip()
    spot_tok = str(pos.get("spot_token") or "").strip()
    if raw_pair.startswith("@"):
        return f"{spot_tok or sym}/USDC ({raw_pair})"
    return raw_pair or f"{spot_tok or sym}/USDC"


def _live_hours_held(pos: dict[str, Any], now_ms: int) -> float:
    stored = max(0.0, _sf(pos.get("hours_held"), 0.0))
    opened_ms = int(_sf(pos.get("opened_ms"), 0.0))
    if opened_ms <= 0:
        opened_ms = _parse_utc_ms(pos.get("opened_at_utc"))
    if opened_ms > 0 and now_ms > opened_ms:
        return max(stored, (now_ms - opened_ms) / 3_600_000.0)
    return stored


def _extract_positions_list(raw_positions: Any) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_positions, dict):
        for k, v in raw_positions.items():
            if isinstance(v, dict):
                sym = str(v.get("base_symbol") or v.get("coin") or k)
                out.append((sym, v))
    elif isinstance(raw_positions, list):
        for item in raw_positions:
            if isinstance(item, dict):
                sym = str(item.get("base_symbol") or item.get("coin") or "UNKNOWN")
                out.append((sym, item))
    return out


def _deal_payback_pct(tot_c: float, rem_usd: float) -> float:
    if tot_c <= 1e-6:
        return 100.0
    if rem_usd <= 0.001:
        return 100.0
    return min(99.9, max(0.0, ((tot_c - rem_usd) / tot_c) * 100.0))


def _finalize_strategy_row(
    *,
    strategy_id: str,
    label_en: str,
    label_ru: str,
    category: str,
    is_live: bool,
    starting_capital_usd: float,
    current_equity_usd: float,
    sunk_entry_fees_usd: float,
    est_exit_cost_usd: float,
    earned_carry_usd: float,
    basis_mtm_usd: float,
    gross_carry_per_day_usd: float,
    mgmt_fee_per_day_usd: float,
    ongoing_fee_burn_per_day_usd: float = 0.0,
    open_positions_count: int,
    active_notional_usd: float,
    reserve_notional_usd: float,
    target_working_apr_pct: float,
    conservative_apr_pct: float,
    history: list[dict[str, Any]],
    now_utc: datetime,
    days_observed: float = 30.0,
    idle_reason_en: str = "In cash — awaiting session / spread",
    idle_reason_ru: str = "В кэше — ждёт сессию / спред",
) -> dict[str, Any]:
    start_cap = max(1.0, starting_capital_usd)
    net_delta_usd = current_equity_usd - start_cap
    net_delta_pct = (net_delta_usd / start_cap) * 100.0
    gap_to_start_usd = max(0.0, start_cap - current_equity_usd)
    exit_c = max(0.0, est_exit_cost_usd)
    liq_surplus_usd = max(0.0, current_equity_usd - exit_c - start_cap)
    total_fee_budget_usd = max(0.0, sunk_entry_fees_usd) + exit_c
    breakeven_required_usd = max(0.0, start_cap + exit_c - current_equity_usd)
    profit_above_start_usd = liq_surplus_usd if breakeven_required_usd <= 0.01 else max(0.0, current_equity_usd - start_cap)

    net_carry_per_day_usd = gross_carry_per_day_usd - mgmt_fee_per_day_usd - ongoing_fee_burn_per_day_usd
    net_carry_per_month_usd = net_carry_per_day_usd * 30.0
    capital_base = current_equity_usd if strategy_id == "autopilot" and current_equity_usd > 0 else start_cap
    current_net_apr_pct = (net_carry_per_day_usd * 365.0 / capital_base) * 100.0
    target_daily_usd = capital_base * (target_working_apr_pct / 100.0) / 365.0

    if total_fee_budget_usd <= 1e-6:
        raw_recovered_pct = 100.0 if net_delta_usd >= -1e-6 else 0.0
    else:
        raw_recovered_pct = max(0.0, (max(0.0, earned_carry_usd) / total_fee_budget_usd) * 100.0)
    fees_recovered_pct = min(100.0, raw_recovered_pct)

    eta_days: float | None = None
    eta_date_utc: str | None = None
    eta_target_mode_days: float | None = (
        round(breakeven_required_usd / target_daily_usd, 1)
        if breakeven_required_usd > 0.01 and target_daily_usd > 0.01
        else (0.0 if breakeven_required_usd <= 0.01 else None)
    )

    if (
        breakeven_required_usd <= 0.01
        and open_positions_count == 0
        and liq_surplus_usd <= 0.01
        and sunk_entry_fees_usd <= 0.01
    ):
        status_code = "in_cash_waiting"
        eta_days = 0.0
        eta_date_utc = None
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif breakeven_required_usd <= 0.01:
        status_code = "in_profit"
        eta_days = 0.0
        eta_date_utc = now_utc.strftime("%Y-%m-%d")
        status_en = f"In net profit (+${liq_surplus_usd:,.2f})"
        status_ru = f"В чистом плюсе (+${liq_surplus_usd:,.2f})"
    elif net_carry_per_day_usd > max(0.01, start_cap * 1e-5):
        raw_eta = breakeven_required_usd / net_carry_per_day_usd
        eta_days = round(min(raw_eta, 999.0), 1)
        eta_date_utc = (now_utc + timedelta(days=min(raw_eta, 999.0))).strftime("%Y-%m-%d")
        status_code = "recovering"
        status_en = f"~{eta_days:.1f}d to breakeven ({eta_date_utc})"
        status_ru = f"~{eta_days:.1f} дн. до нуля ({eta_date_utc})"
    elif open_positions_count == 0 and reserve_notional_usd <= 0.01:
        status_code = "in_cash_waiting"
        status_en = idle_reason_en
        status_ru = idle_reason_ru
    elif open_positions_count > 0 and net_carry_per_day_usd >= -0.01:
        status_code = "active_positions"
        status_en = f"Active ({open_positions_count} open) — awaiting convergence / carry"
        status_ru = f"В позиции ({open_positions_count} откр.) — ожидание схождения / кэри"
    elif net_carry_per_day_usd >= -0.01:
        status_code = "in_cash_waiting"
        status_en = "Near-flat pace — sleeves awaiting spreads"
        status_ru = "Околонулевой ход — рукава ждут спред"
    else:
        status_code = "churn_exceeds_carry"
        status_en = "Fee / thin-book drag > live carry"
        status_ru = "Комиссии / стакан выше текущего кэри"

    return {
        "strategy_id": strategy_id,
        "label_en": label_en,
        "label_ru": label_ru,
        "category": category,
        "is_live": is_live,
        "is_experimental": bool(strategy_id in EXPERIMENTAL_STRATEGY_IDS),
        "starting_capital_usd": round(start_cap, 2),
        "current_equity_usd": round(current_equity_usd, 2),
        "net_delta_usd": round(net_delta_usd, 2),
        "net_delta_pct": round(net_delta_pct, 4),
        "gap_to_start_usd": round(gap_to_start_usd, 2),
        "profit_above_start_usd": round(profit_above_start_usd, 2),
        "sunk_entry_fees_usd": round(max(0.0, sunk_entry_fees_usd), 2),
        "est_exit_cost_usd": round(exit_c, 2),
        "total_fee_budget_usd": round(total_fee_budget_usd, 2),
        "breakeven_required_usd": round(breakeven_required_usd, 2),
        "earned_carry_usd": round(earned_carry_usd, 2),
        "basis_mtm_usd": round(basis_mtm_usd, 2),
        "fees_recovered_pct": round(fees_recovered_pct, 1),
        "raw_fees_recovered_pct": round(raw_recovered_pct, 1),
        "gross_carry_per_day_usd": round(gross_carry_per_day_usd, 2),
        "mgmt_fee_per_day_usd": round(mgmt_fee_per_day_usd, 2),
        "ongoing_fee_burn_per_day_usd": round(ongoing_fee_burn_per_day_usd, 2),
        "net_carry_per_day_usd": round(net_carry_per_day_usd, 2),
        "net_carry_per_month_usd": round(net_carry_per_month_usd, 2),
        "current_net_apr_pct": round(current_net_apr_pct, 2),
        "target_working_apr_pct": round(target_working_apr_pct, 2),
        "conservative_apr_pct": round(conservative_apr_pct, 2),
        "open_positions_count": int(open_positions_count),
        "active_notional_usd": round(active_notional_usd, 2),
        "reserve_notional_usd": round(reserve_notional_usd, 2),
        "days_observed": round(float(days_observed), 1),
        "eta_breakeven_days": eta_days,
        "eta_breakeven_date_utc": eta_date_utc,
        "eta_target_mode_days": eta_target_mode_days,
        "status_code": status_code,
        "status_en": status_en,
        "status_ru": status_ru,
        "history": history,
        "forecast_30d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=30,
            step_days=5,
            days_observed=days_observed,
        ),
        "forecast_90d": _build_forecast_fan(
            now_utc=now_utc,
            current_equity_usd=current_equity_usd,
            starting_capital_usd=start_cap,
            net_carry_per_day_usd=net_carry_per_day_usd,
            target_working_apr_pct=target_working_apr_pct,
            conservative_apr_pct=conservative_apr_pct,
            horizon_days=90,
            step_days=10,
            days_observed=days_observed,
        ),
    }
