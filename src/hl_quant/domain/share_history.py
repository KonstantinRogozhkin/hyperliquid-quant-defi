"""Gross and net share prices for daily reporting and intraday drawdown calculations."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.common.num import as_float, opt_finite_float

TRADING_DAYS_PER_YEAR = 365.0
# Fee terms of every fund portfolio (the Autopilot and each virtual portfolio): 1% management, 10% HWM performance.
FUND_MGMT_FEE_PCT = 1.0
FUND_PERF_FEE_PCT = 10.0


def _to_utc_dt(raw: str) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith(" UTC"):
        s = s[:-4] + "+00:00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def last_tick_upto(
    ticks: tuple[list[str], list[float], list[float] | None], cutoff_ms: int
) -> tuple[str, float, float] | None:
    """``(stamp, gross, net)`` of the last tick up to the cutoff, where a window that starts there begins.

    ``None`` when the ledger starts inside the window, or has no tick in it: a book that stopped has no window result.
    """
    dates, gross, net = ticks
    found = -1
    for i, raw in enumerate(dates):
        dt = _to_utc_dt(str(raw))
        if dt is None or int(dt.timestamp() * 1000.0) > cutoff_ms:
            break
        found = i
    if found < 0 or found == len(dates) - 1:
        return None
    return str(dates[found]), gross[found], (net or gross)[found]


def _quarter_key(dt: datetime | None) -> tuple[int, int] | None:
    if dt is None:
        return None
    return (dt.year, (dt.month - 1) // 3)


def _period_key(dt: datetime | None, mode: str) -> tuple[int, int] | None:
    if dt is None:
        return None
    if mode == "month":
        return (dt.year, dt.month)
    return _quarter_key(dt)


def simulate_hwm_net_series(
    dates: list[str],
    gross_shares: list[float],
    *,
    mgmt_fee_annual_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    crystallization: str = "step",
) -> list[float]:
    """Convert a Gross NAV share-price series into an exact Net-of-Fee High-Water Mark series."""
    if not gross_shares:
        return []
    if mgmt_fee_annual_pct <= 0.0 and perf_fee_pct <= 0.0:
        return [round(float(x), 6) for x in gross_shares]

    cryst_mode = str(crystallization or "step").strip().lower()
    use_periodic = cryst_mode in ("quarter", "month")
    net: list[float] = [float(gross_shares[0])]
    pre_perf = float(gross_shares[0])
    accrued_perf = 0.0
    hwm = float(gross_shares[0])
    prev_dt = _to_utc_dt(dates[0]) if dates else None
    prev_q = _period_key(prev_dt, cryst_mode) if use_periodic else None

    for i in range(1, len(gross_shares)):
        prev_g = float(gross_shares[i - 1])
        cur_g = float(gross_shares[i])
        gross_r = (cur_g / prev_g - 1.0) if prev_g > 0 else 0.0
        cur_dt = _to_utc_dt(dates[i]) if i < len(dates) else None
        if prev_dt is not None and cur_dt is not None:
            dt_days = max(0.0, (cur_dt - prev_dt).total_seconds() / 86_400.0)
        else:
            dt_days = 1.0

        if use_periodic:
            cur_q = _period_key(cur_dt, cryst_mode)
            if prev_q is not None and cur_q is not None and cur_q != prev_q and accrued_perf > 0.0:
                post_move_base = pre_perf * (1.0 + gross_r)
                est_mgmt = post_move_base * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
                post_move_net = max(post_move_base - est_mgmt, 1e-6)
                max_cryst = max(0.0, (post_move_net - hwm) * (perf_fee_pct / 100.0))
                cryst_fee = min(accrued_perf, max_cryst)
                if cryst_fee > 0.0:
                    if max_cryst < accrued_perf:
                        pre_perf = max(post_move_net - cryst_fee, 1e-6)
                        hwm = max(hwm, pre_perf)
                        accrued_perf = (
                            max(0.0, (pre_perf - hwm) * (perf_fee_pct / 100.0)) if perf_fee_pct > 0.0 else 0.0
                        )
                        net.append(round(max(pre_perf - accrued_perf, 1e-6), 6))
                        prev_dt = cur_dt
                        prev_q = cur_q
                        continue
                    pre_perf = max(pre_perf - cryst_fee, 1e-6)
                    hwm = max(hwm, pre_perf)
                accrued_perf = 0.0

            pre_fee = pre_perf * (1.0 + gross_r)
            mgmt = pre_fee * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
            pre_perf = max(pre_fee - mgmt, 1e-6)
            accrued_perf = (
                max(0.0, (pre_perf - hwm) * (perf_fee_pct / 100.0)) if (perf_fee_pct > 0.0 and pre_perf > hwm) else 0.0
            )
            net.append(round(max(pre_perf - accrued_perf, 1e-6), 6))
            prev_dt = cur_dt
            if cur_q is not None:
                prev_q = cur_q
        else:
            pre_fee = net[-1] * (1.0 + gross_r)
            mgmt = pre_fee * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
            after_mgmt = max(pre_fee - mgmt, 1e-6)
            if after_mgmt > hwm and perf_fee_pct > 0.0:
                perf = (after_mgmt - hwm) * (perf_fee_pct / 100.0)
                after_all = max(after_mgmt - perf, 1e-6)
                hwm = max(hwm, after_all)
            else:
                after_all = after_mgmt
            net.append(round(after_all, 6))
            prev_dt = cur_dt
    return net


def _inception_anchor_date_str(first_date: str) -> str:
    """Stamp inception anchor 4h before an intraday ISO tick or 1d before a daily YYYY-MM-DD bar."""
    first = str(first_date)
    try:
        if "T" in first:
            dt = datetime.fromisoformat(first.replace("Z", "+00:00")) - pd.Timedelta(hours=4)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (datetime.fromisoformat(first) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    except ValueError:
        return first


def simulate_net_series_from_inception(
    dates: list[str],
    gross_shares: list[float],
    *,
    inception_share: float | None,
    mgmt_fee_annual_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    crystallization: str = "step",
) -> list[float]:
    """Net-of-fee HWM series whose HWM starts at the inception share (not the first persisted tick)."""
    if inception_share is None or not gross_shares:
        return simulate_hwm_net_series(
            dates,
            gross_shares,
            mgmt_fee_annual_pct=mgmt_fee_annual_pct,
            perf_fee_pct=perf_fee_pct,
            crystallization=crystallization,
        )
    anchor_dt = _inception_anchor_date_str(dates[0]) if dates else ""
    full = simulate_hwm_net_series(
        [anchor_dt, *dates] if dates else [],
        [float(inception_share), *gross_shares],
        mgmt_fee_annual_pct=mgmt_fee_annual_pct,
        perf_fee_pct=perf_fee_pct,
        crystallization=crystallization,
    )
    return full[1:]


def _recorded_net_equity(
    frame: pd.DataFrame,
    st: dict[str, Any],
    net_col: str | None,
    base_cap: float,
    *,
    is_autopilot: bool,
) -> pd.Series | None:
    if not net_col or net_col not in frame.columns:
        return None
    net_vals = pd.to_numeric(frame[net_col], errors="coerce")
    valid_net = net_vals.dropna()
    if valid_net.empty or not (valid_net > 0).all():
        return None
    if is_autopilot and not st.get("perf_fee_migrated_v2") and as_float(st.get("cum_perf_fee_usd")) > 0.0:
        c_mode = str(st.get("perf_fee_crystallization") or "quarter").strip().lower()
        q_set = {
            _period_key(datetime.fromtimestamp(int(t) / 1000.0, tz=timezone.utc), c_mode)
            for t in frame["_ts"].dropna().tolist()
            if int(t) > 0
        }
        if len(q_set) <= 1:
            leg_fee = as_float(st.get("cum_perf_fee_usd"))
            perf_rate = max(0.0, as_float(st.get("perf_fee_pct"), 10.0) / 100.0)
            eq_s = frame["_eq"]
            if "perf_fee_usd" in frame.columns:
                cum_ded = pd.to_numeric(frame["perf_fee_usd"], errors="coerce").fillna(0.0).clip(lower=0.0).cumsum()
            else:
                fee_gap = (eq_s - net_vals).clip(lower=0.0).fillna(0.0)
                run_max = eq_s.cummax().fillna(base_cap)
                est_pf = ((run_max - base_cap + 0.01).clip(lower=0.0) * perf_rate).where(run_max > base_cap, 0.0)
                raw_ded = np.minimum(leg_fee, np.minimum(fee_gap, est_pf))
                cum_ded = np.minimum(fee_gap, pd.Series(raw_ded, index=frame.index, dtype=float).cummax())
            pre_p = net_vals + cum_ded
            acc_c = ((pre_p - base_cap).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
            return pre_p - acc_c
    return net_vals


@dataclass(frozen=True, slots=True)
class FundLedger:
    """Accepted fund marks in original USD precision, before daily downsampling."""

    timestamps: list[int]
    gross: list[float]
    net: list[float]

    def bounds(self, cutoff_ms: int, *, gross: bool = False, require_full: bool = False) -> tuple[float, float] | None:
        first = bisect_left(self.timestamps, cutoff_ms)
        if first == len(self.timestamps) or (require_full and self.timestamps[0] > cutoff_ms):
            return None
        # Include the P&L of the tick exactly on the boundary.
        values = self.gross if gross else self.net
        return values[max(0, first - 1)], values[-1]


@dataclass(frozen=True, slots=True)
class ShareHistory:
    dates: list[str]
    gross: list[float]
    net: list[float]
    equity_usd: float
    tick_dates: list[str]
    tick_gross: list[float]
    tick_net: list[float] | None
    fund: FundLedger | None = None


def calculate_share_history(
    ticks: pd.DataFrame | None,
    state: dict[str, Any],
    *,
    net_col: str | None,
    mgmt_fee_pct: float,
    perf_fee_pct: float,
    is_autopilot: bool,
    today_utc: str,
) -> ShareHistory | None:
    """Normalize one ledger once, retaining intraday precision before selecting UTC closes."""
    start_cap = as_float(state.get("starting_capital_usd"))
    mode = str(state.get("perf_fee_crystallization") or "quarter").strip().lower()
    if mode not in ("quarter", "month", "step"):
        mode = "quarter"

    def simulate(dates: list[str], prices: list[float]) -> list[float]:
        return simulate_net_series_from_inception(
            dates,
            prices,
            inception_share=1.0,
            mgmt_fee_annual_pct=mgmt_fee_pct,
            perf_fee_pct=perf_fee_pct,
            crystallization=mode,
        )

    if ticks is None:
        raw = state.get("equity_usd")
        equity = opt_finite_float(raw if raw is not None else state.get("gross_equity_usd"))
        if equity is None or start_cap <= 0:
            return None
        dates = [today_utc]
        gross = [round(equity / start_cap, 6)]
        return ShareHistory(dates, gross, simulate(dates, gross), equity, [], [], None)

    ts_col = next((c for c in ("tick_ms", "tick_hour_ms", "ts_ms") if c in ticks.columns), None)
    if ticks.empty or ts_col is None or "equity_usd" not in ticks.columns:
        return None

    # The cached frame is shared by readers. Only copy the columns used for pricing.
    cols = [ts_col, "equity_usd"]
    if net_col and net_col in ticks.columns:
        cols.append(net_col)
        if "perf_fee_usd" in ticks.columns:
            cols.append("perf_fee_usd")
    work = ticks[cols].copy()
    if "nav_guard_triggered" in ticks.columns:
        guard = ticks["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
        if is_autopilot or (~guard).any():
            work = work[~guard]
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["_eq"] = pd.to_numeric(work["equity_usd"], errors="coerce")
    work = work.dropna(subset=["_ts", "_eq"])
    work = work[(work["_eq"] > 0) & np.isfinite(work["_eq"]) & np.isfinite(work["_ts"])].sort_values("_ts", kind="stable")
    if work.empty:
        return None

    base_cap = start_cap if start_cap > 0 else float(work["_eq"].iloc[0])
    last_equity = float(work["_eq"].iloc[-1])
    stamps = pd.to_datetime(work["_ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    prices = [round(float(x) / base_cap, 6) for x in work["_eq"].tolist()]
    recorded = _recorded_net_equity(work, state, net_col, base_cap, is_autopilot=is_autopilot)
    if recorded is None:
        net = simulate(stamps, prices)
    else:
        net = [
            round(float(value) / base_cap, 6) if pd.notna(value) and value > 0 else price
            for value, price in zip(recorded.tolist(), prices, strict=True)
        ]

    fund = None
    if is_autopilot:
        net_usd = (
            [v * base_cap for v in net] if recorded is None
            else [float(v) if pd.notna(v) and v > 0 else float(g) for v, g in zip(recorded, work["_eq"], strict=True)]
        )
        fund = FundLedger(work["_ts"].astype("int64").tolist(), work["_eq"].tolist(), net_usd)

    # Keep every tick during the first day so the chart can render a partial history.
    if stamps[0][:10] == stamps[-1][:10]:
        return ShareHistory(stamps, prices, net, last_equity, stamps, prices, net, fund)

    closes = {stamp[:10]: i for i, stamp in enumerate(stamps)}
    dates = list(closes)
    gross = [prices[i] for i in closes.values()]
    if recorded is None:
        daily_net = [net[i] for i in closes.values()]
    else:
        # Historical daily closes use the last non-null recorded net within EACH day.
        # Intraday gaps and days without any net observation fall back to the gross price.
        net_closes = {stamps[i][:10]: net[i] for i in np.flatnonzero(recorded.notna().to_numpy())}
        daily_net = [net_closes.get(day, prices[i]) for day, i in closes.items()]
    return ShareHistory(dates, gross, daily_net, last_equity, stamps, prices, net, fund)

def fund_ledger(ticks: pd.DataFrame | None, state: dict[str, Any]) -> FundLedger | None:
    """Apply the same fee rules as the desk, including archived gross-only ledgers."""
    if ticks is None or ticks.empty:
        return None
    if "equity_usd" not in ticks:
        column = next((c for c in ("gross_equity_usd", "net_equity_usd") if c in ticks), None)
        if column is None:
            return None
        ticks = ticks.assign(equity_usd=ticks[column])
    history = calculate_share_history(
        ticks, state, net_col="net_equity_usd", mgmt_fee_pct=FUND_MGMT_FEE_PCT, perf_fee_pct=FUND_PERF_FEE_PCT,
        is_autopilot=True, today_utc="",
    )
    return history.fund if history else None
