"""Tier-0 treasury yield accrual and auto-sweep.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.tick_history import _numeric_column, _ordered_ticks
from hl_quant.log_safety import safe_exc_summary
from hl_quant.common.num import as_float
from hl_quant.common.parquet import read_parquet_file
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.autopilot.config import HOURS_PER_YEAR, logger
from hl_quant.autopilot.sleeve_quality import _slice_current_config_epoch, standardize_returns_for_cusum


def extract_ticks_parquet_z_returns(
    ticks_path: Path,
    *,
    max_obs: int = 168,
    vol_floor: float = 0.001,
) -> list[float]:
    """Safely read ``<sleeve>/ticks.parquet`` and return standardized tick/hourly returns (<= ``max_obs``)."""
    path = Path(ticks_path)
    if not path.is_file():
        return []
    try:
        df = read_parquet_file(path)
    except Exception:
        return []
    if df is None or df.empty:
        return []

    try:
        work = _ordered_ticks(df)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        work = df
        logger.warning("autopilot_cusum_ts_normalize_failed path=%s: %s", path, safe_exc_summary(exc))
    work_full = work
    work = _slice_current_config_epoch(work_full, path.parent, min_epoch_ticks=4)

    def _extract_valid_series(frame: pd.DataFrame) -> tuple[str | None, np.ndarray | None]:
        for cand in ("share_price_net", "net_share_price", "share_price", "equity_usd", "net_equity_usd"):
            if cand not in frame.columns:
                continue
            series = _numeric_column(frame, cand).dropna().to_numpy(dtype=np.float64)
            series = series[np.isfinite(series) & (series > 0.0)]
            if series.size >= 2:
                return cand, series
        return None, None

    val_col, vals = _extract_valid_series(work)
    if (val_col is None or vals is None or vals.size < 4) and len(work) < len(work_full):
        val_col, vals = _extract_valid_series(work_full)
    if val_col is None or vals is None or vals.size < 2:
        return []

    rets = np.diff(vals) / vals[:-1]
    rets = rets[np.isfinite(rets)]
    if rets.size == 0:
        return []
    return standardize_returns_for_cusum(rets, max_obs=max_obs, vol_floor=vol_floor)


@dataclass(frozen=True, slots=True)
class TreasurySweepResult:
    """Centralized Tier-0 Lending / Treasury auto-sweep snapshot for a trading sleeve."""

    equity_usd: float
    locked_capital_usd: float
    margin_buffer_usd: float
    free_cash_usd: float
    swept_treasury_usd: float
    pooled_treasury_usd: float
    in_centralized_treasury: bool
    capital_pullback_on_signal: bool
    capital_pulled_back_usd: float
    tick_idle_yield_usd: float
    lending_apr_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def accrue_treasury_yield(
    capital_usd: float,
    lending_apr_pct: float,
    dt_hours: float,
    *,
    hours_per_year: float = HOURS_PER_YEAR,
) -> float:
    """Compute simple Tier-0 lending yield USD over ``dt_hours`` for ``capital_usd``."""
    cap = max(0.0, as_float(capital_usd))
    apr = max(0.0, as_float(lending_apr_pct))
    dt = max(0.0, as_float(dt_hours))
    hpy = max(1.0, as_float(hours_per_year, HOURS_PER_YEAR))
    if cap <= 0.0 or apr <= 0.0 or dt <= 0.0:
        return 0.0
    return cap * (apr / 100.0 / hpy) * dt


def compute_treasury_auto_sweep(
    equity_usd: float,
    locked_capital_usd: float,
    open_positions_count: int,
    *,
    margin_buffer_share: float = 0.10,
    prev_swept_treasury_usd: float = 0.0,
    hlp_reserve_usd: float = 0.0,
    lending_apr_pct: float = 5.5,
    dt_hours: float = 0.0,
    accrue_yield: bool = True,
    signal_triggered: bool = False,
    hours_per_year: float = HOURS_PER_YEAR,
) -> TreasurySweepResult:
    """Split sleeve free cash into <=10% margin buffer + Tier-0 Treasury sweep.

    - When ``open_positions_count <= 0``: retains 0% margin buffer (``free_cash_usd = 0.0``) and
      moves all unencumbered cash into the centralized Treasury/Tier-0 pool
      (``in_centralized_treasury = swept_treasury_usd > 0``).
    - When ``open_positions_count > 0``: retains at most ``min(0.10, margin_buffer_share) * equity_usd``
      as operational margin buffer and sweeps any excess to ``swept_treasury_usd``.
    - Tracks ``capital_pulled_back_usd`` and ``capital_pullback_on_signal`` when capital returns
      from the centralized Treasury pool to fund an actionable entry signal / open position.
    """
    eq = max(0.0, as_float(equity_usd))
    locked = max(0.0, as_float(locked_capital_usd))
    hlp = max(0.0, as_float(hlp_reserve_usd))
    prev_swept = max(0.0, as_float(prev_swept_treasury_usd))
    pos_cnt = max(0, int(open_positions_count))
    avail_cash = max(0.0, eq - locked - hlp)
    eff_buf_share = min(0.10, max(0.0, as_float(margin_buffer_share, 0.10)))

    if pos_cnt <= 0:
        margin_buffer_usd = 0.0
        free_cash_usd = 0.0
        swept_treasury_usd = avail_cash
        in_centralized_treasury = swept_treasury_usd > 0.0
    else:
        margin_buffer_usd = eq * eff_buf_share
        free_cash_usd = min(avail_cash, margin_buffer_usd)
        swept_treasury_usd = max(0.0, avail_cash - free_cash_usd)
        in_centralized_treasury = False

    capital_pulled_back_usd = max(0.0, prev_swept - swept_treasury_usd)
    capital_pullback_on_signal = bool(
        signal_triggered or (pos_cnt > 0 and capital_pulled_back_usd > 1e-4)
    )
    tick_idle_yield_usd = (
        accrue_treasury_yield(
            swept_treasury_usd,
            lending_apr_pct,
            dt_hours,
            hours_per_year=hours_per_year,
        )
        if accrue_yield
        else 0.0
    )
    return TreasurySweepResult(
        equity_usd=round(eq, 4),
        locked_capital_usd=round(locked, 4),
        margin_buffer_usd=round(margin_buffer_usd, 4),
        free_cash_usd=round(free_cash_usd, 4),
        swept_treasury_usd=round(swept_treasury_usd, 4),
        pooled_treasury_usd=round(swept_treasury_usd, 4),
        in_centralized_treasury=in_centralized_treasury,
        capital_pullback_on_signal=capital_pullback_on_signal,
        capital_pulled_back_usd=round(capital_pulled_back_usd, 4),
        tick_idle_yield_usd=round(tick_idle_yield_usd, 6),
        lending_apr_pct=round(max(0.0, as_float(lending_apr_pct)), 4),
    )


def apply_treasury_auto_sweep_to_state(
    state: dict[str, Any],
    sweep: TreasurySweepResult,
    *,
    tick_idle_yield_usd: float | None = None,
) -> dict[str, Any]:
    """Persist centralized Treasury/Tier-0 auto-sweep keys onto a sleeve state dict."""
    yield_add = max(
        0.0,
        as_float(tick_idle_yield_usd if tick_idle_yield_usd is not None else sweep.tick_idle_yield_usd),
    )
    prev_idle_yield = max(0.0, as_float(state.get("cum_idle_yield_usd")))
    new_idle_yield = round(prev_idle_yield + yield_add, 4)
    state["free_cash_usd"] = round(sweep.free_cash_usd, 2)
    state["margin_buffer_usd"] = round(sweep.margin_buffer_usd, 2)
    state["swept_treasury_usd"] = round(sweep.swept_treasury_usd, 2)
    state["swept_to_treasury_usd"] = round(sweep.swept_treasury_usd, 2)
    state["pooled_treasury_usd"] = round(sweep.pooled_treasury_usd, 2)
    state["in_centralized_treasury"] = bool(sweep.in_centralized_treasury)
    state["capital_pullback_on_signal"] = bool(sweep.capital_pullback_on_signal)
    state["capital_pulled_back_usd"] = round(sweep.capital_pulled_back_usd, 2)
    state["treasury_lending_apr_pct"] = round(sweep.lending_apr_pct, 2)
    state["cum_idle_yield_usd"] = new_idle_yield
    state["cum_tier0_lending_yield_usd"] = round(
        max(new_idle_yield, as_float(state.get("cum_tier0_lending_yield_usd"))), 4
    )
    return state


def tier0_apr_history(data_root: Path) -> dict[str, float]:
    """Mean Tier-0 rate (APR %) the fund's ticks recorded on each UTC day."""
    ticks_path = portfolio_store(data_root).ticks
    if not ticks_path.is_file():
        return {}
    try:
        df = pd.read_parquet(ticks_path, columns=["tick_ms", "tier0_lending_apr_pct"]).dropna()
        days = pd.to_datetime(df["tick_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        rates = df["tier0_lending_apr_pct"].astype(float).groupby(days).mean()
    except Exception as exc:
        # Intentional broad catch: a journal without the column or an unreadable one only loses the history.
        logger.debug("tier0 rate history skipped: %s", exc)
        return {}
    return {str(day): round(float(rate), 4) for day, rate in rates.items() if math.isfinite(float(rate))}
