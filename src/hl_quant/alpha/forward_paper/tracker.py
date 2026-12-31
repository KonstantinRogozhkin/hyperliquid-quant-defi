"""Isolated 4h forward-paper tracker for C3 multi-venue 48h candidates (0% capital)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timedelta, timezone
from functools import partial
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.forward_paper.alpha_hunt_catalog import load_alpha_hunt_catalog
from hl_quant.alpha.forward_paper.alpha_hunt_signals import compute_alpha_hunt_target_weights
from hl_quant.alpha.forward_paper.book_trades import BookTrades, finish_deferred, has_open_book, trade_to_targets
from hl_quant.alpha.forward_paper.crowdcent_catalog import load_crowdcent_fp_catalog
from hl_quant.alpha.forward_paper.crowdcent_signals import compute_crowdcent_fp_target_weights
from hl_quant.alpha.forward_paper.c3_signal import (
    C3_4V_VENUES,
    CANDIDATE_SPECS,
    CandidateSpec,
    compute_c3_target_weights,
)
from hl_quant.alpha.forward_paper.champion_signals import (
    compute_carry_rmom_48h_weights,
    compute_cascade_absorb_24h_weights,
    compute_hip3_pead_opt_10d_weights,
    compute_mv_carry_48h_weights,
    compute_uw_borrow_tilt_48h_weights,
    compute_xfund_spread_24h_weights,
)
from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec, load_goal100_catalog
from hl_quant.alpha.forward_paper.goal100_signals import _eval_gates, compute_goal100_target_weights
from hl_quant.alpha.forward_paper.market_feeds import write_parquet_atomic
from hl_quant.alpha.forward_paper.regime import build_live_regime_panel, current_phase_summary
from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.super_alpha_signals import compute_super_alpha_target_weights
from hl_quant.alpha.forward_paper.uw_gex_signal import compute_uw_gex_beta_tilt_weights
from hl_quant.alpha.forward_paper.venues import MarketSnapshot, fetch_market_snapshot
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.state_format import StateFormat
from hl_quant.data.uw_feed import UW_FEED_DIR_NAME

logger = logging.getLogger("hl_quant.alpha.forward_paper.tracker")

FORWARD_PAPER_SCHEMA = "hl_forward_paper_v1"
STATE_FORMAT = StateFormat()  # of the file; ``FORWARD_PAPER_SCHEMA`` is what the API shows
PAPER_DIR_NAME = "hl_forward_paper"
STATE_FILE_NAME = "state.json"
TICKS_FILE_NAME = "ticks.parquet"
VENUE_CACHE_NAME = "venue_cache.parquet"
ARCHIVE_DIR_NAME = "archive"  # last record of every replaced signal version
# Static description of a candidate: always taken from its spec, never from an older ``state.json``.
_SPEC_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "label_en",
    "label_ru",
    "venues",
    "rebalance_hours",
    "group",
    "rank",
    "tier",
    "division",
    "pipeline_route",
    "target_phase",
    "family",
    "research_sharpe",
    "initial_capital_usd",
    "target_cycles",
    "signal_version",
)


def _read_state(path: Path) -> dict[str, Any] | None:
    doc = read_json_safe(path)
    return None if doc is None else STATE_FORMAT.load(doc, path)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _with_spec_fields(prev: dict[str, Any], pending: dict[str, Any]) -> dict[str, Any]:
    """Merge a persisted candidate over its pending template: running state from ``prev``, description from the spec."""
    return {**pending, **prev, **{k: pending[k] for k in _SPEC_FIELDS}}


def _compute_metrics_from_ticks(
    ticks: pd.DataFrame, candidate_id: str, pap_ticks_path: Path, *, signal_version: int = 1
) -> dict[str, Any]:
    if ticks.empty:
        return {"ann_sharpe": None, "max_dd_pct": 0.0, "corr_with_pap": None, "traded_cycles": 0}
    sub = ticks[ticks["candidate_id"] == candidate_id].sort_values("ts_ms")
    if "signal_version" in ticks.columns:  # rows of an older signal stay under this id only when its record was lost
        sub = sub[sub["signal_version"].fillna(1).astype(int) == signal_version]
    elif signal_version != 1:
        sub = sub.iloc[:0]
    if sub.empty:
        return {"ann_sharpe": None, "max_dd_pct": 0.0, "corr_with_pap": None, "traded_cycles": 0}
    # Rebalances into "flat" outside the target phase are no evidence: the gate counts cycles with a book or a trade,
    # and the statistics start one tick before the first trade.
    traded = (sub["turnover_usd"].astype(float) > 0.0) | (sub["active_positions"].astype(float) > 0.0)
    traded_cycles = int((traded & sub["rebalanced"].astype(bool)).sum())
    if traded.any():
        sub = sub.iloc[max(0, int(np.argmax(traded.to_numpy())) - 1) :]
    nav = sub["nav_usd"].astype(float).to_numpy()
    peak = np.maximum.accumulate(nav)
    dd = np.where(peak > 0.0, (peak - nav) / peak * 100.0, 0.0)
    max_dd = round(float(np.max(dd)), 4) if len(dd) else 0.0

    # Daily equity series for Sharpe and correlation with live PAP paper ticks.
    dts = pd.to_datetime(sub["ts_ms"], unit="ms", utc=True).dt.floor("D")
    daily_nav = pd.Series(nav, index=dts).groupby(level=0).last().sort_index()
    daily_ret = daily_nav.pct_change().dropna()
    sharpe: float | None = None
    if len(daily_ret) >= 5:
        sd = float(daily_ret.std(ddof=1))
        if sd > 1e-12:
            sharpe = round(float((daily_ret.mean() / sd) * math.sqrt(365.0)), 3)

    corr_pap: float | None = None
    if len(daily_ret) >= 5 and pap_ticks_path.is_file():
        try:
            pap_df = pd.read_parquet(pap_ticks_path)
            if not pap_df.empty and "ts_ms" in pap_df.columns:
                eq_col = "net_equity_usd" if "net_equity_usd" in pap_df.columns else "equity_usd"
                if eq_col in pap_df.columns:
                    p_dts = pd.to_datetime(pap_df["ts_ms"], unit="ms", utc=True).dt.floor("D")
                    p_daily = pd.Series(pap_df[eq_col].astype(float).to_numpy(), index=p_dts).groupby(level=0).last().sort_index()
                    p_ret = p_daily.pct_change().dropna()
                    aligned = pd.concat([daily_ret.rename("c"), p_ret.rename("p")], axis=1).dropna()
                    if len(aligned) >= 5 and aligned["c"].std() > 1e-12 and aligned["p"].std() > 1e-12:
                        corr_pap = round(float(aligned["c"].corr(aligned["p"])), 4)
        except Exception as exc:
            logger.debug("PAP correlation skipped for %s: %s", candidate_id, exc)
    return {"ann_sharpe": sharpe, "max_dd_pct": max_dd, "corr_with_pap": corr_pap, "traded_cycles": traded_cycles}


def _persist_latest_cboe_skew(data_root: Path, yf_daily: pd.DataFrame, *, as_of_day: pd.Timestamp) -> None:
    """Persist latest strictly prior-day ``^SKEW`` close to ``data_root/cboe_skew.json`` (zero network I/O)."""
    if yf_daily is None or yf_daily.empty or not {"day", "ticker", "close"}.issubset(yf_daily.columns):
        return
    try:
        sub = yf_daily[["day", "ticker", "close"]].copy()
        sub["day"] = pd.to_datetime(sub["day"], utc=True).dt.floor("D")
        sub = sub[(sub["ticker"] == "^SKEW") & (sub["day"] < as_of_day)].sort_values("day")
        if sub.empty:
            return
        last_close = float(sub["close"].iloc[-1])
        if not (math.isfinite(last_close) and last_close > 0.0):
            return
        as_of_date = str(sub["day"].iloc[-1].date())
        write_json_atomic(
            data_root / "cboe_skew.json",
            {"cboe_skew": round(last_close, 4), "as_of_date": as_of_date, "source": "yf:^SKEW"},
        )
    except (OSError, ValueError, TypeError) as exc:
        note_degraded(__name__, "persist_latest_cboe_skew", exc)


def _signal_version(doc: dict[str, Any]) -> int:
    return int(doc.get("signal_version") or 1)  # records written before versions existed are version 1


def _archive_record(archive_dir: Path, old_id: str, record: dict[str, Any]) -> None:
    path = archive_dir / f"{old_id}.json"
    if path.is_file() and read_json_safe(path) != record:  # the same version was replaced once before: keep both
        path = archive_dir / f"{old_id}.{record.get('last_tick_ms')}.json"
    write_json_atomic(path, record)


def _start_new_tracks(state_path: Path, ticks_path: Path, specs: Iterable[Goal100Spec]) -> None:
    """Give every candidate whose signal changed a track of its own, before the tick reads anything.

    Trades of two signals must not share one Sharpe. The old record moves to ``archive/<id>@v<n>.json``, its ticks
    stay in the same file under ``<id>@v<n>``, and the candidate starts again from its initial capital. The state is
    written last: an interruption anywhere before that leaves the old records in it, and the next run repeats the
    same steps with the same result.
    """
    state = _read_state(state_path)
    candidates = (state or {}).get("candidates")
    if state is None or not isinstance(candidates, list):
        return
    current = {spec.candidate_id: spec for spec in specs}
    renamed: dict[str, str] = {}
    kept: list[Any] = []
    for doc in candidates:
        spec = current.get(str(doc.get("candidate_id"))) if isinstance(doc, dict) else None
        if spec is None or _signal_version(doc) == spec.signal_version:
            kept.append(doc)
            continue
        old_id = f"{spec.candidate_id}@v{_signal_version(doc)}"
        _archive_record(state_path.parent / ARCHIVE_DIR_NAME, old_id, doc)
        renamed[spec.candidate_id] = old_id
        kept.append(_pending_goal100_doc(spec))
    if not renamed:
        return
    if ticks_path.is_file():
        ticks = pd.read_parquet(ticks_path)
        write_parquet_atomic(ticks.assign(candidate_id=ticks["candidate_id"].replace(renamed)), ticks_path)
    write_json_atomic(state_path, STATE_FORMAT.dump({**state, "candidates": kept}))
    logger.warning("Forward paper: %d candidates changed their signal and start a new track", len(renamed))


def _quarantine(path: Path, now_ms: int, reason: object) -> None:
    """Move an unreadable file aside, so that the tick does not overwrite what may still be repaired."""
    corrupt_path = path.with_name(f"{path.name}.corrupt.{now_ms}")
    logger.error("Corrupt forward-paper file %s (%s); quarantining to %s before continuing", path, reason, corrupt_path)
    os.replace(path, corrupt_path)


def _pending_candidate_doc(spec: CandidateSpec) -> dict[str, Any]:
    return {
        "candidate_id": spec.candidate_id,
        "label_en": spec.label_en,
        "label_ru": spec.label_ru,
        "venues": list(spec.venues),
        "rebalance_hours": spec.rebalance_hours,
        "group": "core_champions",
        "rank": None,
        "tier": None,
        "division": None,
        "pipeline_route": None,
        "target_phase": "ALL",
        "family": spec.signal_kind,
        "research_sharpe": None,
        "status": "pending",
        "capital_weight_pct": 0.0,
        "isolated_from_capital": True,
        "initial_capital_usd": spec.initial_capital_usd,
        "nav_usd": spec.initial_capital_usd,
        "maker_nav_usd": spec.initial_capital_usd,
        "net_return_pct": 0.0,
        "maker_return_pct": 0.0,
        "fee_drag_pct": 0.0,
        "funding_pnl_usd": 0.0,
        "ann_sharpe": None,
        "max_dd_pct": 0.0,
        "corr_with_pap": None,
        "live_hours": 0.0,
        "rebalance_cycles": 0,
        "traded_cycles": 0,
        "target_cycles": spec.target_cycles,
        "signal_version": 1,
        "active_positions": 0,
        "gross_exposure_pct": 0.0,
        "last_rebalance_utc": None,
        "next_rebalance_utc": None,
        "positions": {},
        "last_marks": {},
        "deferred_trades": {},
        "funding_unpaid_since_ms": {},
        "fees_paid_usd": 0.0,
        "maker_fees_paid_usd": 0.0,
        "first_tick_ms": None,
        "last_tick_ms": None,
        "last_rebalance_ms": None,
        "gate_ready": False,
    }


def _pending_goal100_doc(spec: Goal100Spec) -> dict[str, Any]:
    return {
        "candidate_id": spec.candidate_id,
        "label_en": spec.label_en,
        "label_ru": spec.label_ru,
        "venues": list(spec.venues),
        "rebalance_hours": spec.rebalance_hours,
        "group": spec.group,
        "rank": spec.rank,
        "tier": spec.tier,
        "division": spec.division,
        "pipeline_route": spec.pipeline_route,
        "target_phase": spec.target_phase,
        "family": spec.family,
        "research_sharpe": spec.research_sharpe,
        "status": "pending",
        "capital_weight_pct": 0.0,
        "isolated_from_capital": True,
        "initial_capital_usd": spec.initial_capital_usd,
        "nav_usd": spec.initial_capital_usd,
        "maker_nav_usd": spec.initial_capital_usd,
        "net_return_pct": 0.0,
        "maker_return_pct": 0.0,
        "fee_drag_pct": 0.0,
        "funding_pnl_usd": 0.0,
        "ann_sharpe": None,
        "max_dd_pct": 0.0,
        "corr_with_pap": None,
        "live_hours": 0.0,
        "rebalance_cycles": 0,
        "traded_cycles": 0,
        "target_cycles": spec.target_cycles,
        "signal_version": spec.signal_version,
        "active_positions": 0,
        "gross_exposure_pct": 0.0,
        "last_rebalance_utc": None,
        "next_rebalance_utc": None,
        "positions": {},
        "last_marks": {},
        "deferred_trades": {},
        "funding_unpaid_since_ms": {},
        "fees_paid_usd": 0.0,
        "maker_fees_paid_usd": 0.0,
        "first_tick_ms": None,
        "last_tick_ms": None,
        "last_rebalance_ms": None,
        "gate_ready": False,
    }


def _evaluate_gate(doc: dict[str, Any]) -> bool:
    cycles = int(doc.get("traded_cycles") or 0)
    target = int(doc.get("target_cycles") or 15)
    sharpe = doc.get("ann_sharpe")
    corr = doc.get("corr_with_pap")
    return bool(
        cycles >= target
        and sharpe is not None
        and float(sharpe) > 1.0
        and corr is not None
        and abs(float(corr)) < 0.20
    )


def _settled_funding(snapshot: MarketSnapshot, last_tick_ms: Any, now_ms: int) -> dict[str, float]:
    """Funding rates settled since the last tick, summed per coin, for coins whose history covers every hour.

    The rate changes every hour. The one of the tick taken for all four hours was up to twice too large or too small on
    coins with sharp funding; it stays as the fallback for coins without a full history.
    """
    if last_tick_ms is None:
        return {}
    since = pd.Timestamp(int(last_tick_ms), unit="ms", tz="UTC")
    until = pd.Timestamp(now_ms, unit="ms", tz="UTC")
    hours = int((until.floor("h") - since.floor("h")) / pd.Timedelta(hours=1))
    frames = [
        df[["hour_utc", "coin", "funding_rate"]]
        for df in (snapshot.hl_funding_hourly, snapshot.held_funding_hourly)
        if not df.empty and {"hour_utc", "coin", "funding_rate"}.issubset(df.columns)
    ]
    if hours <= 0 or not frames:
        return {}
    rows = pd.concat(frames, ignore_index=True)
    rows["hour_utc"] = pd.to_datetime(rows["hour_utc"], utc=True)
    rows = rows[(rows["hour_utc"] > since) & (rows["hour_utc"] <= until)].drop_duplicates(["hour_utc", "coin"], keep="last")
    per_coin = rows.groupby("coin")["funding_rate"].agg(["count", "sum"])
    return {str(c): float(v) for c, v in per_coin.loc[per_coin["count"] == hours, "sum"].items()}


def _funding_due(
    snapshot: MarketSnapshot,
    positions: dict[str, float],
    quotes: dict[str, float],
    unpaid_since_ms: dict[str, int],
    last_tick_ms: Any,
    now_ms: int,
) -> tuple[dict[str, tuple[float | None, float]], dict[str, int]]:
    """Funding to book now, ``{symbol: (settled rates or None, hours)}``, and since when the rest stays unpaid.

    Without a quote and without its settlements a position cannot be charged: its hours wait for the tick that knows
    them, or a position held through an outage would carry for free.
    """
    due: dict[str, tuple[float | None, float]] = {}
    unpaid: dict[str, int] = {}
    settled: dict[int, dict[str, float]] = {}
    for sym in positions:
        since = unpaid_since_ms.get(sym, last_tick_ms)
        if since is None or sym.startswith(("yf:", "spot:")):
            continue
        since = int(since)
        if since not in settled:
            settled[since] = _settled_funding(snapshot, since, now_ms)
        rates = settled[since].get(sym)
        if rates is None and float(quotes.get(sym) or 0.0) <= 0.0:
            unpaid[sym] = since
        elif now_ms > since:
            due[sym] = (rates, (now_ms - since) / 3_600_000.0)
    return due, unpaid


def _step_candidate(
    spec: CandidateSpec,
    prev: dict[str, Any],
    snapshot: MarketSnapshot,
    *,
    now: datetime,
    now_ms: int,
    uw_greek_df: pd.DataFrame | None = None,
    uw_tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    doc = _with_spec_fields(prev, _pending_candidate_doc(spec))
    positions: dict[str, float] = {str(k): float(v) for k, v in (doc.get("positions") or {}).items()}
    last_marks: dict[str, float] = {str(k): float(v) for k, v in (doc.get("last_marks") or {}).items()}
    deferred: dict[str, dict[str, Any]] = dict(doc.get("deferred_trades") or {})
    nav = float(doc.get("nav_usd") or spec.initial_capital_usd)
    maker_nav = float(doc.get("maker_nav_usd") or spec.initial_capital_usd)
    funding_pnl_cum = float(doc.get("funding_pnl_usd") or 0.0)
    fees_cum = float(doc.get("fees_paid_usd") or 0.0)
    maker_fees_cum = float(doc.get("maker_fees_paid_usd") or 0.0)
    last_tick_ms = doc.get("last_tick_ms")

    all_marks = {**snapshot.hl_all_marks, **snapshot.marks, **snapshot.hip3_marks, **snapshot.yf_marks}
    all_funding = {**snapshot.hl_all_funding_hourly, **snapshot.funding_hourly, **snapshot.hip3_funding_hourly}

    # Mark-to-market existing positions and accrue hourly funding over elapsed interval.
    due, unpaid = _funding_due(snapshot, positions, all_marks, doc.get("funding_unpaid_since_ms") or {}, last_tick_ms, now_ms)
    price_pnl = 0.0
    funding_pnl = 0.0
    for coin, qty in positions.items():
        px_now = float(all_marks.get(coin) or 0.0)
        px_prev = float(last_marks.get(coin) or 0.0)
        if px_now > 0.0 and px_prev > 0.0:
            price_pnl += qty * (px_now - px_prev)
        if coin in due:
            rates, hours = due[coin]
            # Positive funding: longs pay, shorts receive.
            funding_pnl += -qty * (px_now if px_now > 0.0 else px_prev) * (
                all_funding.get(coin, 0.0) * hours if rates is None else rates
            )

    nav += price_pnl + funding_pnl
    maker_nav += price_pnl + funding_pnl
    funding_pnl_cum += funding_pnl

    # Update mark reference for all visible symbols.
    updated_marks = {**last_marks, **{k: v for k, v in all_marks.items() if v > 0.0}}

    # Rebalance strictly on first tick or once >= rebalance_hours elapsed.
    last_rebal_ms = doc.get("last_rebalance_ms")
    due_rebal = last_rebal_ms is None or ((now_ms - int(last_rebal_ms)) / 3_600_000.0) >= float(spec.rebalance_hours) - 0.05
    rebalanced = False
    trades: BookTrades | None = None
    if due_rebal:
        allow_flat = False
        target_weights: dict[str, float] | None
        if spec.signal_kind == "uw_gex_beta_tilt":
            target_weights = compute_uw_gex_beta_tilt_weights(
                snapshot.perp_daily,
                uw_greek_df if uw_greek_df is not None else pd.DataFrame(),
                as_of_utc=pd.Timestamp(now),
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "carry_rmom_48h":
            allow_flat = True
            target_weights = compute_carry_rmom_48h_weights(
                snapshot.perp_daily,
                snapshot.hl_funding_hourly,
                snapshot.deribit_dvol,
                as_of_utc=pd.Timestamp(now),
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "hip3_pead_opt_10d":
            allow_flat = True
            target_weights = compute_hip3_pead_opt_10d_weights(
                snapshot.hip3_marks,
                uw_tables or {},
                as_of_utc=pd.Timestamp(now),
                min_tickers=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "xfund_spread_24h":
            allow_flat = True
            target_weights = compute_xfund_spread_24h_weights(
                snapshot.perp_daily,
                snapshot.hl_funding_hourly,
                snapshot.cex_funding_8h,
                as_of_utc=pd.Timestamp(now),
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "cascade_absorb_24h":
            allow_flat = True
            target_weights = compute_cascade_absorb_24h_weights(
                snapshot.hl_perp_4h,
                snapshot.hl_funding_hourly,
                as_of_utc=pd.Timestamp(now),
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "uw_borrow_tilt_48h":
            allow_flat = True
            target_weights = compute_uw_borrow_tilt_48h_weights(
                snapshot.perp_daily,
                (uw_tables or {}).get("borrow"),
                as_of_utc=pd.Timestamp(now),
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        elif spec.signal_kind == "mv_carry_48h":
            allow_flat = True
            target_weights = compute_mv_carry_48h_weights(
                snapshot.venue_daily,
                snapshot.perp_daily,
                snapshot.hl_funding_hourly,
                as_of_utc=pd.Timestamp(now),
                venues=C3_4V_VENUES,
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        else:
            target_weights = compute_c3_target_weights(
                snapshot.venue_daily,
                snapshot.perp_daily,
                venues=spec.venues,
                as_of_utc=pd.Timestamp(now),
                min_coins=spec.min_coins,
                gross_target=spec.gross_target,
                max_weight=spec.max_weight,
            )
        should_apply = target_weights is not None and (allow_flat or bool(target_weights))
        if should_apply:
            assert target_weights is not None
            trades = trade_to_targets(
                positions,
                target_weights,
                {*positions, *target_weights},
                nav_usd=nav,
                quotes=all_marks,
                last_marks=last_marks,
                deferred=deferred,
                now_ms=now_ms,
            )
            last_rebal_ms = now_ms
            doc["rebalance_cycles"] = int(doc.get("rebalance_cycles") or 0) + 1
            doc["last_rebalance_utc"] = _iso_utc(now)
            doc["next_rebalance_utc"] = _iso_utc(now + timedelta(hours=spec.rebalance_hours))
            rebalanced = True
    if trades is None and deferred:
        trades = finish_deferred(
            positions, deferred, nav_usd=nav, quotes=all_marks, last_marks=last_marks, now_ms=now_ms
        )
    turnover_usd = 0.0
    if trades is not None:
        positions, deferred, turnover_usd = trades.positions, trades.deferred, trades.turnover_usd
        taker_fee = turnover_usd * (spec.taker_fee_bps / 10_000.0)
        maker_fee = turnover_usd * (spec.maker_fee_bps / 10_000.0)
        nav -= taker_fee
        maker_nav -= maker_fee
        fees_cum += taker_fee
        maker_fees_cum += maker_fee

    gross_usd = sum(abs(q) * updated_marks.get(c, 0.0) for c, q in positions.items())
    cycles = int(doc.get("rebalance_cycles") or 0)
    if cycles > 0:
        first_tick_ms = int(doc["first_tick_ms"]) if doc.get("first_tick_ms") is not None else now_ms
        live_hours = round(max(0.0, (now_ms - first_tick_ms) / 3_600_000.0), 2)
    else:
        first_tick_ms = None
        live_hours = 0.0
    init_cap = spec.initial_capital_usd
    doc.update(
        {
            "positions": positions,
            "deferred_trades": deferred,
            "funding_unpaid_since_ms": {s: ms for s, ms in unpaid.items() if s in positions},
            "last_marks": updated_marks,
            "nav_usd": round(nav, 4),
            "maker_nav_usd": round(maker_nav, 4),
            "net_return_pct": round((nav / init_cap - 1.0) * 100.0, 4),
            "maker_return_pct": round((maker_nav / init_cap - 1.0) * 100.0, 4),
            "fee_drag_pct": round((fees_cum / init_cap) * 100.0, 4),
            "funding_pnl_usd": round(funding_pnl_cum, 4),
            "fees_paid_usd": round(fees_cum, 4),
            "maker_fees_paid_usd": round(maker_fees_cum, 4),
            "active_positions": len(positions),
            "gross_exposure_pct": round((gross_usd / nav) * 100.0, 2) if nav > 0.0 else 0.0,
            "first_tick_ms": first_tick_ms,
            "last_tick_ms": now_ms,
            "last_rebalance_ms": last_rebal_ms,
            "live_hours": live_hours,
            "status": "tracking" if cycles > 0 else "pending",
        }
    )
    tick_row = {
        "ts_ms": now_ms,
        "observed_at_utc": _iso_utc(now),
        "candidate_id": spec.candidate_id,
        "nav_usd": round(nav, 4),
        "maker_nav_usd": round(maker_nav, 4),
        "price_pnl_usd": round(price_pnl, 4),
        "funding_pnl_usd": round(funding_pnl, 4),
        "turnover_usd": round(turnover_usd, 4),
        "gross_exposure_pct": doc["gross_exposure_pct"],
        "active_positions": doc["active_positions"],
        "rebalanced": bool(rebalanced),
    }
    return doc, tick_row


def _apply_corporate_actions(
    positions: dict[str, float],
    last_marks: dict[str, float],
    prev_refs: dict[str, Any],
    bars: pd.DataFrame,
) -> None:
    """Re-base held ``yf:`` stocks when Yahoo re-adjusted their history (split or dividend), in place.

    ``prev_refs`` keeps ``[day, adjusted close]`` of a completed bar seen on the previous tick. The same bar now
    reads lower by the split ratio or by the dividend, so the ratio of the two closes is the adjustment: a split
    multiplies the share count, a dividend is reinvested (paid by shorts), and the price move stays the real one.
    """
    for sym, ref in prev_refs.items():
        if sym not in positions or not isinstance(ref, (list, tuple)) or len(ref) != 2:
            continue
        hit = bars[(bars["ticker"] == sym[3:]) & (bars["day"] == pd.Timestamp(str(ref[0]), tz="UTC"))]
        ref_now = float(hit["close"].iloc[-1]) if not hit.empty else 0.0
        if ref_now <= 0.0 or float(ref[1]) <= 0.0:
            continue
        factor = float(ref[1]) / ref_now
        if abs(factor - 1.0) <= 1e-5:
            continue
        positions[sym] = round(positions[sym] * factor, 8)
        if sym in last_marks:
            last_marks[sym] = last_marks[sym] / factor


def _held_stock_bars(positions: dict[str, float], yf_daily: pd.DataFrame) -> pd.DataFrame:
    """Recent Yahoo bars of the held stocks and ETFs (FX, futures and indices have no corporate actions)."""
    held = [s[3:] for s in positions if s.startswith("yf:") and not s.startswith("yf:^") and not s.endswith(("=X", "=F"))]
    if not held or yf_daily.empty or not {"day", "ticker", "close"}.issubset(yf_daily.columns):
        return pd.DataFrame(columns=["day", "ticker", "close"])
    bars = yf_daily.loc[yf_daily["ticker"].isin(held), ["day", "ticker", "close"]].dropna()
    return bars.assign(day=pd.to_datetime(bars["day"], utc=True).dt.floor("D")).sort_values("day")


def _completed_bar_refs(positions: dict[str, float], yf_daily: pd.DataFrame) -> dict[str, list[Any]]:
    """``[day, adjusted close]`` of the last completed bar per held stock; the newest bar may still be trading."""
    refs: dict[str, list[Any]] = {}
    for ticker, grp in _held_stock_bars(positions, yf_daily).groupby("ticker"):
        if len(grp) >= 2:
            row = grp.iloc[-2]
            refs[f"yf:{ticker}"] = [pd.Timestamp(row["day"]).strftime("%Y-%m-%d"), float(row["close"])]
    return refs


def _step_goal100_candidate(
    spec: Goal100Spec,
    prev: dict[str, Any],
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    uw_tables: dict[str, pd.DataFrame],
    *,
    now: datetime,
    now_ms: int,
    signal_fn: Callable[..., dict[str, float] | None] = compute_goal100_target_weights,
) -> tuple[dict[str, Any], dict[str, Any]]:
    doc = _with_spec_fields(prev, _pending_goal100_doc(spec))
    positions: dict[str, float] = {str(k): float(v) for k, v in (doc.get("positions") or {}).items()}
    last_marks: dict[str, float] = {str(k): float(v) for k, v in (doc.get("last_marks") or {}).items()}
    deferred: dict[str, dict[str, Any]] = dict(doc.get("deferred_trades") or {})
    nav = float(doc.get("nav_usd") or spec.initial_capital_usd)
    maker_nav = float(doc.get("maker_nav_usd") or spec.initial_capital_usd)
    funding_pnl_cum = float(doc.get("funding_pnl_usd") or 0.0)
    fees_cum = float(doc.get("fees_paid_usd") or 0.0)
    maker_fees_cum = float(doc.get("maker_fees_paid_usd") or 0.0)
    last_tick_ms = doc.get("last_tick_ms")

    base_marks = {
        **snapshot.hl_all_marks,
        **snapshot.marks,
        **snapshot.hip3_marks,
        **snapshot.bybit_marks,
        **snapshot.yf_marks,
    }
    all_marks = {
        **base_marks,
        **{
            f"spot:{k}": v
            for k, v in base_marks.items()
            if v > 0.0 and not k.startswith(("yf:", "xyz:", "bybit:", "spot:", "lst:"))
        },
        **{
            f"lst:{k}": v
            for k, v in base_marks.items()
            if v > 0.0 and not k.startswith(("yf:", "xyz:", "bybit:", "spot:", "lst:"))
        },
    }
    all_funding = {
        **snapshot.hl_all_funding_hourly,
        **snapshot.funding_hourly,
        **snapshot.hip3_funding_hourly,
        **snapshot.bybit_funding_hourly,
    }

    if doc.get("yf_refs"):
        _apply_corporate_actions(positions, last_marks, doc["yf_refs"], _held_stock_bars(positions, snapshot.yf_daily))

    due, unpaid = _funding_due(snapshot, positions, all_marks, doc.get("funding_unpaid_since_ms") or {}, last_tick_ms, now_ms)
    price_pnl = 0.0
    funding_pnl = 0.0
    staking_pnl = 0.0
    for sym, qty in positions.items():
        px_now = float(all_marks.get(sym) or 0.0)
        px_prev = float(last_marks.get(sym) or 0.0)
        if px_now > 0.0 and px_prev > 0.0:
            price_pnl += qty * (px_now - px_prev)
        if sym in due:
            rates, hours = due[sym]
            if sym.startswith("lst:"):
                base_coin = sym[4:]
                apy = float(snapshot.lst_apy.get(base_coin, 0.0) or 0.0)
                if qty > 0.0 and apy > 0.0:
                    staking_pnl += qty * px_now * apy * (hours / (365.0 * 24.0))
            else:
                funding_pnl += -qty * (px_now if px_now > 0.0 else px_prev) * (
                    all_funding.get(sym, 0.0) * hours if rates is None else rates
                )

    carry_pnl = funding_pnl + staking_pnl
    nav += price_pnl + carry_pnl
    maker_nav += price_pnl + carry_pnl
    funding_pnl_cum += carry_pnl
    updated_marks = {**last_marks, **{k: v for k, v in all_marks.items() if v > 0.0}}

    last_rebal_ms = doc.get("last_rebalance_ms")
    due_rebal = last_rebal_ms is None or ((now_ms - int(last_rebal_ms)) / 3_600_000.0) >= float(spec.rebalance_hours) - 0.05
    if spec.params.get("flat_outside_phase"):
        # Researched with the phase checked every day: the book closes on the day its phase ends and opens on the day it
        # returns; ``rebalance_hours`` is the step inside the phase.
        in_phase = _eval_gates(spec.params, regime_df, pd.Timestamp(now).floor("D"))
        due_rebal = due_rebal or (in_phase is not None and in_phase != has_open_book(positions, deferred))
    rebalanced = False
    trades: BookTrades | None = None
    if due_rebal:
        try:
            target_weights = signal_fn(
                spec,
                snapshot,
                regime_df,
                uw_tables,
                as_of_utc=pd.Timestamp(now),
            )
        except Exception as exc:
            logger.warning("Forward-paper signal error for %s: %s", spec.candidate_id, exc)
            target_weights = None
        if target_weights is not None:
            trades = trade_to_targets(
                positions,
                target_weights,
                {*positions, *target_weights},
                nav_usd=nav,
                quotes=all_marks,
                last_marks=last_marks,
                deferred=deferred,
                now_ms=now_ms,
            )
            last_rebal_ms = now_ms
            doc["rebalance_cycles"] = int(doc.get("rebalance_cycles") or 0) + 1
            doc["last_rebalance_utc"] = _iso_utc(now)
            doc["next_rebalance_utc"] = _iso_utc(now + timedelta(hours=spec.rebalance_hours))
            rebalanced = True
    if trades is None and deferred:
        trades = finish_deferred(
            positions, deferred, nav_usd=nav, quotes=all_marks, last_marks=last_marks, now_ms=now_ms
        )
    turnover_usd = 0.0
    if trades is not None:
        positions, deferred, turnover_usd = trades.positions, trades.deferred, trades.turnover_usd
        taker_fee = turnover_usd * (spec.taker_fee_bps / 10_000.0)
        maker_fee = turnover_usd * (spec.maker_fee_bps / 10_000.0)
        nav -= taker_fee
        maker_nav -= maker_fee
        fees_cum += taker_fee
        maker_fees_cum += maker_fee

    # Keep only marks for active positions in state.json to keep state compact across 123 candidates.
    compact_marks = {k: updated_marks[k] for k in positions if k in updated_marks}
    gross_usd = sum(abs(q) * compact_marks.get(c, 0.0) for c, q in positions.items())
    cycles = int(doc.get("rebalance_cycles") or 0)
    if cycles > 0:
        first_tick_ms = int(doc["first_tick_ms"]) if doc.get("first_tick_ms") is not None else now_ms
        live_hours = round(max(0.0, (now_ms - first_tick_ms) / 3_600_000.0), 2)
    else:
        first_tick_ms = None
        live_hours = 0.0
    init_cap = spec.initial_capital_usd
    doc.update(
        {
            "positions": positions,
            "deferred_trades": deferred,
            "funding_unpaid_since_ms": {s: ms for s, ms in unpaid.items() if s in positions},
            "last_marks": compact_marks,
            "yf_refs": _completed_bar_refs(positions, snapshot.yf_daily),
            "nav_usd": round(nav, 4),
            "maker_nav_usd": round(maker_nav, 4),
            "net_return_pct": round((nav / init_cap - 1.0) * 100.0, 4),
            "maker_return_pct": round((maker_nav / init_cap - 1.0) * 100.0, 4),
            "fee_drag_pct": round((fees_cum / init_cap) * 100.0, 4),
            "funding_pnl_usd": round(funding_pnl_cum, 4),
            "fees_paid_usd": round(fees_cum, 4),
            "maker_fees_paid_usd": round(maker_fees_cum, 4),
            "active_positions": len(positions),
            "gross_exposure_pct": round((gross_usd / nav) * 100.0, 2) if nav > 0.0 else 0.0,
            "first_tick_ms": first_tick_ms,
            "last_tick_ms": now_ms,
            "last_rebalance_ms": last_rebal_ms,
            "live_hours": live_hours,
            "status": "tracking" if cycles > 0 else "pending",
        }
    )
    tick_row = {
        "ts_ms": now_ms,
        "observed_at_utc": _iso_utc(now),
        "candidate_id": spec.candidate_id,
        "signal_version": spec.signal_version,
        "nav_usd": round(nav, 4),
        "maker_nav_usd": round(maker_nav, 4),
        "price_pnl_usd": round(price_pnl, 4),
        "funding_pnl_usd": round(carry_pnl, 4),
        "turnover_usd": round(turnover_usd, 4),
        "gross_exposure_pct": doc["gross_exposure_pct"],
        "active_positions": doc["active_positions"],
        "rebalanced": bool(rebalanced),
    }
    return doc, tick_row


def run_forward_paper_tick(
    data_root: Path,
    *,
    now_utc: datetime,
    fetcher: Callable[[Path, datetime], MarketSnapshot] | None = None,
    stage: Callable[[Path], AbstractContextManager[Path]] = nullcontext,
) -> dict[str, Any]:
    """Run one 4h isolated forward-paper OOS tick and persist ``state.json`` + ``ticks.parquet``.

    ``stage`` opens the place where both files of the tick are written. The scheduled job passes the recoverable
    ledger commit (``apps.forward_paper``); the default writes one file after the other.
    """
    now = now_utc.astimezone(timezone.utc)
    now_ms = int(now.timestamp() * 1000.0)
    out_dir = data_root / PAPER_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / STATE_FILE_NAME
    ticks_path = out_dir / TICKS_FILE_NAME
    cache_path = out_dir / VENUE_CACHE_NAME
    pap_ticks_path = data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet"

    if state_path.is_file() and _read_state(state_path) is None:
        _quarantine(state_path, now_ms, "not a JSON object")
    if ticks_path.is_file():
        try:
            pd.read_parquet(ticks_path)
        except Exception as exc:
            _quarantine(ticks_path, now_ms, exc)
    _ah_universes, ah_specs = load_alpha_hunt_catalog()
    _sa2_universes, sa2_specs = load_super_alpha_catalog()
    _universes, goal100_specs = load_goal100_catalog()
    cc_specs = load_crowdcent_fp_catalog()
    _start_new_tracks(state_path, ticks_path, (*ah_specs, *sa2_specs, *goal100_specs, *cc_specs))

    held_funding = (_read_state(state_path) or {}).get("held_funding_hourly")
    snapshot = (
        fetcher(cache_path, now)
        if fetcher is not None
        else fetch_market_snapshot(cache_path, now_utc=now, held_funding=held_funding if isinstance(held_funding, dict) else None)
    )
    _persist_latest_cboe_skew(data_root, snapshot.yf_daily, as_of_day=pd.Timestamp(now).floor("D"))
    uw_greek_path = data_root / UW_FEED_DIR_NAME / "greek_exposure.parquet"
    uw_greek_df = pd.DataFrame()
    uw_health: dict[str, Any] = {"status": "missing", "rows": 0, "latest_date": None}
    if uw_greek_path.is_file():
        try:
            uw_greek_df = pd.read_parquet(uw_greek_path)
            if not uw_greek_df.empty and "date" in uw_greek_df.columns:
                latest_d = str(uw_greek_df["date"].max())[:10]
                age_days = (now.date() - pd.Timestamp(latest_d).date()).days
                uw_health = {
                    "status": "ok" if age_days <= 4 else "stale",
                    "rows": int(len(uw_greek_df)),
                    "latest_date": latest_d,
                }
        except Exception as exc:
            logger.warning("Failed reading UW greek_exposure %s: %s", uw_greek_path, exc)
            uw_health = {"status": "error", "rows": 0, "latest_date": None}
    venue_health = {**snapshot.venue_health, "unusual_whales": uw_health}
    prev_state = _read_state(state_path)
    prev_map = {
        str(c.get("candidate_id")): c
        for c in ((prev_state or {}).get("candidates") or [])
        if isinstance(c, dict) and c.get("candidate_id")
    }

    prev_ticks = pd.read_parquet(ticks_path) if ticks_path.is_file() else pd.DataFrame()

    uw_tables: dict[str, pd.DataFrame] = {}
    for tbl in ("greek_exposure", "earnings_dates", "options_volume", "darkpool", "earnings_estimates", "borrow", "insider", "skew_cm"):
        tp = data_root / UW_FEED_DIR_NAME / f"{tbl}.parquet"
        if tp.is_file():
            try:
                uw_tables[tbl] = pd.read_parquet(tp)
            except Exception as exc:
                logger.warning("Failed reading UW table %s: %s", tp, exc)
    # Two Goal-100 strategies need the option skew. Without a single value they never start, and the page must say why.
    skew = uw_tables.get("skew_cm", pd.DataFrame())
    skew_rows = int(skew[["rr25_cm30", "rr25_cm60"]].notna().all(axis=1).sum()) if {"rr25_cm30", "rr25_cm60"}.issubset(skew.columns) else 0
    venue_health["uw_skew"] = {"status": "ok" if skew_rows else "no_data", "rows": skew_rows}

    perp_for_regime = snapshot.perp_daily
    if not snapshot.hl_ext_daily.empty and not snapshot.perp_daily.empty:
        perp_for_regime = pd.concat(
            [snapshot.hl_ext_daily[["day", "coin", "close"]], snapshot.perp_daily[["day", "coin", "close"]]],
            ignore_index=True,
        ).drop_duplicates(subset=["day", "coin"], keep="last")
    elif not snapshot.hl_ext_daily.empty:
        perp_for_regime = snapshot.hl_ext_daily[["day", "coin", "close"]]

    regime_df = build_live_regime_panel(
        snapshot.yf_daily,
        perp_for_regime,
        snapshot.deribit_dvol,
        as_of_utc=pd.Timestamp(now),
    )
    phase_hyst3, phase_raw = current_phase_summary(regime_df)

    new_docs: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    for spec in CANDIDATE_SPECS:
        doc, row = _step_candidate(
            spec,
            prev_map.get(spec.candidate_id, {}),
            snapshot,
            now=now,
            now_ms=now_ms,
            uw_greek_df=uw_greek_df,
            uw_tables=uw_tables,
        )
        new_docs.append(doc)
        new_rows.append(row)

    for aspec in ah_specs:
        doc, row = _step_goal100_candidate(
            aspec,
            prev_map.get(aspec.candidate_id, {}),
            snapshot,
            regime_df,
            uw_tables,
            now=now,
            now_ms=now_ms,
            signal_fn=compute_alpha_hunt_target_weights,
        )
        new_docs.append(doc)
        new_rows.append(row)

    for sspec in sa2_specs:
        doc, row = _step_goal100_candidate(
            sspec,
            prev_map.get(sspec.candidate_id, {}),
            snapshot,
            regime_df,
            uw_tables,
            now=now,
            now_ms=now_ms,
            signal_fn=compute_super_alpha_target_weights,
        )
        new_docs.append(doc)
        new_rows.append(row)

    for gspec in goal100_specs:
        doc, row = _step_goal100_candidate(
            gspec,
            prev_map.get(gspec.candidate_id, {}),
            snapshot,
            regime_df,
            uw_tables,
            now=now,
            now_ms=now_ms,
        )
        new_docs.append(doc)
        new_rows.append(row)

    cc_signal_fn = partial(compute_crowdcent_fp_target_weights, data_root=data_root)
    for cspec in cc_specs:
        doc, row = _step_goal100_candidate(
            cspec,
            prev_map.get(cspec.candidate_id, {}),
            snapshot,
            regime_df,
            uw_tables,
            now=now,
            now_ms=now_ms,
            signal_fn=cc_signal_fn,
        )
        new_docs.append(doc)
        new_rows.append(row)

    all_ticks = pd.concat([prev_ticks, pd.DataFrame(new_rows)], ignore_index=True) if not prev_ticks.empty else pd.DataFrame(new_rows)
    all_ticks = all_ticks.drop_duplicates(subset=["ts_ms", "candidate_id"], keep="last").sort_values(["ts_ms", "candidate_id"]).reset_index(drop=True)
    for doc in new_docs:
        stats = _compute_metrics_from_ticks(
            all_ticks, doc["candidate_id"], pap_ticks_path, signal_version=_signal_version(doc)
        )
        doc.update(stats)
        doc["gate_ready"] = _evaluate_gate(doc)
        if doc["gate_ready"]:
            doc["status"] = "gate_ready"

    state = {
        "schema": FORWARD_PAPER_SCHEMA,
        "updated_at_utc": _iso_utc(now),
        "isolated_from_capital": True,
        "capital_weight_pct": 0.0,
        "current_market_phase": phase_hyst3,
        "current_market_phase_raw": phase_raw,
        "venue_health": venue_health,
        "held_funding_hourly": {
            coin: snapshot.hl_all_funding_hourly[coin]
            for coin in sorted({c for doc in new_docs for c in doc["positions"]})
            if coin in snapshot.hl_all_funding_hourly
        },
        "candidates": new_docs,
    }
    with stage(out_dir) as target:
        write_parquet_atomic(all_ticks, target / TICKS_FILE_NAME)
        write_json_atomic(target / STATE_FILE_NAME, STATE_FORMAT.dump(state))
    return state


def _current_track(doc: dict[str, Any], pending: dict[str, Any] | None) -> dict[str, Any]:
    """The record to show: results of a replaced signal never appear under the description of the new one."""
    if pending is None:
        return doc
    return _with_spec_fields(doc, pending) if _signal_version(doc) == pending["signal_version"] else pending


def build_forward_paper_view(data_root: Path) -> dict[str, Any]:
    """Read-only API projection for ``/api/v1/overview`` (never mutates files or touches capital)."""
    state_path = data_root / PAPER_DIR_NAME / STATE_FILE_NAME
    raw = read_json_safe(state_path) if state_path.is_file() else None
    _ah_universes, ah_specs = load_alpha_hunt_catalog()
    _sa2_universes, sa2_specs = load_super_alpha_catalog()
    _universes, goal100_specs = load_goal100_catalog()
    cc_specs = load_crowdcent_fp_catalog()
    if not isinstance(raw, dict) or not isinstance(raw.get("candidates"), list):
        default_rows = [_public_candidate_row(_pending_candidate_doc(s)) for s in CANDIDATE_SPECS]
        default_rows.extend(_public_candidate_row(_pending_goal100_doc(s)) for s in ah_specs)
        default_rows.extend(_public_candidate_row(_pending_goal100_doc(s)) for s in sa2_specs)
        default_rows.extend(_public_candidate_row(_pending_goal100_doc(s)) for s in goal100_specs)
        default_rows.extend(_public_candidate_row(_pending_goal100_doc(s)) for s in cc_specs)
        return {
            "schema": FORWARD_PAPER_SCHEMA,
            "updated_at_utc": None,
            "isolated_from_capital": True,
            "capital_weight_pct": 0.0,
            "current_market_phase": None,
            "current_market_phase_raw": None,
            "venue_health": {},
            "candidates": default_rows,
        }
    pending = {s.candidate_id: _pending_candidate_doc(s) for s in CANDIDATE_SPECS}
    pending.update({s.candidate_id: _pending_goal100_doc(s) for s in (*ah_specs, *sa2_specs, *goal100_specs, *cc_specs)})
    rows = [
        _public_candidate_row(_current_track(c, pending.get(str(c.get("candidate_id")))))
        for c in raw["candidates"]
        if isinstance(c, dict)
    ]
    seen_ids = {str(r.get("candidate_id")) for r in rows if r.get("candidate_id")}
    for s in CANDIDATE_SPECS:
        if s.candidate_id not in seen_ids:
            rows.append(_public_candidate_row(_pending_candidate_doc(s)))
    for s in ah_specs:
        if s.candidate_id not in seen_ids:
            rows.append(_public_candidate_row(_pending_goal100_doc(s)))
    for s in sa2_specs:
        if s.candidate_id not in seen_ids:
            rows.append(_public_candidate_row(_pending_goal100_doc(s)))
    for s in goal100_specs:
        if s.candidate_id not in seen_ids:
            rows.append(_public_candidate_row(_pending_goal100_doc(s)))
    for s in cc_specs:
        if s.candidate_id not in seen_ids:
            rows.append(_public_candidate_row(_pending_goal100_doc(s)))
    return {
        "schema": str(raw.get("schema") or FORWARD_PAPER_SCHEMA),
        "updated_at_utc": raw.get("updated_at_utc"),
        "isolated_from_capital": True,
        "capital_weight_pct": 0.0,
        "current_market_phase": raw.get("current_market_phase"),
        "current_market_phase_raw": raw.get("current_market_phase_raw"),
        "venue_health": raw.get("venue_health") if isinstance(raw.get("venue_health"), dict) else {},
        "candidates": rows,
    }


def _public_candidate_row(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip internal raw position/mark dicts before returning over ``/api/v1/overview``."""
    keys = (
        "candidate_id",
        "label_en",
        "label_ru",
        "venues",
        "rebalance_hours",
        "group",
        "rank",
        "tier",
        "division",
        "pipeline_route",
        "target_phase",
        "family",
        "research_sharpe",
        "status",
        "capital_weight_pct",
        "isolated_from_capital",
        "initial_capital_usd",
        "nav_usd",
        "maker_nav_usd",
        "net_return_pct",
        "maker_return_pct",
        "fee_drag_pct",
        "funding_pnl_usd",
        "ann_sharpe",
        "max_dd_pct",
        "corr_with_pap",
        "live_hours",
        "rebalance_cycles",
        "traded_cycles",
        "target_cycles",
        "signal_version",
        "active_positions",
        "gross_exposure_pct",
        "last_rebalance_utc",
        "next_rebalance_utc",
        "gate_ready",
    )
    out = {k: doc.get(k) for k in keys}
    out["capital_weight_pct"] = 0.0
    out["isolated_from_capital"] = True
    return out
