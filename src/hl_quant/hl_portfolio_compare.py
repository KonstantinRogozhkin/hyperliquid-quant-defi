"""Side-by-side comparison of every running portfolio (``/api/v1/portfolios``).

One compact, read-only payload for the Live Desk "Portfolios" page: for each book that keeps its own
capital (the Autopilot fund, its CTA sleeve, the paper strategy books, the Testnet account) it gives
status, headline results, the daily equity curve and the open positions, plus the Tier-0 lending and
BTC buy-and-hold reference curves and the forward-trial scoreboard (its arms: ``config/portfolios/trial_*``).

Position rows expose only summary fields. Study reports are produced by the virtual portfolio worker.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import pandas as pd
import yaml

from hl_quant.portfolio.fund_positions import open_pnl_share
from hl_quant.portfolio.compare_equity import anchor_virtual_curve, build_mm_open_rows, cash_fields, cumulative_pnl, filter_mm_raw_positions, is_open_position as _is_open
from hl_quant.autopilot.ai_council.arena_view import build_ai_arena_payload
from hl_quant.autopilot.trial_view import trial_scoreboard
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import opt_finite_float
from hl_quant.common.portfolio_store import VIRTUAL_PREFIX, cohort_summary_path, portfolio_store
from hl_quant.domain.positions import PositionSnapshot, read_positions, snapshot_rows
from hl_quant.domain.share_history import FUND_MGMT_FEE_PCT, FUND_PERF_FEE_PCT, calculate_share_history
from hl_quant.domain.sleeve_pnl import read_cta_pnl
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY
from hl_quant.autopilot.portfolios.funding_study import STUDIES, public_study
from hl_quant.autopilot.portfolios.promotion import LEDGER_COLUMNS, promotion_field, virtual_excess_pct
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, PortfolioSpec, load_portfolio_specs
from hl_quant.hl_analytics_risk import _with_inception_anchor, compute_series_performance
from hl_quant.hl_strategy_updates import read_strategy_positions

# A book whose artifacts have not changed for this long is shown as "stale" instead of "running".
STALE_AFTER_HOURS = 26.0
# Per-portfolio caps keep the payload small enough for a phone.
MAX_POSITIONS = 60
MAX_CURVE_POINTS = 400
BENCHMARK_CURVE_IDS = ("bench_btc",)
# Portfolio configs (config/portfolios/*.yaml) of the multi-portfolio fund.
CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
# Payload ids of the fund's virtual portfolios, kept apart from strategy ids.


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def compact_position(snap: PositionSnapshot) -> dict[str, Any]:
    """One open position in the comparison schema (rounded, labels capped for the payload)."""
    return {
        "label": snap.label[:64],
        "side": snap.side[:32] if snap.side else None,
        "notional_usd": _round(snap.notional_usd),
        "signed_notional_usd": _round(snap.signed_notional_usd),
        "entry_px": snap.entry_px,
        "mark_px": snap.mark_px,
        "pnl_usd": _round(snap.pnl_usd),
        "apr_pct": _round(snap.apr_pct),
        "hours_held": _round(snap.hours_held, 1),
        "opened_ms": snap.opened_ms,
        "weight_pct": _round(snap.weight_pct),
        "venue": snap.venue[:32] if snap.venue is not None else None,
    }


def _positive_days_pct(row: dict[str, Any]) -> float | None:
    net = opt_finite_float(row.get("positive_days_net_pct"))
    return net if net is not None else opt_finite_float(row.get("positive_days_pct"))


def _artifact_paths(data_root: Path, portfolio_id: str, virtual_dir: Path | None = None) -> list[Path]:
    if virtual_dir is not None:
        return [virtual_dir / "state.json", virtual_dir / "ticks.parquet"]
    if portfolio_id in {"autopilot", "crisis_cta"}:
        base = portfolio_store(data_root).root
        return [base / "state.json", base / "ticks.parquet"]
    if portfolio_id == "testnet_alo_live":
        return [data_root / "hl_testnet_risk" / "latest.json"]
    if portfolio_id == "mm_paper_queue":
        return [data_root / "hl_mm_paper_queue" / "summary.json", data_root / "hl_mm_testnet" / "summary.json"]
    spec = STRATEGY_REGISTRY.by_analytics_id(portfolio_id)
    if spec is None or not spec.artifact_dir:
        return []
    base = data_root / spec.artifact_dir
    return [base / "state.json", base / "ticks.parquet"]


def _last_update_ms(paths: list[Path]) -> int | None:
    stamps: list[float] = []
    for path in paths:
        try:
            stamps.append(path.stat().st_mtime)
        except OSError:
            continue
    return int(max(stamps) * 1000) if stamps else None


def _status(state: dict[str, Any] | None, last_update_ms: int | None, now_ms: int) -> str:
    if isinstance(state, dict) and bool(state.get("disabled")):
        return "paused"
    if last_update_ms is None:
        return "unknown"
    if now_ms - last_update_ms > STALE_AFTER_HOURS * 3_600_000:
        return "stale"
    return "running"


def _group(portfolio_id: str, row: dict[str, Any]) -> str:
    if portfolio_id == "autopilot" or portfolio_id.startswith(VIRTUAL_PREFIX):
        return "fund"
    if portfolio_id == "crisis_cta":
        return "fund_sleeve"
    if portfolio_id == "testnet_alo_live":
        return "live"
    if bool(row.get("is_experimental")):
        return "sandbox"
    return "book"


def _fund_weights(ap_state: dict[str, Any] | None) -> dict[str, float]:
    """Autopilot's actual weight (%) per portfolio id, mapped from sleeve ids."""
    out: dict[str, float] = {}
    weights = dict_or_empty((ap_state or {}).get("actual_weights"))
    for sleeve, raw in weights.items():
        weight = opt_finite_float(raw)
        if weight is None:
            continue
        spec = STRATEGY_REGISTRY.resolve(str(sleeve))
        target = spec.analytics_id if spec is not None and spec.analytics_id else str(sleeve)
        out[target] = out.get(target, 0.0) + weight * 100.0
    return {k: round(v, 2) for k, v in out.items()}


def _fund_open_pnl(data_root: Path, rows: list[dict[str, Any]], shares: dict[str, float | None]) -> None:
    """Fill each sleeve row's P&L: its book's open positions, scaled to the capital the fund has in it.

    Sleeves without a position book (reserves, the Yield Stack, Crisis-CTA) stay ``None``. ``shares`` caches
    the books, which every fund portfolio shares.
    """
    for row in rows:
        sleeve = str(row["label"])
        if sleeve not in shares:
            spec = STRATEGY_REGISTRY.find(sleeve)
            readable = spec is not None and spec.engine in PAPER_SLEEVE_ENGINES and spec.state_file is not None
            state = read_json_safe(data_root / str(spec.state_file)) if spec is not None and readable else None
            shares[sleeve] = open_pnl_share(sleeve, state) if isinstance(state, dict) else None
        share = shares[sleeve]
        notional = opt_finite_float(row.get("notional_usd"))
        row["pnl_usd"] = _round(share * notional) if share is not None and notional is not None else None


def _curve(doc: Any) -> dict[str, list[Any]] | None:
    """Daily net (fallback gross) return curve in percent from inception."""
    if not isinstance(doc, dict):
        return None
    dates = doc.get("dates")
    shares = doc.get("net_shares") or doc.get("gross_shares")
    if not isinstance(dates, list) or not isinstance(shares, list) or len(dates) != len(shares):
        return None
    base = opt_finite_float(doc.get("inception_share")) or 1.0
    out_dates: list[str] = []
    out_vals: list[float] = []
    for raw_date, raw_share in zip(dates, shares, strict=False):
        share = opt_finite_float(raw_share)
        if share is None or not isinstance(raw_date, str):
            continue
        out_dates.append(raw_date[:10])
        out_vals.append(round((share / base - 1.0) * 100.0, 4))
    if not out_dates:
        return None
    return {"dates": out_dates[-MAX_CURVE_POINTS:], "return_pct": out_vals[-MAX_CURVE_POINTS:]}


def _tier0_daily_shares(data_root: Path, fallback_apr: float) -> dict[str, float]:
    """Compounded Tier-0 lending share by UTC day, from the Autopilot tick ledger's recorded rates."""
    path = portfolio_store(data_root).ticks
    try:
        cols = pd.read_parquet(path).columns
        use = [c for c in ("tick_ms", "tier0_lending_apr_pct") if c in cols]
        df = pd.read_parquet(path, columns=use)
    except Exception:  # noqa: BLE001 - a missing or unreadable ledger only drops the reference curve
        return {}
    if "tick_ms" not in df.columns or len(df) < 1:
        return {}
    df = df.copy()
    df["tick_ms"] = pd.to_numeric(df["tick_ms"], errors="coerce")
    df = df.dropna(subset=["tick_ms"]).sort_values("tick_ms")
    ts = [float(v) for v in df["tick_ms"].tolist()]
    aprs = (
        [opt_finite_float(v) for v in df["tier0_lending_apr_pct"].tolist()]
        if "tier0_lending_apr_pct" in df.columns
        else [None] * len(ts)
    )
    share = 1.0
    last_apr = fallback_apr
    out: dict[str, float] = {}
    for idx, ms in enumerate(ts):
        apr = aprs[idx]
        if apr is not None and apr > 0.0:
            last_apr = apr
        if idx > 0:
            dt_h = max(0.0, (ms - ts[idx - 1]) / 3_600_000.0)
            share *= 1.0 + (last_apr / 100.0) * (dt_h / 8760.0)
        day = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        out[day] = round(share, 8)
    return out


def _share_on_or_before(shares: dict[str, float], days: list[str], day: str) -> float | None:
    best: float | None = None
    for d in days:
        if d > day:
            break
        best = shares[d]
    return best


def _tier0_return_between(shares: dict[str, float], start: str, end: str) -> float | None:
    if not shares:
        return None
    days = sorted(shares)
    s0 = _share_on_or_before(shares, days, start)
    if s0 is None:
        s0 = 1.0 if start <= days[0] else None
    s1 = _share_on_or_before(shares, days, end)
    if s0 is None or s1 is None or s0 <= 0.0:
        return None
    return (s1 / s0 - 1.0) * 100.0


def _rebased_benchmark(doc: Any, start_day: str | None) -> dict[str, Any] | None:
    curve = _curve(doc)
    if curve is None or not isinstance(doc, dict):
        return None
    dates, vals = curve["dates"], curve["return_pct"]
    if start_day:
        keep = [i for i, d in enumerate(dates) if d >= start_day]
        if len(keep) < 2:
            return None
        base = 1.0 + vals[keep[0]] / 100.0
        dates = [dates[i] for i in keep]
        vals = [round(((1.0 + vals[i] / 100.0) / base - 1.0) * 100.0, 4) for i in keep]
    return {
        "id": str(doc.get("id") or ""),
        "name": str(doc.get("name") or doc.get("id") or ""),
        "kind": "buy_and_hold",
        "return_pct": vals[-1] if vals else None,
        "curve": {"dates": dates, "return_pct": vals},
    }


def _read_ledger(path: Path) -> pd.DataFrame | None:
    """The tick-ledger columns the Promotion Gate needs, or None when the ledger cannot be read."""
    try:
        frame = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - a missing or unreadable ledger only leaves the gate collecting
        return None
    return frame[[c for c in LEDGER_COLUMNS if c in frame.columns]]


def _load_specs(config_root: Path) -> list[PortfolioSpec]:
    """A broken portfolio file hides the virtual portfolios, never the rest of the page."""
    try:
        return load_portfolio_specs(config_root)
    except (OSError, PortfolioConfigError, yaml.YAMLError):
        return []


PERFORMANCE_VERSION = 3


def virtual_performance(spec: PortfolioSpec, state: dict[str, Any], ticks: pd.DataFrame | None, today: str) -> dict[str, Any] | None:
    """Leaderboard row and daily curve of one virtual portfolio, computed like the Autopilot's own.

    The worker writes this after each portfolio tick (``performance.json``); the API only reads it.
    """
    history = calculate_share_history(
        ticks,
        state,
        net_col="net_equity_usd",
        mgmt_fee_pct=FUND_MGMT_FEE_PCT,
        perf_fee_pct=FUND_PERF_FEE_PCT,
        is_autopilot=True,
        today_utc=today,
    )
    if history is None:
        return None
    pid = VIRTUAL_PREFIX + spec.id
    row = compute_series_performance(
        strategy_id=pid,
        name=spec.name,
        category=f"Fund portfolio · {spec.allocator}",
        dates=history.dates,
        gross_shares=history.gross,
        net_shares=history.net,
        equity_usd=history.equity_usd,
        mgmt_fee_pct=FUND_MGMT_FEE_PCT,
        perf_fee_pct=FUND_PERF_FEE_PCT,
        is_benchmark=False,
        inception_share=1.0,
        intraday_dates=history.tick_dates or None,
        intraday_gross_shares=history.tick_gross or None,
        intraday_net_shares=history.tick_net,
    )
    row["mode"] = "paper"
    dates, gross, net = anchor_virtual_curve(history.dates, history.gross, history.net, _with_inception_anchor)
    return {
        "version": PERFORMANCE_VERSION,
        "last_tick_ms": int(opt_finite_float(state.get("last_tick_ms")) or 0),
        "day": today,
        "row": row,
        "curve": {"id": pid, "dates": dates, "gross_shares": gross, "net_shares": net},
    }


def write_virtual_performance(data_root: Path, spec: PortfolioSpec) -> bool:
    """Worker side: compute and store one virtual portfolio's row and curve after its tick."""
    store = portfolio_store(data_root, spec.id)
    state = store.read_state()
    if state is None:
        return False
    try:
        ticks = pd.read_parquet(store.ticks)
    except Exception:  # noqa: BLE001 - a missing ledger falls back to the state's equity
        ticks = None
    perf = virtual_performance(spec, state, ticks, datetime.now(tz=timezone.utc).date().isoformat())
    if perf is None:
        return False
    write_json_atomic(store.performance, perf)
    return True


def _stored_performance(store_path: Path, state: dict[str, Any], today: str) -> dict[str, Any] | None:
    doc = read_json_safe(store_path)
    if (
        isinstance(doc, dict)
        and doc.get("version") == PERFORMANCE_VERSION
        and doc.get("day") == today
        and int(opt_finite_float(doc.get("last_tick_ms")) or -1) == int(opt_finite_float(state.get("last_tick_ms")) or 0)
        and isinstance(doc.get("row"), dict)
        and isinstance(doc.get("curve"), dict)
    ):
        return doc
    return None


def _virtual_portfolios(data_root: Path, specs: list[PortfolioSpec]) -> dict[str, dict[str, Any]]:
    """Leaderboard rows and curves of the fund's virtual portfolios.

    Read from the worker's ``performance.json`` when it matches the portfolio's last tick and today's date;
    computed here only as a fallback (first deploy, a failed write, a new UTC day before the next tick).
    """
    out: dict[str, dict[str, Any]] = {}
    today = datetime.now(tz=timezone.utc).date().isoformat()
    for spec in specs:
        if spec.is_primary:
            continue
        store = portfolio_store(data_root, spec.id)
        state = store.read_state()
        if state is None:
            continue  # Never ticked: nothing to compare yet.
        perf = _stored_performance(store.performance, state, today)
        ticks: pd.DataFrame | None = None
        if perf is None:
            try:
                ticks = pd.read_parquet(store.ticks)
            except Exception:  # noqa: BLE001 - a missing ledger falls back to the state's equity
                ticks = None
            perf = virtual_performance(spec, state, ticks, today)
        if perf is None:
            continue
        # The Promotion Gate reads only the ledger columns it needs.
        ledger = (
            _read_ledger(store.ticks) if ticks is None else ticks[[c for c in LEDGER_COLUMNS if c in ticks.columns]]
        )
        pid = VIRTUAL_PREFIX + spec.id
        out[pid] = {
            "spec": spec,
            "state": state,
            "dir": store.root,
            "row": perf["row"],
            "curve": perf["curve"],
            "ticks": ledger,
        }
    return out


def build_portfolio_compare_payload(
    data_root: Path,
    *,
    analytics: dict[str, Any],
    now_ms: int | None = None,
    portfolio_specs: list[PortfolioSpec] | None = None,
) -> dict[str, Any]:
    """Assemble the ``/api/v1/portfolios`` payload from the analytics snapshot and state files."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    specs = _load_specs(CONFIG_ROOT) if portfolio_specs is None else portfolio_specs
    primary = next((s for s in specs if s.is_primary), None)
    virtual = _virtual_portfolios(data_root, specs)
    # The live fund's tick ledger, read once for every virtual portfolio's Promotion Gate.
    primary_ticks = _read_ledger(primary.state_dir(data_root) / "ticks.parquet") if virtual and primary else None
    leaderboard = [r for r in (analytics.get("leaderboard") or []) if isinstance(r, dict)]
    leaderboard += [v["row"] for v in virtual.values()]
    curves = {**dict_or_empty(analytics.get("curves")), **{pid: v["curve"] for pid, v in virtual.items()}}
    ap_state = read_json_safe(portfolio_store(data_root).state)
    ap_state = ap_state if isinstance(ap_state, dict) else None
    mm_job = next((j for j in (dict_or_empty(read_json_safe(data_root / "hl_worker_status.json")).get("jobs") or []) if isinstance(j, dict) and j.get("name") == "metamodel_paper"), None)
    mm_disabled = bool(mm_job and (mm_job.get("enabled") is False or str(mm_job.get("state") or "").strip().lower() == "disabled"))
    fund_weights = _fund_weights(ap_state)
    t0_summary = dict_or_empty(analytics.get("tier0_benchmark"))
    fallback_apr = opt_finite_float(t0_summary.get("avg_tier0_apr_pct")) or 0.0
    tier0_shares = _tier0_daily_shares(data_root, fallback_apr)

    portfolios: list[dict[str, Any]] = []
    book_pnl_shares: dict[str, float | None] = {}
    for row in leaderboard:
        if row.get("is_benchmark"):
            continue
        pid = str(row.get("id") or "")
        if not pid:
            continue
        own = virtual.get(pid)
        if own is not None:
            state = own["state"]
            snapshots = read_positions("allocator", state)
        else:
            raw_positions, state, _ladder = read_strategy_positions(data_root, pid)
            if pid == "mm_paper_queue" and raw_positions:
                raw_positions = filter_mm_raw_positions(raw_positions)
            snapshots = snapshot_rows(pid, raw_positions) if raw_positions else []
        compact = [compact_position(snap) for snap in snapshots]
        if pid == "autopilot" or own is not None:
            _fund_open_pnl(data_root, compact, book_pnl_shares)
        open_rows = build_mm_open_rows(raw_positions, snapshots, compact_position) if (pid == "mm_paper_queue" and raw_positions) else ([] if (pid == "metamodel" and mm_disabled) else [c for c in compact if _is_open(c, pid=pid)])
        open_rows.sort(key=lambda c: -(c.get("notional_usd") or 0.0))
        if pid == "crisis_cta":
            state = ap_state
        last_update = _last_update_ms(_artifact_paths(data_root, pid, own["dir"] if own else None))
        net_ret = dict_or_empty(row.get("net_returns"))
        gross_ret = dict_or_empty(row.get("gross_returns"))
        ret_all = opt_finite_float(net_ret.get("all_time"))
        if ret_all is None:
            ret_all = opt_finite_float(gross_ret.get("all_time"))
        gross_equity = opt_finite_float(row.get("equity_usd"))
        start_cap = opt_finite_float((state or {}).get("starting_capital_usd")) if pid != "crisis_cta" else None
        net_equity = None
        if pid == "autopilot" or own is not None:
            net_equity = opt_finite_float((state or {}).get("net_equity_usd"))
        equity = net_equity if (net_equity is not None and (pid == "autopilot" or own is not None)) else gross_equity
        pnl = cumulative_pnl(equity, net_equity, start_cap, ret_all)
        if pid == "crisis_cta":
            cta_state = dict_or_empty((ap_state or {}).get("cta_state"))
            if opt_finite_float(cta_state.get("cum_pnl_usd")) is not None:
                pnl = read_cta_pnl(cta_state).net_usd
        extra_cash = cash_fields(state if pid != "crisis_cta" else None, equity=equity, gross_equity=gross_equity, is_fund=(pid == "autopilot" or own is not None), open_count=len(open_rows))
        curve = _curve(curves.get(pid))
        excess = virtual_excess_pct(own, start_cap)
        if excess is None and curve and ret_all is not None and len(curve["dates"]) >= 2:
            t0_ret = _tier0_return_between(tier0_shares, curve["dates"][0], curve["dates"][-1])
            excess = None if t0_ret is None else ret_all - t0_ret
        gross_notional = sum(abs(c.get("notional_usd") or 0.0) for c in open_rows)
        signed_vals = [c["signed_notional_usd"] for c in open_rows if c.get("signed_notional_usd") is not None]
        open_pnl_vals = [c["pnl_usd"] for c in open_rows if c.get("pnl_usd") is not None]
        sharpe = opt_finite_float(row.get("sharpe_net"))
        if sharpe is None:
            sharpe = opt_finite_float(row.get("sharpe_gross"))
        max_dd = opt_finite_float(row.get("max_dd_net_pct"))
        if max_dd is None:
            max_dd = opt_finite_float(row.get("max_dd_gross_pct"))
        spec = own["spec"] if own else (primary if pid == "autopilot" else None)
        status = "paused" if ((own is not None and not own["spec"].enabled) or (pid == "metamodel" and mm_disabled)) else _status(state, last_update, now)
        portfolios.append(
            {
                "id": pid,
                "name": str(row.get("name") or pid),
                "category": str(row.get("category") or ""),
                "group": _group(pid, row),
                "mode": row.get("mode") or ("testnet" if pid == "testnet_alo_live" else "paper"),
                "is_experimental": bool(row.get("is_experimental")),
                "allocator": spec.allocator if spec else None,
                "description": spec.description if spec else None,
                "status": status,
                "last_update_ms": last_update,
                "equity_usd": _round(equity),
                "net_equity_usd": _round(net_equity),
                **extra_cash,
                "pnl_usd": _round(pnl),
                "starting_capital_usd": _round(start_cap),
                "return_pct": _round(ret_all, 4),
                "return_gross_pct": _round(opt_finite_float(gross_ret.get("all_time")), 4),
                "return_7d_pct": _round(opt_finite_float(net_ret.get("7d")), 4),
                "apy_pct": _round(opt_finite_float(dict_or_empty(row.get("net_apy")).get("all_time")), 2),
                "excess_vs_tier0_pct": _round(excess, 4),
                "sharpe": _round(sharpe, 2),
                "sortino": _round(opt_finite_float(row.get("sortino_net")), 2),
                "max_drawdown_pct": _round(max_dd, 4),
                "current_drawdown_pct": _round(opt_finite_float(row.get("current_dd_net_pct")), 4),
                "positive_days_pct": _round(_positive_days_pct(row), 1),
                "days_tracked": int(opt_finite_float(row.get("days_tracked")) or 0),
                "fund_weight_pct": fund_weights.get(pid),
                "positions_count": len(open_rows),
                "gross_exposure_usd": _round(gross_notional),
                "net_exposure_usd": _round(sum(signed_vals)) if signed_vals else None,
                "open_pnl_usd": _round(sum(open_pnl_vals)) if open_pnl_vals else None,
                "positions": open_rows[:MAX_POSITIONS],
                "positions_truncated": len(open_rows) > MAX_POSITIONS,
                "curve": curve,
                # Virtual portfolios only: the statistical case for replacing the live fund's policy (read only).
                **(promotion_field(own["spec"], own["ticks"], primary_ticks) if own is not None else {}),
            }
        )

    start_days = [p["curve"]["dates"][0] for p in portfolios if p.get("curve")]
    first_day = min(start_days) if start_days else None
    benchmarks: list[dict[str, Any]] = []
    if tier0_shares:
        days = sorted(tier0_shares)
        base = tier0_shares[days[0]] or 1.0
        vals = [round((tier0_shares[d] / base - 1.0) * 100.0, 4) for d in days]
        benchmarks.append(
            {
                "id": "bench_tier0",
                "name": "Tier-0 lending",
                "kind": "tier0",
                "apr_pct": _round(fallback_apr or None, 3),
                "return_pct": vals[-1],
                "curve": {"dates": days[-MAX_CURVE_POINTS:], "return_pct": vals[-MAX_CURVE_POINTS:]},
            }
        )
    for bench_id in BENCHMARK_CURVE_IDS:
        bench = _rebased_benchmark(curves.get(bench_id), first_day)
        if bench is not None:
            benchmarks.append(bench)

    trial = trial_scoreboard(read_json_safe(cohort_summary_path(data_root)))

    running = [p for p in portfolios if p["status"] == "running"]
    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "stale_after_hours": STALE_AFTER_HOURS,
        "summary": {
            "portfolios": len(portfolios),
            "running": len(running),
            "open_positions": sum(p["positions_count"] for p in portfolios),
            "best_id": max(
                (p for p in portfolios if p.get("return_pct") is not None),
                key=lambda p: p["return_pct"],
                default={"id": None},
            )["id"],
        },
        "portfolios": portfolios,
        "benchmarks": benchmarks,
        "trial": trial,
        **{name: doc for name in STUDIES if (doc := public_study(data_root, name))},
        "ai_arena": build_ai_arena_payload(data_root, portfolios, specs),
        "gaps": ["curves_are_daily"],
    }

_TICK_TAIL = 200
_REBALANCE_TAIL = 100


def _tail_records(path: Path, limit: int) -> list[dict[str, Any]]:
    try:
        frame = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - a portfolio without a ledger yet shows an empty history
        return []
    return [{str(k): v for k, v in rec.items()} for rec in frame.tail(limit).to_dict(orient="records")]


def _policy_limits(spec: PortfolioSpec | None) -> dict[str, Any] | None:
    if spec is None or spec.policy is None:  # a ``risk_profile: none`` portfolio (trial arm A) has no policy
        return None
    return {k: v for k, v in vars(spec.policy).items() if isinstance(v, (bool, int, float, str))}


def build_portfolio_detail_payload(
    data_root: Path,
    row_id: str,
    compare_payload: dict[str, Any],
    *,
    portfolio_specs: list[PortfolioSpec] | None = None,
) -> dict[str, Any] | None:
    """``/api/v1/portfolios/{id}``: one fund portfolio in full, for ``autopilot`` or any ``pf_<id>``.

    The compare row (results, curve, open positions) plus the portfolio's own state, limits, minute risk
    watch and the tail of its tick and rebalance ledgers. ``None`` when the id is not a fund portfolio
    listed on the compare page.
    """
    from hl_quant.common.portfolio_store import store_for_row_id
    from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state

    store = store_for_row_id(data_root, row_id)
    row = next((p for p in compare_payload.get("portfolios") or [] if isinstance(p, dict) and p.get("id") == row_id), None)
    if store is None or row is None:
        return None
    specs = _load_specs(CONFIG_ROOT) if portfolio_specs is None else portfolio_specs
    spec = next((s for s in specs if s.id == store.portfolio_id), None)
    state = store.read_state()
    watch = read_json_safe(store.risk_watch)
    return {
        "id": row_id,
        "portfolio_id": store.portfolio_id,
        "is_primary": store.is_primary,
        "spec": None
        if spec is None
        else {
            "name": spec.name,
            "allocator": spec.allocator,
            "description": spec.description,
            "enabled": spec.enabled,
            "capital_usd": spec.capital_usd,
            "limits": _policy_limits(spec),
        },
        "row": row,
        "state": normalize_autopilot_state(state, ticks_path=store.ticks) if state is not None else None,
        # Per-position fallback prices stay private to the worker.
        "risk_watch": {k: v for k, v in watch.items() if k != "price_checkpoints"} if isinstance(watch, dict) else None,
        "ticks": _tail_records(store.ticks, _TICK_TAIL),
        "rebalances": _tail_records(store.rebalances, _REBALANCE_TAIL),
    }


__all__ = [
    "CONFIG_ROOT",
    "MAX_POSITIONS",
    "STALE_AFTER_HOURS",
    "build_portfolio_compare_payload",
    "build_portfolio_detail_payload",
    "virtual_performance",
    "write_virtual_performance",
    "compact_position",
]
